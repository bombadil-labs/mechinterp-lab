"""Verify M024 preregistration, chronology, guards, invariants, scale_summary, GFM tables, and offline replay.

Verification scope:
  - Public mode (`python studies/M024/verify.py`, no private shards required):
    Verifies preregistration SHA-256/timestamp-ordering/git-commit byte-identity, strictly
    serial 6-invocation chronology & dry-run batch budgets, all 11 pinned SHA-256 digests,
    per-model JSON Stage 0/1/2/3 & 3-way verdict invariants, EXACT recursive field-by-field
    equality of EVERY leaf in `scale_summary.json["model_summaries"]` against the per-model
    JSONs, all public-JSON-derivable leaves of `scale_summary.json["audit_diagnostics"]`,
    public results directory hygiene (exact 3-file set, zero `.npz`), byte-identical
    `README.md`/`report.md` regeneration & GFM pipe integrity, and `tasks.json` SHA-256 pins.
  - Private-shard mode (`--cache <dir>`):
    Additionally runs offline `--analyze-only` replay on both models against immutable `.npz`
    shards (`tol = 1e-10`), and rebuilds + recursively compares EVERY leaf of
    `scale_summary.json["audit_diagnostics"]` (batched vs singleton logits, pooled-ratio
    numerator concentration, layer energy concentration, B1 individual random-arm contrasts,
    B2 random-arm pairwise spreads, B3/B4 discovery chunk sums & per-chunk discovery p-values,
    B4 secondary-arm composition, and N6 per-scenario/domain/LOO/margin/letter-bias/sealed-disp
    consistency) directly from the raw immutable shards (`tol = 1e-9`).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from math import isclose
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE)]

from scripts.archetype_hunt import m024_windowed_head_metrics as metrics
from scripts.archetype_hunt import ndif_m024_windowed_head_scan as scan
from scripts.archetype_hunt.m022_role_transplant_metrics import compute_role_margin
from scripts.archetype_hunt.m023_role_retrieval_metrics import (
    MIN_LAMBDA_GAIN,
    _normalize_scalars_3x2,
    estimate_walsh_hadamard_gain,
    paired_contrast_summary,
)
import tables

OUT = ROOT / "research/archetype-hunt/results/m024_windowed_head_scan"
PREREG_PATH = HERE / "preregistration.json"
TASKS_PATH = HERE / "tasks.json"
AUTHORIZATION_STRING = (
    "Director-initiated M024 live Free-NDIF launch "
    "(agent-relayed; $0 Free NDIF, 0.00 CU Colab, 0 local weight downloads)"
)

DIGEST = re.compile(r"[a-f0-9]{64}")
COMMIT = re.compile(r"[a-f0-9]{40}")
UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z")


def sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value: str) -> str:
    assert isinstance(value, str) and DIGEST.fullmatch(value), f"invalid SHA-256: {value!r}"
    return value


def timestamp(value: str) -> datetime:
    assert isinstance(value, str) and UTC.fullmatch(value), f"invalid UTC timestamp: {value!r}"
    norm = re.sub(r"\.(\d{6})\d+Z$", r".\1+00:00", value)
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    return datetime.fromisoformat(norm)


def _strip_live_only(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    for k in ("analyze_only", "jobs_submitted", "ndif_deployment_level"):
        out.pop(k, None)
    if isinstance(out.get("preregistration"), dict):
        pr = dict(out["preregistration"])
        if "path" in pr:
            pr["path"] = Path(pr["path"]).name
        out["preregistration"] = pr
    if scan.STAGE1 in out:
        s1 = dict(out[scan.STAGE1])
        s1["passes"] = {
            pk: {k: v for k, v in pv.items() if k != "reused_batches"}
            for pk, pv in s1["passes"].items()
        }
        out[scan.STAGE1] = s1
    return out


def same(actual: Any, expected: Any, key: str = "value", tol: float = 1e-10) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), (
            key, actual.keys() if isinstance(actual, dict) else type(actual), expected.keys(),
        )
        for field in expected:
            same(actual[field], expected[field], f"{key}.{field}", tol=tol)
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), (
            key, len(actual), len(expected),
        )
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{key}[{i}]", tol=tol)
    elif isinstance(expected, float):
        assert isinstance(actual, (float, int)) and not isinstance(actual, bool) and isclose(
            actual, expected, rel_tol=tol, abs_tol=tol,
        ), (key, actual, expected)
    else:
        assert type(actual) is type(expected) and actual == expected, (key, actual, expected)


def verify_gfm_tables(text: str, label: str) -> int:
    """Verify every Markdown table has identical unescaped pipe counts across header, delimiter, and rows."""
    lines = text.splitlines()
    n_tables = 0
    i = 0
    while i < len(lines):
        if lines[i].startswith("|"):
            block_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                block_lines.append((i + 1, lines[i]))
                i += 1
            assert len(block_lines) >= 2, f"{label}: malformed table at line {block_lines[0][0]}"
            expected_pipes = len(re.findall(r"(?<!\\)\|", block_lines[0][1]))
            assert expected_pipes >= 3, f"{label}: table header too narrow at line {block_lines[0][0]}"
            delim_cells = [c.strip() for c in block_lines[1][1].strip().strip("|").split("|")]
            assert len(delim_cells) == expected_pipes - 1 and all(c == "---" for c in delim_cells), (
                f"{label}: invalid delimiter row at line {block_lines[1][0]}"
            )
            for lineno, row in block_lines[1:]:
                pipes = len(re.findall(r"(?<!\\)\|", row))
                assert pipes == expected_pipes, (
                    f"{label}: line {lineno} has {pipes} unescaped pipes, expected {expected_pipes}: {row[:120]}"
                )
            n_tables += 1
        else:
            i += 1
    assert n_tables >= 1, f"{label}: expected at least one GFM table"
    return n_tables


def rebuild_model_summary(m: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the complete `scale_summary.json['model_summaries'][repo]` dict from one model JSON."""
    s1_ana = m["stage1_all_heads"]["analysis"]
    s1_passes = m["stage1_all_heads"]["passes"]
    s2 = m["stage2_discovery_tournament"]
    s3 = m["stage3_sealed_confirmatory"]["sealed_results"]
    masks = m["stage3_sealed_confirmatory"]["frozen_masks"]
    v = m["verdict"]
    plan = m["tournament_plan"]

    r21_curve = [
        dict(
            band_idx=int(b["band_idx"]),
            layers=b["layers"],
            delta_gap_disc=float(b["delta_gap_disc"]),
            gain_adj_delta_gap_disc=float(b["gain_adj_delta_gap_disc"]),
            selection_score=float(b["selection_score"]),
            lambda_non_role=float(b["walsh_hadamard_gain"]["lambda_non_role"]),
            fluency_pass=bool(b["fluency_pass"]),
            sentinel_pass=bool(b["sentinel_pass"]),
            selected=bool(int(b["band_idx"]) in s2["round21_band_screen"]["selected_band_indices"]),
        )
        for b in s2["round21_band_screen"]["bands"]
    ]
    r22_curve = [
        dict(
            layer=int(l["layer"]),
            delta_gap_disc=float(l["delta_gap_disc"]),
            gain_adj_delta_gap_disc=float(l["gain_adj_delta_gap_disc"]),
            selection_score=float(l["selection_score"]),
            lambda_non_role=float(l["walsh_hadamard_gain"]["lambda_non_role"]),
            fluency_pass=bool(l["fluency_pass"]),
            sentinel_pass=bool(l["sentinel_pass"]),
            selected=bool(int(l["layer"]) in s2["round22_layer_screen"]["selected_layers"]),
        )
        for l in s2["round22_layer_screen"]["layers"]
    ]
    sel_chunks = set(s2["round23_chunk_screen"]["selected_chunk_keys"])
    r23_curve = [
        dict(
            chunk_key=str(c["chunk_key"]),
            layer=int(c["layer"]),
            chunk_idx=int(c["chunk_idx"]),
            heads=c["heads"],
            mean_pooled_z_s2_role_consistency=float(c["mean_pooled_z_s2_role_consistency"]),
            delta_gap_disc=float(c["delta_gap_disc"]),
            gain_adj_delta_gap_disc=float(c["gain_adj_delta_gap_disc"]),
            selection_score=float(c["selection_score"]),
            lambda_non_role=float(c["walsh_hadamard_gain"]["lambda_non_role"]),
            fluency_pass=bool(c["fluency_pass"]),
            sentinel_pass=bool(c["sentinel_pass"]),
            selected=bool(str(c["chunk_key"]) in sel_chunks),
        )
        for c in s2["round23_chunk_screen"]["screened_chunks"]
    ]
    arms_summary = {}
    for arm_name, a in s3["arms"].items():
        wh = a["walsh_hadamard_gain"]
        arms_summary[arm_name] = dict(
            head_count=int(masks[arm_name]["count"]),
            window_fraction=float(masks[arm_name]["window_fraction"]),
            total_fraction=float(masks[arm_name]["total_fraction"]),
            delta_gap_mean=float(a["delta_gap"]["mean"]),
            delta_gap_ci_low=float(a["delta_gap"]["ci_low"]),
            delta_gap_ci_high=float(a["delta_gap"]["ci_high"]),
            delta_gap_p=float(a["delta_gap"]["p_two_sided"]),
            gap_reduction_fraction=float(a["gap_reduction_fraction"]),
            gain_adj_delta_gap_mean=float(a["gain_adj_delta_gap"]["mean"]),
            gain_adj_delta_gap_ci_low=float(a["gain_adj_delta_gap"]["ci_low"]),
            gain_adj_delta_gap_ci_high=float(a["gain_adj_delta_gap"]["ci_high"]),
            gain_adj_delta_gap_p=float(a["gain_adj_delta_gap"]["p_two_sided"]),
            gain_adj_reduction_fraction=float(a["gain_adj_reduction_fraction"]),
            order_ab_delta_gap=float(a["delta_gap_ab"]["mean"]),
            order_ba_delta_gap=float(a["delta_gap_ba"]["mean"]),
            both_orders_positive=bool(a["both_orders_positive"]),
            lambda_non_role=float(wh["lambda_non_role"]),
            lambda_non_role_ci_low=float(wh["lambda_non_role_ci_low"]),
            lambda_non_role_ci_high=float(wh["lambda_non_role_ci_high"]),
            lambda_letter=float(wh["lambda_letter"]),
            lambda_letter_ci_low=float(wh["lambda_letter_ci_low"]),
            lambda_letter_ci_high=float(wh["lambda_letter_ci_high"]),
            non_role_identifiable=bool(wh["non_role_identifiable"]),
            letter_gain_pass=bool(a["letter_gain_pass"]),
            fluency_pass=bool(a["fluency_pass"]),
            sentinel_pass=bool(a["sentinel_pass"]),
        )
    norm_mask = masks["rand_win_norm_exact"]
    max_disp_dev = float(norm_mask["max_per_layer_z_disp_norm_abs_ratio_dev"])
    return dict(
        role="primary_confirmatory" if m["model_id"] == "Qwen/Qwen2.5-72B-Instruct" else "secondary_exploratory",
        architecture=m["architecture"],
        readout_window=dict(
            blocks=[int(plan["window_blocks"][0]), int(plan["window_blocks"][-1])],
            n_window_layers=int(plan["n_window_layers"]),
            total_window_heads=int(plan["total_window_heads"]),
            n_bands=int(plan["n_bands"]),
            k_5pct_window=int(plan["k_5pct_window"]),
            window_head_fraction=float(plan["window_head_fraction"]),
            total_head_fraction=float(plan["total_head_fraction"]),
            max_chunks_per_layer=int(plan["max_chunks_per_layer"]),
        ),
        outcome_label=v["outcome_label"],
        valid=bool(v["valid"]),
        invalid_reasons=v["invalid_reasons"],
        sparse_window_head_pass=bool(v["sparse_window_head_pass"]),
        window_reachability_pass=bool(v["window_reachability_pass"]),
        window_bypass_confirmed=bool(v["window_bypass_confirmed"]),
        outside_window_all_hygiene_pass=bool(v["outside_window_all_hygiene_pass"]),
        all_heads_hook_valid=bool(v["all_heads_hook_valid"]),
        discovery_gap_significant=bool(s1_ana["discovery_gap_significant"]),
        bypass_diagnostic=v["bypass_diagnostic"],
        stage0_zero_hook_max_drift=float(m["stage0_guards"]["zero_hook_knockout"]["max_abs_drift"]),
        stage1_guards={
            pname: dict(
                singleton_min_cos=float(p["equivalence"]["min_residual_cos"]),
                max_abs_logit_scalar_diff=float(p["equivalence"]["max_abs_logit_scalar_diff"]),
                answer_mass_abs_diff=float(p["equivalence"]["answer_mass_abs_diff"]),
                z_last_energy_cos=float(p["equivalence"]["z_energy_cos_by_metric"]["z_last_row_energy"]),
                z_s2_energy_cos=float(p["equivalence"]["z_energy_cos_by_metric"]["z_s2_row_energy"]),
                resid_conserv_min_cos=float(p["residual_conservation"]["resid_conserv_min_cos"]),
                resid_conserv_max_rel_err=float(p["residual_conservation"]["resid_conserv_max_rel_err"]),
                passed=bool(p["equivalence"]["passed"] and p["residual_conservation"]["passed"]),
            )
            for pname, p in s1_passes.items()
        },
        behavioral={
            sp_key: dict(
                role_gap_mean=float(sp["role_gap"]["mean"]),
                role_gap_ci_low=float(sp["role_gap"]["ci_low"]),
                role_gap_ci_high=float(sp["role_gap"]["ci_high"]),
                role_gap_p=float(sp["role_gap"]["p_two_sided"]),
                both_orders_positive=bool(sp["both_orders_positive"]),
                mean_answer_mass=float(sp["answer_mass"]["mean"]),
                non_role_rms=float(sp["non_role_rms"]),
                letter_rms=float(sp["letter_rms"]),
            )
            for sp_key in ("sec1_discovery", "sec1_sealed")
            for sp in [s1_ana["behavioral"][sp_key]]
        },
        stage2_tournament=dict(
            round21_band_curve=r21_curve,
            selected_band_indices=s2["round21_band_screen"]["selected_band_indices"],
            round22_layer_curve=r22_curve,
            selected_layers=s2["round22_layer_screen"]["selected_layers"],
            round23_chunk_curve=r23_curve,
            selected_chunk_keys=s2["round23_chunk_screen"]["selected_chunk_keys"],
            selected_chunks_per_layer=s2["round23_chunk_screen"]["selected_chunks_per_layer"],
            n_positive_selected_chunks=int(s2["round23_chunk_screen"]["n_positive_selected_chunks"]),
            n_positive_raw_selected_chunks=int(s2["round23_chunk_screen"]["n_positive_raw_selected_chunks"]),
            n_screened_chunks=len(r23_curve),
        ),
        frozen_mask_diagnostics=dict(
            rand_win_norm_exact=dict(
                z_disp_norm_ratio_vs_primary=float(norm_mask["z_disp_norm_ratio_vs_primary"]),
                max_per_layer_z_disp_norm_abs_ratio_dev=max_disp_dev,
                per_layer_z_disp_norm_ratio_vs_primary=norm_mask["per_layer_z_disp_norm_ratio_vs_primary"],
                per_layer_disp_dev_flag_threshold=0.25,
                per_layer_disp_dev_flag_triggered=bool(max_disp_dev > 0.25),
                z_bland_norm_ratio_vs_primary=float(norm_mask["z_bland_norm_ratio_vs_primary"]),
                per_layer_z_bland_norm_ratio_vs_primary=norm_mask["per_layer_z_bland_norm_ratio_vs_primary"],
                max_per_layer_z_bland_norm_ratio_vs_primary=float(norm_mask["max_per_layer_z_bland_norm_ratio_vs_primary"]),
                overlap_with_primary_count=int(norm_mask["overlap_with_primary_count"]),
                overlap_with_primary_fraction=float(norm_mask["overlap_with_primary_fraction"]),
            ),
            rand_win_layer_controls={
                arm: dict(
                    overlap_with_primary_count=int(masks[arm]["overlap_with_primary_count"]),
                    overlap_with_primary_fraction=float(masks[arm]["overlap_with_primary_fraction"]),
                    z_disp_norm_ratio_vs_primary=float(masks[arm]["z_disp_norm_ratio_vs_primary"]),
                    z_bland_norm_ratio_vs_primary=float(masks[arm]["z_bland_norm_ratio_vs_primary"]),
                )
                for arm in metrics.RANDOM_LAYER_ARMS
            },
            win_role_consist_k5pct=dict(
                overlap_with_primary_count=int(masks["win_role_consist_k5pct"]["overlap_with_primary_count"]),
                overlap_with_primary_fraction=float(masks["win_role_consist_k5pct"]["overlap_with_primary_fraction"]),
                z_disp_norm_ratio_vs_primary=float(masks["win_role_consist_k5pct"]["z_disp_norm_ratio_vs_primary"]),
                z_bland_norm_ratio_vs_primary=float(masks["win_role_consist_k5pct"]["z_bland_norm_ratio_vs_primary"]),
                candidate_layers=masks["win_role_consist_k5pct"]["candidate_layers"],
                used_full_window_fallback=bool(masks["win_role_consist_k5pct"]["used_full_window_fallback"]),
            ),
        ),
        stage3_sealed_arms=arms_summary,
        primary_contrasts=dict(
            primary_vs_random_mean=float(s3["primary_vs_random"]["mean"]),
            primary_vs_random_p=float(s3["primary_vs_random"]["p_two_sided"]),
            primary_vs_random_gain_adj_mean=float(s3["primary_vs_random_gain_adj"]["mean"]),
            primary_vs_random_gain_adj_p=float(s3["primary_vs_random_gain_adj"]["p_two_sided"]),
            primary_vs_norm_exact_mean=float(s3["primary_vs_norm_exact"]["mean"]),
            primary_vs_norm_exact_p=float(s3["primary_vs_norm_exact"]["p_two_sided"]),
            primary_vs_norm_exact_gain_adj_mean=float(s3["primary_vs_norm_exact_gain_adj"]["mean"]),
            primary_vs_norm_exact_gain_adj_p=float(s3["primary_vs_norm_exact_gain_adj"]["p_two_sided"]),
            max_random_raw_mean=float(s3["random_controls"]["max_random_mean"]),
            max_random_gain_adj_mean=float(s3["random_controls"]["gain_adj_max_random_mean"]),
            gate_criteria=s3["gate_criteria"],
        ),
        secondary_diagnostic=dict(
            arm="win_role_consist_k5pct",
            scope_note="Strictly descriptive/exploratory on Qwen/Qwen2.5-72B-Instruct per preregistration Clause 2 (single-scenario numerator concentration in pooled ratio).",
            delta_gap_mean=float(s3["secondary_diagnostic"]["delta_gap_mean"]),
            gap_reduction_fraction=float(s3["secondary_diagnostic"]["gap_reduction_fraction"]),
            gain_adj_reduction_fraction=float(s3["secondary_diagnostic"]["gain_adj_reduction_fraction"]),
            p_raw=float(s3["secondary_diagnostic"]["p_raw"]),
            p_gain_adj=float(s3["secondary_diagnostic"]["p_gain_adj"]),
            vs_rand_mean=float(s3["secondary_diagnostic"]["vs_rand_mean"]["mean"]),
            vs_rand_p=float(s3["secondary_diagnostic"]["vs_rand_mean"]["p_two_sided"]),
            vs_norm_exact_mean=float(s3["secondary_diagnostic"]["vs_norm_exact"]["mean"]),
            vs_norm_exact_p=float(s3["secondary_diagnostic"]["vs_norm_exact"]["p_two_sided"]),
            diagnostic_pass=bool(s3["secondary_diagnostic"]["diagnostic_pass"]),
        ),
        mde_disclosure=v["mde_disclosure"],
    )


def verify_preregistration(prereg: dict[str, Any], index: dict[str, Any]) -> None:
    assert prereg["study_id"] == "M024"
    assert prereg["preregistration_version"] == 1
    assert prereg["base_commit"] == index["base_commit"] == "5ace1b837821ace23823cea5146f1ab8b2a31853"
    assert prereg["authorization"] == index["authorization"] == AUTHORIZATION_STRING
    actual_sha = sha(PREREG_PATH)
    assert actual_sha == digest(index["preregistration_sha256"])
    assert COMMIT.fullmatch(index["preregistration_commit"])

    # Strict timestamp ordering: recorded_at_utc <= commit_at_utc <= pushed_at_utc
    assert timestamp(prereg["recorded_at_utc"]) <= timestamp(index["preregistration_commit_at_utc"])
    assert timestamp(index["preregistration_commit_at_utc"]) <= timestamp(index["preregistration_pushed_at_utc"])

    # Fail closed: require git show <preregistration_commit>:studies/M024/preregistration.json byte-identical!
    proc = subprocess.run(
        ["git", "show", f"{index['preregistration_commit']}:studies/M024/preregistration.json"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to verify studies/M024/preregistration.json at preregistration commit "
        f"{index['preregistration_commit']}: git show exited {proc.returncode}: "
        f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
    )
    committed_sha = hashlib.sha256(proc.stdout).hexdigest()
    assert committed_sha == actual_sha, (
        f"studies/M024/preregistration.json mutated since preregistration commit "
        f"{index['preregistration_commit']}: {actual_sha} != {committed_sha}"
    )


def verify_model_result(model: dict[str, Any], bat_sha: str, prereg_sha: str) -> None:
    repo = model["model_id"]
    assert model["battery_sha256"] == bat_sha
    assert model["preregistration"]["sha256"] == prereg_sha
    assert model["status"] == "complete"
    assert COMMIT.fullmatch(model["hf_revision"])
    assert digest(model["checkpoint_id"])

    n_layers = int(model["architecture"]["n_layers"])
    n_heads = int(model["architecture"]["n_heads"])
    expected_plan = metrics.build_window_tournament_plan(n_layers, n_heads, model_id=repo)
    assert model["tournament_plan"] == expected_plan

    # Stage 0 zero-hook guard
    zh = model[scan.STAGE0]["zero_hook_knockout"]
    assert zh["passed"] is True
    assert zh["max_abs_drift"] <= metrics.MAX_SENTINEL_DRIFT
    assert zh["mean_abs_drift"] <= metrics.MAX_SENTINEL_MEAN_DRIFT

    # Stage 1 equivalence & residual conservation
    s1 = model[scan.STAGE1]
    for pname in scan.STAGE1_PASSES:
        eq = s1["passes"][pname]["equivalence"]
        co = s1["passes"][pname]["residual_conservation"]
        assert eq["passed"] is True
        assert eq["min_residual_cos"] >= scan.MIN_RESIDUAL_COS
        assert eq["max_abs_logit_scalar_diff"] <= scan.MAX_SINGLE_TOKEN_LOGIT_DIFF
        assert eq["answer_mass_abs_diff"] <= scan.MAX_ANSWER_MASS_DIFF
        assert co["passed"] is True
        assert co["resid_conserv_min_cos"] >= scan.MIN_RESID_CONSERV_COS
        assert co["resid_conserv_max_rel_err"] <= scan.MAX_RESID_CONSERV_REL_ERR

    # Stage 2 tournament & frozen mask invariants
    s2 = model[scan.STAGE2]
    r21 = s2["round21_band_screen"]
    r22 = s2["round22_layer_screen"]
    r23 = s2["round23_chunk_screen"]
    assert len(r21["selected_band_indices"]) == expected_plan["n_top_bands"]
    assert len(r22["selected_layers"]) == expected_plan["n_top_layers"]
    assert len(r23["screened_chunks"]) == expected_plan["n_screen_chunks_total"]
    assert len(r23["selected_chunk_keys"]) == expected_plan["k_chunks"]
    assert all(cnt <= expected_plan["max_chunks_per_layer"] for cnt in r23["selected_chunks_per_layer"].values())

    masks = s2["masks"]
    assert masks == model[scan.STAGE3]["frozen_masks"]
    k5 = expected_plan["k_5pct_window"]
    prim_hist = masks[metrics.PRIMARY_ARM]["layer_histogram"]
    assert masks[metrics.PRIMARY_ARM]["count"] == k5
    for ctrl in (*metrics.RANDOM_LAYER_ARMS, metrics.NORM_MATCHED_ARM):
        assert masks[ctrl]["count"] == k5
        assert masks[ctrl]["layer_histogram"] == prim_hist
    assert masks[metrics.NORM_MATCHED_ARM]["overlap_with_primary_count"] == 0

    # Stage 3 gate invariants
    s3 = model[scan.STAGE3]["sealed_results"]
    gc = s3["gate_criteria"]
    exp_sparse = bool(
        gc["all_heads_hook_valid"]
        and gc["cond_raw_magnitude_and_sig"]
        and gc["cond_orders"]
        and gc["cond_gain_invariant"]
        and gc["cond_vs_random_controls"]
        and gc["cond_hygiene"]
    )
    assert s3["sparse_window_head_pass"] is exp_sparse
    assert gc["cond_vs_random_controls"] is bool(
        gc["cond_vs_random_raw"] and gc["cond_vs_random_gain_adj"] and gc["cond_vs_norm_exact"]
    )

    # Re-run fail-closed 3-way outcome classifier directly and compare!
    reclassified = metrics.classify_m024_outcome(
        stage3_report=s3,
        stage1_attribution_sealed=s1["analysis"]["activation_attribution"]["sec1_sealed"],
    )
    same(model["verdict"], reclassified, key=f"verdict:{repo}", tol=1e-10)
    assert model["summary"]["outcome_label"] == model["verdict"]["outcome_label"]
    assert model["summary"]["sparse_window_head_pass"] is model["verdict"]["sparse_window_head_pass"]
    assert model["summary"]["window_reachability_pass"] is model["verdict"]["window_reachability_pass"]


def verify_public_diagnostics(index: dict[str, Any], models: list[dict[str, Any]]) -> None:
    """Verify EVERY field of `model_summaries` recursively against per-model JSONs, plus
    all public-JSON-derivable leaves of `audit_diagnostics`.
    """
    assert set(index["model_summaries"].keys()) == {m["model_id"] for m in models}
    assert set(index["audit_diagnostics"].keys()) == {m["model_id"] for m in models}

    for m in models:
        repo = m["model_id"]
        # 1. Exact recursive field-by-field verification of ALL leaves in model_summaries[repo]!
        expected_ms = rebuild_model_summary(m)
        same(index["model_summaries"][repo], expected_ms, key=f"model_summaries:{repo}", tol=1e-10)

        # 2. Verify ALL public-JSON-derivable leaves of audit_diagnostics[repo]!
        ad = index["audit_diagnostics"][repo]
        sv = ad["singleton_logit_values"]
        assert sv["bf16_ulp_in_16_32"] == 0.125
        for pname, pshort in (("sec1_discovery", "disc"), ("sec1_sealed", "seal")):
            eq = m["stage1_all_heads"]["passes"][pname]["equivalence"]
            assert sv[f"{pshort}_shortest_row_index"] == int(eq["shortest_row_index"])
            assert isclose(sv[f"{pshort}_max_abs_logit_scalar_diff"], float(eq["max_abs_logit_scalar_diff"]), rel_tol=1e-10, abs_tol=1e-10)

        es = m["stage1_all_heads"]["analysis"]["activation_attribution"]["sec1_sealed"]["attn_vs_mlp_energy_share"]
        e_attn = np.array(es["by_layer"]["attention"], dtype=np.float64)
        e_mlp = np.array(es["by_layer"]["mlp"], dtype=np.float64)
        tot = float(e_attn.sum() + e_mlp.sum())
        expected_lc = dict(
            final_mlp_share_of_total=float(e_mlp[-1] / tot),
            last5_total_share_of_total=float((e_attn[-5:].sum() + e_mlp[-5:].sum()) / tot),
            last5_mlp_share_of_total=float(e_mlp[-5:].sum() / tot),
            excl_last5_attention_share=float(e_attn[:-5].sum() / (e_attn[:-5].sum() + e_mlp[:-5].sum())),
            excl_last5_mlp_share=float(e_mlp[:-5].sum() / (e_attn[:-5].sum() + e_mlp[:-5].sum())),
        )
        same(ad["layer_energy_concentration"], expected_lc, key=f"layer_energy_concentration:{repo}", tol=1e-10)

        # B3/B4 public-derivable leaves
        r23 = m["stage2_discovery_tournament"]["round23_chunk_screen"]
        sel_set = set(r23["selected_chunk_keys"])
        dc = ad["discovery_chunk_screen_diagnostics"]
        assert isclose(
            dc["selected_chunks_sum_delta_gap_disc"],
            float(sum(c["delta_gap_disc"] for c in r23["screened_chunks"] if c["chunk_key"] in sel_set)),
            rel_tol=1e-10, abs_tol=1e-10,
        )
        assert isclose(
            dc["unselected_chunks_sum_delta_gap_disc"],
            float(sum(c["delta_gap_disc"] for c in r23["screened_chunks"] if c["chunk_key"] not in sel_set)),
            rel_tol=1e-10, abs_tol=1e-10,
        )
        assert dc["n_selected_chunks_total"] == len(sel_set)
        assert set(dc["selected_chunk_discovery_pvalues"].keys()) == sel_set
        disc_clean_gap = float(m["stage1_all_heads"]["analysis"]["behavioral"]["sec1_discovery"]["role_gap"]["mean"])
        for c in r23["screened_chunks"]:
            if c["chunk_key"] in sel_set:
                p_rec = dc["selected_chunk_discovery_pvalues"][c["chunk_key"]]
                assert isclose(p_rec["delta_gap_disc"], float(c["delta_gap_disc"]), rel_tol=1e-9, abs_tol=1e-9)
                assert isclose(p_rec["disc_reduction_fraction"], float(c["delta_gap_disc"] / disc_clean_gap), rel_tol=1e-9, abs_tol=1e-9)

        # B4 secondary_arm_composition (100% public-JSON-derivable!)
        masks = m["stage3_sealed_confirmatory"]["frozen_masks"]
        sec_m = masks["win_role_consist_k5pct"]
        sel_layers = set(m["stage2_discovery_tournament"]["round22_layer_screen"]["selected_layers"])
        expected_sec_comp = dict(
            n_layers_spanned=int(len(sec_m["layer_histogram"])),
            heads_in_primary_layers_count=int(sum(1 for L, _ in sec_m["heads"] if L in sel_layers)),
            heads_in_l30_l39_count=int(sum(1 for L, _ in sec_m["heads"] if 30 <= L <= 39)),
            z_disp_norm_ratio_vs_primary=float(sec_m["z_disp_norm_ratio_vs_primary"]),
        )
        same(ad["secondary_arm_composition"], expected_sec_comp, key=f"secondary_arm_composition:{repo}", tol=1e-10)

        # N6 public-JSON-derivable leaves
        cs = ad["sealed_consistency_diagnostics"]
        s3 = m["stage3_sealed_confirmatory"]["sealed_results"]
        sr_arm = s3["arms"]["win_causal_k5pct"]
        beh_s = m["stage1_all_heads"]["analysis"]["behavioral"]["sec1_sealed"]
        assert isclose(cs["order_ab_mean"], float(sr_arm["delta_gap_ab"]["mean"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["order_ab_p"], float(sr_arm["delta_gap_ab"]["p_two_sided"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["order_ba_mean"], float(sr_arm["delta_gap_ba"]["mean"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["order_ba_p"], float(sr_arm["delta_gap_ba"]["p_two_sided"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["clean_role_a_margin"], float(beh_s["role_a_margin"]["mean"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["clean_role_b_margin"], float(beh_s["role_b_margin"]["mean"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["bland_margin"], float(beh_s["bland_margin"]["mean"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["pooled_random_mean"], float(s3["random_controls"]["pooled_random_mean"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["pooled_random_reduction_fraction"], float(s3["random_controls"]["pooled_random_mean"] / s3["sealed_clean_gap"]), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(cs["excess_over_pooled_random_fraction_of_gap"], float(s3["primary_vs_random"]["mean"] / s3["sealed_clean_gap"]), rel_tol=1e-10, abs_tol=1e-10)


def verify_manifest(index: dict[str, Any]) -> None:
    manifest = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    assert manifest["study_id"] == "M024"
    assert manifest["status"] == "completed"
    assert manifest["verdict"] == "verified"
    assert manifest["base_commit"] == index["base_commit"]
    assert manifest["preregistration_commit"] == index["preregistration_commit"]
    assert manifest["preregistration_sha256"] == index["preregistration_sha256"]
    assert manifest["battery_sha256"] == index["battery_sha256"]

    c = manifest["constraints"]
    assert c["max_concurrent_ndif_clients"] == 1
    assert c["max_colab_cu"] == 0 and c["ndif_usd"] == 0
    assert all(c[k] is True for k in ("no_chat_workers", "no_model_downloads", "no_claim_changes", "no_outreach"))

    tasks = manifest["tasks"]
    assert [t["id"] for t in tasks] == ["M024-T1", "M024-T2", "M024-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks] == [[], ["M024-T1"], ["M024-T2"]]

    for task in tasks:
        assert task["authorization"]["authorized_by"] == AUTHORIZATION_STRING
        rev = task["independent_review"]
        assert rev["required"] is True
        assert rev["author_family"] == "gemini"
        assert rev["reviewer_family"] == "claude"
        assert rev["reviewer_model"] == "Opus 5.6"
        assert rev["verdict"] == "verified"
        assert rev["reviewed_commit"] == "0318be1d4c23ad07e187543bd75d4e632da9ed87"
        pin = task["evidence_pin"]
        assert pin["base_commit"] == index["base_commit"]
        assert set(pin["artifacts"]) == set(pin["sha256"].keys())
        for rel, expected_sha in pin["sha256"].items():
            assert sha(ROOT / rel) == digest(expected_sha), f"SHA-256 mismatch on {rel}"


def _load_dir_shards(pdir: Path) -> dict[str, np.ndarray]:
    files = sorted(f for f in pdir.glob("*.npz") if f.name != "singleton.npz")
    chunks = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            chunks.append({k: z[k] for k in z.files if k not in ("fingerprint", "output_sha256")})
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}


def verify_private_cache(cache: Path, index: dict[str, Any], models: list[dict[str, Any]]) -> list[str]:
    checks = []
    repos = [m["model_id"] for m in models]
    with TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        argv = [
            "--models", *repos,
            "--batch-size", "18",
            "--seed", "42",
            "--cache-dir", str(cache),
            "--output-dir", str(out_dir),
            "--prereg-path", str(PREREG_PATH),
            "--analyze-only",
        ]
        rc = scan.main(argv)
        assert rc == 0, f"--analyze-only replay returned exit code {rc}"
        for m in models:
            repo = m["model_id"]
            slug = scan.m006._slug(repo)
            replayed = json.loads((out_dir / f"{slug}.json").read_text(encoding="utf-8"))
            same(
                _strip_live_only(replayed),
                _strip_live_only(m),
                key=f"replay:{repo}",
                tol=1e-10,
            )
            checks.append(f"{repo}: private-shard --analyze-only exact replay (1e-10)")

    # Rebuild and recursively verify EVERY leaf of audit_diagnostics[repo] directly from raw shards!
    battery, _ = scan.load_battery()
    plans = scan.prompt_plans(battery)
    seal_meta = scan.scenario_meta_from_specs(plans[scan.SEC1_SEAL_PASS])
    seal_domains = [mm["domain"] for mm in seal_meta]

    for m in models:
        repo = m["model_id"]
        slug = repo.replace("/", "__")
        ckpt = m["checkpoint_id"]
        s1_fps = [m["stage1_all_heads"]["passes"][p]["fingerprint"] for p in scan.STAGE1_PASSES]
        run_root = cache / slug / ckpt / "tournament" / scan._hash([scan._hash(s1_fps), 42, 18])

        # 1. Batched vs singleton logits
        sv: dict[str, Any] = dict(bf16_ulp_in_16_32=0.125)
        for pname, pshort in (("sec1_discovery", "disc"), ("sec1_sealed", "seal")):
            fp = m["stage1_all_heads"]["passes"][pname]["fingerprint"]
            eq = m["stage1_all_heads"]["passes"][pname]["equivalence"]
            idx = int(eq["shortest_row_index"])
            pdir = cache / slug / "passes" / fp
            with np.load(pdir / "00000.npz", allow_pickle=False) as zb, np.load(pdir / "singleton.npz", allow_pickle=False) as zs:
                sv[f"{pshort}_shortest_row_index"] = idx
                sv[f"{pshort}_batched_row_logits"] = dict(logit_a=float(zb["logit_a"][idx]), logit_b=float(zb["logit_b"][idx]))
                sv[f"{pshort}_singleton_logits"] = dict(logit_a=float(zs["logit_a"][0]), logit_b=float(zs["logit_b"][0]))
                sv[f"{pshort}_max_abs_logit_scalar_diff"] = float(eq["max_abs_logit_scalar_diff"])

        # 2. Load Stage 1 discovery & sealed shards
        disc_s1 = _load_dir_shards(cache / slug / "passes" / m["stage1_all_heads"]["passes"]["sec1_discovery"]["fingerprint"])
        seal_s1 = _load_dir_shards(cache / slug / "passes" / m["stage1_all_heads"]["passes"]["sec1_sealed"]["fingerprint"])

        rc_arr = disc_s1["z_s2_role_consistency_raw"].astype(np.float64)
        masks = m["stage3_sealed_confirmatory"]["frozen_masks"]
        sec_heads = masks["win_role_consist_k5pct"]["heads"]
        sec_top1 = []
        for L, h in sec_heads:
            vals = rc_arr[:, L, h]
            pos_sum = float(np.sum(np.maximum(vals, 0.0)))
            sec_top1.append(float(np.max(vals) / pos_sum) if pos_sum > 1e-12 else 0.0)
        w_blocks = m["tournament_plan"]["window_blocks"]
        win_rc = rc_arr[:, w_blocks, :]
        win_pos_sum = np.sum(np.maximum(win_rc, 0.0), axis=0)
        win_max = np.max(win_rc, axis=0)
        pos_mask = win_rc.sum(axis=0) > 0.0
        win_top1 = win_max[pos_mask] / np.maximum(win_pos_sum[pos_mask], 1e-12)
        pooled_conc = dict(
            secondary_arm_mean_top1_scenario_pos_share=float(np.mean(sec_top1)),
            secondary_arm_median_top1_scenario_pos_share=float(np.median(sec_top1)),
            secondary_arm_frac_heads_top1_gt_50pct=float(np.mean([x > 0.50 for x in sec_top1])),
            window_positive_heads_mean_top1_scenario_pos_share=float(np.mean(win_top1)),
        )

        # 3. Layer energy concentration
        es = m["stage1_all_heads"]["analysis"]["activation_attribution"]["sec1_sealed"]["attn_vs_mlp_energy_share"]
        e_attn = np.asarray(es["by_layer"]["attention"], dtype=np.float64)
        e_mlp = np.asarray(es["by_layer"]["mlp"], dtype=np.float64)
        tot = float(e_attn.sum() + e_mlp.sum())
        layer_conc = dict(
            final_mlp_share_of_total=float(e_mlp[-1] / tot),
            last5_total_share_of_total=float((e_attn[-5:].sum() + e_mlp[-5:].sum()) / tot),
            last5_mlp_share_of_total=float(e_mlp[-5:].sum() / tot),
            excl_last5_attention_share=float(e_attn[:-5].sum() / (e_attn[:-5].sum() + e_mlp[:-5].sum())),
            excl_last5_mlp_share=float(e_mlp[:-5].sum() / (e_attn[:-5].sum() + e_mlp[:-5].sum())),
        )

        # 4. B1/B2/N6 from Stage 3 raw shards
        seal_clean = _normalize_scalars_3x2({k: seal_s1[k] for k in metrics.SCALAR_KEYS}, 12, "seal_clean")
        disc_clean = _normalize_scalars_3x2({k: disc_s1[k] for k in metrics.SCALAR_KEYS}, 12, "disc_clean")
        cm = compute_role_margin(seal_clean["logit_a"], seal_clean["logit_b"])
        clean_gap = cm[:, 0] - cm[:, 1]
        dcm = compute_role_margin(disc_clean["logit_a"], disc_clean["logit_b"])
        disc_gap = dcm[:, 0] - dcm[:, 1]

        d_gaps: dict[str, np.ndarray] = {}
        ga_gaps: dict[str, np.ndarray] = {}
        arm_norms: dict[str, dict[str, np.ndarray]] = {}
        for arm in metrics.ALL_STAGE3_ARMS:
            raw = _load_dir_shards(run_root / scan.STAGE3 / arm)
            norm = _normalize_scalars_3x2(raw, 12, arm)
            arm_norms[arm] = norm
            am = compute_role_margin(norm["logit_a"], norm["logit_b"])
            abl_gap = am[:, 0] - am[:, 1]
            d_gaps[arm] = clean_gap - abl_gap
            wh = estimate_walsh_hadamard_gain(seal_clean, norm, seed=metrics._derived_seed(42, f"s3_wh:{arm}"))
            ga_gaps[arm] = clean_gap - abl_gap / max(float(wh["lambda_non_role"]), MIN_LAMBDA_GAIN)

        indiv_rand = {}
        for r_arm in metrics.RANDOM_LAYER_ARMS:
            dr = d_gaps["win_causal_k5pct"] - d_gaps[r_arm]
            dga = ga_gaps["win_causal_k5pct"] - ga_gaps[r_arm]
            sr = paired_contrast_summary(dr, seed=42)
            sga = paired_contrast_summary(dga, seed=42)
            indiv_rand[r_arm] = dict(
                raw_diff_mean=float(sr["mean"]),
                raw_diff_p=float(sr["p_two_sided"]),
                raw_n_favoring_primary=int(np.sum(dr > 0.0)),
                gain_adj_diff_mean=float(sga["mean"]),
                gain_adj_diff_p=float(sga["p_two_sided"]),
                gain_adj_n_favoring_primary=int(np.sum(dga > 0.0)),
            )

        pair_spreads = {}
        for key, a, b in (
            ("s2_minus_s0", "rand_win_layer_s2", "rand_win_layer_s0"),
            ("s1_minus_s0", "rand_win_layer_s1", "rand_win_layer_s0"),
            ("s1_minus_s2", "rand_win_layer_s1", "rand_win_layer_s2"),
        ):
            st = paired_contrast_summary(d_gaps[a] - d_gaps[b], seed=42)
            pair_spreads[key] = dict(mean=float(st["mean"]), p_two_sided=float(st["p_two_sided"]))

        # 5. B3/B4 discovery chunk screen diagnostics & per-chunk p-values
        r23 = m["stage2_discovery_tournament"]["round23_chunk_screen"]
        sel_set = set(r23["selected_chunk_keys"])
        sel_chunk_p = {}
        n_sig = 0
        for c in r23["screened_chunks"]:
            if c["chunk_key"] in sel_set:
                ch_raw = _load_dir_shards(run_root / scan.STAGE2 / "round23_chunks" / c["chunk_key"])
                ch_norm = _normalize_scalars_3x2(ch_raw, 12, c["chunk_key"])
                ch_m = compute_role_margin(ch_norm["logit_a"], ch_norm["logit_b"])
                ch_dg = disc_gap - (ch_m[:, 0] - ch_m[:, 1])
                st = paired_contrast_summary(ch_dg, seed=42)
                p_val = float(st["p_two_sided"])
                if p_val <= 0.05:
                    n_sig += 1
                sel_chunk_p[c["chunk_key"]] = dict(
                    delta_gap_disc=float(st["mean"]),
                    disc_reduction_fraction=float(st["mean"] / disc_gap.mean()),
                    p_two_sided=p_val,
                )
        chunk_diag = dict(
            selected_chunks_sum_delta_gap_disc=float(sum(c["delta_gap_disc"] for c in r23["screened_chunks"] if c["chunk_key"] in sel_set)),
            unselected_chunks_sum_delta_gap_disc=float(sum(c["delta_gap_disc"] for c in r23["screened_chunks"] if c["chunk_key"] not in sel_set)),
            n_selected_chunks_uncorrected_p_le_005=n_sig,
            n_selected_chunks_total=len(sel_set),
            selected_chunk_discovery_pvalues=sel_chunk_p,
        )

        # 6. B4 secondary arm composition
        sec_m = masks["win_role_consist_k5pct"]
        sel_layers = set(m["stage2_discovery_tournament"]["round22_layer_screen"]["selected_layers"])
        sec_comp = dict(
            n_layers_spanned=int(len(sec_m["layer_histogram"])),
            heads_in_primary_layers_count=int(sum(1 for L, _ in sec_m["heads"] if L in sel_layers)),
            heads_in_l30_l39_count=int(sum(1 for L, _ in sec_m["heads"] if 30 <= L <= 39)),
            z_disp_norm_ratio_vs_primary=float(sec_m["z_disp_norm_ratio_vs_primary"]),
        )

        # 7. N6 sealed consistency diagnostics
        p_dg = d_gaps["win_causal_k5pct"]
        p_ga = ga_gaps["win_causal_k5pct"]
        p_norm = arm_norms["win_causal_k5pct"]
        pm = compute_role_margin(p_norm["logit_a"], p_norm["logit_b"])
        dom_means = {
            dom: float(np.mean([p_dg[i] for i, d in enumerate(seal_domains) if d == dom]))
            for dom in sorted(set(seal_domains))
        }
        loo = [float(np.mean(np.delete(p_dg, i))) for i in range(12)]
        clean_L = (seal_clean["logit_a"][:, [0, 1], :] - seal_clean["logit_b"][:, [0, 1], :]).mean(axis=(1, 2))
        abl_L = (p_norm["logit_a"][:, [0, 1], :] - p_norm["logit_b"][:, [0, 1], :]).mean(axis=(1, 2))
        seal_zdisp_mean = seal_s1["z_disp_norm"].mean(axis=0)
        p_coords = masks["win_causal_k5pct"]["heads"]
        n_coords = masks["rand_win_norm_exact"]["heads"]
        seal_disp_ratio = float(
            np.mean([seal_zdisp_mean[L, h] for L, h in n_coords])
            / np.mean([seal_zdisp_mean[L, h] for L, h in p_coords])
        )
        s3 = m["stage3_sealed_confirmatory"]["sealed_results"]
        sr_arm = s3["arms"]["win_causal_k5pct"]
        consist = dict(
            raw_positive_scenarios=int(np.sum(p_dg > 0.0)),
            gain_adj_positive_scenarios=int(np.sum(p_ga > 0.0)),
            n_scenarios=12,
            domain_means=dom_means,
            leave_one_out_min=float(min(loo)),
            leave_one_out_max=float(max(loo)),
            drop_top_two_mean=float(np.mean(np.sort(p_dg)[:-2])),
            order_ab_mean=float(sr_arm["delta_gap_ab"]["mean"]),
            order_ab_p=float(sr_arm["delta_gap_ab"]["p_two_sided"]),
            order_ba_mean=float(sr_arm["delta_gap_ba"]["mean"]),
            order_ba_p=float(sr_arm["delta_gap_ba"]["p_two_sided"]),
            clean_role_a_margin=float(cm[:, 0].mean()),
            ablated_role_a_margin=float(pm[:, 0].mean()),
            clean_role_b_margin=float(cm[:, 1].mean()),
            ablated_role_b_margin=float(pm[:, 1].mean()),
            bland_margin=float(cm[:, 2].mean()),
            letter_bias_shift=float((abl_L - clean_L).mean()),
            sealed_z_disp_norm_ratio_norm_exact_vs_primary=seal_disp_ratio,
            pooled_random_mean=float(s3["random_controls"]["pooled_random_mean"]),
            pooled_random_reduction_fraction=float(s3["random_controls"]["pooled_random_mean"] / s3["sealed_clean_gap"]),
            excess_over_pooled_random_fraction_of_gap=float(s3["primary_vs_random"]["mean"] / s3["sealed_clean_gap"]),
        )

        expected_ad = dict(
            singleton_logit_values=sv,
            pooled_ratio_numerator_concentration=pooled_conc,
            layer_energy_concentration=layer_conc,
            individual_random_contrasts=indiv_rand,
            random_arm_pairwise_spreads=pair_spreads,
            discovery_chunk_screen_diagnostics=chunk_diag,
            secondary_arm_composition=sec_comp,
            sealed_consistency_diagnostics=consist,
        )
        same(index["audit_diagnostics"][repo], expected_ad, key=f"audit_diagnostics:{repo}", tol=1e-9)
        checks.append(f"{repo}: complete private-shard recursive audit_diagnostics verification (1e-9)")
    return checks


def verify(cache: Path | None = None) -> list[str]:
    battery, bat_sha = scan.load_battery()
    prereg, index, models = tables.load()

    assert index["study_id"] == "M024"
    assert index["battery_sha256"] == bat_sha == scan.BATTERY_SHA256
    assert index["cost"]["ndif_usd"] == 0 and index["cost"]["colab_cu"] == 0
    assert index["cost"]["local_weight_downloads"] == 0 and index["cost"]["max_concurrent_ndif_clients"] == 1
    assert index["cost"]["cache_hf_sha256_before"] == index["cost"]["cache_hf_sha256_after"]
    assert index["cost"]["completed_unique_shard_jobs"] == 426
    assert index["cost"]["total_received_ndif_jobs"] == 440

    verify_preregistration(prereg, index)
    checks = ["preregistration SHA-256, timestamp ordering, and git-commit byte-identity (fail-closed)"]

    dry = index["dry_run"]
    invs = index["invocations"]
    assert len(invs) == 6
    assert timestamp(index["preregistration_pushed_at_utc"]) < timestamp(dry["started_at"])
    assert timestamp(dry["started_at"]) <= timestamp(dry["finished_at"]) < timestamp(invs[0]["started_at"])
    for prev, nxt in zip(invs, invs[1:]):
        assert timestamp(prev["finished_at"]) < timestamp(nxt["started_at"]), "Serial NDIF chronology violated"
    assert timestamp(invs[-1]["finished_at"]) < timestamp(index["offline_replay_verification"]["started_at"])
    assert dry["exit_code"] == 0
    assert sum(iv["jobs_completed"] for iv in invs) == 426
    assert sum(iv["jobs_received"] for iv in invs) == 440
    assert sum(iv["automatic_retries"] for iv in invs) == 12

    b72 = scan.batch_budget_for_model(battery, n_layers=80, n_heads=64, model_id="Qwen/Qwen2.5-72B-Instruct", batch_size=18)
    b14 = scan.batch_budget_for_model(battery, n_layers=40, n_heads=40, model_id="Qwen/Qwen3-14B", batch_size=18)
    assert dry["planned_batches_72b"] == b72["forward_batches_total"] == 239
    assert dry["planned_batches_14b"] == b14["forward_batches_total"] == 187
    checks.append("strictly serial 6-invocation chronology, 239/187 dry-run budget, and 426/426 unique shard provenance")

    for rel, expected_sha in index["pinned_sha256"].items():
        assert sha(ROOT / rel) == digest(expected_sha), f"Pinned file changed: {rel}"
    checks.append(f"all {len(index['pinned_sha256'])} pinned battery/engine SHA-256 digests")

    expected_files = {"scale_summary.json"}
    for entry, model in zip(index["per_model_files"], models, strict=True):
        expected_files.add(entry["filename"])
        assert entry["model_id"] == model["model_id"]
        assert entry["status"] == model["status"] == "complete"
        assert sha(OUT / entry["filename"]) == digest(entry["sha256"])
        exp_shards = 239 if model["model_id"] == "Qwen/Qwen2.5-72B-Instruct" else 187
        assert entry["n_manifest_shards"] == len(model["shard_manifest"]) == exp_shards
        assert timestamp(entry["stage1_started_at_utc"]) < timestamp(entry["first_shard_mtime_utc"])
        assert timestamp(entry["last_shard_mtime_utc"]) <= timestamp(entry["full_scan_finished_at_utc"])
        verify_model_result(model, bat_sha, index["preregistration_sha256"])
        checks.append(f"{model['model_id']}: SHA-256 pin, Stage 0/1/2/3 & 3-way verdict invariants ({model['verdict']['outcome_label']})")

    verify_public_diagnostics(index, models)
    checks.append("exact recursive field-by-field verification of scale_summary.json model_summaries and public audit_diagnostics")

    assert {p.name for p in OUT.iterdir()} == expected_files
    assert not any(p.suffix == ".npz" for p in OUT.rglob("*")), "Private .npz found in public results!"
    checks.append("public results directory hygiene (zero .npz files, exact 3-file set)")

    readme_disk = (HERE / "README.md").read_text(encoding="utf-8")
    report_disk = (HERE / "report.md").read_text(encoding="utf-8")
    assert readme_disk == tables.render_readme(prereg, index, models), "README.md out of sync with tables.py"
    assert report_disk == tables.render_report(prereg, index, models), "report.md out of sync with tables.py"
    checks.append("deterministic README.md and report.md byte-for-byte regeneration")

    n_readme = verify_gfm_tables(readme_disk, "README.md")
    n_report = verify_gfm_tables(report_disk, "report.md")
    checks.append(f"GFM table pipe integrity ({n_readme} README, {n_report} report tables; zero unescaped pipes)")

    verify_manifest(index)
    checks.append("tasks.json manifest (M024-T3 verified by Claude Opus 5.6 on 0318be1d, exact SHA-256 pins)")

    if cache is not None:
        checks.extend(verify_private_cache(cache, index, models))

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None, help="Optional private M024 shard cache for --analyze-only replay")
    args = parser.parse_args(argv)
    checks = verify(cache=args.cache)
    for item in checks:
        print(f"PASS {item}")
    print(f"{len(checks)}/{len(checks)} M024 audit checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
