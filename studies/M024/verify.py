"""Verify M024 preregistration, chronology, guards, invariants, GFM tables, and offline replay."""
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
        assert isinstance(actual, (float, int)) and isclose(actual, expected, rel_tol=tol, abs_tol=tol), (
            key, actual, expected,
        )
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
    """Verify ALL public-JSON-derivable fields of model_summaries & audit_diagnostics."""
    for m in models:
        repo = m["model_id"]
        ms = index["model_summaries"][repo]
        ad = index["audit_diagnostics"][repo]
        s2 = m["stage2_discovery_tournament"]
        s3 = m["stage3_sealed_confirmatory"]["sealed_results"]
        masks = m["stage3_sealed_confirmatory"]["frozen_masks"]

        assert ms["outcome_label"] == m["verdict"]["outcome_label"]
        assert ms["sparse_window_head_pass"] is m["verdict"]["sparse_window_head_pass"]
        assert ms["window_reachability_pass"] is m["verdict"]["window_reachability_pass"]
        assert ms["discovery_gap_significant"] is bool(m["stage1_all_heads"]["analysis"]["discovery_gap_significant"])

        # Verify Stage 2 summary fields
        t2 = ms["stage2_tournament"]
        assert t2["selected_band_indices"] == s2["round21_band_screen"]["selected_band_indices"]
        assert t2["selected_layers"] == s2["round22_layer_screen"]["selected_layers"]
        assert t2["selected_chunk_keys"] == s2["round23_chunk_screen"]["selected_chunk_keys"]
        assert t2["n_positive_selected_chunks"] == s2["round23_chunk_screen"]["n_positive_selected_chunks"]
        assert len(t2["round21_band_curve"]) == len(s2["round21_band_screen"]["bands"])
        assert len(t2["round22_layer_curve"]) == len(s2["round22_layer_screen"]["layers"])
        assert len(t2["round23_chunk_curve"]) == len(s2["round23_chunk_screen"]["screened_chunks"])

        # Verify ALL 9 Stage 3 arms in model_summaries match per-model JSON exactly
        assert set(ms["stage3_sealed_arms"].keys()) == set(metrics.ALL_STAGE3_ARMS)
        for arm_name in metrics.ALL_STAGE3_ARMS:
            sa = ms["stage3_sealed_arms"][arm_name]
            ra = s3["arms"][arm_name]
            assert sa["head_count"] == masks[arm_name]["count"]
            assert isclose(sa["delta_gap_mean"], ra["delta_gap"]["mean"], rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(sa["gap_reduction_fraction"], ra["gap_reduction_fraction"], rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(sa["gain_adj_reduction_fraction"], ra["gain_adj_reduction_fraction"], rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(sa["delta_gap_p"], ra["delta_gap"]["p_two_sided"], rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(sa["gain_adj_delta_gap_p"], ra["gain_adj_delta_gap"]["p_two_sided"], rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(sa["lambda_non_role"], ra["walsh_hadamard_gain"]["lambda_non_role"], rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(sa["lambda_letter"], ra["walsh_hadamard_gain"]["lambda_letter"], rel_tol=1e-10, abs_tol=1e-10)
            assert sa["fluency_pass"] is ra["fluency_pass"]
            assert sa["sentinel_pass"] is ra["sentinel_pass"]

        # Verify primary contrasts & random control overlaps
        pc = ms["primary_contrasts"]
        assert isclose(pc["primary_vs_random_mean"], s3["primary_vs_random"]["mean"], rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(pc["primary_vs_random_p"], s3["primary_vs_random"]["p_two_sided"], rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(pc["primary_vs_norm_exact_mean"], s3["primary_vs_norm_exact"]["mean"], rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(pc["primary_vs_norm_exact_p"], s3["primary_vs_norm_exact"]["p_two_sided"], rel_tol=1e-10, abs_tol=1e-10)
        assert pc["gate_criteria"] == s3["gate_criteria"]
        for r_arm in metrics.RANDOM_LAYER_ARMS:
            rc = ms["frozen_mask_diagnostics"]["rand_win_layer_controls"][r_arm]
            assert rc["overlap_with_primary_count"] == masks[r_arm]["overlap_with_primary_count"]
            assert isclose(rc["overlap_with_primary_fraction"], masks[r_arm]["overlap_with_primary_fraction"], rel_tol=1e-10, abs_tol=1e-10)

        norm_m = masks["rand_win_norm_exact"]
        fn = ms["frozen_mask_diagnostics"]["rand_win_norm_exact"]
        assert isclose(fn["z_disp_norm_ratio_vs_primary"], norm_m["z_disp_norm_ratio_vs_primary"], rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(fn["max_per_layer_z_disp_norm_abs_ratio_dev"], norm_m["max_per_layer_z_disp_norm_abs_ratio_dev"], rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(fn["z_bland_norm_ratio_vs_primary"], norm_m["z_bland_norm_ratio_vs_primary"], rel_tol=1e-10, abs_tol=1e-10)
        assert fn["overlap_with_primary_count"] == norm_m["overlap_with_primary_count"] == 0
        assert fn["per_layer_disp_dev_flag_threshold"] == 0.25
        assert fn["per_layer_disp_dev_flag_triggered"] is bool(norm_m["max_per_layer_z_disp_norm_abs_ratio_dev"] > 0.25)

        es = m["stage1_all_heads"]["analysis"]["activation_attribution"]["sec1_sealed"]["attn_vs_mlp_energy_share"]
        e_attn = np.array(es["by_layer"]["attention"], dtype=np.float64)
        e_mlp = np.array(es["by_layer"]["mlp"], dtype=np.float64)
        tot = float(e_attn.sum() + e_mlp.sum())
        lc = ad["layer_energy_concentration"]
        assert isclose(lc["final_mlp_share_of_total"], float(e_mlp[-1] / tot), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(lc["last5_total_share_of_total"], float((e_attn[-5:].sum() + e_mlp[-5:].sum()) / tot), rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(lc["excl_last5_attention_share"], float(e_attn[:-5].sum() / (e_attn[:-5].sum() + e_mlp[:-5].sum())), rel_tol=1e-10, abs_tol=1e-10)


def verify_manifest(index: dict[str, Any]) -> None:
    manifest = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    assert manifest["study_id"] == "M024"
    assert manifest["status"] == "in_progress"
    assert manifest["verdict"] == "pending"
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
    assert [t["status"] for t in tasks] == ["completed", "completed", "pending"]
    assert [t["depends_on"] for t in tasks] == [[], ["M024-T1"], ["M024-T2"]]

    for task in tasks:
        assert task["authorization"]["authorized_by"] == AUTHORIZATION_STRING
        rev = task["independent_review"]
        assert rev["required"] is True
        assert rev["author_family"] == "gemini"
        assert rev["reviewer_family"] == "claude"
        assert rev["reviewer_model"] == "Opus 5.6"
        assert rev["verdict"] == "pending"
        pin = task["evidence_pin"]
        assert pin["base_commit"] == index["base_commit"]
        assert set(pin["artifacts"]) == set(pin["sha256"].keys())
        for rel, expected_sha in pin["sha256"].items():
            assert sha(ROOT / rel) == digest(expected_sha), f"SHA-256 mismatch on {rel}"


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

    # Directly verify ALL diagnostic summary fields against immutable private shards!
    for m in models:
        repo = m["model_id"]
        slug = repo.replace("/", "__")
        ad = index["audit_diagnostics"][repo]
        sv = ad["singleton_logit_values"]
        assert sv["bf16_ulp_in_16_32"] == 0.125

        # 1. Verify BOTH batched_row_logits (00000.npz) AND singleton_logits (singleton.npz)
        for pname, pshort in (("sec1_discovery", "disc"), ("sec1_sealed", "seal")):
            fp = m["stage1_all_heads"]["passes"][pname]["fingerprint"]
            pdir = cache / slug / "passes" / fp
            idx = int(m["stage1_all_heads"]["passes"][pname]["equivalence"]["shortest_row_index"])
            assert sv[f"{pshort}_shortest_row_index"] == idx
            with np.load(pdir / "00000.npz", allow_pickle=False) as zb:
                assert isclose(sv[f"{pshort}_batched_row_logits"]["logit_a"], float(zb["logit_a"][idx]), rel_tol=1e-9, abs_tol=1e-9)
                assert isclose(sv[f"{pshort}_batched_row_logits"]["logit_b"], float(zb["logit_b"][idx]), rel_tol=1e-9, abs_tol=1e-9)
            with np.load(pdir / "singleton.npz", allow_pickle=False) as zs:
                assert isclose(sv[f"{pshort}_singleton_logits"]["logit_a"], float(zs["logit_a"][0]), rel_tol=1e-9, abs_tol=1e-9)
                assert isclose(sv[f"{pshort}_singleton_logits"]["logit_b"], float(zs["logit_b"][0]), rel_tol=1e-9, abs_tol=1e-9)

        # 2. Verify pooled-ratio single-scenario numerator concentration directly from discovery shards
        fp_disc = m["stage1_all_heads"]["passes"]["sec1_discovery"]["fingerprint"]
        pdir_disc = cache / slug / "passes" / fp_disc
        files = sorted(f for f in pdir_disc.glob("*.npz") if f.name != "singleton.npz")
        rc_chunks = []
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                rc_chunks.append(z["z_s2_role_consistency_raw"])
        rc_arr = np.concatenate(rc_chunks, axis=0).astype(np.float64)
        sec_heads = m["stage3_sealed_confirmatory"]["frozen_masks"]["win_role_consist_k5pct"]["heads"]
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

        pr = ad["pooled_ratio_numerator_concentration"]
        assert isclose(pr["secondary_arm_mean_top1_scenario_pos_share"], float(np.mean(sec_top1)), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(pr["secondary_arm_median_top1_scenario_pos_share"], float(np.median(sec_top1)), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(pr["secondary_arm_frac_heads_top1_gt_50pct"], float(np.mean([x > 0.50 for x in sec_top1])), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(pr["window_positive_heads_mean_top1_scenario_pos_share"], float(np.mean(win_top1)), rel_tol=1e-9, abs_tol=1e-9)

        checks.append(f"{repo}: private-shard batched/singleton logits & pooled-ratio numerator concentration verified")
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
    checks.append("public Hungarian z_disp_norm <= 25% flag and layer energy concentration invariants")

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
    checks.append("tasks.json manifest (M024-T3 pending Claude Opus 5.6 audit, exact SHA-256 pins)")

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
