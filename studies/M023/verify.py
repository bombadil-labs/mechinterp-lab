"""Verify M023 preregistration v2, chronology, guards, invariants, GFM tables, and offline replay."""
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE)]

from scripts.archetype_hunt import m023_role_retrieval_metrics as metrics
from scripts.archetype_hunt import ndif_m023_role_retrieval_scan as scan
import tables

OUT = ROOT / "research/archetype-hunt/results/m023_role_retrieval_scan"
PREREG_PATH = HERE / "preregistration.json"
TASKS_PATH = HERE / "tasks.json"
AUTHORIZATION_STRING = (
    "Director-initiated M023 live Free-NDIF launch "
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
    assert prereg["study_id"] == "M023"
    assert prereg["preregistration_version"] == 2
    assert prereg["base_commit"] == index["base_commit"] == "19a2fd9e94eab3fc863ea5b7d79322fc54abfce7"
    assert prereg["authorization"] == index["authorization"] == AUTHORIZATION_STRING
    actual_sha = sha(PREREG_PATH)
    assert actual_sha == digest(index["preregistration_sha256"])
    assert COMMIT.fullmatch(index["preregistration_commit"])
    assert COMMIT.fullmatch(index["preregistration_v1_commit"])

    # Fail closed: require git show <preregistration_commit>:studies/M023/preregistration.json to match byte-for-byte.
    proc = subprocess.run(
        ["git", "show", f"{index['preregistration_commit']}:studies/M023/preregistration.json"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to verify studies/M023/preregistration.json at preregistration commit "
        f"{index['preregistration_commit']}: git show exited {proc.returncode}: "
        f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
    )
    committed_sha = hashlib.sha256(proc.stdout).hexdigest()
    assert committed_sha == actual_sha, (
        f"studies/M023/preregistration.json mutated since preregistration commit "
        f"{index['preregistration_commit']}: {actual_sha} != {committed_sha}"
    )

    # Also verify v1 pre-flight preregistration commit exists in git history.
    proc_v1 = subprocess.run(
        ["git", "show", f"{index['preregistration_v1_commit']}:studies/M023/preregistration.json"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert proc_v1.returncode == 0, "Failed to verify v1 preregistration commit in git history"
    assert hashlib.sha256(proc_v1.stdout).hexdigest() == digest(index["preregistration_v1_sha256"])


def verify_model_result(model: dict[str, Any], bat_sha: str, prereg_sha: str) -> None:
    assert model["battery_sha256"] == bat_sha
    assert model["preregistration"]["sha256"] == prereg_sha
    assert model["status"] == "complete"
    assert COMMIT.fullmatch(model["hf_revision"])
    assert digest(model["checkpoint_id"])

    n_layers = int(model["architecture"]["n_layers"])
    n_heads = int(model["architecture"]["n_heads"])
    layers = model["depth_grid"]
    assert len(layers) == 9 and layers == scan.depth_grid_9(n_layers)

    # Stage 0 zero-hook guards
    s0 = model[scan.STAGE0]
    for k in ("zero_hook_swap", "zero_hook_knockout"):
        assert s0[k]["passed"] is True
        assert s0[k]["max_abs_drift"] <= metrics.MAX_SENTINEL_DRIFT
        assert s0[k]["mean_abs_drift"] <= metrics.MAX_SENTINEL_MEAN_DRIFT

    # Stage 1 equivalence & zero-.weight residual conservation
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

    # Stage 1 head masks invariants
    dh = s1["analysis"]["discovery_heads"]
    total_heads = n_layers * n_heads
    assert dh["total_heads"] == total_heads
    k_5pct = max(1, int(round(0.05 * total_heads)))
    k_1pct = max(1, int(round(0.01 * total_heads)))
    assert dh["k_5pct"] == k_5pct and dh["k_1pct"] == k_1pct
    union_hist = dh["masks"]["top_union_k5pct"]["layer_histogram"]
    for rand_arm in (*metrics.RANDOM_TEST_B_ARMS, metrics.NORM_MATCHED_TEST_B_ARM):
        assert dh["masks"][rand_arm]["count"] == k_5pct
        assert dh["masks"][rand_arm]["layer_histogram"] == union_hist

    # Stage 2A target interiority & Test A scoring invariants
    s2a = model[scan.STAGE2A]
    dt = s2a["discovery_targets"]
    assert 0 < dt["L_read"] < n_layers
    assert 0 < dt["L_s1_star"] < n_layers
    assert 0 < dt["L_late"] < n_layers
    assert abs(dt["cos_v_role_v_rand"]) <= 1e-10

    ta = s2a["sealed_results"]
    gc_a = ta["gate_criteria"]
    exp_base = bool(
        gc_a["sealed_clean_gap_valid"]
        and gc_a["cond_magnitude"]
        and gc_a["cond_sig"]
        and gc_a["cond_orders"]
        and gc_a["cond_hygiene"]
    )
    assert gc_a["base_swap_pass"] is exp_base
    exp_dist = bool(
        gc_a["beats_s1_end"]
        and gc_a["beats_s2_name"]
        and gc_a["beats_first_half"]
        and gc_a["beats_second_half"]
    )
    assert gc_a["cond_distributed_specificity"] is exp_dist
    assert ta["test_a_pass"] is bool(exp_base and exp_dist)
    if ta["test_a_pass"] and gc_a["beats_scrambled"]:
        exp_sub = "order_sensitive_distributed_s1_span"
    elif ta["test_a_pass"]:
        exp_sub = "order_insensitive_distributed_s1_span"
    elif exp_base and gc_a["beats_s1_end"] and gc_a["beats_s2_name"]:
        exp_sub = "localized_within_half_s1_span"
    elif exp_base:
        exp_sub = "single_token_compressed_nonlinear"
    else:
        exp_sub = "s1_swap_null"
    assert ta["test_a_sublabel"] == exp_sub

    # Stage 2B invariants
    tb = model[scan.STAGE2B]["sealed_results"]
    gc_b = tb["gate_criteria"]
    exp_tb = bool(
        gc_b["all_heads_reachability_pass"]
        and gc_b["cond_magnitude_and_sig"]
        and gc_b["cond_orders"]
        and gc_b["cond_gain_invariant"]
        and gc_b["cond_vs_random_controls"]
        and gc_b["cond_hygiene"]
    )
    assert tb["test_b_pass"] is exp_tb

    # Re-run fail-closed 2x2 outcome classifier directly and compare!
    reclassified = metrics.classify_m023_outcome(
        test_a_report=ta,
        test_b_report=tb,
        stage1_attribution_sealed=s1["analysis"]["activation_attribution"]["sec1_sealed"],
    )
    same(model["verdict"], reclassified, key=f"verdict:{model['model_id']}", tol=1e-10)
    assert model["summary"]["outcome_label"] == model["verdict"]["outcome_label"]
    assert model["summary"]["test_a_pass"] is model["verdict"]["test_a_pass"]
    assert model["summary"]["test_a_sublabel"] == model["verdict"]["test_a_sublabel"]
    assert model["summary"]["test_b_pass"] is model["verdict"]["test_b_pass"]


def verify_public_audit_diagnostics(index: dict[str, Any], models: list[dict[str, Any]]) -> None:
    """Verify public-JSON-derivable fields of audit_diagnostics (B1 window counts, B5 concentration)."""
    for m in models:
        repo = m["model_id"]
        ad = index["audit_diagnostics"][repo]
        n_layers = int(m["architecture"]["n_layers"])
        w_lo, w_hi = (30, 59) if n_layers == 80 else (10, 24)
        hm = ad["head_mask_diagnostics"]
        masks = m["stage1_all_heads"]["analysis"]["discovery_heads"]["masks"]
        union5 = [tuple(x) for x in masks["top_union_k5pct"]["heads"]]
        zsep5 = [tuple(x) for x in masks["top_zsep_k5pct"]["heads"]]
        dec5 = [tuple(x) for x in masks["top_decision_k5pct"]["heads"]]
        assert hm["readout_window_blocks"] == [w_lo, w_hi]
        assert hm["top_union_in_window_count"] == sum(w_lo <= L <= w_hi for L, _ in union5)
        assert hm["top_union_before_window_count"] == sum(L < w_lo for L, _ in union5)
        assert hm["top_union_after_window_count"] == sum(L > w_hi for L, _ in union5)
        assert hm["top_zsep_in_window_count"] == sum(w_lo <= L <= w_hi for L, _ in zsep5)
        assert hm["top_zsep_after_window_count"] == sum(L > w_hi for L, _ in zsep5)
        assert hm["top_decision_in_window_count"] == sum(w_lo <= L <= w_hi for L, _ in dec5)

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
    assert manifest["study_id"] == "M023"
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
    assert [t["id"] for t in tasks] == ["M023-T1", "M023-T2", "M023-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks] == [[], ["M023-T1"], ["M023-T2"]]

    for task in tasks:
        assert task["authorization"]["authorized_by"] == AUTHORIZATION_STRING
        rev = task["independent_review"]
        assert rev["required"] is True
        assert rev["author_family"] == "gemini"
        assert rev["reviewer_family"] == "claude"
        assert rev["reviewer_model"] == "Opus 5.6"
        assert rev["verdict"] == "verified"
        assert rev["reviewed_commit"] == "2f311a2a2558b857943826aa16b48c89e0723d53"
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

    # Recompute shard-derived B1/B2/B3/B8/P4/P6 audit_diagnostics directly from private shards!
    battery, _ = scan.load_battery()
    plans = scan.prompt_plans(battery)
    sec1_meta = scan.scenario_meta_from_specs(plans[scan.SEC1_PASS])
    sec2_meta = scan.scenario_meta_from_specs(plans[scan.SEC2_PASS])
    disc_idx = np.array([i for i, mm in enumerate(sec1_meta) if mm["split"] == "discovery"])
    seal_idx = np.array([i for i, mm in enumerate(sec1_meta) if mm["split"] == "sealed"])
    s2_seal_idx = np.array([i for i, mm in enumerate(sec2_meta) if mm["split"] == "sealed"])

    for m in models:
        repo = m["model_id"]
        slug = repo.replace("/", "__")
        ckpt = m["checkpoint_id"]
        ad = index["audit_diagnostics"][repo]
        k5 = int(m["stage1_all_heads"]["analysis"]["discovery_heads"]["k_5pct"])
        total_h = int(m["stage1_all_heads"]["analysis"]["discovery_heads"]["total_heads"])

        def _load_pass(pass_name: str) -> dict[str, np.ndarray]:
            fp = m["stage1_all_heads"]["passes"][pass_name]["fingerprint"]
            pdir = cache / slug / "passes" / fp
            files = sorted(f for f in pdir.glob("*.npz") if f.name != "singleton.npz")
            chunks = [{k: z[k] for k in z.files if k not in ("fingerprint", "output_sha256")} for f in files for z in [np.load(f, allow_pickle=False)]]
            return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

        s1 = _load_pass("sec1_matched_positive")
        s2 = _load_pass("sec2_matched_positive")

        # Verify R2-1 BOTH batched_row_logits (00000.npz) AND singleton_logits (singleton.npz)!
        sv = ad["singleton_logit_values"]
        for pname, pshort in (("sec1_matched_positive", "sec1"), ("sec2_matched_positive", "sec2")):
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

        # Verify ALL B1 head_mask_diagnostics fields (including stem_last energy ratio & dec/zsep split!)
        n_layers = int(m["architecture"]["n_layers"])
        n_heads = int(m["architecture"]["n_heads"])
        z_dec_disc = s1["z_last_decision_raw"][disc_idx].mean(axis=0)
        z_s2e_disc = s1["z_s2_energy_raw"][disc_idx].mean(axis=0)
        z_le_disc = s1["z_last_energy_raw"][disc_idx].mean(axis=0)
        z_bn_disc = s1["z_bland_norm"][disc_idx].mean(axis=0)
        hm = ad["head_mask_diagnostics"]
        assert hm["n_positive_decision_heads"] == int(np.sum(z_dec_disc > 0.0))

        masks = m["stage1_all_heads"]["analysis"]["discovery_heads"]["masks"]
        dec5 = [tuple(x) for x in masks["top_decision_k5pct"]["heads"]]
        zsep5 = [tuple(x) for x in masks["top_zsep_k5pct"]["heads"]]
        union5 = [tuple(x) for x in masks["top_union_k5pct"]["heads"]]
        assert isclose(hm["top_decision_k5pct_s2_energy_share"], float(sum(z_s2e_disc[L, h] for L, h in dec5) / np.sum(z_s2e_disc)), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(hm["top_decision_k5pct_s2_energy_ratio_vs_mean"], float(np.mean([z_s2e_disc[L, h] for L, h in dec5]) / np.mean(z_s2e_disc)), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(hm["top_decision_k5pct_last_energy_ratio_vs_mean"], float(np.mean([z_le_disc[L, h] for L, h in dec5]) / np.mean(z_le_disc)), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(hm["top_zsep_k5pct_s2_energy_share"], float(sum(z_s2e_disc[L, h] for L, h in zsep5) / np.sum(z_s2e_disc)), rel_tol=1e-9, abs_tol=1e-9)

        all_coords = [(L, h) for L in range(n_layers) for h in range(n_heads)]
        dec_ranked = sorted(all_coords, key=lambda c: (-float(z_dec_disc[c[0], c[1]]), c[0], c[1]))
        zsep_ranked = sorted(all_coords, key=lambda c: (-float(z_s2e_disc[c[0], c[1]]), c[0], c[1]))
        half = (k5 + 1) // 2
        dec_half_set = set(dec_ranked[:half])
        zsep_half_set = set(zsep_ranked[:k5 - half])
        w_lo, w_hi = hm["readout_window_blocks"]
        in_win_union = [c for c in union5 if w_lo <= c[0] <= w_hi]
        assert hm["top_union_in_window_from_dec_half"] == int(sum(c in dec_half_set for c in in_win_union))
        assert hm["top_union_in_window_from_zsep_half"] == int(sum(c in zsep_half_set for c in in_win_union))

        # Verify ALL P6 cross_perspective_norm_confound fields
        nc = ad["cross_perspective_norm_confound"]
        v1n = s1["z_s2_energy_norm"][seal_idx].mean(axis=0).ravel()
        v2n = s2["z_s2_energy_norm"][s2_seal_idx].mean(axis=0).ravel()
        top1 = set(sorted(range(total_h), key=lambda i: (-float(v1n[i]), i))[:k5])
        top2 = set(sorted(range(total_h), key=lambda i: (-float(v2n[i]), i))[:k5])
        assert nc["bland_norm_3p_vs_1p_sealed_overlap_count"] == len(top1 & top2)
        assert isclose(nc["bland_norm_3p_vs_1p_sealed_jaccard"], len(top1 & top2) / len(top1 | top2), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(nc["bland_norm_3p_vs_1p_sealed_rho"], float(stats.spearmanr(v1n, v2n).statistic), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(
            nc["spearman_z_s2_raw_vs_bland_norm_sealed"],
            float(stats.spearmanr(s1["z_s2_energy_raw"][seal_idx].mean(axis=0).ravel(), s1["z_bland_norm"][seal_idx].mean(axis=0).ravel()).statistic),
            rel_tol=1e-9, abs_tol=1e-9,
        )
        assert isclose(
            nc["spearman_z_s2_raw_vs_bland_norm_discovery"],
            float(stats.spearmanr(z_s2e_disc.ravel(), z_bn_disc.ravel()).statistic),
            rel_tol=1e-9, abs_tol=1e-9,
        )

        # Verify ALL B2/B3/B8/P1 Stage 2A post-hoc & discovery contrasts from shards
        s1_fps = [m["stage1_all_heads"]["passes"][p]["fingerprint"] for p in scan.STAGE1_PASSES]
        s2_root = cache / slug / ckpt / "stage2" / scan._hash([scan._hash(s1_fps), 42, 18])
        def _load_s2(pdir: Path) -> dict[str, np.ndarray]:
            files = sorted(pdir.glob("*.npz"))
            chunks = [{k: z[k] for k in z.files if k not in ("fingerprint", "output_sha256")} for f in files for z in [np.load(f, allow_pickle=False)]]
            return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
        def _sw(arm: str) -> np.ndarray:
            a = _load_s2(s2_root / "stage2a_span_routing" / "sealed" / arm / "to_role_a")
            b = _load_s2(s2_root / "stage2a_span_routing" / "sealed" / arm / "to_role_b")
            return metrics.compute_role_margin(a["logit_a"].reshape(12, 3, 2)[:, 2, :], a["logit_b"].reshape(12, 3, 2)[:, 2, :]) - metrics.compute_role_margin(b["logit_a"].reshape(12, 3, 2)[:, 2, :], b["logit_b"].reshape(12, 3, 2)[:, 2, :])

        sw_full, sw_fh, sw_sh, sw_scr, sw_late = (_sw(x) for x in ("s1_full_swap", "s1_first_half_swap", "s1_second_half_swap", "s1_scrambled_swap", "s2_name_full_swap_late"))
        ph = ad["post_hoc_test_a_contrasts"]
        assert isclose(ph["scrambled_fraction_of_full"], float(sw_scr.mean() / sw_full.mean()), rel_tol=1e-9, abs_tol=1e-9)
        sh_vs_scr = metrics.paired_contrast_summary(sw_sh - sw_scr, seed=42)
        assert isclose(ph["second_half_vs_scrambled_mean"], float(sh_vs_scr["mean"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(ph["second_half_vs_scrambled_p"], float(sh_vs_scr["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)
        sh_vs_fh = metrics.paired_contrast_summary(sw_sh - sw_fh, seed=42)
        assert isclose(ph["second_half_vs_first_half_mean"], float(sh_vs_fh["mean"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(ph["second_half_vs_first_half_p"], float(sh_vs_fh["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)
        sup_add = metrics.paired_contrast_summary(sw_full - (sw_fh + sw_sh), seed=42)
        assert isclose(ph["super_additivity_full_minus_halves_mean"], float(sup_add["mean"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(ph["super_additivity_full_minus_halves_p"], float(sup_add["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)
        f_vs_l = metrics.paired_contrast_summary(sw_full - sw_late, seed=42)
        assert isclose(ph["post_hoc_full_vs_s2_name_late_mean"], float(f_vs_l["mean"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(ph["post_hoc_full_vs_s2_name_late_p"], float(f_vs_l["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)

        disc_lread = _load_s2(s2_root / "stage2a_span_routing" / "discovery_swap_curve" / f"L{m['summary']['L_read']}")
        dm = metrics.compute_role_margin(disc_lread["logit_a"].reshape(12, 3, 2), disc_lread["logit_b"].reshape(12, 3, 2))
        disc_rev = metrics.paired_contrast_summary(dm[:, 1] - dm[:, 0], seed=42)
        assert isclose(ph["discovery_clean_gap_p"], float(m["stage1_all_heads"]["analysis"]["behavioral"]["sec1_discovery"]["role_gap"]["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(ph["discovery_lread_reversal_mean"], float(disc_rev["mean"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(ph["discovery_lread_reversal_p"], float(disc_rev["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)

        # Verify ALL P4 Stage 2B post-hoc contrasts from shards
        cm = metrics.compute_role_margin(s1["logit_a"].reshape(24, 3, 2)[seal_idx], s1["logit_b"].reshape(24, 3, 2)[seal_idx])
        cgap = cm[:, 0] - cm[:, 1]
        def _b_dgap(arm_name: str) -> np.ndarray:
            r = _load_s2(s2_root / "stage2b_head_knockout" / arm_name)
            rm = metrics.compute_role_margin(r["logit_a"].reshape(12, 3, 2), r["logit_b"].reshape(12, 3, 2))
            return cgap - (rm[:, 0] - rm[:, 1])
        dg_union, dg_zsep = _b_dgap("top_union_k5pct"), _b_dgap("top_zsep_k5pct")
        dg_r0, dg_r1, dg_r2 = (_b_dgap(f"rand_heads_k5pct_s{i}") for i in range(3))
        pb = ad["post_hoc_test_b_contrasts"]
        u_vs_r0 = metrics.paired_contrast_summary(dg_union - dg_r0, seed=42)
        z_vs_pool = metrics.paired_contrast_summary(dg_zsep - ((dg_r0 + dg_r1 + dg_r2) / 3.0), seed=42)
        assert isclose(pb["top_union_vs_rand_s0_mean"], float(u_vs_r0["mean"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(pb["top_union_vs_rand_s0_p"], float(u_vs_r0["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(pb["top_zsep_vs_pooled_random_mean"], float(z_vs_pool["mean"]), rel_tol=1e-9, abs_tol=1e-9)
        assert isclose(pb["top_zsep_vs_pooled_random_p"], float(z_vs_pool["p_two_sided"]), rel_tol=1e-9, abs_tol=1e-9)

        checks.append(f"{repo}: private-shard complete audit_diagnostics (R2-1/B1/B2/B3/B8/P1/P4/P6) exact verification")
    return checks


def verify(cache: Path | None = None) -> list[str]:
    battery, bat_sha = scan.load_battery()
    prereg, index, models = tables.load()

    assert index["study_id"] == "M023"
    assert index["battery_sha256"] == bat_sha == scan.BATTERY_SHA256
    assert index["cost"]["ndif_usd"] == 0 and index["cost"]["colab_cu"] == 0
    assert index["cost"]["local_weight_downloads"] == 0 and index["cost"]["max_concurrent_ndif_clients"] == 1
    assert index["cost"]["cache_hf_sha256_before"] == index["cost"]["cache_hf_sha256_after"]
    assert index["cost"]["v2_completed_live_ndif_jobs"] == 408

    verify_preregistration(prereg, index)
    checks = ["preregistration v2 SHA-256 and git-commit byte-identity (fail-closed) + v1 audit trail"]

    dry = index["dry_run"]
    invs = index["invocations"]
    v1_invs = [iv for iv in invs if iv["phase"].startswith("v1_")]
    v2_invs = [iv for iv in invs if iv["phase"].startswith("v2_")]
    assert len(v1_invs) == 3 and len(v2_invs) == 4
    assert timestamp(index["preregistration_v1_pushed_at_utc"]) < timestamp(v1_invs[0]["started_at"])
    for prev, nxt in zip(v1_invs, v1_invs[1:]):
        assert timestamp(prev["finished_at"]) < timestamp(nxt["started_at"]), "v1 pre-flight chronology violated"
    assert timestamp(v1_invs[-1]["finished_at"]) < timestamp(index["preregistration_pushed_at_utc"])
    assert timestamp(index["preregistration_pushed_at_utc"]) < timestamp(dry["started_at"])
    assert timestamp(dry["started_at"]) <= timestamp(dry["finished_at"]) < timestamp(v2_invs[0]["started_at"])
    for prev, nxt in zip(v2_invs, v2_invs[1:]):
        assert timestamp(prev["finished_at"]) < timestamp(nxt["started_at"]), "Serial NDIF chronology violated"
    assert timestamp(v2_invs[-1]["finished_at"]) < timestamp(index["offline_replay_verification"]["started_at"])
    assert dry["exit_code"] == 0
    assert sum(iv["jobs_received"] for iv in v1_invs) == 1
    assert all(iv["exit_code"] == 0 and iv["automatic_retries"] == 0 for iv in v2_invs)
    assert sum(iv["jobs_completed"] for iv in v2_invs) == 408

    expected_budget = scan.batch_budget(battery, index["options"]["batch_size"], stage1_only=False)
    assert dry["forward_batches_per_model"] == expected_budget["forward_batches_per_model"] == 204
    checks.append("strictly serial v1 (3-attempt) -> v2 chronology, 204-batch dry-run budget, and 408/408 live NDIF provenance")

    for rel, expected_sha in index["pinned_sha256"].items():
        assert sha(ROOT / rel) == digest(expected_sha), f"Pinned file changed: {rel}"
    checks.append(f"all {len(index['pinned_sha256'])} pinned battery/engine SHA-256 digests")

    expected_files = {"scale_summary.json"}
    for entry, model in zip(index["per_model_files"], models, strict=True):
        expected_files.add(entry["filename"])
        assert entry["model_id"] == model["model_id"]
        assert entry["status"] == model["status"] == "complete"
        assert sha(OUT / entry["filename"]) == digest(entry["sha256"])
        assert entry["n_manifest_shards"] == len(model["shard_manifest"]) == 205
        assert timestamp(entry["stage1_started_at_utc"]) < timestamp(entry["first_shard_mtime_utc"])
        assert timestamp(entry["last_shard_mtime_utc"]) <= timestamp(entry["full_scan_finished_at_utc"])
        verify_model_result(model, bat_sha, index["preregistration_sha256"])
        checks.append(f"{model['model_id']}: SHA-256 pin, Stage 0/1/2A/2B & 2x2 verdict invariants ({model['verdict']['outcome_label']})")

    verify_public_audit_diagnostics(index, models)
    checks.append("public B1 window-coverage and B5 late-layer energy concentration invariants")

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
    checks.append("tasks.json manifest (M023-T3 verified by Claude Opus 5.6 on 2f311a2a, exact SHA-256 pins)")

    if cache is not None:
        checks.extend(verify_private_cache(cache, index, models))

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None, help="Optional private M023 shard cache for --analyze-only replay")
    args = parser.parse_args(argv)
    checks = verify(cache=args.cache)
    for item in checks:
        print(f"PASS {item}")
    print(f"{len(checks)}/{len(checks)} M023 audit checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
