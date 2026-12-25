"""Offline audit tests for M024 packaging, tamper detection (B5), GFM tables, and B1-B5/N1-N7 honesty."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tables
import verify


def test_public_bundle_passes_full_audit():
    checks = verify.verify()
    assert len(checks) >= 10


def test_gfm_table_verifier_rejects_unescaped_pipe_in_cell():
    good = "| Col A | Col B |\n| --- | --- |\n| abs(x) | 1.23 |\n"
    assert verify.verify_gfm_tables(good, "good") == 1

    bad = "| Col A | Col B |\n| --- | --- |\n| |x| | 1.23 |\n"
    with pytest.raises(AssertionError, match="unescaped pipes"):
        verify.verify_gfm_tables(bad, "bad")


def test_preregistration_check_fails_closed_on_missing_commit():
    prereg, index, _ = tables.load()
    bad_index = deepcopy(index)
    bad_index["preregistration_commit"] = "0" * 40
    with pytest.raises(AssertionError, match="Failed to verify studies/M024/preregistration.json"):
        verify.verify_preregistration(prereg, bad_index)


def test_tamper_detection_stage0_stage1_stage2_stage3_and_verdict():
    _, index, models = tables.load()
    bat_sha = index["battery_sha256"]
    prereg_sha = index["preregistration_sha256"]
    m72 = next(m for m in models if m["model_id"] == "Qwen/Qwen2.5-72B-Instruct")

    # 1. Stage 0 zero-hook drift tamper
    bad_s0 = deepcopy(m72)
    bad_s0["stage0_guards"]["zero_hook_knockout"]["max_abs_drift"] = 0.99
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_s0, bat_sha, prereg_sha)

    # 2. Stage 1 residual conservation tamper
    bad_cons = deepcopy(m72)
    bad_cons["stage1_all_heads"]["passes"]["sec1_sealed"]["residual_conservation"]["resid_conserv_min_cos"] = 0.90
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_cons, bat_sha, prereg_sha)

    # 3. Stage 2 per-layer chunk cap tamper
    bad_cap = deepcopy(m72)
    bad_cap["stage2_discovery_tournament"]["round23_chunk_screen"]["selected_chunks_per_layer"]["50"] = 4
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_cap, bat_sha, prereg_sha)

    # 4. Stage 2 norm-matched overlap tamper
    bad_ov = deepcopy(m72)
    bad_ov["stage2_discovery_tournament"]["masks"]["rand_win_norm_exact"]["overlap_with_primary_count"] = 1
    bad_ov["stage3_sealed_confirmatory"]["frozen_masks"]["rand_win_norm_exact"]["overlap_with_primary_count"] = 1
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_ov, bat_sha, prereg_sha)

    # 5. Stage 3 sparse gate tamper
    bad_s3 = deepcopy(m72)
    bad_s3["stage3_sealed_confirmatory"]["sealed_results"]["sparse_window_head_pass"] = False
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_s3, bat_sha, prereg_sha)

    # 6. 3-way verdict tamper
    bad_v = deepcopy(m72)
    bad_v["verdict"]["outcome_label"] = "distributed_within_readout_window_at_mde"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_v, bat_sha, prereg_sha)


def test_b5_scale_summary_leaf_tamper_detection():
    """B5: Verify that mutating ANY numeric leaf in scale_summary.json is caught."""
    _, index, models = tables.load()
    repo = "Qwen/Qwen2.5-72B-Instruct"

    mutations = [
        ("gain-adj contrast p", lambda d: d["model_summaries"][repo]["primary_contrasts"].__setitem__("primary_vs_random_gain_adj_p", 0.0001)),
        ("max random gain-adj mean", lambda d: d["model_summaries"][repo]["primary_contrasts"].__setitem__("max_random_gain_adj_mean", 0.1234)),
        ("MDE full-gate power", lambda d: d["model_summaries"][repo]["mde_disclosure"].__setitem__("full_gate_power_at_25pct_floor", 0.99)),
        ("Round 2.1 band score", lambda d: d["model_summaries"][repo]["stage2_tournament"]["round21_band_curve"][0].__setitem__("selection_score", 0.5)),
        ("Round 2.3 chunk delta", lambda d: d["model_summaries"][repo]["stage2_tournament"]["round23_chunk_curve"][0].__setitem__("delta_gap_disc", 0.9)),
        ("Stage 3 arm CI low", lambda d: d["model_summaries"][repo]["stage3_sealed_arms"]["win_causal_k5pct"].__setitem__("delta_gap_ci_low", 0.01)),
        ("B3 unselected chunk sum", lambda d: d["audit_diagnostics"][repo]["discovery_chunk_screen_diagnostics"].__setitem__("unselected_chunks_sum_delta_gap_disc", 0.0)),
        ("B4 secondary disp ratio", lambda d: d["audit_diagnostics"][repo]["secondary_arm_composition"].__setitem__("z_disp_norm_ratio_vs_primary", 0.99)),
        ("N6 pooled random red frac", lambda d: d["audit_diagnostics"][repo]["sealed_consistency_diagnostics"].__setitem__("pooled_random_reduction_fraction", 0.05)),
    ]
    for label, mutate in mutations:
        bad = deepcopy(index)
        mutate(bad)
        with pytest.raises(AssertionError):
            verify.verify_public_diagnostics(bad, models)


def test_governance_verified_review_and_b1_b5_n1_n7_disclosures():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "verified"
    assert manifest["status"] == "completed"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M024-T3")
    assert t3["status"] == "completed"
    assert t3["independent_review"]["verdict"] == "verified"
    assert t3["independent_review"]["reviewed_commit"] == "0318be1d4c23ad07e187543bd75d4e632da9ed87"
    assert t3["independent_review"]["author_family"] == "gemini"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["reviewer_model"] == "Opus 5.6"

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        # Prohibited Round-1 overclaims must be absent (B2, B4, N2, N4)
        assert "largely reflects accidental overlap" not in text
        assert "partially sample the causal circuit" not in text
        assert "carried strong causal signal" not in text
        assert "validating why testing all `8/8` chunks causally was essential" not in text
        assert "14/14 preregistered gate criteria" not in text
        assert "14/14 independent preregistered gate criteria" not in text
        assert "carried by remaining heads" not in text

        # Clause 1-4 & hook framing
        assert "before any M024 sealed arm" in text
        assert "M023 already evaluated" in text
        assert "outlier-proof" not in text.lower() or "not claimed to be outlier-proof" in text.lower()
        assert "single-scenario numerator concentration" in text
        assert "all_heads_s2_bland" in text
        assert "mathematically expected by construction" in text
        assert "NOT independent proof" in text
        assert "0.887" in text
        assert "0.000e+00" in text

        # B1: Individual random contrasts & non-uniqueness
        assert "0.0859" in text and "0.0889" in text
        assert "NOT shown to be a unique minimal set" in text
        # B2: Overlap count alone does not explain spread
        assert "plausible contributor" in text
        assert "overlap count alone does NOT explain" in text
        assert "0.0156" in text and "0.0024" in text
        # B3: Screen winners vs screen losers & layer-specificity scope
        assert "discovery screen winners against discovery screen losers" in text
        assert "sealed layer specificity was not tested" in text
        assert "+0.836" in text and "-0.083" in text
        assert "25.5%" in text and "25.8%" in text
        # B4: Secondary arm 24 layers & 0.300x displacement norm
        assert "0.300x" in text
        assert "2/96" in text
        # N1, N3, N4, N6, N7
        assert "procedural" in text.lower() and "7200" in text
        assert "not independent evidence" in text
        assert "not removed by this 96-head knockout" in text
        assert "12/12" in text and "11/12" in text
        assert "+0.760" in text and "+0.719" in text
        assert "+0.670" in text and "+0.801" in text and "+0.600" in text
        assert "0.980" in text
        assert "0.744" in text

    # Report-specific exact batched vs singleton logits, N5, B4 chunk p-values, and chronology
    assert "one shortest row per pass" in report
    assert "5/12" in report and "0.0557" in report and "0.5430" in report and "0.7812" in report
    assert "batched 27.250/29.000 vs singleton 27.375/29.000" in report
    assert "batched 31.500/29.750 vs singleton 31.500/29.875" in report
    assert "batched 23.750/25.500 vs singleton 23.625/25.375" in report
    assert "batched 26.000/25.125 vs singleton 26.000/25.125" in report
    assert "full_scan_resumed_attempt1" in report
    assert "full_scan_resumed_attempt2" in report
    assert "full_scan_resumed_attempt3" in report
