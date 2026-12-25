"""Offline audit tests for M023 packaging, tamper detection, GFM tables, and B1-B8 / P1-P7 honesty."""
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
    with pytest.raises(AssertionError, match="Failed to verify studies/M023/preregistration.json"):
        verify.verify_preregistration(prereg, bad_index)


def test_tamper_detection_stage0_stage1_stage2a_stage2b_and_verdict():
    _, index, models = tables.load()
    bat_sha = index["battery_sha256"]
    prereg_sha = index["preregistration_sha256"]
    m72 = next(m for m in models if m["model_id"] == "Qwen/Qwen2.5-72B-Instruct")

    # 1. Stage 0 zero-hook drift tamper
    bad_s0 = deepcopy(m72)
    bad_s0["stage0_guards"]["zero_hook_swap"]["max_abs_drift"] = 0.99
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_s0, bat_sha, prereg_sha)

    # 2. Stage 1 residual conservation tamper
    bad_cons = deepcopy(m72)
    bad_cons["stage1_all_heads"]["passes"]["sec1_matched_positive"]["residual_conservation"]["resid_conserv_min_cos"] = 0.90
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_cons, bat_sha, prereg_sha)

    # 3. Stage 2A interior layer tamper (L_read = n_layers disallowed!)
    bad_lread = deepcopy(m72)
    bad_lread["stage2a_span_routing"]["discovery_targets"]["L_read"] = 80
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_lread, bat_sha, prereg_sha)

    # 4. Test A sublabel tamper
    bad_sub = deepcopy(m72)
    bad_sub["stage2a_span_routing"]["sealed_results"]["test_a_sublabel"] = "s1_swap_null"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_sub, bat_sha, prereg_sha)

    # 5. Test B pass tamper
    bad_tb = deepcopy(m72)
    bad_tb["stage2b_head_knockout"]["sealed_results"]["test_b_pass"] = True
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_tb, bat_sha, prereg_sha)

    # 6. 2x2 verdict tamper
    bad_v = deepcopy(m72)
    bad_v["verdict"]["outcome_label"] = "sparse_head_mediated_s1_retrieval"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_v, bat_sha, prereg_sha)


def test_governance_verified_review_and_b1_b8_p1_p7_disclosures():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "verified"
    assert manifest["status"] == "completed"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M023-T3")
    assert t3["status"] == "completed"
    assert t3["independent_review"]["verdict"] == "verified"
    assert t3["independent_review"]["reviewed_commit"] == "2f311a2a2558b857943826aa16b48c89e0723d53"
    assert t3["independent_review"]["author_family"] == "gemini"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["reviewer_model"] == "Opus 5.6"

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        # Prohibited Round-1 overclaims must be absent
        assert "not captured by a rank-1 uniform linear direction" not in text
        assert "ruling out a uniform 1-D linear direction" not in text
        assert "unsigned pre-`o_proj` order-flipping" not in text
        assert "crucially, `s1_full_swap` exceeds the sum of the two halves" not in text
        assert "reverses the model's choice by `> 100%`" not in text

        # B1: head-mask degeneracy & readout-window miss
        assert "6/5120" in text and "0/1600" in text
        assert "5/256" in text and "5/80" in text
        assert "uninformative about sparse attention heads inside the `L30-L60` (72B) / `L10-L25` (14B) readout window" in text
        assert "NOT evidence against sparse" in text.replace("**", "")
        # B2: substantial order-insensitive (scrambled) component
        assert "54.2%" in text and "28.5%" in text
        assert "0.2744" in text
        # B3: half-span asymmetry & exact super-additivity p-value
        assert "second-half-weighted" in text
        assert "0.0098" in text
        assert "0.0581" in text
        # B4: scoped Test A2 null
        assert "upper edge of the dose grid" in text
        assert "near miss" in text
        # B5: squared-norm definition & late-layer concentration
        assert "sum of per-layer output squared-norm differences at `stem_last` only" in text
        assert "52.1%" in text and "40.2%" in text
        assert "27.8%" in text and "29.4%" in text
        # B8: late arm clearly marked diagnostic / post hoc
        assert "post-hoc full vs late" in text
        # Reachability & norm ratio & MDE
        assert "all_heads_s2_bland" in text
        assert "NOT independent proof" in text
        assert "z_bland_norm_ratio_vs_top_union" in text
        assert "d_z = 0.887" in text
        assert "0.000e+00" in text

    # Report-specific B6/R2-1, B7, P1, P3, P4, P5, P6, P7 checks
    assert "two-step (two-ULP)" in report
    assert "batched 28.875/29.000 vs singleton 29.125/29.250" in report
    assert "batched 27.250/29.000 vs singleton 27.375/29.000" in report
    assert "batched 23.750/25.500 vs singleton 23.625/25.375" in report
    assert "batched 24.250/25.750 vs singleton 24.250/25.625" in report
    assert "raw discovery bland swings still rising monotonically" in report
    assert "-0.008, -0.081, -0.058, +0.184" in report and "-0.008, -0.081, -0.058, +0.184" in readme
    assert "15:33:49.175Z" in report and "15:36:02.450Z" in report
    assert "92a5682ad0c24dafbd332276b6605c31" in report
    assert "0.0776" in report and "0.0693" in report  # P1 14B discovery non-significance
    assert "120.1%` (discovery) to `40.4%`" in report  # P3 bidirectional drop
    assert "no random arm matches `top_zsep_k5pct`'s high baseline bland norm" in report  # P4
    assert "0.1973" in report and "-0.573" in report  # P4 post-hoc Test B contrasts
    assert "mathematically expected by construction" in report  # P5
    assert "0.283" in report and "0.553" in report and "0.9779" in report  # P6 norm confound
    assert "manually rounded `recorded_at_utc`" in report  # P7
