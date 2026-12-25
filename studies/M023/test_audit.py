"""Offline audit tests for M023 packaging, tamper detection, GFM tables, and governance."""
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
    assert len(checks) >= 9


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


def test_governance_pending_review_and_opus_epistemological_disclosures():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "pending"
    assert manifest["status"] == "in_review"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M023-T3")
    assert t3["status"] == "pending"
    assert t3["independent_review"]["verdict"] == "pending"
    assert t3["independent_review"]["author_family"] == "gemini"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["reviewer_model"] == "Opus 5.6"

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        assert "distributed_non_sparse_s1_retrieval" in text
        assert "order_sensitive_distributed_s1_span" in text
        assert "unsigned pre-`o_proj`" in text
        assert "not carried by the `<= 5%` heads selected by this pre-`o_proj` activation ranking" in text
        assert "all_heads_s2_bland" in text
        assert "NOT independent proof" in text
        assert "z_bland_norm_ratio_vs_top_union" in text
        assert "attn_vs_mlp_energy_share" in text
        assert "s1_first_half_swap" in text and "s1_second_half_swap" in text
        assert "92a5682ad0c24dafbd332276b6605c31" in text or "PR #126" in text
        assert "d_z = 0.887" in text
    assert "92a5682ad0c24dafbd332276b6605c31" in report
    assert "baseline activation scale across perspectives" in report
    assert "0.000e+00" in readme and "0.000e+00" in report
