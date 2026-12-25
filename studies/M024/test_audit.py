"""Offline audit tests for M024 packaging, tamper detection, GFM tables, and Opus 5.6 clauses."""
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


def test_governance_pending_review_and_opus_56_clauses():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "pending"
    assert manifest["status"] == "in_progress"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M024-T3")
    assert t3["status"] == "pending"
    assert t3["independent_review"]["verdict"] == "pending"
    assert t3["independent_review"]["author_family"] == "gemini"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["reviewer_model"] == "Opus 5.6"

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        # Clause 1: exact frozen-before-M024-sealed phrasing
        assert "before any M024 sealed arm" in text
        assert "M023 already evaluated" in text
        # Clause 2: pooled ratio (NOT claimed outlier-proof), win_role_consist_k5pct descriptive on 72B
        assert "outlier-proof" not in text.lower() or "not claimed to be outlier-proof" in text.lower()
        assert "win_role_consist_k5pct" in text
        assert "single-scenario numerator concentration" in text
        # Clause 3: 25% per-layer z_disp_norm deviation flag + overlaps
        assert "25%" in text
        assert "rand_win_norm_exact" in text
        assert "rand_win_layer_s0" in text
        # Clause 4: discovery flattening + MDE + 25% floor full-gate power
        assert "0.887" in text
        assert "0.000e+00" in text
        # Hook validation framing + secondary/exploratory 14B
        assert "all_heads_s2_bland" in text
        assert "mathematically expected by construction" in text
        assert "NOT independent proof" in text
        assert "secondary" in text.lower() and "exploratory" in text.lower()

    # Report-specific exact batched vs singleton logits & 6-invocation chronology
    assert "batched 27.250/29.000 vs singleton 27.375/29.000" in report
    assert "batched 31.500/29.750 vs singleton 31.500/29.875" in report
    assert "batched 23.750/25.500 vs singleton 23.625/25.375" in report
    assert "batched 26.000/25.125 vs singleton 26.000/25.125" in report
    assert "full_scan_resumed_attempt1" in report
    assert "full_scan_resumed_attempt2" in report
    assert "full_scan_resumed_attempt3" in report
