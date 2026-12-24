"""Offline audit tests for M020 Move-1 packaging, tamper detection, GFM tables, and governance."""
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
    assert len(checks) >= 12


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
    with pytest.raises(AssertionError, match="Failed to verify studies/M020/preregistration.json"):
        verify.verify_preregistration(prereg, bad_index)


def test_tamper_detection_stage1_behavioral_additive_and_equivalence():
    _, index, models = tables.load()
    bat_sha = index["battery_sha256"]
    completed = next(m for m in models if m["status"] == "complete")
    supp = index["supplemental_ornate_vs_ledger_additive_prior"][completed["model_id"]]

    # 1. Behavioral kill verdict tamper
    bad_kill = deepcopy(completed)
    bad_kill["stage1_behavioral_and_representations"]["behavioral"]["sec1_sealed"]["behavioral_kill_pass"] = True
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_kill, bat_sha, supp_ol=supp)

    # 2. Prior regime tamper
    bad_reg = deepcopy(completed)
    bad_reg["stage1_behavioral_and_representations"]["behavioral"]["sec1_sealed"]["prior_regime"] = "crossed_underdog_prior"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_reg, bat_sha, supp_ol=supp)

    # 3. Singleton equivalence guard tamper
    bad_eq = deepcopy(completed)
    bad_eq["stage1_behavioral_and_representations"]["passes"]["sec1_competitions"]["equivalence"]["min_residual_cos"] = 0.990
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_eq, bat_sha, supp_ol=supp)

    # 4. Supplemental ornate_vs_ledger closed-form tamper
    bad_supp = deepcopy(supp)
    bad_supp["sec1_sealed"]["M_steep"] += 0.25
    with pytest.raises(AssertionError):
        verify.verify_model_result(completed, bat_sha, supp_ol=bad_supp)


def test_g4_odds_inversion_label_rule():
    fake_inv = dict(
        additive_ci_pass=False,
        crossing_pass=True,
        additive_patch_pos=dict(identified=True, lambda_hat=-0.35),
    )
    assert tables._g4_additive_label(fake_inv) == "crossed via odds-inversion (not additive)"

    fake_add = dict(
        additive_ci_pass=True,
        crossing_pass=True,
        additive_patch_pos=dict(identified=True, lambda_hat=0.85),
    )
    assert tables._g4_additive_label(fake_add) == "additive + crossed"


def test_governance_pending_review_and_caveat_honesty():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "pending"
    assert manifest["status"] == "in_review"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M020-T3")
    assert t3["status"] == "pending"
    assert t3["independent_review"]["verdict"] == "pending"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["reviewer_model"] == "Opus 5.6"
    assert t3["authorization"]["authorized_by"] == verify.AUTHORIZATION_STRING

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        assert "Qwen3-14B" in text
        assert "Llama-3.1-8B (Base)" in text
        assert "Llama-3.1-8B-Instruct" in text
        assert "Qwen2.5-72B-Instruct" in text
        assert "Llama-3.1-70B-Instruct" in text
        assert "Qwen2.5-7B-Instruct" in text
        assert "0.998848" in text
        assert "CANT_ACCOMMODATE" in text
        assert "skipped_behavioral_kill" in text
        assert "low_mass_and_no_shift" in text
        assert "ornate_vs_ledger" in text
        assert "The winner was" in text
        assert "nats" in text
    assert "predict_rmsnorm_pass_through" in report
    assert "crossed via odds-inversion (not additive)" in report
