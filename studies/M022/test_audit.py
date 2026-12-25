"""Offline audit tests for M022 Move-2 packaging, tamper detection, GFM tables, and governance."""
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
    with pytest.raises(AssertionError, match="Failed to verify studies/M022/preregistration.json"):
        verify.verify_preregistration(prereg, bad_index)


def test_tamper_detection_stage1_stage2_null_site_and_equivalence():
    _, index, models = tables.load()
    bat_sha = index["battery_sha256"]
    q72 = next(m for m in models if m["model_id"] == "Qwen/Qwen2.5-72B-Instruct")

    # 1. Stage 1 behavioral kill tamper
    bad_kill = deepcopy(q72)
    bad_kill["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]["sec1_sealed"]["behavioral_kill_pass"] = False
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_kill, bat_sha)

    # 2. Stage 1 gain_ambiguous tamper
    bad_gain = deepcopy(q72)
    bad_gain["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]["sec1_sealed"]["gain_ambiguous"] = True
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_gain, bat_sha)

    # 3. Null-site s1_name_first tamper
    bad_null = deepcopy(q72)
    bad_null["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_positive"]["null_site_control"]["mean_sealed_auroc_layers_1_plus"] = 0.65
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_null, bat_sha)

    # 4. Singleton equivalence floor tamper (< 0.995)
    bad_eq = deepcopy(q72)
    bad_eq["stage1_behavioral_and_representations"]["passes"]["sec1_3p_roles"]["equivalence"]["min_residual_cos"] = 0.990
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_eq, bat_sha)

    # 5. Stage 2 calibration_ok tamper
    bad_cal = deepcopy(q72)
    bad_cal["stage2_role_transplant_and_necessity"]["by_pair"]["matched_positive"]["calibration"]["calibration_ok"] = True
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_cal, bat_sha)


def test_opus_r3_nec_no_patch_end_disclosure_rule():
    fake_unresolved = dict(
        verdict=dict(g4_3p_sufficiency_pass=True, g4_necessity_pass=False),
        exp3_necessity=dict(
            nec_drift_check=dict(
                row_bound_pass=True,
                abs_mean_pass=True,
                effect_ratio_pass=False,
                passed=False,
            )
        ),
    )
    msg = tables._nec_drift_disclosure(fake_unresolved)
    assert "UNRESOLVED" in msg and "effect_ratio_pass" in msg

    fake_clean = dict(
        verdict=dict(g4_3p_sufficiency_pass=True, g4_necessity_pass=True),
        exp3_necessity=dict(
            nec_drift_check=dict(
                row_bound_pass=True,
                abs_mean_pass=True,
                effect_ratio_pass=True,
                passed=True,
            )
        ),
    )
    assert tables._nec_drift_disclosure(fake_clean).startswith("pass")


def test_governance_verified_review_and_honesty_disclosures():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "verified"
    assert manifest["status"] == "completed"
    assert manifest["review_rounds"][0]["verdict"] == "revise"
    assert manifest["review_rounds"][0]["reviewed_commit"] == "d0fb18de3314ef847386581b64da90c3389d89b6"
    assert manifest["review_rounds"][1]["verdict"] == "verified"
    assert manifest["review_rounds"][1]["reviewed_commit"] == "04c6761ad0306aea5bace6ab82fdc80589a4824f"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M022-T3")
    assert t3["status"] == "completed"
    assert t3["independent_review"]["verdict"] == "verified"
    assert t3["independent_review"]["reviewed_commit"] == "04c6761ad0306aea5bace6ab82fdc80589a4824f"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["reviewer_model"] == "Opus 5.6"
    assert t3["authorization"]["authorized_by"] == verify.AUTHORIZATION_STRING

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        # B1-B3 prohibited overclaims absent
        assert "driven by `d_pos" not in text.lower()
        assert "driven entirely by" not in text.lower()
        assert "empirically bound single-token bf16 batching jitter" not in text.lower()
        assert "mass_drop <= +0.001`" not in text
        assert "entropy_increase <= +0.008`" not in text
        assert "| Base commit | 5f2d5a467b1f9c537ac8d1798f4a712ca4b76bf1 |" not in text

        # B1-B3 & Polish 1-8 required disclosures present
        assert "calibration_failed_skipped_sealed" in text
        assert "skipped_behavioral_kill" in text
        assert "not run (cal fail)" in text
        assert "not run (kill skip)" in text
        assert "s1_name_first" in text
        assert "bit-identical" in text
        assert "0.998710" in text
        assert "COLD" in text
        assert "nec_no_patch_end" in text
        assert "gain_ambiguous" in text
        assert "uncorrected" in text.lower()
        assert "Bonferroni" in text
        assert "0.0625" in text and "0.1250" in text
        assert "bf16 resolution" in text
        assert "-0.0417" in text
        assert "only informative" in text
        assert "What This Stage 2 Null Does and Does Not Show" in text
        assert "untested" in text.lower()
        assert "0.03125" in text
        assert "3.0x" in text
        assert "0.0011" in text and "0.0081" in text
    assert "single-row estimate of batching jitter" in report
    assert "exchangeable" in report
    assert "| Base commit | — | 5f2d5a467b1f9c537ac8d1798f4a712ca4b76bf1 |" in report
    assert "sec2_discovery" in report
    assert "sec1_discovery" in report
    assert "sec2_sealed" in report
    assert "empirical_drift_to_role_signal_ratio" in report or "Drift-to-Role-Signal" in report
