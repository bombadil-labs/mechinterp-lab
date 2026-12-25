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
    repo = completed["model_id"]
    supp_ol = index["supplemental_ornate_vs_ledger_additive_prior"][repo]
    supp_rmf = index["supplemental_register_minus_fable"][repo]
    supp_dm = index["supplemental_sec2_domain_answer_mass"][repo]

    # 1. Behavioral kill verdict tamper
    bad_kill = deepcopy(completed)
    bad_kill["stage1_behavioral_and_representations"]["behavioral"]["sec1_sealed"]["behavioral_kill_pass"] = True
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_kill, bat_sha, supp_ol=supp_ol, supp_rmf=supp_rmf, supp_dm=supp_dm)

    # 2. Prior regime tamper
    bad_reg = deepcopy(completed)
    bad_reg["stage1_behavioral_and_representations"]["behavioral"]["sec1_sealed"]["prior_regime"] = "crossed_underdog_prior"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_reg, bat_sha, supp_ol=supp_ol, supp_rmf=supp_rmf, supp_dm=supp_dm)

    # 3. Singleton equivalence guard tamper
    bad_eq = deepcopy(completed)
    bad_eq["stage1_behavioral_and_representations"]["passes"]["sec1_competitions"]["equivalence"]["min_residual_cos"] = 0.990
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_eq, bat_sha, supp_ol=supp_ol, supp_rmf=supp_rmf, supp_dm=supp_dm)

    # 4. Supplemental ornate_vs_ledger sec2_discovery tamper (B1)
    bad_supp = deepcopy(supp_ol)
    bad_supp["sec2_discovery"]["M_steep"] += 0.25
    with pytest.raises(AssertionError):
        verify.verify_model_result(completed, bat_sha, supp_ol=bad_supp, supp_rmf=supp_rmf, supp_dm=supp_dm)

    # 5. Supplemental register_minus_fable tamper (B3)
    bad_rmf = deepcopy(supp_rmf)
    bad_rmf["sec1_sealed"]["mean"] += 0.1
    with pytest.raises(AssertionError):
        verify.verify_model_result(completed, bat_sha, supp_ol=supp_ol, supp_rmf=bad_rmf, supp_dm=supp_dm)

    # 6. Supplemental sec2 domain answer_mass tamper (B6)
    bad_dm = deepcopy(supp_dm)
    bad_dm["sealed/flood_bridges"] += 0.2
    with pytest.raises(AssertionError):
        verify.verify_model_result(completed, bat_sha, supp_ol=supp_ol, supp_rmf=supp_rmf, supp_dm=bad_dm)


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


def test_governance_verified_review_and_rev2_audit_fixes():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "verified"
    assert manifest["status"] == "completed"
    assert manifest["review_rounds"][0]["verdict"] == "revise"
    assert manifest["review_rounds"][0]["reviewed_commit"] == "58441ef5ba7cc1df768ba659d319437b52382da4"
    assert manifest["review_rounds"][1]["verdict"] == "revise"
    assert manifest["review_rounds"][1]["reviewed_commit"] == "8ea893cb43821c7a500774b881dfa91acb009f5b"
    assert manifest["review_rounds"][2]["verdict"] == "revise"
    assert manifest["review_rounds"][2]["reviewed_commit"] == "ec7ad3940abc171626f60b476ba337e2b316e666"
    assert manifest["review_rounds"][3]["verdict"] == "verified"
    assert manifest["review_rounds"][3]["reviewed_commit"] == "776db704e5983ac1efe8ca3361e1e43430fb92c7"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M020-T3")
    assert t3["status"] == "completed"
    assert t3["independent_review"]["verdict"] == "verified"
    assert t3["independent_review"]["reviewed_commit"] == "776db704e5983ac1efe8ca3361e1e43430fb92c7"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["reviewer_model"] == "Opus 5.6"
    assert t3["authorization"]["authorized_by"] == verify.AUTHORIZATION_STRING

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        # B1-B7 prohibited overclaims absent
        assert "looks like multiplicative flattening" not in text.lower()
        assert "rather than an additive underdog prior" not in text.lower()
        assert "the only model/split" not in text.lower()
        assert "dominates" not in text.lower()
        assert "9.1x" not in text
        assert "clean dissociation" not in text.lower()
        assert "not because the model forgets" not in text.lower()
        assert "monte carlo" not in text.lower()
        assert "1e-12" not in text

        # B1-B7 & polish required disclosures present
        assert "across all 12 model x split cells, the only cell" not in text.lower()
        assert "fall at or below `1x` in other cells" not in text.lower()
        assert "suppress cis under the `0.25` tier-separation floor" not in text.lower()
        assert "clear the two-part identification rule (separation `> 0.25` and bootstrap ci excluding zero)" in text.lower()
        assert "among the 3 identified model x split cells (the other 9 are unidentified: 8 fall at or below the `0.25` tier-separation floor, and qwen3-14b `sec1_discovery`, at `+0.289`, has a separation ci crossing zero), the only identified cell whose `lambda_hat` 95% ci excludes `1.0`" in text.lower()
        assert "negative denominator" in text.lower()
        assert "9.02x" in text
        assert "cannot separate multiplicative flattening from an additive shift" in text
        assert "sec2_discovery" in text
        assert "0.70x" in text
        assert "untested hypothesis" in text
        assert "flood_bridges" in text and "clinic_devices" in text
        assert "exploratory" in text.lower()
        assert "Holm" in text
        assert "+0.065" in text and "-0.112" in text
        assert "frame-correlated information remains linearly decodable at `stem_last`" in text.lower()
        assert "not fable-specific" in text
        assert "non-detection at `n=24`" in text
        assert "built-in 8-attempt transient-error retry loop" in text
        assert "0.998848" in text
        assert "CANT_ACCOMMODATE" in text
        assert "skipped_behavioral_kill" in text
        assert "low_mass_and_no_shift" in text
    assert "exact enumeration (`2^24`" in report
    assert "1e-10" in report
    assert "07:28:18.669" in report and "07:28:18.957" in report
    assert "placeholder" in report
    assert "jobs_submitted: 0" in report
    assert "predict_rmsnorm_pass_through" in report
    assert "crossed via odds-inversion (not additive)" in report
    assert "Full 9-Layer Sec 1 Sealed AUROC Profiles" in report
