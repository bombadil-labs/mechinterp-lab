"""Offline audit tests for M018 Move-0 packaging, tamper detection, GFM tables, and governance."""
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


def test_tamper_detection_analyses_a_b_c_and_equivalence():
    _, index, models = tables.load()
    sub_sha = index["subversion_battery_sha256"]
    ud_sha = index["underdog_battery_sha256"]
    completed = next(m for m in models if m["status"] == "complete")

    # 1. Analysis A exhaust_verdict tamper
    bad_a = deepcopy(completed)
    bad_a["analysis"]["analysis_a_prediction_error_exhaust"]["underdog_all"]["story_last"]["peak"]["by_surprisal"]["s3_full_nll"]["exhaust_verdict"] = "predominantly_surprisal_exhaust"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_a, sub_sha, ud_sha)

    # 2. Analysis B rocky_prior_regime tamper
    bad_b = deepcopy(completed)
    bad_b["analysis"]["analysis_b_rocky_genre_prior"]["splits"]["sealed"]["rocky_prior_regime"] = "crossed_signed_prior"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_b, sub_sha, ud_sha)

    # 3. Analysis C status_cue_verdict tamper
    bad_c = deepcopy(completed)
    bad_c["analysis"]["analysis_c_status_cue_control"]["s2_last"]["peak"]["status_cue_verdict"] = "weaker_cue_detected"
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_c, sub_sha, ud_sha)

    # 4. Singleton equivalence guard tamper
    bad_eq = deepcopy(completed)
    bad_eq["passes"]["rocky_s3"]["equivalence"]["max_abs_mean_nll_diff"] = 0.05
    with pytest.raises(AssertionError):
        verify.verify_model_result(bad_eq, sub_sha, ud_sha)


def test_preregistration_check_fails_closed_on_missing_commit():
    prereg, index, _ = tables.load()
    bad_index = deepcopy(index)
    bad_index["preregistration_commit"] = "0" * 40
    with pytest.raises(AssertionError, match="Failed to verify studies/M018/preregistration.json"):
        verify.verify_preregistration(prereg, bad_index)


def test_governance_verified_review_and_caveat_honesty():
    manifest = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "verified"
    assert manifest["status"] == "completed"
    assert manifest["review_rounds"][0]["verdict"] == "revise"
    assert manifest["review_rounds"][0]["reviewed_commit"] == "ef6630a84b9efd30369fa4d119bc64715f25177e"
    assert manifest["review_rounds"][1]["verdict"] == "revise"
    assert manifest["review_rounds"][1]["reviewed_commit"] == "b95295edad515a4e8debcfeeec54a0aeb603ef8e"
    assert manifest["review_rounds"][2]["verdict"] == "verified"
    assert manifest["review_rounds"][2]["reviewed_commit"] == "63234d56a1ee2d76925897cb1475739972272cfe"
    t3 = next(t for t in manifest["tasks"] if t["id"] == "M018-T3")
    assert t3["status"] == "completed"
    assert t3["independent_review"]["verdict"] == "verified"
    assert t3["independent_review"]["reviewed_commit"] == "63234d56a1ee2d76925897cb1475739972272cfe"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["authorization"]["authorized_by"] == verify.AUTHORIZATION_STRING

    readme = (HERE / "README.md").read_text(encoding="utf-8")
    report = (HERE / "report.md").read_text(encoding="utf-8")
    for text in (readme, report):
        assert "{n_" not in text and "{m_" not in text
        assert "cleanly rejected" not in text.lower()
        assert "upper bound" not in text.lower()
        assert "single-archer" not in text.lower()
        assert "unnamed archer" not in text.lower()
        assert "two-contestant event bulletin" in text
        assert "folkloric vignette about a lone competitor" in text
        assert "excludes the shared pre-name opening clause" in text
        assert "review thread for PR #114" in text
        assert "exact paired sign-flip test governs" in text
        assert "nonsignificant point shift" in text
        assert "not reducible to a linear effect of summed S3 NLL" in text
        assert "crossing precondition failed in 3/3 models" in text
        assert "19cb781" in text
        assert "4.4%" in text
        assert "re-extraction" in text
        assert "1.176" in text and "1.098" in text
        assert "s1" in text and "confound" in text.lower()
        assert "n = 8" in text or "n=8" in text
        assert "exploratory" in text.lower()
        assert "Qwen2.5-7B-Instruct" in text
        assert "Llama-3.1-8B-Instruct" in text
        assert "residual-stream units" in text
        assert "nats" in text
