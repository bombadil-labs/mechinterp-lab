"""Offline audit tests for M017 packaging, replay, tamper detection, and governance."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import package_results as pack
import tables
import verify


def test_public_bundle_passes_full_audit():
    checks = verify.verify()
    assert len(checks) >= 12


@pytest.mark.parametrize(("status", "error", "shards", "allowed"), [
    ("timeout", "Exceeded 2400.0s model deadline", 1, True),
    ("failed", "remote deployment unavailable", 4, True),
    ("failed", "remote out of memory", 2, True),
    ("failed", "remote execution error", 1, True),
    ("timeout", "Exceeded 2400.0s model deadline", 0, False),
    ("failed", "remote deployment unavailable", 0, False),
    ("failed", "h36 reachability guard failed", 12, False),
    ("failed", "zero-hook integrity failed", 12, False),
    ("failed", "batch equivalence failed", 1, False),
    ("failed", "tokenizer equivalence failed", 1, False),
    ("skipped", "", 0, False),
    ("complete", "", 32, False),
])
def test_retry_eligibility_gate(status, error, shards, allowed):
    attempt = dict(
        status=status,
        errors={"error": error} if error else {},
        stage1_shards={"subversion_s1": {"shards": [None] * shards}},
    )
    assert pack.retryable(attempt) is allowed


def test_units_honesty_and_caveats_in_rendered_blocks():
    index, models = tables.load()
    f = tables.findings(index, models)
    p = tables.provenance(index, models)
    ev = tables.evidence(index, models)
    assert "residual-stream units" in f
    assert "nats/token" in f
    assert "calibration_ok" in f
    assert "B4 weak-surprisal caveat" in p
    assert "B4 weak-surprisal caveat" in ev
    assert "pipeline sanity check" in p
    assert "Explicit exploratory label" in ev
    assert "must not" in ev


def test_tamper_detection_stage1_stage2_and_calibration():
    index, models = tables.load()
    sub_b, sub_sha, _, ud_sha = pack.scan.load_batteries()
    model = models[0]
    attempt = model["attempts"][0]
    run = index["invocations"][0]

    # 1. Stage 1 Rocky regime tamper detection
    bad_s1 = deepcopy(attempt)
    bad_s1["stage1_representations"]["analysis"]["story_last_token"]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["rocky_regime"] = "genre_subversion"
    with pytest.raises(AssertionError):
        verify.verify_attempt(bad_s1, model["model_id"], run, sub_b, sub_sha, ud_sha)

    # 2. Stage 2 calibration tamper detection
    bad_cal = deepcopy(attempt)
    bad_cal["stage2_twist_dial"]["alpha_calibration"]["calibration_ok"] = not attempt["stage2_twist_dial"]["alpha_calibration"]["calibration_ok"]
    with pytest.raises(AssertionError):
        verify.verify_attempt(bad_cal, model["model_id"], run, sub_b, sub_sha, ud_sha)

    # 3. Stage 2 Gate G4 scoring tamper detection
    bad_s2 = deepcopy(attempt)
    bad_s2["stage2_twist_dial"]["scoring"]["arms"]["subversion_s1"]["twist"]["delta"] += 0.25
    with pytest.raises(AssertionError):
        verify.verify_attempt(bad_s2, model["model_id"], run, sub_b, sub_sha, ud_sha)
