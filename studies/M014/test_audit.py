"""Offline audit tests for M014 packaging, replay, tamper detection, and retry gating."""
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
    assert len(checks) >= 9


@pytest.mark.parametrize(("status", "error", "shards", "allowed"), [
    ("timeout", "Exceeded 2400.0s model deadline", 1, True),
    ("failed", "remote deployment unavailable", 4, True),
    ("failed", "remote out of memory", 2, True),
    ("failed", "remote execution error", 1, True),
    ("failed", "remote timeout", 1, True),
    ("timeout", "Exceeded 2400.0s model deadline", 0, False),
    ("failed", "remote deployment unavailable", 0, False),
    ("failed", "h36 reachability guard failed", 24, False),
    ("failed", "zero-hook integrity failed", 24, False),
    ("failed", "batch equivalence failed", 1, False),
    ("failed", "tokenizer equivalence failed", 1, False),
    ("skipped", "", 0, False),
    ("complete", "", 24, False),
])
def test_retry_eligibility_gate(status, error, shards, allowed):
    attempt = dict(
        status=status,
        errors={"error": error} if error else {},
        stage1_shards={"shards": [None] * shards},
    )
    assert pack.retryable(attempt) is allowed


def test_empty_round2_stage2_omits_empty_causal_tables():
    index, models = tables.load()
    r2_attempts = [m["attempts"][1] for m in models if len(m["attempts"]) == 2]
    r2_s2_complete = [a for a in r2_attempts if a.get("stage2_causal", {}).get("status") == "complete"]
    ev = tables.evidence(index, models)
    if r2_attempts and not r2_s2_complete:
        r2_part = ev.split("## Round 2 sealed measurements")[-1]
        assert "Gate G4 causal readouts" not in r2_part
        assert "no Round 2" in r2_part


def test_non_diagnostic_ingredient_and_de_overclaimed_prose():
    index, models = tables.load()
    f = tables.findings(index, models)
    ev = tables.evidence(index, models)
    assert "non-diagnostic" in f
    assert "yes_ctrl" in f
    assert "unlocked" not in f
    assert "model(s)" not in f
    assert "1–2 bf16 steps" not in f
    assert "1 bf16 step and 3 bf16 steps from zero" in f
    assert "fixed L32 only" in f
    assert "+2.406 (133/1001)" in ev
    assert "+4.328 (1/1001)" in ev
    qwen = next(m for m in models if m["model_id"] == "Qwen/Qwen2.5-7B-Instruct")
    diag = tables.ingredient_control_diagnostics(qwen["attempts"][0])
    assert diag["yes_ctrl_passes_both"] is True
    assert diag["triumph_q_passes_both"] is True


def test_tamper_detection_stage1_stage2_and_m013_crosscheck():
    index, models = tables.load()
    battery, _ = pack.scan.m013.load_battery()
    complete_model = next((m for m in models if any(a["status"] == "complete" for a in m["attempts"])), None)
    assert complete_model is not None, "Expected at least one completed model"
    attempt = next(a for a in complete_model["attempts"] if a["status"] == "complete")
    run = index["invocations"][attempt["round"] - 1]

    # 1. Stage 1 tamper detection
    bad_s1 = deepcopy(attempt)
    bad_s1["stage1_questions"]["questions"]["is_underdog_triumph"]["ridge"]["v_triumph_q"]["peak"]["sealed"]["conjunctive_int"]["delta"] += 0.5
    with pytest.raises(AssertionError):
        verify.verify_attempt(bad_s1, complete_model["model_id"], run, battery)

    # 2. Stage 2 tamper detection
    bad_s2 = deepcopy(attempt)
    bad_s2["stage2_causal"]["scoring"]["necessity"]["triumph"]["delta"] += 1.0
    with pytest.raises(AssertionError):
        verify.verify_attempt(bad_s2, complete_model["model_id"], run, battery)

    # 3. M013 behavioral logit cross-check tamper detection
    bad_m013 = deepcopy(attempt)
    bad_m013["stage1_shards"]["logit_inputs"]["logits"][0][0] += 5.0
    with pytest.raises(AssertionError):
        verify.verify_attempt(bad_m013, complete_model["model_id"], run, battery)
