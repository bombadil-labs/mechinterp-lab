"""Test offline replay and ensure failed-equivalence attempts cannot be retried."""
from copy import deepcopy

import pytest

import package_results as pack
import tables
import verify


def test_public_bundle():
    assert verify.verify()


def test_retry_without_a_complete_pass_reports_coverage_only():
    index, models = tables.load()
    battery, _ = pack.scan.load_battery()
    evidence = tables.evidence(index, models, battery)
    assert "During the Round 2 retry, `Qwen2.5-72B-Instruct` reached 6/24 behavioral shards" in evidence
    assert "Round 2 sealed measurements" not in evidence


@pytest.mark.parametrize(("status", "error", "validated", "allowed"), [
    ("timeout", "remote timeout", 1, True),
    ("partial", "remote execution error", 1, True),
    ("failed", "remote out of memory", 1, True),
    ("failed", "remote execution error", 1, False),
    ("timeout", "remote timeout", 0, False),
    ("failed", "remote out of memory", 0, False),
    ("partial", "batch equivalence failed", 24, False),
    ("partial", "tokenizer equivalence failed", 24, False),
    ("complete", "remote timeout", 24, False),
])
def test_retry_gate(status, error, validated, allowed):
    attempt = dict(status=status, errors={"story_open": error},
                   passes={"behavior_yesno": {"shards": [None] * validated}})
    assert pack.retryable(attempt) is allowed


def test_replay_detects_tampered_behavior():
    index, models = verify.tables.load()
    battery, _ = pack.scan.load_battery()
    model = next((m for m in models if "behavioral" in m["attempts"][0]), None)
    if model is None:
        pytest.skip("No completed first-round behavioral pass")
    attempt = deepcopy(model["attempts"][0])
    attempt["behavioral"]["sealed"]["was_underdog"]["answer_mass"] += .1
    with pytest.raises(AssertionError, match="answer_mass"):
        verify.verify_attempt(attempt, model["model_id"], index["invocations"][0], battery)
