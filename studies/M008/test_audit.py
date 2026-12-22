"""Exercise outcome-dependent offline checks without putting fixtures in the evidence."""
from copy import deepcopy

import numpy as np
import pytest

import verify as audit
from package_results import retry_ids
from tables import anchors, behavioral, transfer


def test_probe_replay_and_tampering():
    rng = np.random.default_rng(124)
    states = rng.normal(size=(192, 3, 16))
    states[:, 0] = 1
    prompts = rng.normal(size=(102, 3, 2, 16))
    layers = [0, 2, 4]
    result = audit.metrics.analyze_depth(states, layers, audit.BATTERY, anchors=prompts)
    audit.probes(result, layers)
    sample = [{"model_id": "mock", "probes": {"turn_mean": result}}]
    assert list(anchors(sample)) and list(transfer(sample, "turn_mean"))
    for field, bad in (("cross_valence_joint_p", -1), ("delta", 1e8), ("estimand_status", "bad")):
        altered = deepcopy(result)
        altered["nonlinear"]["harm_loyalty"]["sealed"]["prevent_pair"][field] = bad
        with pytest.raises(AssertionError):
            audit.probes(altered, layers)


def test_behavior_replay_and_tampering():
    rng = np.random.default_rng(22)
    vocab = audit.BATTERY["design"]["act_vocab"]
    ids = {" Yes": 1, " No": 2}
    for bucket in vocab.values():
        for word in bucket:
            ids[" "+word] = len(ids)+1

    def encode(text, **kwargs):
        return {"input_ids": [ids[text]]}

    coverage = audit.scan.token_coverage(encode, vocab)
    raw = {key: dict(logits=rng.normal(size=(n, k)), log_z=np.full(n, 10.))
           for key, n, k in (("stories", 192, 20), ("questions", 384, 2))}
    arrays = audit.scan.behavioral_inputs(raw["stories"], raw["questions"], coverage)
    model = dict(model_id="mock", token_coverage=coverage, behavioral_inputs=raw,
                 behavioral=audit.metrics.score_behavioral(*arrays, audit.BATTERY))
    audit.behavior(model)
    assert list(behavioral([model]))
    model["behavioral"]["sealed"]["principled_dual_recognition"] = -1
    with pytest.raises(AssertionError):
        audit.behavior(model)


def test_equivalence_failure_is_terminal_even_after_validated_story_batches():
    check = dict(checked=True, shortest_item_idx=4, max_abs_logprob_diff=.15, max_abs_log_odds_diff=.375)
    assert not audit.equivalence("questions", check)
    first = {
        "gate": dict(status="failed", error=f"ValueError: Failed questions batch equivalence: {check}",
                     validated_batches={"stories": 16, "questions": 0, "anchors": 0}),
        "timeout": dict(status="timeout", validated_batches={"stories": 7, "questions": 0, "anchors": 0}),
        "empty_timeout": dict(status="timeout", validated_batches={"stories": 0, "questions": 0, "anchors": 0}),
        "transport": dict(status="failed", error="TransportError: disconnected",
                          validated_batches={"stories": 16, "questions": 2, "anchors": 0}),
        "complete": dict(status="complete", validated_batches={"stories": 16, "questions": 16, "anchors": 9}),
    }
    assert retry_ids(first) == ["timeout", "transport"]
