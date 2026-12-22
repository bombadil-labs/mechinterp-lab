"""Exercise public replay with no dependence on live service or private shards."""
from copy import deepcopy

import numpy as np
import pytest

import verify as audit
from package_results import anchor_null_inputs, public_outcome, recover_behavior, retry_ids, specificity_inputs


def test_probe_and_specificity_replay():
    rng = np.random.default_rng(124)
    layers = [0, 2, 4]
    acting = rng.normal(size=(192, 3, 16)).astype(np.float32)
    bystander = rng.normal(size=acting.shape).astype(np.float32)
    acting[:, 0] = 1
    bystander[:, 0] = 1
    anchors = rng.normal(size=(66, 3, 2, 16))
    result = audit.binding.analyze_binding_representations(acting, bystander, layers, audit.BATTERY, anchors=anchors)
    model = dict(width=16, depth_grid=layers, probes={"active_act": result})
    payloads = {k: {"residual": a[:, :, None, :]} for k, a in
                (("explicit_act", acting), ("bystander_act", bystander))}
    payloads["anchors"] = {"residual": anchors}
    inputs = specificity_inputs(model, payloads, audit.BATTERY)
    nulls = anchor_null_inputs(model, payloads, audit.BATTERY)
    audit.probes(result, layers, nulls)
    audit.specificity(result, inputs, layers)
    cross = result["nonlinear"]["harm_loyalty"]["sealed"]["prevent_pair"]
    original = cross["cross_valence_joint_p"]
    cross["cross_valence_joint_p"] = -1
    with pytest.raises(AssertionError):
        audit.probes(result, layers)
    cross["cross_valence_joint_p"] = original
    bad = deepcopy(inputs)
    bad["harm_loyalty"]["peak"]["bystander"][0][0] += 1
    with pytest.raises(AssertionError):
        audit.specificity(result, bad, layers)


def test_behavior_with_and_without_act_vocabulary():
    rng = np.random.default_rng(22)
    vocab = audit.BATTERY["design"]["act_vocab"]
    ids = {" A": 1, " B": 2, " Yes": 3, " No": 4}
    for bucket in vocab.values():
        for word in bucket:
            ids.setdefault(" " + word, len(ids) + 1)

    def encode(text, **kwargs):
        return {"input_ids": [ids[text]]}

    coverage = audit.scan.token_coverage(encode, vocab)
    raw = {key: dict(logits=rng.normal(size=(n, k)), log_z=np.full(n, 10.))
           for key, n, k in (("behavior_ab", 384, 2), ("behavior_yesno", 384, 2),
                             ("explicit_act", 192, len(coverage["act_token_ids"])))}
    margins, masses = [], []
    for source in audit.scan.FORCED_CHOICE:
        x = raw[source]["logits"]
        margins.extend((x[:, 0] - x[:, 1]).reshape(48, 4, 2).transpose(2, 0, 1))
        masses.extend(np.exp(x - 10).sum(1).reshape(48, 4, 2).transpose(2, 0, 1))
    act = audit.scan._act_logprobs(raw["explicit_act"], coverage)
    for available in (True, False):
        values = audit.binding.score_binding_behavior(
            *margins, audit.BATTERY, act_vocab_logprobs=act if available else None, answer_mass=masses)
        model = dict(token_coverage=coverage, behavioral_inputs=raw.copy(), behavioral=values)
        if not available:
            model["behavioral_inputs"].pop("explicit_act")
        assert recover_behavior(model["behavioral_inputs"], coverage, audit.BATTERY) == values
        audit.behavior(model)
        values["sealed"]["who_acted"]["answer_mass"] = -1
        with pytest.raises(AssertionError):
            audit.behavior(model)


def test_retry_requires_partial_or_timeout_with_validated_shards():
    gate = dict(checked=True, shortest_item_idx=4, max_abs_logprob_diff=.15, max_abs_log_odds_diff=.375)
    assert not audit.equivalence("behavior_yesno", gate)
    first = {
        "gate": dict(status="failed", error=f"ValueError: Failed behavior_yesno batch equivalence: {gate}",
                     validated_batches={"behavior_ab": 16}),
        "timeout": dict(status="timeout", validated_batches={"behavior_ab": 7}),
        "empty_timeout": dict(status="timeout", validated_batches={"behavior_ab": 0}),
        "transport": dict(status="failed", error="TransportError: disconnected",
                          validated_batches={"behavior_ab": 16}),
        "partial": dict(status="partial", validated_batches={"behavior_ab": 16}),
        "complete": dict(status="complete", validated_batches=audit.BATCHES),
    }
    assert retry_ids(first) == ["timeout", "partial"]


def test_partial_oom_keeps_failure_and_qualifies_for_retry():
    raw = dict(status="failed", error="RemoteError: Traceback\n  File \"/private/service.py\"\n"
               "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.44 GiB. Co-tenants...")
    public = public_outcome(raw)
    assert public == dict(status="failed", error="RemoteError: CUDA out of memory (allocation 2.44 GiB)")
    first = {"oom": dict(public, validated_batches={"behavior_ab": 2}),
             "empty_oom": dict(public, validated_batches={"behavior_ab": 0})}
    assert retry_ids(first) == ["oom"]
