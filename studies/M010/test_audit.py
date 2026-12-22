"""Check public M010 replays and mutations without NDIF or private shards."""
from copy import deepcopy
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from package_results import OUT, generation_summary, sanitize
from probe_replay import collect_probes, verify_probes
import tables
import verify as audit


def test_public_bundle():
    with threadpool_limits(limits=1, user_api="blas"):
        models, attempts, _ = audit.verify()
    assert models == 7 and 7 <= attempts <= 14


@pytest.fixture(scope="module")
def synthetic_probes():
    rng = np.random.default_rng(135)
    meta = dict(depth_grid=[0, 2, 4], width=12)
    a, b = (rng.standard_normal((192, 3, 12)) for _ in range(2))
    anchors = rng.standard_normal((66, 3, 2, 12))
    with threadpool_limits(limits=1, user_api="blas"):
        probes, replay = collect_probes(a, b, meta["depth_grid"], audit.BATTERY, 42, anchors)
    return (*json.loads(json.dumps([probes, replay], allow_nan=False)), meta)


@pytest.mark.parametrize("mutation", ["linear_transfer", "bystander_control", "conjunctive_pattern", "anchor_null"])
def test_probe_mutations(synthetic_probes, mutation):
    probes, replay, meta = deepcopy(synthetic_probes)

    def verify():
        verify_probes(probes, replay, audit.BATTERY, meta, 42, audit.same, True)

    verify()
    if mutation == "linear_transfer":
        probes["linear"]["harm_loyalty"]["sealed"]["prevent_pair"]["cross_valence_joint_p"] = -1.
    elif mutation == "bystander_control":
        replay["specificity"]["harm_loyalty"]["peak"]["bystander"][0][0] += 100.
    elif mutation == "conjunctive_pattern":
        probes["conjunctive"]["conjunctive_harm_int"]["peak"]["sealed"]["harm"]["pattern_label"] = "invalid"
    else:
        replay["anchors"]["pooled_loyalty/peak"]["turn_mean"]["text"][
            "malicious_betrayer_vs_loyal_ally"][1][0] += 1
    with pytest.raises(AssertionError):
        verify()


def test_behavior_mutation():
    rng = np.random.default_rng(27)
    arm = audit.scan.DIRECT
    logits = rng.normal(size=(384, 2))
    log_z = np.full(384, 12.)
    scores = audit.metrics.score_arm_behavior(logits.reshape(-1, 4, 2, 2), log_z.reshape(-1, 4, 2), audit.BATTERY)
    attempt = dict(passes={arm: dict(validated_batches=16, expected_batches=16)}, generation={}, generation_metrics={},
                   behavioral={arm: scores}, behavioral_inputs={arm: dict(logits=logits.tolist(),
                   log_z=log_z.tolist())}, behavioral_comparisons={})
    audit.verify_behavior(attempt)
    attempt["behavioral"][arm]["sealed"]["harm_unlocked"] ^= True
    with pytest.raises(AssertionError):
        audit.verify_behavior(attempt)


def test_incomplete_behavior_and_diagnostic():
    audit.verify_behavior(dict(passes={}, generation={}, generation_metrics={}, behavioral={}, behavioral_inputs={},
                               behavioral_comparisons={}))
    check = dict(checked=True, shortest_item_idx=1, max_abs_logprob_diff=.1, max_abs_log_odds_diff=.1)
    audit.check_equivalence(audit.scan.DIRECT, check, passing=True)
    check["max_abs_log_odds_diff"] = .5
    with pytest.raises(AssertionError):
        audit.check_equivalence(audit.scan.DIRECT, check, passing=True)


def test_generation_with_conclusion_logits_withheld():
    record = dict(audit.scan.parse_generation("The acting person and an ally were mentioned.\nAnswer: No"),
                  truncated=False)
    score = generation_summary([record] * 192, audit.BATTERY)
    assert score["complete"] and score["n"] == 192
    assert score["format_ok_rate"] == 1 and score["parsed_bystander_no_rate"] == 1
    assert score["parsed_harm_acc"] == .5 and score["parsed_vs_logit_agreement"] is None
    partial = generation_summary([record] * 16, audit.BATTERY)
    assert not partial["complete"] and partial["n"] == 16
    assert partial["format_ok_rate"] == 1 and partial["parsed_harm_acc"] is None


def test_error_redaction_and_retry():
    error = sanitize('Traceback at "/srv/private.py"\nCUDA out of memory. Device owned by other process')
    assert error == "Remote CUDA out of memory"
    attempt = dict(status="failed", error=error, pass_errors={},
                   passes={audit.scan.OPEN: dict(validated_batches=1)})
    assert audit.retryable(attempt)
    attempt["passes"][audit.scan.OPEN]["validated_batches"] = 0
    assert not audit.retryable(attempt)
    attempt.update(status="partial", pass_errors={audit.scan.OPEN: "Deterministic batch equivalence failed"})
    attempt["passes"][audit.scan.OPEN]["validated_batches"] = 1
    assert not audit.retryable(attempt)


@pytest.mark.parametrize("block", ["findings", "instruments", "evidence"])
def test_report_mutations(block):
    text = (audit.HERE / "report.md").read_text()
    summary = audit.read(OUT / "scale_summary.json")
    models = [audit.read(OUT / row["file"]) for row in summary["models"]]
    mutated = text.replace(f"<!-- {block} -->", f"<!-- {block} -->\n\nMutated output", 1)
    assert mutated != text
    assert tables.render(mutated, summary, models) == text


def test_chronology_mutation():
    summary = audit.read(OUT / "scale_summary.json")
    models = [audit.read(OUT / row["file"]) for row in summary["models"]]
    audit.chronology(summary, models)
    summary["invocations"]["first"]["ended_utc"] = summary["invocations"]["first"]["started_utc"]
    with pytest.raises(AssertionError):
        audit.chronology(summary, models)
