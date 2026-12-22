"""Verify the M010 public bundle offline from candidate logits and scalar projections."""
from __future__ import annotations

from datetime import datetime
from math import isfinite
import re

import numpy as np
from threadpoolctl import threadpool_limits

from package_results import (BASE, MODELS, OPTIONS, OUT, PINNED, PRIVATE_PATH, ROOT, SEED,
                             STATUS, ARGS, generation_summary, metrics, plan_counts, read, retryable, scan, sha, slug)
from probe_replay import direction_digests, finite_array, same, verify_probes

HERE = ROOT / "studies/M010"
BATTERY, BATTERY_SHA = scan.load_battery(scan.BATTERY)
EXPECTED = plan_counts(BATTERY)
ROW_KEYS = {arm: [key for source, key, _, _ in scan.prompts(BATTERY) if source == arm]
            for arm in (*scan.BEHAVIOR, scan.OPEN, scan.ANCHORS)}


def digest(value):
    assert re.fullmatch(r"[0-9a-f]{64}", value), value


def utc(timestamp):
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z", timestamp), timestamp
    datetime.fromisoformat(timestamp)
    return timestamp


def manifest(summary, tasks):
    assert summary["study_id"] == tasks["study_id"] == "M010"
    assert summary["base_commit"] == tasks["base_commit"] == BASE
    assert summary["battery_sha256"] == tasks["battery_sha256"] == BATTERY_SHA == (
        "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef")
    assert set(summary["pinned_files"]) == set(PINNED)
    for path, checksum in summary["pinned_files"].items():
        assert sha(ROOT / path) == checksum, path
    assert tasks["status"] == "in_review" and tasks["verdict"] == "pending"
    assert summary["options"] == OPTIONS
    assert summary["max_concurrent_ndif_clients"] == tasks["constraints"]["max_concurrent_ndif_clients"] == 1
    assert all(summary[k] == 0 for k in ("colab_cu", "ndif_usd", "local_weight_downloads", "outreach"))
    assert [t["id"] for t in tasks["tasks"]] == ["M010-T1", "M010-T2", "M010-T3"]
    t1, t2, t3 = tasks["tasks"]
    assert t1["status"] == t2["status"] == "completed" and t3["status"] == "pending"
    assert t3["independent_review"]["reviewer_family"] == "claude"
    assert t3["independent_review"]["author_family"] == "codex"
    assert all(task["independent_review"]["verdict"] == "pending" for task in tasks["tasks"])
    for task in tasks["tasks"]:
        pin = task["evidence_pin"]
        assert pin["base_commit"] == BASE
        assert (OUT / "scale_summary.json").relative_to(ROOT).as_posix() in pin["sha256"]
        for path, checksum in pin["sha256"].items():
            assert path in pin["artifacts"] and sha(ROOT / path) == checksum, path


def chronology(summary, models):
    runs = summary["invocations"]
    assert list(runs) in (["first"], ["first", "retry"])
    assert runs["first"]["model_ids"] == MODELS
    assert utc(runs["first"]["started_utc"]) < utc(runs["first"]["ended_utc"])
    if "rejected_launch" in summary:
        rejected = summary["rejected_launch"]
        assert utc(rejected["started_utc"]) < utc(rejected["ended_utc"]) <= runs["first"]["started_utc"]
        assert rejected["reason"] == "NDIF authentication rejected" and rejected["exit_status"] == 143
        assert rejected["validated_batches"] == rejected["completed_remote_jobs"] == 0
        digest(rejected["log_sha256"])
    retried = [m["model_id"] for m in models if retryable(m["attempts"]["first"])]
    if retried:
        assert runs["retry"]["model_ids"] == retried
        assert runs["first"]["ended_utc"] <= utc(runs["retry"]["started_utc"]) < utc(runs["retry"]["ended_utc"])
    else:
        assert "retry" not in runs
    for label, run in runs.items():
        assert run["model_ids"] == [m["model_id"] for m in models if label in m["attempts"]]
        for field in ("raw_summary_sha256", "log_sha256"):
            digest(run[field])
        assert run["exit_status"] in (0, 1)
        outcomes = [m["attempts"][label] for m in models if label in m["attempts"]]
        timestamps = [utc(a["recorded_utc"]) for a in outcomes]
        assert timestamps == sorted(timestamps)
        assert all(run["started_utc"] <= timestamp <= run["ended_utc"] for timestamp in timestamps)
        failed = any(a["status"] in {"failed", "timeout"} or (a["status"] == "partial" and "error" in a)
                     for a in outcomes)
        assert run["exit_status"] == int(failed)


def check_equivalence(source, check, *, passing):
    kind = {scan.OPEN: "stories", scan.ANCHORS: "anchors"}.get(source, "questions")
    assert check["checked"] is True
    assert 0 <= check["shortest_item_idx"] < scan._batch_sizes(ARGS)[source]
    for field in ("min_cos", "max_abs_logprob_diff", "max_abs_log_odds_diff"):
        if field in check:
            assert isfinite(check[field])
    if kind != "questions":
        assert -1 - 1e-12 <= check["min_cos"] <= 1 + 1e-12
    assert scan._passes_gate(kind, check) is passing


def complete(attempt, name):
    item = attempt["passes"].get(name)
    return bool(item and item["validated_batches"] == item["expected_batches"])


def gen_check(check, source):
    assert 0 <= check["shortest_item_idx"] < scan._batch_sizes(ARGS)[source]
    for field in ("exact_text_match", "parsed_match"):
        assert check[field] is None or type(check[field]) is bool
    diff = check["conclusion_log_odds_diff"]
    if diff is None:
        assert "error" in check
    else:
        assert isfinite(diff) and diff >= 0


def verify_attempt(model, attempt):
    state = attempt["status"]
    assert state in STATUS
    assert attempt["retry_eligible"] is retryable(attempt)
    digest(attempt["raw_sha256"])
    expected = EXPECTED[model]
    assert attempt["expected_passes"] == expected
    assert set(attempt["passes"]) <= expected.keys()
    sources = scan._sources(model, ARGS)
    assert set(attempt["pass_errors"]) <= {*sources, "representation_analysis"}
    assert set(attempt["missing_passes"]) <= set(sources)
    observed = attempt.get("completed_passes", [])
    assert observed == [source for source in sources if source in observed]
    assert all(complete(attempt, name) for name in observed)
    assert all(complete(attempt, name + "_logits") for name in observed if name in scan.COT_ARMS)
    if state == "complete":
        assert tuple(observed) == sources
    if state == "skipped":
        assert attempt["ndif_deployment_level"] not in ("HOT", "WARM")
        assert not observed
    meta = attempt["metadata"]
    if meta:
        assert meta["model_id"] == model and meta["battery_sha256"] == BATTERY_SHA
        digest(meta["checkpoint_id"])
        assert re.fullmatch(r"[a-f0-9]{40}", meta["hf_revision"])
        assert meta["batch_sizes"] == scan._batch_sizes(ARGS)
        assert meta["caps"] == {scan.COT: 160, scan.NATIVE: 768}
        assert meta["cache_revision"] == scan.CACHE_REVISION and meta["prompt_revision"] == scan.PROMPT_REVISION
        assert meta["conclusion_revision"] == scan.CONCLUSION_REVISION
        assert meta["session_metadata"]["versions"]["nnsight"].removeprefix("v") == "0.8.4"
        assert meta["session_metadata"]["versions"]["python"].startswith("3.12.")
        assert meta["session_metadata"]["padding_side"] == "left"
        assert meta["depth_grid"] == scan.depth_grid_9(meta["depth_grid"][-1])
        assert meta["width"] > 0
        answers = [meta["token_coverage"]["answers"][k][0] for k in ("Yes", "No")]
        assert all(meta["candidates"][k] == answers for k in scan.BEHAVIOR)
        assert len(set(answers)) == 2
        assert meta["candidates"][scan.OPEN] == meta["token_coverage"]["act_token_ids"]
        assert meta["candidates"][scan.ANCHORS] == []
    for name, shard in attempt["passes"].items():
        digest(shard["fingerprint"])
        n = shard["validated_batches"]
        assert 0 <= n <= shard["expected_batches"] == expected[name]
        assert list(shard["shard_sha256"]) == [
            f"{i * scan._batch_sizes(ARGS)[name]:05d}" + (".json" if name in scan.COT_ARMS else ".npz")
            for i in range(n)]
        for value in shard["shard_sha256"].values():
            digest(value)
        if n:
            if name in scan.COT_ARMS:
                gen_check(shard["equivalence"], name)
            else:
                assert len(shard["equivalence"]) == 1
                check_equivalence(name, shard["equivalence"][0], passing=True)
        else:
            assert "equivalence" not in shard
    for name, check in attempt["failed_equivalence"].items():
        assert name in expected and attempt["passes"][name]["validated_batches"] == 0
        check_equivalence(name, check, passing=False)
    for name, reused in attempt.get("reused_batches", {}).items():
        assert type(reused) is int and complete(attempt, name)
        assert 0 <= reused <= attempt["passes"][name]["validated_batches"]
    verify_behavior(attempt)
    source = attempt["scanner_direction_sha256"]
    if source:
        assert set(source) == direction_digests(attempt["probes"]).keys()
    for checksum in source.values():
        digest(checksum)
    assert set(attempt["matched_scanner_sections"]) <= {
        "behavioral", "behavioral_comparisons", "act_vocabulary", "probes"}
    partial = {name for name, record in attempt["passes"].items()
               if 0 < record["validated_batches"] < record["expected_batches"]
               and name not in (*scan.COT_ARMS, scan.ANCHORS)}
    assert set(attempt["partial_candidate_inputs"]) == partial
    for name in partial:
        count = attempt["passes"][name]["validated_batches"] * scan._batch_sizes(ARGS)[name]
        candidates = len(meta["candidates"][name.removesuffix("_logits")])
        evidence = attempt["partial_candidate_inputs"][name]
        finite_array(evidence["logits"], (count, candidates))
        finite_array(evidence["log_z"], (count,))

    if complete(attempt, scan.OPEN):
        x = attempt["act_inputs"]
        logits = finite_array(x["logits"], (len(ROW_KEYS[scan.OPEN]), len(meta["candidates"][scan.OPEN])))
        log_z = finite_array(x["log_z"], (len(logits),))
        assert (np.exp(logits - log_z[:, None]).sum(1) <= 1 + 1e-4).all()
        probs = scan._act_logprobs(dict(logits=logits, log_z=log_z), meta["token_coverage"])
        same(attempt["act_vocabulary"], metrics.score_act_vocabulary(probs, BATTERY, SEED))
        verify_probes(attempt["probes"], attempt["probe_inputs"], BATTERY, meta, SEED, same,
                      complete(attempt, scan.ANCHORS))
    else:
        assert set(attempt).isdisjoint({"act_inputs", "act_vocabulary", "probes", "probe_inputs"})


def verify_behavior(attempt):
    generations = attempt["generation"]
    assert set(generations) == {name for name in scan.COT_ARMS
                               if attempt["passes"].get(name, {}).get("validated_batches")}
    for arm, records in generations.items():
        n = min(len(ROW_KEYS[arm]), attempt["passes"][arm]["validated_batches"] * OPTIONS["gen_batch_size"])
        assert [r["key"] for r in records] == ROW_KEYS[arm][:n]
        for row in records:
            assert not PRIVATE_PATH.search(row["cot_text"])
            fields = scan.parse_generation(row["cot_text"], native=arm == scan.NATIVE)
            same({field: row[field] for field in fields}, fields)
            assert 0 <= row["n_tokens"] <= row["raw_len"]
            if row.get("redacted"):
                assert row["gen_token_ids"] is row["conclusion_ids"] is None
                assert "[redacted path]" in row["cot_text"]
            else:
                assert row["n_tokens"] == len(row["gen_token_ids"])
                assert row["conclusion_ids"]
                assert all(type(i) is int and i >= 0 for i in [*row["gen_token_ids"], *row["conclusion_ids"]])
            assert row["truncated"] == (row["raw_len"] >= attempt["metadata"]["caps"][arm] and not row["hit_eos"])
    available = {arm for arm in scan.BEHAVIOR
                 if complete(attempt, arm + "_logits" if arm in scan.COT_ARMS else arm)}
    assert set(attempt["behavioral_inputs"]) == set(attempt["behavioral"]) == available
    margins = {}
    for arm in scan.BEHAVIOR:
        if arm not in available:
            continue
        inputs = attempt["behavioral_inputs"][arm]
        logits = finite_array(inputs["logits"], (len(ROW_KEYS[arm]), 2))
        log_z = finite_array(inputs["log_z"], (len(logits),))
        assert (np.exp(logits - log_z[:, None]).sum(1) <= 1 + 1e-4).all()
        scores = logits.reshape(-1, 4, 2, 2)
        expected = metrics.score_arm_behavior(scores, log_z.reshape(-1, 4, 2), BATTERY,
                                              records=generations.get(arm), seed=SEED)
        same(attempt["behavioral"][arm], expected)
        margins[arm] = scores[..., 0] - scores[..., 1]
    same(attempt["behavioral_comparisons"], metrics.compare_behavioral_arms(margins, BATTERY, SEED))
    summaries = {source: generation_summary(records, BATTERY, attempt["behavioral"].get(source, {}).get("sealed"))
                 for source, records in generations.items()}
    same(attempt["generation_metrics"], summaries)


def verify_model(model, entry):
    repo = entry["model_id"]
    assert model["model_id"] == repo and model["battery_sha256"] == BATTERY_SHA
    assert entry["file"] == slug(repo)
    attempts = model["attempts"]
    assert list(attempts) in (["first"], ["first", "retry"])
    assert entry["statuses"] == {label: a["status"] for label, a in attempts.items()}
    for attempt in attempts.values():
        verify_attempt(repo, attempt)
    if "retry" in attempts:
        first, retry = attempts["first"], attempts["retry"]
        for source in first["passes"].keys() & retry["passes"].keys():
            before, after = first["passes"][source], retry["passes"][source]
            if before["fingerprint"] == after["fingerprint"]:
                assert before["shard_sha256"].items() <= after["shard_sha256"].items()
                recorded = retry.get("reused_batches", {}).get(source)
                assert recorded is None or recorded == before["validated_batches"]


def verify():
    import tables

    summary = read(OUT / "scale_summary.json")
    manifest(summary, read(HERE / "tasks.json"))
    assert [entry["model_id"] for entry in summary["models"]] == MODELS
    assert {p.name for p in OUT.iterdir()} == {"scale_summary.json", *(slug(m) for m in MODELS)}
    models = []
    for entry in summary["models"]:
        path = OUT / entry["file"]
        assert sha(path) == entry["sha256"]
        model = read(path)
        verify_model(model, entry)
        models.append(model)
    chronology(summary, models)
    report = HERE / "report.md"
    assert report.read_bytes() == tables.render(report.read_text(), summary, models).encode("utf-8")
    return len(models), sum(len(m["attempts"]) for m in models), sum(
        len(a["behavioral"]) for m in models for a in m["attempts"].values())


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        models, attempts, arms = verify()
    print(f"M010 audit passed: {models} models, {attempts} model attempts, {arms} behavioral arms, 3 report blocks.")
