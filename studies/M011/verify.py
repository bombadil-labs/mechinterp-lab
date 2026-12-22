"""Verify the public M011 bundle without NDIF, tokenizers, or the private cache."""
from __future__ import annotations

from datetime import datetime
import re

import numpy as np
from threadpoolctl import threadpool_limits

from package_results import (
    BASE, COST, DEADLINE_OR_EXIT, ERROR_KINDS, GENERIC_ERROR, GROUND, HERE, MODELS, OPTIONS, OUT,
    PINNED, PRIVATE_TEXT, ROOT, THINK, expected_keys, model_file, options, read, replay,
    retryable, scan, sha,
)


def digest(value):
    assert re.fullmatch(r"[a-f0-9]{64}", value), value


def utc(value):
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z", value), value
    datetime.fromisoformat(value)
    return value


def error_kind(value):
    assert value in {*ERROR_KINDS.values(), GENERIC_ERROR} or re.fullmatch(DEADLINE_OR_EXIT, value), value


def check_manifest(index, tasks):
    assert index["schema_version"] == tasks["schema_version"] == 1
    assert index["study_id"] == tasks["study_id"] == "M011"
    assert index["base_commit"] == tasks["base_commit"] == BASE
    assert index["battery_sha256"] == tasks["battery_sha256"] == scan.BATTERY_SHA256 == sha(scan.BATTERY)
    assert index["options"] == OPTIONS and index["candidate_order"] == [" Yes", " No"]
    assert {key: index[key] for key in COST} == COST
    assert tasks["constraints"] == dict(no_chat_workers=True, no_model_downloads=True,
                                        max_concurrent_ndif_clients=1, max_seconds_per_attempt=1500,
                                        max_model_retries=1, max_colab_cu=0, ndif_usd=0,
                                        no_claim_changes=False, no_outreach=True)
    assert (tasks["status"], tasks["verdict"]) == ("completed", "verified")
    assert set(index["pinned_files"]) == set(PINNED)
    for path, expected in index["pinned_files"].items():
        assert sha(ROOT / path) == expected, path
    assert [t["id"] for t in tasks["tasks"]] == ["M011-T1", "M011-T2", "M011-T3"]
    assert [t["status"] for t in tasks["tasks"]] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks["tasks"]] == [[], ["M011-T1"], ["M011-T2"]]
    summary = (OUT / "scale_summary.json").relative_to(ROOT).as_posix()
    public_models = {(OUT / model_file(repo)).relative_to(ROOT).as_posix() for repo in MODELS}
    study_files = {f"studies/M011/{name}" for name in (
        "README.md", "report.md", "tables.py", "package_results.py", "verify.py", "test_audit.py",
    )}
    for i, task in enumerate(tasks["tasks"]):
        assert task["independent_review"] == dict(
            required=True, author_family="codex", reviewer_family="claude", verdict="verified",
            reviewed_commit="798be14b82fb7415eb2c64b66770c03acd0d9f61",
        )
        pin = task["evidence_pin"]
        assert pin["base_commit"] == BASE
        required = {summary, *public_models, *(PINNED if i == 0 else study_files)}
        assert set(pin["artifacts"]) == set(pin["sha256"]) == required
        for path, expected in pin["sha256"].items():
            assert sha(ROOT / path) == expected, path


def check_dry_runs(index, battery):
    digest(index["dry_run_log_sha256"])
    assert [entry["preset"] for entry in index["dry_runs"]] == [GROUND, THINK]
    for entry in index["dry_runs"]:
        preset = entry["preset"]
        keys = expected_keys(battery, preset)
        passes = {}
        for name, size in scan._batch_sizes(options(preset)).items():
            n = len(keys[scan.SEALED if name == scan.CONCLUSION else name])
            passes[name] = dict(texts=n, batch_size=size, batches=(n + size - 1) // size)
            if name == scan.SEALED:
                passes[name].update(enable_thinking=True, do_sample=False, max_new_tokens=1024,
                                    singleton_diagnostic_items=4)
        assert entry == dict(preset=preset, skip_cold=True, battery_sha256=scan.BATTERY_SHA256,
                             models={model: {"passes": passes} for model in scan.PRESETS[preset]})


def check_chronology(index, models):
    runs = index["invocations"]
    ids = [run["id"] for run in runs]
    assert ids == sorted(set(ids))
    cut = next(i for i, run in enumerate(runs) if run["preset"] == THINK)
    assert 1 <= cut <= 2 and 1 <= len(runs) - cut <= 2
    assert [r["preset"] for r in runs] == [GROUND] * cut + [THINK] * (len(runs) - cut)
    previous = None
    for run in runs:
        started, ended = utc(run["started_utc"]), utc(run["ended_utc"])
        assert started < ended and (previous is None or previous <= started)
        previous = ended
        for field in ("raw_summary_sha256", "log_sha256"):
            digest(run[field])
        roster = [repo for repo in MODELS if run["id"] in models[repo]["attempts"]]
        assert roster == run["model_ids"]
        attempts = [models[repo]["attempts"][run["id"]] for repo in roster]
        recorded = [utc(attempt["recorded_utc"]) for attempt in attempts]
        assert recorded == sorted(recorded) and all(started <= stamp <= ended for stamp in recorded)
        failed = any(a["status"] in {"failed", "timeout", "partial"}
                     for a in attempts)
        assert run["exit_status"] == int(failed)
    for preset, group in ((GROUND, runs[:cut]), (THINK, runs[cut:])):
        first = group[0]
        assert first["model_ids"] == scan.PRESETS[preset]
        eligible = [repo for repo in first["model_ids"] if retryable(models[repo]["attempts"][first["id"]])]
        assert len(group) == (2 if eligible else 1)
        if eligible:
            retry = group[1]
            assert retry["model_ids"] == eligible
            for repo in eligible:
                before, after = (models[repo]["attempts"][run["id"]] for run in group)
                for name, item in after["passes"].items():
                    if name not in before["passes"]:
                        continue
                    prior = before["passes"][name]
                    if item["fingerprint"] == prior["fingerprint"]:
                        reused = len(prior["shards"])
                        assert item["shards"][:reused] == prior["shards"]
                        if name in after["completed_passes"]:
                            assert after["reused_batches"][name] == reused
                    else:
                        assert not prior["shards"], (repo, name, "retry did not reuse validated prefix")
    assert all(set(m["attempts"]) <= set(ids) for m in models.values())


def generated_record(row, stop_ids=()):
    assert not PRIVATE_TEXT.search(row["cot_text"])
    fields = scan.metrics.parse_generation(row["cot_text"])
    assert fields == {key: row[key] for key in fields}
    ids = row["gen_token_ids"]
    assert all(type(token) is int and token >= 0 and token not in stop_ids for token in ids)
    assert row["n_tokens"] == len(ids)
    assert len(ids) <= row["raw_len"] <= OPTIONS["think_max_new_tokens"]
    assert type(row["hit_eos"]) is bool and type(row["truncated"]) is bool
    assert row["truncated"] == (row["raw_len"] == OPTIONS["think_max_new_tokens"] and not row["hit_eos"])


def check_generation(item, stop_ids=()):
    rows = item["records"]
    assert [row["key"] for row in rows] == item["keys"]
    for row in rows:
        generated_record(row, stop_ids)
    checks = item["singleton"]
    assert len(checks) == 4 and len({row["index"] for row in checks}) == 4
    for row in checks:
        assert 0 <= row["index"] < 8 and rows[row["index"]]["key"] == row["key"]
        if "error" in row:
            error_kind(row["error"])
            assert set(row) == {"index", "key", "error"}
        else:
            single = row["singleton"]
            assert set(single) == {"text", "gen_token_ids"} and not PRIVATE_TEXT.search(single["text"])
            assert len(single["gen_token_ids"]) <= OPTIONS["think_max_new_tokens"]
            assert all(type(token) is int and token >= 0 and token not in stop_ids
                       for token in single["gen_token_ids"])
    assert scan._summarize_generation_diagnostic(checks, rows) == item["equivalence"]


def check_attempt(repo, run, attempt, battery):
    preset = run["preset"]
    sources = scan._pass_names(options(preset))
    sizes = scan._batch_sizes(options(preset))
    keys = expected_keys(battery, preset)
    if preset == THINK:
        keys[scan.CONCLUSION] = keys[scan.SEALED]
    assert attempt["status"] in {"complete", "partial", "timeout", "failed", "skipped"}
    assert attempt["jobs"] is None or type(attempt["jobs"]) is int and attempt["jobs"] >= 0
    digest(attempt["raw_report_sha256"])
    assert set(attempt["passes"]) <= set(sources)
    assert all(name in {*sources, "model", "m010_scaffold_reference"} for name in attempt["errors"])
    for error in attempt["errors"].values():
        error_kind(error)
    assert attempt["blocked_passes"] in ({}, {scan.CONCLUSION: scan.SEALED})
    completed = attempt["completed_passes"]
    assert completed == [name for name in sources if name in completed]
    if attempt["status"] == "skipped":
        assert attempt["deployment_level"] in {"COLD", "UNKNOWN", "OTHER"}
        assert attempt["jobs"] == 0 and not completed and not attempt["passes"]
    if attempt["status"] == "complete":
        assert list(sources) == completed and not attempt["errors"] and not attempt["blocked_passes"]
    if "checkpoint_id" in attempt:
        for field in ("checkpoint_id", "chat_template_sha256", "checkpoint_manifest_sha256"):
            digest(attempt[field])
        assert re.fullmatch(r"[a-f0-9]{40}", attempt["hf_revision"])
        assert attempt["batch_sizes"] == sizes
        assert type(attempt["pad_token_id"]) is int and attempt["pad_token_id"] >= 0
        if preset == THINK:
            gen = attempt["generation_options"]
            assert gen["do_sample"] is False and gen["think_max_new_tokens"] == OPTIONS["think_max_new_tokens"]
            assert attempt["parser_revision"] == scan.PARSER_REVISION
            assert gen["eos_token_ids"] and all(type(t) is int and t >= 0 for t in gen["eos_token_ids"])
        assert set(attempt["candidates"]) == set(sources)
        assert all(len(set(tokens)) == len(tokens) == 2 and all(type(t) is int and t >= 0 for t in tokens)
                   for tokens in attempt["candidates"].values())
    else:
        assert not attempt["passes"] and not completed
    for name, item in attempt["passes"].items():
        digest(item["fingerprint"])
        size = sizes[name]
        expected_batches = (len(keys[name]) + size - 1) // size
        n = len(item["shards"])
        assert 0 <= n <= item["expected_batches"] == expected_batches
        assert item["keys"] == keys[name][:n * size]
        if name in completed:
            assert n == expected_batches
            assert 0 <= attempt["reused_batches"][name] <= n
        ext = "json" if name == scan.SEALED else "npz"
        for i, row in enumerate(item["shards"]):
            assert row["file"] == f"{i * size:05d}.{ext}"
            digest(row["sha256"])
            assert utc(row["written_utc"]) <= attempt["recorded_utc"]
        if name == scan.CONCLUSION:
            digest(item["tokenized_inputs_sha256"])
        if not n:
            assert "equivalence" not in item and "candidate_inputs" not in item and "records" not in item
        elif name == scan.SEALED:
            check_generation(item, {attempt["pad_token_id"], *attempt["generation_options"]["eos_token_ids"]})
        else:
            checks = item["equivalence"]
            assert len(checks) == 1 and scan.m010._passes_gate("questions", checks[0])
            assert 0 <= checks[0]["shortest_item_idx"] < size
            raw = item["candidate_inputs"]
            assert set(raw) == {"logits", "log_z"}
            for field, shape in (("logits", (len(item["keys"]), 2)), ("log_z", (len(item["keys"]),))):
                values = np.asarray(raw[field], float)
                assert values.shape == shape and np.isfinite(values).all()
    if scan.CONCLUSION in attempt["passes"]:
        assert len(attempt["passes"][scan.SEALED]["keys"]) == len(keys[scan.SEALED])
    assert set(completed) <= set(attempt["passes"])
    assert attempt["metrics"] == replay(repo, attempt, battery)


def verify():
    from tables import render
    battery, _ = scan.load_battery(scan.BATTERY)
    index = read(OUT / "scale_summary.json")
    tasks = read(HERE / "tasks.json")
    check_manifest(index, tasks)
    check_dry_runs(index, battery)
    assert list(index["models"]) == MODELS
    assert {p.name for p in OUT.iterdir()} == {"scale_summary.json", *(model_file(repo) for repo in MODELS)}
    models = {}
    for repo, pin in index["models"].items():
        assert pin["file"] == model_file(repo) and pin["sha256"] == sha(OUT / pin["file"])
        model = models[repo] = read(OUT / pin["file"])
        assert model["model_id"] == repo and model["battery_sha256"] == scan.BATTERY_SHA256
    check_chronology(index, models)
    attempts = 0
    with threadpool_limits(limits=1):
        for run in index["invocations"]:
            for repo in run["model_ids"]:
                check_attempt(repo, run, models[repo]["attempts"][run["id"]], battery)
                attempts += 1
    report = HERE / "report.md"
    original = report.read_bytes()
    expected = render(index, models, original.decode("utf-8")).encode("utf-8")
    assert expected == original, "Report blocks differ from offline regeneration"
    print(f"M011 verified: {len(MODELS)} model bundles, {len(index['invocations'])} serial invocations, "
          f"{attempts} model attempts, {len(PINNED)} frozen artifact pins, 3 byte-identical report blocks")


if __name__ == "__main__":
    verify()
