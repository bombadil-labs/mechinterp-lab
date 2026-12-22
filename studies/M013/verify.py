"""Verify the public M013 provenance, scalar replays and generated report."""
from __future__ import annotations

from datetime import datetime
import hashlib
import re

import numpy as np

import package_results as pack
import probe_replay as probes
import tables

DIGEST = re.compile(r"[a-f0-9]{64}")
UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z")


def digest(value):
    assert DIGEST.fullmatch(value), "invalid SHA-256"
    return value


def timestamp(value):
    assert UTC.fullmatch(value), value
    datetime.fromisoformat(value)
    return value


def verify_manifest(index, artifact):
    manifest = pack.read(pack.HERE / "tasks.json")
    assert manifest["study_id"] == "M013"
    assert manifest["status"] == "completed" and manifest["verdict"] == "verified"
    assert manifest["base_commit"] == pack.BASE
    assert manifest["battery_sha256"] == pack.scan.BATTERY_SHA256
    options = manifest["constraints"]
    assert options["max_concurrent_ndif_clients"] == 1 and options["max_model_retries"] == 1
    assert options["max_seconds_per_attempt"] == 1500
    assert options["max_colab_cu"] == options["ndif_usd"] == 0
    assert all(options[k] is True for k in ("no_chat_workers", "no_model_downloads", "no_claim_changes", "no_outreach"))
    study = [f"studies/M013/{f}" for f in pack.STUDY_ARTIFACTS]
    public = artifact.relative_to(pack.ROOT).as_posix()
    tasks = manifest["tasks"]
    assert [t["id"] for t in tasks] == ["M013-T1", "M013-T2", "M013-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks] == [[], ["M013-T1"], ["M013-T2"]]
    review_rounds = manifest["review_rounds"]
    assert [r["reviewed_commit"] for r in review_rounds] == [
        "cc5e7d148dd5df28ccb93ee8508f4f4ca78cf01a",
        "bac002684064917bf8d28881bb070afeebb1471b",
        "05a8ac992b6da1101b8b7e28ef4d5ed8e0642dd3",
    ]
    expected_verdicts = ["revise", "revise", "verified"]
    for number, (reviewed, verdict) in enumerate(zip(review_rounds, expected_verdicts, strict=True), start=1):
        assert (reviewed["round"], reviewed["task_id"], reviewed["verdict"]) == (number, "M013-T3", verdict)
        assert (reviewed["reviewer_family"], reviewed["reviewer_model"]) == ("claude", "Opus 5.6")
    for i, task in enumerate(tasks):
        review = task["independent_review"]
        assert review == dict(required=True, author_family="codex", reviewer_family="claude",
                              reviewer_model="Opus 5.6",
                              reviewed_commit="05a8ac992b6da1101b8b7e28ef4d5ed8e0642dd3",
                              verdict="verified")
        pin = task["evidence_pin"]
        assert pin["base_commit"] == pack.BASE
        expected = [*index["sha256"], public] if i == 0 else [public, *study]
        assert set(pin["artifacts"]) == pin["sha256"].keys() == set(expected)
        for file, sha in pin["sha256"].items():
            assert pack.sha(pack.ROOT / file) == digest(sha), file


def verify_invocations(index, models):
    runs = index["invocations"]
    assert [r["round"] for r in runs] in ([1], [1, 2])
    assert runs[0]["roster"] == pack.MODELS
    eligible = [m["model_id"] for m in models if pack.retryable(m["attempts"][0])]
    assert len(runs) == (2 if eligible else 1)
    if len(runs) == 2:
        assert runs[1]["roster"] == eligible
        assert runs[0]["finished_at"] <= runs[1]["started_at"]
    for r in runs:
        digest(r["scanner_summary_sha256"])
        digest(r["scanner_log_sha256"])
        rows = [a for m in models for a in m["attempts"] if a["round"] == r["round"]]
        assert [row["model_id"] for row in rows] == r["roster"]
        times = [timestamp(row["finished_at"]) for row in rows]
        assert times == sorted(set(times))
        assert timestamp(r["started_at"]) < min(times) <= max(times) <= timestamp(r["finished_at"])
        assert r["scanner_exit_code"] == int(any(a["status"] not in {"complete", "skipped"} for a in rows))


def verify_attempt(attempt, model, run, battery, previous=None):
    scan = pack.scan
    source_plans = scan.prompt_plans(battery)
    assert attempt["model_id"] == model and attempt["status"] in pack.STATUS
    assert attempt["round"] == run["round"]
    digest(attempt["scanner_report_sha256"])
    errors = attempt["errors"]
    assert errors.keys() <= {"error", "analysis_error", *scan.PASSES}
    allowed = {label for _, label in pack.ERROR_RULES} | {pack.GENERIC_ERROR}
    assert all(error in allowed or pack.ERROR_LITERAL.fullmatch(error) for error in errors.values())
    jobs = attempt["jobs_submitted_at_last_snapshot"]
    assert jobs is None or type(jobs) is int and jobs >= 0
    if attempt["status"] == "skipped":
        assert attempt["ndif_deployment_level"] not in {"HOT", "WARM"}
        assert "checkpoint_id" not in attempt and jobs is None
    if "checkpoint_id" in attempt:
        ident = attempt["identity"]
        assert scan._hash(ident) == digest(attempt["checkpoint_id"])
        digest(attempt["identity_sha256"])
        assert ident["model_id"] == model and ident["battery_sha256"] == scan.BATTERY_SHA256
        assert re.fullmatch(r"[a-f0-9]{40}", ident["hf_revision"]), "missing exact HF revision"
        assert ident["cache_revision"] == scan.CACHE_REVISION
        assert ident["layers"] == scan.depth_grid_9(ident["layers"][-1])
        assert type(ident["width"]) is int and ident["width"] > 0
    else:
        assert not attempt["passes"] and attempt["status"] in {"skipped", "failed", "timeout"}
    complete = set()
    assert attempt["passes"].keys() <= set(scan.PASSES)
    for source, p in attempt["passes"].items():
        assert p["scanner_status"] in {"running", "complete", "missing", "failed", "unreported"}
        if p["scanner_status"] == "failed":
            assert source in errors
        if "fingerprint" not in p:
            assert p["scanner_status"] in {"running", "failed", "missing"} and not p["shards"]
            continue
        digest(p["fingerprint"])
        digest(p["manifest_sha256"])
        batch_size = pack.size(source)
        keys = [v["key"] for v in source_plans[source]]
        assert p["batch_size"] == batch_size
        assert p["expected_batches"] == len(range(0, len(keys), batch_size))
        n = len(p["shards"])
        assert n <= p["expected_batches"]
        assert p["keys"] == keys[:n * batch_size]
        expected_candidates = {
            scan.BEHAVIOR: scan.ANSWERS,
            scan.STORY: tuple(" " + w for w in scan.metrics.act_words(battery)),
            scan.ANCHORS: (),
        }[source]
        assert tuple(word for word, _ in p["candidates"]) == expected_candidates
        ids = [token for _, token in p["candidates"]]
        assert len(set(ids)) == len(ids) and all(type(token) is int and token >= 0 for token in ids)
        token_pin = battery["design"]["act_vocab_token_ids"].get(model)
        if source == scan.STORY and token_pin:
            assert {word.strip(): token for word, token in p["candidates"]} == token_pin["ids"]
        reused = 0
        old = previous["passes"].get(source, {}) if previous else {}
        previous_write = ""
        for i, shard in enumerate(p["shards"]):
            assert shard["file"] == f"{i * batch_size:05d}.npz"
            digest(shard["sha256"])
            digest(shard["input_sha256"])
            written = timestamp(shard["written_utc"])
            assert previous_write <= written
            previous_write = written
            if written < run["started_at"]:
                assert old.get("fingerprint") == p["fingerprint"]
                probes.same(shard, old["shards"][i], f"reused {source}/{i}")
                reused += 1
            assert written <= attempt["finished_at"]
        assert p["preexisting_shards"] == reused
        if n:
            assert scan._passes_gate(scan.SHARD_KIND[source], p["equivalence"])
            assert p["equivalence"].keys() <= pack.CHECK_KEYS
            assert all(type(v) in (int, float, bool) and np.isfinite(v) for v in p["equivalence"].values())
            assert 0 <= p["equivalence"]["shortest_item_idx"] < batch_size
        else:
            assert "equivalence" not in p
        if "failed_equivalence" in p:
            assert n == 0 and errors[source] == "batch equivalence failed"
            assert not scan._passes_gate(scan.SHARD_KIND[source], p["failed_equivalence"])
        if n == p["expected_batches"]:
            complete.add(source)
        if p["scanner_status"] == "complete":
            assert source in complete
            assert p["scanner_reused_batches"] == reused
        else:
            assert p["scanner_reused_batches"] is None
        if source != scan.ANCHORS and n:
            inputs = p["logit_inputs"]
            assert inputs.keys() == {"logits", "log_z"}
            z = probes.finite(inputs["log_z"], (len(p["keys"]),))
            scores = probes.finite(inputs["logits"], (len(z), len(ids)))
            assert np.all(scores <= z[:, None] + 1e-5)
            assert np.all(np.exp(scores - z[:, None]).sum(1) <= 1.00001)
    if attempt["status"] == "complete":
        assert complete == set(scan.PASSES) and not errors
    for source, field in ((scan.BEHAVIOR, "behavioral"), (scan.STORY, "act_vocabulary")):
        assert (source in complete) == (field in attempt)
        if field in attempt:
            probes.same(attempt[field], pack.replay_logits(source, attempt["passes"][source]["logit_inputs"], battery),
                        field)
    assert (scan.STORY in complete) == ("representations" in attempt) == ("representation_inputs" in attempt)
    if "representations" in attempt:
        assert attempt["direction_hash_origin"] in {"scanner", "offline_replay"}
        probes.verify_probes(attempt["representations"], attempt["representation_inputs"], battery,
                             attempt["identity"]["layers"], pack.OPTIONS["seed"], scan.ANCHORS in complete)


def verify():
    battery, sha = pack.scan.load_battery()
    index, models = tables.load()
    assert index["study_id"] == "M013" and index["base_commit"] == pack.BASE
    assert index["battery_sha256"] == sha == pack.scan.BATTERY_SHA256
    probes.same(index["options"], pack.OPTIONS)
    probes.same(index["cost"], pack.COST)
    probes.same(index["exploratory_controls"], pack.EXPLORATORY_CONTROLS)
    dry_run = index["dry_run"]
    assert timestamp(dry_run["finished_at"]) <= timestamp(index["preregistration_recorded_at"])
    assert index["preregistration_recorded_at"] < timestamp(index["invocations"][0]["started_at"])
    digest(dry_run["log_sha256"])
    assert dry_run["battery_sha256"] == sha and dry_run["models"] == pack.MODELS
    planned = {}
    for name, rows in pack.scan.prompt_plans(battery).items():
        planned[name] = dict(prompts=len(rows), batches=len(range(0, len(rows), pack.size(name))),
                             equivalence_singletons=1)
    probes.same(dry_run["passes"], planned)
    assert dry_run["batches_per_model"] == sum(p["batches"] for p in planned.values())
    assert set(index["sha256"]) == set(pack.PINNED)
    for source, pin in index["sha256"].items():
        assert pack.sha(pack.ROOT / source) == digest(pin), source
    readme = (pack.HERE / "README.md").read_text()
    assert hashlib.sha256(tables.block(readme, "preregistration").encode()).hexdigest() == digest(
        index["preregistration_sha256"])
    verify_manifest(index, pack.OUT / "scale_summary.json")
    checks = ["frozen battery, engine, costs, preregistration and task pins"]
    verify_invocations(index, models)
    checks.append("serial invocation chronology and retry eligibility")
    assert [m["model_id"] for m in models] == pack.MODELS
    expected = {"scale_summary.json"}
    for pin, model in zip(index["models"], models, strict=True):
        repo = model["model_id"]
        filename = f"{pack.slug(repo)}.json"
        expected.add(filename)
        assert pin["model_id"] == repo and pin["filename"] == filename
        assert pack.sha(pack.OUT / filename) == digest(pin["sha256"])
        assert model["battery_sha256"] == sha
        attempts = model["attempts"]
        assert [a["round"] for a in attempts] in ([1], [1, 2])
        probes.same(pin["statuses"], [a["status"] for a in attempts])
        checks.append(f"{repo}: file digest and attempt ledger")
        for i, a in enumerate(attempts):
            verify_attempt(a, repo, index["invocations"][i], battery, attempts[0] if i else None)
            checks.append(f"{repo}: Round {i+1} shard and equivalence audit")
            for field in ("behavioral", "act_vocabulary", "representations"):
                if field in a:
                    checks.append(f"{repo}: Round {i+1} {field} replay")
    assert {p.name for p in pack.OUT.iterdir()} == expected
    report = (pack.HERE / "report.md").read_text()
    for label, content in tables.sections(index, models, battery).items():
        assert tables.block(report, label) == content + "\n", label
        checks.append(f"report {label} bytes")
    assert tables.block(readme, "findings") == tables.block(report, "findings")
    checks.append("README findings bytes")
    return checks


if __name__ == "__main__":
    checks = verify()
    for name in checks:
        print(f"PASS {name}")
    print(f"{len(checks)}/{len(checks)} M013 audit checks passed")
