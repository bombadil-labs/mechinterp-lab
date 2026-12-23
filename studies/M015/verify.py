"""Verify the public M015 provenance, scalar replays and generated report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

import package_results as pack
import probe_replay as probes
import tables
import posthoc_diagnostics as posthoc

DIGEST = re.compile(r"[a-f0-9]{64}")
UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z")


def digest(value):
    assert DIGEST.fullmatch(value), "invalid SHA-256"
    return value


def timestamp(value):
    assert UTC.fullmatch(value), value
    datetime.fromisoformat(value)
    return value


def verify_attempt(attempt, model, run, battery, previous=None):
    scan = pack.scan
    source_plans = scan.prompt_plans(battery)
    assert attempt["model_id"] == model and attempt["status"] in pack.STATUS
    assert attempt["round"] == run["round"]
    if attempt["status"] == "interrupted":
        assert attempt["scanner_report_sha256"] is None
        if "observed_stopped_at" in run:
            assert attempt["finished_at"] is None
            assert attempt["validated_through"] == run["observed_stopped_at"]
        else:
            assert attempt["finished_at"] == attempt["validated_through"] == run["finished_at"]
    else:
        digest(attempt["scanner_report_sha256"])
        assert attempt["finished_at"] == attempt["validated_through"]
    errors = attempt["errors"]
    assert errors.keys() <= {"error", "analysis_error", *scan.PASSES}
    allowed = {label for _, label in pack.ERROR_RULES} | {pack.GENERIC_ERROR, pack.INTERRUPTED} | pack.EXTRA_ERRORS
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
        assert not attempt["passes"] and attempt["status"] in {"skipped", "failed", "timeout", "interrupted"}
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
        batch_size = pack.size(source, run["options"])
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
            assert written <= attempt["validated_through"]
        if old.get("fingerprint") == p["fingerprint"] and run["id"] != "round2-fallback":
            assert p["shards"][:len(old["shards"])] == old["shards"]
        if previous and run["id"] != "round2-fallback" and old.get("shards"):
            assert old["fingerprint"] == p["fingerprint"]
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
        expected_passes = {scan.BEHAVIOR} if run["options"].get("behavior_only") else set(scan.PASSES)
        assert complete == expected_passes and not errors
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


def verify_manifest(index):
    manifest = pack.read(pack.HERE / "tasks.json")
    assert manifest["study_id"] == "M015" and manifest["verdict"] in {"pending", "verified"}
    assert manifest["base_commit"] == pack.BASE
    assert manifest["battery_sha256"] == pack.scan.BATTERY_SHA256
    options = manifest["constraints"]
    assert options["max_concurrent_ndif_clients"] == options["max_model_retries"] == 1
    assert options["max_seconds_per_attempt"] == pack.OPTIONS["timeout"]
    assert options["max_colab_cu"] == options["ndif_usd"] == 0
    assert all(options[k] is True for k in ("no_chat_workers", "no_model_downloads", "no_claim_changes", "no_outreach"))
    tasks = manifest["tasks"]
    verified = manifest["verdict"] == "verified"
    assert [t["id"] for t in tasks] == ["M015-T1", "M015-T2", "M015-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed" if verified else "pending"]
    assert [t["depends_on"] for t in tasks] == [[], ["M015-T1"], ["M015-T2"]]
    assert len(manifest["review_rounds"]) == (2 if verified else 1)
    r1 = manifest["review_rounds"][0]
    assert (r1["round"], r1["reviewer_family"], r1["reviewer_model"], r1["verdict"]) == (
        1, "claude", "claude-opus-5-6", "revise"
    )
    assert re.fullmatch(r"[a-f0-9]{40}", r1["reviewed_commit"])
    if verified:
        r2 = manifest["review_rounds"][1]
        assert (r2["round"], r2["reviewer_family"], r2["reviewer_model"], r2["verdict"]) == (
            2, "claude", "claude-opus-5-6", "verified"
        )
        assert re.fullmatch(r"[a-f0-9]{40}", r2["reviewed_commit"])
    assert isinstance(options.get("constraints_deviation"), str) and "max_model_retries=1" in options["constraints_deviation"]
    expected_review = dict(required=True, author_family="codex+gemini", reviewer_family="claude",
                           reviewer_model="Opus 5.6", verdict="verified" if verified else "pending")
    if verified:
        expected_review["reviewed_commit"] = manifest["review_rounds"][1]["reviewed_commit"]
    for i, task in enumerate(tasks):
        assert task["independent_review"] == expected_review
        pin = task["evidence_pin"]
        assert pin["base_commit"] == pack.BASE
        expected = (list(index["sha256"]) if i == 0 else [f"studies/M015/{f}" for f in pack.STUDY_ARTIFACTS])
        expected.extend(pack.evidence_files())
        assert set(pin["artifacts"]) == pin["sha256"].keys() == set(expected)
        for file, sha in pin["sha256"].items():
            assert pack.sha(pack.ROOT / file) == digest(sha), file


def verify_preregistration(index, battery):
    prereg = index["preregistration"]
    dry = index["dry_run"]
    start = timestamp(index["invocations"][0]["started_at"])
    assert timestamp(prereg["recorded_at"]) < timestamp(dry["started_at"]) <= timestamp(dry["finished_at"]) < start
    assert datetime.fromtimestamp(prereg["commit_time_epoch"], timezone.utc) < datetime.fromisoformat(dry["started_at"])
    assert re.fullmatch(r"[a-f0-9]{40}", prereg["commit"])
    digest(prereg["initial_readme_sha256"])
    registered = tables.block((pack.HERE / "README.md").read_text(), "preregistration")
    m013 = tables.block((pack.ROOT / "studies/M013/README.md").read_text(), "preregistration")
    assert registered == m013
    assert hashlib.sha256(registered.encode()).hexdigest() == digest(prereg["registered_block_sha256"])
    # The pin remains usable from shallow checkouts, which can lack the preregistration commit object.
    if subprocess.run(["git", "cat-file", "-e", prereg["commit"] + "^{commit}"], cwd=pack.ROOT,
                      capture_output=True, check=False).returncode == 0:
        ancestral = subprocess.check_output(["git", "show", "-s", "--format=%P", prereg["commit"]], cwd=pack.ROOT)
        assert ancestral.decode().strip() == pack.BASE
        initial = subprocess.check_output(["git", "show", f"{prereg['commit']}:studies/M015/README.md"], cwd=pack.ROOT)
        assert hashlib.sha256(initial).hexdigest() == prereg["initial_readme_sha256"]
        assert tables.block(initial.decode(), "preregistration") == registered
    assert hashlib.sha256(dry["stdout"].encode()).hexdigest() == digest(dry["scanner_log_sha256"])
    raw = json.loads(dry["stdout"])
    assert all(dry[key] == value for key, value in raw.items()) and dry["scanner_exit_code"] == 0
    assert dry["battery_sha256"] == pack.scan.BATTERY_SHA256 and dry["models"] == pack.MODELS
    planned = {name: dict(prompts=len(rows), batches=len(range(0, len(rows), pack.size(name))),
                          equivalence_singletons=1)
               for name, rows in pack.scan.prompt_plans(battery).items()}
    probes.same(dry["passes"], planned)
    assert dry["batches_per_model"] == sum(p["batches"] for p in planned.values())


def verify_invocations(index, models):
    runs = index["invocations"]
    ids = [r["id"] for r in runs]
    assert ids == [key for key in pack.INVOCATIONS if key in ids] and ids[0] == "round1"
    assert pack.MODELS == [m["model_id"] for m in models]
    approval = index["sigterm_retry_approval"]
    if approval:
        assert approval["reason"] == pack.INTERRUPTED and approval["model_id"] == pack.MODELS[0]
        assert runs[0]["observed_stopped_at"] < timestamp(approval["recorded_at"])
    previous_stop = ""
    for run in runs:
        run_id = run["id"]
        rows = [a for model in models for a in model["attempts"] if a["invocation"] == run_id]
        roster = [a["model_id"] for a in rows]
        assert run["roster"] == roster and rows
        started = timestamp(run["started_at"])
        assert previous_stop < started
        if run_id == "round1" and run["scanner_exit_code"] == 143:
            assert ids[1] == "round1-llama" and roster == pack.MODELS[:1]
            assert run["requested_roster"] == pack.MODELS and rows[0]["status"] == "interrupted"
            assert run["scanner_summary_sha256"] is run["finished_at"] is None
            previous_stop = timestamp(run["observed_stopped_at"])
            assert started < timestamp(run["last_log_write_at"]) <= previous_stop
        elif run_id == "round2" and run["scanner_exit_code"] == 143:
            assert roster == pack.MODELS[:1] and rows[0]["status"] == "interrupted"
            assert run["scanner_summary_sha256"] is None
            previous_stop = timestamp(run["finished_at"])
            # Python's multiprocessing resource_tracker can flush a shutdown warning a few milliseconds after finish_utc.
            assert started < timestamp(run["last_log_write_at"])
            assert (datetime.fromisoformat(run["last_log_write_at"]) - datetime.fromisoformat(previous_stop)).total_seconds() <= 1.0
        else:
            digest(run["scanner_summary_sha256"])
            times = [timestamp(row["finished_at"]) for row in rows]
            previous_stop = timestamp(run["finished_at"])
            assert times == sorted(set(times)) and started < min(times) <= max(times) <= previous_stop
            assert run["scanner_exit_code"] == int(any(a["status"] not in {"complete", "skipped"} for a in rows))
        digest(run["scanner_log_sha256"])
        assert run["round"] == pack.INVOCATION_ROUNDS[run_id]
        assert run["options"] == pack.INVOCATION_OPTIONS[run_id]
        if run["round"] == 2:
            expected = [model["model_id"] for model in models if pack.retry_mode(
                model["attempts"][0], allow_sigterm=bool(approval and model["model_id"] == approval["model_id"])) == run_id]
            assert roster == expected
            if approval and approval["model_id"] in roster:
                assert approval["recorded_at"] < started
        if run["round"] == 3:
            assert roster == pack.MODELS[:1]
            assert index.get("completion_approvals"), "round3 requires explicit completion approval records"
    assert {r["id"] for r in runs if r["round"] == 2} == {
        mode for model in models if (mode := pack.retry_mode(model["attempts"][0],
            allow_sigterm=bool(approval and model["model_id"] == approval["model_id"]))) is not None
    }
    return {r["id"]: r for r in runs}


def verify_private(index, cache):
    for invocation in index["invocations"]:
        run_id = invocation["id"]
        archive = cache / run_id
        assert pack.sha(archive / "scanner.log") == invocation["scanner_log_sha256"]
        if invocation["scanner_summary_sha256"] is not None:
            assert pack.sha(archive / "scale_summary.json") == invocation["scanner_summary_sha256"]
        for key, value in pack.read_archive(archive).items():
            assert invocation[key] == value
        frozen = pack.read(archive / "validated_prefixes.json")
        probes.same({k: v for k, v in frozen.items() if k != "attempts"}, invocation)
    for key, value in pack.read_archive(cache / "dry-run").items():
        assert index["dry_run"][key] == value
    probes.same(posthoc.generate(cache, pack.OUT), pack.read(pack.OUT / "posthoc_diagnostics.json"))


def verify(cache=None):
    battery, sha = pack.scan.load_battery()
    index, models, diagnostics = tables.load()
    assert index["study_id"] == "M015" and index["base_commit"] == pack.BASE
    assert index["battery_sha256"] == sha == pack.scan.BATTERY_SHA256
    assert index["options"] == pack.OPTIONS and index["cost"] == pack.COST
    assert index["exploratory_controls"] == pack.EXPLORATORY_CONTROLS
    assert set(index["sha256"]) == set(pack.PINNED)
    for source, pin in index["sha256"].items():
        assert pack.sha(pack.ROOT / source) == digest(pin), source
    verify_preregistration(index, battery)
    verify_manifest(index)
    checks = ["frozen engine, battery, costs, preregistration and manifest pins"]
    runs = verify_invocations(index, models)
    checks.append("serial invocation chronology and retry eligibility")
    post = pack.read(pack.OUT / "posthoc_diagnostics.json")
    assert post["analysis"] == "post hoc" and post["study_id"] == "M015" and post["battery_sha256"] == sha
    assert len(diagnostics) == len(post["attempts"]) == sum(len(m["attempts"]) for m in models)
    for pin, model in zip(index["models"], models, strict=True):
        repo = model["model_id"]
        filename = f"{pack.slug(repo)}.json"
        assert pin["model_id"] == repo and pin["filename"] == filename
        assert pack.sha(pack.OUT / filename) == digest(pin["sha256"]) and model["battery_sha256"] == sha
        attempts = model["attempts"]
        assert [a["round"] for a in attempts] in ([1], [1, 2], [1, 2, 3], [1, 2, 3, 3])
        probes.same(pin["statuses"], [a["status"] for a in attempts])
        for i, a in enumerate(attempts):
            verify_attempt(a, repo, runs[a["invocation"]], battery, attempts[i - 1] if i else None)
            checks.append(f"{repo} {a['invocation']} shard ledger, equivalence and public replay")
            diag = diagnostics[repo, a["invocation"]]
            assert diag["scanner_report_sha256"] == a["scanner_report_sha256"]
            assert ("behavioral" in a) == ("behavior" in diag)
            assert ("representations" in a) == ("representation" in diag)
            if "behavior" in diag:
                raw = {k: np.asarray(v) for k, v in a["passes"][pack.scan.BEHAVIOR]["logit_inputs"].items()}
                probes.same(diag["behavior"], posthoc.behavior_diagnostics(raw, battery, pack.OPTIONS["seed"]))
    assert {p.name for p in pack.OUT.iterdir()} == {
        "scale_summary.json", "posthoc_diagnostics.json", *(pin["filename"] for pin in index["models"])
    }
    report = (pack.HERE / "report.md").read_text()
    for label, text in tables.sections(index, models, diagnostics).items():
        assert tables.block(report, label) == text + "\n", label
    assert tables.block((pack.HERE / "README.md").read_text(), "findings") == tables.block(report, "findings")
    checks.append("post-hoc structure and generated report")
    if cache is not None:
        verify_private(index, cache)
        checks.append("private archive and post-hoc shard replay")
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    checks = verify(args.cache)
    for check in checks:
        print(f"PASS {check}")
    print(f"{len(checks)}/{len(checks)} M015 audit checks passed")
