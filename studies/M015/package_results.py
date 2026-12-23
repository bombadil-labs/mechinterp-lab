"""Validate private extraction shards and build the public M015 replay bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from studies.M013.package_results import (
    CHECK_KEYS, COST, ERROR_RULES, EXPLORATORY_CONTROLS, GENERIC_ERROR, PINNED as ENGINE_PINS,
    STATUS as SCANNER_STATUSES, archive_manifest, failed_check, prefix, read, replay_logits,
    scan, sha, slug, utc_time, write,
)
import probe_replay as probes

HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m015_underdog_70b"
CACHE = ROOT / "cache/archetype_hunt/m015"
BASE = "95124cf395c8b97fd786101ce3e29db60ad96679"
MODELS = ["Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"]
OPTIONS = dict(seed=42, timeout=3600, skip_cold=True, batch_size=16, logit_batch_size=32)
FALLBACK = {**OPTIONS, "batch_size": 12, "logit_batch_size": 24}
BEHAVIOR_OPTIONS = {**OPTIONS, "behavior_only": True}
FULL_OPTIONS = {**OPTIONS, "timeout": 3000}
INVOCATIONS = ("round1", "round1-llama", "round2", "round2-fallback", "round3-behavior", "round3-full")
INVOCATION_OPTIONS = {
    "round1": OPTIONS,
    "round1-llama": OPTIONS,
    "round2": OPTIONS,
    "round2-fallback": FALLBACK,
    "round3-behavior": BEHAVIOR_OPTIONS,
    "round3-full": FULL_OPTIONS,
}
INVOCATION_ROUNDS = {
    "round1": 1,
    "round1-llama": 1,
    "round2": 2,
    "round2-fallback": 2,
    "round3-behavior": 3,
    "round3-full": 3,
}
INTERRUPTED = "local SIGTERM"
STATUS = {*SCANNER_STATUSES, "interrupted"}
STUDY_ARTIFACTS = ("README.md", "report.md", "package_results.py", "probe_replay.py",
                   "posthoc_diagnostics.py", "tables.py", "verify.py", "test_audit.py")
PINNED = [*ENGINE_PINS, "studies/M013/package_results.py", "studies/M013/probe_replay.py"]
ERROR_LITERAL = re.compile(r"Exceeded 3600(?:\.0)?s model deadline|Worker exited with code -?\d+")
EXTRA_ERRORS = {"remote CUDA out of memory", "transient remote service error"}
TRANSIENT = {"remote timeout", "remote rate limit", "remote connection error", "transient remote service error"}


def size(source, options=OPTIONS):
    return options["logit_batch_size"] if source == scan.BEHAVIOR else options["batch_size"]


def classify(error):
    if ERROR_LITERAL.fullmatch(error):
        return error
    lower = error.lower()
    checks = ERROR_RULES[:5]
    for pattern, label in checks:
        if pattern in lower:
            return label
    if "cuda" in lower and re.search(r"out of memory|outofmemoryerror|\boom\b", lower):
        return "remote CUDA out of memory"
    if re.search(r"service unavailable|bad gateway|gateway timeout|connection reset|temporarily unavailable"
                 r"|internal server error|try again later|overloaded|cant_accommodate|reset by peer|name resolution|\b50[0234]\b", lower):
        return "transient remote service error"
    return next((label for pattern, label in ERROR_RULES if pattern in lower), GENERIC_ERROR)


def shard_count(attempt):
    return sum(len(p["shards"]) for p in attempt["passes"].values())


def retry_mode(attempt, *, allow_sigterm=False):
    errors = set(attempt["errors"].values())
    if ({"batch equivalence failed", "tokenizer equivalence failed"} & errors
            or attempt["status"] in {"complete", "skipped"}):
        return None
    n = shard_count(attempt)
    if n and allow_sigterm and attempt["status"] == "interrupted" and errors == {INTERRUPTED}:
        return "round2"
    behavior = attempt["passes"].get(scan.BEHAVIOR, {})
    if (n == 0 and behavior.get("fingerprint")
            and attempt["errors"].get(scan.BEHAVIOR) == "remote CUDA out of memory"):
        return "round2-fallback"
    if n and (attempt["status"] == "timeout" or errors & TRANSIENT):
        return "round2"
    return None


def read_archive(archive):
    return dict(started_at=(archive / "start_utc.txt").read_text().strip(),
                finished_at=((archive / "finish_utc.txt").read_text().strip()
                             if (archive / "finish_utc.txt").is_file() else None),
                scanner_exit_code=int((archive / "exit_code.txt").read_text()),
                scanner_log_sha256=sha(archive / "scanner.log"))


def freeze_attempt(cache, repo, archive, plans, options):
    source_report = archive / (slug(repo) + ".json")
    exit_code = int((archive / "exit_code.txt").read_text())
    observed_stopped = (archive / "observed_stopped_utc.txt").is_file()
    interrupted = observed_stopped or (exit_code == 143 and not source_report.is_file())
    raw = (dict(model_id=repo, battery_sha256=scan.BATTERY_SHA256, status="interrupted")
           if interrupted else read(source_report))
    assert raw["model_id"] == repo and raw["battery_sha256"] == scan.BATTERY_SHA256
    assert raw["status"] in STATUS and not raw.get("analyze_only")
    if "seed" in raw:
        assert raw["seed"] == options["seed"]
    root = cache / slug(repo)
    started = (archive / "start_utc.txt").read_text().strip()
    if observed_stopped:
        ended = (archive / "observed_stopped_utc.txt").read_text().strip()
        finished_at = None
    elif interrupted:
        ended = (archive / "finish_utc.txt").read_text().strip()
        finished_at = ended
    else:
        ended = utc_time(source_report)
        finished_at = ended
    launch = raw.get("ndif_deployment_level")
    attempt = dict(model_id=repo, status=raw["status"], ndif_deployment_level=launch,
                   finished_at=finished_at, validated_through=ended,
                   scanner_report_sha256=None if interrupted else sha(source_report),
                   jobs_submitted_at_last_snapshot=raw.get("jobs_submitted"), errors={}, passes={})
    raw_errors = {field: raw[field] for field in ("error", "analysis_error") if field in raw}
    raw_errors.update({source: entry["error"] for source, entry in raw.get("passes", {}).items()
                       if "error" in entry})
    attempt["errors"] = {where: classify(error) for where, error in raw_errors.items()}
    checkpoints = list(root.glob("*/identity.json"))
    checkpoint = raw.get("checkpoint_id")
    if interrupted:
        attempt["errors"]["error"] = INTERRUPTED
    if checkpoint is None and raw["status"] in {"timeout", "interrupted"}:
        candidates = [p.parent.name for p in checkpoints if started <= utc_time(p) <= ended]
        if not candidates and len(checkpoints) == 1:
            # Later resumable runs can rewrite identical identity.json bytes in the same checkpoint directory.
            candidates = [checkpoints[0].parent.name]
        if len(candidates) == 1:
            checkpoint = candidates[0]
    if checkpoint is None:
        return attempt
    identity_path = root / checkpoint / "identity.json"
    identity = read(identity_path)
    if scan._hash(identity) != checkpoint or identity["model_id"] != repo:
        raise ValueError(f"Invalid checkpoint for {repo}")
    archived_identity = archive_manifest(identity_path, archive, repo, checkpoint)
    attempt.update(checkpoint_id=checkpoint, identity=identity, identity_sha256=sha(archived_identity))
    selected_passes = (scan.BEHAVIOR,) if options.get("behavior_only") else scan.PASSES
    for source in selected_passes:
        raw_pass = raw.get("passes", {}).get(source, {})
        pass_path = root / checkpoint / f"{source}-{size(source, options)}.json"
        if not pass_path.is_file() or utc_time(pass_path) > ended:
            if raw_pass:
                attempt["passes"][source] = dict(scanner_status=raw_pass["status"], shards=[])
            continue
        config, fingerprint = scan._pass_config(None, source, plans[source], None, identity, size(source, options), pass_path)
        if raw_pass.get("fingerprint", fingerprint) != fingerprint:
            raise ValueError(f"Report fingerprint mismatch for {repo}/{source}")
        entry, _ = prefix(root, source, config, fingerprint, ended)
        archived_manifest = archive_manifest(pass_path, archive, repo, checkpoint)
        entry.update(manifest_sha256=sha(archived_manifest), scanner_status=raw_pass.get("status", "unreported"),
                     scanner_reused_batches=raw_pass.get("reused_batches"),
                     preexisting_shards=sum(p["written_utc"] < started for p in entry["shards"]))
        if "equivalence" in raw_pass:
            probes.same(entry["equivalence"], raw_pass["equivalence"])
        rejected = failed_check(raw_pass.get("error", ""))
        if rejected is not None:
            entry["failed_equivalence"] = rejected
        attempt["passes"][source] = entry
    return attempt


def load_payloads(cache, attempt, invocation, battery):
    repo = attempt["model_id"]
    root = cache / slug(repo)
    archive = cache / invocation["id"]
    report_path = archive / f"{slug(repo)}.json"
    raw_report = {}
    if attempt["scanner_report_sha256"] is not None:
        assert sha(report_path) == attempt["scanner_report_sha256"]
        raw_report = read(report_path)
    plans = scan.prompt_plans(battery)
    payloads = {}
    result = {**attempt, "round": invocation["round"], "invocation": invocation["id"], "passes": {}}
    configs = None
    if "checkpoint_id" in attempt:
        configs = archive / "validated_manifests" / slug(repo) / attempt["checkpoint_id"]
        assert sha(configs / "identity.json") == attempt["identity_sha256"]
    for source, original in attempt["passes"].items():
        entry = result["passes"][source] = dict(original)
        if "fingerprint" not in entry:
            continue
        identity = attempt["identity"]
        manifest = configs / f"{source}-{size(source, invocation['options'])}.json"
        assert sha(manifest) == entry["manifest_sha256"]
        batch_size = size(source, invocation["options"])
        config, fingerprint = scan._pass_config(None, source, plans[source], battery, identity, batch_size, manifest)
        rebuilt, arrays = prefix(root, source, config, fingerprint, attempt["validated_through"])
        for field, value in rebuilt.items():
            probes.same(entry[field], value, f"{repo}/{source}/{field}")
        if arrays is None:
            continue
        if source != scan.ANCHORS:
            entry["logit_inputs"] = {k: arrays[k].tolist() for k in ("logits", "log_z")}
        if len(entry["shards"]) == entry["expected_batches"]:
            payloads[source] = arrays
    return result, payloads, raw_report


def package_attempt(cache, attempt, invocation, battery):
    result, payloads, raw_report = load_payloads(cache, attempt, invocation, battery)
    for source, field in ((scan.BEHAVIOR, "behavioral"), (scan.STORY, "act_vocabulary")):
        if source in payloads:
            result[field] = replay_logits(source, result["passes"][source]["logit_inputs"], battery)
            if field in raw_report:
                compared = result[field]
                if source == scan.STORY:
                    compared = {k: {f: v for f, v in row.items() if f != "median_act_token_mass"}
                                for k, row in compared.items()}
                probes.same(compared, raw_report[field], field)
    if scan.STORY in payloads:
        states = payloads[scan.STORY]["residual"]
        anchors = payloads.get(scan.ANCHORS, {}).get("residual")
        layers = result["identity"]["layers"]
        representations, replay = probes.collect(
            states.reshape(-1, 4, *states.shape[1:]), layers, battery, anchors, OPTIONS["seed"])
        if "representations" in raw_report:
            # Direction byte strings can change at the last bit across NumPy/BLAS versions.
            # Retain the original scanner's hashes and compare its numerical report to the replay.
            probes.same(probes.without_direction_hashes(representations),
                        probes.without_direction_hashes(raw_report["representations"]), "representations")
            representations = raw_report["representations"]
        result["direction_hash_origin"] = "scanner" if "representations" in raw_report else "offline_replay"
        result.update(representations=representations, representation_inputs=replay)
    return result


def first_attempts(cache):
    return [a for run_id in INVOCATIONS[:2] if (cache / run_id / "validated_prefixes.json").is_file()
            for a in read(cache / run_id / "validated_prefixes.json")["attempts"]]


def sigterm_approval(cache):
    path = cache / "sigterm-retry-approval.json"
    return read(path) if path.is_file() else None


def completion_approvals(cache):
    records = []
    for name in ("behavior-only-approval.json", "full-completion-approval.json"):
        path = cache / name
        if path.is_file():
            records.append(read(path))
    return records


def freeze(cache, run_id, battery):
    archive = cache / run_id
    ledger = archive / "validated_prefixes.json"
    if ledger.exists():
        return read(ledger)
    raw_summary = archive / "scale_summary.json"
    exit_code = int((archive / "exit_code.txt").read_text())
    observed_stopped = (archive / "observed_stopped_utc.txt").is_file()
    interrupted = observed_stopped or (exit_code == 143 and not raw_summary.exists())
    if interrupted:
        assert run_id in {"round1", "round2"} and not raw_summary.exists()
    source = None if interrupted else read(raw_summary)
    roster = MODELS[:1] if interrupted else [r["model_id"] for r in source["models"]]
    options = INVOCATION_OPTIONS[run_id]
    round_number = INVOCATION_ROUNDS[run_id]
    if run_id == "round1":
        assert roster == (MODELS[:1] if interrupted else MODELS)
    elif run_id == "round1-llama":
        assert read(cache / "round1/validated_prefixes.json")["scanner_exit_code"] == 143
        assert roster == MODELS[1:]
    elif run_id in {"round2", "round2-fallback"}:
        prior = first_attempts(cache)
        approval = sigterm_approval(cache)
        allowed = [a["model_id"] for a in prior if retry_mode(
            a, allow_sigterm=bool(approval and a["model_id"] == approval["model_id"])) == run_id]
        assert roster == allowed and roster
    else:
        assert read(cache / "round2/validated_prefixes.json")["scanner_exit_code"] == 143
        assert roster == MODELS[:1]
    if source is not None:
        assert source["battery_sha256"] == scan.BATTERY_SHA256
    plans = scan.prompt_plans(battery)
    attempts = [freeze_attempt(cache, repo, archive, plans, options) for repo in roster]
    if source is not None:
        assert [a["status"] for a in attempts] == [r["status"] for r in source["models"]]
    run = dict(id=run_id, round=round_number, options=options, roster=roster, **read_archive(archive),
               scanner_summary_sha256=None if interrupted else sha(raw_summary), attempts=attempts)
    if observed_stopped:
        assert run["scanner_exit_code"] == 143 and run["finished_at"] is None
        run.update(requested_roster=MODELS, last_log_write_at=utc_time(archive / "scanner.log"),
                   observed_stopped_at=attempts[0]["validated_through"])
    elif interrupted:
        assert run["scanner_exit_code"] == 143 and run["finished_at"] is not None
        run.update(last_log_write_at=utc_time(archive / "scanner.log"))
    write(ledger, run)
    return run


def package(cache, out, battery):
    ledgers = [read(cache / run_id / "validated_prefixes.json") for run_id in INVOCATIONS
               if (cache / run_id / "validated_prefixes.json").is_file()]
    assert ledgers[0]["id"] == "round1"
    prereg = read(cache / "preregistration.json")
    dry_path = cache / "dry-run"
    exact_output = (dry_path / "scanner.log").read_text()
    dry_run = json.loads(exact_output)
    index = dict(study_id="M015", base_commit=BASE, battery_sha256=scan.BATTERY_SHA256,
                 options=OPTIONS, cost=COST, exploratory_controls=EXPLORATORY_CONTROLS,
                 preregistration=prereg, sigterm_retry_approval=sigterm_approval(cache),
                 completion_approvals=completion_approvals(cache),
                 dry_run={**dry_run, **read_archive(dry_path), "stdout": exact_output},
                 sha256={p: sha(ROOT / p) for p in PINNED},
                 invocations=[{k: v for k, v in run.items() if k != "attempts"} for run in ledgers], models=[])
    for repo in MODELS:
        attempts = [package_attempt(cache, a, run, battery) for run in ledgers for a in run["attempts"]
                    if a["model_id"] == repo]
        filename = slug(repo) + ".json"
        write(out / filename, dict(model_id=repo, battery_sha256=scan.BATTERY_SHA256, attempts=attempts), compact=True)
        index["models"].append(dict(model_id=repo, filename=filename, sha256=sha(out / filename),
                                    statuses=[a["status"] for a in attempts]))
        print(repo, index["models"][-1]["statuses"], flush=True)
    write(out / "scale_summary.json", index)


def evidence_files(out=OUT):
    return [p.relative_to(ROOT).as_posix() for p in sorted(out.glob("*.json"))]


def pin_manifest():
    manifest = read(HERE / "tasks.json")
    study = [f"studies/M015/{f}" for f in STUDY_ARTIFACTS]
    public = evidence_files()
    for i, task in enumerate(manifest["tasks"]):
        artifacts = [*PINNED, *public] if i == 0 else [*public, *study]
        task["evidence_pin"] = dict(base_commit=BASE, artifacts=artifacts,
                                    sha256={file: sha(ROOT / file) for file in artifacts})
    write(HERE / "tasks.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-first", "freeze-first-llama", "freeze-retry", "freeze-fallback",
                                           "freeze-round3-behavior", "freeze-round3-full", "package", "pin-manifest"))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    battery, _ = scan.load_battery()
    if args.action == "pin-manifest":
        pin_manifest()
    elif args.action == "package":
        package(args.cache, args.out, battery)
    else:
        run_id = dict(zip(("freeze-first", "freeze-first-llama", "freeze-retry", "freeze-fallback",
                           "freeze-round3-behavior", "freeze-round3-full"), INVOCATIONS))[args.action]
        run = freeze(args.cache, run_id, battery)
        for a in run["attempts"]:
            print(a["model_id"], a["status"], shard_count(a), a["errors"], retry_mode(a, allow_sigterm=bool(sigterm_approval(args.cache))))


if __name__ == "__main__":
    main()
