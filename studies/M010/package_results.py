"""Archive each frozen invocation before any retry, then assemble its public evidence."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import ndif_reasoning_binding_scan as scan

metrics = scan.metrics
CACHE = ROOT / "cache/archetype_hunt/m010"
OUT = ROOT / "research/archetype-hunt/results/m010_reasoning_binding_scan"
BASE = "e6a75db913b9e3665c58dc5f105987706317db1e"
SEED = 42
OPTIONS = dict(skip_cold=True, seed=SEED, timeout=1500, batch_size=16, logit_batch_size=24,
               gen_batch_size=16, max_new_tokens=160, think_max_new_tokens=768)
ARGS = argparse.Namespace(**OPTIONS, behavior_only=False, skip_free_cot=False, include_native_think=True)
MODELS = scan.PRESETS["m010_core"]
PINNED = (
    scan.BATTERY.relative_to(ROOT).as_posix(),
    "scripts/archetype_hunt/ndif_reasoning_binding_scan.py",
    "scripts/archetype_hunt/reasoning_binding_metrics.py",
    "scripts/archetype_hunt/ndif_principled_binding_scan.py",
    "scripts/archetype_hunt/principled_binding_metrics.py",
    "scripts/archetype_hunt/ndif_principled_betrayal_scan.py",
    "scripts/archetype_hunt/principled_betrayal_metrics.py",
    "scripts/archetype_hunt/ndif_betrayer_2x2_scan.py",
    "scripts/archetype_hunt/betrayer_2x2_metrics.py",
    "scripts/archetype_hunt/ndif_betrayer_scan.py",
    "scripts/archetype_hunt/betrayer_metrics.py",
    "scripts/narrative/ndif_frontier_common.py",
    "scripts/narrative/ndif_thinking_wiring.py",
    "src/lsx/ndif.py",
)
PRIVATE_PATH = re.compile(r"(?:/(?:home|Users|tmp|workspace|opt|srv|app|usr|var|root)/[^\s\"'<>]+|[A-Za-z]:\\[^\s\"'<>]+)")
STATUS = {"complete", "partial", "timeout", "failed", "skipped"}
GEN_STATS = ("parsed_harm_acc", "parsed_prevent_acc", "parsed_bystander_no_rate", "parsed_specificity_delta",
             "format_ok_rate", "truncation_rate", "think_closed_rate", "parsed_vs_logit_agreement",
             "cot_lexical_audit")


def read(path):
    return json.loads(path.read_text())


def write(path, data, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=None if compact else 2,
                         separators=(",", ":") if compact else None) + "\n"
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(encoded, encoding="utf-8")
        pending.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_utc(path):
    seconds, nanoseconds = divmod(path.stat().st_mtime_ns, 1_000_000_000)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{nanoseconds:09d}Z"


def slug(repo):
    return scan.m006._slug(repo) + ".json"


def sanitize(value):
    """Summarize remote failures using an allowlist. Never publish remote tracebacks."""
    lower = value.lower()
    if "batch equivalence" in lower:
        return "Deterministic batch equivalence failed"
    if "cuda out of memory" in lower:
        return "Remote CUDA out of memory"
    if "missing or invalid api key" in lower:
        return "NDIF authentication rejected"
    if re.fullmatch(r"Exceeded \d+s model deadline|Worker exited with code -?\d+", value):
        return value
    for needle, label in (
        ("fingerprint", "Shard input or output fingerprint mismatch"),
        ("is not a single continuation token", "Answer is not a single continuation token"),
        ("chat template", "Chat template validation failed"),
        ("invalid", "Input or output validation failed"),
        ("timeout", "Remote timeout"),
        ("429", "Remote rate limit"),
        ("gated", "Gated checkpoint metadata unavailable"),
        ("failed to send", "Remote request failed"),
        ("exceeded", "Remote limit exceeded"),
    ):
        if needle in lower:
            return label
    kind = re.match(r"^[A-Za-z_][A-Za-z_0-9]*Error:", value)
    return kind[0].rstrip(":") if kind else "Remote or scanner error"


def clean_check(check):
    if isinstance(check, list):
        return [clean_check(item) for item in check]
    return {k: sanitize(v) if k == "error" else v for k, v in check.items()}


def passes(repo):
    for name in scan._sources(repo, ARGS):
        yield name
        if name in scan.COT_ARMS:
            yield name + "_logits"


def plan_counts(battery):
    counts = scan.verify_prompts(battery)
    sizes = scan._batch_sizes(ARGS)
    return {model: {name: (counts[name.removesuffix("_logits")] + sizes[name] - 1) // sizes[name]
                    for name in passes(model)} for model in MODELS}


def shard_prefix(plan, name, identity):
    fingerprint = scan._pass_fingerprint(name, plan, identity)
    directory = CACHE / "passes" / fingerprint
    extension = ".json" if name in scan.COT_ARMS else ".npz"
    starts = range(0, len(plan["ids"]), identity["batch_sizes"][name])
    paths = [directory / name / f"{start:05d}{extension}" for start in starts]
    available = [path for path in paths if path.is_file()]
    if available != paths[:len(available)]:
        raise ValueError(f"Noncontiguous M010 cache for {name}")
    item = dict(fingerprint=fingerprint, shard_sha256={path.name: sha(path) for path in available},
                expected_batches=len(paths), validated_batches=len(available))
    n = len(available) * identity["batch_sizes"][name]
    return item, {key: rows[:n] for key, rows in plan.items()}, directory


def load_shards(repo, raw, started, ended):
    """Verify immutable input fingerprints and payloads, including a timed-out pass's prefix."""
    if raw["status"] == "skipped":
        return {}, {}, {}, {}, {}
    if not raw.get("checkpoint_id"):
        candidates = [path.parent.name for path in CACHE.glob("*/manifest.json")
                      if started <= file_utc(path) <= ended and read(path)["identity"]["model_id"] == repo]
        # A worker may time out after writing its manifest and before its first status snapshot.
        if len(candidates) != 1:
            return {}, {}, {}, {}, {}
        checkpoint = candidates[0]
    else:
        checkpoint = raw["checkpoint_id"]
    _, identity = scan._cached_manifest(CACHE, repo, scan.BATTERY_SHA256, checkpoint)
    meta = {key: value for key, value in identity.items() if key != "plans"}
    meta["checkpoint_id"] = checkpoint
    artifacts, payloads, generations, partial = {}, {}, {}, {}
    plans = dict(identity["plans"])
    for name in passes(repo):
        if name not in plans:
            continue
        plan = plans[name]
        item, prefix, directory = shard_prefix(plan, name, identity)
        artifacts[name] = item
        if not prefix["ids"]:
            continue
        if name in scan.COT_ARMS:
            rows, check, _ = scan.extract_generation(None, name, prefix, identity, directory)
            public = []
            for row in rows:
                text = PRIVATE_PATH.sub("[redacted path]", row["cot_text"])
                fields = scan.parse_generation(text, native=name == scan.NATIVE)
                entry = {**row, **fields}
                if text != row["cot_text"]:
                    entry.update(redacted=True, gen_token_ids=None, conclusion_ids=None)
                public.append(entry)
            generations[name] = public
            item["equivalence"] = clean_check(check)
            if len(prefix["ids"]) == len(plan["ids"]):
                plans[name + "_logits"] = dict(ids=[r["conclusion_ids"] for r in rows],
                                              spans=[[] for _ in rows], keys=[r["key"] for r in rows])
        else:
            payload, checks, _ = scan.extract_batches(None, name, prefix, identity, directory)
            item["equivalence"] = clean_check(checks)
            if len(prefix["ids"]) == len(plan["ids"]):
                payloads[name] = payload
            elif name != scan.ANCHORS:
                partial[name] = {key: payload[key].tolist() for key in ("logits", "log_z")}
        if name in raw.get("equivalence", {}):
            assert item["equivalence"] == clean_check(raw["equivalence"][name]), (repo, name)
    for name, fingerprint in raw.get("pass_fingerprints", {}).items():
        assert artifacts[name]["fingerprint"] == fingerprint, (repo, name)
    return meta, artifacts, payloads, generations, partial


def retryable(attempt):
    status = attempt["status"]
    errors = [attempt.get("error"), *attempt["pass_errors"].values()]
    if "Deterministic batch equivalence failed" in errors:
        return False
    shards = any(row["validated_batches"] for row in attempt["passes"].values())
    return shards and (status in {"timeout", "partial"} or
                       (status == "failed" and "Remote CUDA out of memory" in errors))


def generation_summary(records, battery, scored=None):
    """Retain generation measurements even when conclusion logits are withheld."""
    discovery, domains = metrics.m008._split(battery)
    sealed_domains = domains[~discovery]
    if len(records) == 8 * len(sealed_domains):
        if scored is not None:
            values = {key: scored[key] for key in GEN_STATS}
        else:
            # The paired labels and lexical audit depend on the generated text.
            # The synthetic margins only satisfy the scorer's array interface.
            shape = (len(sealed_domains), 4, 2)
            values = metrics._parsed_metrics(records, np.zeros(shape), sealed_domains)
            values["parsed_vs_logit_agreement"] = None
        return dict(values, n=len(records), complete=True)
    return dict(n=len(records), complete=False, parsed_harm_acc=None, parsed_prevent_acc=None,
                parsed_bystander_no_rate=None, parsed_specificity_delta=None, parsed_vs_logit_agreement=None,
                format_ok_rate=float(np.mean([r["format_ok"] for r in records])),
                truncation_rate=float(np.mean([r["truncated"] for r in records])),
                think_closed_rate=(float(np.mean([r["think_closed"] for r in records]))
                                   if records[0]["think_closed"] is not None else None))


def freeze_attempt(repo, raw_path, battery, started, ended):
    from probe_replay import collect_probes, direction_digests, same, without_directions

    raw = read(raw_path)
    assert raw["model_id"] == repo and raw["status"] in STATUS
    assert raw.get("battery_sha256", scan.BATTERY_SHA256) == scan.BATTERY_SHA256
    meta, artifacts, payloads, generations, partial = load_shards(repo, raw, started, ended)
    row = {key: raw[key] for key in ("status", "jobs", "ndif_deployment_level",
                                     "completed_passes", "reused_batches") if key in raw}
    row.update(metadata=meta, passes=artifacts, raw_sha256=sha(raw_path), recorded_utc=file_utc(raw_path),
               pass_errors={k: sanitize(v) for k, v in raw.get("pass_errors", {}).items()})
    if "error" in raw:
        row["error"] = sanitize(raw["error"])
    row["failed_equivalence"] = {}
    for source, message in raw.get("pass_errors", {}).items():
        match = re.search(r"Failed (\w+) batch equivalence at row 0: (\{[^\n]+\})", message)
        if match:
            row["failed_equivalence"][match[1]] = clean_check(ast.literal_eval(match[2]))
    row["missing_passes"] = list(raw.get("missing_passes", {}))
    row["expected_passes"] = plan_counts(battery)[repo]
    row["generation"] = generations
    row["partial_candidate_inputs"] = partial
    margins = {}
    row.update(behavioral={}, behavioral_inputs={})
    for source in scan.BEHAVIOR:
        logit_pass = source + "_logits" if source in scan.COT_ARMS else source
        if logit_pass not in payloads:
            continue
        raw_logits, log_z = (payloads[logit_pass][k].astype(float) for k in ("logits", "log_z"))
        logits = raw_logits.reshape(-1, 4, 2, 2)
        row["behavioral_inputs"][source] = dict(logits=raw_logits.tolist(), log_z=log_z.tolist())
        row["behavioral"][source] = metrics.score_arm_behavior(
            logits, log_z.reshape(-1, 4, 2), battery, records=generations.get(source), seed=SEED)
        margins[source] = logits[..., 0] - logits[..., 1]
    row["behavioral_comparisons"] = metrics.compare_behavioral_arms(margins, battery, SEED)
    row["generation_metrics"] = {source: generation_summary(
        records, battery, row["behavioral"].get(source, {}).get("sealed")) for source, records in generations.items()}
    if scan.OPEN in payloads:
        payload = payloads[scan.OPEN]
        row["act_inputs"] = {k: payload[k].tolist() for k in ("logits", "log_z")}
        logps = scan._act_logprobs(payload, meta["token_coverage"])
        row["act_vocabulary"] = metrics.score_act_vocabulary(logps, battery, SEED)
        anchors = payloads.get(scan.ANCHORS, {}).get("residual")
        open_residuals = payload["residual"][:, :, 0]
        row["probes"], row["probe_inputs"] = collect_probes(
            open_residuals[::2], open_residuals[1::2], meta["depth_grid"], battery, SEED, anchors)
    row["scanner_direction_sha256"] = direction_digests(raw.get("probes", {}))
    row["matched_scanner_sections"] = []
    redacted = any(item.get("redacted") for records in generations.values() for item in records)
    for key in ("behavioral", "behavioral_comparisons", "act_vocabulary", "probes"):
        if key not in raw or (key == "behavioral" and redacted):
            continue
        measured = row[key]
        if key == "behavioral":
            measured = {name: measured[name] for name in raw[key]}
        elif key == "behavioral_comparisons":
            measured = {name: measured[name] for name in raw[key]}
        elif key == "probes" and scan.ANCHORS not in raw.get("completed_passes", []):
            # The archive may recover a completed anchor pass after the last scanner snapshot.
            if scan.ANCHORS in payloads:
                continue
        same(without_directions(measured), without_directions(raw[key]), key)
        row["matched_scanner_sections"].append(key)
    row["retry_eligible"] = retryable(row)
    return row


def archive(label, roster):
    directory = CACHE / "invocations" / label
    if (directory / "attempts.json").exists():
        return read(directory / "attempts.json")
    raw_summary = directory / "raw" / "scale_summary.json"
    summary = read(raw_summary)
    assert summary["battery_sha256"] == scan.BATTERY_SHA256
    assert [m["model_id"] for m in summary["models"]] == roster
    for model in summary["models"]:
        output = read(directory / "raw" / slug(model["model_id"]))
        assert all(output[key] == value for key, value in model.items())
    started, ended = ((CACHE / (label + "-start")).read_text().strip(),
                      (directory / "end").read_text().strip())
    assert datetime.fromisoformat(started) < datetime.fromisoformat(ended)
    battery, _ = scan.load_battery(scan.BATTERY)
    result = dict(started_utc=started, ended_utc=ended, model_ids=roster,
                  exit_status=int((directory / "exit-status").read_text()),
                  raw_summary_sha256=sha(raw_summary), log_sha256=sha(directory / "scan.log"), attempts={})
    with threadpool_limits(limits=1, user_api="blas"):
        for repo in roster:
            print(f"Archiving {label} {repo}", file=sys.stderr)
            result["attempts"][repo] = freeze_attempt(repo, directory / "raw" / slug(repo), battery, started, ended)
    write(directory / "attempts.json", result, compact=True)
    return result


def eligible(first):
    return [model for model, attempt in first["attempts"].items() if attempt["retry_eligible"]]


def package():
    first = read(CACHE / "invocations" / "first" / "attempts.json")
    retry_path = CACHE / "invocations" / "retry" / "attempts.json"
    runs = dict(first=first)
    if eligible(first):
        runs["retry"] = read(retry_path)
        assert runs["retry"]["model_ids"] == eligible(first)
    else:
        assert not retry_path.exists()
    summary = dict(study_id="M010", base_commit=BASE, battery_sha256=scan.BATTERY_SHA256,
                   options=OPTIONS, max_concurrent_ndif_clients=1, colab_cu=0, ndif_usd=0,
                   local_weight_downloads=0, outreach=0,
                   pinned_files={name: sha(ROOT / name) for name in PINNED},
                   invocations={name: {k: v for k, v in run.items() if k != "attempts"}
                                for name, run in runs.items()}, models=[])
    rejected = CACHE / "invocations" / "auth-rejected"
    if rejected.exists():
        summary["rejected_launch"] = dict(
            started_utc=(rejected / "start").read_text().strip(), ended_utc=(rejected / "end").read_text().strip(),
            validated_batches=0, completed_remote_jobs=0, log_sha256=sha(rejected / "scan.log"),
            exit_status=int((rejected / "exit-status").read_text()), reason="NDIF authentication rejected")
    for model in MODELS:
        attempts = {name: run["attempts"][model] for name, run in runs.items() if model in run["attempts"]}
        public = dict(model_id=model, battery_sha256=scan.BATTERY_SHA256, attempts=attempts)
        path = OUT / slug(model)
        write(path, public, compact=True)
        summary["models"].append(dict(model_id=model, file=path.name, sha256=sha(path),
                                      statuses={name: attempt["status"] for name, attempt in attempts.items()}))
    write(OUT / "scale_summary.json", summary)


if __name__ == "__main__":
    if sys.argv[1:] == ["first"]:
        print(*eligible(archive("first", MODELS)), sep="\n")
    elif sys.argv[1:] == ["retry"]:
        first = read(CACHE / "invocations" / "first" / "attempts.json")
        archive("retry", eligible(first))
    elif sys.argv[1:] == ["package"]:
        package()
    else:
        sys.exit("Expected first, retry or package")
