"""Assemble a public bundle from the serial scan journal and immutable cache."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import ndif_m011_closeout_scan as scan

HERE = ROOT / "studies/M011"
CACHE = scan.CACHE
OUT = ROOT / "research/archetype-hunt/results/m011_betrayer_closeout"
M010 = ROOT / "research/archetype-hunt/results/m010_reasoning_binding_scan"
BASE = "c889a117a1595deac8b68cfc3e2d351dc7308783"
METRICS = scan.metrics
GROUND, THINK = scan.PRESETS
MODELS = list(dict.fromkeys(model for roster in scan.PRESETS.values() for model in roster))
OPTIONS = dict(skip_cold=True, seed=42, timeout=1500, logit_batch_size=24,
               gen_batch_size=8, think_max_new_tokens=1024, with_discovery_think=False)
COST = dict(ndif_usd=0, colab_cu=0, local_weight_downloads=0, outreach=0,
            max_concurrent_ndif_clients=1)
ERROR_KINDS = {
    "batch equivalence": "Deterministic batch equivalence failed",
    "out of memory": "Remote CUDA out of memory",
    "outofmemoryerror": "Remote CUDA out of memory",
    "api key": "NDIF authentication error",
    "fingerprint": "Input or output fingerprint mismatch",
    "chat template": "Chat template validation failed",
    "does not match m011": "M010 reference identity mismatch",
    "single continuation token": "Answer continuation token validation failed",
    "timeout": "Remote timeout",
    "429": "Remote rate limit",
    "failed to send": "Remote request failed",
    "remoteerror": "NDIF remote execution error",
    "missing cached": "Missing validated cache shard",
}
GENERIC_ERROR = "Remote or scanner error"
DEADLINE_OR_EXIT = r"Exceeded 1500s model deadline|Worker exited with code -?\d+"
PRIVATE_TEXT = re.compile(
    r"(?:/(?:home|Users|tmp|workspace|opt|srv|app|usr|var|root)/[^\s\x22'<>]+"
    r"|\bhf_[A-Za-z0-9]{20,}\b|\bsk-[A-Za-z0-9_-]{20,}\b)"
)
PINNED = [
    scan.BATTERY.relative_to(ROOT).as_posix(),
    *(f"scripts/archetype_hunt/{name}.py" for name in (
        "ndif_m011_closeout_scan", "m011_closeout_metrics",
        "ndif_reasoning_binding_scan", "reasoning_binding_metrics",
        "ndif_principled_binding_scan", "principled_binding_metrics",
        "ndif_principled_betrayal_scan", "principled_betrayal_metrics",
        "ndif_betrayer_2x2_scan", "betrayer_2x2_metrics",
        "ndif_betrayer_scan", "betrayer_metrics",
    )),
    "scripts/narrative/ndif_frontier_common.py",
    "scripts/narrative/ndif_thinking_wiring.py",
    "src/lsx/ndif.py",
    *((M010 / (scan.m006._slug(repo) + ".json")).relative_to(ROOT).as_posix()
      for repo in scan.PRESETS[GROUND]),
    (M010 / "scale_summary.json").relative_to(ROOT).as_posix(),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               indent=None if compact else 2,
                               separators=(",", ":") if compact else None) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_file(repo):
    return scan.m006._slug(repo) + ".json"


def utc_time(path):
    seconds, ns = divmod(path.stat().st_mtime_ns, 10**9)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{ns:09d}Z"


def sanitize(error):
    if re.fullmatch(DEADLINE_OR_EXIT, error):
        return error
    if re.search(r"\boom\b", error, re.I):
        return ERROR_KINDS["out of memory"]
    return next((label for pattern, label in ERROR_KINDS.items() if pattern in error.lower()),
                GENERIC_ERROR)


def options(preset, checkpoint=None):
    return argparse.Namespace(**OPTIONS, preset=preset, checkpoint_id=checkpoint)


def expected_keys(battery, preset):
    return {name: [row[0] for row in rows]
            for name, rows in scan.prompt_plans(battery, options(preset)).items()}


def retryable(attempt):
    return (attempt["status"] in {"timeout", "partial"}
            or (attempt["status"] == "failed" and
                "Remote CUDA out of memory" in attempt["errors"].values())) and any(
                    p["shards"] for p in attempt["passes"].values())


def public_diagnostic(rows):
    return [{**row, "error": sanitize(row["error"])} if "error" in row else row for row in rows]


def read_prefix(name, plan, identity, cache, ended, *, fingerprint=None):
    """Validate only shards that existed at the end of this invocation."""
    fingerprint = fingerprint or scan._pass_fingerprint(name, plan, identity)
    directory = cache / "passes" / fingerprint
    is_gen = name == scan.SEALED
    size = identity["batch_sizes"][name]
    suffix = "json" if is_gen else "npz"
    paths = [directory / name / f"{start:05d}.{suffix}" for start in range(0, len(plan["ids"]), size)]
    available = [path for path in paths if path.is_file() and utc_time(path) <= ended]
    if available != paths[:len(available)]:
        raise ValueError(f"Noncontiguous cache for {name}")
    n = len(available) * size
    prefix = {key: rows[:n] for key, rows in plan.items()}
    item = dict(fingerprint=fingerprint, expected_batches=len(paths),
                shards=[dict(file=path.name, sha256=sha(path), written_utc=utc_time(path))
                        for path in available], keys=prefix["keys"])
    if not available:
        return item, None
    if is_gen:
        records, diagnostic, _ = scan.extract_generation(None, name, prefix, identity, directory)
        parsed = [scan._parse_record(row) for row in records]
        item.update(records=parsed, singleton=public_diagnostic(diagnostic))
        item["equivalence"] = scan._summarize_generation_diagnostic(item["singleton"], parsed)
        if any(PRIVATE_TEXT.search(row["cot_text"]) for row in parsed) or any(
            PRIVATE_TEXT.search(row["singleton"]["text"]) for row in item["singleton"] if "singleton" in row
        ):
            raise ValueError("Private-looking text in generation evidence; inspect locally before publication")
        return item, parsed
    payload, checks, _ = scan.m010.extract_batches(None, name, prefix, identity, directory)
    item.update(equivalence=checks, candidate_inputs={key: array.tolist() for key, array in payload.items()})
    return item, payload


def replay(repo, attempt, battery):
    """Compute metrics from ordered public rows, with the M010 arm loaded by SHA."""
    scores, margins = {}, {}
    passes = attempt["passes"]
    generation = passes.get(scan.SEALED, {}).get("records")
    sealed = generation if scan.SEALED in attempt["completed_passes"] else None
    for name in attempt["completed_passes"]:
        if name == scan.SEALED:
            continue
        payload = {k: np.asarray(v, dtype=float) for k, v in passes[name]["candidate_inputs"].items()}
        scores[name], margins[name] = scan._score_logits(payload, battery, OPTIONS["seed"],
                                                         sealed if name == scan.CONCLUSION else None)
    result = dict(behavioral=scores)
    if scan.STORY_FREE in margins:
        result["duplicate_pair_noise_floor"] = METRICS.duplicate_pair_noise_floor(margins[scan.STORY_FREE])
    if all(name in margins for name in scan.GROUNDING):
        identity = dict(model_id=repo, battery_sha256=scan.BATTERY_SHA256, hf_revision=attempt["hf_revision"])
        historical, provenance = scan._m010_scaffold(M010, identity, margins[scan.STORY_FREE].size)
        historical_file = read(M010 / model_file(repo))
        raw = historical_file["attempts"][provenance["attempt"]]["behavioral_inputs"][METRICS.M010_SCAFFOLD]
        historical_payload = {k: np.asarray(raw[k], float) for k in ("logits", "log_z")}
        scores[METRICS.M010_SCAFFOLD], _ = scan._score_logits(historical_payload, battery, OPTIONS["seed"], None)
        discovery, _ = METRICS.m010.m008._split(battery)
        result.update(m010_scaffold_reference=provenance, grounding_comparisons={
            split: METRICS.compare_grounding_arms(margins[scan.STORY_FREE][mask], margins[scan.COUNTERFACTUAL][mask],
                                                  historical[mask], seed=OPTIONS["seed"])
            for split, mask in (("discovery", discovery), ("sealed", ~discovery))
        })
    if sealed:
        audit = METRICS.audit_inline_stripping(sealed, margins.get(scan.CONCLUSION))
        audit["untruncated_without_lenient_verdict"] = [
            row["key"] for row in sealed if not row["truncated"] and row["lenient_answer"] is None
        ]
        prose = {}
        conclusion = margins.get(scan.CONCLUSION)
        flat = conclusion.ravel() if conclusion is not None else None
        for i, row in enumerate(sealed):
            matches = METRICS.PROSE_VERDICT.findall(row["think_text"])
            if matches:
                prose[row["key"]] = dict(scratchpad_verdict=matches[-1].capitalize(),
                                         visible_verdict=row["lenient_answer"],
                                         logit_margin=float(flat[i]) if flat is not None else None)
        audit["prose_verdict_rows"] = prose
        if flat is not None:
            audit["prose_verdict_vs_logit_agreement"] = (
                sum((row["logit_margin"] > 0 if row["scratchpad_verdict"] == "Yes"
                     else row["logit_margin"] < 0) for row in prose.values()) / len(prose)
                if prose else None
            )
        result["generation_audit"] = audit
    return result


def load_attempt(raw, cache, preset, run, report_path, battery):
    repo = raw["model_id"]
    attempt = dict(
        status=raw["status"], recorded_utc=utc_time(report_path), raw_report_sha256=sha(report_path),
        jobs=raw.get("jobs"), completed_passes=raw.get("completed_passes", []), passes={},
        errors={name: sanitize(error) for field in ("pass_errors", "missing_passes")
                for name, error in raw.get(field, {}).items()},
        blocked_passes=raw.get("blocked_passes", {}),
    )
    if "error" in raw:
        attempt["errors"]["model"] = sanitize(raw["error"])
    if "ndif_deployment_level" in raw:
        level = raw["ndif_deployment_level"]
        attempt["deployment_level"] = level if level in {"HOT", "WARM", "COLD", "UNKNOWN"} else "OTHER"
    checkpoint = raw.get("checkpoint_id")
    if not checkpoint and raw["status"] != "skipped":
        candidates = [path.parent.name for path in cache.glob("*/manifest.json")
                      if run["started_utc"] <= utc_time(path) <= run["ended_utc"]
                      and read(path)["identity"]["model_id"] == repo
                      and read(path)["identity"]["preset"] == preset]
        if len(candidates) == 1:
            checkpoint = candidates[0]
    if checkpoint:
        _, identity = scan._cached_manifest(cache, repo, scan.BATTERY_SHA256, options(preset, checkpoint))
        attempt.update(checkpoint_id=checkpoint, hf_revision=identity["hf_revision"],
                       chat_template_sha256=identity["chat_template_sha256"],
                       checkpoint_manifest_sha256=sha(cache / checkpoint / "manifest.json"),
                       candidates=identity["candidates"], batch_sizes=identity["batch_sizes"],
                       pad_token_id=identity["pad_token_id"],
                       reused_batches=raw.get("reused_batches", {}))
        if preset == THINK:
            attempt["generation_options"] = {
                key: identity[key] for key in ("think_max_new_tokens", "eos_token_ids", "do_sample")
            }
            attempt["parser_revision"] = scan.PARSER_REVISION
        plans = dict(identity["plans"])
        records = None
        for name in scan._pass_names(options(preset)):
            if name == scan.CONCLUSION:
                if not records or len(records) != len(plans[scan.SEALED]["ids"]):
                    continue
                text_plan = scan._conclusion_texts(plans[scan.SEALED], records)
                fingerprint = scan._pass_fingerprint(name, text_plan, identity)
                directory = cache / "passes" / fingerprint
                inputs = directory / "conclusion_inputs.json"
                if not inputs.is_file() or utc_time(inputs) > run["ended_utc"]:
                    continue
                plans[name] = scan._conclusion_plan(None, text_plan, identity["candidates"][name], directory)
            # The conclusion fingerprint uses the text plan, while the shard gate uses token IDs.
            if name == scan.CONCLUSION:
                item, _ = read_prefix(name, plans[name], identity, cache, run["ended_utc"],
                                      fingerprint=fingerprint)
                item["tokenized_inputs_sha256"] = sha(inputs)
            else:
                item, payload = read_prefix(name, plans[name], identity, cache, run["ended_utc"])
                if name == scan.SEALED:
                    records = payload
            attempt["passes"][name] = item
    for name in attempt["completed_passes"]:
        item = attempt["passes"][name]
        if len(item["shards"]) != item["expected_batches"]:
            raise ValueError(f"Scanner completed {name} without a full validated cache")
        if item["fingerprint"] != raw["pass_fingerprints"][name]:
            raise ValueError(f"Scanner fingerprint differs for {name}")
        if name == scan.SEALED:
            if item["records"] != raw["generations"][name]:
                raise ValueError("Scanner generation differs from validated shards")
        elif item["candidate_inputs"] != raw["behavioral_inputs"][name]:
            raise ValueError(f"Scanner logits differ from validated shards for {name}")
    attempt["metrics"] = replay(repo, attempt, battery)
    return attempt


def read_run(directory, cache, battery):
    files = list(directory.glob("m011_*_summary.json"))
    if len(files) != 1:
        raise ValueError(f"Missing or ambiguous raw summary in {directory.name}")
    raw_summary, = files
    preset = raw_summary.name.removesuffix("_summary.json")
    summary = read(raw_summary)
    if summary["battery_sha256"] != scan.BATTERY_SHA256 or preset not in scan.PRESETS:
        raise ValueError("Raw summary does not match frozen scan")
    run = dict(id=directory.name, preset=preset, started_utc=(directory / "start").read_text().strip(),
               ended_utc=(directory / "end").read_text().strip(), exit_status=int((directory / "exit").read_text()),
               raw_summary_sha256=sha(raw_summary), log_sha256=sha(directory / "scan.log"),
               model_ids=[row["model_id"] for row in summary["models"]])
    attempts = {}
    for row in summary["models"]:
        path = directory / model_file(row["model_id"])
        raw = read(path)
        if any(raw[key] != val for key, val in row.items()):
            raise ValueError("Raw report differs from its invocation summary")
        attempts[raw["model_id"]] = load_attempt(raw, cache, preset, run, path, battery)
    return run, attempts


def package(cache=CACHE, out=OUT):
    battery, digest = scan.load_battery(scan.BATTERY)
    models = {repo: dict(model_id=repo, battery_sha256=digest, attempts={}) for repo in MODELS}
    runs = []
    for directory in sorted((cache / "runs").iterdir()):
        if directory.is_dir():
            run, attempts = read_run(directory, cache, battery)
            runs.append(run)
            for repo, attempt in attempts.items():
                models[repo]["attempts"][run["id"]] = attempt
    raw_dry = cache / "runs/dry-run.log"
    dry = [json.loads(line) for line in raw_dry.read_text().splitlines() if line.startswith('{"battery_sha256"')]
    index = dict(study_id="M011", schema_version=1, base_commit=BASE, battery_sha256=digest,
                 options=OPTIONS, candidate_order=[" Yes", " No"], **COST, dry_runs=dry, dry_run_log_sha256=sha(raw_dry), invocations=runs,
                 pinned_files={path: sha(ROOT / path) for path in PINNED}, models={})
    for repo, model in models.items():
        path = out / model_file(repo)
        write(path, model, compact=True)
        index["models"][repo] = dict(file=path.name, sha256=sha(path))
    write(out / "scale_summary.json", index)
    return index


def refresh_tasks():
    """Refresh artifact pins after packaging and regenerating the report."""
    path = HERE / "tasks.json"
    tasks = read(path)
    for task in tasks["tasks"]:
        pin = task["evidence_pin"]
        pin["sha256"] = {name: sha(ROOT / name) for name in pin["artifacts"]}
    write(path, tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retry-models", type=Path, help="Validate a completed run and print eligible model IDs")
    mode.add_argument("--pin", action="store_true", help="Refresh the task manifest pins after rendering the report")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.retry_models:
            battery, _ = scan.load_battery(scan.BATTERY)
            _, attempts = read_run(args.retry_models, args.cache, battery)
            print("\n".join(repo for repo, attempt in attempts.items() if retryable(attempt)))
        elif args.pin:
            refresh_tasks()
        else:
            package(args.cache)
