"""Freeze NDIF attempt ledgers and assemble the public, CPU-replayable M013 bundle."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import ndif_underdog_scan as scan
import probe_replay as probes

HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m013_underdog_scan"
BASE = "bd1e3e8e613812e49e9776851b1e0f98b76d0162"
MODELS = scan.PRESETS["m013_core"]
OPTIONS = dict(preset="m013_core", seed=42, timeout=1500, skip_cold=True, batch_size=16, logit_batch_size=24)
COST = dict(ndif_usd=0, colab_cu=0, local_weight_downloads=0, outreach=0, max_concurrent_ndif_clients=1)
EXPLORATORY_CONTROLS = [
    "L1/underdog_vs_collapse_exploratory",
    "L1/underdog_vs_all_controls",
    "L2_bare_name_prompt/underdog_triumph_vs_favorite_collapse",
    "L2_bare_name_prompt/underdog_triumph_vs_all_controls",
]
STUDY_ARTIFACTS = ("README.md", "report.md", "package_results.py", "probe_replay.py",
                   "tables.py", "verify.py", "test_audit.py")
STATUS = {"complete", "partial", "timeout", "failed", "skipped"}
ERROR_RULES = (
    ("batch equivalence", "batch equivalence failed"),
    ("deployment token ids or offsets differ", "tokenizer equivalence failed"),
    ("deployment chat template differs", "tokenizer equivalence failed"),
    ("wrong remote encoding shape", "tokenizer equivalence failed"),
    ("act-vocabulary ids differ", "tokenizer equivalence failed"),
    ("out of memory", "remote out of memory"),
    ("outofmemoryerror", "remote out of memory"),
    ("non-single-token", "candidate token validation failed"),
    ("single-token", "candidate token validation failed"),
    ("continuation", "candidate token validation failed"),
    ("template", "chat template validation failed"),
    ("fingerprint", "fingerprint validation failed"),
    ("timeout", "remote timeout"),
    ("429", "remote rate limit"),
    ("missing cached", "missing validated shard"),
    ("unauthorized", "remote authentication failed"),
    ("forbidden", "remote authorization failed"),
    ("remoteerror", "remote execution error"),
    ("connect", "remote connection error"),
    ("gated repo", "model metadata access failed"),
)
GENERIC_ERROR = "scanner or remote error"
ERROR_LITERAL = re.compile(r"Exceeded 1500(?:\.0)?s model deadline|Worker exited with code -?\d+")
CHECK_KEYS = {"checked", "shortest_item_idx", "max_abs_logprob_diff", "max_abs_log_odds_diff", "min_cos"}
PINNED = [
    scan.BATTERY.relative_to(ROOT).as_posix(),
    *(f"scripts/archetype_hunt/{name}.py" for name in (
        "ndif_underdog_scan", "underdog_metrics", "ndif_reasoning_binding_scan",
        "reasoning_binding_metrics", "ndif_principled_binding_scan", "principled_binding_metrics",
        "ndif_principled_betrayal_scan", "principled_betrayal_metrics", "ndif_betrayer_2x2_scan",
        "betrayer_2x2_metrics", "ndif_betrayer_scan", "betrayer_metrics",
    )),
    "scripts/narrative/ndif_frontier_common.py",
    "scripts/narrative/ndif_thinking_wiring.py",
    "src/lsx/ndif.py",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        path.write_text(data + "\n", encoding="utf-8")
    else:
        scan._write_json(path, value)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_time(path):
    seconds, nanoseconds = divmod(path.stat().st_mtime_ns, 10**9)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{nanoseconds:09d}Z"


def slug(repo):
    return scan.m010.m006._slug(repo)


def size(source):
    return OPTIONS["logit_batch_size"] if source == scan.BEHAVIOR else OPTIONS["batch_size"]


def sanitize(error):
    if ERROR_LITERAL.fullmatch(error):
        return error
    if re.search(r"\boom\b", error, flags=re.IGNORECASE):
        return "remote out of memory"
    return next((label for pattern, label in ERROR_RULES if pattern in error.lower()), GENERIC_ERROR)


def failed_check(error):
    if "batch equivalence: " not in error:
        return None
    try:
        values = ast.literal_eval(error.split("batch equivalence: ", 1)[1])
    except (ValueError, SyntaxError):
        return None
    if isinstance(values, dict) and values.keys() <= CHECK_KEYS and all(
            type(v) in (int, float, bool) and np.isfinite(v) for v in values.values()):
        return values
    return None


def archive_manifest(path, archive, repo, checkpoint):
    target = archive / "validated_manifests" / slug(repo) / checkpoint / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(path.read_bytes())
    return target


def retryable(attempt):
    errors = set(attempt["errors"].values())
    return (
        not ({"batch equivalence failed", "tokenizer equivalence failed"} & errors)
        and (attempt["status"] in {"timeout", "partial"}
             or (attempt["status"] == "failed" and "remote out of memory" in errors))
        and any(p["shards"] for p in attempt["passes"].values())
    )


def prefix(root, source, config, fingerprint, cutoff):
    """Check the archived shard prefix with the frozen scanner's shape/equivalence gates."""
    plan = config["plan"]
    size_ = config["batch_size"]
    directory = root / "passes" / fingerprint
    expected = [directory / f"{i:05d}.npz" for i in range(0, len(plan["ids"]), size_)]
    available = [p for p in expected if p.is_file() and utc_time(p) <= cutoff]
    if available != expected[:len(available)]:
        raise ValueError(f"Noncontiguous validated {source} prefix")
    n = min(len(available) * size_, len(plan["ids"]))
    result = dict(
        fingerprint=fingerprint, expected_batches=len(expected), batch_size=size_,
        keys=plan["keys"][:n], candidates=config["ordered_candidates"],
        shards=[dict(file=p.name, sha256=sha(p), written_utc=utc_time(p),
                     input_sha256=scan._hash([plan[k][j:j+size_] for k in ("ids", "spans")]))
                for j, p in zip(range(0, n, size_), available)],
    )
    if not available:
        return result, None
    sliced = {**plan, **{k: plan[k][:n] for k in ("keys", "ids", "spans")}}
    arrays, check, _ = scan._extract(None, source, {**config, "plan": sliced}, directory)
    result["equivalence"] = check
    return result, arrays


def freeze_attempt(cache, repo, archive, plans):
    source_report = archive / (slug(repo) + ".json")
    raw = read(source_report)
    assert raw["model_id"] == repo and raw["battery_sha256"] == scan.BATTERY_SHA256
    assert raw["status"] in STATUS and not raw.get("analyze_only")
    if "seed" in raw:
        assert raw["seed"] == OPTIONS["seed"]
    root = cache / slug(repo)
    started = (archive / "started_at").read_text().strip()
    ended = utc_time(source_report)
    launch = raw.get("ndif_deployment_level")
    attempt = dict(model_id=repo, status=raw["status"], ndif_deployment_level=launch,
                   finished_at=ended, scanner_report_sha256=sha(source_report),
                   jobs_submitted_at_last_snapshot=raw.get("jobs_submitted"), errors={}, passes={})
    for field in ("error", "analysis_error"):
        if field in raw:
            attempt["errors"][field] = sanitize(raw[field])
    checkpoints = list(root.glob("*/identity.json"))
    checkpoint = raw.get("checkpoint_id")
    if checkpoint is None and raw["status"] == "timeout":
        candidates = [p.parent.name for p in checkpoints if started <= utc_time(p) <= ended]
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
    for source in scan.PASSES:
        raw_pass = raw.get("passes", {}).get(source, {})
        pass_path = root / checkpoint / f"{source}-{size(source)}.json"
        if "error" in raw_pass:
            attempt["errors"][source] = sanitize(raw_pass["error"])
        if not pass_path.is_file() or utc_time(pass_path) > ended:
            if raw_pass:
                attempt["passes"][source] = dict(scanner_status=raw_pass["status"], shards=[])
            continue
        config, fingerprint = scan._pass_config(None, source, plans[source], None, identity, size(source), pass_path)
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


def freeze(cache, round_number, battery):
    archive = cache / f"round{round_number}"
    checkpoint = archive / "validated_prefixes.json"
    if checkpoint.exists():
        return read(checkpoint)
    raw_summary = archive / "scale_summary.json"
    source = read(raw_summary)
    roster = [r["model_id"] for r in source["models"]]
    if round_number == 1:
        assert roster == MODELS
    else:
        first = read(cache / "round1/validated_prefixes.json")
        assert roster == [a["model_id"] for a in first["attempts"] if retryable(a)]
    assert source["battery_sha256"] == scan.BATTERY_SHA256
    attempts = [freeze_attempt(cache, repo, archive, scan.prompt_plans(battery)) for repo in roster]
    assert [a["status"] for a in attempts] == [r["status"] for r in source["models"]]
    ledger = dict(round=round_number, started_at=(archive / "started_at").read_text().strip(),
                  finished_at=(archive / "finished_at").read_text().strip(),
                  scanner_exit_code=int((archive / "exit_code").read_text()),
                  scanner_summary_sha256=sha(raw_summary), scanner_log_sha256=sha(archive / "run.log"),
                  roster=roster, attempts=attempts)
    write(checkpoint, ledger)
    return ledger


def replay_logits(source, inputs, battery):
    q = len(battery["level3_quadruplets"])
    cols = 2 if source == scan.BEHAVIOR else len(scan.metrics.act_words(battery))
    logits = probes.finite(inputs["logits"], (len(inputs["log_z"]), cols))
    log_z = probes.finite(inputs["log_z"], (len(logits),))
    assert np.all(logits <= log_z[:, None] + 1e-5)
    if source == scan.BEHAVIOR:
        return scan.metrics.score_underdog_behavior(logits.reshape(q, 4, 3, 2), log_z.reshape(q, 4, 3),
                                                   battery, seed=OPTIONS["seed"])
    result = scan.metrics.score_underdog_act_vocab(logits.reshape(q, 4, cols), log_z.reshape(q, 4),
                                                  battery, seed=OPTIONS["seed"])
    # All registered act tokens, including event-level upset. The four bucket shares
    # remain conditional on the four buckets and exclude upset in the frozen scorer.
    discovery, _ = scan.metrics._split(battery)
    logps = logits.reshape(q, 4, cols) - log_z.reshape(q, 4, 1)
    mass = np.exp(logps).sum(axis=-1)
    for split, mask in (("discovery", discovery), ("sealed", ~discovery)):
        result[split]["median_act_token_mass"] = float(np.median(mass[mask]))
    return result


def package_attempt(cache, attempt, round_number, battery):
    repo = attempt["model_id"]
    root = cache / slug(repo)
    archive = cache / f"round{round_number}"
    report_path = archive / f"{slug(repo)}.json"
    assert sha(report_path) == attempt["scanner_report_sha256"]
    raw_report = read(report_path)
    plans = scan.prompt_plans(battery)
    payloads = {}
    result = {**attempt, "round": round_number, "passes": {}}
    configs = None
    if "checkpoint_id" in attempt:
        configs = archive / "validated_manifests" / slug(repo) / attempt["checkpoint_id"]
        assert sha(configs / "identity.json") == attempt["identity_sha256"]
    for source, original in attempt["passes"].items():
        entry = result["passes"][source] = dict(original)
        if "fingerprint" not in entry:
            continue
        identity = attempt["identity"]
        manifest = configs / f"{source}-{size(source)}.json"
        assert sha(manifest) == entry["manifest_sha256"]
        config, fingerprint = scan._pass_config(None, source, plans[source], battery, identity, size(source), manifest)
        rebuilt, arrays = prefix(root, source, config, fingerprint, attempt["finished_at"])
        for field, value in rebuilt.items():
            probes.same(entry[field], value, f"{repo}/{source}/{field}")
        if arrays is None:
            continue
        if source != scan.ANCHORS:
            entry["logit_inputs"] = {k: arrays[k].tolist() for k in ("logits", "log_z")}
        if len(entry["shards"]) == entry["expected_batches"]:
            payloads[source] = arrays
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


def package(cache, out, battery):
    ledgers = [read(cache / "round1/validated_prefixes.json")]
    if (cache / "round2/validated_prefixes.json").is_file():
        ledgers.append(read(cache / "round2/validated_prefixes.json"))
    runs = [{k: v for k, v in ledger.items() if k != "attempts"} for ledger in ledgers]
    prereg = (cache / "preregistration.md").read_text()
    registered_rules = prereg.split("<!-- preregistration -->\n")[1].split("<!-- /preregistration -->")[0]
    dry_path = cache / "dry-run.log"
    dry_run = next(json.loads(line) for line in dry_path.read_text().splitlines() if line.startswith("{"))
    index = dict(study_id="M013", base_commit=BASE, battery_sha256=scan.BATTERY_SHA256,
                 options=OPTIONS, cost=COST, exploratory_controls=EXPLORATORY_CONTROLS,
                 preregistration_sha256=hashlib.sha256(registered_rules.encode()).hexdigest(),
                 preregistration_recorded_at=utc_time(cache / "preregistration.md"),
                 dry_run={**dry_run, "finished_at": utc_time(dry_path), "log_sha256": sha(dry_path)},
                 sha256={p: sha(ROOT / p) for p in PINNED}, invocations=runs, models=[])
    for repo in MODELS:
        attempts = [package_attempt(cache, attempt, ledger["round"], battery)
                    for ledger in ledgers for attempt in ledger["attempts"] if attempt["model_id"] == repo]
        filename = slug(repo) + ".json"
        write(out / filename, dict(model_id=repo, battery_sha256=scan.BATTERY_SHA256, attempts=attempts), compact=True)
        index["models"].append(dict(model_id=repo, filename=filename, sha256=sha(out / filename),
                                    statuses=[a["status"] for a in attempts]))
        print(repo, index["models"][-1]["statuses"], flush=True)
    (out / "scale_summary.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def pin_manifest():
    path = HERE / "tasks.json"
    manifest = read(path)
    public = (OUT / "scale_summary.json").relative_to(ROOT).as_posix()
    study = [f"studies/M013/{f}" for f in STUDY_ARTIFACTS]
    for i, task in enumerate(manifest["tasks"]):
        artifacts = [*PINNED, public] if i == 0 else [public, *study]
        task["evidence_pin"] = dict(base_commit=BASE, artifacts=artifacts,
                                    sha256={file: sha(ROOT / file) for file in artifacts})
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-first", "freeze-retry", "package", "pin-manifest"))
    parser.add_argument("--cache", type=Path, default=scan.CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    battery, _ = scan.load_battery()
    if args.action == "pin-manifest":
        pin_manifest()
    elif args.action == "package":
        package(args.cache, args.out, battery)
    else:
        ledger = freeze(args.cache, 1 if args.action == "freeze-first" else 2, battery)
        if args.action == "freeze-first":
            print("\n".join(a["model_id"] for a in ledger["attempts"] if retryable(a)))


if __name__ == "__main__":
    main()
