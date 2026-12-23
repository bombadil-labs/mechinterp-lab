"""Freeze M014 NDIF attempt ledgers and assemble the public, CPU-replayable bundle."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import isclose
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_underdog_circuit_scan as scan
from scripts.archetype_hunt import underdog_circuit_metrics as metrics

HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m014_underdog_circuit"
M013_OUT = ROOT / "research/archetype-hunt/results/m013_underdog_scan"
BASE = "78bb632cf9c5dcb597651a378c8bfb62a3969156"
MODELS = scan.PRESETS["m014_core"]
OPTIONS = dict(preset="m014_core", seed=42, timeout=2400, skip_cold=True, batch_size=24)
COST = dict(ndif_usd=0, colab_cu=0, local_weight_downloads=0, outreach=0, max_concurrent_ndif_clients=1)
STUDY_ARTIFACTS = ("README.md", "report.md", "package_results.py", "tables.py", "verify.py", "test_audit.py")
STATUS = {"complete", "partial", "timeout", "failed", "skipped"}
STAGE1_REFIT_FULL_DEPTH = {
    ("is_underdog_triumph", "ridge", "v_triumph_q"),
    ("is_underdog_triumph", "ridge", "v_triumph_q_orth"),
}

ERROR_RULES = (
    ("h36", "h36 reachability guard failed"),
    ("zero-hook integrity", "zero-hook integrity failed"),
    ("batch equivalence", "batch equivalence failed"),
    ("deployment token ids or offsets differ", "tokenizer equivalence failed"),
    ("deployment chat template differs", "tokenizer equivalence failed"),
    ("wrong remote encoding shape", "tokenizer equivalence failed"),
    ("out of memory", "remote out of memory"),
    ("outofmemoryerror", "remote out of memory"),
    ("no gpu nodes available", "remote deployment unavailable"),
    ("could not deploy", "remote deployment unavailable"),
    ("fingerprint", "fingerprint validation failed"),
    ("timeout", "remote timeout"),
    ("429", "remote rate limit"),
    ("missing cached", "missing validated shard"),
    ("unauthorized", "remote authentication failed"),
    ("forbidden", "remote authorization failed"),
    ("remoteerror", "remote execution error"),
    ("connect", "remote connection error"),
)
GENERIC_ERROR = "scanner or remote error"
ERROR_LITERAL = re.compile(r"Exceeded 2400(?:\.0)?s model deadline|Worker exited with code -?\d+")
NON_RETRYABLE_ERRORS = {
    "h36 reachability guard failed",
    "zero-hook integrity failed",
    "batch equivalence failed",
    "tokenizer equivalence failed",
    "fingerprint validation failed",
}
RETRYABLE_ERRORS = {
    "remote timeout",
    "remote out of memory",
    "remote deployment unavailable",
    "remote execution error",
    "remote connection error",
    "remote rate limit",
}

PINNED = [
    scan.m013.BATTERY.relative_to(ROOT).as_posix(),
    *(f"scripts/archetype_hunt/{name}.py" for name in (
        "ndif_underdog_circuit_scan", "underdog_circuit_metrics",
        "ndif_underdog_scan", "underdog_metrics",
        "ndif_reasoning_binding_scan", "reasoning_binding_metrics",
        "ndif_principled_binding_scan", "principled_binding_metrics",
        "ndif_principled_betrayal_scan", "principled_betrayal_metrics",
        "ndif_betrayer_2x2_scan", "betrayer_2x2_metrics",
        "ndif_betrayer_scan", "betrayer_metrics",
    )),
    "scripts/narrative/ndif_frontier_common.py",
    "scripts/narrative/ndif_thinking_wiring.py",
    "src/lsx/ndif.py",
]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        path.write_text(data + "\n", encoding="utf-8")
    else:
        scan._write_json(path, value)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_time(path):
    seconds, nanoseconds = divmod(Path(path).stat().st_mtime_ns, 10**9)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{nanoseconds:09d}Z"


def slug(repo):
    return scan.m006._slug(repo)


def sanitize(error):
    if ERROR_LITERAL.fullmatch(error):
        return error
    if re.search(r"\boom\b", error, flags=re.IGNORECASE):
        return "remote out of memory"
    lowered = error.lower()
    return next((label for pattern, label in ERROR_RULES if pattern in lowered), GENERIC_ERROR)


def same(actual, expected, key="value"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), (key, actual, expected)
        for field in expected:
            same(actual[field], expected[field], f"{key}.{field}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), (key, len(actual), len(expected))
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{key}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        assert type(actual) in (float, int) and isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10), (
            key, actual, expected)
    else:
        assert type(actual) == type(expected) and actual == expected, (key, actual, expected)


def without_direction_hashes(value):
    if isinstance(value, dict):
        return {k: without_direction_hashes(v) for k, v in value.items() if k != "sha256"}
    if isinstance(value, list):
        return [without_direction_hashes(v) for v in value]
    return value


def validated_shard_count(attempt):
    s1 = len(attempt.get("stage1_shards", {}).get("shards", []))
    s2 = sum(len(arm.get("shards", [])) for arm in attempt.get("stage2_shards", {}).get("arms", {}).values())
    return s1 + s2


def retryable(attempt):
    """Eligible ONLY on timeout or transient remote error AFTER >=1 validated shard."""
    if attempt.get("status") not in {"timeout", "failed", "partial"}:
        return False
    if validated_shard_count(attempt) < 1:
        return False
    errors = set(attempt.get("errors", {}).values())
    if errors & NON_RETRYABLE_ERRORS:
        return False
    if attempt["status"] == "timeout":
        return True
    return any(err in RETRYABLE_ERRORS or ERROR_LITERAL.fullmatch(err) for err in errors)


def archive_manifest(path, archive, repo, checkpoint):
    target = archive / "validated_manifests" / slug(repo) / checkpoint / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(path.read_bytes())
    return target


def _stage1_prefix(root, identity, config, stage1_id, cutoff, started):
    size = config["batch_size"]
    directory = root / scan.STAGE1 / stage1_id
    n_total = len(config["ids"])
    expected_starts = list(range(0, n_total, size))
    expected_paths = [directory / f"{start:05d}.npz" for start in expected_starts]
    available = [p for p in expected_paths if p.is_file() and utc_time(p) <= cutoff]
    if available != expected_paths[:len(available)]:
        raise ValueError(f"Noncontiguous validated Stage 1 prefix in {directory}")
    shards = []
    chunks = []
    layers = identity["layers"]
    for start, path in zip(expected_starts, available):
        rows = list(range(start, min(start + size, n_total)))
        data = scan._scan_shard(None, path, identity, config, rows, layers=layers)
        chunks.append(data)
        shards.append(dict(file=path.name, sha256=sha(path), written_utc=utc_time(path),
                           rows=[rows[0], rows[-1] + 1]))
    n_rows = sum(len(c["log_z"]) for c in chunks)
    entry = dict(
        fingerprint=stage1_id,
        expected_batches=len(expected_starts),
        batch_size=size,
        keys=config["keys"][:n_rows],
        candidates=list(zip(scan.ANSWERS, config["candidates"])),
        shards=shards,
        preexisting_shards=sum(s["written_utc"] < started for s in shards),
    )
    singleton = directory / "singleton.npz"
    if available and singleton.is_file() and utc_time(singleton) <= cutoff:
        rows0 = list(range(0, min(size, n_total)))
        j = min(range(len(rows0)), key=lambda i: len(config["ids"][rows0[i]]))
        single = scan._scan_shard(None, singleton, identity, config, [rows0[j]], layers=layers)
        check = scan._equivalence(chunks[0], single, j, residual=True)
        entry["singleton_shard"] = dict(file=singleton.name, sha256=sha(singleton), written_utc=utc_time(singleton),
                                        row_index=rows0[j])
        entry["equivalence"] = check
    arrays = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]} if chunks else None
    return entry, arrays


def _stage2_prefix(root, identity, config, stage1_id, battery, stage1_arrays, cutoff, started, archive, repo, checkpoint):
    stage2_id = scan._hash([stage1_id, OPTIONS["seed"]])
    stage2_root = root / scan.STAGE2 / stage2_id
    spec_path = stage2_root / "patch_spec.json"
    vec_path = stage2_root / "patch_vectors.npz"
    if not spec_path.is_file() or utc_time(spec_path) > cutoff:
        return None, None, None
    discovery, domains = metrics.m013._split(battery)
    shape = (len(domains), 4, 3)
    states = stage1_arrays["residual"].reshape(*shape, len(identity["layers"]), identity["width"])
    spec, vectors = scan._frozen_patch(stage2_root, stage1_id, states[discovery], domains[discovery],
                                       identity["layers"], OPTIONS["seed"], replay=True)
    archived_spec = archive_manifest(spec_path, archive, repo, checkpoint)
    sealed_rows = np.arange(len(config["ids"])).reshape(shape)[~discovery].ravel()
    size = config["batch_size"]
    layer = spec["L_patch"]
    shift = spec["directions"]["triumph_q"]["delta_norm"]

    ledger = dict(
        stage2_id=stage2_id,
        patch_spec_sha256=sha(archived_spec),
        patch_vectors_sha256=sha(vec_path),
        spec_sha256=spec["spec_sha256"],
        guards={},
        arms={},
    )
    checks = {}
    ordered = sorted(sealed_rows.tolist(), key=lambda i: len(config["ids"][i]))
    guard_rows = [ordered[i] for i in np.linspace(0, len(ordered) - 1, 4, dtype=int)]
    h36_base_path = stage2_root / "h36_baseline.npz"
    h36_patch_path = stage2_root / "h36_patched.npz"
    if h36_base_path.is_file() and h36_patch_path.is_file() and utc_time(h36_patch_path) <= cutoff:
        before = scan._scan_shard(None, h36_base_path, identity, config, guard_rows, layers=(layer,))
        patch_arr = np.tile(vectors["triumph_q"] * shift, (len(guard_rows), 1))
        after = scan._scan_shard(None, h36_patch_path, identity, config, guard_rows,
                                 layer=layer, vectors=patch_arr, reachability=True)
        checks["reachability"] = scan.assert_patch_reaches_batch(
            {k: before[k] for k in ("logits", "residual")},
            {k: after[k] for k in ("logits", "residual")}, batch_size=len(guard_rows))
        ledger["guards"]["h36_baseline"] = dict(file=h36_base_path.name, sha256=sha(h36_base_path),
                                                written_utc=utc_time(h36_base_path))
        ledger["guards"]["h36_patched"] = dict(file=h36_patch_path.name, sha256=sha(h36_patch_path),
                                               written_utc=utc_time(h36_patch_path))

    no_patch_logits = stage1_arrays["logits"][sealed_rows]
    base_margins = scan._margins({"logits": no_patch_logits}).reshape(-1, 4, 3)
    zero_path = stage2_root / "zero_hook.npz"
    zero_margins = None
    if zero_path.is_file() and utc_time(zero_path) <= cutoff:
        zero_rows = sealed_rows[:size].tolist()
        zero = scan._scan_shard(None, zero_path, identity, config, zero_rows, layer=layer,
                                vectors=np.zeros((len(zero_rows), identity["width"])))
        zero_margins = scan._margins(zero)
        integrity = metrics.hook_integrity(base_margins.ravel()[:len(zero_rows)], zero_margins)
        integrity["max_abs_candidate_logit_diff"] = float(np.max(np.abs(
            no_patch_logits[:len(zero_rows)].astype(float) - zero["logits"].astype(float))))
        checks["zero_hook"] = integrity
        ledger["guards"]["zero_hook"] = dict(file=zero_path.name, sha256=sha(zero_path),
                                             written_utc=utc_time(zero_path))

    arm_margins = {}
    complete_arms = True
    for name, (indices, polarity) in scan._sealed_schedule(sealed_rows).items():
        vector_name = "v_yes_ctrl" if name == "yes_ctrl" else name
        amplitude = spec["directions"][vector_name]["delta_norm"]
        patch_layer = spec["L_max"] if name == "pass_through" else layer
        expected_starts = list(range(0, indices.size, size))
        expected_paths = [stage2_root / name / f"{start:05d}.npz" for start in expected_starts]
        available = [p for p in expected_paths if p.is_file() and utc_time(p) <= cutoff]
        if available != expected_paths[:len(available)]:
            raise ValueError(f"Noncontiguous validated Stage 2 arm {name}")
        arm_shards = []
        pieces = []
        for start, path in zip(expected_starts, available):
            rows = indices.ravel()[start:start + size].tolist()
            patch_arr = polarity.ravel()[start:start + size, None] * amplitude * vectors[vector_name]
            batch = scan._scan_shard(None, path, identity, config, rows, layer=patch_layer, vectors=patch_arr)
            if name == "triumph_q" and start == 0:
                singleton = stage2_root / name / "singleton.npz"
                if singleton.is_file() and utc_time(singleton) <= cutoff:
                    j = min(range(len(rows)), key=lambda i: len(config["ids"][rows[i]]))
                    single = scan._scan_shard(None, singleton, identity, config,
                                              [rows[j]], layer=patch_layer, vectors=patch_arr[j:j + 1])
                    checks["shortest_singleton"] = scan._equivalence(batch, single, j)
                    ledger["guards"]["triumph_q_singleton"] = dict(
                        file="triumph_q/singleton.npz", sha256=sha(singleton), written_utc=utc_time(singleton))
            pieces.append(scan._margins(batch))
            arm_shards.append(dict(file=f"{name}/{path.name}", sha256=sha(path), written_utc=utc_time(path)))
        ledger["arms"][name] = dict(
            expected_batches=len(expected_starts),
            patch_layer=int(patch_layer),
            shards=arm_shards,
            preexisting_shards=sum(s["written_utc"] < started for s in arm_shards),
        )
        if len(available) == len(expected_starts):
            arm_margins[name] = np.concatenate(pieces).reshape(indices.shape)
        else:
            complete_arms = False

    margins = None
    if complete_arms and zero_margins is not None and len(checks) == 3:
        margins = dict(
            no_patch=base_margins,
            zero_hook=zero_margins,
            yes_ctrl=arm_margins["yes_ctrl"],
            triumph_suppress_uw=arm_margins["triumph_q"][:, :1],
            triumph_inject_non_uw=arm_margins["triumph_q"][:, 1:],
            status_inject_fw_fl=arm_margins["status_t"],
            outcome_inject_ul_fl=arm_margins["outcome_t"],
            **{name: arm_margins[name] for name in metrics.CONTROLS},
        )
    return ledger, margins, checks


def collect_stage1_replay(states, layers, battery, seed):
    """Capture compact offline-replayable scalar evidence for Stage 1 question probes."""
    evidence = dict(scores=[], selections=[], refit_nulls=[])
    orig_stats = metrics._stats
    orig_auc = metrics.m013._pair_auc
    orig_choose = metrics._choose
    ctx = dict(q=None, est=None, d=None, site_idx=-1)

    def cap_choose(curve, depths):
        chosen = orig_choose(curve, depths)
        ctx["site_idx"] += 1
        # Record selection array for peak (site_idx == len(layers)) and layer0_floor (site_idx == 0)
        # plus full depth curve for primary triumph ridge probes.
        if ctx["site_idx"] in (0, len(layers)) or (ctx["q"], ctx["est"], ctx["d"]) in STAGE1_REFIT_FULL_DEPTH:
            evidence["selections"].append(dict(
                question=ctx["q"], estimator=ctx["est"], direction=ctx["d"],
                site_idx=ctx["site_idx"], chosen=chosen.tolist(),
            ))
        return chosen

    def cap_stats(delta, refits, flip):
        keep_refit = (ctx["site_idx"] in (0, len(layers))
                      or (ctx["q"], ctx["est"], ctx["d"]) in STAGE1_REFIT_FULL_DEPTH)
        if keep_refit:
            evidence["refit_nulls"].append(dict(
                question=ctx["q"], estimator=ctx["est"], direction=ctx["d"],
                site_idx=ctx["site_idx"],
                refit_means=refits.mean(axis=0).tolist(),
                refit_scaled=metrics._paired_scale(refits).tolist(),
            ))
        return orig_stats(delta, refits, flip)

    def cap_auc(scores, key):
        evidence["scores"].append(dict(
            question=ctx["q"], estimator=ctx["est"], direction=ctx["d"],
            site_idx=ctx["site_idx"], target=key, cells=scores.tolist(),
        ))
        return orig_auc(scores, key)

    discovery, domains = metrics.m013._split(battery)
    data = metrics.m013._check_array(states, (len(domains), 4, 3, len(layers), states.shape[-1]), "question states")
    controls = data[discovery, :, :metrics.TRIUMPH]
    report = {}
    with (patch.object(metrics, "_choose", cap_choose),
          patch.object(metrics, "_stats", cap_stats),
          patch.object(metrics.m013, "_pair_auc", cap_auc)):
        for q, question in enumerate(metrics.QUESTIONS):
            report[question] = {}
            for estimator in ("ridge", "mean_diff"):
                report[question][estimator] = {}
                for direction in metrics.TARGETS:
                    ctx.update(q=question, est=estimator, d=direction, site_idx=-1)
                    report[question][estimator][direction] = metrics.probe_question_direction(
                        data[discovery, :, q], data[~discovery, :, q], domains[discovery], layers,
                        direction, ridge=(estimator == "ridge"), motor_controls=controls,
                        seed=seed, draws=metrics.DRAWS)
    primary = report[metrics.QUESTIONS[metrics.TRIUMPH]]["ridge"]["v_triumph_q"]
    observational = dict(
        questions=report,
        observational_conjunction_emerges=bool(
            primary["peak"]["underdog_triumph_conjunctive_pass"]
            and not primary["layer0_floor"]["underdog_triumph_conjunctive_pass"]),
    )
    return observational, evidence


def freeze_attempt(cache, repo, archive, battery):
    _, digest = scan.m013.load_battery()
    source_report = archive / (slug(repo) + ".json")
    raw = read(source_report)
    assert raw["model_id"] == repo
    if raw["status"] != "skipped" or "battery_sha256" in raw:
        assert raw["battery_sha256"] == digest
    assert raw["status"] in STATUS and not raw.get("analyze_only")
    if "seed" in raw:
        assert raw["seed"] == OPTIONS["seed"]
    root = cache / slug(repo)
    started = (archive / "started_at").read_text().strip()
    ended = utc_time(source_report)
    attempt = dict(
        model_id=repo,
        status=raw["status"],
        ndif_deployment_level=raw.get("ndif_deployment_level"),
        finished_at=ended,
        scanner_report_sha256=sha(source_report),
        jobs_submitted_at_last_snapshot=raw.get("jobs_submitted"),
        errors={},
    )
    if "error" in raw:
        attempt["errors"]["error"] = sanitize(raw["error"])
    checkpoint = raw.get("checkpoint_id")
    if checkpoint is None and raw["status"] in {"timeout", "failed"}:
        candidates = [p.parent.name for p in root.glob("*/identity.json") if started <= utc_time(p) <= ended]
        if len(candidates) == 1:
            checkpoint = candidates[0]
    if checkpoint is None:
        return attempt
    ckpt_dir = root / checkpoint
    identity_path = ckpt_dir / "identity.json"
    identity = read(identity_path)
    if scan._hash(identity) != checkpoint or identity["model_id"] != repo:
        raise ValueError(f"Invalid checkpoint for {repo}")
    archived_identity = archive_manifest(identity_path, archive, repo, checkpoint)
    attempt.update(checkpoint_id=checkpoint, identity=identity, identity_sha256=sha(archived_identity))

    specs = scan.m013.prompt_plans(battery)[scan.m013.BEHAVIOR]
    s1_manifest = ckpt_dir / f"{scan.STAGE1}-{OPTIONS['batch_size']}.json"
    if not s1_manifest.is_file() or utc_time(s1_manifest) > ended:
        return attempt
    config, stage1_id = scan._stage1_manifest(None, checkpoint, specs, battery, OPTIONS["batch_size"], s1_manifest)
    archived_s1 = archive_manifest(s1_manifest, archive, repo, checkpoint)
    s1_ledger, s1_arrays = _stage1_prefix(ckpt_dir, identity, config, stage1_id, ended, started)
    s1_ledger["manifest_sha256"] = sha(archived_s1)
    attempt["stage1_shards"] = s1_ledger

    if s1_arrays is not None and len(s1_ledger["shards"]) == s1_ledger["expected_batches"]:
        s2_ledger, _, _ = _stage2_prefix(ckpt_dir, identity, config, stage1_id, battery,
                                         s1_arrays, ended, started, archive, repo, checkpoint)
        if s2_ledger is not None:
            attempt["stage2_shards"] = s2_ledger
    return attempt


def freeze(cache, round_number, battery):
    _, digest = scan.m013.load_battery()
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
    assert source["battery_sha256"] == digest
    attempts = [freeze_attempt(cache, repo, archive, battery) for repo in roster]
    assert [a["status"] for a in attempts] == [r["status"] for r in source["models"]]
    ledger = dict(
        round=round_number,
        started_at=(archive / "started_at").read_text().strip(),
        finished_at=(archive / "finished_at").read_text().strip(),
        scanner_exit_code=int((archive / "exit_code").read_text()),
        scanner_summary_sha256=sha(raw_summary),
        scanner_log_sha256=sha(archive / "scanner.log"),
        roster=roster,
        attempts=attempts,
    )
    write(checkpoint, ledger)
    return ledger


def package_attempt(cache, attempt, round_number, battery):
    repo = attempt["model_id"]
    archive = cache / f"round{round_number}"
    report_path = archive / f"{slug(repo)}.json"
    assert sha(report_path) == attempt["scanner_report_sha256"]
    raw_report = read(report_path)
    result = {**attempt, "round": round_number}
    if "checkpoint_id" not in attempt or "stage1_shards" not in attempt:
        return result
    ckpt = attempt["checkpoint_id"]
    ckpt_dir = cache / slug(repo) / ckpt
    manifests = archive / "validated_manifests" / slug(repo) / ckpt
    assert sha(manifests / "identity.json") == attempt["identity_sha256"]
    s1_manifest = manifests / f"{scan.STAGE1}-{OPTIONS['batch_size']}.json"
    assert sha(s1_manifest) == attempt["stage1_shards"]["manifest_sha256"]
    specs = scan.m013.prompt_plans(battery)[scan.m013.BEHAVIOR]
    config, stage1_id = scan._stage1_manifest(None, ckpt, specs, battery, OPTIONS["batch_size"], s1_manifest)
    started = (archive / "started_at").read_text().strip()
    rebuilt_s1, s1_arrays = _stage1_prefix(ckpt_dir, attempt["identity"], config, stage1_id,
                                           attempt["finished_at"], started)
    rebuilt_s1["manifest_sha256"] = attempt["stage1_shards"]["manifest_sha256"]
    same(rebuilt_s1, attempt["stage1_shards"], f"{repo}/stage1_shards")
    if s1_arrays is not None:
        result["stage1_shards"] = {
            **rebuilt_s1,
            "logit_inputs": {k: s1_arrays[k].tolist() for k in ("logits", "log_z")},
        }

    s1_complete = s1_arrays is not None and len(rebuilt_s1["shards"]) == rebuilt_s1["expected_batches"]
    if s1_complete:
        discovery, domains = metrics.m013._split(battery)
        shape = (len(domains), 4, 3)
        states = s1_arrays["residual"].reshape(*shape, len(attempt["identity"]["layers"]),
                                               attempt["identity"]["width"])
        observational, s1_replay = collect_stage1_replay(states, attempt["identity"]["layers"],
                                                         battery, OPTIONS["seed"])
        if scan.STAGE1 in raw_report:
            raw_s1 = raw_report[scan.STAGE1]
            same(without_direction_hashes(observational["questions"]),
                 without_direction_hashes(raw_s1["questions"]), f"{repo}/stage1_questions")
            assert observational["observational_conjunction_emerges"] == raw_s1["observational_conjunction_emerges"]
            result[scan.STAGE1] = raw_s1
            result["direction_hash_origin"] = "scanner"
        else:
            result[scan.STAGE1] = dict(
                fingerprint=stage1_id,
                prompt_text_sha256=config["prompt_text_sha256"],
                prompts=len(specs),
                shortest_singleton=rebuilt_s1["equivalence"],
                **observational,
            )
            result["direction_hash_origin"] = "offline_replay"
        result["stage1_replay_inputs"] = s1_replay
        result["verdict"] = dict(
            observational_conjunction_emerges=result[scan.STAGE1]["observational_conjunction_emerges"])

        if "stage2_shards" in attempt:
            rebuilt_s2, margins, checks = _stage2_prefix(
                ckpt_dir, attempt["identity"], config, stage1_id, battery,
                s1_arrays, attempt["finished_at"], started, archive, repo, ckpt)
            same(rebuilt_s2, attempt["stage2_shards"], f"{repo}/stage2_shards")
            if margins is not None:
                scoring = metrics.score_causal_interventions(
                    margins, domains=domains[~discovery], seed=OPTIONS["seed"],
                    observational_conjunction_emerges=result[scan.STAGE1]["observational_conjunction_emerges"])
                if scan.STAGE2 in raw_report and raw_report[scan.STAGE2].get("status") == "complete":
                    same(scoring, raw_report[scan.STAGE2]["scoring"], f"{repo}/stage2_scoring")
                    same(checks, raw_report[scan.STAGE2]["checks"], f"{repo}/stage2_checks")
                    result[scan.STAGE2] = raw_report[scan.STAGE2]
                else:
                    spec, _ = scan._frozen_patch(
                        ckpt_dir / scan.STAGE2 / rebuilt_s2["stage2_id"], stage1_id,
                        states[discovery], domains[discovery], attempt["identity"]["layers"],
                        OPTIONS["seed"], replay=True)
                    result[scan.STAGE2] = dict(patch_spec=spec, checks=checks, scoring=scoring, status="complete")
                result["stage2_margin_inputs"] = {k: np.asarray(v, dtype=float).tolist() for k, v in margins.items()}
                result["verdict"] = result[scan.STAGE2]["scoring"]["verdict"]
            else:
                spec, _ = scan._frozen_patch(
                    ckpt_dir / scan.STAGE2 / rebuilt_s2["stage2_id"], stage1_id,
                    states[discovery], domains[discovery], attempt["identity"]["layers"],
                    OPTIONS["seed"], replay=True)
                result[scan.STAGE2] = dict(patch_spec=spec, checks=checks, status="failed")
    return result


def package(cache, out, battery):
    _, digest = scan.m013.load_battery()
    ledgers = [read(cache / "round1/validated_prefixes.json")]
    if (cache / "round2/validated_prefixes.json").is_file():
        ledgers.append(read(cache / "round2/validated_prefixes.json"))
    runs = [{k: v for k, v in ledger.items() if k != "attempts"} for ledger in ledgers]
    prereg_record = read(cache / "preregistration.json")
    dry_dir = cache / "dry-run"
    dry_path = dry_dir / "dry-run.log"
    dry_run = next(json.loads(line) for line in dry_path.read_text().splitlines() if line.startswith("{"))
    index = dict(
        study_id="M014",
        base_commit=BASE,
        battery_sha256=digest,
        options=OPTIONS,
        cost=COST,
        preregistration_sha256=prereg_record["preregistration_sha256"],
        preregistration_recorded_at=prereg_record["recorded_at_utc"],
        dry_run={
            **dry_run,
            "started_at": (dry_dir / "started_at").read_text().strip(),
            "finished_at": (dry_dir / "finished_at").read_text().strip(),
            "exit_code": int((dry_dir / "exit_code").read_text()),
            "log_sha256": sha(dry_path),
        },
        sha256={p: sha(ROOT / p) for p in PINNED},
        invocations=runs,
        models=[],
    )
    for repo in MODELS:
        attempts = [package_attempt(cache, attempt, ledger["round"], battery)
                    for ledger in ledgers for attempt in ledger["attempts"] if attempt["model_id"] == repo]
        filename = slug(repo) + ".json"
        write(out / filename, dict(model_id=repo, battery_sha256=digest, attempts=attempts), compact=True)
        index["models"].append(dict(
            model_id=repo, filename=filename, sha256=sha(out / filename),
            statuses=[a["status"] for a in attempts],
        ))
        print(repo, index["models"][-1]["statuses"], flush=True)
    (out / "scale_summary.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def pin_manifest():
    path = HERE / "tasks.json"
    manifest = read(path)
    public = (OUT / "scale_summary.json").relative_to(ROOT).as_posix()
    study = [f"studies/M014/{f}" for f in STUDY_ARTIFACTS]
    for i, task in enumerate(manifest["tasks"]):
        artifacts = [*PINNED, public] if i == 0 else [public, *study]
        task["evidence_pin"] = dict(
            base_commit=BASE,
            artifacts=artifacts,
            sha256={file: sha(ROOT / file) for file in artifacts},
        )
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-first", "freeze-retry", "package", "pin-manifest"))
    parser.add_argument("--cache", type=Path, default=scan.CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    battery, _ = scan.m013.load_battery()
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
