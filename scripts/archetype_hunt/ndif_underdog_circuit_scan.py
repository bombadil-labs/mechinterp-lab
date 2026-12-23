"""M014 question-prompt extraction, frozen causal interventions and offline replay.

--dry-run and --analyze-only never open a remote session. Live extraction
uses the M013 meta-model session and free NDIF trace backend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_underdog_scan as m013
from scripts.archetype_hunt import underdog_circuit_metrics as metrics

PRESETS = {"m014_core": [
    "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3-14B",
]}
STAGE1 = "stage1_questions"
STAGE2 = "stage2_causal"
CACHE_REVISION = 2
CACHE = ROOT / "cache/archetype_hunt/m014"
QUESTIONS, ANSWER_PROMPT, ANSWERS = m013.QUESTIONS, m013.ANSWER_PROMPT, m013.ANSWERS
_hash, _write_json = m013._hash, m013._write_json
m006 = m013.m010.m006
MissingShard = m013.m010.MissingShard


def trace_batch(session, rows, layers, candidates, *, layer=None, vectors=None, reachability=False):
    """Trace rightmost prompt tokens, optionally adding an independent vector per row."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M014 patches require left-padded input")
    ids, mask, _ = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))
    cols = torch.tensor(candidates, dtype=torch.long)
    model, embed, blocks, lm_head = session.model, session.embed, session.blocks, session.lm_head
    cap = session.softcap
    v = None if vectors is None else torch.as_tensor(vectors, dtype=torch.float32)
    if v is not None and (layer is None or not 1 <= layer <= len(blocks)
                          or v.shape != (len(rows), session.d_model) or layers):
        raise ValueError("Expected a full-width patch per row and a valid decoder block")

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            if v is not None:
                o = blocks[layer - 1].output
                h = o if isinstance(o, torch.Tensor) else o[0]
                h[:, -1, :] = h[:, -1, :] + v.to(h.device, h.dtype)
                if reachability:
                    residual = h[:, -1, :].float().unsqueeze(1).cpu().save()
            if layers:
                samples = []
                for depth in layers:
                    o = embed.output if depth == 0 else blocks[depth - 1].output
                    h = o if isinstance(o, torch.Tensor) else o[0]
                    samples.append(h[:, -1, :].float().cpu())
                residual = torch.stack(samples, dim=1).save()
            final = lm_head.output[:, -1, :].float()
            if cap is not None:
                final = torch.tanh(final / cap) * cap
            logits = final.index_select(1, cols.to(final.device)).cpu().save()
            log_z = torch.logsumexp(final, dim=-1).cpu().save()
        return tracer

    response = session.run_trace(build)
    return {key: response[key].float().cpu().numpy() for key in ("residual", "logits", "log_z") if key in response}


def _margins(batch):
    logits = batch["logits"].astype(float)
    return logits[:, 0] - logits[:, 1]


def assert_patch_reaches_batch(before, after, *, batch_size, atol=1e-6):
    """Require downstream candidate logits to move for each patched row."""
    if batch_size < 2 or "logits" not in before or before.keys() != after.keys():
        raise ValueError("H36 requires matching batched baseline and patched logits")
    result = dict(rows=batch_size, atol=atol)
    for key in before:
        x, y = np.asarray(before[key], float), np.asarray(after[key], float)
        if (x.shape != y.shape or x.ndim < 2 or not x.size or x.shape[0] != batch_size
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError(f"H36 invalid batch shape or values for {key}")
        max_diff = np.abs(y - x).reshape(batch_size, -1).max(axis=1)
        moved = max_diff > atol
        if not moved.all():
            raise ValueError(f"H36 {key} unchanged on batch rows {np.flatnonzero(~moved).tolist()}")
        result[f"{key}_min_row_max_abs_diff"] = float(max_diff.min())
    return dict(result, rows_changed=batch_size)


def _array_hash(array):
    return _hash([array.dtype.str, list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()])


def _immutable_npz(path, **data):
    """Publish only complete shards. Another writer may win the same cache key."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        m006._atomic_npz(pending, **data)
        try:
            os.link(pending, path)
        except FileExistsError:
            pass


def _shard(path, fingerprint, expected, acquire):
    if not path.is_file():
        if acquire is None:
            raise MissingShard(f"Missing cached shard {path}")
        data = acquire()
        _validate(data, expected)
        _immutable_npz(path, fingerprint=fingerprint, output_sha256=_hash(
            {key: _array_hash(value) for key, value in data.items()}), **data)
    with np.load(path, allow_pickle=False) as shard:
        data = {key: shard[key] for key in shard.files if key not in {"fingerprint", "output_sha256"}}
        if (str(shard["fingerprint"]) != fingerprint or str(shard["output_sha256"]) !=
                _hash({key: _array_hash(value) for key, value in data.items()})):
            raise ValueError(f"Shard fingerprint mismatch in {path}")
    _validate(data, expected)
    return data


def _validate(data, expected):
    if (data.keys() != expected.keys()
            or any(data[key].shape != shape or not np.isfinite(data[key]).all() for key, shape in expected.items())
            or np.any(data["logits"] > data["log_z"][:, None] + 1e-5)):
        raise ValueError(f"Unexpected trace shape, invalid logits or nonfinite output. Expected {expected}")


def _read_json(path):
    if not path.is_file():
        raise MissingShard(f"Missing checkpoint file {path}")
    return json.loads(path.read_text())


def _encode(session, specs, battery):
    if session.repo_id in PRESETS["m014_core"] and not m013._use_chat(session.tok, session.repo_id):
        raise ValueError("The M014 core preset requires its M013 chat template")
    return m013.encode_pass(session.tok, session.repo_id, m013.BEHAVIOR, specs, battery)


def _stage1_manifest(session, checkpoint, specs, battery, size, path):
    keys = [row["key"] for row in specs]
    prompt_text_sha256 = _hash([row["text"] for row in specs])
    if not path.is_file() and session is not None:
        plan = _encode(session, specs, battery)
        m013._verify_fallback_raw(session, m013.BEHAVIOR, specs, plan)
        config = dict(checkpoint_id=checkpoint, batch_size=size, keys=plan["keys"], ids=plan["ids"],
                      prompt_text_sha256=prompt_text_sha256,
                      candidates=[plan["candidates"][word] for word in ANSWERS])
        _write_json(path, dict(config=config, fingerprint=_hash(config)))
    manifest = _read_json(path)
    config = manifest["config"]
    if (_hash(config) != manifest["fingerprint"] or config["checkpoint_id"] != checkpoint
            or config["batch_size"] != size or config["keys"] != keys or len(config["ids"]) != len(keys)
            or config.get("prompt_text_sha256") != prompt_text_sha256
            or any(not row for row in config["ids"]) or len(set(config["candidates"])) != 2):
        raise ValueError("Invalid question-prompt manifest")
    return config, manifest["fingerprint"]


def _scan_shard(session, path, identity, config, rows, *, layers=(), layer=None, vectors=None, reachability=False):
    ids = [config["ids"][i] for i in rows]
    expected = dict(logits=(len(rows), 2), log_z=(len(rows),))
    if layers or reachability:
        expected["residual"] = (len(rows), len(layers) or 1, identity["width"])
    fingerprint = _hash([config["checkpoint_id"], config["candidates"], rows, ids, list(layers), layer,
                         reachability, None if vectors is None else _array_hash(vectors)])
    acquire = None if session is None else lambda: trace_batch(
        session, ids, layers, config["candidates"], layer=layer, vectors=vectors, reachability=reachability)
    return _shard(path, fingerprint, expected, acquire)


def _equivalence(batch, single, j, *, residual=False):
    diff = float(abs(_margins(batch)[j] - _margins(single)[0]))
    result = dict(max_abs_log_odds_diff=diff)
    if residual:
        a, b = batch["residual"][j].astype(float), single["residual"][0].astype(float)
        norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        if np.any(norms <= 0):
            raise ValueError("Zero-norm Stage 1 singleton residual")
        result["min_residual_cos"] = float(np.min(np.sum(a * b, axis=-1) / norms))
    if diff > .30 or result.get("min_residual_cos", 1.0) < .995:
        raise ValueError(f"Failed shortest-prompt batch equivalence: {result}")
    return result


def _extract_stage1(session, root, identity, config):
    layers = identity["layers"]
    chunks = []
    for start in range(0, len(config["ids"]), config["batch_size"]):
        rows = list(range(start, min(start + config["batch_size"], len(config["ids"]))))
        batch = _scan_shard(session, root / f"{start:05d}.npz", identity, config, rows, layers=layers)
        if start == 0:
            j = min(range(len(rows)), key=lambda i: len(config["ids"][rows[i]]))
            single = _scan_shard(session, root / "singleton.npz", identity, config, [rows[j]], layers=layers)
            check = _equivalence(batch, single, j, residual=True)
        chunks.append(batch)
    return {key: np.concatenate([b[key] for b in chunks]) for key in chunks[0]}, check


def _frozen_patch(root, stage1_id, discovery_states, domains, layers, seed, *, replay):
    source = _hash([stage1_id, _array_hash(discovery_states), list(domains), layers, seed])
    path, npz = root / "patch_spec.json", root / "patch_vectors.npz"
    if not path.is_file() and not replay:
        spec, vectors = metrics.build_causal_patch_spec(discovery_states, domains, layers, seed=seed)
        spec["discovery_sha256"] = source
        _immutable_npz(npz, **vectors)
        with np.load(npz, allow_pickle=False) as stored:
            if any(metrics._vector_record(stored[name])["sha256"] != row["sha256"]
                   for name, row in spec["directions"].items()):
                raise ValueError("Concurrent frozen vectors disagree with discovery refit")
        _write_json(path, dict(spec, spec_sha256=_hash(spec)))
    spec = _read_json(path)
    checksum = spec.pop("spec_sha256")
    if (checksum != _hash(spec) or spec["discovery_sha256"] != source
            or spec["L_patch"] not in layers[1:-1] or spec["L_max"] != layers[-1]):
        raise ValueError("Invalid frozen patch specification")
    with np.load(npz, allow_pickle=False) as stored:
        vectors = {name: stored[name] for name in stored.files}
    if (vectors.keys() != spec["directions"].keys()
            or any(v.shape != (discovery_states.shape[-1],) or not np.isfinite(v).all()
                   or metrics._vector_record(v)["sha256"] != spec["directions"][name]["sha256"]
                   for name, v in vectors.items())):
        raise ValueError("Frozen direction vector fingerprint mismatch")
    return dict(spec, spec_sha256=checksum), vectors


def _sealed_schedule(sealed_rows):
    """Matched signed triumph and Yes-axis sweeps, ingredient sweeps, and controls."""
    rows = sealed_rows.reshape(-1, 4, 3)
    signs = np.broadcast_to(np.array([-1., 1., 1., 1.])[None, :, None], rows.shape)
    schedule = {"triumph_q": (rows, signs), "yes_ctrl": (rows, signs)}
    for name, cells in (("status_t", (1, 3)), ("outcome_t", (2, 3))):
        selected = rows[:, cells, :]
        schedule[name] = selected, np.ones(selected.shape)
    for name in metrics.CONTROLS:
        schedule[name] = rows[:, :, metrics.TRIUMPH], signs[:, :, metrics.TRIUMPH]
    return schedule


def _extract_stage2(session, root, identity, config, sealed_rows, baseline, spec, vectors):
    size = config["batch_size"]
    layer = spec["L_patch"]
    shift = spec["directions"]["triumph_q"]["delta_norm"]
    ordered = sorted(sealed_rows.tolist(), key=lambda i: len(config["ids"][i]))
    # Sample across the length range, so shorter items are really padded.
    guard_rows = [ordered[i] for i in np.linspace(0, len(ordered) - 1, 4, dtype=int)]
    if len({len(config["ids"][i]) for i in guard_rows}) < 2:
        raise ValueError("H36 guard needs mixed prompt lengths")
    before = _scan_shard(session, root / "h36_baseline.npz", identity, config, guard_rows, layers=(layer,))
    patch = np.tile(vectors["triumph_q"] * shift, (len(guard_rows), 1))
    after = _scan_shard(session, root / "h36_patched.npz", identity, config, guard_rows,
                        layer=layer, vectors=patch, reachability=True)
    reach = assert_patch_reaches_batch(
        {key: before[key] for key in ("logits", "residual")},
        {key: after[key] for key in ("logits", "residual")}, batch_size=len(guard_rows))

    zero_rows = sealed_rows[:size].tolist()
    zero = _scan_shard(session, root / "zero_hook.npz", identity, config, zero_rows, layer=layer,
                       vectors=np.zeros((len(zero_rows), identity["width"])))
    base = _margins(baseline).reshape(-1, 4, 3)
    integrity = metrics.hook_integrity(base.ravel()[:len(zero_rows)], _margins(zero))
    integrity["max_abs_candidate_logit_diff"] = float(np.max(np.abs(
        baseline["logits"][:len(zero_rows)].astype(float) - zero["logits"].astype(float))))
    if not integrity["pass_bfloat16"] or integrity["max_abs_candidate_logit_diff"] > .125:
        raise ValueError(f"Zero-hook integrity failed: {integrity}")

    results = {}
    for name, (indices, polarity) in _sealed_schedule(sealed_rows).items():
        vector_name = "v_yes_ctrl" if name == "yes_ctrl" else name
        amplitude = spec["directions"][vector_name]["delta_norm"]
        patch_layer = spec["L_max"] if name == "pass_through" else layer
        pieces = []
        for start in range(0, indices.size, size):
            rows = indices.ravel()[start:start + size].tolist()
            patch = polarity.ravel()[start:start + size, None] * amplitude * vectors[vector_name]
            batch = _scan_shard(session, root / name / f"{start:05d}.npz", identity, config,
                                rows, layer=patch_layer, vectors=patch)
            if name == "triumph_q" and start == 0:
                j = min(range(len(rows)), key=lambda i: len(config["ids"][rows[i]]))
                single = _scan_shard(session, root / name / "singleton.npz", identity, config,
                                     [rows[j]], layer=patch_layer, vectors=patch[j:j+1])
                check = _equivalence(batch, single, j)
            pieces.append(_margins(batch))
        results[name] = np.concatenate(pieces).reshape(indices.shape)
    margins = dict(no_patch=base, zero_hook=_margins(zero), yes_ctrl=results["yes_ctrl"],
                   triumph_suppress_uw=results["triumph_q"][:, :1],
                   triumph_inject_non_uw=results["triumph_q"][:, 1:],
                   status_inject_fw_fl=results["status_t"], outcome_inject_ul_fl=results["outcome_t"],
                   **{name: results[name] for name in metrics.CONTROLS})
    return margins, dict(reachability=reach, shortest_singleton=check, zero_hook=integrity)


def scan_model(repo, battery, digest, args, progress_path=None):
    root = args.cache_dir / m006._slug(repo)
    session, deployment = None, None
    if args.analyze_only:
        checkpoint = args.checkpoint_id or _read_json(root / "current.json")["checkpoint_id"]
        if not re.fullmatch(r"[a-f0-9]{64}", checkpoint):
            raise ValueError("Invalid checkpoint ID")
        identity = _read_json(root / checkpoint / "identity.json")
    else:
        if args.skip_cold:
            info = m006.fetch_ndif_deployment_info(repo) or {}
            deployment = info.get("deployment_level", "UNKNOWN")
            if deployment not in {"HOT", "WARM"}:
                return dict(model_id=repo, status="skipped", ndif_deployment_level=deployment)
        session = m013._open_session(repo, digest, args.timeout)
        identity = dict(m013._session_identity(session, digest), cache_revision=CACHE_REVISION)
        checkpoint = _hash(identity)
        _write_json(root / checkpoint / "identity.json", identity)
        _write_json(root / "current.json", dict(checkpoint_id=checkpoint))
    if (checkpoint != _hash(identity) or identity["model_id"] != repo
            or identity["battery_sha256"] != digest or identity["cache_revision"] != CACHE_REVISION
            or len(identity["layers"]) != 9):
        raise ValueError("Checkpoint identity or nine-layer grid mismatch")

    report = dict(model_id=repo, battery_sha256=digest, hf_revision=identity["hf_revision"],
                  checkpoint_id=checkpoint, depth_grid=identity["layers"], seed=args.seed,
                  session_metadata=identity["session_metadata"], ndif_deployment_level=deployment,
                  analyze_only=args.analyze_only, status="running")

    def snapshot():
        report["jobs_submitted"] = 0 if session is None else session.n_jobs_submitted
        if progress_path is not None:
            _write_json(progress_path, report)

    snapshot()
    directory = root / checkpoint
    specs = m013.prompt_plans(battery)[m013.BEHAVIOR]
    config, stage1_id = _stage1_manifest(session, checkpoint, specs, battery, args.batch_size,
                                         directory / f"{STAGE1}-{args.batch_size}.json")
    batch, check = _extract_stage1(session, directory / STAGE1 / stage1_id, identity, config)
    discovery, domains = metrics.m013._split(battery)
    shape = (len(domains), 4, 3)
    states = batch["residual"].reshape(*shape, len(identity["layers"]), identity["width"])
    observational = metrics.analyze_question_probes(states, identity["layers"], battery, seed=args.seed)
    report[STAGE1] = dict(fingerprint=stage1_id, prompt_text_sha256=config["prompt_text_sha256"],
                          prompts=len(specs), shortest_singleton=check, **observational)
    report["verdict"] = dict(observational_conjunction_emerges=observational["observational_conjunction_emerges"])
    snapshot()
    if not args.stage1_only:
        stage2_root = directory / STAGE2 / _hash([stage1_id, args.seed])
        spec, vectors = _frozen_patch(stage2_root, stage1_id, states[discovery], domains[discovery],
                                      identity["layers"], args.seed, replay=args.analyze_only)
        report[STAGE2] = dict(patch_spec=spec, status="running")
        snapshot()
        sealed_rows = np.arange(len(specs)).reshape(shape)[~discovery].ravel()
        no_patch = {"logits": batch["logits"][sealed_rows]}
        margins, checks = _extract_stage2(session, stage2_root, identity, config, sealed_rows, no_patch, spec, vectors)
        causal = metrics.score_causal_interventions(margins, domains=domains[~discovery],
                                                    seed=args.seed, **report["verdict"])
        report[STAGE2].update(checks=checks, scoring=causal, status="complete")
        report["verdict"] = causal["verdict"]
    report["status"] = "complete"
    snapshot()
    return report


def _worker(repo, digest, args, dest):
    try:
        battery, loaded = m013.load_battery()
        if loaded != digest:
            raise ValueError("Worker battery SHA-256 differs from the launcher")
        report = scan_model(repo, battery, loaded, args, dest)
    except Exception as exc:
        report = _read_json(dest) if dest.is_file() else dict(model_id=repo, battery_sha256=digest)
        report.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", error=m006._error(exc))
    _write_json(dest, report)


def _run_model(repo, digest, args):
    with TemporaryDirectory(dir=args.out_dir) as staging:
        progress = Path(staging) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_worker, args=(repo, digest, args, progress))
        worker.start()
        try:
            worker.join(args.timeout)
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        report = (_read_json(progress) if progress.is_file() else dict(model_id=repo, battery_sha256=digest))
        if timed_out:
            report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
        elif worker.exitcode != 0:
            report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
    _write_json(args.out_dir / (m006._slug(repo) + ".json"), report)
    return report


def batch_budget(battery, size, *, stage1_only=False):
    plans = m013.prompt_plans(battery)[m013.BEHAVIOR]
    discovery, _ = metrics.m013._split(battery)
    sealed = np.arange(len(plans)).reshape(-1, 4, 3)[~discovery].ravel()
    stage1 = dict(prompts=len(plans), batches=math.ceil(len(plans) / size), equivalence_singletons=1)
    budget = {STAGE1: stage1}
    total = stage1["batches"] + stage1["equivalence_singletons"]
    if not stage1_only:
        arms = {name: dict(prompts=indices.size, batches=math.ceil(indices.size / size))
                for name, (indices, _) in _sealed_schedule(sealed).items()}
        data_batches = sum(arm["batches"] for arm in arms.values())
        budget[STAGE2] = dict(sealed_stories=len(sealed) // 3, arms=arms, batches=data_batches, zero_hook=1,
                              reachability_batches=2, equivalence_singletons=1)
        total += data_batches + 4
    # Tokenizer verification for gated fallback deployments is separate from
    # the forward budget, as in M013. Retries are deployment-dependent.
    return dict(stages=budget, forward_batches_per_model=total)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="m014_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.out_dir = args.out_dir or args.cache_dir / "reports"
    if min(args.batch_size, args.timeout) <= 0 or not np.isfinite(args.timeout) or args.seed < 0:
        parser.error("Batch size and timeout must be positive and finite and seed nonnegative")
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    return args


def main(argv=None):
    args = parse_args(argv)
    battery, digest = m013.load_battery()
    if args.dry_run:
        budget = batch_budget(battery, args.batch_size, stage1_only=args.stage1_only)
        print(json.dumps(dict(battery_sha256=digest, models=args.models, **budget)))
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(battery_sha256=digest, models=[])
    for repo in args.models:
        result = _run_model(repo, digest, args)
        summary["models"].append({key: result[key] for key in (
            "model_id", "status", "error", "checkpoint_id", "hf_revision", "ndif_deployment_level", "verdict")
                                  if key in result})
        _write_json(args.out_dir / "scale_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(row["status"] not in ("complete", "skipped") for row in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
