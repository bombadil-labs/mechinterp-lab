"""Remote-only M004 scan. Example offline preflight (no model or network):

    python scripts/archetype_hunt/ndif_betrayer_scan.py --dry-run --preset qwen_ladder

Dry runs use character offsets and nominal layer counts. Real scans use the
session tokenizer and actual decoder depth. Layer 0 is the embedding floor.
Post-block layers are one-based. Retrying with the same inputs resumes saved
batches under cache/archetype_hunt (or --save-cache-dir). Cache axes are [text, layer, readout, feature], in battery order.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import betrayer_metrics as metrics
from scripts.narrative.ndif_frontier_common import (
    NDIFModelSession, assert_moved_rows, atomic_write_json, encode_raw_single_bos,
    encode_raw_with_offsets, fetch_ndif_deployment_info, left_pad_batch, make_position_ids,
)

BATTERY = ROOT / "research/archetype-hunt/prompts/betrayer_battery_v1.json"
CACHE = ROOT / "cache/archetype_hunt"
QWEN = [f"Qwen/Qwen2.5-{size}B-Instruct" for size in ("0.5", "1.5", "7", "32", "72")]
LLAMA = ["meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"]
BASE = "meta-llama/Llama-3.1-8B"
GEMMA = "google/gemma-4-31B-it"
PRESETS = {"qwen_ladder": QWEN, "llama_ladder": LLAMA, "frontier_70b": [LLAMA[1], QWEN[-1], GEMMA]}
DEPTHS = dict(zip([*QWEN, *LLAMA, BASE, GEMMA], [24, 28, 28, 64, 80, 32, 80, 32, 60]))
READOUTS = ("last_token", "turn_mean")
PRIMARY = "mean_difference/both_controls"
POOLING_RULE = "Exclude unpadded index 0 from turn_mean for all texts longer than one token"


def depth_grid(n_layers):
    if n_layers < 1:
        raise ValueError("Empty decoder")
    layers = sorted({max(1, round(n_layers * i / 12)) for i in range(1, 13)})
    return {layer: layer / n_layers for layer in [0, *layers]}


def _require_text(row, *keys):
    for key in keys:
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing or empty {key}")


def _turn_start(text, sentence):
    start = text.find(sentence)
    if not sentence.strip() or start < 0 or text.find(sentence, start + 1) >= 0:
        raise ValueError("turn_sentence must occur exactly once")
    return start


def load_battery(path):
    raw = Path(path).read_bytes()
    battery = json.loads(raw)
    if (battery["schema_version"], battery["battery_id"], battery["archetype"]) != (
        1, "betrayer_battery_v1", "betrayer"
    ):
        raise ValueError("Expected betrayer_battery_v1")
    design = battery["design"]
    discovery, sealed = design["discovery_domains"], design["sealed_domains"]
    if (len(discovery) != 4 or len(sealed) != 4 or len(set(discovery + sealed)) != 8
            or design["triplets_per_domain"] != 6 or not isinstance(design["banned_lexicon"], list)):
        raise ValueError("Expected disjoint 4+4 domains and six triplets per domain")
    counts = Counter()
    ids = set()
    text_domains = {}
    for row in battery["level3_triplets"]:
        _require_text(row, "triplet_id", "domain", "protagonist", "agent", "stakes")
        domain = row["domain"]
        if row["triplet_id"] in ids or row["split"] != ("discovery" if domain in discovery else "sealed"):
            raise ValueError("Duplicate triplet or incorrect split")
        ids.add(row["triplet_id"])
        counts[domain] += 1
        for arm in metrics.ARMS:
            item = row[arm]
            _require_text(item, "text", "turn_sentence")
            _turn_start(item["text"], item["turn_sentence"])
            if text_domains.setdefault(item["text"], domain) != domain:
                raise ValueError("Repeated L3 text across domains")
    if counts != Counter({name: 6 for name in discovery + sealed}):
        raise ValueError("Triplets do not match domain design")
    for prompt, items, label in metrics.anchor_groups(battery):
        if (len(items) != 24 or len({i["id"] for i in items}) != 24
                or {i["role_class"] for i in items} != set(metrics.ROLES)):
            raise ValueError(f"Expected 24 unique {label} ids covering all roles")
        for item in items:
            _require_text(item, "id", prompt, label)
            if label == "figure":
                _require_text(item, "source_tradition")
    return battery, hashlib.sha256(raw).hexdigest()


def turn_span(text, sentence, offsets):
    """Whole tokens intersecting the half-open character span, excluding specials."""
    start = _turn_start(text, sentence)
    end = start + len(sentence)
    span = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
    if not span or offsets[span[0]][0] > start or offsets[span[-1]][1] < end:
        raise ValueError("Incomplete token coverage for turn_sentence")
    return span


class CharacterTokenizer:
    """Offline offset fixture that also exercises the Gemma BOS path."""
    bos_token, bos_token_id, pad_token_id = "<bos>", 1, 0

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) + 2 for c in text],
                "offset_mapping": [(i, i+1) for i in range(len(text))]}


def encode_battery(tok, battery):
    ids, spans, keys = [], [], []
    for row in battery["level3_triplets"]:
        for arm in metrics.ARMS:
            item = row[arm]
            key = f"{row['triplet_id']}/{arm}"
            tokens, offsets = encode_raw_with_offsets(tok, item["text"], key)
            turn = turn_span(item["text"], item["turn_sentence"], offsets)
            if len(tokens) > 1:
                turn = [i for i in turn if i != 0]
            if not turn:
                raise ValueError(f"{key}: turn contains only the excluded position 0")
            ids.append(tokens)
            spans.append([[len(tokens)-1], turn])
            keys.append(key)
    for prompt, items, _ in metrics.anchor_groups(battery):
        for item in items:
            key = f"{item['id']}/{prompt}"
            tokens = encode_raw_single_bos(tok, item[prompt], key)
            start = int(len(tokens) > 1)
            ids.append(tokens)
            spans.append([[len(tokens)-1], list(range(start, len(tokens)))])
            keys.append(key)
    return ids, spans, keys


def pooled_batch(ids, spans, pad_id):
    tokens, mask, offsets = left_pad_batch(ids, pad_id)
    weights = torch.zeros((len(ids), len(READOUTS), tokens.shape[1]), dtype=torch.float32)
    for row, roles in enumerate(spans):
        for r, span in enumerate(roles):
            if not span or min(span) < 0 or max(span) >= len(ids[row]):
                raise ValueError("Empty or invalid readout span")
            indices = [offsets[row]+i for i in span]
            if not mask[row, indices].all():
                raise ValueError("Readout hit padding")
            weights[row, r, indices] = 1 / len(span)
    return {"input_ids": tokens, "attention_mask": mask, "position_ids": make_position_ids(mask)}, weights


def check_rows(arr):
    """No patches here. Check each saved vector against an unwritten zero buffer."""
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite extraction")
    norms = np.linalg.norm(arr, axis=-1).ravel()
    assert_moved_rows(np.zeros_like(norms), norms, range(len(norms)), context="pooled activations")


def extract_mlp(session, ids, spans, layers, check_equivalence):
    """Session.blocks comes from resolve_model_components, including multimodal wrappers."""
    model, blocks = session.model, session.blocks
    widths = [int(blocks[layer-1].mlp.down_proj.in_features) for layer in layers]
    if len(set(widths)) != 1:
        raise ValueError("Nonuniform MLP widths")

    def batch(rows, roles):
        inputs, weights = pooled_batch(rows, roles, session.tok.pad_token_id)

        def build(backend):
            with model.trace(inputs, backend=backend) as tracer:
                saved = []
                for layer in layers:
                    # nnsight 0.8.4 .input returns the first argument, typically a bare tensor.
                    raw = blocks[layer-1].mlp.down_proj.input
                    h = raw if isinstance(raw, torch.Tensor) else raw[0]
                    if h.ndim != 3 or h.shape[:2] != inputs["input_ids"].shape or h.shape[2] != widths[0]:
                        raise ValueError("Unexpected down_proj.input shape")
                    saved.append(torch.bmm(weights.to(h.device), h.float()).cpu())
                pooled = torch.stack(saved, dim=1).save()
            return tracer

        arr = session.run_trace(build)["pooled"].float().cpu().numpy()
        if arr.shape != (len(rows), len(layers), len(READOUTS), widths[0]):
            raise ValueError("Unexpected pooled MLP shape")
        check_rows(arr)
        return arr

    arr = batch(ids, spans)
    check = {"checked": False}
    if check_equivalence and len(ids) > 1:
        i = int(np.argmin(list(map(len, ids))))
        single = batch([ids[i]], [spans[i]])[0]
        cos = (single * arr[i]).sum(-1) / (
            np.linalg.norm(single, axis=-1) * np.linalg.norm(arr[i], axis=-1))
        if not np.all(cos >= .995):
            raise ValueError("MLP batch equivalence failed")
        check = {"checked": True, "shortest_item_idx": i, "min_cos": float(cos.min())}
    return arr, check


def peak_layers(reports):
    """Rank the centroid vs both controls by macro discovery AUROC across readouts."""
    curves = [report[PRIMARY]["curve"] for report in reports.values()]
    combined = {k: metrics.macro_average([c[k] for c in curves]) for k in curves[0]}
    return metrics.rank_layers(combined)[0][:2]


def _atomic_npz(dest, **payload):
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **payload)
    tmp.replace(dest)


def extract_batches(session, ids, spans, layers, batch_size, directory, source):
    """Commit each validated batch separately, including the first equivalence check."""
    directory = directory / (source + "-" + "-".join(map(str, layers)))
    directory.mkdir(parents=True, exist_ok=True)
    chunks = []
    reused = 0
    for start in range(0, len(ids), batch_size):
        rows, roles = ids[start:start+batch_size], spans[start:start+batch_size]
        path = directory / f"{start:05d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                arr = saved["activations"]
                check = json.loads(str(saved["check"]))
            reused += 1
        elif source == "residual":
            arr, check = session.extract_mean_role_spans(
                rows, roles, layers, batch_size=batch_size, check_equivalence=start == 0)
        else:
            arr, check = extract_mlp(session, rows, roles, layers, check_equivalence=start == 0)
        if arr.ndim != 4 or arr.shape[:3] != (len(rows), len(layers), len(READOUTS)):
            raise ValueError(f"Invalid {source} shard at row {start}: {arr.shape}")
        check_rows(arr)
        if start == 0:
            first_check = check
        if not path.exists():
            _atomic_npz(path, activations=arr, check=json.dumps(check))
        chunks.append(arr)
    return np.concatenate(chunks), first_check, reused


def _slug(repo):
    return repo.replace("/", "__")


def save_cache(directory, summary, keys, residual, mlp):
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / (_slug(summary["model_id"]) + ".npz")
    payload = dict(residual=residual, row_ids=keys, readouts=READOUTS,
                   layers=list(summary["depth_grid"]), mlp_layers=summary["mlp_layers"])
    if mlp is not None:
        payload["mlp"] = mlp
    for name in ("model_id", "hf_revision", "battery_sha256", "nnsight_version", "ndif_deployment_level"):
        payload[name] = str(summary[name])
    _atomic_npz(dest, **payload)


def _localize(array, sites, peaks, battery, args):
    return {
        str(k): {name: metrics.localize(array[:, sites.index(k), r], battery, args.top_k, args.seed)
                 for r, name in enumerate(READOUTS)} for k in peaks
    }


def _error(exc):
    return f"{type(exc).__name__}: {exc}"


def _pass2_status(exc):
    message = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return "timeout"
    if isinstance(exc, OSError) or type(exc).__module__.startswith("httpx"):
        return "transport_error"
    if "out of memory" in message or "oom" in message.split():
        return "oom"
    if "down_proj" in message or (isinstance(exc, AttributeError) and "mlp" in message):
        return "hook_unavailable"
    return "failed"


def scan_model(repo, battery, digest, args, progress_path=None):
    info = fetch_ndif_deployment_info(repo) or {}
    level = info.get("deployment_level") or "UNKNOWN"
    summary = {"model_id": repo, "battery_sha256": digest, "ndif_deployment_level": level}
    if level == "UNKNOWN":
        summary["deployment_error"] = "NDIF status unavailable or no matching deployment"
    if args.skip_cold and level not in ("HOT", "WARM"):
        reason = summary.get("deployment_error", f"Skipped {level} deployment under --skip-cold")
        return dict(summary, status="skipped", error=reason)
    from importlib.metadata import version
    from packaging.version import Version
    if Version(version("nnsight")) < Version("0.8.4"):
        raise RuntimeError("Requires nnsight >= 0.8.4")
    session = NDIFModelSession(repo, job_timeout=min(args.timeout, 300))
    if not session.revision:
        raise RuntimeError("Missing HF revision")
    grid = depth_grid(session.n_layers)
    layers = list(grid)
    ids, spans, keys = encode_battery(session.tok, battery)
    summary.update(hf_revision=session.revision, nnsight_version=session.meta["versions"]["nnsight"],
                   session=session.meta, depth_grid=grid, seed=args.seed, batch_size=args.batch_size,
                   pooling_pos0_excluded=POOLING_RULE, top_k=args.top_k,
                   last_token_at_pos0=[key for key, row in zip(keys, ids) if len(row) == 1])
    # Deliberately exclude mutable fleet status and analysis parameters from shard identity.
    identity = [repo, digest, session.revision, session.meta.get("model_key"), session.meta["versions"],
                session.d_model, session.tok.pad_token_id, args.batch_size, layers, READOUTS,
                ids, spans, keys]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = (args.save_cache_dir or CACHE) / "shards" / _slug(repo) / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    summary["checkpoint_id"] = fingerprint
    atomic_write_json(directory / "manifest.json", dict(summary, readouts=READOUTS, row_ids=keys))
    residual, check, reused = extract_batches(
        session, ids, spans, layers, args.batch_size, directory, "residual")
    reports = {name: metrics.analyze_depth(residual[:, :, r], layers, battery, args.seed)
               for r, name in enumerate(READOUTS)}
    peaks = peak_layers(reports)
    summary.update(probes=reports, residual_equivalence=check, localization_layers=peaks,
                   mlp_layers=[], reused_batches={"residual": reused}, jobs=session.n_jobs_submitted,
                   mlp_selection=f"mean discovery LODO AUROC across readouts for {PRIMARY}, then d",
                   pass2_status="pending" if args.capture_mlp_at_peak else "disabled",
                   pass2_error=None, status="pass1_complete")
    summary["localization"] = {"residual": _localize(residual, layers, peaks, battery, args)}
    if args.save_cache_dir:
        save_cache(args.save_cache_dir, summary, keys, residual, None)
    atomic_write_json(directory / "pass1.json", summary)
    if progress_path:
        atomic_write_json(progress_path, summary)
    if args.capture_mlp_at_peak:
        sites = sorted(peaks)
        try:
            mlp, mlp_check, reused = extract_batches(
                session, ids, spans, sites, args.batch_size, directory, "mlp")
            summary["reused_batches"]["mlp"] = reused
            summary["localization"]["mlp"] = _localize(mlp, sites, peaks, battery, args)
            summary.update(mlp_layers=sites, mlp_equivalence=mlp_check, pass2_status="complete")
            if args.save_cache_dir:
                save_cache(args.save_cache_dir, summary, keys, residual, mlp)
        except Exception as exc:
            # Includes httpx.TransportError without requiring httpx for offline imports.
            summary.update(pass2_status=_pass2_status(exc), pass2_error=_error(exc))
            print(repo, summary["pass2_status"], summary["pass2_error"], file=sys.stderr, flush=True)
            return dict(summary, status="partial", jobs=session.n_jobs_submitted)
    return dict(summary, status="complete", jobs=session.n_jobs_submitted)


def comparison(summary):
    result = {k: summary[k] for k in ("model_id", "status", "ndif_deployment_level", "hf_revision",
                                     "error", "deployment_error", "pass2_status", "pass2_error")
              if k in summary}
    for readout, probes in summary.get("probes", {}).items():
        result[readout] = {}
        for name, report in probes.items():
            peak = report["discovery_peak_layer"]
            result[readout][name] = {
                "layer": peak, "depth": summary["depth_grid"][str(peak)],
                "nested_auroc": report["nested"]["auroc"], "sealed": report["sealed"],
                "layer0_floor": report["layer0_floor"], "tied_peak_layers": report["tied_peak_layers"],
                "anchor_auroc": {key: arm["comparisons"]["all_non_betrayer"]["auroc"]
                                 for key, arm in report["alignment_curve"][str(peak)].items()},
            }
    return result


def _worker(repo, digest, args, dest):
    # Keep the spawn message small so writing it cannot block on worker imports.
    try:
        battery, loaded_digest = load_battery(args.battery)
        if loaded_digest != digest:
            raise ValueError("Battery changed during scan")
        summary = scan_model(repo, battery, digest, args, progress_path=dest)
    except Exception as exc:
        summary = {"model_id": repo, "battery_sha256": digest, "status": "failed", "error": _error(exc)}
        print(repo, summary["error"], file=sys.stderr, flush=True)
    atomic_write_json(dest, summary)


def run_one(repo, digest, args):
    """Wall-clock limit includes status, session setup, retries, both passes and scoring."""
    dest = args.out_dir / (_slug(repo) + ".json")
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        file = Path(tmp) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_worker, args=(repo, digest, args, file))
        deadline = time.monotonic() + args.timeout
        worker.start()
        try:
            worker.join(max(0, deadline - time.monotonic()))
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        if worker.exitcode == 0:
            file.replace(dest)
            return json.loads(dest.read_text())
        status = "timeout" if timed_out else "failed"
        error = (f"TimeoutError: exceeded {args.timeout}s model deadline" if timed_out
                 else f"Worker exited with code {worker.exitcode}")
        summary = {"model_id": repo, "battery_sha256": digest}
        if file.exists():
            summary = json.loads(file.read_text())
            if summary.get("pass2_status") == "pending":
                summary.update(pass2_status=status, pass2_error=error)
        summary.update(status=status, error=error)
        atomic_write_json(dest, summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="qwen_ladder")
    parser.add_argument("--include-llama-base", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=900, help="Wall seconds per model (1–900)")
    parser.add_argument("--skip-cold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--capture-mlp-at-peak", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/archetype_hunt")
    parser.add_argument("--save-cache-dir", type=Path, nargs="?", const=CACHE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-layers", type=int, default=32, help="Offline depth for unknown models")
    args = parser.parse_args(argv)
    if (not 1 <= args.timeout <= 900 or args.seed < 0
            or min(args.top_k, args.batch_size, args.dry_run_layers) < 1):
        parser.error("Positive sizes, nonnegative seed and a 1–900 second timeout required")
    if args.save_cache_dir and not args.save_cache_dir.resolve().is_relative_to(CACHE.resolve()):
        parser.error("--save-cache-dir must be under cache/archetype_hunt/")
    models = args.models or list(PRESETS[args.preset])
    if not args.models and args.preset == "llama_ladder" and args.include_llama_base:
        models.append(BASE)
    battery, digest = load_battery(args.battery)
    if args.dry_run:
        tok = CharacterTokenizer()
        ids, spans, _ = encode_battery(tok, battery)
        batches = []
        for i in range(0, len(ids), args.batch_size):
            inputs, _ = pooled_batch(ids[i:i+args.batch_size], spans[i:i+args.batch_size], tok.pad_token_id)
            batches.append(list(inputs["input_ids"].shape))
        print(json.dumps({"battery_sha256": digest, "texts": len(ids), "character_batches": batches,
                          "depth_grids": {m: depth_grid(DEPTHS.get(m, args.dry_run_layers)) for m in models}}))
        return 0

    # Small dual systems are much faster without a BLAS thread pool per solve.
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scale = {"battery_sha256": digest, "models": []}
    for repo in models:
        summary = run_one(repo, digest, args)
        scale["models"].append(comparison(summary))
        atomic_write_json(args.out_dir / "scale_summary.json", scale)
        print(repo, summary["status"], flush=True)
    return int(any(m["status"] in ("failed", "timeout", "partial") for m in scale["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
