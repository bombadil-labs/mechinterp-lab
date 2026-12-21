"""Remote-only M004 scan. Example offline preflight (no model or network):

    python scripts/archetype_hunt/ndif_betrayer_scan.py --dry-run --preset qwen_ladder

Dry runs use character offsets and nominal layer counts. Real scans use the
session tokenizer and actual decoder depth. Layers are one-based post-block
indices. Cache axes are [text, layer, readout, feature], in battery order.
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


def depth_grid(n_layers):
    if n_layers < 1:
        raise ValueError("Empty decoder")
    layers = sorted({max(1, round(n_layers * i / 12)) for i in range(1, 13)})
    return {layer: layer / n_layers for layer in layers}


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
            ids.append(tokens)
            spans.append([[len(tokens)-1], turn])
            keys.append(key)
    for prompt, items, _ in metrics.anchor_groups(battery):
        for item in items:
            key = f"{item['id']}/{prompt}"
            tokens = encode_raw_single_bos(tok, item[prompt], key)
            start = int(tokens[0] == tok.bos_token_id)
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


def extract_mlp(session, ids, spans, layers, batch_size):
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

    chunks = []
    check = {"checked": False}
    for start in range(0, len(ids), batch_size):
        rows = ids[start:start+batch_size]
        roles = spans[start:start+batch_size]
        arr = batch(rows, roles)
        chunks.append(arr)
        if not check["checked"] and len(rows) > 1:
            i = int(np.argmin(list(map(len, rows))))
            single = batch([rows[i]], [roles[i]])[0]
            cos = (single * arr[i]).sum(-1) / (
                np.linalg.norm(single, axis=-1) * np.linalg.norm(arr[i], axis=-1))
            if not np.all(cos >= .995):
                raise ValueError("MLP batch equivalence failed")
            check = {"checked": True, "shortest_item_idx": start+i, "min_cos": float(cos.min())}
    return np.concatenate(chunks), check


def peak_layers(reports):
    """Rank by mean discovery LODO AUROC over both readouts, centroid vs both controls."""
    curves = [report[PRIMARY]["curve"] for report in reports.values()]
    return sorted(map(int, curves[0]), key=lambda k: (
        -sum(c[str(k)]["auroc"] for c in curves), k))[:2]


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
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **payload)
    tmp.replace(dest)


def scan_model(repo, battery, digest, args):
    info = fetch_ndif_deployment_info(repo) or {}
    level = info.get("deployment_level", "UNKNOWN")
    summary = {"model_id": repo, "battery_sha256": digest, "ndif_deployment_level": level}
    if args.skip_cold and level not in ("HOT", "WARM"):
        return dict(summary, status="skipped")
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
    residual, check = session.extract_mean_role_spans(ids, spans, layers, batch_size=args.batch_size)
    check_rows(residual)
    reports = {name: metrics.analyze_depth(residual[:, :, r], layers, battery, args.seed)
               for r, name in enumerate(READOUTS)}
    peaks = peak_layers(reports)
    summary.update(hf_revision=session.revision, nnsight_version=session.meta["versions"]["nnsight"],
                   session=session.meta, depth_grid=grid, seed=args.seed, probes=reports,
                   residual_equivalence=check, localization_layers=peaks, mlp_layers=[],
                   mlp_selection=f"mean discovery LODO AUROC across readouts for {PRIMARY}")
    mlp = None
    if args.capture_mlp_at_peak:
        try:
            mlp, mlp_check = extract_mlp(session, ids, spans, sorted(peaks), args.batch_size)
            summary.update(mlp_layers=sorted(peaks), mlp_equivalence=mlp_check)
        except (AttributeError, TypeError, ValueError, LookupError, RuntimeError, AssertionError) as exc:
            summary["mlp_note"] = f"MLP unavailable ({type(exc).__name__}), reporting residuals only"
            print(summary["mlp_note"], str(exc)[:200], file=sys.stderr, flush=True)
    if args.save_cache_dir:
        save_cache(args.save_cache_dir, summary, keys, residual, mlp)
    localization = {}
    for source, array, sites in (("residual", residual, layers), ("mlp", mlp, summary["mlp_layers"])):
        if array is not None:
            localization[source] = {
                str(k): {name: metrics.localize(array[:, sites.index(k), r], battery, args.top_k)
                         for r, name in enumerate(READOUTS)} for k in peaks
            }
    return dict(summary, status="complete", localization=localization, jobs=session.n_jobs_submitted)


def comparison(summary):
    result = {k: summary[k] for k in ("model_id", "status", "ndif_deployment_level", "hf_revision",
                                     "mlp_note") if k in summary}
    for readout, probes in summary.get("probes", {}).items():
        result[readout] = {}
        for name, report in probes.items():
            peak = report["discovery_peak_layer"]
            result[readout][name] = {
                "layer": peak, "depth": summary["depth_grid"][str(peak)],
                "nested_auroc": report["nested"]["auroc"], "sealed": report["sealed"],
                "anchor_auroc": {key: arm["comparisons"]["all_non_betrayer"]["auroc"]
                                 for key, arm in report["alignment_curve"][str(peak)].items()},
            }
    return result


def _worker(repo, digest, args, dest):
    # Keep the spawn message small so writing it cannot block on worker imports.
    battery, loaded_digest = load_battery(args.battery)
    if loaded_digest != digest:
        raise ValueError("Battery changed during scan")
    summary = scan_model(repo, battery, digest, args)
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
        summary = {"model_id": repo, "battery_sha256": digest, "status": status}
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
    return int(any(m["status"] in ("failed", "timeout") for m in scale["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
