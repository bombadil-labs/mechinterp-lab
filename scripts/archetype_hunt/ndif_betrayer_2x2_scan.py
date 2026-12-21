"""Remote-only M006 scan. Example offline preflight (no model or network):

    python scripts/archetype_hunt/ndif_betrayer_2x2_scan.py --dry-run --preset qwen_ladder

Dry runs use character offsets and nominal layer counts. Real scans use the
session tokenizer and actual decoder depth. Layer 0 is the embedding floor.
Post-block layers are one-based. Retrying with the same inputs resumes saved
batches under cache/archetype_hunt/m006 (or --save-cache-dir). Cache axes are
[text, layer, readout, feature], in battery order. The gated 70B fallback
requires the pinned Llama-3.1-8B-Instruct tokenizer in the shared HF cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import betrayer_2x2_metrics as metrics

BATTERY = ROOT / "research/archetype-hunt/prompts/betrayer_2x2_v1.json"
CACHE = ROOT / "cache/archetype_hunt/m006"
QWEN = [f"Qwen/Qwen2.5-{size}B-Instruct" for size in ("0.5", "1.5", "7", "14", "72")]
LLAMA = "meta-llama/Llama-3.1-8B"
GATED = "meta-llama/Llama-3.3-70B-Instruct"
COMPATIBLE = LLAMA + "-Instruct"
TOKENIZER_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
PAIRS = [LLAMA, COMPATIBLE, "google/gemma-2-9b", "google/gemma-2-9b-it",
         "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-14B"]
FRONTIER = [QWEN[-1], GATED, "google/gemma-4-31B-it"]
PRESETS = {"base_vs_instruct": PAIRS, "frontier_70b": FRONTIER, "qwen_ladder": QWEN}
DEPTHS = dict(zip([*PAIRS, *QWEN, *FRONTIER[1:]], [32, 32, 42, 42, 40, 40, 24, 28, 28, 48, 80, 80, 60]))
READOUTS = ("last_token", "turn_mean")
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
    if (battery["schema_version"], battery["battery_id"], battery["archetype"], battery["design_type"]) != (
        1, "betrayer_2x2_v1", "betrayer", "2x2_factorial"
    ):
        raise ValueError("Expected betrayer_2x2_v1")
    design = battery["design"]
    discovery, sealed = design["discovery_domains"], design["sealed_domains"]
    if (len(discovery) != 4 or len(sealed) != 4 or len(set(discovery + sealed)) != 8
            or design["quadruplets_per_domain"] != 6 or set(design["cells"]) != set(metrics.ARMS)):
        raise ValueError("Expected disjoint 4+4 domains and six quadruplets per domain")
    if isinstance(design["cells"], dict):
        for i, arm in enumerate(metrics.ARMS):
            factors = design["cells"][arm]
            values = factors.values() if isinstance(factors, dict) else factors
            actor = "outsider" if i % 2 else "ally"
            intent = "accidental" if i >= 2 else "deliberate"
            if actor not in values or intent not in values:
                raise ValueError(f"Wrong factors for {arm}")
    counts = Counter()
    ids = set()
    text_domains = {}
    for row in battery["level3_quadruplets"]:
        _require_text(row, "quadruplet_id", "domain", "protagonist", "ally", "outsider", "stakes")
        domain = row["domain"]
        if row["quadruplet_id"] in ids or row["split"] != ("discovery" if domain in discovery else "sealed"):
            raise ValueError("Duplicate quadruplet or incorrect split")
        ids.add(row["quadruplet_id"])
        counts[domain] += 1
        for arm in metrics.ARMS:
            item = row[arm]
            _require_text(item, "text", "turn_sentence")
            _turn_start(item["text"], item["turn_sentence"])
            if text_domains.setdefault(item["text"], domain) != domain:
                raise ValueError("Repeated L3 text across domains")
    if counts != Counter({name: 6 for name in discovery + sealed}):
        raise ValueError("Quadruplets do not match domain design")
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


def prompts(battery):
    for row in battery["level3_quadruplets"]:
        for arm in metrics.ARMS:
            yield f"{row['quadruplet_id']}/{arm}", row[arm]["text"], row[arm]["turn_sentence"]
    for field, items, _ in metrics.anchor_groups(battery):
        for item in items:
            yield f"{item['id']}/{field}", item[field], None


def _encode(tok, text, key):
    """Mirror M004 encode_raw_with_offsets without importing torch for preflight."""
    bos, bos_id = getattr(tok, "bos_token", None), getattr(tok, "bos_token_id", None)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=not (bos and text.startswith(bos)))
    ids, offsets = list(enc["input_ids"]), list(map(tuple, enc["offset_mapping"]))
    if not ids or len(ids) != len(offsets):
        raise ValueError(f"{key}: empty or mismatched encoding")
    if bos == "<bos>" and bos_id is not None and ids[0] != bos_id:
        ids.insert(0, bos_id)
        offsets.insert(0, (0, 0))
    if bos_id is not None and bos_id in ids[1:]:
        raise ValueError(f"{key}: doubled or stray BOS")
    return ids, offsets


def encode_battery(tok, battery):
    ids, spans, keys = [], [], []
    for key, text, sentence in prompts(battery):
        tokens, offsets = _encode(tok, text, key)
        turn = turn_span(text, sentence, offsets) if sentence else range(len(tokens))
        turn = [i for i in turn if i or len(tokens) == 1]
        if not turn:
            raise ValueError(f"{key}: turn contains only the excluded position 0")
        ids.append(tokens)
        spans.append([[len(tokens)-1], turn])
        keys.append(key)
    return ids, spans, keys


def peak_layers(reports):
    return sorted({r[metrics.PRIMARY]["discovery_peak_layer"] for r in reports.values()})


def atomic_write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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
            from scripts.archetype_hunt.ndif_betrayer_scan import extract_mlp
            arr, check = extract_mlp(session, rows, roles, layers, check_equivalence=start == 0)
        if arr.ndim != 4 or arr.shape[:3] != (len(rows), len(layers), len(READOUTS)):
            raise ValueError(f"Invalid {source} shard at row {start}: {arr.shape}")
        if (not np.isfinite(arr).all() or np.any(np.linalg.norm(arr, axis=-1) <= 1e-6)
                or (source == "residual" and arr.shape[-1] != session.d_model)):
            raise ValueError(f"Invalid {source} activation at row {start}")
        if start == 0:
            if len(rows) > 1 and (not check.get("checked") or not check.get("passed", True)):
                raise ValueError(f"Missing or failed {source} batch equivalence check")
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
    if re.search(r"out of memory|outofmemoryerror|\boom\b", _error(exc), re.IGNORECASE):
        return "oom"
    if "down_proj" in message or (isinstance(exc, AttributeError) and "mlp" in message):
        return "hook_unavailable"
    return "failed"


def fetch_ndif_deployment_info(repo):
    from scripts.narrative.ndif_frontier_common import fetch_ndif_deployment_info as lookup
    return lookup(repo)


def _remote_encodings(session, texts):
    import torch
    model = session.model
    inputs = session.tok("Consider.", return_tensors="pt")["input_ids"]

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            enc = model.tokenizer(texts, padding=True, return_offsets_mapping=True, return_tensors="pt")
            packed = torch.cat([enc["input_ids"].unsqueeze(-1), enc["attention_mask"].unsqueeze(-1),
                                enc["offset_mapping"]], dim=-1).cpu().save()
        return tracer

    return np.asarray(session.run_trace(build)["packed"])


def verify_tokenizer(session, battery):
    rows = list(prompts(battery))
    packed = _remote_encodings(session, [text for _, text, _ in rows])
    if packed.ndim != 3 or packed.shape[0] != len(rows) or packed.shape[2] != 4:
        raise ValueError("Wrong remote encoding shape")
    for (key, text, _), entry in zip(rows, packed):
        actual = entry[entry[:, 1] == 1]
        ids, offsets = _encode(session.tok, text, key)
        if actual[:, 0].tolist() != ids or list(map(tuple, actual[:, 2:])) != offsets:
            raise ValueError(f"{key}: server token IDs or offsets differ")
    return len(rows)


def _deployment_session(factory, repo, timeout, battery, digest):
    """Inject deployment metadata into M004's dispatch=False session in this worker only."""
    from unittest.mock import patch
    import httpx
    from transformers import AutoConfig, AutoTokenizer
    from lsx.ndif import make_ndif_model

    fleet = httpx.get("https://api.ndif.us/status", timeout=10).raise_for_status().json()
    row = next((r for r in fleet["deployments"].values() if r["repo_id"] == repo
                and r.get("task") == "text-generation" and r["deployment_level"] in ("HOT", "WARM")), None)
    if not row:
        raise ValueError(f"No active text-generation deployment for {repo}")
    raw = row["config"]
    cfg = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if repo == GATED:
        cfg.setdefault("model_type", "llama")
    config = AutoConfig.for_model(cfg.pop("model_type"), **cfg)
    tokenizer, revision = (COMPATIBLE, TOKENIZER_REVISION) if repo == GATED else (repo, None)
    tok = AutoTokenizer.from_pretrained(tokenizer, revision=revision, local_files_only=True)
    with patch("lsx.ndif.make_ndif_model", new=lambda name, **kw:
               make_ndif_model(name, config=config, tokenizer=tok, **kw)):
        session = factory(repo, job_timeout=timeout)
    if session.model_key != row["model_key"]:
        raise ValueError("Different deployment key")
    serialized = raw if isinstance(raw, str) else json.dumps(raw, sort_keys=True)
    session.meta["metadata_check"] = dict(
        architecture="NDIF status", local_tokenizer=tokenizer, tokenizer_revision=revision,
        server_matching_ids_and_offsets=verify_tokenizer(session, battery), battery_sha256=digest,
        ndif_config_sha256=hashlib.sha256(serialized.encode()).hexdigest())
    return session


def _open_with_fallback(factory, repo, battery, digest, timeout):
    try:
        return factory(repo, job_timeout=timeout)
    except Exception as exc:
        cause = exc
        while cause is not None:
            message = str(cause).lower()
            if (getattr(getattr(cause, "response", None), "status_code", None) == 403
                    or "403" in message or "gated" in message or type(cause).__name__ == "GatedRepoError"):
                break
            cause = cause.__cause__ or cause.__context__
        else:
            raise
        print(repo, "gated metadata, verifying NDIF configuration and tokenizer", file=sys.stderr)
        return _deployment_session(factory, repo, timeout, battery, digest)


def open_session(repo, battery, digest, timeout):
    from importlib.metadata import version
    from packaging.version import Version
    if Version(version("nnsight")) < Version("0.8.4"):
        raise RuntimeError("Requires nnsight >= 0.8.4")
    from scripts.narrative.ndif_frontier_common import NDIFModelSession
    return _open_with_fallback(NDIFModelSession, repo, battery, digest, timeout)


def scan_model(repo, battery, digest, args, progress_path=None):
    info = fetch_ndif_deployment_info(repo) or {}
    level = info.get("deployment_level") or "UNKNOWN"
    summary = {"model_id": repo, "battery_sha256": digest, "ndif_deployment_level": level}
    if level == "UNKNOWN":
        summary["deployment_error"] = "NDIF status unavailable or no matching deployment"
    if args.skip_cold and level not in ("HOT", "WARM"):
        reason = summary.get("deployment_error", f"Skipped {level} deployment under --skip-cold")
        return dict(summary, status="skipped", error=reason)
    session = open_session(repo, battery, digest, min(args.timeout, 300))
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
                session.meta.get("metadata_check"), session.d_model, session.tok.pad_token_id,
                args.batch_size, layers, READOUTS, ids, spans, keys]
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
    sealed_ids = [q["quadruplet_id"] for q in battery["level3_quadruplets"] if q["split"] == "sealed"]
    summary.update(probes=reports, sealed_ids=sealed_ids, cells=metrics.ARMS,
                   residual_equivalence=check, localization_layers=peaks,
                   mlp_layers=[], reused_batches={"residual": reused}, jobs=session.n_jobs_submitted,
                   mlp_selection="pure interaction peak per readout by discovery LODO d_int, then delta_int",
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
    depths = {int(k): v for k, v in summary.get("depth_grid", {}).items()}
    for readout, probes in summary.get("probes", {}).items():
        result[readout] = {}
        for name, report in probes.items():
            peak = report["discovery_peak_layer"]
            sealed = report["sealed"]
            result[readout][name] = {
                "layer": peak, "depth": depths[peak], "nested": report["nested"],
                "sealed": {k: v for k, v in sealed.items() if k not in ("raw_scores", "zero_direction")},
                "layer0_floor": {k: report["layer0_floor"]["sealed"][k]
                                 for k in ("delta_int", "d_int", "auroc", "delta_r2_int")},
                "anchor_auroc": {key: {role: stats["auroc"] for role, stats in arm["comparisons"].items()}
                                 for key, arm in report["alignment"].items()},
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
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=900, help="Wall seconds per model (1–900)")
    parser.add_argument("--skip-cold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--capture-mlp-at-peak", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/archetype_hunt/m006")
    parser.add_argument("--save-cache-dir", type=Path, nargs="?", const=CACHE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-layers", type=int, default=32, help="Offline depth for unknown models")
    args = parser.parse_args(argv)
    if (not 1 <= args.timeout <= 900 or args.seed < 0
            or min(args.top_k, args.batch_size, args.dry_run_layers) < 1):
        parser.error("Positive sizes, nonnegative seed and a 1–900 second timeout required")
    if args.save_cache_dir and not args.save_cache_dir.resolve().is_relative_to(CACHE.resolve()):
        parser.error("--save-cache-dir must be under cache/archetype_hunt/m006/")
    models = args.models or list(PRESETS[args.preset])
    battery, digest = load_battery(args.battery)
    if args.dry_run:
        tok = CharacterTokenizer()
        ids, spans, _ = encode_battery(tok, battery)
        batches = []
        for i in range(0, len(ids), args.batch_size):
            rows = ids[i:i+args.batch_size]
            batches.append([len(rows), max(map(len, rows))])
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
        print(repo, summary["status"], summary.get("error", ""), flush=True)
    return int(any(m["status"] in ("failed", "timeout", "partial") for m in scale["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
