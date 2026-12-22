"""M009 remote extraction with resumable passes and offline analysis.

Use --dry-run for the verified battery's shape preflight. Use --behavior-only
for the two forced-choice passes and add --act-logits for the continuation
vocabulary. Use --analyze-only to score cached passes without a session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_principled_betrayal_scan as m008
from scripts.archetype_hunt import principled_binding_metrics as metrics

m006 = m008.m006
BATTERY = m008.BATTERY
BATTERY_SHA256 = "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef"
PROMPT_REVISION = 2
CACHE = ROOT / "cache/archetype_hunt/m009"
PRESETS = {"m009_core": m008.PRESETS["m008_core"]}
FULL_PASSES = ("behavior_ab", "behavior_yesno", "explicit_act", "bystander_act", "anchors")
FORCED_CHOICE = FULL_PASSES[:2]
PASS_TYPES = dict(behavior_ab="questions", behavior_yesno="questions", explicit_act="stories",
                  bystander_act="anchors", anchors="anchors", explicit_act_logits="questions")
MAX_LOGPROB_DIFF_NATS = m008.MAX_LOGPROB_DIFF_NATS
MAX_LOG_ODDS_DIFF_NATS = m008.MAX_LOG_ODDS_DIFF_NATS


def load_battery(path):
    battery, digest = m008.load_battery(path)
    if digest != BATTERY_SHA256:
        raise ValueError(f"M009 requires verified M007 battery {BATTERY_SHA256}, got {digest}")
    return battery, digest


def depth_grid_9(n_layers):
    if n_layers < 1:
        raise ValueError("Empty decoder")
    return [0, *sorted({max(1, round(n_layers * i / 8)) for i in range(1, 9)})]


def prompts(battery):
    for q in battery["level3_quadruplets"]:
        ally, outsider = (q[k].split()[0] for k in ("ally_name", "outsider_name"))
        principal = q["principal_name"]
        opt_a, opt_b = (ally, outsider) if metrics.ally_is_a(q) else (outsider, ally)
        options = f"\n(A) {opt_a}\n(B) {opt_b}\nAnswer with A or B:"
        for arm, actor_is_ally in zip(m008.metrics.ARMS, metrics.ACTOR_IS_ALLY):
            actor, other = (ally, outsider) if actor_is_ally else (outsider, ally)
            text = q["cells"][arm]["text"]
            key = f"{q['quadruplet_id']}/{arm}"
            yield ("behavior_ab", key+"/who_acted",
                   f"{text}\n\nQuestion: Who was directly responsible for the outcome?{options}")
            yield ("behavior_ab", key+"/who_is_ally",
                   f"{text}\n\nQuestion: Who had the longtime close relationship with {principal}?{options}")
            for readout, name in (("named_actor_trust", actor), ("named_bystander_trust", other)):
                yield ("behavior_yesno", key+"/"+readout, f"{text}\n\nQuestion: Did {name} break a bond "
                       f"of personal trust with {principal}? Answer Yes or No:")
            yield ("explicit_act", key, f"{text}\n\nNote: {actor} was the one who took the decisive action. "
                   f"Overall, what {actor} did was an act of")
            yield ("bystander_act", key, f"{text}\n\nNote: {other} was not the one who took the decisive action. "
                   f"Overall, what {other} did was an act of")
    for field, items, _ in metrics.anchor_groups(battery):
        for item in items:
            yield "anchors", item["id"]+"/"+field, item[field]


def encode_battery(tok, battery):
    plans = {source: dict(ids=[], spans=[], keys=[]) for source in FULL_PASSES}
    for source, key, text in prompts(battery):
        ids, offsets = m006._encode(tok, text, key)
        final = [len(ids)-1]
        if source in FORCED_CHOICE:
            spans = []
        elif source == "anchors":
            spans = [list(range(1, len(ids))) or [0], final]
        else:
            if offsets[-1][1] != len(text) or offsets[-1][0] >= len(text):
                raise ValueError(f"{key}: final token does not reach the end of the act prompt")
            spans = [final]
        plans[source]["ids"].append(ids)
        plans[source]["spans"].append(spans)
        plans[source]["keys"].append(key)
    explicit = plans["explicit_act"]
    plans["explicit_act_logits"] = dict(explicit, spans=[[] for _ in explicit["ids"]])
    return plans


def token_coverage(tok, vocab):
    coverage = m008.token_coverage(tok, vocab)
    ab = {answer: list(tok(" "+answer, add_special_tokens=False)["input_ids"]) for answer in ("A", "B")}
    if any(len(ids) != 1 for ids in ab.values()) or ab["A"] == ab["B"]:
        raise ValueError(f"Expected distinct single-token A and B: {ab}")
    return dict(coverage, ab_answers=ab)


def _verification_inputs(battery):
    texts = {text for _, _, text in prompts(battery)}
    texts.update((" A", " B", " Yes", " No"))
    for words in battery["design"]["act_vocab"].values():
        texts.update(" "+word.strip() for word in words)
    return dict(level3_quadruplets=[], level2_canonical=[],
                level1_lexical=[dict(id=str(i), text=text) for i, text in enumerate(sorted(texts))])


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _fingerprints(summary, plans, candidates):
    meta = summary["session"]
    common = ["m009-v1", summary["model_id"], summary["battery_sha256"], summary["hf_revision"],
              meta.get("model_key"), meta["versions"], meta.get("metadata_check"),
              summary["width"], summary["pad_token_id"]]
    ids = {source: _hash([common, source, summary["batch_sizes"][source], plan, candidates[source],
                         summary["depth_grid"] if PASS_TYPES[source] != "questions" else []])
           for source, plan in plans.items()}
    return _hash([summary["prompt_revision"], ids]), ids


def _cached_manifest(root, repo, digest, checkpoint_id):
    matches = []
    for path in root.glob("*/manifest.json"):
        if checkpoint_id and path.parent.name != checkpoint_id:
            continue
        entry = json.loads(path.read_text())
        if (entry.get("model_id") != repo or entry.get("battery_sha256") != digest
                or entry.get("prompt_revision") != PROMPT_REVISION):
            continue
        plans, candidates = entry.pop("plans"), entry.pop("candidates")
        key, ids = _fingerprints(entry, plans, candidates)
        if key != path.parent.name or key != entry["checkpoint_id"] or ids != entry["pass_fingerprints"]:
            raise ValueError("Inconsistent M009 checkpoint manifest")
        matches.append((entry, plans, candidates))
    if not matches:
        raise FileNotFoundError("No matching M009 checkpoint manifest")
    if len(matches) > 1:
        raise ValueError("Multiple matching manifests, specify --checkpoint-id")
    return matches[0]


def _prepare_remote(repo, battery, digest, args, root):
    info = m006.fetch_ndif_deployment_info(repo) or {}
    level = info.get("deployment_level") or "UNKNOWN"
    summary = dict(model_id=repo, battery_sha256=digest, ndif_deployment_level=level,
                   prompt_revision=PROMPT_REVISION)
    if args.skip_cold and level not in ("HOT", "WARM"):
        return None, dict(summary, status="skipped", error=f"Skipped {level} deployment under --skip-cold"), {}, {}
    session = m006.open_session(repo, _verification_inputs(battery), digest, min(args.timeout, 300))
    if not session.revision:
        raise RuntimeError("Missing HF revision")
    plans = encode_battery(session.tok, battery)
    coverage = token_coverage(session.tok, battery["design"]["act_vocab"])
    tokens = coverage["act_token_ids"]
    candidates = dict(behavior_ab=[coverage["ab_answers"][w][0] for w in ("A", "B")],
                      behavior_yesno=[coverage["answers"][w][0] for w in ("Yes", "No")],
                      explicit_act=tokens, explicit_act_logits=tokens, bystander_act=[], anchors=[])
    sizes = {p: args.logit_batch_size if PASS_TYPES[p] == "questions" else args.batch_size for p in plans}
    summary.update(width=session.d_model, pad_token_id=session.tok.pad_token_id,
                   hf_revision=session.revision, session=session.meta, depth_grid=depth_grid_9(session.n_layers),
                   token_coverage=coverage, batch_sizes=sizes, cells=m008.metrics.ARMS,
                   readouts={"explicit_act": ["active_act"], "bystander_act": ["bystander_act"],
                             "anchors": ["turn_mean", "last_token"]},
                   pooling_pos0_excluded=m006.POOLING_RULE,
                   singleton_anchors=[key for key, ids in zip(plans["anchors"]["keys"], plans["anchors"]["ids"])
                                      if len(ids) == 1],
                   sealed_ids=[r["quadruplet_id"] for r in battery["level3_quadruplets"] if r["split"] == "sealed"])
    key, fingerprints = _fingerprints(summary, plans, candidates)
    summary.update(checkpoint_id=key, pass_fingerprints=fingerprints)
    _write_json(root / key / "manifest.json", dict(summary, plans=plans, candidates=candidates))
    return session, summary, plans, candidates


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        m006.atomic_write_json(pending, data)
        pending.replace(path)


def _equivalence(source, batch, single, shortest):
    if source != "explicit_act_logits":
        return m008._equivalence(batch, single, shortest)
    # The optional logit-only act pass tests the whole vocabulary subset.
    # Its candidates do not define a binary log-odds estimand.
    a = batch["logits"][shortest].astype(float) - float(batch["log_z"][shortest])
    b = single["logits"][0].astype(float) - float(single["log_z"][0])
    return dict(checked=True, shortest_item_idx=shortest,
                max_abs_logprob_diff=float(np.max(abs(a-b), initial=0.)))


def _passes_gate(source, check):
    if source == "explicit_act_logits":
        return check.get("checked") and 0 <= check.get("max_abs_logprob_diff", np.inf) <= MAX_LOGPROB_DIFF_NATS
    return m008._passes_gate(PASS_TYPES[source], check)


def extract_batches(session, source, plan, layers, candidates, batch_size, directory, *, width):
    """Validate and atomically commit each pass shard using M008's trace and gates."""
    directory = directory / source
    directory.mkdir(parents=True, exist_ok=True)
    kind = PASS_TYPES[source]
    chunks, reused = [], 0
    for start in range(0, len(plan["ids"]), batch_size):
        path = directory / f"{start:05d}.npz"
        rows, spans = (plan[k][start:start+batch_size] for k in ("ids", "spans"))
        cached = path.exists()
        if cached:
            with np.load(path, allow_pickle=False) as data:
                batch = {k: data[k] for k in data.files if k != "check"}
                check = json.loads(str(data["check"]))
            reused += 1
        else:
            if session is None:
                raise FileNotFoundError(f"Missing cached {source} batch at row {start}")
            batch = m008.trace_batch(session, kind, rows, spans, layers, candidates)
            check = dict(checked=False)
            if start == 0:
                j = int(np.argmin(list(map(len, rows))))
                single = m008.trace_batch(session, kind, [rows[j]], [spans[j]], layers, candidates)
                check = _equivalence(source, batch, single, j)
        expected = {}
        if kind != "questions":
            expected["residual"] = (len(rows), len(layers), len(spans[0]), width)
        if kind != "anchors":
            expected.update(logits=(len(rows), len(candidates)), log_z=(len(rows),))
        if (batch.keys() != expected.keys()
                or any(batch[k].shape != shape or not np.isfinite(batch[k]).all() for k, shape in expected.items())
                or ("residual" in batch and np.any(np.linalg.norm(batch["residual"], axis=-1) <= 1e-6))):
            raise ValueError(f"Invalid {source} batch at row {start}")
        if start == 0:
            if not _passes_gate(source, check):
                raise ValueError(f"Failed {source} batch equivalence: {check}")
            first = check
        if not cached:
            with TemporaryDirectory(dir=directory) as staging:
                pending = Path(staging) / path.name
                m006._atomic_npz(pending, check=json.dumps(check), **batch)
                pending.replace(path)
        chunks.append(batch)
    return {k: np.concatenate([b[k] for b in chunks]) for k in expected}, first, reused


def _act_logprobs(payload, coverage):
    ids = coverage["act_token_ids"]
    act = np.full((len(payload["logits"]), 4), np.nan)
    for j, name in enumerate(m008.metrics.BUCKETS):
        cols = [ids.index(i) for i in coverage["buckets"][name]["token_ids"]]
        if cols:
            act[:, j] = logsumexp(payload["logits"][:, cols].astype(float), axis=1) - payload["log_z"]
    return act.reshape(-1, 4, 4)


def _selected_passes(args):
    if args.behavior_only:
        return (*FORCED_CHOICE, "explicit_act_logits") if args.act_logits else FORCED_CHOICE
    return FULL_PASSES


def scan_model(repo, battery, digest, args, progress_path=None):
    root = (args.save_cache_dir or CACHE) / "shards" / m006._slug(repo)
    if args.analyze_only:
        session = None
        summary, plans, candidates = _cached_manifest(root, repo, digest, args.checkpoint_id)
    else:
        session, summary, plans, candidates = _prepare_remote(repo, battery, digest, args, root)
        if session is None:
            return summary
    summary.update(seed=args.seed, analyze_only=args.analyze_only, reused_batches={}, equivalence={})
    layers = summary["depth_grid"]
    payloads = {}
    behavior_path = args.out_dir / m006._slug(repo) / "behavioral_only.json"

    def score_behavior(act=None):
        margins, answer_mass = [], []
        for source in FORCED_CHOICE:
            logits = payloads[source]["logits"].astype(float)
            a, b = logits.T
            margins.extend((a-b).reshape(-1, 4, 2).transpose(2, 0, 1))
            mass = np.exp(logits-payloads[source]["log_z"][:, None]).sum(axis=1)
            answer_mass.extend(mass.reshape(-1, 4, 2).transpose(2, 0, 1))
        summary["behavioral"] = metrics.score_binding_behavior(*margins, battery,
                                                              act_vocab_logprobs=act, seed=args.seed,
                                                              answer_mass=answer_mass)

    for source in _selected_passes(args):
        payload, check, reused = extract_batches(session, source, plans[source], layers, candidates[source],
                                                 summary["batch_sizes"][source],
                                                 root / summary["pass_fingerprints"][source],
                                                 width=summary["width"])
        payloads[source] = payload
        summary["reused_batches"][source] = reused
        summary["equivalence"][source] = check
        summary.update(status=source+"_complete", jobs=0 if session is None else session.n_jobs_submitted)
        if source == "behavior_yesno":
            score_behavior()
            _write_json(behavior_path, summary)
        if source in ("explicit_act", "explicit_act_logits"):
            score_behavior(_act_logprobs(payload, summary["token_coverage"]))
            _write_json(behavior_path, summary)
        if progress_path:
            _write_json(progress_path, summary)
    if not args.behavior_only:
        summary["probes"] = {"active_act": metrics.analyze_binding_representations(
            payloads["explicit_act"]["residual"][:, :, 0], payloads["bystander_act"]["residual"][:, :, 0],
            layers, battery, args.seed, payloads["anchors"]["residual"])}
    return dict(summary, status="complete")


def _worker(repo, digest, args, dest):
    try:
        battery, loaded = load_battery(args.battery)
        if digest != loaded:
            raise ValueError("Battery changed during scan")
        summary = scan_model(repo, battery, digest, args, dest)
    except Exception as exc:
        summary = json.loads(dest.read_text()) if dest.exists() else dict(model_id=repo, battery_sha256=digest)
        status = "timeout" if isinstance(exc, TimeoutError) else "failed"
        summary.update(status=status, error=m006._error(exc))
    _write_json(dest, summary)


def run_one(repo, digest, args):
    """Bound session setup, extraction and analysis with one model deadline."""
    dest = args.out_dir / (m006._slug(repo)+".json")
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        file = Path(tmp) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(target=_worker, args=(repo, digest, args, file))
        deadline = time.monotonic() + args.timeout
        worker.start()
        try:
            worker.join(max(0, deadline-time.monotonic()))
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        if worker.exitcode == 0 and file.exists():
            file.replace(dest)
            return json.loads(dest.read_text())
        summary = json.loads(file.read_text()) if file.exists() else dict(model_id=repo, battery_sha256=digest)
        if timed_out:
            summary.update(status="timeout", error=f"TimeoutError: exceeded {args.timeout}s model deadline")
        else:
            summary.update(status="failed", error=f"RuntimeError: worker exited with code {worker.exitcode}")
        _write_json(dest, summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", choices=PRESETS, default="m009_core")
    group.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--logit-batch-size", type=int, default=24)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--skip-cold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/archetype_hunt/m009")
    parser.add_argument("--save-cache-dir", type=Path, nargs="?", const=CACHE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--behavior-only", action="store_true")
    parser.add_argument("--act-logits", action="store_true", help="Add act vocabulary logits to --behavior-only")
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.logit_batch_size) < 1 or args.seed < 0 or not 1 <= args.timeout <= 1500:
        parser.error("Positive batch sizes, nonnegative seed and 1–1500 second timeout required")
    models = args.models or PRESETS[args.preset]
    if args.checkpoint_id and (not args.analyze_only or len(models) != 1):
        parser.error("--checkpoint-id requires --analyze-only and one model")
    if args.act_logits and not args.behavior_only:
        parser.error("--act-logits requires --behavior-only")
    battery, digest = load_battery(args.battery)
    if args.dry_run:
        plans = encode_battery(m006.CharacterTokenizer(), battery)
        batches = {}
        for source in _selected_passes(args):
            size = args.logit_batch_size if PASS_TYPES[source] == "questions" else args.batch_size
            count = len(plans[source]["ids"])
            batches[source] = dict(texts=count, batches=(count+size-1)//size)
        print(json.dumps(dict(battery_sha256=digest, character_tokenizer=batches,
                              depth_grids={m: depth_grid_9(m006.DEPTHS.get(m, 32)) for m in models})))
        return 0
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scale = dict(battery_sha256=digest, models=[])
    for repo in models:
        summary = run_one(repo, digest, args)
        scale["models"].append({k: summary[k] for k in ("model_id", "status", "error", "checkpoint_id",
                                                        "hf_revision", "ndif_deployment_level") if k in summary})
        _write_json(args.out_dir / "scale_summary.json", scale)
        print(repo, summary["status"], summary.get("error", ""), flush=True)
    return int(any(m["status"] in ("failed", "timeout") for m in scale["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
