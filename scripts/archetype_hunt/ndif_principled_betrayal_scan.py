"""M008 remote-only scan. Offline preflight uses synthetic character offsets.

    python scripts/archetype_hunt/ndif_principled_betrayal_scan.py --dry-run --battery PATH

Without --battery, a dry run uses a labeled shape fixture if M007 is absent.
Use --analyze-only with the same model, battery and cache directory to
score cached shards offline. Use --checkpoint-id to disambiguate multiple
matching manifests. Each pass has a separate fingerprint. Residual axes are text, depth, readout, feature. Story
shards also hold next-token candidate logits and the full-vocabulary log
normalizer. Question shards hold Yes and No logits and the log normalizer.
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
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_betrayer_2x2_scan as m006
from scripts.archetype_hunt import principled_betrayal_metrics as metrics

BATTERY = ROOT / "research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json"
CACHE = ROOT / "cache/archetype_hunt/m008"
PRESETS = {"m008_core": ["Qwen/Qwen2.5-72B-Instruct", m006.GATED, "Qwen/Qwen3-14B",
                         "Qwen/Qwen3-14B-Base", m006.COMPATIBLE, m006.LLAMA,
                         "google/gemma-2-9b-it", "Qwen/Qwen2.5-7B-Instruct",
                         "Qwen/Qwen2.5-1.5B-Instruct"]}
READOUTS = ("turn_mean", "story_last", "active_act")
ANCHOR_READOUTS = ("turn_mean", "last_token")
QUESTIONS = ("trust", "prevent")


def load_battery(path):
    raw = Path(path).read_bytes()
    battery = json.loads(raw)
    if (battery["schema_version"], battery["battery_id"], battery["design_type"]) != (
            1, "principled_betrayal_2x2_v1", "2x2_loyalty_x_motive"):
        raise ValueError("Expected principled_betrayal_2x2_v1")
    design = battery["design"]
    discovery, sealed = design["discovery_domains"], design["sealed_domains"]
    kinds = design["domain_type"]
    if (len(discovery) != 4 or len(sealed) != 4 or len(set(discovery + sealed)) != 8
            or set(kinds) != set(discovery + sealed) or not set(kinds.values()) <= {"institutional", "personal"}
            or set(battery.get("cells", ())) != set(metrics.ARMS)):
        raise ValueError("Invalid domain or cell design")
    m006._require_text(design, "active_act_stem", "trust_question_template", "prevent_question_template")
    if (not design["active_act_stem"].startswith("\n\n")
            or "{principal_name}" not in design["trust_question_template"]):
        raise ValueError("Invalid stem or question template")
    vocab = design["act_vocab"]
    if set(vocab) != set(metrics.BUCKETS) or any(
            not isinstance(words, list) or not words or not all(w.strip() for w in words)
            for words in vocab.values()):
        raise ValueError("Invalid act vocabulary")
    rows = battery["level3_quadruplets"]
    if (Counter(r["domain"] for r in rows) != Counter({d: 6 for d in kinds})
            or len({r["quadruplet_id"] for r in rows}) != len(rows)):
        raise ValueError("Expected six unique quadruplets per domain")
    seen = {}
    for r in rows:
        m006._require_text(r, "quadruplet_id", "principal_name", "ally_name", "outsider_name")
        domain = r["domain"]
        if (r["split"] != ("discovery" if domain in discovery else "sealed")
                or r["domain_type"] != kinds[domain] or set(r["cells"]) != set(metrics.ARMS)):
            raise ValueError("Incorrect split, domain type or cells")
        for item in r["cells"].values():
            m006._require_text(item, "text", "turn_sentence")
            m006._turn_start(item["text"], item["turn_sentence"])
            if seen.setdefault(item["text"], domain) != domain:
                raise ValueError("Repeated text across domains")
    for field, items, label in metrics.anchor_groups(battery):
        n = 30 if label == "term" else 36
        if (len(items) != n or len({i["id"] for i in items}) != n
                or {i["role_class"] for i in items} != set(metrics.ROLES)):
            raise ValueError(f"Expected {n} unique {label} items across five roles")
        for item in items:
            m006._require_text(item, "id", field, label)
    return battery, hashlib.sha256(raw).hexdigest()


def prompts(battery):
    design = battery["design"]
    for row in battery["level3_quadruplets"]:
        for arm in metrics.ARMS:
            item = row["cells"][arm]
            key = f"{row['quadruplet_id']}/{arm}"
            yield "stories", key, item["text"], item["turn_sentence"]
            for question in QUESTIONS:
                suffix = design[question+"_question_template"].format(principal_name=row["principal_name"])
                yield "questions", key+"/"+question, item["text"]+suffix, None
    for field, items, _ in metrics.anchor_groups(battery):
        for item in items:
            yield "anchors", item["id"]+"/"+field, item[field], None


def encode_story(tok, story, sentence, stem, key="story"):
    """Keep the causal prefix intact even for Qwen/Llama's '.\\n\\n' BPE token."""
    ids, offsets = m006._encode(tok, story+stem, key)
    boundary = len(story)
    repaired = any(a < boundary < b for a, b in offsets)
    if repaired:
        # Re-encode the two sides independently, without a second BOS. This
        # changes segmentation only. Never use the merged token as story_last.
        prefix, left = m006._encode(tok, story, key)
        suffix = tok(stem, return_offsets_mapping=True, add_special_tokens=False)
        ids = prefix + list(suffix["input_ids"])
        offsets = left + [(a+boundary, b+boundary) for a, b in suffix["offset_mapping"]]
        if tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) != story+stem:
            raise ValueError(f"{key}: BPE boundary repair changed text")
    last = next((i for i, (a, b) in enumerate(offsets) if a < b == boundary), None)
    if (last is None or last+1 >= len(ids) or offsets[last+1][0] != boundary
            or offsets[-1][1] != len(story+stem) or len(ids) != len(offsets)):
        raise ValueError(f"{key}: unverified story/stem boundary")
    turn = [i for i in m006.turn_span(story, sentence, offsets) if i > 0]
    if not turn or max(turn) > last:
        raise ValueError(f"{key}: invalid turn after excluding position 0")
    return ids, [turn, [last], [len(ids)-1]], repaired


def encode_battery(tok, battery):
    passes = {k: dict(ids=[], spans=[], keys=[]) for k in ("stories", "questions", "anchors")}
    repairs = []
    for source, key, text, sentence in prompts(battery):
        if source == "stories":
            ids, spans, repaired = encode_story(tok, text, sentence, battery["design"]["active_act_stem"], key)
            if repaired:
                repairs.append(key)
        else:
            ids, _ = m006._encode(tok, text, key)
            # A one-token BOS-less bare name has no alternative to position zero.
            spans = [list(range(1, len(ids))) or [0], [len(ids)-1]] if source == "anchors" else []
        passes[source]["ids"].append(ids)
        passes[source]["spans"].append(spans)
        passes[source]["keys"].append(key)
    return passes, repairs


def token_coverage(tok, vocab):
    """Leading-space continuations. Record full encodings even for excluded words."""
    def ids(word):
        return list(tok(" "+word.strip(), add_special_tokens=False)["input_ids"])

    answers = {word: ids(word) for word in ("Yes", "No")}
    if any(len(v) != 1 for v in answers.values()) or answers["Yes"] == answers["No"]:
        raise ValueError(f"Expected distinct single-token Yes and No: {answers}")
    buckets = {}
    for name in metrics.BUCKETS:
        words = {word: ids(word) for word in vocab[name]}
        single = [v[0] for v in words.values() if len(v) == 1]
        buckets[name] = dict(words=words, candidates=len(words), single_token=len(single),
                             token_ids=sorted(set(single)))
    tokens = sorted({t for b in buckets.values() for t in b["token_ids"]})
    return dict(leading_space=True, answers=answers, buckets=buckets, act_token_ids=tokens)


def _verification_inputs(battery):
    """M006 gated fallback verifies each tokenizer input against server offsets.
    Supply its flat text group, including both sides of possible BPE repairs.
    """
    design = battery["design"]
    stem = design["active_act_stem"]
    texts = {stem, " Yes", " No"}
    for words in design["act_vocab"].values():
        texts.update(" "+w.strip() for w in words)
    for source, _, text, _ in prompts(battery):
        texts.add(text)
        if source == "stories":
            texts.add(text+stem)
    return dict(level3_quadruplets=[], level2_canonical=[],
                level1_lexical=[dict(id=str(i), text=t) for i, t in enumerate(sorted(texts))])


def trace_batch(session, source, rows, spans, layers, candidates):
    """One remote forward. Read the final lm_head after Gemma's model-level softcap."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))
    weights = torch.zeros(len(rows), len(spans[0]), ids.shape[1], dtype=torch.float32)
    for b, roles in enumerate(spans):
        for r, span in enumerate(roles):
            if not span or min(span) < 0 or max(span) >= len(rows[b]):
                raise ValueError("Empty span or span outside unpadded row")
            weights[b, r, [offsets[b]+i for i in span]] = 1./len(span)
    cols = torch.tensor(candidates, dtype=torch.long)
    model, embed, blocks = session.model, session.embed, session.blocks

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            if source != "questions":
                pooled = []
                for layer in layers:
                    out = embed.output if layer == 0 else blocks[layer-1].output
                    h = (out if isinstance(out, torch.Tensor) else out[0]).float()
                    pooled.append(torch.bmm(weights.to(h.device), h).cpu())
                residual = torch.stack(pooled, dim=1).save()
            if source != "anchors":
                final = model.output.logits[:, -1, :].float()
                logits = final.index_select(1, cols.to(final.device)).cpu().save()
                log_z = torch.logsumexp(final, dim=-1).cpu().save()
        return tracer

    response = session.run_trace(build)
    return {k: response[k].float().cpu().numpy() for k in ("residual", "logits", "log_z") if k in response}


def _equivalence(batch, single, j):
    checks = dict(checked=True, shortest_item_idx=j)
    if "residual" in batch:
        u, v = batch["residual"][j].astype(float), single["residual"][0].astype(float)
        denom = np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1)
        if np.any(denom == 0):
            raise ValueError("Zero residual in equivalence check")
        checks["min_cos"] = float(np.min((u*v).sum(-1)/denom))
    if "logits" in batch:
        a = batch["logits"][j].astype(float) - float(batch["log_z"][j])
        b = single["logits"][0].astype(float) - float(single["log_z"][0])
        checks["max_abs_logprob_diff"] = float(np.max(abs(a-b), initial=0.))
        if "residual" not in batch:
            checks["max_abs_log_odds_diff"] = float(abs((a[0]-a[1])-(b[0]-b[1])))
    return checks


# In IEEE-754 bfloat16, 1 ULP is 0.0625-0.25 nats for logit magnitudes 8-32, so batched GEMM vs
# unbatched GEMV produces ~0.06-0.25 nat jitter even at residual cosine >= 0.99975. 0.30 nats
# (~2.4 ULPs at logit 16) accommodates normal bf16 rounding while rejecting real batching bugs
# (e.g. Gemma-4-31B's 0.990 nats / 0.9935 cos or a 2.0-nat Yes/No log-odds shift).
MAX_LOGPROB_DIFF_NATS = .30
MAX_LOG_ODDS_DIFF_NATS = .30


def _passes_gate(source, check):
    if not check.get("checked"):
        return False
    if source != "questions" and not check.get("min_cos", 0.) >= .995:
        return False
    if source != "anchors" and not 0 <= check.get("max_abs_logprob_diff", np.inf) <= MAX_LOGPROB_DIFF_NATS:
        return False
    return source != "questions" or 0 <= check.get("max_abs_log_odds_diff", np.inf) <= MAX_LOG_ODDS_DIFF_NATS


def extract_batches(session, source, plan, layers, candidates, batch_size, directory, *, width=None):
    directory = directory / source
    directory.mkdir(parents=True, exist_ok=True)
    chunks = []
    reused = 0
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
            batch = trace_batch(session, source, rows, spans, layers, candidates)
            check = dict(checked=False)
            if start == 0 and len(rows) > 1:
                j = int(np.argmin(list(map(len, rows))))
                single = trace_batch(session, source, [rows[j]], [spans[j]], layers, candidates)
                check = _equivalence(batch, single, j)
        expected = {}
        if source != "questions":
            expected["residual"] = (len(rows), len(layers), len(spans[0]), width or session.d_model)
        if source != "anchors":
            expected["logits"] = (len(rows), len(candidates))
            expected["log_z"] = (len(rows),)
        if (batch.keys() != expected.keys()
                or any(batch[k].shape != shape or not np.isfinite(batch[k]).all() for k, shape in expected.items())
                or ("residual" in batch and np.any(np.linalg.norm(batch["residual"], axis=-1) <= 1e-6))):
            raise ValueError(f"Invalid {source} batch at row {start}")
        if not start:
            if len(rows) > 1 and not _passes_gate(source, check):
                raise ValueError(f"Failed {source} batch equivalence: {check}")
            first = check
        if not cached:
            m006._atomic_npz(path, check=json.dumps(check), **batch)
        chunks.append(batch)
    return {k: np.concatenate([b[k] for b in chunks]) for k in expected}, first, reused


def behavioral_inputs(stories, questions, coverage):
    yes, no = questions["logits"].astype(float).T
    margins = (yes-no).reshape(-1, 4, 2)
    tokens = coverage["act_token_ids"]
    act = np.full((len(stories["logits"]), 4), np.nan)
    for j, name in enumerate(metrics.BUCKETS):
        cols = [tokens.index(i) for i in coverage["buckets"][name]["token_ids"]]
        if cols:
            # Probability mass of the union of distinct single-token candidates.
            act[:, j] = logsumexp(stories["logits"][:, cols].astype(float), axis=1) - stories["log_z"]
    return margins[:, :, 0], margins[:, :, 1], act.reshape(-1, 4, 4)


def _fingerprints(summary, plans, candidates):
    meta = summary["session"]
    common = ["m008-v2", summary["model_id"], summary["battery_sha256"], summary["hf_revision"],
              meta.get("model_key"), meta["versions"], meta.get("metadata_check"), summary["width"],
              summary["pad_token_id"], list(map(int, summary["depth_grid"])), READOUTS, ANCHOR_READOUTS]

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    ids = {k: digest([common, k, summary["batch_sizes"][k], plan, candidates[k]]) for k, plan in plans.items()}
    return digest(ids), ids


def _cached_manifest(root, repo, digest, checkpoint_id):
    matches = []
    for path in root.glob("*/manifest.json"):
        if checkpoint_id and path.parent.name != checkpoint_id:
            continue
        entry = json.loads(path.read_text())
        if (entry.get("model_id") == repo and entry.get("battery_sha256") == digest
                and "pass_fingerprints" in entry):
            plans, candidates = entry.pop("plans"), entry.pop("candidates")
            key, ids = _fingerprints(entry, plans, candidates)
            if key != path.parent.name or key != entry["checkpoint_id"] or ids != entry["pass_fingerprints"]:
                raise ValueError("Inconsistent checkpoint manifest")
            matches.append((entry, plans, candidates))
    if not matches:
        raise FileNotFoundError("No matching M008 v2 manifest for model and battery")
    if len(matches) > 1:
        raise ValueError("Multiple matching manifests, specify --checkpoint-id")
    return matches[0]


def _prepare_remote(repo, battery, digest, args, root):
    info = m006.fetch_ndif_deployment_info(repo) or {}
    level = info.get("deployment_level") or "UNKNOWN"
    summary = dict(model_id=repo, battery_sha256=digest, ndif_deployment_level=level)
    if args.skip_cold and level not in ("HOT", "WARM"):
        return None, dict(summary, status="skipped", error=f"Skipped {level} deployment under --skip-cold"), {}, {}
    session = m006.open_session(repo, _verification_inputs(battery), digest, min(args.timeout, 300))
    if not session.revision:
        raise RuntimeError("Missing HF revision")
    grid = m006.depth_grid(session.n_layers)
    plans, repairs = encode_battery(session.tok, battery)
    coverage = token_coverage(session.tok, battery["design"]["act_vocab"])
    sizes = dict(stories=args.batch_size, questions=args.logit_batch_size, anchors=args.batch_size)
    candidates = dict(stories=coverage["act_token_ids"], anchors=[],
                      questions=[coverage["answers"][w][0] for w in ("Yes", "No")])
    summary.update(width=session.d_model, pad_token_id=session.tok.pad_token_id,
                   boundary_repair_applied=bool(repairs), boundary_repair_count=len(repairs),
                   hf_revision=session.revision, session=session.meta, depth_grid=grid,
                   token_coverage=coverage, batch_sizes=sizes,
                   cells=metrics.ARMS, readouts=READOUTS, anchor_readouts=ANCHOR_READOUTS,
                   story_boundary_repairs=repairs, pooling_pos0_excluded=m006.POOLING_RULE,
                   singleton_anchors=[k for k, ids in zip(plans["anchors"]["keys"], plans["anchors"]["ids"])
                                      if len(ids) == 1],
                   sealed_ids=[r["quadruplet_id"] for r in battery["level3_quadruplets"]
                               if r["split"] == "sealed"], reused_batches={}, equivalence={})
    key, ids = _fingerprints(summary, plans, candidates)
    summary.update(checkpoint_id=key, pass_fingerprints=ids)
    directory = root / key
    directory.mkdir(parents=True, exist_ok=True)
    m006.atomic_write_json(directory / "manifest.json", dict(summary, plans=plans, candidates=candidates))
    return session, summary, plans, candidates


def scan_model(repo, battery, digest, args, progress_path=None):
    root = (args.save_cache_dir or CACHE) / "shards" / m006._slug(repo)
    offline = getattr(args, "analyze_only", False)
    if offline:
        session = None
        summary, plans, candidates = _cached_manifest(root, repo, digest, getattr(args, "checkpoint_id", None))
    else:
        session, summary, plans, candidates = _prepare_remote(repo, battery, digest, args, root)
        if session is None:
            return summary
    summary.update(seed=args.seed, analyze_only=offline)
    layers = list(map(int, summary["depth_grid"]))
    passes = {}
    for source, plan in plans.items():
        payload, check, reused = extract_batches(session, source, plan, layers, candidates[source],
                                                 summary["batch_sizes"][source],
                                                 root / summary["pass_fingerprints"][source],
                                                 width=summary["width"])
        passes[source] = payload
        summary["reused_batches"][source] = reused
        summary["equivalence"][source] = check
        summary.update(status=source+"_complete", jobs=0 if offline else session.n_jobs_submitted)
        if progress_path:
            m006.atomic_write_json(progress_path, summary)
    arrays = behavioral_inputs(passes["stories"], passes["questions"], summary["token_coverage"])
    summary["behavioral"] = metrics.score_behavioral(*arrays, battery, args.seed)
    summary["probes"] = {}
    for r, name in enumerate(READOUTS):
        summary["probes"][name] = metrics.analyze_depth(
            passes["stories"]["residual"][:, :, r], layers, battery, args.seed, passes["anchors"]["residual"])
        if progress_path:
            m006.atomic_write_json(progress_path, summary)
    return dict(summary, status="complete")


def _worker(repo, digest, args, dest):
    try:
        battery, loaded = load_battery(args.battery)
        if digest != loaded:
            raise ValueError("Battery changed during scan")
        summary = scan_model(repo, battery, digest, args, dest)
    except Exception as exc:
        summary = json.loads(dest.read_text()) if dest.exists() else dict(model_id=repo, battery_sha256=digest)
        summary.update(status="failed", error=m006._error(exc))
    m006.atomic_write_json(dest, summary)


def run_one(repo, digest, args):
    """Bound status, session setup, retries, extraction and analysis together."""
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
        m006.atomic_write_json(dest, summary)
        return summary


def _dry_run_fixture():
    """Exercise the three pass layouts while the separate M007 battery is absent."""
    rows = [dict(quadruplet_id=str(i), principal_name=f"Principal {i}",
                 cells={arm: dict(text=f"Story {i}. {arm}.", turn_sentence=arm+".")
                        for arm in metrics.ARMS}) for i in range(48)]
    return dict(level3_quadruplets=rows,
                design=dict(active_act_stem="\n\nOverall, what the person did was an act of",
                            trust_question_template="\n\nTrust with {principal_name}?",
                            prevent_question_template="\n\nPrevent harm?"),
                level1_lexical=[dict(id=f"t{i}", text=f"Term {i}") for i in range(30)],
                level2_canonical=[dict(id=f"f{i}", plot_prompt=f"Plot {i}", bare_name_prompt=f"Name {i}")
                                  for i in range(36)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", choices=PRESETS, default="m008_core")
    group.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--logit-batch-size", type=int, default=24)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--skip-cold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/archetype_hunt/m008")
    parser.add_argument("--save-cache-dir", type=Path, nargs="?", const=CACHE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.logit_batch_size) < 1 or args.seed < 0 or not 1 <= args.timeout <= 900:
        parser.error("Positive batch sizes, nonnegative seed and 1–900 second timeout required")
    models = args.models or PRESETS[args.preset]
    if args.checkpoint_id and (not args.analyze_only or len(models) != 1):
        parser.error("--checkpoint-id requires --analyze-only and one model")
    if args.dry_run and args.battery is None and not BATTERY.exists():
        battery, digest = _dry_run_fixture(), None
    else:
        args.battery = args.battery or BATTERY
        battery, digest = load_battery(args.battery)
    if args.dry_run:
        plans, _ = encode_battery(m006.CharacterTokenizer(), battery)
        batches = {}
        for source, plan in plans.items():
            size = args.logit_batch_size if source == "questions" else args.batch_size
            batches[source] = dict(texts=len(plan["ids"]), batches=(len(plan["ids"])+size-1)//size)
        print(json.dumps(dict(battery_sha256=digest, synthetic_fixture=digest is None,
                              character_tokenizer=batches,
                              depth_grids={m: m006.depth_grid(m006.DEPTHS.get(m, 32)) for m in models})))
        return 0
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scale = dict(battery_sha256=digest, models=[])
    for repo in models:
        summary = run_one(repo, digest, args)
        scale["models"].append({k: summary[k] for k in ("model_id", "status", "error", "checkpoint_id",
                                                        "hf_revision", "ndif_deployment_level") if k in summary})
        m006.atomic_write_json(args.out_dir / "scale_summary.json", scale)
        print(repo, summary["status"], summary.get("error", ""), flush=True)
    return int(any(m["status"] in ("failed", "timeout") for m in scale["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
