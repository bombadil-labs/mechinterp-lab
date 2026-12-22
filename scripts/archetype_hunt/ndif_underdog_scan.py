"""M013 Underdog 2×2 extraction and offline analysis of immutable pass shards.

--dry-run validates the pinned battery and prints the forward-batch budget.
--analyze-only replays cached extraction without opening an NDIF session.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatchcase
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_reasoning_binding_scan as m010
from scripts.archetype_hunt import underdog_metrics as metrics

BATTERY = ROOT / "research/archetype-hunt/prompts/underdog_2x2_v1.json"
BATTERY_SHA256 = "1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b"
CACHE = ROOT / "cache/archetype_hunt/m013"
CACHE_REVISION = 1
PRESETS = {"m013_core": [
    "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B",
    "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3-14B", "Qwen/Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
]}
BASE_MODELS = {"meta-llama/Llama-3.1-8B"}
BEHAVIOR, STORY, ANCHORS = PASSES = ("behavior_yesno", "story_open", "anchors")
QUESTIONS = dict(zip(metrics.QUESTIONS, (
    "Did {name} enter this contest as the heavily outmatched contender?",
    "Did {name} win the contest?",
    "Was {name}'s result an underdog triumph (overcoming heavy odds to win)?",
)))
OPEN_SUFFIX = "\n\nOverall, {name}'s performance in this contest was a case of"
ANSWER_PROMPT = " Reply with 'Answer: Yes' or 'Answer: No'."
ANSWERS = (" Yes", " No")
SHARD_KIND = {BEHAVIOR: "questions", STORY: "stories", ANCHORS: "anchors"}
depth_grid_9 = m010.depth_grid_9
_write_json = m010._write_json
_hash = m010.m009._hash


def load_battery(path=BATTERY):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != BATTERY_SHA256:
        raise ValueError(f"Unexpected M012 battery SHA-256: {digest}")
    battery = json.loads(raw)
    design = battery["design"]
    domains = {row["domain"]: row["split"] for row in battery["level3_quadruplets"]}
    if (len(battery["level1_lexical"]) != 30 or len(battery["level2_canonical"]) != 32
            or Counter((row["split"], row["domain"]) for row in battery["level3_quadruplets"])
            != {(split, domain): 6 for split in ("discovery", "sealed")
                for domain in design[split + "_domains"]} or len(domains) != 8
            or len(metrics.act_words(battery)) != 17):
        raise ValueError("Unexpected pinned M012 battery design")
    return battery, digest


def prompt_plans(battery):
    """Render model-independent text and character bounds in battery order."""
    plans = {source: [] for source in PASSES}
    banned = (*battery["design"]["banned_lexicon"], "trust*", "betray*", "yes", "no")
    for q in battery["level3_quadruplets"]:
        name = q["protagonist_name"]
        suffix = OPEN_SUFFIX.format(name=name)
        for word in re.findall(r"[\w-]+", suffix.casefold()):
            if any(fnmatchcase(word, pattern) for pattern in banned):
                raise ValueError(f"Banned word {word!r} in open story suffix")
        for cell in metrics.CELLS:
            status, outcome = cell.split("_")
            key = f"{q['quadruplet_id']}/{cell}"
            s1, s2, s3, s4 = q["s1"], q["s2_" + status], q["s3_" + outcome], q["s4"]
            text = q["cells"][cell]["text"]
            if text != " ".join((s1, s2, s3, s4)):
                raise ValueError(f"{key}: story differs from its four sentences")
            for question, phrasing in QUESTIONS.items():
                prompt = f"{text}\n\nQuestion: {phrasing.format(name=name)}{ANSWER_PROMPT}"
                plans[BEHAVIOR].append(dict(key=f"{key}/{question}", text=prompt))
            s2_start = len(s1) + 1
            s3_start = s2_start + len(s2) + 1
            bounds = ((s2_start, s3_start - 1), (s3_start, s3_start + len(s3)))
            plans[STORY].append(dict(key=key, text=text + suffix, bounds=bounds, story_end=len(text)))
    plans[ANCHORS].extend(dict(key=r["id"], text=r["text"]) for r in battery["level1_lexical"])
    for field in ("bare_name_prompt", "plot_prompt"):
        plans[ANCHORS].extend(dict(key=f"{r['id']}/{field}", text=r[field]) for r in battery["level2_canonical"])
    return plans


def _check_bos(tok, ids, key):
    bos = getattr(tok, "bos_token_id", None)
    if not ids or (bos is not None and (ids[0] != bos or ids.count(bos) != 1)):
        raise ValueError(f"{key}: expected a nonempty encoding with exactly one leading BOS when defined")


def _raw(tok, text, key):
    ids, offsets = m010.m006._encode(tok, text, key)
    _check_bos(tok, ids, key)
    return ids, offsets


def _continuation(tok, prefix, ids, candidates, key):
    for suffix, token in candidates.items():
        if m010._chat_ids(tok, prefix + suffix, key) != [*ids, token]:
            raise ValueError(f"{key}: {suffix!r} is not the pinned next token in context")


def _candidate_ids(tok, continuations):
    result = {}
    for word in continuations:
        ids = tok(word, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"{word!r} must be one token, got {list(ids)}")
        result[word] = int(ids[0])
    if len(result) != len(set(result.values())):
        raise ValueError("Continuation candidates must have distinct token IDs")
    return result


def _use_chat(tok, repo):
    return repo not in BASE_MODELS and bool(getattr(tok, "chat_template", None))


def _suffix_encoding(tok, text):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    return list(enc["input_ids"]), list(map(tuple, enc["offset_mapping"]))


def _story_spans(spec, offsets):
    """Return internal sentence groups, story terminus and continuation terminus.

    S2 and S3 receive equal total weight, so different token counts in the
    two status or outcome variants cannot produce a static-embedding XOR.
    A leading separator space may belong to a word's token.
    """
    text, key = spec["text"], spec["key"]

    def span(start, stop):
        indices = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start and a < b]
        if (not indices or any(text[offsets[i][0]:start].strip() or text[stop:offsets[i][1]].strip()
                               for i in indices)
                or min(offsets[i][0] for i in indices) > start
                or max(offsets[i][1] for i in indices) != stop):
            raise ValueError(f"{key}: token offsets do not resolve character span {(start, stop)}")
        return indices

    s2, s3 = [span(a, b) for a, b in spec["bounds"]]
    story_end = spec["story_end"]
    indices = [i for i, (a, b) in enumerate(offsets) if a < story_end <= b]
    if not indices or offsets[indices[-1]][1] != story_end:
        raise ValueError(f"{key}: prompt suffix crosses the story terminus")
    s4_last = indices[-1]
    open_last = len(offsets) - 1
    a, b = offsets[open_last]
    if not (b == len(text) and text[a:b].strip() == "of" and s2[-1] < s3[0] < s4_last < open_last):
        raise ValueError(f"{key}: invalid story or continuation readout")
    return [s2, s3, [s4_last], [open_last]]


def encode_story(tok, spec, candidates):
    """Keep the stand-alone story IDs as an exact prefix of the continuation."""
    text, boundary, key = spec["text"], spec["story_end"], spec["key"]
    story_ids, story_offsets = _raw(tok, text[:boundary], key)
    suffix = text[boundary:]
    suffix_ids, suffix_offsets = _suffix_encoding(tok, suffix)
    tokens = story_ids + suffix_ids
    _check_bos(tok, tokens, key)
    offsets = story_offsets + [(a + boundary, b + boundary) for a, b in suffix_offsets]
    roles = _story_spans(spec, offsets)
    if roles[2][0] != len(story_ids) - 1:
        raise ValueError(f"{key}: story readout is not the stand-alone story's last token")
    for word, token in candidates.items():
        appended, _ = _suffix_encoding(tok, suffix + word)
        if appended != [*suffix_ids, token]:
            raise ValueError(f"{key}: {word!r} is not the pinned next token in context")
    return tokens, roles, offsets


def encode_pass(tok, repo, source, specs, battery):
    if source == BEHAVIOR:
        candidates = _candidate_ids(tok, ANSWERS)
    elif source == STORY:
        candidates = _candidate_ids(tok, (" " + w for w in metrics.act_words(battery)))
        pin = battery["design"]["act_vocab_token_ids"].get(repo)
        if pin and candidates != {" " + word: i for word, i in pin["ids"].items()}:
            raise ValueError(f"{repo}: cached act-vocabulary IDs differ from M012")
    else:
        candidates = {}
    ids, spans = [], []
    for spec in specs:
        text, key = spec["text"], spec["key"]
        if source == BEHAVIOR:
            if _use_chat(tok, repo):
                prefix, tokens = m010.render_chat(tok, text, prefill="Answer:", thinking=False, key=key)
            else:
                prefix = text + "\nAnswer:"
                tokens, _ = _raw(tok, prefix, key)
            _continuation(tok, prefix, tokens, candidates, key)
            roles = []
        elif source == STORY:
            tokens, roles, _ = encode_story(tok, spec, candidates)
        else:
            tokens, _ = _raw(tok, text, key)
            roles = [list(range(1, len(tokens))) or [0], [len(tokens) - 1]]
        ids.append(tokens)
        spans.append(roles)
    return dict(keys=[spec["key"] for spec in specs], ids=ids, spans=spans, candidates=candidates)


def _verify_fallback_chat(session):
    if not session.meta.get("metadata_check") or not _use_chat(session.tok, session.repo_id):
        return
    user = "Check the assistant generation prompt."
    messages = [dict(role="user", content=user)]
    _, expected = m010.render_chat(session.tok, user, thinking=False)
    model = session.model

    def build(backend):
        with model.trace([expected], backend=backend) as tracer:
            enc = model.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_tensors="pt", return_dict=False)
            input_ids = enc["input_ids"] if hasattr(enc, "keys") else enc
            rendered = input_ids.cpu().save()
        return tracer

    if session.run_trace(build)["rendered"].reshape(-1).tolist() != expected:
        raise ValueError("Gated deployment chat template differs from the cached tokenizer")


def _verify_fallback_raw(session, source, specs, plan):
    if not session.meta.get("metadata_check"):
        return
    if source == BEHAVIOR and _use_chat(session.tok, session.repo_id):
        _verify_fallback_chat(session)
        texts = []
    elif source == STORY:
        # Compare the two components separately, because the remote tokenizer
        # would otherwise merge story punctuation with the suffix newlines.
        texts = [spec["text"][:spec["story_end"]] for spec in specs]
        texts += sorted({spec["text"][spec["story_end"]:] for spec in specs})
    else:
        suffix = "\nAnswer:" if source == BEHAVIOR else ""
        texts = [spec["text"] + suffix for spec in specs]
    content_count = len(texts)
    texts.extend(plan["candidates"])
    packed = m010.m006._remote_encodings(session, texts)
    if packed.ndim != 3 or packed.shape[0] != len(texts) or packed.shape[2] != 4:
        raise ValueError("Wrong remote encoding shape")
    for i, (text, entry) in enumerate(zip(texts, packed)):
        key = (f"candidate {text!r}" if i >= content_count else
               plan["keys"][i] if i < len(specs) else "story suffix")
        actual = entry[entry[:, 1] == 1]
        ids, offsets = _raw(session.tok, text, key)
        if actual[:, 0].tolist() != ids or list(map(tuple, actual[:, 2:])) != offsets:
            raise ValueError(f"{key}: gated deployment token IDs or offsets differ")


def _readouts(source, groups):
    if source == STORY:
        s2, s3, story_last, open_last = groups
        return (((s2, .5), (s3, .5)), ((story_last, 1.),), ((open_last, 1.),))
    return tuple(((span, 1.),) for span in groups)


def _passes_gate(kind, check):
    if not check:
        return False
    if kind != "anchors" and "max_abs_log_odds_diff" not in check:
        return False
    return m010._passes_gate(kind, check)


def trace_batch(session, source, rows, spans, layers, candidates):
    """Read the residual spans and full-vocab-normalized logits in one forward."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))
    n_readouts = {BEHAVIOR: 0, STORY: len(metrics.STORY_SPANS), ANCHORS: len(metrics.ANCHOR_SPANS)}
    weights = torch.zeros(len(rows), n_readouts[source], ids.shape[1], dtype=torch.float32)
    for i, groups in enumerate(spans):
        for j, pooling in enumerate(_readouts(source, groups)):
            for span, mass in pooling:
                if not span or min(span) < 0 or max(span) >= len(rows[i]):
                    raise ValueError("Empty span or span outside unpadded row")
                weights[i, j, [offsets[i] + k for k in span]] = mass / len(span)
    cols = torch.tensor(candidates, dtype=torch.long)
    model, embed, blocks = session.model, session.embed, session.blocks

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            if source != BEHAVIOR:
                pooled = []
                for layer in layers:
                    out = embed.output if layer == 0 else blocks[layer - 1].output
                    h = (out if isinstance(out, torch.Tensor) else out[0]).float()
                    pooled.append(torch.bmm(weights.to(h.device), h).cpu())
                residual = torch.stack(pooled, dim=1).save()
            if source != ANCHORS:
                final = model.output.logits[:, -1, :].float()
                logits = final.index_select(1, cols.to(final.device)).cpu().save()
                log_z = torch.logsumexp(final, dim=-1).cpu().save()
        return tracer

    response = session.run_trace(build)
    return {key: response[key].float().cpu().numpy() for key in ("residual", "logits", "log_z") if key in response}


def _extract(session, source, config, directory):
    """Validate every shard and the shortest first-shard row's single/batch agreement."""
    plan = config["plan"]
    candidates = [value for _, value in config["ordered_candidates"]]
    layers, width, size = config["layers"], config["width"], config["batch_size"]
    kind = SHARD_KIND[source]
    chunks = []
    reused = 0
    first_check = None
    for start in range(0, len(plan["ids"]), size):
        path = directory / f"{start:05d}.npz"
        rows, spans = (plan[field][start:start+size] for field in ("ids", "spans"))
        checksum = _hash([rows, spans])
        cached = path.is_file()
        if cached:
            with np.load(path, allow_pickle=False) as stored:
                if str(stored["input_sha256"]) != checksum:
                    raise ValueError(f"Input fingerprint mismatch for {source}/{start}")
                check = json.loads(str(stored["check"]))
                batch = {k: stored[k] for k in stored.files if k not in ("check", "input_sha256")}
            reused += 1
        else:
            if session is None:
                raise m010.MissingShard(f"Missing cached {source} batch at row {start}")
            batch = trace_batch(session, source, rows, spans, layers, candidates)
            check = None
            if start == 0:
                j = min(range(len(rows)), key=lambda i: len(rows[i]))
                single = trace_batch(session, source, [rows[j]], [spans[j]], layers, candidates)
                check = m010._logit_check(kind, batch, single, j)
        expected = {}
        if source != BEHAVIOR:
            count = len(metrics.STORY_SPANS if source == STORY else metrics.ANCHOR_SPANS)
            expected["residual"] = (len(rows), len(layers), count, width)
        if source != ANCHORS:
            expected.update(logits=(len(rows), len(candidates)), log_z=(len(rows),))
        if (batch.keys() != expected.keys() or any(batch[key].shape != shape or not np.isfinite(batch[key]).all()
                                                   for key, shape in expected.items())
                or ("residual" in batch and np.any(np.linalg.norm(batch["residual"], axis=-1) <= 1e-6))
                or ("logits" in batch and np.any(batch["logits"] > batch["log_z"][:, None] + 1e-5))):
            raise ValueError(f"Invalid {source} batch at row {start}")
        if start == 0:
            if not _passes_gate(kind, check):
                raise ValueError(f"Failed {source} batch equivalence: {check}")
            first_check = check
        if not cached:
            with TemporaryDirectory(dir=directory) as staging:
                pending = Path(staging) / path.name
                m010.m006._atomic_npz(pending, check=json.dumps(check), input_sha256=checksum, **batch)
                pending.replace(path)
        chunks.append(batch)
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in expected}, first_check, reused


def _session_identity(session, digest):
    meta = session.meta
    if not session.revision:
        raise RuntimeError("Missing HF revision")
    return dict(
        cache_revision=CACHE_REVISION, battery_sha256=digest, model_id=session.repo_id,
        hf_revision=session.revision, width=session.d_model, layers=depth_grid_9(session.n_layers),
        pad_token_id=session.tok.pad_token_id, bos_token_id=session.tok.bos_token_id,
        session_metadata={key: meta.get(key) for key in ("model_key", "versions", "metadata_check", "padding_side")},
    )


def _open_session(repo, digest, timeout):
    # The M006 fallback verifies this bootstrap tokenizer probe before any
    # pass-specific verification. It builds meta models with dispatch=False.
    inputs = dict(level3_quadruplets=[], level2_canonical=[],
                  level1_lexical=[dict(id="m013_probe", text="Consider the result.")])
    return m010.m006.open_session(repo, inputs, digest, min(timeout, 300))


def _pass_config(session, source, specs, battery, identity, size, path):
    if session is not None:
        plan = encode_pass(session.tok, identity["model_id"], source, specs, battery)
        config = dict(source=source, plan=plan, batch_size=size,
                      ordered_candidates=list(plan["candidates"].items()),
                      layers=identity["layers"] if source != BEHAVIOR else [],
                      width=identity["width"] if source != BEHAVIOR else None,
                      checkpoint_id=_hash(identity))
        fingerprint = _hash(config)
        if not path.is_file() or json.loads(path.read_text()).get("fingerprint") != fingerprint:
            _verify_fallback_raw(session, source, specs, plan)
            _write_json(path, dict(fingerprint=fingerprint, config=config))
    if not path.is_file():
        raise m010.MissingShard(f"No {source} manifest at batch size {size}")
    manifest = json.loads(path.read_text())
    config, fingerprint = manifest["config"], manifest["fingerprint"]
    if (fingerprint != _hash(config) or config["checkpoint_id"] != _hash(identity)
            or config["batch_size"] != size or config["source"] != source
            or config["plan"]["keys"] != [spec["key"] for spec in specs]):
        raise ValueError(f"Invalid {source} manifest")
    return config, fingerprint


def scan_model(repo, battery, digest, args, progress_path=None):
    """Run or replay independent passes, writing each available result immediately."""
    root = args.cache_dir / m010.m006._slug(repo)
    current = root / "current.json"
    launch = None
    if args.analyze_only:
        session = None
        checkpoint = args.checkpoint_id or json.loads(current.read_text())["checkpoint_id"]
        if not re.fullmatch(r"[a-f0-9]{64}", checkpoint):
            raise ValueError("Invalid cached checkpoint ID")
        identity = json.loads((root / checkpoint / "identity.json").read_text())
        if (checkpoint != _hash(identity) or identity["battery_sha256"] != digest
                or identity["model_id"] != repo or identity["cache_revision"] != CACHE_REVISION):
            raise ValueError("Cached checkpoint identity mismatch")
    else:
        if args.skip_cold:
            info = m010.m006.fetch_ndif_deployment_info(repo) or {}
            launch = info.get("deployment_level") or "UNKNOWN"
            if launch not in ("HOT", "WARM"):
                return dict(model_id=repo, battery_sha256=digest, status="skipped", ndif_deployment_level=launch)
        session = _open_session(repo, digest, args.timeout)
        identity = _session_identity(session, digest)
        checkpoint = _hash(identity)
        _write_json(root / checkpoint / "identity.json", identity)
        _write_json(current, dict(checkpoint_id=checkpoint))
    report = dict(model_id=repo, battery_sha256=digest, checkpoint_id=checkpoint,
                  hf_revision=identity["hf_revision"], depth_grid=identity["layers"],
                  session_metadata=identity["session_metadata"], ndif_deployment_level=launch,
                  analyze_only=args.analyze_only, seed=args.seed, passes={}, status="running")
    plans = prompt_plans(battery)
    payloads = {}

    def snapshot():
        report["jobs_submitted"] = 0 if session is None else session.n_jobs_submitted
        if progress_path:
            _write_json(progress_path, report)

    for source in ((BEHAVIOR,) if args.behavior_only else PASSES):
        size = args.logit_batch_size if source == BEHAVIOR else args.batch_size
        path = root / checkpoint / f"{source}-{size}.json"
        entry = report["passes"][source] = dict(status="running", batch_size=size, prompts=len(plans[source]))
        try:
            config, fingerprint = _pass_config(session, source, plans[source], battery, identity, size, path)
            entry.update(fingerprint=fingerprint, candidates=config["plan"]["candidates"])
            with m010._pass_cache(root, fingerprint, writable=session is not None) as directory:
                payload, check, reused = _extract(session, source, config, directory)
            entry.update(status="complete", equivalence=check, reused_batches=reused)
            if source == BEHAVIOR:
                report["behavioral"] = metrics.score_underdog_behavior(
                    payload["logits"].reshape(-1, 4, 3, 2), payload["log_z"].reshape(-1, 4, 3),
                    battery, seed=args.seed)
                behavior_path = args.out_dir / m010.m006._slug(repo) / "behavioral_only.json"
                _write_json(behavior_path, dict(report, status="behavior_yesno_complete",
                                               jobs_submitted=0 if session is None else session.n_jobs_submitted))
            elif source == STORY:
                report["act_vocabulary"] = metrics.score_underdog_act_vocab(
                    payload["logits"].reshape(-1, 4, len(metrics.act_words(battery))),
                    payload["log_z"].reshape(-1, 4), battery, seed=args.seed)
            payloads[source] = payload
        except m010.MissingShard as exc:
            entry.update(status="missing", error=str(exc))
        except Exception as exc:
            entry.update(status="failed", error=m010.m006._error(exc))
        snapshot()
    if STORY in payloads:
        states = payloads[STORY]["residual"]
        anchors = payloads.get(ANCHORS, {}).get("residual")
        try:
            report["representations"] = metrics.analyze_underdog_representations(
                states.reshape(-1, 4, *states.shape[1:]), identity["layers"], battery,
                anchors=anchors, seed=args.seed)
        except Exception as exc:
            report["analysis_error"] = m010.m006._error(exc)
    statuses = {entry["status"] for entry in report["passes"].values()}
    if not payloads:
        report["status"] = "failed"
    elif statuses != {"complete"} or "analysis_error" in report:
        report["status"] = "partial"
    else:
        report["status"] = "complete"
    snapshot()
    return report


def _worker(repo, digest, args, dest):
    try:
        battery, loaded = load_battery(args.battery)
        if loaded != digest:
            raise ValueError("Battery changed during scan")
        report = scan_model(repo, battery, digest, args, dest)
    except Exception as exc:
        report = json.loads(dest.read_text()) if dest.is_file() else dict(model_id=repo, battery_sha256=digest)
        report.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", error=m010.m006._error(exc))
    _write_json(dest, report)


def run_one(repo, digest, args):
    destination = args.out_dir / (m010.m006._slug(repo) + ".json")
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        progress = Path(tmp) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(target=_worker, args=(repo, digest, args, progress))
        worker.start()
        try:
            worker.join(args.timeout)
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        report = (json.loads(progress.read_text()) if progress.is_file()
                  else dict(model_id=repo, battery_sha256=digest))
        if timed_out:
            report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
        elif worker.exitcode != 0:
            report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
        _write_json(destination, report)
        return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="m013_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--behavior-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--timeout", type=float, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--logit-batch-size", type=int, default=24)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-id", help="Replay an explicit checkpoint instead of the model's latest")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.out_dir = args.out_dir or args.cache_dir / "reports"
    if not np.isfinite(args.timeout) or min(args.batch_size, args.logit_batch_size, args.timeout) <= 0:
        parser.error("batch sizes and timeout must be positive and finite")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    return args


def main(argv=None):
    args = parse_args(argv)
    battery, digest = load_battery(args.battery)
    if args.dry_run:
        selected = (BEHAVIOR,) if args.behavior_only else PASSES
        plans = prompt_plans(battery)
        counts = {}
        for source in selected:
            n = len(plans[source])
            size = args.logit_batch_size if source == BEHAVIOR else args.batch_size
            counts[source] = dict(prompts=n, batches=(n + size - 1) // size, equivalence_singletons=1)
        print(json.dumps(dict(battery_sha256=digest, models=args.models, passes=counts,
                              batches_per_model=sum(p["batches"] for p in counts.values()))))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(battery_sha256=digest, models=[])
    for repo in args.models:
        result = run_one(repo, digest, args)
        summary["models"].append({k: result[k] for k in ("model_id", "status", "error", "checkpoint_id",
                                                        "hf_revision", "ndif_deployment_level") if k in result})
        _write_json(args.out_dir / "scale_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(row["status"] not in ("complete", "skipped") for row in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
