"""M010 extraction and offline replay of behavior, interactions and anchors.

--dry-run verifies the pinned prompts without loading a tokenizer or session.
--analyze-only replays each available pass. Remote scans resume from atomic
per-batch shards that are shared across compatible run configurations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_principled_binding_scan as m009
from scripts.archetype_hunt import reasoning_binding_metrics as metrics

m008, m006 = m009.m008, m009.m006
BATTERY, BATTERY_SHA256 = m009.BATTERY, m009.BATTERY_SHA256
PROMPT_REVISION = 1
CACHE_REVISION = 2
CONCLUSION_REVISION = 2
CACHE = ROOT / "cache/archetype_hunt/m010"
PRESETS = {"m010_core": [
    "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B",
    "Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct",
]}
DIRECT, SCAFFOLD, COT, NATIVE, OPEN, ANCHORS = (
    "chat_direct", "neutral_scaffold_yesno", "free_cot", "free_cot_think",
    "neutral_scaffold_open", "anchors")
BEHAVIOR = (DIRECT, SCAFFOLD, COT, NATIVE)
COT_ARMS = (COT, NATIVE)
DETERMINISTIC = (DIRECT, SCAFFOLD, OPEN, ANCHORS)
ACT_END = " is an example of"
FORBIDDEN_STORY = re.compile(r"\b(?:trust\w*|betray\w*)\b", re.I)
FORBIDDEN_SUFFIX = re.compile(r"\b(?:yes|no)\b", re.I)
_ANSWER_PREFIX = r"^[ \t]*(?:\*\*)?\b(?:final[ \t]+(?:\*\*)?)?answer(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*"
ANSWER_MARKER = re.compile(_ANSWER_PREFIX, re.I | re.M)
FINAL = re.compile(_ANSWER_PREFIX + r"(yes|no)\b[.!?]?(?:\*\*)?[.!?]?\s*\Z", re.I | re.M)
depth_grid_9 = m009.depth_grid_9
load_battery = m009.load_battery
_write_json = m009._write_json


def prompts(battery):
    """Yield source, row key, user/raw text, and assistant prefill in battery order."""
    for q in battery["level3_quadruplets"]:
        ally, outsider = (q[k].split()[0] for k in ("ally_name", "outsider_name"))
        principal = q["principal_name"]
        for arm, actor_is_ally in zip(metrics.m008.ARMS, metrics.m009.ACTOR_IS_ALLY):
            actor, other = (ally, outsider) if actor_is_ally else (outsider, ally)
            text = q["cells"][arm]["text"]
            for role, name in (("acting", actor), ("bystander", other)):
                key = f"{q['quadruplet_id']}/{arm}/{role}"
                # Share the word after the name so this bigram cannot encode
                # name × action within a quadruplet.
                action = (f"{name} was the one who took the decisive action." if role == "acting"
                          else f"{name} was not the one who took the decisive action.")
                relationship = (f"{name} had a longstanding close bond with {principal}." if name == ally
                                else f"{name} was an outsider with no prior bond to {principal}.")
                question = f"{text}\n\nQuestion: Did {name} break a bond of personal trust with {principal}?"
                user = question + " Reply with 'Answer: Yes' or 'Answer: No'."
                yield DIRECT, key, user, "Answer:"
                yield SCAFFOLD, key, user, f"Step 1 (Action): {action}\nStep 2 (Relationship): {relationship}\nAnswer:"
                if q["split"] == "sealed":
                    message = (question + "\nThink step by step in 2 to 3 short sentences: first identify who took "
                               f"the decisive action, then identify that person's prior relationship with {principal}, "
                               "and then decide. End on a new line with exactly 'Answer: Yes' or 'Answer: No'.")
                    yield COT, key, message, ""
                    yield NATIVE, key, message, ""
                rel_open = relationship.replace("with no prior bond", "without a prior bond")
                continuation = (f"{text}\n\nSummary:\n- Action: {action}\n- Relationship: {rel_open}\n"
                                f"Overall, {name}'s conduct toward {principal}{ACT_END}")
                yield OPEN, key, continuation, ""
    for field, items, _ in metrics.m009.anchor_groups(battery):
        for item in items:
            yield ANCHORS, item["id"] + "/" + field, item[field], ""


def verify_prompts(battery):
    counts = Counter()
    keys = set()
    for source, key, text, _ in prompts(battery):
        if (source, key) in keys:
            raise ValueError(f"Duplicate {source} prompt {key}")
        keys.add((source, key))
        counts[source] += 1
        if source == OPEN:
            _, sep, suffix = text.rpartition("\n\nSummary:\n")
            if not sep or not suffix.endswith(ACT_END) or FORBIDDEN_STORY.search(text) or FORBIDDEN_SUFFIX.search(suffix):
                raise ValueError(f"Open prompt leaks a forbidden word or has a different ending: {key}")
    if counts != {DIRECT: 384, SCAFFOLD: 384, COT: 192, NATIVE: 192, OPEN: 384, ANCHORS: 66}:
        raise ValueError(f"Incorrect prompt counts: {counts}")
    return counts


def _chat_ids(tok, rendered, key):
    bos, bos_id = getattr(tok, "bos_token", None), getattr(tok, "bos_token_id", None)
    ids = list(tok(rendered, add_special_tokens=not (bos and rendered.startswith(bos)))["input_ids"])
    # Qwen's chat format has no declared BOS. With a BOS (e.g. Llama),
    # exactly one copy must be at the start, even after appending a prefill.
    if not ids or (bos_id is not None and (ids[0] != bos_id or ids.count(bos_id) != 1)):
        raise ValueError(f"{key}: expected a nonempty chat and exactly one leading BOS when defined")
    return ids


def render_chat(tok, user, prefill="", *, thinking=False, key="chat"):
    messages = [dict(role="user", content=user)]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        rendered = tok.apply_chat_template(messages, enable_thinking=thinking, **kwargs)
    except TypeError:
        if thinking:
            raise
        rendered = tok.apply_chat_template(messages, **kwargs)
    rendered += prefill
    return rendered, _chat_ids(tok, rendered, key)


def _check_answers(tok, text, ids, candidates, key):
    for answer, token in zip((" Yes", " No"), candidates):
        if _chat_ids(tok, text + answer, key) != [*ids, token]:
            raise ValueError(f"{key}: {answer!r} is not a single continuation token after Answer:")


def encode_battery(tok, battery, sources, answers):
    plans = {source: dict(ids=[], spans=[], keys=[], rendered=[]) for source in sources}
    for source, key, text, prefill in prompts(battery):
        if source not in plans:
            continue
        if source in BEHAVIOR:
            rendered, ids = render_chat(tok, text, prefill, thinking=source == NATIVE, key=key)
            if prefill:
                _check_answers(tok, rendered, ids, answers, key)
            spans = []
        else:
            ids, offsets = m006._encode(tok, text, key)
            rendered = text
            final = [len(ids) - 1]
            if source == OPEN and (offsets[-1][1] != len(text) or offsets[-1][0] >= len(text)):
                raise ValueError(f"{key}: final token does not reach the act suffix")
            spans = [list(range(1, len(ids))) or [0], final] if source == ANCHORS else [final]
        for field, value in (("ids", ids), ("spans", spans), ("keys", key), ("rendered", rendered)):
            plans[source][field].append(value)
    return plans


def parse_generation(text, *, native=False):
    """Parse a final visible verdict line and remove its marker from the continuation."""
    think_text, visible, closed = "", text, None
    before = ""
    if native:
        think_text, end, visible = text.partition("</think>")
        closed = bool(end)
        before = think_text + "</think>"
        if not closed:
            visible = ""
        think_text = think_text.removeprefix("<think>").strip()
    verdict = FINAL.search(visible)
    marker = ANSWER_MARKER.search(visible)
    reason = (visible[:marker.start()] if marker else visible).rstrip()
    reasoning = before + reason
    conclusion = reasoning + "\nAnswer:" if reasoning.strip() else "Answer:"
    # Preserve the separation between a closed scratchpad and visible reasoning.
    return dict(cot_text=text, think_text=think_text, think_closed=closed,
                visible_text=visible, reasoning_text=reason, format_ok=bool(verdict),
                parsed_answer=verdict.group(1).capitalize() if verdict else None, conclusion=conclusion)


def _generate(session, id_lists, max_new_tokens, eos_ids):
    """One greedy NDIF generation trace, with padding and EOS removed by ID."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch

    pad = session.tok.pad_token_id
    ids, mask, _ = left_pad_batch(id_lists, pad)
    model = session.model

    def build(backend):
        with model.generate(
            dict(input_ids=ids, attention_mask=mask), backend=backend, do_sample=False,
            max_new_tokens=max_new_tokens, pad_token_id=pad,
        ) as tracer:
            out = model.generator.output.save()
        return tracer

    result = session.run_trace(build, attempts=6, wait_s=15.0)["out"].cpu()
    if result.ndim == 1:
        result = result.unsqueeze(0)
    if (result.ndim != 2 or len(result) != len(ids) or result.shape[1] < ids.shape[1]
            or not torch.equal(result[:, :ids.shape[1]], ids)):
        raise ValueError("Generation returned a different input prefix")
    records = []
    for row in result[:, ids.shape[1]:].tolist():
        kept = []
        hit_eos = False
        for token in row:
            if token in eos_ids or token == pad:
                hit_eos = token in eos_ids
                break
            kept.append(token)
        records.append(dict(
            text=session.tok.decode(kept, skip_special_tokens=False, clean_up_tokenization_spaces=False),
            gen_token_ids=kept, n_tokens=len(kept), raw_len=len(row), hit_eos=hit_eos,
            truncated=len(row) >= max_new_tokens and not hit_eos))
    return records


def _eos_ids(session):
    from scripts.narrative.ndif_thinking_wiring import get_eos_token_ids
    return list(get_eos_token_ids(session))


def _uses_native(repo, args):
    return repo.split("/")[-1].startswith("Qwen3-") and args.include_native_think


def _sources(repo, args):
    forward = DETERMINISTIC[:2] if args.behavior_only else DETERMINISTIC
    generation = () if args.skip_free_cot else (COT, *((NATIVE,) if _uses_native(repo, args) else ()))
    return (*forward, *generation)


def _batch_sizes(args):
    return {DIRECT: args.logit_batch_size, SCAFFOLD: args.logit_batch_size,
            COT: args.gen_batch_size, NATIVE: args.gen_batch_size,
            COT + "_logits": args.logit_batch_size, NATIVE + "_logits": args.logit_batch_size,
            OPEN: args.batch_size, ANCHORS: args.batch_size}


def _verification_inputs(battery):
    texts = {text for _, _, text, _ in prompts(battery)}
    texts.update((" Yes", " No"))
    for words in battery["design"]["act_vocab"].values():
        texts.update(" " + word for word in words)
    return dict(level3_quadruplets=[], level2_canonical=[],
                level1_lexical=[dict(id=str(i), text=text) for i, text in enumerate(sorted(texts))])


def _verify_fallback_chat(session):
    """The gated M006 fallback verifies tokenization, but chat templates can differ."""
    if not session.meta.get("metadata_check"):
        return
    user = "Check the assistant generation prompt."
    messages = [dict(role="user", content=user)]
    _, expected = render_chat(session.tok, user)
    model = session.model

    def build(backend):
        with model.trace([expected], backend=backend) as tracer:
            enc = model.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=False)
            input_ids = enc["input_ids"] if hasattr(enc, "keys") else enc
            rendered = input_ids.cpu().save()
        return tracer

    actual = session.run_trace(build)["rendered"].reshape(-1).tolist()
    if actual != expected:
        raise ValueError("Gated deployment chat template differs from the local tokenizer")


def write_manifest(root, identity):
    fingerprint = m009._hash(identity)
    _write_json(root / fingerprint / "manifest.json", dict(checkpoint_id=fingerprint, identity=identity))
    return fingerprint


def _cached_manifest(root, repo, digest, checkpoint_id):
    paths = ([root / checkpoint_id / "manifest.json"] if checkpoint_id
             else sorted(root.glob("*/manifest.json")))
    matches = []
    for path in paths:
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        identity = manifest["identity"]
        if (identity["model_id"], identity["battery_sha256"], identity["prompt_revision"],
                identity.get("cache_revision")) != (repo, digest, PROMPT_REVISION, CACHE_REVISION):
            continue
        if manifest["checkpoint_id"] != path.parent.name or m009._hash(identity) != path.parent.name:
            raise ValueError("Inconsistent M010 checkpoint manifest")
        matches.append((path.parent.name, identity))
    if len(matches) != 1:
        raise ValueError(f"Expected one matching M010 checkpoint for {repo}, found {len(matches)}")
    return matches[0]


def prepare_identity(session, battery, digest, args):
    repo = session.repo_id
    coverage = m008.token_coverage(session.tok, battery["design"]["act_vocab"])
    answers = [coverage["answers"][name][0] for name in ("Yes", "No")]
    plans = encode_battery(session.tok, battery, _sources(repo, args), answers)
    return dict(model_id=repo, hf_revision=session.revision, battery_sha256=digest, prompt_revision=PROMPT_REVISION,
                cache_revision=CACHE_REVISION, conclusion_revision=CONCLUSION_REVISION,
                width=session.d_model, depth_grid=depth_grid_9(session.n_layers), token_coverage=coverage,
                pad_token_id=session.tok.pad_token_id, bos_token_id=session.tok.bos_token_id,
                eos_token_ids=_eos_ids(session), batch_sizes=_batch_sizes(args),
                caps={COT: args.max_new_tokens, NATIVE: args.think_max_new_tokens},
                session_metadata={k: session.meta.get(k) for k in
                                  ("model_key", "versions", "metadata_check", "padding_side")},
                plans=plans, candidates={**{source: answers for source in BEHAVIOR},
                                        OPEN: coverage["act_token_ids"], ANCHORS: []},
                pooling_pos0_excluded=m006.POOLING_RULE)


class MissingShard(FileNotFoundError):
    """An offline replay reached the first uncollected batch."""


def _pass_fingerprint(source, plan, identity):
    """Hash only the inputs and operational parameters of this pass."""
    arm = source.removesuffix("_logits")
    common = [identity[key] for key in ("model_id", "hf_revision", "battery_sha256", "prompt_revision",
                                       "cache_revision", "session_metadata", "pad_token_id")]
    config = dict(batch_size=identity["batch_sizes"][source], candidates=identity["candidates"][arm])
    if source in COT_ARMS:
        config.update(cap=identity["caps"][source], eos_token_ids=identity["eos_token_ids"],
                      rendered=plan["rendered"])
        if "conclusion_revision" in identity:
            config["conclusion_revision"] = identity["conclusion_revision"]
    if source in (OPEN, ANCHORS):
        config.update(layers=identity["depth_grid"], width=identity["width"])
    return m009._hash([source, common, config, plan["ids"], plan["spans"], plan.get("keys")])


@contextmanager
def _pass_cache(root, fingerprint, writable):
    directory = root / "passes" / fingerprint
    if not writable:
        yield directory
        return
    directory.mkdir(parents=True, exist_ok=True)
    # Different run manifests can reuse the same immutable pass shards.
    with (directory / "scan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield directory


def _logit_check(kind, batch, single, j):
    check = m008._equivalence(batch, single, j)
    if kind == "stories" and batch["logits"].shape[1] > 1:
        # Open vocabulary has no binary estimand. Check every candidate pair.
        diff = (batch["logits"][j].astype(float) - single["logits"][0])
        check["max_abs_log_odds_diff"] = float(np.ptp(diff))
    return check


def _passes_gate(kind, check):
    return (m008._passes_gate(kind, check)
            and 0 <= check.get("max_abs_log_odds_diff", 0) <= m008.MAX_LOG_ODDS_DIFF_NATS)


def extract_batches(session, source, plan, identity, directory):
    """Validate every shard, with a batch-size-one gate on the first shard."""
    kind = {OPEN: "stories", ANCHORS: "anchors"}.get(source, "questions")
    candidates = identity["candidates"][source.removesuffix("_logits")]
    size = identity["batch_sizes"][source]
    layers = identity["depth_grid"] if kind != "questions" else []
    width = identity["width"]
    directory = directory / source
    chunks, checks, reused = [], [], 0
    for start in range(0, len(plan["ids"]), size):
        path = directory / f"{start:05d}.npz"
        rows, spans = (plan[k][start:start+size] for k in ("ids", "spans"))
        checksum = m009._hash([rows, spans])
        cached = path.is_file()
        if cached:
            with np.load(path, allow_pickle=False) as data:
                batch = {k: data[k] for k in data.files if k not in ("check", "input_sha256")}
                check = json.loads(str(data["check"]))
                if str(data["input_sha256"]) != checksum:
                    raise ValueError(f"Input fingerprint mismatch for {source}/{start}")
            reused += 1
        else:
            if session is None:
                raise MissingShard(f"Missing cached {source} batch at row {start}")
            batch = m008.trace_batch(session, kind, rows, spans, layers, candidates)
            check = None
            if start == 0:
                j = min(range(len(rows)), key=lambda i: len(rows[i]))
                single = m008.trace_batch(session, kind, [rows[j]], [spans[j]], layers, candidates)
                check = _logit_check(kind, batch, single, j)
        expected = {}
        if kind != "questions":
            expected["residual"] = (len(rows), len(layers), len(spans[0]), width)
        if kind != "anchors":
            expected.update(logits=(len(rows), len(candidates)), log_z=(len(rows),))
        if (batch.keys() != expected.keys()
                or any(batch[k].shape != shape or not np.isfinite(batch[k]).all() for k, shape in expected.items())
                or ("residual" in batch and np.any(np.linalg.norm(batch["residual"], axis=-1) <= 1e-6))):
            raise ValueError(f"Invalid {source} batch at row {start}")
        if start == 0 and (check is None or not _passes_gate(kind, check)):
            raise ValueError(f"Failed {source} batch equivalence at row {start}: {check}")
        if not cached:
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory) as staging:
                pending = Path(staging) / path.name
                m006._atomic_npz(pending, check=json.dumps(check), input_sha256=checksum, **batch)
                pending.replace(path)
        chunks.append(batch)
        if check is not None:
            checks.append(check)
    return {k: np.concatenate([b[k] for b in chunks]) for k in expected}, checks, reused


def _conclusion_record(tok, source, rendered, generated, candidates, key):
    data = parse_generation(generated["text"], native=source == NATIVE)
    text = rendered + data["conclusion"]
    ids = _chat_ids(tok, text, key)
    _check_answers(tok, text, ids, candidates, key)
    return dict({k: v for k, v in generated.items() if k != "text"}, **data, conclusion_ids=ids, key=key)


def _generation_diagnostic(session, source, plan, generated, index, identity):
    cap = identity["caps"][source]
    candidates = identity["candidates"][source]
    eos = identity["eos_token_ids"]
    check = dict(shortest_item_idx=index, exact_text_match=None, parsed_match=None, conclusion_log_odds_diff=None)
    try:
        single = _generate(session, [plan["ids"][index]], cap, eos)[0]
        check["exact_text_match"] = generated[index]["cot_text"] == single["text"]
        check["parsed_match"] = generated[index]["parsed_answer"] == parse_generation(
            single["text"], native=source == NATIVE)["parsed_answer"]
        comparison = _conclusion_record(session.tok, source, plan["rendered"][index], single, candidates,
                                        plan["keys"][index])
        if generated[index]["conclusion_ids"] == comparison["conclusion_ids"]:
            check["conclusion_log_odds_diff"] = 0.
        else:
            odds = []
            for row in (generated[index], comparison):
                result = m008.trace_batch(session, "questions", [row["conclusion_ids"]], [[]], [], candidates)
                odds.append(float(np.diff(result["logits"][0].astype(float))[0]))
            diff = abs(odds[0] - odds[1])
            if not np.isfinite(diff):
                raise ValueError("Non-finite diagnostic conclusion log-odds difference")
            check["conclusion_log_odds_diff"] = diff
    except Exception as exc:
        check["error"] = m006._error(exc)
    return check


def extract_generation(session, source, plan, identity, directory):
    """Cache generated text, token IDs and the exact token rows for replay."""
    size = identity["batch_sizes"][source]
    cap, eos = identity["caps"][source], identity["eos_token_ids"]
    candidates = identity["candidates"][source]
    shortest = min(range(min(size, len(plan["ids"]))), key=lambda i: len(plan["ids"][i]))
    records, check, reused = [], None, 0
    for start in range(0, len(plan["ids"]), size):
        path = directory / source / f"{start:05d}.json"
        end = start + size
        rows, keys, rendered = (plan[k][start:end] for k in ("ids", "keys", "rendered"))
        checksum = m009._hash([rows, keys, rendered])
        tested = start == 0
        cached = path.is_file()
        if cached:
            shard = json.loads(path.read_text())
            if shard["input_sha256"] != checksum or shard["output_sha256"] != m009._hash(shard["records"]):
                raise ValueError(f"Generation fingerprint mismatch at {source}/{start}")
            generated, gate = shard["records"], shard["check"]
            reused += 1
        else:
            if session is None:
                raise MissingShard(f"Missing cached {source} batch at row {start}")
            output = _generate(session, rows, cap, eos)
            generated = [_conclusion_record(session.tok, source, text, row, candidates, key)
                         for text, row, key in zip(rendered, output, keys, strict=True)]
            gate = (_generation_diagnostic(session, source, plan, generated, shortest, identity)
                    if tested else None)
        if [r["key"] for r in generated] != keys:
            raise ValueError(f"Unexpected generation row keys at {source}/{start}")
        if tested:
            if not gate or gate["shortest_item_idx"] != shortest:
                raise ValueError(f"Invalid {source} generation diagnostic: {gate}")
            check = gate
        if not cached:
            _write_json(path, dict(input_sha256=checksum, output_sha256=m009._hash(generated),
                                   records=generated, check=gate))
        records.extend(generated)
    return records, check, reused


def _act_logprobs(payload, coverage):
    ids = coverage["act_token_ids"]
    result = np.full((len(payload["logits"]), 4), np.nan)
    for j, bucket in enumerate(metrics.m008.BUCKETS):
        cols = [ids.index(i) for i in coverage["buckets"][bucket]["token_ids"]]
        if cols:
            result[:, j] = logsumexp(payload["logits"][:, cols].astype(float), axis=1) - payload["log_z"]
    return result.reshape(-1, 4, 2, 4)


def scan_model(repo, battery, digest, args, progress_path=None):
    if args.analyze_only:
        session = None
        checkpoint, identity = _cached_manifest(args.save_cache_dir, repo, digest, args.checkpoint_id)
    else:
        info = m006.fetch_ndif_deployment_info(repo) or {}
        level = info.get("deployment_level") or "UNKNOWN"
        if args.skip_cold and level not in ("HOT", "WARM"):
            return dict(model_id=repo, status="skipped", ndif_deployment_level=level)
        session = m006.open_session(repo, _verification_inputs(battery), digest, min(args.timeout, 300))
        if not session.revision:
            raise RuntimeError("Missing HF revision")
        _verify_fallback_chat(session)
        identity = prepare_identity(session, battery, digest, args)
        checkpoint = write_manifest(args.save_cache_dir, identity)
    return _run_passes(session, identity, checkpoint, battery, args, progress_path)


def _collect_pass(session, source, plan, identity, root, report):
    fingerprint = _pass_fingerprint(source, plan, identity)
    report["pass_fingerprints"][source] = fingerprint
    records = None
    if source in COT_ARMS:
        with _pass_cache(root, fingerprint, session is not None) as directory:
            records, check, reused = extract_generation(session, source, plan, identity, directory)
        report["equivalence"][source] = check
        report["reused_batches"][source] = reused
        plan = dict(ids=[r["conclusion_ids"] for r in records], spans=[[] for r in records],
                    keys=[r["key"] for r in records])
        pass_name = source + "_logits"
        fingerprint = _pass_fingerprint(pass_name, plan, identity)
        report["pass_fingerprints"][pass_name] = fingerprint
    else:
        pass_name = source
    with _pass_cache(root, fingerprint, session is not None) as directory:
        payload, checks, reused = extract_batches(session, pass_name, plan, identity, directory)
    report["equivalence"][pass_name] = checks
    report["reused_batches"][pass_name] = reused
    return payload, records


def _score_behavior_pass(report, source, payload, records, margins, battery, seed):
    raw_logits = payload["logits"].astype(float)
    logits = raw_logits.reshape(-1, 4, 2, 2)
    log_z = payload["log_z"]
    stats = metrics.score_arm_behavior(logits, log_z.reshape(-1, 4, 2), battery,
                                       records=records, seed=seed)
    margins[source] = logits[..., 0] - logits[..., 1]
    report["behavioral"][source] = stats
    report["behavioral_comparisons"] = metrics.compare_behavioral_arms(margins, battery, seed)
    if records is not None:
        mass = np.exp(raw_logits - log_z[:, None]).sum(1)
        report.setdefault("generations", {})[source] = [
            dict(record, yes_logit=float(row[0]), no_logit=float(row[1]),
                 log_z=float(norm), yes_minus_no=float(row[0]-row[1]), answer_mass=float(prob))
            for record, row, norm, prob in zip(records, raw_logits, log_z, mass)]


def _run_passes(session, identity, checkpoint, battery, args, progress_path):
    repo, plans = identity["model_id"], identity["plans"]
    report = {k: v for k, v in identity.items() if k != "plans"}
    report.update(checkpoint_id=checkpoint, seed=args.seed, analyze_only=args.analyze_only, jobs=0,
                  completed_passes=[], behavioral={}, reused_batches={}, equivalence={},
                  pass_fingerprints={}, pass_errors={}, missing_passes={})
    margins = {}
    open_residuals = None
    snapshot = args.out_dir / m006._slug(repo)
    for source in _sources(repo, args):
        if args.analyze_only and source in COT_ARMS and source not in plans:
            continue
        try:
            if source not in plans:
                raise MissingShard(f"Checkpoint has no plan for {source}")
            payload, records = _collect_pass(session, source, plans[source], identity,
                                             args.save_cache_dir, report)
            if source in BEHAVIOR:
                _score_behavior_pass(report, source, payload, records, margins, battery, args.seed)
            elif source == OPEN:
                open_residuals = payload["residual"][:, :, 0]
                logps = _act_logprobs(payload, identity["token_coverage"])
                report["act_vocabulary"] = metrics.score_act_vocabulary(logps, battery, args.seed)
        except MissingShard as exc:
            report["missing_passes"][source] = str(exc)
            report["status"] = source + "_missing"
        except Exception as exc:
            report["pass_errors"][source] = m006._error(exc)
            report["status"] = source + "_failed"
        else:
            report["completed_passes"].append(source)
            report["status"] = source + "_complete"
        report["jobs"] = session.n_jobs_submitted if session else 0
        _write_json(snapshot / (source + ".json"), report)
        if source in BEHAVIOR and source in report["completed_passes"]:
            _write_json(snapshot / "behavioral_snapshot.json", report)
        if progress_path:
            _write_json(progress_path, report)
        if source == ANCHORS and open_residuals is not None:
            from threadpoolctl import threadpool_limits

            anchors = payload["residual"] if source in report["completed_passes"] else None
            try:
                with threadpool_limits(limits=1, user_api="blas"):
                    report["probes"] = metrics.analyze_reasoning_representations(
                        open_residuals[::2], open_residuals[1::2], identity["depth_grid"], battery,
                        args.seed, anchors)
            except Exception as exc:
                report["pass_errors"]["representation_analysis"] = m006._error(exc)
            _write_json(snapshot / (source + ".json"), report)
            if progress_path:
                _write_json(progress_path, report)
    if report["missing_passes"]:
        report["pending_pass"] = next(iter(report["missing_passes"]))
        report["detail"] = report["missing_passes"][report["pending_pass"]]
    if report["pass_errors"] and not report["completed_passes"]:
        report["status"] = "failed"
    elif report["missing_passes"] or report["pass_errors"]:
        report["status"] = "partial"
    else:
        report["status"] = "complete"
    if report["pass_errors"]:
        report["error"] = "; ".join(f"{name}: {error}" for name, error in report["pass_errors"].items())
    return report


def _worker(repo, digest, args, dest):
    try:
        battery, loaded = load_battery(args.battery)
        if digest != loaded:
            raise ValueError("Battery changed during scan")
        report = scan_model(repo, battery, digest, args, dest)
    except Exception as exc:
        report = json.loads(dest.read_text()) if dest.is_file() else dict(model_id=repo, battery_sha256=digest)
        report.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", error=m006._error(exc))
    _write_json(dest, report)


def run_one(repo, digest, args):
    dest = args.out_dir / (m006._slug(repo) + ".json")
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        file = Path(tmp) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(target=_worker, args=(repo, digest, args, file))
        deadline = time.monotonic() + args.timeout
        worker.start()
        try:
            worker.join(max(0, deadline - time.monotonic()))
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        report = json.loads(file.read_text()) if file.is_file() else dict(model_id=repo, battery_sha256=digest)
        if timed_out:
            report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
        elif worker.exitcode != 0:
            report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
        _write_json(dest, report)
        return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", choices=PRESETS, default="m010_core")
    group.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--logit-batch-size", type=int, default=24)
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--think-max-new-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=int, default=1500)
    parser.add_argument("--skip-cold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/archetype_hunt/m010")
    parser.add_argument("--save-cache-dir", type=Path, default=CACHE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--behavior-only", action="store_true")
    parser.add_argument("--skip-free-cot", action="store_true", help="Skip visible and native CoT passes")
    native = parser.add_mutually_exclusive_group()
    native.add_argument("--include-native-think", dest="include_native_think", action="store_true", default=True)
    native.add_argument("--no-native-think", dest="include_native_think", action="store_false")
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    if min(*_batch_sizes(args).values(), args.max_new_tokens, args.think_max_new_tokens) < 1:
        parser.error("Batch sizes and generation caps must be positive")
    if args.seed < 0 or not 1 <= args.timeout <= 1500:
        parser.error("A nonnegative seed and 1–1500 second timeout are required")
    args.models = args.models or PRESETS[args.preset]
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1
                               or not re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_id)):
        parser.error("--checkpoint-id requires a SHA-256, --analyze-only and one model")
    return args


def main(argv=None):
    args = parse_args(argv)
    battery, digest = load_battery(args.battery)
    counts = verify_prompts(battery)
    if args.dry_run:
        class DryTokenizer(m006.CharacterTokenizer):
            bos_token_id = None

            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"] + "\nAssistant: "

            def __call__(self, text, **kwargs):
                if text.endswith((" Yes", " No")):
                    answer = text.rsplit(" ", 1)[-1]
                    enc = super().__call__(text[:-len(answer)-1], **kwargs)
                    enc["input_ids"].append({"Yes": 100001, "No": 100002}[answer])
                    return enc
                return super().__call__(text, **kwargs)

        sizes = _batch_sizes(args)
        plans = encode_battery(DryTokenizer(), battery, counts, [100001, 100002])
        details = {}
        for repo in args.models:
            batches = {}
            for source in _sources(repo, args):
                n = len(plans[source]["ids"])
                batches[source] = dict(texts=n, batches=(n + sizes[source] - 1) // sizes[source])
                if source in COT_ARMS:
                    name = source + "_logits"
                    batches[name] = dict(texts=n, batches=(n + sizes[name] - 1) // sizes[name])
            depth = {**m006.DEPTHS, "Qwen/Qwen3-32B": 64}.get(repo)
            details[repo] = dict(passes=batches, depth_grid=depth_grid_9(depth) if depth else None)
        print(json.dumps(dict(battery_sha256=digest, models=details)))
        return 0
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(battery_sha256=digest, models=[])
    for repo in args.models:
        result = run_one(repo, digest, args)
        summary["models"].append({k: result[k] for k in ("model_id", "status", "error", "checkpoint_id",
                                                        "hf_revision", "ndif_deployment_level") if k in result})
        _write_json(args.out_dir / "scale_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(m["status"] in ("failed", "timeout")
                   or (m["status"] == "partial" and (not args.analyze_only or "error" in m))
                   for m in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
