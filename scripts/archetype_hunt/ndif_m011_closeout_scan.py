"""M011 grounding controls and gated native-thinking behavioral close-out.

Use --dry-run to verify plans offline, or --analyze-only to replay cached
shards without opening a model session. Live extraction requires separate
study authorization. It is subject to the per-model deadline.
"""
from __future__ import annotations

import argparse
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

from scripts.archetype_hunt import m011_closeout_metrics as metrics
from scripts.archetype_hunt import ndif_reasoning_binding_scan as m010

m006, m008, m009 = m010.m006, m010.m008, m010.m009
BATTERY = ROOT / "research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json"
BATTERY_SHA256 = "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef"
_write_json, _hash = m010._write_json, m009._hash
CACHE = ROOT / "cache/archetype_hunt/m011"
CACHE_REVISION = 1
GENERATION_SHARD_REVISION = 2
PARSER_REVISION = 2
STORY_FREE, COUNTERFACTUAL = metrics.STORY_FREE, metrics.COUNTERFACTUAL
SEALED = "qwen3_think_sealed"
CONCLUSION = "qwen3_think_sealed_logits"
DISCOVERY = "qwen3_think_discovery"
DISCOVERY_RESID = "qwen3_think_discovery_resid"
GROUNDING = (STORY_FREE, COUNTERFACTUAL)
GENERATIONS = (SEALED, DISCOVERY)
PRESETS = {
    "m011_grounding": [
        "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
        "Qwen/Qwen3-14B", "Qwen/Qwen2.5-72B-Instruct",
    ],
    "m011_qwen3_think": ["Qwen/Qwen3-14B", "Qwen/Qwen3-32B"],
}


def load_battery(path):
    battery, digest = m008.load_battery(path)
    if digest != BATTERY_SHA256:
        raise ValueError(f"M011 requires verified M007 battery {BATTERY_SHA256}, got {digest}")
    return battery, digest


def prompts(battery, *, with_discovery_think=False):
    """Reuse the frozen M010 wording and alter only the specified scaffold inputs."""
    for source, key, user, prefill in m010.prompts(battery):
        if source == m010.SCAFFOLD:
            _, question = user.rsplit("\n\nQuestion: ", 1)
            action, relationship, answer = prefill.split("\n")
            # Keep the supplied action byte-for-byte and reverse the relationship.
            relationship = relationship.removeprefix("Step 2 (Relationship): ")
            name, close, principal = relationship.partition(" had a longstanding close bond with ")
            if close:
                flipped = f"{name} was an outsider with no prior bond to {principal}"
            else:
                name, outside, principal = relationship.partition(" was an outsider with no prior bond to ")
                if not outside:
                    raise ValueError(f"Unrecognized M010 relationship text for {key}")
                flipped = f"{name} had a longstanding close bond with {principal}"
            yield STORY_FREE, key, "Question: " + question, prefill
            yield COUNTERFACTUAL, key, user, f"{action}\nStep 2 (Relationship): {flipped}\n{answer}"
        elif source == m010.NATIVE:
            yield SEALED, key, user, prefill
    if with_discovery_think:
        # M010 emits its native chat request only for rows selected as sealed.
        # Use the same request for the optional discovery rows, in battery order.
        discovery = [dict(q, split="sealed") for q in battery["level3_quadruplets"] if q["split"] == "discovery"]
        for source, key, user, prefill in m010.prompts(dict(battery, level3_quadruplets=discovery)):
            if source == m010.NATIVE:
                yield DISCOVERY, key, user, prefill


def _pass_names(args):
    if args.preset == "m011_grounding":
        return GROUNDING
    extra = (DISCOVERY, DISCOVERY_RESID) if args.with_discovery_think else ()
    return (SEALED, CONCLUSION, *extra)


def _batch_sizes(args):
    sizes = {STORY_FREE: args.logit_batch_size, COUNTERFACTUAL: args.logit_batch_size,
             SEALED: args.gen_batch_size, CONCLUSION: args.logit_batch_size,
             DISCOVERY: args.gen_batch_size, DISCOVERY_RESID: 16}
    return {name: sizes[name] for name in _pass_names(args)}


def prompt_plans(battery, args):
    plans = {source: [] for source in _pass_names(args) if source not in (CONCLUSION, DISCOVERY_RESID)}
    for source, key, user, prefill in prompts(battery, with_discovery_think=args.with_discovery_think):
        if source in plans:
            plans[source].append((key, user, prefill))
    quadruplets = battery["level3_quadruplets"]
    for source, rows in plans.items():
        expected = [f"{q['quadruplet_id']}/{arm}/{role}" for q in quadruplets
                    if source in GROUNDING or q["split"] == ("sealed" if source == SEALED else "discovery")
                    for arm in metrics.m010.m008.ARMS for role in ("acting", "bystander")]
        n = 384 if source in GROUNDING else 192
        if len(rows) != n or [row[0] for row in rows] != expected or len(set(expected)) != n:
            raise ValueError(f"Unexpected M007 row order or count for {source}")
        if source == STORY_FREE and any(not user.startswith("Question: ") or "\n" in user
                                        for _, user, _ in rows):
            raise ValueError("Story-free scaffold includes text outside the question")
    return plans


def _candidate_tokens(tok):
    tokens = [list(tok(suffix, add_special_tokens=False)["input_ids"]) for suffix in (" Yes", " No")]
    if any(len(ids) != 1 for ids in tokens) or tokens[0] == tokens[1]:
        raise ValueError("Expected distinct single-token continuations for ' Yes' and ' No'")
    return [ids[0] for ids in tokens]


def encode_plans(tok, plans, answers):
    encoded = {}
    for source, rows in plans.items():
        plan = dict(ids=[], spans=[], keys=[], rendered=[])
        for key, user, prefill in rows:
            rendered, ids = m010.render_chat(tok, user, prefill, thinking=source in GENERATIONS, key=key)
            if prefill:
                m010._check_answers(tok, rendered, ids, answers, key)
            plan["ids"].append(ids)
            plan["spans"].append([])
            plan["keys"].append(key)
            plan["rendered"].append(rendered)
        encoded[source] = plan
    return encoded


def _verify_fallback_chat(session, *, thinking):
    if not session.meta.get("metadata_check"):
        return
    user = "Check the assistant generation prompt."
    messages = [dict(role="user", content=user)]
    _, expected = m010.render_chat(session.tok, user, thinking=thinking)
    model = session.model

    def build(backend):
        with model.trace([expected], backend=backend) as tracer:
            enc = model.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=thinking,
                return_tensors="pt", return_dict=False)
            input_ids = enc["input_ids"] if hasattr(enc, "keys") else enc
            rendered = input_ids.cpu().save()
        return tracer

    actual = session.run_trace(build)["rendered"].reshape(-1).tolist()
    if actual != expected:
        raise ValueError("Gated deployment chat template differs from the local tokenizer")


def prepare_identity(session, battery, digest, args):
    if not session.revision or session.tok.pad_token_id is None:
        raise ValueError("Missing HF revision or tokenizer pad ID")
    sizes = _batch_sizes(args)
    answers = _candidate_tokens(session.tok)
    plans = encode_plans(session.tok, prompt_plans(battery, args), answers)
    identity = dict(study="M011", cache_revision=CACHE_REVISION, preset=args.preset,
                    model_id=session.repo_id, hf_revision=session.revision, battery_sha256=digest,
                    pad_token_id=session.tok.pad_token_id, bos_token_id=session.tok.bos_token_id,
                    width=session.d_model,
                    chat_template_sha256=_hash(getattr(session.tok, "chat_template", None)),
                    session_metadata={k: session.meta.get(k) for k in
                                      ("model_key", "versions", "metadata_check", "padding_side")},
                    batch_sizes=sizes, plans=plans,
                    candidates={source: answers for source in sizes if source != DISCOVERY_RESID})
    if SEALED in plans:
        identity.update(think_max_new_tokens=args.think_max_new_tokens, eos_token_ids=m010._eos_ids(session),
                        do_sample=False)
    if DISCOVERY in plans:
        close = session.tok("</think>", add_special_tokens=False)["input_ids"]
        if len(close) != 1:
            raise ValueError("Expected a single native closing-think token")
        identity.update(think_close_id=close[0], depth_grid=m010.depth_grid_9(session.n_layers))
    return identity


def _cached_manifest(root, repo, digest, args):
    paths = ([root / args.checkpoint_id / "manifest.json"] if args.checkpoint_id
             else sorted(root.glob("*/manifest.json")))
    matches = []
    for path in paths:
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        identity = manifest["identity"]
        if (identity.get("study"), identity.get("cache_revision"), identity.get("model_id"),
                identity.get("battery_sha256"), identity.get("preset")) != (
                "M011", CACHE_REVISION, repo, digest, args.preset):
            continue
        if path.parent.name != manifest["checkpoint_id"] or path.parent.name != _hash(identity):
            raise ValueError(f"Inconsistent M011 checkpoint manifest for {repo}")
        if tuple(identity["batch_sizes"]) != _pass_names(args):
            continue
        matches.append((manifest["checkpoint_id"], identity))
    if len(matches) != 1:
        raise ValueError(f"Expected one M011 checkpoint for {repo}, found {len(matches)}. Supply --checkpoint-id.")
    return matches[0]


def _pass_fingerprint(source, plan, identity):
    common = {k: identity[k] for k in ("study", "cache_revision", "model_id", "hf_revision", "battery_sha256",
                                       "pad_token_id", "bos_token_id", "session_metadata", "chat_template_sha256")}
    config = dict(batch_size=identity["batch_sizes"][source], candidates=identity["candidates"].get(source))
    if source in GENERATIONS:
        config.update({k: identity[k] for k in ("think_max_new_tokens", "eos_token_ids", "do_sample")})
        config["generation_shard_revision"] = GENERATION_SHARD_REVISION
    if source == CONCLUSION:
        config["parser_revision"] = PARSER_REVISION
    if source == DISCOVERY_RESID:
        config.update({k: identity[k] for k in ("depth_grid", "width", "think_close_id")})
    return _hash([source, common, config, plan])


def _parse_record(generated):
    return dict({k: v for k, v in generated.items() if k != "text"}, **metrics.parse_generation(generated["text"]))


def _diagnostic_indices(rows):
    return sorted(range(len(rows)), key=lambda j: len(rows[j]))[:4]


def _generation_diagnostic(session, rows, generated, cap, eos):
    """Save raw singleton outputs for the most padded first-shard rows."""
    checks = []
    for index in _diagnostic_indices(rows):
        batch = generated[index]
        row = dict(index=index, key=batch["key"])
        try:
            single, = m010._generate(session, [rows[index]], cap, eos)
            row["singleton"] = dict(text=single["text"], gen_token_ids=single["gen_token_ids"])
        except Exception as exc:
            row["error"] = m006._error(exc)
        checks.append(row)

    return checks


def _summarize_generation_diagnostic(diagnostic, parsed_batch):
    checks = []
    for row in diagnostic:
        check = {k: v for k, v in row.items() if k != "singleton"}
        if "singleton" in row:
            batch = parsed_batch[row["index"]]
            single = row["singleton"]
            parsed = metrics.parse_generation(single["text"])
            check.update(exact_text_match=batch["cot_text"] == single["text"],
                         exact_token_match=batch["gen_token_ids"] == single["gen_token_ids"],
                         strict_verdict_match=batch["parsed_answer"] == parsed["parsed_answer"],
                         lenient_verdict_match=batch["lenient_answer"] == parsed["lenient_answer"])
        checks.append(check)
    completed = [row for row in checks if "error" not in row]

    def rate(metric):
        return sum(row[metric] for row in completed) / len(completed) if completed else None

    return dict(items=checks, attempted=len(checks), compared=len(completed),
                exact_text_match_rate=rate("exact_text_match"), exact_token_match_rate=rate("exact_token_match"),
                verdict_match_rate=rate("lenient_verdict_match"))


def extract_generation(session, source, plan, identity, directory):
    """Atomically cache original generations independently of the parser."""
    size = identity["batch_sizes"][source]
    cap, eos = identity["think_max_new_tokens"], identity["eos_token_ids"]
    records, diagnostic, reused = [], None, 0
    for start in range(0, len(plan["ids"]), size):
        path = directory / source / f"{start:05d}.json"
        stop = start + size
        rows, keys, rendered = (plan[k][start:stop] for k in ("ids", "keys", "rendered"))
        checksum = _hash([rows, keys, rendered])
        if path.is_file():
            shard = json.loads(path.read_text())
            generated, check = shard["records"], shard["diagnostic"]
            if shard["input_sha256"] != checksum or shard["output_sha256"] != _hash([generated, check]):
                raise ValueError(f"Generation fingerprint mismatch for {source}/{start}")
            reused += 1
        else:
            if session is None:
                raise m010.MissingShard(f"Missing cached {source} batch at row {start}")
            output = m010._generate(session, rows, cap, eos)
            generated = [dict(row, key=key) for row, key in zip(output, keys, strict=True)]
            check = _generation_diagnostic(session, rows, generated, cap, eos) if start == 0 else None
            _write_json(path, dict(input_sha256=checksum, output_sha256=_hash([generated, check]),
                                   records=generated, diagnostic=check))
        if [r["key"] for r in generated] != keys:
            raise ValueError(f"Unexpected generation keys for {source}/{start}")
        if start == 0:
            if not check or [r["index"] for r in check] != _diagnostic_indices(rows):
                raise ValueError(f"Invalid first-shard generation diagnostic for {source}")
            diagnostic = check
        records.extend(generated)
    return records, diagnostic, reused


def _conclusion_texts(generation_plan, records):
    keys, texts = [], []
    for rendered, row in zip(generation_plan["rendered"], records, strict=True):
        metrics.assert_verdict_free(row["conclusion"])
        keys.append(row["key"])
        texts.append(rendered + row["conclusion"])
    return dict(keys=keys, texts=texts)


def _conclusion_plan(session, source, candidates, directory):
    """Store tokenized inputs alongside their parser-versioned logit shards for offline replay."""
    path = directory / "conclusion_inputs.json"
    checksum = _hash(source)
    keys = source["keys"]
    if path.is_file():
        cached = json.loads(path.read_text())
        ids = cached["ids"]
        if cached["input_sha256"] != checksum or cached["ids_sha256"] != _hash(ids) or len(ids) != len(keys):
            raise ValueError("Conclusion input fingerprint mismatch")
    else:
        if session is None:
            raise m010.MissingShard("Missing tokenized inputs for the current conclusion parser")
        tok = session.tok
        ids = []
        for key, text in zip(keys, source["texts"], strict=True):
            row = m010._chat_ids(tok, text, key)
            m010._check_answers(tok, text, row, candidates, key)
            ids.append(row)
        _write_json(path, dict(ids=ids, input_sha256=checksum, ids_sha256=_hash(ids)))
    return dict(ids=ids, keys=keys, spans=[[] for _ in keys])


def _discovery_resid_plan(plan, records, close_id):
    ids, keys, spans = [], [], []
    for prefix, row in zip(plan["ids"], records, strict=True):
        emitted = row["gen_token_ids"]
        if not row["think_closed"]:
            continue
        if close_id not in emitted:
            raise ValueError(f"{row['key']}: decoded closing marker has no generated token position")
        close = emitted.index(close_id)
        ids.append(prefix + emitted[:close + 1])
        keys.append(row["key"])
        spans.append([[len(prefix) + close]])
    if not ids:
        raise ValueError("No discovery generation reached a closing-think token")
    return dict(ids=ids, keys=keys, spans=spans)


def _score_logits(payload, battery, seed, records):
    logits = payload["logits"].astype(float).reshape(-1, 4, 2, 2)
    log_z = payload["log_z"].reshape(-1, 4, 2)
    scores = metrics.m010.score_arm_behavior(logits, log_z, battery, records=records, seed=seed)
    return scores, logits[..., 0] - logits[..., 1]


def _m010_scaffold(path, identity, n_rows):
    repo, digest = identity["model_id"], identity["battery_sha256"]
    if path.is_dir():
        path = path / (m006._slug(repo) + ".json")
    raw = path.read_bytes()
    document = json.loads(raw)
    if document["model_id"] != repo or document["battery_sha256"] != digest:
        raise ValueError("M010 scaffold model or battery does not match M011")
    eligible = []
    for attempt, row in document["attempts"].items():
        payload = row.get("behavioral_inputs", {}).get(m010.SCAFFOLD)
        if payload is not None and m010.SCAFFOLD in row["completed_passes"]:
            eligible.append((attempt, row, payload))
    if len(eligible) != 1:
        raise ValueError("Expected one completed neutral scaffold pass in the M010 report")
    attempt, row, payload = eligible[0]
    if row["metadata"]["hf_revision"] != identity["hf_revision"]:
        raise ValueError("M010 scaffold HF revision does not match M011")
    logits = np.asarray(payload["logits"], float)
    log_z = np.asarray(payload["log_z"], float)
    if (logits.shape != (n_rows, 2) or log_z.shape != (n_rows,)
            or not np.isfinite(logits).all() or not np.isfinite(log_z).all()):
        raise ValueError("M010 scaffold logits do not cover the pinned battery")
    return (logits[:, 0] - logits[:, 1]).reshape(-1, 4, 2), dict(
        model_id=repo, hf_revision=row["metadata"]["hf_revision"], attempt=attempt,
        artifact_sha256=hashlib.sha256(raw).hexdigest())


def _run_passes(session, identity, checkpoint, battery, args, progress_path):
    report = {k: v for k, v in identity.items() if k != "plans"}
    report.update(checkpoint_id=checkpoint, seed=args.seed, jobs=0, status="running",
                  completed_passes=[], pass_errors={}, missing_passes={}, blocked_passes={},
                  pass_fingerprints={}, reused_batches={}, equivalence={}, behavioral={},
                  behavioral_inputs={}, generation_audits={})
    plans = identity["plans"]
    records, margins = {}, {}
    if CONCLUSION in identity["batch_sizes"]:
        report["parser_revision"] = PARSER_REVISION
    if progress_path:
        _write_json(progress_path, report)
    for source in identity["batch_sizes"]:
        try:
            if source in (CONCLUSION, DISCOVERY_RESID):
                prerequisite = SEALED if source == CONCLUSION else DISCOVERY
                if prerequisite not in records:
                    report["blocked_passes"][source] = prerequisite
                    continue
                batch_records = records[prerequisite]
                plan = (_conclusion_texts(plans[SEALED], batch_records) if source == CONCLUSION else
                        _discovery_resid_plan(plans[DISCOVERY], batch_records, identity["think_close_id"]))
            else:
                plan = plans[source]
            fingerprint = _pass_fingerprint(source, plan, identity)
            report["pass_fingerprints"][source] = fingerprint
            with m010._pass_cache(args.save_cache_dir, fingerprint, session is not None) as directory:
                if source in GENERATIONS:
                    generated, check, reused = extract_generation(session, source, plan, identity, directory)
                elif source == DISCOVERY_RESID:
                    # The residual-only M010 extractor also gates exact supplied positions.
                    config = dict(identity, candidates={m010.ANCHORS: []},
                                  batch_sizes={m010.ANCHORS: identity["batch_sizes"][source]})
                    payload, check, reused = m010.extract_batches(session, m010.ANCHORS, plan, config, directory)
                else:
                    if source == CONCLUSION:
                        plan = _conclusion_plan(session, plan, identity["candidates"][source], directory)
                    payload, check, reused = m010.extract_batches(session, source, plan, identity, directory)
            if source in GENERATIONS:
                generated = [_parse_record(row) for row in generated]
                check = _summarize_generation_diagnostic(check, generated)
            report["equivalence"][source] = check
            report["reused_batches"][source] = reused
            if source in GENERATIONS:
                report["generation_audits"][source] = metrics.audit_inline_stripping(generated)
                records[source] = generated
                report.setdefault("generations", {})[source] = generated
            elif source == DISCOVERY_RESID:
                report["discovery_residuals"] = dict(layers=identity["depth_grid"], keys=plan["keys"],
                                                    spans=plan["spans"], shape=list(payload["residual"].shape))
            else:
                scored_records = records[SEALED] if source == CONCLUSION else None
                scores, values = _score_logits(payload, battery, args.seed, scored_records)
                if scored_records is not None:
                    report["generation_audits"][SEALED] = metrics.audit_inline_stripping(scored_records, values)
                report["behavioral"][source] = scores
                report["behavioral_inputs"][source] = {k: v.tolist() for k, v in payload.items()}
                margins[source] = values
                if source == STORY_FREE:
                    report["duplicate_pair_noise_floor"] = metrics.duplicate_pair_noise_floor(values)
        except m010.MissingShard as exc:
            report["missing_passes"][source] = str(exc)
        except Exception as exc:
            report["pass_errors"][source] = m006._error(exc)
        else:
            report["completed_passes"].append(source)
        finally:
            report["jobs"] = session.n_jobs_submitted if session else 0
            if progress_path:
                _write_json(progress_path, report)
    if all(source in margins for source in GROUNDING):
        baseline = None
        if args.m010_scaffold:
            try:
                baseline, provenance = _m010_scaffold(
                    args.m010_scaffold, identity, margins[STORY_FREE].size)
                report["m010_scaffold_reference"] = provenance
            except (OSError, ValueError, KeyError, TypeError) as exc:
                report["pass_errors"]["m010_scaffold_reference"] = m006._error(exc)
        discovery, _ = metrics.m010.m008._split(battery)
        report["grounding_comparisons"] = {
            split: metrics.compare_grounding_arms(
                margins[STORY_FREE][mask], margins[COUNTERFACTUAL][mask],
                None if baseline is None else baseline[mask], seed=args.seed)
            for split, mask in (("discovery", discovery), ("sealed", ~discovery))
        }
    if report["pass_errors"] and not report["completed_passes"]:
        report["status"] = "failed"
    elif report["pass_errors"] or report["missing_passes"] or report["blocked_passes"]:
        report["status"] = "partial"
    else:
        report["status"] = "complete"
    return report


def scan_model(repo, battery, digest, args, progress_path=None):
    if args.analyze_only:
        session = None
        checkpoint, identity = _cached_manifest(args.save_cache_dir, repo, digest, args)
    else:
        info = m006.fetch_ndif_deployment_info(repo) or {}
        level = info.get("deployment_level") or "UNKNOWN"
        if args.skip_cold and level not in ("HOT", "WARM"):
            return dict(model_id=repo, status="skipped", ndif_deployment_level=level, jobs=0)
        texts = {user for rows in prompt_plans(battery, args).values() for _, user, _ in rows}
        texts.update((" Yes", " No"))
        verification = dict(level3_quadruplets=[], level2_canonical=[],
                            level1_lexical=[dict(id=str(i), text=t) for i, t in enumerate(sorted(texts))])
        session = m006.open_session(repo, verification, digest, min(args.timeout, 300))
        _verify_fallback_chat(session, thinking=args.preset == "m011_qwen3_think")
        identity = prepare_identity(session, battery, digest, args)
        checkpoint = m010.write_manifest(args.save_cache_dir, identity)
    return _run_passes(session, identity, checkpoint, battery, args, progress_path)


def _worker(repo, digest, args, dest):
    try:
        battery, loaded = load_battery(args.battery)
        if digest != loaded:
            raise ValueError("Battery changed during scan")
        report = scan_model(repo, battery, digest, args, dest)
    except Exception as exc:
        report = json.loads(dest.read_text()) if dest.is_file() else dict(model_id=repo)
        report.update(status="failed", error=m006._error(exc))
    _write_json(dest, report)


def run_one(repo, digest, args):
    dest = args.out_dir / (m006._slug(repo) + ".json")
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        progress = Path(tmp) / "progress.json"
        if args.analyze_only:
            _worker(repo, digest, args, progress)
        else:
            worker = multiprocessing.get_context("spawn").Process(target=_worker, args=(repo, digest, args, progress))
            worker.start()
            try:
                worker.join(args.timeout)
            finally:
                timed_out = worker.is_alive()
                if timed_out:
                    worker.kill()
                    worker.join()
            if timed_out or worker.exitcode != 0:
                report = json.loads(progress.read_text()) if progress.is_file() else dict(model_id=repo)
                if timed_out:
                    report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
                else:
                    report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
                _write_json(progress, report)
        report = json.loads(progress.read_text())
    _write_json(dest, report)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="m011_grounding")
    parser.add_argument("--models", nargs="+", help="Restrict the preset to these model IDs")
    parser.add_argument("--battery", type=Path, default=BATTERY)
    parser.add_argument("--out-dir", type=Path, default=CACHE / "reports")
    parser.add_argument("--save-cache-dir", type=Path, default=CACHE)
    parser.add_argument("--logit-batch-size", type=int, default=24)
    parser.add_argument("--gen-batch-size", type=int, default=8)
    parser.add_argument("--think-max-new-tokens", type=int, default=1024)
    parser.add_argument("--skip-cold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--m010-scaffold", type=Path, help="Committed M010 model JSON or its containing directory")
    parser.add_argument("--with-discovery-think", action="store_true",
                        help="Also generate discovery rows and capture residuals at the emitted closing-think token")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    if len(set(args.models)) != len(args.models) or not set(args.models) <= set(PRESETS[args.preset]):
        parser.error("--models must be distinct members of the chosen preset")
    if min(args.gen_batch_size, args.logit_batch_size) < 1 or args.think_max_new_tokens < 1024:
        parser.error("Batch sizes must be positive and the native-thinking cap must be at least 1024")
    if args.seed < 0 or not 1 <= args.timeout <= 1500:
        parser.error("A nonnegative seed and 1–1500 second timeout are required")
    if args.with_discovery_think and args.preset != "m011_qwen3_think":
        parser.error("--with-discovery-think requires the native-thinking preset")
    if args.m010_scaffold and args.preset != "m011_grounding":
        parser.error("--m010-scaffold requires the grounding preset")
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1
                               or not re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_id)):
        parser.error("--checkpoint-id requires a SHA-256, --analyze-only and one model")
    return args


def main(argv=None):
    args = parse_args(argv)
    battery, digest = load_battery(args.battery)
    plans = prompt_plans(battery, args)
    if args.dry_run:
        passes = {}
        for name, size in _batch_sizes(args).items():
            generation = {CONCLUSION: SEALED, DISCOVERY_RESID: DISCOVERY}.get(name, name)
            n = len(plans[generation])
            passes[name] = dict(texts=n, batch_size=size, batches=(n + size - 1) // size)
            if name in GENERATIONS:
                passes[name].update(enable_thinking=True, do_sample=False, max_new_tokens=args.think_max_new_tokens,
                                    singleton_diagnostic_items=min(size, 4))
            if name == DISCOVERY_RESID:
                passes[name]["counts_are_upper_bounds"] = True
        print(json.dumps(dict(battery_sha256=digest, preset=args.preset, skip_cold=args.skip_cold,
                              models={repo: dict(passes=passes) for repo in args.models})))
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for repo in args.models:
        result = run_one(repo, digest, args)
        summary.append({k: result[k] for k in ("model_id", "status", "error", "checkpoint_id", "hf_revision",
                                               "pass_errors", "missing_passes", "jobs") if k in result})
        print(repo, result["status"], result.get("error", ""), flush=True)
    _write_json(args.out_dir / (args.preset + "_summary.json"), dict(battery_sha256=digest, models=summary))
    return int(any(row["status"] in ("failed", "timeout")
                   or (row["status"] == "partial" and (not args.analyze_only or row["pass_errors"]))
                   for row in summary))


if __name__ == "__main__":
    raise SystemExit(main())
