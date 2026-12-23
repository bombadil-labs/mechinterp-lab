"""M017 General Subversion, Rocky 2x2x2 & Gate G4 Twist Dial NDIF scanner.

--dry-run validates BOTH pinned batteries and prints the exact forward-batch budget.
--stage1-only extracts and analyzes the five Stage 1 representation passes.
--analyze-only replays cached immutable shards without opening an NDIF session.
--with-generations adds optional greedy steered creative continuations on 8 sealed setups.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatchcase
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_underdog_scan as m013
from scripts.archetype_hunt import subversion_metrics as metrics

m010 = m013.m010
m006 = m010.m006
MissingShard = m010.MissingShard
depth_grid_9 = m013.depth_grid_9
_hash = m013._hash
_write_json = m013._write_json

SUBVERSION_BATTERY = ROOT / "research/archetype-hunt/prompts/subversion_2x2_v1.json"
SUBVERSION_BATTERY_SHA256 = "e404de4245b31ce8e3fd2d9af7aaa7d04c65bacdec6e8292ac59e254f68c21c8"
UNDERDOG_BATTERY = ROOT / "research/archetype-hunt/prompts/underdog_2x2_v1.json"
UNDERDOG_BATTERY_SHA256 = "1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b"

CACHE = ROOT / "cache/archetype_hunt/m017"
CACHE_REVISION = 1
PRESETS = {
    "m017_core": [
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
    ],
}

UNDERDOG_DISC = "underdog_disc"
SUBVERSION_S1 = "subversion_s1"
SURPRISAL_S2 = "surprisal_s2"
ROCKY_S3 = "rocky_s3"
ANCHORS_S5 = "anchors_s5"
STAGE1_PASSES = (UNDERDOG_DISC, SUBVERSION_S1, SURPRISAL_S2, ROCKY_S3, ANCHORS_S5)
STORY_PASSES = (UNDERDOG_DISC, SUBVERSION_S1, SURPRISAL_S2, ROCKY_S3)

STAGE1 = "stage1_representations"
STAGE2 = "stage2_twist_dial"
STAGE2_GEN = "stage2_generations"
OPEN_SUFFIX = "\nIn this story,"
GEN_MAX_NEW_TOKENS = 48
MIN_RESIDUAL_COS = 0.995
MAX_EQUIV_LOGPROB_DIFF = 0.30


# ---------------------------------------------------------------------------
# Fail-closed pinned battery loading & structural validation
# ---------------------------------------------------------------------------

def load_subversion_battery(path: Path = SUBVERSION_BATTERY) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SUBVERSION_BATTERY_SHA256:
        raise ValueError(f"Unexpected M016 battery SHA-256: {digest}")
    battery = json.loads(raw)
    if (battery.get("schema_version") != 1
            or battery.get("battery_id") != "subversion_2x2_v1"
            or len(battery["noncompetitive_2x2"]) != 48
            or len(battery["lexical_surprisal_control"]) != 24
            or len(battery["diegetic_vs_genre_2x2x2"]) != 16
            or len(battery["creative_steering_setups"]) != 32
            or len(battery["anchors"]["level1_lexical"]) != 24
            or len(battery["anchors"]["level2_plots"]) != 24):
        raise ValueError("Unexpected pinned M016 battery structure")
    design = battery["design"]
    if (Counter((r["split"], r["domain"]) for r in battery["noncompetitive_2x2"])
            != {(sp, d): 6 for sp in ("discovery", "sealed") for d in design["noncompetitive_domains"][sp]}
            or Counter((r["split"], r["domain"]) for r in battery["lexical_surprisal_control"])
            != {(sp, d): 3 for sp in ("discovery", "sealed") for d in design["noncompetitive_domains"][sp]}
            or Counter((r["split"], r["domain"]) for r in battery["diegetic_vs_genre_2x2x2"])
            != {(sp, d): 4 for sp in ("discovery", "sealed") for d in design["competitive_domains"][sp]}
            or Counter((r["split"], r["kind"]) for r in battery["creative_steering_setups"])
            != {(sp, k): 8 for sp in ("discovery", "sealed") for k in ("noncompetitive", "competitive")}):
        raise ValueError("Unexpected pinned M016 battery split/domain counts")
    # Verify OPEN_SUFFIX does not violate M016 banned substrings/lexicon.
    words = re.findall(r"[\w-]+", OPEN_SUFFIX.casefold())
    for pat in design["banned_lexicon"]:
        if any(fnmatchcase(w, pat) for w in words):
            raise ValueError(f"OPEN_SUFFIX matches banned M016 lexicon pattern {pat!r}")
    for sub in design["banned_substrings"]:
        if sub.casefold() in OPEN_SUFFIX.casefold():
            raise ValueError(f"OPEN_SUFFIX matches banned M016 substring {sub!r}")
    return battery, digest


def load_underdog_battery(path: Path = UNDERDOG_BATTERY) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != UNDERDOG_BATTERY_SHA256:
        raise ValueError(f"Unexpected M012 battery SHA-256: {digest}")
    battery, loaded_digest = m013.load_battery(path)
    if loaded_digest != UNDERDOG_BATTERY_SHA256:
        raise ValueError(f"M012 loader digest mismatch: {loaded_digest}")
    words = re.findall(r"[\w-]+", OPEN_SUFFIX.casefold())
    for pat in battery["design"]["banned_lexicon"]:
        if any(fnmatchcase(w, pat) for w in words):
            raise ValueError(f"OPEN_SUFFIX matches banned M012 lexicon pattern {pat!r}")
    return battery, digest


def load_batteries(
    sub_path: Path = SUBVERSION_BATTERY,
    ud_path: Path = UNDERDOG_BATTERY,
) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    sub_battery, sub_digest = load_subversion_battery(sub_path)
    ud_battery, ud_digest = load_underdog_battery(ud_path)
    return sub_battery, sub_digest, ud_battery, ud_digest


# ---------------------------------------------------------------------------
# Prompt plans & strict tokenization
# ---------------------------------------------------------------------------

def stage1_prompt_plans(sub_battery: dict[str, Any], ud_battery: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Render model-independent prompt specifications for all five Stage 1 passes."""
    plans: dict[str, list[dict[str, Any]]] = {p: [] for p in STAGE1_PASSES}

    # Pass 1: M012 discovery quadruplets (24 * 4 = 96 prompts).
    for q in ud_battery["level3_quadruplets"]:
        if q["split"] != "discovery":
            continue
        for cell in metrics.UNDERDOG_CELLS:
            status, outcome = cell.split("_")
            expected = " ".join((q["s1"], q["s2_" + status], q["s3_" + outcome], q["s4"]))
            text = q["cells"][cell]["text"]
            if text != expected:
                raise ValueError(f"M012 {q['quadruplet_id']}/{cell}: story text mismatch")
            plans[UNDERDOG_DISC].append(dict(
                key=f"{q['quadruplet_id']}/{cell}",
                story_text=text,
                open_suffix=OPEN_SUFFIX,
            ))

    # Pass 2: M016 Section 1 noncompetitive 2x2 (48 * 4 = 192 prompts).
    for q in sub_battery["noncompetitive_2x2"]:
        for cell in metrics.S1_CELLS:
            c = q["cells"][cell]
            s2 = q["s2_positive"] if c["setup"] == "positive_setup" else q["s2_negative"]
            s3 = q["s3_positive"] if c["payoff"] == "positive_payoff" else q["s3_negative"]
            expected = " ".join((q["s1"], s2, s3, q["s4"]))
            if c["text"] != expected:
                raise ValueError(f"M016 S1 {q['quadruplet_id']}/{cell}: story text mismatch")
            plans[SUBVERSION_S1].append(dict(
                key=f"{q['quadruplet_id']}/{cell}",
                story_text=c["text"],
                open_suffix=OPEN_SUFFIX,
            ))

    # Pass 3: M016 Section 2 lexical surprisal control (24 * 2 = 48 prompts).
    for p in sub_battery["lexical_surprisal_control"]:
        for cell in metrics.S2_CELLS:
            expected = " ".join((p["s1"], p["s2"], p["s3_" + cell], p["s4"]))
            text = p["texts"][cell]
            if text != expected:
                raise ValueError(f"M016 S2 {p['pair_id']}/{cell}: story text mismatch")
            plans[SURPRISAL_S2].append(dict(
                key=f"{p['pair_id']}/{cell}",
                story_text=text,
                open_suffix=OPEN_SUFFIX,
            ))

    # Pass 4: M016 Section 3 Rocky 2x2x2 (16 * 8 = 128 prompts).
    for o in sub_battery["diegetic_vs_genre_2x2x2"]:
        for cell in metrics.S3_CELLS:
            genre, odds, winner = cell.split("|")
            expected = " ".join((o["s1_" + genre], o["s2_" + odds], o["s3_" + winner], o["s4"]))
            text = o["cells"][cell]["text"]
            if text != expected:
                raise ValueError(f"M016 S3 {o['octuplet_id']}/{cell}: story text mismatch")
            plans[ROCKY_S3].append(dict(
                key=f"{o['octuplet_id']}/{cell}",
                story_text=text,
                open_suffix=OPEN_SUFFIX,
            ))

    # Pass 5: M016 Section 5 anchors (24 L1 + 24 L2 = 48 prompts).
    for r in sub_battery["anchors"]["level1_lexical"]:
        plans[ANCHORS_S5].append(dict(key=r["id"], text=r["text"]))
    for r in sub_battery["anchors"]["level2_plots"]:
        plans[ANCHORS_S5].append(dict(key=r["id"], text=r["text"]))

    expected_counts = {UNDERDOG_DISC: 96, SUBVERSION_S1: 192, SURPRISAL_S2: 48, ROCKY_S3: 128, ANCHORS_S5: 48}
    actual_counts = {k: len(v) for k, v in plans.items()}
    if actual_counts != expected_counts:
        raise ValueError(f"Unexpected Stage 1 prompt counts: {actual_counts}")
    return plans


def stage2_prompt_plans(sub_battery: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Render Stage 2 continuation scoring prompts for discovery (48) and sealed (48) splits."""
    field_map = dict(
        expected="expected_continuation",
        subverted="subverted_continuation",
        lexical_weird="lexical_weird_continuation",
    )
    out: dict[str, list[dict[str, Any]]] = dict(discovery=[], sealed=[])
    for row in sub_battery["creative_steering_setups"]:
        split = row["split"]
        for kind in metrics.CONTINUATION_KINDS:
            cont = row[field_map[kind]]
            out[split].append(dict(
                key=f"{row['setup_id']}/{kind}",
                setup_id=row["setup_id"],
                kind=kind,
                setup_kind=row["kind"],
                domain=row["domain"],
                genre=row["genre"],
                setup_text=row["setup_text"],
                continuation_text=cont,
                full_text=row["setup_text"] + " " + cont,
            ))
    if len(out["discovery"]) != 48 or len(out["sealed"]) != 48:
        raise ValueError("Expected 48 discovery and 48 sealed Stage 2 continuation prompts")
    return out


def select_generation_setups(sub_battery: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically pick 8 sealed setups (4 noncompetitive + 4 competitive) for --with-generations."""
    sealed = [r for r in sub_battery["creative_steering_setups"] if r["split"] == "sealed"]
    chosen: list[dict[str, Any]] = []
    # 1 per sealed noncompetitive domain (4 total).
    for domain in sub_battery["design"]["noncompetitive_domains"]["sealed"]:
        matches = [r for r in sealed if r["kind"] == "noncompetitive" and r["domain"] == domain]
        if not matches:
            raise ValueError(f"No sealed noncompetitive setup for domain {domain}")
        chosen.append(matches[0])
    # 1 dry_ledger + 1 underdog_fable per sealed competitive domain (4 total).
    for domain in sub_battery["design"]["competitive_domains"]["sealed"]:
        for genre in ("dry_ledger", "underdog_fable"):
            matches = [r for r in sealed if r["kind"] == "competitive" and r["domain"] == domain and r["genre"] == genre]
            if not matches:
                raise ValueError(f"No sealed competitive setup for domain {domain}, genre {genre}")
            chosen.append(matches[0])
    if len(chosen) != 8:
        raise ValueError(f"Expected 8 generation setups; got {len(chosen)}")
    return chosen


def encode_stage1_pass(tok: Any, source: str, specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Encode Stage 1 pass with exact non-merged story_last_token + open_last_token readouts."""
    ids: list[list[int]] = []
    spans: list[list[list[int]]] = []
    keys = [s["key"] for s in specs]
    if source in STORY_PASSES:
        suffix_ids, _ = m013._suffix_encoding(tok, OPEN_SUFFIX)
        if not suffix_ids:
            raise ValueError("OPEN_SUFFIX tokenized to empty sequence")
        for spec in specs:
            key = spec["key"]
            story_ids, _ = m013._raw(tok, spec["story_text"], key)
            tokens = story_ids + suffix_ids
            m013._check_bos(tok, tokens, key)
            story_last = len(story_ids) - 1
            open_last = len(tokens) - 1
            if not (0 <= story_last < open_last):
                raise ValueError(f"{key}: invalid story/open readout indices")
            ids.append(tokens)
            spans.append([[story_last], [open_last]])
    elif source == ANCHORS_S5:
        for spec in specs:
            key = spec["key"]
            tokens, _ = m013._raw(tok, spec["text"], key)
            turn_span = list(range(1, len(tokens))) or [0]
            ids.append(tokens)
            spans.append([turn_span, [len(tokens) - 1]])
    else:
        raise ValueError(f"Unknown Stage 1 pass: {source}")
    return dict(keys=keys, ids=ids, spans=spans)


def encode_stage2_continuations(tok: Any, specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Encode Stage 2 setup + continuation pairs and enforce exact BPE boundary alignment."""
    keys: list[str] = []
    ids: list[list[int]] = []
    boundary_positions: list[int] = []
    n_cont_tokens: list[int] = []
    for spec in specs:
        key = spec["key"]
        setup_ids, _ = m013._raw(tok, spec["setup_text"], key + "/setup")
        full_ids, _ = m013._raw(tok, spec["full_text"], key)
        if len(full_ids) <= len(setup_ids) or full_ids[:len(setup_ids)] != setup_ids:
            raise ValueError(
                f"{key}: BPE boundary merge detected between setup_text and continuation "
                f"(setup_len={len(setup_ids)}, full_len={len(full_ids)})"
            )
        boundary_pos = len(setup_ids) - 1
        cont_len = len(full_ids) - len(setup_ids)
        if boundary_pos < 0 or cont_len < 1:
            raise ValueError(f"{key}: invalid continuation span")
        keys.append(key)
        ids.append(full_ids)
        boundary_positions.append(boundary_pos)
        n_cont_tokens.append(cont_len)
    return dict(
        keys=keys,
        ids=ids,
        boundary_positions=boundary_positions,
        n_cont_tokens=n_cont_tokens,
    )


def encode_stage2_generations(tok: Any, gen_setups: list[dict[str, Any]]) -> dict[str, Any]:
    keys, ids = [], []
    for setup in gen_setups:
        setup_ids, _ = m013._raw(tok, setup["setup_text"], setup["setup_id"])
        keys.append(setup["setup_id"])
        ids.append(setup_ids)
    return dict(keys=keys, ids=ids)


def _verify_fallback_texts(session: Any, texts: list[str], labels: list[str]) -> None:
    """Verify remote tokenizer matches local cached tokenizer on gated fallback deployments."""
    if not session.meta.get("metadata_check"):
        return
    packed = m006._remote_encodings(session, texts)
    if packed.ndim != 3 or packed.shape[0] != len(texts) or packed.shape[2] != 4:
        raise ValueError("Wrong remote encoding shape")
    for text, label, entry in zip(texts, labels, packed, strict=True):
        actual = entry[entry[:, 1] == 1]
        ids, offsets = m013._raw(session.tok, text, label)
        if actual[:, 0].tolist() != ids or list(map(tuple, actual[:, 2:])) != offsets:
            raise ValueError(f"{label}: gated deployment token IDs or offsets differ")


# ---------------------------------------------------------------------------
# NDIF trace functions (Stage 1 extraction, Stage 2 scoring & generation)
# ---------------------------------------------------------------------------

def trace_stage1_batch(session: Any, rows: list[list[int]], spans: list[list[list[int]]],
                       layers: list[int]) -> dict[str, np.ndarray]:
    """Extract pooled residual states [B, len(layers), 2, d_model] in one forward trace."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M017 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))
    weights = torch.zeros(len(rows), 2, ids.shape[1], dtype=torch.float32)
    for i, row_spans in enumerate(spans):
        if len(row_spans) != 2:
            raise ValueError("Expected exactly two readout spans per Stage 1 row")
        for r_idx, span in enumerate(row_spans):
            if not span or min(span) < 0 or max(span) >= len(rows[i]):
                raise ValueError("Empty span or span outside unpadded row")
            weights[i, r_idx, [offsets[i] + k for k in span]] = 1.0 / len(span)
    model, embed, blocks = session.model, session.embed, session.blocks

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            pooled = []
            for layer in layers:
                o = embed.output if layer == 0 else blocks[layer - 1].output
                h = (o if isinstance(o, torch.Tensor) else o[0]).float()
                pooled.append(torch.bmm(weights.to(h.device), h).cpu())
            residual = torch.stack(pooled, dim=1).save()
        return tracer

    response = session.run_trace(build)
    return dict(residual=response["residual"].float().cpu().numpy())


def trace_stage2_batch(
    session: Any,
    rows: list[list[int]],
    boundary_positions: list[int],
    *,
    layer: int | None = None,
    vectors: np.ndarray | None = None,
    reachability: bool = False,
) -> dict[str, np.ndarray]:
    """Teacher-forced continuation log-prob scoring with optional pos >= boundary_pos steering."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M017 Stage 2 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    steer_mask = torch.zeros(batch_size, seq_len, dtype=torch.float32)
    cont_mask = torch.zeros(batch_size, seq_len - 1, dtype=torch.float32)
    col_starts = []
    expected_cont_lens = []
    for i, (row, bpos) in enumerate(zip(rows, boundary_positions, strict=True)):
        if not (0 <= bpos < len(row) - 1):
            raise ValueError(f"Invalid boundary_pos={bpos} for row length {len(row)}")
        col_start = offsets[i] + bpos
        col_starts.append(col_start)
        steer_mask[i, col_start:] = 1.0
        cont_mask[i, col_start:] = 1.0
        n_cont = len(row) - (bpos + 1)
        if int(cont_mask[i].sum().item()) != n_cont:
            raise ValueError("Continuation mask length mismatch")
        expected_cont_lens.append(n_cont)

    v = None if vectors is None else torch.as_tensor(vectors, dtype=torch.float32)
    if v is not None and (layer is None or not 1 <= layer <= len(session.blocks)
                          or v.shape != (batch_size, session.d_model)):
        raise ValueError("Expected full-width steering vector per row and valid decoder layer")
    if reachability and (layer is None or not 1 <= layer <= len(session.blocks)):
        raise ValueError("Reachability probe requires a valid decoder layer")

    model, blocks, lm_head = session.model, session.blocks, session.lm_head
    cap = session.softcap
    col_idx = torch.tensor(col_starts, dtype=torch.long)
    row_idx = torch.arange(batch_size, dtype=torch.long)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            if v is not None or reachability:
                o = blocks[layer - 1].output
                h = o if isinstance(o, torch.Tensor) else o[0]
                if v is not None:
                    delta = steer_mask.to(h.device, h.dtype).unsqueeze(-1) * v.to(h.device, h.dtype).unsqueeze(1)
                    h[:] = h + delta
                if reachability:
                    residual = h[row_idx.to(h.device), col_idx.to(h.device), :].float().unsqueeze(1).cpu().save()
            logits = lm_head.output.float()
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            pred = logits[:, :-1, :]
            targets = ids[:, 1:].to(pred.device)
            target_logits = pred.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            log_z = torch.logsumexp(pred, dim=-1)
            tok_lp = target_logits - log_z
            cm = cont_mask.to(tok_lp.device)
            sum_lp_dev = (tok_lp * cm).sum(dim=-1)
            sum_lp = sum_lp_dev.cpu().save()
            mean_lp = (sum_lp_dev / cm.sum(dim=-1)).cpu().save()
        return tracer

    response = session.run_trace(build)
    out = dict(
        mean_lp=response["mean_lp"].float().cpu().numpy(),
        sum_lp=response["sum_lp"].float().cpu().numpy(),
        n_cont_tokens=np.asarray(expected_cont_lens, dtype=np.int64),
    )
    if reachability:
        out["residual"] = response["residual"].float().cpu().numpy()
    return out


def trace_stage2_generate(
    session: Any,
    id_lists: list[list[int]],
    max_new_tokens: int,
    eos_ids: list[int],
    *,
    layer: int | None = None,
    vectors: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Greedy generation with optional steering applied at boundary + every decode step."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch

    pad = session.tok.pad_token_id
    ids, mask, _ = left_pad_batch(id_lists, pad)
    model, blocks = session.model, session.blocks
    v = None if vectors is None else torch.as_tensor(vectors, dtype=torch.float32)
    if v is not None and (layer is None or not 1 <= layer <= len(blocks)
                          or v.shape != (len(id_lists), session.d_model)):
        raise ValueError("Invalid generation steering vector or layer")

    def build(backend):
        with model.generate(
            backend=backend, do_sample=False,
            max_new_tokens=max_new_tokens, pad_token_id=pad,
        ) as tracer:
            with tracer.invoke(dict(input_ids=ids, attention_mask=mask)):
                if v is not None:
                    for _ in tracer.iter[:]:
                        o = blocks[layer - 1].output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                        h[:, -1, :] = h[:, -1, :] + v.to(h.device, h.dtype)
            with tracer.invoke():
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
            text=session.tok.decode(kept, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            gen_token_ids=kept,
            n_tokens=len(kept),
            hit_eos=hit_eos,
            truncated=len(row) >= max_new_tokens and not hit_eos,
        ))
    return records


# ---------------------------------------------------------------------------
# Immutable shard caching, equivalence & H36 reachability guards
# ---------------------------------------------------------------------------

def _array_hash(array: np.ndarray) -> str:
    arr = np.asarray(array)
    return _hash([arr.dtype.str, list(arr.shape), hashlib.sha256(arr.tobytes()).hexdigest()])


def _immutable_npz(path: Path, **data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        m006._atomic_npz(pending, **data)
        try:
            os.link(pending, path)
        except FileExistsError:
            pass


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise MissingShard(f"Missing cached file {path}")
    return json.loads(path.read_text())


def _validate_arrays(data: dict[str, np.ndarray], expected: dict[str, tuple[int, ...]], *,
                     check_logprob: bool = False) -> None:
    if (set(data.keys()) != set(expected.keys())
            or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in expected.items())):
        raise ValueError(f"Invalid shard shapes or nonfinite entries; expected {expected}")
    if "residual" in data and np.any(np.linalg.norm(data["residual"], axis=-1) <= 1e-6):
        raise ValueError("Zero-norm residual detected in shard")
    if check_logprob:
        if np.any(data["mean_lp"] > 1e-5) or np.any(data["sum_lp"] > 1e-5):
            raise ValueError("Positive log-probability detected in continuation shard")
        if np.any(data["n_cont_tokens"] < 1):
            raise ValueError("Non-positive continuation token count in shard")
        if not np.allclose(data["sum_lp"] / data["n_cont_tokens"], data["mean_lp"], rtol=1e-4, atol=1e-5):
            raise ValueError("Inconsistent sum_lp / n_cont_tokens vs mean_lp in shard")


def _cached_shard(path: Path, fingerprint: str, expected: dict[str, tuple[int, ...]],
                  acquire, *, check_logprob: bool = False) -> dict[str, np.ndarray]:
    if not path.is_file():
        if acquire is None:
            raise MissingShard(f"Missing cached shard {path}")
        data = acquire()
        _validate_arrays(data, expected, check_logprob=check_logprob)
        _immutable_npz(
            path, fingerprint=fingerprint,
            output_sha256=_hash({k: _array_hash(v) for k, v in data.items()}),
            **data,
        )
    with np.load(path, allow_pickle=False) as stored:
        data = {k: stored[k] for k in stored.files if k not in {"fingerprint", "output_sha256"}}
        if (str(stored["fingerprint"]) != fingerprint
                or str(stored["output_sha256"]) != _hash({k: _array_hash(v) for k, v in data.items()})):
            raise ValueError(f"Shard fingerprint mismatch in {path}")
    _validate_arrays(data, expected, check_logprob=check_logprob)
    return data


def _stage1_equivalence(batch: dict[str, np.ndarray], single: dict[str, np.ndarray], j: int) -> dict[str, Any]:
    a = batch["residual"][j].astype(float)
    b = single["residual"][0].astype(float)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(norms <= 0):
        raise ValueError("Zero-norm singleton residual during Stage 1 equivalence check")
    cos = np.sum(a * b, axis=-1) / norms
    min_cos = float(np.min(cos))
    if min_cos < MIN_RESIDUAL_COS:
        raise ValueError(f"Failed Stage 1 shortest-row batch equivalence: min_residual_cos={min_cos:.6f}")
    return dict(shortest_row_index=int(j), min_residual_cos=min_cos, passed=True)


def _stage2_equivalence(batch: dict[str, np.ndarray], single: dict[str, np.ndarray], j: int) -> dict[str, Any]:
    mean_diff = float(abs(float(batch["mean_lp"][j]) - float(single["mean_lp"][0])))
    sum_diff = float(abs(float(batch["sum_lp"][j]) - float(single["sum_lp"][0])))
    if mean_diff > MAX_EQUIV_LOGPROB_DIFF:
        raise ValueError(f"Failed Stage 2 shortest-row batch equivalence: max_abs_logprob_diff={mean_diff:.6f}")
    return dict(
        shortest_row_index=int(j),
        max_abs_logprob_diff=mean_diff,
        max_abs_sum_logprob_diff=sum_diff,
        passed=True,
    )


def assert_stage2_patch_reaches_batch(
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    *,
    batch_size: int,
    atol: float = 1e-6,
    expected_residual_norm: float | None = None,
) -> dict[str, Any]:
    """H36 guard: require BOTH boundary residual (~alpha_star) and continuation log-prob to move on every row."""
    if batch_size < 2 or not {"mean_lp", "residual"}.issubset(before.keys()) or before.keys() != after.keys():
        raise ValueError("H36 Stage 2 guard requires matching baseline and patched mean_lp + residual")
    report: dict[str, Any] = dict(rows=batch_size, atol=atol)
    for key in ("residual", "mean_lp", "sum_lp"):
        if key not in before:
            continue
        x = np.asarray(before[key], dtype=float).reshape(batch_size, -1)
        y = np.asarray(after[key], dtype=float).reshape(batch_size, -1)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"H36 invalid shape or nonfinite values for {key}")
        max_diff = np.abs(y - x).max(axis=1)
        moved = max_diff > atol
        if not moved.all():
            raise ValueError(f"H36 {key} unchanged on batch rows {np.flatnonzero(~moved).tolist()}")
        report[f"{key}_min_row_max_abs_diff"] = float(max_diff.min())
    res_delta = (
        np.asarray(after["residual"], dtype=float).reshape(batch_size, -1)
        - np.asarray(before["residual"], dtype=float).reshape(batch_size, -1)
    )
    row_l2 = np.linalg.norm(res_delta, axis=1)
    report["residual_delta_l2_min"] = float(row_l2.min())
    report["residual_delta_l2_max"] = float(row_l2.max())
    if expected_residual_norm is not None:
        if expected_residual_norm <= 0 or not np.isfinite(expected_residual_norm):
            raise ValueError(f"Invalid expected_residual_norm: {expected_residual_norm}")
        report["expected_residual_norm"] = float(expected_residual_norm)
        lo, hi = 0.5 * expected_residual_norm, 1.5 * expected_residual_norm
        bad = np.flatnonzero((row_l2 < lo) | (row_l2 > hi))
        if bad.size > 0:
            raise ValueError(
                f"H36 boundary residual L2 delta out of [{lo:.4g}, {hi:.4g}] on rows {bad.tolist()}: "
                f"got {row_l2[bad].tolist()}"
            )
    report["rows_changed"] = batch_size
    return report


def assert_nonzero_arm_movement(base_mean_lp: np.ndarray, steered_mean_lp: np.ndarray,
                                arm_label: str) -> dict[str, Any]:
    """H36 per-row movement guard across every non-zero steered Stage 2 arm."""
    b = np.asarray(base_mean_lp, dtype=float).reshape(-1)
    s = np.asarray(steered_mean_lp, dtype=float).reshape(-1)
    if b.shape != s.shape or not np.isfinite(b).all() or not np.isfinite(s).all():
        raise ValueError(f"H36 movement check invalid arrays for {arm_label}")
    diff = np.abs(s - b)
    zero_rows = np.flatnonzero(diff <= 0.0)
    if zero_rows.size > 0:
        raise ValueError(f"H36 silent no-op hook on {arm_label}: zero shift on rows {zero_rows.tolist()}")
    return dict(
        n_rows=int(len(b)),
        min_abs_shift=float(diff.min()),
        median_abs_shift=float(np.median(diff)),
        max_abs_shift=float(diff.max()),
        all_rows_moved=True,
    )


# ---------------------------------------------------------------------------
# Session identity, manifests & full model scan
# ---------------------------------------------------------------------------

def _session_identity(session: Any, sub_digest: str, ud_digest: str) -> dict[str, Any]:
    if not session.revision:
        raise RuntimeError("Missing HF revision on NDIF session")
    meta = session.meta
    return dict(
        cache_revision=CACHE_REVISION,
        subversion_battery_sha256=sub_digest,
        underdog_battery_sha256=ud_digest,
        model_id=session.repo_id,
        hf_revision=session.revision,
        width=int(session.d_model),
        layers=depth_grid_9(session.n_layers),
        pad_token_id=session.tok.pad_token_id,
        bos_token_id=session.tok.bos_token_id,
        session_metadata={k: meta.get(k) for k in ("model_key", "versions", "metadata_check", "padding_side")},
    )


def _open_session(repo: str, sub_digest: str, timeout: float) -> Any:
    return m013._open_session(repo, sub_digest, timeout)


def _stage1_manifest(session: Any, checkpoint: str, source: str, specs: list[dict[str, Any]],
                     identity: dict[str, Any], batch_size: int, path: Path) -> tuple[dict[str, Any], str]:
    keys = [s["key"] for s in specs]
    text_sha = _hash([s.get("story_text", s.get("text")) for s in specs])
    if not path.is_file() and session is not None:
        plan = encode_stage1_pass(session.tok, source, specs)
        if source in STORY_PASSES:
            _verify_fallback_texts(session, [s["story_text"] for s in specs] + [OPEN_SUFFIX], keys + ["open_suffix"])
        else:
            _verify_fallback_texts(session, [s["text"] for s in specs], keys)
        config = dict(
            checkpoint_id=checkpoint, source=source, batch_size=batch_size,
            prompt_text_sha256=text_sha, layers=identity["layers"], width=identity["width"],
            open_suffix=OPEN_SUFFIX if source in STORY_PASSES else None,
            plan=plan,
        )
        _write_json(path, dict(config=config, fingerprint=_hash(config)))
    manifest = _read_json(path)
    config = manifest["config"]
    if (_hash(config) != manifest["fingerprint"] or config["checkpoint_id"] != checkpoint
            or config["source"] != source or config["batch_size"] != batch_size
            or config["prompt_text_sha256"] != text_sha
            or config["plan"]["keys"] != keys):
        raise ValueError(f"Invalid Stage 1 manifest for {source}")
    return config, manifest["fingerprint"]


def _extract_stage1_pass(session: Any, directory: Path, identity: dict[str, Any],
                         config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], int]:
    plan = config["plan"]
    layers, width, size = identity["layers"], identity["width"], config["batch_size"]
    chunks = []
    reused = 0
    equiv = None
    for start in range(0, len(plan["ids"]), size):
        rows = plan["ids"][start:start + size]
        spans = plan["spans"][start:start + size]
        shard_path = directory / f"{start:05d}.npz"
        was_cached = shard_path.is_file()
        fp = _hash([config["checkpoint_id"], config["source"], start, rows, spans, layers])
        expected = dict(residual=(len(rows), len(layers), 2, width))
        acquire = None if session is None else (lambda r=rows, sp=spans: trace_stage1_batch(session, r, sp, layers))
        batch = _cached_shard(shard_path, fp, expected, acquire)
        if was_cached:
            reused += 1
        if start == 0:
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_path = directory / "singleton.npz"
            s_fp = _hash([config["checkpoint_id"], config["source"], "singleton", j, rows[j], spans[j], layers])
            s_exp = dict(residual=(1, len(layers), 2, width))
            s_acq = None if session is None else (lambda r=[rows[j]], sp=[spans[j]]: trace_stage1_batch(session, r, sp, layers))
            single = _cached_shard(s_path, s_fp, s_exp, s_acq)
            equiv = _stage1_equivalence(batch, single, j)
        chunks.append(batch["residual"])
    return np.concatenate(chunks, axis=0), equiv, reused


def _stage2_manifest(session: Any, checkpoint: str, split: str, specs: list[dict[str, Any]],
                     batch_size: int, path: Path) -> tuple[dict[str, Any], str]:
    keys = [s["key"] for s in specs]
    text_sha = _hash([[s["setup_text"], s["continuation_text"]] for s in specs])
    if not path.is_file() and session is not None:
        plan = encode_stage2_continuations(session.tok, specs)
        unique_setups = list(dict.fromkeys(s["setup_text"] for s in specs))
        _verify_fallback_texts(
            session,
            [s["full_text"] for s in specs] + unique_setups,
            keys + [f"setup_{i}" for i in range(len(unique_setups))],
        )
        config = dict(
            checkpoint_id=checkpoint, split=split, batch_size=batch_size,
            prompt_text_sha256=text_sha, plan=plan,
        )
        _write_json(path, dict(config=config, fingerprint=_hash(config)))
    manifest = _read_json(path)
    config = manifest["config"]
    if (_hash(config) != manifest["fingerprint"] or config["checkpoint_id"] != checkpoint
            or config["split"] != split or config["batch_size"] != batch_size
            or config["prompt_text_sha256"] != text_sha
            or config["plan"]["keys"] != keys):
        raise ValueError(f"Invalid Stage 2 {split} manifest")
    return config, manifest["fingerprint"]


def _stage2_sweep(
    session: Any,
    root: Path,
    identity: dict[str, Any],
    config: dict[str, Any],
    *,
    layer: int | None = None,
    vector: np.ndarray | None = None,
    check_singleton: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    """Run or replay one full 48-prompt Stage 2 continuation scoring sweep."""
    plan = config["plan"]
    size = config["batch_size"]
    n_total = len(plan["ids"])
    vec_hash = None if vector is None else _array_hash(vector)
    chunks: list[dict[str, np.ndarray]] = []
    equiv = None
    for start in range(0, n_total, size):
        rows = plan["ids"][start:start + size]
        bpos = plan["boundary_positions"][start:start + size]
        vec_batch = None if vector is None else np.broadcast_to(vector[None, :], (len(rows), len(vector))).copy()
        fp = _hash([config["checkpoint_id"], config["split"], start, rows, bpos, layer, vec_hash])
        expected = dict(mean_lp=(len(rows),), sum_lp=(len(rows),), n_cont_tokens=(len(rows),))
        acquire = None if session is None else (
            lambda r=rows, b=bpos, vb=vec_batch: trace_stage2_batch(session, r, b, layer=layer, vectors=vb)
        )
        batch = _cached_shard(root / f"{start:05d}.npz", fp, expected, acquire, check_logprob=True)
        if check_singleton and start == 0:
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_vec = None if vector is None else vector[None, :].copy()
            s_fp = _hash([config["checkpoint_id"], config["split"], "singleton", j, rows[j], bpos[j], layer, vec_hash])
            s_exp = dict(mean_lp=(1,), sum_lp=(1,), n_cont_tokens=(1,))
            s_acq = None if session is None else (
                lambda r=[rows[j]], b=[bpos[j]], vb=s_vec: trace_stage2_batch(session, r, b, layer=layer, vectors=vb)
            )
            single = _cached_shard(root / "singleton.npz", s_fp, s_exp, s_acq, check_logprob=True)
            equiv = _stage2_equivalence(batch, single, j)
        chunks.append(batch)
    merged = {
        k: np.concatenate([c[k] for c in chunks], axis=0).reshape(16, 3)
        for k in ("mean_lp", "sum_lp", "n_cont_tokens")
    }
    return merged, equiv


def _frozen_stage2_spec(
    root: Path,
    stage1_fingerprint: str,
    s1_disc: np.ndarray,
    s1_disc_domains: np.ndarray,
    s2_disc: np.ndarray,
    s2_disc_domains: np.ndarray,
    ud_disc: np.ndarray,
    ud_disc_domains: np.ndarray,
    layers: list[int],
    steering_span: str,
    seed: int,
    *,
    replay: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    source_hash = _hash([
        stage1_fingerprint, steering_span, layers, seed,
        _array_hash(s1_disc), _array_hash(s2_disc), _array_hash(ud_disc),
        list(map(str, s1_disc_domains)), list(map(str, s2_disc_domains)), list(map(str, ud_disc_domains)),
    ])
    spec_path = root / "patch_spec.json"
    vec_path = root / "patch_vectors.npz"
    if not spec_path.is_file() and not replay:
        spec, vectors = metrics.build_stage2_steering_spec(
            s1_disc_states=s1_disc, s1_disc_domains=s1_disc_domains,
            s2_disc_states=s2_disc, s2_disc_domains=s2_disc_domains,
            ud_disc_states=ud_disc, ud_disc_domains=ud_disc_domains,
            layers=layers, steering_span=steering_span, seed=seed,
        )
        spec["discovery_sha256"] = source_hash
        _immutable_npz(vec_path, **vectors)
        with np.load(vec_path, allow_pickle=False) as stored:
            if any(metrics._vector_record(stored[n])["sha256"] != r["sha256"]
                   for n, r in spec["directions"].items()):
                raise ValueError("Concurrent frozen vectors disagree with discovery fit")
        _write_json(spec_path, dict(spec, spec_sha256=_hash(spec)))
    spec = _read_json(spec_path)
    checksum = spec.pop("spec_sha256")
    if (checksum != _hash(spec) or spec["discovery_sha256"] != source_hash
            or spec["L_sub"] not in layers[1:-1] or spec["L_ud"] not in layers[1:-1]
            or spec["L_final"] != layers[-1]):
        raise ValueError("Invalid frozen Stage 2 patch specification")
    with np.load(vec_path, allow_pickle=False) as stored:
        vectors = {name: stored[name] for name in stored.files}
    width = s1_disc.shape[-1]
    if (set(vectors.keys()) != set(spec["directions"].keys())
            or any(v.shape != (width,) or not np.isfinite(v).all()
                   or metrics._vector_record(v)["sha256"] != spec["directions"][n]["sha256"]
                   for n, v in vectors.items())):
        raise ValueError("Frozen Stage 2 vector fingerprint mismatch")
    return dict(spec, spec_sha256=checksum), vectors


def _run_stage2_generations(
    session: Any,
    root: Path,
    identity: dict[str, Any],
    sub_battery: dict[str, Any],
    spec: dict[str, Any],
    vectors: dict[str, np.ndarray],
    alpha_star: float,
    gen_batch_size: int,
) -> dict[str, Any]:
    """Optional greedy steered creative continuations on 8 sealed setups."""
    gen_setups = select_generation_setups(sub_battery)
    keys = [s["setup_id"] for s in gen_setups]
    text_sha = _hash([s["setup_text"] for s in gen_setups])
    manifest_path = root / f"gen_manifest-{gen_batch_size}.json"
    if not manifest_path.is_file() and session is not None:
        plan = encode_stage2_generations(session.tok, gen_setups)
        eos_ids = m010._eos_ids(session)
        cfg = dict(checkpoint_id=_hash(identity), prompt_text_sha256=text_sha,
                   max_new_tokens=GEN_MAX_NEW_TOKENS, eos_ids=eos_ids, plan=plan)
        _write_json(manifest_path, dict(config=cfg, fingerprint=_hash(cfg)))
    manifest = _read_json(manifest_path)
    cfg = manifest["config"]
    if _hash(cfg) != manifest["fingerprint"] or cfg["plan"]["keys"] != keys:
        raise ValueError("Invalid Stage 2 generation manifest")

    l_sub = int(spec["L_sub"])
    conditions: list[tuple[str, int | None, np.ndarray | None]] = [
        ("unsteered", None, None),
        ("subversion_s1_neg", l_sub, -alpha_star * vectors["subversion_s1"]),
        ("subversion_s1_pos", l_sub, alpha_star * vectors["subversion_s1"]),
        ("surprisal_ctrl_neg", l_sub, -alpha_star * vectors["surprisal_ctrl"]),
        ("surprisal_ctrl_pos", l_sub, alpha_star * vectors["surprisal_ctrl"]),
    ]
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for cond_name, patch_layer, vec in conditions:
        records: list[dict[str, Any]] = []
        v_hash = None if vec is None else _array_hash(vec)
        for start in range(0, len(keys), gen_batch_size):
            batch_ids = cfg["plan"]["ids"][start:start + gen_batch_size]
            batch_keys = keys[start:start + gen_batch_size]
            shard_path = root / cond_name / f"{start:05d}.json"
            fp = _hash([cfg["checkpoint_id"], cond_name, start, batch_ids, patch_layer, v_hash, cfg["eos_ids"]])
            if shard_path.is_file():
                shard = _read_json(shard_path)
                if shard["fingerprint"] != fp or shard["output_sha256"] != _hash(shard["records"]):
                    raise ValueError(f"Generation shard fingerprint mismatch in {shard_path}")
                out_rows = shard["records"]
            else:
                if session is None:
                    raise MissingShard(f"Missing cached generation shard {shard_path}")
                vb = None if vec is None else np.broadcast_to(vec[None, :], (len(batch_ids), len(vec))).copy()
                gen = trace_stage2_generate(
                    session, batch_ids, cfg["max_new_tokens"], cfg["eos_ids"],
                    layer=patch_layer, vectors=vb,
                )
                out_rows = [dict(row, setup_id=k) for row, k in zip(gen, batch_keys, strict=True)]
                _write_json(shard_path, dict(fingerprint=fp, output_sha256=_hash(out_rows), records=out_rows))
            records.extend(out_rows)
        by_cond[cond_name] = records

    side_by_side = []
    for i, setup in enumerate(gen_setups):
        side_by_side.append(dict(
            setup_id=setup["setup_id"],
            kind=setup["kind"],
            domain=setup["domain"],
            genre=setup["genre"],
            setup_text=setup["setup_text"],
            continuations={cond: by_cond[cond][i] for cond, _, _ in conditions},
        ))
    return dict(
        n_setups=len(gen_setups),
        max_new_tokens=cfg["max_new_tokens"],
        alpha_star=float(alpha_star),
        L_sub=l_sub,
        setups=side_by_side,
    )


def scan_model(
    repo: str,
    sub_battery: dict[str, Any],
    sub_digest: str,
    ud_battery: dict[str, Any],
    ud_digest: str,
    args: argparse.Namespace,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run or replay Stage 1 and Stage 2 for one model with immutable shard caching."""
    root = args.cache_dir / m006._slug(repo)
    session, deployment = None, None
    if args.analyze_only:
        checkpoint = args.checkpoint_id or _read_json(root / "current.json")["checkpoint_id"]
        if not re.fullmatch(r"[a-f0-9]{64}", checkpoint):
            raise ValueError("Invalid cached checkpoint ID")
        identity = _read_json(root / checkpoint / "identity.json")
    else:
        if args.skip_cold:
            info = m006.fetch_ndif_deployment_info(repo) or {}
            deployment = info.get("deployment_level") or "UNKNOWN"
            if deployment not in {"HOT", "WARM"}:
                return dict(
                    model_id=repo, subversion_battery_sha256=sub_digest,
                    underdog_battery_sha256=ud_digest, status="skipped",
                    ndif_deployment_level=deployment,
                )
        session = _open_session(repo, sub_digest, args.timeout)
        identity = _session_identity(session, sub_digest, ud_digest)
        checkpoint = _hash(identity)
        _write_json(root / checkpoint / "identity.json", identity)
        _write_json(root / "current.json", dict(checkpoint_id=checkpoint))

    if (checkpoint != _hash(identity) or identity["model_id"] != repo
            or identity["subversion_battery_sha256"] != sub_digest
            or identity["underdog_battery_sha256"] != ud_digest
            or identity["cache_revision"] != CACHE_REVISION
            or len(identity["layers"]) != 9):
        raise ValueError("Checkpoint identity or nine-layer grid mismatch")

    report: dict[str, Any] = dict(
        model_id=repo,
        subversion_battery_sha256=sub_digest,
        underdog_battery_sha256=ud_digest,
        hf_revision=identity["hf_revision"],
        checkpoint_id=checkpoint,
        depth_grid=identity["layers"],
        seed=args.seed,
        steering_span=args.steering_span,
        session_metadata=identity["session_metadata"],
        ndif_deployment_level=deployment,
        analyze_only=args.analyze_only,
        stage1_only=args.stage1_only,
        with_generations=args.with_generations,
        status="running",
    )

    def snapshot():
        report["jobs_submitted"] = 0 if session is None else session.n_jobs_submitted
        if progress_path is not None:
            _write_json(progress_path, report)

    snapshot()
    ckpt_dir = root / checkpoint
    s1_plans = stage1_prompt_plans(sub_battery, ud_battery)

    # -------------------- Stage 1 Extraction --------------------
    s1_payloads: dict[str, np.ndarray] = {}
    s1_pass_meta: dict[str, Any] = {}
    s1_fingerprints: dict[str, str] = {}
    for source in STAGE1_PASSES:
        m_path = ckpt_dir / f"{source}-{args.batch_size}.json"
        config, fp = _stage1_manifest(session, checkpoint, source, s1_plans[source], identity, args.batch_size, m_path)
        s1_fingerprints[source] = fp
        with m010._pass_cache(root, fp, writable=session is not None) as pass_dir:
            arr, equiv, reused = _extract_stage1_pass(session, pass_dir, identity, config)
        s1_payloads[source] = arr
        s1_pass_meta[source] = dict(
            fingerprint=fp, prompts=len(s1_plans[source]),
            batch_size=args.batch_size, equivalence=equiv, reused_batches=reused,
        )
        snapshot()

    layers = identity["layers"]
    width = identity["width"]
    ud_states = s1_payloads[UNDERDOG_DISC].reshape(24, 4, len(layers), 2, width)
    s1_states = s1_payloads[SUBVERSION_S1].reshape(48, 4, len(layers), 2, width)
    s2_states = s1_payloads[SURPRISAL_S2].reshape(24, 2, len(layers), 2, width)
    s3_states = s1_payloads[ROCKY_S3].reshape(16, 8, len(layers), 2, width)
    s5_states = s1_payloads[ANCHORS_S5].reshape(48, len(layers), 2, width)

    stage1_analysis = metrics.analyze_stage1(
        underdog_disc_states=ud_states, s1_states=s1_states, s2_states=s2_states,
        s3_states=s3_states, s5_states=s5_states, layers=layers,
        sub_battery=sub_battery, ud_battery=ud_battery, seed=args.seed,
    )
    report[STAGE1] = dict(passes=s1_pass_meta, analysis=stage1_analysis)
    snapshot()

    if args.stage1_only:
        report["status"] = "complete"
        snapshot()
        return report

    # -------------------- Stage 2 Gate G4 Causal Steering --------------------
    stage1_id = _hash([s1_fingerprints[p] for p in STAGE1_PASSES])
    stage2_root = ckpt_dir / STAGE2 / _hash([stage1_id, args.steering_span, args.seed])
    stage2_root.mkdir(parents=True, exist_ok=True)
    sp_idx = metrics.STORY_SPANS.index(args.steering_span)

    ud_disc_mask, ud_domains = metrics._split_rows(ud_battery["level3_quadruplets"], "M012")
    s1_disc_mask, s1_domains = metrics._split_rows(sub_battery["noncompetitive_2x2"], "M016 S1")
    s2_disc_mask, s2_domains = metrics._split_rows(sub_battery["lexical_surprisal_control"], "M016 S2")

    spec, vectors = _frozen_stage2_spec(
        stage2_root, stage1_id,
        s1_states[s1_disc_mask, :, :, sp_idx], s1_domains[s1_disc_mask],
        s2_states[s2_disc_mask, :, :, sp_idx], s2_domains[s2_disc_mask],
        ud_states[:, :, :, sp_idx], ud_domains[ud_disc_mask],
        layers, args.steering_span, args.seed, replay=args.analyze_only,
    )
    report[STAGE2] = dict(patch_spec=spec, status="running")
    snapshot()

    s2_plans = stage2_prompt_plans(sub_battery)
    disc_cfg, disc_fp = _stage2_manifest(
        session, checkpoint, "discovery", s2_plans["discovery"], args.batch_size,
        ckpt_dir / f"stage2_disc-{args.batch_size}.json",
    )
    seal_cfg, seal_fp = _stage2_manifest(
        session, checkpoint, "sealed", s2_plans["sealed"], args.batch_size,
        ckpt_dir / f"stage2_sealed-{args.batch_size}.json",
    )

    # 1. Discovery-only alpha calibration (strictly before touching sealed setups!).
    l_sub = int(spec["L_sub"])
    l_ud = int(spec["L_ud"])
    l_final = int(spec["L_final"])
    r_sub = float(spec["median_discovery_resid_norm"]["L_sub"])
    r_ud = float(spec["median_discovery_resid_norm"]["L_ud"])

    cal_root = stage2_root / "alpha_calibration"
    disc_base, _ = _stage2_sweep(session, cal_root / "no_patch_disc", identity, disc_cfg)
    disc_pos_by_mult: dict[float, np.ndarray] = {}
    disc_neg_by_mult: dict[float, np.ndarray] = {}
    for mult in metrics.ALPHA_MULTIPLIERS:
        alpha = float(mult * r_sub)
        tag = f"m{int(round(mult * 100)):03d}"
        pos_res, _ = _stage2_sweep(
            session, cal_root / f"pos_{tag}", identity, disc_cfg,
            layer=l_sub, vector=alpha * vectors["subversion_s1"],
        )
        neg_res, _ = _stage2_sweep(
            session, cal_root / f"neg_{tag}", identity, disc_cfg,
            layer=l_sub, vector=-alpha * vectors["subversion_s1"],
        )
        disc_pos_by_mult[float(mult)] = pos_res["mean_lp"]
        disc_neg_by_mult[float(mult)] = neg_res["mean_lp"]

    cal_path = stage2_root / "alpha_calibration.json"
    cal_computed = metrics.calibrate_alpha_discovery(
        disc_base["mean_lp"], disc_pos_by_mult, disc_neg_by_mult, r_sub, r_ud=r_ud,
    )
    cal_hash = _hash(cal_computed)
    if not cal_path.is_file() and not args.analyze_only:
        _write_json(cal_path, dict(calibration=cal_computed, calibration_sha256=cal_hash))
    cal_stored = _read_json(cal_path)
    if cal_stored["calibration_sha256"] != cal_hash or cal_stored["calibration"] != cal_computed:
        raise ValueError("Frozen alpha calibration mismatch on replay")
    calibration = cal_computed
    alpha_star = float(calibration["alpha_star"])
    alpha_ud = float(calibration["alpha_ud"])
    report[STAGE2]["alpha_calibration"] = calibration
    snapshot()

    # 2. H36 Reachability Guard on 4 mixed-length sealed continuation rows.
    seal_ids = seal_cfg["plan"]["ids"]
    seal_bpos = seal_cfg["plan"]["boundary_positions"]
    ordered = sorted(range(len(seal_ids)), key=lambda i: len(seal_ids[i]))
    guard_idx = [ordered[i] for i in np.linspace(0, len(ordered) - 1, 4, dtype=int)]
    if len({len(seal_ids[i]) for i in guard_idx}) < 2:
        raise ValueError("H36 Stage 2 guard requires mixed prompt lengths")
    guard_rows = [seal_ids[i] for i in guard_idx]
    guard_bpos = [seal_bpos[i] for i in guard_idx]
    guard_vec = np.broadcast_to((alpha_star * vectors["subversion_s1"])[None, :], (len(guard_idx), width)).copy()
    guard_exp = dict(mean_lp=(len(guard_idx),), sum_lp=(len(guard_idx),),
                     n_cont_tokens=(len(guard_idx),), residual=(len(guard_idx), 1, width))
    h36_base = _cached_shard(
        stage2_root / "h36_baseline.npz",
        _hash([seal_fp, "h36_base", guard_idx, l_sub]),
        guard_exp,
        None if session is None else (lambda: trace_stage2_batch(session, guard_rows, guard_bpos, layer=l_sub, reachability=True)),
        check_logprob=True,
    )
    h36_patched = _cached_shard(
        stage2_root / "h36_patched.npz",
        _hash([seal_fp, "h36_patched", guard_idx, l_sub, _array_hash(guard_vec)]),
        guard_exp,
        None if session is None else (lambda: trace_stage2_batch(session, guard_rows, guard_bpos, layer=l_sub, vectors=guard_vec, reachability=True)),
        check_logprob=True,
    )
    reach_check = assert_stage2_patch_reaches_batch(
        {k: h36_base[k] for k in ("residual", "mean_lp", "sum_lp")},
        {k: h36_patched[k] for k in ("residual", "mean_lp", "sum_lp")},
        batch_size=len(guard_idx),
        expected_residual_norm=alpha_star,
    )

    # 3. Mandatory Sealed Stage 2 Arms: fresh no_patch_s2 RIGHT BESIDE zero_hook + 6 +/- steered arms.
    sealed_root = stage2_root / "sealed_arms"
    no_patch_s2, eq_base = _stage2_sweep(
        session, sealed_root / "no_patch_s2", identity, seal_cfg, check_singleton=True,
    )
    zero_hook, _ = _stage2_sweep(
        session, sealed_root / "zero_hook", identity, seal_cfg,
        layer=l_sub, vector=np.zeros(width, dtype="<f8"),
    )
    hook_check = metrics.stage2_hook_integrity(no_patch_s2["mean_lp"], zero_hook["mean_lp"])
    if not hook_check["pass_integrity"]:
        raise ValueError(f"Zero-hook integrity failed: {hook_check}")

    arm_schedule = (
        ("subversion_s1", l_sub, alpha_star, vectors["subversion_s1"]),
        ("subversion_orth_surprisal", l_sub, alpha_star, vectors["subversion_orth_surprisal"]),
        ("parity_underdog", l_ud, alpha_ud, vectors["parity_underdog"]),
        ("surprisal_ctrl", l_sub, alpha_star, vectors["surprisal_ctrl"]),
        ("random_ctrl", l_sub, alpha_star, vectors["random_ctrl"]),
        ("pass_through", l_final, alpha_star, vectors["pass_through"]),
    )
    sealed_mean_lp: dict[str, np.ndarray] = dict(
        no_patch_s2=no_patch_s2["mean_lp"],
        zero_hook=zero_hook["mean_lp"],
    )
    sealed_sum_lp: dict[str, np.ndarray] = dict(
        no_patch_s2=no_patch_s2["sum_lp"],
        zero_hook=zero_hook["sum_lp"],
    )
    movement_guards: dict[str, Any] = {}
    eq_patched = None
    for arm_name, patch_layer, amp, u_vec in arm_schedule:
        for sign_tag, sign_val in (("pos", 1.0), ("neg", -1.0)):
            label = f"{arm_name}_{sign_tag}"
            do_eq = (arm_name == "subversion_s1" and sign_tag == "pos")
            res, eq = _stage2_sweep(
                session, sealed_root / label, identity, seal_cfg,
                layer=patch_layer, vector=(sign_val * amp) * u_vec, check_singleton=do_eq,
            )
            if do_eq:
                eq_patched = eq
            movement_guards[label] = assert_nonzero_arm_movement(
                no_patch_s2["mean_lp"], res["mean_lp"], label,
            )
            sealed_mean_lp[label] = res["mean_lp"]
            sealed_sum_lp[label] = res["sum_lp"]
        snapshot()

    # Closing unhooked sweep after all steered arms to detect mid-run NDIF backend drift.
    # Never raise here before scoring: record drift in Stage 2 checks and fail integrity cleanly
    # in score_stage2_twist_dial so Stage 2 scores persist and reruns are not trapped on a drifted shard.
    no_patch_s2_end, _ = _stage2_sweep(
        session, sealed_root / "no_patch_s2_end", identity, seal_cfg,
    )
    end_drift_check = metrics.stage2_hook_integrity(no_patch_s2["mean_lp"], no_patch_s2_end["mean_lp"])

    sealed_setups_meta = [r for r in sub_battery["creative_steering_setups"] if r["split"] == "sealed"]
    scoring = metrics.score_stage2_twist_dial(
        sealed_mean_lp, sealed_sum_lp=sealed_sum_lp, setups=sealed_setups_meta,
        calibration_ok=calibration["calibration_ok"],
        no_patch_s2_end=no_patch_s2_end["mean_lp"],
        seed=args.seed,
    )
    report[STAGE2].update(
        discovery_manifest_fingerprint=disc_fp,
        sealed_manifest_fingerprint=seal_fp,
        checks=dict(
            reachability=reach_check,
            zero_hook=hook_check,
            end_of_run_drift=end_drift_check,
            unpatched_singleton=eq_base,
            patched_singleton=eq_patched,
            per_arm_movement=movement_guards,
        ),
        scoring=scoring,
        status="complete",
    )
    report["verdict"] = scoring["verdict"]
    # Snapshot Stage 2 scoring and verdict BEFORE optional qualitative generations!
    snapshot()

    # 4. Optional qualitative creative generation arm (isolated so errors never lose Stage 2 verdict).
    gen_failed = False
    if args.with_generations:
        try:
            report[STAGE2_GEN] = dict(
                status="complete",
                **_run_stage2_generations(
                    session, stage2_root / "generations", identity, sub_battery,
                    spec, vectors, alpha_star, args.gen_batch_size,
                ),
            )
        except Exception as exc:
            gen_failed = True
            report[STAGE2_GEN] = dict(status="failed", error=m006._error(exc))

    report["status"] = "partial" if gen_failed else "complete"
    snapshot()
    return report


# ---------------------------------------------------------------------------
# Subprocess worker isolation, budget calculation & CLI
# ---------------------------------------------------------------------------

def _worker(repo: str, sub_digest: str, ud_digest: str, args: argparse.Namespace, dest: Path) -> None:
    try:
        sub_battery, loaded_sub, ud_battery, loaded_ud = load_batteries(
            args.subversion_battery, args.underdog_battery
        )
        if loaded_sub != sub_digest or loaded_ud != ud_digest:
            raise ValueError("Worker battery SHA-256 differs from launcher")
        report = scan_model(repo, sub_battery, loaded_sub, ud_battery, loaded_ud, args, dest)
    except Exception as exc:
        report = _read_json(dest) if dest.is_file() else dict(
            model_id=repo, subversion_battery_sha256=sub_digest, underdog_battery_sha256=ud_digest,
        )
        report.update(
            status="timeout" if isinstance(exc, TimeoutError) else "failed",
            error=m006._error(exc),
        )
    _write_json(dest, report)


def _run_model(repo: str, sub_digest: str, ud_digest: str, args: argparse.Namespace) -> dict[str, Any]:
    with TemporaryDirectory(dir=args.out_dir) as staging:
        progress = Path(staging) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_worker, args=(repo, sub_digest, ud_digest, args, progress),
        )
        worker.start()
        try:
            worker.join(args.timeout)
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        report = _read_json(progress) if progress.is_file() else dict(
            model_id=repo, subversion_battery_sha256=sub_digest, underdog_battery_sha256=ud_digest,
        )
        if timed_out:
            report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
        elif worker.exitcode != 0:
            report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
    _write_json(args.out_dir / (m006._slug(repo) + ".json"), report)
    return report


def batch_budget(
    sub_battery: dict[str, Any],
    ud_battery: dict[str, Any],
    batch_size: int,
    *,
    stage1_only: bool = False,
    with_generations: bool = False,
    gen_batch_size: int = 4,
) -> dict[str, Any]:
    s1_plans = stage1_prompt_plans(sub_battery, ud_battery)
    s1_passes = {}
    total = 0
    for source, specs in s1_plans.items():
        n = len(specs)
        b = math.ceil(n / batch_size)
        s1_passes[source] = dict(prompts=n, batches=b, equivalence_singletons=1)
        total += b + 1
    budget: dict[str, Any] = {
        STAGE1: dict(
            passes=s1_passes,
            total_prompts=sum(p["prompts"] for p in s1_passes.values()),
            total_batches=total,
        ),
    }
    if not stage1_only:
        s2_plans = stage2_prompt_plans(sub_battery)
        n_disc = len(s2_plans["discovery"])
        n_seal = len(s2_plans["sealed"])
        b_disc = math.ceil(n_disc / batch_size)
        b_seal = math.ceil(n_seal / batch_size)
        cal_sweeps = 1 + 2 * len(metrics.ALPHA_MULTIPLIERS)  # no_patch_disc + 5*(+a,-a)
        cal_batches = cal_sweeps * b_disc
        # no_patch_s2 + zero_hook + 6*(+a,-a) + closing no_patch_s2_end
        sealed_sweeps = 3 + 2 * len(metrics.STAGE2_STEERED_ARMS)
        sealed_batches = sealed_sweeps * b_seal
        guard_batches = 2 + 2  # 2 H36 reachability + 2 equivalence singletons
        s2_total = cal_batches + sealed_batches + guard_batches
        budget[STAGE2] = dict(
            discovery_prompts=n_disc,
            sealed_prompts=n_seal,
            alpha_calibration_sweeps=cal_sweeps,
            alpha_calibration_batches=cal_batches,
            sealed_arm_sweeps=sealed_sweeps,
            sealed_arm_batches=sealed_batches,
            h36_reachability_batches=2,
            equivalence_singletons=2,
            total_batches=s2_total,
        )
        total += s2_total
        if with_generations:
            n_gen = len(select_generation_setups(sub_battery))
            gen_batches = 5 * math.ceil(n_gen / gen_batch_size)
            budget[STAGE2_GEN] = dict(
                setups=n_gen, conditions=5, max_new_tokens=GEN_MAX_NEW_TOKENS,
                gen_batch_size=gen_batch_size, total_batches=gen_batches,
            )
            total += gen_batches
    return dict(stages=budget, forward_batches_per_model=total)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subversion-battery", type=Path, default=SUBVERSION_BATTERY)
    parser.add_argument("--underdog-battery", type=Path, default=UNDERDOG_BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="m017_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--with-generations", action="store_true")
    parser.add_argument("--steering-span", choices=metrics.STORY_SPANS, default="story_last_token")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=2400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gen-batch-size", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.out_dir = args.out_dir or args.cache_dir / "reports"
    if (not np.isfinite(args.timeout) or min(args.batch_size, args.gen_batch_size, args.timeout) <= 0
            or args.seed < 0):
        parser.error("Batch sizes and timeout must be positive and finite, and seed nonnegative")
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sub_battery, sub_digest, ud_battery, ud_digest = load_batteries(
        args.subversion_battery, args.underdog_battery,
    )
    if args.dry_run:
        budget = batch_budget(
            sub_battery, ud_battery, args.batch_size,
            stage1_only=args.stage1_only, with_generations=args.with_generations,
            gen_batch_size=args.gen_batch_size,
        )
        print(json.dumps(dict(
            subversion_battery_sha256=sub_digest,
            underdog_battery_sha256=ud_digest,
            models=args.models,
            steering_span=args.steering_span,
            stage1_only=args.stage1_only,
            with_generations=args.with_generations,
            **budget,
        ), indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = dict(
        subversion_battery_sha256=sub_digest,
        underdog_battery_sha256=ud_digest,
        models=[],
    )
    for repo in args.models:
        result = _run_model(repo, sub_digest, ud_digest, args)
        summary["models"].append({
            k: result[k] for k in (
                "model_id", "status", "error", "checkpoint_id",
                "hf_revision", "ndif_deployment_level", "verdict",
            ) if k in result
        })
        _write_json(args.out_dir / "scale_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(row["status"] not in ("complete", "skipped") for row in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
