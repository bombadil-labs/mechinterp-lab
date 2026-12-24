"""M018 Move-0 Prediction-Error Exhaust & Fable Attenuation NDIF scanner.

--dry-run validates BOTH pinned batteries and prints the exact 20-batch forward budget.
--analyze-only replays cached immutable shards without opening an NDIF session.
--m017-cache-dir optionally cross-checks story_last residuals against preserved M017 shards
  and marks the run 'crosscheck_failed' (non-zero exit) if any pass fails cos >= 0.999.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import m018_surprisal_metrics as metrics
from scripts.archetype_hunt import ndif_subversion_scan as m017

m013 = m017.m013
m010 = m017.m010
m006 = m017.m006
MissingShard = m017.MissingShard
depth_grid_9 = m017.depth_grid_9
_hash = m017._hash
_array_hash = m017._array_hash
_write_json = m017._write_json
_read_json = m017._read_json
_immutable_npz = m017._immutable_npz

SUBVERSION_BATTERY = m017.SUBVERSION_BATTERY
SUBVERSION_BATTERY_SHA256 = m017.SUBVERSION_BATTERY_SHA256
UNDERDOG_BATTERY = m017.UNDERDOG_BATTERY
UNDERDOG_BATTERY_SHA256 = m017.UNDERDOG_BATTERY_SHA256

CACHE = ROOT / "cache/archetype_hunt/m018"
CACHE_REVISION = 1

PRESETS = {
    "m018_core": [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-14B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.1-8B",
        "Qwen/Qwen2.5-72B-Instruct",
    ],
    "m018_fast": [
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
    ],
}

UNDERDOG_ALL = "underdog_all"
ROCKY_S3 = "rocky_s3"
M018_PASSES = (UNDERDOG_ALL, ROCKY_S3)

MIN_RESIDUAL_COS = 0.999
# Per-token mean NLL / entropy equivalence threshold, calibrated from M017 live
# bf16 NDIF batch-vs-singleton drift (0.0027-0.0064 nats/token observed).
MAX_MEAN_NLL_DIFF = 2e-2

_WORD_RE = re.compile(r"\w+|[^\w\s]+")
_RESIDUAL_KEYS = ("resid_story_last", "resid_s3_last", "resid_s2_last")


# ---------------------------------------------------------------------------
# Fail-closed pinned battery loading
# ---------------------------------------------------------------------------

def load_subversion_battery(path: Path = SUBVERSION_BATTERY) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SUBVERSION_BATTERY_SHA256:
        raise ValueError(f"Unexpected M016 battery SHA-256: {digest}")
    return m017.load_subversion_battery(path)


def load_underdog_battery(path: Path = UNDERDOG_BATTERY) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != UNDERDOG_BATTERY_SHA256:
        raise ValueError(f"Unexpected M012 battery SHA-256: {digest}")
    return m017.load_underdog_battery(path)


def load_batteries(
    sub_path: Path = SUBVERSION_BATTERY,
    ud_path: Path = UNDERDOG_BATTERY,
) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    sub_battery, sub_digest = load_subversion_battery(sub_path)
    ud_battery, ud_digest = load_underdog_battery(ud_path)
    return sub_battery, sub_digest, ud_battery, ud_digest


# ---------------------------------------------------------------------------
# Prompt plans & strict tokenization with whole-word diff + BPE boundary checks
# ---------------------------------------------------------------------------

def prompt_plans(
    sub_battery: dict[str, Any],
    ud_battery: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Render model-independent story prompt plans for Pass 1 (192) and Pass 2 (128)."""
    plans: dict[str, list[dict[str, Any]]] = {UNDERDOG_ALL: [], ROCKY_S3: []}

    # Pass 1: all 48 M012 Level-3 quadruplets x 4 cells = 192 rows.
    for q in ud_battery["level3_quadruplets"]:
        s1, s4 = q["s1"], q["s4"]
        for cell in metrics.UNDERDOG_CELLS:
            status, outcome = cell.split("_")
            s2 = q["s2_" + status]
            s3 = q["s3_" + outcome]
            expected = " ".join((s1, s2, s3, s4))
            text = q["cells"][cell]["text"]
            if text != expected:
                raise ValueError(f"M012 {q['quadruplet_id']}/{cell}: story text mismatch")
            s2_start = len(s1) + 1
            s2_stop = s2_start + len(s2)
            s3_start = s2_stop + 1
            s3_stop = s3_start + len(s3)
            plans[UNDERDOG_ALL].append(dict(
                key=f"{q['quadruplet_id']}/{cell}",
                group_id=q["quadruplet_id"],
                split=q["split"],
                domain=q["domain"],
                cell=cell,
                pair_group=f"{q['quadruplet_id']}/{status}",
                pair_side=outcome,
                text=text,
                s1=s1,
                s2=s2,
                s3=s3,
                s4=s4,
                s2_bounds=(s2_start, s2_stop),
                s3_bounds=(s3_start, s3_stop),
            ))

    # Pass 2: all 16 M016 Section 3 Rocky octuplets x 8 cells = 128 rows.
    metrics.rocky_first_named_is_underdog(sub_battery["diegetic_vs_genre_2x2x2"])
    for o in sub_battery["diegetic_vs_genre_2x2x2"]:
        s4 = o["s4"]
        for cell in metrics.ROCKY_CELLS:
            genre, odds, winner = cell.split("|")
            s1 = o["s1_" + genre]
            s2 = o["s2_" + odds]
            s3 = o["s3_" + winner]
            expected = " ".join((s1, s2, s3, s4))
            text = o["cells"][cell]["text"]
            if text != expected:
                raise ValueError(f"M016 Rocky {o['octuplet_id']}/{cell}: story text mismatch")
            s2_start = len(s1) + 1
            s2_stop = s2_start + len(s2)
            s3_start = s2_stop + 1
            s3_stop = s3_start + len(s3)
            plans[ROCKY_S3].append(dict(
                key=f"{o['octuplet_id']}/{cell}",
                group_id=o["octuplet_id"],
                split=o["split"],
                domain=o["domain"],
                cell=cell,
                pair_group=f"{o['octuplet_id']}/{genre}/{odds}",
                pair_side=winner,
                text=text,
                s1=s1,
                s2=s2,
                s3=s3,
                s4=s4,
                s2_bounds=(s2_start, s2_stop),
                s3_bounds=(s3_start, s3_stop),
            ))

    if len(plans[UNDERDOG_ALL]) != 192 or len(plans[ROCKY_S3]) != 128:
        raise ValueError(
            f"Unexpected M018 prompt counts: underdog_all={len(plans[UNDERDOG_ALL])}, "
            f"rocky_s3={len(plans[ROCKY_S3])}"
        )
    return plans


def _char_span_indices(
    text: str,
    offsets: list[tuple[int, int]],
    start: int,
    stop: int,
    key: str,
) -> list[int]:
    """Resolve half-open character span [start, stop) to exact token indices without cross-boundary bleed."""
    indices = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start and a < b]
    if (not indices
            or any(text[offsets[i][0]:start].strip() or text[stop:offsets[i][1]].strip() for i in indices)
            or min(offsets[i][0] for i in indices) > start
            or max(offsets[i][1] for i in indices) != stop):
        raise ValueError(f"{key}: token offsets do not cleanly align with character span {(start, stop)}")
    return indices


def _align_sentence_tokens(
    tok: Any,
    spec: dict[str, Any],
) -> tuple[list[int], list[tuple[int, int]], list[int], list[int]]:
    """Tokenize full story and enforce exact offset + round-trip prefix alignment for s2 and s3."""
    key = spec["key"]
    text = spec["text"]
    ids, offsets = m013._raw(tok, text, key)
    s2_idx = _char_span_indices(text, offsets, *spec["s2_bounds"], key + "/s2")
    s3_idx = _char_span_indices(text, offsets, *spec["s3_bounds"], key + "/s3")

    # Round-trip prefix verification: fail closed if any BPE merge crosses s1/s2/s3/s4 boundaries.
    p1_ids, _ = m013._raw(tok, spec["s1"], key + "/p1")
    p12_ids, _ = m013._raw(tok, spec["s1"] + " " + spec["s2"], key + "/p12")
    p123_ids, _ = m013._raw(tok, spec["s1"] + " " + spec["s2"] + " " + spec["s3"], key + "/p123")

    if (ids[:len(p1_ids)] != p1_ids
            or ids[:len(p12_ids)] != p12_ids
            or ids[:len(p123_ids)] != p123_ids):
        raise ValueError(f"{key}: BPE boundary merge detected across s1/s2/s3/s4 prefix boundaries")
    if (s2_idx[0] != len(p1_ids)
            or s2_idx[-1] != len(p12_ids) - 1
            or s3_idx[0] != len(p12_ids)
            or s3_idx[-1] != len(p123_ids) - 1):
        raise ValueError(f"{key}: offset span boundaries disagree with prefix round-trip boundaries")
    if not (0 < s2_idx[0] <= s2_idx[-1] < s3_idx[0] <= s3_idx[-1] < len(ids) - 1):
        raise ValueError(f"{key}: invalid sentence token ordering")
    return ids, offsets, s2_idx, s3_idx


def _whole_word_diff_char_spans(s3_a: str, s3_b: str, pair_label: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Diff paired s3 texts at whole-word granularity so swapped names & shared-suffix words stay intact."""
    words_a = [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(s3_a)]
    words_b = [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(s3_b)]
    sm = difflib.SequenceMatcher(
        a=[w[0] for w in words_a],
        b=[w[0] for w in words_b],
        autojunk=False,
    )
    a_spans = [
        (words_a[k][1], words_a[k][2])
        for tag, i1, i2, _j1, _j2 in sm.get_opcodes()
        if tag != "equal"
        for k in range(i1, i2)
    ]
    b_spans = [
        (words_b[k][1], words_b[k][2])
        for tag, _i1, _i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
        for k in range(j1, j2)
    ]
    if not a_spans or not b_spans:
        raise ValueError(f"{pair_label}: empty whole-word s3 diff")
    return a_spans, b_spans


def _map_word_spans_to_s3_tokens(
    s3_indices: list[int],
    offsets: list[tuple[int, int]],
    s3_char_start: int,
    word_char_spans: list[tuple[int, int]],
    label: str,
) -> list[int]:
    """Map whole-word character spans within s3 to ALL overlapping s3 token indices."""
    matched: set[int] = set()
    for w_start, w_stop in word_char_spans:
        abs_start = s3_char_start + w_start
        abs_stop = s3_char_start + w_stop
        word_toks = [
            tok_i
            for tok_i in s3_indices
            if offsets[tok_i][0] < offsets[tok_i][1]
            and offsets[tok_i][0] < abs_stop
            and offsets[tok_i][1] > abs_start
        ]
        if not word_toks:
            raise ValueError(f"{label}: differing word span {(abs_start, abs_stop)} matched zero tokens")
        matched.update(word_toks)
    out = sorted(matched)
    if not out:
        raise ValueError(f"{label}: empty mapped s3_diff token span")
    return out


def _post_prefix_s3_spans(
    s3_a_indices: list[int],
    s3_a_tokens: list[int],
    s3_b_indices: list[int],
    s3_b_tokens: list[int],
    pair_label: str,
) -> tuple[list[int], list[int]]:
    """Return s3 spans from the first differing token onward (preserves exact M_prosp invariance)."""
    common_len = min(len(s3_a_tokens), len(s3_b_tokens))
    first_diff = next(
        (k for k in range(common_len) if s3_a_tokens[k] != s3_b_tokens[k]),
        common_len,
    )
    if s3_a_tokens[:first_diff] != s3_b_tokens[:first_diff]:
        raise ValueError(f"{pair_label}: shared s3 opening prefix mismatch")
    a_post = s3_a_indices[first_diff:]
    b_post = s3_b_indices[first_diff:]
    if not a_post or not b_post:
        raise ValueError(f"{pair_label}: empty s3_post_prefix span")
    return a_post, b_post


def encode_m018_pass(tok: Any, source: str, specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Encode Pass 1 (underdog_all) or Pass 2 (rocky_s3) with whole-word s3_diff & exact spans."""
    if source not in M018_PASSES:
        raise ValueError(f"Unknown M018 pass: {source!r}")
    is_rocky = source == ROCKY_S3
    side_a, side_b = ("a_wins", "b_wins") if is_rocky else ("win", "loss")

    keys = [s["key"] for s in specs]
    ids_list: list[list[int]] = []
    offsets_list: list[list[tuple[int, int]]] = []
    s2_spans: list[list[int]] = []
    s3_full_spans: list[list[int]] = []
    readout_positions: list[list[int]] = []

    pair_lookup: dict[str, dict[str, int]] = {}
    for idx, spec in enumerate(specs):
        ids, offsets, s2_idx, s3_idx = _align_sentence_tokens(tok, spec)
        ids_list.append(ids)
        offsets_list.append(offsets)
        s2_spans.append(s2_idx)
        s3_full_spans.append(s3_idx)
        # [story_last, s3_last, s2_last]
        readout_positions.append([len(ids) - 1, s3_idx[-1], s2_idx[-1]])
        pg = spec["pair_group"]
        side = spec["pair_side"]
        pair_lookup.setdefault(pg, {})[side] = idx

    s3_diff_spans: list[list[int]] = [[] for _ in specs]
    s3_post_prefix_spans: list[list[int]] | None = ([[] for _ in specs] if is_rocky else None)

    for pair_label, sides in pair_lookup.items():
        if set(sides.keys()) != {side_a, side_b}:
            raise ValueError(f"{pair_label}: incomplete outcome pair {list(sides.keys())}")
        ia, ib = sides[side_a], sides[side_b]
        s3_a_idx, s3_b_idx = s3_full_spans[ia], s3_full_spans[ib]
        if s3_a_idx[0] != s3_b_idx[0] or ids_list[ia][:s3_a_idx[0]] != ids_list[ib][:s3_b_idx[0]]:
            raise ValueError(f"{pair_label}: tokenized s1+s2 prefix differs across paired s3 outcomes")

        # Whole-word diff mapped onto ALL overlapping s3 tokens (fixes subword/name misalignment!).
        a_word_spans, b_word_spans = _whole_word_diff_char_spans(
            specs[ia]["s3"], specs[ib]["s3"], pair_label,
        )
        s3_diff_spans[ia] = _map_word_spans_to_s3_tokens(
            s3_a_idx, offsets_list[ia], specs[ia]["s3_bounds"][0], a_word_spans, pair_label + "/" + side_a,
        )
        s3_diff_spans[ib] = _map_word_spans_to_s3_tokens(
            s3_b_idx, offsets_list[ib], specs[ib]["s3_bounds"][0], b_word_spans, pair_label + "/" + side_b,
        )

        if is_rocky and s3_post_prefix_spans is not None:
            a_toks = [ids_list[ia][t] for t in s3_a_idx]
            b_toks = [ids_list[ib][t] for t in s3_b_idx]
            a_post, b_post = _post_prefix_s3_spans(s3_a_idx, a_toks, s3_b_idx, b_toks, pair_label)
            s3_post_prefix_spans[ia] = a_post
            s3_post_prefix_spans[ib] = b_post

    if any(not sp for sp in s3_diff_spans):
        raise ValueError(f"{source}: missing s3_diff span on one or more rows")
    if is_rocky and (s3_post_prefix_spans is None or any(not sp for sp in s3_post_prefix_spans)):
        raise ValueError(f"{source}: missing s3_post_prefix span on one or more rows")

    max_s3_len = max(len(sp) for sp in s3_full_spans)
    plan: dict[str, Any] = dict(
        keys=keys,
        ids=ids_list,
        readout_positions=readout_positions,
        s2_spans=s2_spans,
        s3_full_spans=s3_full_spans,
        s3_diff_spans=s3_diff_spans,
        max_s3_len=int(max_s3_len),
    )
    if is_rocky:
        plan["s3_post_prefix_spans"] = s3_post_prefix_spans
    return plan


# ---------------------------------------------------------------------------
# Remote nnsight 0.8.4 trace function (s3-windowed logits, per-token s3 NLL/entropy)
# ---------------------------------------------------------------------------

def _build_windowed_mask(
    batch_size: int,
    win_start: int,
    win_len: int,
    offsets: list[int],
    rows: list[list[int]],
    spans: list[list[int]],
    label: str,
):
    import torch

    mask = torch.zeros(batch_size, win_len, dtype=torch.float32)
    counts = np.empty(batch_size, dtype=np.int32)
    for i, (row, span) in enumerate(zip(rows, spans, strict=True)):
        if not span or min(span) < 1 or max(span) >= len(row):
            raise ValueError(f"{label}: invalid token span {span} for row length {len(row)}")
        uniq = sorted(set(span))
        if len(uniq) != len(span):
            raise ValueError(f"{label}: duplicate indices in span {span}")
        cols = [offsets[i] + t - 1 - win_start for t in uniq]
        if min(cols) < 0 or max(cols) >= win_len:
            raise ValueError(f"{label}: span column outside s3 logit window [0, {win_len})")
        mask[i, cols] = 1.0
        counts[i] = len(uniq)
    return mask, counts


def trace_m018_batch(
    session: Any,
    rows: list[list[int]],
    readout_positions: list[list[int]],
    s3_full_spans: list[list[int]],
    s3_diff_spans: list[list[int]],
    layers: list[int],
    *,
    s3_post_prefix_spans: list[list[int]] | None = None,
    max_s3_len: int | None = None,
) -> dict[str, np.ndarray]:
    """Extract 9-layer residuals + remote s3-windowed teacher-forced NLLs and entropies.

    Slices lm_head.output to ONLY the batch's [win_start : win_stop] s3 prediction window
    BEFORE casting to float32 and calling log_softmax (~4x remote VRAM reduction on 72B),
    and returns tiny per-token [B, win_len] NLL/entropy tensors (never [B, T, V] logits).
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M018 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    # One-hot readout weights [B, 3, T] for (story_last, s3_last, s2_last).
    weights = torch.zeros(batch_size, 3, seq_len, dtype=torch.float32)
    for i, (row, pos3) in enumerate(zip(rows, readout_positions, strict=True)):
        if len(pos3) != 3 or any(p < 0 or p >= len(row) for p in pos3):
            raise ValueError(f"Invalid readout positions {pos3} for row length {len(row)}")
        for r_idx, p in enumerate(pos3):
            weights[i, r_idx, offsets[i] + p] = 1.0

    # Minimal batch-wide s3 prediction window in padded logit coordinates [win_start, win_stop).
    win_start = min(offsets[i] + min(sp) - 1 for i, sp in enumerate(s3_full_spans))
    win_stop = max(offsets[i] + max(sp) for i, sp in enumerate(s3_full_spans))
    if not (0 <= win_start < win_stop <= seq_len - 1):
        raise ValueError(f"Invalid s3 logit window [{win_start}, {win_stop}) for seq_len={seq_len}")
    win_len = win_stop - win_start

    full_mask, full_counts = _build_windowed_mask(
        batch_size, win_start, win_len, offsets, rows, s3_full_spans, "s3_full",
    )
    diff_mask, diff_counts = _build_windowed_mask(
        batch_size, win_start, win_len, offsets, rows, s3_diff_spans, "s3_diff",
    )
    post_mask, post_counts = (
        (None, None)
        if s3_post_prefix_spans is None
        else _build_windowed_mask(
            batch_size, win_start, win_len, offsets, rows, s3_post_prefix_spans, "s3_post_prefix",
        )
    )

    pad_s3_len = int(max(len(sp) for sp in s3_full_spans) if max_s3_len is None else max_s3_len)
    if pad_s3_len < max(len(sp) for sp in s3_full_spans):
        raise ValueError(f"max_s3_len={pad_s3_len} smaller than longest s3 span in batch")

    model, embed, blocks, lm_head = session.model, session.embed, session.blocks, session.lm_head
    cap = session.softcap

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            pooled = []
            for layer in layers:
                o = embed.output if layer == 0 else blocks[layer - 1].output
                h = (o if isinstance(o, torch.Tensor) else o[0]).float()
                pooled.append(torch.bmm(weights.to(h.device), h).cpu())
            residual = torch.stack(pooled, dim=1).save()

            # Slice BEFORE float32 cast and log_softmax to cut remote VRAM ~4x on 72B.
            pred = lm_head.output[:, win_start:win_stop, :].float()
            if cap is not None:
                pred = torch.tanh(pred / cap) * cap
            targets = ids[:, win_start + 1 : win_stop + 1].to(pred.device)
            log_probs = torch.log_softmax(pred, dim=-1)
            tok_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            probs = log_probs.exp()
            tok_ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1)

            fm = full_mask.to(tok_nll.device)
            dm = diff_mask.to(tok_nll.device)
            full_nll_dev = (tok_nll * fm).sum(dim=-1)
            s3_full_nll = full_nll_dev.cpu().save()
            s3_full_mean_nll = (full_nll_dev / fm.sum(dim=-1)).cpu().save()
            s3_diff_nll = (tok_nll * dm).sum(dim=-1).cpu().save()
            win_tok_nll = tok_nll.cpu().save()
            win_tok_ent = tok_ent.cpu().save()
            if post_mask is not None:
                pm = post_mask.to(tok_nll.device)
                s3_post_prefix_nll = (tok_nll * pm).sum(dim=-1).cpu().save()
                s3_mean_entropy = ((tok_ent * pm).sum(dim=-1) / pm.sum(dim=-1)).cpu().save()
        return tracer

    response = session.run_trace(build)
    res_np = response["residual"].detach().float().cpu().numpy().astype(np.float32)  # [B, L, 3, D]
    win_nll_np = response["win_tok_nll"].detach().float().cpu().numpy().astype(np.float32)
    win_ent_np = response["win_tok_ent"].detach().float().cpu().numpy().astype(np.float32)

    s3_token_nlls = np.zeros((batch_size, pad_s3_len), dtype=np.float32)
    s3_token_entropies = np.zeros((batch_size, pad_s3_len), dtype=np.float32)
    for i, sp in enumerate(s3_full_spans):
        cols = [offsets[i] + t - 1 - win_start for t in sp]
        s3_token_nlls[i, : len(sp)] = win_nll_np[i, cols]
        s3_token_entropies[i, : len(sp)] = win_ent_np[i, cols]

    out: dict[str, np.ndarray] = dict(
        resid_story_last=np.ascontiguousarray(res_np[:, :, 0, :], dtype=np.float32),
        resid_s3_last=np.ascontiguousarray(res_np[:, :, 1, :], dtype=np.float32),
        resid_s2_last=np.ascontiguousarray(res_np[:, :, 2, :], dtype=np.float32),
        s3_full_nll=response["s3_full_nll"].detach().float().cpu().numpy().astype(np.float32),
        s3_full_mean_nll=response["s3_full_mean_nll"].detach().float().cpu().numpy().astype(np.float32),
        s3_diff_nll=response["s3_diff_nll"].detach().float().cpu().numpy().astype(np.float32),
        s3_full_token_count=full_counts,
        s3_diff_token_count=diff_counts,
        s3_token_nlls=s3_token_nlls,
        s3_token_entropies=s3_token_entropies,
        s3_token_lengths=full_counts.copy(),
    )
    if post_mask is not None and post_counts is not None:
        out["s3_post_prefix_nll"] = response["s3_post_prefix_nll"].detach().float().cpu().numpy().astype(np.float32)
        out["s3_post_prefix_token_count"] = post_counts
        out["s3_mean_entropy"] = response["s3_mean_entropy"].detach().float().cpu().numpy().astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Shard validation, caching & per-token singleton equivalence guards
# ---------------------------------------------------------------------------

def _expected_shard_shapes(
    source: str,
    batch_len: int,
    n_layers: int,
    width: int,
    max_s3_len: int,
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "resid_story_last": (batch_len, n_layers, width),
        "resid_s3_last": (batch_len, n_layers, width),
        "resid_s2_last": (batch_len, n_layers, width),
        "s3_full_nll": (batch_len,),
        "s3_full_mean_nll": (batch_len,),
        "s3_diff_nll": (batch_len,),
        "s3_full_token_count": (batch_len,),
        "s3_diff_token_count": (batch_len,),
        "s3_token_nlls": (batch_len, max_s3_len),
        "s3_token_entropies": (batch_len, max_s3_len),
        "s3_token_lengths": (batch_len,),
    }
    if source == ROCKY_S3:
        shapes["s3_post_prefix_nll"] = (batch_len,)
        shapes["s3_post_prefix_token_count"] = (batch_len,)
        shapes["s3_mean_entropy"] = (batch_len,)
    return shapes


def _validate_m018_shard(
    data: dict[str, np.ndarray],
    expected: dict[str, tuple[int, ...]],
    source: str,
) -> None:
    if (set(data.keys()) != set(expected.keys())
            or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in expected.items())):
        raise ValueError(f"Invalid M018 shard shapes or nonfinite entries for {source}; expected {expected}")
    for rk in _RESIDUAL_KEYS:
        if np.any(np.linalg.norm(data[rk], axis=-1) <= 1e-6):
            raise ValueError(f"Zero-norm residual detected in {rk} for {source}")
    if np.any(data["s3_full_token_count"] < 1) or np.any(data["s3_diff_token_count"] < 1):
        raise ValueError(f"Non-positive token count in {source} shard")
    if not np.array_equal(data["s3_token_lengths"], data["s3_full_token_count"]):
        raise ValueError(f"s3_token_lengths disagrees with s3_full_token_count in {source}")
    if (np.any(data["s3_full_nll"] < -1e-5)
            or np.any(data["s3_diff_nll"] < -1e-5)
            or np.any(data["s3_token_nlls"] < -1e-5)
            or np.any(data["s3_token_entropies"] < -1e-5)):
        raise ValueError(f"Negative NLL or entropy detected in {source} shard")
    if not np.allclose(
        data["s3_full_nll"] / data["s3_full_token_count"],
        data["s3_full_mean_nll"],
        rtol=1e-4,
        atol=1e-5,
    ):
        raise ValueError(f"Inconsistent s3_full_nll / s3_full_token_count vs s3_full_mean_nll in {source}")
    max_s3_len = data["s3_token_nlls"].shape[1]
    for i, length in enumerate(data["s3_token_lengths"].tolist()):
        if not (1 <= length <= max_s3_len):
            raise ValueError(f"Invalid s3_token_lengths[{i}]={length} for max_s3_len={max_s3_len}")
        if length < max_s3_len and (
            np.any(data["s3_token_nlls"][i, length:] != 0.0)
            or np.any(data["s3_token_entropies"][i, length:] != 0.0)
        ):
            raise ValueError(f"Nonzero padding in s3_token arrays at row {i} of {source}")
    if not np.allclose(data["s3_token_nlls"].sum(axis=1), data["s3_full_nll"], rtol=1e-4, atol=1e-4):
        raise ValueError(f"Row sums of s3_token_nlls disagree with s3_full_nll in {source}")
    if source == ROCKY_S3:
        if np.any(data["s3_post_prefix_token_count"] < 1):
            raise ValueError("Non-positive s3_post_prefix_token_count in rocky_s3 shard")
        if np.any(data["s3_post_prefix_nll"] < -1e-5) or np.any(data["s3_mean_entropy"] < -1e-5):
            raise ValueError("Negative NLL or entropy detected in rocky_s3 shard")


def _load_verified_shard(
    path: Path,
    fingerprint: str,
    expected: dict[str, tuple[int, ...]],
    source: str,
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        data = {k: stored[k] for k in stored.files if k not in {"fingerprint", "output_sha256"}}
        if (str(stored["fingerprint"]) != fingerprint
                or str(stored["output_sha256"]) != _hash({k: _array_hash(v) for k, v in data.items()})):
            raise ValueError(f"Shard fingerprint mismatch in {path}")
    _validate_m018_shard(data, expected, source)
    return data


def _write_verified_shard(
    path: Path,
    fingerprint: str,
    data: dict[str, np.ndarray],
) -> None:
    _immutable_npz(
        path,
        fingerprint=fingerprint,
        output_sha256=_hash({k: _array_hash(v) for k, v in data.items()}),
        **data,
    )


def _cached_m018_shard(
    path: Path,
    fingerprint: str,
    expected: dict[str, tuple[int, ...]],
    source: str,
    acquire,
) -> dict[str, np.ndarray]:
    if not path.is_file():
        if acquire is None:
            raise MissingShard(f"Missing cached M018 shard {path}")
        data = acquire()
        _validate_m018_shard(data, expected, source)
        _write_verified_shard(path, fingerprint, data)
    return _load_verified_shard(path, fingerprint, expected, source)


def check_singleton_equivalence(
    batch: dict[str, np.ndarray],
    single: dict[str, np.ndarray],
    j: int,
    source: str,
) -> dict[str, Any]:
    """Enforce cos >= 0.999 on all 3 residual tensors and bf16-calibrated per-token NLL/entropy gates.

    Hard per-token gate (<= MAX_MEAN_NLL_DIFF = 2e-2) applies to s3_full_mean_nll and (for Rocky)
    s3_post_prefix_mean_nll and s3_mean_entropy. For the short (~4-token) s3_diff span, the
    per-token limit scales as MAX_MEAN_NLL_DIFF * sqrt(max(1.0, n_full / max(1, n_diff))) to
    prevent false bf16 aborts while still catching corruption. Exact summed NLL diffs are
    recorded as an explicit reported noise-floor field.
    """
    cos_by_key: dict[str, float] = {}
    for rk in _RESIDUAL_KEYS:
        a = batch[rk][j].astype(np.float64)
        b = single[rk][0].astype(np.float64)
        norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        if np.any(norms <= 0.0):
            raise ValueError(f"Zero-norm singleton residual during {source} equivalence check ({rk})")
        cos_by_key[rk] = float(np.min(np.sum(a * b, axis=-1) / norms))
    min_cos = min(cos_by_key.values())
    if min_cos < MIN_RESIDUAL_COS:
        raise ValueError(
            f"Failed {source} shortest-row residual equivalence: min_residual_cos={min_cos:.6f} "
            f"< {MIN_RESIDUAL_COS} ({cos_by_key})"
        )

    n_full = int(batch["s3_full_token_count"][j])
    n_diff = int(batch["s3_diff_token_count"][j])
    s3_diff_mean_diff = float(abs(
        float(batch["s3_diff_nll"][j]) / float(n_diff)
        - float(single["s3_diff_nll"][0]) / float(single["s3_diff_token_count"][0])
    ))
    s3_diff_mean_limit = float(MAX_MEAN_NLL_DIFF * math.sqrt(max(1.0, n_full / max(1, n_diff))))

    primary_mean_diff_by_metric: dict[str, float] = {
        "s3_full_mean_nll": float(abs(float(batch["s3_full_mean_nll"][j]) - float(single["s3_full_mean_nll"][0]))),
    }
    sum_nll_abs_diff: dict[str, float] = {
        "s3_full_nll": float(abs(float(batch["s3_full_nll"][j]) - float(single["s3_full_nll"][0]))),
        "s3_diff_nll": float(abs(float(batch["s3_diff_nll"][j]) - float(single["s3_diff_nll"][0]))),
    }
    if source == ROCKY_S3:
        primary_mean_diff_by_metric["s3_post_prefix_mean_nll"] = float(abs(
            float(batch["s3_post_prefix_nll"][j]) / float(batch["s3_post_prefix_token_count"][j])
            - float(single["s3_post_prefix_nll"][0]) / float(single["s3_post_prefix_token_count"][0])
        ))
        primary_mean_diff_by_metric["s3_mean_entropy"] = float(abs(
            float(batch["s3_mean_entropy"][j]) - float(single["s3_mean_entropy"][0])
        ))
        sum_nll_abs_diff["s3_post_prefix_nll"] = float(abs(
            float(batch["s3_post_prefix_nll"][j]) - float(single["s3_post_prefix_nll"][0])
        ))

    mean_diff_by_metric = dict(primary_mean_diff_by_metric, s3_diff_mean_nll=s3_diff_mean_diff)
    max_primary_mean_diff = max(primary_mean_diff_by_metric.values())
    if max_primary_mean_diff > MAX_MEAN_NLL_DIFF:
        raise ValueError(
            f"Failed {source} shortest-row per-token NLL equivalence: "
            f"max_abs_primary_mean_nll_diff={max_primary_mean_diff:.6f} > {MAX_MEAN_NLL_DIFF} "
            f"({primary_mean_diff_by_metric})"
        )
    if s3_diff_mean_diff > s3_diff_mean_limit:
        raise ValueError(
            f"Failed {source} shortest-row scaled s3_diff per-token NLL equivalence: "
            f"s3_diff_mean_diff={s3_diff_mean_diff:.6f} > s3_diff_mean_limit={s3_diff_mean_limit:.6f} "
            f"(n_full={n_full}, n_diff={n_diff})"
        )
    return dict(
        shortest_row_index=int(j),
        min_residual_cos=min_cos,
        min_residual_cos_by_readout=cos_by_key,
        max_abs_mean_nll_diff=max_primary_mean_diff,
        mean_nll_abs_diff_by_metric=mean_diff_by_metric,
        s3_diff_mean_diff=s3_diff_mean_diff,
        s3_diff_mean_limit=s3_diff_mean_limit,
        sum_nll_abs_diff=sum_nll_abs_diff,
        max_abs_sum_nll_diff=max(sum_nll_abs_diff.values()),
        threshold_min_residual_cos=MIN_RESIDUAL_COS,
        threshold_max_mean_nll_diff=MAX_MEAN_NLL_DIFF,
        passed=True,
    )


# ---------------------------------------------------------------------------
# Optional read-only cross-check against preserved M017 shards
# ---------------------------------------------------------------------------

def crosscheck_m017_shards(
    m017_cache_dir: Path,
    repo: str,
    *,
    ud_resid_story_last: np.ndarray,
    rocky_resid_story_last: np.ndarray,
    layers: list[int],
    ud_battery: dict[str, Any],
) -> dict[str, Any]:
    """Compare M018 story_last residuals against preserved M017 Stage-1 shards when available.

    - If this model has no M017 cache directory/checkpoint on disk -> crosscheck_status='unavailable'
      (does not fail the M018 run; e.g. Llama-3.1-8B base or Qwen2.5-72B).
    - If an M017 checkpoint exists -> requires BOTH 'underdog_disc' and 'rocky_s3' passes to be
      present and pass min_cos >= 0.999; otherwise crosscheck_status='failed' (passed=False).
    """
    m017_root = Path(m017_cache_dir) / m006._slug(repo)
    current_path = m017_root / "current.json"
    if not m017_root.is_dir() or not current_path.is_file():
        return dict(
            available=False,
            crosscheck_status="unavailable",
            passed=None,
            reason=f"No M017 cache directory/checkpoint found at {m017_root}",
        )
    m017_ckpt = _read_json(current_path)["checkpoint_id"]
    m017_id = _read_json(m017_root / m017_ckpt / "identity.json")
    if list(m017_id["layers"]) != list(layers) or int(m017_id["width"]) != ud_resid_story_last.shape[-1]:
        return dict(
            available=True,
            crosscheck_status="failed",
            passed=False,
            m017_checkpoint_id=m017_ckpt,
            reason="M017 layer grid or width differs from M018",
        )

    def _load_pass_story_last(pass_name: str) -> np.ndarray | None:
        manifests = sorted((m017_root / m017_ckpt).glob(f"{pass_name}-*.json"))
        if not manifests:
            return None
        manifest = _read_json(manifests[0])
        fp = manifest["fingerprint"]
        pass_dir = m017_root / "passes" / fp
        if not pass_dir.is_dir():
            return None
        chunks = []
        for shard in sorted(p for p in pass_dir.glob("*.npz") if p.name != "singleton.npz"):
            with np.load(shard, allow_pickle=False) as stored:
                chunks.append(stored["residual"][:, :, 0, :])
        return np.concatenate(chunks, axis=0) if chunks else None

    def _cos_summary(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        af = a.astype(np.float64)
        bf = b.astype(np.float64)
        denom = np.linalg.norm(af, axis=-1) * np.linalg.norm(bf, axis=-1)
        cos = np.sum(af * bf, axis=-1) / np.maximum(denom, 1e-12)
        return dict(
            n_rows=int(af.shape[0]),
            min_cos=float(np.min(cos)),
            median_cos=float(np.median(cos)),
            mean_cos=float(np.mean(cos)),
            passed=bool(np.min(cos) >= MIN_RESIDUAL_COS),
        )

    required_passes = ("underdog_disc", "rocky_s3")
    checks: dict[str, Any] = {}
    ud_disc_mask, _ = metrics._split_rows(ud_battery["level3_quadruplets"], "M012")
    m017_ud = _load_pass_story_last(m017.UNDERDOG_DISC)
    if m017_ud is not None:
        m018_ud_disc = ud_resid_story_last[ud_disc_mask].reshape(-1, len(layers), ud_resid_story_last.shape[-1])
        if m017_ud.shape == m018_ud_disc.shape:
            checks["underdog_disc"] = _cos_summary(m018_ud_disc, m017_ud)

    m017_rk = _load_pass_story_last(m017.ROCKY_S3)
    if m017_rk is not None:
        m018_rk = rocky_resid_story_last.reshape(-1, len(layers), rocky_resid_story_last.shape[-1])
        if m017_rk.shape == m018_rk.shape:
            checks["rocky_s3"] = _cos_summary(m018_rk, m017_rk)

    missing_passes = [p for p in required_passes if p not in checks]
    all_passed = (not missing_passes) and all(checks[p]["passed"] for p in required_passes)
    reason = (
        f"Missing required M017 cross-check pass(es): {missing_passes}"
        if missing_passes
        else (None if all_passed else f"M017 shard cross-check failed (< {MIN_RESIDUAL_COS} cosine)")
    )
    return dict(
        available=True,
        crosscheck_status="passed" if all_passed else "failed",
        passed=all_passed,
        missing_passes=missing_passes,
        reason=reason,
        m017_checkpoint_id=m017_ckpt,
        m017_hf_revision=m017_id.get("hf_revision"),
        passes=checks,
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


def _pass_manifest(
    session: Any,
    checkpoint: str,
    source: str,
    specs: list[dict[str, Any]],
    identity: dict[str, Any],
    batch_size: int,
    path: Path,
) -> tuple[dict[str, Any], str]:
    keys = [s["key"] for s in specs]
    text_sha = _hash([s["text"] for s in specs])
    if not path.is_file() and session is not None:
        plan = encode_m018_pass(session.tok, source, specs)
        m017._verify_fallback_texts(session, [s["text"] for s in specs], keys)
        config = dict(
            checkpoint_id=checkpoint,
            source=source,
            batch_size=batch_size,
            prompt_text_sha256=text_sha,
            layers=identity["layers"],
            width=identity["width"],
            plan=plan,
        )
        _write_json(path, dict(config=config, fingerprint=_hash(config)))
    manifest = _read_json(path)
    config = manifest["config"]
    if (_hash(config) != manifest["fingerprint"]
            or config["checkpoint_id"] != checkpoint
            or config["source"] != source
            or config["batch_size"] != batch_size
            or config["prompt_text_sha256"] != text_sha
            or config["plan"]["keys"] != keys):
        raise ValueError(f"Invalid M018 manifest for {source}")
    return config, manifest["fingerprint"]


def _extract_m018_pass(
    session: Any,
    directory: Path,
    identity: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any], int]:
    plan = config["plan"]
    source = config["source"]
    layers, width, size = identity["layers"], identity["width"], config["batch_size"]
    max_s3_len = int(plan["max_s3_len"])
    is_rocky = source == ROCKY_S3
    chunks: list[dict[str, np.ndarray]] = []
    reused = 0
    equiv = None

    n_rows = len(plan["ids"])
    for start in range(0, n_rows, size):
        rows = plan["ids"][start:start + size]
        pos3 = plan["readout_positions"][start:start + size]
        full_sp = plan["s3_full_spans"][start:start + size]
        diff_sp = plan["s3_diff_spans"][start:start + size]
        post_sp = plan["s3_post_prefix_spans"][start:start + size] if is_rocky else None

        shard_path = directory / f"{start:05d}.npz"
        fp = _hash([config["checkpoint_id"], source, start, rows, pos3, full_sp, diff_sp, post_sp, layers, max_s3_len])
        expected = _expected_shard_shapes(source, len(rows), len(layers), width, max_s3_len)

        if start == 0:
            # Verify batch-0 vs singleton equivalence BEFORE persisting either shard,
            # so a failed equivalence check can NEVER wedge future resumes on disk.
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_path = directory / "singleton.npz"
            s_post = [post_sp[j]] if post_sp is not None else None
            s_fp = _hash([
                config["checkpoint_id"], source, "singleton", j,
                rows[j], pos3[j], full_sp[j], diff_sp[j], s_post, layers, max_s3_len,
            ])
            s_exp = _expected_shard_shapes(source, 1, len(layers), width, max_s3_len)
            if shard_path.is_file() and s_path.is_file():
                batch = _load_verified_shard(shard_path, fp, expected, source)
                single = _load_verified_shard(s_path, s_fp, s_exp, source)
                equiv = check_singleton_equivalence(batch, single, j, source)
                reused += 1
            else:
                if session is None:
                    missing = shard_path if not shard_path.is_file() else s_path
                    raise MissingShard(f"Missing cached M018 shard {missing}")
                batch = (
                    _load_verified_shard(shard_path, fp, expected, source)
                    if shard_path.is_file()
                    else trace_m018_batch(
                        session, rows, pos3, full_sp, diff_sp, layers,
                        s3_post_prefix_spans=post_sp, max_s3_len=max_s3_len,
                    )
                )
                _validate_m018_shard(batch, expected, source)
                single = (
                    _load_verified_shard(s_path, s_fp, s_exp, source)
                    if s_path.is_file()
                    else trace_m018_batch(
                        session, [rows[j]], [pos3[j]], [full_sp[j]], [diff_sp[j]], layers,
                        s3_post_prefix_spans=s_post, max_s3_len=max_s3_len,
                    )
                )
                _validate_m018_shard(single, s_exp, source)
                equiv = check_singleton_equivalence(batch, single, j, source)
                if not shard_path.is_file():
                    _write_verified_shard(shard_path, fp, batch)
                if not s_path.is_file():
                    _write_verified_shard(s_path, s_fp, single)
        else:
            was_cached = shard_path.is_file()
            acquire = None if session is None else (
                lambda r=rows, p=pos3, fs=full_sp, ds=diff_sp, ps=post_sp: trace_m018_batch(
                    session, r, p, fs, ds, layers, s3_post_prefix_spans=ps, max_s3_len=max_s3_len,
                )
            )
            batch = _cached_m018_shard(shard_path, fp, expected, source, acquire)
            if was_cached:
                reused += 1

        chunks.append(batch)

    assert equiv is not None
    merged = {
        k: np.concatenate([c[k] for c in chunks], axis=0)
        for k in chunks[0].keys()
    }
    return merged, equiv, reused


def _reshape_pass_payload(
    raw: dict[str, np.ndarray],
    n_groups: int,
    n_cells: int,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, arr in raw.items():
        out[k] = arr.reshape(n_groups, n_cells, *arr.shape[1:])
    return out


def scan_model(
    repo: str,
    sub_battery: dict[str, Any],
    sub_digest: str,
    ud_battery: dict[str, Any],
    ud_digest: str,
    args: argparse.Namespace,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run or replay the 20-batch M018 Move-0 scan and offline diagnostic analyses for one model."""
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
                    model_id=repo,
                    subversion_battery_sha256=sub_digest,
                    underdog_battery_sha256=ud_digest,
                    status="skipped",
                    ndif_deployment_level=deployment,
                )
        session = _open_session(repo, sub_digest, args.timeout)
        identity = _session_identity(session, sub_digest, ud_digest)
        checkpoint = _hash(identity)
        _write_json(root / checkpoint / "identity.json", identity)
        _write_json(root / "current.json", dict(checkpoint_id=checkpoint))

    if (checkpoint != _hash(identity)
            or identity["model_id"] != repo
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
        session_metadata=identity["session_metadata"],
        ndif_deployment_level=deployment,
        analyze_only=args.analyze_only,
        status="running",
    )

    def snapshot():
        report["jobs_submitted"] = 0 if session is None else session.n_jobs_submitted
        if progress_path is not None:
            _write_json(progress_path, report)

    snapshot()
    ckpt_dir = root / checkpoint
    plans = prompt_plans(sub_battery, ud_battery)

    pass_raw: dict[str, dict[str, np.ndarray]] = {}
    pass_meta: dict[str, Any] = {}
    for source in M018_PASSES:
        m_path = ckpt_dir / f"{source}-{args.batch_size}.json"
        config, fp = _pass_manifest(session, checkpoint, source, plans[source], identity, args.batch_size, m_path)
        with m010._pass_cache(root, fp, writable=session is not None) as pass_dir:
            merged, equiv, reused = _extract_m018_pass(session, pass_dir, identity, config)
        pass_raw[source] = merged
        pass_meta[source] = dict(
            fingerprint=fp,
            prompts=len(plans[source]),
            batch_size=args.batch_size,
            max_s3_len=int(config["plan"]["max_s3_len"]),
            equivalence=equiv,
            reused_batches=reused,
        )
        snapshot()

    ud_payload = _reshape_pass_payload(pass_raw[UNDERDOG_ALL], 48, 4)
    rk_payload = _reshape_pass_payload(pass_raw[ROCKY_S3], 16, 8)
    layers = identity["layers"]

    analysis = metrics.analyze_m018(
        underdog_payload=ud_payload,
        rocky_payload=rk_payload,
        layers=layers,
        ud_battery=ud_battery,
        sub_battery=sub_battery,
        seed=args.seed,
    )
    report["passes"] = pass_meta
    report["analysis"] = analysis
    report["summary"] = analysis["summary"]

    if args.m017_cache_dir is not None:
        crosscheck = crosscheck_m017_shards(
            args.m017_cache_dir,
            repo,
            ud_resid_story_last=ud_payload["resid_story_last"],
            rocky_resid_story_last=rk_payload["resid_story_last"],
            layers=layers,
            ud_battery=ud_battery,
        )
        report["m017_crosscheck"] = crosscheck
        if crosscheck["crosscheck_status"] == "failed":
            report["status"] = "crosscheck_failed"
            report["error"] = crosscheck.get("reason") or (
                f"M017 shard cross-check failed (< {MIN_RESIDUAL_COS} cosine)"
            )
            snapshot()
            return report

    report["status"] = "complete"
    snapshot()
    return report


# ---------------------------------------------------------------------------
# Subprocess worker isolation, budget calculation & CLI
# ---------------------------------------------------------------------------

def _worker(
    repo: str,
    sub_digest: str,
    ud_digest: str,
    args: argparse.Namespace,
    dest: Path,
) -> None:
    try:
        sub_battery, loaded_sub, ud_battery, loaded_ud = load_batteries(
            args.subversion_battery, args.underdog_battery,
        )
        if loaded_sub != sub_digest or loaded_ud != ud_digest:
            raise ValueError("Worker battery SHA-256 differs from launcher")
        report = scan_model(repo, sub_battery, loaded_sub, ud_battery, loaded_ud, args, dest)
    except Exception as exc:
        report = _read_json(dest) if dest.is_file() else dict(
            model_id=repo,
            subversion_battery_sha256=sub_digest,
            underdog_battery_sha256=ud_digest,
        )
        report.update(
            status="timeout" if isinstance(exc, TimeoutError) else "failed",
            error=m006._error(exc),
        )
    _write_json(dest, report)


def _run_model(
    repo: str,
    sub_digest: str,
    ud_digest: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    with TemporaryDirectory(dir=args.out_dir) as staging:
        progress = Path(staging) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_worker,
            args=(repo, sub_digest, ud_digest, args, progress),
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
            model_id=repo,
            subversion_battery_sha256=sub_digest,
            underdog_battery_sha256=ud_digest,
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
) -> dict[str, Any]:
    plans = prompt_plans(sub_battery, ud_battery)
    passes: dict[str, Any] = {}
    main_batches = 0
    equiv_singletons = 0
    for source, specs in plans.items():
        n = len(specs)
        b = math.ceil(n / batch_size)
        passes[source] = dict(prompts=n, batches=b, equivalence_singletons=1)
        main_batches += b
        equiv_singletons += 1
    return dict(
        passes=passes,
        total_prompts=sum(p["prompts"] for p in passes.values()),
        main_batches_per_model=main_batches,
        equivalence_singletons_per_model=equiv_singletons,
        forward_batches_per_model=main_batches + equiv_singletons,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subversion-battery", type=Path, default=SUBVERSION_BATTERY)
    parser.add_argument("--underdog-battery", type=Path, default=UNDERDOG_BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="m018_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--m017-cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.out_dir = args.out_dir or args.cache_dir / "reports"
    if not np.isfinite(args.timeout) or min(args.batch_size, args.timeout) <= 0 or args.seed < 0:
        parser.error("Batch size and timeout must be positive and finite, and seed nonnegative")
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sub_battery, sub_digest, ud_battery, ud_digest = load_batteries(
        args.subversion_battery, args.underdog_battery,
    )
    if args.dry_run:
        budget = batch_budget(sub_battery, ud_battery, args.batch_size)
        print(json.dumps(dict(
            subversion_battery_sha256=sub_digest,
            underdog_battery_sha256=ud_digest,
            models=args.models,
            batch_size=args.batch_size,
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
                "hf_revision", "ndif_deployment_level", "summary",
            ) if k in result
        })
        _write_json(args.out_dir / "scale_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(row["status"] not in ("complete", "skipped") for row in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
