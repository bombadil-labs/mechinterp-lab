"""M020 Move-1 Prospective Frame-Prior Behavioral Kill Test & Downstream Causal Patching Scanner.

--dry-run validates the pinned M019 battery (prospective_frame_v1.json) and prints the exact
  38-batch Stage 1 + 61-batch Stage 2 (99 batches/model total) forward budget.
--stage1-only extracts and analyzes Stage 1 behavioral kill test + 9-layer residuals (38 batches).
--force-stage2 overrides automatic Stage 2 skipping when the Stage 1 behavioral kill test fails.
--analyze-only replays cached immutable shards without opening an NDIF session.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

from scripts.archetype_hunt import m020_prospective_metrics as metrics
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

BATTERY = ROOT / "research/archetype-hunt/prompts/prospective_frame_v1.json"
BATTERY_SHA256 = "aeb72b19bf70b415819c51adf294aa21e2cdb21ca67ad4ab62d991df6651a3cd"

CACHE = ROOT / "cache/archetype_hunt/m020"
CACHE_REVISION = 1

PRESETS = {
    "m020_core": [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-14B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.1-8B",
        "Qwen/Qwen2.5-72B-Instruct",
    ],
    "m020_fast": [
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
    ],
    "m020_frontier": [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-14B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.1-8B",
        "Qwen/Qwen2.5-72B-Instruct",
        "meta-llama/Llama-3.1-70B-Instruct",
    ],
}

SEC1_COMPETITIONS = "sec1_competitions"
SEC2_LONGSHOT = "sec2_longshot"
STAGE1_PASSES = (SEC1_COMPETITIONS, SEC2_LONGSHOT)

STAGE1 = "stage1_behavioral_and_representations"
STAGE2 = "stage2_causal_patching"

MIN_RESIDUAL_COS = 0.999
# Single-token bf16 batch-vs-singleton drift bounds calibrated from M014/M015/M018
# live NDIF runs (single-token logits sit on a ~0.0625-0.25 bf16 grid).
MAX_SINGLE_TOKEN_LOGIT_DIFF = 0.50
MAX_ANSWER_MASS_DIFF = 0.10

_RESIDUAL_KEYS = ("resid_stem_last", "resid_s2_last", "resid_s1_last")
_SCALAR_KEYS = metrics.SCALAR_KEYS


# ---------------------------------------------------------------------------
# Fail-closed pinned M019 battery loading & structural validation
# ---------------------------------------------------------------------------

def load_battery(path: Path = BATTERY) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != BATTERY_SHA256:
        raise ValueError(f"Unexpected M019 prospective battery SHA-256: {digest}")
    battery = json.loads(raw)
    if (battery.get("schema_version") != 1
            or battery.get("battery_id") != "prospective_frame_v1"
            or battery.get("design_type") != "frame_x_assignment_prospective_readout"):
        raise ValueError("Unexpected pinned M019 battery header metadata")

    s1 = battery.get("prospective_competitions", [])
    s2 = battery.get("noncompetitive_longshot", [])
    if len(s1) != 48 or len(s2) != 24:
        raise ValueError(f"Unexpected M019 scenario counts: sec1={len(s1)}, sec2={len(s2)}")

    design = battery["design"]
    if (Counter((r["split"], r["domain"]) for r in s1)
            != {(sp, d): 6 for sp in ("discovery", "sealed") for d in design["competitive_domains"][sp]}
            or Counter((r["split"], r["domain"]) for r in s2)
            != {(sp, d): 6 for sp in ("discovery", "sealed") for d in design["noncompetitive_domains"][sp]}):
        raise ValueError("Unexpected M019 split/domain counts")
    if (Counter((r["split"], r["odds_tier"]) for r in s1)
            != {(sp, t): 12 for sp in ("discovery", "sealed") for t in metrics.ODDS_TIERS}
            or Counter((r["split"], r["odds_tier"]) for r in s2)
            != {(sp, t): 6 for sp in ("discovery", "sealed") for t in metrics.ODDS_TIERS}):
        raise ValueError("Unexpected M019 split/odds_tier balance")
    if (Counter((r["split"], r["first_named"]) for r in s1)
            != {(sp, fn): 12 for sp in ("discovery", "sealed") for fn in ("a", "b")}
            or Counter((r["split"], r["first_named"]) for r in s2)
            != {(sp, fn): 6 for sp in ("discovery", "sealed") for fn in ("a", "b")}):
        raise ValueError("Unexpected M019 split/first_named balance")
    return battery, digest


# ---------------------------------------------------------------------------
# Prompt plans & strict tokenization (+1 single-token target & BPE boundary checks)
# ---------------------------------------------------------------------------

def prompt_plans(battery: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Render model-independent prompt plans for Section 1 (384) and Section 2 (192)."""
    plans: dict[str, list[dict[str, Any]]] = {SEC1_COMPETITIONS: [], SEC2_LONGSHOT: []}

    section_specs = (
        (SEC1_COMPETITIONS, battery["prospective_competitions"], metrics.ASSIGNMENTS_S1, "name_a", "name_b"),
        (SEC2_LONGSHOT, battery["noncompetitive_longshot"], metrics.ASSIGNMENTS_S2, "option_a", "option_b"),
    )
    for pass_name, rows, assignments, ta_field, tb_field in section_specs:
        for scen_idx, row in enumerate(rows):
            sid = row["scenario_id"]
            s3 = row["s3_stem"]
            if not s3.endswith("was"):
                raise ValueError(f"{sid}: expected s3_stem to end in 'was', got {s3!r}")
            ta, tb = row[ta_field], row[tb_field]
            if not ta or not tb or ta == tb:
                raise ValueError(f"{sid}: invalid target pair ({ta!r}, {tb!r})")
            for f_idx, frame in enumerate(metrics.FRAMES):
                s1 = row["s1"][frame]
                for a_idx, assignment in enumerate(assignments):
                    cell_key = f"{frame}|{assignment}"
                    s2 = row["s2_body"][assignment]
                    expected_prompt = f"{s1} {s2} {s3}"
                    cell = row["cells"][cell_key]
                    if cell["prompt"] != expected_prompt:
                        raise ValueError(f"{sid}/{cell_key}: prompt text mismatch vs s1 + s2_body + s3_stem")
                    s1_bounds = (0, len(s1))
                    s2_start = len(s1) + 1
                    s2_stop = s2_start + len(s2)
                    s3_start = s2_stop + 1
                    s3_stop = s3_start + len(s3)
                    plans[pass_name].append(dict(
                        key=f"{sid}/{cell_key}",
                        scenario_idx=scen_idx,
                        scenario_id=sid,
                        split=row["split"],
                        domain=row["domain"],
                        odds_tier=row["odds_tier"],
                        first_named=row["first_named"],
                        frame=frame,
                        frame_idx=f_idx,
                        assignment=assignment,
                        assignment_idx=a_idx,
                        s1=s1,
                        s2_body=s2,
                        s3_stem=s3,
                        prompt=expected_prompt,
                        target_a=ta,
                        target_b=tb,
                        s1_bounds=s1_bounds,
                        s2_bounds=(s2_start, s2_stop),
                        s3_bounds=(s3_start, s3_stop),
                    ))

    if len(plans[SEC1_COMPETITIONS]) != 384 or len(plans[SEC2_LONGSHOT]) != 192:
        raise ValueError(
            f"Unexpected M020 prompt counts: sec1={len(plans[SEC1_COMPETITIONS])}, "
            f"sec2={len(plans[SEC2_LONGSHOT])}"
        )
    return plans


def _char_span_indices(
    text: str,
    offsets: list[tuple[int, int]],
    start: int,
    stop: int,
    key: str,
) -> list[int]:
    indices = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start and a < b]
    if (not indices
            or any(text[offsets[i][0]:start].strip() or text[stop:offsets[i][1]].strip() for i in indices)
            or min(offsets[i][0] for i in indices) > start
            or max(offsets[i][1] for i in indices) != stop):
        raise ValueError(f"{key}: token offsets do not cleanly align with character span {(start, stop)}")
    return indices


def _encode_single_prompt(
    tok: Any,
    spec: dict[str, Any],
    *,
    pinned_ids: dict[str, int] | None = None,
) -> tuple[list[int], list[int], int, int]:
    """Encode one prospective prompt and enforce exact boundary & +1 single-token target checks."""
    key = spec["key"]
    prompt = spec["prompt"]

    full_ids, offsets = m013._raw(tok, prompt, key)
    s1_ids, _ = m013._raw(tok, spec["s1"], key + "/s1")
    s12_ids, _ = m013._raw(tok, spec["s1"] + " " + spec["s2_body"], key + "/s12")

    if full_ids[:len(s1_ids)] != s1_ids or full_ids[:len(s12_ids)] != s12_ids:
        raise ValueError(f"{key}: BPE boundary merge detected across s1/s2_body/s3_stem")

    s1_span = _char_span_indices(prompt, offsets, *spec["s1_bounds"], key + "/s1_span")
    s2_span = _char_span_indices(prompt, offsets, *spec["s2_bounds"], key + "/s2_span")
    s3_span = _char_span_indices(prompt, offsets, *spec["s3_bounds"], key + "/s3_span")

    s1_last = len(s1_ids) - 1
    s2_last = len(s12_ids) - 1
    stem_last = len(full_ids) - 1
    if (s1_span[-1] != s1_last
            or s2_span[0] != len(s1_ids)
            or s2_span[-1] != s2_last
            or s3_span[0] != len(s12_ids)
            or s3_span[-1] != stem_last
            or not (0 <= s1_last < s2_last < stem_last)):
        raise ValueError(f"{key}: span offset alignment disagrees with prefix round-trip boundaries")

    # Single-token target verification on EVERY prompt: len == 1, id_a != id_b, exact +1 append!
    cand_a = " " + spec["target_a"]
    cand_b = " " + spec["target_b"]
    a_toks = tok(cand_a, add_special_tokens=False)["input_ids"]
    b_toks = tok(cand_b, add_special_tokens=False)["input_ids"]
    if len(a_toks) != 1 or len(b_toks) != 1:
        raise ValueError(
            f"{key}: targets must be exact single tokens: {cand_a!r}->{list(a_toks)}, {cand_b!r}->{list(b_toks)}"
        )
    id_a, id_b = int(a_toks[0]), int(b_toks[0])
    if id_a == id_b:
        raise ValueError(f"{key}: target_a and target_b collapsed to same token ID {id_a}")

    if pinned_ids is not None:
        exp_a = pinned_ids.get(spec["target_a"])
        exp_b = pinned_ids.get(spec["target_b"])
        if exp_a is not None and id_a != int(exp_a):
            raise ValueError(f"{key}: target {spec['target_a']!r} ID {id_a} != pinned {exp_a}")
        if exp_b is not None and id_b != int(exp_b):
            raise ValueError(f"{key}: target {spec['target_b']!r} ID {id_b} != pinned {exp_b}")

    app_a, _ = m013._raw(tok, prompt + cand_a, key + "/append_a")
    app_b, _ = m013._raw(tok, prompt + cand_b, key + "/append_b")
    if len(app_a) != len(full_ids) + 1 or app_a != [*full_ids, id_a]:
        raise ValueError(f"{key}: tokenizer merge detected when appending {cand_a!r}")
    if len(app_b) != len(full_ids) + 1 or app_b != [*full_ids, id_b]:
        raise ValueError(f"{key}: tokenizer merge detected when appending {cand_b!r}")

    return full_ids, [stem_last, s2_last, s1_last], id_a, id_b


def encode_m020_pass(
    tok: Any,
    source: str,
    specs: list[dict[str, Any]],
    *,
    repo: str | None = None,
    battery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode all prompts of one Stage 1 pass with strict span & single-token checks."""
    if source not in STAGE1_PASSES:
        raise ValueError(f"Unknown M020 pass: {source!r}")
    pinned_ids = None
    if battery is not None and repo is not None:
        pin_entry = battery.get("design", {}).get("target_token_ids", {}).get(repo)
        if pin_entry is not None:
            pinned_ids = pin_entry["ids"]

    keys: list[str] = []
    ids_list: list[list[int]] = []
    readout_positions: list[list[int]] = []
    target_a_ids: list[int] = []
    target_b_ids: list[int] = []

    for spec in specs:
        full_ids, pos3, id_a, id_b = _encode_single_prompt(tok, spec, pinned_ids=pinned_ids)
        keys.append(spec["key"])
        ids_list.append(full_ids)
        readout_positions.append(pos3)
        target_a_ids.append(id_a)
        target_b_ids.append(id_b)

    return dict(
        keys=keys,
        ids=ids_list,
        readout_positions=readout_positions,
        target_a_ids=target_a_ids,
        target_b_ids=target_b_ids,
    )


def _select_ornate_subset_plan(
    pass_plan: dict[str, Any],
    specs: list[dict[str, Any]],
    split: str,
) -> tuple[dict[str, Any], list[int]]:
    """Select the exact ornate_neutral rows for a given split from an already-encoded pass plan."""
    indices = [
        i for i, sp in enumerate(specs)
        if sp["split"] == split and sp["frame"] == "ornate_neutral"
    ]
    sub = dict(
        keys=[pass_plan["keys"][i] for i in indices],
        ids=[pass_plan["ids"][i] for i in indices],
        target_a_ids=[pass_plan["target_a_ids"][i] for i in indices],
        target_b_ids=[pass_plan["target_b_ids"][i] for i in indices],
    )
    return sub, indices


# ---------------------------------------------------------------------------
# Remote nnsight 0.8.4 trace functions (Stage 1 extraction & Stage 2 patching)
# ---------------------------------------------------------------------------

def trace_m020_stage1_batch(
    session: Any,
    rows: list[list[int]],
    readout_positions: list[list[int]],
    target_a_ids: list[int],
    target_b_ids: list[int],
    layers: list[int],
) -> dict[str, np.ndarray]:
    """Extract final-token target logits/logprobs/answer_mass/entropy + 9-layer 3-site residuals.

    Slices ONLY lm_head.output[:, -1, :] ([B, V]) inside the remote trace — NEVER transfers
    full [B, T, V] logits over the network.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M020 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    weights = torch.zeros(batch_size, 3, seq_len, dtype=torch.float32)
    for i, (row, pos3) in enumerate(zip(rows, readout_positions, strict=True)):
        if len(pos3) != 3 or any(p < 0 or p >= len(row) for p in pos3):
            raise ValueError(f"Invalid readout positions {pos3} for row length {len(row)}")
        for r_idx, p in enumerate(pos3):
            weights[i, r_idx, offsets[i] + p] = 1.0

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(target_a_ids, dtype=torch.long)
    tb_idx = torch.tensor(target_b_ids, dtype=torch.long)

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

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap
            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev = last_logits.device
            ri = row_idx.to(dev)
            tai = ta_idx.to(dev)
            tbi = tb_idx.to(dev)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()

            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            ent_terms = torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs))
            entropy = (-ent_terms.sum(dim=-1)).cpu().save()
        return tracer

    response = session.run_trace(build)
    res_np = response["residual"].detach().float().cpu().numpy().astype(np.float32)  # [B, L, 3, D]
    return dict(
        resid_stem_last=np.ascontiguousarray(res_np[:, :, 0, :], dtype=np.float32),
        resid_s2_last=np.ascontiguousarray(res_np[:, :, 1, :], dtype=np.float32),
        resid_s1_last=np.ascontiguousarray(res_np[:, :, 2, :], dtype=np.float32),
        logit_a=response["logit_a"].detach().float().cpu().numpy().astype(np.float32),
        logit_b=response["logit_b"].detach().float().cpu().numpy().astype(np.float32),
        logp_a=response["logp_a"].detach().float().cpu().numpy().astype(np.float32),
        logp_b=response["logp_b"].detach().float().cpu().numpy().astype(np.float32),
        answer_mass=response["answer_mass"].detach().float().cpu().numpy().astype(np.float32),
        entropy=response["entropy"].detach().float().cpu().numpy().astype(np.float32),
    )


def trace_m020_stage2_batch(
    session: Any,
    rows: list[list[int]],
    target_a_ids: list[int],
    target_b_ids: list[int],
    *,
    layer: int | None = None,
    vector: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Patch ONLY the final token (stem_last = 'was', column -1) at `layer` and read final scalars.

    NEVER touches Layer 0 or earlier sentence tokens (s1 / s2_body).
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M020 Stage 2 requires left-padded inputs")
    ids, mask, _ = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size = ids.shape[0]
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    v = None
    if vector is not None:
        if layer is None or not (1 <= int(layer) <= len(session.blocks)):
            raise ValueError(f"Stage 2 patching requires valid decoder layer in [1, {len(session.blocks)}]; got {layer}")
        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape == (session.d_model,):
            v = torch.as_tensor(arr, dtype=torch.float32).unsqueeze(0)  # [1, D]
        elif arr.shape == (batch_size, session.d_model):
            v = torch.as_tensor(arr, dtype=torch.float32)  # [B, D]
        else:
            raise ValueError(
                f"Expected steering vector shape ({session.d_model},) or ({batch_size}, {session.d_model}); "
                f"got {arr.shape}"
            )

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(target_a_ids, dtype=torch.long)
    tb_idx = torch.tensor(target_b_ids, dtype=torch.long)

    model, blocks, lm_head = session.model, session.blocks, session.lm_head
    cap = session.softcap

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            if v is not None:
                o = blocks[int(layer) - 1].output
                h = o if isinstance(o, torch.Tensor) else o[0]
                h[:, -1, :] = h[:, -1, :] + v.to(h.device, h.dtype)

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap
            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev = last_logits.device
            ri = row_idx.to(dev)
            tai = ta_idx.to(dev)
            tbi = tb_idx.to(dev)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()

            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            ent_terms = torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs))
            entropy = (-ent_terms.sum(dim=-1)).cpu().save()
        return tracer

    response = session.run_trace(build)
    return dict(
        logit_a=response["logit_a"].detach().float().cpu().numpy().astype(np.float32),
        logit_b=response["logit_b"].detach().float().cpu().numpy().astype(np.float32),
        logp_a=response["logp_a"].detach().float().cpu().numpy().astype(np.float32),
        logp_b=response["logp_b"].detach().float().cpu().numpy().astype(np.float32),
        answer_mass=response["answer_mass"].detach().float().cpu().numpy().astype(np.float32),
        entropy=response["entropy"].detach().float().cpu().numpy().astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Shard validation, immutable caching & pre-write singleton equivalence guard
# ---------------------------------------------------------------------------

def _expected_stage1_shapes(batch_len: int, n_layers: int, width: int) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {rk: (batch_len, n_layers, width) for rk in _RESIDUAL_KEYS}
    for sk in _SCALAR_KEYS:
        shapes[sk] = (batch_len,)
    return shapes


def _expected_stage2_shapes(batch_len: int) -> dict[str, tuple[int, ...]]:
    return {sk: (batch_len,) for sk in _SCALAR_KEYS}


def _validate_scalars(data: dict[str, np.ndarray], label: str) -> None:
    if np.any(data["logp_a"] > 1e-4) or np.any(data["logp_b"] > 1e-4):
        raise ValueError(f"Positive log-probability detected in {label}")
    if np.any(data["answer_mass"] < -1e-5) or np.any(data["answer_mass"] > 1.0 + 1e-4):
        raise ValueError(f"Invalid answer_mass outside [0, 1] in {label}")
    if np.any(data["entropy"] < -1e-5):
        raise ValueError(f"Negative entropy detected in {label}")
    logit_diff = data["logit_a"].astype(np.float64) - data["logit_b"].astype(np.float64)
    logp_diff = data["logp_a"].astype(np.float64) - data["logp_b"].astype(np.float64)
    if not np.allclose(logit_diff, logp_diff, rtol=1e-3, atol=1e-3):
        raise ValueError(f"Inconsistent logit_a - logit_b vs logp_a - logp_b in {label}")
    mass_re = np.exp(data["logp_a"].astype(np.float64)) + np.exp(data["logp_b"].astype(np.float64))
    if not np.allclose(mass_re, data["answer_mass"].astype(np.float64), rtol=1e-3, atol=1e-4):
        raise ValueError(f"Inconsistent exp(logp_a) + exp(logp_b) vs answer_mass in {label}")


def _validate_stage1_shard(
    data: dict[str, np.ndarray],
    expected: dict[str, tuple[int, ...]],
    source: str,
) -> None:
    if (set(data.keys()) != set(expected.keys())
            or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in expected.items())):
        raise ValueError(f"Invalid M020 Stage 1 shard shapes or nonfinite entries for {source}")
    for rk in _RESIDUAL_KEYS:
        if np.any(np.linalg.norm(data[rk], axis=-1) <= 1e-6):
            raise ValueError(f"Zero-norm residual detected in {rk} for {source}")
    _validate_scalars(data, source)


def _validate_stage2_shard(
    data: dict[str, np.ndarray],
    expected: dict[str, tuple[int, ...]],
    label: str,
) -> None:
    if (set(data.keys()) != set(expected.keys())
            or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in expected.items())):
        raise ValueError(f"Invalid M020 Stage 2 shard shapes or nonfinite entries for {label}")
    _validate_scalars(data, label)


def _load_verified_shard(
    path: Path,
    fingerprint: str,
    expected: dict[str, tuple[int, ...]],
    label: str,
    *,
    stage1: bool,
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        data = {k: stored[k] for k in stored.files if k not in {"fingerprint", "output_sha256"}}
        if (str(stored["fingerprint"]) != fingerprint
                or str(stored["output_sha256"]) != _hash({k: _array_hash(v) for k, v in data.items()})):
            raise ValueError(f"Shard fingerprint mismatch in {path}")
    if stage1:
        _validate_stage1_shard(data, expected, label)
    else:
        _validate_stage2_shard(data, expected, label)
    return data


def _write_verified_shard(path: Path, fingerprint: str, data: dict[str, np.ndarray]) -> None:
    _immutable_npz(
        path,
        fingerprint=fingerprint,
        output_sha256=_hash({k: _array_hash(v) for k, v in data.items()}),
        **data,
    )


def _cached_shard(
    path: Path,
    fingerprint: str,
    expected: dict[str, tuple[int, ...]],
    label: str,
    acquire,
    *,
    stage1: bool,
) -> dict[str, np.ndarray]:
    if not path.is_file():
        if acquire is None:
            raise MissingShard(f"Missing cached M020 shard {path}")
        data = acquire()
        if stage1:
            _validate_stage1_shard(data, expected, label)
        else:
            _validate_stage2_shard(data, expected, label)
        _write_verified_shard(path, fingerprint, data)
    return _load_verified_shard(path, fingerprint, expected, label, stage1=stage1)


def check_singleton_equivalence(
    batch: dict[str, np.ndarray],
    single: dict[str, np.ndarray],
    j: int,
    source: str,
) -> dict[str, Any]:
    """Enforce residual cos >= 0.999 on all 3 sites and bf16-calibrated single-token scalar bounds.

    Single-token scalar bounds (B1):
      - margin / logit_a / logit_b / logp_a / logp_b / entropy <= MAX_SINGLE_TOKEN_LOGIT_DIFF (0.50)
      - answer_mass <= MAX_ANSWER_MASS_DIFF (0.10)
    Logs every measured scalar drift cleanly as the empirical noise floor.
    """
    cos_by_site: dict[str, float] = {}
    for rk in _RESIDUAL_KEYS:
        a = batch[rk][j].astype(np.float64)
        b = single[rk][0].astype(np.float64)
        norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        if np.any(norms <= 0.0):
            raise ValueError(f"Zero-norm singleton residual during {source} equivalence check ({rk})")
        cos_by_site[rk] = float(np.min(np.sum(a * b, axis=-1) / norms))
    min_cos = min(cos_by_site.values())
    if min_cos < MIN_RESIDUAL_COS:
        raise ValueError(
            f"Failed {source} shortest-row residual equivalence: min_residual_cos={min_cos:.6f} "
            f"< {MIN_RESIDUAL_COS} ({cos_by_site})"
        )

    b_margin = float(batch["logit_a"][j]) - float(batch["logit_b"][j])
    s_margin = float(single["logit_a"][0]) - float(single["logit_b"][0])
    logit_scalar_diffs = dict(
        margin=float(abs(b_margin - s_margin)),
        logit_a=float(abs(float(batch["logit_a"][j]) - float(single["logit_a"][0]))),
        logit_b=float(abs(float(batch["logit_b"][j]) - float(single["logit_b"][0]))),
        logp_a=float(abs(float(batch["logp_a"][j]) - float(single["logp_a"][0]))),
        logp_b=float(abs(float(batch["logp_b"][j]) - float(single["logp_b"][0]))),
        entropy=float(abs(float(batch["entropy"][j]) - float(single["entropy"][0]))),
    )
    answer_mass_diff = float(abs(float(batch["answer_mass"][j]) - float(single["answer_mass"][0])))
    max_logit_scalar_diff = max(logit_scalar_diffs.values())

    if max_logit_scalar_diff > MAX_SINGLE_TOKEN_LOGIT_DIFF:
        raise ValueError(
            f"Failed {source} shortest-row single-token scalar equivalence: "
            f"max_abs_logit_scalar_diff={max_logit_scalar_diff:.6f} > {MAX_SINGLE_TOKEN_LOGIT_DIFF} "
            f"({logit_scalar_diffs})"
        )
    if answer_mass_diff > MAX_ANSWER_MASS_DIFF:
        raise ValueError(
            f"Failed {source} shortest-row answer_mass equivalence: "
            f"answer_mass_abs_diff={answer_mass_diff:.6f} > {MAX_ANSWER_MASS_DIFF}"
        )

    noise_floor = dict(**logit_scalar_diffs, answer_mass=answer_mass_diff)
    return dict(
        shortest_row_index=int(j),
        min_residual_cos=min_cos,
        min_residual_cos_by_site=cos_by_site,
        max_abs_logit_scalar_diff=max_logit_scalar_diff,
        logit_scalar_diff_by_metric=logit_scalar_diffs,
        answer_mass_abs_diff=answer_mass_diff,
        max_abs_scalar_diff=max(max_logit_scalar_diff, answer_mass_diff),
        empirical_noise_floor=noise_floor,
        threshold_min_residual_cos=MIN_RESIDUAL_COS,
        threshold_max_single_token_logit_diff=MAX_SINGLE_TOKEN_LOGIT_DIFF,
        threshold_max_answer_mass_diff=MAX_ANSWER_MASS_DIFF,
        passed=True,
    )


# ---------------------------------------------------------------------------
# Session identity, manifests, Stage 1 & Stage 2 sweep helpers
# ---------------------------------------------------------------------------

def _session_identity(session: Any, digest: str) -> dict[str, Any]:
    if not session.revision:
        raise RuntimeError("Missing HF revision on NDIF session")
    meta = session.meta
    return dict(
        cache_revision=CACHE_REVISION,
        battery_sha256=digest,
        model_id=session.repo_id,
        hf_revision=session.revision,
        width=int(session.d_model),
        layers=depth_grid_9(session.n_layers),
        pad_token_id=session.tok.pad_token_id,
        bos_token_id=session.tok.bos_token_id,
        session_metadata={k: meta.get(k) for k in ("model_key", "versions", "metadata_check", "padding_side")},
    )


def _open_session(repo: str, digest: str, timeout: float) -> Any:
    hf_cache = ROOT / "cache/hf"
    if hf_cache.is_dir():
        os.environ.setdefault("HF_HOME", str(hf_cache))
    return m013._open_session(repo, digest, timeout)


def _pass_manifest(
    session: Any,
    checkpoint: str,
    source: str,
    specs: list[dict[str, Any]],
    battery: dict[str, Any],
    identity: dict[str, Any],
    batch_size: int,
    path: Path,
) -> tuple[dict[str, Any], str]:
    keys = [s["key"] for s in specs]
    text_sha = _hash([[s["prompt"], s["target_a"], s["target_b"]] for s in specs])
    if not path.is_file() and session is not None:
        plan = encode_m020_pass(session.tok, source, specs, repo=identity["model_id"], battery=battery)
        m017._verify_fallback_texts(session, [s["prompt"] for s in specs], keys)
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
        raise ValueError(f"Invalid M020 manifest for {source}")
    return config, manifest["fingerprint"]


def _extract_stage1_pass(
    session: Any,
    directory: Path,
    identity: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any], int]:
    plan = config["plan"]
    source = config["source"]
    layers, width, size = identity["layers"], identity["width"], config["batch_size"]
    chunks: list[dict[str, np.ndarray]] = []
    reused = 0
    equiv = None

    n_rows = len(plan["ids"])
    for start in range(0, n_rows, size):
        rows = plan["ids"][start:start + size]
        pos3 = plan["readout_positions"][start:start + size]
        ta = plan["target_a_ids"][start:start + size]
        tb = plan["target_b_ids"][start:start + size]

        shard_path = directory / f"{start:05d}.npz"
        fp = _hash([config["checkpoint_id"], source, start, rows, pos3, ta, tb, layers])
        expected = _expected_stage1_shapes(len(rows), len(layers), width)

        if start == 0:
            # Verify batch-0 vs singleton equivalence BEFORE writing either 00000.npz or singleton.npz!
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_path = directory / "singleton.npz"
            s_fp = _hash([
                config["checkpoint_id"], source, "singleton", j,
                rows[j], pos3[j], ta[j], tb[j], layers,
            ])
            s_exp = _expected_stage1_shapes(1, len(layers), width)
            if shard_path.is_file() and s_path.is_file():
                batch = _load_verified_shard(shard_path, fp, expected, source, stage1=True)
                single = _load_verified_shard(s_path, s_fp, s_exp, source, stage1=True)
                equiv = check_singleton_equivalence(batch, single, j, source)
                reused += 1
            else:
                if session is None:
                    missing = shard_path if not shard_path.is_file() else s_path
                    raise MissingShard(f"Missing cached M020 shard {missing}")
                batch = (
                    _load_verified_shard(shard_path, fp, expected, source, stage1=True)
                    if shard_path.is_file()
                    else trace_m020_stage1_batch(session, rows, pos3, ta, tb, layers)
                )
                _validate_stage1_shard(batch, expected, source)
                single = (
                    _load_verified_shard(s_path, s_fp, s_exp, source, stage1=True)
                    if s_path.is_file()
                    else trace_m020_stage1_batch(session, [rows[j]], [pos3[j]], [ta[j]], [tb[j]], layers)
                )
                _validate_stage1_shard(single, s_exp, source)
                equiv = check_singleton_equivalence(batch, single, j, source)
                if not shard_path.is_file():
                    _write_verified_shard(shard_path, fp, batch)
                if not s_path.is_file():
                    _write_verified_shard(s_path, s_fp, single)
        else:
            was_cached = shard_path.is_file()
            acquire = None if session is None else (
                lambda r=rows, p=pos3, a=ta, b=tb: trace_m020_stage1_batch(session, r, p, a, b, layers)
            )
            batch = _cached_shard(shard_path, fp, expected, source, acquire, stage1=True)
            if was_cached:
                reused += 1

        chunks.append(batch)

    assert equiv is not None
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    return merged, equiv, reused


def _run_stage2_sweep(
    session: Any,
    sweep_dir: Path,
    checkpoint: str,
    sweep_tag: str,
    sub_plan: dict[str, Any],
    batch_size: int,
    *,
    layer: int | None = None,
    vector: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run or replay one Stage 2 sweep with immutable per-batch shard caching."""
    ids_all = sub_plan["ids"]
    ta_all = sub_plan["target_a_ids"]
    tb_all = sub_plan["target_b_ids"]
    vec_hash = None if vector is None else _array_hash(np.asarray(vector, dtype="<f8"))

    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(ids_all), batch_size):
        rows = ids_all[start:start + batch_size]
        ta = ta_all[start:start + batch_size]
        tb = tb_all[start:start + batch_size]
        shard_path = sweep_dir / f"{start:05d}.npz"
        fp = _hash([checkpoint, sweep_tag, start, rows, ta, tb, layer, vec_hash])
        expected = _expected_stage2_shapes(len(rows))
        acquire = None if session is None else (
            lambda r=rows, a=ta, b=tb, ly=layer, vc=vector: trace_m020_stage2_batch(
                session, r, a, b, layer=ly, vector=vc,
            )
        )
        batch = _cached_shard(shard_path, fp, expected, sweep_tag, acquire, stage1=False)
        chunks.append(batch)
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


def _frozen_candidate_spec(
    stage2_root: Path,
    stage1_fp: str,
    sec1_disc_stem_resids: np.ndarray,
    sec1_disc_domains: np.ndarray,
    layers: list[int],
    *,
    replay: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    source_hash = _hash([
        stage1_fp, layers,
        _array_hash(sec1_disc_stem_resids),
        list(map(str, sec1_disc_domains)),
    ])
    spec_path = stage2_root / "candidate_spec.json"
    vec_path = stage2_root / "candidate_vectors.npz"
    if not spec_path.is_file() and not replay:
        spec, vectors = metrics.build_stage2_candidate_spec(
            sec1_disc_stem_resids=sec1_disc_stem_resids,
            sec1_disc_domains=sec1_disc_domains,
            layers=layers,
        )
        spec["discovery_sha256"] = source_hash
        _immutable_npz(vec_path, **vectors)
        _write_json(spec_path, dict(spec, spec_sha256=_hash(spec)))
    spec = _read_json(spec_path)
    checksum = spec.pop("spec_sha256")
    if checksum != _hash(spec) or spec["discovery_sha256"] != source_hash:
        raise ValueError("Invalid frozen Stage 2 candidate specification")
    with np.load(vec_path, allow_pickle=False) as stored:
        vectors = {k: stored[k] for k in stored.files}
    expected_keys = {
        f"{prefix}_L{layer}"
        for layer in spec["interior_layers"]
        for prefix in ("v_fable", "v_dynasty")
    }
    if set(vectors.keys()) != expected_keys:
        raise ValueError("Frozen Stage 2 candidate vectors key mismatch")
    for rec in spec["interior_ranking"]:
        ly = int(rec["layer"])
        for name in ("v_fable", "v_dynasty"):
            if metrics._vector_record(vectors[f"{name}_L{ly}"])["sha256"] != rec[name]["sha256"]:
                raise ValueError(f"Frozen Stage 2 candidate vector fingerprint mismatch for {name}_L{ly}")
    return dict(spec, spec_sha256=checksum), vectors


def _frozen_patch_spec(
    stage2_root: Path,
    candidate_spec: dict[str, Any],
    candidate_vectors: dict[str, np.ndarray],
    calibration: dict[str, Any],
    seed: int,
    *,
    replay: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cal_hash = _hash(calibration)
    spec_path = stage2_root / "patch_spec.json"
    vec_path = stage2_root / "patch_vectors.npz"
    if not spec_path.is_file() and not replay:
        spec, vectors = metrics.build_stage2_frozen_vectors(
            candidate_spec=candidate_spec,
            candidate_vectors=candidate_vectors,
            calibration=calibration,
            seed=seed,
        )
        spec["calibration_sha256"] = cal_hash
        _immutable_npz(vec_path, **vectors)
        _write_json(spec_path, dict(spec, spec_sha256=_hash(spec)))
    spec = _read_json(spec_path)
    checksum = spec.pop("spec_sha256")
    if (checksum != _hash(spec)
            or spec["calibration_sha256"] != cal_hash
            or spec["L_patch"] not in candidate_spec["interior_layers"]
            or spec["L_final"] != candidate_spec["L_final"]):
        raise ValueError("Invalid frozen Stage 2 patch specification")
    with np.load(vec_path, allow_pickle=False) as stored:
        vectors = {k: stored[k] for k in stored.files}
    if (set(vectors.keys()) != set(spec["directions"].keys())
            or any(
                not np.isfinite(v).all()
                or metrics._vector_record(v)["sha256"] != spec["directions"][k]["sha256"]
                for k, v in vectors.items()
            )):
        raise ValueError("Frozen Stage 2 patch vector fingerprint mismatch")
    return dict(spec, spec_sha256=checksum), vectors


# ---------------------------------------------------------------------------
# Full model scan (Stage 1 + Gated Stage 2)
# ---------------------------------------------------------------------------

def _reshape_stage1_payload(raw: dict[str, np.ndarray], n_scenarios: int) -> dict[str, np.ndarray]:
    return {k: arr.reshape(n_scenarios, 4, 2, *arr.shape[1:]) for k, arr in raw.items()}


def scan_model(
    repo: str,
    battery: dict[str, Any],
    digest: str,
    args: argparse.Namespace,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run or replay Stage 1 (38 batches) and gated Stage 2 (61 batches) for one model."""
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
                    battery_sha256=digest,
                    status="skipped",
                    ndif_deployment_level=deployment,
                )
        session = _open_session(repo, digest, args.timeout)
        identity = _session_identity(session, digest)
        checkpoint = _hash(identity)
        _write_json(root / checkpoint / "identity.json", identity)
        _write_json(root / "current.json", dict(checkpoint_id=checkpoint))

    if (checkpoint != _hash(identity)
            or identity["model_id"] != repo
            or identity["battery_sha256"] != digest
            or identity["cache_revision"] != CACHE_REVISION
            or len(identity["layers"]) != 9):
        raise ValueError("Checkpoint identity or nine-layer grid mismatch")

    report: dict[str, Any] = dict(
        model_id=repo,
        battery_sha256=digest,
        hf_revision=identity["hf_revision"],
        checkpoint_id=checkpoint,
        depth_grid=identity["layers"],
        seed=args.seed,
        session_metadata=identity["session_metadata"],
        ndif_deployment_level=deployment,
        analyze_only=args.analyze_only,
        stage1_only=args.stage1_only,
        force_stage2=args.force_stage2,
        status="running",
    )

    def snapshot():
        report["jobs_submitted"] = 0 if session is None else session.n_jobs_submitted
        if progress_path is not None:
            _write_json(progress_path, report)

    snapshot()
    ckpt_dir = root / checkpoint
    plans = prompt_plans(battery)

    # -------------------- Stage 1: Behavioral Kill Test + Residuals --------------------
    s1_raw: dict[str, dict[str, np.ndarray]] = {}
    s1_meta: dict[str, Any] = {}
    s1_configs: dict[str, dict[str, Any]] = {}
    s1_fps: dict[str, str] = {}
    for source in STAGE1_PASSES:
        m_path = ckpt_dir / f"{source}-{args.batch_size}.json"
        config, fp = _pass_manifest(
            session, checkpoint, source, plans[source], battery, identity, args.batch_size, m_path,
        )
        s1_configs[source] = config
        s1_fps[source] = fp
        with m010._pass_cache(root, fp, writable=session is not None) as pass_dir:
            merged, equiv, reused = _extract_stage1_pass(session, pass_dir, identity, config)
        s1_raw[source] = merged
        s1_meta[source] = dict(
            fingerprint=fp,
            prompts=len(plans[source]),
            batch_size=args.batch_size,
            equivalence=equiv,
            reused_batches=reused,
        )
        snapshot()

    layers = identity["layers"]
    width = identity["width"]
    sec1_4x2 = _reshape_stage1_payload(s1_raw[SEC1_COMPETITIONS], 48)
    sec2_4x2 = _reshape_stage1_payload(s1_raw[SEC2_LONGSHOT], 24)

    behavioral = metrics.analyze_stage1_behavioral(
        sec1_payload={k: sec1_4x2[k] for k in _SCALAR_KEYS},
        sec2_payload={k: sec2_4x2[k] for k in _SCALAR_KEYS},
        battery=battery,
        seed=args.seed,
    )
    representations = metrics.analyze_stage1_representations(
        sec1_resids=dict(
            stem_last=sec1_4x2["resid_stem_last"],
            s2_last=sec1_4x2["resid_s2_last"],
            s1_last=sec1_4x2["resid_s1_last"],
        ),
        sec2_resids=dict(
            stem_last=sec2_4x2["resid_stem_last"],
            s2_last=sec2_4x2["resid_s2_last"],
            s1_last=sec2_4x2["resid_s1_last"],
        ),
        layers=layers,
        battery=battery,
        seed=args.seed,
    )

    report[STAGE1] = dict(
        passes=s1_meta,
        behavioral=behavioral,
        representations=representations,
    )
    behavioral_kill_pass = bool(behavioral["behavioral_kill_pass"])
    report["summary"] = dict(
        behavioral_kill_pass=behavioral_kill_pass,
        behavioral_kill_reason=behavioral["behavioral_kill_reason"],
        prior_regime=behavioral["prior_regime"],
        delta_fable_vs_ornate_sec1_sealed=float(behavioral["sec1_sealed"]["contrasts"]["fable_vs_ornate"]["mean"]),
        p_fable_vs_ornate_sec1_sealed=float(behavioral["sec1_sealed"]["contrasts"]["fable_vs_ornate"]["p_two_sided"]),
        delta_dynasty_vs_ornate_sec1_sealed=float(behavioral["sec1_sealed"]["contrasts"]["dynasty_vs_ornate"]["mean"]),
        p_dynasty_vs_ornate_sec1_sealed=float(behavioral["sec1_sealed"]["contrasts"]["dynasty_vs_ornate"]["p_two_sided"]),
        stage2_executed=False,
        stage2_sealed_executed=False,
        stage2_status=None,
        g4_prospective_prior_pass=None,
    )
    snapshot()

    if args.stage1_only:
        report["status"] = "complete"
        snapshot()
        return report

    if not behavioral_kill_pass and not args.force_stage2:
        report[STAGE2] = dict(
            status="skipped_behavioral_kill",
            behavioral_kill_pass=False,
            behavioral_kill_reason=behavioral["behavioral_kill_reason"],
            forced=False,
            reason="Stage 1 behavioral kill test did not pass on sealed Section 1 scenarios; pass --force-stage2 to override.",
        )
        report["summary"]["stage2_status"] = "skipped_behavioral_kill"
        report["status"] = "complete"
        snapshot()
        return report

    # -------------------- Stage 2: Downstream Causal Patching --------------------
    stage1_id = _hash([s1_fps[p] for p in STAGE1_PASSES])
    stage2_root = ckpt_dir / STAGE2 / _hash([stage1_id, args.seed])
    stage2_root.mkdir(parents=True, exist_ok=True)

    s1_rows = battery["prospective_competitions"]
    s2_rows = battery["noncompetitive_longshot"]
    s1_disc_mask, s1_domains = metrics._split_rows(s1_rows, "M019 sec1_competitions")
    s2_disc_mask, _ = metrics._split_rows(s2_rows, "M019 sec2_longshot")

    # 1. Discovery-only candidate interior layers & vectors (strictly at stem_last, never s1_last!).
    cand_spec, cand_vecs = _frozen_candidate_spec(
        stage2_root,
        stage1_id,
        sec1_4x2["resid_stem_last"][s1_disc_mask],
        s1_domains[s1_disc_mask],
        layers,
        replay=args.analyze_only,
    )
    report[STAGE2] = dict(
        status="running",
        forced=bool(args.force_stage2 and not behavioral_kill_pass),
        candidate_spec=cand_spec,
    )
    snapshot()

    # 2. Discovery-only (L_patch, alpha_star) calibration on 48 discovery ornate_neutral rows (27 batches).
    disc_orn_plan, disc_orn_indices = _select_ornate_subset_plan(
        s1_configs[SEC1_COMPETITIONS]["plan"], plans[SEC1_COMPETITIONS], "discovery",
    )
    seal1_orn_plan, _ = _select_ornate_subset_plan(
        s1_configs[SEC1_COMPETITIONS]["plan"], plans[SEC1_COMPETITIONS], "sealed",
    )
    seal2_orn_plan, _ = _select_ornate_subset_plan(
        s1_configs[SEC2_LONGSHOT]["plan"], plans[SEC2_LONGSHOT], "sealed",
    )

    disc_orn_base = {k: s1_raw[SEC1_COMPETITIONS][k][disc_orn_indices] for k in _SCALAR_KEYS}
    norm_by_layer = {int(r["layer"]): float(r["norm_fable"]) for r in cand_spec["interior_ranking"]}

    cal_root = stage2_root / "calibration"
    cal_sweeps: dict[tuple[int, float], dict[str, np.ndarray]] = {}
    for ly in cand_spec["top3_layers"]:
        layer_int = int(ly)
        v_fable_l = cand_vecs[f"v_fable_L{layer_int}"]
        norm_l = norm_by_layer[layer_int]
        for mult in cand_spec["multipliers"]:
            mult_f = float(mult)
            tag = f"cal_L{layer_int}_m{int(round(mult_f * 100)):03d}"
            cal_sweeps[(layer_int, mult_f)] = _run_stage2_sweep(
                session,
                cal_root / tag,
                checkpoint,
                tag,
                disc_orn_plan,
                args.batch_size,
                layer=layer_int,
                vector=(mult_f * norm_l) * v_fable_l,
            )
    snapshot()

    s1_disc_meta = [r for r, d in zip(s1_rows, s1_disc_mask, strict=True) if d]
    cal_computed = metrics.calibrate_stage2_discovery(
        disc_ornate_base=disc_orn_base,
        cal_sweeps=cal_sweeps,
        candidate_spec=cand_spec,
        sec1_disc_meta=s1_disc_meta,
        seed=args.seed,
    )
    cal_hash = _hash(cal_computed)
    cal_path = stage2_root / "calibration.json"
    if not cal_path.is_file() and not args.analyze_only:
        _write_json(cal_path, dict(calibration=cal_computed, calibration_sha256=cal_hash))
    cal_stored = _read_json(cal_path)
    if cal_stored["calibration_sha256"] != cal_hash or cal_stored["calibration"] != cal_computed:
        raise ValueError("Frozen Stage 2 calibration mismatch on replay")
    calibration = cal_computed
    report[STAGE2]["calibration"] = calibration
    snapshot()

    # B4: If discovery calibration failed (no fluent, significant, binding candidate),
    # skip the 34 sealed batches cleanly unless --force-stage2 was explicitly passed.
    if not calibration["calibration_ok"] and not args.force_stage2:
        report[STAGE2].update(
            status="calibration_failed_skipped_sealed",
            reason=(
                f"Discovery calibration failed ({calibration['calibration_reason']}); "
                "skipped 34 sealed batches. Pass --force-stage2 to override."
            ),
        )
        report["summary"].update(
            stage2_executed=True,
            stage2_sealed_executed=False,
            stage2_status="calibration_failed_skipped_sealed",
            calibration_ok=False,
            L_patch=int(calibration["L_patch"]),
            alpha_star=float(calibration["alpha_star"]),
            injection_norm=float(calibration["injection_norm"]),
            g4_prospective_prior_pass=False,
        )
        report["status"] = "complete"
        snapshot()
        return report

    patch_spec, patch_vecs = _frozen_patch_spec(
        stage2_root, cand_spec, cand_vecs, calibration, args.seed, replay=args.analyze_only,
    )
    report[STAGE2]["patch_spec"] = patch_spec
    snapshot()

    l_patch = int(patch_spec["L_patch"])
    l_final = int(patch_spec["L_final"])
    inj_norm = float(patch_spec["injection_norm"])

    # 3. Section 1 Sealed Evaluation Arms (8 arms x 3 batches = 24 batches).
    sec1_arm_schedule: tuple[tuple[str, int | None, np.ndarray | None], ...] = (
        ("no_patch_start", None, None),
        ("zero_hook", l_patch, np.zeros(width, dtype="<f8")),
        ("fable_patch_pos", l_patch, inj_norm * patch_vecs["v_fable"]),
        ("fable_patch_neg", l_patch, -inj_norm * patch_vecs["v_fable"]),
        ("dynasty_patch_pos", l_patch, inj_norm * patch_vecs["v_dynasty"]),
        ("random_ctrl_pos", l_patch, inj_norm * patch_vecs["v_random"]),
        ("pass_through_pos", l_final, inj_norm * patch_vecs["v_pass_through"]),
        ("no_patch_end", None, None),
    )
    sec1_arms_root = stage2_root / "sec1_sealed_arms"
    sec1_sealed_arms: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, patch_layer, vec in sec1_arm_schedule:
        sec1_sealed_arms[arm_name] = _run_stage2_sweep(
            session,
            sec1_arms_root / arm_name,
            checkpoint,
            f"sec1_{arm_name}",
            seal1_orn_plan,
            args.batch_size,
            layer=patch_layer,
            vector=vec,
        )
        snapshot()

    # 4. Section 2 Sealed Non-Competitive Transfer Arms (5 arms x 2 batches = 10 batches).
    sec2_arm_schedule: tuple[tuple[str, int | None, np.ndarray | None], ...] = (
        ("sec2_no_patch", None, None),
        ("sec2_fable_patch_pos", l_patch, inj_norm * patch_vecs["v_fable"]),
        ("sec2_fable_patch_neg", l_patch, -inj_norm * patch_vecs["v_fable"]),
        ("sec2_dynasty_patch_pos", l_patch, inj_norm * patch_vecs["v_dynasty"]),
        ("sec2_random_ctrl_pos", l_patch, inj_norm * patch_vecs["v_random"]),
    )
    sec2_arms_root = stage2_root / "sec2_sealed_arms"
    sec2_sealed_arms: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, patch_layer, vec in sec2_arm_schedule:
        sec2_sealed_arms[arm_name] = _run_stage2_sweep(
            session,
            sec2_arms_root / arm_name,
            checkpoint,
            arm_name,
            seal2_orn_plan,
            args.batch_size,
            layer=patch_layer,
            vector=vec,
        )
        snapshot()

    s1_seal_meta = [r for r, d in zip(s1_rows, s1_disc_mask, strict=True) if not d]
    s2_seal_meta = [r for r, d in zip(s2_rows, s2_disc_mask, strict=True) if not d]

    # P1: Analytic RMSNorm norm-only prediction for pass_through from Stage 1 L_final residuals.
    h_final_seal_ornate = sec1_4x2["resid_stem_last"][
        ~s1_disc_mask, metrics.FRAME_INDEX["ornate_neutral"], :, -1, :
    ]
    pt_norm_pred = metrics.predict_rmsnorm_pass_through(
        h_final_ornate=h_final_seal_ornate,
        base_arm=sec1_sealed_arms["no_patch_start"],
        delta_vector=inj_norm * patch_vecs["v_pass_through"],
    )

    causal = metrics.analyze_stage2_causal(
        sealed_arms=sec1_sealed_arms,
        sec1_sealed_meta=s1_seal_meta,
        behavioral_kill_pass=behavioral_kill_pass,
        prompt_ceiling=float(behavioral["prompt_ceiling_sec1_sealed"]),
        calibration_ok=bool(calibration["calibration_ok"]),
        pass_through_norm_prediction=pt_norm_pred,
        sec2_sealed_arms=sec2_sealed_arms,
        sec2_sealed_meta=s2_seal_meta,
        sec2_prompt_ceiling=float(behavioral["prompt_ceiling_sec2_sealed"]),
        seed=args.seed,
    )

    report[STAGE2].update(
        status="complete",
        causal=causal,
    )
    report["verdict"] = causal["verdict"]
    report["summary"].update(
        stage2_executed=True,
        stage2_sealed_executed=True,
        stage2_status="complete",
        calibration_ok=bool(calibration["calibration_ok"]),
        L_patch=l_patch,
        alpha_star=float(calibration["alpha_star"]),
        injection_norm=inj_norm,
        delta_M_ud_fable_pos=float(causal["arms"]["fable_patch_pos"]["delta_M_ud"]["mean"]),
        restoration_fraction=causal["gate_details"]["gate2_restoration"]["restoration_fraction"],
        g4_prospective_prior_pass=bool(causal["verdict"]["g4_prospective_prior_pass"]),
    )
    report["status"] = "complete"
    snapshot()
    return report


# ---------------------------------------------------------------------------
# Subprocess worker isolation, budget calculation & CLI
# ---------------------------------------------------------------------------

def _worker(repo: str, digest: str, args: argparse.Namespace, dest: Path) -> None:
    try:
        battery, loaded_digest = load_battery(args.battery)
        if loaded_digest != digest:
            raise ValueError("Worker battery SHA-256 differs from launcher")
        report = scan_model(repo, battery, loaded_digest, args, dest)
    except Exception as exc:
        report = _read_json(dest) if dest.is_file() else dict(
            model_id=repo,
            battery_sha256=digest,
        )
        report.update(
            status="timeout" if isinstance(exc, TimeoutError) else "failed",
            error=m006._error(exc),
        )
    _write_json(dest, report)


def _run_model(repo: str, digest: str, args: argparse.Namespace) -> dict[str, Any]:
    with TemporaryDirectory(dir=args.out_dir) as staging:
        progress = Path(staging) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_worker,
            args=(repo, digest, args, progress),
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
            battery_sha256=digest,
        )
        if timed_out:
            report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
        elif worker.exitcode != 0:
            report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
    _write_json(args.out_dir / (m006._slug(repo) + ".json"), report)
    return report


def batch_budget(
    battery: dict[str, Any],
    batch_size: int,
    *,
    stage1_only: bool = False,
) -> dict[str, Any]:
    plans = prompt_plans(battery)
    s1_passes: dict[str, Any] = {}
    s1_main = 0
    s1_singletons = 0
    for source, specs in plans.items():
        n = len(specs)
        b = math.ceil(n / batch_size)
        s1_passes[source] = dict(prompts=n, batches=b, equivalence_singletons=1)
        s1_main += b
        s1_singletons += 1
    s1_total = s1_main + s1_singletons

    stages: dict[str, Any] = {
        STAGE1: dict(
            passes=s1_passes,
            total_prompts=sum(p["prompts"] for p in s1_passes.values()),
            main_batches=s1_main,
            equivalence_singletons=s1_singletons,
            total_batches=s1_total,
        ),
    }
    total = s1_total
    if not stage1_only:
        n_disc_orn = sum(
            1 for s in plans[SEC1_COMPETITIONS]
            if s["split"] == "discovery" and s["frame"] == "ornate_neutral"
        )
        n_seal1_orn = sum(
            1 for s in plans[SEC1_COMPETITIONS]
            if s["split"] == "sealed" and s["frame"] == "ornate_neutral"
        )
        n_seal2_orn = sum(
            1 for s in plans[SEC2_LONGSHOT]
            if s["split"] == "sealed" and s["frame"] == "ornate_neutral"
        )
        b_disc = math.ceil(n_disc_orn / batch_size)
        b_seal1 = math.ceil(n_seal1_orn / batch_size)
        b_seal2 = math.ceil(n_seal2_orn / batch_size)

        cal_sweeps = metrics.TOP_K_CANDIDATE_LAYERS * len(metrics.CALIBRATION_MULTIPLIERS)
        cal_batches = cal_sweeps * b_disc
        sec1_arm_batches = len(metrics.STAGE2_SEC1_ARMS) * b_seal1
        sec2_arm_batches = len(metrics.STAGE2_SEC2_ARMS) * b_seal2
        s2_total = cal_batches + sec1_arm_batches + sec2_arm_batches
        stages[STAGE2] = dict(
            discovery_ornate_prompts=n_disc_orn,
            sealed_sec1_ornate_prompts=n_seal1_orn,
            sealed_sec2_ornate_prompts=n_seal2_orn,
            calibration_sweeps=cal_sweeps,
            calibration_batches=cal_batches,
            sec1_sealed_arms=len(metrics.STAGE2_SEC1_ARMS),
            sec1_sealed_batches=sec1_arm_batches,
            sec2_sealed_arms=len(metrics.STAGE2_SEC2_ARMS),
            sec2_sealed_batches=sec2_arm_batches,
            total_batches=s2_total,
        )
        total += s2_total
    return dict(
        stages=stages,
        stage1_batches_per_model=s1_total,
        stage2_batches_per_model=0 if stage1_only else stages[STAGE2]["total_batches"],
        forward_batches_per_model=total,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="m020_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--force-stage2", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=2400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.out_dir = args.out_dir or args.cache_dir / "reports"
    if not np.isfinite(args.timeout) or min(args.batch_size, args.timeout) <= 0 or args.seed < 0:
        parser.error("Batch size and timeout must be positive and finite, and seed nonnegative")
    if args.stage1_only and args.force_stage2:
        parser.error("--stage1-only and --force-stage2 are mutually exclusive")
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    battery, digest = load_battery(args.battery)
    if args.dry_run:
        budget = batch_budget(battery, args.batch_size, stage1_only=args.stage1_only)
        print(json.dumps(dict(
            battery_sha256=digest,
            models=args.models,
            batch_size=args.batch_size,
            stage1_only=args.stage1_only,
            force_stage2=args.force_stage2,
            **budget,
        ), indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = dict(
        battery_sha256=digest,
        models=[],
    )
    for repo in args.models:
        result = _run_model(repo, digest, args)
        summary["models"].append({
            k: result[k] for k in (
                "model_id", "status", "error", "checkpoint_id",
                "hf_revision", "ndif_deployment_level", "summary", "verdict",
            ) if k in result
        })
        _write_json(args.out_dir / "scale_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(row["status"] not in ("complete", "skipped") for row in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
