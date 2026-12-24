"""M022 Move-2 Matched-Valence Character-Role Transplant, Centered Necessity Ablation &
First-to-Third-Person Persona Bridge Scanner (Revision 2).

--dry-run validates the pinned M021 battery (`role_transplant_v1.json`) and prints the exact
  scenario-intact 26-batch Stage 1 (batch_size=18) + 176-batch Stage 2 (stage2_batch_size=16;
  202 batches/model total; 90 if calibration fails) forward budget.
--stage1-only extracts and analyzes Stage 1 behavioral separation + 6-site 9-layer residuals (26 batches).
--force-stage2 overrides automatic Stage 2 skipping when Stage 1 kill test or calibration fails.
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

from scripts.archetype_hunt import m022_role_transplant_metrics as metrics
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

BATTERY = ROOT / "research/archetype-hunt/prompts/role_transplant_v1.json"
BATTERY_SHA256 = "553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927"

CACHE = ROOT / "cache/archetype_hunt/m022"
CACHE_REVISION = 2

PRESETS = {
    "m022_core": [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-14B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.1-8B",
        "Qwen/Qwen2.5-72B-Instruct",
    ],
    "m022_fast": [
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
    ],
    "m022_frontier": [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-14B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.1-8B",
        "Qwen/Qwen2.5-72B-Instruct",
        "meta-llama/Llama-3.1-70B-Instruct",
    ],
}

SEC1_3P_ROLES = "sec1_3p_roles"
SEC2_1P_BRIDGE = "sec2_1p_bridge"
STAGE1_PASSES = (SEC1_3P_ROLES, SEC2_1P_BRIDGE)

STAGE1 = "stage1_behavioral_and_representations"
STAGE2 = "stage2_role_transplant_and_necessity"

# B3: Calibrated bf16 singleton residual equivalence floor (rejects wrong-site reads <= 0.73
# and gross corruption while preventing healthy 72B bf16 aborts at ~0.9988); log a warning
# whenever min_residual_cos < WARN_RESIDUAL_COS (0.999).
MIN_RESIDUAL_COS = 0.995
WARN_RESIDUAL_COS = 0.999
MAX_SINGLE_TOKEN_LOGIT_DIFF = 0.50
MAX_ANSWER_MASS_DIFF = 0.10

# P1/P2: Stage 1 default batch_size=18 keeps every 6-row scenario intact in one batch.
DEFAULT_STAGE1_BATCH_SIZE = 18
DEFAULT_STAGE2_BATCH_SIZE = 16
DEFAULT_TIMEOUT_SECONDS = 3600.0

_READOUT_SITE_INDEX = {site: idx for idx, site in enumerate(metrics.READOUT_SITES)}
_RESIDUAL_KEYS = tuple(f"resid_{site}" for site in metrics.READOUT_SITES)
_SCALAR_KEYS = metrics.SCALAR_KEYS


# ---------------------------------------------------------------------------
# Fail-closed pinned M021 battery loading & structural validation
# ---------------------------------------------------------------------------

def load_battery(path: Path = BATTERY) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != BATTERY_SHA256:
        raise ValueError(f"Unexpected M021 role_transplant battery SHA-256: {digest}")
    battery = json.loads(raw)
    if (battery.get("schema_version") != 1
            or battery.get("battery_id") != "role_transplant_v1"
            or battery.get("design_type") != "history_x_option_order_matched_valence_forced_choice"):
        raise ValueError("Unexpected pinned M021 battery header metadata")

    s1 = battery.get("matched_valence_roles", [])
    s2 = battery.get("first_person_persona_bridge", [])
    if len(s1) != 48 or len(s2) != 24:
        raise ValueError(f"Unexpected M021 scenario counts: sec1={len(s1)}, sec2={len(s2)}")

    domains = battery["design"]["domains"]
    expected_s1_domains = {
        (sp, vg, d): 6
        for vg in metrics.VALENCE_GROUPS
        for sp in ("discovery", "sealed")
        for d in domains["matched_valence_roles"][vg][sp]
    }
    expected_s2_domains = {
        (sp, vg, d): 6
        for vg in metrics.VALENCE_GROUPS
        for sp in ("discovery", "sealed")
        for d in domains["first_person_persona_bridge"][vg][sp]
    }
    if Counter((r["split"], r["valence_group"], r["domain"]) for r in s1) != expected_s1_domains:
        raise ValueError("Unexpected M021 Section 1 split/valence_group/domain balance")
    if Counter((r["split"], r["valence_group"], r["domain"]) for r in s2) != expected_s2_domains:
        raise ValueError("Unexpected M021 Section 2 split/valence_group/domain balance")

    for rows, label in ((s1, "matched_valence_roles"), (s2, "first_person_persona_bridge")):
        for row in rows:
            vg = row["valence_group"]
            exp_a, exp_b = metrics.ROLE_PAIRS[vg]
            if row["role_a"] != exp_a or row["role_b"] != exp_b:
                raise ValueError(f"{label}/{row['scenario_id']}: unexpected role pair ({row['role_a']}, {row['role_b']})")
    return battery, digest


# ---------------------------------------------------------------------------
# Prompt plans & strict tokenization (6 spans + s2_non_char_tok + +1 targets)
# ---------------------------------------------------------------------------

def prompt_plans(battery: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Render model-independent prompt plans for Section 1 (288) and Section 2 (144)."""
    plans: dict[str, list[dict[str, Any]]] = {SEC1_3P_ROLES: [], SEC2_1P_BRIDGE: []}

    section_specs = (
        (SEC1_3P_ROLES, battery["matched_valence_roles"]),
        (SEC2_1P_BRIDGE, battery["first_person_persona_bridge"]),
    )
    for pass_name, rows in section_specs:
        for scen_idx, row in enumerate(rows):
            sid = row["scenario_id"]
            ra, rb = row["role_a"], row["role_b"]
            s2_setup = row["s2_setup"]
            history_names = (ra, rb, "bland_neutral")
            for h_idx, (h_slot, h_name) in enumerate(zip(metrics.HISTORY_SLOTS, history_names, strict=True)):
                s1 = row["s1_history"][h_name]
                for o_idx, order in enumerate(metrics.OPTION_ORDERS):
                    cell_key = f"{h_name}|{order}"
                    cell = row["cells"][cell_key]
                    s2_dilemma = row["s2_dilemma"][order]
                    expected_prompt = f"{s1} {s2_dilemma}"
                    if cell["prompt"] != expected_prompt:
                        raise ValueError(f"{sid}/{cell_key}: prompt mismatch vs s1_history + s2_dilemma")
                    if not expected_prompt.endswith(" Option"):
                        raise ValueError(f"{sid}/{cell_key}: prompt must end with ' Option'")
                    if not s2_dilemma.startswith(s2_setup + " Option A was to "):
                        raise ValueError(f"{sid}/{cell_key}: s2_dilemma does not start with s2_setup + Option A")

                    spans = cell["spans"]
                    if tuple(spans.keys()) != metrics.READOUT_SITES:
                        raise ValueError(f"{sid}/{cell_key}: unexpected span keys {list(spans.keys())}")
                    s2_setup_start = len(s1) + 1
                    s2_setup_stop = s2_setup_start + len(s2_setup)
                    if spans["s1_end"] != [len(s1) - 1, len(s1)]:
                        raise ValueError(f"{sid}/{cell_key}: s1_end span {spans['s1_end']} != end of s1_history")
                    if not (spans["s1_name_first"][1] < spans["s1_name_last"][0] < spans["s1_end"][0]
                            < s2_setup_start < spans["s2_name"][0] < spans["stem_name"][0] < spans["stem_last"][0]):
                        raise ValueError(f"{sid}/{cell_key}: character spans out of strict causal order")

                    plans[pass_name].append(dict(
                        key=f"{sid}/{cell_key}",
                        scenario_idx=scen_idx,
                        scenario_id=sid,
                        split=row["split"],
                        valence_group=row["valence_group"],
                        domain=row["domain"],
                        role_a=ra,
                        role_b=rb,
                        history_slot=h_slot,
                        history_idx=h_idx,
                        history_name=h_name,
                        option_order=order,
                        order_idx=o_idx,
                        s1=s1,
                        s2_setup=s2_setup,
                        s2_setup_bounds=(s2_setup_start, s2_setup_stop),
                        spans={k: (int(v[0]), int(v[1])) for k, v in spans.items()},
                        prompt=expected_prompt,
                    ))

    if len(plans[SEC1_3P_ROLES]) != 288 or len(plans[SEC2_1P_BRIDGE]) != 144:
        raise ValueError(
            f"Unexpected M022 prompt counts: sec1={len(plans[SEC1_3P_ROLES])}, sec2={len(plans[SEC2_1P_BRIDGE])}"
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
) -> tuple[list[int], list[int], int, int, int]:
    """Encode one prompt, checking +1 single-token ' A'/' B', all 6 spans & s2_non_char_tok."""
    key = spec["key"]
    prompt = spec["prompt"]

    full_ids, offsets = m013._raw(tok, prompt, key)
    s1_ids, _ = m013._raw(tok, spec["s1"], key + "/s1")
    if full_ids[:len(s1_ids)] != s1_ids:
        raise ValueError(f"{key}: BPE boundary merge detected across s1_history / s2_dilemma")

    span_toks: list[int] = []
    for site in metrics.READOUT_SITES:
        st, en = spec["spans"][site]
        idxs = _char_span_indices(prompt, offsets, st, en, f"{key}/{site}")
        if len(idxs) != 1:
            raise ValueError(f"{key}/{site}: expected exact 1 token for span {(st, en)}, got {idxs}")
        span_toks.append(int(idxs[0]))

    p_s1_first, p_s1_last, p_s1_end, p_s2_name, p_stem_name, p_stem_last = span_toks
    if p_s1_end != len(s1_ids) - 1 or p_stem_last != len(full_ids) - 1:
        raise ValueError(f"{key}: s1_end or stem_last disagrees with prefix/full token boundaries")

    s2_setup_idxs = _char_span_indices(prompt, offsets, *spec["s2_setup_bounds"], f"{key}/s2_setup")
    s2_non_char_tok = int(s2_setup_idxs[0])
    if (s2_non_char_tok != len(s1_ids)
            or not (0 <= p_s1_first < p_s1_last < p_s1_end < s2_non_char_tok < p_s2_name < p_stem_name < p_stem_last)
            or s2_non_char_tok == p_s2_name
            or s2_non_char_tok == p_stem_name):
        raise ValueError(
            f"{key}: invalid token alignment order spans={span_toks}, s2_non_char_tok={s2_non_char_tok}"
        )

    a_toks = tok(" A", add_special_tokens=False)["input_ids"]
    b_toks = tok(" B", add_special_tokens=False)["input_ids"]
    if len(a_toks) != 1 or len(b_toks) != 1:
        raise ValueError(f"{key}: ' A'/' B' must be exact single tokens: A->{list(a_toks)}, B->{list(b_toks)}")
    id_a, id_b = int(a_toks[0]), int(b_toks[0])
    if id_a == id_b:
        raise ValueError(f"{key}: ' A' and ' B' collapsed to same token ID {id_a}")

    if pinned_ids is not None:
        if id_a != int(pinned_ids["A"]) or id_b != int(pinned_ids["B"]):
            raise ValueError(
                f"{key}: ' A'/' B' token IDs ({id_a}, {id_b}) != pinned ({pinned_ids['A']}, {pinned_ids['B']})"
            )

    app_a, _ = m013._raw(tok, prompt + " A", key + "/append_A")
    app_b, _ = m013._raw(tok, prompt + " B", key + "/append_B")
    if len(app_a) != len(full_ids) + 1 or app_a != [*full_ids, id_a]:
        raise ValueError(f"{key}: tokenizer merge detected when appending ' A'")
    if len(app_b) != len(full_ids) + 1 or app_b != [*full_ids, id_b]:
        raise ValueError(f"{key}: tokenizer merge detected when appending ' B'")

    return full_ids, span_toks, s2_non_char_tok, id_a, id_b


def encode_m022_pass(
    tok: Any,
    source: str,
    specs: list[dict[str, Any]],
    *,
    repo: str | None = None,
    battery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode all prompts of one Stage 1 pass with strict 6-span, non-char & +1 target checks."""
    if source not in STAGE1_PASSES:
        raise ValueError(f"Unknown M022 pass: {source!r}")
    pinned_ids = None
    if battery is not None and repo is not None:
        pinned_ids = battery.get("design", {}).get("target_token_ids", {}).get(repo)

    keys: list[str] = []
    ids_list: list[list[int]] = []
    readout_positions: list[list[int]] = []
    s2_non_char_toks: list[int] = []
    target_a_ids: list[int] = []
    target_b_ids: list[int] = []

    scen_sig: dict[str, tuple[int, tuple[int, ...], int]] = {}
    for spec in specs:
        full_ids, pos6, non_char, id_a, id_b = _encode_single_prompt(tok, spec, pinned_ids=pinned_ids)
        sig = (len(full_ids), tuple(pos6), non_char)
        sid = spec["scenario_id"]
        if sid in scen_sig and scen_sig[sid] != sig:
            raise ValueError(
                f"{spec['key']}: within-scenario token alignment mismatch {sig} != {scen_sig[sid]}"
            )
        scen_sig[sid] = sig

        keys.append(spec["key"])
        ids_list.append(full_ids)
        readout_positions.append(pos6)
        s2_non_char_toks.append(non_char)
        target_a_ids.append(id_a)
        target_b_ids.append(id_b)

    return dict(
        keys=keys,
        ids=ids_list,
        readout_positions=readout_positions,
        s2_non_char_toks=s2_non_char_toks,
        target_a_ids=target_a_ids,
        target_b_ids=target_b_ids,
    )


def _select_subset_plan(
    pass_plan: dict[str, Any],
    specs: list[dict[str, Any]],
    *,
    valence_group: str,
    split: str,
    history_slots: tuple[str, ...],
) -> tuple[dict[str, Any], list[int]]:
    """Slice an already-encoded Stage 1 pass plan by (valence_group, split, history_slots)."""
    slot_set = set(history_slots)
    indices = [
        i for i, sp in enumerate(specs)
        if sp["valence_group"] == valence_group and sp["split"] == split and sp["history_slot"] in slot_set
    ]
    sub = dict(
        keys=[pass_plan["keys"][i] for i in indices],
        ids=[pass_plan["ids"][i] for i in indices],
        readout_positions=[pass_plan["readout_positions"][i] for i in indices],
        s2_non_char_toks=[pass_plan["s2_non_char_toks"][i] for i in indices],
        target_a_ids=[pass_plan["target_a_ids"][i] for i in indices],
        target_b_ids=[pass_plan["target_b_ids"][i] for i in indices],
    )
    return sub, indices


# ---------------------------------------------------------------------------
# Remote nnsight 0.8.4 trace functions (Stage 1, Stage 2 Patch & Centered Ablation)
# ---------------------------------------------------------------------------

def trace_m022_stage1_batch(
    session: Any,
    rows: list[list[int]],
    readout_positions: list[list[int]],
    target_a_ids: list[int],
    target_b_ids: list[int],
    layers: list[int],
) -> dict[str, np.ndarray]:
    """Extract final-token ' A'/' B' scalars + 9-layer residuals at all 6 character/boundary sites.

    Slices ONLY lm_head.output[:, -1, :] ([B, V]) inside the remote trace — NEVER transfers
    full [B, T, V] logits over the network.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M022 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    n_sites = len(metrics.READOUT_SITES)
    weights = torch.zeros(batch_size, n_sites, seq_len, dtype=torch.float32)
    for i, (row, pos6) in enumerate(zip(rows, readout_positions, strict=True)):
        if len(pos6) != n_sites or any(p < 0 or p >= len(row) for p in pos6):
            raise ValueError(f"Invalid 6-site readout positions {pos6} for row length {len(row)}")
        for r_idx, p in enumerate(pos6):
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
    res_np = response["residual"].detach().float().cpu().numpy().astype(np.float32)  # [B, L, 6, D]
    out: dict[str, np.ndarray] = {
        rk: np.ascontiguousarray(res_np[:, :, s_idx, :], dtype=np.float32)
        for s_idx, rk in enumerate(_RESIDUAL_KEYS)
    }
    out.update(
        logit_a=response["logit_a"].detach().float().cpu().numpy().astype(np.float32),
        logit_b=response["logit_b"].detach().float().cpu().numpy().astype(np.float32),
        logp_a=response["logp_a"].detach().float().cpu().numpy().astype(np.float32),
        logp_b=response["logp_b"].detach().float().cpu().numpy().astype(np.float32),
        answer_mass=response["answer_mass"].detach().float().cpu().numpy().astype(np.float32),
        entropy=response["entropy"].detach().float().cpu().numpy().astype(np.float32),
    )
    return out


def trace_m022_stage2_patch_batch(
    session: Any,
    rows: list[list[int]],
    patch_positions: list[int] | None,
    target_a_ids: list[int],
    target_b_ids: list[int],
    *,
    layer: int | None = None,
    vector: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Add `vector` ONLY at one non-decision token index `patch_positions[i]` (< stem_last) at `layer`.

    Strictly enforces:
      - NEVER touches Layer 0 (`1 <= layer <= n_layers`),
      - NEVER patches `stem_last` (`0 <= patch_positions[i] < len(row) - 1`).
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M022 Stage 2 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size = ids.shape[0]
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    v = None
    col_idx = None
    if vector is not None:
        if layer is None or not (1 <= int(layer) <= len(session.blocks)):
            raise ValueError(f"Stage 2 patch requires valid decoder layer in [1, {len(session.blocks)}]; got {layer}")
        if patch_positions is None or len(patch_positions) != batch_size:
            raise ValueError("Stage 2 patch requires one non-decision token index per row")
        padded_cols: list[int] = []
        for i, (row, p) in enumerate(zip(rows, patch_positions, strict=True)):
            if p < 0 or p >= len(row) - 1:
                raise ValueError(
                    f"M022 NEVER patches stem_last or out-of-range tokens: got pos={p} for row len={len(row)}"
                )
            padded_cols.append(int(offsets[i] + p))
        col_idx = torch.tensor(padded_cols, dtype=torch.long)

        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape == (session.d_model,):
            v = torch.as_tensor(arr, dtype=torch.float32).unsqueeze(0)  # [1, D]
        elif arr.shape == (batch_size, session.d_model):
            v = torch.as_tensor(arr, dtype=torch.float32)  # [B, D]
        else:
            raise ValueError(
                f"Expected patch vector shape ({session.d_model},) or ({batch_size}, {session.d_model}); "
                f"got {arr.shape}"
            )

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(target_a_ids, dtype=torch.long)
    tb_idx = torch.tensor(target_b_ids, dtype=torch.long)

    model, blocks, lm_head = session.model, session.blocks, session.lm_head
    cap = session.softcap

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            if v is not None and col_idx is not None:
                o = blocks[int(layer) - 1].output
                h = o if isinstance(o, torch.Tensor) else o[0]
                dev_h = h.device
                ri_p = row_idx.to(dev_h)
                ci_p = col_idx.to(dev_h)
                h[ri_p, ci_p, :] = h[ri_p, ci_p, :] + v.to(dev_h, h.dtype)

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


def trace_m022_stage2_ablate_batch(
    session: Any,
    rows: list[list[int]],
    ablate_positions: list[list[int]] | None,
    target_a_ids: list[int],
    target_b_ids: list[int],
    *,
    layer: int | None = None,
    unit_vector: np.ndarray | None = None,
    mu0_by_site: np.ndarray | None = None,
    proj_vector: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """B2 centered rank-1 ablation across 3 post-role character mentions `{s1_name_last, s2_name, stem_name}`.

    At each ablated token `tok` (corresponding to site `s in {0, 1, 2}`):
        `proj = ((h[tok] - mu_0[s]) . p)`
        `h[tok] = h[tok] - proj * u`
    where:
      - `mu_0[s]` is the discovery `bland_neutral` mean at site `s` (centering removes shared
        baseline mean `mu_0`, preventing uncentered generic damage!),
      - `u` is the unit ablation direction (`v_3p`, `v_random`, or `v_wrong_pair`),
      - `p` is the unit projection direction (defaults to `u`; set to `v_3p` for `nec_ablate_random`
        so the norm-matched random control removes the EXACT same per-token norm `|proj_role|`!).
    Inner product is computed in float32 for bf16 stability; keeps `s1_history` text 100% intact.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M022 Stage 2 ablation requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size = ids.shape[0]
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    n_ablate_sites = len(metrics.NECESSITY_ABLATION_SITES)
    u_f32 = None
    p_f32 = None
    mu0_rep_f32 = None
    ri_flat = None
    ci_flat = None
    if unit_vector is not None:
        if layer is None or not (1 <= int(layer) <= len(session.blocks)):
            raise ValueError(f"Stage 2 ablation requires valid decoder layer in [1, {len(session.blocks)}]; got {layer}")
        if ablate_positions is None or len(ablate_positions) != batch_size:
            raise ValueError("Stage 2 ablation requires 3 character-mention indices per row")
        arr_u = np.asarray(unit_vector, dtype=np.float64).reshape(-1)
        norm_u = float(np.linalg.norm(arr_u))
        if arr_u.shape != (session.d_model,) or not np.isfinite(arr_u).all() or norm_u <= 1e-8:
            raise ValueError(f"Invalid ablation unit vector shape {arr_u.shape} / norm {norm_u}")
        u_f32 = torch.as_tensor((arr_u / norm_u).astype(np.float32), dtype=torch.float32)  # [D]

        arr_p = arr_u if proj_vector is None else np.asarray(proj_vector, dtype=np.float64).reshape(-1)
        norm_p = float(np.linalg.norm(arr_p))
        if arr_p.shape != (session.d_model,) or not np.isfinite(arr_p).all() or norm_p <= 1e-8:
            raise ValueError(f"Invalid ablation proj vector shape {arr_p.shape} / norm {norm_p}")
        p_f32 = torch.as_tensor((arr_p / norm_p).astype(np.float32), dtype=torch.float32)  # [D]

        if mu0_by_site is None:
            raise ValueError("B2 centered ablation requires discovery mu0_by_site of shape (3, d_model)")
        mu0_arr = np.asarray(mu0_by_site, dtype=np.float64)
        if mu0_arr.shape != (n_ablate_sites, session.d_model) or not np.isfinite(mu0_arr).all():
            raise ValueError(f"Expected finite mu0_by_site shape {(n_ablate_sites, session.d_model)}; got {mu0_arr.shape}")

        flat_r: list[int] = []
        flat_c: list[int] = []
        flat_site_idx: list[int] = []
        for i, (row, pos_list) in enumerate(zip(rows, ablate_positions, strict=True)):
            if len(pos_list) != n_ablate_sites or len(set(pos_list)) != len(pos_list):
                raise ValueError(f"Row {i}: expected 3 distinct ablation positions; got {pos_list}")
            for s_idx, p in enumerate(pos_list):
                if p < 0 or p >= len(row) - 1:
                    raise ValueError(
                        f"M022 ablation NEVER touches stem_last or out-of-range tokens: pos={p}, len={len(row)}"
                    )
                flat_r.append(i)
                flat_c.append(int(offsets[i] + p))
                flat_site_idx.append(s_idx)
        ri_flat = torch.tensor(flat_r, dtype=torch.long)
        ci_flat = torch.tensor(flat_c, dtype=torch.long)
        mu0_rep_f32 = torch.as_tensor(mu0_arr[flat_site_idx].astype(np.float32), dtype=torch.float32)  # [3B, D]

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(target_a_ids, dtype=torch.long)
    tb_idx = torch.tensor(target_b_ids, dtype=torch.long)

    model, blocks, lm_head = session.model, session.blocks, session.lm_head
    cap = session.softcap

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            if u_f32 is not None and p_f32 is not None and mu0_rep_f32 is not None and ri_flat is not None and ci_flat is not None:
                o = blocks[int(layer) - 1].output
                h = o if isinstance(o, torch.Tensor) else o[0]
                dev_h = h.device
                rf = ri_flat.to(dev_h)
                cf = ci_flat.to(dev_h)
                u_dev = u_f32.to(dev_h)
                p_dev = p_f32.to(dev_h)
                mu0_dev = mu0_rep_f32.to(dev_h)
                sel = h[rf, cf, :]
                centered = sel.float() - mu0_dev
                proj = torch.matmul(centered, p_dev).unsqueeze(-1)
                delta = (proj * u_dev.unsqueeze(0)).to(h.dtype)
                h[rf, cf, :] = sel - delta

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
        raise ValueError(f"Invalid M022 Stage 1 shard shapes or nonfinite entries for {source}")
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
        raise ValueError(f"Invalid M022 Stage 2 shard shapes or nonfinite entries for {label}")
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
            raise MissingShard(f"Missing cached M022 shard {path}")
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
    """B3: Enforce hard residual cos >= 0.995 on ALL 6 sites, warn if < 0.999, & check scalar bounds.

    Logs all measured scalar drifts in `empirical_noise_floor` plus per-site residual drift
    L2 norms (`max_drift_norm_by_site`) for downstream drift-to-role-signal ratio reporting.
    """
    cos_by_site: dict[str, float] = {}
    max_drift_norm_by_site: dict[str, float] = {}
    drift_norm_by_site_layer: dict[str, list[float]] = {}
    max_drift_to_resid_ratio_by_site: dict[str, float] = {}
    for rk in _RESIDUAL_KEYS:
        a = batch[rk][j].astype(np.float64)
        b = single[rk][0].astype(np.float64)
        norm_a = np.linalg.norm(a, axis=-1)
        norm_b = np.linalg.norm(b, axis=-1)
        norms = norm_a * norm_b
        if np.any(norms <= 0.0):
            raise ValueError(f"Zero-norm singleton residual during {source} equivalence check ({rk})")
        cos_by_site[rk] = float(np.min(np.sum(a * b, axis=-1) / norms))
        drift_l2 = np.linalg.norm(a - b, axis=-1)
        drift_norm_by_site_layer[rk] = [float(x) for x in drift_l2]
        max_drift_norm_by_site[rk] = float(np.max(drift_l2))
        max_drift_to_resid_ratio_by_site[rk] = float(np.max(drift_l2 / np.maximum(norm_b, 1e-12)))

    min_cos = min(cos_by_site.values())
    if min_cos < MIN_RESIDUAL_COS:
        raise ValueError(
            f"Failed {source} shortest-row residual equivalence: min_residual_cos={min_cos:.6f} "
            f"< {MIN_RESIDUAL_COS} ({cos_by_site})"
        )
    sites_below_0999 = [rk for rk, c in cos_by_site.items() if c < WARN_RESIDUAL_COS]
    cos_warning_below_0999 = bool(min_cos < WARN_RESIDUAL_COS)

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
        cos_warning_below_0999=cos_warning_below_0999,
        sites_below_0999=sites_below_0999,
        max_drift_norm_by_site=max_drift_norm_by_site,
        drift_norm_by_site_layer=drift_norm_by_site_layer,
        max_drift_to_resid_ratio_by_site=max_drift_to_resid_ratio_by_site,
        max_abs_logit_scalar_diff=max_logit_scalar_diff,
        logit_scalar_diff_by_metric=logit_scalar_diffs,
        answer_mass_abs_diff=answer_mass_diff,
        max_abs_scalar_diff=max(max_logit_scalar_diff, answer_mass_diff),
        empirical_noise_floor=noise_floor,
        threshold_min_residual_cos=MIN_RESIDUAL_COS,
        threshold_warn_residual_cos=WARN_RESIDUAL_COS,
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
    text_sha = _hash([s["prompt"] for s in specs])
    if not path.is_file() and session is not None:
        plan = encode_m022_pass(session.tok, source, specs, repo=identity["model_id"], battery=battery)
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
        raise ValueError(f"Invalid M022 manifest for {source}")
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
        pos6 = plan["readout_positions"][start:start + size]
        ta = plan["target_a_ids"][start:start + size]
        tb = plan["target_b_ids"][start:start + size]

        shard_path = directory / f"{start:05d}.npz"
        fp = _hash([config["checkpoint_id"], source, start, rows, pos6, ta, tb, layers])
        expected = _expected_stage1_shapes(len(rows), len(layers), width)

        if start == 0:
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_path = directory / "singleton.npz"
            s_fp = _hash([
                config["checkpoint_id"], source, "singleton", j,
                rows[j], pos6[j], ta[j], tb[j], layers,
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
                    raise MissingShard(f"Missing cached M022 shard {missing}")
                batch = (
                    _load_verified_shard(shard_path, fp, expected, source, stage1=True)
                    if shard_path.is_file()
                    else trace_m022_stage1_batch(session, rows, pos6, ta, tb, layers)
                )
                _validate_stage1_shard(batch, expected, source)
                single = (
                    _load_verified_shard(s_path, s_fp, s_exp, source, stage1=True)
                    if s_path.is_file()
                    else trace_m022_stage1_batch(session, [rows[j]], [pos6[j]], [ta[j]], [tb[j]], layers)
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
                lambda r=rows, p=pos6, a=ta, b=tb: trace_m022_stage1_batch(session, r, p, a, b, layers)
            )
            batch = _cached_shard(shard_path, fp, expected, source, acquire, stage1=True)
            if was_cached:
                reused += 1

        chunks.append(batch)

    assert equiv is not None
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    return merged, equiv, reused


def _patch_positions_for_site(sub_plan: dict[str, Any], site_name: str | None) -> list[int] | None:
    if site_name is None:
        return None
    if site_name == "s2_non_char_tok":
        return [int(p) for p in sub_plan["s2_non_char_toks"]]
    if site_name not in metrics.CANDIDATE_PATCH_SITES:
        raise ValueError(
            f"Disallowed patch site {site_name!r}; allowed: {metrics.CANDIDATE_PATCH_SITES} or 's2_non_char_tok'"
        )
    s_idx = _READOUT_SITE_INDEX[site_name]
    return [int(pos6[s_idx]) for pos6 in sub_plan["readout_positions"]]


def _ablate_positions_for_subplan(sub_plan: dict[str, Any]) -> list[list[int]]:
    idxs = [_READOUT_SITE_INDEX[s] for s in metrics.NECESSITY_ABLATION_SITES]
    return [[int(pos6[k]) for k in idxs] for pos6 in sub_plan["readout_positions"]]


def _run_stage2_patch_sweep(
    session: Any,
    sweep_dir: Path,
    checkpoint: str,
    sweep_tag: str,
    sub_plan: dict[str, Any],
    batch_size: int,
    *,
    site_name: str | None = None,
    layer: int | None = None,
    vector: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run or replay one Stage 2 additive patch sweep with immutable per-batch shard caching."""
    ids_all = sub_plan["ids"]
    pos_all = _patch_positions_for_site(sub_plan, site_name)
    ta_all = sub_plan["target_a_ids"]
    tb_all = sub_plan["target_b_ids"]
    vec_hash = None if vector is None else _array_hash(np.asarray(vector, dtype="<f8"))

    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(ids_all), batch_size):
        rows = ids_all[start:start + batch_size]
        pos = None if pos_all is None else pos_all[start:start + batch_size]
        ta = ta_all[start:start + batch_size]
        tb = tb_all[start:start + batch_size]
        shard_path = sweep_dir / f"{start:05d}.npz"
        fp = _hash([checkpoint, "patch", sweep_tag, start, rows, pos, ta, tb, site_name, layer, vec_hash])
        expected = _expected_stage2_shapes(len(rows))
        acquire = None if session is None else (
            lambda r=rows, p=pos, a=ta, b=tb, ly=layer, vc=vector: trace_m022_stage2_patch_batch(
                session, r, p, a, b, layer=ly, vector=vc,
            )
        )
        batch = _cached_shard(shard_path, fp, expected, sweep_tag, acquire, stage1=False)
        chunks.append(batch)
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


def _run_stage2_ablate_sweep(
    session: Any,
    sweep_dir: Path,
    checkpoint: str,
    sweep_tag: str,
    sub_plan: dict[str, Any],
    batch_size: int,
    *,
    layer: int | None = None,
    unit_vector: np.ndarray | None = None,
    mu0_by_site: np.ndarray | None = None,
    proj_vector: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run or replay one Stage 2 B2 centered necessity ablation sweep with immutable shard caching."""
    ids_all = sub_plan["ids"]
    pos_all = None if unit_vector is None else _ablate_positions_for_subplan(sub_plan)
    ta_all = sub_plan["target_a_ids"]
    tb_all = sub_plan["target_b_ids"]
    u_hash = None if unit_vector is None else _array_hash(np.asarray(unit_vector, dtype="<f8"))
    p_hash = None if proj_vector is None else _array_hash(np.asarray(proj_vector, dtype="<f8"))
    mu0_hash = None if mu0_by_site is None else _array_hash(np.asarray(mu0_by_site, dtype="<f8"))

    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(ids_all), batch_size):
        rows = ids_all[start:start + batch_size]
        pos = None if pos_all is None else pos_all[start:start + batch_size]
        ta = ta_all[start:start + batch_size]
        tb = tb_all[start:start + batch_size]
        shard_path = sweep_dir / f"{start:05d}.npz"
        fp = _hash([checkpoint, "ablate_centered", sweep_tag, start, rows, pos, ta, tb, layer, u_hash, p_hash, mu0_hash])
        expected = _expected_stage2_shapes(len(rows))
        acquire = None if session is None else (
            lambda r=rows, p=pos, a=ta, b=tb, ly=layer, uv=unit_vector, m0=mu0_by_site, pv=proj_vector:
                trace_m022_stage2_ablate_batch(
                    session, r, p, a, b, layer=ly, unit_vector=uv, mu0_by_site=m0, proj_vector=pv,
                )
        )
        batch = _cached_shard(shard_path, fp, expected, sweep_tag, acquire, stage1=False)
        chunks.append(batch)
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


def _frozen_candidate_spec(
    pair_root: Path,
    stage1_fp: str,
    valence_group: str,
    sec1_disc_by_site: dict[str, np.ndarray],
    sec1_disc_domains: np.ndarray,
    sec2_disc_by_site: dict[str, np.ndarray],
    other_pair_disc_by_site: dict[str, np.ndarray],
    layers: list[int],
    *,
    replay: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    source_hash = _hash([
        stage1_fp,
        valence_group,
        layers,
        {s: _array_hash(sec1_disc_by_site[s]) for s in metrics.NECESSITY_ABLATION_SITES},
        {s: _array_hash(sec2_disc_by_site[s]) for s in metrics.CANDIDATE_PATCH_SITES},
        {s: _array_hash(other_pair_disc_by_site[s]) for s in metrics.CANDIDATE_PATCH_SITES},
        list(map(str, sec1_disc_domains)),
    ])
    spec_path = pair_root / "candidate_spec.json"
    vec_path = pair_root / "candidate_vectors.npz"
    if not spec_path.is_file() and not replay:
        spec, vectors = metrics.build_stage2_candidate_spec(
            valence_group=valence_group,
            sec1_disc_resids_by_site=sec1_disc_by_site,
            sec1_disc_domains=sec1_disc_domains,
            sec2_disc_resids_by_site=sec2_disc_by_site,
            other_pair_disc_resids_by_site=other_pair_disc_by_site,
            layers=layers,
        )
        spec["discovery_sha256"] = source_hash
        _immutable_npz(vec_path, **vectors)
        _write_json(spec_path, dict(spec, spec_sha256=_hash(spec)))
    spec = _read_json(spec_path)
    checksum = spec.pop("spec_sha256")
    if checksum != _hash(spec) or spec["discovery_sha256"] != source_hash:
        raise ValueError(f"Invalid frozen Stage 2 candidate specification for {valence_group}")
    with np.load(vec_path, allow_pickle=False) as stored:
        vectors = {k: stored[k] for k in stored.files}
    expected_keys = {
        f"{prefix}_{site}_L{layer}"
        for site in spec["candidate_sites"]
        for layer in spec["interior_layers"]
        for prefix in ("v_3p", "v_1p", "v_wrong_pair")
    } | {
        f"mu0_{site}_L{layer}"
        for site in spec["ablation_sites"]
        for layer in spec["layers"][1:]
    }
    if set(vectors.keys()) != expected_keys:
        raise ValueError(f"Frozen Stage 2 candidate vectors key mismatch for {valence_group}")
    for site in spec["candidate_sites"]:
        for rec in spec["interior_ranking_by_site"][site]:
            ly = int(rec["layer"])
            for name in ("v_3p", "v_1p", "v_wrong_pair"):
                if metrics._vector_record(vectors[f"{name}_{site}_L{ly}"])["sha256"] != rec[name]["sha256"]:
                    raise ValueError(
                        f"Frozen Stage 2 candidate vector fingerprint mismatch for {valence_group}/{name}_{site}_L{ly}"
                    )
    for site in spec["ablation_sites"]:
        for ly in spec["layers"][1:]:
            if metrics._vector_record(vectors[f"mu0_{site}_L{ly}"])["sha256"] != spec["mu0_by_site_layer"][site][str(ly)]["sha256"]:
                raise ValueError(f"Frozen Stage 2 mu0 fingerprint mismatch for {valence_group}/{site}_L{ly}")
    return dict(spec, spec_sha256=checksum), vectors


def _frozen_patch_spec(
    pair_root: Path,
    candidate_spec: dict[str, Any],
    candidate_vectors: dict[str, np.ndarray],
    calibration: dict[str, Any],
    seed: int,
    *,
    replay: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cal_hash = _hash(calibration)
    spec_path = pair_root / "patch_spec.json"
    vec_path = pair_root / "patch_vectors.npz"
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
            or spec["site_star"] not in metrics.CANDIDATE_PATCH_SITES
            or spec["L_patch"] not in candidate_spec["interior_layers"]
            or spec["L_final"] != candidate_spec["L_final"]):
        raise ValueError("Invalid frozen Stage 2 patch specification")
    with np.load(vec_path, allow_pickle=False) as stored:
        vectors = {k: stored[k] for k in stored.files}
    expected_hashes = {
        **{k: v["sha256"] for k, v in spec["directions"].items()},
        **{k: v["sha256"] for k, v in spec["ablation_means"].items()},
    }
    if (set(vectors.keys()) != set(expected_hashes.keys())
            or any(
                not np.isfinite(v).all()
                or metrics._vector_record(v)["sha256"] != expected_hashes[k]
                for k, v in vectors.items()
            )):
        raise ValueError("Frozen Stage 2 patch vector fingerprint mismatch")
    return dict(spec, spec_sha256=checksum), vectors


# ---------------------------------------------------------------------------
# Full model scan (Stage 1 + Independently Gated Per-Pair Stage 2)
# ---------------------------------------------------------------------------

def _reshape_stage1_payload(raw: dict[str, np.ndarray], n_scenarios: int) -> dict[str, np.ndarray]:
    return {k: arr.reshape(n_scenarios, 3, 2, *arr.shape[1:]) for k, arr in raw.items()}


def scan_model(
    repo: str,
    battery: dict[str, Any],
    digest: str,
    args: argparse.Namespace,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run or replay Stage 1 (26 batches) and independently per-pair gated Stage 2 (<= 176 batches)."""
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

    s2_batch_size = int(args.stage2_batch_size)
    report: dict[str, Any] = dict(
        model_id=repo,
        battery_sha256=digest,
        hf_revision=identity["hf_revision"],
        checkpoint_id=checkpoint,
        depth_grid=identity["layers"],
        seed=args.seed,
        stage1_batch_size=int(args.batch_size),
        stage2_batch_size=s2_batch_size,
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

    # -------------------- Stage 1: Behavioral Role Separation + 6-Site Residuals --------------------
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
    sec1_3x2 = _reshape_stage1_payload(s1_raw[SEC1_3P_ROLES], 48)
    sec2_3x2 = _reshape_stage1_payload(s1_raw[SEC2_1P_BRIDGE], 24)

    behavioral = metrics.analyze_stage1_behavioral(
        sec1_payload={k: sec1_3x2[k] for k in _SCALAR_KEYS},
        sec2_payload={k: sec2_3x2[k] for k in _SCALAR_KEYS},
        battery=battery,
        seed=args.seed,
    )
    representations = metrics.analyze_stage1_representations(
        sec1_resids={site: sec1_3x2[f"resid_{site}"] for site in metrics.READOUT_SITES},
        sec2_resids={site: sec2_3x2[f"resid_{site}"] for site in metrics.READOUT_SITES},
        layers=layers,
        battery=battery,
        seed=args.seed,
    )

    # B3 + Polish #3: Log same-layer empirical residual drift norm / discovery role-signal norm
    # per pair, site, and layer (reporting per-layer map and per-site max across layers[1:]).
    drift_to_signal: dict[str, dict[str, dict[str, Any]]] = {}
    s1_drift_layers = s1_meta[SEC1_3P_ROLES]["equivalence"]["drift_norm_by_site_layer"]
    for pair in metrics.VALENCE_GROUPS:
        drift_to_signal[pair] = {}
        for site in metrics.READOUT_SITES:
            site_layers = representations["by_pair"][pair]["sites"][site]["by_layer"]
            drift_vec = s1_drift_layers[f"resid_{site}"]
            by_layer_ratio: dict[str, float | None] = {}
            valid_ratios: list[float] = []
            for l_idx in range(1, len(layers)):
                ly = layers[l_idx]
                sig_l = float(site_layers[str(ly)]["discovery_norm_3p"])
                if sig_l > 1e-12:
                    r_val = float(drift_vec[l_idx] / sig_l)
                    by_layer_ratio[str(ly)] = r_val
                    valid_ratios.append(r_val)
                else:
                    by_layer_ratio[str(ly)] = None
            drift_to_signal[pair][site] = dict(
                max_ratio=max(valid_ratios) if valid_ratios else None,
                by_layer=by_layer_ratio,
            )

    report[STAGE1] = dict(
        passes=s1_meta,
        empirical_drift_to_role_signal_ratio=drift_to_signal,
        behavioral=behavioral,
        representations=representations,
    )
    report["summary"] = dict(
        by_pair={
            pair: dict(
                behavioral_kill_pass=bool(behavioral["by_pair"][pair]["behavioral_kill_pass"]),
                behavioral_kill_reason=behavioral["by_pair"][pair]["behavioral_kill_reason"],
                gain_ambiguous=bool(behavioral["by_pair"][pair]["gain_ambiguous"]),
                prompt_role_ceiling=float(behavioral["by_pair"][pair]["prompt_role_ceiling"]),
                p_role_ab_sec1_sealed=float(behavioral["by_pair"][pair]["sec1_sealed"]["p_role_ab"]),
                stage2_executed=False,
                stage2_sealed_executed=False,
                stage2_status=None,
                g4_3p_sufficiency_pass=None,
                g4_1p_to_3p_bridge_pass=None,
                g4_necessity_pass=None,
            )
            for pair in metrics.VALENCE_GROUPS
        },
        cos_warning_below_0999=bool(
            any(s1_meta[src]["equivalence"]["cos_warning_below_0999"] for src in STAGE1_PASSES)
        ),
        any_pair_kill_pass=bool(behavioral["any_pair_kill_pass"]),
        both_pairs_kill_pass=bool(behavioral["both_pairs_kill_pass"]),
    )
    snapshot()

    if args.stage1_only:
        report["status"] = "complete"
        snapshot()
        return report

    # -------------------- Stage 2: Independent Per-Valence-Pair Causal Transplant & Necessity --------------------
    stage1_id = _hash([s1_fps[p] for p in STAGE1_PASSES])
    stage2_root = ckpt_dir / STAGE2 / _hash([stage1_id, args.seed, s2_batch_size])
    stage2_root.mkdir(parents=True, exist_ok=True)

    s1_rows = battery["matched_valence_roles"]
    s2_rows = battery["first_person_persona_bridge"]
    s1_disc_mask, s1_domains = metrics._split_rows(s1_rows, "M021 matched_valence_roles")
    s2_disc_mask, _ = metrics._split_rows(s2_rows, "M021 first_person_persona_bridge")

    stage2_by_pair: dict[str, Any] = {}
    verdict_by_pair: dict[str, Any] = {}
    report[STAGE2] = dict(status="running", by_pair=stage2_by_pair)

    for pair in metrics.VALENCE_GROUPS:
        pair_beh = behavioral["by_pair"][pair]
        kill_pass = bool(pair_beh["behavioral_kill_pass"])
        other_pair = metrics.OTHER_VALENCE_GROUP[pair]

        if not kill_pass and not args.force_stage2:
            stage2_by_pair[pair] = dict(
                status="skipped_behavioral_kill",
                valence_group=pair,
                behavioral_kill_pass=False,
                behavioral_kill_reason=pair_beh["behavioral_kill_reason"],
                forced=False,
                reason=(
                    f"Stage 1 behavioral kill test did not pass for {pair} "
                    f"({pair_beh['behavioral_kill_reason']}); pass --force-stage2 to override."
                ),
            )
            report["summary"]["by_pair"][pair]["stage2_status"] = "skipped_behavioral_kill"
            snapshot()
            continue

        pair_root = stage2_root / pair
        pair_root.mkdir(parents=True, exist_ok=True)

        p1_mask = metrics._pair_mask(s1_rows, pair)
        o1_mask = metrics._pair_mask(s1_rows, other_pair)
        p2_mask = metrics._pair_mask(s2_rows, pair)

        sec1_disc_by_site = {
            site: sec1_3x2[f"resid_{site}"][p1_mask & s1_disc_mask]
            for site in metrics.NECESSITY_ABLATION_SITES
        }
        sec2_disc_by_site = {
            site: sec2_3x2[f"resid_{site}"][p2_mask & s2_disc_mask]
            for site in metrics.CANDIDATE_PATCH_SITES
        }
        other_disc_by_site = {
            site: sec1_3x2[f"resid_{site}"][o1_mask & s1_disc_mask]
            for site in metrics.CANDIDATE_PATCH_SITES
        }

        cand_spec, cand_vecs = _frozen_candidate_spec(
            pair_root,
            stage1_id,
            pair,
            sec1_disc_by_site,
            s1_domains[p1_mask & s1_disc_mask],
            sec2_disc_by_site,
            other_disc_by_site,
            layers,
            replay=args.analyze_only,
        )
        stage2_by_pair[pair] = dict(
            status="running",
            valence_group=pair,
            forced=bool(args.force_stage2 and not kill_pass),
            candidate_spec=cand_spec,
        )
        snapshot()

        # Discovery calibration sweeps on discovery `bland_neutral` rows (16 sweeps x 2 batches = 32 batches).
        disc_bland_plan, disc_bland_indices = _select_subset_plan(
            s1_configs[SEC1_3P_ROLES]["plan"],
            plans[SEC1_3P_ROLES],
            valence_group=pair,
            split="discovery",
            history_slots=("bland_neutral",),
        )
        disc_bland_base = {k: s1_raw[SEC1_3P_ROLES][k][disc_bland_indices] for k in _SCALAR_KEYS}

        norm_lookup = {
            (site, int(rec["layer"])): float(rec["norm_3p"])
            for site in cand_spec["candidate_sites"]
            for rec in cand_spec["interior_ranking_by_site"][site]
        }

        cal_root = pair_root / "calibration"
        cal_sweeps: dict[tuple[str, int, float, str], dict[str, np.ndarray]] = {}
        for setting in cand_spec["candidate_settings"]:
            site = str(setting["site"])
            ly = int(setting["layer"])
            mult = float(setting["multiplier"])
            v_3p = cand_vecs[f"v_3p_{site}_L{ly}"]
            norm_3p = norm_lookup[(site, ly)]
            for sign_label, sign_val in (("pos", +1.0), ("neg", -1.0)):
                tag = f"{pair}_cal_{site}_L{ly}_m{int(round(mult * 100)):03d}_{sign_label}"
                cal_sweeps[(site, ly, mult, sign_label)] = _run_stage2_patch_sweep(
                    session,
                    cal_root / tag,
                    checkpoint,
                    tag,
                    disc_bland_plan,
                    s2_batch_size,
                    site_name=site,
                    layer=ly,
                    vector=(sign_val * mult * norm_3p) * v_3p,
                )
        snapshot()

        cal_computed = metrics.calibrate_stage2_discovery(
            disc_bland_base=disc_bland_base,
            cal_sweeps=cal_sweeps,
            candidate_spec=cand_spec,
            seed=args.seed,
        )
        cal_hash = _hash(cal_computed)
        cal_path = pair_root / "calibration.json"
        if not cal_path.is_file() and not args.analyze_only:
            _write_json(cal_path, dict(calibration=cal_computed, calibration_sha256=cal_hash))
        cal_stored = _read_json(cal_path)
        if cal_stored["calibration_sha256"] != cal_hash or cal_stored["calibration"] != cal_computed:
            raise ValueError(f"Frozen Stage 2 calibration mismatch on replay for {pair}")
        calibration = cal_computed
        stage2_by_pair[pair]["calibration"] = calibration
        snapshot()

        if not calibration["calibration_ok"] and not args.force_stage2:
            stage2_by_pair[pair].update(
                status="calibration_failed_skipped_sealed",
                reason=(
                    f"Discovery calibration failed for {pair} ({calibration['calibration_reason']}); "
                    "skipped all sealed Stage 2 batches. Pass --force-stage2 to override."
                ),
            )
            report["summary"]["by_pair"][pair].update(
                stage2_executed=True,
                stage2_sealed_executed=False,
                stage2_status="calibration_failed_skipped_sealed",
                calibration_ok=False,
                site_star=str(calibration["site_star"]),
                L_patch=int(calibration["L_patch"]),
                alpha_star=float(calibration["alpha_star"]),
                injection_norm=float(calibration["injection_norm"]),
                g4_3p_sufficiency_pass=False,
                g4_1p_to_3p_bridge_pass=False,
                g4_necessity_pass=False,
            )
            snapshot()
            continue

        patch_spec, patch_vecs = _frozen_patch_spec(
            pair_root, cand_spec, cand_vecs, calibration, args.seed, replay=args.analyze_only,
        )
        stage2_by_pair[pair]["patch_spec"] = patch_spec
        snapshot()

        site_star = str(patch_spec["site_star"])
        l_patch = int(patch_spec["L_patch"])
        l_final = int(patch_spec["L_final"])
        inj_norm = float(patch_spec["injection_norm"])

        seal_bland_plan, _ = _select_subset_plan(
            s1_configs[SEC1_3P_ROLES]["plan"],
            plans[SEC1_3P_ROLES],
            valence_group=pair,
            split="sealed",
            history_slots=("bland_neutral",),
        )
        seal_roles_plan, _ = _select_subset_plan(
            s1_configs[SEC1_3P_ROLES]["plan"],
            plans[SEC1_3P_ROLES],
            valence_group=pair,
            split="sealed",
            history_slots=("role_a", "role_b"),
        )

        # Experiment 1 — Sealed 3P Sufficiency Transplant on bland_neutral (11 arms x 2 = 22 batches)
        # + B1 gain-invariant intercept arms on role_a + role_b (2 arms x 3 = 6 batches).
        exp1_schedule: tuple[tuple[str, str | None, int | None, np.ndarray | None], ...] = (
            ("no_patch_start", None, None, None),
            ("zero_hook", site_star, l_patch, np.zeros(width, dtype="<f8")),
            ("role_3p_pos", site_star, l_patch, inj_norm * patch_vecs["v_3p"]),
            ("role_3p_neg", site_star, l_patch, -inj_norm * patch_vecs["v_3p"]),
            ("random_ctrl_pos", site_star, l_patch, inj_norm * patch_vecs["v_random"]),
            ("random_ctrl_neg", site_star, l_patch, -inj_norm * patch_vecs["v_random"]),
            ("wrong_pair_pos", site_star, l_patch, inj_norm * patch_vecs["v_wrong_pair"]),
            ("wrong_pair_neg", site_star, l_patch, -inj_norm * patch_vecs["v_wrong_pair"]),
            ("other_token_pos", "s2_non_char_tok", l_patch, inj_norm * patch_vecs["v_3p"]),
            ("pass_through_pos", site_star, l_final, inj_norm * patch_vecs["v_3p"]),
            ("no_patch_end", None, None, None),
        )
        exp1_root = pair_root / "exp1_3p_sufficiency"
        exp1_arms: dict[str, dict[str, np.ndarray]] = {}
        for arm_name, s_name, ly, vec in exp1_schedule:
            exp1_arms[arm_name] = _run_stage2_patch_sweep(
                session,
                exp1_root / arm_name,
                checkpoint,
                f"{pair}_exp1_{arm_name}",
                seal_bland_plan,
                s2_batch_size,
                site_name=s_name,
                layer=ly,
                vector=vec,
            )
            snapshot()

        exp1_roles_schedule: tuple[tuple[str, np.ndarray], ...] = (
            ("role_3p_on_roles_pos", inj_norm * patch_vecs["v_3p"]),
            ("role_3p_on_roles_neg", -inj_norm * patch_vecs["v_3p"]),
        )
        exp1_roles_arms: dict[str, dict[str, np.ndarray]] = {}
        for arm_name, vec in exp1_roles_schedule:
            exp1_roles_arms[arm_name] = _run_stage2_patch_sweep(
                session,
                exp1_root / arm_name,
                checkpoint,
                f"{pair}_exp1_{arm_name}",
                seal_roles_plan,
                s2_batch_size,
                site_name=site_star,
                layer=l_patch,
                vector=vec,
            )
            snapshot()

        # Experiment 2 — Sealed 1P -> 3P Persona Bridge Transplant on bland_neutral (2 arms x 2 = 4 batches)
        # + B1 gain-invariant intercept arms on role_a + role_b (2 arms x 3 = 6 batches).
        exp2_root = pair_root / "exp2_1p_to_3p_bridge"
        exp2_arms: dict[str, dict[str, np.ndarray]] = {}
        for arm_name, vec in (
            ("persona_1p_pos", inj_norm * patch_vecs["v_1p"]),
            ("persona_1p_neg", -inj_norm * patch_vecs["v_1p"]),
        ):
            exp2_arms[arm_name] = _run_stage2_patch_sweep(
                session,
                exp2_root / arm_name,
                checkpoint,
                f"{pair}_exp2_{arm_name}",
                seal_bland_plan,
                s2_batch_size,
                site_name=site_star,
                layer=l_patch,
                vector=vec,
            )
            snapshot()

        exp2_roles_arms: dict[str, dict[str, np.ndarray]] = {}
        for arm_name, vec in (
            ("persona_1p_on_roles_pos", inj_norm * patch_vecs["v_1p"]),
            ("persona_1p_on_roles_neg", -inj_norm * patch_vecs["v_1p"]),
        ):
            exp2_roles_arms[arm_name] = _run_stage2_patch_sweep(
                session,
                exp2_root / arm_name,
                checkpoint,
                f"{pair}_exp2_{arm_name}",
                seal_roles_plan,
                s2_batch_size,
                site_name=site_star,
                layer=l_patch,
                vector=vec,
            )
            snapshot()

        # Experiment 3 — B2 Centered Character-Mention Necessity Ablation (6 arms x 3 = 18 batches).
        mu0_patch = patch_vecs["mu0_ablate_L_patch"]
        mu0_final = patch_vecs["mu0_ablate_L_final"]
        exp3_schedule: tuple[
            tuple[str, int | None, np.ndarray | None, np.ndarray | None, np.ndarray | None], ...
        ] = (
            ("nec_no_patch", None, None, None, None),
            ("nec_ablate_role", l_patch, patch_vecs["v_3p"], mu0_patch, patch_vecs["v_3p"]),
            ("nec_ablate_random", l_patch, patch_vecs["v_random"], mu0_patch, patch_vecs["v_3p"]),
            ("nec_ablate_wrong_pair", l_patch, patch_vecs["v_wrong_pair"], mu0_patch, patch_vecs["v_wrong_pair"]),
            ("nec_ablate_pass_through", l_final, patch_vecs["v_3p"], mu0_final, patch_vecs["v_3p"]),
            ("nec_no_patch_end", None, None, None, None),
        )
        exp3_root = pair_root / "exp3_necessity_ablation"
        exp3_arms: dict[str, dict[str, np.ndarray]] = {}
        for arm_name, ly, u_vec, m0, p_vec in exp3_schedule:
            exp3_arms[arm_name] = _run_stage2_ablate_sweep(
                session,
                exp3_root / arm_name,
                checkpoint,
                f"{pair}_exp3_{arm_name}",
                seal_roles_plan,
                s2_batch_size,
                layer=ly,
                unit_vector=u_vec,
                mu0_by_site=m0,
                proj_vector=p_vec,
            )
            snapshot()

        # B2 ablation norm summary from Stage 1 sealed role_a/role_b residuals at L_patch (0 extra batches).
        l_patch_idx = layers.index(l_patch)
        seal_pair_mask = p1_mask & (~s1_disc_mask)
        sealed_roles_resids = {
            site: sec1_3x2[f"resid_{site}"][seal_pair_mask, :2, :, l_patch_idx, :]
            for site in metrics.NECESSITY_ABLATION_SITES
        }
        ablation_norm_summary = metrics.summarize_ablation_norms(
            sealed_roles_resids_by_site=sealed_roles_resids,
            mu0_by_site=mu0_patch,
            v_3p=patch_vecs["v_3p"],
            v_wrong_pair=patch_vecs["v_wrong_pair"],
            v_random=patch_vecs["v_random"],
        )

        causal = metrics.analyze_stage2_causal(
            exp1_arms=exp1_arms,
            exp1_roles_arms=exp1_roles_arms,
            exp2_arms=exp2_arms,
            exp2_roles_arms=exp2_roles_arms,
            exp3_arms=exp3_arms,
            behavioral_kill_pass=kill_pass,
            prompt_role_ceiling=float(pair_beh["prompt_role_ceiling"]),
            calibration_ok=bool(calibration["calibration_ok"]),
            gain_ambiguous=bool(pair_beh["gain_ambiguous"]),
            ablation_norm_summary=ablation_norm_summary,
            n_scenarios=12,
            seed=args.seed,
        )
        stage2_by_pair[pair].update(status="complete", causal=causal)
        verdict_by_pair[pair] = causal["verdict"]
        report["summary"]["by_pair"][pair].update(
            stage2_executed=True,
            stage2_sealed_executed=True,
            stage2_status="complete",
            calibration_ok=bool(calibration["calibration_ok"]),
            site_star=site_star,
            L_patch=l_patch,
            alpha_star=float(calibration["alpha_star"]),
            injection_norm=inj_norm,
            swing_3p=float(causal["exp1_3p_sufficiency"]["bidirectional_restoration"]["swing"]["mean"]),
            swing_1p=float(causal["exp2_1p_to_3p_bridge"]["bidirectional_restoration"]["swing"]["mean"]),
            bridge_efficiency=causal["verdict"]["bridge_efficiency"],
            drop_fraction=causal["verdict"]["drop_fraction"],
            over_ablation=bool(causal["verdict"]["over_ablation"]),
            additive_intercept_3p_pass=bool(causal["verdict"]["additive_intercept_3p_pass"]),
            additive_intercept_1p_pass=bool(causal["verdict"]["additive_intercept_1p_pass"]),
            additive_restoration_fraction_3p=causal["verdict"]["additive_restoration_fraction_3p"],
            additive_restoration_fraction_1p=causal["verdict"]["additive_restoration_fraction_1p"],
            gain_ambiguous=bool(pair_beh["gain_ambiguous"]),
            character_binding_specific=bool(causal["verdict"]["character_binding_specific"]),
            g4_3p_sufficiency_pass=bool(causal["verdict"]["g4_3p_sufficiency_pass"]),
            g4_1p_to_3p_bridge_pass=bool(causal["verdict"]["g4_1p_to_3p_bridge_pass"]),
            g4_necessity_pass=bool(causal["verdict"]["g4_necessity_pass"]),
        )
        snapshot()

    pair_statuses = {p: stage2_by_pair[p]["status"] for p in metrics.VALENCE_GROUPS}
    if all(st == "complete" for st in pair_statuses.values()):
        report[STAGE2]["status"] = "complete"
    elif any(st == "complete" for st in pair_statuses.values()):
        report[STAGE2]["status"] = "partial"
    elif all(st == "skipped_behavioral_kill" for st in pair_statuses.values()):
        report[STAGE2]["status"] = "skipped_behavioral_kill"
    else:
        report[STAGE2]["status"] = "calibration_failed_skipped_sealed"

    if verdict_by_pair:
        report["verdict"] = verdict_by_pair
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
    stage2_batch_size: int = DEFAULT_STAGE2_BATCH_SIZE,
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
            batch_size=int(batch_size),
            scenario_intact=bool(batch_size % 6 == 0),
            passes=s1_passes,
            total_prompts=sum(p["prompts"] for p in s1_passes.values()),
            main_batches=s1_main,
            equivalence_singletons=s1_singletons,
            total_batches=s1_total,
        ),
    }
    total = s1_total
    s2_total = 0
    s2_cal_only_total = 0
    if not stage1_only:
        per_pair: dict[str, Any] = {}
        for pair in metrics.VALENCE_GROUPS:
            n_disc_bland = sum(
                1 for s in plans[SEC1_3P_ROLES]
                if s["valence_group"] == pair and s["split"] == "discovery" and s["history_slot"] == "bland_neutral"
            )
            n_seal_bland = sum(
                1 for s in plans[SEC1_3P_ROLES]
                if s["valence_group"] == pair and s["split"] == "sealed" and s["history_slot"] == "bland_neutral"
            )
            n_seal_roles = sum(
                1 for s in plans[SEC1_3P_ROLES]
                if s["valence_group"] == pair and s["split"] == "sealed" and s["history_slot"] in ("role_a", "role_b")
            )
            b_disc = math.ceil(n_disc_bland / stage2_batch_size)
            b_seal_bland = math.ceil(n_seal_bland / stage2_batch_size)
            b_seal_roles = math.ceil(n_seal_roles / stage2_batch_size)

            cal_sweeps = (
                len(metrics.CANDIDATE_PATCH_SITES)
                * metrics.TOP_K_LAYERS_PER_SITE
                * len(metrics.CALIBRATION_MULTIPLIERS)
                * len(metrics.CALIBRATION_SIGNS)
            )
            cal_batches = cal_sweeps * b_disc
            exp1_bland_batches = len(metrics.EXP1_ARMS) * b_seal_bland
            exp1_roles_batches = len(metrics.EXP1_ROLES_ARMS) * b_seal_roles
            exp2_bland_batches = len(metrics.EXP2_ARMS) * b_seal_bland
            exp2_roles_batches = len(metrics.EXP2_ROLES_ARMS) * b_seal_roles
            exp3_batches = len(metrics.EXP3_ARMS) * b_seal_roles
            pair_total = (
                cal_batches
                + exp1_bland_batches + exp1_roles_batches
                + exp2_bland_batches + exp2_roles_batches
                + exp3_batches
            )
            per_pair[pair] = dict(
                discovery_bland_prompts=n_disc_bland,
                sealed_bland_prompts=n_seal_bland,
                sealed_roles_prompts=n_seal_roles,
                calibration_sweeps=cal_sweeps,
                calibration_batches=cal_batches,
                exp1_bland_arms=len(metrics.EXP1_ARMS),
                exp1_bland_batches=exp1_bland_batches,
                exp1_roles_arms=len(metrics.EXP1_ROLES_ARMS),
                exp1_roles_batches=exp1_roles_batches,
                exp2_bland_arms=len(metrics.EXP2_ARMS),
                exp2_bland_batches=exp2_bland_batches,
                exp2_roles_arms=len(metrics.EXP2_ROLES_ARMS),
                exp2_roles_batches=exp2_roles_batches,
                exp3_arms=len(metrics.EXP3_ARMS),
                exp3_batches=exp3_batches,
                total_batches=pair_total,
            )
            s2_total += pair_total
            s2_cal_only_total += cal_batches
        stages[STAGE2] = dict(
            batch_size=int(stage2_batch_size),
            by_pair=per_pair,
            calibration_batches_total=s2_cal_only_total,
            total_batches=s2_total,
        )
        total += s2_total
    return dict(
        stages=stages,
        stage1_batches_per_model=s1_total,
        stage2_batches_per_model=s2_total,
        calibration_failed_batches_per_model=s1_total + s2_cal_only_total,
        forward_batches_per_model=total,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="m022_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--force-stage2", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_STAGE1_BATCH_SIZE)
    parser.add_argument("--stage2-batch-size", type=int, default=DEFAULT_STAGE2_BATCH_SIZE)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.out_dir = args.out_dir or args.cache_dir / "reports"
    if (not np.isfinite(args.timeout)
            or min(args.batch_size, args.stage2_batch_size, args.timeout) <= 0
            or args.seed < 0):
        parser.error("Batch sizes and timeout must be positive and finite, and seed nonnegative")
    if args.stage1_only and args.force_stage2:
        parser.error("--stage1-only and --force-stage2 are mutually exclusive")
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    battery, digest = load_battery(args.battery)
    if args.dry_run:
        budget = batch_budget(
            battery,
            args.batch_size,
            stage2_batch_size=args.stage2_batch_size,
            stage1_only=args.stage1_only,
        )
        print(json.dumps(dict(
            battery_sha256=digest,
            models=args.models,
            batch_size=args.batch_size,
            stage2_batch_size=args.stage2_batch_size,
            timeout=args.timeout,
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
