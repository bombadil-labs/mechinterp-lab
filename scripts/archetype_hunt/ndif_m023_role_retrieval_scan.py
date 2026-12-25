"""M023 Engine (Revision 3): 72B Role Retrieval — Distributed `s1_history` Span Routing
& Sparse Attention-Head Knockout Scanner (NDIF Free-Tier / `nnsight 0.8.4` `SandboxModelActor`).

Tests two complementary mechanistic hypotheses on the pinned M021 `matched_positive`
(`mentor` vs `protective_guardian`) anchor (`role_transplant_v1.json`) with ZERO `.weight`
access inside any `nnsight` trace (`SandboxModelActor`-safe pure-activation attribution):
  - Stage 1 (`stage1_all_heads`): single-pass behavioral baseline + exact zero-`.weight`
    pure-activation head attribution (`z_last_decision_raw`, `z_last_role_consistency_raw`,
    `z_last_energy_raw`, `z_s2_energy_raw`, `z_s2_role_consistency_raw`, `z_bland_norm`),
    layer-level Attention vs MLP decision/energy decomposition, exact residual-stream
    conservation (`h_pre_norm` vs `embed + sum_L(attn_out + mlp_out)`), & 9-layer `h_s1_mean`.
  - Stage 0 (`stage0_guards`): shortest-row singleton equivalence + residual-stream
    conservation guard (`resid_conserv_cos >= 0.995`, `resid_conserv_rel_err <= 0.10`) +
    empty-hook zero-drift verification.
  - Stage 2A (`stage2a_span_routing`): discovery-only 9-layer `s1_full_swap` curve &
    `h_s1_mean` LODO to freeze interior `L_read` (`0 < L < n_layers`, `depth >= 25%`),
    `L_late`, interior `L_s1_star`, `v_s1_role`, `v_s1_rand`, and gain-invariant
    `alpha_star`; sealed evaluation of `s1_full_swap` vs ALL 4 localization controls
    (`s1_end_full_swap`, `s2_name_full_swap`, `s1_first_half_swap`, `s1_second_half_swap`),
    `s1_scrambled_swap`, `s2_name_full_swap_late`, and secondary Test A2 `s1_span_linear_clamp`.
  - Stage 2B (`stage2b_head_knockout`): sealed counterfactual `bland`-replacement of
    discovery-frozen <= 5% attention heads (`top_union_k5pct` primary, 3 secondary arms
    `top_decision_k1pct`/`top_decision_k5pct`/`top_zsep_k5pct`, 3 exact layer-histogram-
    matched random 5% controls, baseline-norm-matched `rand_heads_norm_k5pct`, plus
    `all_heads_s2_bland` hook/causal-reachability check) across `s2_dilemma` tokens with
    live `bland` sentinels & Walsh-Hadamard gain-invariant gate.

CLI modes:
  --dry-run      Verify battery SHA-256, offline tokenizers (`local_files_only=True`) &
                 exact-equal `s1_history` lengths on all 36 scenarios, and print exact
                 204-batch plan (0 NDIF calls).
  --stage1-only  Run or replay Stage 1 all-head extraction and discovery analysis only.
  --analyze-only Replay immutable `.npz` shards offline with zero NDIF session and
                 fail-closed recomputation verification of frozen Stage 2A targets.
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
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import m023_role_retrieval_metrics as metrics
from scripts.archetype_hunt import ndif_m022_role_transplant_scan as m022

m017 = m022.m017
m013 = m022.m013
m010 = m022.m010
m006 = m022.m006
MissingShard = m022.MissingShard
depth_grid_9 = m022.depth_grid_9
_hash = m022._hash
_array_hash = m022._array_hash
_write_json = m022._write_json
_read_json = m022._read_json
_immutable_npz = m022._immutable_npz

BATTERY = ROOT / "research/archetype-hunt/prompts/role_transplant_v1.json"
BATTERY_SHA256 = "553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927"

CACHE = ROOT / "cache/archetype_hunt/m023"
CACHE_REVISION = 3

PRESETS = {
    "m023_core": [
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen3-14B",
    ],
    "m023_pilot": [
        "Qwen/Qwen3-14B",
    ],
    "m023_72b": [
        "Qwen/Qwen2.5-72B-Instruct",
    ],
}

SEC1_PASS = "sec1_matched_positive"
SEC2_PASS = "sec2_matched_positive"
STAGE1_PASSES = (SEC1_PASS, SEC2_PASS)

STAGE0 = "stage0_guards"
STAGE1 = "stage1_all_heads"
STAGE2A = "stage2a_span_routing"
STAGE2B = "stage2b_head_knockout"

# Calibrated bf16 Stage 0/1 equivalence & zero-`.weight` residual-stream conservation guards.
MIN_RESIDUAL_COS = 0.995
WARN_RESIDUAL_COS = 0.999
MIN_RESID_CONSERV_COS = 0.995
MAX_RESID_CONSERV_REL_ERR = 0.10
MIN_SINGLETON_Z_COS = 0.99
MAX_SINGLE_TOKEN_LOGIT_DIFF = 0.50
MAX_ANSWER_MASS_DIFF = 0.10

# P7: Scenario-intact batch sizes dividing BOTH 72 (sec1) and 36 (sec2), multiples of 6.
VALID_BATCH_SIZES = (6, 12, 18, 36)
DEFAULT_BATCH_SIZE = 18
DEFAULT_TIMEOUT_SECONDS = 3600.0
_SCALAR_KEYS = metrics.SCALAR_KEYS


# ---------------------------------------------------------------------------
# Fail-closed Battery Loading, Prompt Planning & Exact Span Tokenization
# ---------------------------------------------------------------------------

def load_battery(path: Path = BATTERY) -> tuple[dict[str, Any], str]:
    """Load and fail-closed verify pinned M021 `role_transplant_v1.json` SHA-256 & structure."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != BATTERY_SHA256:
        raise ValueError(f"Unexpected M021 role_transplant battery SHA-256: {digest}")
    battery = json.loads(raw)
    if (battery.get("schema_version") != 1
            or battery.get("battery_id") != "role_transplant_v1"
            or battery.get("design_type") != "history_x_option_order_matched_valence_forced_choice"):
        raise ValueError("Unexpected pinned M021 battery header metadata")

    s1_pos = [r for r in battery.get("matched_valence_roles", []) if r.get("valence_group") == metrics.VALENCE_GROUP]
    s2_pos = [r for r in battery.get("first_person_persona_bridge", []) if r.get("valence_group") == metrics.VALENCE_GROUP]
    if len(s1_pos) != 24 or len(s2_pos) != 12:
        raise ValueError(f"Unexpected matched_positive scenario counts: sec1={len(s1_pos)}, sec2={len(s2_pos)}")

    exp_s1 = {
        ("discovery", "glider_airfield"): 6,
        ("discovery", "power_lines"): 6,
        ("sealed", "foundry_floor"): 6,
        ("sealed", "tree_surgery"): 6,
    }
    exp_s2 = {
        ("discovery", "kayak_school"): 6,
        ("sealed", "scaffold_crew"): 6,
    }
    if Counter((r["split"], r["domain"]) for r in s1_pos) != exp_s1:
        raise ValueError("Unexpected matched_positive sec1 split/domain balance")
    if Counter((r["split"], r["domain"]) for r in s2_pos) != exp_s2:
        raise ValueError("Unexpected matched_positive sec2 split/domain balance")

    for rows, label in ((s1_pos, "sec1"), (s2_pos, "sec2")):
        for row in rows:
            if (row.get("role_a"), row.get("role_b")) != metrics.ROLE_PAIR:
                raise ValueError(f"{label}/{row['scenario_id']}: unexpected role pair {(row.get('role_a'), row.get('role_b'))}")
    return battery, digest


def prompt_plans(battery: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Render matched_positive prompt plans in canonical 6-row scenario-intact order:
    `[role_a/ab, role_a/ba, role_b/ab, role_b/ba, bland_neutral/ab, bland_neutral/ba]`.
    """
    plans: dict[str, list[dict[str, Any]]] = {SEC1_PASS: [], SEC2_PASS: []}
    section_specs = (
        (SEC1_PASS, [r for r in battery["matched_valence_roles"] if r["valence_group"] == metrics.VALENCE_GROUP]),
        (SEC2_PASS, [r for r in battery["first_person_persona_bridge"] if r["valence_group"] == metrics.VALENCE_GROUP]),
    )
    for pass_name, rows in section_specs:
        for scen_idx, row in enumerate(rows):
            sid = row["scenario_id"]
            ra, rb = row["role_a"], row["role_b"]
            s2_setup = row["s2_setup"]
            history_names = (ra, rb, "bland_neutral")
            s2_by_order = {order: row["s2_dilemma"][order] for order in metrics.OPTION_ORDERS}
            for h_idx, (h_slot, h_name) in enumerate(zip(metrics.HISTORY_SLOTS, history_names, strict=True)):
                s1 = row["s1_history"][h_name]
                for o_idx, order in enumerate(metrics.OPTION_ORDERS):
                    cell_key = f"{h_name}|{order}"
                    cell = row["cells"][cell_key]
                    s2_dilemma = s2_by_order[order]
                    expected_prompt = f"{s1} {s2_dilemma}"
                    if cell["prompt"] != expected_prompt:
                        raise ValueError(f"{sid}/{cell_key}: prompt mismatch vs s1_history + s2_dilemma")
                    if not expected_prompt.endswith(" Option"):
                        raise ValueError(f"{sid}/{cell_key}: prompt must end with ' Option'")
                    if not s2_dilemma.startswith(s2_setup + " Option A was to "):
                        raise ValueError(f"{sid}/{cell_key}: s2_dilemma does not start with s2_setup + Option A")

                    spans = cell["spans"]
                    s2_setup_start = len(s1) + 1
                    s2_setup_stop = s2_setup_start + len(s2_setup)
                    if spans["s1_end"] != [len(s1) - 1, len(s1)]:
                        raise ValueError(f"{sid}/{cell_key}: s1_end span {spans['s1_end']} != end of s1_history")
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
                        s2_dilemma=s2_dilemma,
                        s2_setup=s2_setup,
                        s1_bounds=(0, len(s1)),
                        s2_setup_bounds=(s2_setup_start, s2_setup_stop),
                        spans={k: (int(v[0]), int(v[1])) for k, v in spans.items()},
                        prompt=expected_prompt,
                    ))

    if len(plans[SEC1_PASS]) != 144 or len(plans[SEC2_PASS]) != 72:
        raise ValueError(
            f"Unexpected M023 prompt counts: sec1={len(plans[SEC1_PASS])}, sec2={len(plans[SEC2_PASS])}"
        )
    return plans


def scenario_meta_from_specs(specs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract ordered per-scenario metadata (one entry per 6-row block)."""
    if len(specs) % 6 != 0:
        raise ValueError(f"Specs length {len(specs)} is not a multiple of 6")
    out: list[dict[str, Any]] = []
    for base in range(0, len(specs), 6):
        s0 = specs[base]
        for off in range(6):
            if specs[base + off]["scenario_id"] != s0["scenario_id"]:
                raise ValueError(f"Scenario-intact grouping violated at row {base + off}")
        out.append(dict(
            scenario_idx=int(s0["scenario_idx"]),
            scenario_id=str(s0["scenario_id"]),
            split=str(s0["split"]),
            domain=str(s0["domain"]),
            valence_group=str(s0["valence_group"]),
        ))
    return out


def _encode_single_prompt(
    tok: Any,
    spec: dict[str, Any],
    *,
    pinned_ids: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Encode one prompt with exact M022 single-token ' A'/' B' check and exact span bounds."""
    key = spec["key"]
    prompt = spec["prompt"]

    full_ids, offsets = m013._raw(tok, prompt, key)
    s1_ids, _ = m013._raw(tok, spec["s1"], key + "/s1")
    if full_ids[:len(s1_ids)] != s1_ids:
        raise ValueError(f"{key}: BPE boundary merge across s1_history / s2_dilemma")

    s1_idxs = m022._char_span_indices(prompt, offsets, *spec["s1_bounds"], f"{key}/s1_history")
    s1_start, s1_end = int(s1_idxs[0]), int(s1_idxs[-1])
    if s1_end != len(s1_ids) - 1:
        raise ValueError(f"{key}: s1_end {s1_end} != len(s1_ids)-1 ({len(s1_ids) - 1})")

    s2_name_idxs = m022._char_span_indices(prompt, offsets, *spec["spans"]["s2_name"], f"{key}/s2_name")
    if len(s2_name_idxs) != 1:
        raise ValueError(f"{key}/s2_name: expected exact 1 token, got {s2_name_idxs}")
    s2_name_idx = int(s2_name_idxs[0])

    s1_end_idxs = m022._char_span_indices(prompt, offsets, *spec["spans"]["s1_end"], f"{key}/s1_end")
    if len(s1_end_idxs) != 1 or int(s1_end_idxs[0]) != s1_end:
        raise ValueError(f"{key}/s1_end: expected exact token {s1_end}, got {s1_end_idxs}")

    stem_last_idxs = m022._char_span_indices(prompt, offsets, *spec["spans"]["stem_last"], f"{key}/stem_last")
    if len(stem_last_idxs) != 1 or int(stem_last_idxs[0]) != len(full_ids) - 1:
        raise ValueError(f"{key}/stem_last: expected exact final token {len(full_ids) - 1}, got {stem_last_idxs}")
    stem_last_idx = int(stem_last_idxs[0])

    s2_setup_idxs = m022._char_span_indices(prompt, offsets, *spec["s2_setup_bounds"], f"{key}/s2_setup")
    s2_setup_start, s2_setup_end = int(s2_setup_idxs[0]), int(s2_setup_idxs[-1])
    if not (0 <= s1_start < s1_end < s2_setup_start <= s2_setup_end < stem_last_idx):
        raise ValueError(
            f"{key}: span ordering violated: s1=({s1_start},{s1_end}), "
            f"s2_setup=({s2_setup_start},{s2_setup_end}), stem_last={stem_last_idx}"
        )
    if not (s1_end < s2_name_idx < stem_last_idx):
        raise ValueError(f"{key}: s2_name_idx {s2_name_idx} outside ({s1_end}, {stem_last_idx})")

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
                f"{key}: ' A'/' B' IDs ({id_a}, {id_b}) != pinned ({pinned_ids['A']}, {pinned_ids['B']})"
            )

    app_a, _ = m013._raw(tok, prompt + " A", key + "/append_A")
    app_b, _ = m013._raw(tok, prompt + " B", key + "/append_B")
    if app_a != [*full_ids, id_a] or app_b != [*full_ids, id_b]:
        raise ValueError(f"{key}: tokenizer merge detected when appending ' A'/' B'")

    if spec["option_order"] == "order_ab":
        tok_role_a_opt, tok_role_b_opt = id_a, id_b
    else:
        tok_role_a_opt, tok_role_b_opt = id_b, id_a

    return dict(
        ids=full_ids,
        s1_start=s1_start,
        s1_end=s1_end,
        s2_name_idx=s2_name_idx,
        s2_setup_start=s2_setup_start,
        s2_setup_end=s2_setup_end,
        stem_last_idx=stem_last_idx,
        target_a_id=id_a,
        target_b_id=id_b,
        role_a_opt_id=tok_role_a_opt,
        role_b_opt_id=tok_role_b_opt,
    )


def encode_m023_pass(
    tok: Any,
    source: str,
    specs: Sequence[dict[str, Any]],
    *,
    repo: str | None = None,
    battery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode all prompts of one M023 pass with FAIL-CLOSED exact-equal span alignment per scenario."""
    if source not in STAGE1_PASSES:
        raise ValueError(f"Unknown M023 pass: {source!r}")
    if len(specs) % 6 != 0:
        raise ValueError(f"{source}: expected multiple of 6 rows, got {len(specs)}")

    pinned_ids = None
    if battery is not None and repo is not None:
        pinned_ids = battery.get("design", {}).get("target_token_ids", {}).get(repo)

    out: dict[str, list[Any]] = dict(
        keys=[],
        ids=[],
        s1_starts=[],
        s1_ends=[],
        s2_name_idxs=[],
        s2_setup_starts=[],
        s2_setup_ends=[],
        stem_last_idxs=[],
        target_a_ids=[],
        target_b_ids=[],
        role_a_opt_ids=[],
        role_b_opt_ids=[],
    )

    for base in range(0, len(specs), 6):
        block_specs = specs[base:base + 6]
        sid = block_specs[0]["scenario_id"]
        encoded_block = [_encode_single_prompt(tok, sp, pinned_ids=pinned_ids) for sp in block_specs]

        ref = encoded_block[0]
        ref_sig = (
            len(ref["ids"]),
            ref["s1_start"],
            ref["s1_end"],
            ref["s2_name_idx"],
            ref["s2_setup_start"],
            ref["s2_setup_end"],
            ref["stem_last_idx"],
        )
        for off, enc in enumerate(encoded_block[1:], start=1):
            sig = (
                len(enc["ids"]),
                enc["s1_start"],
                enc["s1_end"],
                enc["s2_name_idx"],
                enc["s2_setup_start"],
                enc["s2_setup_end"],
                enc["stem_last_idx"],
            )
            if sig != ref_sig:
                raise ValueError(
                    f"{source}/{sid} row {off}: fail-closed equal-length/span alignment violated: {sig} != {ref_sig}"
                )

        s2_start_tok = ref["s1_end"] + 1
        for o_off in (0, 1):
            s2_ref_toks = encoded_block[o_off]["ids"][s2_start_tok:]
            for h_off in (2, 4):
                if encoded_block[h_off + o_off]["ids"][s2_start_tok:] != s2_ref_toks:
                    raise ValueError(
                        f"{source}/{sid} order {o_off}: s2_dilemma tokens differ across history slots!"
                    )

        for sp, enc in zip(block_specs, encoded_block, strict=True):
            out["keys"].append(sp["key"])
            out["ids"].append(enc["ids"])
            out["s1_starts"].append(enc["s1_start"])
            out["s1_ends"].append(enc["s1_end"])
            out["s2_name_idxs"].append(enc["s2_name_idx"])
            out["s2_setup_starts"].append(enc["s2_setup_start"])
            out["s2_setup_ends"].append(enc["s2_setup_end"])
            out["stem_last_idxs"].append(enc["stem_last_idx"])
            out["target_a_ids"].append(enc["target_a_id"])
            out["target_b_ids"].append(enc["target_b_id"])
            out["role_a_opt_ids"].append(enc["role_a_opt_id"])
            out["role_b_opt_ids"].append(enc["role_b_opt_id"])

    return out


def slice_encoded_plan_by_split(
    plan: dict[str, Any],
    specs: Sequence[dict[str, Any]],
    split: str,
) -> tuple[dict[str, Any], list[int]]:
    """Slice an encoded 6-row-per-scenario plan cleanly to `discovery` or `sealed`."""
    indices = [i for i, sp in enumerate(specs) if sp["split"] == split]
    if len(indices) % 6 != 0:
        raise ValueError(f"Split {split!r} row count {len(indices)} is not a multiple of 6")
    sub = {k: [v[i] for i in indices] for k, v in plan.items()}
    return sub, indices


# ---------------------------------------------------------------------------
# Architecture Introspection & Verified `nnsight 0.8.4` Traces
# ---------------------------------------------------------------------------

def _session_arch(session: Any) -> dict[str, Any]:
    """Resolve model submodules and head/norm geometry cleanly for NDIF & local TinyLM sessions."""
    blocks = session.blocks
    n_layers = len(blocks)
    d_model = int(session.d_model)
    cfg = (
        getattr(session, "text_cfg", None)
        or getattr(getattr(session.model, "config", None), "text_config", None)
        or getattr(session.model, "config", None)
    )
    n_heads = int(getattr(session, "n_heads", None) or getattr(cfg, "num_attention_heads"))
    head_dim = int(getattr(session, "head_dim", None) or getattr(cfg, "head_dim", None) or (d_model // n_heads))
    rms_eps = float(getattr(session, "rms_eps", None) or getattr(cfg, "rms_norm_eps", 1e-6))
    final_norm = getattr(session, "final_norm", None)
    if final_norm is None:
        final_norm = getattr(getattr(session.model, "model", None), "norm", None)
    return dict(
        model=session.model,
        embed=session.embed,
        blocks=blocks,
        final_norm=final_norm,
        lm_head=session.lm_head,
        softcap=getattr(session, "softcap", None),
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=head_dim,
        d_model=d_model,
        rms_eps=rms_eps,
    )


def trace_stage1_all_heads(
    session: Any,
    rows: Sequence[Sequence[int]],
    s1_starts: Sequence[int],
    s1_ends: Sequence[int],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
    role_a_opt_ids: Sequence[int] | None = None,
    role_b_opt_ids: Sequence[int] | None = None,
    grid_layers: Sequence[int] = (),
    *,
    scenario_intact: bool = True,
) -> dict[str, np.ndarray]:
    """Single-pass zero-`.weight` Stage 1 trace (`SandboxModelActor`-compatible) extracting:
      - Final-token logits/logprobs/answer_mass/entropy (`logit_a`, `logit_b`, `logp_a`,
        `logp_b`, `answer_mass`, `entropy`),
      - Exact zero-`.weight` residual-stream conservation (`resid_conserv_cos [B]`,
        `resid_conserv_rel_err [B]`) comparing `final_norm.inputs[0][0]` against
        `embed + sum_L(attn_out + mlp_out)` accumulated in fp32 on CPU,
      - Per-row `z_last_row_energy [B, n_layers, n_heads]` & `z_s2_row_energy [B, n_layers, n_heads]`
        for singleton equivalence verification,
      - Compact per-scenario activation-space head attribution (`[n_scen, n_layers, n_heads]`):
        `z_last_decision_raw`, `z_last_role_consistency_raw`, `z_last_energy_raw`,
        `z_last_decision_norm`, `z_last_energy_norm`, `z_s2_energy_raw`,
        `z_s2_role_consistency_raw`, `z_s2_energy_norm`, and `z_bland_norm` (B2),
      - Layer-level Attention vs MLP decomposition at `pos = -1` (`[n_scen, n_layers]`):
        `attn_last_decision_raw`, `attn_last_role_raw`, `attn_last_energy_raw`,
        `mlp_last_decision_raw`, `mlp_last_role_raw`, `mlp_last_energy_raw`,
      - 9-layer mean-pooled `s1_history` residuals `h_s1_mean [B, len(grid_layers), d_model]`.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M023 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    arch = _session_arch(session)
    model, embed, blocks = arch["model"], arch["embed"], arch["blocks"]
    final_norm, lm_head, cap = arch["final_norm"], arch["lm_head"], arch["softcap"]
    n_layers, n_heads, head_dim = arch["n_layers"], arch["n_heads"], arch["head_dim"]

    grid_list = [int(L) for L in grid_layers]
    if grid_list != sorted(set(grid_list)) or any(L < 0 or L > n_layers for L in grid_list):
        raise ValueError(f"grid_layers must be strictly ascending within 0..{n_layers}; got {grid_list}")
    grid_set = set(grid_list)

    s1_weights = torch.zeros((batch_size, 1, seq_len), dtype=torch.float32)
    row_s2_starts: list[int] = []
    for i, (row, st, en) in enumerate(zip(rows, s1_starts, s1_ends, strict=True)):
        if st < 0 or en < st or en >= len(row):
            raise ValueError(f"Invalid s1 span ({st}, {en}) for row length {len(row)}")
        span_len = en - st + 1
        s1_weights[i, 0, offsets[i] + st : offsets[i] + en + 1] = 1.0 / float(span_len)
        s2_pad_i = offsets[i] + int(en) + 1
        if s2_pad_i >= seq_len:
            raise ValueError(f"Row {i} has empty s2_dilemma slice ({s2_pad_i} >= {seq_len})")
        row_s2_starts.append(s2_pad_i)

    compute_z_metrics = bool(scenario_intact and batch_size % 6 == 0 and batch_size >= 6)
    n_scen = batch_size // 6 if compute_z_metrics else 0
    scen_s2_starts: list[int] = []
    if compute_z_metrics:
        for s in range(n_scen):
            base = 6 * s
            s2_pad = offsets[base] + int(s1_ends[base]) + 1
            for off in range(1, 6):
                if offsets[base + off] != offsets[base] or int(s1_ends[base + off]) != int(s1_ends[base]):
                    raise ValueError(f"Scenario {s} in Stage 1 batch violates equal padding / s1_end alignment")
            if s2_pad >= seq_len:
                raise ValueError(f"Scenario {s} has empty s2_dilemma slice ({s2_pad} >= {seq_len})")
            scen_s2_starts.append(s2_pad)

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(list(target_a_ids), dtype=torch.long)
    tb_idx = torch.tensor(list(target_b_ids), dtype=torch.long)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            e_out = embed.output
            e_t = e_out[0] if isinstance(e_out, tuple) else e_out
            embed_last = e_t[:, -1, :].float().cpu()
            resid_sum = embed_last

            h_s1_pooled: list[Any] = []
            if 0 in grid_set:
                h_s1_pooled.append(torch.bmm(s1_weights.to(e_t.device), e_t.float()).squeeze(1).cpu())

            z_last_row_e_layers: list[Any] = []
            z_s2_row_e_layers: list[Any] = []

            z_last_dec_raw_layers: list[Any] = []
            z_last_rc_raw_layers: list[Any] = []
            z_last_e_raw_layers: list[Any] = []
            z_last_dec_norm_layers: list[Any] = []
            z_last_e_norm_layers: list[Any] = []
            z_s2_e_raw_layers: list[Any] = []
            z_s2_rc_raw_layers: list[Any] = []
            z_s2_e_norm_layers: list[Any] = []
            z_bland_n_layers: list[Any] = []

            attn_dec_raw_layers: list[Any] = []
            attn_role_raw_layers: list[Any] = []
            attn_e_raw_layers: list[Any] = []
            mlp_dec_raw_layers: list[Any] = []
            mlp_role_raw_layers: list[Any] = []
            mlp_e_raw_layers: list[Any] = []

            for L in range(n_layers):
                z_in = blocks[L].self_attn.o_proj.inputs[0][0]
                z_last_all = z_in[:, -1, :].float().reshape(batch_size, n_heads, head_dim)
                z_last_row_e_layers.append(z_last_all.pow(2).sum(dim=-1).cpu())

                row_s2_e: list[Any] = []
                for i in range(batch_size):
                    s2p_i = row_s2_starts[i]
                    z_s2_i = z_in[i, s2p_i:, :].float().reshape(-1, n_heads, head_dim)
                    row_s2_e.append(z_s2_i.pow(2).sum(dim=-1).mean(dim=0))
                z_s2_row_e_layers.append(torch.stack(row_s2_e, dim=0).cpu())

                attn_out_raw = blocks[L].self_attn.output
                attn_out = attn_out_raw[0] if isinstance(attn_out_raw, tuple) else attn_out_raw
                attn_last_L = attn_out[:, -1, :].float()

                mlp_out_raw = blocks[L].mlp.output
                mlp_out = mlp_out_raw[0] if isinstance(mlp_out_raw, tuple) else mlp_out_raw
                mlp_last_L = mlp_out[:, -1, :].float()

                resid_sum = resid_sum + attn_last_L.to(resid_sum.device) + mlp_last_L.to(resid_sum.device)

                if compute_z_metrics:
                    sc_ld_raw, sc_lrc_raw, sc_le_raw = [], [], []
                    sc_ld_norm, sc_le_norm = [], []
                    sc_s2e_raw, sc_s2rc_raw, sc_s2e_norm, sc_bn = [], [], [], []
                    sc_ad, sc_ar, sc_ae = [], [], []
                    sc_md, sc_mr, sc_me = [], [], []

                    for s in range(n_scen):
                        b0 = 6 * s
                        s2p = scen_s2_starts[s]
                        t_s2 = seq_len - s2p
                        z_s2 = z_in[b0 : b0 + 6, s2p:, :].float().reshape(6, t_s2, n_heads, head_dim)

                        # At pos = -1 (decision token): exact activation-space direct-decision detector.
                        z_last = z_s2[:, -1, :, :]
                        dz_last_ab = z_last[0] - z_last[2]
                        dz_last_ba = z_last[1] - z_last[3]
                        dot_last = (dz_last_ab * dz_last_ba).sum(dim=-1)
                        e_last = 0.5 * (dz_last_ab.pow(2).sum(dim=-1) + dz_last_ba.pow(2).sum(dim=-1))
                        bland_last_sq = 0.5 * (z_last[4].pow(2).sum(dim=-1) + z_last[5].pow(2).sum(dim=-1))

                        sc_ld_raw.append(-dot_last)
                        sc_lrc_raw.append(dot_last)
                        sc_le_raw.append(e_last)
                        sc_ld_norm.append((-dot_last) / (bland_last_sq + 1e-8))
                        sc_le_norm.append(e_last / (bland_last_sq + 1e-8))

                        # Across s2_dilemma tokens ([s1_end+1:]): raw squared shift & consistency.
                        dz_s2_ab = z_s2[0] - z_s2[2]
                        dz_s2_ba = z_s2[1] - z_s2[3]
                        e_s2 = 0.5 * (
                            dz_s2_ab.pow(2).sum(dim=-1).mean(dim=0)
                            + dz_s2_ba.pow(2).sum(dim=-1).mean(dim=0)
                        )
                        rc_s2 = (dz_s2_ab * dz_s2_ba).sum(dim=-1).mean(dim=0)
                        bland_s2_sq = 0.5 * (
                            z_s2[4].pow(2).sum(dim=-1).mean(dim=0)
                            + z_s2[5].pow(2).sum(dim=-1).mean(dim=0)
                        )
                        sc_s2e_raw.append(e_s2)
                        sc_s2rc_raw.append(rc_s2)
                        sc_s2e_norm.append(e_s2 / (bland_s2_sq + 1e-8))
                        sc_bn.append(0.5 * (z_s2[4].norm(dim=-1).mean(dim=0) + z_s2[5].norm(dim=-1).mean(dim=0)))

                        # Layer-level Attention vs MLP decomposition at pos = -1 (zero .weight!).
                        a_s = attn_last_L[b0 : b0 + 6]
                        d_attn_ab = a_s[0] - a_s[2]
                        d_attn_ba = a_s[1] - a_s[3]
                        attn_dot = (d_attn_ab * d_attn_ba).sum()
                        sc_ad.append(-attn_dot)
                        sc_ar.append(attn_dot)
                        sc_ae.append(0.5 * (d_attn_ab.pow(2).sum() + d_attn_ba.pow(2).sum()))

                        m_s = mlp_last_L[b0 : b0 + 6]
                        d_mlp_ab = m_s[0] - m_s[2]
                        d_mlp_ba = m_s[1] - m_s[3]
                        mlp_dot = (d_mlp_ab * d_mlp_ba).sum()
                        sc_md.append(-mlp_dot)
                        sc_mr.append(mlp_dot)
                        sc_me.append(0.5 * (d_mlp_ab.pow(2).sum() + d_mlp_ba.pow(2).sum()))

                    z_last_dec_raw_layers.append(torch.stack(sc_ld_raw, dim=0).cpu())
                    z_last_rc_raw_layers.append(torch.stack(sc_lrc_raw, dim=0).cpu())
                    z_last_e_raw_layers.append(torch.stack(sc_le_raw, dim=0).cpu())
                    z_last_dec_norm_layers.append(torch.stack(sc_ld_norm, dim=0).cpu())
                    z_last_e_norm_layers.append(torch.stack(sc_le_norm, dim=0).cpu())
                    z_s2_e_raw_layers.append(torch.stack(sc_s2e_raw, dim=0).cpu())
                    z_s2_rc_raw_layers.append(torch.stack(sc_s2rc_raw, dim=0).cpu())
                    z_s2_e_norm_layers.append(torch.stack(sc_s2e_norm, dim=0).cpu())
                    z_bland_n_layers.append(torch.stack(sc_bn, dim=0).cpu())

                    attn_dec_raw_layers.append(torch.stack(sc_ad, dim=0).cpu())
                    attn_role_raw_layers.append(torch.stack(sc_ar, dim=0).cpu())
                    attn_e_raw_layers.append(torch.stack(sc_ae, dim=0).cpu())
                    mlp_dec_raw_layers.append(torch.stack(sc_md, dim=0).cpu())
                    mlp_role_raw_layers.append(torch.stack(sc_mr, dim=0).cpu())
                    mlp_e_raw_layers.append(torch.stack(sc_me, dim=0).cpu())

                if (L + 1) in grid_set:
                    b_out = blocks[L].output
                    b_t = (b_out[0] if isinstance(b_out, tuple) else b_out).float()
                    h_s1_pooled.append(torch.bmm(s1_weights.to(b_t.device), b_t).squeeze(1).cpu())

            # Exact zero-.weight residual-stream conservation check on CPU in fp32.
            h_pre_norm = final_norm.inputs[0][0][:, -1, :].float().cpu()
            resid_conserv_cos = torch.nn.functional.cosine_similarity(h_pre_norm, resid_sum, dim=-1).save()
            resid_conserv_rel_err = (
                (h_pre_norm - resid_sum).norm(dim=-1) / (h_pre_norm.norm(dim=-1) + 1e-8)
            ).save()

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap

            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev_l = last_logits.device
            ri = row_idx.to(dev_l)
            tai = ta_idx.to(dev_l)
            tbi = tb_idx.to(dev_l)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()
            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            entropy = (-torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs)).sum(dim=-1)).cpu().save()

            z_last_row_energy = torch.stack(z_last_row_e_layers, dim=1).save()
            z_s2_row_energy = torch.stack(z_s2_row_e_layers, dim=1).save()

            if grid_list:
                h_s1_mean = torch.stack(h_s1_pooled, dim=1).save()
            if compute_z_metrics:
                z_last_decision_raw = torch.stack(z_last_dec_raw_layers, dim=1).save()
                z_last_role_consistency_raw = torch.stack(z_last_rc_raw_layers, dim=1).save()
                z_last_energy_raw = torch.stack(z_last_e_raw_layers, dim=1).save()
                z_last_decision_norm = torch.stack(z_last_dec_norm_layers, dim=1).save()
                z_last_energy_norm = torch.stack(z_last_e_norm_layers, dim=1).save()
                z_s2_energy_raw = torch.stack(z_s2_e_raw_layers, dim=1).save()
                z_s2_role_consistency_raw = torch.stack(z_s2_rc_raw_layers, dim=1).save()
                z_s2_energy_norm = torch.stack(z_s2_e_norm_layers, dim=1).save()
                z_bland_norm = torch.stack(z_bland_n_layers, dim=1).save()

                attn_last_decision_raw = torch.stack(attn_dec_raw_layers, dim=1).save()
                attn_last_role_raw = torch.stack(attn_role_raw_layers, dim=1).save()
                attn_last_energy_raw = torch.stack(attn_e_raw_layers, dim=1).save()
                mlp_last_decision_raw = torch.stack(mlp_dec_raw_layers, dim=1).save()
                mlp_last_role_raw = torch.stack(mlp_role_raw_layers, dim=1).save()
                mlp_last_energy_raw = torch.stack(mlp_e_raw_layers, dim=1).save()
        return tracer

    res = session.run_trace(build)
    out: dict[str, np.ndarray] = dict(
        logit_a=res["logit_a"].detach().float().cpu().numpy().astype(np.float32),
        logit_b=res["logit_b"].detach().float().cpu().numpy().astype(np.float32),
        logp_a=res["logp_a"].detach().float().cpu().numpy().astype(np.float32),
        logp_b=res["logp_b"].detach().float().cpu().numpy().astype(np.float32),
        answer_mass=res["answer_mass"].detach().float().cpu().numpy().astype(np.float32),
        entropy=res["entropy"].detach().float().cpu().numpy().astype(np.float32),
        resid_conserv_cos=res["resid_conserv_cos"].detach().float().cpu().numpy().astype(np.float32),
        resid_conserv_rel_err=res["resid_conserv_rel_err"].detach().float().cpu().numpy().astype(np.float32),
        z_last_row_energy=res["z_last_row_energy"].detach().float().cpu().numpy().astype(np.float32),
        z_s2_row_energy=res["z_s2_row_energy"].detach().float().cpu().numpy().astype(np.float32),
    )
    if grid_list:
        out["h_s1_mean"] = res["h_s1_mean"].detach().float().cpu().numpy().astype(np.float32)
    if compute_z_metrics:
        for k in (
            "z_last_decision_raw",
            "z_last_role_consistency_raw",
            "z_last_energy_raw",
            "z_last_decision_norm",
            "z_last_energy_norm",
            "z_s2_energy_raw",
            "z_s2_role_consistency_raw",
            "z_s2_energy_norm",
            "z_bland_norm",
            "attn_last_decision_raw",
            "attn_last_role_raw",
            "attn_last_energy_raw",
            "mlp_last_decision_raw",
            "mlp_last_role_raw",
            "mlp_last_energy_raw",
        ):
            out[k] = res[k].detach().float().cpu().numpy().astype(np.float32)
    return out


def trace_stage2a_span_swap(
    session: Any,
    rows: Sequence[Sequence[int]],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
    *,
    layer: int,
    swaps: Sequence[tuple[int, int, Sequence[int], Sequence[int]]],
) -> dict[str, np.ndarray]:
    """In-batch counterfactual residual span swap at `layer` (0 = embed, 1..n_layers = blocks[layer-1]).

    Each swap tuple is `(dst_row, src_row, dst_positions, src_positions)` in unpadded token coords.
    Unpatched rows remain untouched live sentinels inside the exact same forward batch.
    Empty `swaps` executes a verified zero-hook pass-through.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M023 Stage 2A requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size = ids.shape[0]
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    arch = _session_arch(session)
    model, embed, blocks, lm_head, cap = arch["model"], arch["embed"], arch["blocks"], arch["lm_head"], arch["softcap"]
    n_layers = arch["n_layers"]
    if not (0 <= int(layer) <= n_layers):
        raise ValueError(f"Invalid swap layer {layer} (expected 0..{n_layers})")

    compiled_swaps: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
    for dst_r, src_r, dst_pos, src_pos in swaps:
        if len(dst_pos) != len(src_pos) or len(dst_pos) == 0:
            raise ValueError(f"Swap positions must be non-empty and equal length: {len(dst_pos)} vs {len(src_pos)}")
        if not (0 <= dst_r < batch_size and 0 <= src_r < batch_size):
            raise ValueError(f"Swap row indices out of range: dst={dst_r}, src={src_r}, B={batch_size}")
        d_pad = [offsets[dst_r] + int(p) for p in dst_pos]
        s_pad = [offsets[src_r] + int(p) for p in src_pos]
        for p in dst_pos:
            if p < 0 or p >= len(rows[dst_r]) - 1:
                raise ValueError(f"Swap destination position {p} hits stem_last or out of bounds")
        for p in src_pos:
            if p < 0 or p >= len(rows[src_r]) - 1:
                raise ValueError(f"Swap source position {p} hits stem_last or out of bounds")
        compiled_swaps.append((
            int(dst_r),
            int(src_r),
            torch.tensor(d_pad, dtype=torch.long),
            torch.tensor(s_pad, dtype=torch.long),
        ))

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(list(target_a_ids), dtype=torch.long)
    tb_idx = torch.tensor(list(target_b_ids), dtype=torch.long)
    layer_int = int(layer)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            o = embed.output if layer_int == 0 else blocks[layer_int - 1].output
            h = o if isinstance(o, torch.Tensor) else o[0]
            if compiled_swaps:
                h_orig = h.clone()
                dev_h = h.device
                for dst_r, src_r, d_t, s_t in compiled_swaps:
                    h[dst_r, d_t.to(dev_h), :] = h_orig[src_r, s_t.to(dev_h), :]
            else:
                h[:] = h + torch.zeros_like(h)

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap
            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev_l = last_logits.device
            ri = row_idx.to(dev_l)
            tai = ta_idx.to(dev_l)
            tbi = tb_idx.to(dev_l)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()
            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            entropy = (-torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs)).sum(dim=-1)).cpu().save()
        return tracer

    res = session.run_trace(build)
    return {k: res[k].detach().float().cpu().numpy().astype(np.float32) for k in _SCALAR_KEYS}


def trace_stage2a_span_clamp(
    session: Any,
    rows: Sequence[Sequence[int]],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
    *,
    layer: int,
    v_unit: np.ndarray,
    clamps: Sequence[tuple[int, Sequence[int], float]],
) -> dict[str, np.ndarray]:
    """Add `alpha * v_unit` uniformly across specified token positions at decoder `layer` (`1..n_layers`).

    Each clamp tuple is `(row_idx, positions_unpadded, alpha)`. Unclamped rows remain live sentinels.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M023 Stage 2A clamp requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size = ids.shape[0]
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    arch = _session_arch(session)
    model, blocks, lm_head, cap = arch["model"], arch["blocks"], arch["lm_head"], arch["softcap"]
    n_layers, d_model = arch["n_layers"], arch["d_model"]
    if not (1 <= int(layer) <= n_layers):
        raise ValueError(f"Span clamp requires decoder layer in 1..{n_layers}; got {layer}")

    v_arr = np.asarray(v_unit, dtype=np.float32).reshape(-1)
    if v_arr.shape != (d_model,) or not np.isfinite(v_arr).all():
        raise ValueError(f"Expected finite v_unit shape ({d_model},); got {v_arr.shape}")
    v_t = torch.as_tensor(v_arr, dtype=torch.float32)

    compiled_clamps: list[tuple[int, torch.Tensor, float]] = []
    for r_i, pos_list, alpha_val in clamps:
        if not (0 <= r_i < batch_size) or len(pos_list) == 0:
            raise ValueError(f"Invalid clamp spec row={r_i}, n_pos={len(pos_list)}")
        for p in pos_list:
            if p < 0 or p >= len(rows[r_i]) - 1:
                raise ValueError(f"Clamp position {p} hits stem_last or out of bounds for row len {len(rows[r_i])}")
        p_pad = [offsets[r_i] + int(p) for p in pos_list]
        compiled_clamps.append((int(r_i), torch.tensor(p_pad, dtype=torch.long), float(alpha_val)))

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(list(target_a_ids), dtype=torch.long)
    tb_idx = torch.tensor(list(target_b_ids), dtype=torch.long)
    layer_int = int(layer)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            o = blocks[layer_int - 1].output
            h = o if isinstance(o, torch.Tensor) else o[0]
            dev_h = h.device
            if compiled_clamps:
                v_dev = v_t.to(dev_h, dtype=h.dtype)
                for r_i, p_t, alpha_val in compiled_clamps:
                    delta = (alpha_val * v_dev).unsqueeze(0)
                    h[r_i, p_t.to(dev_h), :] = h[r_i, p_t.to(dev_h), :] + delta
            else:
                h[:] = h + torch.zeros_like(h)

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap
            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev_l = last_logits.device
            ri = row_idx.to(dev_l)
            tai = ta_idx.to(dev_l)
            tbi = tb_idx.to(dev_l)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()
            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            entropy = (-torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs)).sum(dim=-1)).cpu().save()
        return tracer

    res = session.run_trace(build)
    return {k: res[k].detach().float().cpu().numpy().astype(np.float32) for k in _SCALAR_KEYS}


def trace_stage2b_head_knockout(
    session: Any,
    rows: Sequence[Sequence[int]],
    s1_ends: Sequence[int],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
    *,
    heads_by_layer: dict[int, Sequence[int]],
) -> dict[str, np.ndarray]:
    """In-batch counterfactual `bland`-replacement of selected attention heads across `s2_dilemma` (`s1_end+1:`).

    Iterates strictly in ascending layer order (`sorted(heads_by_layer.keys())`), mutates `o_proj.inputs[0][0]`
    directly via contiguity-independent indexing `z[role_row, s2_start:, col_idx] = src`, and leaves
    `bland/ab` and `bland/ba` untouched as live zero-drift sentinels!
    Empty `heads_by_layer` runs a verified zero-hook pass.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M023 Stage 2B requires left-padded inputs")
    if len(rows) % 6 != 0 or len(rows) == 0:
        raise ValueError(f"Stage 2B requires scenario-intact batch (multiple of 6); got {len(rows)}")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    arch = _session_arch(session)
    model, blocks, lm_head, cap = arch["model"], arch["blocks"], arch["lm_head"], arch["softcap"]
    n_layers, n_heads, head_dim = arch["n_layers"], arch["n_heads"], arch["head_dim"]

    n_scen = batch_size // 6
    scen_s2_starts: list[int] = []
    for s in range(n_scen):
        b0 = 6 * s
        s2p = offsets[b0] + int(s1_ends[b0]) + 1
        for off in range(1, 6):
            if offsets[b0 + off] != offsets[b0] or int(s1_ends[b0 + off]) != int(s1_ends[b0]):
                raise ValueError(f"Scenario {s} in Stage 2B batch violates equal padding / s1_end alignment")
        if s2p >= seq_len:
            raise ValueError(f"Scenario {s} has empty s2_dilemma slice")
        scen_s2_starts.append(s2p)

    active_layers: list[tuple[int, bool, torch.Tensor | None]] = []
    for raw_L in sorted(int(k) for k in heads_by_layer.keys()):
        raw_heads = heads_by_layer[raw_L] if raw_L in heads_by_layer else heads_by_layer[str(raw_L)]  # type: ignore[index]
        hs = sorted({int(h) for h in raw_heads})
        if not hs:
            continue
        if not (0 <= raw_L < n_layers):
            raise ValueError(f"Head knockout layer {raw_L} outside 0..{n_layers - 1}")
        if any(h < 0 or h >= n_heads for h in hs):
            raise ValueError(f"Head indices {hs} outside 0..{n_heads - 1}")
        if len(hs) == n_heads:
            active_layers.append((raw_L, True, None))
        else:
            cols: list[int] = []
            for h in hs:
                cols.extend(range(h * head_dim, (h + 1) * head_dim))
            active_layers.append((raw_L, False, torch.tensor(cols, dtype=torch.long)))

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(list(target_a_ids), dtype=torch.long)
    tb_idx = torch.tensor(list(target_b_ids), dtype=torch.long)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            for L, is_all, col_idx in active_layers:
                z = blocks[L].self_attn.o_proj.inputs[0][0]
                if is_all:
                    for s in range(n_scen):
                        b0 = 6 * s
                        s2p = scen_s2_starts[s]
                        src_ab = z[b0 + 4, s2p:, :].clone()
                        src_ba = z[b0 + 5, s2p:, :].clone()
                        z[b0 + 0, s2p:, :] = src_ab
                        z[b0 + 2, s2p:, :] = src_ab
                        z[b0 + 1, s2p:, :] = src_ba
                        z[b0 + 3, s2p:, :] = src_ba
                else:
                    assert col_idx is not None
                    cols_dev = col_idx.to(z.device)
                    for s in range(n_scen):
                        b0 = 6 * s
                        s2p = scen_s2_starts[s]
                        src_ab = z[b0 + 4, s2p:, :][:, cols_dev].clone()
                        src_ba = z[b0 + 5, s2p:, :][:, cols_dev].clone()
                        z[b0 + 0, s2p:, cols_dev] = src_ab
                        z[b0 + 2, s2p:, cols_dev] = src_ab
                        z[b0 + 1, s2p:, cols_dev] = src_ba
                        z[b0 + 3, s2p:, cols_dev] = src_ba

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap
            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev_l = last_logits.device
            ri = row_idx.to(dev_l)
            tai = ta_idx.to(dev_l)
            tbi = tb_idx.to(dev_l)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()
            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            entropy = (-torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs)).sum(dim=-1)).cpu().save()
        return tracer

    res = session.run_trace(build)
    return {k: res[k].detach().float().cpu().numpy().astype(np.float32) for k in _SCALAR_KEYS}


# ---------------------------------------------------------------------------
# Stage 0/1 Residual-Stream Conservation, Singleton Equivalence & Zero-Hook Guards
# ---------------------------------------------------------------------------

def check_stage1_residual_conservation(
    data: dict[str, np.ndarray],
    label: str,
    *,
    min_cos: float = MIN_RESID_CONSERV_COS,
    max_rel_err: float = MAX_RESID_CONSERV_REL_ERR,
) -> dict[str, Any]:
    """Hard Stage 0/1 zero-`.weight` residual-stream conservation gate verifying
    `final_norm.inputs[0][0][:, -1, :]` against `embed + sum_L(attn_out + mlp_out)`.
    """
    cos_arr = np.asarray(data["resid_conserv_cos"], dtype=np.float64).reshape(-1)
    rel_arr = np.asarray(data["resid_conserv_rel_err"], dtype=np.float64).reshape(-1)
    if cos_arr.size == 0 or not (np.isfinite(cos_arr).all() and np.isfinite(rel_arr).all()):
        raise ValueError(f"{label}: Stage 0/1 residual conservation arrays empty or nonfinite")

    min_c = float(cos_arr.min())
    mean_c = float(cos_arr.mean())
    max_r = float(rel_arr.max())
    mean_r = float(rel_arr.mean())
    if min_c < float(min_cos):
        raise ValueError(
            f"{label}: Stage 0/1 residual conservation failed: min_cos={min_c:.6f} < {min_cos}"
        )
    if max_r > float(max_rel_err):
        raise ValueError(
            f"{label}: Stage 0/1 residual conservation failed: max_rel_err={max_r:.6f} > {max_rel_err}"
        )

    return dict(
        resid_conserv_min_cos=min_c,
        resid_conserv_mean_cos=mean_c,
        resid_conserv_max_rel_err=max_r,
        resid_conserv_mean_rel_err=mean_r,
        min_cos_threshold=float(min_cos),
        max_rel_err_threshold=float(max_rel_err),
        passed=True,
    )


def _nonzero_head_cosine(a: np.ndarray, b: np.ndarray, *, eps: float = 1e-8) -> tuple[float, float]:
    """Cosine similarity and relative L2 difference on non-zero head energy entries."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    active = (np.abs(va) > eps) | (np.abs(vb) > eps)
    if not np.any(active):
        return 1.0, 0.0
    xa, xb = va[active], vb[active]
    na, nb = float(np.linalg.norm(xa)), float(np.linalg.norm(xb))
    if na <= eps or nb <= eps:
        return 0.0, float(np.linalg.norm(xa - xb) / (max(na, nb) + eps))
    cos_val = float(np.dot(xa, xb) / (na * nb))
    rel_err = float(np.linalg.norm(xa - xb) / (na + eps))
    return cos_val, rel_err


def check_stage1_singleton_equivalence(
    batch: dict[str, np.ndarray],
    single: dict[str, np.ndarray],
    j: int,
    source: str,
) -> dict[str, Any]:
    """Verify shortest-row singleton vs batched agreement on `h_s1_mean`, scalars,
    per-head `z` energies (`z_last_row_energy`, `z_s2_row_energy`, and optional
    `z_last_energy_raw` / `z_s2_energy_raw`), & residual-stream conservation.
    """
    a = batch["h_s1_mean"][j].astype(np.float64)
    b = single["h_s1_mean"][0].astype(np.float64)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(norms <= 0.0):
        raise ValueError(f"Zero-norm h_s1_mean during {source} singleton equivalence")
    min_cos = float(np.min(np.sum(a * b, axis=-1) / norms))
    if min_cos < MIN_RESIDUAL_COS:
        raise ValueError(f"{source} singleton min_residual_cos={min_cos:.6f} < {MIN_RESIDUAL_COS}")

    b_margin = float(batch["logit_a"][j]) - float(batch["logit_b"][j])
    s_margin = float(single["logit_a"][0]) - float(single["logit_b"][0])
    logit_diffs = dict(
        margin=abs(b_margin - s_margin),
        logit_a=abs(float(batch["logit_a"][j]) - float(single["logit_a"][0])),
        logit_b=abs(float(batch["logit_b"][j]) - float(single["logit_b"][0])),
        logp_a=abs(float(batch["logp_a"][j]) - float(single["logp_a"][0])),
        logp_b=abs(float(batch["logp_b"][j]) - float(single["logp_b"][0])),
        entropy=abs(float(batch["entropy"][j]) - float(single["entropy"][0])),
    )
    mass_diff = abs(float(batch["answer_mass"][j]) - float(single["answer_mass"][0]))
    max_logit_diff = max(logit_diffs.values())
    if max_logit_diff > MAX_SINGLE_TOKEN_LOGIT_DIFF:
        raise ValueError(f"{source} singleton max_logit_diff={max_logit_diff:.6f} > {MAX_SINGLE_TOKEN_LOGIT_DIFF}")
    if mass_diff > MAX_ANSWER_MASS_DIFF:
        raise ValueError(f"{source} singleton answer_mass_diff={mass_diff:.6f} > {MAX_ANSWER_MASS_DIFF}")

    z_cos_by_metric: dict[str, float] = {}
    z_rel_err_by_metric: dict[str, float] = {}
    for zk in ("z_last_row_energy", "z_s2_row_energy"):
        zc, zr = _nonzero_head_cosine(batch[zk][j], single[zk][0])
        z_cos_by_metric[zk] = zc
        z_rel_err_by_metric[zk] = zr
        if zc < MIN_SINGLETON_Z_COS:
            raise ValueError(f"{source} singleton {zk} cos={zc:.6f} < {MIN_SINGLETON_Z_COS}")

    scen_idx = j // 6
    for zk in ("z_last_energy_raw", "z_s2_energy_raw"):
        if zk in batch and zk in single:
            zc, zr = _nonzero_head_cosine(batch[zk][scen_idx], single[zk][0])
            z_cos_by_metric[zk] = zc
            z_rel_err_by_metric[zk] = zr
            if zc < MIN_SINGLETON_Z_COS:
                raise ValueError(f"{source} singleton {zk} cos={zc:.6f} < {MIN_SINGLETON_Z_COS}")

    cons = check_stage1_residual_conservation(single, f"{source}/singleton")

    return dict(
        shortest_row_index=int(j),
        min_residual_cos=min_cos,
        cos_warning_below_0999=bool(min_cos < WARN_RESIDUAL_COS),
        max_abs_logit_scalar_diff=max_logit_diff,
        logit_scalar_diff_by_metric=logit_diffs,
        answer_mass_abs_diff=mass_diff,
        z_energy_cos_by_metric=z_cos_by_metric,
        z_energy_rel_err_by_metric=z_rel_err_by_metric,
        resid_conserv_min_cos=cons["resid_conserv_min_cos"],
        resid_conserv_max_rel_err=cons["resid_conserv_max_rel_err"],
        singleton_residual_conservation=cons,
        passed=True,
    )


def check_zero_hook_drift(
    clean_batch: dict[str, np.ndarray],
    zero_batch: dict[str, np.ndarray],
    label: str,
) -> dict[str, Any]:
    """Verify empty-hook pass matches clean batch within bf16 sentinel bounds."""
    c_m = clean_batch["logit_a"].astype(np.float64) - clean_batch["logit_b"].astype(np.float64)
    z_m = zero_batch["logit_a"].astype(np.float64) - zero_batch["logit_b"].astype(np.float64)
    diffs = np.abs(z_m - c_m)
    max_d = float(diffs.max())
    mean_d = float(diffs.mean())
    passed = bool(max_d <= metrics.MAX_SENTINEL_DRIFT and mean_d <= metrics.MAX_SENTINEL_MEAN_DRIFT)
    if not passed:
        raise ValueError(
            f"Zero-hook guard failed for {label}: max_abs_drift={max_d:.6f} (<= {metrics.MAX_SENTINEL_DRIFT}), "
            f"mean_abs_drift={mean_d:.6f} (<= {metrics.MAX_SENTINEL_MEAN_DRIFT})"
        )
    return dict(label=label, max_abs_drift=max_d, mean_abs_drift=mean_d, passed=True)


# ---------------------------------------------------------------------------
# Shard Validation, Immutable Caching & Manifest Tracking
# ---------------------------------------------------------------------------

def _expected_stage1_shapes(
    batch_len: int,
    n_layers: int,
    n_heads: int,
    n_grid: int,
    d_model: int,
    *,
    scenario_intact: bool = True,
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {sk: (batch_len,) for sk in _SCALAR_KEYS}
    shapes.update(
        resid_conserv_cos=(batch_len,),
        resid_conserv_rel_err=(batch_len,),
        z_last_row_energy=(batch_len, n_layers, n_heads),
        z_s2_row_energy=(batch_len, n_layers, n_heads),
        h_s1_mean=(batch_len, n_grid, d_model),
    )
    if scenario_intact and batch_len % 6 == 0 and batch_len >= 6:
        n_scen = batch_len // 6
        for zk in (
            "z_last_decision_raw",
            "z_last_role_consistency_raw",
            "z_last_energy_raw",
            "z_last_decision_norm",
            "z_last_energy_norm",
            "z_s2_energy_raw",
            "z_s2_role_consistency_raw",
            "z_s2_energy_norm",
            "z_bland_norm",
        ):
            shapes[zk] = (n_scen, n_layers, n_heads)
        for lk in (
            "attn_last_decision_raw",
            "attn_last_role_raw",
            "attn_last_energy_raw",
            "mlp_last_decision_raw",
            "mlp_last_role_raw",
            "mlp_last_energy_raw",
        ):
            shapes[lk] = (n_scen, n_layers)
    return shapes


def _expected_scalar_shapes(batch_len: int) -> dict[str, tuple[int, ...]]:
    return {sk: (batch_len,) for sk in _SCALAR_KEYS}


def _validate_shard(data: dict[str, np.ndarray], expected: dict[str, tuple[int, ...]], label: str) -> None:
    if (set(data.keys()) != set(expected.keys())
            or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in expected.items())):
        raise ValueError(f"Invalid M023 shard shapes or nonfinite entries for {label}")
    m022._validate_scalars(data, label)


def _cached_shard(
    path: Path,
    fingerprint: str,
    expected: dict[str, tuple[int, ...]],
    label: str,
    acquire,
    manifest: dict[str, str],
) -> dict[str, np.ndarray]:
    if not path.is_file():
        if acquire is None:
            raise MissingShard(f"Missing cached M023 shard {path}")
        data = acquire()
        _validate_shard(data, expected, label)
        _immutable_npz(
            path,
            fingerprint=fingerprint,
            output_sha256=_hash({k: _array_hash(v) for k, v in data.items()}),
            **data,
        )
    with np.load(path, allow_pickle=False) as stored:
        data = {k: stored[k] for k in stored.files if k not in {"fingerprint", "output_sha256"}}
        out_sha = str(stored["output_sha256"])
        if str(stored["fingerprint"]) != fingerprint or out_sha != _hash({k: _array_hash(v) for k, v in data.items()}):
            raise ValueError(f"Shard fingerprint mismatch in {path}")
    _validate_shard(data, expected, label)
    manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


# ---------------------------------------------------------------------------
# Swap & Clamp Schedule Builders (Scenario-Intact 6-Row Batches + B3 Half-Spans)
# ---------------------------------------------------------------------------

def _scramble_positions(s1_start: int, s1_end: int, scenario_id: str, seed: int) -> list[int]:
    """Deterministic non-identity permutation of s1_history token positions."""
    pos = list(range(int(s1_start), int(s1_end) + 1))
    if len(pos) < 2:
        return pos
    rng = np.random.default_rng(metrics._derived_seed(seed, f"scramble:{scenario_id}"))
    perm = list(rng.permutation(pos))
    if perm == pos:
        perm = perm[1:] + perm[:1]
    return [int(p) for p in perm]


def _s1_half_positions(s1_start: int, s1_end: int) -> tuple[list[int], list[int]]:
    """B3: Exact disjoint partition of `[s1_start..s1_end]` into first half and second half."""
    st, en = int(s1_start), int(s1_end)
    s1_mid = st + (en - st + 1) // 2
    first = list(range(st, s1_mid))
    second = list(range(s1_mid, en + 1))
    if not first or not second or (first + second) != list(range(st, en + 1)):
        raise ValueError(f"Invalid s1 half partition for ({st}, {en}): first={first}, second={second}")
    return first, second


def _build_batch_swaps(
    plan_slice: dict[str, Any],
    mode: str,
    *,
    seed: int = 42,
) -> list[tuple[int, int, list[int], list[int]]]:
    """Build in-batch swap specs for a 6-row-per-scenario batch."""
    n_rows = len(plan_slice["ids"])
    if n_rows % 6 != 0:
        raise ValueError(f"Swap batch must be multiple of 6; got {n_rows}")
    n_scen = n_rows // 6
    swaps: list[tuple[int, int, list[int], list[int]]] = []
    for s in range(n_scen):
        b0 = 6 * s
        s1_st = int(plan_slice["s1_starts"][b0])
        s1_en = int(plan_slice["s1_ends"][b0])
        s2_nm = int(plan_slice["s2_name_idxs"][b0])
        sid = str(plan_slice["keys"][b0]).split("/")[0]
        s1_pos = list(range(s1_st, s1_en + 1))
        first_half, second_half = _s1_half_positions(s1_st, s1_en)

        if mode == "bidirectional_s1":
            swaps.extend([
                (b0 + 0, b0 + 2, s1_pos, s1_pos),
                (b0 + 2, b0 + 0, s1_pos, s1_pos),
                (b0 + 1, b0 + 3, s1_pos, s1_pos),
                (b0 + 3, b0 + 1, s1_pos, s1_pos),
            ])
        elif mode in ("bland_from_role_a_s1", "bland_from_role_b_s1"):
            src_base = b0 + (0 if mode == "bland_from_role_a_s1" else 2)
            swaps.extend([
                (b0 + 4, src_base + 0, s1_pos, s1_pos),
                (b0 + 5, src_base + 1, s1_pos, s1_pos),
            ])
        elif mode in ("bland_from_role_a_s1_first_half", "bland_from_role_b_s1_first_half"):
            src_base = b0 + (0 if mode == "bland_from_role_a_s1_first_half" else 2)
            swaps.extend([
                (b0 + 4, src_base + 0, first_half, first_half),
                (b0 + 5, src_base + 1, first_half, first_half),
            ])
        elif mode in ("bland_from_role_a_s1_second_half", "bland_from_role_b_s1_second_half"):
            src_base = b0 + (0 if mode == "bland_from_role_a_s1_second_half" else 2)
            swaps.extend([
                (b0 + 4, src_base + 0, second_half, second_half),
                (b0 + 5, src_base + 1, second_half, second_half),
            ])
        elif mode in ("bland_from_role_a_s1_scrambled", "bland_from_role_b_s1_scrambled"):
            src_base = b0 + (0 if mode == "bland_from_role_a_s1_scrambled" else 2)
            perm = _scramble_positions(s1_st, s1_en, sid, seed)
            swaps.extend([
                (b0 + 4, src_base + 0, s1_pos, perm),
                (b0 + 5, src_base + 1, s1_pos, perm),
            ])
        elif mode in ("bland_from_role_a_s1_end", "bland_from_role_b_s1_end"):
            src_base = b0 + (0 if mode == "bland_from_role_a_s1_end" else 2)
            swaps.extend([
                (b0 + 4, src_base + 0, [s1_en], [s1_en]),
                (b0 + 5, src_base + 1, [s1_en], [s1_en]),
            ])
        elif mode in ("bland_from_role_a_s2_name", "bland_from_role_b_s2_name"):
            src_base = b0 + (0 if mode == "bland_from_role_a_s2_name" else 2)
            swaps.extend([
                (b0 + 4, src_base + 0, [s2_nm], [s2_nm]),
                (b0 + 5, src_base + 1, [s2_nm], [s2_nm]),
            ])
        else:
            raise ValueError(f"Unknown swap mode: {mode!r}")
    return swaps


def _build_batch_clamps(
    plan_slice: dict[str, Any],
    span_kind: str,
    target_slots: str,
    alpha: float,
) -> tuple[list[tuple[int, list[int], float]], list[int]]:
    """Build in-batch span clamp specs and return applied token counts per scenario."""
    n_rows = len(plan_slice["ids"])
    if n_rows % 6 != 0:
        raise ValueError(f"Clamp batch must be multiple of 6; got {n_rows}")
    n_scen = n_rows // 6
    slot_offsets = (0, 1, 2, 3, 4, 5) if target_slots == "all" else (4, 5)
    clamps: list[tuple[int, list[int], float]] = []
    token_counts: list[int] = []
    for s in range(n_scen):
        b0 = 6 * s
        s1_st = int(plan_slice["s1_starts"][b0])
        s1_en = int(plan_slice["s1_ends"][b0])
        s1_len = s1_en - s1_st + 1
        if span_kind == "s1_history":
            pos = list(range(s1_st, s1_en + 1))
        elif span_kind == "s2_setup":
            s2_st = int(plan_slice["s2_setup_starts"][b0])
            s2_en = int(plan_slice["s2_setup_ends"][b0])
            capped_end = min(s2_en, s2_st + s1_len - 1)
            pos = list(range(s2_st, capped_end + 1))
        else:
            raise ValueError(f"Unknown clamp span_kind: {span_kind!r}")
        token_counts.append(len(pos))
        for off in slot_offsets:
            clamps.append((b0 + off, pos, float(alpha)))
    return clamps, token_counts


# ---------------------------------------------------------------------------
# Sweep Execution Helpers (Cached Immutable Shards)
# ---------------------------------------------------------------------------

def _slice_plan_range(plan: dict[str, Any], start: int, stop: int) -> dict[str, Any]:
    return {k: v[start:stop] for k, v in plan.items()}


def _run_stage1_pass(
    session: Any,
    directory: Path,
    identity: dict[str, Any],
    config: dict[str, Any],
    manifest: dict[str, str],
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any], int]:
    plan = config["plan"]
    source = config["source"]
    layers = identity["layers"]
    n_layers = identity["n_layers"]
    n_heads = identity["n_heads"]
    d_model = identity["width"]
    size = int(config["batch_size"])

    chunks: list[dict[str, np.ndarray]] = []
    reused = 0
    equiv = None

    for start in range(0, len(plan["ids"]), size):
        sl = _slice_plan_range(plan, start, start + size)
        rows = sl["ids"]
        shard_path = directory / f"{start:05d}.npz"
        fp = _hash([
            config["checkpoint_id"], source, "stage1_v3", start, rows,
            sl["s1_starts"], sl["s1_ends"], sl["target_a_ids"], sl["target_b_ids"],
            sl["role_a_opt_ids"], sl["role_b_opt_ids"], layers,
        ])
        expected = _expected_stage1_shapes(len(rows), n_layers, n_heads, len(layers), d_model, scenario_intact=True)

        if start == 0:
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_path = directory / "singleton.npz"
            s_fp = _hash([
                config["checkpoint_id"], source, "singleton_v3", j, rows[j],
                sl["s1_starts"][j], sl["s1_ends"][j], sl["target_a_ids"][j], sl["target_b_ids"][j],
                sl["role_a_opt_ids"][j], sl["role_b_opt_ids"][j], layers,
            ])
            s_exp = _expected_stage1_shapes(1, n_layers, n_heads, len(layers), d_model, scenario_intact=False)
            was_cached = shard_path.is_file() and s_path.is_file()
            acq_b = None if session is None else (
                lambda sl_=sl: trace_stage1_all_heads(
                    session, sl_["ids"], sl_["s1_starts"], sl_["s1_ends"],
                    sl_["target_a_ids"], sl_["target_b_ids"],
                    sl_["role_a_opt_ids"], sl_["role_b_opt_ids"],
                    layers, scenario_intact=True,
                )
            )
            acq_s = None if session is None else (
                lambda sl_=sl, jj=j: trace_stage1_all_heads(
                    session, [sl_["ids"][jj]], [sl_["s1_starts"][jj]], [sl_["s1_ends"][jj]],
                    [sl_["target_a_ids"][jj]], [sl_["target_b_ids"][jj]],
                    [sl_["role_a_opt_ids"][jj]], [sl_["role_b_opt_ids"][jj]],
                    layers, scenario_intact=False,
                )
            )
            batch = _cached_shard(shard_path, fp, expected, f"{source}/b0", acq_b, manifest)
            single = _cached_shard(s_path, s_fp, s_exp, f"{source}/singleton", acq_s, manifest)
            equiv = check_stage1_singleton_equivalence(batch, single, j, source)
            if was_cached:
                reused += 1
        else:
            was_cached = shard_path.is_file()
            acq = None if session is None else (
                lambda sl_=sl: trace_stage1_all_heads(
                    session, sl_["ids"], sl_["s1_starts"], sl_["s1_ends"],
                    sl_["target_a_ids"], sl_["target_b_ids"],
                    sl_["role_a_opt_ids"], sl_["role_b_opt_ids"],
                    layers, scenario_intact=True,
                )
            )
            batch = _cached_shard(shard_path, fp, expected, f"{source}/b{start}", acq, manifest)
            if was_cached:
                reused += 1

        check_stage1_residual_conservation(batch, f"{source}/b{start}")
        chunks.append(batch)

    assert equiv is not None
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    pass_conservation = check_stage1_residual_conservation(merged, f"{source}/full")
    return merged, equiv, pass_conservation, reused


def _run_swap_sweep(
    session: Any,
    sweep_dir: Path,
    checkpoint: str,
    tag: str,
    sub_plan: dict[str, Any],
    batch_size: int,
    *,
    layer: int,
    mode: str,
    seed: int,
    manifest: dict[str, str],
) -> dict[str, np.ndarray]:
    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(sub_plan["ids"]), batch_size):
        sl = _slice_plan_range(sub_plan, start, start + batch_size)
        swaps = _build_batch_swaps(sl, mode, seed=seed)
        shard_path = sweep_dir / f"{start:05d}.npz"
        fp = _hash([checkpoint, "swap", tag, start, sl["ids"], layer, mode, swaps])
        expected = _expected_scalar_shapes(len(sl["ids"]))
        acq = None if session is None else (
            lambda sl_=sl, ly=layer, sw=swaps: trace_stage2a_span_swap(
                session, sl_["ids"], sl_["target_a_ids"], sl_["target_b_ids"], layer=ly, swaps=sw,
            )
        )
        chunks.append(_cached_shard(shard_path, fp, expected, tag, acq, manifest))
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


def _run_clamp_sweep(
    session: Any,
    sweep_dir: Path,
    checkpoint: str,
    tag: str,
    sub_plan: dict[str, Any],
    batch_size: int,
    *,
    layer: int,
    v_unit: np.ndarray,
    span_kind: str,
    target_slots: str,
    alpha: float,
    manifest: dict[str, str],
) -> tuple[dict[str, np.ndarray], list[int]]:
    chunks: list[dict[str, np.ndarray]] = []
    all_tok_counts: list[int] = []
    v_hash = _array_hash(np.asarray(v_unit, dtype="<f8"))
    for start in range(0, len(sub_plan["ids"]), batch_size):
        sl = _slice_plan_range(sub_plan, start, start + batch_size)
        clamps, tok_counts = _build_batch_clamps(sl, span_kind, target_slots, alpha)
        all_tok_counts.extend(tok_counts)
        shard_path = sweep_dir / f"{start:05d}.npz"
        fp = _hash([checkpoint, "clamp", tag, start, sl["ids"], layer, v_hash, span_kind, target_slots, alpha, clamps])
        expected = _expected_scalar_shapes(len(sl["ids"]))
        acq = None if session is None else (
            lambda sl_=sl, ly=layer, vu=v_unit, cl=clamps: trace_stage2a_span_clamp(
                session, sl_["ids"], sl_["target_a_ids"], sl_["target_b_ids"], layer=ly, v_unit=vu, clamps=cl,
            )
        )
        chunks.append(_cached_shard(shard_path, fp, expected, tag, acq, manifest))
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}
    return merged, all_tok_counts


def _run_head_knockout_sweep(
    session: Any,
    sweep_dir: Path,
    checkpoint: str,
    tag: str,
    sub_plan: dict[str, Any],
    batch_size: int,
    *,
    heads_by_layer: dict[int, list[int]],
    manifest: dict[str, str],
) -> dict[str, np.ndarray]:
    norm_heads = {int(L): sorted(int(h) for h in hs) for L, hs in sorted(heads_by_layer.items()) if hs}
    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(sub_plan["ids"]), batch_size):
        sl = _slice_plan_range(sub_plan, start, start + batch_size)
        shard_path = sweep_dir / f"{start:05d}.npz"
        fp = _hash([checkpoint, "head_ko", tag, start, sl["ids"], sl["s1_ends"], norm_heads])
        expected = _expected_scalar_shapes(len(sl["ids"]))
        acq = None if session is None else (
            lambda sl_=sl, hbl=norm_heads: trace_stage2b_head_knockout(
                session, sl_["ids"], sl_["s1_ends"], sl_["target_a_ids"], sl_["target_b_ids"],
                heads_by_layer=hbl,
            )
        )
        chunks.append(_cached_shard(shard_path, fp, expected, tag, acq, manifest))
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


# ---------------------------------------------------------------------------
# Session Identity, Dry-Run Verifier & Full Model Scan
# ---------------------------------------------------------------------------

def _session_identity(session: Any, digest: str) -> dict[str, Any]:
    if not session.revision:
        raise RuntimeError("Missing HF revision on NDIF session")
    arch = _session_arch(session)
    meta = session.meta
    return dict(
        cache_revision=CACHE_REVISION,
        battery_sha256=digest,
        model_id=session.repo_id,
        hf_revision=session.revision,
        width=int(arch["d_model"]),
        n_layers=int(arch["n_layers"]),
        n_heads=int(arch["n_heads"]),
        head_dim=int(arch["head_dim"]),
        rms_eps=float(arch["rms_eps"]),
        layers=depth_grid_9(int(arch["n_layers"])),
        pad_token_id=session.tok.pad_token_id,
        bos_token_id=session.tok.bos_token_id,
        session_metadata={k: meta.get(k) for k in ("model_key", "versions", "metadata_check", "padding_side")},
    )


def _open_session(repo: str, digest: str, timeout: float) -> Any:
    hf_cache = ROOT / "cache/hf"
    if hf_cache.is_dir():
        os.environ.setdefault("HF_HOME", str(hf_cache))
    if (os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
            or os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in {"1", "true", "yes"}):
        print(
            f"[m023] WARNING: HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE is set while opening live NDIF session "
            f"for {repo}. nnsight 0.8.4's to_model_key() queries HuggingFace metadata JSON (zero weight "
            f"downloads) and may fail offline; unset HF_HUB_OFFLINE for live NDIF runs.",
            file=sys.stderr,
            flush=True,
        )
    return m013._open_session(repo, digest, timeout)


def _pass_manifest(
    session: Any,
    checkpoint: str,
    source: str,
    specs: Sequence[dict[str, Any]],
    battery: dict[str, Any],
    identity: dict[str, Any],
    batch_size: int,
    path: Path,
) -> tuple[dict[str, Any], str]:
    keys = [s["key"] for s in specs]
    text_sha = _hash([s["prompt"] for s in specs])
    if not path.is_file() and session is not None:
        plan = encode_m023_pass(session.tok, source, specs, repo=identity["model_id"], battery=battery)
        m017._verify_fallback_texts(session, [s["prompt"] for s in specs], keys)
        config = dict(
            checkpoint_id=checkpoint,
            source=source,
            batch_size=int(batch_size),
            prompt_text_sha256=text_sha,
            layers=identity["layers"],
            width=identity["width"],
            n_layers=identity["n_layers"],
            n_heads=identity["n_heads"],
            plan=plan,
        )
        _write_json(path, dict(config=config, fingerprint=_hash(config)))
    manifest_doc = _read_json(path)
    config = manifest_doc["config"]
    if (_hash(config) != manifest_doc["fingerprint"]
            or config["checkpoint_id"] != checkpoint
            or config["source"] != source
            or config["batch_size"] != int(batch_size)
            or config["prompt_text_sha256"] != text_sha
            or config["plan"]["keys"] != keys):
        raise ValueError(f"Invalid M023 manifest for {source}")
    return config, manifest_doc["fingerprint"]


def _verify_prereg(prereg_path: Path | None, expected_sha: str | None = None) -> dict[str, Any] | None:
    if prereg_path is None:
        return None
    p = Path(prereg_path)
    if not p.is_file():
        raise FileNotFoundError(f"Preregistration file not found: {p}")
    raw = p.read_bytes()
    if not raw:
        raise ValueError(f"Preregistration file is empty: {p}")
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"Preregistration SHA-256 mismatch: {sha} != {expected_sha}")
    return dict(path=str(p), sha256=sha, bytes=len(raw))


def batch_budget(
    battery: dict[str, Any],
    batch_size: int = DEFAULT_BATCH_SIZE,
    *,
    stage1_only: bool = False,
) -> dict[str, Any]:
    """Compute exact M023 forward-batch budget for P7 valid batch sizes `{6, 12, 18, 36}`."""
    if int(batch_size) not in VALID_BATCH_SIZES:
        raise ValueError(
            f"M023 requires batch_size in {VALID_BATCH_SIZES} (multiple of 6 dividing 72 and 36); got {batch_size}"
        )
    plans = prompt_plans(battery)
    b_s1_sec1 = math.ceil(len(plans[SEC1_PASS]) / batch_size)
    b_s1_sec2 = math.ceil(len(plans[SEC2_PASS]) / batch_size)
    s1_total = b_s1_sec1 + b_s1_sec2 + 2  # +2 singleton equivalence checks

    b_disc = math.ceil(72 / batch_size)  # 12 sec1_discovery scenarios x 6 rows
    b_seal = math.ceil(72 / batch_size)  # 12 sec1_sealed scenarios x 6 rows

    s0_zero_hooks = 2
    s2a_disc_swap_curve = 9 * b_disc
    s2a_disc_dose_sweep = len(metrics.LINEAR_CLAMP_MULTIPLIERS) * 2 * b_disc
    s2a_disc_total = s2a_disc_swap_curve + s2a_disc_dose_sweep

    # Sealed Test A swaps: 7 bland-target arms (s1_full, first_half, second_half, scrambled,
    # s2_name, s1_end, s2_name_late -> 2 dirs each = 14) + 1 bidirectional = 15 sweeps!
    # Sealed Test A2 clamps: 3 arms x 2 signs = 6 sweeps.
    s2a_seal_swaps = 15 * b_seal
    s2a_seal_clamps = 6 * b_seal
    s2a_seal_total = s2a_seal_swaps + s2a_seal_clamps

    # Sealed Test B: 9 head-knockout arms (includes B2 rand_heads_norm_k5pct!).
    s2b_seal_total = len(metrics.ALL_TEST_B_ARMS) * b_seal

    total = s1_total if stage1_only else (s1_total + s0_zero_hooks + s2a_disc_total + s2a_seal_total + s2b_seal_total)
    return dict(
        batch_size=int(batch_size),
        scenario_intact=True,
        stage1_batches=dict(
            sec1_main=b_s1_sec1,
            sec2_main=b_s1_sec2,
            singletons=2,
            total=s1_total,
        ),
        stage0_zero_hook_batches=0 if stage1_only else s0_zero_hooks,
        stage2a_discovery_batches=0 if stage1_only else dict(
            swap_curve_9layer=s2a_disc_swap_curve,
            linear_dose_sweep=s2a_disc_dose_sweep,
            total=s2a_disc_total,
        ),
        stage2a_sealed_batches=0 if stage1_only else dict(
            swap_arms=s2a_seal_swaps,
            clamp_arms=s2a_seal_clamps,
            total=s2a_seal_total,
        ),
        stage2b_sealed_batches=0 if stage1_only else dict(
            arms=len(metrics.ALL_TEST_B_ARMS),
            batches_per_arm=b_seal,
            total=s2b_seal_total,
        ),
        forward_batches_per_model=total,
    )


def verify_offline_tokenizers_dry_run(
    models: Sequence[str],
    battery: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact-equal `s1_history` lengths & spans across all 36 matched_positive scenarios offline."""
    hf_cache = ROOT / "cache/hf"
    if hf_cache.is_dir():
        os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    plans = prompt_plans(battery)
    results: dict[str, Any] = {}
    for repo in models:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        model_info: dict[str, Any] = dict(all_s1_lengths_equal=True, passes={})
        for source in STAGE1_PASSES:
            specs = plans[source]
            enc = encode_m023_pass(tok, source, specs, repo=repo, battery=battery)
            s1_lens = [en - st + 1 for st, en in zip(enc["s1_starts"], enc["s1_ends"], strict=True)]
            s2_setup_lens = [en - st + 1 for st, en in zip(enc["s2_setup_starts"], enc["s2_setup_ends"], strict=True)]
            model_info["passes"][source] = dict(
                n_scenarios=len(specs) // 6,
                n_prompts=len(specs),
                s1_len_min=int(min(s1_lens)),
                s1_len_max=int(max(s1_lens)),
                s2_setup_len_min=int(min(s2_setup_lens)),
                s2_setup_len_max=int(max(s2_setup_lens)),
                target_a_id=int(enc["target_a_ids"][0]),
                target_b_id=int(enc["target_b_ids"][0]),
                bos_token_id=tok.bos_token_id,
            )
        results[repo] = model_info
    return results


def scan_model(
    repo: str,
    battery: dict[str, Any],
    digest: str,
    args: argparse.Namespace,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run or offline-replay M023 Stage 1, Stage 0 guards, Stage 2A & Stage 2B."""
    root = args.cache_dir / m006._slug(repo)
    session, deployment = None, None
    prereg_info = _verify_prereg(args.prereg_path, args.prereg_sha256)

    if args.analyze_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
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
        raise ValueError("Checkpoint identity or 9-layer grid mismatch")

    batch_size = int(args.batch_size)
    shard_manifest: dict[str, str] = {}
    report: dict[str, Any] = dict(
        model_id=repo,
        battery_sha256=digest,
        preregistration=prereg_info,
        hf_revision=identity["hf_revision"],
        checkpoint_id=checkpoint,
        architecture=dict(
            n_layers=int(identity["n_layers"]),
            n_heads=int(identity["n_heads"]),
            head_dim=int(identity["head_dim"]),
            d_model=int(identity["width"]),
            rms_eps=float(identity["rms_eps"]),
        ),
        depth_grid=identity["layers"],
        seed=int(args.seed),
        batch_size=batch_size,
        session_metadata=identity["session_metadata"],
        ndif_deployment_level=deployment,
        analyze_only=bool(args.analyze_only),
        stage1_only=bool(args.stage1_only),
        shard_manifest=shard_manifest,
        status="running",
    )

    def snapshot() -> None:
        report["jobs_submitted"] = 0 if session is None else session.n_jobs_submitted
        if progress_path is not None:
            _write_json(progress_path, report)

    snapshot()
    ckpt_dir = root / checkpoint
    plans = prompt_plans(battery)

    # -------------------- Stage 1: Behavioral Baseline + Zero-.weight Head & Layer Attribution --------------------
    s1_raw: dict[str, dict[str, np.ndarray]] = {}
    s1_meta_info: dict[str, Any] = {}
    s1_configs: dict[str, dict[str, Any]] = {}
    s1_fps: dict[str, str] = {}

    for source in STAGE1_PASSES:
        m_path = ckpt_dir / f"{source}-{batch_size}.json"
        config, fp = _pass_manifest(
            session, checkpoint, source, plans[source], battery, identity, batch_size, m_path,
        )
        s1_configs[source] = config
        s1_fps[source] = fp
        with m010._pass_cache(root, fp, writable=session is not None) as pass_dir:
            merged, equiv, pass_cons, reused = _run_stage1_pass(session, pass_dir, identity, config, shard_manifest)
        s1_raw[source] = merged
        s1_meta_info[source] = dict(
            fingerprint=fp,
            prompts=len(plans[source]),
            batch_size=batch_size,
            equivalence=equiv,
            residual_conservation=pass_cons,
            reused_batches=reused,
        )
        snapshot()

    sec1_scen_meta = scenario_meta_from_specs(plans[SEC1_PASS])
    sec2_scen_meta = scenario_meta_from_specs(plans[SEC2_PASS])
    stage1_analysis = metrics.analyze_stage1_discovery_and_heads(
        sec1_data=s1_raw[SEC1_PASS],
        sec1_meta=sec1_scen_meta,
        sec2_data=s1_raw[SEC2_PASS],
        sec2_meta=sec2_scen_meta,
        seed=int(args.seed),
    )
    report[STAGE1] = dict(
        passes=s1_meta_info,
        analysis=stage1_analysis,
    )
    snapshot()

    if args.stage1_only:
        report["status"] = "complete"
        snapshot()
        return report

    # -------------------- Stage 0: Zero-Hook Guards --------------------
    stage1_id = _hash([s1_fps[p] for p in STAGE1_PASSES])
    stage2_root = ckpt_dir / "stage2" / _hash([stage1_id, int(args.seed), batch_size])
    stage2_root.mkdir(parents=True, exist_ok=True)

    sec1_plan = s1_configs[SEC1_PASS]["plan"]
    disc_plan, disc_indices = slice_encoded_plan_by_split(sec1_plan, plans[SEC1_PASS], "discovery")
    seal_plan, seal_indices = slice_encoded_plan_by_split(sec1_plan, plans[SEC1_PASS], "sealed")

    disc_clean = {k: s1_raw[SEC1_PASS][k][disc_indices] for k in _SCALAR_KEYS}
    seal_clean = {k: s1_raw[SEC1_PASS][k][seal_indices] for k in _SCALAR_KEYS}
    disc_h_s1 = s1_raw[SEC1_PASS]["h_s1_mean"][disc_indices]

    layers = [int(L) for L in identity["layers"]]
    n_layers_total = int(identity["n_layers"])
    n_heads_total = int(identity["n_heads"])

    b0_disc = _slice_plan_range(disc_plan, 0, min(batch_size, len(disc_plan["ids"])))
    b0_clean = {k: disc_clean[k][: len(b0_disc["ids"])] for k in _SCALAR_KEYS}
    zero_dir = stage2_root / STAGE0
    mid_layer = layers[len(layers) // 2]

    zh_swap_fp = _hash([checkpoint, "zero_hook_swap", b0_disc["ids"], mid_layer])
    zh_swap = _cached_shard(
        zero_dir / "zero_hook_swap.npz",
        zh_swap_fp,
        _expected_scalar_shapes(len(b0_disc["ids"])),
        "zero_hook_swap",
        None if session is None else (
            lambda: trace_stage2a_span_swap(
                session, b0_disc["ids"], b0_disc["target_a_ids"], b0_disc["target_b_ids"],
                layer=mid_layer, swaps=[],
            )
        ),
        shard_manifest,
    )
    zh_ko_fp = _hash([checkpoint, "zero_hook_ko", b0_disc["ids"], b0_disc["s1_ends"]])
    zh_ko = _cached_shard(
        zero_dir / "zero_hook_ko.npz",
        zh_ko_fp,
        _expected_scalar_shapes(len(b0_disc["ids"])),
        "zero_hook_ko",
        None if session is None else (
            lambda: trace_stage2b_head_knockout(
                session, b0_disc["ids"], b0_disc["s1_ends"],
                b0_disc["target_a_ids"], b0_disc["target_b_ids"],
                heads_by_layer={},
            )
        ),
        shard_manifest,
    )
    report[STAGE0] = dict(
        zero_hook_swap=check_zero_hook_drift(b0_clean, zh_swap, "stage2a_span_swap"),
        zero_hook_knockout=check_zero_hook_drift(b0_clean, zh_ko, "stage2b_head_knockout"),
    )
    snapshot()

    # -------------------- Stage 2A Discovery: 9-Layer Swap Curve + Linear Calibration --------------------
    s2a_root = stage2_root / STAGE2A
    disc_swap_by_layer: dict[int, dict[str, np.ndarray]] = {}
    for L in layers:
        disc_swap_by_layer[L] = _run_swap_sweep(
            session, s2a_root / "discovery_swap_curve" / f"L{L}", checkpoint,
            f"disc_swap_L{L}", disc_plan, batch_size,
            layer=L, mode="bidirectional_s1", seed=int(args.seed), manifest=shard_manifest,
        )
        snapshot()

    disc_domains = [m["domain"] for m in sec1_scen_meta if m["split"] == "discovery"]
    target_spec_path = s2a_root / "stage2a_targets.json"
    target_vec_path = s2a_root / "stage2a_vectors.npz"

    # P6: ALWAYS compute Stage 2A targets from Stage 1 + Stage 2A-disc shards and fail closed on replay mismatch!
    t_computed, v_computed = metrics.select_stage2a_discovery_targets(
        layers=layers,
        n_layers_total=n_layers_total,
        disc_clean_scalars=disc_clean,
        disc_s1_swap_by_layer=disc_swap_by_layer,
        disc_h_s1_mean=disc_h_s1,
        disc_domains=disc_domains,
        seed=int(args.seed),
    )
    t_computed_sha = _hash(t_computed)
    if not target_spec_path.is_file() and not args.analyze_only:
        _immutable_npz(target_vec_path, **v_computed)
        _write_json(target_spec_path, dict(spec=t_computed, spec_sha256=t_computed_sha))

    t_stored = _read_json(target_spec_path)
    t_spec = t_stored["spec"]
    if t_stored["spec_sha256"] != _hash(t_spec) or t_stored["spec_sha256"] != t_computed_sha or t_spec != t_computed:
        raise ValueError("Frozen Stage 2A target specification mismatch vs recomputed discovery shards")
    with np.load(target_vec_path, allow_pickle=False) as vec_npz:
        t_vecs = {k: vec_npz[k] for k in vec_npz.files}
    for vname in ("v_s1_role", "v_s1_rand"):
        if (vname not in t_vecs
                or metrics._vector_record(t_vecs[vname])["sha256"] != t_spec["vectors"][vname]["sha256"]
                or metrics._vector_record(t_vecs[vname])["sha256"] != metrics._vector_record(v_computed[vname])["sha256"]):
            raise ValueError(f"Frozen Stage 2A vector {vname} checksum mismatch vs recomputed discovery shards")
    shard_manifest[str(target_vec_path)] = hashlib.sha256(target_vec_path.read_bytes()).hexdigest()

    L_read = int(t_spec["L_read"])
    L_late = int(t_spec["L_late"])
    L_s1_star = int(t_spec["L_s1_star"])
    s1_role_norm = float(t_spec["s1_role_norm"])

    # Discovery-only s1_span_linear_clamp dose sweep.
    disc_dose_sweeps: dict[tuple[float, str], dict[str, np.ndarray]] = {}
    for mult in metrics.LINEAR_CLAMP_MULTIPLIERS:
        for sign_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            alpha = sgn * float(mult) * s1_role_norm
            tag = f"disc_clamp_m{int(round(mult * 100)):03d}_{sign_lbl}"
            res_sw, _ = _run_clamp_sweep(
                session, s2a_root / "discovery_dose_sweep" / tag, checkpoint, tag,
                disc_plan, batch_size, layer=L_s1_star, v_unit=t_vecs["v_s1_role"],
                span_kind="s1_history", target_slots="all", alpha=alpha, manifest=shard_manifest,
            )
            disc_dose_sweeps[(float(mult), sign_lbl)] = res_sw
            snapshot()

    cal_path = s2a_root / "linear_calibration.json"
    cal_computed = metrics.calibrate_s1_linear_alpha(
        disc_clean_scalars=disc_clean,
        disc_dose_sweeps=disc_dose_sweeps,
        s1_role_norm=s1_role_norm,
        seed=int(args.seed),
    )
    if not cal_path.is_file() and not args.analyze_only:
        _write_json(cal_path, dict(calibration=cal_computed, calibration_sha256=_hash(cal_computed)))
    cal_stored = _read_json(cal_path)
    if cal_stored["calibration_sha256"] != _hash(cal_computed):
        raise ValueError("Frozen Stage 2A linear calibration mismatch on replay")
    calibration = cal_computed
    alpha_star = float(calibration["alpha_star"])

    # -------------------- Stage 2A Sealed: Span Swaps (with B3 Half-Spans) & Linear Clamps --------------------
    s2a_seal_dir = s2a_root / "sealed"
    swap_arms: dict[str, Any] = {}
    bland_swap_specs = (
        ("s1_full_swap", L_read, "bland_from_role_a_s1", "bland_from_role_b_s1"),
        ("s1_first_half_swap", L_read, "bland_from_role_a_s1_first_half", "bland_from_role_b_s1_first_half"),
        ("s1_second_half_swap", L_read, "bland_from_role_a_s1_second_half", "bland_from_role_b_s1_second_half"),
        ("s1_scrambled_swap", L_read, "bland_from_role_a_s1_scrambled", "bland_from_role_b_s1_scrambled"),
        ("s2_name_full_swap", L_read, "bland_from_role_a_s2_name", "bland_from_role_b_s2_name"),
        ("s1_end_full_swap", L_read, "bland_from_role_a_s1_end", "bland_from_role_b_s1_end"),
        ("s2_name_full_swap_late", L_late, "bland_from_role_a_s2_name", "bland_from_role_b_s2_name"),
    )
    for arm_name, ly, mode_a, mode_b in bland_swap_specs:
        to_a = _run_swap_sweep(
            session, s2a_seal_dir / arm_name / "to_role_a", checkpoint, f"{arm_name}_to_a",
            seal_plan, batch_size, layer=ly, mode=mode_a, seed=int(args.seed), manifest=shard_manifest,
        )
        to_b = _run_swap_sweep(
            session, s2a_seal_dir / arm_name / "to_role_b", checkpoint, f"{arm_name}_to_b",
            seal_plan, batch_size, layer=ly, mode=mode_b, seed=int(args.seed), manifest=shard_manifest,
        )
        swap_arms[arm_name] = dict(to_role_a=to_a, to_role_b=to_b)
        snapshot()

    swap_arms["s1_full_swap_bidirectional"] = _run_swap_sweep(
        session, s2a_seal_dir / "s1_full_swap_bidirectional", checkpoint, "s1_full_swap_bidirectional",
        seal_plan, batch_size, layer=L_read, mode="bidirectional_s1", seed=int(args.seed), manifest=shard_manifest,
    )
    snapshot()

    clamp_arms: dict[str, Any] = {}
    clamp_token_counts: dict[str, list[int]] = {}
    clamp_specs = (
        ("s1_span_linear_clamp", t_vecs["v_s1_role"], "s1_history", "all"),
        ("s1_span_random_clamp", t_vecs["v_s1_rand"], "s1_history", "bland"),
        ("s2_setup_wrong_span_clamp", t_vecs["v_s1_role"], "s2_setup", "bland"),
    )
    for arm_name, vec, span_kind, slots in clamp_specs:
        pos_res, tok_cnts = _run_clamp_sweep(
            session, s2a_seal_dir / arm_name / "pos", checkpoint, f"{arm_name}_pos",
            seal_plan, batch_size, layer=L_s1_star, v_unit=vec,
            span_kind=span_kind, target_slots=slots, alpha=+alpha_star, manifest=shard_manifest,
        )
        neg_res, _ = _run_clamp_sweep(
            session, s2a_seal_dir / arm_name / "neg", checkpoint, f"{arm_name}_neg",
            seal_plan, batch_size, layer=L_s1_star, v_unit=vec,
            span_kind=span_kind, target_slots=slots, alpha=-alpha_star, manifest=shard_manifest,
        )
        clamp_arms[arm_name] = dict(pos=pos_res, neg=neg_res)
        clamp_token_counts[arm_name] = tok_cnts
        snapshot()

    test_a_report = metrics.score_test_a_sealed(
        sealed_clean=seal_clean,
        swap_arms=swap_arms,
        clamp_arms=clamp_arms,
        calibration_ok=bool(calibration["calibration_ok"]),
        n_scenarios=len(seal_indices) // 6,
        seed=int(args.seed),
    )
    report[STAGE2A] = dict(
        discovery_targets=t_spec,
        linear_calibration=calibration,
        clamp_token_counts={
            k: dict(per_scenario=v, mean=float(np.mean(v)), min=int(min(v)), max=int(max(v)))
            for k, v in clamp_token_counts.items()
        },
        sealed_results=test_a_report,
    )
    snapshot()

    # -------------------- Stage 2B Sealed: Sparse Attention-Head Knockout --------------------
    s2b_root = stage2_root / STAGE2B
    disc_masks = stage1_analysis["discovery_heads"]["masks"]
    test_b_arm_payloads: dict[str, dict[str, np.ndarray]] = {}

    for arm_name in metrics.ALL_TEST_B_ARMS:
        if arm_name == "all_heads_s2_bland":
            hbl = {L: list(range(n_heads_total)) for L in range(n_layers_total)}
        else:
            raw_hbl = disc_masks[arm_name]["heads_by_layer"]
            hbl = {int(L): [int(h) for h in hs] for L, hs in raw_hbl.items()}
        test_b_arm_payloads[arm_name] = _run_head_knockout_sweep(
            session, s2b_root / arm_name, checkpoint, f"test_b_{arm_name}",
            seal_plan, batch_size, heads_by_layer=hbl, manifest=shard_manifest,
        )
        snapshot()

    test_b_report = metrics.score_test_b_sealed(
        sealed_clean=seal_clean,
        arms=test_b_arm_payloads,
        n_scenarios=len(seal_indices) // 6,
        seed=int(args.seed),
    )
    report[STAGE2B] = dict(
        frozen_discovery_masks=disc_masks,
        sealed_results=test_b_report,
    )

    # -------------------- Final B4 Validity-Gated 2x2 Outcome Classification --------------------
    sealed_attrib = stage1_analysis["activation_attribution"]["sec1_sealed"]
    outcome = metrics.classify_m023_outcome(
        test_a_report=test_a_report,
        test_b_report=test_b_report,
        stage1_attribution_sealed=sealed_attrib,
    )
    report["verdict"] = outcome
    report["summary"] = dict(
        outcome_label=outcome["outcome_label"],
        valid=outcome["valid"],
        invalid_reasons=outcome["invalid_reasons"],
        test_a_pass=outcome["test_a_pass"],
        test_a_sublabel=outcome["test_a_sublabel"],
        test_a_beyond_endpoint_and_name=outcome["test_a_beyond_endpoint_and_name"],
        test_a2_linear_pass=outcome["test_a2_linear_pass"],
        test_b_pass=outcome["test_b_pass"],
        all_heads_reachability_pass=outcome["all_heads_reachability_pass"],
        L_read=L_read,
        L_late=L_late,
        L_s1_star=L_s1_star,
        alpha_star=alpha_star,
        sealed_clean_gap=float(stage1_analysis["behavioral"]["sec1_sealed"]["role_gap"]["mean"]),
        attention_decision_share=sealed_attrib["attention_decision_share"],
        mlp_decision_share=sealed_attrib["mlp_decision_share"],
        attention_energy_share=sealed_attrib["attention_energy_share"],
        mlp_energy_share=sealed_attrib["mlp_energy_share"],
        resid_conserv_min_cos=sealed_attrib["resid_conserv_min_cos"],
        resid_conserv_max_rel_err=sealed_attrib["resid_conserv_max_rel_err"],
        mde_disclosure_text=outcome["mde_disclosure_text"],
    )
    report["status"] = "complete"
    snapshot()
    return report


# ---------------------------------------------------------------------------
# Subprocess Worker & CLI Entrypoint
# ---------------------------------------------------------------------------

def _worker(repo: str, digest: str, args: argparse.Namespace, dest: Path) -> None:
    try:
        battery, loaded_digest = load_battery(args.battery)
        if loaded_digest != digest:
            raise ValueError("Worker battery SHA-256 differs from launcher")
        report = scan_model(repo, battery, loaded_digest, args, dest)
    except Exception as exc:
        report = _read_json(dest) if dest.is_file() else dict(model_id=repo, battery_sha256=digest)
        report.update(
            status="timeout" if isinstance(exc, TimeoutError) else "failed",
            error=m006._error(exc),
        )
    _write_json(dest, report)


def _run_model(repo: str, digest: str, args: argparse.Namespace) -> dict[str, Any]:
    with TemporaryDirectory(dir=args.output_dir) as staging:
        progress = Path(staging) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_worker, args=(repo, digest, args, progress),
        )
        worker.start()
        try:
            worker.join(args.timeout)
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        report = _read_json(progress) if progress.is_file() else dict(model_id=repo, battery_sha256=digest)
        if timed_out:
            report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
        elif worker.exitcode != 0:
            report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
    _write_json(args.output_dir / (m006._slug(repo) + ".json"), report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="m023_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path)
    parser.add_argument("--prereg-path", type=Path)
    parser.add_argument("--prereg-sha256")
    parser.add_argument("--allow-no-prereg", action="store_true")
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.output_dir = args.output_dir or args.cache_dir / "reports"
    if (not np.isfinite(args.timeout)
            or args.timeout <= 0
            or int(args.batch_size) not in VALID_BATCH_SIZES
            or args.seed < 0):
        parser.error(
            f"batch-size must be in {VALID_BATCH_SIZES} (multiple of 6 dividing 72 and 36), "
            "timeout positive finite, seed nonnegative"
        )
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    # P8: Require --prereg-path on live NDIF runs unless --allow-no-prereg is explicitly passed.
    if (not args.dry_run and not args.analyze_only
            and args.prereg_path is None and not args.allow_no_prereg):
        parser.error("Live NDIF runs require --prereg-path (or explicit --allow-no-prereg)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    battery, digest = load_battery(args.battery)
    prereg_info = _verify_prereg(args.prereg_path, args.prereg_sha256)

    if args.dry_run:
        budget = batch_budget(battery, args.batch_size, stage1_only=args.stage1_only)
        tok_check = verify_offline_tokenizers_dry_run(args.models, battery)
        print(json.dumps(dict(
            battery_sha256=digest,
            preregistration=prereg_info,
            models=args.models,
            stage1_only=args.stage1_only,
            tokenizer_verification=tok_check,
            batch_plan=budget,
        ), indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = dict(
        battery_sha256=digest,
        preregistration=prereg_info,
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
        _write_json(args.output_dir / "m023_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(row["status"] not in ("complete", "skipped") for row in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
