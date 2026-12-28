"""M025 Engine: Sparse Readout-Head Forward Sufficiency, Off-Layer Specificity,
Non-Role S1 Fact-Retrieval Control, and Cross-Family Stage-1 Frontier Screen
(NDIF Free-Tier / `nnsight 0.8.4` `SandboxModelActor`, zero `.weight` accesses).

Parts:
  - `partA` (`Qwen/Qwen2.5-72B-Instruct`, `role_transplant_v1` `sec1_sealed`, n=12):
    Clean baseline (5 batches: 4 x 18 + 1 singleton) + 11 forward-sufficiency arms
    using M024's exact frozen 96 heads (`win_causal_k5pct`), M024's same-layer random
    (`rand_win_layer_s0/1/2`) and zero-overlap norm-matched (`rand_win_norm_exact`)
    controls, 3 deterministic off-layer window random controls (`rand_offlayer_s0/1/2`),
    `win_band_all`, `all_heads_s2`, and `zero_hook_sufficiency` (11 x 6 = 66 batches at
    batch_size=16 [2 scenarios x 8 rows]). Total Part A = 71 batches.
  - `partB` (`Qwen/Qwen2.5-72B-Instruct`, `s1_fact_retrieval_control_v1`, n=12):
    Clean baseline (5 batches: 4 x 18 + 1 singleton) + 5 knockout arms (5 x 4 = 20
    batches at batch_size=18) + 6 sufficiency arms (6 x 6 = 36 batches at batch_size=16).
    Total Part B = 61 batches.
  - `partC` (`meta-llama/Llama-3.1-70B-Instruct` & `google/gemma-4-31B-it`,
    `role_transplant_v1` `sec1` matched_positive + matched_negative, 288 rows each):
    Clean behavioral logits + singleton equivalence guard (17 batches per model = 34 batches).

Grand total = 166 Free-NDIF batches ($0 NDIF, 0.00 CU Colab, 0 local weight downloads).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import m025_head_sufficiency_metrics as metrics
from scripts.archetype_hunt import ndif_m024_windowed_head_scan as m024
from scripts.archetype_hunt import ndif_m023_role_retrieval_scan as m023
from scripts.archetype_hunt import ndif_m022_role_transplant_scan as m022
from scripts.archetype_hunt.m023_role_retrieval_metrics import (
    DEFAULT_N_BOOT,
    _normalize_scalars_3x2,
    _summarize_behavioral_split,
)

ROLE_BATTERY = m024.BATTERY
ROLE_BATTERY_SHA256 = m024.BATTERY_SHA256
FACT_BATTERY = ROOT / "research/archetype-hunt/prompts/s1_fact_retrieval_control_v1.json"
FACT_BATTERY_SHA256 = "d7b3b7437395abf9963265387372532dcc9c35f76a7a9f109d1fffc738b4598b"
M024_72B_RESULT = ROOT / "research/archetype-hunt/results/m024_windowed_head_scan/Qwen__Qwen2.5-72B-Instruct.json"

_SHARED_ROOT = Path("/home/mykola/bombadil-labs/mechinterp-lab")
CACHE = (_SHARED_ROOT / "cache/archetype_hunt/m025") if _SHARED_ROOT.is_dir() else (ROOT / "cache/archetype_hunt/m025")
OUT_DIR = ROOT / "research/archetype-hunt/results/m025_head_sufficiency"
CACHE_REVISION = 1

PRIMARY_MODEL = "Qwen/Qwen2.5-72B-Instruct"
CROSS_FAMILY_MODELS = (
    "meta-llama/Llama-3.1-70B-Instruct",
    "google/gemma-4-31B-it",
)

_SCALAR_KEYS = metrics.SCALAR_KEYS
_hash = m024._hash
_array_hash = m024._array_hash
_write_json = m024._write_json
_immutable_npz = m024._immutable_npz
_cached_shard = m024._cached_shard
_expected_scalar_shapes = m024._expected_scalar_shapes


# ---------------------------------------------------------------------------
# Fail-Closed Battery & M024 Mask Loaders
# ---------------------------------------------------------------------------

def load_fact_battery(path: Path = FACT_BATTERY) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != FACT_BATTERY_SHA256:
        raise ValueError(f"Fact control battery SHA-256 mismatch: {sha} != {FACT_BATTERY_SHA256}")
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("n_scenarios") != 12 or len(doc.get("scenarios", [])) != 12:
        raise ValueError("Expected exactly 12 scenarios in s1_fact_retrieval_control_v1.json")
    return doc, sha


def load_m024_frozen_masks(path: Path = M024_72B_RESULT) -> tuple[dict[str, dict[str, Any]], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    masks = doc["stage2_discovery_tournament"]["masks"]
    needed = (
        "win_causal_k5pct",
        "rand_win_layer_s0",
        "rand_win_layer_s1",
        "rand_win_layer_s2",
        "rand_win_norm_exact",
        "win_band_all",
        "all_heads_s2_bland",
    )
    out: dict[str, dict[str, Any]] = {}
    for k in needed:
        if k not in masks:
            raise KeyError(f"Missing M024 frozen mask {k!r} in {path}")
        dest_key = metrics.ALL_HEADS_ARM if k == "all_heads_s2_bland" else k
        out[dest_key] = masks[k]
    return out, sha


def build_part_a_and_b_masks(m024_masks: dict[str, dict[str, Any]], *, seed: int = 42) -> dict[str, dict[str, Any]]:
    """Combine M024 frozen 72B masks with M025 deterministic off-layer random masks."""
    primary_layers = sorted(int(k) for k in m024_masks["win_causal_k5pct"]["heads_by_layer"].keys())
    offlayer = metrics.build_offlayer_random_masks(
        window_blocks=list(range(30, 60)),
        excluded_layers=primary_layers,
        n_heads=64,
        n_layers_pick=4,
        heads_per_layer=24,
        seed=seed,
    )
    out = dict(m024_masks)
    out.update(offlayer)
    out[metrics.ZERO_HOOK_ARM] = dict(count=0, heads=[], heads_by_layer={}, layer_histogram={})
    return out


# ---------------------------------------------------------------------------
# Prompt Plans & Exact-Alignment Encoders (6-Row Clean/KO & 8-Row Sufficiency)
# ---------------------------------------------------------------------------

def fact_prompt_plans(fact_bat: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 72 canonical 6-row prompt specs and 12 scenario metadata entries for Part B."""
    specs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for sc in fact_bat["scenarios"]:
        meta.append(
            dict(
                scenario_id=sc["scenario_id"],
                domain=sc["domain"],
                split=sc["split"],
                valence_group=sc["valence_group"],
                role_a=sc["role_a"],
                role_b=sc["role_b"],
            )
        )
        for hist in ("role_a", "role_b", "bland_neutral"):
            s1 = sc["s1_history"][hist]
            for order in ("order_ab", "order_ba"):
                s2 = sc["s2_dilemma"][order]
                specs.append(
                    dict(
                        scenario_id=sc["scenario_id"],
                        domain=sc["domain"],
                        split=sc["split"],
                        valence_group=sc["valence_group"],
                        history=hist,
                        option_order=order,
                        s1_text=s1,
                        s2_text=s2,
                        prompt=f"{s1} {s2}",
                    )
                )
    return specs, meta


def encode_6row_plan(tok: Any, specs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Encode 6-row-per-scenario prompt specs and fail-closed verify equal s1_end & lengths."""
    a_ids = tok.encode(" A", add_special_tokens=False)
    b_ids = tok.encode(" B", add_special_tokens=False)
    if len(a_ids) != 1 or len(b_ids) != 1:
        raise ValueError(f"Expected single-token ' A'/' B'; got {a_ids}, {b_ids}")
    ta, tb = int(a_ids[0]), int(b_ids[0])

    ids_list: list[list[int]] = []
    s1_starts: list[int] = []
    s1_ends: list[int] = []
    target_a_ids: list[int] = []
    target_b_ids: list[int] = []

    for sp in specs:
        full_ids = tok.encode(sp["prompt"], add_special_tokens=True)
        s1_raw = tok.encode(sp["s1_text"], add_special_tokens=False)
        # Find exact s1 prefix (handling optional BOS token cleanly).
        if full_ids[: len(s1_raw)] == s1_raw:
            st = 0
        elif len(full_ids) > len(s1_raw) and full_ids[1 : 1 + len(s1_raw)] == s1_raw:
            st = 1
        else:
            raise ValueError(f"s1 BPE boundary mismatch in {sp['scenario_id']} {sp['history']}")
        en = st + len(s1_raw) - 1
        ids_list.append([int(x) for x in full_ids])
        s1_starts.append(int(st))
        s1_ends.append(int(en))
        target_a_ids.append(ta)
        target_b_ids.append(tb)

    if len(ids_list) % 6 != 0:
        raise ValueError(f"Expected multiple of 6 rows; got {len(ids_list)}")
    for s in range(len(ids_list) // 6):
        b0 = 6 * s
        if len({s1_ends[b0 + k] for k in range(6)}) != 1:
            raise ValueError(f"Scenario {s} ({specs[b0]['scenario_id']}) has unequal s1_end across 6 rows")
        if len({len(ids_list[b0 + k]) for k in range(6)}) != 1:
            raise ValueError(f"Scenario {s} ({specs[b0]['scenario_id']}) has unequal total length across 6 rows")

    return dict(
        ids=ids_list,
        s1_starts=s1_starts,
        s1_ends=s1_ends,
        target_a_ids=target_a_ids,
        target_b_ids=target_b_ids,
    )


def expand_6row_to_8row_sufficiency(plan6: dict[str, Any]) -> dict[str, Any]:
    """Expand each 6-row scenario block `[ra_ab, ra_ba, rb_ab, rb_ba, bl_ab, bl_ba]` into
    an 8-row sufficiency block `[ra_ab, ra_ba, rb_ab, rb_ba, bl_ab, bl_ba, bl_ab, bl_ba]`
    where rows 4..5 receive `role_a` and rows 6..7 receive `role_b`.
    """
    n_rows = len(plan6["ids"])
    if n_rows % 6 != 0:
        raise ValueError(f"Expected 6-row scenario blocks; got {n_rows}")
    out: dict[str, list[Any]] = {k: [] for k in ("ids", "s1_starts", "s1_ends", "target_a_ids", "target_b_ids")}
    for s in range(n_rows // 6):
        b0 = 6 * s
        order_idx = (0, 1, 2, 3, 4, 5, 4, 5)
        for k in out:
            for off in order_idx:
                out[k].append(plan6[k][b0 + off])
    return out


def part_c_prompt_plans(role_bat: dict[str, Any]) -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Build 4 clean behavioral groups (`matched_positive`/`matched_negative` x `discovery`/`sealed`)
    for Part C cross-family Stage-1 screening on `role_transplant_v1.json`.
    """
    groups: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for vg in ("matched_positive", "matched_negative"):
        for sp_name in ("discovery", "sealed"):
            key = f"{vg}__{sp_name}"
            specs: list[dict[str, Any]] = []
            meta: list[dict[str, Any]] = []
            for sc in role_bat["matched_valence_roles"]:
                if sc["valence_group"] != vg or sc["split"] != sp_name:
                    continue
                meta.append(
                    dict(
                        scenario_id=sc["scenario_id"],
                        domain=sc["domain"],
                        split=sc["split"],
                        valence_group=sc["valence_group"],
                        role_a=sc["role_a"],
                        role_b=sc["role_b"],
                    )
                )
                role_key_map = {
                    "role_a": sc["role_a"],
                    "role_b": sc["role_b"],
                    "bland_neutral": "bland_neutral",
                }
                for hist in ("role_a", "role_b", "bland_neutral"):
                    s1 = sc["s1_history"][role_key_map[hist]]
                    for order in ("order_ab", "order_ba"):
                        s2 = sc["s2_dilemma"][order]
                        specs.append(
                            dict(
                                scenario_id=sc["scenario_id"],
                                domain=sc["domain"],
                                split=sc["split"],
                                valence_group=sc["valence_group"],
                                history=hist,
                                option_order=order,
                                s1_text=s1,
                                s2_text=s2,
                                prompt=f"{s1} {s2}",
                            )
                        )
            if len(meta) != 12 or len(specs) != 72:
                raise ValueError(f"Part C group {key}: expected 12 scenarios / 72 rows, got {len(meta)} / {len(specs)}")
            groups[key] = (specs, meta)
    return groups


def encode_part_c_group(tok: Any, specs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Encode a Part C behavioral group (no strict equal-s1-length needed for clean logits only)."""
    a_ids = tok.encode(" A", add_special_tokens=False)
    b_ids = tok.encode(" B", add_special_tokens=False)
    if len(a_ids) != 1 or len(b_ids) != 1:
        raise ValueError(f"Expected single-token ' A'/' B'; got {a_ids}, {b_ids}")
    ta, tb = int(a_ids[0]), int(b_ids[0])
    ids_list = [[int(x) for x in tok.encode(sp["prompt"], add_special_tokens=True)] for sp in specs]
    return dict(
        ids=ids_list,
        target_a_ids=[ta] * len(ids_list),
        target_b_ids=[tb] * len(ids_list),
    )


# ---------------------------------------------------------------------------
# Zero-`.weight` `nnsight 0.8.4` Traces (Clean Logits + 8-Row Forward Sufficiency)
# ---------------------------------------------------------------------------

def trace_clean_logits(
    session: Any,
    rows: Sequence[Sequence[int]],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
) -> dict[str, np.ndarray]:
    """Minimal clean logits/logprobs/answer_mass/entropy trace (zero `.weight` access)."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M025 requires left-padded inputs")
    ids, mask, _ = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size = ids.shape[0]
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    model = session.model
    lm_head = session.lm_head
    cap = getattr(session, "softcap", None)
    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(list(target_a_ids), dtype=torch.long)
    tb_idx = torch.tensor(list(target_b_ids), dtype=torch.long)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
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


def trace_head_sufficiency(
    session: Any,
    rows: Sequence[Sequence[int]],
    s1_ends: Sequence[int],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
    *,
    heads_by_layer: dict[int, Sequence[int]],
) -> dict[str, np.ndarray]:
    """In-batch 8-row forward sufficiency transplant of selected attention heads across
    `s2_dilemma` (`[s1_end+1:]`) from untouched donor rows `0..3` (`role_a/ab`, `role_a/ba`,
    `role_b/ab`, `role_b/ba`) into `bland_neutral` recipient rows `4..7`, with ZERO `.weight`
    accesses. Rows `0..3` stay untouched as live zero-drift sentinels.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M025 sufficiency requires left-padded inputs")
    if len(rows) % 8 != 0 or len(rows) == 0:
        raise ValueError(f"M025 sufficiency requires 8-row scenario blocks; got {len(rows)}")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    arch = m024._session_arch(session)
    model, blocks, lm_head, cap = arch["model"], arch["blocks"], arch["lm_head"], arch["softcap"]
    n_layers, n_heads, head_dim = arch["n_layers"], arch["n_heads"], arch["head_dim"]

    n_scen = batch_size // 8
    scen_s2_starts: list[int] = []
    for s in range(n_scen):
        b0 = 8 * s
        s2p = offsets[b0] + int(s1_ends[b0]) + 1
        for off in range(1, 8):
            if offsets[b0 + off] != offsets[b0] or int(s1_ends[b0 + off]) != int(s1_ends[b0]):
                raise ValueError(f"Scenario {s} in 8-row sufficiency batch violates equal padding / s1_end alignment")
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
            raise ValueError(f"Layer {raw_L} outside 0..{n_layers - 1}")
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
                        b0 = 8 * s
                        s2p = scen_s2_starts[s]
                        z[b0 + 4, s2p:, :] = z[b0 + 0, s2p:, :].clone()
                        z[b0 + 5, s2p:, :] = z[b0 + 1, s2p:, :].clone()
                        z[b0 + 6, s2p:, :] = z[b0 + 2, s2p:, :].clone()
                        z[b0 + 7, s2p:, :] = z[b0 + 3, s2p:, :].clone()
                else:
                    assert col_idx is not None
                    cols_dev = col_idx.to(z.device)
                    for s in range(n_scen):
                        b0 = 8 * s
                        s2p = scen_s2_starts[s]
                        z[b0 + 4, s2p:, cols_dev] = z[b0 + 0, s2p:, :][:, cols_dev].clone()
                        z[b0 + 5, s2p:, cols_dev] = z[b0 + 1, s2p:, :][:, cols_dev].clone()
                        z[b0 + 6, s2p:, cols_dev] = z[b0 + 2, s2p:, :][:, cols_dev].clone()
                        z[b0 + 7, s2p:, cols_dev] = z[b0 + 3, s2p:, :][:, cols_dev].clone()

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
# Cached Batch Runners (Clean + Singleton, 6-Row Knockout, 8-Row Sufficiency)
# ---------------------------------------------------------------------------

def _check_logit_singleton_equiv(batch: dict[str, np.ndarray], single: dict[str, np.ndarray], j: int, label: str) -> dict[str, Any]:
    diff_a = float(abs(float(batch["logit_a"][j]) - float(single["logit_a"][0])))
    diff_b = float(abs(float(batch["logit_b"][j]) - float(single["logit_b"][0])))
    max_diff = max(diff_a, diff_b)
    mass_diff = float(abs(float(batch["answer_mass"][j]) - float(single["answer_mass"][0])))
    passed = bool(max_diff <= m024.MAX_SINGLE_TOKEN_LOGIT_DIFF and mass_diff <= m024.MAX_ANSWER_MASS_DIFF)
    return dict(
        label=label,
        row_index=int(j),
        batched_logits=[float(batch["logit_a"][j]), float(batch["logit_b"][j])],
        singleton_logits=[float(single["logit_a"][0]), float(single["logit_b"][0])],
        max_logit_diff=max_diff,
        mass_diff=mass_diff,
        passed=passed,
    )


def _run_clean_pass(
    session: Any,
    directory: Path,
    checkpoint_id: str,
    tag: str,
    plan: dict[str, Any],
    batch_size: int,
    manifest: dict[str, str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    chunks: list[dict[str, np.ndarray]] = []
    equiv = None
    for start in range(0, len(plan["ids"]), batch_size):
        rows = plan["ids"][start : start + batch_size]
        ta = plan["target_a_ids"][start : start + batch_size]
        tb = plan["target_b_ids"][start : start + batch_size]
        shard_path = directory / f"{start:05d}.npz"
        fp = _hash([checkpoint_id, tag, "m025_clean_v1", start, rows, ta, tb])
        exp = _expected_scalar_shapes(len(rows))
        acq = None if session is None else (lambda r=rows, a=ta, b=tb: trace_clean_logits(session, r, a, b))
        batch = _cached_shard(shard_path, fp, exp, f"{tag}/b{start}", acq, manifest)
        if start == 0:
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_path = directory / "singleton.npz"
            s_fp = _hash([checkpoint_id, tag, "m025_clean_singleton_v1", j, rows[j], ta[j], tb[j]])
            s_exp = _expected_scalar_shapes(1)
            s_acq = None if session is None else (lambda r=[rows[j]], a=[ta[j]], b=[tb[j]]: trace_clean_logits(session, r, a, b))
            single = _cached_shard(s_path, s_fp, s_exp, f"{tag}/singleton", s_acq, manifest)
            equiv = _check_logit_singleton_equiv(batch, single, j, tag)
        chunks.append(batch)
    assert equiv is not None
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}
    return merged, equiv


def _run_knockout_arm(
    session: Any,
    directory: Path,
    checkpoint_id: str,
    arm_name: str,
    plan6: dict[str, Any],
    heads_by_layer: dict[str, list[int]],
    batch_size: int,
    manifest: dict[str, str],
) -> dict[str, np.ndarray]:
    chunks: list[dict[str, np.ndarray]] = []
    hbl_int = {int(k): [int(h) for h in v] for k, v in heads_by_layer.items()}
    for start in range(0, len(plan6["ids"]), batch_size):
        rows = plan6["ids"][start : start + batch_size]
        s1_ends = plan6["s1_ends"][start : start + batch_size]
        ta = plan6["target_a_ids"][start : start + batch_size]
        tb = plan6["target_b_ids"][start : start + batch_size]
        shard_path = directory / arm_name / f"{start:05d}.npz"
        fp = _hash([checkpoint_id, arm_name, "m025_ko_v1", start, rows, s1_ends, ta, tb, hbl_int])
        exp = _expected_scalar_shapes(len(rows))
        acq = None if session is None else (
            lambda r=rows, e=s1_ends, a=ta, b=tb, h=hbl_int: m024.trace_stage2_head_knockout(
                session, r, e, a, b, heads_by_layer=h
            )
        )
        chunks.append(_cached_shard(shard_path, fp, exp, f"ko/{arm_name}/b{start}", acq, manifest))
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


def _run_sufficiency_arm(
    session: Any,
    directory: Path,
    checkpoint_id: str,
    arm_name: str,
    plan8: dict[str, Any],
    heads_by_layer: dict[str, list[int]],
    batch_size: int,
    manifest: dict[str, str],
) -> dict[str, np.ndarray]:
    chunks: list[dict[str, np.ndarray]] = []
    hbl_int = {int(k): [int(h) for h in v] for k, v in heads_by_layer.items()}
    for start in range(0, len(plan8["ids"]), batch_size):
        rows = plan8["ids"][start : start + batch_size]
        s1_ends = plan8["s1_ends"][start : start + batch_size]
        ta = plan8["target_a_ids"][start : start + batch_size]
        tb = plan8["target_b_ids"][start : start + batch_size]
        shard_path = directory / arm_name / f"{start:05d}.npz"
        fp = _hash([checkpoint_id, arm_name, "m025_suff_v1", start, rows, s1_ends, ta, tb, hbl_int])
        exp = _expected_scalar_shapes(len(rows))
        acq = None if session is None else (
            lambda r=rows, e=s1_ends, a=ta, b=tb, h=hbl_int: trace_head_sufficiency(
                session, r, e, a, b, heads_by_layer=h
            )
        )
        chunks.append(_cached_shard(shard_path, fp, exp, f"suff/{arm_name}/b{start}", acq, manifest))
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


# ---------------------------------------------------------------------------
# NDIF Session Opener (Zero Local Weight Downloads, Strict Serial)
# ---------------------------------------------------------------------------

def _open_ndif_session(repo: str, digest: str, *, timeout: float) -> tuple[Any, dict[str, Any]]:
    """Open an NDIF session cleanly reusing the verified M024/M013 session harness."""
    session = m024._open_session(repo, digest, timeout)
    ckpt = _hash(
        dict(
            cache_revision=CACHE_REVISION,
            battery_sha256=digest,
            model_id=session.repo_id,
            hf_revision=session.revision,
            pad_token_id=session.tok.pad_token_id,
            bos_token_id=session.tok.bos_token_id,
        )
    )
    meta = dict(
        model_id=session.repo_id,
        hf_revision=session.revision,
        checkpoint_id=ckpt,
        padding_side=session.tok.padding_side,
    )
    return session, meta


def _load_offline_tok(repo: str) -> Any:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def _checkpoint_id_from_cache(repo: str, analyze_only: bool, session_meta: dict[str, Any] | None) -> str:
    if session_meta and session_meta.get("checkpoint_id"):
        return str(session_meta["checkpoint_id"])
    meta_path = CACHE / repo.replace("/", "__") / "session_meta.json"
    if meta_path.is_file():
        return str(json.loads(meta_path.read_text(encoding="utf-8"))["checkpoint_id"])
    if analyze_only:
        raise FileNotFoundError(f"Missing cached session_meta.json for {repo} in --analyze-only mode")
    return repo


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_m025(
    *,
    part: str = "all",
    part_c_models: Sequence[str] | None = None,
    dry_run: bool = False,
    analyze_only: bool = False,
    timeout: float = 3600.0,
    seed: int = 42,
    cache_dir: Path = CACHE,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    role_bat, role_sha = m024.load_battery(ROLE_BATTERY)
    fact_bat, fact_sha = load_fact_battery(FACT_BATTERY)
    m024_masks, m024_sha = load_m024_frozen_masks(M024_72B_RESULT)
    all_masks = build_part_a_and_b_masks(m024_masks, seed=seed)

    # Prepare Part A & Part B prompt plans offline on Qwen2.5-72B-Instruct tokenizer.
    tok_72b = _load_offline_tok(PRIMARY_MODEL)
    role_plans = m024.prompt_plans(role_bat)
    role_seal_specs = role_plans[m024.SEC1_SEAL_PASS]
    role_seal_meta = m024.scenario_meta_from_specs(role_seal_specs)
    role_seal_6 = m024.encode_m024_pass(tok_72b, m024.SEC1_SEAL_PASS, role_seal_specs, repo=PRIMARY_MODEL, battery=role_bat)
    role_seal_8 = expand_6row_to_8row_sufficiency(role_seal_6)

    fact_specs, fact_meta = fact_prompt_plans(fact_bat)
    fact_6 = encode_6row_plan(tok_72b, fact_specs)
    fact_8 = expand_6row_to_8row_sufficiency(fact_6)

    # Prepare Part C cross-family prompt plans offline.
    part_c_groups = part_c_prompt_plans(role_bat)
    part_c_encoded: dict[str, dict[str, Any]] = {}
    for repo in CROSS_FAMILY_MODELS:
        tok_c = _load_offline_tok(repo)
        part_c_encoded[repo] = {gk: encode_part_c_group(tok_c, specs) for gk, (specs, _) in part_c_groups.items()}

    plan_summary = dict(
        study_id="M025",
        role_battery_sha256=role_sha,
        fact_battery_sha256=fact_sha,
        m024_72b_result_sha256=m024_sha,
        offlayer_masks={
            k: dict(layers=all_masks[k]["layers"], count=all_masks[k]["count"])
            for k in metrics.OFFLAYER_RANDOM_ARMS
        },
        batches=dict(
            partA_clean=5,
            partA_sufficiency=len(metrics.PART_A_ARMS) * 6,
            partA_total=5 + len(metrics.PART_A_ARMS) * 6,
            partB_clean=5,
            partB_knockout=len(metrics.PART_B_KO_ARMS) * 4,
            partB_sufficiency=len(metrics.PART_B_SUFF_ARMS) * 6,
            partB_total=5 + len(metrics.PART_B_KO_ARMS) * 4 + len(metrics.PART_B_SUFF_ARMS) * 6,
            partC_per_model=4 * 4 + 4,  # 4 groups x (4 batches + 1 singleton) = 20 per model
            partC_total=len(CROSS_FAMILY_MODELS) * (4 * 4 + 4),
        ),
    )
    plan_summary["batches"]["grand_total"] = (
        plan_summary["batches"]["partA_total"]
        + plan_summary["batches"]["partB_total"]
        + plan_summary["batches"]["partC_total"]
    )

    if dry_run:
        print(json.dumps(plan_summary, indent=2))
        return plan_summary

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_out: dict[str, Any] = dict(plan_summary)
    manifest: dict[str, str] = {}

    run_a = part in ("partA", "all")
    run_b = part in ("partB", "all")
    run_c = part in ("partC", "all")

    part_a_res: dict[str, Any] | None = None
    part_b_res: dict[str, Any] | None = None

    if run_a or run_b:
        model_cache = cache_dir / PRIMARY_MODEL.replace("/", "__")
        model_cache.mkdir(parents=True, exist_ok=True)
        meta_path = model_cache / "session_meta.json"
        session = None
        if not analyze_only:
            session, s_meta = _open_ndif_session(PRIMARY_MODEL, role_sha, timeout=timeout)
            if not meta_path.is_file():
                _write_json(meta_path, s_meta)
            else:
                s_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            s_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ckpt_id = str(s_meta["checkpoint_id"])

        if run_a:
            print("[M025] Running Part A: Qwen2.5-72B-Instruct forward sufficiency + off-layer controls...", flush=True)
            clean_a, equiv_a = _run_clean_pass(
                session, model_cache / "partA_clean", ckpt_id, "partA_role_sealed_clean", role_seal_6, 18, manifest
            )
            if not equiv_a["passed"]:
                raise RuntimeError(f"Part A singleton equivalence FAILED: {equiv_a}")
            patched_a: dict[str, dict[str, np.ndarray]] = {}
            for arm in metrics.PART_A_ARMS:
                print(f"  [Part A] arm={arm} ({all_masks[arm]['count']} heads)", flush=True)
                patched_a[arm] = _run_sufficiency_arm(
                    session, model_cache / "partA_suff", ckpt_id, arm, role_seal_8,
                    all_masks[arm]["heads_by_layer"], 16, manifest,
                )
            part_a_res = metrics.evaluate_part_a_sufficiency(clean_a, patched_a, role_seal_meta, seed=seed)
            part_a_res["singleton_equiv"] = equiv_a
            part_a_res["masks"] = {
                arm: dict(
                    count=all_masks[arm]["count"],
                    layer_histogram=all_masks[arm]["layer_histogram"],
                )
                for arm in metrics.PART_A_ARMS
            }
            _write_json(out_dir / "partA_qwen72b_sufficiency.json", part_a_res)
            summary_out["partA"] = dict(
                valid=part_a_res["valid"],
                sufficiency_pass=part_a_res["sufficiency_pass"],
                primary_restoration_raw=part_a_res["arms"][metrics.PRIMARY_ARM]["restoration_fraction_raw"],
                primary_restoration_ga=part_a_res["arms"][metrics.PRIMARY_ARM]["restoration_fraction_ga"],
                win_band_all_restoration_raw=part_a_res["arms"][metrics.WINDOW_ALL_ARM]["restoration_fraction_raw"],
                all_heads_restoration_raw=part_a_res["arms"][metrics.ALL_HEADS_ARM]["restoration_fraction_raw"],
                same_layer_random_mean_raw=part_a_res["pooled_same_layer_random_restoration_raw"],
                norm_exact_raw=part_a_res["arms"][metrics.NORM_MATCHED_ARM]["restoration_fraction_raw"],
                offlayer_random_mean_raw=part_a_res["pooled_offlayer_random_restoration_raw"],
                gates=part_a_res["gates"],
            )

        if run_b:
            print("[M025] Running Part B: Qwen2.5-72B-Instruct non-role s1 fact-retrieval control...", flush=True)
            clean_b, equiv_b = _run_clean_pass(
                session, model_cache / "partB_clean", ckpt_id, "partB_fact_clean", fact_6, 18, manifest
            )
            if not equiv_b["passed"]:
                raise RuntimeError(f"Part B singleton equivalence FAILED: {equiv_b}")
            ko_b: dict[str, dict[str, np.ndarray]] = {}
            for arm in metrics.PART_B_KO_ARMS:
                print(f"  [Part B KO] arm={arm} ({all_masks[arm]['count']} heads)", flush=True)
                ko_b[arm] = _run_knockout_arm(
                    session, model_cache / "partB_ko", ckpt_id, arm, fact_6,
                    all_masks[arm]["heads_by_layer"], 18, manifest,
                )
            suff_b: dict[str, dict[str, np.ndarray]] = {}
            for arm in metrics.PART_B_SUFF_ARMS:
                print(f"  [Part B SUFF] arm={arm} ({all_masks[arm]['count']} heads)", flush=True)
                suff_b[arm] = _run_sufficiency_arm(
                    session, model_cache / "partB_suff", ckpt_id, arm, fact_8,
                    all_masks[arm]["heads_by_layer"], 16, manifest,
                )
            part_b_res = metrics.evaluate_part_b_fact_control(clean_b, ko_b, suff_b, fact_meta, seed=seed)
            part_b_res["singleton_equiv"] = equiv_b
            _write_json(out_dir / "partB_qwen72b_fact_control.json", part_b_res)
            summary_out["partB"] = dict(
                valid_control=part_b_res["valid_control"],
                clean_gap_mean=part_b_res["clean_behavioral"]["role_gap"]["mean"],
                clean_gap_p=part_b_res["clean_behavioral"]["role_gap"]["p_two_sided"],
                summary=part_b_res["summary"],
                gates=part_b_res["gates"],
            )

    # If both Part A and Part B JSONs exist (either just run or previously saved), classify outcome!
    pa_path = out_dir / "partA_qwen72b_sufficiency.json"
    pb_path = out_dir / "partB_qwen72b_fact_control.json"
    if pa_path.is_file() and pb_path.is_file():
        pa_doc = part_a_res if part_a_res is not None else json.loads(pa_path.read_text(encoding="utf-8"))
        pb_doc = part_b_res if part_b_res is not None else json.loads(pb_path.read_text(encoding="utf-8"))
        verdict = metrics.classify_m025_outcome(pa_doc, pb_doc)
        summary_out["verdict"] = verdict
        _write_json(out_dir / "qwen72b_verdict.json", verdict)

    if run_c:
        print("[M025] Running Part C: Cross-family Stage-1 behavioral screen...", flush=True)
        pc_path = out_dir / "partC_cross_family_screen.json"
        part_c_out: dict[str, Any] = json.loads(pc_path.read_text(encoding="utf-8")) if pc_path.is_file() else {}
        selected_c = list(CROSS_FAMILY_MODELS) if part_c_models is None else list(part_c_models)
        for repo in selected_c:
            print(f"  [Part C] model={repo}", flush=True)
            m_cache = cache_dir / repo.replace("/", "__")
            m_cache.mkdir(parents=True, exist_ok=True)
            m_meta_path = m_cache / "session_meta.json"
            sess_c = None
            try:
                if not analyze_only:
                    sess_c, sc_meta = _open_ndif_session(repo, role_sha, timeout=timeout)
                    if not m_meta_path.is_file():
                        _write_json(m_meta_path, sc_meta)
                    else:
                        sc_meta = json.loads(m_meta_path.read_text(encoding="utf-8"))
                else:
                    sc_meta = json.loads(m_meta_path.read_text(encoding="utf-8"))
                c_ckpt = str(sc_meta["checkpoint_id"])
                m_groups: dict[str, Any] = {}
                all_equiv_ok = True
                for gk, (specs, meta) in part_c_groups.items():
                    enc = part_c_encoded[repo][gk]
                    raw_g, eq_g = _run_clean_pass(sess_c, m_cache / gk, c_ckpt, f"partC_{gk}", enc, 18, manifest)
                    sc32 = _normalize_scalars_3x2(raw_g, len(meta), f"{repo}:{gk}")
                    beh = _summarize_behavioral_split(sc32, seed=seed, n_boot=DEFAULT_N_BOOT, tag=f"{repo}:{gk}")
                    if not eq_g["passed"]:
                        all_equiv_ok = False
                    m_groups[gk] = dict(
                        singleton_equiv=eq_g,
                        behavioral=beh,
                        roles_cross_zero=bool(beh["role_a_margin"]["mean"] > 0.0 and beh["role_b_margin"]["mean"] < 0.0),
                    )
                part_c_out[repo] = dict(
                    status="completed" if all_equiv_ok else "batch_equivalence_failed",
                    session_meta=sc_meta,
                    all_singleton_equiv_passed=all_equiv_ok,
                    groups=m_groups,
                )
            except Exception as exc:
                part_c_out[repo] = dict(status="error", error=f"{type(exc).__name__}: {exc}")
        _write_json(out_dir / "partC_cross_family_screen.json", part_c_out)
        summary_out["partC"] = {
            repo: {
                "status": val.get("status"),
                "all_singleton_equiv_passed": val.get("all_singleton_equiv_passed"),
                "gaps": {
                    gk: {
                        "mean": gv["behavioral"]["role_gap"]["mean"],
                        "p": gv["behavioral"]["role_gap"]["p_two_sided"],
                        "mass": gv["behavioral"]["answer_mass"]["mean"],
                        "equiv_ok": gv["singleton_equiv"]["passed"],
                        "max_logit_diff": gv["singleton_equiv"]["max_logit_diff"],
                    }
                    for gk, gv in val.get("groups", {}).items()
                },
            }
            for repo, val in part_c_out.items()
        }

    summary_out["shard_manifest_count"] = len(manifest)
    _write_json(out_dir / "m025_summary.json", summary_out)
    return summary_out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M025 Sparse Readout-Head Sufficiency & Specificity Scan")
    ap.add_argument("--part", choices=("partA", "partB", "partC", "all"), default="all")
    ap.add_argument("--part-c-models", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    run_m025(
        part=args.part,
        part_c_models=args.part_c_models,
        dry_run=args.dry_run,
        analyze_only=args.analyze_only,
        timeout=args.timeout,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
