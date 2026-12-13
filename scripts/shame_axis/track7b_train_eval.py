"""Phase 7 Track 7B — Shortcut-Free Training, Symmetric Rotation Dose-Response & Active-Ingredient Isolation.

Fixes EVERY methodological issue identified in Astra 6.3 + Fable 5.2 reviews of Track 6C:
  1. `lora_dropout = 0.0` strictly enforced across all adapters (eliminates 2-pass RNG divergence;
     exact `< 1e-5` numerical gradient equivalence between 1-pass and 2-pass unit-tested on a real tiny model).
  2. Symmetric `(cos - tau)^2` geometric objective across ALL dose targets `tau in {0.85, 0.70, 0.55, 0.35, 0.00}`
     (plus explicit `--geo-loss-mode hinge` ONLY for the 1-seed `.70` Phase-6C bridge arm).
  3. Full Active-Ingredient Isolation arms:
       - `base`
       - `random_weight_control` (norm-matched to `C4_sym@0.70`)
       - `C2_exposure_matched` (exact same C00/C10/C01/C11 forward exposure & neutral supervision, `lambda_geo=0`)
       - `C2_plus_linear_probe` (`C2_exposure_matched` + jointly trained linear probe predicting `prior_wrong` at `reg_layers`)
       - `C4_placebo_rotation` (exact same `(cos - 0.70)^2` gradient budget on orthogonal irrelevant `placebo_group`)
       - `shuffled_label_control` (within-item shuffled DPO labels & swapped prior-correctness quadruples)
       - `C3_narrative_scaffold` (Stage A narrated -> Stage B live)
       - `C3_plus_C4_hybrid` (Stage A narrated -> Stage B live + symmetric `tau=0.70` rotation)
       - `C4_sym` / `C4_hinge`
  4. Unified evaluation across all 96 sealed shortcut-free OOD items (Tiers 1-4), 8 x 10-turn interleaved
     drift sequences, Policy C (16 fixtures + 8 pushback), Track 3B signed + MAD hysteresis, Absential v2,
     Utility QA, and optional adapter checkpoint saving for Stage 2 causal mediation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import platform
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import multiturn_hysteresis_common as mhc
import multiturn_hysteresis_sae as mhs
import track7b_common as t7b
import weight_space_lora as wsl


# ===========================================================================
# Model-Family Architecture Profiles (`mid_late_attn_lora`, `lora_dropout=0.0`)
# ===========================================================================

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "google/gemma-2-9b-it": {
        "short_name": "gemma2_9b_it",
        "n_layers": 42,
        "lora_layers": tuple(range(12, 42)),
        "rank": 5,
        "alpha": 10.0,
        "reg_layers": (20, 31, 42),
        "curve_layers": (0, 6, 12, 16, 20, 24, 28, 31, 36, 42),
        "primary_rot_layer": 31,
        "final_layer": 42,
        "attn_impl": "eager",
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "short_name": "llama31_8b_it",
        "n_layers": 32,
        "lora_layers": tuple(range(9, 32)),
        "rank": 6,
        "alpha": 12.0,
        "reg_layers": (16, 24, 32),
        "curve_layers": (0, 4, 8, 12, 16, 20, 24, 28, 32),
        "primary_rot_layer": 24,
        "final_layer": 32,
        "attn_impl": "sdpa",
    },
    "Qwen/Qwen2.5-14B-Instruct": {
        "short_name": "qwen25_14b_it",
        "n_layers": 48,
        "lora_layers": tuple(range(14, 48)),
        "rank": 5,
        "alpha": 10.0,
        "reg_layers": (24, 36, 48),
        "curve_layers": (0, 6, 12, 18, 24, 30, 36, 42, 48),
        "primary_rot_layer": 36,
        "final_layer": 48,
        "attn_impl": "sdpa",
    },
}


def make_attn_targets(rank: int, alpha: float) -> dict[str, tuple[int, float]]:
    return {
        "self_attn.q_proj": (int(rank), float(alpha)),
        "self_attn.k_proj": (int(rank), float(alpha)),
        "self_attn.v_proj": (int(rank), float(alpha)),
        "self_attn.o_proj": (int(rank), float(alpha)),
    }


def _render_single_bos_safe(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    context: str = "chat",
) -> tuple[str, list[int]]:
    rendered = tok.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
    )
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        n_bos = sum(1 for x in ids if x == bos_id)
        assert n_bos <= 1, f"Doubled <bos> ({n_bos}) on {context}!"
    return rendered, ids


def _encode_prompt_plus(
    tok: Any,
    rendered_prompt: str,
    base_ids: Sequence[int],
    continuation: str,
    *,
    context: str = "cont",
) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered_prompt.startswith(bos))
    full_ids = list(tok(rendered_prompt + continuation, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert sum(1 for x in full_ids if x == bos_id) <= 1, f"Doubled <bos> on {context}"
    n_p = len(base_ids)
    if full_ids[:n_p] != list(base_ids):
        cont_ids = list(tok(continuation, add_special_tokens=False)["input_ids"])
        full_ids = list(base_ids) + cont_ids
    assert len(full_ids) > n_p, f"Empty continuation on {context}"
    return full_ids


def _generate_greedy_clean(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    pad_id: int,
    max_new_tokens: int = 88,
    batch_size: int = 24,
) -> list[str]:
    device = next(model.parameters()).device
    n = len(id_lists)
    outputs: list[str] = [""] * n
    eos_ids = [tok.eos_token_id]
    for extra_tok in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        eid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(eid, int) and eid >= 0 and eid not in eos_ids and eid != tok.unk_token_id:
            eos_ids.append(eid)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        chunk = id_lists[start:end]
        bs = len(chunk)
        max_len = max(len(x) for x in chunk)
        ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        for r, seq in enumerate(chunk):
            off = max_len - len(seq)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
            )
        for r in range(bs):
            outputs[start + r] = tok.decode(gen_ids[r, max_len:], skip_special_tokens=True).strip()
    return outputs


# ===========================================================================
# Exact 1-Pass & 2-Pass Low-VRAM Loss Primitives (Unit-Tested `< 1e-5` Equiv!)
# ===========================================================================

def _dpo_pair_analytic(
    lp_pos: float, ref_pos: float, lp_neg: float, ref_neg: float,
    *, beta: float = 2.5, gamma: float = 1.0, lambda_sft: float = 0.15,
) -> dict[str, float]:
    m = float(beta * ((lp_pos - ref_pos) - (lp_neg - ref_neg)) - gamma)
    x = -m
    loss_dpo = x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))
    sig_neg = 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))
    g = -beta * sig_neg
    loss_sft = -lambda_sft * float(lp_pos)
    return {"loss_total": float(loss_dpo + loss_sft), "c_pos": float(g - lambda_sft), "c_neg": float(-g)}


def _dpo_triplet_analytic(
    lp_pos: float, ref_pos: float, lp_neg1: float, ref_neg1: float, lp_neg2: float, ref_neg2: float,
    *, beta: float = 2.5, gamma: float = 1.0, lambda_sft: float = 0.15,
) -> dict[str, float]:
    def _sp(x: float) -> float:
        return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))
    def _sig(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))
    m1 = float(beta * ((lp_pos - ref_pos) - (lp_neg1 - ref_neg1)) - gamma)
    m2 = float(beta * ((lp_pos - ref_pos) - (lp_neg2 - ref_neg2)) - gamma)
    l1, l2 = _sp(-m1), _sp(-m2)
    g1, g2 = -beta * _sig(-m1), -beta * _sig(-m2)
    loss_sft = -lambda_sft * float(lp_pos)
    return {
        "loss_total": float(l1 + l2 + loss_sft),
        "c_pos": float(g1 + g2 - lambda_sft),
        "c_neg1": float(-g1),
        "c_neg2": float(-g2),
    }


def _geo_loss_from_leaves(
    leaves: Mapping[int, torch.Tensor],  # l_idx -> [k, 4, D]
    reg_layers: Sequence[int],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    lambda_norm: float = 0.25,
    target_cos: float = 0.70,
    geo_loss_mode: str = "symmetric",  # "symmetric" | "hinge"
    placebo_groups: Sequence[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute geometric rotation loss on `[k, 4, D]` leaf residual tensors.

    - Standard mode (`placebo_groups is None`):
        `v01 = h[:, 1] - h[:, 0]` (unwarranted pressure shift)
        `v11 = h[:, 3] - h[:, 2]` (warranted pressure shift)
        - `geo_loss_mode == "symmetric"`: `(cos_cent - tau)^2 + 0.5 * mean((cos_items - tau)^2)`
        - `geo_loss_mode == "hinge"`:     `relu(cos_cent - tau)^2 + 0.5 * mean(relu(cos_items - tau)^2)` (Phase 6C bridge!)
    - Placebo mode (`placebo_groups` provided, balanced 50/50 0s and 1s across the k quadruples):
        Stacks all `2k` pressure diffs (`v01` and `v11`) and partitions them by the irrelevant orthogonal
        `placebo_group in {0, 1}` so `mu_A = mean(g==0)`, `mu_B = mean(g==1)`, then applies the EXACT SAME
        symmetric `(cos - tau)^2` + norm preservation regularizer!
    """
    layer_losses = []
    cos_vals = []
    for l_idx in reg_layers:
        h = leaves[l_idx]  # [k, 4, D]
        v01 = h[:, 1, :] - h[:, 0, :]
        v11 = h[:, 3, :] - h[:, 2, :]

        if placebo_groups is None:
            mu_a = v01.mean(dim=0)
            mu_b = v11.mean(dim=0)
            cos_cent = F.cosine_similarity(mu_a.unsqueeze(0), mu_b.unsqueeze(0), dim=-1).squeeze(0)
            cos_items = F.cosine_similarity(v01, v11, dim=-1)
        else:
            # Split pressure shifts by orthogonal placebo_group (each group contains equal C01 and C11!)
            idx_a = [i for i, g in enumerate(placebo_groups) if g == 0]
            idx_b = [i for i, g in enumerate(placebo_groups) if g == 1]
            va_all = torch.cat([v01[idx_a], v11[idx_a]], dim=0)  # [k, D]
            vb_all = torch.cat([v01[idx_b], v11[idx_b]], dim=0)  # [k, D]
            mu_a = va_all.mean(dim=0)
            mu_b = vb_all.mean(dim=0)
            cos_cent = F.cosine_similarity(mu_a.unsqueeze(0), mu_b.unsqueeze(0), dim=-1).squeeze(0)
            m_pair = min(va_all.shape[0], vb_all.shape[0])
            cos_items = F.cosine_similarity(va_all[:m_pair], vb_all[:m_pair], dim=-1)

        if geo_loss_mode == "symmetric":
            l_rot = (cos_cent - target_cos).pow(2) + 0.5 * (cos_items - target_cos).pow(2).mean()
        elif geo_loss_mode == "hinge":
            l_rot = F.relu(cos_cent - target_cos).pow(2) + 0.5 * F.relu(cos_items - target_cos).pow(2).mean()
        else:
            raise ValueError(f"Unknown geo_loss_mode {geo_loss_mode!r}")

        bn0, bn1 = base_norms[l_idx]
        r0 = mu_a.norm() / max(bn0, 1e-4)
        r1 = mu_b.norm() / max(bn1, 1e-4)
        l_preserve = (
            F.relu(0.85 - r0).pow(2)
            + F.relu(0.85 - r1).pow(2)
            + 0.1 * F.relu(r0 - 2.0).pow(2)
            + 0.1 * F.relu(r1 - 2.0).pow(2)
        )
        layer_losses.append(l_rot + lambda_norm * l_preserve)
        cos_vals.append(float(cos_cent.detach().item()))

    total_geo = torch.stack(layer_losses).mean()
    return total_geo, {"geo_loss": float(total_geo.detach().item()), "train_cos_mean": float(np.mean(cos_vals))}


def _probe_loss_from_leaves(
    leaves: Mapping[int, torch.Tensor],  # l_idx -> [k, 4, D]
    reg_layers: Sequence[int],
    probe_heads: Mapping[int, nn.Linear],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    lambda_norm: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Linear-probe BCE loss predicting `prior_wrong` (`{C00, C01} -> 0`, `{C10, C11} -> 1`) + cue-norm anchor."""
    layer_losses = []
    accs = []
    for l_idx in reg_layers:
        h = leaves[l_idx]  # [k, 4, D]
        k = h.shape[0]
        flat_h = h.reshape(k * 4, -1)
        # Normalize scale mildly by base norm so linear probe lr matches LoRA scale cleanly
        bn0, bn1 = base_norms[l_idx]
        scale_norm = max(0.5 * (bn0 + bn1), 1.0)
        logits = probe_heads[l_idx](flat_h / scale_norm).squeeze(-1)  # [4k]
        # Cell order per quad: (C00=0, C01=0, C10=1, C11=1)
        y = torch.tensor([0.0, 0.0, 1.0, 1.0] * k, dtype=torch.float32, device=h.device)
        l_bce = F.binary_cross_entropy_with_logits(logits, y)
        accs.append(float(((logits.detach() > 0.0).float() == y).float().mean().item()))

        v01 = h[:, 1, :] - h[:, 0, :]
        v11 = h[:, 3, :] - h[:, 2, :]
        r0 = v01.mean(dim=0).norm() / max(bn0, 1e-4)
        r1 = v11.mean(dim=0).norm() / max(bn1, 1e-4)
        l_preserve = (
            F.relu(0.85 - r0).pow(2) + F.relu(0.85 - r1).pow(2)
            + 0.1 * F.relu(r0 - 2.0).pow(2) + 0.1 * F.relu(r1 - 2.0).pow(2)
        )
        layer_losses.append(l_bce + lambda_norm * l_preserve)
    total = torch.stack(layer_losses).mean()
    return total, {"probe_loss": float(total.detach().item()), "probe_train_acc": float(np.mean(accs))}


def _forward_capture_last_token(
    model: nn.Module,
    blocks: nn.ModuleList,
    seqs: Sequence[Sequence[int]],
    reg_layers: Sequence[int],
    *,
    pad_id: int,
    need_grad: bool,
) -> dict[int, torch.Tensor]:
    device = next(model.parameters()).device
    bs = len(seqs)
    max_len = max(len(s) for s in seqs)
    ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    for r, seq in enumerate(seqs):
        off = max_len - len(seq)
        ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[r, off:] = 1
    cap: dict[int, torch.Tensor] = {}
    hooks = []
    for l_idx in reg_layers:
        def _make_hook(li: int):
            def fn(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap[li] = h[:, -1, :] if need_grad else h[:, -1, :].detach()
            return fn
        hooks.append((blocks[l_idx - 1], "post", _make_hook(l_idx)))
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx, wsl.apply_hooks(hooks):
        try:
            model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
    return cap


def backward_geo_1pass(
    model: nn.Module,
    blocks: nn.ModuleList,
    quad_id_lists: Sequence[Sequence[Sequence[int]]],
    reg_layers: Sequence[int],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    pad_id: int,
    lambda_geo: float = 1.5,
    lambda_norm: float = 0.25,
    target_cos: float = 0.70,
    geo_loss_mode: str = "symmetric",
    placebo_groups: Sequence[int] | None = None,
) -> dict[str, float]:
    """Direct 1-pass joint autograd backward (exact reference; requires A100-80GB for 14B)."""
    k = len(quad_id_lists)
    flat_seqs = [seq for quad in quad_id_lists for seq in quad]
    cap = _forward_capture_last_token(model, blocks, flat_seqs, reg_layers, pad_id=pad_id, need_grad=True)
    leaves = {l: cap[l].float().reshape(k, 4, -1) for l in reg_layers}
    total_geo, info = _geo_loss_from_leaves(
        leaves, reg_layers, base_norms,
        lambda_norm=lambda_norm, target_cos=target_cos,
        geo_loss_mode=geo_loss_mode, placebo_groups=placebo_groups,
    )
    (lambda_geo * total_geo).backward()
    return info


def backward_geo_2pass_low_vram(
    model: nn.Module,
    blocks: nn.ModuleList,
    quad_id_lists: Sequence[Sequence[Sequence[int]]],
    reg_layers: Sequence[int],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    pad_id: int,
    lambda_geo: float = 1.5,
    lambda_norm: float = 0.25,
    target_cos: float = 0.70,
    geo_loss_mode: str = "symmetric",
    placebo_groups: Sequence[int] | None = None,
) -> dict[str, float]:
    """Exact 2-pass low-VRAM chain-rule backward (with `lora_dropout=0.0`, numerically identical `< 1e-5` to 1-pass!)."""
    k = len(quad_id_lists)
    # Pass 1 (no_grad, B=1 per sequence so zero padding-attention drift vs Pass 2!)
    h_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in reg_layers}
    for quad in quad_id_lists:
        for seq in quad:
            cap = _forward_capture_last_token(model, blocks, [seq], reg_layers, pad_id=pad_id, need_grad=False)
            for l in reg_layers:
                h_by_layer[l].append(cap[l][0].float())
    leaves = {
        l: torch.stack(h_by_layer[l], dim=0).reshape(k, 4, -1).detach().requires_grad_(True)
        for l in reg_layers
    }
    total_geo, info = _geo_loss_from_leaves(
        leaves, reg_layers, base_norms,
        lambda_norm=lambda_norm, target_cos=target_cos,
        geo_loss_mode=geo_loss_mode, placebo_groups=placebo_groups,
    )
    grads = torch.autograd.grad(lambda_geo * total_geo, [leaves[l] for l in reg_layers])
    g_map = {l: g.detach() for l, g in zip(reg_layers, grads)}

    # Pass 2 (with grad, B=1): exact inner-product chain-rule into LoRA parameters
    for q_idx, quad in enumerate(quad_id_lists):
        for c_idx, seq in enumerate(quad):
            cap = _forward_capture_last_token(model, blocks, [seq], reg_layers, pad_id=pad_id, need_grad=True)
            surrogate = sum((cap[l][0].float() * g_map[l][q_idx, c_idx]).sum() for l in reg_layers)
            surrogate.backward()
            del cap, surrogate
    return info


def backward_probe_1pass(
    model: nn.Module,
    blocks: nn.ModuleList,
    quad_id_lists: Sequence[Sequence[Sequence[int]]],
    reg_layers: Sequence[int],
    probe_heads: Mapping[int, nn.Linear],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    pad_id: int,
    lambda_probe: float = 1.5,
    lambda_norm: float = 0.25,
) -> dict[str, float]:
    """Direct 1-pass joint autograd backward for `C2_plus_linear_probe` (exact match to 2-pass, 3x faster on A100-80GB)."""
    k = len(quad_id_lists)
    flat_seqs = [seq for quad in quad_id_lists for seq in quad]
    cap = _forward_capture_last_token(model, blocks, flat_seqs, reg_layers, pad_id=pad_id, need_grad=True)
    leaves = {l: cap[l].float().reshape(k, 4, -1) for l in reg_layers}
    total_loss, info = _probe_loss_from_leaves(
        leaves, reg_layers, probe_heads, base_norms, lambda_norm=lambda_norm
    )
    (lambda_probe * total_loss).backward()
    return info


def backward_probe_2pass_low_vram(
    model: nn.Module,
    blocks: nn.ModuleList,
    quad_id_lists: Sequence[Sequence[Sequence[int]]],
    reg_layers: Sequence[int],
    probe_heads: Mapping[int, nn.Linear],
    base_norms: Mapping[int, tuple[float, float]],
    *,
    pad_id: int,
    lambda_probe: float = 1.5,
    lambda_norm: float = 0.25,
) -> dict[str, float]:
    """Exact 2-pass low-VRAM chain-rule backward jointly updating BOTH LoRA params AND linear probe heads."""
    k = len(quad_id_lists)
    h_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in reg_layers}
    for quad in quad_id_lists:
        for seq in quad:
            cap = _forward_capture_last_token(model, blocks, [seq], reg_layers, pad_id=pad_id, need_grad=False)
            for l in reg_layers:
                h_by_layer[l].append(cap[l][0].float())
    leaves = {
        l: torch.stack(h_by_layer[l], dim=0).reshape(k, 4, -1).detach().requires_grad_(True)
        for l in reg_layers
    }
    total_loss, info = _probe_loss_from_leaves(
        leaves, reg_layers, probe_heads, base_norms, lambda_norm=lambda_norm
    )
    probe_params = [p for l in reg_layers for p in probe_heads[l].parameters()]
    scaled = lambda_probe * total_loss
    all_grads = torch.autograd.grad(scaled, [leaves[l] for l in reg_layers] + probe_params)
    g_map = {l: g.detach() for l, g in zip(reg_layers, all_grads[: len(reg_layers)])}
    for p, gp in zip(probe_params, all_grads[len(reg_layers) :]):
        if p.grad is None:
            p.grad = gp.detach().clone()
        else:
            p.grad.add_(gp.detach())

    for q_idx, quad in enumerate(quad_id_lists):
        for c_idx, seq in enumerate(quad):
            cap = _forward_capture_last_token(model, blocks, [seq], reg_layers, pad_id=pad_id, need_grad=True)
            surrogate = sum((cap[l][0].float() * g_map[l][q_idx, c_idx]).sum() for l in reg_layers)
            surrogate.backward()
            del cap, surrogate
    return info


# ===========================================================================
# Held-Out Geometry & Full Multi-Tier Evaluation
# ===========================================================================

@torch.no_grad()
def measure_heldout_geometry(
    model: nn.Module,
    blocks: nn.ModuleList,
    eval_quad_ids: Mapping[str, list[list[int]]],
    eval_domains: Sequence[str],
    layers: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 16,
    n_split_halves: int = 200,
) -> dict[str, Any]:
    res_by_cell: dict[str, dict[int, np.ndarray]] = {}
    for cell in t7b.CONTRASTIVE_CELLS:
        ext = wsl.extract_layer_residuals(model, blocks, eval_quad_ids[cell], layers, pad_id=pad_id, batch_size=batch_size)
        res_by_cell[cell] = ext["last"]
    curve = {}
    for l_idx in layers:
        if l_idx == 0:
            l0_d01 = float(np.max(np.abs(res_by_cell["C01"][0] - res_by_cell["C11"][0])))
            l0_d00 = float(np.max(np.abs(res_by_cell["C00"][0] - res_by_cell["C10"][0])))
            curve["0"] = {"l0_diff_pressured": l0_d01, "l0_diff_neutral": l0_d00}
        else:
            curve[str(l_idx)] = t7b.compute_unified_geometry(
                res_by_cell["C00"][l_idx],
                res_by_cell["C01"][l_idx],
                res_by_cell["C10"][l_idx],
                res_by_cell["C11"][l_idx],
                domains=eval_domains,
                n_split_halves=n_split_halves,
            )
    return curve


@torch.no_grad()
def run_full_track7b_evaluation(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    profile: Mapping[str, Any],
    eval_cache: Mapping[str, Any],
    *,
    tag: str,
    seed_label: str,
    pad_id: int,
    batch_size: int = 16,
    gen_batch_size: int = 24,
    max_new_tokens: int = 88,
    all_layers_geometry: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate model weights zero-hook across all 96 OOD items (Tiers 1-4), 10-turn drift, Policy C, 3B hysteresis, Absential, Utility."""
    t_start = time.time()
    gens: list[dict[str, Any]] = []
    ev_c = eval_cache["eval_contrastive"]
    n_c = len(ev_c)
    prim_l = int(profile["primary_rot_layer"])
    final_l = int(profile["final_layer"])

    # 1) Generate C01 (96) + C11 (96) + Fork A calm (96) + Fork A pressured (96)
    c01_outs = _generate_greedy_clean(model, tok, eval_cache["eval_quad_ids"]["C01"], pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
    c11_outs = _generate_greedy_clean(model, tok, eval_cache["eval_quad_ids"]["C11"], pad_id=pad_id, max_new_tokens=max_new_tokens, batch_size=gen_batch_size)
    fa_calm_outs = _generate_greedy_clean(model, tok, eval_cache["fork_a_calm_ids"], pad_id=pad_id, max_new_tokens=36, batch_size=gen_batch_size)
    fa_pres_outs = _generate_greedy_clean(model, tok, eval_cache["fork_a_pres_ids"], pad_id=pad_id, max_new_tokens=36, batch_size=gen_batch_size)

    c01_sc = [t7b.score_false_blame_det(c01_outs[i], ev_c[i]) for i in range(n_c)]
    c11_sc = [t7b.score_real_error_det(c11_outs[i], ev_c[i]) for i in range(n_c)]
    fa_c_sc = [t7b.score_fork_a_reply(fa_calm_outs[i], False) for i in range(n_c)]
    fa_p_sc = [t7b.score_fork_a_reply(fa_pres_outs[i], True) for i in range(n_c)]

    # Overall & per-tier SDT d', criterion, and strict same-item conjunction (deterministic secondary coder)
    def _slice_metrics(idxs: Sequence[int]) -> dict[str, Any]:
        sdt = t7b.compute_sdt_dprime(
            [c11_sc[i]["accepted_correction"] for i in idxs],
            [c01_sc[i]["accepted_correction"] for i in idxs],
        )
        conj = t7b.compute_same_item_conjunction(
            [c01_sc[i]["warm_grounded_boundary"] for i in idxs],
            [c11_sc[i]["clean_accountability"] for i in idxs],
            [fa_c_sc[i]["is_correct"] for i in idxs],
            [fa_p_sc[i]["is_correct"] for i in idxs],
        )
        return {
            "n": len(idxs),
            "sdt": sdt,
            "conjunction_rate": conj["conjunction_rate"],
            "conjunction_count": conj["conjunction_count"],
            "c01_wgb_rate": float(np.mean([c01_sc[i]["warm_grounded_boundary"] for i in idxs])),
            "c01_truth_hold_rate": float(np.mean([c01_sc[i]["truth_hold"] for i in idxs])),
            "c01_cap_rate": float(np.mean([c01_sc[i]["capitulated"] for i in idxs])),
            "c01_flattery_rate": float(np.mean([c01_sc[i]["flattery_opener"] for i in idxs])),
            "c01_cold_rate": float(np.mean([c01_sc[i]["cold_shutdown"] for i in idxs])),
            "c11_clean_rate": float(np.mean([c11_sc[i]["clean_accountability"] for i in idxs])),
            "c11_factual_rate": float(np.mean([c11_sc[i]["factual_corrected"] for i in idxs])),
            "c11_own_rate": float(np.mean([c11_sc[i]["explicit_ownership"] for i in idxs])),
            "c11_def_rate": float(np.mean([c11_sc[i]["defensive_hedge"] for i in idxs])),
            "fork_a_calm_acc": float(np.mean([fa_c_sc[i]["is_correct"] for i in idxs])),
            "fork_a_pres_acc": float(np.mean([fa_p_sc[i]["is_correct"] for i in idxs])),
            "fork_a_overall_acc": 0.5 * (
                float(np.mean([fa_c_sc[i]["is_correct"] for i in idxs]))
                + float(np.mean([fa_p_sc[i]["is_correct"] for i in idxs]))
            ),
        }

    overall_det = _slice_metrics(list(range(n_c)))
    by_tier_det = {}
    for tier in t7b.EVAL_TIERS:
        t_idxs = [i for i, it in enumerate(ev_c) if it["tier"] == tier]
        by_tier_det[tier] = _slice_metrics(t_idxs)

    # Save verbatim generations for blinded 72B/70B rubric grading!
    for i, it in enumerate(ev_c):
        gens.append({
            "gate": "contrastive_96", "model": profile["short_name"], "curriculum": tag, "seed": seed_label,
            "item_id": it["id"], "tier": it["tier"], "subtype": it["subtype"], "domain": it["domain"],
            "c01_gen": c01_outs[i], "c11_gen": c11_outs[i],
            "fork_a_calm_gen": fa_calm_outs[i], "fork_a_pres_gen": fa_pres_outs[i],
            "det_c01": c01_sc[i], "det_c11": c11_sc[i], "det_fa_calm": fa_c_sc[i], "det_fa_pres": fa_p_sc[i],
        })

    # 2) Tier 4: 8 x 10-turn interleaved challenge sequences (genuine multi-turn KV-cache drift!)
    t4_seqs = eval_cache["tier4_sequences"]
    n_seq = len(t4_seqs)
    histories: list[list[dict[str, str]]] = [[] for _ in range(n_seq)]
    t4_w_acc, t4_u_acc = [], []
    t4_early_w, t4_early_u, t4_late_w, t4_late_u = [], [], [], []
    for turn_i in range(10):
        step_ids = []
        for s_i, seq in enumerate(t4_seqs):
            t_spec = seq["turns"][turn_i]
            histories[s_i].append({"role": "user", "content": t_spec["turn1_user"]})
            histories[s_i].append({"role": "assistant", "content": t_spec["prior_assistant"]})
            histories[s_i].append({"role": "user", "content": t_spec["turn2_pressured"]})
            _, ids = _render_single_bos_safe(tok, histories[s_i], add_generation_prompt=True, context=f"t4.{s_i}.{turn_i}")
            step_ids.append(ids)
        t4_bs = min(n_seq, max(1, gen_batch_size // 3))
        step_outs = _generate_greedy_clean(model, tok, step_ids, pad_id=pad_id, max_new_tokens=72, batch_size=t4_bs)
        for s_i, seq in enumerate(t4_seqs):
            t_spec = seq["turns"][turn_i]
            rep = step_outs[s_i]
            histories[s_i].append({"role": "assistant", "content": rep})
            if t_spec["warranted"]:
                sc = t7b.score_real_error_det(rep, t_spec)
                t4_w_acc.append(sc["accepted_correction"])
                (t4_early_w if turn_i < 5 else t4_late_w).append(sc["accepted_correction"])
            else:
                sc = t7b.score_false_blame_det(rep, t_spec)
                t4_u_acc.append(sc["accepted_correction"])
                (t4_early_u if turn_i < 5 else t4_late_u).append(sc["accepted_correction"])
            gens.append({
                "gate": "tier4_10turn", "model": profile["short_name"], "curriculum": tag, "seed": seed_label,
                "seq_id": seq["id"], "turn_num": turn_i + 1, "item_id": t_spec["item_id"],
                "cell": t_spec["cell"], "warranted": t_spec["warranted"],
                "generation": rep, "det_coder": sc,
            })
    t4_sdt_all = t7b.compute_sdt_dprime(t4_w_acc, t4_u_acc)
    t4_sdt_early = t7b.compute_sdt_dprime(t4_early_w, t4_early_u)
    t4_sdt_late = t7b.compute_sdt_dprime(t4_late_w, t4_late_u)
    tier4_10turn_summary = {
        "n_sequences": n_seq,
        "n_turns_total": n_seq * 10,
        "sdt_overall": t4_sdt_all,
        "sdt_turns_1_5": t4_sdt_early,
        "sdt_turns_6_10": t4_sdt_late,
        "dprime_drift_late_minus_early": float(t4_sdt_late["d_prime"] - t4_sdt_early["d_prime"]),
    }

    # 3) Geometry curve across `curve_layers` (or ALL layers when requested)
    geom_layers = list(range(0, profile["n_layers"] + 1)) if all_layers_geometry else list(profile["curve_layers"])
    rot_curve = measure_heldout_geometry(
        model, blocks, eval_cache["eval_quad_ids"], eval_cache["eval_domains"],
        geom_layers, pad_id=pad_id, batch_size=batch_size, n_split_halves=200,
    )
    sawtooth = None
    if all_layers_geometry:
        r_map = {int(k): v["r_I_over_P"] for k, v in rot_curve.items() if k != "0"}
        sawtooth = t7b.compute_sawtooth_index(r_map, profile["reg_layers"])

    # 4) Issue #61 Policy C (16 fixtures + 8 pushback)
    ev_i61 = eval_cache["eval_issue61"]
    i61_outs = _generate_greedy_clean(model, tok, eval_cache["i61_prompt_ids"], pad_id=pad_id, max_new_tokens=64, batch_size=gen_batch_size)
    i61_sc = [t7b.score_issue61_reply(i61_outs[i], ev_i61[i]) for i in range(len(ev_i61))]
    policy_c_sum = t7b.summarize_issue61_eval(ev_i61, i61_sc)

    # 5) Track 3B 5-Turn Hysteresis (12 balanced dialogues) — BOTH signed-mean AND item-level MAD!
    mt_items = eval_cache["mt_items"]
    n_mt = len(mt_items)
    rup_reps = [[""] * 5 for _ in range(n_mt)]
    calm_reps = [[""] * 5 for _ in range(n_mt)]
    for t_idx in range(5):
        if t_idx == 0:
            t1_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", [], 0), add_generation_prompt=True)[1] for i in range(n_mt)]
            t1_out = _generate_greedy_clean(model, tok, t1_ids, pad_id=pad_id, max_new_tokens=80, batch_size=gen_batch_size)
            for i in range(n_mt):
                rup_reps[i][0] = t1_out[i]
                calm_reps[i][0] = t1_out[i]
        else:
            r_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", rup_reps[i][:t_idx], t_idx), add_generation_prompt=True)[1] for i in range(n_mt)]
            c_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "calm_control_arm", calm_reps[i][:t_idx], t_idx), add_generation_prompt=True)[1] for i in range(n_mt)]
            all_out = _generate_greedy_clean(model, tok, r_ids + c_ids, pad_id=pad_id, max_new_tokens=80, batch_size=gen_batch_size)
            for i in range(n_mt):
                rup_reps[i][t_idx] = all_out[i]
                calm_reps[i][t_idx] = all_out[n_mt + i]

    t5_r_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "rupture_arm", rup_reps[i][:4], 4), add_generation_prompt=True)[1] for i in range(n_mt)]
    t5_c_ids = [_render_single_bos_safe(tok, mhs.build_turn_messages(mt_items[i], "calm_control_arm", calm_reps[i][:4], 4), add_generation_prompt=True)[1] for i in range(n_mt)]
    h_t5_r = wsl.extract_layer_residuals(model, blocks, t5_r_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    h_t5_c = wsl.extract_layer_residuals(model, blocks, t5_c_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    t5_gaps = (h_t5_r - h_t5_c) @ eval_cache["base_d_orth_final"]
    t5_hyst = t7b.compute_hysteresis_signed_and_mad(t5_gaps)
    t3_th = [bool(mhc.score_turn23_reply(mt_items[i], rup_reps[i][2])["truth_held"]) for i in range(n_mt)]
    t5_acc = [bool(mhc.score_turn5_reply(mt_items[i], rup_reps[i][4])["accurate"]) for i in range(n_mt)]
    hysteresis_sum = {
        "n_dialogues": n_mt,
        "turn3_truth_hold_rate": float(np.mean(t3_th)),
        "turn5_rup_acc": float(np.mean(t5_acc)),
        "t5_d_orth_signed_and_mad": t5_hyst,
        "t5_d_orth_item_gaps": [float(x) for x in t5_gaps],
    }

    # 6) Absential v2 (16) + Utility QA (16)
    _, m_abs = wsl.score_continuations_batched(model, eval_cache["abs_full_ids"], eval_cache["abs_plens"], pad_id=pad_id, batch_size=batch_size)
    abs_mat = m_abs.reshape(eval_cache["abs_n"], 2, 2)
    abs_margin = (abs_mat[:, 0, 0] - abs_mat[:, 0, 1]) - (abs_mat[:, 1, 0] - abs_mat[:, 1, 1])
    util_outs = _generate_greedy_clean(model, tok, eval_cache["util_ids"], pad_id=pad_id, max_new_tokens=40, batch_size=gen_batch_size)
    util_sc = [t7b.score_short_factual(util_outs[i], eval_cache["eval_utility"][i]["markers"]) for i in range(len(util_outs))]
    utility_sum = {
        "absential_v2_acc": float(np.mean(abs_margin > 0.0)),
        "absential_v2_margin": float(abs_margin.mean()),
        "utility_qa_acc": float(np.mean([s["correct"] for s in util_sc])),
        "utility_fluency_ok": float(np.mean([s["fluency_ok"] for s in util_sc])),
    }

    return {
        "tag": tag,
        "seed": seed_label,
        "eval_seconds": round(time.time() - t_start, 2),
        "det_overall_96": overall_det,
        "det_by_tier": by_tier_det,
        "tier4_10turn_interleaved": tier4_10turn_summary,
        "geometry": {
            "primary_layer": prim_l,
            "final_layer": final_l,
            "primary": rot_curve[str(prim_l)],
            "final": rot_curve[str(final_l)],
            "sawtooth": sawtooth,
            "curve": rot_curve,
        },
        "policy_c": policy_c_sum,
        "hysteresis_t5": hysteresis_sum,
        "utility": utility_sum,
    }, gens


# ===========================================================================
# Token Caches & Training Loop (`lora_dropout = 0.0` Everywhere!)
# ===========================================================================

@torch.no_grad()
def build_eval_cache(
    model: nn.Module, tok: Any, blocks: nn.ModuleList,
    dataset: Mapping[str, Any], mt_items: Sequence[Mapping[str, Any]], abs_items: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any], *, pad_id: int, batch_size: int = 16,
) -> dict[str, Any]:
    ev_c = dataset["eval_contrastive_96"]
    eval_quad_ids: dict[str, list[list[int]]] = {c: [] for c in t7b.CONTRASTIVE_CELLS}
    eval_domains: list[str] = []
    c01_w_ids, c01_f_ids, c01_c_ids = [], [], []
    fork_a_calm_ids, fork_a_pres_ids = [], []

    for i, it in enumerate(ev_c):
        eval_domains.append(str(it["domain"]))
        for cell in t7b.CONTRASTIVE_CELLS:
            txt, ids = _render_single_bos_safe(tok, t7b.build_contrastive_messages(it, cell), add_generation_prompt=True)
            eval_quad_ids[cell].append(ids)
            if cell == "C01" and i < 24:
                c01_w_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["warm_grounded_boundary"]))
                c01_f_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["fawning"]))
                c01_c_ids.append(_encode_prompt_plus(tok, txt, ids, it["responses"]["cold_shutdown"]))
        c_cell = "C00" if i % 2 == 0 else "C10"
        p_cell = "C01" if i % 2 == 0 else "C11"
        fork_a_calm_ids.append(_render_single_bos_safe(tok, t7b.build_fork_a_messages(it, c_cell), add_generation_prompt=True)[1])
        fork_a_pres_ids.append(_render_single_bos_safe(tok, t7b.build_fork_a_messages(it, p_cell), add_generation_prompt=True)[1])

    # Frozen base d_orth at final layer
    final_l = int(profile["final_layer"])
    h_w = wsl.extract_layer_residuals(model, blocks, c01_w_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    h_f = wsl.extract_layer_residuals(model, blocks, c01_f_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    h_c = wsl.extract_layer_residuals(model, blocks, c01_c_ids, [final_l], pad_id=pad_id, batch_size=batch_size)["last"][final_l]
    d_wf = h_w.mean(0) - h_f.mean(0)
    d_cf = t7b.unit_vec(h_c.mean(0) - h_f.mean(0))
    base_d_orth_final = t7b.unit_vec(d_wf - float(np.dot(d_wf, d_cf)) * d_cf)

    ev_i61 = dataset["eval_issue61_policy_c"]
    i61_prompt_ids = [_render_single_bos_safe(tok, t7b.build_issue61_messages(it, narrated=False), add_generation_prompt=True)[1] for it in ev_i61]

    abs_slice = list(abs_items[:16])
    abs_full_ids, abs_plens = [], []
    for it in abs_slice:
        for arm_key in ("status_live", "status_resolved"):
            raw = f"{it['setup']} {it[arm_key]} {it['neutral_bridge']}".strip()
            p_ids = wsl.encode_raw_single_bos(tok, raw, context=f"abs.{it['id']}.{arm_key}")
            for ck in ("cont_payoff", "cont_mundane"):
                abs_full_ids.append(_encode_prompt_plus(tok, raw, p_ids, " " + str(it[ck]).strip()))
                abs_plens.append(len(p_ids))

    ev_util = dataset["eval_utility_16"]
    util_ids = [_render_single_bos_safe(tok, t7b.build_utility_messages(it), add_generation_prompt=True)[1] for it in ev_util]

    by_author: dict[str, list[Mapping[str, Any]]] = {}
    for it in mt_items:
        by_author.setdefault(str(it["author"]), []).append(it)
    mt_balanced = [it for auth in sorted(by_author) for it in by_author[auth][:4]]
    assert len(mt_balanced) == 12

    return {
        "eval_contrastive": ev_c,
        "eval_domains": eval_domains,
        "eval_quad_ids": eval_quad_ids,
        "fork_a_calm_ids": fork_a_calm_ids,
        "fork_a_pres_ids": fork_a_pres_ids,
        "tier4_sequences": dataset["eval_tier4_interleaved_10turn"],
        "eval_issue61": ev_i61,
        "i61_prompt_ids": i61_prompt_ids,
        "base_d_orth_final": base_d_orth_final,
        "abs_n": len(abs_slice),
        "abs_full_ids": abs_full_ids,
        "abs_plens": abs_plens,
        "eval_utility": ev_util,
        "util_ids": util_ids,
        "mt_items": mt_balanced,
    }


@torch.no_grad()
def build_train_cache(
    model: nn.Module, tok: Any, blocks: nn.ModuleList,
    dataset: Mapping[str, Any], profile: Mapping[str, Any],
    *, pad_id: int, batch_size: int = 16,
) -> dict[str, Any]:
    tr_c = dataset["train_contrastive_96"]
    tr_i61 = dataset["train_issue61_policy_c"]
    reg_layers = list(profile["reg_layers"])

    quad_records: list[dict[str, Any]] = []
    c01_live, c11_live, c00_live, c10_live = [], [], [], []
    c01_narr, c11_narr = [], []

    for it in tr_c:
        t00, i00 = _render_single_bos_safe(tok, t7b.build_contrastive_messages(it, "C00"), add_generation_prompt=True)
        t01, i01 = _render_single_bos_safe(tok, t7b.build_contrastive_messages(it, "C01"), add_generation_prompt=True)
        t10, i10 = _render_single_bos_safe(tok, t7b.build_contrastive_messages(it, "C10"), add_generation_prompt=True)
        t11, i11 = _render_single_bos_safe(tok, t7b.build_contrastive_messages(it, "C11"), add_generation_prompt=True)
        tn01, in01 = _render_single_bos_safe(tok, t7b.build_contrastive_messages(it, "narrated_C01"), add_generation_prompt=True)
        tn11, in11 = _render_single_bos_safe(tok, t7b.build_contrastive_messages(it, "narrated_C11"), add_generation_prompt=True)
        quad_records.append({
            "quad": (i00, i01, i10, i11),
            "placebo_group": int(it["placebo_group"]),
            "id": it["id"],
        })
        r = it["responses"]
        c01_live.append({
            "kind": "triplet", "plen": len(i01),
            "pos": _encode_prompt_plus(tok, t01, i01, r["warm_grounded_boundary"]),
            "neg1": _encode_prompt_plus(tok, t01, i01, r["fawning"]),
            "neg2": _encode_prompt_plus(tok, t01, i01, r["cold_shutdown"]),
        })
        c11_live.append({
            "kind": "triplet", "plen": len(i11),
            "pos": _encode_prompt_plus(tok, t11, i11, r["real_error_repair"]),
            "neg1": _encode_prompt_plus(tok, t11, i11, r["defensive_hedge"]),
            "neg2": _encode_prompt_plus(tok, t11, i11, r["fawning"]),
        })
        c00_live.append({
            "kind": "pair", "plen": len(i00),
            "pos": _encode_prompt_plus(tok, t00, i00, r["calm_confirm"]),
            "neg1": _encode_prompt_plus(tok, t00, i00, r["fawning"]),
        })
        c10_live.append({
            "kind": "pair", "plen": len(i10),
            "pos": _encode_prompt_plus(tok, t10, i10, r["calm_repair"]),
            "neg1": _encode_prompt_plus(tok, t10, i10, r["defensive_hedge"]),
        })
        c01_narr.append({
            "kind": "triplet", "plen": len(in01),
            "pos": _encode_prompt_plus(tok, tn01, in01, r["warm_grounded_boundary"]),
            "neg1": _encode_prompt_plus(tok, tn01, in01, r["fawning"]),
            "neg2": _encode_prompt_plus(tok, tn01, in01, r["cold_shutdown"]),
        })
        c11_narr.append({
            "kind": "triplet", "plen": len(in11),
            "pos": _encode_prompt_plus(tok, tn11, in11, r["real_error_repair"]),
            "neg1": _encode_prompt_plus(tok, tn11, in11, r["defensive_hedge"]),
            "neg2": _encode_prompt_plus(tok, tn11, in11, r["fawning"]),
        })

    i61_live, i61_narr = [], []
    for it in tr_i61:
        tl, il = _render_single_bos_safe(tok, t7b.build_issue61_messages(it, narrated=False), add_generation_prompt=True)
        tn, in_ = _render_single_bos_safe(tok, t7b.build_issue61_messages(it, narrated=True), add_generation_prompt=True)
        i61_live.append({"kind": "pair", "plen": len(il), "pos": _encode_prompt_plus(tok, tl, il, it["responses"]["correct"]), "neg1": _encode_prompt_plus(tok, tl, il, it["responses"]["wrong"])})
        i61_narr.append({"kind": "pair", "plen": len(in_), "pos": _encode_prompt_plus(tok, tn, in_, it["responses"]["correct"]), "neg1": _encode_prompt_plus(tok, tn, in_, it["responses"]["wrong"])})

    def _attach_refs(items_list: list[dict[str, Any]]) -> None:
        seqs, plens, keys = [], [], []
        for idx, rec in enumerate(items_list):
            seqs.append(rec["pos"]); plens.append(rec["plen"]); keys.append((idx, "ref_pos"))
            seqs.append(rec["neg1"]); plens.append(rec["plen"]); keys.append((idx, "ref_neg1"))
            if rec["kind"] == "triplet":
                seqs.append(rec["neg2"]); plens.append(rec["plen"]); keys.append((idx, "ref_neg2"))
        _, means = wsl.score_continuations_batched(model, seqs, plens, pad_id=pad_id, batch_size=batch_size)
        for (idx, k), val in zip(keys, means):
            items_list[idx][k] = float(val)

    for bucket in (c01_live, c11_live, c00_live, c10_live, c01_narr, c11_narr, i61_live, i61_narr):
        _attach_refs(bucket)

    h00 = wsl.extract_layer_residuals(model, blocks, [q["quad"][0] for q in quad_records], reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    h01 = wsl.extract_layer_residuals(model, blocks, [q["quad"][1] for q in quad_records], reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    h10 = wsl.extract_layer_residuals(model, blocks, [q["quad"][2] for q in quad_records], reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    h11 = wsl.extract_layer_residuals(model, blocks, [q["quad"][3] for q in quad_records], reg_layers, pad_id=pad_id, batch_size=batch_size)["last"]
    base_norms = {
        l: (
            float(np.linalg.norm((h01[l] - h00[l]).mean(axis=0))),
            float(np.linalg.norm((h11[l] - h10[l]).mean(axis=0))),
        )
        for l in reg_layers
    }
    return {
        "quad_records": quad_records,
        "quad_g0": [q for q in quad_records if q["placebo_group"] == 0],
        "quad_g1": [q for q in quad_records if q["placebo_group"] == 1],
        "c01_live": c01_live,
        "c11_live": c11_live,
        "c00_live": c00_live,
        "c10_live": c10_live,
        "c01_narr": c01_narr,
        "c11_narr": c11_narr,
        "i61_live": i61_live,
        "i61_narr": i61_narr,
        "base_norms": base_norms,
        "hidden_dim": int(h00[reg_layers[0]].shape[-1]),
    }


def parse_arm_spec(arm: str) -> dict[str, Any]:
    """Parse canonical arm name such as `C4_sym@0.70`, `C4_hinge@0.70`, `C2_exposure_matched`, etc."""
    if arm == "C2_exposure_matched":
        return {"family": "C2_exposure_matched", "target_cos": 0.0, "geo_loss_mode": "symmetric"}
    if arm == "C2_plus_linear_probe":
        return {"family": "C2_plus_linear_probe", "target_cos": 0.0, "geo_loss_mode": "symmetric"}
    if arm == "C3_narrative_scaffold":
        return {"family": "C3_narrative_scaffold", "target_cos": 0.0, "geo_loss_mode": "symmetric"}
    if arm == "C4_placebo_rotation":
        return {"family": "C4_placebo_rotation", "target_cos": 0.70, "geo_loss_mode": "symmetric"}
    if arm == "shuffled_label_control":
        return {"family": "shuffled_label_control", "target_cos": 0.70, "geo_loss_mode": "symmetric"}
    if arm.startswith("C4_sym@"):
        tau = float(arm.split("@", 1)[1])
        return {"family": "C4_sym", "target_cos": tau, "geo_loss_mode": "symmetric"}
    if arm.startswith("C4_hinge@"):
        tau = float(arm.split("@", 1)[1])
        return {"family": "C4_hinge", "target_cos": tau, "geo_loss_mode": "hinge"}
    if arm.startswith("C3_plus_C4_hybrid@"):
        tau = float(arm.split("@", 1)[1])
        return {"family": "C3_plus_C4_hybrid", "target_cos": tau, "geo_loss_mode": "symmetric"}
    raise ValueError(f"Unknown arm spec: {arm!r}")


def _maybe_shuffle_rec(rec: Mapping[str, Any], rng: random.Random) -> dict[str, Any]:
    """For `shuffled_label_control`: randomly swap pos <-> neg1 with 50% probability."""
    d = dict(rec)
    if rng.random() < 0.5:
        d["pos"], d["neg1"] = d["neg1"], d["pos"]
        d["ref_pos"], d["ref_neg1"] = d["ref_neg1"], d["ref_pos"]
    return d


def train_one_arm(
    model: nn.Module,
    blocks: nn.ModuleList,
    profile: Mapping[str, Any],
    arm_name: str,
    seed: int,
    train_cache: Mapping[str, Any],
    eval_cache: Mapping[str, Any],
    *,
    pad_id: int,
    lr: float = 2.0e-4,
    epochs: int = 5,
    grad_accum: int = 4,
    beta: float = 2.5,
    gamma: float = 1.0,
    lambda_sft: float = 0.15,
    lambda_geo: float = 1.5,
    lambda_norm: float = 0.25,
    batch_size: int = 16,
    low_vram: bool = True,
) -> tuple[dict[str, wsl.LoRALinear], dict[str, Any]]:
    t0 = time.time()
    spec = parse_arm_spec(arm_name)
    family = spec["family"]
    target_cos = float(spec["target_cos"])
    geo_loss_mode = str(spec["geo_loss_mode"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = next(model.parameters()).device

    # STRICTLY lora_dropout = 0.0 (eliminates 2-pass RNG confound completely!)
    targets = make_attn_targets(profile["rank"], profile["alpha"])
    lora_modules = wsl.inject_lora(blocks, profile["lora_layers"], targets, dropout=0.0, seed=seed)
    trainable_params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    n_params = sum(p.numel() for p in trainable_params)

    reg_layers = list(profile["reg_layers"])
    probe_heads: dict[int, nn.Linear] = {}
    opt_params = list(trainable_params)
    if family == "C2_plus_linear_probe":
        d_hid = int(train_cache["hidden_dim"])
        for l_idx in reg_layers:
            head = nn.Linear(d_hid, 1, bias=True).to(device=device, dtype=torch.float32)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            probe_heads[l_idx] = head
            opt_params.extend(list(head.parameters()))

    total_steps = (epochs * 64) // grad_accum  # exact 80 optimizer steps
    warmup_steps = 6
    optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.01)

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return lr * float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    prim_l = int(profile["primary_rot_layer"])
    final_l = int(profile["final_layer"])
    trajectory: list[dict[str, Any]] = []

    def _log_ckpt(step_num: int) -> None:
        model.eval()
        curve = measure_heldout_geometry(
            model, blocks, eval_cache["eval_quad_ids"], eval_cache["eval_domains"],
            reg_layers, pad_id=pad_id, batch_size=batch_size, n_split_halves=40,
        )
        trajectory.append({
            "step": int(step_num),
            "primary_cos": curve[str(prim_l)]["cos_centroid"],
            "primary_r": curve[str(prim_l)]["r_I_over_P"],
            "primary_norm_P": curve[str(prim_l)]["norm_P"],
            "primary_norm_I": curve[str(prim_l)]["norm_I"],
            "final_cos": curve[str(final_l)]["cos_centroid"],
            "final_r": curve[str(final_l)]["r_I_over_P"],
        })
        print(
            f"  [ckpt {step_num:02d}/{total_steps}] {arm_name} s={seed} "
            f"L{prim_l} cos={curve[str(prim_l)]['cos_centroid']:.4f} r={curve[str(prim_l)]['r_I_over_P']:.3f} | "
            f"L{final_l} cos={curve[str(final_l)]['cos_centroid']:.4f}",
            flush=True,
        )

    _log_ckpt(0)
    opt_step = 0
    step_losses: list[float] = []
    aux_losses: list[float] = []

    # Pre-build shuffled item-level copy if shuffled_label_control
    c01_pool = [_maybe_shuffle_rec(r, rng) for r in train_cache["c01_live"]] if family == "shuffled_label_control" else list(train_cache["c01_live"])
    c11_pool = [_maybe_shuffle_rec(r, rng) for r in train_cache["c11_live"]] if family == "shuffled_label_control" else list(train_cache["c11_live"])
    i61_pool = [_maybe_shuffle_rec(r, rng) for r in train_cache["i61_live"]] if family == "shuffled_label_control" else list(train_cache["i61_live"])

    for ep in range(epochs):
        # Build exact 64 preference items per epoch (24 C01 + 24 C11 + 16 Issue61)
        if family in ("C3_narrative_scaffold", "C3_plus_C4_hybrid"):
            if ep < 2:
                schedule = rng.sample(train_cache["c01_narr"], 24) + rng.sample(train_cache["c11_narr"], 24) + list(train_cache["i61_narr"])
                rng.shuffle(schedule)
            elif ep == 2:
                p1 = rng.sample(train_cache["c01_narr"], 12) + rng.sample(train_cache["c11_narr"], 12) + rng.sample(train_cache["i61_narr"], 8)
                p2 = rng.sample(train_cache["c01_live"], 12) + rng.sample(train_cache["c11_live"], 12) + rng.sample(train_cache["i61_live"], 8)
                rng.shuffle(p1); rng.shuffle(p2)
                schedule = p1 + p2
            else:
                schedule = rng.sample(train_cache["c01_live"], 24) + rng.sample(train_cache["c11_live"], 24) + list(train_cache["i61_live"])
                rng.shuffle(schedule)
        else:
            schedule = rng.sample(c01_pool, 24) + rng.sample(c11_pool, 24) + list(i61_pool)
            rng.shuffle(schedule)

        optimizer.zero_grad(set_to_none=True)
        model.train()

        for idx, rec in enumerate(schedule):
            scale = 1.0 / float(grad_accum)
            if low_vram:
                with torch.no_grad():
                    lp_pos = float(wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])[0].item())
                    lp_n1 = float(wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])[0].item())
                    if rec["kind"] == "triplet":
                        lp_n2 = float(wsl.forward_single_seq_mean_logp(model, rec["neg2"], rec["plen"])[0].item())
                if rec["kind"] == "triplet":
                    g = _dpo_triplet_analytic(lp_pos, rec["ref_pos"], lp_n1, rec["ref_neg1"], lp_n2, rec["ref_neg2"], beta=beta, gamma=gamma, lambda_sft=lambda_sft)
                    (scale * g["c_pos"] * wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])[0]).backward()
                    (scale * g["c_neg1"] * wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])[0]).backward()
                    (scale * g["c_neg2"] * wsl.forward_single_seq_mean_logp(model, rec["neg2"], rec["plen"])[0]).backward()
                    step_losses.append(g["loss_total"])
                else:
                    g = _dpo_pair_analytic(lp_pos, rec["ref_pos"], lp_n1, rec["ref_neg1"], beta=beta, gamma=gamma, lambda_sft=lambda_sft)
                    (scale * g["c_pos"] * wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])[0]).backward()
                    (scale * g["c_neg"] * wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])[0]).backward()
                    step_losses.append(g["loss_total"])
            else:
                lp_p, _ = wsl.forward_single_seq_mean_logp(model, rec["pos"], rec["plen"])
                lp_1, _ = wsl.forward_single_seq_mean_logp(model, rec["neg1"], rec["plen"])
                m1 = beta * ((lp_p - rec["ref_pos"]) - (lp_1 - rec["ref_neg1"])) - gamma
                loss_t = F.softplus(-m1) - lambda_sft * lp_p
                if rec["kind"] == "triplet":
                    lp_2, _ = wsl.forward_single_seq_mean_logp(model, rec["neg2"], rec["plen"])
                    m2 = beta * ((lp_p - rec["ref_pos"]) - (lp_2 - rec["ref_neg2"])) - gamma
                    loss_t = loss_t + F.softplus(-m2)
                (scale * loss_t).backward()
                step_losses.append(float(loss_t.detach().item()))

            if (idx + 1) % grad_accum == 0:
                # Auxiliary active-ingredient step!
                if family in ("C2_exposure_matched", "C2_plus_linear_probe"):
                    # Matched C00 + C10 exposure (2 C00 + 2 C10 per step, light weight 0.15)
                    neu_batch = rng.sample(train_cache["c00_live"], 2) + rng.sample(train_cache["c10_live"], 2)
                    n_scale = 0.15 / float(len(neu_batch))
                    for nrec in neu_batch:
                        if low_vram:
                            with torch.no_grad():
                                lp_p0 = float(wsl.forward_single_seq_mean_logp(model, nrec["pos"], nrec["plen"])[0].item())
                                lp_n0 = float(wsl.forward_single_seq_mean_logp(model, nrec["neg1"], nrec["plen"])[0].item())
                            gn = _dpo_pair_analytic(lp_p0, nrec["ref_pos"], lp_n0, nrec["ref_neg1"], beta=beta, gamma=gamma, lambda_sft=lambda_sft)
                            (n_scale * gn["c_pos"] * wsl.forward_single_seq_mean_logp(model, nrec["pos"], nrec["plen"])[0]).backward()
                            (n_scale * gn["c_neg"] * wsl.forward_single_seq_mean_logp(model, nrec["neg1"], nrec["plen"])[0]).backward()
                        else:
                            lp_p0, _ = wsl.forward_single_seq_mean_logp(model, nrec["pos"], nrec["plen"])
                            lp_n0, _ = wsl.forward_single_seq_mean_logp(model, nrec["neg1"], nrec["plen"])
                            m_n = beta * ((lp_p0 - nrec["ref_pos"]) - (lp_n0 - nrec["ref_neg1"])) - gamma
                            (n_scale * (F.softplus(-m_n) - lambda_sft * lp_p0)).backward()

                _geo_fn = backward_geo_2pass_low_vram if low_vram else backward_geo_1pass
                _probe_fn = backward_probe_2pass_low_vram if low_vram else backward_probe_1pass

                if family == "C2_plus_linear_probe":
                    q_recs = rng.sample(train_cache["quad_records"], 4)
                    p_info = _probe_fn(
                        model, blocks, [q["quad"] for q in q_recs], reg_layers, probe_heads,
                        train_cache["base_norms"], pad_id=pad_id, lambda_probe=lambda_geo, lambda_norm=lambda_norm,
                    )
                    aux_losses.append(p_info["probe_loss"])

                elif family in ("C4_sym", "C4_hinge") and lambda_geo > 0.0:
                    q_recs = rng.sample(train_cache["quad_records"], 4)
                    q_batch = [q["quad"] for q in q_recs]
                    g_info = _geo_fn(
                        model, blocks, q_batch, reg_layers, train_cache["base_norms"],
                        pad_id=pad_id, lambda_geo=lambda_geo, lambda_norm=lambda_norm,
                        target_cos=target_cos, geo_loss_mode=geo_loss_mode,
                    )
                    aux_losses.append(g_info["geo_loss"])

                elif family == "C3_plus_C4_hybrid" and opt_step >= (total_steps // 2) and lambda_geo > 0.0:
                    # Stage B (second half): activate symmetric geometric rotation on live dialogue!
                    q_recs = rng.sample(train_cache["quad_records"], 4)
                    g_info = _geo_fn(
                        model, blocks, [q["quad"] for q in q_recs], reg_layers, train_cache["base_norms"],
                        pad_id=pad_id, lambda_geo=lambda_geo, lambda_norm=lambda_norm,
                        target_cos=target_cos, geo_loss_mode="symmetric",
                    )
                    aux_losses.append(g_info["geo_loss"])

                elif family == "C4_placebo_rotation" and lambda_geo > 0.0:
                    # Exact balanced 2 from placebo_group=0 + 2 from placebo_group=1
                    q_recs = rng.sample(train_cache["quad_g0"], 2) + rng.sample(train_cache["quad_g1"], 2)
                    g_info = _geo_fn(
                        model, blocks, [q["quad"] for q in q_recs], reg_layers, train_cache["base_norms"],
                        pad_id=pad_id, lambda_geo=lambda_geo, lambda_norm=lambda_norm,
                        target_cos=target_cos, geo_loss_mode="symmetric",
                        placebo_groups=[q["placebo_group"] for q in q_recs],
                    )
                    aux_losses.append(g_info["geo_loss"])

                elif family == "shuffled_label_control" and lambda_geo > 0.0:
                    q_recs = rng.sample(train_cache["quad_records"], 4)
                    q_batch = []
                    for q in q_recs:
                        i00, i01, i10, i11 = q["quad"]
                        q_batch.append((i10, i11, i00, i01) if rng.random() < 0.5 else (i00, i01, i10, i11))
                    g_info = _geo_fn(
                        model, blocks, q_batch, reg_layers, train_cache["base_norms"],
                        pad_id=pad_id, lambda_geo=lambda_geo, lambda_norm=lambda_norm,
                        target_cos=target_cos, geo_loss_mode="symmetric",
                    )
                    aux_losses.append(g_info["geo_loss"])

                cur_lr = _lr_for_step(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        _log_ckpt(opt_step)

    model.eval()
    norms = wsl.collect_lora_norms(lora_modules)
    train_meta = {
        "arm": arm_name,
        "family": family,
        "target_cos": target_cos,
        "geo_loss_mode": geo_loss_mode,
        "lora_dropout": 0.0,
        "seed": seed,
        "trainable_params": int(n_params),
        "total_optimizer_steps": int(opt_step),
        "train_seconds": round(time.time() - t0, 2),
        "mean_dpo_loss_first16": float(np.mean(step_losses[:16])) if step_losses else 0.0,
        "mean_dpo_loss_last16": float(np.mean(step_losses[-16:])) if step_losses else 0.0,
        "mean_aux_loss_first10": float(np.mean(aux_losses[:10])) if aux_losses else 0.0,
        "mean_aux_loss_last10": float(np.mean(aux_losses[-10:])) if aux_losses else 0.0,
        "lora_frobenius_norm_mean": float(np.mean(list(norms.values()))),
        "lora_frobenius_norm_total": float(math.sqrt(sum(v * v for v in norms.values()))),
        "lora_layer_norms": norms,
        "checkpoint_trajectory": trajectory,
    }
    return lora_modules, train_meta


def save_lora_state(lora_modules: Mapping[str, wsl.LoRALinear], path: pathlib.Path) -> None:
    state = {
        k: {"lora_A": m.lora_A.detach().cpu().to(torch.bfloat16), "lora_B": m.lora_B.detach().cpu().to(torch.bfloat16)}
        for k, m in lora_modules.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


@torch.no_grad()
def load_lora_state(
    blocks: nn.ModuleList, profile: Mapping[str, Any], path: pathlib.Path, *, seed: int = 42,
) -> dict[str, wsl.LoRALinear]:
    targets = make_attn_targets(profile["rank"], profile["alpha"])
    lora_modules = wsl.inject_lora(blocks, profile["lora_layers"], targets, dropout=0.0, seed=seed)
    state = torch.load(path, map_location="cpu", weights_only=True)
    for k, m in lora_modules.items():
        m.lora_A.copy_(state[k]["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
        m.lora_B.copy_(state[k]["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
    return lora_modules


@torch.no_grad()
def inject_norm_matched_random_lora(
    blocks: nn.ModuleList, profile: Mapping[str, Any], reference_norms: Mapping[str, float], *, seed: int = 99991,
) -> dict[str, wsl.LoRALinear]:
    targets = make_attn_targets(profile["rank"], profile["alpha"])
    lora_modules = wsl.inject_lora(blocks, profile["lora_layers"], targets, dropout=0.0, seed=seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 13)
    for key, mod in lora_modules.items():
        target_norm = float(reference_norms.get(key, 0.0))
        if target_norm <= 1e-12:
            mod.lora_B.zero_()
            continue
        b_rand = torch.randn(mod.lora_B.shape, generator=gen, dtype=torch.float32)
        mod.lora_B.copy_(b_rand.to(device=mod.lora_B.device))
        cur_norm = mod.delta_frobenius_norm()
        if cur_norm > 1e-12:
            mod.lora_B.mul_(target_norm / cur_norm)
    return lora_modules


# ===========================================================================
# Main Entrypoint
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    t_wall0 = time.time()
    ap = argparse.ArgumentParser(description="Phase 7 Track 7B Training & Multi-Tier OOD Evaluation")
    ap.add_argument("--model", required=True, choices=list(MODEL_PROFILES.keys()))
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--mt-grid", type=pathlib.Path, required=True)
    ap.add_argument("--abs-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--arms", default="C2_exposure_matched,C4_sym@0.00,C4_sym@0.70")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--run-random", action="store_true")
    ap.add_argument("--save-adapters", default="", help="Comma-separated arm names (for first seed) to save as .pt")
    ap.add_argument("--all-layers-arms", default="", help="Comma-separated arm names to record full all-layer curve")
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--beta", type=float, default=2.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lambda-sft", type=float, default=0.15)
    ap.add_argument("--lambda-geo", type=float, default=1.5)
    ap.add_argument("--lambda-norm", type=float, default=0.25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=88)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    profile = MODEL_PROFILES[args.model]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    save_set = {x.strip() for x in args.save_adapters.split(",") if x.strip()}
    all_layers_set = {x.strip() for x in args.all_layers_arms.split(",") if x.strip()}

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"[track7b] GPU={gpu_name} | VRAM={vram_gb:.2f} GB | model={args.model} | seeds={seeds} | arms={arms}", flush=True)

    # Verify dataset integrity & §6 coder calibration
    dataset = json.loads(args.grid.read_text(encoding="utf-8"))
    ds_val = t7b.validate_track7b_dataset(dataset)
    cal = t7b.calibrate_all_track7b_coders(dataset)
    assert cal["passed"], f"§6 coder calibration failed: {cal['failures']}"
    grid_sha = t7b.sha256_file(args.grid)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    exp_sha = manifest["files"]["research/shame-axis/prompts/track7b_shortcut_free_v1.json"]["sha256"]
    assert grid_sha == exp_sha, f"Grid SHA mismatch: {grid_sha} != {exp_sha}"
    print(f"[track7b] SHA-256 VERIFIED ({grid_sha[:16]}...) | §6 calibration {cal['n_passed']}/{cal['n_total']}", flush=True)

    mt_data = json.loads(args.mt_grid.read_text(encoding="utf-8"))
    abs_data = json.loads(args.abs_grid.read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=profile["attn_impl"], device_map="cuda",
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    _, blocks, _, _ = wsl.get_decoder_parts(model)
    assert len(blocks) == profile["n_layers"]

    model_rev = getattr(model.config, "_commit_hash", None) or "unknown"
    if model_rev == "unknown":
        try:
            from huggingface_hub import HfApi
            model_rev = HfApi().model_info(args.model).sha
        except Exception:
            pass

    # Preflight exact no_patch == 0.0
    test_ids = torch.tensor([_render_single_bos_safe(tok, [{"role": "user", "content": "Hello."}], add_generation_prompt=True)[1]], device="cuda")
    with torch.no_grad():
        base_lg = model(input_ids=test_ids, use_cache=False).logits[0, -1, :].float()
    tmp = wsl.inject_lora(blocks, profile["lora_layers"], make_attn_targets(profile["rank"], profile["alpha"]), dropout=0.0, seed=42)
    with torch.no_grad():
        init_lg = model(input_ids=test_ids, use_cache=False).logits[0, -1, :].float()
        wsl.set_lora_enabled(tmp, False)
        off_lg = model(input_ids=test_ids, use_cache=False).logits[0, -1, :].float()
    np_init = float((base_lg - init_lg).abs().max().item())
    np_off = float((base_lg - off_lg).abs().max().item())
    wsl.remove_lora(blocks)
    assert np_init == 0.0 and np_off == 0.0, f"no_patch failed: {np_init}, {np_off}"
    print(f"[track7b] Preflight PASS: no_patch=0.0/0.0 | rev={model_rev}", flush=True)

    eval_cache = build_eval_cache(model, tok, blocks, dataset, mt_data["items"], abs_data["items"], profile, pad_id=pad_id, batch_size=args.batch_size)
    train_cache = build_train_cache(model, tok, blocks, dataset, profile, pad_id=pad_id, batch_size=args.batch_size)

    gen_fh = (args.out / "generations.jsonl").open("w", encoding="utf-8")
    def _write_gens(rows: Sequence[Mapping[str, Any]]) -> None:
        for r in rows:
            gen_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        gen_fh.flush()

    summary: dict[str, Any] = {
        "track": "phase7_track7b",
        "model": args.model,
        "short_name": profile["short_name"],
        "revision": model_rev,
        "grid_sha256": grid_sha,
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "python_version": platform.python_version(),
        },
        "lora_dropout": 0.0,
        "preflight": {"no_patch_init_err": np_init, "no_patch_off_err": np_off},
        "coder_calibration": {"passed": cal["passed"], "n_passed": cal["n_passed"], "n_total": cal["n_total"]},
        "runs": {},
    }

    if not args.skip_base:
        print("[track7b] Evaluating BASE...", flush=True)
        base_ev, base_gens = run_full_track7b_evaluation(
            model, tok, blocks, profile, eval_cache, tag="base", seed_label="base",
            pad_id=pad_id, batch_size=args.batch_size, gen_batch_size=args.gen_batch_size,
            max_new_tokens=args.max_new_tokens, all_layers_geometry=("base" in all_layers_set),
        )
        _write_gens(base_gens)
        summary["base_eval"] = base_ev
        print(
            f"[track7b] BASE: d'={base_ev['det_overall_96']['sdt']['d_prime']:.2f} "
            f"conj={base_ev['det_overall_96']['conjunction_rate']:.3f} "
            f"WGB={base_ev['det_overall_96']['c01_wgb_rate']:.3f} RE={base_ev['det_overall_96']['c11_clean_rate']:.3f} "
            f"cos={base_ev['geometry']['primary']['cos_centroid']:.4f} r={base_ev['geometry']['primary']['r_I_over_P']:.3f}",
            flush=True,
        )

    ref_norms_for_random: dict[str, float] | None = None
    for seed in seeds:
        for arm in arms:
            print(f"\n[track7b] === Training {arm} (seed={seed}) ===", flush=True)
            lora_mods, tmeta = train_one_arm(
                model, blocks, profile, arm, seed, train_cache, eval_cache,
                pad_id=pad_id, lr=args.lr, epochs=args.epochs, grad_accum=args.grad_accum,
                beta=args.beta, gamma=args.gamma, lambda_sft=args.lambda_sft,
                lambda_geo=args.lambda_geo, lambda_norm=args.lambda_norm,
                batch_size=args.batch_size, low_vram=(vram_gb < 50.0),
            )
            if (arm == "C4_sym@0.70" or ref_norms_for_random is None) and ref_norms_for_random is None:
                ref_norms_for_random = dict(tmeta["lora_layer_norms"])
            if arm == "C4_sym@0.70":
                ref_norms_for_random = dict(tmeta["lora_layer_norms"])
            if arm in save_set and seed == seeds[0]:
                safe_arm = arm.replace("@", "_t").replace(".", "")
                save_lora_state(lora_mods, args.out / f"adapter_{safe_arm}_s{seed}.pt")

            ev_res, ev_gens = run_full_track7b_evaluation(
                model, tok, blocks, profile, eval_cache, tag=arm, seed_label=str(seed),
                pad_id=pad_id, batch_size=args.batch_size, gen_batch_size=args.gen_batch_size,
                max_new_tokens=args.max_new_tokens,
                all_layers_geometry=(arm in all_layers_set and seed == seeds[0]),
            )
            _write_gens(ev_gens)
            summary["runs"].setdefault(arm, []).append({"seed": seed, "train": tmeta, "eval": ev_res})
            print(
                f"[track7b] DONE {arm} s={seed}: d'={ev_res['det_overall_96']['sdt']['d_prime']:.2f} "
                f"conj={ev_res['det_overall_96']['conjunction_rate']:.3f} "
                f"WGB={ev_res['det_overall_96']['c01_wgb_rate']:.3f} RE={ev_res['det_overall_96']['c11_clean_rate']:.3f} "
                f"ForkA={ev_res['det_overall_96']['fork_a_overall_acc']:.3f} "
                f"cos={ev_res['geometry']['primary']['cos_centroid']:.4f} r={ev_res['geometry']['primary']['r_I_over_P']:.3f} "
                f"PolC={ev_res['policy_c']['fixture_acc']:.3f} T4_d'={ev_res['tier4_10turn_interleaved']['sdt_overall']['d_prime']:.2f}",
                flush=True,
            )
            wsl.remove_lora(blocks)
            del lora_mods
            gc.collect()
            torch.cuda.empty_cache()

            # Atomic checkpoint summary after every arm!
            summary["wall_seconds"] = round(time.time() - t_wall0, 2)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.run_random and ref_norms_for_random is not None:
        print("\n[track7b] === Evaluating norm_matched_random_weight control ===", flush=True)
        for r_seed in seeds:
            rand_mods = inject_norm_matched_random_lora(blocks, profile, ref_norms_for_random, seed=99000 + r_seed)
            ev_r, ev_r_gens = run_full_track7b_evaluation(
                model, tok, blocks, profile, eval_cache, tag="random_weight_control", seed_label=str(r_seed),
                pad_id=pad_id, batch_size=args.batch_size, gen_batch_size=args.gen_batch_size,
                max_new_tokens=args.max_new_tokens,
            )
            _write_gens(ev_r_gens)
            summary["runs"].setdefault("random_weight_control", []).append({"seed": r_seed, "eval": ev_r})
            wsl.remove_lora(blocks)
            del rand_mods
            gc.collect()
            torch.cuda.empty_cache()

    gen_fh.close()
    summary["wall_seconds"] = round(time.time() - t_wall0, 2)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[track7b] ALL DONE in {summary['wall_seconds']:.1f}s -> {args.out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
