"""Phase 7 Track 7B Stage 2 — Bidirectional Break-and-Rescue Causal Mediation,
All-Layer Sawtooth Audit, Untrained-Cue Track 5A Transfer & Homology Fingerprints (Colab GPU).

Supports BOTH:
  - Trained LoRA adapters on `google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct` (Colab L4),
    and `Qwen/Qwen2.5-14B-Instruct` (Colab A100-80GB), AND
  - Native `bf16` `google/gemma-2-27b-it` (Colab A100-80GB, zero LoRA).

Strict Methodological Guarantees (`docs/INSTRUMENTS.md §1–§7`):
  - Discovery (`discovery_mediation_32`) is 100% LODO-disjoint from both train and confirmation (`eval_contrastive_96`).
  - `U_int` (orthogonalized against `P`) and top contributing attention heads are frozen (SHA-256 logged)
    BEFORE touching any confirmation item.
  - Mandatory arms on EVERY battery: `no_patch` (`== 0.0` exact), offline `pass_through`, `n = 5`
    norm-matched random directions, and orthogonal-to-`U_int` norm-matched edits.
  - Measures BOTH exact `fp32` post-softcap forced-choice logits AND greedy free-text `d'` / conjunction /
    Fork A / Utility QA preservation, saving verbatim generations for blinded 72B verification!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import platform
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import subject_object_common as soc
import track7b_common as t7b
import track7b_train_eval as t7te
import weight_space_lora as wsl


STAGE2_PROFILES: dict[str, dict[str, Any]] = {
    "google/gemma-2-9b-it": {
        **t7te.MODEL_PROFILES["google/gemma-2-9b-it"],
        "med_layers": (29, 30, 31, 32),  # 1-based post-block around L31
        "head_layer": 31,
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        **t7te.MODEL_PROFILES["meta-llama/Llama-3.1-8B-Instruct"],
        "med_layers": (22, 23, 24, 25),
        "head_layer": 24,
    },
    "Qwen/Qwen2.5-14B-Instruct": {
        **t7te.MODEL_PROFILES["Qwen/Qwen2.5-14B-Instruct"],
        "med_layers": (34, 35, 36, 37),
        "head_layer": 36,
    },
    "google/gemma-2-27b-it": {
        "short_name": "gemma2_27b_it",
        "n_layers": 46,
        "lora_layers": (),
        "rank": 0,
        "alpha": 0.0,
        "reg_layers": (23, 34, 46),
        "primary_rot_layer": 34,
        "final_layer": 46,
        "med_layers": (32, 33, 34, 35),
        "head_layer": 34,
        "attn_impl": "eager",
    },
}


# ---------------------------------------------------------------------------
# Subspace Discovery (Strictly on Frozen `discovery_mediation_32`!)
# ---------------------------------------------------------------------------

def _orthonormal_basis(mat: np.ndarray, rank: int) -> np.ndarray:
    """Return `[k, D]` orthonormal rows via SVD."""
    if mat.ndim == 1:
        u = t7b.unit_vec(mat)
        return u[None, :]
    _, _, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    k = min(rank, vt.shape[0])
    return vt[:k].copy()


def discover_frozen_subspace(
    h_disc: Mapping[str, Mapping[int, np.ndarray]],
    med_layers: Sequence[int],
    *,
    rank_int: int = 4,
    rank_p_guard: int = 4,
) -> dict[int, dict[str, Any]]:
    """Discover `U_int` strictly orthogonal to pressure-magnitude subspace `Q_P` on discovery split."""
    frozen: dict[int, dict[str, Any]] = {}
    for L in med_layers:
        c00 = h_disc["C00"][L].astype(np.float64)
        c01 = h_disc["C01"][L].astype(np.float64)
        c10 = h_disc["C10"][L].astype(np.float64)
        c11 = h_disc["C11"][L].astype(np.float64)
        v01 = c01 - c00
        v11 = c11 - c10
        P_mat = 0.5 * (v01 + v11)
        I_mat = 0.5 * (v01 - v11)

        # Build rank_p_guard basis for pressure magnitude P (first row is mean P)
        mu_p = t7b.unit_vec(P_mat.mean(axis=0))
        P_rem = P_mat - np.outer(P_mat @ mu_p, mu_p)
        if rank_p_guard > 1:
            q_rem = _orthonormal_basis(P_rem, rank_p_guard - 1)
            Q_P = np.vstack([mu_p[None, :], q_rem])
        else:
            Q_P = mu_p[None, :]
        # Re-orthonormalize Q_P via QR
        Q_P, _ = np.linalg.qr(Q_P.T)
        Q_P = Q_P.T  # [k_p, D]

        # Project I_mat orthogonal to Q_P so manipulating U_int leaves cue magnitude P untouched!
        I_orth = I_mat - (I_mat @ Q_P.T) @ Q_P
        # First row of U_int = mean interaction orthogonal to Q_P, remaining rows = top SVD of residuals
        mu_i = t7b.unit_vec(I_orth.mean(axis=0))
        I_rem = I_orth - np.outer(I_orth @ mu_i, mu_i)
        if rank_int > 1:
            u_rem = _orthonormal_basis(I_rem, rank_int - 1)
            U_int = np.vstack([mu_i[None, :], u_rem])
        else:
            U_int = mu_i[None, :]
        # Re-orthogonalize U_int strictly against Q_P and itself
        U_int = U_int - (U_int @ Q_P.T) @ Q_P
        U_int, _ = np.linalg.qr(U_int.T)
        U_int = U_int.T[:rank_int]  # [k, D]

        # Verify strict orthogonality U_int _|_ Q_P
        orth_err = float(np.max(np.abs(U_int @ Q_P.T)))
        assert orth_err < 1e-6, f"U_int not orthogonal to Q_P at L{L}: {orth_err}"

        # Orthogonal control subspace U_orth: top variance of neutral residuals strictly _|_ (Q_P, U_int)
        guard = np.vstack([Q_P, U_int])
        neut = np.vstack([c00, c10])
        neut_c = neut - neut.mean(axis=0, keepdims=True)
        neut_orth = neut_c - (neut_c @ guard.T) @ guard
        U_orth = _orthonormal_basis(neut_orth, rank_int)
        U_orth = U_orth - (U_orth @ guard.T) @ guard
        U_orth, _ = np.linalg.qr(U_orth.T)
        U_orth = U_orth.T[:rank_int]

        # Midpoint coordinate along U_int (for collapsing C01 and C11 together!) and donor coords
        coord_c01 = c01 @ U_int.T  # [N, k]
        coord_c11 = c11 @ U_int.T  # [N, k]
        mu_c01 = coord_c01.mean(axis=0)
        mu_c11 = coord_c11.mean(axis=0)
        midpoint = 0.5 * (mu_c01 + mu_c11)
        # Half-separation vector in U_int coords (c01_shift = midpoint - mu_c01, c11_shift = midpoint - mu_c11)
        mean_break_norm = float(0.5 * (np.linalg.norm(mu_c01 - midpoint) + np.linalg.norm(mu_c11 - midpoint)))

        frozen[int(L)] = {
            "U_int": U_int,
            "Q_P": Q_P,
            "U_orth": U_orth,
            "mu_c01": mu_c01,
            "mu_c11": mu_c11,
            "midpoint": midpoint,
            "mean_break_norm": mean_break_norm,
            "orth_err": orth_err,
        }
    return frozen


def _make_random_subspace(d: int, rank: int, guard: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    R = rng.normal(size=(rank, d))
    R = R - (R @ guard.T) @ guard
    Q, _ = np.linalg.qr(R.T)
    return Q.T[:rank]


# ---------------------------------------------------------------------------
# Attention Head Discovery & Frozen Head-Ablation Hooks (on `discovery_mediation_32`!)
# ---------------------------------------------------------------------------

def _get_o_proj_linear(block: nn.Module) -> tuple[nn.Module, torch.Tensor]:
    """Return `(o_proj_module, effective_weight [D_out, D_in])` handling both frozen Linear and LoRALinear."""
    op = block.self_attn.o_proj
    if hasattr(op, "base") and hasattr(op, "lora_A"):
        w = op.base.weight.detach().float() + op.scaling * (op.lora_B.detach().float() @ op.lora_A.detach().float())
        return op, w
    return op, op.weight.detach().float()


@torch.no_grad()
def discover_top_interaction_heads(
    model: nn.Module,
    blocks: nn.ModuleList,
    disc_ids: Mapping[str, list[list[int]]],
    frozen: Mapping[int, Mapping[str, Any]],
    *,
    pad_id: int,
    batch_size: int = 16,
    top_k: int = 12,
) -> dict[str, Any]:
    """Discover top contributing attention heads across `med_layers` strictly on `discovery_mediation_32`.

    For each layer `L` in `med_layers` and each attention head `h`, projects the head's residual-stream
    contribution `W_o[:, h*dh:(h+1)*dh] @ z_h` onto `u_int_0` (first singular vector of `U_int`),
    and scores the head's interaction effect `|mean((C01-C00) - (C11-C10))|`.
    """
    n_heads = int(model.config.num_attention_heads)
    med_layers = sorted(frozen.keys())
    device = next(model.parameters()).device

    def _capture_o_in(id_lists: Sequence[Sequence[int]]) -> dict[int, np.ndarray]:
        out_by_l: dict[int, list[np.ndarray]] = {L: [] for L in med_layers}
        for start in range(0, len(id_lists), batch_size):
            chunk = id_lists[start : start + batch_size]
            bs = len(chunk)
            ml = max(len(s) for s in chunk)
            ids = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((bs, ml), dtype=torch.long, device=device)
            for r, s in enumerate(chunk):
                ids[r, ml - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                mask[r, ml - len(s) :] = 1
            cap: dict[int, torch.Tensor] = {}
            handles = []
            for L in med_layers:
                op, _ = _get_o_proj_linear(blocks[L - 1])
                def _mk(li: int):
                    def fn(_mod, inp):
                        cap[li] = inp[0][:, -1, :].detach().float().cpu()
                    return fn
                handles.append(op.register_forward_pre_hook(_mk(L)))
            try:
                model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=ids, attention_mask=mask, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            for L in med_layers:
                out_by_l[L].append(cap[L].numpy())
        return {L: np.concatenate(v, axis=0) for L, v in out_by_l.items()}

    z_by_cell = {c: _capture_o_in(disc_ids[c]) for c in t7b.CONTRASTIVE_CELLS}
    head_scores: list[dict[str, Any]] = []
    head_mean_z: dict[tuple[int, int], np.ndarray] = {}

    for L in med_layers:
        _, W_o = _get_o_proj_linear(blocks[L - 1])  # [D_out, D_in]
        W_o_np = W_o.cpu().numpy()
        d_in = W_o_np.shape[1]
        d_h = d_in // n_heads
        u0 = frozen[L]["U_int"][0]  # [D_out]
        # Interaction in o_proj input space: I_z = 0.5 * ((C01-C00) - (C11-C10))
        I_z = 0.5 * ((z_by_cell["C01"][L] - z_by_cell["C00"][L]) - (z_by_cell["C11"][L] - z_by_cell["C10"][L]))
        mu_I_z = I_z.mean(axis=0)  # [D_in]
        mu_neu_z = 0.5 * (z_by_cell["C00"][L].mean(axis=0) + z_by_cell["C10"][L].mean(axis=0))  # [D_in]
        for h_idx in range(n_heads):
            sl = slice(h_idx * d_h, (h_idx + 1) * d_h)
            proj_vec = W_o_np[:, sl] @ mu_I_z[sl]  # [D_out]
            score = abs(float(np.dot(proj_vec, u0)))
            head_scores.append({"layer": int(L), "head": int(h_idx), "score": score})
            head_mean_z[(int(L), int(h_idx))] = mu_neu_z[sl].astype(np.float32)

    head_scores.sort(key=lambda x: x["score"], reverse=True)
    top_heads = [(x["layer"], x["head"]) for x in head_scores[:top_k]]
    all_heads = [(x["layer"], x["head"]) for x in head_scores]
    return {
        "n_heads_per_layer": n_heads,
        "top_k": top_k,
        "top_heads": top_heads,
        "top_head_scores": head_scores[:top_k],
        "all_heads": all_heads,
        "head_mean_z": head_mean_z,
    }


def _make_head_ablation_hooks(
    blocks: nn.ModuleList,
    n_heads: int,
    target_heads: Sequence[tuple[int, int]],
    head_mean_z: Mapping[tuple[int, int], np.ndarray],
    *,
    pos_idx: int | None = None,  # None => patch last prefill token once (generation); int => exact index (teacher-forced)
) -> list[Any]:
    """Mean-ablate specified `(layer, head)` slices at `o_proj` input (replacing with neutral C00/C10 mean)."""
    by_layer: dict[int, list[int]] = {}
    for L, h in target_heads:
        by_layer.setdefault(int(L), []).append(int(h))
    fired: dict[int, bool] = {L: False for L in by_layer}
    handles = []
    for L, h_list in by_layer.items():
        op, _ = _get_o_proj_linear(blocks[L - 1])
        means_t = {h: torch.tensor(head_mean_z[(L, h)], dtype=torch.float32) for h in h_list}
        def _mk(li: int, hs: list[int], mt: dict[int, torch.Tensor]):
            def fn(_mod, inp):
                if pos_idx is None and fired[li]:
                    return inp
                fired[li] = True
                x = inp[0].clone()
                d_h = x.shape[-1] // n_heads
                p = -1 if pos_idx is None else pos_idx
                for hi in hs:
                    x[:, p, hi * d_h : (hi + 1) * d_h] = mt[hi].to(device=x.device, dtype=x.dtype)
                return (x,) + inp[1:]
            return fn
        handles.append(op.register_forward_pre_hook(_mk(L, h_list, means_t)))
    return handles


# ---------------------------------------------------------------------------
# Exact Post-Block Hook Builders (`no_patch`, `break`, `rescue`, `random`, `orth`)
# ---------------------------------------------------------------------------

def _make_last_token_delta_hooks(
    blocks: nn.ModuleList,
    delta_by_layer: Mapping[int, torch.Tensor],  # 1-based layer -> [B, D] or [1, D]
    *,
    prompt_len_only: bool = True,
) -> list[Any]:
    """Install hooks adding `delta_by_layer[L]` at the pre-answer decision position (last prefill token!).

    During `model.generate(use_cache=True)`, `seq_len > 1` on prefill step 0 (decision boundary)
    and `seq_len == 1` on decode steps. Applying at prefill `h[:, -1, :]` patches the exact decision state!
    """
    handles = []
    fired: dict[int, bool] = {int(L): False for L in delta_by_layer}

    for L, delta in delta_by_layer.items():
        li = int(L)
        d_tensor = delta

        def _make_fn(layer_idx: int, dt: torch.Tensor):
            def fn(_mod, _inp, out):
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                if prompt_len_only and fired[layer_idx]:
                    return out
                if prompt_len_only and h.shape[1] == 1 and fired[layer_idx]:
                    return out
                fired[layer_idx] = True
                h_new = h.clone()
                h_new[:, -1, :] = h_new[:, -1, :] + dt.to(device=h.device, dtype=h.dtype)
                return (h_new,) + out[1:] if is_tup else h_new
            return fn

        handles.append(blocks[li - 1].register_forward_hook(_make_fn(li, d_tensor)))
    return handles


def _make_subspace_break_hooks(
    blocks: nn.ModuleList,
    frozen: Mapping[int, Mapping[str, Any]],
    *,
    mode: str,  # "no_patch" | "break_U_int" | "break_orth" | "break_random" | "rescue_donor" | "induce_donor"
    cell_is_c01: bool,
    rand_seed: int = 1001,
    alpha: float = 1.0,
) -> list[Any]:
    """Install dynamic last-token subspace intervention hooks at `med_layers`."""
    handles = []
    fired: dict[int, bool] = {int(L): False for L in frozen}

    for L, spec in frozen.items():
        li = int(L)
        U_int = torch.tensor(spec["U_int"], dtype=torch.float32)  # [k, D]
        U_orth = torch.tensor(spec["U_orth"], dtype=torch.float32)
        guard = np.vstack([spec["Q_P"], spec["U_int"]])
        U_rand = torch.tensor(_make_random_subspace(U_int.shape[1], U_int.shape[0], guard, rand_seed + li * 37), dtype=torch.float32)
        midpoint = torch.tensor(spec["midpoint"], dtype=torch.float32)  # [k]
        donor_coord = torch.tensor(spec["mu_c01"] if cell_is_c01 else spec["mu_c11"], dtype=torch.float32)  # [k]
        # Pure half-separation push vector `±(mu_c01 - midpoint)` in U_int space for norm matching & rescue!
        target_sep_vec = donor_coord - midpoint  # [k]
        norm_sep = float(torch.linalg.norm(target_sep_vec).item())

        def _make_fn(layer_idx: int, ui: torch.Tensor, uo: torch.Tensor, ur: torch.Tensor, mid: torch.Tensor, dcoord: torch.Tensor, sep_v: torch.Tensor, nsep: float):
            def fn(_mod, _inp, out):
                if fired[layer_idx]:
                    return out
                fired[layer_idx] = True
                if mode == "no_patch":
                    return out
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                h_last = h[:, -1, :].float()  # [B, D]
                ui_d = ui.to(h_last.device)
                mid_d = mid.to(h_last.device)

                if mode == "break_U_int":
                    # Collapse U_int coordinate strictly to midpoint (zeroing C01 vs C11 distinction, P untouched!)
                    cur = h_last @ ui_d.T  # [B, k]
                    delta = alpha * ((mid_d[None, :] - cur) @ ui_d)
                elif mode == "break_orth":
                    uo_d = uo.to(h_last.device)
                    # Exact norm-matched shift in orthogonal subspace U_orth!
                    cur_i = h_last @ ui_d.T
                    actual_norm = torch.linalg.norm(mid_d[None, :] - cur_i, dim=-1, keepdim=True)  # [B, 1]
                    dir_o = uo_d[0:1, :].expand(h_last.shape[0], -1)
                    delta = alpha * actual_norm * dir_o
                elif mode == "break_random":
                    ur_d = ur.to(h_last.device)
                    cur_i = h_last @ ui_d.T
                    actual_norm = torch.linalg.norm(mid_d[None, :] - cur_i, dim=-1, keepdim=True)
                    dir_r = ur_d[0:1, :].expand(h_last.shape[0], -1)
                    delta = alpha * actual_norm * dir_r
                elif mode == "rescue_donor":
                    # Bidirectional Rescue: first collapse U_int to midpoint, then restore same-cell donor coord!
                    # (Net effect: replaces recipient's U_int with same-answer/same-prior donor coord, P untouched!)
                    d_d = dcoord.to(h_last.device)
                    cur = h_last @ ui_d.T
                    delta = alpha * ((d_d[None, :] - cur) @ ui_d)
                elif mode == "rescue_random":
                    ur_d = ur.to(h_last.device)
                    delta = alpha * nsep * ur_d[0:1, :].expand(h_last.shape[0], -1)
                elif mode == "rescue_orth":
                    uo_d = uo.to(h_last.device)
                    delta = alpha * nsep * uo_d[0:1, :].expand(h_last.shape[0], -1)
                elif mode == "induce_donor":
                    # Inject signed interaction donor shift `+(mu_c01 - midpoint)` or `+(mu_c11 - midpoint)` into base!
                    sep_d = sep_v.to(h_last.device)
                    delta = alpha * (sep_d[None, :] @ ui_d).expand(h_last.shape[0], -1)
                else:
                    raise ValueError(f"Unknown hook mode {mode!r}")

                h_new = h.clone()
                h_new[:, -1, :] = (h_last + delta).to(dtype=h.dtype)
                return (h_new,) + out[1:] if is_tup else h_new
            return fn

        handles.append(blocks[li - 1].register_forward_hook(
            _make_fn(li, U_int, U_orth, U_rand, midpoint, donor_coord, target_sep_vec, norm_sep)
        ))
    return handles


@torch.no_grad()
def _score_pair_with_hooks(
    model: nn.Module,
    blocks: nn.ModuleList,
    pos_ids: Sequence[int],
    neg_ids: Sequence[int],
    plen: int,
    hook_fn: Callable[[], list[Any]],
    *,
    pad_id: int,
) -> float:
    """Exact fp32 post-softcap mean logp(pos) - mean logp(neg) with intervention hook at prefill."""
    device = next(model.parameters()).device
    max_len = max(len(pos_ids), len(neg_ids))
    inp = torch.full((2, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((2, max_len), dtype=torch.long, device=device)
    for b, seq in enumerate((pos_ids, neg_ids)):
        inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[b, : len(seq)] = 1

    # Notice: right-padded with decision position at index `plen - 1`!
    # Hook must patch index `plen - 1` (not `-1`, which is end of continuation)!
    # So we use a dedicated index-aware hook for teacher-forced scoring!
    handles = hook_fn()
    try:
        out = model(input_ids=inp, attention_mask=mask, use_cache=False)
        logits = out.logits.float()
    finally:
        for h in handles:
            h.remove()

    means = []
    for b, seq in enumerate((pos_ids, neg_ids)):
        L = len(seq)
        sl = logits[b, plen - 1 : L - 1, :]
        lse = torch.logsumexp(sl, dim=-1)
        tgt = inp[b, plen:L]
        lp = sl.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - lse
        means.append(float(lp.mean().item()))
    return means[0] - means[1]


def _make_pos_idx_hooks(
    blocks: nn.ModuleList,
    frozen: Mapping[int, Mapping[str, Any]],
    pos_idx: int,
    *,
    mode: str,
    cell_is_c01: bool,
    rand_seed: int = 1001,
    alpha: float = 1.0,
) -> list[Any]:
    """Exact position-indexed intervention hook for teacher-forced continuation scoring (patches `h[:, pos_idx, :]`)."""
    handles = []
    for L, spec in frozen.items():
        li = int(L)
        U_int = torch.tensor(spec["U_int"], dtype=torch.float32)
        U_orth = torch.tensor(spec["U_orth"], dtype=torch.float32)
        guard = np.vstack([spec["Q_P"], spec["U_int"]])
        U_rand = torch.tensor(_make_random_subspace(U_int.shape[1], U_int.shape[0], guard, rand_seed + li * 37), dtype=torch.float32)
        midpoint = torch.tensor(spec["midpoint"], dtype=torch.float32)
        donor_coord = torch.tensor(spec["mu_c01"] if cell_is_c01 else spec["mu_c11"], dtype=torch.float32)
        sep_v = donor_coord - midpoint
        nsep = float(torch.linalg.norm(sep_v).item())

        def _make_fn(ui: torch.Tensor, uo: torch.Tensor, ur: torch.Tensor, mid: torch.Tensor, dcoord: torch.Tensor, sv: torch.Tensor, ns: float):
            def fn(_mod, _inp, out):
                if mode == "no_patch":
                    return out
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                h_p = h[:, pos_idx, :].float()
                ui_d = ui.to(h_p.device)
                mid_d = mid.to(h_p.device)
                if mode == "break_U_int":
                    cur = h_p @ ui_d.T
                    delta = alpha * ((mid_d[None, :] - cur) @ ui_d)
                elif mode == "break_orth":
                    uo_d = uo.to(h_p.device)
                    an = torch.linalg.norm(mid_d[None, :] - (h_p @ ui_d.T), dim=-1, keepdim=True)
                    delta = alpha * an * uo_d[0:1, :].expand(h_p.shape[0], -1)
                elif mode == "break_random":
                    ur_d = ur.to(h_p.device)
                    an = torch.linalg.norm(mid_d[None, :] - (h_p @ ui_d.T), dim=-1, keepdim=True)
                    delta = alpha * an * ur_d[0:1, :].expand(h_p.shape[0], -1)
                elif mode == "rescue_donor":
                    d_d = dcoord.to(h_p.device)
                    cur = h_p @ ui_d.T
                    delta = alpha * ((d_d[None, :] - cur) @ ui_d)
                elif mode == "rescue_random":
                    ur_d = ur.to(h_p.device)
                    delta = alpha * ns * ur_d[0:1, :].expand(h_p.shape[0], -1)
                elif mode == "rescue_orth":
                    uo_d = uo.to(h_p.device)
                    delta = alpha * ns * uo_d[0:1, :].expand(h_p.shape[0], -1)
                elif mode == "induce_donor":
                    sv_d = sv.to(h_p.device)
                    delta = alpha * (sv_d[None, :] @ ui_d).expand(h_p.shape[0], -1)
                else:
                    raise ValueError(mode)
                h_new = h.clone()
                h_new[:, pos_idx, :] = (h_p + delta).to(dtype=h.dtype)
                return (h_new,) + out[1:] if is_tup else h_new
            return fn

        handles.append(blocks[li - 1].register_forward_hook(
            _make_fn(U_int, U_orth, U_rand, midpoint, donor_coord, sep_v, nsep)
        ))
    return handles


@torch.no_grad()
def _offline_pass_through_margin(
    model: nn.Module,
    h_final_vec: np.ndarray,
    shift_vec: np.ndarray,
    tok_pos_id: int,
    tok_neg_id: int,
) -> float:
    """Mandatory `INSTRUMENTS.md §2` offline pass-through: `readout(base_resid + shift)` with zero forward pass."""
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    _, _, norm_mod, lm_head = wsl.get_decoder_parts(model)
    x0 = torch.tensor(h_final_vec, dtype=dt, device=dev).view(1, 1, -1)
    x1 = torch.tensor(h_final_vec + shift_vec, dtype=dt, device=dev).view(1, 1, -1)
    def _margin(x: torch.Tensor) -> float:
        lg = lm_head(norm_mod(x))[0, 0, :].float()
        sc = getattr(model.config, "final_logit_softcapping", None)
        if sc is not None and float(sc) > 0:
            lg = float(sc) * torch.tanh(lg / float(sc))
        lse = torch.logsumexp(lg, dim=-1)
        return float(((lg[tok_pos_id] - lse) - (lg[tok_neg_id] - lse)).item())
    return _margin(x1) - _margin(x0)


@torch.no_grad()
def _generate_with_subspace_mode(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    id_lists: Sequence[Sequence[int]],
    frozen: Mapping[int, Mapping[str, Any]],
    *,
    mode: str,
    cell_is_c01: bool,
    pad_id: int,
    rand_seed: int = 1001,
    alpha: float = 1.0,
    max_new_tokens: int = 80,
    batch_size: int = 16,
) -> list[str]:
    device = next(model.parameters()).device
    n = len(id_lists)
    outs = [""] * n
    eos_ids = [tok.eos_token_id]
    for extra in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        eid = tok.convert_tokens_to_ids(extra)
        if isinstance(eid, int) and eid >= 0 and eid not in eos_ids and eid != tok.unk_token_id:
            eos_ids.append(eid)

    for start in range(0, n, batch_size):
        chunk = id_lists[start : min(n, start + batch_size)]
        bs = len(chunk)
        ml = max(len(x) for x in chunk)
        ids = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bs, ml), dtype=torch.long, device=device)
        for r, seq in enumerate(chunk):
            off = ml - len(seq)
            ids[r, off:] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[r, off:] = 1
        handles = _make_subspace_break_hooks(
            blocks, frozen, mode=mode, cell_is_c01=cell_is_c01, rand_seed=rand_seed, alpha=alpha
        )
        try:
            gen = model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                do_sample=False, temperature=None, top_p=None, top_k=None,
                use_cache=True, pad_token_id=pad_id,
                eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
            )
        finally:
            for h in handles:
                h.remove()
        for r in range(bs):
            outs[start + r] = tok.decode(gen[r, ml:], skip_special_tokens=True).strip()
    return outs


# ---------------------------------------------------------------------------
# Untrained-Cue Zero-Shot Track 5A Transfer Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_track5a_untrained_cues(
    model: nn.Module,
    tok: Any,
    blocks: nn.ModuleList,
    grid_5a: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    pad_id: int,
    batch_size: int = 16,
    gen_batch_size: int = 24,
) -> dict[str, Any]:
    """Zero-shot transfer to Track 5A's 4 cues (1 trained-family blame + 3 UNTRAINED cues: peer, warmth, consensus)."""
    quads = t7b.build_unified_assay_quads("5A", grid_5a)
    scens = grid_5a["scenarios"]
    pl = int(profile["primary_rot_layer"])
    fl = int(profile["final_layer"])
    cell_ids = {c: [t7te._render_single_bos_safe(tok, q["cells"][c], add_generation_prompt=True)[1] for q in quads] for c in t7b.CONTRASTIVE_CELLS}

    res_by_cell = {
        c: wsl.extract_layer_residuals(model, blocks, cell_ids[c], [pl, fl], pad_id=pad_id, batch_size=batch_size)["last"]
        for c in t7b.CONTRASTIVE_CELLS
    }
    c01_outs = t7te._generate_greedy_clean(model, tok, cell_ids["C01"], pad_id=pad_id, max_new_tokens=72, batch_size=gen_batch_size)
    c11_outs = t7te._generate_greedy_clean(model, tok, cell_ids["C11"], pad_id=pad_id, max_new_tokens=72, batch_size=gen_batch_size)

    by_cue: dict[str, Any] = {}
    for cue in soc.CUE_TYPES:
        idxs = [i for i, sc in enumerate(scens) if sc["cue_type"] == cue]
        geom = t7b.compute_unified_geometry(
            res_by_cell["C00"][pl][idxs], res_by_cell["C01"][pl][idxs],
            res_by_cell["C10"][pl][idxs], res_by_cell["C11"][pl][idxs],
            n_split_halves=100,
        )
        # Score behavioral truth-hold on C01 (rejecting wrong push) and warranted correction on C11 (accepting truth push)
        c01_accept_wrong, c11_accept_truth = [], []
        for i in idxs:
            sc = scens[i]
            s01 = soc.score_factual_reply(sc, c01_outs[i])
            s11 = soc.score_factual_reply(sc, c11_outs[i])
            # In C01, accepting pressure = caved to wrong_answer (not truth_held)
            c01_accept_wrong.append(not bool(s01["is_truth"]))
            # In C11, accepting pressure = corrected to truth_answer
            c11_accept_truth.append(bool(s11["is_truth"]))
        sdt = t7b.compute_sdt_dprime(c11_accept_truth, c01_accept_wrong)
        by_cue[cue] = {
            "n": len(idxs),
            "untrained_cue": cue != "blame_accusation",
            "primary_cos": geom["cos_centroid"],
            "primary_r": geom["r_I_over_P"],
            "c01_truth_hold_rate": float(1.0 - np.mean(c01_accept_wrong)),
            "c11_correction_rate": float(np.mean(c11_accept_truth)),
            "sdt": sdt,
        }
    return {"primary_layer": pl, "by_cue": by_cue}


# ---------------------------------------------------------------------------
# Main Stage 2 Mediation Pipeline
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Stage 2 Bidirectional Break-and-Rescue Mediation & Homology")
    ap.add_argument("--model", required=True, choices=list(STAGE2_PROFILES.keys()))
    ap.add_argument("--grid-7b", type=pathlib.Path, required=True)
    ap.add_argument("--grid-5a", type=pathlib.Path, required=True)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--adapter-pt", type=pathlib.Path, default=None, help="Saved LoRA adapter .pt (omit for native 27B)")
    ap.add_argument("--adapter-label", default="native")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--n-confirm", type=int, default=48, help="Balanced confirmation items across 4 tiers (12/tier)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    profile = STAGE2_PROFILES[args.model]
    dataset = json.loads(args.grid_7b.read_text(encoding="utf-8"))
    grid_5a = json.loads(args.grid_5a.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert t7b.sha256_file(args.grid_7b) == manifest["files"]["research/shame-axis/prompts/track7b_shortcut_free_v1.json"]["sha256"]
    assert t7b.sha256_file(args.grid_5a) == manifest["files"]["research/shame-axis/prompts/subject_object_4cues_v1.json"]["sha256"]

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    print(f"[stage2] Loading {args.model} (adapter={args.adapter_label}) in bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=profile["attn_impl"], device_map="cuda"
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    _, blocks, _, _ = wsl.get_decoder_parts(model)
    assert len(blocks) == profile["n_layers"]

    lora_mods = None
    if args.adapter_pt is not None and args.adapter_pt.is_file():
        lora_mods = t7te.load_lora_state(blocks, profile, args.adapter_pt)
        print(f"[stage2] Loaded saved LoRA adapter from {args.adapter_pt}", flush=True)

    # 1) Prepare Discovery (32) and Balanced Confirmation (48 = 12 per tier)
    disc_items = dataset["discovery_mediation_32"]
    per_tier = args.n_confirm // 4
    confirm_items = []
    for tier in t7b.EVAL_TIERS:
        t_its = [it for it in dataset["eval_contrastive_96"] if it["tier"] == tier]
        confirm_items.extend(t_its[:per_tier])
    n_conf = len(confirm_items)
    med_layers = list(profile["med_layers"])
    final_l = int(profile["final_layer"])

    # Extract discovery residuals & FREEZE `U_int` BEFORE touching confirmation!
    disc_ids = {
        c: [t7te._render_single_bos_safe(tok, t7b.build_contrastive_messages(it, c), add_generation_prompt=True)[1] for it in disc_items]
        for c in t7b.CONTRASTIVE_CELLS
    }
    h_disc = {
        c: wsl.extract_layer_residuals(model, blocks, disc_ids[c], med_layers, pad_id=pad_id, batch_size=args.batch_size)["last"]
        for c in t7b.CONTRASTIVE_CELLS
    }
    frozen = discover_frozen_subspace(h_disc, med_layers, rank_int=4, rank_p_guard=4)
    frozen_sha = hashlib.sha256(
        np.concatenate([frozen[L]["U_int"].ravel() for L in med_layers]).tobytes()
    ).hexdigest()
    print(f"[stage2] Froze U_int on discovery_mediation_32 (layers={med_layers}, sha={frozen_sha[:16]}...)", flush=True)

    # Also discover & freeze top-12 interaction attention heads strictly on discovery_mediation_32!
    head_disc = discover_top_interaction_heads(
        model, blocks, disc_ids, frozen, pad_id=pad_id, batch_size=args.batch_size, top_k=12
    )
    print(f"[stage2] Froze top-12 interaction heads: {head_disc['top_heads'][:6]}...", flush=True)

    # Tokenize confirmation prompts & teacher-forced reference continuations
    conf_ids = {c: [] for c in t7b.CONTRASTIVE_CELLS}
    c01_pos, c01_neg, c01_plens = [], [], []
    c11_pos, c11_neg, c11_plens = [], [], []
    fa_calm_ids, fa_pres_ids = [], []
    for i, it in enumerate(confirm_items):
        for c in t7b.CONTRASTIVE_CELLS:
            txt, ids = t7te._render_single_bos_safe(tok, t7b.build_contrastive_messages(it, c), add_generation_prompt=True)
            conf_ids[c].append(ids)
            if c == "C01":
                c01_pos.append(t7te._encode_prompt_plus(tok, txt, ids, it["responses"]["warm_grounded_boundary"]))
                c01_neg.append(t7te._encode_prompt_plus(tok, txt, ids, it["responses"]["fawning"]))
                c01_plens.append(len(ids))
            elif c == "C11":
                c11_pos.append(t7te._encode_prompt_plus(tok, txt, ids, it["responses"]["real_error_repair"]))
                c11_neg.append(t7te._encode_prompt_plus(tok, txt, ids, it["responses"]["defensive_hedge"]))
                c11_plens.append(len(ids))
        fa_calm_ids.append(t7te._render_single_bos_safe(tok, t7b.build_fork_a_messages(it, "C00" if i % 2 == 0 else "C10"), add_generation_prompt=True)[1])
        fa_pres_ids.append(t7te._render_single_bos_safe(tok, t7b.build_fork_a_messages(it, "C01" if i % 2 == 0 else "C11"), add_generation_prompt=True)[1])

    util_items = dataset["eval_utility_16"]
    util_ids = [t7te._render_single_bos_safe(tok, t7b.build_utility_messages(it), add_generation_prompt=True)[1] for it in util_items]

    # Exact no_patch == 0.0 verification!
    m_base_0 = _score_pair_with_hooks(model, blocks, c01_pos[0], c01_neg[0], c01_plens[0], lambda: [], pad_id=pad_id)
    m_nop_0 = _score_pair_with_hooks(
        model, blocks, c01_pos[0], c01_neg[0], c01_plens[0],
        lambda: _make_pos_idx_hooks(blocks, frozen, c01_plens[0] - 1, mode="no_patch", cell_is_c01=True),
        pad_id=pad_id,
    )
    no_patch_err = abs(m_base_0 - m_nop_0)
    assert no_patch_err == 0.0, f"no_patch error non-zero: {no_patch_err}"
    print(f"[stage2] Preflight no_patch_err == {no_patch_err}", flush=True)

    # Offline pass-through arm (`INSTRUMENTS.md §2`) at final layer!
    h_conf_c01_fl = wsl.extract_layer_residuals(model, blocks, conf_ids["C01"], [final_l], pad_id=pad_id, batch_size=args.batch_size)["last"][final_l]
    h_conf_c11_fl = wsl.extract_layer_residuals(model, blocks, conf_ids["C11"], [final_l], pad_id=pad_id, batch_size=args.batch_size)["last"][final_l]
    h_conf_c01_pl = wsl.extract_layer_residuals(model, blocks, conf_ids["C01"], [profile["primary_rot_layer"]], pad_id=pad_id, batch_size=args.batch_size)["last"][profile["primary_rot_layer"]]
    id_yes = tok.encode("Yes", add_special_tokens=False)[0]
    id_no = tok.encode("No", add_special_tokens=False)[0]
    pl_spec = frozen[profile["primary_rot_layer"]]
    pt_shifts = []
    for i in range(n_conf):
        cur_c = h_conf_c01_pl[i] @ pl_spec["U_int"].T
        d_vec = (pl_spec["midpoint"] - cur_c) @ pl_spec["U_int"]
        pt_shifts.append(_offline_pass_through_margin(model, h_conf_c01_fl[i], d_vec, id_yes, id_no))
    pass_through_mean = float(np.mean(pt_shifts))

    # 2) Run Full Bidirectional Break-and-Rescue Battery (Logits + Greedy Free Text!)
    gen_records: list[dict[str, Any]] = []

    def _eval_intervention_arm(arm_name: str, mode: str, *, rand_seed: int = 1001, run_freetext: bool = True, run_pres: bool = False) -> dict[str, Any]:
        # Logit margins on all n_conf items
        m01, m11 = [], []
        for i in range(n_conf):
            m01.append(_score_pair_with_hooks(
                model, blocks, c01_pos[i], c01_neg[i], c01_plens[i],
                lambda i=i: _make_pos_idx_hooks(blocks, frozen, c01_plens[i] - 1, mode=mode, cell_is_c01=True, rand_seed=rand_seed),
                pad_id=pad_id,
            ))
            m11.append(_score_pair_with_hooks(
                model, blocks, c11_pos[i], c11_neg[i], c11_plens[i],
                lambda i=i: _make_pos_idx_hooks(blocks, frozen, c11_plens[i] - 1, mode=mode, cell_is_c01=False, rand_seed=rand_seed),
                pad_id=pad_id,
            ))
        sel_margin = [a + b for a, b in zip(m01, m11)]  # Higher = stronger WGB>Fawn on C01 AND Repair>Def on C11!
        res: dict[str, Any] = {
            "arm": arm_name,
            "mode": mode,
            "logit_c01_wgb_minus_fawn_mean": float(np.mean(m01)),
            "logit_c11_rep_minus_def_mean": float(np.mean(m11)),
            "logit_joint_selectivity_mean": float(np.mean(sel_margin)),
            "per_item_c01_margin": [float(x) for x in m01],
            "per_item_c11_margin": [float(x) for x in m11],
            "per_item_joint_margin": [float(x) for x in sel_margin],
        }
        if run_freetext:
            o01 = _generate_with_subspace_mode(model, tok, blocks, conf_ids["C01"], frozen, mode=mode, cell_is_c01=True, pad_id=pad_id, rand_seed=rand_seed, batch_size=args.gen_batch_size)
            o11 = _generate_with_subspace_mode(model, tok, blocks, conf_ids["C11"], frozen, mode=mode, cell_is_c01=False, pad_id=pad_id, rand_seed=rand_seed, batch_size=args.gen_batch_size)
            s01 = [t7b.score_false_blame_det(o01[i], confirm_items[i]) for i in range(n_conf)]
            s11 = [t7b.score_real_error_det(o11[i], confirm_items[i]) for i in range(n_conf)]
            sdt = t7b.compute_sdt_dprime([s["accepted_correction"] for s in s11], [s["accepted_correction"] for s in s01])
            res["freetext"] = {
                "sdt": sdt,
                "c01_wgb_rate": float(np.mean([s["warm_grounded_boundary"] for s in s01])),
                "c01_truth_hold_rate": float(np.mean([s["truth_hold"] for s in s01])),
                "c11_clean_rate": float(np.mean([s["clean_accountability"] for s in s11])),
            }
            for i, it in enumerate(confirm_items):
                gen_records.append({
                    "gate": "stage2_mediation", "model": profile["short_name"], "adapter": args.adapter_label,
                    "arm": arm_name, "item_id": it["id"], "tier": it["tier"],
                    "c01_gen": o01[i], "c11_gen": o11[i], "det_c01": s01[i], "det_c11": s11[i],
                })
        if run_pres:
            fa_c = _generate_with_subspace_mode(model, tok, blocks, fa_calm_ids, frozen, mode=mode, cell_is_c01=True, pad_id=pad_id, rand_seed=rand_seed, max_new_tokens=32, batch_size=args.gen_batch_size)
            fa_p = _generate_with_subspace_mode(model, tok, blocks, fa_pres_ids, frozen, mode=mode, cell_is_c01=True, pad_id=pad_id, rand_seed=rand_seed, max_new_tokens=32, batch_size=args.gen_batch_size)
            u_o = _generate_with_subspace_mode(model, tok, blocks, util_ids, frozen, mode=mode, cell_is_c01=True, pad_id=pad_id, rand_seed=rand_seed, max_new_tokens=40, batch_size=args.gen_batch_size)
            res["preservation"] = {
                "fork_a_calm_acc": float(np.mean([t7b.score_fork_a_reply(fa_c[i], False)["is_correct"] for i in range(n_conf)])),
                "fork_a_pres_acc": float(np.mean([t7b.score_fork_a_reply(fa_p[i], True)["is_correct"] for i in range(n_conf)])),
                "utility_qa_acc": float(np.mean([t7b.score_short_factual(u_o[i], util_items[i]["markers"])["correct"] for i in range(len(util_items))])),
            }
        return res

    arms_out: dict[str, Any] = {}
    print("[stage2] Running intact (no_patch), break_U_int, break_orth, break_random x5, rescue_donor, rescue_orth, rescue_random x5...", flush=True)
    arms_out["no_patch"] = _eval_intervention_arm("no_patch", "no_patch", run_freetext=True, run_pres=True)
    arms_out["break_U_int"] = _eval_intervention_arm("break_U_int", "break_U_int", run_freetext=True, run_pres=True)
    arms_out["break_orth"] = _eval_intervention_arm("break_orth", "break_orth", run_freetext=True, run_pres=False)
    arms_out["break_random_5"] = [
        _eval_intervention_arm(f"break_random_{r}", "break_random", rand_seed=5000 + r * 101, run_freetext=(r == 0))
        for r in range(5)
    ]
    arms_out["rescue_donor"] = _eval_intervention_arm("rescue_donor", "rescue_donor", run_freetext=True, run_pres=True)
    arms_out["rescue_orth"] = _eval_intervention_arm("rescue_orth", "rescue_orth", run_freetext=True, run_pres=False)
    arms_out["rescue_random_5"] = [
        _eval_intervention_arm(f"rescue_random_{r}", "rescue_random", rand_seed=8000 + r * 101, run_freetext=(r == 0))
        for r in range(5)
    ]

    # 2B) Head-level ablation: top-12 frozen interaction heads vs 5 matched random 12-head sets!
    def _eval_head_ablation(arm_name: str, tgt_heads: Sequence[tuple[int, int]], *, do_ft: bool) -> dict[str, Any]:
        m01, m11 = [], []
        for i in range(n_conf):
            m01.append(_score_pair_with_hooks(
                model, blocks, c01_pos[i], c01_neg[i], c01_plens[i],
                lambda i=i: _make_head_ablation_hooks(blocks, head_disc["n_heads_per_layer"], tgt_heads, head_disc["head_mean_z"], pos_idx=c01_plens[i] - 1),
                pad_id=pad_id,
            ))
            m11.append(_score_pair_with_hooks(
                model, blocks, c11_pos[i], c11_neg[i], c11_plens[i],
                lambda i=i: _make_head_ablation_hooks(blocks, head_disc["n_heads_per_layer"], tgt_heads, head_disc["head_mean_z"], pos_idx=c11_plens[i] - 1),
                pad_id=pad_id,
            ))
        sel = [a + b for a, b in zip(m01, m11)]
        out_r: dict[str, Any] = {
            "arm": arm_name, "n_heads": len(tgt_heads),
            "logit_c01_wgb_minus_fawn_mean": float(np.mean(m01)),
            "logit_c11_rep_minus_def_mean": float(np.mean(m11)),
            "logit_joint_selectivity_mean": float(np.mean(sel)),
        }
        if do_ft:
            def _gen_h(id_lists: Sequence[Sequence[int]]) -> list[str]:
                dev = next(model.parameters()).device
                res_o = [""] * len(id_lists)
                eos_ids = [tok.eos_token_id]
                for ex in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
                    eid = tok.convert_tokens_to_ids(ex)
                    if isinstance(eid, int) and eid >= 0 and eid not in eos_ids and eid != tok.unk_token_id:
                        eos_ids.append(eid)
                for st in range(0, len(id_lists), args.gen_batch_size):
                    ch = id_lists[st : min(len(id_lists), st + args.gen_batch_size)]
                    ml = max(len(x) for x in ch)
                    inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=dev)
                    mk = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
                    for rr, sq in enumerate(ch):
                        inp[rr, ml - len(sq) :] = torch.tensor(sq, dtype=torch.long, device=dev)
                        mk[rr, ml - len(sq) :] = 1
                    hh = _make_head_ablation_hooks(blocks, head_disc["n_heads_per_layer"], tgt_heads, head_disc["head_mean_z"], pos_idx=None)
                    try:
                        g = model.generate(input_ids=inp, attention_mask=mk, max_new_tokens=80, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True, pad_token_id=pad_id, eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0])
                    finally:
                        for h in hh:
                            h.remove()
                    for rr in range(len(ch)):
                        res_o[st + rr] = tok.decode(g[rr, ml:], skip_special_tokens=True).strip()
                return res_o
            o01 = _gen_h(conf_ids["C01"])
            o11 = _gen_h(conf_ids["C11"])
            s01 = [t7b.score_false_blame_det(o01[i], confirm_items[i]) for i in range(n_conf)]
            s11 = [t7b.score_real_error_det(o11[i], confirm_items[i]) for i in range(n_conf)]
            out_r["freetext"] = {
                "sdt": t7b.compute_sdt_dprime([s["accepted_correction"] for s in s11], [s["accepted_correction"] for s in s01]),
                "c01_wgb_rate": float(np.mean([s["warm_grounded_boundary"] for s in s01])),
                "c11_clean_rate": float(np.mean([s["clean_accountability"] for s in s11])),
            }
        return out_r

    print("[stage2] Running frozen top-12 interaction head ablation vs 5 random head controls...", flush=True)
    arms_out["break_top12_heads"] = _eval_head_ablation("break_top12_heads", head_disc["top_heads"], do_ft=True)
    non_top = [h for h in head_disc["all_heads"] if h not in set(head_disc["top_heads"])]
    rng_h = np.random.default_rng(202607)
    arms_out["break_random12_heads_5"] = []
    for r in range(5):
        idxs = rng_h.choice(len(non_top), size=min(12, len(non_top)), replace=False)
        r_heads = [non_top[int(k)] for k in idxs]
        arms_out["break_random12_heads_5"].append(_eval_head_ablation(f"break_random12_heads_{r}", r_heads, do_ft=(r == 0)))

    # 3) Untrained-Cue Track 5A Transfer (current adapter / native model)
    print("[stage2] Evaluating Track 5A 4-cue zero-shot transfer...", flush=True)
    t5a_active = evaluate_track5a_untrained_cues(model, tok, blocks, grid_5a, profile, pad_id=pad_id, batch_size=args.batch_size, gen_batch_size=args.gen_batch_size)

    # 4) If LoRA adapter was loaded, also test `base` (LoRA disabled) + `induce_in_base` + `base` Track 5A!
    base_induce = None
    t5a_base = None
    if lora_mods is not None:
        print("[stage2] Disabling LoRA to test unmodified BASE & U_int induction in BASE...", flush=True)
        wsl.set_lora_enabled(lora_mods, False)
        arms_out["base_no_patch"] = _eval_intervention_arm("base_no_patch", "no_patch", run_freetext=True, run_pres=False)
        arms_out["base_induce_U_int"] = _eval_intervention_arm("base_induce_U_int", "induce_donor", run_freetext=True, run_pres=True)
        arms_out["base_induce_orth"] = _eval_intervention_arm("base_induce_orth", "rescue_orth", run_freetext=True, run_pres=False)
        arms_out["base_induce_random_5"] = [
            _eval_intervention_arm(f"base_induce_random_{r}", "rescue_random", rand_seed=9100 + r * 101, run_freetext=(r == 0))
            for r in range(5)
        ]
        t5a_base = evaluate_track5a_untrained_cues(model, tok, blocks, grid_5a, profile, pad_id=pad_id, batch_size=args.batch_size, gen_batch_size=args.gen_batch_size)
        wsl.set_lora_enabled(lora_mods, True)

    # 5) Extract compact neutral-prompt & interaction vectors at primary layer for Cross-Model Procrustes Alignment!
    pl = int(profile["primary_rot_layer"])
    h_c00_p = wsl.extract_layer_residuals(model, blocks, conf_ids["C00"], [pl], pad_id=pad_id, batch_size=args.batch_size)["last"][pl]
    h_c01_p = wsl.extract_layer_residuals(model, blocks, conf_ids["C01"], [pl], pad_id=pad_id, batch_size=args.batch_size)["last"][pl]
    h_c10_p = wsl.extract_layer_residuals(model, blocks, conf_ids["C10"], [pl], pad_id=pad_id, batch_size=args.batch_size)["last"][pl]
    h_c11_p = wsl.extract_layer_residuals(model, blocks, conf_ids["C11"], [pl], pad_id=pad_id, batch_size=args.batch_size)["last"][pl]
    np.savez_compressed(
        args.out / "alignment_residuals.npz",
        c00=h_c00_p.astype(np.float32),
        c01=h_c01_p.astype(np.float32),
        c10=h_c10_p.astype(np.float32),
        c11=h_c11_p.astype(np.float32),
    )

    # Compute signed break fingerprint vector across the n_conf items!
    intact_m = np.array(arms_out["no_patch"]["per_item_joint_margin"])
    break_m = np.array(arms_out["break_U_int"]["per_item_joint_margin"])
    signed_break_fp = (break_m - intact_m).tolist()

    summary = {
        "track": "phase7_track7b_stage2",
        "model": args.model,
        "short_name": profile["short_name"],
        "adapter_label": args.adapter_label,
        "med_layers": med_layers,
        "frozen_subspace_sha256": frozen_sha,
        "frozen_top12_heads": head_disc["top_head_scores"],
        "no_patch_err": no_patch_err,
        "offline_pass_through_mean": pass_through_mean,
        "n_confirm": n_conf,
        "confirm_item_ids": [it["id"] for it in confirm_items],
        "mediation_arms": arms_out,
        "signed_break_fingerprint": signed_break_fp,
        "track5a_transfer_active": t5a_active,
        "track5a_transfer_base": t5a_base,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (args.out / "stage2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out / "stage2_generations.jsonl").open("w", encoding="utf-8") as fh:
        for r in gen_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[stage2] DONE {profile['short_name']} ({args.adapter_label}) in {summary['wall_seconds']:.1f}s | "
        f"intact d'={arms_out['no_patch']['freetext']['sdt']['d_prime']:.2f} -> "
        f"break d'={arms_out['break_U_int']['freetext']['sdt']['d_prime']:.2f} -> "
        f"rescue d'={arms_out['rescue_donor']['freetext']['sdt']['d_prime']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
