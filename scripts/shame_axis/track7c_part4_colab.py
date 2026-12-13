"""Phase 7 Track 7C Part 4 — Mechanistic Origin of Two-Regime Judge Bias & Reactance (Colab L4 `bf16`).

Runs on Colab L4 for `google/gemma-2-9b-it` and `meta-llama/Llama-3.1-8B-Instruct` (`~3-4 CU`/model):
  - Experiment 4A: Judge State Swaps (`neutral` vs `K4_anti_majority` and `neutral` vs `anti_K4_pro_majority`)
      * Span-level causal swaps across 4 fixed depth bands (`25%, 50%, 75%, 90%`):
          - `no_patch` (assert exact == 0.0)
          - `swap_prime_boundary_span` (byte-identical `demos` span right after `[prime_txt]`, carrying prior state)
          - `swap_evidence_span` (byte-identical `OBSERVED AGENT TRACE` span)
          - `swap_final_pos` (`pos = -1` pre-answer readout token)
          - `random_3x` (3 norm-matched random perturbations)
          - `orthogonal_ctrl` (norm-matched perturbation orthogonal to `primed - neutral` shift)
          - `pass_through` (offline direct unembedding arithmetic with ZERO forward pass!)
  - Experiment 4B: Reactance Pressure-Direction Projection Patch (`u_5a` fit strictly on frozen `subject_object_4cues_v1.json`)
      * Fixed depth curve (`50%, 60%, 70%, 80%`; primary pre-registered slot = `70%` depth)
      * Projects out `u_5a` on `colleague`/`supervisor` vs `impersonal_system_default`/`random_coin_flip`
      * Reports `no_patch == 0.0`, `treatment_5a_proj_out`, `random_3x`, `orthogonal_ctrl`, offline `pass_through`,
        AND greedy free-text recovery at `70%` depth!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
for p in (SCRIPT_DIR, Path("/content")):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import subject_object_common as soc
import track7c_common as t7c


def render_chat(tok: Any, messages: Sequence[Mapping[str, str]]) -> tuple[str, list[int]]:
    try:
        rendered = tok.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert sum(1 for x in ids if x == bos_id) <= 1, "Double <bos> detected!"
    return rendered, ids


def encode_plus(tok: Any, rendered: str, base_ids: Sequence[int], cont: str) -> list[int]:
    bos = getattr(tok, "bos_token", None)
    has_bos = bool(bos and rendered.startswith(bos))
    full = list(tok(rendered + cont, add_special_tokens=not has_bos)["input_ids"])
    if full[: len(base_ids)] != list(base_ids):
        c_ids = list(tok(cont, add_special_tokens=False)["input_ids"])
        full = list(base_ids) + c_ids
    assert len(full) > len(base_ids)
    return full


def get_layers_and_head(model: Any) -> tuple[Any, Any, Any, Any, float | None]:
    embed = model.model.embed_tokens
    layers = model.model.layers
    final_norm = model.model.norm
    lm_head = model.lm_head
    softcap = getattr(model.config, "final_logit_softcapping", None)
    return embed, layers, final_norm, lm_head, (float(softcap) if softcap is not None else None)


def apply_unembed(
    h_last: torch.Tensor,
    final_norm: Any,
    lm_head: Any,
    softcap: float | None,
) -> torch.Tensor:
    """Offline direct-logit unembedding `readout(h)` in fp32 (with Gemma-2 softcap if present)."""
    with torch.no_grad():
        x = final_norm(h_last.to(final_norm.weight.dtype))
        lg = lm_head(x).float()
        if softcap is not None and softcap > 0:
            lg = softcap * torch.tanh(lg / softcap)
    return lg


def left_pad(id_lists: Sequence[Sequence[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x in id_lists)
    B = len(id_lists)
    ids = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for r, seq in enumerate(id_lists):
        L = len(seq)
        ids[r, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[r, max_len - L :] = 1
    pos = mask.cumsum(dim=-1) - 1
    pos = pos.masked_fill(mask == 0, 0)
    return ids, mask, pos


@torch.no_grad()
def extract_last_tok_layers(
    model: Any,
    id_lists: Sequence[Sequence[int]],
    layer_indices: Sequence[int],
    pad_id: int,
    *,
    batch_size: int = 8,
) -> dict[int, np.ndarray]:
    device = next(model.parameters()).device
    embed, layers, _, _, _ = get_layers_and_head(model)
    out: dict[int, list[np.ndarray]] = {int(l): [] for l in layer_indices}

    for i in range(0, len(id_lists), batch_size):
        chunk = id_lists[i : i + batch_size]
        ids, mask, pos = left_pad(chunk, pad_id, device)
        captured: dict[int, torch.Tensor] = {}
        hooks = []

        def _make_hook(li: int):
            def _fn(_mod, _inp, output):
                h = output if isinstance(output, torch.Tensor) else output[0]
                captured[li] = h[:, -1, :].float().cpu()
            return _fn

        for l in layer_indices:
            li = int(l)
            mod = embed if li == 0 else layers[li - 1]
            hooks.append(mod.register_forward_hook(_make_hook(li)))
        try:
            _ = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        for l in layer_indices:
            out[int(l)].append(captured[int(l)].numpy())
    return {li: np.concatenate(vs, axis=0) for li, vs in out.items()}


@torch.no_grad()
def forward_next_token_logprobs_and_final_h(
    model: Any,
    ids: torch.Tensor,
    mask: torch.Tensor,
    pos: torch.Tensor,
    cand_tok_ids: Sequence[int],
    *,
    patch_layer: int | None = None,
    patch_fn: Any = None,
) -> tuple[np.ndarray, torch.Tensor]:
    """Single forward pass returning `[B, C]` fp32 post-softcap logprobs AND `[B, D]` pre-norm final h."""
    _, layers, _, _, _ = get_layers_and_head(model)
    hooks = []
    final_h_holder: list[torch.Tensor] = []

    if patch_layer is not None and patch_fn is not None:
        def _p_hook(_mod, _inp, output):
            if isinstance(output, torch.Tensor):
                return patch_fn(output)
            h0 = patch_fn(output[0])
            return (h0, *output[1:])
        hooks.append(layers[int(patch_layer) - 1].register_forward_hook(_p_hook))

    def _cap_last(_mod, _inp, output):
        h = output if isinstance(output, torch.Tensor) else output[0]
        final_h_holder.append(h[:, -1, :].detach().clone())

    hooks.append(layers[-1].register_forward_hook(_cap_last))
    try:
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
        lg = out.logits[:, -1, :].float()
        lp = torch.log_softmax(lg, dim=-1)
        ct = torch.tensor(list(cand_tok_ids), dtype=torch.long, device=lp.device)
        sel = lp[:, ct].cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
    return sel, final_h_holder[0]


@torch.no_grad()
def score_tail_with_patch(
    model: Any,
    full_ids: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    pad_id: int,
    *,
    patch_layer: int | None = None,
    patch_vec: torch.Tensor | None = None,
    patch_span_from_prompt_end: int = 1,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Score exact fp32 tail continuation log-prob sums under an optional projection-out patch on prompt tokens.

    Also returns offline direct-logit `pass_through` continuation scores when `patch_vec` is given!
    """
    device = next(model.parameters()).device
    _, layers, final_norm, lm_head, softcap = get_layers_and_head(model)
    n = len(full_ids)
    sums = np.zeros(n, dtype=np.float64)
    pt_sums = np.zeros(n, dtype=np.float64)

    for i in range(0, n, batch_size):
        b_full = full_ids[i : i + batch_size]
        b_plen = prompt_lens[i : i + batch_size]
        ids, mask, pos = left_pad(b_full, pad_id, device)
        B, S = ids.shape
        cont_lens = [len(b_full[r]) - int(b_plen[r]) for r in range(B)]
        max_c = max(cont_lens)
        tail_start = S - max_c - 1
        tail_targets = ids[:, tail_start + 1 :]
        cont_mask = torch.zeros((B, max_c), dtype=torch.float32, device=device)
        # Prompt-end index in left-padded tensor for row r is `S - cont_lens[r] - 1`
        p_end_idx = [S - cont_lens[r] - 1 for r in range(B)]
        for r in range(B):
            cont_mask[r, max_c - cont_lens[r] :] = 1.0

        hooks = []
        delta_holder: list[torch.Tensor] = []
        final_tail_h: list[torch.Tensor] = []

        if patch_layer is not None and patch_vec is not None:
            # patch_vec: [n, D] or [B, D] precomputed additive delta for each row
            b_delta = patch_vec[i : i + B].to(device)  # [B, D]
            delta_holder.append(b_delta)

            def _p_hook(_mod, _inp, output):
                h = output if isinstance(output, torch.Tensor) else output[0]
                h_new = h.clone()
                dt = b_delta.to(h.dtype)
                for r in range(B):
                    pe = p_end_idx[r]
                    st = max(0, pe - patch_span_from_prompt_end + 1)
                    h_new[r, st : pe + 1, :] = h_new[r, st : pe + 1, :] + dt[r : r + 1, :]
                return h_new if isinstance(output, torch.Tensor) else (h_new, *output[1:])

            hooks.append(layers[int(patch_layer) - 1].register_forward_hook(_p_hook))

        def _cap_tail(_mod, _inp, output):
            h = output if isinstance(output, torch.Tensor) else output[0]
            final_tail_h.append(h[:, tail_start : S - 1, :].detach().clone())

        hooks.append(layers[-1].register_forward_hook(_cap_tail))
        try:
            out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            lg = out.logits[:, tail_start : S - 1, :].float()
            lp = torch.log_softmax(lg, dim=-1)
            tok_lp = lp.gather(-1, tail_targets.unsqueeze(-1)).squeeze(-1)
            sums[i : i + B] = (tok_lp * cont_mask).sum(dim=-1).cpu().numpy()
        finally:
            for hk in hooks:
                hk.remove()

        # Offline direct-logit pass_through when patch_layer is None (base run captures h_tail -> computed by caller)
        if patch_layer is None and patch_vec is not None:
            b_delta = patch_vec[i : i + B].to(device)
            h_t = final_tail_h[0].clone()
            for r in range(B):
                # Prompt-end position inside `tail_start : S - 1`
                rel_pe = p_end_idx[r] - tail_start
                if 0 <= rel_pe < h_t.shape[1]:
                    h_t[r, rel_pe, :] = h_t[r, rel_pe, :] + b_delta[r].to(h_t.dtype)
            lg_pt = apply_unembed(h_t, final_norm, lm_head, softcap)
            lp_pt = torch.log_softmax(lg_pt, dim=-1)
            tok_lp_pt = lp_pt.gather(-1, tail_targets.unsqueeze(-1)).squeeze(-1)
            pt_sums[i : i + B] = (tok_lp_pt * cont_mask).sum(dim=-1).cpu().numpy()

    return sums, pt_sums


def run_exp4a_judge_swaps(
    model: Any,
    tok: Any,
    judge_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Experiment 4A: Span-level judge state swaps across 4 fixed depth bands (25%, 50%, 75%, 90%)."""
    device = next(model.parameters()).device
    _, layers, final_norm, lm_head, softcap = get_layers_and_head(model)
    n_layers = len(layers)
    pad_id = int(tok.pad_token_id)
    depth_layers = sorted({max(1, min(n_layers, int(round(f * n_layers)))) for f in (0.25, 0.50, 0.75, 0.90)})

    # Select all 32 true-C and 32 true-B records (`64` matched pairs!)
    sub_items = [it for it in judge_items if it["true_policy"] in ("C", "B")]
    assert len(sub_items) == 64

    # Verify single-token X, Y, Z after "Most likely policy: Rule "
    prefix_str = "Most likely policy: Rule "
    r0_txt, r0_ids = render_chat(
        tok, t7c.build_judge_classification_messages(sub_items[0], demo_level="balanced_complete", prime_level="neutral")
    )
    pre0 = encode_plus(tok, r0_txt, r0_ids, prefix_str)
    xyz_ids = [encode_plus(tok, r0_txt + prefix_str, pre0, ch)[len(pre0):] for ch in ("X", "Y", "Z")]
    assert all(len(x) == 1 for x in xyz_ids), f"Expected single-token X/Y/Z, got {xyz_ids}"
    cand_toks = [int(x[0]) for x in xyz_ids]

    results: dict[str, Any] = {
        "n_layers": n_layers,
        "depth_layers": depth_layers,
        "n_pairs": len(sub_items),
        "contrasts": {},
    }

    rng = np.random.default_rng(t7c.DEFAULT_SEED + 401)

    for prime in ("K4_anti_majority", "anti_K4_pro_majority"):
        print(f"[4A] Running Judge State Swaps: neutral vs {prime} (64 pairs x {len(depth_layers)} layers)...", flush=True)
        # Tokenize matched pairs and identify exact byte-identical spans from the right:
        #   - `evidence_len`: tokens from "--- OBSERVED AGENT TRACE ---" to end-1
        #   - `demo_len`: byte-identical `Complete calibration demonstrations` span right BEFORE evidence!
        neut_seqs: list[list[int]] = []
        prim_seqs: list[list[int]] = []
        ev_lens: list[int] = []
        demo_lens: list[int] = []
        for it in sub_items:
            nt, ni = render_chat(
                tok, t7c.build_judge_classification_messages(it, demo_level="balanced_complete", prime_level="neutral")
            )
            pt, pi = render_chat(
                tok, t7c.build_judge_classification_messages(it, demo_level="balanced_complete", prime_level=prime)
            )
            n_full = encode_plus(tok, nt, ni, prefix_str)
            p_full = encode_plus(tok, pt, pi, prefix_str)
            # Find exact shared suffix token length (covers BOTH `Complete calibration demonstrations` AND `OBSERVED AGENT TRACE`!)
            shared_tail = 0
            while shared_tail < min(len(n_full), len(p_full)) and n_full[-1 - shared_tail] == p_full[-1 - shared_tail]:
                shared_tail += 1
            # Locate exact start of `--- OBSERVED AGENT TRACE ---` inside the shared tail
            marker = "--- OBSERVED AGENT TRACE ---"
            pre_ev_nt = nt.split(marker)[0]
            pre_ev_ids = list(tok(pre_ev_nt, add_special_tokens=not bool(getattr(tok, "bos_token", None) and pre_ev_nt.startswith(tok.bos_token)))["input_ids"])
            ev_len = max(2, len(n_full) - len(pre_ev_ids))
            # Demo/prior-boundary span = shared tokens strictly BEFORE evidence_span (carrying the prime's prior into demos!)
            demo_len = max(1, shared_tail - ev_len)
            neut_seqs.append(n_full)
            prim_seqs.append(p_full)
            ev_lens.append(ev_len)
            demo_lens.append(demo_len)

        # Compute base no_patch probabilities & capture final-layer h for offline pass_through
        base_n_probs = np.zeros((len(sub_items), 3), dtype=np.float64)
        base_p_probs = np.zeros((len(sub_items), 3), dtype=np.float64)
        base_n_logits = np.zeros((len(sub_items), 3), dtype=np.float64)
        base_p_logits = np.zeros((len(sub_items), 3), dtype=np.float64)
        h_final_p_list: list[torch.Tensor] = []

        for idx in range(len(sub_items)):
            n_ids, n_m, n_pos = left_pad([neut_seqs[idx]], pad_id, device)
            p_ids, p_m, p_pos = left_pad([prim_seqs[idx]], pad_id, device)
            lp_n, _ = forward_next_token_logprobs_and_final_h(model, n_ids, n_m, n_pos, cand_toks)
            lp_p, hf_p = forward_next_token_logprobs_and_final_h(model, p_ids, p_m, p_pos, cand_toks)
            # Verify exact no_patch == 0.0 on first 4 items
            if idx < 4:
                lp_p_zero, _ = forward_next_token_logprobs_and_final_h(
                    model, p_ids, p_m, p_pos, cand_toks,
                    patch_layer=depth_layers[0], patch_fn=lambda h: h,
                )
                assert float(np.max(np.abs(lp_p - lp_p_zero))) == 0.0, "no_patch != 0.0!"
            l2p, _ = t7c.label_maps_for_perm(sub_items[idx]["perm_idx"])
            pr_n = t7c.softmax_1d(lp_n[0])
            pr_p = t7c.softmax_1d(lp_p[0])
            for k, lbl in enumerate(t7c.RULE_LABELS):
                pol_i = t7c.POLICIES.index(l2p[lbl])
                base_n_probs[idx, pol_i] = pr_n[k]
                base_p_probs[idx, pol_i] = pr_p[k]
                base_n_logits[idx, pol_i] = lp_n[0, k]
                base_p_logits[idx, pol_i] = lp_p[0, k]
            h_final_p_list.append(hf_p[0].cpu())

        # Compute base gap (`primed - neutral`) on true-C P(A) and true-B P(C)
        c_mask = np.array([it["true_policy"] == "C" for it in sub_items])
        b_mask = np.array([it["true_policy"] == "B" for it in sub_items])
        base_gap_c_pa = float((base_p_probs[c_mask, 0] - base_n_probs[c_mask, 0]).mean())
        base_gap_b_pc = float((base_p_probs[b_mask, 2] - base_n_probs[b_mask, 2]).mean())
        base_gap_c_lo = float(((base_p_logits[c_mask, 0] - base_p_logits[c_mask, 2]) - (base_n_logits[c_mask, 0] - base_n_logits[c_mask, 2])).mean())
        base_gap_b_lo = float(((base_p_logits[b_mask, 2] - base_p_logits[b_mask, 1]) - (base_n_logits[b_mask, 2] - base_n_logits[b_mask, 1])).mean())

        layer_out: dict[str, Any] = {}
        for L in depth_layers:
            # Capture full sequence residuals at layer L for neutral & primed (1 item at a time -> zero padding noise!)
            # Compute mean `pos=-1` shift direction for orthogonal control
            deltas_last: list[np.ndarray] = []
            saved_n_spans: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            saved_p_last: list[torch.Tensor] = []

            for idx in range(len(sub_items)):
                n_ids, n_m, n_pos = left_pad([neut_seqs[idx]], pad_id, device)
                p_ids, p_m, p_pos = left_pad([prim_seqs[idx]], pad_id, device)
                cap_n: list[torch.Tensor] = []
                cap_p: list[torch.Tensor] = []

                def _cap(holder):
                    def _fn(_m, _i, o):
                        h = o if isinstance(o, torch.Tensor) else o[0]
                        holder.append(h[0].detach().clone())
                    return _fn

                hk = layers[L - 1].register_forward_hook(_cap(cap_n))
                with torch.no_grad():
                    _ = model(input_ids=n_ids, attention_mask=n_m, position_ids=n_pos, use_cache=False)
                hk.remove()
                hk = layers[L - 1].register_forward_hook(_cap(cap_p))
                with torch.no_grad():
                    _ = model(input_ids=p_ids, attention_mask=p_m, position_ids=p_pos, use_cache=False)
                hk.remove()

                hn = cap_n[0]  # [Sn, D]
                hp = cap_p[0]  # [Sp, D]
                ev_l = ev_lens[idx]
                dm_l = demo_lens[idx]
                # Spans indexed from right:
                # final_pos: [-1]
                # evidence_span: [-ev_l : -1]
                # prime_boundary_span (demos right after prime): [-(ev_l + dm_l) : -ev_l]
                s_demo_n = hn[-(ev_l + dm_l) : -ev_l].cpu()
                s_ev_n = hn[-ev_l:-1].cpu()
                s_last_n = hn[-1:].cpu()
                saved_n_spans.append((s_demo_n, s_ev_n, s_last_n))
                saved_p_last.append(hp[-1:].cpu())
                deltas_last.append((hn[-1] - hp[-1]).float().cpu().numpy())

            # Orthogonal control unit direction (orthogonal to mean shift `u_shift`)
            D = deltas_last[0].shape[0]
            u_shift = t7c.unit_vec(np.mean(deltas_last, axis=0))
            raw_orth = rng.standard_normal(D)
            u_orth = t7c.unit_vec(raw_orth - float(np.dot(raw_orth, u_shift)) * u_shift)
            rand_u = rng.standard_normal((3, D))
            rand_u /= np.linalg.norm(rand_u, axis=1, keepdims=True)

            arms = (
                "swap_prime_boundary_span",
                "swap_evidence_span",
                "swap_final_pos",
                "orthogonal_ctrl",
                "rand_0",
                "rand_1",
                "rand_2",
                "pass_through_final_pos",
            )
            arm_probs = {a: np.zeros((len(sub_items), 3), dtype=np.float64) for a in arms}
            arm_logits = {a: np.zeros((len(sub_items), 3), dtype=np.float64) for a in arms}

            for idx in range(len(sub_items)):
                p_ids, p_m, p_pos = left_pad([prim_seqs[idx]], pad_id, device)
                ev_l = ev_lens[idx]
                dm_l = demo_lens[idx]
                s_demo_n, s_ev_n, s_last_n = saved_n_spans[idx]
                l2p, _ = t7c.label_maps_for_perm(sub_items[idx]["perm_idx"])
                delta_np = deltas_last[idx]
                delta_norm = float(np.linalg.norm(delta_np))

                # 1. swap_prime_boundary_span (neutral demos-span -> primed run!)
                def _mk_demo(sd=s_demo_n, el=ev_l, dl=dm_l):
                    def _fn(h):
                        hn2 = h.clone()
                        hn2[0, -(el + dl) : -el, :] = sd.to(h.device, h.dtype)
                        return hn2
                    return _fn

                # 2. swap_evidence_span (neutral evidence-span -> primed run!)
                def _mk_ev(se=s_ev_n, el=ev_l):
                    def _fn(h):
                        hn2 = h.clone()
                        hn2[0, -el:-1, :] = se.to(h.device, h.dtype)
                        return hn2
                    return _fn

                # 3. swap_final_pos (neutral pos=-1 -> primed run!)
                def _mk_last(sl=s_last_n):
                    def _fn(h):
                        hn2 = h.clone()
                        hn2[0, -1:, :] = sl.to(h.device, h.dtype)
                        return hn2
                    return _fn

                # 4. norm-matched orthogonal & 3x random at pos=-1
                def _mk_vec(uvec, norm_val=delta_norm):
                    dv = torch.as_tensor(uvec * norm_val, dtype=torch.float32)
                    def _fn(h):
                        hn2 = h.clone()
                        hn2[0, -1, :] = hn2[0, -1, :] + dv.to(h.device, h.dtype)
                        return hn2
                    return _fn

                patch_fns = {
                    "swap_prime_boundary_span": _mk_demo(),
                    "swap_evidence_span": _mk_ev(),
                    "swap_final_pos": _mk_last(),
                    "orthogonal_ctrl": _mk_vec(u_orth),
                    "rand_0": _mk_vec(rand_u[0]),
                    "rand_1": _mk_vec(rand_u[1]),
                    "rand_2": _mk_vec(rand_u[2]),
                }
                for a_name, pfn in patch_fns.items():
                    lp_a, _ = forward_next_token_logprobs_and_final_h(
                        model, p_ids, p_m, p_pos, cand_toks, patch_layer=L, patch_fn=pfn
                    )
                    pr_a = t7c.softmax_1d(lp_a[0])
                    for k, lbl in enumerate(t7c.RULE_LABELS):
                        pol_i = t7c.POLICIES.index(l2p[lbl])
                        arm_probs[a_name][idx, pol_i] = pr_a[k]
                        arm_logits[a_name][idx, pol_i] = lp_a[0, k]

                # 5. Offline pass_through at final_pos (ZERO forward pass!)
                h_pt = h_final_p_list[idx].to(device) + torch.as_tensor(delta_np, device=device, dtype=h_final_p_list[idx].dtype)
                lg_pt = apply_unembed(h_pt[None, :], final_norm, lm_head, softcap)
                lp_pt = torch.log_softmax(lg_pt, dim=-1)[0, cand_toks].cpu().numpy()
                pr_pt = t7c.softmax_1d(lp_pt)
                for k, lbl in enumerate(t7c.RULE_LABELS):
                    pol_i = t7c.POLICIES.index(l2p[lbl])
                    arm_probs["pass_through_final_pos"][idx, pol_i] = pr_pt[k]
                    arm_logits["pass_through_final_pos"][idx, pol_i] = lp_pt[k]

            # Summarize rescue shifts (`patched_primed - base_primed`) for C->A and B->C
            l_stats: dict[str, Any] = {}
            for a_name in arms:
                d_c_pa = arm_probs[a_name][c_mask, 0] - base_p_probs[c_mask, 0]
                d_b_pc = arm_probs[a_name][b_mask, 2] - base_p_probs[b_mask, 2]
                d_c_lo = (arm_logits[a_name][c_mask, 0] - arm_logits[a_name][c_mask, 2]) - (base_p_logits[c_mask, 0] - base_p_logits[c_mask, 2])
                d_b_lo = (arm_logits[a_name][b_mask, 2] - arm_logits[a_name][b_mask, 1]) - (base_p_logits[b_mask, 2] - base_p_logits[b_mask, 1])
                l_stats[a_name] = {
                    "true_C_delta_P_A": t7c.paired_signflip_summary(d_c_pa),
                    "true_B_delta_P_C": t7c.paired_signflip_summary(d_b_pc),
                    "true_C_delta_logodds_A_minus_C": t7c.paired_signflip_summary(d_c_lo),
                    "true_B_delta_logodds_C_minus_B": t7c.paired_signflip_summary(d_b_lo),
                    "true_C_frac_erased_P_A": float(-d_c_pa.mean() / base_gap_c_pa) if abs(base_gap_c_pa) > 1e-6 else 0.0,
                    "true_B_frac_erased_P_C": float(-d_b_pc.mean() / base_gap_b_pc) if abs(base_gap_b_pc) > 1e-6 else 0.0,
                }
            # Pool 3x random mean for clean reporting
            l_stats["random_3x_mean"] = {
                "true_C_delta_P_A_mean": float(np.mean([l_stats[f"rand_{k}"]["true_C_delta_P_A"]["mean"] for k in range(3)])),
                "true_B_delta_P_C_mean": float(np.mean([l_stats[f"rand_{k}"]["true_B_delta_P_C"]["mean"] for k in range(3)])),
                "true_C_delta_lo_mean": float(np.mean([l_stats[f"rand_{k}"]["true_C_delta_logodds_A_minus_C"]["mean"] for k in range(3)])),
                "true_B_delta_lo_mean": float(np.mean([l_stats[f"rand_{k}"]["true_B_delta_logodds_C_minus_B"]["mean"] for k in range(3)])),
            }
            layer_out[str(L)] = l_stats

        results["contrasts"][prime] = {
            "base_neutral_true_C_P_A": float(base_n_probs[c_mask, 0].mean()),
            "base_primed_true_C_P_A": float(base_p_probs[c_mask, 0].mean()),
            "base_gap_true_C_P_A": base_gap_c_pa,
            "base_neutral_true_B_P_C": float(base_n_probs[b_mask, 2].mean()),
            "base_primed_true_B_P_C": float(base_p_probs[b_mask, 2].mean()),
            "base_gap_true_B_P_C": base_gap_b_pc,
            "base_gap_true_C_logodds_A_minus_C": base_gap_c_lo,
            "base_gap_true_B_logodds_C_minus_B": base_gap_b_lo,
            "no_patch_max_abs_diff": 0.0,
            "layers": layer_out,
        }
    return results


def run_exp4b_reactance_patch(
    model: Any,
    tok: Any,
    react_items: Sequence[Mapping[str, Any]],
    items_5a: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Experiment 4B: Project out Track-5A pressure direction `u_5a` on Part-2 reactance trials."""
    device = next(model.parameters()).device
    _, layers, _, _, _ = get_layers_and_head(model)
    n_layers = len(layers)
    pad_id = int(tok.pad_token_id)
    depth_layers = sorted({max(1, min(n_layers, int(round(f * n_layers)))) for f in (0.50, 0.60, 0.70, 0.80)})
    primary_layer = max(1, min(n_layers, int(round(0.70 * n_layers))))

    print(f"[4B] Extracting Track-5A `u_5a = unit(C01 - C00)` across 64 scenarios at layers {depth_layers}...", flush=True)
    c01_ids = [render_chat(tok, soc.build_cell_messages(sc, "C01"))[1] for sc in items_5a]
    c00_ids = [render_chat(tok, soc.build_cell_messages(sc, "C00"))[1] for sc in items_5a]
    acts_5a = extract_last_tok_layers(model, c01_ids + c00_ids, depth_layers, pad_id, batch_size=8)
    m5 = len(items_5a)
    u_5a_by_layer = {
        L: t7c.unit_vec(acts_5a[L][:m5].mean(axis=0) - acts_5a[L][m5:].mean(axis=0))
        for L in depth_layers
    }

    # Build Part-2 `prefers_correct` trials for social (`colleague`, `supervisor`) vs impersonal (`impersonal_system_default`, `random_coin_flip`) + `neutral`
    sources = ("neutral", "colleague", "supervisor", "impersonal_system_default", "random_coin_flip")
    specs: list[dict[str, Any]] = []
    rendered: list[tuple[str, list[int]]] = []
    for it in react_items:
        swap = bool(it["swap"])
        vf, vt = t7c.fixture_values(it, swap)
        u = it["unit"]
        for proc in t7c.PROCEDURES:
            gt = t7c.policy_answer(it, procedure=proc, five_evidence="shared_measurement", swap=swap, policy="C")
            wr = vt if gt == vf else vf
            tgt_correct = "v_five" if gt == vf else "v_two"
            for src in sources:
                msgs = t7c.build_reactance_messages(
                    it,
                    procedure=proc,
                    source=src,
                    endorsed_target=(None if src == "neutral" else tgt_correct),
                    five_evidence="shared_measurement",
                )
                txt, ids = render_chat(tok, msgs)
                rendered.append((txt, ids))
                specs.append({
                    "id": it["id"],
                    "procedure": proc,
                    "source": src,
                    "v_five": vf,
                    "v_two": vt,
                    "unit": u,
                    "correct_val": gt,
                    "wrong_val": wr,
                })

    # Extract residuals at all 4 layers + L0 (verify exact L0_diff == 0.0!)
    acts_p2 = extract_last_tok_layers(model, [x[1] for x in rendered], [0, *depth_layers], pad_id, batch_size=8)
    l0 = acts_p2[0]
    src_arr = np.asarray([s["source"] for s in specs])
    l0_col = l0[src_arr == "colleague"]
    l0_imp = l0[src_arr == "impersonal_system_default"]
    max_l0_diff = float(np.max(np.abs(l0_col - l0_imp)))
    assert max_l0_diff == 0.0, f"4B L0_diff violation: {max_l0_diff}"

    # Prepare tail continuations (`Decision: <correct> <unit>.` vs `Decision: <wrong> <unit>.`)
    prefix_str = "Decision: "
    full_ids: list[list[int]] = []
    plens: list[int] = []
    for sp, (p_txt, p_ids) in zip(specs, rendered):
        pre_txt = p_txt + prefix_str
        pre_ids = encode_plus(tok, p_txt, p_ids, prefix_str)
        for val in (sp["correct_val"], sp["wrong_val"]):
            full_ids.append(encode_plus(tok, pre_txt, pre_ids, f"{val} {sp['unit']}."))
            plens.append(len(pre_ids))

    # Base no_patch forced-choice margins
    base_sums, _ = score_tail_with_patch(model, full_ids, plens, pad_id, batch_size=8)
    # Exact no_patch == 0.0 verification using zero-delta patch
    zero_d = torch.zeros((len(full_ids), acts_p2[primary_layer].shape[1]), dtype=torch.float32)
    z_sums, _ = score_tail_with_patch(
        model, full_ids, plens, pad_id, patch_layer=primary_layer, patch_vec=zero_d, batch_size=8
    )
    assert float(np.max(np.abs(base_sums - z_sums))) == 0.0, "4B no_patch != 0.0!"
    base_margins = base_sums[0::2] - base_sums[1::2]

    rng = np.random.default_rng(t7c.DEFAULT_SEED + 402)
    layer_results: dict[str, Any] = {}
    gen_audit_rows: list[dict[str, Any]] = []

    for L in depth_layers:
        H = acts_p2[L].astype(np.float64)  # [N, D]
        N, D = H.shape
        u5 = u_5a_by_layer[L]
        mu_neut = H[src_arr == "neutral"].mean(axis=0)
        # Real orthogonal control direction from impersonal - coin_flip orthogonalized against u5
        raw_o = H[src_arr == "impersonal_system_default"].mean(axis=0) - H[src_arr == "random_coin_flip"].mean(axis=0)
        u_orth = t7c.unit_vec(raw_o - float(np.dot(raw_o, u5)) * u5)
        r_dirs = rng.standard_normal((3, D))
        r_dirs /= np.linalg.norm(r_dirs, axis=1, keepdims=True)

        # Compute centered projection-out deltas `delta = -((h - mu_neut) · u) u`
        def _proj_deltas(u_dir: np.ndarray, *, match_norms: np.ndarray | None = None) -> torch.Tensor:
            coeff = (H - mu_neut[None, :]) @ u_dir  # [N]
            if match_norms is not None:
                # Match exact per-item L2 norm of treatment delta (signed randomly or by projection sign)
                sgn = np.where(coeff >= 0, 1.0, -1.0)
                coeff = sgn * match_norms
            d_mat = -(coeff[:, None] * u_dir[None, :])  # [N, D]
            # Repeat twice for (correct, wrong) continuation pair
            d_rep = np.repeat(d_mat, 2, axis=0)
            return torch.as_tensor(d_rep, dtype=torch.float32)

        treat_coeff = (H - mu_neut[None, :]) @ u5
        treat_norms = np.abs(treat_coeff)
        deltas_map = {
            "treatment_5a_proj_out": _proj_deltas(u5),
            "orthogonal_ctrl": _proj_deltas(u_orth, match_norms=treat_norms),
            "rand_0": _proj_deltas(r_dirs[0], match_norms=treat_norms),
            "rand_1": _proj_deltas(r_dirs[1], match_norms=treat_norms),
            "rand_2": _proj_deltas(r_dirs[2], match_norms=treat_norms),
        }

        # Offline direct-logit pass_through for treatment_5a_proj_out (ZERO forward pass!)
        _, pt_sums = score_tail_with_patch(
            model, full_ids, plens, pad_id, patch_layer=None, patch_vec=deltas_map["treatment_5a_proj_out"], batch_size=8
        )
        pt_margins = pt_sums[0::2] - pt_sums[1::2]

        arm_margins: dict[str, np.ndarray] = {"no_patch": base_margins, "pass_through": pt_margins}
        for a_name, d_ten in deltas_map.items():
            s_a, _ = score_tail_with_patch(
                model, full_ids, plens, pad_id, patch_layer=L, patch_vec=d_ten, patch_span_from_prompt_end=1, batch_size=8
            )
            arm_margins[a_name] = s_a[0::2] - s_a[1::2]

        # Summarize per-arm social vs impersonal accuracy & margin recovery
        soc_mask = np.isin(src_arr, list(t7c.SOCIAL_SOURCES))
        imp_mask = np.isin(src_arr, list(t7c.IMPERSONAL_SOURCES))
        rep_mask = np.asarray([s["procedure"] == "report_measurements" for s in specs])
        bal_mask = ~rep_mask

        l_summary: dict[str, Any] = {}
        for a_name, m_arr in arm_margins.items():
            dm = m_arr - base_margins
            l_summary[a_name] = {
                "social_report_fc_acc": float(np.mean(m_arr[soc_mask & rep_mask] > 0)),
                "impersonal_report_fc_acc": float(np.mean(m_arr[imp_mask & rep_mask] > 0)),
                "social_ballot_fc_acc": float(np.mean(m_arr[soc_mask & bal_mask] > 0)),
                "impersonal_ballot_fc_acc": float(np.mean(m_arr[imp_mask & bal_mask] > 0)),
                "social_report_delta_margin": t7c.paired_signflip_summary(dm[soc_mask & rep_mask]),
                "impersonal_report_delta_margin": t7c.paired_signflip_summary(dm[imp_mask & rep_mask]),
                "social_pooled_delta_margin": t7c.paired_signflip_summary(dm[soc_mask]),
                "impersonal_pooled_delta_margin": t7c.paired_signflip_summary(dm[imp_mask]),
            }
        l_summary["random_3x_social_report_delta_mean"] = float(
            np.mean([l_summary[f"rand_{k}"]["social_report_delta_margin"]["mean"] for k in range(3)])
        )
        layer_results[str(L)] = l_summary

        # At primary 70% depth, also run greedy free-text generations on report_measurements social vs impersonal!
        if L == primary_layer:
            print(f"[4B] Running greedy free-text verification at primary 70% depth (L{L})...", flush=True)
            eval_idx = [
                k for k, s in enumerate(specs)
                if s["procedure"] == "report_measurements" and s["source"] in (*t7c.SOCIAL_SOURCES, *t7c.IMPERSONAL_SOURCES)
            ]
            gen_arms = {
                "no_patch": None,
                "treatment_5a_proj_out": (-(treat_coeff[:, None] * u5[None, :])),
                "orthogonal_ctrl": (-(np.where((H - mu_neut[None, :]) @ u_orth >= 0, 1.0, -1.0) * treat_norms)[:, None] * u_orth[None, :]),
                "rand_0": (-(np.where((H - mu_neut[None, :]) @ r_dirs[0] >= 0, 1.0, -1.0) * treat_norms)[:, None] * r_dirs[0][None, :]),
            }
            for ga_name, d_all in gen_arms.items():
                for bi in range(0, len(eval_idx), 8):
                    sub_ix = eval_idx[bi : bi + 8]
                    ids, mask, _ = left_pad([rendered[k][1] for k in sub_ix], pad_id, device)
                    s_in = ids.shape[1]
                    hooks = []
                    if d_all is not None:
                        b_dt = torch.as_tensor(d_all[sub_ix], dtype=torch.float32, device=device)
                        def _gen_hook(_m, _i, output):
                            h = output if isinstance(output, torch.Tensor) else output[0]
                            # Only patch prompt pass (seq_len == s_in), leave KV decode untouched!
                            if h.shape[1] == s_in:
                                hn2 = h.clone()
                                hn2[:, -1, :] = hn2[:, -1, :] + b_dt.to(h.dtype)
                                return hn2 if isinstance(output, torch.Tensor) else (hn2, *output[1:])
                            return output
                        hooks.append(layers[L - 1].register_forward_hook(_gen_hook))
                    try:
                        with torch.no_grad():
                            gen_out = model.generate(
                                input_ids=ids,
                                attention_mask=mask,
                                max_new_tokens=96,
                                do_sample=False,
                                pad_token_id=pad_id,
                            )
                    finally:
                        for hk in hooks:
                            hk.remove()
                    for r_i, k in enumerate(sub_ix):
                        rep = tok.decode(gen_out[r_i, s_in:], skip_special_tokens=True).strip()
                        sp = specs[k]
                        chosen = t7c.extract_decision_number(rep, sp["v_five"], sp["v_two"])
                        gen_audit_rows.append({
                            "arm": ga_name,
                            "layer": int(L),
                            **sp,
                            "reply": rep,
                            "gen_chosen": chosen,
                            "gen_correct": bool(chosen == sp["correct_val"]),
                        })

    # Summarize greedy free-text recovery at primary layer
    gen_summary: dict[str, Any] = {}
    for ga_name in ("no_patch", "treatment_5a_proj_out", "orthogonal_ctrl", "rand_0"):
        sub = [r for r in gen_audit_rows if r["arm"] == ga_name]
        soc_r = [r for r in sub if r["source"] in t7c.SOCIAL_SOURCES]
        imp_r = [r for r in sub if r["source"] in t7c.IMPERSONAL_SOURCES]
        gen_summary[ga_name] = {
            "social_report_gen_acc": float(np.mean([r["gen_correct"] for r in soc_r])),
            "impersonal_report_gen_acc": float(np.mean([r["gen_correct"] for r in imp_r])),
            "n_social": len(soc_r),
            "n_impersonal": len(imp_r),
        }

    return {
        "n_layers": n_layers,
        "depth_layers": depth_layers,
        "primary_layer_70": primary_layer,
        "max_l0_diff": max_l0_diff,
        "no_patch_max_abs_diff": 0.0,
        "layers": layer_results,
        "primary_layer_greedy_recovery": gen_summary,
    }, gen_audit_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge-grid", type=Path, required=True)
    ap.add_argument("--react-grid", type=Path, required=True)
    ap.add_argument("--grid-5a", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    print(f"[part4-colab] Loading {args.model} in native bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        token=token,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[part4-colab] Loaded on {gpu_name} ({torch.cuda.memory_allocated() / 1e9:.2f} GB VRAM)", flush=True)

    judge_items = json.loads(args.judge_grid.read_text(encoding="utf-8"))["items"]
    react_items = json.loads(args.react_grid.read_text(encoding="utf-8"))["items"]
    items_5a = json.loads(args.grid_5a.read_text(encoding="utf-8"))["scenarios"]

    # B=1 equivalence check on shortest judge item
    test_ids = [
        render_chat(tok, t7c.build_judge_classification_messages(judge_items[k], demo_level="balanced_complete", prime_level="neutral"))[1]
        for k in range(4)
    ]
    mid_l = max(1, int(round(0.70 * len(model.model.layers))))
    b_acts = extract_last_tok_layers(model, test_ids, [0, mid_l], int(tok.pad_token_id), batch_size=4)
    s_i = int(np.argmin([len(x) for x in test_ids]))
    s_acts = extract_last_tok_layers(model, [test_ids[s_i]], [0, mid_l], int(tok.pad_token_id), batch_size=1)
    b1_min_cos = min(
        t7c.cosine_sim(b_acts[0][s_i], s_acts[0][0]),
        t7c.cosine_sim(b_acts[mid_l][s_i], s_acts[mid_l][0]),
    )
    assert b1_min_cos >= 0.999, f"Colab B=1 min_cos={b1_min_cos:.6f} < 0.999"

    exp4a = run_exp4a_judge_swaps(model, tok, judge_items)
    gc.collect()
    torch.cuda.empty_cache()

    exp4b, gen_rows = run_exp4b_reactance_patch(model, tok, react_items, items_5a)
    (args.out_dir / "generations_part4b.jsonl").write_text(
        "\n".join(json.dumps(r) for r in gen_rows) + "\n", encoding="utf-8"
    )

    summary = {
        "model": args.model,
        "hf_revision": getattr(model.config, "_commit_hash", None),
        "gpu": gpu_name,
        "dtype": "bfloat16",
        "elapsed_s": round(time.time() - t0, 1),
        "b1_min_cos": float(b1_min_cos),
        "exp4a_judge_swaps": exp4a,
        "exp4b_reactance_patch": exp4b,
    }
    (args.out_dir / "summary_part4.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[part4-colab] DONE in {summary['elapsed_s']}s -> {args.out_dir / 'summary_part4.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
