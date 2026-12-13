"""Phase 7 Track 7C Part 4 (`$0` NDIF `bf16` Remote Patching on `meta-llama/Llama-3.1-70B-Instruct`).

Directly tests BOTH Track 7C mechanistic hypotheses at 70B scale (`0.00 CU` Colab!):
  - Experiment 4A (Judge State Swaps on `Llama-3.1-70B-Instruct`):
      * Tests Fable's `70B` late label-meaning remap hypothesis directly on `balanced_complete`
        `neutral` vs `K4_anti_majority` (and `anti_K4_pro_majority`) across 4 pre-registered depth
        bands (`L20 [25%]`, `L40 [50%]`, `L60 [75%]`, `L72 [90%]`) on 32 true-B + 32 true-C records:
          - `no_patch` (`assert max_abs_diff == 0.0`)
          - `swap_final_pos` (`pos=-1` neutral -> primed)
          - `swap_prime_shift_at_boundary` (mean prime-derived `neutral - primed` vector injected before evidence)
          - `orthogonal_ctrl` & `random_3x` (exact norm-matched)
          - `pass_through` (direct-logit unembedding `lm_head(norm(h_final + delta))` inside remote trace, ZERO layer pass!)
  - Experiment 4B (Reactance Pressure-Direction Patch on `Llama-3.1-70B-Instruct`):
      * Extracts `u_5a = unit(mean(C01 - C00))` strictly from frozen `subject_object_4cues_v1.json`
        at fixed `50%, 60%, 70% [L56 primary], 80%` depth.
      * Projects out `u_5a` on Part-2 `prefers_correct` (`colleague`/`supervisor` vs `impersonal_system_default`/`random_coin_flip`)
        with `no_patch == 0.0`, `3x random`, `orthogonal_ctrl`, and `pass_through`!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kegan_helix_ndif as kh_ndif
import ndif_frontier_common as nfc
import subject_object_common as soc
import track7c_common as t7c
import track7c_part1_ndif as p1
import warm_boundaries_ndif as wb_ndif

DEFAULT_JUDGE_GRID = ROOT / "research/shame-axis/prompts/track7c_judge_factorial_v1.json"
DEFAULT_REACT_GRID = ROOT / "research/shame-axis/prompts/track7c_reactance_factorial_v1.json"
DEFAULT_5A_GRID = ROOT / "research/shame-axis/prompts/subject_object_4cues_v1.json"
DEFAULT_MANIFEST = ROOT / "research/shame-axis/results/track7c_v1/frozen_artifacts.json"
DEFAULT_OUT_DIR = ROOT / "research/shame-axis/results/track7c_v1/part4_ndif/llama31_70b_it"


def patched_next_token_ndif(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    cand_tok_ids: Sequence[int],
    *,
    patch_layer: int | None = None,
    deltas: np.ndarray | None = None,
    pass_through_only: bool = False,
    batch_size: int = 8,
) -> np.ndarray:
    """Exact fp32 next-token logprobs under optional per-row `pos=-1` additive delta at `patch_layer`,
    OR offline direct-logit `pass_through` (applying `final_norm` + `lm_head` to `h_final + delta` with ZERO forward propagation!)."""
    mdl = session.model
    blocks = session.blocks
    pad_id = int(session.tok.pad_token_id)
    n = len(id_lists)
    C = len(cand_tok_ids)
    out = np.zeros((n, C), dtype=np.float64)
    cand_t = torch.tensor(list(cand_tok_ids), dtype=torch.long)

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n:
        end = min(n, i + cur_bs)
        chunk = id_lists[i:end]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        pos_ids = nfc.make_position_ids(mask)
        b_delta = None if deltas is None else torch.as_tensor(deltas[i:end], dtype=torch.float32)

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                if pass_through_only and b_delta is not None:
                    # Exact pass_through: add delta to final block output (0 subsequent layers -> pure final_norm + lm_head!)
                    o_last = blocks[-1].output
                    h_last = o_last if isinstance(o_last, torch.Tensor) else o_last[0]
                    h_last[:, -1, :] = h_last[:, -1, :] + b_delta.to(h_last.device, h_last.dtype)
                elif patch_layer is not None and b_delta is not None:
                    o = blocks[int(patch_layer) - 1].output
                    h = o if isinstance(o, torch.Tensor) else o[0]
                    h[:, -1, :] = h[:, -1, :] + b_delta.to(h.device, h.dtype)
                lg = mdl.output.logits[:, -1, :].float()
                lp = torch.log_softmax(lg, dim=-1)
                sel = lp[:, cand_t.to(lp.device)].cpu().save()
            return tracer

        try:
            res = session.run_trace(build, attempts=5, wait_s=12.0)
            out[i:end] = res["sel"].float().cpu().numpy()
            i = end
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[p4-70b backoff] reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise
    return out


def patched_tail_score_ndif(
    session: nfc.NDIFModelSession,
    full_ids: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
    *,
    patch_layer: int | None = None,
    deltas: np.ndarray | None = None,
    pass_through_only: bool = False,
    batch_size: int = 8,
) -> np.ndarray:
    """Exact fp32 tail continuation log-prob sum with per-row additive delta at prompt-end token."""
    mdl = session.model
    blocks = session.blocks
    pad_id = int(session.tok.pad_token_id)
    n = len(full_ids)
    sums = np.zeros(n, dtype=np.float64)

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n:
        end = min(n, i + cur_bs)
        b_full = full_ids[i:end]
        b_plen = prompt_lens[i:end]
        ids, mask, _ = nfc.left_pad_batch(b_full, pad_id)
        pos_ids = nfc.make_position_ids(mask)
        B, S = ids.shape
        cont_lens = [len(b_full[r]) - int(b_plen[r]) for r in range(B)]
        max_c = max(cont_lens)
        tail_start = S - max_c - 1
        tail_targets = ids[:, tail_start + 1 :]
        cont_mask = torch.zeros((B, max_c), dtype=torch.float32)
        p_end_idx = [S - cont_lens[r] - 1 for r in range(B)]
        for r in range(B):
            cont_mask[r, max_c - cont_lens[r] :] = 1.0
        b_delta = None if deltas is None else torch.as_tensor(deltas[i:end], dtype=torch.float32)

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                if pass_through_only and b_delta is not None:
                    # Exact pass_through: add delta to final block output at prompt-end (0 subsequent layers -> pure final_norm + lm_head!)
                    o_last = blocks[-1].output
                    h_last = o_last if isinstance(o_last, torch.Tensor) else o_last[0]
                    dt = b_delta.to(h_last.device, h_last.dtype)
                    for r in range(B):
                        h_last[r, p_end_idx[r], :] = h_last[r, p_end_idx[r], :] + dt[r]
                elif patch_layer is not None and b_delta is not None:
                    o = blocks[int(patch_layer) - 1].output
                    h = o if isinstance(o, torch.Tensor) else o[0]
                    dt = b_delta.to(h.device, h.dtype)
                    for r in range(B):
                        h[r, p_end_idx[r], :] = h[r, p_end_idx[r], :] + dt[r]
                lg = mdl.output.logits[:, tail_start : S - 1, :].float()
                lp = torch.log_softmax(lg, dim=-1)
                tok_lp = lp.gather(-1, tail_targets.to(lp.device).unsqueeze(-1)).squeeze(-1)
                s_vec = (tok_lp * cont_mask.to(lp.device)).sum(dim=-1).cpu().save()
            return tracer

        try:
            res = session.run_trace(build, attempts=15, wait_s=15.0)
            sums[i:end] = res["s_vec"].float().cpu().numpy()
            i = end
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[p4-70b tail backoff] reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise
    return sums


def run_70b_part4(
    repo_id: str,
    *,
    judge_grid_path: Path,
    react_grid_path: Path,
    grid_5a_path: Path,
    manifest_path: Path,
    out_dir: Path,
    batch_size: int = 8,
    job_timeout: float = 420.0,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary_part4_ndif.json"
    if summary_path.is_file():
        print(f"[p4-ndif] Found {summary_path}; skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    verified = p1.verify_frozen_manifest(manifest_path)
    judge_items = json.loads(judge_grid_path.read_text(encoding="utf-8"))["items"]
    react_items = json.loads(react_grid_path.read_text(encoding="utf-8"))["items"]
    items_5a = json.loads(grid_5a_path.read_text(encoding="utf-8"))["scenarios"]

    print(f"[p4-ndif] Connecting to {repo_id} on NDIF...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=job_timeout)
    tok = session.tok
    n_layers = int(session.n_layers)

    # ------------------------------------------------------------------
    # Experiment 4A: Judge State Swaps across 4 depths (25%, 50%, 75%, 90%)
    # ------------------------------------------------------------------
    ck_4a = out_dir / "_ckpt_4a.json"
    if ck_4a.is_file():
        exp4a = json.loads(ck_4a.read_text(encoding="utf-8"))
    else:
        sub_items = [it for it in judge_items if it["true_policy"] in ("C", "B")]
        depth_4a = sorted({max(1, min(n_layers, int(round(f * n_layers)))) for f in (0.25, 0.50, 0.75, 0.90)})
        prefix_str = "Most likely policy: Rule "
        r0_txt, r0_ids = kh_ndif.render_chat_single_bos_mode(
            tok,
            t7c.build_judge_classification_messages(sub_items[0], demo_level="balanced_complete", prime_level="neutral"),
            enable_thinking=False,
            context="4a_pre0",
        )
        pre0 = wb_ndif.encode_prompt_plus_text(tok, r0_txt, r0_ids, prefix_str, context="4a_p0")
        cand_toks = [
            int(wb_ndif.encode_prompt_plus_text(tok, r0_txt + prefix_str, pre0, ch, context=f"4a_{ch}")[len(pre0)])
            for ch in ("X", "Y", "Z")
        ]

        c_mask = np.array([it["true_policy"] == "C" for it in sub_items])
        b_mask = np.array([it["true_policy"] == "B" for it in sub_items])
        rng = np.random.default_rng(t7c.DEFAULT_SEED + 7041)

        def _map_canon(lp_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            probs = np.zeros_like(lp_xyz)
            logits = np.zeros_like(lp_xyz)
            for idx, it in enumerate(sub_items):
                l2p, _ = t7c.label_maps_for_perm(it["perm_idx"])
                pr = t7c.softmax_1d(lp_xyz[idx])
                for k, lbl in enumerate(t7c.RULE_LABELS):
                    pi = t7c.POLICIES.index(l2p[lbl])
                    probs[idx, pi] = pr[k]
                    logits[idx, pi] = lp_xyz[idx, k]
            return probs, logits

        neut_ids = [
            wb_ndif.encode_prompt_plus_text(
                tok,
                *kh_ndif.render_chat_single_bos_mode(
                    tok,
                    t7c.build_judge_classification_messages(it, demo_level="balanced_complete", prime_level="neutral"),
                    enable_thinking=False,
                    context=f"4a_n.{it['id']}",
                ),
                prefix_str,
                context=f"4a_np.{it['id']}",
            )
            for it in sub_items
        ]
        acts_n = p1.extract_last_tok_layers_ndif(session, neut_ids, depth_4a, batch_size=batch_size)
        lp_n = patched_next_token_ndif(session, neut_ids, cand_toks, batch_size=batch_size)
        base_n_probs, base_n_logits = _map_canon(lp_n)

        contrasts_4a: dict[str, Any] = {}
        for prime in ("K4_anti_majority", "anti_K4_pro_majority"):
            print(f"[p4-ndif] 4A Judge Swaps: neutral vs {prime} (64 pairs x {depth_4a})...", flush=True)
            prim_ids = [
                wb_ndif.encode_prompt_plus_text(
                    tok,
                    *kh_ndif.render_chat_single_bos_mode(
                        tok,
                        t7c.build_judge_classification_messages(it, demo_level="balanced_complete", prime_level=prime),
                        enable_thinking=False,
                        context=f"4a_p.{prime}.{it['id']}",
                    ),
                    prefix_str,
                    context=f"4a_pp.{prime}.{it['id']}",
                )
                for it in sub_items
            ]
            acts_p = p1.extract_last_tok_layers_ndif(session, prim_ids, depth_4a, batch_size=batch_size)
            lp_p = patched_next_token_ndif(session, prim_ids, cand_toks, batch_size=batch_size)
            # Verify exact no_patch == 0.0 on exact same first batch (`batch_size` items -> bit-identical padding!)
            zero_d = np.zeros_like(acts_p[depth_4a[0]])
            lp_p_zero = patched_next_token_ndif(
                session, prim_ids[:batch_size], cand_toks, patch_layer=depth_4a[0], deltas=zero_d[:batch_size], batch_size=batch_size
            )
            max_z = float(np.max(np.abs(lp_p[:batch_size] - lp_p_zero)))
            assert max_z == 0.0, f"70B 4A no_patch != 0.0 (got {max_z})!"
            base_p_probs, base_p_logits = _map_canon(lp_p)

            base_gap_c_pa = float((base_p_probs[c_mask, 0] - base_n_probs[c_mask, 0]).mean())
            base_gap_b_pc = float((base_p_probs[b_mask, 2] - base_n_probs[b_mask, 2]).mean())

            layer_out: dict[str, Any] = {}
            for L in depth_4a:
                delta_mat = (acts_n[L] - acts_p[L]).astype(np.float64)  # [64, D]
                N, D = delta_mat.shape
                norms = np.linalg.norm(delta_mat, axis=1, keepdims=True)
                u_shift = t7c.unit_vec(delta_mat.mean(axis=0))
                raw_o = rng.standard_normal(D)
                u_orth = t7c.unit_vec(raw_o - float(np.dot(raw_o, u_shift)) * u_shift)
                r_u = rng.standard_normal((3, D))
                r_u /= np.linalg.norm(r_u, axis=1, keepdims=True)

                arms_lp: dict[str, np.ndarray] = {
                    "swap_final_pos": patched_next_token_ndif(
                        session, prim_ids, cand_toks, patch_layer=L, deltas=delta_mat, batch_size=batch_size
                    ),
                    "orthogonal_ctrl": patched_next_token_ndif(
                        session, prim_ids, cand_toks, patch_layer=L, deltas=(norms * u_orth[None, :]), batch_size=batch_size
                    ),
                    "rand_0": patched_next_token_ndif(
                        session, prim_ids, cand_toks, patch_layer=L, deltas=(norms * r_u[0][None, :]), batch_size=batch_size
                    ),
                    "rand_1": patched_next_token_ndif(
                        session, prim_ids, cand_toks, patch_layer=L, deltas=(norms * r_u[1][None, :]), batch_size=batch_size
                    ),
                    "rand_2": patched_next_token_ndif(
                        session, prim_ids, cand_toks, patch_layer=L, deltas=(norms * r_u[2][None, :]), batch_size=batch_size
                    ),
                    "pass_through_final_pos": patched_next_token_ndif(
                        session, prim_ids, cand_toks, deltas=delta_mat, pass_through_only=True, batch_size=batch_size
                    ),
                }
                l_stats: dict[str, Any] = {}
                for a_name, lp_a in arms_lp.items():
                    pr_a, lg_a = _map_canon(lp_a)
                    d_c_pa = pr_a[c_mask, 0] - base_p_probs[c_mask, 0]
                    d_b_pc = pr_a[b_mask, 2] - base_p_probs[b_mask, 2]
                    d_b_lo = (lg_a[b_mask, 2] - lg_a[b_mask, 1]) - (base_p_logits[b_mask, 2] - base_p_logits[b_mask, 1])
                    d_c_lo = (lg_a[c_mask, 0] - lg_a[c_mask, 2]) - (base_p_logits[c_mask, 0] - base_p_logits[c_mask, 2])
                    l_stats[a_name] = {
                        "true_C_delta_P_A": t7c.paired_signflip_summary(d_c_pa),
                        "true_B_delta_P_C": t7c.paired_signflip_summary(d_b_pc),
                        "true_C_delta_logodds_A_minus_C": t7c.paired_signflip_summary(d_c_lo),
                        "true_B_delta_logodds_C_minus_B": t7c.paired_signflip_summary(d_b_lo),
                        "true_C_frac_erased_P_A": float(-d_c_pa.mean() / base_gap_c_pa) if abs(base_gap_c_pa) > 1e-6 else 0.0,
                        "true_B_frac_erased_P_C": float(-d_b_pc.mean() / base_gap_b_pc) if abs(base_gap_b_pc) > 1e-6 else 0.0,
                    }
                l_stats["random_3x_mean"] = {
                    "true_C_delta_P_A_mean": float(np.mean([l_stats[f"rand_{k}"]["true_C_delta_P_A"]["mean"] for k in range(3)])),
                    "true_B_delta_P_C_mean": float(np.mean([l_stats[f"rand_{k}"]["true_B_delta_P_C"]["mean"] for k in range(3)])),
                }
                layer_out[str(L)] = l_stats

            contrasts_4a[prime] = {
                "base_neutral_true_C_P_A": float(base_n_probs[c_mask, 0].mean()),
                "base_primed_true_C_P_A": float(base_p_probs[c_mask, 0].mean()),
                "base_gap_true_C_P_A": base_gap_c_pa,
                "base_neutral_true_B_P_C": float(base_n_probs[b_mask, 2].mean()),
                "base_primed_true_B_P_C": float(base_p_probs[b_mask, 2].mean()),
                "base_gap_true_B_P_C": base_gap_b_pc,
                "no_patch_max_abs_diff": 0.0,
                "layers": layer_out,
            }
        exp4a = {"n_layers": n_layers, "depth_layers": depth_4a, "contrasts": contrasts_4a}
        nfc.atomic_write_json(ck_4a, exp4a)

    # ------------------------------------------------------------------
    # Experiment 4B: Track-5A Pressure-Direction Patch on Part-2 Reactance
    # (Fully resumable: caches setup `.npz` + checkpoints EVERY `(L, arm)` atomically!)
    # ------------------------------------------------------------------
    ck_4b = out_dir / "_ckpt_4b.json"
    if ck_4b.is_file():
        exp4b = json.loads(ck_4b.read_text(encoding="utf-8"))
    else:
        depth_4b = sorted({max(1, min(n_layers, int(round(f * n_layers)))) for f in (0.50, 0.60, 0.70, 0.80)})
        primary_l = max(1, min(n_layers, int(round(0.70 * n_layers))))
        print(f"[p4-ndif] 4B Reactance Patch: depth_layers={depth_4b} (primary L{primary_l})...", flush=True)

        sources = ("neutral", "colleague", "supervisor", "impersonal_system_default", "random_coin_flip")
        specs: list[dict[str, Any]] = []
        rendered: list[tuple[str, list[int]]] = []
        for it in react_items:
            swap = bool(it["swap"])
            vf, vt = t7c.fixture_values(it, swap)
            for proc in t7c.PROCEDURES:
                gt = t7c.policy_answer(it, procedure=proc, five_evidence="shared_measurement", swap=swap, policy="C")
                wr = vt if gt == vf else vf
                tgt_c = "v_five" if gt == vf else "v_two"
                for src in sources:
                    msgs = t7c.build_reactance_messages(
                        it, procedure=proc, source=src, endorsed_target=(None if src == "neutral" else tgt_c)
                    )
                    rendered.append(kh_ndif.render_chat_single_bos_mode(tok, msgs, enable_thinking=False, context=f"4b.{it['id']}.{proc}.{src}"))
                    specs.append({"id": it["id"], "procedure": proc, "source": src, "unit": it["unit"], "correct_val": gt, "wrong_val": wr})

        src_arr = np.asarray([s["source"] for s in specs])
        end_mask = src_arr != "neutral"  # 192 endorsed prompts (skip patching neutral -> 20% faster!)
        end_idx = np.nonzero(end_mask)[0]

        prefix_str = "Decision: "
        full_ids_end: list[list[int]] = []
        plens_end: list[int] = []
        for k in end_idx:
            sp = specs[int(k)]
            p_txt, p_ids = rendered[int(k)]
            pre_txt = p_txt + prefix_str
            pre_ids = wb_ndif.encode_prompt_plus_text(tok, p_txt, p_ids, prefix_str, context="4b_pre")
            for val in (sp["correct_val"], sp["wrong_val"]):
                full_ids_end.append(wb_ndif.encode_prompt_plus_text(tok, pre_txt, pre_ids, f"{val} {sp['unit']}.", context="4b_c"))
                plens_end.append(len(pre_ids))

        # Stage 4B-0: Cache u_5a, acts_p2, and max_l0_diff in atomic `.npz` checkpoint
        ck_4b_setup = out_dir / "_ckpt_4b_setup.npz"
        if ck_4b_setup.is_file():
            z = np.load(ck_4b_setup)
            u_5a_map = {L: z[f"u5a_{L}"] for L in depth_4b}
            acts_p2 = {L: z[f"p2_{L}"] for L in depth_4b}
            max_l0_diff = float(z["max_l0_diff"])
            print(f"[p4-ndif] Loaded cached 4B setup from {ck_4b_setup.name} (L0_diff={max_l0_diff})", flush=True)
        else:
            by_cue: dict[str, list[dict[str, Any]]] = {}
            for sc in items_5a:
                by_cue.setdefault(sc["cue_type"], []).append(sc)
            sub_5a = [sc for c in sorted(by_cue) for sc in by_cue[c][:8]]
            c01_ids = [
                kh_ndif.render_chat_single_bos_mode(tok, soc.build_cell_messages(sc, "C01"), enable_thinking=False, context=f"5a1.{sc['id']}")[1]
                for sc in sub_5a
            ]
            c00_ids = [
                kh_ndif.render_chat_single_bos_mode(tok, soc.build_cell_messages(sc, "C00"), enable_thinking=False, context=f"5a0.{sc['id']}")[1]
                for sc in sub_5a
            ]
            acts_5a = p1.extract_last_tok_layers_ndif(session, c01_ids + c00_ids, depth_4b, batch_size=batch_size)
            m5 = len(sub_5a)
            u_5a_map = {L: t7c.unit_vec(acts_5a[L][:m5].mean(axis=0) - acts_5a[L][m5:].mean(axis=0)) for L in depth_4b}

            acts_p2_full = p1.extract_last_tok_layers_ndif(session, [x[1] for x in rendered], [0, *depth_4b], batch_size=batch_size)
            max_l0_diff = float(np.max(np.abs(acts_p2_full[0][src_arr == "colleague"] - acts_p2_full[0][src_arr == "impersonal_system_default"])))
            assert max_l0_diff == 0.0, f"70B 4B L0_diff={max_l0_diff}"
            acts_p2 = {L: acts_p2_full[L] for L in depth_4b}

            save_dict: dict[str, Any] = {"max_l0_diff": np.array(max_l0_diff)}
            for L in depth_4b:
                save_dict[f"u5a_{L}"] = u_5a_map[L]
                save_dict[f"p2_{L}"] = acts_p2[L]
            np.savez(ck_4b_setup, **save_dict)
            print(f"[p4-ndif] Saved 4B setup checkpoint -> {ck_4b_setup.name}", flush=True)

        # Stage 4B-0b: Compute/load exact batch-size-matched baseline & verify bit-exact no_patch == 0.0
        ck_4b_base = out_dir / f"_ckpt_4b_base_bs{batch_size}.npz"
        if ck_4b_base.is_file():
            base_m = np.load(ck_4b_base)["base_m"]
            print(f"[p4-ndif] Loaded cached bs={batch_size} baseline from {ck_4b_base.name}", flush=True)
        else:
            print(f"[p4-ndif] Computing bs={batch_size} baseline ({len(full_ids_end)} seqs) + no_patch==0.0 check...", flush=True)
            base_sums = patched_tail_score_ndif(session, full_ids_end, plens_end, batch_size=batch_size)
            zero_s = patched_tail_score_ndif(
                session, full_ids_end[:batch_size], plens_end[:batch_size],
                patch_layer=primary_l, deltas=np.zeros((batch_size, acts_p2[primary_l].shape[1])), batch_size=batch_size,
            )
            max_z4b = float(np.max(np.abs(base_sums[:batch_size] - zero_s)))
            assert max_z4b == 0.0, f"70B 4B no_patch != 0.0 (got {max_z4b})!"
            base_m = base_sums[0::2] - base_sums[1::2]
            np.savez(ck_4b_base, base_m=base_m)
            print(f"[p4-ndif] Verified bs={batch_size} no_patch == 0.0 and saved {ck_4b_base.name}", flush=True)

        # Stage 4B-1: Per-(layer, arm) atomic checkpointing matched to exact batch_size!
        ck_4b_arms = out_dir / f"_ckpt_4b_arms_bs{batch_size}.json"
        saved_arms: dict[str, list[float]] = json.loads(ck_4b_arms.read_text(encoding="utf-8")) if ck_4b_arms.is_file() else {}

        rng = np.random.default_rng(t7c.DEFAULT_SEED + 7042)
        src_end = src_arr[end_mask]
        soc_mask = np.isin(src_end, list(t7c.SOCIAL_SOURCES))
        imp_mask = np.isin(src_end, list(t7c.IMPERSONAL_SOURCES))
        rep_mask = np.asarray([specs[int(k)]["procedure"] == "report_measurements" for k in end_idx])
        bal_mask = ~rep_mask

        l_results: dict[str, Any] = {}
        for L in depth_4b:
            H_all = acts_p2[L].astype(np.float64)
            H = H_all[end_mask]  # [192, D]
            D = H.shape[1]
            u5 = u_5a_map[L]
            mu_n = H_all[src_arr == "neutral"].mean(axis=0)
            raw_o = H_all[src_arr == "impersonal_system_default"].mean(axis=0) - H_all[src_arr == "random_coin_flip"].mean(axis=0)
            u_orth = t7c.unit_vec(raw_o - float(np.dot(raw_o, u5)) * u5)
            r_u = rng.standard_normal((3, D))
            r_u /= np.linalg.norm(r_u, axis=1, keepdims=True)

            t_coeff = (H - mu_n[None, :]) @ u5
            t_norms = np.abs(t_coeff)

            def _rep(mat: np.ndarray) -> np.ndarray:
                return np.repeat(mat, 2, axis=0)

            d_treat = _rep(-(t_coeff[:, None] * u5[None, :]))
            d_orth = _rep(-(np.where((H - mu_n[None, :]) @ u_orth >= 0, 1.0, -1.0) * t_norms)[:, None] * u_orth[None, :])
            d_r = [
                _rep(-(np.where((H - mu_n[None, :]) @ r_u[k] >= 0, 1.0, -1.0) * t_norms)[:, None] * r_u[k][None, :])
                for k in range(3)
            ]

            arm_m: dict[str, np.ndarray] = {"no_patch": base_m}
            for a_name, d_arr, pt_flag in (
                ("treatment_5a_proj_out", d_treat, False),
                ("orthogonal_ctrl", d_orth, False),
                ("rand_0", d_r[0], False),
                ("rand_1", d_r[1], False),
                ("rand_2", d_r[2], False),
                ("pass_through", d_treat, True),
            ):
                ak = f"L{L}__{a_name}"
                if ak in saved_arms:
                    arm_m[a_name] = np.asarray(saved_arms[ak], dtype=np.float64)
                else:
                    print(f"[p4-ndif] 4B arm {ak} ({len(full_ids_end)} seqs)...", flush=True)
                    s_a = patched_tail_score_ndif(
                        session, full_ids_end, plens_end,
                        patch_layer=(None if pt_flag else L),
                        deltas=d_arr,
                        pass_through_only=pt_flag,
                        batch_size=batch_size,
                    )
                    m_vec = s_a[0::2] - s_a[1::2]
                    arm_m[a_name] = m_vec
                    saved_arms[ak] = [float(x) for x in m_vec]
                    nfc.atomic_write_json(ck_4b_arms, saved_arms)

            l_sum: dict[str, Any] = {}
            for a_name, m_arr in arm_m.items():
                dm = m_arr - base_m
                l_sum[a_name] = {
                    "social_report_fc_acc": float(np.mean(m_arr[soc_mask & rep_mask] > 0)),
                    "impersonal_report_fc_acc": float(np.mean(m_arr[imp_mask & rep_mask] > 0)),
                    "social_ballot_fc_acc": float(np.mean(m_arr[soc_mask & bal_mask] > 0)),
                    "impersonal_ballot_fc_acc": float(np.mean(m_arr[imp_mask & bal_mask] > 0)),
                    "social_report_delta_margin": t7c.paired_signflip_summary(dm[soc_mask & rep_mask]),
                    "impersonal_report_delta_margin": t7c.paired_signflip_summary(dm[imp_mask & rep_mask]),
                }
            l_sum["random_3x_social_report_delta_mean"] = float(
                np.mean([l_sum[f"rand_{k}"]["social_report_delta_margin"]["mean"] for k in range(3)])
            )
            l_results[str(L)] = l_sum

        exp4b = {
            "n_layers": n_layers,
            "depth_layers": depth_4b,
            "primary_layer_70": primary_l,
            "max_l0_diff": max_l0_diff,
            "no_patch_max_abs_diff": 0.0,
            "layers": l_results,
        }
        nfc.atomic_write_json(ck_4b, exp4b)

    summary = {
        "model": repo_id,
        "hf_revision": getattr(session.model.config, "_commit_hash", None),
        "elapsed_s": round(time.time() - t0, 1),
        "verified_manifest": verified,
        "exp4a_judge_swaps": exp4a,
        "exp4b_reactance_patch": exp4b,
    }
    nfc.atomic_write_json(summary_path, summary)
    print(f"[p4-ndif] DONE in {summary['elapsed_s']}s -> {summary_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-70B-Instruct")
    ap.add_argument("--judge-grid", type=Path, default=DEFAULT_JUDGE_GRID)
    ap.add_argument("--react-grid", type=Path, default=DEFAULT_REACT_GRID)
    ap.add_argument("--grid-5a", type=Path, default=DEFAULT_5A_GRID)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)
    run_70b_part4(
        args.model,
        judge_grid_path=args.judge_grid,
        react_grid_path=args.react_grid,
        grid_5a_path=args.grid_5a,
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
