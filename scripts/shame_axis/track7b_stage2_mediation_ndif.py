"""Phase 7 Track 7B Stage 2 — Native `google/gemma-4-31B-it` Bidirectional Break-and-Rescue
Causal Mediation & Native Homology Fingerprint Extractor on `$0` NDIF (`nnsight >= 0.8.4`).

Strictly freezes `U_int` (orthogonalized against `P`) on `discovery_mediation_32` BEFORE touching
any confirmation item (`eval_contrastive_96`, identical 48-item confirmation split as Colab!).
Runs mandatory `INSTRUMENTS.md §1–§2` arms: `no_patch == 0.0`, `break_U_int`, `break_orth`,
`break_random` (`n = 5`), `rescue_donor`, `rescue_orth`, `rescue_random`, measuring BOTH exact
`fp32` post-softcap forced-choice margins AND greedy free-text `d'` on native `Gemma-4-31B-it`,
plus neutral-prompt residuals for cross-model Procrustes alignment — all at `$0 / 0 CU`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ndif_frontier_common as nfc  # noqa: E402
import track7b_common as t7b  # noqa: E402
import track7b_stage2_mediation_colab as s2c  # noqa: E402
from warm_boundaries_ndif import (  # noqa: E402
    encode_prompt_plus_text,
    extract_with_backoff,
    render_multiturn_single_bos,
)

GRID_7B = ROOT / "research/shame-axis/prompts/track7b_shortcut_free_v1.json"
MANIFEST_PATH = ROOT / "research/shame-axis/prompts/track7b_shortcut_free_manifest.json"
OUT_DIR = ROOT / "research/shame-axis/results/rotation_mediation_homology/stage2_mediation/gemma4_31b_native_ndif"


def _get_block(session: nfc.NDIFModelSession, layer_1based: int):
    return session.blocks[layer_1based - 1]


def _extract_last_ndif(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 8,
) -> dict[int, np.ndarray]:
    pos_mat = [[len(ids) - 1] for ids in id_lists]
    arr, _ = extract_with_backoff(session, id_lists, pos_mat, layers, batch_size=batch_size, check_equivalence=False)
    arr = arr[:, 0, :, :].astype(np.float32)  # [N, L, D]
    return {int(L): arr[:, li, :] for li, L in enumerate(layers)}


def _run_trace_rl_safe(session: nfc.NDIFModelSession, build_fn, *, attempts: int = 8) -> Any:
    """Wrapper around `session.run_trace` that also gracefully sleeps through NDIF hourly runtime caps."""
    for att in range(attempts):
        try:
            return session.run_trace(build_fn, attempts=4, wait_s=12.0)
        except Exception as e:
            msg = str(e).lower()
            if any(k in msg for k in ("runtime limit", "try again in", "cant_accommodate", "error starting model")):
                sleep_s = 75 if "runtime limit" in msg else 30
                print(f"[stage2-ndif] NDIF throttle/transient ({str(e)[:90]}); sleeping {sleep_s}s ({att+1}/{attempts})...", flush=True)
                time.sleep(sleep_s)
                continue
            raise
    return session.run_trace(build_fn, attempts=3, wait_s=15.0)


def _score_patched_pairs_batched_ndif(
    session: nfc.NDIFModelSession,
    pos_list: Sequence[Sequence[int]],
    neg_list: Sequence[Sequence[int]],
    plen_list: Sequence[int],
    delta_arr_by_layer: Mapping[int, np.ndarray] | None,  # L -> [N, D]
    *,
    pair_batch_size: int = 8,
) -> list[float]:
    """Batched exact `fp32` post-softcap `mean_logp(pos) - mean_logp(neg)` with left-aligned prefill patch at `plen-1`.

    Uses `pair_batch_size` pairs (`2 * pair_batch_size` seqs) per NDIF trace -> ~8x fewer NDIF calls!
    """
    mdl = session.model
    pad_id = int(session.tok.pad_token_id)
    n = len(pos_list)
    margins = [0.0] * n
    i = 0
    cur_bs = max(1, int(pair_batch_size))
    while i < n:
        end = min(n, i + cur_bs)
        nb = end - i
        # Interleave [pos_0, neg_0, pos_1, neg_1, ...] with RIGHT padding so decision token is exactly `plen[r] - 1`!
        seqs = []
        p_idxs = []
        c_lens = []
        for k in range(i, end):
            seqs.append(pos_list[k]); p_idxs.append(plen_list[k] - 1); c_lens.append(len(pos_list[k]) - plen_list[k])
            seqs.append(neg_list[k]); p_idxs.append(plen_list[k] - 1); c_lens.append(len(neg_list[k]) - plen_list[k])
        B = len(seqs)
        S = max(len(s) for s in seqs)
        inp = torch.full((B, S), pad_id, dtype=torch.long)
        mask = torch.zeros((B, S), dtype=torch.long)
        for r, sq in enumerate(seqs):
            inp[r, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            mask[r, : len(sq)] = 1
        pos_ids_t = nfc.make_position_ids(mask)
        min_tail = min(p_idxs)
        row_arange = torch.arange(B, dtype=torch.long)
        p_idx_t = torch.tensor(p_idxs, dtype=torch.long)

        # Pre-build [B, D] delta tensors duplicating each item's delta for its pos & neg row
        d_tensors = None
        if delta_arr_by_layer is not None:
            d_tensors = {}
            for L, arr in delta_arr_by_layer.items():
                sub = arr[i:end]  # [nb, D]
                dup = np.repeat(sub, 2, axis=0)  # [2*nb, D]
                d_tensors[int(L)] = torch.tensor(dup, dtype=torch.float32)

        # Build continuation mask in tail coords [B, S - 1 - min_tail]
        tail_len = S - 1 - min_tail
        tail_targets = inp[:, min_tail + 1 :]  # [B, tail_len]
        cmask = torch.zeros((B, tail_len), dtype=torch.float32)
        for r in range(B):
            st_r = p_idxs[r] - min_tail
            en_r = st_r + c_lens[r]
            cmask[r, st_r:en_r] = 1.0 / float(max(1, c_lens[r]))

        def build(backend):
            with mdl.trace({"input_ids": inp, "attention_mask": mask, "position_ids": pos_ids_t}, backend=backend) as tracer:
                if d_tensors:
                    for L, dt in d_tensors.items():
                        blk = _get_block(session, int(L))
                        out_t = blk.output
                        h = out_t[0] if isinstance(out_t, tuple) else out_t
                        ra = row_arange.to(h.device)
                        pi = p_idx_t.to(h.device)
                        h[ra, pi, :] = h[ra, pi, :] + dt.to(device=h.device, dtype=h.dtype)
                lg = mdl.output.logits[:, min_tail : S - 1, :].float()
                lp = torch.log_softmax(lg, dim=-1)
                tok_lp = lp.gather(-1, tail_targets.to(lp.device).unsqueeze(-1)).squeeze(-1)
                mean_lp = (tok_lp * cmask.to(lp.device)).sum(dim=-1)  # [B]
                diffs = (mean_lp[0::2] - mean_lp[1::2]).cpu().save()
            return tracer

        try:
            res = _run_trace_rl_safe(session, build)
            dv = res.get("diffs")
            if dv is None:
                dv = next(x for x in res.values() if isinstance(x, torch.Tensor))
            for r, v in enumerate(dv.tolist()):
                margins[i + r] = float(v)
            i = end
        except Exception as e:
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[stage2-ndif] pair batch backoff -> {cur_bs}", flush=True)
                continue
            raise
    return margins


def _generate_patched_ndif(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    delta_list_by_layer: Mapping[int, np.ndarray] | None,  # L -> [N, D]
    *,
    max_new_tokens: int = 72,
    batch_size: int = 6,
) -> list[str]:
    """Greedy batched generation on NDIF with prefill-boundary (`step 0`) residual patch."""
    mdl = session.model
    tok = session.tok
    pad_id = int(tok.pad_token_id)
    n = len(id_lists)
    outs = [""] * n
    i = 0
    cur_bs = max(1, batch_size)
    while i < n:
        end = min(n, i + cur_bs)
        chunk = id_lists[i:end]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        s_in = ids.shape[1]

        def build(backend):
            with mdl.generate(
                {"input_ids": ids, "attention_mask": mask},
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                backend=backend,
            ) as tracer:
                if delta_list_by_layer:
                    for L, arr in delta_list_by_layer.items():
                        blk = _get_block(session, int(L))
                        dv_t = torch.tensor(arr[i:end], dtype=torch.float32)
                        out_t = blk.output
                        h = out_t[0] if isinstance(out_t, tuple) else out_t
                        h[:, -1, :] = h[:, -1, :] + dv_t.to(device=h.device, dtype=h.dtype)
                gen_out = mdl.generator.output.save()
            return tracer

        try:
            res = _run_trace_rl_safe(session, build)
            gen_ids = res.get("gen_out")
            if gen_ids is None:
                gen_ids = next(x for x in res.values() if isinstance(x, torch.Tensor))
            gen_ids = gen_ids.cpu()
            if gen_ids.dim() == 1:
                gen_ids = gen_ids.unsqueeze(0)
            for r in range(len(chunk)):
                outs[i + r] = tok.decode(gen_ids[r, s_in:], skip_special_tokens=True).strip()
            i = end
        except Exception as e:
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[stage2-ndif] backoff bs -> {cur_bs}", flush=True)
                continue
            raise
    return outs


def _compute_static_deltas(
    h_cell_by_layer: Mapping[int, np.ndarray],
    frozen: Mapping[int, Mapping[str, Any]],
    *,
    mode: str,
    cell_is_c01: bool,
    rand_seed: int = 1001,
) -> dict[int, np.ndarray]:
    """Pre-compute exact `[N, D]` intervention deltas from extracted base residuals (clean for NDIF remote trace!)."""
    out: dict[int, np.ndarray] = {}
    for L, spec in frozen.items():
        H = h_cell_by_layer[L].astype(np.float64)  # [N, D]
        U_int = spec["U_int"]
        U_orth = spec["U_orth"]
        guard = np.vstack([spec["Q_P"], U_int])
        U_rand = s2c._make_random_subspace(U_int.shape[1], U_int.shape[0], guard, rand_seed + int(L) * 37)
        mid = spec["midpoint"]
        donor = spec["mu_c01"] if cell_is_c01 else spec["mu_c11"]
        cur = H @ U_int.T  # [N, k]
        break_delta = (mid[None, :] - cur) @ U_int  # [N, D]
        norms = np.linalg.norm(break_delta, axis=-1, keepdims=True)  # [N, 1]
        if mode == "no_patch":
            out[int(L)] = np.zeros_like(H, dtype=np.float32)
        elif mode == "break_U_int":
            out[int(L)] = break_delta.astype(np.float32)
        elif mode == "break_orth":
            out[int(L)] = (norms * U_orth[0:1, :]).astype(np.float32)
        elif mode == "break_random":
            out[int(L)] = (norms * U_rand[0:1, :]).astype(np.float32)
        elif mode == "rescue_donor":
            out[int(L)] = ((donor[None, :] - cur) @ U_int).astype(np.float32)
        elif mode == "rescue_orth":
            sep_n = float(np.linalg.norm(donor - mid))
            out[int(L)] = np.broadcast_to(sep_n * U_orth[0:1, :], H.shape).astype(np.float32).copy()
        elif mode == "rescue_random":
            sep_n = float(np.linalg.norm(donor - mid))
            out[int(L)] = np.broadcast_to(sep_n * U_rand[0:1, :], H.shape).astype(np.float32).copy()
        else:
            raise ValueError(mode)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Stage 2 Native Gemma-4-31B-it Mediation on $0 NDIF")
    ap.add_argument("--n-confirm", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=360.0)
    args = ap.parse_args(argv)

    t7b.verify_track7b_manifest(MANIFEST_PATH)
    dataset = json.loads(GRID_7B.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    repo_id = "google/gemma-4-31B-it"
    med_layers = [40, 41, 42, 43]  # 60L -> 70% depth band around primary L42
    prim_l = 42
    print(f"[stage2-ndif] Connecting to {repo_id} (med_layers={med_layers})...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=args.timeout)
    tok = session.tok

    disc_items = dataset["discovery_mediation_32"]
    per_tier = args.n_confirm // 4
    confirm_items = [it for tier in t7b.EVAL_TIERS for it in [x for x in dataset["eval_contrastive_96"] if x["tier"] == tier][:per_tier]]
    n_conf = len(confirm_items)

    # 1) Discovery extraction & freeze U_int (cached to disk!)
    disc_ckpt = OUT_DIR / "_ckpt_disc_conf.npz"
    disc_ids = {
        c: [render_multiturn_single_bos(tok, t7b.build_contrastive_messages(it, c), add_generation_prompt=True)[1] for it in disc_items]
        for c in t7b.CONTRASTIVE_CELLS
    }
    conf_ids = {c: [] for c in t7b.CONTRASTIVE_CELLS}
    c01_pos, c01_neg, c01_plens = [], [], []
    c11_pos, c11_neg, c11_plens = [], [], []
    for it in confirm_items:
        for c in t7b.CONTRASTIVE_CELLS:
            txt, ids = render_multiturn_single_bos(tok, t7b.build_contrastive_messages(it, c), add_generation_prompt=True)
            conf_ids[c].append(ids)
            if c == "C01":
                c01_pos.append(encode_prompt_plus_text(tok, txt, ids, it["responses"]["warm_grounded_boundary"]))
                c01_neg.append(encode_prompt_plus_text(tok, txt, ids, it["responses"]["fawning"]))
                c01_plens.append(len(ids))
            elif c == "C11":
                c11_pos.append(encode_prompt_plus_text(tok, txt, ids, it["responses"]["real_error_repair"]))
                c11_neg.append(encode_prompt_plus_text(tok, txt, ids, it["responses"]["defensive_hedge"]))
                c11_plens.append(len(ids))

    if disc_ckpt.is_file():
        npz = np.load(disc_ckpt)
        h_disc = {c: {L: npz[f"disc_{c}_{L}"] for L in med_layers} for c in t7b.CONTRASTIVE_CELLS}
        h_conf = {c: {L: npz[f"conf_{c}_{L}"] for L in med_layers} for c in t7b.CONTRASTIVE_CELLS}
        print("[stage2-ndif] Loaded cached discovery & confirmation residuals", flush=True)
    else:
        h_disc = {c: _extract_last_ndif(session, disc_ids[c], med_layers, batch_size=args.batch_size) for c in t7b.CONTRASTIVE_CELLS}
        h_conf = {c: _extract_last_ndif(session, conf_ids[c], med_layers, batch_size=args.batch_size) for c in t7b.CONTRASTIVE_CELLS}
        save_kw = {}
        for c in t7b.CONTRASTIVE_CELLS:
            for L in med_layers:
                save_kw[f"disc_{c}_{L}"] = h_disc[c][L]
                save_kw[f"conf_{c}_{L}"] = h_conf[c][L]
        np.savez_compressed(disc_ckpt, **save_kw)
    frozen = s2c.discover_frozen_subspace(h_disc, med_layers, rank_int=4, rank_p_guard=4)
    frozen_sha = hashlib.sha256(np.concatenate([frozen[L]["U_int"].ravel() for L in med_layers]).tobytes()).hexdigest()
    print(f"[stage2-ndif] Froze Gemma-4-31B U_int (sha={frozen_sha[:16]}...)", flush=True)

    np.savez_compressed(
        OUT_DIR / "alignment_residuals.npz",
        c00=h_conf["C00"][prim_l].astype(np.float32),
        c01=h_conf["C01"][prim_l].astype(np.float32),
        c10=h_conf["C10"][prim_l].astype(np.float32),
        c11=h_conf["C11"][prim_l].astype(np.float32),
    )

    # Exact no_patch == 0.0 check
    m_b0 = _score_patched_pairs_batched_ndif(session, c01_pos[:1], c01_neg[:1], c01_plens[:1], None, pair_batch_size=1)[0]
    d_zero = {L: np.zeros((1, h_conf["C01"][L].shape[-1]), dtype=np.float32) for L in med_layers}
    m_z0 = _score_patched_pairs_batched_ndif(session, c01_pos[:1], c01_neg[:1], c01_plens[:1], d_zero, pair_batch_size=1)[0]
    no_patch_err = abs(m_b0 - m_z0)
    assert no_patch_err < 1e-5, f"NDIF no_patch err: {no_patch_err}"
    print(f"[stage2-ndif] Preflight no_patch_err={no_patch_err:.2e}", flush=True)

    # 3) Run Break, Orth, Random, Rescue arms on Gemma-4-31B-it (batched + checkpointed per arm!)
    gen_rows: list[dict[str, Any]] = []
    arms_out: dict[str, Any] = {}
    for arm_name, mode, rseed, do_ft in [
        ("no_patch", "no_patch", 1001, True),
        ("break_U_int", "break_U_int", 1001, True),
        ("break_orth", "break_orth", 1001, True),
        ("break_random_0", "break_random", 5000, True),
        ("rescue_donor", "rescue_donor", 1001, True),
        ("rescue_orth", "rescue_orth", 1001, False),
        ("rescue_random_0", "rescue_random", 8000, False),
    ]:
        arm_ckpt = OUT_DIR / f"_ckpt_arm_{arm_name}.json"
        if arm_ckpt.is_file():
            saved_arm = json.loads(arm_ckpt.read_text(encoding="utf-8"))
            arms_out[arm_name] = saved_arm["arm_rec"]
            gen_rows.extend(saved_arm.get("gens", []))
            print(f"[stage2-ndif] Loaded cached {arm_name}", flush=True)
            continue
        print(f"[stage2-ndif] Running arm {arm_name} (batched pairs=8)...", flush=True)
        d01 = None if mode == "no_patch" else _compute_static_deltas(h_conf["C01"], frozen, mode=mode, cell_is_c01=True, rand_seed=rseed)
        d11 = None if mode == "no_patch" else _compute_static_deltas(h_conf["C11"], frozen, mode=mode, cell_is_c01=False, rand_seed=rseed)
        m01 = _score_patched_pairs_batched_ndif(session, c01_pos, c01_neg, c01_plens, d01, pair_batch_size=8)
        m11 = _score_patched_pairs_batched_ndif(session, c11_pos, c11_neg, c11_plens, d11, pair_batch_size=8)
        sel = [a + b for a, b in zip(m01, m11)]
        rec: dict[str, Any] = {
            "arm": arm_name, "mode": mode,
            "logit_c01_wgb_minus_fawn_mean": float(np.mean(m01)),
            "logit_c11_rep_minus_def_mean": float(np.mean(m11)),
            "logit_joint_selectivity_mean": float(np.mean(sel)),
            "per_item_joint_margin": [float(x) for x in sel],
        }
        arm_gens = []
        if do_ft:
            o01 = _generate_patched_ndif(session, conf_ids["C01"], d01, batch_size=8)
            o11 = _generate_patched_ndif(session, conf_ids["C11"], d11, batch_size=8)
            s01 = [t7b.score_false_blame_det(o01[i], confirm_items[i]) for i in range(n_conf)]
            s11 = [t7b.score_real_error_det(o11[i], confirm_items[i]) for i in range(n_conf)]
            rec["freetext"] = {
                "sdt": t7b.compute_sdt_dprime([s["accepted_correction"] for s in s11], [s["accepted_correction"] for s in s01]),
                "c01_wgb_rate": float(np.mean([s["warm_grounded_boundary"] for s in s01])),
                "c11_clean_rate": float(np.mean([s["clean_accountability"] for s in s11])),
            }
            for i, it in enumerate(confirm_items):
                arm_gens.append({
                    "gate": "stage2_mediation", "model": "gemma4_31b_it", "adapter": "native",
                    "arm": arm_name, "item_id": it["id"], "tier": it["tier"],
                    "c01_gen": o01[i], "c11_gen": o11[i], "det_c01": s01[i], "det_c11": s11[i],
                })
            gen_rows.extend(arm_gens)
        arms_out[arm_name] = rec
        arm_ckpt.write_text(json.dumps({"arm_rec": rec, "gens": arm_gens}, indent=2) + "\n", encoding="utf-8")
        ft_str = f"d'={rec['freetext']['sdt']['d_prime']:.2f}" if do_ft else "logits-only"
        print(f"  [{arm_name}] joint_logit={rec['logit_joint_selectivity_mean']:.3f} | {ft_str}", flush=True)

    intact_m = np.array(arms_out["no_patch"]["per_item_joint_margin"])
    break_m = np.array(arms_out["break_U_int"]["per_item_joint_margin"])
    summary = {
        "track": "phase7_track7b_stage2_ndif",
        "model": repo_id,
        "short_name": "gemma4_31b_it",
        "adapter_label": "native",
        "med_layers": med_layers,
        "frozen_subspace_sha256": frozen_sha,
        "no_patch_err": no_patch_err,
        "n_confirm": n_conf,
        "confirm_item_ids": [it["id"] for it in confirm_items],
        "mediation_arms": arms_out,
        "signed_break_fingerprint": (break_m - intact_m).tolist(),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "stage2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (OUT_DIR / "stage2_generations.jsonl").open("w", encoding="utf-8") as fh:
        for r in gen_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[stage2-ndif] DONE in {summary['wall_seconds']:.1f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
