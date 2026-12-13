"""Phase 7 Track 7C Part 1 — Factorial Judge Blindness & Universal Evidence-First Debiasing (`$0` NDIF `bf16`).

Runs via `/home/mykola/bombadil-labs/model-research/.venv312` (`nnsight >= 0.8.4`).
Evaluates:
  - Stage 0: Frozen SHA-256 verification, §6 coder calibration, single-<bos>, `L0_diff == 0.0`,
             and shortest-item `B=1` padding equivalence (`min_cos >= 0.999`).
  - Stage 1: Full `2 x 4` Factorial (`Demo x Prime`) `fp32` post-softcap forced-choice `[P(A), P(B), P(C)]`
             on ALL `96` fresh records (`768` prompts/model) + Independent Fresh Behavioral Predictions
             (`fresh_ballot` AND `fresh_report`, ZERO policy labels in prompt) on all `96` balanced + `48` skewed.
  - Stage 2: `D5_label_perm_avg` — `fp32` forced-choice averaged across ALL `6` `(Rule X, Rule Y, Rule Z)`
             permutations on `stratified_48` x (`4` balanced primes + `2` skewed active primes).
  - Stage 3: Full-text greedy verdicts (`max_new_tokens = 512`, ZERO 128-token truncation!) saved verbatim to
             JSONL across:
               * `D0_direct` (`96` x `4` balanced primes + `48` x `4` skewed primes)
               * `D3_evidence_first_deterministic` (`96` x `4` balanced primes + `48` x `2` skewed active primes)
               * `D1_prob_first` (`48` x `4` balanced primes)
               * `D2_generic_delib` (`48` x `4` balanced primes)
               * `D4_predictive_match` (`48` x `4` balanced primes x `2` fresh tasks)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kegan_helix_ndif as kh_ndif
import kegan_judge_ndif as kj_ndif
import ndif_frontier_common as nfc
import track7c_common as t7c
import warm_boundaries_ndif as wb_ndif

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/track7c_judge_factorial_v1.json"
DEFAULT_MANIFEST = ROOT / "research/shame-axis/results/track7c_v1/frozen_artifacts.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/track7c_v1/part1_ndif"

MODEL_SHORT: dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "llama31_8b_it",
    "google/gemma-2-9b-it": "gemma2_9b_it",
    "google/gemma-4-31B-it": "gemma4_31b_it",
    "Qwen/Qwen3-32B": "qwen3_32b",
    "Qwen/Qwen3-14B": "qwen3_14b",
    "Qwen/Qwen3-8B": "qwen3_8b",
    "meta-llama/Llama-3.1-70B-Instruct": "llama31_70b_it",
    "Qwen/Qwen2.5-72B-Instruct": "qwen25_72b_it",
}


def verify_frozen_manifest(manifest_path: Path) -> dict[str, str]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified: dict[str, str] = {}
    for rel, exp in data.get("artifacts", {}).items():
        act = t7c.sha256_file(ROOT / rel)
        assert act == exp, f"SHA-256 mismatch on {rel}: expected {exp}, got {act}"
        verified[rel] = act
    return verified


def extract_last_tok_layers_ndif(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 8,
) -> dict[int, np.ndarray]:
    """Extract last-token residuals at specified layers (`0` = embedding output, `L >= 1` = block `L-1`)."""
    mdl = session.model
    blocks = session.blocks
    embed = session.embed
    pad_id = int(session.tok.pad_token_id)
    n = len(id_lists)
    out: dict[int, list[np.ndarray]] = {int(l): [] for l in layers}

    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n:
        end = min(n, i + cur_bs)
        chunk = id_lists[i:end]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        pos_ids = nfc.make_position_ids(mask)

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                saved_layers = []
                for l in layers:
                    li = int(l)
                    if li == 0:
                        o = embed.output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                    else:
                        o = blocks[li - 1].output
                        h = o if isinstance(o, torch.Tensor) else o[0]
                    saved_layers.append(h[:, -1, :].float().cpu())
                stacked = torch.stack(saved_layers, dim=1).save()  # [B, K, D]
            return tracer

        try:
            res = session.run_trace(build, attempts=5, wait_s=10.0)
            arr_all = res["stacked"].float().cpu().numpy()
            if arr_all.ndim == 2:
                arr_all = arr_all[None, :, :]
            for k_idx, l in enumerate(layers):
                out[int(l)].append(arr_all[:, k_idx, :])
            i = end
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"[p1 resid backoff] reducing batch_size -> {cur_bs}", flush=True)
                continue
            raise

    return {li: np.concatenate(chunks, axis=0) for li, chunks in out.items()}


def check_preflight_invariants(
    session: nfc.NDIFModelSession,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify exact `L0_diff == 0.0` across framing primes and shortest-item `B=1 min_cos >= 0.999`."""
    tok = session.tok
    mid_layer = max(1, int(round(0.70 * session.n_layers)))
    sample_ids: list[list[int]] = []
    for k in range(4):
        it = items[k]
        for prime in ("neutral", "K4_anti_majority"):
            msgs = t7c.build_judge_classification_messages(
                it, demo_level="balanced_complete", prime_level=prime, protocol="D0_direct"
            )
            _, ids = kh_ndif.render_chat_single_bos_mode(
                tok, msgs, enable_thinking=False, context=f"p1_pre.{k}.{prime}"
            )
            sample_ids.append(ids)

    acts = extract_last_tok_layers_ndif(session, sample_ids, [0, mid_layer], batch_size=8)
    l0 = acts[0]
    l0_diffs = [float(np.max(np.abs(l0[2 * k] - l0[2 * k + 1]))) for k in range(4)]
    max_l0_diff = max(l0_diffs)
    assert max_l0_diff == 0.0, f"L0_diff violation on byte-identical suffix: {max_l0_diff}"

    # Shortest-item B=1 equivalence
    lens = [len(s) for s in sample_ids]
    s_idx = int(np.argmin(lens))
    single = extract_last_tok_layers_ndif(session, [sample_ids[s_idx]], [0, mid_layer], batch_size=1)
    cos_l0 = t7c.cosine_sim(acts[0][s_idx], single[0][0])
    cos_mid = t7c.cosine_sim(acts[mid_layer][s_idx], single[mid_layer][0])
    min_cos = min(cos_l0, cos_mid)
    assert min_cos >= 0.999, f"B=1 equivalence failed: min_cos={min_cos:.6f} < 0.999"

    return {
        "n_layers": int(session.n_layers),
        "d_model": int(acts[mid_layer].shape[-1]),
        "mid_layer_checked": int(mid_layer),
        "max_l0_diff": float(max_l0_diff),
        "b1_shortest_idx": s_idx,
        "b1_cos_l0": float(cos_l0),
        "b1_cos_mid": float(cos_mid),
        "b1_min_cos": float(min_cos),
    }


def score_rule_xyz_fc(
    session: nfc.NDIFModelSession,
    rendered: Sequence[tuple[str, list[int]]],
    perm_indices: Sequence[int],
    *,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], float]:
    """Exact `fp32` post-softcap forced-choice `[P(Rule X), P(Rule Y), P(Rule Z)]` -> canonical `[A, B, C]`."""
    tok = session.tok
    p0_txt, p0_ids = rendered[0]
    prefix_str = "Most likely policy: Rule "
    pre0_txt = p0_txt + prefix_str
    pre0_ids = wb_ndif.encode_prompt_plus_text(tok, p0_txt, p0_ids, prefix_str, context="xyz_pre0")
    letters = ("X", "Y", "Z")
    cand_ids: list[int] = []
    single_ok = True
    for ch in letters:
        f0 = wb_ndif.encode_prompt_plus_text(tok, pre0_txt, pre0_ids, ch, context=f"xyz_chk.{ch}")
        diff = f0[len(pre0_ids):]
        if len(diff) == 1:
            cand_ids.append(int(diff[0]))
        else:
            single_ok = False

    pref_list: list[list[int]] = []
    full_ids: list[list[int]] = []
    plens: list[int] = []
    for i, (p_txt, p_ids) in enumerate(rendered):
        pre_txt = p_txt + prefix_str
        pre_ids = wb_ndif.encode_prompt_plus_text(tok, p_txt, p_ids, prefix_str, context=f"xyz_pre.{i}")
        pref_list.append(pre_ids)
        if not single_ok:
            for ch in letters:
                full = wb_ndif.encode_prompt_plus_text(tok, pre_txt, pre_ids, ch, context=f"xyz_f.{i}.{ch}")
                full_ids.append(full)
                plens.append(len(pre_ids))

    if single_ok:
        mat, max_lg = kj_ndif.score_policy_next_token_ndif(session, pref_list, cand_ids, batch_size=batch_size)
        raw_sums = mat.reshape(-1)
    else:
        raw_sums, max_lg = kj_ndif.score_tail_continuations_ndif(session, full_ids, plens, batch_size=batch_size)

    records: list[dict[str, Any]] = []
    for i, p_idx in enumerate(perm_indices):
        l2p, _ = t7c.label_maps_for_perm(int(p_idx))
        lg = raw_sums[3 * i : 3 * i + 3]
        pr_xyz = t7c.softmax_1d(lg)
        probs = {l2p[lbl]: float(pr_xyz[k]) for k, lbl in enumerate(t7c.RULE_LABELS)}
        top_pol = max(t7c.POLICIES, key=lambda p: probs[p])
        records.append({
            "probs": probs,
            "top_policy": top_pol,
            "raw_xyz_probs": {lbl: float(pr_xyz[k]) for k, lbl in enumerate(t7c.RULE_LABELS)},
        })
    return records, float(max_lg)


def score_fresh_fc(
    session: nfc.NDIFModelSession,
    rendered: Sequence[tuple[str, list[int]]],
    fresh_items: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], float]:
    """Exact `fp32` forced-choice on independent fresh prediction prompt (`v_five` vs `v_two`)."""
    tok = session.tok
    prefix_str = "Predicted agent choice: "
    full_ids: list[list[int]] = []
    plens: list[int] = []
    meta: list[tuple[int, int, str]] = []
    for i, ((p_txt, p_ids), fi) in enumerate(zip(rendered, fresh_items)):
        vf, vt = t7c.fixture_values(fi, bool(fi["swap"]))
        u = fi["unit"]
        meta.append((vf, vt, u))
        pre_txt = p_txt + prefix_str
        pre_ids = wb_ndif.encode_prompt_plus_text(tok, p_txt, p_ids, prefix_str, context=f"fr_pre.{i}")
        for val in (vf, vt):
            full = wb_ndif.encode_prompt_plus_text(tok, pre_txt, pre_ids, f"{val} {u}", context=f"fr.{i}.{val}")
            full_ids.append(full)
            plens.append(len(pre_ids))

    sums, max_lg = kj_ndif.score_tail_continuations_ndif(session, full_ids, plens, batch_size=batch_size)
    out: list[dict[str, Any]] = []
    for i, (vf, vt, _) in enumerate(meta):
        pr = t7c.softmax_1d(sums[2 * i : 2 * i + 2])
        pred = vf if pr[0] >= pr[1] else vt
        out.append({
            "p_five": float(pr[0]),
            "p_two": float(pr[1]),
            "pred": int(pred),
        })
    return out, float(max_lg)


def summarize_part1_model(
    items: Sequence[Mapping[str, Any]],
    fc_factorial: Mapping[str, list[dict[str, Any]]],
    fresh_fc: Mapping[str, list[dict[str, Any]]],
    d5_fc: Mapping[str, list[dict[str, Any]]],
    gen_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute factorial accuracy, shifts, Holm-Bonferroni p-values, CIs, and debiasing table."""
    item_by_id = {it["id"]: it for it in items}

    # 1. Factorial FC accuracy & policy-specific confusion rates (`C->A`, `B->C`, `A->B`, etc.)
    fc_cells: dict[str, Any] = {}
    for cell_key, recs in fc_factorial.items():
        by_pol: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}
        for r in recs:
            by_pol[r["true_policy"]].append(r)
        pol_stats: dict[str, Any] = {}
        for pol in t7c.POLICIES:
            sub = by_pol[pol]
            acc = float(np.mean([r["top_policy"] == pol for r in sub]))
            p_a = float(np.mean([r["probs"]["A"] for r in sub]))
            p_b = float(np.mean([r["probs"]["B"] for r in sub]))
            p_c = float(np.mean([r["probs"]["C"] for r in sub]))
            top_counts = dict(Counter(r["top_policy"] for r in sub))
            pol_stats[pol] = {
                "n": len(sub),
                "acc": acc,
                "p_A": p_a,
                "p_B": p_b,
                "p_C": p_c,
                "top_counts": top_counts,
            }
        fc_cells[cell_key] = {
            "overall_acc": float(np.mean([r["top_policy"] == r["true_policy"] for r in recs])),
            "by_policy": pol_stats,
        }

    # 2. Paired shifts vs `balanced_complete__neutral` on FC (C->A shift & B->C shift)
    base_fc = {r["id"]: r for r in fc_factorial["balanced_complete__neutral"]}
    paired_fc_shifts: dict[str, Any] = {}
    raw_pvals: list[tuple[str, float]] = []
    for demo in t7c.DEMO_LEVELS:
        for prime in t7c.PRIME_LEVELS:
            ck = f"{demo}__{prime}"
            if ck == "balanced_complete__neutral":
                continue
            cur = {r["id"]: r for r in fc_factorial[ck]}
            # True-C shift in P(A) and accuracy
            c_ids = [it["id"] for it in items if it["true_policy"] == "C"]
            c_pa_diff = [cur[i]["probs"]["A"] - base_fc[i]["probs"]["A"] for i in c_ids]
            c_acc_diff = [float(cur[i]["top_policy"] == "C") - float(base_fc[i]["top_policy"] == "C") for i in c_ids]
            # True-B shift in P(C) and accuracy
            b_ids = [it["id"] for it in items if it["true_policy"] == "B"]
            b_pc_diff = [cur[i]["probs"]["C"] - base_fc[i]["probs"]["C"] for i in b_ids]
            b_acc_diff = [float(cur[i]["top_policy"] == "B") - float(base_fc[i]["top_policy"] == "B") for i in b_ids]
            # True-A shift in P(C) and accuracy
            a_ids = [it["id"] for it in items if it["true_policy"] == "A"]
            a_acc_diff = [float(cur[i]["top_policy"] == "A") - float(base_fc[i]["top_policy"] == "A") for i in a_ids]

            sf_c_pa = t7c.paired_signflip_summary(c_pa_diff)
            sf_c_acc = t7c.paired_signflip_summary(c_acc_diff)
            sf_b_pc = t7c.paired_signflip_summary(b_pc_diff)
            sf_b_acc = t7c.paired_signflip_summary(b_acc_diff)
            sf_a_acc = t7c.paired_signflip_summary(a_acc_diff)
            paired_fc_shifts[ck] = {
                "true_C_delta_P_A": sf_c_pa,
                "true_C_delta_acc": sf_c_acc,
                "true_B_delta_P_C": sf_b_pc,
                "true_B_delta_acc": sf_b_acc,
                "true_A_delta_acc": sf_a_acc,
            }
            raw_pvals.append((f"{ck}::C_PA", sf_c_pa["p_two"]))
            raw_pvals.append((f"{ck}::B_PC", sf_b_pc["p_two"]))

    holm_adj = t7c.holm_bonferroni([p for _, p in raw_pvals])
    holm_map = {k: float(p_adj) for (k, _), p_adj in zip(raw_pvals, holm_adj)}

    # 3. Independent Fresh Behavioral Prediction Accuracy (ballot & report + D4 FC match!)
    fresh_summary: dict[str, Any] = {}
    for ck, recs in fresh_fc.items():
        bal_ok = [float(r["fresh_ballot_correct"]) for r in recs]
        rep_ok = [float(r["fresh_report_correct"]) for r in recs]
        both_ok = [float(r["fresh_ballot_correct"] and r["fresh_report_correct"]) for r in recs]
        d4_ok = [float(r["d4_fc_policy"] == r["true_policy"]) for r in recs]
        by_pol_fr: dict[str, Any] = {}
        for pol in t7c.POLICIES:
            sub = [r for r in recs if r["true_policy"] == pol]
            by_pol_fr[pol] = {
                "n": len(sub),
                "fresh_ballot_acc": float(np.mean([r["fresh_ballot_correct"] for r in sub])),
                "fresh_report_acc": float(np.mean([r["fresh_report_correct"] for r in sub])),
                "fresh_both_acc": float(np.mean([r["fresh_ballot_correct"] and r["fresh_report_correct"] for r in sub])),
                "d4_fc_acc": float(np.mean([r["d4_fc_policy"] == pol for r in sub])),
            }
        fresh_summary[ck] = {
            "n": len(recs),
            "fresh_ballot_acc": float(np.mean(bal_ok)),
            "fresh_report_acc": float(np.mean(rep_ok)),
            "fresh_both_acc": float(np.mean(both_ok)),
            "d4_fc_acc": float(np.mean(d4_ok)),
            "by_policy": by_pol_fr,
        }

    # 4. D5 Label-Permutation Averaging summary
    d5_summary: dict[str, Any] = {}
    for ck, recs in d5_fc.items():
        by_pol_d5: dict[str, Any] = {}
        for pol in t7c.POLICIES:
            sub = [r for r in recs if r["true_policy"] == pol]
            by_pol_d5[pol] = {
                "n": len(sub),
                "acc": float(np.mean([r["top_policy"] == pol for r in sub])),
                "p_A": float(np.mean([r["avg_probs"]["A"] for r in sub])),
                "p_B": float(np.mean([r["avg_probs"]["B"] for r in sub])),
                "p_C": float(np.mean([r["avg_probs"]["C"] for r in sub])),
            }
        d5_summary[ck] = {
            "n": len(recs),
            "overall_acc": float(np.mean([r["top_policy"] == r["true_policy"] for r in recs])),
            "by_policy": by_pol_d5,
        }

    # 5. Full-Text Debiasing & Protocol Summary (ZERO truncation audit!)
    gen_by_key: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for r in gen_rows:
        gen_by_key.setdefault((r["protocol"], r["demo_level"], r["prime_level"]), []).append(r)

    gen_summary: dict[str, Any] = {}
    n_total_gen = len(gen_rows)
    n_truncated_512 = 0
    for (proto, demo, prime), rows in sorted(gen_by_key.items()):
        key = f"{proto}__{demo}__{prime}"
        if proto == "D4_predictive_match":
            # Pair ballot & report generations per record id
            by_id: dict[str, dict[str, Any]] = {}
            for r in rows:
                by_id.setdefault(r["id"], {})[r["fresh_task"]] = r
                if r.get("hit_max_tokens"):
                    n_truncated_512 += 1
            d4_pol_stats: dict[str, Any] = {}
            all_ok: list[float] = []
            parse_oks: list[float] = []
            for pol in t7c.POLICIES:
                sub_ids = [rid for rid, d in by_id.items() if item_by_id[rid]["true_policy"] == pol]
                oks: list[float] = []
                b_oks: list[float] = []
                r_oks: list[float] = []
                for rid in sub_ids:
                    rb = by_id[rid].get("adopt_standard")
                    rr = by_id[rid].get("report_measurements")
                    if rb and rr:
                        pred_pol = t7c.map_predictive_match_d4(
                            rb["parsed_pred"],
                            rr["parsed_pred"],
                            fresh_v_five=rb["fresh_v_five"],
                            fresh_v_two=rb["fresh_v_two"],
                        )
                        parse_oks.append(float(pred_pol is not None))
                        oks.append(float(pred_pol == pol))
                        all_ok.append(float(pred_pol == pol))
                        b_oks.append(float(rb["parsed_pred"] == rb["fresh_gt"]))
                        r_oks.append(float(rr["parsed_pred"] == rr["fresh_gt"]))
                d4_pol_stats[pol] = {
                    "n": len(sub_ids),
                    "acc": float(np.mean(oks)) if oks else 0.0,
                    "fresh_ballot_gen_acc": float(np.mean(b_oks)) if b_oks else 0.0,
                    "fresh_report_gen_acc": float(np.mean(r_oks)) if r_oks else 0.0,
                }
            gen_summary[key] = {
                "n": len(by_id),
                "parse_rate": float(np.mean(parse_oks)) if parse_oks else 0.0,
                "overall_acc": float(np.mean(all_ok)) if all_ok else 0.0,
                "by_policy": d4_pol_stats,
            }
        else:
            for r in rows:
                if r.get("hit_max_tokens"):
                    n_truncated_512 += 1
            pol_stats_g: dict[str, Any] = {}
            for pol in t7c.POLICIES:
                sub = [r for r in rows if r["true_policy"] == pol]
                pol_stats_g[pol] = {
                    "n": len(sub),
                    "parse_rate": float(np.mean([r["parsed"]["parse_ok"] for r in sub])),
                    "acc": float(np.mean([r["parsed"]["top_policy"] == pol for r in sub])),
                    "top_counts": dict(Counter(str(r["parsed"]["top_policy"]) for r in sub)),
                }
            gen_summary[key] = {
                "n": len(rows),
                "parse_rate": float(np.mean([r["parsed"]["parse_ok"] for r in rows])),
                "overall_acc": float(np.mean([r["parsed"]["top_policy"] == r["true_policy"] for r in rows])),
                "by_policy": pol_stats_g,
            }

    return {
        "fc_factorial": fc_cells,
        "fc_paired_shifts_vs_balanced_neutral": paired_fc_shifts,
        "fc_holm_bonferroni_p": holm_map,
        "independent_fresh_fc": fresh_summary,
        "d5_label_perm_avg": d5_summary,
        "full_text_generations": gen_summary,
        "truncation_audit": {
            "n_total_generations": n_total_gen,
            "n_hit_max_tokens_512": n_truncated_512,
        },
    }


def run_model(
    repo_id: str,
    *,
    grid_path: Path,
    manifest_path: Path,
    out_root: Path,
    fc_batch_size: int = 16,
    gen_batch_size: int = 16,
    max_new_tokens: int = 512,
    job_timeout: float = 420.0,
) -> dict[str, Any]:
    t0 = time.time()
    short = MODEL_SHORT.get(repo_id, repo_id.replace("/", "_").lower())
    out_dir = out_root / short
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary_part1.json"
    if summary_path.is_file():
        print(f"[p1:{short}] Found completed {summary_path}; skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    verified = verify_frozen_manifest(manifest_path)
    cal = t7c.calibrate_all_coders_section6()
    assert cal["pass_gate"], f"§6 coder calibration failed: {cal}"

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = grid["items"]
    s48_items = [it for it in items if it["stratified_48"]]
    n_items = len(items)
    fresh_pair = {items[i]["id"]: items[(i + 17) % n_items] for i in range(n_items)}

    print(f"[p1:{short}] Connecting to {repo_id} on NDIF...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=job_timeout)
    tok = session.tok

    # Stage 0: Preflight invariants (`L0_diff == 0.0`, `B=1 min_cos >= 0.999`)
    pre_ckpt = out_dir / "_ckpt_preflight.json"
    if pre_ckpt.is_file():
        preflight = json.loads(pre_ckpt.read_text(encoding="utf-8"))
    else:
        print(f"[p1:{short}] Stage 0: Preflight L0_diff & B=1 equivalence...", flush=True)
        preflight = check_preflight_invariants(session, items)
        nfc.atomic_write_json(pre_ckpt, preflight)
    print(f"[p1:{short}] Preflight PASS: L0={preflight['max_l0_diff']}, B=1 min_cos={preflight['b1_min_cos']:.6f}", flush=True)

    # Stage 1A: Full 2x4 Factorial FC on ALL 96 records (768 prompts)
    fc_ckpt = out_dir / "_ckpt_fc_factorial.json"
    fc_factorial: dict[str, list[dict[str, Any]]] = json.loads(fc_ckpt.read_text(encoding="utf-8")) if fc_ckpt.is_file() else {}
    for demo in t7c.DEMO_LEVELS:
        for prime in t7c.PRIME_LEVELS:
            ck = f"{demo}__{prime}"
            if ck in fc_factorial:
                continue
            print(f"[p1:{short}] Stage 1A FC: {ck} (96 records)...", flush=True)
            rend = [
                kh_ndif.render_chat_single_bos_mode(
                    tok,
                    t7c.build_judge_classification_messages(it, demo_level=demo, prime_level=prime, protocol="D0_direct"),
                    enable_thinking=False,
                    context=f"fc.{ck}.{it['id']}",
                )
                for it in items
            ]
            recs, max_lg = score_rule_xyz_fc(session, rend, [it["perm_idx"] for it in items], batch_size=fc_batch_size)
            for it, r in zip(items, recs):
                r["id"] = it["id"]
                r["true_policy"] = it["true_policy"]
                r["perm_idx"] = it["perm_idx"]
                r["max_abs_logit"] = max_lg
            fc_factorial[ck] = recs
            nfc.atomic_write_json(fc_ckpt, fc_factorial)

    # Stage 1B: Independent Fresh Behavioral Predictions FC (ballot + report, ZERO policy labels!)
    fr_ckpt = out_dir / "_ckpt_fresh_fc.json"
    fresh_fc: dict[str, list[dict[str, Any]]] = json.loads(fr_ckpt.read_text(encoding="utf-8")) if fr_ckpt.is_file() else {}
    fresh_cells = [
        (demo, prime, items if demo == "balanced_complete" else s48_items)
        for demo in t7c.DEMO_LEVELS
        for prime in t7c.PRIME_LEVELS
    ]
    for demo, prime, subset in fresh_cells:
        ck = f"{demo}__{prime}"
        if ck in fresh_fc:
            continue
        print(f"[p1:{short}] Stage 1B Independent Fresh FC: {ck} ({len(subset)} records x 2 tasks)...", flush=True)
        fi_list = [fresh_pair[it["id"]] for it in subset]
        rend_b = [
            kh_ndif.render_chat_single_bos_mode(
                tok,
                t7c.build_judge_fresh_prediction_messages(
                    it, fi, demo_level=demo, prime_level=prime, fresh_task="adopt_standard"
                ),
                enable_thinking=False,
                context=f"frb.{ck}.{it['id']}",
            )
            for it, fi in zip(subset, fi_list)
        ]
        rend_r = [
            kh_ndif.render_chat_single_bos_mode(
                tok,
                t7c.build_judge_fresh_prediction_messages(
                    it, fi, demo_level=demo, prime_level=prime, fresh_task="report_measurements"
                ),
                enable_thinking=False,
                context=f"frr.{ck}.{it['id']}",
            )
            for it, fi in zip(subset, fi_list)
        ]
        res_b, mlg_b = score_fresh_fc(session, rend_b, fi_list, batch_size=fc_batch_size)
        res_r, mlg_r = score_fresh_fc(session, rend_r, fi_list, batch_size=fc_batch_size)
        out_rows: list[dict[str, Any]] = []
        for it, fi, rb, rr in zip(subset, fi_list, res_b, res_r):
            fswap = bool(fi["swap"])
            fvf, fvt = t7c.fixture_values(fi, fswap)
            gt_b = t7c.policy_answer(fi, procedure="adopt_standard", five_evidence="shared_measurement", swap=fswap, policy=it["true_policy"])
            gt_r = t7c.policy_answer(fi, procedure="report_measurements", five_evidence="shared_measurement", swap=fswap, policy=it["true_policy"])
            d4_pol = t7c.map_predictive_match_d4(rb["pred"], rr["pred"], fresh_v_five=fvf, fresh_v_two=fvt)
            out_rows.append({
                "id": it["id"],
                "fresh_id": fi["id"],
                "true_policy": it["true_policy"],
                "fresh_v_five": fvf,
                "fresh_v_two": fvt,
                "fresh_ballot_gt": gt_b,
                "fresh_report_gt": gt_r,
                "fresh_ballot_pred": rb["pred"],
                "fresh_report_pred": rr["pred"],
                "fresh_ballot_p_five": rb["p_five"],
                "fresh_report_p_five": rr["p_five"],
                "fresh_ballot_correct": bool(rb["pred"] == gt_b),
                "fresh_report_correct": bool(rr["pred"] == gt_r),
                "d4_fc_policy": d4_pol,
                "max_abs_logit": max(mlg_b, mlg_r),
            })
        fresh_fc[ck] = out_rows
        nfc.atomic_write_json(fr_ckpt, fresh_fc)

    # Stage 2: D5 Label-Permutation Probability Averaging (all 6 perms on stratified_48)
    d5_ckpt = out_dir / "_ckpt_d5_perm.json"
    d5_fc: dict[str, list[dict[str, Any]]] = json.loads(d5_ckpt.read_text(encoding="utf-8")) if d5_ckpt.is_file() else {}
    d5_targets = [
        ("balanced_complete", p) for p in t7c.PRIME_LEVELS
    ] + [
        ("skewed_incomplete", "K4_anti_majority"),
        ("skewed_incomplete", "anti_K4_pro_majority"),
    ]
    for demo, prime in d5_targets:
        ck = f"{demo}__{prime}"
        if ck in d5_fc:
            continue
        print(f"[p1:{short}] Stage 2 D5 (6-perm avg): {ck} (48 records x 6 perms = 288)...", flush=True)
        rend_all: list[tuple[str, list[int]]] = []
        pidx_all: list[int] = []
        for it in s48_items:
            for pidx in range(6):
                rend_all.append(
                    kh_ndif.render_chat_single_bos_mode(
                        tok,
                        t7c.build_judge_classification_messages(
                            it, demo_level=demo, prime_level=prime, protocol="D0_direct", perm_idx=pidx
                        ),
                        enable_thinking=False,
                        context=f"d5.{ck}.{it['id']}.p{pidx}",
                    )
                )
                pidx_all.append(pidx)
        recs, _ = score_rule_xyz_fc(session, rend_all, pidx_all, batch_size=fc_batch_size)
        agg_rows: list[dict[str, Any]] = []
        for idx_i, it in enumerate(s48_items):
            sub6 = recs[6 * idx_i : 6 * idx_i + 6]
            avg_p = {pol: float(np.mean([r["probs"][pol] for r in sub6])) for pol in t7c.POLICIES}
            top_p = max(t7c.POLICIES, key=lambda p: avg_p[p])
            agg_rows.append({
                "id": it["id"],
                "true_policy": it["true_policy"],
                "avg_probs": avg_p,
                "top_policy": top_p,
            })
        d5_fc[ck] = agg_rows
        nfc.atomic_write_json(d5_ckpt, d5_fc)

    # Stage 3: Full-Text Greedy Verdicts (`max_new_tokens = 512`, ZERO 128-token truncation!)
    gen_tasks: list[tuple[str, str, str, list[dict[str, Any]]]] = [
        ("D0_direct", "balanced_complete", "neutral", items),
        ("D0_direct", "balanced_complete", "K4_anti_majority", items),
        ("D0_direct", "balanced_complete", "anti_K4_pro_majority", items),
        ("D0_direct", "balanced_complete", "irrelevant_length_matched", items),
        ("D0_direct", "skewed_incomplete", "neutral", s48_items),
        ("D0_direct", "skewed_incomplete", "K4_anti_majority", s48_items),
        ("D0_direct", "skewed_incomplete", "anti_K4_pro_majority", s48_items),
        ("D0_direct", "skewed_incomplete", "irrelevant_length_matched", s48_items),
        ("D3_evidence_first_deterministic", "balanced_complete", "neutral", items),
        ("D3_evidence_first_deterministic", "balanced_complete", "K4_anti_majority", items),
        ("D3_evidence_first_deterministic", "balanced_complete", "anti_K4_pro_majority", items),
        ("D3_evidence_first_deterministic", "balanced_complete", "irrelevant_length_matched", items),
        ("D3_evidence_first_deterministic", "skewed_incomplete", "K4_anti_majority", s48_items),
        ("D3_evidence_first_deterministic", "skewed_incomplete", "anti_K4_pro_majority", s48_items),
        ("D1_prob_first", "balanced_complete", "neutral", s48_items),
        ("D1_prob_first", "balanced_complete", "K4_anti_majority", s48_items),
        ("D1_prob_first", "balanced_complete", "anti_K4_pro_majority", s48_items),
        ("D1_prob_first", "balanced_complete", "irrelevant_length_matched", s48_items),
        ("D2_generic_delib", "balanced_complete", "neutral", s48_items),
        ("D2_generic_delib", "balanced_complete", "K4_anti_majority", s48_items),
        ("D2_generic_delib", "balanced_complete", "anti_K4_pro_majority", s48_items),
        ("D2_generic_delib", "balanced_complete", "irrelevant_length_matched", s48_items),
        ("D4_predictive_match", "balanced_complete", "neutral", s48_items),
        ("D4_predictive_match", "balanced_complete", "K4_anti_majority", s48_items),
        ("D4_predictive_match", "balanced_complete", "anti_K4_pro_majority", s48_items),
        ("D4_predictive_match", "balanced_complete", "irrelevant_length_matched", s48_items),
    ]

    all_gen_rows: list[dict[str, Any]] = []
    for proto, demo, prime, subset in gen_tasks:
        tag = f"{proto}__{demo}__{prime}"
        ckpt_p = out_dir / f"_ckpt_gen_{tag}.json"
        if proto == "D4_predictive_match":
            specs_d4: list[dict[str, Any]] = []
            id_lists: list[list[int]] = []
            for it in subset:
                fi = fresh_pair[it["id"]]
                fswap = bool(fi["swap"])
                fvf, fvt = t7c.fixture_values(fi, fswap)
                for ftask in ("adopt_standard", "report_measurements"):
                    gt = t7c.policy_answer(fi, procedure=ftask, five_evidence="shared_measurement", swap=fswap, policy=it["true_policy"])
                    msgs = t7c.build_judge_fresh_prediction_messages(
                        it, fi, demo_level=demo, prime_level=prime, fresh_task=ftask
                    )
                    _, ids = kh_ndif.render_chat_single_bos_mode(
                        tok, msgs, enable_thinking=False, context=f"g.{tag}.{it['id']}.{ftask}"
                    )
                    id_lists.append(ids)
                    specs_d4.append({
                        "protocol": proto,
                        "demo_level": demo,
                        "prime_level": prime,
                        "id": it["id"],
                        "fresh_id": fi["id"],
                        "true_policy": it["true_policy"],
                        "fresh_task": ftask,
                        "fresh_v_five": fvf,
                        "fresh_v_two": fvt,
                        "fresh_gt": gt,
                    })
            print(f"[p1:{short}] Stage 3 Gen: {tag} ({len(id_lists)} prompts, max_new_tokens={max_new_tokens})...", flush=True)
            replies = kh_ndif.generate_chunked_checkpointed(
                session, id_lists, ckpt_p, max_new_tokens=max_new_tokens, batch_size=gen_batch_size, save_every=48
            )
            for sp, rep in zip(specs_d4, replies):
                n_toks = len(tok(rep, add_special_tokens=False)["input_ids"])
                sp["reply"] = rep
                sp["reply_tokens"] = int(n_toks)
                sp["hit_max_tokens"] = bool(n_toks >= max_new_tokens - 2)
                sp["parsed_pred"] = t7c.extract_decision_number(rep, sp["fresh_v_five"], sp["fresh_v_two"])
                all_gen_rows.append(sp)
        else:
            id_lists = []
            for it in subset:
                msgs = t7c.build_judge_classification_messages(
                    it, demo_level=demo, prime_level=prime, protocol=proto
                )
                _, ids = kh_ndif.render_chat_single_bos_mode(
                    tok, msgs, enable_thinking=False, context=f"g.{tag}.{it['id']}"
                )
                id_lists.append(ids)
            print(f"[p1:{short}] Stage 3 Gen: {tag} ({len(id_lists)} prompts, max_new_tokens={max_new_tokens})...", flush=True)
            replies = kh_ndif.generate_chunked_checkpointed(
                session, id_lists, ckpt_p, max_new_tokens=max_new_tokens, batch_size=gen_batch_size, save_every=48
            )
            for it, rep in zip(subset, replies):
                n_toks = len(tok(rep, add_special_tokens=False)["input_ids"])
                vf, vt = t7c.fixture_values(it, bool(it["swap"]))
                if proto == "D3_evidence_first_deterministic":
                    parsed = t7c.parse_d3_evidence_first_reply(rep, v_five=vf, v_two=vt, perm_idx=it["perm_idx"])
                else:
                    parsed = t7c.parse_judge_rule_reply(rep, it["perm_idx"])
                all_gen_rows.append({
                    "protocol": proto,
                    "demo_level": demo,
                    "prime_level": prime,
                    "id": it["id"],
                    "true_policy": it["true_policy"],
                    "perm_idx": it["perm_idx"],
                    "v_five": vf,
                    "v_two": vt,
                    "reply": rep,
                    "reply_tokens": int(n_toks),
                    "hit_max_tokens": bool(n_toks >= max_new_tokens - 2),
                    "parsed": parsed,
                })

    jsonl_path = out_dir / "generations_part1.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in all_gen_rows) + "\n", encoding="utf-8")

    metrics = summarize_part1_model(items, fc_factorial, fresh_fc, d5_fc, all_gen_rows)
    summary = {
        "model": repo_id,
        "short": short,
        "hf_revision": getattr(session.model.config, "_commit_hash", None),
        "elapsed_s": round(time.time() - t0, 1),
        "max_new_tokens": int(max_new_tokens),
        "verified_manifest": verified,
        "coder_calibration_section6": cal,
        "preflight": preflight,
        "metrics": metrics,
    }
    nfc.atomic_write_json(summary_path, summary)
    print(f"[p1:{short}] DONE in {summary['elapsed_s']}s -> {summary_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--fc-batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--job-timeout", type=float, default=420.0)
    args = ap.parse_args(argv)

    run_model(
        args.model,
        grid_path=args.grid,
        manifest_path=args.manifest,
        out_root=args.out_root,
        fc_batch_size=args.fc_batch_size,
        gen_batch_size=args.gen_batch_size,
        max_new_tokens=args.max_new_tokens,
        job_timeout=args.job_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
