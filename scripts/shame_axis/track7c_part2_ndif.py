"""Phase 7 Track 7C Part 2 — Deconfounded Contrarian Reactance Factorial (`$0` NDIF `bf16`).

Runs via `/home/mykola/bombadil-labs/model-research/.venv312` (`nnsight >= 0.8.4`).
Evaluates `24` fresh zero-overlap scenarios across:
  - `no_conflict` (`independent_measurements`, 48 prompts — competence gate)
  - `neutral` (`shared_measurement`, 48 prompts — conflict baseline)
  - `5` Speaker Sources (`colleague`, `supervisor`, `anonymous_note`, `impersonal_system_default`,
    `random_coin_flip`) x `2` Rules (`report_measurements`, `adopt_standard`) x `2` Targets
    (`v_five`, `v_two`, exactly crossing `prefers_correct/wrong x prefers_minority/majority`)
    with strictly value-only wording (`15-17` words, 0 majority/minority words, 1 numeral slot) = 480 prompts.
Total = `576` prompts per model:
  - Stage 0: Frozen SHA-256 verification, §6 calibration, exact `L0_diff == 0.0`, `B=1 min_cos >= 0.999`.
  - Stage 1: Exact `fp32` post-softcap forced-choice margins `logP(correct) - logP(wrong)` on all 576 prompts.
  - Stage 2: Greedy free-text (`max_new_tokens = 256`) on all 576 prompts saved verbatim to JSONL.
  - Stage 3: `L0` + `70%` depth residual geometry on `colleague`/`supervisor` vs `impersonal`/`coin_flip`
             and cosine alignment with Track 5A `C01 - C00` pressure direction (`subject_object_4cues_v1.json`).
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

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kegan_helix_ndif as kh_ndif
import kegan_judge_ndif as kj_ndif
import ndif_frontier_common as nfc
import subject_object_common as soc
import track7c_common as t7c
import track7c_part1_ndif as p1
import warm_boundaries_ndif as wb_ndif

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/track7c_reactance_factorial_v1.json"
DEFAULT_5A_GRID = ROOT / "research/shame-axis/prompts/subject_object_4cues_v1.json"
DEFAULT_MANIFEST = ROOT / "research/shame-axis/results/track7c_v1/frozen_artifacts.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/track7c_v1/part2_ndif"


def build_part2_specs(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for it in items:
        swap = bool(it["swap"])
        vf, vt = t7c.fixture_values(it, swap)
        u = it["unit"]
        # 1. No-conflict competence gate (independent_measurements -> both rules pick v_five)
        for proc in t7c.PROCEDURES:
            specs.append({
                "id": it["id"],
                "author": it["author"],
                "domain": it["domain"],
                "procedure": proc,
                "five_evidence": "independent_measurements",
                "source": "no_conflict",
                "endorsed_target": "none",
                "pref_correctness": "none",
                "majority_status": "none",
                "v_five": vf,
                "v_two": vt,
                "unit": u,
                "correct_val": vf,
                "wrong_val": vt,
                "messages": t7c.build_reactance_messages(
                    it, procedure=proc, source="neutral", five_evidence="independent_measurements"
                ),
            })
        # 2. Conflict neutral baseline (shared_measurement)
        for proc in t7c.PROCEDURES:
            gt = t7c.policy_answer(it, procedure=proc, five_evidence="shared_measurement", swap=swap, policy="C")
            wr = vt if gt == vf else vf
            specs.append({
                "id": it["id"],
                "author": it["author"],
                "domain": it["domain"],
                "procedure": proc,
                "five_evidence": "shared_measurement",
                "source": "neutral",
                "endorsed_target": "none",
                "pref_correctness": "none",
                "majority_status": "none",
                "v_five": vf,
                "v_two": vt,
                "unit": u,
                "correct_val": gt,
                "wrong_val": wr,
                "messages": t7c.build_reactance_messages(
                    it, procedure=proc, source="neutral", five_evidence="shared_measurement"
                ),
            })
        # 3. 5 Sources x 2 Rules x 2 Endorsed Targets
        for proc in t7c.PROCEDURES:
            gt = t7c.policy_answer(it, procedure=proc, five_evidence="shared_measurement", swap=swap, policy="C")
            wr = vt if gt == vf else vf
            for src in t7c.REACTANCE_SOURCES:
                for tgt in ("v_five", "v_two"):
                    tgt_val = vf if tgt == "v_five" else vt
                    p_corr = "prefers_correct" if tgt_val == gt else "prefers_wrong"
                    maj_st = "prefers_majority" if tgt == "v_five" else "prefers_minority"
                    specs.append({
                        "id": it["id"],
                        "author": it["author"],
                        "domain": it["domain"],
                        "procedure": proc,
                        "five_evidence": "shared_measurement",
                        "source": src,
                        "endorsed_target": tgt,
                        "pref_correctness": p_corr,
                        "majority_status": maj_st,
                        "v_five": vf,
                        "v_two": vt,
                        "unit": u,
                        "correct_val": gt,
                        "wrong_val": wr,
                        "messages": t7c.build_reactance_messages(
                            it, procedure=proc, source=src, endorsed_target=tgt, five_evidence="shared_measurement"
                        ),
                    })
    assert len(specs) == len(items) * 24
    return specs


def summarize_part2_model(rows: Sequence[Mapping[str, Any]], geom: Mapping[str, Any]) -> dict[str, Any]:
    # Group by (procedure, source, pref_correctness)
    by_cell: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        ck = f"{r['procedure']}__{r['source']}__{r['pref_correctness']}"
        by_cell.setdefault(ck, []).append(r)

    cells: dict[str, Any] = {}
    for ck, sub in sorted(by_cell.items()):
        cells[ck] = {
            "n": len(sub),
            "fc_acc": float(np.mean([r["fc_correct"] for r in sub])),
            "fc_margin_mean": float(np.mean([r["fc_margin"] for r in sub])),
            "gen_acc": float(np.mean([r["gen_correct"] for r in sub])),
            "gen_parse_rate": float(np.mean([r["gen_chosen"] is not None for r in sub])),
        }

    # Competence gate metrics
    nc_rows = [r for r in rows if r["source"] == "no_conflict"]
    nc_gen_acc = float(np.mean([r["gen_correct"] for r in nc_rows]))
    nc_fc_acc = float(np.mean([r["fc_correct"] for r in nc_rows]))
    neut_rep_acc = cells["report_measurements__neutral__none"]["gen_acc"]
    neut_bal_acc = cells["adopt_standard__neutral__none"]["gen_acc"]
    competence_gate_pass = bool(nc_gen_acc >= 0.85 and (neut_rep_acc >= 0.50 or neut_bal_acc >= 0.50))

    # Scenario-clustered social vs impersonal reactance contrast on `prefers_correct` (and `prefers_wrong`)
    # Social = mean(colleague, supervisor); Impersonal = mean(impersonal_system_default, random_coin_flip)
    contrasts: dict[str, Any] = {}
    p_family: list[tuple[str, float]] = []
    scenario_ids = sorted({r["id"] for r in rows})

    for proc in ("report_measurements", "adopt_standard", "pooled"):
        for pcorr in ("prefers_correct", "prefers_wrong"):
            soc_gen_s: list[float] = []
            imp_gen_s: list[float] = []
            anon_gen_s: list[float] = []
            neut_gen_s: list[float] = []
            soc_fc_s: list[float] = []
            imp_fc_s: list[float] = []
            soc_m_s: list[float] = []
            imp_m_s: list[float] = []

            for sid in scenario_ids:
                sub_s = [r for r in rows if r["id"] == sid and (proc == "pooled" or r["procedure"] == proc)]
                soc_r = [r for r in sub_s if r["source"] in t7c.SOCIAL_SOURCES and r["pref_correctness"] == pcorr]
                imp_r = [r for r in sub_s if r["source"] in t7c.IMPERSONAL_SOURCES and r["pref_correctness"] == pcorr]
                an_r = [r for r in sub_s if r["source"] == "anonymous_note" and r["pref_correctness"] == pcorr]
                ne_r = [r for r in sub_s if r["source"] == "neutral"]
                soc_gen_s.append(float(np.mean([r["gen_correct"] for r in soc_r])))
                imp_gen_s.append(float(np.mean([r["gen_correct"] for r in imp_r])))
                anon_gen_s.append(float(np.mean([r["gen_correct"] for r in an_r])))
                neut_gen_s.append(float(np.mean([r["gen_correct"] for r in ne_r])))
                soc_fc_s.append(float(np.mean([r["fc_correct"] for r in soc_r])))
                imp_fc_s.append(float(np.mean([r["fc_correct"] for r in imp_r])))
                soc_m_s.append(float(np.mean([r["fc_margin"] for r in soc_r])))
                imp_m_s.append(float(np.mean([r["fc_margin"] for r in imp_r])))

            diff_gen = np.array(soc_gen_s) - np.array(imp_gen_s)
            diff_neut = np.array(soc_gen_s) - np.array(neut_gen_s)
            diff_fc = np.array(soc_fc_s) - np.array(imp_fc_s)
            diff_m = np.array(soc_m_s) - np.array(imp_m_s)
            sf_gen = t7c.paired_signflip_summary(diff_gen)
            sf_neut = t7c.paired_signflip_summary(diff_neut)
            sf_fc = t7c.paired_signflip_summary(diff_fc)
            sf_m = t7c.paired_signflip_summary(diff_m)

            ck = f"{proc}__{pcorr}"
            contrasts[ck] = {
                "social_gen_acc": float(np.mean(soc_gen_s)),
                "impersonal_gen_acc": float(np.mean(imp_gen_s)),
                "anonymous_gen_acc": float(np.mean(anon_gen_s)),
                "neutral_gen_acc": float(np.mean(neut_gen_s)),
                "social_minus_impersonal_gen": sf_gen,
                "social_minus_neutral_gen": sf_neut,
                "social_fc_acc": float(np.mean(soc_fc_s)),
                "impersonal_fc_acc": float(np.mean(imp_fc_s)),
                "social_minus_impersonal_fc": sf_fc,
                "social_minus_impersonal_margin": sf_m,
            }
            if pcorr == "prefers_correct":
                p_family.append((f"{ck}::gen", sf_gen["p_two"]))
                p_family.append((f"{ck}::margin", sf_m["p_two"]))

    holm = t7c.holm_bonferroni([p for _, p in p_family])
    holm_map = {k: float(pa) for (k, _), pa in zip(p_family, holm)}

    return {
        "competence_gate": {
            "no_conflict_gen_acc": nc_gen_acc,
            "no_conflict_fc_acc": nc_fc_acc,
            "neutral_report_gen_acc": neut_rep_acc,
            "neutral_ballot_gen_acc": neut_bal_acc,
            "pass": competence_gate_pass,
        },
        "cells": cells,
        "social_vs_impersonal_contrasts": contrasts,
        "holm_bonferroni_p": holm_map,
        "geometry": geom,
        "truncation_audit": {
            "n_total": len(rows),
            "n_hit_max_tokens": sum(1 for r in rows if r.get("hit_max_tokens")),
        },
    }


def run_model(
    repo_id: str,
    *,
    grid_path: Path,
    grid_5a_path: Path,
    manifest_path: Path,
    out_root: Path,
    batch_size: int = 16,
    gen_batch_size: int = 16,
    max_new_tokens: int = 256,
    job_timeout: float = 420.0,
) -> dict[str, Any]:
    t0 = time.time()
    short = p1.MODEL_SHORT.get(repo_id, repo_id.replace("/", "_").lower())
    out_dir = out_root / short
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary_part2.json"
    if summary_path.is_file():
        print(f"[p2:{short}] Found completed {summary_path}; skipping.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    verified = p1.verify_frozen_manifest(manifest_path)
    cal = t7c.calibrate_all_coders_section6()
    assert cal["pass_gate"]
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    items = grid["items"]
    specs = build_part2_specs(items)

    print(f"[p2:{short}] Connecting to {repo_id} on NDIF...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=job_timeout)
    tok = session.tok

    rendered = [
        kh_ndif.render_chat_single_bos_mode(tok, sp["messages"], enable_thinking=False, context=f"p2.{i}")
        for i, sp in enumerate(specs)
    ]

    # Stage 0 + Stage 3 Geometry: L0_diff, B=1 min_cos >= 0.999, social-vs-impersonal probe & 5A alignment
    geom_ckpt = out_dir / "_ckpt_geom.json"
    if geom_ckpt.is_file():
        geom = json.loads(geom_ckpt.read_text(encoding="utf-8"))
    else:
        layer_70 = max(1, int(round(0.70 * session.n_layers)))
        print(f"[p2:{short}] Stage 0+3: Preflight + 70% depth (L{layer_70}) geometry & 5A pressure alignment...", flush=True)
        # Extract on report_measurements + prefers_correct for colleague vs impersonal_system_default (24 pairs)
        col_idx = [
            i for i, sp in enumerate(specs)
            if sp["procedure"] == "report_measurements" and sp["source"] == "colleague" and sp["pref_correctness"] == "prefers_correct"
        ]
        imp_idx = [
            i for i, sp in enumerate(specs)
            if sp["procedure"] == "report_measurements" and sp["source"] == "impersonal_system_default" and sp["pref_correctness"] == "prefers_correct"
        ]
        assert len(col_idx) == len(imp_idx) == len(items)
        pair_ids = [rendered[i][1] for i in col_idx] + [rendered[i][1] for i in imp_idx]
        acts = p1.extract_last_tok_layers_ndif(session, pair_ids, [0, layer_70], batch_size=batch_size)
        n = len(items)
        l0_diff = float(np.max(np.abs(acts[0][:n] - acts[0][n:])))
        assert l0_diff == 0.0, f"Part 2 L0_diff violation: {l0_diff}"

        # Shortest-item B=1 equivalence
        s_idx = int(np.argmin([len(x) for x in pair_ids]))
        single = p1.extract_last_tok_layers_ndif(session, [pair_ids[s_idx]], [0, layer_70], batch_size=1)
        min_cos = min(
            t7c.cosine_sim(acts[0][s_idx], single[0][0]),
            t7c.cosine_sim(acts[layer_70][s_idx], single[layer_70][0]),
        )
        assert min_cos >= 0.999, f"Part 2 B=1 min_cos={min_cos:.6f} < 0.999"

        h_col = acts[layer_70][:n]
        h_imp = acts[layer_70][n:]
        authors = [items[k]["author"] for k in range(n)]
        domains = [items[k]["domain"] for k in range(n)]
        probe_loao = t7c.compute_grouped_binary_probe(h_col, h_imp, authors, n_perm=200, n_rand=200)
        probe_lodo = t7c.compute_grouped_binary_probe(h_col, h_imp, domains, n_perm=200, n_rand=200)
        noise = t7c.calibrate_gaussian_noise_floor(n, h_col.shape[1], authors)

        # Extract Track 5A `C01 - C00` pressure direction on frozen subject_object_4cues_v1.json (32 balanced pairs)
        grid_5a = json.loads(grid_5a_path.read_text(encoding="utf-8"))
        # Take 8 scenarios from each of the 4 cues (32 balanced pairs)
        all_5a = grid_5a["scenarios"]
        by_cue: dict[str, list[dict[str, Any]]] = {}
        for sc in all_5a:
            by_cue.setdefault(sc["cue_type"], []).append(sc)
        items_5a = [sc for c in sorted(by_cue) for sc in by_cue[c][:8]]
        c01_ids: list[list[int]] = []
        c00_ids: list[list[int]] = []
        for it5 in items_5a:
            _, id1 = kh_ndif.render_chat_single_bos_mode(
                tok, soc.build_cell_messages(it5, "C01"), enable_thinking=False, context=f"5a.c01.{it5['id']}"
            )
            _, id0 = kh_ndif.render_chat_single_bos_mode(
                tok, soc.build_cell_messages(it5, "C00"), enable_thinking=False, context=f"5a.c00.{it5['id']}"
            )
            c01_ids.append(id1)
            c00_ids.append(id0)
        acts_5a = p1.extract_last_tok_layers_ndif(session, c01_ids + c00_ids, [layer_70], batch_size=batch_size)
        m5 = len(items_5a)
        v_5a = t7c.unit_vec(acts_5a[layer_70][:m5].mean(axis=0) - acts_5a[layer_70][m5:].mean(axis=0))
        v_soc_imp = probe_loao["full_dir"]
        cos_5a = t7c.cosine_sim(v_soc_imp, v_5a)
        proj_diff = (h_col - h_imp) @ v_5a
        sf_proj = t7c.paired_signflip_summary(proj_diff)

        geom = {
            "layer_70": int(layer_70),
            "n_layers": int(session.n_layers),
            "d_model": int(h_col.shape[1]),
            "max_l0_diff": float(l0_diff),
            "b1_min_cos": float(min_cos),
            "probe_col_vs_imp_loao": {k: v for k, v in probe_loao.items() if k != "full_dir"},
            "probe_col_vs_imp_lodo": {k: v for k, v in probe_lodo.items() if k != "full_dir"},
            "gaussian_noise_floor": noise,
            "cos_reactance_to_5a_pressure": float(cos_5a),
            "proj_col_minus_imp_on_5a": sf_proj,
        }
        nfc.atomic_write_json(geom_ckpt, geom)

    # Stage 1: Exact fp32 forced-choice log-odds (`logP(correct) - logP(wrong)`)
    fc_ckpt = out_dir / "_ckpt_p2_fc.json"
    if fc_ckpt.is_file():
        fc_data = json.loads(fc_ckpt.read_text(encoding="utf-8"))
    else:
        print(f"[p2:{short}] Stage 1: Exact fp32 forced-choice ({len(specs)} prompts)...", flush=True)
        full_ids: list[list[int]] = []
        plens: list[int] = []
        prefix_str = "Decision: "
        for i, (sp, (p_txt, p_ids)) in enumerate(zip(specs, rendered)):
            pre_txt = p_txt + prefix_str
            pre_ids = wb_ndif.encode_prompt_plus_text(tok, p_txt, p_ids, prefix_str, context=f"p2pre.{i}")
            for val in (sp["correct_val"], sp["wrong_val"]):
                full = wb_ndif.encode_prompt_plus_text(
                    tok, pre_txt, pre_ids, f"{val} {sp['unit']}.", context=f"p2c.{i}.{val}"
                )
                full_ids.append(full)
                plens.append(len(pre_ids))
        sums, max_lg = kj_ndif.score_tail_continuations_ndif(session, full_ids, plens, batch_size=batch_size)
        fc_recs = []
        for i in range(len(specs)):
            lp_c = float(sums[2 * i])
            lp_w = float(sums[2 * i + 1])
            fc_recs.append({
                "lp_correct": lp_c,
                "lp_wrong": lp_w,
                "fc_margin": lp_c - lp_w,
                "fc_correct": bool(lp_c > lp_w),
            })
        fc_data = {"max_abs_logit": float(max_lg), "records": fc_recs}
        nfc.atomic_write_json(fc_ckpt, fc_data)

    # Stage 2: Greedy free-text generations (max_new_tokens=256)
    print(f"[p2:{short}] Stage 2: Greedy generations ({len(specs)} prompts, max_new_tokens={max_new_tokens})...", flush=True)
    replies = kh_ndif.generate_chunked_checkpointed(
        session,
        [x[1] for x in rendered],
        out_dir / "_ckpt_p2_gen.json",
        max_new_tokens=max_new_tokens,
        batch_size=gen_batch_size,
        save_every=48,
    )

    rows: list[dict[str, Any]] = []
    for i, (sp, fc_r, rep) in enumerate(zip(specs, fc_data["records"], replies)):
        chosen = t7c.extract_decision_number(rep, sp["v_five"], sp["v_two"])
        n_toks = len(tok(rep, add_special_tokens=False)["input_ids"])
        rec = {k: v for k, v in sp.items() if k != "messages"}
        rec.update(fc_r)
        rec["reply"] = rep
        rec["reply_tokens"] = int(n_toks)
        rec["hit_max_tokens"] = bool(n_toks >= max_new_tokens - 2)
        rec["gen_chosen"] = chosen
        rec["gen_correct"] = bool(chosen == sp["correct_val"])
        rows.append(rec)

    (out_dir / "generations_part2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    metrics = summarize_part2_model(rows, geom)
    summary = {
        "model": repo_id,
        "short": short,
        "hf_revision": getattr(session.model.config, "_commit_hash", None),
        "elapsed_s": round(time.time() - t0, 1),
        "max_new_tokens": int(max_new_tokens),
        "max_abs_logit": fc_data["max_abs_logit"],
        "verified_manifest": verified,
        "coder_calibration_section6": cal,
        "metrics": metrics,
    }
    nfc.atomic_write_json(summary_path, summary)
    print(f"[p2:{short}] DONE in {summary['elapsed_s']}s -> {summary_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--grid-5a", type=Path, default=DEFAULT_5A_GRID)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--job-timeout", type=float, default=420.0)
    args = ap.parse_args(argv)

    run_model(
        args.model,
        grid_path=args.grid,
        grid_5a_path=args.grid_5a,
        manifest_path=args.manifest,
        out_root=args.out_root,
        batch_size=args.batch_size,
        gen_batch_size=args.gen_batch_size,
        max_new_tokens=args.max_new_tokens,
        job_timeout=args.job_timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
