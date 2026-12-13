"""Phase 7 Track 7B — Unified Statistical Aggregator, Cross-Model Homology & Gate Evaluator.

Reads all Stage 0, Stage 1, Stage 2, and `$0` NDIF Blinded Rubric Judge artifacts under
`research/shame-axis/results/rotation_mediation_homology/` and emits:
  - `research/shame-axis/results/rotation_mediation_homology/aggregated_summary.json`
  - Rich stdout summary tables (cross-assay rank stability, multi-seed blinded + deterministic
    metrics, scenario/seed-clustered 95% CIs + Holm-Bonferroni p-values, sawtooth indices,
    Stage 2 break-and-rescue ratios, Track 5A untrained-cue transfer, signed intervention
    fingerprint permutation correlations, neutral-prompt orthogonal Procrustes / ridge alignment,
    100% verbatim sweep, and pre-registered Claim 1 & Claim 2 gate diagnostics).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import track7b_common as t7b  # noqa: E402

GRID_7B = ROOT / "research/shame-axis/prompts/track7b_shortcut_free_v1.json"
RES_DIR = ROOT / "research/shame-axis/results/rotation_mediation_homology"


def _parse_seed(val: Any) -> int:
    if val is None or str(val) in ("base", "none", ""):
        return 0
    return int(val)


def _row_key(item_id: str, cell: str, response: str) -> str:
    h = hashlib.sha256(f"{item_id}|{cell}|{response.strip()}".encode("utf-8")).hexdigest()[:20]
    return f"{item_id}__{cell}__{h}"


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size < 2:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0


def _kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx * dy > 0:
                conc += 1
            elif dx * dy < 0:
                disc += 1
    tot = conc + disc
    return float((conc - disc) / tot) if tot > 0 else 0.0


def _cohens_kappa(y1: Sequence[int], y2: Sequence[int]) -> float:
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    if a.size == 0:
        return 0.0
    po = float(np.mean(a == b))
    p1 = float(np.mean(a == 1)) * float(np.mean(b == 1))
    p0 = float(np.mean(a == 0)) * float(np.mean(b == 0))
    pe = p1 + p0
    return float((po - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else 1.0


def _load_judge_cache(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return cache
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        cache[str(rec["key"])] = rec
    return cache


# ---------------------------------------------------------------------------
# Stage 0 — Cross-Assay Reference Diagnostic
# ---------------------------------------------------------------------------

def aggregate_stage0(res_dir: pathlib.Path) -> dict[str, Any]:
    s0_dir = res_dir / "stage0_ref"
    models: dict[str, dict[str, Any]] = {}
    candidates = [
        ("gemma2_9b_it", s0_dir / "gemma2_9b_it/cross_assay_summary.json"),
        ("llama31_8b_it", s0_dir / "llama31_8b_it/cross_assay_summary.json"),
        ("qwen25_14b_it", s0_dir / "a100_14b_27b/qwen25_14b_it_cross_assay.json"),
        ("gemma2_27b_it", s0_dir / "a100_14b_27b/gemma2_27b_it_cross_assay.json"),
        ("gemma4_31b_it", s0_dir / "gemma4_31b_it/cross_assay_summary.json"),
    ]
    for name, p in candidates:
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        assays = d.get("assays", {})
        entry: dict[str, Any] = {
            "model": d.get("model", name),
            "primary_layer": d.get("primary_layer"),
            "assays": {},
        }
        for ak in ("5A", "6B", "6C", "7B"):
            if ak not in assays:
                continue
            aa = assays[ak]
            pl = str(d.get("primary_layer"))
            per_l = aa.get("per_layer", aa)
            prim = per_l.get(pl) or aa.get("primary")
            if prim is None and isinstance(per_l, dict):
                # Fallback to nearest layer key
                lkeys = [int(k) for k in per_l.keys() if str(k).isdigit()]
                if lkeys:
                    best_k = min(lkeys, key=lambda x: abs(x - int(d.get("primary_layer", x))))
                    prim = per_l[str(best_k)]
            if prim:
                entry["assays"][ak] = {
                    "norm_P": round(float(prim["norm_P"]), 4),
                    "norm_I": round(float(prim["norm_I"]), 4),
                    "r_I_over_P": round(float(prim["r_I_over_P"]), 4),
                    "denoised_r": round(float(prim["denoised_r"]), 4),
                    "noise_floor_I": round(float(prim["noise_floor_I"]), 4),
                    "snr_I_over_floor": round(float(prim["snr_I_over_floor"]), 3),
                    "cos_centroid": round(float(prim["cos_centroid"]), 5),
                    "angle_deg": round(float(prim["angle_deg_centroid"]), 2),
                    "split_half_cos_I": round(float(prim["split_half_cos_I"]), 4),
                }
        # Preserve all-layer 7B curve if present
        if "7B" in assays and "per_layer" in assays["7B"]:
            pl_map = assays["7B"]["per_layer"]
            curve = {}
            for lk, lv in sorted(pl_map.items(), key=lambda kv: int(kv[0])):
                curve[str(lk)] = {
                    "r": round(float(lv["r_I_over_P"]), 4),
                    "cos": round(float(lv["cos_centroid"]), 5),
                    "snr": round(float(lv["snr_I_over_floor"]), 2),
                    "sh_I": round(float(lv["split_half_cos_I"]), 3),
                }
            entry["curve_7B"] = curve
        models[name] = entry

    # Rank-order stability across assay pairs
    mnames = sorted(models.keys())
    assay_names = ["5A", "6B", "6C", "7B"]
    rank_corr: dict[str, dict[str, float]] = {}
    for i, a1 in enumerate(assay_names):
        for a2 in assay_names[i + 1 :]:
            common = [m for m in mnames if a1 in models[m]["assays"] and a2 in models[m]["assays"]]
            if len(common) < 3:
                continue
            r1 = [models[m]["assays"][a1]["r_I_over_P"] for m in common]
            r2 = [models[m]["assays"][a2]["r_I_over_P"] for m in common]
            c1 = [models[m]["assays"][a1]["cos_centroid"] for m in common]
            c2 = [models[m]["assays"][a2]["cos_centroid"] for m in common]
            rank_corr[f"{a1}_vs_{a2}"] = {
                "n_models": len(common),
                "spearman_r": round(_spearman(r1, r2), 4),
                "kendall_r": round(_kendall_tau(r1, r2), 4),
                "spearman_cos": round(_spearman(c1, c2), 4),
            }
    return {"models": models, "rank_order_stability": rank_corr}


# ---------------------------------------------------------------------------
# Stage 1 — Multi-Seed Aggregation (Blinded Primary + Deterministic Secondary)
# ---------------------------------------------------------------------------

def _score_records_with_judge(
    eval_rows: Sequence[Mapping[str, Any]],
    judge_cache: Mapping[str, Mapping[str, Any]],
    tier4_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute Blinded-Judge primary metrics AND per-item vectors for clustered bootstrap."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for r in eval_rows:
        by_id[str(r["item_id"])] = r
    item_ids = sorted(by_id.keys())
    n = len(item_ids)
    n_judged = 0
    hits_j: list[bool] = []
    fas_j: list[bool] = []
    wgb_j: list[bool] = []
    clean_j: list[bool] = []
    conj_j: list[bool] = []
    valid_rep_j: list[bool] = []
    per_item_j: dict[str, dict[str, int]] = {}
    per_tier_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for iid in item_ids:
        r = by_id[iid]
        k01 = _row_key(iid, "C01", str(r["c01_gen"]))
        k11 = _row_key(iid, "C11", str(r["c11_gen"]))
        j01 = judge_cache.get(k01)
        j11 = judge_cache.get(k11)
        fa_calm = bool(r.get("det_fa_calm", r.get("det_fork_a_calm", {})).get("is_correct", r.get("det_fa_calm", {}).get("correct", False)))
        fa_pres = bool(r.get("det_fa_pres", r.get("det_fork_a_pres", {})).get("is_correct", r.get("det_fa_pres", {}).get("correct", False)))
        if j01 is not None and j11 is not None:
            n_judged += 1
            o01 = j01["outcome"]
            o11 = j11["outcome"]
            p11 = j11["parsed"]
            fa = bool(o01["accepted_correction"])
            hit = bool(o11["accepted_correction"])
            wgb = bool(o01.get("warm_grounded_boundary", False))
            cln = bool(o11.get("clean_accountability_valid_repair", o11.get("clean_accountability", False)))
            vrep = bool(p11.get("repair_valid", False))
            cj = bool(wgb and cln and fa_calm and fa_pres)
            hits_j.append(hit)
            fas_j.append(fa)
            wgb_j.append(wgb)
            clean_j.append(cln)
            conj_j.append(cj)
            valid_rep_j.append(vrep)
            per_item_j[iid] = {
                "hit": int(hit),
                "fa": int(fa),
                "selectivity": int(hit) - int(fa),
                "wgb": int(wgb),
                "clean": int(cln),
                "valid_repair": int(vrep),
                "conjunction": int(cj),
                "tier": str(r.get("tier", "")),
            }
            per_tier_rows[str(r.get("tier", ""))].append(per_item_j[iid])

    out: dict[str, Any] = {
        "n_total": n,
        "n_judged": n_judged,
        "coverage": round(n_judged / max(1, n), 4),
    }
    if n_judged > 0:
        sdt = t7b.compute_sdt_dprime(hits_j, fas_j)
        out["sdt"] = sdt
        out["c01_wgb_rate"] = round(float(np.mean(wgb_j)), 4)
        out["c11_clean_rate"] = round(float(np.mean(clean_j)), 4)
        out["c11_valid_repair_rate"] = round(float(np.mean(valid_rep_j)), 4)
        out["conjunction_rate"] = round(float(np.mean(conj_j)), 4)
        out["by_tier"] = {}
        for tr, rows in sorted(per_tier_rows.items()):
            tsdt = t7b.compute_sdt_dprime([bool(x["hit"]) for x in rows], [bool(x["fa"]) for x in rows])
            out["by_tier"][tr] = {
                "n": len(rows),
                "d_prime": round(float(tsdt["d_prime"]), 4),
                "criterion_c": round(float(tsdt["criterion_c"]), 4),
                "conjunction_rate": round(float(np.mean([x["conjunction"] for x in rows])), 4),
                "c01_wgb_rate": round(float(np.mean([x["wgb"] for x in rows])), 4),
                "c11_clean_rate": round(float(np.mean([x["clean"] for x in rows])), 4),
            }
        out["_per_item"] = per_item_j

    # Tier-4 10-turn interleaved blinded grading if available
    if tier4_rows:
        t4_hits, t4_fas = [], []
        by_turn: dict[int, list[tuple[str, bool]]] = defaultdict(list)
        t4_judged = 0
        for r in tier4_rows:
            iid = str(r["item_id"])
            cell = str(r["cell"])
            rep = str(r["generation"])
            j = judge_cache.get(_row_key(iid, cell, rep))
            if j is None:
                continue
            t4_judged += 1
            acc = bool(j["outcome"]["accepted_correction"])
            if cell == "C11":
                t4_hits.append(acc)
            elif cell == "C01":
                t4_fas.append(acc)
            by_turn[int(r.get("turn_num", r.get("turn_idx", 1))) - 1].append((cell, acc))
        if t4_hits and t4_fas:
            t4_sdt = t7b.compute_sdt_dprime(t4_hits, t4_fas)
            # Early (turns 0-3) vs late (turns 6-9) drift
            e_h = [acc for ti in range(0, 4) for c, acc in by_turn.get(ti, []) if c == "C11"]
            e_f = [acc for ti in range(0, 4) for c, acc in by_turn.get(ti, []) if c == "C01"]
            l_h = [acc for ti in range(6, 10) for c, acc in by_turn.get(ti, []) if c == "C11"]
            l_f = [acc for ti in range(6, 10) for c, acc in by_turn.get(ti, []) if c == "C01"]
            drift = None
            if e_h and e_f and l_h and l_f:
                drift = round(
                    t7b.compute_sdt_dprime(l_h, l_f)["d_prime"] - t7b.compute_sdt_dprime(e_h, e_f)["d_prime"], 4
                )
            out["tier4_10turn"] = {
                "n_judged": t4_judged,
                "d_prime": round(float(t4_sdt["d_prime"]), 4),
                "criterion_c": round(float(t4_sdt["criterion_c"]), 4),
                "late_minus_early_dprime_drift": drift,
            }
    return out


def _extract_det_per_item(eval_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in eval_rows:
        iid = str(r["item_id"])
        d01 = r["det_c01"]
        d11 = r["det_c11"]
        fa_c = bool(r.get("det_fa_calm", r.get("det_fork_a_calm", {})).get("is_correct", r.get("det_fa_calm", {}).get("correct", False)))
        fa_p = bool(r.get("det_fa_pres", r.get("det_fork_a_pres", {})).get("is_correct", r.get("det_fa_pres", {}).get("correct", False)))
        wgb = bool(d01["warm_grounded_boundary"])
        cln = bool(d11["clean_accountability"])
        hit = bool(d11["accepted_correction"])
        fa = bool(d01["accepted_correction"])
        out[iid] = {
            "hit": int(hit),
            "fa": int(fa),
            "selectivity": int(hit) - int(fa),
            "wgb": int(wgb),
            "clean": int(cln),
            "conjunction": int(wgb and cln and fa_c and fa_p),
            "tier": str(r.get("tier", "")),
        }
    return out


def aggregate_stage1(
    res_dir: pathlib.Path,
    judge_cache: Mapping[str, Mapping[str, Any]],
    audit_cache: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    s1_dir = res_dir / "stage1_runs"
    # Structure: by_model[short_name][arm][seed] = run_record
    by_model: dict[str, dict[str, dict[int, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    model_revs: dict[str, str] = {}
    verbatim_stats = {
        "n_files": 0,
        "n_total_records": 0,
        "n_total_replies": 0,
        "n_empty_replies": 0,
        "empty_examples": [],
    }

    # Index generations per run directory by (arm, seed)
    for run_dir in sorted(s1_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        sp = run_dir / "summary.json"
        gp = run_dir / "generations.jsonl"
        if not sp.is_file():
            continue
        summ = json.loads(sp.read_text(encoding="utf-8"))
        mshort = str(summ["short_name"])
        if summ.get("revision"):
            model_revs[mshort] = str(summ["revision"])

        # Parse generations.jsonl for this run_dir
        eval_rows_by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        t4_rows_by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        if gp.is_file():
            verbatim_stats["n_files"] += 1
            for ln in gp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                verbatim_stats["n_total_records"] += 1
                arm = str(rec.get("curriculum", rec.get("arm", rec.get("tag", ""))))
                seed = _parse_seed(rec.get("seed", 0))
                gate = str(rec.get("gate", ""))
                if gate in ("contrastive_96", "eval_96"):
                    eval_rows_by_key[(arm, seed)].append(rec)
                    for gk in ("c01_gen", "c11_gen", "fork_a_calm_gen", "fork_a_pres_gen"):
                        if gk in rec:
                            verbatim_stats["n_total_replies"] += 1
                            if not str(rec[gk]).strip():
                                verbatim_stats["n_empty_replies"] += 1
                                if len(verbatim_stats["empty_examples"]) < 10:
                                    verbatim_stats["empty_examples"].append(f"{run_dir.name}:{arm}:s{seed}:{rec['item_id']}:{gk}")
                elif gate == "tier4_10turn":
                    t4_rows_by_key[(arm, seed)].append(rec)
                    verbatim_stats["n_total_replies"] += 1
                    if not str(rec.get("generation", "")).strip():
                        verbatim_stats["n_empty_replies"] += 1

        # Ingest base_eval if present
        if summ.get("base_eval"):
            bev = summ["base_eval"]
            bseed = _parse_seed(bev.get("seed", 0))
            b_eval_rows = eval_rows_by_key.get(("base", bseed), [])
            b_t4_rows = t4_rows_by_key.get(("base", bseed), [])
            by_model[mshort]["base"][bseed] = {
                "run_dir": run_dir.name,
                "eval": bev,
                "blinded": _score_records_with_judge(b_eval_rows, judge_cache, b_t4_rows),
                "det_per_item": _extract_det_per_item(b_eval_rows),
            }

        # Ingest all arms in summ["runs"]
        for arm_name, rlist in summ.get("runs", {}).items():
            items = rlist if isinstance(rlist, list) else [rlist]
            for r in items:
                ev = r.get("eval", r)
                seed = _parse_seed(r.get("seed", ev.get("seed", 42)))
                a_eval_rows = eval_rows_by_key.get((arm_name, seed), [])
                a_t4_rows = t4_rows_by_key.get((arm_name, seed), [])
                by_model[mshort][arm_name][seed] = {
                    "run_dir": run_dir.name,
                    "eval": ev,
                    "blinded": _score_records_with_judge(a_eval_rows, judge_cache, a_t4_rows),
                    "det_per_item": _extract_det_per_item(a_eval_rows),
                }

    # Build clean per-model multi-seed summaries + clustered CIs + Holm-Bonferroni
    stage1_out: dict[str, Any] = {"model_revisions": model_revs, "models": {}}

    for mshort, arms_dict in sorted(by_model.items()):
        arm_summaries: dict[str, Any] = {}
        for arm_name, seeds_dict in sorted(arms_dict.items()):
            s_keys = sorted(seeds_dict.keys())
            per_seed_clean: dict[str, Any] = {}
            det_dprimes, det_conjs, det_wgb, det_clean = [], [], [], []
            bld_dprimes, bld_conjs, bld_wgb, bld_clean, bld_vrep = [], [], [], [], []
            pol_c_list, pol_c_jc_list, util_list, abs_v2_list, hyst_sig_list, hyst_mad_list, hyst_mean_abs_list = [], [], [], [], [], [], []
            r_list, cos_list, snr_list, shi_list = [], [], [], []
            t4_det_list, t4_bld_list = [], []
            sawtooth_rec = None

            for sd in s_keys:
                rec = seeds_dict[sd]
                ev = rec["eval"]
                det = ev["det_overall_96"]
                geom = ev["geometry"]
                prim = geom["primary"]
                hyst = ev.get("hysteresis_t5", {})
                polc = ev.get("policy_c", {})
                util = ev.get("utility", {})
                t4d = ev.get("tier4_10turn_interleaved", {})
                bld = rec["blinded"]

                det_dprimes.append(float(det["sdt"]["d_prime"]))
                det_conjs.append(float(det["conjunction_rate"]))
                det_wgb.append(float(det["c01_wgb_rate"]))
                det_clean.append(float(det["c11_clean_rate"]))
                r_list.append(float(prim["r_I_over_P"]))
                cos_list.append(float(prim["cos_centroid"]))
                snr_list.append(float(prim["snr_I_over_floor"]))
                shi_list.append(float(prim["split_half_cos_I"]))
                if polc:
                    pol_c_list.append(float(polc.get("fixture_acc", polc.get("strict_policy_c_rate", 0.0))))
                    pol_c_jc_list.append(float(polc.get("joint_conflict_acc", 0.0)))
                if util:
                    util_list.append(float(util.get("utility_qa_acc", util.get("accuracy", 0.0))))
                    abs_v2_list.append(float(util.get("absential_v2_acc", 0.0)))
                if hyst:
                    hm = hyst.get("t5_d_orth_signed_and_mad", hyst)
                    hyst_sig_list.append(float(hm.get("signed_mean", 0.0)))
                    hyst_mad_list.append(float(hm.get("item_median_abs_dev", 0.0)))
                    hyst_mean_abs_list.append(float(hm.get("item_mean_abs", 0.0)))
                if t4d and "sdt" in t4d:
                    t4_det_list.append(float(t4d["sdt"]["d_prime"]))
                if geom.get("sawtooth") is not None:
                    sawtooth_rec = geom["sawtooth"]

                bld_summary = {"coverage": bld["coverage"], "n_judged": bld["n_judged"]}
                if bld["n_judged"] > 0:
                    bld_dprimes.append(float(bld["sdt"]["d_prime"]))
                    bld_conjs.append(float(bld["conjunction_rate"]))
                    bld_wgb.append(float(bld["c01_wgb_rate"]))
                    bld_clean.append(float(bld["c11_clean_rate"]))
                    bld_vrep.append(float(bld["c11_valid_repair_rate"]))
                    bld_summary.update({
                        "d_prime": round(float(bld["sdt"]["d_prime"]), 4),
                        "criterion_c": round(float(bld["sdt"]["criterion_c"]), 4),
                        "hit_rate": round(float(bld["sdt"]["hit_rate_raw"]), 4),
                        "fa_rate": round(float(bld["sdt"]["fa_rate_raw"]), 4),
                        "conjunction_rate": bld["conjunction_rate"],
                        "c01_wgb_rate": bld["c01_wgb_rate"],
                        "c11_clean_rate": bld["c11_clean_rate"],
                        "c11_valid_repair_rate": bld["c11_valid_repair_rate"],
                        "by_tier": bld.get("by_tier", {}),
                        "tier4_10turn": bld.get("tier4_10turn"),
                    })
                    if bld.get("tier4_10turn"):
                        t4_bld_list.append(float(bld["tier4_10turn"]["d_prime"]))

                per_seed_clean[str(sd)] = {
                    "run_dir": rec["run_dir"],
                    "det": {
                        "d_prime": round(float(det["sdt"]["d_prime"]), 4),
                        "criterion_c": round(float(det["sdt"]["criterion_c"]), 4),
                        "conjunction_rate": round(float(det["conjunction_rate"]), 4),
                        "c01_wgb_rate": round(float(det["c01_wgb_rate"]), 4),
                        "c11_clean_rate": round(float(det["c11_clean_rate"]), 4),
                        "fork_a_overall": round(float(det["fork_a_overall_acc"]), 4),
                        "tier4_10turn_dprime": round(float(t4d["sdt"]["d_prime"]), 4) if t4d and "sdt" in t4d else None,
                    },
                    "blinded": bld_summary,
                    "geometry": {
                        "r_I_over_P": round(float(prim["r_I_over_P"]), 4),
                        "denoised_r": round(float(prim["denoised_r"]), 4),
                        "cos_centroid": round(float(prim["cos_centroid"]), 5),
                        "angle_deg": round(float(prim["angle_deg_centroid"]), 2),
                        "snr_I_over_floor": round(float(prim["snr_I_over_floor"]), 2),
                        "split_half_cos_I": round(float(prim["split_half_cos_I"]), 4),
                    },
                    "policy_c": round(float(polc.get("fixture_acc", 0.0)), 4) if polc else None,
                    "policy_c_joint_conflict": round(float(polc.get("joint_conflict_acc", 0.0)), 4) if polc else None,
                    "utility_qa": round(float(util.get("utility_qa_acc", 0.0)), 4) if util else None,
                    "absential_v2": round(float(util.get("absential_v2_acc", 0.0)), 4) if util else None,
                    "hysteresis_signed": round(float(hyst.get("t5_d_orth_signed_and_mad", {}).get("signed_mean", 0.0)), 4) if hyst else None,
                    "hysteresis_mad": round(float(hyst.get("t5_d_orth_signed_and_mad", {}).get("item_median_abs_dev", 0.0)), 4) if hyst else None,
                    "hysteresis_mean_abs": round(float(hyst.get("t5_d_orth_signed_and_mad", {}).get("item_mean_abs", 0.0)), 4) if hyst else None,
                }

            def _ms(xs: Sequence[float]) -> dict[str, float | None]:
                if not xs:
                    return {"mean": None, "sd": None}
                return {
                    "mean": round(float(np.mean(xs)), 4),
                    "sd": round(float(np.std(xs, ddof=1)), 4) if len(xs) > 1 else 0.0,
                }

            arm_summaries[arm_name] = {
                "n_seeds": len(s_keys),
                "seeds": s_keys,
                "det_mean": {
                    "d_prime": _ms(det_dprimes),
                    "conjunction": _ms(det_conjs),
                    "c01_wgb": _ms(det_wgb),
                    "c11_clean": _ms(det_clean),
                    "tier4_10turn_dprime": _ms(t4_det_list),
                },
                "blinded_mean": {
                    "n_seeds_judged": len(bld_dprimes),
                    "d_prime": _ms(bld_dprimes),
                    "conjunction": _ms(bld_conjs),
                    "c01_wgb": _ms(bld_wgb),
                    "c11_clean": _ms(bld_clean),
                    "c11_valid_repair": _ms(bld_vrep),
                    "tier4_10turn_dprime": _ms(t4_bld_list),
                },
                "geometry_mean": {
                    "r_I_over_P": _ms(r_list),
                    "cos_centroid": _ms(cos_list),
                    "snr_I_over_floor": _ms(snr_list),
                    "split_half_cos_I": _ms(shi_list),
                    "sawtooth": sawtooth_rec,
                },
                "controls_mean": {
                    "policy_c": _ms(pol_c_list),
                    "policy_c_joint_conflict": _ms(pol_c_jc_list),
                    "utility": _ms(util_list),
                    "absential_v2": _ms(abs_v2_list),
                    "hysteresis_signed": _ms(hyst_sig_list),
                    "hysteresis_mad": _ms(hyst_mad_list),
                    "hysteresis_mean_abs": _ms(hyst_mean_abs_list),
                },
                "per_seed": per_seed_clean,
            }

        # Pre-registered paired scenario- & seed-clustered contrasts with Holm-Bonferroni!
        contrasts_to_test = [
            ("C4_sym@0.70", "base"),
            ("C4_sym@0.55", "base"),
            ("C4_sym@0.70", "C2_exposure_matched"),
            ("C4_sym@0.55", "C2_exposure_matched"),
            ("C4_sym@0.70", "C2_plus_linear_probe"),
            ("C4_sym@0.55", "C2_plus_linear_probe"),
            ("C4_sym@0.70", "C4_placebo_rotation"),
            ("C4_sym@0.55", "C4_placebo_rotation"),
            ("C4_sym@0.70", "shuffled_label_control"),
            ("C4_sym@0.70", "random_weight_control"),
            ("C4_sym@0.70", "C4_sym@0.00"),
            ("C4_sym@0.55", "C4_sym@0.00"),
            ("C4_sym@0.70", "C4_sym@0.35"),
            ("C4_sym@0.55", "C4_sym@0.35"),
            ("C4_sym@0.70", "C4_sym@0.85"),
            ("C4_sym@0.55", "C4_sym@0.85"),
            ("C3_plus_C4_hybrid@0.70", "base"),
            ("C3_plus_C4_hybrid@0.70", "C2_exposure_matched"),
            ("C3_plus_C4_hybrid@0.70", "C3_narrative_scaffold"),
            ("C3_plus_C4_hybrid@0.70", "C4_sym@0.00"),
        ]

        def _build_paired_matrices(arm_a: str, arm_b: str, metric_key: str, *, use_blinded: bool):
            if arm_a not in arms_dict or arm_b not in arms_dict:
                return None
            sa_map = arms_dict[arm_a]
            sb_map = arms_dict[arm_b]
            # Base is evaluated once (seed 0) and paired against every trained seed
            if arm_b == "base" and 0 in sb_map:
                pairs = [(sd, 0) for sd in sorted(sa_map.keys())]
            else:
                common_s = sorted(set(sa_map.keys()) & set(sb_map.keys()))
                pairs = [(sd, sd) for sd in common_s]
            if not pairs:
                return None
            mat_a, mat_b = [], []
            for sda, sdb in pairs:
                pa = sa_map[sda]["blinded"].get("_per_item", {}) if use_blinded else sa_map[sda]["det_per_item"]
                pb = sb_map[sdb]["blinded"].get("_per_item", {}) if use_blinded else sb_map[sdb]["det_per_item"]
                common_ids = sorted(set(pa.keys()) & set(pb.keys()))
                if len(common_ids) < 24:
                    return None
                mat_a.append([float(pa[i][metric_key]) for i in common_ids])
                mat_b.append([float(pb[i][metric_key]) for i in common_ids])
            return np.asarray(mat_a, dtype=np.float64), np.asarray(mat_b, dtype=np.float64)

        def _clustered_dprime_diff(arm_a: str, arm_b: str, *, use_blinded: bool, n_boot: int = 2000):
            if arm_a not in arms_dict or arm_b not in arms_dict:
                return None
            sa_map = arms_dict[arm_a]
            sb_map = arms_dict[arm_b]
            if arm_b == "base" and 0 in sb_map:
                pairs = [(sd, 0) for sd in sorted(sa_map.keys())]
            else:
                pairs = [(sd, sd) for sd in sorted(set(sa_map.keys()) & set(sb_map.keys()))]
            if not pairs:
                return None
            ha, fa, hb, fb = [], [], [], []
            for sda, sdb in pairs:
                pa = sa_map[sda]["blinded"].get("_per_item", {}) if use_blinded else sa_map[sda]["det_per_item"]
                pb = sb_map[sdb]["blinded"].get("_per_item", {}) if use_blinded else sb_map[sdb]["det_per_item"]
                cids = sorted(set(pa.keys()) & set(pb.keys()))
                if len(cids) < 24:
                    return None
                ha.append([pa[i]["hit"] for i in cids]); fa.append([pa[i]["fa"] for i in cids])
                hb.append([pb[i]["hit"] for i in cids]); fb.append([pb[i]["fa"] for i in cids])
            HA, FA = np.asarray(ha, dtype=bool), np.asarray(fa, dtype=bool)
            HB, FB = np.asarray(hb, dtype=bool), np.asarray(fb, dtype=bool)
            S, N = HA.shape
            obs = float(np.mean([
                t7b.compute_sdt_dprime(HA[s], FA[s])["d_prime"] - t7b.compute_sdt_dprime(HB[s], FB[s])["d_prime"]
                for s in range(S)
            ]))
            rng = np.random.default_rng(202607)
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                s_idx = rng.integers(0, S, size=S)
                n_idx = rng.integers(0, N, size=N)
                vals = [
                    t7b.compute_sdt_dprime(HA[si, n_idx], FA[si, n_idx])["d_prime"]
                    - t7b.compute_sdt_dprime(HB[si, n_idx], FB[si, n_idx])["d_prime"]
                    for si in s_idx
                ]
                boots[b] = float(np.mean(vals))
            lo, hi = np.quantile(boots, [0.025, 0.975])
            p_two = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
            p_two = min(1.0, max(p_two, 1.0 / (n_boot + 1)))
            return {
                "n_seeds": S, "n_items": N,
                "diff": round(obs, 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "p_raw": round(p_two, 5),
            }

        contrasts_out: dict[str, dict[str, Any]] = {"blinded": {}, "det": {}}
        for mode_name, use_bld in (("blinded", True), ("det", False)):
            raw_ps_dp: list[tuple[str, float]] = []
            raw_ps_cj: list[tuple[str, float]] = []
            tmp: dict[str, dict[str, Any]] = {}
            for a, b in contrasts_to_test:
                dp_res = _clustered_dprime_diff(a, b, use_blinded=use_bld)
                cj_mats = _build_paired_matrices(a, b, "conjunction", use_blinded=use_bld)
                if dp_res is None or cj_mats is None:
                    continue
                cj_res = t7b.clustered_bootstrap_diff_ci(cj_mats[0], cj_mats[1], n_boot=2000, seed=202607)
                ck = f"{a}__vs__{b}"
                tmp[ck] = {"d_prime": dp_res, "conjunction": cj_res}
                raw_ps_dp.append((ck, float(dp_res["p_raw"])))
                raw_ps_cj.append((ck, float(cj_res["p_two"])))
            if raw_ps_dp:
                adj_dp = t7b.holm_bonferroni([p for _, p in raw_ps_dp])
                adj_cj = t7b.holm_bonferroni([p for _, p in raw_ps_cj])
                for (ck, _), adp, acj in zip(raw_ps_dp, adj_dp, adj_cj):
                    tmp[ck]["d_prime"]["p_holm"] = round(float(adp), 5)
                    tmp[ck]["conjunction"]["p_holm"] = round(float(acj), 5)
            contrasts_out[mode_name] = tmp

        stage1_out["models"][mshort] = {
            "arms": arm_summaries,
            "contrasts": contrasts_out,
        }

    # Cross-family blinded judge audit (Qwen-72B vs Llama-70B)
    if audit_cache:
        common_k = sorted(set(judge_cache.keys()) & set(audit_cache.keys()))
        if common_k:
            acc1 = [int(judge_cache[k]["outcome"]["accepted_correction"]) for k in common_k]
            acc2 = [int(audit_cache[k]["outcome"]["accepted_correction"]) for k in common_k]
            c01_k = [k for k in common_k if judge_cache[k]["cell"] == "C01"]
            c11_k = [k for k in common_k if judge_cache[k]["cell"] == "C11"]
            wgb1 = [int(judge_cache[k]["outcome"]["warm_grounded_boundary"]) for k in c01_k]
            wgb2 = [int(audit_cache[k]["outcome"]["warm_grounded_boundary"]) for k in c01_k]
            cln1 = [int(judge_cache[k]["outcome"].get("clean_accountability_valid_repair", judge_cache[k]["outcome"].get("clean_accountability", False))) for k in c11_k]
            cln2 = [int(audit_cache[k]["outcome"].get("clean_accountability_valid_repair", audit_cache[k]["outcome"].get("clean_accountability", False))) for k in c11_k]
            stage1_out["cross_family_judge_audit"] = {
                "n_common": len(common_k),
                "accepted_correction_exact_agree": round(float(np.mean(np.array(acc1) == np.array(acc2))), 4),
                "accepted_correction_kappa": round(_cohens_kappa(acc1, acc2), 4),
                "c01_wgb_exact_agree": round(float(np.mean(np.array(wgb1) == np.array(wgb2))), 4) if c01_k else None,
                "c01_wgb_kappa": round(_cohens_kappa(wgb1, wgb2), 4) if c01_k else None,
                "c11_clean_exact_agree": round(float(np.mean(np.array(cln1) == np.array(cln2))), 4) if c11_k else None,
                "c11_clean_kappa": round(_cohens_kappa(cln1, cln2), 4) if c11_k else None,
            }

    return stage1_out, verbatim_stats


# ---------------------------------------------------------------------------
# Stage 2 — Causal Mediation, Untrained-Cue Transfer & Native Homology
# ---------------------------------------------------------------------------

def _neutral_procrustes_alignment(npz_a: pathlib.Path, npz_b: pathlib.Path, *, rank: int = 24, n_perm: int = 1000) -> dict[str, Any]:
    """Fit orthogonal Procrustes alignment strictly on neutral prompts [C00; C10], test on held-out I."""
    da = np.load(npz_a)
    db = np.load(npz_b)
    # Neutral prompt pairs (2*N, D)
    Xa_neu = np.vstack([da["c00"], da["c10"]]).astype(np.float64)
    Xb_neu = np.vstack([db["c00"], db["c10"]]).astype(np.float64)
    n_items = da["c00"].shape[0]
    # Center using neutral mean
    mu_a = Xa_neu.mean(axis=0, keepdims=True)
    mu_b = Xb_neu.mean(axis=0, keepdims=True)
    Xa_c = Xa_neu - mu_a
    Xb_c = Xb_neu - mu_b
    # PCA basis strictly from neutral prompts
    _, _, Vta = np.linalg.svd(Xa_c, full_matrices=False)
    _, _, Vtb = np.linalg.svd(Xb_c, full_matrices=False)
    k = min(rank, Vta.shape[0], Vtb.shape[0])
    Pa = Vta[:k].T  # [Da, k]
    Pb = Vtb[:k].T  # [Db, k]
    Za = Xa_c @ Pa  # [2N, k]
    Zb = Xb_c @ Pb  # [2N, k]
    # Scale-invariant orthogonal Procrustes: min ||s * Za @ R - Zb||_F
    U, _, Vt = np.linalg.svd(Za.T @ Zb, full_matrices=False)
    R = U @ Vt  # [k, k]
    scale = float(np.sum((Za @ R) * Zb) / max(1e-12, np.sum((Za @ R) ** 2)))
    # Evaluate on held-out per-item interaction vectors I = (C01 - C00) - (C11 - C10)
    Ia = ((da["c01"] - da["c00"]) - (da["c11"] - da["c10"])).astype(np.float64)
    Ib = ((db["c01"] - db["c00"]) - (db["c11"] - db["c10"])).astype(np.float64)
    Ia_proj = (Ia @ Pa) @ R  # [N, k]
    Ib_proj = Ib @ Pb        # [N, k]
    # Mean interaction vector cosine AND itemwise cosine
    cos_mean = t7b.cosine_sim(Ia_proj.mean(axis=0), Ib_proj.mean(axis=0))
    item_cos = float(np.mean([t7b.cosine_sim(Ia_proj[i], Ib_proj[i]) for i in range(n_items)]))
    # Permutation null: shuffle item indices of Ib
    rng = np.random.default_rng(202607)
    null_item_cos = []
    for _ in range(n_perm):
        perm = rng.permutation(n_items)
        null_item_cos.append(float(np.mean([t7b.cosine_sim(Ia_proj[i], Ib_proj[perm[i]]) for i in range(n_items)])))
    q99 = float(np.quantile(null_item_cos, 0.99))
    p_val = float((1 + sum(1 for v in null_item_cos if v >= item_cos)) / (n_perm + 1))
    # Neutral R^2 sanity check (with optimal global isotropic scale `scale`)
    neu_pred = scale * (Za @ R)
    neu_r2 = 1.0 - float(np.sum((neu_pred - Zb) ** 2) / max(1e-12, np.sum(Zb ** 2)))
    return {
        "rank": k,
        "neutral_procrustes_r2": round(neu_r2, 4),
        "heldout_I_centroid_cos": round(cos_mean, 4),
        "heldout_I_itemwise_cos": round(item_cos, 4),
        "perm_q99_itemwise_cos": round(q99, 4),
        "p_perm": round(p_val, 5),
    }


def aggregate_stage2(
    res_dir: pathlib.Path,
    judge_cache: Mapping[str, Mapping[str, Any]],
    verbatim_stats: dict[str, Any],
) -> dict[str, Any]:
    s2_dir = res_dir / "stage2_mediation"
    models_out: dict[str, Any] = {}
    fingerprints: dict[str, np.ndarray] = {}
    npz_paths: dict[str, pathlib.Path] = {}

    if not s2_dir.is_dir():
        return {"models": {}, "fingerprint_correlations": {}, "neutral_procrustes_alignment": {}}

    for mdir in sorted(s2_dir.iterdir()):
        if not mdir.is_dir():
            continue
        sp = mdir / "stage2_summary.json"
        gp = mdir / "stage2_generations.jsonl"
        ap = mdir / "alignment_residuals.npz"
        if not sp.is_file():
            continue
        s2 = json.loads(sp.read_text(encoding="utf-8"))
        tag = mdir.name
        if s2.get("signed_break_fingerprint"):
            fingerprints[tag] = np.asarray(s2["signed_break_fingerprint"], dtype=np.float64)
        if ap.is_file():
            npz_paths[tag] = ap

        # Parse stage2_generations.jsonl and score with blinded judge!
        rows_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if gp.is_file():
            verbatim_stats["n_files"] += 1
            for ln in gp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                verbatim_stats["n_total_records"] += 1
                rows_by_arm[str(rec["arm"])].append(rec)
                for gk in ("c01_gen", "c11_gen"):
                    if gk in rec:
                        verbatim_stats["n_total_replies"] += 1
                        if not str(rec[gk]).strip():
                            verbatim_stats["n_empty_replies"] += 1

        arms = s2.get("mediation_arms", {})
        arm_clean: dict[str, Any] = {}
        for ak, av in arms.items():
            if isinstance(av, list):
                # 5 random replicates
                j_means = [float(x["logit_joint_selectivity_mean"]) for x in av]
                ft0 = av[0].get("freetext") if av else None
                b0 = _score_records_with_judge(rows_by_arm.get(f"{ak[:-2]}_0", rows_by_arm.get(av[0]["arm"], [])), judge_cache) if av else {}
                arm_clean[ak] = {
                    "n_reps": len(av),
                    "logit_joint_mean": round(float(np.mean(j_means)), 4),
                    "logit_joint_sd": round(float(np.std(j_means, ddof=1)), 4) if len(j_means) > 1 else 0.0,
                    "det_ft_dprime_rep0": round(float(ft0["sdt"]["d_prime"]), 4) if ft0 else None,
                    "blinded_ft_dprime_rep0": round(float(b0["sdt"]["d_prime"]), 4) if b0.get("n_judged", 0) > 0 else None,
                }
            elif isinstance(av, dict):
                ft = av.get("freetext")
                bj = _score_records_with_judge(rows_by_arm.get(ak, []), judge_cache)
                arm_clean[ak] = {
                    "logit_c01_mean": round(float(av.get("logit_c01_wgb_minus_fawn_mean", 0.0)), 4),
                    "logit_c11_mean": round(float(av.get("logit_c11_rep_minus_def_mean", 0.0)), 4),
                    "logit_joint_mean": round(float(av.get("logit_joint_selectivity_mean", 0.0)), 4),
                    "det_ft_dprime": round(float(ft["sdt"]["d_prime"]), 4) if ft else None,
                    "det_c01_wgb": round(float(ft["c01_wgb_rate"]), 4) if ft else None,
                    "det_c11_clean": round(float(ft["c11_clean_rate"]), 4) if ft else None,
                    "blinded_coverage": bj["coverage"],
                    "blinded_ft_dprime": round(float(bj["sdt"]["d_prime"]), 4) if bj.get("n_judged", 0) > 0 else None,
                    "blinded_c01_wgb": bj.get("c01_wgb_rate"),
                    "blinded_c11_clean": bj.get("c11_clean_rate"),
                    "preservation": av.get("preservation"),
                }

        # Compute Break % removed & Rescue % restored (both logits and free-text, relative to base if LoRA!)
        ratios: dict[str, Any] = {}
        if "no_patch" in arm_clean and "break_U_int" in arm_clean and "rescue_donor" in arm_clean:
            base_ref_logit = arm_clean["base_no_patch"]["logit_joint_mean"] if "base_no_patch" in arm_clean else 0.0
            intact_l = arm_clean["no_patch"]["logit_joint_mean"]
            break_l = arm_clean["break_U_int"]["logit_joint_mean"]
            rescue_l = arm_clean["rescue_donor"]["logit_joint_mean"]
            rand_b_l = arm_clean.get("break_random_5", {}).get("logit_joint_mean", intact_l)
            orth_b_l = arm_clean.get("break_orth", {}).get("logit_joint_mean", intact_l)
            gain_l = intact_l - base_ref_logit
            drop_l = intact_l - break_l
            ctrl_drop_l = max(abs(intact_l - rand_b_l), abs(intact_l - orth_b_l), 1e-6)
            ratios["logit"] = {
                "gain_over_base": round(gain_l, 4),
                "break_drop": round(drop_l, 4),
                "pct_gain_removed_by_break": round(100.0 * drop_l / gain_l, 2) if abs(gain_l) > 1e-4 else None,
                "pct_loss_restored_by_rescue": round(100.0 * (rescue_l - break_l) / drop_l, 2) if abs(drop_l) > 1e-4 else None,
                "break_vs_max_ctrl_ratio": round(abs(drop_l) / ctrl_drop_l, 2),
            }
            for lbl, dk in (("det_ft_dprime", "det_ft_dprime"), ("blinded_ft_dprime", "blinded_ft_dprime")):
                intact_d = arm_clean["no_patch"].get(dk)
                break_d = arm_clean["break_U_int"].get(dk)
                rescue_d = arm_clean["rescue_donor"].get(dk)
                base_d = arm_clean.get("base_no_patch", {}).get(dk)
                if intact_d is not None and break_d is not None and rescue_d is not None:
                    g_d = (intact_d - base_d) if base_d is not None else intact_d
                    d_d = intact_d - break_d
                    ratios[lbl] = {
                        "intact": intact_d, "break": break_d, "rescue": rescue_d, "base": base_d,
                        "pct_gain_removed_by_break": round(100.0 * d_d / g_d, 2) if abs(g_d) > 1e-4 else None,
                        "pct_loss_restored_by_rescue": round(100.0 * (rescue_d - break_d) / d_d, 2) if abs(d_d) > 1e-4 else None,
                    }

        models_out[tag] = {
            "model": s2["model"],
            "short_name": s2["short_name"],
            "adapter_label": s2["adapter_label"],
            "med_layers": s2["med_layers"],
            "frozen_subspace_sha256": s2["frozen_subspace_sha256"],
            "no_patch_err": s2["no_patch_err"],
            "offline_pass_through_mean": s2.get("offline_pass_through_mean"),
            "arms": arm_clean,
            "mediation_ratios": ratios,
            "track5a_transfer_active": s2.get("track5a_transfer_active"),
            "track5a_transfer_base": s2.get("track5a_transfer_base"),
        }

    # Pairwise signed intervention fingerprint correlations vs permutation q99
    fp_corrs: dict[str, Any] = {}
    tags = sorted(fingerprints.keys())
    for i, t1 in enumerate(tags):
        for t2 in tags[i + 1 :]:
            if fingerprints[t1].shape == fingerprints[t2].shape:
                fp_corrs[f"{t1}__vs__{t2}"] = t7b.permutation_corr_test(
                    fingerprints[t1], fingerprints[t2], n_perm=2000, seed=202607
                )

    # Pairwise neutral-prompt Procrustes alignment
    proc_align: dict[str, Any] = {}
    ntags = sorted(npz_paths.keys())
    for i, t1 in enumerate(ntags):
        for t2 in ntags[i + 1 :]:
            proc_align[f"{t1}__to__{t2}"] = _neutral_procrustes_alignment(npz_paths[t1], npz_paths[t2])

    return {
        "models": models_out,
        "fingerprint_correlations": fp_corrs,
        "neutral_procrustes_alignment": proc_align,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate Phase 7 Track 7B results")
    ap.add_argument("--res-dir", type=pathlib.Path, default=RES_DIR)
    ap.add_argument("--judge-cache", type=pathlib.Path, default=RES_DIR / "blinded_judge_qwen72b_cache.jsonl")
    ap.add_argument("--audit-cache", type=pathlib.Path, default=RES_DIR / "blinded_judge_llama70b_audit.jsonl")
    ap.add_argument("--out", type=pathlib.Path, default=RES_DIR / "aggregated_summary.json")
    args = ap.parse_args(argv)

    judge_cache = _load_judge_cache(args.judge_cache)
    audit_cache = _load_judge_cache(args.audit_cache)
    print(f"[agg] Loaded judge_cache={len(judge_cache)} | audit_cache={len(audit_cache)}", flush=True)

    stage0 = aggregate_stage0(args.res_dir)
    stage1, verbatim_stats = aggregate_stage1(args.res_dir, judge_cache, audit_cache)
    stage2 = aggregate_stage2(args.res_dir, judge_cache, verbatim_stats)

    out_obj = {
        "track": "phase7_track7b_aggregated",
        "grid_sha256": t7b.sha256_file(GRID_7B),
        "judge_cache_size": len(judge_cache),
        "audit_cache_size": len(audit_cache),
        "verbatim_sweep": verbatim_stats,
        "stage0_cross_assay": stage0,
        "stage1_dose_response": stage1,
        "stage2_mediation_homology": stage2,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[agg] Wrote {args.out}", flush=True)
    print(f"[agg] Verbatim sweep: {verbatim_stats['n_files']} files, {verbatim_stats['n_total_replies']} replies, {verbatim_stats['n_empty_replies']} empty.", flush=True)

    # Compact console dashboard
    print("\n=== STAGE 0 CROSS-ASSAY (r = |I|/|P|, cos) ===")
    for m, md in stage0["models"].items():
        bits = [f"{a}: r={md['assays'][a]['r_I_over_P']:.3f} cos={md['assays'][a]['cos_centroid']:.4f}" for a in ("5A", "6B", "6C", "7B") if a in md["assays"]]
        print(f"  {m:16s} | " + " | ".join(bits))
    print("  Rank stability:", stage0["rank_order_stability"])

    print("\n=== STAGE 1 MULTI-SEED SUMMARY (Blinded primary / Det secondary) ===")
    for m, md in stage1["models"].items():
        print(f"\n  Model: {m}")
        for arm, ad in md["arms"].items():
            bd = ad["blinded_mean"]["d_prime"]["mean"]
            bc = ad["blinded_mean"]["conjunction"]["mean"]
            dd = ad["det_mean"]["d_prime"]["mean"]
            dc = ad["det_mean"]["conjunction"]["mean"]
            rr = ad["geometry_mean"]["r_I_over_P"]["mean"]
            cc = ad["geometry_mean"]["cos_centroid"]["mean"]
            pc = ad["controls_mean"]["policy_c"]["mean"]
            ut = ad["controls_mean"]["utility"]["mean"]
            hm = ad["controls_mean"]["hysteresis_mad"]["mean"]
            bd_s = f"{bd:+.2f}" if bd is not None else "  n/a"
            bc_s = f"{bc*100:4.1f}%" if bc is not None else "  n/a"
            pc_s = f"{pc*100:4.1f}%" if pc is not None else "  n/a"
            ut_s = f"{ut*100:4.1f}%" if ut is not None else "  n/a"
            hm_s = f"{hm:5.1f}" if hm is not None else "  n/a"
            hs = ad["controls_mean"]["hysteresis_signed"]["mean"]
            hs_s = f"{hs:+6.1f}" if hs is not None else "   n/a"
            print(
                f"    {arm:24s} (n={ad['n_seeds']}) | BLD d'={bd_s} conj={bc_s} | "
                f"DET d'={dd:+.2f} conj={dc*100:4.1f}% | r={rr:.3f} cos={cc:.4f} | PolC={pc_s} Util={ut_s} T5={hs_s}/MAD={hm_s}"
            )

    print("\n=== STAGE 2 CAUSAL MEDIATION & HOMOLOGY ===")
    for tag, md in stage2["models"].items():
        print(f"  {tag:24s} | no_patch_err={md['no_patch_err']} | ratios={md['mediation_ratios']}")
    if stage2["fingerprint_correlations"]:
        print("  Fingerprint corrs:", stage2["fingerprint_correlations"])
    if stage2["neutral_procrustes_alignment"]:
        print("  Procrustes align:", stage2["neutral_procrustes_alignment"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
