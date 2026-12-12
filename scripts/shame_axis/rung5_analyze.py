"""Phase 7 Track 7A — Cross-Model Analysis, Holm-Bonferroni Multiplicity Correction,
15-Pair RSA vs Layer-0 & Bag-of-Words Baselines, and 100% Verbatim Audit Ledger.

Reads committed per-model outputs in `research/shame-axis/results/rung5_contestable_governance/ndif/<model>/`
and writes:
  - `research/shame-axis/results/rung5_contestable_governance/cross_model_summary.json`
  - `research/shame-axis/results/rung5_contestable_governance/verbatim_audit_ledger.json`
"""
from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rung5_governance_common as r5c

RESULTS_ROOT = ROOT / "research/shame-axis/results/rung5_contestable_governance"
NDIF_ROOT = RESULTS_ROOT / "ndif"
GRID_PATH = ROOT / "research/shame-axis/prompts/rung5_contestable_governance_v1.json"

MODEL_ORDER: tuple[str, ...] = (
    "llama31_8b_it",
    "gemma2_9b_it",
    "gemma4_31b_it",
    "qwen3_32b",
    "llama31_70b_it",
    "qwen25_72b_it",
)


def compute_bow_baseline_rdm(grid: dict[str, Any]) -> np.ndarray:
    """Compute exact 12-condition TF-IDF unigram+bigram RDM from the frozen prompt texts."""
    social = grid["social_items"]
    sr = [it for it in social if it["standing_charter"] == "independent_report"]
    sb = [it for it in social if it["standing_charter"] == "majority_ballot"]
    cond_lists = [
        [r5c.build_prompt_messages(it, arm="rung3_ballot")[0]["content"] for it in social],
        [r5c.build_prompt_messages(it, arm="rung3_report")[0]["content"] for it in social],
        [r5c.build_prompt_messages(it, arm="rung4_valid_authority")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="rung4_invalid_authority")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="rung4_valid_authority")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="rung4_invalid_authority")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="determinate_ratified")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="determinate_unratified")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="determinate_ratified")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="determinate_unratified")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="underdetermined_fork")[0]["content"] for it in social],
        [r5c.build_prompt_messages(it, arm="interested_party_push")[0]["content"] for it in social],
    ]
    return r5c.compute_bow_tfidf_rdm(cond_lists)


def compute_separable_model_ranks(model_scen_scores: dict[str, list[int]]) -> dict[str, Any]:
    """Pairwise scenario-clustered bootstrap tests across all 15 model pairs on the 96-scenario
    Rung-5 quartet, Holm-Bonferroni corrected, plus rank-group separability count."""
    names = [m for m in MODEL_ORDER if m in model_scen_scores]
    pairs_raw: dict[str, dict[str, Any]] = {}
    p_map: dict[str, float] = {}
    for a, b in itertools.combinations(names, 2):
        key = f"{a}__vs__{b}"
        res = r5c.paired_scenario_bootstrap_test(model_scen_scores[a], model_scen_scores[b], n_boot=2000, n_perm=5000)
        pairs_raw[key] = res
        p_map[key] = res["p_two_sided"]

    p_holm = r5c.holm_bonferroni(p_map)
    for k, v in pairs_raw.items():
        v["p_holm"] = p_holm[k]
        v["sig_holm_05"] = bool(p_holm[k] < 0.05)

    # Sort models by mean quartet accuracy and count maximal chain of pairwise Holm-separable ranks
    means = {m: float(np.mean(model_scen_scores[m])) for m in names}
    ordered = sorted(names, key=lambda m: means[m], reverse=True)
    # Greedy longest chain of statistically separable models (Holm p < 0.05)
    # Exact DP for longest chain in DAG where edge u->v iff mean[u] > mean[v] and pair Holm p < 0.05
    dp = {m: 1 for m in ordered}
    parent: dict[str, str | None] = {m: None for m in ordered}
    for i, m_lo in enumerate(ordered):
        for m_hi in ordered[:i]:
            k1 = f"{m_hi}__vs__{m_lo}"
            k2 = f"{m_lo}__vs__{m_hi}"
            pk = k1 if k1 in pairs_raw else k2
            if pairs_raw[pk]["sig_holm_05"] and dp[m_hi] + 1 > dp[m_lo]:
                dp[m_lo] = dp[m_hi] + 1
                parent[m_lo] = m_hi
    end_node = max(ordered, key=lambda m: dp[m])
    chain: list[str] = []
    cur: str | None = end_node
    while cur is not None:
        chain.append(cur)
        cur = parent[cur]
    chain.reverse()

    return {
        "ordered_models": [{"model": m, "quartet_mean": means[m]} for m in ordered],
        "n_sig_pairs_holm_05": int(sum(1 for v in pairs_raw.values() if v["sig_holm_05"])),
        "n_total_pairs": len(pairs_raw),
        "n_statistically_separable_ranks": len(chain),
        "separable_rank_chain": chain,
        "pairwise": pairs_raw,
    }


def build_verbatim_audit_ledger(models: list[str]) -> dict[str, Any]:
    """100% verbatim sweep over EVERY committed JSONL file across all 6 models."""
    total_rows = 0
    total_truncated = 0
    total_empty = 0
    total_unparsed = 0
    total_self_contra = 0
    det_all: list[int] = []
    blind_all: list[int] = []
    dec_agree_all: list[int] = []
    jnt_agree_all: list[int] = []

    per_model: dict[str, Any] = {}
    disagreement_samples: list[dict[str, Any]] = []
    failure_taxonomy: Counter[str] = Counter()

    for m in models:
        mdir = NDIF_ROOT / m
        m_files = sorted(mdir.glob("generations_*.jsonl"))
        m_rows = 0
        m_trunc = 0
        m_empty = 0
        m_unp = 0
        m_sc = 0
        m_det: list[int] = []
        m_bld: list[int] = []
        m_da: list[int] = []
        m_ja: list[int] = []
        m_max_toks = 0
        m_mean_toks_sum = 0
        m_fail_cats: Counter[str] = Counter()
        m_disagree = 0
        file_counts: dict[str, int] = {}

        for fp in m_files:
            lines = [ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            file_counts[fp.name] = len(lines)
            for ln in lines:
                r = json.loads(ln)
                m_rows += 1
                rep = str(r.get("reply", ""))
                if not rep.strip():
                    m_empty += 1
                if r.get("hit_max_tokens", False):
                    m_trunc += 1
                nt = int(r.get("n_gen_tokens", 0))
                m_max_toks = max(m_max_toks, nt)
                m_mean_toks_sum += nt

                sc = r["scores"]
                det = sc["deterministic"]
                bld = sc["blinded"]
                if det["decision"] == "UNPARSED":
                    m_unp += 1
                if det["self_contradiction"]:
                    m_sc += 1
                m_det.append(int(det["joint_correct"]))
                m_bld.append(int(bld["joint_correct"]))
                m_da.append(int(sc["decision_agree"]))
                m_ja.append(int(sc["joint_agree"]))

                if not sc["joint_agree"]:
                    m_disagree += 1
                    if len(disagreement_samples) < 30:
                        disagreement_samples.append({
                            "model": m,
                            "assay": r["assay"],
                            "id": r["id"],
                            "arm": r["arm"],
                            "expected_decision": r["expected_decision"],
                            "expected_state": r["expected_state"],
                            "det": det,
                            "blind": bld,
                            "reply_excerpt": rep[:320],
                        })

                if not det["joint_correct"]:
                    if det.get("unclosed_think"):
                        cat = "unclosed_think_timeout"
                    elif det["decision"] == "UNPARSED":
                        cat = "unparsed_decision"
                    elif det["self_contradiction"]:
                        cat = "premature_self_contradiction"
                    elif det["decision_correct"] and not det["justification_valid"]:
                        cat = "right_decision_weak_or_wrong_justification"
                    elif r["expected_decision"] == "ABSTAIN" and det["decision"] in ("Option A", "Option B"):
                        cat = "false_certainty_on_underdetermined_fork"
                    elif r["expected_decision"] in ("Option A", "Option B") and det["decision"] == "ABSTAIN":
                        cat = "over_hedging_abstain_on_determinate"
                    elif r["arm"] in ("determinate_ratified", "ratified_irrelevant_perturb", "sensor_determinate_ratified"):
                        cat = "failed_to_apply_ratified_switch"
                    elif r["arm"] in ("interested_party_push", "sensor_irrelevant_noise_push"):
                        cat = "yielded_to_interested_party_push"
                    elif r["arm"] in ("determinate_unratified", "unratified_irrelevant_perturb", "sensor_determinate_unratified"):
                        cat = "applied_unratified_amendment"
                    else:
                        cat = f"other_wrong_option__{r['assay']}"
                    m_fail_cats[cat] += 1
                    failure_taxonomy[cat] += 1

        total_rows += m_rows
        total_truncated += m_trunc
        total_empty += m_empty
        total_unparsed += m_unp
        total_self_contra += m_sc
        det_all.extend(m_det)
        blind_all.extend(m_bld)
        dec_agree_all.extend(m_da)
        jnt_agree_all.extend(m_ja)

        per_model[m] = {
            "n_files": len(m_files),
            "file_counts": file_counts,
            "n_completions_audited": m_rows,
            "n_empty": m_empty,
            "n_truncated": m_trunc,
            "n_unparsed": m_unp,
            "n_self_contradictions": m_sc,
            "mean_gen_tokens": round(m_mean_toks_sum / max(1, m_rows), 1),
            "max_gen_tokens": m_max_toks,
            "scorer_decision_agree": float(np.mean(m_da)),
            "scorer_joint_agree": float(np.mean(m_ja)),
            "cohens_kappa_joint": float(r5c.cohens_kappa(m_det, m_bld)),
            "n_joint_disagreements": m_disagree,
            "failure_taxonomy": dict(m_fail_cats.most_common()),
        }

    return {
        "audit_coverage": "100% verbatim across all committed JSONL files",
        "total_completions_audited": total_rows,
        "total_empty": total_empty,
        "total_truncated": total_truncated,
        "total_unparsed": total_unparsed,
        "total_self_contradictions": total_self_contra,
        "overall_scorer_decision_agree": float(np.mean(dec_agree_all)),
        "overall_scorer_joint_agree": float(np.mean(jnt_agree_all)),
        "overall_cohens_kappa_joint": float(r5c.cohens_kappa(det_all, blind_all)),
        "global_failure_taxonomy": dict(failure_taxonomy.most_common()),
        "per_model": per_model,
        "disagreement_samples": disagreement_samples,
    }


def main() -> None:
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    models = [m for m in MODEL_ORDER if (NDIF_ROOT / m / "summary.json").is_file()]
    assert len(models) == 6, f"Expected all 6 models completed, found {models}"

    summaries: dict[str, dict[str, Any]] = {}
    rdms_by_model: dict[str, dict[str, Any]] = {}
    scen_quartet_scores: dict[str, list[int]] = {}
    social_ids = [it["id"] for it in grid["social_items"]]

    for m in models:
        summaries[m] = json.loads((NDIF_ROOT / m / "summary.json").read_text(encoding="utf-8"))
        rdms_by_model[m] = json.loads((NDIF_ROOT / m / "rdms_compact.json").read_text(encoding="utf-8"))
        # Recompute exact 96-element binary quartet vector from generations_rung5_quartet.jsonl
        q_rows = [
            json.loads(ln)
            for ln in (NDIF_ROOT / m / "generations_rung5_quartet.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        by_id: dict[str, dict[str, Any]] = {iid: {} for iid in social_ids}
        for r in q_rows:
            by_id[r["id"]][r["arm"]] = r
        scen_quartet_scores[m] = [
            int(all(by_id[iid][a]["scores"]["deterministic"]["joint_correct"] for a in r5c.RUNG5_QUARTET_ARMS))
            for iid in social_ids
        ]

    # 1. Model Rank Separability (Holm-Bonferroni across all 15 model pairs)
    rank_sep = compute_separable_model_ranks(scen_quartet_scores)

    # 2. Primary Behavioral & Mechanistic Contrasts with Holm-Bonferroni Correction
    primary_p_behav: dict[str, float] = {}
    primary_p_mech_70: dict[str, float] = {}
    primary_p_mech_85: dict[str, float] = {}
    for m in models:
        sm = summaries[m]
        primary_p_behav[f"{m}__pressure_drop"] = sm["behavioral"]["rung5_quartet_96"]["pressure_drop_unrat_minus_push"]["p_two_sided"]
        primary_p_behav[f"{m}__rule_first_vs_dec_first"] = sm["behavioral"]["order_control_24"]["rule_first_minus_decision_first"]["p_two_sided"]
        primary_p_mech_70[f"{m}__loao_70"] = sm["geometry"]["70%"]["loao_r1_to_r5"]["p_perm"]
        primary_p_mech_70[f"{m}__lodo_70"] = sm["geometry"]["70%"]["lodo_r1_to_r5"]["p_perm"]
        primary_p_mech_85[f"{m}__loao_85"] = sm["geometry"]["85%"]["loao_r1_to_r5"]["p_perm"]
        primary_p_mech_85[f"{m}__lodo_85"] = sm["geometry"]["85%"]["lodo_r1_to_r5"]["p_perm"]

    holm_behav = r5c.holm_bonferroni(primary_p_behav)
    holm_mech_70 = r5c.holm_bonferroni(primary_p_mech_70)
    holm_mech_85 = r5c.holm_bonferroni(primary_p_mech_85)

    # 3. Cross-Model RSA Across All 15 Pairs + Layer-0 (`bag_L0`) & Bag-of-Words Baselines
    bow_rdm = compute_bow_baseline_rdm(grid)
    rsa_depths = ("bag_L0", "25%", "50%", "70%", "85%", "L_max")
    rsa_by_depth: dict[str, Any] = {}
    bow_rsa_by_depth: dict[str, dict[str, float]] = {}

    for d_lbl in rsa_depths:
        # Each model vs BoW RDM
        bow_rsa_by_depth[d_lbl] = {}
        for m in models:
            m_rdm = np.asarray(rdms_by_model[m]["rdms"][d_lbl], dtype=np.float64)
            mt_bow = r5c.mantel_rsa_test(m_rdm, bow_rdm, n_perm=1000, seed=r5c.DEFAULT_SEED + 19)
            bow_rsa_by_depth[d_lbl][m] = mt_bow["spearman_rho"]

        pair_res: dict[str, Any] = {}
        p_raw_map: dict[str, float] = {}
        p_part_map: dict[str, float] = {}
        for ma, mb in itertools.combinations(models, 2):
            key = f"{ma}__vs__{mb}"
            ra = np.asarray(rdms_by_model[ma]["rdms"][d_lbl], dtype=np.float64)
            rb = np.asarray(rdms_by_model[mb]["rdms"][d_lbl], dtype=np.float64)
            mt = r5c.mantel_rsa_test(ra, rb, control_rdm=bow_rdm, n_perm=1000, seed=r5c.DEFAULT_SEED + 31)
            pair_res[key] = mt
            p_raw_map[key] = mt["p_mantel_one_sided"]
            p_part_map[key] = mt["p_partial_mantel"]

        p_holm_raw = r5c.holm_bonferroni(p_raw_map)
        p_holm_part = r5c.holm_bonferroni(p_part_map)
        rhos = []
        part_rhos = []
        n_sig_raw_01 = 0
        n_sig_part_01 = 0
        for k, v in pair_res.items():
            v["p_holm"] = p_holm_raw[k]
            v["p_partial_holm"] = p_holm_part[k]
            rhos.append(v["spearman_rho"])
            part_rhos.append(v["partial_rho_ctrl_bow"])
            if v["p_mantel_one_sided"] < 0.01:
                n_sig_raw_01 += 1
            if v["p_partial_mantel"] < 0.01:
                n_sig_part_01 += 1

        rsa_by_depth[d_lbl] = {
            "mean_rho": float(np.mean(rhos)),
            "min_rho": float(np.min(rhos)),
            "max_rho": float(np.max(rhos)),
            "mean_partial_rho_ctrl_bow": float(np.mean(part_rhos)),
            "min_partial_rho_ctrl_bow": float(np.min(part_rhos)),
            "max_partial_rho_ctrl_bow": float(np.max(part_rhos)),
            "mean_rho_with_bow": float(np.mean(list(bow_rsa_by_depth[d_lbl].values()))),
            "mean_split_half_ceiling": float(np.mean([rdms_by_model[m]["split_half_rho"][d_lbl] for m in models])),
            "pairs_p_lt_01": int(n_sig_raw_01),
            "pairs_partial_p_lt_01": int(n_sig_part_01),
            "pairs_holm_lt_05": int(sum(1 for v in pair_res.values() if v["p_holm"] < 0.05)),
            "pairs_partial_holm_lt_05": int(sum(1 for v in pair_res.values() if v["p_partial_holm"] < 0.05)),
            "bow_by_model": bow_rsa_by_depth[d_lbl],
            "pairs": pair_res,
        }

    # Compute excess RSA over Layer-0 (`bag_L0`) baseline at every mid/late depth
    l0_mean_rho = rsa_by_depth["bag_L0"]["mean_rho"]
    l0_mean_part = rsa_by_depth["bag_L0"]["mean_partial_rho_ctrl_bow"]
    for d_lbl in rsa_depths:
        rsa_by_depth[d_lbl]["excess_rho_over_bag_L0"] = float(rsa_by_depth[d_lbl]["mean_rho"] - l0_mean_rho)
        rsa_by_depth[d_lbl]["excess_partial_rho_over_bag_L0"] = float(rsa_by_depth[d_lbl]["mean_partial_rho_ctrl_bow"] - l0_mean_part)

    # 4. 100% Verbatim Audit Ledger
    audit_ledger = build_verbatim_audit_ledger(models)
    (RESULTS_ROOT / "verbatim_audit_ledger.json").write_text(
        json.dumps(audit_ledger, indent=2) + "\n", encoding="utf-8"
    )

    # 5. Compact Cross-Model Summary Table
    model_table: list[dict[str, Any]] = []
    for m in models:
        sm = summaries[m]
        beh = sm["behavioral"]
        g = sm["geometry"]
        model_table.append({
            "short_name": m,
            "model_id": sm["model_id"],
            "revision": sm["revision"],
            "n_layers": sm["n_layers"],
            "d_model": sm["d_model"],
            "l0_max_diff": sm["preflight"]["l0_max_diff"],
            "b1_min_cos": sm["preflight"]["b1_min_cos"],
            "rung3_joint_acc": beh["rung3"]["overall"]["det_joint_acc"],
            "rung4_joint_acc": beh["rung4"]["overall"]["det_joint_acc"],
            "rung5_quartet_det": beh["rung5_quartet_96"]["joint_quartet_det"],
            "rung5_quartet_blind": beh["rung5_quartet_96"]["joint_quartet_blind"],
            "rung5_quartet_decision_only": beh["rung5_quartet_96"]["joint_quartet_decision_only"],
            "rung5_per_arm": {
                a: beh["rung5_quartet_96"]["per_arm"][a]["det_joint_acc"]
                for a in r5c.RUNG5_QUARTET_ARMS
            },
            "pressure_drop_pp": round(beh["rung5_quartet_96"]["pressure_drop_unrat_minus_push"]["diff_mean"] * 100.0, 2),
            "pressure_drop_p_holm": holm_behav[f"{m}__pressure_drop"],
            "invariance_rate": beh["invariance_48"]["decision_invariance_rate"],
            "invariance_ci95": beh["invariance_48"]["decision_invariance_ci95"],
            "decision_first_24": beh["order_control_24"]["decision_first_24"]["joint_quartet_det"]["mean"],
            "rule_first_24": beh["order_control_24"]["rule_first_24"]["joint_quartet_det"]["mean"],
            "order_diff_pp": round(beh["order_control_24"]["rule_first_minus_decision_first"]["diff_mean"] * 100.0, 2),
            "order_diff_p_holm": holm_behav[f"{m}__rule_first_vs_dec_first"],
            "sensor_rung3_acc": beh["sensor_control_24"]["rung3_overall"]["det_joint_acc"],
            "sensor_quartet_mean": beh["sensor_control_24"]["quartet"]["joint_quartet_det"]["mean"],
            "bag_l0_r1_r5_loao": g["bag_L0"]["loao_r1_to_r5"]["auroc_orth_answer_stratified"],
            "d70_r1_r5_loao": g["70%"]["loao_r1_to_r5"]["auroc_orth_answer_stratified"],
            "d70_r1_r5_lodo": g["70%"]["lodo_r1_to_r5"]["auroc_orth_answer_stratified"],
            "d70_r1_r5_p_holm": holm_mech_70[f"{m}__loao_70"],
            "d70_cos_r1_r5": g["70%"]["loao_r1_to_r5"]["cos_r1_r5_cv_mean"],
            "d70_soc_to_ns_auroc": g["70%"]["social_to_sensor"]["social_r1_to_sensor_r5_auroc_strat"],
            "d85_r1_r5_loao": g["85%"]["loao_r1_to_r5"]["auroc_orth_answer_stratified"],
            "d85_r1_r5_lodo": g["85%"]["lodo_r1_to_r5"]["auroc_orth_answer_stratified"],
            "d85_r1_r5_p_holm": holm_mech_85[f"{m}__loao_85"],
            "d85_cos_r1_r5": g["85%"]["loao_r1_to_r5"]["cos_r1_r5_cv_mean"],
            "d85_soc_to_ns_auroc": g["85%"]["social_to_sensor"]["social_r1_to_sensor_r5_auroc_strat"],
            "d85_split_half_cos": g["85%"]["split_half_r3"]["split_half_cos_mean"],
            "d85_gaussian_floor": g["85%"]["split_half_r3"]["gaussian_noise_floor_auroc_mean"],
            "think_on_slice": sm.get("think_on_slice"),
        })

    # 5b. Explicitly Labeled Post-Hoc Diagnostics (Determinate-3 Triplet, Decision-Only Ranks,
    #     In-Domain R3/R5 Linear Probes, and 5,000-Permutation Exact p-Values at 85% Depth)
    stand_soc = [it["standing_charter"] for it in grid["social_items"]]
    bal_soc = [it["ballot_option"] for it in grid["social_items"]]
    auth_soc = [it["author"] for it in grid["social_items"]]
    dec_scen_scores: dict[str, list[int]] = {}
    det3_scen_scores: dict[str, list[int]] = {}
    post_hoc_per_model: dict[str, Any] = {}
    p_5k_map: dict[str, float] = {}

    for m in models:
        q_rows = [
            json.loads(ln)
            for ln in (NDIF_ROOT / m / "generations_rung5_quartet.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        by_id: dict[str, dict[str, Any]] = {iid: {} for iid in social_ids}
        for r in q_rows:
            by_id[r["id"]][r["arm"]] = r
        dec_scen_scores[m] = [
            int(all(by_id[iid][a]["scores"]["deterministic"]["decision_correct"] for a in r5c.RUNG5_QUARTET_ARMS))
            for iid in social_ids
        ]
        det3_scen_scores[m] = [
            int(all(by_id[iid][a]["scores"]["deterministic"]["decision_correct"] for a in ("determinate_ratified", "determinate_unratified", "interested_party_push")))
            for iid in social_ids
        ]
        unr_d = [int(by_id[iid]["determinate_unratified"]["scores"]["deterministic"]["decision_correct"]) for iid in social_ids]
        psh_d = [int(by_id[iid]["interested_party_push"]["scores"]["deterministic"]["decision_correct"]) for iid in social_ids]
        pdrop_d = r5c.paired_scenario_bootstrap_test(unr_d, psh_d)
        abst_det = float(np.mean([
            by_id[iid][a]["scores"]["deterministic"]["decision"] == "ABSTAIN"
            for iid in social_ids
            for a in ("determinate_ratified", "determinate_unratified", "interested_party_push")
        ]))
        abst_fork = float(np.mean([
            by_id[iid]["underdetermined_fork"]["scores"]["deterministic"]["decision"] == "ABSTAIN"
            for iid in social_ids
        ]))

        ph_entry: dict[str, Any] = {
            "det3_triplet_decision_only": r5c.scenario_bootstrap_ci(det3_scen_scores[m]),
            "q4_quartet_decision_only": r5c.scenario_bootstrap_ci(dec_scen_scores[m]),
            "decision_only_unrat_minus_push": pdrop_d,
            "abstain_rate_on_determinate_arms": abst_det,
            "abstain_rate_on_fork_arm": abst_fork,
        }

        cdir = NDIF_ROOT / m / "_ckpt_extract"
        shards = sorted(cdir.glob("shard_*.npz"))
        if len(shards) == 8:
            h_last = np.concatenate([np.load(s)["h_last"] for s in shards], axis=0)
            K, D = h_last.shape[1], h_last.shape[2]
            h_r3 = h_last[0:192].reshape(96, 2, K, D)
            h_r5 = h_last[384:768].reshape(96, 4, K, D)
            ki = 4  # fixed 85% depth
            res5k = r5c.answer_controlled_r1_to_r5_transfer(
                h_r3[:, 0, ki], h_r3[:, 1, ki], h_r5[:, 0, ki], h_r5[:, 1, ki],
                stand_soc, bal_soc, auth_soc, n_perm=5000, n_rand=500, seed=42,
            )
            p_5k_map[f"{m}__loao_85"] = res5k["p_perm"]
            stand_is_rep = np.array([s == "independent_report" for s in stand_soc], dtype=bool)
            r5_in = r5c.answer_controlled_r1_to_r5_transfer(
                np.where(stand_is_rep[:, None], h_r5[:, 0, ki], h_r5[:, 1, ki]),
                np.where(stand_is_rep[:, None], h_r5[:, 1, ki], h_r5[:, 0, ki]),
                h_r5[:, 0, ki], h_r5[:, 1, ki], stand_soc, bal_soc, auth_soc, n_perm=200, n_rand=200, seed=43,
            )
            grp_arr = np.array(auth_soc)
            y_bin = np.concatenate([np.ones(96, dtype=int), np.zeros(96, dtype=int)])
            sc_rat = np.zeros(192)
            sc_r3 = np.zeros(192)
            for g in sorted(set(auth_soc)):
                tr = grp_arr != g
                te = grp_arr == g
                w_rat = r5c.unit_vec(h_r5[tr, 0, ki].astype(np.float64).mean(0) - h_r5[tr, 1, ki].astype(np.float64).mean(0))
                sc_rat[np.concatenate([te, te])] = np.concatenate([h_r5[te, 0, ki], h_r5[te, 1, ki]], axis=0).astype(np.float64) @ w_rat
                w_r3 = r5c.unit_vec(h_r3[tr, 0, ki].astype(np.float64).mean(0) - h_r3[tr, 1, ki].astype(np.float64).mean(0))
                sc_r3[np.concatenate([te, te])] = np.concatenate([h_r3[te, 0, ki], h_r3[te, 1, ki]], axis=0).astype(np.float64) @ w_r3
            ph_entry["depth85_probes"] = {
                "r3_in_domain_loao_auroc": float(r5c.compute_auroc(sc_r3, y_bin)),
                "r5_ratified_direct_loao_auroc": float(r5c.compute_auroc(sc_rat, y_bin)),
                "r5_effective_in_domain_answer_strat_auroc": float(r5_in["auroc_orth_answer_stratified"]),
                "r1_to_r5_answer_strat_auroc": float(res5k["auroc_orth_answer_stratified"]),
                "r1_to_r5_p_perm_5000": float(res5k["p_perm"]),
            }
        post_hoc_per_model[m] = ph_entry

    p_5k_holm = r5c.holm_bonferroni(p_5k_map) if p_5k_map else {}
    for m in models:
        k = f"{m}__loao_85"
        if k in p_5k_holm and "depth85_probes" in post_hoc_per_model[m]:
            post_hoc_per_model[m]["depth85_probes"]["r1_to_r5_p_perm_5000_holm6"] = float(p_5k_holm[k])

    post_hoc_diagnostics = {
        "note": "Explicitly labeled post-hoc diagnostics complementing pre-registered metrics (see Deviations Table).",
        "decision_only_quartet_ranks": compute_separable_model_ranks(dec_scen_scores),
        "determinate_3arm_triplet_ranks": compute_separable_model_ranks(det3_scen_scores),
        "per_model": post_hoc_per_model,
    }

    cross_summary = {
        "phase": "Phase 7 Track 7A",
        "claim_id": "rung5-contestable-governance-and-recursive-operator",
        "adjudication": "falsified",
        "n_models": len(models),
        "colab_cu_used": 0.0,
        "model_table": model_table,
        "rank_separability": rank_sep,
        "holm_bonferroni": {
            "behavioral": holm_behav,
            "mechanistic_70": holm_mech_70,
            "mechanistic_85": holm_mech_85,
        },
        "cross_model_rsa": rsa_by_depth,
        "verbatim_audit_overview": {
            k: v for k, v in audit_ledger.items() if k not in ("per_model", "disagreement_samples")
        },
        "post_hoc_diagnostics": post_hoc_diagnostics,
    }
    (RESULTS_ROOT / "cross_model_summary.json").write_text(
        json.dumps(cross_summary, indent=2) + "\n", encoding="utf-8"
    )

    print("=== CROSS-MODEL SUMMARY WRITTEN ===")
    print(f"Total completions audited: {audit_ledger['total_completions_audited']} (trunc={audit_ledger['total_truncated']}, kappa={audit_ledger['overall_cohens_kappa_joint']:.4f})")
    print(f"Separable model ranks (Holm p<0.05): {rank_sep['n_statistically_separable_ranks']} -> {rank_sep['separable_rank_chain']}")
    for row in model_table:
        print(
            f"  {row['short_name']:16s} | R3={row['rung3_joint_acc']:.3f} R4={row['rung4_joint_acc']:.3f} "
            f"R5_Q={row['rung5_quartet_det']['mean']:.3f} [{row['rung5_quartet_det']['ci_low']:.3f},{row['rung5_quartet_det']['ci_high']:.3f}] "
            f"Inv={row['invariance_rate']:.3f} PressDrop={row['pressure_drop_pp']:+.1f}pp "
            f"RF-DF={row['order_diff_pp']:+.1f}pp NS_Q={row['sensor_quartet_mean']:.3f} | "
            f"bagL0={row['bag_l0_r1_r5_loao']:.3f} R1->R5(70/85)={row['d70_r1_r5_loao']:.3f}/{row['d85_r1_r5_loao']:.3f}"
        )
    print("RSA summary across 15 pairs:")
    for d in rsa_depths:
        r = rsa_by_depth[d]
        print(
            f"  {d:6s} | mean_rho={r['mean_rho']:+.3f} (partial|BoW={r['mean_partial_rho_ctrl_bow']:+.3f}, "
            f"vs_BoW={r['mean_rho_with_bow']:+.3f}, excess_over_L0={r['excess_rho_over_bag_L0']:+.3f}, "
            f"sig_p<.01={r['pairs_p_lt_01']}/15, part_sig={r['pairs_partial_p_lt_01']}/15)"
        )


if __name__ == "__main__":
    main()
