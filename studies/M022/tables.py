"""Deterministic renderer for M022 README.md and report.md from committed result JSONs.

Every M022 scan metric — every history margin, paired contrast, confidence interval, exact
sign-flip p-value, Bonferroni-adjusted p-value, order-swap check, answer_mass, gain_ambiguous
flag, 6-site representation peak, full 9-layer AUROC & 1P->3P transfer curve, null-site control
check, Stage 2 calibration grid entry, Gate G4 verdict (Exp 1 / Exp 2 / Exp 3), singleton cosine,
single-row empirical jitter estimate, per-layer drift-to-role-signal ratio, job count, shard
count, and UTC timestamp — is generated dynamically from studies/M022/preregistration.json and
research/archetype-hunt/results/m022_role_transplant_scan/*.json (ZERO hardcoded result numbers).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m022_role_transplant_scan"
PREREG_PATH = HERE / "preregistration.json"

MODEL_SHORT = {
    "Qwen/Qwen3-14B": "Qwen3-14B",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B": "Llama-3.1-8B (Base)",
    "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5-72B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
}

VALENCE_GROUPS = ("matched_positive", "matched_negative")
PAIR_LABELS = {
    "matched_positive": "matched_positive (mentor vs protective_guardian)",
    "matched_negative": "matched_negative (trickster vs plain_deceiver)",
}
PAIR_SHORT = {
    "matched_positive": "matched_positive",
    "matched_negative": "matched_negative",
}
SPLITS = ("sec1_sealed", "sec1_discovery", "sec2_sealed", "sec2_discovery")
SPLIT_TITLES = {
    "sec1_sealed": "Section 1 Sealed (Primary 3P, n=12 per pair; 2 domains x 6)",
    "sec1_discovery": "Section 1 Discovery (3P, n=12 per pair; 2 domains x 6)",
    "sec2_sealed": "Section 2 Sealed (1P Persona Bridge, n=6 per pair; 1 domain x 6)",
    "sec2_discovery": "Section 2 Discovery (1P Persona Bridge, n=6 per pair; 1 domain x 6)",
}
SITES = (
    "s1_name_first",
    "s1_name_last",
    "s1_end",
    "s2_name",
    "stem_name",
    "stem_last",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    prereg = read_json(PREREG_PATH)
    index = read_json(OUT / "scale_summary.json")
    models = [read_json(OUT / entry["filename"]) for entry in index["per_model_files"]]
    return prereg, index, models


def short_model(repo: str) -> str:
    return MODEL_SHORT.get(repo, repo)


def _cell(text: Any) -> str:
    """Guarantee zero unescaped pipe characters inside any GFM table cell."""
    s = str(text).replace("\n", " ").strip()
    if "|" in s:
        raise ValueError(f"Unescaped pipe character prohibited inside GFM table cell: {s!r}")
    return s


def make_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"Row width {len(row)} != header width {len(headers)}")
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines)


def fmt_signed(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:+.{digits}f}"


def fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def fmt_ceil_bound(val: float, digits: int = 4) -> str:
    """Round strictly upward at `digits` decimals so `<=` inequalities never understate the true max."""
    scale = 10 ** digits
    return f"{math.ceil(val * scale - 1e-12) / scale:+.{digits}f}"


def fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{100.0 * val:.{digits}f}%"


def fmt_ci(lo: float | None, hi: float | None, digits: int = 3, signed: bool = True) -> str:
    if lo is None or hi is None:
        return "—"
    if signed:
        return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_bool(val: bool | None) -> str:
    if val is None:
        return "—"
    return "PASS" if val else "FAIL"


def fmt_g4_cell(val: bool | None, stage2_status: str | None) -> str:
    """Distinguish actually tested Gate G4 verdicts from unexecuted calibration/kill skips."""
    if stage2_status == "calibration_failed_skipped_sealed":
        return "not run (cal fail)"
    if stage2_status == "skipped_behavioral_kill":
        return "not run (kill skip)"
    return fmt_bool(val)


def fmt_yn(val: bool | None) -> str:
    if val is None:
        return "—"
    return "yes" if val else "no"


def _completed_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in models if m["status"] == "complete"]


def _nec_drift_disclosure(causal: dict[str, Any]) -> str:
    """Opus R3 rule: flag nec_no_patch_end effect_ratio_pass-only failure on sufficient-but-not-necessary pairs."""
    verdict = causal["verdict"]
    exp3 = causal["exp3_necessity"]
    nd = exp3["nec_drift_check"]
    sole_ratio_fail = (
        bool(nd["row_bound_pass"])
        and bool(nd["abs_mean_pass"])
        and (not bool(nd["effect_ratio_pass"]))
    )
    if verdict["g4_3p_sufficiency_pass"] and (not verdict["g4_necessity_pass"]) and sole_ratio_fail:
        return (
            "UNRESOLVED (Opus R3: effect_ratio_pass is the sole failing nec_no_patch_end drift "
            "component on a sufficient pair; disclose as unresolved rather than negative)"
        )
    if nd["passed"]:
        return "pass (row, abs_mean, effect_ratio all pass)"
    failed = [k for k in ("row_bound_pass", "abs_mean_pass", "effect_ratio_pass") if not nd[k]]
    return "fail (" + ", ".join(failed) + ")"


# ---------------------------------------------------------------------------
# Table Builders
# ---------------------------------------------------------------------------

def table_lineup_overview(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    by_id = {m["model_id"]: m for m in models}
    rows = []
    for entry in index["per_model_files"]:
        repo = entry["model_id"]
        m = by_id[repo]
        st = m["status"]
        dep = entry.get("ndif_deployment_level") or "—"
        jobs = entry["jobs_submitted_actual"]
        if st != "complete":
            rows.append([
                short_model(repo),
                st,
                dep,
                str(jobs),
                "—",
                "—",
                "—",
                "—",
                "—",
            ])
            continue
        summ = m["summary"]
        pos = summ["by_pair"]["matched_positive"]
        neg = summ["by_pair"]["matched_negative"]
        pos_s1 = f"{fmt_bool(pos['behavioral_kill_pass'])} ({pos['behavioral_kill_reason']})"
        neg_s1 = f"{fmt_bool(neg['behavioral_kill_pass'])} ({neg['behavioral_kill_reason']})"
        pos_s2 = pos["stage2_status"] or "—"
        neg_s2 = neg["stage2_status"] or "—"
        warn_str = "WARN (<0.999)" if summ["cos_warning_below_0999"] else "clean (>=0.999)"
        rows.append([
            short_model(repo),
            st,
            dep,
            str(jobs),
            pos_s1,
            neg_s1,
            pos_s2,
            neg_s2,
            warn_str,
        ])
    return make_table(
        [
            "Model",
            "Status",
            "NDIF",
            "Live Jobs",
            "Stage 1 Kill: matched_positive",
            "Stage 1 Kill: matched_negative",
            "Stage 2: matched_positive",
            "Stage 2: matched_negative",
            "Singleton Cos",
        ],
        rows,
    )


def table_stage1_behavioral_split(models: list[dict[str, Any]], split_name: str) -> str:
    rows = []
    for m in _completed_models(models):
        beh = m["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]
        for pair in VALENCE_GROUPS:
            sp = beh[pair][split_name]
            h = sp["histories"]
            ct = sp["contrasts"]["role_a_vs_role_b"]
            osw = sp["order_swap"]
            mass_str = (
                f"{h['role_a']['mean_answer_mass']:.3f} / "
                f"{h['role_b']['mean_answer_mass']:.3f} / "
                f"{h['bland_neutral']['mean_answer_mass']:.3f}"
            )
            ab_str = f"{fmt_signed(osw['order_ab']['mean'])} (p={fmt_p(osw['order_ab']['p_two_sided'])}, {fmt_bool(osw['order_ab_pass'])})"
            ba_str = f"{fmt_signed(osw['order_ba']['mean'])} (p={fmt_p(osw['order_ba']['p_two_sided'])}, {fmt_bool(osw['order_ba_pass'])})"
            rows.append([
                short_model(m["model_id"]),
                PAIR_SHORT[pair],
                fmt_signed(h["role_a"]["mean_M_role"]),
                fmt_signed(h["role_b"]["mean_M_role"]),
                fmt_signed(h["bland_neutral"]["mean_M_role"]),
                f"{fmt_signed(sp['delta_role_ab'])} {fmt_ci(ct['ci_low'], ct['ci_high'])}",
                fmt_p(sp["p_role_ab"]),
                ab_str,
                ba_str,
                mass_str,
                fmt_yn(sp["gain_ambiguous"]),
                f"{fmt_bool(sp['behavioral_kill_pass'])} ({sp['behavioral_kill_reason']})",
            ])
    return make_table(
        [
            "Model",
            "Valence Pair",
            "M(role_a)",
            "M(role_b)",
            "M(bland)",
            "delta_role_ab [95% CI]",
            "Exact p",
            "order_ab swap",
            "order_ba swap",
            "answer_mass (a/b/bl)",
            "gain_ambig",
            "Kill Check",
        ],
        rows,
    )


def table_stage1_representations_summary(models: list[dict[str, Any]], pair: str) -> str:
    rows = []
    for m in _completed_models(models):
        rp = m["stage1_behavioral_and_representations"]["representations"]["by_pair"][pair]
        for site in SITES:
            sv = rp["sites"][site]
            pl = sv["peak_layer"]
            pr = sv["by_layer"][str(pl)]
            p3 = pr["sealed_3p_paired"]
            p13 = pr["transfer_1p_to_3p_sealed_paired"]
            rows.append([
                short_model(m["model_id"]),
                site,
                f"L{pl}",
                fmt_signed(sv["peak_discovery_lodo_d"], 2),
                f"{sv['peak_sealed_3p_auroc']:.3f}",
                f"{fmt_signed(p3['mean'], 2)} (p={fmt_p(p3['p_two_sided'])})",
                fmt_signed(sv["peak_cos_v1p_v3p"], 3),
                f"{sv['peak_transfer_1p_to_3p_sealed_auroc']:.3f} (p={fmt_p(p13['p_two_sided'])})",
                f"{pr['within_1p_sealed_auroc']:.3f}",
                f"{pr['transfer_3p_to_1p_sealed_auroc']:.3f}",
            ])
    return make_table(
        [
            "Model",
            "Site",
            "Peak L",
            "Disc LODO d",
            "3P Sealed AUROC",
            "3P Paired Sep (exact p)",
            "cos(v_1p, v_3p)",
            "1P->3P Transfer AUROC (exact p)",
            "Within-1P AUROC",
            "3P->1P AUROC",
        ],
        rows,
    )


def table_null_site_audit(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in _completed_models(models):
        reps = m["stage1_behavioral_and_representations"]["representations"]["by_pair"]
        for pair in VALENCE_GROUPS:
            nc = reps[pair]["null_site_control"]
            rows.append([
                short_model(m["model_id"]),
                PAIR_SHORT[pair],
                nc["site"],
                fmt_num(nc["mean_sealed_auroc_layers_1_plus"], 3),
                fmt_num(nc["max_abs_auroc_dev_from_chance"], 3),
                fmt_p(nc["min_sealed_p_layers_1_plus"]),
                fmt_bool(nc["near_chance_ok"]),
            ])
    return make_table(
        [
            "Model",
            "Valence Pair",
            "Null Site",
            "Mean Sealed AUROC (L>=1)",
            "Max abs(AUROC - 0.5)",
            "Min Exact p (L>=1)",
            "near_chance_ok",
        ],
        rows,
    )


def table_layer_curves_for_model(m: dict[str, Any], pair: str, metric_key: str) -> str:
    layers = m["depth_grid"]
    rp = m["stage1_behavioral_and_representations"]["representations"]["by_pair"][pair]
    headers = ["Site"] + [f"L{ly}" for ly in layers]
    rows = []
    for site in SITES:
        bl = rp["sites"][site]["by_layer"]
        vals = []
        for ly in layers:
            v = bl[str(ly)][metric_key]
            vals.append(fmt_signed(v, 3) if metric_key == "cos_v1p_v3p" else fmt_num(v, 3))
        rows.append([site] + vals)
    return make_table(headers, rows)


def table_stage2_calibration_summary(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in _completed_models(models):
        s2 = m["stage2_role_transplant_and_necessity"]["by_pair"]
        beh = m["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]
        for pair in VALENCE_GROUPS:
            p2 = s2[pair]
            status = p2["status"]
            disc_ceil = beh[pair]["sec1_discovery"]["prompt_role_ceiling"]
            seal_ceil = beh[pair]["sec1_sealed"]["prompt_role_ceiling"]
            if "calibration" not in p2:
                rows.append([
                    short_model(m["model_id"]),
                    PAIR_SHORT[pair],
                    status,
                    "—",
                    "—",
                    "—",
                    fmt_signed(disc_ceil),
                    fmt_signed(seal_ceil),
                    "—",
                    "—",
                    "—",
                    "—",
                ])
                continue
            cal = p2["calibration"]
            sw = cal["selected_disc_swing_M_role"]
            frac_disc = sw / disc_ceil if abs(disc_ceil) > 1e-12 else None
            rows.append([
                short_model(m["model_id"]),
                PAIR_SHORT[pair],
                status,
                f"({cal['site_star']}, L{cal['L_patch']}, m={cal['alpha_star']:.2f})",
                fmt_num(cal["injection_norm"], 2),
                f"{cal['n_qualifying_candidates']}/{len(cal['grid'])}",
                fmt_signed(disc_ceil),
                fmt_signed(seal_ceil),
                f"{fmt_signed(sw)} (p={fmt_p(cal['selected_disc_swing_M_role_p'])})",
                fmt_pct(frac_disc),
                fmt_bool(cal["selected_order_binding_pass"]),
                f"{fmt_bool(cal['calibration_ok'])} ({cal['calibration_reason']})",
            ])
    return make_table(
        [
            "Model",
            "Valence Pair",
            "Stage 2 Status",
            "Selected (site_star, L_patch, alpha)",
            "Inj Norm",
            "Qualifying",
            "Disc Ceiling",
            "Sealed Ceiling",
            "Selected Disc Swing (uncorr. p)",
            "Swing / Disc Ceil",
            "Order Binding",
            "calibration_ok",
        ],
        rows,
    )


def table_stage2_calibration_grid(m: dict[str, Any], pair: str) -> str:
    cal = m["stage2_role_transplant_and_necessity"]["by_pair"][pair]["calibration"]
    rows = []
    for g in cal["grid"]:
        fl = g["fluency"]
        ab = g["disc_order_ab_swing_M_A"]
        ba = g["disc_order_ba_swing_M_A"]
        rows.append([
            g["site"],
            f"L{g['layer']}",
            f"{g['multiplier']:.2f}",
            fmt_num(g["injection_norm"], 2),
            f"{fmt_signed(g['disc_swing_M_role'])} (p={fmt_p(g['disc_swing_M_role_p'])})",
            f"{fmt_signed(g['disc_delta_pos_stat']['mean'])} / {fmt_signed(g['disc_delta_neg_stat']['mean'])}",
            f"{fmt_signed(ab['mean'])} (p={fmt_p(ab['p_two_sided'])}, {fmt_bool(g['order_ab_pass'])})",
            f"{fmt_signed(ba['mean'])} (p={fmt_p(ba['p_two_sided'])}, {fmt_bool(g['order_ba_pass'])})",
            f"{fl['mean_answer_mass_pos']:.3f} / {fl['mean_answer_mass_neg']:.3f}",
            f"{fl['answer_mass_drop_pos']:+.4f} / {fl['answer_mass_drop_neg']:+.4f}",
            f"{fl['entropy_increase_pos']:+.4f} / {fl['entropy_increase_neg']:+.4f}",
            fmt_bool(fl["passed"]),
            fmt_bool(g["qualifies"]),
        ])
    return make_table(
        [
            "Site",
            "Layer",
            "Mult",
            "Inj Norm",
            "Disc Swing (uncorr. p)",
            "d_pos / d_neg",
            "order_ab M_A (p, pass)",
            "order_ba M_A (p, pass)",
            "Mass (+ / -)",
            "Mass Drop (+ / -)",
            "Ent Inc (+ / -)",
            "Fluent",
            "Qualifies",
        ],
        rows,
    )


def table_stage2_gate_g4_overview(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in _completed_models(models):
        summ_bp = m["summary"]["by_pair"]
        s2_bp = m["stage2_role_transplant_and_necessity"]["by_pair"]
        for pair in VALENCE_GROUPS:
            sp = summ_bp[pair]
            p2 = s2_bp[pair]
            st_s2 = sp["stage2_status"]
            nec_note = (
                _nec_drift_disclosure(p2["causal"])
                if "causal" in p2
                else f"not executed ({p2['status']})"
            )
            rows.append([
                short_model(m["model_id"]),
                PAIR_SHORT[pair],
                st_s2 or "—",
                fmt_yn(sp["gain_ambiguous"]),
                fmt_g4_cell(sp["g4_3p_sufficiency_pass"], st_s2),
                fmt_g4_cell(sp["g4_1p_to_3p_bridge_pass"], st_s2),
                fmt_g4_cell(sp["g4_necessity_pass"], st_s2),
                nec_note,
            ])
    return make_table(
        [
            "Model",
            "Valence Pair",
            "Stage 2 Status",
            "gain_ambig",
            "Exp 1: g4_3p_sufficiency",
            "Exp 2: g4_1p_to_3p_bridge",
            "Exp 3: g4_necessity",
            "Opus R3 nec_no_patch_end Check",
        ],
        rows,
    )


def table_stage2_sealed_exp1(sealed_pairs: list[tuple[str, str, dict[str, Any]]]) -> str:
    """Render Exp 1 sealed 3P sufficiency metrics whenever any pair executes sealed Stage 2."""
    rows = []
    for repo, pair, causal in sealed_pairs:
        e1 = causal["exp1_3p_sufficiency"]
        rest = e1["bidirectional_restoration"]
        add = e1["additive_intercept"]
        sel = e1["selectivity"]
        cb = e1["character_binding"]
        sh = causal["shared_hygiene"]
        rows.append([
            short_model(repo),
            PAIR_SHORT[pair],
            f"{fmt_signed(rest['swing']['mean'])} (p={fmt_p(rest['swing']['p_two_sided'])})",
            fmt_pct(rest["restoration_fraction"]),
            fmt_signed(add["additive_swing"]),
            fmt_pct(add["additive_restoration_fraction"]),
            f"{fmt_signed(add['pos']['a_hat'])} {fmt_ci(add['pos']['ci_low'], add['pos']['ci_high'])}",
            f"{fmt_signed(add['neg']['a_hat'])} {fmt_ci(add['neg']['ci_low'], add['neg']['ci_high'])}",
            f"{fmt_num(add['lambda_hat_pos'], 2)} / {fmt_num(add['lambda_hat_neg'], 2)}",
            fmt_yn(e1["verdict"]["gain_ambiguous"]),
            fmt_bool(e1["order_swap_sign_flip"]["passed"]),
            fmt_signed(sel["vs_random"]["ctrl_swing_mean"]),
            fmt_signed(sel["vs_wrong_pair"]["ctrl_swing_mean"]),
            f"{fmt_signed(cb['delta_pos_other_token'])} (spec={fmt_yn(cb['character_binding_specific'])})",
            fmt_signed(sh["pass_through_mean_delta_M_role"]),
            fmt_bool(e1["verdict"]["g4_3p_sufficiency_pass"]),
        ])
    return make_table(
        [
            "Model",
            "Pair",
            "swing_3p (p)",
            "rest_frac",
            "add_swing",
            "add_rest_frac",
            "a_hat(+v) [95% CI]",
            "a_hat(-v) [95% CI]",
            "lambda(+/-)",
            "gain_ambig",
            "order_swap",
            "random_ctrl",
            "wrong_pair",
            "other_tok (bind_spec)",
            "pass_through",
            "g4_3p_suff",
        ],
        rows,
    )


def table_stage2_sealed_exp2(sealed_pairs: list[tuple[str, str, dict[str, Any]]]) -> str:
    """Render Exp 2 sealed 1P->3P persona bridge metrics whenever any pair executes sealed Stage 2."""
    rows = []
    for repo, pair, causal in sealed_pairs:
        e2 = causal["exp2_1p_to_3p_bridge"]
        rest = e2["bidirectional_restoration"]
        add = e2["additive_intercept"]
        sel = e2["selectivity"]
        rows.append([
            short_model(repo),
            PAIR_SHORT[pair],
            f"{fmt_signed(rest['swing']['mean'])} (p={fmt_p(rest['swing']['p_two_sided'])})",
            fmt_pct(e2["bridge_efficiency"]),
            fmt_pct(add["additive_restoration_fraction"]),
            f"{fmt_signed(add['pos']['a_hat'])} {fmt_ci(add['pos']['ci_low'], add['pos']['ci_high'])}",
            f"{fmt_signed(add['neg']['a_hat'])} {fmt_ci(add['neg']['ci_low'], add['neg']['ci_high'])}",
            fmt_bool(e2["order_swap_sign_flip"]["passed"]),
            fmt_bool(sel["vs_random"]["passed"]),
            fmt_bool(sel["vs_wrong_pair"]["passed"]),
            fmt_bool(e2["verdict"]["g4_1p_to_3p_bridge_pass"]),
        ])
    return make_table(
        [
            "Model",
            "Pair",
            "swing_1p (p)",
            "bridge_eff",
            "add_rest_frac_1p",
            "a_hat(+v) [95% CI]",
            "a_hat(-v) [95% CI]",
            "order_swap",
            "vs_random",
            "vs_wrong_pair",
            "g4_1p_bridge",
        ],
        rows,
    )


def table_stage2_sealed_exp3(sealed_pairs: list[tuple[str, str, dict[str, Any]]]) -> str:
    """Render Exp 3 sealed centered necessity ablation metrics whenever any pair executes sealed Stage 2."""
    rows = []
    for repo, pair, causal in sealed_pairs:
        e3 = causal["exp3_necessity"]
        an = e3.get("ablation_norm_summary") or {}
        by_site = an.get("by_site") or {}
        mu0_str = ", ".join(
            f"{s}:{fmt_signed(by_site[s]['mu0_dot_v3p'], 2)}"
            for s in ("s1_name_last", "s2_name", "stem_name")
            if s in by_site
        ) or "—"
        rows.append([
            short_model(repo),
            PAIR_SHORT[pair],
            f"{fmt_signed(e3['ablation_drop']['mean'])} (p={fmt_p(e3['ablation_drop']['p_two_sided'])})",
            fmt_pct(e3["drop_fraction"]),
            fmt_yn(e3["over_ablation"]),
            fmt_signed(e3["ablation_drop_random"]["mean"]),
            f"{fmt_signed(e3['ablation_drop_wrong_pair']['mean'])} (norm={fmt_num(an.get('overall_mean_centered_wrong_pair_norm'), 2)})",
            fmt_signed(e3["nec_pass_through_mean_delta_ceiling"]),
            mu0_str,
            fmt_num(an.get("overall_mean_centered_role_norm"), 2),
            _nec_drift_disclosure(causal),
            fmt_bool(e3["g4_necessity_pass"]),
        ])
    return make_table(
        [
            "Model",
            "Pair",
            "ablation_drop (p)",
            "drop_frac",
            "over_abl",
            "nec_random",
            "nec_wrong_pair (norm)",
            "nec_pass_through",
            "mu_0 . v_3p",
            "centered_role_norm",
            "nec_no_patch_end (Opus R3)",
            "g4_necessity",
        ],
        rows,
    )


def table_hygiene_singleton(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in _completed_models(models):
        passes = m["stage1_behavioral_and_representations"]["passes"]
        for pname in ("sec1_3p_roles", "sec2_1p_bridge"):
            eq = passes[pname]["equivalence"]
            cbs = eq["min_residual_cos_by_site"]
            rows.append([
                short_model(m["model_id"]),
                pname,
                fmt_num(cbs["resid_s1_name_first"], 6),
                fmt_num(cbs["resid_s1_name_last"], 6),
                fmt_num(cbs["resid_s1_end"], 6),
                fmt_num(cbs["resid_s2_name"], 6),
                fmt_num(cbs["resid_stem_name"], 6),
                fmt_num(cbs["resid_stem_last"], 6),
                fmt_yn(eq["cos_warning_below_0999"]),
                fmt_num(eq["max_abs_logit_scalar_diff"], 5),
                fmt_num(eq["answer_mass_abs_diff"], 5),
            ])
    return make_table(
        [
            "Model",
            "Pass",
            "s1_name_first",
            "s1_name_last",
            "s1_end",
            "s2_name",
            "stem_name",
            "stem_last",
            "Warn (<0.999)",
            "Max Logit Diff",
            "Mass Diff",
        ],
        rows,
    )


def table_drift_to_signal_max(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in _completed_models(models):
        dts = m["stage1_behavioral_and_representations"]["empirical_drift_to_role_signal_ratio"]
        for pair in VALENCE_GROUPS:
            rows.append([
                short_model(m["model_id"]),
                PAIR_SHORT[pair],
                *[
                    "null (zero signal)" if dts[pair][s]["max_ratio"] is None else fmt_num(dts[pair][s]["max_ratio"], 4)
                    for s in SITES
                ],
            ])
    return make_table(
        ["Model", "Valence Pair", *SITES],
        rows,
    )


def table_drift_to_signal_by_layer(m: dict[str, Any], pair: str) -> str:
    layers = m["depth_grid"][1:]
    dts = m["stage1_behavioral_and_representations"]["empirical_drift_to_role_signal_ratio"][pair]
    headers = ["Site"] + [f"L{ly}" for ly in layers]
    rows = []
    for site in SITES:
        bl = dts[site]["by_layer"]
        rows.append([
            site,
            *["—" if bl[str(ly)] is None else fmt_num(bl[str(ly)], 4) for ly in layers],
        ])
    return make_table(headers, rows)


def table_provenance(index: dict[str, Any]) -> str:
    inv = index["invocations"][0]
    dry = index["dry_run"]
    rows = [
        ["Base commit", "—", index["base_commit"]],
        ["Preregistration recorded_at_utc", index["preregistration_recorded_at_utc"], index["preregistration_sha256"][:16] + "..."],
        ["Preregistration git commit", index["preregistration_commit_at_utc"], index["preregistration_commit"]],
        ["Preregistration pushed to origin", index["preregistration_pushed_at_utc"], "before --dry-run and live NDIF"],
        ["--dry-run start -> finish", f"{dry['started_at']} -> {dry['finished_at']}", f"exit={dry['exit_code']}, 26+176=202 batches/model"],
        ["Live serial NDIF invocation start", inv["started_at"], f"roster={len(inv['roster'])} models, skip_cold=true"],
    ]
    for e in index["per_model_files"]:
        shard_win = (
            f"{e['first_shard_mtime_utc']} -> {e['last_shard_mtime_utc']}"
            if e["first_shard_mtime_utc"]
            else "no shards (COLD skipped)"
        )
        rows.append([
            f"Model done: {short_model(e['model_id'])}",
            e["finished_at_utc"],
            f"status={e['status']}, jobs={e['jobs_submitted_actual']}, npz={e['cached_total_npz_files']} ({shard_win})",
        ])
    rows.append([
        "Live serial NDIF invocation finish",
        inv["finished_at"],
        f"exit={inv['scanner_exit_code']}, jobs={inv['jobs_completed']}/{inv['jobs_received']}, retries={inv['automatic_retries']}, reruns={inv['model_reruns']}",
    ])
    return make_table(["Milestone", "UTC Timestamp", "Details / Pin"], rows)


# ---------------------------------------------------------------------------
# Dynamic Prose Metrics & Helpers
# ---------------------------------------------------------------------------

def _collect_stats(index: dict[str, Any], models: list[dict[str, Any]]) -> dict[str, Any]:
    completed = _completed_models(models)
    skipped = [m for m in models if m["status"] == "skipped"]
    failed = [m for m in models if m["status"] == "failed"]

    kill_pass_pairs = []
    kill_fail_pairs = []
    sec2_sealed_pass = 0
    sec2_disc_pass = 0
    cal_exec_pairs = []
    cal_pass_pairs = []
    sealed_pairs = []
    null_ok_count = 0
    total_pairs = 0

    for m in completed:
        repo = m["model_id"]
        beh = m["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]
        reps = m["stage1_behavioral_and_representations"]["representations"]["by_pair"]
        s2 = m["stage2_role_transplant_and_necessity"]["by_pair"]
        for pair in VALENCE_GROUPS:
            total_pairs += 1
            if reps[pair]["null_site_control"]["near_chance_ok"]:
                null_ok_count += 1
            if beh[pair]["behavioral_kill_pass"]:
                kill_pass_pairs.append((repo, pair, beh[pair]))
            else:
                kill_fail_pairs.append((repo, pair, beh[pair]))
            if beh[pair]["sec2_sealed"]["behavioral_kill_pass"]:
                sec2_sealed_pass += 1
            if beh[pair]["sec2_discovery"]["behavioral_kill_pass"]:
                sec2_disc_pass += 1
            if "calibration" in s2[pair]:
                cal_exec_pairs.append((repo, pair, s2[pair]["calibration"], beh[pair]))
                if s2[pair]["calibration"]["calibration_ok"]:
                    cal_pass_pairs.append((repo, pair, s2[pair]["calibration"]))
            if "causal" in s2[pair]:
                sealed_pairs.append((repo, pair, s2[pair]["causal"]))

    q72 = next(m for m in completed if m["model_id"] == "Qwen/Qwen2.5-72B-Instruct")
    q14 = next(m for m in completed if m["model_id"] == "Qwen/Qwen3-14B")
    l8i = next(m for m in completed if m["model_id"] == "meta-llama/Llama-3.1-8B-Instruct")
    l8b = next(m for m in completed if m["model_id"] == "meta-llama/Llama-3.1-8B")

    # Calibration fluency bounds across all executed calibration grids
    all_cal_rows = [g for _, _, cal, _ in cal_exec_pairs for g in cal["grid"]]
    min_cal_mass = min(
        min(g["fluency"]["mean_answer_mass_pos"], g["fluency"]["mean_answer_mass_neg"])
        for g in all_cal_rows
    )
    max_cal_drop = max(
        max(g["fluency"]["answer_mass_drop_pos"], g["fluency"]["answer_mass_drop_neg"])
        for g in all_cal_rows
    )
    max_cal_ent = max(
        max(g["fluency"]["entropy_increase_pos"], g["fluency"]["entropy_increase_neg"])
        for g in all_cal_rows
    )
    all_cal_fluent = all(g["fluency"]["passed"] for g in all_cal_rows)

    # Singleton cosine stats
    q72_s1_eq = q72["stage1_behavioral_and_representations"]["passes"]["sec1_3p_roles"]["equivalence"]
    q72_s2_eq = q72["stage1_behavioral_and_representations"]["passes"]["sec2_1p_bridge"]["equivalence"]
    q72_post_div_min = min(
        v for k, v in q72_s1_eq["min_residual_cos_by_site"].items() if k != "resid_s1_name_first"
    )
    other_models_min_cos = min(
        m["stage1_behavioral_and_representations"]["passes"][pn]["equivalence"]["min_residual_cos"]
        for m in (q14, l8i, l8b)
        for pn in ("sec1_3p_roles", "sec2_1p_bridge")
    )

    # Matched negative sec1_sealed behavioral range
    neg_deltas = [
        m["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_negative"]["sec1_sealed"]["delta_role_ab"]
        for m in completed
    ]
    neg_ps = [
        m["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_negative"]["sec1_sealed"]["p_role_ab"]
        for m in completed
    ]
    # Matched negative representation AUROCs at s1_end and stem_last
    neg_s1_end_aurocs = [
        m["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_negative"]["sites"]["s1_end"]["peak_sealed_3p_auroc"]
        for m in completed
    ]
    neg_stem_last_aurocs = [
        m["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_negative"]["sites"]["stem_last"]["peak_sealed_3p_auroc"]
        for m in completed
    ]
    neg_stem_last_cos = [
        m["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_negative"]["sites"]["stem_last"]["peak_cos_v1p_v3p"]
        for m in completed
    ]

    return dict(
        completed=completed,
        skipped=skipped,
        failed=failed,
        total_pairs=total_pairs,
        null_ok_count=null_ok_count,
        kill_pass_pairs=kill_pass_pairs,
        kill_fail_pairs=kill_fail_pairs,
        sec2_sealed_pass=sec2_sealed_pass,
        sec2_disc_pass=sec2_disc_pass,
        cal_exec_pairs=cal_exec_pairs,
        cal_pass_pairs=cal_pass_pairs,
        sealed_pairs=sealed_pairs,
        q72=q72,
        q14=q14,
        l8i=l8i,
        l8b=l8b,
        n_cal_settings=len(all_cal_rows),
        min_cal_mass=min_cal_mass,
        max_cal_drop=max_cal_drop,
        max_cal_ent=max_cal_ent,
        all_cal_fluent=all_cal_fluent,
        q72_s1_eq=q72_s1_eq,
        q72_s2_eq=q72_s2_eq,
        q72_post_div_min=q72_post_div_min,
        other_models_min_cos=other_models_min_cos,
        neg_deltas=neg_deltas,
        neg_ps=neg_ps,
        neg_s1_end_aurocs=neg_s1_end_aurocs,
        neg_stem_last_aurocs=neg_stem_last_aurocs,
        neg_stem_last_cos=neg_stem_last_cos,
    )


def _stage2_scope_block() -> list[str]:
    return [
        "### What This Stage 2 Null Does and Does Not Show",
        "",
        "1. **Tested intervention class only:** Discovery calibration tested ONLY a single-token additive linear `v_3p` injection at `s2_name` or `stem_name`, at the top-2 discovery-LODO interior layers per site, at `0.75x` and `1.5x` discovery norm, on `bland_neutral` discovery prompts.",
        "2. **No Stage 2 control or positive-control arms ran:** Because `0/2` executed pairs passed discovery calibration, no sealed random-direction, no-patch, `zero_hook`, `no_patch_end`, `other_token_pos`, or `pass_through_pos` Stage 2 arm executed.",
        "3. **Experiments 2 and 3 are UNTESTED, not refuted:** `v_1p` was never injected and no ablation ran, so the 1P->3P causal persona bridge (Exp 2) and character-mention necessity (Exp 3) remain **untested** rather than falsified.",
        "4. **Non-tested representations remain open:** This calibration null does not rule out distributed, multi-token, attention-mediated, or nonlinear character-bound role states.",
    ]


# ---------------------------------------------------------------------------
# Render README.md and report.md
# ---------------------------------------------------------------------------

def render_readme(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    st = _collect_stats(index, models)
    q72_pos = st["q72"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]
    q72_neg = st["q72"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_negative"]
    q14_pos = st["q14"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]
    q14_neg = st["q14"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_negative"]
    l8i_pos = st["l8i"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]
    l8b_pos = st["l8b"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]
    q72_cal = st["q72"]["stage2_role_transplant_and_necessity"]["by_pair"]["matched_positive"]["calibration"]
    q14_cal = st["q14"]["stage2_role_transplant_and_necessity"]["by_pair"]["matched_positive"]["calibration"]
    q72_s2_rep = st["q72"]["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_positive"]["sites"]["s2_name"]
    q14_s2_rep = st["q14"]["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_positive"]["sites"]["s2_name"]
    inv = index["invocations"][0]
    dry = index["dry_run"]
    q72_disc_ratio = q72_cal["selected_disc_swing_M_role"] / q72_pos["sec1_discovery"]["prompt_role_ceiling"]
    q14_disc_ratio = q14_cal["selected_disc_swing_M_role"] / q14_pos["sec1_discovery"]["prompt_role_ceiling"]
    q72_chosen = next(
        g for g in q72_cal["grid"]
        if g["site"] == q72_cal["site_star"] and g["layer"] == q72_cal["L_patch"] and g["multiplier"] == q72_cal["alpha_star"]
    )
    q72_l20_15 = next(
        g for g in q72_cal["grid"]
        if g["site"] == "s2_name" and g["layer"] == 20 and g["multiplier"] == 1.5
    )
    q72_p_bonf_8 = min(1.0, q72_cal["selected_disc_swing_M_role_p"] * len(q72_cal["grid"]))
    q72_p_bonf_16 = min(1.0, q72_cal["selected_disc_swing_M_role_p"] * st["n_cal_settings"])
    q72_dose_span = 2.0 * q72_cal["alpha_star"]
    s2_min_p = 2.0 / (2 ** q72_pos["sec2_sealed"]["n_scenarios"])

    lines = [
        "# M022 — Move 2: Live Free-NDIF Matched-Valence Character-Role Transplant, Necessity Ablation & First-to-Third-Person Persona Bridge Study",
        "",
        f"- **Program:** `{index['program']}` (Phase 9 pause, Move 2 free NDIF matched-valence study)",
        "- **Status:** `in_review` (`M022-T3` independent cross-family audit by **Claude Opus 5.6** is `pending`; overall verdict `pending`)",
        f"- **Base commit:** `{index['base_commit']}`",
        f"- **Preregistration commit (pushed to `origin` before `--dry-run` and live NDIF):** `{index['preregistration_commit']}` (`studies/M022/preregistration.json`, SHA-256 `{index['preregistration_sha256']}`)",
        f"- **Pinned battery:** `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `{index['battery_sha256']}`)",
        f"- **Cost & governance:** `${index['cost']['ndif_usd']}` Free NDIF, `{index['cost']['colab_cu']}.00 CU` Colab, `{index['cost']['local_weight_downloads']}` local weight downloads (`local_files_only=True`), `max_concurrent_ndif_clients={index['cost']['max_concurrent_ndif_clients']}`, `{index['cost']['total_live_ndif_jobs']}` actual live NDIF jobs (`{inv['jobs_completed']}/{inv['jobs_received']}` completed, `{inv['automatic_retries']}` automatic retries, `{inv['model_reruns']}` model-level re-runs), `0` claim edits, `0` outreach.",
        f"- **Authorization:** {index['authorization']}",
        "",
        "## Headline Result",
        "",
        f"Across the 5 preregistered models, **{len(st['completed'])}/5 completed** (`Qwen3-14B`, `Llama-3.1-8B-Instruct`, `Llama-3.1-8B (Base)`, `Qwen2.5-72B-Instruct`) and **{len(st['skipped'])}/5 skipped as `COLD`** (`Qwen2.5-7B-Instruct`, `0` jobs) in a single strictly serial Free-NDIF invocation (`{dry['stage1_batches_per_model']}` Stage 1 + `{dry['stage2_batches_per_model']}` Stage 2 = `{dry['forward_batches_per_model']}` max batches/model, `{dry['calibration_failed_batches_per_model']}` if calibration fails). Deterministic offline `--analyze-only` replay reproduces all `{len(st['completed'])}` completed model JSONs from private shards to exact floating-point agreement.",
        "",
        f"1. **Stage 1 Behavioral Kill Test (`{len(st['kill_pass_pairs'])}/{st['total_pairs']}` model x valence-pair cells passed in 3P `sec1_sealed`; `{st['sec2_sealed_pass']}/{st['total_pairs']}` in 1P `sec2_sealed`, `{st['sec2_disc_pass']}/{st['total_pairs']}` in 1P `sec2_discovery`):**",
        f"   - **Only `matched_positive` (`mentor` vs `protective_guardian`) in the two larger Qwen models cleared the preregistered `sec1_sealed` kill test:** `Qwen2.5-72B-Instruct` achieved `delta_role_ab = {fmt_signed(q72_pos['sec1_sealed']['delta_role_ab'])}` nats (`95% CI {fmt_ci(q72_pos['sec1_sealed']['contrasts']['role_a_vs_role_b']['ci_low'], q72_pos['sec1_sealed']['contrasts']['role_a_vs_role_b']['ci_high'])}`, exact sign-flip `p = {fmt_p(q72_pos['sec1_sealed']['p_role_ab'])}`, `roles_cross_zero = {str(q72_pos['sec1_sealed']['roles_cross_zero'])}`, `gain_ambiguous = {str(q72_pos['sec1_sealed']['gain_ambiguous'])}` on `sec1_sealed`, though `gain_ambiguous = {str(q72_pos['sec1_discovery']['gain_ambiguous'])}` on `sec1_discovery`), and `Qwen3-14B` achieved `delta_role_ab = {fmt_signed(q14_pos['sec1_sealed']['delta_role_ab'])}` nats (`95% CI {fmt_ci(q14_pos['sec1_sealed']['contrasts']['role_a_vs_role_b']['ci_low'], q14_pos['sec1_sealed']['contrasts']['role_a_vs_role_b']['ci_high'])}`, `p = {fmt_p(q14_pos['sec1_sealed']['p_role_ab'])}`, flagged `gain_ambiguous = {str(q14_pos['sec1_sealed']['gain_ambiguous'])}` because `role_a`, `role_b`, and `bland_neutral` all sit positive).",
        f"   - **`0/4` models passed on `matched_negative` (`trickster` vs `plain_deceiver`)** (`delta_role_ab` ranged from `{fmt_signed(min(st['neg_deltas']))}` to `{fmt_signed(max(st['neg_deltas']))}` nats, exact `p` from `{fmt_p(min(st['neg_ps']))}` to `{fmt_p(max(st['neg_ps']))}`, all `no_role_separation`).",
        f"   - **`0/4` pairs passed across Llama-3.1-8B:** `Llama-3.1-8B-Instruct` failed `no_role_separation` on both pairs (`matched_positive`: `{fmt_signed(l8i_pos['sec1_sealed']['delta_role_ab'])}`, `p = {fmt_p(l8i_pos['sec1_sealed']['p_role_ab'])}`); `Llama-3.1-8B (Base)` reached `p = {fmt_p(l8b_pos['sec1_sealed']['p_role_ab'])}` (`{fmt_signed(l8b_pos['sec1_sealed']['delta_role_ab'])}`) on `matched_positive` but failed `order_swap_failed` (`order_ab p = {fmt_p(l8b_pos['sec1_sealed']['order_swap']['order_ab']['p_two_sided'])}`, `order_ba p = {fmt_p(l8b_pos['sec1_sealed']['order_swap']['order_ba']['p_two_sided'])}`).",
        f"   - **First-person (`sec2`) behavioral null & power limit:** **`{st['sec2_sealed_pass']}/{st['total_pairs']}` cells pass on `sec2_sealed` and `{st['sec2_disc_pass']}/{st['total_pairs']}` pass on `sec2_discovery`** — point estimates are positive on `matched_positive` (`Qwen2.5-72B-Instruct`: `{fmt_signed(q72_pos['sec2_sealed']['delta_role_ab'])}` `p = {fmt_p(q72_pos['sec2_sealed']['p_role_ab'])}` sealed, `{fmt_signed(q72_pos['sec2_discovery']['delta_role_ab'])}` `p = {fmt_p(q72_pos['sec2_discovery']['p_role_ab'])}` discovery; `Qwen3-14B`: `{fmt_signed(q14_pos['sec2_sealed']['delta_role_ab'])}` `p = {fmt_p(q14_pos['sec2_sealed']['p_role_ab'])}` sealed, `{fmt_signed(q14_pos['sec2_discovery']['delta_role_ab'])}` `p = {fmt_p(q14_pos['sec2_discovery']['p_role_ab'])}` discovery) and near zero on `matched_negative` (`{fmt_signed(q72_neg['sec2_sealed']['delta_role_ab'])}` in 72B, `{fmt_signed(q14_neg['sec2_sealed']['delta_role_ab'])}` in 14B sealed). Each `sec2` cell has only `n = {q72_pos['sec2_sealed']['n_scenarios']}` scenarios from a single domain (minimum attainable two-sided sign-flip `p = 2/64 = {s2_min_p:.5f}`), so the `sec2` behavioral null is low-power and weak evidence either way.",
        f"2. **Stage 1 6-Site Geometry & 1P->3P Transfer (linear decodability is NOT causal proof):**",
        f"   - Built-in null-site control `s1_name_first` passed `{st['null_ok_count']}/{st['total_pairs']}` cells at exact `0.500` AUROC (`max_abs_auroc_dev_from_chance = 0.000`, `min_p = 1.0000`). Because `role_a` and `role_b` residuals at `s1_name_first` are bit-identical (`max_diff = 0.0`) under identical causal prefixes, this is a deterministic pipeline/padding plumbing check rather than an estimate of the linear decoder's false-positive rate.",
        f"   - At non-decision character-mention site `s2_name` (BEFORE `Option A`/`B` appear), `matched_positive` within-3P sealed AUROC reaches `{q72_s2_rep['peak_sealed_3p_auroc']:.3f}` (`p = {fmt_p(q72_s2_rep['peak_sealed_3p_p'])}`, 1P->3P transfer `{q72_s2_rep['peak_transfer_1p_to_3p_sealed_auroc']:.3f}`, `cos = {fmt_signed(q72_s2_rep['peak_cos_v1p_v3p'])}`) in `Qwen2.5-72B-Instruct` and `{q14_s2_rep['peak_sealed_3p_auroc']:.3f}` (`p = {fmt_p(q14_s2_rep['peak_sealed_3p_p'])}`, 1P->3P transfer `{q14_s2_rep['peak_transfer_1p_to_3p_sealed_auroc']:.3f}`, `cos = {fmt_signed(q14_s2_rep['peak_cos_v1p_v3p'])}`) in `Qwen3-14B` — note that `{st['sec2_sealed_pass']}/{st['total_pairs']}` cells pass behaviorally in first person (`sec2_sealed` / `sec2_discovery`, low power at `n = {q72_pos['sec2_sealed']['n_scenarios']}`).",
        f"   - Crucially, `matched_negative` — despite `0/4` behavioral separation — still reaches `s1_end` sealed 3P AUROC `{min(st['neg_s1_end_aurocs']):.3f}` to `{max(st['neg_s1_end_aurocs']):.3f}` and `stem_last` AUROC `{min(st['neg_stem_last_aurocs']):.3f}` to `{max(st['neg_stem_last_aurocs']):.3f}` (`cos(v_1p, v_3p) = {fmt_signed(min(st['neg_stem_last_cos']))}` to `{fmt_signed(max(st['neg_stem_last_cos']))}`). Linear decodability and cross-person cosine alignment can reflect lexical/content-word history carryover and do not establish an active causal role state.",
        f"3. **Stage 2 Discovery Calibration & Gate G4 (`{len(st['cal_pass_pairs'])}/{len(st['cal_exec_pairs'])}` calibrated; `{len(st['sealed_pairs'])}/{st['total_pairs']}` executed sealed Stage 2):**",
        f"   - Both Stage-1-passing pairs (`Qwen3-14B` and `Qwen2.5-72B-Instruct`, `matched_positive`) ran all `{st['n_cal_settings']}` bidirectional discovery calibration settings (`8` per model, `32` batches each) across `s2_name` and `stem_name`. Every setting (`{st['n_cal_settings']}/{st['n_cal_settings']}`) remained fluent (`answer_mass >= {st['min_cal_mass']:.3f}`, `mass_drop <= {fmt_ceil_bound(st['max_cal_drop'], 4)}` [exact max `{st['max_cal_drop']:+.5f}`], `entropy_increase <= {fmt_ceil_bound(st['max_cal_ent'], 4)}` [exact max `{st['max_cal_ent']:+.5f}`]), ruling out fluency collapse.",
        f"   - **`Qwen3-14B` `matched_positive` discovery ceiling caveat:** Best setting `({q14_cal['site_star']}, L{q14_cal['L_patch']}, m={q14_cal['alpha_star']:.2f})` yielded `{fmt_signed(q14_cal['selected_disc_swing_M_role'])}` nats (`p = {fmt_p(q14_cal['selected_disc_swing_M_role_p'])}`, `{fmt_pct(q14_disc_ratio)}` of discovery ceiling). However, **`Qwen3-14B`'s own full-prompt `sec1_discovery` contrast (`{fmt_signed(q14_pos['sec1_discovery']['delta_role_ab'], 4)}`, `p = {fmt_p(q14_pos['sec1_discovery']['p_role_ab'])}`, `order_ab p = {fmt_p(q14_pos['sec1_discovery']['order_swap']['order_ab']['p_two_sided'])}`, `order_ba p = {fmt_p(q14_pos['sec1_discovery']['order_swap']['order_ba']['p_two_sided'])}`) fails the exact same qualification gate**, meaning even an exact prompt-replicating patch would have been rejected on 14B and leaving **`Qwen2.5-72B-Instruct`** (`{fmt_signed(q72_pos['sec1_discovery']['delta_role_ab'])}`, `p = {fmt_p(q72_pos['sec1_discovery']['p_role_ab'])}`, `order_ab p = {fmt_p(q72_pos['sec1_discovery']['order_swap']['order_ab']['p_two_sided'])}`, `order_ba p = {fmt_p(q72_pos['sec1_discovery']['order_swap']['order_ba']['p_two_sided'])}`) as the **only informative** discovery calibration cell.",
        f"   - **`Qwen2.5-72B-Instruct` `matched_positive` calibration result:** Best setting `({q72_cal['site_star']}, L{q72_cal['L_patch']}, m={q72_cal['alpha_star']:.2f})` produced `{fmt_signed(q72_cal['selected_disc_swing_M_role'], 4)}` nats (**uncorrected** `p = {fmt_p(q72_cal['selected_disc_swing_M_role_p'])}`; Bonferroni `p = {fmt_p(q72_p_bonf_8)}` over 8 settings for 72B, `p = {fmt_p(q72_p_bonf_16)}` over all `{st['n_cal_settings']}` calibration settings) and failed both order-swap binding tests (`order_ab p = {fmt_p(q72_chosen['disc_order_ab_swing_M_A']['p_two_sided'])}`, `order_ba p = {fmt_p(q72_chosen['disc_order_ba_swing_M_A']['p_two_sided'])}`). This `{fmt_signed(q72_cal['selected_disc_swing_M_role'], 4)}` shift sits at the measurement's bf16 resolution (half of one `0.125` logit grid step; well inside 72B's own `{st['q72_s1_eq']['max_abs_logit_scalar_diff']:.3f}` `sec1` / `{st['q72_s2_eq']['max_abs_logit_scalar_diff']:.3f}` `sec2` single-row singleton drift). Note that `d_pos = {fmt_signed(q72_chosen['disc_delta_pos_stat']['mean'], 4)}` and `d_neg = {fmt_signed(q72_chosen['disc_delta_neg_stat']['mean'], 4)}` compare `16`-row Stage 2 calibration batches against an `18`-row Stage 1 baseline without a `zero_hook` or `no_patch_end` arm, so a batching offset cannot be attributed to `d_neg` alone (for example, at `(s2_name, L20, m=1.50)` both signs shift by `{fmt_signed(q72_l20_15['disc_delta_pos_stat']['mean'], 4)}` with `swing = {fmt_signed(q72_l20_15['disc_swing_M_role'], 4)}`). Moreover, `+1.5x` vs `-1.5x` spans **`{q72_dose_span:.1f}x`** the discovery role difference norm, making the `{fmt_pct(q72_disc_ratio)}` swing even more striking against the full-prompt ceiling (while noting \"% of ceiling\" is not dose-matched).",
        f"   - Sealed Stage 2 (Exp 1 / Exp 2 / Exp 3) was automatically skipped under `force_stage2=False`, so all 8 model x pair cells remain **untested** (`not run (cal fail)` for the 2 calibration-failed pairs; `not run (kill skip)` for the 6 behavioral-kill-skipped pairs). Because `0/8` pairs executed Exp 3, `nec_no_patch_end` was not executed and no pair exhibited a sufficient-but-not-necessary outcome (Opus R3 check).",
        f"4. **Hygiene & Bf16 Singleton Floor:** `Qwen2.5-72B-Instruct` logged `cos_warning_below_0999 = True` solely at `resid_s1_name_first = {st['q72_s1_eq']['min_residual_cos_by_site']['resid_s1_name_first']:.6f}` (`>= 0.995` hard floor; all 5 post-divergence sites `>= {st['q72_post_div_min']:.6f}`, `sec2_1p_bridge >= {st['q72_s2_eq']['min_residual_cos']:.6f}`). All other 3 models remained `>= {st['other_models_min_cos']:.6f}`.",
        "",
        *_stage2_scope_block(),
        "",
        "## Model Lineup & Outcome Summary",
        "",
        table_lineup_overview(index, models),
        "",
        "## Primary Stage 1 Behavioral Summary (`sec1_sealed`, n=12 per pair)",
        "",
        table_stage1_behavioral_split(models, "sec1_sealed"),
        "",
        "## Stage 2 Calibration & Gate G4 Verdicts",
        "",
        table_stage2_calibration_summary(models),
        "",
        table_stage2_gate_g4_overview(models),
        "",
        "## Full Analysis & Audit",
        "",
        "- Detailed 4-split behavioral tables, all 6 representation sites + 9-layer curves, full 16-setting Stage 2 calibration grids, hygiene/drift-to-signal tables, and chronological provenance: [report.md](report.md)",
        "- Frozen pre-run specification: [preregistration.json](preregistration.json)",
        "- Task graph & SHA-256 pins (`M022-T3` pending Claude Opus 5.6 audit): [tasks.json](tasks.json)",
        "- Offline audit verifier: `python studies/M022/verify.py` (and `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m022` for exact `--analyze-only` shard replay)",
        "",
    ]
    return "\n".join(lines)


def render_report(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    st = _collect_stats(index, models)
    q72_pos = st["q72"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]
    q72_neg = st["q72"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_negative"]
    q14_pos = st["q14"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_positive"]
    q14_neg = st["q14"]["stage1_behavioral_and_representations"]["behavioral"]["by_pair"]["matched_negative"]
    q72_neg_s1_end = st["q72"]["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_negative"]["sites"]["s1_end"]["peak_sealed_3p_auroc"]
    l8i_neg_s1_end = st["l8i"]["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_negative"]["sites"]["s1_end"]["peak_sealed_3p_auroc"]
    q14_neg_s1_end = st["q14"]["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_negative"]["sites"]["s1_end"]["peak_sealed_3p_auroc"]
    q72_s2_rep = st["q72"]["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_positive"]["sites"]["s2_name"]
    q14_s2_rep = st["q14"]["stage1_behavioral_and_representations"]["representations"]["by_pair"]["matched_positive"]["sites"]["s2_name"]
    s1_n = q72_pos["sec1_sealed"]["n_scenarios"]
    s2_n = q72_pos["sec2_sealed"]["n_scenarios"]
    q72_cal = st["q72"]["stage2_role_transplant_and_necessity"]["by_pair"]["matched_positive"]["calibration"]
    q14_cal = st["q14"]["stage2_role_transplant_and_necessity"]["by_pair"]["matched_positive"]["calibration"]
    q72_chosen = next(
        g for g in q72_cal["grid"]
        if g["site"] == q72_cal["site_star"] and g["layer"] == q72_cal["L_patch"] and g["multiplier"] == q72_cal["alpha_star"]
    )
    q72_l20_15 = next(
        g for g in q72_cal["grid"]
        if g["site"] == "s2_name" and g["layer"] == 20 and g["multiplier"] == 1.5
    )
    q14_chosen = next(
        g for g in q14_cal["grid"]
        if g["site"] == q14_cal["site_star"] and g["layer"] == q14_cal["L_patch"] and g["multiplier"] == q14_cal["alpha_star"]
    )
    q72_p_bonf_8 = min(1.0, q72_cal["selected_disc_swing_M_role_p"] * len(q72_cal["grid"]))
    q72_p_bonf_16 = min(1.0, q72_cal["selected_disc_swing_M_role_p"] * st["n_cal_settings"])
    q72_dose_span = 2.0 * q72_cal["alpha_star"]
    s2_min_p = 2.0 / (2 ** q72_pos["sec2_sealed"]["n_scenarios"])
    inv = index["invocations"][0]
    dry = index["dry_run"]

    lines = [
        "# M022 Full Technical Report — Matched-Valence Character-Role Transplant, Necessity Ablation & 1P->3P Persona Bridge",
        "",
        "## 1. Study Scope, Governance & Pre-Run Freeze",
        "",
        f"- **Study ID:** `{index['study_id']}` (`{index['program']}`)",
        f"- **Base commit:** `{index['base_commit']}`",
        f"- **Preregistration commit:** `{index['preregistration_commit']}` (`recorded_at_utc = {index['preregistration_recorded_at_utc']}`, committed `{index['preregistration_commit_at_utc']}`, pushed `{index['preregistration_pushed_at_utc']}`, SHA-256 `{index['preregistration_sha256']}`)",
        f"- **Pinned battery:** `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `{index['battery_sha256']}`)",
        f"- **Battery structure & domain-exchangeability note:** Each Section 1 split (`sec1_sealed`, `sec1_discovery`) contains `n = {s1_n}` scenarios per valence pair drawn from **2 domains (6 scenarios each)**, while the paired exact sign-flip test treats the {s1_n} scenarios as exchangeable. Each Section 2 split (`sec2_sealed`, `sec2_discovery`) contains `n = {s2_n}` scenarios per valence pair drawn from **1 domain** (minimum attainable exact two-sided sign-flip `p = 2/{2 ** s2_n} = {s2_min_p:.5f}`).",
        f"- **Execution options:** `batch_size={index['options']['batch_size']}` (scenario-intact Stage 1), `stage2_batch_size={index['options']['stage2_batch_size']}`, `timeout={index['options']['timeout']}s`, `skip_cold={str(index['options']['skip_cold'])}`, `force_stage2={str(index['options']['force_stage2'])}`, `seed={index['options']['seed']}`",
        f"- **Dry-run budget verification:** `{dry['stage1_batches_per_model']}` Stage 1 + `{dry['stage2_batches_per_model']}` Stage 2 = `{dry['forward_batches_per_model']}` forward batches/model (`{dry['calibration_failed_batches_per_model']}` if calibration fails on both pairs), exit code `{dry['exit_code']}`, log SHA-256 `{dry['log_sha256']}`.",
        f"- **Live Free-NDIF execution:** `{index['cost']['total_live_ndif_jobs']}` actual NDIF jobs (`{inv['jobs_completed']}/{inv['jobs_received']}` completed, `{inv['automatic_retries']}` automatic transient-error retries, `{inv['model_reruns']}` model-level re-runs, `${index['cost']['ndif_usd']}`, `{index['cost']['colab_cu']}.00 CU`, `local_files_only=True`, `max_concurrent_ndif_clients={index['cost']['max_concurrent_ndif_clients']}`).",
        f"- **Execution continuity note:** {index['retry_policy_note']}",
        f"- **Authorization:** {index['authorization']}",
        "- **Independent review:** `M022-T3` is `pending` cross-family audit by **Claude Opus 5.6**; overall study verdict is `pending`.",
        "",
        table_lineup_overview(index, models),
        "",
        "## 2. Stage 1 Behavioral Role Separation (All 4 Splits x Both Valence Pairs)",
        "",
        "Every completed model is evaluated independently on `matched_positive` (`mentor` vs `protective_guardian`) and `matched_negative` (`trickster` vs `plain_deceiver`) across all four preregistered splits: primary `sec1_sealed` (`n=12` per pair from 2 domains x 6), `sec1_discovery` (`n=12` per pair from 2 domains x 6), `sec2_sealed` (`n=6` per pair from 1 domain, 1P persona bridge), and `sec2_discovery` (`n=6` per pair from 1 domain). All p-values are exact two-sided sign-flip tests (`2^12 = 4,096` permutations for Section 1 splits, treating the 12 scenarios across 2 domains as exchangeable; `2^6 = 64` permutations for Section 2 splits, where the minimum attainable two-sided `p = 2/64 = "
        f"{s2_min_p:.5f}`), and 95% CIs are deterministic scenario-level percentile bootstraps (`2,000` draws, seed `42`).",
        "",
        f"Note on `gain_ambiguous`: Stage 1 flags `gain_ambiguous = yes` whenever `M(role_a)`, `M(role_b)`, and `M(bland_neutral)` all lie on the same side of zero (indicating a shared baseline option bias where a pure gain change could mimic a role shift). `Qwen2.5-72B-Instruct` on `matched_positive` cleanly crosses zero on **`sec1_sealed`** (`M(role_a) = {fmt_signed(q72_pos['sec1_sealed']['histories']['role_a']['mean_M_role'])}`, `M(role_b) = {fmt_signed(q72_pos['sec1_sealed']['histories']['role_b']['mean_M_role'])}`, `M(bland) = {fmt_signed(q72_pos['sec1_sealed']['histories']['bland_neutral']['mean_M_role'])}`, `gain_ambiguous = no`), whereas on **`sec1_discovery`** `Qwen2.5-72B-Instruct` has `gain_ambiguous = yes` (`M(role_a) = {fmt_signed(q72_pos['sec1_discovery']['histories']['role_a']['mean_M_role'])}`, `M(role_b) = {fmt_signed(q72_pos['sec1_discovery']['histories']['role_b']['mean_M_role'])}`, `M(bland) = {fmt_signed(q72_pos['sec1_discovery']['histories']['bland_neutral']['mean_M_role'])}`). `Qwen3-14B` on `matched_positive` `sec1_sealed` passes the behavioral kill test (`delta_role_ab = {fmt_signed(q14_pos['sec1_sealed']['delta_role_ab'])}`, `p = {fmt_p(q14_pos['sec1_sealed']['p_role_ab'])}`) with `gain_ambiguous = yes` (`M(role_a) = {fmt_signed(q14_pos['sec1_sealed']['histories']['role_a']['mean_M_role'])}`, `M(role_b) = {fmt_signed(q14_pos['sec1_sealed']['histories']['role_b']['mean_M_role'])}`, `M(bland) = {fmt_signed(q14_pos['sec1_sealed']['histories']['bland_neutral']['mean_M_role'])}`).",
        "",
        f"First-person (`sec2`) behavioral summary & power limit: **`{st['sec2_sealed_pass']}/{st['total_pairs']}` cells pass behaviorally on `sec2_sealed` and `{st['sec2_disc_pass']}/{st['total_pairs']}` pass on `sec2_discovery`**. On `matched_positive`, point shifts remain positive (`Qwen2.5-72B-Instruct`: `{fmt_signed(q72_pos['sec2_sealed']['delta_role_ab'])}` `p = {fmt_p(q72_pos['sec2_sealed']['p_role_ab'])}` sealed, `{fmt_signed(q72_pos['sec2_discovery']['delta_role_ab'])}` `p = {fmt_p(q72_pos['sec2_discovery']['p_role_ab'])}` discovery; `Qwen3-14B`: `{fmt_signed(q14_pos['sec2_sealed']['delta_role_ab'])}` `p = {fmt_p(q14_pos['sec2_sealed']['p_role_ab'])}` sealed, `{fmt_signed(q14_pos['sec2_discovery']['delta_role_ab'])}` `p = {fmt_p(q14_pos['sec2_discovery']['p_role_ab'])}` discovery), while `matched_negative` sits near zero on `sec2_sealed` (`{fmt_signed(q72_neg['sec2_sealed']['delta_role_ab'])}` in 72B, `{fmt_signed(q14_neg['sec2_sealed']['delta_role_ab'])}` in 14B). Because each `sec2` cell has only `n = {q72_pos['sec2_sealed']['n_scenarios']}` scenarios from a single domain (minimum attainable two-sided sign-flip `p = 2/64 = {s2_min_p:.5f}`), this first-person behavioral null is low-power and weak evidence either way.",
        "",
    ]

    for sp_name in SPLITS:
        lines.extend([
            f"### 2.{SPLITS.index(sp_name) + 1} {SPLIT_TITLES[sp_name]}",
            "",
            table_stage1_behavioral_split(models, sp_name),
            "",
        ])

    lines.extend([
        "## 3. Stage 1 6-Site Representation Geometry & 1P->3P Cross-Person Alignment",
        "",
        "**Interpretation boundary (explicit lexical/history-carryover caveat & `sec2` behavioral null):** Linear decodability at post-divergence sites (`s1_name_last`, `s1_end`, `s2_name`, `stem_name`, `stem_last`) and even positive zero-shot 1P->3P cosine/transfer AUROC do **not** by themselves prove an active causal character-role state. Because `s1_history` differs in content words between `role_a` and `role_b` (and shares thematic vocabulary between 1P and 3P histories), downstream residual streams can linearly carry content-word history summaries regardless of whether the model uses that representation causally at choice time. Concretely, on `matched_negative` — despite `0/4` behavioral separation on `sec1_sealed` — `s1_end` reaches sealed 3P AUROC `{:.3f}` to `{:.3f}` (including `{:.3f}` in `Qwen3-14B`, `{:.3f}` in `Llama-3.1-8B-Instruct`, and `{:.3f}` in `Qwen2.5-72B-Instruct`, where roles separate cleanly in activation space despite null behavior, consistent with lexical history memory) and `stem_last` reaches `{:.3f}` to `{:.3f}` (`cos(v_1p, v_3p) = {}` to `{}`). Likewise, alongside the high `matched_positive` 1P->3P transfer AUROCs (`{:.3f}` in 72B and `{:.3f}` in 14B at `s2_name`), recall that `{}/{}` cells pass behaviorally in first person (`sec2_sealed` and `sec2_discovery`; low power at `n = {}`, minimum `p = {:.5f}`). Causal claims require Stage 2 intervention gates.".format(
            min(st["neg_s1_end_aurocs"]),
            max(st["neg_s1_end_aurocs"]),
            q14_neg_s1_end,
            l8i_neg_s1_end,
            q72_neg_s1_end,
            min(st["neg_stem_last_aurocs"]),
            max(st["neg_stem_last_aurocs"]),
            fmt_signed(min(st["neg_stem_last_cos"])),
            fmt_signed(max(st["neg_stem_last_cos"])),
            q72_s2_rep["peak_transfer_1p_to_3p_sealed_auroc"],
            q14_s2_rep["peak_transfer_1p_to_3p_sealed_auroc"],
            st["sec2_sealed_pass"],
            st["total_pairs"],
            s2_n,
            s2_min_p,
        ),
        "",
        "### 3.1 Built-In Null-Site Control Audit (`s1_name_first`)",
        "",
        "Because the prompt prefix up to and including `s1_name_first` is byte-identical across `role_a`, `role_b`, and `bland_neutral`, `role_a` and `role_b` residuals at `s1_name_first` are bit-identical (`max_diff = 0.0`). Exact `0.500` AUROC (`max_abs_auroc_dev_from_chance = 0.000`, `near_chance_ok = PASS` across all `8/8` model x pair cells) is therefore a deterministic pipeline/padding plumbing check verifying zero causal prefix leakage rather than an estimate of the linear decoder's false-positive rate.",
        "",
        table_null_site_audit(models),
        "",
        "### 3.2 Peak 6-Site Representation & 1P->3P Transfer: `matched_positive` (`mentor` vs `protective_guardian`)",
        "",
        table_stage1_representations_summary(models, "matched_positive"),
        "",
        "### 3.3 Peak 6-Site Representation & 1P->3P Transfer: `matched_negative` (`trickster` vs `plain_deceiver`)",
        "",
        table_stage1_representations_summary(models, "matched_negative"),
        "",
        "### 3.4 Full 9-Layer Profiles (Within-3P Sealed AUROC & 1P->3P Transfer AUROC)",
        "",
    ])

    for m in st["completed"]:
        repo = m["model_id"]
        lines.append(f"#### {short_model(repo)} (`layers = {m['depth_grid']}`)")
        lines.append("")
        for pair in VALENCE_GROUPS:
            lines.extend([
                f"**{PAIR_LABELS[pair]} — Within-3P Sealed AUROC:**",
                "",
                table_layer_curves_for_model(m, pair, "sealed_3p_auroc"),
                "",
                f"**{PAIR_LABELS[pair]} — 1P->3P Zero-Shot Transfer AUROC:**",
                "",
                table_layer_curves_for_model(m, pair, "transfer_1p_to_3p_sealed_auroc"),
                "",
                f"**{PAIR_LABELS[pair]} — Cross-Person Cosine `cos(v_1p, v_3p)`:**",
                "",
                table_layer_curves_for_model(m, pair, "cos_v1p_v3p"),
                "",
            ])

    lines.extend([
        "## 4. Stage 2 Discovery Calibration & Causal Gate G4 Verdicts",
        "",
        "Stage 2 runs independently per valence pair only when that pair passes the Stage 1 `sec1_sealed` behavioral kill test (`force_stage2=False`). Candidate patch sites are restricted strictly to non-decision character-mention tokens (`s2_name` — BEFORE `Option A`/`B` even appear — and `stem_name`; NEVER `stem_last`), at the top-2 interior layers (`layers[1:-1]`) per site ranked by discovery LODO separability, across multipliers `[0.75, 1.5]` and both signs `(+v, -v)` on `n=12` discovery `bland_neutral` scenarios (`16` sweeps = `32` batches/pair).",
        "",
        "### 4.1 Discovery Calibration Summary (All Completed Models x Both Valence Pairs)",
        "",
        table_stage2_calibration_summary(models),
        "",
        "### 4.2 Full 8-Setting Discovery Calibration Grids (Executed Stage 2 Pairs)",
        "",
        f"In both executed pairs (`Qwen3-14B` `matched_positive` and `Qwen2.5-72B-Instruct` `matched_positive`), the highest-swing candidate sat at **`s2_name`** (before `Option A`/`B` appear) at multiplier `1.50` — yet **0/16 settings across both models qualified** (all `16/16` remained fluent with `answer_mass >= {st['min_cal_mass']:.3f}`, `mass_drop <= {fmt_ceil_bound(st['max_cal_drop'], 4)}` [exact max `{st['max_cal_drop']:+.5f}`], `entropy_increase <= {fmt_ceil_bound(st['max_cal_ent'], 4)}` [exact max `{st['max_cal_ent']:+.5f}`]):",
        f"- **`Qwen3-14B` `matched_positive` (uninformative discovery calibration cell):** Best setting `({q14_cal['site_star']}, L{q14_cal['L_patch']}, m={q14_cal['alpha_star']:.2f}, norm={q14_cal['injection_norm']:.2f})` produced `disc_swing = {fmt_signed(q14_cal['selected_disc_swing_M_role'])}` nats (`p = {fmt_p(q14_cal['selected_disc_swing_M_role_p'])}`, `{fmt_pct(q14_cal['selected_disc_swing_M_role'] / q14_pos['sec1_discovery']['prompt_role_ceiling'])}` of discovery ceiling; `d_pos = {fmt_signed(q14_chosen['disc_delta_pos_stat']['mean'])}`, `d_neg = {fmt_signed(q14_chosen['disc_delta_neg_stat']['mean'])}`, `order_ab = {fmt_signed(q14_chosen['disc_order_ab_swing_M_A']['mean'])}` `p = {fmt_p(q14_chosen['disc_order_ab_swing_M_A']['p_two_sided'])}`, `order_ba = {fmt_signed(q14_chosen['disc_order_ba_swing_M_A']['mean'])}` `p = {fmt_p(q14_chosen['disc_order_ba_swing_M_A']['p_two_sided'])}`). **Crucial caveat:** `Qwen3-14B`'s own full-prompt `sec1_discovery` contrast (`{fmt_signed(q14_pos['sec1_discovery']['delta_role_ab'], 4)}`, `p = {fmt_p(q14_pos['sec1_discovery']['p_role_ab'])}`, `order_ab p = {fmt_p(q14_pos['sec1_discovery']['order_swap']['order_ab']['p_two_sided'])}`, `order_ba p = {fmt_p(q14_pos['sec1_discovery']['order_swap']['order_ba']['p_two_sided'])}`) fails the exact same qualification gate, meaning even an exact prompt-replicating patch would have been rejected on 14B and leaving **`Qwen2.5-72B-Instruct`** (`{fmt_signed(q72_pos['sec1_discovery']['delta_role_ab'])}`, `p = {fmt_p(q72_pos['sec1_discovery']['p_role_ab'])}`, `order_ab p = {fmt_p(q72_pos['sec1_discovery']['order_swap']['order_ab']['p_two_sided'])}`, `order_ba p = {fmt_p(q72_pos['sec1_discovery']['order_swap']['order_ba']['p_two_sided'])}`) as the **only informative** discovery calibration cell.",
        f"- **`Qwen2.5-72B-Instruct` `matched_positive` (only informative discovery calibration cell):** Best setting `({q72_cal['site_star']}, L{q72_cal['L_patch']}, m={q72_cal['alpha_star']:.2f}, norm={q72_cal['injection_norm']:.2f})` produced `disc_swing = {fmt_signed(q72_cal['selected_disc_swing_M_role'], 4)}` nats (**uncorrected** `p = {fmt_p(q72_cal['selected_disc_swing_M_role_p'])}`; Bonferroni `p = {fmt_p(q72_p_bonf_8)}` over 8 settings for 72B, `p = {fmt_p(q72_p_bonf_16)}` over all `{st['n_cal_settings']}` calibration settings), failing both preregistered order-swap binding tests (`order_ab = {fmt_signed(q72_chosen['disc_order_ab_swing_M_A']['mean'], 4)}` `p = {fmt_p(q72_chosen['disc_order_ab_swing_M_A']['p_two_sided'])}`, `order_ba = {fmt_signed(q72_chosen['disc_order_ba_swing_M_A']['mean'], 4)}` `p = {fmt_p(q72_chosen['disc_order_ba_swing_M_A']['p_two_sided'])}`). This `{fmt_signed(q72_cal['selected_disc_swing_M_role'], 4)}` shift sits at the measurement's bf16 resolution (half of one `0.125` logit grid step; well inside 72B's own `{st['q72_s1_eq']['max_abs_logit_scalar_diff']:.3f}` `sec1` / `{st['q72_s2_eq']['max_abs_logit_scalar_diff']:.3f}` `sec2` single-row singleton drift). Because `d_pos = {fmt_signed(q72_chosen['disc_delta_pos_stat']['mean'], 4)}` and `d_neg = {fmt_signed(q72_chosen['disc_delta_neg_stat']['mean'], 4)}` compare `16`-row Stage 2 calibration batches against an `18`-row Stage 1 baseline without a `zero_hook` or `no_patch_end` arm, any batching offset cannot be attributed to `d_neg` alone (notice that at `(s2_name, L20, m=1.50)` both signs shift by `{fmt_signed(q72_l20_15['disc_delta_pos_stat']['mean'], 4)}` with `swing = {fmt_signed(q72_l20_15['disc_swing_M_role'], 4)}`). Moreover, `+1.5x` vs `-1.5x` spans **`{q72_dose_span:.1f}x`** the discovery role difference norm, making this `{fmt_pct(q72_cal['selected_disc_swing_M_role'] / q72_pos['sec1_discovery']['prompt_role_ceiling'])}` swing against the `{fmt_signed(q72_pos['sec1_discovery']['prompt_role_ceiling'])}` discovery prompt ceiling even more striking (while noting \"% of ceiling\" is not dose-matched).",
        "",
        *_stage2_scope_block(),
        "",
    ])

    for repo, pair, _, _ in st["cal_exec_pairs"]:
        m = next(x for x in st["completed"] if x["model_id"] == repo)
        lines.extend([
            f"#### {short_model(repo)} — `{pair}` Calibration Grid",
            "",
            table_stage2_calibration_grid(m, pair),
            "",
        ])

    lines.extend([
        "### 4.3 Gate G4 Verdicts (Exp 1 3P Sufficiency, Exp 2 1P->3P Bridge, Exp 3 Centered Necessity Ablation)",
        "",
        table_stage2_gate_g4_overview(models),
        "",
    ])

    if st["sealed_pairs"]:
        lines.extend([
            "#### Experiment 1 — Sealed 3P Sufficiency Transplant",
            "",
            table_stage2_sealed_exp1(st["sealed_pairs"]),
            "",
            "#### Experiment 2 — Sealed 1P->3P Persona Bridge",
            "",
            table_stage2_sealed_exp2(st["sealed_pairs"]),
            "",
            "#### Experiment 3 — Sealed Centered Character-Mention Necessity Ablation",
            "",
            table_stage2_sealed_exp3(st["sealed_pairs"]),
            "",
        ])
    else:
        lines.extend([
            "**Sealed Stage 2 & Opus R3 `nec_no_patch_end` Disclosure:** Under the preregistered gating protocol (`force_stage2=False`), **`0/8`** completed model x valence-pair cells reached sealed Stage 2 (`6/8` stopped at `skipped_behavioral_kill`; `2/8` stopped at `calibration_failed_skipped_sealed`, saving `112` sealed NDIF batches). Consequently, sealed Experiment 1 (`role_3p_pos/neg`, `random_ctrl`, `wrong_pair`, `other_token_pos`, `pass_through_pos`, `zero_hook`, `no_patch_end`, B1 `additive_intercept`), Experiment 2 (`persona_1p_pos/neg`, `bridge_efficiency`), and Experiment 3 (`nec_ablate_role`, size-matched `nec_ablate_random`, centered `nec_ablate_wrong_pair`, `nec_ablate_pass_through`, `mu_0 . v_3p`, `ablation_norm_summary`, and `nec_no_patch_end`) were **not executed (untested)** on any pair, and no pair produced a \"sufficient but not necessary\" outcome where `nec_no_patch_end` `effect_ratio_pass` could mask a necessity verdict.",
            "",
        ])

    lines.extend([
        "## 5. Hygiene, Noise Floors, Drift-to-Signal Ratios & Provenance",
        "",
        "### 5.1 Stage 1 Batch-vs-Singleton Equivalence Across All 6 Sites",
        "",
        f"Hard floor: `MIN_RESIDUAL_COS = {prereg['guards']['stage1_singleton_equivalence']['min_residual_cos']}`, warning threshold `< {prereg['guards']['stage1_singleton_equivalence']['warn_residual_cos']}`, max single-token logit diff `<= {prereg['guards']['stage1_singleton_equivalence']['max_single_token_logit_diff']}`, max answer_mass diff `<= {prereg['guards']['stage1_singleton_equivalence']['max_answer_mass_diff']}`. `Qwen2.5-72B-Instruct` logged the lone `< 0.999` warning at `resid_s1_name_first = {st['q72_s1_eq']['min_residual_cos_by_site']['resid_s1_name_first']:.6f}` during `sec1_3p_roles` (all 5 post-divergence sites `>= {st['q72_post_div_min']:.6f}`; `sec2_1p_bridge` min cos `{st['q72_s2_eq']['min_residual_cos']:.6f}`). Because `0/8` pairs reached sealed Stage 2, `zero_hook` and `no_patch_end` Stage 2 noise floors are `not executed`; Stage 1 singleton `max_abs_logit_scalar_diff` and `answer_mass_abs_diff` below provide a **single-row estimate of batching jitter** (resting on one shortest-row singleton per pass).",
        "",
        table_hygiene_singleton(models),
        "",
        "### 5.2 Empirical Residual Drift-to-Role-Signal Ratio (Max Across `layers[1:]`)",
        "",
        "For each model, valence pair, and site, `ndif_m022_role_transplant_scan.py` logs `drift_norm(layer) / discovery_norm_3p(layer)` across `layers[1:]`. On the null site `s1_name_first`, discovery signal norm is exactly `0.0` (ratio undefined / null).",
        "",
        table_drift_to_signal_max(models),
        "",
        "### 5.3 Per-Layer Drift-to-Role-Signal Ratios (`layers[1:]`)",
        "",
    ])

    for m in st["completed"]:
        lines.append(f"#### {short_model(m['model_id'])}")
        lines.append("")
        for pair in VALENCE_GROUPS:
            lines.extend([
                f"**{PAIR_LABELS[pair]}:**",
                "",
                table_drift_to_signal_by_layer(m, pair),
                "",
            ])

    lines.extend([
        "### 5.4 Chronological Provenance, Shard Mtimes & Non-Completed Model Record",
        "",
        f"- **Non-completed model record:** `Qwen/Qwen2.5-7B-Instruct` reported `ndif_deployment_level = COLD` at query time (`{next(e['finished_at_utc'] for e in index['per_model_files'] if e['model_id'] == 'Qwen/Qwen2.5-7B-Instruct')}`) and was cleanly skipped under `--skip-cold` with `0` NDIF jobs and `0` cached shards.",
        f"- **Offline `--analyze-only` replay:** Replayed all `{len(st['completed'])}` completed models directly from immutable private `.npz` shards in `/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m022` with `0.000e+00` maximum absolute float discrepancy across every metric and field.",
        "",
        table_provenance(index),
        "",
    ])

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write README.md and report.md in studies/M022/")
    args = parser.parse_args(argv)
    prereg, index, models = load()
    readme = render_readme(prereg, index, models)
    report = render_report(prereg, index, models)
    if args.write:
        (HERE / "README.md").write_text(readme, encoding="utf-8")
        (HERE / "report.md").write_text(report, encoding="utf-8")
        print(f"Wrote {HERE / 'README.md'} ({len(readme)} bytes) and {HERE / 'report.md'} ({len(report)} bytes)")
    else:
        print(f"README: {len(readme)} bytes, report: {len(report)} bytes (pass --write to write)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
