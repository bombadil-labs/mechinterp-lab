"""Deterministic renderer for M020 README.md and report.md from committed result JSONs.

All M020 scan metrics — every frame mean, contrast, confidence interval, exact sign-flip p-value,
ratio, tier mean, two-tier additive estimator (a_hat, lambda_hat), per-domain answer_mass,
layer index, AUROC profile, cosine, noise floor, timestamp, and verdict — are generated dynamically
from studies/M020/preregistration.json and research/archetype-hunt/results/m020_prospective_scan/*.json.
The sole external reference statistic cited in prose is the 0.959/0.973 opening-sentence (s1)
bag-of-words benchmark from Claude Opus 5.6's Round 1 independent audit of prospective_frame_v1.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m020_prospective_scan"
PREREG_PATH = HERE / "preregistration.json"

MODEL_SHORT = {
    "Qwen/Qwen3-14B": "Qwen3-14B",
    "meta-llama/Llama-3.1-8B": "Llama-3.1-8B (Base)",
    "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct": "Llama-3.1-70B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
}

FRAMES = ("dry_ledger", "ornate_neutral", "underdog_fable", "ruthless_dynasty")
CONTRASTS = ("fable_vs_ornate", "dynasty_vs_ornate", "fable_vs_dynasty", "ornate_vs_ledger")
TIERS = ("steep_10_90", "modest_30_70")
SITES = ("s1_last", "s2_last", "stem_last")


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


def fmt_ratio(num: float | None, den: float | None) -> str:
    if num is None or den is None or abs(den) <= 1e-12:
        return "—"
    return f"{num / den:.2f}x"


def _completed_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in models if m["status"] == "complete"]


def _crossing_label(split_obj: dict[str, Any]) -> str:
    c = split_obj["crossing_50_50"]
    return f"{c['n_crossed']}/{c['n_scenarios']}"


def _parse_equiv_failure(err: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m_min = re.search(r"min_residual_cos=([0-9.]+)", err)
    if m_min:
        out["min_residual_cos"] = float(m_min.group(1))
    for k in ("resid_stem_last", "resid_s2_last", "resid_s1_last"):
        mk = re.search(rf"'{k}':\s*([0-9.]+)", err)
        if mk:
            out[k] = float(mk.group(1))
    return out


def _g4_additive_label(gate7: dict[str, Any]) -> str:
    add_pass = bool(gate7["additive_ci_pass"])
    cross_pass = bool(gate7["crossing_pass"])
    ap = gate7["additive_patch_pos"]
    lam = ap["lambda_hat"] if ap["identified"] else ap.get("raw_lambda_hat")
    if cross_pass and (not add_pass) and (lam is not None and lam <= 0.0):
        return "crossed via odds-inversion (not additive)"
    if add_pass and cross_pass:
        return "additive + crossed"
    if add_pass:
        return "additive_ci_pass"
    if cross_pass:
        return "crossing_pass (lambda > 0)"
    return "failed"


def _lineup_table(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "NDIF Level",
        "Run Round",
        "Status",
        "Live Jobs",
        "Cached Shards",
        "Stage 1 Kill Test (Sec 1 Sealed)",
        "Stage 2 Status",
    ]
    rows = []
    for entry, m in zip(index["per_model_files"], models, strict=True):
        repo = m["model_id"]
        status = m["status"]
        if status == "complete":
            s = m["summary"]
            kill_str = f"{'PASS' if s['behavioral_kill_pass'] else 'FAIL'} ({s['behavioral_kill_reason']}; {s['prior_regime']})"
            s2_str = str(s["stage2_status"])
        elif status == "failed":
            err = m.get("error", "")
            if "min_residual_cos=" in err:
                eq_f = _parse_equiv_failure(err)
                kill_str = f"aborted pre-write: resid_s1_last cos {eq_f['resid_s1_last']:.6f} < 0.999"
            elif "CANT_ACCOMMODATE" in err:
                kill_str = "aborted: NDIF CANT_ACCOMMODATE (0/1 replicas)"
            else:
                kill_str = f"failed: {err[:60]}"
            s2_str = "not_run (stage1_failed)"
        else:
            kill_str = f"skipped (--skip-cold; {entry['ndif_deployment_level']})"
            s2_str = "not_run (skipped_cold)"
        jobs_str = str(entry["jobs_submitted_actual"])
        if "round1_partial_jobs_before_restart" in entry:
            jobs_str = f"{entry['jobs_submitted_actual']} ({entry['round1_partial_jobs_before_restart']}+{entry['round2_resume_jobs']})"
        rows.append([
            short_model(repo),
            entry["ndif_deployment_level"] or "—",
            f"R{entry['invocation_round']}",
            status,
            jobs_str,
            entry["cached_npz_shards"],
            kill_str,
            s2_str,
        ])
    return make_table(headers, rows)


def _behavioral_frames_table(models: list[dict[str, Any]], split_key: str) -> str:
    headers = [
        "Model",
        "dry_ledger M_ud (mass, ent)",
        "ornate_neutral M_ud (mass, ent)",
        "underdog_fable M_ud (mass, ent)",
        "ruthless_dynasty M_ud (mass, ent)",
        "50/50 Cross",
        "Kill Pass",
        "Prior Regime",
    ]
    rows = []
    for m in _completed_models(models):
        sp = m["stage1_behavioral_and_representations"]["behavioral"][split_key]
        cells = [short_model(m["model_id"])]
        for fr in FRAMES:
            f = sp["frames"][fr]
            cells.append(
                f"{fmt_signed(f['mean'], 3)} (p={fmt_p(f['p_two_sided'])}; m={fmt_num(f['mean_answer_mass'], 3)}, H={fmt_num(f['mean_entropy'], 2)})"
            )
        cells.append(_crossing_label(sp))
        cells.append(f"{'PASS' if sp['behavioral_kill_pass'] else 'FAIL'} ({sp['behavioral_kill_reason']})")
        cells.append(sp["prior_regime"])
        rows.append(cells)
    return make_table(headers, rows)


def _behavioral_contrasts_table(models: list[dict[str, Any]], split_key: str) -> str:
    headers = [
        "Model",
        "fable - ornate (95% CI, p, dH)",
        "dynasty - ornate (95% CI, p, dH)",
        "fable - dynasty (95% CI, p, dH)",
        "ornate - ledger (95% CI, p, dH)",
        "Register / Fable Ratio",
    ]
    rows = []
    for m in _completed_models(models):
        sp = m["stage1_behavioral_and_representations"]["behavioral"][split_key]
        ct = sp["contrasts"]
        cells = [short_model(m["model_id"])]
        for cn in CONTRASTS:
            c = ct[cn]
            cells.append(
                f"{fmt_signed(c['mean'], 3)} {fmt_ci(c['ci_low'], c['ci_high'], 3)} (p={fmt_p(c['p_two_sided'])}, dH={fmt_signed(c['delta_entropy'], 3)})"
            )
        cells.append(fmt_ratio(ct["ornate_vs_ledger"]["mean"], ct["fable_vs_ornate"]["mean"]))
        rows.append(cells)
    return make_table(headers, rows)


def _tier_and_additive_table(index: dict[str, Any], models: list[dict[str, Any]], split_key: str) -> str:
    headers = [
        "Model",
        "Contrast",
        "steep_10_90 Base -> Target (Delta, Cross)",
        "modest_30_70 Base -> Target (Delta, Cross)",
        "Tier Sep (95% CI)",
        "Status",
        "a_hat (95% CI)",
        "lambda_hat (95% CI)",
    ]
    rows = []
    supp = index["supplemental_ornate_vs_ledger_additive_prior"]
    for m in _completed_models(models):
        repo = m["model_id"]
        sp = m["stage1_behavioral_and_representations"]["behavioral"][split_key]
        bt_s = sp["by_tier"]["steep_10_90"]
        bt_m = sp["by_tier"]["modest_30_70"]

        specs = [
            ("fable_vs_ornate", "ornate_neutral", "underdog_fable", sp["additive_prior"]["fable_vs_ornate"], True),
            ("dynasty_vs_ornate", "ornate_neutral", "ruthless_dynasty", sp["additive_prior"]["dynasty_vs_ornate"], False),
            ("ornate_vs_ledger (supp)", "dry_ledger", "ornate_neutral", supp[repo][split_key], False),
        ]
        for label, base_fr, targ_fr, ap, show_cross in specs:
            ms = bt_s["frames"][base_fr]["mean"]
            ts = bt_s["frames"][targ_fr]["mean"]
            ds = ts - ms
            mm = bt_m["frames"][base_fr]["mean"]
            tm = bt_m["frames"][targ_fr]["mean"]
            dm = tm - mm
            cs_str = f", x={_crossing_label(bt_s)}" if show_cross else ""
            cm_str = f", x={_crossing_label(bt_m)}" if show_cross else ""
            sep_str = f"{fmt_signed(ap['tier_separation'], 3)} {fmt_ci(ap['tier_separation_ci_low'], ap['tier_separation_ci_high'], 3)}"
            if ap["identified"]:
                a_str = f"{fmt_signed(ap['a_hat'], 3)} {fmt_ci(ap['ci_low'], ap['ci_high'], 3)}"
                lam_str = f"{fmt_num(ap['lambda_hat'], 3)} {fmt_ci(ap['lambda_ci_low'], ap['lambda_ci_high'], 3, signed=False)}"
            else:
                a_str = f"unid (raw {fmt_signed(ap.get('raw_a_hat'), 3)})"
                lam_str = f"unid (raw {fmt_num(ap.get('raw_lambda_hat'), 3)})"
            rows.append([
                short_model(repo),
                label,
                f"{fmt_signed(ms, 3)} -> {fmt_signed(ts, 3)} ({fmt_signed(ds, 3)}{cs_str})",
                f"{fmt_signed(mm, 3)} -> {fmt_signed(tm, 3)} ({fmt_signed(dm, 3)}{cm_str})",
                sep_str,
                ap["status"],
                a_str,
                lam_str,
            ])
    return make_table(headers, rows)


def _sec2_domain_mass_table(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "disc / clinic_devices",
        "disc / storm_moorings",
        "seal / flood_bridges",
        "seal / mountain_passage",
    ]
    dm = index["supplemental_sec2_domain_answer_mass"]
    rows = []
    for m in _completed_models(models):
        repo = m["model_id"]
        d = dm[repo]
        rows.append([
            short_model(repo),
            fmt_num(d["discovery/clinic_devices"], 3),
            fmt_num(d["discovery/storm_moorings"], 3),
            fmt_num(d["sealed/flood_bridges"], 3),
            fmt_num(d["sealed/mountain_passage"], 3),
        ])
    return make_table(headers, rows)


def _representation_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Readout Site",
        "Contrast",
        "Peak Layer",
        "Disc LODO d",
        "Sec 1 Sealed AUROC",
        "Sec 1 Sealed Proj Delta (p)",
        "Sec 2 Sealed AUROC",
        "cos(fable, dynasty) at Peak",
    ]
    rows = []
    for m in _completed_models(models):
        sites = m["stage1_behavioral_and_representations"]["representations"]["sites"]
        for site in SITES:
            cos_map = sites[site]["cos_fable_vs_dynasty_by_layer"]
            for cn in ("fable_vs_ornate", "dynasty_vs_ornate"):
                c = sites[site][cn]
                pk = str(c["peak_layer"])
                bl = c["by_layer"][pk]
                s1p = bl["sealed_paired"]
                rows.append([
                    short_model(m["model_id"]),
                    site,
                    cn,
                    f"L{c['peak_layer']}",
                    fmt_num(c["peak_discovery_lodo_d"], 3),
                    fmt_num(c["peak_sealed_auroc"], 3),
                    f"{fmt_signed(s1p['mean'], 3)} (p={fmt_p(s1p['p_two_sided'])})",
                    fmt_num(bl.get("sec2_sealed_auroc"), 3),
                    fmt_signed(cos_map[pk], 3),
                ])
    return make_table(headers, rows)


def _layer_auroc_profile_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Site / Contrast",
        "Depth Grid (L0 -> L_final)",
        "Sec 1 Sealed AUROC Profile (L0 -> L_final)",
    ]
    rows = []
    for m in _completed_models(models):
        layers = m["depth_grid"]
        grid_str = ", ".join(f"L{ly}" for ly in layers)
        sites = m["stage1_behavioral_and_representations"]["representations"]["sites"]
        for site in SITES:
            for cn in ("fable_vs_ornate", "dynasty_vs_ornate"):
                bl = sites[site][cn]["by_layer"]
                aucs = ", ".join(fmt_num(bl[str(ly)]["sealed_auroc"], 3) for ly in layers)
                rows.append([
                    short_model(m["model_id"]),
                    f"{site} / {cn}",
                    grid_str,
                    aucs,
                ])
    return make_table(headers, rows)


def _stage2_status_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Stage 1 Kill Pass",
        "Stage 2 Status",
        "Calibration",
        "G4 Verdict",
        "Additive vs Crossing Audit Label",
        "Notes",
    ]
    rows = []
    for m in _completed_models(models):
        s2 = m["stage2_causal_patching"]
        status = s2["status"]
        if status == "skipped_behavioral_kill":
            rows.append([
                short_model(m["model_id"]),
                f"FAIL ({s2['behavioral_kill_reason']})",
                status,
                "not_run",
                "not_run",
                "not_applicable",
                "Auto-gated by preregistered Stage 1 behavioral kill test (61 Stage 2 batches saved; force_stage2=false).",
            ])
        elif status == "calibration_failed_skipped_sealed":
            cal = s2["calibration"]
            rows.append([
                short_model(m["model_id"]),
                "PASS",
                status,
                f"FAIL ({cal['calibration_reason']})",
                "FAIL",
                "not_applicable",
                f"Selected fallback L{cal['L_patch']} alpha={cal['alpha_star']}; skipped 34 sealed batches.",
            ])
        else:
            causal = s2["causal"]
            g7 = causal["gate_details"]["gate7_additive_or_crossing"]
            g6 = causal["gate_details"]["gate6_pass_through_null"]
            rmsn = g6.get("rmsnorm_norm_only_prediction") or {}
            pt_obs = g6["delta_M_ud_pass_through"]["mean"]
            pt_pred = rmsn.get("predicted_delta_M_ud_norm_only")
            rows.append([
                short_model(m["model_id"]),
                "PASS",
                status,
                f"PASS (L{s2['calibration']['L_patch']}, alpha={s2['calibration']['alpha_star']})",
                "PASS" if causal["verdict"]["g4_prospective_prior_pass"] else "FAIL",
                _g4_additive_label(g7),
                f"pass_through obs={fmt_signed(pt_obs, 3)} vs RMSNorm pred={fmt_signed(pt_pred, 3)}",
            ])
    return make_table(headers, rows)


def _equivalence_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Pass",
        "min cos (stem / s2 / s1)",
        "max abs logit diff",
        "margin diff",
        "answer_mass diff",
        "Guard Status",
    ]
    rows = []
    for m in models:
        if m["status"] == "complete":
            passes = m["stage1_behavioral_and_representations"]["passes"]
            for pname in ("sec1_competitions", "sec2_longshot"):
                eq = passes[pname]["equivalence"]
                by_s = eq["min_residual_cos_by_site"]
                rows.append([
                    short_model(m["model_id"]),
                    pname,
                    f"{eq['min_residual_cos']:.6f} ({by_s['resid_stem_last']:.6f} / {by_s['resid_s2_last']:.6f} / {by_s['resid_s1_last']:.6f})",
                    fmt_num(eq["max_abs_logit_scalar_diff"], 4),
                    fmt_num(eq["logit_scalar_diff_by_metric"]["margin"], 4),
                    fmt_num(eq["answer_mass_abs_diff"], 4),
                    "PASS" if eq["passed"] else "FAIL",
                ])
        elif m["status"] == "failed" and "min_residual_cos=" in m.get("error", ""):
            eq_f = _parse_equiv_failure(m["error"])
            rows.append([
                short_model(m["model_id"]),
                "sec1_competitions",
                f"{eq_f['min_residual_cos']:.6f} ({eq_f['resid_stem_last']:.6f} / {eq_f['resid_s2_last']:.6f} / {eq_f['resid_s1_last']:.6f})",
                "not_reached",
                "not_reached",
                "not_reached",
                "FAIL (aborted pre-write; resid_s1_last < 0.999)",
            ])
    return make_table(headers, rows)


def _provenance_table(index: dict[str, Any]) -> str:
    headers = [
        "Model",
        "Status",
        "HF Revision",
        "Checkpoint ID (prefix)",
        "Finished UTC",
        "JSON SHA-256 (prefix)",
    ]
    rows = []
    for entry in index["per_model_files"]:
        rows.append([
            short_model(entry["model_id"]),
            entry["status"],
            (entry["hf_revision"] or "—")[:12],
            (entry["checkpoint_id"] or "—")[:12],
            entry["finished_at_utc"],
            entry["sha256"][:16],
        ])
    return make_table(headers, rows)


def _summary_bullets(index: dict[str, Any], models: list[dict[str, Any]]) -> list[str]:
    completed = _completed_models(models)
    by_id = {m["model_id"]: m for m in models}
    q14 = by_id["Qwen/Qwen3-14B"]["stage1_behavioral_and_representations"]["behavioral"]
    l8b = by_id["meta-llama/Llama-3.1-8B"]["stage1_behavioral_and_representations"]["behavioral"]
    l8i = by_id["meta-llama/Llama-3.1-8B-Instruct"]["stage1_behavioral_and_representations"]["behavioral"]
    supp_ol = index["supplemental_ornate_vs_ledger_additive_prior"]
    supp_rmf = index["supplemental_register_minus_fable"]
    supp_dm = index["supplemental_sec2_domain_answer_mass"]

    q14_s1, l8b_s1, l8i_s1 = q14["sec1_sealed"], l8b["sec1_sealed"], l8i["sec1_sealed"]
    q14_d1, l8b_d1, l8i_d1 = q14["sec1_discovery"], l8b["sec1_discovery"], l8i["sec1_discovery"]
    q14_s2, l8b_s2, l8i_s2 = q14["sec2_sealed"], l8b["sec2_sealed"], l8i["sec2_sealed"]
    q14_d2, l8b_d2, l8i_d2 = q14["sec2_discovery"], l8b["sec2_discovery"], l8i["sec2_discovery"]

    q14_ol_s1 = supp_ol["Qwen/Qwen3-14B"]["sec1_sealed"]
    q14_ol_d2 = supp_ol["Qwen/Qwen3-14B"]["sec2_discovery"]
    l8i_ol_d2 = supp_ol["meta-llama/Llama-3.1-8B-Instruct"]["sec2_discovery"]

    q14_r = by_id["Qwen/Qwen3-14B"]["stage1_behavioral_and_representations"]["representations"]["sites"]
    l8b_r = by_id["meta-llama/Llama-3.1-8B"]["stage1_behavioral_and_representations"]["representations"]["sites"]
    l8i_r = by_id["meta-llama/Llama-3.1-8B-Instruct"]["stage1_behavioral_and_representations"]["representations"]["sites"]

    q72_eq = _parse_equiv_failure(by_id["Qwen/Qwen2.5-72B-Instruct"]["error"])

    n_complete = len(completed)
    n_total = len(models)
    n_kill_pass = sum(1 for m in completed if m["summary"]["behavioral_kill_pass"])
    s2_saved = n_complete * index["dry_run"]["stage2_batches_per_model"]

    s1_masses = [m["stage1_behavioral_and_representations"]["behavioral"]["sec1_sealed"]["frames"][fr]["mean_answer_mass"] for m in completed for fr in FRAMES]
    s2s_masses = [m["stage1_behavioral_and_representations"]["behavioral"]["sec2_sealed"]["frames"][fr]["mean_answer_mass"] for m in completed for fr in FRAMES]
    s2d_masses = [m["stage1_behavioral_and_representations"]["behavioral"]["sec2_discovery"]["frames"][fr]["mean_answer_mass"] for m in completed for fr in FRAMES]

    s1_fo_all = [
        m["stage1_behavioral_and_representations"]["behavioral"][sp]["contrasts"]["fable_vs_ornate"]["mean"]
        for m in completed for sp in ("sec1_sealed", "sec1_discovery")
    ]
    s1_last_aucs = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["s1_last"][cn]["peak_sealed_auroc"]
        for m in completed for cn in ("fable_vs_ornate", "dynasty_vs_ornate")
    ]
    s2_last_aucs = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["s2_last"][cn]["peak_sealed_auroc"]
        for m in completed for cn in ("fable_vs_ornate", "dynasty_vs_ornate")
    ]
    stem_last_aucs = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["stem_last"][cn]["peak_sealed_auroc"]
        for m in completed for cn in ("fable_vs_ornate", "dynasty_vs_ornate")
    ]
    stem_cos_peaks = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["stem_last"]["cos_fable_vs_dynasty_by_layer"][
            str(m["stage1_behavioral_and_representations"]["representations"]["sites"]["stem_last"]["fable_vs_ornate"]["peak_layer"])
        ]
        for m in completed
    ]

    llama_s2_deeper = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["s2_last"][cn]["by_layer"][str(ly)]["sealed_auroc"]
        for m in (by_id["meta-llama/Llama-3.1-8B"], by_id["meta-llama/Llama-3.1-8B-Instruct"])
        for cn in ("fable_vs_ornate", "dynasty_vs_ornate")
        for ly in m["depth_grid"] if ly > 4
    ]
    return [
        (
            f"**Headline Stage 1 Behavioral Kill Test Result ({n_kill_pass}/{n_complete} passed; "
            f"{n_complete}/{n_total} models completed):** All {n_complete} models that completed Stage 1 "
            f"(Qwen3-14B, Llama-3.1-8B Base, and Llama-3.1-8B-Instruct) **failed** the preregistered "
            f"Stage 1 behavioral kill test on sealed Section 1 (`n=24`, all three labeled "
            f"`low_mass_and_no_shift` and `prior_regime = null_or_reversed`). Because `--force-stage2` "
            f"was not used, Stage 2 causal patching was automatically skipped on all {n_complete} completed models "
            f"(`skipped_behavioral_kill`), saving `{s2_saved}` remote NDIF batches."
        ),
        (
            f"**Even ignoring the `answer_mass >= 0.50` floor, the preregistered `fable_vs_ornate` shift was not "
            f"detected at `n=24` on Section 1 sealed (0/3) or `n=12` on Section 2 sealed (0/3):** On Section 1 sealed, "
            f"Qwen3-14B shifted `{fmt_signed(q14_s1['contrasts']['fable_vs_ornate']['mean'], 3)}` nats "
            f"(95% CI `{fmt_ci(q14_s1['contrasts']['fable_vs_ornate']['ci_low'], q14_s1['contrasts']['fable_vs_ornate']['ci_high'], 3)}`, "
            f"lower bound sits within bootstrap noise of zero and preregistered exact sign-flip `p={fmt_p(q14_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}` governs), "
            f"Llama-3.1-8B Base shifted `{fmt_signed(l8b_s1['contrasts']['fable_vs_ornate']['mean'], 3)}` nats "
            f"(95% CI `{fmt_ci(l8b_s1['contrasts']['fable_vs_ornate']['ci_low'], l8b_s1['contrasts']['fable_vs_ornate']['ci_high'], 3)}`, "
            f"`p={fmt_p(l8b_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`), and "
            f"Llama-3.1-8B-Instruct shifted `{fmt_signed(l8i_s1['contrasts']['fable_vs_ornate']['mean'], 3)}` nats "
            f"(95% CI `{fmt_ci(l8i_s1['contrasts']['fable_vs_ornate']['ci_low'], l8i_s1['contrasts']['fable_vs_ornate']['ci_high'], 3)}`, "
            f"`p={fmt_p(l8i_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`). "
            f"Point estimates across all 6 Section 1 model x split cells are uniformly positive (`{fmt_signed(min(s1_fo_all), 3)}` to `{fmt_signed(max(s1_fo_all), 3)}` nats), "
            f"so the sealed outcome is a non-detection at `n=24` rather than a demonstrated exact zero. "
            f"On Section 1 sealed, all 3 models favored the high-probability stated favorite in every frame (`M_ud < 0`, all `p <= 0.0001`; "
            f"note Llama-3.1-8B Base `underdog_fable` on `sec1_discovery` was `{fmt_signed(l8b_d1['frames']['underdog_fable']['mean'], 3)}`, `p={fmt_p(l8b_d1['frames']['underdog_fable']['p_two_sided'])}`), "
            f"with `{_crossing_label(q14_s1)}`, `{_crossing_label(l8b_s1)}`, and `{_crossing_label(l8i_s1)}` scenarios crossing 50/50."
        ),
        (
            f"**Low `answer_mass` is domain-dependent (`sec1_sealed`: `{fmt_num(min(s1_masses), 3)}–{fmt_num(max(s1_masses), 3)}`; "
            f"`sec2_discovery`: `{fmt_num(min(s2d_masses), 3)}–{fmt_num(max(s2d_masses), 3)}`; `sec2_sealed`: `{fmt_num(min(s2s_masses), 3)}–{fmt_num(max(s2s_masses), 3)}`):** "
            f"One untested hypothesis (shards record only target token logits/logprobs, combined `answer_mass`, and next-token `entropy`) is that "
            f"unconstrained raw completion after `\"The winner was\"` admits non-name continuations (e.g., `\" announced\"`, `\" declared\"`, `\" not\"`, `\" the\"`). "
            f"Notably, `sec2_discovery` matches Section 1 (`clinic_devices` `{fmt_num(min(d['discovery/clinic_devices'] for d in supp_dm.values()), 3)}–{fmt_num(max(d['discovery/clinic_devices'] for d in supp_dm.values()), 3)}`, "
            f"`storm_moorings` `{fmt_num(min(d['discovery/storm_moorings'] for d in supp_dm.values()), 3)}–{fmt_num(max(d['discovery/storm_moorings'] for d in supp_dm.values()), 3)}`), "
            f"whereas `sec2_sealed` drops sharply by domain (`flood_bridges` `{fmt_num(min(d['sealed/flood_bridges'] for d in supp_dm.values()), 3)}–{fmt_num(max(d['sealed/flood_bridges'] for d in supp_dm.values()), 3)}`, "
            f"`mountain_passage` `{fmt_num(min(d['sealed/mountain_passage'] for d in supp_dm.values()), 3)}–{fmt_num(max(d['sealed/mountain_passage'] for d in supp_dm.values()), 3)}`). "
            f"Regardless of `answer_mass`, `fable_vs_ornate` fails significance on its own (`low_mass_and_no_shift`)."
        ),
        (
            f"**Prose register (`ornate_vs_ledger`) vs. `fable_vs_ornate` and two-tier additive vs. flattening uncertainty:** "
            f"Point ratios of `ornate_vs_ledger / fable_vs_ornate` are larger than `1x` on Qwen3-14B (`{fmt_ratio(q14_s1['contrasts']['ornate_vs_ledger']['mean'], q14_s1['contrasts']['fable_vs_ornate']['mean'])}` "
            f"on `sec1_sealed`, `{fmt_signed(q14_s1['contrasts']['ornate_vs_ledger']['mean'], 3)}` `p={fmt_p(q14_s1['contrasts']['ornate_vs_ledger']['p_two_sided'])}`; "
            f"`{fmt_ratio(q14_d1['contrasts']['ornate_vs_ledger']['mean'], q14_d1['contrasts']['fable_vs_ornate']['mean'])}` on `sec1_discovery`, "
            f"`{fmt_signed(q14_d1['contrasts']['ornate_vs_ledger']['mean'], 3)}` `p={fmt_p(q14_d1['contrasts']['ornate_vs_ledger']['p_two_sided'])}`) "
            f"and Llama-3.1-8B Base (`{fmt_ratio(l8b_s1['contrasts']['ornate_vs_ledger']['mean'], l8b_s1['contrasts']['fable_vs_ornate']['mean'])}` on `sec1_sealed`, "
            f"`{fmt_signed(l8b_s1['contrasts']['ornate_vs_ledger']['mean'], 3)}` `p={fmt_p(l8b_s1['contrasts']['ornate_vs_ledger']['p_two_sided'])}`; "
            f"`{fmt_ratio(l8b_d1['contrasts']['ornate_vs_ledger']['mean'], l8b_d1['contrasts']['fable_vs_ornate']['mean'])}` on `sec1_discovery`), "
            f"while Qwen3-14B `sec2_sealed` is modest (`{fmt_ratio(q14_s2['contrasts']['ornate_vs_ledger']['mean'], q14_s2['contrasts']['fable_vs_ornate']['mean'])}`) "
            f"and three cells sit at or below `1x` (`{fmt_ratio(l8i_d1['contrasts']['ornate_vs_ledger']['mean'], l8i_d1['contrasts']['fable_vs_ornate']['mean'])}` on Llama-3.1-8B-Instruct `sec1_discovery`, "
            f"`{fmt_ratio(l8b_s2['contrasts']['ornate_vs_ledger']['mean'], l8b_s2['contrasts']['fable_vs_ornate']['mean'])}` on Llama-3.1-8B Base `sec2_sealed`, and "
            f"`{fmt_ratio(l8i_s2['contrasts']['ornate_vs_ledger']['mean'], l8i_s2['contrasts']['fable_vs_ornate']['mean'])}` on Llama-3.1-8B-Instruct `sec2_sealed`, which has a negative denominator). "
            f"Moreover, directly testing paired `(ornate_vs_ledger) - (fable_vs_ornate)` is NOT significant on `sec1_sealed` for any model "
            f"(Qwen3-14B `{fmt_signed(supp_rmf['Qwen/Qwen3-14B']['sec1_sealed']['mean'], 3)}` `p={fmt_p(supp_rmf['Qwen/Qwen3-14B']['sec1_sealed']['p_two_sided'])}`, "
            f"Llama-3.1-8B Base `{fmt_signed(supp_rmf['meta-llama/Llama-3.1-8B']['sec1_sealed']['mean'], 3)}` `p={fmt_p(supp_rmf['meta-llama/Llama-3.1-8B']['sec1_sealed']['p_two_sided'])}`, "
            f"Llama-3.1-8B-Instruct `{fmt_signed(supp_rmf['meta-llama/Llama-3.1-8B-Instruct']['sec1_sealed']['mean'], 3)}` `p={fmt_p(supp_rmf['meta-llama/Llama-3.1-8B-Instruct']['sec1_sealed']['p_two_sided'])}`), "
            f"reaching significance only on Qwen3-14B `sec1_discovery` (`{fmt_signed(supp_rmf['Qwen/Qwen3-14B']['sec1_discovery']['mean'], 3)}`, `p={fmt_p(supp_rmf['Qwen/Qwen3-14B']['sec1_discovery']['p_two_sided'])}`). "
            f"In the supplemental two-tier decomposition of `ornate_vs_ledger`, three model x split cells clear the two-part identification rule "
            f"(separation `> 0.25` and bootstrap CI excluding zero): "
            f"Qwen3-14B `sec1_sealed` (`a_hat={fmt_signed(q14_ol_s1['a_hat'], 3)}` `{fmt_ci(q14_ol_s1['ci_low'], q14_ol_s1['ci_high'], 3)}`, "
            f"`lambda_hat={fmt_num(q14_ol_s1['lambda_hat'], 3)}` `{fmt_ci(q14_ol_s1['lambda_ci_low'], q14_ol_s1['lambda_ci_high'], 3, signed=False)}`), "
            f"Qwen3-14B `sec2_discovery` (`a_hat={fmt_signed(q14_ol_d2['a_hat'], 3)}` `{fmt_ci(q14_ol_d2['ci_low'], q14_ol_d2['ci_high'], 3)}`, "
            f"`lambda_hat={fmt_num(q14_ol_d2['lambda_hat'], 3)}` `{fmt_ci(q14_ol_d2['lambda_ci_low'], q14_ol_d2['lambda_ci_high'], 3, signed=False)}`), and "
            f"Llama-3.1-8B-Instruct `sec2_discovery` (`a_hat={fmt_signed(l8i_ol_d2['a_hat'], 3)}` `{fmt_ci(l8i_ol_d2['ci_low'], l8i_ol_d2['ci_high'], 3)}`, "
            f"`lambda_hat={fmt_num(l8i_ol_d2['lambda_hat'], 3)}` `{fmt_ci(l8i_ol_d2['lambda_ci_low'], l8i_ol_d2['lambda_ci_high'], 3, signed=False)}`). "
            f"On Qwen3-14B `sec1_sealed`, the wide `lambda_hat` CI includes `1.0` and the `a_hat` CI includes `{fmt_signed(q14_s1['contrasts']['ornate_vs_ledger']['mean'], 3)}`, "
            f"so the sealed data cannot separate multiplicative flattening from an additive shift; among the 3 identified model x split cells "
            f"(the other 9 are unidentified: 8 fall at or below the `0.25` tier-separation floor, and Qwen3-14B `sec1_discovery`, at "
            f"`{fmt_signed(supp_ol['Qwen/Qwen3-14B']['sec1_discovery']['tier_separation'], 3)}`, has a separation CI crossing zero), "
            f"the only identified cell whose `lambda_hat` 95% CI excludes `1.0` "
            f"is non-primary Llama-3.1-8B-Instruct `sec2_discovery` (`n=6` per tier)."
        ),
        (
            f"**Exploratory `dynasty_vs_ornate` pattern in Llama-3.1-8B-Instruct (mixed sign across splits):** "
            f"`dynasty_vs_ornate` was null on Qwen3-14B (`sec1_sealed`: `{fmt_signed(q14_s1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, "
            f"`p={fmt_p(q14_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`) and Llama-3.1-8B Base "
            f"(`{fmt_signed(l8b_s1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, "
            f"`p={fmt_p(l8b_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`). "
            f"In Llama-3.1-8B-Instruct, this exploratory contrast was negative on `sec1_sealed` "
            f"(`{fmt_signed(l8i_s1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p={fmt_p(l8i_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`), "
            f"`sec2_sealed` (`{fmt_signed(l8i_s2['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p={fmt_p(l8i_s2['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`), "
            f"and `sec2_discovery` (`{fmt_signed(l8i_d2['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p={fmt_p(l8i_d2['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`), "
            f"but **opposite in sign** on `sec1_discovery` (`{fmt_signed(l8i_d1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p={fmt_p(l8i_d1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`). "
            f"Across the 6 sealed model x section `dynasty_vs_ornate` tests, `p={fmt_p(l8i_s2['contrasts']['dynasty_vs_ornate']['p_two_sided'])}` does not survive Holm multiplicity correction "
            f"(while `p={fmt_p(l8i_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}` does), and Instruct's `sec1_sealed` `ornate_neutral` tier separation was inverted "
            f"(`{fmt_signed(l8i_s1['additive_prior']['dynasty_vs_ornate']['tier_separation'], 3)}`), leaving its `sec1_sealed` two-tier additive estimator `unidentified`."
        ),
        (
            f"**Frame-correlated information remains linearly decodable at `stem_last` (caveats: lexical memory and non-specificity):** "
            f"Across all 3 completed models, discovery-fitted linear axes separate `fable_vs_ornate` and `dynasty_vs_ornate` at `s1_last` "
            f"(Sec 1 sealed AUROC `{fmt_num(min(s1_last_aucs), 3)}–{fmt_num(max(s1_last_aucs), 3)}`), `s2_last` "
            f"(`{fmt_num(min(s2_last_aucs), 3)}–{fmt_num(max(s2_last_aucs), 3)}` at peak; both Llama models peak early at L4 and drop to `{fmt_num(min(llama_s2_deeper), 3)}–{fmt_num(max(llama_s2_deeper), 3)}` deeper), "
            f"and `stem_last` (`{fmt_num(min(stem_last_aucs), 3)}–{fmt_num(max(stem_last_aucs), 3)}`, paired projection delta `p < 1e-4`). "
            f"Two caveats restrict mechanistic interpretation: (i) opening-sentence (`s1`) vocabulary alone separates the frames (`0.959`/`0.973` bag-of-words), "
            f"so linear decodability at `stem_last` may reflect residual lexical/token history rather than an active narrative prior; and "
            f"(ii) the `fable_vs_ornate` axis at `stem_last` is not fable-specific (`cos(v_fable, v_dynasty) = {fmt_signed(min(stem_cos_peaks), 3)}` to `{fmt_signed(max(stem_cos_peaks), 3)}` at peak, "
            f"so `dynasty` projects similarly onto it; a direct `fable vs dynasty` axis would be required to separate them)."
        ),
        (
            f"**Frontier & cold-model coverage limits (zero model-level re-runs or guard loosening):** "
            f"`Qwen/Qwen2.5-72B-Instruct` aborted pre-write on `sec1_competitions` singleton equivalence "
            f"(`resid_s1_last` cos `{q72_eq['resid_s1_last']:.6f} < 0.999`, while `resid_stem_last={q72_eq['resid_stem_last']:.6f}` and `resid_s2_last={q72_eq['resid_s2_last']:.6f}` passed); "
            f"`meta-llama/Llama-3.1-70B-Instruct` failed on NDIF deployment capacity (`CANT_ACCOMMODATE` across the engine's built-in 8-attempt transient-error retry loop: 1 initial try + 7 automatic retries); "
            f"and `Qwen/Qwen2.5-7B-Instruct` skipped cleanly (`COLD`). Because 0/2 70B+ frontier models completed Stage 1, "
            f"M020's empirical findings are scoped strictly to the three 8B–14B models completed."
        ),
    ]


def render_readme(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    bullets = "\n".join(f"- {b}" for b in _summary_bullets(index, models))
    lines = [
        f"# M020 · {prereg['title']}",
        "",
        f"> **Status:** `in_review` (`M020-T3` independent cross-family audit by Claude Opus 5.6 is `pending`; overall verdict `pending`).  ",
        f"> **Program:** `{prereg['program']}` · **Base commit:** `{index['base_commit'][:12]}` · "
        f"**Frozen preregistration commit:** `{index['preregistration_commit'][:12]}` (committed `{index['preregistration_commit_at_utc']}`, pushed `{index['preregistration_pushed_at_utc']}`)  ",
        f"> **Compute & governance:** `$0` Free NDIF, `0.00 CU` Colab, `0` local weight downloads (`local_files_only=True`), "
        f"`max_concurrent_ndif_clients=1`, no claim/state/engine edits.",
        "",
        "## Key Findings",
        "",
        bullets,
        "",
        "## Model Lineup & Gate Disposition",
        "",
        _lineup_table(index, models),
        "",
        "## Stage 1 Behavioral Kill Test — Section 1 Sealed (`n=24`, Primary Endpoint)",
        "",
        "### Frame Means (`M_ud` in nats; negative = favors stated high-probability favorite)",
        "",
        _behavioral_frames_table(models, "sec1_sealed"),
        "",
        "### Paired Frame Contrasts (`M_ud` in nats, exact two-sided sign-flip `p`, 2,000-draw bootstrap 95% CI)",
        "",
        _behavioral_contrasts_table(models, "sec1_sealed"),
        "",
        "### Odds-Tier Stratification & Two-Tier Additive Prior Decomposition (`steep_10_90` vs `modest_30_70`)",
        "",
        _tier_and_additive_table(index, models, "sec1_sealed"),
        "",
        "## Stage 1 Representation Geometry (`s1_last`, `s2_last`, `stem_last`)",
        "",
        _representation_table(models),
        "",
        "## Stage 2 Downstream Causal Patching (Gate G4)",
        "",
        _stage2_status_table(models),
        "",
        "## Verification & Audit Entry Points",
        "",
        "- Full quantitative report (all 4 splits including `sec1_discovery`, `sec2_sealed`, and `sec2_discovery`, per-domain `answer_mass`, "
        "layer AUROC profiles, equivalence noise floors, and complete provenance): [report.md](report.md)",
        "- Frozen pre-run preregistration (byte-identical to `83b34ec`): [preregistration.json](preregistration.json)",
        "- Deterministic table/doc renderer: [tables.py](tables.py)",
        "- Offline + private-shard verifier: [verify.py](verify.py) (`python studies/M020/verify.py` and "
        "`python studies/M020/verify.py --cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m020`)",
        "- Audit test suite: [test_audit.py](test_audit.py)",
        "- Task graph & SHA-256 evidence pins: [tasks.json](tasks.json)",
        "",
    ]
    return "\n".join(lines)


def render_report(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    bullets = "\n".join(f"- {b}" for b in _summary_bullets(index, models))
    inv1, inv2 = index["invocations"]
    by_id = {m["model_id"]: m for m in models}
    q14 = by_id["Qwen/Qwen3-14B"]["stage1_behavioral_and_representations"]["behavioral"]
    l8b = by_id["meta-llama/Llama-3.1-8B"]["stage1_behavioral_and_representations"]["behavioral"]
    l8i = by_id["meta-llama/Llama-3.1-8B-Instruct"]["stage1_behavioral_and_representations"]["behavioral"]
    supp_ol = index["supplemental_ornate_vs_ledger_additive_prior"]
    supp_rmf = index["supplemental_register_minus_fable"]
    supp_dm = index["supplemental_sec2_domain_answer_mass"]
    q72_eq = _parse_equiv_failure(by_id["Qwen/Qwen2.5-72B-Instruct"]["error"])

    q14_s1, q14_d1, q14_s2 = q14["sec1_sealed"], q14["sec1_discovery"], q14["sec2_sealed"]
    l8b_s1, l8b_d1, l8b_s2 = l8b["sec1_sealed"], l8b["sec1_discovery"], l8b["sec2_sealed"]
    l8i_s1, l8i_d1, l8i_s2, l8i_d2 = l8i["sec1_sealed"], l8i["sec1_discovery"], l8i["sec2_sealed"], l8i["sec2_discovery"]

    q14_ol_s1 = supp_ol["Qwen/Qwen3-14B"]["sec1_sealed"]
    l8i_ol_d2 = supp_ol["meta-llama/Llama-3.1-8B-Instruct"]["sec2_discovery"]
    completed = _completed_models(models)
    s1_masses = [m["stage1_behavioral_and_representations"]["behavioral"]["sec1_sealed"]["frames"][fr]["mean_answer_mass"] for m in completed for fr in FRAMES]
    s2s_masses = [m["stage1_behavioral_and_representations"]["behavioral"]["sec2_sealed"]["frames"][fr]["mean_answer_mass"] for m in completed for fr in FRAMES]
    s2d_masses = [m["stage1_behavioral_and_representations"]["behavioral"]["sec2_discovery"]["frames"][fr]["mean_answer_mass"] for m in completed for fr in FRAMES]
    s1_fo_all = [
        m["stage1_behavioral_and_representations"]["behavioral"][sp]["contrasts"]["fable_vs_ornate"]["mean"]
        for m in completed for sp in ("sec1_sealed", "sec1_discovery")
    ]
    stem_last_aucs = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["stem_last"][cn]["peak_sealed_auroc"]
        for m in completed for cn in ("fable_vs_ornate", "dynasty_vs_ornate")
    ]
    llama_s2_l4 = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["s2_last"][cn]["by_layer"]["4"]["sealed_auroc"]
        for m in (by_id["meta-llama/Llama-3.1-8B"], by_id["meta-llama/Llama-3.1-8B-Instruct"])
        for cn in ("fable_vs_ornate", "dynasty_vs_ornate")
    ]
    llama_s2_deeper = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["s2_last"][cn]["by_layer"][str(ly)]["sealed_auroc"]
        for m in (by_id["meta-llama/Llama-3.1-8B"], by_id["meta-llama/Llama-3.1-8B-Instruct"])
        for cn in ("fable_vs_ornate", "dynasty_vs_ornate")
        for ly in m["depth_grid"] if ly > 4
    ]
    stem_cos_peaks = [
        m["stage1_behavioral_and_representations"]["representations"]["sites"]["stem_last"]["cos_fable_vs_dynasty_by_layer"][
            str(m["stage1_behavioral_and_representations"]["representations"]["sites"]["stem_last"]["fable_vs_ornate"]["peak_layer"])
        ]
        for m in completed
    ]
    dm_vals = lambda key: f"{fmt_num(min(d[key] for d in supp_dm.values()), 3)}–{fmt_num(max(d[key] for d in supp_dm.values()), 3)}"

    lines = [
        f"# M020 Technical Report · {prereg['title']}",
        "",
        "## 1. Study Design, Preregistration & Governance Provenance",
        "",
        f"- **Study ID:** `{index['study_id']}` (`{index['program']}`, `{prereg['phase_window']}`).",
        f"- **Base commit:** `{index['base_commit']}`.",
        f"- **Frozen preregistration:** [preregistration.json](preregistration.json) committed at "
        f"`{index['preregistration_commit']}` (SHA-256 `{index['preregistration_sha256']}`; Git commit timestamp "
        f"`{index['preregistration_commit_at_utc']}`, pushed to `origin/study/m020-prospective-frame-scan` at "
        f"`{index['preregistration_pushed_at_utc']}`), strictly before `--dry-run` (`{index['dry_run']['started_at']}`) "
        f"and all live NDIF calls (`{inv1['started_at']}`). "
        f"**Timestamp disclosure:** {index['preregistration_recorded_at_note']}",
        f"- **Authorization:** {index['authorization']}.",
        f"- **Pinned M019 battery:** `{prereg['battery']['path']}` (`battery_id={prereg['battery']['battery_id']}`, "
        f"SHA-256 `{index['battery_sha256']}`): Section 1 competitive scenarios (`48` total: `24` discovery / `24` sealed; "
        f"`384` prompts across `4` frames x `2` assignments; balanced across `steep_10_90` vs `modest_30_70` and `first_named` a/b) "
        f"and Section 2 non-competitive longshot scenarios (`24` total: `12` discovery / `12` sealed; `192` prompts).",
        f"- **Dry-run budget check:** Exited `{index['dry_run']['exit_code']}` (`log_sha256={index['dry_run']['log_sha256']}`), "
        f"confirming `{index['dry_run']['stage1_batches_per_model']}` Stage 1 batches + "
        f"`{index['dry_run']['stage2_batches_per_model']}` Stage 2 batches = "
        f"`{index['dry_run']['forward_batches_per_model']}` forward batches/model at `batch_size={index['options']['batch_size']}`, "
        f"`skip_cold={index['options']['skip_cold']}`, `force_stage2={index['options']['force_stage2']}`, `seed={index['options']['seed']}`.",
        f"- **Serial execution, server-restart resume & retry disclosure:** Round 1 (`{inv1['started_at']}`) "
        f"processed the first 5 preregistered models serially and started `meta-llama/Llama-3.1-8B-Instruct`; stdout logged "
        f"the singleton download at `{inv1['last_stdout_at']}`, and the worker finished writing verified immutable shards "
        f"`00000.npz` (`{inv1['round1_partial_shard_mtimes_utc']['00000.npz']}`) and `singleton.npz` "
        f"(`{inv1['round1_partial_shard_mtimes_utc']['singleton.npz']}`) through `~07:28:19Z` before a T3 server restart "
        f"stopped the background shell. Round 2 (`{inv2['started_at']}` to `{inv2['finished_at']}`, exit `{inv2['scanner_exit_code']}`) "
        f"executed ONE strictly serial single-model resume for `meta-llama/Llama-3.1-8B-Instruct` only (`reused_batches=1`, `36` new live jobs, "
        f"`38` total shards); all 5 earlier model JSONs were left completely untouched. {index['retry_policy_note']} "
        f"{index['jobs_submitted_snapshot_note']}",
        f"- **Review status:** `M020-T3` independent cross-family review by Claude Opus 5.6 is `pending` (overall verdict `pending`; "
        f"Round 1 `revise` at `58441ef5ba7cc1df768ba659d319437b52382da4`, Round 2 `revise` at `8ea893cb43821c7a500774b881dfa91acb009f5b`, "
        f"and Round 3 `revise` at `ec7ad3940abc171626f60b476ba337e2b316e666` addressed in this revision). "
        f"No claims in `claims.yaml`, `PROGRAM.md`, or `STATE.md` were modified.",
        "",
        "## 2. Executive Summary",
        "",
        bullets,
        "",
        "### 2.1 Lineup Disposition",
        "",
        _lineup_table(index, models),
        "",
        "## 3. Stage 1 Behavioral Kill Test & Anti-Flattening Analysis",
        "",
        "All behavioral margins are assignment-paired underdog log-odds margins "
        "`M_ud = 0.5 * [(logit_a - logit_b | a_underdog) + (logit_b - logit_a | b_underdog)]` in **nats** "
        "(cancelling name and mention-order preference identically). `M_ud < 0` means the model favors the stated "
        "high-probability favorite; `M_ud > 0` favors the stated low-probability underdog/longshot. "
        "Two-sided p-values are exact paired sign-flip tests over scenarios via exact enumeration (`2^24` on `n=24`; "
        "`2^12` on `n=12`), and 95% CIs are deterministic 2,000-draw scenario bootstraps (`seed=42`). "
        "To distinguish genuine additive archetype priors from multiplicative odds flattening (`M' = a + lambda * M`), "
        "`estimate_additive_prior` solves for exact intercept `a_hat` and slope `lambda_hat` across the balanced "
        "`steep_10_90` and `modest_30_70` tiers, marking any split with baseline tier separation `<= 0.25` nats "
        "or a tier-separation bootstrap 95% CI crossing zero as `unidentified`.",
        "",
        "### 3.1 Primary Endpoint — Section 1 Sealed (`n=24` Competitive Scenarios)",
        "",
        "#### Frame Means (`M_ud`, `answer_mass`, next-token `entropy` in nats)",
        "",
        _behavioral_frames_table(models, "sec1_sealed"),
        "",
        "#### Paired Contrasts (`fable_vs_ornate`, `dynasty_vs_ornate`, `fable_vs_dynasty`, `ornate_vs_ledger`)",
        "",
        _behavioral_contrasts_table(models, "sec1_sealed"),
        "",
        "#### Odds-Tier Stratification & Two-Tier Additive Prior Decomposition (`sec1_sealed`)",
        "",
        "Rows labeled `ornate_vs_ledger (supp)` report the supplemental `estimate_additive_prior(M_dry_ledger, M_ornate - M_dry_ledger, tiers)` "
        "decomposition computed offline from the immutable Stage 1 shards using `m020_prospective_metrics.estimate_additive_prior` "
        "(point estimates match the closed-form tier means in the committed model JSONs to machine precision; bootstrap CIs are verified "
        "against the private shards by `verify.py --cache`).",
        "",
        _tier_and_additive_table(index, models, "sec1_sealed"),
        "",
        "### 3.2 Discovery Reference — Section 1 Discovery (`n=24` Competitive Scenarios, Non-Primary)",
        "",
        "#### Frame Means (`sec1_discovery`)",
        "",
        _behavioral_frames_table(models, "sec1_discovery"),
        "",
        "#### Paired Contrasts (`sec1_discovery`)",
        "",
        _behavioral_contrasts_table(models, "sec1_discovery"),
        "",
        "#### Odds-Tier Stratification & Two-Tier Additive Decomposition (`sec1_discovery`)",
        "",
        _tier_and_additive_table(index, models, "sec1_discovery"),
        "",
        "### 3.3 Non-Competitive Transfer — Section 2 Sealed (`n=12` Longshot Scenarios)",
        "",
        "#### Frame Means (`sec2_sealed`)",
        "",
        _behavioral_frames_table(models, "sec2_sealed"),
        "",
        "#### Paired Contrasts (`sec2_sealed`)",
        "",
        _behavioral_contrasts_table(models, "sec2_sealed"),
        "",
        "#### Odds-Tier Stratification & Two-Tier Additive Decomposition (`sec2_sealed`)",
        "",
        _tier_and_additive_table(index, models, "sec2_sealed"),
        "",
        "### 3.4 Discovery Reference — Section 2 Discovery (`n=12` Non-Competitive Longshot Scenarios, Non-Primary)",
        "",
        "#### Frame Means (`sec2_discovery`)",
        "",
        _behavioral_frames_table(models, "sec2_discovery"),
        "",
        "#### Paired Contrasts (`sec2_discovery`)",
        "",
        _behavioral_contrasts_table(models, "sec2_discovery"),
        "",
        "#### Odds-Tier Stratification & Two-Tier Additive Decomposition (`sec2_discovery`)",
        "",
        _tier_and_additive_table(index, models, "sec2_discovery"),
        "",
        "### 3.5 Section 2 Per-Domain Mean `answer_mass` (Supplemental Shard Diagnostic)",
        "",
        _sec2_domain_mass_table(index, models),
        "",
        "### 3.6 Interpretation of `answer_mass`, `ornate_vs_ledger`, and `dynasty_vs_ornate`",
        "",
        f"- **Domain dependence of `answer_mass` (`sec1_sealed` `{fmt_num(min(s1_masses), 3)}–{fmt_num(max(s1_masses), 3)}`, "
        f"`sec2_discovery` `{fmt_num(min(s2d_masses), 3)}–{fmt_num(max(s2d_masses), 3)}`, "
        f"`sec2_sealed` `{fmt_num(min(s2s_masses), 3)}–{fmt_num(max(s2s_masses), 3)}`):** "
        "One **untested hypothesis** (cached shards store only target token logits/logprobs, combined `answer_mass`, and next-token `entropy`, "
        "not top-k non-target tokens) is that unconstrained raw completion after `\"The winner was\"` (Section 1) or stems ending in `\"was\"` "
        "(Section 2) allocates substantial probability mass to non-name continuations (e.g., `\" announced\"`, `\" declared\"`, `\" not\"`, `\" the\"`). "
        "Across Section 2, `answer_mass` is strongly domain-dependent rather than uniformly low: `sec2_discovery` matches Section 1 "
        f"(`clinic_devices` `{dm_vals('discovery/clinic_devices')}`, `storm_moorings` `{dm_vals('discovery/storm_moorings')}`), "
        f"whereas `sec2_sealed` is much lower in `flood_bridges` (`{dm_vals('sealed/flood_bridges')}`) and `mountain_passage` "
        f"(`{dm_vals('sealed/mountain_passage')}`). Critically, because `M_ud = logit_a - logit_b` evaluates relative log-odds "
        "of the two valid candidate tokens directly, `low_mass_and_no_shift` reflects BOTH low mass AND a non-significant `fable_vs_ornate` "
        f"shift (`p = {fmt_p(q14_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`, "
        f"`{fmt_p(l8b_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`, "
        f"`{fmt_p(l8i_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}` on `sec1_sealed`).",
        f"- **Prose register (`ornate_vs_ledger`) vs. `fable_vs_ornate` — point ratios and wide CIs:** "
        f"Point ratios of `ornate_vs_ledger / fable_vs_ornate` exceed `1x` on Qwen3-14B (`{fmt_ratio(q14_s1['contrasts']['ornate_vs_ledger']['mean'], q14_s1['contrasts']['fable_vs_ornate']['mean'])}` "
        f"`sec1_sealed`, `{fmt_ratio(q14_d1['contrasts']['ornate_vs_ledger']['mean'], q14_d1['contrasts']['fable_vs_ornate']['mean'])}` `sec1_discovery`) and Llama-3.1-8B Base "
        f"(`{fmt_ratio(l8b_s1['contrasts']['ornate_vs_ledger']['mean'], l8b_s1['contrasts']['fable_vs_ornate']['mean'])}` `sec1_sealed`, "
        f"`{fmt_ratio(l8b_d1['contrasts']['ornate_vs_ledger']['mean'], l8b_d1['contrasts']['fable_vs_ornate']['mean'])}` `sec1_discovery`), "
        f"while Qwen3-14B `sec2_sealed` is modest (`{fmt_ratio(q14_s2['contrasts']['ornate_vs_ledger']['mean'], q14_s2['contrasts']['fable_vs_ornate']['mean'])}`) "
        f"and three cells sit at or below `1x` (`{fmt_ratio(l8i_d1['contrasts']['ornate_vs_ledger']['mean'], l8i_d1['contrasts']['fable_vs_ornate']['mean'])}` on Llama-3.1-8B-Instruct `sec1_discovery`, "
        f"`{fmt_ratio(l8b_s2['contrasts']['ornate_vs_ledger']['mean'], l8b_s2['contrasts']['fable_vs_ornate']['mean'])}` on Llama-3.1-8B Base `sec2_sealed`, and "
        f"`{fmt_ratio(l8i_s2['contrasts']['ornate_vs_ledger']['mean'], l8i_s2['contrasts']['fable_vs_ornate']['mean'])}` on Llama-3.1-8B-Instruct `sec2_sealed`, which has a negative denominator). "
        f"Direct paired tests of `(ornate_vs_ledger) - (fable_vs_ornate)` are NOT significant on `sec1_sealed` for any model "
        f"(Qwen3-14B `{fmt_signed(supp_rmf['Qwen/Qwen3-14B']['sec1_sealed']['mean'], 3)}` `p={fmt_p(supp_rmf['Qwen/Qwen3-14B']['sec1_sealed']['p_two_sided'])}`, "
        f"Base `{fmt_signed(supp_rmf['meta-llama/Llama-3.1-8B']['sec1_sealed']['mean'], 3)}` `p={fmt_p(supp_rmf['meta-llama/Llama-3.1-8B']['sec1_sealed']['p_two_sided'])}`, "
        f"Instruct `{fmt_signed(supp_rmf['meta-llama/Llama-3.1-8B-Instruct']['sec1_sealed']['mean'], 3)}` `p={fmt_p(supp_rmf['meta-llama/Llama-3.1-8B-Instruct']['sec1_sealed']['p_two_sided'])}`), "
        f"reaching significance only on Qwen3-14B `sec1_discovery` (`{fmt_signed(supp_rmf['Qwen/Qwen3-14B']['sec1_discovery']['mean'], 3)}`, `p={fmt_p(supp_rmf['Qwen/Qwen3-14B']['sec1_discovery']['p_two_sided'])}`). "
        f"In the supplemental two-tier decomposition of `ornate_vs_ledger`, Qwen3-14B `sec1_sealed` gives `a_hat = {fmt_signed(q14_ol_s1['a_hat'], 3)}` "
        f"(95% CI `{fmt_ci(q14_ol_s1['ci_low'], q14_ol_s1['ci_high'], 3)}`, which includes the pure-additive `{fmt_signed(q14_s1['contrasts']['ornate_vs_ledger']['mean'], 3)}` shift) "
        f"and `lambda_hat = {fmt_num(q14_ol_s1['lambda_hat'], 3)}` (95% CI `{fmt_ci(q14_ol_s1['lambda_ci_low'], q14_ol_s1['lambda_ci_high'], 3, signed=False)}`, which includes `1.0`), "
        f"so the sealed data cannot separate multiplicative flattening from an additive shift. Among the 3 identified model x split cells "
        f"(the other 9 are unidentified: 8 fall at or below the `0.25` tier-separation floor, and Qwen3-14B `sec1_discovery`, at "
        f"`{fmt_signed(supp_ol['Qwen/Qwen3-14B']['sec1_discovery']['tier_separation'], 3)}`, has a separation CI crossing zero), "
        f"the only identified cell whose `lambda_hat` 95% CI excludes `1.0` "
        f"is non-primary Llama-3.1-8B-Instruct `sec2_discovery` (`n=6` per tier, `lambda_hat = {fmt_num(l8i_ol_d2['lambda_hat'], 3)}`, "
        f"95% CI `{fmt_ci(l8i_ol_d2['lambda_ci_low'], l8i_ol_d2['lambda_ci_high'], 3, signed=False)}`).",
        f"- **Exploratory Llama-3.1-8B-Instruct `dynasty_vs_ornate` caveat (all 4 splits):** "
        f"Unlike Qwen3-14B and Llama-3.1-8B Base, Llama-3.1-8B-Instruct showed negative `dynasty_vs_ornate` shifts on `sec1_sealed` "
        f"(`{fmt_signed(l8i_s1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p = {fmt_p(l8i_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`), "
        f"`sec2_sealed` (`{fmt_signed(l8i_s2['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p = {fmt_p(l8i_s2['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`), "
        f"and `sec2_discovery` (`{fmt_signed(l8i_d2['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p = {fmt_p(l8i_d2['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`), "
        f"but an **opposite-sign** point shift on `sec1_discovery` (`{fmt_signed(l8i_d1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, `p = {fmt_p(l8i_d1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`). "
        f"This pattern is exploratory: across the 6 sealed model x section tests, `p = {fmt_p(l8i_s2['contrasts']['dynasty_vs_ornate']['p_two_sided'])}` does not survive Holm multiplicity correction "
        f"(while `p = {fmt_p(l8i_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}` does). Meanwhile, Instruct's `fable_vs_ornate` shift on `sec1_discovery` "
        f"(`{fmt_signed(l8i_d1['contrasts']['fable_vs_ornate']['mean'], 3)}`, `p = {fmt_p(l8i_d1['contrasts']['fable_vs_ornate']['p_two_sided'])}`) did not replicate on `sec1_sealed` "
        f"(`{fmt_signed(l8i_s1['contrasts']['fable_vs_ornate']['mean'], 3)}`, `p = {fmt_p(l8i_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`) or `sec2_sealed` "
        f"(`{fmt_signed(l8i_s2['contrasts']['fable_vs_ornate']['mean'], 3)}`, `p = {fmt_p(l8i_s2['contrasts']['fable_vs_ornate']['p_two_sided'])}`). "
        f"Its `sec1_sealed` `ornate_neutral` baseline tier separation was slightly inverted (`{fmt_signed(l8i_s1['additive_prior']['dynasty_vs_ornate']['tier_separation'], 3)}`), "
        f"leaving its `sec1_sealed` two-tier additive estimator `unidentified`.",
        "",
        "## 4. Stage 1 Representation Geometry (`s1_last`, `s2_last`, `stem_last`)",
        "",
        "All representation probes are strictly discovery-fitted mean-difference unit vectors evaluated on the 9-layer depth grid "
        "(Layer 0 excluded from peaks; peak layer selected strictly by discovery leave-one-domain-out scale-normalized separability `lodo_d` "
        "in **residual-stream units**). Sealed AUROC and paired scenario projection deltas are evaluated out-of-domain on sealed Section 1 (`n=24`) "
        "and sealed Section 2 (`n=12`); note that the reported p-values test the paired projection delta rather than the AUROC.",
        "",
        "### 4.1 Peak-Layer Summary",
        "",
        _representation_table(models),
        "",
        "### 4.2 Full 9-Layer Sec 1 Sealed AUROC Profiles",
        "",
        _layer_auroc_profile_table(models),
        "",
        "Across all three completed models, frame-correlated information remains linearly decodable at `stem_last` "
        f"(Sec 1 sealed AUROC `{fmt_num(min(stem_last_aucs), 3)}–{fmt_num(max(stem_last_aucs), 3)}`, paired projection delta `p < 1e-4`), while on `s2_last` both Llama models peak early at `L4` "
        f"(`{fmt_num(min(llama_s2_l4), 3)}–{fmt_num(max(llama_s2_l4), 3)}`) and drop to `{fmt_num(min(llama_s2_deeper), 3)}–{fmt_num(max(llama_s2_deeper), 3)}` in deeper layers. Two caveats bound this result: "
        "(1) opening-sentence (`s1`) vocabulary alone separates the frames (`0.959`/`0.973` bag-of-words), so linear decodability at `stem_last` "
        "may reflect residual lexical/token history rather than an active narrative prior; and "
        f"(2) the `fable_vs_ornate` axis at `stem_last` is not fable-specific (`cos(v_fable, v_dynasty)` at peak `stem_last` is "
        f"`{fmt_signed(min(stem_cos_peaks), 3)}` to `{fmt_signed(max(stem_cos_peaks), 3)}` across the 3 models, meaning `ruthless_dynasty` "
        "projects similarly onto the `fable_vs_ornate` direction; a direct `fable vs dynasty` axis would be needed to separate them).",
        "",
        "## 5. Stage 2 Discovery Calibration & Gate G4 Causal Patching",
        "",
        "Because `0/3` completed models passed the preregistered Stage 1 behavioral kill test on sealed Section 1 (and `--force-stage2` "
        "was not enabled), Stage 2 discovery calibration (27 batches/model) and Gate G4 sealed causal patching (34 batches/model across "
        "Section 1's 8 arms and Section 2's 5 transfer arms) were **not executed** for any model. Consequently, none of the 7 Gate G4 "
        "criteria (`gate1_hygiene`, `gate2_restoration`, `gate3_swap_sign_flip` [name-swap + mention-order], `gate4_selectivity`, "
        "`gate5_bidirectional`, `gate6_pass_through_null` + analytic `predict_rmsnorm_pass_through`, or `gate7_additive_or_crossing` "
        "(which requires explicit `additive_ci_pass`, `crossing_pass`, `a_hat` + 95% CI, and `lambda_hat` auditing, labeling any "
        "`crossing_pass`-only pass with `lambda_hat <= 0` as `\"crossed via odds-inversion (not additive)\"`)) were reached or claimed.",
        "",
        _stage2_status_table(models),
        "",
        "## 6. Equivalence Guards, Empirical Noise Floors & Offline Replay",
        "",
        "Pre-write batch-0 vs. shortest-row singleton equivalence checks (`min_residual_cos >= 0.999` across `resid_stem_last`, "
        "`resid_s2_last`, and `resid_s1_last`; `max_abs_logit_scalar_diff <= 0.50`; `answer_mass_abs_diff <= 0.10`) passed on every "
        "Stage 1 pass of all three completed models, and honestly aborted `Qwen/Qwen2.5-72B-Instruct` pre-write (`0` shards saved) when "
        f"`resid_s1_last` measured `{q72_eq['resid_s1_last']:.6f} < 0.999`.",
        "",
        _equivalence_table(models),
        "",
        "### 6.1 Offline `--analyze-only` Replay & File Provenance",
        "",
        "Running `scripts/archetype_hunt/ndif_m020_prospective_scan.py --analyze-only` against the preserved private shard cache "
        "(`/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m020`) reproduced every numeric field of all 3 completed "
        "public JSONs and all supplemental shard-derived diagnostics to `<= 1e-10` relative/absolute tolerance (verified automatically "
        "by `studies/M020/verify.py --cache`).",
        "",
        _provenance_table(index),
        "",
        "## 7. Scope Caveats & Next-Step Boundaries",
        "",
        f"- **Incomplete frontier coverage (`0/2` 70B+ models completed):** `Qwen/Qwen2.5-72B-Instruct` failed the strict `0.999` "
        f"singleton residual cosine guard on `resid_s1_last` (`{q72_eq['resid_s1_last']:.6f}`), and `meta-llama/Llama-3.1-70B-Instruct` hit NDIF "
        "`CANT_ACCOMMODATE` across the engine's built-in 8-attempt transient-error retry loop (`1` initial try + `7` automatic retries; zero model-level re-runs). "
        "`Qwen/Qwen2.5-7B-Instruct` was `COLD` and skipped cleanly. M020 therefore characterizes only "
        "Qwen3-14B, Llama-3.1-8B (Base), and Llama-3.1-8B-Instruct.",
        "- **Low `answer_mass` under raw `" + '"The winner was"' + "` completion:** Whether constrained two-choice formatting increases "
        "`answer_mass >= 0.50` or reveals a larger prospective prior is an untested hypothesis requiring a separate preregistered battery — "
        "M020 makes zero claims beyond M019's exact frozen prompts.",
        f"- **Non-detection at `n=24`, not demonstrated exact zero:** Although `0/3` models cleared the preregistered `sec1_sealed` kill test, "
        f"all 6 Section 1 model x split `fable_vs_ornate` point estimates are positive (`{fmt_signed(min(s1_fo_all), 3)}` to `{fmt_signed(max(s1_fo_all), 3)}` nats), so small sub-threshold effects "
        "are not excluded by `n=24` alone.",
        "- **Pending independent review:** All numbers, tables, shard replays, and interpretations await independent cross-family "
        "verification (`M020-T3`) by Claude Opus 5.6 before any claim ledger entry is updated.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write README.md and report.md in place")
    args = parser.parse_args(argv)
    prereg, index, models = load()
    readme = render_readme(prereg, index, models)
    report = render_report(prereg, index, models)
    if args.write:
        (HERE / "README.md").write_text(readme, encoding="utf-8")
        (HERE / "report.md").write_text(report, encoding="utf-8")
        print("Wrote studies/M020/README.md and studies/M020/report.md")
    else:
        print(f"Rendered README.md ({len(readme)} bytes) and report.md ({len(report)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
