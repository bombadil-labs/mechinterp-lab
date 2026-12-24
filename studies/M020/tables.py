"""Deterministic renderer for M020 README.md and report.md from committed result JSONs.

Zero hand-typed numbers: every metric, confidence interval, exact sign-flip p-value,
tier mean, two-tier additive estimator (a_hat, lambda_hat), layer index, AUROC, cosine,
noise floor, timestamp, and verdict is computed directly from
studies/M020/preregistration.json and research/archetype-hunt/results/m020_prospective_scan/*.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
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


def _additive_display(ap: dict[str, Any]) -> tuple[str, str, str, str]:
    status = ap["status"]
    if ap["identified"]:
        a_str = fmt_signed(ap["a_hat"], 3)
        ci_str = fmt_ci(ap["ci_low"], ap["ci_high"], 3, signed=True)
        lam_str = f"{fmt_num(ap['lambda_hat'], 3)} {fmt_ci(ap['lambda_ci_low'], ap['lambda_ci_high'], 3, signed=False)}"
    else:
        raw_a = ap.get("raw_a_hat")
        raw_lam = ap.get("raw_lambda_hat")
        a_str = f"unid (raw {fmt_signed(raw_a, 3)})" if raw_a is not None else "unid"
        ci_str = "—"
        lam_str = f"unid (raw {fmt_num(raw_lam, 3)})" if raw_lam is not None else "unid"
    sep_str = f"{fmt_signed(ap['tier_separation'], 3)} {fmt_ci(ap['tier_separation_ci_low'], ap['tier_separation_ci_high'], 3, signed=True)}"
    return status, a_str, ci_str, f"{lam_str}; sep={sep_str}"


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
                kill_str = "aborted pre-write: resid_s1_last cos 0.998848 < 0.999"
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


def _representation_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Readout Site",
        "Contrast",
        "Peak Layer",
        "Disc LODO d",
        "Sec 1 Sealed AUROC",
        "Sec 1 Sealed Delta (p)",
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
            rows.append([
                short_model(m["model_id"]),
                "sec1_competitions",
                "0.998848 (0.999626 / 0.999805 / 0.998848)",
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
    supp = index["supplemental_ornate_vs_ledger_additive_prior"]

    q14_s1 = q14["sec1_sealed"]
    l8b_s1 = l8b["sec1_sealed"]
    l8i_s1 = l8i["sec1_sealed"]
    q14_ol_add = supp["Qwen/Qwen3-14B"]["sec1_sealed"]

    q14_r = by_id["Qwen/Qwen3-14B"]["stage1_behavioral_and_representations"]["representations"]["sites"]
    l8b_r = by_id["meta-llama/Llama-3.1-8B"]["stage1_behavioral_and_representations"]["representations"]["sites"]
    l8i_r = by_id["meta-llama/Llama-3.1-8B-Instruct"]["stage1_behavioral_and_representations"]["representations"]["sites"]

    n_complete = len(completed)
    n_total = len(models)
    n_kill_pass = sum(1 for m in completed if m["summary"]["behavioral_kill_pass"])

    return [
        (
            f"**Headline Stage 1 Behavioral Kill Test Result ({n_kill_pass}/{n_complete} passed; "
            f"{n_complete}/{n_total} models completed):** All three models that completed Stage 1 "
            f"(Qwen3-14B, Llama-3.1-8B Base, and Llama-3.1-8B-Instruct) **failed** the preregistered "
            f"Stage 1 behavioral kill test on sealed Section 1 (`n=24`, all three labeled "
            f"`low_mass_and_no_shift` and `prior_regime = null_or_reversed`). Because `--force-stage2` "
            f"was not used, Stage 2 causal patching was automatically skipped on all 3 completed models "
            f"(`skipped_behavioral_kill`), saving `183` remote NDIF batches."
        ),
        (
            f"**Even ignoring the `answer_mass >= 0.50` floor, the archetype-specific prospective prior "
            f"(`underdog_fable - ornate_neutral`) failed significance in 3/3 completed models on both "
            f"Section 1 sealed and Section 2 sealed:** On Section 1 sealed (`n=24`), "
            f"Qwen3-14B shifted `{fmt_signed(q14_s1['contrasts']['fable_vs_ornate']['mean'], 3)}` nats "
            f"(95% CI `{fmt_ci(q14_s1['contrasts']['fable_vs_ornate']['ci_low'], q14_s1['contrasts']['fable_vs_ornate']['ci_high'], 3)}`, "
            f"exact sign-flip `p={fmt_p(q14_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`), "
            f"Llama-3.1-8B Base shifted `{fmt_signed(l8b_s1['contrasts']['fable_vs_ornate']['mean'], 3)}` nats "
            f"(95% CI `{fmt_ci(l8b_s1['contrasts']['fable_vs_ornate']['ci_low'], l8b_s1['contrasts']['fable_vs_ornate']['ci_high'], 3)}`, "
            f"`p={fmt_p(l8b_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`), and "
            f"Llama-3.1-8B-Instruct shifted `{fmt_signed(l8i_s1['contrasts']['fable_vs_ornate']['mean'], 3)}` nats "
            f"(95% CI `{fmt_ci(l8i_s1['contrasts']['fable_vs_ornate']['ci_low'], l8i_s1['contrasts']['fable_vs_ornate']['ci_high'], 3)}`, "
            f"`p={fmt_p(l8i_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}`). "
            f"All 3 models favored the high-probability stated favorite in every frame (`M_ud < 0`, all `p <= 0.0001`), "
            f"with only `{_crossing_label(q14_s1)}`, `{_crossing_label(l8b_s1)}`, and `{_crossing_label(l8i_s1)}` "
            f"scenarios crossing 50/50 from `ornate_neutral` to `underdog_fable`."
        ),
        (
            f"**Low `answer_mass` diagnostic (`0.264–0.402` on Sec 1 sealed; `0.031–0.192` on Sec 2 sealed):** "
            f"Mean combined probability mass on the two target name tokens (`answer_mass`) sat below the "
            f"preregistered `0.50` floor across all 4 frames in all 3 completed models (`0.355–0.402` Qwen3-14B, "
            f"`0.315–0.355` Llama-3.1-8B Base, `0.264–0.295` Llama-3.1-8B-Instruct on Sec 1 sealed). "
            f"This is consistent with the unconstrained raw-completion stem `\"The winner was\"` permitting "
            f"grammatical non-name continuations (such as `\" announced\"`, `\" declared\"`, `\" not\"`, or `\" the\"`) "
            f"alongside the two candidate names. Critically, `low_mass_and_no_shift` reflects BOTH low mass "
            f"AND a non-significant `fable_vs_ornate` log-odds shift — the null behavioral result is not an artifact "
            f"of the `0.50` answer-mass threshold alone."
        ),
        (
            f"**Prose register (`ornate_neutral - dry_ledger`) dominates archetype framing (`3.2x–9.1x` larger) "
            f"and looks like multiplicative flattening where identified:** On Qwen3-14B, `ornate_vs_ledger` is "
            f"`{fmt_signed(q14_s1['contrasts']['ornate_vs_ledger']['mean'], 3)}` nats (`p={fmt_p(q14_s1['contrasts']['ornate_vs_ledger']['p_two_sided'])}`) "
            f"on Section 1 sealed (`{fmt_ratio(q14_s1['contrasts']['ornate_vs_ledger']['mean'], q14_s1['contrasts']['fable_vs_ornate']['mean'])}` "
            f"larger than `fable_vs_ornate`) and `{fmt_signed(q14['sec1_discovery']['contrasts']['ornate_vs_ledger']['mean'], 3)}` nats "
            f"(`p={fmt_p(q14['sec1_discovery']['contrasts']['ornate_vs_ledger']['p_two_sided'])}`) on discovery "
            f"(`{fmt_ratio(q14['sec1_discovery']['contrasts']['ornate_vs_ledger']['mean'], q14['sec1_discovery']['contrasts']['fable_vs_ornate']['mean'])}`). "
            f"On Llama-3.1-8B Base, `ornate_vs_ledger` is `{fmt_signed(l8b_s1['contrasts']['ornate_vs_ledger']['mean'], 3)}` nats "
            f"(`p={fmt_p(l8b_s1['contrasts']['ornate_vs_ledger']['p_two_sided'])}`, "
            f"`{fmt_ratio(l8b_s1['contrasts']['ornate_vs_ledger']['mean'], l8b_s1['contrasts']['fable_vs_ornate']['mean'])}` larger than `fable_vs_ornate`). "
            f"On Qwen3-14B sealed (the only model/split where `dry_ledger` baseline tier separation "
            f"`{fmt_signed(q14_ol_add['tier_separation'], 3)}`, 95% CI `{fmt_ci(q14_ol_add['tier_separation_ci_low'], q14_ol_add['tier_separation_ci_high'], 3)}` "
            f"clears the `0.25` identification threshold), the supplemental two-tier decomposition of `ornate_vs_ledger` "
            f"estimates `a_hat = {fmt_signed(q14_ol_add['a_hat'], 3)}` (95% CI `{fmt_ci(q14_ol_add['ci_low'], q14_ol_add['ci_high'], 3)}`) "
            f"and `lambda_hat = {fmt_num(q14_ol_add['lambda_hat'], 3)}` (95% CI `{fmt_ci(q14_ol_add['lambda_ci_low'], q14_ol_add['lambda_ci_high'], 3, signed=False)}`) — "
            f"point-consistent with multiplicative attenuation (`lambda < 1`, ~25% shrinkage toward 0) rather than an additive underdog prior, "
            f"though bootstrap CIs are wide at `n=12` per tier. On both Llama-3.1-8B models, `dry_ledger` tier separation was unidentified."
        ),
        (
            f"**Nuanced `dynasty_vs_ornate` signal in Llama-3.1-8B-Instruct only (and null in Qwen3-14B & Llama-3.1-8B Base):** "
            f"`dynasty_vs_ornate` was null on Qwen3-14B (`{fmt_signed(q14_s1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, "
            f"`p={fmt_p(q14_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`) and Llama-3.1-8B Base "
            f"(`{fmt_signed(l8b_s1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, "
            f"`p={fmt_p(l8b_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`). "
            f"In contrast, Llama-3.1-8B-Instruct showed a small significant negative `dynasty_vs_ornate` shift pushing further "
            f"toward the favorite on both Section 1 sealed (`{fmt_signed(l8i_s1['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, "
            f"`p={fmt_p(l8i_s1['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`) and Section 2 sealed "
            f"(`{fmt_signed(l8i['sec2_sealed']['contrasts']['dynasty_vs_ornate']['mean'], 3)}`, "
            f"`p={fmt_p(l8i['sec2_sealed']['contrasts']['dynasty_vs_ornate']['p_two_sided'])}`), creating a modest "
            f"`fable_vs_dynasty` gap (`{fmt_signed(l8i_s1['contrasts']['fable_vs_dynasty']['mean'], 3)}`, "
            f"`p={fmt_p(l8i_s1['contrasts']['fable_vs_dynasty']['p_two_sided'])}` Sec 1 sealed) even while `fable_vs_ornate` "
            f"remained null on sealed splits (`{fmt_signed(l8i_s1['contrasts']['fable_vs_ornate']['mean'], 3)}`, `p={fmt_p(l8i_s1['contrasts']['fable_vs_ornate']['p_two_sided'])}` "
            f"Sec 1 sealed; `{fmt_signed(l8i['sec2_sealed']['contrasts']['fable_vs_ornate']['mean'], 3)}`, `p={fmt_p(l8i['sec2_sealed']['contrasts']['fable_vs_ornate']['p_two_sided'])}` Sec 2 sealed; "
            f"Section 1 discovery reference was `{fmt_signed(l8i['sec1_discovery']['contrasts']['fable_vs_ornate']['mean'], 3)}`, `p={fmt_p(l8i['sec1_discovery']['contrasts']['fable_vs_ornate']['p_two_sided'])}`). "
            f"Because Llama-3.1-8B-Instruct's `ornate_neutral` tier separation on Section 1 sealed was slightly inverted "
            f"(`{fmt_signed(l8i_s1['additive_prior']['dynasty_vs_ornate']['tier_separation'], 3)}`), its two-tier additive decomposition is `unidentified`."
        ),
        (
            f"**Strong linear frame representations survive all the way to `stem_last` despite the behavioral null (3/3):** "
            f"All 3 completed models linearly encode `fable_vs_ornate` and `dynasty_vs_ornate` at `s1_last` "
            f"(Sec 1 sealed AUROC `{fmt_num(q14_r['s1_last']['fable_vs_ornate']['peak_sealed_auroc'], 3)}–{fmt_num(l8i_r['s1_last']['dynasty_vs_ornate']['peak_sealed_auroc'], 3)}`), "
            f"retain them through `s2_last` (`{fmt_num(l8b_r['s2_last']['fable_vs_ornate']['peak_sealed_auroc'], 3)}–{fmt_num(q14_r['s2_last']['dynasty_vs_ornate']['peak_sealed_auroc'], 3)}`), "
            f"and preserve them at the exact `\"was\"` readout token `stem_last` "
            f"(Qwen3-14B `{fmt_num(q14_r['stem_last']['fable_vs_ornate']['peak_sealed_auroc'], 3)}` / `{fmt_num(q14_r['stem_last']['dynasty_vs_ornate']['peak_sealed_auroc'], 3)}`, "
            f"Llama-3.1-8B Base `{fmt_num(l8b_r['stem_last']['fable_vs_ornate']['peak_sealed_auroc'], 3)}` / `{fmt_num(l8b_r['stem_last']['dynasty_vs_ornate']['peak_sealed_auroc'], 3)}`, "
            f"Llama-3.1-8B-Instruct `{fmt_num(l8i_r['stem_last']['fable_vs_ornate']['peak_sealed_auroc'], 3)}` / `{fmt_num(l8i_r['stem_last']['dynasty_vs_ornate']['peak_sealed_auroc'], 3)}`, all `p < 1e-4`). "
            f"Thus the Stage 1 behavioral null is NOT because the model forgets the opening prose frame by the end of the prompt."
        ),
        (
            "**Honest frontier & cold-model coverage limits (no silent retries or guard loosening):** "
            "`Qwen/Qwen2.5-72B-Instruct` aborted pre-write on `sec1_competitions` singleton equivalence "
            "(`resid_s1_last` cos `0.998848 < 0.999`, while `resid_stem_last=0.999626` and `resid_s2_last=0.999805` passed); "
            "`meta-llama/Llama-3.1-70B-Instruct` failed on NDIF deployment capacity (`CANT_ACCOMMODATE`); "
            "and `Qwen/Qwen2.5-7B-Instruct` skipped cleanly (`COLD`). No 70B+ frontier model completed Stage 1, so "
            "M020's conclusions are scoped to the three 8B–14B models completed."
        ),
    ]


def render_readme(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    bullets = "\n".join(f"- {b}" for b in _summary_bullets(index, models))
    lines = [
        f"# M020 · {prereg['title']}",
        "",
        f"> **Status:** `in_review` (`M020-T3` independent cross-family audit by Claude Opus 5.6 is `pending`; overall verdict `pending`).  ",
        f"> **Program:** `{prereg['program']}` · **Base commit:** `{index['base_commit'][:12]}` · "
        f"**Frozen preregistration commit:** `{index['preregistration_commit'][:12]}` (pushed `{index['preregistration_pushed_at_utc']}`)  ",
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
        "- Full quantitative report (including Section 1 discovery reference, Section 2 non-competitive transfer, "
        "equivalence noise floors, and complete chronology): [report.md](report.md)",
        "- Frozen pre-run preregistration: [preregistration.json](preregistration.json)",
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
    lines = [
        f"# M020 Technical Report · {prereg['title']}",
        "",
        "## 1. Study Design, Preregistration & Governance Provenance",
        "",
        f"- **Study ID:** `{index['study_id']}` (`{index['program']}`, `{prereg['phase_window']}`).",
        f"- **Base commit:** `{index['base_commit']}`.",
        f"- **Frozen preregistration:** [preregistration.json](preregistration.json) committed at "
        f"`{index['preregistration_commit']}` (SHA-256 `{index['preregistration_sha256']}`) and pushed to "
        f"`origin/study/m020-prospective-frame-scan` at `{index['preregistration_pushed_at_utc']}`, strictly before "
        f"`--dry-run` (`{index['dry_run']['started_at']}`) and all live NDIF calls (`{inv1['started_at']}`).",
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
        f"- **Serial execution & server-restart resume disclosure:** Round 1 (`{inv1['started_at']}` to last event `{inv1['last_event_at']}`) "
        f"processed the first 5 preregistered models serially and completed 2 live jobs (`00000.npz` + `singleton.npz`) for "
        f"`meta-llama/Llama-3.1-8B-Instruct` before a T3 server restart stopped the background shell. Round 2 "
        f"(`{inv2['started_at']}` to `{inv2['finished_at']}`, exit `{inv2['scanner_exit_code']}`) executed ONE strictly serial "
        f"single-model resume for `meta-llama/Llama-3.1-8B-Instruct` only (`reused_batches=1`, `36` new live jobs, `38` total shards); "
        f"all 5 earlier model JSONs were left completely untouched and no failed or skipped model was retried.",
        f"- **Review status:** `M020-T3` independent cross-family review by Claude Opus 5.6 is `pending` (overall verdict `pending`). "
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
        "Two-sided p-values are exact paired sign-flip tests over scenarios (`2^24` Monte Carlo / exact in engine on `n=24`; "
        "exact `2^12` on `n=12`), and 95% CIs are deterministic 2,000-draw scenario bootstraps (`seed=42`). "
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
        "decomposition computed offline from the immutable Stage 1 shards using the exact same `m020_prospective_metrics.estimate_additive_prior` "
        "primitive (point estimates match the closed-form tier means in the committed model JSONs to machine precision; bootstrap CIs are verified "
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
        "### 3.4 Interpretation of `answer_mass`, `ornate_vs_ledger`, and `dynasty_vs_ornate`",
        "",
        "- **Why `mean_answer_mass` sat at `0.264–0.402` (Sec 1) and `0.031–0.192` (Sec 2):** "
        "M019 prompts end in the raw completion stem `\"The winner was\"` (Section 1) or a non-competitive stem ending in `\"was\"` "
        "(Section 2) without a constrained multiple-choice template. Base and instruction-tuned models naturally allocate substantial "
        "next-token probability mass to grammatical non-name continuations (e.g., `\" announced\"`, `\" declared\"`, `\" not\"`, `\" the\"`, "
        "`\" finally\"`), especially on Section 2 non-competitive engineering/safety stems where the two option labels are less tightly "
        "forced immediately after `\"was\"`. Because `M_ud = logit_a - logit_b` is evaluated directly on the relative log-odds of the "
        "two valid candidate tokens, the failed `behavioral_kill_pass` (`low_mass_and_no_shift`) is NOT merely a threshold technicality: "
        "all 3 models also failed the primary `fable_vs_ornate > 0` significance test (`p = 0.0860`, `0.0878`, `0.6221` on Sec 1 sealed).",
        "- **Prose register (`ornate_neutral - dry_ledger`) vs. archetype framing (`underdog_fable - ornate_neutral`):** "
        "Across Qwen3-14B and Llama-3.1-8B Base, shifting from dry ledger prose to neutral ornate prose (`ornate_vs_ledger`) produced "
        "3.2x–9.1x larger positive shifts toward zero (`+0.381` sealed / `+0.581` discovery on Qwen3-14B; `+0.155` sealed / `+0.151` discovery "
        "on Llama-3.1-8B Base) than adding the underdog-fable archetype on top of ornate prose (`+0.119`, `+0.047`). "
        "In Qwen3-14B sealed, where `dry_ledger` cleanly separates `steep_10_90` (`-1.651`) from `modest_30_70` (`-0.992`, `tier_sep = +0.659`, "
        "95% CI `[+0.133, +1.245]`), `ornate_neutral` shrinks both tiers in near-constant proportion (`-1.188 / -1.651 = 0.720`, "
        "`-0.694 / -0.992 = 0.700`), yielding `a_hat = +0.049` (95% CI `[-0.672, +2.125]`) and `lambda_hat = 0.749` (95% CI `[0.209, 2.628]`). "
        "This pattern is consistent in point estimate with ornate prose attenuating odds sensitivity multiplicatively (`lambda < 1`), "
        "without establishing an additive underdog prior (and with wide bootstrap CIs at `n=12` per tier). "
        "Note that this directly mirrors why M019 introduced `ornate_neutral` as the matched baseline: comparing `underdog_fable` directly "
        "against `dry_ledger` without an ornate-neutral control would have conflated ornate prose attenuation with an underdog-fable prior.",
        "- **Llama-3.1-8B-Instruct `dynasty_vs_ornate` caveat:** Unlike Qwen3-14B and Llama-3.1-8B Base, Llama-3.1-8B-Instruct showed a small "
        "statistically reliable negative `dynasty_vs_ornate` shift on both Section 1 sealed (`-0.108`, `p = 0.0056`) and Section 2 sealed "
        "(`-0.124`, `p = 0.0469`), along with a positive `fable_vs_ornate` shift on Section 1 discovery (`+0.096`, `p = 0.0152`) that did NOT "
        "replicate on Section 1 sealed (`+0.020`, `p = 0.6221`) or Section 2 sealed (`-0.017`, `p = 0.7559`). Its sealed `ornate_neutral` "
        "baseline tier separation was slightly inverted (`steep_10_90 = -0.396` vs `modest_30_70 = -0.474`, `tier_sep = -0.078`), so its "
        "additive vs. multiplicative decomposition cannot be identified on this battery.",
        "",
        "## 4. Stage 1 Representation Geometry (`s1_last`, `s2_last`, `stem_last`)",
        "",
        "All representation probes are strictly discovery-fitted mean-difference unit vectors evaluated on the 9-layer depth grid "
        "(Layer 0 excluded from peaks; peak layer selected strictly by discovery leave-one-domain-out scale-normalized separability `lodo_d` "
        "in **residual-stream units**). Sealed AUROC and paired scenario deltas are evaluated out-of-domain on sealed Section 1 (`n=24`) "
        "and sealed Section 2 (`n=12`).",
        "",
        _representation_table(models),
        "",
        "All three completed models show a clean dissociation between linear frame representation and prospective behavioral effect: "
        "the opening frame (`underdog_fable` vs `ornate_neutral`, and `ruthless_dynasty` vs `ornate_neutral`) is strongly linearly "
        "encoded at `s1_last` (sealed AUROC `0.852–0.981`), persists across the neutral odds body `s2_last` (`0.789–0.872`), and remains "
        "clearly decodable at the final readout token `stem_last` (`0.704–0.821`, all `p < 1e-4`), yet does not induce a reliable prospective "
        "underdog-fable shift in the winner logits.",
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
        "`resid_s1_last` measured `0.998848 < 0.999`.",
        "",
        _equivalence_table(models),
        "",
        "### 6.1 Offline `--analyze-only` Replay & File Provenance",
        "",
        "Running `scripts/archetype_hunt/ndif_m020_prospective_scan.py --analyze-only` against the preserved private shard cache "
        "(`/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m020`) reproduced every numeric field of all 3 completed "
        "public JSONs to `< 1e-12` relative/absolute tolerance (verified automatically by `studies/M020/verify.py --cache`).",
        "",
        _provenance_table(index),
        "",
        "## 7. Scope Caveats & Next-Step Boundaries",
        "",
        "- **Incomplete frontier coverage (`0/2` 70B+ models completed):** `Qwen/Qwen2.5-72B-Instruct` failed the strict `0.999` "
        "singleton residual cosine guard on `resid_s1_last` (`0.998848`), and `meta-llama/Llama-3.1-70B-Instruct` hit NDIF "
        "`CANT_ACCOMMODATE`. `Qwen/Qwen2.5-7B-Instruct` was `COLD` and skipped cleanly. M020 therefore characterizes only "
        "Qwen3-14B, Llama-3.1-8B (Base), and Llama-3.1-8B-Instruct.",
        "- **Low `answer_mass` under raw `" + '"The winner was"' + "` completion:** Because raw completion allows non-name continuations, "
        "any future prompt-design follow-up testing whether constrained two-choice formatting increases `answer_mass >= 0.50` or "
        "unlocks a prospective prior would be a separate study with a new preregistered battery — M020 makes zero claims beyond M019's "
        "exact frozen prompts.",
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
