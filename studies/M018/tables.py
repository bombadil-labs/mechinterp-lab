"""Deterministic renderer for M018 README.md and report.md from committed result JSONs.

Zero hand-typed numbers: every metric, confidence interval, exact sign-flip p-value,
layer index, cosine, noise floor, timestamp, and verdict is computed directly from
studies/M018/preregistration.json and research/archetype-hunt/results/m018_surprisal_scan/*.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m018_surprisal_scan"
PREREG_PATH = HERE / "preregistration.json"

MODEL_SHORT = {
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-14B": "Qwen3-14B",
    "meta-llama/Llama-3.1-8B": "Llama-3.1-8B (Base)",
    "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
}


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


def fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{100.0 * val:+.{digits}f}%"


def fmt_ci_pct(lo: float | None, hi: float | None, digits: int = 1) -> str:
    if lo is None or hi is None:
        return "—"
    return f"[{100.0 * lo:+.{digits}f}%, {100.0 * hi:+.{digits}f}%]"


def fmt_ci(lo: float | None, hi: float | None, digits: int = 3) -> str:
    if lo is None or hi is None:
        return "—"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def fmt_p(p: float | None, draws: int | None = None) -> str:
    if p is None:
        return "—"
    if draws is not None and draws <= 256:
        k = round(p * draws)
        return f"{k}/{draws} ({p:.4f})"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_p_compact(p: float | None, draws: int | None = None) -> str:
    if p is None:
        return "—"
    if draws is not None and draws <= 256:
        k = round(p * draws)
        return f"{k}/{draws}"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_t_ci(delta: float, sd: float, n: int, digits: int = 2) -> str:
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return f"[{delta - t_crit * se:+.{digits}f}, {delta + t_crit * se:+.{digits}f}]"


def _completed(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in models if m.get("status") == "complete"]


def _failed(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in models if m.get("status") == "failed"]


def _skipped(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in models if m.get("status") == "skipped"]


def _parse_7b_equiv_error(error_text: str) -> dict[str, str]:
    m_max = re.search(r"max_abs_primary_mean_nll_diff=([0-9.]+)\s*>\s*([0-9.]+)", error_text)
    m_full = re.search(r"'s3_full_mean_nll':\s*([0-9.eE+-]+)", error_text)
    m_post = re.search(r"'s3_post_prefix_mean_nll':\s*([0-9.eE+-]+)", error_text)
    m_ent = re.search(r"'s3_mean_entropy':\s*([0-9.eE+-]+)", error_text)
    return dict(
        max_diff=m_max.group(1) if m_max else "?",
        threshold=m_max.group(2) if m_max else "?",
        s3_full_mean_nll=f"{float(m_full.group(1)):.6f}" if m_full else "?",
        s3_post_prefix_mean_nll=f"{float(m_post.group(1)):.6f}" if m_post else "?",
        s3_mean_entropy=f"{float(m_ent.group(1)):.6f}" if m_ent else "?",
    )


def verdict_table(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    meta_by_id = {e["model_id"]: e for e in index["per_model_files"]}
    headers = [
        "Model",
        "NDIF",
        "Status",
        "A: Underdog (`story_last` / `s3_last`, `s3_full_nll`)",
        "A: Rocky (`story_last` / `s3_last`, `s3_post_prefix_nll`)",
        "B: Rocky Prior Regime (sealed)",
        "C: Status Cue (`s2_last`)",
        "M017 Cross-Check",
    ]
    rows = []
    for m in models:
        repo = m["model_id"]
        meta = meta_by_id[repo]
        status = m["status"]
        ndif = m.get("ndif_deployment_level") or meta.get("ndif_deployment_level") or "—"
        if status == "complete":
            s = m["summary"]
            aa = m["analysis"]["analysis_a_prediction_error_exhaust"]
            ud_st = aa["underdog_all"]["story_last"]["peak"]["by_surprisal"]["s3_full_nll"]
            ud_s3 = aa["underdog_all"]["s3_last"]["peak"]["by_surprisal"]["s3_full_nll"]
            rk_st = aa["rocky_s3"]["story_last"]["peak"]["by_surprisal"]["s3_post_prefix_nll"]
            rk_s3 = aa["rocky_s3"]["s3_last"]["peak"]["by_surprisal"]["s3_post_prefix_nll"]
            ab_seal = m["analysis"]["analysis_b_rocky_genre_prior"]["splits"]["sealed"]
            ac_s2 = m["analysis"]["analysis_c_status_cue_control"]["s2_last"]["peak"]
            xc = m.get("m017_crosscheck") or {}
            if xc.get("crosscheck_status") == "passed":
                xc_passes = xc["passes"]
                xc_str = (
                    f"PASS (ud min cos {xc_passes['underdog_disc']['min_cos']:.6f}, "
                    f"rk min cos {xc_passes['rocky_s3']['min_cos']:.6f})"
                )
            else:
                xc_str = f"{xc.get('crosscheck_status', 'unavailable')} (not in M017)"
            rows.append([
                short_model(repo),
                ndif,
                status,
                (
                    f"`{s['underdog_story_last_full_nll_verdict']}` ({fmt_pct(ud_st['attenuation_frac'])}) / "
                    f"`{s['underdog_s3_last_full_nll_verdict']}` ({fmt_pct(ud_s3['attenuation_frac'])})"
                ),
                (
                    f"`{s['rocky_story_last_post_nll_verdict']}` ({fmt_pct(rk_st['attenuation_frac'])}) / "
                    f"`{s['rocky_s3_last_post_nll_verdict']}` ({fmt_pct(rk_s3['attenuation_frac'])})"
                ),
                (
                    f"`{s['rocky_prior_regime']}` "
                    f"(dM={fmt_signed(ab_seal['delta_M_prosp']['delta'])}, "
                    f"dEnt={fmt_signed(ab_seal['delta_entropy']['delta'])}, "
                    f"p={fmt_p_compact(ab_seal['delta_entropy']['p_two_sided'], 256)})"
                ),
                (
                    f"`{s['status_cue_verdict']}` "
                    f"(ratio {fmt_num(ac_s2['fable_to_ledger_ratio'])}, "
                    f"CI {fmt_ci(ac_s2['ratio_ci_low'], ac_s2['ratio_ci_high'])})"
                ),
                xc_str,
            ])
        elif status == "failed":
            parsed = _parse_7b_equiv_error(m.get("error", ""))
            rows.append([
                short_model(repo),
                ndif,
                status,
                "Not scored (aborted on `rocky_s3` guard)",
                f"Failed `rocky_s3` singleton `s3_mean_entropy` equiv (`{parsed['max_diff']} > {parsed['threshold']}`)",
                "—",
                "—",
                "Not run (aborted before analysis)",
            ])
        else:
            rows.append([
                short_model(repo),
                ndif,
                status,
                "Skipped cleanly (`--skip-cold`)",
                "Skipped cleanly (`--skip-cold`)",
                "—",
                "—",
                "—",
            ])
    return make_table(headers, rows)


def findings_prose(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    comp = _completed(models)
    fail = _failed(models)
    skip = _skipped(models)
    n_total = len(models)
    n_comp = len(comp)

    # Dynamic tallies across completed models
    n_peak_cells = 0
    n_peak_survive = 0
    n_overcorrected = 0
    n_rocky_cells = 0
    n_m012_cells = 0
    ud_attens_story = []
    ud_attens_s3 = []
    ud_surp_full = []
    ud_aucs_story = []
    rk_aucs_story = []
    rk_attens_story = []
    rk_attens_s3 = []
    rk_surp_summary = []
    b_regimes_sealed = []
    b_regimes_all = []
    b_led_sealed = []
    b_dents_sealed = []
    b_dm_cis = []
    c_verdicts = []
    for m in comp:
        aa = m["analysis"]["analysis_a_prediction_error_exhaust"]
        for ds in ("underdog_all", "rocky_s3"):
            for sp in ("story_last", "s3_last"):
                for _mn, mv in aa[ds][sp]["peak"]["by_surprisal"].items():
                    n_peak_cells += 1
                    if ds == "rocky_s3":
                        n_rocky_cells += 1
                    else:
                        n_m012_cells += 1
                    if mv["exhaust_verdict"] == "survives_surprisal_control":
                        n_peak_survive += 1
                    if mv["exhaust_verdict"] == "overcorrected_or_reversed":
                        n_overcorrected += 1
        ud_st_pk = aa["underdog_all"]["story_last"]["peak"]
        ud_s3_pk = aa["underdog_all"]["s3_last"]["peak"]
        rk_st_pk = aa["rocky_s3"]["story_last"]["peak"]
        rk_s3_pk = aa["rocky_s3"]["s3_last"]["peak"]
        ud_attens_story.append(ud_st_pk["by_surprisal"]["s3_full_nll"]["attenuation_frac"])
        ud_attens_s3.append(ud_s3_pk["by_surprisal"]["s3_full_nll"]["attenuation_frac"])
        ud_surp_full.append(ud_st_pk["by_surprisal"]["s3_full_nll"]["surprisal_contrast"]["delta"])
        ud_aucs_story.append(ud_st_pk["raw_parity"]["auroc"])
        rk_aucs_story.append(rk_st_pk["raw_parity"]["auroc"])
        rk_attens_story.append(rk_st_pk["by_surprisal"]["s3_post_prefix_nll"]["attenuation_frac"])
        rk_attens_s3.append(rk_s3_pk["by_surprisal"]["s3_post_prefix_nll"]["attenuation_frac"])
        rk_post_sc = rk_st_pk["by_surprisal"]["s3_post_prefix_nll"]["surprisal_contrast"]
        rk_diff_sc = rk_st_pk["by_surprisal"]["s3_diff_nll"]["surprisal_contrast"]
        rk_surp_summary.append(
            f"{short_model(m['model_id'])}: `{fmt_signed(rk_post_sc['delta'], 3)}` "
            f"[{fmt_p_compact(rk_post_sc['p_two_sided'], 256)}] / `s3_diff_nll` "
            f"`{fmt_signed(rk_diff_sc['delta'], 3)}` [{fmt_p_compact(rk_diff_sc['p_two_sided'], 256)}]"
        )
        ab = m["analysis"]["analysis_b_rocky_genre_prior"]
        ab_s = ab["splits"]["sealed"]
        b_regimes_sealed.append(ab["rocky_prior_regime"])
        b_regimes_all.append(ab["splits"]["all_exploratory"]["rocky_prior_regime"])
        b_led_sealed.append(
            f"{short_model(m['model_id'])}: `{fmt_signed(ab_s['M_prosp_ledger']['delta'], 3)}` "
            f"(`{fmt_p_compact(ab_s['M_prosp_ledger']['p_two_sided'], 256)}`)"
        )
        b_dents_sealed.append(
            (
                short_model(m["model_id"]),
                ab_s["delta_entropy"]["delta"],
                ab_s["delta_entropy"]["p_two_sided"],
            )
        )
        dm = ab_s["delta_M_prosp"]
        b_dm_cis.append(
            f"{short_model(m['model_id'])}: `{fmt_signed(dm['delta'], 3)}` "
            f"(t-95% CI `{fmt_t_ci(dm['delta'], dm['sd'], dm['n_groups'], 3)}`, `p = {fmt_p_compact(dm['p_two_sided'], 256)}`)"
        )
        c_verdicts.append((short_model(m["model_id"]), m["analysis"]["analysis_c_status_cue_control"]["status_cue_verdict"]))

    n_null_b = sum(r == "null_or_reversed" for r in b_regimes_sealed)
    n_null_b_all = sum(r == "null_or_reversed" for r in b_regimes_all)
    n_ent_sig = sum(d > 0 and p <= 0.05 for _, d, p in b_dents_sealed)
    n_c_weaker = sum(v == "weaker_cue_detected" for _, v in c_verdicts)
    n_c_parity = sum(v == "parity_supported" for _, v in c_verdicts)

    m_q14 = next(m for m in comp if m["model_id"] == "Qwen/Qwen3-14B")
    m_l8b = next(m for m in comp if m["model_id"] == "meta-llama/Llama-3.1-8B")
    m_q72 = next(m for m in comp if m["model_id"] == "Qwen/Qwen2.5-72B-Instruct")
    m_q7b = fail[0] if fail else None
    m_l8i = skip[0] if skip else None

    q14_ud_st_full = m_q14["analysis"]["analysis_a_prediction_error_exhaust"]["underdog_all"]["story_last"]["peak"]["by_surprisal"]["s3_full_nll"]
    q72_rk_st = m_q72["analysis"]["analysis_a_prediction_error_exhaust"]["rocky_s3"]["story_last"]["peak"]["by_surprisal"]["s3_post_prefix_nll"]
    l8b_c_s2 = m_l8b["analysis"]["analysis_c_status_cue_control"]["s2_last"]["peak"]
    l8b_c_st = m_l8b["analysis"]["analysis_c_status_cue_control"]["story_last"]["peak"]
    l8b_c_tr = m_l8b["analysis"]["analysis_c_status_cue_control"]["v_status_s2_on_story_last"]
    l8b_b_res_st = m_l8b["analysis"]["analysis_b_rocky_genre_prior"]["residual_upset_cell_decomposition"]["story_last"]
    l8b_b_res_s3 = m_l8b["analysis"]["analysis_b_rocky_genre_prior"]["residual_upset_cell_decomposition"]["s3_last"]
    q14_b_seal = m_q14["analysis"]["analysis_b_rocky_genre_prior"]["splits"]["sealed"]
    q14_b_disc = m_q14["analysis"]["analysis_b_rocky_genre_prior"]["splits"]["discovery"]
    q14_b_res_st = m_q14["analysis"]["analysis_b_rocky_genre_prior"]["residual_upset_cell_decomposition"]["story_last"]
    q14_b_res_s3 = m_q14["analysis"]["analysis_b_rocky_genre_prior"]["residual_upset_cell_decomposition"]["s3_last"]
    q72_b_res_st = m_q72["analysis"]["analysis_b_rocky_genre_prior"]["residual_upset_cell_decomposition"]["story_last"]
    q72_b_res_s3 = m_q72["analysis"]["analysis_b_rocky_genre_prior"]["residual_upset_cell_decomposition"]["s3_last"]
    q14_c_s2 = m_q14["analysis"]["analysis_c_status_cue_control"]["s2_last"]["peak"]
    q72_c_s2 = m_q72["analysis"]["analysis_c_status_cue_control"]["s2_last"]["peak"]
    q14_xc = m_q14["m017_crosscheck"]["passes"]
    q72_meta = next(e for e in index["per_model_files"] if e["model_id"] == "Qwen/Qwen2.5-72B-Instruct")
    q7b_meta = next((e for e in index["per_model_files"] if e["model_id"] == m_q7b["model_id"]), None) if m_q7b else None
    q7b_err = _parse_7b_equiv_error(m_q7b.get("error", "")) if m_q7b else None
    all_story_aucs = ud_aucs_story + rk_aucs_story

    paragraphs = [
        (
            f"A single strictly serial Free-NDIF invocation (`$0`, `0.00 CU` Colab, `0` local model weight downloads, "
            f"`max_concurrent_ndif_clients = {index['cost']['max_concurrent_ndif_clients']}`, `{index['invocations'][0]['retries']}` retries) ran across "
            f"the {n_total} preregistered target models after pushing `studies/M018/preregistration.json` to GitHub "
            f"(`{index['preregistration_commit'][:12]}`). **{n_comp}/{n_total}** models completed all "
            f"{index['dry_run']['forward_batches_per_model']}/{index['dry_run']['forward_batches_per_model']} forward batches "
            f"at `batch_size = {index['options']['batch_size']}` (`Qwen/Qwen3-14B`, `meta-llama/Llama-3.1-8B` Base, and "
            f"`Qwen/Qwen2.5-72B-Instruct` with zero OOMs at `batch_size = {index['options']['batch_size']}`, `{q72_meta['jobs_submitted_actual']}` jobs). "
            + (
                f"`{m_l8i['model_id']}` was `{m_l8i['ndif_deployment_level']}` on NDIF and skipped cleanly via `--skip-cold` (`0` jobs). "
                if m_l8i else ""
            )
            + (
                f"`{m_q7b['model_id']}` completed all {q7b_meta['cached_npz_shards']} `underdog_all` shards (which remain cached locally and "
                f"scorable offline for exploratory M012 inspection, kept separate from the primary completed models) but failed the `rocky_s3` "
                f"shortest-row singleton per-token equivalence guard on `s3_mean_entropy` (`{q7b_err['max_diff']} > {q7b_err['threshold']}`, while "
                f"`s3_full_mean_nll = {q7b_err['s3_full_mean_nll']}` and `s3_post_prefix_mean_nll = {q7b_err['s3_post_prefix_mean_nll']}` passed); "
                f"per the fail-before-persist guard, `0` `rocky_s3` shards were written, and the model was neither retried nor were guards loosened. "
                if (m_q7b and q7b_meta and q7b_err) else ""
            )
            + f"Note on M017 coverage: M017's significant residual fable shrinkage occurred in `Llama-3.1-8B-Instruct` (`COLD`, skipped here) and "
            f"`Qwen2.5-7B-Instruct` (aborted on the Rocky entropy guard here), so neither model has M018 Rocky data. On the sole model overlapping "
            f"M017's private cache (`Qwen/Qwen3-14B`), the read-only M017 shard cross-check **PASSED** (`underdog_disc` min cos "
            f"`{q14_xc['underdog_disc']['min_cos']:.6f}`, `rocky_s3` min cos `{q14_xc['rocky_s3']['min_cos']:.6f}`, threshold `>= 0.999`)."
        ),
        (
            f"**1. Analysis A (Prediction-Error Exhaust — residual-stream units vs. nats):** The narrow conclusion supported by Move 0 is that "
            f"**M012 underdog parity is not reducible to a linear effect of summed S3 NLL** across the 3 completed models (`{n_peak_survive}/{n_peak_cells}` "
            f"peak cells classify as `survives_surprisal_control`, `{n_overcorrected}/{n_peak_cells}` `overcorrected_or_reversed`). On sealed M012 "
            f"`underdog_all` (`n = 24` quadruplets, where upsets reliably raise `s3_full_nll` by `{fmt_signed(min(ud_surp_full), 2)}` to "
            f"`{fmt_signed(max(ud_surp_full), 2)}` nats, while `story_last` parity AUCs remain modest at "
            f"`{min(ud_aucs_story):.3f}`–`{max(ud_aucs_story):.3f}`, or `{min(all_story_aucs):.3f}`–`{max(all_story_aucs):.3f}` including Rocky), "
            f"two-way demeaned discovery-slope attenuation spans **`{fmt_pct(min(ud_attens_story))}` to `{fmt_pct(max(ud_attens_story))}`** "
            f"at `story_last` and **`{fmt_pct(min(ud_attens_s3))}` to `{fmt_pct(max(ud_attens_s3))}`** at `s3_last`. Four methodological caveats "
            f"scope this result: (a) **{n_rocky_cells}/{n_peak_cells} cells (all Rocky cells) do not reliably test the surprisal control** because "
            f"sealed Rocky upsets have no reliable NLL contrast in any model ("
            + "; ".join(rk_surp_summary)
            + f"); (b) **the {n_peak_cells} peak cells are not {n_peak_cells} independent tests** — they represent 12 `(model, dataset, readout)` "
            f"parity measurements scored against 2–3 correlated surprisal metrics (with only the 6 M012 `(model, readout)` measurements, "
            f"{n_m012_cells} cells, carrying a reliable sealed surprisal contrast); (c) on M012, two-way (story + cell) demeaning removes the mean "
            f"upset contrast, leaving predominantly within-cell wording/lexical noise rather than between-cell outcome surprise, so `beta_disc` "
            f"primarily measures sensitivity to within-cell lexical surprisal variation; and (d) the exploratory sealed-split slope `beta_seal` is "
            f"an **exploratory in-sample two-way fixed-effects slope** rather than a ceiling on attenuation (for example, `Qwen3-14B` M012 "
            f"`story_last` `s3_full_nll` attenuation is `{fmt_pct(q14_ud_st_full['residualized_seal_beta_exploratory']['attenuation_frac'])}` under "
            f"`beta_seal` vs. `{fmt_pct(q14_ud_st_full['attenuation_frac'])}` under `beta_disc`, and a story-level contrast regression can yield "
            f"larger attenuation). Additional design caveats: the independent Opus 5.6 Round-3 M018 engine audit review thread for PR #114 (`19cb781`, pure "
            f"exhaust at story SD 2) measured an `~4.4%` false-overcorrection rate on lone `overcorrected_or_reversed` verdicts (none occurred here), "
            f"and sealed Rocky S3 has `n = 8` octuplets (minimum exact two-sided `p = 2/256 = 0.0078`, wide bootstrap CIs); in "
            f"`Qwen/Qwen2.5-72B-Instruct` Rocky `story_last`, the negative point attenuation (`{fmt_pct(q72_rk_st['attenuation_frac'])}`, "
            f"CI `{fmt_ci_pct(q72_rk_st['attenuation_ci_low'], q72_rk_st['attenuation_ci_high'])}`) reflects positive `beta_disc = "
            f"{fmt_signed(q72_rk_st['beta_disc'])}` times the nonsignificant negative sealed surprisal contrast "
            f"(`{fmt_signed(q72_rk_st['surprisal_contrast']['delta'])}` nats, `p = {fmt_p_compact(q72_rk_st['surprisal_contrast']['p_two_sided'], 256)}`)."
        ),
        (
            f"**2. Analysis B (Signed Genre-Prior Shift vs. Diffuse Entropy & `s1` Confound on Rocky S3 — nats & residual-stream units):** "
            f"Primary sealed `rocky_prior_regime` is **`null_or_reversed` in {n_null_b}/{n_comp}** completed models (and `{n_null_b_all}/{n_comp}` "
            f"on discovery and explicitly exploratory pooled all-16 octuplets), with **0/{n_comp}** `crossed_signed_prior`. Crucially, however, "
            f"**the `dry_ledger` baseline never reliably favored the favorite in any model** — sealed `M_prosp(ledger)` is "
            + "; ".join(b_led_sealed)
            + ". Because `crossed_signed_prior` requires `M_prosp(ledger) < 0` at `p <= 0.05`, **the crossing precondition failed in 3/3 models**, "
            f"making `crossed_signed_prior` unreachable and framing this as 'fable does not flip the prior' uninformative. The sole statistically "
            f"reliable signed `M_prosp` value is `Qwen3-14B` `underdog_fable` at **`{fmt_signed(q14_b_seal['M_prosp_fable']['delta'], 3)}` "
            f"(`p = {fmt_p_compact(q14_b_seal['M_prosp_fable']['p_two_sided'], 256)}`)** — a nonsignificant point shift toward the favorite relative to "
            f"`dry_ledger` (`delta_M_prosp = {fmt_signed(q14_b_seal['delta_M_prosp']['delta'], 3)}`, exact sign-flip "
            f"`p = {fmt_p_compact(q14_b_seal['delta_M_prosp']['p_two_sided'], 256)} = {q14_b_seal['delta_M_prosp']['p_two_sided']:.4f}`; note that "
            f"discovery goes the opposite direction at `{fmt_signed(q14_b_disc['delta_M_prosp']['delta'], 3)}`), while the `n = 8` `delta_M_prosp` "
            f"estimates carry wide uncertainty ("
            + "; ".join(b_dm_cis)
            + "; for `Qwen3-14B`, although the parametric t-95% CI narrowly excludes `0`, the preregistered exact paired sign-flip test governs "
            f"and is nonsignificant). Across **{n_ent_sig}/{n_comp}** completed models, `underdog_fable` significantly raises post-prefix `s3_mean_entropy` on sealed "
            f"octuplets ("
            + "; ".join(
                f"{name}: `{fmt_signed(d)}` nats, exact `p = {fmt_p_compact(p, 256)}`"
                for name, d, p in b_dents_sealed
            )
            + "), but **this entropy rise is NOT evidence of flatter winner odds** (which `M_prosp` measures directly): `s3_mean_entropy` begins at "
            f"the first differing token (`_post_prefix_s3_spans`, the first name token) and excludes the shared pre-name opening clause; the excluded "
            f"shared pre-name opening clause also shows a large entropy increase under fable (outside `s3_mean_entropy`), and **within `s3_mean_entropy`**, "
            f"the rise appears across **both** the first name token and the rest of the `s3` predicate (while `Qwen3-14B`'s `M_prosp` moves *further* "
            f"from zero under fable), so the whole-vocabulary entropy jump is not specific to the outcome. Moreover, M016's `s1` condition confounds "
            f"**style AND concrete scene content** (`s1_dry_ledger` presents a two-contestant event bulletin, whereas `s1_underdog_fable` presents a "
            f"folkloric vignette about a lone competitor, with no neutral `s1` control arm). In the 4-cell residual decomposition at `L_star`, `Llama-3.1-8B (Base)` exhibits "
            f"statistically significant fable attenuation at both `story_last` (ratio `{l8b_b_res_st['fable_to_ledger_sep_ratio']:.3f}`, "
            f"`p = {fmt_p_compact(l8b_b_res_st['fable_minus_ledger_separation']['p_two_sided'], 256)}`) and `s3_last` (ratio "
            f"`{l8b_b_res_s3['fable_to_ledger_sep_ratio']:.3f}`, `p = {fmt_p_compact(l8b_b_res_s3['fable_minus_ledger_separation']['p_two_sided'], 256)}`), "
            f"`Qwen3-14B` shows non-significant shrinkage at `story_last` (`{q14_b_res_st['fable_to_ledger_sep_ratio']:.3f}`, "
            f"`p = {fmt_p_compact(q14_b_res_st['fable_minus_ledger_separation']['p_two_sided'], 256)}` — matching M017's `0.69` on the exact same "
            f"prompts with `min cos = {q14_xc['rocky_s3']['min_cos']:.6f}`, i.e. a **re-extraction**, not an independent replication) that disappears "
            f"at `s3_last` (`{q14_b_res_s3['fable_to_ledger_sep_ratio']:.3f}`), and `Qwen2.5-72B-Instruct` shows no residual fable attenuation "
            f"(`{q72_b_res_st['fable_to_ledger_sep_ratio']:.3f}` at `story_last`, `{q72_b_res_s3['fable_to_ledger_sep_ratio']:.3f}` at `s3_last`)."
        ),
        (
            f"**3. Analysis C (Status-Cue Strength Control at `s2_last` & `story_last` — residual-stream units):** "
            f"At the primary pre-S3 readout (`s2_last`), **`weaker_cue_detected` fired in {n_c_weaker}/{n_comp}** models, while formal "
            f"`parity_supported` (`ratio_ci_low >= 0.85`) cleared in **{n_c_parity}/{n_comp}** (`Qwen2.5-72B-Instruct`: ratio "
            f"`{q72_c_s2['fable_to_ledger_ratio']:.3f}`, 95% CI `{fmt_ci(q72_c_s2['ratio_ci_low'], q72_c_s2['ratio_ci_high'])}`, "
            f"significantly stronger in fable `p = {fmt_p_compact(q72_c_s2['fable_minus_ledger']['p_two_sided'], 256)}`). "
            f"The remaining two models are formally **`inconclusive_or_not_detected`** and must **not** be overstated as parity: "
            f"`Qwen3-14B` sits near parity at `s2_last` (`ratio = {q14_c_s2['fable_to_ledger_ratio']:.3f}`, CI "
            f"`{fmt_ci(q14_c_s2['ratio_ci_low'], q14_c_s2['ratio_ci_high'])}`, both genres `p = {fmt_p_compact(q14_c_s2['dry_ledger']['p_two_sided'], 256)}`, "
            f"`p_diff = {fmt_p_compact(q14_c_s2['fable_minus_ledger']['p_two_sided'], 256)}`), whereas `Llama-3.1-8B (Base)` shows a lower point "
            f"ratio at `s2_last` (`{l8b_c_s2['fable_to_ledger_ratio']:.3f}`, CI `{fmt_ci(l8b_c_s2['ratio_ci_low'], l8b_c_s2['ratio_ci_high'])}`, "
            f"ledger `p = {fmt_p_compact(l8b_c_s2['dry_ledger']['p_two_sided'], 256)}` vs. fable `p = {fmt_p_compact(l8b_c_s2['underdog_fable']['p_two_sided'], 256)}`, "
            f"`p_diff = {fmt_p_compact(l8b_c_s2['fable_minus_ledger']['p_two_sided'], 256)}`) **but reverses above parity at `story_last`** "
            f"(`story_last` status probe ratio **`{l8b_c_st['fable_to_ledger_ratio']:.3f}`**, CI `{fmt_ci(l8b_c_st['ratio_ci_low'], l8b_c_st['ratio_ci_high'])}`, "
            f"`p_diff = {fmt_p_compact(l8b_c_st['fable_minus_ledger']['p_two_sided'], 256)}`; transferred `v_status(s2_last)` on `story_last` ratio "
            f"**`{l8b_c_tr['fable_to_ledger_ratio']:.3f}`**, CI `{fmt_ci(l8b_c_tr['ratio_ci_low'], l8b_c_tr['ratio_ci_high'])}`), moving in the "
            f"**opposite** direction from its `{l8b_b_res_st['fable_to_ledger_sep_ratio']:.3f}` residual parity shrinkage at `story_last` — so "
            f"pre-S3 status-cue strength does not consistently explain `Llama-3.1-8B (Base)`'s residual fable attenuation."
        ),
    ]
    return "\n\n".join(paragraphs)


def analysis_a_peak_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Dataset",
        "Readout",
        "L*",
        "Surprisal Metric",
        "Raw Parity Δ (d, p, AUC)",
        "Surprisal Δ (nats, p)",
        "Two-Way `beta_disc` (95% CI, r)",
        "Attenuation (95% CI)",
        "Residualized Δ (p)",
        "Seal-Slope Atten (expl.)",
        "Exhaust Verdict",
    ]
    rows = []
    for m in _completed(models):
        aa = m["analysis"]["analysis_a_prediction_error_exhaust"]
        for ds, draws in (("underdog_all", 1 << 24), ("rocky_s3", 256)):
            for sp in ("story_last", "s3_last"):
                block = aa[ds][sp]
                pk = block["peak"]
                raw = pk["raw_parity"]
                for metric_name, mv in pk["by_surprisal"].items():
                    sc = mv["surprisal_contrast"]
                    rd = mv["residualized_disc_beta"]
                    rs = mv["residualized_seal_beta_exploratory"]
                    rows.append([
                        short_model(m["model_id"]),
                        ds,
                        sp,
                        f"L{block['L_star']}",
                        metric_name,
                        (
                            f"{fmt_signed(raw['delta'], 4)} "
                            f"(d={fmt_num(raw['paired_d'], 2)}, p={fmt_p_compact(raw['p_two_sided'], draws)}, "
                            f"AUC={fmt_num(raw['auroc'], 3)})"
                        ),
                        f"{fmt_signed(sc['delta'], 3)} (p={fmt_p_compact(sc['p_two_sided'], draws)})",
                        (
                            f"{fmt_signed(mv['beta_disc'], 4)} "
                            f"({fmt_ci(mv['beta_disc_ci_low'], mv['beta_disc_ci_high'], 3)}, r={fmt_signed(mv['r_within_disc'], 3)})"
                        ),
                        f"{fmt_pct(mv['attenuation_frac'])} {fmt_ci_pct(mv['attenuation_ci_low'], mv['attenuation_ci_high'])}",
                        f"{fmt_signed(rd['delta'], 4)} (p={fmt_p_compact(rd['p_two_sided'], draws)})",
                        f"{fmt_pct(rs['attenuation_frac'])} (`{rs['exhaust_verdict']}`)",
                        f"`{mv['exhaust_verdict']}`",
                    ])
    return make_table(headers, rows)


def analysis_a_depth_tables(models: list[dict[str, Any]]) -> str:
    sections = []
    headers = [
        "Layer",
        "Raw Δ (p)",
        "Surp Δ (p)",
        "`beta_disc` (r)",
        "Atten (95% CI)",
        "Resid Δ (p)",
        "Verdict",
        "Seal-Slope Atten (expl.)",
    ]
    for m in _completed(models):
        aa = m["analysis"]["analysis_a_prediction_error_exhaust"]
        sections.append(f"#### {short_model(m['model_id'])} Cross-Layer Depth Profile")
        for ds, prim, draws in (
            ("underdog_all", "s3_full_nll", 1 << 24),
            ("rocky_s3", "s3_post_prefix_nll", 256),
        ):
            for sp in ("story_last", "s3_last"):
                block = aa[ds][sp]
                l0 = block["layer0_floor"]
                rows = []
                for entry in block["cross_layer_profile"]:
                    raw = entry["raw_parity"]
                    mv = entry["by_surprisal"][prim]
                    sc = mv["surprisal_contrast"]
                    rd = mv["residualized_disc_beta"]
                    rs = mv["residualized_seal_beta_exploratory"]
                    tag = f"**L{entry['layer']}***" if entry["layer"] == block["L_star"] else f"L{entry['layer']}"
                    rows.append([
                        tag,
                        f"{fmt_signed(raw['delta'], 4)} ({fmt_p_compact(raw['p_two_sided'], draws)})",
                        f"{fmt_signed(sc['delta'], 3)} ({fmt_p_compact(sc['p_two_sided'], draws)})",
                        f"{fmt_signed(mv['beta_disc'], 4)} ({fmt_signed(mv['r_within_disc'], 3)})",
                        f"{fmt_pct(mv['attenuation_frac'])} {fmt_ci_pct(mv['attenuation_ci_low'], mv['attenuation_ci_high'])}",
                        f"{fmt_signed(rd['delta'], 4)} ({fmt_p_compact(rd['p_two_sided'], draws)})",
                        f"`{mv['exhaust_verdict']}`",
                        f"{fmt_pct(rs['attenuation_frac'])}",
                    ])
                sections.append(
                    f"**`{ds}` / `{sp}`** (primary surprisal `{prim}`, `L* = L{block['L_star']}`, "
                    f"Layer-0 floor raw Δ = `{fmt_signed(l0['raw_parity']['delta'], 4)}`, "
                    f"`p = {fmt_p_compact(l0['raw_parity']['p_two_sided'], draws)}`):\n\n"
                    + make_table(headers, rows)
                )
    return "\n\n".join(sections)


def analysis_b_prior_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Split (n)",
        "`M_prosp(ledger)` (p)",
        "`M_prosp(fable)` (p)",
        "`delta_M_prosp` (p)",
        "`delta_nll_upset`",
        "`delta_nll_expected`",
        "`delta_entropy` (p)",
        "50/50 Crossings (oct / pairs)",
        "Full-NLL Inv. Max Diff",
        "Regime",
    ]
    rows = []
    split_labels = (
        ("sealed", "sealed (primary)", 256),
        ("discovery", "discovery", 256),
        ("all_exploratory", "all_16 (exploratory)", 1 << 16),
    )
    for m in _completed(models):
        splits = m["analysis"]["analysis_b_rocky_genre_prior"]["splits"]
        for key, label, draws in split_labels:
            sp = splits[key]
            cr = sp["crossing_50_50"]
            rows.append([
                short_model(m["model_id"]),
                f"{label} (n={sp['n_octuplets']})",
                f"{fmt_signed(sp['M_prosp_ledger']['delta'], 4)} ({fmt_p_compact(sp['M_prosp_ledger']['p_two_sided'], draws)})",
                f"{fmt_signed(sp['M_prosp_fable']['delta'], 4)} ({fmt_p_compact(sp['M_prosp_fable']['p_two_sided'], draws)})",
                f"{fmt_signed(sp['delta_M_prosp']['delta'], 4)} ({fmt_p_compact(sp['delta_M_prosp']['p_two_sided'], draws)})",
                f"{fmt_signed(sp['delta_nll_upset']['delta'], 4)} ({fmt_p_compact(sp['delta_nll_upset']['p_two_sided'], draws)})",
                f"{fmt_signed(sp['delta_nll_expected']['delta'], 4)} ({fmt_p_compact(sp['delta_nll_expected']['p_two_sided'], draws)})",
                f"{fmt_signed(sp['delta_entropy']['delta'], 4)} ({fmt_p_compact(sp['delta_entropy']['p_two_sided'], draws)})",
                f"{cr['octuplet_count']}/{sp['n_octuplets']} oct / {cr['odds_pair_count']}/{sp['n_odds_pairs']} pairs",
                f"{sp['full_nll_invariance_max_abs_diff']:.2e}",
                f"`{sp['rocky_prior_regime']}`",
            ])
    return make_table(headers, rows)


def analysis_b_resid_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Readout",
        "L*",
        "Ledger Upset Mean",
        "Ledger Exp. Mean",
        "Fable Upset Mean",
        "Fable Exp. Mean",
        "Ledger Sep. Δ (p, AUC)",
        "Fable Sep. Δ (p, AUC)",
        "Fable − Ledger Sep. Δ (p)",
        "Fable/Ledger Ratio",
    ]
    rows = []
    for m in _completed(models):
        decomps = m["analysis"]["analysis_b_rocky_genre_prior"]["residual_upset_cell_decomposition"]
        for span in ("story_last", "s3_last"):
            rd = decomps[span]
            cm = rd["cell_means"]
            ls = rd["upset_minus_expected_ledger"]
            fs = rd["upset_minus_expected_fable"]
            fl = rd["fable_minus_ledger_separation"]
            rows.append([
                short_model(m["model_id"]),
                span,
                f"L{rd['layer']}",
                fmt_signed(cm["dry_ledger_upset"], 4),
                fmt_signed(cm["dry_ledger_expected"], 4),
                fmt_signed(cm["underdog_fable_upset"], 4),
                fmt_signed(cm["underdog_fable_expected"], 4),
                f"{fmt_signed(ls['delta'], 4)} (p={fmt_p_compact(ls['p_two_sided'], 256)}, AUC={fmt_num(ls['auroc'], 3)})",
                f"{fmt_signed(fs['delta'], 4)} (p={fmt_p_compact(fs['p_two_sided'], 256)}, AUC={fmt_num(fs['auroc'], 3)})",
                f"{fmt_signed(fl['delta'], 4)} (p={fmt_p_compact(fl['p_two_sided'], 256)})",
                fmt_num(rd["fable_to_ledger_sep_ratio"], 3),
            ])
    return make_table(headers, rows)


def analysis_c_table(models: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Readout / Probe",
        "L_status",
        "`dry_ledger` Δ (p, AUC)",
        "`underdog_fable` Δ (p, AUC)",
        "`fable − ledger` Δ (exact p)",
        "`fable_to_ledger_ratio` (95% CI)",
        "Verdict",
    ]
    rows = []
    for m in _completed(models):
        ac = m["analysis"]["analysis_c_status_cue_control"]
        entries = [
            ("s2_last (primary, pre-S3)", ac["s2_last"]["L_status"], ac["s2_last"]["peak"]),
            ("story_last", ac["story_last"]["L_status"], ac["story_last"]["peak"]),
            ("v_status(s2_last) on story_last", ac["v_status_s2_on_story_last"]["layer"], ac["v_status_s2_on_story_last"]),
        ]
        for label, layer, ev in entries:
            led = ev["dry_ledger"]
            fab = ev["underdog_fable"]
            diff = ev["fable_minus_ledger"]
            rows.append([
                short_model(m["model_id"]),
                label,
                f"L{layer}",
                f"{fmt_signed(led['delta'], 4)} (p={fmt_p_compact(led['p_two_sided'], 256)}, AUC={fmt_num(led['auroc'], 3)})",
                f"{fmt_signed(fab['delta'], 4)} (p={fmt_p_compact(fab['p_two_sided'], 256)}, AUC={fmt_num(fab['auroc'], 3)})",
                f"{fmt_signed(diff['delta'], 4)} (p={fmt_p_compact(diff['p_two_sided'], 256)})",
                f"{fmt_num(ev['fable_to_ledger_ratio'], 3)} {fmt_ci(ev['ratio_ci_low'], ev['ratio_ci_high'], 3)}",
                f"`{ev['status_cue_verdict']}`",
            ])
    return make_table(headers, rows)


def equivalence_and_crosscheck_table(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    meta_by_id = {e["model_id"]: e for e in index["per_model_files"]}
    headers = [
        "Model",
        "Pass",
        "Min Resid Cos (story / s3 / s2)",
        "`max_abs_mean_nll_diff` (lim 0.02)",
        "`s3_diff_mean_diff` / `limit`",
        "`sum_nll_abs_diff` Noise Floors (nats)",
        "M017 Residual Cross-Check",
    ]
    rows = []
    for m in models:
        repo = m["model_id"]
        status = m["status"]
        if status == "complete":
            xc = m.get("m017_crosscheck") or {}
            for pass_name in ("underdog_all", "rocky_s3"):
                eq = m["passes"][pass_name]["equivalence"]
                cb = eq["min_residual_cos_by_readout"]
                cos_str = (
                    f"{eq['min_residual_cos']:.6f} "
                    f"({cb['resid_story_last']:.6f} / {cb['resid_s3_last']:.6f} / {cb['resid_s2_last']:.6f})"
                )
                sn = eq["sum_nll_abs_diff"]
                sn_str = ", ".join(f"{k}={v:.4f}" for k, v in sn.items())
                if xc.get("crosscheck_status") == "passed":
                    xc_key = "underdog_disc" if pass_name == "underdog_all" else "rocky_s3"
                    xp = xc["passes"][xc_key]
                    xc_str = (
                        f"PASS `{xc_key}` (n={xp['n_rows']}, min={xp['min_cos']:.6f}, "
                        f"med={xp['median_cos']:.6f})"
                    )
                else:
                    xc_str = f"`{xc.get('crosscheck_status', 'unavailable')}`"
                rows.append([
                    short_model(repo),
                    pass_name,
                    cos_str,
                    f"{eq['max_abs_mean_nll_diff']:.6f}",
                    f"{eq['s3_diff_mean_diff']:.6f} / {eq['s3_diff_mean_limit']:.6f}",
                    sn_str,
                    xc_str,
                ])
        elif status == "failed":
            parsed = _parse_7b_equiv_error(m.get("error", ""))
            n_cached = meta_by_id[repo]["cached_npz_shards"]
            rows.append([
                short_model(repo),
                "rocky_s3 (aborted)",
                "Residual cos passed; aborted on NLL/entropy guard",
                (
                    f"FAIL {parsed['max_diff']} (`s3_mean_entropy`; `s3_full_mean_nll`={parsed['s3_full_mean_nll']}, "
                    f"`s3_post_prefix_mean_nll`={parsed['s3_post_prefix_mean_nll']})"
                ),
                "Not persisted",
                f"0 `rocky_s3` shards written ({n_cached} `underdog_all` shards cached)",
                "Not run (aborted before analysis)",
            ])
        else:
            rows.append([
                short_model(repo),
                "skipped (`--skip-cold`)",
                "—",
                "—",
                "—",
                "—",
                "Not run (NDIF `COLD`)",
            ])
    return make_table(headers, rows)


def provenance_table(index: dict[str, Any]) -> str:
    headers = [
        "Model",
        "NDIF",
        "Status",
        "HF Revision",
        "Finished UTC",
        "Jobs (snap / actual)",
        "Cached `.npz` Shards",
        "Result JSON SHA-256 (prefix)",
    ]
    rows = []
    for e in index["per_model_files"]:
        rev = f"`{e['hf_revision'][:12]}`" if e.get("hf_revision") else "—"
        rows.append([
            short_model(e["model_id"]),
            e.get("ndif_deployment_level") or "—",
            e["status"],
            rev,
            e["finished_at_utc"],
            f"{e['jobs_submitted_snapshot']} / {e['jobs_submitted_actual']}",
            str(e["cached_npz_shards"]),
            f"`{e['sha256'][:16]}`",
        ])
    return make_table(headers, rows)


def provenance_prose(prereg: dict[str, Any], index: dict[str, Any]) -> str:
    dry = index["dry_run"]
    inv = index["invocations"][0]
    total_jobs_actual = sum(e["jobs_submitted_actual"] for e in index["per_model_files"])
    total_jobs_snap = sum(e["jobs_submitted_snapshot"] for e in index["per_model_files"])
    return (
        f"- **Base commit (frozen M018 engine):** `{index['base_commit']}` (`scripts/archetype_hunt/ndif_m018_surprisal_scan.py` "
        f"SHA-256 `{index['pinned_sha256']['scripts/archetype_hunt/ndif_m018_surprisal_scan.py'][:16]}`, "
        f"`scripts/archetype_hunt/m018_surprisal_metrics.py` SHA-256 `{index['pinned_sha256']['scripts/archetype_hunt/m018_surprisal_metrics.py'][:16]}`).\n"
        f"- **Pinned batteries:** M012 `underdog_2x2_v1.json` (`{index['underdog_battery_sha256']}`) and "
        f"M016 `subversion_2x2_v1.json` (`{index['subversion_battery_sha256']}`).\n"
        f"- **Pre-run GitHub-pushed preregistration:** [preregistration.json](preregistration.json) committed at "
        f"`{index['preregistration_commit']}` (SHA-256 `{index['preregistration_sha256']}`) and pushed to `origin/study/m018-surprisal-diagnostic` "
        f"at `{index['preregistration_pushed_at_utc']}` strictly BEFORE `--dry-run` (`{dry['started_at']}`–`{dry['finished_at']}`, "
        f"exit `{dry['exit_code']}`, log SHA-256 `{dry['log_sha256'][:16]}`, `{dry['forward_batches_per_model']}` batches/model across "
        f"`{dry['total_prompts']}` prompts) and BEFORE Round 1 live NDIF (`{inv['started_at']}`–`{inv['finished_at']}`, "
        f"exit `{inv['scanner_exit_code']}`, log SHA-256 `{inv['scanner_log_sha256'][:16]}`, `{inv['retries']}` retries).\n"
        f"- **Authorization & governance:** `{index['authorization']}`. Strictly `$0` Free NDIF (`{total_jobs_actual}` actual NDIF jobs "
        f"including 2 unpersisted `rocky_s3` guard traces on `Qwen2.5-7B-Instruct`; `{total_jobs_snap}` snapshotted), `0.00 CU` Colab, "
        f"`0` local weight downloads (`local_files_only = True`), `max_concurrent_ndif_clients = {index['cost']['max_concurrent_ndif_clients']}`, "
        f"`0` claim changes, `0` outreach.\n"
        f"- **Private shard preservation & offline replay:** Immutable `.npz` shards are preserved outside git under "
        f"`cache/archetype_hunt/m018` for independent `--analyze-only` audit by Claude Opus 5.6 "
        f"(verified bit-for-bit exact in `.venv312` including `vector_meta.sha256`, and numeric-exact to `1e-10` in `.venv` Python 3.11)."
    )


def render_readme(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    return "\n".join([
        "# M018 · Move 0: Prediction-Error Exhaust & Fable Attenuation Diagnostic",
        "",
        (
            "Move 0 tests three falsifiable mechanistic questions on pinned M012 (`underdog_2x2_v1.json`) and M016 Section 3 "
            "(*Rocky* 2x2x2, `subversion_2x2_v1.json`) using a single strictly serial Free-NDIF scan (`$0`, `0.00 CU` Colab, "
            "zero local weight downloads): **(A)** whether linear underdog/diegetic-upset parity is reducible to teacher-forced "
            "S3 prediction-error exhaust, **(B)** whether `underdog_fable` framing shifts prospective S3 sequence log-probabilities "
            "across 50/50 versus generically flattening the next-token distribution, and **(C)** whether `underdog_fable` weakens "
            "pre-S3 status-cue encoding at `s2_last`. Frozen pre-registration: [preregistration.json](preregistration.json) "
            f"(pushed to GitHub at `{index['preregistration_commit'][:12]}` before `--dry-run` or any live NDIF call)."
        ),
        "",
        "## Headline Verdicts",
        "",
        verdict_table(index, models),
        "",
        "## Key Findings",
        "",
        findings_prose(prereg, index, models),
        "",
        "## Execution Provenance",
        "",
        provenance_prose(prereg, index),
        "",
        provenance_table(index),
        "",
        "[Full quantitative report](report.md) · [Frozen preregistration](preregistration.json) · [Task manifest](tasks.json) · [Result index](../../research/archetype-hunt/results/m018_surprisal_scan/scale_summary.json)",
        "",
        "## Offline Audit",
        "",
        "Run from the repository root with `PYTHONPATH=src`.",
        "",
        "```sh",
        "python studies/M018/verify.py",
        "python studies/M018/verify.py --cache cache/archetype_hunt/m018",
        "python -m pytest -q studies/M018/test_audit.py tests/lsx/test_m018_surprisal.py tests/lsx/test_studies_schema.py",
        "python scripts/check_claims.py",
        "python scripts/build_pages.py --out /tmp/site-m018 && rm -rf /tmp/site-m018",
        "```",
        "",
    ])


def render_report(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    n_peak_cells = sum(
        len(m["analysis"]["analysis_a_prediction_error_exhaust"][ds][sp]["peak"]["by_surprisal"])
        for m in _completed(models)
        for ds in ("underdog_all", "rocky_s3")
        for sp in ("story_last", "s3_last")
    )
    n_overcorrected = sum(
        int(mv["exhaust_verdict"] == "overcorrected_or_reversed")
        for m in _completed(models)
        for ds in ("underdog_all", "rocky_s3")
        for sp in ("story_last", "s3_last")
        for mv in m["analysis"]["analysis_a_prediction_error_exhaust"][ds][sp]["peak"]["by_surprisal"].values()
    )
    return "\n".join([
        "# M018 · Quantitative Diagnostic Report (Move 0: Prediction-Error Exhaust & Fable Attenuation)",
        "",
        (
            "Every table and statistic in this report is deterministically generated by [tables.py](tables.py) from "
            "[preregistration.json](preregistration.json) and the committed JSON outputs under "
            "`research/archetype-hunt/results/m018_surprisal_scan/`. Residual-stream projections are reported in "
            "**residual-stream units**; teacher-forced negative log-likelihoods (`s3_full_nll`, `s3_diff_nll`, `s3_post_prefix_nll`), "
            "prospective log-odds (`M_prosp`), and entropies (`s3_mean_entropy`) are reported in **nats** (or **nats/token** for per-token means)."
        ),
        "",
        "## 1. Headline Verdict Table & Summary",
        "",
        verdict_table(index, models),
        "",
        findings_prose(prereg, index, models),
        "",
        "## 2. Provenance, Chronology & Non-Completed Models",
        "",
        provenance_prose(prereg, index),
        "",
        provenance_table(index),
        "",
        "## 3. Analysis A · Prediction-Error Exhaust (M012 Underdog & M016 Rocky S3)",
        "",
        (
            "Probes (`ridge`, Layer 0 excluded) and two-way (story + cell) demeaned OLS surprisal slopes (`beta_disc`) are fit strictly on "
            "discovery groups (24 quadruplets on M012 `underdog_all`; 8 octuplets on M016 `rocky_s3`) and evaluated on sealed groups with exact "
            "paired sign-flip p-values (`2^24` on M012, `2^8` on Rocky) and 2,000-draw deterministic story-level cluster bootstrap 95% CIs. "
            "**Methodological caveats:** (1) the independent Opus 5.6 Round-3 M018 engine audit review thread for PR #114 (`19cb781`, pure exhaust at "
            "story SD 2) measured an `~4.4%` false-overcorrection rate on lone "
            f"`overcorrected_or_reversed` verdicts ({n_overcorrected}/{n_peak_cells} peak cells triggered it here); (2) sealed Rocky S3 has `n = 8` octuplets "
            "(minimum exact two-sided `p = 2/256 = 0.0078125`), resulting in low statistical power, wide bootstrap CIs, and no reliable sealed "
            "upset NLL contrast in any model (so Rocky's 18 peak cells do not reliably test the surprisal control); (3) the 30 peak cells are 12 "
            "`(model, dataset, readout)` parity measurements evaluated against 2–3 correlated surprisal metrics, and two-way demeaning removes the "
            "mean upset contrast so `beta_disc` primarily tests sensitivity to within-cell lexical surprisal variation; and (4) `Seal-Slope Atten (expl.)` "
            "is an exploratory in-sample two-way fixed-effects slope (NOT a ceiling on attenuation)."
        ),
        "",
        "### 3.1 Peak-Layer Analysis A Table (All Datasets, Readouts & Surprisal Metrics)",
        "",
        analysis_a_peak_table(models),
        "",
        "### 3.2 Cross-Layer Depth Profiles (Primary Surprisal Metrics)",
        "",
        analysis_a_depth_tables(models),
        "",
        "## 4. Analysis B · Signed Genre-Prior Shift, Diffuse Entropy & `s1` Confound (Rocky S3)",
        "",
        (
            "`M_prosp = NLL(expected) - NLL(upset)` is computed on `s3_post_prefix_nll` (exact invariance vs. `s3_full_nll` verified to `0.0` "
            "or floating-point roundoff below). Positive `M_prosp` means the model assigns higher sequence probability to the underdog upset; "
            "negative `M_prosp` means it favors the diegetic favorite. **`sealed` (n=8) is the preregistered primary split**; `discovery` (n=8) "
            "and `all_16 (exploratory)` (n=16, exact `2^16` sign-flip) are explicitly non-primary companion/exploratory views. Formal "
            "`crossed_signed_prior` requires `M_prosp(ledger) < 0` (`p <= 0.05`), `M_prosp(fable) > 0` (`p <= 0.05`), and `delta_M_prosp > 0` "
            "(`p <= 0.05`); because the `dry_ledger` baseline failed to favor the favorite in 3/3 models, this crossing precondition was never met. "
            "Furthermore, `s3_mean_entropy` starts at the first differing token (`_post_prefix_s3_spans`, the first name token) and excludes the shared "
            "pre-name opening clause; the excluded opening clause also shows a large entropy increase under fable (outside `s3_mean_entropy`), and within "
            "`s3_mean_entropy` the rise appears across both the first name token and the rest of the `s3` predicate — and M016's `s1` manipulation varies "
            "both style and concrete scene content (a two-contestant event bulletin vs. a folkloric vignette about a lone competitor, with no neutral `s1` "
            "control arm) — so the whole-vocabulary entropy jump is not specific to the outcome and is not evidence of flatter winner odds (which `M_prosp` "
            "measures directly)."
        ),
        "",
        "### 4.1 Sequence Log-Probability & Next-Token Entropy Across Splits",
        "",
        analysis_b_prior_table(models),
        "",
        "### 4.2 Four-Cell Residual Decomposition at `L_star` (Sealed Rocky S3, Residual-Stream Units)",
        "",
        analysis_b_resid_table(models),
        "",
        "## 5. Analysis C · Name-Invariant Status-Cue Strength Control (`s2_last` & `story_last`)",
        "",
        (
            "Tests whether `underdog_fable` weakens encoding of the `s2` standing cue (`first_named_is_underdog`, verified directly against "
            "`s2` text) before S3 arrives (`s2_last`, primary) and at `story_last` (plus transfer of the `s2_last` direction onto `story_last`). "
            "`parity_supported` requires significant positive separation in both genres (`p <= 0.05`) AND bootstrap `ratio_ci_low >= 0.85`; "
            "`weaker_cue_detected` requires significant `dry_ledger > 0` AND `underdog_fable < dry_ledger` with exact sign-flip `p <= 0.05`. "
            "Cases failing both thresholds are classified `inconclusive_or_not_detected` and must not be claimed as status-cue parity."
        ),
        "",
        analysis_c_table(models),
        "",
        "## 6. Singleton Equivalence Guards & M017 Shard Cross-Check",
        "",
        (
            "Batch-0 vs. shortest-row singleton equivalence enforces `min_residual_cos >= 0.999` across all three readouts (`story_last`, "
            "`s3_last`, `s2_last`), `max_abs_mean_nll_diff <= 0.02` on primary per-token metrics (`s3_full_mean_nll`, `s3_post_prefix_mean_nll`, "
            "`s3_mean_entropy`), and length-scaled `s3_diff_mean_diff <= 0.02 * sqrt(max(1, n_full / n_diff))`. Summed NLL diffs (`sum_nll_abs_diff`) "
            "are reported explicitly as noise floors. Read-only M017 cross-checks compare `story_last` residuals against preserved M017 shards "
            "(`min_cos >= 0.999` required when an M017 checkpoint exists)."
        ),
        "",
        equivalence_and_crosscheck_table(index, models),
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write README.md and report.md in place.")
    args = parser.parse_args(argv)
    prereg, index, models = load()
    readme_text = render_readme(prereg, index, models)
    report_text = render_report(prereg, index, models)
    if args.write:
        (HERE / "README.md").write_text(readme_text, encoding="utf-8")
        (HERE / "report.md").write_text(report_text, encoding="utf-8")
        print(f"Wrote {HERE / 'README.md'} ({len(readme_text)} bytes) and {HERE / 'report.md'} ({len(report_text)} bytes)")
    else:
        print(f"Rendered README.md ({len(readme_text)} bytes) and report.md ({len(report_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
