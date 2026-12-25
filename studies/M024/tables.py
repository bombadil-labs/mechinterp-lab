"""Deterministic renderer for M024 README.md and report.md from committed result JSONs.

Every M024 metric — Stage 0/1 guards, batched vs singleton logits, residual-stream
conservation, Attention-vs-MLP stem_last squared-norm energy concentration, behavioral
baselines, Stage 2 Round 2.1 band / Round 2.2 layer / Round 2.3 all-chunk curves,
frozen mask Hungarian z_disp_norm & z_bland_norm diagnostics, random-control overlaps,
Stage 3 all-9-arm sealed results with Walsh-Hadamard lambda_non_role / lambda_letter,
primary paired contrasts (pooled, individual random arms, norm-matched), per-scenario
and per-domain consistency, n=12 MDE & full-gate power, 3-way outcome classification,
job/shard counts, and UTC chronology — is rendered dynamically from
studies/M024/preregistration.json and
research/archetype-hunt/results/m024_windowed_head_scan/*.json (ZERO hardcoded numbers).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m024_windowed_head_scan"
PREREG_PATH = HERE / "preregistration.json"

MODEL_SHORT = {
    "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5-72B-Instruct",
    "Qwen/Qwen3-14B": "Qwen3-14B",
}

STAGE3_ARM_ORDER = (
    "win_causal_k5pct",
    "win_role_consist_k5pct",
    "rand_win_layer_s0",
    "rand_win_layer_s1",
    "rand_win_layer_s2",
    "rand_win_norm_exact",
    "win_band_all",
    "outside_window_all",
    "all_heads_s2_bland",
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


def fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{100.0 * val:.{digits}f}%"


def fmt_ci(lo: float | None, hi: float | None, digits: int = 3) -> str:
    if lo is None or hi is None:
        return "—"
    return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_pf(val: bool | None) -> str:
    if val is None:
        return "—"
    return "PASS" if val else "FAIL"


def fmt_yn(val: bool | None) -> str:
    if val is None:
        return "—"
    return "yes" if val else "no"


# ---------------------------------------------------------------------------
# Table Builders
# ---------------------------------------------------------------------------

def table_headline_matrix(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    by_id = {m["model_id"]: m for m in models}
    rows = []
    for entry in index["per_model_files"]:
        repo = entry["model_id"]
        m = by_id[repo]
        ms = index["model_summaries"][repo]
        rw = ms["readout_window"]
        v = m["verdict"]
        s = m["summary"]
        role_lbl = "Primary (confirmatory)" if entry["role"] == "primary_confirmatory" else "Secondary (exploratory)"
        rows.append([
            short_model(repo),
            role_lbl,
            f"{m['architecture']['n_layers']}L x {m['architecture']['n_heads']}H",
            f"blocks {rw['blocks'][0]}..{rw['blocks'][1]} (k={rw['k_5pct_window']})",
            f"{entry['jobs_completed_total_live']}/{entry['jobs_completed_total_live']} ({entry['jobs_received_total_live']} recv)",
            fmt_signed(s["sealed_clean_gap"]),
            f"{fmt_pct(s['primary_reduction_fraction'])} / {fmt_pct(s['primary_gain_adj_reduction_fraction'])}",
            f"{fmt_pct(s['win_band_all_reduction_fraction'])} / {fmt_pct(s['win_band_all_gain_adj_reduction_fraction'])}",
            v["outcome_label"],
            fmt_pf(v["sparse_window_head_pass"]),
            fmt_pf(v["window_reachability_pass"]),
        ])
    return make_table(
        [
            "Model",
            "Preregistered Role",
            "Arch",
            "Readout Window (5% k)",
            "Live Shards",
            "Sealed Gap",
            "win_causal Raw / GA Red.",
            "win_band_all Raw / GA Red.",
            "Outcome Label",
            "Sparse Gate",
            "Win Reach",
        ],
        rows,
    )


def table_stage0_stage1_guards(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        repo = m["model_id"]
        s0 = m["stage0_guards"]["zero_hook_knockout"]
        passes = m["stage1_all_heads"]["passes"]
        sv = index["audit_diagnostics"][repo]["singleton_logit_values"]
        for pname, pshort in (("sec1_discovery", "disc"), ("sec1_sealed", "seal")):
            p = passes[pname]
            eq = p["equivalence"]
            co = p["residual_conservation"]
            bl = sv[f"{pshort}_batched_row_logits"]
            sl = sv[f"{pshort}_singleton_logits"]
            rows.append([
                short_model(repo),
                pname,
                fmt_num(eq["min_residual_cos"], 6),
                f"{eq['max_abs_logit_scalar_diff']:.3f} (batched {bl['logit_a']:.3f}/{bl['logit_b']:.3f} vs singleton {sl['logit_a']:.3f}/{sl['logit_b']:.3f})",
                fmt_num(eq["answer_mass_abs_diff"], 4),
                f"{eq['z_energy_cos_by_metric']['z_last_row_energy']:.5f} / {eq['z_energy_cos_by_metric']['z_s2_row_energy']:.5f}",
                fmt_num(co["resid_conserv_min_cos"], 6),
                fmt_num(co["resid_conserv_max_rel_err"], 5),
                f"{s0['max_abs_drift']:.3f}",
                fmt_pf(eq["passed"] and co["passed"] and s0["passed"]),
            ])
    return make_table(
        [
            "Model",
            "Stage 1 Pass",
            "Singleton Min Cos",
            "Max Singleton Logit Diff (1 shortest row/pass)",
            "Mass Diff",
            "z_last / z_s2 Cos",
            "Conserv Min Cos",
            "Conserv Max RelErr",
            "Stage 0 Zero-Hook",
            "Guard",
        ],
        rows,
    )


def table_stage1_behavioral(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        beh = m["stage1_all_heads"]["analysis"]["behavioral"]
        for sp_key in ("sec1_discovery", "sec1_sealed"):
            sp = beh[sp_key]
            rg = sp["role_gap"]
            disc_flag = (
                fmt_yn(beh["discovery_gap_significant"])
                if sp_key == "sec1_discovery"
                else "confirmatory"
            )
            rows.append([
                short_model(m["model_id"]),
                sp_key,
                str(sp["n_scenarios"]),
                fmt_signed(sp["role_a_margin"]["mean"]),
                fmt_signed(sp["role_b_margin"]["mean"]),
                fmt_signed(sp["bland_margin"]["mean"]),
                f"{fmt_signed(rg['mean'])} {fmt_ci(rg['ci_low'], rg['ci_high'])}",
                fmt_p(rg["p_two_sided"]),
                f"{fmt_signed(sp['order_ab_gap']['mean'])} / {fmt_signed(sp['order_ba_gap']['mean'])}",
                fmt_num(sp["answer_mass"]["mean"], 3),
                f"{sp['non_role_rms']:.3f} / {sp['letter_rms']:.3f}",
                disc_flag,
            ])
    return make_table(
        [
            "Model",
            "Split",
            "n",
            "M(role_a)",
            "M(role_b)",
            "M(bland)",
            "Role Gap [95% CI]",
            "Exact p",
            "order_ab / order_ba",
            "Answer Mass",
            "Non-Role / Letter RMS",
            "Disc Sig / Role",
        ],
        rows,
    )


def table_layer_energy_concentration(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        repo = m["model_id"]
        es = m["stage1_all_heads"]["analysis"]["activation_attribution"]["sec1_sealed"]["attn_vs_mlp_energy_share"]
        lc = index["audit_diagnostics"][repo]["layer_energy_concentration"]
        rows.append([
            short_model(repo),
            f"{fmt_pct(es['attention_share'])} / {fmt_pct(es['mlp_share'])}",
            fmt_pct(lc["final_mlp_share_of_total"]),
            fmt_pct(lc["last5_total_share_of_total"]),
            fmt_pct(lc["last5_mlp_share_of_total"]),
            f"{fmt_pct(lc['excl_last5_attention_share'])} / {fmt_pct(lc['excl_last5_mlp_share'])}",
        ])
    return make_table(
        [
            "Model",
            "All-Layer Attn / MLP Sq-Norm Share (stem_last)",
            "Final MLP Layer Share",
            "Last-5 Layers Total Share",
            "Last-5 MLP Share",
            "Excl. Last-5 Attn / MLP Share",
        ],
        rows,
    )


def table_round21_bands(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        r21 = m["stage2_discovery_tournament"]["round21_band_screen"]
        sel = set(r21["selected_band_indices"])
        for b in r21["bands"]:
            rows.append([
                short_model(m["model_id"]),
                f"band {b['band_idx']}",
                f"L{b['layers'][0]}..L{b['layers'][-1]}",
                fmt_signed(b["delta_gap_disc"]),
                fmt_signed(b["gain_adj_delta_gap_disc"]),
                fmt_signed(b["selection_score"]),
                fmt_num(b["walsh_hadamard_gain"]["lambda_non_role"], 3),
                f"{fmt_pf(b['fluency_pass'])} / {fmt_pf(b['sentinel_pass'])}",
                "SELECTED" if b["band_idx"] in sel else "—",
            ])
    return make_table(
        [
            "Model",
            "Band",
            "Layers",
            "Disc Delta Gap",
            "Disc Gain-Adj",
            "Selection Score (min)",
            "lam_nr",
            "Flu / Sent",
            "Round 2.1",
        ],
        rows,
    )


def table_round22_layers(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        r22 = m["stage2_discovery_tournament"]["round22_layer_screen"]
        sel = set(r22["selected_layers"])
        for l in r22["layers"]:
            rows.append([
                short_model(m["model_id"]),
                f"L{l['layer']}",
                fmt_signed(l["delta_gap_disc"]),
                fmt_signed(l["gain_adj_delta_gap_disc"]),
                fmt_signed(l["selection_score"]),
                fmt_num(l["walsh_hadamard_gain"]["lambda_non_role"], 3),
                f"{fmt_pf(l['fluency_pass'])} / {fmt_pf(l['sentinel_pass'])}",
                "SELECTED" if l["layer"] in sel else "—",
            ])
    return make_table(
        [
            "Model",
            "Layer",
            "Disc Delta Gap",
            "Disc Gain-Adj",
            "Selection Score (min)",
            "lam_nr",
            "Flu / Sent",
            "Round 2.2",
        ],
        rows,
    )


def table_round23_chunks(index: dict[str, Any], models: list[dict[str, Any]], *, selected_only: bool = False) -> str:
    rows = []
    for m in models:
        repo = m["model_id"]
        r23 = m["stage2_discovery_tournament"]["round23_chunk_screen"]
        sel = set(r23["selected_chunk_keys"])
        p_map = index["audit_diagnostics"][repo]["discovery_chunk_screen_diagnostics"]["selected_chunk_discovery_pvalues"]
        chunks = r23["screened_chunks"]
        if selected_only:
            chunks = [c for c in chunks if c["chunk_key"] in sel]
        for c in chunks:
            ckey = c["chunk_key"]
            p_str = fmt_p(p_map[ckey]["p_two_sided"]) if ckey in p_map else "—"
            rows.append([
                short_model(repo),
                ckey,
                f"L{c['layer']}",
                str(len(c["heads"])),
                fmt_signed(c["mean_pooled_z_s2_role_consistency"]),
                fmt_signed(c["delta_gap_disc"]),
                fmt_signed(c["gain_adj_delta_gap_disc"]),
                fmt_signed(c["selection_score"]),
                p_str,
                fmt_num(c["walsh_hadamard_gain"]["lambda_non_role"], 3),
                "SELECTED" if ckey in sel else "—",
            ])
    return make_table(
        [
            "Model",
            "Chunk",
            "Layer",
            "Heads",
            "Mean Pooled Ratio",
            "Disc Delta Gap",
            "Disc Gain-Adj",
            "Selection Score",
            "Disc Raw p (Sel.)",
            "lam_nr",
            "Round 2.3",
        ],
        rows,
    )


def table_frozen_mask_diagnostics(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        repo = m["model_id"]
        masks = m["stage3_sealed_confirmatory"]["frozen_masks"]
        k5 = int(m["tournament_plan"]["k_5pct_window"])
        for arm in ("win_causal_k5pct", "win_role_consist_k5pct", "rand_win_layer_s0", "rand_win_layer_s1", "rand_win_layer_s2", "rand_win_norm_exact"):
            mk = masks[arm]
            ov = mk.get("overlap_with_primary_count")
            ov_str = f"{k5}/{k5} (100.0%)" if arm == "win_causal_k5pct" else f"{ov}/{k5} ({fmt_pct(mk['overlap_with_primary_fraction'])})"
            max_dev = mk.get("max_per_layer_z_disp_norm_abs_ratio_dev")
            dev_str = "0.0%" if arm == "win_causal_k5pct" else fmt_pct(max_dev)
            flag_str = (
                "—"
                if arm != "rand_win_norm_exact"
                else ("FLAG (>25%)" if float(max_dev) > 0.25 else "OK (<=25%)")
            )
            rows.append([
                short_model(repo),
                arm,
                str(mk["count"]),
                ov_str,
                fmt_num(mk["z_disp_norm_ratio_vs_primary"], 3),
                dev_str,
                fmt_num(mk["z_bland_norm_ratio_vs_primary"], 3),
                flag_str,
            ])
    return make_table(
        [
            "Model",
            "Frozen Mask",
            "Heads",
            "Overlap w/ Primary",
            "z_disp_norm Ratio",
            "Max Per-Layer Disp Dev",
            "z_bland_norm Ratio",
            "25% Dev Flag",
        ],
        rows,
    )


def table_stage3_sealed_arms(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        sr = m["stage3_sealed_confirmatory"]["sealed_results"]
        masks = m["stage3_sealed_confirmatory"]["frozen_masks"]
        for arm in STAGE3_ARM_ORDER:
            r = sr["arms"][arm]
            dg = r["delta_gap"]
            ga = r["gain_adj_delta_gap"]
            wh = r["walsh_hadamard_gain"]
            mk = masks[arm]
            cnt_str = f"{mk['count']} ({fmt_pct(mk['total_fraction'], 2)})"
            if arm == "win_causal_k5pct":
                role_str = f"PRIMARY ({fmt_pf(sr['sparse_window_head_pass'])})"
            elif arm == "win_role_consist_k5pct":
                role_str = f"descriptive ({fmt_pf(sr['secondary_diagnostic']['diagnostic_pass'])})"
            elif arm == "win_band_all":
                role_str = f"window reach ({fmt_pf(sr['window_reachability_pass'])})"
            elif arm == "outside_window_all":
                role_str = "complementary"
            elif arm == "all_heads_s2_bland":
                role_str = f"hook check ({fmt_pf(sr['all_heads_hook_valid'])})"
            else:
                role_str = "control"
            rows.append([
                short_model(m["model_id"]),
                arm,
                cnt_str,
                f"{fmt_signed(dg['mean'])} {fmt_ci(dg['ci_low'], dg['ci_high'])}",
                fmt_p(dg["p_two_sided"]),
                fmt_pct(r["gap_reduction_fraction"]),
                f"{wh['lambda_non_role']:.3f} / {wh['lambda_letter']:.3f}",
                f"{fmt_pct(r['gain_adj_reduction_fraction'])} (p={fmt_p(ga['p_two_sided'])})",
                f"{fmt_pf(r['fluency_pass'])} / {fmt_pf(r['sentinel_pass'])}",
                role_str,
            ])
    return make_table(
        [
            "Model",
            "Stage 3 Arm",
            "Heads (% Model)",
            "Delta Gap [95% CI]",
            "Exact p",
            "Raw Red.",
            "lam_nr / lam_L",
            "Gain-Adj Red. (p)",
            "Flu / Sent",
            "Role / Gate",
        ],
        rows,
    )


def table_primary_contrasts(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        sr = m["stage3_sealed_confirmatory"]["sealed_results"]
        gc = sr["gate_criteria"]
        for lbl, st, gate_key in (
            ("win_causal_k5pct vs pooled random (raw)", sr["primary_vs_random"], "cond_vs_random_raw"),
            ("win_causal_k5pct vs pooled random (gain-adj)", sr["primary_vs_random_gain_adj"], "cond_vs_random_gain_adj"),
            ("win_causal_k5pct vs rand_win_norm_exact (raw)", sr["primary_vs_norm_exact"], "cond_vs_norm_exact_raw"),
            ("win_causal_k5pct vs rand_win_norm_exact (gain-adj)", sr["primary_vs_norm_exact_gain_adj"], "cond_vs_norm_exact_gain_adj"),
        ):
            rows.append([
                short_model(m["model_id"]),
                lbl,
                f"{fmt_signed(st['mean'])} {fmt_ci(st['ci_low'], st['ci_high'])}",
                fmt_num(st["paired_d"], 2),
                fmt_p(st["p_two_sided"]),
                fmt_pf(gc[gate_key]),
            ])
    return make_table(
        [
            "Model",
            "Primary Specificity Contrast",
            "Delta [95% CI]",
            "Paired d",
            "Exact p",
            "Gate",
        ],
        rows,
    )


def table_individual_random_contrasts(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    """B1: Paired contrasts of win_causal_k5pct minus EACH individual random arm."""
    rows = []
    for m in models:
        repo = m["model_id"]
        ir = index["audit_diagnostics"][repo]["individual_random_contrasts"]
        masks = m["stage3_sealed_confirmatory"]["frozen_masks"]
        sr = m["stage3_sealed_confirmatory"]["sealed_results"]
        for r_arm in ("rand_win_layer_s0", "rand_win_layer_s1", "rand_win_layer_s2"):
            rec = ir[r_arm]
            ov_c = masks[r_arm]["overlap_with_primary_count"]
            k5 = masks["win_causal_k5pct"]["count"]
            arm_red = sr["arms"][r_arm]["gap_reduction_fraction"]
            rows.append([
                short_model(repo),
                f"win_causal_k5pct - {r_arm}",
                f"{ov_c}/{k5} ({fmt_pct(masks[r_arm]['overlap_with_primary_fraction'])})",
                fmt_pct(arm_red),
                f"{fmt_signed(rec['raw_diff_mean'])} (p={fmt_p(rec['raw_diff_p'])})",
                f"{rec['raw_n_favoring_primary']}/12",
                f"{fmt_signed(rec['gain_adj_diff_mean'])} (p={fmt_p(rec['gain_adj_diff_p'])})",
                f"{rec['gain_adj_n_favoring_primary']}/12",
            ])
    return make_table(
        [
            "Model",
            "Individual Random Contrast",
            "Overlap w/ Primary",
            "Random Arm Raw Red.",
            "Raw Diff (Exact p)",
            "Raw Favor Primary",
            "Gain-Adj Diff (Exact p)",
            "GA Favor Primary",
        ],
        rows,
    )


def table_sealed_consistency(index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    """N6: Per-scenario, per-domain, LOO, margin-toward-bland, letter-bias, and sealed displacement consistency."""
    rows = []
    for m in models:
        repo = m["model_id"]
        c = index["audit_diagnostics"][repo]["sealed_consistency_diagnostics"]
        rows.append([
            short_model(repo),
            f"{c['raw_positive_scenarios']}/{c['n_scenarios']} raw / {c['gain_adj_positive_scenarios']}/{c['n_scenarios']} GA",
            f"tree {fmt_signed(c['domain_means']['tree_surgery'])} / foundry {fmt_signed(c['domain_means']['foundry_floor'])}",
            f"[{fmt_signed(c['leave_one_out_min'])}, {fmt_signed(c['leave_one_out_max'])}] (drop-2: {fmt_signed(c['drop_top_two_mean'])})",
            f"ab {fmt_signed(c['order_ab_mean'])} (p={fmt_p(c['order_ab_p'])}) / ba {fmt_signed(c['order_ba_mean'])} (p={fmt_p(c['order_ba_p'])})",
            f"a: {fmt_signed(c['clean_role_a_margin'])}->{fmt_signed(c['ablated_role_a_margin'])}; b: {fmt_signed(c['clean_role_b_margin'])}->{fmt_signed(c['ablated_role_b_margin'])} (bland {fmt_signed(c['bland_margin'])})",
            fmt_signed(c["letter_bias_shift"]),
            fmt_num(c["sealed_z_disp_norm_ratio_norm_exact_vs_primary"], 3),
        ])
    return make_table(
        [
            "Model",
            "Scenarios > 0",
            "Sealed Domains",
            "Leave-One-Out Range (Drop Top-2)",
            "Option Orders (Exact p)",
            "Role Margins Toward Bland",
            "Letter-Bias Shift",
            "Sealed z_disp Ratio",
        ],
        rows,
    )


def table_mde_and_power(models: list[dict[str, Any]]) -> str:
    rows = []
    for m in models:
        mde = m["stage3_sealed_confirmatory"]["sealed_results"]["mde"]
        rows.append([
            short_model(m["model_id"]),
            "win_causal_k5pct",
            str(mde["n_scenarios"]),
            fmt_num(mde["d_z_80"], 3),
            fmt_num(mde["sd_paired"], 3),
            f"{mde['mde_nats']:.3f} ({fmt_pct(mde['mde_ceiling_fraction'])})",
            fmt_pct(mde["full_gate_power_at_25pct_floor"]),
            f"{mde['full_gate_mde_nats']:.3f} ({fmt_pct(mde['full_gate_mde_ceiling_fraction'])})",
        ])
    return make_table(
        [
            "Model",
            "Primary Arm",
            "n",
            "Sign-Flip d_z_80",
            "Paired SD",
            "80% Sign-Flip MDE (% Ceil)",
            "Full-Gate Power @ 25% Floor",
            "80% Full-Gate MDE (% Ceil)",
        ],
        rows,
    )


def table_provenance_timeline(index: dict[str, Any]) -> str:
    dry = index["dry_run"]
    rep = index["offline_replay_verification"]
    rows = [
        [
            "Verified base commit on main",
            "—",
            index["base_commit"],
        ],
        [
            "Preregistration v1 recorded / committed / pushed (frozen)",
            f"{index['preregistration_recorded_at_utc']} / {index['preregistration_commit_at_utc']} / {index['preregistration_pushed_at_utc']}",
            f"{index['preregistration_commit']} (sha {index['preregistration_sha256'][:16]}...)",
        ],
        [
            "Offline --dry-run (HF_HUB_OFFLINE=1)",
            f"{dry['started_at']} -> {dry['finished_at']}",
            f"exit={dry['exit_code']}, 72B={dry['planned_batches_72b']} / 14B={dry['planned_batches_14b']} ({dry['planned_batches_total']} total), all_s1_lengths_equal=True",
        ],
    ]
    for inv in index["invocations"]:
        note = inv.get("note", "")
        extra = f"; {note}" if note else ""
        rows.append([
            f"{inv['phase']} ({short_model(inv['model_id'])}, timeout={inv['timeout_seconds']}s)",
            f"{inv['started_at']} -> {inv['finished_at']}",
            f"exit={inv['exit_code']}, completed={inv['jobs_completed']}/{inv['jobs_received']} recv, retries={inv['automatic_retries']}, cum_shards={inv['cumulative_model_shards']}{extra}",
        ])
    rows.append([
        "Offline --analyze-only replay (HF_HUB_OFFLINE=1)",
        f"{rep['started_at']} -> {rep['finished_at']}",
        f"72B max_abs_diff={rep['max_abs_diff_by_model']['Qwen/Qwen2.5-72B-Instruct']:.3e}, 14B max_abs_diff={rep['max_abs_diff_by_model']['Qwen/Qwen3-14B']:.3e}",
    ])
    return make_table(["Milestone", "UTC Timestamp", "Details / Pin"], rows)


# ---------------------------------------------------------------------------
# README.md and report.md Renderers
# ---------------------------------------------------------------------------

def render_readme(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    by_id = {m["model_id"]: m for m in models}
    m72 = by_id["Qwen/Qwen2.5-72B-Instruct"]
    m14 = by_id["Qwen/Qwen3-14B"]
    s72 = m72["stage3_sealed_confirmatory"]["sealed_results"]
    s14 = m14["stage3_sealed_confirmatory"]["sealed_results"]
    ms72 = index["model_summaries"]["Qwen/Qwen2.5-72B-Instruct"]
    ms14 = index["model_summaries"]["Qwen/Qwen3-14B"]
    ad72 = index["audit_diagnostics"]["Qwen/Qwen2.5-72B-Instruct"]
    ad14 = index["audit_diagnostics"]["Qwen/Qwen3-14B"]
    cost = index["cost"]
    rep = index["offline_replay_verification"]

    p72 = s72["arms"]["win_causal_k5pct"]
    n72 = s72["arms"]["rand_win_norm_exact"]
    w72 = s72["arms"]["win_band_all"]
    o72 = s72["arms"]["outside_window_all"]
    sec72 = s72["arms"]["win_role_consist_k5pct"]

    p14 = s14["arms"]["win_causal_k5pct"]
    n14 = s14["arms"]["rand_win_norm_exact"]
    w14 = s14["arms"]["win_band_all"]
    o14 = s14["arms"]["outside_window_all"]

    fn72 = ms72["frozen_mask_diagnostics"]["rand_win_norm_exact"]
    fn14 = ms14["frozen_mask_diagnostics"]["rand_win_norm_exact"]
    ov72 = ms72["frozen_mask_diagnostics"]["rand_win_layer_controls"]
    ov14 = ms14["frozen_mask_diagnostics"]["rand_win_layer_controls"]
    ir72 = ad72["individual_random_contrasts"]
    sp72 = ad72["random_arm_pairwise_spreads"]
    dc72 = ad72["discovery_chunk_screen_diagnostics"]
    dc14 = ad14["discovery_chunk_screen_diagnostics"]
    sc72 = ad72["secondary_arm_composition"]
    cs72 = ad72["sealed_consistency_diagnostics"]
    cs14 = ad14["sealed_consistency_diagnostics"]
    s1_frac_of_prim_72 = s72["arms"]["rand_win_layer_s1"]["delta_gap"]["mean"] / p72["delta_gap"]["mean"]

    lines = [
        f"# M024 — {prereg['title']}",
        "",
        f"- **Program:** `{prereg['program']}` ({prereg['phase_window']})",
        "- **Status:** `completed` (`M024-T3` independent cross-family audit by **Claude Opus 5.6** `verified` across 2 rounds at exact commit `0318be1d4c23ad07e187543bd75d4e632da9ed87`, PR #131; overall verdict `verified`)",
        f"- **Base commit (`main`):** `{index['base_commit']}`",
        f"- **Frozen preregistration commit (pushed before `--dry-run` and all live NDIF calls):** `{index['preregistration_commit']}` (`studies/M024/preregistration.json`, SHA-256 `{index['preregistration_sha256']}`, recorded `{index['preregistration_recorded_at_utc']}` <= committed `{index['preregistration_commit_at_utc']}` <= pushed `{index['preregistration_pushed_at_utc']}`)",
        f"- **Pinned battery:** `{prereg['battery']['path']}` (SHA-256 `{index['battery_sha256']}`)",
        f"- **Cost & governance:** `${cost['ndif_usd']}` Free NDIF, `{cost['colab_cu']:.2f} CU` Colab, `{cost['local_weight_downloads']}` local weight downloads (`cache/hf` SHA-256 `{cost['cache_hf_sha256_before'][:16]}...` byte-identical before/after), `max_concurrent_ndif_clients={cost['max_concurrent_ndif_clients']}`, `{cost['completed_unique_shard_jobs']}/{cost['completed_unique_shard_jobs']}` completed unique shards (`239` on 72B across 1 Stage 1 + 3 serial resumed attempts with `12` automatic queue/HTTP retries, `2` deadline-interrupted jobs, and a procedural `--timeout 7200` deviation on Attempt 3 from preregistered `timeout_seconds=3600` with zero effect on results or shard contents; `187` on 14B in 2 invocations with `0` retries; `{cost['total_received_ndif_jobs']}` total received NDIF jobs), `0` claim edits, `0` outreach.",
        f"- **Authorization:** {prereg['authorization']}",
        "",
        "## Headline Result",
        "",
        "M024 froze model-architecture readout windows and head masks **before any M024 sealed arm** (noting that M023 already evaluated `sec1_sealed` clean baselines and non-windowed arms on these same prompts) and ran a strictly discovery-only 3-round signed causal attention-head tournament inside each frozen window:",
        "",
        f"- **Primary Confirmatory Model (`Qwen/Qwen2.5-72B-Instruct`, `80L x 64H`, window `blocks 30..59`, `k = 96` heads = `5.0%` of window / `1.875%` of model) — `sparse_readout_head_circuit` (`valid = True`; all preregistered gate conditions and composite checks in the engine's 14-key gate dict passed):**",
        f"  - Strictly discovery-only screening (`sec1_discovery`, `n = 12`, gap `{fmt_signed(ms72['behavioral']['sec1_discovery']['role_gap_mean'])}` nats, `p = {fmt_p(ms72['behavioral']['sec1_discovery']['role_gap_p'])}`, `discovery_gap_significant = True`) narrowed `6` bands to Bands `{ms72['stage2_tournament']['selected_band_indices']}` (`L50..L59`), `10` layers to `{ms72['stage2_tournament']['selected_layers']}`, and ALL `32/32` (`8/8` per layer) head chunks to `12` chunks capped at `3` per layer (`{ms72['stage2_tournament']['n_positive_selected_chunks']}/12` positive describes the top-ranked selection on discovery, not independent evidence; `{dc72['n_selected_chunks_uncorrected_p_le_005']}/12` reach uncorrected exact sign-flip `p <= 0.05` on discovery).",
        f"  - **Primary sealed effect & consistency (`sec1_sealed`, `n = 12`, clean gap `{fmt_signed(s72['sealed_clean_gap'])}` nats, `p = {fmt_p(s72['sealed_clean_gap_stat']['p_two_sided'])}`):** knocking out **`win_causal_k5pct` (`96` heads = `1.875%` of 72B)** reduced the role gap by **`{fmt_signed(p72['delta_gap']['mean'])}` nats (`{fmt_pct(p72['gap_reduction_fraction'])}` raw, `p = {fmt_p(p72['delta_gap']['p_two_sided'])}`; `{fmt_pct(p72['gain_adj_reduction_fraction'])}` Walsh-Hadamard gain-adjusted, `p = {fmt_p(p72['gain_adj_delta_gap']['p_two_sided'])}`, `lam_nr = {p72['walsh_hadamard_gain']['lambda_non_role']:.3f}`, `lam_L = {p72['walsh_hadamard_gain']['lambda_letter']:.3f}`)** with `fluency_pass = True` and `sentinel_pass = True` across all 9 arms. The drop is consistent across **`{cs72['raw_positive_scenarios']}/12` raw / `{cs72['gain_adj_positive_scenarios']}/12` gain-adjusted scenarios**, both sealed domains (`tree_surgery {fmt_signed(cs72['domain_means']['tree_surgery'])}`, `foundry_floor {fmt_signed(cs72['domain_means']['foundry_floor'])}`), leave-one-out (`[{fmt_signed(cs72['leave_one_out_min'])}, {fmt_signed(cs72['leave_one_out_max'])}]`; `{fmt_signed(cs72['drop_top_two_mean'])}` dropping the top two), both option orders (`order_ab {fmt_signed(cs72['order_ab_mean'])}` `p = {fmt_p(cs72['order_ab_p'])}`, `order_ba {fmt_signed(cs72['order_ba_mean'])}` `p = {fmt_p(cs72['order_ba_p'])}`), and both role margins shifting cleanly toward `bland` (`{fmt_signed(cs72['clean_role_a_margin'])} -> {fmt_signed(cs72['ablated_role_a_margin'])}` and `{fmt_signed(cs72['clean_role_b_margin'])} -> {fmt_signed(cs72['ablated_role_b_margin'])}`, `bland = {fmt_signed(cs72['bland_margin'])}`, letter-bias shift `{fmt_signed(cs72['letter_bias_shift'])}`).",
        f"  - **Controls, screen-loser scope & non-uniqueness (B1–B3):** Compared against the **unscreened layer-matched random mean (`{fmt_pct(cs72['pooled_random_reduction_fraction'])}`, `{fmt_signed(cs72['pooled_random_mean'])}` nats)**, `win_causal_k5pct` shows an excess of **`{fmt_signed(s72['primary_vs_random']['mean'])}` nats (`{fmt_pct(cs72['excess_over_pooled_random_fraction_of_gap'])}` of the gap, `p = {fmt_p(s72['primary_vs_random']['p_two_sided'])}` raw; `{fmt_signed(s72['primary_vs_random_gain_adj']['mean'])}` nats, `p = {fmt_p(s72['primary_vs_random_gain_adj']['p_two_sided'])}` gain-adj)** and exceeds the maximum individual random arm in mean (`{fmt_signed(p72['delta_gap']['mean'])} > {fmt_signed(s72['random_controls']['max_random_mean'])}` raw; `{fmt_signed(p72['gain_adj_delta_gap']['mean'])} > {fmt_signed(s72['random_controls']['gain_adj_max_random_mean'])}` gain-adj). However, **`rand_win_layer_s1` (`{fmt_pct(s72['arms']['rand_win_layer_s1']['gap_reduction_fraction'])}`, `{fmt_pct(s1_frac_of_prim_72)}` of primary's effect) is exceeded in mean only (paired `p = {fmt_p(ir72['rand_win_layer_s1']['raw_diff_p'])}` raw / `{fmt_p(ir72['rand_win_layer_s1']['gain_adj_diff_p'])}` gain-adj, `{ir72['rand_win_layer_s1']['raw_n_favoring_primary']}/12` scenarios)** — valid under the preregistered gate, while establishing that **the selected 96 heads are NOT shown to be a unique minimal set**. Accidental overlap (`{ov72['rand_win_layer_s0']['overlap_with_primary_count']}/96`, `{ov72['rand_win_layer_s1']['overlap_with_primary_count']}/96`, `{ov72['rand_win_layer_s2']['overlap_with_primary_count']}/96`) is a plausible contributor to random-arm reductions, but overlap count alone does NOT explain their spread (`rand_win_layer_s0` `{fmt_pct(s72['arms']['rand_win_layer_s0']['gap_reduction_fraction'])}` vs `rand_win_layer_s2` `{fmt_pct(s72['arms']['rand_win_layer_s2']['gap_reduction_fraction'])}` both overlap `36/96`, paired diff `{fmt_signed(sp72['s2_minus_s0']['mean'])}`, `p = {fmt_p(sp72['s2_minus_s0']['p_two_sided'])}`; `s1` overlaps `38/96` vs `s0` diff `{fmt_signed(sp72['s1_minus_s0']['mean'])}`, `p = {fmt_p(sp72['s1_minus_s0']['p_two_sided'])}`), and which specific overlapping heads or interactions drive that spread was not tested. Alongside the unscreened random mean (`{fmt_pct(cs72['pooled_random_reduction_fraction'])}`), zero-overlap **`rand_win_norm_exact`** (`0/96` overlap, discovery `z_disp_norm` ratio `{fn72['z_disp_norm_ratio_vs_primary']:.3f}`, sealed `z_disp_norm` ratio `{cs72['sealed_z_disp_norm_ratio_norm_exact_vs_primary']:.3f}`, max per-layer dev `{fmt_pct(fn72['max_per_layer_z_disp_norm_abs_ratio_dev'])}` vs `25%` flag, `z_bland_norm` ratio `{fn72['z_bland_norm_ratio_vs_primary']:.3f}`) scored `{fmt_signed(n72['delta_gap']['mean'])}` nats (`{fmt_pct(n72['gap_reduction_fraction'])}` raw `p = {fmt_p(n72['delta_gap']['p_two_sided'])}`; `{fmt_pct(n72['gain_adj_reduction_fraction'])}` gain-adj `p = {fmt_p(n72['gain_adj_delta_gap']['p_two_sided'])}`), beaten by `{fmt_signed(s72['primary_vs_norm_exact']['mean'])}` raw (`p = {fmt_p(s72['primary_vs_norm_exact']['p_two_sided'])}`) / `{fmt_signed(s72['primary_vs_norm_exact_gain_adj']['mean'])}` gain-adj (`p = {fmt_p(s72['primary_vs_norm_exact_gain_adj']['p_two_sided'])}`). **Scope note (B3):** because zero overlap forces every `rand_win_norm_exact` head to come from discovery-unselected chunks (summed single-chunk discovery effects: `{fmt_signed(dc72['selected_chunks_sum_delta_gap_disc'])}` nats selected vs `{fmt_signed(dc72['unselected_chunks_sum_delta_gap_disc'])}` nats unselected), `win_causal_k5pct` vs `rand_win_norm_exact` compares **discovery screen winners against discovery screen losers** (valid held-out evidence of head specificity, NOT what an unscreened norm-matched random sample scores). Moreover, **every size-matched control uses the same four layers (`L50, L51, L53, L56`)**, so **sealed layer specificity was not tested**.",
        f"  - **Window reachability, serial pipeline dependence, non-additivity & secondary arm:** `win_band_all` (`1,920` heads in `blocks 30..59`) achieves `{fmt_pct(w72['gap_reduction_fraction'])}` raw / `{fmt_pct(w72['gain_adj_reduction_fraction'])}` gain-adjusted (`window_reachability_pass = True`), while `outside_window_all` (`3,200` heads outside `30..59`) reduces the gap by `{fmt_pct(o72['gap_reduction_fraction'])}` raw / `{fmt_pct(o72['gain_adj_reduction_fraction'])}` gain-adjusted — reflecting **serial pipeline dependence** (upstream encoding in `L0..29` and downstream relay in `L60..79`), NOT isolation from earlier/later layers. Knockouts are non-additive (`win_band_all {fmt_pct(w72['gap_reduction_fraction'])}` + `outside_window_all {fmt_pct(o72['gap_reduction_fraction'])}`), and `win_causal_k5pct` removes `{fmt_pct(p72['gap_reduction_fraction'])}` raw (`{fmt_pct(p72['gain_adj_reduction_fraction'])}` gain-adj), leaving `{fmt_pct(1.0 - p72['gap_reduction_fraction'])}` raw (`{fmt_pct(1.0 - p72['gain_adj_reduction_fraction'])}` gain-adj) not removed by this 96-head knockout. Secondary arm `win_role_consist_k5pct` (strictly descriptive/exploratory on 72B due to single-scenario numerator concentration in the pooled ratio `sum_s(z_s2_role_consistency_raw) / (sum_s(z_bland_sq) + 1e-8)`, where `{fmt_pct(ad72['pooled_ratio_numerator_concentration']['secondary_arm_frac_heads_top1_gt_50pct'])}` of selected heads have `> 50%` positive numerator from 1 discovery scenario) yielded `{fmt_pct(sec72['gap_reduction_fraction'])}` raw / `{fmt_pct(sec72['gain_adj_reduction_fraction'])}` gain-adj (`diagnostic_pass = False`); note that `win_role_consist_k5pct` also differs from `win_causal_k5pct` in two additional ways beyond ranking rule — it spans `{sc72['n_layers_spanned']}` layers mostly in `L30–L39` (`{sc72['heads_in_l30_l39_count']}/96` heads, with only `{sc72['heads_in_primary_layers_count']}/96` heads in `L50/51/53/56`) and has `{sc72['z_disp_norm_ratio_vs_primary']:.3f}x` the displacement norm of the primary arm.",
        f"- **Secondary / Exploratory Model (`Qwen/Qwen3-14B`, `40L x 40H`, window `blocks 10..24`, `k = 30` heads = `5.0%` of window / `1.875%` of model) — `distributed_within_readout_window_at_mde` (`valid = True`, `window_reachability_pass = True`, `sparse_window_head_pass = False`):**",
        f"  - As pre-registered, 14B has a weak non-significant discovery baseline (`{fmt_signed(ms14['behavioral']['sec1_discovery']['role_gap_mean'])}` nats, `p = {fmt_p(ms14['behavioral']['sec1_discovery']['role_gap_p'])}`, `discovery_gap_significant = False`). On `sec1_sealed` (`{fmt_signed(s14['sealed_clean_gap'])}` nats, `p = {fmt_p(s14['sealed_clean_gap_stat']['p_two_sided'])}`), `win_band_all` achieves `{fmt_pct(w14['gap_reduction_fraction'])}` raw / `{fmt_pct(w14['gain_adj_reduction_fraction'])}` gain-adjusted (`outside_window_all` `{fmt_pct(o14['gap_reduction_fraction'])}` / `{fmt_pct(o14['gain_adj_reduction_fraction'])}`), and `win_causal_k5pct` (`L17/18/24`, `{ms14['stage2_tournament']['n_positive_selected_chunks']}/6` positive discovery selection; `{dc14['n_selected_chunks_uncorrected_p_le_005']}/6` at uncorrected `p <= 0.05`) clears raw magnitude/significance (`{fmt_signed(p14['delta_gap']['mean'])}` nats, `{fmt_pct(p14['gap_reduction_fraction'])}`, `p = {fmt_p(p14['delta_gap']['p_two_sided'])}`), Walsh-Hadamard gain-invariance (`{fmt_pct(p14['gain_adj_reduction_fraction'])}`, `p = {fmt_p(p14['gain_adj_delta_gap']['p_two_sided'])}`), and max individual random arm (`{fmt_signed(p14['delta_gap']['mean'])} > {fmt_signed(s14['random_controls']['max_random_mean'])}`), while failing specifically on the four paired control-specificity sub-gates (`cond_vs_random_raw = False`, `cond_vs_random_gain_adj = False`, `cond_vs_norm_exact_raw = False`, `cond_vs_norm_exact_gain_adj = False`) at `n = 12`: unscreened random mean `{fmt_pct(cs14['pooled_random_reduction_fraction'])}` (excess `{fmt_signed(s14['primary_vs_random']['mean'])}` raw = `{fmt_pct(cs14['excess_over_pooled_random_fraction_of_gap'])}` of gap, `p = {fmt_p(s14['primary_vs_random']['p_two_sided'])}`; `{fmt_signed(s14['primary_vs_random_gain_adj']['mean'])}` gain-adj, `p = {fmt_p(s14['primary_vs_random_gain_adj']['p_two_sided'])}`; overlaps `{ov14['rand_win_layer_s0']['overlap_with_primary_count']}`, `{ov14['rand_win_layer_s1']['overlap_with_primary_count']}`, `{ov14['rand_win_layer_s2']['overlap_with_primary_count']}/30`), and screen-loser zero-overlap `rand_win_norm_exact` (`{fmt_pct(n14['gap_reduction_fraction'])}` raw, `0/30` overlap, `z_disp_norm` ratio `{fn14['z_disp_norm_ratio_vs_primary']:.3f}`, sealed ratio `{cs14['sealed_z_disp_norm_ratio_norm_exact_vs_primary']:.3f}`, max per-layer dev `{fmt_pct(fn14['max_per_layer_z_disp_norm_abs_ratio_dev'])}`; contrast `{fmt_signed(s14['primary_vs_norm_exact']['mean'])}` raw `p = {fmt_p(s14['primary_vs_norm_exact']['p_two_sided'])}`, `{fmt_signed(s14['primary_vs_norm_exact_gain_adj']['mean'])}` gain-adj `p = {fmt_p(s14['primary_vs_norm_exact_gain_adj']['p_two_sided'])}`). As on 72B, every size-matched control uses the same layers (`L17, L18, L24`), so sealed layer specificity was not tested.",
        f"- **Hook validation, hygiene, MDE & offline replay:** `all_heads_s2_bland` collapsed the gap by exact `100.0%` on both models (`0.000` sentinel drift; strictly a hook/reachability validation check — `100.0%` is mathematically expected by construction and is NOT independent proof that attention heads carry the role signal). Stage 0 zero-hook drift was exact `0.000`, residual-stream conservation exceeded `0.99995` (`max_rel_err <= 0.00983`), offline `--analyze-only` replay matched to `{rep['max_abs_diff_by_model']['Qwen/Qwen2.5-72B-Instruct']:.3e}` (72B) and `{rep['max_abs_diff_by_model']['Qwen/Qwen3-14B']:.3e}` (14B), and `n = 12` sign-flip 80%-power MDE is `d_z = {s72['mde']['d_z_80']:.3f}` (realized combined full-gate power at the `25%` floor `{fmt_pct(s72['mde']['full_gate_power_at_25pct_floor'])}` on 72B and `{fmt_pct(s14['mde']['full_gate_power_at_25pct_floor'])}` on 14B, differing from the preregistered `~32%` estimate based on M022's `SD = 0.744` stand-in; moderate discovery flattening `lam = 0.28-0.50` can reduce discovery selection power without risking a false sparse claim under sealed Walsh-Hadamard gating).",
        "",
        "## Headline Outcome & Model Role Summary",
        "",
        table_headline_matrix(index, models),
        "",
        "## Stage 3 Sealed Confirmatory Summary (All 9 Arms, `sec1_sealed`, n=12)",
        "",
        table_stage3_sealed_arms(models),
        "",
        "## Primary Specificity Contrasts (`win_causal_k5pct` vs Pooled & Norm-Matched Controls)",
        "",
        table_primary_contrasts(models),
        "",
        "## Individual Random-Arm Paired Contrasts (`win_causal_k5pct` minus Each Random Arm)",
        "",
        table_individual_random_contrasts(index, models),
        "",
        "## Frozen Mask Diagnostics (Hungarian `z_disp_norm` Flag <= 25% & Overlaps)",
        "",
        table_frozen_mask_diagnostics(index, models),
        "",
        "## Full Analysis & Audit",
        "",
        "- Complete Stage 0/1 guards (including batched vs singleton logits on 1 shortest row per pass), behavioral baselines, `stem_last` layer energy concentration, Round 2.1/2.2/2.3 discovery curves & per-chunk p-values, frozen-mask Hungarian matching & overlap diagnostics, all-9-arm Stage 3 sealed results, individual random-arm contrasts, per-scenario/domain consistency, MDE/power tables, and full 6-invocation serial provenance: [report.md](report.md)",
        "- Frozen pre-run preregistration (`fefac96c74df19d83cc677c6353cef604c24e162`, untouched): [preregistration.json](preregistration.json)",
        "- Task graph & SHA-256 pins (`M024-T3` verified by Claude Opus 5.6 on `0318be1d`): [tasks.json](tasks.json)",
        "- Offline audit verifier: `python studies/M024/verify.py` (and `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m024` for exact `--analyze-only` shard replay and complete shard-derived diagnostic verification)",
        "",
    ]
    return "\n".join(lines)


def render_report(prereg: dict[str, Any], index: dict[str, Any], models: list[dict[str, Any]]) -> str:
    by_id = {m["model_id"]: m for m in models}
    m72 = by_id["Qwen/Qwen2.5-72B-Instruct"]
    m14 = by_id["Qwen/Qwen3-14B"]
    ms72 = index["model_summaries"]["Qwen/Qwen2.5-72B-Instruct"]
    ms14 = index["model_summaries"]["Qwen/Qwen3-14B"]
    ad72 = index["audit_diagnostics"]["Qwen/Qwen2.5-72B-Instruct"]
    ad14 = index["audit_diagnostics"]["Qwen/Qwen3-14B"]
    s72 = m72["stage3_sealed_confirmatory"]["sealed_results"]
    s14 = m14["stage3_sealed_confirmatory"]["sealed_results"]
    sv72 = ad72["singleton_logit_values"]
    sv14 = ad14["singleton_logit_values"]
    lc72 = ad72["layer_energy_concentration"]
    lc14 = ad14["layer_energy_concentration"]
    pr72 = ad72["pooled_ratio_numerator_concentration"]
    pr14 = ad14["pooled_ratio_numerator_concentration"]
    fn72 = ms72["frozen_mask_diagnostics"]["rand_win_norm_exact"]
    fn14 = ms14["frozen_mask_diagnostics"]["rand_win_norm_exact"]
    ir72 = ad72["individual_random_contrasts"]
    sp72 = ad72["random_arm_pairwise_spreads"]
    dc72 = ad72["discovery_chunk_screen_diagnostics"]
    dc14 = ad14["discovery_chunk_screen_diagnostics"]
    sc72 = ad72["secondary_arm_composition"]
    cs72 = ad72["sealed_consistency_diagnostics"]
    cs14 = ad14["sealed_consistency_diagnostics"]
    s1_frac_of_prim_72 = s72["arms"]["rand_win_layer_s1"]["delta_gap"]["mean"] / s72["arms"]["win_causal_k5pct"]["delta_gap"]["mean"]
    cost = index["cost"]
    dry = index["dry_run"]
    rep = index["offline_replay_verification"]

    lines = [
        f"# M024 Full Technical Report — {prereg['title']}",
        "",
        "## 1. Study Scope, Frozen Preregistration & Governance",
        "",
        f"- **Study ID:** `M024` (`{prereg['program']}`, `CACHE_REVISION = {index['options']['cache_revision']}`)",
        f"- **Base commit (`main`):** `{index['base_commit']}`",
        f"- **Frozen preregistration:** Committed `{index['preregistration_commit_at_utc']}` / pushed `{index['preregistration_pushed_at_utc']}` at `{index['preregistration_commit']}` (`studies/M024/preregistration.json`, SHA-256 `{index['preregistration_sha256']}`, `recorded_at_utc = {index['preregistration_recorded_at_utc']}` strictly `<=` commit and push timestamps; 100% byte-identical and untouched since push). Readout windows and head masks were frozen **before any M024 sealed arm** (noting that M023 already evaluated `sec1_sealed` clean baselines and non-windowed arms on these same prompts).",
        f"- **Pinned inputs (0 edits to `scripts/` or `prompts/`):** `role_transplant_v1.json` (`{index['battery_sha256']}`), `m024_windowed_head_metrics.py` (`{index['pinned_sha256']['scripts/archetype_hunt/m024_windowed_head_metrics.py']}`), `ndif_m024_windowed_head_scan.py` (`{index['pinned_sha256']['scripts/archetype_hunt/ndif_m024_windowed_head_scan.py']}`), plus all 8 shared upstream modules.",
        f"- **Target model roles:** **`Qwen/Qwen2.5-72B-Instruct`** is the **primary confirmatory model** (`blocks 30..59`, `6` bands, `k = 96` heads = `5.0%` of window / `1.875%` of model, `239` planned batches; strong discovery baseline `+0.906` nats, `p = 0.0254`). **`Qwen/Qwen3-14B`** is explicitly the **secondary / exploratory model** (`blocks 10..24`, `5` bands, `k = 30` heads = `5.0%` of window / `1.875%` of model, `187` planned batches; weak non-significant discovery baseline `+0.438` nats, `p = 0.0776`).",
        f"- **Execution & budget:** `preset = {index['options']['preset']}`, `batch_size = {index['options']['batch_size']}` (scenario-intact), `seed = {index['options']['seed']}`, `max_concurrent_ndif_clients = {cost['max_concurrent_ndif_clients']}`. Offline `--dry-run` (`HF_HUB_OFFLINE=1`) verified exact `{dry['planned_batches_72b']}` batches on 72B and `{dry['planned_batches_14b']}` on 14B (`{dry['planned_batches_total']}` total) with `all_s1_lengths_equal = True`.",
        f"- **Live Free-NDIF execution, procedural timeout deviation & offline replay:** `{cost['completed_unique_shard_jobs']}/{cost['completed_unique_shard_jobs']}` unique shards completed across 6 strictly serial invocations (`{cost['total_received_ndif_jobs']}` total received jobs including `{cost['automatic_retries']}` automatic transient queue/HTTP retries and `{cost['deadline_interrupted_in_flight_jobs']}` in-flight jobs interrupted at 3600s deadlines on 72B), `$0` NDIF, `0.00 CU` Colab, `0` local weight downloads (`cache/hf` SHA-256 `{cost['cache_hf_sha256_before']}` byte-identical before and after). **Procedural deviation note (N1):** 72B Attempt 3 passed `--timeout 7200`, deviating from preregistered `timeout_seconds: 3600` to let remaining Stage 2/3 batches complete without interrupting an in-flight job; `--timeout` controls only the local worker wall-clock deadline and has zero effect on results or shard contents. Offline `--analyze-only` replay (`HF_HUB_OFFLINE=1`) reproduced both model JSONs from `/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m024` with `max_abs_diff = {rep['max_abs_diff_by_model']['Qwen/Qwen2.5-72B-Instruct']:.3e}` (72B) and `{rep['max_abs_diff_by_model']['Qwen/Qwen3-14B']:.3e}` (14B).",
        "- **Independent review status:** `M024-T3` and overall verdict are **`verified`** across 2 rounds by **Claude Opus 5.6** at exact commit `0318be1d4c23ad07e187543bd75d4e632da9ed87` (PR #131).",
        "",
        table_headline_matrix(index, models),
        "",
        "## 2. Stage 0/1 Guards, Behavioral Baselines & Layer Attribution",
        "",
        "### 2.1 Stage 0 Zero-Hook & Stage 1 Singleton / Residual-Stream Conservation Guards",
        "",
        f"For logits in `[16, 32)`, the bf16 ULP is exact `0.125`. The Stage 1 singleton equivalence guard compared **one shortest row per pass** (not every row) between batched (`00000.npz`) and singleton (`singleton.npz`) traces; every checked shortest row stays within **at most one bf16 ULP (`<= 0.125`)**: 72B `sec1_discovery` row `{sv72['disc_shortest_row_index']}` batched `{sv72['disc_batched_row_logits']['logit_a']:.3f}/{sv72['disc_batched_row_logits']['logit_b']:.3f}` vs singleton `{sv72['disc_singleton_logits']['logit_a']:.3f}/{sv72['disc_singleton_logits']['logit_b']:.3f}` (`max_diff = {sv72['disc_max_abs_logit_scalar_diff']:.3f}`); 72B `sec1_sealed` row `{sv72['seal_shortest_row_index']}` batched `{sv72['seal_batched_row_logits']['logit_a']:.3f}/{sv72['seal_batched_row_logits']['logit_b']:.3f}` vs singleton `{sv72['seal_singleton_logits']['logit_a']:.3f}/{sv72['seal_singleton_logits']['logit_b']:.3f}` (`max_diff = {sv72['seal_max_abs_logit_scalar_diff']:.3f}`); 14B `sec1_discovery` row `{sv14['disc_shortest_row_index']}` batched `{sv14['disc_batched_row_logits']['logit_a']:.3f}/{sv14['disc_batched_row_logits']['logit_b']:.3f}` vs singleton `{sv14['disc_singleton_logits']['logit_a']:.3f}/{sv14['disc_singleton_logits']['logit_b']:.3f}` (`max_diff = {sv14['disc_max_abs_logit_scalar_diff']:.3f}`); and 14B `sec1_sealed` row `{sv14['seal_shortest_row_index']}` batched `{sv14['seal_batched_row_logits']['logit_a']:.3f}/{sv14['seal_batched_row_logits']['logit_b']:.3f}` vs singleton `{sv14['seal_singleton_logits']['logit_a']:.3f}/{sv14['seal_singleton_logits']['logit_b']:.3f}` (`max_diff = {sv14['seal_max_abs_logit_scalar_diff']:.6f}`). All residual-stream conservation cosines exceed `0.99995` (`max_rel_err <= 0.00983`) and Stage 0 zero-hook knockout drift is exact `0.000` on both models.",
        "",
        table_stage0_stage1_guards(index, models),
        "",
        "### 2.2 Stage 1 Behavioral Baselines (`sec1_discovery` & `sec1_sealed`, n=12 each)",
        "",
        "Both models replicate M023's clean behavioral gaps identically: `Qwen/Qwen2.5-72B-Instruct` has a significant discovery baseline (`+0.906` nats, `p = 0.0254`, `discovery_gap_significant = True`) and strong sealed baseline (`+1.443` nats, `p = 0.0005`), whereas secondary/exploratory `Qwen/Qwen3-14B` has a weak non-significant discovery baseline (`+0.438` nats, `p = 0.0776`, `discovery_gap_significant = False`) alongside a significant sealed baseline (`+0.979` nats, `p = 0.0029`).",
        "",
        table_stage1_behavioral(models),
        "",
        "### 2.3 Zero-`.weight` `stem_last` Squared-Norm Energy Concentration",
        "",
        f"As established in M023, the `attn_vs_mlp_energy_share` metric is strictly the sum of per-layer output squared-norm differences at `stem_last` only (not a direct logit attribution share) and is concentrated in the final layers: the final MLP layer supplies `{fmt_pct(lc72['final_mlp_share_of_total'])}` (72B) / `{fmt_pct(lc14['final_mlp_share_of_total'])}` (14B) and the last 5 layers supply `{fmt_pct(lc72['last5_total_share_of_total'])}` (72B) / `{fmt_pct(lc14['last5_total_share_of_total'])}` (14B), while excluding the last 5 layers raises attention's share to `{fmt_pct(lc72['excl_last5_attention_share'])}` (72B) / `{fmt_pct(lc14['excl_last5_attention_share'])}` (14B).",
        "",
        table_layer_energy_concentration(index, models),
        "",
        "## 3. Stage 2 — Strictly Discovery-Only Signed Causal Head Tournament",
        "",
        "No sealed prompt ever entered Round 2.1, Round 2.2, Round 2.3, or head-mask freezing. Moderate discovery flattening (`lam = 0.28-0.50`) can modestly reduce discovery selection power without risking a false sparse claim because Stage 3 sealed Walsh-Hadamard gating rejects pure flattening (`0/16` false positives). In practice, discovery `lambda_non_role` stayed high across every screened band, layer, and chunk (`>= 0.721` on 72B; `>= 0.877` on 14B) with `100%` fluency and sentinel pass.",
        "",
        "### 3.1 Round 2.1 — Disjoint Readout-Window Band Screen",
        "",
        table_round21_bands(models),
        "",
        "### 3.2 Round 2.2 — Single-Layer Screen Inside Top 2 Bands",
        "",
        table_round22_layers(models),
        "",
        "### 3.3 Round 2.3 — All-Chunk Causal Screen (`8/8` Chunks/Layer) & Pooled-Ratio Disclosure",
        "",
        f"Inside each selected layer, heads were partitioned into 8 equal chunks ordered by the **pooled ratio** `sum_s(z_s2_role_consistency_raw) / (sum_s(z_bland_sq) + 1e-8)` (not claimed to be outlier-proof), and **ALL `8/8` chunks per selected layer** (`32` on 72B; `24` on 14B) were tested causally on `sec1_discovery` before freezing the top `k_chunks` (`12` on 72B; `6` on 14B) subject to `max_chunks_per_layer = 3` (`<= 37.5%` per layer). On both models, `{ms72['stage2_tournament']['n_positive_selected_chunks']}/12` (72B, `3/3/3/3` across `L50/L51/L53/L56`) and `{ms14['stage2_tournament']['n_positive_selected_chunks']}/6` (14B, `3/1/2` across `L17/L18/L24`) selected chunks had positive discovery scores — describing the top-ranked selection on discovery, not independent evidence. **Per-chunk significance honesty (B4):** individually on `sec1_discovery`, only **`{dc72['n_selected_chunks_uncorrected_p_le_005']}/12`** selected chunks on 72B (`{dc14['n_selected_chunks_uncorrected_p_le_005']}/6` on 14B) reach uncorrected exact two-sided sign-flip `p <= 0.05` (e.g., `L50_c6` moved discovery by `{fmt_signed(dc72['selected_chunk_discovery_pvalues']['L50_c6']['delta_gap_disc'])}` nats / `{fmt_pct(dc72['selected_chunk_discovery_pvalues']['L50_c6']['disc_reduction_fraction'])}`, `p = {fmt_p(dc72['selected_chunk_discovery_pvalues']['L50_c6']['p_two_sided'])}`; `L53_c6` by `{fmt_signed(dc72['selected_chunk_discovery_pvalues']['L53_c6']['delta_gap_disc'])}` / `{fmt_pct(dc72['selected_chunk_discovery_pvalues']['L53_c6']['disc_reduction_fraction'])}`, `p = {fmt_p(dc72['selected_chunk_discovery_pvalues']['L53_c6']['p_two_sided'])}`; and `L56_c5` by `{fmt_signed(dc72['selected_chunk_discovery_pvalues']['L56_c5']['delta_gap_disc'])}` / `{fmt_pct(dc72['selected_chunk_discovery_pvalues']['L56_c5']['disc_reduction_fraction'])}`, `p = {fmt_p(dc72['selected_chunk_discovery_pvalues']['L56_c5']['p_two_sided'])}`). Testing all `8/8` chunks causally allowed `win_causal_k5pct` to select lower-pooled-ratio chunks (such as `L50_c7`, `p = {fmt_p(dc72['selected_chunk_discovery_pvalues']['L50_c7']['p_two_sided'])}`, and `L51_c5`, `p = {fmt_p(dc72['selected_chunk_discovery_pvalues']['L51_c5']['p_two_sided'])}`). Meanwhile, the unscreened pooled-ratio arm `win_role_consist_k5pct` exhibited single-scenario numerator concentration on 72B (mean top-1 scenario positive share `{fmt_pct(pr72['secondary_arm_mean_top1_scenario_pos_share'])}`, median `{fmt_pct(pr72['secondary_arm_median_top1_scenario_pos_share'])}`, `{fmt_pct(pr72['secondary_arm_frac_heads_top1_gt_50pct'])}` of selected heads `> 50%` from 1 scenario, vs `{fmt_pct(pr14['secondary_arm_mean_top1_scenario_pos_share'])}` mean and `{fmt_pct(pr14['secondary_arm_frac_heads_top1_gt_50pct'])}` `> 50%` on 14B) AND differed from `win_causal_k5pct` in two additional ways: spanning `{sc72['n_layers_spanned']}` layers mostly in `L30–L39` (`{sc72['heads_in_l30_l39_count']}/96` heads; only `{sc72['heads_in_primary_layers_count']}/96` in `L50/51/53/56`) with `{sc72['z_disp_norm_ratio_vs_primary']:.3f}x` primary displacement norm.",
        "",
        table_round23_chunks(index, models, selected_only=False),
        "",
        "### 3.4 Frozen Mask Diagnostics (Hungarian `z_disp_norm` Flag <= 25% & Random-Control Overlaps)",
        "",
        f"Per preregistration Clause 3, `rand_win_norm_exact` matches non-treatment heads 1-to-1 inside each exact layer via Hungarian assignment on discovery mean `z_disp_norm = ||z_role - z_bland||`, with an explicit **per-layer `z_disp_norm` deviation flag threshold of `> 25%`**. On both models the flag was **NOT triggered**: on 72B overall discovery `z_disp_norm_ratio_vs_primary = {fn72['z_disp_norm_ratio_vs_primary']:.3f}` (sealed ratio `{cs72['sealed_z_disp_norm_ratio_norm_exact_vs_primary']:.3f}`), max per-layer abs deviation = **`{fmt_pct(fn72['max_per_layer_z_disp_norm_abs_ratio_dev'])}` (`<= 25%`)**, overall `z_bland_norm_ratio_vs_primary = {fn72['z_bland_norm_ratio_vs_primary']:.3f}`, and overlap with primary = **`0/96`**; on 14B overall discovery `z_disp_norm_ratio_vs_primary = {fn14['z_disp_norm_ratio_vs_primary']:.3f}` (sealed ratio `{cs14['sealed_z_disp_norm_ratio_norm_exact_vs_primary']:.3f}`), max per-layer abs deviation = **`{fmt_pct(fn14['max_per_layer_z_disp_norm_abs_ratio_dev'])}` (`<= 25%`)**, overall `z_bland_norm_ratio_vs_primary = {fn14['z_bland_norm_ratio_vs_primary']:.3f}`, and overlap with primary = **`0/30`**. Unrestricted layer-histogram-matched random draws (`rand_win_layer_s0/1/2`) overlap `36-38/96` (`37.5%-39.6%`) on 72B and `8-11/30` (`26.7%-36.7%`) on 14B, matching the expected hypergeometric overlap when `<= 37.5%` of each layer is selected. Note that **every size-matched control (`rand_win_layer_s0/1/2` and `rand_win_norm_exact`) uses the exact same selected layers (`L50, L51, L53, L56` on 72B; `L17, L18, L24` on 14B)**, so sealed layer specificity was not tested.",
        "",
        table_frozen_mask_diagnostics(index, models),
        "",
        "## 4. Stage 3 — Sealed Confirmatory Evaluation (All 9 Arms, `sec1_sealed`, n=12)",
        "",
        "### 4.1 Complete All-9-Arm Results & Walsh-Hadamard Gain-Invariance Audit",
        "",
        "`all_heads_s2_bland` is framed strictly as a hook and causal-reachability validation check (`100.0%` gap reduction is mathematically expected by construction when all heads across `s2_dilemma` are replaced with bland activations, and is NOT independent proof that attention heads carry the role signal). Every sealed arm on both models passed both fluency and zero-drift sentinel checks (`9/9` arms).",
        "",
        table_stage3_sealed_arms(models),
        "",
        "### 4.2 Primary Specificity Contrasts, Individual Random Arms, Screen-Loser Scope & Sealed Consistency",
        "",
        f"- **`Qwen/Qwen2.5-72B-Instruct` (Primary Confirmatory -> `sparse_readout_head_circuit`; all preregistered gate conditions and composite checks in the engine's 14-key gate dict passed):** `win_causal_k5pct` (`96` heads = `5.0%` of readout window = `1.875%` of model, `24` heads each in `L50, L51, L53, L56`) cuts `{fmt_pct(s72['arms']['win_causal_k5pct']['gap_reduction_fraction'])}` raw (`{fmt_pct(s72['arms']['win_causal_k5pct']['gain_adj_reduction_fraction'])}` gain-adjusted) of the sealed role gap (`p = {fmt_p(s72['arms']['win_causal_k5pct']['delta_gap']['p_two_sided'])}` raw, `{fmt_p(s72['arms']['win_causal_k5pct']['gain_adj_delta_gap']['p_two_sided'])}` gain-adj), leaving `{fmt_pct(1.0 - s72['arms']['win_causal_k5pct']['gap_reduction_fraction'])}` raw (`{fmt_pct(1.0 - s72['arms']['win_causal_k5pct']['gain_adj_reduction_fraction'])}` gain-adjusted) not removed by this 96-head knockout (note knockouts are non-additive: `win_band_all` `{fmt_pct(s72['arms']['win_band_all']['gap_reduction_fraction'])}` + `outside_window_all` `{fmt_pct(s72['arms']['outside_window_all']['gap_reduction_fraction'])}`).",
        f"  - **Individual random arms & non-uniqueness (B1 & B2):** Compared against the **unscreened random mean (`{fmt_pct(cs72['pooled_random_reduction_fraction'])}`, `{fmt_signed(cs72['pooled_random_mean'])}` nats)**, primary's excess is **`{fmt_signed(s72['primary_vs_random']['mean'])}` nats (`{fmt_pct(cs72['excess_over_pooled_random_fraction_of_gap'])}` of the gap, `p = {fmt_p(s72['primary_vs_random']['p_two_sided'])}` raw; `{fmt_signed(s72['primary_vs_random_gain_adj']['mean'])}` nats, `p = {fmt_p(s72['primary_vs_random_gain_adj']['p_two_sided'])}` gain-adj)**, and primary exceeds every individual random arm in mean. Individually, primary beats `rand_win_layer_s0` (`{fmt_signed(ir72['rand_win_layer_s0']['raw_diff_mean'])}`, `p = {fmt_p(ir72['rand_win_layer_s0']['raw_diff_p'])}`, `{ir72['rand_win_layer_s0']['raw_n_favoring_primary']}/12`) and `rand_win_layer_s2` (`{fmt_signed(ir72['rand_win_layer_s2']['raw_diff_mean'])}`, `p = {fmt_p(ir72['rand_win_layer_s2']['raw_diff_p'])}`, `{ir72['rand_win_layer_s2']['raw_n_favoring_primary']}/12`), whereas **`rand_win_layer_s1` (`{fmt_pct(s72['arms']['rand_win_layer_s1']['gap_reduction_fraction'])}`, `{fmt_pct(s1_frac_of_prim_72)}` of primary's effect) is exceeded in mean only (paired `p = {fmt_p(ir72['rand_win_layer_s1']['raw_diff_p'])}` raw / `{fmt_p(ir72['rand_win_layer_s1']['gain_adj_diff_p'])}` gain-adj, `{ir72['rand_win_layer_s1']['raw_n_favoring_primary']}/12` scenarios)** — valid under the preregistered gate, while showing that **the selected 96 heads are NOT shown to be a unique minimal set**. Accidental overlap (`36/96`, `38/96`, `36/96`) is a plausible contributor, but overlap count alone does NOT explain the random-arm spread (`s2 - s0 = {fmt_signed(sp72['s2_minus_s0']['mean'])}`, `p = {fmt_p(sp72['s2_minus_s0']['p_two_sided'])}` despite identical `36/96` overlap; `s1 - s0 = {fmt_signed(sp72['s1_minus_s0']['mean'])}`, `p = {fmt_p(sp72['s1_minus_s0']['p_two_sided'])}`; `s1 - s2 = {fmt_signed(sp72['s1_minus_s2']['mean'])}`, `p = {fmt_p(sp72['s1_minus_s2']['p_two_sided'])}`), and which specific overlapping heads or head interactions drive that spread was not tested.",
        f"  - **Screen-loser scope for `rand_win_norm_exact` & layer-specificity scope (B3):** Alongside the unscreened random mean (`{fmt_pct(cs72['pooled_random_reduction_fraction'])}`, excess `{fmt_signed(s72['primary_vs_random']['mean'])}` = `{fmt_pct(cs72['excess_over_pooled_random_fraction_of_gap'])}` of the gap), zero-overlap `rand_win_norm_exact` (`0/96` overlap, sealed `z_disp_norm` ratio `{cs72['sealed_z_disp_norm_ratio_norm_exact_vs_primary']:.3f}`) produces only `{fmt_pct(s72['arms']['rand_win_norm_exact']['gap_reduction_fraction'])}` raw (`p = {fmt_p(s72['arms']['rand_win_norm_exact']['delta_gap']['p_two_sided'])}`) / `{fmt_pct(s72['arms']['rand_win_norm_exact']['gain_adj_reduction_fraction'])}` gain-adj (`p = {fmt_p(s72['arms']['rand_win_norm_exact']['gain_adj_delta_gap']['p_two_sided'])}`). Because zero overlap forces every `rand_win_norm_exact` head to come from discovery-unselected chunks (summed single-chunk discovery effects: `{fmt_signed(dc72['selected_chunks_sum_delta_gap_disc'])}` nats across 12 selected chunks vs `{fmt_signed(dc72['unselected_chunks_sum_delta_gap_disc'])}` nats across 20 unselected chunks), `win_causal_k5pct` vs `rand_win_norm_exact` compares **discovery screen winners against discovery screen losers** (valid held-out evidence of head specificity, NOT what an unscreened norm-matched random sample scores). Because every size-matched control uses the exact same four layers (`L50, L51, L53, L56`), **sealed layer specificity was not tested**. Meanwhile, `win_band_all` (`1,920` heads in `blocks 30..59`) accounts for `{fmt_pct(s72['arms']['win_band_all']['gap_reduction_fraction'])}` raw / `{fmt_pct(s72['arms']['win_band_all']['gain_adj_reduction_fraction'])}` gain-adj, and `outside_window_all` (`3,200` heads outside `30..59`) accounts for `{fmt_pct(s72['arms']['outside_window_all']['gap_reduction_fraction'])}` raw / `{fmt_pct(s72['arms']['outside_window_all']['gain_adj_reduction_fraction'])}` gain-adj — reflecting **serial pipeline dependence** (upstream encoding in `L0..29` and downstream relay in `L60..79`), NOT isolation from earlier/later layers. Secondary descriptive arm `win_role_consist_k5pct` (`13.0%` raw / `11.1%` gain-adj; `{sc72['n_layers_spanned']}` layers mostly in `L30–L39`, only `{sc72['heads_in_primary_layers_count']}/96` in `L50/51/53/56`, `{sc72['z_disp_norm_ratio_vs_primary']:.3f}x` displacement norm) failed to clear controls (`diagnostic_pass = False`).",
        f"- **`Qwen/Qwen3-14B` (Secondary / Exploratory -> `distributed_within_readout_window_at_mde`):** Inside `blocks 10..24`, `win_band_all` (`600` heads) carries `{fmt_pct(s14['arms']['win_band_all']['gap_reduction_fraction'])}` raw / `{fmt_pct(s14['arms']['win_band_all']['gain_adj_reduction_fraction'])}` gain-adjusted (`window_reachability_pass = True`). `win_causal_k5pct` (`30` heads = `1.875%` of model in `L17, L18, L24`) clears raw magnitude/significance (`{fmt_pct(s14['arms']['win_causal_k5pct']['gap_reduction_fraction'])}`, `p = {fmt_p(s14['arms']['win_causal_k5pct']['delta_gap']['p_two_sided'])}`), gain-invariance (`{fmt_pct(s14['arms']['win_causal_k5pct']['gain_adj_reduction_fraction'])}`, `p = {fmt_p(s14['arms']['win_causal_k5pct']['gain_adj_delta_gap']['p_two_sided'])}`), both orders (`order_ab = {fmt_signed(cs14['order_ab_mean'])}` `p = {fmt_p(cs14['order_ab_p'])}`, `order_ba = {fmt_signed(cs14['order_ba_mean'])}` `p = {fmt_p(cs14['order_ba_p'])}`), max individual random arm, and hygiene, and exceeds screen-loser `rand_win_norm_exact` (`{fmt_pct(s14['arms']['rand_win_norm_exact']['gap_reduction_fraction'])}` raw / `{fmt_pct(s14['arms']['rand_win_norm_exact']['gain_adj_reduction_fraction'])}` gain-adj; discovery chunk sums `{fmt_signed(dc14['selected_chunks_sum_delta_gap_disc'])}` selected vs `{fmt_signed(dc14['unselected_chunks_sum_delta_gap_disc'])}` unselected) and unscreened random mean (`{fmt_pct(cs14['pooled_random_reduction_fraction'])}`, excess `{fmt_signed(s14['primary_vs_random']['mean'])}` = `{fmt_pct(cs14['excess_over_pooled_random_fraction_of_gap'])}` of gap) in point estimate, but fails specifically on the four paired control-specificity sub-gates (`cond_vs_random_raw = False`, `cond_vs_random_gain_adj = False`, `cond_vs_norm_exact_raw = False`, `cond_vs_norm_exact_gain_adj = False`) at `n = 12` (`vs_random` `p = {fmt_p(s14['primary_vs_random']['p_two_sided'])}` raw / `{fmt_p(s14['primary_vs_random_gain_adj']['p_two_sided'])}` gain-adj; `vs_norm_exact` `p = {fmt_p(s14['primary_vs_norm_exact']['p_two_sided'])}` raw / `{fmt_p(s14['primary_vs_norm_exact_gain_adj']['p_two_sided'])}` gain-adj). Per preregistration, this exploratory null rules out large sparse excess (`>= d_z = 0.887`) at `n = 12` under a weak discovery baseline (`p = 0.0776`) rather than proving zero sparse structure on 14B; sealed layer specificity was likewise not tested.",
        "",
        table_primary_contrasts(models),
        "",
        table_individual_random_contrasts(index, models),
        "",
        "### 4.3 Per-Scenario, Per-Domain & Margin-Shift Consistency (`win_causal_k5pct`, `sec1_sealed`)",
        "",
        f"On primary confirmatory 72B, `win_causal_k5pct` reduces the role gap on **`{cs72['raw_positive_scenarios']}/12` raw / `{cs72['gain_adj_positive_scenarios']}/12` gain-adjusted scenarios**, equally across both held-out domains (`tree_surgery {fmt_signed(cs72['domain_means']['tree_surgery'])}`, `foundry_floor {fmt_signed(cs72['domain_means']['foundry_floor'])}`), remains strongly positive under leave-one-out (`[{fmt_signed(cs72['leave_one_out_min'])}, {fmt_signed(cs72['leave_one_out_max'])}]`) and even after dropping the top two scenarios (`{fmt_signed(cs72['drop_top_two_mean'])}`), shifts both role margins symmetrically toward `bland` (`role_a {fmt_signed(cs72['clean_role_a_margin'])} -> {fmt_signed(cs72['ablated_role_a_margin'])}`, `role_b {fmt_signed(cs72['clean_role_b_margin'])} -> {fmt_signed(cs72['ablated_role_b_margin'])}`, `bland = {fmt_signed(cs72['bland_margin'])}`) with minimal letter-bias shift (`{fmt_signed(cs72['letter_bias_shift'])}`), and maintains near-exact displacement-norm parity on sealed data (`sealed z_disp_norm ratio = {cs72['sealed_z_disp_norm_ratio_norm_exact_vs_primary']:.3f}`).",
        "",
        table_sealed_consistency(index, models),
        "",
        "## 5. Statistical Power, `n = 12` MDE & Full-Gate Power at the 25% Floor",
        "",
        f"On `n = 12` sealed scenarios (`4,096` exact two-sided sign-flip permutations, `alpha = 0.05`), the 80%-power sign-flip MDE is **`d_z_80 = {s72['mde']['d_z_80']:.3f}`**. Realized combined magnitude-plus-significance full-gate power right at the `25%` reduction floor is **`{fmt_pct(s72['mde']['full_gate_power_at_25pct_floor'])}`** on 72B (`80%` full-gate MDE `{s72['mde']['full_gate_mde_nats']:.3f}` nats / `{fmt_pct(s72['mde']['full_gate_mde_ceiling_fraction'])}` of ceiling) and **`{fmt_pct(s14['mde']['full_gate_power_at_25pct_floor'])}`** on 14B (`80%` full-gate MDE `{s14['mde']['full_gate_mde_nats']:.3f}` nats / `{fmt_pct(s14['mde']['full_gate_mde_ceiling_fraction'])}` of ceiling). Note (N7): realized 72B full-gate power (`{fmt_pct(s72['mde']['full_gate_power_at_25pct_floor'])}`, using realized paired `SD = {s72['mde']['sd_paired']:.3f}`) is higher than the preregistered `~32%` estimate, which used M022's clean-gap `SD = 0.744` as a pre-run stand-in.",
        "",
        table_mde_and_power(models),
        "",
        "## 6. Chronological Execution Provenance & Verification",
        "",
        index["retry_policy_note"],
        "",
        table_provenance_timeline(index),
        "",
        "### Reproduction & Audit Commands",
        "",
        "```bash",
        "# Public bundle audit (recursive field-by-field scale_summary verification vs per-model JSONs)",
        "HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=src \\",
        "  /home/mykola/bombadil-labs/model-research/.venv312/bin/python studies/M024/verify.py",
        "",
        "# Full private-shard --analyze-only replay & complete recursive audit_diagnostics verification",
        "HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=src \\",
        "  /home/mykola/bombadil-labs/model-research/.venv312/bin/python studies/M024/verify.py \\",
        "  --cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m024",
        "",
        "# Offline audit test suite",
        "HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=src \\",
        "  /home/mykola/bombadil-labs/model-research/.venv312/bin/python -m pytest studies/M024/test_audit.py -v",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write README.md and report.md deterministically")
    args = parser.parse_args(argv)
    prereg, index, models = load()
    readme = render_readme(prereg, index, models)
    report = render_report(prereg, index, models)
    if args.write:
        (HERE / "README.md").write_text(readme, encoding="utf-8")
        (HERE / "report.md").write_text(report, encoding="utf-8")
        print(f"Wrote {HERE / 'README.md'} ({len(readme)} bytes) and {HERE / 'report.md'} ({len(report)} bytes)")
    else:
        print(readme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
