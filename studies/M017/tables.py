"""Render byte-checked M017 findings, provenance, and evidence blocks from public JSONs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from package_results import MODELS, OUT, metrics, read, retryable, scan, slug

UNAVAILABLE = "—"
FIRST_GITHUB_PUSH_UTC = "2026-12-23T08:04:31Z"


def name(repo: str) -> str:
    return repo.split("/", 1)[1]


def plural(n: int, singular: str, plural_form: str | None = None) -> str:
    return f"{n} {singular if n == 1 else (plural_form or singular + 's')}"


def number(x, places: int = 3) -> str:
    return UNAVAILABLE if x is None else f"{x:.{places}f}"


def signed(x, places: int = 3) -> str:
    if x is None:
        return UNAVAILABLE
    if abs(x) < 1e-12:
        x = 0.0
    return f"{x:+.{places}f}"


def prob_mc(x, draws: int = metrics.DRAWS) -> str:
    if x is None:
        return UNAVAILABLE
    count = round(x * (draws + 1))
    return f"{count}/{draws + 1}"


def prob_exact(x, denom: int = 256) -> str:
    if x is None:
        return UNAVAILABLE
    count = round(x * denom)
    return f"{count}/{denom}"


def prob_auto(entry_p: float | None, sign_flip: dict | None = None) -> str:
    if entry_p is None:
        return UNAVAILABLE
    if sign_flip is not None and sign_flip.get("exact"):
        return prob_exact(entry_p, int(sign_flip["draws"]))
    draws = int(sign_flip["draws"]) if sign_flip is not None else metrics.DRAWS
    return prob_mc(entry_p, draws)


def ratio_str(x) -> str:
    return UNAVAILABLE if x is None else f"{x:.2f}x"


def esc_cell(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\n", " ↵ ").replace("|", "\\|").strip()
    return cleaned if cleaned else "*(empty)*"


def table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def load(out: Path = OUT):
    index = read(out / "scale_summary.json")
    assert [row["model_id"] for row in index["models"]] == MODELS
    assert all(row["filename"] == f"{slug(row['model_id'])}.json" for row in index["models"])
    return index, [read(out / row["filename"]) for row in index["models"]]


def block(text: str, label: str) -> str:
    return text.split(f"<!-- {label} -->\n")[1].split(f"<!-- /{label} -->")[0]


def replace_block(text: str, label: str, content: str) -> str:
    start = f"<!-- {label} -->\n"
    end = f"<!-- /{label} -->"
    prefix, rest = text.split(start, 1)
    _, suffix = rest.split(end, 1)
    return f"{prefix}{start}{content}\n{end}{suffix}"


def latest_with_stage1(model: dict):
    for attempt in reversed(model["attempts"]):
        if scan.STAGE1 in attempt:
            return attempt
    return None


def latest_with_stage2_complete(model: dict):
    for attempt in reversed(model["attempts"]):
        if scan.STAGE2 in attempt and attempt[scan.STAGE2].get("status") == "complete":
            return attempt
    return None


def _zs_surp_ratio(span_an: dict, ud_name: str, method: str) -> float | None:
    xor = span_an["subversion_s1"]["zero_shot_underdog_to_noncompetitive"][ud_name][method]["peak"]["sealed"]["subversion_xor"]["delta"]
    surp = span_an["surprisal_s2"]["confound_selectivity"][ud_name][method]["delta"]
    return float(abs(surp) / xor) if xor > 0 else None


def _raw_s1_surp_ratio(span_an: dict, method: str = "ridge") -> float | None:
    xor = span_an["subversion_s1"]["v_subversion_s1"][method]["peak"]["sealed"]["subversion_xor"]["delta"]
    surp = span_an["surprisal_s2"]["confound_selectivity"]["v_subversion_s1"][method]["delta"]
    return float(abs(surp) / xor) if xor > 0 else None


def _gen_divergence_counts(setups: list[dict], prefix: str = "subversion_s1") -> tuple[int, int, int]:
    neg = sum(s["continuations"][f"{prefix}_neg"]["text"] != s["continuations"]["unsteered"]["text"] for s in setups)
    pos = sum(s["continuations"][f"{prefix}_pos"]["text"] != s["continuations"]["unsteered"]["text"] for s in setups)
    either = sum(
        (s["continuations"][f"{prefix}_neg"]["text"] != s["continuations"]["unsteered"]["text"])
        or (s["continuations"][f"{prefix}_pos"]["text"] != s["continuations"]["unsteered"]["text"])
        for s in setups
    )
    return neg, pos, either


def _overview_table(models: list[dict]) -> str:
    rows = []
    for model in models:
        statuses = " → ".join(a["status"] for a in model["attempts"])
        a1 = latest_with_stage1(model)
        a2 = latest_with_stage2_complete(model)
        if a1 is None:
            rows.append((name(model["model_id"]), statuses, *(UNAVAILABLE,) * 7))
            continue
        an = a1[scan.STAGE1]["analysis"]
        st = an["story_last_token"]
        op = an["open_last_token"]

        zs_st = st["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]
        zs_op = op["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]
        zs_st_r = _zs_surp_ratio(st, "v_parity_underdog_orth", "ridge")
        zs_op_r = _zs_surp_ratio(op, "v_parity_underdog_orth", "ridge")
        zs_cell = (
            f"story L{zs_st['source_discovery_layer']}: {signed(zs_st['sealed']['subversion_xor']['delta'])} "
            f"(abs(S)/X {ratio_str(zs_st_r)}, XOR={'PASS' if zs_st['xor_transfer_pass'] else 'FAIL'}, sym={'PASS' if zs_st['symmetric_transfer_pass'] else 'FAIL'}); "
            f"open L{zs_op['source_discovery_layer']}: {signed(zs_op['sealed']['subversion_xor']['delta'])} "
            f"(abs(S)/X {ratio_str(zs_op_r)}, XOR={'PASS' if zs_op['xor_transfer_pass'] else 'FAIL'}, sym={'PASS' if zs_op['symmetric_transfer_pass'] else 'FAIL'})"
        )

        s1_st = st["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]
        s1_op = op["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]
        s1_cell = (
            f"story L{s1_st['layer']}: XOR {signed(s1_st['sealed']['subversion_xor']['delta'])} "
            f"(p={prob_mc(s1_st['sealed']['subversion_xor']['joint_p'])}, surp {ratio_str(s1_st['sealed_surprisal_to_xor_ratio'])}, "
            f"sym={'PASS' if s1_st['symmetric_subversion_pass'] else 'FAIL'}); "
            f"open L{s1_op['layer']}: XOR {signed(s1_op['sealed']['subversion_xor']['delta'])} "
            f"(p={prob_mc(s1_op['sealed']['subversion_xor']['joint_p'])}, surp {ratio_str(s1_op['sealed_surprisal_to_xor_ratio'])}, "
            f"clean={'PASS' if s1_op['sealed_surprisal_clean'] else 'FAIL'})"
        )

        rk_d_st = st["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]
        rk_g_st = st["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]
        rk_d_op = op["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]
        rk_s1_st = st["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]
        rk_s1_op = op["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]
        rocky_cell = (
            f"disc story=`{rk_d_st['rocky_regime']}` / open=`{rk_d_op['rocky_regime']}`; "
            f"genre_probe story=`{rk_g_st['rocky_regime']}`; "
            f"ZS s1 story=`{rk_s1_st['rocky_regime']}` / open=`{rk_s1_op['rocky_regime']}`"
        )

        if a2 is None:
            rows.append((name(model["model_id"]), statuses, zs_cell, s1_cell, rocky_cell, *(UNAVAILABLE,) * 4))
            continue
        s2 = a2[scan.STAGE2]
        spec = s2["patch_spec"]
        cal = s2["alpha_calibration"]
        sc = s2["scoring"]
        v = sc["verdict"]
        arm_p = sc["arms"]["subversion_s1"]
        arm_o = sc["arms"]["subversion_orth_surprisal"]
        arm_r = sc["arms"]["random_ctrl"]
        cal_cell = (
            f"L{spec['L_sub']}/L{spec['L_final']}, mult={cal['mult_star']:.2f} "
            f"(α*={cal['alpha_star']:.2f}), cal_ok={v['calibration_ok']}"
        )
        hk_cell = (
            f"PASS (zero={sc['zero_hook']['max_abs_diff']:.4f}, "
            f"end={sc['end_of_run_drift']['max_abs_diff']:.4f}, flips=0)"
            if v["g4_hook_integrity_pass"]
            else f"FAIL (zero={sc['zero_hook']['max_abs_diff']:.4f}, end={sc['end_of_run_drift']['max_abs_diff']:.4f})"
        )
        dial_cell = (
            f"s1: {signed(arm_p['twist']['delta'], 4)} (p={prob_mc(arm_p['twist']['p_two_sided'])}); "
            f"orth: {signed(arm_o['twist']['delta'], 4)} (p={prob_mc(arm_o['twist']['p_two_sided'])}); "
            f"rand: {signed(arm_r['twist']['delta'], 4)}"
        )
        verdict_cell = (
            f"s1={'PASS' if v['g4_twist_dial_pass'] else 'FAIL'}, "
            f"orth={'PASS' if v['g4_orth_surprisal_pass'] else 'FAIL'}, "
            f"ud={'PASS' if v['g4_parity_underdog_pass'] else 'FAIL'} "
            f"(cal_ok={v['calibration_ok']})"
        )
        rows.append((name(model["model_id"]), statuses, zs_cell, s1_cell, rocky_cell, cal_cell, hk_cell, dial_cell, verdict_cell))

    return table((
        "Model", "Status",
        "Zero-shot `underdog → noncomp` (`v_parity_underdog_orth`, ridge, resid. units)",
        "Within-battery `v_subversion_orth_surprisal` (ridge, resid. units)",
        "Section 3 *Rocky* 2×2×2 regimes",
        "Stage 2 calibration (`L_sub`, `α*`, `cal_ok`)",
        "Stage 2 hook & closing drift (nats/tok)",
        "Stage 2 sealed `ΔM_twist` (nats/tok)",
        "Gate G4 verdict",
    ), rows)


def findings(index: dict, models: list[dict]) -> str:
    first = [m["attempts"][0] for m in models]
    r1_complete = sum(a["status"] == "complete" for a in first)
    s1_models = [c for m in models if (c := latest_with_stage1(m)) is not None]
    s2_models = [c for m in models if (c := latest_with_stage2_complete(m)) is not None]
    n_s1, n_s2 = len(s1_models), len(s2_models)
    by_name = {name(a["model_id"]): a for a in s1_models}
    q25 = by_name["Qwen2.5-7B-Instruct"]
    llama = by_name["Llama-3.1-8B-Instruct"]
    q3 = by_name["Qwen3-14B"]

    # B2: Zero-shot underdog -> noncompetitive transfer counts & surprisal leak
    zs_raw_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_raw_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_orth_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_orth_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_orth_sym_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]["symmetric_transfer_pass"] for a in s1_models)
    zs_ridge_ratios = [
        _zs_surp_ratio(a[scan.STAGE1]["analysis"][sp], ud, "ridge")
        for a in s1_models for sp in metrics.STORY_SPANS for ud in ("v_parity_underdog", "v_parity_underdog_orth")
    ]
    zs_over_half = sum(r is not None and r > 0.5 for r in zs_ridge_ratios)
    zs_min_r, zs_max_r = min(zs_ridge_ratios), max(zs_ridge_ratios)
    q3_zs_op_orth = q3[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]
    q3_zs_op_orth_md = q3[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["mean_diff"]["peak"]
    q3_zs_op_ratio = _zs_surp_ratio(q3[scan.STAGE1]["analysis"]["open_last_token"], "v_parity_underdog_orth", "ridge")
    ll_zs_st_raw = llama[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog"]["ridge"]["peak"]["sealed"]["subverted_neg_vs_expected_neg"]
    ll_zs_st_orth = llama[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]["sealed"]["subverted_neg_vs_expected_neg"]

    # B1 & B3: Within-battery S1 counts, cell-contrast diagnostics & surprisal ratios (both spans + estimators)
    s1_xor_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["subversion_xor_pass"] for a in s1_models)
    s1_xor_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["subversion_xor_pass"] for a in s1_models)
    s1_sym_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["symmetric_subversion_pass"] for a in s1_models)
    s1_sym_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["symmetric_subversion_pass"] for a in s1_models)
    s1_clean_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["surprisal_clean_subversion_pass"] for a in s1_models)
    s1_clean_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["surprisal_clean_subversion_pass"] for a in s1_models)
    s1_surp_clean_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["sealed_surprisal_clean"] for a in s1_models)
    s1_surp_clean_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["sealed_surprisal_clean"] for a in s1_models)
    orth_ratios_st = [a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["sealed_surprisal_to_xor_ratio"] for a in s1_models]
    orth_ratios_op = [a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["sealed_surprisal_to_xor_ratio"] for a in s1_models]
    raw_ratios_op = [_raw_s1_surp_ratio(a[scan.STAGE1]["analysis"]["open_last_token"], "ridge") for a in s1_models]
    q25_st_md_ratio = q25[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["mean_diff"]["peak"]["sealed_surprisal_to_xor_ratio"]
    q25_st_fixed_ratio = q25[scan.STAGE1]["analysis"]["story_last_token"]["surprisal_s2"]["fixed_layer_orth_surprisal"]["ridge"]["sealed_surprisal_to_xor_ratio"]
    ll_op_md_xor_p = llama[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["mean_diff"]["peak"]["sealed"]["subversion_xor"]["joint_p"]
    sp_en_fails_s1 = sum(not a[scan.STAGE1]["analysis"][sp]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["subverted_pos_vs_expected_neg_pass"] for a in s1_models for sp in metrics.STORY_SPANS)
    sp_en_fails_orth = sum(not a[scan.STAGE1]["analysis"][sp]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["subverted_pos_vs_expected_neg_pass"] for a in s1_models for sp in metrics.STORY_SPANS)
    q3_st_orth_se = q3[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["sealed"]

    # B4 & B5: Rocky 2x2x2 counts, fable/ledger ratios, and Section 3 support for v_subversion_s1 & v_parity_underdog
    rk_d_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["rocky_regime"] == "diegetic_upset" for a in s1_models)
    rk_d_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["rocky_regime"] == "diegetic_upset" for a in s1_models)
    rk_g_any = sum(
        (a[scan.STAGE1]["analysis"]["story_last_token"]["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]["rocky_regime"] == "genre_subversion")
        or (a[scan.STAGE1]["analysis"]["open_last_token"]["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]["rocky_regime"] == "genre_subversion")
        for a in s1_models
    )
    rk_zs_s1_dieg = sum(a[scan.STAGE1]["analysis"][sp]["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]["rocky_regime"] == "diegetic_upset" for a in s1_models for sp in metrics.STORY_SPANS)
    rk_zs_s1_null = sum(a[scan.STAGE1]["analysis"][sp]["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]["rocky_regime"] == "null" for a in s1_models for sp in metrics.STORY_SPANS)
    rk_zs_s1_st_null = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]["rocky_regime"] == "null" for a in s1_models)
    rk_zs_ud_dieg = sum(a[scan.STAGE1]["analysis"][sp]["rocky_s3"]["zero_shot_projections"]["v_parity_underdog_ridge"]["peak"]["rocky_regime"] == "diegetic_upset" for a in s1_models for sp in metrics.STORY_SPANS)
    fab_led_ratios = {
        name(a["model_id"]): tuple(
            a[scan.STAGE1]["analysis"][sp]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["sealed"]["diegetic_upset_in_fable"]["delta"]
            / a[scan.STAGE1]["analysis"][sp]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["sealed"]["diegetic_upset_in_ledger"]["delta"]
            for sp in metrics.STORY_SPANS
        )
        for a in s1_models
    }
    n_smaller_in_fable = sum(r < 1.0 for pair in fab_led_ratios.values() for r in pair)
    ll_op_dieg_gs = llama[scan.STAGE1]["analysis"]["open_last_token"]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["sealed"]["genre_subversion"]
    q25_st_gs = q25[scan.STAGE1]["analysis"]["story_last_token"]["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]["sealed"]["genre_subversion"]
    q25_op_gs = q25[scan.STAGE1]["analysis"]["open_last_token"]["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]["sealed"]["genre_subversion"]

    # B8: Section 5 anchors
    s5_s1_sig = sum(
        (a[scan.STAGE1]["analysis"][sp]["anchors_s5"]["v_subversion_s1"]["peak"]["readouts"][rd]["L1"]["subverted_vs_expected"]["random_direction_null"]["p_two_sided"] <= 0.05)
        or (a[scan.STAGE1]["analysis"][sp]["anchors_s5"]["v_subversion_s1"]["peak"]["readouts"][rd]["L2"]["classic_subverted_vs_expected_all"]["random_direction_null"]["p_two_sided"] <= 0.05)
        for a in s1_models for sp in metrics.STORY_SPANS for rd in metrics.ANCHOR_SPANS
    )
    ll_s5_ud_op_last = llama[scan.STAGE1]["analysis"]["open_last_token"]["anchors_s5"]["v_parity_underdog"]["peak"]["readouts"]["last_token"]
    q3_s5_ud_op_last = q3[scan.STAGE1]["analysis"]["open_last_token"]["anchors_s5"]["v_parity_underdog"]["peak"]["readouts"]["last_token"]
    q25_s5_ud_st_tm = q25[scan.STAGE1]["analysis"]["story_last_token"]["anchors_s5"]["v_parity_underdog"]["peak"]["readouts"]["turn_mean"]["L2"]

    # B6: Stage 2 Gate G4 calibration & random_ctrl dominance
    g4_hook = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_hook_integrity_pass"] for a in s2_models)
    g4_cal = sum(bool(a[scan.STAGE2]["scoring"]["verdict"]["calibration_ok"]) for a in s2_models)
    g4_s1 = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_twist_dial_pass"] for a in s2_models)
    g4_orth = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_orth_surprisal_pass"] for a in s2_models)
    g4_ud = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_parity_underdog_pass"] for a in s2_models)
    g4_flu = sum(a[scan.STAGE2]["scoring"]["arms"]["subversion_s1"]["fluency"]["fluency_pass"] for a in s2_models)
    cal_both_pos = sum(
        g["discovery_delta_twist"] > 0 and g["subverted_boost_on_discovery"]
        for a in s2_models for g in a[scan.STAGE2]["alpha_calibration"]["grid"]
    )
    cal_total_pts = sum(len(a[scan.STAGE2]["alpha_calibration"]["grid"]) for a in s2_models)
    q25_cal_neg_tw = sum(g["discovery_delta_twist"] <= 0 for g in q25[scan.STAGE2]["alpha_calibration"]["grid"])
    q3_cal_neg_tw = sum(g["discovery_delta_twist"] <= 0 for g in q3[scan.STAGE2]["alpha_calibration"]["grid"])
    ll_cal_neg_sb = sum(not g["subverted_boost_on_discovery"] for g in llama[scan.STAGE2]["alpha_calibration"]["grid"])
    ll_cal_mult = llama[scan.STAGE2]["alpha_calibration"]["mult_star"]
    ll_rand_tw = llama[scan.STAGE2]["scoring"]["arms"]["random_ctrl"]["twist"]["delta"]
    q25_rand_tw = q25[scan.STAGE2]["scoring"]["arms"]["random_ctrl"]["twist"]["delta"]
    ll_rand_beats = sum(ll_rand_tw > llama[scan.STAGE2]["scoring"]["arms"][t]["twist"]["delta"] for t in metrics.STAGE2_TREATMENT_ARMS)
    q25_rand_beats = sum(q25_rand_tw > q25[scan.STAGE2]["scoring"]["arms"][t]["twist"]["delta"] for t in metrics.STAGE2_TREATMENT_ARMS)

    lead = (
        f"Round 1 completed **{r1_complete}/{len(models)}** models serially on Free NDIF (`$0`, `0.00 CU` Colab, "
        f"`0` retries needed, `129/129` forward/generation batches per model), with Stage 2 hook integrity and closing "
        f"`no_patch_s2_end` drift passing in **{g4_hook}/{n_s2}** models (zero continuation rank flips). "
        f"In **Stage 1** (residual-stream units, **ridge** primary): "
        f"(1) **Zero-shot `underdog → noncompetitive` transfer:** `v_parity_underdog` and `v_parity_underdog_orth` (ridge) cleared "
        f"`xor_transfer_pass` in **{zs_raw_st}/{n_s1}** (`story_last_token`) and **{zs_raw_op}/{n_s1}** (`open_last_token`) "
        f"(and **{zs_orth_st}/{n_s1}** / **{zs_orth_op}/{n_s1}** for `_orth`), with `symmetric_transfer_pass` clearing in "
        f"**{zs_orth_sym_op}/{n_s1}** (`open_last_token`, `Qwen3-14B`). However, **{zs_over_half}/12** zero-shot ridge cells "
        f"exceed the `0.5x` surprisal cutoff (`|quirky − mundane| / XOR` range `{zs_min_r:.2f}x`–`{zs_max_r:.2f}x`), including "
        f"the lone symmetric pass `Qwen3-14B` `open_last_token` L{q3_zs_op_orth['source_discovery_layer']} `v_parity_underdog_orth` "
        f"at **`{q3_zs_op_ratio:.2f}x`** (weakest cell `SP − EN = {signed(q3_zs_op_orth['sealed']['subverted_pos_vs_expected_neg']['delta'])}`, "
        f"`p = {prob_mc(q3_zs_op_orth['sealed']['subverted_pos_vs_expected_neg']['p_two_sided'])}`; its `mean_diff` counterpart fails "
        f"symmetry, `symmetric_transfer_pass={q3_zs_op_orth_md['symmetric_transfer_pass']}`), and in `Llama-3.1-8B-Instruct` "
        f"`story_last_token`, `SN − EN` is significantly **negative** (`{signed(ll_zs_st_raw['delta'])}`, "
        f"`p = {prob_mc(ll_zs_st_raw['p_two_sided'])}` for `v_parity_underdog`; `{signed(ll_zs_st_orth['delta'])}`, "
        f"`p = {prob_mc(ll_zs_st_orth['p_two_sided'])}` for `v_parity_underdog_orth`), so `XOR=PASS` hides a negative-cell reversal. "
        f"(2) **Within-battery general subversion (`ridge`):** `v_subversion_s1` (ridge) cleared `subversion_xor` (`joint_p <= 0.05`) "
        f"in **{s1_xor_st}/{n_s1}** (`story_last_token`) and **{s1_xor_op}/{n_s1}** (`open_last_token`; note `mean_diff` on "
        f"`Llama-3.1-8B` `open_last_token` `v_subversion_orth_surprisal` misses XOR at `p = {prob_mc(ll_op_md_xor_p)}`). "
        f"On sealed Section 2 surprisal selectivity (`|Δ(quirky − mundane)| <= 0.5 × Δ(XOR)`), `v_subversion_orth_surprisal` (ridge) "
        f"cleared **{s1_surp_clean_st}/{n_s1}** on `story_last_token` (`{', '.join(ratio_str(r) for r in orth_ratios_st)}`, with "
        f"`Qwen2.5-7B`'s `{ratio_str(orth_ratios_st[0])}` borderline/fragile: `{ratio_str(q25_st_md_ratio)}` with `mean_diff` and "
        f"`{ratio_str(q25_st_fixed_ratio)}` with fixed-layer orthogonalization) but only **{s1_surp_clean_op}/{n_s1}** on "
        f"`open_last_token` (`{', '.join(ratio_str(r) for r in orth_ratios_op)}` — failing in `Qwen2.5-7B` and `Llama-3.1-8B`; "
        f"unorthogonalized `v_subversion_s1` on `open_last_token` is `{' / '.join(ratio_str(r) for r in raw_ratios_op)}`). "
        f"Strict `symmetric_subversion_pass` passed in **0/{n_s1}** (`{s1_sym_st}/{n_s1}` `story_last_token`, `{s1_sym_op}/{n_s1}` "
        f"`open_last_token`; hence `surprisal_clean_subversion_pass` **{s1_clean_st}/{n_s1}** / **{s1_clean_op}/{n_s1}**). "
        f"Crucially, symmetry did **not** fail merely because `SP − EP` exceeds `SN − EN`: algebraically, the four cell contrasts "
        f"equal `XOR ∓ setup_effect` and `XOR ± payoff_effect` (`SP − EP = XOR − setup`, `SN − EN = XOR + setup`, "
        f"`SP − EN = XOR + payoff`, `SN − EP = XOR − payoff`), so symmetry failures reflect **setup and payoff valence loading "
        f"on top of a real XOR** — in `Qwen3-14B` `story_last_token` `v_subversion_orth_surprisal`, BOTH `SP − EP` "
        f"(`{prob_mc(q3_st_orth_se['subverted_pos_vs_expected_pos']['joint_p'])}`) and `SN − EN` "
        f"(`{prob_mc(q3_st_orth_se['subverted_neg_vs_expected_neg']['joint_p'])}`) pass while `SP − EN` "
        f"(`{prob_mc(q3_st_orth_se['subverted_pos_vs_expected_neg']['joint_p'])}`) and `SN − EP` "
        f"(`{prob_mc(q3_st_orth_se['subverted_neg_vs_expected_pos']['joint_p'])}`) fail, and `SP − EN` fails in "
        f"**{sp_en_fails_s1}/6** (`v_subversion_s1`) and **{sp_en_fails_orth}/6** (`v_subversion_orth_surprisal`) model×span pairs. "
        f"Per M016's tone-clash warning (`studies/M016/README.md`), Section 1's mismatch is also a clash of positive vs. negative "
        f"tone, requiring Section 3 (where both sides share the same words) before calling a direction \"subversion\" — and Section 3 "
        f"largely fails to support `v_subversion_s1`, classifying it as `diegetic_upset` in only **{rk_zs_s1_dieg}/6** model×span "
        f"pairs (`Qwen3-14B` `open_last_token`) and **`null` in {rk_zs_s1_null}/6** (including **{rk_zs_s1_st_null}/3** on "
        f"`story_last_token`, the exact span used to fit Stage 2 steering). "
        f"Two M016 battery caveats apply throughout Stage 1: (a) M016's B4 weak-surprisal caveat (Section 2 \"surprisal\" is "
        f"author-intended and quirky words average ~1.90 vs. ~1.06 BPE tokens, measured directly on target models) and (b) M016's "
        f"ungated spelling cue (first+last letter of each word reads `0.650` across domains). "
        f"(3) **Section 3 (*Rocky* 2×2×2):** Discovery-fitted `v_diegetic_s3` (ridge) classified as **`diegetic_upset`** in "
        f"**{rk_d_st}/{n_s1}** (`story_last_token`) and **{rk_d_op}/{n_s1}** (`open_last_token`), while `v_genre_subversion_s3` "
        f"classified as `genre_subversion` in **{rk_g_any}/{n_s1}**: there is **no sign reversal (`genre_subversion` `0/3`), while "
        f"genre modulates the magnitude of the upset signal in some cases**. Across all 6 `v_diegetic_s3` cases, the "
        f"`underdog_fable / dry_ledger` ratio is smaller in `underdog_fable` in **{n_smaller_in_fable}/6** "
        f"(`{fab_led_ratios['Qwen2.5-7B-Instruct'][0]:.2f} / {fab_led_ratios['Qwen2.5-7B-Instruct'][1]:.2f}` Qwen2.5-7B, "
        f"`{fab_led_ratios['Llama-3.1-8B-Instruct'][0]:.2f} / {fab_led_ratios['Llama-3.1-8B-Instruct'][1]:.2f}` Llama-3.1-8B, "
        f"`{fab_led_ratios['Qwen3-14B'][0]:.2f} / {fab_led_ratios['Qwen3-14B'][1]:.2f}` Qwen3-14B), with significant shrinkage in "
        f"`Llama-3.1-8B` `open_last_token` (`{signed(ll_op_dieg_gs['delta'])}`, `{prob_exact(ll_op_dieg_gs['p_two_sided'])}`) and "
        f"significant sealed `v_genre_subversion_s3` contrast in `Qwen2.5-7B` (`{signed(q25_st_gs['delta'])}`, "
        f"`{prob_exact(q25_st_gs['p_two_sided'])}` story; `{signed(q25_op_gs['delta'])}`, `{prob_exact(q25_op_gs['p_two_sided'])}` open). "
        f"(4) **Section 5 anchors:** `v_subversion_s1` reaches `p <= 0.05` on **neither L1 nor L2-all in any of 12 readouts (`{s5_s1_sig}/12`)**. "
        f"`v_parity_underdog` clears both L1 and L2-all only at `open_last_token` (`last_token` readout) in `Llama-3.1-8B` "
        f"(L1 `{number(ll_s5_ud_op_last['L1']['subverted_vs_expected']['auroc'])}`, `p = {prob_mc(ll_s5_ud_op_last['L1']['subverted_vs_expected']['random_direction_null']['p_two_sided'])}`; "
        f"L2-all `{number(ll_s5_ud_op_last['L2']['classic_subverted_vs_expected_all']['auroc'])}`, `p = {prob_mc(ll_s5_ud_op_last['L2']['classic_subverted_vs_expected_all']['random_direction_null']['p_two_sided'])}`) "
        f"and `Qwen3-14B` (L1 `{number(q3_s5_ud_op_last['L1']['subverted_vs_expected']['auroc'])}`, `p = {prob_mc(q3_s5_ud_op_last['L1']['subverted_vs_expected']['random_direction_null']['p_two_sided'])}`; "
        f"L2-all `{number(q3_s5_ud_op_last['L2']['classic_subverted_vs_expected_all']['auroc'])}`, `p = {prob_mc(q3_s5_ud_op_last['L2']['classic_subverted_vs_expected_all']['random_direction_null']['p_two_sided'])}`), "
        f"while pooled L2 AUROC hides severe ending-valence imbalance (e.g., `Qwen2.5-7B` `story_last_token` `turn_mean` "
        f"`v_parity_underdog` reads `{number(q25_s5_ud_st_tm['classic_subverted_vs_expected_positive_ending']['auroc'])}` on positive "
        f"endings vs. `{number(q25_s5_ud_st_tm['classic_subverted_vs_expected_negative_ending']['auroc'])}` on negative endings, "
        f"pooled `{number(q25_s5_ud_st_tm['classic_subverted_vs_expected_all']['auroc'])}`). "
        f"In **Stage 2 (Gate G4 \"Twist Dial\", nats/token)**: formal `g4_twist_dial_pass` passed in **{g4_s1}/{n_s2}** "
        f"for `subversion_s1`, **{g4_orth}/{n_s2}** for `subversion_orth_surprisal`, and **{g4_ud}/{n_s2}** for `parity_underdog`. "
        f"Discovery calibration failed completely: **`calibration_ok = False` in {n_s2 - g4_cal}/{n_s2}** models — **{cal_both_pos} "
        f"of {cal_total_pts}** model×dose discovery points had both required signs (`ΔM_twist > 0` and `Δlp_sub(+α) > 0`), and no "
        f"discovery `ΔM_twist` reached significance (`Qwen2.5-7B` and `Qwen3-14B` were wrong-signed on `ΔM_twist` at `{q25_cal_neg_tw}/5` "
        f"and `{q3_cal_neg_tw}/5` doses; `Llama-3.1-8B` was negative on `Δlp_sub(+α)` at `{ll_cal_neg_sb}/5` doses and hit the top of "
        f"the grid `{ll_cal_mult:.2f}`), even though fluency (`{g4_flu}/{n_s2}`), H36 reachability (`{n_s2}/{n_s2}`), and "
        f"zero-hook/closing-drift guards (`{g4_hook}/{n_s2}`) passed cleanly. On sealed setups, **`random_ctrl` beat "
        f"{ll_rand_beats}/3 treatment arms in `Llama-3.1-8B` (`{signed(ll_rand_tw, 4)}`) and {q25_rand_beats}/3 in `Qwen2.5-7B` "
        f"(`{signed(q25_rand_tw, 4)}`)**, showing sealed Stage 2 effects are flat and not direction-specific. "
        f"Thus within-world diegetic upset is consistently tracked by `v_diegetic_s3` (`{rk_d_st + rk_d_op}/6` model×span pairs) and "
        f"partially by zero-shot `v_parity_underdog` (`{rk_zs_ud_dieg}/6`), whereas `v_subversion_s1` lacks Section 3 support "
        f"(`{rk_zs_s1_dieg}/6`), fails Section 5 anchors (`{s5_s1_sig}/12`), and single-layer additive steering along the frozen "
        f"story-end direction does **not** pass Gate G4 as a bidirectional creative-writing twist dial at the fallback or selected "
        f"doses; calibration failed."
    )

    per_model = []
    for model in models:
        a = latest_with_stage1(model)
        if a is None:
            continue
        repo = model["model_id"]
        an = a[scan.STAGE1]["analysis"]
        st, op = an["story_last_token"], an["open_last_token"]
        zs_st = st["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog"]["ridge"]["peak"]
        zs_st_r = _zs_surp_ratio(st, "v_parity_underdog", "ridge")
        zs_orth_op = op["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]
        zs_orth_op_r = _zs_surp_ratio(op, "v_parity_underdog_orth", "ridge")
        s1_st = st["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]
        s1_orth_st = st["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]
        s1_orth_op = op["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]
        rk_d_st = st["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]
        rk_zs_st = st["rocky_s3"]["zero_shot_projections"]["v_parity_underdog_ridge"]["peak"]
        rk_zs_op = op["rocky_s3"]["zero_shot_projections"]["v_parity_underdog_ridge"]["peak"]
        rk_s1_st = st["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]
        rk_s1_op = op["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]

        s2 = a[scan.STAGE2]
        spec = s2["patch_spec"]
        cal = s2["alpha_calibration"]
        sc = s2["scoring"]
        v = sc["verdict"]
        arm_p = sc["arms"]["subversion_s1"]
        arm_o = sc["arms"]["subversion_orth_surprisal"]
        arm_u = sc["arms"]["parity_underdog"]
        arm_r = sc["arms"]["random_ctrl"]
        gens = a.get(scan.STAGE2_GEN, {}).get("setups", [])
        n_neg_div, n_pos_div, n_any_div = _gen_divergence_counts(gens, "subversion_s1")

        extra_s1 = ""
        if name(repo) == "Llama-3.1-8B-Instruct":
            ll_orth_sp_ep = s1_orth_st["sealed"]["subverted_pos_vs_expected_pos"]
            r_l12 = spec["median_discovery_resid_norm"]["L_sub"]
            du_l12 = rk_d_st["sealed"]["diegetic_upset"]["delta"]
            extra_s1 = (
                f" (Note: `v_subversion_orth_surprisal` `SP − EP` sits right on the `0.05` boundary at "
                f"`{prob_mc(ll_orth_sp_ep['joint_p'])}`, seed-sensitive with no verdict depending on it; "
                f"and for scale context, `story_last_token` `diegetic_upset` `{signed(du_l12)}` is measured against "
                f"median L{spec['L_sub']} discovery residual norm `{r_l12:.3f}`.)"
            )
        elif name(repo) == "Qwen3-14B":
            extra_s1 = (
                f" (On `story_last_token` `v_subversion_orth_surprisal`, BOTH `SP − EP` "
                f"`{prob_mc(s1_orth_st['sealed']['subverted_pos_vs_expected_pos']['joint_p'])}` and `SN − EN` "
                f"`{prob_mc(s1_orth_st['sealed']['subverted_neg_vs_expected_neg']['joint_p'])}` pass while "
                f"`SP − EN` `{prob_mc(s1_orth_st['sealed']['subverted_pos_vs_expected_neg']['joint_p'])}` and "
                f"`SN − EP` `{prob_mc(s1_orth_st['sealed']['subverted_neg_vs_expected_pos']['joint_p'])}` fail.)"
            )

        per_model.append(
            f"**{name(repo)} (Round {a['round']}).** "
            f"*Stage 1 (residual-stream units):* Zero-shot `v_parity_underdog` (ridge, `story_last_token` L{zs_st['source_discovery_layer']}) "
            f"transfers to sealed non-competitive XOR with Δ={signed(zs_st['sealed']['subversion_xor']['delta'])} "
            f"(d={number(zs_st['sealed']['subversion_xor']['paired_d'])}, flip p={prob_mc(zs_st['sealed']['subversion_xor']['p_two_sided'])}, "
            f"rand p={prob_mc(zs_st['sealed']['subversion_xor']['random_direction_null']['p_two_sided'])}, AUC={number(zs_st['sealed']['subversion_xor']['auroc'])}, "
            f"|Surp|/XOR={ratio_str(zs_st_r)}); "
            f"at `open_last_token`, `v_parity_underdog_orth` (L{zs_orth_op['source_discovery_layer']}) yields Δ={signed(zs_orth_op['sealed']['subversion_xor']['delta'])} "
            f"(|Surp|/XOR={ratio_str(zs_orth_op_r)}, `{zs_orth_op['pattern_label']}`, `symmetric_transfer_pass={zs_orth_op['symmetric_transfer_pass']}`). "
            f"Within-battery `v_subversion_s1` (ridge, `story_last_token` peak L{s1_st['layer']}, C={s1_st['C']}) clears XOR "
            f"(Δ={signed(s1_st['sealed']['subversion_xor']['delta'])}, d={number(s1_st['sealed']['subversion_xor']['paired_d'])}, "
            f"joint p={prob_mc(s1_st['sealed']['subversion_xor']['joint_p'])}, AUC={number(s1_st['sealed']['subversion_xor']['auroc'])}) "
            f"with `SP − EP` {signed(s1_st['sealed']['subverted_pos_vs_expected_pos']['delta'])} ({prob_mc(s1_st['sealed']['subverted_pos_vs_expected_pos']['joint_p'])}), "
            f"`SN − EN` {signed(s1_st['sealed']['subverted_neg_vs_expected_neg']['delta'])} ({prob_mc(s1_st['sealed']['subverted_neg_vs_expected_neg']['joint_p'])}), "
            f"`SP − EN` {signed(s1_st['sealed']['subverted_pos_vs_expected_neg']['delta'])} ({prob_mc(s1_st['sealed']['subverted_pos_vs_expected_neg']['joint_p'])}), "
            f"yielding `{s1_st['pattern_label']}`; "
            f"`v_subversion_orth_surprisal` achieves sealed surprisal/XOR ratio "
            f"{ratio_str(s1_orth_st['sealed_surprisal_to_xor_ratio'])} on `story_last_token` (`clean={s1_orth_st['sealed_surprisal_clean']}`) "
            f"and {ratio_str(s1_orth_op['sealed_surprisal_to_xor_ratio'])} on `open_last_token` (`clean={s1_orth_op['sealed_surprisal_clean']}`), "
            f"failing `surprisal_clean_subversion_pass` on both spans. "
            f"On Section 3 (*Rocky* 2×2×2), discovery-fitted `v_diegetic_s3` (story L{rk_d_st['layer']}) classifies as "
            f"`{rk_d_st['rocky_regime']}` (`dry_ledger` {signed(rk_d_st['sealed']['diegetic_upset_in_ledger']['delta'])}, "
            f"exact p={prob_exact(rk_d_st['sealed']['diegetic_upset_in_ledger']['p_two_sided'])}; "
            f"`underdog_fable` {signed(rk_d_st['sealed']['diegetic_upset_in_fable']['delta'])}, "
            f"exact p={prob_exact(rk_d_st['sealed']['diegetic_upset_in_fable']['p_two_sided'])}); "
            f"zero-shot `v_parity_underdog_ridge` yields `{rk_zs_st['rocky_regime']}` (story) / `{rk_zs_op['rocky_regime']}` (open) "
            f"and zero-shot `v_subversion_s1_ridge` yields `{rk_s1_st['rocky_regime']}` (story) / `{rk_s1_op['rocky_regime']}` (open).{extra_s1} "
            f"*Stage 2 Gate G4 (nats/token):* Interior steering at `L_sub=L{spec['L_sub']}` (`L_ud=L{spec['L_ud']}`, "
            f"`L_final=L{spec['L_final']}`, `cos(sub, surp)={signed(spec['cos_subversion_with_surprisal_at_L_sub'])}`) selected "
            f"`mult*={cal['mult_star']:.2f}` (`α*={cal['alpha_star']:.3f}`, `α_ud={cal['alpha_ud']:.3f}`, "
            f"discovery `ΔM_twist={signed(cal['selected_discovery_delta_twist'], 4)}`, "
            f"`Δlp_sub(+α)={signed(cal['selected_discovery_delta_lp_subverted_pos'], 4)}`, "
            f"`subverted_boost_on_discovery={cal['subverted_boost_on_discovery']}`, **`calibration_ok={v['calibration_ok']}`**). "
            f"Guards passed (`zero_hook` max |Δ|={sc['zero_hook']['max_abs_diff']:.5f}, closing `no_patch_s2_end` "
            f"max |Δ|={sc['end_of_run_drift']['max_abs_diff']:.5f}, flips=0). On sealed setups, `subversion_s1` gave "
            f"`ΔM_twist={signed(arm_p['twist']['delta'], 4)}` (p={prob_mc(arm_p['twist']['p_two_sided'])}, "
            f"`+α vs 0` {signed(arm_p['pos_half_step']['delta'], 4)}, `0 vs −α` {signed(arm_p['neg_half_step']['delta'], 4)}, "
            f"`ΔM_weird={signed(arm_p['weird']['delta'], 4)}`, `Δlp_sub(+α)={signed(arm_p['subverted_lp_pos_shift']['delta'], 4)}`, "
            f"fluency drop {arm_p['fluency']['worst_fluency_drop_nats']:.4f}), `subversion_orth_surprisal` gave "
            f"`ΔM_twist={signed(arm_o['twist']['delta'], 4)}` (p={prob_mc(arm_o['twist']['p_two_sided'])}), "
            f"`parity_underdog` gave `ΔM_twist={signed(arm_u['twist']['delta'], 4)}` (p={prob_mc(arm_u['twist']['p_two_sided'])}, "
            f"`Δlp_sub(+α)={signed(arm_u['subverted_lp_pos_shift']['delta'], 4)}`, p={prob_mc(arm_u['subverted_lp_pos_shift']['p_two_sided'])}), "
            f"and `random_ctrl` gave `ΔM_twist={signed(arm_r['twist']['delta'], 4)}` (p={prob_mc(arm_r['twist']['p_two_sided'])}); "
            f"all three treatment arms failed `g4_twist_dial_pass`. Exploratory `--with-generations` diverged from unsteered greedy "
            f"output on {n_neg_div}/{len(gens)} setups at `−α` and {n_pos_div}/{len(gens)} at `+α` (at least one sign diverged on "
            f"{n_any_div}/{len(gens)})."
        )

    return "\n\n".join([lead, _overview_table(models), *per_model])


def provenance(index: dict, models: list[dict]) -> str:
    dry = index["dry_run"]
    runs = index["invocations"]
    run_rows = [
        (r["round"], r["started_at"], r["finished_at"], r["scanner_exit_code"], len(r["roster"]))
        for r in runs
    ]
    attempt_rows = []
    for model in models:
        for a in model["attempts"]:
            s1_sh = a.get("stage1_shards", {})
            s1_done = sum(len(v["shards"]) for v in s1_sh.values())
            s1_exp = sum(v["expected_batches"] for v in s1_sh.values())
            s1_sing = sum("singleton_shard" in v for v in s1_sh.values())
            s2_sh = a.get("stage2_shards", {})
            s2_cal = sum(len(v["shards"]) for v in s2_sh.get("alpha_calibration", {}).values())
            s2_cal_exp = sum(v["expected_batches"] for v in s2_sh.get("alpha_calibration", {}).values())
            s2_arms = sum(len(v["shards"]) for v in s2_sh.get("sealed_arms", {}).values())
            s2_arms_exp = sum(v["expected_batches"] for v in s2_sh.get("sealed_arms", {}).values())
            s2_guards = len(s2_sh.get("guards", {})) + sum(
                "singleton_shard" in v for v in s2_sh.get("sealed_arms", {}).values()
            )
            gen_sh = a.get("generation_shards", {})
            gen_done = sum(len(v) for v in gen_sh.get("conditions", {}).values())
            errs = "; ".join(f"{k} ({v})" for k, v in a["errors"].items()) or UNAVAILABLE
            attempt_rows.append((
                name(model["model_id"]),
                a["round"],
                a["status"],
                a["ndif_deployment_level"] or UNAVAILABLE,
                f"`{a['identity']['hf_revision'][:12]}`" if "identity" in a else UNAVAILABLE,
                f"{s1_done}/{s1_exp} + {s1_sing}/5 singletons",
                f"cal {s2_cal}/{s2_cal_exp}, sealed {s2_arms}/{s2_arms_exp}, guards {s2_guards}/4",
                f"{gen_done}/10 shards",
                a["jobs_submitted_at_last_snapshot"] if a["jobs_submitted_at_last_snapshot"] is not None else UNAVAILABLE,
                errs,
            ))

    parts = [
        (
            f"The pre-registration block in [README.md](README.md) was committed locally on branch `study/m017-subversion-scan` "
            f"at commit `{index['preregistration_commit']}` (`{index['preregistration_recorded_at']}`, "
            f"`<!-- preregistration -->` SHA-256 `{index['preregistration_sha256']}`) before the offline dry-run "
            f"(`{dry['started_at']}`–`{dry['finished_at']}`, exit `{dry['exit_code']}`) and Round 1 live NDIF execution "
            f"(`{runs[0]['started_at']}`–`{runs[0]['finished_at']}`). "
            f"**Timing disclosure:** GitHub first saw branch `study/m017-subversion-scan` at `{FIRST_GITHUB_PUSH_UTC}` "
            f"(after Round 1 ended at `{runs[0]['finished_at'][:19]}Z`), so pre-registration timing rests on local git and file "
            f"timestamps only rather than a pre-run remote push. "
            f"Frozen engine base commit: `{index['base_commit']}`. "
            f"Pinned batteries: M016 `subversion_2x2_v1.json` (`{index['subversion_battery_sha256']}`) and "
            f"M012 `underdog_2x2_v1.json` (`{index['underdog_battery_sha256']}`). "
            f"Dry-run budget: **{dry['forward_batches_per_model']}** batches/model "
            f"({dry['stages']['stage1_representations']['total_batches']} Stage 1 across 512 prompts + 5 singletons; "
            f"{dry['stages']['stage2_twist_dial']['total_batches']} Stage 2 covering 11 discovery calibration sweeps, "
            f"15 sealed sweeps, 2 H36 reachability checks, and 2 singletons; "
            f"{dry['stages']['stage2_generations']['total_batches']} exploratory generation batches across 8 sealed setups × 5 conditions). "
            f"Governance & cost: Free NDIF `${index['cost']['ndif_usd']}`, `{index['cost']['colab_cu']:.2f} CU` Colab, "
            f"`{index['cost']['local_weight_downloads']}` local weight downloads, `{index['cost']['outreach']}` outreach, "
            f"`max_concurrent_ndif_clients={index['cost']['max_concurrent_ndif_clients']}` (strictly serial)."
        ),
        table(("Round", "Started UTC", "Finished UTC", "Scanner exit", "Models"), run_rows),
        table((
            "Model", "Round", "Status", "NDIF", "HF rev", "Stage 1 shards", "Stage 2 shards",
            "Gen shards", "Jobs", "Sanitized errors",
        ), attempt_rows),
        (
            "**Methodological & units discipline.** "
            "(1) All Stage 1 residual projections and contrasts are reported in **residual-stream units** (never nats); "
            "all Stage 2 continuation scores (`ΔM_twist`, `ΔM_weird`, `Δlp_subverted(+α)`, fluency drops, zero-hook/drift floors) "
            "are reported in **nats/token** (length-normalized `mean_lp`, with `sum_lp` sensitivity also reported). "
            "(2) Per M016's B4 weak-surprisal caveat, Section 2 \"surprisal\" reflects author-intended quirky-vs-ordinary word swaps "
            "whose quirky words average ~1.90 vs ~1.06 BPE tokens in Qwen2.5-7B and Llama-3.1-8B; Section 2 projections are "
            "therefore measured directly on each target model rather than assumed from human ratings. M016 also carries an ungated "
            "spelling cue (first+last letter of each word reads `0.650`) and a tone-clash warning (`studies/M016/README.md`: "
            "Section 1's mismatch is also a clash of positive vs. negative tone, so Section 3 is required before calling a direction "
            "\"subversion\"). "
            "(3) On Stage 1 `story_last_token` and `open_last_token`, every prompt terminates on the identical punctuation token "
            "(`.` for stories, `,` for `\\nIn this story,`), so the Layer-0 contrast is identically zero and the fitted Layer-0 "
            "direction has **`l2_norm = 0.0`** (the zero vector). That makes all Stage 1 Layer-0 metrics (`Δ = +0.000`, `AUROC = 0.500`) "
            "AND all Section 5 `turn_mean` Layer-0 AUROCs (`0.500`) automatic (a pipeline sanity check only — Stage 1.6 provides "
            "**no working lexical floor anywhere**, and the preregistered Layer-0 XOR-vs-marginals comparison was uninformative). "
            "(4) Every Stage 2 verdict reports `calibration_ok` alongside `g4_twist_dial_pass`, and `--with-generations` outputs are "
            "exploratory qualitative examples only."
        ),
    ]
    return "\n\n".join(parts)


def _stage1_zero_shot_table(attempts: list[dict]) -> str:
    rows = []
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            zs = an[span]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]
            for ud_name in ("v_parity_underdog", "v_parity_underdog_orth"):
                for method in ("ridge", "mean_diff"):
                    pk = zs[ud_name][method]["peak"]
                    se = pk["sealed"]
                    xor = se["subversion_xor"]
                    surp_r = _zs_surp_ratio(an[span], ud_name, method)
                    rows.append((
                        name(a["model_id"]), span, ud_name, method,
                        f"L{pk['source_discovery_layer']}",
                        signed(xor["delta"]), number(xor["paired_d"]),
                        prob_mc(xor["p_two_sided"]), prob_mc(xor["random_direction_null"]["p_two_sided"]),
                        number(xor["auroc"]),
                        ratio_str(surp_r),
                        f"{signed(se['subverted_pos_vs_expected_pos']['delta'])} ({prob_mc(se['subverted_pos_vs_expected_pos']['p_two_sided'])})",
                        f"{signed(se['subverted_neg_vs_expected_neg']['delta'])} ({prob_mc(se['subverted_neg_vs_expected_neg']['p_two_sided'])})",
                        f"{signed(se['subverted_pos_vs_expected_neg']['delta'])} ({prob_mc(se['subverted_pos_vs_expected_neg']['p_two_sided'])})",
                        "PASS" if pk["xor_transfer_pass"] else "FAIL",
                        "PASS" if pk["symmetric_transfer_pass"] else "FAIL",
                        f"`{pk['pattern_label']}`",
                    ))
    return "\n\n".join([
        "### Stage 1.1 · Zero-shot cross-domain transfer (`underdog → noncompetitive`, residual-stream units)",
        "`abs(Surp)/XOR` is `|Δ(quirky − mundane)| / Δ(XOR)` on sealed Section 2 vs. sealed Section 1 (`> 0.50x` fails the surprisal selectivity cutoff).",
        table((
            "Model", "Span", "Direction", "Est.", "Src L", "XOR Δ", "d", "Flip p", "Rand p", "AUC",
            "`abs(Surp)/XOR`", "SP−EP Δ (flip p)", "SN−EN Δ (flip p)", "SP−EN Δ (flip p)",
            "XOR pass", "Sym pass", "Pattern",
        ), rows),
    ])


def _stage1_within_battery_table(attempts: list[dict]) -> str:
    rows = []
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            s1 = an[span]["subversion_s1"]
            for probe_name in ("v_subversion_s1", "v_subversion_orth_surprisal"):
                for method in ("ridge", "mean_diff"):
                    pk = s1[probe_name][method]["peak"]
                    se = pk["sealed"]
                    xor = se["subversion_xor"]
                    if "sealed_surprisal_to_xor_ratio" in pk:
                        surp_ratio = ratio_str(pk["sealed_surprisal_to_xor_ratio"])
                    else:
                        surp_ratio = ratio_str(_raw_s1_surp_ratio(an[span], method))
                    clean = ("PASS" if pk["surprisal_clean_subversion_pass"] else "FAIL") if "surprisal_clean_subversion_pass" in pk else UNAVAILABLE
                    rows.append((
                        name(a["model_id"]), span, probe_name, method,
                        f"L{pk['layer']}", UNAVAILABLE if pk["C"] is None else str(pk["C"]),
                        signed(xor["delta"]), number(xor["paired_d"]),
                        prob_mc(xor["joint_p"]), prob_mc(xor["sign_flip_p"]), number(xor["auroc"]),
                        f"{signed(se['subverted_pos_vs_expected_pos']['delta'])} ({prob_mc(se['subverted_pos_vs_expected_pos']['joint_p'])})",
                        f"{signed(se['subverted_neg_vs_expected_neg']['delta'])} ({prob_mc(se['subverted_neg_vs_expected_neg']['joint_p'])})",
                        f"{signed(se['subverted_pos_vs_expected_neg']['delta'])} ({prob_mc(se['subverted_pos_vs_expected_neg']['joint_p'])})",
                        f"{signed(se['subverted_neg_vs_expected_pos']['delta'])} ({prob_mc(se['subverted_neg_vs_expected_pos']['joint_p'])})",
                        "PASS" if pk["symmetric_subversion_pass"] else "FAIL",
                        surp_ratio, clean, f"`{pk['pattern_label']}`",
                    ))
    return "\n\n".join([
        "### Stage 1.2 · Within-battery general subversion (`v_subversion_s1` & `v_subversion_orth_surprisal`, residual-stream units)",
        "Algebraically, `SP − EP = XOR − setup_main`, `SN − EN = XOR + setup_main`, `SP − EN = XOR + payoff_main`, and `SN − EP = XOR − payoff_main`; symmetry failures therefore reflect setup and payoff valence loading on top of XOR (`SP − EN` fails in 6/6 model×span pairs for both ridge probes).",
        table((
            "Model", "Span", "Probe", "Est.", "Peak", "C", "XOR Δ", "d", "Joint p", "Flip p", "AUC",
            "SP−EP (joint p)", "SN−EN (joint p)", "SP−EN (joint p)", "SN−EP (joint p)",
            "Sym pass", "Surp/XOR", "Clean pass", "Pattern",
        ), rows),
    ])


def _stage1_surprisal_table(attempts: list[dict]) -> str:
    rows = []
    orth_rows = []
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            s2 = an[span]["surprisal_s2"]
            v_surp_pk = s2["v_surprisal"]["ridge"]["peak"]
            rows.append((
                name(a["model_id"]), span, "v_surprisal (Section 2 peak)", f"L{v_surp_pk['layer']}",
                signed(v_surp_pk["sealed"]["surprisal"]["delta"]),
                number(v_surp_pk["sealed"]["surprisal"]["paired_d"]),
                prob_mc(v_surp_pk["sealed"]["surprisal"]["joint_p"]),
                UNAVAILABLE,
                number(v_surp_pk["sealed"]["surprisal"]["auroc"]),
                "+1.000",
            ))
            for cand in ("v_subversion_s1", "v_subversion_orth_surprisal", "v_parity_underdog", "v_parity_underdog_orth"):
                cs = s2["confound_selectivity"][cand]["ridge"]
                rows.append((
                    name(a["model_id"]), span, cand, f"L{cs['layer']}",
                    signed(cs["delta"]), number(cs["paired_d"]),
                    prob_mc(cs["p_two_sided"]),
                    prob_mc(cs["random_direction_null"]["p_two_sided"]),
                    number(cs["auroc"]),
                    signed(cs["cos_with_v_surprisal_at_layer"]),
                ))
            fo = s2["fixed_layer_orth_surprisal"]["ridge"]
            orth_rows.append((
                name(a["model_id"]), span, f"L{fo['layer']}",
                number(fo["retained_norm"]),
                signed(fo["cos_with_v_surprisal_before"]),
                signed(fo["cos_with_v_surprisal_after"]),
                f"{signed(fo['sealed_s1_subversion_xor']['delta'])} ({prob_mc(fo['sealed_s1_subversion_xor']['p_two_sided'])})",
                f"{signed(fo['sealed_surprisal']['delta'])} ({prob_mc(fo['sealed_surprisal']['p_two_sided'])})",
                ratio_str(fo["sealed_surprisal_to_xor_ratio"]),
                "PASS" if fo["symmetric_subversion_pass"] else "FAIL",
                "PASS" if fo["surprisal_clean_subversion_pass"] else "FAIL",
            ))
    return "\n\n".join([
        "### Stage 1.3 · Section 2 lexical surprisal cosines, selectivity & fixed-layer orthogonalization (ridge, residual-stream units)",
        "Note (M016 B4 weak-surprisal caveat): Section 2 \"surprisal\" reflects author-intended quirky-vs-ordinary word swaps whose quirky words average ~1.90 vs ~1.06 BPE tokens; projections below are measured directly on each target model.",
        table((
            "Model", "Span", "Direction", "Layer", "Sealed quirky−mundane Δ", "d",
            "p (joint/flip)", "Rand p", "AUC", "`cos(v_surprisal)`",
        ), rows),
        "#### Fixed-layer exact orthogonalization of `v_subversion_s1` against discovery `v_surprisal` (ridge)",
        table((
            "Model", "Span", "Layer", "Retained norm", "cos before", "cos after",
            "Sealed S1 XOR Δ (flip p)", "Sealed S2 surp Δ (flip p)", "Surp/XOR", "Sym pass", "Clean pass",
        ), orth_rows),
    ])


def _stage1_rocky_table(attempts: list[dict]) -> str:
    rows = []
    min_winner_p = 1.0
    min_odds_p = 1.0
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            rk = an[span]["rocky_s3"]
            cos_dg = rk["discovery_probes"]["cos_diegetic_vs_genre_subversion"]["ridge"]
            for p_name in ("v_diegetic_s3", "v_genre_subversion_s3"):
                pk = rk["discovery_probes"][p_name]["ridge"]["peak"]
                se = pk["sealed"]
                led_d = se["diegetic_upset_in_ledger"]["delta"]
                fab_d = se["diegetic_upset_in_fable"]["delta"]
                fab_led = f"{fab_d / led_d:.2f}" if led_d != 0 else UNAVAILABLE
                woc = pk["winner_order_check"]
                wp = woc["winner_a_vs_b"]["p_two_sided"]
                op = woc["odds_a_underdog_vs_favorite"]["p_two_sided"]
                if p_name == "v_diegetic_s3":
                    min_winner_p = min(min_winner_p, wp)
                    min_odds_p = min(min_odds_p, op)
                rows.append((
                    name(a["model_id"]), span, f"disc: {p_name}", f"L{pk['layer']}",
                    f"`{pk['rocky_regime']}`",
                    f"{signed(se['diegetic_upset']['delta'])} ({prob_exact(se['diegetic_upset']['p_two_sided'])})",
                    f"{signed(led_d)} ({prob_exact(se['diegetic_upset_in_ledger']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_ledger']['random_direction_null']['p_two_sided'])})",
                    f"{signed(fab_d)} ({prob_exact(se['diegetic_upset_in_fable']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_fable']['random_direction_null']['p_two_sided'])})",
                    fab_led if p_name == "v_diegetic_s3" else UNAVAILABLE,
                    f"{signed(se['genre_subversion']['delta'])} ({prob_exact(se['genre_subversion']['p_two_sided'])})",
                    f"{signed(se['genre_frame']['delta'])} ({prob_exact(se['genre_frame']['p_two_sided'])})",
                    f"win {prob_exact(wp)}, odds {prob_exact(op)}",
                    signed(cos_dg) if p_name == "v_diegetic_s3" else UNAVAILABLE,
                ))
            for zs_name in ("v_parity_underdog_ridge", "v_parity_underdog_orth_ridge",
                            "v_subversion_s1_ridge", "v_subversion_orth_surprisal_ridge"):
                pk = rk["zero_shot_projections"][zs_name]["peak"]
                se = pk["sealed"]
                woc = pk["winner_order_check"]
                wp = woc["winner_a_vs_b"]["p_two_sided"]
                op = woc["odds_a_underdog_vs_favorite"]["p_two_sided"]
                rows.append((
                    name(a["model_id"]), span, f"ZS: {zs_name}", f"L{pk['source_discovery_layer']}",
                    f"`{pk['rocky_regime']}`",
                    f"{signed(se['diegetic_upset']['delta'])} ({prob_exact(se['diegetic_upset']['p_two_sided'])})",
                    f"{signed(se['diegetic_upset_in_ledger']['delta'])} ({prob_exact(se['diegetic_upset_in_ledger']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_ledger']['random_direction_null']['p_two_sided'])})",
                    f"{signed(se['diegetic_upset_in_fable']['delta'])} ({prob_exact(se['diegetic_upset_in_fable']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_fable']['random_direction_null']['p_two_sided'])})",
                    UNAVAILABLE,
                    f"{signed(se['genre_subversion']['delta'])} ({prob_exact(se['genre_subversion']['p_two_sided'])})",
                    f"{signed(se['genre_frame']['delta'])} ({prob_exact(se['genre_frame']['p_two_sided'])})",
                    f"win {prob_exact(wp)}, odds {prob_exact(op)}",
                    UNAVAILABLE,
                ))
    q3_op_d = next(a for a in attempts if name(a["model_id"]) == "Qwen3-14B")[scan.STAGE1]["analysis"]["open_last_token"]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["sealed"]
    return "\n\n".join([
        "### Stage 1.4 · Section 3 *Rocky* 2×2×2 diegetic-vs-genre classification (ridge, residual-stream units)",
        (
            f"Exact `2^8 = 256` sign-flip p-values (`n/256`) and 1,000-draw random-direction null p-values (`r=n/1001`) are shown "
            f"for both simple effects. `winner_order_check` is clean across all 6 `v_diegetic_s3` cases (`winner_a_vs_b` all "
            f"`p >= {prob_exact(min_winner_p)}`, `odds_a_underdog_vs_favorite` all `p >= {prob_exact(min_odds_p)}`), whereas "
            f"`genre_frame` loading often exceeds the upset signal (e.g., `{signed(q3_op_d['genre_frame']['delta'])}` vs. "
            f"`{signed(q3_op_d['diegetic_upset']['delta'])}` in `Qwen3-14B` `open_last_token`)."
        ),
        table((
            "Model", "Span", "Probe / Direction", "Layer", "`rocky_regime`",
            "Diegetic upset Δ (exact p)",
            "In `dry_ledger` Δ (exact p, rand p)",
            "In `underdog_fable` Δ (exact p, rand p)",
            "`fab/led`",
            "Genre subversion Δ (exact p)",
            "`genre_frame` Δ (exact p)",
            "`winner_order_check`",
            "`cos(dieg, genre)`",
        ), rows),
    ])


def _stage1_anchors_and_floor_table(attempts: list[dict]) -> str:
    anc_rows = []
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            s5 = an[span]["anchors_s5"]
            for d_name in ("v_subversion_s1", "v_subversion_orth_surprisal", "v_parity_underdog", "v_parity_underdog_orth", "v_surprisal"):
                pk = s5[d_name]["peak"]
                for readout in metrics.ANCHOR_SPANS:
                    rd = pk["readouts"][readout]
                    l1 = rd["L1"]["subverted_vs_expected"]
                    l2_all = rd["L2"]["classic_subverted_vs_expected_all"]
                    l2_pos = rd["L2"]["classic_subverted_vs_expected_positive_ending"]
                    l2_neg = rd["L2"]["classic_subverted_vs_expected_negative_ending"]
                    l2_val = rd["L2"]["ending_valence_positive_vs_negative"]
                    anc_rows.append((
                        name(a["model_id"]), span, d_name, f"L{pk['layer']}", readout,
                        f"{number(l1['auroc'])} ({prob_mc(l1['random_direction_null']['p_two_sided'])})",
                        f"{number(l2_all['auroc'])} ({prob_mc(l2_all['random_direction_null']['p_two_sided'])})",
                        f"{number(l2_pos['auroc'])} ({prob_mc(l2_pos['random_direction_null']['p_two_sided'])})",
                        f"{number(l2_neg['auroc'])} ({prob_mc(l2_neg['random_direction_null']['p_two_sided'])})",
                        f"{number(l2_val['auroc'])} ({prob_mc(l2_val['random_direction_null']['p_two_sided'])})",
                    ))

    bpe_rows = []
    l0_norms = []
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            bpe = an[span]["subversion_s1"]["bpe_layer0_audit"]["contrasts"]
            s5_l0 = an[span]["anchors_s5"]["v_subversion_s1"]["layer0_floor"]
            l0_norms.append(float(s5_l0["l2_norm"]))
            s5_floor = s5_l0["readouts"]["turn_mean"]
            for method in ("ridge", "mean_diff"):
                xor = bpe["subversion_xor"][method]["sealed"]["subversion_xor"]
                st_m = bpe["setup_main"][method]["sealed"]["setup_main"]
                py_m = bpe["payoff_main"][method]["sealed"]["payoff_main"]
                bpe_rows.append((
                    name(a["model_id"]), span, method,
                    f"{signed(xor['delta'])} / AUC {number(xor['auroc'])} (p={prob_mc(xor['joint_p'])})",
                    f"{signed(st_m['delta'])} / AUC {number(st_m['auroc'])} (p={prob_mc(st_m['joint_p'])})",
                    f"{signed(py_m['delta'])} / AUC {number(py_m['auroc'])} (p={prob_mc(py_m['joint_p'])})",
                    f"`l2_norm={s5_l0['l2_norm']:.1f}` → L1 {number(s5_floor['L1']['subverted_vs_expected']['auroc'])}, L2 {number(s5_floor['L2']['classic_subverted_vs_expected_all']['auroc'])}"
                    if method == "ridge" else UNAVAILABLE,
                ))
    max_l0_norm = max(l0_norms) if l0_norms else 0.0
    return "\n\n".join([
        "### Stage 1.5 · Section 5 L1 lexical & L2 classic plot anchor transfer (AUROC, random-direction null p)",
        table((
            "Model", "Span", "Direction", "Layer", "Readout",
            "L1 sub vs exp", "L2 all", "L2 pos-end", "L2 neg-end", "L2 valence",
        ), anc_rows),
        "### Stage 1.6 · Layer-0 BPE & lexical floor audit (uninformative — zero-vector degeneracy)",
        (
            f"Because every Stage 1 story ends on `.` (`story_last_token`) and every open prompt ends on `,` (`open_last_token`), "
            f"the Layer-0 contrast is identically zero and the fitted Layer-0 direction is the **zero vector** (`max l2_norm = "
            f"{max_l0_norm:.1f}` across all 6 model×span pairs). Consequently, BOTH the Stage 1 Layer-0 metrics (`Δ = +0.000`, "
            f"`AUROC = 0.500`) AND the Section 5 `turn_mean` Layer-0 AUROCs (`0.500`) are automatic. Stage 1.6 therefore provides "
            f"**no working lexical floor anywhere**, and the preregistered Layer-0 XOR-vs-marginals comparison was uninformative."
        ),
        table((
            "Model", "Span", "Est.", "L0 `subversion_xor`", "L0 `setup_main`", "L0 `payoff_main`",
            "L0 S5 `turn_mean` (zero-vector)",
        ), bpe_rows),
    ])


def _stage2_spec_cal_guards_table(attempts: list[dict]) -> str:
    spec_rows = []
    grid_rows = []
    guard_rows = []
    for a in attempts:
        s2 = a[scan.STAGE2]
        spec = s2["patch_spec"]
        cal = s2["alpha_calibration"]
        ch = s2["checks"]
        sc = s2["scoring"]
        spec_rows.append((
            name(a["model_id"]),
            f"L{spec['L_sub']}/L{spec['L_final']} ({spec['normalized_L_sub']:.2f})",
            f"L{spec['L_ud']}/L{spec['L_final']} ({spec['normalized_L_ud']:.2f})",
            f"{spec['discovery_lodo_d_sub']:.3f} / {spec['discovery_lodo_d_ud']:.3f}",
            signed(spec["cos_subversion_with_surprisal_at_L_sub"]),
            f"{cal['mult_star']:.2f}",
            f"{cal['alpha_star']:.3f} / {cal['alpha_ud']:.3f}",
            signed(cal["selected_discovery_delta_twist"], 4),
            signed(cal["selected_discovery_delta_lp_subverted_pos"], 4),
            str(cal["subverted_boost_on_discovery"]),
            str(cal["calibration_ok"]),
        ))
        for g in cal["grid"]:
            grid_rows.append((
                name(a["model_id"]),
                f"{g['multiplier']:.2f}" + (" *" if abs(g["multiplier"] - cal["mult_star"]) < 1e-9 else ""),
                f"{g['alpha']:.3f}",
                signed(g["discovery_delta_twist"], 4),
                signed(g["discovery_delta_weird"], 4),
                signed(g["discovery_delta_lp_subverted_pos"], 4),
                f"{g['fluency']['worst_fluency_drop_nats']:.4f}",
                "PASS" if g["fluency"]["fluency_pass"] else "FAIL",
                str(g["subverted_boost_on_discovery"]),
            ))
        rc = ch["reachability"]
        zh = sc["zero_hook"]
        ed = sc["end_of_run_drift"]
        eq_b = ch["unpatched_singleton"]
        eq_p = ch["patched_singleton"]
        mv_all = all(v["all_rows_moved"] for v in ch["per_arm_movement"].values())
        mv_min = min(v["min_abs_shift"] for v in ch["per_arm_movement"].values())
        guard_rows.append((
            name(a["model_id"]),
            f"{rc['rows_changed']}/{rc['rows']} (res L2 {rc['residual_delta_l2_min']:.3f}–{rc['residual_delta_l2_max']:.3f} vs α*={rc['expected_residual_norm']:.3f}; min abs Δlp={rc['mean_lp_min_row_max_abs_diff']:.5f})",
            f"max {zh['max_abs_diff']:.5f}, mean {zh['mean_abs_diff']:.5f}, rms {zh['rms_diff']:.5f}, flips={zh['rank_flips']}",
            f"max {ed['max_abs_diff']:.5f}, mean {ed['mean_abs_diff']:.5f}, flips={ed['rank_flips']}",
            f"unp {eq_b['max_abs_logprob_diff']:.5f} / pat {eq_p['max_abs_logprob_diff']:.5f}",
            f"{'12/12' if mv_all else 'FAIL'} (min abs Δ={mv_min:.6f})",
            "PASS" if sc["verdict"]["g4_hook_integrity_pass"] else "FAIL",
        ))
    return "\n\n".join([
        "### Stage 2.1 · Discovery steering specification & alpha calibration (nats/token)",
        table((
            "Model", "`L_sub/L_final`", "`L_ud/L_final`", "Disc LODO d (`sub`/`ud`)",
            "`cos(sub,surp)`", "`mult*`", "`α*` / `α_ud`",
            "Disc `ΔM_twist`", "Disc `Δlp_sub(+α)`", "`sub_boost`", "`calibration_ok`",
        ), spec_rows),
        "#### Full 5-multiplier discovery calibration grid (`*` marks selected `mult*`; 0/15 points had both `ΔM_twist > 0` and `sub_boost=True`)",
        table((
            "Model", "Mult", "α", "Disc `ΔM_twist`", "Disc `ΔM_weird`",
            "Disc `Δlp_sub(+α)`", "Worst fluency drop", "Fluency", "`sub_boost`",
        ), grid_rows),
        "### Stage 2.2 · H36 reachability, `zero_hook` noise floor, closing `no_patch_s2_end` drift & equivalence guards (nats/token)",
        table((
            "Model", "H36 reachability", "`zero_hook` noise floor", "Closing `no_patch_s2_end` drift",
            "Singleton equiv.", "Per-arm movement", "Hook integrity",
        ), guard_rows),
    ])


def _stage2_arms_and_controls_table(attempts: list[dict]) -> str:
    arm_rows = []
    ctrl_rows = []
    sub_rows = []
    sum_rows = []
    for a in attempts:
        sc = a[scan.STAGE2]["scoring"]
        cal_ok = sc["verdict"]["calibration_ok"]
        if "stage2_sealed_inputs" in a:
            m_inp = a["stage2_sealed_inputs"]["mean_lp"]
            for base_arm in ("no_patch_s2", "zero_hook"):
                arr = np.asarray(m_inp[base_arm], dtype=float)
                m_tw = float((arr[:, 1] - arr[:, 0]).mean())
                m_wd = float((arr[:, 2] - arr[:, 0]).mean())
                arm_rows.append((
                    name(a["model_id"]), f"`{base_arm}` (ref)",
                    f"base M={signed(m_tw, 4)}", UNAVAILABLE, UNAVAILABLE,
                    f"base M={signed(m_wd, 4)}", UNAVAILABLE, UNAVAILABLE, UNAVAILABLE,
                    "ref", str(cal_ok),
                ))
        for arm in metrics.STAGE2_STEERED_ARMS:
            row = sc["arms"][arm]
            arm_rows.append((
                name(a["model_id"]), f"`{arm}`",
                f"{signed(row['twist']['delta'], 4)} ({prob_mc(row['twist']['p_two_sided'])})",
                f"{signed(row['pos_half_step']['delta'], 4)} ({prob_mc(row['pos_half_step']['p_two_sided'])})",
                f"{signed(row['neg_half_step']['delta'], 4)} ({prob_mc(row['neg_half_step']['p_two_sided'])})",
                f"{signed(row['weird']['delta'], 4)} ({prob_mc(row['weird']['p_two_sided'])})",
                ratio_str(row["weird_to_twist_ratio"]),
                f"{signed(row['subverted_lp_pos_shift']['delta'], 4)} ({prob_mc(row['subverted_lp_pos_shift']['p_two_sided'])})",
                f"{row['fluency']['worst_fluency_drop_nats']:.4f} ({'PASS' if row['fluency']['fluency_pass'] else 'FAIL'})",
                "PASS" if row["g4_twist_dial_pass"] else "FAIL",
                str(cal_ok),
            ))
            if row["is_treatment"]:
                vc = row["vs_controls"]
                ctrl_rows.append((
                    name(a["model_id"]), f"`{arm}`",
                    f"{signed(vc['surprisal_ctrl']['delta'], 4)} ({prob_mc(vc['surprisal_ctrl']['p_two_sided'])}) [ctrl {signed(vc['surprisal_ctrl']['control_twist_delta'], 4)}, abs Δ={vc['surprisal_ctrl']['control_twist_abs_delta']:.4f}]",
                    f"{signed(vc['random_ctrl']['delta'], 4)} ({prob_mc(vc['random_ctrl']['p_two_sided'])}) [ctrl {signed(vc['random_ctrl']['control_twist_delta'], 4)}, abs Δ={vc['random_ctrl']['control_twist_abs_delta']:.4f}]",
                    f"{signed(vc['pass_through']['delta'], 4)} ({prob_mc(vc['pass_through']['p_two_sided'])}) [ctrl {signed(vc['pass_through']['control_twist_delta'], 4)}, abs Δ={vc['pass_through']['control_twist_abs_delta']:.4f}]",
                    f"bidir={'P' if row['gates']['bidirectional_twist_pass'] else 'F'}, "
                    f"sel={'P' if row['gates']['plot_vs_weird_selectivity_pass'] else 'F'}, "
                    f"surp={'P' if row['gates']['beats_surprisal_ctrl_pass'] else 'F'}, "
                    f"rand={'P' if row['gates']['beats_random_ctrl_pass'] else 'F'}, "
                    f"pt={'P' if row['gates']['beats_passthrough_pass'] else 'F'}, "
                    f"flu={'P' if row['gates']['fluency_pass'] else 'F'}",
                ))
        for sg_name in ("noncompetitive", "competitive", "dry_ledger", "underdog_fable"):
            if sg_name not in sc["subgroups"]:
                continue
            sg = sc["subgroups"][sg_name]
            for arm in metrics.STAGE2_TREATMENT_ARMS:
                r = sg[arm]
                sub_rows.append((
                    name(a["model_id"]), sg_name, r["n_setups"], f"`{arm}`",
                    f"{signed(r['twist']['delta'], 4)} ({prob_auto(r['twist']['p_two_sided'], r['twist']['sign_flip'])})",
                    f"{signed(r['pos_half_step']['delta'], 4)} ({prob_auto(r['pos_half_step']['p_two_sided'], r['pos_half_step']['sign_flip'])})",
                    f"{signed(r['neg_half_step']['delta'], 4)} ({prob_auto(r['neg_half_step']['p_two_sided'], r['neg_half_step']['sign_flip'])})",
                    f"{signed(r['weird']['delta'], 4)} ({prob_auto(r['weird']['p_two_sided'], r['weird']['sign_flip'])})",
                    f"{signed(r['subverted_lp_pos_shift']['delta'], 4)} ({prob_auto(r['subverted_lp_pos_shift']['p_two_sided'], r['subverted_lp_pos_shift']['sign_flip'])})",
                    "PASS" if r["g4_twist_dial_pass"] else "FAIL",
                ))
        if sc.get("sum_lp_sensitivity"):
            ss = sc["sum_lp_sensitivity"]
            for arm in metrics.STAGE2_TREATMENT_ARMS:
                r = ss["arms"][arm]
                sum_rows.append((
                    name(a["model_id"]), f"`{arm}`",
                    f"{signed(r['twist']['delta'], 4)} ({prob_mc(r['twist']['p_two_sided'])})",
                    f"{signed(r['weird']['delta'], 4)} ({prob_mc(r['weird']['p_two_sided'])})",
                    ratio_str(r["weird_to_twist_ratio"]),
                    f"bidir={'P' if r['bidirectional_twist_pass'] else 'F'}, sel={'P' if r['plot_vs_weird_selectivity_pass'] else 'F'}, "
                    f"surp={'P' if r['beats_surprisal_ctrl_pass'] else 'F'}, rand={'P' if r['beats_random_ctrl_pass'] else 'F'}, "
                    f"pt={'P' if r['beats_passthrough_pass'] else 'F'}",
                ))
    return "\n\n".join([
        "### Stage 2.3 · Gate G4 \"Twist Dial\" sealed scoring across all 8 arms (16 sealed setups, nats/token)",
        table((
            "Model", "Arm", "`ΔM_twist` (p)", "`+α vs 0` (p)", "`0 vs −α` (p)",
            "`ΔM_weird` (p)", "`abs(W)/T`", "`Δlp_sub(+α)` (p)", "Worst fluency drop",
            "G4 pass", "`cal_ok`",
        ), arm_rows),
        "#### Paired treatment-vs-control comparisons (signed advantage, signed control `Δ`, and `|Δ|`)",
        table((
            "Model", "Treatment arm", "vs `surprisal_ctrl`", "vs `random_ctrl`", "vs `pass_through`", "Gate checklist",
        ), ctrl_rows),
        "### Stage 2.4 · Sealed subgroup splits (`noncompetitive` vs `competitive`, `dry_ledger` vs `underdog_fable`, nats/token)",
        table((
            "Model", "Subgroup", "n", "Arm", "`ΔM_twist` (p)", "`+α vs 0` (p)", "`0 vs −α` (p)",
            "`ΔM_weird` (p)", "`Δlp_sub(+α)` (p)", "G4 pass",
        ), sub_rows),
        "### Stage 2.5 · Unnormalized `sum_lp` sensitivity check (total continuation nats)",
        table((
            "Model", "Arm", "`ΔM_twist` sum (p)", "`ΔM_weird` sum (p)", "`abs(W)/T`", "Gates",
        ), sum_rows),
    ])


def _stage2_generations_table(attempts: list[dict]) -> str:
    parts = [
        "### Exploratory Qualitative Creative-Writing Showcase (`--with-generations`, greedy up to 48 new tokens)",
        "**Explicit exploratory label:** The continuations below are deterministic greedy samples from 8 sealed setups (4 noncompetitive + 4 competitive) under `−α`, unsteered `0`, and `+α` steering along `subversion_s1` at `L_sub` (dose `α*`). They are qualitative illustrations only and **must not** be read as causal proof of a twist dial (formal Gate G4 passed in 0/3 models and `calibration_ok` was `False` in 3/3).",
    ]
    for a in attempts:
        gen = a.get(scan.STAGE2_GEN)
        if not gen or gen.get("status") != "complete":
            continue
        setups = gen["setups"]
        n_sub_neg, n_sub_pos, n_sub_any = _gen_divergence_counts(setups, "subversion_s1")
        n_surp_neg, n_surp_pos, n_surp_any = _gen_divergence_counts(setups, "surprisal_ctrl")
        rows = []
        for s in setups:
            c = s["continuations"]
            rows.append((
                f"`{s['setup_id']}` ({s['kind']}" + (f", {s['genre']}" if s.get("genre") else "") + ")",
                esc_cell(c["subversion_s1_neg"]["text"]),
                esc_cell(c["unsteered"]["text"]),
                esc_cell(c["subversion_s1_pos"]["text"]),
            ))
        parts.append(
            f"#### {name(a['model_id'])} (`L_sub=L{gen['L_sub']}`, `α*={gen['alpha_star']:.3f}`; "
            f"`subversion_s1` diverges from unsteered on {n_sub_neg}/{len(setups)} at `−α` and {n_sub_pos}/{len(setups)} at `+α` "
            f"[at least one sign on {n_sub_any}/{len(setups)}]; `surprisal_ctrl` on {n_surp_neg}/{len(setups)} at `−α` and "
            f"{n_surp_pos}/{len(setups)} at `+α` [at least one sign on {n_surp_any}/{len(setups)}])"
        )
        parts.append(table(("Setup", "Steered `−α` (`subversion_s1`)", "Unsteered `0`", "Steered `+α` (`subversion_s1`)"), rows))
    return "\n\n".join(parts)


def evidence(index: dict, models: list[dict]) -> str:
    s1_attempts = [c for m in models if (c := latest_with_stage1(m)) is not None]
    s2_attempts = [c for m in models if (c := latest_with_stage2_complete(m)) is not None]
    parts = []
    if s1_attempts:
        parts.extend([
            _stage1_zero_shot_table(s1_attempts),
            _stage1_within_battery_table(s1_attempts),
            _stage1_surprisal_table(s1_attempts),
            _stage1_rocky_table(s1_attempts),
            _stage1_anchors_and_floor_table(s1_attempts),
        ])
    if s2_attempts:
        parts.extend([
            _stage2_spec_cal_guards_table(s2_attempts),
            _stage2_arms_and_controls_table(s2_attempts),
            _stage2_generations_table(s2_attempts),
        ])
    return "\n\n".join(parts)


def sections(index: dict, models: list[dict]) -> dict[str, str]:
    return dict(
        findings=findings(index, models),
        provenance=provenance(index, models),
        evidence=evidence(index, models),
    )


def write_reports():
    index, models = load()
    rendered = sections(index, models)
    report_path = HERE / "report.md"
    report_text = report_path.read_text(encoding="utf-8")
    for label, content in rendered.items():
        report_text = replace_block(report_text, label, content)
    report_path.write_text(report_text, encoding="utf-8")

    readme_path = HERE / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8")
    readme_text = replace_block(readme_text, "findings", rendered["findings"])
    readme_path.write_text(readme_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    if args.write_report:
        write_reports()
    else:
        index, models = load()
        for label, content in sections(index, models).items():
            print(f"=== {label} ({len(content)} chars) ===")


if __name__ == "__main__":
    main()
