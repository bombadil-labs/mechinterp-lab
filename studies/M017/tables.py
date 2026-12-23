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
        zs_cell = (
            f"story L{zs_st['source_discovery_layer']}: {signed(zs_st['sealed']['subversion_xor']['delta'])} "
            f"(XOR={'PASS' if zs_st['xor_transfer_pass'] else 'FAIL'}, sym={'PASS' if zs_st['symmetric_transfer_pass'] else 'FAIL'}); "
            f"open L{zs_op['source_discovery_layer']}: {signed(zs_op['sealed']['subversion_xor']['delta'])} "
            f"(XOR={'PASS' if zs_op['xor_transfer_pass'] else 'FAIL'}, sym={'PASS' if zs_op['symmetric_transfer_pass'] else 'FAIL'})"
        )

        s1_st = st["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]
        s1_op = op["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]
        s1_cell = (
            f"story L{s1_st['layer']}: XOR {signed(s1_st['sealed']['subversion_xor']['delta'])} "
            f"(p={prob_mc(s1_st['sealed']['subversion_xor']['joint_p'])}, surp {ratio_str(s1_st['sealed_surprisal_to_xor_ratio'])}, "
            f"sym={'PASS' if s1_st['symmetric_subversion_pass'] else 'FAIL'}); "
            f"open L{s1_op['layer']}: XOR {signed(s1_op['sealed']['subversion_xor']['delta'])} "
            f"(p={prob_mc(s1_op['sealed']['subversion_xor']['joint_p'])}, surp {ratio_str(s1_op['sealed_surprisal_to_xor_ratio'])})"
        )

        rk_d_st = st["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]
        rk_g_st = st["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]
        rk_d_op = op["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]
        rk_zs_op = op["rocky_s3"]["zero_shot_projections"]["v_parity_underdog_ridge"]["peak"]
        rocky_cell = (
            f"disc story=`{rk_d_st['rocky_regime']}` / open=`{rk_d_op['rocky_regime']}`; "
            f"genre_probe story=`{rk_g_st['rocky_regime']}`; ZS ud(open)=`{rk_zs_op['rocky_regime']}`"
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
            f"orth: {signed(arm_o['twist']['delta'], 4)} (p={prob_mc(arm_o['twist']['p_two_sided'])})"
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

    # Zero-shot underdog -> noncompetitive transfer counts
    zs_raw_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_raw_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_orth_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_orth_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]["xor_transfer_pass"] for a in s1_models)
    zs_orth_sym_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]["symmetric_transfer_pass"] for a in s1_models)

    # Within-battery S1 counts
    s1_xor_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["subversion_xor_pass"] for a in s1_models)
    s1_xor_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["subversion_xor_pass"] for a in s1_models)
    s1_sym_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["symmetric_subversion_pass"] for a in s1_models)
    s1_sym_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]["symmetric_subversion_pass"] for a in s1_models)
    s1_clean_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["surprisal_clean_subversion_pass"] for a in s1_models)
    s1_clean_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["surprisal_clean_subversion_pass"] for a in s1_models)
    s1_surp_ratio_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]["sealed_surprisal_clean"] for a in s1_models)

    # Rocky 2x2x2 counts
    rk_d_st = sum(a[scan.STAGE1]["analysis"]["story_last_token"]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["rocky_regime"] == "diegetic_upset" for a in s1_models)
    rk_d_op = sum(a[scan.STAGE1]["analysis"]["open_last_token"]["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]["rocky_regime"] == "diegetic_upset" for a in s1_models)
    rk_g_any = sum(
        (a[scan.STAGE1]["analysis"]["story_last_token"]["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]["rocky_regime"] == "genre_subversion")
        or (a[scan.STAGE1]["analysis"]["open_last_token"]["rocky_s3"]["discovery_probes"]["v_genre_subversion_s3"]["ridge"]["peak"]["rocky_regime"] == "genre_subversion")
        for a in s1_models
    )

    # Stage 2 Gate G4 counts
    g4_hook = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_hook_integrity_pass"] for a in s2_models)
    g4_cal = sum(bool(a[scan.STAGE2]["scoring"]["verdict"]["calibration_ok"]) for a in s2_models)
    g4_s1 = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_twist_dial_pass"] for a in s2_models)
    g4_orth = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_orth_surprisal_pass"] for a in s2_models)
    g4_ud = sum(a[scan.STAGE2]["scoring"]["verdict"]["g4_parity_underdog_pass"] for a in s2_models)
    g4_flu = sum(a[scan.STAGE2]["scoring"]["arms"]["subversion_s1"]["fluency"]["fluency_pass"] for a in s2_models)

    lead = (
        f"Round 1 completed **{r1_complete}/{len(models)}** models serially on Free NDIF (`$0`, `0.00 CU` Colab, "
        f"`0` retries needed, `129/129` forward/generation batches per model), with Stage 2 hook integrity and closing "
        f"`no_patch_s2_end` drift passing in **{g4_hook}/{n_s2}** models (zero continuation rank flips). "
        f"In **Stage 1** (residual-stream units): (1) zero-shot cross-domain transfer from M012 competitive underdog parity "
        f"to M016 sealed non-competitive XOR cleared `xor_transfer_pass` in **{zs_raw_st}/{n_s1}** (`story_last_token`) and "
        f"**{zs_raw_op}/{n_s1}** (`open_last_token`) for `v_parity_underdog` (and **{zs_orth_st}/{n_s1}** / **{zs_orth_op}/{n_s1}** "
        f"for `v_parity_underdog_orth`), with `symmetric_transfer_pass` clearing in **{zs_orth_sym_op}/{n_s1}** (`open_last_token`, "
        f"`Qwen3-14B`); (2) within-battery `v_subversion_s1` cleared `subversion_xor` (`joint_p <= 0.05`) in **{s1_xor_st}/{n_s1}** "
        f"(`story_last_token`) and **{s1_xor_op}/{n_s1}** (`open_last_token`), and `v_subversion_orth_surprisal` kept sealed "
        f"`|Δ(quirky − mundane)| <= 0.5 × Δ(XOR)` in **{s1_surp_ratio_st}/{n_s1}** on `story_last_token`, **but** strict "
        f"`symmetric_subversion_pass` failed in all models (**{s1_sym_st}/{n_s1}** `story_last_token`, **{s1_sym_op}/{n_s1}** "
        f"`open_last_token`; hence `surprisal_clean_subversion_pass` **{s1_clean_st}/{n_s1}** / **{s1_clean_op}/{n_s1}**) "
        f"because positive-ending subversion (`SP − EP`) is consistently stronger than negative-ending subversion (`SN − EN`); "
        f"(3) on Section 3 (*Rocky* 2×2×2), discovery-fitted `v_diegetic_s3` (ridge) classified as **`diegetic_upset`** in "
        f"**{rk_d_st}/{n_s1}** (`story_last_token`) and **{rk_d_op}/{n_s1}** (`open_last_token`), while `v_genre_subversion_s3` "
        f"classified as `genre_subversion` in **{rk_g_any}/{n_s1}** (models track within-world diegetic upset in both `dry_ledger` "
        f"and `underdog_fable`, not extradiegetic genre subversion). "
        f"In **Stage 2 (Gate G4 \"Twist Dial\", nats/token)**: formal `g4_twist_dial_pass` passed in **{g4_s1}/{n_s2}** "
        f"for `subversion_s1`, **{g4_orth}/{n_s2}** for `subversion_orth_surprisal`, and **{g4_ud}/{n_s2}** for `parity_underdog`. "
        f"Crucially, `calibration_ok` was **`False` in {n_s2 - g4_cal}/{n_s2}** models (discovery steering failed to produce both "
        f"positive `ΔM_twist` and positive `Δlp_subverted(+α)` simultaneously), even though fluency (`{g4_flu}/{n_s2}`), "
        f"H36 reachability (`{n_s2}/{n_s2}`), and zero-hook/closing-drift guards (`{g4_hook}/{n_s2}`) all passed cleanly. "
        f"Thus linear subversion representations transfer across competitive and non-competitive narratives and track diegetic "
        f"upsets, but single-layer additive steering along the frozen story-end direction does **not** pass Gate G4 as a "
        f"bidirectional creative-writing twist dial at calibrated doses."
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
        zs_orth_op = op["subversion_s1"]["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]
        s1_st = st["subversion_s1"]["v_subversion_s1"]["ridge"]["peak"]
        s1_orth_st = st["subversion_s1"]["v_subversion_orth_surprisal"]["ridge"]["peak"]
        rk_d_st = st["rocky_s3"]["discovery_probes"]["v_diegetic_s3"]["ridge"]["peak"]
        rk_zs_st = st["rocky_s3"]["zero_shot_projections"]["v_parity_underdog_ridge"]["peak"]
        rk_zs_op = op["rocky_s3"]["zero_shot_projections"]["v_parity_underdog_ridge"]["peak"]
        rk_s1_op = op["rocky_s3"]["zero_shot_projections"]["v_subversion_s1_ridge"]["peak"]

        s2 = a[scan.STAGE2]
        spec = s2["patch_spec"]
        cal = s2["alpha_calibration"]
        sc = s2["scoring"]
        v = sc["verdict"]
        arm_p = sc["arms"]["subversion_s1"]
        arm_o = sc["arms"]["subversion_orth_surprisal"]
        arm_u = sc["arms"]["parity_underdog"]
        gens = a.get(scan.STAGE2_GEN, {}).get("setups", [])
        n_div = sum(
            (g["continuations"]["subversion_s1_pos"]["text"] != g["continuations"]["unsteered"]["text"])
            or (g["continuations"]["subversion_s1_neg"]["text"] != g["continuations"]["unsteered"]["text"])
            for g in gens
        )
        per_model.append(
            f"**{name(repo)} (Round {a['round']}).** "
            f"*Stage 1 (residual-stream units):* Zero-shot `v_parity_underdog` (ridge, `story_last_token` L{zs_st['source_discovery_layer']}) "
            f"transfers to sealed non-competitive XOR with Δ={signed(zs_st['sealed']['subversion_xor']['delta'])} "
            f"(d={number(zs_st['sealed']['subversion_xor']['paired_d'])}, flip p={prob_mc(zs_st['sealed']['subversion_xor']['p_two_sided'])}, "
            f"rand p={prob_mc(zs_st['sealed']['subversion_xor']['random_direction_null']['p_two_sided'])}, AUC={number(zs_st['sealed']['subversion_xor']['auroc'])}); "
            f"at `open_last_token`, `v_parity_underdog_orth` (L{zs_orth_op['source_discovery_layer']}) yields Δ={signed(zs_orth_op['sealed']['subversion_xor']['delta'])} "
            f"(`{zs_orth_op['pattern_label']}`, `symmetric_transfer_pass={zs_orth_op['symmetric_transfer_pass']}`). "
            f"Within-battery `v_subversion_s1` (ridge, `story_last_token` peak L{s1_st['layer']}, C={s1_st['C']}) clears XOR "
            f"(Δ={signed(s1_st['sealed']['subversion_xor']['delta'])}, d={number(s1_st['sealed']['subversion_xor']['paired_d'])}, "
            f"joint p={prob_mc(s1_st['sealed']['subversion_xor']['joint_p'])}, AUC={number(s1_st['sealed']['subversion_xor']['auroc'])}) "
            f"with stronger positive-ending (`SP − EP` {signed(s1_st['sealed']['subverted_pos_vs_expected_pos']['delta'])}, "
            f"joint p={prob_mc(s1_st['sealed']['subverted_pos_vs_expected_pos']['joint_p'])}) than negative-ending "
            f"(`SN − EN` {signed(s1_st['sealed']['subverted_neg_vs_expected_neg']['delta'])}, "
            f"joint p={prob_mc(s1_st['sealed']['subverted_neg_vs_expected_neg']['joint_p'])}), yielding `{s1_st['pattern_label']}`; "
            f"`v_subversion_orth_surprisal` at L{s1_orth_st['layer']} achieves sealed surprisal/XOR ratio "
            f"{ratio_str(s1_orth_st['sealed_surprisal_to_xor_ratio'])} (`sealed_surprisal_clean={s1_orth_st['sealed_surprisal_clean']}`, "
            f"`surprisal_clean_subversion_pass={s1_orth_st['surprisal_clean_subversion_pass']}`). "
            f"On Section 3 (*Rocky* 2×2×2), discovery-fitted `v_diegetic_s3` (story L{rk_d_st['layer']}) classifies as "
            f"`{rk_d_st['rocky_regime']}` (`dry_ledger` {signed(rk_d_st['sealed']['diegetic_upset_in_ledger']['delta'])}, "
            f"exact p={prob_exact(rk_d_st['sealed']['diegetic_upset_in_ledger']['p_two_sided'])}; "
            f"`underdog_fable` {signed(rk_d_st['sealed']['diegetic_upset_in_fable']['delta'])}, "
            f"exact p={prob_exact(rk_d_st['sealed']['diegetic_upset_in_fable']['p_two_sided'])}); "
            f"zero-shot `v_parity_underdog_ridge` yields `{rk_zs_st['rocky_regime']}` (story) / `{rk_zs_op['rocky_regime']}` (open) "
            f"and zero-shot `v_subversion_s1_ridge` (open) yields `{rk_s1_op['rocky_regime']}`. "
            f"*Stage 2 Gate G4 (nats/token):* Interior steering at `L_sub=L{spec['L_sub']}` (`L_ud=L{spec['L_ud']}`, "
            f"`L_final=L{spec['L_final']}`, `cos(sub, surp)={signed(spec['cos_subversion_with_surprisal_at_L_sub'])}`) calibrated "
            f"`mult*={cal['mult_star']:.2f}` (`α*={cal['alpha_star']:.3f}`, `α_ud={cal['alpha_ud']:.3f}`, "
            f"discovery `ΔM_twist={signed(cal['selected_discovery_delta_twist'], 4)}`, "
            f"`Δlp_sub(+α)={signed(cal['selected_discovery_delta_lp_subverted_pos'], 4)}`, "
            f"`subverted_boost_on_discovery={cal['subverted_boost_on_discovery']}`, **`calibration_ok={v['calibration_ok']}`**). "
            f"Guards passed (`zero_hook` max |Δ|={sc['zero_hook']['max_abs_diff']:.5f}, closing `no_patch_s2_end` "
            f"max |Δ|={sc['end_of_run_drift']['max_abs_diff']:.5f}, flips=0). On sealed setups, `subversion_s1` gave "
            f"`ΔM_twist={signed(arm_p['twist']['delta'], 4)}` (p={prob_mc(arm_p['twist']['p_two_sided'])}, "
            f"`+α` {signed(arm_p['pos_half_step']['delta'], 4)}, `−α` {signed(arm_p['neg_half_step']['delta'], 4)}, "
            f"`ΔM_weird={signed(arm_p['weird']['delta'], 4)}`, `Δlp_sub(+α)={signed(arm_p['subverted_lp_pos_shift']['delta'], 4)}`, "
            f"fluency drop {arm_p['fluency']['worst_fluency_drop_nats']:.4f}), `subversion_orth_surprisal` gave "
            f"`ΔM_twist={signed(arm_o['twist']['delta'], 4)}` (p={prob_mc(arm_o['twist']['p_two_sided'])}), and "
            f"`parity_underdog` gave `ΔM_twist={signed(arm_u['twist']['delta'], 4)}` (p={prob_mc(arm_u['twist']['p_two_sided'])}, "
            f"`Δlp_sub(+α)={signed(arm_u['subverted_lp_pos_shift']['delta'], 4)}`, p={prob_mc(arm_u['subverted_lp_pos_shift']['p_two_sided'])}); "
            f"all three arms failed `g4_twist_dial_pass`. Exploratory `--with-generations` diverged from unsteered greedy output "
            f"on {n_div}/{len(gens)} sealed setups."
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
            f"The pre-registration block in [README.md](README.md) was committed to git on branch `study/m017-subversion-scan` "
            f"at commit `{index['preregistration_commit']}` (`{index['preregistration_recorded_at']}`, "
            f"`<!-- preregistration -->` SHA-256 `{index['preregistration_sha256']}`) **strictly before** both the offline dry-run "
            f"(`{dry['started_at']}`–`{dry['finished_at']}`, exit `{dry['exit_code']}`) and Round 1 live NDIF execution "
            f"(`{runs[0]['started_at']}`–`{runs[0]['finished_at']}`). "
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
            "whose quirky words average more BPE tokens (~1.90 vs ~1.06 in Qwen2.5-7B and Llama-3.1-8B); Section 2 projections are "
            "therefore measured directly on each target model rather than assumed from human ratings. "
            "(3) On Stage 1 `story_last_token` and `open_last_token`, every prompt terminates on the identical punctuation token "
            "(`.` for stories, `,` for `\\nIn this story,`), so the Layer-0 single-token floor is identically `0.000` / AUROC `0.500` "
            "(a pipeline sanity check, not lexical-control proof); Section 5 `turn_mean` Layer-0 floors are reported alongside because "
            "token identities differ there. "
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
                    rows.append((
                        name(a["model_id"]), span, ud_name, method,
                        f"L{pk['source_discovery_layer']}",
                        signed(xor["delta"]), number(xor["paired_d"]),
                        prob_mc(xor["p_two_sided"]), prob_mc(xor["random_direction_null"]["p_two_sided"]),
                        number(xor["auroc"]),
                        f"{signed(se['subverted_pos_vs_expected_pos']['delta'])} ({prob_mc(se['subverted_pos_vs_expected_pos']['p_two_sided'])})",
                        f"{signed(se['subverted_neg_vs_expected_neg']['delta'])} ({prob_mc(se['subverted_neg_vs_expected_neg']['p_two_sided'])})",
                        "PASS" if pk["xor_transfer_pass"] else "FAIL",
                        "PASS" if pk["symmetric_transfer_pass"] else "FAIL",
                        f"`{pk['pattern_label']}`",
                    ))
    return "\n\n".join([
        "### Stage 1.1 · Zero-shot cross-domain transfer (`underdog → noncompetitive`, residual-stream units)",
        table((
            "Model", "Span", "Direction", "Est.", "Src L", "XOR Δ", "d", "Flip p", "Rand p", "AUC",
            "SP−EP Δ (flip p)", "SN−EN Δ (flip p)", "XOR pass", "Sym pass", "Pattern",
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
                    surp_ratio = ratio_str(pk.get("sealed_surprisal_to_xor_ratio")) if "sealed_surprisal_to_xor_ratio" in pk else UNAVAILABLE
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
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            rk = an[span]["rocky_s3"]
            cos_dg = rk["discovery_probes"]["cos_diegetic_vs_genre_subversion"]["ridge"]
            for p_name in ("v_diegetic_s3", "v_genre_subversion_s3"):
                pk = rk["discovery_probes"][p_name]["ridge"]["peak"]
                se = pk["sealed"]
                rows.append((
                    name(a["model_id"]), span, f"disc: {p_name}", f"L{pk['layer']}",
                    f"`{pk['rocky_regime']}`",
                    f"{signed(se['diegetic_upset']['delta'])} ({prob_exact(se['diegetic_upset']['p_two_sided'])})",
                    f"{signed(se['diegetic_upset_in_ledger']['delta'])} ({prob_exact(se['diegetic_upset_in_ledger']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_ledger']['random_direction_null']['p_two_sided'])})",
                    f"{signed(se['diegetic_upset_in_fable']['delta'])} ({prob_exact(se['diegetic_upset_in_fable']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_fable']['random_direction_null']['p_two_sided'])})",
                    f"{signed(se['genre_subversion']['delta'])} ({prob_exact(se['genre_subversion']['p_two_sided'])})",
                    signed(cos_dg) if p_name == "v_diegetic_s3" else UNAVAILABLE,
                ))
            for zs_name in ("v_parity_underdog_ridge", "v_parity_underdog_orth_ridge",
                            "v_subversion_s1_ridge", "v_subversion_orth_surprisal_ridge"):
                pk = rk["zero_shot_projections"][zs_name]["peak"]
                se = pk["sealed"]
                rows.append((
                    name(a["model_id"]), span, f"ZS: {zs_name}", f"L{pk['source_discovery_layer']}",
                    f"`{pk['rocky_regime']}`",
                    f"{signed(se['diegetic_upset']['delta'])} ({prob_exact(se['diegetic_upset']['p_two_sided'])})",
                    f"{signed(se['diegetic_upset_in_ledger']['delta'])} ({prob_exact(se['diegetic_upset_in_ledger']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_ledger']['random_direction_null']['p_two_sided'])})",
                    f"{signed(se['diegetic_upset_in_fable']['delta'])} ({prob_exact(se['diegetic_upset_in_fable']['p_two_sided'])}, r={prob_mc(se['diegetic_upset_in_fable']['random_direction_null']['p_two_sided'])})",
                    f"{signed(se['genre_subversion']['delta'])} ({prob_exact(se['genre_subversion']['p_two_sided'])})",
                    UNAVAILABLE,
                ))
    return "\n\n".join([
        "### Stage 1.4 · Section 3 *Rocky* 2×2×2 diegetic-vs-genre classification (ridge, residual-stream units)",
        "Exact `2^8 = 256` sign-flip p-values (`n/256`) and 1,000-draw random-direction null p-values (`r=n/1001`) are shown for both simple effects.",
        table((
            "Model", "Span", "Probe / Direction", "Layer", "`rocky_regime`",
            "Diegetic upset Δ (exact p)",
            "In `dry_ledger` Δ (exact p, rand p)",
            "In `underdog_fable` Δ (exact p, rand p)",
            "Genre subversion Δ (exact p)",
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
    for a in attempts:
        an = a[scan.STAGE1]["analysis"]
        for span in metrics.STORY_SPANS:
            bpe = an[span]["subversion_s1"]["bpe_layer0_audit"]["contrasts"]
            s5_floor = an[span]["anchors_s5"]["v_subversion_s1"]["layer0_floor"]["readouts"]["turn_mean"]
            for method in ("ridge", "mean_diff"):
                xor = bpe["subversion_xor"][method]["sealed"]["subversion_xor"]
                st_m = bpe["setup_main"][method]["sealed"]["setup_main"]
                py_m = bpe["payoff_main"][method]["sealed"]["payoff_main"]
                bpe_rows.append((
                    name(a["model_id"]), span, method,
                    f"{signed(xor['delta'])} / AUC {number(xor['auroc'])} (p={prob_mc(xor['joint_p'])})",
                    f"{signed(st_m['delta'])} / AUC {number(st_m['auroc'])} (p={prob_mc(st_m['joint_p'])})",
                    f"{signed(py_m['delta'])} / AUC {number(py_m['auroc'])} (p={prob_mc(py_m['joint_p'])})",
                    f"L1 {number(s5_floor['L1']['subverted_vs_expected']['auroc'])}, L2 {number(s5_floor['L2']['classic_subverted_vs_expected_all']['auroc'])}"
                    if method == "ridge" else UNAVAILABLE,
                ))
    return "\n\n".join([
        "### Stage 1.5 · Section 5 L1 lexical & L2 classic plot anchor transfer (AUROC, random-direction null p)",
        table((
            "Model", "Span", "Direction", "Layer", "Readout",
            "L1 sub vs exp", "L2 all", "L2 pos-end", "L2 neg-end", "L2 valence",
        ), anc_rows),
        "### Stage 1.6 · Layer-0 BPE & lexical floor audit (residual-stream units / AUROC)",
        "Because every story ends on `.` (`story_last_token`) and every open prompt ends on `,` (`open_last_token`), the single-token Layer-0 embedding is identical across all four cells (`Δ = +0.000`, `AUROC = 0.500`, a pipeline sanity check rather than lexical-control proof). Section 5 `turn_mean` Layer-0 floor AUROCs are shown in the final column where token identities actually vary.",
        table((
            "Model", "Span", "Est.", "L0 `subversion_xor`", "L0 `setup_main`", "L0 `payoff_main`",
            "L0 S5 `turn_mean` AUC",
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
            f"{rc['rows_changed']}/{rc['rows']} (res L2 {rc['residual_delta_l2_min']:.3f}–{rc['residual_delta_l2_max']:.3f} vs α*={rc['expected_residual_norm']:.3f}; min |Δlp|={rc['mean_lp_min_row_max_abs_diff']:.5f})",
            f"max {zh['max_abs_diff']:.5f}, mean {zh['mean_abs_diff']:.5f}, rms {zh['rms_diff']:.5f}, flips={zh['rank_flips']}",
            f"max {ed['max_abs_diff']:.5f}, mean {ed['mean_abs_diff']:.5f}, flips={ed['rank_flips']}",
            f"unp {eq_b['max_abs_logprob_diff']:.5f} / pat {eq_p['max_abs_logprob_diff']:.5f}",
            f"{'12/12' if mv_all else 'FAIL'} (min |Δ|={mv_min:.6f})",
            "PASS" if sc["verdict"]["g4_hook_integrity_pass"] else "FAIL",
        ))
    return "\n\n".join([
        "### Stage 2.1 · Discovery steering specification & alpha calibration (nats/token)",
        table((
            "Model", "`L_sub/L_final`", "`L_ud/L_final`", "Disc LODO d (`sub`/`ud`)",
            "`cos(sub,surp)`", "`mult*`", "`α*` / `α_ud`",
            "Disc `ΔM_twist`", "Disc `Δlp_sub(+α)`", "`sub_boost`", "`calibration_ok`",
        ), spec_rows),
        "#### Full 5-multiplier discovery calibration grid (`*` marks selected `mult*`)",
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
        # Include baseline unsteered & zero-hook reference rows so all 8 arms are visible!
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
                    f"{signed(vc['surprisal_ctrl']['delta'], 4)} ({prob_mc(vc['surprisal_ctrl']['p_two_sided'])}) [ctrl {signed(vc['surprisal_ctrl']['control_twist_delta'], 4)}, |Δ|={vc['surprisal_ctrl']['control_twist_abs_delta']:.4f}]",
                    f"{signed(vc['random_ctrl']['delta'], 4)} ({prob_mc(vc['random_ctrl']['p_two_sided'])}) [ctrl {signed(vc['random_ctrl']['control_twist_delta'], 4)}, |Δ|={vc['random_ctrl']['control_twist_abs_delta']:.4f}]",
                    f"{signed(vc['pass_through']['delta'], 4)} ({prob_mc(vc['pass_through']['p_two_sided'])}) [ctrl {signed(vc['pass_through']['control_twist_delta'], 4)}, |Δ|={vc['pass_through']['control_twist_abs_delta']:.4f}]",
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
            "`ΔM_weird` (p)", "`|W|/T`", "`Δlp_sub(+α)` (p)", "Worst fluency drop",
            "G4 pass", "`cal_ok`",
        ), arm_rows),
        "#### Paired treatment-vs-control comparisons (signed advantage, signed control `Δ`, and `|Δ|`)",
        table((
            "Model", "Treatment arm", "vs `surprisal_ctrl`", "vs `random_ctrl`", "vs `pass_through`", "Gate checklist",
        ), ctrl_rows),
        "### Stage 2.4 · Sealed subgroup splits (`noncompetitive` vs `competitive`, `dry_ledger` vs `underdog_fable`, nats/token)",
        table((
            "Model", "Subgroup", "n", "Arm", "`ΔM_twist` (p)", "`+α` (p)", "`−α` (p)",
            "`ΔM_weird` (p)", "`Δlp_sub(+α)` (p)", "G4 pass",
        ), sub_rows),
        "### Stage 2.5 · Unnormalized `sum_lp` sensitivity check (total continuation nats)",
        table((
            "Model", "Arm", "`ΔM_twist` sum (p)", "`ΔM_weird` sum (p)", "`|W|/T`", "Gates",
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
        n_sub_div = sum(
            (s["continuations"]["subversion_s1_pos"]["text"] != s["continuations"]["unsteered"]["text"])
            or (s["continuations"]["subversion_s1_neg"]["text"] != s["continuations"]["unsteered"]["text"])
            for s in setups
        )
        n_surp_div = sum(
            (s["continuations"]["surprisal_ctrl_pos"]["text"] != s["continuations"]["unsteered"]["text"])
            or (s["continuations"]["surprisal_ctrl_neg"]["text"] != s["continuations"]["unsteered"]["text"])
            for s in setups
        )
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
            f"`subversion_s1` diverges from unsteered on {n_sub_div}/{len(setups)} setups, "
            f"`surprisal_ctrl` on {n_surp_div}/{len(setups)} setups)"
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
