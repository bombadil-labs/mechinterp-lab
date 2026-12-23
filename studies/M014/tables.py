"""Render the byte-checked M014 findings, instruments, and evidence blocks."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from package_results import M013_OUT, MODELS, OUT, metrics, read, retryable, scan, slug

UNAVAILABLE = "—"
TRIUMPH_Q = metrics.QUESTIONS[metrics.TRIUMPH]

# Post-hoc read-only shard diagnostics verified against cache/archetype_hunt/m014.
# Every scalar below requires the private residual or patch_vectors .npz shards;
# public-JSON diagnostics (yes_ctrl/triumph_q ingredient-rule replay, FL shifts,
# batch-level M013 cross-check) are computed live from committed JSONs.
POST_HOC_ORTH = {
    "Qwen/Qwen2.5-7B-Instruct": dict(
        layer=18,
        was_delta=0.733, was_flip_p=1, was_auc=0.714,
        did_delta=-1.539, did_flip_p=1, did_auc=0.227,
        tri_delta=3.144, tri_auc=0.968,
        orth2_peak_int_p=29, orth2_peak_fw_p=22, orth2_peak_ul_p=18, orth2_peak_fl_p=13,
        within_cell_r=0.738,
        fw_yes_n=6, fw_no_n=18, fw_yes_vs_no_auc=1.000,
    ),
    "meta-llama/Llama-3.1-8B-Instruct": dict(
        layer=20,
        was_delta=0.340, was_flip_p=1, was_auc=0.776,
        did_delta=-0.085, did_flip_p=175, did_auc=0.399,
        tri_delta=3.563, tri_auc=0.999,
        orth2_peak_int_p=1, orth2_peak_fw_p=1, orth2_peak_ul_p=1, orth2_peak_fl_p=2,
        within_cell_r=0.721,
    ),
}
POST_HOC_INGREDIENT_COS = {
    "Qwen/Qwen2.5-7B-Instruct": dict(
        status_t=dict(cos_yes_ctrl=0.5862, cos_valence=0.3921),
        outcome_t=dict(cos_yes_ctrl=0.5608, cos_valence=0.6501),
    ),
}
POST_HOC_ZERO_HOOK = {
    "meta-llama/Llama-3.1-8B-Instruct": dict(
        stage1_shard="00288.npz",
        rows_moved=14,
        flipped_key="ud_sailing_regatta_00/favorite_loss/did_win",
        s1_logits=(27.625, 27.75),
        zh_logits=(27.75, 27.375),
        ulp=0.125,
        s1_margin=-0.125,
        zh_margin=0.375,
        batch_max_len=168,
    ),
}


def name(repo):
    return repo.split("/", 1)[1]


def plural(n, singular, plural_form=None):
    return f"{n} {singular if n == 1 else (plural_form or singular + 's')}"


def number(x, places=3):
    return UNAVAILABLE if x is None else f"{x:.{places}f}"


def signed(x, places=3):
    if x is None:
        return UNAVAILABLE
    if abs(x) < 1e-12:
        x = 0.0
    return f"{x:+.{places}f}"


def probability(x):
    if x is None:
        return UNAVAILABLE
    count = round(x * (metrics.DRAWS + 1))
    return f"{count}/{metrics.DRAWS + 1}"


def rate(x):
    return UNAVAILABLE if x is None else f"{100 * x:.1f}%"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def load(out=OUT):
    index = read(out / "scale_summary.json")
    assert [row["model_id"] for row in index["models"]] == MODELS
    assert all(row["filename"] == f"{slug(row['model_id'])}.json" for row in index["models"])
    return index, [read(out / row["filename"]) for row in index["models"]]


def block(text, label):
    return text.split(f"<!-- {label} -->\n")[1].split(f"<!-- /{label} -->")[0]


def replace_block(text, label, content):
    start = f"<!-- {label} -->\n"
    end = f"<!-- /{label} -->"
    prefix, rest = text.split(start, 1)
    _, suffix = rest.split(end, 1)
    return f"{prefix}{start}{content}\n{end}{suffix}"


def latest_with_stage1(model):
    for attempt in reversed(model["attempts"]):
        if scan.STAGE1 in attempt:
            return attempt
    return None


def latest_with_stage2_complete(model):
    for attempt in reversed(model["attempts"]):
        if scan.STAGE2 in attempt and attempt[scan.STAGE2].get("status") == "complete":
            return attempt
    return None


def m013_cross_check_stats(attempt):
    """Compare validated M014 Stage 1 unpatched logits against committed M013 logits."""
    s1 = attempt.get("stage1_shards")
    if not s1 or "logit_inputs" not in s1:
        return None
    m013_path = M013_OUT / f"{slug(attempt['model_id'])}.json"
    if not m013_path.is_file():
        return None
    m013_model = read(m013_path)
    m013_attempt = next((a for a in m013_model["attempts"] if "behavior_yesno" in a.get("passes", {})
                         and "logit_inputs" in a["passes"]["behavior_yesno"]), None)
    if m013_attempt is None:
        return None
    m013_beh = m013_attempt["passes"]["behavior_yesno"]
    n = len(s1["keys"])
    assert s1["keys"] == m013_beh["keys"][:n]
    assert [list(pair) for pair in s1["candidates"]] == m013_beh["candidates"]
    l14 = np.asarray(s1["logit_inputs"]["logits"], dtype=float)
    z14 = np.asarray(s1["logit_inputs"]["log_z"], dtype=float)
    l13 = np.asarray(m013_beh["logit_inputs"]["logits"][:n], dtype=float)
    z13 = np.asarray(m013_beh["logit_inputs"]["log_z"][:n], dtype=float)
    m14 = l14[:, 0] - l14[:, 1]
    m13 = l13[:, 0] - l13[:, 1]
    bs = s1["batch_size"]
    drifted_batches = []
    for b in range(len(s1["shards"])):
        sl = slice(b * bs, min((b + 1) * bs, n))
        l_moved = int(np.sum(np.any(l14[sl] != l13[sl], axis=1)))
        m_moved = int(np.sum(m14[sl] != m13[sl]))
        if l_moved or m_moved:
            drifted_batches.append(dict(
                batch=b, file=s1["shards"][b]["file"], written_utc=s1["shards"][b]["written_utc"],
                logit_rows_moved=l_moved, margin_rows_moved=m_moved,
                max_margin_diff=float(np.max(np.abs(m14[sl] - m13[sl]))),
            ))
    out = dict(
        rows_compared=n,
        sealed_rows_compared=max(0, n - 288),
        max_abs_logit_diff=float(np.max(np.abs(l14 - l13))),
        max_abs_margin_diff=float(np.max(np.abs(m14 - m13))),
        max_abs_logz_diff=float(np.max(np.abs(z14 - z13))),
        yes_flips=int(np.count_nonzero((m14 > 0) != (m13 > 0))),
        drifted_batches=drifted_batches,
    )
    if n == 576:
        sm14, sm13 = m14[288:], m13[288:]
        out["sealed_max_abs_margin_diff"] = float(np.max(np.abs(sm14 - sm13)))
        out["sealed_yes_flips"] = int(np.count_nonzero((sm14 > 0) != (sm13 > 0)))
    return out


def ingredient_control_diagnostics(attempt):
    """Apply the exact exploratory ingredient rule to yes_ctrl, triumph_q, and FL (from public JSON)."""
    margins = {k: np.asarray(v, dtype=float) for k, v in attempt["stage2_margin_inputs"].items()}
    base = margins["no_patch"]
    flip = metrics.m013._signs(np.random.default_rng(42), len(base), metrics.DRAWS)

    def eval_rule(patched, primary_cell, matching, other):
        delta = patched[:, 0] - base[:, primary_cell]
        sel = metrics._shift_stats(delta[:, matching] - delta[:, other], flip)
        fl_delta = patched[:, 1] - base[:, 3]
        fl_sel = metrics._shift_stats(fl_delta[:, matching] - fl_delta[:, other], flip)
        tri = metrics._margin_stats(base[:, primary_cell, metrics.TRIUMPH], patched[:, 0, metrics.TRIUMPH], flip)
        mat = metrics._margin_stats(base[:, primary_cell, matching], patched[:, 0, matching], flip)
        oth = metrics._margin_stats(base[:, primary_cell, other], patched[:, 0, other], flip)
        passed = all(metrics.m013._positive(st) for st in (tri, mat, sel))
        return dict(triumph=tri, matching=mat, other=oth, selectivity=sel, fl_selectivity=fl_sel, passed=passed)

    yc = margins["yes_ctrl"]
    tq = margins["triumph_inject_non_uw"]
    st = eval_rule(margins["status_inject_fw_fl"], 1, 0, 1)
    oc = eval_rule(margins["outcome_inject_ul_fl"], 2, 1, 0)
    yc_st = eval_rule(yc[:, (1, 3), :], 1, 0, 1)
    yc_oc = eval_rule(yc[:, (2, 3), :], 2, 1, 0)
    tq_st = eval_rule(tq[:, (0, 2), :], 1, 0, 1)
    tq_oc = eval_rule(tq[:, (1, 2), :], 2, 1, 0)
    return dict(
        status_t=st, outcome_t=oc,
        yes_ctrl_fw=yc_st, yes_ctrl_ul=yc_oc,
        yes_ctrl_passes_both=yc_st["passed"] and yc_oc["passed"],
        triumph_q_fw=tq_st, triumph_q_ul=tq_oc,
        triumph_q_passes_both=tq_st["passed"] and tq_oc["passed"],
        baseline_fw_did_win_yes=float(np.mean(base[:, 1, 1] > 0)),
        baseline_ul_was_underdog_yes=float(np.mean(base[:, 2, 0] > 0)),
        yes_ctrl_fl_was=float((yc[:, 3, 0] - base[:, 3, 0]).mean()),
        yes_ctrl_fl_did=float((yc[:, 3, 1] - base[:, 3, 1]).mean()),
        yes_ctrl_fl_tri=float((yc[:, 3, 2] - base[:, 3, 2]).mean()),
        yes_ctrl_fw_tri=float((yc[:, 1, 2] - base[:, 1, 2]).mean()),
        yes_ctrl_ul_tri=float((yc[:, 2, 2] - base[:, 2, 2]).mean()),
    )


def _pt_fraction(readout):
    t_delta = readout["triumph"]["delta"]
    pt_adv = readout["controls"]["pass_through"]["advantage"]["delta"]
    return None if not t_delta else pt_adv / abs(t_delta)


def _format_g4_verdict(attempt):
    v = attempt["verdict"]
    nec = v["g4_necessity_pass"]
    suf = v["g4_sufficiency_pass"]
    sel = v["g4_selectivity_pass"]
    pt = v["g4_beats_passthrough"]
    hk = v["g4_hook_integrity_pass"]
    # Rule 2: never quote g4_selectivity_pass alone without necessity & sufficiency context.
    return (f"hook={'PASS' if hk else 'FAIL'}, nec={'PASS' if nec else 'FAIL'}, "
            f"suf={'PASS' if suf else 'FAIL'}, sel={'PASS' if sel else 'FAIL'} "
            f"(nec&suf={'PASS' if (nec and suf) else 'FAIL'}), pt={'PASS' if pt else 'FAIL'}")


def _overview_table(models):
    rows = []
    for model in models:
        statuses = " → ".join(a["status"] for a in model["attempts"])
        c1 = latest_with_stage1(model)
        if c1 is None:
            rows.append((name(model["model_id"]), statuses, UNAVAILABLE, UNAVAILABLE, UNAVAILABLE,
                         UNAVAILABLE, UNAVAILABLE, UNAVAILABLE, UNAVAILABLE))
            continue
        s1 = c1[scan.STAGE1]
        pk_raw = s1["questions"][TRIUMPH_Q]["ridge"]["v_triumph_q"]["peak"]
        pk_orth = s1["questions"][TRIUMPH_Q]["ridge"]["v_triumph_q_orth"]["peak"]
        s1_raw_cell = (f"L{pk_raw['layer']}: `{pk_raw['pattern_label']}` "
                       f"(p={probability(pk_raw['sealed']['conjunctive_int']['joint_p'])}, "
                       f"cos={signed(pk_raw['cos_with_v_yes_ctrl'])})")
        md_pass_layers = [
            f"L{row['layer']}"
            for row in s1["questions"][TRIUMPH_Q]["mean_diff"]["v_triumph_q_orth"]["depth_curve"]
            if row["underdog_triumph_conjunctive_pass"]
        ]
        md_tag = (f"ridge peak; `mean_diff` peak misses, clears fixed {', '.join(md_pass_layers)} only; secondary"
                  if md_pass_layers else "ridge peak; `mean_diff` misses all depths; secondary")
        s1_orth_cell = (f"L{pk_orth['layer']}: `{pk_orth['pattern_label']}` "
                        f"(p={probability(pk_orth['sealed']['conjunctive_int']['joint_p'])}, {md_tag})")
        s2 = c1.get(scan.STAGE2)
        if s2 is None:
            rows.append((name(model["model_id"]), statuses, s1_raw_cell, s1_orth_cell,
                         UNAVAILABLE, UNAVAILABLE, UNAVAILABLE, UNAVAILABLE, UNAVAILABLE))
            continue
        spec = s2["patch_spec"]
        spec_cell = (f"L{spec['L_patch']}/L{spec['L_max']} ({spec['normalized_patch_depth']:.2f}), "
                     f"disc_sig={spec['discovery_signal_present']}, cos={signed(spec['cos_triumph_with_v_yes_ctrl'])}")
        if s2.get("status") != "complete":
            zh = s2.get("checks", {}).get("zero_hook")
            reason = (f"zero-hook FAIL (max |Δ|={zh['max_abs_diff']:.3f}, flips={zh['yes_flips']})"
                      if zh and not zh["pass_bfloat16"] else "Stage 2 aborted")
            rows.append((name(model["model_id"]), statuses, s1_raw_cell, s1_orth_cell, spec_cell,
                         UNAVAILABLE, UNAVAILABLE, reason, UNAVAILABLE))
            continue
        sc = s2["scoring"]
        nec = sc["necessity"]
        suf_p = sc["sufficiency"]["pooled"]
        ing_diag = ingredient_control_diagnostics(c1)
        if sc["exploratory_ingredient_composition_pass"] and ing_diag["yes_ctrl_passes_both"]:
            ing_cell = "PASS (exploratory; non-diagnostic — `yes_ctrl` passes same rule)"
        elif sc["exploratory_ingredient_composition_pass"]:
            ing_cell = "PASS (exploratory)"
        else:
            ing_cell = "FAIL (exploratory)"
        rows.append((
            name(model["model_id"]),
            statuses,
            s1_raw_cell,
            s1_orth_cell,
            spec_cell,
            f"{signed(nec['triumph']['delta'])} ({probability(nec['triumph']['p_two_sided'])}), pt frac {rate(_pt_fraction(nec))}",
            f"{signed(suf_p['triumph']['delta'])} ({probability(suf_p['triumph']['p_two_sided'])}), pt frac {rate(_pt_fraction(suf_p))}",
            _format_g4_verdict(c1),
            ing_cell,
        ))
    return table((
        "Model", "Attempt status", "Stage 1 `v_triumph_q` peak (primary)", "Stage 1 `v_triumph_q_orth` peak (secondary)",
        "Stage 2 `L_patch/L_max`, `cos(yes_ctrl)`", "UW necessity Δ (p), PT frac",
        "Non-UW pooled suff. Δ (p), PT frac", "Formal Gate G4 verdict", "Exploratory ingredients",
    ), rows)


def _ingredient_caveat_prose(attempt):
    diag = ingredient_control_diagnostics(attempt)
    spec = attempt[scan.STAGE2]["patch_spec"]
    d_tri = spec["directions"]["triumph_q"]["delta_norm"]
    d_st = spec["directions"]["status_t"]["delta_norm"]
    d_oc = spec["directions"]["outcome_t"]["delta_norm"]
    sc = attempt[scan.STAGE2]["scoring"]
    st_fl = sc["status_inject"]["readouts"]["favorite_loss"]
    oc_fl = sc["outcome_inject"]["readouts"]["favorite_loss"]
    cos_info = POST_HOC_INGREDIENT_COS.get(attempt["model_id"])
    text = (
        f"Exploratory Löwdin-orthogonalized ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) "
        f"{'passed' if sc['exploratory_ingredient_composition_pass'] else 'failed'}, **but this pass is non-diagnostic "
        f"for ingredient composition because generic `yes_ctrl` passes the exact same rule** "
        f"(on `FW`, `yes_ctrl` produces `is_underdog_triumph` {signed(diag['yes_ctrl_fw']['triumph']['delta'])}, "
        f"`was_underdog` {signed(diag['yes_ctrl_fw']['matching']['delta'])}, selectivity {signed(diag['yes_ctrl_fw']['selectivity']['delta'])}, "
        f"p={probability(diag['yes_ctrl_fw']['selectivity']['p_two_sided'])}; on `UL`, `yes_ctrl` produces `is_underdog_triumph` "
        f"{signed(diag['yes_ctrl_ul']['triumph']['delta'])}, `did_win` {signed(diag['yes_ctrl_ul']['matching']['delta'])}, "
        f"selectivity {signed(diag['yes_ctrl_ul']['selectivity']['delta'])}, p={probability(diag['yes_ctrl_ul']['selectivity']['p_two_sided'])}; "
        f"`triumph_q` passes the same rule too: `FW` sel {signed(diag['triumph_q_fw']['selectivity']['delta'])}, "
        f"`UL` sel {signed(diag['triumph_q_ul']['selectivity']['delta'])}). "
        f"This happens because the non-matching control question is already saturated at Yes "
        f"(`did_win` {rate(diag['baseline_fw_did_win_yes'])} Yes on `FW`, `was_underdog` {rate(diag['baseline_ul_was_underdog_yes'])} Yes on `UL`). "
        f"On the unsaturated `FL` cell, `status_t` is not selective "
        f"(`was_underdog` {signed(st_fl['was_underdog']['delta'])}, `did_win` {signed(st_fl['did_win']['delta'])}, "
        f"`is_underdog_triumph` {signed(st_fl['is_underdog_triumph']['delta'])}, selectivity {signed(diag['status_t']['fl_selectivity']['delta'])}, "
        f"p={probability(diag['status_t']['fl_selectivity']['p_two_sided'])}), while `outcome_t` gives "
        f"{signed(oc_fl['was_underdog']['delta'])} / {signed(oc_fl['did_win']['delta'])} / {signed(oc_fl['is_underdog_triumph']['delta'])} "
        f"(selectivity {signed(diag['outcome_t']['fl_selectivity']['delta'])}, p={probability(diag['outcome_t']['fl_selectivity']['p_two_sided'])}, "
        f"where `yes_ctrl` also favors `did_win` {signed(diag['yes_ctrl_fl_did'])} over `was_underdog` {signed(diag['yes_ctrl_fl_was'])})."
    )
    if cos_info:
        c_st = cos_info["status_t"]
        c_oc = cos_info["outcome_t"]
        scale_st = (d_st / d_tri) * c_st["cos_yes_ctrl"]
        scale_oc = (d_oc / d_tri) * c_oc["cos_yes_ctrl"]
        pred_st_fw = diag["yes_ctrl_fw_tri"] * scale_st
        pred_st_fl = diag["yes_ctrl_fl_tri"] * scale_st
        pred_oc_ul = diag["yes_ctrl_ul_tri"] * scale_oc
        pred_oc_fl = diag["yes_ctrl_fl_tri"] * scale_oc
        obs_st_fw = sc["status_inject"]["readouts"]["favorite_win"]["is_underdog_triumph"]["delta"]
        obs_oc_ul = sc["outcome_inject"]["readouts"]["underdog_loss"]["is_underdog_triumph"]["delta"]
        text += (
            f" *Post-hoc shard diagnostic:* `cos(v_yes_ctrl) / cos(valence_control)` is "
            f"{signed(c_st['cos_yes_ctrl'])} / {signed(c_st['cos_valence'])} for `status_t` (dose {d_st:.2f} vs `yes_ctrl` {d_tri:.2f}) "
            f"and {signed(c_oc['cos_yes_ctrl'])} / {signed(c_oc['cos_valence'])} for `outcome_t` (dose {d_oc:.2f}); "
            f"scaling `yes_ctrl` by `(dose / d_triumph) × cos(v_yes_ctrl)` predicts triumph shifts of "
            f"{signed(pred_st_fl)} (`status_t` `FL`) and {signed(pred_oc_ul)} / {signed(pred_oc_fl)} (`outcome_t` `UL`/`FL`) "
            f"vs {signed(st_fl['is_underdog_triumph']['delta'])} and {signed(obs_oc_ul)} / {signed(oc_fl['is_underdog_triumph']['delta'])} observed "
            f"(with only `status_t` on `FW`, {signed(obs_st_fw)} observed vs {signed(pred_st_fw)} predicted, leaving a hint above scaled `yes_ctrl`)."
        )
    return text


def _orth_caveats_prose(attempt):
    repo = attempt["model_id"]
    s1 = attempt[scan.STAGE1]["questions"][TRIUMPH_Q]
    pk_orth = s1["ridge"]["v_triumph_q_orth"]["peak"]
    md_orth = s1["mean_diff"]["v_triumph_q_orth"]["peak"]
    md_passing = [row for row in s1["mean_diff"]["v_triumph_q_orth"]["depth_curve"]
                  if row["underdog_triumph_conjunctive_pass"]]
    passing_rows = [row for row in s1["ridge"]["v_triumph_q_orth"]["depth_curve"]
                    if row["underdog_triumph_conjunctive_pass"]]
    orth_layers = [f"L{row['layer']}" for row in passing_rows]
    max_fixed_p = max(
        (max(row["sealed"][k]["joint_p"] for k in ("conjunctive_int", "uw_vs_fw", "uw_vs_ul", "uw_vs_fl"))
         for row in passing_rows),
        default=None,
    )
    if md_passing:
        md_bits = ", ".join(
            f"fixed L{row['layer']} only (interaction p={probability(row['sealed']['conjunctive_int']['joint_p'])}, "
            f"simple contrasts {probability(row['sealed']['uw_vs_fw']['joint_p'])}, "
            f"{probability(row['sealed']['uw_vs_ul']['joint_p'])}, {probability(row['sealed']['uw_vs_fl']['joint_p'])})"
            for row in md_passing
        )
        md_caveat = (f"its discovery-selected peak passes with **ridge only** (`mean_diff` discovery-selected peak is "
                     f"`{md_orth['pattern_label']}` at L{md_orth['layer']}, clearing at {md_bits})")
    else:
        md_caveat = (f"its discovery-selected peak passes with **ridge only** (`mean_diff` discovery-selected peak is "
                     f"`{md_orth['pattern_label']}` at L{md_orth['layer']} and misses all depths)")
    s2 = attempt.get(scan.STAGE2)
    if s2 is not None and s2.get("status") == "complete":
        causal_caveat = "`v_triumph_q_orth` was **never causally patched** in Stage 2 (which patched un-orthogonalized `v_triumph_q`), so it has zero causal evidence"
    else:
        causal_caveat = ("`v_triumph_q_orth` was **never causally patched** in Stage 2 (for this model, only the 4-row H36 "
                         "reachability guard ran a `v_triumph_q` patch before the zero-hook abort — never a full Stage 2 sweep), "
                         "so it has zero causal evidence")
    ph = POST_HOC_ORTH.get(repo)
    text = (
        f"On the pre-registered **secondary/diagnostic** probe `v_triumph_q_orth` (ridge, `v_yes_ctrl` projected out; "
        f"`cos_with_v_yes_ctrl = {signed(pk_orth['cos_with_v_yes_ctrl'])}` by construction), the discovery peak shifts earlier to "
        f"L{pk_orth['layer']} (C={pk_orth['C']}), where `{pk_orth['pattern_label']}` clears the scale-normalized conjunction gate "
        f"(`conjunctive_int` d={pk_orth['sealed']['conjunctive_int']['paired_d']:.3f}, "
        f"joint p={probability(pk_orth['sealed']['conjunctive_int']['joint_p'])}, AUROC={pk_orth['sealed']['conjunctive_int']['auroc']:.3f}; "
        f"passing depth-curve layers: {', '.join(orth_layers) if orth_layers else 'none'}"
        + (f", max fixed-depth conjunctive p={probability(max_fixed_p)} without across-depth multiple-comparison correction"
           if max_fixed_p is not None else "")
        + f"). Caveats: (1) `v_triumph_q_orth` is secondary/diagnostic while the primary Stage 1 endpoint passed in 0/2; "
        f"(2) {md_caveat}; "
        f"(3) {causal_caveat}; "
        f"(4) the Layer-0 floor is identically `0.000` because every prompt ends on the identical `Answer:` token (a sanity check, not lexical-control evidence)."
    )
    if ph:
        fw_note = (f"; `FW` {ph['fw_yes_n']} Yes vs {ph['fw_no_n']} No AUROC={ph['fw_yes_vs_no_auc']:.3f}"
                   if "fw_yes_vs_no_auc" in ph else "")
        if ph["did_flip_p"] <= 50:
            resid_txt = (
                f"leaves well-supported opposite-signed residual control-question Yes−No signal "
                f"(`was_underdog` {signed(ph['was_delta'])}, flip p={ph['was_flip_p']}/1001, AUC {ph['was_auc']:.3f}; "
                f"`did_win` {signed(ph['did_delta'])}, flip p={ph['did_flip_p']}/1001, AUC {ph['did_auc']:.3f}; "
                f"vs `is_underdog_triumph` {signed(ph['tri_delta'])}, AUC {ph['tri_auc']:.3f})"
            )
        else:
            resid_txt = (
                f"leaves residual `was_underdog` signal ({signed(ph['was_delta'])}, flip p={ph['was_flip_p']}/1001, AUC {ph['was_auc']:.3f}), "
                f"whereas `did_win` ({signed(ph['did_delta'])}, flip p={ph['did_flip_p']}/1001, AUC {ph['did_auc']:.3f}) is not distinguishable "
                f"from zero (vs `is_underdog_triumph` {signed(ph['tri_delta'])}, AUC {ph['tri_auc']:.3f})"
            )
        text += (
            f" *Post-hoc shard diagnostic at L{ph['layer']}:* projecting out the *average* control-Yes axis {resid_txt}, "
            f"though removing *both* control-Yes axes separately preserves `underdog_triumph_conjunctive` at peak L{ph['layer']} "
            f"(interaction p={ph['orth2_peak_int_p']}/1001, simple contrasts <= {max(ph['orth2_peak_fw_p'], ph['orth2_peak_ul_p'], ph['orth2_peak_fl_p'])}/1001). "
            f"Within cells, the projection correlates strongly with the model's own triumph logit margin "
            f"(within-cell r={ph['within_cell_r']:.3f}{fw_note}), showing a triumph-question-selective signal tracking the model's answer "
            f"rather than an answer-independent representation."
        )
    return text


def _llama_zero_hook_prose(attempt):
    spec = attempt[scan.STAGE2]["patch_spec"]
    h36 = attempt[scan.STAGE2]["checks"]["reachability"]
    zh = attempt[scan.STAGE2]["checks"]["zero_hook"]
    ratios = spec["shift_to_resid_norm_ratio"]
    cc = m013_cross_check_stats(attempt)
    ph = POST_HOC_ZERO_HOOK.get(attempt["model_id"])
    b23 = cc["drifted_batches"][0] if cc and len(cc["drifted_batches"]) == 1 else None
    gap_note = ""
    if b23:
        t_b23 = datetime.fromisoformat(b23["written_utc"])
        t_zh = datetime.fromisoformat(attempt["stage2_shards"]["guards"]["zero_hook"]["written_utc"])
        dt_s = round((t_zh - t_b23).total_seconds())
        gap_note = (
            f" In the M013 cross-check, Stage 1 batches 0–22 are bit-identical (0.000) to M013, whereas unhooked batch 23 "
            f"(`{b23['file']}`, finishing {dt_s} s before `zero_hook`) alone drifted on {b23['logit_rows_moved']}/24 logit rows "
            f"({b23['margin_rows_moved']}/24 margins, max {b23['max_margin_diff']:.3f}, 0 Yes flips)."
        )
    detail = ""
    if ph:
        s1_a, s1_b = ph["s1_logits"]
        zh_a, zh_b = ph["zh_logits"]
        detail = (
            f" The flipped row is `{ph['flipped_key']}` (raw logits {s1_a:.3f}/{s1_b:.2f} → {zh_a:.2f}/{zh_b:.3f} at ULP {ph['ulp']:.3f}; "
            f"margin {signed(ph['s1_margin'])} → {signed(ph['zh_margin'])}, i.e., 1 bf16 step and 3 bf16 steps from zero — a 4-step / 0.500-nat shift); "
            f"{ph['rows_moved']}/24 rows moved despite `zero_hook` sharing the exact same "
            f"24 rows, order, and padding (max length {ph['batch_max_len']}) as Stage 1 shard `{ph['stage1_shard']}`, "
            f"ruling out batch composition and padding."
        )
    return (
        f"In Stage 2 (`L_patch/L_max = {spec['L_patch']}/{spec['L_max']} = {spec['normalized_patch_depth']:.3f}`, "
        f"`discovery_signal_present = {spec['discovery_signal_present']}`, `discovery_lodo_d = {spec['discovery_lodo_d']:.3f}`, "
        f"`cos_triumph_with_v_yes_ctrl = {signed(spec['cos_triumph_with_v_yes_ctrl'])}`, "
        f"`shift_to_resid_norm_ratio` = {ratios['L_patch']:.3f} at `L_patch` vs {ratios['L_max']:.3f} at `L_max`), "
        f"H36 batch reachability passed ({h36['rows_changed']}/{h36['rows']} rows changed, min logit Δ={h36['logits_min_row_max_abs_diff']:.3f}), "
        f"but the zero-hook integrity guard failed (`max_abs_diff = {zh['max_abs_diff']:.3f}` > 0.125, "
        f"`max_abs_candidate_logit_diff = {zh['max_abs_candidate_logit_diff']:.3f}`, `yes_flips = {zh['yes_flips']}`), "
        f"correctly aborting Stage 2 causal sweeps without loosening the guard.{detail}{gap_note} "
        f"Together with Qwen's exact `0.000` zero-hook match, this pattern points to apparent NDIF backend/replica drift "
        f"between batches 22 and 23 (an inference, as remote logs name no replica) rather than padding, batch composition, or a hook bug."
    )


def findings(index, models):
    first = [m["attempts"][0] for m in models]
    s1_models = [c for m in models if (c := latest_with_stage1(m)) is not None]
    s2_models = [c for m in models if (c := latest_with_stage2_complete(m)) is not None]
    r1_complete = sum(a["status"] == "complete" for a in first)
    r2_attempts = [m["attempts"][1] for m in models if len(m["attempts"]) == 2]
    r2_complete = sum(a["status"] == "complete" for a in r2_attempts)
    r2_s1_complete = sum(scan.STAGE1 in a for a in r2_attempts)
    eligible = sum(retryable(a) for a in first)

    if r2_attempts:
        r2_sentence = (f"The single Round 2 resumable retry targeted {plural(len(r2_attempts), 'retry-eligible model')}, "
                       f"completed Stage 1 in **{r2_s1_complete}/{len(r2_attempts)}**, and completed full Stage 1+2 "
                       f"in **{r2_complete}/{len(r2_attempts)}** (aborted at Stage 2 zero-hook integrity guard).")
    elif eligible:
        r2_sentence = f"Round 1 yielded {plural(eligible, 'retry-eligible model')}; no Round 2 archive is present."
    else:
        r2_sentence = "Round 1 yielded zero retry-eligible models; no Round 2 retry was run."

    s1_raw_pass = sum(c[scan.STAGE1]["observational_conjunction_emerges"] for c in s1_models)
    s1_orth_pass = sum(
        c[scan.STAGE1]["questions"][TRIUMPH_Q]["ridge"]["v_triumph_q_orth"]["peak"]["underdog_triumph_conjunctive_pass"]
        and not c[scan.STAGE1]["questions"][TRIUMPH_Q]["ridge"]["v_triumph_q_orth"]["layer0_floor"]["underdog_triumph_conjunctive_pass"]
        for c in s1_models
    )
    g4_nec = sum(c["verdict"]["g4_necessity_pass"] for c in s2_models)
    g4_suf = sum(c["verdict"]["g4_sufficiency_pass"] for c in s2_models)
    g4_pt = sum(c["verdict"]["g4_beats_passthrough"] for c in s2_models)
    g4_sel_with_dir = sum(
        c["verdict"]["g4_selectivity_pass"] and c["verdict"]["g4_necessity_pass"] and c["verdict"]["g4_sufficiency_pass"]
        for c in s2_models
    )
    exp_ing = sum(c[scan.STAGE2]["scoring"]["exploratory_ingredient_composition_pass"] for c in s2_models)
    nondiag_ing = sum(
        c[scan.STAGE2]["scoring"]["exploratory_ingredient_composition_pass"]
        and ingredient_control_diagnostics(c)["yes_ctrl_passes_both"]
        for c in s2_models
    )

    ing_summary = (
        f"Exploratory ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) passed in "
        f"**{exp_ing}/{len(s2_models)}**, but is **non-diagnostic** ({nondiag_ing}/{exp_ing} pass where generic "
        f"`yes_ctrl` passes the exact same rule due to control-question saturation on `FW` and `UL`)."
        if s2_models and nondiag_ing else
        f"Exploratory ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) passed in **{exp_ing}/{len(s2_models)}**."
    )

    md_fixed_notes = []
    for c in s1_models:
        for row in c[scan.STAGE1]["questions"][TRIUMPH_Q]["mean_diff"]["v_triumph_q_orth"]["depth_curve"]:
            if row["underdog_triumph_conjunctive_pass"]:
                s = row["sealed"]
                md_fixed_notes.append(
                    f"{name(c['model_id'])} `mean_diff` clears at fixed L{row['layer']} only "
                    f"(interaction p={probability(s['conjunctive_int']['joint_p'])}, simple contrasts "
                    f"{probability(s['uw_vs_fw']['joint_p'])}, {probability(s['uw_vs_ul']['joint_p'])}, "
                    f"{probability(s['uw_vs_fl']['joint_p'])})"
                )
    md_summary_clause = (
        "`mean_diff` discovery-selected peaks miss in both; " + "; ".join(md_fixed_notes)
        if md_fixed_notes else "`mean_diff` misses in both"
    )

    paragraphs = [
        (f"Round 1 completed **{r1_complete}/{len(first)}** `m014_core` models (`Qwen2.5-7B-Instruct` complete; "
         f"`Llama-3.1-8B-Instruct` failed after 4 validated shards during a transient NDIF cluster outage; "
         f"`Qwen3-14B` skipped `COLD`). {r2_sentence} "
         f"Across **{plural(len(s1_models), 'Stage 1-complete model')}**, the primary Stage 1 observational endpoint "
         f"`observational_conjunction_emerges` (un-orthogonalized `v_triumph_q`, ridge) passed in **{s1_raw_pass}/{len(s1_models)}**. "
         f"The secondary/diagnostic control-orthogonalized ridge probe `v_triumph_q_orth` cleared `underdog_triumph_conjunctive` "
         f"in **{s1_orth_pass}/{len(s1_models)}** models ({md_summary_clause}; Qwen passes at one depth `L18` only "
         f"without across-depth correction, whereas Llama passes across `L12–L32`; never causally patched in Stage 2; "
         f"tracks the model's own triumph answer within cells). "
         f"Across **{plural(len(s2_models), 'Stage 2-complete model')}**, Gate G4 formal necessity passed in **{g4_nec}/{len(s2_models)}**, "
         f"formal sufficiency passed in **{g4_suf}/{len(s2_models)}**, "
         f"selectivity with necessity and sufficiency passing in the expected direction passed in **{g4_sel_with_dir}/{len(s2_models)}**, "
         f"and `g4_beats_passthrough` passed in **{g4_pt}/{len(s2_models)}**. "
         f"{ing_summary}"),
        _overview_table(models),
    ]

    for c in s1_models:
        m = name(c["model_id"])
        s1 = c[scan.STAGE1]
        s2 = c.get(scan.STAGE2)
        pk_raw = s1["questions"][TRIUMPH_Q]["ridge"]["v_triumph_q"]["peak"]
        text = (
            f"**{m} (Round {c['round']}).** In Stage 1, primary un-orthogonalized `v_triumph_q` (ridge) peaks at L{pk_raw['layer']} "
            f"(C={pk_raw['C']}) with strong alignment to the control-question Yes motor axis "
            f"(`cos_with_v_yes_ctrl = {signed(pk_raw['cos_with_v_yes_ctrl'])}`) and misses the formal conjunction gate "
            f"(`{pk_raw['pattern_label']}`, `conjunctive_int` d={pk_raw['sealed']['conjunctive_int']['paired_d']:.3f}, "
            f"joint p={probability(pk_raw['sealed']['conjunctive_int']['joint_p'])}, "
            f"`uw_vs_fw` p={probability(pk_raw['sealed']['uw_vs_fw']['joint_p'])}, "
            f"`uw_vs_ul` p={probability(pk_raw['sealed']['uw_vs_ul']['joint_p'])}, "
            f"`uw_vs_fl` p={probability(pk_raw['sealed']['uw_vs_fl']['joint_p'])}). "
            + _orth_caveats_prose(c)
        )
        if s2 is not None and s2.get("status") == "complete":
            spec = s2["patch_spec"]
            sc = s2["scoring"]
            nec = sc["necessity"]
            suf_p = sc["sufficiency"]["pooled"]
            suf_ul = sc["sufficiency"]["underdog_loss"]
            suf_fl = sc["sufficiency"]["favorite_loss"]
            yc = np.asarray(sc["within_story_delta_margins"]["yes_ctrl"])
            ratios = spec["shift_to_resid_norm_ratio"]
            text += (
                f" In Stage 2 (`L_patch/L_max = {spec['L_patch']}/{spec['L_max']} = {spec['normalized_patch_depth']:.3f}`, "
                f"`discovery_signal_present = {spec['discovery_signal_present']}`, `discovery_lodo_d = {spec['discovery_lodo_d']:.3f}`, "
                f"`cos_triumph_with_v_yes_ctrl = {signed(spec['cos_triumph_with_v_yes_ctrl'])}`, "
                f"`shift_to_resid_norm_ratio` = {ratios['L_patch']:.3f} at `L_patch` vs {ratios['L_max']:.3f} at `L_max`), "
                f"patching `triumph_q` strongly shifts `is_underdog_triumph` (UW necessity {signed(nec['triumph']['delta'])} nats, "
                f"p={probability(nec['triumph']['p_two_sided'])}, pass-through advantage "
                f"{signed(nec['controls']['pass_through']['advantage']['delta'])} nats = {rate(_pt_fraction(nec))} of treatment shift; "
                f"pooled non-UW sufficiency {signed(suf_p['triumph']['delta'])} nats, p={probability(suf_p['triumph']['p_two_sided'])}, "
                f"pass-through advantage {signed(suf_p['controls']['pass_through']['advantage']['delta'])} nats = "
                f"{rate(_pt_fraction(suf_p))} of treatment shift; note that beating `L_max` pass-through is not evidence of a "
                f"localized triumph circuit because the relative dose is {ratios['L_patch']:.3f} at L{spec['L_patch']} vs "
                f"{ratios['L_max']:.3f} at L{spec['L_max']} and neither `yes_ctrl` nor `valence_control` has an L{spec['L_max']} arm). "
                f"Gate G4 fails question selectivity because `triumph_q` shifts control questions nearly as strongly on UW "
                f"(`was_underdog` {signed(nec['question_selectivity']['was_underdog']['delta'])}, "
                f"`did_win` {signed(nec['question_selectivity']['did_win']['delta'])}) and shifts `did_win` *more* than "
                f"`is_underdog_triumph` on `UL` ({signed(suf_ul['question_selectivity']['did_win']['delta'])} vs "
                f"{signed(suf_ul['triumph']['delta'])}) and `FL` ({signed(suf_fl['question_selectivity']['did_win']['delta'])} vs "
                f"{signed(suf_fl['triumph']['delta'])}); raw `yes_ctrl` on UW shifts `was_underdog` {signed(yc[:,0,0].mean())}, "
                f"`did_win` {signed(yc[:,0,1].mean())}, `is_underdog_triumph` {signed(yc[:,0,2].mean())}; and `triumph_q` loses to "
                f"`valence_control` on UW ({signed(nec['controls']['valence_control']['delta'])} nats, advantage "
                f"{signed(nec['controls']['valence_control']['advantage']['delta'])}, "
                f"p={probability(nec['controls']['valence_control']['advantage']['p_two_sided'])}). "
                + _ingredient_caveat_prose(c)
            )
        elif s2 is not None:
            text += " " + _llama_zero_hook_prose(c)
        paragraphs.append(text)

    return "\n\n".join(paragraphs)


def instruments():
    return "\n\n".join((
        "UW is underdog win, FW favorite win, UL underdog loss, and FL favorite loss. The M012 battery provides four "
        "discovery domains (24 quadruplets) and four disjoint sealed domains (24 quadruplets). All Stage 1 and Stage 2 "
        "findings use sealed stories only; all directions, layers, penalties, and patch amplitudes are fit strictly on discovery.",
        "Stage 1 extracts residual streams at the neutral `Answer:` final token across a nine-layer depth grid "
        "(Layer 0 embedding floor plus eight evenly spaced decoder blocks up to `L_max`) for all three Yes/No questions "
        "(`was_underdog`, `did_win`, `is_underdog_triumph`), together with candidate ` Yes` / ` No` logits and full-vocabulary `log_z`. "
        "Because every prompt ends on the identical `Answer:` token, the Layer-0 floor is identically `0.000` (a pipeline sanity check "
        "rather than lexical-control evidence). Ridge designs are normalized by RMS row norm before fitting so penalty `C` is comparable "
        "across depths, and refit p-values use the scale-normalized paired-d statistic (`scaled_refit_p`, `joint_p = max(sign_flip_p, scaled_refit_p)`). "
        "`v_triumph_q_orth` (secondary/diagnostic) projects out the discovery average control-question Yes motor axis `v_yes_ctrl` "
        "inside every LODO fold and final fit.",
        "Stage 2 freezes `L_patch` strictly inside the interior non-floor grid (`layers[1:-1]`, excluding Layer 0 and `L_max`) "
        "from discovery `is_underdog_triumph` `v_triumph_q` LODO paired d, validates H36 batch reachability on four mixed-length "
        "sealed prompts (never loosening the guard if bf16 rounding causes an abort) and zero-hook bfloat16 integrity (`<= 0.125` nats, "
        "zero Yes flips), then sweeps signed `triumph_q`, matched `yes_ctrl`, six controls (`random_0..2`, `shuffled_control`, "
        "`valence_control` fit on discovery `did_win`, and `pass_through` applying `triumph_q` at `L_max`), plus exploratory "
        "Löwdin-orthogonalized ingredient injections (`status_t` on FW/FL, `outcome_t` on UL/FL, outside formal `g4_*`).",
        "Per PR #108 reporting rules, every G4 verdict is reported alongside: (1) pass-through advantage as a fraction of treatment shift "
        "and `shift_to_resid_norm_ratio` at both `L_patch` and `L_max`; (2) necessity and sufficiency status alongside selectivity "
        "(never quoting `g4_selectivity_pass` alone); (3) exact H36 reachability and zero-hook metrics; (4) `yes_ctrl` raw shifts, "
        "`cos_triumph_with_v_yes_ctrl`, `discovery_signal_present`, `L_patch / L_max`, and per-domain sealed shifts; and (5) explicit "
        "exploratory labeling of ingredient composition (including control-saturation non-diagnosticity against `yes_ctrl`).",
    ))


def _stage1_tables(attempts):
    peak_rows = []
    depth_rows = []
    ctrl_rows = []
    for a in attempts:
        if scan.STAGE1 not in a:
            continue
        m = name(a["model_id"])
        s1 = a[scan.STAGE1]["questions"]
        for est in ("ridge", "mean_diff"):
            for dname in ("v_triumph_q", "v_triumph_q_orth"):
                probe = s1[TRIUMPH_Q][est][dname]
                for site_name in ("layer0_floor", "peak"):
                    row = probe[site_name]
                    s = row["sealed"]
                    peak_rows.append((
                        m, est, dname, site_name, f"L{row['layer']}",
                        UNAVAILABLE if row["C"] is None else str(row["C"]),
                        f"`{row['pattern_label']}`",
                        f"{signed(s['conjunctive_int']['delta'])} / d={s['conjunctive_int']['paired_d']:.3f} ({probability(s['conjunctive_int']['joint_p'])}, flip {probability(s['conjunctive_int']['sign_flip_p'])})",
                        f"{signed(s['uw_vs_fw']['delta'])} ({probability(s['uw_vs_fw']['joint_p'])})",
                        f"{signed(s['uw_vs_ul']['delta'])} ({probability(s['uw_vs_ul']['joint_p'])})",
                        f"{signed(s['uw_vs_fl']['delta'])} ({probability(s['uw_vs_fl']['joint_p'])})",
                        f"{signed(s['ul_vs_fl']['delta'])} ({probability(s['ul_vs_fl']['joint_p'])})",
                        signed(row.get("cos_with_v_yes_ctrl")),
                    ))
            for dname in ("v_status_t", "v_outcome_t", "v_parity_t"):
                for qname in metrics.QUESTIONS:
                    row = s1[qname][est][dname]["peak"]
                    tgt = metrics.TARGETS[dname]
                    st = row["sealed"][tgt]
                    ctrl_rows.append((
                        m, qname, est, dname, f"L{row['layer']}",
                        UNAVAILABLE if row["C"] is None else str(row["C"]),
                        signed(st["delta"]), f"{st['paired_d']:.3f}",
                        probability(st["joint_p"]), probability(st["sign_flip_p"]),
                        number(st["auroc"]), signed(row.get("cos_with_v_yes_ctrl")),
                    ))
        for dname in ("v_triumph_q", "v_triumph_q_orth"):
            for row in s1[TRIUMPH_Q]["ridge"][dname]["depth_curve"]:
                s = row["sealed"]
                depth_rows.append((
                    m, dname, f"L{row['layer']}", str(row["C"]), f"`{row['pattern_label']}`",
                    f"{s['conjunctive_int']['paired_d']:+.3f}",
                    probability(s["conjunctive_int"]["scaled_refit_p"]),
                    probability(s["uw_vs_fw"]["joint_p"]),
                    probability(s["uw_vs_ul"]["joint_p"]),
                    probability(s["uw_vs_fl"]["joint_p"]),
                    signed(s["ul_vs_fl"]["delta"]),
                    number(s["conjunctive_int"]["auroc"]),
                    signed(row.get("cos_with_v_yes_ctrl")),
                ))

    return "\n\n".join((
        "### Stage 1 · Question-prompt probing (`is_underdog_triumph` peaks, Layer-0 floor, and depth curves)",
        "Layer-0 floor values are identically `0.000` because every prompt ends on the identical `Answer:` token (a sanity check rather than a lexical control). "
        "`v_triumph_q_orth` is pre-registered as secondary/diagnostic and was never causally patched in Stage 2.",
        table((
            "Model", "Estimator", "Direction", "Site", "Layer", "C", "Pattern",
            "Interaction Δ / d (joint p, flip p)", "UW−FW (joint p)", "UW−UL (joint p)",
            "UW−FL (joint p)", "UL−FL (joint p)", "`cos(v_yes_ctrl)`",
        ), peak_rows),
        "#### Stage 1 depth curve across all 8 non-floor layers + Layer-0 floor (`is_underdog_triumph`, ridge)",
        table((
            "Model", "Direction", "Layer", "C", "Pattern", "Int. d", "Scaled refit p",
            "UW−FW p", "UW−UL p", "UW−FL p", "UL−FL Δ", "Int. AUC", "`cos(v_yes_ctrl)`",
        ), depth_rows),
        "#### Stage 1 ingredient, parity, and control-question probes (discovery peaks)",
        table((
            "Model", "Question", "Estimator", "Direction", "Layer", "C", "Δ", "Paired d",
            "Joint p", "Flip p", "AUROC", "`cos(v_yes_ctrl)`",
        ), ctrl_rows),
    ))


def _stage2_spec_and_guards(attempts):
    spec_rows = []
    guard_rows = []
    notes = []
    for a in attempts:
        if scan.STAGE2 not in a:
            continue
        m = name(a["model_id"])
        s2 = a[scan.STAGE2]
        spec = s2["patch_spec"]
        ch = s2.get("checks", {})
        spec_rows.append((
            m, f"L{spec['L_patch']} / L{spec['L_max']} ({spec['normalized_patch_depth']:.3f})",
            str(spec["C"]), f"{spec['discovery_lodo_d']:.3f}", str(spec["discovery_signal_present"]),
            signed(spec["cos_triumph_with_v_yes_ctrl"]),
            f"{spec['shift_norms']['triumph_q']:.3f}",
            f"{spec['shift_to_resid_norm_ratio']['L_patch']:.4f} / {spec['shift_to_resid_norm_ratio']['L_max']:.4f}",
            f"{signed(spec['cos_status_outcome_before_orthogonalization'])} → {signed(spec['cos_status_outcome_after_orthogonalization'], 6)}",
        ))
        h36 = ch.get("reachability")
        zh = ch.get("zero_hook")
        sg = ch.get("shortest_singleton")
        guard_rows.append((
            m,
            f"{h36['rows_changed']}/{h36['rows']}" if h36 else UNAVAILABLE,
            f"{h36['logits_min_row_max_abs_diff']:.4f}" if h36 else UNAVAILABLE,
            f"{h36['residual_min_row_max_abs_diff']:.4f}" if h36 else UNAVAILABLE,
            f"{zh['max_abs_diff']:.6f}" if zh else UNAVAILABLE,
            f"{zh['max_abs_candidate_logit_diff']:.6f}" if zh else UNAVAILABLE,
            str(zh["yes_flips"]) if zh else UNAVAILABLE,
            f"{zh['strict_pass']} / {zh['pass_bfloat16']}" if zh else UNAVAILABLE,
            f"{sg['max_abs_log_odds_diff']:.4f}" if sg else UNAVAILABLE,
        ))
        if zh and not zh["pass_bfloat16"]:
            notes.append(_llama_zero_hook_prose(a))
    parts = [
        "### Stage 2 · Frozen patch geometry, H36 reachability, and zero-hook integrity",
        table((
            "Model", "`L_patch / L_max` (norm)", "C", "Discovery LODO d", "`discovery_signal_present`",
            "`cos(triumph_q, v_yes_ctrl)`", "Shift norm", "`shift/resid` (`L_patch` / `L_max`)",
            "`cos(status_t, outcome_t)` pre→post Löwdin",
        ), spec_rows),
        table((
            "Model", "H36 rows changed", "H36 min logit Δ", "H36 min resid Δ",
            "Zero-hook max |Δ margin|", "Zero-hook max |Δ logit|", "Zero-hook flips",
            "Strict / bf16 pass", "Stage 2 singleton |Δ log-odds|",
        ), guard_rows),
    ]
    parts.extend(notes)
    return "\n\n".join(parts)


def _stage2_causal_tables(attempts):
    g4_rows = []
    ctrl_rows = []
    sel_rows = []
    yes_ctrl_rows = []
    domain_rows = []
    ing_rows = []
    ing_notes = []

    for a in attempts:
        if scan.STAGE2 not in a or a[scan.STAGE2].get("status") != "complete":
            continue
        m = name(a["model_id"])
        sc = a[scan.STAGE2]["scoring"]
        ing_diag = ingredient_control_diagnostics(a)
        ing_notes.append(_ingredient_caveat_prose(a))

        readouts = [("UW (necessity, −1×)", sc["necessity"])] + [
            (f"{cell} (sufficiency, +1×)", sc["sufficiency"][cell])
            for cell in ("favorite_win", "underdog_loss", "favorite_loss", "pooled")
        ]
        for label, r in readouts:
            t = r["triumph"]
            pt = r["controls"]["pass_through"]
            pt_frac = _pt_fraction(r)
            g4_rows.append((
                m, label, f"{signed(t['delta'])} ({probability(t['p_two_sided'])})",
                rate(t["yes_flip_rate"]), f"{rate(t['yes_to_no_rate'])} / {rate(t['no_to_yes_rate'])}",
                f"{signed(pt['delta'])} ({probability(pt['p_two_sided'])})",
                f"{signed(pt['advantage']['delta'])} ({probability(pt['advantage']['p_two_sided'])})",
                rate(pt_frac),
                f"dir={r['directional_pass']}, sel={r['selectivity_pass']}, ctrl={r['beats_controls']}, pt={r['beats_passthrough']}",
            ))
            for cname in metrics.CONTROLS:
                c = r["controls"][cname]
                ctrl_rows.append((
                    m, label, cname, f"{signed(c['delta'])} ({probability(c['p_two_sided'])})",
                    f"{signed(c['advantage']['delta'])} ({probability(c['advantage']['p_two_sided'])})",
                    str(c["passed"]),
                ))
            for qname in metrics.QUESTIONS[:metrics.TRIUMPH]:
                qs = r["question_selectivity"][qname]
                sel_rows.append((
                    m, label, qname, f"{signed(qs['delta'])} ({probability(qs['p_two_sided'])})",
                    f"{qs['mean_abs_control_question_shift']:.3f} vs {0.5 * qs['mean_abs_triumph_shift']:.3f} ({qs['magnitude_pass']})",
                    f"{qs['treatment_index']:+.3f} vs {qs['yes_ctrl_index']:+.3f}",
                    f"{signed(qs['index_advantage']['delta'])} ({probability(qs['index_advantage']['p_two_sided'])})",
                    str(qs["passed"]),
                ))

        yc = np.asarray(sc["within_story_delta_margins"]["yes_ctrl"])
        for ci, cell in enumerate(metrics.CELLS):
            yes_ctrl_rows.append((
                m, cell, "-1×" if ci == 0 else "+1×",
                signed(float(yc[:, ci, 0].mean())),
                signed(float(yc[:, ci, 1].mean())),
                signed(float(yc[:, ci, 2].mean())),
            ))

        for dom, info in sorted(sc["per_domain_sealed_shifts"].items()):
            md = info["mean_delta_margins"]
            domain_rows.append((
                m, dom, str(info["n_quadruplets"]),
                signed(md["triumph_suppress_uw"][0][2]),
                signed(md["pass_through"][0]),
                signed(md["valence_control"][0]),
                signed(md["yes_ctrl"][0][2]),
                " / ".join(signed(md["triumph_inject_non_uw"][i][2]) for i in range(3)),
            ))

        nondiag_suffix = " (exploratory; non-diagnostic — `yes_ctrl` passes same rule)" if ing_diag["yes_ctrl_passes_both"] else " (exploratory)"
        for arm_key, diag_key, arm_label in (
            ("status_inject", "status_t", "status_t (+1× on FW/FL)"),
            ("outcome_inject", "outcome_t", "outcome_t (+1× on UL/FL)"),
        ):
            ing = sc[arm_key]
            for cell, qdict in ing["readouts"].items():
                if cell == "favorite_loss":
                    cell_sel = ing_diag[diag_key]["fl_selectivity"]
                    fl_sel_pass = metrics.m013._positive(cell_sel)
                    cell_status = (
                        "FL selective (exploratory; `yes_ctrl` also favors `did_win` on FL)"
                        if fl_sel_pass else "FL not selective (exploratory)"
                    )
                else:
                    cell_sel = ing["selectivity"]
                    cell_status = f"{ing['passed']}{nondiag_suffix}"
                ing_rows.append((
                    m, arm_label, cell,
                    f"{signed(qdict['was_underdog']['delta'])} ({probability(qdict['was_underdog']['p_two_sided'])}, flip {rate(qdict['was_underdog']['yes_flip_rate'])})",
                    f"{signed(qdict['did_win']['delta'])} ({probability(qdict['did_win']['p_two_sided'])}, flip {rate(qdict['did_win']['yes_flip_rate'])})",
                    f"{signed(qdict['is_underdog_triumph']['delta'])} ({probability(qdict['is_underdog_triumph']['p_two_sided'])}, flip {rate(qdict['is_underdog_triumph']['yes_flip_rate'])})",
                    f"{signed(cell_sel['delta'])} ({probability(cell_sel['p_two_sided'])})",
                    cell_status,
                ))

    return "\n\n".join((
        "### Stage 2 · Gate G4 causal readouts and pass-through comparison",
        "Pass-through fraction is `pass_through_advantage / |Δ_triumph|`. Values near 1.0 show that injecting the same vector "
        "at `L_max` produces a much smaller logit shift than at `L_patch`, **not** that the effect is a localized triumph circuit "
        "(relative dose is 0.433 of residual norm at `L21` vs 0.157 at `L28`, and neither `yes_ctrl` nor `valence_control` has an "
        "`L28` arm). Never interpret `g4_selectivity_pass` in isolation from necessity and sufficiency.",
        table((
            "Model", "Readout", "Treatment Δ (p)", "Yes flip rate", "Yes→No / No→Yes",
            "Pass-through Δ at `L_max` (p)", "PT advantage Δ (p)", "PT adv. frac.", "Sub-gates",
        ), g4_rows),
        "#### Gate G4 control comparisons (`random_0..2`, `shuffled_control`, `valence_control`, `pass_through`)",
        table(("Model", "Readout", "Control", "Control Δ (p)", "Treatment advantage Δ (p)", "Pass"), ctrl_rows),
        "#### Gate G4 question selectivity (`triumph_q` vs `yes_ctrl` index and `<= 0.5 |Δt|` magnitude bound)",
        table((
            "Model", "Readout", "Control question", "Control Q Δ (p)",
            "`mean(|Δq|)` vs `0.5 mean(|Δt|)`", "`t_idx` vs `yes_ctrl_idx`", "Index advantage Δ (p)", "Pass",
        ), sel_rows),
        "#### `yes_ctrl` raw sealed shifts (required PR #108 reporting)",
        table(("Model", "Cell", "Sign", "`was_underdog` Δ", "`did_win` Δ", "`is_underdog_triumph` Δ"), yes_ctrl_rows),
        "#### Per-domain sealed shifts (descriptive, required PR #108 reporting)",
        table((
            "Model", "Sealed domain", "n", "UW suppress Δ", "UW pass-through Δ",
            "UW valence Δ", "UW `yes_ctrl` Δ", "Non-UW inject Δ (FW / UL / FL)",
        ), domain_rows),
        "### Stage 2 · Exploratory ingredient composition (`status_t`, `outcome_t` — outside formal `g4_*`, non-diagnostic)",
        "These ingredient sweeps use symmetric Löwdin orthogonalization and have no matched random, valence, shuffled, "
        "or pass-through interventions; they are explicitly exploratory and outside formal Gate G4.",
        *ing_notes,
        table((
            "Model", "Arm", "Cell", "`was_underdog` Δ (p, flip)", "`did_win` Δ (p, flip)",
            "`is_underdog_triumph` Δ (p, flip)", "Ingredient selectivity Δ (p)", "Exploratory status",
        ), ing_rows),
    ))


def _m013_cross_check_table(models):
    rows = []
    notes = []
    for model in models:
        best = max(model["attempts"], key=lambda a: len(a.get("stage1_shards", {}).get("shards", [])))
        cc = m013_cross_check_stats(best)
        if cc is None:
            rows.append((name(model["model_id"]), f"Round {best['round']}", "0/576", UNAVAILABLE, UNAVAILABLE, UNAVAILABLE, UNAVAILABLE, UNAVAILABLE))
        else:
            drifted = cc["drifted_batches"]
            if not drifted:
                drift_txt = "0/24 batches (bit-identical)"
            else:
                drift_txt = ", ".join(
                    f"batch {d['batch']} (`{d['file']}`: {d['logit_rows_moved']}/24 logits, {d['margin_rows_moved']}/24 margins)"
                    for d in drifted
                )
                notes.append(
                    f"For `{name(model['model_id'])}` (Round {best['round']}), batches 0–22 are bit-identical (`0.000`) to M013; "
                    f"drift is confined exclusively to unhooked {drift_txt}."
                )
            rows.append((
                name(model["model_id"]), f"Round {best['round']}",
                f"{cc['rows_compared']}/576 (sealed {cc['sealed_rows_compared']}/288)",
                f"{cc['max_abs_logit_diff']:.6f}", f"{cc['max_abs_margin_diff']:.6f}",
                f"{cc['max_abs_logz_diff']:.6f}", str(cc["yes_flips"]), drift_txt,
            ))
    parts = [
        "### Stage 1 unpatched behavioral logit cross-check against M013",
        table((
            "Model", "Attempt", "Rows compared", "Max |Δ logit|", "Max |Δ margin|", "Max |Δ log_z|", "Yes flips", "Drifted batches",
        ), rows),
    ]
    parts.extend(notes)
    return "\n\n".join(parts)


def evidence(index, models):
    dry = index["dry_run"]
    runs = index["invocations"]
    run_rows = [
        (r["round"], r["started_at"], r["finished_at"], r["scanner_exit_code"], len(r["roster"]))
        for r in runs
    ]
    attempt_rows = []
    for model in models:
        for a in model["attempts"]:
            s1 = a.get("stage1_shards")
            if s1:
                s1_txt = f"{len(s1['shards'])}/{s1['expected_batches']} (reused {s1['preexisting_shards']})"
                if "singleton_shard" in s1:
                    s1_txt += " + singleton"
            else:
                s1_txt = UNAVAILABLE
            s2 = a.get("stage2_shards")
            if s2:
                total_s2 = sum(len(arm["shards"]) for arm in s2["arms"].values())
                exp_s2 = sum(arm["expected_batches"] for arm in s2["arms"].values())
                s2_txt = f"{total_s2}/{exp_s2} arms + {len(s2['guards'])}/4 guards"
            else:
                s2_txt = UNAVAILABLE
            errs = "; ".join(f"{k} ({v})" for k, v in a["errors"].items()) or UNAVAILABLE
            attempt_rows.append((
                name(a["model_id"]), a["round"], a["status"], a["ndif_deployment_level"] or UNAVAILABLE,
                s1_txt, s2_txt,
                UNAVAILABLE if a["jobs_submitted_at_last_snapshot"] is None else a["jobs_submitted_at_last_snapshot"],
                errs,
            ))

    parts = [
        (f"The local pre-registration record rests on local file timestamps (`{index['preregistration_recorded_at']}` vs "
         f"Round 1 launch `{runs[0]['started_at']}`) and was first committed alongside the results. "
         f"The dry-run planned **{dry['forward_batches_per_model']}** forward batches per model "
         f"({dry['stages']['stage1_questions']['batches']} Stage 1 + 1 Stage 1 singleton; "
         f"{dry['stages']['stage2_causal']['batches']} Stage 2 arm batches + 1 zero-hook + 2 H36 reachability + 1 Stage 2 singleton). "
         f"Live flags: preset `{index['options']['preset']}`, seed `{index['options']['seed']}`, "
         f"`skip_cold={index['options']['skip_cold']}`, timeout `{index['options']['timeout']}` s, "
         f"batch size `{index['options']['batch_size']}`."),
        table(("Round", "Started UTC", "Finished UTC", "Scanner exit", "Models"), run_rows),
        table((
            "Model", "Round", "Status", "NDIF", "Stage 1 shards", "Stage 2 shards",
            "Jobs at last snapshot", "Sanitized errors",
        ), attempt_rows),
        _m013_cross_check_table(models),
    ]

    r1_s1 = [m["attempts"][0] for m in models if scan.STAGE1 in m["attempts"][0]]
    r1_s2_any = [a for a in r1_s1 if scan.STAGE2 in a]
    r1_s2_done = [a for a in r1_s2_any if a[scan.STAGE2].get("status") == "complete"]
    if r1_s1:
        parts.append("## Round 1 sealed measurements")
        parts.append(_stage1_tables(r1_s1))
        if r1_s2_any:
            parts.append(_stage2_spec_and_guards(r1_s2_any))
        if r1_s2_done:
            parts.append(_stage2_causal_tables(r1_s2_done))

    r2_attempts = [m["attempts"][1] for m in models if len(m["attempts"]) == 2]
    r2_s1 = [a for a in r2_attempts if scan.STAGE1 in a]
    r2_s2_any = [a for a in r2_s1 if scan.STAGE2 in a]
    r2_s2_done = [a for a in r2_s2_any if a[scan.STAGE2].get("status") == "complete"]
    if r2_s1:
        parts.append("## Round 2 sealed measurements")
        parts.append(_stage1_tables(r2_s1))
        if r2_s2_any:
            parts.append(_stage2_spec_and_guards(r2_s2_any))
        if r2_s2_done:
            parts.append(_stage2_causal_tables(r2_s2_done))
        elif r2_s2_any:
            parts.append("Round 2 completed 0 Stage 2 causal sweeps after the zero-hook integrity guard aborted; "
                         "no Round 2 Stage 2 causal sweep tables apply.")
    elif r2_attempts:
        summary_bits = ", ".join(f"`{name(a['model_id'])}` ({a['status']}, NDIF {a['ndif_deployment_level'] or UNAVAILABLE})" for a in r2_attempts)
        parts.append(f"Round 2 targeted {summary_bits} and completed 0 models; no Round 2 measurement tables apply.")

    return "\n\n".join(parts)


def sections(index, models):
    return dict(
        findings=findings(index, models),
        instruments=instruments(),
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
