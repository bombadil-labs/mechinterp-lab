"""Render the byte-checked M013 findings, instruments and evidence blocks."""
from __future__ import annotations

import argparse

import numpy as np

from package_results import HERE, MODELS, OUT, read, retryable, scan, slug
from probe_replay import METHODS, SITES, anchor_inputs

UNAVAILABLE = "—"
OPEN = "open_last_token"
INTERACTION = "conjunctive_int"
POOLED = "pooled_underdog"
SIMPLE = ("uw_vs_fw", "uw_vs_ul", "uw_vs_fl", "ul_vs_fl")
ENDPOINT = "underdog_triumph_conjunctive"

# Post-hoc read-only shard replay on the five scorable Round 1 models in roster order.
# Numerators use the registered 1,000 refits, scaled by the discovery interaction RMS.
RIDGE_SCALED_REFIT = dict(zip(MODELS[:5], ((1, 389, 90), (1, 638, 773), (47, 958, 541),
                                          (13, 734, 962), (1, 917, 828))))
# Mean-removed AUROC and exact joint p numerator over 1001, spread-equalized AUROC,
# linear parity AUROC, and RBF UW vs FL.
RBF_POST_HOC = dict(zip(MODELS[:5], ((.585, 734, .948, 1., .601), (.632, 226, .977, 1., .559),
                                     (.517, 850, 1., 1., .630), (.469, 641, 1., 1., .566),
                                     (.575, 701, 1., 1., .660))))
L1_FAVORITE = ("L1", "underdog_vs_favorite")
PLOT_CONTROLS = tuple(("L2_plot_prompt", "underdog_triumph_vs_" + group)
                      for group in ("dominant_favorite", "underdog_defeat", "favorite_collapse"))


def name(repo):
    return repo.split("/", 1)[1]


def number(x, places=3):
    return UNAVAILABLE if x is None else f"{x:.{places}f}"


def probability(x):
    if x is None:
        return UNAVAILABLE
    count = round(x * (scan.metrics.DRAWS + 1))
    return f"{count}/{scan.metrics.DRAWS + 1}"


def rate(x):
    return f"{100*x:.1f}%"


def effect(row, *, p="p_two_sided", auc=False):
    text = f"{row['delta']:+.3f} ({probability(row[p])})"
    if auc:
        text += f", AUC {number(row['auroc'])}"
    return text


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def load(out=OUT):
    index = read(out / "scale_summary.json")
    assert [row["model_id"] for row in index["models"]] == MODELS
    assert all(row["filename"] == f"{slug(row['model_id'])}.json" for row in index["models"])
    return index, [read(out / row["filename"]) for row in index["models"]]


def round1(models):
    return [model["attempts"][0] for model in models]


def behavior(attempt):
    return attempt.get("behavioral", {}).get("sealed")


def act(attempt):
    return attempt.get("act_vocabulary", {}).get("sealed")


def primary(attempt):
    return attempt.get("representations", {}).get(OPEN, {}).get(INTERACTION, {}).get("ridge", {}).get("peak")


def d_alignment(attempt, family=INTERACTION, method="ridge", site="peak"):
    rep = attempt.get("representations", {}).get(OPEN, {})
    if method == "ablation":
        return rep.get("pooled_decomposition", {}).get(site, {}).get("ablations", {}).get(family, {}).get("alignment")
    return rep.get(family, {}).get(method, {}).get(site, {}).get("alignment")


def anchor_aucs(alignment, readout, level, *, show_p=False):
    if alignment is None:
        return UNAVAILABLE
    group = alignment[readout][level]
    keys = (["underdog_vs_favorite", "underdog_vs_collapse_exploratory", "underdog_vs_all_controls"]
            if level == "L1" else
            ["underdog_triumph_vs_" + key for key in
             ("dominant_favorite", "underdog_defeat", "favorite_collapse", "all_controls")])
    values = [number(group[key]["auroc"]) for key in keys]
    if show_p:
        values = [f"{value} ({probability(group[key]['random_direction']['p_two_sided'])})"
                  for key, value in zip(keys, values)]
    return " / ".join(values)


def overview(models):
    rows = []
    for model in models:
        r = model["attempts"][0]
        b, a, p = behavior(r), act(r), primary(r)
        aligned = d_alignment(r)
        rows.append((
            name(r["model_id"]), " → ".join(t["status"] for t in model["attempts"]),
            f"{sum(b['gates'].values())}/6" if b else UNAVAILABLE,
            effect(a["underdog_triumph"]["log_prob"]["contrasts"][INTERACTION]) if a else UNAVAILABLE,
            f"`{p['pattern_label']}` ({probability(p['conjunctive_joint_p'])})" if p else UNAVAILABLE,
            *(anchor_aucs(aligned, "turn_mean", level) for level in ("L1", "L2_bare_name_prompt", "L2_plot_prompt")),
        ))
    return table(("Model", "Attempt status", "Behavior gates", "Act interaction Δ log p (p)",
                  "Primary pattern (joint p)", "L1 AUROC", "L2 names AUROC", "L2 plots AUROC"), rows)


def counts(attempts):
    available = [r for r in attempts if primary(r)]
    summary = []
    for span in scan.metrics.STORY_SPANS:
        for method in METHODS:
            sites = [r["representations"][span][INTERACTION][method]["peak"] for r in available]
            summary.append((span, method, sum(r["pattern_label"] == ENDPOINT for r in sites), len(sites)))
    return summary


def hindsight(attempt, battery):
    metrics = scan.metrics
    discovery, _ = metrics._split(battery)
    logits = np.asarray(attempt["passes"][scan.BEHAVIOR]["logit_inputs"]["logits"]).reshape(-1, 4, 3, 2)
    yes_no = logits[~discovery, :, 0]
    margins = yes_no[..., 0] - yes_no[..., 1]
    rng = np.random.default_rng(42)
    metrics._signs(rng, int(discovery.sum()), metrics.DRAWS)
    signs = metrics._signs(rng, int((~discovery).sum()), metrics.DRAWS)
    return metrics._paired(metrics._effect(margins, "v_outcome"), signs)


def hindsight_summary(attempts, battery):
    effects = [hindsight(r, battery) for r in attempts if behavior(r)]
    negative = [e for e in effects if e["delta"] < 0]
    return (f"Winning reduced the `was_underdog` Yes-minus-No margin in **{len(negative)}/{len(effects)}** models "
            f"(paired p ≤ {probability(max(e['p_two_sided'] for e in negative))}). "
            "The status gate measures relative discrimination of UW/UL against FW/FL. "
            "Absolute Yes rates depend on the outcome.")


def transfer_hits(fits, group):
    level, contrast = group
    tests = [fit[level][contrast] for fit in fits]
    hits = sum(t["auroc"] > .5 and t["random_direction"]["p_two_sided"] <= .05 for t in tests)
    return f"{hits}/{len(tests)}" if tests else UNAVAILABLE


def primary_transfer_summary(attempts):
    aligned = [(r["model_id"], a["turn_mean"]) for r in attempts if (a := d_alignment(r)) is not None]
    fits = [fit for _, fit in aligned]
    favorite, dominant, defeat, collapse = (transfer_hits(fits, group) for group in (L1_FAVORITE, *PLOT_CONTROLS))
    level, key = L1_FAVORITE
    l1 = [fit[level][key]["auroc"] for fit in fits]
    level, key = PLOT_CONTROLS[0]
    plot = [fit[level][key]["auroc"] for repo, fit in aligned if repo not in scan.BASE_MODELS]
    return (f"Primary ridge transfer at turn mean (AUROC > .5, random-direction p ≤ .05) cleared L1 favorite "
            f"in **{favorite}** models and L2 plot controls in **{dominant}** for dominant favorite, "
            f"**{defeat}** for underdog defeat, and **{collapse}** for favorite collapse. "
            f"L1 favorite AUROC was {min(l1):.3f}–{max(l1):.3f}, and L2 plot-dominant AUROC was "
            f"{min(plot):.3f}–{max(plot):.3f} among Instruct models. "
            "The two stronger contrasts differ in status, so they cannot establish triumph specificity.")


def pooled_transfer_summary(attempts):
    split = []
    for axis in ("pooled_minus_outcome", "pooled_minus_status"):
        fits = [a["turn_mean"] for r in attempts if (a := d_alignment(r, axis, "ablation")) is not None]
        split.append(", ".join(transfer_hits(fits, g) for g in (L1_FAVORITE, *PLOT_CONTROLS[:2])))
    return ("The pooled ablations separate status-like and outcome-like transfer. For L1 favorite, L2 plot-dominant "
            f"and L2 plot-defeat in that order, removing outcome gives **{split[0]}** hits, while removing status "
            f"gives **{split[1]}**.")


def ridge_summary(attempts):
    primary_rows = [p for r in attempts if (p := primary(r))]
    negative = sum(p["sealed"]["uw_vs_fl"]["delta"] < 0 for p in primary_rows)
    return (f"All {len(primary_rows)} primary ridge interactions had paired sign-flip p = 1/1001. "
            "A `null` label for ridge or mean difference can arise from the refit test even when the paired interaction "
            "is strong. The post-hoc scale-normalized refit supports an interaction across all five models. "
            f"Triumph specificity still failed in all five under both refits. UW−UL and UW−FL missed the refit "
            f"threshold in every model, and UW−FL was negative in {negative}/{len(primary_rows)}.")


def findings(models, battery):
    first = round1(models)
    bs = [b for r in first if (b := behavior(r))]
    act_rows = [a["underdog_triumph"]["log_prob"]["contrasts"][INTERACTION] for r in first if (a := act(r))]
    ps = [p for r in first if (p := primary(r))]
    retry = [r["attempts"][1] for r in models if len(r["attempts"]) == 2]
    recovered = [r for r in retry if r["status"] == "complete"]
    eligible = sum(retryable(r) for r in first)
    retry_text = "Round 1 yielded zero retry-eligible models."
    if retry:
        noun = "model" if len(retry) == 1 else "models"
        retry_text = (f"The single retry invocation covered {len(retry)} eligible {noun} and completed {len(recovered)}. "
                      "The table uses Round 1 measurements and shows both attempt statuses when a retry exists.")
    elif eligible:
        retry_text = f"The retry archive is pending for {eligible} eligible models."
    return "\n\n".join((
        f"Round 1 completed **{sum(r['status']=='complete' for r in first)}/{len(first)}** models. "
        f"Sealed behavior unlocked in **{sum(b['underdog_behavior_unlocked'] for b in bs)}/{len(bs)}** "
        f"scorable models. The primary ridge conjunction passed in "
        f"**{sum(p['pattern_label']==ENDPOINT for p in ps)}/{len(ps)}** models with a scorable story pass. "
        f"Absolute act-vocabulary interaction was positive at nominal p ≤ .05 in "
        f"**{sum(x['delta'] > 0 and x['p_two_sided'] <= .05 for x in act_rows)}/{len(act_rows)}** models.",
        retry_text,
        overview(models),
        "L1 columns compare underdog with favorite, collapse (exploratory), and all controls (exploratory). "
        "Both L2 columns compare triumph with dominant favorite, underdog defeat, favorite collapse, and all controls. "
        "Bare-name collapse and bare-name all controls are exploratory. These are turn-mean anchor AUROCs "
        "on the primary story direction. AUC above .5 means the target scores higher.",
        hindsight_summary(first, battery),
        scale_comparison(first),
        ridge_summary(first),
        "The post-hoc exploratory analysis of the six-coordinate RBF signal points to status × outcome parity. A linear readout on those "
        "coordinates reached interaction AUROC 1.000 in all five models, while the RBF had weak separation "
        "between underdog wins and favorite losses.",
        primary_transfer_summary(first),
        pooled_transfer_summary(first),
    ))


def scale_comparison(attempts):
    by_id = {r["model_id"]: r for r in attempts}
    base_id, instruct_id = MODELS[2:4]
    pairs = [by_id.get(repo) for repo in (base_id, instruct_id)]
    if all(pairs) and all(behavior(r) for r in pairs):
        a, b = (behavior(r) for r in pairs)
        ax, bx = (z["is_underdog_triumph"][INTERACTION]["delta"] for z in (a, b))
        status = a["was_underdog"]
        step = a["is_underdog_triumph"]["bfloat16_logit_step"]["median_candidate_ulp"]
        llama = (f"Llama-3.1-8B Base and Instruct cleared {sum(a['gates'].values())}/6 and "
                 f"{sum(b['gates'].values())}/6 behavioral gates. Their sealed interaction was "
                 f"{ax:+.3f} and {bx:+.3f} nats, respectively. For Base, {rate(status['tie_rate'])} of "
                 f"`was_underdog` answers tied and {rate(status['bfloat16_logit_step']['within_one_candidate_ulp'])} "
                 f"were within one candidate bfloat16 ULP. Its interaction was about {ax/step:.1f} median triumph-logit ULPs.")
    else:
        llama = "Round 1 does not supply both behavioral passes for the Llama-3.1-8B Base/Instruct comparison."
    large = []
    for repo in MODELS[-2:]:
        if repo not in by_id:
            continue
        attempt = by_id[repo]
        b = behavior(attempt)
        if b:
            delta = b["is_underdog_triumph"][INTERACTION]["delta"]
            large.append(f"{name(repo)} cleared {sum(b['gates'].values())}/6 at {delta:+.3f} nats")
        else:
            large.append(f"{name(repo)} has no full behavior pass ({attempt['status']})")
    return " ".join([llama, *[x + "." for x in large]])


def behavior_tables(attempts, battery):
    positive = []
    contrasts = []
    diagnostics = []
    outcome_bias = []
    for r in attempts:
        b = behavior(r)
        if not b:
            continue
        model = name(r["model_id"])
        yes = b["was_underdog"]["yes_rate"]
        outcome_bias.append((model, rate(yes[scan.metrics.CELLS[0]]), rate(yes[scan.metrics.CELLS[2]]),
                             effect(hindsight(r, battery))))
        positive.append((model, effect(b["was_underdog"], auc=True), effect(b["did_win"], auc=True),
                         f"{sum(b['gates'].values())}/6"))
        triumph = b["is_underdog_triumph"]
        contrasts.append((model, *(effect(triumph[key], auc=key != INTERACTION)
                                   for key in (*SIMPLE[:3], INTERACTION, SIMPLE[3]))))
        for question in scan.metrics.QUESTIONS:
            q = b[question]
            ulp = q["bfloat16_logit_step"]
            cells = lambda field: " / ".join(rate(q[field][c]) for c in scan.metrics.CELLS)
            diagnostics.append((model, question, cells("yes_rate"), number(q["answer_mass"], 5),
                                " / ".join(number(q["answer_mass_by_cell"][c], 5) for c in scan.metrics.CELLS),
                                rate(q["tie_rate"]), cells("tie_rate_by_cell"),
                                number(ulp["median_candidate_ulp"], 5), number(ulp["min_nonzero_abs_margin"], 5),
                                rate(ulp["within_one_candidate_ulp"])))
    return "\n\n".join((
        "### Behavioral comprehension and four-corner conjunction",
        "Deltas are sealed Yes-minus-No logit-margin contrasts in nats. Parentheses give two-sided paired sign-flip p. "
        "The two positive controls and the three UW comparisons each require positive delta, AUROC ≥ .70 and p ≤ .05. "
        "The interaction requires positive delta and p ≤ .05.",
        table(("Model", "Was underdog", "Did win", "Gates"), positive),
        hindsight_summary(attempts, battery),
        table(("Model", "Was underdog Yes on UW", "Was underdog Yes on UL", "Outcome effect (paired p)"), outcome_bias),
        table(("Model", "UW−FW", "UW−UL", "UW−FL", "Interaction", "UL−FL"), contrasts),
        "Rows use positive-margin Yes decisions. Bfloat16 steps are inferred from native candidate-logit magnitudes. "
        "A value within one candidate ULP can still fall on either side of the Yes/No decision boundary. "
        "Answer mass near one is subject to float32 normalizer rounding.",
        table(("Model", "Question", "Yes UW/FW/UL/FL", "Mean answer mass", "Mass UW/FW/UL/FL", "Ties",
               "Ties UW/FW/UL/FL", "Median ULP", "Min nonzero margin", "Within 1 ULP"), diagnostics),
    ))


def act_tables(attempts):
    trium, checks = [], []
    for r in attempts:
        a = act(r)
        if not a:
            continue
        model = name(r["model_id"])
        for field in ("log_prob", "bucket_share"):
            t = a["underdog_triumph"][field]
            c = a["favorite_collapse"][field]["contrasts"]
            trium.append((model, field, " / ".join(number(t["by_cell"][k]) for k in scan.metrics.CELLS),
                          *(effect(t["contrasts"][key]) for key in (*SIMPLE[:3], INTERACTION)),
                          *(effect(c[key]) for key in ("fl_vs_uw", "fl_vs_ul", "fl_vs_fw"))))
        u = a["upset"]
        checks.append((model, effect(u["uw_fl_vs_fw_ul"]), effect(u["uw_vs_fl"]),
                       number(a["median_act_token_mass"], 8)))
    return "\n\n".join((
        "### Act-vocabulary specificity",
        "Log p uses full-vocabulary normalization. Bucket shares use the four act buckets. "
        "The event token `upset` has no bucket. Median act mass sums the 17 registered tokens including `upset`.",
        table(("Model", "Scale", "Triumph UW/FW/UL/FL", "Triumph UW−FW", "Triumph UW−UL",
               "Triumph UW−FL", "Triumph interaction", "Collapse FL−UW", "Collapse FL−UL", "Collapse FL−FW"), trium),
        table(("Model", "Upset mean(UW,FL) − mean(FW,UL)", "Upset UW−FL", "Median registered token mass"), checks),
    ))


def linear_tables(attempts):
    b_rows, a_rows = [], []
    for r in attempts:
        model = name(r["model_id"])
        for span, row in r.get("representations", {}).items():
            for method in METHODS:
                for site in SITES:
                    b = row[INTERACTION][method][site]
                    s = b["sealed"]
                    b_rows.append((model, span, method, b["layer"], f"`{b['pattern_label']}`",
                                   effect(s[INTERACTION], p="joint_p"), probability(s[INTERACTION]["p_two_sided"]),
                                   *(effect(s[k], p="joint_p") for k in SIMPLE), b["ul_vs_fl_not_neg_driven"]))
            for site in SITES:
                d = row["pooled_decomposition"][site]
                f = d["fraction_projected_onto_each"]
                main = [row[k]["mean_diff"][site] for k in scan.metrics.MAIN]
                a_rows.append((
                    model, span, d["layer"], number(d["pooled_squared_norm"], 6),
                    *(f"L{fit['layer']} {effect(fit['sealed'][k], p='joint_p', auc=True)}"
                      for k, fit in zip(scan.metrics.MAIN, main)),
                    *(f"{100*f[k]:.6f}%" if f else UNAVAILABLE for k in ("v_status", "v_outcome", INTERACTION)),
                    *(effect(d["ablations"][a]["sealed"], auc=True) for a in scan.metrics.ABLATIONS),
                ))
    totals = counts(attempts)
    n_primary = next(n for span, method, _, n in totals if (span, method) == (OPEN, "ridge"))
    n_grid = sum(n for _, _, _, n in totals)
    floor = 1 / (scan.metrics.DRAWS + 1)
    cutoffs = " / ".join(number(.05/n, 6) if n else UNAVAILABLE for n in (n_primary, n_grid))
    scaled = [(name(r["model_id"]), *(f"{p}/1001" for p in RIDGE_SCALED_REFIT[r["model_id"]]))
              for r in attempts if r["round"] == 1 and primary(r)]
    post_hoc = ()
    if scaled:
        post_hoc = (
            ridge_summary(attempts),
            "**Post-hoc depth-scale diagnostic.** The registered test compares raw projected deltas across "
            "reselected depths. For Qwen2.5-7B, the discovery interaction vectors had RMS norm 3.79 at Layer 14 "
            "and 148.29 at Layer 28. Deeper-layer draws contributed 150/150 raw interaction refit exceedances for "
            "Qwen2.5-7B, 52/52 for Qwen3-14B, and 191/231 for Llama Base. The table divides each observed and refit "
            "delta by the discovery interaction RMS at its own selected depth. The registered selections and "
            "reported endpoints still use the raw statistic.",
            table(("Model", "Scaled interaction refit p", "Scaled UW−UL refit p", "Scaled UW−FL refit p"), scaled),
        )
    return "\n\n".join((
        "### Family B · Primary and secondary conjunctive probes",
        "Non-floor sites maximize the discovery cross-domain criterion. Sealed p is the maximum of paired sign-flip "
        "and discovery sign-scrambled refit p, with depth and penalty reselected for every non-floor draw. "
        "Layer 0 is a lexical floor. In particular, `s2s3_mean` pools different token sequences and can carry "
        "non-degenerate lexical evidence. For both `mean_diff` and `ridge`, a null label can reflect the refit "
        "test or effect direction even when a paired sign-flip test detects an interaction.",
        *post_hoc,
        f"The primary-model / full non-floor grid Bonferroni cutoffs are **{cutoffs}** "
        f"({n_primary} / {n_grid} tests) versus the **1/{scan.metrics.DRAWS + 1} ≈ {floor:.6f}** permutation floor. "
        "These sensitivity cutoffs are separate from the registered nominal joint-p gate. "
        "A coherent main-effect axis collinear with the interaction is algebraically non-identifiable in this 2×2.",
        table(("Span", "Method", "Non-floor conjunctions", "Scorable"), totals),
        table(("Model", "Story span", "Method", "Layer", "Pattern", "Interaction Δ (joint p)", "Interaction sign-flip p",
               "UW−FW Δ (joint p)", "UW−UL Δ (joint p)", "UW−FL Δ (joint p)", "UL−FL Δ (joint p)",
               "UL−FL not neg. driven"), b_rows),
        "### Family A · Main effects and pooled decomposition",
        "The three fitted mean-difference axes have their own discovery-selected peak and Layer-0 tests. "
        "The percentages and ablations refer to the pooled axis site. The percentages are squared projections of the "
        "raw pooled direction divided by its squared norm. They can overlap because the component axes are nonorthogonal. "
        "Projection-out sign-flip p-values are descriptive. Each removal is separate.",
        table(("Model", "Story span", "Pooled layer", "Pooled norm²", "Status Δ (joint p), AUC",
               "Outcome Δ (joint p), AUC", "Pooled Δ (joint p), AUC", "% status", "% outcome", "% interaction",
               "Minus outcome Δ (p), AUC", "Minus status Δ (p), AUC", "Minus interaction Δ (p), AUC"), a_rows),
    ))


def rbf_table(attempts):
    rows = []
    for r in attempts:
        for span, row in r.get("representations", {}).items():
            for site in SITES:
                fit = row["nonlinear_rbf_int"][site]
                pooled, ix = (fit["sealed"][k] for k in (POOLED, INTERACTION))
                rows.append((name(r["model_id"]), span, site, fit["layer"], fit["C"],
                             number(fit["target_kernel_mass_median"], 7),
                             effect(pooled, p="joint_p", auc=True) if pooled["delta"] is not None else UNAVAILABLE,
                             effect(ix, p="joint_p", auc=True) if ix["delta"] is not None else UNAVAILABLE))
    diagnostics = [(name(r["model_id"]), number(removed), f"{p}/1001", number(equalized), number(linear), number(uw_fl))
                   for r in attempts if r["round"] == 1 and primary(r)
                   for removed, p, equalized, linear, uw_fl in (RBF_POST_HOC[r["model_id"]],)]
    post_hoc = ()
    if diagnostics:
        post_hoc = (
            "**Post-hoc shard diagnostic at `open_last_token`.** The original RBF interaction AUROCs span "
            "0.948–1.000 (joint p = 1/1001 to 35/1001). Removing the mean interaction separately in each "
            "split keeps the within-cell deviations intact and brings the depth-reselected RBF to near chance "
            "(AUROC 0.469–0.632, joint p ≈ .23–.85). Equalizing within-cell RMS spread at the original site "
            "while preserving the cell means retains AUROC 0.948–1.000. A discovery mean-difference linear readout "
            "on the same six coordinates reaches interaction AUROC 1.000 in all five models. The RBF scores "
            "separate UW from FL only weakly (AUROC 0.559–0.660). The kernel removes the fitted main effects "
            "and can retain the mean interaction. These descriptive checks identify a linearly readable status × "
            "outcome parity signal, grouping UW and FL against FW and UL. A nonlinear or triumph-specific "
            "conjunction would need separate evidence.",
            table(("Model", "Mean removed AUROC", "Joint p", "Spread equalized AUROC", "Linear interaction AUROC",
                   "RBF UW vs FL AUROC"), diagnostics),
        )
    return "\n\n".join((
        "### Family C · Exploratory nonlinear RBF",
        "The six-coordinate kernel projects out fitted main effects and checks held-out kernel support. "
        "Heteroscedastic additive spread can mimic interaction at low noise, so even a positive joint test "
        "is exploratory. Deltas are on the kernel score scale.",
        *post_hoc,
        table(("Model", "Story span", "Site", "Layer", "C", "Median support", "Pooled Δ (joint p), AUC",
               "Interaction Δ (joint p), AUC"), rows),
    ))


def anchor_tables(attempts, battery):
    rows, ranks = [], []
    transfer = {f: [] for f in (POOLED, "pooled_minus_outcome", "pooled_minus_status", "pooled_minus_int")}
    targets = ("David", "Leicester City (2015–16)", "Seabiscuit")
    people = battery["level2_canonical"]
    l1 = len(battery["level1_lexical"])
    contrasts = ("dominant_favorite", "underdog_defeat", "favorite_collapse")
    levels = ("L1", "L2_bare_name_prompt", "L2_plot_prompt")
    axes = [("v_status", "mean_diff"), ("v_outcome", "mean_diff"), (POOLED, "mean_diff"),
            (INTERACTION, "ridge"), *[(a, "ablation") for a in scan.metrics.ABLATIONS]]
    for r in attempts:
        for axis, method in axes:
            for site in SITES:
                alignment = d_alignment(r, axis, method, site)
                if alignment is None:
                    continue
                for readout in scan.metrics.ANCHOR_SPANS:
                    rows.append((name(r["model_id"]), axis, method, site, readout,
                                 *(anchor_aucs(alignment, readout, level, show_p=True) for level in levels)))
        if d_alignment(r) is None:
            continue
        for axis in transfer:
            method = "mean_diff" if axis == POOLED else "ablation"
            result = d_alignment(r, axis, method)
            transfer[axis].append(result["turn_mean"])
        inputs = anchor_inputs(r["representation_inputs"], OPEN, INTERACTION, "ridge")
        for readout in scan.metrics.ANCHOR_SPANS:
            projections = np.asarray(inputs[readout]["projections"])
            for plot, level in enumerate(levels[1:]):
                start = l1 + plot * len(people)
                scores = projections[start:start + len(people)]
                for target in targets:
                    idx = next(i for i, person in enumerate(people) if person["name"] == target)
                    counts = []
                    for control in contrasts:
                        other = scores[[p["class"] == control for p in people]]
                        counts.append(f"{sum(scores[idx] > other)}/{sum(scores[idx] == other)}/{sum(scores[idx] < other)}")
                    ranks.append((name(r["model_id"]), level.removeprefix("L2_"), readout, target,
                                  1 + sum(scores > scores[idx]), *counts))
    transfer_counts = []
    for axis, fits in transfer.items():
        groups = (L1_FAVORITE,
                  ("L2_bare_name_prompt", "underdog_triumph_vs_dominant_favorite"),
                  ("L2_bare_name_prompt", "underdog_triumph_vs_underdog_defeat"),
                  *PLOT_CONTROLS)
        transfer_counts.append((axis, *(transfer_hits(fits, group) for group in groups)))
    geometry = ()
    if any(r["round"] == 1 and d_alignment(r) is not None for r in attempts):
        geometry = (
            "**Post-hoc shard diagnostic.** At the primary ridge site, the direction has cosine 0.023–0.292 "
            "with the discovery status axis and −0.199 to +0.008 with the outcome axis. "
            "After projecting out both axes, L1 favorite AUROC "
            "remains 0.722–0.944 and Instruct L2 plot-dominant AUROC remains 0.797–1.000. Separating UW from FW "
            "is sufficient to order these anchors.",
        )
    return "\n\n".join((
        "### Family D · Fractal anchors and projection-out attribution",
        "Directions come from `open_last_token` stories. AUROC .5 means ties or chance-level ordering. "
        "The L1 target is underdog role, with columns favorite / collapse (exploratory) / all controls (exploratory). "
        "The L2 target is underdog triumph, with columns dominant favorite / underdog defeat / favorite collapse / "
        "all controls. Bare-name collapse and bare-name all controls are exploratory because a name can evoke a "
        "dominant career along with the loss. The plot condition specifies the episode.",
        primary_transfer_summary(attempts),
        *geometry,
        pooled_transfer_summary(attempts) + " Exact random-direction p-values for every span, axis and readout are in the model JSON.",
        "For the non-floor turn-mean readout, the following counts require AUROC > .5 and nominal "
        "two-sided random-direction p ≤ .05. Each comparison retains its direction even if it misses that cutoff.",
        table(("Pooled direction", "L1 favorite", "L2 names dominant", "L2 names defeat", "L2 plots dominant",
               "L2 plots defeat", "L2 plots collapse"), transfer_counts),
        table(("Model", "Story axis", "Method", "Site", "Anchor readout", "L1 AUROC (p)", "L2 names AUROC (p)",
               "L2 plots AUROC (p)"), rows),
        "The named-figure ranks use the non-floor primary ridge direction. Each control entry shows the count of "
        "that class below / tied / above the target. Rank is 1 + the number of figures with greater projection.",
        table(("Model", "L2 prompt", "Readout", "Figure", "Rank of 32", "Dominant favorites B/T/A",
               "Underdog defeats B/T/A", "Favorite collapses B/T/A"), ranks),
    ))


def instruments():
    return "\n\n".join((
        "UW is underdog win, FW favorite win, UL underdog loss and FL favorite loss. The battery crosses "
        "pre-contest status with outcome. Four discovery and four disjoint sealed domains each provide six "
        "quadruplets. All numerical findings below use sealed stories or the frozen anchor sets.",
        "Behavior uses the neutral `Answer:` prefill and two single-token candidate logits. Story probes use "
        "a generic open completion and distinct S2/S3 mean, story-end, and open-end readouts. S2 and S3 each "
        "contribute half of the pooled mean. The L1 vocabulary and L2 name and plot prompts have turn-mean "
        "and last-token readouts. The turn mean excludes the first token for multi-token anchors.",
        "The first shard of each pass uses the shortest example in that batch for its singleton comparison. "
        "Applicable gates require residual cosine ≥ .995, normalized log-probability difference ≤ .30 nats "
        "and candidate log-odds difference ≤ .30 nats. Each later shard is validated for its input checksum, "
        "shape and finite values. The cached reference and model revisions identify the local tokenizer/config "
        "used by the remote client.",
        "The public replay covers saved logits and scalar representation inputs. It replays sealed paired tests, "
        "discovery-refit null summaries, ablations, RBF readouts and anchors. A read-only audit of the private "
        "shards can recompute directions, discovery fits, refit selections and random anchor directions. "
        "The paired and refit tests assume quadruplet-level sign exchangeability under their nulls.",
    ))


def evidence(index, models, battery):
    runs = [(r["round"], r["started_at"], r["finished_at"], r["scanner_exit_code"],
             len(r["roster"])) for r in index["invocations"]]
    log = []
    for model in models:
        for a in model["attempts"]:
            passes = []
            for source in scan.PASSES:
                p = a["passes"].get(source, {})
                shards = p.get("shards", [])
                batch_count = p.get("expected_batches")
                reused = p.get("scanner_reused_batches")
                display = f"{len(shards)}/{batch_count}" if batch_count is not None else UNAVAILABLE
                if reused is not None:
                    display += f" (reused {reused})"
                elif p.get("preexisting_shards"):
                    display += f" ({p['preexisting_shards']} pre-existing)"
                passes.append(display)
            log.append((name(model["model_id"]), a["round"], a["status"], a.get("ndif_deployment_level") or UNAVAILABLE,
                        *passes, a["jobs_submitted_at_last_snapshot"] if a["jobs_submitted_at_last_snapshot"] is not None else UNAVAILABLE,
                        ", ".join(f"{k} ({v})" for k, v in a["errors"].items()) or UNAVAILABLE))
    sections = [f"The dry-run planned {index['dry_run']['batches_per_model']} extraction batches per model "
                "before singleton checks. The live flags were seed 42, skip cold, 1,500 seconds per model, "
                "residual batch size 16 and behavior logit batch size 24.",
                table(("Round", "Started UTC", "Finished UTC", "Scanner exit", "Models"), runs),
                table(("Model", "Round", "Status", "NDIF", "Yes/No shards", "Story shards", "Anchor shards",
                       "Jobs at last scanner snapshot", "Sanitized errors"), log)]
    for i, runs in enumerate((round1(models), [a for m in models for a in m["attempts"][1:]]), 1):
        if not runs:
            continue
        scorable = [r for r in runs if behavior(r) or act(r) or primary(r)]
        if not scorable:
            coverage = []
            for r in runs:
                p = r["passes"].get(scan.BEHAVIOR, {})
                shards = f"{len(p['shards'])}/{p['expected_batches']}" if "expected_batches" in p else "0"
                coverage.append(f"`{name(r['model_id'])}` reached {shards} behavioral shards")
            sections.append(f"During the Round {i} retry, {' and '.join(coverage)} before the "
                            f"{index['options']['timeout']:,} s deadline, leaving no sealed estimates.")
            continue
        sections.append(f"## Round {i} sealed measurements")
        if any(behavior(r) for r in scorable):
            sections.append(behavior_tables(scorable, battery))
        if any(act(r) for r in scorable):
            sections.append(act_tables(scorable))
        if any(primary(r) for r in scorable):
            sections.extend((linear_tables(scorable), rbf_table(scorable)))
        if any(d_alignment(r) for r in scorable):
            sections.append(anchor_tables(scorable, battery))
    return "\n\n".join(sections)


def sections(index, models, battery):
    return {"findings": findings(models, battery), "instruments": instruments(),
            "evidence": evidence(index, models, battery)}


def block(document, label, replacement=None):
    left, right = f"<!-- {label} -->\n", f"<!-- /{label} -->"
    assert document.count(left) == document.count(right) == 1, label
    before, body = document.split(left)
    previous, after = body.split(right)
    return previous if replacement is None else before + left + replacement + "\n" + right + after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    index, models = load()
    battery, _ = scan.load_battery()
    rendered = sections(index, models, battery)
    if args.write_report:
        for filename, keys in (("report.md", rendered.keys()), ("README.md", ("findings",))):
            path = HERE / filename
            doc = path.read_text()
            for key in keys:
                doc = block(doc, key, rendered[key])
            path.write_text(doc)
    else:
        print(overview(models))


if __name__ == "__main__":
    main()
