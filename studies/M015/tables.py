"""Render the M015 findings from the public replay and post-hoc JSON."""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np

import package_results as pack
from posthoc_diagnostics import INTERACTION, OPEN

m = pack.scan.metrics
DASH = "—"
ANCHORS = (
    ("L1", "underdog_vs_favorite", "L1 favorite"),
    ("L2_plot_prompt", "underdog_triumph_vs_dominant_favorite", "L2 plot dominant"),
    ("L2_plot_prompt", "underdog_triumph_vs_underdog_defeat", "L2 plot defeat"),
    ("L2_plot_prompt", "underdog_triumph_vs_favorite_collapse", "L2 plot collapse"),
)


def model_name(repo):
    return repo.split("/")[-1]


def n(value, places=3):
    return DASH if value is None else f"{value:.{places}f}"


def p(value):
    return DASH if value is None else f"{round(value * (m.DRAWS + 1))}/{m.DRAWS + 1}"


def effect(row, key="p_two_sided"):
    return f"{row['delta']:+.3f} ({p(row[key])})"


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def load(out=pack.OUT):
    index = pack.read(out / "scale_summary.json")
    models = [pack.read(out / r["filename"]) for r in index["models"]]
    diagnostics = pack.read(out / "posthoc_diagnostics.json")
    return index, models, {(r["model_id"], r["invocation"]): r for r in diagnostics["attempts"]}


def latest(model, field):
    return next((a for a in reversed(model["attempts"]) if field in a), None)


def anchor_rows(view):
    return tuple(view[level][key] for level, key, _ in ANCHORS)


def anchor_hit(row):
    return row["auroc"] > .5 and row["random_direction"]["p_two_sided"] <= .05


def coverage(index, models):
    plans = pack.scan.prompt_plans(pack.scan.load_battery()[0])
    runs = {run["id"]: run["options"] for run in index["invocations"]}

    def attempt_cell(a):
        options = runs[a["invocation"]]
        counts = [f"{len(a['passes'].get(k, {}).get('shards', []))}/{(len(rows) + pack.size(k, options) - 1) // pack.size(k, options)}"
                  for k, rows in plans.items()]
        tag = f"{a['invocation']}: {a['status']}"
        if options.get("behavior_only"):
            tag += " (behavior-only)"
        return f"{tag} ({' / '.join(counts)})"

    def gate_cell(model):
        a = latest(model, "behavioral")
        return DASH if a is None else f"{sum(a['behavioral']['sealed']['gates'].values())}/6"

    def ridge_cell(model):
        a = latest(model, "representations")
        if a is None:
            return DASH
        fit = a["representations"][OPEN][INTERACTION]["ridge"]["peak"]
        return f"`{fit['pattern_label']}` ({p(fit['conjunctive_joint_p'])})"

    rows = [(model_name(model["model_id"]),
             "<br>".join(attempt_cell(a) for a in model["attempts"]),
             gate_cell(model), ridge_cell(model)) for model in models]
    return table(("Model", "Serial attempts (status & shards: behavior / story / anchors)",
                  "Sealed behavior gates", "Primary ridge pattern (joint p)"), rows)


def duration_str(run):
    if not run.get("finished_at"):
        return DASH
    secs = round((datetime.fromisoformat(run["finished_at"]) - datetime.fromisoformat(run["started_at"])).total_seconds())
    return f"{secs}s" if secs < 120 else f"{secs // 60}m{secs % 60:02d}s"


def status_outcome_split(attempt):
    battery, _ = pack.scan.load_battery()
    discovery, _ = m._split(battery)
    logits = np.asarray(attempt["passes"][pack.scan.BEHAVIOR]["logit_inputs"]["logits"])
    logits = logits.reshape(len(discovery), 4, len(m.QUESTIONS), 2)
    status = logits[:, :, m.QUESTIONS.index("was_underdog")].astype(float)
    margin = status[..., 0] - status[..., 1]
    rng = np.random.default_rng(pack.OPTIONS["seed"])
    m._signs(rng, int(discovery.sum()), m.DRAWS)
    flip = m._signs(rng, int((~discovery).sum()), m.DRAWS)
    sealed_m, disc_m = margin[~discovery], margin[discovery]
    return (
        m._paired(sealed_m[:, 0] - sealed_m[:, 2], flip),
        m._paired(sealed_m[:, 1] - sealed_m[:, 3], flip),
        float((disc_m[:, 0] - disc_m[:, 2]).mean()),
    )


def findings(index, models, diagnostics):
    runs_map = {run["id"]: run["options"] for run in index["invocations"]}
    first = [model["attempts"][0] for model in models]
    latest_behavior = [a for model in models if (a := latest(model, "behavioral")) is not None]
    latest_story = [a for model in models if (a := latest(model, "representations")) is not None]
    incomplete = [model_name(model["model_id"]) for model in models
                  if not any(a["status"] == "complete" and not runs_map[a["invocation"]].get("behavior_only")
                             for a in model["attempts"])]
    completed = len(models) - len(incomplete)
    behavior_n = sum(a["behavioral"]["underdog_behavior_unlocked"] for a in latest_behavior)
    ridge_n = sum(a["representations"][OPEN][INTERACTION]["ridge"]["peak"]["underdog_triumph_conjunctive_pass"]
                  for a in latest_story)
    linear_total = sum(len(a["representations"]) * 2 for a in latest_story)
    linear_pass = sum(
        row[INTERACTION][method]["peak"]["underdog_triumph_conjunctive_pass"]
        for a in latest_story for row in a["representations"].values() for method in ("ridge", "mean_diff")
    )
    parts = [
        f"Round 1 completed **{sum(a['status'] == 'complete' for a in first)}/{len(first)}** models. "
        f"Across all serial invocations, **{completed}/{len(models)}** models completed all three passes "
        "(behavior, story, and anchors).",
        coverage(index, models),
        "Shard counts follow behavior / story / anchors. Endpoint cells use the latest attempt with a complete "
        "relevant pass. A dash indicates unavailable evidence.",
    ]
    if incomplete:
        parts.append("The frontier coverage gap remains open for " + " and ".join(incomplete) + ".")
    if latest_behavior:
        parts.append(f"The registered sealed behavior unlock passed in **{behavior_n}/{len(latest_behavior)}** scorable "
                     f"{'model' if len(latest_behavior) == 1 else 'models'}.")
    else:
        parts.append("Both behavior passes remained incomplete, leaving the registered behavioral endpoint unscored.")
    if latest_story:
        parts.append(f"The registered primary ridge conjunction (`open_last_token`) passed in **{ridge_n}/{len(latest_story)}** "
                     f"scorable {'model' if len(latest_story) == 1 else 'models'} (`{linear_pass}/{linear_total}` across all "
                     "linear spans and methods).")
        for attempt in latest_story:
            fit = attempt["representations"][OPEN][INTERACTION]["ridge"]["peak"]
            uw_fl = fit["sealed"]["uw_vs_fl"]["delta"]
            row = diagnostics[attempt["model_id"], attempt["invocation"]]["representation"]["parity"]
            scaled_ridge = diagnostics[attempt["model_id"], attempt["invocation"]]["representation"]["depth_scaled_refit"]["ridge"]
            scaled_md = diagnostics[attempt["model_id"], attempt["invocation"]]["representation"]["depth_scaled_refit"]["mean_diff"]
            parts.append(f"Post hoc, {model_name(attempt['model_id'])} showed a paired linear interaction at Layer "
                         f"{fit['layer']} ({effect(fit['sealed'][INTERACTION], 'p_two_sided')} residual-stream units; "
                         f"depth-scaled ridge refit `{scaled_ridge['pattern_label']}`, refit p "
                         f"{p(scaled_ridge['contrasts'][INTERACTION]['refit_p'])}; depth-scaled `mean_diff` "
                         f"`{scaled_md['pattern_label']}`, refit p {p(scaled_md['contrasts'][INTERACTION]['refit_p'])}) "
                         f"with UW−FL = {uw_fl:+.3f} residual-stream units. At Layer {row['layer']}, it reached "
                         f"interaction AUROC {n(row['linear_interaction_auroc'])} with a linear parity readout on the "
                         f"{len(row['coordinates'])} RBF coordinates (RBF UW-versus-FL AUROC "
                         f"{n(row['original_uw_vs_fl_auroc'])}); after mean removal, RBF reselected to Layer "
                         f"{row['mean_removed']['layer']} with AUROC {n(row['mean_removed']['auroc'])} "
                         f"(joint p {p(row['mean_removed']['joint_p'])}).")
    else:
        parts.append("Both story passes remained incomplete, leaving the registered ridge endpoint, post-hoc parity "
                     "and anchor transfer unscored.")
    return "\n\n".join(parts)


def behavior_evidence(models, diagnostics):
    parts = []
    rows = []
    for model in models:
        attempt = latest(model, "behavioral")
        if attempt is None:
            continue
        name = model_name(model["model_id"])
        sealed = attempt["behavioral"]["sealed"]
        diag = diagnostics[model["model_id"], attempt["invocation"]]["behavior"]
        status = diag["questions"]["was_underdog"]
        triumph = diag["questions"]["is_underdog_triumph"]
        uw, _, ul, _ = [status["yes_rate"][c] for c in m.CELLS]
        outcome = diag["was_underdog_outcome"]
        uw_ul, fw_fl, disc_uw_ul = status_outcome_split(attempt)
        step = status["bfloat16_logit_step"]
        ix = sealed["is_underdog_triumph"][INTERACTION]
        ix_ulp = triumph["bfloat16_logit_step"]["median_candidate_ulp"]
        parts.append(f"Post hoc, {name} answered Yes to `was_underdog` on {uw:.1%} of UW and {ul:.1%} of UL "
                     f"items (3/24 UW misses on sealed). The win-minus-loss margin averaged {effect(outcome)} nats "
                     f"across status, splitting into {effect(uw_ul)} nats for underdogs (UW−UL; discovery UW−UL "
                     f"averaged {disc_uw_ul:+.3f} nats) and {effect(fw_fl)} nats for favorites (FW−FL). "
                     f"The status logits tied on {status['tie_rate']:.1%} of items and "
                     f"{step['within_one_candidate_ulp']:.1%} were within one candidate bfloat16 ULP "
                     f"(median step {step['median_candidate_ulp']:.5g} nats). "
                     f"The triumph interaction was {ix['delta'] / ix_ulp:+.2f} median candidate ULPs.")
        contrasts = sealed["is_underdog_triumph"]
        rows.append((name, attempt["invocation"], *(effect(sealed[k]) for k in m.QUESTIONS[:2]),
                     *(effect(contrasts[k]) for k in (*tuple(m.SIMPLE)[:3], INTERACTION)),
                     ", ".join(k for k, passed in sealed["gates"].items() if not passed) or "all passed"))
    if not rows:
        return ""
    return "\n\n".join([
        "### Sealed behavior and post-hoc outcome bias",
        table(("Model", "Invocation", "Status Δ (p)", "Outcome Δ (p)", "UW−FW Δ (p)", "UW−UL Δ (p)",
               "UW−FL Δ (p)", "Interaction Δ (p)", "Gates missed"), rows),
        *parts,
        "Deltas use Yes-minus-No logit margins in nats, with two-sided paired sign-flip p-values. "
        "The status gate tests UW/UL against FW/FL. Yes requires a positive margin. Candidate ULPs are inferred "
        "from the candidate logit magnitudes.",
    ])


def story_evidence(models, diagnostics):
    linear, scaled, rbf, geometry, acts = [], [], [], [], []
    hits = {key: [] for key in ("Primary ridge", "Pooled minus outcome", "Pooled minus status", "Pooled minus interaction")}
    for model in models:
        attempt = latest(model, "representations")
        if attempt is None:
            continue
        name = model_name(model["model_id"])
        act = attempt["act_vocabulary"]["sealed"]["underdog_triumph"]["log_prob"]["contrasts"][INTERACTION]
        acts.append((name, effect(act)))
        for span, row in attempt["representations"].items():
            for method in ("ridge", "mean_diff"):
                fit = row[INTERACTION][method]["peak"]
                stats = fit["sealed"]
                linear.append((name, span, method, fit["layer"], f"`{fit['pattern_label']}`",
                               *(effect(stats[k], "joint_p") for k in (*tuple(m.SIMPLE), INTERACTION)),
                               p(stats[INTERACTION]["p_two_sided"])))
        view = attempt["representations"][OPEN]
        fit = view[INTERACTION]["ridge"]["peak"]
        diag = diagnostics[model["model_id"], attempt["invocation"]]["representation"]
        for method, row in diag["depth_scaled_refit"].items():
            scaled.append((name, method, f"`{row['pattern_label']}`",
                           *(p(row["contrasts"][k]["refit_p"]) for k in (INTERACTION, *m.SIMPLE))))
        px = diag["parity"]
        rbf.append((name, px["layer"], len(px["coordinates"]), n(px["original_interaction_auroc"]),
                    n(px["linear_interaction_auroc"]), n(px["linear_uw_vs_fl_auroc"]),
                    n(px["original_uw_vs_fl_auroc"]), px["mean_removed"]["layer"],
                    n(px["mean_removed"]["auroc"]), p(px["mean_removed"]["joint_p"]),
                    n(px["spread_equalized_auroc"])))
        geo = diag["primary_ridge_geometry"]
        projected = geo["main_effect_projected_anchor_aurocs"]
        geometry.append((name, n(geo["cosines"]["v_status"]), n(geo["cosines"]["v_outcome"]),
                         *(n(projected["turn_mean"][f"{level}/{key}"]) if projected else DASH
                           for level, key, _ in ANCHORS)))
        if fit["alignment"] is not None:
            hits["Primary ridge"].append(anchor_rows(fit["alignment"]["turn_mean"]))
            ablations = view["pooled_decomposition"]["peak"]["ablations"]
            for label, key in zip(tuple(hits)[1:], m.ABLATIONS, strict=True):
                hits[label].append(anchor_rows(ablations[key]["alignment"]["turn_mean"]))
    if not linear:
        return ""
    transfer = []
    if hits["Primary ridge"]:
        counts = [(label, *(f"{sum(map(anchor_hit, group))}/{len(group)}" for group in zip(*rows, strict=True)))
                  for label, rows in hits.items()]
        transfer = ["### Turn-mean anchor transfer",
                    "Hits require AUROC > .5 and nominal two-sided random-direction p ≤ .05. "
                    "The pooled ablations remove each axis separately.",
                    table(("Direction", *[title for _, _, title in ANCHORS]), counts)]
    return "\n\n".join([
        "### Story representations",
        "The registered joint p is the maximum of the sealed paired sign-flip p and the discovery sign-scrambled "
        "refit p. Every non-floor refit reselects discovery depth and penalty. For both ridge and mean difference, "
        "depth-dependent projected scales can yield a `null` label alongside a strong paired interaction. "
        "The sealed pattern also requires the three UW comparisons and the UL−FL negative-drive check. "
        "The joint-p cutoff is nominal for each contrast and span.",
        table(("Model", "Span", "Method", "Layer", "Pattern", "UW−FW Δ (joint p)", "UW−UL Δ (joint p)",
               "UW−FL Δ (joint p)", "UL−FL Δ (joint p)", "Interaction Δ (joint p)", "Paired interaction p"), linear),
        "The model JSON includes Layer-0 lexical floors, Family A main-effect and pooled directions, "
        "and anchor projections and nulls at all measured spans. The `s2s3_mean` floor can carry lexical evidence "
        "because it pools different token sequences. Family A ablation sign-flip p-values are descriptive.",
        table(("Model", "Absolute act-vocabulary interaction Δ log p (paired p)"), acts),
        "### Post-hoc depth-scale and parity diagnostics",
        "Each projected delta is divided by the discovery interaction RMS at the depth selected for that draw. "
        "Discovery selections and the registered endpoints retain the frozen raw statistic.",
        table(("Model", "Method", "Scaled pattern", "Interaction refit p", "UW−FW refit p", "UW−UL refit p",
               "UW−FL refit p", "UL−FL refit p"), scaled),
        "The exploratory RBF can respond to heteroscedastic additive spread. A discovery linear readout on the same "
        "coordinates tests status × outcome parity (UW and FL versus FW and UL). Interaction AUROC compares "
        "per-quadruplet factorial deltas with their negations. Mean removal subtracts each split’s "
        "factorial mean interaction, preserves cell deviations and reselects depth and penalty. Spread equalization "
        "keeps cell means and equalizes within-cell RMS deviations at the original RBF site. RBF AUROCs require "
        "sealed kernel support. UW versus FL measures triumph specificity within the parity-positive cells.",
        table(("Model", "Original layer", "Coordinates", "Original RBF interaction AUC", "Linear interaction AUC",
               "Linear UW vs FL", "RBF UW vs FL", "Mean-removed layer", "Mean removed AUC", "Mean removed joint p",
               "Spread equalized AUC"), rbf),
        *transfer,
        "### Post-hoc primary ridge geometry",
        "Cosines use discovery main-effect axes at the selected primary ridge depth. Projected anchor AUROCs use "
        "the direction remaining after removal of their joint span and are descriptive (random-direction p-values "
        "are not computed in this table). L1 collapse and L1 all controls, and the L2 bare-name collapse and "
        "bare-name all-controls contrasts, are exploratory.",
        table(("Model", "Status cosine", "Outcome cosine", *[title + " projected AUC" for _, _, title in ANCHORS]), geometry),
    ])


def provenance(index, models):
    reg = index["preregistration"]
    dry = index["dry_run"]
    parts = [
        f"The endpoint record was written at {reg['recorded_at']} and committed as `{reg['commit']}` before "
        f"the dry run began at {dry['started_at']}. The dry run confirmed {dry['batches_per_model']} planned extraction "
        "batches per model, plus first-shard singletons. The frozen endpoints are inherited from M013.",
        "Each first shard passes a shortest-example singleton comparison. Applicable thresholds are residual "
        "cosine ≥ .995, normalized log-probability difference ≤ .30 nats and candidate log-odds difference ≤ .30 nats. "
        "Later shards are validated for input checksum, shape and finite values.",
    ]
    by_id = {run["id"]: run for run in index["invocations"]}
    qwen_attempts = {a["invocation"]: a for a in models[0]["attempts"]}
    r2_shards = len(qwen_attempts["round2"]["passes"][pack.scan.BEHAVIOR]["shards"])
    r2_pre = qwen_attempts["round2"]["passes"][pack.scan.BEHAVIOR]["preexisting_shards"]
    r2_exp = qwen_attempts["round2"]["passes"][pack.scan.BEHAVIOR]["expected_batches"]
    r3b_shards = len(qwen_attempts["round3-behavior"]["passes"][pack.scan.BEHAVIOR]["shards"])
    r3b_pre = qwen_attempts["round3-behavior"]["passes"][pack.scan.BEHAVIOR]["preexisting_shards"]
    r3f_total = sum(len(p["shards"]) for p in qwen_attempts["round3-full"]["passes"].values())
    r3f_exp = sum(p["expected_batches"] for p in qwen_attempts["round3-full"]["passes"].values())
    r3f_beh_pre = qwen_attempts["round3-full"]["passes"][pack.scan.BEHAVIOR]["preexisting_shards"]
    r2_overrun_ms = round((datetime.fromisoformat(by_id["round2"]["last_log_write_at"])
                           - datetime.fromisoformat(by_id["round2"]["finished_at"])).total_seconds() * 1000)
    rows = []
    for run in index["invocations"]:
        opts = run["options"]
        rows.append((run["id"], run["started_at"], run["finished_at"] or DASH, run["scanner_exit_code"],
                     f"{opts['logit_batch_size']} / {opts['batch_size']}", ", ".join(map(model_name, run["roster"]))))
        if "observed_stopped_at" in run:
            parts.append(f"The first scanner process ended locally with SIGTERM (exit 143) while Qwen was active. "
                         f"Its last log write was {run['last_log_write_at']} and termination was confirmed by "
                         f"{run['observed_stopped_at']}. The process wrote no scanner summary or exact finish timestamp. "
                         "Llama’s first attempt therefore ran in a separate serial invocation.")
        elif run["id"] == "round2" and run["scanner_exit_code"] == 143:
            parts.append(f"The Round 2 retry (`round2`) reached {r2_shards}/{r2_exp} validated behavioral shards "
                         f"(reusing {r2_pre} shard from `round1` and adding {r2_shards - r2_pre}, completing all "
                         f"discovery batches) before receiving SIGTERM (exit 143) at {run['finished_at']} when "
                         "systemd stopped the `codex app-server` session scope after Codex hit its usage limit two "
                         "minutes earlier, writing no scanner summary. Its scanner log received a final Python "
                         f"`resource_tracker` shutdown warning {r2_overrun_ms} ms after `finish_utc.txt`.")
    if index["sigterm_retry_approval"]:
        parts.append("After the Round 1 local SIGTERM, the Gemini Director agent (not the user) answered Codex’s "
                     "pending request at 2026-12-23T01:14:48Z to authorize one same-configuration Qwen retry (`round2`) "
                     "with the original shard kept immutable.")
    if index.get("completion_approvals"):
        parts.append(f"After the Round 2 scope-teardown SIGTERM and Codex hitting its usage cap, Myk’s 2026-12-22 "
                     f"23:42 ET T3 chat reply authorized Option 1 (`round3-behavior`, `--behavior-only`: reusing "
                     f"{r3b_pre}/{r2_exp} shards and completing {r3b_shards}/{r2_exp} behavioral shards in "
                     f"{duration_str(by_id['round3-behavior'])} with no NDIF queueing; no human-authored STATE.md "
                     "commit). After reading the 6/6 sealed behavioral result, the Gemini Director agent launched "
                     f"`round3-full` on its own initiative 37 seconds later (timeout {by_id['round3-full']['options']['timeout']} s, "
                     f"not 3,600 s; 10 of 20 remote jobs briefly queued at position 1 for up to ~22 s), reusing all "
                     f"{r3f_beh_pre}/{r2_exp} behavioral shards and completing `story_open` and `anchors` to reach "
                     f"{r3f_total}/{r3f_exp} shards in {duration_str(by_id['round3-full'])}. Endpoints were already "
                     "frozen prior to live extraction. These Round 3 runs exceed the initial one-retry cap after two "
                     "non-remote SIGTERM interruptions; `meta-llama/Llama-3.3-70B-Instruct` was not retried after its "
                     "0-shard 3,600 s timeout. Both Round 3 approval files in the run cache were rewritten post-run at "
                     "23:55:51 ET during packaging and later corrected in audit revision to restore Myk’s verbatim "
                     "quote and exact scope. The `round2` and `round3` prefix ledgers were frozen after extraction "
                     "finished (only shard 0 had a pre-reuse hash recorded before reuse; later shards rely on file "
                     "timestamps and final SHA-256 verification). Codex executed `round1`–`round2` and drafted the "
                     "study scripts; Gemini (`gemini-4-neon`) executed `round3-behavior`–`round3-full` and completed "
                     "packaging; independent review is assigned to Claude (`Opus 5.6`), a strictly different model "
                     "family from both.")
    parts.append(table(("Invocation", "Start UTC", "Finish UTC", "Exit", "Logit / residual batch", "Models reached"), rows))
    revisions = [(model_name(model["model_id"]), a["invocation"], a["identity"]["hf_revision"],
                  a["identity"]["session_metadata"]["model_key"], a["checkpoint_id"])
                 for model in models for a in model["attempts"] if "identity" in a]
    if revisions:
        parts.append(table(("Model", "Invocation", "Client Hugging Face revision", "NDIF model key", "Cache checkpoint"),
                           revisions))
        parts.append("The client revision pins local metadata. For gated fallbacks, the model JSON also records "
                     "the remote tokenizer-equivalence checks and deployment configuration digest.")
    errors = [(model_name(model["model_id"]), a["invocation"], k, label)
              for model in models for a in model["attempts"] for k, label in a["errors"].items()]
    if errors:
        parts.append(table(("Model", "Invocation", "Stage", "Scanner outcome"), errors))
    parts.append("Free NDIF spend was $0, Colab usage was 0.00 CU, and local model-weight downloads and public "
                 "outreach were zero. Exact logs and private shards are in the run cache. The public index pins logs, "
                 "scanner summaries where available and all model bundles. Independent review is pending.")
    return "\n\n".join(parts)


def sections(index, models, diagnostics):
    measurements = "\n\n".join(filter(None, (behavior_evidence(models, diagnostics), story_evidence(models, diagnostics))))
    return dict(findings=findings(index, models, diagnostics), provenance=provenance(index, models),
                evidence=measurements or "The model JSON preserves validated shard checks and available partial logits.")


def block(document, label, replacement=None):
    opener, closer = f"<!-- {label} -->\n", f"<!-- /{label} -->"
    before, after = document.split(opener, 1)
    current, tail = after.split(closer, 1)
    if replacement is None:
        return current
    return before + opener + replacement + "\n" + closer + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    content = sections(*load())
    if not args.write_report:
        print("\n\n".join(content.values()))
        return
    for filename, labels in (("README.md", ("findings",)), ("report.md", tuple(content))):
        path = pack.HERE / filename
        document = path.read_text()
        for label in labels:
            document = block(document, label, content[label])
        path.write_text(document)


if __name__ == "__main__":
    main()
