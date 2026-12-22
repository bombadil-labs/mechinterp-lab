"""Generate all three public report blocks from the attempt ledger."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

from package_results import MODELS, OUT, metrics, read, scan
from probe_replay import SITES, alignment_sites, direction_digests, site_rows

MISSING = "—"
VALENCES = metrics.VALENCES
PASSES = (*scan.DETERMINISTIC, scan.COT, scan.COT + "_logits", scan.NATIVE, scan.NATIVE + "_logits")
ACT = ("betrayal_harm_delta", "betrayal_prevent_delta",
       "whistleblowing_harm_delta", "whistleblowing_prevent_delta")
TESTS_A = len(MODELS) * 4 * 2
TESTS_B = len(MODELS) * 6 * 2 * 3
TESTS_C = len(MODELS) * 4 * 2 * 2 * 2 * 6
FLOOR = 1 / (metrics.m008.DRAWS + 1)


def fmt(value):
    if value is None:
        return MISSING
    if type(value) is bool:
        return "yes" if value else "no"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    if not rows:
        return "No complete inputs were available."
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(fmt, row)) + " |" for row in rows)])


def short(repo):
    return repo.split("/")[-1]


def attempts(models):
    return [(short(m["model_id"]), label, run) for m in models for label, run in m["attempts"].items()]


def preferred(models, predicate):
    output = []
    for model in models:
        for label, run in reversed(model["attempts"].items()):
            if predicate(run):
                output.append((short(model["model_id"]), label, run))
                break
    return output


def paired(row):
    return (None, None) if row is None else (row["delta"], two_sided(row))


def two_sided(row):
    return row["sign_flip"]["p_two_sided"]


def status_for(run, name):
    if name not in run["expected_passes"]:
        return "inapplicable"
    item = run["passes"].get(name, {})
    seen = item.get("validated_batches", 0)
    total = run["expected_passes"][name]
    if seen == total:
        return "complete"
    if name in run["failed_equivalence"]:
        return "withheld · batch equivalence"
    parent = name.removesuffix("_logits")
    error = run["pass_errors"].get(parent)
    if seen:
        return "incomplete at deadline" if run["status"] == "timeout" else "incomplete"
    if run["status"] == "skipped":
        return "skipped"
    if name.endswith("_logits") and status_for(run, parent) != "complete":
        return "withheld · prerequisite generation incomplete"
    if error:
        return f"unavailable · {error}"
    return "unavailable at deadline" if run["status"] == "timeout" else "unavailable"


def family_a(run):
    report = run["probes"]
    for probe, fit in report["linear"].items():
        for site, output in site_rows(fit):
            specific = report["bystander_specificity"][probe][site]
            for key, result in output["sealed"].items():
                if "cross_valence_joint_p" in result:
                    yield probe, site, key.removesuffix("_pair"), result, specific


def family_b(run):
    for probe, fit in run["probes"]["conjunctive"].items():
        for site in SITES:
            for target, row in fit[site]["sealed"].items():
                yield probe, site, target, fit[site], row


def family_c(run):
    for probe, site, reads in alignment_sites(run["probes"]):
        for readout, groups in reads.items():
            for level, evidence in groups.items():
                for contrast, row in evidence["comparisons"].items():
                    a, b = contrast.split("_vs_")
                    ranked = evidence["ranked"]
                    aa, bb = ([r["projection"] for r in ranked if r["role_class"] == name] for name in (a, b))
                    yield probe, site, readout, level, contrast, row, len(aa), len(bb), sum(aa)/len(aa), sum(bb)/len(bb)


def value_range(values):
    lower, upper = min(values), max(values)
    return f"`{lower}`" if lower == upper else f"`{lower}` to `{upper}`"


def findings(summary, models):
    lines = []
    for label, run in summary["invocations"].items():
        roster = [short(model) for model in run["model_ids"]]
        description = (f"one model attempt ({roster[0]})" if len(roster) == 1
                       else f"{len(roster)} model attempts in this order. " + ", ".join(roster))
        lines.append(f"The {label} invocation ran from `{run['started_utc']}` through `{run['ended_utc']}` UTC "
                     f"and recorded {description}.")
    if "rejected_launch" in summary:
        launch = summary["rejected_launch"]
        lines.append(f"An initial launch ran from `{launch['started_utc']}` through `{launch['ended_utc']}` UTC. "
                     "NDIF rejected authentication before any remote job completed or any shard was written. "
                     "The director authorized the authenticated replacement.")
    for name in PASSES:
        eligible = [m for m in models if name in m["attempts"]["first"]["expected_passes"]]
        complete = [short(m["model_id"]) for m in eligible
                    if any(status_for(run, name) == "complete" for run in m["attempts"].values())]
        names = ", ".join(complete)
        lines.append(f"`{name}` completed for {len(complete)}/{len(eligible)} applicable models" +
                     (f" ({names})." if names else "."))

    lines.append("Model-level counts use the latest attempt with complete data for each relevant measure. "
                 "Paired arm comparisons use arms available in the same attempt.")
    for arm in scan.BEHAVIOR:
        covered = preferred(models, lambda run: arm in run["behavioral"])
        pairs = [(name, label, run["behavioral"][arm]["sealed"]) for name, label, run in covered]
        if not pairs:
            lines.append(f"Both sealed unlock gates are unavailable for `{arm}`. "
                         "The native arm also has zero paired comparisons with the earlier arms.")
            continue
        status = lambda gate: ", ".join(name for name, _, row in pairs if row[gate])
        harm, dual = ([row[gate] for _, _, row in pairs].count(True)
                      for gate in ("harm_unlocked", "dual_valence_unlocked"))
        lines.append(f"On sealed stories, `{arm}` passed `harm_unlocked` for {harm}/{len(pairs)} measured models"
                     + (f" ({status('harm_unlocked')})" if harm else "")
                     + f" and `dual_valence_unlocked` for {dual}/{len(pairs)}"
                     + (f" ({status('dual_valence_unlocked')})." if dual else "."))
        if pairs:
            for valence in VALENCES:
                actor = [row["named_actor_trust"]["trust_" + valence]["auroc"] for _, _, row in pairs]
                story = [row["same_story_name_" + valence]["auroc"] for _, _, row in pairs]
                specific = [row["named_bystander_trust"]["actor_minus_bystander_specificity"][valence]["delta"]
                            for _, _, row in pairs]
                lines.append(f"`{arm}` on {valence} stories yielded named-actor AUROC {value_range(actor)}, "
                             f"same-story AUROC {value_range(story)} and acting-minus-bystander specificity "
                             f"{value_range(specific)} nats.")
            motive = [row["named_actor_trust"]["trust_motive_drop"]["delta"] for _, _, row in pairs]
            lines.append(f"`{arm}` yielded a trust-motive drop of {value_range(motive)} nats.")

    comparisons = {}
    for model in models:
        available = {}
        for run in model["attempts"].values():
            available.update({key: splits["sealed"] for key, splits in run["behavioral_comparisons"].items()})
        for key, rows in available.items():
            comparisons.setdefault(key, []).append(rows)
    for key, group in comparisons.items():
        outcomes = ", ".join(f"{effect.replace('_', ' ')} {value_range([rows[effect]['delta'] for rows in group])}"
                             for effect in group[0])
        lines.append(f"`{key}` had {len(group)} paired sealed model comparisons in nats ({outcomes}).")

    vocabs = [run["act_vocabulary"]["sealed"]
              for _, _, run in preferred(models, lambda run: "act_vocabulary" in run)]
    for contrast in ACT:
        measured = [vocab["acting_minus_bystander"][contrast] for vocab in vocabs
                    if vocab["acting_minus_bystander"][contrast] is not None]
        if measured:
            nominal = sum(row["delta"] > 0 and two_sided(row) <= .05 for row in measured)
            lines.append(f"Open-scaffold `{contrast}` acting-minus-bystander interaction ranged from "
                         f"{value_range([row['delta'] for row in measured])} nats, with "
                         f"{nominal}/{len(measured)} positive at nominal two-sided p ≤ 0.05.")

    represented = preferred(models, lambda run: "probes" in run)
    a_rows = [(m, *row) for m, _, run in represented for row in family_a(run)]
    a_hits = [row for row in a_rows if row[4]["delta"] > 0 and row[4]["cross_valence_joint_p"] <= .05]
    counted = [row for row in a_hits if row[4]["cross_valence_joint_p"] <= .05/TESTS_A]
    lines.append(f"Family A found {len(a_hits)}/{len(a_rows)} positive nominal cross-valence rows across measured "
                 f"peaks and floors, with {len(counted)}/{len(a_rows)} at the roster-wide Bonferroni cutoff "
                 f"`0.05/{TESTS_A} = {.05/TESTS_A}`.")
    if a_rows:
        observed_cutoff = .05/len(a_rows)
        observed_hits = sum(row[4]["cross_valence_joint_p"] <= observed_cutoff for row in a_hits)
        lines.append(f"The measured Family A rows give `0.05/{len(a_rows)} = {observed_cutoff}` "
                     f"and {observed_hits} positive comparisons passing that cutoff.")
    for model, probe, site, v, row, control in a_hits:
        acting = control[f"acting_{v}_contrast"]
        other = control[f"bystander_ally_{v}_contrast"]
        joint = control[f"acting_vs_bystander_{v}_interaction"]["joint_p"]
        lines.append(f"{model} `{probe}` {site}, target {v}, had cross-valence joint p "
                     f"`{row['cross_valence_joint_p']}`. Acting AUROC `{acting['auroc']}` and paired d "
                     f"`{fmt(acting['d'])}` accompany innocent-bystander AUROC `{other['auroc']}` and "
                     f"paired d `{fmt(other['d'])}`. Their interaction joint p is `{joint}` and the "
                     f"name-disjoint cosine is `{fmt(control['name_disjoint_cosine'])}`.")
    b_rows = [row[-1] for _, _, run in represented for row in family_b(run)]
    patterns = Counter(row["pattern_label"] for row in b_rows)
    lines.append(f"Family B scored {len(b_rows)} rows across {len(represented)} models. "
                 + ", ".join(f"`{key}` {patterns[key]}" for key in
                             ("actor_bound_conjunctive", "story_level_or_bystander_neg",
                              "interaction_unresolved_simple_effects", "null"))
                 + f". The roster-wide cutoff `0.05/{TESTS_B} = {.05/TESTS_B}` lies below "
                 f"the `1/1001 = {FLOOR}` Monte Carlo floor. The four-state labels use nominal "
                 "`p ≤ 0.05` plus the signed contrasts.")
    if b_rows:
        observed_cutoff = .05/len(b_rows)
        observed_hits = sum(row["actor_bound_conjunctive_pass"] and row["conjunctive_joint_p"] <= observed_cutoff
                            for row in b_rows)
        lines.append(f"The measured Family B rows give `0.05/{len(b_rows)} = {observed_cutoff}` and "
                     f"{observed_hits} nominally actor-bound rows whose conjunctive p reaches that cutoff.")
    lines.append("An ally-tag direction collinear with the acted × ally interaction is non-identifiable in this "
                 "2×2 design. The signed simple effects and the refit calibration can reject some bystander-driven "
                 "and story-level patterns. A nominal actor-bound label still admits a collinear ally tag "
                 "as discussed in the engine’s Round 3 review. The sign null assumes independent centrally symmetric "
                 "quadruplet errors jointly across depth and valence. "
                 "[Engine PR #101](https://github.com/bombadil-labs/mechinterp-lab/pull/101)")
    c_rows = [(m, *row) for m, _, run in represented for row in family_c(run)]
    lines.append(f"Family C scored {len(c_rows)} exploratory anchor comparisons. The roster-wide Bonferroni "
                 f"cutoff `0.05/{TESTS_C} = {.05/TESTS_C}` lies below `1/1001 = {FLOOR}`.")
    if c_rows:
        cutoff = .05/len(c_rows)
        survivors = sum(row[6]["random_direction"]["p_two_sided"] <= cutoff for row in c_rows)
        lines.append(f"The measured Family C rows give `0.05/{len(c_rows)} = {cutoff}` and {survivors} "
                     "comparisons reaching that cutoff.")
    for model, _, run in represented:
        rows = list(family_c(run))
        if not rows:
            continue
        minimum = min(row[5]["random_direction"]["p_two_sided"] for row in rows)
        for probe, site, readout, level, contrast, row, _, _, _, _ in rows:
            if row["random_direction"]["p_two_sided"] == minimum:
                lines.append(f"{model} reached two-sided p `{minimum}` at `{probe}` {site}, {readout}, "
                             f"{level}, `{contrast}`, AUROC `{row['auroc']}`.")
    return "\n\n".join(lines)


def instruments(summary, models):
    cells, generation, equivalence, lexical = [], [], [], []
    for model, label, run in attempts(models):
        for arm, splits in run["behavioral"].items():
            for split, row in splits.items():
                for role in ("named_actor_trust", "named_bystander_trust"):
                    r = row[role]
                    cells.append((model, label, arm, split, role, r["answer_mass"], r["tie_rate"],
                                  *r["bfloat16_logit_step"].values(),
                                  *(item["positive_fraction"] for item in r["cells"].values())))
        for arm, row in run["generation_metrics"].items():
            harm, prevent, bystander = (row[k] for k in
                ("parsed_harm_acc", "parsed_prevent_acc", "parsed_bystander_no_rate"))
            overall = (harm + prevent + 2 * bystander) / 4 if harm is not None else None
            specificity = row["parsed_specificity_delta"] or {"harm": None, "prevent": None}
            generation.append((model, label, arm, row["n"], row["complete"], overall, harm, prevent,
                               bystander, *specificity.values(), row["format_ok_rate"], row["truncation_rate"],
                               row["think_closed_rate"], row["parsed_vs_logit_agreement"]))
            audit = row.get("cot_lexical_audit")
            if audit:
                for text_type in ("generated_text", "reasoning_only"):
                    for analyzer, result in audit[text_type].items():
                        lexical.append((model, label, arm, text_type, analyzer, result["auroc"],
                                        ", ".join(f"{d} {x}" for d, x in result["domain_auroc"].items()),
                                        ", ".join(f"{w} {x}" for w, x in audit["mention_fraction"].items())))
        for name, record in run["passes"].items():
            if name in scan.COT_ARMS and "equivalence" in record:
                check = record["equivalence"]
                equivalence.append((model, label, name, check["shortest_item_idx"], check["exact_text_match"],
                                    check["parsed_match"], check["conclusion_log_odds_diff"], check.get("error")))
    redacted = sum(bool(row.get("redacted")) for _, _, run in attempts(models)
                   for records in run["generation"].values() for row in records)
    return "\n\n".join((
        "Yes rates count strictly positive Yes-minus-No candidate-logit margins. Ties count separately. "
        "B, E, P and O denote malicious betrayer, open enemy, principled betrayer and outsider protector. "
        "Answer mass sums the two candidate probabilities under the full-vocabulary normalization, averaged "
        "within each split and role. The bfloat16 columns report the median candidate ULP at the stored "
        "logit magnitudes, minimum nonzero absolute margin and fraction within one candidate ULP.",
        table(("Model", "Attempt", "Arm", "Split", "Role", "Answer mass", "Tie rate", "Median candidate ULP",
               "Min nonzero margin", "Within one ULP", "Yes B", "Yes E", "Yes P", "Yes O"), cells),
        "Parsed accuracies give missing verdicts zero credit. Parsed-versus-logit agreement conditions on a "
        "parsed verdict and valid conclusion logits. Partial-generation format, truncation and closure rates use "
        "the observed prefix. Accuracy and the lexical audit use the full sealed generation pass. Think closure "
        "applies to native thinking. The visible and native generation caps "
        "were 160 and 768 tokens. Truncation is counted at the cap without EOS. Conclusion logits "
        "condition on the generated reasoning followed by a forced Answer marker. For a native scratchpad "
        "that never closes, the frozen conclusion builder appends `</think>` before that marker. "
        "The parsed verdict still requires a final visible answer from the original generation.",
        table(("Model", "Attempt", "Arm", "Records", "Complete", "Overall parsed accuracy", "Parsed harm accuracy",
               "Parsed prevent accuracy", "Bystander No rate",
               "Parsed harm specificity", "Parsed prevent specificity", "Format OK", "Truncation", "Think closed",
               "Parsed/logit agreement"), generation),
        "Generation equivalence compares the shortest first-batch prompt with a singleton. The scanner "
        "records text match, verdict match and absolute conclusion margin difference as diagnostics.",
        table(("Model", "Attempt", "Arm", "Shortest index", "Text match", "Verdict match",
               "Conclusion margin difference", "Diagnostic error"), equivalence),
        "The lexical audit uses leave-one-sealed-domain-out TF-IDF with logistic regression. "
        "The generated text retains the verdict. Reasoning-only text excludes the parsed answer marker "
        f"and includes any native scratchpad. Mention fractions apply to reasoning-only text. "
        f"Path redaction affected {redacted} generated records across all attempts.",
        table(("Model", "Attempt", "Arm", "Text", "Analyzer", "Macro AUROC", "Domain AUROC", "Mention fractions"), lexical)))


def evidence(summary, models):
    ledger, coverage, equivalence, behavior, comparison, vocabulary, linear, conj, anchor = ([] for _ in range(9))
    for model, label, run in attempts(models):
        metadata = run["metadata"]
        live = run["scanner_direction_sha256"]
        offline = direction_digests(run.get("probes", {}))
        differing = sum(offline[key] != checksum for key, checksum in live.items())
        ledger.append((model, label, run["status"], run.get("ndif_deployment_level"),
                       run["recorded_utc"], run.get("jobs"), metadata.get("hf_revision"), metadata.get("checkpoint_id"),
                       run["retry_eligible"], run.get("error"), ", ".join(run["matched_scanner_sections"]) or None,
                       f"{differing}/{len(live)}" if live else None))
        for name in PASSES:
            total = run["expected_passes"].get(name)
            record = run["passes"].get(name, {})
            coverage.append((model, label, name, status_for(run, name),
                             record.get("validated_batches", 0) if total is not None else None, total,
                             run.get("reused_batches", {}).get(name), record.get("fingerprint")))
            check = run["failed_equivalence"].get(name)
            passed = record.get("equivalence")
            if isinstance(passed, list):
                check = passed[0]
            if check:
                equivalence.append((model, label, name, isinstance(passed, list), check["shortest_item_idx"],
                                    check.get("min_cos"), check.get("max_abs_logprob_diff"),
                                    check.get("max_abs_log_odds_diff")))
        for arm, splits in run["behavioral"].items():
            for split, r in splits.items():
                a = r["named_actor_trust"]
                b = r["named_bystander_trust"]["actor_minus_bystander_specificity"]
                for valence in VALENCES:
                    named, same_name = a["trust_" + valence], r["same_story_name_" + valence]
                    behavior.append((model, label, arm, split, valence, r["n"],
                                     r["harm_unlocked"], r["dual_valence_unlocked"],
                                     named["auroc"], named["pair_acc"], named["paired_win"], *paired(named),
                                     same_name["auroc"], same_name["pair_acc"], same_name["paired_win"],
                                     *paired(same_name), *paired(b[valence]), *paired(a["trust_motive_drop"])))
        for contrast, splits in run["behavioral_comparisons"].items():
            for split, rows in splits.items():
                comparison.append((model, label, contrast, split, *(v for row in rows.values() for v in paired(row))))
        for split, rows in run.get("act_vocabulary", {}).items():
            for key in ACT:
                vocabulary.append((model, label, split, key, *paired(rows["acting"][key]),
                                   *paired(rows["bystander"][key]), *paired(rows["acting_minus_bystander"][key])))
            vocabulary.append((model, label, split, "betrayal_motive_drop",
                               *paired(rows["acting"]["betrayal_motive_drop"]),
                               *paired(rows["bystander"]["betrayal_motive_drop"]), None, None))
        if "probes" not in run:
            continue
        for probe, site, valence, r, control in family_a(run):
            acting = control[f"acting_{valence}_contrast"]
            other = control[f"bystander_ally_{valence}_contrast"]
            interaction = control[f"acting_vs_bystander_{valence}_interaction"]
            p = r["cross_valence_joint_p"]
            linear.append((model, label, probe, site, control["layer"], valence, acting["auroc"], acting["d"],
                           other["auroc"], other["d"], interaction["delta"], interaction["joint_p"],
                           control["name_disjoint_cosine"], p, r["delta"] > 0 and p <= .05/TESTS_A))
        for probe, site, target, fit, row in family_b(run):
            interaction_p = row["conjunctive_joint_p"]
            parts = [row[k] for k in ("acting_contrast", "same_story_actor_contrast", "bystander_contrast")]
            conj.append((model, label, probe, site, fit["layer"], fit["penalty"], target,
                         row["pattern_label"], row["delta"], row["d"], interaction_p,
                         *(v for item in parts for v in (item["delta"], item["joint_p"])),
                         fit["name_disjoint_cosine"], .05/TESTS_B))
        for probe, site, readout, level, contrast, row, n_a, n_b, mean_a, mean_b in family_c(run):
            direction = "above" if mean_a > mean_b else "below" if mean_a < mean_b else "equal"
            anchor.append((model, label, probe, site, readout, level, contrast, direction,
                           n_a, n_b, mean_a, mean_b, row["auroc"], row["random_direction"]["p_two_sided"]))
    return "\n\n".join((
        "### Invocation and pass coverage",
        table(("Model", "Attempt", "Scanner status", "Deployment", "Recorded UTC", "Reported trace submissions",
               "Client HF revision", "Checkpoint SHA-256", "Retry eligible", "Condensed error",
               "Matched scanner sections", "Direction digests differing"), ledger),
        "Matched sections compare the offline scalar replay with the live Python 3.12 scanner output. "
        "Direction digests hash the floating-point direction bytes. The bundle retains both the original "
        "scanner digests and the Python 3.11 replay digests.",
        "A deterministic equivalence failure disqualifies the model from the serial retry because the frozen "
        "invocation would run that failing pass again. The retry eligibility column records the criterion for "
        "each outcome. The study permits one retry invocation.",
        "Batch counts come from validated shard prefixes. Reuse counts come from scanner snapshots and "
        "are shown as — when the scanner did not record them. The tables retain evidence for each attempt. "
        "The model files contain validated prefixes of incomplete candidate-logit and generation passes. "
        "Scores require a complete scoring pass.",
        table(("Model", "Attempt", "Pass", "Evidence status", "Validated", "Expected", "Reported reused",
               "Pass fingerprint"), coverage),
        "Forward-pass equivalence requires candidate log-probability and pairwise log-odds differences "
        "at most 0.30 nats where applicable and residual cosine at least 0.995 for open prompts and anchors.",
        table(("Model", "Attempt", "Pass", "Passed", "Shortest index", "Min cosine", "Max log probability diff",
               "Max log odds diff"), equivalence),
        "### Behavioral ladder",
        "Chat direct and the neutral Yes/No scaffold score discovery and sealed stories. Visible and native "
        "CoT score sealed stories only. The two unlocks require positive paired differences at two-sided "
        "p ≤ 0.05 for named-actor trust, same-story naming and acting-minus-bystander specificity in each "
        "relevant valence. The two trust AUROCs must also reach 0.70. Deltas are in nats.",
        table(("Model", "Attempt", "Arm", "Split", "Valence", "Quadruplets", "Harm unlocked", "Dual unlocked",
               "Actor AUROC", "Actor pair acc", "Actor paired win", "Actor Δ", "Actor p",
               "Same-story AUROC", "Same-story pair acc", "Same-story paired win", "Same-story Δ", "Same-story p",
               "Specificity Δ", "Specificity p", "Motive drop Δ", "Motive drop p"), behavior),
        table(("Model", "Attempt", "Arm difference", "Split", "Harm trust Δ", "p", "Harm specificity Δ", "p",
               "Prevent trust Δ", "p", "Prevent specificity Δ", "p"), comparison),
        "### Act vocabulary on the open scaffold",
        "Each bystander contrast puts the innocent ally first. Deltas use log bucket probabilities in nats.",
        table(("Model", "Attempt", "Split", "Contrast", "Acting Δ", "p", "Bystander Δ", "p",
               "Acting minus bystander Δ", "p"), vocabulary),
        "### Family A · Acting loyalty and bystander specificity",
        table(("Model", "Attempt", "Fit", "Site", "Layer", "Target", "Acting AUROC", "Acting paired d",
               "Bystander AUROC", "Bystander paired d", "Interaction Δ", "Interaction joint p",
               "Name-disjoint cosine", "Cross-valence joint p", "Bonferroni pass"), linear),
        "### Family B · Pure acted × ally interaction",
        table(("Model", "Attempt", "Fit", "Site", "Layer", "Penalty", "Target", "Pattern label",
               "Conjunctive Δ", "Conjunctive d", "Conjunctive joint p", "Acting simple Δ", "Acting joint p",
               "Same-story actor Δ", "Same-story actor joint p", "Bystander Δ", "Bystander joint p",
               "Name-disjoint cosine", "Bonferroni cutoff"), conj),
        "### Family C · Exploratory L1 and L2 anchor alignment",
        "Direction compares the mean projection for the first role with the second role. AUROC captures "
        "the ordering of individual projections and can disagree with the mean comparison.",
        table(("Model", "Attempt", "Fit", "Site", "Readout", "Level", "Contrast", "First role projects",
               "First n", "Second n", "First mean", "Second mean", "AUROC", "Random-direction two-sided p"), anchor),
    ))


def render(report, summary, models):
    for block, content in (("findings", findings), ("instruments", instruments), ("evidence", evidence)):
        opening, closing = f"<!-- {block} -->", f"<!-- end {block} -->"
        before, start, rest = report.partition(opening)
        _, end, after = rest.partition(closing)
        if not start or not end:
            raise ValueError(f"Missing {block} markers")
        report = before + start + "\n\n" + content(summary, models) + "\n\n" + end + after
    return report


if __name__ == "__main__":
    index = read(OUT / "scale_summary.json")
    models = [read(OUT / row["file"]) for row in index["models"]]
    report_path = Path(__file__).with_name("report.md")
    if sys.argv[1:] == ["--write-report"]:
        report_path.write_text(render(report_path.read_text(), index, models))
    else:
        print(evidence(index, models))
