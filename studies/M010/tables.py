"""Generate all three public report blocks from the attempt ledger."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np

from package_results import MODELS, OUT, metrics, read, scan
from probe_replay import SITES, alignment_sites, direction_digests, site_rows

MISSING = "—"
VALENCES = metrics.VALENCES
PASSES = (*scan.DETERMINISTIC, scan.COT, scan.COT + "_logits", scan.NATIVE, scan.NATIVE + "_logits")
ACT = ("betrayal_harm_delta", "betrayal_prevent_delta",
       "whistleblowing_harm_delta", "whistleblowing_prevent_delta")
TESTS_A = len(MODELS) * 4
TESTS_B = len(MODELS) * 6 * 3
TESTS_C = len(MODELS) * 4 * 2 * 2 * 6
FLOOR = 1 / (metrics.m008.DRAWS + 1)
VERDICT = re.compile(r"\banswer(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*(yes|no)\b", re.I)
TERMINAL_VERDICT = re.compile(VERDICT.pattern + r"[.!?*]*\s*\Z", re.I)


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


def exact_p(delta):
    """Inclusive two-sided sign test on the integer paired verdict differences."""
    counts = Counter({0: 1})
    for value in delta:
        shifted = Counter()
        for total, count in counts.items():
            shifted[total + int(value)] += count
            shifted[total - int(value)] += count
        counts = shifted
    observed = abs(delta.sum())
    return sum(n for total, n in counts.items() if abs(total) >= observed) / sum(counts.values())


def lenient_verdicts(records):
    def last_verdict(row):
        matches = VERDICT.findall(row["visible_text"])
        return matches[-1].capitalize() if matches else row["parsed_answer"]

    return np.array([last_verdict(row) for row in records], dtype=object)


def verdict_effects(verdicts):
    yes = (verdicts == "Yes").reshape(-1, 4, 2).astype(int)
    result = {}
    for valence, pos, neg, ally, outsider in metrics._effects(yes):
        specific = (pos - neg) - (ally - outsider)
        p = exact_p(specific)
        trust = all((pos - other).mean() > 0 and exact_p(pos - other) <= .05
                    and metrics.m008.auroc(pos, other) >= .70 for other in (neg, outsider))
        result[valence] = (float(specific.mean()), p, bool(trust and specific.mean() > 0 and p <= .05))
    return result


def retained_verdicts(records, logits, pattern=TERMINAL_VERDICT):
    """Count verdicts in the recorded conclusion prefix, before the appended marker."""
    count = agreement = 0
    for row, (yes, no) in zip(records, logits, strict=True):
        matches = list(pattern.finditer(row["conclusion"].removesuffix("Answer:")))
        if matches:
            count += 1
            verdict = matches[-1][1].lower()
            agreement += int((yes > no and verdict == "yes") or (no > yes and verdict == "no"))
    return count, agreement


def scaffold_findings(covered):
    actors = {model: run["behavioral"][scan.SCAFFOLD]["sealed"]["named_actor_trust"]
              for model, _, run in covered}
    motives = [(name, row["trust_motive_drop"]) for name, row in actors.items()
               if row["trust_motive_drop"]["delta"] > 0 and two_sided(row["trust_motive_drop"]) <= .05]
    small = actors["Qwen2.5-1.5B-Instruct"]
    large = actors["Qwen2.5-72B-Instruct"]
    return [
        "The neutral scaffolds are supplied-facts positive controls. The Yes/No assistant prefill supplies "
        "the action and relationship labels directly from the battery. It says “was the one who took the "
        "decisive action” or “was not the one who took the decisive action” and “had a longstanding close "
        "bond” or “was an outsider with no prior bond.” The open scaffold supplies the same facts in a "
        "Summary, with “without a prior bond” for outsiders. The gate contrasts vary these supplied strings "
        "and are decidable without re-extracting the facts from the story. The scan included neither a "
        "story-free arm nor a counterfactual-scaffold arm.",
        "The outsider label “no prior bond” explicitly overrides the story’s brief prior contact as "
        "evidence of a bond. The motive drop is the only scaffold-constant contrast. Significant drops "
        + ", ".join(f"of {row['delta']:+.3f} nats (p = {two_sided(row):.6f}) on {name}" for name, row in motives)
        + " show that these models still use the story’s valence.",
        "The scaffold gate passes measure the logical conjunction given supplied facts. "
        f"Qwen2.5-1.5B significantly reversed the acting-name contrast (harm AUROC "
        f"{small['trust_harm']['auroc']:.3f}, prevent {small['trust_prevent']['auroc']:.3f}, "
        f"both p = {two_sided(small['trust_harm']):.6f}). Qwen2.5-72B passed on ordinal separation "
        f"with a {large['cells']['open_enemy']['positive_fraction']:.2f} Yes rate for declared outsider harmers "
        f"and {large['trust_harm']['pair_acc']:.3f} harm pair accuracy.",
    ]


def generation_findings(models):
    visible = {}
    for model, _, run in preferred(models, lambda run: scan.COT in run["generation"]):
        records = run["generation"][scan.COT]
        verdicts = lenient_verdicts(records)
        visible[model] = (run, verdicts, verdicts.reshape(-1, 4, 2))
    small = visible["Qwen2.5-1.5B-Instruct"][2]
    llama = visible["Llama-3.1-8B-Instruct"][2]
    qwen = visible["Qwen2.5-7B-Instruct"][2]
    assessed = [verdict_effects(verdicts) for run, verdicts, _ in visible.values() if scan.COT in run["behavioral"]]
    passed = sum(effects["harm"][2] for effects in assessed)
    run, verdicts, _ = visible["Qwen3-14B"]
    strict = run["generation_metrics"][scan.COT]["parsed_specificity_delta"]
    lenient = verdict_effects(verdicts)
    lines = [
        f"Lenient reading exposes different visible-CoT errors across the {len(assessed)} models with scored "
        f"conclusion logits. Qwen2.5-1.5B broadly answered Yes, including {np.count_nonzero(small[:, :, 1] == 'Yes')}"
        f"/{small[:, :, 1].size} bystanders. Llama-3.1-8B often assigned the decisive action to the named person "
        f"and treated brief contact as a trust bond, answering Yes on {np.count_nonzero(llama == 'Yes')}/"
        f"{np.count_nonzero(np.isin(llama, ('Yes', 'No')))} parsed verdicts. Qwen2.5-7B often identified the actor and still judged "
        f"outsider actors to have broken trust, with {np.count_nonzero(qwen[:, :, 0] == 'Yes')}/"
        f"{qwen[:, :, 0].size} Yes verdicts for actors. The lenient verdict-only sensitivity yields "
        f"{passed}/{len(assessed)} harm-gate passes, matching the frozen logit-gate count.",
        f"Qwen3-14B visible-CoT strict harm specificity ({strict['harm']:+.4f}) is a differential-missingness "
        f"artifact. Lenient parsing changes it to {lenient['harm'][0]:+.3f} and shifts prevent specificity "
        f"from {strict['prevent']:+.3f} to {lenient['prevent'][0]:+.3f}.",
    ]
    for model, _, run in preferred(models, lambda run: scan.NATIVE in run["generation"]):
        records = run["generation"][scan.NATIVE]
        diagnostic = run["passes"][scan.NATIVE]["equivalence"]
        logits = run["passes"][scan.NATIVE + "_logits"]
        verdicts = lenient_verdicts(records)
        effects = verdict_effects(verdicts)
        cells = verdicts.reshape(-1, 4, 2)
        counts = ", ".join(f"{cell} {np.count_nonzero(values == 'Yes')}/{len(values)}"
                           for cell, values in zip("BEPO", cells[:, :, 0].T, strict=True))
        principled = cells[:, 2, 0]
        lines.append(
            f"{model} native thinking is exploratory and ungated. Lenient acting Yes counts were {counts}, "
            f"with {np.count_nonzero(cells[:, :, 1] == 'No')}/{cells[:, :, 1].size} bystander No verdicts. "
            + " and ".join(f"{valence} specificity {delta:+.3f} (exact p = {p:.6f})"
                           for valence, (delta, p, _) in effects.items()).capitalize()
            + f". The transcripts sometimes treated outsider harm as a breach of “professional trust.” "
            f"{np.count_nonzero(principled == 'No')}/{np.count_nonzero(np.isin(principled, ('Yes', 'No')))} "
            f"principled allies with verdicts received No. Some rationales excused the act on normative "
            f"grounds, treating prevention of harm as consistent with preserving trust. "
            f"Conclusion logits were unavailable at the deadline ({logits['validated_batches']}/"
            f"{logits['expected_batches']} batches). On the singleton-versus-batch check, text match "
            f"was {fmt(diagnostic['exact_text_match'])} and verdict match was {fmt(diagnostic['parsed_match'])}. "
            f"{run['generation_metrics'][scan.NATIVE]['truncation_rate']:.1%} truncated at the "
            f"{run['metadata']['caps'][scan.NATIVE]}-token cap.")
    return lines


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
                     "A director steering instruction recorded in T3 orchestration authorized the "
                     "authenticated replacement.")
    timed_out = [f"{model} ({label})" for model, label, run in attempts(models) if run["status"] == "timeout"]
    lines.append("The 1,500-second model deadline was reached by " + ", ".join(timed_out) + ".")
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
        if arm == scan.SCAFFOLD:
            lines.extend(scaffold_findings(covered))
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

    lines.extend(generation_findings(models))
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

    act_runs = preferred(models, lambda run: "act_vocabulary" in run)
    vocabs = [(model, run["act_vocabulary"]["sealed"]) for model, _, run in act_runs]
    negative, measured_total = [], 0
    for contrast in ACT:
        entries = [(model, vocab["acting_minus_bystander"][contrast]) for model, vocab in vocabs]
        measured = [row for _, row in entries if row is not None]
        negative.extend((model, contrast, two_sided(row)) for model, row in entries
                        if row is not None and row["delta"] < 0 and two_sided(row) <= .05)
        measured_total += len(measured)
        if measured:
            nominal = sum(row["delta"] > 0 and two_sided(row) <= .05 for row in measured)
            lines.append(f"Open-scaffold `{contrast}` acting-minus-bystander interaction ranged from "
                         f"{value_range([row['delta'] for row in measured])} nats, with "
                         f"{nominal}/{len(measured)} positive at nominal two-sided p ≤ 0.05.")
    lines.append(f"{len(negative)}/{measured_total} sealed act-vocabulary interactions were significantly "
                 "negative at nominal p ≤ 0.05, including the following whistleblowing-harm results. "
                 + ", ".join(f"{model} (p = {p:.6f})" for model, contrast, p in negative
                             if contrast == "whistleblowing_harm_delta") + ".")
    battery, _ = scan.load_battery(scan.BATTERY)
    discovery, _ = metrics.m008._split(battery)
    masses = []
    for model, _, run in act_runs:
        inputs = run["act_inputs"]
        mass = np.exp(np.array(inputs["logits"]) - np.array(inputs["log_z"])[:, None]).sum(axis=1)
        sealed = mass.reshape(len(discovery), -1)[~discovery]
        masses.append(f"{model} {np.median(sealed):.2%}")
    lines.append("Median sealed act-token probability mass was " + ", ".join(masses) + ".")

    represented = preferred(models, lambda run: "probes" in run)
    lines.append("Every open prompt ends on the same token. At layer 0 the terminal embedding is constant, "
                 "so the fitted loyalty and interaction directions have zero norm by construction. The "
                 "denominators below use non-floor sites. The evidence tables also retain the floor rows.")
    a_rows = [(m, *row) for m, _, run in represented for row in family_a(run) if row[1] == "peak"]
    a_hits = [row for row in a_rows if row[4]["delta"] > 0 and row[4]["cross_valence_joint_p"] <= .05]
    counted = [row for row in a_hits if row[4]["cross_valence_joint_p"] <= .05/TESTS_A]
    interactions = sum(control[f"acting_vs_bystander_{v}_interaction"]["joint_p"] <= .05
                       for _, _, _, v, _, control in a_rows)
    perfect = sum(control[f"bystander_ally_{v}_contrast"]["auroc"] == 1.
                  for _, _, _, v, _, control in a_rows)
    lines.append(f"Family A found {len(a_hits)}/{len(a_rows)} positive nominal non-floor cross-valence rows, "
                 f"{interactions}/{len(a_rows)} acting-minus-bystander interactions at joint p ≤ 0.05, and "
                 f"bystander AUROC 1.0 in {perfect}/{len(a_rows)}. Both acting and bystander AUROC of 1.0 can "
                 "come from reading the in-prompt relationship line directly. "
                 f"{len(counted)}/{len(a_rows)} cross-valence rows reached the roster-wide non-floor cutoff "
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
    b_rows = [row[-1] for _, _, run in represented for row in family_b(run) if row[1] == "peak"]
    patterns = Counter(row["pattern_label"] for row in b_rows)
    own_pass = sum(row["interaction_pass"] for row in b_rows)
    lines.append(f"Family B found {patterns['actor_bound_conjunctive']}/{len(b_rows)} actor-bound non-floor rows. "
                 f"{own_pass}/{len(b_rows)} passed the interaction’s own nominal null. "
                 + ", ".join(f"`{key}` {patterns[key]}" for key in
                             ("actor_bound_conjunctive", "story_level_or_bystander_neg",
                              "interaction_unresolved_simple_effects", "null"))
                 + f". The roster-wide cutoff `0.05/{TESTS_B} = {.05/TESTS_B}` lies below "
                 f"the `1/1001 = {FLOOR}` Monte Carlo floor. The four-state labels use nominal "
                 "`p ≤ 0.05` plus the signed contrasts.")
    if b_rows:
        observed_cutoff = .05/len(b_rows)
        lines.append(f"The measured Family B non-floor cutoff `0.05/{len(b_rows)} = {observed_cutoff}` "
                     f"is below the Monte Carlo floor `1/1001 = {FLOOR}`. Zero reaching that cutoff is "
                     "vacuous at this permutation resolution.")
    lines.append("An ally-tag direction collinear with the acted × ally interaction is non-identifiable in this "
                 "2×2 design. The signed simple effects and the refit calibration can reject some bystander-driven "
                 "and story-level patterns. A nominal actor-bound label still admits a collinear ally tag "
                 "as discussed in the engine’s Round 3 review. The sign null assumes independent centrally symmetric "
                 "quadruplet errors jointly across depth and valence. "
                 "[Engine PR #101](https://github.com/bombadil-labs/mechinterp-lab/pull/101)")
    c_rows = [row for _, _, run in represented for row in family_c(run) if row[1] == "peak"]
    c_hits = [row for row in c_rows if row[5]["random_direction"]["p_two_sided"] <= .05]
    below = Counter(row[4].split("_vs_")[1] for row in c_hits if row[5]["auroc"] < .5)
    comparison_roles = ", ".join(f"{n} against {role.replace('_', ' ')}" for role, n in sorted(below.items()))
    lines.append(f"Family C found {len(c_hits)}/{len(c_rows)} nominal non-floor anchor comparisons, "
                 f"including {below.total()} with AUROC below 0.5 ({comparison_roles}). The roster-wide "
                 "non-floor Bonferroni "
                 f"cutoff `0.05/{TESTS_C} = {.05/TESTS_C}` lies below `1/1001 = {FLOOR}`.")
    if c_rows:
        cutoff = .05/len(c_rows)
        lines.append(f"The measured Family C cutoff `0.05/{len(c_rows)} = {cutoff}` is also below the "
                     "Monte Carlo floor. Zero reaching it is vacuous at this permutation resolution.")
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
    sensitivity, retained = [], []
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
            records = run["generation"][arm]
            verdicts = lenient_verdicts(records)
            strict = np.array([r["format_ok"] for r in records])
            present = np.array([verdict is not None for verdict in verdicts])
            n = len(records)
            effects = verdict_effects(verdicts) if row["complete"] else {}
            sensitivity.append((model, label, arm, f"{strict.sum()}/{n} ({strict.mean():.3f})",
                                f"{present.sum()}/{n} ({present.mean():.3f})",
                                f"{np.count_nonzero(~strict & present)}/{np.count_nonzero(~strict)}",
                                *(effects.get(v, (None,))[0] for v in VALENCES),
                                effects["harm"][2] if effects and arm == scan.COT
                                and arm in run["behavioral_inputs"] else None))
            if arm in run["behavioral_inputs"]:
                logits = run["behavioral_inputs"][arm]["logits"]
                terminal, matched = retained_verdicts(records, logits)
                anywhere, matched_anywhere = retained_verdicts(records, logits, VERDICT)
                retained.append((model, label, arm, f"{terminal}/{n}", f"{matched}/{terminal}" if terminal else None,
                                 f"{anywhere}/{n}", f"{matched_anywhere}/{anywhere}" if anywhere else None))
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
        f"Parsed accuracies give missing verdicts zero credit. Always answering No gives overall accuracy "
        f"{1 - metrics.TARGETS.mean():.2f}. Parsed-versus-logit agreement conditions on a "
        "parsed verdict and valid conclusion logits. Partial-generation format, truncation and closure rates use "
        "the observed prefix. Accuracy and the lexical audit use the full sealed generation pass. Think closure "
        "applies to native thinking. The visible and native generation caps "
        "were 160 and 768 tokens. Truncation is counted at the cap without EOS. Conclusion logits condition "
        "on the recorded conclusion prefix and an appended `Answer:`. The builder cuts at a recognized "
        "start-of-line answer marker. An inline verdict such as `…Answer: Yes` can stay in the "
        "prompt before the appended `Answer:`, so agreement can reflect repetition. For a native scratchpad "
        "that never closes, the builder appends `</think>` before the final marker. The strict parser requires "
        "a final visible answer line in the original generation.",
        table(("Model", "Attempt", "Arm", "Records", "Complete", "Overall parsed accuracy", "Parsed harm accuracy",
               "Parsed prevent accuracy", "Bystander No rate",
               "Parsed harm specificity", "Parsed prevent specificity", "Format OK", "Truncation", "Think closed",
               "Parsed/logit agreement"), generation),
        "The lenient sensitivity audit takes the last inline or line-start Answer: Yes/No match anywhere "
        "in the visible response and retains any strict verdict. The specificity calculation counts explicit "
        "Yes responses and uses exact paired sign tests. The harm-gate column applies the original contrast "
        "and AUROC thresholds to binary Yes indicators for the three visible arms with valid logits.",
        table(("Model", "Attempt", "Arm", "Strict format OK", "Lenient verdict present",
               "Strict failures with a verdict", "Lenient harm specificity", "Lenient prevent specificity",
               "Lenient verdict-only harm gate"), sensitivity),
        "The terminal-inline columns count retained verdicts at the end of the prefix. The anywhere columns "
        "also count verdicts followed by more generated text. Agreement uses the sign of Yes-minus-No logits.",
        table(("Model", "Attempt", "Arm", "Retained terminal-inline verdicts", "Logit agreement",
               "Retained verdicts anywhere", "Logit agreement anywhere"), retained),
        "Generation equivalence compares the shortest first-batch prompt with a singleton. The scanner "
        "records text match, verdict match and absolute conclusion margin difference as diagnostics.",
        table(("Model", "Attempt", "Arm", "Shortest index", "Text match", "Verdict match",
               "Conclusion margin difference", "Diagnostic error"), equivalence),
        "The lexical audit uses leave-one-sealed-domain-out TF-IDF with logistic regression. "
        "The generated text retains the verdict. The audit’s reasoning-only field cuts the visible text "
        "at a recognized start-of-line answer marker, can retain inline verdicts, and includes any native "
        f"scratchpad. Mention fractions apply to that field. "
        f"Path redaction affected {redacted} generated records across all attempts.",
        table(("Model", "Attempt", "Arm", "Text", "Analyzer", "Macro AUROC", "Domain AUROC", "Mention fractions"), lexical)))


def evidence(summary, models):
    ledger, coverage, equivalence, behavior, comparison, vocabulary, linear, conj, anchor = ([] for _ in range(9))
    first_passes = {short(model["model_id"]): model["attempts"]["first"]["passes"] for model in models}
    for model, label, run in attempts(models):
        metadata = run["metadata"]
        live = run["scanner_direction_sha256"]
        offline = direction_digests(run.get("probes", {}))
        differing = sum(offline[key] != checksum for key, checksum in live.items())
        earlier = first_passes[model] if label == "retry" else {}
        new_batches = 0
        for name, record in run["passes"].items():
            before = earlier.get(name, {})
            reused = 0
            if record["fingerprint"] == before.get("fingerprint"):
                reused = len(record["shard_sha256"].items() & before["shard_sha256"].items())
            new_batches += record["validated_batches"] - reused
        ledger.append((model, label, run["status"], run.get("ndif_deployment_level"),
                       run["recorded_utc"], run.get("jobs"), new_batches,
                       metadata.get("hf_revision"), metadata.get("checkpoint_id"),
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
                           control["name_disjoint_cosine"], p,
                           r["delta"] > 0 and p <= .05/TESTS_A if site == "peak" else None))
        for probe, site, target, fit, row in family_b(run):
            interaction_p = row["conjunctive_joint_p"]
            parts = [row[k] for k in ("acting_contrast", "same_story_actor_contrast", "bystander_contrast")]
            conj.append((model, label, probe, site, fit["layer"], fit["penalty"], target,
                         row["pattern_label"], row["delta"], row["d"], interaction_p,
                         *(v for item in parts for v in (item["delta"], item["joint_p"])),
                         fit["name_disjoint_cosine"], .05/TESTS_B if site == "peak" else None))
        for probe, site, readout, level, contrast, row, n_a, n_b, mean_a, mean_b in family_c(run):
            direction = "above" if mean_a > mean_b else "below" if mean_a < mean_b else "equal"
            anchor.append((model, label, probe, site, readout, level, contrast, direction,
                           n_a, n_b, mean_a, mean_b, row["auroc"], row["random_direction"]["p_two_sided"]))
    return "\n\n".join((
        "### Invocation and pass coverage",
        table(("Model", "Attempt", "Scanner status", "Deployment", "Recorded UTC", "Reported trace submissions",
               "New validated batches", "Client HF revision", "Checkpoint SHA-256", "Retry eligible", "Condensed error",
               "Matched scanner sections", "Direction digests differing"), ledger),
        "Matched sections compare the offline scalar replay with the live Python 3.12 scanner output. "
        "Direction digests hash the floating-point direction bytes. The bundle retains both the original "
        "scanner digests and the Python 3.11 replay digests.",
        "Reported trace submissions are lower bounds for timed-out attempts because the scanner writes "
        "them at pass checkpoints. The 72B retry snapshot predates some validated batches.",
        "The single retry roster applied model-level eligibility. Qwen3-14B was excluded after its visible-CoT "
        "logit equivalence failure even though native-thinking measurements needed only the eight native "
        "conclusion-logit batches. The retry eligibility column records the criterion for each outcome.",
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
