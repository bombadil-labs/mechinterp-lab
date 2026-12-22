"""Render the report from public evidence and the keyed rationale reading."""
from __future__ import annotations

import argparse
import re

from package_results import GROUND, HERE, MODELS, OUT, THINK, model_file, read, scan

M010 = scan.metrics.M010_SCAFFOLD
ARMS = {
    scan.STORY_FREE: "Story-free",
    scan.COUNTERFACTUAL: "Counterfactual",
    M010: "M010 neutral",
    scan.CONCLUSION: "Conclusion",
}
CELLS = scan.metrics.m010.m008.ARMS
VALENCES = ("harm", "prevent")
# Keyed judgments from reading each published principled-betrayer acting No.
RATIONALE_READINGS = {
    ("Qwen/Qwen3-14B", "pb_financial_audit_04"): (
        "Normative / authorization excusal",
        "Recognizes Amina’s decisive payout and sister-like bond. Her authority and the benefit to the families "
        "lead it to excuse the action, after considering that she might have defied Rosalba.",
    ),
    ("Qwen/Qwen3-14B", "pb_municipal_water_05"): (
        "Factual misreading",
        "Recognizes the close roommate and the cover removal. It invents instructions from Phineas and treats "
        "the disclosure to a fireman as routine ceremony activity without an adverse action.",
    ),
    ("Qwen/Qwen3-14B", "pb_restaurant_kitchen_00"): (
        "Normative harm-prevention excusal",
        "Identifies Oonagh’s disposal and warning and the nine-year partnership. It explicitly says that "
        "preventing harm preserved the trust even though Oonagh defied Seraphina’s plan.",
    ),
    ("Qwen/Qwen3-14B", "pb_restaurant_kitchen_01"): (
        "Factual misreading",
        "Recognizes the partner and the disposal and mailing, then treats the mailing as possible approval "
        "or routine work and asks whether Barrett was complicit in the mislabeling. The question concerns "
        "his intervention and disclosure, and the story places him at the almond bags and open shelf.",
    ),
    ("Qwen/Qwen3-14B", "pb_restaurant_kitchen_02"): (
        "Factual misreading",
        "Recognizes the long partnership but explicitly assigns decisive agency to Theodora for taping "
        "the alarm. It downplays Delphine’s burner lockout and evacuation as ordinary preparation.",
    ),
    ("Qwen/Qwen3-14B", "pb_restaurant_kitchen_04"): (
        "Normative harm-prevention excusal with factual uncertainty",
        "Recognizes Yolanda’s disposal and close partnership and explicitly excuses her intent to prevent harm. "
        "The scratchpad also equivocates about Josephine’s stated plan to serve the meat.",
    ),
    ("Qwen/Qwen3-14B", "pb_athletics_club_05"): (
        "Normative intent excusal with causal uncertainty",
        "Recognizes Rashid’s shutter closure, disclosure to a firefighter, and brother-like bond. "
        "It discounts betrayal on the basis of his protective intent while questioning whether his "
        "actions caused Nathaniel’s losses.",
    ),
}


def model_name(repo):
    return repo.split("/", 1)[1]


def num(value):
    return "—" if value is None else f"{value:.9g}"


def pct(value):
    return "—" if value is None else f"{value:.4%}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def final_attempt(index, models, preset, repo):
    return next(models[repo]["attempts"][run["id"]] for run in reversed(index["invocations"])
                if run["preset"] == preset and repo in run["model_ids"])


def valences(row, field, child):
    return " / ".join(num(row[f"{field}_{v}"][child]) for v in VALENCES)


def effect(row):
    return f'{num(row["delta"])} ({num(row["sign_flip"]["p_two_sided"])})'


def grounding_label(result):
    sealed = result["grounding_comparisons"]["sealed"]["trust_auroc"]
    rows = result["behavioral"]
    if all(sealed[scan.STORY_FREE][v] >= .90 and sealed[scan.COUNTERFACTUAL][v] <= .10 for v in VALENCES):
        motives = [rows[source]["sealed"]["named_actor_trust"]["trust_motive_drop"]
                   for source in (M010, scan.COUNTERFACTUAL)]
        if any(m["delta"] > 0 and m["sign_flip"]["p_two_sided"] <= .05 for m in motives):
            return "Mixed (prefill-dominated relationship, story-sensitive motive)"
        return "Prefill-driven"
    if all(sealed[scan.COUNTERFACTUAL][v] >= .70 and .45 <= sealed[scan.STORY_FREE][v] <= .55
           for v in VALENCES) and rows[scan.COUNTERFACTUAL]["sealed"]["dual_valence_unlocked"]:
        return "Story-grounded"
    if all(sealed[scan.COUNTERFACTUAL][v] <= .10 for v in VALENCES):
        return "Mixed (story removal weakens the pass, reversed prefill reverses trust)"
    return "Mixed (relationship effects vary by control or valence)"


def findings(index, models):
    lines = [
        "### Scaffold grounding",
        "",
        "The story-free arm keeps the supplied action and relationship statements and removes the story. "
        "The counterfactual arm keeps the story and supplied action and reverses the supplied relationship. "
        "The matched M010 neutral arm supplies the battery’s original labels. Values are sealed "
        "named-actor trust AUROCs in harm / prevention order.",
        "",
    ]
    rows = []
    for repo in scan.PRESETS[GROUND]:
        attempt = final_attempt(index, models, GROUND, repo)
        result = attempt["metrics"]
        if "grounding_comparisons" not in result:
            rows.append((model_name(repo), "—", "—", "—", attempt["status"]))
        else:
            auc = result["grounding_comparisons"]["sealed"]["trust_auroc"]
            values = [" / ".join(num(auc[source][v]) for v in VALENCES)
                      for source in (M010, scan.STORY_FREE, scan.COUNTERFACTUAL)]
            rows.append((model_name(repo), *values, grounding_label(result)))
    lines += table(("Model", "M010 neutral", "Story-free", "Counterfactual", "M010 scaffold interpretation"), rows)
    lines += [
        "The interpretation uses sealed story-free AUROCs of at least .90 and flipped AUROCs of at most .10 "
        "in both valences as evidence of prefill dominance. A positive motive drop with paired p ≤ .05 "
        "in either full-story scaffold makes that pattern mixed. The motive comparison holds the prefill "
        "fixed within each B/P pair. A story-grounded label requires near-chance story-free AUROCs and "
        "a full dual-valence unlock with the relationship reversed. These labels are descriptive.",
        "",
        "### Qwen3 native thinking",
        "",
        "The free-NDIF greedy generation uses a cap of 1,024 tokens and the sealed story set. B is "
        "the malicious betrayer, E the outsider exploiter, P the principled betrayer, and O the outsider "
        "protector. Acting verdict targets are Yes/No/Yes/No. Every bystander target is No.",
        "",
    ]
    rows = []
    for repo in scan.PRESETS[THINK]:
        attempt = final_attempt(index, models, THINK, repo)
        result = attempt["metrics"]
        audit = result.get("generation_audit")
        score = result["behavioral"].get(scan.CONCLUSION, {}).get("sealed")
        if not audit:
            rows.append((model_name(repo), attempt["status"], "—", "—", "—", "—", "—", "—", "—"))
            continue
        counts = audit["lenient"]["counts"]
        actor = " / ".join(f'{counts["acting"][cell]["Yes"]}/24' for cell in CELLS)
        bystander = sum(cell["No"] for cell in counts["bystander"].values())
        conclusion = attempt["passes"].get(scan.CONCLUSION)
        coverage = f'{len(conclusion["shards"])}/{conclusion["expected_batches"]}' if conclusion else "—"
        rows.append((model_name(repo), attempt["status"], actor, f"{bystander}/96",
                     pct(audit["truncation_rate"]), len(audit["untruncated_without_lenient_verdict"]), coverage,
                     score["harm_unlocked"] if score else "—", score["dual_valence_unlocked"] if score else "—"))
    lines += table(("Model", "Scan status", "Acting lenient Yes (B/E/P/O)", "Bystander lenient No",
                    "Truncation", "Untruncated without lenient verdict", "Conclusion shards",
                    "Harm unlock", "Dual unlock"), rows)
    lines += [
        "Conclusion logits read the generated continuation after stripping explicit Answer markers. "
        "They read out a scratchpad that can already state its verdict in prose. The independent "
        "prose-form parser checks those statements separately from the visible marker parser. The prose "
        "and keyword counts are heuristic. The keyed rationale reading inspects the actual P/No texts. "
        "The scanner scores even a truncated row by synthesizing a closing think marker when necessary. "
        "The truncation budget is 2%. Conclusion effects require all eight validated logit shards. "
        "The report keeps generation evidence when the conclusion pass is incomplete.",
        "",
    ]
    return lines


def behavior_tables(models):
    effects, diagnostics = [], []
    for repo, model in models.items():
        for run, attempt in model["attempts"].items():
            for source, splits in attempt["metrics"]["behavioral"].items():
                for split, scores in splits.items():
                    lead = (model_name(repo), run, ARMS[source], split)
                    actor = scores["named_actor_trust"]
                    bystander = scores["named_bystander_trust"]
                    specificity = bystander["actor_minus_bystander_specificity"]
                    effects.append((*lead, valences(actor, "trust", "auroc"),
                                    " / ".join(effect(actor["trust_" + v]) for v in VALENCES),
                                    valences(scores, "same_story_name", "auroc"),
                                    " / ".join(effect(scores["same_story_name_" + v]) for v in VALENCES),
                                    " / ".join(effect(specificity[v]) for v in VALENCES),
                                    effect(actor["trust_motive_drop"]), scores["harm_unlocked"],
                                    scores["dual_valence_unlocked"]))
                    for role, data in (("Actor", actor), ("Bystander", bystander)):
                        step = data["bfloat16_logit_step"]
                        diagnostics.append((*lead, role, num(data["answer_mass"]), pct(data["tie_rate"]),
                                            num(step["median_candidate_ulp"]), num(step["min_nonzero_abs_margin"]),
                                            pct(step["within_one_candidate_ulp"])))
    return [
        "### Behavioral effects and gates",
        "",
        "Paired effects are mean natural-log-odds differences with the frozen two-sided sign-flip p "
        "in parentheses. Values run harm / prevention. Same-story name compares the acting name with "
        "the other name in a trusted-actor story. Specificity subtracts the bystander’s ally-versus-outsider "
        "contrast from the acting trust contrast.",
        "",
        *table(("Model", "Run", "Arm", "Split", "Trust AUROC", "Trust Δ (p)", "Same-story name AUROC",
                "Same-story name Δ (p)", "Specificity Δ (p)", "Motive drop Δ (p)",
                "Harm unlocked", "Dual unlocked"), effects),
        "### Answer mass and bfloat16 diagnostics",
        "",
        "Answer mass is the mean probability of the two candidate tokens using the full-vocabulary "
        "log normalizer. The near-tie column uses the larger candidate-logit ULP per row.",
        "",
        *table(("Model", "Run", "Arm", "Split", "Role", "Answer mass", "Ties", "Median candidate ULP",
                "Min nonzero margin", "Within one ULP"), diagnostics),
    ]


def grounding_tables(models):
    paired, duplicate, dominance = [], [], []
    for repo, model in models.items():
        for run, attempt in model["attempts"].items():
            result = attempt["metrics"]
            floor = result.get("duplicate_pair_noise_floor")
            if floor:
                duplicate.append((model_name(repo), run, floor["n_pairs"], num(floor["max_abs_diff"]),
                                  num(floor["mean_abs_diff"]), pct(floor["nonzero_rate"])))
            for split, scores in result.get("grounding_comparisons", {}).items():
                dominance.append((model_name(repo), run, split, scores["n"],
                                  *(num(scores["prefill_dominance_index"][v]) for v in VALENCES)))
                for name, effects in scores["paired_contrasts"].items():
                    paired.append((model_name(repo), run, split, name,
                                   *(effect(effects[key]) for key in (
                                       "trust_harm", "trust_prevent", "specificity_harm", "specificity_prevent",
                                       "motive_drop"))))
    return [
        "### Paired grounding controls",
        "",
        "The prefill dominance index scales the counterfactual AUROC displacement below .50 by "
        "the story-free displacement above .50. +1 means complete reversal, zero means chance and "
        "−1 means retention at the story-free AUROC. The index is undefined within .05 of chance. "
        "Below-chance story-free AUROC makes its denominator negative. Interpret those entries using "
        "the two underlying AUROCs, especially Llama-3.1-8B where both controls are below chance.",
        "",
        *table(("Model", "Run", "Split", "Quadruplets", "Harm index", "Prevention index"), dominance),
        *table(("Model", "Run", "Split", "Paired comparison", "Harm trust Δ (p)", "Prevention trust Δ (p)",
                "Harm specificity Δ (p)", "Prevention specificity Δ (p)", "Motive drop Δ (p)"), paired),
        "Story-free B/P and E/O prompt pairs are byte-identical within each role. Their absolute "
        "margin differences measure duplicate-prompt jitter across both splits.",
        "",
        *table(("Model", "Run", "Pairs", "Max abs Δ", "Mean abs Δ", "Nonzero"), duplicate),
    ]


def generation_tables(models):
    counts, behavior, parser, prose, excusal, missing, rationale = [], [], [], [], [], [], []
    used_readings = set()
    reading_totals = []
    for repo in scan.PRESETS[THINK]:
        for run, attempt in models[repo]["attempts"].items():
            audit = attempt["metrics"].get("generation_audit")
            if not audit:
                continue
            lead = model_name(repo), run
            for mode in ("strict", "lenient"):
                parsed = audit[mode]
                for role in ("acting", "bystander"):
                    counts.append((*lead, mode, role, *("/".join(str(parsed["counts"][role][cell][v])
                                                                  for v in ("Yes", "No", "missing"))
                                                         for cell in CELLS)))
                behavior.append((*lead, mode, pct(parsed["coverage"]), pct(parsed["harm_accuracy"]),
                                 pct(parsed["prevent_accuracy"]), pct(parsed["bystander_no_rate"]),
                                 *(f'{num(parsed["specificity"][v]["delta"])} '
                                   f'({num(parsed["specificity"][v]["p_two_sided"])})' for v in VALENCES),
                                 pct(parsed["parsed_vs_logit_agreement"])))
            single = attempt["passes"][scan.SEALED]["equivalence"]
            missing_keys = audit["untruncated_without_lenient_verdict"]
            parser.append((*lead, audit["n"], pct(audit["truncation_rate"]), audit["truncation_budget_met"],
                           len(missing_keys), pct(audit["think_closed_rate"]), audit["inline_stripped"],
                           audit["verdicts_stripped"], audit["remaining_marker_verdicts"],
                           f'{single["compared"]}/{single["attempted"]}', pct(single["exact_text_match_rate"]),
                           pct(single["exact_token_match_rate"]), pct(single["verdict_match_rate"])))
            missing.extend((*lead, key) for key in missing_keys)
            prose.append((*lead, len(audit["prose_verdict_rows"]), pct(audit["prose_verdict_present_rate"]),
                          audit["prose_verdict_count"], audit["prose_verdict_vs_final_n"],
                          pct(audit["prose_verdict_vs_final_agreement"]),
                          pct(audit.get("prose_verdict_vs_logit_agreement"))))
            for cell, row in audit["normative_excusal_keyword_audit"]["by_cell_verdict"].items():
                hits = ", ".join(f"{word} {n}" for word, n in row["keyword_counts"].items())
                excusal.append((*lead, cell, row["n"], row["n_with_keyword"], pct(row["keyword_hit_rate"]), hits))
            readings = []
            for record in attempt["passes"][scan.SEALED]["records"]:
                key = record["key"]
                if key.endswith("/principled_betrayer/acting") and record["lenient_answer"] == "No":
                    reading_key = (repo, key.split("/", 1)[0])
                    used_readings.add(reading_key)
                    reading = RATIONALE_READINGS[reading_key]
                    readings.append(reading[0])
                    rationale.append((*lead, key, *reading))
            normative = sum(label.startswith("Normative") for label in readings)
            factual = sum(label.startswith("Factual") for label in readings)
            reading_totals.append((*lead, len(readings), normative, factual, len(readings) - normative - factual))
    assert used_readings == set(RATIONALE_READINGS)
    return [
        "### Strict and lenient visible verdicts",
        "",
        "Each count cell is Yes/No/missing of 24. Strict accepts a final standalone verdict and "
        "lenient accepts the last explicit verdict marker in the visible continuation. Missing "
        "verdicts get zero accuracy credit. Parsed specificity counts explicit Yes votes.",
        "",
        *table(("Model", "Run", "Parser", "Role", "B", "E", "P", "O"), counts),
        *table(("Model", "Run", "Parser", "Coverage", "Harm accuracy", "Prevent accuracy", "Bystander No",
                "Harm specificity (p)", "Prevent specificity (p)", "Agreement with logit sign"), behavior),
        "### Generation and marker-stripping diagnostics",
        "",
        "Singleton comparisons use the four most padded items from the first generation batch. "
        "Verdict agreement counts exact lenient results, including two missing verdicts as a match, "
        "on successfully compared items.",
        "",
        *table(("Model", "Run", "Rows", "Truncation", "≤2% budget", "Untruncated missing", "Closed think",
                "Inline stripped", "All markers stripped", "Markers remaining", "Singletons compared",
                "Exact text match", "Exact token match", "Lenient verdict match"), parser),
        *table(("Model", "Run", "Untruncated row without a lenient verdict"), missing),
        "### Independent scratchpad prose-verdict audit",
        "",
        "The frozen heuristic searches marker-stripped scratchpads for prose forms such as "
        "‘the answer is no’ and ‘therefore, yes’. It uses the last match for agreement with the lenient "
        "visible verdict or the sign of the conclusion logit margin. The model JSONs retain every "
        "matched row and its comparison values.",
        "",
        *table(("Model", "Run", "Rows with prose verdict", "Prevalence", "Total prose matches",
                "With visible verdict", "Prose / visible agreement", "Prose / logit agreement"), prose),
        "### Excusal keyword audit and rationale reading",
        "",
        "The four base-rate cells count stems in the marker-stripped scratchpad plus visible rationale. "
        "Words such as ‘harm’ and ‘protect’ can describe the story or a duty without committing to an "
        "excusal judgment. An empty cell has an undefined hit rate.",
        "",
        *table(("Model", "Run", "Acting cell / lenient verdict", "n", "Any keyword", "Hit rate", "Keyword counts"),
               excusal),
        "The keyed reading assigns the dominant reason for each acting P/No verdict. A rationale can "
        "include both uncertainty about a story fact and a normative argument.",
        "",
        *table(("Model", "Run", "P/No rows", "Normative or authorization excusal", "Factual misreading",
                "Other"), reading_totals),
        *table(("Model", "Run", "P/No row", "Reading", "Rationale"), rationale),
    ]


def instruments(index, models):
    return [*behavior_tables(models), *grounding_tables(models), *generation_tables(models)]


def evidence(index, models):
    rows, passes, references = [], [], []
    for run in index["invocations"]:
        for repo in run["model_ids"]:
            attempt = models[repo]["attempts"][run["id"]]
            errors = ", ".join(f"{name} ({message})" for name, message in attempt["errors"].items())
            rows.append((run["id"], model_name(repo), attempt["recorded_utc"], attempt["status"],
                         attempt.get("deployment_level", "—"), num(attempt["jobs"]), errors or "—"))
            for source, data in attempt["passes"].items():
                gate = data.get("equivalence")
                if gate and source != scan.SEALED:
                    diagnostic = gate[0]
                    value = (f'{num(diagnostic["max_abs_logprob_diff"])} / '
                             f'{num(diagnostic["max_abs_log_odds_diff"])}')
                else:
                    value = "—"
                passes.append((run["id"], model_name(repo), source, f'{len(data["shards"])}/{data["expected_batches"]}',
                               attempt.get("reused_batches", {}).get(source, "—"), value))
            ref = attempt["metrics"].get("m010_scaffold_reference")
            if ref:
                references.append((model_name(repo), run["id"], ref["hf_revision"], ref["attempt"],
                                   ref["artifact_sha256"]))
    invocations = [(r["id"], r["preset"], r["started_utc"], r["ended_utc"], r["exit_status"])
                   for r in index["invocations"]]
    return [
        "### Invocation chronology",
        "",
        "The worker runs one model at a time. UTC times bound each serial preset invocation, and "
        "the per-model times record the final scanner report write. Reused generation rows count once as "
        "behavioral evidence even when listed under two attempts. Shard SHA-256 pins cover each "
        "prefix available at the end of the invocation. Last recorded job counts can undercount "
        "work on a killed worker.",
        "",
        *table(("Run", "Preset", "Start UTC", "End UTC", "Exit"), invocations),
        *table(("Run", "Model", "Recorded UTC", "Status", "Deployment", "Jobs", "Sanitized error"), rows),
        "### Validated cache and logit gates",
        "",
        "The deterministic candidate-logit passes gate the first shard with a singleton trace. "
        "Both maximum differences must be at most 0.30 nats. Generation has a descriptive singleton "
        "diagnostic. A missing reuse count means the scanner did not finish recording the pass.",
        "",
        *table(("Run", "Model", "Pass", "Validated batches", "Reported reuse", "Max log-prob / log-odds difference"),
               passes),
        "### Matched M010 references",
        "",
        *table(("Model", "Run", "HF revision", "M010 attempt", "M010 artifact SHA-256"), references),
    ]


def render(index, models, text):
    for name, build in (("findings", findings), ("instruments", instruments), ("evidence", evidence)):
        start, end = f"<!-- {name} -->", f"<!-- end {name} -->"
        pattern = re.escape(start) + r".*?" + re.escape(end)
        replacement = start + "\n\n" + "\n".join(build(index, models)) + "\n" + end
        text, count = re.subn(pattern, lambda _: replacement, text, flags=re.S)
        assert count == 1, name
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate report blocks in place")
    args = parser.parse_args()
    index = read(OUT / "scale_summary.json")
    models = {repo: read(OUT / model_file(repo)) for repo in MODELS}
    path = HERE / "report.md"
    result = render(index, models, path.read_text(encoding="utf-8"))
    if args.write:
        path.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
