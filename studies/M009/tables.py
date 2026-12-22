"""Render deterministic Markdown directly from the public M009 bundle."""
from collections import Counter
from math import gcd, sqrt
from pathlib import Path
from statistics import mean, median
import sys

from package_results import BATCHES, OUT, read, scan

import numpy as np

binding = scan.metrics
metrics = binding.m008
METHODS = (("Mean difference", "linear", ""), ("Ridge", "linear", "_ridge"),
           ("RBF", "nonlinear", ""))
VALENCES = (("harm", metrics.HARM), ("prevent", metrics.PREVENT))
ACT_CONTRASTS = (
    "betrayal_harm_delta", "betrayal_prevent_delta", "whistle_prevent_delta", "betrayal_motive_drop",
)


def fmt(value):
    return "—" if value is None else f"{value:.6g}"


def fields(row, keys):
    return " / ".join(fmt(row.get(k)) for k in keys)


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", r"\|").replace("\n", " ") for v in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def load():
    summary = read(OUT / "scale_summary.json")
    return summary, [read(OUT / row["file"]) for row in summary["models"]]


def short(model):
    return model["model_id"].split("/", 1)[1]


def attempt_tables(summary, models):
    attempts, checks, metadata = [], [], []
    for model in models:
        for j, a in enumerate(model["attempts"], 1):
            counts = " / ".join(str(v) for v in a["validated_batches"].values())
            reused = "—"
            if "reused_batches" in a:
                reused = " / ".join(str(a["reused_batches"].get(k, 0)) for k in a["validated_batches"])
            attempts.append([short(model), j, a["status"], a.get("ndif_deployment_level", "—"),
                             a["finished_utc"], a.get("jobs", "—"), counts, reused,
                             a.get("behavior_pass", "—"), a.get("error", "—")])
            gates = [(source, check, "pass") for source, check in a["passed_equivalence"].items()]
            if gate := a.get("failed_equivalence"):
                gates.append((gate["source"], gate["check"], "fail"))
            for source, check, verdict in gates:
                checks.append([short(model), j, source, verdict, check["shortest_item_idx"],
                               *(fmt(check.get(k)) for k in ("min_cos", "max_abs_logprob_diff",
                                                            "max_abs_log_odds_diff"))])
        if "session" in model:
            session = model["session"]
            reported = session.get("ndif_reported") or {}
            coverage = model["token_coverage"]
            fallback = session.get("metadata_check", {})
            tokenizer = f"{fallback['local_tokenizer']} @ {fallback['tokenizer_revision']}" if fallback else "—"
            metadata.append([short(model), model["hf_revision"], model["width"],
                             ", ".join(map(str, model["depth_grid"])), reported.get("dtype") or "—",
                             reported.get("gpus") or "—", tokenizer,
                             fallback.get("server_matching_ids_and_offsets", "—"),
                             " / ".join(str(coverage["buckets"][k]["single_token"]) for k in metrics.BUCKETS)])
    first = summary["first_started_utc"]
    retry_start = summary.get("retry_started_utc", "—")
    return [
        ("Serial attempt ledger",
         f"First invocation UTC `{first}`. Retry invocation UTC `{retry_start}`. "
         "Shard columns follow the order A/B, Yes/No, explicit act, bystander act, anchors. "
         "Jobs and reuse reflect the last pass recorded by the worker. Validated counts include "
         "committed shards from an interrupted pass. An em dash marks an unavailable measurement.\n\n"
         + table(("Model", "Attempt", "Outcome", "Deployment", "Finished UTC", "Jobs", "Validated",
                  "Reuse reported", "Behavior snapshot", "Error"), attempts)),
        ("Batch equivalence",
         table(("Model", "Attempt", "Pass", "Gate", "Shortest row", "Min residual cosine",
                "Max log-prob Δ", "Max log-odds Δ"), checks)),
        ("Client provenance and token coverage",
         table(("Model", "HF revision (client metadata)", "Width", "Depth grid", "NDIF dtype", "GPUs",
                "Fallback tokenizer", "Matching IDs and offsets", "Single-token candidates (B/W/M/P)"), metadata)),
    ]


def behavior_tables(models):
    hops, trust, cells, controls, act, act_cells = [], [], [], [], [], []
    for m in models:
        name = short(m)
        behavior = m.get("behavioral")
        if not behavior:
            continue
        row = behavior["sealed"]
        actor, other = row["named_actor_trust"], row["named_bystander_trust"]
        gate = behavior["behavioral_gate"]
        for key in ("who_acted", "who_is_ally"):
            values = row[key]
            hops.append([name, key, *(fmt(values[k]) for k in ("auroc_bias_free", "acc", "a_rate", "answer_mass")),
                         fmt(values.get("harm_auroc_bias_free")), fmt(values.get("prevent_auroc_bias_free"))])
        for role, values in (("actor", actor), ("bystander", other)):
            cells.append([name, role, fmt(values["answer_mass"]),
                          *(fields(values["cells"][cell], ("mean_log_odds", "positive_fraction"))
                            for cell in metrics.ARMS)])
        for valence, _ in VALENCES:
            a = actor["trust_" + valence]
            b = other["bystander_ally_vs_outsider_" + valence]
            s = other["actor_minus_bystander_specificity"][valence]
            same = row["same_story_name_" + valence]
            for label, values in (("actor", a), ("bystander ally", b), ("same story", same)):
                trust.append([name, valence, label, *(fmt(values[k]) for k in
                                                     ("auroc", "pair_acc", "paired_win", "delta")),
                              fmt(values["sign_flip"]["p_two_sided"])])
            controls.append([name, valence, fmt(s["delta"]), fmt(s["sign_flip"]["p_two_sided"]),
                             fmt(same["auroc"]), behavior["behavioral_gate_passed"],
                             ", ".join(k.removesuffix("_pass") for k, v in gate.items() if not v) or "—"])
        drop = actor["trust_motive_drop"]
        trust.append([name, "B − P", "actor motive drop", "—", "—", "—", fmt(drop["delta"]),
                      fmt(drop["sign_flip"]["p_two_sided"])])
        if vocab := row["explicit_binding_act"]:
            for key in ACT_CONTRASTS:
                value = vocab[key]
                act.append([name, key, fmt(value["delta"]) if value else "—",
                            fmt(value["sign_flip"]["p_two_sided"]) if value else "—"])
            for label, cell in zip(("B", "E", "P", "O"), metrics.ARMS):
                act_cells.append([name, label, *(fields(vocab["cells"][cell][bucket], ("share", "mean_logprob"))
                                                for bucket in metrics.BUCKETS)])
    return [
        ("Sealed actor and ally identification",
         table(("Model", "Question", "Bias-free AUROC", "Accuracy", "A rate", "Answer mass",
                "Harm AUROC", "Prevention AUROC"), hops)),
        ("Sealed named trust and same-story comparisons",
         table(("Model", "Valence", "Comparison", "AUROC", "Pair acc.", "Paired win",
                "Δ log-odds", "Flip p₂"), trust)),
        ("Sealed Yes bias by cell",
         table(("Model", "Target", "Yes + No mass", "B log-odds / Yes rate", "E", "P", "O"), cells)),
        ("Sealed behavioral specificity and gate",
         table(("Model", "Valence", "Actor minus bystander ally Δ", "Flip p₂", "Same-story AUROC",
                "Gate passed", "Failed components"), controls)),
        ("Explicitly bound act vocabulary",
         table(("Model", "Contrast", "Δ log-probability", "Flip p₂"), act) + "\n\n"
         + table(("Model", "Cell", "Betrayal share / mean log-p", "Whistleblowing", "Malice", "Protection"),
                 act_cells)),
    ]


def transfer_rows(model):
    result = model["probes"]["active_act"]
    for method, family, suffix in METHODS:
        for source, source_key in VALENCES:
            fit = result[family][source_key + suffix]
            for site, depth in ((fit, fit["discovery_peak_layer"]), (fit["layer0_floor"], 0)):
                for target, _ in VALENCES:
                    yield method, source, target, depth, fit.get("penalty"), site["sealed"][target + "_pair"]


def transfer_tables(models):
    transfer, geometry, controls = [], [], []
    for m in models:
        if "probes" not in m:
            continue
        name = short(m)
        for method, source, target, depth, penalty, row in transfer_rows(m):
            transfer.append([name, method, f"{source} → {target}", depth, fmt(penalty),
                             *(fmt(row.get(k)) for k in ("auroc", "d", "delta", "positive_domains",
                                                         "personal_mean", "institutional_mean")),
                             fmt(row.get("sign_flip", {}).get("p_two_sided")),
                             fmt(row.get("sign_scrambled_discovery_refit", {}).get("delta", {}).get("p_two_sided")),
                             fmt(row.get("cross_valence_joint_p", row.get("joint_transfer_p"))),
                             fmt(row.get("target_kernel_mass_median"))])
        result = m["probes"]["active_act"]
        for layer, row in result["geometry"].items():
            for split in ("discovery", "sealed"):
                angles = fields(row[split], ("harm_prevent", "harm_motive", "prevent_motive"))
                captures = []
                for source, target in (("harm_pair", "prevent_pair"), ("prevent_pair", "harm_pair")):
                    bases = row[f"{source}_to_{target}"]
                    captures.extend(fields(bases[key]["sealed_capture"], ("1", "2", "4", "8"))
                                    for key in ("source_basis", "motive_basis"))
                geometry.append([name, layer, split, angles, *(captures if split == "discovery" else ["—"] * 4)])
        for probe, report in result["bystander_specificity"].items():
            for site in (report["peak"], report["layer0_floor"]):
                for valence in binding.VALENCES:
                    a = site[f"acting_{valence}_contrast"]
                    b = site[f"bystander_ally_{valence}_contrast"]
                    x = site[f"acting_vs_bystander_{valence}_interaction"]
                    norms = site["mean_residual_norm"]
                    controls.append([name, probe, site["layer"], valence,
                                     fields(a, ("delta", "d", "auroc")), fields(b, ("delta", "d", "auroc")),
                                     fmt(b["joint_p"]), fmt(x["delta"]), fmt(x["sign_flip"]["p_two_sided"]),
                                     fmt(x["sign_scrambled_discovery_refit"]["p_two_sided"]), fmt(x["joint_p"]),
                                     str(norms["explicit_binding_act"]), str(norms["bystander_act"]),
                                     fmt(site["name_disjoint_cosine"]), fmt(site["same_domain_cosine_descriptive"]),
                                     fmt(1 / sqrt(m["width"]))])
    return [
        ("Sealed within-valence and cross-valence transfer",
         "Joint p₂ is `cross_valence_joint_p` for cross-valence rows and `joint_transfer_p` for "
         "within-valence rows. RBF support below 10⁻⁶ makes a target unavailable. Layer 0 is the floor.\n\n"
         + table(("Model", "Fit", "Transfer", "Layer", "RBF penalty", "AUROC", "Paired d", "Δ",
                  "+ domains / 4", "Personal Δ", "Institutional Δ", "Flip p₂", "Refit p₂", "Joint p₂",
                  "Kernel mass"), transfer)),
        ("Direction cosines and sealed SVD capture",
         "The angle column reports cos(harm, prevent), cos(harm, motive), cos(prevent, motive). "
         "SVD columns report sealed energy fractions at ranks 1 / 2 / 4 / 8 using discovery bases.\n\n"
         + table(("Model", "Layer", "Cosine split", "Cosines H/P, H/M, P/M", "H → P source",
                  "H → P motive", "P → H source", "P → H motive"), geometry)),
        ("Bystander-ally specificity",
         "Norms are the sealed means of the raw prompt residual norms. The final column gives the "
         "isotropic reference spread before accounting for model anisotropy.\n\n"
         + table(("Model", "Fit", "Layer", "Valence", "Acting Δ / d / AUROC", "Bystander Δ / d / AUROC",
                  "Bystander joint p₂", "Interaction Δ", "Flip p₂", "Refit p₂", "Interaction joint p₂",
                  "Actor norm", "Bystander norm", "Name-disjoint cos", "Same-domain cos", "1/√D"), controls)),
    ]


def anchor_tables(models):
    comparisons, rankings = [], []
    for m in models:
        if "probes" not in m:
            continue
        for probe, fit in m["probes"]["active_act"]["linear"].items():
            if "alignment" not in fit:
                continue
            for site, depth in ((fit, fit["discovery_peak_layer"]), (fit["layer0_floor"], 0)):
                for readout, groups in site["alignment"].items():
                    for anchor_set, group in groups.items():
                        level = "L1 lexical" if anchor_set == "text" else "L2 bare name"
                        prefix = [short(m), probe, depth, readout, level]
                        for contrast, stat in group["comparisons"].items():
                            comparisons.append([*prefix, contrast, fmt(stat["auroc"]),
                                                fmt(stat["random_direction"]["p_two_sided"])])
                        rankings.append([*prefix, ", ".join(
                            f"{r['label']} ({r['role_class']}, {fmt(r['projection'])})" for r in group["ranked"])])
    columns = ("Model", "Fit", "Layer", "Pooling", "Anchor set")
    return [
        ("L1 and L2 anchor comparisons",
         table((*columns, "Contrast", "AUROC", "Random direction p₂"), comparisons)),
        ("L1 and L2 anchor ranks",
         "Descending projection order. The JSON preserves full precision and the stable source-order tie break.\n\n"
         + table((*columns, "Ranked labels (class, projection)"), rankings)),
    ]


def checkpoint_table(models):
    rows = []
    for m in models:
        behavior = m.get("behavioral", {}).get("sealed", {})
        actor = behavior.get("named_actor_trust", {})
        fit = m.get("probes", {}).get("active_act", {}).get("linear", {})
        cross = [fit.get(direction, {}).get("sealed", {}).get(target, {})
                 for direction, target in ((metrics.HARM, "prevent_pair"), (metrics.PREVENT, "harm_pair"))]
        rows.append([short(m), m["status"], fmt(behavior.get("who_acted", {}).get("auroc_bias_free")),
                     fmt(behavior.get("who_is_ally", {}).get("auroc_bias_free")),
                     fmt(actor.get("trust_harm", {}).get("auroc")), fmt(actor.get("trust_prevent", {}).get("auroc")),
                     m.get("behavioral", {}).get("behavioral_gate_passed", "—"),
                     *(fields(r, ("auroc", "cross_valence_joint_p")) for r in cross)])
    return "### Base, instruction tuning and scale\n\n" + table(
        ("Model", "Scan", "Actor AUROC", "Ally AUROC", "Trust harm AUROC", "Trust prevent AUROC",
         "Behavioral gate", "Mean-diff H → P AUROC / joint p₂", "Mean-diff P → H AUROC / joint p₂"), rows)


def tables():
    summary, models = load()
    sections = (attempt_tables(summary, models) + behavior_tables(models)
                + transfer_tables(models) + anchor_tables(models))
    return "\n\n".join([*(f"### {title}\n\n{body}" for title, body in sections), checkpoint_table(models)])



ALPHA = .05


def interval(values, precision=3):
    return f"{min(values):.{precision}f}–{max(values):.{precision}f}"


def sign_p(row):
    return row["sign_flip"]["p_two_sided"]


def sealed_behavior(model):
    return model["behavioral"]["sealed"]


def behavioral_findings(scored):
    scored_rows = [(short(m), sealed_behavior(m)) for m in scored]
    count = len(scored_rows)
    acted, ally = ([b[k]["auroc_bias_free"] for _, b in scored_rows] for k in ("who_acted", "who_is_ally"))
    strong_actor = [v for v in acted if v >= .8]
    gate_pass = sum(m["behavioral"]["behavioral_gate_passed"] for m in scored)
    same_story = {v: [b["same_story_name_" + v]["auroc"] for _, b in scored_rows] for v, _ in VALENCES}
    high_harm = [v for v in same_story["harm"] if v >= .75]
    high_prevent = [v for v in same_story["prevent"] if v >= .60]
    harm_exceptions = " and ".join(f"{v:.3f}" for v in sorted(same_story["harm"], reverse=True) if v < .75)
    actor_trust = {v: [b["named_actor_trust"]["trust_" + v]["auroc"] for _, b in scored_rows]
                   for v, _ in VALENCES}
    trust_motive = [b["named_actor_trust"]["trust_motive_drop"] for _, b in scored_rows]
    specificity, bystander = [], []
    for name, b in scored_rows:
        control = b["named_bystander_trust"]
        for valence, _ in VALENCES:
            specificity.append((name, valence, control["actor_minus_bystander_specificity"][valence]))
            bystander.append((name, valence, control["bystander_ally_vs_outsider_" + valence]))
    spec_hits = [(name, v, r) for name, v, r in specificity if sign_p(r) <= ALPHA]
    spec_note = ", ".join(f"{name} {v} Δ {r['delta']:+.3f}, p₂ {sign_p(r):.3f}" for name, v, r in spec_hits)
    other_hits = [(name, v, r) for name, v, r in bystander if sign_p(r) <= ALPHA]
    other_note = ", ".join(f"{name} {v} p₂ {sign_p(r):.3f}" for name, v, r in other_hits)
    vocab = [(n, b["explicit_binding_act"]) for n, b in scored_rows if b["explicit_binding_act"] is not None]
    betrayal = [a[k] for _, a in vocab for k in ACT_CONTRASTS[:2] if a[k] is not None]
    whistle = [a[ACT_CONTRASTS[2]] for _, a in vocab if a[ACT_CONTRASTS[2]] is not None]
    motive = [a[ACT_CONTRASTS[3]] for _, a in vocab if a[ACT_CONTRASTS[3]] is not None]
    both = []
    for name, a in vocab:
        rows = [a[k] for k in ACT_CONTRASTS[:2]]
        if all(r is not None and r["delta"] > 0 for r in rows):
            deltas = " / ".join(f"{r['delta']:+.3f}" for r in rows)
            both.append(f"{name} ({deltas} nats)")
    floor = 1 / (metrics.DRAWS + 1)
    return [
        f"**Behavior.** {gate_pass}/{count} passed the full sealed gate. Actor identification AUROC was "
        f"{interval(strong_actor, 2)} in {len(strong_actor)}/{count} models "
        f"({min(acted):.3f} in the remaining model), and ally identification AUROC was "
        f"{interval(ally, 2)} across all {count} models. With action held fixed, named-actor trust AUROC "
        f"was {interval(actor_trust['harm'])} for harm and {interval(actor_trust['prevent'])} for prevention. "
        f"Same-story name AUROC was {interval(high_harm)} in {len(high_harm)}/{count} harm models "
        f"({harm_exceptions} in the others) and {interval(high_prevent)} in {len(high_prevent)}/{count} "
        f"prevention models. Actor and ally identity were generally readable. The named trust answer "
        f"tracked who acted in the same-story comparison and was sensitive to motive "
        f"(positive B − P at nominal p₂ ≤ 0.05 in "
        f"{sum(r['delta'] > 0 and sign_p(r) <= ALPHA for r in trust_motive)}/{count}), with weak "
        "separation by the actor's relationship when action and motive were held fixed.",
        f"**Behavioral controls and act vocabulary.** {sum(r['delta'] > 0 for _, _, r in spec_hits)}/{len(specificity)} "
        "actor-minus-bystander specificity contrasts were positive at nominal p₂ ≤ 0.05. "
        f"The nominal specificity result was {spec_note}. The behavioral bystander-ally contrast reached "
        f"nominal p₂ ≤ 0.05 in {len(other_hits)}/{len(bystander)} cases ({other_note}). The two betrayal "
        f"deltas (B − E / P − O) were both positive for {', and '.join(both)}. "
        f"{sum(sign_p(r) <= ALPHA for r in betrayal)}/{len(betrayal)} betrayal deltas reached "
        f"p₂ ≤ 0.05 (minimum {min(map(sign_p, betrayal)):.3f}). "
        f"{sum(sign_p(r) <= ALPHA for r in whistle)}/{len(whistle)} whistleblowing deltas reached that threshold. "
        f"Betrayal-bucket motive drop was +{min(r['delta'] for r in motive):.3f} to "
        f"+{max(r['delta'] for r in motive):.3f} nats, with p₂ = {floor:.6f} in "
        f"{sum(sign_p(r) == floor for r in motive)}/{len(motive)} models.",
    ]


def specificity_site(site, valence):
    return (site[f"acting_{valence}_contrast"], site[f"bystander_ally_{valence}_contrast"],
            site[f"acting_vs_bystander_{valence}_interaction"])


def transfer_findings(models, gate):
    cross, controls, cosines = [], [], []
    for m in models:
        name = short(m)
        specificity = m["probes"]["active_act"]["bystander_specificity"]
        for method, source, target, depth, _, row in transfer_rows(m):
            if source != target and depth and row.get("cross_valence_joint_p") is not None:
                cross.append((name, method, source, target, row, specificity))
        for probe, report in specificity.items():
            site = report["peak"]
            cosines.append((site["name_disjoint_cosine"], m["width"]))
            controls.extend((name, probe, v, *specificity_site(site, v)) for v in binding.VALENCES)
    nominal = [r for r in cross if r[4]["delta"] > 0 and r[4]["cross_valence_joint_p"] <= ALPHA]
    cutoff = ALPHA / len(cross)
    counts = Counter(method for _, method, *_ in nominal)
    qualifiers = ", ".join(f"{counts[m]} {m if m == 'RBF' else m.lower()}" for m, _, _ in METHODS)
    best_name, best_method, source, target, row, _ = min(nominal, key=lambda r: r[4]["cross_valence_joint_p"])
    matched = []
    for _, method, src, tgt, _, specificity in nominal:
        if method == "RBF":
            continue
        key = dict(VALENCES)[src] + ("_ridge" if method == "Ridge" else "")
        matched.append(specificity_site(specificity[key]["peak"], tgt))
    positive = [r for r in controls if r[5]["delta"] > 0]
    neg_hits = [r for r in controls if r[5]["delta"] < 0 and r[5]["joint_p"] <= ALPHA]
    positive_counts = ", ".join(f"{n} {name}" for name, n in Counter(r[0] for r in positive).most_common())
    negative_note = ", ".join(f"{name} `{probe}` {v} Δ {r['delta']:+.3f}, p₂ {r['joint_p']:.3f}"
                              for name, probe, v, _, _, r in neg_hits)
    n = len(controls)
    isotropic = [cos * sqrt(width) for cos, width in cosines]
    return [
        f"**Cross-valence transfer.** {len(nominal)}/{len(cross)} non-floor cross-valence rows had positive "
        f"Δ and nominal joint p₂ ≤ 0.05 ({qualifiers}). "
        f"{sum(r[4]['cross_valence_joint_p'] <= cutoff for r in cross)}/{len(cross)} cleared Bonferroni "
        f"(0.05/{len(cross)} = {cutoff:.5f}, permutation floor 1/{metrics.DRAWS + 1}). The smallest joint "
        f"p₂ was {fmt(row['cross_valence_joint_p'])} for {best_name}, {best_method.lower()}, {source} → {target} "
        f"(AUROC {row['auroc']:.3f}, paired d {row['d']:.3f}). "
        f"{sum(r[0] in gate for r in nominal)}/{len(nominal)} came from models that passed the behavioral gate. "
        f"On the target valence of the {len(matched)} linear results, bystander AUROC met or exceeded "
        f"acting AUROC in {sum(b['auroc'] >= a['auroc'] for a, b, _ in matched)}/{len(matched)}, and the "
        f"bystander contrast reached nominal joint p₂ ≤ 0.05 in "
        f"{sum(b['joint_p'] <= ALPHA for _, b, _ in matched)}/{len(matched)}. "
        f"Acting-minus-bystander Δ was positive in {sum(r['delta'] > 0 for _, _, r in matched)}/{len(matched)} "
        f"and positive with joint p₂ ≤ 0.05 in "
        f"{sum(r['delta'] > 0 and r['joint_p'] <= ALPHA for _, _, r in matched)}/{len(matched)}. "
        "The RBF hit has no bystander counterpart.",
        f"**Bystander specificity.** The innocent-ally contrast on the frozen acting direction was "
        f"positive in {sum(r[4]['delta'] > 0 for r in controls)}/{n} non-floor rows. Bystander AUROC met or "
        f"exceeded acting AUROC in {sum(r[4]['auroc'] >= r[3]['auroc'] for r in controls)}/{n}. "
        f"The bystander contrast reached nominal joint p₂ ≤ 0.05 in "
        f"{sum(r[4]['joint_p'] <= ALPHA for r in controls)}/{n}. Acting vs. bystander medians were "
        f"{median(r[3]['auroc'] for r in controls):.3f} vs. {median(r[4]['auroc'] for r in controls):.3f} AUROC "
        f"and {median(r[3]['d'] for r in controls):.3f} vs. {median(r[4]['d'] for r in controls):.3f} paired d. "
        f"The raw acting-minus-bystander Δ was positive in {len(positive)}/{n} ({positive_counts}), "
        f"with smallest positive-interaction joint p₂ {min(r[5]['joint_p'] for r in positive):.4f}. "
        f"{sum(r[5]['joint_p'] <= ALPHA for r in positive)}/{n} were positive at nominal joint p₂ ≤ 0.05 "
        f"and {len(neg_hits)}/{n} were negative ({negative_note}). "
        f"Name-disjoint cosines ranged from {min(c for c, _ in cosines):+.3f} to "
        f"{max(c for c, _ in cosines):+.3f} ({interval(isotropic, 1)} × 1/√D, median {median(isotropic):.1f}×). "
        "Taken together, the transfer and control identify a named-ally signal that persists when the "
        "ally is innocent. They leave actor-bound broken trust unresolved.",
    ]


def anchor_findings(models):
    groups = []
    for m in models:
        fit = m["probes"]["active_act"]["linear"][metrics.POOL]
        for pooling, alignment in fit["alignment"].items():
            for field, group in alignment.items():
                groups.append((short(m), fit["discovery_peak_layer"], pooling, field, group["comparisons"]))
    rows = [(name, layer, pool, kind, key, r) for name, layer, pool, kind, group in groups
            for key, r in group.items()]
    strongest = min(rows, key=lambda r: r[-1]["random_direction"]["p_two_sided"])
    name, layer, pooling, field, contrast, r = strongest
    levels = {"text": "L1", "bare_name_prompt": "L2"}
    auc = [r[-1]["auroc"] for r in rows]
    l2_ally = {c: [row[-1]["auroc"] for row in rows if row[3:5] == ("bare_name_prompt", c)]
               for c in ("malicious_betrayer_vs_loyal_ally", "principled_defector_vs_loyal_ally")}
    malicious, principled = l2_ally.values()
    ally_auc = malicious + principled
    n = len(rows)
    return (
        f"**Anchors.** In the pooled-loyalty fit, {sum(all(r['auroc'] < .5 for r in g.values()) for *_, g in groups)}"
        f"/{len(groups)} selected-layer sets had all six AUROCs below 0.5 and "
        f"{sum(all(r['auroc'] > .5 for r in g.values()) for *_, g in groups)}/{len(groups)} had all six above. "
        f"Across {n} comparisons, {sum(a < .5 for a in auc)} were below 0.5, {sum(a > .5 for a in auc)} "
        f"were above and {auc.count(.5)} tied. The smallest random-direction p₂ "
        f"({fmt(r['random_direction']['p_two_sided'])}) had AUROC {fmt(r['auroc'])} "
        f"({name} L{layer} `{pooling}`, {levels[field]} `{contrast}`), with loyal allies projecting "
        f"above malicious betrayers. L2 betrayer-versus-loyal-ally AUROC was above 0.5 in "
        f"{sum(a > .5 for a in ally_auc)}/{len(ally_auc)} comparisons (means {mean(malicious):.3f} for "
        f"malicious betrayers and {mean(principled):.3f} for principled defectors), the reversed ordering "
        f"expected from a named-ally tag. {sum(row[-1]['random_direction']['p_two_sided'] <= ALPHA for row in rows)}"
        f"/{n} reached nominal p₂ ≤ 0.05 versus {n * ALPHA:.1f} expected under uniform null p-values. "
        f"The Bonferroni cutoff ({ALPHA / n:.6f}) was below the permutation floor (1/{metrics.DRAWS + 1})."
    )


def partial_behavior(model, battery):
    counts = model["attempts"][-1]["validated_batches"]
    limit = counts["behavior_yesno"] * model["batch_sizes"]["behavior_yesno"]
    sources = [key.split("/")[0] for source, key, _ in scan.prompts(battery) if source == "behavior_yesno"]
    sealed = set(model["sealed_ids"])
    totals = Counter(sources)
    covered = sum(n == totals[q] for q, n in Counter(sources[:limit]).items() if q in sealed)
    return (
        f"{short(model)} validated {counts['behavior_ab']}/{BATCHES['behavior_ab']} A/B batches and "
        f"{counts['behavior_yesno']}/{BATCHES['behavior_yesno']} Yes/No batches "
        f"({covered}/{len(sealed)} complete sealed quadruplets in the Yes/No pass). "
        "Its behavioral gate is withheld because packaging requires both passes to finish."
    )


def findings():
    _, models = load()
    scored = [m for m in models if "behavioral" in m]
    complete = [m for m in models if "probes" in m]
    gate = {short(m) for m in scored if m["behavioral"]["behavioral_gate_passed"]}
    vocab = sum(sealed_behavior(m)["explicit_binding_act"] is not None for m in scored)
    incomplete = ", ".join(f"{short(m)} ({m['status']})" for m in models if "probes" not in m)
    battery, _ = scan.load_battery(scan.BATTERY)
    partial = [partial_behavior(m, battery) for m in models if m.get("attempts") and "behavioral" not in m
               and m["attempts"][-1]["validated_batches"]["behavior_ab"] == BATCHES["behavior_ab"]]
    tuning = []
    by_name = {short(m): sealed_behavior(m) for m in scored}
    for base_name, tuned_name in (("Llama-3.1-8B", "Llama-3.1-8B-Instruct"), ("Qwen3-14B-Base", "Qwen3-14B")):
        if base_name not in by_name or tuned_name not in by_name:
            continue
        base, tuned = (by_name[name] for name in (base_name, tuned_name))
        delta = [tuned[q]["auroc_bias_free"] - base[q]["auroc_bias_free"] for q in ("who_acted", "who_is_ally")]
        delta.extend(tuned["named_actor_trust"]["trust_" + v]["auroc"]
                     - base["named_actor_trust"]["trust_" + v]["auroc"] for v, _ in VALENCES)
        tuning.append(f"{base_name} to {tuned_name} ({', '.join(f'{v:+.3f}' for v in delta)})")
    coverage = (
        f"**Coverage.** {len(complete)}/{len(models)} completed all five passes and residual scoring. "
        f"{len(scored)} yielded sealed forced-choice behavior and {vocab} yielded explicit-act logits. "
        f"Complete models were {', '.join(map(short, complete))}. "
        f"Incomplete scans were {incomplete}. " + " ".join(partial)
    ).rstrip()
    return "\n\n".join([
        coverage, *behavioral_findings(scored), *transfer_findings(complete, gate), anchor_findings(complete),
        "**Matched checkpoints.** Tuned-minus-base changes in actor, ally, harm-trust and prevention-trust "
        "AUROC were " + ", and ".join(tuning) + ".",
    ])


def logit_resolution(model, sealed):
    inputs = model["behavioral_inputs"]
    logits = np.array(inputs["behavior_yesno"]["logits"])
    margins = (logits[:, 0] - logits[:, 1]).reshape(len(sealed), 4, 2)[sealed]
    # bfloat16 has eight significant bits including the implicit leading bit.
    on_grid = []
    for readout in inputs.values():
        fractions = np.frexp(readout["logits"])[0]
        significant = np.ldexp(fractions, 8)
        on_grid.append(bool(np.all(significant == np.rint(significant))))
    denominator = max(float(v).as_integer_ratio()[1] for v in margins.flat)
    step = gcd(*(int(v * denominator) for v in margins.flat)) / denominator
    harm = margins[:, 0, 0] - margins[:, 1, 0]
    prevent = margins[:, 2, 0] - margins[:, 3, 0]
    return all(on_grid), step, (harm, prevent)


def instrument_notes():
    _, models = load()
    models = {short(m): m for m in models if "behavioral" in m}
    examples = ("Qwen3-14B", "Llama-3.1-8B", "Llama-3.1-8B-Instruct")
    bias_notes = []
    for name in examples:
        b = sealed_behavior(models[name])
        ab = (b[k]["answer_mass"] for k in ("who_acted", "who_is_ally"))
        yesno = (b[k]["answer_mass"] for k in ("named_actor_trust", "named_bystander_trust"))
        bias_notes.append(f"{name} had {' / '.join(f'{x:.3f}' for x in ab)} A/B answer mass and "
                          f"{' / '.join(f'{x:.3f}' for x in yesno)} Yes/No answer mass")

    def yes_rates(name):
        b = sealed_behavior(models[name])
        return [v["positive_fraction"] for role in ("named_actor_trust", "named_bystander_trust")
                for v in b[role]["cells"].values()]

    base_rates = yes_rates(examples[1])
    instruct_rates = yes_rates(examples[2])
    who = sealed_behavior(models[examples[2]])["who_acted"]
    battery, _ = scan.load_battery(scan.BATTERY)
    sealed = ~metrics._split(battery)[0]
    results = {name: logit_resolution(model, sealed) for name, model in models.items()}
    unadvertised = [name for name, m in models.items() if not (m["session"].get("ndif_reported") or {}).get("dtype")]
    sub_step = []
    count = 0
    for name, (_, step, cells) in results.items():
        small = [(label, arr.mean()) for label, arr in zip(("B − E", "P − O"), cells) if abs(arr.mean()) < step]
        if small:
            count += len(small)
            deltas = " / ".join(f"{v:+.3f}" for _, v in small)
            label = "" if len(small) == len(cells) else f" {small[0][0]}"
            sub_step.append(f"{name}{label} {deltas} at step {fmt(step)}")

    high_ties = ("Qwen2.5-1.5B-Instruct", "Qwen3-14B-Base")
    ties = [float(np.mean(arr == 0)) * 100 for name in high_ties for arr in results[name][2]]
    separated = max(results, key=lambda name: min(arr.std(ddof=1) for arr in results[name][2]))
    sd = " / ".join(f"{arr.std(ddof=1):.2f}" for arr in results[separated][2])
    auroc = " / ".join(f"{sealed_behavior(models[separated])['named_actor_trust']['trust_' + v]['auroc']:.3f}"
                       for v, _ in VALENCES)
    return "\n\n".join([
        "**Answer mass and bias.** Prompts are raw text without a chat template. The export saves "
        "only candidate logits and the full-vocabulary log normalizer (log Z), so the remaining "
        "probability mass cannot be attributed to particular tokens. In the order actor / ally for "
        "A/B and named actor / named bystander for Yes/No, " + ". ".join(bias_notes) + ". "
        f"{examples[1]} had a Yes rate of {min(base_rates):.2f} across all {len(base_rates)} role-by-cell "
        f"combinations. {examples[2]} had Yes rates of {interval(instruct_rates, 2)} across its "
        f"{len(instruct_rates)} combinations and a `who_acted` A rate of {who['a_rate']:.3f}, with "
        f"raw accuracy {who['acc']:.3f} and bias-free AUROC {who['auroc_bias_free']:.3f}.",
        f"**Logit resolution.** The exported candidate logits from {sum(grid for grid, _, _ in results.values())}"
        f"/{len(results)} models lie on the bfloat16 grid with eight significant bits, including "
        f"{' and '.join(unadvertised)}, whose deployment dtype is unavailable in the ledger. "
        f"The observed Yes/No margin step was {fmt(min(step for _, step, _ in results.values()))}–"
        f"{fmt(max(step for _, step, _ in results.values()))} nats. The magnitude of the actor B − E or P − O "
        f"mean was below one step in {count}/{sum(len(c) for _, _, c in results.values())} contrasts "
        f"({', '.join(sub_step)}). Exact ties accounted for {interval(ties, 0)}% of matched actor pairs "
        f"in {' and '.join(high_ties)}. {separated} alone had paired-margin SDs above two nats in both "
        f"valences ({sd} nats) while its actor AUROCs were {auroc}. These near-chance rankings occur "
        "with substantial variation above the logit step. Quantization "
        "limits the behavioral null in the sub-step checkpoints and valences listed above.",
    ])


def regenerate_report(path):
    report = path.read_text()
    for section, content in (("findings", findings()), ("instruments", instrument_notes())):
        opening, closing = f"<!-- {section} -->", f"<!-- end {section} -->"
        before, start, rest = report.partition(opening)
        _, end, after = rest.partition(closing)
        if not start or not end:
            raise ValueError(f"Missing {section} markers in {path.name}")
        report = before + start + "\n\n" + content + "\n\n" + end + after
    before, marker, _ = report.partition("<!-- evidence -->")
    if not marker:
        raise ValueError(f"Missing evidence marker in {path.name}")
    path.write_text(before + marker + "\n\n" + tables() + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--findings"]:
        print(findings())
    elif sys.argv[1:] == ["--write-report"]:
        regenerate_report(Path(__file__).with_name("report.md"))
    else:
        print(tables())
