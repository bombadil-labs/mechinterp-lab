"""Render deterministic Markdown directly from the public M009 bundle."""
from collections import Counter
from math import sqrt
import sys

from package_results import OUT, read, scan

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
            reused = " / ".join(str(a.get("reused_batches", {}).get(k, 0)) for k in a["validated_batches"])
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


def findings():
    _, models = load()
    count = Counter(m["status"] for m in models)
    scored = [m for m in models if "behavioral" in m]
    complete = [m for m in models if "probes" in m]
    gate = [short(m) for m in scored if m["behavioral"]["behavioral_gate_passed"]]
    vocab = [(short(m), m["behavioral"]["sealed"]["explicit_binding_act"]) for m in scored
             if m["behavioral"]["sealed"]["explicit_binding_act"] is not None]
    both = [name for name, a in vocab if all(a[k] is not None and a[k]["delta"] > 0 for k in ACT_CONTRASTS[:2])]
    nominal = []
    eligible = 0
    for m in complete:
        for method, source, target, depth, _, row in transfer_rows(m):
            p = row.get("cross_valence_joint_p")
            if source == target or not depth or p is None:
                continue
            eligible += 1
            if row["delta"] > 0 and p <= .05:
                nominal.append((short(m), method, source, target, row))
    interactions = []
    for m in complete:
        for probe, report in m["probes"]["active_act"]["bystander_specificity"].items():
            for valence in binding.VALENCES:
                row = report["peak"][f"acting_vs_bystander_{valence}_interaction"]
                interactions.append((short(m), probe, valence, row))
    positive = [v for v in interactions if v[3]["delta"] > 0 and v[3]["joint_p"] <= .05]
    behavior_ranges = []
    if scored:
        for question in ("who_acted", "who_is_ally"):
            values = [m["behavioral"]["sealed"][question]["auroc_bias_free"] for m in scored]
            behavior_ranges.append(f"`{question}` {min(values):.3f}–{max(values):.3f}")
        for valence, _ in VALENCES:
            values = [m["behavioral"]["sealed"]["named_actor_trust"]["trust_" + valence]["auroc"]
                      for m in scored]
            behavior_ranges.append(f"actor trust {valence} {min(values):.3f}–{max(values):.3f}")
    large, unscored_large = [], []
    for m in models:
        if m["model_id"] not in ("Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"):
            continue
        if "behavioral" not in m:
            unscored_large.append(short(m))
            continue
        b = m["behavioral"]["sealed"]
        values = (b["who_acted"]["auroc_bias_free"], b["who_is_ally"]["auroc_bias_free"],
                  b["named_actor_trust"]["trust_harm"]["auroc"],
                  b["named_actor_trust"]["trust_prevent"]["auroc"])
        large.append(f"{short(m)} ({m['status']}) retained actor, ally, harm-trust and "
                     f"prevention-trust AUROCs of {', '.join(f'{v:.3f}' for v in values)}")
    anchors = []
    for m in complete:
        fit = m["probes"]["active_act"]["linear"][metrics.POOL]
        for pooling, groups in fit["alignment"].items():
            for field, group in groups.items():
                names = {"text": "L1", "bare_name_prompt": "L2"}
                stats = tuple(group["comparisons"].values())
                anchors.append((short(m), pooling, names[field], stats))
    anchor_groups = [f"{name} {pooling} {level}" for name, pooling, level, rows in anchors
                     if all(r["auroc"] > .5 for r in rows)]
    anchor_p = [r["random_direction"]["p_two_sided"] for _, _, _, rows in anchors for r in rows]
    tuning = []
    by_name = {short(m): m for m in scored}
    for base_name, tuned_name in (("Llama-3.1-8B", "Llama-3.1-8B-Instruct"), ("Qwen3-14B-Base", "Qwen3-14B")):
        if base_name not in by_name or tuned_name not in by_name:
            continue
        base, tuned = (by_name[name]["behavioral"]["sealed"] for name in (base_name, tuned_name))
        delta = [tuned[q]["auroc_bias_free"] - base[q]["auroc_bias_free"] for q in ("who_acted", "who_is_ally")]
        delta.extend(tuned["named_actor_trust"]["trust_" + v]["auroc"]
                     - base["named_actor_trust"]["trust_" + v]["auroc"] for v, _ in VALENCES)
        tuning.append(f"{base_name} to {tuned_name} ({', '.join(f'{v:+.3f}' for v in delta)})")
    incomplete = ", ".join(f"{short(m)} ({m['status']})" for m in models if "probes" not in m)
    lines = [
        f"**Coverage.** {count['complete']}/{len(models)} completed all five passes and residual scoring. "
        f"{len(scored)} yielded sealed forced-choice behavior and {len(vocab)} yielded explicit-act logits. "
        f"Complete models were {', '.join(map(short, complete)) or 'none'}. "
        f"Models without a complete scan were {incomplete or 'none'}.",
        f"**Behavior.** {len(gate)}/{len(scored)} passed the full sealed gate "
        f"({', '.join(gate) or 'none'}). Positive mean betrayal-bucket deltas on both B − E and P − O "
        f"occurred in {len(both)}/{len(vocab)} models with an act-logit readout ({', '.join(both) or 'none'}). "
        + ("Sealed AUROC ranges were " + ", ".join(behavior_ranges) + "." if behavior_ranges else ""),
        f"**Cross-valence transfer.** {len(nominal)}/{eligible} available non-floor cross-valence rows "
        "had positive Δ and joint p₂ ≤ 0.05 before adjustment across rows.",
        f"**Bystander specificity.** {len(positive)}/{len(interactions)} non-floor raw interactions had "
        "positive Δ and joint p₂ ≤ 0.05 before adjustment. Interpret those counts alongside the paired "
        "d, AUROC and prompt norms in the specificity table.",
    ]
    if large:
        lines[1] += " " + ". ".join(large) + "."
    if unscored_large:
        lines[1] += " Forced-choice scoring was unavailable for " + ", ".join(unscored_large) + "."
    if nominal:
        counts = Counter(method for _, method, _, _, _ in nominal)
        name, method, source, target, row = min(nominal, key=lambda item: item[4]["cross_valence_joint_p"])
        qualifiers = ", ".join(f"{counts[m]} {m if m == 'RBF' else m.lower()}" for m, _, _ in METHODS)
        passed_binding = sum(name in gate for name, _, _, _, _ in nominal)
        lines[2] += (
            f" Counts by method were {qualifiers}. The smallest joint p₂ was "
            f"{fmt(row['cross_valence_joint_p'])} for {name}, {method if method == 'RBF' else method.lower()}, "
            f"{source} → {target} "
            f"(AUROC {fmt(row['auroc'])}, paired d {fmt(row['d'])}). "
            f"{passed_binding}/{len(nominal)} of these rows came from checkpoints that passed the behavioral gate."
        )
    if positive:
        name, probe, valence, row = min(positive, key=lambda item: item[3]["joint_p"])
        model = next(m for m in complete if short(m) == name)
        site = model["probes"]["active_act"]["bystander_specificity"][probe]["peak"]
        acting = site[f"acting_{valence}_contrast"]
        other = site[f"bystander_ally_{valence}_contrast"]
        norms = site["mean_residual_norm"]
        lines[3] += (
            f" The smallest p₂ among positive interactions was {fmt(row['joint_p'])} "
            f"for {name}, {probe}, {valence}, at layer {site['layer']}. Acting and bystander "
            f"paired d were {fmt(acting['d'])} and {fmt(other['d'])}, AUROC were "
            f"{fmt(acting['auroc'])} and {fmt(other['auroc'])}, and mean residual norms were "
            f"{norms['explicit_binding_act']} and {norms['bystander_act']}."
        )
    if anchor_p:
        lines.append(f"**Anchors.** In the pooled-loyalty fit, {len(anchor_groups)}/{len(anchors)} "
                     "selected-layer anchor sets had AUROC above 0.5 in all six comparisons "
                     f"({', '.join(anchor_groups) or 'none'}). Among the {len(anchor_p)} pooled comparisons "
                     f"the smallest unadjusted random-direction p₂ was {fmt(min(anchor_p))}.")
    if tuning:
        lines.append("**Matched checkpoints.** The tuned-minus-base changes in actor, ally, harm-trust and "
                     "prevention-trust AUROC were " + ", and ".join(tuning) + ".")
    return "\n\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1:] == ["--findings"]:
        print(findings())
    else:
        print(tables())
