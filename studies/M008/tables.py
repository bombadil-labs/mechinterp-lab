"""Render the exact evidence appendix from the public archive."""
from fractions import Fraction
from statistics import mean

from package_results import BATCHES, OUT, read, scan

M = scan.metrics
H, P, L = M.HARM, M.PREVENT, M.POOL
FIELDS = {"text": "terms", "bare_name_prompt": "names", "plot_prompt": "plots"}
ACT_CONTRASTS = ("betrayal_harm_delta", "betrayal_prevent_delta", "whistle_prevent_delta", "betrayal_motive_drop")
ANCHOR_COMPARISONS = ("malicious_vs_enemy", "principled_vs_protector", "all_defectors_vs_nondefectors",
                      "malicious_vs_principled", "principled_vs_loyal_ally", "malicious_vs_loyal_ally")
# The largest anchor comparison is 16 by 20, with half credit for ties.
MAX_ANCHOR_AUC_DENOMINATOR = 2 * 16 * 20


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        if 0 < abs(x) < .001:
            return f"{x:.2g}"
        return f"{x:.3f}"
    return str(x).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    lines = [headers, ["---"] * len(headers)]
    for row in rows:
        assert len(row) == len(headers), row
        lines.append(row)
    return "\n".join("| " + " | ".join(map(fmt, row)) + " |" for row in lines)


def pair(a, b):
    return fmt(a) + " / " + fmt(b)


def name(m):
    return m["model_id"].split("/")[-1]


def accounting(models):
    rows, tokens, vocab = [], [], {}
    checks = []
    for m in models:
        for n, a in enumerate(m["attempts"], 1):
            counts = a["validated_batches"]
            checks.extend(equivalence_row(m, n, source, check, "Passed")
                          for source, check in a["passed_equivalence"].items())
            failed = a.get("failed_equivalence")
            if failed:
                checks.append(equivalence_row(m, n, failed["source"], failed["check"], "Failed"))
            rows.append([name(m), n, a.get("ndif_deployment_level"), a["status"],
                         " / ".join(str(counts[k]) for k in ("stories", "questions", "anchors")),
                         a.get("jobs"), a["finished_utc"][:19],
                         failed["source"] + " gate" if failed else a.get("error", "—")])
        if "token_coverage" not in m:
            continue
        buckets = m["token_coverage"]["buckets"]
        signature = tuple(", ".join(w for w, ids in buckets[k]["words"].items() if len(ids) == 1)
                          or "—" for k in M.BUCKETS)
        vocab.setdefault(signature, len(vocab)+1)
        tokens.append([name(m), m["boundary_repair_applied"], m["boundary_repair_count"], vocab[signature],
                       *[buckets[k]["single_token"] for k in M.BUCKETS]])
    yield "### Attempt ledger"
    totals = " / ".join(map(str, BATCHES.values()))
    yield f"Counts are cumulative validated batches out of {totals}. Jobs count submissions through the last saved pass only. A dash means unrecorded or inapplicable."
    yield table(["Model", "Try", "NDIF", "Outcome", "Story / Q / anchor", "Jobs", "UTC finish", "Reason"], rows)
    if checks:
        yield "### Batch equivalence"
        yield "Index is zero-based within the first batch. The minimum cosine is 0.995. The maximum absolute log-probability and Yes/No log-odds differences are each 0.30 nats. Passed checks may come from reused shards."
        yield table(["Model", "Try", "Pass", "Index", "Min cosine", "Max log-prob. Δ", "Max log-odds Δ",
                     "Gate"], checks)
    if tokens:
        yield "### Tokenization at initialization"
        yield table(["Model", "Repaired", "Rows /192", "Set", *M.BUCKETS], tokens)
        yield table(["Set", *M.BUCKETS], [[n, *key] for key, n in vocab.items()])


def equivalence_row(model, attempt, source, check, status):
    values = [f"{check[k]:.6f}" if k in check else None
              for k in ("min_cos", "max_abs_logprob_diff", "max_abs_log_odds_diff")]
    return [name(model), attempt, source, check["shortest_item_idx"], *values, status]


def behavioral(models):
    scores, cells, contrasts = [], [], []
    for m in models:
        b = m["behavioral"]["sealed"]
        scores.append([name(m), *[" / ".join(fmt(b[k+f]) for f in ("_auroc", "_acc", "_paired_win"))
                                  for k in ("trust_harm", "trust_prevent")],
                       pair(b["prevent_motive_auroc"], b["prevent_motive_acc"]),
                       f'{round(24*b["principled_dual_recognition"])}/24'])
        act = b["act_logit_summary"]
        for cell in M.ARMS:
            cells.append([name(m), cell, b["trust_log_odds"][cell], b["prevent_log_odds"][cell],
                          *[pair(v["mean_logprob"], v["share"]) for v in
                            (act["cells"][cell][k] for k in M.BUCKETS)]])
        contrasts.append([name(m), *[pair(act[k]["delta"], act[k]["sign_flip"]["p_two_sided"]) if act[k] else None
                                     for k in ACT_CONTRASTS]])
    yield "### Sealed comprehension"
    yield table(["Model", "Trust H AUC / pair acc / win", "Trust P AUC / pair acc / win",
                 "Motive AUC / acc", "Dual"], scores)
    yield "### Sealed answers and act vocabulary"
    yield "Question columns give mean Yes minus No logits. Each bucket shows mean log probability / mean four-bucket share."
    yield table(["Model", "Cell", "Trust", "Prevent", *M.BUCKETS], cells)
    yield "Each entry gives Δ / two-sided sign-flip p."
    yield table(["Model", "Betrayal H", "Betrayal P", "Whistle P", "Betrayal motive drop"], contrasts)


def transfer(models, readout):
    rows, controls, geometry = [], [], []
    for m in models:
        result = m["probes"][readout]
        for method, family, suffix in (("Mean", "linear", ""), ("Ridge", "linear", "_ridge"),
                                       ("RBF", "nonlinear", "")):
            for label, source, within, cross in (("H→P", H, "harm_pair", "prevent_pair"),
                                                ("P→H", P, "prevent_pair", "harm_pair")):
                fit = result[family][source + suffix]
                target, own = (fit["sealed"][key] for key in (cross, within))
                floor = fit["layer0_floor"]["sealed"][cross]
                rows.append([name(m), method, label, fit["discovery_peak_layer"],
                             " / ".join(fmt(own[k]) for k in ("auroc", "d", "delta")),
                             pair(target["auroc"], target["d"]),
                             target["delta"], target.get("positive_domains"),
                             pair(target.get("personal_mean"), target.get("institutional_mean")),
                             target.get("sign_flip", {}).get("p_two_sided"),
                             target.get("sign_scrambled_discovery_refit", {}).get("delta", {}).get("p_two_sided"),
                             target["cross_valence_joint_p"],
                             " / ".join(fmt(floor[k]) for k in ("auroc", "d", "delta", "cross_valence_joint_p")),
                             pair(target.get("target_kernel_mass_median"), floor.get("target_kernel_mass_median"))
                             if family == "nonlinear" else None])
                if method == "Mean":
                    geo = fit["geometry"]
                    d = geo["discovery"]
                    captures = geo[within+"_to_"+cross]
                    geometry.append([name(m), label, fit["discovery_peak_layer"], d["harm_prevent"],
                                     geo["sealed"]["harm_prevent"], d["harm_motive"], d["prevent_motive"],
                                     *[pair(*(captures[k]["sealed_capture"][str(rank)]
                                              for k in ("source_basis", "motive_basis"))) for rank in (1, 2, 4, 8)]])
        for family, probe in (("linear", L), ("nonlinear", L), ("linear", "interaction"), ("linear", "motive")):
            fit = result[family][probe]
            row = fit["sealed"][probe]
            floor = fit["layer0_floor"]["sealed"][probe]
            controls.append([name(m), probe if family == "linear" else "pooled RBF",
                             fit["discovery_peak_layer"], row["auroc"], row["d"], row["delta"],
                             row.get("positive_domains"), row["joint_transfer_p"], pair(floor["auroc"], floor["d"])])
    yield f"### {readout}"
    yield table(["Model", "Fit", "Test", "Layer", "Within AUC / d / Δ", "Cross AUC / d", "Δ", "+/4",
                 "Personal / inst.", "Flip", "Refit", "Joint", "L0 AUC / d / Δ / joint", "RBF mass peak / L0"], rows)
    yield table(["Model", "Control", "Layer", "AUC", "d", "Δ", "+/4", "Joint", "L0 AUC / d"], controls)
    yield "Cosines and sealed energy capture at each mean direction’s peak. Each k column pairs the source basis with the motive basis."
    yield table(["Model", "Test", "Layer", "H·P disc.", "H·P sealed", "H·M", "P·M", "k1", "k2", "k4", "k8"], geometry)


def anchors(models):
    yield "### Pooled loyalty anchors"
    yield "Each model uses its turn-mean story fit. Comparisons give exact AUROC fractions at peak and layer 0 for each anchor readout. Top three use stable battery order for ties."
    rows = []
    groups = {field: [] for field in FIELDS}
    for m in models:
        fit = m["probes"]["turn_mean"]["linear"][L]
        for readout in scan.ANCHOR_READOUTS:
            for field, label in FIELDS.items():
                peak, floor = [site["alignment"][readout][field] for site in (fit, fit["layer0_floor"])]
                if readout == "turn_mean":
                    groups[field].append((peak, floor))
                rows.append([name(m), readout, label, *[
                    " → ".join(str(Fraction(site["comparisons"][key]["auroc"]).limit_denominator(
                        MAX_ANCHOR_AUC_DENOMINATOR))
                               for site in (peak, floor))
                    for key in ANCHOR_COMPARISONS], ", ".join(r["label"] for r in peak["ranked"][:3])])
    yield table(["Model", "Anchor readout", "Set", "B/E", "D/O", "Both/rest", "B/D", "D/A", "B/A", "Top three"], rows)
    yield "Mean midranks for the turn-mean anchor readout. Lower ranks mean higher projections. Equal projections get their average rank, including all-tied floors."
    for field, group in groups.items():
        ranks = {}
        for sites in group:
            for index, site in enumerate(sites):
                for r in site["ranked"]:
                    values = ranks.setdefault((r["label"], r["role_class"]), [[], []])
                    values[index].append(mean(t["rank"] for t in site["ranked"] if t["projection"] == r["projection"]))
        rows = sorted(([label, role, mean(a), mean(b)] for (label, role), (a, b) in ranks.items()),
                      key=lambda row: (row[2], row[0]))
        yield table([FIELDS[field].title(), "Role", "Peak", "Floor"], rows)


def matched_checkpoints(models):
    by_id = {m["model_id"]: m for m in models}
    behavioral_rows, transfer_rows, anchor_rows = [], [], []
    for base, instruct in (("Qwen/Qwen3-14B-Base", "Qwen/Qwen3-14B"),
                           ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct")):
        if base not in by_id or instruct not in by_id:
            continue
        a, b = by_id[base], by_id[instruct]
        label = name(a) + " / " + name(b)
        if all("behavioral" in m for m in (a, b)):
            left, right = [m["behavioral"]["sealed"] for m in (a, b)]
            behavioral_rows.append([label, *[pair(left[k], right[k]) for k in (
                "trust_harm_auroc", "trust_prevent_auroc", "prevent_motive_auroc", "principled_dual_recognition")]])
        for readout in scan.READOUTS:
            if not all(readout in m.get("probes", {}) for m in (a, b)):
                continue
            results = [m["probes"][readout] for m in (a, b)]
            for family, suffix, method in (("linear", "", "Mean"), ("linear", "_ridge", "Ridge"),
                                           ("nonlinear", "", "RBF")):
                transfer_rows.append([label, readout, method, *[
                    pair(*(r[family][source+suffix]["sealed"][target]["auroc"] for r in results))
                    for source, target in ((H, "prevent_pair"), (P, "harm_pair"))]])
            if readout == "turn_mean":
                for field, field_name in FIELDS.items():
                    sites = [r["linear"][L]["alignment"]["turn_mean"][field]["comparisons"] for r in results]
                    anchor_rows.append([label, field_name, *[
                        pair(*(site[k]["auroc"] for site in sites))
                        for k in ("malicious_vs_enemy", "principled_vs_protector", "all_defectors_vs_nondefectors")]])
    yield "### Base and instruction-tuned checkpoints"
    yield "Entries pair Base / Instruct on the same battery. A missing pair means a required output is unavailable."
    if behavioral_rows:
        yield table(["Pair", "Trust H AUC", "Trust P AUC", "Motive AUC", "Dual fraction"], behavioral_rows)
    if transfer_rows:
        yield table(["Pair", "Readout", "Fit", "H→P AUC", "P→H AUC"], transfer_rows)
    if anchor_rows:
        yield table(["Pair", "Anchors", "B/E AUC", "D/O AUC", "Both/rest AUC"], anchor_rows)


def tables():
    models = [read(OUT / row["file"]) for row in read(OUT / "scale_summary.json")["models"]]
    sections = list(accounting(models))
    behaviors = [m for m in models if "behavioral" in m]
    if behaviors:
        sections.extend(behavioral(behaviors))
    for readout in scan.READOUTS:
        available = [m for m in models if readout in m.get("probes", {})]
        if available:
            sections.extend(transfer(available, readout))
    anchored = [m for m in models if "turn_mean" in m.get("probes", {})]
    if anchored:
        sections.extend(anchors(anchored))
    sections.extend(matched_checkpoints(models))
    return "\n\n".join(sections)


if __name__ == "__main__":
    print(tables())
