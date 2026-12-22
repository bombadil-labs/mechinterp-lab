"""Render the exact evidence appendix from the public archive."""
from statistics import mean

from package_results import OUT, read, scan

M = scan.metrics
H, P, L = M.HARM, M.PREVENT, M.POOL
FIELDS = {"text": "terms", "bare_name_prompt": "names", "plot_prompt": "plots"}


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
            check = a.get("failed_story_check")
            if check:
                checks.append([name(m), n, check["shortest_item_idx"], f'{check["min_cos"]:.6f}',
                               f'{check["max_abs_logprob_diff"]:.6f}',
                               "Both" if check["min_cos"] < .995 else "Log probability"])
            rows.append([name(m), n, a.get("ndif_deployment_level"), a["status"],
                         " / ".join(str(counts[k]) for k in ("stories", "questions", "anchors")),
                         a.get("jobs"), a["finished_utc"][:19], "Story gate" if check else a.get("error", "—")])
        if "token_coverage" not in m:
            continue
        buckets = m["token_coverage"]["buckets"]
        signature = tuple(", ".join(w for w, ids in buckets[k]["words"].items() if len(ids) == 1)
                          or "—" for k in M.BUCKETS)
        vocab.setdefault(signature, len(vocab)+1)
        tokens.append([name(m), m["boundary_repair_applied"], m["boundary_repair_count"], vocab[signature],
                       *[buckets[k]["single_token"] for k in M.BUCKETS]])
    yield "### Attempt ledger"
    yield "Counts are cumulative validated batches out of 12 / 16 / 7. Jobs count submissions through the last saved pass only. A dash means unrecorded or inapplicable."
    yield table(["Model", "Try", "NDIF", "Outcome", "Story / Q / anchor", "Jobs", "UTC finish", "Reason"], rows)
    if checks:
        yield "### Failed story checks"
        yield "Index is zero-based within the first batch. Limits are cosine ≥ 0.995 and maximum absolute log-probability difference ≤ 0.05 nats."
        yield table(["Model", "Try", "Index", "Min cosine", "Max difference", "Outside limit"], checks)
    if tokens:
        yield "### Tokenization at initialization"
        yield table(["Model", "Repaired", "Rows /192", "Set", *M.BUCKETS], tokens)
        yield table(["Set", *M.BUCKETS], [[n, *key] for key, n in vocab.items()])


def behavioral(models):
    scores, cells, contrasts = [], [], []
    for m in models:
        b = m["behavioral"]["sealed"]
        scores.append([name(m), *[pair(b[k+"_auroc"], b[k+"_acc"])
                                  for k in ("trust_harm", "trust_prevent", "prevent_motive")],
                       f'{round(24*b["principled_dual_recognition"])}/24'])
        act = b["act_logit_summary"]
        for cell in M.ARMS:
            cells.append([name(m), cell, b["trust_log_odds"][cell], b["prevent_log_odds"][cell],
                          *[pair(v["mean_logprob"], v["share"]) for v in
                            (act["cells"][cell][k] for k in M.BUCKETS)]])
        contrasts.append([name(m), *[pair(v["delta"], v["sign_flip"]["p_two_sided"]) if v else None
                                     for k, v in act.items() if k != "cells"]])
    yield "### Sealed comprehension"
    yield table(["Model", "Trust H AUC / acc", "Trust P AUC / acc", "Motive AUC / acc", "Dual"], scores)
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
                             pair(own["auroc"], own["d"]), pair(target["auroc"], target["d"]),
                             target["delta"], target.get("positive_domains"),
                             pair(target.get("personal_mean"), target.get("institutional_mean")),
                             target.get("sign_flip", {}).get("p_two_sided"),
                             target.get("sign_scrambled_discovery_refit", {}).get("delta", {}).get("p_two_sided"),
                             target["cross_valence_joint_p"], pair(floor["auroc"], floor["d"]),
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
    yield table(["Model", "Fit", "Test", "Layer", "Within AUC / d", "Cross AUC / d", "Δ", "+/4",
                 "Personal / inst.", "Flip", "Refit", "Joint", "L0 AUC / d", "RBF mass peak / L0"], rows)
    yield table(["Model", "Control", "Layer", "AUC", "d", "Δ", "+/4", "Joint", "L0 AUC / d"], controls)
    yield "Cosines and sealed energy capture at each mean direction’s peak. Each k column pairs the source basis with the motive basis."
    yield table(["Model", "Test", "Layer", "H·P disc.", "H·P sealed", "H·M", "P·M", "k1", "k2", "k4", "k8"], geometry)


def anchors(models):
    yield "### Pooled loyalty anchors"
    yield "Turn-mean story fit and mean anchor readout. Comparisons show AUROC at peak / embedding floor. Top three use stable battery order for ties."
    rows = []
    groups = {field: [] for field in FIELDS}
    for m in models:
        fit = m["probes"]["turn_mean"]["linear"][L]
        for field, label in FIELDS.items():
            peak, floor = [site["alignment"]["turn_mean"][field] for site in (fit, fit["layer0_floor"])]
            groups[field].append((peak, floor))
            rows.append([name(m), label, *[pair(peak["comparisons"][key]["auroc"], floor["comparisons"][key]["auroc"])
                                          for key in ("malicious_vs_enemy", "principled_vs_protector",
                                                      "all_defectors_vs_nondefectors", "malicious_vs_principled",
                                                      "principled_vs_loyal_ally", "malicious_vs_loyal_ally")],
                         ", ".join(r["label"] for r in peak["ranked"][:3])])
    yield table(["Model", "Set", "B/E", "D/O", "Both/rest", "B/D", "D/A", "B/A", "Top three"], rows)
    yield "Mean midranks across complete models, lower projects higher. Equal projections receive their average rank here, including all-tied floors."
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


def tables():
    models = [read(OUT / row["file"]) for row in read(OUT / "scale_summary.json")["models"]]
    sections = list(accounting(models))
    complete = [m for m in models if m["status"] == "complete"]
    if complete:
        sections.extend(behavioral(complete))
        for readout in scan.READOUTS:
            sections.extend(transfer(complete, readout))
        sections.extend(anchors(complete))
    return "\n\n".join(sections)


if __name__ == "__main__":
    print(tables())
