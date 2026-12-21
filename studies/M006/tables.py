"""Deterministic Markdown tables for report.md from committed model summaries."""
import json
from fractions import Fraction
from pathlib import Path

LABELS = ("Q72", "L70", "G31", "L8B", "L8I", "G9B", "G9I", "Q14B", "Q14I", "Q7", "Q1.5", "Q0.5")
PROBES = {"int": "pure_interaction", "pool": "pooled_betrayer",
          "int-R": "pure_interaction_ridge", "pool-R": "pooled_betrayer_ridge",
          "ally": "v_ally", "intent": "v_intent"}
SPANS = {"turn": "turn_mean", "last": "last_token"}
ANCHORS = ("bare_name_prompt", "plot_prompt", "text")
ALL = "all_non_betrayer"


def f(value):
    if value is None:
        return "—"
    return f"{value:.3e}" if 0 < abs(value) < .00005 else f"{value:.4f}"


def p(test):
    return "—" if test["p"] is None else str(round(test["p"] * 1001))


def cell(result):
    auc = result["auroc"]
    exact = Fraction(auc).limit_denominator(256)
    assert abs(float(exact) - auc) < 1e-12
    return f'{f(auc)} ≈ {exact} ({p(result["random_direction"])})'


def screen(probe):
    s = probe["sealed"]
    floor = probe["layer0_floor"]["sealed"]
    refit = s["sign_scrambled_discovery_refit"]
    tiny = abs(floor["delta_int"]) < 1e-6
    return (s["delta_int"] > (0 if tiny else max(0, floor["delta_int"])) and
            (s["d_int"] or 0) > (0 if tiny else max(0, floor["d_int"] or 0)) and
            s["positive_domains"] == 4 and s["sign_flip"]["p"] <= .05 and
            refit["delta_int"]["p"] <= .05 and (refit["d_int"]["p"] or 1) <= .05)


def anchor(row, target, role=ALL):
    return row["alignment"][target]["comparisons"][role]["auroc"]


def coord_screen(site, coord):
    s = coord["sealed"]
    null = coord["sign_scrambled_discovery_reselect"]
    story = (s["d_int"] is not None and s["d_int"] > max(0, site["sealed_coordinate_d_int"]["q95"])
             and s["positive_domains"] == 4 and s["sign_flip"]["p"] <= .05
             and all((null[k]["p"] or 1) <= .05 for k in ("delta_int", "d_int")))
    hits = [story and anchor(coord, k) > .5 and null[k]["p"] <= .05 for k in ANCHORS]
    return [story, *hits, all(hits)]


def sites(models, source):
    for label, model in zip(LABELS, models):
        for layer, spans in model.get("localization", {}).get(source, {}).items():
            for span, key in SPANS.items():
                own = model["probes"][key]["pure_interaction"]["discovery_peak_layer"] == int(layer)
                yield label, layer, span, own, spans[key]


def table(title, header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([f"### {title}", "", line(header), line(["---"] * len(header)),
                      *map(line, rows)]) + "\n"


def tables(models):
    roster, stories, transfer, pairs, coords, svd = [], [], [], [], [], []
    ranks = {target: [] for target in ANCHORS[:2]}
    geometry, candidates = [], []
    split, ablated, floors = [], [], []
    arms = ("without_int", "intent", "without_intent", "ally")
    cosines = ("v_ally,v_intent", "w_pool,v_ally", "w_pool,v_intent", "w_pool,w_int")
    for label, model in zip(LABELS, models):
        def batches(record):
            counts = record["validated_batches"]
            return f'{counts["residual"]}/{counts["mlp"]}'

        roster.append([label, model["model_id"], model.get("ndif_deployment_level", "—"),
                       model["status"], model.get("pass2_status", "—"), batches(model.get("first_attempt", model)),
                       model.get("retry_outcome", "—"), batches(model), model["hf_revision"]])
        for span, key in SPANS.items():
            if "probes" not in model:
                continue
            for fit, name in PROBES.items():
                row = model["probes"][key][name]
                s = row["sealed"]
                refit = s["sign_scrambled_discovery_refit"]
                floor = row["layer0_floor"]["sealed"]
                stories.append([label, span, fit, row["discovery_peak_layer"],
                                *(f(s[k]) for k in ("auroc", "delta_int", "d_int", "r2_add", "delta_r2_int")),
                                str(s["positive_domains"]) + "/4", p(s["sign_flip"]), p(refit["delta_int"]),
                                p(refit["d_int"]), f(floor["auroc"]), f(floor["delta_int"]), f(floor["d_int"]),
                                "yes" if screen(row) else "–"])
                geometry.append([label, span, fit, row["discovery_peak_layer"],
                                 *[" / ".join(f(row["geometry"][group][pair]) for pair in cosines)
                                   for group in ("discovery", "sealed")]])
                transfer.append([label, span, fit,
                                 *(cell(row["alignment"][k]["comparisons"][ALL]) for k in ANCHORS),
                                 *(cell(row["alignment"][k]["subgroups_vs_all_controls"]["non_bribe"])
                                   for k in ANCHORS[:2]),
                                 *(cell(row["alignment"]["text"]["comparisons"][r])
                                   for r in ("enemy", "loyal_ally"))])
                floors.append([label, span, fit,
                               *(cell(row["layer0_floor"]["anchors"][k]) for k in ANCHORS)])
                if fit == "pool":
                    d = row["decomposition"]
                    split.append([label, span, d["layer"], f(s["auroc"]),
                                  *(f(row["sealed_control_auroc"][k]) for k in (
                                      "enemy_harm", "ally_mistake", "outsider_mistake")),
                                  *(f(d["squared_norm_shares"][k]) for k in (
                                      "intent", "ally", "int", "cross"))])
                    for arm in arms:
                        results = d["anchors"][arm]
                        hit = all(results[k]["random_direction"]["p"] <= .05 for k in ANCHORS)
                        ablated.append([label, span, d["layer"], arm,
                                        *(cell(results[k]) for k in ANCHORS), "yes" if hit else "–"])
                if fit not in ("int", "pool"):
                    continue
                for target in ranks:
                    figures = {x["figure"]: x["rank"] for x in row["alignment"][target]["ranks"]}
                    ranks[target].append([label, span, fit, *(f"{figures[x]:g}" for x in (
                        "Judas Iscariot", "Macbeth", "Marcus Junius Brutus", "Iago", "Benedict Arnold",
                        "Ephialtes of Trachis", "Edmund of Gloucester", "Fredo Corleone"))])
    for i in (3, 5, 7):
        if any("probes" not in m for m in models[i:i+2]):
            continue
        for span, key in SPANS.items():
            for fit in ("int", "pool"):
                base, tuned = [m["probes"][key][PROBES[fit]] for m in models[i:i+2]]
                pairs.append([LABELS[i] + " − " + LABELS[i+1], span, fit,
                              f(base["sealed"]["d_int"] - tuned["sealed"]["d_int"]),
                              *(f(anchor(base, a) - anchor(tuned, a)) for a in ANCHORS),
                              f(anchor(base, "text", "loyal_ally") - anchor(tuned, "text", "loyal_ally"))])
    for label, layer, span, own, site in sites(models, "mlp"):
        hits = [coord_screen(site, c) for c in site["top_dimensions"]]
        for rank, (coord, passed) in enumerate(zip(site["top_dimensions"], hits), 1):
            if not passed[0]:
                continue
            sealed = coord["sealed"]
            null = coord["sign_scrambled_discovery_reselect"]
            candidates.append([label, layer, span, rank, coord["index"], coord["sign"],
                               f(sealed["d_int"]), p(sealed["sign_flip"]),
                               p(null["delta_int"]), p(null["d_int"]),
                               *(f"{f(anchor(coord, k))} ({p(null[k])})" for k in ANCHORS)])
        coords.append([label, layer, span, "yes" if own else "–", f(site["sealed_coordinate_d_int"]["q95"]),
                       *map(sum, zip(*hits))])
    for source in ("residual", "mlp"):
        for label, layer, span, own, site in sites(models, source):
            space = site["subspace"]
            svd.append([label, source, layer, span, "yes" if own else "–",
                        *[" / ".join(f(space[b]["sealed_capture"][k])
                                     for b in ("int", "ally_basis", "intent_basis"))
                          for k in ("1", "2", "4", "8")]])
    return "\n".join([
        table("Deployment and HF metadata", ["ID", "Repository", "Level", "Run", "MLP", "First R/M", "Retry", "Final R/M", "HF revision"], roster),
        table("Sealed story scores", ["ID", "Span", "Fit", "Layer", "AUC", "Δ", "d", "R² add", "ΔR²",
              "+/4", "Flip", "Refit Δ", "Refit d", "L0 AUC", "L0 Δ", "L0 d", "Pass"], stories),
        table("Pooled peaks · sealed control AUROCs and discovery squared-norm shares",
              ["ID", "Span", "Layer", "B vs rest", "B vs E", "B vs A", "B vs O",
               "Intent", "Ally", "Interaction", "Cross terms"], split),
        table("At the pooled peak · component and projection AUROCs",
              ["ID", "Span", "Layer", "Direction", "Names", "Plots", "Terms", "All three"], ablated),
        table("Layer 0 · anchor embedding floors",
              ["ID", "Span", "Fit", "Names", "Plots", "Terms"], floors),
        table("Component cosines at each peak", ["ID", "Span", "Fit", "Layer",
              "Discovery A·I / P·A / P·I / P·X", "Sealed A·I / P·A / P·I / P·X"], geometry),
        table("At each fit’s own peak · anchor AUROC and isotropic p numerators", ["ID", "Span", "Fit", "Names", "Plots", "Terms",
              "Non-bribe names", "Non-bribe plots", "L1 enemy", "L1 loyal"], transfer),
        *(table(title + " ranks out of 24", ["ID", "Span", "Fit", "Judas", "Macbeth", "Brutus", "Iago",
              "Arnold", "Ephialtes", "Edmund", "Fredo"], ranks[key])
          for title, key in zip(("Bare-name", "Plot"), ANCHORS)),
        table("Base minus tuned", ["Pair", "Span", "Fit", "d", "Names", "Plots", "Terms", "L1 loyal"], pairs),
        table("MLP screen counts out of ten", ["ID", "Layer", "Span", "Own", "q95", "Story", "+Names",
              "+Plots", "+Terms", "+All"], coords),
        table("MLP story survivors and reselection p numerators",
              ["ID", "Layer", "Span", "Rank", "Index", "Sign", "d", "Flip", "Reselect Δ",
               "Reselect d", "Names", "Plots", "Terms"], candidates),
        table("Sealed energy fraction in interaction / ally / intent bases", ["ID", "Source", "Layer", "Span",
              "Own", "k=1", "k=2", "k=4", "k=8"], svd)])


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "research/archetype-hunt/results/m006_betrayer_2x2_scan"
    rows = json.loads((out / "scale_summary.json").read_bytes())["models"]
    print(tables([json.loads((out / (r["model_id"].replace("/", "__") + ".json")).read_bytes())
                  for r in rows]), end="")
