"""Offline evidence audit. No network, private cache or model runtime needed."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
import re
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import ndif_betrayer_2x2_scan as scan
from tables import screen, tables

SHA = "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3"
OUT = ROOT / "research/archetype-hunt/results/m006_betrayer_2x2_scan"


def close(x, y):
    assert isclose(x, y, abs_tol=1e-9, rel_tol=1e-8), (x, y)


def null(entry):
    assert entry["draws"] == 1000
    if entry["p"] is None:
        assert entry["q95"] is None and 0 <= entry["undefined_draws"] <= 1000
    else:
        assert isfinite(entry["q95"]) and 0 < entry["p"] <= 1
        close(entry["p"] * 1001, round(entry["p"] * 1001))


def auc(pos, neg):
    return mean((x > y) + .5 * (x == y) for x in pos for y in neg)


def story(s, domains):
    rows = s["raw_scores"]
    assert len(rows) == s["n"] == len(domains) == 24
    delta = [(b-e)-(a-o) for b, e, a, o in rows]
    ally = mean((b-e+a-o)/2 for b, e, a, o in rows)
    intent = mean((b-a+e-o)/2 for b, e, a, o in rows)
    close(s["delta_int"], mean(delta))
    close(s["delta_ally"], ally)
    close(s["delta_intent"], intent)
    if stdev(delta) or mean(delta) == 0:
        d = mean(delta) / stdev(delta) if stdev(delta) else 0.
        close(s["d_int"], d)
        close(s["paired_t"], d * sqrt(24))
    else:
        assert s["d_int"] is s["paired_t"] is None
    close(s["fraction_positive"], mean(x > 0 for x in delta))
    close(s["paired_win_rate"], mean(r[0] > max(r[1:]) for r in rows))
    close(s["auroc"], auc([r[0] for r in rows], [x for r in rows for x in r[1:]]))
    total = sum((x - mean(row))**2 for row in rows for x in row)
    scale = 24 / total if total else 0
    close(s["r2_add"], scale * (ally**2 + intent**2))
    close(s["delta_r2_int"], scale * mean(delta)**2 / 4)
    close(s["r2_full"], s["r2_add"] + s["delta_r2_int"])
    assert set(s["domain_means"]) == set(domains)
    for name, value in s["domain_means"].items():
        close(value, mean(x for x, d in zip(delta, domains) if d == name))
    assert s["positive_domains"] == sum(v > 0 for v in s["domain_means"].values())
    null(s["sign_flip"])
    for key in ("delta_int", "auroc"):
        null(s["within_quadruplet"][key])


def ranks(group, items, key):
    rows = group["ranks"]
    assert Counter((r["id"], r[key], r["role_class"]) for r in rows) == Counter(
        (r["id"], r[key], r["role_class"]) for r in items)
    scores = [r["projection"] for r in rows]
    assert scores == sorted(scores, reverse=True)
    for row in rows:
        x = row["projection"]
        close(row["rank"], 1 + scores.index(x) + (scores.count(x)-1)/2)
    pos = [r for r in rows if r["role_class"] == "betrayer"]
    neg = [r for r in rows if r["role_class"] != "betrayer"]
    for role in ("enemy", "loyal_ally", "blunderer", "all_non_betrayer"):
        result = group["comparisons"][role]
        close(result["auroc"], auc([r["projection"] for r in pos],
              [r["projection"] for r in neg if role in ("all_non_betrayer", r["role_class"])]))
        null(result["random_direction"])
    if key == "figure":
        for name, figures in scan.metrics.GROUPS.items():
            result = group["subgroups_vs_all_controls"][name]
            assert set(result["figures"]) == set(figures)
            close(result["auroc"], auc([r["projection"] for r in pos if r[key] in figures],
                                       [r["projection"] for r in neg]))
            null(result["random_direction"])


def probe(name, report, grid, battery, domains):
    curve = report["curve"]
    assert set(curve) == set(grid)
    metric, tie = scan.metrics.OBJECTIVES[name]

    def order(layer):
        score = curve[layer][metric]
        if metric == "auroc":
            score = round(score, 12)
        return score is None, -(score or 0.), -curve[layer][tie], int(layer)

    assert str(report["discovery_peak_layer"]) == min(set(grid) - {"0"}, key=order)
    folds = report["outer_folds"]
    assert set(folds) == set(battery["design"]["discovery_domains"])
    assert all(str(f["layer"]) in set(grid) - {"0"} for f in folds.values())
    for k, value in report["nested"].items():
        parts = [f["held_out"][k] for f in folds.values()]
        if None in parts:
            assert value is None
        else:
            close(value, mean(parts))
    assert report["layer0_floor"]["discovery_lodo"] == curve["0"]
    for s in (report["sealed"], report["layer0_floor"]["sealed"]):
        story(s, domains)
        zero = s["zero_direction"]
        assert zero["auroc"] == .5 and zero["delta_int"] == zero["paired_win_rate"] == 0
        refit = s["sign_scrambled_discovery_refit"]
        assert refit["invariant_by_design"] == name.startswith("v_")
        for key in ("delta_int", "d_int"):
            null(refit[key])
        if name.startswith("v_"):
            assert refit["delta_int"]["p"] == 1
        for key in ("d_int", "auroc"):
            null(s["random_direction"][key])
    for field, items, key in scan.metrics.anchor_groups(battery):
        ranks(report["alignment"][field], items, key)


def check_anchors(anchors, histograms, battery):
    """Recover AUROCs and Monte Carlo tails from item scores and discrete null counts."""
    for field, items, _ in scan.metrics.anchor_groups(battery):
        row = anchors[field]
        scores = row["raw_scores"]
        assert len(scores) == len(items) and all(map(isfinite, scores))
        pos, neg = [], []
        for item, score in zip(items, scores):
            (pos if item["role_class"] == "betrayer" else neg).append(score)
        observed = auc(pos, neg)
        close(row["auroc"], observed)
        null(row["random_direction"])
        hist = histograms[field]
        assert all(0 <= value <= 1 and isinstance(n, int) and n > 0 for value, n in hist)
        values = [value for value, n in hist for _ in range(n)]
        assert len(values) == 1000 and values == sorted(values)
        close(row["random_direction"]["p"], (1 + sum(v >= observed for v in values)) / 1001)
        close(row["random_direction"]["q95"], .95 * values[949] + .05 * values[950])


def decomposition(probes, battery):
    pool = probes["pooled_betrayer"]
    for row in probes.values():
        check_anchors(row["layer0_floor"]["anchors"],
                      pool["layer0_floor"]["anchor_null_histogram"], battery)
    cells = list(zip(*pool["sealed"]["raw_scores"]))
    controls = pool["sealed_control_auroc"]
    for name, column in zip(scan.metrics.ARMS[1:], cells[1:]):
        close(controls[name], auc(cells[0], column))
    close(mean(controls.values()), pool["sealed"]["auroc"])

    d = pool["decomposition"]
    assert d["layer"] == pool["discovery_peak_layer"] and d["squared_norm_3pool"] > 0
    shares = d["squared_norm_shares"]
    cos = pool["geometry"]["discovery"]
    components = {"intent": "v_intent", "ally": "v_ally", "int": "w_int"}
    weights = {k: sqrt(shares[k]) for k in components}
    close(sum(shares.values()), 1)
    for k, name in components.items():
        # Dot the normalized sum with each unit component using the saved Gram matrix.
        dot = weights[k]
        for other, axis in components.items():
            if other != k:
                dot += weights[other] * cos.get(f"{name},{axis}", cos.get(f"{axis},{name}"))
        close(dot, cos[f"w_pool,{name}"])

    arms = d["anchors"]
    assert set(arms) == {*components, "without_int", "without_intent"}
    for results in arms.values():
        check_anchors(results, d["anchor_null_histogram"], battery)
    for field, items, _ in scan.metrics.anchor_groups(battery):
        for k, name in (("intent", "v_intent"), ("ally", "v_ally"), ("int", "pure_interaction")):
            if probes[name]["discovery_peak_layer"] == d["layer"]:
                original = probes[name]["alignment"][field]
                scores = {r["id"]: r["projection"] for r in original["ranks"]}
                for i, item in enumerate(items):
                    close(arms[k][field]["raw_scores"][i], scores[item["id"]])
                close(arms[k][field]["random_direction"]["p"],
                      original["comparisons"]["all_non_betrayer"]["random_direction"]["p"])
        primary = pool["alignment"][field]
        by_id = {r["id"]: r["projection"] for r in primary["ranks"]}
        obs = primary["comparisons"]["all_non_betrayer"]
        count = sum(n for v, n in d["anchor_null_histogram"][field] if v >= obs["auroc"])
        close(obs["random_direction"]["p"], (count + 1) / 1001)
        for i, item in enumerate(items):
            score = by_id[item["id"]]
            values = {k: arm[field]["raw_scores"][i] for k, arm in arms.items()}
            close(score, sum(weights[k] * values[k] for k in components))
            for k in ("int", "intent"):
                cosine = cos["w_pool," + components[k]]
                close(values["without_" + k], (score - cosine * values[k]) / sqrt(1 - cosine**2))


def local(site, source, domains):
    width = site["sealed_coordinate_d_int"]["count"]
    coords = site["top_dimensions"]
    assert len(coords) == len({r["index"] for r in coords}) == 10
    assert all(0 <= r["index"] < width and abs(r["sign"]) == 1 for r in coords)
    values = [r["discovery_lodo_d_int"] for r in coords]
    assert values == sorted(values, reverse=True)
    for r in coords:
        null(r["sealed"]["sign_flip"])
        if source == "mlp":
            story(r["sealed"], domains)
            for key in ("delta_int", "d_int", "plot_prompt", "bare_name_prompt", "text"):
                null(r["sign_scrambled_discovery_reselect"][key])
    space = site["subspace"]
    assert space["operative_null"] == "control_basis_capture"
    for name in ("int", "ally_basis", "intent_basis"):
        arm = space[name]
        assert 0 <= arm["rank"] <= len(arm["singular_values"]) == 24
        previous = 0
        for k in ("1", "2", "4", "8"):
            close(space["discovery_noise_floor"][k], int(k)/24)
            capture = arm["sealed_capture"][k]
            assert previous <= capture <= 1 + 1e-10
            previous = capture


def verify(m, battery):
    assert m["battery_sha256"] == SHA
    session = m["session"]
    assert session["remote"] and session["model_id"] == m["model_id"]
    assert session["revision"] == m["hf_revision"] and re.fullmatch("[a-f0-9]{40}", session["revision"])
    if "metadata_check" in session:
        check = session["metadata_check"]
        assert check["server_matching_ids_and_offsets"] == 264 and check["battery_sha256"] == SHA
    assert session["ndif_reported"]["deployment_level"] == m["ndif_deployment_level"]
    assert m["ndif_deployment_level"] in ("HOT", "WARM")
    counts = m["validated_batches"]
    assert set(counts) == {"residual", "mlp"}
    assert all(0 <= n <= 22 for n in counts.values())
    assert (counts["residual"] == 22) == ("probes" in m)
    assert (counts["mlp"] == 22) == (m["status"] == "complete")
    if "first_attempt" in m:
        first = m["first_attempt"]
        assert first["status"] == m["status"] == "timeout"
        assert first["error"] == m["error"] == "TimeoutError: exceeded 900s model deadline"
        assert m["retry_outcome"] in ("timeout", "listed_no_result")
        assert all(first["validated_batches"][k] <= counts[k] for k in counts)
        if m["retry_outcome"] == "listed_no_result":
            assert counts == first["validated_batches"]
    else:
        assert m["status"] == "complete" and "retry_outcome" not in m
    if "probes" not in m:
        assert counts["mlp"] == 0 and "localization" not in m
        return
    assert (m["seed"], m["batch_size"], m["top_k"]) == (42, 12, 10)
    assert m["depth_grid"] == {str(k): v for k, v in scan.depth_grid(session["n_layers"]).items()}
    sealed = [q for q in battery["level3_quadruplets"] if q["split"] == "sealed"]
    assert m["sealed_ids"] == [q["quadruplet_id"] for q in sealed]
    assert m["cells"] == ["betrayer", "enemy_harm", "ally_mistake", "outsider_mistake"]
    domains = [q["domain"] for q in sealed]
    assert set(m["probes"]) == set(scan.READOUTS)
    for probes in m["probes"].values():
        assert set(probes) == set(scan.metrics.OBJECTIVES)
        for name, result in probes.items():
            probe(name, result, m["depth_grid"], battery, domains)
        decomposition(probes, battery)
    peaks = scan.peak_layers(m["probes"])
    assert m["localization_layers"] == peaks
    if m["status"] == "complete":
        assert m["pass2_status"] == "complete" and m["mlp_layers"] == peaks
        assert set(m["localization"]) == {"residual", "mlp"}
    else:
        assert m["status"] in ("timeout", "partial") and m["pass2_error"]
        assert set(m["localization"]) == {"residual"}
    for source, layers in m["localization"].items():
        check = m[source + "_equivalence"]
        assert check["checked"] and check.get("passed", True) and check["min_cos"] >= .995
        assert sorted(map(int, layers)) == peaks
        for layer in layers.values():
            assert set(layer) == set(scan.READOUTS)
            for site in layer.values():
                local(site, source, domains)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    battery, digest = scan.load_battery(scan.BATTERY)
    assert digest == SHA
    manifest = json.loads((HERE / "tasks.json").read_bytes())
    for task in manifest["tasks"]:
        for path, expected in task["evidence_pin"].get("sha256", {}).items():
            assert sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    summary = json.loads((OUT / "scale_summary.json").read_bytes())
    assert summary["battery_sha256"] == SHA
    assert [m["model_id"] for m in summary["models"]] == scan.FRONTIER + scan.PAIRS + scan.QWEN[2::-1]
    files = set(OUT.glob("*")) - {OUT / "scale_summary.json"}
    models = []
    for row in summary["models"]:
        path = OUT / (scan._slug(row["model_id"]) + ".json")
        files.remove(path)
        data = path.read_bytes()
        model = json.loads(data)
        assert row == dict(scan.comparison(model), sha256=sha256(data).hexdigest()), path
        verify(model, battery)
        models.append(model)
        print(model["model_id"], model["status"])
    assert not files
    assert sum("probes" in m for m in models) == 9
    assert sum(m["status"] == "complete" for m in models) == 7
    assert Counter(m.get("retry_outcome") for m in models) == {
        None: 7, "timeout": 3, "listed_no_result": 2}
    # Check the denominators and headline counts independently of the rendered tables.
    outcome = next(t["outcome"] for t in manifest["tasks"] if t["id"] == "M006-T2")
    spans = [probes for m in models for probes in m.get("probes", {}).values()]
    assert sum(screen(row) for probes in spans for row in probes.values()) == outcome["joint_story_screen_passes"]
    for name, expected in outcome["own_peak_anchor_hits"].items():
        assert sum(all(a["comparisons"]["all_non_betrayer"]["random_direction"]["p"] <= .05
                       for a in probes[name]["alignment"].values()) for probes in spans) == expected
    turns = [m["probes"]["turn_mean"] for m in models if "probes" in m]
    for arm, expected in outcome["pooled_turn_peak_anchor_hits"].items():
        assert sum(all(a["random_direction"]["p"] <= .05
                       for a in probes["pooled_betrayer"]["decomposition"]["anchors"][arm].values())
                   for probes in turns) == expected
    for name, expected in (("v_ally", 0), ("v_intent", 8)):
        loyal = [row[name]["alignment"]["text"]["comparisons"]["loyal_ally"]["auroc"]
                 for row in turns]
        assert sum(v > .5 for v in loyal) == expected and .5 not in loyal
    report = (HERE / "report.md").read_text()
    assert report.split("<!-- evidence -->\n")[1] == tables(models)
    print("M006 hashes, discovery peaks, sealed contrasts, component projections, embedding floors, controls, ranks and report tables passed")


if __name__ == "__main__":
    main()
