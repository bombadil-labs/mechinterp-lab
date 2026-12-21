"""Offline packaging after the last serial attempt. Requires the ignored scan caches."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import ndif_betrayer_2x2_scan as scan
from scripts.archetype_hunt import betrayer_2x2_metrics as metrics

CACHE = scan.CACHE
OUT = ROOT / "research/archetype-hunt/results/m006_betrayer_2x2_scan"
MODELS = scan.FRONTIER + scan.PAIRS + scan.QWEN[2::-1]


def reselect(delta, domains, signs):
    """Repeat discovery-only LODO ranking for each draw. Six rows give 64 signs per fold."""
    folds = []
    for domain in np.unique(domains):
        held = domains == domain
        patterns, indices = np.unique(signs[:, held], axis=0, return_inverse=True)
        ds = np.array([metrics._paired_d(delta[held] * p[:, None]) for p in patterns])
        folds.append((ds, indices, ~held))

    for start in range(0, len(signs), 32):
        block = signs[start:start+32]
        sums = block @ delta
        lodo = np.mean([np.where(block[:, train] @ delta[train] >= 0, 1., -1.)
                        * ds[idx[start:start+32]] for ds, idx, train in folds], axis=0)
        order = np.lexsort((-abs(sums), -lodo), axis=1)[:, :10]
        for row, ids in enumerate(order):
            yield ids, np.where(sums[row, ids] >= 0, 1., -1.), lodo[row, ids]


def neuron_null(site, states, battery):
    train, domains, test, _, anchors = metrics.split_rows(states.astype(float), battery)
    delta = metrics.contrasts(train)["int"]
    rng = np.random.default_rng(42)
    signs = rng.choice([-1., 1.], (1000, len(train)))
    selected = list(reselect(delta, domains, np.vstack((np.ones(len(train)), signs))))
    ids, polarity, lodo = map(np.stack, zip(*selected))
    scores = test[:, :, ids] * polarity
    effects = metrics.contrasts(scores)["int"]
    draws = {"d_int": metrics._paired_d(effects), "delta_int": effects.mean(0)}
    for field, (x, items, _) in anchors.items():
        pos = np.array([r["role_class"] == "betrayer" for r in items])
        values = x[:, ids] * polarity
        draws[field] = metrics.auroc(values[pos], values[~pos])
    for rank, neuron in enumerate(site["top_dimensions"]):
        assert (neuron["index"], neuron["sign"]) == (ids[0, rank], polarity[0, rank])
        np.testing.assert_allclose(lodo[0, rank], neuron["discovery_lodo_d_int"])
        neuron["sealed"]["raw_scores"] = scores[:, :, 0, rank].tolist()
        null = {}
        for key, values in draws.items():
            observed = (neuron["sealed"][key] if key in ("delta_int", "d_int") else
                        neuron["alignment"][key]["comparisons"]["all_non_betrayer"]["auroc"])
            np.testing.assert_allclose(values[0, rank], observed)
            null[key] = metrics._d_null(values[1:, rank], observed)
        neuron["sign_scrambled_discovery_reselect"] = null


def provenance(model):
    """Recover client metadata lost on a pre-pass-one wall timeout."""
    slug = scan._slug(model["model_id"])
    manifests = list((CACHE / "shards" / slug).glob("*/manifest.json"))
    assert len(manifests) == 1
    if "probes" not in model:
        manifest = json.loads(manifests[0].read_bytes())
        assert manifest["battery_sha256"] == model["battery_sha256"]
        assert manifest["model_id"] == model["model_id"]
        for field in ("hf_revision", "session", "ndif_deployment_level", "checkpoint_id"):
            model.setdefault(field, manifest[field])
    assert model["checkpoint_id"] == manifests[0].parent.name
    model["validated_batches"] = {
        source: sum(len(list(p.parent.glob(source + "-*/*.npz"))) for p in manifests)
        for source in ("residual", "mlp")}
    first = ROOT / "cache/first-attempt"
    counts = first / (slug + ".counts")
    if counts.exists():
        original = json.loads((first / (slug + ".json")).read_bytes())
        assert original["model_id"] == model["model_id"]
        assert original["battery_sha256"] == model["battery_sha256"]
        assert original["status"] in ("partial", "timeout")
        model["first_attempt"] = {k: original[k] for k in (
            "status", "pass2_status", "error", "pass2_error") if k in original}
        model["first_attempt"]["validated_batches"] = json.loads(counts.read_bytes())
        # A retry list does not establish that the worker returned a second result.
        repo = model["model_id"]
        assert repo in (first.parent / "retry-ids").read_text().splitlines()
        log = (first.parent / "retry.log").read_text()
        outcome = f'{repo} {model["status"]} {model.get("error", "")}'
        if any(line.endswith(outcome) for line in log.splitlines()):
            model["retry_outcome"] = model["status"]
        else:
            assert model["first_attempt"]["validated_batches"] == model["validated_batches"]
            model["retry_outcome"] = "listed_no_result"


def anchor_nulls(probes, layers, width, anchors, seed):
    """Replay analyze_depth's RNG stream up to the pooled peak, including prior tests."""
    rng = np.random.default_rng(seed)
    peak = probes[metrics.POOL]["discovery_peak_layer"]
    for j, layer in enumerate(layers):
        selected = [k for k in metrics.OBJECTIVES if layer in (0, probes[k]["discovery_peak_layer"])]
        if not selected:
            continue
        random = metrics._unit(rng.standard_normal((width, metrics.DRAWS)))
        if layer in (0, peak):
            draws = {}
            for field, (x, items, _) in anchors.items():
                pos = np.array([r["role_class"] == "betrayer" for r in items])
                values = x[:, j] @ random
                draws[field] = metrics.auroc(values[pos], values[~pos])
            yield j, draws
            if layer == peak:
                return
        # Each non-component probe consumes discovery signs before its sealed nulls.
        for name in selected:
            row = probes[name]
            scores = np.asarray((row if layer else row["layer0_floor"])["sealed"]["raw_scores"])
            if not name.startswith("v_"):
                rng.choice([-1., 1.], size=(len(scores), metrics.DRAWS))
            metrics._nulls(scores, rng)


def anchor_scores(anchors, j, direction, draws):
    """Retain battery-order scores so the public verifier can reconstruct every AUROC."""
    result = {}
    for field, (x, items, _) in anchors.items():
        pos = np.array([r["role_class"] == "betrayer" for r in items])
        scores = x[:, j] @ direction
        auc = float(metrics.auroc(scores[pos], scores[~pos]))
        result[field] = dict(raw_scores=scores.tolist(), auroc=auc,
                             random_direction=metrics._null(draws[field], auc))
    return result


def decompose(probes, train, anchors, layers, seed):
    """Hold the discovery-selected pooled layer fixed throughout both projections."""
    pool = probes[metrics.POOL]
    for j, draws in anchor_nulls(probes, layers, train.shape[-1], anchors, seed):
        # A discrete AUROC histogram suffices to check all pointwise tail counts.
        histogram = {}
        for field, values in draws.items():
            bins, counts = np.unique(values, return_counts=True)
            histogram[field] = list(zip(bins.tolist(), counts.tolist()))
        x = train[:, :, j].astype(float)
        if layers[j] == 0:
            pool["layer0_floor"]["anchor_null_histogram"] = histogram
            for name, row in probes.items():
                w = metrics.fit_direction(x, name)
                row["layer0_floor"]["anchors"] = anchor_scores(anchors, j, w, draws)
            continue

        cells = np.asarray(pool["sealed"]["raw_scores"])
        pool["sealed_control_auroc"] = {
            arm: float(metrics.auroc(cells[:, 0], cells[:, i]))
            for i, arm in enumerate(metrics.ARMS) if i}
        effects = metrics.contrasts(x)
        parts = {k: effects[k].mean(0) * weight for k, weight in
                 (("intent", 2), ("ally", 2), ("int", 1))}
        total = 3 * (x[:, 0] - x[:, 1:].mean(1)).mean(0)
        np.testing.assert_allclose(sum(parts.values()), total, atol=1e-12)
        norm2 = float(total @ total)
        shares = {k: float(v @ v / norm2) for k, v in parts.items()}
        shares["cross"] = float(2 * sum(parts[a] @ parts[b] for a, b in
            (("intent", "ally"), ("intent", "int"), ("ally", "int"))) / norm2)
        w = metrics._unit(total)
        directions = {k: metrics._unit(v) for k, v in parts.items()}
        for k in ("int", "intent"):
            u = directions[k]
            directions["without_" + k] = metrics._unit(w - (w @ u) * u)
        pool["decomposition"] = dict(
            layer=layers[j], squared_norm_3pool=norm2, squared_norm_shares=shares,
            anchor_null_histogram=histogram,
            anchors={k: anchor_scores(anchors, j, v, draws) for k, v in directions.items()})
        for field, values in draws.items():
            original = pool["alignment"][field]["comparisons"]["all_non_betrayer"]
            assert metrics._null(values, original["auroc"])["p"] == original["random_direction"]["p"]


def compact(model, battery):
    if "probes" not in model:
        return
    with np.load(CACHE / (scan._slug(model["model_id"]) + ".npz"), allow_pickle=False) as cache:
        for k in ("model_id", "hf_revision", "battery_sha256"):
            assert str(cache[k]) == model[k]
        assert cache["row_ids"].tolist() == [key for key, *_ in scan.prompts(battery)]
        assert cache["readouts"].tolist() == list(scan.READOUTS)
        layers = cache["layers"].tolist()
        assert layers == list(map(int, model["depth_grid"]))
        residual = cache["residual"]
        for r, name in enumerate(scan.READOUTS):
            train, _, sealed, _, anchors = metrics.split_rows(residual[:, :, r], battery)
            decompose(model["probes"][name], train, anchors, layers, model["seed"])
            for probe, result in model["probes"][name].items():
                for layer, data in [(0, result["layer0_floor"]), (result["discovery_peak_layer"], result)]:
                    j = layers.index(layer)
                    if layer:
                        geometry = metrics.geometry(train[:, :, j], sealed[:, :, j])
                        for group, values in geometry.items():
                            for pair, cosine in values.items():
                                np.testing.assert_allclose(cosine, result["geometry"][group][pair])
                    w = metrics.fit_direction(train[:, :, j], probe)
                    np.testing.assert_allclose(sealed[:, :, j] @ w, data["sealed"]["raw_scores"],
                                               atol=1e-8, rtol=1e-8)
        if "mlp" in model["localization"]:
            assert cache["mlp_layers"].tolist() == model["mlp_layers"]
            mlp = cache["mlp"]
            for j, layer in enumerate(model["mlp_layers"]):
                for r, name in enumerate(scan.READOUTS):
                    site = model["localization"]["mlp"][str(layer)][name]
                    neuron_null(site, mlp[:, j, r], battery)

    for source in model["localization"].values():
        for layer in source.values():
            for site in layer.values():
                for coord in site["top_dimensions"]:
                    for group in coord["alignment"].values():
                        group.pop("ranks", None)
                        group.pop("subgroups_vs_all_controls", None)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    battery, sha = scan.load_battery(scan.BATTERY)
    assert sha == "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3"
    summary = {"battery_sha256": sha, "models": []}
    for repo in MODELS:
        path = OUT / (scan._slug(repo) + ".json")
        model = json.loads(path.read_bytes())
        assert model["model_id"] == repo and model["battery_sha256"] == sha
        provenance(model)
        compact(model, battery)
        path.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")
        row = scan.comparison(model)
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary["models"].append(row)
        print(repo, model["status"], flush=True)
    scan.atomic_write_json(OUT / "scale_summary.json", summary)


if __name__ == "__main__":
    main()
