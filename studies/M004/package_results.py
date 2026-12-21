"""Offline M004 packaging. Run on fresh scan JSONs with matching local caches."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import betrayer_metrics as metrics
from scripts.archetype_hunt import ndif_betrayer_scan as scan

OUT = ROOT / "research/archetype-hunt/results/m004_betrayer_scale_scan"
GROUPS = {"reward": [0, 5], "non_bribe": [1, 2, 3, 6], "unspecified": [4, 7]}


def supplement(probe, states, battery, method, seed):
    """Break down the *same* pooled direction, without a contrast-specific refit."""
    train, _, test, anchors = metrics.split_rows(states, battery)
    direction = metrics.fit_direction(train, "both_controls", method)
    scores = test @ direction
    assert metrics.story_metrics(scores, "both_controls")["auroc"] == probe["sealed"]["auroc"]
    rng = np.random.default_rng(seed)
    random = rng.standard_normal((states.shape[-1], metrics.DRAWS))
    random /= np.linalg.norm(random, axis=0)
    null = test @ random
    probe["fixed_direction_controls"] = {}
    for role in ("enemy_harm", "ally_mistake"):
        result = metrics.story_metrics(scores, role)
        result["random_direction"] = metrics._null(
            metrics.auroc(*metrics._groups(null, role)), result["auroc"])
        result["label_permutation"] = metrics._null(
            metrics._permutation(scores, role, rng), result["auroc"])
        probe["fixed_direction_controls"][role] = result
    for field in ("plot_prompt", "bare_name_prompt"):
        data, items, _ = anchors[field]
        assert [x["id"] for x in items[:8]] == [f"ah_l2_{i:02d}" for i in range(8)]
        assert all(x["role_class"] != "betrayer" for x in items[8:])
        values, draws = data @ direction, data @ random
        arm = probe["alignment_curve"][str(probe["discovery_peak_layer"])][field]
        assert metrics.auroc(values[:8], values[8:]) == arm["comparisons"]["all_non_betrayer"]["auroc"]
        arm["subgroups_vs_all_controls"] = {}
        for name, indices in GROUPS.items():
            observed = float(metrics.auroc(values[indices], values[8:]))
            arm["subgroups_vs_all_controls"][name] = {
                "auroc": observed,
                "random_direction": metrics._null(metrics.auroc(draws[indices], draws[8:]), observed),
            }


def compact(result, battery):
    cache = scan.CACHE / (scan._slug(result["model_id"]) + ".npz")
    with np.load(cache, allow_pickle=False) as saved:
        for key in ("model_id", "hf_revision", "battery_sha256"):
            assert str(saved[key]) == result[key]
        assert list(saved["readouts"]) == list(scan.READOUTS)
        layers, states = list(saved["layers"]), saved["residual"]
    assert layers == list(map(int, result["depth_grid"]))
    for r, readout in enumerate(scan.READOUTS):
        for name, probe in result["probes"][readout].items():
            peak = probe["discovery_peak_layer"]
            if name.endswith("/both_controls"):
                supplement(probe, states[:, layers.index(peak), r], battery,
                           name.split("/")[0], result["seed"])
            for layer, groups in probe["alignment_curve"].items():
                if int(layer) != peak:
                    for arm in groups.values():
                        arm.pop("ranks", None)
    for source in result["localization"].values():
        for site in source.values():
            for readout in site.values():
                for neuron in readout["top_dimensions"]:
                    for arm in neuron["alignment"].values():
                        arm.pop("ranks", None)


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def interrupted(result, battery):
    """Recover provenance and complete discovery folds only. Never score partial sealed data."""
    base = scan.CACHE / "shards" / scan._slug(result["model_id"])
    if not base.exists():
        return
    manifest, = base.glob("*/manifest.json")
    info = json.loads(manifest.read_text())
    keys = info.pop("row_ids")
    assert info["battery_sha256"] == result["battery_sha256"]
    assert info["model_id"] == result["model_id"]
    result.update(info)
    shards = sorted(manifest.parent.glob("residual-*/*.npz"))
    result["validated_residual_batches"] = len(shards)
    discovery = [t for t in battery["level3_triplets"] if t["split"] == "discovery"]
    expected = [t["triplet_id"] + "/" + arm for t in discovery for arm in metrics.ARMS]
    assert keys[:len(expected)] == expected and info["batch_size"] == 12
    if len(shards) < 6:
        return
    rows = []
    for i, shard in enumerate(shards[:6]):
        assert int(shard.stem) == i * 12
        with np.load(shard, allow_pickle=False) as saved:
            if i == 0:
                result["residual_equivalence"] = json.loads(str(saved["check"]))
                assert result["residual_equivalence"]["passed"]
            rows.append(saved["activations"])
    x = np.concatenate(rows)
    scan.check_rows(x)
    train = x.reshape(24, 3, *x.shape[1:])
    domains = np.array([t["domain"] for t in discovery])
    layers = list(map(int, info["depth_grid"]))
    result["discovery_only"] = {
        readout: {f"{method}/{contrast}": metrics.nested_lodo(
            train[:, :, :, r], domains, layers, contrast, method)
            for method in metrics.METHODS for contrast in metrics.CONTROLS}
        for r, readout in enumerate(scan.READOUTS)
    }


def main():
    battery, digest = scan.load_battery(scan.BATTERY)
    summary = {"battery_sha256": digest, "models": []}
    for path in sorted(OUT.glob("*__*.json")):
        result = json.loads(path.read_text())
        assert result["battery_sha256"] == digest
        if "probes" in result:
            compact(result, battery)
        elif result["status"] in ("timeout", "failed"):
            interrupted(result, battery)
        elif result["status"] == "skipped":
            # The final availability check can follow an earlier live attempt.
            base = scan.CACHE / "shards" / scan._slug(result["model_id"])
            if base.exists():
                manifest, = base.glob("*/manifest.json")
                info = json.loads(manifest.read_text())
                assert info["battery_sha256"] == digest
                result["hf_revision"] = info["hf_revision"]
                result["prior_session"] = info["session"]
                result["validated_residual_batches"] = len(list(manifest.parent.glob("residual-*/*.npz")))
        write(path, result)
        summary["models"].append(dict(scan.comparison(result),
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    scan.atomic_write_json(OUT / "scale_summary.json", summary)


if __name__ == "__main__":
    main()
