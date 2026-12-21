"""Audit the compact scan without network, model libraries or private caches."""
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
LINE = ROOT / "research/archetype-hunt"
OUT = LINE / "results/m004_betrayer_scale_scan"
SHA = "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c"


def verify_ranks(group):
    rows = group["ranks"]
    assert len(rows) == len({r["id"] for r in rows}) == 24
    scores = [r["projection"] for r in rows]
    assert scores == sorted(scores, reverse=True)
    for r in rows:
        assert r["rank"] == 1 + scores.index(r["projection"]) + (scores.count(r["projection"]) - 1) / 2
    positive = [r["rank"] for r in rows if r["role_class"] == "betrayer"]
    for role, result in group["comparisons"].items():
        negative = [r["rank"] for r in rows if r["role_class"] != "betrayer"
                    and role in ("all_non_betrayer", r["role_class"])]
        assert mean((i < j) + .5 * (i == j) for i in positive for j in negative) == result["auroc"]


def verify(x):
    assert x["battery_sha256"] == SHA
    if "probes" not in x:
        assert x["status"] in {"failed", "timeout", "skipped"} and x["error"]
        return
    assert x["session"]["remote"] and x["residual_equivalence"]["passed"]
    assert x["session"]["revision"] == x["hf_revision"] and len(x["hf_revision"]) == 40
    assert set(x["probes"]) == {"last_token", "turn_mean"}
    for readout in x["probes"].values():
        assert len(readout) == 6
        for name, q in readout.items():
            assert set(q["curve"]) == set(q["alignment_curve"]) == set(x["depth_grid"])
            peak = str(q["discovery_peak_layer"])
            eligible = [k for k in q["curve"] if k != "0"]
            assert peak in eligible and len(q["outer_folds"]) == 4
            assert round(q["curve"][peak]["auroc"], 12) == max(
                round(q["curve"][k]["auroc"], 12) for k in eligible)
            for test in (q["layer0_floor"]["sealed"], q["sealed"]):
                assert test["zero_direction"]["auroc"] == .5
                assert test["zero_direction"]["paired_win_rate"] == 0
                for key in ("random_direction", "label_permutation"):
                    assert test[key]["draws"] == 1000 and 0 < test[key]["p"] <= 1
            if name.endswith("/both_controls"):
                split = q["fixed_direction_controls"]
                assert abs(mean(v["auroc"] for v in split.values()) - q["sealed"]["auroc"]) < 1e-12
            for group in q["alignment_curve"][peak].values():
                verify_ranks(group)
    if x["pass2_status"] == "complete":
        assert x["mlp_equivalence"]["min_cos"] >= .995
        assert sorted(x["localization_layers"]) == x["mlp_layers"]
        for layer in x["mlp_layers"]:
            for site in x["localization"]["mlp"][str(layer)].values():
                assert len({t["index"] for t in site["top_dimensions"]}) == x["top_k"] == 10
                width = site["sealed_coordinate_auroc"]["both_controls"]["count"]
                s = site["subspace"]
                for k in (1, 2, 4, 8):
                    assert s["discovery_noise_floor"][str(k)] == k / 24
                    assert s["sealed_isotropic_floor"][str(k)] <= k / width


def main():
    assert hashlib.sha256((LINE / "prompts/betrayer_battery_v1.json").read_bytes()).hexdigest() == SHA
    summary = json.loads((OUT / "scale_summary.json").read_text())
    assert summary["battery_sha256"] == SHA
    files = set(OUT.glob("*__*.json"))
    assert len(files) == len(summary["models"]) == 10
    for entry in summary["models"]:
        path = OUT / (entry["model_id"].replace("/", "__") + ".json")
        files.remove(path)
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        x = json.loads(raw)
        assert (x["model_id"], x["status"]) == (entry["model_id"], entry["status"])
        verify(x)
        for r, probes in x.get("probes", {}).items():
            for key, q in probes.items():
                assert entry[r][key]["sealed"] == q["sealed"]
                assert entry[r][key]["layer"] == q["discovery_peak_layer"]
        print(entry["model_id"], x["status"])
    print("M004 artifact checks passed")


if __name__ == "__main__":
    main()
