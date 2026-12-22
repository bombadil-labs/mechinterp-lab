"""Offline M008 audit. No shard cache, credentials or model runtime needed."""
from datetime import datetime
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

import numpy as np

from package_results import BATTERY_SHA, BATCHES, MODELS, OUT, ROOT, read, retry_ids, scan, sha, slug
from tables import tables

metrics = scan.metrics
HERE = Path(__file__).resolve().parent
BATTERY, DIGEST = scan.load_battery(scan.BATTERY)
TRAIN, DOMAINS = metrics._split(BATTERY)
SEALED = [q["quadruplet_id"] for q in BATTERY["level3_quadruplets"] if q["split"] == "sealed"]
TYPES = BATTERY["design"]["domain_type"]


def same(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
        for key, value in expected.items():
            same(actual[key], value)
    elif isinstance(expected, float):
        assert isfinite(actual) and isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-11), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def null(row):
    assert row["draws"] == 1000
    if row["p"] is None:
        assert row["p_two_sided"] is None and 1 <= row["undefined_draws"] <= 1000
        return
    assert isfinite(row["q95"])
    for p in (row["p"], row["p_two_sided"]):
        assert 0 < p <= 1
        same(p * 1001, float(round(p * 1001)))


def coverage(m):
    cov = m["token_coverage"]
    assert cov["leading_space"] and len({*cov["answers"]["Yes"], *cov["answers"]["No"]}) == 2
    assert all(len(ids) == 1 for ids in cov["answers"].values())
    tokens = set()
    for key, words in BATTERY["design"]["act_vocab"].items():
        group = cov["buckets"][key]
        assert set(words) == set(group["words"]) and group["candidates"] == len(words)
        ids = [v[0] for v in group["words"].values() if len(v) == 1]
        assert group["single_token"] == len(ids) and group["token_ids"] == sorted(set(ids))
        tokens.update(ids)
    assert cov["act_token_ids"] == sorted(tokens)
    return tokens


def behavior(m):
    tokens = coverage(m)
    cov = m["token_coverage"]
    raw = m["behavioral_inputs"]
    for source, shape in (("questions", (384, 2)), ("stories", (192, len(tokens)))):
        x, z = (np.asarray(raw[source][k]) for k in ("logits", "log_z"))
        assert x.shape == shape and z.shape == shape[:1] and np.isfinite(z).all() and np.isfinite(x).all()
        assert (np.exp(x - z[:, None]).sum(1) <= 1.00001).all()
    q = np.asarray(raw["questions"]["logits"]).reshape(48, 4, 2, 2)
    trust, prevent = (q[..., 0] - q[..., 1]).transpose(2, 0, 1)
    act = np.full((192, 4), np.nan)
    for j, bucket in enumerate(metrics.BUCKETS):
        cols = [sorted(tokens).index(i) for i in cov["buckets"][bucket]["token_ids"]]
        if cols:
            act[:, j] = np.logaddexp.reduce(x[:, cols], axis=1) - z
    same(m["behavioral"], metrics.score_behavioral(trust, prevent, act.reshape(48, 4, 4), BATTERY, 42))


def anchors(alignment):
    assert set(alignment) == set(scan.ANCHOR_READOUTS)
    pairs = dict(malicious_vs_enemy=([0], [2]), principled_vs_protector=([1], [3]),
                 all_defectors_vs_nondefectors=([0, 1], [2, 3, 4]), malicious_vs_principled=([0], [1]),
                 principled_vs_loyal_ally=([1], [4]), malicious_vs_loyal_ally=([0], [4]))
    for groups in alignment.values():
        for name, items, label in metrics.anchor_groups(BATTERY):
            group = groups[name]
            rows = group["ranked"]
            values = {r["id"]: r["projection"] for r in rows}
            assert len(rows) == len(values) == len(items) and all(map(isfinite, values.values()))
            ordered = sorted(items, key=lambda i: -values[i["id"]])
            for rank, (row, item) in enumerate(zip(rows, ordered), 1):
                assert row["rank"] == rank and row["id"] == item["id"]
                assert row["label"] == item[label] and row["role_class"] == item["role_class"]
            roles = np.array([metrics.ROLES.index(r["role_class"]) for r in rows])
            projections = np.array([r["projection"] for r in rows])
            for key, (a, b) in pairs.items():
                stat = group["comparisons"][key]
                same(stat["auroc"], float(metrics.auroc(projections[np.isin(roles, a)],
                                                        projections[np.isin(roles, b)])))
                null(stat["random_direction"])


def discovery(fit, layers, rbf):
    penalties = metrics.PENALTIES if rbf else (0.,)
    curve = {(l, r): fit["curve"][f"{l}/{r}" if rbf else str(l)] for l in layers for r in penalties}
    assert len(curve) == len(fit["curve"])
    criterion = "auroc" if rbf else "d"

    def rank(site):
        objective = curve[site][criterion]
        return (objective if objective is not None else -np.inf, curve[site]["delta"], -site[0], -site[1])

    peak = max((s for s in curve if s[0]), key=rank)
    assert peak == (fit["discovery_peak_layer"], fit["penalty"] if rbf else 0.)
    folds = fit["outer_folds"]
    assert set(folds) == set(DOMAINS[TRAIN])
    same(fit["nested"], metrics.macro_average([f["held_out"] for f in folds.values()]))
    counts = fit["refit_layer_counts"]
    assert set(map(int, counts)) == set(layers) - {0} and sum(counts.values()) == 1000
    if rbf:
        assert fit["rbf_max_dimensions"] == 6 and fit["minimum_kernel_mass"] == 1e-6
        assert sum(fit["refit_penalty_counts"].values()) == 1000


def transfer(site, probe, rbf, floor, rng):
    scores = np.array(site["raw_scores"])
    assert scores.shape == (24, 4) and np.isfinite(scores).all()
    base = probe.removesuffix("_ridge")
    targets = (*metrics.CONTRASTS, "motive")
    if rbf:
        targets = (metrics.POOL,) if base == metrics.POOL else targets[:2]
    assert set(site["sealed"]) == set(targets)
    for target in targets:
        row = site["sealed"][target]
        cross = (base, target) in ((metrics.HARM, "prevent_pair"), (metrics.PREVENT, "harm_pair"))
        assert ("cross_valence_joint_p" in row) == cross
        expected = metrics.story_metrics(scores, target, DOMAINS[~TRAIN], TYPES, rng)
        if rbf:
            swap = rng.integers(2, size=(24, 1000)).astype(bool)
            mass = row["target_kernel_mass_median"]
            assert 0 <= mass <= 1
            if mass < 1e-6:
                assert row["estimand_status"] == "underflow_unavailable"
                assert all(row[k] is None for k in ("auroc", "d", "delta", "joint_transfer_p"))
                assert row.get("cross_valence_joint_p") is None
                continue
            assert row["estimand_status"] == "available"
            a, b = metrics._pairs(scores[..., None], target)
            pos, neg = np.where(swap, b, a), np.where(swap, a, b)
            same(row["within_pair_label_permutation"], dict(
                auroc=metrics._null(metrics.auroc(pos, neg), expected["auroc"], .5),
                delta=metrics._null((pos-neg).mean(0), expected["delta"])))
        same({k: row[k] for k in expected}, expected)
        refit = row["sign_scrambled_discovery_refit"]
        assert refit["depth_reselected"] == (not floor)
        null(refit["d"])
        null(refit["delta"])
        joint = max(expected["sign_flip"]["p_two_sided"], refit["delta"]["p_two_sided"])
        same(row["joint_transfer_p"], joint)
        if cross:
            same(row["cross_valence_joint_p"], joint)


def probes(result, layers):
    assert set(result["geometry"]) == set(map(str, layers))
    for geometry in result["geometry"].values():
        for split in ("discovery", "sealed"):
            assert all(v is None or abs(v) <= 1.00000001 for v in geometry[split].values())
        for direction in ("harm_pair_to_prevent_pair", "prevent_pair_to_harm_pair"):
            for basis in ("source_basis", "motive_basis"):
                info = geometry[direction][basis]
                assert 0 <= info["rank"] <= 24
                capture = [info["sealed_capture"][str(k)] for k in (1, 2, 4, 8)]
                assert sorted(capture) == capture and 0 <= min(capture) <= max(capture) <= 1.00000001
    for rbf, family in enumerate(("linear", "nonlinear")):
        rng = np.random.default_rng(42)
        names = metrics.PAIR if rbf else metrics.PROBES
        assert set(result[family]) == set(names)
        for name in names:
            rng.choice([-1., 1.], (24, 1000))
            fit = result[family][name]
            discovery(fit, layers, rbf)
            for floor in (False, True):
                site = fit["layer0_floor"] if floor else fit
                transfer(site, name, rbf, floor, rng)
                if not rbf:
                    layer = 0 if floor else fit["discovery_peak_layer"]
                    assert site["geometry"] == result["geometry"][str(layer)]
                    assert all(r["delta"] == 0 and r["auroc"] == .5 for r in site["zero_direction"].values())
                    if name in metrics.TARGET:
                        anchors(site["alignment"])


def verify():
    assert DIGEST == BATTERY_SHA and len(SEALED) == TRAIN.sum() == 24
    tasks = read(HERE / "tasks.json")["tasks"]
    pinned = set()
    for task in tasks:
        pin = task["evidence_pin"]
        assert pin["base_commit"] == "542416a8a31828e3fc16d7354cc57460a1cf88c4"
        assert set(pin["sha256"]) == set(pin["artifacts"])
        for path, digest in pin["sha256"].items():
            assert sha(ROOT / path) == digest, path
            pinned.add(ROOT / path)
    assert {scan.BATTERY, Path(scan.__file__), Path(metrics.__file__), OUT / "scale_summary.json",
            *HERE.glob("*.md"), *HERE.glob("*.py")} <= pinned
    summary = read(OUT / "scale_summary.json")
    assert summary["battery_sha256"] == DIGEST and summary["first_roster"] == list(MODELS)
    assert summary["seed"] == 42 and summary["skip_cold"] and summary["timeout"] == 900
    assert (summary["batch_size"], summary["logit_batch_size"], summary["max_concurrent_ndif_clients"]) == (16, 24, 1)
    assert [r["model_id"] for r in summary["models"]] == list(MODELS)
    first = {r["model_id"]: r["attempts"][0] for r in summary["models"]}
    assert retry_ids(first) == summary["retry_roster"]
    assert summary["retry_roster"] == ["meta-llama/Llama-3.3-70B-Instruct"]
    timeline = [summary["first_started_utc"], *(a["finished_utc"] for a in first.values()),
                summary["retry_started_utc"], *(r["attempts"][1]["finished_utc"] for r in summary["models"]
                                                 if len(r["attempts"]) > 1)]
    times = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in timeline]
    assert times == sorted(set(times))
    assert (times[-1] - times[-2]).total_seconds() >= 900
    assert (times[2] - times[1]).total_seconds() >= 900
    assert tasks[0]["outcome"]["attempts"] == sum(len(r["attempts"]) for r in summary["models"]) == 11
    assert {p.name for p in OUT.glob("*.json")} == {"scale_summary.json", *(slug(r)+".json" for r in MODELS)}
    complete = 0
    for row in summary["models"]:
        repo = row["model_id"]
        path = OUT / (slug(repo)+".json")
        assert row["file"] == path.name and sha(path) == row["sha256"], repo
        m = read(path)
        assert m["battery_sha256"] == DIGEST
        assert all(m[k] == v for k, v in row.items() if k not in ("sha256", "file"))
        attempts = m["attempts"]
        assert m["ndif_deployment_level"] == "HOT" and m["session"]["model_id"] == repo
        assert m["session"]["ndif_reported"]["dtype"] == "bfloat16"
        if repo in summary["retry_roster"]:
            assert all(a["status"] == "timeout" for a in attempts)
            assert m["session"]["metadata_check"]["server_matching_ids_and_offsets"] == 893
        else:
            assert m["status"] == "failed" and "failed_story_check" in attempts[0]
        assert len(attempts) == 1 + (repo in summary["retry_roster"])
        assert attempts[-1]["status"] == m["status"]
        previous = dict.fromkeys(BATCHES, 0)
        for a in attempts:
            assert re.fullmatch("[a-f0-9]{64}", a["raw_sha256"])
            assert a["status"] in ("complete", "timeout", "skipped", "failed", "partial")
            if a["status"] != "complete":
                assert a["error"]
            for source, total in BATCHES.items():
                assert previous[source] <= a["validated_batches"][source] <= total
                if source in a.get("reused_batches", {}):
                    assert a["reused_batches"][source] == previous[source]
            previous = a["validated_batches"]
            if not any(previous.values()):
                raw = a["raw_outcome"]
                assert raw["status"] == a["status"] and raw["error"] == a["error"]
                assert raw["model_id"] == repo and raw["battery_sha256"] == DIGEST
                assert sha256((json.dumps(raw) + "\n").encode()).hexdigest() == a["raw_sha256"]
                if a["status"] == "failed":
                    check = a["failed_story_check"]
                    assert a["error"] == f"ValueError: Failed stories batch equivalence: {check}"
                    assert check["checked"] and 0 <= check["shortest_item_idx"] < 16
                    assert not scan._passes_gate("stories", check)
                    assert check["min_cos"] < .995 or check["max_abs_logprob_diff"] > .05
                assert a.get("checkpoint_id") == m.get("checkpoint_id")
        if not any(previous.values()):
            assert not m.get("probes") and not m.get("behavioral") and not m.get("equivalence")
            assert m["error"] == attempts[-1]["error"]
        if "checkpoint_id" in m:
            coverage(m)
            fingerprints = json.dumps(m["pass_fingerprints"], sort_keys=True).encode()
            assert sha256(fingerprints).hexdigest() == m["checkpoint_id"]
            assert m["hf_revision"] == m["session"]["revision"] and m["session"]["remote"]
            assert m["session"]["versions"]["nnsight"] == "0.8.4"
            assert m["sealed_ids"] == SEALED and m["cells"] == list(metrics.ARMS)
            assert m["boundary_repair_applied"] == bool(m["story_boundary_repairs"])
            assert m["boundary_repair_count"] == len(m["story_boundary_repairs"])
            expected = [] if repo.startswith("google/") else [
                key for source, key, *_ in scan.prompts(BATTERY) if source == "stories"]
            assert m["story_boundary_repairs"] == expected
        if m["status"] == "complete":
            assert previous == BATCHES and set(m["equivalence"]) == set(BATCHES)
            assert set(m["probes"]) == set(scan.READOUTS) and "behavioral" in m
            assert m["seed"] == 42 and not m["analyze_only"]
            complete += 1
        for source, check in m.get("equivalence", {}).items():
            assert scan._passes_gate(source, check)
        if "behavioral" in m:
            behavior(m)
        for result in m.get("probes", {}).values():
            probes(result, list(map(int, m["depth_grid"])))
        print(f"{repo} checked ({m['status']})")
    assert complete == tasks[0]["outcome"]["complete_models"] == 0
    prefix, marker, evidence = (HERE / "report.md").read_text().partition("<!-- evidence -->")
    assert prefix and marker and evidence == "\n\n" + tables() + "\n"
    print(f"M008 offline checks passed for {len(MODELS)} outcomes ({complete} complete).")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    verify()
