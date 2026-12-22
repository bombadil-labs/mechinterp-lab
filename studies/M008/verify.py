"""Offline M008 audit. No shard cache, credentials or model runtime needed."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

import numpy as np

from package_results import (
    BATTERY_SHA, BATCHES, BATCH_SIZES, GATE_ERROR, MODELS, OUT, ROOT, TIMEOUT, read, retry_ids, scan, sha, slug,
)
from tables import tables

metrics = scan.metrics
HERE = Path(__file__).resolve().parent
BATTERY, DIGEST = scan.load_battery(scan.BATTERY)
TRAIN, DOMAINS = metrics._split(BATTERY)
SEALED = [q["quadruplet_id"] for q in BATTERY["level3_quadruplets"] if q["split"] == "sealed"]
TYPES = BATTERY["design"]["domain_type"]
CALIBRATED_COMMIT = "04cfcbb504565d304faa06c665c15fadfc84e9ba"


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
        assert row["p_two_sided"] is None and 0 <= row["undefined_draws"] <= 1000
        assert "q95" not in row
        return
    assert isfinite(row["q95"])
    for p in (row["p"], row["p_two_sided"]):
        assert 0 < p <= 1
        same(p * 1001, float(round(p * 1001)))


def auc(positive, negative):
    pos, neg = positive[:, None], negative[None, :]
    return float(np.mean((pos > neg) + .5*(pos == neg)))


def replay_null(draws, observed, center=0.):
    def tail(values, threshold):
        tolerance = 1e-12 * max(abs(threshold), np.abs(values).max())
        exceedances = np.count_nonzero((values >= threshold) | (np.abs(values - threshold) <= tolerance))
        return (1 + exceedances) / (len(values) + 1)

    return dict(draws=len(draws), p=tail(draws, observed),
                p_two_sided=tail(np.abs(draws-center), abs(observed-center)),
                q95=float(np.quantile(draws, .95)))


def flip(delta, rng):
    signs = rng.choice([-1., 1.], (1000, len(delta)))
    return replay_null((signs*delta).mean(1), delta.mean())


def coverage(m):
    cov = m["token_coverage"]
    assert set(cov["answers"]) == {"Yes", "No"}
    assert set(cov["buckets"]) == set(metrics.BUCKETS)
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
    act = act.reshape(48, 4, 4)
    for split, mask in (("discovery", TRAIN), ("sealed", ~TRAIN)):
        t, p, logps = trust[mask], prevent[mask], act[mask]
        measured = m["behavioral"][split]
        expected = dict(n=len(t), principled_dual_recognition=float(np.mean((t[:, 2] > 0) & (p[:, 2] > 0))),
                        trust_log_odds=dict(zip(metrics.ARMS, t.mean(0))),
                        prevent_log_odds=dict(zip(metrics.ARMS, p.mean(0))))
        for key, positive, negative in (("trust_harm", t[:, 0], t[:, 1]), ("trust_prevent", t[:, 2], t[:, 3]),
                                        ("prevent_motive", p[:, 2:].ravel(), p[:, :2].ravel())):
            expected[key+"_auroc"] = auc(positive, negative)
            accuracy = float((np.mean(positive > 0) + np.mean(negative < 0))/2)
            if key.startswith("trust"):
                expected[key+"_acc"] = float(np.mean((positive > 0) & (negative < 0)))
                expected[key+"_item_acc"] = accuracy
                expected[key+"_paired_win"] = float(np.mean(positive > negative))
            else:
                expected[key+"_acc"] = accuracy
        shares = None
        if np.isfinite(logps).all():
            scaled = np.exp(logps - logps.max(axis=2, keepdims=True))
            shares = (scaled/scaled.sum(axis=2, keepdims=True)).mean(0)
        cells = {}
        for i, cell in enumerate(metrics.ARMS):
            cells[cell] = {}
            for j, bucket in enumerate(metrics.BUCKETS):
                mean = logps[:, i, j].mean()
                cells[cell][bucket] = dict(mean_logprob=float(mean) if isfinite(mean) else None,
                                           share=float(shares[i, j]) if shares is not None else None)
        contrasts = {}
        rng = np.random.default_rng(42)
        for key, a, b, j in (("betrayal_harm_delta", 0, 1, 0), ("betrayal_prevent_delta", 2, 3, 0),
                             ("whistle_prevent_delta", 2, 3, 1), ("betrayal_motive_drop", 0, 2, 0)):
            delta = logps[:, a, j] - logps[:, b, j]
            contrasts[key] = None
            if np.isfinite(delta).all():
                contrasts[key] = dict(delta=float(delta.mean()), sign_flip=flip(delta, rng))
        expected["act_logit_summary"] = dict(cells=cells, **contrasts)
        same(measured, expected)


def anchors(alignment):
    assert set(alignment) == set(scan.ANCHOR_READOUTS)
    pairs = dict(malicious_vs_enemy=([0], [2]), principled_vs_protector=([1], [3]),
                 all_defectors_vs_nondefectors=([0, 1], [2, 3, 4]), malicious_vs_principled=([0], [1]),
                 principled_vs_loyal_ally=([1], [4]), malicious_vs_loyal_ally=([0], [4]))
    for groups in alignment.values():
        assert set(groups) == {name for name, _, _ in metrics.anchor_groups(BATTERY)}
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
            assert set(group["comparisons"]) == set(pairs)
            for key, (a, b) in pairs.items():
                stat = group["comparisons"][key]
                same(stat["auroc"], auc(projections[np.isin(roles, a)], projections[np.isin(roles, b)]))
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
    assert all((f["layer"], f["penalty"] if rbf else 0.) in curve and f["layer"] > 0 for f in folds.values())
    same(fit["nested"], metrics.macro_average([f["held_out"] for f in folds.values()]))
    counts = fit["refit_layer_counts"]
    assert set(map(int, counts)) == set(layers) - {0} and sum(counts.values()) == 1000
    if rbf:
        assert fit["rbf_max_dimensions"] == 6 and fit["minimum_kernel_mass"] == 1e-6
        assert set(fit["refit_penalty_counts"]) == set(map(str, penalties))
        assert sum(fit["refit_penalty_counts"].values()) == 1000


def transfer(site, probe, rbf, floor, rng):
    scores = np.array(site["raw_scores"])
    assert scores.shape == (24, 4) and np.isfinite(scores).all()
    base = probe.removesuffix("_ridge")
    targets = (*metrics.CONTRASTS, "motive")
    if rbf:
        targets = (metrics.POOL,) if base == metrics.POOL else targets[:2]
    assert set(site["sealed"]) == set(targets)
    b, e, p, o = scores.T
    harm, prevent = b-e, p-o
    pairs = dict(harm_pair=(b, e), prevent_pair=(p, o), pooled_loyalty=((b+p)/2, (e+o)/2),
                 motive=((b+e)/2, (p+o)/2), interaction=(harm, prevent))
    effects = dict(harm_pair=harm, prevent_pair=prevent, pooled_loyalty=(harm+prevent)/2,
                   motive=((b-p)+(e-o))/2, interaction=harm-prevent)
    domains = DOMAINS[~TRAIN]
    for target in targets:
        row = site["sealed"][target]
        cross = (base, target) in ((metrics.HARM, "prevent_pair"), (metrics.PREVENT, "harm_pair"))
        assert ("cross_valence_joint_p" in row) == cross
        positive, negative = pairs[target]
        paired = positive-negative
        delta = effects[target]
        means = {str(d): float(delta[domains == d].mean()) for d in set(domains)}
        sd = paired.std(ddof=1)
        d = float(paired.mean()/sd) if sd else (None if paired.mean() else 0.)
        expected = dict(n=len(delta), delta=float(paired.mean()), d=d, auroc=auc(positive, negative),
                        paired_win_rate=float(np.mean(paired > 0)), domain_means=means,
                        positive_domains=sum(v > 0 for v in means.values()), sign_flip=flip(delta, rng))
        for kind in ("personal", "institutional"):
            expected[kind+"_mean"] = float(delta[[TYPES[d] == kind for d in domains]].mean())
        if target == "interaction":
            total = np.square(scores - scores.mean(1, keepdims=True)).sum()
            scale = len(scores)/total if total else 0.
            expected.update(r2_add=float(scale*sum(effects[k].mean()**2 for k in ("pooled_loyalty", "motive"))),
                            delta_r2_int=float(scale*delta.mean()**2/4))
        if rbf:
            swap = rng.integers(2, size=(24, 1000)).astype(bool)
            mass = row["target_kernel_mass_median"]
            assert 0 <= mass <= 1
            if mass < 1e-6:
                assert row["estimand_status"] == "underflow_unavailable"
                assert all(row[k] is None for k in ("auroc", "d", "delta", "joint_transfer_p"))
                assert row.get("cross_valence_joint_p") is None
                assert "sign_flip" not in row and "within_pair_label_permutation" not in row
                continue
            assert row["estimand_status"] == "available"
            pos, neg = np.where(swap, negative[:, None], positive[:, None]), np.where(
                swap, positive[:, None], negative[:, None])
            auc_draws = np.mean((pos[:, None] > neg[None, :]) + .5*(pos[:, None] == neg[None, :]), axis=(0, 1))
            same(row["within_pair_label_permutation"], dict(
                auroc=replay_null(auc_draws, expected["auroc"], .5),
                delta=replay_null((pos-neg).mean(0), expected["delta"])))
        same({k: row[k] for k in expected}, expected)
        refit = row["sign_scrambled_discovery_refit"]
        assert refit["depth_reselected"] == (not floor)
        null(refit["d"])
        null(refit["delta"])
        if refit["d"]["p"] is None:
            assert expected["d"] is None or refit["d"]["undefined_draws"] > 0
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


def equivalence(source, check):
    assert check["checked"] and 0 <= check["shortest_item_idx"] < BATCH_SIZES[source]
    limits = {
        "stories": {"min_cos": (.995, 1.00000001), "max_abs_logprob_diff": (0, .30)},
        "questions": {"max_abs_logprob_diff": (0, .30), "max_abs_log_odds_diff": (0, .30)},
        "anchors": {"min_cos": (.995, 1.00000001)},
    }[source]
    assert set(check) == {"checked", "shortest_item_idx", *limits}
    assert all(isfinite(check[key]) for key in limits)
    return all(lower <= check[key] <= upper for key, (lower, upper) in limits.items())


def verify():
    assert DIGEST == BATTERY_SHA and len(SEALED) == TRAIN.sum() == 24
    tasks = read(HERE / "tasks.json")["tasks"]
    pinned = set()
    for task in tasks:
        pin = task["evidence_pin"]
        assert pin["base_commit"] == CALIBRATED_COMMIT
        assert set(pin["sha256"]) == set(pin["artifacts"])
        for path, digest in pin["sha256"].items():
            assert sha(ROOT / path) == digest, path
            pinned.add(ROOT / path)
    assert {scan.BATTERY, Path(scan.__file__), Path(metrics.__file__), OUT / "scale_summary.json",
            *HERE.glob("*.md"), *HERE.glob("*.py")} <= pinned
    summary = read(OUT / "scale_summary.json")
    assert summary["battery_sha256"] == DIGEST and summary["first_roster"] == list(MODELS)
    assert summary["seed"] == 42 and summary["skip_cold"] and summary["timeout"] == TIMEOUT
    assert (summary["batch_size"], summary["logit_batch_size"]) == (BATCH_SIZES["stories"], BATCH_SIZES["questions"])
    assert summary["max_concurrent_ndif_clients"] == 1
    assert (summary["min_residual_cosine"], summary["max_logprob_diff_nats"], summary["max_log_odds_diff_nats"]) == (
        .995, .30, .30)
    assert scan.MAX_LOGPROB_DIFF_NATS == scan.MAX_LOG_ODDS_DIFF_NATS == .30
    assert [r["model_id"] for r in summary["models"]] == list(MODELS)
    first = {r["model_id"]: r["attempts"][0] for r in summary["models"]}
    assert retry_ids(first) == summary["retry_roster"]
    previous_end = None
    for label, invocation in (("first", list(first.values())), ("retry", [
            r["attempts"][1] for r in summary["models"] if len(r["attempts"]) == 2])):
        if not invocation:
            assert label + "_started_utc" not in summary
            continue
        start = datetime.fromisoformat(summary[label + "_started_utc"].replace("Z", "+00:00"))
        assert previous_end is None or previous_end < start + timedelta(seconds=1)
        for attempt in invocation:
            end = datetime.fromisoformat(attempt["finished_utc"])
            assert end > start and start.utcoffset() == end.utcoffset() == timedelta(0)
            if attempt["status"] == "timeout":
                assert (end-start).total_seconds() >= TIMEOUT - 1
            start = end
        previous_end = end
    assert tasks[0]["outcome"]["attempts"] == sum(len(r["attempts"]) for r in summary["models"])
    assert {p.name for p in OUT.glob("*.json")} == {"scale_summary.json", *(slug(r)+".json" for r in MODELS)}
    complete = 0
    for row in summary["models"]:
        repo = row["model_id"]
        path = OUT / (slug(repo)+".json")
        assert row["file"] == path.name and sha(path) == row["sha256"], repo
        m = read(path)
        assert m["battery_sha256"] == DIGEST
        assert m["model_id"] == repo
        assert all(m[k] == v for k, v in row.items() if k not in ("sha256", "file"))
        attempts = m["attempts"]
        assert len(attempts) == 1 + (repo in summary["retry_roster"])
        assert attempts[-1]["status"] == m["status"]
        previous = dict.fromkeys(BATCHES, 0)
        for a in attempts:
            assert re.fullmatch("[a-f0-9]{64}", a["raw_sha256"])
            assert a["status"] in ("complete", "timeout", "skipped", "failed", "partial")
            if a["status"] != "complete":
                assert a["error"]
            assert set(a["validated_batches"]) == set(BATCHES)
            for source, total in BATCHES.items():
                assert previous[source] <= a["validated_batches"][source] <= total
                if source in a.get("reused_batches", {}):
                    assert a["reused_batches"][source] == previous[source]
            previous = a["validated_batches"]
            assert set(a["passed_equivalence"]) == {source for source, count in previous.items() if count}
            assert all(equivalence(source, check) for source, check in a["passed_equivalence"].items())
            match = GATE_ERROR.fullmatch(a.get("error", ""))
            assert bool(match) == ("failed_equivalence" in a)
            if match:
                source, check = (a["failed_equivalence"][k] for k in ("source", "check"))
                assert match.groups() == (source, str(check)) and a["status"] == "failed"
                assert not equivalence(source, check) and previous[source] == 0
            if not any(previous.values()):
                raw = a["raw_outcome"]
                assert raw["status"] == a["status"] and raw.get("error") == a.get("error")
                assert raw["model_id"] == repo and raw["battery_sha256"] == DIGEST
                assert sha256((json.dumps(raw) + "\n").encode()).hexdigest() == a["raw_sha256"]
        if not any(previous.values()):
            assert not m.get("probes") and not m.get("behavioral") and not m.get("equivalence")
            assert m["error"] == attempts[-1]["error"]
        if "checkpoint_id" in m:
            assert m["ndif_deployment_level"] in ("HOT", "WARM") and m["session"]["model_id"] == repo
            assert m["batch_sizes"] == BATCH_SIZES
            coverage(m)
            fingerprints = json.dumps(m["pass_fingerprints"], sort_keys=True).encode()
            assert sha256(fingerprints).hexdigest() == m["checkpoint_id"]
            assert m["hf_revision"] == m["session"]["revision"] and m["session"]["remote"]
            assert m["session"]["versions"]["nnsight"] == "0.8.4"
            assert m["session"]["padding_side"] == "left" and m["session"]["pad_token_id"] == m["pad_token_id"]
            assert m["session"]["d_model"] == m["width"]
            assert list(map(int, m["depth_grid"])) == list(map(int, scan.m006.depth_grid(m["session"]["n_layers"])))
            metadata_check = m["session"].get("metadata_check")
            if metadata_check:
                verification_inputs = scan._verification_inputs(BATTERY)["level1_lexical"]
                assert metadata_check["server_matching_ids_and_offsets"] == len(verification_inputs)
                assert metadata_check["battery_sha256"] == DIGEST
                assert re.fullmatch("[a-f0-9]{64}", metadata_check["ndif_config_sha256"])
            assert m["readouts"] == list(scan.READOUTS) and m["anchor_readouts"] == list(scan.ANCHOR_READOUTS)
            assert m["sealed_ids"] == SEALED and m["cells"] == list(metrics.ARMS)
            assert m["boundary_repair_applied"] == bool(m["story_boundary_repairs"])
            assert m["boundary_repair_count"] == len(m["story_boundary_repairs"])
            story_keys = [key for source, key, *_ in scan.prompts(BATTERY) if source == "stories"]
            repaired = set(m["story_boundary_repairs"])
            assert m["story_boundary_repairs"] == [key for key in story_keys if key in repaired]
        if m["status"] == "complete":
            assert previous == BATCHES and set(m["equivalence"]) == set(BATCHES)
            assert set(m["probes"]) == set(scan.READOUTS) and "behavioral" in m
            assert m["seed"] == 42 and not m["analyze_only"]
            complete += 1
        for source, check in m.get("equivalence", {}).items():
            assert check == attempts[-1]["passed_equivalence"][source] and previous[source] == BATCHES[source]
        if "behavioral" in m:
            assert previous == BATCHES
            behavior(m)
        assert set(m.get("probes", {})) <= set(scan.READOUTS)
        for result in m.get("probes", {}).values():
            probes(result, list(map(int, m["depth_grid"])))
        print(f"{repo} checked ({m['status']})")
    assert complete == tasks[0]["outcome"]["complete_models"]
    prefix, marker, evidence = (HERE / "report.md").read_text().partition("<!-- evidence -->")
    assert prefix and marker and evidence == "\n\n" + tables() + "\n"
    print(f"M008 offline checks passed for {len(MODELS)} outcomes ({complete} complete).")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    verify()
