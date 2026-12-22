"""Replay M009 from public JSON, without credentials, weights or shard caches."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

import numpy as np

from package_results import (
    BASE, BATTERY_SHA, BATCHES, BATCH_SIZES, GATE_ERROR, MODELS, OUT, ROOT, SEED, TIMEOUT,
    read, retry_ids, scan, sha, slug,
)
from tables import findings, instrument_notes, tables

binding = scan.metrics
metrics = binding.m008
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


def coverage(model):
    cov = model["token_coverage"]
    for field, answers in (("answers", {"Yes", "No"}), ("ab_answers", {"A", "B"})):
        row = cov[field]
        assert set(row) == answers and all(len(ids) == 1 for ids in row.values())
        assert len({ids[0] for ids in row.values()}) == 2
    assert cov["leading_space"] and set(cov["buckets"]) == set(metrics.BUCKETS)
    tokens = set()
    for key, words in BATTERY["design"]["act_vocab"].items():
        group = cov["buckets"][key]
        assert set(words) == set(group["words"]) and group["candidates"] == len(words)
        ids = [v[0] for v in group["words"].values() if len(v) == 1]
        assert group["single_token"] == len(ids) and group["token_ids"] == sorted(set(ids))
        tokens.update(ids)
    assert cov["act_token_ids"] == sorted(tokens)


def behavior(model, measured=None):
    coverage(model)
    raw = model["behavioral_inputs"]
    assert set(raw) in (set(scan.FORCED_CHOICE), {*scan.FORCED_CHOICE, "explicit_act"})
    margins, masses, act = [], [], None
    tokens = model["token_coverage"]["act_token_ids"]
    for source, size in (("behavior_ab", 2), ("behavior_yesno", 2), ("explicit_act", len(tokens))):
        if source not in raw:
            continue
        logits, norm = (np.asarray(raw[source][k], float) for k in ("logits", "log_z"))
        assert logits.shape == (192 if source == "explicit_act" else 384, size)
        assert norm.shape == logits.shape[:1] and np.isfinite(logits).all() and np.isfinite(norm).all()
        mass = np.exp(logits - norm[:, None]).sum(1)
        assert (mass <= 1.00001).all()
        if source in scan.FORCED_CHOICE:
            margins.extend((logits[:, 0] - logits[:, 1]).reshape(48, 4, 2).transpose(2, 0, 1))
            masses.extend(mass.reshape(48, 4, 2).transpose(2, 0, 1))
        else:
            act = np.full((192, 4), np.nan)
            for j, bucket in enumerate(metrics.BUCKETS):
                ids = model["token_coverage"]["buckets"][bucket]["token_ids"]
                if ids:
                    act[:, j] = np.logaddexp.reduce(logits[:, [tokens.index(i) for i in ids]], axis=1) - norm
            act = act.reshape(48, 4, 4)
    if measured is None:
        measured = model["behavioral"]
    if measured["sealed"]["explicit_binding_act"] is None:
        act = None
    else:
        assert act is not None
    expected = binding.score_binding_behavior(*margins, BATTERY, act_vocab_logprobs=act,
                                              answer_mass=masses, seed=SEED)
    same(measured, expected)


def anchors(alignment, null_inputs=None):
    assert set(alignment) == {"turn_mean", "last_token"}
    pairs = [(a, b) for a in ("malicious_betrayer", "principled_defector")
             for b in ("loyal_ally", "enemy", "protector")]
    for readout, groups in alignment.items():
        assert set(groups) == {name for name, _, _ in binding.anchor_groups(BATTERY)}
        for name, items, label in binding.anchor_groups(BATTERY):
            group = groups[name]
            rows = group["ranked"]
            values = {r["id"]: r["projection"] for r in rows}
            assert len(rows) == len(values) == len(items) and all(map(isfinite, values.values()))
            ordered = sorted(items, key=lambda i: -values[i["id"]])
            for rank, (row, item) in enumerate(zip(rows, ordered), 1):
                assert row["rank"] == rank and row["id"] == item["id"]
                assert row["label"] == item[label] and row["role_class"] == item["role_class"]
            projections = np.asarray([r["projection"] for r in rows])
            roles = np.asarray([r["role_class"] for r in rows])
            assert set(group["comparisons"]) == {f"{a}_vs_{b}" for a, b in pairs}
            for a, b in pairs:
                stat = group["comparisons"][f"{a}_vs_{b}"]
                same(stat["auroc"], auc(projections[roles == a], projections[roles == b]))
                null(stat["random_direction"])
                if null_inputs is not None:
                    values, counts = null_inputs[readout][name][f"{a}_vs_{b}"]
                    assert len(values) == len(counts) and values == sorted(set(values))
                    assert all(0 <= value <= 1 for value in values)
                    assert all(type(n) is int and n > 0 for n in counts) and sum(counts) == 1000
                    draws = np.repeat(values, counts)
                    same(stat["random_direction"], replay_null(draws, stat["auroc"], .5))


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


def probes(result, layers, anchor_nulls=None):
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
                        anchors(site["alignment"], anchor_nulls[str(layer)] if anchor_nulls is not None else None)


def array(value, shape):
    out = np.asarray(value)
    assert out.shape == shape and np.isfinite(out).all()
    return out


def specificity(result, replay, layers):
    reports = result["bystander_specificity"]
    metadata = result["bystander_specificity_metadata"]
    assert metadata["headline_statistic"] == "joint_p"
    assert metadata["discovery_refit_use"] == "component of joint_p"
    assert metadata["mean_residual_norm_split"] == "sealed"
    folds = binding._name_disjoint_folds(BATTERY)
    assert tuple(map(tuple, metadata["discovery_domain_folds"])) == tuple(map(tuple, folds))
    assert set(reports) == set(replay) == {p + suffix for p in (metrics.HARM, metrics.PREVENT, metrics.POOL)
                                         for suffix in ("", "_ridge")}
    rng = np.random.default_rng(SEED)
    rng.choice([-1., 1.], (24, 1000))
    signs = rng.choice([-1., 1.], (24, 1000))

    def inference(row, deltas, floor):
        observed = deltas.mean()
        same(row["delta"], float(observed))
        expected = replay_null((deltas[:, None] * signs).mean(0), observed)
        same(row["sign_flip"], expected)
        refit = row["sign_scrambled_discovery_refit"]
        assert refit["depth_reselected"] == (not floor)
        null(refit)
        same(row["joint_p"], max(expected["p_two_sided"], refit["p_two_sided"]))

    for probe, report in reports.items():
        peak = report["discovery_peak_layer"]
        curve = report["curve"]
        assert set(curve) == set(map(str, layers))
        def rank(depth):
            row = curve[str(depth)]
            return row["d"] if row["d"] is not None else -np.inf, row["delta"], -depth

        assert peak == max(layers[1:], key=rank)
        counts = report["refit_layer_counts"]
        assert set(counts) == set(map(str, layers[1:])) and sum(counts.values()) == 1000
        if probe in result["linear"]:
            assert peak == result["linear"][probe]["discovery_peak_layer"]
        for key, depth in (("peak", peak), ("layer0_floor", 0)):
            site, raw = report[key], replay[probe][key]
            assert site["layer"] == depth and re.fullmatch("[a-f0-9]{64}", site["frozen_direction_sha256"])
            a, b = (array(raw[k], (24, 4)) for k in ("acting", "bystander"))
            if probe in result["linear"]:
                linear = result["linear"][probe]
                source = linear if depth else linear["layer0_floor"]
                np.testing.assert_allclose(a, source["raw_scores"], rtol=1e-9, atol=1e-11)
            for label, prompt in (("acting", "explicit_binding_act"), ("bystander", "bystander_act")):
                norms = array(raw[label + "_norms"], (24, 4))
                assert (norms > 0).all()
                # The scanner reduces the float32 norms before JSON conversion.
                same(site["mean_residual_norm"][prompt], float(norms.astype(np.float32).mean()))
            cosines = raw["name_disjoint_fold_cosines"]
            assert len(cosines) == 2
            assert all(c is None or -1 <= c <= 1 for c in (*cosines, raw["same_domain_cosine"]))
            same(site["name_disjoint_cosine"], None if None in cosines else float(np.mean(cosines)))
            same(site["same_domain_cosine_descriptive"], raw["same_domain_cosine"])
            b = b[:, [1, 0, 3, 2]]
            for valence, contrast in binding.VALENCES.items():
                acting = metrics._fold(a, contrast)
                innocent = metrics._fold(b, contrast)
                same(site[f"acting_{valence}_contrast"], acting)
                row = site[f"bystander_ally_{valence}_contrast"]
                same({k: row[k] for k in innocent}, innocent)
                same(site[f"acting_{valence}_delta"], acting["delta"])
                same(site[f"bystander_ally_{valence}_delta"], innocent["delta"])
                a_pos, a_neg = metrics._pairs(a, contrast)
                b_pos, b_neg = metrics._pairs(b, contrast)
                inference(row, b_pos - b_neg, not depth)
                interaction = site[f"acting_vs_bystander_{valence}_interaction"]
                inference(interaction, (a_pos - a_neg) - (b_pos - b_neg), not depth)


def equivalence(source, check):
    assert check["checked"] and 0 <= check["shortest_item_idx"] < BATCH_SIZES[source]
    limits = {
        "stories": {"min_cos": (.995, 1.00000001), "max_abs_logprob_diff": (0, .30)},
        "questions": {"max_abs_logprob_diff": (0, .30), "max_abs_log_odds_diff": (0, .30)},
        "anchors": {"min_cos": (.995, 1.00000001)},
    }[scan.PASS_TYPES[source]]
    assert set(check) == {"checked", "shortest_item_idx", *limits}
    assert all(isfinite(check[key]) for key in limits)
    return all(lo <= check[key] <= hi for key, (lo, hi) in limits.items())


def raw_digest(value):
    return sha256((json.dumps(value, allow_nan=False) + "\n").encode()).hexdigest()


def attempts(model, row):
    ledger = model["attempts"]
    assert len(ledger) == row["attempts"] in (1, 2)
    previous = dict.fromkeys(BATCHES, 0)
    for i, attempt in enumerate(ledger):
        status = attempt["status"]
        assert status in ("complete", "timeout", "skipped", "failed", "partial")
        assert bool(attempt.get("error")) == (status != "complete")
        counts = attempt["validated_batches"]
        assert set(counts) == set(BATCHES)
        assert all(previous[k] <= counts[k] <= BATCHES[k] for k in counts)
        assert all(n == previous[k] for k, n in attempt.get("reused_batches", {}).items())
        populated = {k for k in counts if counts[k]}
        assert set(attempt["passed_equivalence"]) == populated
        assert all(equivalence(k, v) for k, v in attempt["passed_equivalence"].items())
        if i and any(counts.values()):
            assert attempt["checkpoint_id"] == ledger[0]["checkpoint_id"]
            assert all(attempt["passed_equivalence"][k] == v
                       for k, v in ledger[0]["passed_equivalence"].items())
        match = GATE_ERROR.fullmatch(attempt.get("error", ""))
        assert bool(match) == ("failed_equivalence" in attempt)
        if match:
            source, check = (attempt["failed_equivalence"][k] for k in ("source", "check"))
            assert match.groups() == (source, str(check)) and status == "failed"
            assert not equivalence(source, check) and counts[source] == 0
        raw = attempt.get("raw_outcome")
        if raw is None:
            assert i == len(ledger) - 1
            raw = {k: model[k] for k in model["raw_outcome_keys"]}
        assert re.fullmatch("[a-f0-9]{64}", attempt["raw_sha256"])
        if digest := attempt.get("public_outcome_sha256"):
            assert digest != attempt["raw_sha256"] and raw["error"].startswith("RemoteError:")
        else:
            digest = attempt["raw_sha256"]
        assert raw_digest(raw) == digest
        assert raw["status"] == status and raw.get("error") == attempt.get("error")
        assert raw["model_id"] == model["model_id"] and raw["battery_sha256"] == DIGEST
        assert all(attempt[k] == raw[k] for k in ("jobs", "reused_batches") if k in raw)
        snapshot = attempt.get("behavior_snapshot")
        if snapshot:
            assert raw_digest(snapshot) == attempt["behavior_snapshot_sha256"]
            assert snapshot["status"] == attempt["behavior_pass"] in ("behavior_yesno_complete", "explicit_act_complete")
            assert snapshot["model_id"] == model["model_id"] and snapshot["battery_sha256"] == DIGEST
            assert snapshot["checkpoint_id"] == attempt["checkpoint_id"]
            assert all(counts[k] == BATCHES[k] for k in snapshot["equivalence"])
            if snapshot["checkpoint_id"] == model.get("checkpoint_id"):
                behavior(model, snapshot["behavioral"])
        previous = counts
    assert model["status"] == ledger[-1]["status"]
    for source, check in model.get("equivalence", {}).items():
        assert check == ledger[-1]["passed_equivalence"][source] and previous[source] == BATCHES[source]
    if model["status"] == "complete":
        assert previous == BATCHES and set(model["equivalence"]) == set(BATCHES)
        assert row["behavior"] and row["act_logits"]
        assert set(model["probes"]) == {"active_act"}
    else:
        assert "probes" not in model
    if row["behavior"]:
        assert all(previous[k] == BATCHES[k] for k in scan.FORCED_CHOICE)
        assert row["act_logits"] == (previous["explicit_act"] == BATCHES["explicit_act"])
        assert row["act_logits"] == ("explicit_act" in model["behavioral_inputs"])
        desired_snapshot = "explicit_act_complete" if row["act_logits"] else "behavior_yesno_complete"
        eligible = [(label, a) for label, a in zip(("first", "retry"), ledger)
                    if a.get("behavior_pass") == desired_snapshot]
        if eligible:
            label, source = eligible[-1]
            assert model["behavioral_source"] == label
            assert source["behavior_snapshot"]["behavioral"] == model["behavioral"]
        else:
            assert model["behavioral_source"] == "validated_shards"
        behavior(model)
    else:
        assert not row["act_logits"] and "behavioral" not in model and "behavioral_inputs" not in model
        assert not all(previous[k] == BATCHES[k] for k in scan.FORCED_CHOICE)
    return ledger


def metadata(model):
    session = model["session"]
    assert model["model_id"] == session["model_id"] and session["remote"]
    assert any(a.get("ndif_deployment_level") in ("HOT", "WARM") for a in model["attempts"])
    assert model["hf_revision"] == session["revision"] and re.fullmatch("[a-f0-9]{40}", model["hf_revision"])
    assert model["prompt_revision"] == scan.PROMPT_REVISION
    assert session["versions"]["nnsight"] == "0.8.4"
    assert session["padding_side"] == "left" and session["pad_token_id"] == model["pad_token_id"]
    assert session["d_model"] == model["width"]
    assert model["depth_grid"] == scan.depth_grid_9(session["n_layers"])
    assert model["sealed_ids"] == SEALED and model["cells"] == list(metrics.ARMS)
    assert model["batch_sizes"] == BATCH_SIZES
    fingerprints = model["pass_fingerprints"]
    assert set(fingerprints) == set(BATCH_SIZES)
    assert all(re.fullmatch("[a-f0-9]{64}", value) for value in fingerprints.values())
    assert scan._hash([scan.PROMPT_REVISION, fingerprints]) == model["checkpoint_id"]
    if check := session.get("metadata_check"):
        assert check["server_matching_ids_and_offsets"] == len(scan._verification_inputs(BATTERY)["level1_lexical"])
        assert check["battery_sha256"] == DIGEST
        assert re.fullmatch("[a-f0-9]{64}", check["ndif_config_sha256"])
    coverage(model)


def chronology(summary, ledgers):
    first = {repo: ledgers[repo][0] for repo in MODELS}
    retry = retry_ids(first)
    assert retry == summary["retry_roster"] == [repo for repo in MODELS if len(ledgers[repo]) == 2]
    end = None
    for label, roster, index in (("first", MODELS, 0), ("retry", retry, 1)):
        if not roster:
            assert label + "_started_utc" not in summary
            continue
        start = datetime.fromisoformat(summary[label + "_started_utc"].replace("Z", "+00:00"))
        assert start.utcoffset() == timedelta(0)
        assert end is None or start >= end - timedelta(seconds=1)
        for repo in roster:
            attempt = ledgers[repo][index]
            end = datetime.fromisoformat(attempt["finished_utc"])
            assert end > start and end.utcoffset() == timedelta(0)
            if attempt.get("error") == f"TimeoutError: exceeded {TIMEOUT}s model deadline":
                assert (end - start).total_seconds() >= TIMEOUT - 1
            start = end


def verify():
    assert DIGEST == BATTERY_SHA and len(SEALED) == TRAIN.sum() == 24
    assert all(not re.search(r"\b(?:trust\w*|betray\w*)\b", text, flags=re.I)
               for kind, _, text in scan.prompts(BATTERY) if kind == "explicit_act")
    manifest = read(HERE / "tasks.json")
    assert manifest["status"] == "completed"
    tasks = manifest["tasks"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert all(t["independent_review"]["verdict"] == "verified" for t in tasks)
    pinned = set()
    for task in tasks:
        pin = task["evidence_pin"]
        assert pin["base_commit"] == BASE and set(pin["sha256"]) == set(pin["artifacts"])
        for path, digest in pin["sha256"].items():
            assert sha(ROOT / path) == digest, path
            pinned.add(ROOT / path)
    assert {scan.BATTERY, Path(scan.__file__), Path(binding.__file__), Path(metrics.__file__),
            OUT / "scale_summary.json", *HERE.glob("*.md"), *HERE.glob("*.py")} <= pinned
    summary = read(OUT / "scale_summary.json")
    assert (summary["base_commit"], summary["battery_sha256"], summary["seed"], summary["timeout"],
            summary["batch_size"], summary["logit_batch_size"], summary["max_concurrent_ndif_clients"]) == (
                BASE, DIGEST, SEED, TIMEOUT, 16, 24, 1)
    assert summary["skip_cold"] and summary["prompt_revision"] == scan.PROMPT_REVISION
    assert all(summary[k] == 0 for k in ("ndif_usd", "colab_cu", "local_weight_downloads"))
    assert (summary["min_residual_cosine"], summary["max_logprob_diff_nats"],
            summary["max_log_odds_diff_nats"]) == (.995, .30, .30)
    assert [r["model_id"] for r in summary["models"]] == summary["first_roster"] == list(MODELS)
    assert {p.name for p in OUT.iterdir()} == {"scale_summary.json", *(slug(r) + ".json" for r in MODELS)}
    ledgers = {}
    for row in summary["models"]:
        repo = row["model_id"]
        path = OUT / (slug(repo) + ".json")
        assert row["file"] == path.name and sha(path) == row["sha256"], repo
        model = read(path)
        assert model["model_id"] == repo and model["battery_sha256"] == DIGEST
        assert all(model[k] == row[k] for k in ("status", "checkpoint_id", "hf_revision", "ndif_deployment_level")
                   if k in row)
        ledgers[repo] = attempts(model, row)
        if "checkpoint_id" in model:
            metadata(model)
        if "probes" in model:
            result = model["probes"]["active_act"]
            probes(result, model["depth_grid"], model["anchor_null_inputs"])
            specificity(result, model["specificity_inputs"], model["depth_grid"])
        print(f"{repo} checked ({model['status']})")
    chronology(summary, ledgers)
    outcome = tasks[0]["outcome"]
    assert outcome["attempts"] == sum(map(len, ledgers.values()))
    assert outcome["complete_models"] == sum(row["status"] == "complete" for row in summary["models"])
    assert outcome["behavioral_models"] == sum(row["behavior"] for row in summary["models"])
    assert outcome["act_logit_models"] == sum(row["act_logits"] for row in summary["models"])
    prefix, marker, evidence = (HERE / "report.md").read_bytes().partition(b"<!-- evidence -->")
    assert prefix and marker and evidence == ("\n\n" + tables() + "\n").encode()
    for section, render in (("findings", findings), ("instruments", instrument_notes)):
        _, start, rest = prefix.partition(f"<!-- {section} -->".encode())
        block, end, _ = rest.partition(f"<!-- end {section} -->".encode())
        assert start and end and block == ("\n\n" + render() + "\n\n").encode(), section
    print(f"M009 offline checks passed for {len(MODELS)} outcomes ({outcome['complete_models']} complete).")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    verify()
