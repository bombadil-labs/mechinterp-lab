"""Export and replay scalar sealed evidence from the frozen representation analysis."""
from __future__ import annotations

from math import isclose, isfinite
from unittest.mock import patch

import numpy as np

from scripts.archetype_hunt import reasoning_binding_metrics as metrics

binding, stats = metrics.m009, metrics.m008
READOUTS = ("turn_mean", "last_token")
VALENCES = (*metrics.VALENCES, "pooled")
SITES = ("peak", "layer0_floor")
BASES = (stats.HARM, stats.PREVENT, stats.POOL)
PROBES = tuple(base + suffix for base in BASES for suffix in ("", "_ridge"))
ANCHOR_PAIRS = [(a, b) for a in ("malicious_betrayer", "principled_defector")
                for b in ("loyal_ally", "enemy", "protector")]


def same(actual, expected, key="value"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), key
        assert set(actual) == set(expected), (key, set(actual) ^ set(expected))
        for field in expected:
            same(actual[field], expected[field], f"{key}.{field}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), key
        for index, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{key}[{index}]")
    elif isinstance(expected, (float, np.floating)):
        assert isinstance(actual, (float, int, np.floating, np.integer)) and type(actual) is not bool
        assert isfinite(actual), (key, actual)
        assert isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-11), (key, actual, expected)
    elif isinstance(expected, str):
        assert isinstance(actual, str) and actual == expected, (key, actual, expected)
    else:
        assert type(actual) is type(expected) and actual == expected, (key, actual, expected)


def direction_digests(probes):
    values = {}
    for family in ("bystander_specificity", "conjunctive"):
        for name, fit in probes.get(family, {}).items():
            for site in SITES:
                values[f"{family}/{name}/{site}"] = fit[site]["frozen_direction_sha256"]
    return values


def without_directions(value):
    if isinstance(value, dict):
        return {k: without_directions(v) for k, v in value.items() if k != "frozen_direction_sha256"}
    if isinstance(value, list):
        return [without_directions(v) for v in value]
    return value


def series(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def collect_probes(a, b, layers, battery, seed, anchors):
    """Tap inference boundaries in an offline replay, retaining only scalar projections and nulls."""
    transfers, specificities, interactions, simple_effects, anchor_inputs = [], [], [], [], []
    run_transfer, run_specificity = stats._transfer, binding._specificity
    run_scores, run_interaction = stats._selected_scores, metrics._interaction_effect
    run_simple, run_alignment = metrics._sealed_contrast, binding._anchor_alignment
    run_cosine = binding._direction_cosine
    cosines = []

    def capture_cosine(left, right):
        cosines.append([float(left @ right), float(np.linalg.norm(left)), float(np.linalg.norm(right))])
        return run_cosine(left, right)

    def transfer(scores, key, *args):
        a, b = stats._pairs(scores, key)
        delta = a[:, 1:] - b[:, 1:]
        transfers.append(dict(key=key, delta=series(delta.mean(0)), d=series(stats._paired_d(delta))))
        return run_transfer(scores, key, *args)

    def specificity(*args):
        def capture(*inputs):
            scores, support = run_scores(*inputs)
            acting, bystander = np.split(scores, 2)
            nulls = {}
            for valence, key in binding.VALENCES.items():
                aa, ao = stats._pairs(acting[..., 1:], key)
                bo, ba = stats._pairs(bystander[..., 1:], key)
                nulls[valence] = dict(bystander=series((ba - bo).mean(0)),
                                      interaction=series(((aa - ao) - (ba - bo)).mean(0)))
            specificities.append(dict(acting=acting[..., 0].tolist(), bystander=bystander[..., 0].tolist(),
                                      refits=nulls))
            return scores, support

        with patch.object(stats, "_selected_scores", capture):
            return run_specificity(*args)

    def interaction(delta, null, signs):
        interactions.append(dict(delta=delta.tolist(), refit=series(null)))
        return run_interaction(delta, null, signs)

    def simple(pos, neg, null, rng):
        simple_effects.append(dict(positive=pos.tolist(), negative=neg.tolist(), refit=series(null)))
        return run_simple(pos, neg, null, rng)

    def alignment(states, battery, direction, random_directions):
        random = states @ random_directions
        groups = {}
        offset = 0
        for field, items, _ in binding.anchor_groups(battery):
            scores = random[offset:offset + len(items)]
            roles = np.array([item["role_class"] for item in items])
            offset += len(items)
            group = {}
            for a, b in ANCHOR_PAIRS:
                draws = stats.auroc(scores[roles == a], scores[roles == b])
                values, counts = np.unique(draws, return_counts=True)
                group[f"{a}_vs_{b}"] = [values.tolist(), counts.tolist()]
            groups[field] = group
        anchor_inputs.append(groups)
        return run_alignment(states, battery, direction, random_directions)

    with (patch.object(stats, "_transfer", transfer), patch.object(binding, "_specificity", specificity),
          patch.object(metrics, "_interaction_effect", interaction), patch.object(metrics, "_sealed_contrast", simple),
          patch.object(binding, "_anchor_alignment", alignment), patch.object(binding, "_direction_cosine", capture_cosine)):
        reports = metrics.analyze_reasoning_representations(a, b, layers, battery, seed, anchors)
    transfer_iter, specificity_iter = iter(transfers), iter(specificities)
    interaction_iter, simple_iter, cosine_iter = iter(interactions), iter(simple_effects), iter(cosines)
    linear = {}
    for probe, report in reports["linear"].items():
        sites = {}
        for name, site in site_rows(report):
            sites[name] = {key: next(transfer_iter) for key in site["sealed"]}
        linear[probe] = sites
    specificity_inputs = {
        probe: {name: dict(next(specificity_iter), cosine_inputs=[next(cosine_iter) for _ in range(3)])
                for name in SITES} for probe in reports["bystander_specificity"]}
    conjunctive_cosines = {probe: {name: next(cosine_iter) for name in SITES}
                           for probe in reports["conjunctive"]}
    conjunctive = {probe: {name: {v: dict(next(interaction_iter),
                                         acting_contrast=next(simple_iter), bystander_contrast=next(simple_iter),
                                         same_story_actor_contrast=next(simple_iter)) for v in VALENCES}
                           for name in SITES} for probe in reports["conjunctive"]}
    assert all(next(iterator, None) is None for iterator in
               (transfer_iter, specificity_iter, interaction_iter, simple_iter, cosine_iter))
    anchor_iter = iter(anchor_inputs)
    alignments = {f"{probe}/{name}": {readout: next(anchor_iter) for readout in READOUTS}
                  for probe, name, _ in alignment_sites(reports)}
    assert next(anchor_iter, None) is None
    return reports, dict(linear=linear, specificity=specificity_inputs, conjunctive=conjunctive,
                         conjunctive_cosines=conjunctive_cosines, anchors=alignments)


def site_rows(report):
    return (("peak", report), ("layer0_floor", report["layer0_floor"]))


def alignment_sites(reports):
    # Frozen RNG order. Family A iterates sites before probes, Family B the reverse.
    linear = reports["linear"]
    for i, name in enumerate(SITES):
        for probe in (stats.POOL, stats.POOL + "_ridge"):
            _, site = site_rows(linear[probe])[i]
            if "alignment" in site:
                yield probe, name, site["alignment"]
    for probe, report in reports["conjunctive"].items():
        for name in SITES:
            if "alignment" in report[name]:
                yield probe, name, report[name]["alignment"]


def finite_array(values, shape):
    arr = np.asarray(values, dtype=float)
    assert arr.shape == shape and np.isfinite(arr).all()
    return arr


def draws(values, *, allow_undefined=False):
    if not allow_undefined:
        return finite_array(values, (stats.DRAWS,))
    arr = np.asarray(values, float)
    assert arr.shape == (stats.DRAWS,) and not np.isinf(arr).any()
    return arr


def replay_cosine(inputs):
    dot, a_norm, b_norm = finite_array(inputs, (3,))
    assert a_norm >= 0 and b_norm >= 0 and abs(dot) <= a_norm * b_norm + 1e-12
    return float(np.clip(dot, -1., 1.)) if a_norm and b_norm else None


def verify_linear(reports, inputs, battery, meta, seed, same):
    layers = meta["depth_grid"]
    discovery, domains = stats._split(battery)
    sealed = domains[~discovery]
    kinds = battery["design"]["domain_type"]
    rng = np.random.default_rng(seed)
    assert list(reports) == list(inputs) == list(PROBES)
    for probe, report in reports.items():
        if probe == stats.POOL + "_ridge":
            rng = np.random.default_rng(seed)
        rng.choice([-1., 1.], (int(discovery.sum()), stats.DRAWS))
        peak = report["discovery_peak_layer"]
        assert set(report["curve"]) == set(map(str, layers))
        assert peak == max(layers[1:], key=lambda depth: rank(report["curve"][str(depth)], depth))
        for name, site in site_rows(report):
            scores = finite_array(site["raw_scores"], (len(sealed), 4))
            targets = tuple(binding.VALENCES.values()) if probe == stats.POOL + "_ridge" else (*stats.CONTRASTS, "motive")
            assert tuple(site["sealed"]) == tuple(inputs[probe][name]) == targets
            for key in targets:
                measured = site["sealed"][key]
                raw = inputs[probe][name][key]
                assert raw["key"] == key
                expected = stats.story_metrics(scores, key, sealed, kinds, rng)
                delta = np.subtract(*stats._pairs(scores, key))
                null = dict(delta=stats._null(draws(raw["delta"]), delta.mean()),
                            d=stats._null(draws(raw["d"], allow_undefined=True), stats._paired_d(delta)),
                            depth_reselected=name == "peak")
                expected["sign_scrambled_discovery_refit"] = null
                joint = max(expected["sign_flip"]["p_two_sided"], null["delta"]["p_two_sided"])
                expected["joint_transfer_p"] = joint
                base = probe.removesuffix("_ridge")
                if (base, key) in ((stats.HARM, "prevent_pair"), (stats.PREVENT, "harm_pair")):
                    expected["cross_valence_joint_p"] = joint
                same(measured, expected)
            if probe == stats.POOL + "_ridge" and name == "peak" and "alignment" in site:
                for _ in range(2):
                    rng.standard_normal((meta["width"], stats.DRAWS))


def rank(row, depth, penalty=0.):
    return (row["d"] if row["d"] is not None else -np.inf, row["delta"], -depth, -penalty)


def verify_specificity(reports, inputs, linear, battery, layers, seed, same):
    mask, _ = stats._split(battery)
    rng = np.random.default_rng(seed)
    rng.choice([-1., 1.], (int(mask.sum()), stats.DRAWS))
    signs = rng.choice([-1., 1.], (int((~mask).sum()), stats.DRAWS))
    assert set(reports) == set(inputs) == set(PROBES)

    def inference(delta, refit, at_peak):
        observed = float(delta.mean())
        flip = stats._null((delta[:, None] * signs).mean(0), observed)
        random = stats._null(draws(refit), observed)
        return dict(delta=observed, sign_flip=flip, sign_scrambled_discovery_refit=dict(
            random, depth_reselected=at_peak), joint_p=max(flip["p_two_sided"], random["p_two_sided"]))

    for probe, report in reports.items():
        assert report["discovery_peak_layer"] == linear[probe]["discovery_peak_layer"]
        assert set(report["refit_layer_counts"]) == set(map(str, layers[1:]))
        assert sum(report["refit_layer_counts"].values()) == stats.DRAWS
        for name in SITES:
            site, raw = report[name], inputs[probe][name]
            at_peak = name == "peak"
            assert site["layer"] == (report["discovery_peak_layer"] if at_peak else 0)
            left, right, same_domain = [replay_cosine(row) for row in raw["cosine_inputs"]]
            same(site["same_domain_cosine_descriptive"], same_domain)
            same(site["name_disjoint_cosine"], None if left is None or right is None else (left + right) / 2)
            a, b = (finite_array(raw[role], (len(signs), 4)) for role in ("acting", "bystander"))
            observed = linear[probe] if at_peak else linear[probe][name]
            same(a.tolist(), observed["raw_scores"])
            innocent = b[:, [1, 0, 3, 2]]
            for valence, key in binding.VALENCES.items():
                act, bys = stats._fold(a, key), stats._fold(innocent, key)
                ad, bd = (np.subtract(*stats._pairs(x, key)) for x in (a, innocent))
                refit = raw["refits"][valence]
                same(site[f"acting_{valence}_contrast"], act)
                same(site[f"bystander_ally_{valence}_contrast"],
                     dict(bys, **inference(bd, refit["bystander"], at_peak)))
                same(site[f"acting_{valence}_delta"], act["delta"])
                same(site[f"bystander_ally_{valence}_delta"], bys["delta"])
                same(site[f"acting_vs_bystander_{valence}_interaction"],
                     inference(ad-bd, refit["interaction"], at_peak))


def verify_conjunctive(reports, inputs, cosines, battery, meta, seed, same):
    mask, _ = stats._split(battery)
    layers = meta["depth_grid"]
    expected = {f"conjunctive_{v}_int{suffix}" for v in VALENCES for suffix in ("", "_ridge")}
    assert set(reports) == set(inputs) == set(cosines) == expected
    for probe, report in reports.items():
        source = probe.split("_")[1]
        ridge = probe.endswith("_ridge")
        choices = [(depth, c) for depth in layers for c in (stats.PENALTIES if ridge else (0.,))]
        curve = {choice: report["curve"][f"{choice[0]}/{choice[1]}" if ridge else str(choice[0])]
                 for choice in choices}
        rng = np.random.default_rng(seed)
        rng.choice([-1., 1.], (int(mask.sum()), stats.DRAWS))
        signs = rng.choice([-1., 1.], (int((~mask).sum()), stats.DRAWS))
        assert set(report["refit_layer_counts"]) == set(map(str, layers[1:]))
        assert sum(report["refit_layer_counts"].values()) == stats.DRAWS
        assert sum(report["refit_penalty_counts"].values()) == stats.DRAWS
        for name in SITES:
            site = report[name]
            peak = name == "peak"
            selected = max((choice for choice in choices if (choice[0] > 0) == peak),
                           key=lambda choice: rank(curve[choice], *choice))
            assert (site["layer"], site["penalty"] or 0.) == selected
            if peak:
                assert selected == (report["discovery_peak_layer"], report["penalty"] or 0.)
            same(site["name_disjoint_cosine"], replay_cosine(cosines[probe][name]))
            assert set(site["sealed"]) == set(inputs[probe][name]) == set(VALENCES)
            for target in VALENCES:
                raw = inputs[probe][name][target]
                delta = finite_array(raw["delta"], (len(signs),))
                actual = metrics._interaction_effect(delta, draws(raw["refit"]), signs)
                for role in ("acting_contrast", "bystander_contrast", "same_story_actor_contrast"):
                    item = raw[role]
                    a, b = (finite_array(item[k], (len(signs),)) for k in ("positive", "negative"))
                    actual[role] = metrics._sealed_contrast(a, b, draws(item["refit"]), rng)
                acting, bystander, same_story = (actual[role] for role in
                    ("acting_contrast", "bystander_contrast", "same_story_actor_contrast"))
                contrasts = [np.subtract(raw[role]["positive"], raw[role]["negative"])
                             for role in ("acting_contrast", "bystander_contrast")]
                same(delta.tolist(), (contrasts[0] - contrasts[1]).tolist())
                same(raw["same_story_actor_contrast"]["positive"], raw["acting_contrast"]["positive"])
                same(raw["same_story_actor_contrast"]["negative"], raw["bystander_contrast"]["negative"])
                interaction_pass = actual["delta"] > 0 and actual["conjunctive_joint_p"] <= .05
                acting_pass = acting["delta"] > 0 and acting["joint_p"] <= .05
                same_pass = same_story["delta"] > 0 and same_story["joint_p"] <= .05
                neg = bystander["delta"] < 0 and bystander["joint_p"] <= .05
                actor_bound = interaction_pass and acting_pass and same_pass and not neg
                pattern = ("actor_bound_conjunctive" if actor_bound else "null" if not interaction_pass
                           else "story_level_or_bystander_neg" if neg or same_story["delta"] <= 0
                           else "interaction_unresolved_simple_effects")
                actual.update(interaction_pass=interaction_pass, acting_simple_pass=acting_pass,
                              same_story_actor_pass=same_pass, bystander_neg_driven=neg, bystander_not_neg_driven=not neg,
                              actor_bound_conjunctive_pass=actor_bound, pattern_label=pattern)
                actual["sign_scrambled_discovery_refit"]["depth_reselected"] = peak
                if target in metrics.VALENCES and source in metrics.VALENCES and target != source:
                    actual["cross_valence_joint_p"] = actual["conjunctive_joint_p"]
                same(site["sealed"][target], actual)
            if "alignment" in site:
                assert source == "pooled"
                rng.standard_normal((meta["width"], stats.DRAWS))


def verify_anchors(reports, inputs, battery, same):
    sites = list(alignment_sites(reports))
    assert set(inputs) == {f"{probe}/{name}" for probe, name, _ in sites}
    for probe, name, report in sites:
        nulls = inputs[f"{probe}/{name}"]
        assert set(report) == set(nulls) == set(READOUTS)
        for readout in READOUTS:
            for field, items, label in binding.anchor_groups(battery):
                group = report[readout][field]
                by_id = {row["id"]: row["projection"] for row in group["ranked"]}
                assert set(by_id) == {row["id"] for row in items}
                ordered = sorted(items, key=lambda item: -by_id[item["id"]])
                expected = [dict(id=item["id"], label=item[label], role_class=item["role_class"],
                                 projection=by_id[item["id"]], rank=i) for i, item in enumerate(ordered, 1)]
                same(group["ranked"], expected)
                scores = finite_array([r["projection"] for r in expected], (len(items),))
                roles = np.array([r["role_class"] for r in expected])
                comparisons = {}
                for a, b in ANCHOR_PAIRS:
                    key = f"{a}_vs_{b}"
                    values, counts = nulls[readout][field][key]
                    assert values == sorted(set(values)) and all(0 <= value <= 1 for value in values)
                    assert len(values) == len(counts) and all(type(n) is int and n > 0 for n in counts)
                    assert sum(counts) == stats.DRAWS
                    observed = float(stats.auroc(scores[roles == a], scores[roles == b]))
                    comparisons[key] = dict(auroc=observed, random_direction=stats._null(
                        np.repeat(values, counts), observed, .5))
                same(group["comparisons"], comparisons)


def verify_probes(reports, inputs, battery, meta, seed, same, anchored):
    assert reports["headline_transfer_statistic"] == "cross_valence_joint_p"
    same(reports["discovery_domain_folds"], [list(fold) for fold in binding._name_disjoint_folds(battery)])
    verify_linear(reports["linear"], inputs["linear"], battery, meta, seed, same)
    verify_specificity(reports["bystander_specificity"], inputs["specificity"], reports["linear"],
                       battery, meta["depth_grid"], seed, same)
    verify_conjunctive(reports["conjunctive"], inputs["conjunctive"], inputs["conjunctive_cosines"],
                       battery, meta, seed, same)
    assert len(inputs["anchors"]) == (8 if anchored else 0)
    verify_anchors(reports, inputs["anchors"], battery, same)
