"""Capture and replay scalar evidence from the frozen M013 representation probes."""
from __future__ import annotations

from collections import Counter
from math import isclose
import re
from unittest.mock import patch

import numpy as np

from scripts.archetype_hunt import underdog_metrics as metrics

SITES = ("peak", "layer0_floor")
METHODS = ("mean_diff", "ridge")


def without_direction_hashes(value):
    if isinstance(value, dict):
        return {k: without_direction_hashes(v) for k, v in value.items() if k != "frozen_direction_sha256"}
    return value


def same(actual, expected, key="value"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), key
        for field in expected:
            same(actual[field], expected[field], f"{key}.{field}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), key
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{key}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        assert type(actual) in (float, int) and isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10), (
            key, actual, expected)
    else:
        assert type(actual) == type(expected) and actual == expected, (key, actual, expected)


def finite(values, shape):
    array = np.asarray(values, dtype=float)
    assert array.shape == shape and np.isfinite(array).all(), (array.shape, shape)
    return array


def collect(states, layers, battery, anchors, seed):
    """Keep sealed scores, selected refit nulls and sufficient statistics for ablations."""
    evidence = dict(paired=[], scores=[], alignment=[], decomposition=[], selections=[], rbf_support=[])
    original_paired, original_auc = metrics._paired, metrics._pair_auc
    original_align, original_decomp = metrics._alignment, metrics._decomposition
    original_select, original_floor = metrics._select, metrics._floor_selection
    original_rbf = metrics._rbf_fits
    discovery, _ = metrics._split(battery)

    def paired(delta, signs, refit=None):
        evidence["paired"].append(dict(delta=delta.tolist(), refit=None if refit is None else refit.tolist()))
        return original_paired(delta, signs, refit)

    def auc(scores, key):
        evidence["scores"].append(dict(target=key, cells=scores.tolist()))
        return original_auc(scores, key)

    def select(curve):
        chosen = original_select(curve)
        if len(chosen) > 1:
            evidence["selections"].append(chosen.tolist())
        return chosen

    def floor(curve):
        chosen = original_floor(curve)
        evidence["selections"].append(chosen.tolist())
        return chosen

    def rbf_fits(train, target, signs, penalties):
        for result in original_rbf(train, target, signs, penalties):
            if len(train) == discovery.sum() and len(target) == (~discovery).sum():
                c, _, support, coordinates = result
                evidence["rbf_support"].append(dict(C=float(c), support=support.tolist(),
                                                    coordinates=coordinates.tolist()))
            yield result

    def alignment(anchors, battery, j, direction, seed, draws):
        if anchors is None:
            return None
        rng = np.random.default_rng(seed)
        random_axes = metrics._unit(rng.standard_normal((len(direction), draws)))
        axes = np.column_stack((direction, random_axes))
        inputs = {}
        for k, readout in enumerate(metrics.ANCHOR_SPANS):
            scores = anchors[:, j, k] @ axes
            histograms = {}
            for level, name, pos, neg, _ in metrics._anchor_groups(battery):
                aucs = metrics.auroc(scores[pos, 1:], scores[neg, 1:])
                values, counts = np.unique(aucs, return_counts=True)
                histograms[f"{level}/{name}"] = [values.tolist(), counts.tolist()]
            inputs[readout] = dict(projections=scores[:, 0].tolist(), random_auroc=histograms)
        evidence["alignment"].append(inputs)
        return original_align(anchors, battery, j, direction, seed, draws)

    def decomposition(train, sealed, layers, probe, directions, anchors, battery, seed, draws):
        for site, direction in directions.items():
            j = layers.index(probe[site]["layer"])
            keys = ("v_status", "v_outcome", "conjunctive_int", "pooled_underdog")
            means = np.stack([metrics._effect(train[:, :, j], k).mean(0) for k in keys], axis=1)
            axes = metrics._unit(means[:, :3])
            component_error = means[:, 3] - (means[:, :3] * [2/3, 2/3, 1/3]).sum(1)
            evidence["decomposition"].append(dict(
                gram=(means.T @ means).tolist(), ablation_cosines=(direction @ axes).tolist(),
                direction_norm_sq=float(direction @ direction),
                reconstruction_error_sq=float(component_error @ component_error)))
        return original_decomp(train, sealed, layers, probe, directions, anchors, battery, seed, draws)

    with (patch.object(metrics, "_paired", paired), patch.object(metrics, "_pair_auc", auc),
          patch.object(metrics, "_alignment", alignment), patch.object(metrics, "_decomposition", decomposition),
          patch.object(metrics, "_select", select), patch.object(metrics, "_floor_selection", floor),
          patch.object(metrics, "_rbf_fits", rbf_fits)):
        report = metrics.analyze_underdog_representations(states, layers, battery, anchors=anchors, seed=seed)
    return report, evidence


def anchor_replay(inputs, battery):
    n = len(battery["level1_lexical"]) + 2 * len(battery["level2_canonical"])
    assert inputs.keys() == set(metrics.ANCHOR_SPANS)
    report = {}
    for readout, raw in inputs.items():
        scores = finite(raw["projections"], (n,))
        groups = list(metrics._anchor_groups(battery))
        assert set(raw["random_auroc"]) == {f"{level}/{name}" for level, name, *_ in groups}
        report[readout] = {}
        for level, name, pos, neg, exploratory in groups:
            vals, counts = raw["random_auroc"][f"{level}/{name}"]
            assert vals == sorted(set(vals)) and all(0 <= v <= 1 for v in vals)
            assert len(vals) == len(counts) and all(type(n) is int and n > 0 for n in counts)
            assert sum(counts) == metrics.DRAWS
            observed = float(metrics.auroc(scores[pos], scores[neg]))
            report[readout].setdefault(level, {})[name] = dict(
                auroc=observed, exploratory=exploratory,
                random_direction=metrics._null(np.repeat(vals, counts), observed, center=.5))
    return report


def verify_probes(report, evidence, battery, layers, seed, anchored):
    """Rebuild all sealed estimands. Discovery activations and direction hashes need the private audit."""
    assert evidence.keys() == {"paired", "scores", "alignment", "decomposition", "selections", "rbf_support"}
    assert report.keys() == set(metrics.STORY_SPANS)
    streams = {name: iter(values) for name, values in evidence.items()}
    mask, domains = metrics._split(battery)
    n_train, n_test = int(mask.sum()), int((~mask).sum())
    rng = np.random.default_rng(seed)
    ablation_signs = metrics._signs(rng, n_test, metrics.DRAWS)
    rng = np.random.default_rng(seed)
    metrics._signs(rng, n_train, metrics.DRAWS)
    model_signs = metrics._signs(rng, n_test, metrics.DRAWS)

    def check_stats(measured, target, *, at_peak=None):
        raw = next(streams["paired"])
        projected = next(streams["scores"])
        assert projected["target"] == target
        scores = finite(projected["cells"], (n_test, 4))
        delta = finite(raw["delta"], (n_test,))
        # The frozen code projects paired vectors before subtraction in some arms.
        np.testing.assert_allclose(delta, metrics._effect(scores, target), atol=1e-10, rtol=1e-8)
        signs, refits = ablation_signs, None
        if at_peak is not None:
            signs, refits = model_signs, finite(raw["refit"], (metrics.DRAWS,))
        else:
            assert raw["refit"] is None
        rebuilt = metrics._paired(delta, signs, refits)
        rebuilt["auroc"] = metrics._pair_auc(scores, target)
        if at_peak is not None:
            rebuilt["sign_scrambled_discovery_refit"]["depth_reselected"] = at_peak
        if "estimand_status" in measured:
            rebuilt["estimand_status"] = "available"
        same(measured, rebuilt, target)

    def check_alignment(measured):
        same(measured, anchor_replay(next(streams["alignment"]), battery) if anchored else None)

    def selections(probe, penalties):
        assert set(probe["curve"]) == {f"{d}/{c}" for d in layers for c in penalties}
        curve = {}
        for name, row in probe["curve"].items():
            layer, penalty = name.split("/")
            obj = -np.inf if row["objective"] is None else row["objective"]
            curve[(int(layer), float(penalty))] = tuple(np.array([val]) for val in (obj, row["delta"]))
        choices = {}
        for site_name in SITES:
            peak = site_name == "peak"
            site = probe[site_name]
            chosen = finite(next(streams["selections"]), (metrics.DRAWS + 1, 2))
            expected = (metrics._select if peak else metrics._floor_selection)(curve)[0]
            valid = {(d, c) for d, c in curve if (d > 0) == peak}
            assert all(tuple(row) in valid for row in chosen)
            np.testing.assert_array_equal(chosen[0], expected)
            choices[site_name] = chosen
            assert (site["layer"], site["C"] or 0.) == tuple(expected)
            if "refit_layer_counts" in site:
                depth = Counter(chosen[1:, 0].astype(int))
                penalty = Counter(chosen[1:, 1])
                same(site["refit_layer_counts"], {str(d): depth[d] for d in layers})
                same(site["refit_penalty_counts"], {str(c): penalty[c] for c in penalties})
        return choices

    def check_decomposition(rows, pooled):
        raw_sites = [next(streams["decomposition"]) for _ in SITES]
        for site, raw in zip(SITES, raw_sites):
            row = rows[site]
            assert row["layer"] == pooled[site]["layer"]
            gram = finite(raw["gram"], (4, 4))
            np.testing.assert_allclose(gram, gram.T)
            assert np.linalg.eigvalsh(gram).min() >= -1e-10 * max(1, np.max(gram))
            weights = np.array([2/3, 2/3, 1/3])
            axes = ("v_status", "v_outcome", "conjunctive_int")
            same(row["factorial_components"], list(axes))
            same(row["pooled_squared_norm"], float(gram[3, 3]))
            scaled = gram[:3, :3] * np.outer(weights, weights)
            same(row["weighted_component_gram"], scaled.tolist())
            norm_sq = gram[3, 3]
            diag = np.diag(gram)[:3]
            overlaps = np.divide(gram[3, :3] ** 2, diag, out=np.zeros(3), where=diag > 0)
            same(row["fraction_projected_onto_each"],
                 dict(zip(axes, (overlaps / norm_sq).tolist())) if norm_sq else None)
            same(row["squared_reconstruction_error"], raw["reconstruction_error_sq"])
            assert 0 <= raw["reconstruction_error_sq"] <= 1e-12 * max(1, norm_sq)
            same(raw["direction_norm_sq"], pooled[site]["direction_norm"] ** 2)
            cosines = finite(raw["ablation_cosines"], (3,))
            assert set(row["ablations"]) == set(metrics.ABLATIONS)
            for name, axis in metrics.ABLATIONS.items():
                item = row["ablations"][name]
                same(item["retained_squared_norm"], raw["direction_norm_sq"] - cosines[axes.index(axis)] ** 2)
                check_stats(item["sealed"], "pooled_underdog")
                check_alignment(item["alignment"])

    for span in metrics.STORY_SPANS:
        row = report[span]
        assert set(row) == {*metrics.MAIN, "conjunctive_int", "pooled_decomposition", "nonlinear_rbf_int"}
        for key in (*metrics.MAIN, "conjunctive_int"):
            assert row[key].keys() == set(METHODS)
            for method in METHODS:
                probe = row[key][method]
                ridge = method == "ridge"
                selections(probe, metrics.PENALTIES if ridge else (0.,))
                if ridge:
                    assert probe["nested_lodo"].keys() == set(domains[mask])
                for site in SITES:
                    block = probe[site]
                    assert re.fullmatch(r"[a-f0-9]{64}", block["frozen_direction_sha256"])
                    assert 0 <= block["direction_norm"] <= 1 + 1e-12
                    targets = (key, *metrics.SIMPLE) if key == "conjunctive_int" else (key,)
                    assert block["sealed"].keys() == set(targets)
                    for target in targets:
                        check_stats(block["sealed"][target], target, at_peak=site == "peak")
                    if key == "conjunctive_int":
                        same(block["conjunctive_joint_p"], block["sealed"][key]["joint_p"])
                        for field, value in metrics._classify(block["sealed"]).items():
                            same(block[field], value, field)
                for site in SITES:
                    check_alignment(probe[site]["alignment"])
                if key == "pooled_underdog" and not ridge:
                    check_decomposition(row["pooled_decomposition"], probe)
        rbf = row["nonlinear_rbf_int"]
        rbf_choices = selections(rbf, metrics.PENALTIES)
        same(rbf["minimum_kernel_mass"], metrics.MIN_KERNEL_MASS)
        assert rbf["nested_lodo"].keys() == set(domains[mask])
        for site in SITES:
            block = rbf[site]
            support = block["target_kernel_mass_median"]
            assert 0 <= support <= 1
            chosen = rbf_choices[site]
            for d, c in np.unique(chosen, axis=0):
                raw = next(streams["rbf_support"])
                same(raw["C"], float(c))
                masses = finite(raw["support"], (n_test, 4))
                assert np.all((0 <= masses) & (masses <= 1))
                coords = raw["coordinates"]
                assert len(coords) <= metrics.RBF_DIMENSIONS and len(coords) == len(set(coords))
                if np.array_equal((d, c), chosen[0]):
                    same(support, float(np.median(masses)))
                    same(block["coordinates"], coords)
            for target in ("pooled_underdog", "conjunctive_int"):
                measured = block["sealed"][target]
                if support >= metrics.MIN_KERNEL_MASS:
                    check_stats(measured, target, at_peak=site == "peak")
                else:
                    same(measured, dict(estimand_status="underflow_unavailable", auroc=None,
                                        joint_p=None, delta=None, paired_d=None))
    assert all(next(stream, None) is None for stream in streams.values()), "Unused replay inputs"


def anchor_inputs(evidence, span, family, method, *, site="peak"):
    """Locate a Family D capture by the frozen traversal order."""
    ordered = []
    for capture_span in metrics.STORY_SPANS:
        for key in (*metrics.MAIN, "conjunctive_int"):
            for capture_method in METHODS:
                ordered.extend((capture_span, key, capture_method, s) for s in SITES)
                if key == "pooled_underdog" and capture_method == "mean_diff":
                    ordered.extend((capture_span, name, "ablation", s) for s in SITES for name in metrics.ABLATIONS)
    index = ordered.index((span, family, method, site))
    return evidence["alignment"][index]
