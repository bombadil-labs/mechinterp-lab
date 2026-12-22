"""Offline M013 scoring in UW, FW, UL, FL cell order.

All linear and nonlinear selection uses discovery domains. Refit tests assume
quadruplet-level sign exchangeability under their null, jointly across layers.
The reported p-values are per contrast and span, without multiplicity correction.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from scripts.archetype_hunt.betrayer_metrics import DRAWS, auroc
from scripts.archetype_hunt.betrayer_2x2_metrics import _paired_d, _unit
from scripts.archetype_hunt.principled_betrayal_metrics import (
    MIN_KERNEL_MASS, PENALTIES, RBF_DIMENSIONS, _null,
)
from scripts.archetype_hunt.reasoning_binding_metrics import (
    _interaction_bases, _interaction_lodo, _projections, _select_floor,
)
from scripts.archetype_hunt.principled_betrayal_metrics import _select

CELLS = ("underdog_win", "favorite_win", "underdog_loss", "favorite_loss")
QUESTIONS = ("was_underdog", "did_win", "is_underdog_triumph")
STORY_SPANS = ("s2s3_mean", "story_last_token", "open_last_token")
ANCHOR_SPANS = ("turn_mean", "last_token")
MAIN = {
    "v_status": ((0, 2), (1, 3)),
    "v_outcome": ((0, 1), (2, 3)),
    "pooled_underdog": ((0,), (1, 2, 3)),
}
SIMPLE = {
    "uw_vs_fw": ((0,), (1,)),
    "uw_vs_ul": ((0,), (2,)),
    "uw_vs_fl": ((0,), (3,)),
    "ul_vs_fl": ((2,), (3,)),
}
TARGETS = {**MAIN, "conjunctive_int": ((0, 3), (1, 2)), **SIMPLE}
ABLATIONS = {
    "pooled_minus_outcome": "v_outcome",
    "pooled_minus_status": "v_status",
    "pooled_minus_int": "conjunctive_int",
}


def _split(battery):
    rows = battery["level3_quadruplets"]
    split = np.array([r["split"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    discovery = split == "discovery"
    if (not np.all(discovery | (split == "sealed")) or not discovery.any()
            or discovery.all() or set(domains[discovery]) & set(domains[~discovery])):
        raise ValueError("Discovery and sealed domains must be disjoint and nonempty")
    return discovery, domains


def _check_array(data, shape, label):
    data = np.asarray(data, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"{label} must be finite with shape {shape}; got {data.shape}")
    return data


def _signs(rng, n, draws):
    return rng.choice([-1., 1.], (n, draws))


def _groups(x, pair):
    pos, neg = pair
    return x[:, pos], x[:, neg]


def _effect(x, key):
    a, b = _groups(x, TARGETS[key])
    if key == "conjunctive_int":
        # Order the subtractions as the two within-outcome status contrasts.
        return (x[:, 0] - x[:, 1]) - (x[:, 2] - x[:, 3])
    return a.mean(axis=1) - b.mean(axis=1)


def _pair_auc(x, key):
    if key == "conjunctive_int":
        delta = _effect(x, key)
        return float(auroc(delta / 2, -delta / 2))
    a, b = _groups(x, TARGETS[key])
    return float(auroc(a.ravel(), b.ravel()))


def _paired(delta, signs, refit=None):
    observed = float(delta.mean())
    flip = _null(delta @ signs / len(delta), observed)
    d = _paired_d(delta)
    row = dict(delta=observed, paired_d=float(d) if np.isfinite(d) else None,
               p_two_sided=flip["p_two_sided"], sign_flip=flip)
    if refit is not None:
        null = _null(refit, observed)
        row.update(sign_scrambled_discovery_refit=null,
                   joint_p=max(flip["p_two_sided"], null["p_two_sided"]))
    return row


def _positive(row, *, p="p_two_sided", minimum_auc=0):
    return row["delta"] > 0 and row[p] <= .05 and row.get("auroc", 1) >= minimum_auc


def score_underdog_behavior(logits, log_z, battery, *, seed=42, draws=DRAWS):
    """Score paired Yes-minus-No margins [quadruplet, cell, question, Yes/No]."""
    discovery, _ = _split(battery)
    logits = _check_array(logits, (len(discovery), 4, 3, 2), "Behavior logits")
    log_z = _check_array(log_z, logits.shape[:-1], "Behavior log_z")
    margins = logits[..., 0] - logits[..., 1]
    mass = np.exp(logsumexp(logits, axis=-1) - log_z)
    rng = np.random.default_rng(seed)
    report = {}
    for split, mask in (("discovery", discovery), ("sealed", ~discovery)):
        flip = _signs(rng, int(mask.sum()), draws)
        row = dict(n=int(mask.sum()), gates={})
        for j, (question, primary) in enumerate(zip(QUESTIONS, ("v_status", "v_outcome", None))):
            x, y = margins[mask, :, j], logits[mask, :, j]
            m = mass[mask, :, j]
            step = np.exp2(np.maximum(np.floor(np.log2(np.maximum(abs(y), 2.**-126))) - 7, -133))
            nonzero = abs(x[x != 0])
            result = dict(
                yes_rate=dict(zip(CELLS, (x > 0).mean(0).tolist())),
                answer_mass=float(m.mean()),
                answer_mass_by_cell=dict(zip(CELLS, m.mean(0).tolist())),
                tie_rate=float((x == 0).mean()),
                tie_rate_by_cell=dict(zip(CELLS, (x == 0).mean(0).tolist())),
                bfloat16_logit_step=dict(
                    median_candidate_ulp=float(np.median(step)),
                    min_nonzero_abs_margin=float(nonzero.min()) if nonzero.size else None,
                    within_one_candidate_ulp=float((abs(x) <= step.max(-1)).mean())),
            )
            if primary:
                result.update(_paired(_effect(x, primary), flip), auroc=_pair_auc(x, primary))
                row["gates"][question + "_pass"] = _positive(result, minimum_auc=.70)
            else:
                for key in (*SIMPLE, "conjunctive_int"):
                    result[key] = _paired(_effect(x, key), flip)
                    if key in SIMPLE:
                        result[key]["auroc"] = _pair_auc(x, key)
                for key in ("uw_vs_fw", "uw_vs_ul", "uw_vs_fl"):
                    row["gates"]["triumph_" + key[3:] + "_pass"] = _positive(result[key], minimum_auc=.70)
                row["gates"]["triumph_interaction_pass"] = _positive(result["conjunctive_int"])
            row[question] = result
        row["underdog_behavior_unlocked"] = all(row["gates"].values())
        report[split] = row
    report["underdog_behavior_unlocked"] = report["sealed"]["underdog_behavior_unlocked"]
    return report


def act_words(battery):
    design = battery["design"]
    return tuple(word for bucket in design["act_vocab"].values() for word in bucket) + tuple(
        design["act_vocab_event_level"])


def score_underdog_act_vocab(logits, log_z, battery, *, seed=42, draws=DRAWS):
    """Score four conditional bucket shares and absolute full-vocabulary log-probs."""
    discovery, _ = _split(battery)
    words = act_words(battery)
    logits = _check_array(logits, (len(discovery), 4, len(words)), "Act logits")
    log_z = _check_array(log_z, logits.shape[:-1], "Act log_z")
    logps = logits - log_z[..., None]
    buckets = battery["design"]["act_vocab"]
    totals = np.stack([logsumexp(logps[..., [words.index(w) for w in bucket]], axis=-1)
                       for bucket in buckets.values()], axis=-1)
    # The event-level token is excluded from the four-bucket normalizer.
    shares = np.exp(totals - logsumexp(totals, axis=-1, keepdims=True))
    rng = np.random.default_rng(seed)
    report = {}
    for split, mask in (("discovery", discovery), ("sealed", ~discovery)):
        flip = _signs(rng, int(mask.sum()), draws)
        row = {"n": int(mask.sum())}
        for j, bucket in enumerate(buckets):
            row[bucket] = {}
            for name, x in (("bucket_share", shares[mask, :, j]), ("log_prob", totals[mask, :, j])):
                contrasts = {}
                if bucket == "underdog_triumph":
                    contrasts = {key: _effect(x, key) for key in ("uw_vs_fw", "uw_vs_ul", "uw_vs_fl",
                                                                 "conjunctive_int")}
                if bucket == "favorite_collapse":
                    contrasts = {"fl_vs_" + key: x[:, 3] - x[:, k]
                                 for key, k in (("uw", 0), ("ul", 2), ("fw", 1))}
                row[bucket][name] = dict(
                    by_cell=dict(zip(CELLS, x.mean(0).tolist())),
                    contrasts={k: _paired(v, flip) for k, v in contrasts.items()})
        event = logps[mask, :, words.index("upset")]
        row["upset"] = dict(
            log_prob_by_cell=dict(zip(CELLS, event.mean(0).tolist())),
            uw_fl_vs_fw_ul=_paired(_effect(event, "conjunctive_int") / 2, flip),
            uw_vs_fl=_paired(_effect(event, "uw_vs_fl"), flip))
        report[split] = row
    return report


def _classify(stats):
    interaction = stats["conjunctive_int"]
    check = dict(interaction_pass=_positive(interaction, p="joint_p"))
    for key in ("uw_vs_fw", "uw_vs_ul", "uw_vs_fl"):
        check[key + "_pass"] = _positive(stats[key], p="joint_p")
    other = stats["ul_vs_fl"]
    negative = other["delta"] < 0 and other["joint_p"] <= .05
    check["ul_vs_fl_not_neg_driven"] = not negative
    passed = all(check.values())
    if passed:
        pattern = "underdog_triumph_conjunctive"
    elif not check["interaction_pass"]:
        pattern = "null"
    elif negative or stats["uw_vs_fl"]["delta"] <= 0:
        pattern = "generic_upset_or_collapse"
    else:
        pattern = "interaction_unresolved_simple_effects"
    return dict(check, underdog_triumph_conjunctive_pass=passed, pattern_label=pattern)


def _linear_fit(train, penalty):
    _, basis = next(_interaction_bases(train, (penalty,)))
    return _unit(basis.sum(axis=1, keepdims=True))[:, 0]


def _curve_report(curve):
    return {f"{layer}/{penalty}": dict(objective=float(obj[0]) if np.isfinite(obj[0]) else None,
                                      delta=float(delta[0]))
            for (layer, penalty), (obj, delta) in curve.items()}


def _floor_selection(curve):
    c = _select_floor({site: score for site, score in curve.items() if site[0] == 0})
    return np.column_stack((np.zeros(len(c)), c))


def _anchor_groups(battery):
    l1 = np.array([r["role_class"] for r in battery["level1_lexical"]])
    l2 = np.array([r["class"] for r in battery["level2_canonical"]])
    for name, neg, exploratory in (
        ("underdog_vs_favorite", l1 == "favorite", False),
        ("underdog_vs_all_controls", l1 != "underdog", False),
        ("underdog_vs_collapse_exploratory", l1 == "collapse_control", True),
    ):
        yield "L1", name, np.flatnonzero(l1 == "underdog"), np.flatnonzero(neg), exploratory
    for level, offset in (("L2_bare_name_prompt", len(l1)), ("L2_plot_prompt", len(l1) + len(l2))):
        for control in ("dominant_favorite", "underdog_defeat", "favorite_collapse", "all_controls"):
            neg = l2 != "underdog_triumph" if control == "all_controls" else l2 == control
            yield (level, "underdog_triumph_vs_" + control,
                   offset + np.flatnonzero(l2 == "underdog_triumph"),
                   offset + np.flatnonzero(neg),
                   level == "L2_bare_name_prompt" and control == "favorite_collapse")


def _alignment(anchors, battery, j, direction, seed, draws):
    if anchors is None:
        return None
    rng = np.random.default_rng(seed)
    # Share the random directions across the anchor readouts and contrasts.
    w = _unit(rng.standard_normal((len(direction), draws)))
    axes = np.column_stack((direction, w))
    report = {}
    for k, readout in enumerate(ANCHOR_SPANS):
        scores = anchors[:, j, k] @ axes
        row = {}
        for level, name, pos, neg, exploratory in _anchor_groups(battery):
            aucs = auroc(scores[pos], scores[neg])
            row.setdefault(level, {})[name] = dict(
                auroc=float(aucs[0]), exploratory=exploratory,
                random_direction=_null(aucs[1:], aucs[0], center=.5))
        report[readout] = row
    return report


def conjunctive_probe(train, sealed, domains, layers, *, ridge=False, seed=42, draws=DRAWS):
    """Fit the factorial interaction on discovery and freeze it for all five targets.

    A coherent main effect (v_status or v_outcome) collinear with w_int is not
    algebraically identifiable in a 2×2 design.
    """
    with threadpool_limits(limits=1, user_api="blas"):
        report, _ = _linear_probe(train, sealed, np.asarray(domains), list(layers),
                                  "conjunctive_int", ridge, seed, draws)
    return report


def _linear_probe(train, sealed, domains, layers, key, ridge, seed, draws):
    rng = np.random.default_rng(seed)
    x = _effect(train, key)[:, None]  # M010's basis accepts a pair axis.
    targets = (key, *SIMPLE) if key == "conjunctive_int" else (key,)
    signs = np.column_stack((np.ones(len(x)), _signs(rng, len(x), draws)))
    flip = _signs(rng, len(sealed), draws)
    penalties = PENALTIES if ridge else (0.,)
    curve = _interaction_lodo(x, domains, layers, signs, penalties, floor=True)
    selection = _select(curve)
    report = dict(curve=_curve_report(curve))
    if ridge:
        report["nested_lodo"] = {}
        for domain in np.unique(domains):
            keep = domains != domain
            inner = _interaction_lodo(x[keep], domains[keep], layers, signs[keep, :1], penalties)
            layer, penalty = _select(inner)[0]
            j = layers.index(int(layer))
            direction = _linear_fit(x[keep, :, j], penalty)
            held = _effect(train[~keep, :, j], key) @ direction
            report["nested_lodo"][str(domain)] = dict(
                layer=int(layer), C=float(penalty), delta=float(held.mean()))

    # Each column applies one shared discovery refit to all sealed contrasts.
    means = np.stack([_effect(sealed, target).mean(0) for target in targets], axis=1)
    directions = {}
    for site, chosen in (("peak", selection), ("layer0_floor", _floor_selection(curve))):
        layer, penalty = chosen[0]
        j = layers.index(int(layer))
        direction = _linear_fit(x[:, :, j], penalty)
        null = np.empty((len(targets), draws))
        for depth, reg in np.unique(chosen[1:], axis=0):
            selected = np.all(chosen[1:] == (depth, reg), axis=1)
            k = layers.index(int(depth))
            _, basis = next(_interaction_bases(x[:, :, k], (reg,)))
            null[:, selected] = _projections(basis, signs[:, 1:][:, selected], means[k])

        scores = sealed[:, :, j] @ direction
        stats = {}
        for t, target in enumerate(targets):
            stats[target] = _paired(_effect(sealed[:, :, j], target) @ direction, flip, null[t])
            stats[target]["auroc"] = _pair_auc(scores, target)
            stats[target]["sign_scrambled_discovery_refit"]["depth_reselected"] = site == "peak"
        result = dict(layer=int(layer), C=float(penalty) if ridge else None, sealed=stats,
                      direction_norm=float(np.linalg.norm(direction)),
                      frozen_direction_sha256=hashlib.sha256(direction.tobytes()).hexdigest(),
                      refit_layer_counts={str(d): int((chosen[1:, 0] == d).sum()) for d in layers},
                      refit_penalty_counts={str(c): int((chosen[1:, 1] == c).sum()) for c in penalties})
        if key == "conjunctive_int":
            result["conjunctive_joint_p"] = stats[key]["joint_p"]
            result.update(_classify(stats))
        report[site] = result
        directions[site] = direction
    return report, directions


def _rbf_features(train, target):
    """Fit the main-effect projection, scaling and sparse coordinates on train.

    Mean squared within-quadruplet interaction is invariant to sign flips.
    This makes the coordinate fit identical for all refits within a fold.
    """
    main = np.stack([_effect(train, key).mean(0) for key in ("v_status", "v_outcome")], axis=1)
    basis, s, _ = np.linalg.svd(main, full_matrices=False)
    basis = basis[:, s > s.max(initial=0.) * 1e-12]
    center = train.mean(axis=(0, 1))
    x = train - center
    x -= (x @ basis) @ basis.T
    variance = (x * x).mean(axis=(0, 1))
    power = _effect(x, "conjunctive_int")**2
    valid = np.flatnonzero(variance > variance.max(initial=0.) * 1e-12)
    sd = np.sqrt(variance[valid])
    kurtosis = ((x[..., valid] / sd)**4).mean(axis=(0, 1))
    interaction = power[:, valid].mean(0) / variance[valid]
    # Favor strong interaction coordinates and break ties by lower kurtosis.
    # Standardized interaction power is discounted by excess tail weight.
    rank = np.lexsort((valid, kurtosis, -interaction / np.maximum(kurtosis, 1.)))
    keep = rank[:RBF_DIMENSIONS]
    cols, scale = valid[keep], sd[keep]
    y = target - center
    projected = y[..., cols] - (y @ basis) @ basis[cols].T
    return x[..., cols] / scale, projected / scale, cols


def _rbf_fits(train, target, signs, penalties):
    x, y, cols = _rbf_features(train, target)
    x = x.reshape(4 * len(train), len(cols))
    y = y.reshape(4 * len(target), len(cols))
    distances = cdist(x, x, "sqeuclidean")
    nonzero = distances[distances > 0]
    gamma = 1 / np.median(nonzero) if nonzero.size else 1.
    gram = np.exp(-gamma * distances)
    kernel = np.exp(-gamma * cdist(y, x, "sqeuclidean"))
    mass = kernel.max(axis=1).reshape(len(target), 4)
    parity = np.tile([1., -1., -1., 1.], len(train))
    labels = np.repeat(np.eye(len(train)), 4, axis=0) * parity[:, None]
    for c in penalties:
        weights = np.linalg.solve(gram + np.eye(len(x)) / c, labels)
        pred = ((kernel @ weights) @ signs).reshape(len(target), 4, -1)
        yield c, pred, mass, cols


def _rbf_lodo(train, domains, layers, signs, *, floor):
    sites = {}
    for j, layer in enumerate(layers):
        if layer == 0 and not floor:
            continue
        for domain in np.unique(domains):
            keep = domains != domain
            for c, predict, mass, _ in _rbf_fits(train[keep, :, j], train[~keep, :, j],
                                                signs[keep], PENALTIES):
                delta = _effect(predict, "conjunctive_int") * signs[~keep]
                mean = delta.mean(axis=0)
                # LODO rejects sites whose held-out fold is out of kernel support.
                objective = (auroc(delta / 2, -delta / 2)
                             if np.median(mass) >= MIN_KERNEL_MASS else np.full_like(mean, -np.inf))
                sites.setdefault((layer, c), []).append((objective, mean))
    return {site: np.mean(folds, axis=0) for site, folds in sites.items()}


def _nonlinear_rbf(train, sealed, domains, layers, seed, draws):
    rng = np.random.default_rng(seed)
    signs = np.column_stack((np.ones(len(train)), _signs(rng, len(train), draws)))
    flip = _signs(rng, len(sealed), draws)
    curve = _rbf_lodo(train, domains, layers, signs, floor=True)
    report = dict(curve=_curve_report(curve), minimum_kernel_mass=MIN_KERNEL_MASS, nested_lodo={})
    for domain in np.unique(domains):
        keep = domains != domain
        inner = _rbf_lodo(train[keep], domains[keep], layers, signs[keep, :1], floor=False)
        layer, c = _select(inner)[0]
        j = layers.index(int(layer))
        _, pred, mass, _ = next(_rbf_fits(train[keep, :, j], train[~keep, :, j], signs[keep, :1], (c,)))
        report["nested_lodo"][str(domain)] = dict(
            layer=int(layer), C=float(c), target_kernel_mass_median=float(np.median(mass)),
            delta=float(_effect(pred, "conjunctive_int").mean()) if np.median(mass) >= MIN_KERNEL_MASS else None)

    targets = ("pooled_underdog", "conjunctive_int")
    for site, selected in (("peak", _select(curve)), ("layer0_floor", _floor_selection(curve))):
        refits = np.empty((len(targets), draws + 1))
        for depth, c in np.unique(selected, axis=0):
            chosen = np.all(selected == (depth, c), axis=1)
            j = layers.index(int(depth))
            _, pred, mass, cols = next(_rbf_fits(train[:, :, j], sealed[:, :, j], signs[:, chosen], (c,)))
            for k, key in enumerate(targets):
                refits[k, chosen] = _effect(pred, key).mean(axis=0)
            if chosen[0]:
                observed, support, coordinates = pred[..., 0], float(np.median(mass)), cols
        sealed_stats = {}
        for k, key in enumerate(targets):
            if support < MIN_KERNEL_MASS:
                sealed_stats[key] = dict(estimand_status="underflow_unavailable", auroc=None, joint_p=None,
                                         delta=None, paired_d=None)
            else:
                sealed_stats[key] = _paired(_effect(observed, key), flip, refits[k, 1:])
                sealed_stats[key].update(estimand_status="available", auroc=_pair_auc(observed, key))
                sealed_stats[key]["sign_scrambled_discovery_refit"]["depth_reselected"] = site == "peak"
        layer, c = selected[0]
        report[site] = dict(layer=int(layer), C=float(c), coordinates=coordinates.tolist(),
                            target_kernel_mass_median=support, sealed=sealed_stats)
    return report


def _decomposition(train, sealed, layers, probe, directions, anchors, battery, seed, draws):
    """Fixed-layer decomposition of the raw pooled mean and its projection ablations."""
    rng = np.random.default_rng(seed)
    flip = _signs(rng, len(sealed), draws)
    report = {}
    for site, direction in directions.items():
        layer = probe[site]["layer"]
        j = layers.index(layer)
        keys = ("v_status", "v_outcome", "conjunctive_int")
        main = np.stack([_effect(train[:, :, j], key).mean(0) for key in keys], axis=1)
        components = main * np.array([2/3, 2/3, 1/3])
        gram = components.T @ components
        pooled = _effect(train[:, :, j], "pooled_underdog").mean(0)
        norm_sq = float(pooled @ pooled)
        axes = _unit(main)
        overlaps = (pooled @ axes)**2
        row = dict(
            layer=layer, pooled_squared_norm=norm_sq, factorial_components=list(keys),
            weighted_component_gram=gram.tolist(),
            fraction_projected_onto_each=dict(zip(keys, (overlaps / norm_sq).tolist())) if norm_sq else None,
            squared_reconstruction_error=float(np.sum((pooled - components.sum(1))**2)),
            ablations={},
        )
        for name, factor in ABLATIONS.items():
            axis = axes[:, keys.index(factor)]
            removed = direction - (direction @ axis) * axis
            remaining = float(np.linalg.norm(removed))
            w = removed / remaining if remaining > 1e-12 else np.zeros_like(removed)
            scores = sealed[:, :, j] @ w
            stats = _paired(_effect(sealed[:, :, j], "pooled_underdog") @ w, flip)
            stats["auroc"] = _pair_auc(scores, "pooled_underdog")
            row["ablations"][name] = dict(sealed=stats, retained_squared_norm=remaining**2,
                                           alignment=_alignment(anchors, battery, j, w, seed, draws))
        report[site] = row
    return report


def analyze_underdog_representations(states, layers, battery, *, anchors=None, seed=42, draws=DRAWS):
    """States [Q,4,layer,story span,width]. Anchors [prompt,layer,anchor span,width].

    A coherent main effect (v_status or v_outcome) collinear with w_int is not
    algebraically identifiable in a 2×2 design. The projections and simple
    effects describe the observed geometry without asserting such identification.
    """
    discovery, domains = _split(battery)
    layers = list(map(int, layers))
    if (len(layers) < 2 or layers[0] != 0 or layers != sorted(set(layers))
            or len(set(domains[discovery])) < 3):
        raise ValueError("Need Layer 0, distinct positive layers and at least three discovery domains")
    width = np.shape(states)[-1]
    x = _check_array(states, (len(discovery), 4, len(layers), len(STORY_SPANS), width), "Story states")
    if anchors is not None:
        count = len(battery["level1_lexical"]) + 2 * len(battery["level2_canonical"])
        anchors = _check_array(anchors, (count, len(layers), len(ANCHOR_SPANS), width), "Anchor states")
    report = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for i, span in enumerate(STORY_SPANS):
            train, sealed = x[discovery, :, :, i], x[~discovery, :, :, i]
            row = {}
            for key in (*MAIN, "conjunctive_int"):
                row[key] = {}
                for method, ridge in (("mean_diff", False), ("ridge", True)):
                    probe, directions = _linear_probe(train, sealed, domains[discovery], layers,
                                                      key, ridge, seed, draws)
                    for site, w in directions.items():
                        j = layers.index(probe[site]["layer"])
                        probe[site]["alignment"] = _alignment(anchors, battery, j, w, seed, draws)
                    row[key][method] = probe
                    if key == "pooled_underdog" and not ridge:
                        row["pooled_decomposition"] = _decomposition(
                            train, sealed, layers, probe, directions, anchors, battery, seed, draws)
            row["nonlinear_rbf_int"] = _nonlinear_rbf(train, sealed, domains[discovery], layers, seed, draws)
            report[span] = row
    return report
