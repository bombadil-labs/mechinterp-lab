"""Offline M004 scoring. Rows are triplets (B, E, M), then plots, names, terms.

Every layer is a separate probe. Only discovery L3 rows determine the layer,
orientation and coefficients. AUROCs use half credit for ties. LODO averages
domains, never comparing scores from differently fitted directions across folds.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

ARMS = ("betrayer", "enemy_harm", "ally_mistake")
CONTROLS = {"enemy_harm": [1], "ally_mistake": [2], "both_controls": [1, 2]}
ROLES = ("betrayer", "enemy", "blunderer", "loyal_ally")
METHODS = ("mean_difference", "ridge")
DRAWS = 1000


def anchor_groups(battery):
    """Shared order for extraction, cache and scoring."""
    canonical = battery["level2_canonical"]
    yield "plot_prompt", canonical, "figure"
    yield "bare_name_prompt", canonical, "figure"
    yield "text", battery["level1_lexical"], "term"


def split_rows(states, battery):
    """Split [N, ..., D] into matched triplets and independent anchor groups."""
    rows = battery["level3_triplets"]
    n = len(rows)
    x = np.asarray(states)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite activations")
    stories = x[:3*n].reshape(n, 3, *x.shape[1:])
    discovery = np.array([r["split"] == "discovery" for r in rows])
    domains = np.array([r["domain"] for r in rows])
    if set(domains[discovery]) & set(domains[~discovery]):
        raise ValueError("Overlapping domains")
    offset = 3*n
    anchors = {}
    for name, items, key in anchor_groups(battery):
        anchors[name] = (x[offset:offset+len(items)], items, key)
        offset += len(items)
    if offset != len(x):
        raise ValueError("Battery and activation counts differ")
    return stories[discovery], domains[discovery], stories[~discovery], anchors


def fit_direction(train, contrast="both_controls", method="mean_difference"):
    """Fit a unit vector from [triplets, 3, width]. Ridge uses alpha=1 and a free intercept."""
    x = np.asarray(train, dtype=np.float64)
    pos, neg = _groups(x, contrast)
    if method == "mean_difference":
        w = pos.mean(0) - neg.mean(0)
    elif method == "ridge":
        # Dual solve keeps the largest system at 72 x 72 for discovery.
        data = np.concatenate((pos, neg))
        data -= data.mean(0)
        labels = (np.arange(len(data)) < len(pos)).astype(float)
        gram = data @ data.T
        w = data.T @ np.linalg.solve(gram + np.eye(len(data)), labels - labels.mean())
    else:
        raise ValueError(method)
    norm = np.linalg.norm(w)
    return w / norm if norm else w


def _groups(x, contrast):
    return x[:, 0], np.concatenate([x[:, i] for i in CONTROLS[contrast]])


def auroc(pos, neg):
    """Mann-Whitney probability for each trailing column."""
    diff = pos[:, None] - neg[None, :]
    return ((diff > 0).mean((0, 1)) + 0.5 * (diff == 0).mean((0, 1)))


def _cohen(pos, neg):
    delta = pos.mean(0) - neg.mean(0)
    ss = ((pos - pos.mean(0))**2).sum(0) + ((neg - neg.mean(0))**2).sum(0)
    sd = np.sqrt(ss / (len(pos) + len(neg) - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(delta == 0, 0., delta / sd)


def _finite(x):
    return float(x) if np.isfinite(x) else None


def story_metrics(scores, contrast):
    pos, neg = _groups(scores, contrast)
    return {
        "auroc": float(auroc(pos, neg)),
        "cohen_d": _finite(_cohen(pos, neg)),
        "paired_win_rate": float((pos > scores[:, 1:].max(1)).mean()),
        "win_vs_enemy": float((pos > scores[:, 1]).mean()),
        "win_vs_mistake": float((pos > scores[:, 2]).mean()),
    }


def _macro(folds):
    result = {}
    for key in folds[0]:
        vals = [fold[key] for fold in folds]
        result[key] = float(np.mean(vals)) if None not in vals else None
    return result


def nested_lodo(states, domains, layers, contrast="both_controls", method="mean_difference"):
    """[triplets, 3, layers, width] -> full discovery curve and nested outer folds."""
    x = np.asarray(states)
    domains = np.asarray(domains)
    names = np.unique(domains)
    if len(names) < 3 or x.shape[:3] != (len(domains), 3, len(layers)):
        raise ValueError("Need at least three domains and matching triplet/layer axes")
    outer = {str(name): {} for name in names}
    curve = {}
    for j, layer in enumerate(layers):
        states_j = x[:, :, j].astype(np.float64)
        folds = []
        for held in names:
            train = domains != held
            direction = fit_direction(states_j[train], contrast, method)
            metrics = story_metrics(states_j[~train] @ direction, contrast)
            folds.append(metrics)
            inner = []
            for validation in names[names != held]:
                fit = train & (domains != validation)
                w = fit_direction(states_j[fit], contrast, method)
                scores = states_j[domains == validation] @ w
                inner.append(auroc(*_groups(scores, contrast)))
            best = outer[str(held)]
            if not best or np.mean(inner) > best["inner_auroc"]:
                best.update(layer=layer, inner_auroc=float(np.mean(inner)), held_out=metrics)
        curve[str(layer)] = _macro(folds)
    peak = max(layers, key=lambda layer: curve[str(layer)]["auroc"])
    return {"curve": curve, "discovery_peak_layer": peak, "outer_folds": outer,
            "nested": _macro([fold["held_out"] for fold in outer.values()])}


def _null(draws, observed):
    return {"draws": len(draws), "q95": float(np.quantile(draws, .95)),
            "p": float((1 + np.count_nonzero(draws >= observed)) / (1 + len(draws)))}


def _permutation(scores, contrast, rng):
    """Exchange the positive within each sealed triplet (or matched pair), probe frozen."""
    selected = scores[:, [0, *CONTROLS[contrast]]]
    n, size = selected.shape
    positive = rng.integers(size, size=(n, DRAWS))
    # Cycling suffices: order of the remaining negatives cannot affect AUROC.
    shuffled = [selected[np.arange(n)[:, None], (positive + i) % size] for i in range(size)]
    return auroc(shuffled[0], np.concatenate(shuffled[1:]))


def _alignment(scores, items, key, random_scores=None):
    roles = np.array([item["role_class"] for item in items])
    pos = roles == "betrayer"
    comparisons = {}
    for role in (*ROLES[1:], "all_non_betrayer"):
        neg = ~pos if role == "all_non_betrayer" else roles == role
        observed = float(auroc(scores[pos], scores[neg]))
        result = {"auroc": observed}
        if random_scores is not None:
            result["random_direction"] = _null(auroc(random_scores[pos], random_scores[neg]), observed)
        comparisons[role] = result
    sd = scores.std()
    z = (scores - scores.mean()) / sd if sd else np.zeros_like(scores)
    ranks = rankdata(-scores, method="average")
    table = [{"id": items[i]["id"], key: items[i][key], "role_class": items[i]["role_class"],
              "projection": float(scores[i]), "z": float(z[i]), "rank": float(ranks[i])}
             for i in np.argsort(-scores, kind="stable")]
    return {"comparisons": comparisons, "ranks": table}


def analyze_depth(states, layers, battery, seed=42):
    """Score [N, layers, width]. Full anchor curves are descriptive, never selectors."""
    discovery, domains, sealed, anchors = split_rows(states, battery)
    reports = {}
    for method in METHODS:
        for contrast in CONTROLS:
            report = nested_lodo(discovery, domains, layers, contrast, method)
            report["alignment_curve"] = {}
            reports[f"{method}/{contrast}"] = report

    rng = np.random.default_rng(seed)
    for j, layer in enumerate(layers):
        # Share the same 1,000 isotropic unit directions across comparisons at a layer.
        random = rng.standard_normal((states.shape[-1], DRAWS))
        random /= np.linalg.norm(random, axis=0)
        anchor_nulls = {name: data[:, j] @ random for name, (data, _, _) in anchors.items()}
        sealed_random = None
        for name, report in reports.items():
            method, contrast = name.split("/")
            w = fit_direction(discovery[:, :, j], contrast, method)
            report["alignment_curve"][str(layer)] = {
                group: _alignment(data[:, j] @ w, items, key, anchor_nulls[group])
                for group, (data, items, key) in anchors.items()
            }
            if layer == report["discovery_peak_layer"]:
                if sealed_random is None:
                    sealed_random = sealed[:, :, j] @ random
                scores = sealed[:, :, j] @ w
                metrics = story_metrics(scores, contrast)
                # This is a read-only probe. The no-treatment arm has zero coefficients.
                baseline = story_metrics(sealed[:, :, j] @ np.zeros_like(w), contrast)
                if baseline["auroc"] != .5 or baseline["paired_win_rate"] != 0:
                    raise AssertionError("Zero-direction control off null")
                metrics["zero_direction"] = baseline
                metrics["random_direction"] = _null(
                    auroc(*_groups(sealed_random, contrast)), metrics["auroc"])
                metrics["label_permutation"] = _null(
                    _permutation(scores, contrast, rng), metrics["auroc"])
                report["sealed"] = metrics
    return reports


def subspace(discovery, sealed):
    """Uncentered SVD retains the shared mean shift. Fit the basis only on discovery."""
    def differences(x):
        return x[:, 0] - x[:, 1:].mean(1)

    def spectrum(s):
        energy = s**2
        return {"singular_values": s.tolist(),
                "participation_ratio": float(energy.sum()**2 / (energy @ energy)) if s.any() else 0.}

    train, test = differences(discovery), differences(sealed)
    _, s, vt = np.linalg.svd(train, full_matrices=False)
    # Never count arbitrary SVD null-space completions as learned directions.
    rank = int((s > s[0] * max(train.shape) * np.finfo(s.dtype).eps).sum())
    projected = test @ vt[:rank].T
    out = {"discovery": spectrum(s),
           "sealed_projection": spectrum(np.linalg.svd(projected, compute_uv=False))}
    for key, power, total in (("discovery", s[:rank]**2, (train**2).sum()),
                              ("sealed_projection", (projected**2).sum(0), (test**2).sum())):
        out[key]["variance_explained"] = {
            str(k): float(power[:k].sum() / total) if total else 0. for k in (1, 2, 4, 8)
        }
    return out


def _orientation(x):
    return np.where(x[:, 0].mean(0) >= x[:, 1:].mean((0, 1)), 1., -1.)


def localize(states, battery, top_k=10):
    """Rank coordinates by discovery LODO AUROC, breaking ties by worst-control d.

    Orient separately in each training fold, then freeze full discovery signs for
    sealed and anchor transfer. Infinite d sorts naturally but is null in JSON.
    """
    train, domains, sealed, anchors = split_rows(np.asarray(states, dtype=float), battery)
    folds = []
    for name in np.unique(domains):
        held = domains == name
        scores = train[held] * _orientation(train[~held])
        folds.append(auroc(*_groups(scores, "both_controls")))
    auc = np.mean(folds, axis=0)
    sign = _orientation(train)
    signed = train * sign
    margin = np.minimum(_cohen(signed[:, 0], signed[:, 1]), _cohen(signed[:, 0], signed[:, 2]))
    selected = np.lexsort((-margin, -auc))[:top_k]
    neurons = []
    for i in selected:
        scores = sealed[:, :, i] * sign[i]
        neurons.append({
            "index": int(i), "sign": int(sign[i]), "discovery_lodo_auroc": float(auc[i]),
            "min_discovery_d": _finite(margin[i]),
            "sealed": {c: story_metrics(scores, c) for c in CONTROLS},
            "alignment": {group: _alignment(data[:, i] * sign[i], items, key)
                          for group, (data, items, key) in anchors.items()},
        })
    return {"top_dimensions": neurons, "subspace": subspace(train, sealed)}
