"""M006 offline scoring. Rows are matched (11, 01, 10, 00), plots, names, terms.

Only discovery stories select layers, coefficients and coordinate signs. All
contrasts are in raw projection units. AUROC is a separate ranking diagnostic.
Nulls are one-sided Monte Carlo tests at frozen sites, without multiplicity
correction. The sign-flip test samples the paired randomization distribution.
"""
from __future__ import annotations

import numpy as np

from scripts.archetype_hunt.betrayer_metrics import (
    DRAWS, ROLES, _alignment, _null, anchor_groups, auroc, macro_average,
)

ARMS = ("betrayer", "enemy_harm", "ally_mistake", "outsider_mistake")
PRIMARY = "pure_interaction"
POOL = "pooled_betrayer"
# (selection statistic, tie-break statistic). Earlier layer resolves remaining ties.
OBJECTIVES = {
    PRIMARY: ("d_int", "delta_int"),
    "pure_interaction_ridge": ("d_int", "delta_int"),
    POOL: ("auroc", "mean_margin"),
    "pooled_betrayer_ridge": ("auroc", "mean_margin"),
    "v_ally": ("d_ally", "delta_ally"),
    "v_intent": ("d_intent", "delta_intent"),
}
# M004/package_results.py groups, keyed by identity instead of input order.
GROUPS = {
    "reward": ("Judas Iscariot", "Ephialtes of Trachis"),
    "non_bribe": ("Macbeth", "Marcus Junius Brutus", "Iago", "Edmund of Gloucester"),
    "unspecified": ("Benedict Arnold", "Fredo Corleone"),
}


def split_rows(states, battery):
    rows = battery["level3_quadruplets"]
    x = np.asarray(states)
    domains = np.array([r["domain"] for r in rows])
    discovery = np.array([r["split"] == "discovery" for r in rows])
    if set(domains[discovery]) & set(domains[~discovery]):
        raise ValueError("Overlapping domains")
    offset = 4 * len(rows)
    anchors = {}
    for field, items, key in anchor_groups(battery):
        anchors[field] = (x[offset:offset+len(items)], items, key)
        offset += len(items)
    if offset != len(x) or not np.isfinite(x).all():
        raise ValueError("Wrong activation count or non-finite activations")
    stories = x[:4*len(rows)].reshape(len(rows), 4, *x.shape[1:])
    return stories[discovery], domains[discovery], stories[~discovery], domains[~discovery], anchors


def contrasts(x):
    """Matched contrasts on [quadruplet, cell, ...] scores or hidden states."""
    b, e, a, o = np.moveaxis(np.asarray(x, dtype=float), 1, 0)
    return {"int": (b-e) - (a-o), "ally": .5*((b-e) + (a-o)),
            "intent": .5*((b-a) + (e-o))}


def _unit(w):
    norm = np.linalg.norm(w)
    return w / norm if norm else w


def fit_direction(train, probe=PRIMARY):
    x = np.asarray(train, dtype=float)
    if probe in (PRIMARY, "v_ally", "v_intent"):
        key = "int" if probe == PRIMARY else probe[2:]
        return _unit(contrasts(x)[key].mean(0))
    if probe == POOL:
        return _unit((x[:, 0] - x[:, 1:].mean(1)).mean(0))
    if probe not in ("pure_interaction_ridge", "pooled_betrayer_ridge"):
        raise ValueError(probe)
    # Free intercept, alpha=1. Orient XOR so that 11 and 00 score high.
    y = [1., -1., -1., 1.] if probe.startswith(PRIMARY) else [1., 0., 0., 0.]
    labels = np.tile(y, len(x))
    data = x.reshape(-1, x.shape[-1])
    data = data - data.mean(0)
    dual = np.linalg.solve(data @ data.T + np.eye(len(data)), labels - labels.mean())
    return _unit(data.T @ dual)


def _paired_d(delta):
    sd = delta.std(axis=0, ddof=1)
    mean = delta.mean(0)
    # Dead coordinates are neutral. Nonzero constants have undefined d.
    return np.divide(mean, sd, out=np.where(mean == 0, 0., np.nan), where=sd > 0)


def _story_auc(scores):
    return auroc(scores[:, 0], scores[:, 1:].reshape(-1, *scores.shape[2:]))


def _fold(scores):
    row = {"auroc": float(_story_auc(scores)),
           "mean_margin": float((scores[:, 0] - scores[:, 1:].mean(1)).mean())}
    for key, delta in contrasts(scores).items():
        row["delta_" + key] = float(delta.mean())
        d = _paired_d(delta)
        row["d_" + key] = float(d) if np.isfinite(d) else None
    return row


def story_metrics(scores, domains):
    scores = np.asarray(scores, dtype=float)
    domains = np.asarray(domains)
    if scores.shape != (len(domains), 4) or len(domains) < 2:
        raise ValueError("Expected matched scalar quadruplets and domains")
    row = _fold(scores)
    delta = contrasts(scores)["int"]
    means = {str(d): float(delta[domains == d].mean()) for d in np.unique(domains)}
    # After removing quadruplet intercepts, the three balanced contrast vectors
    # are orthogonal. Their squared norms are 1, 1 and 4 respectively.
    total = np.square(scores - scores.mean(1, keepdims=True)).sum()
    scale = len(scores) / total if total else 0.
    add = scale * (row["delta_ally"]**2 + row["delta_intent"]**2)
    gain = scale * row["delta_int"]**2 / 4
    return dict(row, n=len(scores), paired_t=None if row["d_int"] is None else
                float(row["d_int"] * np.sqrt(len(delta))),
                fraction_positive=float((delta > 0).mean()), domain_means=means,
                positive_domains=sum(v > 0 for v in means.values()),
                paired_win_rate=float((scores[:, 0] > scores[:, 1:].max(1)).mean()),
                r2_add=float(add), r2_full=float(add+gain), delta_r2_int=float(gain))


def rank_layers(curve, probe=PRIMARY):
    metric, tie = OBJECTIVES[probe]
    eligible = [int(k) for k in curve if int(k) >= 1]
    if not eligible:
        raise ValueError("No post-block layer")

    def key(layer):
        row = curve[str(layer)]
        value = row[metric]
        if metric == "auroc":
            value = round(value, 12)
        return (value is None, -(value or 0.), -row[tie], layer)

    return sorted(eligible, key=key)


def nested_lodo(states, domains, layers, probe=PRIMARY):
    """Select again inside each outer training fold, averaging only within-fit metrics."""
    domains = np.asarray(domains)
    names = np.unique(domains)
    if len(names) < 3 or states.shape[:3] != (len(domains), 4, len(layers)):
        raise ValueError("Need three or more discovery domains and matching layer axes")
    curves = {d: {} for d in names}
    held = {d: {} for d in names}
    curve = {}
    for j, layer in enumerate(layers):
        x = np.asarray(states[:, :, j], dtype=float)
        for outer in names:
            train = domains != outer
            w = fit_direction(x[train], probe)
            held[outer][layer] = _fold(x[~train] @ w)
            if layer == 0:
                continue
            inner = []
            for valid in names[names != outer]:
                w = fit_direction(x[train & (domains != valid)], probe)
                inner.append(_fold(x[domains == valid] @ w))
            curves[outer][str(layer)] = macro_average(inner)
        curve[str(layer)] = macro_average([held[d][layer] for d in names])
    folds = {}
    for d in names:
        best = rank_layers(curves[d], probe)[0]
        folds[str(d)] = dict(layer=best, inner=curves[d][str(best)], held_out=held[d][best])
    return dict(curve=curve, discovery_peak_layer=rank_layers(curve, probe)[0],
                outer_folds=folds, nested=macro_average([f["held_out"] for f in folds.values()]))


def _nulls(scores, rng, random_scores=None):
    obs = contrasts(scores)["int"]
    signs = rng.choice([-1., 1.], size=(DRAWS, len(obs)))
    result = {"sign_flip": _null((signs * obs).mean(1), obs.mean())}

    def compare(draws):
        return {"delta_int": _null(contrasts(draws)["int"].mean(0), obs.mean()),
                "auroc": _null(_story_auc(draws), _story_auc(scores))}

    shuffled = rng.permuted(np.broadcast_to(scores, (DRAWS, *scores.shape)), axis=2)
    result["within_quadruplet"] = compare(shuffled.transpose(1, 2, 0))
    if random_scores is not None:
        result["random_direction"] = compare(random_scores)
    return result


def alignment(scores, items, key, random=None):
    report = _alignment(scores, items, key, random_scores=random)
    if key == "figure":
        groups = {}
        neg = np.array([item["role_class"] != "betrayer" for item in items])
        for group, names in GROUPS.items():
            pos = ~neg & np.array([item[key] in names for item in items])
            if not pos.any():
                continue
            observed = float(auroc(scores[pos], scores[neg]))
            entry = {"figures": [it[key] for it, keep in zip(items, pos) if keep], "auroc": observed}
            if random is not None:
                entry["random_direction"] = _null(auroc(random[pos], random[neg]), observed)
            groups[group] = entry
        report["subgroups_vs_all_controls"] = groups
    return report


def geometry(train, test):
    """Sealed component means are descriptive only. No sealed vector scores a story."""
    def components(x):
        x = np.asarray(x, float)
        means = {k: _unit(v.mean(0)) for k, v in contrasts(x).items()}
        return dict(v_intent=means["intent"], v_ally=means["ally"], w_int=means["int"],
                    w_pool=_unit((x[:, 0] - x[:, 1:].mean(1)).mean(0)))

    def cosines(vectors):
        return {f"{a},{b}": float(vectors[a] @ vectors[b])
                if vectors[a].any() and vectors[b].any() else None
                for i, a in enumerate(vectors) for b in list(vectors)[:i]}

    discovery = components(train)
    sealed = components(test)
    return {"discovery": cosines(discovery), "sealed": cosines(sealed),
            "frozen_vs_sealed_main": cosines({**discovery, "v_ally": sealed["v_ally"],
                                              "v_intent": sealed["v_intent"]})}


def analyze_depth(states, layers, battery, seed=42):
    """[text, layer, width] -> discovery curves and frozen peak/floor tests."""
    train, domains, test, sealed_domains, anchors = split_rows(states, battery)
    layers = list(map(int, layers))
    if 0 not in layers or len(set(layers)) != len(layers):
        raise ValueError("Expected distinct layers including embedding floor")
    reports = {name: nested_lodo(train, domains, layers, name) for name in OBJECTIVES}
    rng = np.random.default_rng(seed)
    for j, layer in enumerate(layers):
        selected = [p for p, r in reports.items() if layer in (0, r["discovery_peak_layer"])]
        if not selected:
            continue
        x, y = train[:, :, j], test[:, :, j]
        random = rng.standard_normal((states.shape[-1], DRAWS))
        random /= np.linalg.norm(random, axis=0)
        random_scores = y @ random
        anchor_nulls = {k: data[:, j] @ random for k, (data, _, _) in anchors.items()}
        baseline = story_metrics(y @ np.zeros(y.shape[-1]), sealed_domains)
        if baseline["auroc"] != .5 or baseline["delta_int"] != 0:
            raise AssertionError("Zero-direction control off null")
        diagnostics = geometry(x, y)
        for name in selected:
            report = reports[name]
            w = fit_direction(x, name)
            scores = y @ w
            sealed = story_metrics(scores, sealed_domains)
            sealed.update(_nulls(scores, rng, random_scores), zero_direction=baseline,
                          raw_scores=scores.tolist())
            if layer == 0:
                report["layer0_floor"] = dict(discovery_lodo=report["curve"]["0"], sealed=sealed)
                continue
            report.update(sealed=sealed, geometry=diagnostics, direction_norm=float(np.linalg.norm(w)))
            report["alignment"] = {
                k: alignment(data[:, j] @ w, items, key, anchor_nulls[k])
                for k, (data, items, key) in anchors.items()
            }
    return reports


def subspace(discovery, sealed):
    """Uncentered discovery SVD. Project the same sealed interactions onto each basis."""
    train = contrasts(discovery)
    test = contrasts(sealed)["int"]
    total = np.square(test).sum()
    width = test.shape[1]
    ks = (1, 2, 4, 8)
    result = {}
    for key, matrix in train.items():
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        rank = int(np.sum(s > s[0] * max(matrix.shape) * np.finfo(s.dtype).eps))
        energy = np.square(test @ vt[:rank].T).sum(0)
        result[key] = dict(
            rank=rank, singular_values=s.tolist(),
            discovery_capture={str(k): float(np.square(s[:min(k, rank)]).sum() / (s @ s))
                               if rank else 0. for k in ks},
            sealed_capture={str(k): float(energy[:k].sum() / total) if total else 0. for k in ks},
            sealed_isotropic_floor={str(k): min(k, rank) / width for k in ks},
        )
    result["discovery_noise_floor"] = {str(k): k / len(discovery) for k in ks}
    return result


def _sign(delta):
    return np.where(delta.mean(0) >= 0, 1., -1.)


def localize(states, battery, top_k=10, seed=42):
    """Rank neurons by discovery LODO paired d. Orient anew in each training fold."""
    train, domains, test, sealed_domains, anchors = split_rows(np.asarray(states, float), battery)
    delta = contrasts(train)["int"]
    folds = []
    for domain in np.unique(domains):
        held = domains == domain
        folds.append(_sign(delta[~held]) * _paired_d(delta[held]))
    lodo = np.mean(folds, axis=0)
    signs = _sign(delta)
    indices = np.lexsort((-abs(delta.mean(0)), -lodo))[:top_k]
    population = _paired_d(contrasts(test)["int"]) * signs
    defined = population[np.isfinite(population)]
    rng = np.random.default_rng(seed)
    neurons = []
    for i in indices:
        scores = test[:, :, i] * signs[i]
        sealed = story_metrics(scores, sealed_domains)
        sealed.update(_nulls(scores, rng))
        neurons.append({
            "index": int(i), "sign": int(signs[i]),
            "discovery_lodo_d_int": float(lodo[i]) if np.isfinite(lodo[i]) else None,
            "sealed": sealed,
            "alignment": {name: alignment(data[:, i] * signs[i], items, key)
                          for name, (data, items, key) in anchors.items()},
        })
    return {
        "top_dimensions": neurons,
        "sealed_coordinate_d_int": {
            "count": len(population), "undefined": len(population) - len(defined),
            "mean": float(defined.mean()) if defined.size else None,
            "q95": float(np.quantile(defined, .95)) if defined.size else None,
            "q99": float(np.quantile(defined, .99)) if defined.size else None,
            "max": float(defined.max()) if defined.size else None,
        },
        "subspace": subspace(train, test),
    }
