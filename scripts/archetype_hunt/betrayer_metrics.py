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
    wins = (diff > 0).sum((0, 1)) + 0.5 * (diff == 0).sum((0, 1))
    return wins / (len(pos) * len(neg))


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
        "mean_margin": float(pos.mean() - neg.mean()),
        "paired_win_rate": float((pos > scores[:, CONTROLS[contrast]].max(1)).mean()),
        "win_vs_enemy": float((pos > scores[:, 1]).mean()),
        "win_vs_mistake": float((pos > scores[:, 2]).mean()),
    }


def macro_average(folds):
    result = {}
    for key in folds[0]:
        vals = [fold[key] for fold in folds]
        result[key] = float(np.mean(vals)) if None not in vals else None
    return result


def rank_layers(curve):
    """Exclude embeddings. Resolve AUROC ties by macro d, then by mean margin and depth."""
    eligible = [int(k) for k in curve if int(k) >= 1]
    if not eligible:
        raise ValueError("Need a post-block layer for selection")
    # Equal rational win rates can differ by one ulp after averaging folds.
    # Even across both readouts the battery resolution is coarser than 1e-4.
    rates = {k: round(curve[str(k)]["auroc"], 12) for k in eligible}
    missing_d = {rates[k] for k in eligible if curve[str(k)]["cohen_d"] is None}

    def key(layer):
        row = curve[str(layer)]
        # A constant class can make pooled d undefined. Fall back to margin for that tie.
        d = 0. if rates[layer] in missing_d else row["cohen_d"]
        return (-rates[layer], -d, -row["mean_margin"], layer)
    ranked = sorted(eligible, key=key)
    return ranked, sorted(k for k in eligible if rates[k] == rates[ranked[0]])


def nested_lodo(states, domains, layers, contrast="both_controls", method="mean_difference"):
    """[triplets, 3, layers, width] -> full discovery curve and nested outer folds."""
    x = np.asarray(states)
    domains = np.asarray(domains)
    names = np.unique(domains)
    if len(names) < 3 or x.shape[:3] != (len(domains), 3, len(layers)):
        raise ValueError("Need at least three domains and matching triplet/layer axes")
    inner_curves = {name: {} for name in names}
    held_scores = {name: {} for name in names}
    curve = {}
    for j, layer in enumerate(layers):
        states_j = x[:, :, j].astype(np.float64)
        folds = []
        for held in names:
            train = domains != held
            direction = fit_direction(states_j[train], contrast, method)
            metrics = story_metrics(states_j[~train] @ direction, contrast)
            folds.append(metrics)
            held_scores[held][layer] = metrics
            if layer == 0:
                continue
            inner = []
            for validation in names[names != held]:
                fit = train & (domains != validation)
                w = fit_direction(states_j[fit], contrast, method)
                scores = states_j[domains == validation] @ w
                inner.append(story_metrics(scores, contrast))
            inner_curves[held][str(layer)] = macro_average(inner)
        curve[str(layer)] = macro_average(folds)
    outer = {}
    for held in names:
        ranked, tied = rank_layers(inner_curves[held])
        best = ranked[0]
        outer[str(held)] = {"layer": best, "tied_peak_layers": tied,
                            "inner_auroc": inner_curves[held][str(best)]["auroc"],
                            "held_out": held_scores[held][best]}
    ranked, tied = rank_layers(curve)
    return {"curve": curve, "discovery_peak_layer": ranked[0], "tied_peak_layers": tied,
            "outer_folds": outer,
            "nested": macro_average([fold["held_out"] for fold in outer.values()])}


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


def _alignment(scores, items, key, random_scores=None, permutation_scores=None):
    roles = np.array([item["role_class"] for item in items])
    pos = roles == "betrayer"
    comparisons = {}
    for role in (*ROLES[1:], "all_non_betrayer"):
        neg = ~pos if role == "all_non_betrayer" else roles == role
        observed = float(auroc(scores[pos], scores[neg]))
        result = {"auroc": observed}
        if random_scores is not None:
            result["random_direction"] = _null(auroc(random_scores[pos], random_scores[neg]), observed)
        if permutation_scores is not None:
            result["discovery_triplet_permutation"] = _null(
                auroc(permutation_scores[pos], permutation_scores[neg]), observed)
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
            if layer in (0, report["discovery_peak_layer"]):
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
                if layer == 0:
                    report["layer0_floor"] = {"discovery_lodo": report["curve"]["0"],
                                              "sealed": metrics}
                else:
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

    def basis(matrix):
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        # Never count arbitrary SVD null-space completions as learned directions.
        rank = int((s > s[0] * max(matrix.shape) * np.finfo(s.dtype).eps).sum())
        return s, vt[:rank]

    def capture(projected, total):
        energy = (projected**2).sum(0)
        return {str(k): float(energy[:k].sum() / total) if total else 0. for k in ks}

    train, test = differences(discovery), differences(sealed)
    ks = (1, 2, 4, 8)
    s, vt = basis(train)
    _, controls = basis(discovery[:, 1] - discovery[:, 2])
    projected = test @ vt.T
    total = (test**2).sum()
    return {
        "discovery": dict(spectrum(s), variance_explained=capture(train @ vt.T, (train**2).sum())),
        "sealed_projection": dict(spectrum(np.linalg.svd(projected, compute_uv=False)),
                                  variance_explained=capture(projected, total)),
        # Equal energy over discovery samples is a reference for the training spectrum.
        # For isotropic independent sealed rows the denominator is the ambient width.
        "discovery_noise_floor": {str(k): k / len(train) for k in ks},
        "sealed_isotropic_floor": {str(k): min(k, len(vt)) / train.shape[1] for k in ks},
        "control_contrast_sealed_capture": capture(test @ controls.T, total),
    }


def _select_coordinates(train, domains, orders, top_k):
    """Rerun sign fitting, LODO and margin ranking for each within-triplet permutation.

    Rank sums give the fold AUROC for any positive assignment without materializing
    draws x triplets x arms x width. Compute the margin only for contenders.
    """
    n, _, width = train.shape
    k = min(top_k, width)
    folds = []
    for domain in np.unique(domains):
        held = domains == domain
        values = train[held].reshape(-1, width)
        folds.append((held, train[~held].reshape(-1, width), rankdata(values, axis=0)))
    for start in range(0, len(orders), 32):
        batch = orders[start:start+32]
        # +2 for positive, -1 per control. Sum has the sign of the centroid difference.
        labels = 3. * (batch[:, :, 0, None] == np.arange(3)) - 1.
        overall = labels.reshape(len(batch), -1) @ train.reshape(-1, width)
        auc = np.zeros_like(overall)
        for held, fit, ranks in folds:
            m = int(held.sum())
            weights = labels[:, held].reshape(len(batch), -1)
            pos_rank = ((weights + 1.) / 3.) @ ranks
            wins = pos_rank - m * (m + 1) / 2
            delta = labels[:, ~held].reshape(len(batch), -1) @ fit
            auc += np.where(delta >= 0, wins, 2 * m * m - wins) / (2 * m * m)
        auc /= len(folds)
        for order, row, delta in zip(batch, auc, overall):
            rates = row.round(12)
            contenders = np.flatnonzero(rates >= np.partition(rates, -k)[-k])
            signs = np.where(delta[contenders] >= 0, 1., -1.)
            signed = train[np.arange(n)[:, None, None], order[:, :, None], contenders] * signs
            margin = np.minimum(_cohen(signed[:, 0], signed[:, 1]),
                                _cohen(signed[:, 0], signed[:, 2]))
            best = np.lexsort((-margin, -rates[contenders]))[:k]
            yield contenders[best], signs[best], row[contenders[best]], margin[best]


def localize(states, battery, top_k=10, seed=42):
    """Select dimensions on discovery. All nulls are pointwise at this fixed layer.

    Sealed labels are exchangeable within matched pairs/triplets. Anchors are
    unpaired, so compare each rank against that rank after shuffling discovery
    roles and rerunning selection, leaving all canonical/lexical labels intact.
    """
    train, domains, sealed, anchors = split_rows(np.asarray(states, dtype=float), battery)
    rng = np.random.default_rng(seed)
    orders = np.broadcast_to(np.arange(3), (DRAWS + 1, len(train), 3)).copy()
    orders[1:] = rng.permuted(orders[1:], axis=2)
    selections = _select_coordinates(train, domains, orders, top_k)
    selected, signs, auc, margin = next(selections)
    null_indices, null_signs, _, _ = map(np.stack, zip(*selections))

    # Summarize all coordinates in bounded chunks, without choosing on sealed.
    direction = np.where(train[:, 0].mean(0) >= train[:, 1:].mean((0, 1)), 1., -1.)
    population = {}
    for contrast in CONTROLS:
        values = np.concatenate([
            auroc(*_groups(sealed[:, :, j:j+512] * direction[j:j+512], contrast))
            for j in range(0, len(direction), 512)
        ])
        population[contrast] = {"count": len(values), "mean": float(values.mean()),
                                "q95": float(np.quantile(values, .95)),
                                "q99": float(np.quantile(values, .99)), "max": float(values.max())}
    neurons = []
    for rank, i in enumerate(selected):
        scores = sealed[:, :, i] * signs[rank]
        tests = {}
        for contrast in CONTROLS:
            result = story_metrics(scores, contrast)
            result["label_permutation"] = _null(_permutation(scores, contrast, rng), result["auroc"])
            tests[contrast] = result
        neurons.append({
            "index": int(i), "sign": int(signs[rank]), "discovery_selection_lodo_auroc": float(auc[rank]),
            "min_discovery_d": _finite(margin[rank]), "sealed": tests,
            "alignment": {
                group: _alignment(data[:, i] * signs[rank], items, key,
                                  permutation_scores=data[:, null_indices[:, rank]] * null_signs[:, rank])
                for group, (data, items, key) in anchors.items()
            },
        })
    return {"top_dimensions": neurons, "sealed_coordinate_auroc": population,
            "subspace": subspace(train, sealed)}
