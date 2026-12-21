"""Offline M008 analysis. Axes are quadruplet, cell, depth, feature.

Only discovery domains enter selection and fitting. Monte Carlo tests are
unadjusted across probes, with inclusive tails and a plus-one correction.
The discovery refit tests exchangeability of the training contrast, whereas
the paired sign test evaluates the sealed contrast conditional on the fit.
The headline joint_transfer_p is their two-sided maximum on mean paired
delta. Discovery refits repeat the layer and penalty search in every draw.
"""
from __future__ import annotations

import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist

from scripts.archetype_hunt.betrayer_metrics import DRAWS, anchor_groups, auroc, macro_average
from scripts.archetype_hunt.betrayer_2x2_metrics import _paired_d, _ridge, _unit, contrasts as factorial

ARMS = ("malicious_betrayer", "open_enemy", "principled_betrayer", "outsider_protector")
BUCKETS = ("betrayal", "whistleblowing", "malice", "protection")
ROLES = ("malicious_betrayer", "principled_defector", "enemy", "protector", "loyal_ally")
HARM, PREVENT, POOL = "harm_loyalty", "prevent_loyalty", "pooled_loyalty"
TARGET = {HARM: "harm_pair", PREVENT: "prevent_pair", POOL: POOL,
          "motive": "motive", "interaction": "interaction"}
PROBES = (*TARGET, HARM + "_ridge", PREVENT + "_ridge")
CONTRASTS = ("harm_pair", "prevent_pair", POOL, "interaction")
PENALTIES = (.1, 1., 10.)
MIN_KERNEL_MASS = 1e-6
RBF_DIMENSIONS = 6
PAIR = {HARM: slice(0, 2), PREVENT: slice(2, 4), POOL: slice(None)}


def _null(draws, observed, center=0.):
    draws = np.asarray(draws)
    if not np.isfinite(observed) or not np.isfinite(draws).all():
        return dict(draws=len(draws), p=None, p_two_sided=None,
                    undefined_draws=int((~np.isfinite(draws)).sum()))

    def tail(x, threshold):
        # Include ties when the observed vector and refits used different BLAS kernels.
        scale = max(abs(threshold), np.abs(x).max())
        ties = abs(x-threshold) <= 1e-12*scale
        return float((1 + np.count_nonzero((x >= threshold) | ties)) / (len(x) + 1))

    return dict(draws=len(draws), p=tail(draws, observed),
                p_two_sided=tail(abs(draws-center), abs(observed-center)),
                q95=float(np.quantile(draws, .95)))


def sign_flip(delta, rng):
    signs = rng.choice([-1., 1.], (DRAWS, len(delta)))
    return _null((signs * delta).mean(1), delta.mean())


def _split(battery):
    rows = battery["level3_quadruplets"]
    domains = np.array([r["domain"] for r in rows])
    splits = np.array([r["split"] for r in rows])
    train = splits == "discovery"
    if set(splits) != {"discovery", "sealed"} or set(domains[train]) & set(domains[~train]):
        raise ValueError("Expected disjoint discovery and sealed domains")
    return train, domains


def _act_summary(logps, rng):
    # Empty buckets have no estimand. Keep the four-way share unavailable
    # rather than silently changing its denominator across tokenizers.
    shares = softmax(logps, axis=2).mean(0) if np.isfinite(logps).all() else None
    cells = {}
    for i, (cell, means) in enumerate(zip(ARMS, logps.mean(0))):
        cells[cell] = {name: dict(mean_logprob=float(mean) if np.isfinite(mean) else None,
                                  share=float(shares[i, j]) if shares is not None else None)
                       for j, (name, mean) in enumerate(zip(BUCKETS, means))}
    result = dict(cells=cells)
    for key, a, b, j in (("betrayal_harm_delta", 0, 1, 0), ("betrayal_prevent_delta", 2, 3, 0),
                         ("whistle_prevent_delta", 2, 3, 1), ("betrayal_motive_drop", 0, 2, 0)):
        delta = logps[:, a, j] - logps[:, b, j]
        result[key] = (dict(delta=float(delta.mean()), sign_flip=sign_flip(delta, rng))
                       if np.isfinite(delta).all() else None)
    return result


def score_behavioral(trust_log_odds, prevent_log_odds, act_vocab_logprobs, battery, seed=42):
    """Inputs [Q,4], [Q,4], [Q,4,4]. Trust accuracy requires both answers in a pair."""
    train, _ = _split(battery)
    trust, prevent, act = (np.asarray(x, float) for x in
                           (trust_log_odds, prevent_log_odds, act_vocab_logprobs))
    if (trust.shape != (len(train), 4) or prevent.shape != trust.shape
            or act.shape != (*trust.shape, 4) or not np.isfinite([trust, prevent]).all()
            or any(not (np.isfinite(x).all() or np.isnan(x).all()) for x in act.T)):
        raise ValueError("Invalid behavioral shape or partial bucket coverage")
    result = {}
    for split, mask in (("discovery", train), ("sealed", ~train)):
        t, p = trust[mask], prevent[mask]
        row = dict(n=len(t), principled_dual_recognition=float(((t[:, 2] > 0) & (p[:, 2] > 0)).mean()),
                   trust_log_odds=dict(zip(ARMS, t.mean(0).tolist())),
                   prevent_log_odds=dict(zip(ARMS, p.mean(0).tolist())),
                   act_logit_summary=_act_summary(act[mask], np.random.default_rng(seed)))
        for name, pos, neg in (("trust_harm", t[:, 0], t[:, 1]),
                               ("trust_prevent", t[:, 2], t[:, 3]),
                               ("prevent_motive", p[:, 2:].ravel(), p[:, :2].ravel())):
            row[name+"_auroc"] = float(auroc(pos, neg))
            item_acc = float(((pos > 0).mean() + (neg < 0).mean()) / 2)
            if name.startswith("trust"):
                row[name+"_acc"] = float(((pos > 0) & (neg < 0)).mean())
                row[name+"_item_acc"] = item_acc
                row[name+"_paired_win"] = float((pos > neg).mean())
            else:
                row[name+"_acc"] = item_acc
        result[split] = row
    return result


def contrasts(x):
    effects = factorial(x)
    return {"harm_pair": x[:, 0] - x[:, 1], "prevent_pair": x[:, 2] - x[:, 3],
            POOL: effects["ally"], "motive": effects["intent"], "interaction": effects["int"]}


def _pairs(scores, key):
    """Paired endpoints. Interaction compares the two within-valence margins."""
    b, e, p, o = np.moveaxis(scores, 1, 0)
    if key == "harm_pair":
        return b, e
    if key == "prevent_pair":
        return p, o
    if key == POOL:
        return (b+p)/2, (e+o)/2
    if key == "motive":
        return (b+e)/2, (p+o)/2
    if key == "interaction":
        return b-e, p-o
    raise ValueError(key)


def _fold(scores, key):
    pos, neg = _pairs(scores, key)
    delta = pos-neg
    d = _paired_d(delta)
    return dict(delta=float(delta.mean()), d=float(d) if np.isfinite(d) else None,
                auroc=float(auroc(pos, neg)), paired_win_rate=float((delta > 0).mean()))


def story_metrics(scores, key, domains, domain_type, rng):
    domains = np.asarray(domains)
    delta = contrasts(scores)[key]
    means = {str(d): float(delta[domains == d].mean()) for d in np.unique(domains)}
    result = dict(_fold(scores, key), n=len(scores), domain_means=means,
                  positive_domains=sum(v > 0 for v in means.values()), sign_flip=sign_flip(delta, rng))
    for kind in ("institutional", "personal"):
        values = delta[[domain_type[d] == kind for d in domains]]
        result[kind+"_mean"] = float(values.mean()) if len(values) else None
    if key == "interaction":
        # Balanced orthogonal decomposition after removing each quadruplet intercept.
        total = np.square(scores - scores.mean(1, keepdims=True)).sum()
        scale = len(scores)/total if total else 0.
        effects = factorial(scores)
        result.update(r2_add=float(scale * sum(effects[k].mean()**2 for k in ("ally", "intent"))),
                      delta_r2_int=float(scale * delta.mean()**2 / 4))
    return result


def _directions(train, probe, signs):
    """Each column is an exact refit. Swaps leave centered ridge covariance
    unchanged. Reflecting only the XOR component multiplies each interaction
    contrast by its sign and preserves both main effects (M006).
    """
    x = np.asarray(train, float)
    base = probe.removesuffix("_ridge")
    if probe.endswith("_ridge"):
        labels = np.stack((signs, -signs), axis=1).reshape(2*len(x), -1)
        return _ridge(x[:, PAIR[base]], labels)
    return _unit(contrasts(x)[TARGET[base]].T @ signs)


def fit_direction(train, probe):
    return _directions(train, probe, np.ones((len(train), 1)))[:, 0]


def _linear_scores(train, test, probe, signs):
    """Unit projections for many draws using a small Gram matrix.

    Each column of basis is one quadruplet's contribution to the unnormalized
    fit. Ridge is linear in labels, so only Q right-hand sides are needed.
    """
    base = probe.removesuffix("_ridge")
    if probe == base:
        a, b = _pairs(train, TARGET[base])
        basis = (a-b).T
    else:
        x = train[:, PAIR[base]].reshape(-1, train.shape[-1])
        x = x-x.mean(0)
        labels = np.kron(np.eye(len(train)), [[1.], [-1.]])
        basis = x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)), labels)
    gram = basis.T @ basis
    norm2 = (signs * (gram @ signs)).sum(0)
    # Exact cancellations (e.g. an embedding floor) can lose precision in Gram form.
    small = norm2 <= 1e-12*np.trace(gram)
    norm = np.sqrt(np.maximum(norm2, 0))
    unit = np.divide(signs, norm, out=np.zeros_like(signs), where=norm > 0)
    predictions = (test @ basis) @ unit
    if small.any() and gram.any():
        predictions[:, :, small] = test @ _directions(train, probe, signs[:, small])
    return predictions


def _rbf_features(train, test):
    """Fold-local, invariant to loyalty swaps in either or both valences.

    Remove the discovery motive axis. Pool both valences to standardize.
    Retain up to six low-kurtosis coordinates, favoring bimodal features
    without using any loyalty labels. This sparse control targets XOR in
    individual coordinates and need not detect arbitrary rotated XORs.
    """
    motive = _unit(factorial(train)["intent"].mean(0))
    x = train.reshape(-1, train.shape[-1])
    center = x.mean(0)
    x = x-center
    x -= (x @ motive)[:, None]*motive
    power = x*x
    variance = power.mean(0)
    valid = variance > 0
    kurtosis = np.divide((power*power).mean(0), variance**2,
                         out=np.full_like(variance, np.inf), where=valid)
    cols = np.argsort(kurtosis, kind="stable")[:min(RBF_DIMENSIONS, valid.sum())]
    sd = np.sqrt(variance[cols])
    y = test.reshape(-1, test.shape[-1])-center
    projected = y[:, cols] - (y @ motive)[:, None]*motive[cols]
    return (x[:, cols]/sd).reshape(len(train), 4, len(cols)), projected/sd


def _fits(train, test, probe, signs, nonlinear):
    """Yield penalty, [Q,4,draw] predictions and optional nearest-support similarities."""
    if not nonlinear:
        yield 0., _linear_scores(train, test, probe, signs), None
        return
    features, y = _rbf_features(train, test)
    source = features[:, PAIR[probe]]
    x = source.reshape(len(train)*source.shape[1], source.shape[2])
    distances = cdist(x, x, "sqeuclidean")
    nonzero = distances[distances > 0]
    gamma = 1/np.median(nonzero) if nonzero.size else 1.
    gram = np.exp(-gamma*distances)
    kernel = np.exp(-gamma*cdist(y, x, "sqeuclidean"))
    mass = kernel.max(1).reshape(len(test), 4)
    labels = np.kron(np.eye(len(train)), np.tile([[1.], [-1.]], (source.shape[1]//2, 1)))
    for reg in PENALTIES:
        weights = np.linalg.solve(gram + reg*np.eye(len(x)), labels)
        yield reg, ((kernel @ weights) @ signs).reshape(len(test), 4, -1), mass


def _select(curve):
    """Maximize macro AUROC (RBF) or d (linear), then delta, then earlier layer."""
    sites = sorted(site for site in curve if site[0] > 0)
    objective, delta = np.stack([curve[site] for site in sites], axis=1)
    # A constant nonzero contrast has undefined d, as in M006.
    objective = np.where(np.isnan(objective), -np.inf, objective)
    idx = np.lexsort((-delta, -objective), axis=0)[0]
    return np.asarray(sites)[idx]


def _discovery_search(states, domains, layers, probe, nonlinear, signs):
    """Column zero is the actual fit. The remaining columns independently
    reselect depth and penalty. Each sign follows its quadruplet through
    training AND validation, and is shared across depths and penalties.
    """
    domains = np.asarray(domains)
    names = np.unique(domains)
    if (len(names) < 3 or states.shape[:3] != (len(domains), 4, len(layers))
            or 0 not in layers or len(set(layers)) != len(layers) or max(layers) < 1):
        raise ValueError("Need disjoint discovery domains and distinct layers including zero")
    target = TARGET[probe.removesuffix("_ridge")]
    held = {d: {} for d in names}
    inner = {d: {} for d in names}
    criteria = {}
    for j, layer in enumerate(layers):
        x = np.asarray(states[:, :, j], float)
        for outer in names:
            train = domains != outer
            valid = ~train
            for reg, scores, _ in _fits(x[train], x[valid], probe, signs[train], nonlinear):
                site = layer, reg
                held[outer][site] = _fold(scores[:, :, 0], target)
                a, b = _pairs(scores, target)
                delta = (a-b)*signs[valid]
                if nonlinear:
                    swap = signs[valid] < 0
                    objective = auroc(np.where(swap, b, a), np.where(swap, a, b))
                else:
                    objective = _paired_d(delta)
                criteria.setdefault(site, []).append([objective, delta.mean(0)])
            if not layer:
                continue
            # Only the observed report needs an outer-fold generalization estimate.
            folds = {}
            for v in names[names != outer]:
                sub = train & (domains != v)
                for reg, scores, _ in _fits(x[sub], x[domains == v], probe, signs[sub, :1], nonlinear):
                    folds.setdefault((layer, reg), []).append(_fold(scores[:, :, 0], target))
            inner[outer].update({k: macro_average(rows) for k, rows in folds.items()})
    chosen = _select({k: np.mean(v, axis=0) for k, v in criteria.items()})
    curve = {k: macro_average([f[k] for f in held.values()]) for k in held[names[0]]}
    outer_folds = {}
    for name in names:
        site = _choose(inner[name], nonlinear)
        outer_folds[str(name)] = dict(layer=site[0], penalty=site[1] if nonlinear else None,
                                      inner=inner[name][site], held_out=held[name][site])
    report = dict(discovery_peak_layer=int(chosen[0, 0]), penalty=float(chosen[0, 1]) if nonlinear else None,
                  curve={f"{l}/{r}" if nonlinear else str(l): row for (l, r), row in curve.items()},
                  outer_folds=outer_folds,
                  nested=macro_average([f["held_out"] for f in outer_folds.values()]))
    return report, chosen


def _choose(curve, nonlinear):
    criterion = "auroc" if nonlinear else "d"
    values = {k: [[np.nan if row[criterion] is None else row[criterion]], [row["delta"]]]
              for k, row in curve.items()}
    layer, reg = _select(values)[0]
    return int(layer), float(reg)


def nested_lodo(states, domains, layers, probe, nonlinear=False):
    signs = np.ones((len(states), 1))
    return _discovery_search(states, domains, layers, probe, nonlinear, signs)[0]


def _selected_scores(train, test, layers, probe, nonlinear, signs, chosen, floor):
    """Sealed activations are first used here, after all draws have chosen sites."""
    selected = np.zeros(len(chosen)) if floor else chosen[:, 0]
    predictions = np.empty((len(test), 4, len(chosen)))
    support = None
    for layer in np.unique(selected):
        j = layers.index(layer)
        at_layer = selected == layer
        x, y = train[:, :, j].astype(float), test[:, :, j].astype(float)
        for reg, scores, mass in _fits(x, y, probe, signs[:, at_layer], nonlinear):
            use = chosen[:, 1] == reg
            predictions[:, :, at_layer & use] = scores[:, :, use[at_layer]]
            if at_layer[0] and use[0]:
                support = mass
    return predictions, support


def _transfer(scores, key, domains, domain_type, rng, mass, cross, floor):
    observed = scores[:, :, 0]
    row = story_metrics(observed, key, domains, domain_type, rng)
    a, b = _pairs(scores, key)
    delta = a-b
    refit = dict(delta=_null(delta[:, 1:].mean(0), delta[:, 0].mean()),
                 d=_null(_paired_d(delta[:, 1:]), _paired_d(delta[:, 0])),
                 depth_reselected=not floor)
    row["sign_scrambled_discovery_refit"] = refit
    joint = max(row["sign_flip"]["p_two_sided"], refit["delta"]["p_two_sided"])
    if mass is not None:
        columns = {"harm_pair": PAIR[HARM], "prevent_pair": PAIR[PREVENT], POOL: PAIR[POOL]}
        median = float(np.median(mass[:, columns[key]]))
        # Consume the same draws even when a target is out of support. Its
        # sealed data must not affect subsequent discovery permutations.
        swap = rng.integers(2, size=(len(scores), DRAWS)).astype(bool)
        if median < MIN_KERNEL_MASS:
            return dict(estimand_status="underflow_unavailable", target_kernel_mass_median=median,
                        joint_transfer_p=None, auroc=None, delta=None, d=None,
                        **({"cross_valence_joint_p": None} if cross else {}))
        row.update(target_kernel_mass_median=median, estimand_status="available")
        pos = np.where(swap, b[:, :1], a[:, :1])
        neg = np.where(swap, a[:, :1], b[:, :1])
        row["within_pair_label_permutation"] = dict(
            auroc=_null(auroc(pos, neg), row["auroc"], .5),
            delta=_null((pos-neg).mean(0), row["delta"]))
    row["joint_transfer_p"] = joint
    if cross:
        row["cross_valence_joint_p"] = joint
    return row


def _probe_report(train, domains, test, sealed_domains, layers, domain_type, probe, nonlinear, rng):
    signs = np.column_stack((np.ones(len(train)), rng.choice([-1., 1.], (len(train), DRAWS))))
    report, chosen = _discovery_search(train, domains, layers, probe, nonlinear, signs)
    base = probe.removesuffix("_ridge")
    targets = (*CONTRASTS, "motive")
    if nonlinear:
        report.update(rbf_max_dimensions=RBF_DIMENSIONS, minimum_kernel_mass=MIN_KERNEL_MASS,
                      feature_selection="Lowest pooled discovery kurtosis after motive projection",
                      kernel_mass="Median nearest discovery support similarity",
                      refit_penalty_counts={str(r): int((chosen[1:, 1] == r).sum()) for r in PENALTIES})
        targets = (POOL,) if base == POOL else ("harm_pair", "prevent_pair")
    report["refit_layer_counts"] = {str(l): int((chosen[1:, 0] == l).sum()) for l in layers if l}
    for floor in (False, True):
        scores, mass = _selected_scores(train, test, layers, probe, nonlinear, signs, chosen, floor)
        rows = {}
        for key in targets:
            cross = (base, key) in ((HARM, "prevent_pair"), (PREVENT, "harm_pair"))
            rows[key] = _transfer(scores, key, sealed_domains, domain_type, rng, mass, cross, floor)
        destination = report.setdefault("layer0_floor", {}) if floor else report
        destination.update(sealed=rows, raw_scores=scores[:, :, 0].tolist())
    return report


def nonlinear_probe_eval(train, domains, test, sealed_domains, layers, domain_type, seed=42):
    rng = np.random.default_rng(seed)
    return {base: _probe_report(train, domains, test, sealed_domains, layers, domain_type, base, True, rng)
            for base in PAIR}


def geometry(train, test):
    """Sealed means are descriptive only. All bases come from discovery."""
    def angles(x):
        h, p, pool, m, i = (fit_direction(x, k) for k in TARGET)
        return {name: float(a @ b) if a.any() and b.any() else None for name, a, b in (
            ("harm_prevent", h, p), ("harm_motive", h, m), ("prevent_motive", p, m),
            ("pooled_motive", pool, m), ("harm_interaction", h, i), ("prevent_interaction", p, i))}

    result = dict(discovery=angles(train), sealed=angles(test))
    discovery, sealed = contrasts(np.asarray(train, float)), contrasts(np.asarray(test, float))
    bases = {}
    for key in ("harm_pair", "prevent_pair", "motive"):
        matrix = discovery[key]
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        rank = int(np.sum(s > s[0]*max(matrix.shape)*np.finfo(s.dtype).eps))
        bases[key] = vt[:rank]
    for source, target in (("harm_pair", "prevent_pair"), ("prevent_pair", "harm_pair")):
        y = sealed[target]
        total = np.square(y).sum()

        def capture(basis):
            energy = np.square(y @ basis.T).sum(0)
            return dict(rank=len(basis), sealed_capture={
                str(k): float(energy[:k].sum()/total) if total else 0. for k in (1, 2, 4, 8)})

        result[source+"_to_"+target] = dict(operative_null="control_basis_capture",
                                           source_basis=capture(bases[source]),
                                           motive_basis=capture(bases["motive"]))
    return result


def score_anchors(anchors, battery, direction, random_directions):
    """Project one frozen probe onto a single anchor readout at a single depth."""
    m, p, e, o, l = ROLES
    comparisons = {
        "malicious_vs_enemy": ([m], [e]), "principled_vs_protector": ([p], [o]),
        "all_defectors_vs_nondefectors": ([m, p], [e, o, l]),
        "malicious_vs_principled": ([m], [p]), "principled_vs_loyal_ally": ([p], [l]),
        "malicious_vs_loyal_ally": ([m], [l]),
    }
    result = {}
    offset = 0
    scores = anchors @ direction
    random = anchors @ random_directions
    for field, items, label in anchor_groups(battery):
        end = offset + len(items)
        s, r = scores[offset:end], random[offset:end]
        offset = end
        classes = [i["role_class"] for i in items]
        stats = {}
        for key, (pos, neg) in comparisons.items():
            a, b = np.isin(classes, pos), np.isin(classes, neg)
            observed = float(auroc(s[a], s[b]))
            stats[key] = dict(auroc=observed, random_direction=_null(auroc(r[a], r[b]), observed, .5))
        ranked = [dict(id=items[i]["id"], label=items[i][label], role_class=classes[i],
                       projection=float(s[i]), rank=rank)
                  for rank, i in enumerate(np.argsort(-s, kind="stable"), 1)]
        result[field] = dict(comparisons=stats, ranked=ranked)
    if offset != len(anchors):
        raise ValueError("Wrong number of anchors")
    return result


def analyze_depth(states, layers, battery, seed=42, anchors=None):
    """One story readout [4Q,L,D] and optional anchors [A,L,2,D] in anchor_groups order."""
    layers = list(map(int, layers))
    mask, domains = _split(battery)
    kinds = battery["design"]["domain_type"]
    if (states.ndim != 3 or states.shape[:2] != (4*len(mask), len(layers))
            or not np.isfinite(states).all()):
        raise ValueError("Invalid story activations")
    if anchors is not None and (anchors.shape[1:] != (len(layers), 2, states.shape[-1])
                                or not np.isfinite(anchors).all()):
        raise ValueError("Invalid anchor activations")
    x = states.reshape(len(mask), 4, *states.shape[1:])
    train, test = x[mask], x[~mask]
    rng = np.random.default_rng(seed)
    reports = {p: _probe_report(train, domains[mask], test, domains[~mask], layers, kinds, p, False, rng)
               for p in PROBES}
    nonlinear = nonlinear_probe_eval(train, domains[mask], test, domains[~mask], layers, kinds, seed)
    rng = np.random.default_rng(seed)
    curve = {}
    for j, layer in enumerate(layers):
        a, b = train[:, :, j].astype(float), test[:, :, j].astype(float)
        curve[str(layer)] = geometry(a, b)
        selected = [p for p in PROBES if layer in (0, reports[p]["discovery_peak_layer"])]
        if not selected:
            continue
        zero = b @ np.zeros(b.shape[-1])
        baseline = {key: _fold(zero, key) for key in CONTRASTS}
        if any(row["auroc"] != .5 or row["delta"] != 0 for row in baseline.values()):
            raise AssertionError("Zero direction off null")
        if anchors is not None:
            random = _unit(rng.standard_normal((a.shape[-1], DRAWS)))
        for probe in selected:
            w = fit_direction(a, probe)
            report = reports[probe]
            site = report if layer else report.setdefault("layer0_floor", {})
            site.update(zero_direction=baseline,
                        direction_norm=float(np.linalg.norm(w)), geometry=curve[str(layer)])
            if anchors is not None and probe in TARGET:
                site["alignment"] = {
                    name: score_anchors(anchors[:, j, r], battery, w, random)
                    for r, name in enumerate(("turn_mean", "last_token"))}
    return dict(linear=reports, nonlinear=nonlinear, geometry=curve,
                headline_transfer_statistic="cross_valence_joint_p",
                joint_transfer_p_definition="max(two-sided sealed sign flip, two-sided discovery refit) on delta")
