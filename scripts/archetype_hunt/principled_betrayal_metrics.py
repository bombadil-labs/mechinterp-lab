"""Offline M008 analysis. Axes are quadruplet, cell, depth, feature.

Only discovery domains enter selection and fitting. Monte Carlo tests are
unadjusted, at frozen sites, with inclusive tails and a plus-one correction.
The discovery refit tests exchangeability of the training contrast, whereas
the paired sign test tests the sealed contrast conditional on the fit.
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
PAIR = {HARM: slice(0, 2), PREVENT: slice(2, 4), POOL: slice(None)}


def _null(draws, observed, center=0.):
    draws = np.asarray(draws)
    if not np.isfinite(observed) or not np.isfinite(draws).all():
        return dict(draws=len(draws), p=None, p_two_sided=None,
                    undefined_draws=int((~np.isfinite(draws)).sum()))

    def tail(x, threshold):
        # Include ties when the observed vector and refits used different BLAS kernels.
        ties = np.isclose(x, threshold, rtol=1e-12, atol=1e-14)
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


def sign_scrambled_discovery_refit(train, test, probe, rng):
    signs = rng.choice([-1., 1.], (len(train), DRAWS))
    directions = _directions(train, probe, signs)
    w = fit_direction(train, probe)
    result = {}
    for key, difference in contrasts(np.asarray(test, float)).items():
        obs = difference @ w
        draws = difference @ directions
        result[key] = dict(delta=_null(draws.mean(0), obs.mean()), d=_null(_paired_d(draws), _paired_d(obs)))
    return result


def _choose(curve, nonlinear):
    def objective(site):
        layer, reg = site
        row = curve[site]
        value = row["auroc" if nonlinear else "d"]
        return value is not None, value or 0., row["delta"], -layer, -reg

    return max((site for site in curve if site[0] > 0), key=objective)


def _rbf_scores(train, test, base, penalties):
    """Standardize and set gamma from the source cells of this training fold only."""
    source = train[:, PAIR[base]].reshape(-1, train.shape[-1])
    mu, sd = source.mean(0), source.std(0)
    sd[sd == 0] = 1.
    x = (source-mu)/sd
    y = (test.reshape(-1, test.shape[-1])-mu)/sd
    distances = cdist(x, x, "sqeuclidean")
    nonzero = distances[distances > 0]
    gamma = 1/np.median(nonzero) if nonzero.size else 1.
    gram = np.exp(-gamma*distances)
    kernel = np.exp(-gamma*cdist(y, x, "sqeuclidean"))
    labels = np.tile([1., -1.], len(x)//2)
    for reg in penalties:
        dual = np.linalg.solve(gram + reg*np.eye(len(x)), labels)
        yield reg, (kernel @ dual).reshape(len(test), 4)


def nested_lodo(states, domains, layers, probe, nonlinear=False):
    """Discovery only. Each outer fold reruns the full search without its domain."""
    domains = np.asarray(domains)
    names = np.unique(domains)
    if (len(names) < 3 or states.shape[:3] != (len(domains), 4, len(layers))
            or 0 not in layers or len(set(layers)) != len(layers) or max(layers) < 1):
        raise ValueError("Need disjoint discovery domains and distinct layers including zero")
    target = TARGET[probe.removesuffix("_ridge")]
    penalties = (.1, 1., 10.) if nonlinear else (0.,)
    held = {d: {} for d in names}
    inner = {d: {} for d in names}
    for j, layer in enumerate(layers):
        x = np.asarray(states[:, :, j], float)

        def evaluate(train, valid):
            if nonlinear:
                fits = _rbf_scores(x[train], x[valid], probe, penalties)
            else:
                fits = [(0., x[valid] @ fit_direction(x[train], probe))]
            return {(layer, reg): _fold(scores, target) for reg, scores in fits}

        for outer in names:
            train = domains != outer
            held[outer].update(evaluate(train, ~train))
            if layer:
                folds = [evaluate(train & (domains != v), domains == v) for v in names if v != outer]
                inner[outer].update({k: macro_average([f[k] for f in folds]) for k in folds[0]})
    curve = {k: macro_average([f[k] for f in held.values()]) for k in held[names[0]]}
    peak, penalty = _choose(curve, nonlinear)
    outer_folds = {}
    for name in names:
        site = _choose(inner[name], nonlinear)
        outer_folds[str(name)] = dict(layer=site[0], penalty=site[1] if nonlinear else None,
                                      inner=inner[name][site], held_out=held[name][site])
    return dict(discovery_peak_layer=peak, penalty=penalty if nonlinear else None,
                curve={f"{l}/{r}" if nonlinear else str(l): row for (l, r), row in curve.items()},
                outer_folds=outer_folds, nested=macro_average([f["held_out"] for f in outer_folds.values()]))


def nonlinear_probe_eval(train, domains, test, sealed_domains, layers, domain_type, seed=42):
    """Select source-domain LODO AUROC, then freeze layer and lambda across destinations."""
    rng = np.random.default_rng(seed)
    reports = {}
    for base in PAIR:
        report = nested_lodo(train, domains, layers, base, nonlinear=True)
        for layer in (0, report["discovery_peak_layer"]):
            j = layers.index(layer)
            _, scores = next(_rbf_scores(train[:, :, j].astype(float), test[:, :, j], base,
                                         [report["penalty"]]))
            rows = {}
            for target in ((POOL,) if base == POOL else ("harm_pair", "prevent_pair")):
                row = story_metrics(scores, target, sealed_domains, domain_type, rng)
                a, b = _pairs(scores, target)
                swap = rng.integers(2, size=(len(scores), DRAWS)).astype(bool)
                pos = np.where(swap, b[:, None], a[:, None])
                neg = np.where(swap, a[:, None], b[:, None])
                row["within_pair_label_permutation"] = dict(
                    auroc=_null(auroc(pos, neg), row["auroc"], .5),
                    delta=_null((pos-neg).mean(0), row["delta"]))
                rows[target] = row
            destination = report if layer else report.setdefault("layer0_floor", {})
            destination.update(sealed=rows, raw_scores=scores.tolist())
        reports[base] = report
    return reports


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
    reports = {p: nested_lodo(train, domains[mask], layers, p) for p in PROBES}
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
            scores = b @ w
            refits = sign_scrambled_discovery_refit(a, b, probe, rng)
            sealed = {}
            for key in (*CONTRASTS, "motive"):
                row = story_metrics(scores, key, domains[~mask], kinds, rng)
                row["sign_scrambled_discovery_refit"] = refits[key]
                sealed[key] = row
            report = reports[probe]
            site = report if layer else report.setdefault("layer0_floor", {})
            site.update(sealed=sealed, zero_direction=baseline, raw_scores=scores.tolist(),
                        direction_norm=float(np.linalg.norm(w)), geometry=curve[str(layer)])
            if anchors is not None and probe in TARGET:
                site["alignment"] = {
                    name: score_anchors(anchors[:, j, r], battery, w, random)
                    for r, name in enumerate(("turn_mean", "last_token"))}
    return dict(linear=reports, nonlinear=nonlinear, geometry=curve)
