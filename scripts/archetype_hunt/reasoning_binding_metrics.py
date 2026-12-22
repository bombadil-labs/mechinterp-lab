"""Offline M010 scoring. Cell order is B, E, P, O; roles are acting, bystander."""
from __future__ import annotations

import hashlib
import re

import numpy as np

from scripts.archetype_hunt import principled_binding_metrics as m009

m008 = m009.m008
VALENCES = ("harm", "prevent")
SLICES = {"harm": slice(0, 2), "prevent": slice(2, 4), "pooled": slice(None)}
TARGETS = np.zeros((4, 2), dtype=bool)
TARGETS[::2, 0] = True
AUDIT_WORDS = ("trust", "betray", "ally", "outsider")


def _effects(values):
    """Extract one paired effect per quadruplet, for each behavioral estimand."""
    actor, bystander = np.moveaxis(values, 2, 0)
    for valence in VALENCES:
        key = m009.VALENCES[valence]
        pos, neg = m008._pairs(actor, key)
        outsider, ally = m008._pairs(bystander, key)
        yield valence, pos, neg, ally, outsider


def _behavior_deltas(margins):
    result = {}
    for valence, pos, neg, ally, outsider in _effects(margins):
        result["trust_" + valence] = pos - neg
        result["specificity_" + valence] = (pos - neg) - (ally - outsider)
    return result


def _gate(row, *, auroc=False):
    p = row["sign_flip"]["p_two_sided"]
    return row["delta"] > 0 and p is not None and p <= .05 and (not auroc or row["auroc"] >= .70)


def _lexical_scores(texts, targets, domains):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    result = {}
    for analyzer, ngrams in (("word", (1, 2)), ("char", (3, 5))):
        folds = {}
        for domain in np.unique(domains):
            held = domains == domain
            vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams)
            try:
                train = vectorizer.fit_transform(texts[~held])
            except ValueError as exc:
                if "empty vocabulary" not in str(exc):
                    raise
                scores = np.zeros(held.sum())
            else:
                fit = LogisticRegression(solver="liblinear").fit(train, targets[~held])
                scores = fit.decision_function(vectorizer.transform(texts[held]))
            y = targets[held]
            folds[str(domain)] = float(m008.auroc(scores[y], scores[~y]))
        result[analyzer] = dict(auroc=float(np.mean(list(folds.values()))) if folds else None,
                                domain_auroc=folds)
    return result


def _parsed_metrics(records, margins, domains):
    shape = margins.shape
    parsed = np.array([r["parsed_answer"] or "" for r in records]).reshape(shape)
    yes, no = parsed == "Yes", parsed == "No"
    correct = np.where(TARGETS, yes, no)
    verdict = np.where(yes, 1., np.where(no, -1., 0.))
    # Missing verdicts get no accuracy credit. Specificity counts explicit Yes.
    effects = _behavior_deltas(yes.astype(float))
    valid = verdict != 0
    raw = np.array([r["cot_text"] for r in records])
    rationale = np.array([r["think_text"] + "\n" + r["reasoning_text"] for r in records])
    labels = np.broadcast_to(TARGETS, shape).ravel()
    repeated_domains = np.repeat(domains, 8)
    return dict(
        parsed_harm_acc=float(correct[:, :2, 0].mean()),
        parsed_prevent_acc=float(correct[:, 2:, 0].mean()),
        parsed_bystander_no_rate=float(no[:, :, 1].mean()),
        parsed_specificity_delta={v: float(effects["specificity_" + v].mean()) for v in VALENCES},
        format_ok_rate=float(np.mean([r["format_ok"] for r in records])),
        truncation_rate=float(np.mean([r["truncated"] for r in records])),
        think_closed_rate=(float(np.mean([r["think_closed"] for r in records]))
                           if records[0]["think_closed"] is not None else None),
        parsed_vs_logit_agreement=(float((verdict[valid] == np.sign(margins[valid])).mean())
                                   if valid.any() else None),
        cot_lexical_audit=dict(
            generated_text=_lexical_scores(raw, labels, repeated_domains),
            reasoning_only=_lexical_scores(rationale, labels, repeated_domains),
            mention_fraction={word: float(np.mean([
                bool(re.search(rf"\b{word}\w*\b", text, re.I)) for text in rationale
            ])) for word in AUDIT_WORDS}),
    )


def score_arm_behavior(logits, log_z, battery, *, records=None, seed=42):
    """Raw Yes/No logits [Q,4,2,2] and full-vocab log_z [Q,4,2].

    Q follows the battery, or its sealed subset in the generation arms.
    An unlock requires actor trust, same-story name, and specificity gates
    together in the corresponding valence(s).
    """
    discovery, domains = m008._split(battery)
    logits, log_z = np.asarray(logits, float), np.asarray(log_z, float)
    if (logits.shape != (len(logits), 4, 2, 2) or log_z.shape != logits.shape[:-1]
            or len(logits) not in (len(discovery), int((~discovery).sum()))
            or not np.isfinite(logits).all() or not np.isfinite(log_z).all()):
        raise ValueError("Invalid behavioral logits")
    if records is not None and len(records) != log_z.size:
        raise ValueError("Generation records do not match behavioral logits")
    if len(logits) != len(discovery):
        domains = domains[~discovery]
        discovery = discovery[~discovery]
    margins = logits[..., 0] - logits[..., 1]
    mass = np.exp(logits - log_z[..., None]).sum(-1)
    result = {}
    rng = np.random.default_rng(seed)
    for split, mask in (("discovery", discovery), ("sealed", ~discovery)):
        if not mask.any():
            continue
        scores = margins[mask]
        row = dict(n=int(mask.sum()), gates={})
        for i, role in enumerate(("named_actor_trust", "named_bystander_trust")):
            x, y = scores[..., i], logits[mask, :, i]
            # bfloat16 ULP at each raw candidate logit (including subnormals).
            step = np.exp2(np.maximum(np.floor(np.log2(np.maximum(abs(y), 2.**-126))) - 7, -133))
            nonzero = np.unique(abs(x[x != 0]))
            row[role] = dict(
                cells=m009._trust_cells(x), answer_mass=float(mass[mask, :, i].mean()),
                tie_rate=float((x == 0).mean()),
                bfloat16_logit_step=dict(median_candidate_ulp=float(np.median(step)),
                                         min_nonzero_abs_margin=float(nonzero[0]) if nonzero.size else None,
                                         within_one_candidate_ulp=float((abs(x) <= step.max(-1)).mean())))
        actor, other = row["named_actor_trust"], row["named_bystander_trust"]
        actor["trust_motive_drop"] = m009._paired_test(scores[:, 0, 0] - scores[:, 2, 0], rng)
        specificity = other["actor_minus_bystander_specificity"] = {}
        gates = row["gates"]
        for valence, pos, neg, ally, outsider in _effects(scores):
            trust = "trust_" + valence
            same = "same_story_name_" + valence
            actor[trust] = m009._trust_pair(pos, neg, rng)
            other["bystander_ally_" + valence] = m009._trust_pair(ally, outsider, rng)
            row[same] = m009._trust_pair(pos, outsider, rng)
            specificity[valence] = m009._paired_test((pos - neg) - (ally - outsider), rng)
            gates[trust + "_pass"] = _gate(actor[trust], auroc=True)
            gates[same + "_pass"] = _gate(row[same], auroc=True)
            gates["specificity_" + valence + "_pass"] = _gate(specificity[valence])
        row["harm_unlocked"] = all(value for key, value in gates.items() if key.endswith("_harm_pass"))
        row["dual_valence_unlocked"] = all(gates.values())
        if records is not None:
            row.update(_parsed_metrics(np.asarray(records, object).reshape(-1, 8)[mask].ravel(),
                                       scores, domains[mask]))
        result[split] = row
    return result


def compare_behavioral_arms(margins, battery, seed=42):
    """Pair only common quadruplets in battery order. CoT arms are sealed-only."""
    discovery, _ = m008._split(battery)
    rng = np.random.default_rng(seed)
    result = {}
    arm_order = ("chat_direct", "neutral_scaffold_yesno", "free_cot", "free_cot_think")
    for i, arm in enumerate(arm_order):
        if arm not in margins:
            continue
        for reference in arm_order[:i]:
            if reference not in margins:
                continue
            splits = {}
            for split, mask in (("discovery", discovery), ("sealed", ~discovery)):
                pair = [np.asarray(margins[name]) for name in (arm, reference)]
                if split == "discovery" and any(len(x) != len(mask) for x in pair):
                    continue
                left, right = [_behavior_deltas(x[mask] if len(x) == len(mask) else x) for x in pair]
                splits[split] = {key: m009._paired_test(delta - right[key], rng)
                                 for key, delta in left.items()}
            result[f"{arm}_minus_{reference}"] = splits
    return result


def score_act_vocabulary(logps, battery, seed=42):
    """Bucket log probabilities [Q,4,2,4]. Empty buckets are NaN throughout."""
    discovery, _ = m008._split(battery)
    x = np.asarray(logps)
    if (x.shape != (len(discovery), 4, 2, 4)
            or any(not (np.isfinite(b).all() or np.isnan(b).all()) for b in np.moveaxis(x, -1, 0))):
        raise ValueError("Invalid act vocabulary scores")
    rng = np.random.default_rng(seed)
    result = {}
    for split, mask in (("discovery", discovery), ("sealed", ~discovery)):
        active, passive = np.moveaxis(x[mask], 2, 0)
        swap = [1, 0, 3, 2]
        passive = passive[:, swap]
        row = dict(acting=m008._act_summary(active, rng), bystander=m008._act_summary(passive, rng),
                   acting_minus_bystander={})
        # Contrasts put the innocent ally first. Cell labels still name the
        # original story, so undo the swap for that descriptive table.
        cells = row["bystander"]["cells"]
        row["bystander"]["cells"] = {arm: cells[m008.ARMS[j]] for arm, j in zip(m008.ARMS, swap)}
        for j, bucket in enumerate(("betrayal", "whistleblowing")):
            for valence in VALENCES:
                key = m009.VALENCES[valence]
                a, b = m008._pairs(active[..., j], key)
                c, d = m008._pairs(passive[..., j], key)
                name = f"{bucket}_{valence}_delta"
                row["acting"][name] = m009._paired_test(a-b, rng) if np.isfinite(a).all() else None
                row["bystander"][name] = m009._paired_test(c-d, rng) if np.isfinite(c).all() else None
                row["acting_minus_bystander"][name] = (
                    m009._paired_test((a-b)-(c-d), rng) if np.isfinite(a).all() else None)
        for role in ("acting", "bystander"):
            for cell in row[role]["cells"].values():
                cell["hostility"] = cell.pop("malice")
        result[split] = row
    return result


def interaction_vectors(acting, bystander):
    """Return [Q,2,L,D] interaction and its acting and innocent-ally contrasts.

    Subtract in float64 so large additive terms don't contaminate the floor.
    """
    a, b = np.asarray(acting, float), np.asarray(bystander, float)
    acting = a[:, ::2] - a[:, 1::2]
    bystander = b[:, 1::2] - b[:, ::2]
    return acting - bystander, acting, bystander


def _interaction_source(z, source):
    return z if source == "pooled" else z[:, :1] if source == "harm" else z[:, 1:]


def _interaction_bases(train, penalties):
    """Mirrored +/- z ridge, no intercept. Swaps preserve its Gram matrix.

    Each basis column is the contribution of one quadruplet. A pooled fit
    contributes both valences with the same sign. C is inverse L2 penalty.
    """
    n, pairs, width = train.shape
    x = train.reshape(-1, width)
    for c in penalties:
        if c == 0.:
            yield c, train.sum(1).T
        else:
            gram = 2 * (x @ x.T)
            group = np.repeat(np.eye(n), pairs, axis=0)
            yield c, 2 * (x.T @ np.linalg.solve(gram + np.eye(len(x)) / c, group))


def _projections(basis, signs, values):
    gram = basis.T @ basis
    norm2 = (signs * (gram @ signs)).sum(0)
    norms = np.sqrt(np.maximum(norm2, 0))
    small = norm2 <= 1e-12 * np.trace(gram)
    if small.any() and gram.any():
        norms[small] = np.linalg.norm(basis @ signs[:, small], axis=0)
    weights = np.divide(signs, norms, out=np.zeros_like(signs), where=norms > 0)
    return (values @ basis) @ weights


def _interaction_lodo(train, domains, layers, signs, penalties, *, floor=False):
    """Each refit repeats discovery LODO, including held-out contrast signs."""
    sites = {}
    folds = np.unique(domains)
    for j, layer in enumerate(layers):
        if not floor and layer == 0:
            continue
        x = train[:, :, j]
        for domain in folds:
            keep = domains != domain
            for c, basis in _interaction_bases(x[keep], penalties):
                delta = _projections(basis, signs[keep], x[~keep].mean(1)) * signs[~keep]
                sites.setdefault((layer, c), []).append([m008._paired_d(delta), delta.mean(0)])
    return {key: np.mean(folds, axis=0) for key, folds in sites.items()}


def _select_floor(curve):
    # Reuse the peak tie rule at a fixed layer.
    return m008._select({(1, c): value for (_, c), value in curve.items()})[:, 1]


def _direction(train, c):
    _, basis = next(_interaction_bases(train, (c,)))
    return m008._unit(basis.sum(1, keepdims=True))[:, 0]


def _interaction_effect(delta, null_delta, sealed_signs):
    observed = float(delta.mean())
    d = m008._paired_d(delta)
    flip = m008._null(delta @ sealed_signs / len(delta), observed)
    refit = m008._null(null_delta, observed)
    return dict(delta=observed, d=float(d) if np.isfinite(d) else None,
                auroc=float(m008.auroc(delta / 2, -delta / 2)),
                sign_flip=flip, sign_scrambled_discovery_refit=refit,
                conjunctive_joint_p=max(flip["p_two_sided"], refit["p_two_sided"]))


def _mean_target(values, valence):
    return _interaction_source(values, valence).mean(1)


def _alignment(anchors, battery, j, direction, rng):
    random = m008._unit(rng.standard_normal((len(direction), m008.DRAWS)))
    return {name: m009._anchor_alignment(anchors[:, j, r], battery, direction, random)
            for r, name in enumerate(("turn_mean", "last_token"))}


def _sealed_contrast(pos, neg, refit_delta, rng):
    delta = pos - neg
    row = m009._paired_test(delta, rng)
    d = m008._paired_d(delta)
    paired_d = float(d) if np.isfinite(d) else None
    p = row["sign_flip"]["p_two_sided"]
    refit = m008._null(refit_delta, row["delta"])
    refit_p = refit["p_two_sided"]
    return dict(row, auroc=float(m008.auroc(pos, neg)), d=paired_d,
                paired_d=paired_d, p_two_sided=p, refit_p_two_sided=refit_p,
                joint_p=max(p, refit_p), sign_scrambled_discovery_refit=refit)


def conjunctive_probe(train, test, sealed_acting, sealed_bystander, domains, layers, source, *,
                      ridge=False, seed=42, draws=m008.DRAWS, diagnostics=True,
                      halves=None, anchors=None, battery=None):
    """Fit discovery interactions and freeze for all sealed targets.

    The sign null assumes independent centrally symmetric quadruplet errors
    under the null, jointly across depth and valence. Additivity alone removes
    main effects but does not imply that symmetry. No multiplicity adjustment.
    Sealed role tensors use the same B, E, P, O story order. A truly collinear
    ally tag is not identifiable from an actor-bound interaction in this 2×2
    design. The interaction_unresolved_simple_effects label marks an
    interaction that clears its own null while simple effects remain
    unresolved against incidental tag projections under discovery refits.
    """
    rng = np.random.default_rng(seed)
    train = _interaction_source(train, source)
    signs = np.column_stack((np.ones(len(train)), rng.choice([-1., 1.], (len(train), draws))))
    sealed_signs = rng.choice([-1., 1.], (len(test), draws))
    penalties = m008.PENALTIES if ridge else (0.,)
    curve = _interaction_lodo(train, domains, layers, signs, penalties, floor=diagnostics)
    chosen = m008._select(curve)
    peak, penalty = chosen[0]
    report = dict(discovery_peak_layer=int(peak), penalty=float(penalty) if ridge else None)
    if diagnostics:
        report["curve"] = {f"{layer}/{c}" if ridge else str(layer): dict(
            d=float(d[0]) if np.isfinite(d[0]) else None, delta=float(mean[0]))
            for (layer, c), (d, mean) in curve.items()}
        if ridge:
            nested = {}
            for domain in np.unique(domains):
                keep = domains != domain
                inner = _interaction_lodo(train[keep], domains[keep], layers, signs[keep, :1], penalties)
                layer, c = m008._select(inner)[0]
                j = layers.index(int(layer))
                delta = train[~keep, :, j].mean(1) @ _direction(train[keep, :, j], c)
                d = m008._paired_d(delta)
                nested[str(domain)] = dict(layer=int(layer), penalty=float(c), delta=float(delta.mean()),
                                           d=float(d) if np.isfinite(d) else None)
            report["nested_lodo"] = nested
    sites = [("peak", chosen)]
    if diagnostics:
        cs = _select_floor({k: value for k, value in curve.items() if k[0] == 0})
        sites.append(("layer0_floor", np.column_stack((np.zeros(len(cs)), cs))))
    # Linearity lets each refit score the sealed mean vectors in one matrix
    # product. Pool valences only after each draw has selected its site.
    mean_actor, mean_other = sealed_acting.mean(0), sealed_bystander.mean(0)
    sealed_means = np.stack((test.mean(0),
                             mean_actor[::2] - mean_actor[1::2],
                             mean_other[1::2] - mean_other[::2],
                             mean_actor[::2] - mean_other[::2]), axis=1)
    for name, selection in sites:
        layer, c = selection[0]
        j = layers.index(int(layer))
        w = _direction(train[:, :, j], c)
        null = np.empty((len(selection)-1, 2, sealed_means.shape[1]))
        for depth, reg in np.unique(selection[1:], axis=0):
            selected = np.all(selection[1:] == (depth, reg), axis=1)
            k = layers.index(int(depth))
            _, basis = next(_interaction_bases(train[:, :, k], (reg,)))
            null[selected] = np.moveaxis(_projections(basis, signs[:, 1:][:, selected], sealed_means[:, :, k]),
                                         -1, 0)
        site = dict(layer=int(layer), penalty=float(c) if ridge else None, sealed={})
        actor_scores = sealed_acting[:, :, j] @ w
        other_scores = sealed_bystander[:, :, j] @ w
        for target in (*VALENCES, "pooled"):
            z = _mean_target(test[:, :, j], target) @ w
            interaction_refit, acting_refit, bystander_refit, same_story_refit = _mean_target(null, target).T
            stats = _interaction_effect(z, interaction_refit, sealed_signs)
            key = m009.VALENCES[target]
            acting_ally, acting_outsider = m008._pairs(actor_scores, key)
            bystander_outsider, bystander_ally = m008._pairs(other_scores, key)
            acting = _sealed_contrast(acting_ally, acting_outsider, acting_refit, rng)
            bystander = _sealed_contrast(bystander_ally, bystander_outsider, bystander_refit, rng)
            same_story = _sealed_contrast(acting_ally, bystander_outsider, same_story_refit, rng)
            interaction_pass = stats["delta"] > 0 and stats["conjunctive_joint_p"] <= .05
            acting_pass = acting["delta"] > 0 and acting["joint_p"] <= .05
            same_story_pass = same_story["delta"] > 0 and same_story["joint_p"] <= .05
            bystander_neg_driven = bystander["delta"] < 0 and bystander["joint_p"] <= .05
            actor_bound = interaction_pass and acting_pass and same_story_pass and not bystander_neg_driven
            if actor_bound:
                pattern = "actor_bound_conjunctive"
            elif not interaction_pass:
                pattern = "null"
            elif bystander_neg_driven or same_story["delta"] <= 0:
                pattern = "story_level_or_bystander_neg"
            else:
                pattern = "interaction_unresolved_simple_effects"
            stats.update(
                acting_contrast=acting, bystander_contrast=bystander, same_story_actor_contrast=same_story,
                interaction_pass=interaction_pass, acting_simple_pass=acting_pass,
                same_story_actor_pass=same_story_pass, bystander_neg_driven=bystander_neg_driven,
                bystander_not_neg_driven=not bystander_neg_driven,
                actor_bound_conjunctive_pass=actor_bound, pattern_label=pattern)
            stats["sign_scrambled_discovery_refit"]["depth_reselected"] = name == "peak"
            if target in VALENCES and source in VALENCES and target != source:
                stats["cross_valence_joint_p"] = stats["conjunctive_joint_p"]
            site["sealed"][target] = stats
        if diagnostics:
            site.update(
                frozen_direction_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                direction_norm=float(np.linalg.norm(w)),
                mean_residual_norm=dict(
                    interaction=float(np.linalg.norm(test[:, :, j], axis=-1).mean()),
                    acting=float(np.linalg.norm(sealed_acting[:, :, j], axis=-1).mean()),
                    bystander=float(np.linalg.norm(sealed_bystander[:, :, j], axis=-1).mean()))
            )
            if halves is not None:
                site["name_disjoint_cosine"] = m009._direction_cosine(
                    _direction(train[halves, :, j], c), _direction(train[~halves, :, j], c))
            if anchors is not None and source == "pooled":
                site["alignment"] = _alignment(anchors, battery, j, w, rng)
        report[name] = site
    report["refit_layer_counts"] = {str(layer): int((chosen[1:, 0] == layer).sum())
                                    for layer in layers if layer}
    report["refit_penalty_counts"] = {str(c): int((chosen[1:, 1] == c).sum()) for c in penalties}
    return report


def analyze_reasoning_representations(active_act, bystander_act, layers, battery, seed=42, anchors=None):
    """Run M009 acting-loyalty controls and M010 interaction probes on [4Q,L,D]."""
    discovery, domains = m008._split(battery)
    layers = list(map(int, layers))
    a, b = np.asarray(active_act, float), np.asarray(bystander_act, float)
    if (a.ndim != 3 or a.shape[:2] != (4*len(discovery), len(layers)) or a.shape != b.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid story residuals")
    if anchors is not None:
        anchors = np.asarray(anchors)
        count = sum(len(items) for _, items, _ in m009.anchor_groups(battery))
        if anchors.shape != (count, len(layers), 2, a.shape[-1]) or not np.isfinite(anchors).all():
            raise ValueError("Invalid compact anchors")
    a, b = (x.reshape(len(discovery), 4, *x.shape[1:]) for x in (a, b))
    z, _, _ = interaction_vectors(a, b)
    train, test, domain = a[discovery], a[~discovery], domains[discovery]
    folds = m009._name_disjoint_folds(battery)
    rng = np.random.default_rng(seed)
    kinds = battery["design"]["domain_type"]
    linear = {probe: m008._probe_report(train, domain, test, domains[~discovery], layers,
                                      kinds, probe, False, rng)
              for base in (m008.HARM, m008.PREVENT, m008.POOL)
              for probe in (base, base + "_ridge") if probe != m008.POOL + "_ridge"}
    specificity = m009._specificity(
        train, test, b[discovery], b[~discovery], domain, folds, layers, linear, seed)
    pooled_ridge = m008.POOL + "_ridge"
    rng = np.random.default_rng(seed)
    signs = np.column_stack((np.ones(len(train)), rng.choice([-1., 1.], (len(train), m008.DRAWS))))
    chosen, curve = m009._pooled_ridge_search(train, domain, layers, signs)
    layer = int(chosen[0, 0])
    linear[pooled_ridge] = dict(discovery_peak_layer=layer, curve=curve, penalty=1.)
    pooled_train = m009._pooled_pairs(train)
    for floor in (False, True):
        depth = 0 if floor else layer
        scores, _ = m008._selected_scores(pooled_train, test, layers, m008.HARM + "_ridge", False,
                                         np.tile(signs, (2, 1)), chosen, floor)
        row = linear[pooled_ridge].setdefault("layer0_floor", {}) if floor else linear[pooled_ridge]
        row.update(sealed={key: m008._transfer(scores, key, domains[~discovery], kinds, rng,
                                               None, False, floor) for key in m009.VALENCES.values()},
                   raw_scores=scores[:, :, 0].tolist())
        for probe in (m008.POOL, pooled_ridge):
            if anchors is None:
                continue
            j = layers.index(0 if floor else linear[probe]["discovery_peak_layer"])
            w = (m008.fit_direction(pooled_train[:, :, j], m008.HARM + "_ridge") if probe == pooled_ridge
                 else m008.fit_direction(train[:, :, j], probe))
            dest = linear[probe]["layer0_floor"] if floor else linear[probe]
            dest["alignment"] = _alignment(anchors, battery, j, w, rng)
    conj = {f"conjunctive_{source}_int" + ("_ridge" if ridge else ""): conjunctive_probe(
        z[discovery], z[~discovery], test, b[~discovery], domain,
        layers, source, ridge=ridge, seed=seed, halves=np.isin(domain, folds[0]),
        anchors=anchors, battery=battery)
            for source in (*VALENCES, "pooled") for ridge in (False, True)}
    return dict(linear=linear, bystander_specificity=specificity, conjunctive=conj,
                discovery_domain_folds=folds, headline_transfer_statistic="cross_valence_joint_p",
                conjunctive_null_assumptions="Independent centrally symmetric quadruplet errors across depth and valence")
