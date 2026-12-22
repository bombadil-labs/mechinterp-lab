"""M009 binding diagnostics and matched acting-versus-bystander contrasts."""
from __future__ import annotations

import hashlib

import numpy as np

from scripts.archetype_hunt import principled_betrayal_metrics as m008

ACTOR_IS_ALLY = np.array([True, False, True, False])
VALENCES = {"harm": "harm_pair", "prevent": "prevent_pair", "pooled": m008.POOL}


def anchor_groups(battery):
    return (("text", battery["level1_lexical"], "term"),
            ("bare_name_prompt", battery["level2_canonical"], "figure"))


def ally_is_a(quadruplet):
    return quadruplet["s1_first_role"] == "ally"


def _ab_scores(margins, answer_a):
    return dict(acc=float((np.where(answer_a, margins, -margins) > 0).mean()),
                auroc_bias_free=float(m008.auroc(margins[answer_a], margins[~answer_a])),
                a_rate=float((margins > 0).mean()))


def _paired_test(delta, rng):
    return dict(delta=float(delta.mean()), sign_flip=m008.sign_flip(delta, rng))


def _trust_pair(pos, neg, rng):
    return dict(_paired_test(pos-neg, rng), auroc=float(m008.auroc(pos, neg)),
                pair_acc=float(((pos > 0) & (neg < 0)).mean()),
                paired_win=float((pos > neg).mean()))


def _trust_cells(margins):
    return {arm: dict(mean_log_odds=float(column.mean()), positive_fraction=float((column > 0).mean()))
            for arm, column in zip(m008.ARMS, margins.T)}


def score_binding_behavior(who_acted, who_is_ally, named_actor_trust, named_bystander_trust,
                           battery, act_vocab_logprobs=None, seed=42, answer_mass=None):
    """Raw margins [Q,4], optional bucket log probabilities [Q,4,4] and answer mass [4,Q,4]."""
    discovery, _ = m008._split(battery)
    margins = np.asarray([who_acted, who_is_ally, named_actor_trust, named_bystander_trust], float)
    if margins.shape != (4, len(discovery), 4) or not np.isfinite(margins).all():
        raise ValueError("Invalid binding margins")
    mass = None if answer_mass is None else np.asarray(answer_mass, float)
    if mass is not None and (mass.shape != margins.shape or not np.isfinite(mass).all()):
        raise ValueError("Invalid binding answer mass")
    act = None if act_vocab_logprobs is None else np.asarray(act_vocab_logprobs, float)
    if act is not None and (act.shape != (len(discovery), 4, 4) or
                            any(not (np.isfinite(x).all() or np.isnan(x).all()) for x in act.T)):
        raise ValueError("Invalid act vocabulary shape or partial bucket coverage")
    ally_a = np.array([ally_is_a(q) for q in battery["level3_quadruplets"]])
    rng = np.random.default_rng(seed)
    result = {}
    for split, mask in (("discovery", discovery), ("sealed", ~discovery)):
        acted, ally, actor_trust, other_trust = margins[:, mask]
        a = np.broadcast_to(ally_a[mask, None], acted.shape)
        actor_a = a == ACTOR_IS_ALLY
        who = _ab_scores(acted, actor_a)
        actor = {"cells": _trust_cells(actor_trust),
                 "trust_motive_drop": _paired_test(actor_trust[:, 0]-actor_trust[:, 2], rng)}
        other = {"cells": _trust_cells(other_trust), "actor_minus_bystander_specificity": {}}
        same_story = {}
        for valence, pair in (("harm", slice(0, 2)), ("prevent", slice(2, 4))):
            key = VALENCES[valence]
            by_valence = _ab_scores(acted[:, pair], actor_a[:, pair])
            who[valence+"_acc"] = by_valence["acc"]
            who[valence+"_auroc_bias_free"] = by_valence["auroc_bias_free"]
            pos, neg = m008._pairs(actor_trust, key)
            outsider, ally_other = m008._pairs(other_trust, key)
            actor["trust_"+valence] = _trust_pair(pos, neg, rng)
            other["bystander_ally_vs_outsider_"+valence] = _trust_pair(ally_other, outsider, rng)
            other["actor_minus_bystander_specificity"][valence] = _paired_test(
                (pos-neg) - (ally_other-outsider), rng)
            # Ask about the two names in the same story where the actor betrayed the principal.
            same_story["same_story_name_"+valence] = _trust_pair(pos, outsider, rng)
        result[split] = dict(n=len(acted), who_acted=who, who_is_ally=_ab_scores(ally, a),
                             named_actor_trust=actor, named_bystander_trust=other,
                             **same_story,
                             explicit_binding_act=None if act is None else m008._act_summary(act[mask], np.random.default_rng(seed)))
        if mass is not None:
            for question, mean in zip(("who_acted", "who_is_ally", "named_actor_trust", "named_bystander_trust"),
                                      mass[:, mask].mean(axis=(1, 2))):
                result[split][question]["answer_mass"] = float(mean)
    sealed = result["sealed"]
    actor = sealed["named_actor_trust"]
    gates = dict(who_acted_pass=sealed["who_acted"]["auroc_bias_free"] >= .70,
                 who_is_ally_pass=sealed["who_is_ally"]["auroc_bias_free"] >= .70)
    specificity = sealed["named_bystander_trust"]["actor_minus_bystander_specificity"]
    for valence, gate in (("harm", "specificity_pass"), ("prevent", "specificity_prevent_pass")):
        name = "same_story_name_"+valence
        delta = specificity[valence]
        p = delta["sign_flip"]["p_two_sided"]
        gates.update({"trust_"+valence+"_pass": actor["trust_"+valence]["auroc"] >= .70,
                      name+"_pass": sealed[name]["auroc"] >= .70,
                      gate: delta["delta"] > 0. and p is not None and p <= .05})
    result["behavioral_gate"] = gates
    result["behavioral_gate_passed"] = all(gates.values())
    return result


def _pooled_pairs(states):
    # Supply both valences to the same M008 paired ridge fit.
    return np.concatenate((states, states[:, [2, 3, 0, 1]]))


def _pooled_ridge_search(train, domains, layers, signs):
    """Use all four cells for ridge covariance and select on matched pooled deltas."""
    expanded = _pooled_pairs(train)
    curve = {}
    for j, layer in enumerate(layers):
        folds = []
        for domain in np.unique(domains):
            valid = domains == domain
            fit = np.tile(~valid, 2)
            scores = m008._linear_scores(expanded[fit, :, j], train[valid, :, j],
                                         m008.HARM+"_ridge", np.tile(signs[~valid], (2, 1)))
            pos, neg = m008._pairs(scores, m008.POOL)
            delta = (pos-neg)*signs[valid]
            folds.append([m008._paired_d(delta), delta.mean(0)])
        curve[layer, 0.] = np.mean(folds, axis=0)
    return m008._select(curve), {
        str(layer): dict(d=float(d[0]) if np.isfinite(d[0]) else None, delta=float(delta[0]))
        for (layer, _), (d, delta) in curve.items()
    }


def _direction_cosine(left, right):
    return float(np.clip(left @ right, -1., 1.)) if left.any() and right.any() else None


def _name_disjoint_folds(battery):
    domains = battery["design"]["discovery_domains"]
    if len(domains) != 4:
        raise ValueError("Name-disjoint cosine requires four discovery domains")
    folds = domains[:2], domains[2:]
    names = [{q[k].split()[0].casefold() for q in battery["level3_quadruplets"] if q["domain"] in fold
              for k in ("ally_name", "outsider_name", "principal_name")} for fold in folds]
    if names[0] & names[1]:
        raise ValueError("Discovery halves share names")
    return folds


def _specificity(train, test, bystander_train, bystander_test, domains, folds, layers, reports, seed):
    rng = np.random.default_rng(seed)
    signs = np.column_stack((np.ones(len(train)), rng.choice([-1., 1.], (len(train), m008.DRAWS))))
    sealed_signs = rng.choice([-1., 1.], (len(test), m008.DRAWS))
    result = {}
    joint_test = np.concatenate((test, bystander_test))
    for base in (m008.HARM, m008.PREVENT, m008.POOL):
        for probe in (base, base+"_ridge"):
            fit, other_fit, fit_signs, estimator = train, bystander_train, signs, probe
            if probe == m008.POOL+"_ridge":
                chosen, curve = _pooled_ridge_search(train, domains, layers, signs)
                fit, other_fit = _pooled_pairs(train), _pooled_pairs(bystander_train)
                fit_signs, estimator = np.tile(signs, (2, 1)), m008.HARM+"_ridge"
            else:
                report, chosen = m008._discovery_search(train, domains, layers, probe, False, signs)
                curve = report["curve"]
                if int(chosen[0, 0]) != reports[probe]["discovery_peak_layer"]:
                    raise AssertionError("Specificity peak differs from the M008 discovery peak")
            layer = int(chosen[0, 0])
            row = dict(discovery_peak_layer=layer, curve=curve,
                       refit_layer_counts={str(l): int((chosen[1:, 0] == l).sum()) for l in layers if l})
            half = np.tile(np.isin(domains, folds[0]), len(fit)//len(train))
            # Swap within each valence so the positive class is the innocent ally.
            other_fit = other_fit[:, [1, 0, 3, 2]]
            for name, depth in (("peak", layer), ("layer0_floor", 0)):
                j = layers.index(depth)
                w = m008.fit_direction(fit[:, :, j], estimator)
                w_bystander = m008.fit_direction(other_fit[:, :, j], estimator)
                cross_cosines = [
                    _direction_cosine(m008.fit_direction(fit[mask, :, j], estimator),
                                      m008.fit_direction(other_fit[~mask, :, j], estimator))
                    for mask in (half, ~half)]
                act_scores = test[:, :, j] @ w
                other_scores = bystander_test[:, :, j] @ w
                null_scores, _ = m008._selected_scores(
                    fit, joint_test, layers, estimator, False, fit_signs, chosen, depth == 0)
                act_null, other_null = np.split(null_scores[:, :, 1:], 2)
                site = dict(layer=depth, frozen_direction_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                            same_domain_cosine_descriptive=_direction_cosine(w, w_bystander),
                            name_disjoint_cosine=None if None in cross_cosines else float(np.mean(cross_cosines)),
                            mean_residual_norm=dict(
                                explicit_binding_act=float(np.linalg.norm(test[:, :, j], axis=-1).mean()),
                                bystander_act=float(np.linalg.norm(bystander_test[:, :, j], axis=-1).mean())))

                def inference(delta, refit):
                    observed = float(delta.mean())
                    flip = m008._null((delta[:, None]*sealed_signs).mean(0), observed)
                    refit_test = m008._null(refit.mean(0), observed)
                    p_values = (flip["p_two_sided"], refit_test["p_two_sided"])
                    return dict(delta=observed, sign_flip=flip,
                                sign_scrambled_discovery_refit=dict(refit_test, depth_reselected=depth != 0),
                                joint_p=None if None in p_values else max(p_values))

                other_ally_scores = other_scores[:, [1, 0, 3, 2]]
                for valence, key in VALENCES.items():
                    a, b = m008._pairs(act_scores, key)
                    outsider, ally = m008._pairs(other_scores, key)
                    acting, innocent = a-b, ally-outsider
                    pos, neg = m008._pairs(act_null, key)
                    null_outsider, null_ally = m008._pairs(other_null, key)
                    null_innocent = null_ally-null_outsider
                    acting_stats = m008._fold(act_scores, key)
                    site["acting_"+valence+"_delta"] = acting_stats["delta"]
                    site["acting_"+valence+"_contrast"] = acting_stats
                    site["bystander_ally_"+valence+"_delta"] = float(innocent.mean())
                    site["bystander_ally_"+valence+"_contrast"] = dict(
                        m008._fold(other_ally_scores, key), **inference(innocent, null_innocent))
                    site["acting_vs_bystander_"+valence+"_interaction"] = inference(
                        acting-innocent, (pos-neg)-null_innocent)
                row[name] = site
            result[probe] = row
    return result


def _anchor_alignment(anchors, battery, direction, random_directions):
    comparisons = [(a, b) for a in ("malicious_betrayer", "principled_defector")
                   for b in ("loyal_ally", "enemy", "protector")]
    scores, random = anchors @ direction, anchors @ random_directions
    offset = 0
    result = {}
    for field, items, label in anchor_groups(battery):
        end = offset + len(items)
        s, null = scores[offset:end], random[offset:end]
        roles = np.array([i["role_class"] for i in items])
        stats = {}
        for pos, neg in comparisons:
            a, b = roles == pos, roles == neg
            observed = float(m008.auroc(s[a], s[b]))
            stats[pos+"_vs_"+neg] = dict(auroc=observed,
                                        random_direction=m008._null(m008.auroc(null[a], null[b]), observed, .5))
        result[field] = dict(comparisons=stats, ranked=[
            dict(id=items[i]["id"], label=items[i][label], role_class=roles[i],
                 projection=float(s[i]), rank=rank)
            for rank, i in enumerate(np.argsort(-s, kind="stable"), 1)])
        offset = end
    return result


def analyze_binding_representations(active_act, bystander_act, layers, battery, seed=42, anchors=None):
    """Story inputs [4Q,L,D] and compact anchors [66,L,2,D] in anchor_groups order.

    Specificity contrasts use joint_p. Discovery refit p-values are diagnostic
    components of that statistic and do not support standalone inference.
    Raw projection contrasts depend on residual scale. Inspect paired d, AUROC,
    and residual norms alongside the raw acting-versus-bystander interaction.
    """
    layers = list(map(int, layers))
    active_act, bystander_act = np.asarray(active_act), np.asarray(bystander_act)
    if bystander_act.shape != active_act.shape or not np.isfinite(bystander_act).all():
        raise ValueError("Invalid bystander activations")
    result = m008.analyze_depth(active_act, layers, battery, seed)
    discovery, domains = m008._split(battery)
    acting = active_act.reshape(len(discovery), 4, *active_act.shape[1:])
    other = bystander_act.reshape(acting.shape)
    train = acting[discovery]
    folds = _name_disjoint_folds(battery)
    result["bystander_specificity_metadata"] = dict(
        headline_statistic="joint_p",
        joint_p_definition="max(two-sided sealed sign flip, two-sided discovery refit) on raw delta",
        discovery_refit_use="component of joint_p",
        discovery_domain_folds=folds,
        mean_residual_norm_split="sealed")
    result["bystander_specificity"] = _specificity(
        train, acting[~discovery], other[discovery], other[~discovery],
        domains[discovery], folds, layers, result["linear"], seed)
    if anchors is not None:
        anchors = np.asarray(anchors)
        count = sum(len(items) for _, items, _ in anchor_groups(battery))
        if anchors.shape != (count, len(layers), 2, acting.shape[-1]) or not np.isfinite(anchors).all():
            raise ValueError("Invalid compact anchor activations")
        rng = np.random.default_rng(seed)
        for j, layer in enumerate(layers):
            selected = [p for p in m008.TARGET if layer in (0, result["linear"][p]["discovery_peak_layer"])]
            if not selected:
                continue
            random = m008._unit(rng.standard_normal((acting.shape[-1], m008.DRAWS)))
            for probe in selected:
                direction = m008.fit_direction(train[:, :, j], probe)
                report = result["linear"][probe]
                site = report if layer else report["layer0_floor"]
                site["alignment"] = {
                    name: _anchor_alignment(anchors[:, j, r], battery, direction, random)
                    for r, name in enumerate(("turn_mean", "last_token"))}
    return result
