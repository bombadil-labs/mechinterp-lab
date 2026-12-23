"""Offline M014 probes and causal scoring. Arrays use M013 cell/question order.

Discovery signs are shared across depth, penalties, and LODO folds. The refit
null conditions on the sealed residuals and, for the orthogonal probe, the
discovery control-question motor axis. Per-depth sealed results are descriptive.
"""
from __future__ import annotations

import hashlib

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.archetype_hunt import underdog_metrics as m013
from scripts.archetype_hunt.reasoning_binding_metrics import _interaction_bases, _projections

CELLS, QUESTIONS = m013.CELLS, m013.QUESTIONS
TRIUMPH = QUESTIONS.index("is_underdog_triumph")
TARGETS = dict(v_status_t="v_status", v_outcome_t="v_outcome",
               v_parity_t="conjunctive_int", v_triumph_q="pooled_underdog",
               v_triumph_q_orth="pooled_underdog")
CONTROLS = ("random_0", "random_1", "random_2", "shuffled_control", "valence_control", "pass_through")
MAX_CONTROL_QUESTION_FRACTION = .5
SELECTIVITY_EPSILON = 1e-12
CONTRASTS = ("conjunctive_int", *m013.SIMPLE)
DRAWS = 1000
_EPS = np.finfo(float).eps


def _paired_scale(delta):
    """Sample-SD standardized mean, with finite limits at constant contrasts."""
    delta = np.asarray(delta, dtype=float)
    magnitude = np.abs(delta).max(axis=0)
    relative = np.divide(delta, magnitude, out=np.zeros_like(delta), where=magnitude > 0)
    return relative.mean(axis=0) / np.maximum(relative.std(axis=0, ddof=1), _EPS)


def _two_sided(null, observed):
    threshold = abs(observed)
    tail = (np.abs(null) >= threshold) | np.isclose(np.abs(null), threshold, rtol=1e-12, atol=0)
    return float((1 + tail.sum()) / (len(null) + 1))


def _unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm else np.zeros_like(vector)


def _remove_axis(basis, axis):
    return basis - np.outer(axis, axis @ basis)


def _motor(control_states):
    """Balanced mean difference on discovery control questions only."""
    status = m013._effect(control_states[:, :, 0], "v_status").mean(axis=0)
    outcome = m013._effect(control_states[:, :, 1], "v_outcome").mean(axis=0)
    return _unit((status + outcome) / 2)


def _bases(x, penalties, axis):
    # Normalize the ridge design by its RMS row norm so C means the same thing
    # at different depths. Sign flips preserve this scale as well as the Gram.
    scale = np.sqrt(np.mean(np.sum(x * x, axis=-1)))
    design = x / scale if scale else x
    for penalty, basis in _interaction_bases(design[:, None], penalties):
        yield penalty, basis if axis is None else _remove_axis(basis, axis)


def _lodo(x, domains, layers, signs, penalties, axes=None):
    """Pooled out-of-domain paired d. Earlier depth then smaller C wins ties."""
    curve = {}
    for j, layer in enumerate(layers):
        fold_predictions = {penalty: np.empty_like(signs) for penalty in penalties}
        for domain in np.unique(domains):
            keep = domains != domain
            axis = None if axes is None else _motor(axes[keep, :, :, j])
            for penalty, basis in _bases(x[keep, j], penalties, axis):
                fold_predictions[penalty][~keep] = (
                    _projections(basis, signs[keep], x[~keep, j]) * signs[~keep]
                )
        for penalty, delta in fold_predictions.items():
            curve[layer, penalty] = (_paired_scale(delta), delta.mean(axis=0))
    return curve


def _choose(curve, depths):
    sites = sorted(site for site in curve if site[0] in depths)
    statistics = np.stack([curve[site][0] for site in sites])
    return np.asarray(sites)[statistics.argmax(axis=0)]


def _check_probe(states, domains, layers):
    if (states.ndim != 4 or states.shape[:3] != (len(domains), len(CELLS), len(layers))
            or not states.shape[-1] or not np.isfinite(states).all()
            or len(np.unique(domains)) < 3 or len(layers) < 3
            or layers[0] != 0 or list(layers) != sorted(set(layers))):
        raise ValueError("Expected finite [quadruplet, cell, depth, width] discovery states")


def _stats(delta, refits, flip):
    raw = float(delta.mean())
    scaled = float(_paired_scale(delta))
    flip_p = _two_sided(delta @ flip / len(delta), raw)
    raw_p = _two_sided(refits.mean(axis=0), raw)
    scaled_p = _two_sided(_paired_scale(refits), scaled)
    return dict(delta=raw, paired_d=scaled, sign_flip_p=flip_p, scaled_refit_p=scaled_p,
                raw_refit_p=raw_p, joint_p=max(flip_p, scaled_p), raw_joint_p=max(flip_p, raw_p))


def probe_question_direction(train, sealed, domains, layers, direction="v_triumph_q",
                             *, ridge=True, motor_controls=None, seed=42, draws=DRAWS):
    """Fit one discovery LODO probe and score its floor, frozen peak and depth curve.

    The raw and standardized refit p-values use the same depth/penalty
    reselections. Both compare sealed effects, each at its own selected depth.
    """
    train, sealed, domains = np.asarray(train, float), np.asarray(sealed, float), np.asarray(domains)
    layers = list(layers)
    _check_probe(train, domains, layers)
    if (sealed.ndim != 4 or sealed.shape[1:] != train.shape[1:] or len(sealed) < 2
            or not np.isfinite(sealed).all() or draws < 1):
        raise ValueError("Expected compatible finite sealed states, at least two pairs and one draw")
    key = TARGETS[direction]
    targets = CONTRASTS if direction.startswith("v_triumph_q") else (key,)
    if direction.endswith("_orth") and motor_controls is None:
        raise ValueError("Orthogonalized probe requires discovery control-question states")
    controls = None
    if motor_controls is not None:
        controls = m013._check_array(motor_controls, (*train.shape[:2], 2, *train.shape[2:]), "motor controls")
    axes = controls if direction.endswith("_orth") else None
    rng = np.random.default_rng(seed)
    signs = np.column_stack((np.ones(len(train)), m013._signs(rng, len(train), draws)))
    flip = m013._signs(rng, len(sealed), draws)
    penalties = m013.PENALTIES if ridge else (0.,)
    x = m013._effect(train, key)
    held = np.stack([m013._effect(sealed, target) for target in targets])
    with threadpool_limits(limits=1, user_api="blas"):
        curve = _lodo(x, domains, layers, signs, penalties, axes)
        cache = {}

        def project(chosen):
            projection = np.empty((len(targets), len(sealed), draws + 1))
            for layer, penalty in np.unique(chosen, axis=0):
                j = layers.index(int(layer))
                select = np.all(chosen == (layer, penalty), axis=1)
                site = (layer, penalty)
                if site not in cache:
                    axis = None if axes is None else _motor(axes[:, :, :, j])
                    _, basis = next(_bases(x[:, j], (penalty,), axis))
                    values = held[:, :, j].reshape(-1, train.shape[-1])
                    cache[site] = basis, _projections(basis, signs, values).reshape(projection.shape)
                projection[:, :, select] = cache[site][1][:, :, select]
            layer, penalty = chosen[0]
            j = layers.index(int(layer))
            vector = _unit(cache[layer, penalty][0].sum(axis=1))
            scores = sealed[:, :, j] @ vector
            stats = {}
            for target, row in zip(targets, projection):
                stats[target] = _stats(row[:, 0], row[:, 1:], flip)
                stats[target]["auroc"] = m013._pair_auc(scores, target)
            selected = dict(layer=int(layer), C=float(penalty) if ridge else None, sealed=stats,
                            **_vector_record(vector),
                            refit_layer_counts={str(d): int((chosen[1:, 0] == d).sum()) for d in layers},
                            refit_penalty_counts={str(c): int((chosen[1:, 1] == c).sum()) for c in penalties})
            if controls is not None:
                selected["cos_with_v_yes_ctrl"] = float(vector @ _motor(controls[:, :, :, j]))
            if targets == CONTRASTS:
                selected.update(m013._classify(stats))
            return selected

        depth_curve = [project(_choose(curve, (depth,))) for depth in layers]
        return dict(depth_curve=depth_curve, layer0_floor=depth_curve[0],
                    peak=project(_choose(curve, layers[1:])),
                    discovery_lodo={f"{layer}/{penalty}": dict(paired_d=float(d[0]), delta=float(raw[0]))
                                    for (layer, penalty), (d, raw) in curve.items()})


def analyze_question_probes(states, layers, battery, *, seed=42, draws=DRAWS):
    """Score all five directions for each question and both estimators."""
    discovery, domains = m013._split(battery)
    data = m013._check_array(states, (len(domains), 4, 3, len(layers), states.shape[-1]), "question states")
    controls = data[discovery, :, :TRIUMPH]
    report = {
        question: {
            estimator: {
                direction: probe_question_direction(
                    data[discovery, :, q], data[~discovery, :, q], domains[discovery], layers,
                    direction, ridge=(estimator == "ridge"), motor_controls=controls,
                    seed=seed, draws=draws)
                for direction in TARGETS
            } for estimator in ("ridge", "mean_diff")
        } for q, question in enumerate(QUESTIONS)
    }
    primary = report[QUESTIONS[TRIUMPH]]["ridge"]["v_triumph_q"]
    return dict(questions=report, observational_conjunction_emerges=bool(
        primary["peak"]["underdog_triumph_conjunctive_pass"]
        and not primary["layer0_floor"]["underdog_triumph_conjunctive_pass"]))


def _vector_record(vector):
    return dict(sha256=hashlib.sha256(np.asarray(vector, dtype="<f8").tobytes()).hexdigest(),
                l2_norm=float(np.linalg.norm(vector)))


def build_causal_patch_spec(discovery_states, discovery_domains, layers, *, seed=42):
    """Return metadata and frozen vectors. Accepts only the 24 discovery quads.

    Layer numbers count completed decoder blocks. The primary ridge selection
    maximizes pooled held-out d, then favors earlier depth, then smaller C.
    """
    x = np.asarray(discovery_states, dtype=float)
    domains = np.asarray(discovery_domains)
    layers = list(layers)
    if (x.ndim != 5 or x.shape[:4] != (24, 4, 3, len(layers))
            or not np.array_equal(np.unique(domains, return_counts=True)[1], [6] * 4)):
        raise ValueError("Expected four discovery domains with six quadruplets each")
    triumph = x[:, :, TRIUMPH]
    _check_probe(triumph, domains, layers)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite discovery control states")
    contrasts = {name: m013._effect(triumph, TARGETS[key]) for name, key in (
        ("triumph_q", "v_triumph_q"), ("status_t", "v_status_t"), ("outcome_t", "v_outcome_t")
    )}
    contrasts["valence_control"] = m013._effect(x[:, :, QUESTIONS.index("did_win")], "v_outcome")
    with threadpool_limits(limits=1, user_api="blas"):
        lodo = _lodo(contrasts["triumph_q"], domains, layers, np.ones((len(x), 1)), m013.PENALTIES)
        layer, penalty = _choose(lodo, layers[1:-1])[0]
        j = layers.index(int(layer))
        bases = {name: next(_bases(delta[:, j], (penalty,), None))[1] for name, delta in contrasts.items()}
        vectors = {name: _unit(basis.sum(axis=1)) for name, basis in bases.items()}
        ingredients = np.column_stack((vectors["status_t"], vectors["outcome_t"]))
        gram = ingredients.T @ ingredients
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        if eigenvalues[0] <= _EPS:
            raise ValueError("Linearly dependent discovery ingredient directions")
        # Symmetric Löwdin orthogonalization preserves both axes jointly.
        orth = ingredients @ ((eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T)
        if not np.allclose(orth.T @ orth, np.eye(2), atol=1e-12, rtol=0):
            raise ValueError("Ill-conditioned discovery ingredient orthogonalization")
        vectors.update(status_t=orth[:, 0], outcome_t=orth[:, 1], v_yes_ctrl=_motor(x[:, :, :TRIUMPH, j]))
        shifts = {}
        for name, delta in contrasts.items():
            gap = float(delta[:, j].mean(axis=0) @ vectors[name])
            if not np.isfinite(gap) or abs(gap) <= _EPS * np.linalg.norm(delta[:, j].mean(axis=0)):
                raise ValueError(f"Degenerate discovery projection gap for {name}")
            if gap < 0:
                vectors[name] = -vectors[name]
            if name != "valence_control":
                shifts[name] = abs(gap)
        rng = np.random.default_rng(seed)
        for i in range(3):
            vectors[f"random_{i}"] = _unit(rng.standard_normal(x.shape[-1]))
        signs = rng.permutation(np.repeat([-1., 1.], len(x) // 2))
        vectors["shuffled_control"] = _unit(bases["triumph_q"] @ signs)
        vectors["pass_through"] = vectors["triumph_q"].copy()
        for name in ("v_yes_ctrl", "shuffled_control"):
            if not np.any(vectors[name]):
                raise ValueError(f"Degenerate discovery direction for {name}")
    records = {}
    for name, vector in vectors.items():
        matched = {"triumph_q": shifts["triumph_q"]} if name in (*CONTROLS, "v_yes_ctrl") else {}
        records[name] = dict(**_vector_record(vector),
                             delta_norm=shifts[name] if name in shifts else matched["triumph_q"],
                             matched_delta_norms=matched)
    records["valence_control"]["discovery_question"] = "did_win"
    residual_norms = {
        site: float(np.linalg.norm(triumph[:, :, depth], axis=-1).mean())
        for site, depth in (("L_patch", j), ("L_max", -1))
    }
    discovery_d = float(lodo[layer, penalty][0][0])
    spec = dict(L_patch=int(layer), L_max=int(layers[-1]), C=float(penalty), seed=seed,
                normalized_patch_depth=float(layer / layers[-1]),
                discovery_lodo_d=discovery_d, discovery_signal_present=discovery_d > 0,
                directions=records, shift_norms=shifts, shuffled_discovery_signs=signs.tolist(),
                mean_discovery_triumph_residual_l2_norm=residual_norms,
                shift_to_resid_norm_ratio={site: shifts["triumph_q"] / norm if norm else None
                                           for site, norm in residual_norms.items()},
                vector_encoding="little-endian float64, C order",
                cos_triumph_with_v_yes_ctrl=float(vectors["triumph_q"] @ vectors["v_yes_ctrl"]),
                cos_status_outcome_before_orthogonalization=float(gram[0, 1]),
                cos_status_outcome_after_orthogonalization=float(vectors["status_t"] @ vectors["outcome_t"]),
                discovery_lodo={f"{depth}/{reg}": float(d[0]) for (depth, reg), (d, _) in lodo.items()
                                if depth in layers[1:-1]})
    return spec, vectors


def hook_integrity(no_patch, zero_hook):
    """Use the bfloat16 tolerance only when there are no binary Yes flips."""
    base, zero = np.asarray(no_patch, float), np.asarray(zero_hook, float)
    if (base.shape != zero.shape or not base.size or not np.isfinite(base).all()
            or not np.isfinite(zero).all()):
        raise ValueError("Expected matching finite hook-check margins")
    diff = float(np.max(np.abs(zero - base)))
    flips = int(np.count_nonzero((base > 0) != (zero > 0)))
    return dict(max_abs_diff=diff, yes_flips=flips, n=int(base.size), strict_pass=diff <= 1e-4,
                pass_bfloat16=diff <= .125 and flips == 0)


def _shift_stats(delta, flip):
    delta = delta.reshape(len(flip), -1).mean(axis=1)
    mean = float(delta.mean())
    return dict(delta=mean, p_two_sided=_two_sided(delta @ flip / len(delta), mean))


def _margin_stats(base, patched, flip):
    before, after = base > 0, patched > 0
    return dict(**_shift_stats(patched - base, flip), yes_flip_rate=float(np.mean(before != after)),
                no_to_yes_rate=float(np.mean(~before & after)), yes_to_no_rate=float(np.mean(before & ~after)))


def score_causal_interventions(margins, *, domains=None, observational_conjunction_emerges=False,
                               seed=42, draws=DRAWS):
    """Score the sealed M014 schedule from Yes-minus-No margins in nats.

    no_patch is [quad, cell, question]. zero_hook is the prefix of the
    flattened no_patch array tested by the zero-hook batch. Treatments have
    axes [quad, selected cells, question] in battery order (including the UW
    singleton axis). yes_ctrl is [quad, cell, question], exactly aligned with
    the signed triumph sweep. Other controls are [quad, cell] on the triumph
    question. Both selectivity requirements apply on UW, each sufficiency
    corner and the pooled sufficiency readout. Pooled tests share one sign
    within each quadruplet across cells. Domain means are descriptive.
    """
    base = np.asarray(margins["no_patch"], float)
    n = len(base)
    base = m013._check_array(base, (n, 4, 3), "no_patch")
    zero = np.asarray(margins["zero_hook"], float)
    if n < 2 or draws < 1 or zero.ndim != 1:
        raise ValueError("Expected at least two sealed quadruplets, one draw and a flat zero-hook batch")
    hook = hook_integrity(base.ravel()[:len(zero)], zero)
    flip = m013._signs(np.random.default_rng(seed), n, draws)
    controls = {name: m013._check_array(margins[name], (n, 4), name) for name in CONTROLS}
    yes_ctrl = m013._check_array(margins["yes_ctrl"], base.shape, "yes_ctrl")

    def index(triumph, other):
        return (triumph - other) / (triumph + other + SELECTIVITY_EPSILON)

    def triumph_readout(baseline, patched, indices, polarity):
        primary = _margin_stats(baseline[..., TRIUMPH], patched[..., TRIUMPH], flip)
        delta = patched - baseline
        t = delta[..., TRIUMPH]
        control_stats = {}
        for name, values in controls.items():
            control = values[:, indices]
            shift = control - baseline[..., TRIUMPH]
            advantage = _shift_stats(polarity * (t - shift), flip)
            control_stats[name] = dict(**_margin_stats(baseline[..., TRIUMPH], control, flip),
                                       advantage=advantage, passed=m013._positive(advantage))
        selectivity = {}
        yes_delta = np.abs(yes_ctrl[:, indices] - baseline)
        abs_triumph = np.abs(t)
        for q, question in enumerate(QUESTIONS[:TRIUMPH]):
            abs_other = np.abs(delta[..., q])
            treated_index = index(abs_triumph, abs_other)
            yes_index = index(yes_delta[..., TRIUMPH], yes_delta[..., q])
            difference = treated_index - yes_index
            # Equal ratios at different doses can differ by the stabilizer
            # alone. Treat those numerical differences as ties.
            difference[np.abs(difference) <= SELECTIVITY_EPSILON] = 0
            advantage = _shift_stats(difference, flip)
            abs_triumph_mean, abs_other_mean = float(abs_triumph.mean()), float(abs_other.mean())
            magnitude_pass = abs_other_mean <= MAX_CONTROL_QUESTION_FRACTION * abs_triumph_mean
            selectivity[question] = dict(
                **_margin_stats(baseline[..., q], patched[..., q], flip),
                treatment_index=float(treated_index.mean()), yes_ctrl_index=float(yes_index.mean()),
                index_advantage=advantage, mean_abs_triumph_shift=abs_triumph_mean,
                mean_abs_control_question_shift=abs_other_mean, magnitude_pass=magnitude_pass,
                passed=magnitude_pass and m013._positive(advantage))
        return dict(triumph=primary, controls=control_stats, question_selectivity=selectivity,
                    directional_pass=polarity * primary["delta"] > 0 and primary["p_two_sided"] <= .05,
                    selectivity_pass=all(x["passed"] for x in selectivity.values()),
                    beats_controls=all(x["passed"] for x in control_stats.values()),
                    beats_passthrough=control_stats["pass_through"]["passed"])

    def treatment(name, indices):
        return m013._check_array(margins[name], (n, len(indices), 3), name)

    uw = treatment("triumph_suppress_uw", (0,))
    others = treatment("triumph_inject_non_uw", (1, 2, 3))
    necessity = triumph_readout(base[:, :1], uw, (0,), -1)
    sufficiency = {
        **{CELLS[i]: triumph_readout(base[:, i:i+1], others[:, i-1:i], (i,), 1)
           for i in (1, 2, 3)},
        "pooled": triumph_readout(base[:, 1:], others, (1, 2, 3), 1),
    }

    def ingredient(patched, primary_cell, matching, other):
        cells = (primary_cell, 3)
        readouts = {
            CELLS[cell]: {question: _margin_stats(base[:, cell, q], patched[:, j, q], flip)
                          for q, question in enumerate(QUESTIONS)}
            for j, cell in enumerate(cells)
        }
        delta = patched[:, 0] - base[:, primary_cell]
        selectivity = _shift_stats(delta[:, matching] - delta[:, other], flip)
        required = (readouts[CELLS[primary_cell]][QUESTIONS[q]] for q in (TRIUMPH, matching))
        passed = all(m013._positive(stat) for stat in required) and m013._positive(selectivity)
        return dict(readouts=readouts, selectivity=selectivity, passed=passed)

    status_patched = treatment("status_inject_fw_fl", (1, 3))
    outcome_patched = treatment("outcome_inject_ul_fl", (2, 3))
    status = ingredient(status_patched, 1, 0, 1)
    outcome = ingredient(outcome_patched, 2, 1, 0)
    fl_difference = status_patched[:, 1] - outcome_patched[:, 1]
    fl_comparison = {question: _shift_stats(fl_difference[:, q], flip)
                     for q, question in enumerate(QUESTIONS)}

    def gate(row):
        return hook["pass_bfloat16"] and all(row[k] for k in ("directional_pass", "selectivity_pass", "beats_controls"))

    readouts = (necessity, *sufficiency.values())
    verdict = dict(observational_conjunction_emerges=bool(observational_conjunction_emerges),
                   g4_hook_integrity_pass=hook["pass_bfloat16"],
                   g4_necessity_pass=gate(necessity),
                   g4_sufficiency_pass=all(gate(row) for row in sufficiency.values()),
                   g4_selectivity_pass=all(row["selectivity_pass"] for row in readouts),
                   g4_beats_passthrough=all(row["beats_passthrough"] for row in readouts))
    within_story = dict(
        triumph_suppress_uw=uw - base[:, :1], triumph_inject_non_uw=others - base[:, 1:],
        status_inject_fw_fl=status_patched - base[:, (1, 3)],
        outcome_inject_ul_fl=outcome_patched - base[:, (2, 3)], yes_ctrl=yes_ctrl - base,
        **{name: values - base[:, :, TRIUMPH] for name, values in controls.items()})
    domain_shifts = {}
    if domains is not None:
        domains = np.asarray(domains, dtype=str)
        if domains.shape != (n,):
            raise ValueError("Expected one sealed domain label per quadruplet")
        for domain in np.unique(domains):
            keep = domains == domain
            domain_shifts[domain] = dict(n_quadruplets=int(keep.sum()), mean_delta_margins={
                arm: delta[keep].mean(axis=0).tolist() for arm, delta in within_story.items()
            })
    # Ingredient contrasts are exploratory since their amplitudes have no
    # matching random, valence, shuffled, or pass-through interventions.
    exploratory_pass = hook["pass_bfloat16"] and status["passed"] and outcome["passed"]
    return dict(verdict=verdict, zero_hook=hook, necessity=necessity, sufficiency=sufficiency,
                status_inject=status, outcome_inject=outcome, fl_status_minus_outcome=fl_comparison,
                exploratory_ingredient_composition_pass=exploratory_pass,
                within_story_delta_margins={arm: delta.tolist() for arm, delta in within_story.items()},
                per_domain_sealed_shifts=domain_shifts,
                max_control_question_fraction=MAX_CONTROL_QUESTION_FRACTION, paired_draws=draws, seed=seed)
