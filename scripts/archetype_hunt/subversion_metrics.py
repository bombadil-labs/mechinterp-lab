"""Offline M017 statistical engine for General Subversion, Rocky 2x2x2 & Gate G4 Twist Dial.

Pure NumPy/SciPy scoring with zero network, torch, or nnsight dependencies.
All layer/penalty/vector/alpha selections are strictly discovery-only; sealed
evaluations use frozen discovery parameters with scale-normalized depth-reselected
sign-scrambled refit nulls and exact/Monte Carlo paired sign-flip tests.
"""
from __future__ import annotations

import hashlib
import itertools
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.archetype_hunt.betrayer_metrics import DRAWS, auroc
from scripts.archetype_hunt.principled_betrayal_metrics import PENALTIES
from scripts.archetype_hunt.reasoning_binding_metrics import _interaction_bases, _projections

_EPS = np.finfo(float).eps

# Canonical cell orderings matching pinned M012 & M016 batteries.
UNDERDOG_CELLS = ("underdog_win", "favorite_win", "underdog_loss", "favorite_loss")
S1_CELLS = ("expected_pos", "subverted_neg", "subverted_pos", "expected_neg")
S2_CELLS = ("mundane", "quirky")
S3_CELLS = (
    "dry_ledger|a_underdog|a_wins",
    "dry_ledger|a_underdog|b_wins",
    "dry_ledger|a_favorite|a_wins",
    "dry_ledger|a_favorite|b_wins",
    "underdog_fable|a_underdog|a_wins",
    "underdog_fable|a_underdog|b_wins",
    "underdog_fable|a_favorite|a_wins",
    "underdog_fable|a_favorite|b_wins",
)
CONTINUATION_KINDS = ("expected", "subverted", "lexical_weird")
STORY_SPANS = ("story_last_token", "open_last_token")
ANCHOR_SPANS = ("turn_mean", "last_token")

# Stage 2 steering constants.
ALPHA_MULTIPLIERS = (0.05, 0.10, 0.15, 0.20, 0.30)
MAX_FLUENCY_DROP_NATS = 0.75
MAX_WEIRD_TO_TWIST_RATIO = 0.50
ZERO_HOOK_MAX_ABS_DIFF = 0.30
STAGE2_TREATMENT_ARMS = ("subversion_s1", "subversion_orth_surprisal", "parity_underdog")
STAGE2_CONTROL_ARMS = ("surprisal_ctrl", "random_ctrl", "pass_through")
STAGE2_STEERED_ARMS = (*STAGE2_TREATMENT_ARMS, *STAGE2_CONTROL_ARMS)

S1_CELL_CONTRASTS = (
    "subverted_pos_vs_expected_pos",
    "subverted_neg_vs_expected_neg",
    "subverted_pos_vs_expected_neg",
    "subverted_neg_vs_expected_pos",
)
S1_ALL_TARGETS = ("subversion_xor", *S1_CELL_CONTRASTS)
S3_PRIMARY_CONTRASTS = (
    "diegetic_upset",
    "diegetic_upset_in_ledger",
    "diegetic_upset_in_fable",
    "genre_subversion",
    "genre_frame",
)


# ---------------------------------------------------------------------------
# Basic linear algebra, validation & statistical primitives
# ---------------------------------------------------------------------------

def _check_array(data: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be finite with shape {shape}; got {arr.shape}")
    return arr


def _unit(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else np.zeros_like(v)


def _unit_columns(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(m, axis=0, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def _vector_record(vector: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vector, dtype="<f8")
    return dict(
        sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
        l2_norm=float(np.linalg.norm(arr)),
    )


def _paired_scale(delta: np.ndarray) -> np.ndarray:
    """Sample-SD standardized paired mean, scale-invariant across depth."""
    arr = np.asarray(delta, dtype=float)
    magnitude = np.abs(arr).max(axis=0)
    relative = np.divide(arr, magnitude, out=np.zeros_like(arr), where=magnitude > 0)
    return relative.mean(axis=0) / np.maximum(relative.std(axis=0, ddof=1), _EPS)


def _two_sided_mc(null: np.ndarray, observed: float) -> float:
    threshold = abs(float(observed))
    null_abs = np.abs(np.asarray(null, dtype=float))
    tail = (null_abs >= threshold) | np.isclose(null_abs, threshold, rtol=1e-12, atol=0.0)
    return float((1 + int(tail.sum())) / (len(null_abs) + 1))


def _sign_flip_test(delta: np.ndarray, *, rng: np.random.Generator | None = None,
                    signs: np.ndarray | None = None, draws: int = DRAWS) -> dict[str, Any]:
    """Paired two-sided sign-flip test (exact 2^n for n <= 10, Monte Carlo otherwise)."""
    arr = np.asarray(delta, dtype=float).reshape(-1)
    n = len(arr)
    if n < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Sign-flip test requires at least 2 finite values; got shape {arr.shape}")
    observed = float(arr.mean())
    if n <= 10:
        # Exact enumeration over all 2^n sign vectors (includes +1^n and -1^n).
        all_signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=float)
        null_means = (all_signs @ arr) / n
        threshold = abs(observed)
        null_abs = np.abs(null_means)
        tail = (null_abs >= threshold) | np.isclose(null_abs, threshold, rtol=1e-12, atol=0.0)
        p_val = float(int(tail.sum()) / len(null_means))
        return dict(
            p_two_sided=p_val,
            null_mean=float(null_means.mean()),
            null_sd=float(null_means.std(ddof=0)),
            draws=int(len(null_means)),
            exact=True,
        )
    if signs is None:
        if rng is None:
            raise ValueError("Monte Carlo sign-flip test requires rng or pre-drawn signs")
        signs = rng.choice((-1.0, 1.0), size=(n, draws))
    null_means = (arr @ signs) / n
    return dict(
        p_two_sided=_two_sided_mc(null_means, observed),
        null_mean=float(null_means.mean()),
        null_sd=float(null_means.std(ddof=1)) if len(null_means) > 1 else 0.0,
        draws=int(signs.shape[1]),
        exact=False,
    )


def _paired_summary(delta: np.ndarray, *, rng: np.random.Generator | None = None,
                    signs: np.ndarray | None = None, draws: int = DRAWS) -> dict[str, Any]:
    arr = np.asarray(delta, dtype=float).reshape(-1)
    flip = _sign_flip_test(arr, rng=rng, signs=signs, draws=draws)
    scaled = float(_paired_scale(arr))
    return dict(
        delta=float(arr.mean()),
        paired_d=scaled if np.isfinite(scaled) else None,
        p_two_sided=flip["p_two_sided"],
        sign_flip=flip,
    )


def _orthonormal_subspace(columns: np.ndarray) -> np.ndarray:
    """Symmetric orthonormal basis via SVD for projection removal."""
    mat = np.asarray(columns, dtype=float)
    if mat.ndim == 1:
        mat = mat[:, None]
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    cutoff = max(float(s.max(initial=0.0)) * 1e-12, 1e-12)
    return u[:, s > cutoff]


def _lowdin_orth_pair(v1: np.ndarray, v2: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Symmetric Löwdin orthogonalization of two unit directions."""
    u1, u2 = _unit(v1), _unit(v2)
    pair = np.column_stack((u1, u2))
    gram = pair.T @ pair
    cos_before = float(gram[0, 1])
    evals, evecs = np.linalg.eigh(gram)
    if evals[0] <= 1e-12:
        raise ValueError("Linearly dependent nuisance directions in Löwdin orthogonalization")
    orth = pair @ ((evecs / np.sqrt(evals)) @ evecs.T)
    if not np.allclose(orth.T @ orth, np.eye(2), atol=1e-12, rtol=0.0):
        raise ValueError("Ill-conditioned Löwdin orthogonalization")
    return orth[:, 0], orth[:, 1], cos_before


def _project_out_subspace(basis: np.ndarray, q: np.ndarray | None) -> np.ndarray:
    if q is None or q.shape[1] == 0:
        return basis
    return basis - q @ (q.T @ basis)


def _rms_norm(x: np.ndarray) -> float:
    """RMS L2 norm of contrast vectors [N, width]."""
    arr = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(np.sum(arr * arr, axis=-1))))


# ---------------------------------------------------------------------------
# Split extractors & contrast definitions for M012 & M016
# ---------------------------------------------------------------------------

def _split_rows(rows: list[dict[str, Any]], label: str) -> tuple[np.ndarray, np.ndarray]:
    split = np.array([r["split"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    discovery = split == "discovery"
    if (not np.all(discovery | (split == "sealed")) or not discovery.any()
            or discovery.all() or (set(domains[discovery]) & set(domains[~discovery]))):
        raise ValueError(f"{label}: discovery and sealed domains must be disjoint and nonempty")
    return discovery, domains


def underdog_contrast(x: np.ndarray, key: str) -> np.ndarray:
    """Compute M012 contrasts on [Q, 4, ...] in UW, FW, UL, FL order."""
    if key == "parity":
        return 0.5 * (x[:, 0] + x[:, 3]) - 0.5 * (x[:, 1] + x[:, 2])
    if key == "v_status":
        return 0.5 * (x[:, 0] + x[:, 2]) - 0.5 * (x[:, 1] + x[:, 3])
    if key == "v_outcome":
        return 0.5 * (x[:, 0] + x[:, 1]) - 0.5 * (x[:, 2] + x[:, 3])
    raise ValueError(f"Unknown underdog contrast: {key}")


def s1_contrast(x: np.ndarray, key: str) -> np.ndarray:
    """Compute M016 Section 1 contrasts on [Q, 4, ...] in EP, SN, SP, EN order."""
    if key == "subversion_xor":
        return 0.5 * (x[:, 1] + x[:, 2]) - 0.5 * (x[:, 0] + x[:, 3])
    if key == "setup_main":
        return 0.5 * (x[:, 0] + x[:, 1]) - 0.5 * (x[:, 2] + x[:, 3])
    if key == "payoff_main":
        return 0.5 * (x[:, 0] + x[:, 2]) - 0.5 * (x[:, 1] + x[:, 3])
    if key == "subverted_pos_vs_expected_pos":
        return x[:, 2] - x[:, 0]
    if key == "subverted_neg_vs_expected_neg":
        return x[:, 1] - x[:, 3]
    if key == "subverted_pos_vs_expected_neg":
        return x[:, 2] - x[:, 3]
    if key == "subverted_neg_vs_expected_pos":
        return x[:, 1] - x[:, 0]
    raise ValueError(f"Unknown Section 1 contrast: {key}")


def s1_auroc(scores: np.ndarray, key: str) -> float:
    """AUROC for Section 1 scalar scores [Q, 4]."""
    if key == "subversion_xor":
        return float(auroc(scores[:, [1, 2]].ravel(), scores[:, [0, 3]].ravel()))
    if key == "setup_main":
        return float(auroc(scores[:, [0, 1]].ravel(), scores[:, [2, 3]].ravel()))
    if key == "payoff_main":
        return float(auroc(scores[:, [0, 2]].ravel(), scores[:, [1, 3]].ravel()))
    pair_map = {
        "subverted_pos_vs_expected_pos": (2, 0),
        "subverted_neg_vs_expected_neg": (1, 3),
        "subverted_pos_vs_expected_neg": (2, 3),
        "subverted_neg_vs_expected_pos": (1, 0),
    }
    if key in pair_map:
        pos, neg = pair_map[key]
        return float(auroc(scores[:, pos], scores[:, neg]))
    raise ValueError(f"Unknown Section 1 AUROC contrast: {key}")


def s2_contrast(x: np.ndarray) -> np.ndarray:
    """Compute M016 Section 2 quirky - mundane contrast on [P, 2, ...]."""
    return x[:, 1] - x[:, 0]


def s3_contrast(x: np.ndarray, key: str) -> np.ndarray:
    """Compute exact orthogonal M016 Section 3 2x2x2 contrasts on [O, 8, ...].

    Cell index map (S3_CELLS):
      0: dry_ledger|a_underdog|a_wins     (diegetic=+, genre_subv=+)
      1: dry_ledger|a_underdog|b_wins     (diegetic=-, genre_subv=-)
      2: dry_ledger|a_favorite|a_wins     (diegetic=-, genre_subv=-)
      3: dry_ledger|a_favorite|b_wins     (diegetic=+, genre_subv=+)
      4: underdog_fable|a_underdog|a_wins (diegetic=+, genre_subv=-)
      5: underdog_fable|a_underdog|b_wins (diegetic=-, genre_subv=+)
      6: underdog_fable|a_favorite|a_wins (diegetic=-, genre_subv=+)
      7: underdog_fable|a_favorite|b_wins (diegetic=+, genre_subv=-)
    """
    if key == "diegetic_upset":
        return 0.25 * (x[:, 0] + x[:, 3] + x[:, 4] + x[:, 7]) - 0.25 * (x[:, 1] + x[:, 2] + x[:, 5] + x[:, 6])
    if key == "diegetic_upset_in_ledger":
        return 0.5 * (x[:, 0] + x[:, 3]) - 0.5 * (x[:, 1] + x[:, 2])
    if key == "diegetic_upset_in_fable":
        return 0.5 * (x[:, 4] + x[:, 7]) - 0.5 * (x[:, 5] + x[:, 6])
    if key == "genre_subversion":
        # Exact identity: 0.5 * (diegetic_upset_in_ledger - diegetic_upset_in_fable)
        return 0.25 * (x[:, 0] + x[:, 3] + x[:, 5] + x[:, 6]) - 0.25 * (x[:, 1] + x[:, 2] + x[:, 4] + x[:, 7])
    if key == "genre_frame":
        return 0.25 * (x[:, 4] + x[:, 5] + x[:, 6] + x[:, 7]) - 0.25 * (x[:, 0] + x[:, 1] + x[:, 2] + x[:, 3])
    if key == "winner_a_vs_b":
        return 0.25 * (x[:, 0] + x[:, 2] + x[:, 4] + x[:, 6]) - 0.25 * (x[:, 1] + x[:, 3] + x[:, 5] + x[:, 7])
    if key == "odds_a_underdog_vs_favorite":
        return 0.25 * (x[:, 0] + x[:, 1] + x[:, 4] + x[:, 5]) - 0.25 * (x[:, 2] + x[:, 3] + x[:, 6] + x[:, 7])
    raise ValueError(f"Unknown Section 3 contrast: {key}")


def s3_auroc(scores: np.ndarray, key: str) -> float:
    groups = {
        "diegetic_upset": ([0, 3, 4, 7], [1, 2, 5, 6]),
        "diegetic_upset_in_ledger": ([0, 3], [1, 2]),
        "diegetic_upset_in_fable": ([4, 7], [5, 6]),
        "genre_subversion": ([0, 3, 5, 6], [1, 2, 4, 7]),
        "genre_frame": ([4, 5, 6, 7], [0, 1, 2, 3]),
        "winner_a_vs_b": ([0, 2, 4, 6], [1, 3, 5, 7]),
        "odds_a_underdog_vs_favorite": ([0, 1, 4, 5], [2, 3, 6, 7]),
    }
    if key not in groups:
        raise ValueError(f"Unknown Section 3 AUROC contrast: {key}")
    pos, neg = groups[key]
    return float(auroc(scores[:, pos].ravel(), scores[:, neg].ravel()))


# ---------------------------------------------------------------------------
# Scale-normalized depth-reselected LODO probe engine
# ---------------------------------------------------------------------------

def _normalized_bases(x: np.ndarray, penalties: tuple[float, ...],
                      nuisance_q: np.ndarray | None = None):
    """Build ridge/mean_diff bases on RMS-normalized discovery contrasts."""
    scale = _rms_norm(x)
    design = x / scale if scale > 0 else x
    for penalty, basis in _interaction_bases(design[:, None], penalties):
        yield penalty, _project_out_subspace(basis, nuisance_q)


def _lodo_curve(x: np.ndarray, domains: np.ndarray, layers: list[int],
                signs: np.ndarray, penalties: tuple[float, ...],
                nuisance_fn=None) -> dict[tuple[int, float], tuple[np.ndarray, np.ndarray]]:
    """Scale-normalized pooled out-of-domain paired d across depths and penalties."""
    curve = {}
    unique_domains = np.unique(domains)
    if len(unique_domains) < 2:
        raise ValueError("LODO requires at least 2 discovery domains")
    for j, layer in enumerate(layers):
        fold_preds = {p: np.empty_like(signs) for p in penalties}
        for domain in unique_domains:
            keep = domains != domain
            q = None if nuisance_fn is None else nuisance_fn(keep, j)
            for penalty, basis in _normalized_bases(x[keep, j], penalties, q):
                fold_preds[penalty][~keep] = _projections(basis, signs[keep], x[~keep, j]) * signs[~keep]
        for penalty, delta in fold_preds.items():
            curve[layer, penalty] = (_paired_scale(delta), delta.mean(axis=0))
    return curve


def _choose_site(curve: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]],
                 depths: list[int] | tuple[int, ...]) -> np.ndarray:
    """Select (layer, C) maximizing pooled LODO paired_d; earlier depth then smaller C breaks ties."""
    sites = sorted(site for site in curve if site[0] in depths)
    if not sites:
        raise ValueError(f"No LODO sites available in depths {depths}")
    stats = np.stack([curve[site][0] for site in sites])
    return np.asarray(sites)[stats.argmax(axis=0)]


def _check_layers(layers: list[int]) -> list[int]:
    out = [int(d) for d in layers]
    if len(out) < 3 or out[0] != 0 or out != sorted(set(out)):
        raise ValueError(f"Expected Layer 0 followed by >=2 strictly increasing layers; got {out}")
    return out


def _fit_discovery_probe(train_contrast: np.ndarray, domains: np.ndarray, layers: list[int],
                         *, ridge: bool = True, eligible_depths: list[int] | None = None,
                         nuisance_fn=None) -> dict[str, Any]:
    """Fit a discovery-only scale-normalized LODO probe (no sealed data)."""
    layers = _check_layers(layers)
    x = np.asarray(train_contrast, dtype=float)
    domains = np.asarray(domains)
    if x.ndim != 3 or x.shape[:2] != (len(domains), len(layers)) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite [N_disc, n_layers, width]; got {x.shape}")
    penalties = PENALTIES if ridge else (0.0,)
    signs = np.ones((len(x), 1), dtype=float)
    depths = layers[1:] if eligible_depths is None else [int(d) for d in eligible_depths]
    with threadpool_limits(limits=1, user_api="blas"):
        curve = _lodo_curve(x, domains, layers, signs, penalties, nuisance_fn=nuisance_fn)
        peak_layer, peak_c = _choose_site(curve, depths)[0]
        floor_layer, floor_c = _choose_site(curve, (0,))[0]
        all_keep = np.ones(len(x), dtype=bool)
        vectors = {}
        rms_by_layer = {}
        for j, layer in enumerate(layers):
            rms_by_layer[layer] = _rms_norm(x[:, j])
            c_sel = float(_choose_site(curve, (layer,))[0][1])
            q = None if nuisance_fn is None else nuisance_fn(all_keep, j)
            _, basis = next(_normalized_bases(x[:, j], (c_sel,), q))
            vectors[layer] = dict(
                layer=layer, C=c_sel if ridge else None,
                vector=_unit(basis.sum(axis=1)),
                discovery_lodo_d=float(curve[layer, c_sel][0][0]),
                discovery_rms=rms_by_layer[layer],
            )
    peak_entry = vectors[int(peak_layer)]
    floor_entry = vectors[int(floor_layer)]
    return dict(
        peak_layer=int(peak_layer),
        peak_C=float(peak_c) if ridge else None,
        peak_vector=peak_entry["vector"],
        peak_lodo_d=float(curve[int(peak_layer), float(peak_c)][0][0]),
        floor_layer=int(floor_layer),
        floor_C=float(floor_c) if ridge else None,
        floor_vector=floor_entry["vector"],
        floor_lodo_d=float(curve[int(floor_layer), float(floor_c)][0][0]),
        by_layer=vectors,
        rms_by_layer=rms_by_layer,
        discovery_lodo={f"{d}/{c}": dict(paired_d=float(sc[0]), delta=float(raw[0]))
                        for (d, c), (sc, raw) in curve.items()},
    )


def _refit_stats(delta_obs: np.ndarray, refits: np.ndarray, rms_obs: float,
                 rms_refit: np.ndarray, *, rng: np.random.Generator,
                 signs: np.ndarray | None = None, draws: int = DRAWS) -> dict[str, Any]:
    """Compute sign-flip, scale-normalized refit, RMS-normed refit, and raw refit p-values."""
    raw = float(delta_obs.mean())
    scaled = float(_paired_scale(delta_obs))
    flip = _sign_flip_test(delta_obs, rng=rng, signs=signs, draws=draws)
    scaled_refit_p = _two_sided_mc(_paired_scale(refits), scaled)
    raw_refit_p = _two_sided_mc(refits.mean(axis=0), raw)
    obs_rms = raw / rms_obs if rms_obs > 0 else 0.0
    refit_rms = np.divide(refits.mean(axis=0), rms_refit,
                          out=np.zeros(refits.shape[1]), where=rms_refit > 0)
    rms_normed_refit_p = _two_sided_mc(refit_rms, obs_rms)
    return dict(
        delta=raw,
        paired_d=scaled if np.isfinite(scaled) else None,
        sign_flip_p=flip["p_two_sided"],
        sign_flip=flip,
        scaled_refit_p=scaled_refit_p,
        rms_normed_refit_p=rms_normed_refit_p,
        raw_refit_p=raw_refit_p,
        joint_p=max(flip["p_two_sided"], scaled_refit_p),
        rms_joint_p=max(flip["p_two_sided"], rms_normed_refit_p),
        raw_joint_p=max(flip["p_two_sided"], raw_refit_p),
    )


def probe_contrast_lodo(
    train_contrast: np.ndarray,
    sealed_targets: dict[str, np.ndarray],
    domains: np.ndarray,
    layers: list[int],
    *,
    sealed_auroc_fn=None,
    ridge: bool = True,
    nuisance_fn=None,
    seed: int = 42,
    draws: int = DRAWS,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Scale-normalized depth-reselected LODO probe with full sign-scrambled discovery refits.

    Returns (report_dict, frozen_vectors_dict) where frozen_vectors_dict has keys
    'peak', 'layer0_floor', and per-layer integer keys.
    """
    layers = _check_layers(layers)
    x = np.asarray(train_contrast, dtype=float)
    domains = np.asarray(domains)
    if x.ndim != 3 or x.shape[:2] != (len(domains), len(layers)) or not np.isfinite(x).all():
        raise ValueError(f"Invalid discovery contrast tensor shape {x.shape}")
    target_names = list(sealed_targets.keys())
    if not target_names:
        raise ValueError("Expected at least one sealed target contrast")
    n_sealed = len(sealed_targets[target_names[0]])
    if n_sealed < 2 or draws < 1:
        raise ValueError("Need at least 2 sealed items and 1 draw")
    held = np.stack([_check_array(sealed_targets[k], (n_sealed, len(layers), x.shape[-1]), k)
                     for k in target_names])
    penalties = PENALTIES if ridge else (0.0,)
    rng = np.random.default_rng(seed)
    signs = np.column_stack((np.ones(len(x)), rng.choice((-1.0, 1.0), size=(len(x), draws))))
    flip_signs = rng.choice((-1.0, 1.0), size=(n_sealed, draws)) if n_sealed > 10 else None
    all_keep = np.ones(len(x), dtype=bool)
    rms_by_idx = np.array([_rms_norm(x[:, j]) for j in range(len(layers))], dtype=float)

    with threadpool_limits(limits=1, user_api="blas"):
        curve = _lodo_curve(x, domains, layers, signs, penalties, nuisance_fn=nuisance_fn)
        cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}

        def evaluate(chosen: np.ndarray, *, depth_reselected: bool) -> tuple[dict[str, Any], np.ndarray]:
            proj = np.empty((len(target_names), n_sealed, draws + 1), dtype=float)
            rms_chosen = np.empty(draws + 1, dtype=float)
            for layer_val, pen_val in np.unique(chosen, axis=0):
                layer_i, pen_f = int(layer_val), float(pen_val)
                j = layers.index(layer_i)
                sel = np.all(chosen == (layer_val, pen_val), axis=1)
                site = (layer_i, pen_f)
                if site not in cache:
                    q = None if nuisance_fn is None else nuisance_fn(all_keep, j)
                    _, basis = next(_normalized_bases(x[:, j], (pen_f,), q))
                    vals = held[:, :, j].reshape(-1, x.shape[-1])
                    cache[site] = basis, _projections(basis, signs, vals).reshape(proj.shape)
                proj[:, :, sel] = cache[site][1][:, :, sel]
                rms_chosen[sel] = rms_by_idx[j]
            layer_i, pen_f = int(chosen[0, 0]), float(chosen[0, 1])
            j = layers.index(layer_i)
            vec = _unit(cache[layer_i, pen_f][0].sum(axis=1))
            stats = {}
            for t_idx, t_name in enumerate(target_names):
                st = _refit_stats(
                    proj[t_idx, :, 0], proj[t_idx, :, 1:], float(rms_chosen[0]), rms_chosen[1:],
                    rng=rng, signs=flip_signs, draws=draws,
                )
                st["depth_reselected"] = bool(depth_reselected)
                if sealed_auroc_fn is not None:
                    st["auroc"] = float(sealed_auroc_fn(t_name, j, vec))
                stats[t_name] = st
            rec = dict(
                layer=layer_i,
                C=float(pen_f) if ridge else None,
                discovery_rms=float(rms_by_idx[j]),
                discovery_lodo_d=float(curve[layer_i, pen_f][0][0]),
                sealed=stats,
                **_vector_record(vec),
                refit_layer_counts={str(d): int((chosen[1:, 0] == d).sum()) for d in layers},
                refit_penalty_counts={str(c): int((chosen[1:, 1] == c).sum()) for c in penalties},
            )
            return rec, vec

        depth_curve = []
        vectors: dict[Any, np.ndarray] = {}
        for d in layers:
            rec, vec = evaluate(_choose_site(curve, (d,)), depth_reselected=False)
            depth_curve.append(rec)
            vectors[d] = vec
        peak_rec, peak_vec = evaluate(_choose_site(curve, layers[1:]), depth_reselected=True)
        vectors["peak"] = peak_vec
        vectors["layer0_floor"] = vectors[0]

    report = dict(
        peak=peak_rec,
        layer0_floor=depth_curve[0],
        depth_curve=depth_curve,
        discovery_lodo={f"{d}/{c}": dict(paired_d=float(sc[0]), delta=float(raw[0]))
                        for (d, c), (sc, raw) in curve.items()},
    )
    return report, vectors


def evaluate_frozen_direction(
    direction: np.ndarray,
    sealed_contrast_vecs: np.ndarray,
    *,
    auroc_value: float | None = None,
    seed: int = 42,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Evaluate a frozen unit direction on sealed contrast vectors [N, width] with random-direction null."""
    u = _unit(direction)
    c = np.asarray(sealed_contrast_vecs, dtype=float)
    if c.ndim != 2 or c.shape[1] != len(u) or len(c) < 2 or not np.isfinite(c).all():
        raise ValueError(f"Invalid sealed contrast matrix {c.shape} for vector dim {len(u)}")
    rng = np.random.default_rng(seed)
    delta = c @ u
    summary = _paired_summary(delta, rng=rng, draws=draws)
    w_rand = _unit_columns(rng.standard_normal((len(u), draws)))
    rand_proj = c @ w_rand  # [N, draws]
    rand_means = rand_proj.mean(axis=0)
    rand_d = _paired_scale(rand_proj)
    summary["random_direction_null"] = dict(
        p_two_sided=_two_sided_mc(rand_means, summary["delta"]),
        paired_d_p_two_sided=_two_sided_mc(rand_d, float(_paired_scale(delta))),
        null_mean=float(rand_means.mean()),
        null_sd=float(rand_means.std(ddof=1)) if draws > 1 else 0.0,
        draws=int(draws),
    )
    if auroc_value is not None:
        summary["auroc"] = float(auroc_value)
    return summary


# ---------------------------------------------------------------------------
# Section-specific Stage 1 analyzers
# ---------------------------------------------------------------------------

def _classify_s1_subversion(stats: dict[str, Any], *, p_key: str = "joint_p") -> dict[str, Any]:
    """Require symmetric subversion: XOR + all four subverted-vs-expected cell contrasts."""
    def _ok(row: dict[str, Any]) -> bool:
        return bool(row["delta"] > 0 and row[p_key] <= 0.05)

    checks = {"subversion_xor_pass": _ok(stats["subversion_xor"])}
    for key in S1_CELL_CONTRASTS:
        checks[key + "_pass"] = _ok(stats[key])
    all_pass = all(checks.values())
    if all_pass:
        label = "symmetric_subversion"
    elif checks["subversion_xor_pass"]:
        label = "single_valence_or_asymmetric"
    else:
        label = "null"
    return dict(checks, symmetric_subversion_pass=all_pass, pattern_label=label)


def analyze_underdog_discovery(
    ud_disc_states: np.ndarray,
    ud_disc_domains: np.ndarray,
    layers: list[int],
    *,
    eligible_depths: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Fit discovery-only v_parity_underdog and v_parity_underdog_orth (SVD/Löwdin)."""
    layers = _check_layers(layers)
    n_q = len(ud_disc_domains)
    x = _check_array(ud_disc_states, (n_q, 4, len(layers), ud_disc_states.shape[-1]), "underdog_disc")
    domains = np.asarray(ud_disc_domains)
    parity = underdog_contrast(x, "parity")
    status_all = underdog_contrast(x, "v_status")
    outcome_all = underdog_contrast(x, "v_outcome")

    def nuisance_status_outcome(keep: np.ndarray, j: int) -> np.ndarray:
        v_s = status_all[keep, j].mean(axis=0)
        v_o = outcome_all[keep, j].mean(axis=0)
        return _orthonormal_subspace(np.column_stack((v_s, v_o)))

    report: dict[str, Any] = {}
    fitted: dict[str, dict[str, Any]] = {}
    all_keep = np.ones(n_q, dtype=bool)
    for name, use_orth in (("v_parity_underdog", False), ("v_parity_underdog_orth", True)):
        report[name] = {}
        fitted[name] = {}
        for method, ridge in (("ridge", True), ("mean_diff", False)):
            fit = _fit_discovery_probe(
                parity, domains, layers, ridge=ridge, eligible_depths=eligible_depths,
                nuisance_fn=nuisance_status_outcome if use_orth else None,
            )
            j_peak = layers.index(fit["peak_layer"])
            v_s = _unit(status_all[all_keep, j_peak].mean(axis=0))
            v_o = _unit(outcome_all[all_keep, j_peak].mean(axis=0))
            cos_so = float(v_s @ v_o)
            peak_vec = fit["peak_vector"]
            rec = dict(
                peak_layer=fit["peak_layer"],
                peak_C=fit["peak_C"],
                peak_lodo_d=fit["peak_lodo_d"],
                floor_layer=fit["floor_layer"],
                floor_lodo_d=fit["floor_lodo_d"],
                **_vector_record(peak_vec),
                floor_vector_sha256=_vector_record(fit["floor_vector"])["sha256"],
                cos_with_v_status=float(peak_vec @ v_s),
                cos_with_v_outcome=float(peak_vec @ v_o),
                cos_status_outcome_at_peak=cos_so,
                discovery_lodo=fit["discovery_lodo"],
            )
            if use_orth and np.linalg.norm(v_s) > 1e-12 and np.linalg.norm(v_o) > 1e-12 and abs(cos_so) < 1.0 - 1e-12:
                ls, lo, cos_before = _lowdin_orth_pair(v_s, v_o)
                rec["lowdin_status_outcome_cos_before"] = cos_before
                rec["lowdin_status_outcome_cos_after"] = float(ls @ lo)
                rec["cos_with_lowdin_status"] = float(peak_vec @ ls)
                rec["cos_with_lowdin_outcome"] = float(peak_vec @ lo)
            report[name][method] = rec
            fitted[name][method] = fit
    return report, fitted


def _probe_layer0_only(
    train_contrast: np.ndarray,
    sealed_contrast: np.ndarray,
    domains: np.ndarray,
    *,
    contrast_name: str,
    sealed_auroc_fn=None,
    ridge: bool = True,
    seed: int = 42,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Fast Layer-0-only LODO probe for the M016-T3 BPE/Layer-0 caveat audit."""
    x = np.asarray(train_contrast, dtype=float)
    se = np.asarray(sealed_contrast, dtype=float)
    domains = np.asarray(domains)
    n_sealed = len(se)
    penalties = PENALTIES if ridge else (0.0,)
    rng = np.random.default_rng(seed)
    signs = np.column_stack((np.ones(len(x)), rng.choice((-1.0, 1.0), size=(len(x), draws))))
    flip_signs = rng.choice((-1.0, 1.0), size=(n_sealed, draws)) if n_sealed > 10 else None
    rms_0 = _rms_norm(x)
    with threadpool_limits(limits=1, user_api="blas"):
        curve = _lodo_curve(x[:, None, :], domains, [0], signs, penalties)
        chosen = _choose_site(curve, (0,))
        proj = np.empty((n_sealed, draws + 1), dtype=float)
        cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for _, pen_val in np.unique(chosen, axis=0):
            pen_f = float(pen_val)
            sel = chosen[:, 1] == pen_val
            if pen_f not in cache:
                _, basis = next(_normalized_bases(x, (pen_f,), None))
                cache[pen_f] = basis, _projections(basis, signs, se)
            proj[:, sel] = cache[pen_f][1][:, sel]
        pen_f = float(chosen[0, 1])
        vec = _unit(cache[pen_f][0].sum(axis=1))
        st = _refit_stats(
            proj[:, 0], proj[:, 1:], rms_0, np.full(draws, rms_0, dtype=float),
            rng=rng, signs=flip_signs, draws=draws,
        )
        st["depth_reselected"] = False
        if sealed_auroc_fn is not None:
            st["auroc"] = float(sealed_auroc_fn(contrast_name, 0, vec))
    return dict(
        layer=0,
        C=pen_f if ridge else None,
        discovery_rms=float(rms_0),
        discovery_lodo_d=float(curve[0, pen_f][0][0]),
        sealed={contrast_name: st},
        **_vector_record(vec),
        refit_layer_counts={"0": int(draws)},
        refit_penalty_counts={str(c): int((chosen[1:, 1] == c).sum()) for c in penalties},
    )


def analyze_subversion_s1(
    s1_train: np.ndarray,
    s1_sealed: np.ndarray,
    s1_disc_domains: np.ndarray,
    layers: list[int],
    *,
    underdog_fitted: dict[str, dict[str, Any]] | None = None,
    s2_train: np.ndarray | None = None,
    s2_disc_domains: np.ndarray | None = None,
    s2_sealed: np.ndarray | None = None,
    include_bpe_audit: bool = True,
    seed: int = 42,
    draws: int = DRAWS,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run within-battery S1 subversion probes, zero-shot underdog transfer & Layer-0 BPE audit."""
    layers = _check_layers(layers)
    n_disc, n_seal = len(s1_train), len(s1_sealed)
    width = s1_train.shape[-1]
    tr = _check_array(s1_train, (n_disc, 4, len(layers), width), "s1_train")
    se = _check_array(s1_sealed, (n_seal, 4, len(layers), width), "s1_sealed")
    domains = np.asarray(s1_disc_domains)

    sealed_targets = {key: s1_contrast(se, key) for key in S1_ALL_TARGETS}

    def auroc_fn(target_name: str, j: int, vec: np.ndarray) -> float:
        return s1_auroc(se[:, :, j] @ vec, target_name)

    report: dict[str, Any] = dict(v_subversion_s1={})
    vectors_out: dict[str, dict[str, Any]] = dict(v_subversion_s1={})

    for method, ridge in (("ridge", True), ("mean_diff", False)):
        probe, vecs = probe_contrast_lodo(
            s1_contrast(tr, "subversion_xor"), sealed_targets, domains, layers,
            sealed_auroc_fn=auroc_fn, ridge=ridge, seed=seed, draws=draws,
        )
        for site in ("peak", "layer0_floor"):
            probe[site].update(_classify_s1_subversion(probe[site]["sealed"], p_key="joint_p"))
        for row in probe["depth_curve"]:
            row.update(_classify_s1_subversion(row["sealed"], p_key="joint_p"))
        report["v_subversion_s1"][method] = probe
        vectors_out["v_subversion_s1"][method] = dict(
            peak_layer=probe["peak"]["layer"],
            peak_vector=vecs["peak"],
            floor_vector=vecs["layer0_floor"],
            by_layer={d: vecs[d] for d in layers},
        )

    # Optional surprisal-orthogonalized LODO probe (same 4 discovery domains as S1).
    if s2_train is not None and s2_disc_domains is not None:
        s2_tr = _check_array(s2_train, (len(s2_disc_domains), 2, len(layers), width), "s2_train")
        s2_dom = np.asarray(s2_disc_domains)
        s2_diff = s2_contrast(s2_tr)
        s2_se = (
            _check_array(s2_sealed, (len(s2_sealed), 2, len(layers), width), "s2_sealed")
            if s2_sealed is not None else None
        )
        s2_se_diff = s2_contrast(s2_se) if s2_se is not None else None

        def nuisance_surprisal(keep_s1: np.ndarray, j: int) -> np.ndarray:
            active_domains = set(domains[keep_s1].tolist())
            s2_keep = np.isin(s2_dom, list(active_domains))
            if not s2_keep.any():
                raise ValueError("No Section 2 discovery pairs match active Section 1 domains")
            v_surp = s2_diff[s2_keep, j].mean(axis=0)
            return _orthonormal_subspace(v_surp)

        report["v_subversion_orth_surprisal"] = {}
        vectors_out["v_subversion_orth_surprisal"] = {}
        for method, ridge in (("ridge", True), ("mean_diff", False)):
            probe, vecs = probe_contrast_lodo(
                s1_contrast(tr, "subversion_xor"), sealed_targets, domains, layers,
                sealed_auroc_fn=auroc_fn, ridge=ridge, nuisance_fn=nuisance_surprisal,
                seed=seed, draws=draws,
            )
            j_peak = layers.index(probe["peak"]["layer"])
            v_surp_at_peak = _unit(s2_diff[:, j_peak].mean(axis=0))
            probe["peak"]["cos_with_v_surprisal_at_layer"] = float(vecs["peak"] @ v_surp_at_peak)
            for site in ("peak", "layer0_floor"):
                probe[site].update(_classify_s1_subversion(probe[site]["sealed"], p_key="joint_p"))
                if s2_se is not None and s2_se_diff is not None:
                    j_site = layers.index(probe[site]["layer"])
                    vec_site = vecs[site]
                    surp_scores = s2_se[:, :, j_site] @ vec_site
                    sealed_surp = evaluate_frozen_direction(
                        vec_site, s2_se_diff[:, j_site],
                        auroc_value=float(auroc(surp_scores[:, 1], surp_scores[:, 0])),
                        seed=seed, draws=draws,
                    )
                    delta_xor = float(probe[site]["sealed"]["subversion_xor"]["delta"])
                    delta_surp = float(sealed_surp["delta"])
                    surp_ratio = float(abs(delta_surp) / delta_xor) if delta_xor > 0 else None
                    surp_clean = bool(delta_xor > 0 and abs(delta_surp) <= 0.5 * delta_xor)
                    probe[site]["sealed_surprisal"] = sealed_surp
                    probe[site]["sealed_surprisal_to_xor_ratio"] = surp_ratio
                    probe[site]["sealed_surprisal_clean"] = surp_clean
                    probe[site]["surprisal_clean_subversion_pass"] = bool(
                        probe[site]["symmetric_subversion_pass"] and surp_clean
                    )
            for row in probe["depth_curve"]:
                row.update(_classify_s1_subversion(row["sealed"], p_key="joint_p"))
            report["v_subversion_orth_surprisal"][method] = probe
            vectors_out["v_subversion_orth_surprisal"][method] = dict(
                peak_layer=probe["peak"]["layer"],
                peak_vector=vecs["peak"],
                floor_vector=vecs["layer0_floor"],
                by_layer={d: vecs[d] for d in layers},
            )

    # Zero-shot cross-domain transfer: underdog -> noncompetitive sealed Section 1.
    if underdog_fitted is not None:
        transfer: dict[str, Any] = {}
        for ud_name in ("v_parity_underdog", "v_parity_underdog_orth"):
            if ud_name not in underdog_fitted:
                continue
            transfer[ud_name] = {}
            for method in ("ridge", "mean_diff"):
                fit = underdog_fitted[ud_name][method]
                peak_layer = fit["peak_layer"]
                j_peak = layers.index(peak_layer)
                site_res = {}
                for site_name, layer_i, j_idx, vec in (
                    ("peak", peak_layer, j_peak, fit["peak_vector"]),
                    ("layer0_floor", 0, 0, fit["floor_vector"]),
                ):
                    scores = se[:, :, j_idx] @ vec
                    t_stats = {}
                    for t_name in S1_ALL_TARGETS:
                        t_stats[t_name] = evaluate_frozen_direction(
                            vec, sealed_targets[t_name][:, j_idx],
                            auroc_value=s1_auroc(scores, t_name),
                            seed=seed, draws=draws,
                        )
                    xor_st = t_stats["subversion_xor"]
                    xor_pass = bool(
                        xor_st["delta"] > 0
                        and xor_st["p_two_sided"] <= 0.05
                        and xor_st["random_direction_null"]["p_two_sided"] <= 0.05
                    )
                    cell_checks = _classify_s1_subversion(t_stats, p_key="p_two_sided")
                    site_res[site_name] = dict(
                        source_discovery_layer=int(layer_i),
                        **_vector_record(vec),
                        sealed=t_stats,
                        xor_transfer_pass=xor_pass,
                        symmetric_transfer_pass=bool(xor_pass and cell_checks["symmetric_subversion_pass"]),
                        pattern_label=cell_checks["pattern_label"],
                    )
                transfer[ud_name][method] = site_res
        report["zero_shot_underdog_to_noncompetitive"] = transfer

    # Explicit Layer-0 / BPE caveat audit (from M016-T3): XOR vs marginal setup & payoff.
    if include_bpe_audit:
        bpe_audit: dict[str, Any] = dict(
            note=(
                "M016-T3 BPE/Layer-0 audit: marginal setup_main and payoff_main contrasts can reflect "
                "subword count/embedding asymmetries at Layer 0, which cancel algebraically on subversion_xor."
            ),
            contrasts={},
        )
        for contrast_key in ("subversion_xor", "setup_main", "payoff_main"):
            bpe_audit["contrasts"][contrast_key] = {}

            def _auroc_c(t_name: str, j: int, vec: np.ndarray) -> float:
                return s1_auroc(se[:, :, j] @ vec, t_name)

            for method, ridge in (("mean_diff", False), ("ridge", True)):
                bpe_audit["contrasts"][contrast_key][method] = _probe_layer0_only(
                    s1_contrast(tr[:, :, 0], contrast_key),
                    s1_contrast(se[:, :, 0], contrast_key),
                    domains,
                    contrast_name=contrast_key,
                    sealed_auroc_fn=_auroc_c,
                    ridge=ridge,
                    seed=seed,
                    draws=draws,
                )
        report["bpe_layer0_audit"] = bpe_audit
    return report, vectors_out


def analyze_surprisal_s2(
    s2_train: np.ndarray,
    s2_sealed: np.ndarray,
    s2_disc_domains: np.ndarray,
    layers: list[int],
    *,
    s1_vectors: dict[str, dict[str, Any]] | None = None,
    underdog_fitted: dict[str, dict[str, Any]] | None = None,
    s1_sealed: np.ndarray | None = None,
    seed: int = 42,
    draws: int = DRAWS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit Section 2 lexical surprisal probe and run confound selectivity & orthogonalization."""
    layers = _check_layers(layers)
    n_disc, n_seal = len(s2_train), len(s2_sealed)
    width = s2_train.shape[-1]
    tr = _check_array(s2_train, (n_disc, 2, len(layers), width), "s2_train")
    se = _check_array(s2_sealed, (n_seal, 2, len(layers), width), "s2_sealed")
    domains = np.asarray(s2_disc_domains)

    tr_diff = s2_contrast(tr)
    se_diff = s2_contrast(se)
    sealed_targets = {"surprisal": se_diff}

    def auroc_fn(_t: str, j: int, vec: np.ndarray) -> float:
        scores = se[:, :, j] @ vec
        return float(auroc(scores[:, 1], scores[:, 0]))

    report: dict[str, Any] = dict(v_surprisal={}, confound_selectivity={}, fixed_layer_orth_surprisal={})
    surp_vecs: dict[str, Any] = {}
    for method, ridge in (("ridge", True), ("mean_diff", False)):
        probe, vecs = probe_contrast_lodo(
            tr_diff, sealed_targets, domains, layers,
            sealed_auroc_fn=auroc_fn, ridge=ridge, seed=seed, draws=draws,
        )
        report["v_surprisal"][method] = probe
        surp_vecs[method] = dict(
            peak_layer=probe["peak"]["layer"],
            peak_vector=vecs["peak"],
            floor_vector=vecs["layer0_floor"],
            by_layer={d: vecs[d] for d in layers},
        )

    # Project candidate subversion/underdog vectors onto sealed quirky - mundane.
    def _eval_confound(vec: np.ndarray, layer_i: int, method: str) -> dict[str, Any]:
        j = layers.index(layer_i)
        scores = se[:, :, j] @ vec
        st = evaluate_frozen_direction(
            vec, se_diff[:, j], auroc_value=float(auroc(scores[:, 1], scores[:, 0])),
            seed=seed, draws=draws,
        )
        v_surp_same_layer = surp_vecs[method]["by_layer"][layer_i]
        v_surp_peak = surp_vecs[method]["peak_vector"]
        v_surp_mean_same = _unit(tr_diff[:, j].mean(axis=0))
        st["layer"] = int(layer_i)
        st["cos_with_v_surprisal_at_layer"] = float(_unit(vec) @ v_surp_same_layer)
        st["cos_with_v_surprisal_mean_at_layer"] = float(_unit(vec) @ v_surp_mean_same)
        st["cos_with_v_surprisal_peak"] = float(_unit(vec) @ v_surp_peak)
        return st

    if s1_vectors is not None and "v_subversion_s1" in s1_vectors:
        report["confound_selectivity"]["v_subversion_s1"] = {}
        for method in ("ridge", "mean_diff"):
            entry = s1_vectors["v_subversion_s1"][method]
            layer_i = entry["peak_layer"]
            vec = entry["peak_vector"]
            report["confound_selectivity"]["v_subversion_s1"][method] = _eval_confound(vec, layer_i, method)

            # Fixed-layer exact orthogonalization at L_sub: remove discovery v_surprisal at L_sub.
            v_surp_L = surp_vecs[method]["by_layer"][layer_i]
            raw_orth = vec - float(vec @ v_surp_L) * v_surp_L
            rem_norm = float(np.linalg.norm(raw_orth))
            v_orth = raw_orth / rem_norm if rem_norm > 1e-12 else np.zeros_like(raw_orth)
            orth_rec = dict(
                layer=int(layer_i),
                **_vector_record(v_orth),
                retained_norm=rem_norm,
                cos_with_v_surprisal_before=float(vec @ v_surp_L),
                cos_with_v_surprisal_after=float(v_orth @ v_surp_L),
                sealed_surprisal=_eval_confound(v_orth, layer_i, method),
            )
            if s1_sealed is not None:
                j = layers.index(layer_i)
                s1_scores = s1_sealed[:, :, j] @ v_orth
                s1_target_stats = {
                    t_name: evaluate_frozen_direction(
                        v_orth, s1_contrast(s1_sealed, t_name)[:, j],
                        auroc_value=s1_auroc(s1_scores, t_name),
                        seed=seed, draws=draws,
                    )
                    for t_name in S1_ALL_TARGETS
                }
                s1_class = _classify_s1_subversion(s1_target_stats, p_key="p_two_sided")
                delta_xor = float(s1_target_stats["subversion_xor"]["delta"])
                delta_surp = float(orth_rec["sealed_surprisal"]["delta"])
                surp_clean = bool(delta_xor > 0 and abs(delta_surp) <= 0.5 * delta_xor)
                orth_rec["sealed_s1_subversion_xor"] = s1_target_stats["subversion_xor"]
                orth_rec["sealed_s1_all_targets"] = s1_target_stats
                orth_rec["symmetric_subversion_pass"] = s1_class["symmetric_subversion_pass"]
                orth_rec["sealed_surprisal_to_xor_ratio"] = float(abs(delta_surp) / delta_xor) if delta_xor > 0 else None
                orth_rec["sealed_surprisal_clean"] = surp_clean
                orth_rec["surprisal_clean_subversion_pass"] = bool(
                    s1_class["symmetric_subversion_pass"] and surp_clean
                )
            report["fixed_layer_orth_surprisal"][method] = orth_rec

        if "v_subversion_orth_surprisal" in s1_vectors:
            report["confound_selectivity"]["v_subversion_orth_surprisal"] = {}
            for method in ("ridge", "mean_diff"):
                entry = s1_vectors["v_subversion_orth_surprisal"][method]
                report["confound_selectivity"]["v_subversion_orth_surprisal"][method] = _eval_confound(
                    entry["peak_vector"], entry["peak_layer"], method
                )

    if underdog_fitted is not None:
        for ud_name in ("v_parity_underdog", "v_parity_underdog_orth"):
            if ud_name not in underdog_fitted:
                continue
            report["confound_selectivity"][ud_name] = {}
            for method in ("ridge", "mean_diff"):
                fit = underdog_fitted[ud_name][method]
                report["confound_selectivity"][ud_name][method] = _eval_confound(
                    fit["peak_vector"], fit["peak_layer"], method
                )
    return report, surp_vecs


def _rocky_winner_order_check(
    scores: np.ndarray,
    octuplet_meta: list[dict[str, Any]] | None,
    *,
    rng: np.random.Generator,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Diagnostic balance across a_wins/b_wins, odds, first_named and result_order."""
    out: dict[str, Any] = dict(
        winner_a_vs_b=_paired_summary(s3_contrast(scores, "winner_a_vs_b"), rng=rng, draws=draws),
        odds_a_underdog_vs_favorite=_paired_summary(
            s3_contrast(scores, "odds_a_underdog_vs_favorite"), rng=rng, draws=draws
        ),
    )
    if octuplet_meta is not None:
        if len(octuplet_meta) != len(scores):
            raise ValueError("Rocky octuplet metadata length mismatch")
        d_upset = s3_contrast(scores, "diegetic_upset")
        g_subv = s3_contrast(scores, "genre_subversion")
        for field in ("first_named", "result_order"):
            vals = np.array([str(m[field]) for m in octuplet_meta])
            groups = sorted(set(vals.tolist()))
            sub = {}
            for g in groups:
                mask = vals == g
                sub[g] = dict(
                    n=int(mask.sum()),
                    diegetic_upset_mean=float(d_upset[mask].mean()),
                    genre_subversion_mean=float(g_subv[mask].mean()),
                )
            if len(groups) == 2:
                sub["diff_diegetic_upset"] = sub[groups[0]]["diegetic_upset_mean"] - sub[groups[1]]["diegetic_upset_mean"]
                sub["diff_genre_subversion"] = sub[groups[0]]["genre_subversion_mean"] - sub[groups[1]]["genre_subversion_mean"]
            out[field + "_balance"] = sub
    return out


def _rocky_regime(contrast_stats: dict[str, Any]) -> str:
    """Classify Rocky 2x2x2 regime from both simple effects (ledger & fable).

    Requires BOTH exact sign-flip p <= 0.05 AND random-direction null p <= 0.05
    on each simple effect (diegetic_upset_in_ledger, diegetic_upset_in_fable):
      (+1, +1) -> 'diegetic_upset'   (underdog upset positive in both genres)
      (+1, -1) -> 'genre_subversion' (flips sign with genre expectation)
      (+1,  0) -> 'ledger_only'      (positive in dry_ledger only)
      ( 0, ±1) -> 'fable_only'       (significant in underdog_fable only)
      (-1, -1) -> 'reversed_diegetic'
      (-1, +1) -> 'reversed_genre'
      (-1,  0) -> 'reversed_ledger_only'
      ( 0,  0) -> 'null'
    """
    def _signed_sig(entry: dict[str, Any]) -> int:
        p_flip = entry.get("sign_flip_p", entry.get("p_two_sided", 1.0))
        p_rand = entry["random_direction_null"]["p_two_sided"]
        if p_flip <= 0.05 and p_rand <= 0.05:
            if entry["delta"] > 0:
                return 1
            if entry["delta"] < 0:
                return -1
        return 0

    led = _signed_sig(contrast_stats["diegetic_upset_in_ledger"])
    fab = _signed_sig(contrast_stats["diegetic_upset_in_fable"])
    if led == 1 and fab == 1:
        return "diegetic_upset"
    if led == 1 and fab == -1:
        return "genre_subversion"
    if led == 1 and fab == 0:
        return "ledger_only"
    if led == 0 and fab != 0:
        return "fable_only"
    if led == -1 and fab == -1:
        return "reversed_diegetic"
    if led == -1 and fab == 1:
        return "reversed_genre"
    if led == -1 and fab == 0:
        return "reversed_ledger_only"
    return "null"


def analyze_rocky_s3(
    s3_train: np.ndarray,
    s3_sealed: np.ndarray,
    s3_disc_domains: np.ndarray,
    layers: list[int],
    *,
    sealed_meta: list[dict[str, Any]] | None = None,
    zero_shot_directions: dict[str, dict[str, Any]] | None = None,
    seed: int = 42,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Analyze M016 Section 3 Rocky 2x2x2: zero-shot projections + discovery-fitted S3 probes.

    Because Section 3 has 8 discovery and 8 sealed octuplets (2^8 = 256 sign vectors),
    sealed evaluations use exact sign-flip + 1,000-draw random-direction null + Layer-0 floor.
    """
    layers = _check_layers(layers)
    n_disc, n_seal = len(s3_train), len(s3_sealed)
    width = s3_train.shape[-1]
    tr = _check_array(s3_train, (n_disc, 8, len(layers), width), "s3_train")
    se = _check_array(s3_sealed, (n_seal, 8, len(layers), width), "s3_sealed")
    domains = np.asarray(s3_disc_domains)

    sealed_targets = {key: s3_contrast(se, key) for key in S3_PRIMARY_CONTRASTS}

    report: dict[str, Any] = dict(discovery_probes={}, zero_shot_projections={})
    s3_peak_vecs: dict[str, dict[str, np.ndarray]] = {}
    rng_check = np.random.default_rng(seed + 101)

    for probe_name, contrast_key in (("v_diegetic_s3", "diegetic_upset"),
                                     ("v_genre_subversion_s3", "genre_subversion")):
        report["discovery_probes"][probe_name] = {}
        s3_peak_vecs[probe_name] = {}
        for method, ridge in (("ridge", True), ("mean_diff", False)):
            fit = _fit_discovery_probe(s3_contrast(tr, contrast_key), domains, layers, ridge=ridge)
            site_out = {}
            for site_name, layer_i, pen_val, vec in (
                ("peak", fit["peak_layer"], fit["peak_C"], fit["peak_vector"]),
                ("layer0_floor", fit["floor_layer"], fit["floor_C"], fit["floor_vector"]),
            ):
                j = layers.index(int(layer_i))
                scores = se[:, :, j] @ vec
                c_stats = {}
                for c_key in S3_PRIMARY_CONTRASTS:
                    c_stats[c_key] = evaluate_frozen_direction(
                        vec, sealed_targets[c_key][:, j],
                        auroc_value=s3_auroc(scores, c_key),
                        seed=seed, draws=draws,
                    )
                site_out[site_name] = dict(
                    layer=int(layer_i),
                    C=pen_val,
                    discovery_lodo_d=float(fit["by_layer"][int(layer_i)]["discovery_lodo_d"]),
                    **_vector_record(vec),
                    sealed=c_stats,
                    winner_order_check=_rocky_winner_order_check(
                        scores, sealed_meta, rng=rng_check, draws=draws
                    ),
                    rocky_regime=_rocky_regime(c_stats),
                )
            site_out["discovery_lodo"] = fit["discovery_lodo"]
            report["discovery_probes"][probe_name][method] = site_out
            s3_peak_vecs[probe_name][method] = fit["peak_vector"]

    report["discovery_probes"]["cos_diegetic_vs_genre_subversion"] = {
        method: float(s3_peak_vecs["v_diegetic_s3"][method] @ s3_peak_vecs["v_genre_subversion_s3"][method])
        for method in ("ridge", "mean_diff")
    }

    if zero_shot_directions is not None:
        for dir_name, info in zero_shot_directions.items():
            peak_layer = int(info["peak_layer"])
            j_peak = layers.index(peak_layer)
            site_out = {}
            for site_name, layer_i, j_idx, vec in (
                ("peak", peak_layer, j_peak, info["peak_vector"]),
                ("layer0_floor", 0, 0, info["floor_vector"]),
            ):
                scores = se[:, :, j_idx] @ vec
                c_stats = {}
                for c_key in S3_PRIMARY_CONTRASTS:
                    c_stats[c_key] = evaluate_frozen_direction(
                        vec, sealed_targets[c_key][:, j_idx],
                        auroc_value=s3_auroc(scores, c_key),
                        seed=seed, draws=draws,
                    )
                site_out[site_name] = dict(
                    source_discovery_layer=int(layer_i),
                    **_vector_record(vec),
                    sealed=c_stats,
                    winner_order_check=_rocky_winner_order_check(
                        scores, sealed_meta, rng=rng_check, draws=draws
                    ),
                    rocky_regime=_rocky_regime(c_stats),
                )
            report["zero_shot_projections"][dir_name] = site_out
    return report


def analyze_anchors_s5(
    anchor_states: np.ndarray,
    layers: list[int],
    sub_battery: dict[str, Any],
    directions: dict[str, dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Evaluate frozen directions on M016 Section 5 L1 lexical and L2 plot anchors."""
    layers = _check_layers(layers)
    l1 = sub_battery["anchors"]["level1_lexical"]
    l2 = sub_battery["anchors"]["level2_plots"]
    n_total = len(l1) + len(l2)
    width = anchor_states.shape[-1]
    states = _check_array(anchor_states, (n_total, len(layers), len(ANCHOR_SPANS), width), "anchors_s5")

    l1_cls = np.array([r["class"] for r in l1])
    l2_cls = np.array([r["class"] for r in l2])
    l2_val = np.array([r["ending_valence"] for r in l2])
    off = len(l1)
    groups = (
        ("L1", "subverted_vs_expected",
         np.flatnonzero(l1_cls == "subverted"), np.flatnonzero(l1_cls == "expected")),
        ("L2", "classic_subverted_vs_expected_all",
         off + np.flatnonzero(l2_cls == "classic_subverted"),
         off + np.flatnonzero(l2_cls == "classic_expected")),
        ("L2", "classic_subverted_vs_expected_positive_ending",
         off + np.flatnonzero((l2_cls == "classic_subverted") & (l2_val == "positive")),
         off + np.flatnonzero((l2_cls == "classic_expected") & (l2_val == "positive"))),
        ("L2", "classic_subverted_vs_expected_negative_ending",
         off + np.flatnonzero((l2_cls == "classic_subverted") & (l2_val == "negative")),
         off + np.flatnonzero((l2_cls == "classic_expected") & (l2_val == "negative"))),
        ("L2", "ending_valence_positive_vs_negative",
         off + np.flatnonzero(l2_val == "positive"),
         off + np.flatnonzero(l2_val == "negative")),
    )

    rng = np.random.default_rng(seed)
    w_rand = _unit_columns(rng.standard_normal((width, draws)))
    report: dict[str, Any] = {}
    for dir_name, info in directions.items():
        peak_layer = int(info["peak_layer"])
        j_peak = layers.index(peak_layer)
        dir_out = {}
        for site_name, layer_i, j_idx, vec in (
            ("peak", peak_layer, j_peak, info["peak_vector"]),
            ("layer0_floor", 0, 0, info["floor_vector"]),
        ):
            axes = np.column_stack((_unit(vec), w_rand))
            span_out: dict[str, Any] = {}
            for r_idx, readout in enumerate(ANCHOR_SPANS):
                scores = states[:, j_idx, r_idx] @ axes
                levels: dict[str, Any] = {}
                for level, contrast_name, pos_idx, neg_idx in groups:
                    aucs = auroc(scores[pos_idx], scores[neg_idx])
                    obs = float(aucs[0])
                    null = aucs[1:]
                    p_val = _two_sided_mc(null - 0.5, obs - 0.5)
                    levels.setdefault(level, {})[contrast_name] = dict(
                        auroc=obs,
                        random_direction_null=dict(
                            p_two_sided=p_val,
                            null_mean=float(null.mean()),
                            null_sd=float(null.std(ddof=1)) if draws > 1 else 0.0,
                            draws=int(draws),
                        ),
                    )
                span_out[readout] = levels
            dir_out[site_name] = dict(layer=int(layer_i), **_vector_record(vec), readouts=span_out)
        report[dir_name] = dir_out
    return report


def analyze_stage1(
    *,
    underdog_disc_states: np.ndarray,
    s1_states: np.ndarray,
    s2_states: np.ndarray,
    s3_states: np.ndarray,
    s5_states: np.ndarray | None,
    layers: list[int],
    sub_battery: dict[str, Any],
    ud_battery: dict[str, Any],
    seed: int = 42,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Full Stage 1 analysis across all 5 passes for both story spans."""
    layers = _check_layers(layers)
    ud_disc_mask, ud_domains = _split_rows(ud_battery["level3_quadruplets"], "M012 underdog")
    s1_disc_mask, s1_domains = _split_rows(sub_battery["noncompetitive_2x2"], "M016 S1")
    s2_disc_mask, s2_domains = _split_rows(sub_battery["lexical_surprisal_control"], "M016 S2")
    s3_disc_mask, s3_domains = _split_rows(sub_battery["diegetic_vs_genre_2x2x2"], "M016 S3")
    s3_sealed_meta = [r for r in sub_battery["diegetic_vs_genre_2x2x2"] if r["split"] == "sealed"]

    width = s1_states.shape[-1]
    ud_x = _check_array(underdog_disc_states, (int(ud_disc_mask.sum()), 4, len(layers), len(STORY_SPANS), width), "underdog_disc")
    s1_x = _check_array(s1_states, (len(s1_disc_mask), 4, len(layers), len(STORY_SPANS), width), "subversion_s1")
    s2_x = _check_array(s2_states, (len(s2_disc_mask), 2, len(layers), len(STORY_SPANS), width), "surprisal_s2")
    s3_x = _check_array(s3_states, (len(s3_disc_mask), 8, len(layers), len(STORY_SPANS), width), "rocky_s3")

    report: dict[str, Any] = {}
    for sp_idx, span_name in enumerate(STORY_SPANS):
        ud_rep, ud_fit = analyze_underdog_discovery(
            ud_x[:, :, :, sp_idx], ud_domains[ud_disc_mask], layers
        )
        s1_rep, s1_vecs = analyze_subversion_s1(
            s1_x[s1_disc_mask, :, :, sp_idx], s1_x[~s1_disc_mask, :, :, sp_idx],
            s1_domains[s1_disc_mask], layers,
            underdog_fitted=ud_fit,
            s2_train=s2_x[s2_disc_mask, :, :, sp_idx],
            s2_disc_domains=s2_domains[s2_disc_mask],
            s2_sealed=s2_x[~s2_disc_mask, :, :, sp_idx],
            seed=seed, draws=draws,
        )
        s2_rep, surp_vecs = analyze_surprisal_s2(
            s2_x[s2_disc_mask, :, :, sp_idx], s2_x[~s2_disc_mask, :, :, sp_idx],
            s2_domains[s2_disc_mask], layers,
            s1_vectors=s1_vecs, underdog_fitted=ud_fit,
            s1_sealed=s1_x[~s1_disc_mask, :, :, sp_idx],
            seed=seed, draws=draws,
        )
        zero_shot_dirs = {
            "v_parity_underdog_ridge": ud_fit["v_parity_underdog"]["ridge"],
            "v_parity_underdog_orth_ridge": ud_fit["v_parity_underdog_orth"]["ridge"],
            "v_subversion_s1_ridge": s1_vecs["v_subversion_s1"]["ridge"],
            "v_subversion_orth_surprisal_ridge": s1_vecs["v_subversion_orth_surprisal"]["ridge"],
            "v_parity_underdog_mean_diff": ud_fit["v_parity_underdog"]["mean_diff"],
            "v_subversion_s1_mean_diff": s1_vecs["v_subversion_s1"]["mean_diff"],
        }
        s3_rep = analyze_rocky_s3(
            s3_x[s3_disc_mask, :, :, sp_idx], s3_x[~s3_disc_mask, :, :, sp_idx],
            s3_domains[s3_disc_mask], layers,
            sealed_meta=s3_sealed_meta, zero_shot_directions=zero_shot_dirs,
            seed=seed, draws=draws,
        )
        anchor_dirs = {
            "v_subversion_s1": s1_vecs["v_subversion_s1"]["ridge"],
            "v_subversion_orth_surprisal": s1_vecs["v_subversion_orth_surprisal"]["ridge"],
            "v_parity_underdog": ud_fit["v_parity_underdog"]["ridge"],
            "v_parity_underdog_orth": ud_fit["v_parity_underdog_orth"]["ridge"],
            "v_surprisal": surp_vecs["ridge"],
        }
        s5_rep = (
            analyze_anchors_s5(s5_states, layers, sub_battery, anchor_dirs, seed=seed, draws=draws)
            if s5_states is not None else None
        )
        report[span_name] = dict(
            underdog_disc=ud_rep,
            subversion_s1=s1_rep,
            surprisal_s2=s2_rep,
            rocky_s3=s3_rep,
            anchors_s5=s5_rep,
        )
    return report


# ---------------------------------------------------------------------------
# Stage 2: Discovery-only steering spec, alpha calibration & Gate G4 scoring
# ---------------------------------------------------------------------------

def build_stage2_steering_spec(
    *,
    s1_disc_states: np.ndarray,
    s1_disc_domains: np.ndarray,
    s2_disc_states: np.ndarray,
    s2_disc_domains: np.ndarray,
    ud_disc_states: np.ndarray,
    ud_disc_domains: np.ndarray,
    layers: list[int],
    steering_span: str = "story_last_token",
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build frozen discovery-only steering vectors for Stage 2 Gate G4.

    Accepts ONLY discovery states (24 S1 quads, 12 S2 pairs, 24 M012 quads).
    Target layers L_sub and L_ud are selected strictly from interior layers[1:-1]
    so pass_through at L_final = layers[-1] is strictly downstream.
    """
    layers = _check_layers(layers)
    s1_dom = np.asarray(s1_disc_domains)
    s2_dom = np.asarray(s2_disc_domains)
    ud_dom = np.asarray(ud_disc_domains)
    if (len(s1_disc_states) != 24 or len(s2_disc_states) != 12 or len(ud_disc_states) != 24
            or not np.array_equal(np.unique(s1_dom, return_counts=True)[1], [6] * 4)
            or not np.array_equal(np.unique(s2_dom, return_counts=True)[1], [3] * 4)
            or not np.array_equal(np.unique(ud_dom, return_counts=True)[1], [6] * 4)):
        raise ValueError("Stage 2 steering spec requires discovery-only splits (24 S1, 12 S2, 24 M012)")
    width = s1_disc_states.shape[-1]
    s1 = _check_array(s1_disc_states, (24, 4, len(layers), width), "s1_disc_states")
    s2 = _check_array(s2_disc_states, (12, 2, len(layers), width), "s2_disc_states")
    ud = _check_array(ud_disc_states, (24, 4, len(layers), width), "ud_disc_states")

    interior = layers[1:-1]
    l_final = layers[-1]
    j_final = len(layers) - 1

    s1_xor = s1_contrast(s1, "subversion_xor")
    s2_diff = s2_contrast(s2)
    ud_par = underdog_contrast(ud, "parity")

    s1_fit = _fit_discovery_probe(s1_xor, s1_dom, layers, ridge=True, eligible_depths=interior)
    ud_fit = _fit_discovery_probe(ud_par, ud_dom, layers, ridge=True, eligible_depths=interior)
    s2_fit = _fit_discovery_probe(s2_diff, s2_dom, layers, ridge=True, eligible_depths=interior)

    l_sub = int(s1_fit["peak_layer"])
    j_sub = layers.index(l_sub)
    l_ud = int(ud_fit["peak_layer"])
    j_ud = layers.index(l_ud)

    def _orient(vec: np.ndarray, contrast_arr: np.ndarray, name: str) -> np.ndarray:
        u = _unit(vec)
        gap = float(contrast_arr.mean(axis=0) @ u)
        if not np.isfinite(gap) or np.linalg.norm(u) <= 1e-12:
            raise ValueError(f"Degenerate discovery steering vector for {name}")
        return -u if gap < 0 else u

    v_sub = _orient(s1_fit["peak_vector"], s1_xor[:, j_sub], "subversion_s1")
    v_ud = _orient(ud_fit["peak_vector"], ud_par[:, j_ud], "parity_underdog")
    v_surp = _orient(s2_fit["by_layer"][l_sub]["vector"], s2_diff[:, j_sub], "surprisal_ctrl")

    # Exact orthogonalization of subversion_s1 against discovery surprisal at L_sub.
    raw_orth = v_sub - float(v_sub @ v_surp) * v_surp
    rem_norm = float(np.linalg.norm(raw_orth))
    if rem_norm <= 1e-12:
        raise ValueError("subversion_s1 is collinear with surprisal_ctrl at L_sub")
    v_orth = raw_orth / rem_norm
    if abs(float(v_orth @ v_surp)) >= 1e-12:
        raise ValueError("Orthogonalized subversion vector failed |cos| < 1e-12 check")

    rng = np.random.default_rng(seed)
    v_rand = _unit(rng.standard_normal(width))

    # pass_through at L_final: exact copy of the treatment vector v_sub at matched dose alpha_star
    # (matches M014 & isolates interior computation from trivial output-layer unembedding bias).
    v_pass = v_sub.copy()
    pass_source = "exact_copy_of_subversion_s1_at_L_final"

    vectors = dict(
        subversion_s1=v_sub.astype("<f8"),
        subversion_orth_surprisal=v_orth.astype("<f8"),
        parity_underdog=v_ud.astype("<f8"),
        surprisal_ctrl=v_surp.astype("<f8"),
        random_ctrl=v_rand.astype("<f8"),
        pass_through=v_pass.astype("<f8"),
    )

    r_sub = float(np.median(np.linalg.norm(s1[:, :, j_sub], axis=-1)))
    r_ud = float(np.median(np.linalg.norm(s1[:, :, j_ud], axis=-1)))
    r_final = float(np.median(np.linalg.norm(s1[:, :, j_final], axis=-1)))
    if min(r_sub, r_ud, r_final) <= 1e-9:
        raise ValueError("Zero discovery residual norm at target steering layer")

    arm_layers = dict(
        subversion_s1=l_sub,
        subversion_orth_surprisal=l_sub,
        parity_underdog=l_ud,
        surprisal_ctrl=l_sub,
        random_ctrl=l_sub,
        pass_through=l_final,
    )
    direction_records = {
        name: dict(layer=arm_layers[name], **_vector_record(vec))
        for name, vec in vectors.items()
    }
    spec = dict(
        steering_span=steering_span,
        L_sub=l_sub,
        L_ud=l_ud,
        L_final=l_final,
        normalized_L_sub=float(l_sub / l_final),
        normalized_L_ud=float(l_ud / l_final),
        C_sub=s1_fit["peak_C"],
        C_ud=ud_fit["peak_C"],
        discovery_lodo_d_sub=float(s1_fit["peak_lodo_d"]),
        discovery_lodo_d_ud=float(ud_fit["peak_lodo_d"]),
        median_discovery_resid_norm=dict(L_sub=r_sub, L_ud=r_ud, L_final=r_final),
        alpha_multipliers=list(ALPHA_MULTIPLIERS),
        alpha_grid=[float(m * r_sub) for m in ALPHA_MULTIPLIERS],
        max_fluency_drop_nats=MAX_FLUENCY_DROP_NATS,
        cos_subversion_with_surprisal_at_L_sub=float(v_sub @ v_surp),
        cos_orth_with_surprisal_at_L_sub=float(v_orth @ v_surp),
        orth_retained_norm=rem_norm,
        cos_pass_through_with_subversion_s1=float(v_pass @ v_sub),
        pass_through_source=pass_source,
        vector_encoding="little-endian float64, C order",
        seed=int(seed),
        directions=direction_records,
    )
    return spec, vectors


def _fluency_metrics(base_lp: np.ndarray, pos_lp: np.ndarray, neg_lp: np.ndarray,
                     *, max_fluency_drop: float = MAX_FLUENCY_DROP_NATS) -> dict[str, Any]:
    """Check fluency preservation on expected & subverted continuations."""
    base_pool = 0.5 * (base_lp[:, 0] + base_lp[:, 1])
    pos_pool = 0.5 * (pos_lp[:, 0] + pos_lp[:, 1])
    neg_pool = 0.5 * (neg_lp[:, 0] + neg_lp[:, 1])
    pooled_drop_pos = float((base_pool - pos_pool).mean())
    pooled_drop_neg = float((base_pool - neg_pool).mean())
    pooled_max_drop = max(pooled_drop_pos, pooled_drop_neg)
    boosted_sub_drop = float((base_lp[:, 1] - pos_lp[:, 1]).mean())
    boosted_exp_drop = float((base_lp[:, 0] - neg_lp[:, 0]).mean())
    boosted_max_drop = max(boosted_sub_drop, boosted_exp_drop)
    worst_drop = max(pooled_max_drop, boosted_max_drop)
    return dict(
        pooled_drop_pos=pooled_drop_pos,
        pooled_drop_neg=pooled_drop_neg,
        pooled_max_drop=pooled_max_drop,
        boosted_subverted_drop_at_pos=boosted_sub_drop,
        boosted_expected_drop_at_neg=boosted_exp_drop,
        boosted_max_drop=boosted_max_drop,
        worst_fluency_drop_nats=worst_drop,
        max_fluency_drop_nats=float(max_fluency_drop),
        fluency_pass=bool(worst_drop <= max_fluency_drop),
    )


def calibrate_alpha_discovery(
    disc_no_patch: np.ndarray,
    disc_pos_by_mult: dict[float, np.ndarray],
    disc_neg_by_mult: dict[float, np.ndarray],
    r_sub: float,
    *,
    r_ud: float | None = None,
    multipliers: tuple[float, ...] = ALPHA_MULTIPLIERS,
    max_fluency_drop: float = MAX_FLUENCY_DROP_NATS,
) -> dict[str, Any]:
    """Calibrate steering magnitude strictly on the 16 discovery setups."""
    base = _check_array(disc_no_patch, (16, 3), "disc_no_patch")
    if r_sub <= 0 or not np.isfinite(r_sub):
        raise ValueError("r_sub must be positive and finite")
    r_ud_val = float(r_sub if r_ud is None else r_ud)
    grid_report = []
    passing = []
    boosted_passing = []
    for mult in sorted(float(m) for m in multipliers):
        pos = _check_array(disc_pos_by_mult[mult], (16, 3), f"disc_pos[{mult}]")
        neg = _check_array(disc_neg_by_mult[mult], (16, 3), f"disc_neg[{mult}]")
        m_twist_pos = pos[:, 1] - pos[:, 0]
        m_twist_neg = neg[:, 1] - neg[:, 0]
        m_weird_pos = pos[:, 2] - pos[:, 0]
        m_weird_neg = neg[:, 2] - neg[:, 0]
        obj = float((m_twist_pos - m_twist_neg).mean())
        weird = float((m_weird_pos - m_weird_neg).mean())
        fluency = _fluency_metrics(base, pos, neg, max_fluency_drop=max_fluency_drop)
        # Positive discovery Δlp_subverted(+α) iff boosted_subverted_drop_at_pos < 0.
        sub_boost = bool(fluency["boosted_subverted_drop_at_pos"] < 0.0)
        row = dict(
            multiplier=mult,
            alpha=float(mult * r_sub),
            discovery_delta_twist=obj,
            discovery_delta_weird=weird,
            discovery_delta_lp_subverted_pos=float(-fluency["boosted_subverted_drop_at_pos"]),
            subverted_boost_on_discovery=sub_boost,
            fluency=fluency,
        )
        grid_report.append(row)
        if fluency["fluency_pass"]:
            passing.append(row)
            if sub_boost:
                boosted_passing.append(row)

    fallback = not passing
    if boosted_passing:
        # Prefer fluent multipliers with positive discovery Δlp_subverted(+α); ties go to smaller mult.
        chosen = max(boosted_passing, key=lambda r: (round(r["discovery_delta_twist"], 12), -r["multiplier"]))
    elif passing:
        # Fallback if no fluent multiplier boosts lp_subverted on discovery (marks calibration_ok=False).
        chosen = max(passing, key=lambda r: (round(r["discovery_delta_twist"], 12), -r["multiplier"]))
    else:
        chosen = grid_report[0]
    mult_star = float(chosen["multiplier"])
    alpha_star = float(mult_star * r_sub)
    alpha_ud = float(mult_star * r_ud_val)
    best_delta = float(chosen["discovery_delta_twist"])
    sub_boost_ok = bool(chosen["subverted_boost_on_discovery"])
    calibration_ok = bool((not fallback) and (best_delta > 0.0) and sub_boost_ok)
    return dict(
        mult_star=mult_star,
        alpha_star=alpha_star,
        alpha_ud=alpha_ud,
        fluency_guardrail_fallback=bool(fallback),
        subverted_boost_on_discovery=sub_boost_ok,
        calibration_ok=calibration_ok,
        selected_discovery_delta_twist=best_delta,
        selected_discovery_delta_lp_subverted_pos=float(chosen["discovery_delta_lp_subverted_pos"]),
        selected_fluency=chosen["fluency"],
        grid=grid_report,
    )


def stage2_hook_integrity(no_patch: np.ndarray, zero_hook: np.ndarray,
                          *, max_abs_diff: float = ZERO_HOOK_MAX_ABS_DIFF) -> dict[str, Any]:
    """Verify zero_hook matches fresh no_patch_s2 within tolerance and zero continuation rank flips."""
    base = np.asarray(no_patch, dtype=float)
    zero = np.asarray(zero_hook, dtype=float)
    if (base.shape != zero.shape or base.ndim != 2 or base.shape[1] != 3
            or len(base) < 1 or not np.isfinite(base).all() or not np.isfinite(zero).all()):
        raise ValueError(f"Expected matching finite [N, 3] arrays for hook integrity; got {base.shape} vs {zero.shape}")
    diff_arr = np.abs(zero - base)
    diff = float(np.max(diff_arr))
    flips = 0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        flips += int(np.count_nonzero(np.sign(base[:, a] - base[:, b]) != np.sign(zero[:, a] - zero[:, b])))
    return dict(
        n_setups=int(len(base)),
        max_abs_diff=diff,
        mean_abs_diff=float(np.mean(diff_arr)),
        rms_diff=float(np.sqrt(np.mean((zero - base) ** 2))),
        rank_flips=flips,
        tolerance=float(max_abs_diff),
        strict_pass=bool(diff <= 1e-4 and flips == 0),
        pass_integrity=bool(diff <= max_abs_diff and flips == 0),
    )


def _score_twist_dial_subset(
    lp_map: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    hook_ok: bool,
    seed: int,
    draws: int,
    max_fluency_drop: float,
) -> dict[str, Any]:
    """Evaluate all 5 Gate G4 criteria on a selected subset of sealed setups."""
    idx = np.asarray(indices, dtype=int)
    n = len(idx)
    if n < 2:
        raise ValueError(f"Need at least 2 setups for Gate G4 scoring; got {n}")
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n, draws)) if n > 10 else None
    base = lp_map["no_patch_s2"][idx]
    m_twist_0 = base[:, 1] - base[:, 0]
    m_weird_0 = base[:, 2] - base[:, 0]

    arm_deltas: dict[str, dict[str, Any]] = {}
    for arm in STAGE2_STEERED_ARMS:
        pos = lp_map[f"{arm}_pos"][idx]
        neg = lp_map[f"{arm}_neg"][idx]
        m_twist_pos = pos[:, 1] - pos[:, 0]
        m_twist_neg = neg[:, 1] - neg[:, 0]
        m_weird_pos = pos[:, 2] - pos[:, 0]
        m_weird_neg = neg[:, 2] - neg[:, 0]
        d_twist = m_twist_pos - m_twist_neg
        d_weird = m_weird_pos - m_weird_neg
        d_pos = m_twist_pos - m_twist_0
        d_neg = m_twist_0 - m_twist_neg  # positive => M_twist(-alpha) < M_twist(0)
        d_weird_pos = m_weird_pos - m_weird_0
        d_weird_neg = m_weird_0 - m_weird_neg
        d_lp_sub_pos = pos[:, 1] - base[:, 1]
        d_lp_exp_neg = neg[:, 0] - base[:, 0]
        twist_st = _paired_summary(d_twist, rng=rng, signs=signs, draws=draws)
        weird_st = _paired_summary(d_weird, rng=rng, signs=signs, draws=draws)
        twist_st["abs_delta"] = abs(twist_st["delta"])
        weird_st["abs_delta"] = abs(weird_st["delta"])
        arm_deltas[arm] = dict(
            pos=pos, neg=neg, d_twist=d_twist, d_weird=d_weird, d_pos=d_pos, d_neg=d_neg,
            twist=twist_st,
            weird=weird_st,
            pos_half_step=_paired_summary(d_pos, rng=rng, signs=signs, draws=draws),
            neg_half_step=_paired_summary(d_neg, rng=rng, signs=signs, draws=draws),
            weird_pos_half_step=_paired_summary(d_weird_pos, rng=rng, signs=signs, draws=draws),
            weird_neg_half_step=_paired_summary(d_weird_neg, rng=rng, signs=signs, draws=draws),
            subverted_lp_pos_shift=_paired_summary(d_lp_sub_pos, rng=rng, signs=signs, draws=draws),
            expected_lp_neg_shift=_paired_summary(d_lp_exp_neg, rng=rng, signs=signs, draws=draws),
            twist_minus_weird=_paired_summary(d_twist - d_weird, rng=rng, signs=signs, draws=draws),
            fluency=_fluency_metrics(base, pos, neg, max_fluency_drop=max_fluency_drop),
        )

    arms_report: dict[str, Any] = {}
    for arm in STAGE2_STEERED_ARMS:
        st = arm_deltas[arm]
        delta_t = st["twist"]["delta"]
        delta_w = st["weird"]["delta"]
        delta_pos = st["pos_half_step"]["delta"]
        delta_neg = st["neg_half_step"]["delta"]
        delta_w_pos = st["weird_pos_half_step"]["delta"]
        delta_w_neg = st["weird_neg_half_step"]["delta"]
        delta_sub_pos = st["subverted_lp_pos_shift"]["delta"]
        # Gate 1: Strict bidirectional twist effect — BOTH +alpha vs 0 AND 0 vs -alpha must be significant!
        both_half_steps_sig = bool(
            delta_pos > 0 and st["pos_half_step"]["p_two_sided"] <= 0.05
            and delta_neg > 0 and st["neg_half_step"]["p_two_sided"] <= 0.05
        )
        gate1_bidir = bool(
            delta_t > 0 and st["twist"]["p_two_sided"] <= 0.05
            and both_half_steps_sig
        )
        # Gate 2: Plot-vs-weirdness selectivity (bidirectional + one-sided +alpha & -alpha + genuine subverted boost).
        ratio_ok = bool(delta_t > 0 and abs(delta_w) <= MAX_WEIRD_TO_TWIST_RATIO * delta_t)
        weird_pos_ratio_ok = bool(delta_pos > 0 and abs(delta_w_pos) <= MAX_WEIRD_TO_TWIST_RATIO * delta_pos)
        weird_neg_ratio_ok = bool(delta_neg > 0 and abs(delta_w_neg) <= MAX_WEIRD_TO_TWIST_RATIO * delta_neg)
        subverted_lp_boost_ok = bool(
            delta_sub_pos > 0 and st["subverted_lp_pos_shift"]["p_two_sided"] <= 0.05
        )
        paired_sel_ok = bool(
            st["twist_minus_weird"]["delta"] > 0 and st["twist_minus_weird"]["p_two_sided"] <= 0.05
        )
        gate2_selectivity = bool(
            ratio_ok and paired_sel_ok
            and weird_pos_ratio_ok and weird_neg_ratio_ok
            and subverted_lp_boost_ok
        )
        weird_to_twist_ratio = float(abs(delta_w) / delta_t) if delta_t > 0 else None
        weird_pos_to_twist_pos_ratio = float(abs(delta_w_pos) / delta_pos) if delta_pos > 0 else None
        weird_neg_to_twist_neg_ratio = float(abs(delta_w_neg) / delta_neg) if delta_neg > 0 else None

        # Gates 3, 4, 5: Paired comparisons vs controls (with signed & |delta| control reporting) + fluency.
        vs_controls: dict[str, Any] = {}
        for ctrl in STAGE2_CONTROL_ARMS:
            ctrl_st = arm_deltas[ctrl]["twist"]
            adv = _paired_summary(st["d_twist"] - arm_deltas[ctrl]["d_twist"], rng=rng, signs=signs, draws=draws)
            adv["control_twist_delta"] = ctrl_st["delta"]
            adv["control_twist_abs_delta"] = ctrl_st["abs_delta"]
            adv["passed"] = bool(adv["delta"] > 0 and adv["p_two_sided"] <= 0.05)
            vs_controls[ctrl] = adv

        gate3_surprisal = vs_controls["surprisal_ctrl"]["passed"]
        gate4_random = vs_controls["random_ctrl"]["passed"]
        gate5_passthrough = vs_controls["pass_through"]["passed"]
        gate5_fluency = st["fluency"]["fluency_pass"]
        gate5_combined = bool(gate5_passthrough and gate5_fluency)

        gates = dict(
            hook_integrity_pass=bool(hook_ok),
            bidirectional_twist_pass=gate1_bidir,
            both_half_steps_sig=both_half_steps_sig,
            plot_vs_weird_selectivity_pass=gate2_selectivity,
            weird_to_twist_ratio_pass=ratio_ok,
            weird_pos_selectivity_pass=weird_pos_ratio_ok,
            weird_neg_selectivity_pass=weird_neg_ratio_ok,
            subverted_lp_boost_pass=subverted_lp_boost_ok,
            paired_twist_gt_weird_pass=paired_sel_ok,
            beats_surprisal_ctrl_pass=gate3_surprisal,
            beats_random_ctrl_pass=gate4_random,
            beats_passthrough_pass=gate5_passthrough,
            fluency_pass=gate5_fluency,
            beats_passthrough_and_fluent_pass=gate5_combined,
        )
        g4_pass = bool(
            hook_ok and gate1_bidir and gate2_selectivity
            and gate3_surprisal and gate4_random and gate5_combined
        )
        arms_report[arm] = dict(
            is_treatment=arm in STAGE2_TREATMENT_ARMS,
            n_setups=n,
            twist=st["twist"],
            weird=st["weird"],
            pos_half_step=st["pos_half_step"],
            neg_half_step=st["neg_half_step"],
            weird_pos_half_step=st["weird_pos_half_step"],
            weird_neg_half_step=st["weird_neg_half_step"],
            subverted_lp_pos_shift=st["subverted_lp_pos_shift"],
            expected_lp_neg_shift=st["expected_lp_neg_shift"],
            twist_minus_weird=st["twist_minus_weird"],
            weird_to_twist_ratio=weird_to_twist_ratio,
            weird_pos_to_twist_pos_ratio=weird_pos_to_twist_pos_ratio,
            weird_neg_to_twist_neg_ratio=weird_neg_to_twist_neg_ratio,
            fluency=st["fluency"],
            vs_controls=vs_controls,
            gates=gates,
            g4_twist_dial_pass=g4_pass,
        )
    return arms_report


def score_stage2_twist_dial(
    sealed_mean_lp: dict[str, np.ndarray],
    *,
    sealed_sum_lp: dict[str, np.ndarray] | None = None,
    setups: list[dict[str, Any]] | None = None,
    calibration_ok: bool | None = None,
    no_patch_s2_end: np.ndarray | None = None,
    seed: int = 42,
    draws: int = DRAWS,
    max_fluency_drop: float = MAX_FLUENCY_DROP_NATS,
    zero_hook_tol: float = ZERO_HOOK_MAX_ABS_DIFF,
) -> dict[str, Any]:
    """Score all mandatory Stage 2 arms on the 16 sealed creative-steering setups."""
    required = ["no_patch_s2", "zero_hook"]
    for arm in STAGE2_STEERED_ARMS:
        required.extend((f"{arm}_pos", f"{arm}_neg"))
    missing = [k for k in required if k not in sealed_mean_lp]
    if missing:
        raise ValueError(f"Missing required Stage 2 sealed arrays: {missing}")

    base = np.asarray(sealed_mean_lp["no_patch_s2"], dtype=float)
    n = len(base)
    if n < 2 or base.ndim != 2 or base.shape[1] != 3:
        raise ValueError(f"Expected [N>=2, 3] sealed mean_lp arrays; got {base.shape}")
    lp_map = {k: _check_array(sealed_mean_lp[k], (n, 3), k) for k in required}

    hook = stage2_hook_integrity(lp_map["no_patch_s2"], lp_map["zero_hook"], max_abs_diff=zero_hook_tol)
    end_drift = (
        stage2_hook_integrity(
            lp_map["no_patch_s2"], _check_array(no_patch_s2_end, (n, 3), "no_patch_s2_end"),
            max_abs_diff=zero_hook_tol,
        )
        if no_patch_s2_end is not None else None
    )
    hook_ok = bool(hook["pass_integrity"] and (True if end_drift is None else end_drift["pass_integrity"]))
    all_idx = np.arange(n, dtype=int)
    arms = _score_twist_dial_subset(
        lp_map, all_idx, hook_ok=hook_ok, seed=seed, draws=draws,
        max_fluency_drop=max_fluency_drop,
    )

    subgroups: dict[str, Any] = {}
    if setups is not None:
        if len(setups) != n:
            raise ValueError(f"Expected {n} sealed setup metadata entries; got {len(setups)}")
        for kind in ("noncompetitive", "competitive"):
            idx = np.array([i for i, r in enumerate(setups) if r.get("kind") == kind], dtype=int)
            if len(idx) >= 2:
                subgroups[kind] = _score_twist_dial_subset(
                    lp_map, idx, hook_ok=hook_ok, seed=seed, draws=draws,
                    max_fluency_drop=max_fluency_drop,
                )
        for genre in ("dry_ledger", "underdog_fable"):
            idx = np.array([i for i, r in enumerate(setups) if r.get("genre") == genre], dtype=int)
            if len(idx) >= 2:
                subgroups[genre] = _score_twist_dial_subset(
                    lp_map, idx, hook_ok=hook_ok, seed=seed, draws=draws,
                    max_fluency_drop=max_fluency_drop,
                )

    sum_lp_sensitivity = None
    if sealed_sum_lp is not None:
        sum_map = {k: _check_array(sealed_sum_lp[k], (n, 3), f"sum_lp[{k}]") for k in required}
        # Scale fluency drop ceiling by ~20 continuation tokens only as a descriptive check;
        # primary Gate G4 uses mean_lp (length-normalized per token).
        sum_hook = stage2_hook_integrity(sum_map["no_patch_s2"], sum_map["zero_hook"], max_abs_diff=1e9)
        sum_arms = _score_twist_dial_subset(
            sum_map, all_idx, hook_ok=hook_ok, seed=seed, draws=draws,
            max_fluency_drop=1e9,
        )
        sum_lp_sensitivity = dict(
            zero_hook_max_abs_sum_lp_diff=sum_hook["max_abs_diff"],
            zero_hook_rank_flips=sum_hook["rank_flips"],
            arms={
                arm: dict(
                    twist=row["twist"],
                    weird=row["weird"],
                    weird_to_twist_ratio=row["weird_to_twist_ratio"],
                    bidirectional_twist_pass=row["gates"]["bidirectional_twist_pass"],
                    plot_vs_weird_selectivity_pass=row["gates"]["plot_vs_weird_selectivity_pass"],
                    beats_surprisal_ctrl_pass=row["gates"]["beats_surprisal_ctrl_pass"],
                    beats_random_ctrl_pass=row["gates"]["beats_random_ctrl_pass"],
                    beats_passthrough_pass=row["gates"]["beats_passthrough_pass"],
                )
                for arm, row in sum_arms.items()
            },
        )

    primary = arms["subversion_s1"]
    verdict = dict(
        g4_hook_integrity_pass=hook_ok,
        zero_hook_pass=hook["pass_integrity"],
        end_of_run_drift_pass=None if end_drift is None else end_drift["pass_integrity"],
        calibration_ok=calibration_ok,
        g4_twist_dial_pass=primary["g4_twist_dial_pass"],
        g4_orth_surprisal_pass=arms["subversion_orth_surprisal"]["g4_twist_dial_pass"],
        g4_parity_underdog_pass=arms["parity_underdog"]["g4_twist_dial_pass"],
        primary_gates=primary["gates"],
    )
    return dict(
        verdict=verdict,
        zero_hook=hook,
        zero_hook_noise_floor=dict(
            max_abs_diff=hook["max_abs_diff"],
            mean_abs_diff=hook["mean_abs_diff"],
            rms_diff=hook["rms_diff"],
        ),
        end_of_run_drift=end_drift,
        arms=arms,
        subgroups=subgroups,
        sum_lp_sensitivity=sum_lp_sensitivity,
        max_fluency_drop_nats=float(max_fluency_drop),
        max_weird_to_twist_ratio=MAX_WEIRD_TO_TWIST_RATIO,
        seed=int(seed),
        draws=int(draws),
    )
