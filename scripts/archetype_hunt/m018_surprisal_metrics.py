"""Offline M018 statistical engine: Prediction-Error Exhaust & Fable Attenuation Diagnostic.

Pure NumPy/SciPy scoring with zero network, torch, or nnsight dependencies.
Implements three Move-0 diagnostic analyses on pinned M012 (underdog_2x2_v1) and
M016 Section 3 (subversion_2x2_v1 Rocky 2x2x2) batteries:
  - Analysis A: Prediction-Error Exhaust via strictly discovery-fitted two-way
    (story + cell) demeaned OLS surprisal partialing, deterministic story-level
    cluster bootstrap 95% CIs, and 5-state exhaust verdict on both M012 Underdog
    and M016 Rocky (story_last & s3_last).
  - Analysis B: Signed Genre-Prior Shift vs. Generic Flattening on M016 Rocky
    sequence log-probs and post-prefix next-token entropy, requiring reliable
    sign crossing (ledger < 0 AND fable > 0 AND delta > 0) for crossed_signed_prior,
    plus residual cell decomposition at L_star.
  - Analysis C: Name-Invariant Status-Cue Strength Control (s2_last & story_last)
    with story-level bootstrap 95% CI on fable/ledger ratio and calibrated
    status_cue_verdict.

All layer selections (Layer 0 excluded), probe directions, and primary two-way
surprisal slopes are fit strictly on discovery groups; sealed significance uses
exact paired sign-flip p-values over sealed quadruplets/octuplets.
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from scripts.archetype_hunt.betrayer_metrics import DRAWS, auroc
from scripts.archetype_hunt.subversion_metrics import (
    S3_CELLS as ROCKY_CELLS,
    UNDERDOG_CELLS,
    _check_array,
    _check_layers,
    _fit_discovery_probe,
    _split_rows,
    _two_sided_mc,
    _unit,
    _vector_record,
    s3_auroc,
    s3_contrast,
    underdog_contrast,
)

_EPS = np.finfo(float).eps

EXACT_SIGN_FLIP_MAX_N = 26
DEFAULT_N_BOOT = 2000
READOUTS_EXHAUST = ("story_last", "s3_last")
READOUTS_STATUS = ("s2_last", "story_last")
UNDERDOG_SURPRISAL_METRICS = ("s3_full_nll", "s3_diff_nll")
ROCKY_SURPRISAL_METRICS = ("s3_post_prefix_nll", "s3_full_nll", "s3_diff_nll")

# M012 cell index groups in UNDERDOG_CELLS = (UW, FW, UL, FL) order.
_UD_UPSET_COLS = (0, 3)
_UD_EXPECTED_COLS = (1, 2)

# M016 Section 3 cell index groups in ROCKY_CELLS order.
_ROCKY_LEDGER_COLS = (0, 1, 2, 3)
_ROCKY_FABLE_COLS = (4, 5, 6, 7)


# ---------------------------------------------------------------------------
# Exact paired sign-flip test (direct for n <= 10, meet-in-the-middle for n <= 26)
# ---------------------------------------------------------------------------

def _all_signed_sums(values: np.ndarray) -> np.ndarray:
    """Return all 2^m signed sums for a 1D array of length m."""
    m = len(values)
    if m == 0:
        return np.zeros(1, dtype=np.float64)
    sums = np.zeros(1, dtype=np.float64)
    for v in values:
        sums = np.concatenate((sums - v, sums + v))
    return sums


def exact_sign_flip_test(
    delta: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Two-sided paired sign-flip p-value (exact 2^n for n <= 26, MC otherwise).

    Uses direct enumeration for n <= 10 and exact meet-in-the-middle binary search
    for 10 < n <= 26 (e.g., n = 16 -> 65,536; n = 24 -> 16,777,216 in < 1 ms).
    Tie tolerance is anchored to max(1e-12, 1e-12 * sum(|delta|)) so near-zero
    floating-point cancellation ties yield exact p = 1.0.
    """
    arr = np.asarray(delta, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Sign-flip test requires at least 2 finite values; got shape {arr.shape}")
    observed = float(arr.mean())
    obs_sum = abs(float(arr.sum()))
    tol = max(1e-12, 1e-12 * float(np.sum(np.abs(arr))))

    if n <= 10:
        all_signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        null_sums = all_signs @ arr
        if obs_sum <= tol:
            p_val = 1.0
        else:
            tail = np.abs(null_sums) >= (obs_sum - tol)
            p_val = float(int(tail.sum()) / len(null_sums))
        null_means = null_sums / n
        return dict(
            p_two_sided=p_val,
            null_mean=float(null_means.mean()),
            null_sd=float(null_means.std(ddof=0)),
            draws=int(len(null_sums)),
            exact=True,
        )
    if n <= EXACT_SIGN_FLIP_MAX_N:
        total_draws = 1 << n
        null_sd = float(np.sqrt(np.sum(arr * arr)) / n)
        if obs_sum <= tol:
            p_val = 1.0
        else:
            mid = n // 2
            left = np.sort(_all_signed_sums(arr[:mid]))
            right = _all_signed_sums(arr[mid:])
            hi_cut = (obs_sum - tol) - right
            lo_cut = (-obs_sum + tol) - right
            n_hi = int(np.sum(len(left) - np.searchsorted(left, hi_cut, side="left")))
            n_lo = int(np.sum(np.searchsorted(left, lo_cut, side="right")))
            p_val = float((n_hi + n_lo) / total_draws)
        return dict(
            p_two_sided=p_val,
            null_mean=0.0,
            null_sd=null_sd,
            draws=int(total_draws),
            exact=True,
        )
    if rng is None:
        rng = np.random.default_rng(42)
    signs = rng.choice((-1.0, 1.0), size=(n, draws))
    null_means = (arr @ signs) / n
    if obs_sum <= tol:
        p_val = 1.0
    else:
        p_val = _two_sided_mc(null_means, observed)
    return dict(
        p_two_sided=p_val,
        null_mean=float(null_means.mean()),
        null_sd=float(null_means.std(ddof=1)) if len(null_means) > 1 else 0.0,
        draws=int(draws),
        exact=False,
    )


def paired_group_summary(
    delta: np.ndarray,
    *,
    auroc_val: float | None = None,
    rng: np.random.Generator | None = None,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Summarize a per-group paired contrast with mean, paired Cohen's d, and exact sign-flip p."""
    arr = np.asarray(delta, dtype=np.float64).reshape(-1)
    flip = exact_sign_flip_test(arr, rng=rng, draws=draws)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    paired_d = float(arr.mean() / sd) if sd > _EPS else (0.0 if abs(float(arr.mean())) <= _EPS else None)
    out: dict[str, Any] = dict(
        n_groups=int(len(arr)),
        delta=float(arr.mean()),
        sd=sd,
        paired_d=paired_d,
        p_two_sided=flip["p_two_sided"],
        sign_flip=flip,
    )
    if auroc_val is not None:
        out["auroc"] = float(auroc_val)
    return out


# ---------------------------------------------------------------------------
# Dataset contrast helpers, two-way (story + cell) OLS & cluster bootstrap
# ---------------------------------------------------------------------------

def _dataset_contrast_and_auroc(dataset: str):
    if dataset == "underdog_all":
        def contrast_fn(x: np.ndarray) -> np.ndarray:
            return underdog_contrast(x, "parity")

        def auroc_fn(scores: np.ndarray) -> float:
            return float(auroc(scores[:, _UD_UPSET_COLS].ravel(), scores[:, _UD_EXPECTED_COLS].ravel()))

        return contrast_fn, auroc_fn
    if dataset == "rocky_s3":
        def contrast_fn(x: np.ndarray) -> np.ndarray:
            return s3_contrast(x, "diegetic_upset")

        def auroc_fn(scores: np.ndarray) -> float:
            return float(s3_auroc(scores, "diegetic_upset"))

        return contrast_fn, auroc_fn
    raise ValueError(f"Unknown M018 dataset: {dataset!r}")


def two_way_ols(y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    """Fit OLS slope and partial correlation of y on s using exact two-way demeaning.

    Removes BOTH story intercepts (row means) AND cell means (column means):
        x_tw = x - story_mean(x) - cell_mean(x) + grand_mean(x)

    For balanced 2x2 and 2x2x2 designs, this is exact two-way fixed effects:
    neither between-cell parity contrasts nor shared story-level factors can bias beta.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    if y_arr.ndim != 2 or y_arr.shape != s_arr.shape or y_arr.shape[0] < 2 or y_arr.shape[1] < 2:
        raise ValueError(
            f"two_way_ols expects matching 2D arrays with N>=2, C>=2; got {y_arr.shape} vs {s_arr.shape}"
        )
    if not np.isfinite(y_arr).all() or not np.isfinite(s_arr).all():
        raise ValueError("two_way_ols received nonfinite values")
    y_tw = y_arr - y_arr.mean(axis=1, keepdims=True) - y_arr.mean(axis=0, keepdims=True) + float(y_arr.mean())
    s_tw = s_arr - s_arr.mean(axis=1, keepdims=True) - s_arr.mean(axis=0, keepdims=True) + float(s_arr.mean())
    ss_s = float(np.sum(s_tw * s_tw))
    ss_y = float(np.sum(y_tw * y_tw))
    cov_ys = float(np.sum(y_tw * s_tw))
    beta = cov_ys / ss_s if ss_s > 1e-18 else 0.0
    r_within = cov_ys / float(np.sqrt(ss_y * ss_s)) if (ss_s > 1e-18 and ss_y > 1e-18) else 0.0
    r_within = float(np.clip(r_within, -1.0, 1.0))
    return dict(
        beta=float(beta),
        r_within=r_within,
        ss_s=ss_s,
        ss_y=ss_y,
        n_obs=int(y_arr.size),
        n_stories=int(y_arr.shape[0]),
        n_cells=int(y_arr.shape[1]),
        demeaning="two_way_story_and_cell",
    )


# Backwards-compatible alias referencing the two-way fixed-effects estimator.
within_cell_ols = two_way_ols


def _cluster_bootstrap_exhaust(
    *,
    y_disc: np.ndarray,
    s_disc: np.ndarray,
    raw_delta_seal: np.ndarray,
    surp_delta_seal: np.ndarray,
    delta_raw: float,
    rng: np.random.Generator,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Deterministic story-level cluster bootstrap (joint discovery + sealed stories) for 95% CIs."""
    n_disc = y_disc.shape[0]
    n_seal = len(raw_delta_seal)
    idx_d = rng.integers(0, n_disc, size=(n_boot, n_disc))
    idx_s = rng.integers(0, n_seal, size=(n_boot, n_seal))

    yd_b = y_disc[idx_d]  # [n_boot, n_disc, C]
    sd_b = s_disc[idx_d]
    yd_tw = (
        yd_b
        - yd_b.mean(axis=2, keepdims=True)
        - yd_b.mean(axis=1, keepdims=True)
        + yd_b.mean(axis=(1, 2), keepdims=True)
    )
    sd_tw = (
        sd_b
        - sd_b.mean(axis=2, keepdims=True)
        - sd_b.mean(axis=1, keepdims=True)
        + sd_b.mean(axis=(1, 2), keepdims=True)
    )
    ss_s_b = np.sum(sd_tw * sd_tw, axis=(1, 2))
    cov_b = np.sum(yd_tw * sd_tw, axis=(1, 2))
    beta_b = np.divide(cov_b, ss_s_b, out=np.zeros(n_boot, dtype=np.float64), where=ss_s_b > 1e-18)

    delta_raw_b = raw_delta_seal[idx_s].mean(axis=1)
    delta_surp_b = surp_delta_seal[idx_s].mean(axis=1)
    delta_resid_b = delta_raw_b - beta_b * delta_surp_b

    beta_lo, beta_hi = np.percentile(beta_b, (2.5, 97.5))
    resid_lo, resid_hi = np.percentile(delta_resid_b, (2.5, 97.5))

    atten_lo: float | None = None
    atten_hi: float | None = None
    valid_atten_draws = 0
    if delta_raw > 0.0:
        valid_mask = delta_raw_b > 1e-12
        valid_atten_draws = int(valid_mask.sum())
        if valid_atten_draws >= max(20, int(0.5 * n_boot)):
            atten_b = 1.0 - (delta_resid_b[valid_mask] / delta_raw_b[valid_mask])
            lo_a, hi_a = np.percentile(atten_b, (2.5, 97.5))
            atten_lo, atten_hi = float(lo_a), float(hi_a)

    return dict(
        n_boot=int(n_boot),
        beta_disc_ci_low=float(beta_lo),
        beta_disc_ci_high=float(beta_hi),
        delta_resid_ci_low=float(resid_lo),
        delta_resid_ci_high=float(resid_hi),
        attenuation_ci_low=atten_lo,
        attenuation_ci_high=atten_hi,
        valid_attenuation_draws=valid_atten_draws,
    )


def classify_exhaust_verdict(
    *,
    delta_raw: float,
    p_raw: float,
    delta_resid: float,
    p_resid: float,
    attenuation_frac: float | None,
    attenuation_ci_low: float | None = None,
    attenuation_ci_high: float | None = None,
) -> str:
    """Classify Move-0 Analysis A prediction-error exhaust into 5 mutually exclusive states.

    States:
      - 'no_raw_parity': raw parity fails (delta_raw <= 0 or p_raw > 0.05).
      - 'overcorrected_or_reversed': raw parity passes, delta_resid < 0, AND bootstrap
        95% CI confirms reversal beyond 100% attenuation (attenuation_ci_low > 1.0).
      - 'predominantly_surprisal_exhaust': raw parity passes, 0.50 <= attenuation_frac <= 1.25,
        not significantly reversed below zero, and bootstrap CI confirms substantial
        positive attenuation (attenuation_ci_low >= 0.25).
      - 'survives_surprisal_control': raw parity passes, delta_resid > 0, p_resid <= 0.05,
        attenuation_frac < 0.50, and bootstrap upper bound attenuation_ci_high < 0.75.
      - 'inconclusive': raw parity passes, but residualized evidence or CI is ambiguous
        (including unconfirmed overcorrection/reversal where attenuation_ci_low <= 1.0).
    """
    if not (delta_raw > 0.0 and p_raw <= 0.05):
        return "no_raw_parity"
    if (delta_resid < 0.0
            and attenuation_ci_low is not None
            and attenuation_ci_low > 1.0):
        return "overcorrected_or_reversed"
    if (attenuation_frac is None
            or attenuation_frac > 1.25
            or (delta_resid < 0.0 and p_resid <= 0.05)):
        return "inconclusive"
    if (0.50 <= attenuation_frac <= 1.25
            and attenuation_ci_low is not None
            and attenuation_ci_low >= 0.25):
        return "predominantly_surprisal_exhaust"
    if (delta_resid > 0.0
            and p_resid <= 0.05
            and attenuation_frac < 0.50
            and attenuation_ci_high is not None
            and attenuation_ci_high < 0.75):
        return "survives_surprisal_control"
    return "inconclusive"


def _evaluate_exhaust_at_layer(
    *,
    y_disc: np.ndarray,
    y_seal: np.ndarray,
    disc_surp_map: dict[str, np.ndarray],
    seal_surp_map: dict[str, np.ndarray],
    contrast_fn,
    auroc_fn,
    rng: np.random.Generator,
    draws: int,
    n_boot: int,
) -> dict[str, Any]:
    """Compute raw parity, surprisal contrast, and two-way residualized parity + bootstrap CIs."""
    raw_delta_vec = contrast_fn(y_seal)
    raw_stats = paired_group_summary(raw_delta_vec, auroc_val=auroc_fn(y_seal), rng=rng, draws=draws)
    delta_raw = raw_stats["delta"]
    p_raw = raw_stats["p_two_sided"]

    by_surprisal: dict[str, Any] = {}
    for metric_name, s_disc in disc_surp_map.items():
        s_seal = seal_surp_map[metric_name]
        surp_delta_vec = contrast_fn(s_seal)
        surp_stats = paired_group_summary(surp_delta_vec, auroc_val=auroc_fn(s_seal), rng=rng, draws=draws)

        ols_disc = two_way_ols(y_disc, s_disc)
        ols_seal = two_way_ols(y_seal, s_seal)
        beta_disc = ols_disc["beta"]
        beta_seal = ols_seal["beta"]

        # Primary (strictly leakage-free): subtract discovery two-way slope * sealed surprisal.
        y_resid_disc = y_seal - beta_disc * s_seal
        resid_disc_stats = paired_group_summary(
            contrast_fn(y_resid_disc), auroc_val=auroc_fn(y_resid_disc), rng=rng, draws=draws,
        )
        # Exploratory upper bound: subtract sealed two-way slope * sealed surprisal.
        y_resid_seal = y_seal - beta_seal * s_seal
        resid_seal_stats = paired_group_summary(
            contrast_fn(y_resid_seal), auroc_val=auroc_fn(y_resid_seal), rng=rng, draws=draws,
        )

        boot = _cluster_bootstrap_exhaust(
            y_disc=y_disc,
            s_disc=s_disc,
            raw_delta_seal=raw_delta_vec,
            surp_delta_seal=surp_delta_vec,
            delta_raw=delta_raw,
            rng=rng,
            n_boot=n_boot,
        )

        if delta_raw > 0.0:
            atten_disc = float(1.0 - (resid_disc_stats["delta"] / delta_raw))
            atten_seal = float(1.0 - (resid_seal_stats["delta"] / delta_raw))
            atten_valid = True
        else:
            atten_disc = None
            atten_seal = None
            atten_valid = False

        verdict_disc = classify_exhaust_verdict(
            delta_raw=delta_raw,
            p_raw=p_raw,
            delta_resid=resid_disc_stats["delta"],
            p_resid=resid_disc_stats["p_two_sided"],
            attenuation_frac=atten_disc,
            attenuation_ci_low=boot["attenuation_ci_low"],
            attenuation_ci_high=boot["attenuation_ci_high"],
        )
        # Exploratory sealed-slope verdict uses the same bootstrap width heuristic around atten_seal.
        boot_seal = _cluster_bootstrap_exhaust(
            y_disc=y_seal,
            s_disc=s_seal,
            raw_delta_seal=raw_delta_vec,
            surp_delta_seal=surp_delta_vec,
            delta_raw=delta_raw,
            rng=rng,
            n_boot=n_boot,
        )
        verdict_seal = classify_exhaust_verdict(
            delta_raw=delta_raw,
            p_raw=p_raw,
            delta_resid=resid_seal_stats["delta"],
            p_resid=resid_seal_stats["p_two_sided"],
            attenuation_frac=atten_seal,
            attenuation_ci_low=boot_seal["attenuation_ci_low"],
            attenuation_ci_high=boot_seal["attenuation_ci_high"],
        )

        by_surprisal[metric_name] = dict(
            demeaning="two_way_story_and_cell",
            surprisal_contrast=surp_stats,
            beta_disc=beta_disc,
            beta_disc_ci_low=boot["beta_disc_ci_low"],
            beta_disc_ci_high=boot["beta_disc_ci_high"],
            r_within_disc=ols_disc["r_within"],
            beta_seal_exploratory=beta_seal,
            r_within_seal_exploratory=ols_seal["r_within"],
            bootstrap=boot,
            residualized_disc_beta=dict(
                **resid_disc_stats,
                delta_resid_ci_low=boot["delta_resid_ci_low"],
                delta_resid_ci_high=boot["delta_resid_ci_high"],
                attenuation_frac=atten_disc,
                attenuation_ci_low=boot["attenuation_ci_low"],
                attenuation_ci_high=boot["attenuation_ci_high"],
                attenuation_valid=atten_valid,
                exhaust_verdict=verdict_disc,
            ),
            residualized_seal_beta_exploratory=dict(
                **resid_seal_stats,
                delta_resid_ci_low=boot_seal["delta_resid_ci_low"],
                delta_resid_ci_high=boot_seal["delta_resid_ci_high"],
                attenuation_frac=atten_seal,
                attenuation_ci_low=boot_seal["attenuation_ci_low"],
                attenuation_ci_high=boot_seal["attenuation_ci_high"],
                attenuation_valid=atten_valid,
                exhaust_verdict=verdict_seal,
            ),
            attenuation_frac=atten_disc,
            attenuation_ci_low=boot["attenuation_ci_low"],
            attenuation_ci_high=boot["attenuation_ci_high"],
            attenuation_valid=atten_valid,
            exhaust_verdict=verdict_disc,
        )

    return dict(
        raw_parity=raw_stats,
        by_surprisal=by_surprisal,
    )


# ---------------------------------------------------------------------------
# Analysis A: Prediction-Error Exhaust (M012 Underdog + M016 Rocky)
# ---------------------------------------------------------------------------

def analyze_prediction_error_exhaust(
    *,
    dataset: str,
    disc_states: np.ndarray,
    seal_states: np.ndarray,
    disc_domains: np.ndarray,
    layers: list[int],
    disc_surprisals: dict[str, np.ndarray],
    seal_surprisals: dict[str, np.ndarray],
    ridge: bool = True,
    seed: int = 42,
    draws: int = DRAWS,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Move-0 Analysis A on one dataset and one readout span."""
    layers = _check_layers(layers)
    n_cells = 4 if dataset == "underdog_all" else (8 if dataset == "rocky_s3" else 0)
    if n_cells == 0:
        raise ValueError(f"Unsupported dataset {dataset!r}")
    disc = np.asarray(disc_states, dtype=np.float64)
    seal = np.asarray(seal_states, dtype=np.float64)
    domains = np.asarray(disc_domains)
    if (disc.ndim != 4 or seal.ndim != 4 or disc.shape[1:3] != (n_cells, len(layers))
            or seal.shape[1:] != disc.shape[1:] or disc.shape[0] != len(domains)
            or disc.shape[0] < 2 or seal.shape[0] < 2
            or not np.isfinite(disc).all() or not np.isfinite(seal).all()):
        raise ValueError(f"Invalid {dataset} residual shapes: disc={disc.shape}, seal={seal.shape}")
    if not disc_surprisals or set(disc_surprisals.keys()) != set(seal_surprisals.keys()):
        raise ValueError("Discovery and sealed surprisal dicts must be nonempty with matching keys")
    disc_surp = {
        k: _check_array(v, (disc.shape[0], n_cells), f"{dataset} disc {k}")
        for k, v in disc_surprisals.items()
    }
    seal_surp = {
        k: _check_array(v, (seal.shape[0], n_cells), f"{dataset} seal {k}")
        for k, v in seal_surprisals.items()
    }

    contrast_fn, auroc_fn = _dataset_contrast_and_auroc(dataset)
    disc_contrast = contrast_fn(disc)  # [N_disc, n_layers, d_model]
    fit = _fit_discovery_probe(disc_contrast, domains, layers, ridge=ridge)
    l_star = int(fit["peak_layer"])
    if l_star == 0:
        raise ValueError("L_star must exclude Layer 0")

    rng = np.random.default_rng(seed)
    cross_layer_profile: list[dict[str, Any]] = []
    layer0_floor = None
    peak_entry = None
    for j, layer in enumerate(layers):
        vec = _unit(fit["by_layer"][layer]["vector"])
        y_disc = disc[:, :, j, :] @ vec
        y_seal = seal[:, :, j, :] @ vec
        layer_eval = _evaluate_exhaust_at_layer(
            y_disc=y_disc,
            y_seal=y_seal,
            disc_surp_map=disc_surp,
            seal_surp_map=seal_surp,
            contrast_fn=contrast_fn,
            auroc_fn=auroc_fn,
            rng=rng,
            draws=draws,
            n_boot=n_boot,
        )
        entry = dict(
            layer=int(layer),
            C=fit["by_layer"][layer]["C"],
            discovery_lodo_d=float(fit["by_layer"][layer]["discovery_lodo_d"]),
            vector_meta=_vector_record(vec),
            **layer_eval,
        )
        if layer == 0:
            layer0_floor = entry
        else:
            cross_layer_profile.append(entry)
        if layer == l_star:
            peak_entry = entry

    assert peak_entry is not None and layer0_floor is not None
    primary_metric = next(iter(disc_surp.keys()))
    report = dict(
        dataset=dataset,
        demeaning="two_way_story_and_cell",
        n_boot=int(n_boot),
        n_discovery_groups=int(disc.shape[0]),
        n_sealed_groups=int(seal.shape[0]),
        L_star=l_star,
        peak_C=fit["peak_C"],
        peak_lodo_d=float(fit["peak_lodo_d"]),
        primary_surprisal_metric=primary_metric,
        peak=peak_entry,
        layer0_floor=layer0_floor,
        cross_layer_profile=cross_layer_profile,
    )
    bundle = dict(
        L_star=l_star,
        L_star_idx=layers.index(l_star),
        peak_vector=_unit(fit["peak_vector"]),
        by_layer_vectors={int(l): _unit(fit["by_layer"][l]["vector"]) for l in layers},
    )
    return report, bundle


# ---------------------------------------------------------------------------
# Analysis B: Signed Genre-Prior Shift vs. Generic Flattening on M016 Rocky
# ---------------------------------------------------------------------------

def classify_rocky_prior_regime(
    *,
    m_prosp_ledger_mean: float,
    p_ledger: float,
    m_prosp_fable_mean: float,
    p_fable: float,
    delta_m_prosp: float,
    p_delta_m_prosp: float,
    delta_nll_upset: float,
    delta_nll_expected: float,
) -> str:
    """Classify Rocky genre-prior behavior into 5 mutually exclusive regimes.

    States:
      - 'ledger_already_underdog_favoring': M_prosp(ledger) > 0 AND p_ledger <= 0.05
        (baseline reliably favors the underdog; near-zero ledgers fall through cleanly).
      - 'null_or_reversed': delta_M_prosp <= 0 or p_delta > 0.05.
      - 'crossed_signed_prior': M_prosp(ledger) < 0 (p <= 0.05) AND M_prosp(fable) > 0
        (p <= 0.05) AND delta_M_prosp > 0 (p <= 0.05).
      - 'ambiguous_subthreshold_shift_or_flattening': delta_M_prosp > 0 (p <= 0.05),
        delta_nll_upset < 0, delta_nll_expected > 0, without reliable sign crossing
        (algebraically indistinguishable from temperature flattening on a single odds tier).
      - 'one_sided_or_non_prior': delta_M_prosp > 0 (p <= 0.05), but NLL shifts are not
        opposing (same direction or delta_nll_expected <= 0 or delta_nll_upset >= 0).
    """
    if m_prosp_ledger_mean > 0.0 and p_ledger <= 0.05:
        return "ledger_already_underdog_favoring"
    if not (delta_m_prosp > 0.0 and p_delta_m_prosp <= 0.05):
        return "null_or_reversed"
    if (m_prosp_ledger_mean < 0.0 and p_ledger <= 0.05
            and m_prosp_fable_mean > 0.0 and p_fable <= 0.05):
        return "crossed_signed_prior"
    if delta_nll_upset < 0.0 and delta_nll_expected > 0.0:
        return "ambiguous_subthreshold_shift_or_flattening"
    return "one_sided_or_non_prior"


def _analyze_rocky_prior_subset(
    nll: np.ndarray,
    entropy: np.ndarray,
    *,
    full_nll: np.ndarray | None = None,
    diff_nll: np.ndarray | None = None,
    rng: np.random.Generator,
    draws: int,
) -> dict[str, Any]:
    """Evaluate exact sequence log-prob genre-prior shift and decomposition on a subset of octuplets."""
    n = nll.shape[0]
    nll_upset_led = 0.5 * (nll[:, 0] + nll[:, 3])
    nll_exp_led = 0.5 * (nll[:, 1] + nll[:, 2])
    m_prosp_led = nll_exp_led - nll_upset_led

    nll_upset_fab = 0.5 * (nll[:, 4] + nll[:, 7])
    nll_exp_fab = 0.5 * (nll[:, 5] + nll[:, 6])
    m_prosp_fab = nll_exp_fab - nll_upset_fab

    delta_m = m_prosp_fab - m_prosp_led
    delta_upset = nll_upset_fab - nll_upset_led
    delta_exp = nll_exp_fab - nll_exp_led

    ent_led = entropy[:, _ROCKY_LEDGER_COLS].mean(axis=1)
    ent_fab = entropy[:, _ROCKY_FABLE_COLS].mean(axis=1)
    delta_ent = ent_fab - ent_led

    pair_led = np.concatenate((nll[:, 1] - nll[:, 0], nll[:, 2] - nll[:, 3]))
    pair_fab = np.concatenate((nll[:, 5] - nll[:, 4], nll[:, 6] - nll[:, 7]))

    oct_crossed = (m_prosp_led < 0.0) & (m_prosp_fab > 0.0)
    pair_crossed = (pair_led < 0.0) & (pair_fab > 0.0)

    m_led_sum = paired_group_summary(m_prosp_led, rng=rng, draws=draws)
    m_fab_sum = paired_group_summary(m_prosp_fab, rng=rng, draws=draws)
    delta_m_sum = paired_group_summary(delta_m, rng=rng, draws=draws)
    delta_upset_sum = paired_group_summary(delta_upset, rng=rng, draws=draws)
    delta_exp_sum = paired_group_summary(delta_exp, rng=rng, draws=draws)
    delta_ent_sum = paired_group_summary(delta_ent, rng=rng, draws=draws)

    regime = classify_rocky_prior_regime(
        m_prosp_ledger_mean=m_led_sum["delta"],
        p_ledger=m_led_sum["p_two_sided"],
        m_prosp_fable_mean=m_fab_sum["delta"],
        p_fable=m_fab_sum["p_two_sided"],
        delta_m_prosp=delta_m_sum["delta"],
        p_delta_m_prosp=delta_m_sum["p_two_sided"],
        delta_nll_upset=delta_upset_sum["delta"],
        delta_nll_expected=delta_exp_sum["delta"],
    )

    out: dict[str, Any] = dict(
        n_octuplets=int(n),
        n_odds_pairs=int(2 * n),
        nll_cells=dict(
            dry_ledger_upset_mean=float(nll_upset_led.mean()),
            dry_ledger_expected_mean=float(nll_exp_led.mean()),
            underdog_fable_upset_mean=float(nll_upset_fab.mean()),
            underdog_fable_expected_mean=float(nll_exp_fab.mean()),
        ),
        entropy_cells=dict(
            dry_ledger_mean=float(ent_led.mean()),
            underdog_fable_mean=float(ent_fab.mean()),
        ),
        M_prosp_ledger=m_led_sum,
        M_prosp_fable=m_fab_sum,
        delta_M_prosp=delta_m_sum,
        delta_nll_upset=delta_upset_sum,
        delta_nll_expected=delta_exp_sum,
        delta_entropy=delta_ent_sum,
        crossing_gates=dict(
            ledger_reliably_negative=bool(m_led_sum["delta"] < 0.0 and m_led_sum["p_two_sided"] <= 0.05),
            fable_reliably_positive=bool(m_fab_sum["delta"] > 0.0 and m_fab_sum["p_two_sided"] <= 0.05),
            delta_reliably_positive=bool(delta_m_sum["delta"] > 0.0 and delta_m_sum["p_two_sided"] <= 0.05),
            p_ledger_neg=m_led_sum["p_two_sided"],
            p_fable_pos=m_fab_sum["p_two_sided"],
            p_delta=delta_m_sum["p_two_sided"],
        ),
        entropy_flattening_diagnostic=dict(
            delta_entropy=delta_ent_sum["delta"],
            p_delta_entropy=delta_ent_sum["p_two_sided"],
            entropy_increased_significantly=bool(
                delta_ent_sum["delta"] > 0.0 and delta_ent_sum["p_two_sided"] <= 0.05
            ),
            note=(
                "On a single odds tier without a reliable sign crossing, temperature flattening "
                "and subthreshold signed genre prior are algebraically indistinguishable; only "
                "crossed_signed_prior cleanly separates them."
            ),
        ),
        crossing_50_50=dict(
            octuplet_count=int(oct_crossed.sum()),
            octuplet_rate=float(oct_crossed.mean()),
            octuplet_ledger_negative_count=int(np.sum(m_prosp_led < 0.0)),
            octuplet_fable_positive_count=int(np.sum(m_prosp_fab > 0.0)),
            odds_pair_count=int(pair_crossed.sum()),
            odds_pair_rate=float(pair_crossed.mean()),
            odds_pair_ledger_negative_count=int(np.sum(pair_led < 0.0)),
            odds_pair_fable_positive_count=int(np.sum(pair_fab > 0.0)),
        ),
        rocky_prior_regime=regime,
    )
    if full_nll is not None:
        m_full_led = 0.5 * (full_nll[:, 1] + full_nll[:, 2]) - 0.5 * (full_nll[:, 0] + full_nll[:, 3])
        m_full_fab = 0.5 * (full_nll[:, 5] + full_nll[:, 6]) - 0.5 * (full_nll[:, 4] + full_nll[:, 7])
        out["full_nll_invariance_max_abs_diff"] = float(max(
            np.max(np.abs(m_full_led - m_prosp_led)),
            np.max(np.abs(m_full_fab - m_prosp_fab)),
        ))
    if diff_nll is not None:
        d_upset_led = 0.5 * (diff_nll[:, 0] + diff_nll[:, 3])
        d_exp_led = 0.5 * (diff_nll[:, 1] + diff_nll[:, 2])
        d_upset_fab = 0.5 * (diff_nll[:, 4] + diff_nll[:, 7])
        d_exp_fab = 0.5 * (diff_nll[:, 5] + diff_nll[:, 6])
        out["s3_diff_nll_companion"] = dict(
            M_prosp_ledger_mean=float((d_exp_led - d_upset_led).mean()),
            M_prosp_fable_mean=float((d_exp_fab - d_upset_fab).mean()),
            delta_M_prosp=paired_group_summary(
                (d_exp_fab - d_upset_fab) - (d_exp_led - d_upset_led), rng=rng, draws=draws,
            ),
            delta_nll_upset=paired_group_summary(d_upset_fab - d_upset_led, rng=rng, draws=draws),
            delta_nll_expected=paired_group_summary(d_exp_fab - d_exp_led, rng=rng, draws=draws),
        )
    return out


def residual_rocky_cell_decomposition(
    seal_states_at_lstar: np.ndarray,
    v_parity: np.ndarray,
    *,
    layer: int,
    seed: int = 42,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Decompose sealed Rocky v_parity projections across all 4 (genre, upset) cells."""
    s = np.asarray(seal_states_at_lstar, dtype=np.float64)
    u = _unit(v_parity)
    if s.ndim != 3 or s.shape[1] != 8 or s.shape[2] != len(u):
        raise ValueError(f"Expected [N_seal, 8, d_model] states; got {s.shape}")
    y = s @ u  # [N_seal, 8]
    led_up = 0.5 * (y[:, 0] + y[:, 3])
    led_ex = 0.5 * (y[:, 1] + y[:, 2])
    fab_up = 0.5 * (y[:, 4] + y[:, 7])
    fab_ex = 0.5 * (y[:, 5] + y[:, 6])
    led_sep = led_up - led_ex
    fab_sep = fab_up - fab_ex
    rng = np.random.default_rng(seed)
    led_mean = float(led_sep.mean())
    fab_mean = float(fab_sep.mean())
    return dict(
        layer=int(layer),
        cell_means=dict(
            dry_ledger_upset=float(led_up.mean()),
            dry_ledger_expected=float(led_ex.mean()),
            underdog_fable_upset=float(fab_up.mean()),
            underdog_fable_expected=float(fab_ex.mean()),
        ),
        fable_minus_ledger_upset=paired_group_summary(fab_up - led_up, rng=rng, draws=draws),
        fable_minus_ledger_expected=paired_group_summary(fab_ex - led_ex, rng=rng, draws=draws),
        upset_minus_expected_ledger=paired_group_summary(
            led_sep, auroc_val=s3_auroc(y, "diegetic_upset_in_ledger"), rng=rng, draws=draws,
        ),
        upset_minus_expected_fable=paired_group_summary(
            fab_sep, auroc_val=s3_auroc(y, "diegetic_upset_in_fable"), rng=rng, draws=draws,
        ),
        fable_minus_ledger_separation=paired_group_summary(fab_sep - led_sep, rng=rng, draws=draws),
        fable_to_ledger_sep_ratio=(float(fab_mean / led_mean) if abs(led_mean) > _EPS else None),
    )


def analyze_rocky_genre_prior(
    *,
    s3_post_prefix_nll: np.ndarray,
    s3_mean_entropy: np.ndarray,
    disc_mask: np.ndarray,
    s3_full_nll: np.ndarray | None = None,
    s3_diff_nll: np.ndarray | None = None,
    residual_decompositions: dict[str, dict[str, Any]] | None = None,
    seed: int = 42,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Run Move-0 Analysis B across sealed (primary), discovery, and all-16 (exploratory) splits."""
    mask = np.asarray(disc_mask, dtype=bool)
    n_total = len(mask)
    if n_total < 4 or not mask.any() or mask.all():
        raise ValueError("disc_mask must partition at least 4 octuplets into discovery and sealed")
    post = _check_array(s3_post_prefix_nll, (n_total, 8), "s3_post_prefix_nll")
    ent = _check_array(s3_mean_entropy, (n_total, 8), "s3_mean_entropy")
    full = None if s3_full_nll is None else _check_array(s3_full_nll, (n_total, 8), "s3_full_nll")
    diff = None if s3_diff_nll is None else _check_array(s3_diff_nll, (n_total, 8), "s3_diff_nll")

    rng = np.random.default_rng(seed)
    subsets = (
        ("sealed", ~mask),
        ("discovery", mask),
        ("all_exploratory", np.ones(n_total, dtype=bool)),
    )
    splits: dict[str, Any] = {}
    for split_name, sel in subsets:
        splits[split_name] = _analyze_rocky_prior_subset(
            post[sel],
            ent[sel],
            full_nll=None if full is None else full[sel],
            diff_nll=None if diff is None else diff[sel],
            rng=rng,
            draws=draws,
        )
    report: dict[str, Any] = dict(
        primary_split="sealed",
        rocky_prior_regime=splits["sealed"]["rocky_prior_regime"],
        splits=splits,
    )
    if residual_decompositions is not None:
        report["residual_upset_cell_decomposition"] = residual_decompositions
    return report


# ---------------------------------------------------------------------------
# Analysis C: Name-Invariant Status-Cue Strength Control (s2_last & story_last)
# ---------------------------------------------------------------------------

def rocky_first_named_is_underdog(rocky_rows: list[dict[str, Any]]) -> np.ndarray:
    """Verify s2 text directly and return [N_oct, 8] boolean array for first_named_is_underdog."""
    if not rocky_rows:
        raise ValueError("rocky_rows must be nonempty")
    labels = np.zeros((len(rocky_rows), 8), dtype=bool)
    for i, row in enumerate(rocky_rows):
        na, nb = row["name_a"], row["name_b"]
        low, high = row["standing_low"], row["standing_high"]
        expected_first = row["first_named"]
        if expected_first not in ("a", "b"):
            raise ValueError(f"{row['octuplet_id']}: unexpected first_named={expected_first!r}")
        odds_flag: dict[str, bool] = {}
        for odds in ("a_underdog", "a_favorite"):
            s2 = row["s2_" + odds]
            if na not in s2 or nb not in s2 or low not in s2 or high not in s2:
                raise ValueError(f"{row['octuplet_id']}/{odds}: missing name or standing cue in s2")
            first_in_text = "a" if s2.index(na) < s2.index(nb) else "b"
            if first_in_text != expected_first:
                raise ValueError(
                    f"{row['octuplet_id']}/{odds}: s2 first name {first_in_text!r} != metadata {expected_first!r}"
                )
            first_is_low_text = s2.index(low) < s2.index(high)
            first_is_low_meta = (odds == "a_underdog") if expected_first == "a" else (odds == "a_favorite")
            if first_is_low_text != first_is_low_meta:
                raise ValueError(
                    f"{row['octuplet_id']}/{odds}: s2 standing order contradicts odds/first_named"
                )
            odds_flag[odds] = first_is_low_text
        for c_idx, cell in enumerate(ROCKY_CELLS):
            _, odds, _ = cell.split("|")
            labels[i, c_idx] = odds_flag[odds]
    return labels


def _status_contrasts(x: np.ndarray, first_is_ud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute name-invariant status contrasts (first_named_is_underdog=True minus False)."""
    n = x.shape[0]
    tail = x.shape[2:]
    led = np.empty((n, *tail), dtype=np.float64)
    fab = np.empty((n, *tail), dtype=np.float64)
    for i in range(n):
        led_pos = np.flatnonzero(first_is_ud[i, :4])
        led_neg = np.flatnonzero(~first_is_ud[i, :4])
        fab_pos = 4 + np.flatnonzero(first_is_ud[i, 4:])
        fab_neg = 4 + np.flatnonzero(~first_is_ud[i, 4:])
        if len(led_pos) != 2 or len(led_neg) != 2 or len(fab_pos) != 2 or len(fab_neg) != 2:
            raise ValueError(f"Row {i}: expected balanced 2v2 status cells per genre")
        led[i] = x[i, led_pos].mean(axis=0) - x[i, led_neg].mean(axis=0)
        fab[i] = x[i, fab_pos].mean(axis=0) - x[i, fab_neg].mean(axis=0)
    return 0.5 * (led + fab), led, fab


def _status_auroc_by_genre(scores: np.ndarray, first_is_ud: np.ndarray) -> tuple[float, float]:
    led_pos = scores[:, :4][first_is_ud[:, :4]]
    led_neg = scores[:, :4][~first_is_ud[:, :4]]
    fab_pos = scores[:, 4:][first_is_ud[:, 4:]]
    fab_neg = scores[:, 4:][~first_is_ud[:, 4:]]
    return float(auroc(led_pos, led_neg)), float(auroc(fab_pos, fab_neg))


def _bootstrap_ratio_ci(
    led: np.ndarray,
    fab: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[float | None, float | None, int]:
    """Deterministic paired story-level bootstrap 95% CI on mean(fab) / mean(led)."""
    n = len(led)
    idx = rng.integers(0, n, size=(n_boot, n))
    led_b = led[idx].mean(axis=1)
    fab_b = fab[idx].mean(axis=1)
    valid = led_b > 1e-12
    n_valid = int(valid.sum())
    if float(led.mean()) <= _EPS or n_valid < max(20, int(0.5 * n_boot)):
        return None, None, n_valid
    ratios = fab_b[valid] / led_b[valid]
    lo, hi = np.percentile(ratios, (2.5, 97.5))
    return float(lo), float(hi), n_valid


def _eval_status_direction(
    seal_states_layer: np.ndarray,
    seal_first_is_ud: np.ndarray,
    direction: np.ndarray,
    *,
    layer: int,
    rng: np.random.Generator,
    draws: int,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    u = _unit(direction)
    y = seal_states_layer @ u  # [N_seal, 8]
    pooled, led, fab = _status_contrasts(y, seal_first_is_ud)
    auc_led, auc_fab = _status_auroc_by_genre(y, seal_first_is_ud)

    led_stats = paired_group_summary(led, auroc_val=auc_led, rng=rng, draws=draws)
    fab_stats = paired_group_summary(fab, auroc_val=auc_fab, rng=rng, draws=draws)
    pooled_stats = paired_group_summary(pooled, rng=rng, draws=draws)
    diff_stats = paired_group_summary(fab - led, rng=rng, draws=draws)

    delta_led = led_stats["delta"]
    delta_fab = fab_stats["delta"]
    ratio = float(delta_fab / delta_led) if delta_led > _EPS else None
    ratio_ci_low, ratio_ci_high, valid_ratio_draws = _bootstrap_ratio_ci(
        led, fab, rng=rng, n_boot=n_boot,
    )

    ledger_ok = bool(delta_led > 0.0 and led_stats["p_two_sided"] <= 0.05)
    fable_ok = bool(delta_fab > 0.0 and fab_stats["p_two_sided"] <= 0.05)

    if ledger_ok and delta_fab < delta_led and diff_stats["p_two_sided"] <= 0.05:
        verdict = "weaker_cue_detected"
    elif ledger_ok and fable_ok and ratio_ci_low is not None and ratio_ci_low >= 0.85:
        verdict = "parity_supported"
    else:
        verdict = "inconclusive_or_not_detected"

    weaker_not_detected = bool(ledger_ok and verdict != "weaker_cue_detected")

    return dict(
        layer=int(layer),
        vector_meta=_vector_record(u),
        pooled=pooled_stats,
        dry_ledger=led_stats,
        underdog_fable=fab_stats,
        fable_minus_ledger=diff_stats,
        fable_to_ledger_ratio=ratio,
        ratio_ci_low=ratio_ci_low,
        ratio_ci_high=ratio_ci_high,
        ratio_bootstrap_valid_draws=valid_ratio_draws,
        status_cue_verdict=verdict,
        weaker_status_cue_not_detected=weaker_not_detected,
    )


def analyze_status_cue_control(
    *,
    s2_last_states: np.ndarray,
    story_last_states: np.ndarray,
    disc_mask: np.ndarray,
    domains: np.ndarray,
    layers: list[int],
    first_is_ud: np.ndarray,
    ridge: bool = True,
    seed: int = 42,
    draws: int = DRAWS,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Run Move-0 Analysis C at s2_last (primary, pre-s3) and story_last."""
    layers = _check_layers(layers)
    mask = np.asarray(disc_mask, dtype=bool)
    dom = np.asarray(domains)
    n_total = len(mask)
    labels = np.asarray(first_is_ud, dtype=bool)
    if labels.shape != (n_total, 8):
        raise ValueError(f"Expected first_is_ud shape {(n_total, 8)}; got {labels.shape}")
    s2 = np.asarray(s2_last_states, dtype=np.float64)
    st = np.asarray(story_last_states, dtype=np.float64)
    if (s2.ndim != 4 or st.ndim != 4 or s2.shape[:3] != (n_total, 8, len(layers))
            or st.shape != s2.shape or not np.isfinite(s2).all() or not np.isfinite(st).all()):
        raise ValueError(f"Invalid Rocky status-control state shapes: s2={s2.shape}, story={st.shape}")

    rng = np.random.default_rng(seed)
    disc_labels = labels[mask]
    seal_labels = labels[~mask]
    disc_domains = dom[mask]

    def _run_readout(states: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        disc_c, _, _ = _status_contrasts(states[mask], disc_labels)
        fit = _fit_discovery_probe(disc_c, disc_domains, layers, ridge=ridge)
        l_status = int(fit["peak_layer"])
        if l_status == 0:
            raise ValueError("L_status must exclude Layer 0")
        seal_x = states[~mask]
        profile = []
        layer0 = None
        peak = None
        for j, layer in enumerate(layers):
            vec = _unit(fit["by_layer"][layer]["vector"])
            ev = _eval_status_direction(
                seal_x[:, :, j, :], seal_labels, vec,
                layer=layer, rng=rng, draws=draws, n_boot=n_boot,
            )
            ev["C"] = fit["by_layer"][layer]["C"]
            ev["discovery_lodo_d"] = float(fit["by_layer"][layer]["discovery_lodo_d"])
            if layer == 0:
                layer0 = ev
            else:
                profile.append(ev)
            if layer == l_status:
                peak = ev
        assert peak is not None and layer0 is not None
        rep = dict(
            L_status=l_status,
            peak_C=fit["peak_C"],
            peak_lodo_d=float(fit["peak_lodo_d"]),
            peak=peak,
            layer0_floor=layer0,
            cross_layer_profile=profile,
        )
        return rep, fit

    s2_rep, s2_fit = _run_readout(s2)
    story_rep, _ = _run_readout(st)

    l_s2 = int(s2_rep["L_status"])
    j_s2 = layers.index(l_s2)
    v_s2_peak = _unit(s2_fit["peak_vector"])
    s2_on_story = _eval_status_direction(
        st[~mask, :, j_s2, :], seal_labels, v_s2_peak,
        layer=l_s2, rng=rng, draws=draws, n_boot=n_boot,
    )

    return dict(
        primary_readout="s2_last",
        status_cue_verdict=s2_rep["peak"]["status_cue_verdict"],
        weaker_status_cue_not_detected=s2_rep["peak"]["weaker_status_cue_not_detected"],
        ratio_ci_low=s2_rep["peak"]["ratio_ci_low"],
        ratio_ci_high=s2_rep["peak"]["ratio_ci_high"],
        s2_last=s2_rep,
        story_last=story_rep,
        v_status_s2_on_story_last=s2_on_story,
    )


# ---------------------------------------------------------------------------
# Full M018 Move-0 Orchestrator
# ---------------------------------------------------------------------------

def analyze_m018(
    *,
    underdog_payload: dict[str, np.ndarray],
    rocky_payload: dict[str, np.ndarray],
    layers: list[int],
    ud_battery: dict[str, Any],
    sub_battery: dict[str, Any],
    ridge: bool = True,
    seed: int = 42,
    draws: int = DRAWS,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Run all three M018 Move-0 analyses from reshaped pass payloads."""
    layers = _check_layers(layers)
    ud_rows = ud_battery["level3_quadruplets"]
    rk_rows = sub_battery["diegetic_vs_genre_2x2x2"]
    ud_disc, ud_domains = _split_rows(ud_rows, "M012")
    rk_disc, rk_domains = _split_rows(rk_rows, "M016 Rocky")

    # ---- Analysis A: Prediction-Error Exhaust ----
    ud_surp_all = {k: np.asarray(underdog_payload[k], dtype=np.float64) for k in UNDERDOG_SURPRISAL_METRICS}
    rk_surp_all = {k: np.asarray(rocky_payload[k], dtype=np.float64) for k in ROCKY_SURPRISAL_METRICS}

    ud_exhaust: dict[str, Any] = {}
    for idx, span in enumerate(READOUTS_EXHAUST):
        states = np.asarray(underdog_payload["resid_" + span], dtype=np.float64)
        rep, _ = analyze_prediction_error_exhaust(
            dataset="underdog_all",
            disc_states=states[ud_disc],
            seal_states=states[~ud_disc],
            disc_domains=ud_domains[ud_disc],
            layers=layers,
            disc_surprisals={k: v[ud_disc] for k, v in ud_surp_all.items()},
            seal_surprisals={k: v[~ud_disc] for k, v in ud_surp_all.items()},
            ridge=ridge,
            seed=seed + 10 + idx,
            draws=draws,
            n_boot=n_boot,
        )
        ud_exhaust[span] = rep

    rk_exhaust: dict[str, Any] = {}
    rk_cell_decomps: dict[str, Any] = {}
    for idx, span in enumerate(READOUTS_EXHAUST):
        states = np.asarray(rocky_payload["resid_" + span], dtype=np.float64)
        rep, bundle = analyze_prediction_error_exhaust(
            dataset="rocky_s3",
            disc_states=states[rk_disc],
            seal_states=states[~rk_disc],
            disc_domains=rk_domains[rk_disc],
            layers=layers,
            disc_surprisals={k: v[rk_disc] for k, v in rk_surp_all.items()},
            seal_surprisals={k: v[~rk_disc] for k, v in rk_surp_all.items()},
            ridge=ridge,
            seed=seed + 20 + idx,
            draws=draws,
            n_boot=n_boot,
        )
        rk_exhaust[span] = rep
        rk_cell_decomps[span] = residual_rocky_cell_decomposition(
            states[~rk_disc, :, bundle["L_star_idx"], :],
            bundle["peak_vector"],
            layer=bundle["L_star"],
            seed=seed + 30 + idx,
            draws=draws,
        )

    analysis_a = dict(
        underdog_all=ud_exhaust,
        rocky_s3=rk_exhaust,
    )

    # ---- Analysis B: Signed Genre-Prior Shift vs. Generic Flattening ----
    analysis_b = analyze_rocky_genre_prior(
        s3_post_prefix_nll=rocky_payload["s3_post_prefix_nll"],
        s3_mean_entropy=rocky_payload["s3_mean_entropy"],
        disc_mask=rk_disc,
        s3_full_nll=rocky_payload["s3_full_nll"],
        s3_diff_nll=rocky_payload["s3_diff_nll"],
        residual_decompositions=rk_cell_decomps,
        seed=seed + 40,
        draws=draws,
    )

    # ---- Analysis C: Status-Cue Strength Control ----
    first_is_ud = rocky_first_named_is_underdog(rk_rows)
    analysis_c = analyze_status_cue_control(
        s2_last_states=rocky_payload["resid_s2_last"],
        story_last_states=rocky_payload["resid_story_last"],
        disc_mask=rk_disc,
        domains=rk_domains,
        layers=layers,
        first_is_ud=first_is_ud,
        ridge=ridge,
        seed=seed + 50,
        draws=draws,
        n_boot=n_boot,
    )

    # ---- Compact Top-Level Diagnostic Summary ----
    summary = dict(
        underdog_story_last_full_nll_verdict=ud_exhaust["story_last"]["peak"]["by_surprisal"]["s3_full_nll"]["exhaust_verdict"],
        underdog_story_last_diff_nll_verdict=ud_exhaust["story_last"]["peak"]["by_surprisal"]["s3_diff_nll"]["exhaust_verdict"],
        underdog_s3_last_full_nll_verdict=ud_exhaust["s3_last"]["peak"]["by_surprisal"]["s3_full_nll"]["exhaust_verdict"],
        underdog_s3_last_diff_nll_verdict=ud_exhaust["s3_last"]["peak"]["by_surprisal"]["s3_diff_nll"]["exhaust_verdict"],
        rocky_story_last_post_nll_verdict=rk_exhaust["story_last"]["peak"]["by_surprisal"]["s3_post_prefix_nll"]["exhaust_verdict"],
        rocky_s3_last_post_nll_verdict=rk_exhaust["s3_last"]["peak"]["by_surprisal"]["s3_post_prefix_nll"]["exhaust_verdict"],
        rocky_prior_regime=analysis_b["rocky_prior_regime"],
        status_cue_verdict=analysis_c["status_cue_verdict"],
        weaker_status_cue_not_detected=analysis_c["weaker_status_cue_not_detected"],
    )
    return dict(
        analysis_a_prediction_error_exhaust=analysis_a,
        analysis_b_rocky_genre_prior=analysis_b,
        analysis_c_status_cue_control=analysis_c,
        summary=summary,
    )
