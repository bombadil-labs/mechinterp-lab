"""Offline M023 statistical engine (Revision 3): 72B Role Retrieval — Distributed
`s1_history` Span Routing & Sparse Attention-Head Knockout Scanner.

Pure NumPy/SciPy scoring with zero network, torch, or nnsight dependencies.
Strict discovery/sealed isolation: no sealed data ever enters any discovery
selection, direction fit, head ranking, or dose calibration function.

Revision 3 (NDIF `SandboxModelActor` compatibility):
  - Replaces `.weight`-dependent DLA with exact zero-`.weight` pure-activation
    head & layer attribution (`z_last_decision_raw`, `z_s2_energy_raw`,
    `attn_vs_mlp_decision_share`, `attn_vs_mlp_energy_share`, and residual-stream
    conservation `resid_conserv_cos` / `resid_conserv_rel_err`).
  - Preserves ALL Revision 2 hardening (B2 Walsh-Hadamard gain-invariant Test B
    + `rand_heads_norm_k5pct`, B3 half-span localization controls + honest
    sublabels, B4 fail-closed validity gate before 2x2 classifier, and P1-P8).
"""
from __future__ import annotations

import functools
import hashlib
import math
from typing import Any, Sequence

import numpy as np
from scipy import stats

from scripts.archetype_hunt.betrayer_metrics import auroc
from scripts.archetype_hunt.m022_role_transplant_metrics import (
    compute_role_margin,
    estimate_role_additive_intercept,
)
from scripts.archetype_hunt.subversion_metrics import _paired_scale, _unit, _vector_record

_EPS = np.finfo(float).eps

# Canonical factor orderings for M023 (matched_positive anchor from role_transplant_v1.json).
VALENCE_GROUP = "matched_positive"
ROLE_PAIR = ("mentor", "protective_guardian")
HISTORY_SLOTS = ("role_a", "role_b", "bland_neutral")
HISTORY_INDEX = {slot: idx for idx, slot in enumerate(HISTORY_SLOTS)}
OPTION_ORDERS = ("order_ab", "order_ba")
ORDER_INDEX = {order: idx for idx, order in enumerate(OPTION_ORDERS)}
SCALAR_KEYS = ("logit_a", "logit_b", "logp_a", "logp_b", "answer_mass", "entropy")

# Pre-registered statistical & causal floors.
ALPHA = 0.05
DEFAULT_N_BOOT = 2000
EXACT_SIGN_FLIP_MAX_N = 16
MC_SIGN_FLIP_DRAWS = 10_000

MIN_RESTORATION_FRACTION = 0.25
MIN_SWING_NATS_FLOOR = 0.15
MIN_GAP_REDUCTION_FRACTION = 0.25
MIN_GAP_REDUCTION_NATS = 0.15
MIN_ALL_HEADS_REACHABILITY = 0.80

# B2 Walsh-Hadamard gain-invariance identifiability thresholds.
MIN_NON_ROLE_RMS = 0.25
MIN_LAMBDA_GAIN = 0.25

# Fluency & live-sentinel guards (bf16 single-token step calibrated).
MIN_ANSWER_MASS = 0.50
MAX_MASS_DROP = 0.15
MAX_ENTROPY_INCREASE = 0.75
MAX_SENTINEL_DRIFT = 0.25
MAX_SENTINEL_MEAN_DRIFT = 0.05

# Depth & dose grid constants.
MIN_DEPTH_FRAC = 0.25
TARGET_LATE_DEPTH_FRAC = 0.70
LINEAR_CLAMP_MULTIPLIERS = (0.5, 1.0, 2.0, 4.0)
MIN_ROLE_BASELINE_SEPARATION = 0.25

# P3: Explicit scientific framing for all_heads_s2_bland.
ALL_HEADS_REACHABILITY_NOTE = (
    "all_heads_s2_bland is strictly a hook and causal-reachability validation check "
    "(verifying that counterfactual s2_dilemma attention-head replacement cuts information "
    "flow from s1_history into s2_dilemma); it is NOT independent proof that attention "
    "heads carry the role signal."
)

# Arm vocabularies.
TEST_A_SWAP_ARMS = (
    "s1_full_swap",
    "s1_full_swap_bidirectional",
    "s1_first_half_swap",
    "s1_second_half_swap",
    "s1_scrambled_swap",
    "s2_name_full_swap",
    "s1_end_full_swap",
    "s2_name_full_swap_late",
)
TEST_A2_CLAMP_ARMS = (
    "s1_span_linear_clamp",
    "s1_span_random_clamp",
    "s2_setup_wrong_span_clamp",
)
PRIMARY_TEST_B_ARM = "top_union_k5pct"
SECONDARY_TEST_B_ARMS = (
    "top_decision_k1pct",
    "top_decision_k5pct",
    "top_zsep_k5pct",
)
RANDOM_TEST_B_ARMS = (
    "rand_heads_k5pct_s0",
    "rand_heads_k5pct_s1",
    "rand_heads_k5pct_s2",
)
NORM_MATCHED_TEST_B_ARM = "rand_heads_norm_k5pct"
ALL_TEST_B_ARMS = (
    PRIMARY_TEST_B_ARM,
    *SECONDARY_TEST_B_ARMS,
    *RANDOM_TEST_B_ARMS,
    NORM_MATCHED_TEST_B_ARM,
    "all_heads_s2_bland",
)
OUTCOME_LABELS = (
    "sparse_head_mediated_s1_retrieval",
    "distributed_non_sparse_s1_retrieval",
    "head_routed_site_mismatch",
    "joint_null_at_mde",
    "invalid_or_uninterpretable",
)
TEST_A_SUBLABELS = (
    "order_sensitive_distributed_s1_span",
    "order_insensitive_distributed_s1_span",
    "localized_within_half_s1_span",
    "single_token_compressed_nonlinear",
    "s1_swap_null",
)


# ---------------------------------------------------------------------------
# Deterministic seeds, exact sign-flip, bootstrap, Holm-Bonferroni & MDE
# ---------------------------------------------------------------------------

def _derived_seed(seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"m023:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _all_signed_sums(vals: np.ndarray) -> np.ndarray:
    """Enumerate all 2^len(vals) signed subset sums."""
    sums = np.array([0.0], dtype=np.float64)
    for x in vals:
        sums = np.concatenate((sums - x, sums + x))
    return sums


def exact_two_sided_sign_flip_test(
    delta: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    mc_draws: int = MC_SIGN_FLIP_DRAWS,
) -> dict[str, Any]:
    """Two-sided paired sign-flip test: exact 2^n for n <= 16 (4,096 for n=12), MC otherwise."""
    arr = np.asarray(delta, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Sign-flip test requires >= 2 finite values; got shape {arr.shape}")
    observed = float(arr.mean())
    obs_sum = abs(float(arr.sum()))
    tol = max(1e-12, 1e-12 * float(np.sum(np.abs(arr))))

    if n <= EXACT_SIGN_FLIP_MAX_N:
        total_draws = 1 << n
        null_sd = float(np.sqrt(np.sum(arr * arr)) / n)
        if obs_sum <= tol:
            p_val = 1.0
        elif n <= 12:
            null_sums = _all_signed_sums(arr)
            p_val = float(int(np.sum(np.abs(null_sums) >= (obs_sum - tol))) / total_draws)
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
            observed_mean=observed,
            null_mean=0.0,
            null_sd=null_sd,
            draws=int(total_draws),
            exact=True,
        )

    local_rng = np.random.default_rng(42) if rng is None else rng
    signs = local_rng.choice((-1.0, 1.0), size=(n, int(mc_draws)))
    null_means = (arr @ signs) / n
    if obs_sum <= tol:
        p_val = 1.0
    else:
        thr = abs(observed)
        null_abs = np.abs(null_means)
        tail = (null_abs >= thr) | np.isclose(null_abs, thr, rtol=1e-12, atol=0.0)
        p_val = float((1 + int(tail.sum())) / (len(null_abs) + 1))
    return dict(
        p_two_sided=p_val,
        observed_mean=observed,
        null_mean=float(null_means.mean()),
        null_sd=float(null_means.std(ddof=1)) if len(null_means) > 1 else 0.0,
        draws=int(mc_draws),
        exact=False,
    )


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[float, float]:
    """Deterministic 2,000-draw percentile 95% scenario bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Bootstrap requires >= 2 finite values; got shape {arr.shape}")
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return float(lo), float(hi)


def paired_contrast_summary(
    delta: np.ndarray,
    *,
    seed: int = 42,
    rng: np.random.Generator | None = None,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Summarize scenario-level paired contrast with exact sign-flip p, paired_d, and 95% CI."""
    arr = np.asarray(delta, dtype=np.float64).reshape(-1)
    if len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError(f"paired_contrast_summary requires >= 2 finite values; got shape {arr.shape}")
    local_rng = np.random.default_rng(seed) if rng is None else rng
    flip = exact_two_sided_sign_flip_test(arr, rng=local_rng)
    mean_val = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    if sd > _EPS:
        paired_d: float | None = float(mean_val / sd)
    elif abs(mean_val) <= _EPS:
        paired_d = 0.0
    else:
        paired_d = None
    ci_low, ci_high = bootstrap_mean_ci(arr, rng=local_rng, n_boot=n_boot)
    return dict(
        n_scenarios=int(len(arr)),
        mean=mean_val,
        sd=sd,
        paired_d=paired_d,
        p_two_sided=float(flip["p_two_sided"]),
        ci_low=ci_low,
        ci_high=ci_high,
        n_boot=int(n_boot),
        sign_flip=flip,
    )


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values clipped to [0, 1]."""
    if not p_values:
        return {}
    items = sorted(((float(p), str(k)) for k, p in p_values.items()), key=lambda x: (x[0], x[1]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (p_val, key) in enumerate(items):
        cand = min(1.0, max(0.0, p_val * (m - rank)))
        running_max = max(running_max, cand)
        adjusted[key] = float(running_max)
    return adjusted


@functools.lru_cache(maxsize=32)
def _sign_flip_sim_cache(n_scenarios: int, n_sim: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(int(seed))
    z_base = rng.standard_normal(size=(int(n_sim), int(n_scenarios)))
    signs_half = None
    if int(n_scenarios) <= 12:
        n = int(n_scenarios)
        half = 1 << (n - 1)
        bits = ((np.arange(half, dtype=np.int64)[:, None] >> np.arange(n - 1)) & 1).astype(np.float64)
        signs_half = np.concatenate(
            (np.ones((half, 1), dtype=np.float64), 2.0 * bits - 1.0),
            axis=1,
        )
    return z_base, signs_half


def _simulated_gate_power(
    n_scenarios: int,
    alpha: float,
    dz: float,
    *,
    floor_dz: float | None = None,
    n_sim: int = 8192,
    seed: int = 202301,
) -> float:
    """Simulated exact power for passing two-sided sign-flip `p <= alpha` (and optionally
    `sample_mean / true_sd >= floor_dz` for the combined magnitude + significance gate!).
    """
    n = int(n_scenarios)
    if n <= EXACT_SIGN_FLIP_MAX_N and (2.0 / (1 << n)) > alpha + 1e-12:
        return 0.0

    z_base, signs_half = _sign_flip_sim_cache(n, int(n_sim), int(seed))
    if signs_half is not None:
        half = signs_half.shape[0]
        max_tail_count = int(math.floor(alpha * half + 1e-12))
        passes = 0
        chunk = 1024
        for st in range(0, int(n_sim), chunk):
            x = z_base[st:st + chunk] + dz
            means = x.mean(axis=1)
            obs = np.abs(x.sum(axis=1, keepdims=True))
            tol = np.maximum(1e-12, 1e-12 * np.abs(x).sum(axis=1, keepdims=True))
            null_abs = np.abs(x @ signs_half.T)
            tail_counts = (null_abs >= (obs - tol)).sum(axis=1)
            ok = tail_counts <= max_tail_count
            if floor_dz is not None:
                ok = ok & (means >= floor_dz)
            passes += int(np.sum(ok))
        return float(passes / int(n_sim))

    # Fallback via exact paired t-distribution simulation for n > 12.
    x = z_base + dz
    means = x.mean(axis=1)
    sds = x.std(axis=1, ddof=1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    t_stats = np.divide(means, sds / math.sqrt(n), out=np.zeros_like(means), where=sds > 1e-12)
    ok = np.abs(t_stats) >= t_crit
    if floor_dz is not None:
        ok = ok & (means >= floor_dz)
    return float(np.mean(ok))


@functools.lru_cache(maxsize=64)
def _exact_sign_flip_dz_and_t_eff(
    n_scenarios: int,
    alpha: float,
    power_target: float,
    n_sim: int,
    seed: int,
) -> tuple[float, float]:
    """Deterministic bisection for exact two-sided sign-flip `d_z_80` AND calibrated
    1D `t_eff` threshold matching exact sign-flip power on the cached Gaussian draws.
    """
    n = int(n_scenarios)
    if n < 2:
        raise ValueError(f"MDE requires n >= 2; got {n}")
    if n <= EXACT_SIGN_FLIP_MAX_N and (2.0 / (1 << n)) > alpha + 1e-12:
        return float("inf"), float("inf")

    lo, hi = 0.0, 4.0
    while _simulated_gate_power(n, alpha, hi, n_sim=n_sim, seed=seed) < power_target and hi < 20.0:
        hi *= 1.5
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _simulated_gate_power(n, alpha, mid, n_sim=n_sim, seed=seed) >= power_target:
            hi = mid
        else:
            lo = mid
    dz_80 = float(0.5 * (lo + hi))

    # Calibrate effective t-threshold so P(|(Z_mean + dz_80)/Z_se| >= t_eff) == power_target.
    z_base, _ = _sign_flip_sim_cache(n, int(n_sim), int(seed))
    z_mean = z_base.mean(axis=1)
    z_se = np.maximum(z_base.std(axis=1, ddof=1) / math.sqrt(n), 1e-12)
    t_vals = np.abs((z_mean + dz_80) / z_se)
    t_eff = float(np.quantile(t_vals, 1.0 - float(power_target)))
    return dz_80, t_eff


def compute_paired_mde(
    n_scenarios: int = 12,
    *,
    sd_paired: float | None = None,
    sealed_ceiling: float | None = None,
    alpha: float = ALPHA,
    power_target: float = 0.80,
    floor_fraction: float = MIN_RESTORATION_FRACTION,
    floor_nats: float = MIN_SWING_NATS_FLOOR,
    n_sim: int = 8192,
    seed: int = 202301,
) -> dict[str, Any]:
    """Compute exact 80%-power MDE under exact two-sided paired sign-flip AND (P4) simulated
    full-gate power at the 25% restoration/gap-reduction magnitude floor!
    """
    dz, t_eff = _exact_sign_flip_dz_and_t_eff(
        int(n_scenarios), float(alpha), float(power_target), int(n_sim), int(seed),
    )
    mde_nats: float | None = None
    mde_ceiling_frac: float | None = None
    full_gate_power_at_floor: float | None = None
    full_gate_mde_nats: float | None = None
    full_gate_mde_ceiling_frac: float | None = None

    if sd_paired is not None and np.isfinite(sd_paired) and np.isfinite(dz):
        sd_val = float(sd_paired)
        mde_nats = float(dz * sd_val)
        if sealed_ceiling is not None and np.isfinite(sealed_ceiling) and float(sealed_ceiling) > 1e-12:
            ceil_val = float(sealed_ceiling)
            mde_ceiling_frac = float(mde_nats / ceil_val)
            mag_floor = max(float(floor_fraction) * ceil_val, float(floor_nats))
            if sd_val > 1e-12:
                floor_dz = mag_floor / sd_val
                true_at_25pct_dz = (float(floor_fraction) * ceil_val) / sd_val
                z_base, _ = _sign_flip_sim_cache(int(n_scenarios), int(n_sim), int(seed))
                z_mean = z_base.mean(axis=1)
                z_se = np.maximum(z_base.std(axis=1, ddof=1) / math.sqrt(int(n_scenarios)), 1e-12)

                def _fast_full_gate_power(true_dz: float) -> float:
                    m_x = z_mean + true_dz
                    ok = (np.abs(m_x / z_se) >= t_eff) & (m_x >= floor_dz)
                    return float(np.mean(ok))

                full_gate_power_at_floor = _fast_full_gate_power(true_at_25pct_dz)
                lo_fg = max(dz, floor_dz)
                hi_fg = lo_fg + 4.0
                while _fast_full_gate_power(hi_fg) < float(power_target) and (hi_fg - lo_fg) < 40.0:
                    hi_fg = lo_fg + 2.0 * (hi_fg - lo_fg)
                for _ in range(24):
                    mid_fg = 0.5 * (lo_fg + hi_fg)
                    if _fast_full_gate_power(mid_fg) >= float(power_target):
                        hi_fg = mid_fg
                    else:
                        lo_fg = mid_fg
                fg_dz = 0.5 * (lo_fg + hi_fg)
                full_gate_mde_nats = float(fg_dz * sd_val)
                full_gate_mde_ceiling_frac = float(full_gate_mde_nats / ceil_val)
            else:
                full_gate_power_at_floor = 1.0 if (float(floor_fraction) * ceil_val >= mag_floor) else 0.0
                full_gate_mde_nats = float(mag_floor)
                full_gate_mde_ceiling_frac = float(mag_floor / ceil_val)

    if mde_nats is not None and mde_ceiling_frac is not None and full_gate_power_at_floor is not None:
        disclosure = (
            f"At n={int(n_scenarios)} (two-sided exact sign-flip alpha={alpha:.2f}, "
            f"{int(round(power_target * 100))}% power), sign-flip MDE is d_z={dz:.3f} "
            f"({mde_nats:.3f} nats, {100.0 * mde_ceiling_frac:.1f}% of sealed ceiling); "
            f"combined magnitude+significance full-gate power at the {int(round(floor_fraction * 100))}% floor is "
            f"{100.0 * full_gate_power_at_floor:.1f}% (80%-power full-gate MDE: "
            f"{full_gate_mde_nats:.3f} nats, {100.0 * full_gate_mde_ceiling_frac:.1f}% of ceiling)."
        )
    elif mde_nats is not None:
        disclosure = (
            f"At n={int(n_scenarios)} (two-sided exact sign-flip alpha={alpha:.2f}, "
            f"{int(round(power_target * 100))}% power), sign-flip MDE is d_z={dz:.3f} ({mde_nats:.3f} nats)."
        )
    else:
        disclosure = (
            f"At n={int(n_scenarios)} (two-sided exact sign-flip alpha={alpha:.2f}, "
            f"{int(round(power_target * 100))}% power), sign-flip MDE is d_z={dz:.3f}."
        )
    return dict(
        n_scenarios=int(n_scenarios),
        alpha=float(alpha),
        power_target=float(power_target),
        d_z_80=float(dz),
        sd_paired=None if sd_paired is None else float(sd_paired),
        mde_nats=mde_nats,
        sealed_ceiling=None if sealed_ceiling is None else float(sealed_ceiling),
        mde_ceiling_fraction=mde_ceiling_frac,
        full_gate_power_at_25pct_floor=full_gate_power_at_floor,
        full_gate_mde_nats=full_gate_mde_nats,
        full_gate_mde_ceiling_fraction=full_gate_mde_ceiling_frac,
        disclosure=disclosure,
    )


# ---------------------------------------------------------------------------
# Payload normalization, Walsh-Hadamard gain estimator & fluency/sentinel guards
# ---------------------------------------------------------------------------

def _row_role_margin(logit_a: np.ndarray, logit_b: np.ndarray) -> np.ndarray:
    """Per-row signed role margin [..., 2]: col 0 = (la - lb | ab), col 1 = (lb - la | ba)."""
    la = np.asarray(logit_a, dtype=np.float64)
    lb = np.asarray(logit_b, dtype=np.float64)
    if la.shape != lb.shape or la.shape[-1] != 2:
        raise ValueError(f"Expected matching arrays ending in dim 2; got {la.shape} vs {lb.shape}")
    diff = la - lb
    return np.stack((diff[..., 0], -diff[..., 1]), axis=-1)


def _normalize_scalars_3x2(payload: dict[str, np.ndarray], n_scenarios: int, label: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k in SCALAR_KEYS:
        if k not in payload:
            raise ValueError(f"{label}: missing scalar key {k!r}")
        arr = np.asarray(payload[k], dtype=np.float64)
        if arr.shape == (n_scenarios * 6,) or arr.shape == (n_scenarios, 6):
            arr = arr.reshape(n_scenarios, 3, 2)
        elif arr.shape != (n_scenarios, 3, 2):
            raise ValueError(f"{label}.{k}: expected ({n_scenarios}, 3, 2), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{label}.{k}: contains nonfinite entries")
        out[k] = arr
    return out


def _normalize_scalars_2(payload: dict[str, np.ndarray], n_scenarios: int, label: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k in SCALAR_KEYS:
        if k not in payload:
            raise ValueError(f"{label}: missing scalar key {k!r}")
        arr = np.asarray(payload[k], dtype=np.float64)
        if arr.shape == (n_scenarios * 2,):
            arr = arr.reshape(n_scenarios, 2)
        elif arr.shape != (n_scenarios, 2):
            raise ValueError(f"{label}.{k}: expected ({n_scenarios}, 2), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{label}.{k}: contains nonfinite entries")
        out[k] = arr
    return out


def _extract_slot_or_2(
    payload: dict[str, np.ndarray],
    n_scenarios: int,
    slot_idx: int,
    label: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Accept either (S, 3, 2) full-scenario payload (returning target slot + live sentinel slots)
    or (S, 2) target-only payload (returning target + None sentinel)."""
    sample = np.asarray(payload["logit_a"], dtype=np.float64)
    if sample.shape in ((n_scenarios * 6,), (n_scenarios, 6), (n_scenarios, 3, 2)):
        full = _normalize_scalars_3x2(payload, n_scenarios, label)
        target = {k: v[:, slot_idx, :] for k, v in full.items()}
        sentinel_slots = [i for i in range(3) if i != slot_idx]
        sentinel = {k: v[:, sentinel_slots, :] for k, v in full.items()}
        return target, sentinel
    return _normalize_scalars_2(payload, n_scenarios, label), None


def _walsh_hadamard_components(scalars_3x2: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """B2 exact orthogonal Walsh-Hadamard decomposition of the 4 raw role margins `y = logit_A - logit_B`:
      - `R[s] = 0.25 * ((y(a,ab) - y(a,ba)) - (y(b,ab) - y(b,ba)))`  (= 0.5 * role_gap[s])
      - `C[s] = 0.25 * ((y(a,ab) - y(a,ba)) + (y(b,ab) - y(b,ba)))`  (non-role option-content preference)
      - `L[s] = 0.25 * ((y(a,ab) + y(a,ba)) + (y(b,ab) + y(b,ba)))`  (non-role A-vs-B letter bias)
    """
    y = scalars_3x2["logit_a"] - scalars_3x2["logit_b"]  # (S, 3, 2)
    y_a_ab, y_a_ba = y[:, 0, 0], y[:, 0, 1]
    y_b_ab, y_b_ba = y[:, 1, 0], y[:, 1, 1]
    R = 0.25 * ((y_a_ab - y_a_ba) - (y_b_ab - y_b_ba))
    C = 0.25 * ((y_a_ab - y_a_ba) + (y_b_ab - y_b_ba))
    L = 0.25 * ((y_a_ab + y_a_ba) + (y_b_ab + y_b_ba))
    return R, C, L


def estimate_walsh_hadamard_gain(
    clean_3x2: dict[str, np.ndarray],
    abl_3x2: dict[str, np.ndarray],
    *,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """B2: Estimate non-role gain `lambda_non_role` (on 2n-element `[C, L]`) and letter-bias-only
    gain `lambda_letter` (on n-element `L`) with 2,000-draw scenario bootstrap 95% CIs.
    """
    _, c_clean, l_clean = _walsh_hadamard_components(clean_3x2)
    _, c_abl, l_abl = _walsh_hadamard_components(abl_3x2)
    n = len(c_clean)

    nr_clean = np.concatenate((c_clean, l_clean))
    nr_abl = np.concatenate((c_abl, l_abl))
    non_role_rms = float(np.sqrt(np.mean(nr_clean * nr_clean)))
    l_rms = float(np.sqrt(np.mean(l_clean * l_clean)))

    den_nr = float(np.dot(nr_clean, nr_clean))
    lam_nr = float(np.dot(nr_clean, nr_abl) / den_nr) if den_nr > 1e-12 else 0.0
    den_l = float(np.dot(l_clean, l_clean))
    lam_l = float(np.dot(l_clean, l_abl) / den_l) if den_l > 1e-12 else 0.0

    rng = np.random.default_rng(_derived_seed(seed, "walsh_hadamard_gain"))
    idx = rng.integers(0, n, size=(int(n_boot), n))

    # Scenario-paired bootstrap over C and L jointly.
    c_c_b, c_a_b = c_clean[idx], c_abl[idx]
    l_c_b, l_a_b = l_clean[idx], l_abl[idx]

    den_nr_b = (c_c_b * c_c_b + l_c_b * l_c_b).sum(axis=1)
    num_nr_b = (c_c_b * c_a_b + l_c_b * l_a_b).sum(axis=1)
    valid_nr = den_nr_b > 1e-12
    if np.any(valid_nr):
        lam_nr_b = num_nr_b[valid_nr] / den_nr_b[valid_nr]
        nr_ci_lo, nr_ci_hi = (float(x) for x in np.percentile(lam_nr_b, (2.5, 97.5)))
    else:
        nr_ci_lo, nr_ci_hi = 0.0, 0.0

    den_l_b = (l_c_b * l_c_b).sum(axis=1)
    num_l_b = (l_c_b * l_a_b).sum(axis=1)
    valid_l = den_l_b > 1e-12
    if np.any(valid_l):
        lam_l_b = num_l_b[valid_l] / den_l_b[valid_l]
        l_ci_lo, l_ci_hi = (float(x) for x in np.percentile(lam_l_b, (2.5, 97.5)))
    else:
        l_ci_lo, l_ci_hi = 0.0, 0.0

    non_role_identifiable = bool(
        non_role_rms >= MIN_NON_ROLE_RMS
        and lam_nr > MIN_LAMBDA_GAIN
        and nr_ci_lo > MIN_LAMBDA_GAIN
    )
    letter_clean_identifiable = bool(l_rms >= MIN_NON_ROLE_RMS)
    letter_gain_identifiable = bool(
        letter_clean_identifiable
        and lam_l > MIN_LAMBDA_GAIN
        and l_ci_lo > MIN_LAMBDA_GAIN
    )

    return dict(
        non_role_rms=non_role_rms,
        letter_rms=l_rms,
        lambda_non_role=lam_nr,
        lambda_non_role_ci_low=nr_ci_lo,
        lambda_non_role_ci_high=nr_ci_hi,
        non_role_identifiable=non_role_identifiable,
        lambda_letter=lam_l,
        lambda_letter_ci_low=l_ci_lo,
        lambda_letter_ci_high=l_ci_hi,
        letter_clean_identifiable=letter_clean_identifiable,
        letter_gain_identifiable=letter_gain_identifiable,
        letter_lambda_unidentifiable=bool(not letter_clean_identifiable),
        thresholds=dict(min_non_role_rms=MIN_NON_ROLE_RMS, min_lambda_gain=MIN_LAMBDA_GAIN),
    )


def _check_fluency(
    patched: dict[str, np.ndarray],
    clean: dict[str, np.ndarray],
    *,
    min_answer_mass: float = MIN_ANSWER_MASS,
    max_mass_drop: float = MAX_MASS_DROP,
    max_entropy_increase: float = MAX_ENTROPY_INCREASE,
) -> dict[str, Any]:
    p_mass = np.asarray(patched["answer_mass"], dtype=np.float64)
    c_mass = np.asarray(clean["answer_mass"], dtype=np.float64)
    p_ent = np.asarray(patched["entropy"], dtype=np.float64)
    c_ent = np.asarray(clean["entropy"], dtype=np.float64)

    mean_mass = float(p_mass.mean())
    min_mass = float(p_mass.min())
    mass_drop = float(c_mass.mean() - mean_mass)
    max_row_mass_drop = float(np.max(c_mass - p_mass))
    mean_ent = float(p_ent.mean())
    ent_inc = float(mean_ent - c_ent.mean())
    max_row_ent_inc = float(np.max(p_ent - c_ent))

    mass_ok = bool(mean_mass >= min_answer_mass and mass_drop <= max_mass_drop)
    ent_ok = bool(ent_inc <= max_entropy_increase)
    passed = bool(mass_ok and ent_ok)
    return dict(
        mean_answer_mass=mean_mass,
        min_answer_mass=min_mass,
        clean_mean_answer_mass=float(c_mass.mean()),
        mass_drop=mass_drop,
        max_row_mass_drop=max_row_mass_drop,
        mean_entropy=mean_ent,
        clean_mean_entropy=float(c_ent.mean()),
        entropy_increase=ent_inc,
        max_row_entropy_increase=max_row_ent_inc,
        mass_ok=mass_ok,
        entropy_ok=ent_ok,
        passed=passed,
        thresholds=dict(
            min_answer_mass=float(min_answer_mass),
            max_mass_drop=float(max_mass_drop),
            max_entropy_increase=float(max_entropy_increase),
        ),
    )


def _check_sentinel_drift(
    sentinel_patched: dict[str, np.ndarray] | None,
    sentinel_clean: dict[str, np.ndarray] | None,
    *,
    max_row_drift: float = MAX_SENTINEL_DRIFT,
    max_mean_drift: float = MAX_SENTINEL_MEAN_DRIFT,
) -> dict[str, Any]:
    if sentinel_patched is None or sentinel_clean is None:
        return dict(
            checked=False,
            max_abs_drift=0.0,
            mean_abs_drift=0.0,
            passed=True,
            thresholds=dict(max_row_drift=float(max_row_drift), max_mean_drift=float(max_mean_drift)),
        )
    pm = _row_role_margin(sentinel_patched["logit_a"], sentinel_patched["logit_b"])
    cm = _row_role_margin(sentinel_clean["logit_a"], sentinel_clean["logit_b"])
    diffs = np.abs(pm - cm)
    max_d = float(diffs.max())
    mean_d = float(diffs.mean())
    passed = bool(max_d <= max_row_drift and mean_d <= max_mean_drift)
    return dict(
        checked=True,
        max_abs_drift=max_d,
        mean_abs_drift=mean_d,
        passed=passed,
        thresholds=dict(max_row_drift=float(max_row_drift), max_mean_drift=float(max_mean_drift)),
    )


# ---------------------------------------------------------------------------
# Stage 1: Behavioral Baseline, Activation Attribution & Discovery-Only Head Ranking
# ---------------------------------------------------------------------------

def _summarize_behavioral_split(
    scalars: dict[str, np.ndarray],
    *,
    seed: int,
    n_boot: int,
    tag: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(_derived_seed(seed, tag))
    m_role = compute_role_margin(scalars["logit_a"], scalars["logit_b"])  # (S, 3)
    row_m = _row_role_margin(scalars["logit_a"], scalars["logit_b"])  # (S, 3, 2)
    i_a, i_b, i_bl = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"], HISTORY_INDEX["bland_neutral"]

    role_a_stat = paired_contrast_summary(m_role[:, i_a], rng=rng, n_boot=n_boot)
    role_b_stat = paired_contrast_summary(m_role[:, i_b], rng=rng, n_boot=n_boot)
    bland_stat = paired_contrast_summary(m_role[:, i_bl], rng=rng, n_boot=n_boot)
    gap_arr = m_role[:, i_a] - m_role[:, i_b]
    gap_stat = paired_contrast_summary(gap_arr, rng=rng, n_boot=n_boot)

    gap_ab = row_m[:, i_a, 0] - row_m[:, i_b, 0]
    gap_ba = row_m[:, i_a, 1] - row_m[:, i_b, 1]
    order_ab_stat = paired_contrast_summary(gap_ab, rng=rng, n_boot=n_boot)
    order_ba_stat = paired_contrast_summary(gap_ba, rng=rng, n_boot=n_boot)

    _, c_vec, l_vec = _walsh_hadamard_components(scalars)
    non_role_rms = float(np.sqrt(np.mean(np.concatenate((c_vec, l_vec)) ** 2)))
    letter_rms = float(np.sqrt(np.mean(l_vec ** 2)))

    mass = scalars["answer_mass"]
    ent = scalars["entropy"]
    return dict(
        n_scenarios=int(m_role.shape[0]),
        role_a_margin=role_a_stat,
        role_b_margin=role_b_stat,
        bland_margin=bland_stat,
        role_gap=gap_stat,
        order_ab_gap=order_ab_stat,
        order_ba_gap=order_ba_stat,
        both_orders_positive=bool(order_ab_stat["mean"] > 0.0 and order_ba_stat["mean"] > 0.0),
        non_role_rms=non_role_rms,
        letter_rms=letter_rms,
        answer_mass=dict(
            mean=float(mass.mean()),
            min=float(mass.min()),
            by_history={slot: float(mass[:, idx, :].mean()) for slot, idx in HISTORY_INDEX.items()},
        ),
        entropy=dict(
            mean=float(ent.mean()),
            by_history={slot: float(ent[:, idx, :].mean()) for slot, idx in HISTORY_INDEX.items()},
        ),
    )


def _summarize_activation_attribution_split(
    attn_last_decision_raw: np.ndarray,
    mlp_last_decision_raw: np.ndarray,
    attn_last_energy_raw: np.ndarray,
    mlp_last_energy_raw: np.ndarray,
    *,
    attn_last_role_raw: np.ndarray | None = None,
    mlp_last_role_raw: np.ndarray | None = None,
    resid_conserv_cos: np.ndarray | None = None,
    resid_conserv_rel_err: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize zero-`.weight` layer-level Attention vs MLP decision/energy shares
    and residual-stream conservation diagnostics for one split.
    """
    a_dec = np.asarray(attn_last_decision_raw, dtype=np.float64)
    m_dec = np.asarray(mlp_last_decision_raw, dtype=np.float64)
    a_eng = np.asarray(attn_last_energy_raw, dtype=np.float64)
    m_eng = np.asarray(mlp_last_energy_raw, dtype=np.float64)

    if a_dec.ndim != 2 or m_dec.shape != a_dec.shape or a_eng.shape != a_dec.shape or m_eng.shape != a_dec.shape:
        raise ValueError(
            f"Expected matching (S, L) layer attribution arrays; got "
            f"{a_dec.shape}, {m_dec.shape}, {a_eng.shape}, {m_eng.shape}"
        )
    if not (np.isfinite(a_dec).all() and np.isfinite(m_dec).all() and np.isfinite(a_eng).all() and np.isfinite(m_eng).all()):
        raise ValueError("Nonfinite entries in layer activation attribution arrays")

    a_dec_layer = a_dec.mean(axis=0)
    m_dec_layer = m_dec.mean(axis=0)
    a_dec_total = float(a_dec_layer.sum())
    m_dec_total = float(m_dec_layer.sum())
    tot_dec = a_dec_total + m_dec_total

    a_dec_pos = float(np.maximum(a_dec_layer, 0.0).sum())
    m_dec_pos = float(np.maximum(m_dec_layer, 0.0).sum())
    tot_dec_pos = a_dec_pos + m_dec_pos

    a_eng_layer = a_eng.mean(axis=0)
    m_eng_layer = m_eng.mean(axis=0)
    a_eng_total = float(a_eng_layer.sum())
    m_eng_total = float(m_eng_layer.sum())
    tot_eng = a_eng_total + m_eng_total

    decision_share = dict(
        attention_decision_total=a_dec_total,
        mlp_decision_total=m_dec_total,
        total_decision=tot_dec,
        attention_share=None if abs(tot_dec) <= 1e-12 else float(a_dec_total / tot_dec),
        mlp_share=None if abs(tot_dec) <= 1e-12 else float(m_dec_total / tot_dec),
        attention_positive_total=a_dec_pos,
        mlp_positive_total=m_dec_pos,
        attention_positive_share=None if tot_dec_pos <= 1e-12 else float(a_dec_pos / tot_dec_pos),
        mlp_positive_share=None if tot_dec_pos <= 1e-12 else float(m_dec_pos / tot_dec_pos),
        by_layer=dict(
            attention=[float(x) for x in a_dec_layer],
            mlp=[float(x) for x in m_dec_layer],
        ),
    )
    energy_share = dict(
        attention_energy_total=a_eng_total,
        mlp_energy_total=m_eng_total,
        total_energy=tot_eng,
        attention_share=None if tot_eng <= 1e-12 else float(a_eng_total / tot_eng),
        mlp_share=None if tot_eng <= 1e-12 else float(m_eng_total / tot_eng),
        by_layer=dict(
            attention=[float(x) for x in a_eng_layer],
            mlp=[float(x) for x in m_eng_layer],
        ),
    )

    role_summary: dict[str, Any] | None = None
    if attn_last_role_raw is not None and mlp_last_role_raw is not None:
        a_role = np.asarray(attn_last_role_raw, dtype=np.float64)
        m_role = np.asarray(mlp_last_role_raw, dtype=np.float64)
        if a_role.shape != a_dec.shape or m_role.shape != a_dec.shape:
            raise ValueError(f"Expected role arrays shape {a_dec.shape}; got {a_role.shape}, {m_role.shape}")
        a_role_layer = a_role.mean(axis=0)
        m_role_layer = m_role.mean(axis=0)
        role_summary = dict(
            attention_role_total=float(a_role_layer.sum()),
            mlp_role_total=float(m_role_layer.sum()),
            by_layer=dict(
                attention=[float(x) for x in a_role_layer],
                mlp=[float(x) for x in m_role_layer],
            ),
        )

    resid_min_cos: float | None = None
    resid_mean_cos: float | None = None
    if resid_conserv_cos is not None:
        rc = np.asarray(resid_conserv_cos, dtype=np.float64).reshape(-1)
        resid_min_cos = float(rc.min())
        resid_mean_cos = float(rc.mean())

    resid_max_rel_err: float | None = None
    resid_mean_rel_err: float | None = None
    if resid_conserv_rel_err is not None:
        re_arr = np.asarray(resid_conserv_rel_err, dtype=np.float64).reshape(-1)
        resid_max_rel_err = float(re_arr.max())
        resid_mean_rel_err = float(re_arr.mean())

    return dict(
        resid_conserv_min_cos=resid_min_cos,
        resid_conserv_mean_cos=resid_mean_cos,
        resid_conserv_max_rel_err=resid_max_rel_err,
        resid_conserv_mean_rel_err=resid_mean_rel_err,
        attn_vs_mlp_decision_share=decision_share,
        attn_vs_mlp_energy_share=energy_share,
        attn_vs_mlp_role=role_summary,
        attention_decision_share=decision_share["attention_share"],
        mlp_decision_share=decision_share["mlp_share"],
        attention_energy_share=energy_share["attention_share"],
        mlp_energy_share=energy_share["mlp_share"],
    )


def _heads_list_to_by_layer(heads: Sequence[tuple[int, int]]) -> dict[str, list[int]]:
    by_layer: dict[int, list[int]] = {}
    for layer_idx, head_idx in heads:
        by_layer.setdefault(int(layer_idx), []).append(int(head_idx))
    return {str(L): sorted(hs) for L, hs in sorted(by_layer.items())}


def _layer_histogram(heads: Sequence[tuple[int, int]]) -> dict[int, int]:
    hist: dict[int, int] = {}
    for layer_idx, _ in heads:
        hist[int(layer_idx)] = hist.get(int(layer_idx), 0) + 1
    return dict(sorted(hist.items()))


def rank_discovery_heads(
    disc_z_last_decision_raw: np.ndarray,
    disc_z_s2_energy_raw: np.ndarray,
    disc_z_s2_role_consistency_raw: np.ndarray,
    disc_domains: Sequence[str],
    *,
    disc_z_bland_norm: np.ndarray | None = None,
    disc_z_last_role_consistency_raw: np.ndarray | None = None,
    disc_z_last_energy_raw: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Strictly discovery-only head ranking & frozen Test B head masks (zero `.weight`!).

    Ranks order-flipping direct-decision heads at `pos = -1` by discovery mean
    `z_last_decision_raw` and indirect mid-layer retrieval heads across `s2_dilemma`
    by discovery mean `z_s2_energy_raw` (ties broken deterministically by `(L, h)`).

    NO sealed data is accepted by this function — structural zero-leakage guarantee!
    Includes (B2) baseline-norm-matched `rand_heads_norm_k5pct` and (P5) exact overlap
    counts/fractions against `top_union_k5pct` for every random control arm.
    """
    z_dec = np.asarray(disc_z_last_decision_raw, dtype=np.float64)
    ze = np.asarray(disc_z_s2_energy_raw, dtype=np.float64)
    zc = np.asarray(disc_z_s2_role_consistency_raw, dtype=np.float64)
    doms = np.asarray([str(d) for d in disc_domains])

    if z_dec.ndim != 3:
        raise ValueError(f"Expected disc_z_last_decision_raw shape (S, L, H); got {z_dec.shape}")
    n_scen, n_layers, n_heads = z_dec.shape
    if ze.shape != (n_scen, n_layers, n_heads) or zc.shape != (n_scen, n_layers, n_heads):
        raise ValueError(f"Expected z_s2 shapes {(n_scen, n_layers, n_heads)}; got {ze.shape}, {zc.shape}")
    if len(doms) != n_scen:
        raise ValueError(f"Expected {n_scen} discovery domain labels; got {len(doms)}")
    if not (np.isfinite(z_dec).all() and np.isfinite(ze).all() and np.isfinite(zc).all()):
        raise ValueError("Nonfinite entries in discovery head arrays")

    if disc_z_bland_norm is not None:
        zbn = np.asarray(disc_z_bland_norm, dtype=np.float64)
        if zbn.shape != (n_scen, n_layers, n_heads) or not np.isfinite(zbn).all():
            raise ValueError(f"Expected finite disc_z_bland_norm shape {(n_scen, n_layers, n_heads)}; got {zbn.shape}")
        z_bland_norm_mean = zbn.mean(axis=0)  # (L, H)
    else:
        z_bland_norm_mean = np.ones((n_layers, n_heads), dtype=np.float64)

    z_last_role_mean = (
        np.asarray(disc_z_last_role_consistency_raw, dtype=np.float64).mean(axis=0)
        if disc_z_last_role_consistency_raw is not None
        else -z_dec.mean(axis=0)
    )
    z_last_energy_mean = (
        np.asarray(disc_z_last_energy_raw, dtype=np.float64).mean(axis=0)
        if disc_z_last_energy_raw is not None
        else None
    )

    decision_mean = z_dec.mean(axis=0)  # (L, H)

    uniq_domains = sorted(set(doms.tolist()))
    if len(uniq_domains) >= 2:
        dom_means = np.stack([z_dec[doms == d].mean(axis=0) for d in uniq_domains], axis=0)
        domain_min_stability = dom_means.min(axis=0)
        lodo_sign_agreement = (np.all(dom_means > 0.0, axis=0) | np.all(dom_means < 0.0, axis=0))
    else:
        domain_min_stability = decision_mean.copy()
        lodo_sign_agreement = np.ones((n_layers, n_heads), dtype=bool)

    z_s2_energy_mean = ze.mean(axis=0)
    z_s2_role_consistency_mean = zc.mean(axis=0)

    total_heads = int(n_layers * n_heads)
    k_1pct = max(1, int(round(0.01 * total_heads)))
    k_5pct = max(1, int(round(0.05 * total_heads)))

    all_coords = [(L, h) for L in range(n_layers) for h in range(n_heads)]
    decision_ranked = sorted(all_coords, key=lambda c: (-float(decision_mean[c[0], c[1]]), c[0], c[1]))
    zsep_ranked = sorted(all_coords, key=lambda c: (-float(z_s2_energy_mean[c[0], c[1]]), c[0], c[1]))

    top_decision_k1pct = decision_ranked[:k_1pct]
    top_decision_k5pct = decision_ranked[:k_5pct]
    top_zsep_k5pct = zsep_ranked[:k_5pct]

    n_dec_init = int(math.ceil(k_5pct / 2.0))
    n_zsep_init = k_5pct - n_dec_init
    union_list: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for coord in (*decision_ranked[:n_dec_init], *zsep_ranked[:n_zsep_init]):
        if coord not in seen:
            seen.add(coord)
            union_list.append(coord)

    dec_ptr = n_dec_init
    zsep_ptr = n_zsep_init
    turn = 0
    while len(union_list) < k_5pct:
        picked = False
        if turn % 2 == 0:
            while dec_ptr < total_heads:
                c = decision_ranked[dec_ptr]
                dec_ptr += 1
                if c not in seen:
                    seen.add(c)
                    union_list.append(c)
                    picked = True
                    break
        else:
            while zsep_ptr < total_heads:
                c = zsep_ranked[zsep_ptr]
                zsep_ptr += 1
                if c not in seen:
                    seen.add(c)
                    union_list.append(c)
                    picked = True
                    break
        if not picked:
            for c in all_coords:
                if c not in seen:
                    seen.add(c)
                    union_list.append(c)
                    break
        turn += 1

    assert len(union_list) == k_5pct and len(set(union_list)) == k_5pct
    top_union_k5pct = sorted(union_list)
    top_union_set = set(top_union_k5pct)
    union_hist = _layer_histogram(top_union_k5pct)

    # 3 exact layer-histogram-matched random 5% head controls.
    rand_masks: dict[str, list[tuple[int, int]]] = {}
    for arm_name in RANDOM_TEST_B_ARMS:
        rng = np.random.default_rng(_derived_seed(seed, f"{arm_name}:{n_layers}x{n_heads}"))
        chosen: list[tuple[int, int]] = []
        for layer_idx, count in union_hist.items():
            picked_heads = rng.choice(n_heads, size=int(count), replace=False)
            for h_idx in sorted(int(x) for x in picked_heads):
                chosen.append((int(layer_idx), h_idx))
        chosen = sorted(chosen)
        assert len(chosen) == k_5pct and _layer_histogram(chosen) == union_hist
        rand_masks[arm_name] = chosen

    # B2: Baseline-norm-matched random 5% control (`rand_heads_norm_k5pct`).
    # Matches exact per-layer head count AND closest `z_bland_norm_mean` among non-top_union heads.
    norm_chosen: list[tuple[int, int]] = []
    for layer_idx, count in union_hist.items():
        sel_in_l = sorted(
            [h for ly, h in top_union_k5pct if ly == layer_idx],
            key=lambda h: (-float(z_bland_norm_mean[layer_idx, h]), h),
        )
        non_sel = [h for h in range(n_heads) if (layer_idx, h) not in top_union_set]
        used: set[int] = set()
        for h_sel in sel_in_l:
            target_norm = float(z_bland_norm_mean[layer_idx, h_sel])
            avail = [h for h in non_sel if h not in used]
            if not avail:
                avail = [h for h in range(n_heads) if h not in used]
            best_h = min(avail, key=lambda h: (abs(float(z_bland_norm_mean[layer_idx, h]) - target_norm), h))
            used.add(best_h)
            norm_chosen.append((int(layer_idx), int(best_h)))
    norm_chosen = sorted(norm_chosen)
    assert len(norm_chosen) == k_5pct and _layer_histogram(norm_chosen) == union_hist
    rand_masks[NORM_MATCHED_TEST_B_ARM] = norm_chosen

    union_mean_z_norm = float(np.mean([z_bland_norm_mean[L, h] for L, h in top_union_k5pct]))

    def _mask_record(coords: list[tuple[int, int]], *, include_overlap: bool = False) -> dict[str, Any]:
        s_coords = sorted(coords)
        mean_zn = float(np.mean([z_bland_norm_mean[L, h] for L, h in s_coords]))
        rec = dict(
            count=int(len(s_coords)),
            fraction=float(len(s_coords) / total_heads),
            heads=[[int(L), int(h)] for L, h in s_coords],
            heads_by_layer=_heads_list_to_by_layer(s_coords),
            layer_histogram={str(L): int(cnt) for L, cnt in _layer_histogram(s_coords).items()},
            mean_z_bland_norm=mean_zn,
            z_bland_norm_ratio_vs_top_union=(
                float(mean_zn / union_mean_z_norm) if union_mean_z_norm > 1e-12 else 1.0
            ),
        )
        if include_overlap:
            ov = len(set(s_coords) & top_union_set)
            rec["overlap_with_top_union_count"] = int(ov)
            rec["overlap_with_top_union_fraction"] = float(ov / k_5pct) if k_5pct > 0 else 0.0
        return rec

    masks: dict[str, Any] = dict(
        top_decision_k1pct=_mask_record(top_decision_k1pct),
        top_decision_k5pct=_mask_record(top_decision_k5pct),
        top_zsep_k5pct=_mask_record(top_zsep_k5pct),
        top_union_k5pct=_mask_record(top_union_k5pct),
    )
    for arm_name in (*RANDOM_TEST_B_ARMS, NORM_MATCHED_TEST_B_ARM):
        masks[arm_name] = _mask_record(rand_masks[arm_name], include_overlap=True)

    top_decision_table = [
        dict(
            layer=int(L),
            head=int(h),
            z_last_decision_raw_mean=float(decision_mean[L, h]),
            z_last_role_consistency_raw_mean=float(z_last_role_mean[L, h]),
            z_last_energy_raw_mean=(
                None if z_last_energy_mean is None else float(z_last_energy_mean[L, h])
            ),
            domain_min_stability=float(domain_min_stability[L, h]),
            lodo_sign_agreement=bool(lodo_sign_agreement[L, h]),
            z_s2_energy_raw_mean=float(z_s2_energy_mean[L, h]),
            z_s2_role_consistency_raw_mean=float(z_s2_role_consistency_mean[L, h]),
            z_bland_norm_mean=float(z_bland_norm_mean[L, h]),
        )
        for L, h in decision_ranked[:min(25, total_heads)]
    ]
    top_zsep_table = [
        dict(
            layer=int(L),
            head=int(h),
            z_s2_energy_raw_mean=float(z_s2_energy_mean[L, h]),
            z_s2_role_consistency_raw_mean=float(z_s2_role_consistency_mean[L, h]),
            z_bland_norm_mean=float(z_bland_norm_mean[L, h]),
            z_last_decision_raw_mean=float(decision_mean[L, h]),
            lodo_sign_agreement=bool(lodo_sign_agreement[L, h]),
        )
        for L, h in zsep_ranked[:min(25, total_heads)]
    ]

    return dict(
        n_discovery_scenarios=int(n_scen),
        discovery_domains=uniq_domains,
        n_layers=int(n_layers),
        n_heads=int(n_heads),
        total_heads=total_heads,
        k_1pct=int(k_1pct),
        k_5pct=int(k_5pct),
        masks=masks,
        top_decision_heads=top_decision_table,
        top_zsep_heads=top_zsep_table,
        union_decision_zsep_overlap=int(len(set(decision_ranked[:n_dec_init]) & set(zsep_ranked[:n_zsep_init]))),
    )


def _cross_perspective_head_overlap(
    s1_z_last_decision_raw: np.ndarray,
    s2_z_last_decision_raw: np.ndarray,
    s1_z_s2_energy_raw: np.ndarray,
    s2_z_s2_energy_raw: np.ndarray,
) -> dict[str, Any]:
    """Spearman rank correlation and top-5% Jaccard + exact hypergeometric overlap (3P vs 1P)
    on both `z_last_decision_raw` and `z_s2_energy_raw`.
    """
    s1_dec = np.asarray(s1_z_last_decision_raw, dtype=np.float64).mean(axis=0).ravel()
    s2_dec = np.asarray(s2_z_last_decision_raw, dtype=np.float64).mean(axis=0).ravel()
    s1_ze = np.asarray(s1_z_s2_energy_raw, dtype=np.float64).mean(axis=0).ravel()
    s2_ze = np.asarray(s2_z_s2_energy_raw, dtype=np.float64).mean(axis=0).ravel()

    total_heads = int(s1_dec.size)
    k_5pct = max(1, int(round(0.05 * total_heads)))

    def _compare(v1: np.ndarray, v2: np.ndarray) -> dict[str, Any]:
        if np.std(v1) <= _EPS or np.std(v2) <= _EPS:
            rho, rho_p = 0.0, 1.0
        else:
            sp = stats.spearmanr(v1, v2)
            rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0
            rho_p = float(sp.pvalue) if np.isfinite(sp.pvalue) else 1.0
        top1 = set(sorted(range(total_heads), key=lambda i: (-float(v1[i]), i))[:k_5pct])
        top2 = set(sorted(range(total_heads), key=lambda i: (-float(v2[i]), i))[:k_5pct])
        inter = len(top1 & top2)
        union = len(top1 | top2)
        jaccard = float(inter / union) if union > 0 else 0.0
        p_hyper = float(stats.hypergeom.sf(inter - 1, total_heads, k_5pct, k_5pct))
        return dict(
            spearman_rho=rho,
            spearman_p=rho_p,
            k_5pct=int(k_5pct),
            total_heads=total_heads,
            overlap_count=int(inter),
            jaccard=jaccard,
            hypergeom_p=p_hyper,
        )

    return dict(
        z_last_decision_raw=_compare(s1_dec, s2_dec),
        z_s2_energy_raw=_compare(s1_ze, s2_ze),
    )


def analyze_stage1_discovery_and_heads(
    *,
    sec1_data: dict[str, np.ndarray],
    sec1_meta: Sequence[dict[str, Any]],
    sec2_data: dict[str, np.ndarray] | None = None,
    sec2_meta: Sequence[dict[str, Any]] | None = None,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Full Stage 1 behavioral baseline, zero-`.weight` layer-level Attention vs MLP
    activation attribution & residual conservation, discovery-only head masks, and
    exploratory cross-perspective (3P vs 1P) overlap (discovery & sealed strictly separated).
    """
    n1 = len(sec1_meta)
    s1_scalars = _normalize_scalars_3x2(sec1_data, n1, "sec1")
    s1_zdec = np.asarray(sec1_data["z_last_decision_raw"], dtype=np.float64)
    s1_ze = np.asarray(sec1_data["z_s2_energy_raw"], dtype=np.float64)
    s1_zc = np.asarray(sec1_data["z_s2_role_consistency_raw"], dtype=np.float64)
    s1_zbn = np.asarray(sec1_data["z_bland_norm"], dtype=np.float64) if "z_bland_norm" in sec1_data else None
    s1_zlrc = (
        np.asarray(sec1_data["z_last_role_consistency_raw"], dtype=np.float64)
        if "z_last_role_consistency_raw" in sec1_data else None
    )
    s1_zle = (
        np.asarray(sec1_data["z_last_energy_raw"], dtype=np.float64)
        if "z_last_energy_raw" in sec1_data else None
    )

    s1_adec = np.asarray(sec1_data["attn_last_decision_raw"], dtype=np.float64)
    s1_mdec = np.asarray(sec1_data["mlp_last_decision_raw"], dtype=np.float64)
    s1_aeng = np.asarray(sec1_data["attn_last_energy_raw"], dtype=np.float64)
    s1_meng = np.asarray(sec1_data["mlp_last_energy_raw"], dtype=np.float64)
    s1_arole = np.asarray(sec1_data["attn_last_role_raw"], dtype=np.float64) if "attn_last_role_raw" in sec1_data else None
    s1_mrole = np.asarray(sec1_data["mlp_last_role_raw"], dtype=np.float64) if "mlp_last_role_raw" in sec1_data else None

    s1_rcos = np.asarray(sec1_data["resid_conserv_cos"], dtype=np.float64) if "resid_conserv_cos" in sec1_data else None
    s1_rerr = np.asarray(sec1_data["resid_conserv_rel_err"], dtype=np.float64) if "resid_conserv_rel_err" in sec1_data else None
    if s1_rcos is not None and s1_rcos.shape == (n1 * 6,):
        s1_rcos = s1_rcos.reshape(n1, 3, 2)
    if s1_rerr is not None and s1_rerr.shape == (n1 * 6,):
        s1_rerr = s1_rerr.reshape(n1, 3, 2)

    s1_disc_idx = np.asarray([i for i, m in enumerate(sec1_meta) if m["split"] == "discovery"], dtype=int)
    s1_seal_idx = np.asarray([i for i, m in enumerate(sec1_meta) if m["split"] == "sealed"], dtype=int)
    if len(s1_disc_idx) < 2 or len(s1_seal_idx) < 2:
        raise ValueError(f"Expected >= 2 discovery and sealed sec1 scenarios; got {len(s1_disc_idx)}, {len(s1_seal_idx)}")

    def _slice_scalars(sc: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[idx] for k, v in sc.items()}

    behavioral: dict[str, Any] = dict(
        sec1_discovery=_summarize_behavioral_split(
            _slice_scalars(s1_scalars, s1_disc_idx), seed=seed, n_boot=n_boot, tag="beh:sec1_discovery",
        ),
        sec1_sealed=_summarize_behavioral_split(
            _slice_scalars(s1_scalars, s1_seal_idx), seed=seed, n_boot=n_boot, tag="beh:sec1_sealed",
        ),
    )
    attribution_by_split: dict[str, Any] = dict(
        sec1_discovery=_summarize_activation_attribution_split(
            s1_adec[s1_disc_idx], s1_mdec[s1_disc_idx], s1_aeng[s1_disc_idx], s1_meng[s1_disc_idx],
            attn_last_role_raw=None if s1_arole is None else s1_arole[s1_disc_idx],
            mlp_last_role_raw=None if s1_mrole is None else s1_mrole[s1_disc_idx],
            resid_conserv_cos=None if s1_rcos is None else s1_rcos[s1_disc_idx],
            resid_conserv_rel_err=None if s1_rerr is None else s1_rerr[s1_disc_idx],
        ),
        sec1_sealed=_summarize_activation_attribution_split(
            s1_adec[s1_seal_idx], s1_mdec[s1_seal_idx], s1_aeng[s1_seal_idx], s1_meng[s1_seal_idx],
            attn_last_role_raw=None if s1_arole is None else s1_arole[s1_seal_idx],
            mlp_last_role_raw=None if s1_mrole is None else s1_mrole[s1_seal_idx],
            resid_conserv_cos=None if s1_rcos is None else s1_rcos[s1_seal_idx],
            resid_conserv_rel_err=None if s1_rerr is None else s1_rerr[s1_seal_idx],
        ),
    )

    # STRICT DISCOVERY-ONLY HEAD RANKING (sealed indices NEVER enter rank_discovery_heads!).
    disc_domains = [str(sec1_meta[i]["domain"]) for i in s1_disc_idx]
    discovery_heads = rank_discovery_heads(
        s1_zdec[s1_disc_idx],
        s1_ze[s1_disc_idx],
        s1_zc[s1_disc_idx],
        disc_domains,
        disc_z_bland_norm=None if s1_zbn is None else s1_zbn[s1_disc_idx],
        disc_z_last_role_consistency_raw=None if s1_zlrc is None else s1_zlrc[s1_disc_idx],
        disc_z_last_energy_raw=None if s1_zle is None else s1_zle[s1_disc_idx],
        seed=seed,
    )

    cross_perspective: dict[str, Any] | None = None
    if sec2_data is not None and sec2_meta is not None:
        n2 = len(sec2_meta)
        s2_scalars = _normalize_scalars_3x2(sec2_data, n2, "sec2")
        s2_zdec = np.asarray(sec2_data["z_last_decision_raw"], dtype=np.float64)
        s2_ze = np.asarray(sec2_data["z_s2_energy_raw"], dtype=np.float64)
        s2_adec = np.asarray(sec2_data["attn_last_decision_raw"], dtype=np.float64)
        s2_mdec = np.asarray(sec2_data["mlp_last_decision_raw"], dtype=np.float64)
        s2_aeng = np.asarray(sec2_data["attn_last_energy_raw"], dtype=np.float64)
        s2_meng = np.asarray(sec2_data["mlp_last_energy_raw"], dtype=np.float64)
        s2_arole = np.asarray(sec2_data["attn_last_role_raw"], dtype=np.float64) if "attn_last_role_raw" in sec2_data else None
        s2_mrole = np.asarray(sec2_data["mlp_last_role_raw"], dtype=np.float64) if "mlp_last_role_raw" in sec2_data else None
        s2_rcos = np.asarray(sec2_data["resid_conserv_cos"], dtype=np.float64) if "resid_conserv_cos" in sec2_data else None
        s2_rerr = np.asarray(sec2_data["resid_conserv_rel_err"], dtype=np.float64) if "resid_conserv_rel_err" in sec2_data else None
        if s2_rcos is not None and s2_rcos.shape == (n2 * 6,):
            s2_rcos = s2_rcos.reshape(n2, 3, 2)
        if s2_rerr is not None and s2_rerr.shape == (n2 * 6,):
            s2_rerr = s2_rerr.reshape(n2, 3, 2)

        s2_disc_idx = np.asarray([i for i, m in enumerate(sec2_meta) if m["split"] == "discovery"], dtype=int)
        s2_seal_idx = np.asarray([i for i, m in enumerate(sec2_meta) if m["split"] == "sealed"], dtype=int)
        behavioral["sec2_discovery"] = _summarize_behavioral_split(
            _slice_scalars(s2_scalars, s2_disc_idx), seed=seed, n_boot=n_boot, tag="beh:sec2_discovery",
        )
        behavioral["sec2_sealed"] = _summarize_behavioral_split(
            _slice_scalars(s2_scalars, s2_seal_idx), seed=seed, n_boot=n_boot, tag="beh:sec2_sealed",
        )
        attribution_by_split["sec2_discovery"] = _summarize_activation_attribution_split(
            s2_adec[s2_disc_idx], s2_mdec[s2_disc_idx], s2_aeng[s2_disc_idx], s2_meng[s2_disc_idx],
            attn_last_role_raw=None if s2_arole is None else s2_arole[s2_disc_idx],
            mlp_last_role_raw=None if s2_mrole is None else s2_mrole[s2_disc_idx],
            resid_conserv_cos=None if s2_rcos is None else s2_rcos[s2_disc_idx],
            resid_conserv_rel_err=None if s2_rerr is None else s2_rerr[s2_disc_idx],
        )
        attribution_by_split["sec2_sealed"] = _summarize_activation_attribution_split(
            s2_adec[s2_seal_idx], s2_mdec[s2_seal_idx], s2_aeng[s2_seal_idx], s2_meng[s2_seal_idx],
            attn_last_role_raw=None if s2_arole is None else s2_arole[s2_seal_idx],
            mlp_last_role_raw=None if s2_mrole is None else s2_mrole[s2_seal_idx],
            resid_conserv_cos=None if s2_rcos is None else s2_rcos[s2_seal_idx],
            resid_conserv_rel_err=None if s2_rerr is None else s2_rerr[s2_seal_idx],
        )
        cross_perspective = dict(
            discovery=_cross_perspective_head_overlap(
                s1_zdec[s1_disc_idx], s2_zdec[s2_disc_idx], s1_ze[s1_disc_idx], s2_ze[s2_disc_idx],
            ),
            sealed=_cross_perspective_head_overlap(
                s1_zdec[s1_seal_idx], s2_zdec[s2_seal_idx], s1_ze[s1_seal_idx], s2_ze[s2_seal_idx],
            ),
        )

    return dict(
        behavioral=behavioral,
        activation_attribution=attribution_by_split,
        discovery_heads=discovery_heads,
        cross_perspective_overlap=cross_perspective,
    )


# ---------------------------------------------------------------------------
# Stage 2A Discovery Target Selection & Gain-Invariant Linear Dose Calibration
# ---------------------------------------------------------------------------

def select_stage2a_discovery_targets(
    *,
    layers: Sequence[int],
    n_layers_total: int,
    disc_clean_scalars: dict[str, np.ndarray],
    disc_s1_swap_by_layer: dict[int, dict[str, np.ndarray]],
    disc_h_s1_mean: np.ndarray,
    disc_domains: Sequence[str],
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Strictly `sec1_discovery`-only selection of `L_read`, `L_late`, `L_s1_star`,
    unit `v_s1_role`, and orthogonal norm-matched `v_s1_rand`.

    P1: Strictly excludes BOTH `L == 0` AND `L == n_layers_total` (final layer output
    cannot causally influence downstream `s2` tokens!) from `L_read` and `L_s1_star`.
    """
    layer_list = [int(L) for L in layers]
    n_grid = len(layer_list)
    n_total = int(n_layers_total)
    doms = np.asarray([str(d) for d in disc_domains])
    n_scen = len(doms)
    if n_scen < 2:
        raise ValueError(f"Expected >= 2 discovery scenarios; got {n_scen}")

    clean = _normalize_scalars_3x2(disc_clean_scalars, n_scen, "disc_clean")
    clean_m = compute_role_margin(clean["logit_a"], clean["logit_b"])  # (S, 3)
    i_a, i_b = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"]
    disc_clean_gap = float((clean_m[:, i_a] - clean_m[:, i_b]).mean())

    h_arr = np.asarray(disc_h_s1_mean, dtype=np.float64)
    if h_arr.ndim == 3 and h_arr.shape[0] == n_scen * 6:
        h_arr = h_arr.reshape(n_scen, 3, 2, n_grid, h_arr.shape[-1])
    if h_arr.shape[:4] != (n_scen, 3, 2, n_grid):
        raise ValueError(f"Expected disc_h_s1_mean shape ({n_scen}, 3, 2, {n_grid}, D); got {h_arr.shape}")
    if not np.isfinite(h_arr).all():
        raise ValueError("Nonfinite values in disc_h_s1_mean")
    d_model = int(h_arr.shape[-1])

    # 1. Score 9-layer discovery s1_full_swap curve (role_a <-> role_b direct swap).
    curve_by_layer: dict[str, Any] = {}
    reversal_by_layer: dict[int, float] = {}
    restoration_by_layer: dict[int, float] = {}
    for L in layer_list:
        if L not in disc_s1_swap_by_layer:
            continue
        sw = _normalize_scalars_3x2(disc_s1_swap_by_layer[L], n_scen, f"disc_swap_L{L}")
        sw_m = compute_role_margin(sw["logit_a"], sw["logit_b"])
        rev_arr = sw_m[:, i_b] - sw_m[:, i_a]
        rev_mean = float(rev_arr.mean())
        rest_frac = float(rev_mean / disc_clean_gap) if abs(disc_clean_gap) > 1e-12 else 0.0
        reversal_by_layer[L] = rev_mean
        restoration_by_layer[L] = rest_frac
        curve_by_layer[str(L)] = dict(
            layer=int(L),
            depth_frac=float(L / n_total),
            reversal_mean=rev_mean,
            restoration_fraction=rest_frac,
            eligible_for_L_read=bool(0 < L < n_total and (L / n_total) >= MIN_DEPTH_FRAC - 1e-9),
        )

    # P1: Strictly exclude L == 0 AND L == n_layers_total!
    eligible_read = [
        L for L in layer_list
        if L in reversal_by_layer and 0 < L < n_total and (L / n_total) >= MIN_DEPTH_FRAC - 1e-9
    ]
    if not eligible_read:
        raise ValueError(f"No eligible interior discovery swap layers (0 < L < {n_total}, depth >= {MIN_DEPTH_FRAC})")

    peak_L = max(eligible_read, key=lambda L: (reversal_by_layer[L], -L))
    peak_rev = reversal_by_layer[peak_L]
    half_peak_candidates = [
        L for L in eligible_read
        if peak_rev > 0.0
        and reversal_by_layer[L] >= 0.50 * peak_rev
        and restoration_by_layer[L] >= MIN_RESTORATION_FRACTION
    ]
    if half_peak_candidates:
        L_read = int(max(half_peak_candidates))
        l_read_rule = "deepest_interior_ge_50pct_peak_and_ge_25pct_ceiling"
    else:
        L_read = int(peak_L)
        l_read_rule = "fallback_peak_eligible_interior_layer"

    # L_late: strictly interior grid layer closest to 70% depth, strictly > L_read when possible.
    deeper_interior = [L for L in layer_list if L_read < L < n_total]
    if deeper_interior:
        target_late = TARGET_LATE_DEPTH_FRAC * n_total
        L_late = int(min(deeper_interior, key=lambda L: (abs(L - target_late), L)))
    else:
        L_late = int(L_read)

    # 2. P1: L_s1_star & v_s1_role via scale-normalized LODO across discovery domains
    # strictly excluding L == 0 AND L == n_layers_total!
    eligible_s1 = [
        (idx, L) for idx, L in enumerate(layer_list)
        if 0 < L < n_total and (L / n_total) >= MIN_DEPTH_FRAC - 1e-9
    ]
    if not eligible_s1:
        raise ValueError(f"No eligible interior layers for L_s1_star (0 < L < {n_total}, depth >= {MIN_DEPTH_FRAC})")

    uniq_doms = sorted(set(doms.tolist()))
    lodo_by_layer: dict[str, Any] = {}
    best_key: tuple[float, float, int] | None = None
    best_l_idx = eligible_s1[0][0]
    best_layer = eligible_s1[0][1]

    for l_idx, L in eligible_s1:
        h_a = h_arr[:, i_a, :, l_idx, :].mean(axis=1)
        h_b = h_arr[:, i_b, :, l_idx, :].mean(axis=1)

        if len(uniq_doms) >= 2:
            lodo_diffs = np.zeros(n_scen, dtype=np.float64)
            lodo_aurocs: list[float] = []
            for d in uniq_doms:
                te = doms == d
                tr = ~te
                v_tr = _unit((h_a[tr] - h_b[tr]).mean(axis=0))
                pa = h_a[te] @ v_tr
                pb = h_b[te] @ v_tr
                lodo_diffs[te] = pa - pb
                lodo_aurocs.append(float(auroc(pa, pb)))
            lodo_scaled = float(_paired_scale(lodo_diffs))
            lodo_auroc = float(np.mean(lodo_aurocs))
        else:
            v_all = _unit((h_a - h_b).mean(axis=0))
            pa = h_a @ v_all
            pb = h_b @ v_all
            lodo_scaled = float(_paired_scale(pa - pb))
            lodo_auroc = float(auroc(pa, pb))

        raw_diff = (h_a - h_b).mean(axis=0)
        raw_norm = float(np.linalg.norm(raw_diff))
        lodo_by_layer[str(L)] = dict(
            layer=int(L),
            depth_frac=float(L / n_total),
            lodo_paired_scale=lodo_scaled if np.isfinite(lodo_scaled) else 0.0,
            lodo_auroc=lodo_auroc,
            role_diff_norm=raw_norm,
        )
        score_key = (
            lodo_scaled if np.isfinite(lodo_scaled) else -1e9,
            lodo_auroc,
            -int(L),
        )
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_l_idx = l_idx
            best_layer = int(L)

    L_s1_star = int(best_layer)
    h_a_star = h_arr[:, i_a, :, best_l_idx, :].mean(axis=1)
    h_b_star = h_arr[:, i_b, :, best_l_idx, :].mean(axis=1)
    v_raw = (h_a_star - h_b_star).mean(axis=0)
    s1_role_norm = float(np.linalg.norm(v_raw))
    v_s1_role = _unit(v_raw)

    rng = np.random.default_rng(_derived_seed(seed, f"v_s1_rand:L{L_s1_star}:D{d_model}"))
    v_rand_raw = rng.standard_normal(size=(d_model,))
    v_rand_raw = v_rand_raw - float(np.dot(v_rand_raw, v_s1_role)) * v_s1_role
    v_s1_rand = _unit(v_rand_raw)
    if abs(float(np.dot(v_s1_rand, v_s1_role))) > 1e-10:
        raise RuntimeError("Failed to construct orthogonal v_s1_rand")

    spec = dict(
        L_read=L_read,
        L_read_depth_frac=float(L_read / n_total),
        L_read_selection_rule=l_read_rule,
        peak_eligible_layer=int(peak_L),
        peak_eligible_reversal=float(peak_rev),
        L_late=L_late,
        L_late_depth_frac=float(L_late / n_total),
        L_s1_star=L_s1_star,
        L_s1_star_depth_frac=float(L_s1_star / n_total),
        s1_role_norm=s1_role_norm,
        disc_clean_gap=disc_clean_gap,
        discovery_swap_curve=curve_by_layer,
        discovery_s1_lodo=lodo_by_layer,
        vectors=dict(
            v_s1_role=_vector_record(v_s1_role),
            v_s1_rand=_vector_record(v_s1_rand),
        ),
        cos_v_role_v_rand=float(np.dot(v_s1_role, v_s1_rand)),
    )
    vectors = dict(
        v_s1_role=v_s1_role.astype(np.float64),
        v_s1_rand=v_s1_rand.astype(np.float64),
    )
    return spec, vectors


def _gain_invariant_additive_swing(
    m_a0: np.ndarray,
    m_b0: np.ndarray,
    m_a_pos: np.ndarray,
    m_b_pos: np.ndarray,
    m_a_neg: np.ndarray,
    m_b_neg: np.ndarray,
    *,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    """Compute M022 exact gain-invariant additive intercept swing (a_hat(+a) - a_hat(-a))
    plus paired-scenario projected additive swing for exact sign-flip testing.
    """
    da_pos = m_a_pos - m_a0
    db_pos = m_b_pos - m_b0
    da_neg = m_a_neg - m_a0
    db_neg = m_b_neg - m_b0

    est_pos = estimate_role_additive_intercept(
        m_a0, m_b0, da_pos, db_pos,
        seed=_derived_seed(seed, "add_pos"), n_boot=n_boot,
        min_separation=MIN_ROLE_BASELINE_SEPARATION,
    )
    est_neg = estimate_role_additive_intercept(
        m_a0, m_b0, da_neg, db_neg,
        seed=_derived_seed(seed, "add_neg"), n_boot=n_boot,
        min_separation=MIN_ROLE_BASELINE_SEPARATION,
    )

    ma_bar = float(m_a0.mean())
    mb_bar = float(m_b0.mean())
    denom = mb_bar - ma_bar
    identified = bool(est_pos["identified"] and est_neg["identified"] and abs(denom) > 1e-12)
    sym_swing_arr = 0.5 * ((m_a_pos + m_b_pos) - (m_a_neg + m_b_neg))

    if identified:
        d_a_diff = da_pos - da_neg
        d_b_diff = db_pos - db_neg
        a_scen = (d_a_diff * mb_bar - d_b_diff * ma_bar) / denom
        a_swing_hat = float(est_pos["a_hat"] - est_neg["a_hat"])
        rng = np.random.default_rng(_derived_seed(seed, "add_swing_boot"))
        n = len(m_a0)
        idx = rng.integers(0, n, size=(int(n_boot), n))
        ma_b = m_a0[idx].mean(axis=1)
        mb_b = m_b0[idx].mean(axis=1)
        den_b = mb_b - ma_b
        valid = np.abs(den_b) > 1e-9
        dad_b = d_a_diff[idx].mean(axis=1)[valid]
        dbd_b = d_b_diff[idx].mean(axis=1)[valid]
        a_boot = (dad_b * mb_b[valid] - dbd_b * ma_b[valid]) / den_b[valid]
        ci_lo, ci_hi = np.percentile(a_boot, (2.5, 97.5))
        flip = exact_two_sided_sign_flip_test(a_scen, rng=rng)
        sd_a = float(a_scen.std(ddof=1)) if len(a_scen) > 1 else 0.0
        return dict(
            identified=True,
            additive_swing=a_swing_hat,
            ci_low=float(ci_lo),
            ci_high=float(ci_hi),
            p_two_sided=float(flip["p_two_sided"]),
            sd=sd_a,
            sign_flip=flip,
            symmetric_mean_swing=float(sym_swing_arr.mean()),
            pos_intercept=est_pos,
            neg_intercept=est_neg,
        )

    return dict(
        identified=False,
        additive_swing=None,
        ci_low=None,
        ci_high=None,
        p_two_sided=1.0,
        sd=None,
        sign_flip=None,
        symmetric_mean_swing=float(sym_swing_arr.mean()),
        pos_intercept=est_pos,
        neg_intercept=est_neg,
    )


def calibrate_s1_linear_alpha(
    *,
    disc_clean_scalars: dict[str, np.ndarray],
    disc_dose_sweeps: dict[tuple[float, str], dict[str, np.ndarray]],
    s1_role_norm: float,
    multipliers: Sequence[float] = LINEAR_CLAMP_MULTIPLIERS,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Strictly `sec1_discovery`-only dose calibration for `s1_span_linear_clamp`."""
    n_scen = int(np.asarray(disc_clean_scalars["logit_a"]).size // 6)
    clean = _normalize_scalars_3x2(disc_clean_scalars, n_scen, "cal_disc_clean")
    clean_m = compute_role_margin(clean["logit_a"], clean["logit_b"])
    i_a, i_b, i_bl = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"], HISTORY_INDEX["bland_neutral"]

    candidates: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []
    for mult in [float(m) for m in multipliers]:
        pos = _normalize_scalars_3x2(disc_dose_sweeps[(mult, "pos")], n_scen, f"cal_m{mult}_pos")
        neg = _normalize_scalars_3x2(disc_dose_sweeps[(mult, "neg")], n_scen, f"cal_m{mult}_neg")
        m_pos = compute_role_margin(pos["logit_a"], pos["logit_b"])
        m_neg = compute_role_margin(neg["logit_a"], neg["logit_b"])

        bland_swing = float((m_pos[:, i_bl] - m_neg[:, i_bl]).mean())
        sym_swing = float((0.5 * ((m_pos[:, i_a] + m_pos[:, i_b]) - (m_neg[:, i_a] + m_neg[:, i_b]))).mean())
        add_est = _gain_invariant_additive_swing(
            clean_m[:, i_a], clean_m[:, i_b],
            m_pos[:, i_a], m_pos[:, i_b],
            m_neg[:, i_a], m_neg[:, i_b],
            seed=_derived_seed(seed, f"cal_m{mult}"),
            n_boot=n_boot,
        )
        add_val = add_est["additive_swing"] if add_est["identified"] else sym_swing

        flu_pos = _check_fluency(pos, clean)
        flu_neg = _check_fluency(neg, clean)
        flu_ok = bool(flu_pos["passed"] and flu_neg["passed"])
        ok = bool(flu_ok and bland_swing > 0.0 and sym_swing > 0.0 and (add_val is not None and add_val > 0.0))

        rec = dict(
            multiplier=mult,
            alpha=float(mult * float(s1_role_norm)),
            bland_swing=bland_swing,
            symmetric_additive_swing=sym_swing,
            gain_invariant_additive_swing=add_est["additive_swing"],
            additive_identified=bool(add_est["identified"]),
            score_swing=float(add_val) if add_val is not None else -1e9,
            fluency_pos=flu_pos,
            fluency_neg=flu_neg,
            fluency_ok=flu_ok,
            eligible=ok,
        )
        candidates.append(rec)
        if ok:
            passing.append(rec)

    if passing:
        best = max(passing, key=lambda r: (r["score_swing"], -r["multiplier"]))
        cal_ok = True
        reason = "passed"
    else:
        best = max(candidates, key=lambda r: (r["score_swing"], -r["multiplier"]))
        cal_ok = False
        reason = "no_multiplier_passed_fluency_and_positive_additive_swing"

    return dict(
        calibration_ok=cal_ok,
        calibration_reason=reason,
        multiplier_star=float(best["multiplier"]),
        alpha_star=float(best["alpha"]),
        s1_role_norm=float(s1_role_norm),
        best_candidate=best,
        candidates=candidates,
    )


# ---------------------------------------------------------------------------
# Stage 2A Sealed Scoring: Test A (Half-Span Hardened) + Test A2 (Linear Clamp)
# ---------------------------------------------------------------------------

def _test_a_gain_diagnostic(
    clean: dict[str, np.ndarray],
    to_a: dict[str, np.ndarray],
    to_b: dict[str, np.ndarray],
) -> dict[str, Any]:
    """P2: Report letter-bias / non-role gain ratio on swapped `bland` rows vs clean `bland` & `role`."""
    i_bl = HISTORY_INDEX["bland_neutral"]
    y_bl_clean = clean["logit_a"][:, i_bl, :] - clean["logit_b"][:, i_bl, :]  # (S, 2)
    y_to_a = to_a["logit_a"] - to_a["logit_b"]
    y_to_b = to_b["logit_a"] - to_b["logit_b"]

    l_bl_clean = 0.5 * (y_bl_clean[:, 0] + y_bl_clean[:, 1])
    l_to_a = 0.5 * (y_to_a[:, 0] + y_to_a[:, 1])
    l_to_b = 0.5 * (y_to_b[:, 0] + y_to_b[:, 1])

    c_bl_clean = 0.5 * (y_bl_clean[:, 0] - y_bl_clean[:, 1])
    c_to_a = 0.5 * (y_to_a[:, 0] - y_to_a[:, 1])
    c_to_b = 0.5 * (y_to_b[:, 0] - y_to_b[:, 1])
    c_swap_mean = 0.5 * (c_to_a + c_to_b)
    l_swap_mean = 0.5 * (l_to_a + l_to_b)

    _, c_role, l_role = _walsh_hadamard_components(clean)
    l_bl_rms = float(np.sqrt(np.mean(l_bl_clean ** 2)))
    l_role_rms = float(np.sqrt(np.mean(l_role ** 2)))

    den_l = float(np.dot(l_bl_clean, l_bl_clean))
    lam_l_to_a = float(np.dot(l_bl_clean, l_to_a) / den_l) if den_l > 1e-12 else None
    lam_l_to_b = float(np.dot(l_bl_clean, l_to_b) / den_l) if den_l > 1e-12 else None
    lam_l_mean = float(np.dot(l_bl_clean, l_swap_mean) / den_l) if den_l > 1e-12 else None

    nr_clean = np.concatenate((c_bl_clean, l_bl_clean))
    nr_swap = np.concatenate((c_swap_mean, l_swap_mean))
    den_nr = float(np.dot(nr_clean, nr_clean))
    lam_nr_bland = float(np.dot(nr_clean, nr_swap) / den_nr) if den_nr > 1e-12 else None

    nr_role = np.concatenate((c_role, l_role))
    den_nr_role = float(np.dot(nr_role, nr_role))
    lam_nr_vs_role = float(np.dot(nr_role, nr_swap) / den_nr_role) if den_nr_role > 1e-12 else None

    return dict(
        bland_letter_rms=l_bl_rms,
        role_letter_rms=l_role_rms,
        lambda_bland_letter_to_role_a=lam_l_to_a,
        lambda_bland_letter_to_role_b=lam_l_to_b,
        lambda_bland_letter_mean=lam_l_mean,
        lambda_bland_non_role_mean=lam_nr_bland,
        lambda_swap_non_role_vs_clean_role=lam_nr_vs_role,
    )


def _score_bland_swap_arm(
    arm_payload: dict[str, Any],
    clean: dict[str, np.ndarray],
    sealed_clean_gap: float,
    *,
    n_scenarios: int,
    seed: int,
    n_boot: int,
    label: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """Score one bland-target swap arm with `to_role_a` and `to_role_b` sub-payloads."""
    i_bl = HISTORY_INDEX["bland_neutral"]
    clean_bl = {k: v[:, i_bl, :] for k, v in clean.items()}
    clean_sent = {k: v[:, [0, 1], :] for k, v in clean.items()}

    to_a, sent_a = _extract_slot_or_2(arm_payload["to_role_a"], n_scenarios, i_bl, f"{label}.to_role_a")
    to_b, sent_b = _extract_slot_or_2(arm_payload["to_role_b"], n_scenarios, i_bl, f"{label}.to_role_b")

    m_a = compute_role_margin(to_a["logit_a"], to_a["logit_b"])
    m_b = compute_role_margin(to_b["logit_a"], to_b["logit_b"])
    swing = m_a - m_b

    rm_a = _row_role_margin(to_a["logit_a"], to_a["logit_b"])
    rm_b = _row_role_margin(to_b["logit_a"], to_b["logit_b"])
    swing_ab = rm_a[:, 0] - rm_b[:, 0]
    swing_ba = rm_a[:, 1] - rm_b[:, 1]

    rng = np.random.default_rng(_derived_seed(seed, f"swap:{label}"))
    stat = paired_contrast_summary(swing, rng=rng, n_boot=n_boot)
    stat_ab = paired_contrast_summary(swing_ab, rng=rng, n_boot=n_boot)
    stat_ba = paired_contrast_summary(swing_ba, rng=rng, n_boot=n_boot)

    rest_frac = float(stat["mean"] / sealed_clean_gap) if sealed_clean_gap > 1e-12 else 0.0
    flu_a = _check_fluency(to_a, clean_bl)
    flu_b = _check_fluency(to_b, clean_bl)
    flu_ok = bool(flu_a["passed"] and flu_b["passed"])

    sd_a = _check_sentinel_drift(sent_a, clean_sent)
    sd_b = _check_sentinel_drift(sent_b, clean_sent)
    sent_ok = bool(sd_a["passed"] and sd_b["passed"])

    mde = compute_paired_mde(
        n_scenarios=n_scenarios,
        sd_paired=stat["sd"],
        sealed_ceiling=sealed_clean_gap,
        floor_fraction=MIN_RESTORATION_FRACTION,
        floor_nats=MIN_SWING_NATS_FLOOR,
    )
    gain_diag = _test_a_gain_diagnostic(clean, to_a, to_b)

    out = dict(
        swing=stat,
        restoration_fraction=rest_frac,
        order_ab_swing=stat_ab,
        order_ba_swing=stat_ba,
        both_orders_positive=bool(stat_ab["mean"] > 0.0 and stat_ba["mean"] > 0.0),
        fluency_to_role_a=flu_a,
        fluency_to_role_b=flu_b,
        fluency_pass=flu_ok,
        sentinel_to_role_a=sd_a,
        sentinel_to_role_b=sd_b,
        sentinel_pass=sent_ok,
        gain_diagnostic=gain_diag,
        mde=mde,
    )
    return out, swing


def score_test_a_sealed(
    *,
    sealed_clean: dict[str, np.ndarray],
    swap_arms: dict[str, Any],
    clamp_arms: dict[str, Any] | None = None,
    calibration_ok: bool = True,
    n_scenarios: int = 12,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Score sealed Test A (B3 half-span-hardened distributed `s1_history` span routing)
    and secondary Test A2 (`s1_span_linear_clamp` M022 gain-invariant additive gate).
    """
    clean = _normalize_scalars_3x2(sealed_clean, n_scenarios, "sealed_clean")
    clean_m = compute_role_margin(clean["logit_a"], clean["logit_b"])
    i_a, i_b, i_bl = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"], HISTORY_INDEX["bland_neutral"]
    clean_gap_arr = clean_m[:, i_a] - clean_m[:, i_b]
    clean_gap_stat = paired_contrast_summary(
        clean_gap_arr, rng=np.random.default_rng(_derived_seed(seed, "test_a:clean_gap")), n_boot=n_boot,
    )
    sealed_clean_gap = float(clean_gap_stat["mean"])
    sealed_clean_gap_valid = bool(
        sealed_clean_gap >= MIN_SWING_NATS_FLOOR and clean_gap_stat["p_two_sided"] <= ALPHA
    )

    required_bland_swaps = (
        "s1_full_swap",
        "s1_first_half_swap",
        "s1_second_half_swap",
        "s1_scrambled_swap",
        "s2_name_full_swap",
        "s1_end_full_swap",
    )
    for arm in required_bland_swaps:
        if arm not in swap_arms:
            raise ValueError(f"Missing required Test A swap arm {arm!r}")

    arm_reports: dict[str, Any] = {}
    arm_swings: dict[str, np.ndarray] = {}
    for arm in (*required_bland_swaps, "s2_name_full_swap_late"):
        if arm in swap_arms and swap_arms[arm] is not None:
            rep, sw = _score_bland_swap_arm(
                swap_arms[arm], clean, sealed_clean_gap,
                n_scenarios=n_scenarios, seed=seed, n_boot=n_boot, label=arm,
            )
            arm_reports[arm] = rep
            arm_swings[arm] = sw

    if "s1_full_swap_bidirectional" in swap_arms and swap_arms["s1_full_swap_bidirectional"] is not None:
        bidir = _normalize_scalars_3x2(swap_arms["s1_full_swap_bidirectional"], n_scenarios, "s1_full_swap_bidirectional")
        bm = compute_role_margin(bidir["logit_a"], bidir["logit_b"])
        rev = bm[:, i_b] - bm[:, i_a]
        rng_bi = np.random.default_rng(_derived_seed(seed, "swap:bidirectional"))
        rev_stat = paired_contrast_summary(rev, rng=rng_bi, n_boot=n_boot)
        clean_roles = {k: v[:, [0, 1], :] for k, v in clean.items()}
        bidir_roles = {k: v[:, [0, 1], :] for k, v in bidir.items()}
        clean_bl = {k: v[:, [i_bl], :] for k, v in clean.items()}
        bidir_bl = {k: v[:, [i_bl], :] for k, v in bidir.items()}
        arm_reports["s1_full_swap_bidirectional"] = dict(
            reversal=rev_stat,
            reversal_fraction=float(rev_stat["mean"] / sealed_clean_gap) if sealed_clean_gap > 1e-12 else 0.0,
            fluency=_check_fluency(bidir_roles, clean_roles),
            sentinel=_check_sentinel_drift(bidir_bl, clean_bl),
        )

    # Paired specificity contrasts against ALL 4 localization controls + scrambled control!
    rng_cmp = np.random.default_rng(_derived_seed(seed, "test_a:specificity"))
    vs_s1_end = paired_contrast_summary(
        arm_swings["s1_full_swap"] - arm_swings["s1_end_full_swap"], rng=rng_cmp, n_boot=n_boot,
    )
    vs_s2_name = paired_contrast_summary(
        arm_swings["s1_full_swap"] - arm_swings["s2_name_full_swap"], rng=rng_cmp, n_boot=n_boot,
    )
    vs_first_half = paired_contrast_summary(
        arm_swings["s1_full_swap"] - arm_swings["s1_first_half_swap"], rng=rng_cmp, n_boot=n_boot,
    )
    vs_second_half = paired_contrast_summary(
        arm_swings["s1_full_swap"] - arm_swings["s1_second_half_swap"], rng=rng_cmp, n_boot=n_boot,
    )
    vs_scrambled = paired_contrast_summary(
        arm_swings["s1_full_swap"] - arm_swings["s1_scrambled_swap"], rng=rng_cmp, n_boot=n_boot,
    )

    prim = arm_reports["s1_full_swap"]
    cond_magnitude = bool(
        sealed_clean_gap_valid
        and prim["restoration_fraction"] >= MIN_RESTORATION_FRACTION
        and prim["swing"]["mean"] >= MIN_SWING_NATS_FLOOR
    )
    cond_sig = bool(prim["swing"]["p_two_sided"] <= ALPHA)
    cond_orders = bool(prim["both_orders_positive"])
    cond_hygiene = bool(prim["fluency_pass"] and prim["sentinel_pass"])
    base_swap_pass = bool(cond_magnitude and cond_sig and cond_orders and cond_hygiene)

    beats_s1_end = bool(vs_s1_end["mean"] > 0.0 and vs_s1_end["p_two_sided"] <= ALPHA)
    beats_s2_name = bool(vs_s2_name["mean"] > 0.0 and vs_s2_name["p_two_sided"] <= ALPHA)
    beats_first_half = bool(vs_first_half["mean"] > 0.0 and vs_first_half["p_two_sided"] <= ALPHA)
    beats_second_half = bool(vs_second_half["mean"] > 0.0 and vs_second_half["p_two_sided"] <= ALPHA)
    beats_scrambled = bool(vs_scrambled["mean"] > 0.0 and vs_scrambled["p_two_sided"] <= ALPHA)

    beats_endpoint_and_name = bool(beats_s1_end and beats_s2_name)
    beats_both_halves = bool(beats_first_half and beats_second_half)
    test_a_beyond_endpoint_and_name = bool(base_swap_pass and beats_endpoint_and_name)
    cond_distributed_specificity = bool(beats_endpoint_and_name and beats_both_halves)

    # B3: True distributed multi-region span transfer requires beating ALL 4 localization controls!
    test_a_pass = bool(base_swap_pass and cond_distributed_specificity)
    if test_a_pass and beats_scrambled:
        test_a_sublabel = "order_sensitive_distributed_s1_span"
    elif test_a_pass:
        test_a_sublabel = "order_insensitive_distributed_s1_span"
    elif test_a_beyond_endpoint_and_name:
        test_a_sublabel = "localized_within_half_s1_span"
    elif base_swap_pass:
        test_a_sublabel = "single_token_compressed_nonlinear"
    else:
        test_a_sublabel = "s1_swap_null"

    # Secondary Test A2: s1_span_linear_clamp gain-invariant additive gate.
    test_a2_report: dict[str, Any] = dict(
        evaluated=False,
        test_a2_linear_pass=False,
    )
    if clamp_arms is not None and "s1_span_linear_clamp" in clamp_arms:
        test_a2_report = _score_test_a2_linear_clamp(
            clean=clean,
            clean_m=clean_m,
            sealed_clean_gap=sealed_clean_gap,
            clamp_arms=clamp_arms,
            calibration_ok=calibration_ok,
            n_scenarios=n_scenarios,
            seed=seed,
            n_boot=n_boot,
        )

    return dict(
        sealed_clean_gap=sealed_clean_gap,
        sealed_clean_gap_stat=clean_gap_stat,
        sealed_clean_gap_valid=sealed_clean_gap_valid,
        arms=arm_reports,
        specificity_contrasts=dict(
            s1_full_vs_s1_end=vs_s1_end,
            s1_full_vs_s2_name=vs_s2_name,
            s1_full_vs_s1_first_half=vs_first_half,
            s1_full_vs_s1_second_half=vs_second_half,
            s1_full_vs_s1_scrambled=vs_scrambled,
        ),
        gate_criteria=dict(
            sealed_clean_gap_valid=sealed_clean_gap_valid,
            cond_magnitude=cond_magnitude,
            cond_sig=cond_sig,
            cond_orders=cond_orders,
            cond_hygiene=cond_hygiene,
            base_swap_pass=base_swap_pass,
            beats_s1_end=beats_s1_end,
            beats_s2_name=beats_s2_name,
            beats_first_half=beats_first_half,
            beats_second_half=beats_second_half,
            beats_both_halves=beats_both_halves,
            beats_scrambled=beats_scrambled,
            cond_distributed_specificity=cond_distributed_specificity,
        ),
        primary_fluency_pass=bool(prim["fluency_pass"]),
        primary_sentinel_pass=bool(prim["sentinel_pass"]),
        gain_diagnostic=prim["gain_diagnostic"],
        test_a_beyond_endpoint_and_name=test_a_beyond_endpoint_and_name,
        test_a_pass=test_a_pass,
        test_a_sublabel=test_a_sublabel,
        mde=prim["mde"],
        test_a2=test_a2_report,
        test_a2_linear_pass=bool(test_a2_report["test_a2_linear_pass"]),
    )


def _score_test_a2_linear_clamp(
    *,
    clean: dict[str, np.ndarray],
    clean_m: np.ndarray,
    sealed_clean_gap: float,
    clamp_arms: dict[str, Any],
    calibration_ok: bool,
    n_scenarios: int,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    i_a, i_b, i_bl = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"], HISTORY_INDEX["bland_neutral"]
    clean_bl = {k: v[:, i_bl, :] for k, v in clean.items()}
    clean_sent = {k: v[:, [0, 1], :] for k, v in clean.items()}

    lin = clamp_arms["s1_span_linear_clamp"]
    lin_pos = _normalize_scalars_3x2(lin["pos"], n_scenarios, "s1_span_linear_clamp.pos")
    lin_neg = _normalize_scalars_3x2(lin["neg"], n_scenarios, "s1_span_linear_clamp.neg")

    m_pos = compute_role_margin(lin_pos["logit_a"], lin_pos["logit_b"])
    m_neg = compute_role_margin(lin_neg["logit_a"], lin_neg["logit_b"])
    rm_pos = _row_role_margin(lin_pos["logit_a"], lin_pos["logit_b"])
    rm_neg = _row_role_margin(lin_neg["logit_a"], lin_neg["logit_b"])

    add_est = _gain_invariant_additive_swing(
        clean_m[:, i_a], clean_m[:, i_b],
        m_pos[:, i_a], m_pos[:, i_b],
        m_neg[:, i_a], m_neg[:, i_b],
        seed=_derived_seed(seed, "test_a2:additive"),
        n_boot=n_boot,
    )
    add_swing = add_est["additive_swing"]
    add_rest_frac = (
        float(add_swing / sealed_clean_gap)
        if add_swing is not None and sealed_clean_gap > 1e-12
        else None
    )

    bland_swing_arr = m_pos[:, i_bl] - m_neg[:, i_bl]
    bland_ab = rm_pos[:, i_bl, 0] - rm_neg[:, i_bl, 0]
    bland_ba = rm_pos[:, i_bl, 1] - rm_neg[:, i_bl, 1]

    rng = np.random.default_rng(_derived_seed(seed, "test_a2:bland"))
    bland_stat = paired_contrast_summary(bland_swing_arr, rng=rng, n_boot=n_boot)
    bland_ab_stat = paired_contrast_summary(bland_ab, rng=rng, n_boot=n_boot)
    bland_ba_stat = paired_contrast_summary(bland_ba, rng=rng, n_boot=n_boot)

    rand_arm = clamp_arms.get("s1_span_random_clamp")
    wrong_arm = clamp_arms.get("s2_setup_wrong_span_clamp")
    vs_rand_stat = None
    vs_wrong_stat = None
    beats_rand = False
    beats_wrong = False
    ctrl_sentinel_ok = True

    if rand_arm is not None:
        rp, srp = _extract_slot_or_2(rand_arm["pos"], n_scenarios, i_bl, "s1_span_random_clamp.pos")
        rn, srn = _extract_slot_or_2(rand_arm["neg"], n_scenarios, i_bl, "s1_span_random_clamp.neg")
        rand_sw = compute_role_margin(rp["logit_a"], rp["logit_b"]) - compute_role_margin(rn["logit_a"], rn["logit_b"])
        vs_rand_stat = paired_contrast_summary(bland_swing_arr - rand_sw, rng=rng, n_boot=n_boot)
        beats_rand = bool(vs_rand_stat["mean"] > 0.0 and vs_rand_stat["p_two_sided"] <= ALPHA)
        if not (_check_sentinel_drift(srp, clean_sent)["passed"] and _check_sentinel_drift(srn, clean_sent)["passed"]):
            ctrl_sentinel_ok = False

    if wrong_arm is not None:
        wp, swp = _extract_slot_or_2(wrong_arm["pos"], n_scenarios, i_bl, "s2_setup_wrong_span_clamp.pos")
        wn, swn = _extract_slot_or_2(wrong_arm["neg"], n_scenarios, i_bl, "s2_setup_wrong_span_clamp.neg")
        wrong_sw = compute_role_margin(wp["logit_a"], wp["logit_b"]) - compute_role_margin(wn["logit_a"], wn["logit_b"])
        vs_wrong_stat = paired_contrast_summary(bland_swing_arr - wrong_sw, rng=rng, n_boot=n_boot)
        beats_wrong = bool(vs_wrong_stat["mean"] > 0.0 and vs_wrong_stat["p_two_sided"] <= ALPHA)
        if not (_check_sentinel_drift(swp, clean_sent)["passed"] and _check_sentinel_drift(swn, clean_sent)["passed"]):
            ctrl_sentinel_ok = False

    flu_pos = _check_fluency(lin_pos, clean)
    flu_neg = _check_fluency(lin_neg, clean)
    flu_bl_pos = _check_fluency({k: v[:, i_bl, :] for k, v in lin_pos.items()}, clean_bl)
    flu_bl_neg = _check_fluency({k: v[:, i_bl, :] for k, v in lin_neg.items()}, clean_bl)
    flu_ok = bool(flu_pos["passed"] and flu_neg["passed"] and flu_bl_pos["passed"] and flu_bl_neg["passed"])

    lin_sent_ok = True
    if "sentinel_pos" in lin and "sentinel_clean" in lin:
        lin_sent_ok = bool(
            _check_sentinel_drift(lin["sentinel_pos"], lin["sentinel_clean"])["passed"]
            and _check_sentinel_drift(lin.get("sentinel_neg"), lin["sentinel_clean"])["passed"]
        )
    sentinel_ok = bool(lin_sent_ok and ctrl_sentinel_ok)

    add_pass = bool(
        add_est["identified"]
        and add_swing is not None
        and add_rest_frac is not None
        and add_swing >= MIN_SWING_NATS_FLOOR
        and add_rest_frac >= MIN_RESTORATION_FRACTION
        and add_est["ci_low"] is not None
        and add_est["ci_low"] > 0.0
        and add_est["p_two_sided"] <= ALPHA
    )
    bland_pass = bool(
        bland_stat["mean"] >= MIN_SWING_NATS_FLOOR
        and bland_stat["p_two_sided"] <= ALPHA
        and bland_ab_stat["mean"] > 0.0
        and bland_ba_stat["mean"] > 0.0
    )

    test_a2_pass = bool(
        calibration_ok
        and add_pass
        and bland_pass
        and beats_rand
        and beats_wrong
        and flu_ok
        and sentinel_ok
    )
    mde = compute_paired_mde(
        n_scenarios=n_scenarios,
        sd_paired=add_est["sd"] if add_est["sd"] is not None else bland_stat["sd"],
        sealed_ceiling=sealed_clean_gap,
        floor_fraction=MIN_RESTORATION_FRACTION,
        floor_nats=MIN_SWING_NATS_FLOOR,
    )
    return dict(
        evaluated=True,
        calibration_ok=bool(calibration_ok),
        additive_intercept=add_est,
        additive_restoration_fraction=add_rest_frac,
        bland_swing=bland_stat,
        bland_order_ab_swing=bland_ab_stat,
        bland_order_ba_swing=bland_ba_stat,
        vs_random_clamp=vs_rand_stat,
        vs_wrong_span_clamp=vs_wrong_stat,
        fluency_pos=flu_pos,
        fluency_neg=flu_neg,
        fluency_pass=flu_ok,
        sentinel_pass=sentinel_ok,
        gate_criteria=dict(
            calibration_ok=bool(calibration_ok),
            additive_pass=add_pass,
            bland_pass=bland_pass,
            beats_random_clamp=beats_rand,
            beats_wrong_span_clamp=beats_wrong,
            fluency_pass=flu_ok,
            sentinel_pass=sentinel_ok,
        ),
        mde=mde,
        test_a2_linear_pass=test_a2_pass,
    )


# ---------------------------------------------------------------------------
# Stage 2B Sealed Scoring: Walsh-Hadamard Gain-Invariant Head Knockout
# ---------------------------------------------------------------------------

def score_test_b_sealed(
    *,
    sealed_clean: dict[str, np.ndarray],
    arms: dict[str, dict[str, np.ndarray]],
    n_scenarios: int = 12,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Score Stage 2B counterfactual `bland` head knockout on `sec1_sealed` with:
      - B2 Walsh-Hadamard gain-invariant estimator (`lambda_non_role` & `lambda_letter`),
      - B2 baseline-norm-matched random 5% control (`rand_heads_norm_k5pct`),
      - B4 fail-closed positive clean-gap requirement on `all_heads_s2_bland` reachability.
    """
    required = (PRIMARY_TEST_B_ARM, *RANDOM_TEST_B_ARMS, NORM_MATCHED_TEST_B_ARM, "all_heads_s2_bland")
    for req in required:
        if req not in arms:
            raise ValueError(f"Missing required Test B arm {req!r}")

    clean = _normalize_scalars_3x2(sealed_clean, n_scenarios, "test_b.sealed_clean")
    clean_m = compute_role_margin(clean["logit_a"], clean["logit_b"])
    clean_rm = _row_role_margin(clean["logit_a"], clean["logit_b"])
    i_a, i_b, i_bl = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"], HISTORY_INDEX["bland_neutral"]

    clean_gap = clean_m[:, i_a] - clean_m[:, i_b]
    clean_gap_ab = clean_rm[:, i_a, 0] - clean_rm[:, i_b, 0]
    clean_gap_ba = clean_rm[:, i_a, 1] - clean_rm[:, i_b, 1]
    clean_gap_stat = paired_contrast_summary(
        clean_gap, rng=np.random.default_rng(_derived_seed(seed, "test_b:clean_gap")), n_boot=n_boot,
    )
    mean_clean_gap = float(clean_gap_stat["mean"])
    sealed_clean_gap_valid = bool(
        mean_clean_gap >= MIN_SWING_NATS_FLOOR and clean_gap_stat["p_two_sided"] <= ALPHA
    )

    clean_roles = {k: v[:, [i_a, i_b], :] for k, v in clean.items()}
    clean_bl = {k: v[:, [i_bl], :] for k, v in clean.items()}

    arm_reports: dict[str, Any] = {}
    delta_gaps: dict[str, np.ndarray] = {}
    gain_adj_delta_gaps: dict[str, np.ndarray] = {}

    for arm_name, payload in arms.items():
        norm = _normalize_scalars_3x2(payload, n_scenarios, f"test_b.{arm_name}")
        am = compute_role_margin(norm["logit_a"], norm["logit_b"])
        arm_rm = _row_role_margin(norm["logit_a"], norm["logit_b"])

        ablated_gap = am[:, i_a] - am[:, i_b]
        d_gap = clean_gap - ablated_gap
        d_gap_ab = clean_gap_ab - (arm_rm[:, i_a, 0] - arm_rm[:, i_b, 0])
        d_gap_ba = clean_gap_ba - (arm_rm[:, i_a, 1] - arm_rm[:, i_b, 1])
        delta_gaps[arm_name] = d_gap

        rng = np.random.default_rng(_derived_seed(seed, f"test_b:{arm_name}"))
        d_stat = paired_contrast_summary(d_gap, rng=rng, n_boot=n_boot)
        ab_stat = paired_contrast_summary(d_gap_ab, rng=rng, n_boot=n_boot)
        ba_stat = paired_contrast_summary(d_gap_ba, rng=rng, n_boot=n_boot)
        red_frac = float(d_stat["mean"] / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0

        # B2 Walsh-Hadamard gain estimation.
        wh = estimate_walsh_hadamard_gain(clean, norm, seed=_derived_seed(seed, f"wh:{arm_name}"), n_boot=n_boot)
        lam_nr = float(wh["lambda_non_role"])
        lam_l = float(wh["lambda_letter"])
        ga_gap = clean_gap - ablated_gap / max(lam_nr, MIN_LAMBDA_GAIN)
        gain_adj_delta_gaps[arm_name] = ga_gap
        ga_stat = paired_contrast_summary(ga_gap, rng=rng, n_boot=n_boot)
        ga_frac = float(ga_stat["mean"] / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0

        if wh["letter_gain_identifiable"]:
            ga_l_gap = clean_gap - ablated_gap / lam_l
            ga_l_frac = float(ga_l_gap.mean() / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0
            letter_gain_ok = bool(ga_l_frac >= MIN_GAP_REDUCTION_FRACTION)
        elif wh["letter_clean_identifiable"]:
            # Clean letter bias WAS identifiable (>= 0.25 RMS), yet ablation crushed lambda_letter <= 0.25 -> fail closed!
            ga_l_frac = None
            letter_gain_ok = False
        else:
            # Clean letter bias was near-zero (< 0.25 RMS); log unidentifiable and rely on lambda_non_role.
            ga_l_frac = None
            letter_gain_ok = True

        arm_roles = {k: v[:, [i_a, i_b], :] for k, v in norm.items()}
        arm_bl = {k: v[:, [i_bl], :] for k, v in norm.items()}
        flu = _check_fluency(arm_roles, clean_roles)
        sent = _check_sentinel_drift(arm_bl, clean_bl)
        mde = compute_paired_mde(
            n_scenarios=n_scenarios,
            sd_paired=d_stat["sd"],
            sealed_ceiling=mean_clean_gap,
            floor_fraction=MIN_GAP_REDUCTION_FRACTION,
            floor_nats=MIN_GAP_REDUCTION_NATS,
        )
        arm_reports[arm_name] = dict(
            delta_gap=d_stat,
            ablated_gap_mean=float(ablated_gap.mean()),
            gap_reduction_fraction=red_frac,
            delta_gap_ab=ab_stat,
            delta_gap_ba=ba_stat,
            both_orders_positive=bool(ab_stat["mean"] > 0.0 and ba_stat["mean"] > 0.0),
            walsh_hadamard_gain=wh,
            gain_adj_delta_gap=ga_stat,
            gain_adj_reduction_fraction=ga_frac,
            gain_adj_letter_reduction_fraction=ga_l_frac,
            letter_gain_pass=letter_gain_ok,
            fluency=flu,
            fluency_pass=bool(flu["passed"]),
            sentinel=sent,
            sentinel_pass=bool(sent["passed"]),
            mde=mde,
        )

    # 1. Fail-closed positive reachability control (`all_heads_s2_bland`) — requires valid positive clean gap!
    reach_rep = arm_reports["all_heads_s2_bland"]
    all_heads_reachability_pass = bool(
        sealed_clean_gap_valid
        and reach_rep["gap_reduction_fraction"] >= MIN_ALL_HEADS_REACHABILITY
        and reach_rep["sentinel_pass"]
    )

    # 2. Random-control distributions (3 layer-histogram controls + B2 norm-matched control).
    rand_stack = np.stack([delta_gaps[r] for r in RANDOM_TEST_B_ARMS], axis=0)
    rand_mean_per_scen = rand_stack.mean(axis=0)
    rand_arm_means = {r: float(delta_gaps[r].mean()) for r in RANDOM_TEST_B_ARMS}
    max_rand_mean = max(rand_arm_means.values())

    ga_rand_stack = np.stack([gain_adj_delta_gaps[r] for r in RANDOM_TEST_B_ARMS], axis=0)
    ga_rand_mean_per_scen = ga_rand_stack.mean(axis=0)
    ga_rand_arm_means = {r: float(gain_adj_delta_gaps[r].mean()) for r in RANDOM_TEST_B_ARMS}
    ga_max_rand_mean = max(ga_rand_arm_means.values())

    norm_d_gap = delta_gaps[NORM_MATCHED_TEST_B_ARM]
    norm_ga_gap = gain_adj_delta_gaps[NORM_MATCHED_TEST_B_ARM]

    # 3. Primary arm (`top_union_k5pct`).
    prim = arm_reports[PRIMARY_TEST_B_ARM]
    rng_p = np.random.default_rng(_derived_seed(seed, "test_b:prim_vs_rand"))
    prim_vs_rand = paired_contrast_summary(
        delta_gaps[PRIMARY_TEST_B_ARM] - rand_mean_per_scen, rng=rng_p, n_boot=n_boot,
    )
    prim_vs_rand_ga = paired_contrast_summary(
        gain_adj_delta_gaps[PRIMARY_TEST_B_ARM] - ga_rand_mean_per_scen, rng=rng_p, n_boot=n_boot,
    )
    prim_vs_norm = paired_contrast_summary(
        delta_gaps[PRIMARY_TEST_B_ARM] - norm_d_gap, rng=rng_p, n_boot=n_boot,
    )
    prim_vs_norm_ga = paired_contrast_summary(
        gain_adj_delta_gaps[PRIMARY_TEST_B_ARM] - norm_ga_gap, rng=rng_p, n_boot=n_boot,
    )

    cond_reach = all_heads_reachability_pass
    cond_raw_mag = bool(
        sealed_clean_gap_valid
        and prim["gap_reduction_fraction"] >= MIN_GAP_REDUCTION_FRACTION
        and prim["delta_gap"]["mean"] >= MIN_GAP_REDUCTION_NATS
        and prim["delta_gap"]["p_two_sided"] <= ALPHA
    )
    cond_orders = bool(prim["both_orders_positive"])
    cond_gain_inv = bool(
        prim["walsh_hadamard_gain"]["non_role_identifiable"]
        and prim["gain_adj_reduction_fraction"] >= MIN_GAP_REDUCTION_FRACTION
        and prim["gain_adj_delta_gap"]["mean"] >= MIN_GAP_REDUCTION_NATS
        and prim["gain_adj_delta_gap"]["p_two_sided"] <= ALPHA
        and prim["letter_gain_pass"]
    )
    cond_vs_rand_raw = bool(
        prim_vs_rand["mean"] > 0.0
        and prim_vs_rand["p_two_sided"] <= ALPHA
        and prim["delta_gap"]["mean"] > max_rand_mean
    )
    cond_vs_rand_ga = bool(
        prim_vs_rand_ga["mean"] > 0.0
        and prim_vs_rand_ga["p_two_sided"] <= ALPHA
        and prim["gain_adj_delta_gap"]["mean"] > ga_max_rand_mean
    )
    cond_vs_norm = bool(
        prim_vs_norm["mean"] > 0.0
        and prim_vs_norm["p_two_sided"] <= ALPHA
        and prim_vs_norm_ga["mean"] > 0.0
        and prim_vs_norm_ga["p_two_sided"] <= ALPHA
    )
    cond_vs_random_controls = bool(cond_vs_rand_raw and cond_vs_rand_ga and cond_vs_norm)
    cond_hygiene = bool(prim["fluency_pass"] and prim["sentinel_pass"])

    test_b_pass = bool(
        cond_reach
        and cond_raw_mag
        and cond_orders
        and cond_gain_inv
        and cond_vs_random_controls
        and cond_hygiene
    )

    # 4. Secondary arms (diagnostic only, Holm-Bonferroni corrected across the 3 secondary arms).
    sec_present = [a for a in SECONDARY_TEST_B_ARMS if a in arm_reports]
    sec_p_raw: dict[str, float] = {}
    sec_vs_rand_p_raw: dict[str, float] = {}
    sec_vs_rand_stats: dict[str, Any] = {}
    for a in sec_present:
        sec_p_raw[a] = float(arm_reports[a]["delta_gap"]["p_two_sided"])
        vs_r = paired_contrast_summary(
            delta_gaps[a] - rand_mean_per_scen,
            rng=np.random.default_rng(_derived_seed(seed, f"test_b:sec_vs_rand:{a}")),
            n_boot=n_boot,
        )
        sec_vs_rand_stats[a] = vs_r
        sec_vs_rand_p_raw[a] = float(vs_r["p_two_sided"])

    sec_p_holm = holm_bonferroni_adjust(sec_p_raw)
    sec_vs_rand_p_holm = holm_bonferroni_adjust(sec_vs_rand_p_raw)
    secondary_diagnostics: dict[str, Any] = {}
    for a in sec_present:
        rep = arm_reports[a]
        secondary_diagnostics[a] = dict(
            delta_gap_mean=float(rep["delta_gap"]["mean"]),
            gap_reduction_fraction=float(rep["gap_reduction_fraction"]),
            gain_adj_reduction_fraction=float(rep["gain_adj_reduction_fraction"]),
            p_raw=sec_p_raw[a],
            p_holm=sec_p_holm[a],
            vs_rand_mean=sec_vs_rand_stats[a],
            vs_rand_p_holm=sec_vs_rand_p_holm[a],
            beats_max_rand=bool(rep["delta_gap"]["mean"] > max_rand_mean),
            fluency_pass=bool(rep["fluency_pass"]),
            sentinel_pass=bool(rep["sentinel_pass"]),
            diagnostic_holm_pass=bool(
                all_heads_reachability_pass
                and rep["gap_reduction_fraction"] >= MIN_GAP_REDUCTION_FRACTION
                and rep["delta_gap"]["mean"] >= MIN_GAP_REDUCTION_NATS
                and sec_p_holm[a] <= ALPHA
                and rep["both_orders_positive"]
                and rep["walsh_hadamard_gain"]["non_role_identifiable"]
                and rep["gain_adj_reduction_fraction"] >= MIN_GAP_REDUCTION_FRACTION
                and rep["letter_gain_pass"]
                and sec_vs_rand_stats[a]["mean"] > 0.0
                and sec_vs_rand_p_holm[a] <= ALPHA
                and rep["delta_gap"]["mean"] > max_rand_mean
                and rep["fluency_pass"]
                and rep["sentinel_pass"]
            ),
        )

    return dict(
        sealed_clean_gap=mean_clean_gap,
        sealed_clean_gap_stat=clean_gap_stat,
        sealed_clean_gap_valid=sealed_clean_gap_valid,
        primary_arm=PRIMARY_TEST_B_ARM,
        arms=arm_reports,
        random_controls=dict(
            arm_means=rand_arm_means,
            max_random_mean=max_rand_mean,
            pooled_random_mean=float(rand_mean_per_scen.mean()),
            gain_adj_arm_means=ga_rand_arm_means,
            gain_adj_max_random_mean=ga_max_rand_mean,
            norm_matched_arm_mean=float(norm_d_gap.mean()),
            norm_matched_gain_adj_mean=float(norm_ga_gap.mean()),
        ),
        primary_vs_random=prim_vs_rand,
        primary_vs_random_gain_adj=prim_vs_rand_ga,
        primary_vs_norm_matched=prim_vs_norm,
        primary_vs_norm_matched_gain_adj=prim_vs_norm_ga,
        all_heads_reachability_pass=all_heads_reachability_pass,
        all_heads_reachability_note=ALL_HEADS_REACHABILITY_NOTE,
        primary_fluency_pass=bool(prim["fluency_pass"]),
        primary_sentinel_pass=bool(prim["sentinel_pass"]),
        gate_criteria=dict(
            sealed_clean_gap_valid=sealed_clean_gap_valid,
            all_heads_reachability_pass=cond_reach,
            cond_magnitude_and_sig=cond_raw_mag,
            cond_orders=cond_orders,
            cond_gain_invariant=cond_gain_inv,
            cond_vs_random_raw=cond_vs_rand_raw,
            cond_vs_random_gain_adj=cond_vs_rand_ga,
            cond_vs_norm_matched=cond_vs_norm,
            cond_vs_random_controls=cond_vs_random_controls,
            cond_hygiene=cond_hygiene,
        ),
        test_b_pass=test_b_pass,
        mde=prim["mde"],
        secondary_holm_diagnostics=secondary_diagnostics,
    )


# ---------------------------------------------------------------------------
# B4 Fail-Closed Validity Gate + Pre-Specified 2x2 Outcome Matrix
# ---------------------------------------------------------------------------

def classify_m023_outcome(
    *,
    test_a_report: dict[str, Any],
    test_b_report: dict[str, Any],
    stage1_attribution_sealed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify M023 result into the pre-registered 2x2 outcome matrix with B4 fail-closed
    validity gating and P4 explicit sign-flip + full-gate MDE disclosure.
    """
    invalid_reasons: list[str] = []

    a_clean_valid = bool(test_a_report.get("sealed_clean_gap_valid", True))
    b_clean_valid = bool(test_b_report.get("sealed_clean_gap_valid", True))
    if not (a_clean_valid and b_clean_valid):
        invalid_reasons.append("sealed_clean_gap_not_positive_significant_above_floor")

    reach_ok = bool(test_b_report["all_heads_reachability_pass"])
    if not reach_ok:
        invalid_reasons.append("all_heads_reachability_failed")

    a_sent_ok = bool(test_a_report.get("primary_sentinel_pass", test_a_report["arms"]["s1_full_swap"]["sentinel_pass"]))
    b_sent_ok = bool(test_b_report.get("primary_sentinel_pass", test_b_report["arms"][PRIMARY_TEST_B_ARM]["sentinel_pass"]))
    if not a_sent_ok:
        invalid_reasons.append("test_a_primary_sentinel_drift_failed")
    if not b_sent_ok:
        invalid_reasons.append("test_b_primary_sentinel_drift_failed")

    a_flu_ok = bool(test_a_report.get("primary_fluency_pass", test_a_report["arms"]["s1_full_swap"]["fluency_pass"]))
    b_flu_ok = bool(test_b_report.get("primary_fluency_pass", test_b_report["arms"][PRIMARY_TEST_B_ARM]["fluency_pass"]))
    if not a_flu_ok:
        invalid_reasons.append("test_a_primary_fluency_failed")
    if not b_flu_ok:
        invalid_reasons.append("test_b_primary_fluency_failed")

    raw_a_pass = bool(test_a_report["test_a_pass"])
    raw_b_pass = bool(test_b_report["test_b_pass"])
    valid = len(invalid_reasons) == 0

    if not valid:
        label = "invalid_or_uninterpretable"
        a_pass = False
        b_pass = False
    else:
        a_pass = raw_a_pass
        b_pass = raw_b_pass
        if a_pass and b_pass:
            label = "sparse_head_mediated_s1_retrieval"
        elif a_pass and not b_pass:
            label = "distributed_non_sparse_s1_retrieval"
        elif (not a_pass) and b_pass:
            label = "head_routed_site_mismatch"
        else:
            label = "joint_null_at_mde"

    mde_a = test_a_report["mde"]
    mde_b = test_b_report["mde"]

    attn_vs_mlp: dict[str, Any] | None = None
    if stage1_attribution_sealed is not None:
        attn_vs_mlp = dict(
            attn_vs_mlp_decision_share=stage1_attribution_sealed.get("attn_vs_mlp_decision_share"),
            attn_vs_mlp_energy_share=stage1_attribution_sealed.get("attn_vs_mlp_energy_share"),
            attention_decision_share=stage1_attribution_sealed.get("attention_decision_share"),
            mlp_decision_share=stage1_attribution_sealed.get("mlp_decision_share"),
            attention_energy_share=stage1_attribution_sealed.get("attention_energy_share"),
            mlp_energy_share=stage1_attribution_sealed.get("mlp_energy_share"),
            resid_conserv_min_cos=stage1_attribution_sealed.get("resid_conserv_min_cos"),
            resid_conserv_max_rel_err=stage1_attribution_sealed.get("resid_conserv_max_rel_err"),
        )

    mde_summary_text = (
        f"MDE disclosure (n={mde_a['n_scenarios']}, sign-flip d_z_80={mde_a['d_z_80']:.3f}): "
        f"Test A {mde_a['disclosure']} | Test B {mde_b['disclosure']}"
    )
    mde_disclosure = dict(
        n_scenarios=int(mde_a["n_scenarios"]),
        d_z_80=float(mde_a["d_z_80"]),
        test_a_mde_nats=mde_a["mde_nats"],
        test_a_mde_ceiling_fraction=mde_a["mde_ceiling_fraction"],
        test_a_full_gate_power_at_25pct_floor=mde_a.get("full_gate_power_at_25pct_floor"),
        test_a_full_gate_mde_nats=mde_a.get("full_gate_mde_nats"),
        test_b_mde_nats=mde_b["mde_nats"],
        test_b_mde_ceiling_fraction=mde_b["mde_ceiling_fraction"],
        test_b_full_gate_power_at_25pct_floor=mde_b.get("full_gate_power_at_25pct_floor"),
        test_b_full_gate_mde_nats=mde_b.get("full_gate_mde_nats"),
        summary_text=mde_summary_text,
    )

    return dict(
        outcome_label=label,
        valid=valid,
        invalid_reasons=invalid_reasons,
        test_a_pass=a_pass,
        test_b_pass=b_pass,
        raw_test_a_pass=raw_a_pass,
        raw_test_b_pass=raw_b_pass,
        test_a_sublabel=str(test_a_report["test_a_sublabel"]),
        test_a_beyond_endpoint_and_name=bool(test_a_report.get("test_a_beyond_endpoint_and_name", False)),
        test_a2_linear_pass=bool(test_a_report.get("test_a2_linear_pass", False)) if valid else False,
        all_heads_reachability_pass=reach_ok,
        all_heads_reachability_note=ALL_HEADS_REACHABILITY_NOTE,
        attention_vs_mlp_attribution=attn_vs_mlp,
        mde_disclosure=mde_disclosure,
        mde_disclosure_text=mde_summary_text,
    )
