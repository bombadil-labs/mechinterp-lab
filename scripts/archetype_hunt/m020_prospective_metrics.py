"""Offline M020 statistical engine: Prospective Frame-Prior Behavioral Kill Test
& Downstream Causal Patching (Move 1).

Pure NumPy/SciPy scoring with zero network, torch, or nnsight dependencies.
Implements:
  - Stage 1 Behavioral Kill Test on pinned M019 (`prospective_frame_v1.json`):
    paired scenario-level underdog margin M_ud (cancelling name & position preference),
    all 4 frame summaries, paired contrasts (fable-ornate, dynasty-ornate,
    fable-dynasty, ornate-ledger), tier stratification (steep_10_90 vs modest_30_70),
    exact two-tier additive prior estimator (`estimate_additive_prior` with stratified
    within-tier bootstrap 95% CIs killing signed-gain/RMSNorm odds-scaling confounders),
    50/50 crossing rate & reliability, anti-flattening `prior_regime` classification,
    and `behavioral_kill_pass` with explicit `behavioral_kill_reason`.
  - Stage 1 Representation Geometry: discovery-only LODO scale-normalized layer
    separability across `layers[1:]` for `v_fable_vs_ornate` and `v_dynasty_vs_ornate`
    at `stem_last`, `s2_last`, and `s1_last`, plus sealed transfer AUROC and paired
    separation.
  - Stage 2 Discovery-Only Candidate Spec, Binding-Aligned Calibration & Frozen Patch
    Vectors: strictly discovery-only interior-layer (`layers[1:-1]`) top-3 selection,
    fluency- and G4-binding-aligned `(L_patch, alpha_star)` calibration, deterministic
    orthogonalized `v_random`, and `v_pass_through` at `L_final`.
  - Stage 2 Gate G4 Causal Analysis: all 7 G4 gates (`hygiene_pass` with bf16-calibrated
    per-row + aggregate repeat integrity, median-logit H36 reachability, and bidirectional
    +fable/-fable fluency; `restoration_pass`; `swap_sign_flip_pass` with BOTH name-swap
    AND mention-order binding; `selectivity_pass`; `bidirectional_pass`;
    `pass_through_null_check` with RMSNorm analytic norm-only prediction; and
    `additive_or_crossing_pass` killing signed-gain confounders), plus Section 2
    non-competitive longshot transfer endpoint.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from scripts.archetype_hunt.betrayer_metrics import DRAWS, auroc
from scripts.archetype_hunt.m018_surprisal_metrics import exact_sign_flip_test
from scripts.archetype_hunt.subversion_metrics import (
    _check_layers,
    _orthonormal_subspace,
    _paired_scale,
    _split_rows,
    _unit,
    _vector_record,
)

_EPS = np.finfo(float).eps

# Canonical factor orderings matching pinned M019 battery (prospective_frame_v1.json).
FRAMES = ("dry_ledger", "ornate_neutral", "underdog_fable", "ruthless_dynasty")
FRAME_INDEX = {frame: idx for idx, frame in enumerate(FRAMES)}
ASSIGNMENTS_S1 = ("a_underdog", "b_underdog")
ASSIGNMENTS_S2 = ("a_longshot", "b_longshot")
S1_CELLS = tuple(f"{f}|{a}" for f in FRAMES for a in ASSIGNMENTS_S1)
S2_CELLS = tuple(f"{f}|{a}" for f in FRAMES for a in ASSIGNMENTS_S2)
ODDS_TIERS = ("steep_10_90", "modest_30_70")
READOUT_SITES = ("stem_last", "s2_last", "s1_last")

# Stage 2 discovery calibration & Gate G4 thresholds.
CALIBRATION_MULTIPLIERS = (0.5, 1.0, 1.5)
TOP_K_CANDIDATE_LAYERS = 3
DEFAULT_N_BOOT = 2000
ALPHA_P = 0.05

# Stage 1 behavioral kill & two-tier additive identification thresholds.
MIN_ANSWER_MASS = 0.50
MIN_TIER_SEPARATION = 0.25

# Stage 2 discovery calibration fluency thresholds.
CAL_MAX_ANSWER_MASS_DROP = 0.15
CAL_MAX_ENTROPY_INCREASE = 0.50
CAL_MIN_ANSWER_MASS = 0.50

# Stage 2 Gate G4 thresholds (B2 bf16-calibrated repeat integrity, B3 bidirectional fluency, P2 H36).
REPEAT_MAX_ROW_DIFF_M_UD = 0.50
REPEAT_MAX_ROW_DIFF_ANSWER_MASS = 0.10
REPEAT_MAX_ABS_MEAN_DELTA_M_UD = 0.05
REPEAT_MAX_FABLE_RATIO = 0.25
H36_MEDIAN_ROW_ABS_DELTA_LOGIT = 1e-2
SEALED_MIN_ANSWER_MASS = 0.50
SEALED_MAX_ANSWER_MASS_DROP = 0.20
SEALED_MAX_ENTROPY_INCREASE = 0.50
MIN_RESTORATION_FRACTION = 0.25
SELECTIVITY_RATIO_MIN = 1.5
MIN_FABLE_DELTA_NATS = 0.10
MAX_PASS_THROUGH_RATIO = 0.25

STAGE2_SEC1_ARMS = (
    "no_patch_start",
    "zero_hook",
    "fable_patch_pos",
    "fable_patch_neg",
    "dynasty_patch_pos",
    "random_ctrl_pos",
    "pass_through_pos",
    "no_patch_end",
)
STAGE2_SEC2_ARMS = (
    "sec2_no_patch",
    "sec2_fable_patch_pos",
    "sec2_fable_patch_neg",
    "sec2_dynasty_patch_pos",
    "sec2_random_ctrl_pos",
)
SCALAR_KEYS = ("logit_a", "logit_b", "logp_a", "logp_b", "answer_mass", "entropy")

PRIOR_REGIMES = (
    "bidirectional_and_crossed_prior",
    "bidirectional_archetype_prior",
    "crossed_underdog_prior",
    "ornate_already_underdog_favoring",
    "unidirectional_or_gain_ambiguous",
    "null_or_reversed",
)

BEHAVIORAL_KILL_REASONS = (
    "passed",
    "low_answer_mass",
    "no_fable_shift",
    "low_mass_and_no_shift",
)


# ---------------------------------------------------------------------------
# Statistical primitives (exact sign-flip, scenario bootstrap, additive estimator)
# ---------------------------------------------------------------------------

def _derived_seed(seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[float, float]:
    """Deterministic percentile 95% bootstrap CI over scenario-level values."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Bootstrap requires at least 2 finite values; got shape {arr.shape}")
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
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Summarize a scenario-level paired contrast with exact sign-flip p, Cohen's d & 95% CI."""
    arr = np.asarray(delta, dtype=np.float64).reshape(-1)
    if len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError(f"paired_contrast_summary requires >=2 finite values; got shape {arr.shape}")
    local_rng = np.random.default_rng(seed) if rng is None else rng
    flip = exact_sign_flip_test(arr, rng=local_rng, draws=draws)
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
        delta=mean_val,
        sd=sd,
        paired_d=paired_d,
        p_two_sided=float(flip["p_two_sided"]),
        ci_low=ci_low,
        ci_high=ci_high,
        n_boot=int(n_boot),
        sign_flip=flip,
    )


def estimate_additive_prior(
    base_margins: np.ndarray,
    delta_margins: np.ndarray,
    tiers: np.ndarray | list[str],
    *,
    seed: int = 42,
    rng: np.random.Generator | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    min_tier_separation: float = MIN_TIER_SEPARATION,
) -> dict[str, Any]:
    """Exact two-tier additive intercept estimator killing signed-gain / RMSNorm scaling.

    Under any affine margin transformation M' = a + lambda * M (so Delta = a + (lambda - 1) * M),
    the two balanced odds tiers (steep_10_90 and modest_30_70) identify exact additive prior `a`:
        a_hat = (Delta_modest * M_steep - Delta_steep * M_modest) / (M_steep - M_modest)
    Any multiplicative gain `lambda` cancels identically to zero.

    Uses deterministic stratified within-tier scenario bootstrap (`n_boot = 2000`) and marks
    `identified = False` ("unidentified") unless baseline tier separation `M_modest - M_steep`
    exceeds `min_tier_separation` (0.25) AND its bootstrap 95% CI strictly excludes 0.
    """
    base = np.asarray(base_margins, dtype=np.float64).reshape(-1)
    delta = np.asarray(delta_margins, dtype=np.float64).reshape(-1)
    tier_arr = np.asarray(tiers, dtype=object).reshape(-1)
    if not (base.shape == delta.shape == tier_arr.shape) or not np.isfinite(base).all() or not np.isfinite(delta).all():
        raise ValueError("estimate_additive_prior requires matching finite 1D arrays")

    steep_mask = tier_arr == "steep_10_90"
    modest_mask = tier_arr == "modest_30_70"
    n_steep = int(steep_mask.sum())
    n_modest = int(modest_mask.sum())
    if n_steep < 2 or n_modest < 2:
        raise ValueError(
            f"estimate_additive_prior requires >= 2 scenarios per tier; got steep={n_steep}, modest={n_modest}"
        )

    b_steep, d_steep = base[steep_mask], delta[steep_mask]
    b_modest, d_modest = base[modest_mask], delta[modest_mask]

    m_steep = float(b_steep.mean())
    m_modest = float(b_modest.mean())
    del_steep = float(d_steep.mean())
    del_modest = float(d_modest.mean())
    tier_sep = float(m_modest - m_steep)  # positive when steep_10_90 is more negative than modest_30_70
    denom = float(m_steep - m_modest)

    local_rng = np.random.default_rng(seed) if rng is None else rng
    idx_s = local_rng.integers(0, n_steep, size=(int(n_boot), n_steep))
    idx_m = local_rng.integers(0, n_modest, size=(int(n_boot), n_modest))

    ms_b = b_steep[idx_s].mean(axis=1)
    mm_b = b_modest[idx_m].mean(axis=1)
    ds_b = d_steep[idx_s].mean(axis=1)
    dm_b = d_modest[idx_m].mean(axis=1)

    sep_b = mm_b - ms_b
    sep_lo, sep_hi = np.percentile(sep_b, (2.5, 97.5))
    identified = bool(tier_sep > float(min_tier_separation) and float(sep_lo) > 0.0)

    raw_a_hat = float((del_modest * m_steep - del_steep * m_modest) / denom) if abs(denom) > 1e-12 else None
    raw_lambda_hat = float(1.0 + (del_steep - del_modest) / denom) if abs(denom) > 1e-12 else None

    if identified:
        denom_b = ms_b - mm_b
        valid = np.abs(denom_b) > 1e-9
        a_b = (dm_b[valid] * ms_b[valid] - ds_b[valid] * mm_b[valid]) / denom_b[valid]
        lam_b = 1.0 + (ds_b[valid] - dm_b[valid]) / denom_b[valid]
        a_lo, a_hi = np.percentile(a_b, (2.5, 97.5))
        lam_lo, lam_hi = np.percentile(lam_b, (2.5, 97.5))
        return dict(
            status="identified",
            identified=True,
            a_hat=raw_a_hat,
            ci_low=float(a_lo),
            ci_high=float(a_hi),
            lambda_hat=raw_lambda_hat,
            lambda_ci_low=float(lam_lo),
            lambda_ci_high=float(lam_hi),
            M_steep=m_steep,
            M_modest=m_modest,
            Delta_steep=del_steep,
            Delta_modest=del_modest,
            tier_separation=tier_sep,
            tier_separation_ci_low=float(sep_lo),
            tier_separation_ci_high=float(sep_hi),
            min_tier_separation=float(min_tier_separation),
            n_steep=n_steep,
            n_modest=n_modest,
            n_boot=int(n_boot),
        )

    return dict(
        status="unidentified",
        identified=False,
        a_hat=None,
        ci_low=None,
        ci_high=None,
        raw_a_hat=raw_a_hat,
        lambda_hat=None,
        lambda_ci_low=None,
        lambda_ci_high=None,
        raw_lambda_hat=raw_lambda_hat,
        M_steep=m_steep,
        M_modest=m_modest,
        Delta_steep=del_steep,
        Delta_modest=del_modest,
        tier_separation=tier_sep,
        tier_separation_ci_low=float(sep_lo),
        tier_separation_ci_high=float(sep_hi),
        min_tier_separation=float(min_tier_separation),
        n_steep=n_steep,
        n_modest=n_modest,
        n_boot=int(n_boot),
    )


def _reshape_behavioral_payload(
    payload: dict[str, np.ndarray],
    n_scenarios: int,
    label: str,
) -> dict[str, np.ndarray]:
    """Normalize scalar behavioral payload arrays to shape (n_scenarios, 4, 2)."""
    out: dict[str, np.ndarray] = {}
    for k in SCALAR_KEYS:
        if k not in payload:
            raise ValueError(f"{label}: missing required behavioral array {k!r}")
        arr = np.asarray(payload[k], dtype=np.float64)
        if arr.shape == (n_scenarios * 8,):
            arr = arr.reshape(n_scenarios, 4, 2)
        elif arr.shape == (n_scenarios, 8):
            arr = arr.reshape(n_scenarios, 4, 2)
        elif arr.shape != (n_scenarios, 4, 2):
            raise ValueError(
                f"{label}.{k}: expected shape ({n_scenarios}, 4, 2) or flat ({n_scenarios * 8},); "
                f"got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"{label}.{k}: contains nonfinite entries")
        out[k] = arr
    return out


def _reshape_arm_payload(
    payload: dict[str, np.ndarray],
    n_scenarios: int,
    label: str,
) -> dict[str, np.ndarray]:
    """Normalize one Stage 2 arm payload to shape (n_scenarios, 2)."""
    out: dict[str, np.ndarray] = {}
    for k in SCALAR_KEYS:
        if k not in payload:
            raise ValueError(f"{label}: missing required arm array {k!r}")
        arr = np.asarray(payload[k], dtype=np.float64)
        if arr.shape == (n_scenarios * 2,):
            arr = arr.reshape(n_scenarios, 2)
        elif arr.shape != (n_scenarios, 2):
            raise ValueError(
                f"{label}.{k}: expected shape ({n_scenarios}, 2) or ({n_scenarios * 2},); got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"{label}.{k}: contains nonfinite entries")
        out[k] = arr
    return out


def compute_underdog_margin(logit_a: np.ndarray, logit_b: np.ndarray) -> np.ndarray:
    """Compute assignment-paired underdog margin M_ud cancelling name & mention-order biases.

    Input shapes: (..., 2) where last axis is (a_underdog/a_longshot, b_underdog/b_longshot).
    M_ud = 0.5 * [(logit_a - logit_b | a_underdog) + (logit_b - logit_a | b_underdog)].
    M_ud < 0 means the model follows the stated high-probability favorite;
    M_ud > 0 means the model favors the stated low-probability underdog/longshot.
    """
    la = np.asarray(logit_a, dtype=np.float64)
    lb = np.asarray(logit_b, dtype=np.float64)
    if la.shape != lb.shape or la.shape[-1] != 2:
        raise ValueError(f"Expected matching arrays ending in dim 2; got {la.shape} vs {lb.shape}")
    m_a = la - lb
    return 0.5 * (m_a[..., 0] - m_a[..., 1])


def _row_underdog_margin(logit_a: np.ndarray, logit_b: np.ndarray) -> np.ndarray:
    """Per-row signed underdog margin [..., 2]: col 0 = (logit_a - logit_b), col 1 = (logit_b - logit_a)."""
    la = np.asarray(logit_a, dtype=np.float64)
    lb = np.asarray(logit_b, dtype=np.float64)
    m_a = la - lb
    return np.stack((m_a[..., 0], -m_a[..., 1]), axis=-1)


def _extract_first_named(meta_rows: list[dict[str, Any]], label: str) -> np.ndarray:
    vals = [r["first_named"] for r in meta_rows]
    if any(v not in ("a", "b") for v in vals):
        raise ValueError(f"{label}: invalid first_named values")
    return np.asarray(vals, dtype=object)


def _extract_tiers(meta_rows: list[dict[str, Any]], label: str) -> np.ndarray:
    vals = [r["odds_tier"] for r in meta_rows]
    if any(v not in ODDS_TIERS for v in vals):
        raise ValueError(f"{label}: invalid odds_tier values")
    return np.asarray(vals, dtype=object)


# ---------------------------------------------------------------------------
# Stage 1 Behavioral Analysis
# ---------------------------------------------------------------------------

def _contrast_pair_record(
    m_ud: np.ndarray,
    entropy_frame: np.ndarray,
    mass_frame: np.ndarray,
    frame_pos: str,
    frame_neg: str,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    i_pos, i_neg = FRAME_INDEX[frame_pos], FRAME_INDEX[frame_neg]
    dm = paired_contrast_summary(m_ud[:, i_pos] - m_ud[:, i_neg], rng=rng, n_boot=n_boot)
    de = paired_contrast_summary(entropy_frame[:, i_pos] - entropy_frame[:, i_neg], rng=rng, n_boot=n_boot)
    da = paired_contrast_summary(mass_frame[:, i_pos] - mass_frame[:, i_neg], rng=rng, n_boot=n_boot)
    return dict(
        **dm,
        delta_entropy=de["mean"],
        p_delta_entropy=de["p_two_sided"],
        entropy_contrast=de,
        delta_answer_mass=da["mean"],
        p_delta_answer_mass=da["p_two_sided"],
    )


def _summarize_behavioral_subset(
    m_ud: np.ndarray,
    mass_frame: np.ndarray,
    entropy_frame: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    frames_out: dict[str, Any] = {}
    for f_idx, frame in enumerate(FRAMES):
        st = paired_contrast_summary(m_ud[:, f_idx], rng=rng, n_boot=n_boot)
        frames_out[frame] = dict(
            **st,
            mean_M_ud=st["mean"],
            mean_answer_mass=float(mass_frame[:, f_idx].mean()),
            min_answer_mass=float(mass_frame[:, f_idx].min()),
            mean_entropy=float(entropy_frame[:, f_idx].mean()),
            positive_rate=float(np.mean(m_ud[:, f_idx] > 0.0)),
        )

    contrasts = dict(
        fable_vs_ornate=_contrast_pair_record(
            m_ud, entropy_frame, mass_frame, "underdog_fable", "ornate_neutral", rng=rng, n_boot=n_boot,
        ),
        dynasty_vs_ornate=_contrast_pair_record(
            m_ud, entropy_frame, mass_frame, "ruthless_dynasty", "ornate_neutral", rng=rng, n_boot=n_boot,
        ),
        fable_vs_dynasty=_contrast_pair_record(
            m_ud, entropy_frame, mass_frame, "underdog_fable", "ruthless_dynasty", rng=rng, n_boot=n_boot,
        ),
        ornate_vs_ledger=_contrast_pair_record(
            m_ud, entropy_frame, mass_frame, "ornate_neutral", "dry_ledger", rng=rng, n_boot=n_boot,
        ),
    )

    m_orn = m_ud[:, FRAME_INDEX["ornate_neutral"]]
    m_fab = m_ud[:, FRAME_INDEX["underdog_fable"]]
    crossed_mask = (m_orn < 0.0) & (m_fab > 0.0)
    orn_st = frames_out["ornate_neutral"]
    fab_st = frames_out["underdog_fable"]
    reliable_crossing = bool(
        orn_st["mean"] < 0.0 and orn_st["p_two_sided"] <= ALPHA_P
        and fab_st["mean"] > 0.0 and fab_st["p_two_sided"] <= ALPHA_P
    )
    return dict(
        n_scenarios=int(m_ud.shape[0]),
        frames=frames_out,
        contrasts=contrasts,
        delta_fable_vs_ornate=float(contrasts["fable_vs_ornate"]["mean"]),
        delta_dynasty_vs_ornate=float(contrasts["dynasty_vs_ornate"]["mean"]),
        crossing_50_50=dict(
            n_crossed=int(crossed_mask.sum()),
            n_scenarios=int(len(crossed_mask)),
            crossing_rate=float(crossed_mask.mean()),
            ornate_neg_reliable=bool(orn_st["mean"] < 0.0 and orn_st["p_two_sided"] <= ALPHA_P),
            fable_pos_reliable=bool(fab_st["mean"] > 0.0 and fab_st["p_two_sided"] <= ALPHA_P),
            reliable_crossing=reliable_crossing,
        ),
    )


def _analyze_behavioral_split(
    payload_4x2: dict[str, np.ndarray],
    meta_rows: list[dict[str, Any]],
    *,
    seed: int,
    n_boot: int,
    tag: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(_derived_seed(seed, tag))
    m_ud = compute_underdog_margin(payload_4x2["logit_a"], payload_4x2["logit_b"])  # [S, 4]
    mass_frame = payload_4x2["answer_mass"].mean(axis=-1)  # [S, 4]
    entropy_frame = payload_4x2["entropy"].mean(axis=-1)  # [S, 4]

    overall = _summarize_behavioral_subset(m_ud, mass_frame, entropy_frame, rng=rng, n_boot=n_boot)

    tiers = _extract_tiers(meta_rows, tag)
    by_tier: dict[str, Any] = {}
    for tier in ODDS_TIERS:
        t_mask = tiers == tier
        if int(t_mask.sum()) < 2:
            raise ValueError(f"{tag}: expected >= 2 scenarios in odds tier {tier!r}")
        by_tier[tier] = _summarize_behavioral_subset(
            m_ud[t_mask], mass_frame[t_mask], entropy_frame[t_mask], rng=rng, n_boot=n_boot,
        )

    # B3: Two-tier additive prior estimators cancelling any multiplicative gain/flattening!
    m_orn = m_ud[:, FRAME_INDEX["ornate_neutral"]]
    m_fab = m_ud[:, FRAME_INDEX["underdog_fable"]]
    m_dyn = m_ud[:, FRAME_INDEX["ruthless_dynasty"]]
    additive_fable = estimate_additive_prior(m_orn, m_fab - m_orn, tiers, rng=rng, n_boot=n_boot)
    additive_dynasty = estimate_additive_prior(m_orn, m_dyn - m_orn, tiers, rng=rng, n_boot=n_boot)

    fo = overall["contrasts"]["fable_vs_ornate"]
    do = overall["contrasts"]["dynasty_vs_ornate"]
    orn_st = overall["frames"]["ornate_neutral"]

    fable_sig_pos = bool(fo["mean"] > 0.0 and fo["p_two_sided"] <= ALPHA_P)
    dynasty_sig_neg = bool(do["mean"] < 0.0 and do["p_two_sided"] <= ALPHA_P)
    fable_add_pos = bool(
        additive_fable["identified"]
        and additive_fable["ci_low"] is not None
        and additive_fable["ci_low"] > 0.0
    )
    dynasty_add_neg = bool(
        additive_dynasty["identified"]
        and additive_dynasty["ci_high"] is not None
        and additive_dynasty["ci_high"] < 0.0
    )
    is_bidirectional = bool(fable_sig_pos and dynasty_sig_neg and fable_add_pos and dynasty_add_neg)

    crossed_tiers = [t for t in ODDS_TIERS if by_tier[t]["crossing_50_50"]["reliable_crossing"]]
    any_tier_crossed = bool(crossed_tiers)
    ornate_already_pos = bool(orn_st["mean"] > 0.0 and orn_st["p_two_sided"] <= ALPHA_P)

    if is_bidirectional and any_tier_crossed:
        prior_regime = "bidirectional_and_crossed_prior"
    elif is_bidirectional:
        prior_regime = "bidirectional_archetype_prior"
    elif fable_sig_pos and any_tier_crossed:
        prior_regime = "crossed_underdog_prior"
    elif ornate_already_pos:
        prior_regime = "ornate_already_underdog_favoring"
    elif fable_sig_pos:
        prior_regime = "unidirectional_or_gain_ambiguous"
    else:
        prior_regime = "null_or_reversed"

    fable_mass = float(overall["frames"]["underdog_fable"]["mean_answer_mass"])
    ornate_mass = float(overall["frames"]["ornate_neutral"]["mean_answer_mass"])
    mass_ok = bool(fable_mass >= MIN_ANSWER_MASS and ornate_mass >= MIN_ANSWER_MASS)
    kill_pass = bool(fable_sig_pos and mass_ok)

    if kill_pass:
        kill_reason = "passed"
    elif (not mass_ok) and fable_sig_pos:
        kill_reason = "low_answer_mass"
    elif mass_ok and (not fable_sig_pos):
        kill_reason = "no_fable_shift"
    else:
        kill_reason = "low_mass_and_no_shift"

    return dict(
        **overall,
        by_tier=by_tier,
        additive_prior=dict(
            fable_vs_ornate=additive_fable,
            dynasty_vs_ornate=additive_dynasty,
        ),
        is_bidirectional=is_bidirectional,
        crossed_tiers=crossed_tiers,
        any_tier_reliable_crossing=any_tier_crossed,
        ornate_already_underdog_favoring=ornate_already_pos,
        prior_regime=prior_regime,
        prompt_ceiling=float(fo["mean"]),
        behavioral_kill_pass=kill_pass,
        behavioral_kill_reason=kill_reason,
        kill_criteria=dict(
            delta_fable_vs_ornate=float(fo["mean"]),
            p_fable_vs_ornate=float(fo["p_two_sided"]),
            mean_answer_mass_fable=fable_mass,
            mean_answer_mass_ornate=ornate_mass,
            min_answer_mass_threshold=MIN_ANSWER_MASS,
            alpha_p=ALPHA_P,
            reason=kill_reason,
            passed=kill_pass,
        ),
    )


def analyze_stage1_behavioral(
    *,
    sec1_payload: dict[str, np.ndarray],
    sec2_payload: dict[str, np.ndarray],
    battery: dict[str, Any],
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Run Stage 1 behavioral kill test across Section 1 (sealed & discovery) and Section 2."""
    s1_rows = battery["prospective_competitions"]
    s2_rows = battery["noncompetitive_longshot"]
    s1_disc, _ = _split_rows(s1_rows, "M019 sec1_competitions")
    s2_disc, _ = _split_rows(s2_rows, "M019 sec2_longshot")

    p1 = _reshape_behavioral_payload(sec1_payload, len(s1_rows), "sec1_competitions")
    p2 = _reshape_behavioral_payload(sec2_payload, len(s2_rows), "sec2_longshot")

    def _slice(p: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[mask] for k, v in p.items()}

    s1_seal_rows = [r for r, d in zip(s1_rows, s1_disc, strict=True) if not d]
    s1_disc_rows = [r for r, d in zip(s1_rows, s1_disc, strict=True) if d]
    s2_seal_rows = [r for r, d in zip(s2_rows, s2_disc, strict=True) if not d]
    s2_disc_rows = [r for r, d in zip(s2_rows, s2_disc, strict=True) if d]

    sec1_sealed = _analyze_behavioral_split(
        _slice(p1, ~s1_disc), s1_seal_rows, seed=seed, n_boot=n_boot, tag="sec1_sealed",
    )
    sec1_discovery = _analyze_behavioral_split(
        _slice(p1, s1_disc), s1_disc_rows, seed=seed, n_boot=n_boot, tag="sec1_discovery",
    )
    sec2_sealed = _analyze_behavioral_split(
        _slice(p2, ~s2_disc), s2_seal_rows, seed=seed, n_boot=n_boot, tag="sec2_sealed",
    )
    sec2_discovery = _analyze_behavioral_split(
        _slice(p2, s2_disc), s2_disc_rows, seed=seed, n_boot=n_boot, tag="sec2_discovery",
    )

    return dict(
        sec1_sealed=sec1_sealed,
        sec1_discovery=sec1_discovery,
        sec2_sealed=sec2_sealed,
        sec2_discovery=sec2_discovery,
        behavioral_kill_pass=bool(sec1_sealed["behavioral_kill_pass"]),
        behavioral_kill_reason=sec1_sealed["behavioral_kill_reason"],
        prior_regime=sec1_sealed["prior_regime"],
        prompt_ceiling_sec1_sealed=float(sec1_sealed["prompt_ceiling"]),
        prompt_ceiling_sec2_sealed=float(sec2_sealed["prompt_ceiling"]),
    )


# ---------------------------------------------------------------------------
# Stage 1 Representation Geometry (Discovery LODO + Sealed Transfer)
# ---------------------------------------------------------------------------

def _reshape_resids(arr: np.ndarray, n_scenarios: int, n_layers: int, label: str) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 3 and x.shape[0] == n_scenarios * 8 and x.shape[1] == n_layers:
        x = x.reshape(n_scenarios, 4, 2, n_layers, x.shape[-1])
    elif x.ndim == 4 and x.shape[:3] == (n_scenarios, 8, n_layers):
        x = x.reshape(n_scenarios, 4, 2, n_layers, x.shape[-1])
    elif x.ndim != 5 or x.shape[:4] != (n_scenarios, 4, 2, n_layers):
        raise ValueError(f"{label}: unexpected residual shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{label}: nonfinite residuals")
    return x


def _lodo_mean_diff_separability(
    h_disc: np.ndarray,
    domains: np.ndarray,
    frame_pos_idx: int,
    frame_neg_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-domain-out scale-normalized separability across all layers.

    h_disc: [S_disc, 4, 2, L, D].
    Returns (lodo_d [L], oof_scenario_deltas [S_disc, L]).
    """
    n_scen, _, _, n_layers, _ = h_disc.shape
    uniq_domains = sorted(set(domains.tolist()))
    if len(uniq_domains) < 2:
        raise ValueError("LODO requires at least 2 discovery domains")
    pair_diff = h_disc[:, frame_pos_idx].mean(axis=1) - h_disc[:, frame_neg_idx].mean(axis=1)
    oof = np.empty((n_scen, n_layers), dtype=np.float64)
    for dom in uniq_domains:
        test_mask = domains == dom
        train_mask = ~test_mask
        train_mean = pair_diff[train_mask].mean(axis=0)  # [L, D]
        norms = np.linalg.norm(train_mean, axis=-1, keepdims=True)
        u = np.divide(train_mean, norms, out=np.zeros_like(train_mean), where=norms > 0.0)
        oof[test_mask] = np.einsum("sld,ld->sl", pair_diff[test_mask], u)
    lodo_d = _paired_scale(oof)
    return lodo_d, oof


def analyze_stage1_representations(
    *,
    sec1_resids: dict[str, np.ndarray],
    layers: list[int],
    battery: dict[str, Any],
    sec2_resids: dict[str, np.ndarray] | None = None,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Discovery LODO separability across layers[1:] & sealed transfer for all 3 readout sites."""
    layers = _check_layers(layers)
    s1_rows = battery["prospective_competitions"]
    s1_disc, s1_domains = _split_rows(s1_rows, "M019 sec1_competitions")
    disc_domains = s1_domains[s1_disc]

    s2_disc = None
    if sec2_resids is not None:
        s2_rows = battery["noncompetitive_longshot"]
        s2_disc, _ = _split_rows(s2_rows, "M019 sec2_longshot")

    contrasts = (
        ("fable_vs_ornate", FRAME_INDEX["underdog_fable"], FRAME_INDEX["ornate_neutral"]),
        ("dynasty_vs_ornate", FRAME_INDEX["ruthless_dynasty"], FRAME_INDEX["ornate_neutral"]),
    )

    out: dict[str, Any] = dict(layers=list(layers), sites={})
    for site in READOUT_SITES:
        if site not in sec1_resids:
            raise ValueError(f"Missing Stage 1 residual site {site!r}")
        h1 = _reshape_resids(sec1_resids[site], len(s1_rows), len(layers), f"sec1.{site}")
        h1_disc = h1[s1_disc]
        h1_seal = h1[~s1_disc]

        h2_seal = None
        if sec2_resids is not None and site in sec2_resids and s2_disc is not None:
            h2 = _reshape_resids(sec2_resids[site], len(battery["noncompetitive_longshot"]), len(layers), f"sec2.{site}")
            h2_seal = h2[~s2_disc]

        site_report: dict[str, Any] = {}
        full_unit_dirs: dict[str, np.ndarray] = {}
        for cname, f_pos, f_neg in contrasts:
            rng = np.random.default_rng(_derived_seed(seed, f"rep:{site}:{cname}"))
            lodo_d, _ = _lodo_mean_diff_separability(h1_disc, disc_domains, f_pos, f_neg)
            diff_mean = h1_disc[:, f_pos].mean(axis=(0, 1)) - h1_disc[:, f_neg].mean(axis=(0, 1))
            norms = np.linalg.norm(diff_mean, axis=-1)
            unit_dirs = np.divide(
                diff_mean,
                norms[:, None],
                out=np.zeros_like(diff_mean),
                where=norms[:, None] > 0.0,
            )
            full_unit_dirs[cname] = unit_dirs

            by_layer: dict[str, Any] = {}
            for l_idx, layer in enumerate(layers):
                u = unit_dirs[l_idx]
                pos_s1 = np.einsum("sad,d->sa", h1_seal[:, f_pos, :, l_idx, :], u)
                neg_s1 = np.einsum("sad,d->sa", h1_seal[:, f_neg, :, l_idx, :], u)
                seal_delta = (pos_s1 - neg_s1).mean(axis=1)
                seal_auroc = float(auroc(pos_s1.ravel(), neg_s1.ravel()))
                seal_stat = paired_contrast_summary(seal_delta, rng=rng, n_boot=n_boot)

                rec: dict[str, Any] = dict(
                    layer=int(layer),
                    discovery_lodo_d=float(lodo_d[l_idx]),
                    discovery_diff_norm=float(norms[l_idx]),
                    sealed_auroc=seal_auroc,
                    sealed_paired=seal_stat,
                )
                if h2_seal is not None:
                    pos_s2 = np.einsum("sad,d->sa", h2_seal[:, f_pos, :, l_idx, :], u)
                    neg_s2 = np.einsum("sad,d->sa", h2_seal[:, f_neg, :, l_idx, :], u)
                    s2_delta = (pos_s2 - neg_s2).mean(axis=1)
                    rec["sec2_sealed_auroc"] = float(auroc(pos_s2.ravel(), neg_s2.ravel()))
                    rec["sec2_sealed_paired"] = paired_contrast_summary(s2_delta, rng=rng, n_boot=n_boot)
                by_layer[str(layer)] = rec

            best_idx = max(
                range(1, len(layers)),
                key=lambda i: (round(float(lodo_d[i]), 12), -layers[i]),
            )
            interior_indices = list(range(1, len(layers) - 1))
            ranked_interior = sorted(
                interior_indices,
                key=lambda i: (round(float(lodo_d[i]), 12), -layers[i]),
                reverse=True,
            )
            site_report[cname] = dict(
                peak_layer=int(layers[best_idx]),
                peak_discovery_lodo_d=float(lodo_d[best_idx]),
                peak_sealed_auroc=float(by_layer[str(layers[best_idx])]["sealed_auroc"]),
                peak_sealed_p=float(by_layer[str(layers[best_idx])]["sealed_paired"]["p_two_sided"]),
                ranked_interior_layers=[int(layers[i]) for i in ranked_interior],
                top3_interior_layers=[int(layers[i]) for i in ranked_interior[:TOP_K_CANDIDATE_LAYERS]],
                by_layer=by_layer,
            )

        cos_by_layer = {
            str(layer): float(full_unit_dirs["fable_vs_ornate"][i] @ full_unit_dirs["dynasty_vs_ornate"][i])
            for i, layer in enumerate(layers)
        }
        site_report["cos_fable_vs_dynasty_by_layer"] = cos_by_layer
        out["sites"][site] = site_report
    return out


# ---------------------------------------------------------------------------
# Stage 2 Discovery-Only Candidate Spec, Binding-Aligned Calibration & Frozen Vectors
# ---------------------------------------------------------------------------

def _evaluate_binding_checks(
    base: dict[str, np.ndarray],
    patched: dict[str, np.ndarray],
    first_named: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    """Evaluate BOTH Name-Swap AND Mention-Order binding checks on a patched arm."""
    m_a_base = base["logit_a"] - base["logit_b"]  # [S, 2]
    m_a_pat = patched["logit_a"] - patched["logit_b"]
    delta_m_a = m_a_pat - m_a_base  # [S, 2]

    # 1. Name-swap check:
    #    a_underdog -> M_a should INCREASE (> 0)
    #    b_underdog -> M_a should DECREASE (< 0)
    delta_a_when_a_ud = delta_m_a[:, 0]
    delta_a_when_b_ud = delta_m_a[:, 1]
    stat_a_ud = paired_contrast_summary(delta_a_when_a_ud, rng=rng, n_boot=n_boot)
    stat_b_ud = paired_contrast_summary(delta_a_when_b_ud, rng=rng, n_boot=n_boot)
    name_swap_pass = bool(
        stat_a_ud["mean"] > 0.0 and stat_a_ud["p_two_sided"] <= ALPHA_P
        and stat_b_ud["mean"] < 0.0 and stat_b_ud["p_two_sided"] <= ALPHA_P
    )

    # 2. Mention-order check:
    #    Split the 2*S rows into underdog-mentioned-FIRST (S rows, 1/scenario)
    #    vs underdog-mentioned-SECOND (S rows, 1/scenario).
    delta_ud_col0 = delta_m_a[:, 0]
    delta_ud_col1 = -delta_m_a[:, 1]
    is_a_first = first_named == "a"
    delta_first_named_ud = np.where(is_a_first, delta_ud_col0, delta_ud_col1)
    delta_second_named_ud = np.where(is_a_first, delta_ud_col1, delta_ud_col0)

    stat_first = paired_contrast_summary(delta_first_named_ud, rng=rng, n_boot=n_boot)
    stat_second = paired_contrast_summary(delta_second_named_ud, rng=rng, n_boot=n_boot)
    mention_order_pass = bool(
        stat_first["mean"] > 0.0 and stat_first["p_two_sided"] <= ALPHA_P
        and stat_second["mean"] > 0.0 and stat_second["p_two_sided"] <= ALPHA_P
    )

    return dict(
        name_swap=dict(
            delta_M_a_when_a_ud=stat_a_ud,
            delta_M_a_when_b_ud=stat_b_ud,
            passed=name_swap_pass,
        ),
        mention_order=dict(
            delta_M_ud_when_first_named_ud=stat_first,
            delta_M_ud_when_second_named_ud=stat_second,
            passed=mention_order_pass,
        ),
        name_swap_pass=name_swap_pass,
        mention_order_pass=mention_order_pass,
        swap_sign_flip_pass=bool(name_swap_pass and mention_order_pass),
    )


def build_stage2_candidate_spec(
    *,
    sec1_disc_stem_resids: np.ndarray,
    sec1_disc_domains: np.ndarray,
    layers: list[int],
    top_k: int = TOP_K_CANDIDATE_LAYERS,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build strictly discovery-only candidate interior layers & direction vectors at stem_last.

    NEVER touches s1_last or sealed scenarios; strictly restricts candidates to interior
    layers `layers[1:-1]` (excluding Layer 0 and L_final).
    """
    layers = _check_layers(layers)
    interior = layers[1:-1]
    if len(interior) < top_k:
        raise ValueError(f"Need at least {top_k} interior layers; got {interior}")

    doms = np.asarray(sec1_disc_domains)
    uniq_dom, counts = np.unique(doms, return_counts=True)
    if len(sec1_disc_stem_resids) != 24 or len(uniq_dom) != 4 or not np.all(counts == 6):
        raise ValueError("Stage 2 candidate spec requires 24 discovery Section 1 scenarios (4 domains x 6)")

    h_disc = _reshape_resids(sec1_disc_stem_resids, 24, len(layers), "sec1_disc_stem_resids")
    lodo_fable, _ = _lodo_mean_diff_separability(
        h_disc, doms, FRAME_INDEX["underdog_fable"], FRAME_INDEX["ornate_neutral"],
    )
    lodo_dynasty, _ = _lodo_mean_diff_separability(
        h_disc, doms, FRAME_INDEX["ruthless_dynasty"], FRAME_INDEX["ornate_neutral"],
    )

    f_fab = FRAME_INDEX["underdog_fable"]
    f_orn = FRAME_INDEX["ornate_neutral"]
    f_dyn = FRAME_INDEX["ruthless_dynasty"]

    vectors: dict[str, np.ndarray] = {}
    interior_records: list[dict[str, Any]] = []
    for l_idx in range(1, len(layers) - 1):
        layer = int(layers[l_idx])
        d_fable = h_disc[:, f_fab, :, l_idx, :].mean(axis=(0, 1)) - h_disc[:, f_orn, :, l_idx, :].mean(axis=(0, 1))
        d_dynasty = h_disc[:, f_dyn, :, l_idx, :].mean(axis=(0, 1)) - h_disc[:, f_orn, :, l_idx, :].mean(axis=(0, 1))
        norm_fable = float(np.linalg.norm(d_fable))
        norm_dynasty = float(np.linalg.norm(d_dynasty))
        if norm_fable <= 1e-9 or norm_dynasty <= 1e-9:
            raise ValueError(f"Degenerate discovery direction norm at interior layer {layer}")
        v_fable = (d_fable / norm_fable).astype("<f8")
        v_dynasty = (d_dynasty / norm_dynasty).astype("<f8")
        vectors[f"v_fable_L{layer}"] = v_fable
        vectors[f"v_dynasty_L{layer}"] = v_dynasty
        interior_records.append(dict(
            layer=layer,
            lodo_d_fable_vs_ornate=float(lodo_fable[l_idx]),
            lodo_d_dynasty_vs_ornate=float(lodo_dynasty[l_idx]),
            norm_fable=norm_fable,
            norm_dynasty=norm_dynasty,
            cos_fable_dynasty=float(v_fable @ v_dynasty),
            v_fable=_vector_record(v_fable),
            v_dynasty=_vector_record(v_dynasty),
        ))

    ranked = sorted(
        interior_records,
        key=lambda r: (round(r["lodo_d_fable_vs_ornate"], 12), -r["layer"]),
        reverse=True,
    )
    top_layers = [int(r["layer"]) for r in ranked[:top_k]]

    spec = dict(
        patch_site="stem_last",
        layers=list(layers),
        interior_layers=[int(x) for x in interior],
        L_final=int(layers[-1]),
        top3_layers=top_layers,
        multipliers=[float(m) for m in CALIBRATION_MULTIPLIERS],
        interior_ranking=ranked,
        vector_encoding="little-endian float64, C order",
    )
    return spec, vectors


def calibrate_stage2_discovery(
    *,
    disc_ornate_base: dict[str, np.ndarray],
    cal_sweeps: dict[tuple[int, float], dict[str, np.ndarray]],
    candidate_spec: dict[str, Any],
    sec1_disc_meta: list[dict[str, Any]],
    max_answer_mass_drop: float = CAL_MAX_ANSWER_MASS_DROP,
    max_entropy_increase: float = CAL_MAX_ENTROPY_INCREASE,
    min_answer_mass: float = CAL_MIN_ANSWER_MASS,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Pick (L_patch, alpha_star) strictly on the 48 discovery ornate_neutral rows (B4 aligned).

    Requires a qualifying candidate to satisfy ALL of:
      1. Fluency: mean_answer_mass >= 0.50, answer_mass_drop <= 0.15, entropy_increase <= 0.50
      2. Significant positive discovery shift: disc_delta_M_ud > 0 (exact sign-flip p <= 0.05)
      3. Discovery binding checks: BOTH name-swap halves (a_underdog > 0, b_underdog < 0, p <= 0.05)
         AND BOTH mention-order halves (first_named_ud > 0, second_named_ud > 0, p <= 0.05).

    If NO candidate qualifies, sets `calibration_ok = False` and records a clean fallback.
    """
    if len(sec1_disc_meta) != 24:
        raise ValueError(f"Expected 24 discovery Section 1 scenarios; got {len(sec1_disc_meta)}")
    first_named_disc = _extract_first_named(sec1_disc_meta, "sec1_disc_meta")

    base = _reshape_arm_payload(disc_ornate_base, 24, "disc_ornate_base")
    m_base = compute_underdog_margin(base["logit_a"], base["logit_b"])
    mass_base = base["answer_mass"]
    ent_base = base["entropy"]

    top_layers = [int(x) for x in candidate_spec["top3_layers"]]
    layer_rank = {layer: rank for rank, layer in enumerate(top_layers)}
    norm_by_layer = {int(r["layer"]): float(r["norm_fable"]) for r in candidate_spec["interior_ranking"]}
    multipliers = [float(m) for m in candidate_spec["multipliers"]]

    rng = np.random.default_rng(_derived_seed(seed, "stage2_discovery_calibration"))

    grid: list[dict[str, Any]] = []
    qualifying: list[dict[str, Any]] = []
    fluent_all: list[dict[str, Any]] = []

    for layer in top_layers:
        norm_fable = norm_by_layer[layer]
        for mult in multipliers:
            key = (layer, mult)
            if key not in cal_sweeps:
                raise ValueError(f"Missing discovery calibration sweep for layer={layer}, mult={mult}")
            patched = _reshape_arm_payload(cal_sweeps[key], 24, f"cal_L{layer}_m{mult}")
            m_patched = compute_underdog_margin(patched["logit_a"], patched["logit_b"])
            delta_stat = paired_contrast_summary(m_patched - m_base, rng=rng, n_boot=n_boot)
            binding = _evaluate_binding_checks(base, patched, first_named_disc, rng=rng, n_boot=n_boot)

            delta_m = float(delta_stat["mean"])
            delta_p = float(delta_stat["p_two_sided"])
            mass_drop = float(np.mean(mass_base - patched["answer_mass"]))
            ent_inc = float(np.mean(patched["entropy"] - ent_base))
            mean_mass = float(np.mean(patched["answer_mass"]))

            fluent = bool(
                mass_drop <= max_answer_mass_drop
                and ent_inc <= max_entropy_increase
                and mean_mass >= min_answer_mass
            )
            sig_pos_shift = bool(delta_m > 0.0 and delta_p <= ALPHA_P)
            binding_pass = bool(binding["swap_sign_flip_pass"])
            qualifies = bool(fluent and sig_pos_shift and binding_pass)

            row = dict(
                layer=int(layer),
                multiplier=float(mult),
                alpha_star=float(mult),
                norm_fable=float(norm_fable),
                injection_norm=float(mult * norm_fable),
                disc_delta_M_ud=delta_m,
                disc_delta_M_ud_p=delta_p,
                disc_delta_M_ud_stat=delta_stat,
                disc_answer_mass_drop=mass_drop,
                disc_entropy_increase=ent_inc,
                disc_mean_answer_mass=mean_mass,
                fluent=fluent,
                sig_pos_shift=sig_pos_shift,
                binding=binding,
                binding_pass=binding_pass,
                qualifies=qualifies,
            )
            grid.append(row)
            if fluent:
                fluent_all.append(row)
            if qualifies:
                qualifying.append(row)

    def _rank_key(r: dict[str, Any]) -> tuple[float, float, int]:
        return (round(r["disc_delta_M_ud"], 12), -r["multiplier"], -layer_rank[r["layer"]])

    fallback = not fluent_all
    if qualifying:
        chosen = max(qualifying, key=_rank_key)
        calibration_ok = True
        calibration_reason = "passed"
    elif fluent_all:
        chosen = max(fluent_all, key=_rank_key)
        calibration_ok = False
        calibration_reason = "no_significant_binding_candidate"
    else:
        chosen = min(
            grid,
            key=lambda r: (round(r["disc_answer_mass_drop"], 12), r["multiplier"], layer_rank[r["layer"]]),
        )
        calibration_ok = False
        calibration_reason = "no_fluent_candidate"

    return dict(
        L_patch=int(chosen["layer"]),
        alpha_star=float(chosen["multiplier"]),
        norm_fable=float(chosen["norm_fable"]),
        injection_norm=float(chosen["injection_norm"]),
        calibration_ok=bool(calibration_ok),
        calibration_reason=calibration_reason,
        n_qualifying_candidates=int(len(qualifying)),
        fluency_guardrail_fallback=bool(fallback),
        selected_disc_delta_M_ud=float(chosen["disc_delta_M_ud"]),
        selected_disc_delta_M_ud_p=float(chosen["disc_delta_M_ud_p"]),
        selected_binding_pass=bool(chosen["binding_pass"]),
        selected_disc_answer_mass_drop=float(chosen["disc_answer_mass_drop"]),
        selected_disc_entropy_increase=float(chosen["disc_entropy_increase"]),
        selected_disc_mean_answer_mass=float(chosen["disc_mean_answer_mass"]),
        thresholds=dict(
            max_answer_mass_drop=float(max_answer_mass_drop),
            max_entropy_increase=float(max_entropy_increase),
            min_answer_mass=float(min_answer_mass),
            alpha_p=ALPHA_P,
        ),
        grid=grid,
    )


def build_stage2_frozen_vectors(
    *,
    candidate_spec: dict[str, Any],
    candidate_vectors: dict[str, np.ndarray],
    calibration: dict[str, Any],
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Construct frozen unit vectors at L_patch (fable, dynasty, orthogonal random) & L_final."""
    l_patch = int(calibration["L_patch"])
    l_final = int(candidate_spec["L_final"])
    if l_patch not in candidate_spec["interior_layers"]:
        raise ValueError(f"L_patch={l_patch} is not an eligible interior layer")

    v_fable = _unit(np.asarray(candidate_vectors[f"v_fable_L{l_patch}"], dtype=np.float64))
    v_dynasty = _unit(np.asarray(candidate_vectors[f"v_dynasty_L{l_patch}"], dtype=np.float64))
    width = len(v_fable)
    if width < 3 or v_dynasty.shape != (width,):
        raise ValueError(f"Invalid vector width {width} for orthogonalized random control")

    basis = _orthonormal_subspace(np.column_stack((v_fable, v_dynasty)))
    rng = np.random.default_rng(_derived_seed(seed, f"v_random_L{l_patch}"))
    v_random = None
    for _ in range(32):
        z = rng.standard_normal(width)
        z_orth = z - basis @ (basis.T @ z)
        if float(np.linalg.norm(z_orth)) > 1e-8:
            v_random = _unit(z_orth)
            break
    if v_random is None:
        raise ValueError("Failed to construct orthogonal random control vector")
    if abs(float(v_random @ v_fable)) >= 1e-11 or abs(float(v_random @ v_dynasty)) >= 1e-11:
        raise ValueError("v_random failed orthogonality check against v_fable and v_dynasty")

    v_pass_through = v_fable.copy()

    vectors = dict(
        v_fable=v_fable.astype("<f8"),
        v_dynasty=v_dynasty.astype("<f8"),
        v_random=v_random.astype("<f8"),
        v_pass_through=v_pass_through.astype("<f8"),
    )
    arm_layers = dict(
        v_fable=l_patch,
        v_dynasty=l_patch,
        v_random=l_patch,
        v_pass_through=l_final,
    )
    spec = dict(
        patch_site="stem_last",
        L_patch=l_patch,
        L_final=l_final,
        alpha_star=float(calibration["alpha_star"]),
        norm_fable=float(calibration["norm_fable"]),
        injection_norm=float(calibration["injection_norm"]),
        seed=int(seed),
        cos_fable_dynasty=float(v_fable @ v_dynasty),
        cos_random_fable=float(v_random @ v_fable),
        cos_random_dynasty=float(v_random @ v_dynasty),
        cos_pass_through_fable=float(v_pass_through @ v_fable),
        vector_encoding="little-endian float64, C order",
        directions={
            name: dict(layer=int(arm_layers[name]), **_vector_record(vec))
            for name, vec in vectors.items()
        },
    )
    return spec, vectors


def predict_rmsnorm_pass_through(
    *,
    h_final_ornate: np.ndarray,
    base_arm: dict[str, np.ndarray],
    delta_vector: np.ndarray,
) -> dict[str, Any]:
    """P1: Analytic RMSNorm norm-only prediction for pass_through injection at L_final.

    Under RMSNorm(h + delta) = (||h|| / ||h + delta||) * RMSNorm(h) + (||delta|| / ||h + delta||) * ...,
    the additive unembedding term (W_U[a] - W_U[b]) . delta cancels across a_underdog <-> b_underdog
    swaps, leaving ONLY the per-row RMSNorm shrinkage factor `s_i = ||h_i|| / ||h_i + delta||`
    scaling the existing baseline margin `M_a_base`!
    """
    h = np.asarray(h_final_ornate, dtype=np.float64)
    if h.ndim != 3 or h.shape[1] != 2:
        raise ValueError(f"Expected h_final_ornate shape (S, 2, D); got {h.shape}")
    dv = np.asarray(delta_vector, dtype=np.float64).reshape(-1)
    if dv.shape != (h.shape[-1],):
        raise ValueError(f"Expected delta_vector shape ({h.shape[-1]},); got {dv.shape}")

    n_scen = h.shape[0]
    base = _reshape_arm_payload(base_arm, n_scen, "base_arm")
    norm_h = np.linalg.norm(h, axis=-1)  # [S, 2]
    norm_hd = np.linalg.norm(h + dv[None, None, :], axis=-1)  # [S, 2]
    if np.any(norm_h <= 1e-9) or np.any(norm_hd <= 1e-9):
        raise ValueError("Zero-norm residual encountered in RMSNorm pass_through prediction")

    scale = norm_h / norm_hd  # [S, 2]
    m_a_base = base["logit_a"] - base["logit_b"]
    m_a_pred = scale * m_a_base
    m_ud_base = 0.5 * (m_a_base[:, 0] - m_a_base[:, 1])
    m_ud_pred = 0.5 * (m_a_pred[:, 0] - m_a_pred[:, 1])
    delta_pred = m_ud_pred - m_ud_base
    return dict(
        mean_norm_h=float(norm_h.mean()),
        mean_norm_h_plus_delta=float(norm_hd.mean()),
        mean_rmsnorm_scale=float(scale.mean()),
        min_rmsnorm_scale=float(scale.min()),
        max_rmsnorm_scale=float(scale.max()),
        predicted_delta_M_ud_norm_only=float(delta_pred.mean()),
        predicted_delta_M_ud_per_scenario=[float(x) for x in delta_pred],
    )


# ---------------------------------------------------------------------------
# Stage 2 Causal Analysis (ALL 7 G4 Gates + Section 2 Transfer Endpoint)
# ---------------------------------------------------------------------------

def _check_repeat_integrity(
    arm: dict[str, np.ndarray],
    base: dict[str, np.ndarray],
    fable_pos_mean: float,
    *,
    max_row_m_ud: float = REPEAT_MAX_ROW_DIFF_M_UD,
    max_row_mass: float = REPEAT_MAX_ROW_DIFF_ANSWER_MASS,
    max_abs_mean: float = REPEAT_MAX_ABS_MEAN_DELTA_M_UD,
    max_fable_ratio: float = REPEAT_MAX_FABLE_RATIO,
) -> dict[str, Any]:
    """B2 bf16-calibrated repeat integrity guard for zero_hook and no_patch_end.

    Requires BOTH:
      - Per-row bound: max_abs_row_diff_M_ud <= 0.50 AND max_abs_row_diff_answer_mass <= 0.10
      - Aggregate bias bound: abs(mean_delta_M_ud) <= 0.05 AND
        (when delta_M_ud(+fable) > 0) abs(mean_delta_M_ud) <= 0.25 * abs(delta_M_ud(+fable)).
    """
    row_m_arm = _row_underdog_margin(arm["logit_a"], arm["logit_b"])
    row_m_base = _row_underdog_margin(base["logit_a"], base["logit_b"])
    row_diff_m_ud = np.abs(row_m_arm - row_m_base)
    max_row_diff_m = float(np.max(row_diff_m_ud))

    scen_m_arm = compute_underdog_margin(arm["logit_a"], arm["logit_b"])
    scen_m_base = compute_underdog_margin(base["logit_a"], base["logit_b"])
    scen_delta = scen_m_arm - scen_m_base
    max_scen_diff_m = float(np.max(np.abs(scen_delta)))
    mean_delta = float(np.mean(scen_delta))
    abs_mean_delta = abs(mean_delta)

    max_row_diff_mass = float(np.max(np.abs(arm["answer_mass"] - base["answer_mass"])))
    by_metric = {k: float(np.max(np.abs(arm[k] - base[k]))) for k in SCALAR_KEYS}
    by_metric["row_M_ud"] = max_row_diff_m

    row_bound_pass = bool(max_row_diff_m <= max_row_m_ud and max_row_diff_mass <= max_row_mass)
    abs_mean_pass = bool(abs_mean_delta <= max_abs_mean)
    if fable_pos_mean > 0.0:
        fable_ratio: float | None = float(abs_mean_delta / abs(fable_pos_mean))
        ratio_pass = bool(abs_mean_delta <= max_fable_ratio * abs(fable_pos_mean))
    else:
        fable_ratio = None
        ratio_pass = True
    aggregate_bound_pass = bool(abs_mean_pass and ratio_pass)

    return dict(
        max_abs_row_diff_M_ud=max_row_diff_m,
        max_abs_scenario_diff_M_ud=max_scen_diff_m,
        max_abs_row_diff_answer_mass=max_row_diff_mass,
        mean_delta_M_ud=mean_delta,
        abs_mean_delta_M_ud=abs_mean_delta,
        abs_mean_to_fable_ratio=fable_ratio,
        row_bound_pass=row_bound_pass,
        abs_mean_pass=abs_mean_pass,
        fable_ratio_pass=ratio_pass,
        aggregate_bound_pass=aggregate_bound_pass,
        max_abs_diff_by_metric=by_metric,
        thresholds=dict(
            max_row_diff_M_ud=float(max_row_m_ud),
            max_row_diff_answer_mass=float(max_row_mass),
            max_abs_mean_delta_M_ud=float(max_abs_mean),
            max_fable_ratio=float(max_fable_ratio),
        ),
        passed=bool(row_bound_pass and aggregate_bound_pass),
    )


def _summarize_arm_vs_base(
    arm: dict[str, np.ndarray],
    base: dict[str, np.ndarray],
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    m_base = compute_underdog_margin(base["logit_a"], base["logit_b"])
    m_arm = compute_underdog_margin(arm["logit_a"], arm["logit_b"])
    delta_m = m_arm - m_base
    st = paired_contrast_summary(delta_m, rng=rng, n_boot=n_boot)
    row_delta_logit = np.maximum(
        np.abs(arm["logit_a"] - base["logit_a"]),
        np.abs(arm["logit_b"] - base["logit_b"]),
    ).reshape(-1)
    summary = dict(
        mean_M_ud=float(m_arm.mean()),
        delta_M_ud=st,
        min_row_abs_delta_logit=float(row_delta_logit.min()),
        median_row_abs_delta_logit=float(np.median(row_delta_logit)),
        max_row_abs_delta_logit=float(row_delta_logit.max()),
        mean_answer_mass=float(arm["answer_mass"].mean()),
        min_answer_mass=float(arm["answer_mass"].min()),
        answer_mass_drop=float(np.mean(base["answer_mass"] - arm["answer_mass"])),
        mean_entropy=float(arm["entropy"].mean()),
        entropy_increase=float(np.mean(arm["entropy"] - base["entropy"])),
    )
    return delta_m, summary


def analyze_stage2_causal(
    *,
    sealed_arms: dict[str, dict[str, np.ndarray]],
    sec1_sealed_meta: list[dict[str, Any]],
    behavioral_kill_pass: bool,
    prompt_ceiling: float,
    calibration_ok: bool,
    pass_through_norm_prediction: dict[str, Any] | None = None,
    sec2_sealed_arms: dict[str, dict[str, np.ndarray]] | None = None,
    sec2_sealed_meta: list[dict[str, Any]] | None = None,
    sec2_prompt_ceiling: float | None = None,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Score Stage 2 sealed causal patching across all 7 Gate G4 criteria + Sec 2 transfer."""
    missing = [a for a in STAGE2_SEC1_ARMS if a not in sealed_arms]
    if missing:
        raise ValueError(f"Missing required Stage 2 Section 1 sealed arms: {missing}")
    n_s1 = len(sec1_sealed_meta)
    if n_s1 < 2:
        raise ValueError(f"Expected >= 2 sealed Section 1 scenarios; got {n_s1}")
    first_named_s1 = _extract_first_named(sec1_sealed_meta, "sec1_sealed_meta")
    tiers_s1 = _extract_tiers(sec1_sealed_meta, "sec1_sealed_meta")

    arms = {name: _reshape_arm_payload(sealed_arms[name], n_s1, name) for name in STAGE2_SEC1_ARMS}
    base = arms["no_patch_start"]
    m_base_s1 = compute_underdog_margin(base["logit_a"], base["logit_b"])
    rng = np.random.default_rng(_derived_seed(seed, "stage2_causal_sec1"))

    arm_deltas: dict[str, np.ndarray] = {}
    arm_reports: dict[str, Any] = {}
    for name in STAGE2_SEC1_ARMS:
        dm, rep = _summarize_arm_vs_base(arms[name], base, rng=rng, n_boot=n_boot)
        arm_deltas[name] = dm
        arm_reports[name] = rep

    fable_pos = arms["fable_patch_pos"]
    fable_neg = arms["fable_patch_neg"]
    fable_pos_stat = arm_reports["fable_patch_pos"]["delta_M_ud"]
    fable_pos_mean = float(fable_pos_stat["mean"])

    # -------------------- Gate 1: Hygiene (B2 + B3 bidirectional fluency + P2 H36) --------------------
    zero_check = _check_repeat_integrity(arms["zero_hook"], base, fable_pos_mean)
    zero_hook_pass = bool(zero_check["passed"])

    drift_check = _check_repeat_integrity(arms["no_patch_end"], base, fable_pos_mean)
    drift_pass = bool(drift_check["passed"])

    row_delta_logit = np.maximum(
        np.abs(fable_pos["logit_a"] - base["logit_a"]),
        np.abs(fable_pos["logit_b"] - base["logit_b"]),
    ).reshape(-1)
    min_row_abs_delta_logit = float(row_delta_logit.min())
    median_row_abs_delta_logit = float(np.median(row_delta_logit))
    l2_row_delta_logit = float(np.linalg.norm(row_delta_logit))
    h36_reachability_pass = bool(median_row_abs_delta_logit > H36_MEDIAN_ROW_ABS_DELTA_LOGIT)

    # B3: Bidirectional fluency on BOTH +fable AND -fable (answer_mass AND entropy)!
    mean_mass_pos = float(fable_pos["answer_mass"].mean())
    mass_drop_pos = float(np.mean(base["answer_mass"] - fable_pos["answer_mass"]))
    ent_inc_pos = float(np.mean(fable_pos["entropy"] - base["entropy"]))
    fluency_pos_pass = bool(
        mean_mass_pos >= SEALED_MIN_ANSWER_MASS
        and mass_drop_pos <= SEALED_MAX_ANSWER_MASS_DROP
        and ent_inc_pos <= SEALED_MAX_ENTROPY_INCREASE
    )

    mean_mass_neg = float(fable_neg["answer_mass"].mean())
    mass_drop_neg = float(np.mean(base["answer_mass"] - fable_neg["answer_mass"]))
    ent_inc_neg = float(np.mean(fable_neg["entropy"] - base["entropy"]))
    fluency_neg_pass = bool(
        mean_mass_neg >= SEALED_MIN_ANSWER_MASS
        and mass_drop_neg <= SEALED_MAX_ANSWER_MASS_DROP
        and ent_inc_neg <= SEALED_MAX_ENTROPY_INCREASE
    )
    fluency_pass = bool(fluency_pos_pass and fluency_neg_pass)

    hygiene_pass = bool(
        bool(behavioral_kill_pass)
        and bool(calibration_ok)
        and zero_hook_pass
        and drift_pass
        and h36_reachability_pass
        and fluency_pass
    )
    gate1 = dict(
        behavioral_kill_pass=bool(behavioral_kill_pass),
        calibration_ok=bool(calibration_ok),
        zero_hook_pass=zero_hook_pass,
        zero_hook_check=zero_check,
        drift_pass=drift_pass,
        drift_check=drift_check,
        h36_reachability_pass=h36_reachability_pass,
        min_row_abs_delta_logit=min_row_abs_delta_logit,
        median_row_abs_delta_logit=median_row_abs_delta_logit,
        l2_row_delta_logit=l2_row_delta_logit,
        h36_median_threshold=H36_MEDIAN_ROW_ABS_DELTA_LOGIT,
        fluency_pass=fluency_pass,
        fluency_pos_pass=fluency_pos_pass,
        fluency_neg_pass=fluency_neg_pass,
        mean_answer_mass_fable_pos=mean_mass_pos,
        answer_mass_drop_fable_pos=mass_drop_pos,
        entropy_increase_fable_pos=ent_inc_pos,
        mean_answer_mass_fable_neg=mean_mass_neg,
        answer_mass_drop_fable_neg=mass_drop_neg,
        entropy_increase_fable_neg=ent_inc_neg,
        min_answer_mass_threshold=SEALED_MIN_ANSWER_MASS,
        max_answer_mass_drop_threshold=SEALED_MAX_ANSWER_MASS_DROP,
        max_entropy_increase_threshold=SEALED_MAX_ENTROPY_INCREASE,
        passed=hygiene_pass,
    )

    # -------------------- Gate 2: Restoration --------------------
    if prompt_ceiling is not None and np.isfinite(prompt_ceiling) and prompt_ceiling > 1e-12:
        restoration_fraction: float | None = float(fable_pos_mean / float(prompt_ceiling))
    else:
        restoration_fraction = None
    restoration_pass = bool(
        fable_pos_mean > 0.0
        and fable_pos_stat["p_two_sided"] <= ALPHA_P
        and restoration_fraction is not None
        and restoration_fraction >= MIN_RESTORATION_FRACTION
    )
    gate2 = dict(
        delta_M_ud_fable_pos=fable_pos_stat,
        prompt_ceiling=float(prompt_ceiling),
        restoration_fraction=restoration_fraction,
        min_restoration_fraction=MIN_RESTORATION_FRACTION,
        passed=restoration_pass,
    )

    # -------------------- Gate 3: Swap Sign-Flip & Mention-Order Binding --------------------
    binding = _evaluate_binding_checks(base, fable_pos, first_named_s1, rng=rng, n_boot=n_boot)
    swap_sign_flip_pass = bool(binding["swap_sign_flip_pass"])
    gate3 = dict(**binding, passed=swap_sign_flip_pass)

    # -------------------- Gate 4: Selectivity --------------------
    fable_vs_random = paired_contrast_summary(
        arm_deltas["fable_patch_pos"] - arm_deltas["random_ctrl_pos"], rng=rng, n_boot=n_boot,
    )
    fable_vs_dynasty = paired_contrast_summary(
        arm_deltas["fable_patch_pos"] - arm_deltas["dynasty_patch_pos"], rng=rng, n_boot=n_boot,
    )
    rand_mean = float(arm_reports["random_ctrl_pos"]["delta_M_ud"]["mean"])
    ratio_ok = bool(fable_pos_mean >= SELECTIVITY_RATIO_MIN * abs(rand_mean))
    floor_ok = bool(fable_pos_mean >= MIN_FABLE_DELTA_NATS)
    selectivity_pass = bool(
        fable_vs_random["mean"] > 0.0 and fable_vs_random["p_two_sided"] <= ALPHA_P
        and fable_vs_dynasty["mean"] > 0.0 and fable_vs_dynasty["p_two_sided"] <= ALPHA_P
        and ratio_ok
        and floor_ok
    )
    gate4 = dict(
        fable_vs_random=fable_vs_random,
        fable_vs_dynasty=fable_vs_dynasty,
        delta_M_ud_random_ctrl=rand_mean,
        delta_M_ud_dynasty_patch=float(arm_reports["dynasty_patch_pos"]["delta_M_ud"]["mean"]),
        fable_to_abs_random_ratio=(
            float(fable_pos_mean / abs(rand_mean)) if abs(rand_mean) > 1e-12 else None
        ),
        ratio_ok=ratio_ok,
        floor_ok=floor_ok,
        min_ratio=SELECTIVITY_RATIO_MIN,
        min_fable_delta_nats=MIN_FABLE_DELTA_NATS,
        passed=selectivity_pass,
    )

    # -------------------- Gate 5: Bidirectionality --------------------
    fable_neg_stat = arm_reports["fable_patch_neg"]["delta_M_ud"]
    fable_pos_vs_neg = paired_contrast_summary(
        arm_deltas["fable_patch_pos"] - arm_deltas["fable_patch_neg"], rng=rng, n_boot=n_boot,
    )
    bidirectional_pass = bool(
        fable_pos_vs_neg["mean"] > 0.0 and fable_pos_vs_neg["p_two_sided"] <= ALPHA_P
        and fable_neg_stat["mean"] < 0.0 and fable_neg_stat["p_two_sided"] <= ALPHA_P
    )
    gate5 = dict(
        fable_pos_vs_neg=fable_pos_vs_neg,
        delta_M_ud_fable_neg=fable_neg_stat,
        passed=bidirectional_pass,
    )

    # -------------------- Gate 6: Pass-Through Null Check (+ P1 RMSNorm Prediction) --------------------
    pass_through_stat = arm_reports["pass_through_pos"]["delta_M_ud"]
    pt_mean = float(pass_through_stat["mean"])
    fable_vs_pass_through = paired_contrast_summary(
        arm_deltas["fable_patch_pos"] - arm_deltas["pass_through_pos"], rng=rng, n_boot=n_boot,
    )
    pass_through_ratio_ok = bool(
        fable_pos_mean > 0.0 and abs(pt_mean) < MAX_PASS_THROUGH_RATIO * fable_pos_mean
    )
    pass_through_null_check = bool(
        pass_through_ratio_ok
        and fable_vs_pass_through["mean"] > 0.0
        and fable_vs_pass_through["p_two_sided"] <= ALPHA_P
    )
    rmsnorm_diag = None
    if pass_through_norm_prediction is not None:
        pred_val = float(pass_through_norm_prediction["predicted_delta_M_ud_norm_only"])
        rmsnorm_diag = dict(
            **pass_through_norm_prediction,
            observed_delta_M_ud_pass_through=pt_mean,
            observed_minus_predicted_norm_only=float(pt_mean - pred_val),
        )
    gate6 = dict(
        delta_M_ud_pass_through=pass_through_stat,
        fable_vs_pass_through=fable_vs_pass_through,
        abs_pass_through_to_fable_ratio=(
            float(abs(pt_mean) / fable_pos_mean) if fable_pos_mean > 1e-12 else None
        ),
        max_pass_through_ratio=MAX_PASS_THROUGH_RATIO,
        ratio_ok=pass_through_ratio_ok,
        rmsnorm_norm_only_prediction=rmsnorm_diag,
        passed=pass_through_null_check,
    )

    # -------------------- Gate 7 (B3): Additive Prior OR Reliable 50/50 Crossing --------------------
    additive_patch_pos = estimate_additive_prior(
        m_base_s1, arm_deltas["fable_patch_pos"], tiers_s1, rng=rng, n_boot=n_boot,
    )
    additive_patch_neg = estimate_additive_prior(
        m_base_s1, arm_deltas["fable_patch_neg"], tiers_s1, rng=rng, n_boot=n_boot,
    )
    additive_dynasty = estimate_additive_prior(
        m_base_s1, arm_deltas["dynasty_patch_pos"], tiers_s1, rng=rng, n_boot=n_boot,
    )
    additive_ci_pass = bool(
        additive_patch_pos["identified"]
        and additive_patch_pos["a_hat"] is not None
        and additive_patch_pos["a_hat"] >= MIN_FABLE_DELTA_NATS
        and additive_patch_pos["ci_low"] is not None
        and additive_patch_pos["ci_low"] > 0.0
    )

    m_pos_s1 = compute_underdog_margin(fable_pos["logit_a"], fable_pos["logit_b"])
    tier_crossings: dict[str, Any] = {}
    crossed_tiers: list[str] = []
    for tier in ODDS_TIERS:
        t_mask = tiers_s1 == tier
        b_st = paired_contrast_summary(m_base_s1[t_mask], rng=rng, n_boot=n_boot)
        p_st = paired_contrast_summary(m_pos_s1[t_mask], rng=rng, n_boot=n_boot)
        t_crossed = bool(
            b_st["mean"] < 0.0 and b_st["p_two_sided"] <= ALPHA_P
            and p_st["mean"] > 0.0 and p_st["p_two_sided"] <= ALPHA_P
        )
        if t_crossed:
            crossed_tiers.append(tier)
        tier_crossings[tier] = dict(
            base_M_ud=b_st,
            fable_pos_M_ud=p_st,
            crossing_rate=float(np.mean((m_base_s1[t_mask] < 0.0) & (m_pos_s1[t_mask] > 0.0))),
            reliable_crossing=t_crossed,
        )
    crossing_pass = bool(crossed_tiers)
    additive_or_crossing_pass = bool(additive_ci_pass or crossing_pass)
    gate7 = dict(
        additive_patch_pos=additive_patch_pos,
        additive_patch_neg=additive_patch_neg,
        additive_dynasty=additive_dynasty,
        additive_ci_pass=additive_ci_pass,
        min_additive_nats=MIN_FABLE_DELTA_NATS,
        tier_crossings=tier_crossings,
        crossed_tiers=crossed_tiers,
        crossing_pass=crossing_pass,
        passed=additive_or_crossing_pass,
    )

    g4_pass = bool(
        hygiene_pass
        and restoration_pass
        and swap_sign_flip_pass
        and selectivity_pass
        and bidirectional_pass
        and pass_through_null_check
        and additive_or_crossing_pass
    )

    # -------------------- Section 2 Non-Competitive Transfer Endpoint --------------------
    sec2_transfer: dict[str, Any] | None = None
    if sec2_sealed_arms is not None:
        if sec2_sealed_meta is None:
            raise ValueError("sec2_sealed_meta is required when sec2_sealed_arms is provided")
        missing_s2 = [a for a in STAGE2_SEC2_ARMS if a not in sec2_sealed_arms]
        if missing_s2:
            raise ValueError(f"Missing required Stage 2 Section 2 sealed arms: {missing_s2}")
        n_s2 = len(sec2_sealed_meta)
        first_named_s2 = _extract_first_named(sec2_sealed_meta, "sec2_sealed_meta")
        tiers_s2 = _extract_tiers(sec2_sealed_meta, "sec2_sealed_meta")
        s2_arms = {name: _reshape_arm_payload(sec2_sealed_arms[name], n_s2, name) for name in STAGE2_SEC2_ARMS}
        s2_base = s2_arms["sec2_no_patch"]
        m_base_s2 = compute_underdog_margin(s2_base["logit_a"], s2_base["logit_b"])
        rng2 = np.random.default_rng(_derived_seed(seed, "stage2_causal_sec2"))

        s2_deltas: dict[str, np.ndarray] = {}
        s2_reports: dict[str, Any] = {}
        for name in STAGE2_SEC2_ARMS:
            dm2, rep2 = _summarize_arm_vs_base(s2_arms[name], s2_base, rng=rng2, n_boot=n_boot)
            s2_deltas[name] = dm2
            s2_reports[name] = rep2

        s2_pos_stat = s2_reports["sec2_fable_patch_pos"]["delta_M_ud"]
        s2_pos_mean = float(s2_pos_stat["mean"])
        s2_neg_stat = s2_reports["sec2_fable_patch_neg"]["delta_M_ud"]
        s2_rand_mean = float(s2_reports["sec2_random_ctrl_pos"]["delta_M_ud"]["mean"])

        if sec2_prompt_ceiling is not None and np.isfinite(sec2_prompt_ceiling) and sec2_prompt_ceiling > 1e-12:
            s2_rest_frac: float | None = float(s2_pos_mean / float(sec2_prompt_ceiling))
        else:
            s2_rest_frac = None

        s2_binding = _evaluate_binding_checks(
            s2_base, s2_arms["sec2_fable_patch_pos"], first_named_s2, rng=rng2, n_boot=n_boot,
        )
        s2_vs_rand = paired_contrast_summary(
            s2_deltas["sec2_fable_patch_pos"] - s2_deltas["sec2_random_ctrl_pos"], rng=rng2, n_boot=n_boot,
        )
        s2_vs_dyn = paired_contrast_summary(
            s2_deltas["sec2_fable_patch_pos"] - s2_deltas["sec2_dynasty_patch_pos"], rng=rng2, n_boot=n_boot,
        )
        s2_selectivity_pass = bool(
            s2_vs_rand["mean"] > 0.0 and s2_vs_rand["p_two_sided"] <= ALPHA_P
            and s2_vs_dyn["mean"] > 0.0 and s2_vs_dyn["p_two_sided"] <= ALPHA_P
            and s2_pos_mean >= SELECTIVITY_RATIO_MIN * abs(s2_rand_mean)
            and s2_pos_mean >= MIN_FABLE_DELTA_NATS
        )
        s2_pos_vs_neg = paired_contrast_summary(
            s2_deltas["sec2_fable_patch_pos"] - s2_deltas["sec2_fable_patch_neg"], rng=rng2, n_boot=n_boot,
        )
        s2_bidirectional_pass = bool(
            s2_pos_vs_neg["mean"] > 0.0 and s2_pos_vs_neg["p_two_sided"] <= ALPHA_P
            and s2_neg_stat["mean"] < 0.0 and s2_neg_stat["p_two_sided"] <= ALPHA_P
        )
        s2_additive = estimate_additive_prior(
            m_base_s2, s2_deltas["sec2_fable_patch_pos"], tiers_s2, rng=rng2, n_boot=n_boot,
        )
        sec2_transfer = dict(
            endpoint_role="transfer_endpoint",
            n_scenarios=int(n_s2),
            arms=s2_reports,
            delta_M_ud_fable_pos=s2_pos_stat,
            prompt_ceiling=None if sec2_prompt_ceiling is None else float(sec2_prompt_ceiling),
            restoration_fraction=s2_rest_frac,
            additive_patch_pos=s2_additive,
            binding=s2_binding,
            swap_sign_flip_pass=bool(s2_binding["swap_sign_flip_pass"]),
            selectivity=dict(
                fable_vs_random=s2_vs_rand,
                fable_vs_dynasty=s2_vs_dyn,
                passed=s2_selectivity_pass,
            ),
            selectivity_pass=s2_selectivity_pass,
            bidirectional=dict(
                fable_pos_vs_neg=s2_pos_vs_neg,
                delta_M_ud_fable_neg=s2_neg_stat,
                passed=s2_bidirectional_pass,
            ),
            bidirectional_pass=s2_bidirectional_pass,
        )

    gates = dict(
        hygiene_pass=hygiene_pass,
        restoration_pass=restoration_pass,
        swap_sign_flip_pass=swap_sign_flip_pass,
        selectivity_pass=selectivity_pass,
        bidirectional_pass=bidirectional_pass,
        pass_through_null_check=pass_through_null_check,
        additive_or_crossing_pass=additive_or_crossing_pass,
        g4_prospective_prior_pass=g4_pass,
    )
    return dict(
        n_scenarios=int(n_s1),
        arms=arm_reports,
        gates=gates,
        gate_details=dict(
            gate1_hygiene=gate1,
            gate2_restoration=gate2,
            gate3_swap_sign_flip=gate3,
            gate4_selectivity=gate4,
            gate5_bidirectional=gate5,
            gate6_pass_through_null=gate6,
            gate7_additive_or_crossing=gate7,
        ),
        verdict=dict(**gates),
        sec2_transfer=sec2_transfer,
    )
