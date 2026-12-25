"""Offline M024 statistical & discovery-tournament engine (Revision 2): Readout-Window
Signed Causal Attention-Head Tournament & Sparse-vs-Distributed Discriminator.

Pure NumPy/SciPy scoring with zero network, torch, or nnsight dependencies.
Strict discovery/sealed isolation: no sealed data ever enters any tournament
round, band/layer/chunk selection, or head-mask construction function.

Scientific purpose (fixing M023 Test B cleanly before any M024 sealed arm):
  - Restricts discovery strictly inside pre-fixed, model-architecture-frozen
    readout windows localized by verified M023 Test A (`blocks 30..59` on
    `Qwen/Qwen2.5-72B-Instruct`, `blocks 10..24` on `Qwen/Qwen3-14B`).
  - Runs a 3-round discovery-only signed causal knockout tournament
    (Band Screen -> Single-Layer Screen -> ALL-chunk Head-Chunk Screen ordered by
    outlier-proof pooled ratio `sum_s(rc_raw) / (sum_s(bland_sq) + 1e-8)`) with
    `min(raw, gain_adj)` discovery scoring, fail-closed sentinel/fluency hygiene,
    and per-layer selection cap `max_chunks_per_layer = 3` (`<= 37.5%` per layer)
    to freeze `win_causal_k5pct` (exact 5.0% of readout window = 1.875% of model).
  - Pairs `win_causal_k5pct` against 3 exact layer-histogram-matched random
    controls (`rand_win_layer_s0/1/2`), an exact Hungarian 1-to-1
    layer-and-`z_disp_norm`-matched non-treatment control (`rand_win_norm_exact`,
    matching exact `||z_role - z_bland||` intervention displacement norm!), a
    secondary in-window consistency control (`win_role_consist_k5pct`), in-window
    reachability (`win_band_all`), complementary out-of-window knockout
    (`outside_window_all`), and full-model hook validation (`all_heads_s2_bland`).
  - Applies M023's audited Walsh-Hadamard gain-invariant gate, all-arm sentinel
    and control-arm fluency fail-closed hygiene, `window_reachability_indeterminate`
    gating, and the pre-registered 3-way scientific outcome matrix with explicit
    `n=12` sign-flip & full-gate MDE.
"""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.archetype_hunt.m022_role_transplant_metrics import compute_role_margin
from scripts.archetype_hunt.m023_role_retrieval_metrics import (
    ALPHA,
    ALL_HEADS_REACHABILITY_NOTE,
    DEFAULT_N_BOOT,
    EXACT_SIGN_FLIP_MAX_N,
    HISTORY_INDEX,
    HISTORY_SLOTS,
    MAX_ENTROPY_INCREASE,
    MAX_MASS_DROP,
    MAX_SENTINEL_DRIFT,
    MAX_SENTINEL_MEAN_DRIFT,
    MC_SIGN_FLIP_DRAWS,
    MIN_ALL_HEADS_REACHABILITY,
    MIN_ANSWER_MASS,
    MIN_GAP_REDUCTION_FRACTION,
    MIN_GAP_REDUCTION_NATS,
    MIN_LAMBDA_GAIN,
    MIN_NON_ROLE_RMS,
    OPTION_ORDERS,
    ORDER_INDEX,
    ROLE_PAIR,
    SCALAR_KEYS,
    VALENCE_GROUP,
    _check_fluency,
    _check_sentinel_drift,
    _heads_list_to_by_layer,
    _layer_histogram,
    _normalize_scalars_3x2,
    _row_role_margin,
    _summarize_activation_attribution_split,
    _summarize_behavioral_split,
    _walsh_hadamard_components,
    bootstrap_mean_ci,
    compute_paired_mde,
    estimate_walsh_hadamard_gain,
    exact_two_sided_sign_flip_test,
    holm_bonferroni_adjust,
    paired_contrast_summary,
)

_EPS = np.finfo(float).eps

# M024 pre-registered thresholds.
MIN_WINDOW_REACHABILITY_FRACTION = 0.50

# Canonical Stage 3 sealed arm vocabulary (exact 9 arms).
PRIMARY_ARM = "win_causal_k5pct"
SECONDARY_ARM = "win_role_consist_k5pct"
RANDOM_LAYER_ARMS = (
    "rand_win_layer_s0",
    "rand_win_layer_s1",
    "rand_win_layer_s2",
)
NORM_MATCHED_ARM = "rand_win_norm_exact"
WINDOW_ALL_ARM = "win_band_all"
OUTSIDE_WINDOW_ARM = "outside_window_all"
ALL_HEADS_ARM = "all_heads_s2_bland"

ALL_STAGE3_ARMS = (
    PRIMARY_ARM,
    SECONDARY_ARM,
    *RANDOM_LAYER_ARMS,
    NORM_MATCHED_ARM,
    WINDOW_ALL_ARM,
    OUTSIDE_WINDOW_ARM,
    ALL_HEADS_ARM,
)

OUTCOME_LABELS = (
    "sparse_readout_head_circuit",
    "distributed_within_readout_window_at_mde",
    "window_bypass_or_diffuse_across_depth",
    "invalid_or_uninterpretable",
)

# Pre-fixed readout windows frozen by model architecture before any M024 sealed arm.
# Revision 2 (B4 + N1): screen ALL 8 chunks per top layer (`n_screen_chunks_per_layer = 8`)
# and cap per-layer selection at `max_chunks_per_layer = 3` (`<= 37.5%` per layer, leaving
# `>= 62.5%` non-treatment heads for exact 1-to-1 Hungarian displacement-norm matching!).
PINNED_WINDOW_SPECS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen2.5-72B-Instruct": dict(
        n_layers=80,
        n_heads=64,
        window_start=30,
        window_stop=60,
        band_size=5,
        n_top_bands=2,
        n_top_layers=4,
        chunk_size=8,
        n_screen_chunks_per_layer=8,
        k_chunks=12,
        max_chunks_per_layer=3,
    ),
    "Qwen/Qwen3-14B": dict(
        n_layers=40,
        n_heads=40,
        window_start=10,
        window_stop=25,
        band_size=3,
        n_top_bands=2,
        n_top_layers=3,
        chunk_size=5,
        n_screen_chunks_per_layer=8,
        k_chunks=6,
        max_chunks_per_layer=3,
    ),
}


def _derived_seed(seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"m024:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def compute_pooled_role_consistency_ratio(
    z_s2_role_consistency_raw: np.ndarray,
    z_bland_sq: np.ndarray,
) -> np.ndarray:
    """Outlier-proof pooled ratio across discovery scenarios:
    `sum_s(z_s2_role_consistency_raw[s, L, h]) / (sum_s(z_bland_sq[s, L, h]) + 1e-8)`.

    Eliminates single-scenario small-denominator ratio explosions where one scenario
    with tiny `bland_sq` dominates an unweighted mean of per-scenario ratios.
    """
    rc = np.asarray(z_s2_role_consistency_raw, dtype=np.float64)
    bsq = np.asarray(z_bland_sq, dtype=np.float64)
    if rc.ndim != 3 or bsq.shape != rc.shape:
        raise ValueError(f"Expected matching 3D (S, L, H) arrays; got {rc.shape} vs {bsq.shape}")
    if not (np.isfinite(rc).all() and np.isfinite(bsq).all()):
        raise ValueError("Nonfinite entries in pooled role consistency inputs")
    if np.any(bsq < 0.0):
        raise ValueError("Negative entries in z_bland_sq")
    return rc.sum(axis=0) / (bsq.sum(axis=0) + 1e-8)


# ---------------------------------------------------------------------------
# Pre-Fixed Readout Window & Tournament Plan Builder
# ---------------------------------------------------------------------------

def build_window_tournament_plan(
    n_layers: int,
    n_heads: int,
    *,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Build deterministic pre-fixed readout-window tournament geometry.

    Uses exact frozen M024 Revision 2 specifications for:
      - `Qwen/Qwen2.5-72B-Instruct`: `80` layers × `64` heads, `blocks 30..59`,
        `6` bands -> top `2` (`10` layers) -> top `4` layers -> ALL `8` chunks/layer
        (`32` chunks screened) -> top `12` chunks capped at `<= 3` chunks/layer
        (`k_5pct_window = 96` heads = `5.0%` of window = `1.875%` of total model).
      - `Qwen/Qwen3-14B`: `40` layers × `40` heads, `blocks 10..24`, `5` bands ->
        top `2` (`6` layers) -> top `3` layers -> ALL `8` chunks/layer (`24` chunks
        screened) -> top `6` chunks capped at `<= 3` chunks/layer (`k_5pct_window = 30`
        heads = `5.0%` of window = `1.875%` of total model).
    Generalizes cleanly for arbitrary/tiny test models.
    """
    n_l = int(n_layers)
    n_h = int(n_heads)
    if n_l < 2 or n_h < 2:
        raise ValueError(f"M024 requires n_layers >= 2 and n_heads >= 2; got ({n_l}, {n_h})")

    pinned = None
    if model_id is not None and model_id in PINNED_WINDOW_SPECS:
        spec = PINNED_WINDOW_SPECS[model_id]
        if n_l == spec["n_layers"] and n_h == spec["n_heads"]:
            pinned = spec
    elif model_id is None:
        for spec in PINNED_WINDOW_SPECS.values():
            if n_l == spec["n_layers"] and n_h == spec["n_heads"]:
                pinned = spec
                break

    if pinned is not None:
        w_start = int(pinned["window_start"])
        w_stop = int(pinned["window_stop"])
        window_blocks = list(range(w_start, w_stop))
        band_size = int(pinned["band_size"])
        bands = [
            list(range(st, st + band_size))
            for st in range(w_start, w_stop, band_size)
        ]
        n_top_bands = int(pinned["n_top_bands"])
        n_top_layers = int(pinned["n_top_layers"])
        chunk_size = int(pinned["chunk_size"])
        n_chunks_per_layer = n_h // chunk_size
        n_screen_chunks_per_layer = int(pinned["n_screen_chunks_per_layer"])
        k_chunks = int(pinned["k_chunks"])
        max_chunks_per_layer = int(pinned["max_chunks_per_layer"])
        source_kind = "pinned_architecture"
    else:
        if n_l >= 4:
            w_start = max(1, int(round(0.25 * n_l)))
            w_stop = min(n_l - 1, max(w_start + 2, int(round(0.75 * n_l))))
        else:
            w_start = 0
            w_stop = n_l
        window_blocks = list(range(w_start, w_stop))
        win_len = len(window_blocks)

        target_bands = min(6, max(2, win_len // 2)) if win_len >= 2 else 1
        bands = [
            [int(x) for x in arr.tolist()]
            for arr in np.array_split(np.asarray(window_blocks, dtype=int), target_bands)
            if len(arr) > 0
        ]
        n_top_bands = min(2, len(bands))
        min_screened_layers = sum(len(b) for b in sorted(bands, key=len)[:n_top_bands])
        n_top_layers = max(1, min(min_screened_layers, max(1, min_screened_layers // 2)))

        chunk_size = 1
        for desired_chunks in (8, 4, 2):
            if n_h >= desired_chunks and n_h % desired_chunks == 0:
                chunk_size = n_h // desired_chunks
                break
        n_chunks_per_layer = n_h // chunk_size
        # B4: screen ALL chunks in every selected layer (0 heads dropped before causal test!).
        n_screen_chunks_per_layer = n_chunks_per_layer
        # N1: cap per-layer selection at <= 3 chunks and <= half of layer for exact 0-overlap matching.
        max_chunks_per_layer = max(1, min(3, n_chunks_per_layer // 2))
        max_feasible_chunks = n_top_layers * max_chunks_per_layer
        total_win_heads = win_len * n_h
        raw_k = max(chunk_size, int(round(0.05 * total_win_heads)))
        k_chunks = max(1, min(max_feasible_chunks, int(round(raw_k / chunk_size))))
        source_kind = "generalized"

    window_set = set(window_blocks)
    outside_window_blocks = [L for L in range(n_l) if L not in window_set]
    total_heads = n_l * n_h
    total_window_heads = len(window_blocks) * n_h
    k_5pct_window = k_chunks * chunk_size
    n_screen_layers_expected = sum(len(b) for b in bands[:n_top_bands])
    n_screen_chunks_total = n_top_layers * n_screen_chunks_per_layer

    flat_bands = [L for b in bands for L in b]
    if flat_bands != window_blocks:
        raise ValueError(f"Bands do not partition window_blocks: {bands} vs {window_blocks}")
    if n_h % chunk_size != 0 or n_chunks_per_layer * chunk_size != n_h:
        raise ValueError(f"chunk_size={chunk_size} does not divide n_heads={n_h}")
    if n_screen_chunks_per_layer > n_chunks_per_layer:
        raise ValueError("n_screen_chunks_per_layer exceeds n_chunks_per_layer")
    if max_chunks_per_layer < 1 or max_chunks_per_layer > n_screen_chunks_per_layer:
        raise ValueError(f"Invalid max_chunks_per_layer={max_chunks_per_layer}")
    if k_chunks > n_top_layers * max_chunks_per_layer:
        raise ValueError(
            f"k_chunks={k_chunks} exceeds n_top_layers * max_chunks_per_layer "
            f"({n_top_layers * max_chunks_per_layer})"
        )
    if k_5pct_window > total_window_heads:
        raise ValueError(f"k_5pct_window={k_5pct_window} exceeds total_window_heads={total_window_heads}")

    return dict(
        model_id=model_id,
        plan_source=source_kind,
        n_layers=n_l,
        n_heads=n_h,
        total_heads=total_heads,
        window_blocks=window_blocks,
        outside_window_blocks=outside_window_blocks,
        n_window_layers=len(window_blocks),
        n_outside_layers=len(outside_window_blocks),
        total_window_heads=total_window_heads,
        bands=bands,
        n_bands=len(bands),
        n_top_bands=n_top_bands,
        n_screen_layers_expected=n_screen_layers_expected,
        n_top_layers=n_top_layers,
        chunk_size=chunk_size,
        n_chunks_per_layer=n_chunks_per_layer,
        n_screen_chunks_per_layer=n_screen_chunks_per_layer,
        n_screen_chunks_total=n_screen_chunks_total,
        max_chunks_per_layer=max_chunks_per_layer,
        k_chunks=k_chunks,
        k_5pct_window=k_5pct_window,
        window_head_fraction=float(k_5pct_window / total_window_heads),
        total_head_fraction=float(k_5pct_window / total_heads),
    )


# ---------------------------------------------------------------------------
# Stage 1 Analysis (Strict Discovery / Sealed Separation)
# ---------------------------------------------------------------------------

def analyze_stage1_windowed(
    *,
    disc_data: dict[str, np.ndarray],
    disc_meta: Sequence[dict[str, Any]],
    seal_data: dict[str, np.ndarray],
    seal_meta: Sequence[dict[str, Any]],
    plan: dict[str, Any],
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Summarize Stage 1 behavioral baselines (with N5 `discovery_gap_significant`),
    zero-`.weight` layer-level Attention vs MLP activation attribution & residual
    conservation, and in-window discovery pooled-ratio diagnostics (strictly
    discovery/sealed separated).
    """
    n_disc = len(disc_meta)
    n_seal = len(seal_meta)
    if n_disc < 2 or n_seal < 2:
        raise ValueError(f"Expected >= 2 discovery and sealed scenarios; got ({n_disc}, {n_seal})")

    disc_scalars = _normalize_scalars_3x2(disc_data, n_disc, "sec1_discovery")
    seal_scalars = _normalize_scalars_3x2(seal_data, n_seal, "sec1_sealed")

    disc_beh = _summarize_behavioral_split(
        disc_scalars, seed=seed, n_boot=n_boot, tag="m024:beh:sec1_discovery",
    )
    seal_beh = _summarize_behavioral_split(
        seal_scalars, seed=seed, n_boot=n_boot, tag="m024:beh:sec1_sealed",
    )
    # N5: explicit discovery_gap_significant flag (positive and p <= 0.05).
    disc_gap_sig = bool(
        float(disc_beh["role_gap"]["mean"]) > 0.0
        and float(disc_beh["role_gap"]["p_two_sided"]) <= ALPHA
    )
    disc_beh["discovery_gap_significant"] = disc_gap_sig
    behavioral = dict(
        sec1_discovery=disc_beh,
        sec1_sealed=seal_beh,
        discovery_gap_significant=disc_gap_sig,
    )

    def _attrib_for(d: dict[str, np.ndarray], n_scen: int) -> dict[str, Any]:
        rcos = np.asarray(d["resid_conserv_cos"], dtype=np.float64) if "resid_conserv_cos" in d else None
        rerr = np.asarray(d["resid_conserv_rel_err"], dtype=np.float64) if "resid_conserv_rel_err" in d else None
        if rcos is not None and rcos.shape == (n_scen * 6,):
            rcos = rcos.reshape(n_scen, 3, 2)
        if rerr is not None and rerr.shape == (n_scen * 6,):
            rerr = rerr.reshape(n_scen, 3, 2)
        return _summarize_activation_attribution_split(
            d["attn_last_decision_raw"],
            d["mlp_last_decision_raw"],
            d["attn_last_energy_raw"],
            d["mlp_last_energy_raw"],
            attn_last_role_raw=d.get("attn_last_role_raw"),
            mlp_last_role_raw=d.get("mlp_last_role_raw"),
            resid_conserv_cos=rcos,
            resid_conserv_rel_err=rerr,
        )

    activation_attribution = dict(
        sec1_discovery=_attrib_for(disc_data, n_disc),
        sec1_sealed=_attrib_for(seal_data, n_seal),
    )

    n_layers = int(plan["n_layers"])
    n_heads = int(plan["n_heads"])
    disc_rc_raw = np.asarray(disc_data["z_s2_role_consistency_raw"], dtype=np.float64)
    disc_zbn = np.asarray(disc_data["z_bland_norm"], dtype=np.float64)
    disc_bsq = (
        np.asarray(disc_data["z_bland_sq"], dtype=np.float64)
        if "z_bland_sq" in disc_data
        else (disc_zbn ** 2)
    )
    disc_zdisp = (
        np.asarray(disc_data["z_disp_norm"], dtype=np.float64)
        if "z_disp_norm" in disc_data
        else disc_zbn
    )
    if disc_rc_raw.shape != (n_disc, n_layers, n_heads) or not np.isfinite(disc_rc_raw).all():
        raise ValueError(
            f"Expected finite disc z_s2_role_consistency_raw shape {(n_disc, n_layers, n_heads)}; got {disc_rc_raw.shape}"
        )
    if disc_zbn.shape != (n_disc, n_layers, n_heads) or not np.isfinite(disc_zbn).all():
        raise ValueError(
            f"Expected finite disc z_bland_norm shape {(n_disc, n_layers, n_heads)}; got {disc_zbn.shape}"
        )
    if disc_zdisp.shape != (n_disc, n_layers, n_heads) or not np.isfinite(disc_zdisp).all():
        raise ValueError(
            f"Expected finite disc z_disp_norm shape {(n_disc, n_layers, n_heads)}; got {disc_zdisp.shape}"
        )

    pooled_rc = compute_pooled_role_consistency_ratio(disc_rc_raw, disc_bsq)  # (L, H)
    zbn_mean = disc_zbn.mean(axis=0)  # (L, H)
    zdisp_mean = disc_zdisp.mean(axis=0)  # (L, H)
    win_blocks = [int(L) for L in plan["window_blocks"]]
    win_coords = [(L, h) for L in win_blocks for h in range(n_heads)]
    ranked_win = sorted(win_coords, key=lambda c: (-float(pooled_rc[c[0], c[1]]), c[0], c[1]))
    win_vals = np.asarray([pooled_rc[L, h] for L, h in win_coords], dtype=np.float64)

    discovery_window_diagnostics = dict(
        window_blocks=win_blocks,
        n_window_heads=len(win_coords),
        ordering_metric="pooled_z_s2_role_consistency_ratio",
        positive_role_consistency_count=int(np.sum(win_vals > 0.0)),
        positive_role_consistency_fraction=float(np.mean(win_vals > 0.0)),
        mean_pooled_z_s2_role_consistency=float(win_vals.mean()),
        top_25_window_role_consistency_heads=[
            dict(
                layer=int(L),
                head=int(h),
                pooled_z_s2_role_consistency=float(pooled_rc[L, h]),
                z_disp_norm_mean=float(zdisp_mean[L, h]),
                z_bland_norm_mean=float(zbn_mean[L, h]),
            )
            for L, h in ranked_win[:min(25, len(ranked_win))]
        ],
    )

    return dict(
        behavioral=behavioral,
        discovery_gap_significant=disc_gap_sig,
        activation_attribution=activation_attribution,
        discovery_window_diagnostics=discovery_window_diagnostics,
    )


# ---------------------------------------------------------------------------
# Stage 2: Strictly Discovery-Only Signed Causal Head Tournament (B1 + B2 + B4 + N1)
# ---------------------------------------------------------------------------

def score_discovery_knockout_arm(
    disc_clean_scalars: dict[str, np.ndarray],
    disc_abl_scalars: dict[str, np.ndarray],
    *,
    n_scenarios: int,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
    label: str = "disc_arm",
) -> dict[str, Any]:
    """Score one Stage 2 discovery knockout arm (STRICTLY discovery data only!).

    B1 hardened scoring rules:
      - `gain_adj_delta_gap_disc` ALWAYS floors the denominator at `MIN_LAMBDA_GAIN`
        (`0.25`) — NEVER `1e-6`.
      - Identifiable arms (`lambda_non_role > 0.25` and CI lower `> 0.25`) are scored
        by **`min(delta_gap_disc, gain_adj_delta_gap_disc)`** so noisy `lambda > 1`
        can never grant an inflated bonus above raw `delta_gap_disc`.
      - When the clean baseline IS identifiable (`non_role_rms >= 0.25`), any arm
        whose `lambda_non_role` is unidentifiable (`<= 0.25` or CI lower `<= 0.25`)
        receives `lambda_rank_tier = 0`, ranking strictly BELOW all identifiable
        arms (`lambda_rank_tier = 1`).
      - Raw-only fallback is used ONLY when clean `non_role_rms < 0.25`.
    """
    clean = _normalize_scalars_3x2(disc_clean_scalars, n_scenarios, f"{label}.clean")
    abl = _normalize_scalars_3x2(disc_abl_scalars, n_scenarios, f"{label}.abl")
    i_a, i_b, i_bl = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"], HISTORY_INDEX["bland_neutral"]

    clean_m = compute_role_margin(clean["logit_a"], clean["logit_b"])
    abl_m = compute_role_margin(abl["logit_a"], abl["logit_b"])
    clean_gap = clean_m[:, i_a] - clean_m[:, i_b]
    abl_gap = abl_m[:, i_a] - abl_m[:, i_b]
    mean_clean_gap = float(clean_gap.mean())

    d_gap = clean_gap - abl_gap
    delta_gap_disc = float(d_gap.mean())
    red_frac = float(delta_gap_disc / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0

    wh = estimate_walsh_hadamard_gain(
        clean, abl, seed=_derived_seed(seed, f"disc_wh:{label}"), n_boot=n_boot,
    )
    lam_nr = float(wh["lambda_non_role"])
    # B1: ALWAYS floor denominator at MIN_LAMBDA_GAIN (0.25), never 1e-6!
    ga_gap = clean_gap - abl_gap / max(lam_nr, MIN_LAMBDA_GAIN)
    gain_adj_delta_gap_disc = float(ga_gap.mean())
    ga_frac = float(gain_adj_delta_gap_disc / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0

    clean_non_role_identifiable = bool(wh["non_role_rms"] >= MIN_NON_ROLE_RMS)
    lambda_identifiable = bool(wh["non_role_identifiable"])

    if lambda_identifiable:
        selection_score = min(delta_gap_disc, gain_adj_delta_gap_disc)
        score_basis = "min_raw_and_gain_adj_delta_gap_disc"
        used_raw_fallback = False
        lambda_rank_tier = 1
    elif not clean_non_role_identifiable:
        selection_score = delta_gap_disc
        score_basis = "raw_delta_gap_disc_fallback_clean_non_role_unidentifiable"
        used_raw_fallback = True
        lambda_rank_tier = 1
    else:
        # Clean non-role baseline IS identifiable, yet this arm's lambda is unidentifiable/collapsed -> demote!
        selection_score = min(delta_gap_disc, gain_adj_delta_gap_disc)
        score_basis = "lambda_unidentifiable_demoted"
        used_raw_fallback = False
        lambda_rank_tier = 0

    clean_roles = {k: v[:, [i_a, i_b], :] for k, v in clean.items()}
    abl_roles = {k: v[:, [i_a, i_b], :] for k, v in abl.items()}
    clean_bl = {k: v[:, [i_bl], :] for k, v in clean.items()}
    abl_bl = {k: v[:, [i_bl], :] for k, v in abl.items()}

    flu = _check_fluency(abl_roles, clean_roles)
    sent = _check_sentinel_drift(abl_bl, clean_bl)

    return dict(
        label=label,
        clean_gap_disc=mean_clean_gap,
        ablated_gap_disc=float(abl_gap.mean()),
        delta_gap_disc=delta_gap_disc,
        gap_reduction_fraction_disc=red_frac,
        gain_adj_delta_gap_disc=gain_adj_delta_gap_disc,
        gain_adj_reduction_fraction_disc=ga_frac,
        selection_score=float(selection_score),
        score_basis=score_basis,
        used_raw_fallback=used_raw_fallback,
        clean_non_role_identifiable=clean_non_role_identifiable,
        lambda_identifiable=lambda_identifiable,
        lambda_rank_tier=int(lambda_rank_tier),
        walsh_hadamard_gain=wh,
        fluency=flu,
        fluency_pass=bool(flu["passed"]),
        sentinel=sent,
        sentinel_pass=bool(sent["passed"]),
    )


def _assert_discovery_sentinel_pass(reports: Sequence[dict[str, Any]], round_name: str) -> None:
    """B2 fail-closed guard: raise immediately if ANY discovery arm exhibits sentinel drift."""
    for rep in reports:
        if not bool(rep["sentinel_pass"]):
            sent = rep["sentinel"]
            raise ValueError(
                f"{round_name} discovery sentinel drift failed for {rep['label']}: "
                f"max_abs_drift={sent['max_abs_drift']:.6f}, mean_abs_drift={sent['mean_abs_drift']:.6f}"
            )


def select_round21_top_bands(
    *,
    plan: dict[str, Any],
    disc_clean_scalars: dict[str, np.ndarray],
    band_knockouts: dict[int, dict[str, np.ndarray]],
    n_scenarios: int,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Round 2.1 (Discovery-Only Band Screen): fail closed on any sentinel drift or
    insufficient fluency-passing bands; rank by `(fluency_pass, lambda_rank_tier,
    selection_score, delta_gap_disc, -first_layer)`.
    """
    bands: list[list[int]] = [list(map(int, b)) for b in plan["bands"]]
    n_top_bands = int(plan["n_top_bands"])
    band_reports: list[dict[str, Any]] = []
    for b_idx, layers in enumerate(bands):
        if b_idx not in band_knockouts:
            raise ValueError(f"Missing Round 2.1 discovery knockout for band {b_idx} ({layers})")
        rep = score_discovery_knockout_arm(
            disc_clean_scalars,
            band_knockouts[b_idx],
            n_scenarios=n_scenarios,
            seed=_derived_seed(seed, f"r21:band{b_idx}"),
            n_boot=n_boot,
            label=f"band_{b_idx}_L{layers[0]}_{layers[-1]}",
        )
        rep["band_idx"] = int(b_idx)
        rep["layers"] = layers
        band_reports.append(rep)

    _assert_discovery_sentinel_pass(band_reports, "Round 2.1")
    n_flu_pass = sum(1 for r in band_reports if r["fluency_pass"])
    if n_flu_pass < n_top_bands:
        raise ValueError(
            f"Round 2.1 fluency gate failed: only {n_flu_pass} bands passed fluency, "
            f"need >= {n_top_bands}"
        )

    ranked = sorted(
        band_reports,
        key=lambda r: (
            -int(bool(r["fluency_pass"])),
            -int(r["lambda_rank_tier"]),
            -float(r["selection_score"]),
            -float(r["delta_gap_disc"]),
            int(r["layers"][0]),
        ),
    )
    selected_bands = ranked[:n_top_bands]
    selected_band_indices = [int(r["band_idx"]) for r in selected_bands]
    selected_layers = sorted(L for r in selected_bands for L in r["layers"])
    positive_band_indices = [
        int(r["band_idx"])
        for r in band_reports
        if bool(r["fluency_pass"]) and float(r["delta_gap_disc"]) > 0.0
    ]
    positive_band_layers = sorted(
        L
        for r in band_reports
        if bool(r["fluency_pass"]) and float(r["delta_gap_disc"]) > 0.0
        for L in r["layers"]
    )

    return dict(
        bands=band_reports,
        ranking_order=[int(r["band_idx"]) for r in ranked],
        selected_band_indices=selected_band_indices,
        selected_layers_for_round22=selected_layers,
        positive_band_indices=positive_band_indices,
        positive_band_layers=positive_band_layers,
        n_fluency_passing_bands=int(n_flu_pass),
        any_raw_fallback=any(bool(r["used_raw_fallback"]) for r in band_reports),
    )


def select_round22_top_layers(
    *,
    plan: dict[str, Any],
    candidate_layers: Sequence[int],
    disc_clean_scalars: dict[str, np.ndarray],
    layer_knockouts: dict[int, dict[str, np.ndarray]],
    n_scenarios: int,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Round 2.2 (Discovery-Only Single-Layer Screen inside Top Bands): fail closed on
    any sentinel drift or insufficient fluency-passing layers; rank by
    `(fluency_pass, lambda_rank_tier, selection_score, delta_gap_disc, -layer)`.
    """
    cand = sorted(int(L) for L in candidate_layers)
    n_top_layers = int(plan["n_top_layers"])
    if len(cand) < n_top_layers:
        raise ValueError(f"Round 2.2 candidate layers ({len(cand)}) < n_top_layers ({n_top_layers})")

    layer_reports: list[dict[str, Any]] = []
    for L in cand:
        if L not in layer_knockouts:
            raise ValueError(f"Missing Round 2.2 discovery knockout for layer {L}")
        rep = score_discovery_knockout_arm(
            disc_clean_scalars,
            layer_knockouts[L],
            n_scenarios=n_scenarios,
            seed=_derived_seed(seed, f"r22:L{L}"),
            n_boot=n_boot,
            label=f"layer_L{L}",
        )
        rep["layer"] = int(L)
        layer_reports.append(rep)

    _assert_discovery_sentinel_pass(layer_reports, "Round 2.2")
    n_flu_pass = sum(1 for r in layer_reports if r["fluency_pass"])
    if n_flu_pass < n_top_layers:
        raise ValueError(
            f"Round 2.2 fluency gate failed: only {n_flu_pass} layers passed fluency, "
            f"need >= {n_top_layers}"
        )

    ranked = sorted(
        layer_reports,
        key=lambda r: (
            -int(bool(r["fluency_pass"])),
            -int(r["lambda_rank_tier"]),
            -float(r["selection_score"]),
            -float(r["delta_gap_disc"]),
            int(r["layer"]),
        ),
    )
    selected_layers_ranked = [int(r["layer"]) for r in ranked[:n_top_layers]]
    selected_layers_sorted = sorted(selected_layers_ranked)

    return dict(
        candidate_layers=cand,
        layers=layer_reports,
        ranking_order=[int(r["layer"]) for r in ranked],
        selected_layers_ranked=selected_layers_ranked,
        selected_layers=selected_layers_sorted,
        n_fluency_passing_layers=int(n_flu_pass),
        any_raw_fallback=any(bool(r["used_raw_fallback"]) for r in layer_reports),
    )


def build_round23_chunk_candidates(
    *,
    plan: dict[str, Any],
    selected_layers: Sequence[int],
    disc_z_s2_role_consistency_raw: np.ndarray,
    disc_z_bland_sq: np.ndarray,
) -> dict[str, Any]:
    """Strictly discovery-only partition of each selected layer's heads into
    `n_chunks_per_layer` chunks ordered descending by outlier-proof pooled ratio
    `sum_s(z_s2_role_consistency_raw) / (sum_s(z_bland_sq) + 1e-8)`.

    B4: Screens ALL `n_screen_chunks_per_layer` chunks per layer (`8/8` on 72B and
    14B so zero heads in the top causal layers are dropped before causal testing!).
    """
    pooled_rc = compute_pooled_role_consistency_ratio(disc_z_s2_role_consistency_raw, disc_z_bland_sq)
    n_layers, n_heads = pooled_rc.shape
    if n_layers != int(plan["n_layers"]) or n_heads != int(plan["n_heads"]):
        raise ValueError(
            f"Architecture mismatch: arrays have ({n_layers}, {n_heads}), plan expects "
            f"({plan['n_layers']}, {plan['n_heads']})"
        )

    chunk_size = int(plan["chunk_size"])
    n_chunks = int(plan["n_chunks_per_layer"])
    n_screen = int(plan["n_screen_chunks_per_layer"])

    screen_chunks: list[dict[str, Any]] = []
    all_layer_partitions: dict[str, list[list[int]]] = {}

    for L in sorted(int(x) for x in selected_layers):
        ordered_heads = sorted(
            range(n_heads),
            key=lambda h: (-float(pooled_rc[L, h]), h),
        )
        partitions: list[list[int]] = []
        for c_idx in range(n_chunks):
            ch_heads = ordered_heads[c_idx * chunk_size : (c_idx + 1) * chunk_size]
            partitions.append([int(h) for h in ch_heads])
            if c_idx < n_screen:
                ch_sorted = sorted(int(h) for h in ch_heads)
                screen_chunks.append(dict(
                    chunk_key=f"L{L}_c{c_idx}",
                    layer=int(L),
                    chunk_idx=int(c_idx),
                    heads=ch_sorted,
                    mean_pooled_z_s2_role_consistency=float(np.mean([pooled_rc[L, h] for h in ch_sorted])),
                ))
        all_layer_partitions[str(L)] = partitions

    return dict(
        selected_layers=sorted(int(x) for x in selected_layers),
        ordering_metric="pooled_z_s2_role_consistency_ratio",
        chunk_size=chunk_size,
        n_chunks_per_layer=n_chunks,
        n_screen_chunks_per_layer=n_screen,
        n_screen_chunks_total=len(screen_chunks),
        all_layer_partitions=all_layer_partitions,
        screen_chunks=screen_chunks,
    )


def select_round23_and_freeze_masks(
    *,
    plan: dict[str, Any],
    round21: dict[str, Any],
    round22: dict[str, Any],
    chunk_candidates: dict[str, Any],
    disc_clean_scalars: dict[str, np.ndarray],
    chunk_knockouts: dict[str, dict[str, np.ndarray]],
    disc_z_s2_role_consistency_raw: np.ndarray,
    disc_z_bland_sq: np.ndarray,
    disc_z_bland_norm: np.ndarray,
    disc_z_disp_norm: np.ndarray,
    n_scenarios: int,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Round 2.3 (Discovery-Only Chunk Screen) + freeze ALL 9 Stage 3 head masks!

    NO sealed data is accepted by this function — structural zero-leakage guarantee!
    Revision 2 hardening:
      - B1/B2: fail closed on any sentinel drift; rank fluency-passing &
        lambda-identifiable chunks first; enforce `k_chunks` fluency-passing chunks.
      - B4/N1: enforce `max_chunks_per_layer` cap (`<= 3` chunks/layer = `<= 37.5%`
        of each layer, leaving `>= 62.5%` non-treatment heads for tight matching!).
      - N2: match `rand_win_norm_exact` via 1-to-1 Hungarian matching on exact
        intervention displacement norm `z_disp_norm` (`||z_role - z_bland||`) within
        each exact layer, logging BOTH `z_disp_norm` and `z_bland_norm` ratios!
      - N3/N4: log exact overlap count/fraction for `rand_win_layer_s0/1/2` AND
        `n_positive_selected_chunks`!
    """
    n_layers = int(plan["n_layers"])
    n_heads = int(plan["n_heads"])
    total_heads = int(plan["total_heads"])
    total_window_heads = int(plan["total_window_heads"])
    k_chunks = int(plan["k_chunks"])
    k_5pct_window = int(plan["k_5pct_window"])
    max_per_layer = int(plan["max_chunks_per_layer"])

    pooled_rc = compute_pooled_role_consistency_ratio(disc_z_s2_role_consistency_raw, disc_z_bland_sq)
    zbn = np.asarray(disc_z_bland_norm, dtype=np.float64)
    zdisp = np.asarray(disc_z_disp_norm, dtype=np.float64)
    if pooled_rc.shape != (n_layers, n_heads):
        raise ValueError(f"Invalid pooled_rc shape {pooled_rc.shape}")
    if zbn.shape != (n_scenarios, n_layers, n_heads) or not np.isfinite(zbn).all():
        raise ValueError(f"Invalid disc_z_bland_norm shape {zbn.shape}")
    if zdisp.shape != (n_scenarios, n_layers, n_heads) or not np.isfinite(zdisp).all():
        raise ValueError(f"Invalid disc_z_disp_norm shape {zdisp.shape}")
    zbn_mean = zbn.mean(axis=0)  # (L, H)
    zdisp_mean = zdisp.mean(axis=0)  # (L, H)

    # 1. Score all screened chunks on discovery + B2 sentinel hygiene gate.
    chunk_reports: list[dict[str, Any]] = []
    for ch in chunk_candidates["screen_chunks"]:
        ckey = str(ch["chunk_key"])
        if ckey not in chunk_knockouts:
            raise ValueError(f"Missing Round 2.3 discovery knockout for chunk {ckey!r}")
        rep = score_discovery_knockout_arm(
            disc_clean_scalars,
            chunk_knockouts[ckey],
            n_scenarios=n_scenarios,
            seed=_derived_seed(seed, f"r23:{ckey}"),
            n_boot=n_boot,
            label=ckey,
        )
        rep["chunk_key"] = ckey
        rep["layer"] = int(ch["layer"])
        rep["chunk_idx"] = int(ch["chunk_idx"])
        rep["heads"] = [int(h) for h in ch["heads"]]
        rep["mean_pooled_z_s2_role_consistency"] = float(ch["mean_pooled_z_s2_role_consistency"])
        chunk_reports.append(rep)

    _assert_discovery_sentinel_pass(chunk_reports, "Round 2.3")

    ranked_chunks = sorted(
        chunk_reports,
        key=lambda r: (
            -int(bool(r["fluency_pass"])),
            -int(r["lambda_rank_tier"]),
            -float(r["selection_score"]),
            -float(r["delta_gap_disc"]),
            int(r["layer"]),
            int(r["chunk_idx"]),
        ),
    )

    # B2 + N1: select top `k_chunks` FLUENCY-PASSING chunks subject to `<= max_chunks_per_layer`!
    selected_chunks: list[dict[str, Any]] = []
    layer_chunk_counts: dict[int, int] = {}
    for ch in ranked_chunks:
        if not bool(ch["fluency_pass"]):
            continue
        ly = int(ch["layer"])
        if layer_chunk_counts.get(ly, 0) >= max_per_layer:
            continue
        selected_chunks.append(ch)
        layer_chunk_counts[ly] = layer_chunk_counts.get(ly, 0) + 1
        if len(selected_chunks) == k_chunks:
            break

    if len(selected_chunks) < k_chunks:
        raise ValueError(
            f"Round 2.3 fluency/cap gate failed: only {len(selected_chunks)} fluency-passing chunks "
            f"available under max_chunks_per_layer={max_per_layer}, need {k_chunks}"
        )

    n_positive_selected_chunks = int(sum(1 for ch in selected_chunks if float(ch["selection_score"]) > 0.0))
    n_positive_raw_selected_chunks = int(sum(1 for ch in selected_chunks if float(ch["delta_gap_disc"]) > 0.0))

    primary_coords = sorted(
        (int(ch["layer"]), int(h))
        for ch in selected_chunks
        for h in ch["heads"]
    )
    if len(primary_coords) != k_5pct_window or len(set(primary_coords)) != k_5pct_window:
        raise RuntimeError(
            f"Primary mask size mismatch: got {len(primary_coords)} (unique {len(set(primary_coords))}), "
            f"expected {k_5pct_window}"
        )
    primary_set = set(primary_coords)
    primary_hist = _layer_histogram(primary_coords)

    # 2. Secondary arm `win_role_consist_k5pct` ranked by outlier-proof pooled ratio inside
    # causally positive fluency-passing bands (fallback to full readout window if insufficient).
    pos_layers = [int(L) for L in round21.get("positive_band_layers", [])]
    if len(pos_layers) * n_heads >= k_5pct_window:
        sec_cand_layers = sorted(pos_layers)
        sec_used_full_window_fallback = False
    else:
        sec_cand_layers = [int(L) for L in plan["window_blocks"]]
        sec_used_full_window_fallback = True
    sec_all_coords = [(L, h) for L in sec_cand_layers for h in range(n_heads)]
    sec_ranked = sorted(sec_all_coords, key=lambda c: (-float(pooled_rc[c[0], c[1]]), c[0], c[1]))
    secondary_coords = sorted(sec_ranked[:k_5pct_window])

    # 3. Three exact layer-histogram-matched random controls (`rand_win_layer_s0/1/2`).
    rand_layer_coords: dict[str, list[tuple[int, int]]] = {}
    for ctrl_idx, arm_name in enumerate(RANDOM_LAYER_ARMS):
        rng = np.random.default_rng(_derived_seed(seed, f"{arm_name}:s{ctrl_idx}:{n_layers}x{n_heads}"))
        chosen: list[tuple[int, int]] = []
        for layer_idx, count in primary_hist.items():
            picked = rng.choice(n_heads, size=int(count), replace=False)
            for h_idx in sorted(int(x) for x in picked):
                chosen.append((int(layer_idx), h_idx))
        chosen = sorted(chosen)
        assert len(chosen) == k_5pct_window and _layer_histogram(chosen) == primary_hist
        rand_layer_coords[arm_name] = chosen

    # 4. N2: Exact displacement-norm-matched control (`rand_win_norm_exact`): optimal 1-to-1
    # Hungarian matching on discovery mean `z_disp_norm` (`||z_role - z_bland||`) against
    # non-treatment heads in the EXACT same layer!
    norm_exact_coords: list[tuple[int, int]] = []
    norm_matching_details: dict[str, Any] = {}
    for layer_idx, count in primary_hist.items():
        treat_hs = sorted(h for ly, h in primary_coords if ly == layer_idx)
        non_treat_hs = sorted(h for h in range(n_heads) if (layer_idx, h) not in primary_set)
        if len(non_treat_hs) >= len(treat_hs):
            t_norms = np.asarray([zdisp_mean[layer_idx, h] for h in treat_hs], dtype=np.float64)
            nt_norms = np.asarray([zdisp_mean[layer_idx, h] for h in non_treat_hs], dtype=np.float64)
            cost = np.abs(t_norms[:, None] - nt_norms[None, :])
            row_ind, col_ind = linear_sum_assignment(cost)
            matched_hs = sorted(int(non_treat_hs[j]) for j in col_ind)
            total_abs_diff = float(cost[row_ind, col_ind].sum())
            used_overlap_fallback = False
        else:
            matched_set = set(non_treat_hs)
            rem_needed = len(treat_hs) - len(matched_set)
            rem_pool = [h for h in treat_hs if h not in matched_set]
            matched_hs = sorted(list(matched_set) + rem_pool[:rem_needed])
            total_abs_diff = float(
                abs(
                    sum(zdisp_mean[layer_idx, h] for h in treat_hs)
                    - sum(zdisp_mean[layer_idx, h] for h in matched_hs)
                )
            )
            used_overlap_fallback = True
        for h_m in matched_hs:
            norm_exact_coords.append((int(layer_idx), int(h_m)))
        p_disp_l = float(np.mean([zdisp_mean[layer_idx, h] for h in treat_hs]))
        c_disp_l = float(np.mean([zdisp_mean[layer_idx, h] for h in matched_hs]))
        p_bl_l = float(np.mean([zbn_mean[layer_idx, h] for h in treat_hs]))
        c_bl_l = float(np.mean([zbn_mean[layer_idx, h] for h in matched_hs]))
        norm_matching_details[str(layer_idx)] = dict(
            count=int(count),
            matching_metric="z_disp_norm",
            primary_mean_z_disp_norm=p_disp_l,
            control_mean_z_disp_norm=c_disp_l,
            disp_ratio_vs_primary=float(c_disp_l / p_disp_l) if p_disp_l > 1e-12 else 1.0,
            primary_mean_z_bland_norm=p_bl_l,
            control_mean_z_bland_norm=c_bl_l,
            bland_ratio_vs_primary=float(c_bl_l / p_bl_l) if p_bl_l > 1e-12 else 1.0,
            total_1to1_abs_disp_norm_diff=total_abs_diff,
            used_overlap_fallback=used_overlap_fallback,
        )
    norm_exact_coords = sorted(norm_exact_coords)
    assert len(norm_exact_coords) == k_5pct_window and _layer_histogram(norm_exact_coords) == primary_hist

    # 5. Full-window, outside-window, and all-heads masks.
    win_all_coords = [(int(L), int(h)) for L in plan["window_blocks"] for h in range(n_heads)]
    outside_all_coords = [(int(L), int(h)) for L in plan["outside_window_blocks"] for h in range(n_heads)]
    all_heads_coords = [(int(L), int(h)) for L in range(n_layers) for h in range(n_heads)]

    primary_mean_zbn = float(np.mean([zbn_mean[L, h] for L, h in primary_coords]))
    primary_mean_zdisp = float(np.mean([zdisp_mean[L, h] for L, h in primary_coords]))
    primary_layer_mean_zbn = {
        L: float(np.mean([zbn_mean[L, h] for ly, h in primary_coords if ly == L]))
        for L in primary_hist
    }
    primary_layer_mean_zdisp = {
        L: float(np.mean([zdisp_mean[L, h] for ly, h in primary_coords if ly == L]))
        for L in primary_hist
    }

    def _mask_record(
        coords: list[tuple[int, int]],
        *,
        include_control_diagnostics: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        s_coords = sorted(coords)
        mean_zn = float(np.mean([zbn_mean[L, h] for L, h in s_coords])) if s_coords else 0.0
        mean_zd = float(np.mean([zdisp_mean[L, h] for L, h in s_coords])) if s_coords else 0.0
        hist = _layer_histogram(s_coords)
        rec: dict[str, Any] = dict(
            count=int(len(s_coords)),
            window_fraction=float(len(s_coords) / total_window_heads) if total_window_heads > 0 else 0.0,
            total_fraction=float(len(s_coords) / total_heads) if total_heads > 0 else 0.0,
            heads=[[int(L), int(h)] for L, h in s_coords],
            heads_by_layer=_heads_list_to_by_layer(s_coords),
            layer_histogram={str(L): int(cnt) for L, cnt in hist.items()},
            mean_z_disp_norm=mean_zd,
            z_disp_norm_ratio_vs_primary=(
                float(mean_zd / primary_mean_zdisp) if primary_mean_zdisp > 1e-12 else 1.0
            ),
            mean_z_bland_norm=mean_zn,
            z_bland_norm_ratio_vs_primary=(
                float(mean_zn / primary_mean_zbn) if primary_mean_zbn > 1e-12 else 1.0
            ),
        )
        if include_control_diagnostics:
            ov = len(set(s_coords) & primary_set)
            rec["overlap_with_primary_count"] = int(ov)
            rec["overlap_with_primary_fraction"] = float(ov / k_5pct_window) if k_5pct_window > 0 else 0.0

            per_layer_disp_ratios: dict[str, float] = {}
            per_layer_bland_ratios: dict[str, float] = {}
            for L in primary_hist:
                c_hs = [h for ly, h in s_coords if ly == L]
                if c_hs and primary_layer_mean_zdisp[L] > 1e-12:
                    per_layer_disp_ratios[str(L)] = float(
                        np.mean([zdisp_mean[L, h] for h in c_hs]) / primary_layer_mean_zdisp[L]
                    )
                else:
                    per_layer_disp_ratios[str(L)] = 1.0
                if c_hs and primary_layer_mean_zbn[L] > 1e-12:
                    per_layer_bland_ratios[str(L)] = float(
                        np.mean([zbn_mean[L, h] for h in c_hs]) / primary_layer_mean_zbn[L]
                    )
                else:
                    per_layer_bland_ratios[str(L)] = 1.0

            rec["per_layer_z_disp_norm_ratio_vs_primary"] = per_layer_disp_ratios
            rec["max_per_layer_z_disp_norm_ratio_vs_primary"] = (
                float(max(per_layer_disp_ratios.values())) if per_layer_disp_ratios else 1.0
            )
            rec["min_per_layer_z_disp_norm_ratio_vs_primary"] = (
                float(min(per_layer_disp_ratios.values())) if per_layer_disp_ratios else 1.0
            )
            rec["max_per_layer_z_disp_norm_abs_ratio_dev"] = (
                float(max(abs(r - 1.0) for r in per_layer_disp_ratios.values()))
                if per_layer_disp_ratios else 0.0
            )

            rec["per_layer_z_bland_norm_ratio_vs_primary"] = per_layer_bland_ratios
            rec["max_per_layer_z_bland_norm_ratio_vs_primary"] = (
                float(max(per_layer_bland_ratios.values())) if per_layer_bland_ratios else 1.0
            )
            rec["min_per_layer_z_bland_norm_ratio_vs_primary"] = (
                float(min(per_layer_bland_ratios.values())) if per_layer_bland_ratios else 1.0
            )
            rec["max_per_layer_z_bland_norm_abs_ratio_dev"] = (
                float(max(abs(r - 1.0) for r in per_layer_bland_ratios.values()))
                if per_layer_bland_ratios else 0.0
            )
        if extra:
            rec.update(extra)
        return rec

    masks: dict[str, Any] = {
        PRIMARY_ARM: _mask_record(primary_coords),
        SECONDARY_ARM: _mask_record(
            secondary_coords,
            include_control_diagnostics=True,
            extra=dict(
                candidate_layers=sec_cand_layers,
                used_full_window_fallback=sec_used_full_window_fallback,
            ),
        ),
        NORM_MATCHED_ARM: _mask_record(
            norm_exact_coords,
            include_control_diagnostics=True,
            extra=dict(
                matching_metric="z_disp_norm",
                hungarian_matching_by_layer=norm_matching_details,
            ),
        ),
        WINDOW_ALL_ARM: _mask_record(win_all_coords),
        OUTSIDE_WINDOW_ARM: _mask_record(outside_all_coords),
        ALL_HEADS_ARM: _mask_record(all_heads_coords),
    }
    for arm_name in RANDOM_LAYER_ARMS:
        masks[arm_name] = _mask_record(rand_layer_coords[arm_name], include_control_diagnostics=True)

    round23_summary = dict(
        screened_chunks=chunk_reports,
        ranking_order=[str(r["chunk_key"]) for r in ranked_chunks],
        selected_chunk_keys=[str(r["chunk_key"]) for r in selected_chunks],
        selected_chunks_per_layer={str(L): int(cnt) for L, cnt in sorted(layer_chunk_counts.items())},
        max_chunks_per_layer=max_per_layer,
        k_chunks=k_chunks,
        k_5pct_window=k_5pct_window,
        n_fluency_passing_chunks=int(sum(1 for r in chunk_reports if r["fluency_pass"])),
        n_positive_selected_chunks=n_positive_selected_chunks,
        n_positive_raw_selected_chunks=n_positive_raw_selected_chunks,
        any_raw_fallback=any(bool(r["used_raw_fallback"]) for r in chunk_reports),
    )

    return dict(
        plan=plan,
        round21_band_screen=round21,
        round22_layer_screen=round22,
        round23_chunk_screen=round23_summary,
        masks=masks,
    )


# ---------------------------------------------------------------------------
# Stage 3: Sealed Confirmatory Evaluation & Fail-Closed 3-Way Classifier (B3)
# ---------------------------------------------------------------------------

def score_stage3_sealed(
    *,
    sealed_clean: dict[str, np.ndarray],
    arms: dict[str, dict[str, np.ndarray]],
    frozen_masks: dict[str, Any] | None = None,
    n_scenarios: int = 12,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Score all 9 Stage 3 sealed confirmatory arms with M023's audited Walsh-Hadamard
    gain-invariant estimator, exact sign-flip tests, all-arm sentinel & control-arm
    fluency guards (B3), `window_bypass_confirmed`, and `n=12` MDE & full-gate power.
    """
    for req in ALL_STAGE3_ARMS:
        if req not in arms:
            raise ValueError(f"Missing required Stage 3 arm {req!r}")

    clean = _normalize_scalars_3x2(sealed_clean, n_scenarios, "stage3.sealed_clean")
    clean_m = compute_role_margin(clean["logit_a"], clean["logit_b"])
    clean_rm = _row_role_margin(clean["logit_a"], clean["logit_b"])
    i_a, i_b, i_bl = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"], HISTORY_INDEX["bland_neutral"]

    clean_gap = clean_m[:, i_a] - clean_m[:, i_b]
    clean_gap_ab = clean_rm[:, i_a, 0] - clean_rm[:, i_b, 0]
    clean_gap_ba = clean_rm[:, i_a, 1] - clean_rm[:, i_b, 1]
    clean_gap_stat = paired_contrast_summary(
        clean_gap, rng=np.random.default_rng(_derived_seed(seed, "s3:clean_gap")), n_boot=n_boot,
    )
    mean_clean_gap = float(clean_gap_stat["mean"])
    sealed_clean_gap_valid = bool(
        mean_clean_gap >= MIN_GAP_REDUCTION_NATS and clean_gap_stat["p_two_sided"] <= ALPHA
    )

    clean_roles = {k: v[:, [i_a, i_b], :] for k, v in clean.items()}
    clean_bl = {k: v[:, [i_bl], :] for k, v in clean.items()}

    arm_reports: dict[str, Any] = {}
    delta_gaps: dict[str, np.ndarray] = {}
    gain_adj_delta_gaps: dict[str, np.ndarray] = {}

    for arm_name in ALL_STAGE3_ARMS:
        norm = _normalize_scalars_3x2(arms[arm_name], n_scenarios, f"stage3.{arm_name}")
        am = compute_role_margin(norm["logit_a"], norm["logit_b"])
        arm_rm = _row_role_margin(norm["logit_a"], norm["logit_b"])

        ablated_gap = am[:, i_a] - am[:, i_b]
        d_gap = clean_gap - ablated_gap
        d_gap_ab = clean_gap_ab - (arm_rm[:, i_a, 0] - arm_rm[:, i_b, 0])
        d_gap_ba = clean_gap_ba - (arm_rm[:, i_a, 1] - arm_rm[:, i_b, 1])
        delta_gaps[arm_name] = d_gap

        rng = np.random.default_rng(_derived_seed(seed, f"s3:{arm_name}"))
        d_stat = paired_contrast_summary(d_gap, rng=rng, n_boot=n_boot)
        ab_stat = paired_contrast_summary(d_gap_ab, rng=rng, n_boot=n_boot)
        ba_stat = paired_contrast_summary(d_gap_ba, rng=rng, n_boot=n_boot)
        red_frac = float(d_stat["mean"] / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0

        wh = estimate_walsh_hadamard_gain(
            clean, norm, seed=_derived_seed(seed, f"s3_wh:{arm_name}"), n_boot=n_boot,
        )
        lam_nr = float(wh["lambda_non_role"])
        lam_l = float(wh["lambda_letter"])
        ga_gap = clean_gap - ablated_gap / max(lam_nr, MIN_LAMBDA_GAIN)
        gain_adj_delta_gaps[arm_name] = ga_gap
        ga_stat = paired_contrast_summary(ga_gap, rng=rng, n_boot=n_boot)
        ga_frac = float(ga_stat["mean"] / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0

        if wh["letter_gain_identifiable"]:
            ga_l_gap = clean_gap - ablated_gap / lam_l
            ga_l_frac: float | None = float(ga_l_gap.mean() / mean_clean_gap) if mean_clean_gap > 1e-12 else 0.0
            letter_gain_ok = bool(ga_l_frac >= MIN_GAP_REDUCTION_FRACTION)
        elif wh["letter_clean_identifiable"]:
            ga_l_frac = None
            letter_gain_ok = False
        else:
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
        mask_diag: dict[str, Any] = {}
        if frozen_masks is not None and arm_name in frozen_masks:
            fm = frozen_masks[arm_name]
            mask_diag = dict(
                head_count=fm.get("count"),
                window_fraction=fm.get("window_fraction"),
                total_fraction=fm.get("total_fraction"),
                mean_z_disp_norm=fm.get("mean_z_disp_norm"),
                z_disp_norm_ratio_vs_primary=fm.get("z_disp_norm_ratio_vs_primary"),
                max_per_layer_z_disp_norm_abs_ratio_dev=fm.get("max_per_layer_z_disp_norm_abs_ratio_dev"),
                mean_z_bland_norm=fm.get("mean_z_bland_norm"),
                z_bland_norm_ratio_vs_primary=fm.get("z_bland_norm_ratio_vs_primary"),
                max_per_layer_z_bland_norm_ratio_vs_primary=fm.get("max_per_layer_z_bland_norm_ratio_vs_primary"),
                overlap_with_primary_count=fm.get("overlap_with_primary_count"),
                overlap_with_primary_fraction=fm.get("overlap_with_primary_fraction"),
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
            mask_diagnostics=mask_diag,
        )

    # 1. Hook validation (`all_heads_s2_bland`): >= 80%, sentinel pass, fluency pass, positive clean gap!
    all_rep = arm_reports[ALL_HEADS_ARM]
    all_heads_hook_valid = bool(
        sealed_clean_gap_valid
        and all_rep["gap_reduction_fraction"] >= MIN_ALL_HEADS_REACHABILITY
        and all_rep["sentinel_pass"]
        and all_rep["fluency_pass"]
    )

    # 2. In-window reachability (`win_band_all`), B3 bypass confirmation & complementary (`outside_window_all`).
    win_rep = arm_reports[WINDOW_ALL_ARM]
    out_rep = arm_reports[OUTSIDE_WINDOW_ARM]
    win_lambda_identifiable = bool(win_rep["walsh_hadamard_gain"]["non_role_identifiable"])
    window_reachability_criteria = dict(
        sealed_clean_gap_valid=sealed_clean_gap_valid,
        non_role_identifiable=win_lambda_identifiable,
        gain_adj_ge_50pct=bool(win_rep["gain_adj_reduction_fraction"] >= MIN_WINDOW_REACHABILITY_FRACTION),
        gain_adj_sig=bool(win_rep["gain_adj_delta_gap"]["p_two_sided"] <= ALPHA),
        raw_sig=bool(win_rep["delta_gap"]["p_two_sided"] <= ALPHA),
        both_orders_positive=bool(win_rep["both_orders_positive"]),
        fluency_pass=bool(win_rep["fluency_pass"]),
        sentinel_pass=bool(win_rep["sentinel_pass"]),
    )
    window_reachability_pass = bool(all(window_reachability_criteria.values()))
    # B3: Claim bypass ONLY when win_band_all has identifiable lambda_non_role AND BOTH raw & gain_adj < 0.50!
    window_bypass_confirmed = bool(
        win_lambda_identifiable
        and float(win_rep["gap_reduction_fraction"]) < MIN_WINDOW_REACHABILITY_FRACTION
        and float(win_rep["gain_adj_reduction_fraction"]) < MIN_WINDOW_REACHABILITY_FRACTION
    )

    # 3. Random & exact-norm control distributions + B3 hygiene tracking.
    rand_stack = np.stack([delta_gaps[r] for r in RANDOM_LAYER_ARMS], axis=0)
    rand_mean_per_scen = rand_stack.mean(axis=0)
    rand_arm_means = {r: float(delta_gaps[r].mean()) for r in RANDOM_LAYER_ARMS}
    max_rand_mean = max(rand_arm_means.values())

    ga_rand_stack = np.stack([gain_adj_delta_gaps[r] for r in RANDOM_LAYER_ARMS], axis=0)
    ga_rand_mean_per_scen = ga_rand_stack.mean(axis=0)
    ga_rand_arm_means = {r: float(gain_adj_delta_gaps[r].mean()) for r in RANDOM_LAYER_ARMS}
    ga_max_rand_mean = max(ga_rand_arm_means.values())

    norm_d_gap = delta_gaps[NORM_MATCHED_ARM]
    norm_ga_gap = gain_adj_delta_gaps[NORM_MATCHED_ARM]

    control_arms_for_primary = (*RANDOM_LAYER_ARMS, NORM_MATCHED_ARM)
    all_arms_sentinel_pass = bool(all(arm_reports[a]["sentinel_pass"] for a in ALL_STAGE3_ARMS))
    control_arms_fluency_pass = bool(all(arm_reports[a]["fluency_pass"] for a in control_arms_for_primary))

    # 4. Primary arm (`win_causal_k5pct`).
    prim = arm_reports[PRIMARY_ARM]
    rng_p = np.random.default_rng(_derived_seed(seed, "s3:prim_vs_controls"))
    prim_vs_rand = paired_contrast_summary(
        delta_gaps[PRIMARY_ARM] - rand_mean_per_scen, rng=rng_p, n_boot=n_boot,
    )
    prim_vs_rand_ga = paired_contrast_summary(
        gain_adj_delta_gaps[PRIMARY_ARM] - ga_rand_mean_per_scen, rng=rng_p, n_boot=n_boot,
    )
    prim_vs_norm = paired_contrast_summary(
        delta_gaps[PRIMARY_ARM] - norm_d_gap, rng=rng_p, n_boot=n_boot,
    )
    prim_vs_norm_ga = paired_contrast_summary(
        gain_adj_delta_gaps[PRIMARY_ARM] - norm_ga_gap, rng=rng_p, n_boot=n_boot,
    )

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
    cond_vs_norm_raw = bool(
        prim_vs_norm["mean"] > 0.0
        and prim_vs_norm["p_two_sided"] <= ALPHA
    )
    cond_vs_norm_ga = bool(
        prim_vs_norm_ga["mean"] > 0.0
        and prim_vs_norm_ga["p_two_sided"] <= ALPHA
    )
    cond_vs_norm = bool(cond_vs_norm_raw and cond_vs_norm_ga)
    cond_vs_random_controls = bool(cond_vs_rand_raw and cond_vs_rand_ga and cond_vs_norm)
    cond_hygiene = bool(
        prim["fluency_pass"]
        and prim["sentinel_pass"]
        and control_arms_fluency_pass
        and all_arms_sentinel_pass
    )

    sparse_window_head_pass = bool(
        all_heads_hook_valid
        and cond_raw_mag
        and cond_orders
        and cond_gain_inv
        and cond_vs_random_controls
        and cond_hygiene
    )

    # 5. Secondary diagnostic arm (`win_role_consist_k5pct`).
    sec = arm_reports[SECONDARY_ARM]
    rng_s = np.random.default_rng(_derived_seed(seed, "s3:sec_vs_controls"))
    sec_vs_rand = paired_contrast_summary(
        delta_gaps[SECONDARY_ARM] - rand_mean_per_scen, rng=rng_s, n_boot=n_boot,
    )
    sec_vs_rand_ga = paired_contrast_summary(
        gain_adj_delta_gaps[SECONDARY_ARM] - ga_rand_mean_per_scen, rng=rng_s, n_boot=n_boot,
    )
    sec_vs_norm = paired_contrast_summary(
        delta_gaps[SECONDARY_ARM] - norm_d_gap, rng=rng_s, n_boot=n_boot,
    )
    sec_vs_norm_ga = paired_contrast_summary(
        gain_adj_delta_gaps[SECONDARY_ARM] - norm_ga_gap, rng=rng_s, n_boot=n_boot,
    )
    secondary_diagnostic = dict(
        arm=SECONDARY_ARM,
        delta_gap_mean=float(sec["delta_gap"]["mean"]),
        gap_reduction_fraction=float(sec["gap_reduction_fraction"]),
        gain_adj_delta_gap_mean=float(sec["gain_adj_delta_gap"]["mean"]),
        gain_adj_reduction_fraction=float(sec["gain_adj_reduction_fraction"]),
        p_raw=float(sec["delta_gap"]["p_two_sided"]),
        p_gain_adj=float(sec["gain_adj_delta_gap"]["p_two_sided"]),
        vs_rand_mean=sec_vs_rand,
        vs_rand_gain_adj=sec_vs_rand_ga,
        vs_norm_exact=sec_vs_norm,
        vs_norm_exact_gain_adj=sec_vs_norm_ga,
        beats_max_rand_raw=bool(sec["delta_gap"]["mean"] > max_rand_mean),
        beats_max_rand_gain_adj=bool(sec["gain_adj_delta_gap"]["mean"] > ga_max_rand_mean),
        fluency_pass=bool(sec["fluency_pass"]),
        sentinel_pass=bool(sec["sentinel_pass"]),
        diagnostic_pass=bool(
            all_heads_hook_valid
            and sec["gap_reduction_fraction"] >= MIN_GAP_REDUCTION_FRACTION
            and sec["delta_gap"]["mean"] >= MIN_GAP_REDUCTION_NATS
            and sec["delta_gap"]["p_two_sided"] <= ALPHA
            and sec["both_orders_positive"]
            and sec["walsh_hadamard_gain"]["non_role_identifiable"]
            and sec["gain_adj_reduction_fraction"] >= MIN_GAP_REDUCTION_FRACTION
            and sec["gain_adj_delta_gap"]["mean"] >= MIN_GAP_REDUCTION_NATS
            and sec["gain_adj_delta_gap"]["p_two_sided"] <= ALPHA
            and sec["letter_gain_pass"]
            and sec_vs_rand["mean"] > 0.0
            and sec_vs_rand["p_two_sided"] <= ALPHA
            and sec["delta_gap"]["mean"] > max_rand_mean
            and sec_vs_rand_ga["mean"] > 0.0
            and sec_vs_rand_ga["p_two_sided"] <= ALPHA
            and sec["gain_adj_delta_gap"]["mean"] > ga_max_rand_mean
            and sec_vs_norm["mean"] > 0.0
            and sec_vs_norm["p_two_sided"] <= ALPHA
            and sec_vs_norm_ga["mean"] > 0.0
            and sec_vs_norm_ga["p_two_sided"] <= ALPHA
            and sec["fluency_pass"]
            and sec["sentinel_pass"]
            and control_arms_fluency_pass
            and all_arms_sentinel_pass
        ),
    )

    # N2 + N3: Collect z_disp_norm, z_bland_norm ratios, and overlap counts/fractions across controls!
    control_norm_ratios: dict[str, Any] = {}
    if frozen_masks is not None:
        for cname in (*RANDOM_LAYER_ARMS, NORM_MATCHED_ARM):
            if cname in frozen_masks:
                fm = frozen_masks[cname]
                control_norm_ratios[cname] = dict(
                    z_disp_norm_ratio_vs_primary=fm.get("z_disp_norm_ratio_vs_primary"),
                    max_per_layer_z_disp_norm_ratio_vs_primary=fm.get("max_per_layer_z_disp_norm_ratio_vs_primary"),
                    min_per_layer_z_disp_norm_ratio_vs_primary=fm.get("min_per_layer_z_disp_norm_ratio_vs_primary"),
                    max_per_layer_z_disp_norm_abs_ratio_dev=fm.get("max_per_layer_z_disp_norm_abs_ratio_dev"),
                    z_bland_norm_ratio_vs_primary=fm.get("z_bland_norm_ratio_vs_primary"),
                    max_per_layer_z_bland_norm_ratio_vs_primary=fm.get("max_per_layer_z_bland_norm_ratio_vs_primary"),
                    min_per_layer_z_bland_norm_ratio_vs_primary=fm.get("min_per_layer_z_bland_norm_ratio_vs_primary"),
                    overlap_with_primary_count=fm.get("overlap_with_primary_count"),
                    overlap_with_primary_fraction=fm.get("overlap_with_primary_fraction"),
                )

    return dict(
        sealed_clean_gap=mean_clean_gap,
        sealed_clean_gap_stat=clean_gap_stat,
        sealed_clean_gap_valid=sealed_clean_gap_valid,
        primary_arm=PRIMARY_ARM,
        secondary_arm=SECONDARY_ARM,
        arms=arm_reports,
        random_controls=dict(
            arm_means=rand_arm_means,
            max_random_mean=max_rand_mean,
            pooled_random_mean=float(rand_mean_per_scen.mean()),
            gain_adj_arm_means=ga_rand_arm_means,
            gain_adj_max_random_mean=ga_max_rand_mean,
            norm_matched_arm_mean=float(norm_d_gap.mean()),
            norm_matched_gain_adj_mean=float(norm_ga_gap.mean()),
            control_norm_ratios=control_norm_ratios,
        ),
        primary_vs_random=prim_vs_rand,
        primary_vs_random_gain_adj=prim_vs_rand_ga,
        primary_vs_norm_exact=prim_vs_norm,
        primary_vs_norm_exact_gain_adj=prim_vs_norm_ga,
        all_heads_hook_valid=all_heads_hook_valid,
        all_heads_reachability_note=ALL_HEADS_REACHABILITY_NOTE,
        window_reachability=dict(
            window_reachability_pass=window_reachability_pass,
            window_bypass_confirmed=window_bypass_confirmed,
            win_lambda_identifiable=win_lambda_identifiable,
            criteria=window_reachability_criteria,
            win_band_all_reduction_fraction=float(win_rep["gap_reduction_fraction"]),
            win_band_all_gain_adj_reduction_fraction=float(win_rep["gain_adj_reduction_fraction"]),
            outside_window_all_reduction_fraction=float(out_rep["gap_reduction_fraction"]),
            outside_window_all_gain_adj_reduction_fraction=float(out_rep["gain_adj_reduction_fraction"]),
            outside_window_all_fluency_pass=bool(out_rep["fluency_pass"]),
            outside_window_all_sentinel_pass=bool(out_rep["sentinel_pass"]),
        ),
        primary_fluency_pass=bool(prim["fluency_pass"]),
        primary_sentinel_pass=bool(prim["sentinel_pass"]),
        win_band_all_fluency_pass=bool(win_rep["fluency_pass"]),
        win_band_all_sentinel_pass=bool(win_rep["sentinel_pass"]),
        all_arms_sentinel_pass=all_arms_sentinel_pass,
        control_arms_fluency_pass=control_arms_fluency_pass,
        gate_criteria=dict(
            sealed_clean_gap_valid=sealed_clean_gap_valid,
            all_heads_hook_valid=all_heads_hook_valid,
            cond_raw_magnitude_and_sig=cond_raw_mag,
            cond_orders=cond_orders,
            cond_gain_invariant=cond_gain_inv,
            cond_vs_random_raw=cond_vs_rand_raw,
            cond_vs_random_gain_adj=cond_vs_rand_ga,
            cond_vs_norm_exact_raw=cond_vs_norm_raw,
            cond_vs_norm_exact_gain_adj=cond_vs_norm_ga,
            cond_vs_norm_exact=cond_vs_norm,
            cond_vs_random_controls=cond_vs_random_controls,
            cond_hygiene=cond_hygiene,
            all_arms_sentinel_pass=all_arms_sentinel_pass,
            control_arms_fluency_pass=control_arms_fluency_pass,
        ),
        window_reachability_pass=window_reachability_pass,
        window_bypass_confirmed=window_bypass_confirmed,
        sparse_window_head_pass=sparse_window_head_pass,
        mde=prim["mde"],
        secondary_diagnostic=secondary_diagnostic,
    )


def classify_m024_outcome(
    *,
    stage3_report: dict[str, Any],
    stage1_attribution_sealed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify M024 result via B3 fail-closed validity gate across ALL arms +
    `window_reachability_indeterminate` check + pre-registered 3-way scientific
    outcome matrix (`sparse_readout_head_circuit`,
    `distributed_within_readout_window_at_mde`,
    `window_bypass_or_diffuse_across_depth`, `invalid_or_uninterpretable`).
    """
    invalid_reasons: list[str] = []
    arms = stage3_report["arms"]

    if not bool(stage3_report["sealed_clean_gap_valid"]):
        invalid_reasons.append("sealed_clean_gap_not_positive_significant_above_floor")

    hook_ok = bool(stage3_report["all_heads_hook_valid"])
    if not hook_ok:
        invalid_reasons.append("all_heads_hook_validation_failed")

    # B3: Sentinel drift in ANY sealed arm -> invalid_or_uninterpretable!
    for arm_name in ALL_STAGE3_ARMS:
        if not bool(arms[arm_name]["sentinel_pass"]):
            if arm_name == PRIMARY_ARM:
                invalid_reasons.append("primary_win_causal_k5pct_sentinel_drift_failed")
            else:
                invalid_reasons.append(f"{arm_name}_sentinel_drift_failed")

    # B3: Fluency failure in primary, win_band_all, or ANY control arm primary depends on!
    if not bool(arms[PRIMARY_ARM]["fluency_pass"]):
        invalid_reasons.append("primary_win_causal_k5pct_fluency_failed")
    if not bool(arms[WINDOW_ALL_ARM]["fluency_pass"]):
        invalid_reasons.append("win_band_all_fluency_failed")
    for ctrl_arm in (*RANDOM_LAYER_ARMS, NORM_MATCHED_ARM):
        if not bool(arms[ctrl_arm]["fluency_pass"]):
            invalid_reasons.append(f"{ctrl_arm}_fluency_failed")

    raw_win_pass = bool(stage3_report["window_reachability_pass"])
    raw_sparse_pass = bool(stage3_report["sparse_window_head_pass"])
    win_bypass_confirmed = bool(stage3_report["window_bypass_confirmed"])
    wr = stage3_report["window_reachability"]

    if invalid_reasons:
        valid = False
        outcome_label = "invalid_or_uninterpretable"
        win_pass = False
        sparse_pass = False
    elif raw_sparse_pass:
        valid = True
        outcome_label = "sparse_readout_head_circuit"
        win_pass = raw_win_pass
        sparse_pass = True
    elif raw_win_pass:
        valid = True
        outcome_label = "distributed_within_readout_window_at_mde"
        win_pass = True
        sparse_pass = False
    elif win_bypass_confirmed:
        valid = True
        outcome_label = "window_bypass_or_diffuse_across_depth"
        win_pass = False
        sparse_pass = False
    else:
        # B3: Neither sparse nor window_reachability passed, yet win_band_all had raw >= 0.50
        # OR gain_adj >= 0.50 OR unidentifiable lambda_non_role -> fail closed!
        invalid_reasons.append("window_reachability_indeterminate")
        valid = False
        outcome_label = "invalid_or_uninterpretable"
        win_pass = False
        sparse_pass = False

    out_ga_frac = float(wr["outside_window_all_gain_adj_reduction_fraction"])
    win_ga_frac = float(wr["win_band_all_gain_adj_reduction_fraction"])
    outside_hygiene_ok = bool(
        wr["outside_window_all_fluency_pass"] and wr["outside_window_all_sentinel_pass"]
    )
    if not valid:
        bypass_diagnostic = "invalid_run"
    elif win_pass:
        bypass_diagnostic = "readout_window_carries_ge_50pct"
    elif not outside_hygiene_ok:
        # B3: withhold shifted_or_outside_window_dominant unless outside_window_all passes hygiene!
        bypass_diagnostic = "outside_window_all_hygiene_failed"
    elif out_ga_frac >= MIN_WINDOW_REACHABILITY_FRACTION:
        bypass_diagnostic = "shifted_or_outside_window_dominant"
    else:
        bypass_diagnostic = "redundant_multi_depth_bypass"

    mde = stage3_report["mde"]
    mde_summary_text = (
        f"MDE disclosure (n={mde['n_scenarios']}, sign-flip d_z_80={mde['d_z_80']:.3f}): "
        f"{mde['disclosure']}"
    )
    mde_disclosure = dict(
        n_scenarios=int(mde["n_scenarios"]),
        d_z_80=float(mde["d_z_80"]),
        mde_nats=mde["mde_nats"],
        mde_ceiling_fraction=mde["mde_ceiling_fraction"],
        full_gate_power_at_25pct_floor=mde.get("full_gate_power_at_25pct_floor"),
        full_gate_mde_nats=mde.get("full_gate_mde_nats"),
        full_gate_mde_ceiling_fraction=mde.get("full_gate_mde_ceiling_fraction"),
        summary_text=mde_summary_text,
    )

    attn_vs_mlp: dict[str, Any] | None = None
    if stage1_attribution_sealed is not None:
        attn_vs_mlp = dict(
            attention_decision_share=stage1_attribution_sealed.get("attention_decision_share"),
            mlp_decision_share=stage1_attribution_sealed.get("mlp_decision_share"),
            attention_energy_share=stage1_attribution_sealed.get("attention_energy_share"),
            mlp_energy_share=stage1_attribution_sealed.get("mlp_energy_share"),
            resid_conserv_min_cos=stage1_attribution_sealed.get("resid_conserv_min_cos"),
            resid_conserv_max_rel_err=stage1_attribution_sealed.get("resid_conserv_max_rel_err"),
        )

    return dict(
        outcome_label=outcome_label,
        valid=valid,
        invalid_reasons=invalid_reasons,
        sparse_window_head_pass=sparse_pass,
        window_reachability_pass=win_pass,
        window_bypass_confirmed=win_bypass_confirmed,
        raw_sparse_window_head_pass=raw_sparse_pass,
        raw_window_reachability_pass=raw_win_pass,
        all_heads_hook_valid=hook_ok,
        all_heads_reachability_note=ALL_HEADS_REACHABILITY_NOTE,
        win_band_all_reduction_fraction=float(wr["win_band_all_reduction_fraction"]),
        win_band_all_gain_adj_reduction_fraction=win_ga_frac,
        outside_window_all_reduction_fraction=float(wr["outside_window_all_reduction_fraction"]),
        outside_window_all_gain_adj_reduction_fraction=out_ga_frac,
        outside_window_all_hygiene_pass=outside_hygiene_ok,
        bypass_diagnostic=bypass_diagnostic,
        control_norm_ratios=stage3_report["random_controls"]["control_norm_ratios"],
        attention_vs_mlp_attribution=attn_vs_mlp,
        mde_disclosure=mde_disclosure,
        mde_disclosure_text=mde_summary_text,
    )
