"""Offline M025 statistical & discriminator engine: Sparse Readout-Head Forward Sufficiency,
Off-Layer Specificity, Non-Role S1 Fact-Retrieval Control, and Cross-Family Stage-1 Screen.

Pure NumPy/SciPy scoring with zero network, torch, or nnsight dependencies.

Scientific design:
  - Part A (Primary Confirmatory on `Qwen/Qwen2.5-72B-Instruct`, `role_transplant_v1` `sec1_sealed`, n=12):
    Tests forward sufficiency (transplanting `role_a`/`role_b` head activations across `s2_dilemma`
    into `bland_neutral`) using M024's EXACT frozen 96 heads (`win_causal_k5pct` in `L50/51/53/56`)
    with ZERO new discovery screening, compared against:
      * `rand_win_layer_s0/1/2` (M024 exact same-layer unscreened 96-head random masks)
      * `rand_win_norm_exact` (M024 exact zero-overlap displacement-norm-matched 96-head mask)
      * `rand_offlayer_s0/1/2` (3 deterministic 96-head masks in 4 random window layers outside {50,51,53,56})
      * `win_band_all` (all 1,920 heads in `L30..59` — window sufficiency reachability)
      * `all_heads_s2` (all 5,120 heads — sufficiency hook validation)
      * `zero_hook_sufficiency` (empty mask — exact 0.000 gap / 0.000 drift guard)
  - Part B (Role vs. Generic S1 Retrieval Specificity on `Qwen/Qwen2.5-72B-Instruct`,
    `s1_fact_retrieval_control_v1`, n=12):
    Tests M024's EXACT frozen 96 heads on a matched-structure, zero-role physical/operational
    `s1 -> s2` fact-retrieval control battery in BOTH knockout (`fact -> bland`) and forward
    sufficiency (`bland <- fact`), alongside `win_band_all`, `all_heads_s2`, `rand_win_norm_exact`,
    and `rand_offlayer_s0`.
  - Part C (Cross-Family Frontier Behavioral Screen on `role_transplant_v1`, `sec1` discovery & sealed):
    Runs clean Stage-1 behavioral screening (`matched_positive` + `matched_negative`, with singleton
    equivalence guard) on `meta-llama/Llama-3.1-70B-Instruct` and `google/gemma-4-31B-it`.
"""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np

from scripts.archetype_hunt.m023_role_retrieval_metrics import (
    ALPHA,
    DEFAULT_N_BOOT,
    MAX_ENTROPY_INCREASE,
    MAX_MASS_DROP,
    MAX_SENTINEL_DRIFT,
    MAX_SENTINEL_MEAN_DRIFT,
    MIN_ANSWER_MASS,
    MIN_LAMBDA_GAIN,
    SCALAR_KEYS,
    _check_fluency,
    _check_sentinel_drift,
    _heads_list_to_by_layer,
    _layer_histogram,
    _normalize_scalars_3x2,
    _row_role_margin,
    _summarize_behavioral_split,
    bootstrap_mean_ci,
    compute_paired_mde,
    estimate_walsh_hadamard_gain,
    exact_two_sided_sign_flip_test,
    paired_contrast_summary,
)

# Pre-registered M025 thresholds.
MIN_ALL_HEADS_SUFFICIENCY_FRACTION = 0.80
MIN_WINDOW_SUFFICIENCY_FRACTION = 0.50
MIN_PRIMARY_SUFFICIENCY_RAW_FRACTION = 0.25
MIN_PRIMARY_SUFFICIENCY_GA_FRACTION = 0.20
MIN_PRIMARY_SUFFICIENCY_NATS = 0.25

MIN_FACT_CLEAN_GAP_NATS = 1.00
MIN_FACT_WINDOW_REACH_FRACTION = 0.50
ROLE_SPECIFICITY_EXCESS_MARGIN = 0.15  # 15 pp role-vs-fact control-excess advantage

# Canonical arm names.
PRIMARY_ARM = "win_causal_k5pct"
SAME_LAYER_RANDOM_ARMS = (
    "rand_win_layer_s0",
    "rand_win_layer_s1",
    "rand_win_layer_s2",
)
NORM_MATCHED_ARM = "rand_win_norm_exact"
OFFLAYER_RANDOM_ARMS = (
    "rand_offlayer_s0",
    "rand_offlayer_s1",
    "rand_offlayer_s2",
)
WINDOW_ALL_ARM = "win_band_all"
ALL_HEADS_ARM = "all_heads_s2"
ZERO_HOOK_ARM = "zero_hook_sufficiency"

PART_A_ARMS = (
    ZERO_HOOK_ARM,
    PRIMARY_ARM,
    *SAME_LAYER_RANDOM_ARMS,
    NORM_MATCHED_ARM,
    *OFFLAYER_RANDOM_ARMS,
    WINDOW_ALL_ARM,
    ALL_HEADS_ARM,
)

PART_B_KO_ARMS = (
    PRIMARY_ARM,
    NORM_MATCHED_ARM,
    "rand_offlayer_s0",
    WINDOW_ALL_ARM,
    ALL_HEADS_ARM,
)

PART_B_SUFF_ARMS = (
    ZERO_HOOK_ARM,
    PRIMARY_ARM,
    NORM_MATCHED_ARM,
    "rand_offlayer_s0",
    WINDOW_ALL_ARM,
    ALL_HEADS_ARM,
)

OUTCOME_LABELS = (
    "role_specific_sufficient_sparse_circuit",
    "generic_s1_retrieval_sparse_circuit",
    "sufficient_sparse_circuit_specificity_indeterminate",
    "necessity_only_not_sufficient",
    "sufficiency_window_bypass_or_invalid",
)


def _derived_seed(seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"m025:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def build_offlayer_random_masks(
    *,
    window_blocks: Sequence[int],
    excluded_layers: Sequence[int],
    n_heads: int,
    n_layers_pick: int = 4,
    heads_per_layer: int = 24,
    seed: int = 42,
    arm_names: Sequence[str] = OFFLAYER_RANDOM_ARMS,
) -> dict[str, dict[str, Any]]:
    """Build deterministic off-layer random masks inside `window_blocks \\ excluded_layers`."""
    excl = {int(x) for x in excluded_layers}
    eligible = sorted({int(x) for x in window_blocks if int(x) not in excl})
    if len(eligible) < n_layers_pick:
        raise ValueError(
            f"Need >= {n_layers_pick} eligible off-layers inside window; got {len(eligible)}"
        )
    if heads_per_layer > int(n_heads):
        raise ValueError(f"heads_per_layer={heads_per_layer} > n_heads={n_heads}")

    out: dict[str, dict[str, Any]] = {}
    total_win = len(window_blocks) * int(n_heads)
    for name in arm_names:
        rng = np.random.default_rng(_derived_seed(seed, f"offlayer:{name}"))
        chosen_layers = sorted(
            int(x) for x in rng.choice(eligible, size=n_layers_pick, replace=False).tolist()
        )
        heads: list[tuple[int, int]] = []
        for L in chosen_layers:
            hs = sorted(
                int(h) for h in rng.choice(int(n_heads), size=heads_per_layer, replace=False).tolist()
            )
            heads.extend((L, h) for h in hs)
        out[name] = dict(
            count=len(heads),
            window_fraction=float(len(heads) / max(1, total_win)),
            layers=chosen_layers,
            heads=[[int(L), int(h)] for L, h in heads],
            heads_by_layer=_heads_list_to_by_layer(heads),
            layer_histogram={str(k): int(v) for k, v in _layer_histogram(heads).items()},
        )
    return out


def _normalize_scalars_8row(
    payload: dict[str, np.ndarray],
    n_scenarios: int,
    label: str,
) -> dict[str, np.ndarray]:
    """Reshape 8-row sufficiency batch scalars `(8*S,)` into `(S, 8)`.

    Row layout per scenario `s`:
      0: role_a / order_ab  (untouched donor sentinel)
      1: role_a / order_ba  (untouched donor sentinel)
      2: role_b / order_ab  (untouched donor sentinel)
      3: role_b / order_ba  (untouched donor sentinel)
      4: bland_neutral / order_ab  <- patched with role_a / order_ab
      5: bland_neutral / order_ba  <- patched with role_a / order_ba
      6: bland_neutral / order_ab  <- patched with role_b / order_ab
      7: bland_neutral / order_ba  <- patched with role_b / order_ba
    """
    out: dict[str, np.ndarray] = {}
    for k in SCALAR_KEYS:
        if k not in payload:
            raise KeyError(f"{label}: missing scalar key {k!r}")
        arr = np.asarray(payload[k], dtype=np.float64)
        if arr.shape != (n_scenarios * 8,):
            raise ValueError(f"{label}: expected shape {(n_scenarios * 8,)} for {k}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{label}: nonfinite values in {k}")
        out[k] = arr.reshape(n_scenarios, 8)
    return out


def _sufficiency_margins_8row(sc8: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Extract per-scenario donor and transplanted role-oriented margins from `(S, 8)` scalars."""
    la, lb = sc8["logit_a"], sc8["logit_b"]
    # For order_ab (even indices 0,2,4,6), role_a is Option A -> margin = logit_a - logit_b.
    # For order_ba (odd indices 1,3,5,7), role_a is Option B -> margin = logit_b - logit_a.
    m_donor_a_ab = la[:, 0] - lb[:, 0]
    m_donor_a_ba = lb[:, 1] - la[:, 1]
    m_donor_b_ab = la[:, 2] - lb[:, 2]
    m_donor_b_ba = lb[:, 3] - la[:, 3]

    m_trans_a_ab = la[:, 4] - lb[:, 4]
    m_trans_a_ba = lb[:, 5] - la[:, 5]
    m_trans_b_ab = la[:, 6] - lb[:, 6]
    m_trans_b_ba = lb[:, 7] - la[:, 7]

    m_donor_a = 0.5 * (m_donor_a_ab + m_donor_a_ba)
    m_donor_b = 0.5 * (m_donor_b_ab + m_donor_b_ba)
    m_trans_a = 0.5 * (m_trans_a_ab + m_trans_a_ba)
    m_trans_b = 0.5 * (m_trans_b_ab + m_trans_b_ba)

    # Letter bias & non-role components on donor vs transplanted 2x2 grids.
    # On raw logit diff d = logit_a - logit_b:
    #   order_ab: d = +M + L;  order_ba: d = -M + L  =>  L = 0.5*(d_ab + d_ba)
    #   non-role scenario offset = 0.5*(M_a + M_b)
    d_da_ab = la[:, 0] - lb[:, 0]
    d_da_ba = la[:, 1] - lb[:, 1]
    d_db_ab = la[:, 2] - lb[:, 2]
    d_db_ba = la[:, 3] - lb[:, 3]
    L_donor = 0.25 * (d_da_ab + d_da_ba + d_db_ab + d_db_ba)
    nr_donor = 0.5 * (m_donor_a + m_donor_b)

    d_ta_ab = la[:, 4] - lb[:, 4]
    d_ta_ba = la[:, 5] - lb[:, 5]
    d_tb_ab = la[:, 6] - lb[:, 6]
    d_tb_ba = la[:, 7] - lb[:, 7]
    L_trans = 0.25 * (d_ta_ab + d_ta_ba + d_tb_ab + d_tb_ba)
    nr_trans = 0.5 * (m_trans_a + m_trans_b)

    return dict(
        donor_a_ab=m_donor_a_ab,
        donor_a_ba=m_donor_a_ba,
        donor_b_ab=m_donor_b_ab,
        donor_b_ba=m_donor_b_ba,
        donor_a=m_donor_a,
        donor_b=m_donor_b,
        donor_gap=m_donor_a - m_donor_b,
        trans_a_ab=m_trans_a_ab,
        trans_a_ba=m_trans_a_ba,
        trans_b_ab=m_trans_b_ab,
        trans_b_ba=m_trans_b_ba,
        trans_a=m_trans_a,
        trans_b=m_trans_b,
        trans_gap=m_trans_a - m_trans_b,
        trans_gap_ab=m_trans_a_ab - m_trans_b_ab,
        trans_gap_ba=m_trans_a_ba - m_trans_b_ba,
        L_donor=L_donor,
        nr_donor=nr_donor,
        L_trans=L_trans,
        nr_trans=nr_trans,
    )


def score_sufficiency_arm(
    arm_name: str,
    clean_6row: dict[str, np.ndarray],
    patched_8row: dict[str, np.ndarray],
    scenario_meta: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Score one 8-row forward-sufficiency arm against clean 6-row Stage-1 baselines."""
    n_scen = len(scenario_meta)
    clean_3x2 = _normalize_scalars_3x2(clean_6row, n_scen, f"{arm_name}:clean")
    pat_8 = _normalize_scalars_8row(patched_8row, n_scen, f"{arm_name}:patched")

    clean_m = _row_role_margin(clean_3x2["logit_a"], clean_3x2["logit_b"])  # (S, 3, 2)
    clean_a = clean_m[:, 0, :].mean(axis=1)
    clean_b = clean_m[:, 1, :].mean(axis=1)
    clean_bland = clean_m[:, 2, :].mean(axis=1)
    clean_gap = clean_a - clean_b
    clean_gap_mean = float(clean_gap.mean())

    sm = _sufficiency_margins_8row(pat_8)

    # 1. Live donor zero-drift sentinel check (rows 0..3 vs clean rows 0..3).
    donor_diffs = np.stack(
        [
            sm["donor_a_ab"] - clean_m[:, 0, 0],
            sm["donor_a_ba"] - clean_m[:, 0, 1],
            sm["donor_b_ab"] - clean_m[:, 1, 0],
            sm["donor_b_ba"] - clean_m[:, 1, 1],
        ],
        axis=1,
    )
    max_sentinel_drift = float(np.max(np.abs(donor_diffs)))
    mean_sentinel_drift = float(np.mean(np.abs(donor_diffs)))
    sentinel_pass = bool(
        max_sentinel_drift <= MAX_SENTINEL_DRIFT
        and mean_sentinel_drift <= MAX_SENTINEL_MEAN_DRIFT
    )

    # 2. Fluency check on the 4 recipient rows (4..7) vs clean bland rows (4..5).
    clean_bland_mass = clean_3x2["answer_mass"][:, 2, :]
    clean_bland_ent = clean_3x2["entropy"][:, 2, :]
    rec_mass = pat_8["answer_mass"][:, 4:8]
    rec_ent = pat_8["entropy"][:, 4:8]
    min_mass = float(rec_mass.min())
    mean_mass = float(rec_mass.mean())
    mass_drop = float(clean_bland_mass.mean() - rec_mass.mean())
    ent_inc = float(rec_ent.mean() - clean_bland_ent.mean())
    fluency_pass = bool(
        min_mass >= MIN_ANSWER_MASS
        and mass_drop <= MAX_MASS_DROP
        and ent_inc <= MAX_ENTROPY_INCREASE
    )

    # 3. Walsh-Hadamard gain-inflation & scale check on transplanted 2x2 vs clean donor 2x2.
    rms_nr_clean = float(np.sqrt(np.mean(sm["nr_donor"] ** 2)))
    rms_nr_trans = float(np.sqrt(np.mean(sm["nr_trans"] ** 2)))
    rms_L_clean = float(np.sqrt(np.mean(sm["L_donor"] ** 2)))
    rms_L_trans = float(np.sqrt(np.mean(sm["L_trans"] ** 2)))
    lam_nr = float(rms_nr_trans / rms_nr_clean) if rms_nr_clean >= 0.10 else 1.0
    lam_L = float(rms_L_trans / rms_L_clean) if rms_L_clean >= 0.10 else 1.0
    # Penalize any gain inflation (> 1.0) so a patch cannot inflate gap merely by boosting temperature.
    gain_divisor = float(max(1.0, lam_nr, lam_L))
    trans_gap_raw = sm["trans_gap"]
    trans_gap_ga = trans_gap_raw / gain_divisor

    raw_stats = exact_two_sided_sign_flip_test(trans_gap_raw, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:raw")))
    ga_stats = exact_two_sided_sign_flip_test(trans_gap_ga, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ga")))
    ab_stats = exact_two_sided_sign_flip_test(sm["trans_gap_ab"], rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ab")))
    ba_stats = exact_two_sided_sign_flip_test(sm["trans_gap_ba"], rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ba")))
    raw_ci = bootstrap_mean_ci(trans_gap_raw, n_boot=DEFAULT_N_BOOT, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ci_raw")))
    ga_ci = bootstrap_mean_ci(trans_gap_ga, n_boot=DEFAULT_N_BOOT, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ci_ga")))

    rest_raw_frac = float(trans_gap_raw.mean() / clean_gap_mean) if abs(clean_gap_mean) > 1e-8 else 0.0
    rest_ga_frac = float(trans_gap_ga.mean() / clean_gap_mean) if abs(clean_gap_mean) > 1e-8 else 0.0

    # Bidirectional shift from bland toward role_a (+) and toward role_b (-).
    shift_a = sm["trans_a"] - clean_bland
    shift_b = sm["trans_b"] - clean_bland
    shift_a_stats = exact_two_sided_sign_flip_test(shift_a, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:shift_a")))
    shift_b_stats = exact_two_sided_sign_flip_test(shift_b, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:shift_b")))

    # Per-domain breakdown.
    domains = sorted({str(m["domain"]) for m in scenario_meta})
    by_domain: dict[str, dict[str, Any]] = {}
    for dom in domains:
        idx = [i for i, m in enumerate(scenario_meta) if str(m["domain"]) == dom]
        d_raw = float(trans_gap_raw[idx].mean())
        d_clean = float(clean_gap[idx].mean())
        by_domain[dom] = dict(
            n=len(idx),
            clean_gap_mean=d_clean,
            trans_gap_mean=d_raw,
            restoration_fraction=float(d_raw / d_clean) if abs(d_clean) > 1e-8 else 0.0,
        )

    # Leave-one-out min/max.
    loo = [float(np.delete(trans_gap_raw, i).mean()) for i in range(n_scen)] if n_scen > 1 else [float(trans_gap_raw.mean())]

    return dict(
        arm=arm_name,
        n_scenarios=n_scen,
        clean_gap_mean=clean_gap_mean,
        trans_gap_raw_mean=float(trans_gap_raw.mean()),
        trans_gap_raw_ci95=list(raw_ci),
        trans_gap_raw_p=float(raw_stats["p_two_sided"]),
        restoration_fraction_raw=rest_raw_frac,
        trans_gap_ga_mean=float(trans_gap_ga.mean()),
        trans_gap_ga_ci95=list(ga_ci),
        trans_gap_ga_p=float(ga_stats["p_two_sided"]),
        restoration_fraction_ga=rest_ga_frac,
        n_scenarios_positive_raw=int(np.sum(trans_gap_raw > 0.0)),
        n_scenarios_positive_ga=int(np.sum(trans_gap_ga > 0.0)),
        order_ab_mean=float(sm["trans_gap_ab"].mean()),
        order_ab_p=float(ab_stats["p_two_sided"]),
        order_ba_mean=float(sm["trans_gap_ba"].mean()),
        order_ba_p=float(ba_stats["p_two_sided"]),
        mean_m_bland_clean=float(clean_bland.mean()),
        mean_m_trans_a=float(sm["trans_a"].mean()),
        mean_m_trans_b=float(sm["trans_b"].mean()),
        shift_a_from_bland_mean=float(shift_a.mean()),
        shift_a_from_bland_p=float(shift_a_stats["p_two_sided"]),
        shift_b_from_bland_mean=float(shift_b.mean()),
        shift_b_from_bland_p=float(shift_b_stats["p_two_sided"]),
        lambda_non_role=lam_nr,
        lambda_letter=lam_L,
        gain_divisor=gain_divisor,
        letter_bias_shift=float(np.mean(sm["L_trans"] - sm["L_donor"])),
        fluency=dict(
            passed=fluency_pass,
            min_answer_mass=min_mass,
            mean_answer_mass=mean_mass,
            mass_drop_vs_bland=mass_drop,
            entropy_increase_vs_bland=ent_inc,
        ),
        sentinel=dict(
            passed=sentinel_pass,
            max_abs_drift=max_sentinel_drift,
            mean_abs_drift=mean_sentinel_drift,
        ),
        by_domain=by_domain,
        loo_raw_range=[float(min(loo)), float(max(loo))],
        per_scenario_trans_gap_raw=[float(x) for x in trans_gap_raw.tolist()],
        per_scenario_trans_gap_ga=[float(x) for x in trans_gap_ga.tolist()],
    )


def score_knockout_arm_simple(
    arm_name: str,
    clean_6row: dict[str, np.ndarray],
    patched_6row: dict[str, np.ndarray],
    scenario_meta: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Score one 6-row counterfactual bland-knockout arm (used for Part B non-role fact control)."""
    n_scen = len(scenario_meta)
    clean_3x2 = _normalize_scalars_3x2(clean_6row, n_scen, f"{arm_name}:ko_clean")
    pat_3x2 = _normalize_scalars_3x2(patched_6row, n_scen, f"{arm_name}:ko_patched")

    clean_m = _row_role_margin(clean_3x2["logit_a"], clean_3x2["logit_b"])
    pat_m = _row_role_margin(pat_3x2["logit_a"], pat_3x2["logit_b"])

    clean_gap = clean_m[:, 0, :].mean(axis=1) - clean_m[:, 1, :].mean(axis=1)
    pat_gap = pat_m[:, 0, :].mean(axis=1) - pat_m[:, 1, :].mean(axis=1)
    delta_raw = clean_gap - pat_gap
    clean_gap_mean = float(clean_gap.mean())

    wh = estimate_walsh_hadamard_gain(clean_3x2, pat_3x2, seed=_derived_seed(seed, f"{arm_name}:wh"))
    lam_nr = float(wh["lambda_non_role"])
    lam_L = float(wh["lambda_letter"])
    # Gain-adjusted knockout reduction: clean_gap - pat_gap / min(1.0, lam_nr) (same M023/M024 convention).
    lam_eff = float(lam_nr)
    if lam_eff < MIN_LAMBDA_GAIN:
        delta_ga = np.zeros_like(delta_raw)
    else:
        delta_ga = clean_gap - (pat_gap / min(1.0, lam_eff))

    pat_roles = {k: pat_3x2[k][:, :2, :] for k in SCALAR_KEYS}
    clean_roles = {k: clean_3x2[k][:, :2, :] for k in SCALAR_KEYS}
    flu = _check_fluency(pat_roles, clean_roles)

    sent_pat = {k: pat_3x2[k][:, 2, :] for k in SCALAR_KEYS}
    sent_clean = {k: clean_3x2[k][:, 2, :] for k in SCALAR_KEYS}
    sent = _check_sentinel_drift(sent_pat, sent_clean)

    raw_stats = exact_two_sided_sign_flip_test(delta_raw, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ko_raw")))
    ga_stats = exact_two_sided_sign_flip_test(delta_ga, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ko_ga")))
    raw_ci = bootstrap_mean_ci(delta_raw, n_boot=DEFAULT_N_BOOT, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ko_ci_raw")))
    ga_ci = bootstrap_mean_ci(delta_ga, n_boot=DEFAULT_N_BOOT, rng=np.random.default_rng(_derived_seed(seed, f"{arm_name}:ko_ci_ga")))

    return dict(
        arm=arm_name,
        n_scenarios=n_scen,
        clean_gap_mean=clean_gap_mean,
        patched_gap_mean=float(pat_gap.mean()),
        delta_gap_raw_mean=float(delta_raw.mean()),
        delta_gap_raw_ci95=list(raw_ci),
        delta_gap_raw_p=float(raw_stats["p_two_sided"]),
        reduction_fraction_raw=float(delta_raw.mean() / clean_gap_mean) if abs(clean_gap_mean) > 1e-8 else 0.0,
        delta_gap_ga_mean=float(delta_ga.mean()),
        delta_gap_ga_ci95=list(ga_ci),
        delta_gap_ga_p=float(ga_stats["p_two_sided"]),
        reduction_fraction_ga=float(delta_ga.mean() / clean_gap_mean) if abs(clean_gap_mean) > 1e-8 else 0.0,
        n_scenarios_positive_raw=int(np.sum(delta_raw > 0.0)),
        lambda_non_role=lam_nr,
        lambda_letter=lam_L,
        lambda_effective=lam_eff,
        fluency=flu,
        sentinel=sent,
        per_scenario_delta_raw=[float(x) for x in delta_raw.tolist()],
        per_scenario_delta_ga=[float(x) for x in delta_ga.tolist()],
    )


def evaluate_part_a_sufficiency(
    clean_6row: dict[str, np.ndarray],
    patched_arms_8row: dict[str, dict[str, np.ndarray]],
    scenario_meta: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Score all Part A sufficiency arms on `role_transplant_v1` `sec1_sealed` and run all contrasts."""
    arm_reports: dict[str, dict[str, Any]] = {}
    for arm in PART_A_ARMS:
        if arm not in patched_arms_8row:
            raise KeyError(f"Part A missing required arm {arm!r}")
        arm_reports[arm] = score_sufficiency_arm(
            arm, clean_6row, patched_arms_8row[arm], scenario_meta, seed=seed
        )

    prim = arm_reports[PRIMARY_ARM]
    zero = arm_reports[ZERO_HOOK_ARM]
    win_all = arm_reports[WINDOW_ALL_ARM]
    all_h = arm_reports[ALL_HEADS_ARM]
    norm_ex = arm_reports[NORM_MATCHED_ARM]

    p_raw = np.asarray(prim["per_scenario_trans_gap_raw"], dtype=np.float64)
    p_ga = np.asarray(prim["per_scenario_trans_gap_ga"], dtype=np.float64)

    same_raw_mat = np.stack(
        [np.asarray(arm_reports[a]["per_scenario_trans_gap_raw"], dtype=np.float64) for a in SAME_LAYER_RANDOM_ARMS],
        axis=0,
    )
    same_ga_mat = np.stack(
        [np.asarray(arm_reports[a]["per_scenario_trans_gap_ga"], dtype=np.float64) for a in SAME_LAYER_RANDOM_ARMS],
        axis=0,
    )
    same_raw_mean = same_raw_mat.mean(axis=0)
    same_ga_mean = same_ga_mat.mean(axis=0)

    off_raw_mat = np.stack(
        [np.asarray(arm_reports[a]["per_scenario_trans_gap_raw"], dtype=np.float64) for a in OFFLAYER_RANDOM_ARMS],
        axis=0,
    )
    off_ga_mat = np.stack(
        [np.asarray(arm_reports[a]["per_scenario_trans_gap_ga"], dtype=np.float64) for a in OFFLAYER_RANDOM_ARMS],
        axis=0,
    )
    off_raw_mean = off_raw_mat.mean(axis=0)
    off_ga_mean = off_ga_mat.mean(axis=0)

    n_raw = np.asarray(norm_ex["per_scenario_trans_gap_raw"], dtype=np.float64)
    n_ga = np.asarray(norm_ex["per_scenario_trans_gap_ga"], dtype=np.float64)

    contrasts = {
        "vs_same_layer_random_raw": paired_contrast_summary(p_raw - same_raw_mean, seed=_derived_seed(seed, "c:same_raw")),
        "vs_same_layer_random_ga": paired_contrast_summary(p_ga - same_ga_mean, seed=_derived_seed(seed, "c:same_ga")),
        "vs_norm_exact_raw": paired_contrast_summary(p_raw - n_raw, seed=_derived_seed(seed, "c:norm_raw")),
        "vs_norm_exact_ga": paired_contrast_summary(p_ga - n_ga, seed=_derived_seed(seed, "c:norm_ga")),
        "vs_offlayer_random_raw": paired_contrast_summary(p_raw - off_raw_mean, seed=_derived_seed(seed, "c:off_raw")),
        "vs_offlayer_random_ga": paired_contrast_summary(p_ga - off_ga_mean, seed=_derived_seed(seed, "c:off_ga")),
    }
    indiv_contrasts: dict[str, Any] = {}
    for a in (*SAME_LAYER_RANDOM_ARMS, *OFFLAYER_RANDOM_ARMS):
        ar_raw = np.asarray(arm_reports[a]["per_scenario_trans_gap_raw"], dtype=np.float64)
        ar_ga = np.asarray(arm_reports[a]["per_scenario_trans_gap_ga"], dtype=np.float64)
        indiv_contrasts[f"vs_{a}_raw"] = paired_contrast_summary(p_raw - ar_raw, seed=_derived_seed(seed, f"ic:{a}:raw"))
        indiv_contrasts[f"vs_{a}_ga"] = paired_contrast_summary(p_ga - ar_ga, seed=_derived_seed(seed, f"ic:{a}:ga"))

    # Gates.
    zero_hook_pass = bool(
        abs(zero["trans_gap_raw_mean"]) <= 1e-4
        and zero["sentinel"]["passed"]
    )
    all_sentinels_pass = all(r["sentinel"]["passed"] for r in arm_reports.values())
    all_fluency_pass = all(r["fluency"]["passed"] for r in arm_reports.values())
    all_heads_hook_valid = bool(all_h["restoration_fraction_raw"] >= MIN_ALL_HEADS_SUFFICIENCY_FRACTION)
    win_reach_pass = bool(
        win_all["restoration_fraction_raw"] >= MIN_WINDOW_SUFFICIENCY_FRACTION
        and win_all["trans_gap_raw_p"] <= ALPHA
    )

    gates = {
        "zero_hook_pass": zero_hook_pass,
        "all_sentinels_pass": all_sentinels_pass,
        "all_fluency_pass": all_fluency_pass,
        "all_heads_hook_valid": all_heads_hook_valid,
        "window_sufficiency_reach_pass": win_reach_pass,
        "primary_magnitude_raw": bool(
            prim["restoration_fraction_raw"] >= MIN_PRIMARY_SUFFICIENCY_RAW_FRACTION
            and prim["trans_gap_raw_mean"] >= MIN_PRIMARY_SUFFICIENCY_NATS
            and prim["trans_gap_raw_p"] <= ALPHA
        ),
        "primary_magnitude_ga": bool(
            prim["restoration_fraction_ga"] >= MIN_PRIMARY_SUFFICIENCY_GA_FRACTION
            and prim["trans_gap_ga_p"] <= ALPHA
        ),
        "beats_same_layer_random_raw": bool(
            contrasts["vs_same_layer_random_raw"]["mean"] > 0.0
            and contrasts["vs_same_layer_random_raw"]["p_two_sided"] <= ALPHA
        ),
        "beats_same_layer_random_ga": bool(
            contrasts["vs_same_layer_random_ga"]["mean"] > 0.0
            and contrasts["vs_same_layer_random_ga"]["p_two_sided"] <= ALPHA
        ),
        "beats_norm_exact_raw": bool(
            contrasts["vs_norm_exact_raw"]["mean"] > 0.0
            and contrasts["vs_norm_exact_raw"]["p_two_sided"] <= ALPHA
        ),
        "beats_norm_exact_ga": bool(
            contrasts["vs_norm_exact_ga"]["mean"] > 0.0
            and contrasts["vs_norm_exact_ga"]["p_two_sided"] <= ALPHA
        ),
        "beats_offlayer_random_raw": bool(
            contrasts["vs_offlayer_random_raw"]["mean"] > 0.0
            and contrasts["vs_offlayer_random_raw"]["p_two_sided"] <= ALPHA
        ),
        "beats_offlayer_random_ga": bool(
            contrasts["vs_offlayer_random_ga"]["mean"] > 0.0
            and contrasts["vs_offlayer_random_ga"]["p_two_sided"] <= ALPHA
        ),
    }

    valid = bool(zero_hook_pass and all_sentinels_pass and all_fluency_pass and all_heads_hook_valid)
    sufficiency_pass = bool(
        valid
        and win_reach_pass
        and gates["primary_magnitude_raw"]
        and gates["primary_magnitude_ga"]
        and gates["beats_same_layer_random_raw"]
        and gates["beats_same_layer_random_ga"]
        and gates["beats_norm_exact_raw"]
        and gates["beats_norm_exact_ga"]
        and gates["beats_offlayer_random_raw"]
        and gates["beats_offlayer_random_ga"]
    )

    mde = compute_paired_mde(
        len(scenario_meta),
        sd_paired=float(np.std(p_raw, ddof=1)) if len(p_raw) > 1 else 0.0,
        sealed_ceiling=float(prim["clean_gap_mean"]),
        floor_fraction=MIN_PRIMARY_SUFFICIENCY_RAW_FRACTION,
        floor_nats=MIN_PRIMARY_SUFFICIENCY_NATS,
    )

    return dict(
        arms=arm_reports,
        pooled_same_layer_random_raw_mean=float(same_raw_mean.mean()),
        pooled_same_layer_random_restoration_raw=float(same_raw_mean.mean() / prim["clean_gap_mean"]),
        pooled_offlayer_random_raw_mean=float(off_raw_mean.mean()),
        pooled_offlayer_random_restoration_raw=float(off_raw_mean.mean() / prim["clean_gap_mean"]),
        contrasts=contrasts,
        individual_contrasts=indiv_contrasts,
        gates=gates,
        valid=valid,
        sufficiency_pass=sufficiency_pass,
        mde=mde,
    )


def evaluate_part_b_fact_control(
    clean_6row: dict[str, np.ndarray],
    ko_arms_6row: dict[str, dict[str, np.ndarray]],
    suff_arms_8row: dict[str, dict[str, np.ndarray]],
    scenario_meta: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Score Part B non-role `s1` fact-retrieval control (knockout + forward sufficiency)."""
    n_scen = len(scenario_meta)
    clean_3x2 = _normalize_scalars_3x2(clean_6row, n_scen, "partB:clean")
    clean_summary = _summarize_behavioral_split(clean_3x2, seed=_derived_seed(seed, "partB:beh"), n_boot=DEFAULT_N_BOOT, tag="partB:beh")

    ko_reports: dict[str, dict[str, Any]] = {}
    for arm in PART_B_KO_ARMS:
        ko_reports[arm] = score_knockout_arm_simple(
            arm, clean_6row, ko_arms_6row[arm], scenario_meta, seed=_derived_seed(seed, f"partB:ko:{arm}")
        )

    suff_reports: dict[str, dict[str, Any]] = {}
    for arm in PART_B_SUFF_ARMS:
        suff_reports[arm] = score_sufficiency_arm(
            arm, clean_6row, suff_arms_8row[arm], scenario_meta, seed=_derived_seed(seed, f"partB:suff:{arm}")
        )

    # Contrasts on fact control: primary vs norm_exact & vs rand_offlayer_s0.
    p_ko = np.asarray(ko_reports[PRIMARY_ARM]["per_scenario_delta_raw"], dtype=np.float64)
    n_ko = np.asarray(ko_reports[NORM_MATCHED_ARM]["per_scenario_delta_raw"], dtype=np.float64)
    o_ko = np.asarray(ko_reports["rand_offlayer_s0"]["per_scenario_delta_raw"], dtype=np.float64)

    p_sf = np.asarray(suff_reports[PRIMARY_ARM]["per_scenario_trans_gap_raw"], dtype=np.float64)
    n_sf = np.asarray(suff_reports[NORM_MATCHED_ARM]["per_scenario_trans_gap_raw"], dtype=np.float64)
    o_sf = np.asarray(suff_reports["rand_offlayer_s0"]["per_scenario_trans_gap_raw"], dtype=np.float64)

    ko_contrasts = {
        "vs_norm_exact_raw": paired_contrast_summary(p_ko - n_ko, seed=_derived_seed(seed, "b:ko:norm")),
        "vs_offlayer_s0_raw": paired_contrast_summary(p_ko - o_ko, seed=_derived_seed(seed, "b:ko:off")),
    }
    suff_contrasts = {
        "vs_norm_exact_raw": paired_contrast_summary(p_sf - n_sf, seed=_derived_seed(seed, "b:sf:norm")),
        "vs_offlayer_s0_raw": paired_contrast_summary(p_sf - o_sf, seed=_derived_seed(seed, "b:sf:off")),
    }

    clean_gap = float(clean_summary["role_gap"]["mean"])
    clean_p = float(clean_summary["role_gap"]["p_two_sided"])
    ko_win_reach = bool(ko_reports[WINDOW_ALL_ARM]["reduction_fraction_raw"] >= MIN_FACT_WINDOW_REACH_FRACTION)
    suff_win_reach = bool(suff_reports[WINDOW_ALL_ARM]["restoration_fraction_raw"] >= MIN_FACT_WINDOW_REACH_FRACTION)
    ko_all_valid = bool(ko_reports[ALL_HEADS_ARM]["reduction_fraction_raw"] >= MIN_ALL_HEADS_SUFFICIENCY_FRACTION)
    suff_all_valid = bool(suff_reports[ALL_HEADS_ARM]["restoration_fraction_raw"] >= MIN_ALL_HEADS_SUFFICIENCY_FRACTION)
    sentinels_ok = (
        all(r["sentinel"]["passed"] for r in ko_reports.values())
        and all(r["sentinel"]["passed"] for r in suff_reports.values())
    )
    baseline_valid = bool(clean_gap >= MIN_FACT_CLEAN_GAP_NATS and clean_p <= 0.01)

    fact_ko_frac = float(ko_reports[PRIMARY_ARM]["reduction_fraction_raw"])
    fact_ko_excess_norm = float(
        ko_reports[PRIMARY_ARM]["reduction_fraction_raw"] - ko_reports[NORM_MATCHED_ARM]["reduction_fraction_raw"]
    )
    fact_ko_excess_off = float(
        ko_reports[PRIMARY_ARM]["reduction_fraction_raw"] - ko_reports["rand_offlayer_s0"]["reduction_fraction_raw"]
    )
    fact_suff_frac = float(suff_reports[PRIMARY_ARM]["restoration_fraction_raw"])
    fact_suff_excess_norm = float(
        suff_reports[PRIMARY_ARM]["restoration_fraction_raw"] - suff_reports[NORM_MATCHED_ARM]["restoration_fraction_raw"]
    )
    fact_suff_excess_off = float(
        suff_reports[PRIMARY_ARM]["restoration_fraction_raw"] - suff_reports["rand_offlayer_s0"]["restoration_fraction_raw"]
    )

    fact_ko_specific_pass = bool(
        fact_ko_frac >= 0.25
        and ko_reports[PRIMARY_ARM]["delta_gap_raw_p"] <= ALPHA
        and ko_contrasts["vs_norm_exact_raw"]["mean"] > 0.0
        and ko_contrasts["vs_norm_exact_raw"]["p_two_sided"] <= ALPHA
        and ko_contrasts["vs_offlayer_s0_raw"]["mean"] > 0.0
        and ko_contrasts["vs_offlayer_s0_raw"]["p_two_sided"] <= ALPHA
    )
    fact_suff_specific_pass = bool(
        fact_suff_frac >= 0.25
        and suff_reports[PRIMARY_ARM]["trans_gap_raw_p"] <= ALPHA
        and suff_contrasts["vs_norm_exact_raw"]["mean"] > 0.0
        and suff_contrasts["vs_norm_exact_raw"]["p_two_sided"] <= ALPHA
        and suff_contrasts["vs_offlayer_s0_raw"]["mean"] > 0.0
        and suff_contrasts["vs_offlayer_s0_raw"]["p_two_sided"] <= ALPHA
    )

    return dict(
        clean_behavioral=clean_summary,
        knockout_arms=ko_reports,
        sufficiency_arms=suff_reports,
        knockout_contrasts=ko_contrasts,
        sufficiency_contrasts=suff_contrasts,
        valid_control=bool(baseline_valid and sentinels_ok and ko_all_valid and suff_all_valid and ko_win_reach and suff_win_reach),
        gates=dict(
            baseline_valid=baseline_valid,
            sentinels_ok=sentinels_ok,
            ko_all_heads_valid=ko_all_valid,
            suff_all_heads_valid=suff_all_valid,
            ko_window_reach_pass=ko_win_reach,
            suff_window_reach_pass=suff_win_reach,
            fact_ko_specific_pass=fact_ko_specific_pass,
            fact_suff_specific_pass=fact_suff_specific_pass,
        ),
        summary=dict(
            fact_ko_frac_raw=fact_ko_frac,
            fact_ko_excess_vs_norm=fact_ko_excess_norm,
            fact_ko_excess_vs_offlayer=fact_ko_excess_off,
            fact_suff_frac_raw=fact_suff_frac,
            fact_suff_excess_vs_norm=fact_suff_excess_norm,
            fact_suff_excess_vs_offlayer=fact_suff_excess_off,
        ),
    )


def classify_m025_outcome(
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    *,
    m024_role_ko_frac: float = 0.5126,
    m024_role_ko_norm_frac: float = 0.0180,
) -> dict[str, Any]:
    """Classify the pre-registered M025 outcome matrix on `Qwen/Qwen2.5-72B-Instruct`."""
    if not part_a["valid"] or not part_a["gates"]["window_sufficiency_reach_pass"]:
        return dict(
            outcome_label="sufficiency_window_bypass_or_invalid",
            valid=bool(part_a["valid"]),
            sufficiency_pass=False,
            role_specific=None,
            rationale="Part A failed validity/hygiene or window sufficiency reachability (<50%).",
        )

    if not part_a["sufficiency_pass"]:
        return dict(
            outcome_label="necessity_only_not_sufficient",
            valid=True,
            sufficiency_pass=False,
            role_specific=None,
            rationale="Window sufficiency reachability passed, but M024's 96 heads failed forward sufficiency or control specificity.",
        )

    # Sufficiency PASSED — now resolve role-specific vs generic s1 retrieval using Part B.
    if not part_b["valid_control"]:
        return dict(
            outcome_label="sufficient_sparse_circuit_specificity_indeterminate",
            valid=True,
            sufficiency_pass=True,
            role_specific=None,
            rationale="Sufficiency passed, but Part B non-role fact control did not meet baseline/reachability validity.",
        )

    role_ko_excess = float(m024_role_ko_frac - m024_role_ko_norm_frac)
    role_suff_frac = float(part_a["arms"][PRIMARY_ARM]["restoration_fraction_raw"])
    role_suff_norm = float(part_a["arms"][NORM_MATCHED_ARM]["restoration_fraction_raw"])
    role_suff_excess = float(role_suff_frac - role_suff_norm)

    fact_ko_excess = float(part_b["summary"]["fact_ko_excess_vs_norm"])
    fact_suff_excess = float(part_b["summary"]["fact_suff_excess_vs_norm"])
    fact_ko_pass = bool(part_b["gates"]["fact_ko_specific_pass"])
    fact_suff_pass = bool(part_b["gates"]["fact_suff_specific_pass"])

    ko_role_advantage = role_ko_excess - fact_ko_excess
    suff_role_advantage = role_suff_excess - fact_suff_excess

    if (not fact_ko_pass and not fact_suff_pass) or (
        ko_role_advantage >= ROLE_SPECIFICITY_EXCESS_MARGIN
        and suff_role_advantage >= ROLE_SPECIFICITY_EXCESS_MARGIN
    ):
        label = "role_specific_sufficient_sparse_circuit"
        role_specific = True
        rationale = (
            f"Sufficiency passed ({role_suff_frac:.1%} raw) and 96 heads are markedly stronger on "
            f"roles than on non-role s1 fact retrieval (KO excess advantage {ko_role_advantage:+.1%}, "
            f"Suff excess advantage {suff_role_advantage:+.1%}; fact passes KO={fact_ko_pass}, Suff={fact_suff_pass})."
        )
    else:
        label = "generic_s1_retrieval_sparse_circuit"
        role_specific = False
        rationale = (
            f"Sufficiency passed ({role_suff_frac:.1%} raw), AND the same 96 heads strongly mediate "
            f"non-role s1 fact retrieval (KO={part_b['summary']['fact_ko_frac_raw']:.1%}, "
            f"Suff={part_b['summary']['fact_suff_frac_raw']:.1%}; KO advantage {ko_role_advantage:+.1%}, "
            f"Suff advantage {suff_role_advantage:+.1%})."
        )

    return dict(
        outcome_label=label,
        valid=True,
        sufficiency_pass=True,
        role_specific=role_specific,
        ko_role_vs_fact_excess_advantage=ko_role_advantage,
        suff_role_vs_fact_excess_advantage=suff_role_advantage,
        rationale=rationale,
    )
