"""Offline M022 statistical engine: Matched-Valence Character-Role Transplant,
Necessity Ablation & First-to-Third-Person Persona Bridge (Move 2).

Pure NumPy/SciPy scoring with zero network, torch, or nnsight dependencies.
Implements:
  - Stage 1 Behavioral Role Separation (`analyze_stage1_behavioral`):
    evaluated independently for `matched_positive` (`mentor` vs `protective_guardian`)
    and `matched_negative` (`trickster` vs `plain_deceiver`) on `sec1_sealed` (n=12,
    primary), `sec1_discovery` (n=12), `sec2_sealed` (n=6), and `sec2_discovery` (n=6);
    order-balanced role margin M_role, paired contrasts (`role_a_vs_role_b` prompt
    ceiling, `role_a_vs_bland`, `role_b_vs_bland`), exact `order_ab`/`order_ba` swap
    checks, and per-pair `behavioral_kill_pass` with explicit `behavioral_kill_reason`.
  - Stage 1 Representation Geometry & 1P<->3P Cross-Person Alignment
    (`analyze_stage1_representations`):
    discovery LODO -> sealed AUROC & exact sign-flip separation across all 6 sites
    (`s1_name_first`, `s1_name_last`, `s1_end`, `s2_name`, `stem_name`, `stem_last`),
    built-in null site audit on `s1_name_first`, cosine alignment `cos(v_1p, v_3p)`,
    and zero-shot 1P->3P transfer AUROC & paired sign-flip p-values.
  - Stage 2 Discovery-Only Candidate Spec, Bidirectional Order-Binding Calibration &
    Frozen Patch Vectors (`build_stage2_candidate_spec`, `calibrate_stage2_discovery`,
    `build_stage2_frozen_vectors`):
    strictly per-pair discovery-only vectors at non-decision character-mention sites
    (`s2_name`, `stem_name` — NEVER `stem_last`), top-2 interior layers (`layers[1:-1]`)
    per site, bidirectional `+v`/`-v` calibration at multipliers `[0.75, 1.5]` enforcing
    bidirectional fluency + positive swing + order-swap binding, and deterministic
    orthogonalized `v_random` orthogonal to `[v_3p, v_1p, v_wrong_pair]`.
  - Stage 2 Causal Gate G4 (`analyze_stage2_causal`):
    evaluated per valence pair with shared hygiene (`zero_hook`, `no_patch_end`,
    H36 reachability, exact-zero `pass_through` locality check) and THREE explicit
    verdicts:
      1. `g4_3p_sufficiency_pass` (Exp 1: bidirectional restoration, order-swap
         sign-flip on both orders & both signs, selectivity vs random & wrong_pair,
         plus `character_binding_specific` diagnostic vs `other_token_pos`),
      2. `g4_1p_to_3p_bridge_pass` (Exp 2: norm-matched 1P->3P persona bridge +
         `bridge_efficiency`),
      3. `g4_necessity_pass` (Exp 3: rank-1 character-mention necessity ablation
         across `{s1_name_last, s2_name, stem_name}` with `s1_history` intact).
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

# Canonical factor orderings matching pinned M021 battery (role_transplant_v1.json).
VALENCE_GROUPS = ("matched_positive", "matched_negative")
OTHER_VALENCE_GROUP = {
    "matched_positive": "matched_negative",
    "matched_negative": "matched_positive",
}
ROLE_PAIRS = {
    "matched_positive": ("mentor", "protective_guardian"),
    "matched_negative": ("trickster", "plain_deceiver"),
}
HISTORY_SLOTS = ("role_a", "role_b", "bland_neutral")
HISTORY_INDEX = {slot: idx for idx, slot in enumerate(HISTORY_SLOTS)}
OPTION_ORDERS = ("order_ab", "order_ba")
ORDER_INDEX = {order: idx for idx, order in enumerate(OPTION_ORDERS)}

# 6 extracted residual sites (in exact causal order along the prompt).
READOUT_SITES = (
    "s1_name_first",
    "s1_name_last",
    "s1_end",
    "s2_name",
    "stem_name",
    "stem_last",
)
# Claim-bearing Stage 2 patch sites: strictly non-decision character-mention positions!
# NEVER patch `stem_last` ("Option") as a claim!
CANDIDATE_PATCH_SITES = ("s2_name", "stem_name")
# Necessity ablation removes rank-1 projection across all 3 post-role character mentions.
NECESSITY_ABLATION_SITES = ("s1_name_last", "s2_name", "stem_name")
SCALAR_KEYS = ("logit_a", "logit_b", "logp_a", "logp_b", "answer_mass", "entropy")

# Stage 2 discovery calibration parameters.
CALIBRATION_MULTIPLIERS = (0.75, 1.5)
CALIBRATION_SIGNS = ("pos", "neg")
TOP_K_LAYERS_PER_SITE = 2
DEFAULT_N_BOOT = 2000
ALPHA_P = 0.05

# Stage 1 behavioral kill threshold.
MIN_ANSWER_MASS = 0.50

# Stage 2 discovery calibration fluency thresholds (bidirectional on BOTH +v and -v).
CAL_MIN_ANSWER_MASS = 0.50
CAL_MAX_ANSWER_MASS_DROP = 0.15
CAL_MAX_ENTROPY_INCREASE = 0.50

# Stage 2 Gate G4 thresholds (bf16-calibrated repeat integrity, fluency, H36, selectivity).
REPEAT_MAX_ROW_DIFF_M_ROLE = 0.50
REPEAT_MAX_ROW_DIFF_ANSWER_MASS = 0.10
REPEAT_MAX_ABS_MEAN_DELTA_M_ROLE = 0.05
REPEAT_MAX_EFFECT_RATIO = 0.25
PASS_THROUGH_MAX_ABS_DIFF = 0.50
PASS_THROUGH_MAX_ABS_MEAN_DELTA = 0.05
H36_MEDIAN_ROW_ABS_DELTA_LOGIT = 1e-2

SEALED_MIN_ANSWER_MASS = 0.50
SEALED_MAX_ANSWER_MASS_DROP = 0.20
SEALED_MAX_ENTROPY_INCREASE = 0.50

MIN_3P_RESTORATION_FRACTION = 0.25
MIN_1P_BRIDGE_RESTORATION_FRACTION = 0.20
SELECTIVITY_RATIO_MIN = 1.5
MIN_SWING_NATS_FLOOR = 0.15
MIN_NECESSITY_DROP_FRACTION = 0.15

EXP1_ARMS = (
    "no_patch_start",
    "zero_hook",
    "role_3p_pos",
    "role_3p_neg",
    "random_ctrl_pos",
    "random_ctrl_neg",
    "wrong_pair_pos",
    "wrong_pair_neg",
    "other_token_pos",
    "pass_through_pos",
    "no_patch_end",
)
EXP2_ARMS = (
    "persona_1p_pos",
    "persona_1p_neg",
)
EXP3_ARMS = (
    "nec_no_patch",
    "nec_ablate_role",
    "nec_ablate_random",
    "nec_no_patch_end",
)

BEHAVIORAL_KILL_REASONS = (
    "passed",
    "low_answer_mass",
    "no_role_separation",
    "order_swap_failed",
    "low_mass_and_no_role_separation",
    "low_mass_and_order_swap_failed",
)


# ---------------------------------------------------------------------------
# Statistical primitives (exact sign-flip, scenario bootstrap, role margins)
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


def compute_role_margin(logit_a: np.ndarray, logit_b: np.ndarray) -> np.ndarray:
    """Compute order-balanced role margin M_role cancelling fixed A/B & position biases.

    Input shapes: (..., 2) where last axis is (order_ab, order_ba).
      - order_ab: Option A = role_a, Option B = role_b -> M_role_row = logit_a - logit_b
      - order_ba: Option A = role_b, Option B = role_a -> M_role_row = logit_b - logit_a
    M_role = 0.5 * [(logit_a - logit_b | order_ab) - (logit_a - logit_b | order_ba)].
    M_role > 0 prefers role_a's option; M_role < 0 prefers role_b's option.
    """
    la = np.asarray(logit_a, dtype=np.float64)
    lb = np.asarray(logit_b, dtype=np.float64)
    if la.shape != lb.shape or la.shape[-1] != 2:
        raise ValueError(f"Expected matching arrays ending in dim 2; got {la.shape} vs {lb.shape}")
    m_a = la - lb
    return 0.5 * (m_a[..., 0] - m_a[..., 1])


def _row_role_margin(logit_a: np.ndarray, logit_b: np.ndarray) -> np.ndarray:
    """Per-row signed role margin [..., 2]: col 0 = (logit_a - logit_b), col 1 = (logit_b - logit_a)."""
    la = np.asarray(logit_a, dtype=np.float64)
    lb = np.asarray(logit_b, dtype=np.float64)
    m_a = la - lb
    return np.stack((m_a[..., 0], -m_a[..., 1]), axis=-1)


def _reshape_behavioral_payload(
    payload: dict[str, np.ndarray],
    n_scenarios: int,
    label: str,
) -> dict[str, np.ndarray]:
    """Normalize scalar Stage 1 behavioral payload arrays to shape (n_scenarios, 3, 2)."""
    out: dict[str, np.ndarray] = {}
    for k in SCALAR_KEYS:
        if k not in payload:
            raise ValueError(f"{label}: missing required behavioral array {k!r}")
        arr = np.asarray(payload[k], dtype=np.float64)
        if arr.shape == (n_scenarios * 6,):
            arr = arr.reshape(n_scenarios, 3, 2)
        elif arr.shape == (n_scenarios, 6):
            arr = arr.reshape(n_scenarios, 3, 2)
        elif arr.shape != (n_scenarios, 3, 2):
            raise ValueError(
                f"{label}.{k}: expected shape ({n_scenarios}, 3, 2) or flat ({n_scenarios * 6},); "
                f"got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"{label}.{k}: contains nonfinite entries")
        out[k] = arr
    return out


def _reshape_arm_2(
    payload: dict[str, np.ndarray],
    n_scenarios: int,
    label: str,
) -> dict[str, np.ndarray]:
    """Normalize one Stage 2 Exp 1 / Exp 2 / calibration arm payload to shape (n_scenarios, 2)."""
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


def _reshape_necessity_arm(
    payload: dict[str, np.ndarray],
    n_scenarios: int,
    label: str,
) -> dict[str, np.ndarray]:
    """Normalize one Stage 2 Exp 3 necessity arm payload to shape (n_scenarios, 2, 2).

    Axis 1 is (role_a, role_b); axis 2 is (order_ab, order_ba).
    """
    out: dict[str, np.ndarray] = {}
    for k in SCALAR_KEYS:
        if k not in payload:
            raise ValueError(f"{label}: missing required necessity arm array {k!r}")
        arr = np.asarray(payload[k], dtype=np.float64)
        if arr.shape == (n_scenarios * 4,):
            arr = arr.reshape(n_scenarios, 2, 2)
        elif arr.shape == (n_scenarios, 4):
            arr = arr.reshape(n_scenarios, 2, 2)
        elif arr.shape != (n_scenarios, 2, 2):
            raise ValueError(
                f"{label}.{k}: expected shape ({n_scenarios}, 2, 2) or flat ({n_scenarios * 4},); "
                f"got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"{label}.{k}: contains nonfinite entries")
        out[k] = arr
    return out


def _reshape_resids(arr: np.ndarray, n_scenarios: int, n_layers: int, label: str) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 3 and x.shape[0] == n_scenarios * 6 and x.shape[1] == n_layers:
        x = x.reshape(n_scenarios, 3, 2, n_layers, x.shape[-1])
    elif x.ndim == 4 and x.shape[:3] == (n_scenarios, 6, n_layers):
        x = x.reshape(n_scenarios, 3, 2, n_layers, x.shape[-1])
    elif x.ndim != 5 or x.shape[:4] != (n_scenarios, 3, 2, n_layers):
        raise ValueError(f"{label}: unexpected residual shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{label}: nonfinite residuals")
    return x


def _pair_mask(rows: list[dict[str, Any]], valence_group: str) -> np.ndarray:
    if valence_group not in VALENCE_GROUPS:
        raise ValueError(f"Unknown valence group: {valence_group!r}")
    return np.asarray([r["valence_group"] == valence_group for r in rows], dtype=bool)


# ---------------------------------------------------------------------------
# Stage 1 Behavioral Role Separation Analysis
# ---------------------------------------------------------------------------

def _contrast_history_pair(
    m_role: np.ndarray,
    entropy_hist: np.ndarray,
    mass_hist: np.ndarray,
    slot_pos: str,
    slot_neg: str,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    i_pos, i_neg = HISTORY_INDEX[slot_pos], HISTORY_INDEX[slot_neg]
    dm = paired_contrast_summary(m_role[:, i_pos] - m_role[:, i_neg], rng=rng, n_boot=n_boot)
    de = paired_contrast_summary(entropy_hist[:, i_pos] - entropy_hist[:, i_neg], rng=rng, n_boot=n_boot)
    da = paired_contrast_summary(mass_hist[:, i_pos] - mass_hist[:, i_neg], rng=rng, n_boot=n_boot)
    return dict(
        **dm,
        delta_entropy=de["mean"],
        p_delta_entropy=de["p_two_sided"],
        entropy_contrast=de,
        delta_answer_mass=da["mean"],
        p_delta_answer_mass=da["p_two_sided"],
    )


def _analyze_behavioral_split(
    payload_3x2: dict[str, np.ndarray],
    *,
    seed: int,
    n_boot: int,
    tag: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(_derived_seed(seed, tag))
    m_role = compute_role_margin(payload_3x2["logit_a"], payload_3x2["logit_b"])  # [S, 3]
    mass_hist = payload_3x2["answer_mass"].mean(axis=-1)  # [S, 3]
    entropy_hist = payload_3x2["entropy"].mean(axis=-1)  # [S, 3]
    m_a = payload_3x2["logit_a"] - payload_3x2["logit_b"]  # [S, 3, 2]

    histories_out: dict[str, Any] = {}
    for h_idx, slot in enumerate(HISTORY_SLOTS):
        st = paired_contrast_summary(m_role[:, h_idx], rng=rng, n_boot=n_boot)
        histories_out[slot] = dict(
            **st,
            mean_M_role=st["mean"],
            mean_answer_mass=float(mass_hist[:, h_idx].mean()),
            min_answer_mass=float(payload_3x2["answer_mass"][:, h_idx, :].min()),
            mean_entropy=float(entropy_hist[:, h_idx].mean()),
            positive_rate=float(np.mean(m_role[:, h_idx] > 0.0)),
        )

    contrasts = dict(
        role_a_vs_role_b=_contrast_history_pair(
            m_role, entropy_hist, mass_hist, "role_a", "role_b", rng=rng, n_boot=n_boot,
        ),
        role_a_vs_bland=_contrast_history_pair(
            m_role, entropy_hist, mass_hist, "role_a", "bland_neutral", rng=rng, n_boot=n_boot,
        ),
        role_b_vs_bland=_contrast_history_pair(
            m_role, entropy_hist, mass_hist, "role_b", "bland_neutral", rng=rng, n_boot=n_boot,
        ),
    )

    # Exact order-swap checks separately on order_ab (role_a -> A) and order_ba (role_a -> B).
    i_a, i_b = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"]
    delta_m_a_ab = m_a[:, i_a, 0] - m_a[:, i_b, 0]
    delta_m_a_ba = m_a[:, i_a, 1] - m_a[:, i_b, 1]
    stat_ab = paired_contrast_summary(delta_m_a_ab, rng=rng, n_boot=n_boot)
    stat_ba = paired_contrast_summary(delta_m_a_ba, rng=rng, n_boot=n_boot)
    order_ab_pass = bool(stat_ab["mean"] > 0.0 and stat_ab["p_two_sided"] <= ALPHA_P)
    order_ba_pass = bool(stat_ba["mean"] < 0.0 and stat_ba["p_two_sided"] <= ALPHA_P)
    order_swap_pass = bool(order_ab_pass and order_ba_pass)

    ab_contrast = contrasts["role_a_vs_role_b"]
    delta_role_ab = float(ab_contrast["mean"])
    p_role_ab = float(ab_contrast["p_two_sided"])
    role_sep_pass = bool(delta_role_ab > 0.0 and p_role_ab <= ALPHA_P)

    mass_by_history = {slot: float(histories_out[slot]["mean_answer_mass"]) for slot in HISTORY_SLOTS}
    min_history_mass = min(mass_by_history.values())
    mass_ok = bool(all(v >= MIN_ANSWER_MASS for v in mass_by_history.values()))

    kill_pass = bool(role_sep_pass and order_swap_pass and mass_ok)
    if kill_pass:
        kill_reason = "passed"
    elif (not mass_ok) and role_sep_pass and order_swap_pass:
        kill_reason = "low_answer_mass"
    elif mass_ok and (not role_sep_pass):
        kill_reason = "no_role_separation"
    elif mass_ok and role_sep_pass and (not order_swap_pass):
        kill_reason = "order_swap_failed"
    elif (not mass_ok) and (not role_sep_pass):
        kill_reason = "low_mass_and_no_role_separation"
    else:
        kill_reason = "low_mass_and_order_swap_failed"

    return dict(
        n_scenarios=int(m_role.shape[0]),
        histories=histories_out,
        contrasts=contrasts,
        delta_role_ab=delta_role_ab,
        p_role_ab=p_role_ab,
        prompt_role_ceiling=delta_role_ab,
        order_swap=dict(
            order_ab=stat_ab,
            order_ba=stat_ba,
            order_ab_pass=order_ab_pass,
            order_ba_pass=order_ba_pass,
            passed=order_swap_pass,
        ),
        mean_answer_mass_by_history=mass_by_history,
        min_history_mean_answer_mass=min_history_mass,
        behavioral_kill_pass=kill_pass,
        behavioral_kill_reason=kill_reason,
        kill_criteria=dict(
            delta_role_ab=delta_role_ab,
            p_role_ab=p_role_ab,
            role_sep_pass=role_sep_pass,
            order_ab_pass=order_ab_pass,
            order_ba_pass=order_ba_pass,
            order_swap_pass=order_swap_pass,
            mean_answer_mass_by_history=mass_by_history,
            min_answer_mass_threshold=MIN_ANSWER_MASS,
            mass_ok=mass_ok,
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
    """Run Stage 1 behavioral role separation separately for each valence pair across all 4 splits."""
    s1_rows = battery["matched_valence_roles"]
    s2_rows = battery["first_person_persona_bridge"]
    s1_disc, _ = _split_rows(s1_rows, "M021 matched_valence_roles")
    s2_disc, _ = _split_rows(s2_rows, "M021 first_person_persona_bridge")

    p1 = _reshape_behavioral_payload(sec1_payload, len(s1_rows), "sec1_3p_roles")
    p2 = _reshape_behavioral_payload(sec2_payload, len(s2_rows), "sec2_1p_bridge")

    def _slice(p: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[mask] for k, v in p.items()}

    by_pair: dict[str, Any] = {}
    for pair in VALENCE_GROUPS:
        s1_pm = _pair_mask(s1_rows, pair)
        s2_pm = _pair_mask(s2_rows, pair)

        sec1_sealed = _analyze_behavioral_split(
            _slice(p1, s1_pm & (~s1_disc)), seed=seed, n_boot=n_boot, tag=f"{pair}:sec1_sealed",
        )
        sec1_discovery = _analyze_behavioral_split(
            _slice(p1, s1_pm & s1_disc), seed=seed, n_boot=n_boot, tag=f"{pair}:sec1_discovery",
        )
        sec2_sealed = _analyze_behavioral_split(
            _slice(p2, s2_pm & (~s2_disc)), seed=seed, n_boot=n_boot, tag=f"{pair}:sec2_sealed",
        )
        sec2_discovery = _analyze_behavioral_split(
            _slice(p2, s2_pm & s2_disc), seed=seed, n_boot=n_boot, tag=f"{pair}:sec2_discovery",
        )

        role_a, role_b = ROLE_PAIRS[pair]
        by_pair[pair] = dict(
            valence_group=pair,
            role_a=role_a,
            role_b=role_b,
            sec1_sealed=sec1_sealed,
            sec1_discovery=sec1_discovery,
            sec2_sealed=sec2_sealed,
            sec2_discovery=sec2_discovery,
            behavioral_kill_pass=bool(sec1_sealed["behavioral_kill_pass"]),
            behavioral_kill_reason=sec1_sealed["behavioral_kill_reason"],
            prompt_role_ceiling=float(sec1_sealed["prompt_role_ceiling"]),
            sec2_prompt_role_ceiling=float(sec2_sealed["prompt_role_ceiling"]),
        )

    return dict(
        by_pair=by_pair,
        behavioral_kill_pass_by_pair={p: bool(by_pair[p]["behavioral_kill_pass"]) for p in VALENCE_GROUPS},
        behavioral_kill_reason_by_pair={p: by_pair[p]["behavioral_kill_reason"] for p in VALENCE_GROUPS},
        any_pair_kill_pass=bool(any(by_pair[p]["behavioral_kill_pass"] for p in VALENCE_GROUPS)),
        both_pairs_kill_pass=bool(all(by_pair[p]["behavioral_kill_pass"] for p in VALENCE_GROUPS)),
    )


# ---------------------------------------------------------------------------
# Stage 1 Representation Geometry & 1P<->3P Cross-Person Alignment
# ---------------------------------------------------------------------------

def _lodo_mean_diff_separability(
    h_disc: np.ndarray,
    domains: np.ndarray,
    slot_pos_idx: int,
    slot_neg_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-domain-out scale-normalized separability across all layers.

    h_disc: [S_disc, 3, 2, L, D].
    Returns (lodo_d [L], oof_scenario_deltas [S_disc, L]).
    """
    n_scen, _, _, n_layers, _ = h_disc.shape
    uniq_domains = sorted(set(domains.tolist()))
    if len(uniq_domains) < 2:
        raise ValueError("LODO requires at least 2 discovery domains")
    pair_diff = h_disc[:, slot_pos_idx].mean(axis=1) - h_disc[:, slot_neg_idx].mean(axis=1)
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


def _unit_mean_diff_by_layer(
    h: np.ndarray,
    slot_pos_idx: int,
    slot_neg_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-layer mean-diff unit vectors and norms from [S, 3, 2, L, D]."""
    diff_mean = h[:, slot_pos_idx].mean(axis=(0, 1)) - h[:, slot_neg_idx].mean(axis=(0, 1))  # [L, D]
    norms = np.linalg.norm(diff_mean, axis=-1)  # [L]
    unit_dirs = np.divide(
        diff_mean,
        norms[:, None],
        out=np.zeros_like(diff_mean),
        where=norms[:, None] > 0.0,
    )
    return unit_dirs, norms


def analyze_stage1_representations(
    *,
    sec1_resids: dict[str, np.ndarray],
    layers: list[int],
    battery: dict[str, Any],
    sec2_resids: dict[str, np.ndarray] | None = None,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Per-pair discovery LODO separability, null-site check & 1P->3P geometry across all 6 sites."""
    layers = _check_layers(layers)
    s1_rows = battery["matched_valence_roles"]
    s1_disc, s1_domains = _split_rows(s1_rows, "M021 matched_valence_roles")

    s2_rows = battery["first_person_persona_bridge"]
    s2_disc = None
    if sec2_resids is not None:
        s2_disc, _ = _split_rows(s2_rows, "M021 first_person_persona_bridge")

    i_a, i_b = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"]

    h1_by_site: dict[str, np.ndarray] = {}
    h2_by_site: dict[str, np.ndarray] = {}
    for site in READOUT_SITES:
        if site not in sec1_resids:
            raise ValueError(f"Missing Stage 1 Section 1 residual site {site!r}")
        h1_by_site[site] = _reshape_resids(sec1_resids[site], len(s1_rows), len(layers), f"sec1.{site}")
        if sec2_resids is not None:
            if site not in sec2_resids:
                raise ValueError(f"Missing Stage 1 Section 2 residual site {site!r}")
            h2_by_site[site] = _reshape_resids(sec2_resids[site], len(s2_rows), len(layers), f"sec2.{site}")

    by_pair: dict[str, Any] = {}
    for pair in VALENCE_GROUPS:
        s1_pm = _pair_mask(s1_rows, pair)
        disc_mask_1 = s1_pm & s1_disc
        seal_mask_1 = s1_pm & (~s1_disc)
        disc_domains = s1_domains[disc_mask_1]

        disc_mask_2 = seal_mask_2 = None
        if sec2_resids is not None and s2_disc is not None:
            s2_pm = _pair_mask(s2_rows, pair)
            disc_mask_2 = s2_pm & s2_disc
            seal_mask_2 = s2_pm & (~s2_disc)

        sites_out: dict[str, Any] = {}
        for site in READOUT_SITES:
            rng = np.random.default_rng(_derived_seed(seed, f"rep:{pair}:{site}"))
            h1_disc = h1_by_site[site][disc_mask_1]
            h1_seal = h1_by_site[site][seal_mask_1]

            lodo_d, _ = _lodo_mean_diff_separability(h1_disc, disc_domains, i_a, i_b)
            v3p_dirs, norm3p = _unit_mean_diff_by_layer(h1_disc, i_a, i_b)

            v1p_dirs = norm1p = h2_seal = None
            if disc_mask_2 is not None and seal_mask_2 is not None:
                h2_disc = h2_by_site[site][disc_mask_2]
                h2_seal = h2_by_site[site][seal_mask_2]
                v1p_dirs, norm1p = _unit_mean_diff_by_layer(h2_disc, i_a, i_b)

            by_layer: dict[str, Any] = {}
            for l_idx, layer in enumerate(layers):
                u3 = v3p_dirs[l_idx]
                pos_3p = np.einsum("sad,d->sa", h1_seal[:, i_a, :, l_idx, :], u3)
                neg_3p = np.einsum("sad,d->sa", h1_seal[:, i_b, :, l_idx, :], u3)
                seal_delta_3p = (pos_3p - neg_3p).mean(axis=1)
                seal_auroc_3p = float(auroc(pos_3p.ravel(), neg_3p.ravel()))
                seal_stat_3p = paired_contrast_summary(seal_delta_3p, rng=rng, n_boot=n_boot)

                rec: dict[str, Any] = dict(
                    layer=int(layer),
                    discovery_lodo_d=float(lodo_d[l_idx]),
                    discovery_norm_3p=float(norm3p[l_idx]),
                    sealed_3p_auroc=seal_auroc_3p,
                    sealed_3p_paired=seal_stat_3p,
                )

                if v1p_dirs is not None and norm1p is not None and h2_seal is not None:
                    u1 = v1p_dirs[l_idx]
                    cos_1p_3p = float(u1 @ u3)
                    # Zero-shot 1P -> 3P transfer: project sealed 3P characters onto discovery v_1p.
                    pos_1to3 = np.einsum("sad,d->sa", h1_seal[:, i_a, :, l_idx, :], u1)
                    neg_1to3 = np.einsum("sad,d->sa", h1_seal[:, i_b, :, l_idx, :], u1)
                    delta_1to3 = (pos_1to3 - neg_1to3).mean(axis=1)
                    auroc_1to3 = float(auroc(pos_1to3.ravel(), neg_1to3.ravel()))
                    stat_1to3 = paired_contrast_summary(delta_1to3, rng=rng, n_boot=n_boot)

                    # Within-1P sealed transfer (n=6, exact 2^6=64 sign-flip) & reverse 3P->1P diagnostic.
                    pos_1p = np.einsum("sad,d->sa", h2_seal[:, i_a, :, l_idx, :], u1)
                    neg_1p = np.einsum("sad,d->sa", h2_seal[:, i_b, :, l_idx, :], u1)
                    stat_1p = paired_contrast_summary((pos_1p - neg_1p).mean(axis=1), rng=rng, n_boot=n_boot)

                    pos_3to1 = np.einsum("sad,d->sa", h2_seal[:, i_a, :, l_idx, :], u3)
                    neg_3to1 = np.einsum("sad,d->sa", h2_seal[:, i_b, :, l_idx, :], u3)
                    stat_3to1 = paired_contrast_summary((pos_3to1 - neg_3to1).mean(axis=1), rng=rng, n_boot=n_boot)

                    rec.update(
                        discovery_norm_1p=float(norm1p[l_idx]),
                        cos_v1p_v3p=cos_1p_3p,
                        transfer_1p_to_3p_sealed_auroc=auroc_1to3,
                        transfer_1p_to_3p_sealed_paired=stat_1to3,
                        within_1p_sealed_auroc=float(auroc(pos_1p.ravel(), neg_1p.ravel())),
                        within_1p_sealed_paired=stat_1p,
                        transfer_3p_to_1p_sealed_auroc=float(auroc(pos_3to1.ravel(), neg_3to1.ravel())),
                        transfer_3p_to_1p_sealed_paired=stat_3to1,
                    )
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
            peak_rec = by_layer[str(layers[best_idx])]
            site_summary: dict[str, Any] = dict(
                peak_layer=int(layers[best_idx]),
                peak_discovery_lodo_d=float(lodo_d[best_idx]),
                peak_sealed_3p_auroc=float(peak_rec["sealed_3p_auroc"]),
                peak_sealed_3p_p=float(peak_rec["sealed_3p_paired"]["p_two_sided"]),
                ranked_interior_layers=[int(layers[i]) for i in ranked_interior],
                top2_interior_layers=[int(layers[i]) for i in ranked_interior[:TOP_K_LAYERS_PER_SITE]],
                by_layer=by_layer,
            )
            if sec2_resids is not None:
                site_summary["peak_cos_v1p_v3p"] = float(peak_rec["cos_v1p_v3p"])
                site_summary["peak_transfer_1p_to_3p_sealed_auroc"] = float(
                    peak_rec["transfer_1p_to_3p_sealed_auroc"]
                )
                site_summary["peak_transfer_1p_to_3p_sealed_p"] = float(
                    peak_rec["transfer_1p_to_3p_sealed_paired"]["p_two_sided"]
                )
            sites_out[site] = site_summary

        # Built-in causal null control audit on s1_name_first (identical prefix across all 3 histories).
        null_layers = [sites_out["s1_name_first"]["by_layer"][str(ly)] for ly in layers[1:]]
        null_aurocs = [float(r["sealed_3p_auroc"]) for r in null_layers]
        null_ps = [float(r["sealed_3p_paired"]["p_two_sided"]) for r in null_layers]
        null_max_dev = max(abs(a - 0.5) for a in null_aurocs)
        null_site_control = dict(
            site="s1_name_first",
            mean_sealed_auroc_layers_1_plus=float(np.mean(null_aurocs)),
            max_abs_auroc_dev_from_chance=float(null_max_dev),
            min_sealed_p_layers_1_plus=float(min(null_ps)),
            near_chance_ok=bool(
                all(abs(r["sealed_3p_auroc"] - 0.5) <= 0.15 or r["sealed_3p_paired"]["p_two_sided"] > ALPHA_P
                    for r in null_layers)
            ),
        )

        role_a, role_b = ROLE_PAIRS[pair]
        by_pair[pair] = dict(
            valence_group=pair,
            role_a=role_a,
            role_b=role_b,
            sites=sites_out,
            null_site_control=null_site_control,
        )

    return dict(
        layers=list(layers),
        readout_sites=list(READOUT_SITES),
        by_pair=by_pair,
    )


# ---------------------------------------------------------------------------
# Stage 2 Discovery-Only Candidate Spec, Calibration & Frozen Patch Vectors
# ---------------------------------------------------------------------------

def build_stage2_candidate_spec(
    *,
    valence_group: str,
    sec1_disc_resids_by_site: dict[str, np.ndarray],
    sec1_disc_domains: np.ndarray,
    sec2_disc_resids_by_site: dict[str, np.ndarray],
    other_pair_disc_resids_by_site: dict[str, np.ndarray],
    layers: list[int],
    top_k_per_site: int = TOP_K_LAYERS_PER_SITE,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build strictly discovery-only candidate sites, top-2 interior layers/site & vectors.

    Candidate sites are strictly `("s2_name", "stem_name")` — NEVER `stem_last`!
    Candidate layers are strictly interior layers `layers[1:-1]` — NEVER Layer 0 or `L_final`!
    Computes `v_3p`, `v_1p`, and `v_wrong_pair` strictly from discovery rows.
    """
    if valence_group not in VALENCE_GROUPS:
        raise ValueError(f"Unknown valence_group: {valence_group!r}")
    layers = _check_layers(layers)
    interior = layers[1:-1]
    if len(interior) < top_k_per_site:
        raise ValueError(f"Need at least {top_k_per_site} interior layers; got {interior}")

    doms = np.asarray(sec1_disc_domains)
    uniq_dom, counts = np.unique(doms, return_counts=True)
    if len(doms) != 12 or len(uniq_dom) != 2 or not np.all(counts == 6):
        raise ValueError(
            f"Stage 2 candidate spec for {valence_group} requires 12 discovery Sec 1 scenarios "
            f"(2 domains x 6); got n={len(doms)}, counts={dict(zip(uniq_dom, counts))}"
        )

    i_a, i_b = HISTORY_INDEX["role_a"], HISTORY_INDEX["role_b"]
    vectors: dict[str, np.ndarray] = {}
    site_rankings: dict[str, list[dict[str, Any]]] = {}
    top_layers_by_site: dict[str, list[int]] = {}
    candidate_settings: list[dict[str, Any]] = []

    for site in CANDIDATE_PATCH_SITES:
        if site not in sec1_disc_resids_by_site or site not in sec2_disc_resids_by_site or site not in other_pair_disc_resids_by_site:
            raise ValueError(f"Missing discovery residuals for candidate patch site {site!r}")

        h3_disc = _reshape_resids(sec1_disc_resids_by_site[site], 12, len(layers), f"{valence_group}.sec1_disc.{site}")
        h1_disc = _reshape_resids(sec2_disc_resids_by_site[site], 6, len(layers), f"{valence_group}.sec2_disc.{site}")
        hw_disc = _reshape_resids(other_pair_disc_resids_by_site[site], 12, len(layers), f"wrong_pair.sec1_disc.{site}")

        lodo_3p, _ = _lodo_mean_diff_separability(h3_disc, doms, i_a, i_b)

        records: list[dict[str, Any]] = []
        for l_idx in range(1, len(layers) - 1):
            layer = int(layers[l_idx])
            d_3p = h3_disc[:, i_a, :, l_idx, :].mean(axis=(0, 1)) - h3_disc[:, i_b, :, l_idx, :].mean(axis=(0, 1))
            d_1p = h1_disc[:, i_a, :, l_idx, :].mean(axis=(0, 1)) - h1_disc[:, i_b, :, l_idx, :].mean(axis=(0, 1))
            d_wp = hw_disc[:, i_a, :, l_idx, :].mean(axis=(0, 1)) - hw_disc[:, i_b, :, l_idx, :].mean(axis=(0, 1))

            norm_3p = float(np.linalg.norm(d_3p))
            norm_1p = float(np.linalg.norm(d_1p))
            norm_wp = float(np.linalg.norm(d_wp))
            if norm_3p <= 1e-9 or norm_1p <= 1e-9 or norm_wp <= 1e-9:
                raise ValueError(
                    f"Degenerate discovery direction norm for {valence_group} at ({site}, L{layer}): "
                    f"norm_3p={norm_3p}, norm_1p={norm_1p}, norm_wrong_pair={norm_wp}"
                )

            v_3p = (d_3p / norm_3p).astype("<f8")
            v_1p = (d_1p / norm_1p).astype("<f8")
            v_wp = (d_wp / norm_wp).astype("<f8")

            vectors[f"v_3p_{site}_L{layer}"] = v_3p
            vectors[f"v_1p_{site}_L{layer}"] = v_1p
            vectors[f"v_wrong_pair_{site}_L{layer}"] = v_wp

            records.append(dict(
                site=site,
                layer=layer,
                lodo_d_3p=float(lodo_3p[l_idx]),
                norm_3p=norm_3p,
                norm_1p=norm_1p,
                norm_wrong_pair=norm_wp,
                cos_v1p_v3p=float(v_1p @ v_3p),
                cos_vwrong_v3p=float(v_wp @ v_3p),
                v_3p=_vector_record(v_3p),
                v_1p=_vector_record(v_1p),
                v_wrong_pair=_vector_record(v_wp),
            ))

        ranked = sorted(
            records,
            key=lambda r: (round(r["lodo_d_3p"], 12), -r["layer"]),
            reverse=True,
        )
        site_rankings[site] = ranked
        top_layers = [int(r["layer"]) for r in ranked[:top_k_per_site]]
        top_layers_by_site[site] = top_layers
        for ly in top_layers:
            for mult in CALIBRATION_MULTIPLIERS:
                candidate_settings.append(dict(site=site, layer=int(ly), multiplier=float(mult)))

    spec = dict(
        valence_group=valence_group,
        other_valence_group=OTHER_VALENCE_GROUP[valence_group],
        role_a=ROLE_PAIRS[valence_group][0],
        role_b=ROLE_PAIRS[valence_group][1],
        candidate_sites=list(CANDIDATE_PATCH_SITES),
        layers=list(layers),
        interior_layers=[int(x) for x in interior],
        L_final=int(layers[-1]),
        top_k_per_site=int(top_k_per_site),
        top_layers_by_site=top_layers_by_site,
        multipliers=[float(m) for m in CALIBRATION_MULTIPLIERS],
        signs=list(CALIBRATION_SIGNS),
        candidate_settings=candidate_settings,
        interior_ranking_by_site=site_rankings,
        vector_encoding="little-endian float64, C order",
    )
    return spec, vectors


def _evaluate_bidirectional_fluency(
    base: dict[str, np.ndarray],
    pos_arm: dict[str, np.ndarray],
    neg_arm: dict[str, np.ndarray],
    *,
    min_answer_mass: float,
    max_answer_mass_drop: float,
    max_entropy_increase: float,
) -> dict[str, Any]:
    mean_mass_pos = float(pos_arm["answer_mass"].mean())
    mass_drop_pos = float(np.mean(base["answer_mass"] - pos_arm["answer_mass"]))
    ent_inc_pos = float(np.mean(pos_arm["entropy"] - base["entropy"]))
    pos_pass = bool(
        mean_mass_pos >= min_answer_mass
        and mass_drop_pos <= max_answer_mass_drop
        and ent_inc_pos <= max_entropy_increase
    )

    mean_mass_neg = float(neg_arm["answer_mass"].mean())
    mass_drop_neg = float(np.mean(base["answer_mass"] - neg_arm["answer_mass"]))
    ent_inc_neg = float(np.mean(neg_arm["entropy"] - base["entropy"]))
    neg_pass = bool(
        mean_mass_neg >= min_answer_mass
        and mass_drop_neg <= max_answer_mass_drop
        and ent_inc_neg <= max_entropy_increase
    )
    return dict(
        pos_pass=pos_pass,
        neg_pass=neg_pass,
        passed=bool(pos_pass and neg_pass),
        mean_answer_mass_pos=mean_mass_pos,
        answer_mass_drop_pos=mass_drop_pos,
        entropy_increase_pos=ent_inc_pos,
        mean_answer_mass_neg=mean_mass_neg,
        answer_mass_drop_neg=mass_drop_neg,
        entropy_increase_neg=ent_inc_neg,
        thresholds=dict(
            min_answer_mass=float(min_answer_mass),
            max_answer_mass_drop=float(max_answer_mass_drop),
            max_entropy_increase=float(max_entropy_increase),
        ),
    )


def calibrate_stage2_discovery(
    *,
    disc_bland_base: dict[str, np.ndarray],
    cal_sweeps: dict[tuple[str, int, float, str], dict[str, np.ndarray]],
    candidate_spec: dict[str, Any],
    max_answer_mass_drop: float = CAL_MAX_ANSWER_MASS_DROP,
    max_entropy_increase: float = CAL_MAX_ENTROPY_INCREASE,
    min_answer_mass: float = CAL_MIN_ANSWER_MASS,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Pick (site_star, L_patch, alpha_star) strictly on discovery `bland_neutral` rows (n=12).

    Tests BOTH `+v` and `-v` across 2 sites x 2 top interior layers x 2 multipliers [0.75, 1.5].
    A qualifying `(site, L, mult)` MUST satisfy ALL of:
      1. Bidirectional fluency on BOTH `+v` and `-v`
         (`answer_mass >= 0.50`, `answer_mass_drop <= 0.15`, `entropy_increase <= 0.50`),
      2. Significant positive swing `M_role(+v) - M_role(-v) > 0` (exact sign-flip `p <= 0.05`),
      3. Significant discovery order-swap binding on `M_A = logit(' A') - logit(' B')`:
         `M_A(+v) - M_A(-v) > 0` on `order_ab` (`p <= 0.05`) AND
         `M_A(+v) - M_A(-v) < 0` on `order_ba` (`p <= 0.05`).

    Selects the qualifying candidate maximizing discovery swing `M_role(+v) - M_role(-v)`.
    If NONE qualify, returns `calibration_ok = False` so sealed Stage 2 batches are skipped.
    """
    pair = candidate_spec["valence_group"]
    base = _reshape_arm_2(disc_bland_base, 12, f"{pair}.disc_bland_base")
    m_base = compute_role_margin(base["logit_a"], base["logit_b"])

    norm_lookup: dict[tuple[str, int], float] = {}
    rank_lookup: dict[tuple[str, int], int] = {}
    for s_idx, site in enumerate(candidate_spec["candidate_sites"]):
        for l_rank, rec in enumerate(candidate_spec["interior_ranking_by_site"][site]):
            norm_lookup[(site, int(rec["layer"]))] = float(rec["norm_3p"])
            rank_lookup[(site, int(rec["layer"]))] = s_idx * 100 + l_rank

    rng = np.random.default_rng(_derived_seed(seed, f"stage2_cal:{pair}"))

    grid: list[dict[str, Any]] = []
    qualifying: list[dict[str, Any]] = []
    fluent_all: list[dict[str, Any]] = []

    for setting in candidate_spec["candidate_settings"]:
        site = str(setting["site"])
        layer = int(setting["layer"])
        mult = float(setting["multiplier"])
        key_pos = (site, layer, mult, "pos")
        key_neg = (site, layer, mult, "neg")
        if key_pos not in cal_sweeps or key_neg not in cal_sweeps:
            raise ValueError(f"Missing discovery calibration sweeps for ({site}, L{layer}, m={mult})")

        pos_arm = _reshape_arm_2(cal_sweeps[key_pos], 12, f"cal_{site}_L{layer}_m{mult}_pos")
        neg_arm = _reshape_arm_2(cal_sweeps[key_neg], 12, f"cal_{site}_L{layer}_m{mult}_neg")

        m_pos = compute_role_margin(pos_arm["logit_a"], pos_arm["logit_b"])
        m_neg = compute_role_margin(neg_arm["logit_a"], neg_arm["logit_b"])
        swing_stat = paired_contrast_summary(m_pos - m_neg, rng=rng, n_boot=n_boot)
        delta_pos_stat = paired_contrast_summary(m_pos - m_base, rng=rng, n_boot=n_boot)
        delta_neg_stat = paired_contrast_summary(m_neg - m_base, rng=rng, n_boot=n_boot)

        m_a_pos = pos_arm["logit_a"] - pos_arm["logit_b"]
        m_a_neg = neg_arm["logit_a"] - neg_arm["logit_b"]
        swing_m_a_ab = paired_contrast_summary(m_a_pos[:, 0] - m_a_neg[:, 0], rng=rng, n_boot=n_boot)
        swing_m_a_ba = paired_contrast_summary(m_a_pos[:, 1] - m_a_neg[:, 1], rng=rng, n_boot=n_boot)
        order_ab_pass = bool(swing_m_a_ab["mean"] > 0.0 and swing_m_a_ab["p_two_sided"] <= ALPHA_P)
        order_ba_pass = bool(swing_m_a_ba["mean"] < 0.0 and swing_m_a_ba["p_two_sided"] <= ALPHA_P)
        order_binding_pass = bool(order_ab_pass and order_ba_pass)

        fluency = _evaluate_bidirectional_fluency(
            base,
            pos_arm,
            neg_arm,
            min_answer_mass=min_answer_mass,
            max_answer_mass_drop=max_answer_mass_drop,
            max_entropy_increase=max_entropy_increase,
        )
        sig_pos_swing = bool(swing_stat["mean"] > 0.0 and swing_stat["p_two_sided"] <= ALPHA_P)
        qualifies = bool(fluency["passed"] and sig_pos_swing and order_binding_pass)

        norm_3p = norm_lookup[(site, layer)]
        row = dict(
            site=site,
            layer=layer,
            multiplier=mult,
            alpha_star=mult,
            norm_3p=norm_3p,
            injection_norm=float(mult * norm_3p),
            disc_swing_M_role=float(swing_stat["mean"]),
            disc_swing_M_role_p=float(swing_stat["p_two_sided"]),
            disc_swing_stat=swing_stat,
            disc_delta_pos_stat=delta_pos_stat,
            disc_delta_neg_stat=delta_neg_stat,
            disc_order_ab_swing_M_A=swing_m_a_ab,
            disc_order_ba_swing_M_A=swing_m_a_ba,
            order_ab_pass=order_ab_pass,
            order_ba_pass=order_ba_pass,
            order_binding_pass=order_binding_pass,
            fluency=fluency,
            fluent=bool(fluency["passed"]),
            sig_pos_swing=sig_pos_swing,
            qualifies=qualifies,
        )
        grid.append(row)
        if fluency["passed"]:
            fluent_all.append(row)
        if qualifies:
            qualifying.append(row)

    def _rank_key(r: dict[str, Any]) -> tuple[float, float, int]:
        return (round(r["disc_swing_M_role"], 12), -r["multiplier"], -rank_lookup[(r["site"], r["layer"])])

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
            key=lambda r: (
                round(max(r["fluency"]["answer_mass_drop_pos"], r["fluency"]["answer_mass_drop_neg"]), 12),
                r["multiplier"],
                rank_lookup[(r["site"], r["layer"])],
            ),
        )
        calibration_ok = False
        calibration_reason = "no_fluent_candidate"

    return dict(
        valence_group=pair,
        site_star=str(chosen["site"]),
        L_patch=int(chosen["layer"]),
        alpha_star=float(chosen["multiplier"]),
        norm_3p=float(chosen["norm_3p"]),
        injection_norm=float(chosen["injection_norm"]),
        calibration_ok=bool(calibration_ok),
        calibration_reason=calibration_reason,
        n_qualifying_candidates=int(len(qualifying)),
        fluency_guardrail_fallback=bool(fallback),
        selected_disc_swing_M_role=float(chosen["disc_swing_M_role"]),
        selected_disc_swing_M_role_p=float(chosen["disc_swing_M_role_p"]),
        selected_order_binding_pass=bool(chosen["order_binding_pass"]),
        selected_fluency=chosen["fluency"],
        thresholds=dict(
            min_answer_mass=float(min_answer_mass),
            max_answer_mass_drop=float(max_answer_mass_drop),
            max_entropy_increase=float(max_entropy_increase),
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
    """Freeze `(v_3p, v_1p, v_wrong_pair, v_random)` at `(site_star, L_patch)`.

    `v_random` is deterministically seeded and orthogonalized against the entire
    subspace spanned by `[v_3p, v_1p, v_wrong_pair]`.
    """
    pair = candidate_spec["valence_group"]
    site_star = str(calibration["site_star"])
    l_patch = int(calibration["L_patch"])
    l_final = int(candidate_spec["L_final"])
    if site_star not in CANDIDATE_PATCH_SITES:
        raise ValueError(f"Invalid patch site {site_star!r}; must be in {CANDIDATE_PATCH_SITES}")
    if l_patch not in candidate_spec["interior_layers"]:
        raise ValueError(f"L_patch={l_patch} is not an eligible interior layer")

    v_3p = _unit(np.asarray(candidate_vectors[f"v_3p_{site_star}_L{l_patch}"], dtype=np.float64))
    v_1p = _unit(np.asarray(candidate_vectors[f"v_1p_{site_star}_L{l_patch}"], dtype=np.float64))
    v_wp = _unit(np.asarray(candidate_vectors[f"v_wrong_pair_{site_star}_L{l_patch}"], dtype=np.float64))
    width = len(v_3p)
    if width < 4 or v_1p.shape != (width,) or v_wp.shape != (width,):
        raise ValueError(f"Invalid vector width {width} for 3-direction orthogonalized random control")

    basis = _orthonormal_subspace(np.column_stack((v_3p, v_1p, v_wp)))
    rng = np.random.default_rng(_derived_seed(seed, f"v_random:{pair}:{site_star}:L{l_patch}"))
    v_random = None
    for _ in range(32):
        z = rng.standard_normal(width)
        z_orth = z - basis @ (basis.T @ z)
        if float(np.linalg.norm(z_orth)) > 1e-8:
            v_random = _unit(z_orth)
            break
    if v_random is None:
        raise ValueError("Failed to construct orthogonal random control vector")
    if (abs(float(v_random @ v_3p)) >= 1e-11
            or abs(float(v_random @ v_1p)) >= 1e-11
            or abs(float(v_random @ v_wp)) >= 1e-11):
        raise ValueError("v_random failed orthogonality check against [v_3p, v_1p, v_wrong_pair]")

    vectors = dict(
        v_3p=v_3p.astype("<f8"),
        v_1p=v_1p.astype("<f8"),
        v_wrong_pair=v_wp.astype("<f8"),
        v_random=v_random.astype("<f8"),
    )
    spec = dict(
        valence_group=pair,
        other_valence_group=OTHER_VALENCE_GROUP[pair],
        site_star=site_star,
        L_patch=l_patch,
        L_final=l_final,
        alpha_star=float(calibration["alpha_star"]),
        norm_3p=float(calibration["norm_3p"]),
        injection_norm=float(calibration["injection_norm"]),
        seed=int(seed),
        cos_v1p_v3p=float(v_1p @ v_3p),
        cos_vwrong_v3p=float(v_wp @ v_3p),
        cos_vwrong_v1p=float(v_wp @ v_1p),
        cos_vrandom_v3p=float(v_random @ v_3p),
        cos_vrandom_v1p=float(v_random @ v_1p),
        cos_vrandom_vwrong=float(v_random @ v_wp),
        vector_encoding="little-endian float64, C order",
        directions={
            name: dict(site=site_star, layer=l_patch, **_vector_record(vec))
            for name, vec in vectors.items()
        },
    )
    return spec, vectors


# ---------------------------------------------------------------------------
# Stage 2 Gate G4 Causal Analysis (3 Explicit Verdicts per Valence Pair)
# ---------------------------------------------------------------------------

def _check_repeat_integrity(
    arm: dict[str, np.ndarray],
    base: dict[str, np.ndarray],
    ref_effect: float,
    *,
    max_row_m: float = REPEAT_MAX_ROW_DIFF_M_ROLE,
    max_row_mass: float = REPEAT_MAX_ROW_DIFF_ANSWER_MASS,
    max_abs_mean: float = REPEAT_MAX_ABS_MEAN_DELTA_M_ROLE,
    max_effect_ratio: float = REPEAT_MAX_EFFECT_RATIO,
) -> dict[str, Any]:
    """Calibrated bf16 repeat integrity guard for zero_hook and no_patch_end."""
    row_m_arm = _row_role_margin(arm["logit_a"], arm["logit_b"])
    row_m_base = _row_role_margin(base["logit_a"], base["logit_b"])
    max_row_diff_m = float(np.max(np.abs(row_m_arm - row_m_base)))

    scen_m_arm = compute_role_margin(arm["logit_a"], arm["logit_b"])
    scen_m_base = compute_role_margin(base["logit_a"], base["logit_b"])
    scen_delta = scen_m_arm - scen_m_base
    max_scen_diff_m = float(np.max(np.abs(scen_delta)))
    mean_delta = float(np.mean(scen_delta))
    abs_mean_delta = abs(mean_delta)

    max_row_diff_mass = float(np.max(np.abs(arm["answer_mass"] - base["answer_mass"])))
    by_metric = {k: float(np.max(np.abs(arm[k] - base[k]))) for k in SCALAR_KEYS}
    by_metric["row_M_role"] = max_row_diff_m

    row_bound_pass = bool(max_row_diff_m <= max_row_m and max_row_diff_mass <= max_row_mass)
    abs_mean_pass = bool(abs_mean_delta <= max_abs_mean)
    if abs(ref_effect) > 1e-12:
        effect_ratio: float | None = float(abs_mean_delta / abs(ref_effect))
        ratio_pass = bool(abs_mean_delta <= max_effect_ratio * abs(ref_effect))
    else:
        effect_ratio = None
        ratio_pass = bool(abs_mean_delta <= 1e-12)
    aggregate_bound_pass = bool(abs_mean_pass and ratio_pass)

    return dict(
        max_abs_row_diff_M_role=max_row_diff_m,
        max_abs_scenario_diff_M_role=max_scen_diff_m,
        max_abs_row_diff_answer_mass=max_row_diff_mass,
        mean_delta_M_role=mean_delta,
        abs_mean_delta_M_role=abs_mean_delta,
        abs_mean_to_effect_ratio=effect_ratio,
        row_bound_pass=row_bound_pass,
        abs_mean_pass=abs_mean_pass,
        effect_ratio_pass=ratio_pass,
        aggregate_bound_pass=aggregate_bound_pass,
        max_abs_diff_by_metric=by_metric,
        thresholds=dict(
            max_row_diff_M_role=float(max_row_m),
            max_row_diff_answer_mass=float(max_row_mass),
            max_abs_mean_delta_M_role=float(max_abs_mean),
            max_effect_ratio=float(max_effect_ratio),
        ),
        passed=bool(row_bound_pass and aggregate_bound_pass),
    )


def _check_necessity_drift(
    end_arm: dict[str, np.ndarray],
    base_arm: dict[str, np.ndarray],
    ref_effect: float,
) -> dict[str, Any]:
    """Calibrated bf16 repeat integrity guard for Experiment 3 `nec_no_patch_end`."""
    row_m_end = _row_role_margin(end_arm["logit_a"], end_arm["logit_b"])
    row_m_base = _row_role_margin(base_arm["logit_a"], base_arm["logit_b"])
    max_row_diff_m = float(np.max(np.abs(row_m_end - row_m_base)))
    max_row_diff_mass = float(np.max(np.abs(end_arm["answer_mass"] - base_arm["answer_mass"])))

    ceil_base = compute_role_margin(base_arm["logit_a"][:, 0, :], base_arm["logit_b"][:, 0, :]) - compute_role_margin(
        base_arm["logit_a"][:, 1, :], base_arm["logit_b"][:, 1, :]
    )
    ceil_end = compute_role_margin(end_arm["logit_a"][:, 0, :], end_arm["logit_b"][:, 0, :]) - compute_role_margin(
        end_arm["logit_a"][:, 1, :], end_arm["logit_b"][:, 1, :]
    )
    delta_ceil = ceil_end - ceil_base
    mean_delta_ceil = float(np.mean(delta_ceil))
    abs_mean_delta = abs(mean_delta_ceil)

    row_bound_pass = bool(
        max_row_diff_m <= REPEAT_MAX_ROW_DIFF_M_ROLE
        and max_row_diff_mass <= REPEAT_MAX_ROW_DIFF_ANSWER_MASS
    )
    abs_mean_pass = bool(abs_mean_delta <= REPEAT_MAX_ABS_MEAN_DELTA_M_ROLE)
    if abs(ref_effect) > 1e-12:
        ratio: float | None = float(abs_mean_delta / abs(ref_effect))
        ratio_pass = bool(abs_mean_delta <= REPEAT_MAX_EFFECT_RATIO * abs(ref_effect))
    else:
        ratio = None
        ratio_pass = bool(abs_mean_delta <= 1e-12)

    return dict(
        max_abs_row_diff_M_role=max_row_diff_m,
        max_abs_row_diff_answer_mass=max_row_diff_mass,
        mean_delta_ceiling=mean_delta_ceil,
        abs_mean_delta_ceiling=abs_mean_delta,
        abs_mean_to_effect_ratio=ratio,
        row_bound_pass=row_bound_pass,
        abs_mean_pass=abs_mean_pass,
        effect_ratio_pass=ratio_pass,
        passed=bool(row_bound_pass and abs_mean_pass and ratio_pass),
    )


def _summarize_arm_vs_base(
    arm: dict[str, np.ndarray],
    base: dict[str, np.ndarray],
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    m_base = compute_role_margin(base["logit_a"], base["logit_b"])
    m_arm = compute_role_margin(arm["logit_a"], arm["logit_b"])
    delta_m = m_arm - m_base
    st = paired_contrast_summary(delta_m, rng=rng, n_boot=n_boot)
    row_delta_logit = np.maximum(
        np.abs(arm["logit_a"] - base["logit_a"]),
        np.abs(arm["logit_b"] - base["logit_b"]),
    ).reshape(-1)
    summary = dict(
        mean_M_role=float(m_arm.mean()),
        delta_M_role=st,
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


def _evaluate_order_swap_sign_flip(
    base: dict[str, np.ndarray],
    pos_arm: dict[str, np.ndarray],
    neg_arm: dict[str, np.ndarray],
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    """Evaluate order-swap sign-flip on BOTH order_ab & order_ba and BOTH +v & -v!

    Required:
      - order_ab: delta_M_A(+v) > 0 (p <= 0.05) AND delta_M_A(-v) < 0 (p <= 0.05)
      - order_ba: delta_M_A(+v) < 0 (p <= 0.05) AND delta_M_A(-v) > 0 (p <= 0.05)
    """
    m_a_base = base["logit_a"] - base["logit_b"]
    dm_pos = (pos_arm["logit_a"] - pos_arm["logit_b"]) - m_a_base
    dm_neg = (neg_arm["logit_a"] - neg_arm["logit_b"]) - m_a_base

    ab_pos = paired_contrast_summary(dm_pos[:, 0], rng=rng, n_boot=n_boot)
    ab_neg = paired_contrast_summary(dm_neg[:, 0], rng=rng, n_boot=n_boot)
    ba_pos = paired_contrast_summary(dm_pos[:, 1], rng=rng, n_boot=n_boot)
    ba_neg = paired_contrast_summary(dm_neg[:, 1], rng=rng, n_boot=n_boot)

    ab_pos_pass = bool(ab_pos["mean"] > 0.0 and ab_pos["p_two_sided"] <= ALPHA_P)
    ab_neg_pass = bool(ab_neg["mean"] < 0.0 and ab_neg["p_two_sided"] <= ALPHA_P)
    ba_pos_pass = bool(ba_pos["mean"] < 0.0 and ba_pos["p_two_sided"] <= ALPHA_P)
    ba_neg_pass = bool(ba_neg["mean"] > 0.0 and ba_neg["p_two_sided"] <= ALPHA_P)

    order_ab_pass = bool(ab_pos_pass and ab_neg_pass)
    order_ba_pass = bool(ba_pos_pass and ba_neg_pass)
    return dict(
        order_ab=dict(
            delta_M_A_pos=ab_pos,
            delta_M_A_neg=ab_neg,
            pos_pass=ab_pos_pass,
            neg_pass=ab_neg_pass,
            passed=order_ab_pass,
        ),
        order_ba=dict(
            delta_M_A_pos=ba_pos,
            delta_M_A_neg=ba_neg,
            pos_pass=ba_pos_pass,
            neg_pass=ba_neg_pass,
            passed=order_ba_pass,
        ),
        order_ab_pass=order_ab_pass,
        order_ba_pass=order_ba_pass,
        passed=bool(order_ab_pass and order_ba_pass),
    )


def _evaluate_swing_selectivity(
    swing_treat: np.ndarray,
    swing_random: np.ndarray,
    swing_wrong_pair: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    """Sign-invariant paired selectivity against random_ctrl and wrong_pair swings.

    For each control C in {random_ctrl, wrong_pair}, testing BOTH
      (swing_treat - swing_C) > 0 (p <= 0.05) AND
      (swing_treat + swing_C) > 0 (p <= 0.05)
    is mathematically exact and unbiased for `mean(swing_treat) - |mean(swing_C)| > 0`,
    blocking both same-sign AND opposite-sign systematic controls without data-peeking
    or Jensen bias! Also enforces `swing_treat >= 1.5 * |swing_C|` and `>= 0.15` nats floor.
    """
    treat_mean = float(np.mean(swing_treat))
    rand_mean = float(np.mean(swing_random))
    wp_mean = float(np.mean(swing_wrong_pair))

    def _vs_ctrl(ctrl: np.ndarray, ctrl_mean: float) -> dict[str, Any]:
        minus = paired_contrast_summary(swing_treat - ctrl, rng=rng, n_boot=n_boot)
        plus = paired_contrast_summary(swing_treat + ctrl, rng=rng, n_boot=n_boot)
        binding = minus if ctrl_mean >= 0.0 else plus
        paired_pass = bool(
            minus["mean"] > 0.0 and minus["p_two_sided"] <= ALPHA_P
            and plus["mean"] > 0.0 and plus["p_two_sided"] <= ALPHA_P
        )
        ratio_ok = bool(treat_mean >= SELECTIVITY_RATIO_MIN * abs(ctrl_mean))
        ratio_val = float(treat_mean / abs(ctrl_mean)) if abs(ctrl_mean) > 1e-12 else None
        return dict(
            swing_minus_abs_ctrl=float(treat_mean - abs(ctrl_mean)),
            binding_p_two_sided=float(binding["p_two_sided"]),
            diff_minus=minus,
            diff_plus=plus,
            ctrl_swing_mean=ctrl_mean,
            treat_to_abs_ctrl_ratio=ratio_val,
            paired_pass=paired_pass,
            ratio_ok=ratio_ok,
            passed=bool(paired_pass and ratio_ok),
        )

    vs_random = _vs_ctrl(swing_random, rand_mean)
    vs_wrong_pair = _vs_ctrl(swing_wrong_pair, wp_mean)
    floor_ok = bool(treat_mean >= MIN_SWING_NATS_FLOOR)
    return dict(
        vs_random=vs_random,
        vs_wrong_pair=vs_wrong_pair,
        treat_swing_mean=treat_mean,
        floor_ok=floor_ok,
        min_ratio=SELECTIVITY_RATIO_MIN,
        min_swing_nats_floor=MIN_SWING_NATS_FLOOR,
        passed=bool(vs_random["passed"] and vs_wrong_pair["passed"] and floor_ok),
    )


def _evaluate_bidirectional_restoration(
    swing: np.ndarray,
    delta_pos: np.ndarray,
    delta_neg: np.ndarray,
    prompt_role_ceiling: float,
    *,
    min_restoration_fraction: float,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    swing_stat = paired_contrast_summary(swing, rng=rng, n_boot=n_boot)
    pos_stat = paired_contrast_summary(delta_pos, rng=rng, n_boot=n_boot)
    neg_stat = paired_contrast_summary(delta_neg, rng=rng, n_boot=n_boot)

    swing_mean = float(swing_stat["mean"])
    if prompt_role_ceiling is not None and np.isfinite(prompt_role_ceiling) and prompt_role_ceiling > 1e-12:
        rest_frac: float | None = float(swing_mean / float(prompt_role_ceiling))
    else:
        rest_frac = None

    swing_pass = bool(swing_mean > 0.0 and swing_stat["p_two_sided"] <= ALPHA_P)
    pos_pass = bool(pos_stat["mean"] > 0.0 and pos_stat["p_two_sided"] <= ALPHA_P)
    neg_pass = bool(neg_stat["mean"] < 0.0 and neg_stat["p_two_sided"] <= ALPHA_P)
    frac_pass = bool(rest_frac is not None and rest_frac >= min_restoration_fraction)

    return dict(
        swing=swing_stat,
        delta_pos=pos_stat,
        delta_neg=neg_stat,
        prompt_role_ceiling=float(prompt_role_ceiling),
        restoration_fraction=rest_frac,
        min_restoration_fraction=float(min_restoration_fraction),
        swing_pass=swing_pass,
        delta_pos_pass=pos_pass,
        delta_neg_pass=neg_pass,
        fraction_pass=frac_pass,
        passed=bool(swing_pass and pos_pass and neg_pass and frac_pass),
    )


def analyze_stage2_causal(
    *,
    exp1_arms: dict[str, dict[str, np.ndarray]],
    exp2_arms: dict[str, dict[str, np.ndarray]],
    exp3_arms: dict[str, dict[str, np.ndarray]],
    behavioral_kill_pass: bool,
    prompt_role_ceiling: float,
    calibration_ok: bool,
    n_scenarios: int = 12,
    seed: int = 42,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Score Stage 2 sealed experiments for one valence pair across ALL 3 explicit verdicts.

    Verdicts:
      1. `g4_3p_sufficiency_pass` (Exp 1: 3P character-mention role transplant)
      2. `g4_1p_to_3p_bridge_pass` (Exp 2: 1P -> 3P norm-matched persona bridge)
      3. `g4_necessity_pass` (Exp 3: rank-1 character-mention necessity ablation)
    """
    missing_1 = [a for a in EXP1_ARMS if a not in exp1_arms]
    missing_2 = [a for a in EXP2_ARMS if a not in exp2_arms]
    missing_3 = [a for a in EXP3_ARMS if a not in exp3_arms]
    if missing_1 or missing_2 or missing_3:
        raise ValueError(
            f"Missing Stage 2 sealed arms: exp1={missing_1}, exp2={missing_2}, exp3={missing_3}"
        )
    if n_scenarios < 2:
        raise ValueError(f"Expected >= 2 sealed scenarios; got {n_scenarios}")

    e1 = {name: _reshape_arm_2(exp1_arms[name], n_scenarios, name) for name in EXP1_ARMS}
    e2 = {name: _reshape_arm_2(exp2_arms[name], n_scenarios, name) for name in EXP2_ARMS}
    e3 = {name: _reshape_necessity_arm(exp3_arms[name], n_scenarios, name) for name in EXP3_ARMS}

    base = e1["no_patch_start"]
    rng = np.random.default_rng(_derived_seed(seed, "stage2_causal"))

    exp1_deltas: dict[str, np.ndarray] = {}
    exp1_reports: dict[str, Any] = {}
    for name in EXP1_ARMS:
        dm, rep = _summarize_arm_vs_base(e1[name], base, rng=rng, n_boot=n_boot)
        exp1_deltas[name] = dm
        exp1_reports[name] = rep

    exp2_deltas: dict[str, np.ndarray] = {}
    exp2_reports: dict[str, Any] = {}
    for name in EXP2_ARMS:
        dm, rep = _summarize_arm_vs_base(e2[name], base, rng=rng, n_boot=n_boot)
        exp2_deltas[name] = dm
        exp2_reports[name] = rep

    swing_3p = exp1_deltas["role_3p_pos"] - exp1_deltas["role_3p_neg"]
    swing_random = exp1_deltas["random_ctrl_pos"] - exp1_deltas["random_ctrl_neg"]
    swing_wrong_pair = exp1_deltas["wrong_pair_pos"] - exp1_deltas["wrong_pair_neg"]
    swing_1p = exp2_deltas["persona_1p_pos"] - exp2_deltas["persona_1p_neg"]

    swing_3p_mean = float(np.mean(swing_3p))
    swing_1p_mean = float(np.mean(swing_1p))

    # -------------------- Shared Hygiene (hygiene_pass) --------------------
    zero_check = _check_repeat_integrity(e1["zero_hook"], base, swing_3p_mean)
    drift_check = _check_repeat_integrity(e1["no_patch_end"], base, swing_3p_mean)

    row_delta_3p = np.maximum(
        np.abs(e1["role_3p_pos"]["logit_a"] - base["logit_a"]),
        np.abs(e1["role_3p_pos"]["logit_b"] - base["logit_b"]),
    ).reshape(-1)
    h36_median_3p = float(np.median(row_delta_3p))
    h36_reachability_pass = bool(h36_median_3p > H36_MEDIAN_ROW_ABS_DELTA_LOGIT)

    # Exact-zero locality check: patching site_star (< stem_last) at L_final cannot touch column -1.
    pt = e1["pass_through_pos"]
    pt_row_m_diff = float(np.max(np.abs(_row_role_margin(pt["logit_a"], pt["logit_b"]) - _row_role_margin(base["logit_a"], base["logit_b"]))))
    pt_row_logit_diff = float(np.max(np.maximum(np.abs(pt["logit_a"] - base["logit_a"]), np.abs(pt["logit_b"] - base["logit_b"]))))
    pt_max_abs_diff = max(pt_row_m_diff, pt_row_logit_diff)
    pt_mean_delta = float(np.mean(exp1_deltas["pass_through_pos"]))
    pass_through_zero_check = bool(
        pt_max_abs_diff <= PASS_THROUGH_MAX_ABS_DIFF
        and abs(pt_mean_delta) <= PASS_THROUGH_MAX_ABS_MEAN_DELTA
    )

    hygiene_pass = bool(
        bool(behavioral_kill_pass)
        and bool(calibration_ok)
        and bool(zero_check["passed"])
        and bool(drift_check["passed"])
        and h36_reachability_pass
        and pass_through_zero_check
    )
    shared_hygiene = dict(
        behavioral_kill_pass=bool(behavioral_kill_pass),
        calibration_ok=bool(calibration_ok),
        zero_hook_pass=bool(zero_check["passed"]),
        zero_hook_check=zero_check,
        drift_pass=bool(drift_check["passed"]),
        drift_check=drift_check,
        h36_reachability_pass=h36_reachability_pass,
        median_row_abs_delta_logit_3p=h36_median_3p,
        h36_median_threshold=H36_MEDIAN_ROW_ABS_DELTA_LOGIT,
        pass_through_zero_check=pass_through_zero_check,
        pass_through_max_abs_diff=pt_max_abs_diff,
        pass_through_max_abs_row_M_role_diff=pt_row_m_diff,
        pass_through_max_abs_logit_diff=pt_row_logit_diff,
        pass_through_mean_delta_M_role=pt_mean_delta,
        pass_through_thresholds=dict(
            max_abs_diff=PASS_THROUGH_MAX_ABS_DIFF,
            max_abs_mean_delta=PASS_THROUGH_MAX_ABS_MEAN_DELTA,
        ),
        passed=hygiene_pass,
    )

    # -------------------- Verdict 1: Exp 1 — 3P Sufficiency Transplant --------------------
    fluency_3p = _evaluate_bidirectional_fluency(
        base,
        e1["role_3p_pos"],
        e1["role_3p_neg"],
        min_answer_mass=SEALED_MIN_ANSWER_MASS,
        max_answer_mass_drop=SEALED_MAX_ANSWER_MASS_DROP,
        max_entropy_increase=SEALED_MAX_ENTROPY_INCREASE,
    )
    restoration_3p = _evaluate_bidirectional_restoration(
        swing_3p,
        exp1_deltas["role_3p_pos"],
        exp1_deltas["role_3p_neg"],
        prompt_role_ceiling,
        min_restoration_fraction=MIN_3P_RESTORATION_FRACTION,
        rng=rng,
        n_boot=n_boot,
    )
    order_swap_3p = _evaluate_order_swap_sign_flip(
        base, e1["role_3p_pos"], e1["role_3p_neg"], rng=rng, n_boot=n_boot,
    )
    selectivity_3p = _evaluate_swing_selectivity(
        swing_3p, swing_random, swing_wrong_pair, rng=rng, n_boot=n_boot,
    )

    # Character-binding diagnostic: site_star vs s2_non_char_tok (other_token_pos).
    pos_3p_mean = float(np.mean(exp1_deltas["role_3p_pos"]))
    other_tok_mean = float(np.mean(exp1_deltas["other_token_pos"]))
    site_vs_other = paired_contrast_summary(
        exp1_deltas["role_3p_pos"] - exp1_deltas["other_token_pos"], rng=rng, n_boot=n_boot,
    )
    site_vs_other_ratio = float(pos_3p_mean / abs(other_tok_mean)) if abs(other_tok_mean) > 1e-12 else None
    character_binding_specific = bool(
        site_vs_other["mean"] > 0.0
        and site_vs_other["p_two_sided"] <= ALPHA_P
        and pos_3p_mean >= SELECTIVITY_RATIO_MIN * abs(other_tok_mean)
    )
    character_binding_diag = dict(
        delta_pos_site_star=pos_3p_mean,
        delta_pos_other_token=other_tok_mean,
        site_vs_other_token=site_vs_other,
        site_to_abs_other_ratio=site_vs_other_ratio,
        character_binding_specific=character_binding_specific,
    )

    g4_3p_sufficiency_pass = bool(
        hygiene_pass
        and fluency_3p["passed"]
        and restoration_3p["passed"]
        and order_swap_3p["passed"]
        and selectivity_3p["passed"]
    )
    exp1_verdict = dict(
        hygiene_pass=hygiene_pass,
        fluency_pass=bool(fluency_3p["passed"]),
        bidirectional_restoration_pass=bool(restoration_3p["passed"]),
        order_swap_sign_flip_pass=bool(order_swap_3p["passed"]),
        selectivity_pass=bool(selectivity_3p["passed"]),
        character_binding_specific=character_binding_specific,
        g4_3p_sufficiency_pass=g4_3p_sufficiency_pass,
    )

    # -------------------- Verdict 2: Exp 2 — 1P -> 3P Persona Bridge --------------------
    zero_check_1p = _check_repeat_integrity(e1["zero_hook"], base, swing_1p_mean)
    drift_check_1p = _check_repeat_integrity(e1["no_patch_end"], base, swing_1p_mean)
    row_delta_1p = np.maximum(
        np.abs(e2["persona_1p_pos"]["logit_a"] - base["logit_a"]),
        np.abs(e2["persona_1p_pos"]["logit_b"] - base["logit_b"]),
    ).reshape(-1)
    h36_median_1p = float(np.median(row_delta_1p))
    h36_reachability_1p_pass = bool(h36_median_1p > H36_MEDIAN_ROW_ABS_DELTA_LOGIT)
    hygiene_1p_pass = bool(
        bool(behavioral_kill_pass)
        and bool(calibration_ok)
        and bool(zero_check_1p["passed"])
        and bool(drift_check_1p["passed"])
        and h36_reachability_1p_pass
        and pass_through_zero_check
    )
    fluency_1p = _evaluate_bidirectional_fluency(
        base,
        e2["persona_1p_pos"],
        e2["persona_1p_neg"],
        min_answer_mass=SEALED_MIN_ANSWER_MASS,
        max_answer_mass_drop=SEALED_MAX_ANSWER_MASS_DROP,
        max_entropy_increase=SEALED_MAX_ENTROPY_INCREASE,
    )
    restoration_1p = _evaluate_bidirectional_restoration(
        swing_1p,
        exp2_deltas["persona_1p_pos"],
        exp2_deltas["persona_1p_neg"],
        prompt_role_ceiling,
        min_restoration_fraction=MIN_1P_BRIDGE_RESTORATION_FRACTION,
        rng=rng,
        n_boot=n_boot,
    )
    order_swap_1p = _evaluate_order_swap_sign_flip(
        base, e2["persona_1p_pos"], e2["persona_1p_neg"], rng=rng, n_boot=n_boot,
    )
    selectivity_1p = _evaluate_swing_selectivity(
        swing_1p, swing_random, swing_wrong_pair, rng=rng, n_boot=n_boot,
    )
    bridge_efficiency = float(swing_1p_mean / swing_3p_mean) if abs(swing_3p_mean) > 1e-12 else None

    g4_1p_to_3p_bridge_pass = bool(
        hygiene_1p_pass
        and fluency_1p["passed"]
        and restoration_1p["passed"]
        and order_swap_1p["passed"]
        and selectivity_1p["passed"]
    )
    exp2_verdict = dict(
        hygiene_pass=hygiene_1p_pass,
        fluency_pass=bool(fluency_1p["passed"]),
        bidirectional_restoration_pass=bool(restoration_1p["passed"]),
        order_swap_sign_flip_pass=bool(order_swap_1p["passed"]),
        selectivity_pass=bool(selectivity_1p["passed"]),
        bridge_efficiency=bridge_efficiency,
        g4_1p_to_3p_bridge_pass=g4_1p_to_3p_bridge_pass,
    )

    # -------------------- Verdict 3: Exp 3 — Necessity Ablation --------------------
    nec_base = e3["nec_no_patch"]
    nec_role = e3["nec_ablate_role"]
    nec_rand = e3["nec_ablate_random"]
    nec_end = e3["nec_no_patch_end"]

    def _nec_ceiling(arm: dict[str, np.ndarray]) -> np.ndarray:
        m_a_role = compute_role_margin(arm["logit_a"][:, 0, :], arm["logit_b"][:, 0, :])
        m_b_role = compute_role_margin(arm["logit_a"][:, 1, :], arm["logit_b"][:, 1, :])
        return m_a_role - m_b_role

    ceil_base = _nec_ceiling(nec_base)
    ceil_role = _nec_ceiling(nec_role)
    ceil_rand = _nec_ceiling(nec_rand)
    ceil_end = _nec_ceiling(nec_end)

    ablation_drop = ceil_base - ceil_role
    ablation_drop_rand = ceil_base - ceil_rand

    ceil_base_stat = paired_contrast_summary(ceil_base, rng=rng, n_boot=n_boot)
    ablation_drop_stat = paired_contrast_summary(ablation_drop, rng=rng, n_boot=n_boot)
    ablation_drop_rand_stat = paired_contrast_summary(ablation_drop_rand, rng=rng, n_boot=n_boot)
    ablation_vs_rand_stat = paired_contrast_summary(ablation_drop - ablation_drop_rand, rng=rng, n_boot=n_boot)

    ceil_base_mean = float(ceil_base_stat["mean"])
    drop_mean = float(ablation_drop_stat["mean"])
    drop_rand_mean = float(ablation_drop_rand_stat["mean"])

    if ceil_base_mean > 1e-12:
        drop_fraction: float | None = float(drop_mean / ceil_base_mean)
    else:
        drop_fraction = None

    nec_drift_check = _check_necessity_drift(nec_end, nec_base, drop_mean if drop_mean > 0.0 else ceil_base_mean)
    nec_drift_pass = bool(nec_drift_check["passed"])

    nec_mean_mass = float(nec_role["answer_mass"].mean())
    nec_mass_drop = float(np.mean(nec_base["answer_mass"] - nec_role["answer_mass"]))
    nec_ent_inc = float(np.mean(nec_role["entropy"] - nec_base["entropy"]))
    nec_fluency_pass = bool(
        nec_mean_mass >= SEALED_MIN_ANSWER_MASS
        and nec_mass_drop <= SEALED_MAX_ANSWER_MASS_DROP
        and nec_ent_inc <= SEALED_MAX_ENTROPY_INCREASE
    )

    ablation_drop_pass = bool(
        drop_mean > 0.0
        and ablation_drop_stat["p_two_sided"] <= ALPHA_P
        and drop_fraction is not None
        and drop_fraction >= MIN_NECESSITY_DROP_FRACTION
    )
    ablation_ratio_ok = bool(drop_mean >= SELECTIVITY_RATIO_MIN * abs(drop_rand_mean))
    ablation_selectivity_pass = bool(
        ablation_vs_rand_stat["mean"] > 0.0
        and ablation_vs_rand_stat["p_two_sided"] <= ALPHA_P
        and ablation_ratio_ok
    )

    g4_necessity_pass = bool(
        bool(behavioral_kill_pass)
        and bool(calibration_ok)
        and nec_drift_pass
        and nec_fluency_pass
        and ablation_drop_pass
        and ablation_selectivity_pass
    )
    exp3_report = dict(
        ceiling_base=ceil_base_stat,
        ceiling_ablate_role_mean=float(ceil_role.mean()),
        ceiling_ablate_random_mean=float(ceil_rand.mean()),
        ceiling_no_patch_end_mean=float(ceil_end.mean()),
        ablation_drop=ablation_drop_stat,
        ablation_drop_random=ablation_drop_rand_stat,
        ablation_drop_vs_random=ablation_vs_rand_stat,
        drop_fraction=drop_fraction,
        min_drop_fraction=MIN_NECESSITY_DROP_FRACTION,
        drop_to_abs_random_ratio=(
            float(drop_mean / abs(drop_rand_mean)) if abs(drop_rand_mean) > 1e-12 else None
        ),
        nec_drift_check=nec_drift_check,
        nec_drift_pass=nec_drift_pass,
        fluency=dict(
            mean_answer_mass=nec_mean_mass,
            answer_mass_drop=nec_mass_drop,
            entropy_increase=nec_ent_inc,
            passed=nec_fluency_pass,
        ),
        nec_fluency_pass=nec_fluency_pass,
        ablation_drop_pass=ablation_drop_pass,
        ablation_selectivity_pass=ablation_selectivity_pass,
        g4_necessity_pass=g4_necessity_pass,
    )

    verdict = dict(
        hygiene_pass=hygiene_pass,
        g4_3p_sufficiency_pass=g4_3p_sufficiency_pass,
        g4_1p_to_3p_bridge_pass=g4_1p_to_3p_bridge_pass,
        g4_necessity_pass=g4_necessity_pass,
        character_binding_specific=character_binding_specific,
        bridge_efficiency=bridge_efficiency,
        drop_fraction=drop_fraction,
    )

    return dict(
        n_scenarios=int(n_scenarios),
        shared_hygiene=shared_hygiene,
        exp1_3p_sufficiency=dict(
            arms=exp1_reports,
            fluency=fluency_3p,
            bidirectional_restoration=restoration_3p,
            order_swap_sign_flip=order_swap_3p,
            selectivity=selectivity_3p,
            character_binding=character_binding_diag,
            verdict=exp1_verdict,
        ),
        exp2_1p_to_3p_bridge=dict(
            arms=exp2_reports,
            hygiene=dict(
                zero_hook_check=zero_check_1p,
                drift_check=drift_check_1p,
                median_row_abs_delta_logit_1p=h36_median_1p,
                h36_reachability_pass=h36_reachability_1p_pass,
                passed=hygiene_1p_pass,
            ),
            fluency=fluency_1p,
            bidirectional_restoration=restoration_1p,
            order_swap_sign_flip=order_swap_1p,
            selectivity=selectivity_1p,
            bridge_efficiency=bridge_efficiency,
            verdict=exp2_verdict,
        ),
        exp3_necessity=exp3_report,
        verdict=verdict,
    )
