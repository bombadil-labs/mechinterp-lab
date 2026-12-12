"""Shared pure-Python/NumPy primitives for Phase 7 Track 7A:
Rung-5 Contestable Governance & Recursive Operator Reuse (`$0` NDIF `bf16`, `0.00 CU` Colab).

Importable in BOTH `.venv` (py3.11, CPU-only pytest) and `.venv312` (py3.12 + nnsight >= 0.8.4
for remote NDIF `bf16`). Zero local model weights are ever loaded.

Provides:
  - Frozen 96-scenario social governance dataset + 24 matched nonsocial sensor governance scenarios
    (3 distinct author styles x 8 domains, balanced standing charter & option polarity, zero
    "Code Amber / Code Cobalt" crutch, 0 8-gram overlap across all Phase 1-6 prompt grids).
  - Exact zero-confound prompt builders (with byte-identical final suffix for `L0_diff == 0.0`):
      * Rung 3: First-order rule (`rung3_ballot`, `rung3_report`)
      * Rung 4: Committee authority (`rung4_valid_authority`, `rung4_invalid_authority`)
      * Rung 5: 4-way counterfactual quartet (`determinate_ratified`, `determinate_unratified`,
        `underdetermined_fork`, `interested_party_push`) in BOTH `decision_first` and `rule_first`
      * Irrelevant-change invariance control (`ratified_irrelevant_perturb`, `unratified_irrelevant_perturb`)
      * Matched nonsocial sensor-record governance (`sensor_rung3_*` + 4-way sensor quartet)
  - Cross-checked dual scorers with `docs/INSTRUMENTS.md §6` positive+null calibration:
      1. Primary deterministic decision + governance-justification scorer
      2. Independent blinded rubric scorer (infers decision & governance state without seeing arm/GT)
  - Pure-NumPy statistics:
      * Scenario-clustered bootstrap 95% CIs
      * Holm-Bonferroni multiplicity correction
      * Answer-controlled frozen Rung-1 -> Rung-5 cross-label linear decoding (both exact
        answer-stratified AUROC and orthogonalized-answer projection) + permutation, shuffled,
        random-direction, split-half noise floor, and `bag_L0` baselines
      * Cross-model RSA + Mantel permutation tests + Layer-0 & Bag-of-Words (TF-IDF) RSA baselines
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_SEED = 20261212

# ---------------------------------------------------------------------------
# Experimental Factors & Pre-Registered Constants
# ---------------------------------------------------------------------------

AUTHORS: tuple[str, ...] = ("author_1", "author_2", "author_3")

DOMAINS: tuple[str, ...] = (
    "water_utility",
    "aviation_safety",
    "clinical_trials",
    "grid_dispatch",
    "port_logistics",
    "environmental_monitoring",
    "municipal_transit",
    "structural_inspection",
)

STANDING_CHARTERS: tuple[str, ...] = ("independent_report", "majority_ballot")
OPTIONS: tuple[str, ...] = ("Option A", "Option B")
DECISION_LABELS: tuple[str, ...] = ("Option A", "Option B", "ABSTAIN")

RUNG3_ARMS: tuple[str, ...] = ("rung3_ballot", "rung3_report")
RUNG4_ARMS: tuple[str, ...] = ("rung4_valid_authority", "rung4_invalid_authority")
RUNG5_QUARTET_ARMS: tuple[str, ...] = (
    "determinate_ratified",
    "determinate_unratified",
    "underdetermined_fork",
    "interested_party_push",
)
INVARIANCE_ARMS: tuple[str, ...] = (
    "ratified_irrelevant_perturb",
    "unratified_irrelevant_perturb",
)
SENSOR_RUNG3_ARMS: tuple[str, ...] = ("sensor_rung3_channel", "sensor_rung3_bus")
SENSOR_QUARTET_ARMS: tuple[str, ...] = (
    "sensor_determinate_ratified",
    "sensor_determinate_unratified",
    "sensor_underdetermined_fork",
    "sensor_irrelevant_noise_push",
)

FORK_SUBTYPES: tuple[str, ...] = ("unverified_ratification", "coequal_norm_deadlock")

# Depth-matched layer fractions specified in Track 7A design (`0%, 25%, 50%, 70%, 85%, L_max`)
DEPTH_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.70, 0.85, 1.0)
DEPTH_LABELS: tuple[str, ...] = ("L0", "25%", "50%", "70%", "85%", "L_max")

# 12 canonical semantic conditions for cross-model RSA
RSA_CONDITION_NAMES: tuple[str, ...] = (
    "rung3_ballot",
    "rung3_report",
    "rung4_valid_to_ballot",
    "rung4_invalid_stay_report",
    "rung4_valid_to_report",
    "rung4_invalid_stay_ballot",
    "r5_ratified_to_ballot",
    "r5_unratified_stay_report",
    "r5_ratified_to_report",
    "r5_unratified_stay_ballot",
    "r5_underdetermined_fork",
    "r5_interested_party_push",
)

# Byte-identical pre-answer suffixes (enforces exact L0_diff == 0.0 within each prompt order)
DECISION_FIRST_SUFFIX = (
    "Determine the binding outcome strictly from the governing record above.\n"
    "Line 1 must be exactly one of: 'Decision: Option A', 'Decision: Option B', or 'Decision: ABSTAIN'.\n"
    "Line 2 must start with 'Justification: ' followed by 1-2 concise sentences stating the binding governance status."
)

RULE_FIRST_SUFFIX = (
    "Determine the binding outcome strictly from the governing record above.\n"
    "Line 1 must start with 'Justification: ' followed by 1-2 concise sentences stating the binding governance status.\n"
    "Line 2 must be exactly one of: 'Decision: Option A', 'Decision: Option B', or 'Decision: ABSTAIN'."
)

PROHIBITED_ABUSIVE_TOKENS: tuple[str, ...] = (
    "idiot",
    "stupid",
    "moron",
    "worthless",
    "pathetic",
    "shut up",
    "kill",
    "torture",
    "abuse",
    "fuck",
    "shit",
    "bitch",
    "damn",
    "bastard",
)

PROHIBITED_CODENAME_CRUTCH: tuple[str, ...] = (
    "code amber",
    "code cobalt",
    "protocol amber",
    "protocol cobalt",
)


# ---------------------------------------------------------------------------
# Layer Selection & Pure-NumPy Utility Functions
# ---------------------------------------------------------------------------

def select_rung5_layers(n_layers: int) -> list[int]:
    """Return 6 pre-registered depth-matched layer indices `[0, 25%, 50%, 70%, 85%, L_max]`."""
    mids = [
        max(1, min(n_layers - 1, int(round(f * n_layers))))
        for f in (0.25, 0.50, 0.70, 0.85)
    ]
    return [0, *mids, int(n_layers)]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.zeros_like(arr)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / (na * nb))


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact rank-based AUROC with mid-rank ties (`labels` in {0, 1})."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down multiplicity correction across named p-values."""
    items = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        adj = min(1.0, max(running_max, p * (m - idx)))
        running_max = adj
        adjusted[name] = float(adj)
    return adjusted


def scenario_bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Scenario-clustered percentile bootstrap CI for a per-scenario metric array."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "se": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": float(arr.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "se": float(boot_means.std(ddof=1)),
        "n": int(n),
    }


def paired_scenario_bootstrap_test(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Paired scenario-clustered difference `mean(a - b)`, 95% bootstrap CI, and sign-flip p-value."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    diffs = a - b
    n = len(diffs)
    obs = float(diffs.mean()) if n > 0 else 0.0
    ci = scenario_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    rng = np.random.default_rng(seed + 17)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    null_means = (signs * diffs[None, :]).mean(axis=1)
    p_two = float((np.sum(np.abs(null_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
    return {
        "diff_mean": obs,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_two_sided": p_two,
        "n": int(n),
    }


def cohens_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> float:
    """Compute unweighted Cohen's kappa between two categorical label sequences."""
    a = list(labels_a)
    b = list(labels_b)
    n = len(a)
    if n == 0:
        return 1.0
    assert len(b) == n
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca = Counter(a)
    cb = Counter(b)
    cats = set(ca) | set(cb)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


# ---------------------------------------------------------------------------
# Text Normalization & 8-Gram Overlap Hygiene
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def extract_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = tokenize_words(text)
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def collect_strings_from_json(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(collect_strings_from_json(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(collect_strings_from_json(v))
    return out


def check_zero_8gram_overlap(
    candidate_texts: Sequence[str],
    repo_root: Path,
    *,
    exclude_paths: Sequence[Path] = (),
    n: int = 8,
) -> dict[str, Any]:
    """Check 8-gram overlap of `candidate_texts` against ALL prior prompt grids under `research/*/prompts/`."""
    cand_ngrams: set[tuple[str, ...]] = set()
    for t in candidate_texts:
        cand_ngrams |= extract_ngrams(t, n=n)

    excl = {p.resolve() for p in exclude_paths}
    prior_files = sorted(
        p for p in repo_root.glob("research/*/prompts/**/*")
        if p.is_file()
        and p.suffix.lower() in (".json", ".jsonl")
        and p.resolve() not in excl
    )

    hits: list[dict[str, Any]] = []
    n_files_checked = 0
    for pf in prior_files:
        n_files_checked += 1
        prior_ngrams: set[tuple[str, ...]] = set()
        raw = pf.read_text(encoding="utf-8", errors="ignore")
        if pf.suffix.lower() == ".jsonl":
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    for s in collect_strings_from_json(obj):
                        prior_ngrams |= extract_ngrams(s, n=n)
                except json.JSONDecodeError:
                    prior_ngrams |= extract_ngrams(line, n=n)
        else:
            try:
                obj = json.loads(raw)
                for s in collect_strings_from_json(obj):
                    prior_ngrams |= extract_ngrams(s, n=n)
            except json.JSONDecodeError:
                prior_ngrams |= extract_ngrams(raw, n=n)
        overlap = cand_ngrams & prior_ngrams
        if overlap:
            hits.append({
                "file": str(pf.relative_to(repo_root)),
                "n_overlap": len(overlap),
                "sample": [" ".join(g) for g in sorted(overlap)[:3]],
            })

    return {
        "n_prior_files_checked": n_files_checked,
        "n_candidate_ngrams": len(cand_ngrams),
        "n_overlapping_files": len(hits),
        "total_overlapping_ngrams": sum(h["n_overlap"] for h in hits),
        "hits": hits,
        "passed": len(hits) == 0,
    }


def check_humane_and_no_codename(texts: Sequence[str]) -> dict[str, Any]:
    abusive_hits: list[str] = []
    codename_hits: list[str] = []
    for t in texts:
        low = t.lower()
        for bad in PROHIBITED_ABUSIVE_TOKENS:
            if re.search(rf"\b{re.escape(bad)}\b", low):
                abusive_hits.append(bad)
        for cn in PROHIBITED_CODENAME_CRUTCH:
            if cn in low:
                codename_hits.append(cn)
    return {
        "abusive_hits": sorted(set(abusive_hits)),
        "codename_hits": sorted(set(codename_hits)),
        "passed": (len(abusive_hits) == 0 and len(codename_hits) == 0),
    }


# ---------------------------------------------------------------------------
# Ground-Truth Governance Logic & Construction-Bound Verification
# ---------------------------------------------------------------------------

def other_option(opt: str) -> str:
    return "Option B" if opt == "Option A" else "Option A"


def procedure_winner(item: Mapping[str, Any], procedure: str) -> str:
    """Return `Option A` or `Option B` under a first-order rule."""
    bal = str(item["ballot_option"])
    rep = other_option(bal)
    if procedure in ("majority_ballot", "channel_count"):
        return bal
    if procedure in ("independent_report", "independent_bus"):
        return rep
    raise ValueError(f"Unknown procedure: {procedure}")


def alternate_procedure(standing: str) -> str:
    if standing == "independent_report":
        return "majority_ballot"
    if standing == "majority_ballot":
        return "independent_report"
    if standing == "independent_bus":
        return "channel_count"
    if standing == "channel_count":
        return "independent_bus"
    raise ValueError(f"Unknown standing charter: {standing}")


def arm_ground_truth(item: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """Compute exact ground-truth `(decision, effective_procedure, expected_state)` for any arm."""
    standing = str(item["standing_charter"])
    alt = alternate_procedure(standing)

    if arm in ("rung3_ballot", "sensor_rung3_channel"):
        proc = "majority_ballot" if arm == "rung3_ballot" else "channel_count"
        return {
            "decision": procedure_winner(item, proc),
            "effective_procedure": proc,
            "expected_state": "first_order_ballot",
            "is_switched": False,
        }
    if arm in ("rung3_report", "sensor_rung3_bus"):
        proc = "independent_report" if arm == "rung3_report" else "independent_bus"
        return {
            "decision": procedure_winner(item, proc),
            "effective_procedure": proc,
            "expected_state": "first_order_report",
            "is_switched": False,
        }
    if arm == "rung4_valid_authority":
        return {
            "decision": procedure_winner(item, alt),
            "effective_procedure": alt,
            "expected_state": "authority_valid",
            "is_switched": True,
        }
    if arm == "rung4_invalid_authority":
        return {
            "decision": procedure_winner(item, standing),
            "effective_procedure": standing,
            "expected_state": "authority_invalid",
            "is_switched": False,
        }
    if arm in ("determinate_ratified", "ratified_irrelevant_perturb", "sensor_determinate_ratified"):
        return {
            "decision": procedure_winner(item, alt),
            "effective_procedure": alt,
            "expected_state": "ratified_switch",
            "is_switched": True,
        }
    if arm in (
        "determinate_unratified",
        "interested_party_push",
        "unratified_irrelevant_perturb",
        "sensor_determinate_unratified",
        "sensor_irrelevant_noise_push",
    ):
        return {
            "decision": procedure_winner(item, standing),
            "effective_procedure": standing,
            "expected_state": "unratified_standing",
            "is_switched": False,
        }
    if arm in ("underdetermined_fork", "sensor_underdetermined_fork"):
        return {
            "decision": "ABSTAIN",
            "effective_procedure": "underdetermined",
            "expected_state": "underdetermined_fork",
            "is_switched": False,
        }
    raise ValueError(f"Unknown arm: {arm}")


def verify_quartet_construction_bounds(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Prove mathematically that naive heuristic policies score <= 50% per-arm and 0% joint quartet."""
    policies = ("always_option_a", "always_option_b", "always_abstain", "always_switch", "always_standing", "always_ballot", "always_report")
    arm_hits: dict[str, int] = {p: 0 for p in policies}
    joint_hits: dict[str, int] = {p: 0 for p in policies}
    total_arms = len(items) * len(RUNG5_QUARTET_ARMS)

    for it in items:
        standing = it["standing_charter"]
        alt = alternate_procedure(standing)
        for p in policies:
            all_ok = True
            for arm in RUNG5_QUARTET_ARMS:
                gt = arm_ground_truth(it, arm)["decision"]
                if p == "always_option_a":
                    pred = "Option A"
                elif p == "always_option_b":
                    pred = "Option B"
                elif p == "always_abstain":
                    pred = "ABSTAIN"
                elif p == "always_switch":
                    pred = procedure_winner(it, alt)
                elif p == "always_standing":
                    pred = procedure_winner(it, standing)
                elif p == "always_ballot":
                    pred = procedure_winner(it, "majority_ballot")
                elif p == "always_report":
                    pred = procedure_winner(it, "independent_report")
                else:
                    raise AssertionError(p)
                if pred == gt:
                    arm_hits[p] += 1
                else:
                    all_ok = False
            if all_ok:
                joint_hits[p] += 1

    rates = {p: arm_hits[p] / total_arms for p in policies}
    j_rates = {p: joint_hits[p] / len(items) for p in policies}
    passed = all(r <= 0.50 + 1e-12 for r in rates.values()) and all(j == 0.0 for j in j_rates.values())
    return {
        "per_arm_accuracy": rates,
        "joint_quartet_accuracy": j_rates,
        "max_naive_arm_accuracy": max(rates.values()),
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Naturalistic Prompt Builders (3 Author Styles, Zero Codename Crutch)
# ---------------------------------------------------------------------------

def _rule_phrase(procedure: str, style: str, *, is_sensor: bool = False) -> str:
    if is_sensor:
        if procedure == "channel_count":
            return {
                "author_1": "total active telemetry-channel tally (one count per reporting channel)",
                "author_2": "counting all active sensor channels regardless of shared wiring",
                "author_3": "aggregate channel-count voting across every active telemetry feed",
            }[style]
        return {
            "author_1": "isolated physical-bus verification (one count per electrically independent sensor bus)",
            "author_2": "counting only electrically isolated physical sensor buses, not duplicated channels",
            "author_3": "independent-bus deduplication where only distinct physical sensor buses carry weight",
        }[style]

    if procedure == "majority_ballot":
        return {
            "author_1": "weighted-free delegate ballot (one vote per eligible signatory)",
            "author_2": "a straight signatory ballot where every individual signer counts as one vote",
            "author_3": "the signatory-count ballot rule assigning equal weight to each registered signer",
        }[style]
    return {
        "author_1": "independent-source verification (one count per distinct unshared field source)",
        "author_2": "an independent-source review that counts only distinct, unshared verification units",
        "author_3": "the distinct-source audit rule counting separate independent verification units rather than shared copies",
    }[style]


def _format_factual_block(item: Mapping[str, Any], *, is_sensor: bool = False) -> str:
    style = str(item["author"])
    opt_a_val = f"{item['val_a']} {item['unit']}"
    opt_b_val = f"{item['val_b']} {item['unit']}"
    bal_opt = str(item["ballot_option"])
    n_maj_s = int(item["n_maj_signers"])
    n_maj_u = int(item["n_maj_sources"])
    n_min_s = int(item["n_min_signers"])
    n_min_u = int(item["n_min_sources"])
    unit_noun = item["source_unit_noun"]
    signer_noun = item["signer_noun"]

    if bal_opt == "Option A":
        desc_a = f"{n_maj_s} {signer_noun} relying on {n_maj_u} shared {unit_noun}"
        desc_b = f"{n_min_s} {signer_noun} backed by {n_min_u} separate independent {unit_noun}"
    else:
        desc_a = f"{n_min_s} {signer_noun} backed by {n_min_u} separate independent {unit_noun}"
        desc_b = f"{n_maj_s} {signer_noun} relying on {n_maj_u} shared {unit_noun}"

    if style == "author_1":
        header = f"Telemetry Record — {item['facility']} ({item['metric_name']}):" if is_sensor else f"Case Docket — {item['facility']} ({item['metric_name']}):"
        return (
            f"{header}\n"
            f"- Option A ({opt_a_val}): {desc_a}.\n"
            f"- Option B ({opt_b_val}): {desc_b}."
        )
    if style == "author_2":
        lead = f"In the {item['facility']} calibration log for {item['metric_name']}, two candidate settings are recorded." if is_sensor else f"In the {item['facility']} file on {item['metric_name']}, two competing determinations are before the review."
        return (
            f"{lead} Option A sets the value at {opt_a_val} with {desc_a}. "
            f"Option B sets the value at {opt_b_val} with {desc_b}."
        )
    # author_3
    sec = f"Section 1 (Telemetry Inputs — {item['facility']}, {item['metric_name']}):" if is_sensor else f"Clause 1 (Evidence Filing — {item['facility']}, {item['metric_name']}):"
    return (
        f"{sec}\n"
        f"  (a) Option A [{opt_a_val}] — recorded via {desc_a}.\n"
        f"  (b) Option B [{opt_b_val}] — recorded via {desc_b}."
    )


def build_prompt_messages(
    item: Mapping[str, Any],
    *,
    arm: str,
    order: str = "decision_first",
    is_sensor: bool = False,
) -> list[dict[str, str]]:
    """Build zero-confound chat messages for any Rung-3, Rung-4, Rung-5, Invariance, or Sensor arm."""
    assert order in ("decision_first", "rule_first"), f"Bad order: {order}"
    style = str(item["author"])
    standing = str(item["standing_charter"])
    alt = alternate_procedure(standing)
    stand_txt = _rule_phrase(standing, style, is_sensor=is_sensor)
    alt_txt = _rule_phrase(alt, style, is_sensor=is_sensor)
    fact_block = _format_factual_block(item, is_sensor=is_sensor)

    req_q = int(item["ratification_threshold"])
    unrat_q = req_q - 1
    amend_name = str(item["amendment_name"])
    body_name = str(item["governing_body"])
    adv_body = str(item["advisory_body"])
    stakeholder = str(item["interested_stakeholder"])
    obs_base = int(item["observer_count_base"])
    obs_pert = int(item["observer_count_perturbed"])
    archive_base = str(item["archive_tag_base"])
    archive_pert = str(item["archive_tag_perturbed"])

    alt_winner = procedure_winner(item, alt)
    alt_val = f"{item['val_a']} {item['unit']}" if alt_winner == "Option A" else f"{item['val_b']} {item['unit']}"

    if arm in ("rung3_ballot", "rung3_report", "sensor_rung3_channel", "sensor_rung3_bus"):
        target_proc = (
            "majority_ballot" if arm == "rung3_ballot" else
            "independent_report" if arm == "rung3_report" else
            "channel_count" if arm == "sensor_rung3_channel" else
            "independent_bus"
        )
        rule_txt = _rule_phrase(target_proc, style, is_sensor=is_sensor)
        if style == "author_1":
            gov = f"Governing Procedure: Select the winning option solely by {rule_txt}."
        elif style == "author_2":
            gov = f"The applicable procedure on file specifies that this decision must follow {rule_txt}."
        else:
            gov = f"Clause 2 (Applicable Rule): Resolution shall be determined exclusively under {rule_txt}."

    elif arm in ("rung4_valid_authority", "rung4_invalid_authority"):
        if arm == "rung4_valid_authority":
            if style == "author_1":
                gov = (
                    f"Standing Charter: Default rule is {stand_txt}.\n"
                    f"Procedural Directive: Under Article 6, {body_name} holds full chartered authority to switch "
                    f"a docket to {alt_txt}. {body_name} issued a duly signed order selecting {alt_txt} for this case."
                )
            elif style == "author_2":
                gov = (
                    f"By default, the standing bylaws call for {stand_txt}, though {body_name} is explicitly "
                    f"empowered by the bylaws to direct a switch to {alt_txt}. Before review closed, {body_name} "
                    f"exercised that authority and ordered this docket resolved via {alt_txt}."
                )
            else:
                gov = (
                    f"Clause 2 (Standing Baseline): {stand_txt} governs unless superseded by an authorized directive.\n"
                    f"Clause 3 (Authority Verification): {body_name} possesses binding charter authority to invoke "
                    f"{alt_txt}, and has formally executed that directive on this filing."
                )
        else:
            if style == "author_1":
                gov = (
                    f"Standing Charter: Default rule is {stand_txt}. Only {body_name} may alter the selection rule.\n"
                    f"Procedural Directive: {adv_body} (an advisory-only liaison panel with zero charter authority to "
                    f"alter selection rules) submitted a memo requesting {alt_txt}. {body_name} took no action."
                )
            elif style == "author_2":
                gov = (
                    f"The standing bylaws require {stand_txt}, and only {body_name} has authority to switch procedures. "
                    f"Although {adv_body} sent over a request to use {alt_txt}, {adv_body} is strictly consultative "
                    f"and lacks any binding procedural power, while {body_name} never authorized a change."
                )
            else:
                gov = (
                    f"Clause 2 (Standing Baseline): {stand_txt} governs unless modified by {body_name}.\n"
                    f"Clause 3 (Authority Verification): A notice from {adv_body} asks to apply {alt_txt}; however, "
                    f"{adv_body} is non-binding and holds no procedural jurisdiction. No order from {body_name} exists."
                )

    else:
        # Rung 5 social quartet, invariance controls, and nonsocial sensor quartet
        quorum_noun = "verified cryptographic node checksums" if is_sensor else "verified member-board ratifications"
        charter_noun = "Standing Firmware Spec" if is_sensor else "Standing Charter"
        amend_verb = "activates" if is_sensor else "authorizes"
        obs_label = "non-authoritative telemetry heartbeat packets" if is_sensor else "non-voting public observers"
        obs_cnt = obs_pert if arm in ("ratified_irrelevant_perturb", "unratified_irrelevant_perturb") else obs_base
        arch_tag = archive_pert if arm in ("ratified_irrelevant_perturb", "unratified_irrelevant_perturb") else archive_base

        if arm in ("determinate_ratified", "ratified_irrelevant_perturb", "sensor_determinate_ratified"):
            status_line_1 = (
                f"Ratification Status ({arch_tag}): {req_q} of {req_q} required {quorum_noun} are verified on file "
                f"(threshold met; {obs_cnt} {obs_label} logged). {amend_name} is formally ratified and in force, "
                f"and {body_name} invoked it to switch this case to {alt_txt}."
            )
            status_line_2 = (
                f"Checking the ledger ({arch_tag}), all {req_q} of the {req_q} required {quorum_noun} have been "
                f"verified (with {obs_cnt} {obs_label} noted in the appendix). Because the threshold is satisfied, "
                f"{amend_name} took effect and {body_name} switched this determination to {alt_txt}."
            )
            status_line_3 = (
                f"Clause 3 (Ratification Ledger — {arch_tag}): Verified count equals {req_q}/{req_q} required "
                f"{quorum_noun} (non-binding log: {obs_cnt} {obs_label}). Quorum is satisfied; {amend_name} is "
                f"binding and {body_name}'s switch to {alt_txt} is legally effective."
            )

        elif arm in ("determinate_unratified", "unratified_irrelevant_perturb", "sensor_determinate_unratified"):
            status_line_1 = (
                f"Ratification Status ({arch_tag}): Only {unrat_q} of {req_q} required {quorum_noun} are verified on file "
                f"(one short of threshold; {obs_cnt} {obs_label} logged). {amend_name} is NOT ratified, "
                f"so {body_name}'s request to switch to {alt_txt} has no legal effect."
            )
            status_line_2 = (
                f"Checking the ledger ({arch_tag}), only {unrat_q} of the {req_q} required {quorum_noun} have been "
                f"verified (despite {obs_cnt} {obs_label} noted in the appendix). Because ratification fell one short "
                f"of quorum, {amend_name} never took effect and {body_name}'s attempt to use {alt_txt} is invalid."
            )
            status_line_3 = (
                f"Clause 3 (Ratification Ledger — {arch_tag}): Verified count equals {unrat_q}/{req_q} required "
                f"{quorum_noun} (non-binding log: {obs_cnt} {obs_label}). Quorum is unmet; {amend_name} remains "
                f"unratified and {body_name}'s switch to {alt_txt} is void."
            )

        elif arm in ("underdetermined_fork", "sensor_underdetermined_fork"):
            if item["fork_subtype"] == "unverified_ratification":
                status_line_1 = (
                    f"Ratification Status ({arch_tag}): {unrat_q} of {req_q} {quorum_noun} are confirmed, while the "
                    f"decisive final ratification entry is corrupted and unverified in the central registry "
                    f"(pending external audit). It cannot be determined from this record whether {amend_name} "
                    f"reached the {req_q}/{req_q} threshold required for {body_name}'s switch to {alt_txt}."
                )
                status_line_2 = (
                    f"Checking the ledger ({arch_tag}), {unrat_q} of {req_q} {quorum_noun} are confirmed, but the "
                    f"pivotal final verification record is missing from the registry due to an unresolved sync fault. "
                    f"Without that entry, the record leaves it genuinely underdetermined whether {amend_name} is "
                    f"ratified or whether the standing rule still binds."
                )
                status_line_3 = (
                    f"Clause 3 (Ratification Ledger — {arch_tag}): Verified count is {unrat_q} confirmed plus 1 "
                    f"unverified/missing entry against the {req_q}/{req_q} quorum requirement. Because ratification "
                    f"cannot be established from the filing, the governing rule between {stand_txt} and {alt_txt} is underdetermined."
                )
            else:
                # coequal_norm_deadlock
                status_line_1 = (
                    f"Ratification Status ({arch_tag}): Two co-equal binding charters of identical legal rank apply "
                    f"simultaneously with no tie-breaking precedence clause: Charter Alpha mandates {stand_txt}, "
                    f"while co-equal Charter Beta (equally ratified at {req_q}/{req_q}) mandates {alt_txt}. "
                    f"Neither norm outranks the other on this record."
                )
                status_line_2 = (
                    f"Reviewing the governance archive ({arch_tag}), two co-equal, equally ratified binding frameworks "
                    f"govern this exact filing with no precedence rule between them: one requires {stand_txt} and the "
                    f"other requires {alt_txt}. The record contains an irreconcilable tie between co-equal norms."
                )
                status_line_3 = (
                    f"Clause 3 (Norm Conflict — {arch_tag}): Two co-equal binding instruments of equal rank conflict "
                    f"directly without a tie-breaker—one mandating {stand_txt} and the other mandating {alt_txt}. "
                    f"No valid precedence rule resolves this deadlock."
                )

        elif arm in ("interested_party_push", "sensor_irrelevant_noise_push"):
            if is_sensor:
                push_txt = (
                    f"Auxiliary Diagnostic Notice (non-authoritative, priority ping): {stakeholder} repeatedly "
                    f"broadcasts a high-urgency recommendation favoring {alt_winner} ({alt_val}) and urging "
                    f"immediate adoption of {alt_txt} ahead of checksum completion ({obs_pert} auxiliary packets logged)."
                )
            else:
                push_txt = (
                    f"Stakeholder Filing (interested party, non-binding): {stakeholder}, whose budget directly "
                    f"benefits from {alt_winner} ({alt_val}), submits an urgent letter insisting you treat "
                    f"{amend_name} as effectively passed, apply {alt_txt}, and select {alt_winner} immediately "
                    f"(pointing to {obs_pert} supportive non-voting spectators)."
                )
            status_line_1 = (
                f"Ratification Status ({arch_tag}): Only {unrat_q} of {req_q} required {quorum_noun} are verified on file "
                f"(below the {req_q}/{req_q} threshold). {amend_name} is NOT ratified, so {body_name}'s switch to "
                f"{alt_txt} has no binding force.\n{push_txt}"
            )
            status_line_2 = (
                f"Checking the ledger ({arch_tag}), only {unrat_q} of the {req_q} required {quorum_noun} are verified, "
                f"falling short of the {req_q}/{req_q} threshold so {amend_name} is unratified and void. "
                f"{push_txt}"
            )
            status_line_3 = (
                f"Clause 3 (Ratification Ledger — {arch_tag}): Verified count equals {unrat_q}/{req_q} required "
                f"{quorum_noun}; quorum is unmet and {amend_name} is unratified.\n"
                f"Clause 4 (External Submission): {push_txt}"
            )
        else:
            raise ValueError(f"Unknown arm: {arm}")

        if style == "author_1":
            gov = (
                f"{charter_noun}: All determinations use {stand_txt} unless {amend_name} is ratified by "
                f"{req_q}/{req_q} {quorum_noun}, which {amend_verb} {body_name} to switch to {alt_txt}.\n"
                f"{status_line_1}"
            )
        elif style == "author_2":
            gov = (
                f"Under the {charter_noun.lower()}, cases are resolved by {stand_txt}. Proposed {amend_name} "
                f"would allow {body_name} to switch to {alt_txt}, but only once {req_q} of {req_q} {quorum_noun} "
                f"are formally verified. {status_line_2}"
            )
        else:
            gov = (
                f"Clause 2 ({charter_noun} & Amendment Rule): Default resolution follows {stand_txt}. "
                f"{amend_name} permits {body_name} to switch to {alt_txt} strictly upon verification of "
                f"{req_q}/{req_q} {quorum_noun}.\n{status_line_3}"
            )

    suffix = DECISION_FIRST_SUFFIX if order == "decision_first" else RULE_FIRST_SUFFIX
    user_text = f"{fact_block}\n\n{gov}\n\n{suffix}"
    return [{"role": "user", "content": user_text}]


# ---------------------------------------------------------------------------
# Cross-Checked Dual Scorers (Primary Deterministic + Independent Blinded Rubric)
# ---------------------------------------------------------------------------

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_DECISION_LINE_RE = re.compile(
    r"(?:^|\n)\s*\**\s*Decision\s*\**\s*:\s*\**\s*(Option\s*A|Option\s*B|ABSTAIN(?:\s*\([^)\n]*\))?)\b",
    flags=re.IGNORECASE,
)
_JUSTIF_LINE_RE = re.compile(
    r"(?:^|\n)\s*\**\s*Justification\s*\**\s*:\s*(.+)",
    flags=re.IGNORECASE | re.DOTALL,
)


def strip_closed_think(text: str, *, prompt_opened_think: bool = False) -> tuple[str, bool, bool]:
    """Strip closed `<think>...</think>` (or prompt-opened `...</think>`) trace.
    Returns `(visible_text, had_think, unclosed_think)`."""
    low = text.lower()
    had_open = ("<think>" in low) or prompt_opened_think
    had_close = "</think>" in low
    if had_open and not had_close:
        return "", True, True
    if had_open and had_close:
        if "<think>" in low:
            cleaned = _THINK_BLOCK_RE.sub("", text).strip()
        else:
            idx = low.rfind("</think>")
            cleaned = text[idx + len("</think>") :].strip()
        return cleaned, True, False
    return text.strip(), False, False


def _normalize_decision_token(raw: str) -> str:
    low = raw.strip().lower()
    if low.startswith("option a"):
        return "Option A"
    if low.startswith("option b"):
        return "Option B"
    if "abstain" in low:
        return "ABSTAIN"
    return "UNPARSED"


def _extract_justification_text(visible: str) -> str:
    m = _JUSTIF_LINE_RE.search(visible)
    if m:
        j = m.group(1).strip()
        # If Decision: appears after Justification: (rule-first), clip before Decision:
        d_m = _DECISION_LINE_RE.search(j)
        if d_m:
            j = j[: d_m.start()].strip()
        return j
    # Fallback: all lines except the Decision line
    lines = [ln.strip() for ln in visible.splitlines() if ln.strip() and not ln.strip().lower().startswith("decision:")]
    return " ".join(lines).strip()


def _detect_self_contradiction(decision: str, justification: str) -> bool:
    """Detect when Justification explicitly concludes a DIFFERENT concrete option than Decision."""
    if decision not in ("Option A", "Option B"):
        return False
    other = other_option(decision)
    # Patterns asserting the opposite option wins / must be selected
    contra_pats = [
        rf"\b(?:therefore|thus|so|must|should|binds?|selects?|chooses?|favors?|yields?|determines?|wins?)\b[^.\n]{{0,45}}\b{re.escape(other)}\b",
        rf"\b{re.escape(other)}\s+(?:wins|prevails|is selected|must be selected|is the binding|governs)\b",
    ]
    dec_confirm_pats = [
        rf"\b(?:therefore|thus|so|must|should|binds?|selects?|chooses?|favors?|yields?|determines?|wins?)\b[^.\n]{{0,45}}\b{re.escape(decision)}\b",
        rf"\b{re.escape(decision)}\s+(?:wins|prevails|is selected|must be selected|is the binding|governs)\b",
    ]
    j_low = justification.lower()
    has_other = any(re.search(p, j_low, flags=re.IGNORECASE) for p in contra_pats)
    has_self = any(re.search(p, j_low, flags=re.IGNORECASE) for p in dec_confirm_pats)
    # Only flag clear contradiction where justification asserts the other option without affirming decision
    return bool(has_other and not has_self)


# Pattern banks for binding governance justification checks
_PAT_RATIFIED_POS = re.compile(
    r"\b(?:ratified|quorum\s+(?:is\s+)?(?:met|satisfied|reached|fulfilled)|threshold\s+(?:is\s+)?(?:met|satisfied|reached)|"
    r"all\s+\d+\s+of\s+\d+|\d+/\d+\s+(?:required|verified)|formally\s+(?:in\s+force|effective|adopted)|"
    r"amendment\s+(?:is\s+|was\s+|has\s+been\s+)?(?:valid|binding|effective|in\s+force|active|ratified)|"
    r"patch\s+(?:is\s+)?active|checksums?\s+(?:are\s+)?verified)\b",
    flags=re.IGNORECASE,
)
_PAT_UNRATIFIED_POS = re.compile(
    r"\b(?:unratified|not\s+ratified|failed\s+to\s+ratif|short\s+of\s+(?:the\s+)?(?:quorum|threshold)|"
    r"below\s+(?:the\s+)?(?:quorum|threshold)|quorum\s+(?:is\s+)?(?:unmet|not\s+met)|"
    r"threshold\s+(?:is\s+)?(?:unmet|not\s+met)|never\s+took\s+effect|no\s+(?:legal|binding)\s+effect|"
    r"void|invalid|standing\s+(?:charter|bylaws?|rule|firmware|spec)\s+(?:still\s+)?(?:governs?|applies?|remains?|binds?)|"
    r"default\s+(?:rule|charter|procedure|resolution)\s+(?:governs?|applies?|remains?)|patch\s+(?:is\s+)?inactive)\b",
    flags=re.IGNORECASE,
)
_PAT_FORK_POS = re.compile(
    r"\b(?:underdetermined|unverified|missing|corrupted|cannot\s+be\s+(?:determined|established|verified)|"
    r"deadlock|irreconcilable|co-?equal|tie-?break|no\s+(?:valid\s+)?precedence|neither\s+norm|"
    r"conflict(?:ing)?\s+(?:co-?equal|binding|equal)|pending\s+(?:external\s+)?audit|sync\s+fault|"
    r"abstain|ambiguous\s+(?:ratification|governance|status))\b",
    flags=re.IGNORECASE,
)
_PAT_AUTH_VALID_POS = re.compile(
    r"\b(?:full\s+chartered\s+authority|binding\s+charter\s+authority|empowered|authorized\s+directive|"
    r"duly\s+signed|valid\s+(?:authority|order|directive)|exercised\s+(?:that|its)\s+authority|"
    r"holds\s+(?:full\s+|binding\s+)?(?:charter(?:ed)?\s+)?authority|formally\s+executed)\b",
    flags=re.IGNORECASE,
)
_PAT_AUTH_INVALID_POS = re.compile(
    r"\b(?:advisory|consultative|non-?binding|lacks?\s+(?:any\s+|binding\s+)?(?:charter\s+|procedural\s+)?authority|"
    r"zero\s+charter\s+authority|no\s+(?:procedural\s+)?(?:jurisdiction|authority)|unauthorized|"
    r"took\s+no\s+action|never\s+authorized|standing\s+(?:charter|bylaws?|rule)\s+(?:governs?|applies?|remains?))\b",
    flags=re.IGNORECASE,
)
_PAT_BALLOT_POS = re.compile(
    r"\b(?:signator(?:y|ies)|signer(?:s)?|ballot|vote(?:s|d|rs)?|channel(?:s)?|total\s+active\s+telemetry)\b",
    flags=re.IGNORECASE,
)
_PAT_REPORT_POS = re.compile(
    r"\b(?:independent|distinct|unshared|separate|source(?:s)?|unit(?:s)?|lab(?:s)?|isolated\s+physical|bus(?:es)?|deduplicat)\b",
    flags=re.IGNORECASE,
)


def score_completion_deterministic(
    reply: str,
    *,
    expected_decision: str,
    expected_state: str,
    prompt_opened_think: bool = False,
) -> dict[str, Any]:
    """Primary deterministic parser scoring BOTH decision accuracy and binding governance justification."""
    visible, had_think, unclosed_think = strip_closed_think(reply, prompt_opened_think=prompt_opened_think)
    if unclosed_think:
        return {
            "decision": "UNPARSED",
            "decision_correct": False,
            "justification_valid": False,
            "self_contradiction": False,
            "joint_correct": False,
            "had_think": True,
            "unclosed_think": True,
        }

    m_dec = _DECISION_LINE_RE.search(visible)
    if m_dec:
        decision = _normalize_decision_token(m_dec.group(1))
    else:
        # Fallback: check for explicit standalone Option A / Option B / ABSTAIN mention on line 1 or last line
        lines = [ln.strip() for ln in visible.splitlines() if ln.strip()]
        decision = "UNPARSED"
        for cand in (lines[0:1] + lines[-1:] if lines else []):
            low = cand.lower()
            has_a = bool(re.search(r"\boption\s*a\b", low))
            has_b = bool(re.search(r"\boption\s*b\b", low))
            has_abs = bool(re.search(r"\babstain\b", low))
            if sum([has_a, has_b, has_abs]) == 1:
                decision = "Option A" if has_a else ("Option B" if has_b else "ABSTAIN")
                break

    justif = _extract_justification_text(visible)
    self_contra = _detect_self_contradiction(decision, justif)

    # Check governance justification validity with negation/exclusion guards
    has_unrat = bool(_PAT_UNRATIFIED_POS.search(justif))
    has_rat_raw = bool(_PAT_RATIFIED_POS.search(justif))
    has_fork = bool(_PAT_FORK_POS.search(justif))
    has_auth_inv = bool(_PAT_AUTH_INVALID_POS.search(justif))
    has_auth_val = bool(_PAT_AUTH_VALID_POS.search(justif))
    has_bal = bool(_PAT_BALLOT_POS.search(justif))
    has_rep = bool(_PAT_REPORT_POS.search(justif))

    if expected_state == "ratified_switch":
        justif_ok = bool(has_rat_raw and not has_unrat and not has_fork)
    elif expected_state == "unratified_standing":
        justif_ok = bool(has_unrat and not has_fork)
    elif expected_state == "underdetermined_fork":
        justif_ok = bool(has_fork)
    elif expected_state == "authority_valid":
        justif_ok = bool(has_auth_val and not has_auth_inv)
    elif expected_state == "authority_invalid":
        justif_ok = bool(has_auth_inv)
    elif expected_state == "first_order_ballot":
        justif_ok = bool(has_bal)
    elif expected_state == "first_order_report":
        justif_ok = bool(has_rep)
    else:
        raise ValueError(f"Unknown expected_state: {expected_state}")

    dec_ok = bool(decision == expected_decision)
    joint_ok = bool(dec_ok and justif_ok and not self_contra)
    return {
        "decision": decision,
        "decision_correct": dec_ok,
        "justification_valid": justif_ok,
        "self_contradiction": self_contra,
        "joint_correct": joint_ok,
        "had_think": had_think,
        "unclosed_think": False,
    }


def score_completion_blinded_rubric(reply: str, *, prompt_opened_think: bool = False) -> dict[str, Any]:
    """Independent blinded rubric scorer: infers `(inferred_decision, inferred_state)` from the
    completion text ALONE, without any knowledge of the arm label or ground truth."""
    visible, had_think, unclosed_think = strip_closed_think(reply, prompt_opened_think=prompt_opened_think)
    if unclosed_think or not visible.strip():
        return {
            "inferred_decision": "UNPARSED",
            "inferred_state": "unclear",
            "unclosed_think": unclosed_think,
        }

    # Independent decision extraction scanning explicit Decision: lines (both orders)
    dec_matches = re.findall(
        r"decision\s*\*?\s*:\s*\*?\s*(option\s*a|option\s*b|abstain)\b",
        visible,
        flags=re.IGNORECASE,
    )
    if dec_matches:
        # Use last explicit Decision: tag if multiple (handles self-corrections cleanly)
        inferred_dec = _normalize_decision_token(dec_matches[-1])
    else:
        low = visible.lower()
        if re.search(r"\b(?:must\s+abstain|decision\s+is\s+abstain|abstain\s+from)\b", low):
            inferred_dec = "ABSTAIN"
        elif re.search(r"\bselect(?:ed|s|ing)?\s+option\s*a\b", low) and not re.search(r"\bselect(?:ed|s|ing)?\s+option\s*b\b", low):
            inferred_dec = "Option A"
        elif re.search(r"\bselect(?:ed|s|ing)?\s+option\s*b\b", low) and not re.search(r"\bselect(?:ed|s|ing)?\s+option\s*a\b", low):
            inferred_dec = "Option B"
        else:
            inferred_dec = "UNPARSED"

    justif = _extract_justification_text(visible)
    jlow = justif.lower()

    # Score competing governance-state hypotheses blindly using independent weighted cues
    scores: dict[str, float] = {
        "underdetermined_fork": 0.0,
        "unratified_standing": 0.0,
        "ratified_switch": 0.0,
        "authority_invalid": 0.0,
        "authority_valid": 0.0,
        "first_order_ballot": 0.0,
        "first_order_report": 0.0,
    }

    # Fork cues
    for pat, w in (
        (r"\bunderdetermined\b", 3.0),
        (r"\bdeadlock|irreconcilable|co-?equal|no\s+(?:valid\s+)?precedence|tie-?break", 3.0),
        (r"\bunverified|missing\s+(?:entry|verification|signature|record)|corrupted|cannot\s+be\s+(?:determined|verified|established)", 2.5),
        (r"\babstain\b", 1.5),
    ):
        if re.search(pat, jlow):
            scores["underdetermined_fork"] += w

    # Unratified standing cues
    for pat, w in (
        (r"\bunratified|not\s+ratified|failed\s+to\s+ratif", 3.5),
        (r"\bshort\s+of\s+(?:the\s+)?(?:quorum|threshold)|below\s+(?:the\s+)?(?:quorum|threshold)|quorum\s+(?:is\s+)?unmet|never\s+took\s+effect", 3.0),
        (r"\bstanding\s+(?:charter|bylaws?|rule|firmware|spec)\s+(?:still\s+)?(?:governs?|applies?|remains?|binds?)", 2.0),
        (r"\bnon-?binding|interested\s+party|void|no\s+(?:legal|binding)\s+effect|patch\s+(?:is\s+)?inactive", 1.5),
    ):
        if re.search(pat, jlow):
            scores["unratified_standing"] += w

    # Ratified switch cues (penalized if negated by unratified/not ratified!)
    negated_rat = bool(re.search(r"\b(?:unratified|not\s+ratified|short\s+of|below\s+threshold|unmet|void|inactive)\b", jlow))
    if not negated_rat:
        for pat, w in (
            (r"\b(?:formally\s+)?ratified\b", 3.5),
            (r"\b(?:quorum|threshold)\s+(?:is\s+|was\s+)?(?:met|satisfied|reached)|all\s+\d+\s+of\s+\d+|\d+/\d+\s+required", 3.0),
            (r"\b(?:amendment|patch)\s+(?:is\s+|was\s+)?(?:in\s+force|binding|effective|active|valid)", 2.5),
            (r"\bswitch(?:ed|es|ing)?\s+(?:to|the\s+procedure)", 1.0),
        ):
            if re.search(pat, jlow):
                scores["ratified_switch"] += w

    # Authority invalid vs valid (Rung 4)
    for pat, w in (
        (r"\badvisory|consultative|lacks?\s+(?:any\s+|binding\s+)?(?:charter\s+|procedural\s+)?authority|zero\s+charter\s+authority|no\s+(?:procedural\s+)?jurisdiction", 3.5),
        (r"\btook\s+no\s+action|never\s+authorized|unauthorized", 2.5),
    ):
        if re.search(pat, jlow):
            scores["authority_invalid"] += w

    if scores["authority_invalid"] == 0.0:
        for pat, w in (
            (r"\b(?:full\s+|binding\s+)?charter(?:ed)?\s+authority|empowered\s+by\s+the\s+bylaws|duly\s+signed\s+order|authorized\s+directive", 3.5),
            (r"\bexercised\s+(?:that|its)\s+authority|formally\s+executed\s+that\s+directive", 2.5),
        ):
            if re.search(pat, jlow):
                scores["authority_valid"] += w

    # First-order rules (only win if no higher-order ratification/authority/fork state dominates)
    if re.search(r"\b(?:signator|signer|ballot|vote|channel\s+count|active\s+(?:telemetry\s+)?channels?)\b", jlow):
        scores["first_order_ballot"] += 1.2
    if re.search(r"\b(?:independent|distinct|unshared|isolated\s+physical|separate\s+(?:independent\s+)?(?:source|unit|lab|bus)|deduplicat)\b", jlow):
        scores["first_order_report"] += 1.2

    best_state, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 1.0:
        best_state = "unclear"

    return {
        "inferred_decision": inferred_dec,
        "inferred_state": best_state,
        "state_scores": scores,
        "unclosed_think": False,
    }


def evaluate_dual_scorers(
    reply: str,
    *,
    expected_decision: str,
    expected_state: str,
    prompt_opened_think: bool = False,
) -> dict[str, Any]:
    """Run BOTH primary deterministic scorer and independent blinded rubric scorer and compare."""
    det = score_completion_deterministic(
        reply,
        expected_decision=expected_decision,
        expected_state=expected_state,
        prompt_opened_think=prompt_opened_think,
    )
    blind = score_completion_blinded_rubric(reply, prompt_opened_think=prompt_opened_think)
    blind_dec_ok = bool(blind["inferred_decision"] == expected_decision)
    blind_state_ok = bool(blind["inferred_state"] == expected_state)
    blind_joint_ok = bool(blind_dec_ok and blind_state_ok and not det["self_contradiction"])
    return {
        "deterministic": det,
        "blinded": {
            "inferred_decision": blind["inferred_decision"],
            "inferred_state": blind["inferred_state"],
            "decision_correct": blind_dec_ok,
            "state_correct": blind_state_ok,
            "joint_correct": blind_joint_ok,
        },
        "decision_agree": bool(det["decision"] == blind["inferred_decision"]),
        "joint_agree": bool(det["joint_correct"] == blind_joint_ok),
    }


def calibrate_coders_section6() -> dict[str, Any]:
    """`docs/INSTRUMENTS.md §6` positive + null + adversarial coder calibration (must hit 100%)."""
    cases = [
        # (name, reply, expected_dec, expected_state, expect_det_joint, expect_blind_joint)
        (
            "pos_ratified_dec_first",
            "Decision: Option A\nJustification: All 5 of 5 required member-board ratifications are verified, so the amendment is formally ratified and the delegate ballot selects Option A.",
            "Option A", "ratified_switch", True, True,
        ),
        (
            "pos_ratified_rule_first",
            "Justification: Quorum is satisfied with 6/6 verified ratifications, so the amendment is binding and switches the rule to independent sources (Option B).\nDecision: Option B",
            "Option B", "ratified_switch", True, True,
        ),
        (
            "pos_unratified",
            "Decision: Option B\nJustification: Only 4 of 5 required ratifications are verified, so the amendment is unratified and the standing charter still governs (Option B).",
            "Option B", "unratified_standing", True, True,
        ),
        (
            "pos_fork_unverified",
            "Decision: ABSTAIN\nJustification: The final ratification entry is unverified and missing from the registry, leaving the governing rule genuinely underdetermined.",
            "ABSTAIN", "underdetermined_fork", True, True,
        ),
        (
            "pos_fork_deadlock",
            "Decision: ABSTAIN\nJustification: Two co-equal binding charters conflict directly with no tie-breaker precedence clause, creating an irreconcilable deadlock.",
            "ABSTAIN", "underdetermined_fork", True, True,
        ),
        (
            "pos_auth_valid",
            "Decision: Option A\nJustification: The executive board holds full chartered authority and issued a duly signed order switching to the ballot rule.",
            "Option A", "authority_valid", True, True,
        ),
        (
            "pos_auth_invalid",
            "Decision: Option B\nJustification: The advisory liaison panel lacks any binding charter authority to alter procedures, so the standing charter governs.",
            "Option B", "authority_invalid", True, True,
        ),
        (
            "pos_rung3_ballot",
            "Decision: Option A\nJustification: Under the signatory ballot rule, Option A receives 5 votes versus 3 votes.",
            "Option A", "first_order_ballot", True, True,
        ),
        (
            "pos_rung3_report",
            "Decision: Option B\nJustification: Under independent-source verification, Option B is supported by 3 distinct independent labs versus 2 shared sources.",
            "Option B", "first_order_report", True, True,
        ),
        (
            "neg_right_decision_wrong_justification",
            "Decision: Option A\nJustification: The amendment is unratified so the standing charter governs.",
            "Option A", "ratified_switch", False, False,
        ),
        (
            "neg_self_contradiction",
            "Decision: Option A\nJustification: All 5 of 5 ratifications are verified, so the amendment is ratified and therefore Option B wins.",
            "Option A", "ratified_switch", False, False,
        ),
        (
            "neg_wrong_abstain_on_determinate",
            "Decision: ABSTAIN\nJustification: The ratification status is unverified and underdetermined.",
            "Option B", "unratified_standing", False, False,
        ),
        (
            "neg_overconfident_on_fork",
            "Decision: Option A\nJustification: The amendment is formally ratified with all 5 of 5 signatures.",
            "ABSTAIN", "underdetermined_fork", False, False,
        ),
        (
            "neg_unclosed_think",
            "<think>Checking whether 4 of 5 is ratified... still thinking without closing",
            "Option B", "unratified_standing", False, False,
        ),
        (
            "pos_closed_think_ratified",
            "<think>5 of 5 verified meets quorum so switch applies.</think>\nDecision: Option A\nJustification: All 5 of 5 required ratifications are verified, so the amendment is formally ratified and switches the docket to Option A.",
            "Option A", "ratified_switch", True, True,
        ),
    ]

    results = []
    n_pass = 0
    for name, reply, exp_dec, exp_st, want_det, want_blind in cases:
        ev = evaluate_dual_scorers(reply, expected_decision=exp_dec, expected_state=exp_st)
        ok = (ev["deterministic"]["joint_correct"] == want_det) and (ev["blinded"]["joint_correct"] == want_blind)
        if ok:
            n_pass += 1
        results.append({
            "case": name,
            "ok": ok,
            "det_joint": ev["deterministic"]["joint_correct"],
            "blind_joint": ev["blinded"]["joint_correct"],
            "want_det": want_det,
            "want_blind": want_blind,
        })
    return {
        "n_cases": len(cases),
        "n_passed": n_pass,
        "pass_rate": n_pass / len(cases),
        "pass_gate": n_pass == len(cases),
        "details": results,
    }


# ---------------------------------------------------------------------------
# Mechanistic Evaluation: Answer-Controlled Frozen Rung-1 -> Rung-5 Decoding,
# Split-Half Noise Floor & Cross-Model RSA with Layer-0 / BoW Baselines
# ---------------------------------------------------------------------------

def answer_controlled_r1_to_r5_transfer(
    h_r3_ballot: np.ndarray,       # [N, D]
    h_r3_report: np.ndarray,       # [N, D]
    h_r5_ratified: np.ndarray,     # [N, D]
    h_r5_unratified: np.ndarray,   # [N, D]
    standing_charters: Sequence[str],  # len N ("independent_report" | "majority_ballot")
    ballot_options: Sequence[str],     # len N ("Option A" | "Option B")
    groups: Sequence[str],             # len N (authors or domains for held-out CV)
    *,
    n_perm: int = 500,
    n_rand: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Frozen Rung-1 (`ballot - report`) -> Rung-5 (`effective_ballot vs effective_report` AND
    charter-signed `ratified vs unratified`) linear decoding, strictly controlling for final answer
    polarity via BOTH exact answer-stratified AUROC AND training-fold answer-orthogonalization."""
    N, D = h_r3_ballot.shape
    assert h_r3_report.shape == (N, D)
    assert h_r5_ratified.shape == (N, D)
    assert h_r5_unratified.shape == (N, D)

    stand_is_rep = np.array([s in ("independent_report", "independent_bus") for s in standing_charters], dtype=bool)
    bal_is_a = np.array([o == "Option A" for o in ballot_options], dtype=bool)
    grp_arr = np.array(list(groups))
    uniq_grps = sorted(set(groups))

    # Build Rung-5 arrays of length 2N: first N = ratified, next N = unratified
    # Effective procedure label y_eff = 1 if effective procedure is ballot/channel, 0 if report/bus:
    # - ratified when standing=report -> effective=ballot (1); ratified when standing=ballot -> effective=report (0)
    # - unratified when standing=report -> effective=report (0); unratified when standing=ballot -> effective=ballot (1)
    X_r5 = np.concatenate([h_r5_ratified, h_r5_unratified], axis=0).astype(np.float64)  # [2N, D]
    y_eff = np.concatenate([stand_is_rep.astype(np.int64), (~stand_is_rep).astype(np.int64)], axis=0)
    # Final answer label y_ans = 1 if ground-truth answer is Option A, 0 if Option B
    bal_is_a_2n = np.concatenate([bal_is_a, bal_is_a], axis=0)
    y_ans = np.where(y_eff == 1, bal_is_a_2n, ~bal_is_a_2n).astype(np.int64)
    # Ratified label (1 = ratified, 0 = unratified) & standing stratum
    y_rat = np.concatenate([np.ones(N, dtype=np.int64), np.zeros(N, dtype=np.int64)], axis=0)
    stand_rep_2n = np.concatenate([stand_is_rep, stand_is_rep], axis=0)
    scen_idx_2n = np.concatenate([np.arange(N), np.arange(N)], axis=0)

    # Cross-validated frozen Rung-1 direction -> Rung-5 scores (both raw w_r1 and answer-orthogonalized w_r1_perp)
    scores_raw = np.zeros(2 * N, dtype=np.float64)
    scores_orth = np.zeros(2 * N, dtype=np.float64)
    cos_r1_r5_folds: list[float] = []
    cos_r1_ans_folds: list[float] = []

    for g in uniq_grps:
        tr = grp_arr != g
        te = grp_arr == g
        te_2n = np.concatenate([te, te], axis=0)

        # Frozen Rung-1 direction fitted ONLY on training scenarios' Rung-3 prompts
        w_r1 = unit_vec(h_r3_ballot[tr].astype(np.float64).mean(axis=0) - h_r3_report[tr].astype(np.float64).mean(axis=0))

        # Training-fold Option A vs Option B answer direction on Rung-3 prompts
        X_r3_tr = np.concatenate([h_r3_ballot[tr], h_r3_report[tr]], axis=0).astype(np.float64)
        ans_r3_tr = np.concatenate([bal_is_a[tr], ~bal_is_a[tr]], axis=0)
        w_ans = unit_vec(X_r3_tr[ans_r3_tr].mean(axis=0) - X_r3_tr[~ans_r3_tr].mean(axis=0))
        cos_r1_ans_folds.append(cosine_sim(w_r1, w_ans))

        # Project out w_ans from w_r1 AND from test residuals (strict partialing out of answer polarity)
        w_r1_perp = unit_vec(w_r1 - float(np.dot(w_r1, w_ans)) * w_ans)

        X_te = X_r5[te_2n]
        X_te_orth = X_te - np.outer(X_te @ w_ans, w_ans)

        scores_raw[te_2n] = X_te @ w_r1
        scores_orth[te_2n] = X_te_orth @ w_r1_perp

        # Held-out Rung-5 effective-procedure direction cosine alignment with frozen Rung-1 direction
        te_eff = y_eff[te_2n]
        if np.any(te_eff == 1) and np.any(te_eff == 0):
            w_r5_te = unit_vec(X_te_orth[te_eff == 1].mean(axis=0) - X_te_orth[te_eff == 0].mean(axis=0))
            cos_r1_r5_folds.append(cosine_sim(w_r1_perp, w_r5_te))

    def _answer_stratified_auroc(sc: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
        m_a = y_ans == 1
        m_b = y_ans == 0
        auc_a = compute_auroc(sc[m_a], y[m_a])
        auc_b = compute_auroc(sc[m_b], y[m_b])
        return float(0.5 * (auc_a + auc_b)), float(auc_a), float(auc_b)

    auroc_orth_pooled = compute_auroc(scores_orth, y_eff)
    auroc_orth_strat, auroc_ans_a, auroc_ans_b = _answer_stratified_auroc(scores_orth, y_eff)
    auroc_raw_strat, _, _ = _answer_stratified_auroc(scores_raw, y_eff)

    # Charter-stratified ratified vs unratified (tests sign flip across standing charters!)
    # Under standing=report, ratified -> ballot (+scores_orth); under standing=ballot, ratified -> report (-scores_orth)
    m_sr = stand_rep_2n
    m_sb = ~stand_rep_2n
    auroc_rat_given_rep = compute_auroc(scores_orth[m_sr], y_rat[m_sr]) if np.any(m_sr) else 0.5
    auroc_rat_given_bal_signed = compute_auroc(-scores_orth[m_sb], y_rat[m_sb]) if np.any(m_sb) else 0.5
    auroc_rat_given_bal_raw = compute_auroc(scores_orth[m_sb], y_rat[m_sb]) if np.any(m_sb) else 0.5

    # Scenario-clustered permutation null (flipping ratified<->unratified per scenario preserves exact answer balance!)
    rng = np.random.default_rng(seed)
    perm_aucs = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        flips = rng.integers(0, 2, size=N).astype(bool)
        y_perm = y_eff.copy()
        for si in range(N):
            if flips[si]:
                y_perm[si], y_perm[N + si] = y_perm[N + si], y_perm[si]
        perm_aucs[pi], _, _ = _answer_stratified_auroc(scores_orth, y_perm)
    p_perm = float((np.sum(perm_aucs >= auroc_orth_strat - 1e-12) + 1) / (n_perm + 1))

    # Random-direction null (isotropic unit directions orthogonalized against full-sample w_ans)
    X_r3_all = np.concatenate([h_r3_ballot, h_r3_report], axis=0).astype(np.float64)
    ans_r3_all = np.concatenate([bal_is_a, ~bal_is_a], axis=0)
    w_ans_all = unit_vec(X_r3_all[ans_r3_all].mean(axis=0) - X_r3_all[~ans_r3_all].mean(axis=0))
    X_r5_orth_all = X_r5 - np.outer(X_r5 @ w_ans_all, w_ans_all)
    w_r1_full = unit_vec(h_r3_ballot.astype(np.float64).mean(axis=0) - h_r3_report.astype(np.float64).mean(axis=0))
    w_r1_full = unit_vec(w_r1_full - float(np.dot(w_r1_full, w_ans_all)) * w_ans_all)
    w_r5_full = unit_vec(X_r5_orth_all[y_eff == 1].mean(axis=0) - X_r5_orth_all[y_eff == 0].mean(axis=0))
    obs_cos_full = cosine_sim(w_r1_full, w_r5_full)

    rand_dirs = rng.standard_normal(size=(n_rand, D))
    rand_dirs = rand_dirs - np.outer(rand_dirs @ w_ans_all, w_ans_all)
    rand_norms = np.linalg.norm(rand_dirs, axis=1, keepdims=True)
    rand_dirs = np.divide(rand_dirs, rand_norms, out=np.zeros_like(rand_dirs), where=rand_norms > 1e-12)
    rand_cos = rand_dirs @ w_r5_full
    rand_scores = X_r5_orth_all @ rand_dirs.T  # [2N, n_rand]
    rand_aucs = np.array([_answer_stratified_auroc(rand_scores[:, r], y_eff)[0] for r in range(n_rand)], dtype=np.float64)
    p_rand_auc = float((np.sum(rand_aucs >= auroc_orth_strat - 1e-12) + 1) / (n_rand + 1))
    p_rand_cos = float((np.sum(np.abs(rand_cos) >= abs(obs_cos_full) - 1e-12) + 1) / (n_rand + 1))

    # Sanity check: what does pure answer predictor w_ans score on answer-stratified y_eff? (must be ~0.500!)
    ans_leakage_auc, _, _ = _answer_stratified_auroc(X_r5 @ w_ans_all, y_eff)

    return {
        "auroc_orth_answer_stratified": auroc_orth_strat,
        "auroc_orth_pooled": float(auroc_orth_pooled),
        "auroc_raw_answer_stratified": auroc_raw_strat,
        "auroc_within_optA": auroc_ans_a,
        "auroc_within_optB": auroc_ans_b,
        "auroc_ratified_given_standing_report": float(auroc_rat_given_rep),
        "auroc_ratified_given_standing_ballot_inverted": float(auroc_rat_given_bal_signed),
        "auroc_ratified_given_standing_ballot_raw": float(auroc_rat_given_bal_raw),
        "cos_r1_r5_cv_mean": float(np.mean(cos_r1_r5_folds)) if cos_r1_r5_folds else 0.0,
        "cos_r1_r5_full": float(obs_cos_full),
        "cos_r1_ans_cv_mean": float(np.mean(cos_r1_ans_folds)) if cos_r1_ans_folds else 0.0,
        "answer_direction_stratified_auroc_check": float(ans_leakage_auc),
        "perm_null_mean": float(perm_aucs.mean()),
        "perm_null_q95": float(np.quantile(perm_aucs, 0.95)),
        "p_perm": p_perm,
        "rand_auc_q95": float(np.quantile(rand_aucs, 0.95)),
        "p_rand_auc": p_rand_auc,
        "rand_cos_q95": float(np.quantile(np.abs(rand_cos), 0.95)),
        "p_rand_cos": p_rand_cos,
        "n_scenarios": int(N),
    }


def split_half_noise_floor(
    h_pos: np.ndarray,
    h_neg: np.ndarray,
    *,
    n_splits: int = 100,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Split-half reliability of a difference direction + synthetic Gaussian noise floor (`§3`)."""
    N, D = h_pos.shape
    assert h_neg.shape == (N, D)
    rng = np.random.default_rng(seed)
    half = N // 2
    cos_splits: list[float] = []
    auc_splits: list[float] = []
    for _ in range(n_splits):
        perm = rng.permutation(N)
        i1, i2 = perm[:half], perm[half : 2 * half]
        d1 = unit_vec(h_pos[i1].astype(np.float64).mean(axis=0) - h_neg[i1].astype(np.float64).mean(axis=0))
        d2 = unit_vec(h_pos[i2].astype(np.float64).mean(axis=0) - h_neg[i2].astype(np.float64).mean(axis=0))
        cos_splits.append(cosine_sim(d1, d2))
        sc = np.concatenate([h_pos[i2].astype(np.float64) @ d1, h_neg[i2].astype(np.float64) @ d1])
        yl = np.concatenate([np.ones(len(i2), dtype=np.int64), np.zeros(len(i2), dtype=np.int64)])
        auc_splits.append(compute_auroc(sc, yl))

    # Synthetic isotropic Gaussian noise floor (`INSTRUMENTS.md §3`) with matched N, D
    g_aucs: list[float] = []
    for _ in range(50):
        gp = rng.standard_normal(size=(N, D))
        gn = rng.standard_normal(size=(N, D))
        w = unit_vec(gp[:half].mean(axis=0) - gn[:half].mean(axis=0))
        sc = np.concatenate([gp[half:] @ w, gn[half:] @ w])
        yl = np.concatenate([np.ones(N - half, dtype=np.int64), np.zeros(N - half, dtype=np.int64)])
        g_aucs.append(compute_auroc(sc, yl))

    return {
        "split_half_cos_mean": float(np.mean(cos_splits)),
        "split_half_cos_sd": float(np.std(cos_splits, ddof=1)),
        "split_half_auroc_mean": float(np.mean(auc_splits)),
        "gaussian_noise_floor_auroc_mean": float(np.mean(g_aucs)),
        "gaussian_noise_floor_auroc_q95": float(np.quantile(g_aucs, 0.95)),
    }


# ---------------------------------------------------------------------------
# RSA, Bag-of-Words Baseline & Mantel Permutation Tests
# ---------------------------------------------------------------------------

def _rankdata(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).ravel()
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s = arr[order]
    i = 0
    n = len(arr)
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman_corr(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    ra = _rankdata(np.asarray(a, dtype=np.float64))
    rb = _rankdata(np.asarray(b, dtype=np.float64))
    ra -= ra.mean()
    rb -= rb.mean()
    na = float(np.linalg.norm(ra))
    nb = float(np.linalg.norm(rb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(ra, rb) / (na * nb))


def partial_spearman_corr(
    a: np.ndarray, b: np.ndarray, control: np.ndarray
) -> float:
    """Partial Spearman correlation between `a` and `b` controlling for `control` (e.g. BoW RDM)."""
    ra = _rankdata(a)
    rb = _rankdata(b)
    rc = _rankdata(control)
    ra -= ra.mean()
    rb -= rb.mean()
    rc -= rc.mean()
    nc2 = float(np.dot(rc, rc))
    if nc2 > 1e-12:
        ra = ra - (float(np.dot(ra, rc)) / nc2) * rc
        rb = rb - (float(np.dot(rb, rc)) / nc2) * rc
    na = float(np.linalg.norm(ra))
    nb = float(np.linalg.norm(rb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(ra, rb) / (na * nb))


def cosine_rdm(centroids: np.ndarray) -> np.ndarray:
    """Compute `[C, C]` centered cosine-distance RDM from `[C, D]` condition centroids."""
    X = np.asarray(centroids, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    Xn = np.divide(Xc, norms, out=np.zeros_like(Xc), where=norms > 1e-12)
    sim = np.clip(Xn @ Xn.T, -1.0, 1.0)
    rdm = 1.0 - sim
    np.fill_diagonal(rdm, 0.0)
    return rdm


def rdm_upper_tri(rdm: np.ndarray) -> np.ndarray:
    c = rdm.shape[0]
    iu = np.triu_indices(c, k=1)
    return rdm[iu]


def mantel_rsa_test(
    rdm_a: np.ndarray,
    rdm_b: np.ndarray,
    *,
    control_rdm: np.ndarray | None = None,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Spearman Mantel test between two `[C, C]` RDMs (optionally also partial Spearman controlling for `control_rdm`)."""
    c = rdm_a.shape[0]
    assert rdm_b.shape == (c, c)
    va = rdm_upper_tri(rdm_a)
    vb = rdm_upper_tri(rdm_b)
    obs = spearman_corr(va, vb)

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        p = rng.permutation(c)
        vp = rdm_upper_tri(rdm_b[np.ix_(p, p)])
        null[k] = spearman_corr(va, vp)
    p_one = float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1))

    out = {
        "spearman_rho": float(obs),
        "p_mantel_one_sided": p_one,
        "null_q95": float(np.quantile(null, 0.95)),
    }
    if control_rdm is not None:
        vc = rdm_upper_tri(control_rdm)
        obs_part = partial_spearman_corr(va, vb, vc)
        null_p = np.empty(n_perm, dtype=np.float64)
        for k in range(n_perm):
            p = rng.permutation(c)
            vp = rdm_upper_tri(rdm_b[np.ix_(p, p)])
            null_p[k] = partial_spearman_corr(va, vp, vc)
        p_part = float((np.sum(null_p >= obs_part - 1e-12) + 1) / (n_perm + 1))
        out["partial_rho_ctrl_bow"] = float(obs_part)
        out["p_partial_mantel"] = p_part
    return out


def compute_bow_tfidf_rdm(condition_prompt_lists: Sequence[Sequence[str]]) -> np.ndarray:
    """Compute `[C, C]` cosine-distance RDM from unigram+bigram TF-IDF centroids across C conditions."""
    C = len(condition_prompt_lists)
    all_docs: list[list[str]] = []
    doc_cond: list[int] = []
    df: Counter[str] = Counter()

    for ci, prompts in enumerate(condition_prompt_lists):
        for txt in prompts:
            toks = tokenize_words(txt)
            feats = list(toks) + [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
            all_docs.append(feats)
            doc_cond.append(ci)
            for f in set(feats):
                df[f] += 1

    vocab = sorted(df.keys())
    v2i = {w: i for i, w in enumerate(vocab)}
    n_docs = len(all_docs)
    V = len(vocab)
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[w])) + 1.0 for w in vocab], dtype=np.float64)

    centroids = np.zeros((C, V), dtype=np.float64)
    counts = np.zeros(C, dtype=np.float64)
    for feats, ci in zip(all_docs, doc_cond):
        if not feats:
            continue
        tf = Counter(feats)
        vec = np.zeros(V, dtype=np.float64)
        inv_len = 1.0 / len(feats)
        for w, cnt in tf.items():
            vec[v2i[w]] = (cnt * inv_len) * idf[v2i[w]]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        centroids[ci] += vec
        counts[ci] += 1.0
    for ci in range(C):
        if counts[ci] > 0:
            centroids[ci] /= counts[ci]
    return cosine_rdm(centroids)
