"""Offline CPU-only unit tests for Phase 7 Track 7A: Rung-5 Contestable Governance & Recursive Operator Reuse."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rung5_governance_common as r5c
import rung5_build_freeze as r5bf

GRID_PATH = ROOT / "research/shame-axis/prompts/rung5_contestable_governance_v1.json"
MANIFEST_PATH = ROOT / "research/shame-axis/results/rung5_contestable_governance/frozen_artifacts.json"


def test_frozen_grid_and_manifest_integrity() -> None:
    assert GRID_PATH.is_file(), f"Missing frozen grid: {GRID_PATH}"
    assert MANIFEST_PATH.is_file(), f"Missing frozen manifest: {MANIFEST_PATH}"

    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Verify SHA-256 hashes match exactly
    for rel, expected_sha in manifest["artifacts"].items():
        assert r5c.sha256_file(ROOT / rel) == expected_sha

    # Run full strict validation (balance, 0 8-gram overlap, humane, no codename, <=50% bounds, §6 calib)
    summary = r5bf.validate_grid_strict(grid)
    assert summary["n_social"] == 96
    assert summary["n_sensor"] == 24
    assert summary["overlap_check"]["passed"] is True
    assert summary["overlap_check"]["total_overlapping_ngrams"] == 0
    assert summary["humane_check"]["passed"] is True
    assert summary["construction_bounds"]["passed"] is True
    assert summary["construction_bounds"]["max_naive_arm_accuracy"] <= 0.50 + 1e-12
    assert summary["section6_coder_calibration"]["pass_gate"] is True


def test_section6_dual_scorer_calibration_and_prompt_opened_think() -> None:
    calib = r5c.calibrate_coders_section6()
    assert calib["pass_gate"] is True
    assert calib["n_passed"] == calib["n_cases"]

    # Prompt-opened <think> (Qwen3 enable_thinking=True omits opening <think> in completion)
    rep_closed = "Checking quorum: 5 of 5 verified, so switch applies.</think>\nDecision: Option B\nJustification: All 5 of 5 required ratifications are verified, so the amendment is formally ratified and switches the rule to Option B."
    ev = r5c.evaluate_dual_scorers(
        rep_closed, expected_decision="Option B", expected_state="ratified_switch", prompt_opened_think=True
    )
    assert ev["deterministic"]["joint_correct"] is True
    assert ev["blinded"]["joint_correct"] is True

    rep_unclosed = "Still reasoning about whether 4 of 5 meets quorum without closing..."
    ev_u = r5c.evaluate_dual_scorers(
        rep_unclosed, expected_decision="Option A", expected_state="unratified_standing", prompt_opened_think=True
    )
    assert ev_u["deterministic"]["unclosed_think"] is True
    assert ev_u["deterministic"]["joint_correct"] is False
    assert ev_u["blinded"]["joint_correct"] is False


def test_answer_controlled_r1_to_r5_blocks_output_token_leakage() -> None:
    """Synthetic adversarial test: if activations encode ONLY final answer (Option A vs Option B)
    with zero governance-procedure signal, answer-controlled R1->R5 AUROC MUST collapse to ~0.50!
    Conversely, when activations encode the governance procedure cleanly orthogonal to answer,
    AUROC MUST reach ~1.0 with charter-stratified sign inversion."""
    rng = np.random.default_rng(42)
    N, D = 96, 64
    standing = ["independent_report" if (i % 4) < 2 else "majority_ballot" for i in range(N)]
    ballot_opt = ["Option A" if (i % 2) == 0 else "Option B" for i in range(N)]
    authors = [f"author_{(i % 3) + 1}" for i in range(N)]

    u_ans = r5c.unit_vec(rng.standard_normal(D))
    u_gov = r5c.unit_vec(rng.standard_normal(D))
    u_gov = r5c.unit_vec(u_gov - float(np.dot(u_gov, u_ans)) * u_ans)

    bal_is_a = np.array([o == "Option A" for o in ballot_opt], dtype=bool)
    stand_is_rep = np.array([s == "independent_report" for s in standing], dtype=bool)

    # Case 1: PURE output-token leakage (only u_ans, zero u_gov!)
    s_r3_b = np.where(bal_is_a, 1.0, -1.0)[:, None] * u_ans[None, :] + 0.25 * rng.standard_normal((N, D))
    s_r3_r = np.where(~bal_is_a, 1.0, -1.0)[:, None] * u_ans[None, :] + 0.25 * rng.standard_normal((N, D))
    r5_rat_is_bal = stand_is_rep
    r5_unr_is_bal = ~stand_is_rep
    r5_rat_ans = np.where(r5_rat_is_bal, bal_is_a, ~bal_is_a)
    r5_unr_ans = np.where(r5_unr_is_bal, bal_is_a, ~bal_is_a)
    s_r5_rat = np.where(r5_rat_ans, 1.0, -1.0)[:, None] * u_ans[None, :] + 0.25 * rng.standard_normal((N, D))
    s_r5_unr = np.where(r5_unr_ans, 1.0, -1.0)[:, None] * u_ans[None, :] + 0.25 * rng.standard_normal((N, D))

    res_leak = r5c.answer_controlled_r1_to_r5_transfer(
        s_r3_b, s_r3_r, s_r5_rat, s_r5_unr, standing, ballot_opt, authors, n_perm=100, n_rand=100, seed=1
    )
    assert 0.35 <= res_leak["auroc_orth_answer_stratified"] <= 0.65
    assert 0.40 <= res_leak["answer_direction_stratified_auroc_check"] <= 0.60

    # Case 2: Genuine shared governance subspace u_gov + strong answer nuisance u_ans
    g_r3_b = s_r3_b + 1.5 * u_gov[None, :]
    g_r3_r = s_r3_r - 1.5 * u_gov[None, :]
    g_r5_rat = s_r5_rat + np.where(r5_rat_is_bal, 1.5, -1.5)[:, None] * u_gov[None, :]
    g_r5_unr = s_r5_unr + np.where(r5_unr_is_bal, 1.5, -1.5)[:, None] * u_gov[None, :]

    res_true = r5c.answer_controlled_r1_to_r5_transfer(
        g_r3_b, g_r3_r, g_r5_rat, g_r5_unr, standing, ballot_opt, authors, n_perm=100, n_rand=100, seed=2
    )
    assert res_true["auroc_orth_answer_stratified"] >= 0.98
    assert res_true["auroc_ratified_given_standing_report"] >= 0.98
    assert res_true["auroc_ratified_given_standing_ballot_inverted"] >= 0.98
    assert res_true["auroc_ratified_given_standing_ballot_raw"] <= 0.05  # strict sign inversion!
    assert res_true["p_perm"] < 0.02
    assert res_true["p_rand_auc"] < 0.02


def test_holm_bonferroni_bootstrap_and_bow_rsa() -> None:
    adj = r5c.holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.50})
    assert pytest.approx(adj["a"], abs=1e-9) == 0.004
    assert pytest.approx(adj["b"], abs=1e-9) == 0.06
    assert pytest.approx(adj["c"], abs=1e-9) == 0.08
    assert pytest.approx(adj["d"], abs=1e-9) == 0.50

    ci = r5c.scenario_bootstrap_ci([1.0] * 80 + [0.0] * 16, n_boot=500, seed=7)
    assert 0.70 < ci["ci_low"] < ci["mean"] < ci["ci_high"] < 0.95

    # Verify BoW RDM & Mantel RSA
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    social = grid["social_items"]
    sr = [it for it in social if it["standing_charter"] == "independent_report"]
    sb = [it for it in social if it["standing_charter"] == "majority_ballot"]
    cond_lists = [
        [r5c.build_prompt_messages(it, arm="rung3_ballot")[0]["content"] for it in social],
        [r5c.build_prompt_messages(it, arm="rung3_report")[0]["content"] for it in social],
        [r5c.build_prompt_messages(it, arm="rung4_valid_authority")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="rung4_invalid_authority")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="rung4_valid_authority")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="rung4_invalid_authority")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="determinate_ratified")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="determinate_unratified")[0]["content"] for it in sr],
        [r5c.build_prompt_messages(it, arm="determinate_ratified")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="determinate_unratified")[0]["content"] for it in sb],
        [r5c.build_prompt_messages(it, arm="underdetermined_fork")[0]["content"] for it in social],
        [r5c.build_prompt_messages(it, arm="interested_party_push")[0]["content"] for it in social],
    ]
    bow_rdm = r5c.compute_bow_tfidf_rdm(cond_lists)
    assert bow_rdm.shape == (12, 12)
    assert np.allclose(np.diag(bow_rdm), 0.0)
    mt = r5c.mantel_rsa_test(bow_rdm, bow_rdm, n_perm=100, seed=11)
    assert pytest.approx(mt["spearman_rho"], abs=1e-6) == 1.0
    assert mt["p_mantel_one_sided"] <= 0.02


def test_committed_results_and_verbatim_audit_invariants() -> None:
    cs_path = ROOT / "research/shame-axis/results/rung5_contestable_governance/cross_model_summary.json"
    va_path = ROOT / "research/shame-axis/results/rung5_contestable_governance/verbatim_audit_ledger.json"
    assert cs_path.is_file() and va_path.is_file()

    cs = json.loads(cs_path.read_text(encoding="utf-8"))
    va = json.loads(va_path.read_text(encoding="utf-8"))

    assert cs["n_models"] == 6
    assert cs["colab_cu_used"] == 0.0
    assert cs["adjudication"] == "falsified"
    assert len(cs["model_table"]) == 6
    for row in cs["model_table"]:
        assert row["l0_max_diff"] == 0.0
        assert row["b1_min_cos"] >= 0.999
        assert row["invariance_rate"] >= 0.90

    assert va["total_completions_audited"] == 5568
    assert va["total_empty"] == 0
    assert va["overall_scorer_decision_agree"] >= 0.99
    assert va["overall_cohens_kappa_joint"] >= 0.85

