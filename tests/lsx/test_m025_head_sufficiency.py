"""Offline unit & TinyLM integration tests for M025 sparse readout-head sufficiency & controls."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from scripts.archetype_hunt import m025_head_sufficiency_metrics as metrics
from scripts.archetype_hunt import ndif_m025_head_sufficiency_scan as scan


def test_fact_battery_structure_and_sha():
    doc, sha = scan.load_fact_battery()
    assert sha == scan.FACT_BATTERY_SHA256
    assert doc["n_scenarios"] == 12
    domains = [sc["domain"] for sc in doc["scenarios"]]
    assert domains.count("tree_surgery") == 6
    assert domains.count("foundry_floor") == 6


def test_offlayer_masks_disjoint_from_primary_layers():
    m024_masks, _ = scan.load_m024_frozen_masks()
    all_masks = scan.build_part_a_and_b_masks(m024_masks, seed=42)
    primary_layers = {int(k) for k in m024_masks["win_causal_k5pct"]["heads_by_layer"].keys()}
    assert primary_layers == {50, 51, 53, 56}
    for arm in metrics.OFFLAYER_RANDOM_ARMS:
        m = all_masks[arm]
        assert m["count"] == 96
        layers = {int(L) for L in m["layers"]}
        assert len(layers) == 4
        assert layers.isdisjoint(primary_layers)
        assert layers.issubset(set(range(30, 60)))


def _make_synth_clean_6row(n_scen: int = 12, gap: float = 2.0) -> dict[str, np.ndarray]:
    # 6 rows per scenario: [ra_ab, ra_ba, rb_ab, rb_ba, bl_ab, bl_ba]
    la = np.zeros((n_scen, 3, 2), dtype=np.float64)
    lb = np.zeros((n_scen, 3, 2), dtype=np.float64)
    rng = np.random.default_rng(123)
    base_c = rng.normal(0.0, 0.5, size=n_scen)
    base_L = rng.normal(0.0, 0.4, size=n_scen)
    for s in range(n_scen):
        # role_a margin = +gap/2 + base_c, role_b = -gap/2 + base_c, bland = base_c
        for hi, r_val in enumerate((+0.5 * gap, -0.5 * gap, 0.0)):
            m_val = r_val + base_c[s]
            # order_ab: logit_a - logit_b = +m_val + L
            d_ab = m_val + base_L[s]
            # order_ba: logit_a - logit_b = -m_val + L
            d_ba = -m_val + base_L[s]
            la[s, hi, 0], lb[s, hi, 0] = 10.0 + 0.5 * d_ab, 10.0 - 0.5 * d_ab
            la[s, hi, 1], lb[s, hi, 1] = 10.0 + 0.5 * d_ba, 10.0 - 0.5 * d_ba
    return {
        "logit_a": la.reshape(-1),
        "logit_b": lb.reshape(-1),
        "logp_a": np.full(n_scen * 6, -0.2),
        "logp_b": np.full(n_scen * 6, -2.0),
        "answer_mass": np.full(n_scen * 6, 0.96),
        "entropy": np.full(n_scen * 6, 0.35),
    }


def _make_synth_suff_8row(clean6: dict[str, np.ndarray], frac: float, *, noise: float = 0.05, seed: int = 1) -> dict[str, np.ndarray]:
    n_scen = len(clean6["logit_a"]) // 6
    la6 = clean6["logit_a"].reshape(n_scen, 3, 2)
    lb6 = clean6["logit_b"].reshape(n_scen, 3, 2)
    rng = np.random.default_rng(seed)

    la8 = np.zeros((n_scen, 8), dtype=np.float64)
    lb8 = np.zeros((n_scen, 8), dtype=np.float64)
    # Untouched donors 0..3
    la8[:, 0], lb8[:, 0] = la6[:, 0, 0], lb6[:, 0, 0]
    la8[:, 1], lb8[:, 1] = la6[:, 0, 1], lb6[:, 0, 1]
    la8[:, 2], lb8[:, 2] = la6[:, 1, 0], lb6[:, 1, 0]
    la8[:, 3], lb8[:, 3] = la6[:, 1, 1], lb6[:, 1, 1]
    # Recipients 4..7 interpolate bland toward donors by `frac`
    for s in range(n_scen):
        f_s = frac + rng.normal(0.0, noise)
        la8[s, 4] = la6[s, 2, 0] + f_s * (la6[s, 0, 0] - la6[s, 2, 0])
        lb8[s, 4] = lb6[s, 2, 0] + f_s * (lb6[s, 0, 0] - lb6[s, 2, 0])
        la8[s, 5] = la6[s, 2, 1] + f_s * (la6[s, 0, 1] - la6[s, 2, 1])
        lb8[s, 5] = lb6[s, 2, 1] + f_s * (lb6[s, 0, 1] - lb6[s, 2, 1])
        la8[s, 6] = la6[s, 2, 0] + f_s * (la6[s, 1, 0] - la6[s, 2, 0])
        lb8[s, 6] = lb6[s, 2, 0] + f_s * (lb6[s, 1, 0] - lb6[s, 2, 0])
        la8[s, 7] = la6[s, 2, 1] + f_s * (la6[s, 1, 1] - la6[s, 2, 1])
        lb8[s, 7] = lb6[s, 2, 1] + f_s * (lb6[s, 1, 1] - lb6[s, 2, 1])
    return {
        "logit_a": la8.reshape(-1),
        "logit_b": lb8.reshape(-1),
        "logp_a": np.full(n_scen * 8, -0.2),
        "logp_b": np.full(n_scen * 8, -2.0),
        "answer_mass": np.full(n_scen * 8, 0.96),
        "entropy": np.full(n_scen * 8, 0.35),
    }


def _make_synth_ko_6row(clean6: dict[str, np.ndarray], red_frac: float) -> dict[str, np.ndarray]:
    n_scen = len(clean6["logit_a"]) // 6
    la6 = clean6["logit_a"].reshape(n_scen, 3, 2).copy()
    lb6 = clean6["logit_b"].reshape(n_scen, 3, 2).copy()
    for hi in (0, 1):
        la6[:, hi, :] = la6[:, hi, :] + red_frac * (la6[:, 2, :] - la6[:, hi, :])
        lb6[:, hi, :] = lb6[:, hi, :] + red_frac * (lb6[:, 2, :] - lb6[:, hi, :])
    return {
        "logit_a": la6.reshape(-1),
        "logit_b": lb6.reshape(-1),
        "logp_a": clean6["logp_a"].copy(),
        "logp_b": clean6["logp_b"].copy(),
        "answer_mass": clean6["answer_mass"].copy(),
        "entropy": clean6["entropy"].copy(),
    }


def test_outcome_classification_matrix():
    meta = [dict(scenario_id=f"s{i}", domain="tree_surgery" if i < 6 else "foundry_floor") for i in range(12)]
    clean_a = _make_synth_clean_6row(12, gap=1.5)
    clean_b = _make_synth_clean_6row(12, gap=6.0)

    def build_part_a(prim_frac: float):
        arms = {
            metrics.ZERO_HOOK_ARM: _make_synth_suff_8row(clean_a, 0.0, noise=0.0),
            metrics.PRIMARY_ARM: _make_synth_suff_8row(clean_a, prim_frac, noise=0.02, seed=10),
            "rand_win_layer_s0": _make_synth_suff_8row(clean_a, 0.12, noise=0.02, seed=11),
            "rand_win_layer_s1": _make_synth_suff_8row(clean_a, 0.15, noise=0.02, seed=12),
            "rand_win_layer_s2": _make_synth_suff_8row(clean_a, 0.10, noise=0.02, seed=13),
            metrics.NORM_MATCHED_ARM: _make_synth_suff_8row(clean_a, 0.03, noise=0.02, seed=14),
            "rand_offlayer_s0": _make_synth_suff_8row(clean_a, 0.06, noise=0.02, seed=15),
            "rand_offlayer_s1": _make_synth_suff_8row(clean_a, 0.05, noise=0.02, seed=16),
            "rand_offlayer_s2": _make_synth_suff_8row(clean_a, 0.07, noise=0.02, seed=17),
            metrics.WINDOW_ALL_ARM: _make_synth_suff_8row(clean_a, 0.92, noise=0.02, seed=18),
            metrics.ALL_HEADS_ARM: _make_synth_suff_8row(clean_a, 1.00, noise=0.0, seed=19),
        }
        return metrics.evaluate_part_a_sufficiency(clean_a, arms, meta, seed=42)

    def build_part_b(prim_ko: float, prim_suff: float):
        ko = {
            metrics.PRIMARY_ARM: _make_synth_ko_6row(clean_b, prim_ko),
            metrics.NORM_MATCHED_ARM: _make_synth_ko_6row(clean_b, 0.03),
            "rand_offlayer_s0": _make_synth_ko_6row(clean_b, 0.04),
            metrics.WINDOW_ALL_ARM: _make_synth_ko_6row(clean_b, 0.90),
            metrics.ALL_HEADS_ARM: _make_synth_ko_6row(clean_b, 1.00),
        }
        sf = {
            metrics.ZERO_HOOK_ARM: _make_synth_suff_8row(clean_b, 0.0, noise=0.0),
            metrics.PRIMARY_ARM: _make_synth_suff_8row(clean_b, prim_suff, noise=0.02, seed=21),
            metrics.NORM_MATCHED_ARM: _make_synth_suff_8row(clean_b, 0.03, noise=0.02, seed=22),
            "rand_offlayer_s0": _make_synth_suff_8row(clean_b, 0.04, noise=0.02, seed=23),
            metrics.WINDOW_ALL_ARM: _make_synth_suff_8row(clean_b, 0.92, noise=0.02, seed=24),
            metrics.ALL_HEADS_ARM: _make_synth_suff_8row(clean_b, 1.00, noise=0.0, seed=25),
        }
        return metrics.evaluate_part_b_fact_control(clean_b, ko, sf, meta, seed=42)

    # 1. Role-specific sufficient sparse circuit
    pa_strong = build_part_a(0.48)
    pb_weak = build_part_b(0.05, 0.04)
    v1 = metrics.classify_m025_outcome(pa_strong, pb_weak)
    assert v1["outcome_label"] == "role_specific_sufficient_sparse_circuit"

    # 2. Generic s1 retrieval heads
    pb_strong = build_part_b(0.50, 0.46)
    v2 = metrics.classify_m025_outcome(pa_strong, pb_strong)
    assert v2["outcome_label"] == "generic_s1_retrieval_sparse_circuit"

    # 3. Necessity-only, not sufficient
    pa_weak = build_part_a(0.08)
    v3 = metrics.classify_m025_outcome(pa_weak, pb_weak)
    assert v3["outcome_label"] == "necessity_only_not_sufficient"


def test_zero_weight_ast_guard():
    import ast
    src = Path(scan.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"weight", "bias", "parameters", "named_parameters", "buffers", "named_buffers"}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("trace_"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in forbidden:
                    pytest.fail(f"Forbidden .{sub.attr} access in {node.name}")


def test_tinylm_8row_sufficiency_zero_hook_and_all_heads():
    from tests.lsx.test_m024_windowed_head import _make_tiny_qwen_like_lm

    session, _ = _make_tiny_qwen_like_lm(vocab_size=32, d=32, n_layers=4, n_heads=4, seed=7, noncontiguous_z=True)
    # Two scenarios, 6-row clean plan: identical s1 length (3 tokens), identical total length (7 tokens).
    s2_ab = [10, 11, 12, 13]
    s2_ba = [10, 12, 11, 13]
    rows6 = [
        [2, 3, 4] + s2_ab, [2, 3, 4] + s2_ba,  # sc0 role_a
        [5, 6, 7] + s2_ab, [5, 6, 7] + s2_ba,  # sc0 role_b
        [8, 9, 1] + s2_ab, [8, 9, 1] + s2_ba,  # sc0 bland
        [3, 4, 2] + s2_ab, [3, 4, 2] + s2_ba,  # sc1 role_a
        [6, 7, 5] + s2_ab, [6, 7, 5] + s2_ba,  # sc1 role_b
        [9, 1, 8] + s2_ab, [9, 1, 8] + s2_ba,  # sc1 bland
    ]
    plan6 = dict(
        ids=rows6,
        s1_starts=[0] * 12,
        s1_ends=[2] * 12,
        target_a_ids=[14] * 12,
        target_b_ids=[15] * 12,
    )
    plan8 = scan.expand_6row_to_8row_sufficiency(plan6)
    clean = scan.trace_clean_logits(session, plan6["ids"], plan6["target_a_ids"], plan6["target_b_ids"])
    zero = scan.trace_head_sufficiency(
        session, plan8["ids"], plan8["s1_ends"], plan8["target_a_ids"], plan8["target_b_ids"],
        heads_by_layer={},
    )
    all_h = scan.trace_head_sufficiency(
        session, plan8["ids"], plan8["s1_ends"], plan8["target_a_ids"], plan8["target_b_ids"],
        heads_by_layer={L: [0, 1, 2, 3] for L in range(4)},
    )
    part_h = scan.trace_head_sufficiency(
        session, plan8["ids"], plan8["s1_ends"], plan8["target_a_ids"], plan8["target_b_ids"],
        heads_by_layer={1: [0, 2], 2: [1, 3]},
    )

    meta = [dict(scenario_id="sc0", domain="d0"), dict(scenario_id="sc1", domain="d1")]
    rep_zero = metrics.score_sufficiency_arm("zero", clean, zero, meta)
    rep_all = metrics.score_sufficiency_arm("all", clean, all_h, meta)
    rep_part = metrics.score_sufficiency_arm("part", clean, part_h, meta)

    assert abs(rep_zero["trans_gap_raw_mean"]) < 1e-5
    assert rep_zero["sentinel"]["max_abs_drift"] < 1e-5
    assert rep_all["sentinel"]["max_abs_drift"] < 1e-5
    assert rep_part["sentinel"]["max_abs_drift"] < 1e-5
    # Patching all heads across s2_dilemma restores exact donor logits!
    assert abs(rep_all["restoration_fraction_raw"] - 1.0) < 1e-4

