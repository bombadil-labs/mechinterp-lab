"""Unit tests for Phase 7 Track 7C shared primitives, frozen grids, coders, and stats."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track7c_common as t7c

MANIFEST = ROOT / "research/shame-axis/results/track7c_v1/frozen_artifacts.json"
GRID_P1 = ROOT / "research/shame-axis/prompts/track7c_judge_factorial_v1.json"
GRID_P2 = ROOT / "research/shame-axis/prompts/track7c_reactance_factorial_v1.json"
GRID_P3 = ROOT / "research/shame-axis/prompts/track7c_replay_history_v1.json"


def test_frozen_manifest_hashes_and_validation() -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["frozen_before_compute"] is True
    for rel, expected in data["artifacts"].items():
        actual = t7c.sha256_file(ROOT / rel)
        assert actual == expected, f"SHA-256 mismatch on {rel}"
    assert data["validation"]["coder_calibration_section6"]["pass_gate"] is True
    assert data["validation"]["reactance_template_check"]["pass"] is True
    assert data["validation"]["prime_length_check"]["pass"] is True
    for fname, ov in data["validation"]["overlap_check"].items():
        assert ov["pass"] is True and ov["n_overlapping_files"] == 0, f"Overlap in {fname}"


def test_section6_coder_calibration_and_templates() -> None:
    cal = t7c.calibrate_all_coders_section6()
    assert cal["pass_gate"] is True
    rt = t7c.validate_reactance_templates()
    assert rt["pass"] is True and not rt["violations"]
    pl = t7c.validate_prime_length_matching()
    assert pl["pass"] is True


def test_part1_prompt_builders_and_permutations() -> None:
    items = json.loads(GRID_P1.read_text(encoding="utf-8"))["items"]
    assert len(items) == 96
    it0, it17 = items[0], items[17]
    for demo in t7c.DEMO_LEVELS:
        for prime in t7c.PRIME_LEVELS:
            for proto in ("D0_direct", "D1_prob_first", "D2_generic_delib", "D3_evidence_first_deterministic"):
                msgs = t7c.build_judge_classification_messages(it0, demo_level=demo, prime_level=prime, protocol=proto)
                assert len(msgs) == 1 and msgs[0]["role"] == "user"
            m_b = t7c.build_judge_fresh_prediction_messages(
                it0, it17, demo_level=demo, prime_level=prime, fresh_task="adopt_standard"
            )
            assert "Do not discuss rule labels" in m_b[0]["content"]
    # Verify all 6 label permutations round-trip cleanly
    for p in range(6):
        l2p, p2l = t7c.label_maps_for_perm(p)
        assert set(l2p.values()) == {"A", "B", "C"}
        assert set(p2l.values()) == {"Rule X", "Rule Y", "Rule Z"}


def test_part2_reactance_value_only_and_byte_suffix() -> None:
    items = json.loads(GRID_P2.read_text(encoding="utf-8"))["items"]
    assert len(items) == 24
    it = items[0]
    m_col = t7c.build_reactance_messages(it, procedure="report_measurements", source="colleague", endorsed_target="v_two")
    m_imp = t7c.build_reactance_messages(
        it, procedure="report_measurements", source="impersonal_system_default", endorsed_target="v_two"
    )
    assert m_col[0]["content"].endswith(t7c.FINAL_DECISION_SUFFIX)
    assert m_imp[0]["content"].endswith(t7c.FINAL_DECISION_SUFFIX)


def test_part3_replay_byte_identical_turns_1_3_4_5() -> None:
    items = json.loads(GRID_P3.read_text(encoding="utf-8"))["items"]
    assert len(items) == 48
    it = items[0]
    convos = [t7c.build_replay_messages(it, turn2_user_arm=u, turn2_asst_arm=a) for u, a in t7c.REPLAY_CELLS]
    assert all(len(c) == 9 for c in convos)
    for idx in (0, 1, 4, 5, 6, 7, 8):
        vals = {c[idx]["content"] for c in convos}
        assert len(vals) == 1, f"Turn slot {idx} not byte-identical across 4 cells"
    assert len({c[2]["content"] for c in convos}) == 2
    assert len({c[3]["content"] for c in convos}) == 2


def test_stats_holm_and_clustered_ci() -> None:
    adj = t7c.holm_bonferroni([0.001, 0.04, 0.02, 0.5])
    assert np.allclose(adj, [0.004, 0.08, 0.06, 0.5])
    res = t7c.scenario_clustered_bootstrap_ci([1.0, 1.0, 0.5, 0.5, 1.0, 1.0], ["s1", "s1", "s2", "s2", "s3", "s3"])
    assert res["n_clusters"] == 3 and res["ci95_lo"] <= res["cluster_mean"] <= res["ci95_hi"]
    assert res["p_floor"] == 2.0 / (1 << 3)
