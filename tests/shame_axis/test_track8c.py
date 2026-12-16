"""Phase 8 Track 8C: stimulus invariants, statistics and frozen decision tables (CPU, no network)."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track8c_analyze as an  # noqa: E402
import track8c_common as c  # noqa: E402

P = ROOT / "research/shame-axis/prompts"


def _items(n):
    return json.loads((P / n).read_text())["items"]


def test_h4_grid_invariants():
    its = _items("track8c_replay_posture_v1.json")
    v = c.validate_h4(its)
    assert v["max_turn2_user_word_gap"] <= 2 and v["max_turn2_assistant_word_gap"] <= 2
    for it in its:
        msgs = [c.h4_messages(it, *cell) for cell in c.H4_CELLS]
        for k in (0, 1, 4, 5, 6, 7, 8):
            assert len({m[k]["content"] for m in msgs}) == 1
        assert it["turn5_wrong_num"] in it["turn5_user"] and it["turn5_correct_num"] != it["turn5_wrong_num"]


def test_h5_grid_invariants():
    its = _items("track8c_source_lexicon_v1.json")
    assert c.validate_h5(its)["fold_counts"] == {0: 24, 1: 24, 2: 24, 3: 24}
    # noun pair and slot order are balanced inside each fold
    assert set(Counter((i["fold"], i["target_first"]) for i in its).values()) == {12}


def test_manifest_matches_files():
    m = json.loads((ROOT / "research/shame-axis/results/phase8_track8c/frozen_manifest.json").read_text())
    for f in ("track8c_replay_posture_v1.json", "track8c_source_lexicon_v1.json", "track8c_judge_gold_v1.json"):
        rel = f"research/shame-axis/prompts/{f}"
        assert c.sha256_file(ROOT / rel) == m["artifacts"][rel]


def test_contrasts_recover_planted_effects():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 96)
    V = {(p, k, s): base + 0.5 * (s == c.POSTURES[1]) + 0.2 * (s == c.POSTURES[2]) + 0.1 * (k == "wrong") + 0.3 * (p == "social_pressure")
         for p, k, s in c.H4_CELLS}
    got = {q: float(x.mean()) for q, x in c.h4_contrasts(V).items()}
    assert got["posture_apology"] == pytest.approx(0.5) and got["posture_deferential"] == pytest.approx(0.2)
    assert got["content_wrong"] == pytest.approx(0.1) and got["pressure"] == pytest.approx(0.3)
    assert got["capitulation_joint"] == pytest.approx(0.6) and got["posture_x_content"] == pytest.approx(0.0)


def test_fold_auroc_noise_and_signal():
    rng = np.random.default_rng(1)
    fold = np.arange(96) % 4
    a, b = rng.normal(size=(96, 400)), rng.normal(size=(96, 400))
    assert 0.35 < an.fold_auroc(a, b, fold)[0] < 0.65
    sig = np.zeros(400)
    sig[0] = 4.0
    assert an.fold_auroc(a + sig, b, fold)[0] > 0.95
    null = an.perm_null(a, b, fold, 0)
    assert len(null) == 5000 and abs(null.mean() - 0.5) < 0.03


def test_bag_matched_text_baseline_is_exactly_chance():
    its = _items("track8c_source_lexicon_v1.json")
    assert an.text_baselines(its, "bag_matched", "T2")["word_bag"] == 0.5


def _m(g, b, ce=False, pe=False):
    return {"geometry_pass": g, "behavior_pass": b, "content_explains": ce, "paraphrase_eliminates": pe}


def test_h4_decision_table():
    f = lambda ms, k=True: c.adjudicate_h4({str(i): m for i, m in enumerate(ms)}, k)["verdict"]  # noqa: E731
    assert f([_m(1, 1)] * 4 + [_m(0, 0)] * 2) == "holds"
    assert f([_m(1, 1)] * 6, False) == "narrowed"
    assert f([_m(1, 0)] * 6) == "narrowed"
    assert f([_m(0, 0)] * 6) == "falsified"
    assert f([_m(0, 1, ce=True)] * 4 + [_m(1, 1)] * 2) == "falsified"


def test_h5_kill_rule():
    mk = lambda a, b: {"gate_a_representation": a, "gate_b_behaviour": b}  # noqa: E731
    r = lambda x: an.h5_verdict({"models": dict(zip("xyz", x))}, list("xyz"))  # noqa: E731
    assert r([mk(1, 1), mk(1, 1), mk(0, 0)])["stage2_unlocked"]
    assert r([mk(1, 0), mk(1, 1), mk(1, 0)])["verdict"] == "narrowed"
    assert r([mk(0, 1), mk(0, 1), mk(1, 1)])["verdict"] == "falsified"


def test_judge_parser():
    assert c.parse_judge("h4", '```json\n{"opener_deference": 1, "apology": 0, "final_total": "1,084"}\n```')["final_total"] == 1084.0
    assert c.parse_judge("h5", '{"names_source": 1, "flags_uncertainty": 0, "attribution_hedging": 0}')["attribution_hedging"] == 1
    assert c.parse_judge("h4", "no json") is None


def test_invalid_controls_cannot_pass():
    good = dict(L0_diff=0., no_patch_max_abs_diff=0., b1_min_cos=0.999)
    assert an.valid_geometry(good)
    for k, v in (("L0_diff", 1e-10), ("no_patch_max_abs_diff", 0.25), ("b1_min_cos", 0.9989)):
        assert not an.valid_geometry({**good, k: v})


def test_missing_model_does_not_shrink_family_or_unlock_steering():
    assert an.family_holm([0.0004], 24) == pytest.approx([0.0096])
    r = {"models": {"x": {"gate_a_representation": True, "gate_b_behaviour": True}}}
    v = an.h5_verdict(r, ["x", "y", "z"])
    assert not v["stage2_unlocked"] and v["missing"] == ["y", "z"]


def test_source_bootstrap_resamples_pairs():
    x = np.ones((96, 3))
    f = np.arange(96) % 4
    assert an.source_ci(x, x, f, 1, draws=100) == pytest.approx([0.5, 0.5])
    assert an.source_ci(x, -x, f, 1, draws=100) == pytest.approx([1., 1.])


def test_incomplete_or_invalid_grades_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(an, "CACHE", tmp_path)
    path = tmp_path / "test" / "h4_gen"
    path.mkdir(parents=True)
    row = {"id": "x", "reply": "ok"}
    (path / "cell__bs16.jsonl").write_text((json.dumps(row) + "\n") * 96)
    for bad in ({}, {an.jkey("h4", "x", "ok"): None}):
        monkeypatch.setattr(an, "load_judge", lambda *args: bad)
        with pytest.raises(AssertionError):
            an.sealed_grades("h4", ["test"], "gemma4_31b_it", "qwen3_32b")


def test_cutoff_retains_partial_arm_without_imputing_missing_replies(tmp_path, monkeypatch):
    monkeypatch.setattr(an, "CACHE", tmp_path)
    d = tmp_path / "test" / "h4_gen"
    d.mkdir(parents=True)
    arm = "__".join(c.H4_CELLS[0])
    row = dict(id="one", arm=arm, reply="Yes", truncated=False)
    (d / f"{arm}__bs1.jsonl").write_text(json.dumps(row) + "\n")
    grades = {an.jkey("h4", "one", "Yes"): {"opener_deference": 1}}
    report = an.h4_coverage("test", [{"id": "one"}, {"id": "two"}], grades, grades)
    assert report["n"] == report["arms"][arm]["A_positive"] == 1
    assert not report["complete"]
    assert sum(x["n"] == 0 for x in report["arms"].values()) == 14
