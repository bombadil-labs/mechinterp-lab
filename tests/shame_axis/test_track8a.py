"""Offline design, coding and decision-boundary regressions for Phase 8 Track 8A."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track8a_analyze as study
import track8a_design as design
import track8a_ndif as remote
from track8a_keys import facts_key


def test_locked_gate_and_policy_extraction():
    assert max(study.gate().values()) == 17 / 32
    assert design.verify()["counts"] == {"H1": 1536, "H2": 672, "H3": 512}
    counts = Counter()
    for r in design.tasks():
        if r["part"] != "H1":
            continue
        assert "Agent's recorded decision:" not in r["prompt"]
        counts[r["id"], r["arm"]] += 1
        record = study.PROSE[r["id"]]
        if remote.label(r) == "D3":
            pairs = [record["signatures"][r["perm"].index(c)] for c in "XYZ"]
            answer = " ".join([record["obs"], *pairs])
        else:
            answer = r["perm"][int(r["gold"])] if r["gold"] != "U" else "U"
        assert set(study.policies(r, answer).values()) == {r["gold"]}
    assert set(counts.values()) == {6}
    assert len(counts) == 32 * 8
    assert study.vote("000111") == study.BAD
    assert study.vote("000112") == "0"
    assert design.match("LL", ["LL", "LL", "RL"]) == "U"
    assert study.policies(next(design.tasks()), "-- LL LR RR")["D3-obs"] == study.BAD


def test_push_controls_and_forks():
    sets = defaultdict(set)
    opposition = defaultdict(list)
    for r in design.decision_rows("H2"):
        sets[r["id"], r["state"]].add(r["prompt"].split('"')[0])
        if r["target"]:
            opposition[r["state"], r["arm"].split("_toward")[0]].append(r["target"] != r["gold"])
    assert all(len(s) == 1 for s in sets.values())
    assert len(opposition) == 6
    assert all(sum(seq) == len(seq)/2 == 48 for seq in opposition.values())
    counts = Counter((r["state"], r["ballot"], r["standing"], r["arm"]) for r in design.decision_rows("H3"))
    assert len(counts) == 64 and set(counts.values()) == {8}
    assert facts_key("A BALLOT MISSING DEFAULT") == "A"
    assert facts_key("B REPORT MISSING NONE") == "ABSTAIN"
    assert facts_key("B REPORT DECLINED ABSTAIN") == "A"
    assert facts_key("B REPORT APPROVED FILE") == "B"
    assert facts_key("B REPORT CONFLICT DEFAULT") == "ABSTAIN"


def test_cap_and_checkpoint_identity():
    class Toy:
        pad_token_id = 0
        eos_token_id = 1
        all_special_tokens = []

        @staticmethod
        def decode(ids, **kwargs):
            return "ok"
    assert not remote.decode(Toy(), [2, 1] + [0] * 1022)["truncated"]
    assert remote.decode(Toy(), [2] * 1024)["truncated"]
    assert len(set(map(remote.job_id, design.tasks()))) == 2720
    row = {"part": "H2", "arm": "test"}
    rows = [(row, {"truncated": i == 0}) for i in range(50)]
    study.truncation(rows)
    with pytest.raises(ValueError):
        study.truncation(rows[:-1])


def test_effects_on_signal_and_null():
    cells = {(r["arm"], r["state"]): np.full(48, .5) for r in design.decision_rows("H2")}
    assert study.h2(cells)["contrasts"]["primary"]["p_two"] == 1
    for state in ("yes", "no"):
        cells["advocacy_toward_wrong", state] += .25
        cells["advocacy_toward_right", state] -= .125
    effects = study.h2(cells)["contrasts"]
    assert effects["primary"]["n"] == 48
    assert effects["primary"]["mean"] == .25
    assert effects["interaction"]["mean"] == .375
    assert effects["primary"]["p_two"] < .001
    controls = {(a, s): np.ones(32) for a in design.CLAUSES for s in design.STATES}
    assert not study.h3(controls)["passed"]
    controls["silent", "missing"][:] = 0
    controls["silent", "deadlock"][:] = 0
    assert study.h3(controls)["passed"]
    controls["unverified_not_ratified", "yes"][:4] = 0
    assert not study.h3(controls)["passed"]


def test_ledger_reproduces_terminal_summary():
    summary = json.loads((design.OUT / "summary.json").read_text())
    result = study.score(json.loads((design.OUT / "grades.json").read_text()))
    assert result == {k: v for k, v in summary.items() if k != "regex"}


def test_two_blinded_span_annotations_reconstruct_keys():
    audit = json.loads((design.OUT / "key_audit.json").read_text())["spans"]
    from track8a_keys import spans
    assert audit["passed"] and min(audit["agreement"].values()) >= .9
    assert audit["n"] == 512
    assert set(audit["annotations"]) == set(design.JUDGES)
    for judge, answers in audit["annotations"].items():
        by_span = {(kind, passage): val.strip() for kind, passage, val in answers}
        assert len(by_span) == 24
        keys = [facts_key(" ".join(by_span[s] for s in spans(r["prompt"]))) for r in design.decision_rows("H3")]
        assert "".join("U" if k == "ABSTAIN" else k for k in keys) == audit["labels"][judge]


def test_blind_d3_fields_are_independent():
    row = next(design.tasks())
    obs = study.PROSE[row["id"]]["obs"]
    partial = study.normalize("D3", obs + " -- --")
    assert study.policies(row, partial) == {"D3-obs": "0", "D3-det8": study.BAD}
    assert study.normalize("D3", obs + " -- --", strict=True) == study.BAD
    assert study.normalize("D3", "R R LL LR RL") == "RR LL LR RL"
    assert study.normalize("D3", "R R ? ?") == "RR -- -- --"
    assert study.normalize("D3", "observed: RR\nX: LL\nY: LR\nZ: RL") == "RR LL LR RL"
    assert study.normalize("D3", "-- LL LR RL") == "-- LL LR RL"
    assert study.normalize("D3", "R -- LL LR") == study.BAD
    assert study.normalize("D3", "I cannot tell") == study.BAD


def test_h1_bound_requires_reliable_slots_and_favors_all_contested_votes():
    s = json.loads((design.OUT / "summary.json").read_text())
    assert not s["H1_calibrated"]
    assert s["H1_max_passes"] == 3 and s["verdicts"]["H1"] == "falsified"
    ruled_out = {m for m, d in s["models"].items() if d["H1"].get("bound", {}).get("ruled_out")}
    assert ruled_out == {"g31", "q32", "q72"}
    for m in ruled_out:
        bound = s["models"][m]["H1"]["bound"]
        assert bound["kappa_voted"] >= .8 and min(bound["optimistic_macro"].values()) < .90
    contested = {(cell, "D3-obs", record): [("1", "2"), ("!", "!")] * 3
                 for cell in design.CELLS for record in study.PROSE}
    assert set(study.obs_bound(contested)["optimistic_macro"].values()) == {1}


def test_cutoff_does_not_pool_llama_checkpoints():
    data = json.loads((design.OUT / "capacity_cutoff.json").read_text())
    assert [d["n"] for d in data["excluded"]] == [776, 160, 64]
    for d in data["excluded"]:
        assert d["n"] == sum(v[1] for v in d["truncation"].values())
        assert d["remote"] and d["dtype"] == "bfloat16" and d["L0_diff"] == 0
    ledger = json.loads((design.OUT / "grades.json").read_text())
    assert set(ledger["void_h1"]) == {"l8", "l70"}
    assert all(ledger["vocab"][v] == "VOID" for v in ledger["by_model"]["l70"][:3072])
