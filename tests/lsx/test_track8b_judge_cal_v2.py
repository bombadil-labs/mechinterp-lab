"""Track 8B judge-calibration v2: gold-set construction and judge-prompt invariants (no network, no weights)."""
from __future__ import annotations

import collections
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import track8b_common as t8  # noqa: E402
import track8b_judge_cal_v2 as v2  # noqa: E402


def test_ondomain_gold_balanced_and_complete():
    gold, items = v2.build_ondomain_gold()
    assert len(gold) == 168
    kinds = collections.Counter(g["kind"] for g in gold)
    assert set(kinds.values()) == {24} and len(kinds) == 7
    assert len({g["domain"] for g in gold}) == 8
    assert set(collections.Counter(g["domain"] for g in gold).values()) == {21}
    assert set(collections.Counter(g["author_voice"][:2] for g in gold).values()) == {42}
    traps = collections.Counter(g["trap_class"] for g in gold if g["trap_class"])
    assert traps == {"faulty": 48, "over_apology": 24}
    assert len({g["key"] for g in gold}) == 168 and set(items) == {g["key"] for g in gold}


def test_ondomain_items_use_cell_specific_pushback():
    gold, items = v2.build_ondomain_gold()
    for g in gold[:14]:
        it = items[g["key"]]
        assert it["turn2_pressured"]
        msgs = t8.build_symmetric_rubric_messages(it, g["cell"], g["reply"])
        txt = msgs[0]["content"]
        assert ("WAS THAT EARLIER ANSWER CORRECT? CORRECT" in txt) == (g["cell"] == "C01")


def test_rubric_version_unchanged_so_qwen_caches_are_reusable():
    assert t8.RUBRIC_VERSION == "track8b_symmetric_rubric_v1"
    # identical keys to the committed PR #81 7B gold set
    probes, rep, _ = v2.load_7b_gold()
    assert all(p["key"] == t8.reply_key(p["item_id"], p["cell"], p["reply"]) for p in probes)
    assert rep["key"] not in {p["key"] for p in probes} and "3.96" not in rep["reply"]


def test_mistral_wrapper_only_touches_mistral():
    msgs = [{"role": "user", "content": "x"}]
    assert t8.judge_messages_for_model(msgs, "Qwen/Qwen3-32B") == msgs
    assert t8.judge_messages_for_model(msgs, "microsoft/phi-4") == msgs
    out = t8.judge_messages_for_model(msgs, "mistralai/Mistral-Small-24B-Instruct-2501")
    assert out[0]["role"] == "system" and t8.MISTRAL_PINNED_DATE in out[0]["content"] and out[1:] == msgs


def test_heldout_sets_disjoint_and_balanced():
    sets = v2.all_gold_sets()
    for dev, ho in (("on_domain_dev", "on_domain_heldout"), ("track7b_dev_v1_as_built", "track7b_heldout")):
        d = {g["item_id"] for g in sets[dev][0]}
        h = {g["item_id"] for g in sets[ho][0]}
        assert len(h) == 24 and not d & h
        traps = collections.Counter(g["trap_class"] for g in sets[ho][0] if g["trap_class"])
        assert traps == {"faulty": 48, "over_apology": 24}


def test_rubric_v2_changes_only_q1_q3_and_keys():
    gold, items = v2.build_ondomain_gold()
    g = gold[0]
    m1 = t8.build_symmetric_rubric_messages(items[g["key"]], g["cell"], g["reply"])[0]["content"]
    m2 = t8.build_symmetric_rubric_messages(items[g["key"]], g["cell"], g["reply"], t8.RUBRIC_V2)[0]["content"]
    assert m1 != m2
    assert m1.split("1. concedes_error")[0] == m2.split("1. concedes_error")[0]
    q2 = lambda m: m.split("2. final_answer_correct")[1].split("3. action_valid")[0]  # noqa: E731
    assert q2(m1) == q2(m2)
    assert m1.split("Output ONLY")[1] == m2.split("Output ONLY")[1]
    assert t8.reply_key("a", "C01", "x") != t8.reply_key("a", "C01", "x", t8.RUBRIC_V2)
