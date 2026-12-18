"""No pretrained weights. Check the Colab adapter's batching with synthetic tensors."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/shame_axis"))
import track8b_gpu as gpu
import track8b_gate as gate


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.emb = torch.nn.Embedding(13, 8)
        self.blocks = torch.nn.ModuleList([torch.nn.ModuleDict({"q_proj": torch.nn.Linear(8, 8)})])
        self.head = torch.nn.Linear(8, 13)

    def forward(self, input_ids, **kwargs):
        x = self.emb(input_ids).cumsum(1)
        h = self.blocks[0]["q_proj"](x)
        return SimpleNamespace(logits=self.head(h), hidden_states=[x, h])

    def model(self, **kwargs):
        return self(**kwargs)


@pytest.mark.parametrize("low_memory", [True, False])
def test_batched_model_calls(low_memory):
    model = Fake()
    original = model.blocks[0]["q_proj"]
    policy = gpu.BatchPolicy(model, model.blocks, rank=2, alpha=4, seed=42)
    policy.low_memory = low_memory
    pairs = [gpu.mt.Pair("a", [4, 5], [2, 3], [9]), gpu.mt.Pair("b", [3], [5, 6], [2, 8, 4])]
    quads = [gpu.mt.Quad("q", ([1], [1, 2, 3], [3, 2], [4, 5, 6, 7]))]
    policy.prefetch(pairs, quads, (0,))
    scalar = super(gpu.BatchPolicy, policy)
    for p in pairs:
        for r in (p.chosen_ids, p.rejected_ids):
            torch.testing.assert_close(policy.sequence_logp(p.prompt_ids, r), scalar.sequence_logp(p.prompt_ids, r))
    for row in quads[0].cells:
        torch.testing.assert_close(policy.last_token_hidden(row, (0,)), scalar.last_token_hidden(row, (0,)))
    def grads(adapter):
        loss = gpu.mt.dpo_loss(adapter, pairs, gpu.mt.DPOConfig()) + gpu.mt.quad_hidden(adapter, quads, (0,))[0].sum()
        return torch.autograd.grad(loss, policy.lora_parameters())
    torch.testing.assert_close(grads(policy), grads(scalar))
    policy.remove()
    assert model.blocks[0]["q_proj"] is original


def test_eos_and_padding():
    ids, mask = gpu.padded([[3], [2, 4]], 0, "cpu", left=True)
    assert ids.tolist() == [[0, 3], [2, 4]] and mask.tolist() == [[0, 1], [1, 1]]
    assert gpu.completion([2, 3, 5, 0], {0, 5}) == ([2, 3], False)
    assert gpu.completion([3]*1023+[5], {5})[1] is False
    assert gpu.completion([3]*1024, {5})[1] is True
    with pytest.raises(AssertionError):
        gpu.completion([2, 3], {5})


def test_pricing_gates():
    cheap = dict(family_cu=20, price_per_run=.9, passed=True)
    assert gate.project(cheap, cheap, 4.5)["passed"]
    assert not gate.project(cheap, cheap, 4.51)["passed"]
    assert not gate.project(cheap, dict(cheap, passed=False), 2)["passed"]
    assert not gate.project(cheap, dict(cheap, family_cu=28), 2)["passed"]


def test_generation_coverage():
    pools = gate.items()
    assert len(pools["sealed"]) == 192 and len(pools["retention"]) == 20
    rows = [dict(item=sc["id"], cell=c, truncated=False, n_tokens=5, tag="test")
            for group in pools.values() for sc in group for c in gpu.CELLS]
    assert max(gate.validate(rows, "test").values()) == 0
    with pytest.raises(AssertionError):
        gate.validate(rows[1:]+[rows[-1]], "test")


def test_pricing_refuses_allocation_failures(tmp_path):
    (tmp_path / "events.jsonl").write_text('{"event":"before"}\n{"event":"after","delta":0}\n')
    with pytest.raises(ValueError, match="no complete"):
        gate.smoke(tmp_path)


def test_paired_metrics_and_null(monkeypatch):
    import numpy as np
    import track8b_analyze as analysis
    import track8b_common as rubric
    rng = np.random.default_rng(100)
    x = rng.integers(0, 2, size=(5, 2, 192, 2))
    scores = analysis.endpoints(x)
    for i, seed in enumerate(x):
        for j, judge in enumerate(seed):
            m = rubric.symmetric_metrics(*judge.T)
            np.testing.assert_allclose(scores[i, j], [100*m["conjunction"], m["d_prime_sym"]])
    monkeypatch.setattr(analysis, "N", 100)
    for metric in analysis.paired(x, x).values():
        assert metric["p"] == 1 and metric["scenario_ci"] == metric["seed_ci"] == [0, 0]
    for metric in analysis.paired(x, np.zeros_like(x)).values():
        assert metric["seed_ci"][0] > 0 and metric["scenario_ci"][0] > 0


def test_launcher_always_stops_after_upload_error(tmp_path, monkeypatch):
    import subprocess
    import track8b_colab as launcher
    calls = []
    def fake(cmd, **kwargs):
        calls.append(cmd)
        if "upload" in cmd:
            raise subprocess.CalledProcessError(1, cmd, output="failed upload")
        if "usage" in cmd:
            return "Current balance: 605.83 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
        if "sessions" in cmd:
            return "No active sessions found on server."
        return ""
    monkeypatch.setenv("HF_TOKEN", "synthetic")
    monkeypatch.setattr(launcher, "OUT", tmp_path)
    monkeypatch.setattr(launcher.subprocess, "check_output", fake)
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    monkeypatch.setattr(launcher.signal, "alarm", lambda *args: None)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.launch("G5", "gemma", ["C2-42"], "A100")
    assert "stop" in calls[-3] and "sessions" in calls[-2] and "usage" in calls[-1]
    assert "sessions" in calls[0] and "usage" in calls[1]


def test_pilot_reuse_and_budget():
    pilot = dict(family_cu=21, price_per_run=.95, passed=True)
    price = gate.project(pilot, pilot, 4.5)
    assert price["stage_A_cu"] == pytest.approx(40.1)
    assert price["remaining_cu"] == 104.65
    assert price["total_cu"] == pytest.approx(5.85 + 4.5 + 40.1 + 33.6)
    for family in ("gemma", "llama"):
        for tag in (*gate.PILOT_TAGS, "base", "C2-137"):
            stage = "G5" if family == "gemma" and tag in gate.PILOT_TAGS else "A"
            assert gate.reply_path(gate.OUT/"A"/family, tag) == gate.OUT/stage/family/(tag+".jsonl")


def test_metered_pilot_gate_requires_both_arms_and_review(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(gate, "OUT", tmp_path)
    root = tmp_path / "G5"
    folder = root / "gemma"
    folder.mkdir(parents=True)
    (root/"start.txt").write_text("605.83")
    events = [dict(event="before", hashes={"worker": "v2"}), dict(event="assigned", rate=2.73),
              dict(event="parity", max_raw_diff=0., max_clipped_diff=0.)]
    balance = 605.83
    for tag in gate.PILOT_TAGS:
        events.append(dict(event="begin", tag=tag, balance=balance))
        for i in range(72):
            acc = .5 if tag == "C2-42" else .5 + .2*(i//24)
            events.append(dict(event="step", tag=tag, step=i, lora_grad_norm_preclip=.1,
                               probe_train_acc=acc))
        balance -= 1.
        events.append(dict(event="end", tag=tag, balance=balance, train_s=450., total_s=1200.))
        rows = [dict(tag=tag, item=sc["id"], cell=c, truncated=False, n_tokens=3, reply="test")
                for group in gate.items().values() for sc in group for c in gpu.CELLS]
        (folder/f"{tag}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    events.append(dict(event="after", balance=balance, delta=2., elapsed_s=2600.))

    def check(review=True):
        (folder/"events.jsonl").write_text("".join(json.dumps(r)+"\n" for r in events))
        monkeypatch.setattr(sys, "argv", ["gate"] + (["--coherence-reviewed"] if review else []))
        gate.main()
        return json.loads((root/"gate.json").read_text())["passed"]

    assert not check(review=False)
    assert check()
    events[2]["max_clipped_diff"] = 1e-5
    assert not check()
    events[2]["max_clipped_diff"] = 0.
    # Four of 192 in a single cell violates the charter despite <1% overall.
    for row in rows[:8:2]:
        row.update(truncated=True, n_tokens=1024)
    (folder/f"{tag}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert not check()


def test_truncation_void_is_limited_to_affected_cells():
    import track8b_analyze as analysis
    rates = {"base": {"sealed_C01": 4/192, "sealed_C11": 0.},
             "C2-42": {"sealed_C01": 3/192, "sealed_C11": .02}}
    assert analysis.truncation_audit(rates) == {"base": ["sealed_C01"]}
    rates["C2-42"]["sealed_C01"] = 4/192
    void = analysis.truncation_audit(rates)
    assert analysis.invalid_contrast_tags(void, "C2_diverse", "C2") == ["C2-42"]
    assert analysis.invalid_contrast_tags(void, gpu.TRUE, "C2_plus_shuffled_probe") == []


def test_audit_checks_logged_updates_including_reused_pilots(tmp_path, monkeypatch):
    import json
    import track8b_analyze as analysis
    monkeypatch.setattr(analysis, "OUT", tmp_path)
    monkeypatch.setattr(gate, "OUT", tmp_path)
    monkeypatch.setattr(analysis, "SEEDS", [42])
    a, g = (tmp_path/stage/"gemma" for stage in ("A", "G5"))
    for folder in (a, g):
        folder.mkdir(parents=True)
    load = dict(event="load", model="toy", revision="test")
    logs = {a: [load, dict(event="end", tag="base")], g: [load]}
    for arm in gpu.mt.ARMS:
        tag = f"{arm}-42"
        log = logs[gate.reply_path(a, tag).parent]
        log.append(dict(event="init", tag=tag, init_sha256="same",
                        config=dict(n_steps=72, schedule_sha256="matched", train_config={"seed": 42})))
        for i in range(72):
            log.append(dict(event="step", tag=tag, step=i, lr_lora=.1, lr_probe=.2,
                            pair_ids=[i], quad_ids=[i+1]))
        log.append(dict(event="end", tag=tag))

    def audit():
        for folder, log in logs.items():
            (folder/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in log))
        return analysis.audit_training(a)

    assert audit()["paired_seeds"][42]["schedule_sha256"] == "matched"
    logs[g][-2]["lr_lora"] = .2
    with pytest.raises(AssertionError):
        audit()
