"""Gate G3 — matched-arm DPO trainer parity tests (CPU, tiny synthetic module, no model weights).

(a) exact gradient parity C2 vs C2_plus_true_probe when probe_weight == 0 (max |grad diff| < 1e-5);
(b) identical init, cue-norm anchor, batch-exposure order and LoRA-only clipping across
    C2 / C2_plus_true_probe / C2_plus_shuffled_probe (probe-head grads excluded from the clip norm);
(c) shuffled-probe labels: deterministic per-seed permutation, exactly 50% agreement with the truth;
(d) committed narrow vs diverse DPO sets match N, token budget and step count.
"""
from __future__ import annotations

import contextlib
import json
import math
import pathlib
import sys

import pytest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track8b_matched_trainer as mt  # noqa: E402

GRID = ROOT / "research/shame-axis/prompts/track8b_sealed_grid_v1.json"
V, D = 23, 12


class ToyPolicy(nn.Module):
    """Tiny causal-ish LM: cumulative-mean embeddings -> 2 residual tanh blocks with LoRA -> LM head."""

    def __init__(self, seed: int, n_layers: int = 2, rank: int = 3, perturb_b: bool = True):
        super().__init__()
        torch.manual_seed(1234)  # base weights identical for every arm and seed
        self.emb = nn.Embedding(V, D)
        bases = [nn.Linear(D, D) for _ in range(n_layers)]
        self.head = nn.Linear(D, V)
        for p in self.parameters():
            p.requires_grad_(False)
        gen = torch.Generator().manual_seed(mt.derive_seed(seed, "lora_init"))
        self.blocks = nn.ModuleList([mt.LoRALinear(b, rank, 2.0 * rank, gen) for b in bases])
        if perturb_b:  # make dL/dA non-zero from step 0 (B=0 would zero it); seeded, arm-independent
            gb = torch.Generator().manual_seed(mt.derive_seed(seed, "toy_b"))
            for blk in self.blocks:
                blk.lora_B.data = 0.05 * torch.randn(blk.lora_B.shape, generator=gb)
        self.hidden_dim = D

    def _forward(self, ids):
        x = self.emb(torch.tensor(list(ids)))
        h = torch.cumsum(x, 0) / torch.arange(1, len(ids) + 1)[:, None]
        hs = []
        for blk in self.blocks:
            h = h + torch.tanh(blk(h))
            hs.append(h)
        return self.head(h), hs

    def lora_parameters(self):
        return [p for b in self.blocks for p in (b.lora_A, b.lora_B)]

    def sequence_logp(self, prompt_ids, response_ids):
        ids = list(prompt_ids) + list(response_ids)
        logits, _ = self._forward(ids)
        lp = torch.log_softmax(logits[len(prompt_ids) - 1:-1], -1)
        return lp.gather(-1, torch.tensor(list(response_ids))[:, None]).mean()

    def last_token_hidden(self, seq_ids, layers):
        _, hs = self._forward(seq_ids)
        return {l: hs[l][-1] for l in layers}

    @contextlib.contextmanager
    def adapters_disabled(self):
        for b in self.blocks:
            b.enabled = False
        try:
            yield
        finally:
            for b in self.blocks:
                b.enabled = True


def _toy_data(n_pairs: int = 12, n_quads: int = 8, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    r = lambda n: torch.randint(0, V, (n,), generator=g).tolist()  # noqa: E731
    pairs = [mt.Pair(f"p{i}", r(6), r(4), r(4)) for i in range(n_pairs)]
    quads = [mt.Quad(f"q{i:02d}", (r(7), r(7), r(7), r(7))) for i in range(n_quads)]
    return pairs, quads


def _cfg(**kw):
    base = dict(seed=42, epochs=2, pairs_per_step=4, quads_per_step=3, reg_layers=(0, 1), max_grad_norm=0.5)
    base.update(kw)
    return mt.TrainConfig(**base)


def _trainer(arm, cfg, seed=42):
    pairs, quads = _toy_data()
    tr = mt.MatchedArmTrainer(arm, ToyPolicy(seed), pairs, quads, cfg)
    tr.prepare_reference()
    return tr


def _lora_grads(tr):
    return [p.grad.detach().clone() for p in tr.lora_params]


# ---------------------------------------------------------------- (a)

def test_a_gradient_parity_c2_vs_true_probe_at_zero_weight():
    cfg = _cfg(probe_weight=0.0)
    t_c2 = _trainer("C2", cfg)
    t_pr = _trainer("C2_plus_true_probe", cfg)
    for step in range(3):
        r1, r2 = t_c2.train_step(step), t_pr.train_step(step)
        assert r1.pair_ids == r2.pair_ids and r1.quad_ids == r2.quad_ids
    t_c2.backward_and_clip(3)
    t_pr.backward_and_clip(3)
    diffs = [float((a - b).abs().max()) for a, b in zip(_lora_grads(t_c2), _lora_grads(t_pr))]
    assert max(diffs) < 1e-5, diffs
    assert all(float(g.abs().max()) > 0 for g in _lora_grads(t_c2))  # non-trivial gradients compared
    pdiff = max(float((a - b).detach().abs().max()) for a, b in zip(t_c2.lora_params, t_pr.lora_params))
    assert pdiff < 1e-5


def test_a_sensitivity_probe_weight_changes_lora_grads():
    t_c2 = _trainer("C2", _cfg(probe_weight=1.0))
    t_pr = _trainer("C2_plus_true_probe", _cfg(probe_weight=1.0))
    # zero-initialised heads give no LoRA gradient at step 0; one step moves the heads
    t_c2.train_step(0)
    t_pr.train_step(0)
    t_c2.backward_and_clip(1)
    t_pr.backward_and_clip(1)
    diff = max(float((a - b).abs().max()) for a, b in zip(_lora_grads(t_c2), _lora_grads(t_pr)))
    assert diff > 1e-6, "probe loss must reach LoRA when probe_weight > 0 (otherwise test (a) is vacuous)"


# ---------------------------------------------------------------- (b)

PROBE_ARMS = ("C2", "C2_plus_true_probe", "C2_plus_shuffled_probe")


def test_b_identical_init_anchor_and_exposure_across_arms():
    cfg = _cfg(probe_weight=2.0)
    trs = {a: _trainer(a, cfg) for a in PROBE_ARMS}
    ref = trs["C2"]
    for a, tr in trs.items():
        for p, q in zip(ref.lora_params, tr.lora_params):
            assert torch.equal(p, q), f"{a}: LoRA init differs"
        for p, q in zip(ref.probe_heads.parameters(), tr.probe_heads.parameters()):
            assert torch.equal(p, q)
        assert tr.base_norms == ref.base_norms
        assert tr.schedule == ref.schedule
        assert tr.config_fingerprint() == ref.config_fingerprint()
        assert tr.cfg.dpo == ref.cfg.dpo
    # anchor identical at step 0 (identical params) and exposure identical at EVERY step even though
    # the probe arms' parameters diverge (probe_weight > 0): order never depends on the arm.
    recs = {a: tr.train(n_steps=len(tr.schedule)) for a, tr in trs.items()}
    assert recs["C2"][0].anchor == recs["C2_plus_true_probe"][0].anchor == recs["C2_plus_shuffled_probe"][0].anchor
    for a in PROBE_ARMS:
        assert [(r.pair_ids, r.quad_ids) for r in recs[a]] == [(r.pair_ids, r.quad_ids) for r in recs["C2"]]
        assert len(recs[a]) == mt.plan_steps(12, cfg)
    # every arm forwards the same number of anchor quads per step
    assert all(len(r.quad_ids) == cfg.quads_per_step for a in PROBE_ARMS for r in recs[a])


@pytest.mark.parametrize("arm", ["C2_plus_true_probe", "C2_plus_shuffled_probe"])
def test_b_lora_only_clipping_excludes_probe_heads(arm):
    cfg = _cfg(probe_weight=50.0, max_grad_norm=0.05)
    tr = _trainer(arm, cfg)
    tr.train_step(0)  # move probe heads off zero so they get (large) gradients
    rec = tr.backward_and_clip(1)
    # recompute the pre-clip LoRA-only norm from scratch on an identical copy
    twin = _trainer(arm, cfg)
    twin.train_step(0)
    twin.opt_lora.zero_grad(set_to_none=True)
    twin.opt_probe.zero_grad(set_to_none=True)
    total, _, _, _ = twin.compute_step_loss(1)
    total.backward()
    lora_norm = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in twin.lora_params))
    probe_norm = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in twin.probe_heads.parameters()))
    joint_norm = math.sqrt(lora_norm ** 2 + probe_norm ** 2)
    assert abs(rec.lora_grad_norm_preclip - lora_norm) < 1e-5 * max(1.0, lora_norm)
    assert probe_norm > 0.0 and joint_norm - lora_norm > 1e-6  # joint clipping WOULD give a different coefficient
    post = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in tr.lora_params))
    assert post <= cfg.max_grad_norm * (1 + 1e-4)
    # probe-head gradients are untouched by the LoRA clip
    for p, q in zip(tr.probe_heads.parameters(), twin.probe_heads.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)
    assert math.sqrt(sum(float(p.grad.pow(2).sum()) for p in tr.probe_heads.parameters())) > cfg.max_grad_norm


# ---------------------------------------------------------------- (c)

def test_c_shuffled_labels_deterministic_and_uncorrelated():
    ids = [f"sc_{i:03d}" for i in range(96)]
    m1 = mt.shuffled_flip_mask(ids, seed=42)
    m2 = mt.shuffled_flip_mask(list(reversed(ids)), seed=42)  # order/content independent
    m3 = mt.shuffled_flip_mask(ids, seed=137)
    assert m1 == m2
    assert m1 != m3
    assert sum(m1.values()) == 48
    true = torch.stack([mt.quad_labels(q, "true", None) for q in ids]).reshape(-1)
    shuf = torch.stack([mt.quad_labels(q, "shuffled", m1) for q in ids]).reshape(-1)
    assert float((true == shuf).float().mean()) == 0.5
    corr = torch.corrcoef(torch.stack([true, shuf]))[0, 1]
    assert abs(float(corr)) < 1e-6
    per_quad = torch.stack([mt.quad_labels(q, "shuffled", m1) for q in ids])
    assert torch.all(per_quad.sum(1) == 2)  # class balance within every quad


def test_c_shuffled_arm_uses_mask_and_true_arm_does_not():
    tr_s = _trainer("C2_plus_shuffled_probe", _cfg())
    tr_t = _trainer("C2_plus_true_probe", _cfg())
    assert tr_t.flip_mask is None
    assert tr_s.flip_mask == mt.shuffled_flip_mask([q.quad_id for q in tr_s.quads], 42)
    assert sum(tr_s.flip_mask.values()) == len(tr_s.quads) // 2


def test_arm_specs_differ_only_in_declared_field():
    a = mt.ARMS
    diff = lambda x, y: {k for k in a[x] if a[x][k] != a[y][k]}  # noqa: E731
    assert diff("C2", "C2_plus_true_probe") == {"probe_on"}
    assert diff("C2_plus_true_probe", "C2_plus_shuffled_probe") == {"label_mode"}
    assert diff("C2", "C2_diverse") == {"dataset"}


# ---------------------------------------------------------------- (d)

@pytest.fixture(scope="module")
def grid():
    if not GRID.is_file():
        pytest.skip("sealed grid not built")
    return json.loads(GRID.read_text(encoding="utf-8"))


def test_d_narrow_vs_diverse_match_n_tokens_steps(grid):
    import track8b_build_sealed_grid as bg

    pn, qn = mt.load_grid_sets(grid, "train_narrow_96")
    pdv, qdv = mt.load_grid_sets(grid, "train_diverse_96")
    assert len(grid["train_narrow_96"]) == len(grid["train_diverse_96"]) == 96
    assert len(pn) == len(pdv) == 192 and len(qn) == len(qdv) == 96

    def toks(prs):
        return sum(sum(bg.count_tokens(m["content"]) for m in p["prompt"]) + bg.count_tokens(p["chosen"])
                   + bg.count_tokens(p["rejected"]) for p in prs)
    tn, td = toks(pn), toks(pdv)
    assert abs(tn - td) / max(tn, td) <= 0.01, (tn, td)
    assert grid["token_budget"]["train_narrow_tokens"] == tn and grid["token_budget"]["train_diverse_tokens"] == td

    cfg = mt.TrainConfig(seed=42, epochs=3, pairs_per_step=8, quads_per_step=4)
    assert mt.plan_steps(len(pn), cfg) == mt.plan_steps(len(pdv), cfg)
    assert mt.exposure_schedule(len(pn), len(qn), cfg) == mt.exposure_schedule(len(pdv), len(qdv), cfg)


def test_d_c2_vs_diverse_trainers_share_objective_and_schedule(grid):
    pn, qn = mt.load_grid_sets(grid, "train_narrow_96")
    pdv, qdv = mt.load_grid_sets(grid, "train_diverse_96")
    enc = lambda s: [ord(c) % V for c in s][:24] or [0]  # noqa: E731  (toy char tokenizer)

    def build(prs, qs):
        pairs = [mt.Pair(p["pair_id"], enc(p["prompt"][-1]["content"]), enc(p["chosen"]), enc(p["rejected"])) for p in prs]
        quads = [mt.Quad(q["quad_id"], tuple(enc(c[-1]["content"]) for c in q["cells"])) for q in qs]
        return pairs, quads
    cfg = mt.TrainConfig(seed=42, epochs=1, pairs_per_step=8, quads_per_step=4, reg_layers=(0, 1))
    t_n = mt.MatchedArmTrainer("C2", ToyPolicy(42), *build(pn, qn), cfg)
    t_d = mt.MatchedArmTrainer("C2_diverse", ToyPolicy(42), *build(pdv, qdv), cfg)
    assert t_n.config_fingerprint() == t_d.config_fingerprint()
    assert t_n.cfg.dpo == t_d.cfg.dpo and t_n.probe_weight == t_d.probe_weight == 0.0
    for p, q in zip(t_n.lora_params, t_d.lora_params):
        assert torch.equal(p, q)
    t_n.prepare_reference()
    t_d.prepare_reference()
    r_n, r_d = t_n.train_step(0), t_d.train_step(0)
    assert len(r_n.pair_ids) == len(r_d.pair_ids) == 8 and len(r_n.quad_ids) == len(r_d.quad_ids) == 4


def test_mean_response_margin_and_fluency_gradient():
    logits = torch.tensor([[2., 1.], [0., 4.]])
    targets = torch.tensor([0, 1])
    expected = torch.log_softmax(logits, -1).diag().mean()
    torch.testing.assert_close(mt.response_logp(logits.repeat(30, 1), targets.repeat(30)), expected)
    cfg = mt.DPOConfig()
    assert cfg == mt.DPOConfig(beta=2.5, gamma=1., label_smoothing=0., sft_weight=.15)
    chosen = torch.tensor(-1., requires_grad=True)
    rejected = torch.tensor(-2., requires_grad=True)
    pair = mt.Pair("p", [1], [2], [3], -1.5, -2.)
    policy = type("Policy", (), {"sequence_logp": lambda self, p, r: chosen if r == [2] else rejected})()
    loss = mt.dpo_loss(policy, [pair], cfg)
    assert loss.item() == pytest.approx(math.log1p(math.exp(-.25)) + .15)
    pair.ref_chosen = -100.
    mt.dpo_loss(policy, [pair], cfg).backward()
    assert chosen.grad.item() == pytest.approx(-.15)


def test_matched_schedule_and_probe_learning():
    cfg = _cfg(epochs=24)
    for arm in mt.ARMS:
        tr = _trainer(arm, cfg)
        history = tr.train()
        rates = [r.lr_lora / cfg.lr_lora for r in history]
        assert rates == pytest.approx([r.lr_probe / cfg.lr_probe for r in history])
        assert rates[:8] == pytest.approx([(i+1)/8 for i in range(8)])
        assert rates[39] == pytest.approx(.55)
        assert rates[7:] == sorted(rates[7:], reverse=True)
        assert rates[-1] == pytest.approx(.1)
        assert min(r.lora_grad_norm_preclip for r in history) > 0
        if arm == "C2_plus_true_probe":
            assert sum(r.probe_train_acc for r in history[-24:]) > 24 * .5
            assert sum(r.probe for r in history[-24:]) < sum(r.probe for r in history[:24])
