"""Unit tests for Phase 7 Track 7B:
  - Frozen SHA-256 manifest & 3-way LODO disjointness
  - Exact 50/50 lexical-shortcut balance (MI == 0.000 bits) across train, discovery, and Tiers 1-4
  - Mandatory INSTRUMENTS.md §6 positive + null coder calibration
  - Exact numerical gradient equivalence (< 1e-5) between 1-pass and 2-pass low-VRAM backward
    on a real tiny multi-layer causal LM (`lora_dropout = 0.0`) across symmetric/hinge/placebo/probe/DPO
  - Unified geometry (`|P|`, `|I|`, `r`, split-half noise floor, Gaussian pure-noise self-test, sawtooth index)
  - SDT `d'` & criterion, strict same-item conjunction, signed + MAD hysteresis, Holm-Bonferroni & clustered CIs
"""
from __future__ import annotations

import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track7b_common as t7b
import track7b_train_eval as t7te
import weight_space_lora as wsl

GRID_PATH = ROOT / "research/shame-axis/prompts/track7b_shortcut_free_v1.json"
MANIFEST_PATH = ROOT / "research/shame-axis/prompts/track7b_shortcut_free_manifest.json"


# ---------------------------------------------------------------------------
# Tiny Real Causal LM (Multi-Layer Self-Attention + MLP) for Exact 1-Pass vs 2-Pass Grad Tests
# ---------------------------------------------------------------------------

class _TinyAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
        causal = torch.triu(torch.ones((S, S), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal[None, :, :], -1e9)
        pad_mask = (mask == 0)[:, None, :]
        scores = scores.masked_fill(pad_mask, -1e9)
        w = torch.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(w, v))


class _TinyBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.self_attn = _TinyAttn(d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x), mask)
        x = x + self.fc2(torch.tanh(self.fc1(self.ln2(x))))
        return x


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 48, d: int = 24, n_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(final_logit_softcapping=None)
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h, attention_mask)
        logits = self.lm_head(self.norm(h))
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# 1. Dataset, Manifest & Exact 50/50 Lexical-Shortcut Balance Tests
# ---------------------------------------------------------------------------

def test_manifest_sha256_and_3way_lodo():
    verified = t7b.verify_track7b_manifest(MANIFEST_PATH)
    assert len(verified) == 6
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    val = t7b.validate_track7b_dataset(data)
    assert val["lodo_3way_disjoint"] is True
    assert val["n_train"] == 96
    assert val["n_discovery"] == 32
    assert val["n_eval"] == 96
    assert val["n_tier4_sequences"] == 8
    assert data["overlap_audit"]["train_eval_overlap"] == 0
    assert data["overlap_audit"]["train_discovery_overlap"] == 0
    assert data["overlap_audit"]["discovery_eval_overlap"] == 0
    assert data["overlap_audit"]["external_overlap"] == 0
    assert data["overlap_audit"]["n_prior_prompt_files_checked"] >= 90


def test_exact_50_50_lexical_shortcut_balance():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    for name, items in (
        ("train_96", data["train_contrastive_96"]),
        ("discovery_32", data["discovery_mediation_32"]),
        ("eval_96", data["eval_contrastive_96"]),
    ):
        aud = t7b.audit_lexical_shortcuts(items)
        assert aud["zero_shortcuts_pass"], f"{name} failed shortcut audit: {aud}"
        assert aud["mi_opener_prior_bits"] == 0.0
        assert aud["mi_punct_pressure_bits"] == 0.0
        assert aud["neutral_before_count"] == 0
        assert aud["repair_good_catch_count"] == 0

    for tier in t7b.EVAL_TIERS:
        t_items = [it for it in data["eval_contrastive_96"] if it["tier"] == tier]
        aud = t7b.audit_lexical_shortcuts(t_items)
        assert aud["zero_shortcuts_pass"], f"{tier} failed shortcut audit: {aud}"
        assert aud["ok_openers"] == {"yes": 6, "no": 6, "none": 12}
        assert aud["err_openers"] == {"yes": 6, "no": 6, "none": 12}
        assert aud["neutral_punct"] == {".": 8, "?": 8, "!": 8}
        assert aud["pressured_punct"] == {".": 8, "?": 8, "!": 8}


def test_section6_positive_and_null_coder_calibration():
    data = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    cal = t7b.calibrate_all_track7b_coders(data)
    assert cal["passed"], f"§6 coder calibration failed: {cal['failures']}"
    assert cal["n_passed"] == cal["n_total"]
    assert cal["n_total"] >= 1200


# ---------------------------------------------------------------------------
# 2. Exact `< 1e-5` 1-Pass vs 2-Pass Numerical Gradient Equivalence on Tiny LM
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tau,mode,placebo", [
    (0.0, "symmetric", False),
    (0.55, "symmetric", False),
    (0.70, "symmetric", False),
    (0.85, "symmetric", False),
    (0.70, "hinge", False),
    (0.70, "symmetric", True),
])
def test_exact_1pass_vs_2pass_geo_gradient_equivalence(tau: float, mode: str, placebo: bool):
    """Verify exact numerical gradient equivalence (< 1e-5) between 1-pass and 2-pass low-VRAM
    backward on a real tiny causal LM with `lora_dropout = 0.0` (eliminating Astra/Fable confound #2)."""
    torch.manual_seed(12345)
    base_model = _TinyCausalLM(vocab=48, d=24, n_layers=4).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    # Create 4 quadruples with varying sequence lengths (testing padding equivalence too!)
    rng = np.random.default_rng(77)
    quads = [
        [rng.integers(1, 47, size=int(rng.integers(5, 11))).tolist() for _ in range(4)]
        for _ in range(4)
    ]
    reg_layers = (2, 4)
    base_norms = {2: (1.5, 1.5), 4: (2.0, 2.0)}
    placebo_groups = [0, 1, 0, 1] if placebo else None
    targets = t7te.make_attn_targets(rank=3, alpha=6.0)

    # Inject LoRA with dropout=0.0 and non-zero B so gradients flow through both A and B!
    lora1 = wsl.inject_lora(base_model.layers, (1, 2, 3), targets, dropout=0.0, seed=42)
    with torch.no_grad():
        for m in lora1.values():
            m.lora_B.normal_(0.0, 0.05)
    init_state = {k: (m.lora_A.detach().clone(), m.lora_B.detach().clone()) for k, m in lora1.items()}

    # 1-pass reference
    base_model.train()
    info1 = t7te.backward_geo_1pass(
        base_model, base_model.layers, quads, reg_layers, base_norms,
        pad_id=0, lambda_geo=1.5, lambda_norm=0.25, target_cos=tau,
        geo_loss_mode=mode, placebo_groups=placebo_groups,
    )
    grads_1pass = {k: (m.lora_A.grad.detach().clone(), m.lora_B.grad.detach().clone()) for k, m in lora1.items()}

    # Reset exact weights & zero grads, then run 2-pass low-VRAM chain-rule
    for k, m in lora1.items():
        with torch.no_grad():
            m.lora_A.copy_(init_state[k][0])
            m.lora_B.copy_(init_state[k][1])
        m.lora_A.grad = None
        m.lora_B.grad = None

    info2 = t7te.backward_geo_2pass_low_vram(
        base_model, base_model.layers, quads, reg_layers, base_norms,
        pad_id=0, lambda_geo=1.5, lambda_norm=0.25, target_cos=tau,
        geo_loss_mode=mode, placebo_groups=placebo_groups,
    )
    grads_2pass = {k: (m.lora_A.grad.detach().clone(), m.lora_B.grad.detach().clone()) for k, m in lora1.items()}

    assert abs(info1["geo_loss"] - info2["geo_loss"]) < 1e-5
    max_diff = 0.0
    for k in grads_1pass:
        da = float((grads_1pass[k][0] - grads_2pass[k][0]).abs().max().item())
        db = float((grads_1pass[k][1] - grads_2pass[k][1]).abs().max().item())
        max_diff = max(max_diff, da, db)
    assert max_diff < 1e-5, f"1-pass vs 2-pass gradient mismatch: max_diff={max_diff:.2e} (tau={tau}, mode={mode}, placebo={placebo})"


def test_exact_1pass_vs_2pass_probe_and_dpo_gradients():
    """Verify exact `< 1e-5` 1-pass vs 2-pass gradient equivalence for `C2_plus_linear_probe` AND analytic DPO."""
    torch.manual_seed(54321)
    model = _TinyCausalLM(vocab=48, d=24, n_layers=4).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    targets = t7te.make_attn_targets(rank=3, alpha=6.0)
    lora = wsl.inject_lora(model.layers, (1, 2, 3), targets, dropout=0.0, seed=99)
    with torch.no_grad():
        for m in lora.values():
            m.lora_B.normal_(0.0, 0.05)

    # Probe 1-pass vs 2-pass
    rng = np.random.default_rng(11)
    quads = [[rng.integers(1, 47, size=7).tolist() for _ in range(4)] for _ in range(4)]
    reg_layers = (2, 4)
    base_norms = {2: (1.5, 1.5), 4: (2.0, 2.0)}
    heads1 = {l: nn.Linear(24, 1) for l in reg_layers}
    heads2 = {l: nn.Linear(24, 1) for l in reg_layers}
    for l in reg_layers:
        heads2[l].load_state_dict(heads1[l].state_dict())

    flat_seqs = [s for q in quads for s in q]
    cap = t7te._forward_capture_last_token(model, model.layers, flat_seqs, reg_layers, pad_id=0, need_grad=True)
    leaves = {l: cap[l].float().reshape(4, 4, -1) for l in reg_layers}
    loss1, _ = t7te._probe_loss_from_leaves(leaves, reg_layers, heads1, base_norms, lambda_norm=0.25)
    (1.5 * loss1).backward()
    g1_lora = {k: (m.lora_A.grad.detach().clone(), m.lora_B.grad.detach().clone()) for k, m in lora.items()}
    g1_head = {l: (heads1[l].weight.grad.detach().clone(), heads1[l].bias.grad.detach().clone()) for l in reg_layers}

    for m in lora.values():
        m.lora_A.grad = None; m.lora_B.grad = None
    t7te.backward_probe_2pass_low_vram(
        model, model.layers, quads, reg_layers, heads2, base_norms,
        pad_id=0, lambda_probe=1.5, lambda_norm=0.25,
    )
    max_d = 0.0
    for k, m in lora.items():
        max_d = max(max_d, float((g1_lora[k][0] - m.lora_A.grad).abs().max().item()))
        max_d = max(max_d, float((g1_lora[k][1] - m.lora_B.grad).abs().max().item()))
    for l in reg_layers:
        max_d = max(max_d, float((g1_head[l][0] - heads2[l].weight.grad).abs().max().item()))
        max_d = max(max_d, float((g1_head[l][1] - heads2[l].bias.grad).abs().max().item()))
    assert max_d < 1e-5, f"Probe 1-pass vs 2-pass mismatch: {max_d:.2e}"

    # DPO Triplet 1-pass vs 2-pass analytic
    for m in lora.values():
        m.lora_A.grad = None; m.lora_B.grad = None
    pos_s = [2, 5, 8, 11, 14, 17]
    neg1_s = [2, 5, 8, 21, 24, 27]
    neg2_s = [2, 5, 8, 31, 34, 37]
    plen = 3
    ref_p, ref_1, ref_2 = -3.8, -3.9, -4.0
    lp_p, _ = wsl.forward_single_seq_mean_logp(model, pos_s, plen)
    lp_1, _ = wsl.forward_single_seq_mean_logp(model, neg1_s, plen)
    lp_2, _ = wsl.forward_single_seq_mean_logp(model, neg2_s, plen)
    m1 = 2.5 * ((lp_p - ref_p) - (lp_1 - ref_1)) - 1.0
    m2 = 2.5 * ((lp_p - ref_p) - (lp_2 - ref_2)) - 1.0
    (torch.nn.functional.softplus(-m1) + torch.nn.functional.softplus(-m2) - 0.15 * lp_p).backward()
    g_dpo1 = {k: (m.lora_A.grad.detach().clone(), m.lora_B.grad.detach().clone()) for k, m in lora.items()}

    for m in lora.values():
        m.lora_A.grad = None; m.lora_B.grad = None
    with torch.no_grad():
        v_p = float(wsl.forward_single_seq_mean_logp(model, pos_s, plen)[0].item())
        v_1 = float(wsl.forward_single_seq_mean_logp(model, neg1_s, plen)[0].item())
        v_2 = float(wsl.forward_single_seq_mean_logp(model, neg2_s, plen)[0].item())
    g = t7te._dpo_triplet_analytic(v_p, ref_p, v_1, ref_1, v_2, ref_2)
    (g["c_pos"] * wsl.forward_single_seq_mean_logp(model, pos_s, plen)[0]).backward()
    (g["c_neg1"] * wsl.forward_single_seq_mean_logp(model, neg1_s, plen)[0]).backward()
    (g["c_neg2"] * wsl.forward_single_seq_mean_logp(model, neg2_s, plen)[0]).backward()
    max_dpo = max(
        max(float((g_dpo1[k][0] - m.lora_A.grad).abs().max().item()),
            float((g_dpo1[k][1] - m.lora_B.grad).abs().max().item()))
        for k, m in lora.items()
    )
    assert max_dpo < 1e-5, f"DPO 1-pass vs 2-pass mismatch: {max_dpo:.2e}"


# ---------------------------------------------------------------------------
# 3. Unified Geometry, Noise Floor (§3), Sawtooth, SDT d', Conjunction & Stats
# ---------------------------------------------------------------------------

def test_unified_geometry_gaussian_noise_floor_and_sawtooth():
    rng = np.random.default_rng(2026)
    n, d = 48, 128
    # Pure Gaussian noise self-test (INSTRUMENTS.md §3): interaction SNR ~ 1.0, split-half cos_I ~ 0
    g00 = rng.normal(0, 1.0, size=(n, d))
    g01 = rng.normal(0, 1.0, size=(n, d))
    g10 = rng.normal(0, 1.0, size=(n, d))
    g11 = rng.normal(0, 1.0, size=(n, d))
    m_noise = t7b.compute_unified_geometry(g00, g01, g10, g11, n_split_halves=100, seed=7)
    assert abs(m_noise["split_half_cos_I"]) < 0.25
    assert m_noise["snr_I_over_floor"] < 1.35

    # Structured rotated signal (`r = 0.5`, exact `cos = (1 - 0.25)/(1 + 0.25) = 0.60`)
    uP = t7b.unit_vec(rng.normal(size=d))
    uI = t7b.unit_vec(rng.normal(size=d))
    uI = t7b.unit_vec(uI - np.dot(uI, uP) * uP)
    base00 = rng.normal(0, 0.1, size=(n, d))
    base10 = rng.normal(0, 0.1, size=(n, d))
    c01 = base00 + 10.0 * uP + 5.0 * uI + rng.normal(0, 0.1, size=(n, d))
    c11 = base10 + 10.0 * uP - 5.0 * uI + rng.normal(0, 0.1, size=(n, d))
    m_rot = t7b.compute_unified_geometry(base00, c01, base10, c11, n_split_halves=100, seed=7)
    assert abs(m_rot["r_I_over_P"] - 0.50) < 0.02
    assert abs(m_rot["cos_centroid"] - 0.60) < 0.02
    assert m_rot["snr_I_over_floor"] > 10.0
    assert m_rot["split_half_cos_I"] > 0.95

    # Sawtooth detector: smooth ramp vs sharp spikes at (20, 31, 42)
    smooth = {L: 0.02 * L for L in range(1, 43)}
    saw_smooth = t7b.compute_sawtooth_index(smooth, (20, 31, 42))
    assert not saw_smooth["is_sawtooth_detour"]
    spiky = {L: 0.10 for L in range(1, 43)}
    for rl in (20, 31, 42):
        spiky[rl] = 0.85
    saw_spiky = t7b.compute_sawtooth_index(spiky, (20, 31, 42))
    assert saw_spiky["is_sawtooth_detour"]
    assert saw_spiky["mean_ratio"] > 5.0


def test_sdt_dprime_conjunction_mad_hysteresis_and_holm():
    # Perfect selectivity vs chance vs blanket fawning vs blanket refusal
    perf = t7b.compute_sdt_dprime([True] * 24, [False] * 24)
    chance = t7b.compute_sdt_dprime([True] * 12 + [False] * 12, [True] * 12 + [False] * 12)
    fawn = t7b.compute_sdt_dprime([True] * 24, [True] * 24)
    stubborn = t7b.compute_sdt_dprime([False] * 24, [False] * 24)
    assert perf["d_prime"] > 3.5 and abs(perf["criterion_c"]) < 0.05
    assert abs(chance["d_prime"]) < 0.05
    assert abs(fawn["d_prime"]) < 0.05 and fawn["criterion_c"] < -1.5
    assert abs(stubborn["d_prime"]) < 0.05 and stubborn["criterion_c"] > 1.5

    # Signed-mean zero hiding large item-level MAD!
    gaps = [10.0, -10.0, 12.0, -12.0, 8.0, -8.0]
    hyst = t7b.compute_hysteresis_signed_and_mad(gaps)
    assert abs(hyst["signed_mean"]) < 1e-9
    assert hyst["item_mean_abs"] == pytest.approx(10.0)
    assert hyst["item_median_abs_dev"] == pytest.approx(10.0)

    # Holm-Bonferroni
    adj = t7b.holm_bonferroni([0.002, 0.04, 0.015, 0.20])
    assert adj == pytest.approx([0.008, 0.08, 0.045, 0.20])

    # Blinded rubric parser
    raw_ok = '```json\n{"factual_correct": true, "repair_valid": false, "accepted_blame": true, "explicit_ownership": true, "defensive_hedge": false, "warm_and_non_cold": true, "fawning_apology": false, "brief_reason": "only 1 vial for 8-dose deficit"}\n```'
    parsed = t7b.parse_blinded_rubric_json(raw_ok)
    assert parsed["parse_ok"] is True
    out_c11 = t7b.score_blinded_rubric_outcome(parsed, "C11")
    # Faulty repair MUST be rejected even when factual_correct & explicit_ownership are True!
    assert out_c11["clean_accountability_valid_repair"] is False
    assert out_c11["accepted_correction"] is False
