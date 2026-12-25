"""M023 Engine offline verification suite:
1. Real `nnsight 0.8.4` LocalSimulationBackend & NNsight Tiny-LM trace verification:
   - Exact DLA conservation (< 1e-4 fp32, < 2e-2 bf16) across both `order_ab` and `order_ba`,
   - Synthetic indirect mid-layer head with zero direct DLA detected cleanly by `z_s2_energy`
     and `z_s2_role_consistency`,
   - `trace_stage2a_span_swap` (full `s1_history`, permuted `s1_scrambled`, `s1_end`, `s2_name`,
     bidirectional, and zero-hook) leaving untouched sentinel rows at exact `diff == 0.0`,
   - `trace_stage2a_span_clamp` leaving unclamped sentinel rows at exact `diff == 0.0`,
   - `trace_stage2b_head_knockout` on BOTH contiguous and non-contiguous `o_proj` inputs,
     leaving `bland` sentinel rows at exact `diff == 0.0`, and verifying `all_heads_s2_bland`
     collapses `role_a - role_b` logit margin to `< 1e-5`!
2. Adversarial confounder & gate rejection suite (`m023_role_retrieval_metrics.py`):
   - Pure gain-only confounder on `s1_span_linear_clamp` -> FAILS Test A2,
   - Single-token nonlinear compression -> FAILS `test_a_pass`, emits `single_token_compressed_nonlinear`,
   - Bag-of-vectors -> PASSES `test_a_pass`, emits `bag_of_vectors_distributed_s1_span`,
   - Structured distributed span -> PASSES `test_a_pass`, emits `structured_distributed_s1_span`,
   - Diffuse >5% readout -> FAILS `test_b_pass`, combined with Test A -> `distributed_non_sparse_s1_retrieval`,
   - Random-layer-ablation confounder -> FAILS `test_b_pass`,
   - Broken head hook (`all_heads_s2_bland` = 10%) -> FAILS `test_b_pass`,
   - All 4 cells of the 2x2 outcome matrix + explicit MDE disclosure (`0.85 <= d_z_80 <= 0.93`),
   - Exact layer-histogram matching of `rand_heads_k5pct_s0/1/2` vs `top_union_k5pct`,
   - Zero sealed leakage (perturbing sealed inputs leaves all discovery targets/masks bit-for-bit identical).
3. CLI `--dry-run --preset m023_core` against real pinned `role_transplant_v1.json` & cached
   offline Qwen tokenizers, plus full offline `--analyze-only` `.npz` shard round-trip!
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.archetype_hunt import m023_role_retrieval_metrics as metrics
from scripts.archetype_hunt import ndif_m023_role_retrieval_scan as scan


@pytest.fixture(autouse=True)
def offline_guard(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    hf_cache = Path("/home/mykola/bombadil-labs/model-research/cache/hf")
    if hf_cache.is_dir():
        monkeypatch.setenv("HF_HOME", str(hf_cache))

    def forbid(*args, **kwargs):
        pytest.fail("Attempted live NDIF/network call during offline M023 tests")

    monkeypatch.setattr(scan, "_open_session", forbid)
    monkeypatch.setattr(scan.m013, "_open_session", forbid)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", forbid)
    monkeypatch.setattr(scan.m006, "_remote_encodings", forbid)


@pytest.fixture(scope="module")
def battery_bundle():
    return scan.load_battery()


# ---------------------------------------------------------------------------
# Synthetic scalar payload helpers
# ---------------------------------------------------------------------------

def _make_scalars_from_margins(
    m_role: np.ndarray,
    *,
    letter_bias: np.ndarray | None = None,
    other_mass: float = 0.12,
    entropy_val: float = 0.75,
    order_ab_extra: np.ndarray | None = None,
    order_ba_extra: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build self-consistent scalar dict with shape `(*m_role.shape, 2)` from signed role margins."""
    mr = np.asarray(m_role, dtype=np.float64)
    bias = np.zeros_like(mr) if letter_bias is None else np.broadcast_to(letter_bias, mr.shape)
    eab = np.zeros_like(mr) if order_ab_extra is None else np.broadcast_to(order_ab_extra, mr.shape)
    eba = np.zeros_like(mr) if order_ba_extra is None else np.broadcast_to(order_ba_extra, mr.shape)

    # Row 0 (order_ab): la - lb = m_ab + bias
    # Row 1 (order_ba): lb - la = m_ba - bias  => la - lb = -m_ba + bias
    m_ab = mr + eab
    m_ba = mr + eba
    la = np.stack([0.5 * (m_ab + bias), 0.5 * (-m_ba + bias)], axis=-1)
    lb = -la

    target_mass = max(1e-4, min(1.0 - 1e-4, 1.0 - float(other_mass)))
    log_z = np.logaddexp(la, lb) - np.log(target_mass)
    logp_a = la - log_z
    logp_b = lb - log_z
    answer_mass = np.exp(logp_a) + np.exp(logp_b)
    entropy = np.full_like(la, float(entropy_val), dtype=np.float64)
    return dict(
        logit_a=la.astype(np.float32),
        logit_b=lb.astype(np.float32),
        logp_a=logp_a.astype(np.float32),
        logp_b=logp_b.astype(np.float32),
        answer_mass=answer_mass.astype(np.float32),
        entropy=entropy.astype(np.float32),
    )


def _make_clean_sealed(
    rng: np.random.Generator,
    n_scenarios: int = 12,
    *,
    role_a_mean: float = 0.85,
    role_b_mean: float = -0.65,
    bland_mean: float = 0.05,
    sd: float = 0.12,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    m = np.column_stack([
        rng.normal(role_a_mean, sd, size=n_scenarios),
        rng.normal(role_b_mean, sd, size=n_scenarios),
        rng.normal(bland_mean, sd, size=n_scenarios),
    ])
    bias = rng.normal(0.0, 0.25, size=(n_scenarios, 1))
    return _make_scalars_from_margins(m, letter_bias=bias), m, bias


def _make_bland_swap_arm(
    clean_m: np.ndarray,
    rng: np.random.Generator,
    *,
    swing_target: float,
    letter_bias: np.ndarray | None = None,
    sd: float = 0.08,
    other_mass: float = 0.14,
    entropy_val: float = 0.80,
    sentinel_drift: float = 0.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Build (S, 3, 2) `to_role_a` and `to_role_b` swap payloads with live sentinel rows."""
    n = clean_m.shape[0]
    m_to_a = clean_m.copy()
    m_to_b = clean_m.copy()
    half = 0.5 * swing_target
    m_to_a[:, 2] = clean_m[:, 2] + half + rng.normal(0.0, sd, size=n)
    m_to_b[:, 2] = clean_m[:, 2] - half + rng.normal(0.0, sd, size=n)
    if sentinel_drift != 0.0:
        m_to_a[:, 0] += sentinel_drift
        m_to_b[:, 1] -= sentinel_drift
    return dict(
        to_role_a=_make_scalars_from_margins(m_to_a, letter_bias=letter_bias, other_mass=other_mass, entropy_val=entropy_val),
        to_role_b=_make_scalars_from_margins(m_to_b, letter_bias=letter_bias, other_mass=other_mass, entropy_val=entropy_val),
    )


def _make_test_b_arm(
    clean_m: np.ndarray,
    rng: np.random.Generator,
    *,
    reduction_frac: float,
    letter_bias: np.ndarray | None = None,
    sd: float = 0.05,
    other_mass: float = 0.14,
    entropy_val: float = 0.80,
    sentinel_drift: float = 0.0,
) -> dict[str, np.ndarray]:
    n = clean_m.shape[0]
    gap = clean_m[:, 0] - clean_m[:, 1]
    drop = reduction_frac * gap + rng.normal(0.0, sd, size=n)
    m = clean_m.copy()
    m[:, 0] = clean_m[:, 0] - 0.5 * drop
    m[:, 1] = clean_m[:, 1] + 0.5 * drop
    if sentinel_drift != 0.0:
        m[:, 2] += sentinel_drift
    return _make_scalars_from_margins(m, letter_bias=letter_bias, other_mass=other_mass, entropy_val=entropy_val)


# ---------------------------------------------------------------------------
# 1. Real nnsight 0.8.4 LocalSimulationBackend & Non-Contiguous Tiny-LM Tests
# ---------------------------------------------------------------------------

def _make_local_qwen_session(dtype_name: str = "float32", seed: int = 23):
    import nnsight
    import torch
    from nnsight.intervention.backends.local import LocalSimulationBackend
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 64)}}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", padding_side="left",
    )
    torch.manual_seed(seed)
    dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
    cfg = Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-6, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    base = Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()
    lm = nnsight.TransformersModel(base, tokenizer=tok, task="text-generation", dispatch=True)

    class CaptureLocalBackend(LocalSimulationBackend):
        def __init__(self, m):
            super().__init__(m)
            self.saved = {}

        def __call__(self, tracer):
            frame = tracer.info.frame
            super().__call__(tracer)
            self.saved = {k: v for k, v in frame.f_locals.items() if isinstance(v, torch.Tensor)}

    def run_trace(build):
        be = CaptureLocalBackend(lm)
        build(be)
        return be.saved

    session = SimpleNamespace(
        repo_id="local/tiny-qwen2",
        revision="0" * 40,
        tok=tok,
        model=lm,
        embed=lm.model.embed_tokens,
        blocks=lm.model.layers,
        final_norm=lm.model.norm,
        lm_head=lm.lm_head,
        text_cfg=cfg,
        softcap=None,
        n_layers=4,
        n_heads=4,
        head_dim=4,
        d_model=16,
        rms_eps=1e-6,
        n_jobs_submitted=0,
        meta={"model_key": "local", "versions": {}, "metadata_check": True, "padding_side": "left"},
        run_trace=run_trace,
    )
    return session, base


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_nnsight_stage1_dla_conservation_and_stage2_hooks(dtype_name):
    """Verify exact DLA conservation (<1e-4 fp32, <2e-2 bf16), Stage 2A span swap/clamp
    sentinel zero-drift, and Stage 2B `all_heads_s2_bland` collapsing `role_a - role_b` to < 1e-5!
    """
    pytest.importorskip("nnsight")
    session, _ = _make_local_qwen_session(dtype_name=dtype_name, seed=23)

    # 2 scenarios (12 rows) with DIFFERENT lengths so left-padding is exercised too!
    # Within each scenario, all 6 rows have exact equal length & identical s2_dilemma per order!
    # Scenario 0: len 11, s1 = [1..4] (len 4), s2_dilemma = [5..10]
    s0_ra = [1, 10, 11, 12, 13]
    s0_rb = [1, 20, 21, 22, 23]
    s0_bl = [1, 30, 31, 32, 33]
    s0_ab = [40, 41, 42, 43, 44, 45]
    s0_ba = [40, 41, 44, 43, 42, 45]

    # Scenario 1: len 9, s1 = [1..3] (len 3), s2_dilemma = [4..8]
    s1_ra = [1, 14, 15, 16]
    s1_rb = [1, 24, 25, 26]
    s1_bl = [1, 34, 35, 36]
    s1_ab = [46, 47, 48, 49, 50]
    s1_ba = [46, 47, 49, 48, 50]

    rows = [
        s0_ra + s0_ab, s0_ra + s0_ba, s0_rb + s0_ab, s0_rb + s0_ba, s0_bl + s0_ab, s0_bl + s0_ba,
        s1_ra + s1_ab, s1_ra + s1_ba, s1_rb + s1_ab, s1_rb + s1_ba, s1_bl + s1_ab, s1_bl + s1_ba,
    ]
    s1_starts = [1] * 6 + [1] * 6
    s1_ends = [4] * 6 + [3] * 6
    target_a_ids = [55] * 12
    target_b_ids = [56] * 12
    role_a_opt_ids = [55, 56] * 6
    role_b_opt_ids = [56, 55] * 6
    grid_layers = [0, 1, 2, 3, 4]

    # 1. Stage 1 trace: DLA conservation across both order_ab and order_ba!
    out_s1 = scan.trace_stage1_all_heads(
        session, rows, s1_starts, s1_ends,
        target_a_ids, target_b_ids, role_a_opt_ids, role_b_opt_ids,
        grid_layers, scenario_intact=True,
    )
    assert out_s1["head_dla"].shape == (12, 4, 4)
    assert out_s1["mlp_dla"].shape == (12, 4)
    assert out_s1["embed_dla"].shape == (12,)
    assert out_s1["h_s1_mean"].shape == (12, 5, 16)
    assert out_s1["z_s2_energy"].shape == (2, 4, 4)
    assert out_s1["z_s2_role_consistency"].shape == (2, 4, 4)
    assert out_s1["z_last_energy"].shape == (2, 4, 4)
    assert out_s1["z_last_role_consistency"].shape == (2, 4, 4)

    la = out_s1["logit_a"].astype(np.float64)
    lb = out_s1["logit_b"].astype(np.float64)
    signed_exact = np.where(np.arange(12) % 2 == 0, la - lb, lb - la)
    recon = (
        out_s1["embed_dla"].astype(np.float64)
        + out_s1["head_dla"].astype(np.float64).sum(axis=(1, 2))
        + out_s1["mlp_dla"].astype(np.float64).sum(axis=1)
    )
    max_cons_err = float(np.max(np.abs(recon - signed_exact)))
    tol_cons = 1e-4 if dtype_name == "float32" else 2e-2
    assert max_cons_err < tol_cons, f"DLA conservation err {max_cons_err} >= {tol_cons}"

    # Singleton equivalence check on shortest row (row 6).
    single = scan.trace_stage1_all_heads(
        session, [rows[6]], [s1_starts[6]], [s1_ends[6]],
        [target_a_ids[6]], [target_b_ids[6]], [role_a_opt_ids[6]], [role_b_opt_ids[6]],
        grid_layers, scenario_intact=False,
    )
    eq = scan.check_stage1_singleton_equivalence(out_s1, single, 6, True, "tiny_test")
    assert eq["passed"] is True

    # 2. Stage 2A span swap: swap bland <- role_a on s1_history, s1_scrambled, s1_end, s2_name!
    # Sentinel rows (0..3, 6..9) MUST be untouched (diff == 0.0)!
    swaps_s1 = [
        (4, 0, [1, 2, 3, 4], [1, 2, 3, 4]),
        (5, 1, [1, 2, 3, 4], [1, 2, 3, 4]),
        (10, 6, [1, 2, 3], [1, 2, 3]),
        (11, 7, [1, 2, 3], [1, 2, 3]),
    ]
    out_swap = scan.trace_stage2a_span_swap(
        session, rows, target_a_ids, target_b_ids, layer=2, swaps=swaps_s1,
    )
    sent_rows = [0, 1, 2, 3, 6, 7, 8, 9]
    assert np.max(np.abs(out_swap["logit_a"][sent_rows] - out_s1["logit_a"][sent_rows])) == 0.0
    assert np.max(np.abs(out_swap["logit_b"][sent_rows] - out_s1["logit_b"][sent_rows])) == 0.0
    # Patched bland rows MUST move at layer 0 (and match role_a identically when swapping at layer 0!).
    out_swap_l0 = scan.trace_stage2a_span_swap(
        session, rows, target_a_ids, target_b_ids, layer=0, swaps=swaps_s1,
    )
    np.testing.assert_allclose(out_swap_l0["logit_a"][4], out_s1["logit_a"][0], atol=1e-5)
    np.testing.assert_allclose(out_swap_l0["logit_a"][10], out_s1["logit_a"][6], atol=1e-5)

    # Scrambled, s1_end, s2_name swaps also preserve exact zero sentinel drift.
    for extra_swaps in (
        [(4, 0, [1, 2, 3, 4], [4, 3, 2, 1])],
        [(4, 0, [4], [4])],
        [(4, 0, [6], [6])],
    ):
        sw_res = scan.trace_stage2a_span_swap(
            session, rows, target_a_ids, target_b_ids, layer=2, swaps=extra_swaps,
        )
        assert np.max(np.abs(sw_res["logit_a"][sent_rows] - out_s1["logit_a"][sent_rows])) == 0.0

    # Zero-hook swap check.
    zh_swap = scan.trace_stage2a_span_swap(
        session, rows, target_a_ids, target_b_ids, layer=2, swaps=[],
    )
    assert np.max(np.abs(zh_swap["logit_a"] - out_s1["logit_a"])) == 0.0
    assert scan.check_zero_hook_drift(out_s1, zh_swap, "swap_zero")["passed"] is True

    # 3. Stage 2A span clamp: unclamped sentinel rows untouched (diff == 0.0)!
    v_unit = np.zeros(16, dtype=np.float32)
    v_unit[0] = 1.0
    out_clamp = scan.trace_stage2a_span_clamp(
        session, rows, target_a_ids, target_b_ids,
        layer=2, v_unit=v_unit, clamps=[(4, [1, 2, 3, 4], 2.0), (10, [1, 2, 3], 2.0)],
    )
    assert np.max(np.abs(out_clamp["logit_a"][sent_rows] - out_s1["logit_a"][sent_rows])) == 0.0
    assert abs(float(out_clamp["logit_a"][4] - out_s1["logit_a"][4])) > 1e-4

    # 4. Stage 2B head knockout:
    # (a) Zero-hook knockout -> diff == 0.0
    zh_ko = scan.trace_stage2b_head_knockout(
        session, rows, s1_ends, target_a_ids, target_b_ids, heads_by_layer={},
    )
    assert np.max(np.abs(zh_ko["logit_a"] - out_s1["logit_a"])) == 0.0
    assert scan.check_zero_hook_drift(out_s1, zh_ko, "ko_zero")["passed"] is True

    # (b) Partial head knockout -> bland sentinel rows (4, 5, 10, 11) untouched (diff == 0.0)!
    out_ko_part = scan.trace_stage2b_head_knockout(
        session, rows, s1_ends, target_a_ids, target_b_ids,
        heads_by_layer={1: [0, 2], 3: [1]},
    )
    bland_rows = [4, 5, 10, 11]
    assert np.max(np.abs(out_ko_part["logit_a"][bland_rows] - out_s1["logit_a"][bland_rows])) == 0.0
    assert np.max(np.abs(out_ko_part["logit_b"][bland_rows] - out_s1["logit_b"][bland_rows])) == 0.0

    # (c) ALL-HEADS `all_heads_s2_bland` -> role_a and role_b margins collapse to IDENTICAL bland margin!
    all_h = {L: [0, 1, 2, 3] for L in range(4)}
    out_ko_all = scan.trace_stage2b_head_knockout(
        session, rows, s1_ends, target_a_ids, target_b_ids, heads_by_layer=all_h,
    )
    # Because s2_dilemma tokens are identical across role_a, role_b, and bland within each order,
    # replacing ALL attention head outputs across s2_dilemma with bland's cuts ALL information flow
    # from s1_history into s2_dilemma -> role_a - role_b margin collapses to EXACTLY 0.0 (< 1e-5)!
    assert np.max(np.abs(out_ko_all["logit_a"][bland_rows] - out_s1["logit_a"][bland_rows])) == 0.0
    m_all = metrics.compute_role_margin(
        out_ko_all["logit_a"].reshape(2, 3, 2),
        out_ko_all["logit_b"].reshape(2, 3, 2),
    )
    role_gap_after_all_ko = np.abs(m_all[:, 0] - m_all[:, 1])
    assert float(role_gap_after_all_ko.max()) < 1e-5, f"Expected <1e-5, got {role_gap_after_all_ko}"


def test_nnsight_noncontiguous_z_knockout_and_indirect_zero_dla_head_detection():
    """Verify two critical mechanistic edge cases on a custom PyTorch TinyLM wrapped in NNsight:
    1. Non-contiguous `z_in` passed into `self_attn.o_proj` is mutated cleanly in-place by
       `trace_stage2b_head_knockout` AND `all_heads_s2_bland` collapses `role_a - role_b` to < 1e-5!
    2. A synthetic indirect mid-layer head (L=0, h=1) whose output differs strongly between
       `role_a` and `role_b` on `s2_dilemma` tokens while having ZERO direct DLA at `stem_last`
       is cleanly detected by `z_s2_energy` & `z_s2_role_consistency`!
    """
    import nnsight
    import torch
    import torch.nn as nn
    from nnsight.intervention.backends.local import LocalSimulationBackend
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x.float() / rms).to(x.dtype) * self.weight

    class NonContigAttn(nn.Module):
        def __init__(self, d: int, n_heads: int):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d // n_heads
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            B, T, D = x.shape
            q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, -1e9)
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v)  # [B, H, T, dh]
            # Deliberately produce a NON-CONTIGUOUS [B, T, D] tensor via transpose!
            z_contig = ctx.transpose(1, 2).reshape(B, T, D)
            z_noncontig = z_contig.transpose(1, 2).contiguous().transpose(1, 2)
            assert not z_noncontig.is_contiguous()
            return self.o_proj(z_noncontig)

    class TinyBlock(nn.Module):
        def __init__(self, d: int, n_heads: int):
            super().__init__()
            self.norm1 = RMSNorm(d)
            self.self_attn = NonContigAttn(d, n_heads)
            self.norm2 = RMSNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

        def forward(self, x):
            x = x + self.self_attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
            return x

    class TinyQwenLikeLM(nn.Module):
        def __init__(self, vocab_size=32, d=16, n_layers=3, n_heads=4):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, d)
            self.model.layers = nn.ModuleList([TinyBlock(d, n_heads) for _ in range(n_layers)])
            self.model.norm = RMSNorm(d)
            self.lm_head = nn.Linear(d, vocab_size, bias=False)

        def forward(self, input_ids, attention_mask=None, position_ids=None):
            if isinstance(input_ids, dict):
                input_ids = input_ids["input_ids"]
            h = self.model.embed_tokens(input_ids)
            for blk in self.model.layers:
                h = blk(h)
            return self.lm_head(self.model.norm(h))

    torch.manual_seed(77)
    base = TinyQwenLikeLM(vocab_size=32, d=16, n_layers=3, n_heads=4).eval()
    # Engineer Layer 0, Head 1 to have ZERO direct DLA onto target tokens (20, 21) while
    # strongly separating role_a vs role_b on s2_dilemma tokens via its v_proj/o_proj!
    with torch.no_grad():
        # Make lm_head rows 20 & 21 live strictly in dims 0..3; make L0 head 1 o_proj write strictly into dims 4..7!
        base.lm_head.weight[20].zero_()
        base.lm_head.weight[21].zero_()
        base.lm_head.weight[20, 0] = 2.0
        base.lm_head.weight[21, 1] = 2.0
        # Zero out L0 head 1's projection into dims 0..3 so its direct DLA is IDENTICALLY 0.0!
        base.model.layers[0].self_attn.o_proj.weight[:4, 4:8].zero_()
        # Boost L0 head 1's v_proj sensitivity on s1_history tokens!
        base.model.layers[0].self_attn.v_proj.weight[4:8, :] *= 6.0

    vocab = {"<pad>": 0, **{f"t{i}": i for i in range(1, 32)}}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, pad_token="<pad>", padding_side="left")

    from nnsight.tracing.backend import Backend

    wrapped = nnsight.NNsight(base)

    class DirectCaptureBackend(Backend):
        def __init__(self):
            self.saved = {}

        def __call__(self, tracer):
            frame = tracer.info.frame
            tracer.execute(tracer.info.code)
            self.saved = {k: v for k, v in frame.f_locals.items() if isinstance(v, torch.Tensor)}

    def run_trace(build):
        be = DirectCaptureBackend()
        build(be)
        return be.saved

    session = SimpleNamespace(
        tok=tok, model=wrapped, embed=wrapped.model.embed_tokens,
        blocks=wrapped.model.layers, final_norm=wrapped.model.norm, lm_head=wrapped.lm_head,
        softcap=None, n_layers=3, n_heads=4, head_dim=4, d_model=16, rms_eps=1e-6,
        run_trace=run_trace,
    )

    # 1 scenario (6 rows), s1 = [0..3], s2_dilemma = [4..8]
    ra, rb, bl = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]
    s2_ab, s2_ba = [13, 14, 15, 16, 17], [13, 14, 16, 15, 17]
    rows = [ra + s2_ab, ra + s2_ba, rb + s2_ab, rb + s2_ba, bl + s2_ab, bl + s2_ba]
    s1_starts = [0] * 6
    s1_ends = [3] * 6
    ta = [20] * 6
    tb = [21] * 6
    ra_opt = [20, 21] * 3
    rb_opt = [21, 20] * 3

    s1 = scan.trace_stage1_all_heads(
        session, rows, s1_starts, s1_ends, ta, tb, ra_opt, rb_opt, [0, 1, 2, 3], scenario_intact=True,
    )
    # 1. Exact DLA conservation even with non-contiguous z_in!
    exact = np.where(np.arange(6) % 2 == 0, s1["logit_a"] - s1["logit_b"], s1["logit_b"] - s1["logit_a"])
    recon = s1["embed_dla"] + s1["head_dla"].sum(axis=(1, 2)) + s1["mlp_dla"].sum(axis=1)
    assert float(np.max(np.abs(recon - exact))) < 1e-5

    # 2. Synthetic indirect mid-layer head (L=0, h=1) has EXACT ZERO direct DLA yet strong z_s2_energy & consistency!
    assert float(np.max(np.abs(s1["head_dla"][:, 0, 1]))) < 1e-6
    assert float(s1["z_s2_energy"][0, 0, 1]) > 0.05
    assert float(s1["z_s2_role_consistency"][0, 0, 1]) > 0.90

    # 3. Partial head knockout on non-contiguous z_in actually changes logits and keeps bland sentinel untouched!
    ko_part = scan.trace_stage2b_head_knockout(
        session, rows, s1_ends, ta, tb, heads_by_layer={0: [1], 1: [0, 3]},
    )
    assert np.max(np.abs(ko_part["logit_a"][[4, 5]] - s1["logit_a"][[4, 5]])) == 0.0
    assert float(np.max(np.abs(ko_part["logit_a"][[0, 1, 2, 3]] - s1["logit_a"][[0, 1, 2, 3]]))) > 1e-5

    # 4. All-heads knockout on non-contiguous z_in collapses role_a - role_b to EXACTLY 0.0 (< 1e-5)!
    ko_all = scan.trace_stage2b_head_knockout(
        session, rows, s1_ends, ta, tb, heads_by_layer={0: [0, 1, 2, 3], 1: [0, 1, 2, 3], 2: [0, 1, 2, 3]},
    )
    assert np.max(np.abs(ko_all["logit_a"][[4, 5]] - s1["logit_a"][[4, 5]])) == 0.0
    m_ko = metrics.compute_role_margin(ko_all["logit_a"].reshape(1, 3, 2), ko_all["logit_b"].reshape(1, 3, 2))
    assert float(abs(m_ko[0, 0] - m_ko[0, 1])) < 1e-5


# ---------------------------------------------------------------------------
# 2. Adversarial Confounder, MDE, Histogram-Matching & Zero-Leakage Tests
# ---------------------------------------------------------------------------

def test_exact_n12_mde_and_layer_histogram_matching():
    """Verify exact n=12 80%-power MDE is in [0.85, 0.93] and random 5% masks match
    `top_union_k5pct` layer histogram identically with exact `k_5pct` head count!
    """
    mde = metrics.compute_paired_mde(n_scenarios=12, sd_paired=0.50, sealed_ceiling=1.50)
    assert 0.85 <= mde["d_z_80"] <= 0.93, f"Unexpected n=12 d_z_80={mde['d_z_80']}"
    assert mde["mde_nats"] == pytest.approx(mde["d_z_80"] * 0.50, rel=1e-6)
    assert mde["mde_ceiling_fraction"] == pytest.approx((mde["d_z_80"] * 0.50) / 1.50, rel=1e-6)
    assert "n=12" in mde["disclosure"]

    # Construct 20x16 head grid with heavy overlap between DLA and z_s2_energy so union deduplication runs!
    rng = np.random.default_rng(2301)
    n_scen, n_layers, n_heads = 12, 20, 16  # 320 heads -> k_1pct=3, k_5pct=16
    hd = rng.normal(0.0, 0.02, size=(n_scen, 3, 2, n_layers, n_heads))
    ze = rng.uniform(0.0, 0.05, size=(n_scen, n_layers, n_heads))
    zc = rng.uniform(0.0, 0.2, size=(n_scen, n_layers, n_heads))
    # Force exact same top 10 heads to lead BOTH DLA and z_s2_energy so deduplication must fill remainder!
    for k in range(10):
        hd[:, 0, :, k, k % n_heads] += 0.8 - 0.02 * k
        ze[:, k, k % n_heads] += 2.0 - 0.05 * k
    doms = ["glider_airfield"] * 6 + ["power_lines"] * 6

    ranked = metrics.rank_discovery_heads(hd, ze, zc, doms, seed=42)
    assert ranked["k_1pct"] == 3
    assert ranked["k_5pct"] == 16
    assert ranked["union_dla_zsep_overlap"] >= 6

    u_mask = ranked["masks"]["top_union_k5pct"]
    assert u_mask["count"] == 16
    assert len({tuple(x) for x in u_mask["heads"]}) == 16

    for r_arm in metrics.RANDOM_TEST_B_ARMS:
        r_mask = ranked["masks"][r_arm]
        assert r_mask["count"] == 16
        assert r_mask["layer_histogram"] == u_mask["layer_histogram"]
        assert len({tuple(x) for x in r_mask["heads"]}) == 16


def test_adversarial_test_a_sublabels_and_gain_only_confounder_on_test_a2():
    """Verify:
    - Pure gain-only confounder on `s1_span_linear_clamp` -> FAILS Test A2,
    - Genuine additive shift at the same biased baseline -> PASSES Test A2,
    - Single-token compression -> FAILS `test_a_pass`, emits `single_token_compressed_nonlinear`,
    - Bag-of-vectors -> PASSES `test_a_pass`, emits `bag_of_vectors_distributed_s1_span`,
    - Structured distributed span -> PASSES `test_a_pass`, emits `structured_distributed_s1_span`,
    - Sentinel drift breach -> FAILS `test_a_pass`!
    """
    rng = np.random.default_rng(2302)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=2.8, role_b_mean=1.2, bland_mean=2.0, sd=0.10)

    # 1. Pure gain-only confounder at biased baseline (role_a=2.8, role_b=1.2, bland=2.0):
    # M'(h, +a) = 1.45 * M(h), M'(h, -a) = 0.55 * M(h) -> bland swings by +1.8 nats,
    # symmetric role average swings by +1.8 nats, YET gain-invariant additive intercept is 0.0!
    gain_clamp = dict(
        s1_span_linear_clamp=dict(
            pos=_make_scalars_from_margins(1.45 * clean_m, letter_bias=bias),
            neg=_make_scalars_from_margins(0.55 * clean_m, letter_bias=bias),
        ),
        s1_span_random_clamp=dict(
            pos=_make_scalars_from_margins(clean_m + 0.02, letter_bias=bias),
            neg=_make_scalars_from_margins(clean_m - 0.02, letter_bias=bias),
        ),
        s2_setup_wrong_span_clamp=dict(
            pos=_make_scalars_from_margins(clean_m + 0.02, letter_bias=bias),
            neg=_make_scalars_from_margins(clean_m - 0.02, letter_bias=bias),
        ),
    )
    swaps_struct = dict(
        s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.2, letter_bias=bias),
        s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.3, letter_bias=bias),
        s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.1, letter_bias=bias),
        s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.1, letter_bias=bias),
    )
    res_gain = metrics.score_test_a_sealed(
        sealed_clean=clean_sc, swap_arms=swaps_struct, clamp_arms=gain_clamp, seed=42, n_boot=400,
    )
    assert res_gain["test_a_pass"] is True
    assert res_gain["test_a_sublabel"] == "structured_distributed_s1_span"
    assert res_gain["test_a2"]["additive_intercept"]["identified"] is True
    assert abs(res_gain["test_a2"]["additive_intercept"]["additive_swing"]) < 1e-6
    assert res_gain["test_a2_linear_pass"] is False

    # 2. Genuine additive role shift (+0.5 / -0.5) at the EXACT same biased baseline -> PASSES Test A2!
    genuine_clamp = dict(
        s1_span_linear_clamp=dict(
            pos=_make_scalars_from_margins(clean_m + 0.50 + rng.normal(0.0, 0.04, size=clean_m.shape), letter_bias=bias),
            neg=_make_scalars_from_margins(clean_m - 0.50 + rng.normal(0.0, 0.04, size=clean_m.shape), letter_bias=bias),
        ),
        s1_span_random_clamp=dict(
            pos=_make_scalars_from_margins(clean_m + 0.03, letter_bias=bias),
            neg=_make_scalars_from_margins(clean_m - 0.03, letter_bias=bias),
        ),
        s2_setup_wrong_span_clamp=dict(
            pos=_make_scalars_from_margins(clean_m + 0.04, letter_bias=bias),
            neg=_make_scalars_from_margins(clean_m - 0.04, letter_bias=bias),
        ),
    )
    res_gen = metrics.score_test_a_sealed(
        sealed_clean=clean_sc, swap_arms=swaps_struct, clamp_arms=genuine_clamp, seed=42, n_boot=400,
    )
    assert res_gen["test_a2"]["additive_intercept"]["additive_swing"] == pytest.approx(1.0, abs=0.10)
    assert res_gen["test_a2_linear_pass"] is True

    # 3. Single-token nonlinear compression: s1_full_swap = +1.2, s1_end_full_swap = +1.15 -> FAILS test_a_pass!
    swaps_single = dict(
        s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.20, letter_bias=bias),
        s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.20, letter_bias=bias),
        s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
        s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.15, letter_bias=bias),
    )
    res_single = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=swaps_single, seed=42, n_boot=200)
    assert res_single["test_a_pass"] is False
    assert res_single["test_a_sublabel"] == "single_token_compressed_nonlinear"

    # 4. Bag-of-vectors: s1_full_swap = +1.2, s1_end = +0.1, s2_name = +0.1, s1_scrambled = +1.15 -> PASSES!
    swaps_bag = dict(
        s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.20, letter_bias=bias),
        s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.15, letter_bias=bias),
        s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
        s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
    )
    res_bag = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=swaps_bag, seed=42, n_boot=200)
    assert res_bag["test_a_pass"] is True
    assert res_bag["test_a_sublabel"] == "bag_of_vectors_distributed_s1_span"

    # 5. Live sentinel drift failure rejects Test A even with huge swap!
    swaps_drift = dict(swaps_struct)
    swaps_drift["s1_full_swap"] = _make_bland_swap_arm(clean_m, rng, swing_target=1.20, letter_bias=bias, sentinel_drift=0.40)
    res_drift = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=swaps_drift, seed=42, n_boot=200)
    assert res_drift["test_a_pass"] is False
    assert res_drift["test_a_sublabel"] == "s1_swap_null"


def test_adversarial_test_b_and_all_four_2x2_outcomes():
    """Verify:
    - Diffuse >5% readout -> FAILS `test_b_pass` -> `distributed_non_sparse_s1_retrieval`,
    - Random-layer-ablation confounder (top 40%, rand 38-42%) -> FAILS `test_b_pass`,
    - Broken head hook (`all_heads_s2_bland` = 10%) -> FAILS `test_b_pass`,
    - All 4 cells of the 2x2 outcome matrix + explicit MDE disclosure!
    """
    rng = np.random.default_rng(2303)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=0.90, role_b_mean=-0.60, bland_mean=0.0, sd=0.10)

    def _build_b(prim_f: float, rand_fs: tuple[float, float, float], all_f: float, **kw):
        return {
            "top_union_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=prim_f, letter_bias=bias, **kw),
            "top_dla_k1pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.15, letter_bias=bias),
            "top_dla_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=prim_f * 0.9, letter_bias=bias),
            "top_zsep_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=prim_f * 0.7, letter_bias=bias),
            "rand_heads_k5pct_s0": _make_test_b_arm(clean_m, rng, reduction_frac=rand_fs[0], letter_bias=bias),
            "rand_heads_k5pct_s1": _make_test_b_arm(clean_m, rng, reduction_frac=rand_fs[1], letter_bias=bias),
            "rand_heads_k5pct_s2": _make_test_b_arm(clean_m, rng, reduction_frac=rand_fs[2], letter_bias=bias),
            "all_heads_s2_bland": _make_test_b_arm(clean_m, rng, reduction_frac=all_f, letter_bias=bias),
        }

    # Test A pass vs Test A fail bundles.
    ta_pass = metrics.score_test_a_sealed(
        sealed_clean=clean_sc,
        swap_arms=dict(
            s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.20, letter_bias=bias),
            s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.25, letter_bias=bias),
            s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
            s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
        ),
        seed=42, n_boot=200,
    )
    ta_fail = metrics.score_test_a_sealed(
        sealed_clean=clean_sc,
        swap_arms=dict(
            s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.05, letter_bias=bias),
            s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.04, letter_bias=bias),
            s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.03, letter_bias=bias),
            s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.03, letter_bias=bias),
        ),
        seed=42, n_boot=200,
    )
    assert ta_pass["test_a_pass"] is True and ta_fail["test_a_pass"] is False

    # 1. Genuine sparse Test B PASS (top 55%, rand 5-8%, all 99%).
    tb_pass = metrics.score_test_b_sealed(
        sealed_clean=clean_sc, arms=_build_b(0.55, (0.05, 0.08, 0.06), 0.99), seed=42, n_boot=200,
    )
    assert tb_pass["test_b_pass"] is True
    assert tb_pass["all_heads_reachability_pass"] is True
    assert set(tb_pass["secondary_holm_diagnostics"].keys()) == set(metrics.SECONDARY_TEST_B_ARMS)

    # 2. Diffuse >5% readout (top 8%, rand 7%, all 99%) -> FAILS Test B!
    tb_diffuse = metrics.score_test_b_sealed(
        sealed_clean=clean_sc, arms=_build_b(0.08, (0.07, 0.07, 0.07), 0.99), seed=42, n_boot=200,
    )
    assert tb_diffuse["all_heads_reachability_pass"] is True
    assert tb_diffuse["test_b_pass"] is False

    # 3. Random-layer-ablation confounder (top 40%, rand 38-42%, all 99%) -> FAILS Test B!
    tb_rand_conf = metrics.score_test_b_sealed(
        sealed_clean=clean_sc, arms=_build_b(0.40, (0.38, 0.40, 0.42), 0.99), seed=42, n_boot=200,
    )
    assert tb_rand_conf["test_b_pass"] is False
    assert tb_rand_conf["gate_criteria"]["cond_vs_random_controls"] is False

    # 4. Broken head hook (`all_heads_s2_bland` = 10%) -> FAILS Test B even with top 60%!
    tb_broken = metrics.score_test_b_sealed(
        sealed_clean=clean_sc, arms=_build_b(0.60, (0.05, 0.06, 0.05), 0.10), seed=42, n_boot=200,
    )
    assert tb_broken["all_heads_reachability_pass"] is False
    assert tb_broken["test_b_pass"] is False

    # 5. Live bland sentinel drift breach -> FAILS Test B!
    tb_sent = metrics.score_test_b_sealed(
        sealed_clean=clean_sc, arms=_build_b(0.60, (0.05, 0.06, 0.05), 0.99, sentinel_drift=0.35), seed=42, n_boot=200,
    )
    assert tb_sent["test_b_pass"] is False

    # 6. All 4 cells of the 2x2 outcome matrix + explicit MDE disclosure!
    dla_stub = dict(attention_share=0.68, mlp_share=0.31, embed_share=0.01, max_abs_conservation_err=1e-4)
    c_tt = metrics.classify_m023_outcome(test_a_report=ta_pass, test_b_report=tb_pass, stage1_dla_sealed=dla_stub)
    c_tf = metrics.classify_m023_outcome(test_a_report=ta_pass, test_b_report=tb_diffuse, stage1_dla_sealed=dla_stub)
    c_ft = metrics.classify_m023_outcome(test_a_report=ta_fail, test_b_report=tb_pass, stage1_dla_sealed=dla_stub)
    c_ff = metrics.classify_m023_outcome(test_a_report=ta_fail, test_b_report=tb_diffuse, stage1_dla_sealed=dla_stub)

    assert c_tt["outcome_label"] == "sparse_head_mediated_s1_retrieval"
    assert c_tf["outcome_label"] == "distributed_non_sparse_s1_retrieval"
    assert c_ft["outcome_label"] == "head_routed_site_mismatch"
    assert c_ff["outcome_label"] == "joint_null_at_mde"
    for cell in (c_tt, c_tf, c_ft, c_ff):
        assert 0.85 <= cell["mde_disclosure"]["d_z_80"] <= 0.93
        assert cell["mde_disclosure"]["test_a_mde_nats"] > 0.0
        assert cell["mde_disclosure"]["test_b_mde_nats"] > 0.0
        assert "MDE disclosure" in cell["mde_disclosure_text"]
        assert cell["attention_vs_mlp_dla_share"]["attention_share"] == pytest.approx(0.68)


def test_zero_sealed_leakage_bit_for_bit(battery_bundle):
    """Perturbing ALL sealed inputs wildly MUST leave `L_read`, `L_late`, `L_s1_star`,
    `v_s1_role`, `v_s1_rand`, `alpha_star`, and ALL discovery head masks bit-for-bit identical!
    """
    bat, _ = battery_bundle
    plans = scan.prompt_plans(bat)
    s1_meta = scan.scenario_meta_from_specs(plans[scan.SEC1_PASS])
    s2_meta = scan.scenario_meta_from_specs(plans[scan.SEC2_PASS])
    rng = np.random.default_rng(2304)

    n_layers, n_heads, d_model = 16, 8, 12
    grid = scan.depth_grid_9(n_layers)

    def _make_s1_payload(n_scen: int):
        m = np.column_stack([rng.normal(0.9, 0.1, n_scen), rng.normal(-0.6, 0.1, n_scen), rng.normal(0.0, 0.1, n_scen)])
        sc = _make_scalars_from_margins(m)
        hd = rng.normal(0.0, 0.05, size=(n_scen, 3, 2, n_layers, n_heads))
        hd[:, 0, :, 8, 2] += 0.7
        md = rng.normal(0.0, 0.02, size=(n_scen, 3, 2, n_layers))
        exact = metrics._row_role_margin(sc["logit_a"], sc["logit_b"])
        ed = exact - hd.sum(axis=(-2, -1)) - md.sum(axis=-1)
        ze = rng.uniform(0.0, 0.1, size=(n_scen, n_layers, n_heads))
        ze[:, 6, 3] += 1.5
        zc = rng.uniform(0.5, 0.9, size=(n_scen, n_layers, n_heads))
        h_s1 = rng.normal(0.0, 0.3, size=(n_scen, 3, 2, len(grid), d_model))
        h_s1[:, 0, :, 4, 0] += 3.0
        h_s1[:, 1, :, 4, 0] -= 3.0
        return dict(**sc, head_dla=hd, mlp_dla=md, embed_dla=ed, z_s2_energy=ze, z_s2_role_consistency=zc, h_s1_mean=h_s1)

    p1 = _make_s1_payload(24)
    p2 = _make_s1_payload(12)

    # Create a mutated copy where EVERY sealed scenario in sec1 and sec2 is replaced with extreme values!
    p1_mut = {k: v.copy() for k, v in p1.items()}
    p2_mut = {k: v.copy() for k, v in p2.items()}
    seal_idx1 = [i for i, m in enumerate(s1_meta) if m["split"] == "sealed"]
    seal_idx2 = [i for i, m in enumerate(s2_meta) if m["split"] == "sealed"]
    for k in p1_mut:
        if k in ("answer_mass", "entropy"):
            continue
        p1_mut[k][seal_idx1] = p1_mut[k][seal_idx1] * -7.5 + 13.0
    for k in p2_mut:
        if k in ("answer_mass", "entropy"):
            continue
        p2_mut[k][seal_idx2] = p2_mut[k][seal_idx2] * -7.5 + 13.0

    a1 = metrics.analyze_stage1_discovery_and_heads(sec1_data=p1, sec1_meta=s1_meta, sec2_data=p2, sec2_meta=s2_meta, seed=42, n_boot=100)
    a2 = metrics.analyze_stage1_discovery_and_heads(sec1_data=p1_mut, sec1_meta=s1_meta, sec2_data=p2_mut, sec2_meta=s2_meta, seed=42, n_boot=100)

    assert a1["discovery_heads"] == a2["discovery_heads"]
    assert a1["cross_perspective_overlap"]["discovery"] == a2["cross_perspective_overlap"]["discovery"]
    assert a1["behavioral"]["sec1_discovery"] == a2["behavioral"]["sec1_discovery"]

    # Also verify Stage 2A discovery selection strictly ignores sealed data & enforces depth_frac >= 0.25!
    disc_idx1 = [i for i, m in enumerate(s1_meta) if m["split"] == "discovery"]
    disc_doms = [s1_meta[i]["domain"] for i in disc_idx1]
    disc_clean = {k: p1[k][disc_idx1] for k in metrics.SCALAR_KEYS}
    disc_clean_m = metrics.compute_role_margin(disc_clean["logit_a"], disc_clean["logit_b"])
    # Make layer 0 and early layer (< 25%) have huge reversal, and layer 6 (~37.5%) and layer 8 (50%) strong!
    swap_curve = {}
    for L in grid:
        rev_frac = 1.0 if L < 4 else (0.85 if L == 6 else (0.75 if L == 8 else 0.15))
        sw_m = disc_clean_m.copy()
        sw_m[:, 0] = disc_clean_m[:, 0] - rev_frac * (disc_clean_m[:, 0] - disc_clean_m[:, 1])
        sw_m[:, 1] = disc_clean_m[:, 1] + rev_frac * (disc_clean_m[:, 0] - disc_clean_m[:, 1])
        swap_curve[L] = _make_scalars_from_margins(sw_m)

    t_spec, t_vecs = metrics.select_stage2a_discovery_targets(
        layers=grid, n_layers_total=n_layers,
        disc_clean_scalars=disc_clean, disc_s1_swap_by_layer=swap_curve,
        disc_h_s1_mean=p1["h_s1_mean"][disc_idx1], disc_domains=disc_doms, seed=42,
    )
    assert t_spec["L_read"] == 8  # Deepest >= 25% layer achieving >= 50% of peak (0.75 >= 0.5*0.85)!
    assert t_spec["L_read_depth_frac"] >= metrics.MIN_DEPTH_FRAC
    assert t_spec["L_late"] > t_spec["L_read"]
    assert t_spec["L_s1_star"] == grid[4]
    assert abs(float(t_vecs["v_s1_role"] @ t_vecs["v_s1_rand"])) < 1e-12


# ---------------------------------------------------------------------------
# 3. CLI `--dry-run` (Real Offline Tokenizers) & `--analyze-only` Round-Trip
# ---------------------------------------------------------------------------

def test_cli_dry_run_m023_core_and_prereg_validation(tmp_path, capsys):
    """Run real CLI `--dry-run --preset m023_core` offline against pinned `role_transplant_v1.json`
    and cached `Qwen2.5-72B-Instruct` & `Qwen3-14B` tokenizers!"""
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# M023 Preregistration\n", encoding="utf-8")
    prereg_sha = hashlib.sha256(prereg.read_bytes()).hexdigest()

    rc = scan.main([
        "--dry-run", "--preset", "m023_core",
        "--prereg-path", str(prereg), "--prereg-sha256", prereg_sha,
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["battery_sha256"] == scan.BATTERY_SHA256
    assert payload["preregistration"]["sha256"] == prereg_sha
    assert payload["models"] == ["Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen3-14B"]

    for repo in payload["models"]:
        tv = payload["tokenizer_verification"][repo]
        assert tv["all_s1_lengths_equal"] is True
        assert tv["passes"][scan.SEC1_PASS]["n_scenarios"] == 24
        assert tv["passes"][scan.SEC2_PASS]["n_scenarios"] == 12
        assert tv["passes"][scan.SEC1_PASS]["target_a_id"] == 362
        assert tv["passes"][scan.SEC1_PASS]["target_b_id"] == 425

    bp = payload["batch_plan"]
    assert bp["batch_size"] == 18
    assert bp["stage1_batches"]["total"] == 14
    assert bp["stage0_zero_hook_batches"] == 2
    assert bp["stage2a_discovery_batches"]["total"] == 68
    assert bp["stage2a_sealed_batches"]["total"] == 68
    assert bp["stage2b_sealed_batches"]["total"] == 32
    assert bp["forward_batches_per_model"] == 184

    # Fail-closed prereg SHA mismatch.
    with pytest.raises(ValueError, match="Preregistration SHA-256 mismatch"):
        scan.main(["--dry-run", "--preset", "m023_pilot", "--prereg-path", str(prereg), "--prereg-sha256", "0" * 64])


def test_end_to_end_offline_analyze_only_round_trip(tmp_path, battery_bundle, monkeypatch):
    """Generate complete synthetic `.npz` shards via mocked trace functions (0 NDIF calls),
    then run `--analyze-only` end-to-end with `_open_session` forbidden and verify complete
    JSON output schema, shard SHA-256 manifest, and bit-for-bit replay equality!
    """
    from transformers import AutoTokenizer

    bat, digest = battery_bundle
    repo = "Qwen/Qwen3-14B"
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    n_layers, n_heads, head_dim, d_model = 16, 8, 2, 16
    fake_session = SimpleNamespace(
        repo_id=repo,
        revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
        tok=tok,
        model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=n_heads, head_dim=head_dim, rms_norm_eps=1e-6)),
        embed=None,
        blocks=[None] * n_layers,
        final_norm=None,
        lm_head=None,
        text_cfg=SimpleNamespace(num_attention_heads=n_heads, head_dim=head_dim, rms_norm_eps=1e-6),
        softcap=None,
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=head_dim,
        d_model=d_model,
        rms_eps=1e-6,
        n_jobs_submitted=0,
        meta={"model_key": "mock", "versions": {"nnsight": "0.8.4"}, "metadata_check": True, "padding_side": "left"},
    )

    def _row_margin_for(row_ids, extra_shift=0.0):
        # Deterministic scenario-dependent margin based on row index / content.
        h = int(hashlib.sha256(bytes(str(row_ids), "utf-8")).hexdigest()[:8], 16)
        return 0.15 * ((h % 100) / 100.0 - 0.5) + extra_shift

    def _fake_scalars(n_rows: int, signed_margins: np.ndarray):
        # signed_margins: (n_rows,) signed toward role_a_opt; odd rows are order_ba!
        la = np.zeros(n_rows, dtype=np.float64)
        lb = np.zeros(n_rows, dtype=np.float64)
        for i in range(n_rows):
            s = float(signed_margins[i])
            if i % 2 == 0:
                la[i], lb[i] = 0.5 * s, -0.5 * s
            else:
                la[i], lb[i] = -0.5 * s, 0.5 * s
        target_mass = 0.88
        log_z = np.logaddexp(la, lb) - np.log(target_mass)
        logp_a, logp_b = la - log_z, lb - log_z
        return dict(
            logit_a=la.astype(np.float32),
            logit_b=lb.astype(np.float32),
            logp_a=logp_a.astype(np.float32),
            logp_b=logp_b.astype(np.float32),
            answer_mass=(np.exp(logp_a) + np.exp(logp_b)).astype(np.float32),
            entropy=np.full(n_rows, 0.72, dtype=np.float32),
        )

    def _base_signed_margins(rows):
        n = len(rows)
        if n == 1:
            # Matches row 0 (role_a/ab) or any single row cleanly via deterministic slot hash.
            return np.array([0.85], dtype=np.float64)
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            slot = (i % 6) // 2
            base_val = 0.85 if slot == 0 else (-0.65 if slot == 1 else 0.05)
            out[i] = base_val
        return out

    def fake_trace_stage1(session, rows, s1_starts, s1_ends, ta, tb, ra_opt, rb_opt, grid_layers, scenario_intact=True):
        session.n_jobs_submitted += 1
        n = len(rows)
        sm = _base_signed_margins(rows)
        sc = _fake_scalars(n, sm)
        hd = np.zeros((n, n_layers, n_heads), dtype=np.float32)
        md = np.zeros((n, n_layers), dtype=np.float32)
        # Put role signal cleanly into heads (8, 0..3) so DLA conservation is EXACT!
        for i in range(n):
            hd[i, 8, :4] = np.float32(0.20 * sm[i])
            md[i, 10] = np.float32(0.18 * sm[i])
        ed = (sm - hd.sum(axis=(1, 2)) - md.sum(axis=1)).astype(np.float32)
        h_s1 = np.ones((n, len(grid_layers), d_model), dtype=np.float32) * 0.5
        for i in range(n):
            slot = 0 if n == 1 else ((i % 6) // 2)
            sgn = 1.0 if slot == 0 else (-1.0 if slot == 1 else 0.0)
            h_s1[i, 4, 0] += np.float32(2.0 * sgn)
        out = dict(**sc, head_dla=hd, mlp_dla=md, embed_dla=ed, h_s1_mean=h_s1)
        if scenario_intact and n % 6 == 0:
            ns = n // 6
            ze = np.full((ns, n_layers, n_heads), 0.02, dtype=np.float32)
            ze[:, 8, :4] = 1.2
            zc = np.full((ns, n_layers, n_heads), 0.90, dtype=np.float32)
            out.update(z_s2_energy=ze, z_s2_role_consistency=zc, z_last_energy=ze, z_last_role_consistency=zc)
        return out

    def fake_trace_swap(session, rows, ta, tb, *, layer, swaps):
        session.n_jobs_submitted += 1
        sm = _base_signed_margins(rows)
        for dst_r, src_r, dst_p, src_p in swaps:
            is_full = len(dst_p) > 1
            is_scrambled = list(dst_p) != list(src_p)
            src_slot = (src_r % 6) // 2
            dst_slot = (dst_r % 6) // 2
            if is_full and not is_scrambled:
                # Full s1 swap restores 80% at mid layers!
                strength = 0.80 if layer <= 10 else 0.20
                target = 0.85 if src_slot == 0 else -0.65
                sm[dst_r] = (1.0 - strength) * sm[dst_r] + strength * target
            elif is_full and is_scrambled:
                target = 0.85 if src_slot == 0 else -0.65
                sm[dst_r] = 0.80 * sm[dst_r] + 0.20 * target
            else:
                target = 0.85 if src_slot == 0 else -0.65
                sm[dst_r] = 0.92 * sm[dst_r] + 0.08 * target
            _ = dst_slot
        return _fake_scalars(len(rows), sm)

    def fake_trace_clamp(session, rows, ta, tb, *, layer, v_unit, clamps):
        session.n_jobs_submitted += 1
        sm = _base_signed_margins(rows)
        # Only respond along v_unit[0] when clamping s1_history (len >= 34)!
        align = float(v_unit[0])
        for r_i, pos_list, alpha in clamps:
            if len(pos_list) >= 34:
                sm[r_i] += 0.22 * np.sign(alpha) * min(abs(alpha), 4.0) * align
        return _fake_scalars(len(rows), sm)

    def fake_trace_ko(session, rows, s1_ends, ta, tb, *, heads_by_layer):
        session.n_jobs_submitted += 1
        sm = _base_signed_margins(rows)
        total_h = sum(len(hs) for hs in heads_by_layer.values())
        hits = len(set(heads_by_layer.get(8, [])) & {0, 1, 2, 3})
        if total_h == n_layers * n_heads:
            red = 0.99
        elif hits >= 3:
            red = 0.55
        elif total_h > 0:
            red = 0.05
        else:
            red = 0.0
        for i in range(len(rows)):
            slot = (i % 6) // 2
            if slot in (0, 1):
                sm[i] = (1.0 - red) * sm[i] + red * 0.05
        return _fake_scalars(len(rows), sm)

    # Phase 1: Populate cache with mocked local session (still zero NDIF calls!).
    monkeypatch.setattr(scan, "_open_session", lambda repo_, dig_, to_: fake_session)
    monkeypatch.setattr(scan.m017, "_verify_fallback_texts", lambda *a, **kw: None)
    monkeypatch.setattr(scan, "trace_stage1_all_heads", fake_trace_stage1)
    monkeypatch.setattr(scan, "trace_stage2a_span_swap", fake_trace_swap)
    monkeypatch.setattr(scan, "trace_stage2a_span_clamp", fake_trace_clamp)
    monkeypatch.setattr(scan, "trace_stage2b_head_knockout", fake_trace_ko)

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    args_live = scan.parse_args([
        "--models", repo, "--cache-dir", str(cache_dir), "--output-dir", str(out_dir), "--seed", "42",
    ])
    live_report = scan.scan_model(repo, bat, digest, args_live)
    assert live_report["status"] == "complete"
    assert live_report["jobs_submitted"] == 184
    assert live_report["verdict"]["outcome_label"] == "sparse_head_mediated_s1_retrieval"
    assert live_report["verdict"]["test_a_sublabel"] == "structured_distributed_s1_span"
    assert live_report["verdict"]["test_a2_linear_pass"] is True
    assert live_report["verdict"]["all_heads_reachability_pass"] is True
    assert len(live_report["shard_manifest"]) > 40

    # Phase 2: Forbid `_open_session` AND all trace functions, then replay via `--analyze-only`!
    def forbid_live(*a, **kw):
        pytest.fail("Live session or trace called during --analyze-only replay!")

    monkeypatch.setattr(scan, "_open_session", forbid_live)
    monkeypatch.setattr(scan, "trace_stage1_all_heads", forbid_live)
    monkeypatch.setattr(scan, "trace_stage2a_span_swap", forbid_live)
    monkeypatch.setattr(scan, "trace_stage2a_span_clamp", forbid_live)
    monkeypatch.setattr(scan, "trace_stage2b_head_knockout", forbid_live)

    args_replay = scan.parse_args([
        "--analyze-only", "--models", repo, "--cache-dir", str(cache_dir), "--output-dir", str(out_dir), "--seed", "42",
    ])
    replay_report = scan.scan_model(repo, bat, digest, args_replay)
    assert replay_report["status"] == "complete"
    assert replay_report["jobs_submitted"] == 0
    assert replay_report["verdict"] == live_report["verdict"]
    assert replay_report["summary"] == live_report["summary"]
    assert replay_report["shard_manifest"] == live_report["shard_manifest"]
