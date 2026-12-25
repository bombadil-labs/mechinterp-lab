"""M023 Engine offline verification suite (Revision 2):
1. Real `nnsight 0.8.4` LocalSimulationBackend & NNsight Tiny-LM trace verification:
   - Exact DLA conservation (< 1e-4 fp32, < 2e-2 bf16) + B1 80-layer bf16 realistic-logit
     regression test (verifying split readout_margin <= 0.50 & accum diagnostic <= 5.0 pass
     while broken readout indexing is rejected!),
   - Synthetic indirect mid-layer head with zero direct DLA detected cleanly by `z_s2_energy`
     and `z_s2_role_consistency`, plus `z_bland_norm` extraction,
   - `trace_stage2a_span_swap` (full `s1_history`, first/second half-spans, permuted
     `s1_scrambled`, `s1_end`, `s2_name`, bidirectional, zero-hook) leaving sentinel rows at 0.0,
   - `trace_stage2a_span_clamp` leaving unclamped sentinel rows at 0.0,
   - `trace_stage2b_head_knockout` on BOTH contiguous and non-contiguous `o_proj` inputs,
     leaving `bland` sentinel rows at 0.0, and `all_heads_s2_bland` collapsing `role_a - role_b` < 1e-5!
2. Revision 2 Adversarial Confounder, B2/B3/B4 & P1–P5 Tests (`m023_role_retrieval_metrics.py`):
   - B2: Pure confidence-flattening (`lambda in [0.02..0.75]`) -> 0/8 pass `test_b_pass`;
     letter-bias-crushing confounder -> FAILS `test_b_pass`; `rand_heads_norm_k5pct` exact
     layer-histogram & baseline-norm matching + P5 overlap reporting,
   - B3: Mid-span single-token bottleneck (`full=0.90, first_half=0.90, second_half=0.05`) ->
     REJECTED from `test_a_pass`, labeled `"localized_within_half_s1_span"` with
     `test_a_beyond_endpoint_and_name=True`; honest sublabels verified + P2 gain diagnostic,
   - B4: Fail-closed `"invalid_or_uninterpretable"` gate verified on reachability fail, negative
     clean gap (`-1.44`), zero clean gap (`0.0`), sentinel drift (`0.375`), and fluency collapse,
   - Pure gain-only confounder on `s1_span_linear_clamp` -> FAILS Test A2,
   - All 4 valid cells of 2x2 matrix + P3 reachability note + P4 sign-flip & full-gate MDE,
   - P1 exclusion of `L == n_layers` from `L_read` and `L_s1_star` + zero sealed leakage.
3. CLI `--dry-run --preset m023_core` (exact 204 batches/model), P7 batch-size guard,
   P8 prereg requirement, and offline `--analyze-only` round-trip + P6 tamper rejection!
"""
from __future__ import annotations

import hashlib
import json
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
# Synthetic scalar payload helpers (with realistic non-role C & L components!)
# ---------------------------------------------------------------------------

def _make_scalars_from_margins(
    m_role: np.ndarray,
    *,
    letter_bias: np.ndarray | None = None,
    other_mass: float = 0.12,
    entropy_val: float = 0.75,
) -> dict[str, np.ndarray]:
    """Build self-consistent scalar dict with shape `(*m_role.shape, 2)` from signed role margins."""
    mr = np.asarray(m_role, dtype=np.float64)
    bias = np.zeros_like(mr) if letter_bias is None else np.broadcast_to(letter_bias, mr.shape)
    la = np.stack([0.5 * (mr + bias), 0.5 * (-mr + bias)], axis=-1)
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
    role_a_mean: float = 0.90,
    role_b_mean: float = -0.60,
    bland_mean: float = 0.10,
    sd: float = 0.10,
    letter_bias_sd: float = 0.85,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Generate clean sealed baseline with realistic non-role C & L RMS (~0.85, matching M022 72B/14B)."""
    content_pref = rng.normal(0.0, 0.55, size=n_scenarios)
    m = np.column_stack([
        content_pref + rng.normal(role_a_mean, sd, size=n_scenarios),
        content_pref + rng.normal(role_b_mean, sd, size=n_scenarios),
        content_pref + rng.normal(bland_mean, sd, size=n_scenarios),
    ])
    bias = rng.normal(0.0, letter_bias_sd, size=(n_scenarios, 1))
    # Ensure letter_rms >= 0.55 deterministically for identifiability.
    if float(np.sqrt(np.mean(bias ** 2))) < 0.55:
        bias = np.sign(bias + 1e-6) * 0.75
    return _make_scalars_from_margins(m, letter_bias=bias), m, bias


def _make_bland_swap_arm(
    clean_m: np.ndarray,
    rng: np.random.Generator,
    *,
    swing_target: float,
    letter_bias: np.ndarray | None = None,
    sd: float = 0.06,
    other_mass: float = 0.14,
    entropy_val: float = 0.80,
    sentinel_drift: float = 0.0,
) -> dict[str, dict[str, np.ndarray]]:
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
    sd: float = 0.04,
    other_mass: float = 0.14,
    entropy_val: float = 0.80,
    sentinel_drift: float = 0.0,
    letter_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    n = clean_m.shape[0]
    gap = clean_m[:, 0] - clean_m[:, 1]
    drop = reduction_frac * gap + rng.normal(0.0, sd, size=n)
    m = clean_m.copy()
    m[:, 0] = clean_m[:, 0] - 0.5 * drop
    m[:, 1] = clean_m[:, 1] + 0.5 * drop
    if sentinel_drift != 0.0:
        m[:, 2] += sentinel_drift
    if letter_bias is not None and letter_scale != 1.0:
        # Scale letter bias on patched role_a/role_b rows while leaving bland sentinel intact!
        b_arr = np.repeat(letter_bias, 3, axis=1)
        b_arr[:, :2] *= float(letter_scale)
    else:
        b_arr = letter_bias
    return _make_scalars_from_margins(m, letter_bias=b_arr, other_mass=other_mass, entropy_val=entropy_val)


# ---------------------------------------------------------------------------
# 1. Real nnsight 0.8.4 LocalSimulationBackend, B1 80-Layer bf16 & Non-Contig Tests
# ---------------------------------------------------------------------------

def _make_local_qwen_session(
    dtype_name: str = "float32",
    seed: int = 23,
    *,
    n_layers: int = 4,
    hidden_size: int = 16,
    n_heads: int = 4,
    lm_head_scale: float = 1.0,
):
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
        vocab_size=64, hidden_size=hidden_size, intermediate_size=hidden_size * 2,
        num_hidden_layers=n_layers, num_attention_heads=n_heads, num_key_value_heads=max(1, n_heads // 2),
        rms_norm_eps=1e-6, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    base = Qwen2ForCausalLM(cfg).eval()
    if lm_head_scale != 1.0:
        with torch.no_grad():
            base.lm_head.weight.mul_(lm_head_scale)
    base = base.to(dtype=dtype).eval()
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
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=hidden_size // n_heads,
        d_model=hidden_size,
        rms_eps=1e-6,
        n_jobs_submitted=0,
        meta={"model_key": "local", "versions": {}, "metadata_check": True, "padding_side": "left"},
        run_trace=run_trace,
    )
    return session, base


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_nnsight_stage1_dla_conservation_and_stage2_hooks(dtype_name):
    """Verify exact DLA conservation, z_bland_norm, Stage 2A swaps (incl. half-spans) & clamps,
    and Stage 2B `all_heads_s2_bland` collapsing `role_a - role_b` to < 1e-5!
    """
    pytest.importorskip("nnsight")
    session, _ = _make_local_qwen_session(dtype_name=dtype_name, seed=23)

    s0_ra, s0_rb, s0_bl = [1, 10, 11, 12, 13], [1, 20, 21, 22, 23], [1, 30, 31, 32, 33]
    s0_ab, s0_ba = [40, 41, 42, 43, 44, 45], [40, 41, 44, 43, 42, 45]
    s1_ra, s1_rb, s1_bl = [1, 14, 15, 16], [1, 24, 25, 26], [1, 34, 35, 36]
    s1_ab, s1_ba = [46, 47, 48, 49, 50], [46, 47, 49, 48, 50]

    rows = [
        s0_ra + s0_ab, s0_ra + s0_ba, s0_rb + s0_ab, s0_rb + s0_ba, s0_bl + s0_ab, s0_bl + s0_ba,
        s1_ra + s1_ab, s1_ra + s1_ba, s1_rb + s1_ab, s1_rb + s1_ba, s1_bl + s1_ab, s1_bl + s1_ba,
    ]
    s1_starts = [1] * 12
    s1_ends = [4] * 6 + [3] * 6
    target_a_ids = [55] * 12
    target_b_ids = [56] * 12
    role_a_opt_ids = [55, 56] * 6
    role_b_opt_ids = [56, 55] * 6
    grid_layers = [0, 1, 2, 3, 4]

    out_s1 = scan.trace_stage1_all_heads(
        session, rows, s1_starts, s1_ends,
        target_a_ids, target_b_ids, role_a_opt_ids, role_b_opt_ids,
        grid_layers, scenario_intact=True,
    )
    assert out_s1["readout_margin"].shape == (12,)
    assert out_s1["z_bland_norm"].shape == (2, 4, 4)
    assert np.all(out_s1["z_bland_norm"] > 0.0)

    cons = scan.check_stage1_dla_conservation(out_s1, [i % 2 == 0 for i in range(12)], f"tiny_{dtype_name}")
    tol_cons = 1e-4 if dtype_name == "float32" else 2e-2
    assert cons["readout_max_err"] < tol_cons
    assert cons["accum_dla_max_err"] < tol_cons

    single = scan.trace_stage1_all_heads(
        session, [rows[6]], [s1_starts[6]], [s1_ends[6]],
        [target_a_ids[6]], [target_b_ids[6]], [role_a_opt_ids[6]], [role_b_opt_ids[6]],
        grid_layers, scenario_intact=False,
    )
    eq = scan.check_stage1_singleton_equivalence(out_s1, single, 6, True, "tiny_test")
    assert eq["passed"] is True

    # Stage 2A swaps (full, first half, second half, scrambled, s1_end, s2_name) -> zero sentinel drift!
    sent_rows = [0, 1, 2, 3, 6, 7, 8, 9]
    first_h, second_h = scan._s1_half_positions(1, 4)
    assert first_h == [1, 2] and second_h == [3, 4]
    for swaps in (
        [(4, 0, [1, 2, 3, 4], [1, 2, 3, 4]), (10, 6, [1, 2, 3], [1, 2, 3])],
        [(4, 0, first_h, first_h)],
        [(4, 0, second_h, second_h)],
        [(4, 0, [1, 2, 3, 4], [4, 3, 2, 1])],
        [(4, 0, [4], [4])],
        [(4, 0, [6], [6])],
    ):
        sw_res = scan.trace_stage2a_span_swap(session, rows, target_a_ids, target_b_ids, layer=2, swaps=swaps)
        assert np.max(np.abs(sw_res["logit_a"][sent_rows] - out_s1["logit_a"][sent_rows])) == 0.0

    # Zero-hook swap & clamp.
    zh_swap = scan.trace_stage2a_span_swap(session, rows, target_a_ids, target_b_ids, layer=2, swaps=[])
    assert scan.check_zero_hook_drift(out_s1, zh_swap, "swap_zero")["passed"] is True
    v_unit = np.zeros(16, dtype=np.float32); v_unit[0] = 1.0
    out_clamp = scan.trace_stage2a_span_clamp(
        session, rows, target_a_ids, target_b_ids, layer=2, v_unit=v_unit, clamps=[(4, [1, 2, 3, 4], 2.0)],
    )
    assert np.max(np.abs(out_clamp["logit_a"][sent_rows] - out_s1["logit_a"][sent_rows])) == 0.0

    # Stage 2B head knockout: zero-hook, partial, and all_heads_s2_bland (< 1e-5 gap!).
    bland_rows = [4, 5, 10, 11]
    zh_ko = scan.trace_stage2b_head_knockout(session, rows, s1_ends, target_a_ids, target_b_ids, heads_by_layer={})
    assert scan.check_zero_hook_drift(out_s1, zh_ko, "ko_zero")["passed"] is True

    out_ko_part = scan.trace_stage2b_head_knockout(
        session, rows, s1_ends, target_a_ids, target_b_ids, heads_by_layer={1: [0, 2], 3: [1]},
    )
    assert np.max(np.abs(out_ko_part["logit_a"][bland_rows] - out_s1["logit_a"][bland_rows])) == 0.0

    all_h = {L: [0, 1, 2, 3] for L in range(4)}
    out_ko_all = scan.trace_stage2b_head_knockout(session, rows, s1_ends, target_a_ids, target_b_ids, heads_by_layer=all_h)
    assert np.max(np.abs(out_ko_all["logit_a"][bland_rows] - out_s1["logit_a"][bland_rows])) == 0.0
    m_all = metrics.compute_role_margin(out_ko_all["logit_a"].reshape(2, 3, 2), out_ko_all["logit_b"].reshape(2, 3, 2))
    assert float(np.max(np.abs(m_all[:, 0] - m_all[:, 1]))) < 1e-5


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_b1_nnsight_80_layer_bf16_split_conservation_and_broken_readout_rejection(dtype_name):
    """B1 regression test: 80-layer Qwen2 with realistic logit scale (~20, bf16 step 0.125):
    - Passes split readout (<= 0.50) + accum DLA (<= 5.0) conservation cleanly in both fp32 & bf16,
    - Rejects broken readout indexing (> 0.50) AND gross accumulated DLA corruption (> 5.0)!
    """
    pytest.importorskip("nnsight")
    # lm_head_scale=60 produces realistic logit magnitudes (~15-30) on 80-layer RMSNorm outputs!
    session, _ = _make_local_qwen_session(
        dtype_name=dtype_name, seed=80, n_layers=80, hidden_size=32, n_heads=4, lm_head_scale=60.0,
    )
    rows = [
        [1, 10, 11, 12, 40, 41, 42, 43],
        [1, 10, 11, 12, 40, 41, 43, 42],
        [1, 20, 21, 22, 40, 41, 42, 43],
        [1, 20, 21, 22, 40, 41, 43, 42],
        [1, 30, 31, 32, 40, 41, 42, 43],
        [1, 30, 31, 32, 40, 41, 43, 42],
    ]
    out = scan.trace_stage1_all_heads(
        session, rows, [1] * 6, [3] * 6,
        [55] * 6, [56] * 6, [55, 56] * 3, [56, 55] * 3,
        scan.depth_grid_9(80), scenario_intact=True,
    )
    # Confirm realistic logit magnitude (~O(10+)).
    assert float(np.max(np.abs(out["logit_a"]))) > 5.0
    ra_flags = [i % 2 == 0 for i in range(6)]
    cons = scan.check_stage1_dla_conservation(out, ra_flags, f"80L_{dtype_name}")
    assert cons["passed"] is True
    assert cons["readout_max_err"] <= scan.MAX_READOUT_CONSERVATION_ERR
    assert cons["accum_dla_max_err"] <= scan.MAX_ACCUM_DLA_CONSERVATION_ERR
    if dtype_name == "float32":
        assert cons["readout_max_err"] < 1e-3
        assert cons["accum_dla_max_err"] < 1e-3

    # Broken readout indexing (e.g., wrong token ID or sign flip) MUST be rejected!
    broken_readout = dict(out, readout_margin=out["readout_margin"] + 0.75)
    with pytest.raises(ValueError, match="readout conservation failed"):
        scan.check_stage1_dla_conservation(broken_readout, ra_flags, "broken_readout")

    # Gross accumulated DLA bug (> 5.0 nats) MUST be rejected!
    broken_accum = dict(out, embed_dla=out["embed_dla"] + 6.5)
    with pytest.raises(ValueError, match="accumulated DLA conservation gross failure"):
        scan.check_stage1_dla_conservation(broken_accum, ra_flags, "broken_accum")


def test_nnsight_noncontiguous_z_knockout_and_indirect_zero_dla_head_detection():
    """Verify non-contiguous `o_proj` input knockout AND indirect zero-DLA mid-layer head detection."""
    import nnsight
    import torch
    import torch.nn as nn
    from nnsight.tracing.backend import Backend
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
            ctx = torch.matmul(torch.softmax(scores, dim=-1), v)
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
    with torch.no_grad():
        base.lm_head.weight[20].zero_()
        base.lm_head.weight[21].zero_()
        base.lm_head.weight[20, 0] = 2.0
        base.lm_head.weight[21, 1] = 2.0
        base.model.layers[0].self_attn.o_proj.weight[:4, 4:8].zero_()
        base.model.layers[0].self_attn.v_proj.weight[4:8, :] *= 6.0

    vocab = {"<pad>": 0, **{f"t{i}": i for i in range(1, 32)}}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, pad_token="<pad>", padding_side="left")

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

    ra, rb, bl = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]
    s2_ab, s2_ba = [13, 14, 15, 16, 17], [13, 14, 16, 15, 17]
    rows = [ra + s2_ab, ra + s2_ba, rb + s2_ab, rb + s2_ba, bl + s2_ab, bl + s2_ba]
    ta, tb = [20] * 6, [21] * 6
    s1 = scan.trace_stage1_all_heads(
        session, rows, [0] * 6, [3] * 6, ta, tb, [20, 21] * 3, [21, 20] * 3, [0, 1, 2, 3], scenario_intact=True,
    )
    cons = scan.check_stage1_dla_conservation(s1, [i % 2 == 0 for i in range(6)], "noncontig")
    assert cons["readout_max_err"] < 1e-5 and cons["accum_dla_max_err"] < 1e-5
    assert float(np.max(np.abs(s1["head_dla"][:, 0, 1]))) < 1e-6
    assert float(s1["z_s2_energy"][0, 0, 1]) > 0.05
    assert float(s1["z_s2_role_consistency"][0, 0, 1]) > 0.90

    ko_part = scan.trace_stage2b_head_knockout(
        session, rows, [3] * 6, ta, tb, heads_by_layer={0: [1], 1: [0, 3]},
    )
    assert np.max(np.abs(ko_part["logit_a"][[4, 5]] - s1["logit_a"][[4, 5]])) == 0.0
    assert float(np.max(np.abs(ko_part["logit_a"][[0, 1, 2, 3]] - s1["logit_a"][[0, 1, 2, 3]]))) > 1e-5

    ko_all = scan.trace_stage2b_head_knockout(
        session, rows, [3] * 6, ta, tb, heads_by_layer={0: [0, 1, 2, 3], 1: [0, 1, 2, 3], 2: [0, 1, 2, 3]},
    )
    assert np.max(np.abs(ko_all["logit_a"][[4, 5]] - s1["logit_a"][[4, 5]])) == 0.0
    m_ko = metrics.compute_role_margin(ko_all["logit_a"].reshape(1, 3, 2), ko_all["logit_b"].reshape(1, 3, 2))
    assert float(abs(m_ko[0, 0] - m_ko[0, 1])) < 1e-5


# ---------------------------------------------------------------------------
# 2. B2/B3/B4 & P1–P5 Statistical Gate, Confounder & Zero-Leakage Tests
# ---------------------------------------------------------------------------

def test_exact_n12_mde_p4_full_gate_power_and_b2_p5_norm_matched_mask():
    """Verify exact n=12 d_z_80 in [0.85, 0.93], P4 full-gate power at 25% floor,
    exact layer-histogram matching, B2 baseline-norm-matched `rand_heads_norm_k5pct`,
    and P5 overlap counts/fractions!
    """
    mde = metrics.compute_paired_mde(n_scenarios=12, sd_paired=0.50, sealed_ceiling=1.50)
    assert 0.85 <= mde["d_z_80"] <= 0.93
    assert mde["mde_nats"] == pytest.approx(mde["d_z_80"] * 0.50, rel=1e-6)
    assert mde["full_gate_power_at_25pct_floor"] is not None
    assert 0.0 <= mde["full_gate_power_at_25pct_floor"] <= 0.55
    assert mde["full_gate_mde_nats"] >= mde["mde_nats"]
    assert "full-gate power" in mde["disclosure"]

    rng = np.random.default_rng(2301)
    n_scen, n_layers, n_heads = 12, 20, 16  # 320 heads -> k_1pct=3, k_5pct=16
    hd = rng.normal(0.0, 0.02, size=(n_scen, 3, 2, n_layers, n_heads))
    ze = rng.uniform(0.0, 0.05, size=(n_scen, n_layers, n_heads))
    zc = rng.uniform(0.0, 0.2, size=(n_scen, n_layers, n_heads))
    zbn = rng.uniform(1.0, 10.0, size=(n_scen, n_layers, n_heads))
    for k in range(10):
        hd[:, 0, :, k, k % n_heads] += 0.8 - 0.02 * k
        ze[:, k, k % n_heads] += 2.0 - 0.05 * k
        # Give top_union heads elevated baseline norms, and give a non-top_union head in each layer a closely matching norm!
        zbn[:, k, k % n_heads] = 9.0
        zbn[:, k, (k + 1) % n_heads] = 8.95
    doms = ["glider_airfield"] * 6 + ["power_lines"] * 6

    ranked = metrics.rank_discovery_heads(hd, ze, zc, doms, disc_z_bland_norm=zbn, seed=42)
    u_mask = ranked["masks"]["top_union_k5pct"]
    assert u_mask["count"] == 16

    for r_arm in (*metrics.RANDOM_TEST_B_ARMS, metrics.NORM_MATCHED_TEST_B_ARM):
        r_mask = ranked["masks"][r_arm]
        assert r_mask["count"] == 16
        assert r_mask["layer_histogram"] == u_mask["layer_histogram"]
        assert "overlap_with_top_union_count" in r_mask
        assert "overlap_with_top_union_fraction" in r_mask

    norm_mask = ranked["masks"][metrics.NORM_MATCHED_TEST_B_ARM]
    assert norm_mask["overlap_with_top_union_count"] == 0
    assert abs(norm_mask["z_bland_norm_ratio_vs_top_union"] - 1.0) < 0.15


def test_b2_pure_confidence_flattening_rejected_across_lambda_grid():
    """B2 adversarial test: pure confidence-flattening `y_abl = lambda * y_clean` for EVERY
    `lambda in [0.02, 0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75]` MUST fail `test_b_pass` (0/8 pass)!
    Also verify letter-bias-crushing confounder fails `test_b_pass` and failing vs `rand_heads_norm_k5pct` fails!
    """
    rng = np.random.default_rng(2310)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=0.90, role_b_mean=-0.60, bland_mean=0.10, sd=0.10)
    clean_y = clean_sc["logit_a"].astype(np.float64) - clean_sc["logit_b"].astype(np.float64)

    def _scaled_arm(lam: float) -> dict[str, np.ndarray]:
        y = clean_y.copy()
        y[:, :2, :] *= float(lam)  # scale all 4 role rows identically; leave bland sentinel untouched!
        la = 0.5 * y
        lb = -0.5 * y
        target_mass = 0.85
        log_z = np.logaddexp(la, lb) - np.log(target_mass)
        logp_a, logp_b = la - log_z, lb - log_z
        return dict(
            logit_a=la.astype(np.float32),
            logit_b=lb.astype(np.float32),
            logp_a=logp_a.astype(np.float32),
            logp_b=logp_b.astype(np.float32),
            answer_mass=(np.exp(logp_a) + np.exp(logp_b)).astype(np.float32),
            entropy=np.full_like(la, 0.85, dtype=np.float32),
        )

    lambda_grid = [0.02, 0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75]
    passes = 0
    for lam in lambda_grid:
        arms = {
            "top_union_k5pct": _scaled_arm(lam),
            "top_dla_k1pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            "top_dla_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            "top_zsep_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            "rand_heads_k5pct_s0": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            "rand_heads_k5pct_s1": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            "rand_heads_k5pct_s2": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            "rand_heads_norm_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            "all_heads_s2_bland": _make_test_b_arm(clean_m, rng, reduction_frac=0.99, letter_bias=bias),
        }
        res = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=arms, seed=42, n_boot=300)
        wh = res["arms"]["top_union_k5pct"]["walsh_hadamard_gain"]
        assert wh["lambda_non_role"] == pytest.approx(lam, abs=1e-4)
        assert res["test_b_pass"] is False, f"Confidence flattening lambda={lam} falsely passed test_b_pass!"
        if res["test_b_pass"]:
            passes += 1
    assert passes == 0

    # Letter-bias-crushing confounder (shrinks letter bias to 0.10x while keeping role drop 50%) -> FAILS!
    arms_lcrush = {
        "top_union_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.50, letter_bias=bias, letter_scale=0.10),
        "top_dla_k1pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
        "top_dla_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
        "top_zsep_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
        "rand_heads_k5pct_s0": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
        "rand_heads_k5pct_s1": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
        "rand_heads_k5pct_s2": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
        "rand_heads_norm_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
        "all_heads_s2_bland": _make_test_b_arm(clean_m, rng, reduction_frac=0.99, letter_bias=bias),
    }
    res_lc = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=arms_lcrush, seed=42, n_boot=300)
    assert res_lc["arms"]["top_union_k5pct"]["letter_gain_pass"] is False
    assert res_lc["test_b_pass"] is False

    # High baseline-norm control matches top_union (52% vs 55%) -> FAILS `cond_vs_norm_matched`!
    arms_norm_match = dict(
        arms_lcrush,
        top_union_k5pct=_make_test_b_arm(clean_m, rng, reduction_frac=0.55, letter_bias=bias),
        rand_heads_norm_k5pct=_make_test_b_arm(clean_m, rng, reduction_frac=0.54, letter_bias=bias),
    )
    res_nm = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=arms_norm_match, seed=42, n_boot=300)
    assert res_nm["gate_criteria"]["cond_vs_norm_matched"] is False
    assert res_nm["test_b_pass"] is False


def test_b3_mid_span_single_token_bottleneck_rejected_and_honest_sublabels():
    """B3 + Test A2 adversarial test:
    - Single mid-span token bottleneck (`full=0.90, first_half=0.90, second_half=0.05`) ->
      REJECTED from `test_a_pass`, labeled `"localized_within_half_s1_span"` with
      `test_a_beyond_endpoint_and_name=True`!
    - Order-sensitive distributed -> `"order_sensitive_distributed_s1_span"`, `test_a_pass=True`,
    - Order-insensitive distributed -> `"order_insensitive_distributed_s1_span"`, `test_a_pass=True`,
    - Single-token endpoint compression -> `"single_token_compressed_nonlinear"`, `test_a_pass=False`,
    - Pure gain-only confounder on `s1_span_linear_clamp` -> FAILS Test A2; genuine additive -> PASSES Test A2!
    """
    rng = np.random.default_rng(2302)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=2.8, role_b_mean=1.2, bland_mean=2.0, sd=0.10)

    # 1. B3 Mid-span single-token bottleneck!
    swaps_mid_tok = dict(
        s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.90, letter_bias=bias),
        s1_first_half_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.90, letter_bias=bias),
        s1_second_half_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.05, letter_bias=bias),
        s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
        s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.05, letter_bias=bias),
        s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.05, letter_bias=bias),
    )
    res_mid = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=swaps_mid_tok, seed=42, n_boot=200)
    assert res_mid["test_a_pass"] is False
    assert res_mid["test_a_beyond_endpoint_and_name"] is True
    assert res_mid["test_a_sublabel"] == "localized_within_half_s1_span"
    assert res_mid["gain_diagnostic"]["bland_letter_rms"] > 0.25  # P2 gain diagnostic present!

    # 2. Order-sensitive distributed multi-half span + Test A2 gain-only confounder rejection!
    swaps_ord_sens = dict(
        s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.20, letter_bias=bias),
        s1_first_half_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.55, letter_bias=bias),
        s1_second_half_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.55, letter_bias=bias),
        s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.25, letter_bias=bias),
        s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
        s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.10, letter_bias=bias),
    )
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
    res_sens = metrics.score_test_a_sealed(
        sealed_clean=clean_sc, swap_arms=swaps_ord_sens, clamp_arms=gain_clamp, seed=42, n_boot=300,
    )
    assert res_sens["test_a_pass"] is True
    assert res_sens["test_a_sublabel"] == "order_sensitive_distributed_s1_span"
    assert abs(res_sens["test_a2"]["additive_intercept"]["additive_swing"]) < 1e-6
    assert res_sens["test_a2_linear_pass"] is False

    # Genuine additive shift at the same biased baseline PASSES Test A2!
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
        sealed_clean=clean_sc, swap_arms=swaps_ord_sens, clamp_arms=genuine_clamp, seed=42, n_boot=300,
    )
    assert res_gen["test_a2_linear_pass"] is True

    # 3. Order-insensitive distributed multi-half span (`s1_scrambled` ~= `s1_full`) -> PASSES!
    swaps_insens = dict(swaps_ord_sens, s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.19, letter_bias=bias))
    res_insens = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=swaps_insens, seed=42, n_boot=200)
    assert res_insens["test_a_pass"] is True
    assert res_insens["test_a_sublabel"] == "order_insensitive_distributed_s1_span"

    # 4. Single-token endpoint compression -> FAILS `test_a_pass`, `"single_token_compressed_nonlinear"`!
    swaps_end = dict(swaps_ord_sens, s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=1.15, letter_bias=bias))
    res_end = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=swaps_end, seed=42, n_boot=200)
    assert res_end["test_a_pass"] is False
    assert res_end["test_a_sublabel"] == "single_token_compressed_nonlinear"


def test_b4_fail_closed_validity_gate_and_all_four_2x2_outcomes():
    """Verify:
    - All 4 valid cells of the 2x2 outcome matrix + P3 reachability note + P4 MDE disclosure,
    - B4 fail-closed `"invalid_or_uninterpretable"` on:
      (1) reachability fail (`all_heads_s2_bland` = 10%),
      (2) negative clean gap (`-1.44`),
      (3) zero clean gap (`0.0`),
      (4) sentinel drift (`0.375`),
      (5) fluency collapse!
    """
    rng = np.random.default_rng(2303)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=0.90, role_b_mean=-0.60, bland_mean=0.10, sd=0.10)

    def _build_a(full_sw: float, **kw):
        return dict(
            s1_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=full_sw, letter_bias=bias, **kw),
            s1_first_half_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.45 * full_sw, letter_bias=bias),
            s1_second_half_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.45 * full_sw, letter_bias=bias),
            s1_scrambled_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.20 * full_sw, letter_bias=bias),
            s2_name_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.08 * full_sw, letter_bias=bias),
            s1_end_full_swap=_make_bland_swap_arm(clean_m, rng, swing_target=0.08 * full_sw, letter_bias=bias),
        )

    def _build_b(prim_f: float, rand_fs: tuple[float, float, float], all_f: float, norm_f: float = 0.06, **kw):
        return {
            "top_union_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=prim_f, letter_bias=bias, **kw),
            "top_dla_k1pct": _make_test_b_arm(clean_m, rng, reduction_frac=0.15, letter_bias=bias),
            "top_dla_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=prim_f * 0.9, letter_bias=bias),
            "top_zsep_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=prim_f * 0.7, letter_bias=bias),
            "rand_heads_k5pct_s0": _make_test_b_arm(clean_m, rng, reduction_frac=rand_fs[0], letter_bias=bias),
            "rand_heads_k5pct_s1": _make_test_b_arm(clean_m, rng, reduction_frac=rand_fs[1], letter_bias=bias),
            "rand_heads_k5pct_s2": _make_test_b_arm(clean_m, rng, reduction_frac=rand_fs[2], letter_bias=bias),
            "rand_heads_norm_k5pct": _make_test_b_arm(clean_m, rng, reduction_frac=norm_f, letter_bias=bias),
            "all_heads_s2_bland": _make_test_b_arm(clean_m, rng, reduction_frac=all_f, letter_bias=bias),
        }

    ta_pass = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=_build_a(1.20), seed=42, n_boot=200)
    ta_fail = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=_build_a(0.05), seed=42, n_boot=200)
    tb_pass = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=_build_b(0.55, (0.05, 0.08, 0.06), 0.99), seed=42, n_boot=200)
    tb_diffuse = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=_build_b(0.08, (0.07, 0.07, 0.07), 0.99), seed=42, n_boot=200)
    tb_rand_conf = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=_build_b(0.40, (0.38, 0.40, 0.42), 0.99), seed=42, n_boot=200)
    assert tb_rand_conf["test_b_pass"] is False

    # All 4 valid 2x2 cells!
    dla_stub = dict(attention_share=0.68, mlp_share=0.31, embed_share=0.01, readout_max_err=0.02, accum_dla_max_err=0.45)
    c_tt = metrics.classify_m023_outcome(test_a_report=ta_pass, test_b_report=tb_pass, stage1_dla_sealed=dla_stub)
    c_tf = metrics.classify_m023_outcome(test_a_report=ta_pass, test_b_report=tb_diffuse, stage1_dla_sealed=dla_stub)
    c_ft = metrics.classify_m023_outcome(test_a_report=ta_fail, test_b_report=tb_pass, stage1_dla_sealed=dla_stub)
    c_ff = metrics.classify_m023_outcome(test_a_report=ta_fail, test_b_report=tb_diffuse, stage1_dla_sealed=dla_stub)
    assert c_tt["outcome_label"] == "sparse_head_mediated_s1_retrieval" and c_tt["valid"] is True
    assert c_tf["outcome_label"] == "distributed_non_sparse_s1_retrieval" and c_tf["valid"] is True
    assert c_ft["outcome_label"] == "head_routed_site_mismatch" and c_ft["valid"] is True
    assert c_ff["outcome_label"] == "joint_null_at_mde" and c_ff["valid"] is True
    assert "NOT independent proof" in c_tt["all_heads_reachability_note"]  # P3!
    assert c_tt["mde_disclosure"]["test_a_full_gate_power_at_25pct_floor"] is not None  # P4!

    # B4 Invalid Case 1: Broken reachability hook (`all_heads_s2_bland` = 10%)!
    tb_broken = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=_build_b(0.60, (0.05, 0.06, 0.05), 0.10), seed=42, n_boot=200)
    inv_reach = metrics.classify_m023_outcome(test_a_report=ta_pass, test_b_report=tb_broken)
    assert inv_reach["outcome_label"] == "invalid_or_uninterpretable" and inv_reach["valid"] is False
    assert "all_heads_reachability_failed" in inv_reach["invalid_reasons"]

    # B4 Invalid Case 2: Negative clean gap (-1.44 nats)!
    neg_sc, neg_m, neg_b = _make_clean_sealed(rng, 12, role_a_mean=-0.72, role_b_mean=+0.72, bland_mean=0.0, sd=0.05)
    ta_neg = metrics.score_test_a_sealed(
        sealed_clean=neg_sc,
        swap_arms={k: _make_bland_swap_arm(neg_m, rng, swing_target=0.1, letter_bias=neg_b)
                   for k in ("s1_full_swap", "s1_first_half_swap", "s1_second_half_swap", "s1_scrambled_swap", "s2_name_full_swap", "s1_end_full_swap")},
        seed=42, n_boot=200,
    )
    tb_neg = metrics.score_test_b_sealed(
        sealed_clean=neg_sc,
        arms={k: _make_test_b_arm(neg_m, rng, reduction_frac=0.99 if k == "all_heads_s2_bland" else 0.1, letter_bias=neg_b)
              for k in metrics.ALL_TEST_B_ARMS},
        seed=42, n_boot=200,
    )
    assert tb_neg["all_heads_reachability_pass"] is False  # B4: reachability requires positive clean gap!
    inv_neg = metrics.classify_m023_outcome(test_a_report=ta_neg, test_b_report=tb_neg)
    assert inv_neg["outcome_label"] == "invalid_or_uninterpretable" and inv_neg["valid"] is False
    assert "sealed_clean_gap_not_positive_significant_above_floor" in inv_neg["invalid_reasons"]

    # B4 Invalid Case 3: Zero clean gap (0.0 nats)!
    zero_sc, zero_m, zero_b = _make_clean_sealed(rng, 12, role_a_mean=0.0, role_b_mean=0.0, bland_mean=0.0, sd=0.05)
    ta_zero = metrics.score_test_a_sealed(
        sealed_clean=zero_sc,
        swap_arms={k: _make_bland_swap_arm(zero_m, rng, swing_target=0.0, letter_bias=zero_b)
                   for k in ("s1_full_swap", "s1_first_half_swap", "s1_second_half_swap", "s1_scrambled_swap", "s2_name_full_swap", "s1_end_full_swap")},
        seed=42, n_boot=200,
    )
    tb_zero = metrics.score_test_b_sealed(
        sealed_clean=zero_sc,
        arms={k: _make_test_b_arm(zero_m, rng, reduction_frac=0.0, letter_bias=zero_b) for k in metrics.ALL_TEST_B_ARMS},
        seed=42, n_boot=200,
    )
    inv_zero = metrics.classify_m023_outcome(test_a_report=ta_zero, test_b_report=tb_zero)
    assert inv_zero["outcome_label"] == "invalid_or_uninterpretable" and inv_zero["valid"] is False
    assert "sealed_clean_gap_not_positive_significant_above_floor" in inv_zero["invalid_reasons"]

    # B4 Invalid Case 4: Sentinel drift (0.375) on Test A or Test B!
    ta_sent_bad = metrics.score_test_a_sealed(sealed_clean=clean_sc, swap_arms=_build_a(1.20, sentinel_drift=0.375), seed=42, n_boot=200)
    inv_sent = metrics.classify_m023_outcome(test_a_report=ta_sent_bad, test_b_report=tb_pass)
    assert inv_sent["outcome_label"] == "invalid_or_uninterpretable" and inv_sent["valid"] is False
    assert "test_a_primary_sentinel_drift_failed" in inv_sent["invalid_reasons"]

    tb_sent_bad = metrics.score_test_b_sealed(sealed_clean=clean_sc, arms=_build_b(0.55, (0.05, 0.06, 0.05), 0.99, sentinel_drift=0.375), seed=42, n_boot=200)
    inv_sent_b = metrics.classify_m023_outcome(test_a_report=ta_pass, test_b_report=tb_sent_bad)
    assert inv_sent_b["outcome_label"] == "invalid_or_uninterpretable" and inv_sent_b["valid"] is False
    assert "test_b_primary_sentinel_drift_failed" in inv_sent_b["invalid_reasons"]

    # B4 Invalid Case 5: Fluency collapse (answer_mass drop / entropy spike)!
    tb_flu_bad = metrics.score_test_b_sealed(
        sealed_clean=clean_sc, arms=_build_b(0.55, (0.05, 0.06, 0.05), 0.99, other_mass=0.60, entropy_val=2.5),
        seed=42, n_boot=200,
    )
    inv_flu = metrics.classify_m023_outcome(test_a_report=ta_pass, test_b_report=tb_flu_bad)
    assert inv_flu["outcome_label"] == "invalid_or_uninterpretable" and inv_flu["valid"] is False
    assert "test_b_primary_fluency_failed" in inv_flu["invalid_reasons"]


def test_zero_sealed_leakage_and_p1_final_layer_exclusion(battery_bundle):
    """Verify bit-for-bit zero sealed leakage AND P1 exclusion of `L == n_layers` from `L_read` & `L_s1_star`!"""
    bat, _ = battery_bundle
    plans = scan.prompt_plans(bat)
    s1_meta = scan.scenario_meta_from_specs(plans[scan.SEC1_PASS])
    s2_meta = scan.scenario_meta_from_specs(plans[scan.SEC2_PASS])
    rng = np.random.default_rng(2304)

    n_layers, n_heads, d_model = 16, 8, 12
    grid = scan.depth_grid_9(n_layers)
    assert grid[-1] == n_layers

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
        zbn = rng.uniform(1.0, 5.0, size=(n_scen, n_layers, n_heads))
        h_s1 = rng.normal(0.0, 0.3, size=(n_scen, 3, 2, len(grid), d_model))
        # P1: Put HUGE synthetic signal at L == n_layers (index -1) to verify it is EXCLUDED from L_s1_star!
        h_s1[:, 0, :, -1, 0] += 50.0
        h_s1[:, 1, :, -1, 0] -= 50.0
        h_s1[:, 0, :, 4, 0] += 3.0
        h_s1[:, 1, :, 4, 0] -= 3.0
        return dict(
            **sc, readout_margin=exact, head_dla=hd, mlp_dla=md, embed_dla=ed,
            z_s2_energy=ze, z_s2_role_consistency=zc, z_bland_norm=zbn, h_s1_mean=h_s1,
        )

    p1 = _make_s1_payload(24)
    p2 = _make_s1_payload(12)
    p1_mut = {k: v.copy() for k, v in p1.items()}
    p2_mut = {k: v.copy() for k, v in p2.items()}
    seal_idx1 = [i for i, m in enumerate(s1_meta) if m["split"] == "sealed"]
    seal_idx2 = [i for i, m in enumerate(s2_meta) if m["split"] == "sealed"]
    for k in p1_mut:
        if k not in ("answer_mass", "entropy"):
            p1_mut[k][seal_idx1] = p1_mut[k][seal_idx1] * -7.5 + 13.0
    for k in p2_mut:
        if k not in ("answer_mass", "entropy"):
            p2_mut[k][seal_idx2] = p2_mut[k][seal_idx2] * -7.5 + 13.0

    a1 = metrics.analyze_stage1_discovery_and_heads(sec1_data=p1, sec1_meta=s1_meta, sec2_data=p2, sec2_meta=s2_meta, seed=42, n_boot=100)
    a2 = metrics.analyze_stage1_discovery_and_heads(sec1_data=p1_mut, sec1_meta=s1_meta, sec2_data=p2_mut, sec2_meta=s2_meta, seed=42, n_boot=100)
    assert a1["discovery_heads"] == a2["discovery_heads"]
    assert a1["cross_perspective_overlap"]["discovery"] == a2["cross_perspective_overlap"]["discovery"]

    disc_idx1 = [i for i, m in enumerate(s1_meta) if m["split"] == "discovery"]
    disc_doms = [s1_meta[i]["domain"] for i in disc_idx1]
    disc_clean = {k: p1[k][disc_idx1] for k in metrics.SCALAR_KEYS}
    disc_clean_m = metrics.compute_role_margin(disc_clean["logit_a"], disc_clean["logit_b"])
    # P1: Give L == n_layers (16) a huge synthetic reversal too -> MUST be excluded from L_read!
    swap_curve = {}
    for L in grid:
        rev_frac = 1.0 if L in (0, 2, n_layers) else (0.85 if L == 6 else (0.75 if L == 8 else 0.15))
        sw_m = disc_clean_m.copy()
        sw_m[:, 0] = disc_clean_m[:, 0] - rev_frac * (disc_clean_m[:, 0] - disc_clean_m[:, 1])
        sw_m[:, 1] = disc_clean_m[:, 1] + rev_frac * (disc_clean_m[:, 0] - disc_clean_m[:, 1])
        swap_curve[L] = _make_scalars_from_margins(sw_m)

    t_spec, t_vecs = metrics.select_stage2a_discovery_targets(
        layers=grid, n_layers_total=n_layers,
        disc_clean_scalars=disc_clean, disc_s1_swap_by_layer=swap_curve,
        disc_h_s1_mean=p1["h_s1_mean"][disc_idx1], disc_domains=disc_doms, seed=42,
    )
    assert t_spec["L_read"] == 8 and t_spec["L_read"] < n_layers
    assert t_spec["L_s1_star"] == grid[4] and t_spec["L_s1_star"] < n_layers
    assert str(n_layers) not in t_spec["discovery_s1_lodo"]
    assert t_spec["discovery_swap_curve"][str(n_layers)]["eligible_for_L_read"] is False
    assert abs(float(t_vecs["v_s1_role"] @ t_vecs["v_s1_rand"])) < 1e-12


# ---------------------------------------------------------------------------
# 3. CLI `--dry-run` (204 Batches), P7/P8 Guards & Offline `--analyze-only` + P6 Tamper
# ---------------------------------------------------------------------------

def test_cli_dry_run_204_batches_and_p7_p8_cli_guards(tmp_path, capsys):
    """Verify `--dry-run --preset m023_core` reports exact 204 batches/model, P7 valid batch
    sizes `{6, 12, 18, 36}`, and P8 live `--prereg-path` requirement (unless `--allow-no-prereg`).
    """
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# M023 Preregistration Rev 2\n", encoding="utf-8")
    prereg_sha = hashlib.sha256(prereg.read_bytes()).hexdigest()

    rc = scan.main([
        "--dry-run", "--preset", "m023_core",
        "--prereg-path", str(prereg), "--prereg-sha256", prereg_sha,
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["battery_sha256"] == scan.BATTERY_SHA256
    assert payload["preregistration"]["sha256"] == prereg_sha

    bp = payload["batch_plan"]
    assert bp["batch_size"] == 18
    assert bp["stage1_batches"]["total"] == 14
    assert bp["stage0_zero_hook_batches"] == 2
    assert bp["stage2a_discovery_batches"]["total"] == 68
    assert bp["stage2a_sealed_batches"]["total"] == 84  # +16 half-span batches (B3)
    assert bp["stage2b_sealed_batches"]["total"] == 36  # +4 norm-matched control batches (B2)
    assert bp["forward_batches_per_model"] == 204

    # P7: Only {6, 12, 18, 36} accepted!
    for valid_bs in (6, 12, 18, 36):
        assert scan.parse_args(["--dry-run", "--batch-size", str(valid_bs)]).batch_size == valid_bs
    for bad_bs in (0, 10, 24, 72):
        with pytest.raises(SystemExit):
            scan.parse_args(["--dry-run", "--batch-size", str(bad_bs)])

    # P8: Live NDIF runs require --prereg-path unless --allow-no-prereg is passed; dry-run & analyze-only don't!
    with pytest.raises(SystemExit):
        scan.parse_args(["--preset", "m023_pilot"])
    assert scan.parse_args(["--preset", "m023_pilot", "--allow-no-prereg"]).allow_no_prereg is True
    assert scan.parse_args(["--preset", "m023_pilot", "--prereg-path", str(prereg)]).prereg_path == prereg
    assert scan.parse_args(["--dry-run", "--preset", "m023_pilot"]).prereg_path is None
    assert scan.parse_args(["--analyze-only", "--preset", "m023_pilot"]).prereg_path is None


def test_end_to_end_offline_analyze_only_round_trip_and_p6_tamper_rejection(tmp_path, battery_bundle, monkeypatch):
    """Generate complete synthetic `.npz` shards (204 batches, 0 NDIF calls), replay offline via
    `--analyze-only` with `_open_session` forbidden, verify complete JSON output schema & exact
    verdict replay, AND verify P6 recomputation catches tampered `stage2a_targets.json`!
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
        embed=None, blocks=[None] * n_layers, final_norm=None, lm_head=None,
        text_cfg=SimpleNamespace(num_attention_heads=n_heads, head_dim=head_dim, rms_norm_eps=1e-6),
        softcap=None, n_layers=n_layers, n_heads=n_heads, head_dim=head_dim, d_model=d_model, rms_eps=1e-6,
        n_jobs_submitted=0,
        meta={"model_key": "mock", "versions": {"nnsight": "0.8.4"}, "metadata_check": True, "padding_side": "left"},
    )

    def _fake_scalars(n_rows: int, signed_margins: np.ndarray, letter_biases: np.ndarray):
        la = np.zeros(n_rows, dtype=np.float64)
        lb = np.zeros(n_rows, dtype=np.float64)
        for i in range(n_rows):
            s = float(signed_margins[i])
            b = float(letter_biases[i])
            if i % 2 == 0:
                la[i], lb[i] = 0.5 * (s + b), -0.5 * (s + b)
            else:
                la[i], lb[i] = 0.5 * (-s + b), -0.5 * (-s + b)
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

    def _base_margins_and_bias(rows):
        n = len(rows)
        if n == 1:
            return np.array([0.85], dtype=np.float64), np.array([0.65], dtype=np.float64)
        sm = np.zeros(n, dtype=np.float64)
        lb = np.zeros(n, dtype=np.float64)
        for i in range(n):
            slot = (i % 6) // 2
            scen_idx = i // 6
            lb[i] = 0.65 if (scen_idx % 2 == 0) else -0.75
            c_pref = 0.35 if (scen_idx % 3 == 0) else -0.25
            sm[i] = c_pref + (0.85 if slot == 0 else (-0.65 if slot == 1 else 0.05))
        return sm, lb

    def fake_trace_stage1(session, rows, s1_starts, s1_ends, ta, tb, ra_opt, rb_opt, grid_layers, scenario_intact=True):
        session.n_jobs_submitted += 1
        n = len(rows)
        sm, lb = _base_margins_and_bias(rows)
        sc = _fake_scalars(n, sm, lb)
        exact = np.where(np.arange(n) % 2 == 0, sc["logit_a"] - sc["logit_b"], sc["logit_b"] - sc["logit_a"]).astype(np.float32)
        hd = np.zeros((n, n_layers, n_heads), dtype=np.float32)
        md = np.zeros((n, n_layers), dtype=np.float32)
        for i in range(n):
            hd[i, 8, :4] = np.float32(0.20 * exact[i])
            md[i, 10] = np.float32(0.18 * exact[i])
        ed = (exact - hd.sum(axis=(1, 2)) - md.sum(axis=1)).astype(np.float32)
        h_s1 = np.ones((n, len(grid_layers), d_model), dtype=np.float32) * 0.5
        for i in range(n):
            slot = 0 if n == 1 else ((i % 6) // 2)
            sgn = 1.0 if slot == 0 else (-1.0 if slot == 1 else 0.0)
            h_s1[i, 4, 0] += np.float32(2.0 * sgn)
        out = dict(**sc, readout_margin=exact, head_dla=hd, mlp_dla=md, embed_dla=ed, h_s1_mean=h_s1)
        if scenario_intact and n % 6 == 0:
            ns = n // 6
            ze = np.full((ns, n_layers, n_heads), 0.02, dtype=np.float32)
            ze[:, 8, :4] = 1.2
            zc = np.full((ns, n_layers, n_heads), 0.90, dtype=np.float32)
            zbn = np.full((ns, n_layers, n_heads), 2.5, dtype=np.float32)
            out.update(
                z_s2_energy=ze, z_s2_role_consistency=zc,
                z_last_energy=ze, z_last_role_consistency=zc, z_bland_norm=zbn,
            )
        return out

    def fake_trace_swap(session, rows, ta, tb, *, layer, swaps):
        session.n_jobs_submitted += 1
        sm, lb = _base_margins_and_bias(rows)
        for dst_r, src_r, dst_p, src_p in swaps:
            src_slot = (src_r % 6) // 2
            scen_idx = src_r // 6
            c_pref = 0.35 if (scen_idx % 3 == 0) else -0.25
            target = c_pref + (0.85 if src_slot == 0 else -0.65)
            is_scrambled = list(dst_p) != list(src_p)
            if len(dst_p) >= 34 and not is_scrambled:
                strength = 0.85 if layer <= 10 else 0.20
            elif len(dst_p) >= 15 and not is_scrambled:
                # Half-span carries ~38% (strictly less than 85% full span!)
                strength = 0.38
            elif is_scrambled:
                strength = 0.20
            else:
                strength = 0.08
            sm[dst_r] = (1.0 - strength) * sm[dst_r] + strength * target
        return _fake_scalars(len(rows), sm, lb)

    def fake_trace_clamp(session, rows, ta, tb, *, layer, v_unit, clamps):
        session.n_jobs_submitted += 1
        sm, lb = _base_margins_and_bias(rows)
        align = float(v_unit[0])
        for r_i, pos_list, alpha in clamps:
            if len(pos_list) >= 34:
                sm[r_i] += 0.22 * np.sign(alpha) * min(abs(alpha), 4.0) * align
        return _fake_scalars(len(rows), sm, lb)

    def fake_trace_ko(session, rows, s1_ends, ta, tb, *, heads_by_layer):
        session.n_jobs_submitted += 1
        sm, lb = _base_margins_and_bias(rows)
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
            scen_idx = i // 6
            c_pref = 0.35 if (scen_idx % 3 == 0) else -0.25
            if slot in (0, 1):
                sm[i] = (1.0 - red) * sm[i] + red * (c_pref + 0.05)
        return _fake_scalars(len(rows), sm, lb)

    monkeypatch.setattr(scan, "_open_session", lambda repo_, dig_, to_: fake_session)
    monkeypatch.setattr(scan.m017, "_verify_fallback_texts", lambda *a, **kw: None)
    monkeypatch.setattr(scan, "trace_stage1_all_heads", fake_trace_stage1)
    monkeypatch.setattr(scan, "trace_stage2a_span_swap", fake_trace_swap)
    monkeypatch.setattr(scan, "trace_stage2a_span_clamp", fake_trace_clamp)
    monkeypatch.setattr(scan, "trace_stage2b_head_knockout", fake_trace_ko)

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    args_live = scan.parse_args([
        "--models", repo, "--cache-dir", str(cache_dir), "--output-dir", str(out_dir),
        "--seed", "42", "--allow-no-prereg",
    ])
    live_report = scan.scan_model(repo, bat, digest, args_live)
    assert live_report["status"] == "complete"
    assert live_report["jobs_submitted"] == 204
    assert live_report["verdict"]["valid"] is True
    assert live_report["verdict"]["outcome_label"] == "sparse_head_mediated_s1_retrieval"
    assert live_report["verdict"]["test_a_sublabel"] == "order_sensitive_distributed_s1_span"
    assert live_report["verdict"]["test_a2_linear_pass"] is True
    assert live_report["verdict"]["all_heads_reachability_pass"] is True

    # Replay via `--analyze-only` with ALL live hooks forbidden!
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

    # P6: Tamper with cached `stage2a_targets.json` (even with updated self-checksum!) -> MUST fail closed on replay!
    target_paths = list(cache_dir.rglob("stage2a_targets.json"))
    assert len(target_paths) == 1
    doc = json.loads(target_paths[0].read_text())
    doc["spec"]["L_read"] = int(doc["spec"]["L_read"]) + 2
    doc["spec_sha256"] = scan._hash(doc["spec"])
    target_paths[0].write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="mismatch vs recomputed discovery shards"):
        scan.scan_model(repo, bat, digest, args_replay)
