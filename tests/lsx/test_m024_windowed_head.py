"""M024 Engine offline & adversarial verification suite:
1. Static AST & Runtime `SandboxModelActor` Meta-Weight/Bias Trap (`nnsight 0.8.4`):
   - Static AST guard verifying ZERO `.weight`, `.bias`, `.parameters`, `.named_parameters`,
     `.buffers`, `.named_buffers`, or `getattr(..., "weight"/"bias")` in all `trace_*`
     functions of `ndif_m024_windowed_head_scan.py`, plus HF offline warning on `_open_session`.
   - Runtime `SandboxModelActor` trap raising `NotImplementedError: Cannot copy out of meta
     tensor; no data!` on ANY `.weight` or `.bias` access on `Envoy` proxies across both
     `fp32` and **80-layer `bf16`** `TinyQwenLikeLM` (`resid_conserv_cos > 0.999`, fail-closed
     conservation rejection).
2. `nnsight 0.8.4` Tiny-LM Raw PyTorch Equivalence & Planted-Head Verification:
   - `trace_stage2_head_knockout` matches independent raw PyTorch `register_forward_pre_hook`
     to exact `0.0` diff on band knockout, single-layer knockout, chunk knockout (contiguous
     and non-contiguous `o_proj` inputs), `win_band_all`, `outside_window_all`, and
     `all_heads_s2_bland` (exact `100.0%` gap collapse `< 1e-5`, exact `0.0` `bland` sentinel
     drift), plus zero-hook check and Stage 1 singleton equivalence.
   - Verifies exact `z_s2_role_consistency_norm = +(dz_s2_ab . dz_s2_ba) / (bland_s2_sq + 1e-8)`
     on planted order-invariant role head (+positive, norm-invariant) vs order-flipping
     decision head (negative) vs constant letter-bias head (`0.0`).
3. Adversarial Confounders, Exact Hungarian Norm Matching, Zero Sealed Leakage & 4 Outcomes:
   - Pure confidence flattening (`lambda in [0.02..0.75]` on real M022/M023 72B `+1.443` &
     14B `+0.979` sealed baselines) -> 0/all pass `sparse_window_head_pass`; letter-bias
     crushing confounder fails `sparse_window_head_pass`.
   - High-norm head disruption (`win_causal_k5pct` and `rand_win_norm_exact` both drop 40%) ->
     FAILS `sparse_window_head_pass`.
   - All 4 outcomes verified (`sparse_readout_head_circuit`,
     `distributed_within_readout_window_at_mde`, `window_bypass_or_diffuse_across_depth`,
     `invalid_or_uninterpretable` on broken hook / fluency / sentinel / negative & zero gap).
   - Pre-fixed window geometry (72B `30..59` / `96` heads, 14B `10..24` / `30` heads, tiny),
     exact `rand_win_norm_exact` layer-histogram match, `0` overlap, and tight
     `z_bland_norm_ratio_vs_primary`, plus bit-for-bit zero sealed leakage.
4. CLI `--dry-run --preset m024_core` (`HF_HUB_OFFLINE=1`, exact `175` batches on 72B &
   `139` on 14B, exact-equal `s1_history` lengths on all 24 `sec1` scenarios) + end-to-end
   offline `--analyze-only` shard replay & fail-closed tamper rejection!
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.archetype_hunt import m024_windowed_head_metrics as metrics
from scripts.archetype_hunt import ndif_m024_windowed_head_scan as scan

_REAL_OPEN_SESSION = scan._open_session


@pytest.fixture(autouse=True)
def offline_guard(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    hf_cache = Path("/home/mykola/bombadil-labs/model-research/cache/hf")
    if hf_cache.is_dir():
        monkeypatch.setenv("HF_HOME", str(hf_cache))

    def forbid(*args, **kwargs):
        pytest.fail("Attempted live NDIF/network call during offline M024 tests")

    monkeypatch.setattr(scan, "_open_session", forbid)
    monkeypatch.setattr(scan.m013, "_open_session", forbid)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", forbid)
    monkeypatch.setattr(scan.m006, "_remote_encodings", forbid)


@pytest.fixture(scope="module")
def battery_bundle():
    return scan.load_battery()


# ---------------------------------------------------------------------------
# Synthetic scalar payload helpers (calibrated to real M022/M023 baselines)
# ---------------------------------------------------------------------------

def _make_scalars_from_margins(
    m_role: np.ndarray,
    *,
    letter_bias: np.ndarray | None = None,
    other_mass: float = 0.08,
    entropy_val: float = 0.65,
) -> dict[str, np.ndarray]:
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
    role_a_mean: float = 0.8215,
    role_b_mean: float = -0.6215,
    bland_mean: float = 0.10,
    sd: float = 0.10,
    content_sd: float = 0.55,
    letter_bias_sd: float = 0.85,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Generate clean sealed baseline (defaults match verified M023 72B `+1.443` gap)."""
    content_pref = rng.normal(0.0, content_sd, size=n_scenarios)
    m = np.column_stack([
        content_pref + rng.normal(role_a_mean, sd, size=n_scenarios),
        content_pref + rng.normal(role_b_mean, sd, size=n_scenarios),
        content_pref + rng.normal(bland_mean, sd, size=n_scenarios),
    ])
    if letter_bias_sd > 0.0:
        bias = rng.normal(0.0, letter_bias_sd, size=(n_scenarios, 1))
        if float(np.sqrt(np.mean(bias ** 2))) < 0.55:
            bias = np.sign(bias + 1e-6) * 0.75
    else:
        bias = np.zeros((n_scenarios, 1), dtype=np.float64)
    return _make_scalars_from_margins(m, letter_bias=bias), m, bias


def _make_knockout_arm(
    clean_m: np.ndarray,
    rng: np.random.Generator,
    *,
    reduction_frac: float,
    letter_bias: np.ndarray | None = None,
    sd: float = 0.04,
    other_mass: float = 0.10,
    entropy_val: float = 0.70,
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
        b_arr = np.repeat(letter_bias, 3, axis=1)
        b_arr[:, :2] *= float(letter_scale)
    else:
        b_arr = letter_bias
    return _make_scalars_from_margins(m, letter_bias=b_arr, other_mass=other_mass, entropy_val=entropy_val)


def _make_scaled_arm(clean_sc: dict[str, np.ndarray], lam: float) -> dict[str, np.ndarray]:
    """Pure confidence flattening `y_abl = lam * y_clean` on role rows, bland sentinel untouched."""
    clean_y = clean_sc["logit_a"].astype(np.float64) - clean_sc["logit_b"].astype(np.float64)
    y = clean_y.copy()
    y[:, :2, :] *= float(lam)
    la = 0.5 * y
    lb = -0.5 * y
    target_mass = 0.88
    log_z = np.logaddexp(la, lb) - np.log(target_mass)
    logp_a, logp_b = la - log_z, lb - log_z
    return dict(
        logit_a=la.astype(np.float32),
        logit_b=lb.astype(np.float32),
        logp_a=logp_a.astype(np.float32),
        logp_b=logp_b.astype(np.float32),
        answer_mass=(np.exp(logp_a) + np.exp(logp_b)).astype(np.float32),
        entropy=np.full_like(la, 0.72, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 1. Static AST & Runtime SandboxModelActor Zero-.weight/.bias Trap
# ---------------------------------------------------------------------------

def test_sandbox_ast_zero_weight_bias_access_and_hf_offline_logging(monkeypatch, capsys):
    """Static AST regression guard: ZERO `.weight`/`.bias`/parameter accesses anywhere
    inside any `trace_*` function in `ndif_m024_windowed_head_scan.py`.
    Also verifies `_open_session` warns clearly on stderr if `HF_HUB_OFFLINE=1` is set.
    """
    src_path = Path(scan.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    trace_fns = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("trace_")
    ]
    assert {fn.name for fn in trace_fns} == {
        "trace_stage1_all_heads",
        "trace_stage2_head_knockout",
    }

    forbidden_attrs = {"weight", "bias", "parameters", "named_parameters", "buffers", "named_buffers"}
    for fn in trace_fns:
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, (
                    f"Forbidden parameter/weight/bias access `.{node.attr}` inside {fn.name} (line {node.lineno})"
                )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    assert node.args[1].value not in forbidden_attrs, (
                        f"Forbidden getattr(..., {node.args[1].value!r}) inside {fn.name} (line {node.lineno})"
                    )

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    sentinel = SimpleNamespace(ok=True)
    monkeypatch.setattr(scan.m013, "_open_session", lambda repo, dig, to: sentinel)
    res = _REAL_OPEN_SESSION("Qwen/Qwen3-14B", "0" * 64, 60.0)
    assert res is sentinel
    err_txt = capsys.readouterr().err
    assert "HF_HUB_OFFLINE" in err_txt and "to_model_key()" in err_txt


def _make_tiny_qwen_like_lm(
    *,
    vocab_size: int = 64,
    d: int = 16,
    n_layers: int = 4,
    n_heads: int = 4,
    dtype_name: str = "float32",
    seed: int = 24,
    noncontiguous_z: bool = False,
    planted_layer0: bool = False,
):
    import nnsight
    import torch
    import torch.nn as nn
    from nnsight.tracing.backend import Backend
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x.float() / rms).to(x.dtype) * self.weight

    class TinyAttn(nn.Module):
        def __init__(self, dim: int, nh: int, noncontig: bool):
            super().__init__()
            self.n_heads = nh
            self.head_dim = dim // nh
            self.noncontig = noncontig
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x, attention_mask=None):
            B, T, D = x.shape
            q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, -1e9)
            if attention_mask is not None:
                key_pad = (attention_mask == 0)[:, None, None, :]
                scores = scores.masked_fill(key_pad, -1e9)
            ctx = torch.matmul(torch.softmax(scores, dim=-1), v)
            z = ctx.transpose(1, 2).reshape(B, T, D)
            if self.noncontig:
                z = z.transpose(1, 2).contiguous().transpose(1, 2)
                assert not z.is_contiguous()
            return self.o_proj(z)

    class PlantedAttn(nn.Module):
        """Planted layer-0 causal heads verifying `z_s2_role_consistency_norm`:
          - Head 0: order-flipping decision head (`dz_ab = -dz_ba`, negative role consistency!)
          - Head 1: order-invariant role head with norm 2.0 (`dz_ab = +dz_ba`, bland=2.0 -> norm-consistent +1.0!)
          - Head 2: constant letter-bias head (`dz_ab = dz_ba = 0` -> exact 0.0!)
          - Head 3: scaled-up 10x order-invariant role head (`dz_ab = +20, bland = 20` -> SAME normalized score +1.0!)
        """
        def __init__(self, dim: int, nh: int, noncontig: bool):
            super().__init__()
            assert dim == 16 and nh == 4
            self.n_heads = nh
            self.head_dim = 4
            self.noncontig = noncontig
            self.o_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x):
            B, T, D = x.shape
            role_sig = x[:, 0, 0]   # +1 role_a, -1 role_b, 0 bland
            ord_sig = x[:, -2, 1]   # +1 order_ab, -1 order_ba
            z = torch.zeros((B, T, self.n_heads, self.head_dim), dtype=x.dtype, device=x.device)
            z[:, :, 0, 0] = (role_sig * ord_sig).unsqueeze(1)
            z[:, :, 0, 1] = 2.0
            z[:, :, 1, 0] = role_sig.unsqueeze(1)
            z[:, :, 1, 1] = 2.0
            z[:, :, 2, 0] = 3.0
            z[:, :, 3, 0] = 10.0 * role_sig.unsqueeze(1)
            z[:, :, 3, 1] = 20.0
            z_flat = z.reshape(B, T, D)
            if self.noncontig:
                z_flat = z_flat.transpose(1, 2).contiguous().transpose(1, 2)
                assert not z_flat.is_contiguous()
            return self.o_proj(z_flat)

    class TinyBlock(nn.Module):
        def __init__(self, dim: int, nh: int, noncontig: bool, planted: bool):
            super().__init__()
            self.norm1 = RMSNorm(dim)
            self.self_attn = PlantedAttn(dim, nh, noncontig) if planted else TinyAttn(dim, nh, noncontig)
            self.norm2 = RMSNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 2, bias=False), nn.SiLU(), nn.Linear(dim * 2, dim, bias=False))

        def forward(self, x, attention_mask=None):
            if isinstance(self.self_attn, PlantedAttn):
                x = x + self.self_attn(x)
            else:
                x = x + self.self_attn(self.norm1(x), attention_mask=attention_mask)
            x = x + self.mlp(self.norm2(x))
            return x

    class TinyQwenLikeLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, d)
            self.model.layers = nn.ModuleList([
                TinyBlock(d, n_heads, noncontiguous_z, planted=(planted_layer0 and L == 0))
                for L in range(n_layers)
            ])
            self.model.norm = RMSNorm(d)
            self.lm_head = nn.Linear(d, vocab_size, bias=False)

        def forward(self, input_ids, attention_mask=None, position_ids=None):
            if isinstance(input_ids, dict):
                attention_mask = input_ids.get("attention_mask", attention_mask)
                input_ids = input_ids["input_ids"]
            h = self.model.embed_tokens(input_ids)
            for blk in self.model.layers:
                h = blk(h, attention_mask=attention_mask)
            return self.lm_head(self.model.norm(h))

    torch.manual_seed(seed)
    dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
    base = TinyQwenLikeLM().eval()
    if planted_layer0:
        with torch.no_grad():
            base.model.embed_tokens.weight.zero_()
            base.model.embed_tokens.weight[10, 0] = 1.0
            base.model.embed_tokens.weight[20, 0] = -1.0
            base.model.embed_tokens.weight[30, 0] = 0.0
            base.model.embed_tokens.weight[41, 1] = 1.0
            base.model.embed_tokens.weight[42, 1] = -1.0
            base.model.embed_tokens.weight[:, 2] = 0.25
    base = base.to(dtype=dtype).eval()

    vocab = {"<pad>": 0, **{f"t{i}": i for i in range(1, vocab_size)}}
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
        softcap=None, n_layers=n_layers, n_heads=n_heads, head_dim=d // n_heads, d_model=d, rms_eps=1e-6,
        run_trace=run_trace,
    )
    return session, base


def _raw_pytorch_head_knockout(
    base_model,
    tok,
    rows,
    s1_ends,
    target_a_ids,
    target_b_ids,
    heads_by_layer: dict[int, list[int]],
    head_dim: int,
) -> dict[str, np.ndarray]:
    """Independent raw PyTorch `register_forward_pre_hook` reference implementation."""
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    ids, mask, offsets = left_pad_batch(rows, tok.pad_token_id)
    n_scen = len(rows) // 6
    scen_s2_starts = [offsets[6 * s] + int(s1_ends[6 * s]) + 1 for s in range(n_scen)]
    handles = []

    def _make_hook(hs: list[int]):
        cols = [c for h in sorted(hs) for c in range(h * head_dim, (h + 1) * head_dim)]
        cols_t = torch.tensor(cols, dtype=torch.long)

        def pre_hook(_mod, args):
            z = args[0].clone()
            c_dev = cols_t.to(z.device)
            for s in range(n_scen):
                b0 = 6 * s
                s2p = scen_s2_starts[s]
                src_ab = z[b0 + 4, s2p:, :][:, c_dev].clone()
                src_ba = z[b0 + 5, s2p:, :][:, c_dev].clone()
                z[b0 + 0, s2p:, c_dev] = src_ab
                z[b0 + 2, s2p:, c_dev] = src_ab
                z[b0 + 1, s2p:, c_dev] = src_ba
                z[b0 + 3, s2p:, c_dev] = src_ba
            return (z, *args[1:])

        return pre_hook

    for L, hs in sorted(heads_by_layer.items()):
        if hs:
            handles.append(base_model.model.layers[L].self_attn.o_proj.register_forward_pre_hook(_make_hook(hs)))
    try:
        with torch.no_grad():
            logits = base_model(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))
            last_logits = logits[:, -1, :].float()
            log_probs = torch.log_softmax(last_logits, dim=-1)
            ri = torch.arange(len(rows), dtype=torch.long)
            tai = torch.tensor(list(target_a_ids), dtype=torch.long)
            tbi = torch.tensor(list(target_b_ids), dtype=torch.long)
            la = last_logits[ri, tai]
            lb = last_logits[ri, tbi]
            lpa = log_probs[ri, tai]
            lpb = log_probs[ri, tbi]
            amass = lpa.exp() + lpb.exp()
            probs = log_probs.exp()
            ent = -torch.where(probs > 0.0, probs * log_probs.clamp(min=-1e4), torch.zeros_like(probs)).sum(dim=-1)
    finally:
        for h in handles:
            h.remove()

    return dict(
        logit_a=la.numpy().astype(np.float32),
        logit_b=lb.numpy().astype(np.float32),
        logp_a=lpa.numpy().astype(np.float32),
        logp_b=lpb.numpy().astype(np.float32),
        answer_mass=amass.numpy().astype(np.float32),
        entropy=ent.numpy().astype(np.float32),
    )


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_nnsight_sandbox_meta_weight_bias_trap_80_layer(dtype_name, monkeypatch):
    """Runtime `SandboxModelActor` meta-weight/bias trap on 80-layer `TinyQwenLikeLM`
    (fp32 & bf16): traps ANY `.weight` or `.bias` Envoy read with `NotImplementedError`,
    verifies `resid_conserv_cos > 0.999` and fail-closed conservation rejection.
    """
    pytest.importorskip("nnsight")
    from nnsight.intervention.envoy import Envoy

    orig_getattr = Envoy.__getattr__

    def sandbox_meta_trap(self, name):
        if name in {"weight", "bias"}:
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")
        return orig_getattr(self, name)

    monkeypatch.setattr(Envoy, "__getattr__", sandbox_meta_trap)

    session, _ = _make_tiny_qwen_like_lm(
        vocab_size=64, d=32, n_layers=80, n_heads=4, dtype_name=dtype_name, seed=80,
    )
    with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor"):
        _ = session.lm_head.weight
    with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor"):
        _ = session.lm_head.bias

    rows = [
        [1, 10, 11, 12, 40, 41, 42, 43],
        [1, 10, 11, 12, 40, 41, 43, 42],
        [1, 20, 21, 22, 40, 41, 42, 43],
        [1, 20, 21, 22, 40, 41, 43, 42],
        [1, 30, 31, 32, 40, 41, 42, 43],
        [1, 30, 31, 32, 40, 41, 43, 42],
    ]
    out = scan.trace_stage1_all_heads(
        session, rows, [1] * 6, [3] * 6, [55] * 6, [56] * 6, scenario_intact=True,
    )
    assert out["z_s2_role_consistency_norm"].shape == (1, 80, 4)
    assert np.isfinite(out["z_s2_role_consistency_norm"]).all()

    cons = scan.check_stage1_residual_conservation(out, f"m024_80L_{dtype_name}")
    assert cons["passed"] is True
    assert cons["resid_conserv_min_cos"] > 0.999
    assert cons["resid_conserv_max_rel_err"] <= scan.MAX_RESID_CONSERV_REL_ERR
    if dtype_name == "float32":
        assert cons["resid_conserv_max_rel_err"] < 1e-4

    # Stage 2 head knockout also completes cleanly under meta-weight/bias trap!
    ko = scan.trace_stage2_head_knockout(
        session, rows, [3] * 6, [55] * 6, [56] * 6, heads_by_layer={30: [0, 1], 59: [2, 3]},
    )
    assert np.max(np.abs(ko["logit_a"][[4, 5]] - out["logit_a"][[4, 5]])) == 0.0

    # Corrupted conservation fails closed.
    bad_cos = dict(out, resid_conserv_cos=np.full_like(out["resid_conserv_cos"], 0.98))
    with pytest.raises(ValueError, match="residual conservation failed"):
        scan.check_stage1_residual_conservation(bad_cos, "bad_cos")
    bad_rel = dict(out, resid_conserv_rel_err=np.full_like(out["resid_conserv_rel_err"], 0.15))
    with pytest.raises(ValueError, match="residual conservation failed"):
        scan.check_stage1_residual_conservation(bad_rel, "bad_rel")


@pytest.mark.parametrize("noncontiguous_z", [False, True])
def test_nnsight_tiny_lm_raw_pytorch_exact_match_and_planted_role_consistency_norm(noncontiguous_z):
    """Verify on 4-layer `TinyQwenLikeLM` (both contiguous & non-contiguous `o_proj` inputs):
    1. `trace_stage2_head_knockout` matches independent raw PyTorch pre-hooks to EXACT `0.0`
       diff across band knockout, single-layer knockout, chunk knockout, `win_band_all`,
       `outside_window_all`, and `all_heads_s2_bland` (`100.0%` collapse, `0.0` sentinel drift).
    2. Stage 1 singleton equivalence & zero-hook check pass cleanly.
    3. `z_s2_role_consistency_norm` is exact `+1.0` and norm-scale-invariant on planted
       order-invariant role heads (Head 1 norm=2 vs Head 3 norm=20), negative `-1.0` on
       order-flipping Head 0, and exact `0.0` on constant letter-bias Head 2!
    """
    pytest.importorskip("nnsight")
    session, base = _make_tiny_qwen_like_lm(
        vocab_size=64, d=16, n_layers=4, n_heads=4, dtype_name="float32",
        seed=24, noncontiguous_z=noncontiguous_z, planted_layer0=False,
    )
    plan = metrics.build_window_tournament_plan(4, 4)
    assert plan["window_blocks"] == [1, 2]
    assert plan["outside_window_blocks"] == [0, 3]

    # 2 scenarios with different lengths so left-padding is exercised!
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
    ta, tb = [55] * 12, [56] * 12
    bland_rows = [4, 5, 10, 11]

    s1 = scan.trace_stage1_all_heads(session, rows, s1_starts, s1_ends, ta, tb, scenario_intact=True)
    single = scan.trace_stage1_all_heads(session, [rows[6]], [s1_starts[6]], [s1_ends[6]], [ta[6]], [tb[6]], scenario_intact=False)
    assert scan.check_stage1_singleton_equivalence(s1, single, 6, "tiny_4L")["passed"] is True

    zh = scan.trace_stage2_head_knockout(session, rows, s1_ends, ta, tb, heads_by_layer={})
    assert scan.check_zero_hook_drift(s1, zh, "tiny_zh")["max_abs_drift"] == 0.0

    # Test every M024 knockout configuration against raw PyTorch hooks to exact 0.0 diff!
    configs = dict(
        band_ko={1: [0, 1, 2, 3], 2: [0, 1, 2, 3]},
        single_layer_ko={2: [0, 1, 2, 3]},
        chunk_ko={1: [0, 2], 2: [1, 3]},
        win_band_all={L: [0, 1, 2, 3] for L in plan["window_blocks"]},
        outside_window_all={L: [0, 1, 2, 3] for L in plan["outside_window_blocks"]},
        all_heads_s2_bland={L: [0, 1, 2, 3] for L in range(4)},
    )
    for name, hbl in configs.items():
        got = scan.trace_stage2_head_knockout(session, rows, s1_ends, ta, tb, heads_by_layer=hbl)
        ref = _raw_pytorch_head_knockout(base, session.tok, rows, s1_ends, ta, tb, hbl, head_dim=4)
        for k in metrics.SCALAR_KEYS:
            max_diff = float(np.max(np.abs(got[k] - ref[k])))
            assert max_diff == 0.0, f"{name}.{k} diverged from raw PyTorch hook by {max_diff}"
        # Bland sentinel rows untouched to 0.0!
        assert float(np.max(np.abs(got["logit_a"][bland_rows] - s1["logit_a"][bland_rows]))) == 0.0
        assert float(np.max(np.abs(got["logit_b"][bland_rows] - s1["logit_b"][bland_rows]))) == 0.0

        if name == "all_heads_s2_bland":
            m_all = metrics.compute_role_margin(got["logit_a"].reshape(2, 3, 2), got["logit_b"].reshape(2, 3, 2))
            assert float(np.max(np.abs(m_all[:, 0] - m_all[:, 1]))) < 1e-5

    # Verify planted `z_s2_role_consistency_norm` exact formula & norm-scale invariance!
    p_sess, _ = _make_tiny_qwen_like_lm(
        vocab_size=64, d=16, n_layers=2, n_heads=4, dtype_name="float32",
        seed=25, noncontiguous_z=noncontiguous_z, planted_layer0=True,
    )
    ra, rb, bl = [10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]
    s2_ab, s2_ba = [40, 40, 40, 41, 45], [40, 40, 40, 42, 45]
    p_rows = [ra + s2_ab, ra + s2_ba, rb + s2_ab, rb + s2_ba, bl + s2_ab, bl + s2_ba]
    ps1 = scan.trace_stage1_all_heads(p_sess, p_rows, [0] * 6, [3] * 6, [50] * 6, [51] * 6, scenario_intact=True)

    # Head 0 (order-flipping): dz_ab=+2, dz_ba=-2, bland_sq=4 -> rc_norm = -4/4 = -1.0!
    assert float(ps1["z_s2_role_consistency_norm"][0, 0, 0]) == pytest.approx(-1.0, abs=1e-4)
    # Head 1 (order-invariant, norm=2): dz_ab=+2, dz_ba=+2, bland_sq=4 -> rc_norm = +4/4 = +1.0!
    assert float(ps1["z_s2_role_consistency_norm"][0, 0, 1]) == pytest.approx(+1.0, abs=1e-4)
    # Head 2 (constant letter-bias): dz=0 -> rc_norm = 0.0!
    assert abs(float(ps1["z_s2_role_consistency_norm"][0, 0, 2])) < 1e-6
    # Head 3 (10x scaled order-invariant, norm=20): dz=+20, bland_sq=400 -> rc_norm = +400/400 = +1.0!
    assert float(ps1["z_s2_role_consistency_norm"][0, 0, 3]) == pytest.approx(+1.0, abs=1e-4)
    assert float(ps1["z_s2_role_consistency_raw"][0, 0, 3]) == pytest.approx(100.0 * float(ps1["z_s2_role_consistency_raw"][0, 0, 1]), rel=1e-4)
    assert float(ps1["z_s2_role_consistency_norm"][0, 0, 3]) == pytest.approx(float(ps1["z_s2_role_consistency_norm"][0, 0, 1]), abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Pre-Fixed Window Plans, Exact Hungarian Norm Matching & Zero Sealed Leakage
# ---------------------------------------------------------------------------

def test_window_tournament_plans_and_exact_norm_matching():
    """Verify exact pinned readout-window geometry for 72B & 14B, generalized tiny plan,
    and exact Hungarian 1-to-1 `rand_win_norm_exact` matching (0 overlap, tight norm ratio!).
    """
    p72 = metrics.build_window_tournament_plan(80, 64, model_id="Qwen/Qwen2.5-72B-Instruct")
    assert p72["window_blocks"] == list(range(30, 60))
    assert p72["outside_window_blocks"] == list(range(0, 30)) + list(range(60, 80))
    assert p72["bands"] == [list(range(st, st + 5)) for st in range(30, 60, 5)]
    assert p72["n_bands"] == 6 and p72["n_top_bands"] == 2 and p72["n_screen_layers_expected"] == 10
    assert p72["n_top_layers"] == 4 and p72["chunk_size"] == 8 and p72["n_screen_chunks_total"] == 16
    assert p72["k_chunks"] == 12 and p72["k_5pct_window"] == 96
    assert p72["window_head_fraction"] == pytest.approx(0.05)
    assert p72["total_head_fraction"] == pytest.approx(0.01875)

    p14 = metrics.build_window_tournament_plan(40, 40, model_id="Qwen/Qwen3-14B")
    assert p14["window_blocks"] == list(range(10, 25))
    assert p14["outside_window_blocks"] == list(range(0, 10)) + list(range(25, 40))
    assert p14["bands"] == [list(range(st, st + 3)) for st in range(10, 25, 3)]
    assert p14["n_bands"] == 5 and p14["n_top_bands"] == 2 and p14["n_screen_layers_expected"] == 6
    assert p14["n_top_layers"] == 3 and p14["chunk_size"] == 5 and p14["n_screen_chunks_total"] == 12
    assert p14["k_chunks"] == 6 and p14["k_5pct_window"] == 30
    assert p14["window_head_fraction"] == pytest.approx(0.05)
    assert p14["total_head_fraction"] == pytest.approx(0.01875)

    # Run a full discovery tournament on 14B geometry (40L x 40H) with skewed head norms
    # to confirm `rand_win_norm_exact` hits tight ~1.00 norm ratio & exact 0 overlap!
    rng = np.random.default_rng(2401)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=0.60, role_b_mean=-0.38, sd=0.08)
    band_kos = {
        b: _make_knockout_arm(clean_m, rng, reduction_frac=(0.45 if b in (1, 2) else 0.05), letter_bias=bias)
        for b in range(p14["n_bands"])
    }
    r21 = metrics.select_round21_top_bands(plan=p14, disc_clean_scalars=clean_sc, band_knockouts=band_kos, n_scenarios=12, seed=42, n_boot=200)
    assert set(r21["selected_band_indices"]) == {1, 2}
    assert r21["selected_layers_for_round22"] == [13, 14, 15, 16, 17, 18]

    layer_kos = {
        L: _make_knockout_arm(clean_m, rng, reduction_frac=(0.30 if L in (14, 15, 17) else 0.03), letter_bias=bias)
        for L in r21["selected_layers_for_round22"]
    }
    r22 = metrics.select_round22_top_layers(
        plan=p14, candidate_layers=r21["selected_layers_for_round22"],
        disc_clean_scalars=clean_sc, layer_knockouts=layer_kos, n_scenarios=12, seed=42, n_boot=200,
    )
    assert r22["selected_layers"] == [14, 15, 17]

    disc_rcn = rng.normal(0.1, 0.05, size=(12, 40, 40))
    # Create bimodal norms in every layer with matching pairs across treatment & non-treatment heads.
    base_norms = np.linspace(1.0, 10.0, 40)
    disc_zbn = np.broadcast_to(base_norms[None, None, :], (12, 40, 40)).copy()
    for L in (14, 15, 17):
        # Put high rcn on even heads 0,2,4,...,38 so odd heads 1,3,5,...,39 are non-treatment near-twins!
        disc_rcn[:, L, 0::2] += 1.5

    ch_cands = metrics.build_round23_chunk_candidates(
        plan=p14, selected_layers=r22["selected_layers"], disc_z_s2_role_consistency_norm=disc_rcn,
    )
    assert ch_cands["n_screen_chunks_total"] == 12
    ch_kos = {
        ch["chunk_key"]: _make_knockout_arm(
            clean_m, rng,
            reduction_frac=(0.15 if ch["chunk_idx"] < 2 else 0.02),
            letter_bias=bias,
        )
        for ch in ch_cands["screen_chunks"]
    }
    tourn = metrics.select_round23_and_freeze_masks(
        plan=p14, round21=r21, round22=r22, chunk_candidates=ch_cands,
        disc_clean_scalars=clean_sc, chunk_knockouts=ch_kos,
        disc_z_s2_role_consistency_norm=disc_rcn, disc_z_bland_norm=disc_zbn,
        n_scenarios=12, seed=42, n_boot=200,
    )
    masks = tourn["masks"]
    prim = masks[metrics.PRIMARY_ARM]
    norm_c = masks[metrics.NORM_MATCHED_ARM]
    assert prim["count"] == 30 and prim["window_fraction"] == pytest.approx(0.05)
    assert norm_c["count"] == 30
    assert norm_c["layer_histogram"] == prim["layer_histogram"]
    assert norm_c["overlap_with_primary_count"] == 0
    assert abs(norm_c["z_bland_norm_ratio_vs_primary"] - 1.0) < 0.05
    assert abs(norm_c["max_per_layer_z_bland_norm_ratio_vs_primary"] - 1.0) < 0.06
    for r_arm in metrics.RANDOM_LAYER_ARMS:
        rm = masks[r_arm]
        assert rm["count"] == 30
        assert rm["layer_histogram"] == prim["layer_histogram"]
        assert "overlap_with_primary_count" in rm
        assert "z_bland_norm_ratio_vs_primary" in rm
    assert masks[metrics.SECONDARY_ARM]["count"] == 30
    assert masks[metrics.WINDOW_ALL_ARM]["count"] == 600
    assert masks[metrics.OUTSIDE_WINDOW_ARM]["count"] == 1000
    assert masks[metrics.ALL_HEADS_ARM]["count"] == 1600


def test_discovery_tournament_unidentifiable_fallback_and_flattening_resistance():
    """Verify Stage 2 discovery tournament:
    1. Falls back cleanly to raw `delta_gap_disc` and logs `used_raw_fallback=True` when
       clean `non_role_rms < 0.25`.
    2. Prevents a pure confidence-flattening band (`lam=0.10`) from beating a genuine
       role-selective band (`reduction=0.35`, `lam=1.0`) when `non_role_rms >= 0.25`!
    """
    rng = np.random.default_rng(2402)
    plan = metrics.build_window_tournament_plan(16, 8)

    # Case 1: Clean non_role_rms < 0.25 -> raw fallback logged clearly.
    low_nr_sc, low_nr_m, _ = _make_clean_sealed(rng, 12, content_sd=0.02, letter_bias_sd=0.0, sd=0.05)
    kos_low = {
        b: _make_knockout_arm(low_nr_m, rng, reduction_frac=(0.40 if b == 2 else 0.05), letter_bias=None)
        for b in range(plan["n_bands"])
    }
    r21_low = metrics.select_round21_top_bands(
        plan=plan, disc_clean_scalars=low_nr_sc, band_knockouts=kos_low, n_scenarios=12, seed=42, n_boot=150,
    )
    assert r21_low["any_raw_fallback"] is True
    assert r21_low["selected_band_indices"][0] == 2

    # Case 2: Pure flattening band (raw reduction 90%, lam=0.10) vs genuine band (35%, lam=1.0)!
    hi_nr_sc, hi_nr_m, bias = _make_clean_sealed(rng, 12)
    kos_adv = {
        0: _make_scaled_arm(hi_nr_sc, 0.10),  # Confounder: huge raw drop, collapsed lambda!
        1: _make_knockout_arm(hi_nr_m, rng, reduction_frac=0.35, letter_bias=bias),
        2: _make_knockout_arm(hi_nr_m, rng, reduction_frac=0.25, letter_bias=bias),
        3: _make_knockout_arm(hi_nr_m, rng, reduction_frac=0.02, letter_bias=bias),
    }
    r21_adv = metrics.select_round21_top_bands(
        plan=plan, disc_clean_scalars=hi_nr_sc, band_knockouts=kos_adv, n_scenarios=12, seed=42, n_boot=150,
    )
    assert set(r21_adv["selected_band_indices"]) == {1, 2}
    assert 0 not in r21_adv["selected_band_indices"]


def test_zero_sealed_leakage_bit_for_bit(battery_bundle):
    """Corrupting ALL sealed inputs leaves selected bands, selected layers, selected chunks,
    `win_causal_k5pct`, `win_role_consist_k5pct`, and all 4 random/norm masks bit-for-bit identical!
    """
    bat, _ = battery_bundle
    plans = scan.prompt_plans(bat)
    disc_meta = scan.scenario_meta_from_specs(plans[scan.SEC1_DISC_PASS])
    seal_meta = scan.scenario_meta_from_specs(plans[scan.SEC1_SEAL_PASS])
    t_plan = metrics.build_window_tournament_plan(16, 8)
    rng = np.random.default_rng(2403)

    def _make_s1_split():
        sc, m, bias = _make_clean_sealed(rng, 12)
        rcn = rng.normal(0.05, 0.05, size=(12, 16, 8))
        rcn[:, 6, :4] += 1.2
        zbn = rng.uniform(1.0, 6.0, size=(12, 16, 8))
        adec = rng.uniform(0.05, 0.2, size=(12, 16))
        mdec = rng.uniform(0.02, 0.1, size=(12, 16))
        aeng = rng.uniform(0.2, 0.5, size=(12, 16))
        meng = rng.uniform(0.1, 0.3, size=(12, 16))
        return dict(
            **sc,
            resid_conserv_cos=np.full((12, 3, 2), 0.9999, dtype=np.float32),
            resid_conserv_rel_err=np.full((12, 3, 2), 0.002, dtype=np.float32),
            z_s2_role_consistency_norm=rcn,
            z_bland_norm=zbn,
            attn_last_decision_raw=adec,
            attn_last_role_raw=-adec,
            attn_last_energy_raw=aeng,
            mlp_last_decision_raw=mdec,
            mlp_last_role_raw=-mdec,
            mlp_last_energy_raw=meng,
        ), m, bias

    disc_data, disc_m, disc_bias = _make_s1_split()
    seal_data, _, _ = _make_s1_split()
    seal_corrupted = {k: v.copy() for k, v in seal_data.items()}
    for k in seal_corrupted:
        if k not in ("answer_mass", "entropy", "resid_conserv_cos", "resid_conserv_rel_err"):
            seal_corrupted[k] = seal_corrupted[k] * -9.25 + 17.5

    def _run_discovery_pipeline(s_data):
        s1_an = metrics.analyze_stage1_windowed(
            disc_data=disc_data, disc_meta=disc_meta,
            seal_data=s_data, seal_meta=seal_meta,
            plan=t_plan, seed=42, n_boot=100,
        )
        rng_l = np.random.default_rng(999)
        disc_clean = {k: disc_data[k] for k in metrics.SCALAR_KEYS}
        b_kos = {b: _make_knockout_arm(disc_m, rng_l, reduction_frac=0.10 * (b + 1), letter_bias=disc_bias) for b in range(t_plan["n_bands"])}
        r21 = metrics.select_round21_top_bands(plan=t_plan, disc_clean_scalars=disc_clean, band_knockouts=b_kos, n_scenarios=12, seed=42, n_boot=100)
        l_kos = {L: _make_knockout_arm(disc_m, rng_l, reduction_frac=0.05 * (L - 3), letter_bias=disc_bias) for L in r21["selected_layers_for_round22"]}
        r22 = metrics.select_round22_top_layers(plan=t_plan, candidate_layers=r21["selected_layers_for_round22"], disc_clean_scalars=disc_clean, layer_knockouts=l_kos, n_scenarios=12, seed=42, n_boot=100)
        c_cands = metrics.build_round23_chunk_candidates(plan=t_plan, selected_layers=r22["selected_layers"], disc_z_s2_role_consistency_norm=disc_data["z_s2_role_consistency_norm"])
        c_kos = {ch["chunk_key"]: _make_knockout_arm(disc_m, rng_l, reduction_frac=0.20 if ch["chunk_idx"] == 0 else 0.04, letter_bias=disc_bias) for ch in c_cands["screen_chunks"]}
        tourn = metrics.select_round23_and_freeze_masks(
            plan=t_plan, round21=r21, round22=r22, chunk_candidates=c_cands,
            disc_clean_scalars=disc_clean, chunk_knockouts=c_kos,
            disc_z_s2_role_consistency_norm=disc_data["z_s2_role_consistency_norm"],
            disc_z_bland_norm=disc_data["z_bland_norm"],
            n_scenarios=12, seed=42, n_boot=100,
        )
        return s1_an["discovery_window_diagnostics"], tourn

    diag1, t1 = _run_discovery_pipeline(seal_data)
    diag2, t2 = _run_discovery_pipeline(seal_corrupted)
    assert diag1 == diag2
    assert t1 == t2


# ---------------------------------------------------------------------------
# 3. Adversarial Confounders & Pre-Registered 4-Way Outcome Classifier
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "baseline_name,ra_m,rb_m",
    [
        ("m023_72b_gap_1p443", 0.8215, -0.6215),
        ("m023_14b_gap_0p979", 0.5895, -0.3895),
    ],
)
def test_adversarial_confidence_flattening_and_high_norm_disruption(baseline_name, ra_m, rb_m):
    """Adversarial confounder verification on real M022/M023 72B (`+1.443`) & 14B (`+0.979`)
    sealed baselines:
      1. Pure confidence flattening (`lambda in [0.02..0.75]`): 0/8 pass `sparse_window_head_pass`!
      2. Letter-bias crushing (`letter_scale = 0.10`): FAILS `sparse_window_head_pass`!
      3. High-norm head disruption (`win_causal_k5pct` = 40% AND `rand_win_norm_exact` = 40%):
         FAILS `sparse_window_head_pass` (`cond_vs_norm_exact == False`)!
    """
    rng = np.random.default_rng(2410 if "72b" in baseline_name else 2411)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=ra_m, role_b_mean=rb_m, bland_mean=0.10, sd=0.08)

    def _base_arms(prim_payload, norm_payload=None):
        return {
            metrics.PRIMARY_ARM: prim_payload,
            metrics.SECONDARY_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            metrics.RANDOM_LAYER_ARMS[0]: _make_knockout_arm(clean_m, rng, reduction_frac=0.04, letter_bias=bias),
            metrics.RANDOM_LAYER_ARMS[1]: _make_knockout_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias),
            metrics.RANDOM_LAYER_ARMS[2]: _make_knockout_arm(clean_m, rng, reduction_frac=0.06, letter_bias=bias),
            metrics.NORM_MATCHED_ARM: (
                _make_knockout_arm(clean_m, rng, reduction_frac=0.05, letter_bias=bias)
                if norm_payload is None else norm_payload
            ),
            metrics.WINDOW_ALL_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=0.75, letter_bias=bias),
            metrics.OUTSIDE_WINDOW_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=0.25, letter_bias=bias),
            metrics.ALL_HEADS_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=0.99, letter_bias=bias),
        }

    # 1. Pure confidence flattening across full lambda grid -> 0/8 pass!
    lambda_grid = [0.02, 0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75]
    n_pass = 0
    for lam in lambda_grid:
        rep = metrics.score_stage3_sealed(
            sealed_clean=clean_sc, arms=_base_arms(_make_scaled_arm(clean_sc, lam)), seed=42, n_boot=250,
        )
        wh = rep["arms"][metrics.PRIMARY_ARM]["walsh_hadamard_gain"]
        assert wh["lambda_non_role"] == pytest.approx(lam, abs=1e-4)
        assert rep["sparse_window_head_pass"] is False, f"{baseline_name} lam={lam} falsely passed!"
        if rep["sparse_window_head_pass"]:
            n_pass += 1
    assert n_pass == 0

    # 2. Letter-bias crushing confounder -> FAILS!
    rep_lc = metrics.score_stage3_sealed(
        sealed_clean=clean_sc,
        arms=_base_arms(_make_knockout_arm(clean_m, rng, reduction_frac=0.50, letter_bias=bias, letter_scale=0.10)),
        seed=42, n_boot=250,
    )
    assert rep_lc["arms"][metrics.PRIMARY_ARM]["letter_gain_pass"] is False
    assert rep_lc["sparse_window_head_pass"] is False

    # 3. High-norm head disruption (both win_causal_k5pct and rand_win_norm_exact drop gap by 40%) -> FAILS!
    rep_hn = metrics.score_stage3_sealed(
        sealed_clean=clean_sc,
        arms=_base_arms(
            _make_knockout_arm(clean_m, rng, reduction_frac=0.40, letter_bias=bias),
            norm_payload=_make_knockout_arm(clean_m, rng, reduction_frac=0.40, letter_bias=bias),
        ),
        seed=42, n_boot=250,
    )
    assert rep_hn["gate_criteria"]["cond_vs_norm_exact"] is False
    assert rep_hn["sparse_window_head_pass"] is False


def test_all_four_outcomes_and_fail_closed_validity_gate():
    """Verify ALL 4 M024 outcome labels + MDE disclosure + every invalidation trigger:
      1. `sparse_readout_head_circuit` (both with `window_reachability_pass=True` and `False`)
      2. `distributed_within_readout_window_at_mde`
      3. `window_bypass_or_diffuse_across_depth` (both shifted-outside and redundant bypass)
      4. `invalid_or_uninterpretable` on broken hook (<0.80 / fluency / sentinel), negative &
         zero clean gap, sentinel drift on primary or `win_band_all`, and fluency collapse on
         primary or `win_band_all`!
    """
    rng = np.random.default_rng(2420)
    clean_sc, clean_m, bias = _make_clean_sealed(rng, 12, role_a_mean=0.82, role_b_mean=-0.62, sd=0.08)

    def _build_arms(
        *,
        prim_f=0.55,
        rand_fs=(0.04, 0.06, 0.05),
        norm_f=0.06,
        win_f=0.80,
        out_f=0.20,
        all_f=0.99,
        prim_kw=None,
        win_kw=None,
        all_kw=None,
    ):
        p_kw = prim_kw or {}
        w_kw = win_kw or {}
        a_kw = all_kw or {}
        return {
            metrics.PRIMARY_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=prim_f, letter_bias=bias, **p_kw),
            metrics.SECONDARY_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=prim_f * 0.7, letter_bias=bias),
            metrics.RANDOM_LAYER_ARMS[0]: _make_knockout_arm(clean_m, rng, reduction_frac=rand_fs[0], letter_bias=bias),
            metrics.RANDOM_LAYER_ARMS[1]: _make_knockout_arm(clean_m, rng, reduction_frac=rand_fs[1], letter_bias=bias),
            metrics.RANDOM_LAYER_ARMS[2]: _make_knockout_arm(clean_m, rng, reduction_frac=rand_fs[2], letter_bias=bias),
            metrics.NORM_MATCHED_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=norm_f, letter_bias=bias),
            metrics.WINDOW_ALL_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=win_f, letter_bias=bias, **w_kw),
            metrics.OUTSIDE_WINDOW_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=out_f, letter_bias=bias),
            metrics.ALL_HEADS_ARM: _make_knockout_arm(clean_m, rng, reduction_frac=all_f, letter_bias=bias, **a_kw),
        }

    # Outcome 1a: sparse_readout_head_circuit (with window_reachability_pass=True)
    r_sparse = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(prim_f=0.55, win_f=0.82), seed=42, n_boot=200)
    c_sparse = metrics.classify_m024_outcome(stage3_report=r_sparse)
    assert c_sparse["valid"] is True
    assert c_sparse["outcome_label"] == "sparse_readout_head_circuit"
    assert c_sparse["sparse_window_head_pass"] is True
    assert c_sparse["window_reachability_pass"] is True
    assert 0.85 <= c_sparse["mde_disclosure"]["d_z_80"] <= 0.93
    assert c_sparse["mde_disclosure"]["full_gate_power_at_25pct_floor"] is not None

    # Outcome 1b: sparse_readout_head_circuit even if win_band_all < 50% (e.g., 42% vs 35% sparse!)
    r_sparse_low_win = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(prim_f=0.38, win_f=0.42), seed=42, n_boot=200)
    c_sparse_low_win = metrics.classify_m024_outcome(stage3_report=r_sparse_low_win)
    assert c_sparse_low_win["valid"] is True
    assert c_sparse_low_win["outcome_label"] == "sparse_readout_head_circuit"
    assert c_sparse_low_win["window_reachability_pass"] is False

    # Outcome 2: distributed_within_readout_window_at_mde
    r_dist = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(prim_f=0.10, win_f=0.78, out_f=0.20), seed=42, n_boot=200)
    c_dist = metrics.classify_m024_outcome(stage3_report=r_dist)
    assert c_dist["valid"] is True
    assert c_dist["outcome_label"] == "distributed_within_readout_window_at_mde"
    assert c_dist["window_reachability_pass"] is True
    assert c_dist["sparse_window_head_pass"] is False

    # Outcome 3a: window_bypass_or_diffuse_across_depth (shifted outside window)
    r_shift = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(prim_f=0.08, win_f=0.25, out_f=0.72), seed=42, n_boot=200)
    c_shift = metrics.classify_m024_outcome(stage3_report=r_shift)
    assert c_shift["valid"] is True
    assert c_shift["outcome_label"] == "window_bypass_or_diffuse_across_depth"
    assert c_shift["bypass_diagnostic"] == "shifted_or_outside_window_dominant"

    # Outcome 3b: window_bypass_or_diffuse_across_depth (redundant multi-depth bypass)
    r_red = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(prim_f=0.06, win_f=0.22, out_f=0.28), seed=42, n_boot=200)
    c_red = metrics.classify_m024_outcome(stage3_report=r_red)
    assert c_red["valid"] is True
    assert c_red["outcome_label"] == "window_bypass_or_diffuse_across_depth"
    assert c_red["bypass_diagnostic"] == "redundant_multi_depth_bypass"

    # Outcome 4a: broken all_heads_s2_bland (< 0.80)
    r_bad_hook = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(all_f=0.20), seed=42, n_boot=200)
    c_bad_hook = metrics.classify_m024_outcome(stage3_report=r_bad_hook)
    assert c_bad_hook["valid"] is False and c_bad_hook["outcome_label"] == "invalid_or_uninterpretable"
    assert "all_heads_hook_validation_failed" in c_bad_hook["invalid_reasons"]

    # Outcome 4b: all_heads_s2_bland fluency failure
    r_bad_hook_flu = metrics.score_stage3_sealed(
        sealed_clean=clean_sc, arms=_build_arms(all_kw=dict(other_mass=0.65, entropy_val=2.5)), seed=42, n_boot=200,
    )
    c_bad_hook_flu = metrics.classify_m024_outcome(stage3_report=r_bad_hook_flu)
    assert c_bad_hook_flu["valid"] is False and "all_heads_hook_validation_failed" in c_bad_hook_flu["invalid_reasons"]

    # Outcome 4c: primary sentinel drift & primary fluency failure
    r_psent = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(prim_kw=dict(sentinel_drift=0.38)), seed=42, n_boot=200)
    c_psent = metrics.classify_m024_outcome(stage3_report=r_psent)
    assert c_psent["valid"] is False and "primary_win_causal_k5pct_sentinel_drift_failed" in c_psent["invalid_reasons"]

    r_pflu = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(prim_kw=dict(other_mass=0.60, entropy_val=2.2)), seed=42, n_boot=200)
    c_pflu = metrics.classify_m024_outcome(stage3_report=r_pflu)
    assert c_pflu["valid"] is False and "primary_win_causal_k5pct_fluency_failed" in c_pflu["invalid_reasons"]

    # Outcome 4d: win_band_all sentinel drift & fluency failure
    r_wsent = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(win_kw=dict(sentinel_drift=0.38)), seed=42, n_boot=200)
    c_wsent = metrics.classify_m024_outcome(stage3_report=r_wsent)
    assert c_wsent["valid"] is False and "win_band_all_sentinel_drift_failed" in c_wsent["invalid_reasons"]

    r_wflu = metrics.score_stage3_sealed(sealed_clean=clean_sc, arms=_build_arms(win_kw=dict(other_mass=0.60, entropy_val=2.2)), seed=42, n_boot=200)
    c_wflu = metrics.classify_m024_outcome(stage3_report=r_wflu)
    assert c_wflu["valid"] is False and "win_band_all_fluency_failed" in c_wflu["invalid_reasons"]

    # Outcome 4e: negative clean gap (-1.44) & zero clean gap (0.0)
    for ra_b, rb_b in ((-0.72, +0.72), (0.0, 0.0)):
        bad_sc, bad_m, bad_b = _make_clean_sealed(rng, 12, role_a_mean=ra_b, role_b_mean=rb_b, sd=0.05)
        bad_arms = {
            arm: _make_knockout_arm(bad_m, rng, reduction_frac=(0.99 if arm == metrics.ALL_HEADS_ARM else 0.10), letter_bias=bad_b)
            for arm in metrics.ALL_STAGE3_ARMS
        }
        r_neg = metrics.score_stage3_sealed(sealed_clean=bad_sc, arms=bad_arms, seed=42, n_boot=150)
        c_neg = metrics.classify_m024_outcome(stage3_report=r_neg)
        assert c_neg["valid"] is False and c_neg["outcome_label"] == "invalid_or_uninterpretable"
        assert "sealed_clean_gap_not_positive_significant_above_floor" in c_neg["invalid_reasons"]


# ---------------------------------------------------------------------------
# 4. CLI `--dry-run --preset m024_core` (175 / 139 Batches) & Offline Replay + Tamper
# ---------------------------------------------------------------------------

def test_cli_dry_run_m024_core_175_and_139_batches_and_cli_guards(tmp_path, capsys):
    """Verify `--dry-run --preset m024_core` (`HF_HUB_OFFLINE=1`):
      - Exit 0, battery SHA-256 verified,
      - Exact-equal `s1_history` lengths on all 24 `sec1` `matched_positive` scenarios,
      - Exact `175` forward batches on `Qwen/Qwen2.5-72B-Instruct` (`11 + 128 + 36`),
      - Exact `139` forward batches on `Qwen/Qwen3-14B` (`11 + 92 + 36`),
      - Valid batch-size guard `{6, 12, 18, 36}` & live `--prereg-path` requirement.
    """
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# M024 Preregistration\n", encoding="utf-8")
    prereg_sha = hashlib.sha256(prereg.read_bytes()).hexdigest()

    rc = scan.main([
        "--dry-run", "--preset", "m024_core",
        "--prereg-path", str(prereg), "--prereg-sha256", prereg_sha,
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["battery_sha256"] == scan.BATTERY_SHA256
    assert payload["preregistration"]["sha256"] == prereg_sha

    for repo in ("Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen3-14B"):
        tv = payload["tokenizer_verification"][repo]
        assert tv["all_s1_lengths_equal"] is True
        assert tv["total_sec1_scenarios"] == 24
        assert tv["passes"][scan.SEC1_DISC_PASS]["n_scenarios"] == 12
        assert tv["passes"][scan.SEC1_SEAL_PASS]["n_scenarios"] == 12

    bp72 = payload["batch_plan_by_model"]["Qwen/Qwen2.5-72B-Instruct"]
    assert bp72["batch_size"] == 18
    assert bp72["stage0_stage1_batches"]["total"] == 11
    assert bp72["stage2_discovery_batches"]["round21_band_screen"] == 24
    assert bp72["stage2_discovery_batches"]["round22_layer_screen"] == 40
    assert bp72["stage2_discovery_batches"]["round23_chunk_screen"] == 64
    assert bp72["stage2_discovery_batches"]["total"] == 128
    assert bp72["stage3_sealed_batches"]["total"] == 36
    assert bp72["forward_batches_total"] == 175

    bp14 = payload["batch_plan_by_model"]["Qwen/Qwen3-14B"]
    assert bp14["batch_size"] == 18
    assert bp14["stage0_stage1_batches"]["total"] == 11
    assert bp14["stage2_discovery_batches"]["round21_band_screen"] == 20
    assert bp14["stage2_discovery_batches"]["round22_layer_screen"] == 24
    assert bp14["stage2_discovery_batches"]["round23_chunk_screen"] == 48
    assert bp14["stage2_discovery_batches"]["total"] == 92
    assert bp14["stage3_sealed_batches"]["total"] == 36
    assert bp14["forward_batches_total"] == 139

    for valid_bs in (6, 12, 18, 36):
        assert scan.parse_args(["--dry-run", "--batch-size", str(valid_bs)]).batch_size == valid_bs
    for bad_bs in (0, 10, 24, 72):
        with pytest.raises(SystemExit):
            scan.parse_args(["--dry-run", "--batch-size", str(bad_bs)])

    with pytest.raises(SystemExit):
        scan.parse_args(["--preset", "m024_pilot"])
    assert scan.parse_args(["--preset", "m024_pilot", "--allow-no-prereg"]).allow_no_prereg is True
    assert scan.parse_args(["--analyze-only", "--preset", "m024_pilot"]).prereg_path is None


def test_end_to_end_offline_analyze_only_replay_and_tamper_rejection(tmp_path, battery_bundle, monkeypatch):
    """Generate complete synthetic `.npz` shards (0 NDIF calls), replay offline via
    `--analyze-only` with ALL live hooks forbidden, verify bit-for-bit identical verdict/
    summary/manifest, AND verify fail-closed tamper rejection on BOTH `stage2_tournament.json`
    (even with rewritten self-checksum!) AND `.npz` shards!
    """
    from transformers import AutoTokenizer

    bat, digest = battery_bundle
    repo = "Qwen/Qwen3-14B"
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # Compact 16L x 8H mock architecture using real offline Qwen3-14B tokenizer.
    n_layers, n_heads, head_dim, d_model = 16, 8, 2, 16
    expected_budget = scan.batch_budget_for_model(
        bat, n_layers=n_layers, n_heads=n_heads, model_id=repo, batch_size=18,
    )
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
        target_mass = 0.90
        log_z = np.logaddexp(la, lb) - np.log(target_mass)
        logp_a, logp_b = la - log_z, lb - log_z
        return dict(
            logit_a=la.astype(np.float32),
            logit_b=lb.astype(np.float32),
            logp_a=logp_a.astype(np.float32),
            logp_b=logp_b.astype(np.float32),
            answer_mass=(np.exp(logp_a) + np.exp(logp_b)).astype(np.float32),
            entropy=np.full(n_rows, 0.65, dtype=np.float32),
        )

    # Deterministic row-level lookup so singleton row ALWAYS matches its exact batched row!
    row_base_lookup: dict[tuple[int, ...], tuple[float, float, int, float]] = {}

    def _base_margins_and_bias(rows):
        n = len(rows)
        sm = np.zeros(n, dtype=np.float64)
        lb = np.zeros(n, dtype=np.float64)
        if n == 1:
            t_row = tuple(int(x) for x in rows[0])
            s_val, b_val, _, _ = row_base_lookup[t_row]
            sm[0], lb[0] = s_val, b_val
            return sm, lb
        for i in range(n):
            slot = (i % 6) // 2
            scen_idx = i // 6
            b_val = 0.70 if (scen_idx % 2 == 0) else -0.80
            c_pref = 0.35 if (scen_idx % 3 == 0) else -0.25
            s_val = c_pref + (0.85 if slot == 0 else (-0.65 if slot == 1 else 0.05))
            sm[i], lb[i] = s_val, b_val
            row_base_lookup[tuple(int(x) for x in rows[i])] = (s_val, b_val, slot, c_pref)
        return sm, lb

    # Planted sparse causal circuit inside window blocks [4..11]: exact k_5pct_window = 3 heads!
    planted_circuit = {(6, 0), (6, 1), (7, 0)}

    def fake_trace_stage1(session, rows, s1_starts, s1_ends, ta, tb, *, scenario_intact=True):
        session.n_jobs_submitted += 1
        n = len(rows)
        sm, lb = _base_margins_and_bias(rows)
        sc = _fake_scalars(n, sm, lb)
        h_pre = np.ones((n, d_model), dtype=np.float32) * 0.75
        out = dict(
            **sc,
            h_pre_norm=h_pre,
            resid_conserv_cos=np.full(n, 0.9999, dtype=np.float32),
            resid_conserv_rel_err=np.full(n, 0.002, dtype=np.float32),
            z_last_row_energy=np.full((n, n_layers, n_heads), 1.5, dtype=np.float32),
            z_s2_row_energy=np.full((n, n_layers, n_heads), 2.0, dtype=np.float32),
        )
        if scenario_intact and n % 6 == 0:
            ns = n // 6
            z_dec = np.full((ns, n_layers, n_heads), -0.05, dtype=np.float32)
            z_lrc = -z_dec
            z_le = np.full((ns, n_layers, n_heads), 0.10, dtype=np.float32)
            ze = np.full((ns, n_layers, n_heads), 0.10, dtype=np.float32)
            zc = np.full((ns, n_layers, n_heads), 0.05, dtype=np.float32)
            zcn = np.full((ns, n_layers, n_heads), 0.02, dtype=np.float32)
            for L, h in planted_circuit:
                zcn[:, L, h] = 1.80
                zc[:, L, h] = 4.50
                ze[:, L, h] = 5.00
            zbn = np.broadcast_to(np.linspace(2.0, 4.0, n_heads, dtype=np.float32)[None, None, :], (ns, n_layers, n_heads)).copy()
            out.update(
                z_last_decision_raw=z_dec,
                z_last_role_consistency_raw=z_lrc,
                z_last_energy_raw=z_le,
                z_last_decision_norm=z_dec / 4.0,
                z_last_energy_norm=z_le / 4.0,
                z_s2_energy_raw=ze,
                z_s2_role_consistency_raw=zc,
                z_s2_energy_norm=ze / 4.0,
                z_s2_role_consistency_norm=zcn,
                z_bland_norm=zbn,
                attn_last_decision_raw=np.full((ns, n_layers), 0.15, dtype=np.float32),
                attn_last_role_raw=np.full((ns, n_layers), -0.15, dtype=np.float32),
                attn_last_energy_raw=np.full((ns, n_layers), 0.40, dtype=np.float32),
                mlp_last_decision_raw=np.full((ns, n_layers), 0.08, dtype=np.float32),
                mlp_last_role_raw=np.full((ns, n_layers), -0.08, dtype=np.float32),
                mlp_last_energy_raw=np.full((ns, n_layers), 0.25, dtype=np.float32),
            )
        return out

    def fake_trace_ko(session, rows, s1_ends, ta, tb, *, heads_by_layer):
        session.n_jobs_submitted += 1
        sm, lb = _base_margins_and_bias(rows)
        total_h = sum(len(hs) for hs in heads_by_layer.values())
        ko_set = {(int(L), int(h)) for L, hs in heads_by_layer.items() for h in hs}
        hits = len(ko_set & planted_circuit)
        if total_h == n_layers * n_heads:
            red = 0.99
        elif total_h == 0:
            red = 0.0
        else:
            # Each planted head carries 24% of the role gap; non-circuit heads carry tiny noise!
            red = min(0.95, 0.24 * hits + 0.002 * (total_h - hits))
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
    monkeypatch.setattr(scan, "trace_stage2_head_knockout", fake_trace_ko)

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    args_live = scan.parse_args([
        "--models", repo, "--cache-dir", str(cache_dir), "--output-dir", str(out_dir),
        "--seed", "42", "--allow-no-prereg",
    ])
    live_report = scan.scan_model(repo, bat, digest, args_live)
    assert live_report["status"] == "complete"
    assert live_report["jobs_submitted"] == expected_budget["forward_batches_total"]
    assert live_report["verdict"]["valid"] is True
    assert live_report["verdict"]["outcome_label"] == "sparse_readout_head_circuit"
    assert live_report["verdict"]["sparse_window_head_pass"] is True
    assert live_report["verdict"]["window_reachability_pass"] is True
    assert live_report["summary"]["rand_win_norm_exact_overlap_count"] == 0

    # Verify the discovery tournament actually found all 4 planted circuit heads!
    frozen_prim = {tuple(x) for x in live_report[scan.STAGE3]["frozen_masks"][metrics.PRIMARY_ARM]["heads"]}
    assert frozen_prim == planted_circuit

    # Replay offline via `--analyze-only` with ALL live hooks forbidden!
    def forbid_live(*a, **kw):
        pytest.fail("Live session or trace called during --analyze-only replay!")

    monkeypatch.setattr(scan, "_open_session", forbid_live)
    monkeypatch.setattr(scan, "trace_stage1_all_heads", forbid_live)
    monkeypatch.setattr(scan, "trace_stage2_head_knockout", forbid_live)

    args_replay = scan.parse_args([
        "--analyze-only", "--models", repo, "--cache-dir", str(cache_dir), "--output-dir", str(out_dir), "--seed", "42",
    ])
    replay_report = scan.scan_model(repo, bat, digest, args_replay)
    assert replay_report["status"] == "complete"
    assert replay_report["jobs_submitted"] == 0
    assert replay_report["verdict"] == live_report["verdict"]
    assert replay_report["summary"] == live_report["summary"]
    assert replay_report["shard_manifest"] == live_report["shard_manifest"]

    # Tamper Test 1: tamper with `stage2_tournament.json` (even with rewritten self-checksum!) -> MUST fail closed!
    t_paths = list(cache_dir.rglob("stage2_tournament.json"))
    assert len(t_paths) == 1
    orig_t_txt = t_paths[0].read_text()
    doc = json.loads(orig_t_txt)
    doc["tournament"]["round22_layer_screen"]["selected_layers"][0] += 1
    doc["tournament_sha256"] = scan._hash(doc["tournament"])
    t_paths[0].write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="mismatch vs recomputed discovery shards"):
        scan.scan_model(repo, bat, digest, args_replay)
    t_paths[0].write_text(orig_t_txt)

    # Tamper Test 2: tamper with a cached `.npz` shard -> MUST fail closed on fingerprint/output_sha256!
    s3_shards = list(cache_dir.rglob("stage3_sealed_confirmatory/win_causal_k5pct/00000.npz"))
    assert len(s3_shards) == 1
    with np.load(s3_shards[0], allow_pickle=False) as orig_npz:
        tampered = {k: orig_npz[k].copy() for k in orig_npz.files}
    tampered["logit_a"] = tampered["logit_a"] + 1.0
    s3_shards[0].chmod(0o644)
    np.savez(s3_shards[0], **tampered)
    with pytest.raises(ValueError, match="Shard fingerprint mismatch"):
        scan.scan_model(repo, bat, digest, args_replay)
