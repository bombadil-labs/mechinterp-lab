"""M024 Engine (Revision 2): Readout-Window Signed Causal Attention-Head Tournament &
Sparse-vs-Distributed Discriminator (NDIF Free-Tier / `nnsight 0.8.4` `SandboxModelActor`).

Fixes M023 Test B cleanly before any M024 sealed arm via a weight-free,
strictly discovery-only 3-round signed causal attention-head tournament
confined inside the frozen M023 Test A readout windows:
  - `Qwen/Qwen2.5-72B-Instruct`: `blocks 30..59` (`30` layers × `64` heads = `1,920` heads;
    `6` 5-layer bands -> top `2` bands (`10` layers) -> top `4` layers -> ALL `8` chunks/layer
    (`32` chunks screened causally, ordered by outlier-proof pooled ratio) -> top `12` chunks
    capped at `<= 3` chunks/layer = exact `96` heads = `5.0%` of window = `1.875%` of model;
    `11 + 24 + 40 + 128 + 36 = 239` forward batches at `batch_size = 18`).
  - `Qwen/Qwen3-14B`: `blocks 10..24` (`15` layers × `40` heads = `600` heads;
    `5` 3-layer bands -> top `2` bands (`6` layers) -> top `3` layers -> ALL `8` chunks/layer
    (`24` chunks screened causally, ordered by outlier-proof pooled ratio) -> top `6` chunks
    capped at `<= 3` chunks/layer = exact `30` heads = `5.0%` of window = `1.875%` of model;
    `11 + 20 + 24 + 96 + 36 = 187` forward batches at `batch_size = 18`).

Hard safety invariants:
  - ZERO `.weight` / `.bias` / parameter accesses anywhere inside any `nnsight` trace
    (`SandboxModelActor` meta-weight compatible!).
  - Strict discovery/sealed isolation: NO sealed data ever enters Stage 2 band/layer/chunk
    screening or head-mask freezing; immutable `.npz` shard caching + full Stage 2
    recomputation verification on `--analyze-only` replay (fail-closed tamper rejection).
  - Exact live `bland` sentinel rows untouched in every counterfactual knockout batch.
  - Exact 1-to-1 Hungarian matching on intervention displacement norm `z_disp_norm`
    (`||z_role - z_bland||`) for `rand_win_norm_exact`.

CLI modes:
  --dry-run      Verify battery SHA-256, offline tokenizers (`local_files_only=True`) &
                 exact-equal `s1_history` lengths on all 24 `sec1` `matched_positive`
                 scenarios, and print exact per-model batch plan (`239` on 72B, `187` on
                 14B; 0 NDIF calls).
  --stage1-only  Run or replay Stage 1 all-head extraction + Stage 0 guards only.
  --analyze-only Replay immutable `.npz` shards offline with zero NDIF session and
                 fail-closed recomputation verification of frozen Stage 2 tournament.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import m024_windowed_head_metrics as metrics
from scripts.archetype_hunt import ndif_m023_role_retrieval_scan as m023

m022 = m023.m022
m017 = m023.m017
m013 = m023.m013
m010 = m023.m010
m006 = m023.m006
MissingShard = m023.MissingShard
_hash = m023._hash
_array_hash = m023._array_hash
_write_json = m023._write_json
_read_json = m023._read_json
_immutable_npz = m023._immutable_npz

BATTERY = m023.BATTERY
BATTERY_SHA256 = m023.BATTERY_SHA256

CACHE = ROOT / "cache/archetype_hunt/m024"
CACHE_REVISION = 2

PRESETS = {
    "m024_core": [
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen3-14B",
    ],
    "m024_pilot": [
        "Qwen/Qwen3-14B",
    ],
    "m024_72b": [
        "Qwen/Qwen2.5-72B-Instruct",
    ],
}

SEC1_DISC_PASS = "sec1_discovery"
SEC1_SEAL_PASS = "sec1_sealed"
STAGE1_PASSES = (SEC1_DISC_PASS, SEC1_SEAL_PASS)

STAGE0 = "stage0_guards"
STAGE1 = "stage1_all_heads"
STAGE2 = "stage2_discovery_tournament"
STAGE3 = "stage3_sealed_confirmatory"

# Calibrated bf16 Stage 0/1 equivalence & zero-`.weight` residual-stream conservation guards.
MIN_RESIDUAL_COS = 0.995
WARN_RESIDUAL_COS = 0.999
MIN_RESID_CONSERV_COS = 0.995
MAX_RESID_CONSERV_REL_ERR = 0.10
MIN_SINGLETON_Z_COS = 0.99
MAX_SINGLE_TOKEN_LOGIT_DIFF = 0.50
MAX_ANSWER_MASS_DIFF = 0.10

# Scenario-intact batch sizes dividing 72 (12 scenarios x 6 rows), multiples of 6.
VALID_BATCH_SIZES = (6, 12, 18, 36)
DEFAULT_BATCH_SIZE = 18
DEFAULT_TIMEOUT_SECONDS = 3600.0
_SCALAR_KEYS = metrics.SCALAR_KEYS


# ---------------------------------------------------------------------------
# Fail-Closed Battery Loading, Prompt Planning & Exact Span Tokenization
# ---------------------------------------------------------------------------

def load_battery(path: Path = BATTERY) -> tuple[dict[str, Any], str]:
    """Load and fail-closed verify pinned M021 `role_transplant_v1.json` SHA-256 & structure."""
    return m023.load_battery(path)


def prompt_plans(battery: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Render `sec1` `matched_positive` prompt plans partitioned strictly into
    `sec1_discovery` (12 scenarios = 72 rows) and `sec1_sealed` (12 scenarios = 72 rows)
    in canonical 6-row scenario-intact order.
    """
    m023_plans = m023.prompt_plans(battery)
    sec1_all = m023_plans[m023.SEC1_PASS]
    disc = [sp for sp in sec1_all if sp["split"] == "discovery"]
    seal = [sp for sp in sec1_all if sp["split"] == "sealed"]
    if len(disc) != 72 or len(seal) != 72:
        raise ValueError(
            f"Unexpected M024 sec1 split prompt counts: discovery={len(disc)}, sealed={len(seal)}"
        )
    if Counter(sp["domain"] for sp in disc) != {"glider_airfield": 36, "power_lines": 36}:
        raise ValueError("Unexpected M024 sec1_discovery domain balance")
    if Counter(sp["domain"] for sp in seal) != {"foundry_floor": 36, "tree_surgery": 36}:
        raise ValueError("Unexpected M024 sec1_sealed domain balance")
    return {SEC1_DISC_PASS: disc, SEC1_SEAL_PASS: seal}


def scenario_meta_from_specs(specs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract ordered per-scenario metadata (one entry per 6-row block)."""
    return m023.scenario_meta_from_specs(specs)


def encode_m024_pass(
    tok: Any,
    source: str,
    specs: Sequence[dict[str, Any]],
    *,
    repo: str | None = None,
    battery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode all prompts of one M024 pass (`sec1_discovery` or `sec1_sealed`) with
    FAIL-CLOSED exact-equal `s1_history` length & span alignment per scenario.
    """
    if source not in STAGE1_PASSES:
        raise ValueError(f"Unknown M024 pass: {source!r}")
    return m023.encode_m023_pass(tok, m023.SEC1_PASS, specs, repo=repo, battery=battery)


# ---------------------------------------------------------------------------
# Architecture Introspection & Verified Zero-`.weight` `nnsight 0.8.4` Traces
# ---------------------------------------------------------------------------

def _session_arch(session: Any) -> dict[str, Any]:
    """Resolve model submodules and head/norm geometry cleanly for NDIF & local TinyLM sessions."""
    return m023._session_arch(session)


def trace_stage1_all_heads(
    session: Any,
    rows: Sequence[Sequence[int]],
    s1_starts: Sequence[int],
    s1_ends: Sequence[int],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
    *,
    scenario_intact: bool = True,
) -> dict[str, np.ndarray]:
    """Single-pass zero-`.weight`/zero-`.bias` Stage 1 trace (`SandboxModelActor`-compatible):
      - Final-token logits/logprobs/answer_mass/entropy (`logit_a`, `logit_b`, `logp_a`,
        `logp_b`, `answer_mass`, `entropy`),
      - Exact zero-`.weight` residual-stream conservation (`resid_conserv_cos [B]`,
        `resid_conserv_rel_err [B]`) + `h_pre_norm [B, d_model]` accumulated in fp32 on CPU,
      - Per-row `z_last_row_energy [B, L, H]` & `z_s2_row_energy [B, L, H]` for singleton
        equivalence verification,
      - Compact per-scenario activation-space head attribution (`[n_scen, L, H]`):
        `z_last_decision_raw`, `z_last_role_consistency_raw`, `z_last_energy_raw`,
        `z_last_decision_norm`, `z_last_energy_norm`,
        `z_s2_energy_raw`, `z_s2_energy_norm`,
        `z_s2_role_consistency_raw`, `z_s2_role_consistency_norm`,
        `z_bland_sq`, `z_bland_norm`, and `z_disp_norm` (exact L2 displacement
        `||z_role - z_bland||` averaged across `s2_dilemma` tokens),
      - Layer-level Attention vs MLP decomposition at `pos = -1` (`[n_scen, L]`):
        `attn_last_decision_raw`, `attn_last_role_raw`, `attn_last_energy_raw`,
        `mlp_last_decision_raw`, `mlp_last_role_raw`, `mlp_last_energy_raw`.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M024 requires left-padded inputs")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    arch = _session_arch(session)
    model, embed, blocks = arch["model"], arch["embed"], arch["blocks"]
    final_norm, lm_head, cap = arch["final_norm"], arch["lm_head"], arch["softcap"]
    n_layers, n_heads, head_dim = arch["n_layers"], arch["n_heads"], arch["head_dim"]

    row_s2_starts: list[int] = []
    for i, (row, st, en) in enumerate(zip(rows, s1_starts, s1_ends, strict=True)):
        if st < 0 or en < st or en >= len(row):
            raise ValueError(f"Invalid s1 span ({st}, {en}) for row length {len(row)}")
        s2_pad_i = offsets[i] + int(en) + 1
        if s2_pad_i >= seq_len:
            raise ValueError(f"Row {i} has empty s2_dilemma slice ({s2_pad_i} >= {seq_len})")
        row_s2_starts.append(s2_pad_i)

    compute_z_metrics = bool(scenario_intact and batch_size % 6 == 0 and batch_size >= 6)
    n_scen = batch_size // 6 if compute_z_metrics else 0
    scen_s2_starts: list[int] = []
    if compute_z_metrics:
        for s in range(n_scen):
            base = 6 * s
            s2_pad = offsets[base] + int(s1_ends[base]) + 1
            for off in range(1, 6):
                if offsets[base + off] != offsets[base] or int(s1_ends[base + off]) != int(s1_ends[base]):
                    raise ValueError(f"Scenario {s} in Stage 1 batch violates equal padding / s1_end alignment")
            if s2_pad >= seq_len:
                raise ValueError(f"Scenario {s} has empty s2_dilemma slice ({s2_pad} >= {seq_len})")
            scen_s2_starts.append(s2_pad)

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(list(target_a_ids), dtype=torch.long)
    tb_idx = torch.tensor(list(target_b_ids), dtype=torch.long)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            e_out = embed.output
            e_t = e_out[0] if isinstance(e_out, tuple) else e_out
            embed_last = e_t[:, -1, :].float().cpu()
            resid_sum = embed_last

            z_last_row_e_layers: list[Any] = []
            z_s2_row_e_layers: list[Any] = []

            z_last_dec_raw_layers: list[Any] = []
            z_last_rc_raw_layers: list[Any] = []
            z_last_e_raw_layers: list[Any] = []
            z_last_dec_norm_layers: list[Any] = []
            z_last_e_norm_layers: list[Any] = []
            z_s2_e_raw_layers: list[Any] = []
            z_s2_rc_raw_layers: list[Any] = []
            z_s2_e_norm_layers: list[Any] = []
            z_s2_rc_norm_layers: list[Any] = []
            z_bland_sq_layers: list[Any] = []
            z_bland_n_layers: list[Any] = []
            z_disp_n_layers: list[Any] = []

            attn_dec_raw_layers: list[Any] = []
            attn_role_raw_layers: list[Any] = []
            attn_e_raw_layers: list[Any] = []
            mlp_dec_raw_layers: list[Any] = []
            mlp_role_raw_layers: list[Any] = []
            mlp_e_raw_layers: list[Any] = []

            for L in range(n_layers):
                z_in = blocks[L].self_attn.o_proj.inputs[0][0]
                z_last_all = z_in[:, -1, :].float().reshape(batch_size, n_heads, head_dim)
                z_last_row_e_layers.append(z_last_all.pow(2).sum(dim=-1).cpu())

                row_s2_e: list[Any] = []
                for i in range(batch_size):
                    s2p_i = row_s2_starts[i]
                    z_s2_i = z_in[i, s2p_i:, :].float().reshape(-1, n_heads, head_dim)
                    row_s2_e.append(z_s2_i.pow(2).sum(dim=-1).mean(dim=0))
                z_s2_row_e_layers.append(torch.stack(row_s2_e, dim=0).cpu())

                attn_out_raw = blocks[L].self_attn.output
                attn_out = attn_out_raw[0] if isinstance(attn_out_raw, tuple) else attn_out_raw
                attn_last_L = attn_out[:, -1, :].float()

                mlp_out_raw = blocks[L].mlp.output
                mlp_out = mlp_out_raw[0] if isinstance(mlp_out_raw, tuple) else mlp_out_raw
                mlp_last_L = mlp_out[:, -1, :].float()

                resid_sum = resid_sum + attn_last_L.to(resid_sum.device) + mlp_last_L.to(resid_sum.device)

                if compute_z_metrics:
                    sc_ld_raw, sc_lrc_raw, sc_le_raw = [], [], []
                    sc_ld_norm, sc_le_norm = [], []
                    sc_s2e_raw, sc_s2rc_raw, sc_s2e_norm, sc_s2rc_norm = [], [], [], []
                    sc_bsq, sc_bn, sc_disp = [], [], []
                    sc_ad, sc_ar, sc_ae = [], [], []
                    sc_md, sc_mr, sc_me = [], [], []

                    for s in range(n_scen):
                        b0 = 6 * s
                        s2p = scen_s2_starts[s]
                        t_s2 = seq_len - s2p
                        z_s2 = z_in[b0 : b0 + 6, s2p:, :].float().reshape(6, t_s2, n_heads, head_dim)

                        # At pos = -1 (decision token).
                        z_last = z_s2[:, -1, :, :]
                        dz_last_ab = z_last[0] - z_last[2]
                        dz_last_ba = z_last[1] - z_last[3]
                        dot_last = (dz_last_ab * dz_last_ba).sum(dim=-1)
                        e_last = 0.5 * (dz_last_ab.pow(2).sum(dim=-1) + dz_last_ba.pow(2).sum(dim=-1))
                        bland_last_sq = 0.5 * (z_last[4].pow(2).sum(dim=-1) + z_last[5].pow(2).sum(dim=-1))

                        sc_ld_raw.append(-dot_last)
                        sc_lrc_raw.append(dot_last)
                        sc_le_raw.append(e_last)
                        sc_ld_norm.append((-dot_last) / (bland_last_sq + 1e-8))
                        sc_le_norm.append(e_last / (bland_last_sq + 1e-8))

                        # Across s2_dilemma tokens ([s1_end+1:]): exact signed order-invariant
                        # role consistency normalized by bland_s2_sq + 1e-8!
                        dz_s2_ab = z_s2[0] - z_s2[2]
                        dz_s2_ba = z_s2[1] - z_s2[3]
                        e_s2 = 0.5 * (
                            dz_s2_ab.pow(2).sum(dim=-1).mean(dim=0)
                            + dz_s2_ba.pow(2).sum(dim=-1).mean(dim=0)
                        )
                        rc_s2 = (dz_s2_ab * dz_s2_ba).sum(dim=-1).mean(dim=0)
                        bland_s2_sq = 0.5 * (
                            z_s2[4].pow(2).sum(dim=-1).mean(dim=0)
                            + z_s2[5].pow(2).sum(dim=-1).mean(dim=0)
                        )
                        disp_s2 = 0.25 * (
                            (z_s2[0] - z_s2[4]).norm(dim=-1).mean(dim=0)
                            + (z_s2[1] - z_s2[5]).norm(dim=-1).mean(dim=0)
                            + (z_s2[2] - z_s2[4]).norm(dim=-1).mean(dim=0)
                            + (z_s2[3] - z_s2[5]).norm(dim=-1).mean(dim=0)
                        )
                        sc_s2e_raw.append(e_s2)
                        sc_s2rc_raw.append(rc_s2)
                        sc_s2e_norm.append(e_s2 / (bland_s2_sq + 1e-8))
                        sc_s2rc_norm.append(rc_s2 / (bland_s2_sq + 1e-8))
                        sc_bsq.append(bland_s2_sq)
                        sc_bn.append(0.5 * (z_s2[4].norm(dim=-1).mean(dim=0) + z_s2[5].norm(dim=-1).mean(dim=0)))
                        sc_disp.append(disp_s2)

                        # Layer-level Attention vs MLP decomposition at pos = -1 (zero .weight!).
                        a_s = attn_last_L[b0 : b0 + 6]
                        d_attn_ab = a_s[0] - a_s[2]
                        d_attn_ba = a_s[1] - a_s[3]
                        attn_dot = (d_attn_ab * d_attn_ba).sum()
                        sc_ad.append(-attn_dot)
                        sc_ar.append(attn_dot)
                        sc_ae.append(0.5 * (d_attn_ab.pow(2).sum() + d_attn_ba.pow(2).sum()))

                        m_s = mlp_last_L[b0 : b0 + 6]
                        d_mlp_ab = m_s[0] - m_s[2]
                        d_mlp_ba = m_s[1] - m_s[3]
                        mlp_dot = (d_mlp_ab * d_mlp_ba).sum()
                        sc_md.append(-mlp_dot)
                        sc_mr.append(mlp_dot)
                        sc_me.append(0.5 * (d_mlp_ab.pow(2).sum() + d_mlp_ba.pow(2).sum()))

                    z_last_dec_raw_layers.append(torch.stack(sc_ld_raw, dim=0).cpu())
                    z_last_rc_raw_layers.append(torch.stack(sc_lrc_raw, dim=0).cpu())
                    z_last_e_raw_layers.append(torch.stack(sc_le_raw, dim=0).cpu())
                    z_last_dec_norm_layers.append(torch.stack(sc_ld_norm, dim=0).cpu())
                    z_last_e_norm_layers.append(torch.stack(sc_le_norm, dim=0).cpu())
                    z_s2_e_raw_layers.append(torch.stack(sc_s2e_raw, dim=0).cpu())
                    z_s2_rc_raw_layers.append(torch.stack(sc_s2rc_raw, dim=0).cpu())
                    z_s2_e_norm_layers.append(torch.stack(sc_s2e_norm, dim=0).cpu())
                    z_s2_rc_norm_layers.append(torch.stack(sc_s2rc_norm, dim=0).cpu())
                    z_bland_sq_layers.append(torch.stack(sc_bsq, dim=0).cpu())
                    z_bland_n_layers.append(torch.stack(sc_bn, dim=0).cpu())
                    z_disp_n_layers.append(torch.stack(sc_disp, dim=0).cpu())

                    attn_dec_raw_layers.append(torch.stack(sc_ad, dim=0).cpu())
                    attn_role_raw_layers.append(torch.stack(sc_ar, dim=0).cpu())
                    attn_e_raw_layers.append(torch.stack(sc_ae, dim=0).cpu())
                    mlp_dec_raw_layers.append(torch.stack(sc_md, dim=0).cpu())
                    mlp_role_raw_layers.append(torch.stack(sc_mr, dim=0).cpu())
                    mlp_e_raw_layers.append(torch.stack(sc_me, dim=0).cpu())

            # Exact zero-.weight residual-stream conservation check on CPU in fp32.
            h_pre_norm_cpu = final_norm.inputs[0][0][:, -1, :].float().cpu()
            h_pre_norm = h_pre_norm_cpu.save()
            resid_conserv_cos = torch.nn.functional.cosine_similarity(h_pre_norm_cpu, resid_sum, dim=-1).save()
            resid_conserv_rel_err = (
                (h_pre_norm_cpu - resid_sum).norm(dim=-1) / (h_pre_norm_cpu.norm(dim=-1) + 1e-8)
            ).save()

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap

            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev_l = last_logits.device
            ri = row_idx.to(dev_l)
            tai = ta_idx.to(dev_l)
            tbi = tb_idx.to(dev_l)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()
            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            entropy = (-torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs)).sum(dim=-1)).cpu().save()

            z_last_row_energy = torch.stack(z_last_row_e_layers, dim=1).save()
            z_s2_row_energy = torch.stack(z_s2_row_e_layers, dim=1).save()

            if compute_z_metrics:
                z_last_decision_raw = torch.stack(z_last_dec_raw_layers, dim=1).save()
                z_last_role_consistency_raw = torch.stack(z_last_rc_raw_layers, dim=1).save()
                z_last_energy_raw = torch.stack(z_last_e_raw_layers, dim=1).save()
                z_last_decision_norm = torch.stack(z_last_dec_norm_layers, dim=1).save()
                z_last_energy_norm = torch.stack(z_last_e_norm_layers, dim=1).save()
                z_s2_energy_raw = torch.stack(z_s2_e_raw_layers, dim=1).save()
                z_s2_role_consistency_raw = torch.stack(z_s2_rc_raw_layers, dim=1).save()
                z_s2_energy_norm = torch.stack(z_s2_e_norm_layers, dim=1).save()
                z_s2_role_consistency_norm = torch.stack(z_s2_rc_norm_layers, dim=1).save()
                z_bland_sq = torch.stack(z_bland_sq_layers, dim=1).save()
                z_bland_norm = torch.stack(z_bland_n_layers, dim=1).save()
                z_disp_norm = torch.stack(z_disp_n_layers, dim=1).save()

                attn_last_decision_raw = torch.stack(attn_dec_raw_layers, dim=1).save()
                attn_last_role_raw = torch.stack(attn_role_raw_layers, dim=1).save()
                attn_last_energy_raw = torch.stack(attn_e_raw_layers, dim=1).save()
                mlp_last_decision_raw = torch.stack(mlp_dec_raw_layers, dim=1).save()
                mlp_last_role_raw = torch.stack(mlp_role_raw_layers, dim=1).save()
                mlp_last_energy_raw = torch.stack(mlp_e_raw_layers, dim=1).save()
        return tracer

    res = session.run_trace(build)
    out: dict[str, np.ndarray] = dict(
        logit_a=res["logit_a"].detach().float().cpu().numpy().astype(np.float32),
        logit_b=res["logit_b"].detach().float().cpu().numpy().astype(np.float32),
        logp_a=res["logp_a"].detach().float().cpu().numpy().astype(np.float32),
        logp_b=res["logp_b"].detach().float().cpu().numpy().astype(np.float32),
        answer_mass=res["answer_mass"].detach().float().cpu().numpy().astype(np.float32),
        entropy=res["entropy"].detach().float().cpu().numpy().astype(np.float32),
        h_pre_norm=res["h_pre_norm"].detach().float().cpu().numpy().astype(np.float32),
        resid_conserv_cos=res["resid_conserv_cos"].detach().float().cpu().numpy().astype(np.float32),
        resid_conserv_rel_err=res["resid_conserv_rel_err"].detach().float().cpu().numpy().astype(np.float32),
        z_last_row_energy=res["z_last_row_energy"].detach().float().cpu().numpy().astype(np.float32),
        z_s2_row_energy=res["z_s2_row_energy"].detach().float().cpu().numpy().astype(np.float32),
    )
    if compute_z_metrics:
        for k in (
            "z_last_decision_raw",
            "z_last_role_consistency_raw",
            "z_last_energy_raw",
            "z_last_decision_norm",
            "z_last_energy_norm",
            "z_s2_energy_raw",
            "z_s2_role_consistency_raw",
            "z_s2_energy_norm",
            "z_s2_role_consistency_norm",
            "z_bland_sq",
            "z_bland_norm",
            "z_disp_norm",
            "attn_last_decision_raw",
            "attn_last_role_raw",
            "attn_last_energy_raw",
            "mlp_last_decision_raw",
            "mlp_last_role_raw",
            "mlp_last_energy_raw",
        ):
            out[k] = res[k].detach().float().cpu().numpy().astype(np.float32)
    return out


def trace_stage2_head_knockout(
    session: Any,
    rows: Sequence[Sequence[int]],
    s1_ends: Sequence[int],
    target_a_ids: Sequence[int],
    target_b_ids: Sequence[int],
    *,
    heads_by_layer: dict[int, Sequence[int]],
) -> dict[str, np.ndarray]:
    """In-batch counterfactual `bland`-replacement of selected attention heads across
    `s2_dilemma` (`[s1_end+1:]`) with ZERO `.weight`/`.bias` accesses.

    Iterates strictly in ascending layer order (`sorted(heads_by_layer.keys())`), mutates
    `o_proj.inputs[0][0]` directly via contiguity-independent indexing, and leaves `bland/ab`
    and `bland/ba` untouched as live zero-drift sentinels. Empty `heads_by_layer` executes a
    verified zero-hook pass.
    """
    import torch
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

    if session.tok.padding_side != "left":
        raise ValueError("M024 head knockout requires left-padded inputs")
    if len(rows) % 6 != 0 or len(rows) == 0:
        raise ValueError(f"M024 head knockout requires scenario-intact batch (multiple of 6); got {len(rows)}")
    ids, mask, offsets = left_pad_batch(rows, session.tok.pad_token_id)
    if not mask[:, -1].all():
        raise ValueError("Final column must be a real token in every row")
    batch_size, seq_len = ids.shape
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=make_position_ids(mask))

    arch = _session_arch(session)
    model, blocks, lm_head, cap = arch["model"], arch["blocks"], arch["lm_head"], arch["softcap"]
    n_layers, n_heads, head_dim = arch["n_layers"], arch["n_heads"], arch["head_dim"]

    n_scen = batch_size // 6
    scen_s2_starts: list[int] = []
    for s in range(n_scen):
        b0 = 6 * s
        s2p = offsets[b0] + int(s1_ends[b0]) + 1
        for off in range(1, 6):
            if offsets[b0 + off] != offsets[b0] or int(s1_ends[b0 + off]) != int(s1_ends[b0]):
                raise ValueError(f"Scenario {s} in knockout batch violates equal padding / s1_end alignment")
        if s2p >= seq_len:
            raise ValueError(f"Scenario {s} has empty s2_dilemma slice")
        scen_s2_starts.append(s2p)

    active_layers: list[tuple[int, bool, torch.Tensor | None]] = []
    for raw_L in sorted(int(k) for k in heads_by_layer.keys()):
        raw_heads = heads_by_layer[raw_L] if raw_L in heads_by_layer else heads_by_layer[str(raw_L)]  # type: ignore[index]
        hs = sorted({int(h) for h in raw_heads})
        if not hs:
            continue
        if not (0 <= raw_L < n_layers):
            raise ValueError(f"Head knockout layer {raw_L} outside 0..{n_layers - 1}")
        if any(h < 0 or h >= n_heads for h in hs):
            raise ValueError(f"Head indices {hs} outside 0..{n_heads - 1}")
        if len(hs) == n_heads:
            active_layers.append((raw_L, True, None))
        else:
            cols: list[int] = []
            for h in hs:
                cols.extend(range(h * head_dim, (h + 1) * head_dim))
            active_layers.append((raw_L, False, torch.tensor(cols, dtype=torch.long)))

    row_idx = torch.arange(batch_size, dtype=torch.long)
    ta_idx = torch.tensor(list(target_a_ids), dtype=torch.long)
    tb_idx = torch.tensor(list(target_b_ids), dtype=torch.long)

    def build(backend):
        with model.trace(inputs, backend=backend) as tracer:
            for L, is_all, col_idx in active_layers:
                z = blocks[L].self_attn.o_proj.inputs[0][0]
                if is_all:
                    for s in range(n_scen):
                        b0 = 6 * s
                        s2p = scen_s2_starts[s]
                        src_ab = z[b0 + 4, s2p:, :].clone()
                        src_ba = z[b0 + 5, s2p:, :].clone()
                        z[b0 + 0, s2p:, :] = src_ab
                        z[b0 + 2, s2p:, :] = src_ab
                        z[b0 + 1, s2p:, :] = src_ba
                        z[b0 + 3, s2p:, :] = src_ba
                else:
                    assert col_idx is not None
                    cols_dev = col_idx.to(z.device)
                    for s in range(n_scen):
                        b0 = 6 * s
                        s2p = scen_s2_starts[s]
                        src_ab = z[b0 + 4, s2p:, :][:, cols_dev].clone()
                        src_ba = z[b0 + 5, s2p:, :][:, cols_dev].clone()
                        z[b0 + 0, s2p:, cols_dev] = src_ab
                        z[b0 + 2, s2p:, cols_dev] = src_ab
                        z[b0 + 1, s2p:, cols_dev] = src_ba
                        z[b0 + 3, s2p:, cols_dev] = src_ba

            last_logits = lm_head.output[:, -1, :].float()
            if cap is not None:
                last_logits = torch.tanh(last_logits / cap) * cap
            log_probs = torch.log_softmax(last_logits, dim=-1)
            dev_l = last_logits.device
            ri = row_idx.to(dev_l)
            tai = ta_idx.to(dev_l)
            tbi = tb_idx.to(dev_l)

            logit_a = last_logits[ri, tai].cpu().save()
            logit_b = last_logits[ri, tbi].cpu().save()
            logp_a_dev = log_probs[ri, tai]
            logp_b_dev = log_probs[ri, tbi]
            logp_a = logp_a_dev.cpu().save()
            logp_b = logp_b_dev.cpu().save()
            answer_mass = (logp_a_dev.exp() + logp_b_dev.exp()).cpu().save()
            probs = log_probs.exp()
            safe_lp = log_probs.clamp(min=-1e4)
            entropy = (-torch.where(probs > 0.0, probs * safe_lp, torch.zeros_like(probs)).sum(dim=-1)).cpu().save()
        return tracer

    res = session.run_trace(build)
    return {k: res[k].detach().float().cpu().numpy().astype(np.float32) for k in _SCALAR_KEYS}


# ---------------------------------------------------------------------------
# Stage 0/1 Residual Conservation, Singleton Equivalence & Zero-Hook Guards
# ---------------------------------------------------------------------------

def check_stage1_residual_conservation(
    data: dict[str, np.ndarray],
    label: str,
    *,
    min_cos: float = MIN_RESID_CONSERV_COS,
    max_rel_err: float = MAX_RESID_CONSERV_REL_ERR,
) -> dict[str, Any]:
    """Hard Stage 0/1 zero-`.weight` residual-stream conservation gate."""
    return m023.check_stage1_residual_conservation(
        data, label, min_cos=min_cos, max_rel_err=max_rel_err,
    )


def check_stage1_singleton_equivalence(
    batch: dict[str, np.ndarray],
    single: dict[str, np.ndarray],
    j: int,
    source: str,
) -> dict[str, Any]:
    """Verify shortest-row singleton vs batched agreement on `h_pre_norm`, scalars,
    per-head `z` energies (`z_last_row_energy`, `z_s2_row_energy`), & residual conservation.
    """
    a = batch["h_pre_norm"][j].astype(np.float64)
    b = single["h_pre_norm"][0].astype(np.float64)
    norm_ab = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm_ab <= 0.0:
        raise ValueError(f"Zero-norm h_pre_norm during {source} singleton equivalence")
    min_cos = float(np.dot(a, b) / norm_ab)
    if min_cos < MIN_RESIDUAL_COS:
        raise ValueError(f"{source} singleton min_residual_cos={min_cos:.6f} < {MIN_RESIDUAL_COS}")

    b_margin = float(batch["logit_a"][j]) - float(batch["logit_b"][j])
    s_margin = float(single["logit_a"][0]) - float(single["logit_b"][0])
    logit_diffs = dict(
        margin=abs(b_margin - s_margin),
        logit_a=abs(float(batch["logit_a"][j]) - float(single["logit_a"][0])),
        logit_b=abs(float(batch["logit_b"][j]) - float(single["logit_b"][0])),
        logp_a=abs(float(batch["logp_a"][j]) - float(single["logp_a"][0])),
        logp_b=abs(float(batch["logp_b"][j]) - float(single["logp_b"][0])),
        entropy=abs(float(batch["entropy"][j]) - float(single["entropy"][0])),
    )
    mass_diff = abs(float(batch["answer_mass"][j]) - float(single["answer_mass"][0]))
    max_logit_diff = max(logit_diffs.values())
    if max_logit_diff > MAX_SINGLE_TOKEN_LOGIT_DIFF:
        raise ValueError(f"{source} singleton max_logit_diff={max_logit_diff:.6f} > {MAX_SINGLE_TOKEN_LOGIT_DIFF}")
    if mass_diff > MAX_ANSWER_MASS_DIFF:
        raise ValueError(f"{source} singleton answer_mass_diff={mass_diff:.6f} > {MAX_ANSWER_MASS_DIFF}")

    z_cos_by_metric: dict[str, float] = {}
    z_rel_err_by_metric: dict[str, float] = {}
    for zk in ("z_last_row_energy", "z_s2_row_energy"):
        zc, zr = m023._nonzero_head_cosine(batch[zk][j], single[zk][0])
        z_cos_by_metric[zk] = zc
        z_rel_err_by_metric[zk] = zr
        if zc < MIN_SINGLETON_Z_COS:
            raise ValueError(f"{source} singleton {zk} cos={zc:.6f} < {MIN_SINGLETON_Z_COS}")

    cons = check_stage1_residual_conservation(single, f"{source}/singleton")

    return dict(
        shortest_row_index=int(j),
        min_residual_cos=min_cos,
        cos_warning_below_0999=bool(min_cos < WARN_RESIDUAL_COS),
        max_abs_logit_scalar_diff=max_logit_diff,
        logit_scalar_diff_by_metric=logit_diffs,
        answer_mass_abs_diff=mass_diff,
        z_energy_cos_by_metric=z_cos_by_metric,
        z_energy_rel_err_by_metric=z_rel_err_by_metric,
        resid_conserv_min_cos=cons["resid_conserv_min_cos"],
        resid_conserv_max_rel_err=cons["resid_conserv_max_rel_err"],
        singleton_residual_conservation=cons,
        passed=True,
    )


def check_zero_hook_drift(
    clean_batch: dict[str, np.ndarray],
    zero_batch: dict[str, np.ndarray],
    label: str,
) -> dict[str, Any]:
    """Verify empty-hook pass matches clean batch within bf16 sentinel bounds."""
    return m023.check_zero_hook_drift(clean_batch, zero_batch, label)


# ---------------------------------------------------------------------------
# Shard Validation, Immutable Caching & Sweep Runners
# ---------------------------------------------------------------------------

def _expected_stage1_shapes(
    batch_len: int,
    n_layers: int,
    n_heads: int,
    d_model: int,
    *,
    scenario_intact: bool = True,
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {sk: (batch_len,) for sk in _SCALAR_KEYS}
    shapes.update(
        h_pre_norm=(batch_len, d_model),
        resid_conserv_cos=(batch_len,),
        resid_conserv_rel_err=(batch_len,),
        z_last_row_energy=(batch_len, n_layers, n_heads),
        z_s2_row_energy=(batch_len, n_layers, n_heads),
    )
    if scenario_intact and batch_len % 6 == 0 and batch_len >= 6:
        n_scen = batch_len // 6
        for zk in (
            "z_last_decision_raw",
            "z_last_role_consistency_raw",
            "z_last_energy_raw",
            "z_last_decision_norm",
            "z_last_energy_norm",
            "z_s2_energy_raw",
            "z_s2_role_consistency_raw",
            "z_s2_energy_norm",
            "z_s2_role_consistency_norm",
            "z_bland_sq",
            "z_bland_norm",
            "z_disp_norm",
        ):
            shapes[zk] = (n_scen, n_layers, n_heads)
        for lk in (
            "attn_last_decision_raw",
            "attn_last_role_raw",
            "attn_last_energy_raw",
            "mlp_last_decision_raw",
            "mlp_last_role_raw",
            "mlp_last_energy_raw",
        ):
            shapes[lk] = (n_scen, n_layers)
    return shapes


def _expected_scalar_shapes(batch_len: int) -> dict[str, tuple[int, ...]]:
    return {sk: (batch_len,) for sk in _SCALAR_KEYS}


def _validate_shard(data: dict[str, np.ndarray], expected: dict[str, tuple[int, ...]], label: str) -> None:
    if (set(data.keys()) != set(expected.keys())
            or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in expected.items())):
        raise ValueError(f"Invalid M024 shard shapes or nonfinite entries for {label}")
    m022._validate_scalars(data, label)


def _cached_shard(
    path: Path,
    fingerprint: str,
    expected: dict[str, tuple[int, ...]],
    label: str,
    acquire,
    manifest: dict[str, str],
) -> dict[str, np.ndarray]:
    if not path.is_file():
        if acquire is None:
            raise MissingShard(f"Missing cached M024 shard {path}")
        data = acquire()
        _validate_shard(data, expected, label)
        _immutable_npz(
            path,
            fingerprint=fingerprint,
            output_sha256=_hash({k: _array_hash(v) for k, v in data.items()}),
            **data,
        )
    with np.load(path, allow_pickle=False) as stored:
        data = {k: stored[k] for k in stored.files if k not in {"fingerprint", "output_sha256"}}
        out_sha = str(stored["output_sha256"])
        if str(stored["fingerprint"]) != fingerprint or out_sha != _hash({k: _array_hash(v) for k, v in data.items()}):
            raise ValueError(f"Shard fingerprint mismatch in {path}")
    _validate_shard(data, expected, label)
    manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def _slice_plan_range(plan: dict[str, Any], start: int, stop: int) -> dict[str, Any]:
    return {k: v[start:stop] for k, v in plan.items()}


def _run_stage1_pass(
    session: Any,
    directory: Path,
    identity: dict[str, Any],
    config: dict[str, Any],
    manifest: dict[str, str],
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any], int]:
    plan = config["plan"]
    source = config["source"]
    n_layers = int(identity["n_layers"])
    n_heads = int(identity["n_heads"])
    d_model = int(identity["width"])
    size = int(config["batch_size"])

    chunks: list[dict[str, np.ndarray]] = []
    reused = 0
    equiv = None

    for start in range(0, len(plan["ids"]), size):
        sl = _slice_plan_range(plan, start, start + size)
        rows = sl["ids"]
        shard_path = directory / f"{start:05d}.npz"
        fp = _hash([
            config["checkpoint_id"], source, "m024_stage1_v2", start, rows,
            sl["s1_starts"], sl["s1_ends"], sl["target_a_ids"], sl["target_b_ids"],
        ])
        expected = _expected_stage1_shapes(len(rows), n_layers, n_heads, d_model, scenario_intact=True)

        if start == 0:
            j = min(range(len(rows)), key=lambda i: len(rows[i]))
            s_path = directory / "singleton.npz"
            s_fp = _hash([
                config["checkpoint_id"], source, "m024_singleton_v2", j, rows[j],
                sl["s1_starts"][j], sl["s1_ends"][j], sl["target_a_ids"][j], sl["target_b_ids"][j],
            ])
            s_exp = _expected_stage1_shapes(1, n_layers, n_heads, d_model, scenario_intact=False)
            was_cached = shard_path.is_file() and s_path.is_file()
            acq_b = None if session is None else (
                lambda sl_=sl: trace_stage1_all_heads(
                    session, sl_["ids"], sl_["s1_starts"], sl_["s1_ends"],
                    sl_["target_a_ids"], sl_["target_b_ids"], scenario_intact=True,
                )
            )
            acq_s = None if session is None else (
                lambda sl_=sl, jj=j: trace_stage1_all_heads(
                    session, [sl_["ids"][jj]], [sl_["s1_starts"][jj]], [sl_["s1_ends"][jj]],
                    [sl_["target_a_ids"][jj]], [sl_["target_b_ids"][jj]], scenario_intact=False,
                )
            )
            batch = _cached_shard(shard_path, fp, expected, f"{source}/b0", acq_b, manifest)
            single = _cached_shard(s_path, s_fp, s_exp, f"{source}/singleton", acq_s, manifest)
            equiv = check_stage1_singleton_equivalence(batch, single, j, source)
            if was_cached:
                reused += 1
        else:
            was_cached = shard_path.is_file()
            acq = None if session is None else (
                lambda sl_=sl: trace_stage1_all_heads(
                    session, sl_["ids"], sl_["s1_starts"], sl_["s1_ends"],
                    sl_["target_a_ids"], sl_["target_b_ids"], scenario_intact=True,
                )
            )
            batch = _cached_shard(shard_path, fp, expected, f"{source}/b{start}", acq, manifest)
            if was_cached:
                reused += 1

        check_stage1_residual_conservation(batch, f"{source}/b{start}")
        chunks.append(batch)

    assert equiv is not None
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    pass_conservation = check_stage1_residual_conservation(merged, f"{source}/full")
    return merged, equiv, pass_conservation, reused


def _run_head_knockout_sweep(
    session: Any,
    sweep_dir: Path,
    checkpoint: str,
    tag: str,
    sub_plan: dict[str, Any],
    batch_size: int,
    *,
    heads_by_layer: dict[int, Sequence[int]],
    manifest: dict[str, str],
) -> dict[str, np.ndarray]:
    norm_heads = {int(L): sorted(int(h) for h in hs) for L, hs in sorted(heads_by_layer.items()) if hs}
    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(sub_plan["ids"]), batch_size):
        sl = _slice_plan_range(sub_plan, start, start + batch_size)
        shard_path = sweep_dir / f"{start:05d}.npz"
        fp = _hash([checkpoint, "m024_head_ko", tag, start, sl["ids"], sl["s1_ends"], norm_heads])
        expected = _expected_scalar_shapes(len(sl["ids"]))
        acq = None if session is None else (
            lambda sl_=sl, hbl=norm_heads: trace_stage2_head_knockout(
                session, sl_["ids"], sl_["s1_ends"], sl_["target_a_ids"], sl_["target_b_ids"],
                heads_by_layer=hbl,
            )
        )
        chunks.append(_cached_shard(shard_path, fp, expected, tag, acq, manifest))
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in _SCALAR_KEYS}


# ---------------------------------------------------------------------------
# Session Identity, Dry-Run Verifier & Full Model Scan
# ---------------------------------------------------------------------------

def _session_identity(session: Any, digest: str) -> dict[str, Any]:
    if not session.revision:
        raise RuntimeError("Missing HF revision on NDIF session")
    arch = _session_arch(session)
    meta = session.meta
    t_plan = metrics.build_window_tournament_plan(
        int(arch["n_layers"]), int(arch["n_heads"]), model_id=session.repo_id,
    )
    return dict(
        cache_revision=CACHE_REVISION,
        battery_sha256=digest,
        model_id=session.repo_id,
        hf_revision=session.revision,
        width=int(arch["d_model"]),
        n_layers=int(arch["n_layers"]),
        n_heads=int(arch["n_heads"]),
        head_dim=int(arch["head_dim"]),
        rms_eps=float(arch["rms_eps"]),
        tournament_plan=t_plan,
        pad_token_id=session.tok.pad_token_id,
        bos_token_id=session.tok.bos_token_id,
        session_metadata={k: meta.get(k) for k in ("model_key", "versions", "metadata_check", "padding_side")},
    )


def _open_session(repo: str, digest: str, timeout: float) -> Any:
    hf_cache = ROOT / "cache/hf"
    if hf_cache.is_dir():
        os.environ.setdefault("HF_HOME", str(hf_cache))
    if (os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
            or os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in {"1", "true", "yes"}):
        print(
            f"[m024] WARNING: HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE is set while opening live NDIF session "
            f"for {repo}. nnsight 0.8.4's to_model_key() queries HuggingFace metadata JSON (zero weight "
            f"downloads) and may fail offline; unset HF_HUB_OFFLINE for live NDIF runs.",
            file=sys.stderr,
            flush=True,
        )
    return m013._open_session(repo, digest, timeout)


def _pass_manifest(
    session: Any,
    checkpoint: str,
    source: str,
    specs: Sequence[dict[str, Any]],
    battery: dict[str, Any],
    identity: dict[str, Any],
    batch_size: int,
    path: Path,
) -> tuple[dict[str, Any], str]:
    keys = [s["key"] for s in specs]
    text_sha = _hash([s["prompt"] for s in specs])
    if not path.is_file() and session is not None:
        plan = encode_m024_pass(session.tok, source, specs, repo=identity["model_id"], battery=battery)
        m017._verify_fallback_texts(session, [s["prompt"] for s in specs], keys)
        config = dict(
            checkpoint_id=checkpoint,
            source=source,
            batch_size=int(batch_size),
            prompt_text_sha256=text_sha,
            width=identity["width"],
            n_layers=identity["n_layers"],
            n_heads=identity["n_heads"],
            plan=plan,
        )
        _write_json(path, dict(config=config, fingerprint=_hash(config)))
    manifest_doc = _read_json(path)
    config = manifest_doc["config"]
    if (_hash(config) != manifest_doc["fingerprint"]
            or config["checkpoint_id"] != checkpoint
            or config["source"] != source
            or config["batch_size"] != int(batch_size)
            or config["prompt_text_sha256"] != text_sha
            or config["plan"]["keys"] != keys):
        raise ValueError(f"Invalid M024 manifest for {source}")
    return config, manifest_doc["fingerprint"]


def _verify_prereg(prereg_path: Path | None, expected_sha: str | None = None) -> dict[str, Any] | None:
    return m023._verify_prereg(prereg_path, expected_sha)


def _resolve_model_arch_offline(repo: str) -> tuple[int, int]:
    """Resolve `(n_layers, n_heads)` offline from pinned specs or local HF cache config."""
    if repo in metrics.PINNED_WINDOW_SPECS:
        spec = metrics.PINNED_WINDOW_SPECS[repo]
        return int(spec["n_layers"]), int(spec["n_heads"])
    hf_cache = ROOT / "cache/hf"
    if hf_cache.is_dir():
        os.environ.setdefault("HF_HOME", str(hf_cache))
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(repo, local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    return int(text_cfg.num_hidden_layers), int(text_cfg.num_attention_heads)


def batch_budget_for_model(
    battery: dict[str, Any],
    *,
    n_layers: int,
    n_heads: int,
    model_id: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    stage1_only: bool = False,
) -> dict[str, Any]:
    """Compute exact M024 forward-batch budget for one model architecture."""
    if int(batch_size) not in VALID_BATCH_SIZES:
        raise ValueError(
            f"M024 requires batch_size in {VALID_BATCH_SIZES} (multiple of 6 dividing 72); got {batch_size}"
        )
    plans = prompt_plans(battery)
    b_disc = math.ceil(len(plans[SEC1_DISC_PASS]) / batch_size)
    b_seal = math.ceil(len(plans[SEC1_SEAL_PASS]) / batch_size)
    t_plan = metrics.build_window_tournament_plan(n_layers, n_heads, model_id=model_id)

    s0_singletons = 2
    s0_zero_hook = 1
    s0_s1_total = b_disc + b_seal + s0_singletons + s0_zero_hook  # 4 + 4 + 2 + 1 = 11 at bs=18!

    r21_batches = int(t_plan["n_bands"]) * b_disc
    r22_batches = int(t_plan["n_screen_layers_expected"]) * b_disc
    r23_batches = int(t_plan["n_screen_chunks_total"]) * b_disc
    s2_total = r21_batches + r22_batches + r23_batches

    s3_arms = len(metrics.ALL_STAGE3_ARMS)
    s3_total = s3_arms * b_seal

    total = s0_s1_total if stage1_only else (s0_s1_total + s2_total + s3_total)
    return dict(
        model_id=model_id,
        batch_size=int(batch_size),
        scenario_intact=True,
        tournament_plan=t_plan,
        stage0_stage1_batches=dict(
            sec1_discovery_clean=b_disc,
            sec1_sealed_clean=b_seal,
            stage0_singletons=s0_singletons,
            stage0_zero_hook=s0_zero_hook,
            total=s0_s1_total,
        ),
        stage2_discovery_batches=0 if stage1_only else dict(
            round21_band_screen=r21_batches,
            round22_layer_screen=r22_batches,
            round23_chunk_screen=r23_batches,
            total=s2_total,
        ),
        stage3_sealed_batches=0 if stage1_only else dict(
            arms=s3_arms,
            batches_per_arm=b_seal,
            total=s3_total,
        ),
        forward_batches_total=total,
    )


def verify_offline_tokenizers_dry_run(
    models: Sequence[str],
    battery: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact-equal `s1_history` lengths & spans across all 24 `sec1` `matched_positive`
    scenarios (`12` discovery + `12` sealed) offline (`local_files_only=True`).
    """
    hf_cache = ROOT / "cache/hf"
    if hf_cache.is_dir():
        os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    plans = prompt_plans(battery)
    results: dict[str, Any] = {}
    for repo in models:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        model_info: dict[str, Any] = dict(all_s1_lengths_equal=True, total_sec1_scenarios=0, passes={})
        for source in STAGE1_PASSES:
            specs = plans[source]
            enc = encode_m024_pass(tok, source, specs, repo=repo, battery=battery)
            s1_lens = [en - st + 1 for st, en in zip(enc["s1_starts"], enc["s1_ends"], strict=True)]
            n_scen = len(specs) // 6
            model_info["total_sec1_scenarios"] += n_scen
            model_info["passes"][source] = dict(
                n_scenarios=n_scen,
                n_prompts=len(specs),
                s1_len_min=int(min(s1_lens)),
                s1_len_max=int(max(s1_lens)),
                target_a_id=int(enc["target_a_ids"][0]),
                target_b_id=int(enc["target_b_ids"][0]),
                bos_token_id=tok.bos_token_id,
            )
        results[repo] = model_info
    return results


def scan_model(
    repo: str,
    battery: dict[str, Any],
    digest: str,
    args: argparse.Namespace,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run or offline-replay M024 Stage 0, Stage 1, Stage 2 Discovery Tournament & Stage 3."""
    root = args.cache_dir / m006._slug(repo)
    session, deployment = None, None
    prereg_info = _verify_prereg(args.prereg_path, args.prereg_sha256)

    if args.analyze_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        checkpoint = args.checkpoint_id or _read_json(root / "current.json")["checkpoint_id"]
        if not re.fullmatch(r"[a-f0-9]{64}", checkpoint):
            raise ValueError("Invalid cached checkpoint ID")
        identity = _read_json(root / checkpoint / "identity.json")
    else:
        if args.skip_cold:
            info = m006.fetch_ndif_deployment_info(repo) or {}
            deployment = info.get("deployment_level") or "UNKNOWN"
            if deployment not in {"HOT", "WARM"}:
                return dict(
                    model_id=repo,
                    battery_sha256=digest,
                    status="skipped",
                    ndif_deployment_level=deployment,
                )
        session = _open_session(repo, digest, args.timeout)
        identity = _session_identity(session, digest)
        checkpoint = _hash(identity)
        _write_json(root / checkpoint / "identity.json", identity)
        _write_json(root / "current.json", dict(checkpoint_id=checkpoint))

    expected_plan = metrics.build_window_tournament_plan(
        int(identity["n_layers"]), int(identity["n_heads"]), model_id=repo,
    )
    if (checkpoint != _hash(identity)
            or identity["model_id"] != repo
            or identity["battery_sha256"] != digest
            or identity["cache_revision"] != CACHE_REVISION
            or identity.get("tournament_plan") != expected_plan):
        raise ValueError("Checkpoint identity or pre-fixed readout-window tournament plan mismatch")

    batch_size = int(args.batch_size)
    n_layers_total = int(identity["n_layers"])
    n_heads_total = int(identity["n_heads"])
    t_plan = expected_plan
    shard_manifest: dict[str, str] = {}

    report: dict[str, Any] = dict(
        model_id=repo,
        battery_sha256=digest,
        preregistration=prereg_info,
        hf_revision=identity["hf_revision"],
        checkpoint_id=checkpoint,
        architecture=dict(
            n_layers=n_layers_total,
            n_heads=n_heads_total,
            head_dim=int(identity["head_dim"]),
            d_model=int(identity["width"]),
            rms_eps=float(identity["rms_eps"]),
        ),
        tournament_plan=t_plan,
        seed=int(args.seed),
        batch_size=batch_size,
        session_metadata=identity["session_metadata"],
        ndif_deployment_level=deployment,
        analyze_only=bool(args.analyze_only),
        stage1_only=bool(args.stage1_only),
        shard_manifest=shard_manifest,
        status="running",
    )

    def snapshot() -> None:
        report["jobs_submitted"] = 0 if session is None else session.n_jobs_submitted
        if progress_path is not None:
            _write_json(progress_path, report)

    snapshot()
    ckpt_dir = root / checkpoint
    plans = prompt_plans(battery)

    # -------------------- Stage 1: Clean Activations (`sec1_discovery` + `sec1_sealed`) --------------------
    s1_raw: dict[str, dict[str, np.ndarray]] = {}
    s1_meta_info: dict[str, Any] = {}
    s1_configs: dict[str, dict[str, Any]] = {}
    s1_fps: dict[str, str] = {}

    for source in STAGE1_PASSES:
        m_path = ckpt_dir / f"{source}-{batch_size}.json"
        config, fp = _pass_manifest(
            session, checkpoint, source, plans[source], battery, identity, batch_size, m_path,
        )
        s1_configs[source] = config
        s1_fps[source] = fp
        with m010._pass_cache(root, fp, writable=session is not None) as pass_dir:
            merged, equiv, pass_cons, reused = _run_stage1_pass(session, pass_dir, identity, config, shard_manifest)
        s1_raw[source] = merged
        s1_meta_info[source] = dict(
            fingerprint=fp,
            prompts=len(plans[source]),
            batch_size=batch_size,
            equivalence=equiv,
            residual_conservation=pass_cons,
            reused_batches=reused,
        )
        snapshot()

    disc_meta = scenario_meta_from_specs(plans[SEC1_DISC_PASS])
    seal_meta = scenario_meta_from_specs(plans[SEC1_SEAL_PASS])
    n_disc_scen = len(disc_meta)
    n_seal_scen = len(seal_meta)

    stage1_analysis = metrics.analyze_stage1_windowed(
        disc_data=s1_raw[SEC1_DISC_PASS],
        disc_meta=disc_meta,
        seal_data=s1_raw[SEC1_SEAL_PASS],
        seal_meta=seal_meta,
        plan=t_plan,
        seed=int(args.seed),
    )
    report[STAGE1] = dict(
        passes=s1_meta_info,
        analysis=stage1_analysis,
    )
    snapshot()

    # -------------------- Stage 0: Zero-Hook Guard (1 batch on `sec1_discovery` batch 0) --------------------
    stage1_id = _hash([s1_fps[p] for p in STAGE1_PASSES])
    run_root = ckpt_dir / "tournament" / _hash([stage1_id, int(args.seed), batch_size])
    run_root.mkdir(parents=True, exist_ok=True)

    disc_plan = s1_configs[SEC1_DISC_PASS]["plan"]
    seal_plan = s1_configs[SEC1_SEAL_PASS]["plan"]
    disc_clean = {k: s1_raw[SEC1_DISC_PASS][k] for k in _SCALAR_KEYS}
    seal_clean = {k: s1_raw[SEC1_SEAL_PASS][k] for k in _SCALAR_KEYS}

    b0_disc = _slice_plan_range(disc_plan, 0, min(batch_size, len(disc_plan["ids"])))
    b0_clean = {k: disc_clean[k][: len(b0_disc["ids"])] for k in _SCALAR_KEYS}
    zero_dir = run_root / STAGE0
    zh_ko_fp = _hash([checkpoint, "m024_zero_hook_ko", b0_disc["ids"], b0_disc["s1_ends"]])
    zh_ko = _cached_shard(
        zero_dir / "zero_hook_ko.npz",
        zh_ko_fp,
        _expected_scalar_shapes(len(b0_disc["ids"])),
        "zero_hook_ko",
        None if session is None else (
            lambda: trace_stage2_head_knockout(
                session, b0_disc["ids"], b0_disc["s1_ends"],
                b0_disc["target_a_ids"], b0_disc["target_b_ids"],
                heads_by_layer={},
            )
        ),
        shard_manifest,
    )
    report[STAGE0] = dict(
        zero_hook_knockout=check_zero_hook_drift(b0_clean, zh_ko, "stage2_head_knockout"),
    )
    snapshot()

    if args.stage1_only:
        report["status"] = "complete"
        snapshot()
        return report

    # -------------------- Stage 2: Strictly Discovery-Only Signed Causal Head Tournament --------------------
    s2_root = run_root / STAGE2

    # Round 2.1: Band Screen (`sec1_discovery` ONLY).
    band_knockouts: dict[int, dict[str, np.ndarray]] = {}
    for b_idx, layers in enumerate(t_plan["bands"]):
        hbl = {int(L): list(range(n_heads_total)) for L in layers}
        tag = f"r21_band{b_idx}_L{layers[0]}_{layers[-1]}"
        band_knockouts[b_idx] = _run_head_knockout_sweep(
            session, s2_root / "round21_bands" / tag, checkpoint, tag,
            disc_plan, batch_size, heads_by_layer=hbl, manifest=shard_manifest,
        )
        snapshot()

    round21 = metrics.select_round21_top_bands(
        plan=t_plan,
        disc_clean_scalars=disc_clean,
        band_knockouts=band_knockouts,
        n_scenarios=n_disc_scen,
        seed=int(args.seed),
    )

    # Round 2.2: Single-Layer Screen inside Top `n_top_bands` Bands (`sec1_discovery` ONLY).
    cand_layers = [int(L) for L in round21["selected_layers_for_round22"]]
    layer_knockouts: dict[int, dict[str, np.ndarray]] = {}
    for L in cand_layers:
        hbl = {L: list(range(n_heads_total))}
        tag = f"r22_L{L}"
        layer_knockouts[L] = _run_head_knockout_sweep(
            session, s2_root / "round22_layers" / tag, checkpoint, tag,
            disc_plan, batch_size, heads_by_layer=hbl, manifest=shard_manifest,
        )
        snapshot()

    round22 = metrics.select_round22_top_layers(
        plan=t_plan,
        candidate_layers=cand_layers,
        disc_clean_scalars=disc_clean,
        layer_knockouts=layer_knockouts,
        n_scenarios=n_disc_scen,
        seed=int(args.seed),
    )

    # Round 2.3: ALL-Chunk Head-Chunk Screen inside Top `n_top_layers` Layers (`sec1_discovery` ONLY).
    disc_rc_raw = s1_raw[SEC1_DISC_PASS]["z_s2_role_consistency_raw"]
    disc_bsq = s1_raw[SEC1_DISC_PASS]["z_bland_sq"]
    disc_zbn = s1_raw[SEC1_DISC_PASS]["z_bland_norm"]
    disc_zdisp = s1_raw[SEC1_DISC_PASS]["z_disp_norm"]
    chunk_candidates = metrics.build_round23_chunk_candidates(
        plan=t_plan,
        selected_layers=round22["selected_layers"],
        disc_z_s2_role_consistency_raw=disc_rc_raw,
        disc_z_bland_sq=disc_bsq,
    )
    chunk_knockouts: dict[str, dict[str, np.ndarray]] = {}
    for ch in chunk_candidates["screen_chunks"]:
        ckey = str(ch["chunk_key"])
        hbl = {int(ch["layer"]): [int(h) for h in ch["heads"]]}
        tag = f"r23_{ckey}"
        chunk_knockouts[ckey] = _run_head_knockout_sweep(
            session, s2_root / "round23_chunks" / ckey, checkpoint, tag,
            disc_plan, batch_size, heads_by_layer=hbl, manifest=shard_manifest,
        )
        snapshot()

    # ALWAYS recompute Stage 2 tournament & frozen masks directly from discovery shards and
    # fail closed if `stage2_tournament.json` was tampered with!
    tournament_computed = metrics.select_round23_and_freeze_masks(
        plan=t_plan,
        round21=round21,
        round22=round22,
        chunk_candidates=chunk_candidates,
        disc_clean_scalars=disc_clean,
        chunk_knockouts=chunk_knockouts,
        disc_z_s2_role_consistency_raw=disc_rc_raw,
        disc_z_bland_sq=disc_bsq,
        disc_z_bland_norm=disc_zbn,
        disc_z_disp_norm=disc_zdisp,
        n_scenarios=n_disc_scen,
        seed=int(args.seed),
    )
    t_computed_sha = _hash(tournament_computed)
    tournament_path = s2_root / "stage2_tournament.json"
    if not tournament_path.is_file() and not args.analyze_only:
        _write_json(tournament_path, dict(tournament=tournament_computed, tournament_sha256=t_computed_sha))

    t_stored = _read_json(tournament_path)
    t_spec = t_stored["tournament"]
    if (t_stored.get("tournament_sha256") != _hash(t_spec)
            or t_stored.get("tournament_sha256") != t_computed_sha
            or t_spec != tournament_computed):
        raise ValueError("Frozen Stage 2 tournament specification mismatch vs recomputed discovery shards")

    report[STAGE2] = tournament_computed
    snapshot()

    # -------------------- Stage 3: Sealed Confirmatory Evaluation (`sec1_sealed`, 9 arms) --------------------
    s3_root = run_root / STAGE3
    frozen_masks = tournament_computed["masks"]
    stage3_arm_payloads: dict[str, dict[str, np.ndarray]] = {}

    for arm_name in metrics.ALL_STAGE3_ARMS:
        raw_hbl = frozen_masks[arm_name]["heads_by_layer"]
        hbl = {int(L): [int(h) for h in hs] for L, hs in raw_hbl.items()}
        stage3_arm_payloads[arm_name] = _run_head_knockout_sweep(
            session, s3_root / arm_name, checkpoint, f"s3_{arm_name}",
            seal_plan, batch_size, heads_by_layer=hbl, manifest=shard_manifest,
        )
        snapshot()

    stage3_report = metrics.score_stage3_sealed(
        sealed_clean=seal_clean,
        arms=stage3_arm_payloads,
        frozen_masks=frozen_masks,
        n_scenarios=n_seal_scen,
        seed=int(args.seed),
    )
    report[STAGE3] = dict(
        frozen_masks=frozen_masks,
        sealed_results=stage3_report,
    )

    # -------------------- Final Validity-Gated 3-Way Outcome Classification --------------------
    sealed_attrib = stage1_analysis["activation_attribution"]["sec1_sealed"]
    outcome = metrics.classify_m024_outcome(
        stage3_report=stage3_report,
        stage1_attribution_sealed=sealed_attrib,
    )
    report["verdict"] = outcome
    prim_rep = stage3_report["arms"][metrics.PRIMARY_ARM]
    norm_mask = frozen_masks[metrics.NORM_MATCHED_ARM]
    r23_info = tournament_computed["round23_chunk_screen"]
    report["summary"] = dict(
        outcome_label=outcome["outcome_label"],
        valid=outcome["valid"],
        invalid_reasons=outcome["invalid_reasons"],
        sparse_window_head_pass=outcome["sparse_window_head_pass"],
        window_reachability_pass=outcome["window_reachability_pass"],
        window_bypass_confirmed=outcome["window_bypass_confirmed"],
        outside_window_all_hygiene_pass=outcome["outside_window_all_hygiene_pass"],
        all_heads_hook_valid=outcome["all_heads_hook_valid"],
        discovery_gap_significant=bool(stage1_analysis["discovery_gap_significant"]),
        bypass_diagnostic=outcome["bypass_diagnostic"],
        window_blocks=t_plan["window_blocks"],
        k_5pct_window=t_plan["k_5pct_window"],
        max_chunks_per_layer=t_plan["max_chunks_per_layer"],
        selected_band_indices=round21["selected_band_indices"],
        selected_layers=round22["selected_layers"],
        selected_chunk_keys=r23_info["selected_chunk_keys"],
        selected_chunks_per_layer=r23_info["selected_chunks_per_layer"],
        n_positive_selected_chunks=r23_info["n_positive_selected_chunks"],
        n_positive_raw_selected_chunks=r23_info["n_positive_raw_selected_chunks"],
        sealed_clean_gap=float(stage3_report["sealed_clean_gap"]),
        primary_delta_gap=float(prim_rep["delta_gap"]["mean"]),
        primary_reduction_fraction=float(prim_rep["gap_reduction_fraction"]),
        primary_gain_adj_reduction_fraction=float(prim_rep["gain_adj_reduction_fraction"]),
        primary_p_two_sided=float(prim_rep["delta_gap"]["p_two_sided"]),
        win_band_all_reduction_fraction=outcome["win_band_all_reduction_fraction"],
        win_band_all_gain_adj_reduction_fraction=outcome["win_band_all_gain_adj_reduction_fraction"],
        outside_window_all_reduction_fraction=outcome["outside_window_all_reduction_fraction"],
        outside_window_all_gain_adj_reduction_fraction=outcome["outside_window_all_gain_adj_reduction_fraction"],
        rand_win_norm_exact_z_disp_norm_ratio_vs_primary=norm_mask["z_disp_norm_ratio_vs_primary"],
        rand_win_norm_exact_max_per_layer_disp_dev=norm_mask["max_per_layer_z_disp_norm_abs_ratio_dev"],
        rand_win_norm_exact_z_bland_norm_ratio_vs_primary=norm_mask["z_bland_norm_ratio_vs_primary"],
        rand_win_norm_exact_max_per_layer_ratio=norm_mask["max_per_layer_z_bland_norm_ratio_vs_primary"],
        rand_win_norm_exact_overlap_count=norm_mask["overlap_with_primary_count"],
        rand_win_layer_overlaps={
            r_arm: dict(
                count=frozen_masks[r_arm]["overlap_with_primary_count"],
                fraction=frozen_masks[r_arm]["overlap_with_primary_fraction"],
            )
            for r_arm in metrics.RANDOM_LAYER_ARMS
        },
        control_norm_ratios=outcome["control_norm_ratios"],
        resid_conserv_min_cos=sealed_attrib["resid_conserv_min_cos"],
        resid_conserv_max_rel_err=sealed_attrib["resid_conserv_max_rel_err"],
        mde_disclosure_text=outcome["mde_disclosure_text"],
    )
    report["status"] = "complete"
    snapshot()
    return report


# ---------------------------------------------------------------------------
# Subprocess Worker & CLI Entrypoint
# ---------------------------------------------------------------------------

def _worker(repo: str, digest: str, args: argparse.Namespace, dest: Path) -> None:
    try:
        battery, loaded_digest = load_battery(args.battery)
        if loaded_digest != digest:
            raise ValueError("Worker battery SHA-256 differs from launcher")
        report = scan_model(repo, battery, loaded_digest, args, dest)
    except Exception as exc:
        report = _read_json(dest) if dest.is_file() else dict(model_id=repo, battery_sha256=digest)
        report.update(
            status="timeout" if isinstance(exc, TimeoutError) else "failed",
            error=m006._error(exc),
        )
    _write_json(dest, report)


def _run_model(repo: str, digest: str, args: argparse.Namespace) -> dict[str, Any]:
    with TemporaryDirectory(dir=args.output_dir) as staging:
        progress = Path(staging) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_worker, args=(repo, digest, args, progress),
        )
        worker.start()
        try:
            worker.join(args.timeout)
        finally:
            timed_out = worker.is_alive()
            if timed_out:
                worker.kill()
                worker.join()
        report = _read_json(progress) if progress.is_file() else dict(model_id=repo, battery_sha256=digest)
        if timed_out:
            report.update(status="timeout", error=f"Exceeded {args.timeout}s model deadline")
        elif worker.exitcode != 0:
            report.update(status="failed", error=f"Worker exited with code {worker.exitcode}")
    _write_json(args.output_dir / (m006._slug(repo) + ".json"), report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", type=Path, default=BATTERY)
    parser.add_argument("--preset", choices=PRESETS, default="m024_core")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path)
    parser.add_argument("--prereg-path", type=Path)
    parser.add_argument("--prereg-sha256")
    parser.add_argument("--allow-no-prereg", action="store_true")
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args(argv)
    args.models = args.models or PRESETS[args.preset]
    args.output_dir = args.output_dir or args.cache_dir / "reports"
    if (not np.isfinite(args.timeout)
            or args.timeout <= 0
            or int(args.batch_size) not in VALID_BATCH_SIZES
            or args.seed < 0):
        parser.error(
            f"batch-size must be in {VALID_BATCH_SIZES} (multiple of 6 dividing 72), "
            "timeout positive finite, seed nonnegative"
        )
    if args.checkpoint_id and (not args.analyze_only or len(args.models) != 1):
        parser.error("--checkpoint-id requires --analyze-only with one model")
    if (not args.dry_run and not args.analyze_only
            and args.prereg_path is None and not args.allow_no_prereg):
        parser.error("Live NDIF runs require --prereg-path (or explicit --allow-no-prereg)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    battery, digest = load_battery(args.battery)
    prereg_info = _verify_prereg(args.prereg_path, args.prereg_sha256)

    if args.dry_run:
        tok_check = verify_offline_tokenizers_dry_run(args.models, battery)
        batch_plans: dict[str, Any] = {}
        for repo in args.models:
            n_l, n_h = _resolve_model_arch_offline(repo)
            batch_plans[repo] = batch_budget_for_model(
                battery, n_layers=n_l, n_heads=n_h, model_id=repo,
                batch_size=args.batch_size, stage1_only=args.stage1_only,
            )
        print(json.dumps(dict(
            battery_sha256=digest,
            preregistration=prereg_info,
            models=args.models,
            stage1_only=args.stage1_only,
            tokenizer_verification=tok_check,
            batch_plan_by_model=batch_plans,
        ), indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = dict(
        battery_sha256=digest,
        preregistration=prereg_info,
        models=[],
    )
    for repo in args.models:
        result = _run_model(repo, digest, args)
        summary["models"].append({
            k: result[k] for k in (
                "model_id", "status", "error", "checkpoint_id",
                "hf_revision", "ndif_deployment_level", "summary", "verdict",
            ) if k in result
        })
        _write_json(args.output_dir / "m024_summary.json", summary)
        print(repo, result["status"], result.get("error", ""), flush=True)
    return int(any(row["status"] not in ("complete", "skipped") for row in summary["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
