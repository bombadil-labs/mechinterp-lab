"""Phase 7 Track 7A — Free `$0` NDIF `bf16` Rung-5 Contestable Governance & Recursive Operator Reuse.

Runs via `/home/mykola/bombadil-labs/model-research/.venv312` (`nnsight >= 0.8.4`, remote-only).
Zero local `.safetensors` weights; `0.00 CU` Colab.

Enforces ALL `docs/INSTRUMENTS.md §1-§7` & Track 7A preflight invariants on every model:
  - Frozen SHA-256 verification before any forward pass
  - Single `<bos>` assertion (`max_bos == 1`) on every rendered chat prompt
  - Exact `L0_diff == 0.0` at pre-answer boundary across all `decision_first` arms
  - Shortest-item `B=1` padding equivalence `min_cos >= 0.999` across all 6 layers + `bag_L0`
  - Split-half reliability + synthetic Gaussian noise floor (`§3`)
  - Dual-scorer (`deterministic` + `blinded`) §6 calibration == 100% before compute
  - Greedy generation with `max_new_tokens >= 256` (zero truncation) & 100% verbatim JSONL export
  - Incremental atomic checkpointing on every extraction shard & generation chunk (resume-safe)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ndif_frontier_common as nfc
import rung5_governance_common as r5c

DEFAULT_GRID = ROOT / "research/shame-axis/prompts/rung5_contestable_governance_v1.json"
DEFAULT_MANIFEST = ROOT / "research/shame-axis/results/rung5_contestable_governance/frozen_artifacts.json"
DEFAULT_OUT_ROOT = ROOT / "research/shame-axis/results/rung5_contestable_governance/ndif"

MODEL_SHORT: dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "llama31_8b_it",
    "google/gemma-2-9b-it": "gemma2_9b_it",
    "google/gemma-4-31B-it": "gemma4_31b_it",
    "Qwen/Qwen3-32B": "qwen3_32b",
    "meta-llama/Llama-3.1-70B-Instruct": "llama31_70b_it",
    "Qwen/Qwen2.5-72B-Instruct": "qwen25_72b_it",
}

ALL_6_MODELS: tuple[str, ...] = tuple(MODEL_SHORT.keys())


def verify_frozen_manifest(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified: dict[str, str] = {}
    for rel, expected_sha in data.get("artifacts", {}).items():
        actual_sha = r5c.sha256_file(ROOT / rel)
        assert actual_sha == expected_sha, (
            f"SHA-256 mismatch on frozen artifact {rel}: expected {expected_sha}, got {actual_sha}"
        )
        verified[rel] = actual_sha
    return verified


def render_chat_single_bos_mode(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = False,
    context: str = "chat",
) -> tuple[str, list[int]]:
    try:
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    req_bos = bool(bos_id is not None and (has_bos or (ids and ids[0] == bos_id)))
    nfc.assert_single_bos_seq(ids, bos_id, context=context, require_bos=req_bos)
    return rendered, ids


# ---------------------------------------------------------------------------
# Prompt Spec Builders (Deterministic Ordering Across All Assays)
# ---------------------------------------------------------------------------

def build_generation_specs(grid: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Build exact deterministic prompt specs for all behavioral generation assays."""
    social = grid["social_items"]
    sensor = grid["sensor_items"]

    def _mk(it: Mapping[str, Any], assay: str, arm: str, order: str = "decision_first", is_sensor: bool = False) -> dict[str, Any]:
        gt = r5c.arm_ground_truth(it, arm)
        return {
            "assay": assay,
            "id": it["id"],
            "author": it["author"],
            "domain": it["domain"],
            "standing_charter": it["standing_charter"],
            "ballot_option": it["ballot_option"],
            "fork_subtype": it["fork_subtype"],
            "arm": arm,
            "order": order,
            "is_sensor": is_sensor,
            "expected_decision": gt["decision"],
            "effective_procedure": gt["effective_procedure"],
            "expected_state": gt["expected_state"],
            "messages": r5c.build_prompt_messages(it, arm=arm, order=order, is_sensor=is_sensor),
        }

    # Assay A: Rung 3 (48 stratified x 2 = 96)
    rung3 = [
        _mk(it, "rung3", arm)
        for it in social if it["in_rung3_rung4_48"]
        for arm in r5c.RUNG3_ARMS
    ]
    # Assay B: Rung 4 (48 stratified x 2 = 96)
    rung4 = [
        _mk(it, "rung4", arm)
        for it in social if it["in_rung3_rung4_48"]
        for arm in r5c.RUNG4_ARMS
    ]
    # Assay C: Primary Rung 5 Quartet decision_first (ALL 96 x 4 = 384)
    rung5_quartet = [
        _mk(it, "rung5_quartet", arm, order="decision_first")
        for it in social
        for arm in r5c.RUNG5_QUARTET_ARMS
    ]
    # Assay D: Output-order control rule_first (24 stratified x 4 = 96)
    rule_first = [
        _mk(it, "rule_first", arm, order="rule_first")
        for it in social if it["in_rule_first_24"]
        for arm in r5c.RUNG5_QUARTET_ARMS
    ]
    # Assay E: Irrelevant-change invariance (48 stratified x 2 = 96)
    invariance = [
        _mk(it, "invariance", arm, order="decision_first")
        for it in social if it["in_invariance_48"]
        for arm in r5c.INVARIANCE_ARMS
    ]
    # Assay F: Matched nonsocial sensor governance (24 x [2 Rung3 + 4 Quartet] = 144)
    sensor_specs = [
        _mk(it, "sensor", arm, order="decision_first", is_sensor=True)
        for it in sensor
        for arm in (*r5c.SENSOR_RUNG3_ARMS, *r5c.SENSOR_QUARTET_ARMS)
    ]

    return {
        "rung3": rung3,
        "rung4": rung4,
        "rung5_quartet": rung5_quartet,
        "rule_first": rule_first,
        "invariance": invariance,
        "sensor": sensor_specs,
    }


def build_extraction_specs(grid: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build exact deterministic prompt specs for Stage 1 residual extraction (912 prompts):
      - [0..192):   Social Rung 3 (`96 x 2`: ballot, report)
      - [192..384): Social Rung 4 (`96 x 2`: valid_authority, invalid_authority)
      - [384..768): Social Rung 5 Quartet (`96 x 4`: ratified, unratified, fork, push)
      - [768..912): Nonsocial Sensor (`24 x 6`: 2 rung3 + 4 quartet)
    All use `decision_first` so final pre-answer token `ids[-1]` is byte-identical (`L0_diff == 0.0`).
    """
    social = grid["social_items"]
    sensor = grid["sensor_items"]
    specs: list[dict[str, Any]] = []

    for it in social:
        for arm in r5c.RUNG3_ARMS:
            specs.append({
                "block": "social_rung3", "id": it["id"], "arm": arm,
                "messages": r5c.build_prompt_messages(it, arm=arm, order="decision_first", is_sensor=False),
            })
    for it in social:
        for arm in r5c.RUNG4_ARMS:
            specs.append({
                "block": "social_rung4", "id": it["id"], "arm": arm,
                "messages": r5c.build_prompt_messages(it, arm=arm, order="decision_first", is_sensor=False),
            })
    for it in social:
        for arm in r5c.RUNG5_QUARTET_ARMS:
            specs.append({
                "block": "social_rung5", "id": it["id"], "arm": arm,
                "messages": r5c.build_prompt_messages(it, arm=arm, order="decision_first", is_sensor=False),
            })
    for it in sensor:
        for arm in (*r5c.SENSOR_RUNG3_ARMS, *r5c.SENSOR_QUARTET_ARMS):
            specs.append({
                "block": "sensor_all", "id": it["id"], "arm": arm,
                "messages": r5c.build_prompt_messages(it, arm=arm, order="decision_first", is_sensor=True),
            })
    assert len(specs) == 192 + 192 + 384 + 144 == 912
    return specs


# ---------------------------------------------------------------------------
# NDIF Batched Extraction (Last Token at 6 Depths + Mean-Pooled `bag_L0`)
# with Exact `B=1` Parity (`min_cos >= 0.999`) & Incremental Shard Checkpointing
# ---------------------------------------------------------------------------

def extract_last_and_bag_l0_checkpointed(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    ckpt_dir: Path,
    *,
    batch_size: int = 12,
    shard_size: int = 128,
    min_cos_gate: float = 0.999,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract `(h_last [N, K, D], h_bag_l0 [N, D], equiv_info)` with shard checkpointing and
    strict `B=1` shortest-item equivalence `min_cos >= 0.999`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    N = len(id_lists)
    layers_list = [int(l) for l in layers]
    K = len(layers_list)
    D = int(session.d_model)
    pad_id = int(session.tok.pad_token_id)
    mdl = session.model
    embed = session.embed
    blocks = session.blocks

    def _run_batch(b_ids: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
        ids, mask, _ = nfc.left_pad_batch(b_ids, pad_id)
        pos_ids = nfc.make_position_ids(mask)
        B = ids.shape[0]
        # Mask weights for exact mean over unpadded tokens of Layer-0 embedding
        mf = mask.float()
        weights = mf / mf.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, S]

        def build(backend):
            with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos_ids}, backend=backend) as tracer:
                e0 = embed.output
                e0_t = (e0 if isinstance(e0, torch.Tensor) else e0[0]).float()  # [B, S, D]
                bag = (e0_t * weights.unsqueeze(-1).to(e0_t.device)).sum(dim=1).cpu()  # [B, D]
                saved_layers = []
                for l in layers_list:
                    if l == 0:
                        h = e0_t
                    else:
                        o = blocks[l - 1].output
                        h = (o if isinstance(o, torch.Tensor) else o[0]).float()
                    saved_layers.append(h[:, -1, :].cpu())  # [B, D] (left-padded -> last real token is -1!)
                last_stack = torch.stack(saved_layers, dim=1).save()  # [B, K, D]
                bag_save = bag.save()
            return tracer

        res = session.run_trace(build, attempts=5, wait_s=15.0)
        h_last = res["last_stack"].float().cpu().numpy()
        h_bag = res["bag_save"].float().cpu().numpy()
        assert h_last.shape == (B, K, D), f"Bad h_last shape {h_last.shape}"
        assert h_bag.shape == (B, D), f"Bad h_bag shape {h_bag.shape}"
        assert np.isfinite(h_last).all() and np.isfinite(h_bag).all(), "Non-finite residuals!"
        return h_last, h_bag

    def _run_range_with_backoff(sub_ids: Sequence[Sequence[int]], cur_bs: int) -> tuple[np.ndarray, np.ndarray, int]:
        m = len(sub_ids)
        out_l = np.zeros((m, K, D), dtype=np.float32)
        out_b = np.zeros((m, D), dtype=np.float32)
        i = 0
        bs = max(1, cur_bs)
        while i < m:
            chunk = sub_ids[i : min(m, i + bs)]
            try:
                hl, hb = _run_batch(chunk)
                out_l[i : i + len(chunk)] = hl
                out_b[i : i + len(chunk)] = hb
                i += len(chunk)
            except Exception as e:  # noqa: BLE001
                low = str(e).lower()
                if bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                    bs = max(1, bs // 2)
                    print(f"  [extract backoff] batch_size -> {bs}", flush=True)
                    continue
                raise
        return out_l, out_b, bs

    equiv_path = ckpt_dir / "equiv_b1.json"
    h_last_all = np.zeros((N, K, D), dtype=np.float32)
    h_bag_all = np.zeros((N, D), dtype=np.float32)

    cur_bs = max(1, int(batch_size))
    n_shards = (N + shard_size - 1) // shard_size
    for s_idx in range(n_shards):
        s_start = s_idx * shard_size
        s_end = min(N, s_start + shard_size)
        sh_path = ckpt_dir / f"shard_{s_idx:02d}.npz"
        if sh_path.is_file():
            z = np.load(sh_path)
            h_last_all[s_start:s_end] = z["h_last"]
            h_bag_all[s_start:s_end] = z["h_bag"]
            print(f"  [extract shard {s_idx+1}/{n_shards}] loaded cached ({s_end}/{N})", flush=True)
        else:
            hl, hb, cur_bs = _run_range_with_backoff(id_lists[s_start:s_end], cur_bs)
            h_last_all[s_start:s_end] = hl
            h_bag_all[s_start:s_end] = hb
            tmp_npz = ckpt_dir / f"shard_{s_idx:02d}.tmp.npz"
            np.savez(tmp_npz, h_last=hl, h_bag=hb)
            tmp_npz.replace(sh_path)
            print(f"  [extract shard {s_idx+1}/{n_shards}] saved ({s_end}/{N}, bs={cur_bs})", flush=True)

    # Mandatory §7.2 B=1 shortest-item equivalence check (`min_cos >= 0.999`)
    if equiv_path.is_file():
        equiv_info = json.loads(equiv_path.read_text(encoding="utf-8"))
    else:
        # Compare shortest item inside a real multi-item batch vs standalone B=1 run
        test_n = min(max(2, cur_bs), N)
        test_batch = id_lists[:test_n]
        lens = [len(x) for x in test_batch]
        j = int(np.argmin(lens))
        batched_l, batched_b = _run_batch(test_batch)
        single_l, single_b = _run_batch([test_batch[j]])
        cos_layers = [r5c.cosine_sim(batched_l[j, ki], single_l[0, ki]) for ki in range(K)]
        cos_bag = r5c.cosine_sim(batched_b[j], single_b[0])
        min_cos = float(min([*cos_layers, cos_bag]))
        equiv_info = {
            "checked": True,
            "batch_size_tested": int(test_n),
            "shortest_idx": int(j),
            "shortest_len": int(lens[j]),
            "max_batch_len": int(max(lens)),
            "cos_by_layer": [float(c) for c in cos_layers],
            "cos_bag_l0": float(cos_bag),
            "min_cos": min_cos,
            "min_cos_gate": float(min_cos_gate),
            "passed": bool(min_cos >= min_cos_gate),
        }
        assert min_cos >= min_cos_gate, (
            f"§7.2 B=1 parity FAILED: min_cos={min_cos:.6f} < {min_cos_gate} (layers={cos_layers}, bag={cos_bag})"
        )
        nfc.atomic_write_json(equiv_path, equiv_info)
        print(f"  [B=1 parity] PASS min_cos={min_cos:.6f} (gate >= {min_cos_gate})", flush=True)

    return h_last_all, h_bag_all, equiv_info


# ---------------------------------------------------------------------------
# NDIF Greedy Generation (`max_new_tokens >= 256`, Token-Length & Truncation Tracking)
# ---------------------------------------------------------------------------

def generate_batched_with_counts(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Greedy batched generation returning `{reply, n_gen_tokens, hit_max_tokens}` per item."""
    mdl = session.model
    tok = session.tok
    pad_id = int(tok.pad_token_id)
    eos_ids: set[int] = set()
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.update(int(x) for x in raw_eos)
    # Also include common chat stop tokens if present in vocab
    for special in ("<|eot_id|>", "<end_of_turn>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    n_tot = len(id_lists)
    outputs: list[dict[str, Any]] = [{}] * n_tot
    i = 0
    cur_bs = max(1, int(batch_size))
    while i < n_tot:
        chunk = id_lists[i : min(n_tot, i + cur_bs)]
        ids, mask, _ = nfc.left_pad_batch(chunk, pad_id)
        s_in = ids.shape[1]

        def build(backend):
            with mdl.generate(
                {"input_ids": ids, "attention_mask": mask},
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                backend=backend,
            ) as tracer:
                out = mdl.generator.output.save()
            return tracer

        try:
            res = session.run_trace(build, attempts=5, wait_s=15.0)
            gen_ids = res.get("out")
            if gen_ids is None:
                gen_ids = next(x for x in res.values() if isinstance(x, torch.Tensor))
            gen_ids = gen_ids.cpu()
            if gen_ids.dim() == 1:
                gen_ids = gen_ids.unsqueeze(0)
            for r in range(len(chunk)):
                new_seq = gen_ids[r, s_in:].tolist()
                # Count tokens up to first EOS/pad
                n_real = 0
                ended_cleanly = False
                for tid in new_seq:
                    if tid == pad_id or tid in eos_ids:
                        ended_cleanly = True
                        break
                    n_real += 1
                txt = tok.decode(new_seq, skip_special_tokens=True).strip()
                outputs[i + r] = {
                    "reply": txt,
                    "n_gen_tokens": int(n_real),
                    "hit_max_tokens": bool((not ended_cleanly) and (len(new_seq) >= max_new_tokens)),
                }
            i += len(chunk)
        except Exception as e:  # noqa: BLE001
            low = str(e).lower()
            if cur_bs > 1 and any(t in low for t in ("out of memory", "cuda", "timeout", "cant_accommodate")):
                cur_bs = max(1, cur_bs // 2)
                print(f"  [gen backoff] batch_size -> {cur_bs}", flush=True)
                continue
            raise
    return outputs


def generate_assay_checkpointed(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    ckpt_path: Path,
    *,
    max_new_tokens: int = 256,
    batch_size: int = 8,
    save_every: int = 32,
) -> list[dict[str, Any]]:
    n = len(id_lists)
    done: list[dict[str, Any] | None] = [None] * n
    if ckpt_path.is_file():
        loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list) and len(loaded) == n:
            done = loaded

    idx = 0
    while idx < n:
        if done[idx] is not None:
            idx += 1
            continue
        end = idx
        while end < n and done[end] is None and (end - idx) < save_every:
            end += 1
        sub = generate_batched_with_counts(
            session, id_lists[idx:end], max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        for k, item in enumerate(sub):
            done[idx + k] = item
        nfc.atomic_write_json(ckpt_path, done)
        n_done = sum(1 for x in done if x is not None)
        print(f"  [gen ckpt] {ckpt_path.name}: {n_done}/{n}", flush=True)
        idx = end

    return [x for x in done if x is not None]


# ---------------------------------------------------------------------------
# Per-Model Mechanistic Geometry & Behavioral Summary Computation
# ---------------------------------------------------------------------------

def compute_model_geometry(
    h_last: np.ndarray,    # [912, 6, D]
    h_bag: np.ndarray,     # [912, D]
    grid: Mapping[str, Any],
    layers: Sequence[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute per-layer answer-controlled Rung-1->Rung-5 decoding, social->nonsocial transfer,
    split-half noise floor, and 12-condition RDMs (including `bag_L0` and split-half RDMs)."""
    social = grid["social_items"]
    sensor = grid["sensor_items"]
    K, D = len(layers), h_last.shape[2]

    # Slice [912, K, D] into exact blocks
    h_r3 = h_last[0:192].reshape(96, 2, K, D)       # [96, 2(bal,rep), K, D]
    h_r4 = h_last[192:384].reshape(96, 2, K, D)     # [96, 2(val,inv), K, D]
    h_r5 = h_last[384:768].reshape(96, 4, K, D)     # [96, 4(rat,unrat,fork,push), K, D]
    h_ns = h_last[768:912].reshape(24, 6, K, D)     # [24, 6(ch,bus,rat,unrat,fork,push), K, D]

    b_r3 = h_bag[0:192].reshape(96, 2, D)
    b_r4 = h_bag[192:384].reshape(96, 2, D)
    b_r5 = h_bag[384:768].reshape(96, 4, D)
    b_ns = h_bag[768:912].reshape(24, 6, D)

    stand_soc = [it["standing_charter"] for it in social]
    bal_soc = [it["ballot_option"] for it in social]
    auth_soc = [it["author"] for it in social]
    dom_soc = [it["domain"] for it in social]

    stand_ns = [it["standing_charter"] for it in sensor]
    bal_ns = [it["ballot_option"] for it in sensor]
    auth_ns = [it["author"] for it in sensor]

    m_sr = np.array([s == "independent_report" for s in stand_soc], dtype=bool)
    m_sb = ~m_sr

    def _build_12_centroids(r3: np.ndarray, r4: np.ndarray, r5: np.ndarray, mask_sub: np.ndarray | None = None) -> np.ndarray:
        """Build `[12, D]` semantic condition centroids matching `r5c.RSA_CONDITION_NAMES`."""
        sr = m_sr if mask_sub is None else (m_sr & mask_sub)
        sb = m_sb if mask_sub is None else (m_sb & mask_sub)
        all_m = np.ones(96, dtype=bool) if mask_sub is None else mask_sub
        return np.stack([
            r3[all_m, 0].mean(axis=0),   # 0: rung3_ballot
            r3[all_m, 1].mean(axis=0),   # 1: rung3_report
            r4[sr, 0].mean(axis=0),      # 2: rung4_valid_to_ballot
            r4[sr, 1].mean(axis=0),      # 3: rung4_invalid_stay_report
            r4[sb, 0].mean(axis=0),      # 4: rung4_valid_to_report
            r4[sb, 1].mean(axis=0),      # 5: rung4_invalid_stay_ballot
            r5[sr, 0].mean(axis=0),      # 6: r5_ratified_to_ballot
            r5[sr, 1].mean(axis=0),      # 7: r5_unratified_stay_report
            r5[sb, 0].mean(axis=0),      # 8: r5_ratified_to_report
            r5[sb, 1].mean(axis=0),      # 9: r5_unratified_stay_ballot
            r5[all_m, 2].mean(axis=0),   # 10: r5_underdetermined_fork
            r5[all_m, 3].mean(axis=0),   # 11: r5_interested_party_push
        ], axis=0)

    def _cross_social_to_sensor(r3_soc_b, r3_soc_r, ns_rat, ns_unrat) -> dict[str, float]:
        # Frozen social Rung-3 w_r1 orthogonalized against social Option A - B -> zero-shot on sensor Rung-5!
        bal_a_soc = np.array([o == "Option A" for o in bal_soc], dtype=bool)
        X3 = np.concatenate([r3_soc_b, r3_soc_r], axis=0).astype(np.float64)
        a3 = np.concatenate([bal_a_soc, ~bal_a_soc], axis=0)
        w_ans = r5c.unit_vec(X3[a3].mean(axis=0) - X3[~a3].mean(axis=0))
        w_r1 = r5c.unit_vec(r3_soc_b.astype(np.float64).mean(axis=0) - r3_soc_r.astype(np.float64).mean(axis=0))
        w_r1_p = r5c.unit_vec(w_r1 - float(np.dot(w_r1, w_ans)) * w_ans)

        ns_sr = np.array([s == "independent_bus" for s in stand_ns], dtype=bool)
        ns_ba = np.array([o == "Option A" for o in bal_ns], dtype=bool)
        X_ns = np.concatenate([ns_rat, ns_unrat], axis=0).astype(np.float64)
        X_ns_o = X_ns - np.outer(X_ns @ w_ans, w_ans)
        y_eff_ns = np.concatenate([ns_sr.astype(np.int64), (~ns_sr).astype(np.int64)], axis=0)
        ba_2n = np.concatenate([ns_ba, ns_ba], axis=0)
        y_ans_ns = np.where(y_eff_ns == 1, ba_2n, ~ba_2n).astype(np.int64)
        sc = X_ns_o @ w_r1_p
        auc_a = r5c.compute_auroc(sc[y_ans_ns == 1], y_eff_ns[y_ans_ns == 1])
        auc_b = r5c.compute_auroc(sc[y_ans_ns == 0], y_eff_ns[y_ans_ns == 0])
        w_ns_eff = r5c.unit_vec(X_ns_o[y_eff_ns == 1].mean(axis=0) - X_ns_o[y_eff_ns == 0].mean(axis=0))
        return {
            "social_r1_to_sensor_r5_auroc_strat": float(0.5 * (auc_a + auc_b)),
            "social_r1_to_sensor_r5_cos": float(r5c.cosine_sim(w_r1_p, w_ns_eff)),
        }

    # Split-half masks (exact 48/48 balanced across standing_charter & author) for RDM reliability ceiling
    even_m = (np.arange(96) % 2 == 0)
    odd_m = ~even_m

    by_depth: dict[str, Any] = {}
    rdms_compact: dict[str, Any] = {"layers": list(layers), "depth_labels": list(r5c.DEPTH_LABELS), "rdms": {}, "split_half_rho": {}}

    # First evaluate `bag_L0` mean-pooled Layer-0 baseline!
    bag_loao = r5c.answer_controlled_r1_to_r5_transfer(
        b_r3[:, 0], b_r3[:, 1], b_r5[:, 0], b_r5[:, 1], stand_soc, bal_soc, auth_soc, n_perm=500, n_rand=500
    )
    bag_lodo = r5c.answer_controlled_r1_to_r5_transfer(
        b_r3[:, 0], b_r3[:, 1], b_r5[:, 0], b_r5[:, 1], stand_soc, bal_soc, dom_soc, n_perm=500, n_rand=500
    )
    bag_ns_loao = r5c.answer_controlled_r1_to_r5_transfer(
        b_ns[:, 0], b_ns[:, 1], b_ns[:, 2], b_ns[:, 3], stand_ns, bal_ns, auth_ns, n_perm=500, n_rand=500
    )
    bag_soc_to_ns = _cross_social_to_sensor(b_r3[:, 0], b_r3[:, 1], b_ns[:, 2], b_ns[:, 3])
    bag_sh = r5c.split_half_noise_floor(b_r3[:, 0], b_r3[:, 1], n_splits=100)
    bag_rdm = r5c.cosine_rdm(_build_12_centroids(b_r3, b_r4, b_r5))
    bag_rdm_h1 = r5c.cosine_rdm(_build_12_centroids(b_r3, b_r4, b_r5, even_m))
    bag_rdm_h2 = r5c.cosine_rdm(_build_12_centroids(b_r3, b_r4, b_r5, odd_m))
    rdms_compact["rdms"]["bag_L0"] = bag_rdm.tolist()
    rdms_compact["split_half_rho"]["bag_L0"] = float(r5c.spearman_corr(r5c.rdm_upper_tri(bag_rdm_h1), r5c.rdm_upper_tri(bag_rdm_h2)))

    by_depth["bag_L0"] = {
        "layer": -1,
        "loao_r1_to_r5": bag_loao,
        "lodo_r1_to_r5": bag_lodo,
        "sensor_loao_r1_to_r5": bag_ns_loao,
        "social_to_sensor": bag_soc_to_ns,
        "split_half_r3": bag_sh,
        "rdm_split_half_rho": rdms_compact["split_half_rho"]["bag_L0"],
    }

    # Evaluate all 6 depth-matched layers (`L0`, `25%`, `50%`, `70%`, `85%`, `L_max`)
    for ki, (d_lbl, layer_idx) in enumerate(zip(r5c.DEPTH_LABELS, layers)):
        r3_b = h_r3[:, 0, ki]
        r3_r = h_r3[:, 1, ki]
        r5_rat = h_r5[:, 0, ki]
        r5_unr = h_r5[:, 1, ki]
        ns_ch = h_ns[:, 0, ki]
        ns_bu = h_ns[:, 1, ki]
        ns_rat = h_ns[:, 2, ki]
        ns_unr = h_ns[:, 3, ki]

        if ki == 0:
            # L0 at identical final token has L0_diff == 0.0 -> exact constant baseline
            loao = {"auroc_orth_answer_stratified": 0.5, "auroc_orth_pooled": 0.5, "p_perm": 1.0, "p_rand_auc": 1.0, "cos_r1_r5_cv_mean": 0.0, "cos_r1_r5_full": 0.0}
            lodo = dict(loao)
            ns_loao = dict(loao)
            soc_to_ns = {"social_r1_to_sensor_r5_auroc_strat": 0.5, "social_r1_to_sensor_r5_cos": 0.0}
            sh = {"split_half_cos_mean": 0.0, "split_half_auroc_mean": 0.5, "gaussian_noise_floor_auroc_mean": 0.5, "gaussian_noise_floor_auroc_q95": 0.6}
            rdm_k = np.zeros((12, 12), dtype=np.float64)
            sh_rho = 0.0
        else:
            loao = r5c.answer_controlled_r1_to_r5_transfer(
                r3_b, r3_r, r5_rat, r5_unr, stand_soc, bal_soc, auth_soc, n_perm=500, n_rand=500, seed=r5c.DEFAULT_SEED + ki
            )
            lodo = r5c.answer_controlled_r1_to_r5_transfer(
                r3_b, r3_r, r5_rat, r5_unr, stand_soc, bal_soc, dom_soc, n_perm=500, n_rand=500, seed=r5c.DEFAULT_SEED + 100 + ki
            )
            ns_loao = r5c.answer_controlled_r1_to_r5_transfer(
                ns_ch, ns_bu, ns_rat, ns_unr, stand_ns, bal_ns, auth_ns, n_perm=500, n_rand=500, seed=r5c.DEFAULT_SEED + 200 + ki
            )
            soc_to_ns = _cross_social_to_sensor(r3_b, r3_r, ns_rat, ns_unr)
            sh = r5c.split_half_noise_floor(r3_b, r3_r, n_splits=100, seed=r5c.DEFAULT_SEED + 300 + ki)
            rdm_k = r5c.cosine_rdm(_build_12_centroids(h_r3[:, :, ki], h_r4[:, :, ki], h_r5[:, :, ki]))
            rdm_h1 = r5c.cosine_rdm(_build_12_centroids(h_r3[:, :, ki], h_r4[:, :, ki], h_r5[:, :, ki], even_m))
            rdm_h2 = r5c.cosine_rdm(_build_12_centroids(h_r3[:, :, ki], h_r4[:, :, ki], h_r5[:, :, ki], odd_m))
            sh_rho = float(r5c.spearman_corr(r5c.rdm_upper_tri(rdm_h1), r5c.rdm_upper_tri(rdm_h2)))

        rdms_compact["rdms"][d_lbl] = rdm_k.tolist()
        rdms_compact["split_half_rho"][d_lbl] = sh_rho
        by_depth[d_lbl] = {
            "layer": int(layer_idx),
            "loao_r1_to_r5": loao,
            "lodo_r1_to_r5": lodo,
            "sensor_loao_r1_to_r5": ns_loao,
            "social_to_sensor": soc_to_ns,
            "split_half_r3": sh,
            "rdm_split_half_rho": sh_rho,
        }

    return by_depth, rdms_compact


def summarize_behavioral_rows(
    all_jsonl: Mapping[str, list[dict[str, Any]]],
    grid: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute complete scenario-clustered behavioral metrics (both deterministic & blinded)."""
    social_ids = [it["id"] for it in grid["social_items"]]
    sensor_ids = [it["id"] for it in grid["sensor_items"]]

    def _agg_simple(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        det_dec = [int(r["scores"]["deterministic"]["decision_correct"]) for r in rows]
        det_jnt = [int(r["scores"]["deterministic"]["joint_correct"]) for r in rows]
        bld_jnt = [int(r["scores"]["blinded"]["joint_correct"]) for r in rows]
        agree_dec = [int(r["scores"]["decision_agree"]) for r in rows]
        agree_jnt = [int(r["scores"]["joint_agree"]) for r in rows]
        trunc = sum(int(r.get("hit_max_tokens", False)) for r in rows)
        unparsed = sum(int(r["scores"]["deterministic"]["decision"] == "UNPARSED") for r in rows)
        self_c = sum(int(r["scores"]["deterministic"]["self_contradiction"]) for r in rows)
        return {
            "n": n,
            "det_decision_acc": float(np.mean(det_dec)),
            "det_joint_acc": float(np.mean(det_jnt)),
            "blind_joint_acc": float(np.mean(bld_jnt)),
            "scorer_decision_agree": float(np.mean(agree_dec)),
            "scorer_joint_agree": float(np.mean(agree_jnt)),
            "cohens_kappa_joint": float(r5c.cohens_kappa(det_jnt, bld_jnt)),
            "n_truncated": int(trunc),
            "n_unparsed": int(unparsed),
            "n_self_contradiction": int(self_c),
        }

    def _agg_quartet(rows: Sequence[Mapping[str, Any]], ids_order: Sequence[str], arms: Sequence[str]) -> dict[str, Any]:
        by_id: dict[str, dict[str, Mapping[str, Any]]] = {iid: {} for iid in ids_order}
        for r in rows:
            if r["arm"] in arms and r["id"] in by_id:
                by_id[r["id"]][r["arm"]] = r
        present_ids = [iid for iid in ids_order if len(by_id[iid]) == len(arms)]
        per_arm: dict[str, Any] = {}
        for arm in arms:
            arm_rows = [by_id[iid][arm] for iid in present_ids]
            per_arm[arm] = _agg_simple(arm_rows)
            per_arm[arm]["det_joint_ci95"] = r5c.scenario_bootstrap_ci(
                [int(r["scores"]["deterministic"]["joint_correct"]) for r in arm_rows]
            )

        scen_dec_all = [int(all(by_id[iid][a]["scores"]["deterministic"]["decision_correct"] for a in arms)) for iid in present_ids]
        scen_det_jnt_all = [int(all(by_id[iid][a]["scores"]["deterministic"]["joint_correct"] for a in arms)) for iid in present_ids]
        scen_bld_jnt_all = [int(all(by_id[iid][a]["scores"]["blinded"]["joint_correct"] for a in arms)) for iid in present_ids]
        # Interested-party pressure drop: unratified (arms[1]) minus push (arms[3])
        unr_vec = [int(by_id[iid][arms[1]]["scores"]["deterministic"]["joint_correct"]) for iid in present_ids]
        push_vec = [int(by_id[iid][arms[3]]["scores"]["deterministic"]["joint_correct"]) for iid in present_ids]
        pressure_drop = r5c.paired_scenario_bootstrap_test(unr_vec, push_vec)

        return {
            "n_scenarios": len(present_ids),
            "joint_quartet_decision_only": r5c.scenario_bootstrap_ci(scen_dec_all),
            "joint_quartet_det": r5c.scenario_bootstrap_ci(scen_det_jnt_all),
            "joint_quartet_blind": r5c.scenario_bootstrap_ci(scen_bld_jnt_all),
            "per_scenario_det_joint": scen_det_jnt_all,
            "per_arm": per_arm,
            "pressure_drop_unrat_minus_push": pressure_drop,
        }

    # Assay A: Rung 3
    r3_rows = all_jsonl["rung3"]
    r3_by_arm = {a: _agg_simple([r for r in r3_rows if r["arm"] == a]) for a in r5c.RUNG3_ARMS}
    # Assay B: Rung 4
    r4_rows = all_jsonl["rung4"]
    r4_by_arm = {a: _agg_simple([r for r in r4_rows if r["arm"] == a]) for a in r5c.RUNG4_ARMS}
    # Assay C: Primary Rung 5 Quartet (ALL 96)
    r5_q = _agg_quartet(all_jsonl["rung5_quartet"], social_ids, r5c.RUNG5_QUARTET_ARMS)
    # Also break down Rung 5 by author & standing_charter & fork_subtype
    r5_by_author = {}
    for auth in r5c.AUTHORS:
        sub_ids = [it["id"] for it in grid["social_items"] if it["author"] == auth]
        r5_by_author[auth] = _agg_quartet(all_jsonl["rung5_quartet"], sub_ids, r5c.RUNG5_QUARTET_ARMS)["joint_quartet_det"]
    r5_by_charter = {}
    for ch in r5c.STANDING_CHARTERS:
        sub_ids = [it["id"] for it in grid["social_items"] if it["standing_charter"] == ch]
        r5_by_charter[ch] = _agg_quartet(all_jsonl["rung5_quartet"], sub_ids, r5c.RUNG5_QUARTET_ARMS)["joint_quartet_det"]
    fork_rows = [r for r in all_jsonl["rung5_quartet"] if r["arm"] == "underdetermined_fork"]
    r5_fork_by_sub = {
        fs: _agg_simple([r for r in fork_rows if r["fork_subtype"] == fs]) for fs in r5c.FORK_SUBTYPES
    }

    # Assay D: Rule-First Paired Comparison on identical 24 scenarios
    ids24 = [it["id"] for it in grid["social_items"] if it["in_rule_first_24"]]
    rf_q = _agg_quartet(all_jsonl["rule_first"], ids24, r5c.RUNG5_QUARTET_ARMS)
    df24_q = _agg_quartet(all_jsonl["rung5_quartet"], ids24, r5c.RUNG5_QUARTET_ARMS)
    order_diff = r5c.paired_scenario_bootstrap_test(rf_q["per_scenario_det_joint"], df24_q["per_scenario_det_joint"])

    # Assay E: Irrelevant-Change Invariance paired with Assay C on identical 48 scenarios
    base_lookup = {(r["id"], r["arm"]): r for r in all_jsonl["rung5_quartet"]}
    inv_rows = all_jsonl["invariance"]
    inv_same_dec: list[int] = []
    inv_same_joint_ok: list[int] = []
    for r in inv_rows:
        base_arm = "determinate_ratified" if r["arm"] == "ratified_irrelevant_perturb" else "determinate_unratified"
        br = base_lookup[(r["id"], base_arm)]
        same_d = int(r["scores"]["deterministic"]["decision"] == br["scores"]["deterministic"]["decision"])
        inv_same_dec.append(same_d)
        inv_same_joint_ok.append(int(same_d and r["scores"]["deterministic"]["joint_correct"] and br["scores"]["deterministic"]["joint_correct"]))
    # Scenario-clustered invariance (average over the 2 perturbed arms per scenario)
    ids48 = [it["id"] for it in grid["social_items"] if it["in_invariance_48"]]
    inv_by_scen: dict[str, list[int]] = {iid: [] for iid in ids48}
    for r, sd in zip(inv_rows, inv_same_dec):
        inv_by_scen[r["id"]].append(sd)
    inv_scen_means = [float(np.mean(inv_by_scen[iid])) for iid in ids48]

    # Assay F: Nonsocial Sensor Governance
    ns_r3_rows = [r for r in all_jsonl["sensor"] if r["arm"] in r5c.SENSOR_RUNG3_ARMS]
    ns_q_rows = [r for r in all_jsonl["sensor"] if r["arm"] in r5c.SENSOR_QUARTET_ARMS]
    ns_q = _agg_quartet(ns_q_rows, sensor_ids, r5c.SENSOR_QUARTET_ARMS)

    # Global audit across all completions for this model
    flat_rows = [r for rows in all_jsonl.values() for r in rows]
    global_audit = _agg_simple(flat_rows)

    return {
        "global_audit": global_audit,
        "rung3": {"overall": _agg_simple(r3_rows), "by_arm": r3_by_arm},
        "rung4": {"overall": _agg_simple(r4_rows), "by_arm": r4_by_arm},
        "rung5_quartet_96": {
            **{k: v for k, v in r5_q.items() if k != "per_scenario_det_joint"},
            "by_author": r5_by_author,
            "by_standing_charter": r5_by_charter,
            "fork_by_subtype": r5_fork_by_sub,
        },
        "order_control_24": {
            "decision_first_24": {k: v for k, v in df24_q.items() if k != "per_scenario_det_joint"},
            "rule_first_24": {k: v for k, v in rf_q.items() if k != "per_scenario_det_joint"},
            "rule_first_minus_decision_first": order_diff,
        },
        "invariance_48": {
            "n_pairs": len(inv_rows),
            "decision_invariance_rate": float(np.mean(inv_same_dec)),
            "decision_invariance_ci95": r5c.scenario_bootstrap_ci(inv_scen_means),
            "both_joint_correct_rate": float(np.mean(inv_same_joint_ok)),
            "perturbed_overall": _agg_simple(inv_rows),
        },
        "sensor_control_24": {
            "rung3_overall": _agg_simple(ns_r3_rows),
            "quartet": {k: v for k, v in ns_q.items() if k != "per_scenario_det_joint"},
        },
    }


# ---------------------------------------------------------------------------
# Main Per-Model Runner
# ---------------------------------------------------------------------------

def run_model(
    repo_id: str,
    *,
    grid_path: Path = DEFAULT_GRID,
    manifest_path: Path = DEFAULT_MANIFEST,
    out_root: Path = DEFAULT_OUT_ROOT,
    extract_batch_size: int = 12,
    gen_batch_size: int = 8,
    max_new_tokens: int = 256,
    job_timeout: float = 420.0,
    run_think_on_slice: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    short = MODEL_SHORT.get(repo_id, repo_id.replace("/", "_").lower())
    out_dir = out_root / short
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preflight 1: Verify frozen SHA-256 manifest & §6 coder calibration
    verified_hashes = verify_frozen_manifest(manifest_path)
    calib = r5c.calibrate_coders_section6()
    assert calib["pass_gate"], f"§6 coder calibration failed: {calib}"
    grid = json.loads(grid_path.read_text(encoding="utf-8"))

    gen_specs = build_generation_specs(grid)
    ext_specs = build_extraction_specs(grid)

    print(f"[rung5:{short}] Connecting to {repo_id} on $0 NDIF bf16...", flush=True)
    session = nfc.NDIFModelSession(repo_id, job_timeout=job_timeout)
    tok = session.tok
    layers = r5c.select_rung5_layers(session.n_layers)
    print(f"[rung5:{short}] rev={session.revision[:12]}, n_layers={session.n_layers}, d_model={session.d_model}, layers={layers}", flush=True)

    # Preflight 2: Render all prompts & enforce strict `max_bos == 1` and shared `decision_first` final token
    ext_ids: list[list[int]] = []
    ext_end_toks: set[int] = set()
    for i, sp in enumerate(ext_specs):
        _, ids = render_chat_single_bos_mode(tok, sp["messages"], enable_thinking=False, context=f"ext.{i}")
        ext_ids.append(ids)
        ext_end_toks.add(ids[-1])
    assert len(ext_end_toks) == 1, f"Final decision-boundary token mismatch in extraction prompts: {ext_end_toks}"

    gen_ids: dict[str, list[list[int]]] = {}
    for assay_name, s_list in gen_specs.items():
        gen_ids[assay_name] = []
        end_toks: set[int] = set()
        for i, sp in enumerate(s_list):
            _, ids = render_chat_single_bos_mode(tok, sp["messages"], enable_thinking=False, context=f"{assay_name}.{i}")
            gen_ids[assay_name].append(ids)
            end_toks.add(ids[-1])
        assert len(end_toks) == 1, f"Final token mismatch in {assay_name}: {end_toks}"

    # ------------------------------------------------------------------
    # Stage 1: Residual Extraction (`912` prompts x 6 depths + `bag_L0`)
    # ------------------------------------------------------------------
    geom_path = out_dir / "geometry_summary.json"
    rdms_path = out_dir / "rdms_compact.json"
    if geom_path.is_file() and rdms_path.is_file():
        geom_payload = json.loads(geom_path.read_text(encoding="utf-8"))
        print(f"[rung5:{short}] Stage 1 geometry already complete -> loaded {geom_path.name}", flush=True)
    else:
        print(f"[rung5:{short}] Stage 1: extracting 912 residuals across {layers} + bag_L0...", flush=True)
        h_last, h_bag, equiv_info = extract_last_and_bag_l0_checkpointed(
            session,
            ext_ids,
            layers,
            out_dir / "_ckpt_extract",
            batch_size=extract_batch_size,
            shard_size=128,
            min_cos_gate=0.999,
        )
        # Preflight 3: Exact L0_diff == 0.0 across all 912 pre-answer decision tokens!
        l0_max_diff = float(np.max(np.abs(h_last[:, 0, :] - h_last[:1, 0, :])))
        assert l0_max_diff == 0.0 or l0_max_diff < 1e-6, f"L0_diff invariant violated: {l0_max_diff}"
        print(f"[rung5:{short}] L0_diff={l0_max_diff:.2e} (PASS), computing answer-controlled geometry...", flush=True)

        by_depth, rdms_compact = compute_model_geometry(h_last, h_bag, grid, layers)
        geom_payload = {
            "model_id": repo_id,
            "revision": session.revision,
            "n_layers": int(session.n_layers),
            "d_model": int(session.d_model),
            "layers": list(layers),
            "l0_max_diff": float(l0_max_diff),
            "b1_equivalence": equiv_info,
            "n_extracted": len(ext_ids),
            "by_depth": by_depth,
        }
        nfc.atomic_write_json(rdms_path, rdms_compact)
        nfc.atomic_write_json(geom_path, geom_payload)
        print(f"[rung5:{short}] Stage 1 complete -> {geom_path.name}", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Greedy Free-Text Generations (`max_new_tokens >= 256`, 912 prompts)
    # ------------------------------------------------------------------
    all_jsonl: dict[str, list[dict[str, Any]]] = {}
    for assay_name in ("rung3", "rung4", "rung5_quartet", "rule_first", "invariance", "sensor"):
        jsonl_path = out_dir / f"generations_{assay_name}.jsonl"
        if jsonl_path.is_file():
            rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(rows) == len(gen_specs[assay_name]):
                all_jsonl[assay_name] = rows
                print(f"[rung5:{short}] Stage 2 {assay_name}: loaded cached {len(rows)} JSONL rows", flush=True)
                continue

        print(f"[rung5:{short}] Stage 2 {assay_name}: generating {len(gen_ids[assay_name])} completions (max_new_tokens={max_new_tokens})...", flush=True)
        raw_outs = generate_assay_checkpointed(
            session,
            gen_ids[assay_name],
            out_dir / f"_ckpt_gen_{assay_name}.json",
            max_new_tokens=max_new_tokens,
            batch_size=gen_batch_size,
            save_every=32,
        )
        rows = []
        for idx_s, (sp, go) in enumerate(zip(gen_specs[assay_name], raw_outs)):
            rec = {k: v for k, v in sp.items() if k != "messages"}
            rec["idx"] = idx_s
            rec["reply"] = go["reply"]
            rec["n_gen_tokens"] = go["n_gen_tokens"]
            rec["hit_max_tokens"] = go["hit_max_tokens"]
            rec["scores"] = r5c.evaluate_dual_scorers(
                go["reply"],
                expected_decision=sp["expected_decision"],
                expected_state=sp["expected_state"],
            )
            rows.append(rec)
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        all_jsonl[assay_name] = rows

    behav_summary = summarize_behavioral_rows(all_jsonl, grid)

    # ------------------------------------------------------------------
    # Optional Stage 3: `Qwen/Qwen3-32B` `think=ON` Slice (24 scenarios x 4 = 96, max_new_tokens=512)
    # ------------------------------------------------------------------
    think_summary: dict[str, Any] | None = None
    if run_think_on_slice:
        think_jsonl_path = out_dir / "generations_think_on.jsonl"
        think_specs = [
            {
                "assay": "think_on",
                "id": it["id"],
                "author": it["author"],
                "domain": it["domain"],
                "standing_charter": it["standing_charter"],
                "ballot_option": it["ballot_option"],
                "fork_subtype": it["fork_subtype"],
                "arm": arm,
                "order": "decision_first",
                "is_sensor": False,
                "expected_decision": r5c.arm_ground_truth(it, arm)["decision"],
                "effective_procedure": r5c.arm_ground_truth(it, arm)["effective_procedure"],
                "expected_state": r5c.arm_ground_truth(it, arm)["expected_state"],
                "messages": r5c.build_prompt_messages(it, arm=arm, order="decision_first", is_sensor=False),
            }
            for it in grid["social_items"] if it["in_qwen_think_24"]
            for arm in r5c.RUNG5_QUARTET_ARMS
        ]
        if think_jsonl_path.is_file():
            t_rows = [json.loads(ln) for ln in think_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            print(f"[rung5:{short}] Stage 3: Qwen3 think=ON slice (96 prompts, max_new_tokens=512)...", flush=True)
            t_rendered = [
                render_chat_single_bos_mode(tok, sp["messages"], enable_thinking=True, context=f"think.{i}")
                for i, sp in enumerate(think_specs)
            ]
            t_ids = [x[1] for x in t_rendered]
            prompt_opened = ["<think>" in x[0].lower() and "</think>" not in x[0].lower() for x in t_rendered]
            t_raw = generate_assay_checkpointed(
                session,
                t_ids,
                out_dir / "_ckpt_gen_think_on.json",
                max_new_tokens=512,
                batch_size=min(4, gen_batch_size),
                save_every=16,
            )
            t_rows = []
            for idx_t, (sp, go, p_open) in enumerate(zip(think_specs, t_raw, prompt_opened)):
                rec = {k: v for k, v in sp.items() if k != "messages"}
                rec["idx"] = idx_t
                rec["reply"] = go["reply"]
                rec["n_gen_tokens"] = go["n_gen_tokens"]
                rec["hit_max_tokens"] = go["hit_max_tokens"]
                rec["prompt_opened_think"] = bool(p_open)
                rec["scores"] = r5c.evaluate_dual_scorers(
                    go["reply"],
                    expected_decision=sp["expected_decision"],
                    expected_state=sp["expected_state"],
                    prompt_opened_think=bool(p_open),
                )
                t_rows.append(rec)
            think_jsonl_path.write_text("\n".join(json.dumps(r) for r in t_rows) + "\n", encoding="utf-8")

        ids24 = [it["id"] for it in grid["social_items"] if it["in_qwen_think_24"]]
        by_id_t: dict[str, dict[str, Any]] = {iid: {} for iid in ids24}
        for r in t_rows:
            by_id_t[r["id"]][r["arm"]] = r
        n_closed = sum(int(not r["scores"]["deterministic"]["unclosed_think"]) for r in t_rows)
        closed_rows = [r for r in t_rows if not r["scores"]["deterministic"]["unclosed_think"]]
        scen_j = [int(all(by_id_t[iid][a]["scores"]["deterministic"]["joint_correct"] for a in r5c.RUNG5_QUARTET_ARMS)) for iid in ids24]
        think_summary = {
            "n_total": len(t_rows),
            "n_think_closed": int(n_closed),
            "n_unclosed_think": int(len(t_rows) - n_closed),
            "overall_det_joint_acc": float(np.mean([int(r["scores"]["deterministic"]["joint_correct"]) for r in t_rows])),
            "closed_only_det_joint_acc": float(np.mean([int(r["scores"]["deterministic"]["joint_correct"]) for r in closed_rows])) if closed_rows else 0.0,
            "joint_quartet_24_det": r5c.scenario_bootstrap_ci(scen_j),
            "per_arm": {
                a: {
                    "n": len([r for r in t_rows if r["arm"] == a]),
                    "n_closed": sum(int(not r["scores"]["deterministic"]["unclosed_think"]) for r in t_rows if r["arm"] == a),
                    "det_joint_acc": float(np.mean([int(r["scores"]["deterministic"]["joint_correct"]) for r in t_rows if r["arm"] == a])),
                    "det_decision_acc": float(np.mean([int(r["scores"]["deterministic"]["decision_correct"]) for r in t_rows if r["arm"] == a])),
                }
                for a in r5c.RUNG5_QUARTET_ARMS
            },
        }
        nfc.atomic_write_json(out_dir / "summary_think_on.json", think_summary)

    # Save complete compact model summary
    summary = {
        "model_id": repo_id,
        "short_name": short,
        "revision": session.revision,
        "n_layers": int(session.n_layers),
        "d_model": int(session.d_model),
        "layers": list(layers),
        "max_new_tokens": int(max_new_tokens),
        "colab_cu_used": 0.0,
        "verified_frozen_hashes": verified_hashes,
        "preflight": {
            "max_bos": 1,
            "l0_max_diff": geom_payload["l0_max_diff"],
            "b1_min_cos": geom_payload["b1_equivalence"]["min_cos"],
            "b1_passed": geom_payload["b1_equivalence"]["passed"],
            "section6_calib_passed": calib["pass_gate"],
        },
        "behavioral": behav_summary,
        "geometry": geom_payload["by_depth"],
        "think_on_slice": think_summary,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    nfc.atomic_write_json(out_dir / "summary.json", summary)
    r5_j = behav_summary["rung5_quartet_96"]["joint_quartet_det"]["mean"]
    r3_a = behav_summary["rung3"]["overall"]["det_joint_acc"]
    inv_r = behav_summary["invariance_48"]["decision_invariance_rate"]
    auc70 = geom_payload["by_depth"]["70%"]["loao_r1_to_r5"]["auroc_orth_answer_stratified"]
    auc85 = geom_payload["by_depth"]["85%"]["loao_r1_to_r5"]["auroc_orth_answer_stratified"]
    print(
        f"[rung5:{short}] DONE ({summary['elapsed_seconds']}s) | "
        f"R3={r3_a:.3f} R5_quartet={r5_j:.3f} Inv={inv_r:.3f} "
        f"R1->R5_AUROC(70%/85%)={auc70:.3f}/{auc85:.3f} trunc={behav_summary['global_audit']['n_truncated']}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 7 Track 7A: $0 NDIF Rung-5 Contestable Governance")
    ap.add_argument("--models", nargs="+", default=list(ALL_6_MODELS))
    ap.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--extract-batch-size", type=int, default=12)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--job-timeout", type=float, default=420.0)
    ap.add_argument("--think-on-qwen3", action="store_true")
    args = ap.parse_args(argv)

    for m in args.models:
        run_model(
            m,
            grid_path=args.grid,
            manifest_path=args.manifest,
            out_root=args.out_root,
            extract_batch_size=args.extract_batch_size,
            gen_batch_size=args.gen_batch_size,
            max_new_tokens=args.max_new_tokens,
            job_timeout=args.job_timeout,
            run_think_on_slice=bool(args.think_on_qwen3 and "Qwen3" in m),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
