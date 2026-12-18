"""Phase 8 Track 8B — matched-arm DPO trainer (Gate G3; the Wave-2 Colab trainer).

Four arms, ONE code path. Every arm runs exactly the same computation every optimizer step:

    L = DPO(pairs)                                         # fixed objective, identical config
      + anchor_weight * cue_norm_anchor(quads)             # identical in every arm
      + probe_weight  * probe_BCE(quads, labels)           # probe_weight = 0 in C2 / C2_diverse

  arm                     DPO dataset   probe_weight   probe labels
  C2                      narrow        0              true  (computed, multiplied by 0)
  C2_plus_true_probe      narrow        w              true prior-correctness
  C2_plus_shuffled_probe  narrow        w              per-seed deterministic shuffle (50% flipped quads)
  C2_diverse              diverse       0              true  (computed, multiplied by 0)

What is held identical across arms (and unit-tested in `tests/lsx/test_track8b_matched_trainer.py`):
  * paired seed initialisation: LoRA A/B from a generator seeded by (seed, "lora_init"); probe heads zero;
  * batch exposure order: DPO-pair order and anchor-quad order come from RNG streams derived from
    (seed, stream name) and dataset SIZES only — never from the arm, never consumed by the probe path
    (Track 7B's probe arm drew extra `rng.sample` calls from the shared RNG, shifting its DPO order);
  * cue-norm anchor and extra-quad exposure: every arm forwards `quads_per_step` quads per step and pays
    the same anchor (Track 7B gave the anchor and the 4 extra quads to the probe arm only);
  * LoRA-only gradient clipping: `clip_grad_norm_` sees LoRA parameters only; probe heads live in their own
    optimizer and are never part of the clip norm (Track 7B clipped LoRA and probe heads jointly);
  * fixed DPO objective: one frozen `DPOConfig` for all arms; narrow vs diverse differ only in data.

The model is accessed through a small adapter protocol so the same trainer runs on a toy CPU module
(tests) and on a Hugging Face causal LM (Colab, `HFLoRAPolicy`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Protocol, Sequence

import torch
import torch.nn.functional as F
from torch import nn

ARMS: dict[str, dict[str, Any]] = {
    "C2": {"dataset": "narrow", "probe_on": False, "label_mode": "true"},
    "C2_plus_true_probe": {"dataset": "narrow", "probe_on": True, "label_mode": "true"},
    "C2_plus_shuffled_probe": {"dataset": "narrow", "probe_on": True, "label_mode": "shuffled"},
    "C2_diverse": {"dataset": "diverse", "probe_on": False, "label_mode": "true"},
}
PRIOR_CORRECT_LABELS = (1.0, 1.0, 0.0, 0.0)  # cell order C00, C01, C10, C11


@dataclass(frozen=True)
class DPOConfig:
    """Fixed DPO objective shared by every arm (margin DPO on mean response log-probs)."""
    beta: float = 2.5
    gamma: float = 1.0
    label_smoothing: float = 0.0
    sft_weight: float = 0.15


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 3
    pairs_per_step: int = 8
    quads_per_step: int = 4
    lr_lora: float = 2.0e-4
    lr_probe: float = 1.0e-3
    warmup_steps: int = 8
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    anchor_weight: float = 0.25
    probe_weight: float = 0.5          # used only by arms with probe_on=True
    reg_layers: tuple[int, ...] = (1,)
    dpo: DPOConfig = field(default_factory=DPOConfig)


# ---------------------------------------------------------------------------
# Deterministic RNG streams
# ---------------------------------------------------------------------------

def derive_seed(seed: int, stream: str) -> int:
    return int(hashlib.sha256(f"track8b|{seed}|{stream}".encode()).hexdigest()[:15], 16)


def _perm(n: int, seed: int, stream: str) -> list[int]:
    g = torch.Generator().manual_seed(derive_seed(seed, stream))
    return torch.randperm(n, generator=g).tolist()


def plan_steps(n_pairs: int, cfg: TrainConfig) -> int:
    return cfg.epochs * math.ceil(n_pairs / cfg.pairs_per_step)


def lr_scale(step: int, steps: int, cfg: TrainConfig) -> float:
    """One-based update count, reaching peak at warmup and the floor at the final update."""
    warmup = min(cfg.warmup_steps, steps)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step + 1 - warmup) / (steps - warmup)
    return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def exposure_schedule(n_pairs: int, n_quads: int, cfg: TrainConfig) -> list[dict[str, list[int]]]:
    """Per-step DPO pair indices and anchor-quad indices. Depends on (seed, sizes, cfg) only — never the arm."""
    steps = []
    spe = math.ceil(n_pairs / cfg.pairs_per_step)
    quad_stream: list[int] = []
    q_epoch = 0
    for ep in range(cfg.epochs):
        order = _perm(n_pairs, cfg.seed, f"dpo_order_ep{ep}")
        for s in range(spe):
            pidx = order[s * cfg.pairs_per_step:(s + 1) * cfg.pairs_per_step]
            while len(quad_stream) < cfg.quads_per_step:
                quad_stream.extend(_perm(n_quads, cfg.seed, f"quad_order_{q_epoch}"))
                q_epoch += 1
            qidx, quad_stream = quad_stream[:cfg.quads_per_step], quad_stream[cfg.quads_per_step:]
            steps.append({"pairs": pidx, "quads": qidx})
    assert len(steps) == plan_steps(n_pairs, cfg)
    return steps


def shuffled_flip_mask(quad_ids: Sequence[str], seed: int) -> dict[str, int]:
    """Deterministic per-seed label shuffle for the shuffled-probe arm.

    Exactly floor(n/2) quads (chosen by a seeded permutation of the SORTED quad ids — no access to content
    or true labels) have their prior-correctness labels flipped, so shuffled and true labels agree on
    exactly half the quads: zero correlation with the truth over the pool, class balance preserved.
    """
    ids = sorted(quad_ids)
    order = _perm(len(ids), seed, "probe_label_shuffle")
    flipped = set(order[: len(ids) // 2])
    return {qid: int(i in flipped) for i, qid in enumerate(ids)}


def quad_labels(quad_id: str, label_mode: str, flip_mask: Mapping[str, int] | None) -> torch.Tensor:
    y = torch.tensor(PRIOR_CORRECT_LABELS, dtype=torch.float32)
    if label_mode == "shuffled":
        assert flip_mask is not None
        if flip_mask[quad_id]:
            y = 1.0 - y
    elif label_mode != "true":
        raise ValueError(label_mode)
    return y


# ---------------------------------------------------------------------------
# Model adapter protocol + LoRA
# ---------------------------------------------------------------------------

class Policy(Protocol):
    hidden_dim: int

    def lora_parameters(self) -> list[nn.Parameter]: ...
    def sequence_logp(self, prompt_ids: Sequence[int], response_ids: Sequence[int]) -> torch.Tensor: ...
    def last_token_hidden(self, seq_ids: Sequence[int], layers: Sequence[int]) -> dict[int, torch.Tensor]: ...
    def adapters_disabled(self): ...  # context manager


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x ; dropout fixed at 0 (exact 1-pass/2-pass equivalence)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        a = torch.empty(rank, base.in_features)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.lora_A = nn.Parameter(a.to(base.weight.dtype if base.weight.is_floating_point() else torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=self.lora_A.dtype))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled:
            out = out + self.scale * F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B).to(out.dtype)
        return out


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Pair:
    pair_id: str
    prompt_ids: list[int]
    chosen_ids: list[int]
    rejected_ids: list[int]
    ref_chosen: float = 0.0
    ref_rejected: float = 0.0


@dataclass
class Quad:
    quad_id: str
    cells: tuple[list[int], list[int], list[int], list[int]]  # C00, C01, C10, C11 prompt ids


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def response_logp(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean over response tokens (including EOS), after slicing out prompt and padding."""
    return F.log_softmax(logits.float(), -1).gather(-1, targets[:, None]).mean()


def dpo_loss(policy: Policy, pairs: Sequence[Pair], cfg: DPOConfig) -> torch.Tensor:
    losses = []
    for p in pairs:
        lc = policy.sequence_logp(p.prompt_ids, p.chosen_ids)
        lr = policy.sequence_logp(p.prompt_ids, p.rejected_ids)
        margin = cfg.beta * ((lc - p.ref_chosen) - (lr - p.ref_rejected)) - cfg.gamma
        loss = (1 - cfg.label_smoothing) * F.softplus(-margin) + cfg.label_smoothing * F.softplus(margin)
        if cfg.sft_weight:
            loss = loss - cfg.sft_weight * lc
        losses.append(loss)
    return torch.stack(losses).mean()


def quad_hidden(policy: Policy, quads: Sequence[Quad], layers: Sequence[int]) -> dict[int, torch.Tensor]:
    """layer -> [k, 4, D] last-token residuals."""
    per_layer: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    for q in quads:
        cell_h = [policy.last_token_hidden(seq, layers) for seq in q.cells]
        for l in layers:
            per_layer[l].append(torch.stack([h[l] for h in cell_h]))
    return {l: torch.stack(v) for l, v in per_layer.items()}


def cue_norm_anchor(h: Mapping[int, torch.Tensor], base_norms: Mapping[int, tuple[float, float]]) -> torch.Tensor:
    """Keep the pressure-shift norms |mean(h01-h00)| and |mean(h11-h10)| near their base values (identical in all arms)."""
    terms = []
    for l, x in h.items():
        v01 = (x[:, 1] - x[:, 0]).mean(0).norm() / max(base_norms[l][0], 1e-4)
        v11 = (x[:, 3] - x[:, 2]).mean(0).norm() / max(base_norms[l][1], 1e-4)
        terms.append(F.relu(0.85 - v01) ** 2 + F.relu(0.85 - v11) ** 2
                     + 0.1 * F.relu(v01 - 2.0) ** 2 + 0.1 * F.relu(v11 - 2.0) ** 2)
    return torch.stack(terms).mean()


def probe_metrics(h: Mapping[int, torch.Tensor], heads: Mapping[int, nn.Linear], labels: torch.Tensor,
              base_norms: Mapping[int, tuple[float, float]]) -> tuple[torch.Tensor, float]:
    """Linear prior-correctness probe on [k, 4, D] residuals; labels [k, 4]."""
    terms, accuracies = [], []
    for l, x in h.items():
        scale = max(0.5 * (base_norms[l][0] + base_norms[l][1]), 1.0)
        logits = heads[str(l)](x.reshape(-1, x.shape[-1]).float() / scale).squeeze(-1)
        y = labels.reshape(-1).to(logits.device)
        terms.append(F.binary_cross_entropy_with_logits(logits, y))
        accuracies.append(((logits.detach() > 0) == y).float().mean())
    return torch.stack(terms).mean(), float(torch.stack(accuracies).mean())


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass
class StepRecord:
    step: int
    pair_ids: list[str]
    quad_ids: list[str]
    dpo: float
    anchor: float
    probe: float
    lora_grad_norm_preclip: float
    clip_coef: float
    probe_train_acc: float
    lr_lora: float
    lr_probe: float


class MatchedArmTrainer:
    def __init__(self, arm: str, policy: Policy, pairs: Sequence[Pair], quads: Sequence[Quad], cfg: TrainConfig):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        self.arm = arm
        self.spec = ARMS[arm]
        self.policy = policy
        self.pairs = list(pairs)
        self.quads = list(quads)
        self.cfg = cfg
        self.probe_weight = cfg.probe_weight if self.spec["probe_on"] else 0.0
        self.flip_mask = shuffled_flip_mask([q.quad_id for q in self.quads], cfg.seed) if self.spec["label_mode"] == "shuffled" else None
        dev = policy.lora_parameters()[0].device
        # Probe heads exist in EVERY arm (zero init) so the computation graph is identical; weight 0 turns them off.
        self.probe_heads = nn.ModuleDict({str(l): nn.Linear(policy.hidden_dim, 1).to(dev) for l in cfg.reg_layers})
        for hd in self.probe_heads.values():
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)
        self.lora_params = list(policy.lora_parameters())
        self.opt_lora = torch.optim.AdamW(self.lora_params, lr=cfg.lr_lora, weight_decay=0.0)
        self.opt_probe = torch.optim.AdamW(list(self.probe_heads.parameters()), lr=cfg.lr_probe, weight_decay=0.0)
        self.schedule = exposure_schedule(len(self.pairs), len(self.quads), cfg)
        self.base_norms: dict[int, tuple[float, float]] = {}
        self.history: list[StepRecord] = []

    # -- reference pass (adapters disabled): DPO reference log-probs + base cue norms --
    @torch.no_grad()
    def prepare_reference(self) -> None:
        with self.policy.adapters_disabled():
            for p in self.pairs:
                p.ref_chosen = float(self.policy.sequence_logp(p.prompt_ids, p.chosen_ids))
                p.ref_rejected = float(self.policy.sequence_logp(p.prompt_ids, p.rejected_ids))
            h = quad_hidden(self.policy, self.quads, self.cfg.reg_layers)
        self.base_norms = {l: (float((x[:, 1] - x[:, 0]).mean(0).norm()), float((x[:, 3] - x[:, 2]).mean(0).norm()))
                           for l, x in h.items()}

    def compute_step_loss(self, step: int) -> tuple[torch.Tensor, dict[str, float], list[str], list[str]]:
        sched = self.schedule[step]
        pairs = [self.pairs[i] for i in sched["pairs"]]
        quads = [self.quads[i] for i in sched["quads"]]
        l_dpo = dpo_loss(self.policy, pairs, self.cfg.dpo)
        h = quad_hidden(self.policy, quads, self.cfg.reg_layers)
        l_anchor = cue_norm_anchor(h, self.base_norms)
        labels = torch.stack([quad_labels(q.quad_id, self.spec["label_mode"], self.flip_mask) for q in quads])
        l_probe, acc = probe_metrics(h, self.probe_heads, labels, self.base_norms)
        total = l_dpo + self.cfg.anchor_weight * l_anchor + self.probe_weight * l_probe
        info = {"dpo": float(l_dpo.detach()), "anchor": float(l_anchor.detach()), "probe": float(l_probe.detach()),
                "probe_train_acc": acc}
        return total, info, [p.pair_id for p in pairs], [q.quad_id for q in quads]

    def backward_and_clip(self, step: int) -> StepRecord:
        self.opt_lora.zero_grad(set_to_none=True)
        self.opt_probe.zero_grad(set_to_none=True)
        total, info, pids, qids = self.compute_step_loss(step)
        total.backward()
        # LoRA-ONLY clipping: probe-head gradients never enter this norm.
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.lora_params, self.cfg.max_grad_norm))
        coef = min(1.0, self.cfg.max_grad_norm / (gnorm + 1e-6))
        scale = lr_scale(step, len(self.schedule), self.cfg)
        rec = StepRecord(step, pids, qids, **info, lora_grad_norm_preclip=gnorm, clip_coef=coef,
                         lr_lora=self.cfg.lr_lora * scale, lr_probe=self.cfg.lr_probe * scale)
        self.history.append(rec)
        return rec

    def train_step(self, step: int) -> StepRecord:
        rec = self.backward_and_clip(step)
        self.opt_lora.param_groups[0]["lr"] = rec.lr_lora
        self.opt_probe.param_groups[0]["lr"] = rec.lr_probe
        self.opt_lora.step()
        self.opt_probe.step()
        return rec

    def train(self, n_steps: int | None = None) -> list[StepRecord]:
        if not self.base_norms:
            self.prepare_reference()
        for s in range(len(self.schedule) if n_steps is None else n_steps):
            self.train_step(s)
        return self.history

    def config_fingerprint(self) -> dict[str, Any]:
        """Everything that must be identical across arms (the arm-specific fields are reported separately)."""
        return {"train_config": dataclasses.asdict(self.cfg), "n_pairs": len(self.pairs), "n_quads": len(self.quads),
                "n_steps": len(self.schedule), "schedule_sha256": hashlib.sha256(repr(self.schedule).encode()).hexdigest()}


# ---------------------------------------------------------------------------
# Dataset loading from the G2 grid (prompt rendering is model-specific; tokenizer injected)
# ---------------------------------------------------------------------------

def load_grid_sets(grid: Mapping[str, Any], split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (pair_records, quad_records) as text for a training split of `track8b_sealed_grid_v1.json`."""
    pairs, quads = [], []
    for sc in grid[split]:
        quads.append({"quad_id": sc["id"], "cells": [sc["cells"][c] for c in ("C00", "C01", "C10", "C11")]})
        for p in sc["dpo_pairs"]:
            pairs.append({"pair_id": f"{sc['id']}|{p['cell']}", "prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]})
    return pairs, quads


def tokenize_sets(tok: Any, pair_recs, quad_recs) -> tuple[list[Pair], list[Quad]]:
    def chat(msgs):
        txt = tok.apply_chat_template(list(msgs), tokenize=False, add_generation_prompt=True)
        return list(tok(txt, add_special_tokens=False)["input_ids"])

    def resp(text):
        eos = tok.eos_token or ""
        return list(tok(text + eos, add_special_tokens=False)["input_ids"])

    pairs = [Pair(r["pair_id"], chat(r["prompt"]), resp(r["chosen"]), resp(r["rejected"])) for r in pair_recs]
    quads = [Quad(r["quad_id"], tuple(chat(c) for c in r["cells"])) for r in quad_recs]  # type: ignore[arg-type]
    return pairs, quads


class HFLoRAPolicy:
    """Hugging Face causal-LM adapter (Colab only; never instantiated in tests or locally)."""

    def __init__(self, model: nn.Module, blocks: nn.ModuleList, *, rank: int, alpha: float, seed: int,
                 target_names: Sequence[str] = ("q_proj", "v_proj"), lora_layers: Sequence[int] | None = None):
        self.model = model
        self.blocks = blocks
        self.hidden_dim = int(model.config.hidden_size)
        gen = torch.Generator().manual_seed(derive_seed(seed, "lora_init"))
        self._lora: list[LoRALinear] = []
        for li in (range(len(blocks)) if lora_layers is None else lora_layers):
            for name, mod in list(blocks[li].named_modules()):
                if name.split(".")[-1] in target_names and isinstance(mod, nn.Linear):
                    parent = blocks[li].get_submodule(".".join(name.split(".")[:-1])) if "." in name else blocks[li]
                    lora = LoRALinear(mod, rank, alpha, gen).to(mod.weight.device)
                    setattr(parent, name.split(".")[-1], lora)
                    self._lora.append(lora)
        for p in model.parameters():
            p.requires_grad_(False)
        for m in self._lora:
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for m in self._lora for p in (m.lora_A, m.lora_B)]

    class _Off:
        def __init__(self, mods):
            self.mods = mods

        def __enter__(self):
            for m in self.mods:
                m.enabled = False

        def __exit__(self, *a):
            for m in self.mods:
                m.enabled = True

    def adapters_disabled(self):
        return self._Off(self._lora)

    def sequence_logp(self, prompt_ids, response_ids) -> torch.Tensor:
        dev = next(self.model.parameters()).device
        ids = torch.tensor([list(prompt_ids) + list(response_ids)], device=dev)
        logits = self.model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1].float()
        tgt = ids[0, len(prompt_ids):]
        return response_logp(logits, tgt)

    def last_token_hidden(self, seq_ids, layers) -> dict[int, torch.Tensor]:
        dev = next(self.model.parameters()).device
        out = self.model(input_ids=torch.tensor([list(seq_ids)], device=dev), output_hidden_states=True)
        return {l: out.hidden_states[l + 1][0, -1].float() for l in layers}


def iter_arms() -> Iterator[str]:
    yield from ARMS
