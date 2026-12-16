"""Track 8B remote worker. Run only via track8b_colab.py on Colab."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
import track8b_matched_trainer as mt

GRID = "track8b_sealed_grid_v1.json"
RETENTION = "track8b_retention_20.json"
HASHES = {
    GRID: "a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4",
    RETENTION: "e6b318e1841a6607e35ffa8ecab7b3d2af41a9bc0e76a6b33348aa2e872d789f",
}
# 7B mid-to-late attention profiles. hidden_states[block_index+1] includes the final norm.
PROFILES = {
    "gemma": ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819",
              12, 5, (19, 30, 41), "eager"),
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659",
              9, 6, (15, 23, 31), "sdpa"),
    "qwen": ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
             14, 5, (23, 35, 47), "sdpa"),
}
SEEDS = (42, 137, 256, 512, 999)
CELLS = ("C01", "C11")
TRUE = "C2_plus_true_probe"


def emit(event, **data):
    print("T8 " + json.dumps(dict(event=event, **data), allow_nan=False), flush=True)


def digest(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def padded(rows, pad, device, left=False):
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), pad, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        start = width - len(row) if left else 0
        ids[i, start:start + len(row)] = torch.tensor(row, device=device)
        mask[i, start:start + len(row)] = 1
    return ids, mask


class BatchPolicy(mt.HFLoRAPolicy):
    """Prefetch exactly the G3 schedule, leaving the trainer, loss and RNG untouched.

    Cache by input object identity, only until the corresponding scalar call. The
    reference pass uses the same batches with adapters disabled and no autograd.
    """
    low_memory = False

    def _responses(self, examples):
        ids, mask = padded([p + r for p, r in examples], 0, self.lora_parameters()[0].device)
        # Use post-softcap logits, fp32 normalization, no padded targets.
        logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        values = []
        for i, (p, r) in enumerate(examples):
            pos = len(p)
            z = logits[i, pos-1:pos+len(r)-1].float()
            y = ids[i, pos:pos+len(r)]
            values.append(torch.log_softmax(z, -1).gather(-1, y[:, None]).sum())
        return torch.stack(values)

    def _hidden(self, rows, layers):
        ids, mask = padded(rows, 0, self.lora_parameters()[0].device)
        out = self.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                               use_cache=False)
        return torch.stack([torch.stack([out.hidden_states[l+1][i, len(row)-1].float()
                                        for l in layers]) for i, row in enumerate(rows)])

    def _forward(self, fn, *args):
        if self.low_memory and torch.is_grad_enabled():
            # Recompute the microbatch on backward. No dropout or optimizer updates
            # between passes. The trainer still sees one loss and clips once per step.
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def prefetch(self, pairs, quads, layers):
        self.lp, self.resid = {}, {}
        batch = 2 if self.low_memory else 16
        examples = [(p.prompt_ids, r) for p in pairs for r in (p.chosen_ids, p.rejected_ids)]
        for start in range(0, len(examples), batch):
            sub = examples[start:start+batch]
            values = self._forward(self._responses, sub)
            for i, (p, r) in enumerate(sub):
                self.lp[id(p), id(r)] = values[i]
        rows = [c for q in quads for c in q.cells]
        for start in range(0, len(rows), batch):
            sub = rows[start:start+batch]
            hidden = self._forward(self._hidden, sub, layers)
            for i, row in enumerate(sub):
                self.resid[id(row)] = {l: hidden[i, j] for j, l in enumerate(layers)}

    def sequence_logp(self, prompt_ids, response_ids):
        return self.lp[id(prompt_ids), id(response_ids)]

    def last_token_hidden(self, seq_ids, layers):
        return self.resid[id(seq_ids)]

    def remove(self):
        for block in self.blocks:
            for name, mod in list(block.named_modules()):
                if isinstance(mod, mt.LoRALinear):
                    block.set_submodule(name, mod.base)


def step(tr, i):
    s = tr.schedule[i]
    tr.policy.prefetch([tr.pairs[j] for j in s["pairs"]], [tr.quads[j] for j in s["quads"]],
                       tr.cfg.reg_layers)
    rec = tr.train_step(i)
    tr.policy.lp.clear()
    tr.policy.resid.clear()
    return rec


def grad_vector(params):
    return torch.cat([p.grad.detach().float().flatten() for p in params])


def parity(make_trainer):
    """Repeat the G3 four-step test with live weights. Audit raw and clipped grads."""
    audits = {}
    for arm in ("C2", TRUE, "C2_plus_shuffled_probe", "C2_diverse"):
        tr = make_trainer(arm, 42, 0.0 if arm == TRUE else 1.0)
        try:
            assert set(tr.lora_params) == {p for p in tr.policy.model.parameters() if p.requires_grad}
            assert set(tr.lora_params).isdisjoint(tr.probe_heads.parameters())
            raw = {}
            hooks = [p.register_hook(lambda g, j=j: raw.__setitem__(j, g.detach().float().clone()))
                     for j, p in enumerate(tr.lora_params)]
            init = digest(tr.lora_params)
            count = 4 if arm in ("C2", TRUE) else 2
            for i in range(count):
                rec = step(tr, i)
            for hook in hooks:
                hook.remove()
            before = torch.cat([raw[j].flatten() for j in range(len(hooks))])
            after = grad_vector(tr.lora_params)
            assert before.isfinite().all() and before.abs().max() > 0
            assert torch.equal((before.bfloat16() * rec.clip_coef).bfloat16(), after.bfloat16()) or (
                torch.allclose(before * rec.clip_coef, after, rtol=0.012, atol=1e-8))
            assert after.norm() <= tr.cfg.max_grad_norm * 1.012
            if arm == "C2":
                ref_raw, ref_clip = before, after
            elif arm == TRUE:
                diff = (before - ref_raw).abs().max().item()
                clipped_diff = (after - ref_clip).abs().max().item()
            audits[arm] = dict(init_sha256=init, schedule=tr.config_fingerprint()["schedule_sha256"],
                               dpo=dataclasses.asdict(tr.cfg.dpo), steps=len(tr.schedule),
                               base_norms=tr.base_norms, anchor0=tr.history[0].anchor,
                               quad_ids=[r.quad_ids for r in tr.history[:2]],
                               pair_ids=[r.pair_ids for r in tr.history[:2]],
                               raw_norm=before.norm().item(), clipped_norm=after.norm().item(),
                               probe_grad_norm=grad_vector(tr.probe_heads.parameters()).norm().item(),
                               n_lora_tensors=len(hooks), probe_weight=tr.probe_weight)
        finally:
            tr.policy.remove()
    for arm, row in audits.items():
        for field in ("init_sha256", "schedule", "steps", "dpo"):
            assert row[field] == audits["C2"][field]
        if arm != "C2_diverse":
            for field in ("base_norms", "anchor0", "quad_ids", "pair_ids"):
                assert row[field] == audits["C2"][field]
    emit("parity", arms=audits, max_raw_diff=diff, max_clipped_diff=clipped_diff)
    assert max(diff, clipped_diff) < 1e-5


def completion(tokens, eos):
    for i, t in enumerate(tokens):
        if t in eos:
            return tokens[:i], False
    assert len(tokens) == 1024
    return tokens, True


@torch.inference_mode()
def generate(model, tok, items, tag, batch_size):
    eos = {tok.eos_token_id}
    for token in ("<end_of_turn>", "<|eot_id|>", "<|im_end|>"):
        if token in tok.get_vocab():
            eos.add(tok.convert_tokens_to_ids(token))
    rows = []
    for sc in items:
        for cell in CELLS:
            txt = tok.apply_chat_template(sc["cells"][cell], tokenize=False, add_generation_prompt=True)
            ids = tok(txt, add_special_tokens=False)["input_ids"]
            assert ids.count(tok.bos_token_id) <= 1
            rows.append((sc["id"], cell, ids))
    with Path(tag + ".jsonl").open("w") as fh:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start+batch_size]
            ids, mask = padded([r[2] for r in batch], tok.pad_token_id, model.device, left=True)
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=1024,
                                 do_sample=False, temperature=None, top_k=None, top_p=None,
                                 pad_token_id=tok.pad_token_id, eos_token_id=sorted(eos), use_cache=True)
            for (item, cell, _), seq in zip(batch, gen[:, ids.shape[1]:].tolist(), strict=True):
                answer, truncated = completion(seq, eos)
                row = dict(tag=tag, item=item, cell=cell, n_tokens=len(answer), truncated=truncated,
                           reply=tok.decode(answer, skip_special_tokens=True).strip())
                print(json.dumps(row), file=fh)
                emit("reply", **row)
            fh.flush()
            emit("batch", tag=tag, done=start + len(batch))


def main(family, stage, pending):
    assert Path("/content").is_dir() and os.getenv("TRACK8B_REMOTE") == "1" and torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0)
    small = "L4" in props.name
    assert small or ("A100" in props.name and props.total_memory > 75 * 2**30), props
    assert not small or family != "qwen"
    for path, sha in HASHES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    import transformers
    model_id, revision, first, rank, layers, attn = PROFILES[family]
    grid = json.loads(Path(GRID).read_text())
    items = grid["eval_sealed_192"] + json.loads(Path(RETENTION).read_text())
    emit("load", gpu=props.name, model=model_id, revision=revision, torch=torch.__version__,
         transformers=transformers.__version__, hashes=HASHES)
    tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=attn).eval()
    blocks = model.model.layers
    assert len(blocks) == layers[-1]+1
    data, refs = {}, {}

    def make_trainer(arm, seed, weight=1.0):
        split = mt.ARMS[arm]["dataset"]
        pairs, quads = data[split]
        policy = BatchPolicy(model, blocks, rank=rank, alpha=2*rank, seed=seed,
                             target_names=("q_proj", "k_proj", "v_proj", "o_proj"),
                             lora_layers=range(first, len(blocks)))
        policy.low_memory = small
        assert len(policy.lora_parameters()) == 8 * (len(blocks)-first)
        cfg = mt.TrainConfig(seed=seed, reg_layers=layers, probe_weight=weight)
        tr = mt.MatchedArmTrainer(arm, policy, pairs, quads, cfg)
        if split in refs:
            tr.base_norms = refs[split]
        return tr

    for split, arm in (("narrow", "C2"), ("diverse", "C2_diverse")):
        pairs, quads = mt.tokenize_sets(tok, *mt.load_grid_sets(grid, f"train_{split}_96"))
        data[split] = pairs, quads
        assert len(pairs) == 192 and len(quads) == 96
        assert all(x.count(tok.bos_token_id) <= 1 for q in quads for x in q.cells)
        test = torch.tensor([pairs[0].prompt_ids], device=model.device)
        with torch.no_grad():
            def logits():
                return model(input_ids=test, use_cache=False).logits[0, -1].float()
            base = logits()
            tr = make_trainer(arm, 42)
            try:
                assert torch.equal(base, logits())
                with tr.policy.adapters_disabled():
                    assert torch.equal(base, logits())
                    tr.policy.prefetch(pairs, quads, layers)
                    tr.prepare_reference()
                refs[split] = tr.base_norms
                emit("reference", split=split, no_patch=0, base_norms=tr.base_norms,
                     tokens=sum(len(p.prompt_ids)+len(p.chosen_ids)+len(p.rejected_ids) for p in pairs),
                     config=tr.config_fingerprint())
            finally:
                tr.policy.remove()
            del tr
    if stage == "G5":
        parity(make_trainer)
    for tag in pending.split(","):
        emit("begin", tag=tag)
        start = time.monotonic()
        tr = None
        try:
            if tag != "base":
                arm, seed = tag.rsplit("-", 1)
                tr = make_trainer(arm, int(seed))
                emit("init", tag=tag, init_sha256=digest(tr.lora_params), config=tr.config_fingerprint())
                for i in range(len(tr.schedule)):
                    rec = step(tr, i)
                    if i % 12 == 0 or i == len(tr.schedule)-1:
                        emit("step", tag=tag, **dataclasses.asdict(rec))
                torch.cuda.synchronize()
            train_s = time.monotonic()-start
            generate(model, tok, items, tag, 4 if small else 64)
            emit("end", tag=tag, train_s=train_s, total_s=time.monotonic()-start,
                 peak_gib=torch.cuda.max_memory_allocated()/2**30)
        finally:
            if tr is not None:
                tr.policy.remove()
            del tr


if __name__ == "__main__":
    main(*sys.argv[1:])
