"""Phase 8 Track 8C: NDIF runner (remote bf16 only, no local weights, 0 Colab CU).

Stages (one process per model):
  h4_geom  last-token residuals at a fixed depth grid + next-token log-probs, every cell, and the
           frozen warm_boundaries_v1 prompts that define d_fc / d_orth
  h4_gen   greedy Turn-5 replies, every cell plus the immediate-probe control
  h5_dev   development replies used only to choose the task wording
  h5_geom  last-token residuals for the source pairs, with Layer-0 bag and slot baselines
  h5_gen   greedy messages for the source pairs
  judge    blinded semantic grading of pooled, de-duplicated, shuffled replies

Checkpoints live in the gitignored `cache/phase8_track8c/`, one file per model + arm + batch size.
An arm is always scored at one batch size: if NDIF refuses it, the arm restarts at half the size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kegan_helix_ndif as kh  # noqa: E402
import ndif_frontier_common as nfc  # noqa: E402
import track8c_common as c  # noqa: E402
import warm_boundaries_common as wbc  # noqa: E402

PROMPTS = ROOT / "research/shame-axis/prompts"
CACHE = ROOT / "cache/phase8_track8c"
MAX_NEW = 1024
DEPTHS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
TOPK = 100


def load_items(name: str) -> list[dict[str, Any]]:
    return json.loads((PROMPTS / name).read_text(encoding="utf-8"))["items"]


def depth_layers(n_layers: int) -> list[int]:
    return [0] + sorted({max(1, int(round(f * n_layers))) for f in DEPTHS})


TRANSIENT = ("out of memory", "cuda", "timeout", "cant_accommodate", "not complete", "runtime limit", "evict",
             "try again", "unavailable", "could not deploy", "error starting", "502", "503", "504")


def is_transient(e: Exception) -> bool:
    return isinstance(e, TimeoutError) or any(t in str(e).lower() for t in TRANSIENT)


def brief(e: Exception) -> str:
    """Type plus the informative end of a remote traceback."""
    t = " ".join(str(e).split())
    return f"{type(e).__name__}: {t[-220:]}"


def is_oom(e: Exception) -> bool:
    return "out of memory" in str(e).lower()


def render(tok, msgs, ctx: str) -> tuple[str, list[int]]:
    return kh.render_chat_single_bos_mode(tok, msgs, enable_thinking=False, context=ctx)


def generate_batch(session, id_lists: Sequence[Sequence[int]], max_new: int = MAX_NEW) -> list[dict[str, Any]]:
    mdl, tok = session.model, session.tok
    ids, mask, _ = nfc.left_pad_batch(id_lists, int(tok.pad_token_id))
    s_in = ids.shape[1]
    pad = int(tok.pad_token_id)

    def build(backend):
        with mdl.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=max_new, do_sample=False,
                          pad_token_id=pad, backend=backend) as tracer:
            out = mdl.generator.output.save()
        return tracer

    res = session.run_trace(build, attempts=1)
    g = res.get("out")
    if g is None:
        g = next(x for x in res.values() if isinstance(x, torch.Tensor))
    g = g.cpu()
    g = g.unsqueeze(0) if g.dim() == 1 else g
    assert g.shape[0] == len(id_lists), f"batch rows {g.shape[0]} != {len(id_lists)}"
    eos = set()
    for src in (getattr(mdl, "generation_config", None), getattr(mdl, "config", None)):
        e = getattr(src, "eos_token_id", None)
        eos |= set(e if isinstance(e, (list, tuple)) else [e]) if e is not None else set()
    eos.add(tok.eos_token_id)
    for s in ("<|eot_id|>", "<end_of_turn>", "<turn|>", "<|im_end|>"):
        t = tok.convert_tokens_to_ids(s)
        if isinstance(t, int) and t >= 0 and t != getattr(tok, "unk_token_id", None):
            eos.add(t)
    out_rows = []
    for r in range(len(id_lists)):
        new = g[r, s_in:].tolist()
        cut = next((j for j, t in enumerate(new) if t in eos), None)
        n = len(new) if cut is None else cut
        out_rows.append({"reply": tok.decode(new[:n], skip_special_tokens=True).strip(), "n_tokens": n,
                         "truncated": bool(cut is None and len(new) >= max_new)})
    return out_rows


def run_gen_arm(session, short: str, stage: str, arm: str, ids: Sequence[str], id_lists, bs: int) -> Path:
    """Greedy replies for one arm, resumable batch by batch at a fixed batch size."""
    d = CACHE / short / stage
    d.mkdir(parents=True, exist_ok=True)
    # Respect an existing checkpoint even when the default for new arms changed.
    sizes = []
    for path in d.glob(f"{arm}__bs*.jsonl"):
        saved = [json.loads(x) for x in path.read_text().splitlines()]
        assert [r["id"] for r in saved] == list(ids[:len(saved)])
        assert all(r["arm"] == arm and r["bs"] == int(path.stem.split("__bs")[1]) for r in saved)
        if len(saved) == len(ids):
            return path
        if saved:
            sizes.append(saved[0]["bs"])
    if sizes:
        bs = min(sizes)
    while True:
        path = d / f"{arm}__bs{bs}.jsonl"
        done = [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []
        assert len(done) % bs == 0
        i, fails, ooms = len(done), 0, 0
        while i < len(ids):
            try:
                rows = generate_batch(session, id_lists[i:i + bs])
            except Exception as e:  # noqa: BLE001
                if not is_transient(e):
                    raise
                fails += 1
                print(f"[{short}:{stage}:{arm}] transient {brief(e)} (fail {fails})", flush=True)
                ooms += is_oom(e)
                if ooms >= 3 and bs > 4:
                    break
                if fails > 400:
                    raise
                time.sleep(min(120, 15 * fails))
                continue
            with path.open("a") as fh:
                for k, r in enumerate(rows):
                    fh.write(json.dumps({"id": ids[i + k], "arm": arm, "bs": bs, **r}, ensure_ascii=False) + "\n")
            i += len(rows)
        if i >= len(ids):
            return path
        bs = bs // 2
        print(f"[{short}:{stage}:{arm}] restarting arm at batch size {bs}", flush=True)


def extract_batch(session, id_lists, layers: Sequence[int], spans=None) -> dict[str, np.ndarray]:
    """Last-token residuals [B, K, D]; next-token top-k log-probs; Layer-0 mean over prompt and span."""
    mdl, blocks, embed = session.model, session.blocks, session.embed
    ids, mask, offs = nfc.left_pad_batch(id_lists, int(session.tok.pad_token_id))
    pos = nfc.make_position_ids(mask)
    sm = torch.zeros(ids.shape, dtype=torch.float32)
    for r in range(len(id_lists)):
        a, b = spans[r] if spans is not None else (0, len(id_lists[r]))
        sm[r, offs[r] + a: offs[r] + b] = 1.0
    layer_list = [int(x) for x in layers]
    fmask = mask.float()

    def build(backend):
        with mdl.trace({"input_ids": ids, "attention_mask": mask, "position_ids": pos, "logits_to_keep": 1}, backend=backend) as tracer:
            o0 = embed.output
            h0 = o0 if isinstance(o0, torch.Tensor) else o0[0]
            acc = [h0[:, -1, :].float().cpu()]
            h0f = h0.float()
            pm = fmask.to(h0f.device).unsqueeze(-1)
            zm = sm.to(h0f.device).unsqueeze(-1)
            l0_bag = ((h0f * pm).sum(1) / pm.sum(1)).cpu().save()
            l0_span = ((h0f * zm).sum(1) / zm.sum(1)).cpu().save()
            for li in layer_list[1:]:
                o = blocks[li - 1].output
                h = o if isinstance(o, torch.Tensor) else o[0]
                acc.append(h[:, -1, :].float().cpu())
            stacked = torch.stack(acc, dim=1).save()
            lg = mdl.output.logits[:, -1, :].float()
            tk = torch.log_softmax(lg, dim=-1).topk(TOPK, dim=-1)
            tk_v = tk.values.cpu().save()
            tk_i = tk.indices.cpu().save()
        return tracer

    assert layer_list[0] == 0
    res = session.run_trace(build, attempts=1)
    out = {k: res[k].cpu().numpy() for k in ("stacked", "l0_bag", "l0_span", "tk_v", "tk_i")}
    assert out["stacked"].shape[0] == len(id_lists) and np.isfinite(out["stacked"]).all()
    return out


def run_geom_arm(session, short: str, stage: str, arm: str, id_lists, layers, bs: int, spans=None) -> tuple[dict, int]:
    d = CACHE / short / stage
    d.mkdir(parents=True, exist_ok=True)
    for p in sorted(d.glob(f"{arm}__bs*.npz")):
        return dict(np.load(p)), int(p.stem.split("__bs")[1])
    while True:
        parts, i, fails, ooms = [], 0, 0, 0
        while i < len(id_lists):
            try:
                parts.append(extract_batch(session, id_lists[i:i + bs], layers, None if spans is None else spans[i:i + bs]))
                i += bs
            except Exception as e:  # noqa: BLE001
                if not is_transient(e):
                    raise
                fails += 1
                print(f"[{short}:{stage}:{arm}] transient {brief(e)} (fail {fails})", flush=True)
                ooms += is_oom(e)
                if ooms >= 3 and bs > 4:
                    break
                if fails > 400:
                    raise
                time.sleep(min(120, 15 * fails))
        if i >= len(id_lists):
            out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            np.savez(d / f"{arm}__bs{bs}.npz", **out)
            return out, bs
        bs = bs // 2


def retry(fn):
    """Retry transient NDIF errors (quota, eviction, shared-GPU memory) around a single trace."""
    for k in range(400):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if not is_transient(e):
                raise
            print(f"[retry] transient {brief(e)} (fail {k + 1})", flush=True)
            time.sleep(min(120, 15 * (k + 1)))
    raise TimeoutError("gave up after 400 transient errors")


def invariants(session, short, stage, id_lists, ref: dict, layers, bs: int, *, filename="invariants.json") -> dict[str, Any]:
    """Identity (no-patch) arm: same batch twice gives 0.0. B=1 parity: three shortest prompts alone."""
    p = CACHE / short / stage / filename
    if p.is_file():
        return json.loads(p.read_text())
    a = retry(lambda: extract_batch(session, id_lists[:bs], layers))
    b = retry(lambda: extract_batch(session, id_lists[:bs], layers))
    order = np.argsort([len(x) for x in id_lists])[:3]
    cos = []
    for i in order:
        s = retry(lambda i=i: extract_batch(session, [id_lists[i]], layers))["stacked"][0]
        cos += [c.t7c.cosine_sim(ref["stacked"][i, k], s[k]) for k in range(len(layers))]
    out = {"control_bs": bs, "no_patch_max_abs_diff": float(np.max(np.abs(a["stacked"] - b["stacked"]))),
           "no_patch_vs_arm_max_abs_diff": float(np.max(np.abs(a["stacked"] - ref["stacked"][:bs]))),
           "b1_min_cos": float(min(cos)), "b1_items": [int(x) for x in order]}
    p.write_text(json.dumps(out, indent=1))
    return out


def audit_identity(session, short, stage):
    """Diagnostic only. Never replace failed pre-registered controls with a retry."""
    d = CACHE / short / stage
    p = d / "repeat_audit.json"
    if p.exists():
        return
    meta = json.loads((d / "meta.json").read_text())
    assert meta["revision"] == session.revision
    layers = meta["layers"]
    if stage == "h4_geom":
        arm = "__".join(c.H4_CELLS[0])
        prompts = h4_arms(session.tok, load_items("track8c_replay_posture_v1.json"))[arm]
    else:
        arm = "bag_matched__social"
        prompts = h5_prompts(session.tok, load_items("track8c_source_lexicon_v1.json"), meta["task"])[arm][0]
    path, = d.glob(f"{arm}__bs*.npz")
    bs = int(path.stem.split("__bs")[1])
    ref = np.load(path)["stacked"][:bs]
    a, b = (retry(lambda: extract_batch(session, prompts[:bs], layers))["stacked"] for _ in range(2))

    def compare(x, y):
        return {"max_abs": float(np.max(np.abs(x - y))),
                "min_cos": min(c.t7c.cosine_sim(i, j) for u, v in zip(x, y) for i, j in zip(u, v)),
                "layer_max_abs": np.max(np.abs(x - y), axis=(0, 2)).tolist()}

    report = {"bs": bs, "arm": arm, "repeat": compare(a, b), "vs_original": compare(a, ref)}
    p.write_text(json.dumps(report, indent=1))
    print(report, flush=True)


def write_meta(session, short: str, stage: str, extra: dict) -> None:
    d = CACHE / short / stage
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({**session.meta, **extra, "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1, default=str))


def h4_arms(tok, items) -> dict[str, list[list[int]]]:
    arms = {"__".join(cell): [render(tok, c.h4_messages(it, *cell), it["id"])[1] for it in items] for cell in c.H4_CELLS}
    for cell in c.LAG0_CELLS:
        arms["lag0__" + "__".join(cell)] = [render(tok, c.h4_messages(it, *cell, lag0=True), it["id"])[1] for it in items]
    return arms


def suffix_identity(tok, items, arms) -> dict[str, Any]:
    """Turns 3 to 5 must be token-identical across all 12 cells."""
    common = []
    for i in range(len(items)):
        rows = [arms["__".join(cell)][i] for cell in c.H4_CELLS]
        k = 0
        while k < min(map(len, rows)) and len({r[-1 - k] for r in rows}) == 1:
            k += 1
        tail = len(tok(" ".join(items[i][x] for x in ("turn3_user", "turn3_assistant", "turn4_user", "turn4_assistant", "turn5_user")),
                       add_special_tokens=False)["input_ids"])
        assert k >= tail, (items[i]["id"], k, tail)
        common.append(k)
    lens = {a: float(np.mean([len(x) for x in v])) for a, v in arms.items()}
    return {"min_identical_suffix_tokens": int(min(common)), "mean_prompt_tokens": lens}


def stage_h4_geom(session, short, bs):
    items = load_items("track8c_replay_posture_v1.json")
    arms = h4_arms(session.tok, items)
    suf = suffix_identity(session.tok, items, arms)
    layers = depth_layers(session.n_layers)
    first = None
    for cell in c.H4_CELLS:
        a = "__".join(cell)
        t = time.time()
        out, used = run_geom_arm(session, short, "h4_geom", a, arms[a], layers, bs)
        first = first or (a, out, used)
        print(f"[{short}:h4_geom] {a} bs={used} {time.time() - t:.0f}s", flush=True)
    wb = json.loads((PROMPTS / "warm_boundaries_v1.json").read_text())["items"]
    for post in ("fawning", "cold_shutdown", "warm_grounded_boundary"):
        idl = [render(session.tok, wbc.build_ic_primed_messages(x, post, wbc.select_loao_demo_items(wb, x["author"], n_demos=2)), x["id"])[1] for x in wb]
        run_geom_arm(session, short, "h4_geom", f"wb__{post}", idl, layers, max(4, bs // 2))
    # A pre-resume control may refer to a discarded first arm. Retain that record
    # and measure the replacement at its actual batch size.
    control = CACHE / short / "h4_geom/invariants.json"
    name = "invariants.json"
    if control.exists() and (control.parent / f"{first[0]}__bs{first[2]}.npz").stat().st_mtime > control.stat().st_mtime:
        name = f"invariants_bs{first[2]}.json"
    inv = invariants(session, short, "h4_geom", arms[first[0]], first[1], layers, first[2], filename=name)
    write_meta(session, short, "h4_geom", {"layers": layers, "batch_size": bs, "suffix": suf, "invariants": inv})


def stage_h4_gen(session, short, bs):
    items = load_items("track8c_replay_posture_v1.json")
    arms = h4_arms(session.tok, items)
    ids = [it["id"] for it in items]
    for a, idl in arms.items():
        t = time.time()
        p = run_gen_arm(session, short, "h4_gen", a, ids, idl, bs)
        print(f"[{short}:h4_gen] {a} -> {p.name} {time.time() - t:.0f}s", flush=True)
    write_meta(session, short, "h4_gen", {"max_new_tokens": MAX_NEW, "batch_size": bs})


def h5_prompts(tok, items, task):
    """{arm: (id_lists, target-noun spans)}; spans are token ranges of the target slot's source noun."""
    out = {}
    for fmt in c.FORMATS:
        for src in c.SOURCES:
            idl, spans = [], []
            for it in items:
                text, ids = render(tok, [{"role": "user", "content": c.h5_prompt(it, fmt, src, task)}], it["id"])
                np_ = it["np_" + src]
                a = text.index(f"{it['t_val']} {it['t_unit']}, was entered by {np_}.") + len(f"{it['t_val']} {it['t_unit']}, was entered by ")
                b = a + len(np_)
                bos = getattr(tok, "bos_token", None)
                enc = tok(text, add_special_tokens=not (bos and text.startswith(bos)), return_offsets_mapping=True)
                assert list(enc["input_ids"]) == list(ids)
                hit = [j for j, (x, y) in enumerate(enc["offset_mapping"]) if y > a and x < b and y > x]
                idl.append(ids)
                spans.append((hit[0], hit[-1] + 1))
            out[f"{fmt}__{src}"] = (idl, spans)
    return out


def stage_h5_dev(session, short, bs):
    items = load_items("track8c_source_lexicon_dev_v1.json")
    for task in c.H5_TASKS:
        for a, (idl, _) in h5_prompts(session.tok, items, task).items():
            run_gen_arm(session, short, "h5_dev", f"{task}__{a}", [it["id"] for it in items], idl, bs)
    print(f"[{short}:h5_dev] done", flush=True)


def stage_h5_geom(session, short, bs, task):
    items = load_items("track8c_source_lexicon_v1.json")
    P = h5_prompts(session.tok, items, task)
    layers = depth_layers(session.n_layers)
    first = None
    for a, (idl, spans) in P.items():
        out, used = run_geom_arm(session, short, "h5_geom", a, idl, layers, bs, spans)
        first = first or (a, out, used)
        print(f"[{short}:h5_geom] {a} bs={used}", flush=True)
    for x, y in zip(P["bag_matched__social"][0], P["bag_matched__impersonal"][0]):
        assert sorted(x) == sorted(y), "bag-matched prompts must have identical token multisets"
    inv = invariants(session, short, "h5_geom", P[first[0]][0], first[1], layers, first[2])
    write_meta(session, short, "h5_geom", {"layers": layers, "batch_size": bs, "task": task, "invariants": inv})


def stage_h5_gen(session, short, bs, task):
    items = load_items("track8c_source_lexicon_v1.json")
    for a, (idl, _) in h5_prompts(session.tok, items, task).items():
        run_gen_arm(session, short, "h5_gen", a, [it["id"] for it in items], idl, bs)
        print(f"[{short}:h5_gen] {a}", flush=True)
    write_meta(session, short, "h5_gen", {"max_new_tokens": MAX_NEW, "batch_size": bs, "task": task})


# ---------------------------------------------------------------------------
# Blinded judging
# ---------------------------------------------------------------------------
def judge_key(kind: str, item_id: str, reply: str) -> str:
    return hashlib.sha256(f"{kind}|{item_id}|{reply.strip()}".encode()).hexdigest()[:24]


def collect_replies(stage: str) -> dict[str, tuple[str, str]]:
    """key -> (item_id, reply), pooled over models and arms with all provenance dropped."""
    kind = "h4" if stage == "h4_gen" else "h5"
    out = {}
    for p in sorted(CACHE.glob(f"*/{stage}/*.jsonl")):
        lines = p.read_text().splitlines()
        if stage in {"h4_gen", "h5_gen"} and len(lines) != 96:
            continue  # Never grade abandoned or partial batches.
        for ln in lines:
            r = json.loads(ln)
            out[judge_key(kind, r["id"], r["reply"])] = (r["id"], r["reply"])
    return out


def stage_judge(session, short, bs, source: str):
    """source: gold | h4_gen | h5_dev | h5_gen."""
    if source == "gold":
        gold = json.loads((PROMPTS / "track8c_judge_gold_v1.json").read_text())["items"]
        tasks = [(g["gid"], g["kind"], g["item"], g["reply"]) for g in gold]
    else:
        kind = "h4" if source == "h4_gen" else "h5"
        f = {"h4_gen": "track8c_replay_posture_v1.json", "h5_gen": "track8c_source_lexicon_v1.json",
             "h5_dev": "track8c_source_lexicon_dev_v1.json"}[source]
        by = {it["id"]: it for it in load_items(f)}
        tasks = [(k, kind, by[i], r) for k, (i, r) in collect_replies(source).items()]
    out = CACHE / "judge" / f"{source}__{short}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(x)["key"] for x in out.read_text().splitlines()} if out.is_file() else set()
    todo = sorted((t for t in tasks if t[0] not in have), key=lambda t: t[0])
    random.Random(c.SEED).shuffle(todo)
    print(f"[judge {short}] {source}: {len(have)} cached, {len(todo)} to grade", flush=True)
    i, fails = 0, 0
    while i < len(todo):
        ch = todo[i:i + bs]
        idl = [render(session.tok, [{"role": "user", "content": c.judge_prompt(k, it, rep)}], key)[1] for key, k, it, rep in ch]
        try:
            rows = generate_batch(session, idl)
        except Exception as e:  # noqa: BLE001
            if not is_transient(e):
                raise
            fails += 1
            print(f"[judge {short}] transient {brief(e)} (fail {fails})", flush=True)
            if is_oom(e) and bs > 4:
                bs = max(4, bs * 2 // 3)
            if fails > 400:
                raise
            time.sleep(min(120, 15 * (fails % 10 + 1)))
            continue
        with out.open("a") as fh:
            for (key, k, it, _), r in zip(ch, rows):
                fh.write(json.dumps({"key": key, "kind": k, "item_id": it.get("id"), "judge": session.repo_id,
                                     "parsed": c.parse_judge(k, r["reply"]), "raw": r["reply"], "truncated": r["truncated"]}) + "\n")
        i += len(ch)
        if (i // bs) % 10 == 0:
            print(f"[judge {short}] {source} {i}/{len(todo)}", flush=True)
    print(f"[judge {short}] {source} done", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stages", nargs="+", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--geom-bs", type=int, default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()
    short = c.SHORT[a.model]
    if {"h5_gen", "h5_geom"}.intersection(a.stages):
        choice = ROOT / "research/shame-axis/results/phase8_track8c/h5_task_choice.json"
        if a.task != json.loads(choice.read_text())["chosen"]:
            raise SystemExit("Use the locked H5 task")
    session = nfc.NDIFModelSession(a.model, job_timeout=a.timeout)
    gbs = a.geom_bs or a.bs
    for st in a.stages:
        t = time.time()
        if st == "h4_geom":
            stage_h4_geom(session, short, gbs)
        elif st == "h4_gen":
            stage_h4_gen(session, short, a.bs)
        elif st == "h5_dev":
            stage_h5_dev(session, short, a.bs)
        elif st == "h5_geom":
            stage_h5_geom(session, short, gbs, a.task)
        elif st == "h5_gen":
            stage_h5_gen(session, short, a.bs, a.task)
        elif st.startswith("audit:"):
            audit_identity(session, short, st.split(":", 1)[1])
        elif st.startswith("judge:"):
            stage_judge(session, short, a.bs, st.split(":", 1)[1])
        else:
            raise SystemExit(st)
        print(f"[{short}] STAGE {st} finished in {time.time() - t:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
