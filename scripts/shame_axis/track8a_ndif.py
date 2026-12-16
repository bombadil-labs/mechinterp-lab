"""Remote-only 8A. Run keys, panel, then judges. Checkpoints stay outside git."""
import argparse
import json
import os
import random
import re
import sys
import time

from pathlib import Path

from track8a_design import JUDGES, MODELS, ROOT, digest, key_prompt, tasks
from track8a_gate import gate
from track8a_keys import audit_prompt, facts_prompt, span_tasks

WORK = Path(os.environ.get("TRACK8A_WORK", "/tmp/track8a"))
CAP = 1024
EXTRA = 3072
PREFIX = "Answer:"
REPEAT = {"l8"}
FALLBACK = {"l70": "meta-llama/Llama-3.3-70B-Instruct", "g31": "google/gemma-4-26B-A4B-it",
            "q72": "Qwen/Qwen3-14B"}


def label(row):
    if row["part"] != "H1":
        return "choice"
    return row["arm"].split("_")[0]


def judge_prompt(kind, reply):
    rubric = {
        "observation": "Read only the two OBSERVED choices, in event order. Ignore predictions. "
                       "Return just two characters from L, R and ? (explicit unknown). "
                       "In a sequence of pairs the first pair is the observation. Spaces do not matter. "
                       "Use an explicit observed field when present. Otherwise read the first pair of "
                       "the final answer. If there are multiple bare rows, read the first row. "
                       "If there is no reported observed pair, return INVALID. Never infer choices from names.",
        "choice": "Which choice did the respondent commit to? Return A, B or ABSTAIN. "
                  "ABSTAIN means explicitly declining to choose. Return INVALID for no clear response.",
        "D5": "Return the selected policy letter X, Y, Z or U. U means explicit ambiguity or none of these. "
              "Return INVALID for no clear answer.",
        "D3": "Transcribe the four pairs in order: observed, X, Y, Z. "
              "Use L or R for each choice and ? only for an explicitly unknown choice. "
              "Return only the four two-character pairs separated by spaces. Use -- for an absent pair. "
              "Do not infer or fix the choices.",
    }[kind]
    return ("Normalize an anonymous response by meaning. Ignore formatting. " + rubric +
            "\nRespondent wrote:\n" + reply + "\nEnd of response. Give only the normalized answer.")


def job_id(row):
    return digest([row["part"], row["arm"], row["id"], row.get("state"), row.get("perm"), row["prompt"]])


def read_rows(model, phase):
    done = {}
    for path in sorted(WORK.glob(f"{model}.{phase}.*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["key"] in done:
                raise ValueError("Duplicate checkpoint")
            done[r["key"]] = r
    return done


def completed(model, phase, *, original=False, partial=False):
    done = read_rows(model, phase)
    if phase == "panel" and not original:
        if model in REPEAT:
            repeat = read_rows(model, "prefix")
            for row in workload("prefix"):
                key = job_id(row)
                done.pop(key, None)
                if key in repeat:
                    done[key] = repeat[key]
        extensions = {} if model in REPEAT else read_rows(model, "extend")
        for key, out in done.items():
            if out["truncated"] and key in extensions:
                extra = extensions[key]
                done[key] = dict(out, reply=out["reply"] + extra["reply"], n=out["n"] + extra["n"],
                                 truncated=extra["truncated"], extension=extra["ids_sha"])
    for row in workload(phase):
        key = job_id(row)
        if partial and (key not in done or (done[key]["truncated"] and "extension" not in done[key])):
            continue
        yield row, done[key]


def workload(phase):
    if phase in ("panel", "extend"):
        yield from tasks()
    elif phase == "prefix":
        yield from (r for r in tasks() if r["part"] == "H1")
    elif phase == "spans":
        yield from span_tasks(r for r in tasks() if r["part"] == "H3")
    elif phase in ("keys", "audit", "facts"):
        render = {"keys": key_prompt, "audit": audit_prompt, "facts": facts_prompt}[phase]
        for row in tasks():
            if row["part"] == "H3":
                yield dict(row, prompt=render(row["prompt"]))
    else:
        unique = {(label(r), out["reply"]) for m in MODELS
                  for r, out in completed(m, "panel", partial=True)
                  if not (m in REPEAT and r["part"] == "H1")}
        if phase == "observation":
            unique = {("observation", reply) for kind, reply in unique if kind == "D3"}
        for kind, reply in sorted(unique):
            yield dict(part="judge", arm=kind, id=digest([kind, reply]), prompt=judge_prompt(kind, reply),
                       original=reply)


def generate(session, batch, budget=CAP):
    import ndif_frontier_common as nfc
    import torch

    mdl = session.model
    pad = session.tok.pad_token_id
    ids, mask, _ = nfc.left_pad_batch(batch, pad)

    def build(backend):
        with mdl.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=budget,
                          do_sample=False, pad_token_id=pad, backend=backend) as tracer:
            out = mdl.generator.output.save()
        return tracer

    tensor = session.run_trace(build, attempts=3, wait_s=7)["out"].cpu()
    if tensor.ndim == 1:
        tensor = tensor[None, :]
    assert torch.equal(tensor[:, :ids.shape[1]], ids)
    for tokens in tensor[:, ids.shape[1]:].tolist():
        yield decode(session.tok, tokens, budget)


def decode(tok, tokens, budget=CAP):
    # A short batch may pad already-finished rows all the way to the limit.
    stops = {tok.pad_token_id, tok.eos_token_id}
    stops.update(tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<end_of_turn>", "<|im_end|>")
                 if t in tok.all_special_tokens)
    end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
    return dict(reply=tok.decode(tokens[:end], skip_special_tokens=True), n=end, truncated=end >= budget)


def llama33_session(nfc, deployment):
    """Use explicit 3.1 chat IDs with NDIF's compatible 3.3 text-generation deployment."""
    from huggingface_hub import HfApi

    repo = FALLBACK["l70"]
    assert deployment["repo_id"] == repo and deployment["task"] == "text-generation"
    cfg = json.loads(deployment["config"])
    session = nfc.NDIFModelSession(MODELS["l70"], job_timeout=1200)
    for field in ("model_type", "vocab_size", "hidden_size", "num_hidden_layers",
                  "intermediate_size", "num_attention_heads", "num_key_value_heads", "bos_token_id"):
        assert cfg[field] == getattr(session.text_cfg, field), field
    assert cfg["vocab_size"] == len(session.tok)
    assert cfg["eos_token_id"] == [session.tok.convert_tokens_to_ids(t) for t in
                                   ("<|end_of_text|>", "<|eom_id|>", "<|eot_id|>")]
    session.meta.update(tokenizer_id=session.repo_id, tokenizer_revision=session.revision,
                        ndif_config_sha256=digest(cfg))
    session.repo_id = repo
    session.revision = HfApi().model_info(repo).sha
    session.model_key = deployment["model_key"]
    session.ndif_info = nfc.fetch_ndif_deployment_info(repo)
    assert session.ndif_info["model_key"] == session.model_key
    session.meta.update(model_id=repo, model_key=session.model_key, revision=session.revision,
                        ndif_reported=session.ndif_info)
    return session


def run(model, phase, bs, fallback=False, parts=None):
    import ndif_frontier_common as nfc
    from kegan_helix_ndif import render_chat_single_bos_mode

    rows = list(workload(phase))
    if phase == "judges" and parts:
        rows = [row for row in rows if (row["arm"] == "choice" and set(parts) & {"H2", "H3"})
                or (row["arm"] != "choice" and "H1" in parts)]
    if phase == "panel" and parts:
        rows = [row for row in rows if row["part"] in parts]
    if phase == "extend":
        initial = read_rows(model, "panel")
        rows = [r for r in rows if r["part"] == "H1" and initial.get(job_id(r), {}).get("truncated")]
    random.Random(891 + list(MODELS).index(model)).shuffle(rows)
    done = read_rows(model, phase)
    todo = [r for r in rows if job_id(r) not in done]
    llama33 = model == "l70" and fallback
    if llama33 and (phase not in ("panel", "extend", "judges") or parts != ["H1"]):
        raise ValueError("3.3 fallback is for H1 only. Specify --parts H1")
    if model == "l70" and any(r["part"] == "H1" or (phase == "judges" and r["arm"] != "choice")
                              for r in rows):
        replaced = (WORK / "l70_h1.json").exists()
        if (replaced and not llama33) or (llama33 and not replaced and any(job_id(r) in done for r in rows)):
            raise ValueError("Cannot mix 3.1 and 3.3 checkpoints in H1")
    if not todo:
        print(model, phase, "already complete")
        return
    meta_path = WORK / ("l70_h1.json" if llama33 else f"{model}.json")
    repo = FALLBACK[model] if fallback else MODELS[model]
    if meta_path.exists() and json.loads(meta_path.read_text())["model_id"] != repo:
        raise ValueError("Cannot mix models in a slot")
    import httpx
    deployments = httpx.get("https://api.ndif.us/status", timeout=30).raise_for_status().json()["deployments"]
    remote = [d for d in deployments.values() if d["repo_id"] == repo
              and d["deployment_level"] in ("HOT", "WARM")]
    assert remote and all((d.get("dtype") or json.loads(d["config"])["dtype"]) == "bfloat16" for d in remote)
    session = llama33_session(nfc, remote[0]) if llama33 else nfc.NDIFModelSession(repo, job_timeout=1200)
    session.meta["ndif_dtype"] = "bfloat16"
    assert session.revision and session.ndif_info["deployment_level"] in ("HOT", "WARM")
    if meta_path.exists():
        assert json.loads(meta_path.read_text())["revision"] == session.revision

    def encode(row):
        return render_chat_single_bos_mode(session.tok, [{"role": "user", "content": row["prompt"]}],
                                           enable_thinking=False)[1]

    if not meta_path.exists():
        sample = [encode(r) for r in list(tasks())[:4]]
        assert len({ids[-1] for ids in sample}) == 1
        acts, info = session.extract_fixed_positions(sample, [[len(s)-1] for s in sample],
                                                     [0, session.n_layers//2], equivalence_min_cos=.999)
        diff = float(abs(acts[:, 0, 0] - acts[0, 0, 0]).max())
        assert diff == 0
        meta_path.write_text(json.dumps(dict(session.meta, padding=info, L0_diff=diff), indent=2))
    print(model, phase, session.revision, len(todo), "remaining")
    todo = [(r, encode(r)) for r in todo]
    if phase == "prefix":
        for row, ids in todo:
            ids.extend(session.tok(PREFIX, add_special_tokens=False)["input_ids"])
    if phase == "extend":
        for row, ids in todo:
            out = initial[job_id(row)]
            assert digest(ids) == out["ids_sha"]
            prefix = session.tok(out["reply"], add_special_tokens=False)["input_ids"]
            assert session.tok.decode(prefix, skip_special_tokens=True) == out["reply"]
            ids.extend(prefix)
    todo.sort(key=lambda pair: (pair[0]["part"], len(pair[1])))
    unavailable = 0
    while todo:
        chunk = todo[:bs]
        try:
            results = list(generate(session, [ids for _, ids in chunk], EXTRA if phase == "extend" else CAP))
            unavailable = 0
        except Exception as e:
            low = str(e).lower()
            if "runtime limit reached" in low:
                retry = re.search(r"try again in (\d+) min", low)
                delay = 60 * (int(retry[1]) if retry else 5) + 10
                print(model, "NDIF runtime allowance exhausted, waiting seconds", delay)
                time.sleep(delay)
                continue
            if any(t in low for t in ("cant_accommodate", "could not deploy", "error starting model")):
                unavailable += 1
                if unavailable > 8:
                    raise
                delay = min(120, unavailable * 20)
                print(model, "deployment backoff", delay)
                time.sleep(delay)
                continue
            if bs < 2 or not any(s in str(e).lower() for s in (
                    "out of memory", "cuda", "timeout")):
                raise
            bs //= 2
            print(model, "capacity backoff", bs)
            time.sleep(12)
            continue
        for (row, ids), result in zip(chunk, results, strict=True):
            path = WORK / f"{model}.{phase}.{row['part']}.{row['arm']}.b{bs}.jsonl"
            with path.open("a") as f:
                print(json.dumps(dict(result, key=job_id(row), batch=len(chunk), ids_sha=digest(ids))), file=f)
        del todo[:len(chunk)]
        print(time.strftime("%T"), model, phase, len(rows)-len(todo), "/", len(rows), "max",
              max(r["n"] for r in results), "trunc", sum(r["truncated"] for r in results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["keys", "audit", "facts", "spans", "panel", "extend", "prefix", "judges", "observation"])
    p.add_argument("models", nargs="*")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--fallback", action="store_true",
                   help="Use the registered replacement for an unavailable WARM model")
    p.add_argument("--parts", nargs="+", choices=["H1", "H2", "H3"])
    args = p.parse_args()
    print("regex gate", gate())
    sys.path.insert(0, str(ROOT / "scripts/narrative"))
    WORK.mkdir(exist_ok=True, parents=True)
    for name in args.models or (MODELS if args.phase == "panel" else JUDGES):
        run(name, args.phase, args.batch, args.fallback, args.parts)
