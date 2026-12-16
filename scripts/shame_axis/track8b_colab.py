"""Track 8B account-metered Colab launcher.

python scripts/colab_slot.py --max-slots 1 -- python scripts/shame_axis/track8b_colab.py G5 gemma
Inputs are verified before assignment. No GPU fallback. The account must be idle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from track8b_gpu import HASHES, SEEDS, TRUE, mt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROMPTS = ROOT / "research/shame-axis/prompts"
OUT = ROOT / "cache/track8b"
CLI = ["colab", "--auth", "adc"]
CAP = {"G5": 6, "A": 65, "B": 44}
RATE = 13.10
FLOOR = 496.68


def meter(idle=False):
    if idle:
        sessions = subprocess.check_output([*CLI, "sessions"], text=True, timeout=20)
        print(sessions.strip())
    usage = subprocess.check_output([*CLI, "usage"], text=True, timeout=20)
    print(usage.strip(), flush=True)
    if idle and ("No active sessions" not in sessions or "Active assignments: 0" not in usage):
        raise RuntimeError("account not idle")
    value = float(re.search(r"Current balance: ([\d.]+)", usage)[1])
    rate = float(re.search(r"Usage rate: ([\d.]+)", usage)[1])
    if rate > RATE:
        raise RuntimeError("unexpected burn rate")
    return value


def launch(stage, family, tags):
    token = os.environ.get("HF_TOKEN") or os.environ["HUGGINGFACE_API_KEY"]
    files = [HERE/"track8b_gpu.py", HERE/"track8b_matched_trainer.py", *(PROMPTS/p for p in HASHES)]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert all(hashes[name] == sha for name, sha in HASHES.items())
    dest = OUT / stage / family
    dest.mkdir(parents=True, exist_ok=True)
    ledger = OUT / stage / "start.txt"
    before = meter(idle=True)
    if not ledger.exists():
        if stage == "G5" and before != 611.68:
            raise RuntimeError("unexpected opening balance")
        ledger.write_text(str(before))
    floor = max(FLOOR, float(ledger.read_text()) - CAP[stage])
    seconds = int((before - floor) * 3600 / RATE) - 105
    if seconds < 120:
        raise RuntimeError("insufficient budget")
    name = f"track8b-{stage.lower()}-{family}"
    cli = [*CLI, "--config", f"/tmp/{name}.json"]
    start = time.monotonic()
    def check(*cmd, timeout=90):
        return subprocess.check_output([*cli, *cmd], timeout=timeout, text=True, stderr=subprocess.STDOUT)

    def record(event, **row):
        with (dest/"events.jsonl").open("a") as fh:
            print(json.dumps(dict(event=event, elapsed_s=round(time.monotonic()-start, 3), **row)), file=fh)

    def stop_now(*_):
        raise TimeoutError("Colab cutoff")

    record("before", balance=before, hashes=hashes, timeout_s=seconds)
    proc = None
    signal.signal(signal.SIGTERM, stop_now)
    signal.signal(signal.SIGALRM, stop_now)
    signal.alarm(seconds)
    try:
        print(check("new", "-s", name, "--gpu", "A100", "--high-mem"), flush=True)
        record("assigned", balance=meter())
        for path in files:
            check("upload", "-s", name, str(path), f"/content/{path.name}")
        # Forward the child stream through Jupyter, checkpoint locally as each reply arrives.
        driver = f"""import os, subprocess, sys
env = dict(os.environ, HF_TOKEN={token!r}, HF_HUB_DISABLE_XET="1", TRACK8B_REMOTE="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HUB_DISABLE_PROGRESS_BARS="1")
p = subprocess.Popen([sys.executable, "-u", "/content/track8b_gpu.py", {family!r}, {stage!r}, {','.join(tags)!r}],
                     cwd="/content", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
assert p.wait() == 0
"""
        proc = subprocess.Popen([*cli, "exec", "-s", name, "--timeout", "0"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        proc.stdin.write(driver)
        proc.stdin.close()
        done = []
        for line in proc.stdout:
            line = line.replace(token, "[redacted]").strip()
            if not line.startswith("T8 "):
                if line:
                    print(line[:400], flush=True)
                continue
            row = json.loads(line[3:])
            event, tag = row.pop("event"), row.get("tag")
            if event == "reply":
                with (dest/f"{tag}.jsonl").open("a") as fh:
                    print(json.dumps(row), file=fh)
                continue
            if event in ("begin", "end"):
                row["balance"] = meter()
                if event == "begin":
                    (dest/f"{tag}.jsonl").write_text("")
                else:
                    assert len((dest/f"{tag}.jsonl").read_text().splitlines()) == 424
                    done.append(tag)
            print(event, str(row)[:350], flush=True)
            record(event, **row)
        if proc.wait() or done != tags:
            raise RuntimeError(f"incomplete run, finished {done}")
    except subprocess.CalledProcessError as exc:
        print(str(exc.output).replace(token, "[redacted]")[:600], flush=True)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if proc is not None and proc.poll() is None:
            proc.kill()
        for _ in range(3):
            try:
                print(check("stop", "-s", name, timeout=20), flush=True)
                break
            except (subprocess.SubprocessError, OSError):
                if "No active sessions" in subprocess.check_output([*CLI, "sessions"], text=True, timeout=10):
                    break
        after = meter(idle=True)
        record("after", balance=after, delta=round(before-after, 2))
        assert after >= floor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=CAP)
    parser.add_argument("family", choices=["gemma", "llama", "qwen"])
    args = parser.parse_args()
    if args.stage == "G5":
        assert args.family in ("gemma", "llama")
        tags = ["C2-42", TRUE+"-42"]
    else:
        gate = json.loads((OUT/"G5/gate.json").read_text())
        assert gate["passed"] is True
        if args.stage == "B":
            assert args.family == "qwen" and json.loads((OUT/"A/gate.json").read_text())["unlock_B"] is True
        else:
            assert args.family in ("gemma", "llama")
        tags = ["base"] + [f"{arm}-{seed}" for seed in SEEDS for arm in mt.ARMS]
    launch(args.stage, args.family, tags)


if __name__ == "__main__":
    main()
