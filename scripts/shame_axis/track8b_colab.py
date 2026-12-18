"""Track 8B account-metered Colab launcher.

python scripts/colab_slot.py --max-slots 2 -- python scripts/shame_axis/track8b_colab.py G5 gemma --gpu L4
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
import time
from pathlib import Path

from track8b_gpu import HASHES, SEEDS, TRUE, mt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROMPTS = ROOT / "research/shame-axis/prompts"
OUT = ROOT / "cache/track8b"
CLI = ["colab", "--auth", "adc"]
OPENING = 605.83
PHASE_OPENING = 611.68
PILOT_TAGS = ("C2-42", TRUE+"-42")
CAP = {"G5": 4.5, "A": 65, "B": 44}
RATES = {"A100": 13.10, "L4": 2.73}
FLOOR = 496.68


def meter(idle=False, max_rate=13.10):
    if idle:
        sessions = subprocess.check_output([*CLI, "sessions"], text=True, timeout=20)
        print(sessions.strip())
    usage = subprocess.check_output([*CLI, "usage"], text=True, timeout=20)
    print(usage.strip(), flush=True)
    if idle and ("No active sessions" not in sessions or "Active assignments: 0" not in usage):
        raise RuntimeError("account not idle")
    value = float(re.search(r"Current balance: ([\d.]+)", usage)[1])
    rate = float(re.search(r"Usage rate: ([\d.]+)", usage)[1])
    if rate > max_rate:
        raise RuntimeError("unexpected burn rate")
    return value


def launch(stage, family, tags, gpu, *, standard_ram=False):
    token = os.environ.get("HF_TOKEN") or os.environ["HUGGINGFACE_API_KEY"]
    files = [HERE/"track8b_gpu.py", HERE/"track8b_matched_trainer.py", *(PROMPTS/p for p in HASHES)]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert all(hashes[name] == sha for name, sha in HASHES.items())
    dest = OUT / stage / family
    dest.mkdir(parents=True, exist_ok=True)
    log = dest / "events.jsonl"
    if stage == "A":
        # The two Gemma fits already exist under G5. Grade and analyze them in place.
        pilot = json.loads((OUT/"G5/gate.json").read_text())["pilots"]["gemma"]
        if hashes != pilot["hashes"]:
            raise RuntimeError("G5 manifest mismatch")
        if family == "gemma":
            for tag in PILOT_TAGS:
                path = OUT/"G5"/family/(tag+".jsonl")
                if hashlib.sha256(path.read_bytes()).hexdigest() != pilot["runs"][tag]["sha256"]:
                    raise RuntimeError("G5 reply checksum mismatch")
            tags = [tag for tag in tags if tag not in PILOT_TAGS]
    if log.exists():
        history = [json.loads(line) for line in log.read_text().splitlines()]
        finished = {r["tag"] for r in history if r["event"] == "end"}
        # Refuse to mix completed runs from different worker or data manifests.
        last = None
        for row in history:
            if row["event"] == "before":
                last = row["hashes"]
            elif row["event"] == "end" and last != hashes:
                raise RuntimeError("completed jobs have a different manifest")
        tags = [tag for tag in tags if tag not in finished]
        if not tags:
            print("All requested runs already checkpointed")
            return
    ledger = OUT / stage / "start.txt"
    before = meter(idle=True)
    if not ledger.exists():
        if stage == "G5" and before != OPENING:
            raise RuntimeError("unexpected opening balance")
        ledger.write_text(str(before))
    opening = float(ledger.read_text())
    if stage == "G5" and opening != OPENING:
        raise RuntimeError("archive the old G5 ledger before starting v2")
    floor = max(FLOOR, opening - CAP[stage])
    seconds = int((before - floor) * 3600 / RATES[gpu]) - 105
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

    record("before", balance=before, hashes=hashes, timeout_s=seconds, gpu=gpu, high_mem=gpu == "A100" and not standard_ram)
    proc = None
    signal.signal(signal.SIGTERM, stop_now)
    signal.signal(signal.SIGALRM, stop_now)
    signal.alarm(seconds)
    try:
        flags = ["--high-mem"] if gpu == "A100" and not standard_ram else []
        print(check("new", "-s", name, "--gpu", gpu, *flags, timeout=300), flush=True)
        record("assigned", balance=meter(max_rate=RATES[gpu]), rate=RATES[gpu])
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
            if line == "RuntimeError: Connection was lost.":
                # The CLI can leave its reader thread alive after the transport fails.
                record("connection_lost", completed=done)
                raise ConnectionError("Colab output stream was lost")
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
                row["balance"] = meter(max_rate=RATES[gpu])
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
        details = str(exc.output).replace(token, "[redacted]")
        record("cli_error", command=exc.cmd[5], http_503="HTTP 503" in details)
        print(details[:600], flush=True)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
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
    parser.add_argument("--gpu", choices=RATES, default="L4")
    parser.add_argument("--standard-ram", action="store_true", help="Request A100 without high host RAM")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with assertions enabled")
    if (args.stage == "B") != (args.family == "qwen"):
        parser.error("Stage B is Qwen only, G5 and Stage A are Gemma or Llama")
    if args.stage == "G5":
        tags = list(PILOT_TAGS)
    else:
        gate = json.loads((OUT/"G5/gate.json").read_text())
        if gate["passed"] is not True:
            parser.error("G5 has not passed")
        if args.stage == "B":
            if json.loads((OUT/"A/gate.json").read_text())["unlock_B"] is not True:
                parser.error("Stage A did not unlock Stage B")
        else:
            pilot = gate["pilots"].get(args.family, gate["pilots"]["gemma"])
            if pilot["rate"] != RATES[args.gpu]:
                parser.error("Stage A must use the priced GPU")
        tags = ["base"] + [f"{arm}-{seed}" for seed in SEEDS for arm in mt.ARMS]
    if args.family == "qwen" and args.gpu != "A100":
        parser.error("14B requires A100")
    launch(args.stage, args.family, tags, args.gpu, standard_ram=args.standard_ram)


if __name__ == "__main__":
    main()
