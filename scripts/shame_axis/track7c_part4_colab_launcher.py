"""Google Colab L4 launcher for Phase 7 Track 7C Part 4 (`Gemma-2-9B-it` & `Llama-3.1-8B-Instruct`).

ALWAYS invoke through `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \
      python scripts/shame_axis/track7c_part4_colab_launcher.py --model google/gemma-2-9b-it --gpu L4

Hard guardrails:
  - Only allows `--gpu L4` or `--gpu A100` (NEVER H100!).
  - Strict `try/finally` VM unassign via `lsx.core.colab.run_session_job` -> 0 leaked VMs.
  - Records exact pre/post CU balance for the primary note's CU ledger.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job, sessions, usage

MODEL_SHORT = {
    "google/gemma-2-9b-it": "gemma2_9b_it",
    "meta-llama/Llama-3.1-8B-Instruct": "llama31_8b_it",
}


def resolve_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    if token.strip():
        return token.strip()
    try:
        proc = subprocess.run(
            ["bash", "-ic", 'printf "%s" "${HF_TOKEN:-${HUGGINGFACE_API_KEY:-}}"'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_SHORT.keys()))
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args(argv)

    check_cli_installed()
    short = MODEL_SHORT[args.model]
    out_dir = ROOT / "research/shame-axis/results/track7c_v1/part4_colab" / short
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary_part4.json").is_file():
        print(f"[colab-7c:{short}] Already completed at {out_dir / 'summary_part4.json'}; skipping.", flush=True)
        return 0

    judge_grid = ROOT / "research/shame-axis/prompts/track7c_judge_factorial_v1.json"
    react_grid = ROOT / "research/shame-axis/prompts/track7c_reactance_factorial_v1.json"
    grid_5a = ROOT / "research/shame-axis/prompts/subject_object_4cues_v1.json"
    for p in (judge_grid, react_grid, grid_5a):
        assert p.is_file(), f"Missing frozen grid: {p}"

    hf_token = resolve_hf_token()
    remote_env = {
        "HF_HUB_DISABLE_XET": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    remote_out = f"/content/out_7c_p4_{short}"
    uploads = [
        (ROOT / "scripts/shame_axis/track7c_common.py", "/content/track7c_common.py"),
        (ROOT / "scripts/shame_axis/subject_object_common.py", "/content/subject_object_common.py"),
        (judge_grid, "/content/track7c_judge_factorial_v1.json"),
        (react_grid, "/content/track7c_reactance_factorial_v1.json"),
        (grid_5a, "/content/subject_object_4cues_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary_part4.json", out_dir / "summary_part4.json"),
        (f"{remote_out}/generations_part4b.jsonl", out_dir / "generations_part4b.jsonl"),
    ]
    script_args = [
        "--model", args.model,
        "--judge-grid", "/content/track7c_judge_factorial_v1.json",
        "--react-grid", "/content/track7c_reactance_factorial_v1.json",
        "--grid-5a", "/content/subject_object_4cues_v1.json",
        "--out-dir", remote_out,
    ]

    print(f"[colab-7c:{short}] Pre-run usage:\n{usage()}", flush=True)
    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            time.sleep(25 * attempt)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-7c-{short}.json"),
        )
        print(f"[colab-7c:{short}] Launching on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                ROOT / "scripts/shame_axis/track7c_part4_colab.py",
                cfg=cfg,
                session_name=f"lsx-7c-{short}",
                packages=(),
                uploads=uploads,
                downloads=downloads,
                remote_env=remote_env,
                script_args=script_args,
                stream_output=True,
            )
            break
        except Exception as e:
            last_err = e
            msg = str(e)
            if any(tok in msg for tok in ("HTTP 503", "Allocation refused", "Connection was lost", "Read timed out", "ReadTimeout")):
                print(f"[colab-7c:{short}] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise

    print(f"[colab-7c:{short}] Post-run usage:\n{usage()}", flush=True)
    print(f"[colab-7c:{short}] Active sessions:\n{sessions()}", flush=True)
    if res is None and last_err is not None:
        raise last_err
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
