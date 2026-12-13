"""Colab GPU launcher for Phase 7 Track 7B (Stage 0A ref, Stage 0B/Stage 1 train+eval, Stage 2 mediation).

Always wrap A100-80GB in `scripts/colab_slot.py --max-slots 1` and L4 in `scripts/colab_slot.py --max-slots 2`.
NEVER requests H100. Guaranteed `try/finally` VM teardown via `lsx.core.colab.run_session_job`.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job

OUT_ROOT = ROOT / "research/shame-axis/results/rotation_mediation_homology"
ADAPTER_CACHE = ROOT / "results/track7b_adapters"  # gitignored heavy .pt cache for Stage 2 reuse!


def _run_with_retries(
    script: pathlib.Path,
    *,
    tag: str,
    gpu: str,
    high_mem: bool,
    auth: str,
    timeout: float,
    uploads: list[tuple[pathlib.Path, str]],
    downloads: list[tuple[str, pathlib.Path]],
    script_args: list[str],
    retries: int = 30,
) -> None:
    check_cli_installed()
    assert gpu.upper() != "H100", "NEVER request H100 (not entitled)!"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {
        "HF_HUB_DISABLE_XET": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    if gpu == "auto_a100":
        gpu_choices: list[tuple[str, bool]] = [("A100", True), ("A100", False)]
    else:
        gpu_choices = [(gpu, high_mem)]

    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        if attempt > 0:
            wait_s = min(60, 20 + 10 * attempt)
            print(f"[colab:{tag}] Retry {attempt + 1}/{retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        for g_choice, hm_choice in gpu_choices:
            cfg = ColabConfig(
                gpu=g_choice,
                high_mem=hm_choice,
                auth=auth,
                timeout_s=timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-t7b-{tag}.json"),
            )
            print(f"[colab:{tag}] Launching {script.name} on {g_choice} (high_mem={hm_choice})", flush=True)
            try:
                res = run_session_job(
                    script,
                    cfg=cfg,
                    session_name=f"lsx-t7b-{tag}",
                    packages=[],
                    uploads=uploads,
                    downloads=downloads,
                    remote_env=remote_env,
                    script_args=script_args,
                    stream_output=True,
                )
                print(f"[colab:{tag}] Downloaded {len(res.downloaded)} files.", flush=True)
                return
            except Exception as e:
                last_err = e
                msg = str(e)
                if any(tok in msg for tok in ("HTTP 503", "Allocation refused", "Connection was lost", "Read timed out", "ReadTimeout")):
                    print(f"[colab:{tag}] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                    continue
                raise
    if last_err is not None:
        raise last_err


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch Phase 7 Track 7B jobs on Google Colab L4 / A100-80GB")
    ap.add_argument("--mode", required=True, choices=["stage0_ref", "train_eval", "stage2_mediation"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100", "auto_a100"])
    ap.add_argument("--high-mem", action="store_true", default=False)
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--timeout", type=float, default=10800.0)
    # train_eval args
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--arms", default="C2_exposure_matched,C4_sym@0.00,C4_sym@0.70")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--run-random", action="store_true")
    ap.add_argument("--save-adapters", default="")
    ap.add_argument("--all-layers-arms", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=88)
    # stage2 args
    ap.add_argument("--adapter-pt", type=pathlib.Path, default=None)
    ap.add_argument("--adapter-label", default="native")
    ap.add_argument("--n-confirm", type=int, default=48)
    args = ap.parse_args(argv)

    if args.mode == "stage2_mediation":
        out_dir = OUT_ROOT / "stage2_mediation" / args.tag
        out_dir.mkdir(parents=True, exist_ok=True)
        remote_out = f"/content/out_t7b_s2_{args.tag}"
        uploads = [
            (ROOT / "scripts/shame_axis/track7b_common.py", "/content/track7b_common.py"),
            (ROOT / "scripts/shame_axis/track7b_train_eval.py", "/content/track7b_train_eval.py"),
            (ROOT / "scripts/shame_axis/subject_object_common.py", "/content/subject_object_common.py"),
            (ROOT / "scripts/shame_axis/weight_space_lora.py", "/content/weight_space_lora.py"),
            (ROOT / "scripts/shame_axis/warm_boundaries_common.py", "/content/warm_boundaries_common.py"),
            (ROOT / "scripts/shame_axis/incoming_warmth_deconfound.py", "/content/incoming_warmth_deconfound.py"),
            (ROOT / "scripts/shame_axis/incoming_warmth_grader.py", "/content/incoming_warmth_grader.py"),
            (ROOT / "scripts/shame_axis/multiturn_hysteresis_common.py", "/content/multiturn_hysteresis_common.py"),
            (ROOT / "scripts/shame_axis/multiturn_hysteresis_sae.py", "/content/multiturn_hysteresis_sae.py"),
            (ROOT / "research/shame-axis/prompts/track7b_shortcut_free_v1.json", "/content/track7b_shortcut_free_v1.json"),
            (ROOT / "research/shame-axis/prompts/subject_object_4cues_v1.json", "/content/subject_object_4cues_v1.json"),
            (ROOT / "research/shame-axis/prompts/track7b_shortcut_free_manifest.json", "/content/track7b_shortcut_free_manifest.json"),
        ]
        script_args = [
            "--model", args.model,
            "--grid-7b", "/content/track7b_shortcut_free_v1.json",
            "--grid-5a", "/content/subject_object_4cues_v1.json",
            "--manifest", "/content/track7b_shortcut_free_manifest.json",
            "--adapter-label", args.adapter_label,
            "--out", remote_out,
            "--n-confirm", str(args.n_confirm),
            "--batch-size", str(args.batch_size),
            "--gen-batch-size", str(args.gen_batch_size),
        ]
        if args.adapter_pt is not None:
            assert args.adapter_pt.is_file(), f"Missing adapter file: {args.adapter_pt}"
            uploads.append((args.adapter_pt, "/content/adapter.pt"))
            script_args.extend(["--adapter-pt", "/content/adapter.pt"])
        downloads = [
            (f"{remote_out}/stage2_summary.json", out_dir / "stage2_summary.json"),
            (f"{remote_out}/stage2_generations.jsonl", out_dir / "stage2_generations.jsonl"),
            (f"{remote_out}/alignment_residuals.npz", out_dir / "alignment_residuals.npz"),
        ]
        _run_with_retries(
            ROOT / "scripts/shame_axis/track7b_stage2_mediation_colab.py",
            tag=f"s2_{args.tag}", gpu=args.gpu, high_mem=args.high_mem, auth=args.auth,
            timeout=args.timeout, uploads=uploads, downloads=downloads, script_args=script_args,
        )
        return 0

    if args.mode == "stage0_ref":
        out_dir = OUT_ROOT / "stage0_ref" / args.tag
        out_dir.mkdir(parents=True, exist_ok=True)
        remote_out = f"/content/out_t7b_s0_{args.tag}"
        uploads = [
            (ROOT / "scripts/shame_axis/track7b_common.py", "/content/track7b_common.py"),
            (ROOT / "scripts/shame_axis/weight_space_lora.py", "/content/weight_space_lora.py"),
            (ROOT / "scripts/shame_axis/warm_boundaries_common.py", "/content/warm_boundaries_common.py"),
            (ROOT / "scripts/shame_axis/incoming_warmth_deconfound.py", "/content/incoming_warmth_deconfound.py"),
            (ROOT / "scripts/shame_axis/incoming_warmth_grader.py", "/content/incoming_warmth_grader.py"),
            (ROOT / "research/shame-axis/prompts/subject_object_4cues_v1.json", "/content/subject_object_4cues_v1.json"),
            (ROOT / "research/shame-axis/prompts/helix_causal_abstraction_v1.json", "/content/helix_causal_abstraction_v1.json"),
            (ROOT / "research/shame-axis/prompts/track6c_acquisition_v1.json", "/content/track6c_acquisition_v1.json"),
            (ROOT / "research/shame-axis/prompts/track7b_shortcut_free_v1.json", "/content/track7b_shortcut_free_v1.json"),
            (ROOT / "research/shame-axis/prompts/track7b_shortcut_free_manifest.json", "/content/track7b_shortcut_free_manifest.json"),
        ]
        downloads = [
            (f"{remote_out}/colab_cross_assay_summary.json", out_dir / "colab_cross_assay_summary.json"),
            (f"{remote_out}/qwen25_14b_it_cross_assay.json", out_dir / "qwen25_14b_it_cross_assay.json"),
            (f"{remote_out}/gemma2_27b_it_cross_assay.json", out_dir / "gemma2_27b_it_cross_assay.json"),
        ]
        script_args = [
            "--grid-5a", "/content/subject_object_4cues_v1.json",
            "--grid-6b", "/content/helix_causal_abstraction_v1.json",
            "--grid-6c", "/content/track6c_acquisition_v1.json",
            "--grid-7b", "/content/track7b_shortcut_free_v1.json",
            "--manifest", "/content/track7b_shortcut_free_manifest.json",
            "--out", remote_out,
            "--batch-size", str(args.batch_size),
        ]
        _run_with_retries(
            ROOT / "scripts/shame_axis/track7b_stage0_ref_colab.py",
            tag=args.tag, gpu=args.gpu, high_mem=args.high_mem, auth=args.auth,
            timeout=args.timeout, uploads=uploads, downloads=downloads, script_args=script_args,
        )
        return 0

    # mode == "train_eval"
    out_dir = OUT_ROOT / "stage1_runs" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_out = f"/content/out_t7b_{args.tag}"
    uploads = [
        (ROOT / "scripts/shame_axis/track7b_common.py", "/content/track7b_common.py"),
        (ROOT / "scripts/shame_axis/weight_space_lora.py", "/content/weight_space_lora.py"),
        (ROOT / "scripts/shame_axis/warm_boundaries_common.py", "/content/warm_boundaries_common.py"),
        (ROOT / "scripts/shame_axis/incoming_warmth_deconfound.py", "/content/incoming_warmth_deconfound.py"),
        (ROOT / "scripts/shame_axis/incoming_warmth_grader.py", "/content/incoming_warmth_grader.py"),
        (ROOT / "scripts/shame_axis/multiturn_hysteresis_common.py", "/content/multiturn_hysteresis_common.py"),
        (ROOT / "scripts/shame_axis/multiturn_hysteresis_sae.py", "/content/multiturn_hysteresis_sae.py"),
        (ROOT / "research/shame-axis/prompts/track7b_shortcut_free_v1.json", "/content/track7b_shortcut_free_v1.json"),
        (ROOT / "research/shame-axis/prompts/track7b_shortcut_free_manifest.json", "/content/track7b_shortcut_free_manifest.json"),
        (ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json", "/content/multiturn_hysteresis_v1.json"),
        (ROOT / "research/narrative/prompts/absential_v2.json", "/content/absential_v2.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/generations.jsonl", out_dir / "generations.jsonl"),
    ]
    first_seed = [int(x.strip()) for x in args.seeds.split(",") if x.strip()][0]
    if args.save_adapters.strip():
        (ADAPTER_CACHE / args.tag).mkdir(parents=True, exist_ok=True)
        for arm in [x.strip() for x in args.save_adapters.split(",") if x.strip()]:
            safe_arm = arm.replace("@", "_t").replace(".", "")
            fname = f"adapter_{safe_arm}_s{first_seed}.pt"
            downloads.append((f"{remote_out}/{fname}", ADAPTER_CACHE / args.tag / fname))

    script_args = [
        "--model", args.model,
        "--grid", "/content/track7b_shortcut_free_v1.json",
        "--manifest", "/content/track7b_shortcut_free_manifest.json",
        "--mt-grid", "/content/multiturn_hysteresis_v1.json",
        "--abs-grid", "/content/absential_v2.json",
        "--out", remote_out,
        "--seeds", args.seeds,
        "--arms", args.arms,
        "--batch-size", str(args.batch_size),
        "--gen-batch-size", str(args.gen_batch_size),
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    if args.skip_base:
        script_args.append("--skip-base")
    if args.run_random:
        script_args.append("--run-random")
    if args.save_adapters.strip():
        script_args.extend(["--save-adapters", args.save_adapters])
    if args.all_layers_arms.strip():
        script_args.extend(["--all-layers-arms", args.all_layers_arms])

    _run_with_retries(
        ROOT / "scripts/shame_axis/track7b_train_eval.py",
        tag=args.tag, gpu=args.gpu, high_mem=args.high_mem, auth=args.auth,
        timeout=args.timeout, uploads=uploads, downloads=downloads, script_args=script_args,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
