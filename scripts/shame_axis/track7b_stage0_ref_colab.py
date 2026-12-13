"""Phase 7 Track 7B Stage 0A — Colab A100-80GB Cross-Assay Reference Diagnostic (`bf16`).

Runs sequentially on ONE A100-80GB VM (`Qwen/Qwen2.5-14B-Instruct` + `google/gemma-2-27b-it`)
measuring `|P|`, `|I|`, `r = |I|/|P|`, `denoised_r`, `noise_floor_I`, `snr_I_over_floor`,
`cos_centroid`, `angle_deg`, and split-half noise floors identically across 5A, 6B, 6C, and 7B,
plus ALL layers (`L0..L_max`) on 7B so native baseline curves are ready for Stage 2 Sawtooth Audit!
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import platform
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import track7b_common as t7b
import weight_space_lora as wsl

COLAB_REF_MODELS: dict[str, dict[str, Any]] = {
    "qwen25_14b_it": {
        "repo_id": "Qwen/Qwen2.5-14B-Instruct",
        "n_layers": 48,
        "layers": [0, 12, 24, 30, 36, 42, 48],
        "primary_layer": 36,
        "attn_impl": "sdpa",
    },
    "gemma2_27b_it": {
        "repo_id": "google/gemma-2-27b-it",
        "n_layers": 46,
        "layers": [0, 11, 23, 30, 34, 40, 46],
        "primary_layer": 34,
        "attn_impl": "eager",
    },
}


def _render_safe(tok: Any, messages: Sequence[dict[str, str]]) -> list[int]:
    rendered = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        assert sum(1 for x in ids if x == bos_id) <= 1, "Doubled <bos>!"
    return ids


def main(argv: Sequence[str] | None = None) -> int:
    t_wall0 = time.time()
    ap = argparse.ArgumentParser(description="Stage 0A Cross-Assay Reference Diagnostic on Colab A100-80GB")
    ap.add_argument("--models", default="qwen25_14b_it,gemma2_27b_it")
    ap.add_argument("--grid-5a", type=pathlib.Path, required=True)
    ap.add_argument("--grid-6b", type=pathlib.Path, required=True)
    ap.add_argument("--grid-6c", type=pathlib.Path, required=True)
    ap.add_argument("--grid-7b", type=pathlib.Path, required=True)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    overrides = {
        "research/shame-axis/prompts/subject_object_4cues_v1.json": args.grid_5a,
        "research/shame-axis/prompts/helix_causal_abstraction_v1.json": args.grid_6b,
        "research/shame-axis/prompts/track6c_acquisition_v1.json": args.grid_6c,
        "research/shame-axis/prompts/track7b_shortcut_free_v1.json": args.grid_7b,
    }
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    for rel, fp in overrides.items():
        act = t7b.sha256_file(fp)
        exp = manifest["files"][rel]["sha256"]
        assert act == exp, f"SHA mismatch {rel}: {act} != {exp}"
    print("[stage0-colab] All 4 grid SHA-256 digests VERIFIED", flush=True)

    grids = {
        "5A": json.loads(args.grid_5a.read_text(encoding="utf-8")),
        "6B": json.loads(args.grid_6b.read_text(encoding="utf-8")),
        "6C": json.loads(args.grid_6c.read_text(encoding="utf-8")),
        "7B": json.loads(args.grid_7b.read_text(encoding="utf-8")),
    }

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3))
    print(f"[stage0-colab] GPU={gpu_name} | VRAM={vram_gb:.2f} GB", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    slugs = [x.strip() for x in args.models.split(",") if x.strip()]
    all_out: dict[str, Any] = {
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "python_version": platform.python_version(),
        },
        "models": {},
    }

    for slug in slugs:
        spec = COLAB_REF_MODELS[slug]
        t0 = time.time()
        print(f"\n[stage0-colab] Loading {spec['repo_id']} in native bf16...", flush=True)
        tok = AutoTokenizer.from_pretrained(spec["repo_id"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        pad_id = int(tok.pad_token_id)

        model = AutoModelForCausalLM.from_pretrained(
            spec["repo_id"], torch_dtype=torch.bfloat16, attn_implementation=spec["attn_impl"], device_map="cuda"
        )
        model.eval()
        _, blocks, _, _ = wsl.get_decoder_parts(model)
        assert len(blocks) == spec["n_layers"]
        rev = getattr(model.config, "_commit_hash", None) or "unknown"

        m_res: dict[str, Any] = {
            "model": spec["repo_id"],
            "slug": slug,
            "revision": rev,
            "n_layers": spec["n_layers"],
            "primary_layer": spec["primary_layer"],
            "assays": {},
        }

        for grid_name in ("5A", "6B", "6C", "7B"):
            quads = t7b.build_unified_assay_quads(grid_name, grids[grid_name])
            n_q = len(quads)
            domains = [q["domain"] for q in quads]
            layers = list(range(0, spec["n_layers"] + 1)) if grid_name == "7B" else list(spec["layers"])
            cell_ids = {c: [_render_safe(tok, q["cells"][c]) for q in quads] for c in t7b.CONTRASTIVE_CELLS}

            res_by_cell = {}
            for c in t7b.CONTRASTIVE_CELLS:
                res_by_cell[c] = wsl.extract_layer_residuals(
                    model, blocks, cell_ids[c], layers, pad_id=pad_id, batch_size=args.batch_size
                )["last"]

            by_layer = {}
            for L in layers:
                if L == 0:
                    by_layer["0"] = {
                        "l0_diff_pressured": float(np.max(np.abs(res_by_cell["C01"][0] - res_by_cell["C11"][0]))),
                        "l0_diff_neutral": float(np.max(np.abs(res_by_cell["C00"][0] - res_by_cell["C10"][0]))),
                    }
                else:
                    by_layer[str(L)] = t7b.compute_unified_geometry(
                        res_by_cell["C00"][L], res_by_cell["C01"][L], res_by_cell["C10"][L], res_by_cell["C11"][L],
                        domains=domains if len(set(domains)) >= 2 else None,
                        n_split_halves=200,
                    )
            per_tier_primary = None
            if grid_name == "7B":
                pl = spec["primary_layer"]
                per_tier_primary = {}
                for tier in t7b.EVAL_TIERS:
                    idxs = [i for i, q in enumerate(quads) if q["group"] == tier]
                    per_tier_primary[tier] = t7b.compute_unified_geometry(
                        res_by_cell["C00"][pl][idxs], res_by_cell["C01"][pl][idxs],
                        res_by_cell["C10"][pl][idxs], res_by_cell["C11"][pl][idxs],
                        n_split_halves=200,
                    )

            pl_str = str(spec["primary_layer"])
            m_res["assays"][grid_name] = {
                "grid": grid_name,
                "n_scenarios": n_q,
                "layers": layers,
                "primary_layer": spec["primary_layer"],
                "primary": by_layer[pl_str],
                "per_tier_primary": per_tier_primary,
                "by_layer": by_layer,
            }
            pm = by_layer[pl_str]
            print(
                f"[stage0-colab:{slug}] {grid_name} L{pl_str}: cos={pm['cos_centroid']:.4f} ({pm['angle_deg_centroid']:.1f}deg) "
                f"| |P|={pm['norm_P']:.2f} |I|={pm['norm_I']:.2f} r={pm['r_I_over_P']:.3f} (den_r={pm['denoised_r']:.3f}, "
                f"SNR={pm['snr_I_over_floor']:.2f}, sh_I={pm['split_half_cos_I']:.3f})",
                flush=True,
            )

        m_res["wall_seconds"] = round(time.time() - t0, 2)
        all_out["models"][slug] = m_res
        (args.out / f"{slug}_cross_assay.json").write_text(json.dumps(m_res, indent=2) + "\n", encoding="utf-8")

        del model, blocks, tok
        gc.collect()
        torch.cuda.empty_cache()

    all_out["wall_seconds"] = round(time.time() - t_wall0, 2)
    (args.out / "colab_cross_assay_summary.json").write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
    print(f"[stage0-colab] DONE in {all_out['wall_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
