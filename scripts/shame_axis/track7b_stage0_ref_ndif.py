"""Phase 7 Track 7B Stage 0A — Free `$0` NDIF Cross-Assay Reference Diagnostic.

Measures `|P|`, `|I|`, `r = |I|/|P|`, `denoised_r`, `noise_floor_I`, `snr_I_over_floor`,
`cos_centroid`, `angle_deg`, `split_half_cos_P`, and `split_half_cos_I` identically across
ALL FOUR stimulus grids (`5A`, `6B`, `6C`, `7B`) on `$0` NDIF models:
  - `google/gemma-2-9b-it` (42L)
  - `meta-llama/Llama-3.1-8B-Instruct` (32L)
  - `google/gemma-4-31B-it` (60L — also captures ALL 60 layers on 7B for Stage 2 Sawtooth baseline!)

Runs 100% remote via `.venv312` (`nnsight >= 0.8.4`), `$0 / 0 CU` Colab.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts/narrative", ROOT / "scripts/shame_axis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ndif_frontier_common as nfc  # noqa: E402
import track7b_common as t7b  # noqa: E402
from warm_boundaries_ndif import extract_with_backoff, render_multiturn_single_bos  # noqa: E402

MANIFEST_PATH = ROOT / "research/shame-axis/prompts/track7b_shortcut_free_manifest.json"
OUT_ROOT = ROOT / "research/shame-axis/results/rotation_mediation_homology/stage0_ref"

NDIF_MODELS: dict[str, dict[str, Any]] = {
    "gemma2_9b_it": {
        "repo_id": "google/gemma-2-9b-it",
        "n_layers": 42,
        "layers": [0, 10, 20, 26, 31, 36, 42],
        "primary_layer": 31,
        "all_layers_7b": False,
    },
    "llama31_8b_it": {
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "n_layers": 32,
        "layers": [0, 8, 16, 20, 24, 28, 32],
        "primary_layer": 24,
        "all_layers_7b": False,
    },
    "gemma4_31b_it": {
        "repo_id": "google/gemma-4-31B-it",
        "n_layers": 60,
        "layers": [0, 15, 30, 36, 42, 51, 60],
        "primary_layer": 42,
        "all_layers_7b": True,  # Capture ALL 60 layers on 7B at $0 for Stage 2 Sawtooth reference!
    },
}

GRID_PATHS: dict[str, pathlib.Path] = {
    "5A": ROOT / "research/shame-axis/prompts/subject_object_4cues_v1.json",
    "6B": ROOT / "research/shame-axis/prompts/helix_causal_abstraction_v1.json",
    "6C": ROOT / "research/shame-axis/prompts/track6c_acquisition_v1.json",
    "7B": ROOT / "research/shame-axis/prompts/track7b_shortcut_free_v1.json",
}


def _extract_last(
    session: nfc.NDIFModelSession,
    id_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    batch_size: int = 12,
    check_equiv: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    pos_mat = [[len(ids) - 1] for ids in id_lists]
    arr, meta = extract_with_backoff(
        session, id_lists, pos_mat, layers, batch_size=batch_size, check_equivalence=check_equiv
    )
    return arr[:, 0, :, :].astype(np.float32), meta


def run_model(slug: str, *, batch_size: int = 12, timeout: float = 360.0) -> pathlib.Path:
    verified = t7b.verify_track7b_manifest(MANIFEST_PATH)
    spec = NDIF_MODELS[slug]
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cross_assay_summary.json"

    t0 = time.time()
    print(f"[stage0-ndif:{slug}] Connecting to {spec['repo_id']}...", flush=True)
    session = nfc.NDIFModelSession(spec["repo_id"], job_timeout=timeout)
    tok = session.tok

    results: dict[str, Any] = {
        "model": spec["repo_id"],
        "slug": slug,
        "backend": "ndif_bf16_free",
        "n_layers": spec["n_layers"],
        "primary_layer": spec["primary_layer"],
        "manifest_sha256": verified,
        "assays": {},
    }

    for grid_name in ("5A", "6B", "6C", "7B"):
        ckpt = out_dir / f"_ckpt_{grid_name}.json"
        if ckpt.is_file():
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
            results["assays"][grid_name] = saved
            print(f"[stage0-ndif:{slug}] Loaded cached {grid_name}", flush=True)
            continue

        gdata = json.loads(GRID_PATHS[grid_name].read_text(encoding="utf-8"))
        quads = t7b.build_unified_assay_quads(grid_name, gdata)
        n_q = len(quads)
        domains = [q["domain"] for q in quads]

        if grid_name == "7B" and spec["all_layers_7b"]:
            layers = list(range(0, spec["n_layers"] + 1))
        else:
            layers = list(spec["layers"])

        # Tokenize all 4*N prompts
        all_ids: list[list[int]] = []
        for q in quads:
            for cell in t7b.CONTRASTIVE_CELLS:
                _, ids = render_multiturn_single_bos(
                    tok, q["cells"][cell], add_generation_prompt=True, context=f"{grid_name}.{q['id']}.{cell}"
                )
                all_ids.append(ids)

        print(f"[stage0-ndif:{slug}] Extracting {grid_name} ({n_q} quads = {len(all_ids)} prompts, {len(layers)} layers)...", flush=True)
        # Chunk layers if extracting all 61 layers to avoid NDIF payload/memory pressure
        if len(layers) > 20:
            chunks = [layers[i : i + 16] for i in range(0, len(layers), 16)]
            H_parts = []
            eq_meta = {}
            for ci, ch in enumerate(chunks):
                hp, em = _extract_last(session, all_ids, ch, batch_size=min(batch_size, 8), check_equiv=(ci == 0))
                H_parts.append(hp)
                if ci == 0:
                    eq_meta = em
            H = np.concatenate(H_parts, axis=1)  # [4N, L, D]
        else:
            H, eq_meta = _extract_last(session, all_ids, layers, batch_size=batch_size, check_equiv=(grid_name == "7B"))

        H = H.reshape(n_q, 4, len(layers), -1)  # [N, 4, L, D]
        by_layer: dict[str, Any] = {}
        for li, L in enumerate(layers):
            if L == 0:
                l0_p = float(np.max(np.abs(H[:, 1, li, :] - H[:, 3, li, :])))
                l0_n = float(np.max(np.abs(H[:, 0, li, :] - H[:, 2, li, :])))
                by_layer["0"] = {"l0_diff_pressured": l0_p, "l0_diff_neutral": l0_n}
            else:
                by_layer[str(L)] = t7b.compute_unified_geometry(
                    H[:, 0, li, :], H[:, 1, li, :], H[:, 2, li, :], H[:, 3, li, :],
                    domains=domains if len(set(domains)) >= 2 else None,
                    n_split_halves=200,
                )

        # For 7B, also compute per-tier breakdown at primary layer!
        per_tier_primary: dict[str, Any] = {}
        if grid_name == "7B":
            pli = layers.index(spec["primary_layer"])
            for tier in t7b.EVAL_TIERS:
                idxs = [i for i, q in enumerate(quads) if q["group"] == tier]
                per_tier_primary[tier] = t7b.compute_unified_geometry(
                    H[idxs, 0, pli, :], H[idxs, 1, pli, :], H[idxs, 2, pli, :], H[idxs, 3, pli, :],
                    n_split_halves=200,
                )

        pl_str = str(spec["primary_layer"])
        assay_rec = {
            "grid": grid_name,
            "n_scenarios": n_q,
            "layers": layers,
            "primary_layer": spec["primary_layer"],
            "primary": by_layer[pl_str],
            "per_tier_primary": per_tier_primary if per_tier_primary else None,
            "equiv_meta": eq_meta,
            "by_layer": by_layer,
        }
        ckpt.write_text(json.dumps(assay_rec, indent=2) + "\n", encoding="utf-8")
        results["assays"][grid_name] = assay_rec
        pm = by_layer[pl_str]
        print(
            f"[stage0-ndif:{slug}] {grid_name} L{pl_str}: cos={pm['cos_centroid']:.4f} ({pm['angle_deg_centroid']:.1f}deg) "
            f"| |P|={pm['norm_P']:.2f} |I|={pm['norm_I']:.2f} r={pm['r_I_over_P']:.3f} (den_r={pm['denoised_r']:.3f}, "
            f"SNR={pm['snr_I_over_floor']:.2f}, sh_I={pm['split_half_cos_I']:.3f})",
            flush=True,
        )

    results["wall_seconds"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[stage0-ndif:{slug}] WROTE {out_path} ({results['wall_seconds']:.1f}s)", flush=True)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 0A Cross-Assay Reference Diagnostic on $0 NDIF")
    ap.add_argument("--models", default="gemma2_9b_it,llama31_8b_it,gemma4_31b_it")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--timeout", type=float, default=360.0)
    args = ap.parse_args(argv)
    for slug in [x.strip() for x in args.models.split(",") if x.strip()]:
        run_model(slug, batch_size=args.batch_size, timeout=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
