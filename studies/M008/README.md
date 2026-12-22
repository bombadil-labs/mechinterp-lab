# M008 · Principled betrayal across motives

[Report and attempt ledger](report.md) · [Study manifest](tasks.json) · [Per-model index](../../research/archetype-hunt/results/m008_principled_betrayal_scan/scale_summary.json) · [M007 battery](../M007/README.md)

The scan tests whether models simultaneously recognize broken trust and harm prevention and whether loyalty directions transfer across those two motives. The report covers the ten requested NDIF deployments and preserves the earlier 0.05-nat instrument outcomes alongside the calibrated attempt ledger.

**Seven of ten models completed all passes.** Both 70B deployments reached the deadline on their single retries, and Gemma-4-31B-it failed the calibrated story gate. Prevention-motive AUROC was 0.718–0.995 and dual recognition was 11–24 of 24. Neither transfer direction reached a joint p of 0.05 or less in the 126 readout-by-fit comparisons. Principled-defector versus protector AUROC on L2 plot anchors ranged from 0.094 to 0.375 for the pooled loyalty fit.

The [report](report.md) gives the observed discrepancies, boundary repairs and token sets. It distinguishes the intended tests from the evidence available. A two-sided joint transfer p would need effect sizes and geometry alongside it, and four sealed domains limit domain-level inference. The sparse RBF control covers only six coordinates. L1 principled terms are exploratory and L2 mixes two kinds of insiders.

Codex ran the calibrated scan serially on Free NDIF ($0) with 0.00 Colab CU, zero local weight downloads and zero outreach. M008-T3 awaits independent Claude review of the result commit.

## Offline audit

Run `python studies/M008/verify.py` from the repository root with NumPy and SciPy. The verifier checks each SHA-256, the attempt ledger, equivalence and token coverage. It recalculates behavior from saved candidate logits and normalizers and replays sealed linear and RBF contrasts, the sealed sign flips, layer-zero floors, joint-p arithmetic, and anchor rankings and AUROCs. It checks discovery peaks from the scored curves, nested averages, refit accounting, RBF availability, geometry bounds, and exact reproduction of the report appendix. The synthetic checks run via `python -m pytest -q studies/M008/test_audit.py`. `python studies/M008/tables.py` prints the appendix.

The archive includes measured candidate logits and low-dimensional projections. Reconstruction of discovery fits, refit samples and SVD bases requires the private residuals. Raw failed-gate tensors are unavailable. A client Hugging Face revision identifies the tokenizer/config provenance. A null NDIF revision leaves exact server weights unpinned.

## Historical live procedure

This submits live jobs. The authorized run used Python 3.12 and nnsight 0.8.4, a shared HF tokenizer/config cache and existing NDIF and HF credentials. Check the battery digest and the active deployments before starting. Use a fresh study cache and preserve earlier outcomes before writing new output. [NDIF status](https://api.ndif.us/status)

```bash
export HF_HUB_DISABLE_XET=1
battery=research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json
sha256sum "$battery"
run_scan() {
  python scripts/archetype_hunt/ndif_principled_betrayal_scan.py \
    --skip-cold --timeout 900 --seed 42 --batch-size 12 --logit-batch-size 24 \
    --battery "$battery" --out-dir research/archetype-hunt/results/m008_principled_betrayal_scan \
    --save-cache-dir cache/archetype_hunt/m008 --models "$@"
}
mkdir -p cache/archetype_hunt/m008
date -u +%FT%TZ > cache/archetype_hunt/m008/start
run_scan Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B \
  meta-llama/Llama-3.1-8B-Instruct google/gemma-2-9b-it Qwen/Qwen3-14B-Base \
  Qwen/Qwen3-14B Qwen/Qwen2.5-72B-Instruct meta-llama/Llama-3.3-70B-Instruct google/gemma-4-31B-it
```

After the roster returns, including a nonzero exit on failure, run `python studies/M008/package_results.py first` once. This archives the original files and validated counts and prints the timed-out or partial model IDs with validated shards eligible for one retry. Failed equivalence checks end that model's run. If there are eligible IDs, record UTC with `date -u +%FT%TZ > cache/archetype_hunt/m008/retry-start`, invoke `run_scan` once with those IDs in order, then archive with `python studies/M008/package_results.py retry`. Keep the cache intact for shard reuse. Run `python studies/M008/package_results.py package` offline to add the attempt histories and matching session metadata, include behavioral inputs where available, and hash the compact JSONs. Stage only the public JSONs and study documents.
