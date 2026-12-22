# M008 · Principled betrayal across motives

[Report and attempt ledger](report.md) · [Study manifest](tasks.json) · [Per-model index](../../research/archetype-hunt/results/m008_principled_betrayal_scan/scale_summary.json) · [M007 battery](../M007/README.md)

**No model completed the scan.** Nine models exceeded the 0.05-nat batch equivalence limit on story log probabilities. Gemma-4-31B also missed the residual cosine threshold. Llama-3.3-70B timed out twice. All ten were HOT, none were skipped, and no batch was validated. These are instrument outcomes. They leave dual recognition, act-word preferences, cross-valence transfer, five-class anchor rankings and both Base/Instruct comparisons unresolved.

The [report](report.md) gives the observed discrepancies, boundary repairs and token sets. It distinguishes the intended tests from the evidence available. A two-sided joint transfer p would need effect sizes and geometry alongside it, and four sealed domains limit domain-level inference. The sparse RBF control covers only six coordinates. L1 principled terms are exploratory and L2 mixes two kinds of insiders.

Codex ran the scan serially on free NDIF ($0) with 0.00 Colab CU, no local weight downloads and no outreach. M008-T3 awaits independent Claude review of the result commit. The engine, battery and claim ledger are unchanged.

## Offline audit

Run `python studies/M008/verify.py` from the repository root with NumPy and SciPy. The verifier checks the manifest and file hashes, attempt order, validation gates, token sets, and exact report tables. When scores exist it also checks behavioral scores from saved logits, discovery peak choices from curves, nested averages, sealed and floor scores, permutation accounting, joint p-values, RBF availability, geometry bounds, and anchor rankings. Here those branches run only in the separate synthetic tests (`python -m pytest -q studies/M008/test_audit.py`). `python studies/M008/tables.py` prints the appendix.

No hidden states, logits or weights are included. The engine stopped before saving any valid shards. A failed check can be verified against the reported discrepancy, but raw remote tensors cannot be reconstructed. A client HF revision does not establish the exact server weights when the NDIF model key has a null revision.

## Historical live procedure

This submits live jobs. The authorized run used Python 3.12 and nnsight 0.8.4, a shared HF tokenizer/config cache, existing NDIF and HF credentials, and no dispatch of local weights. Check the battery digest and <https://api.ndif.us/status> before starting. Start with an empty study cache.

```bash
export HF_HUB_DISABLE_XET=1
battery=research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json
sha256sum "$battery"
run_scan() {
  python scripts/archetype_hunt/ndif_principled_betrayal_scan.py \
    --skip-cold --timeout 900 --seed 42 --batch-size 16 --logit-batch-size 24 \
    --battery "$battery" --out-dir research/archetype-hunt/results/m008_principled_betrayal_scan \
    --save-cache-dir cache/archetype_hunt/m008 --models "$@"
}
mkdir -p cache/archetype_hunt/m008
date -u +%FT%TZ > cache/archetype_hunt/m008/start
run_scan Qwen/Qwen2.5-72B-Instruct meta-llama/Llama-3.3-70B-Instruct google/gemma-4-31B-it \
  Qwen/Qwen3-14B Qwen/Qwen3-14B-Base google/gemma-2-9b-it meta-llama/Llama-3.1-8B-Instruct \
  meta-llama/Llama-3.1-8B Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct
```

After the entire roster returns (including nonzero exit on failure), run `python studies/M008/package_results.py first` once. This archives the original files and validated counts and prints eligible IDs in order. If any are printed, record UTC with `date -u +%FT%TZ > cache/archetype_hunt/m008/retry-start`, invoke `run_scan` once more with only those IDs, then archive with `python studies/M008/package_results.py retry`. Keep the cache intact. Run `python studies/M008/package_results.py package` offline to add the attempt histories, recover any missing session metadata from the matching manifest, include behavioral inputs where available, and hash the compact JSONs. Never stage the cache.
