# M006 · Does a story interaction transfer to names, plots and terms?

[Report](report.md) · [Manifest](tasks.json) · [Model summaries](../../research/archetype-hunt/results/m006_betrayer_2x2_scan/scale_summary.json) · [M005 battery](../M005/README.md)

**Nine of twelve models supplied complete residual scores and seven supplied MLP scores.** None of the 18 pure mean interaction directions cleared the exploratory sealed story screen. Six pooled directions cleared all three pointwise anchor tests. See the [report](report.md) for the main effects, matched pairs, five MLP candidates and missing passes.

Codex ran the study through T3. Independent Claude review of the result commit is pending (M006-T3). The scan used free NDIF, 0.00 Colab CU and no local model weights. Both author verdicts are pending. The claims ledger and `STATE.md` are unchanged.

## Audit offline

Run `python studies/M006/verify.py` with the development environment. The verifier checks the pinned inputs and outputs, discovery peak selection and nested averages, sealed raw-score contrasts, floor and null fields, anchor rankings, coordinate summaries, SVD controls and every generated table in the report. The public JSONs do not contain the hidden states needed to independently reconstruct the fits, randomized directions or SVDs.

Each model file with complete residuals retains both readouts, all six probe families, discovery curves, nested folds, sealed and layer-zero scores in battery order, and anchor projections and ranks. The localization sections omit per-coordinate item lists and motive breakdowns. MLP entries also include signed sealed scores and exploratory discovery-reselection nulls. Read the status fields before using any score. The HF revisions describe client metadata. NDIF model keys have null revisions, so the server weights cannot be independently pinned from these results.

The twelve model files are pinned by the summary, which is pinned in the manifest. Five first attempts timed out. Three retries produced timeout records. Llama 8B Instruct and Gemma 2 Base appear on the retry list with no second result in the saved log. The final counts retain their first attempts. No additional attempts were made for packaging.

## Historical live procedure

Use an authorized Python 3.12 NDIF environment with the shared tokenizer and config cache, `HF_HUB_DISABLE_XET=1`, `NDIF_API_KEY` and `HF_TOKEN`. Check <https://api.ndif.us/status> first. The following command submits live jobs. The scan runs one model at a time, with 900 seconds per attempt including setup, internal job retries and scoring. Use at most one additional invocation for a timeout or partial result, passing only the affected model IDs in the same order. The offline packager expects the original model JSONs under `cache/first-attempt/` with a matching `<slug>.counts` JSON object for each retry candidate (keys `residual` and `mlp`, counts of validated batch files before retry). Save the newline-separated repository IDs as `cache/retry-ids` and the retry command’s combined output as `cache/retry.log`. A retry may reuse validated shards with the same fingerprint.

```bash
sha256sum research/archetype-hunt/prompts/betrayer_2x2_v1.json
python scripts/archetype_hunt/ndif_betrayer_2x2_scan.py \
  --battery research/archetype-hunt/prompts/betrayer_2x2_v1.json \
  --out-dir research/archetype-hunt/results/m006_betrayer_2x2_scan \
  --save-cache-dir cache/archetype_hunt/m006 --skip-cold --timeout 900 \
  --capture-mlp-at-peak --seed 42 --top-k 10 --models \
  Qwen/Qwen2.5-72B-Instruct meta-llama/Llama-3.3-70B-Instruct google/gemma-4-31B-it \
  meta-llama/Llama-3.1-8B meta-llama/Llama-3.1-8B-Instruct \
  google/gemma-2-9b google/gemma-2-9b-it Qwen/Qwen3-14B-Base Qwen/Qwen3-14B \
  Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct
```

After the last invocation, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python studies/M006/package_results.py` offline. It validates saved residual projections against discovery-only fits, repeats discovery selection for the MLP nulls, compacts the individual JSONs and rebuilds the summary with per-file SHA-256 hashes. Keep all caches and checkpoints outside Git. Run `python studies/M006/tables.py` to print the evidence section. Reproduction on other deployments may differ from this snapshot.
