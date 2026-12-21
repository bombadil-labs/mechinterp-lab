# M004 · Does Betrayer transfer change sharply with scale?

[Report](report.md) · [Study tasks](tasks.json) · [Scale summary](../../research/archetype-hunt/results/m004_betrayer_scale_scan/scale_summary.json) · [Protocol](../../research/archetype-hunt/PROGRAM.md)

Codex executed the scan and analysis through T3 (`af0ed8c`). Independent Claude review (`M004-T3`, `claude-fable-5-2`) verified all 3,673 table cells and 36 recomputed probes on `af0ed8c` (requesting text-only G2 additive caveat and loyal-ally reversal additions) and issued **`verified`** on `0ab0a549cfddeef0ad55ddbfa1a869a91802fbb8` (Round 2). This is a read-only `$0` NDIF probe study with no interventions, local model weights or Colab use (`0.00 CU`).

## Reproduction

Start from the repository root with the shared Python 3.12 NDIF environment, an authorized NDIF key and HF tokenizer/config access. Use a shared tokenizer cache. Check deployment status at <https://api.ndif.us/status> before running. The commands below submit live jobs and need separate authorization for a new run. Run one client at a time. Cold deployments are skipped. The engine applies a 900-second wall limit per model including setup, scoring and internal job retries. At most one additional invocation per timed-out or transiently partial model can reuse validated shards.

```bash
sha256sum research/archetype-hunt/prompts/betrayer_battery_v1.json
python scripts/archetype_hunt/ndif_betrayer_scan.py \
  --battery research/archetype-hunt/prompts/betrayer_battery_v1.json \
  --out-dir research/archetype-hunt/results/m004_betrayer_scale_scan \
  --save-cache-dir cache/archetype_hunt --skip-cold --timeout 900 \
  --capture-mlp-at-peak --seed 42 --top-k 10 --models \
  meta-llama/Llama-3.3-70B-Instruct Qwen/Qwen2.5-72B-Instruct \
  google/gemma-4-31B-it Qwen/Qwen2.5-32B-Instruct \
  Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
  Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.1-8B-Instruct \
  meta-llama/Llama-3.1-8B Qwen/Qwen2.5-14B-Instruct
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python studies/M004/package_results.py
```

The last command is offline. It consolidates separate serial invocations, checks the battery and cache metadata, verifies the pooled AUROC against saved activations, adds fixed-direction control and plot-motive breakdowns, then hashes each compact JSON into the summary. The optional cache, checkpoint shards and original console logs stay out of Git. The committed tables support an audit of reported statistics. Recomputing activations requires remote access.

## Reading the evidence

Each model file uses the HF repository ID with `/` replaced by `__`. Check `status` and `pass2_status` before comparing models. Revisions are HF metadata observed by the client. NDIF model keys have a null revision, so the server weight commit cannot be independently attested.

- `probes[readout][method/contrast]` retains the full discovery curve, nested outer folds, ties, frozen sealed results, layer-0 floors and per-depth anchor comparisons. At each selected peak the three `alignment_curve[layer]` groups include all 24 ranks, signed projections and z scores. Only off-peak and per-coordinate item lists were omitted to limit size.
- For both pooled methods, `fixed_direction_controls` splits the frozen sealed scores by control. `subgroups_vs_all_controls` splits the eight canonical figures by the reward language in their plots. These additions use the same engine statistics and a fresh seed-42 stream of 1,000 random directions per probe. They do not change any selection.
- `localization[source][layer][readout]` records every discovery top-ten coordinate with its signed sealed tests and anchor comparisons, the full coordinate distribution summaries and the uncentered SVD including both noise references and the control basis. Only `mlp` measures inputs to the feed-forward down projection.

For Llama 3.3 70B, direct HF configuration access failed. The study used `python studies/M004/llama_ndif.py` in place of that model's standard invocation. It requires the cached Llama 3.1 8B Instruct tokenizer at the pinned revision. It supplies NDIF's public deployment config to the weightless meta model and checks the model key and all token IDs and offsets with the remote tokenizer before extraction. It uses the same scan defaults, including the wall limit. A successful invocation overwrites the running scale summary, so package only after all serial runs. A timeout before pass one can still supply the full discovery folds if the first six validated batches exist. Packaging ignores any incomplete sealed split.

To check the committed evidence offline, run `python studies/M004/verify.py` with Python 3.11 or later and assertions enabled. It verifies file hashes, discovery peak AUROCs, zero controls, fixed-direction splits, ranks, coordinate counts and SVD floor definitions. This consistency check cannot independently validate the remote activations.
