# M010 · Reasoning-unlocked principled betrayal and conjunctive binding

M010 tests whether a neutral actor-and-relationship scaffold or generated reasoning unlocks judgment of named broken trust on the frozen [M007 battery](../M007/README.md). It also tests whether directions fit to an acted × ally interaction on discovery stories transfer to sealed stories after accounting for the innocent ally.

- [Report and evidence tables](report.md)
- [Task manifest](tasks.json)
- [Result index and per-model SHA-256 pins](../../research/archetype-hunt/results/m010_reasoning_binding_scan/scale_summary.json)
- [Frozen scanner](../../scripts/archetype_hunt/ndif_reasoning_binding_scan.py)

The seven-model roster ran serially on Free NDIF with nnsight 0.8.4 and Python 3.12. The public index gives the exact options, chronological attempt order, UTC timestamps and result hashes. Each model file retains its first attempt and any eligible retry, including fully collected passes recovered from validated shards after a later pass failed. The scope was $0 NDIF, 0.00 CU Colab, zero local model weights and zero outreach.

## Offline audit

Run from the repository root in the project’s Python 3.11 environment with `PYTHONPATH=src`.

```sh
python studies/M010/verify.py
python -m pytest -q tests/lsx/test_studies_schema.py tests/lsx/test_reasoning_binding.py studies/M010/test_audit.py
python scripts/check_claims.py
python scripts/build_pages.py --out /tmp/site-m010-live
```

The verifier replays candidate-logit, parsed-verdict and act-vocabulary statistics, the paired arm comparisons, the sealed linear and conjunctive analyses, and the exploratory anchor rankings and nulls. The public scalar projections and refit statistics support those checks. Refitting directions and reconstructing random projections from model activations requires read-only access to the original worktree shards under `cache/archetype_hunt/m010/`. Batch-equivalence checks and checkpoint fingerprints identify which passes support each result. Client Hugging Face revisions identify tokenizer and configuration checkpoints.

Archive each invocation with `package_results.py first` or `package_results.py retry` before launching any subsequent invocation. The first command prints eligible retry model IDs. Generate the public bundle with `package_results.py package` regenerate all three report blocks with `tables.py --write-report`, and pin the new index with `freeze_manifest.py`. The verifier checks those blocks byte for byte.

## Public replay inputs

Model JSON is keyed by `first` and, when applicable, `retry`. Candidate rows follow frozen battery order, then story cells B, E, P and O, then acting name and bystander. The Yes/No candidate pair uses that token order with a full-vocabulary `log_z` per row. Generated and conclusion rows use the sealed subset in the same order. Open-scaffold candidate columns follow the model’s `act_token_ids`.

Probe inputs retain sealed scalar contrasts, refit nulls and anchor null AUROC histograms. Pass fingerprints locate validated private shard files under `passes/<fingerprint>/<pass>/<filename>` within the cache. Each attempt pins the exact shard file SHA-256 and the frozen scanner outcome. The public JSON contains scalar replay inputs and generation records.

Independent review `M010-T3` is pending.
