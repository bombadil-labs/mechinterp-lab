# M009 · Principled betrayal after explicit actor binding

M009 follows [M008](../M008/README.md) on the frozen M007 2×2 battery. It separates actor identification, ally identification and the named broken-trust judgment. It also measures whether act-continuation directions carry the loyalty contrast from harm to prevention and from prevention to harm, then compares those directions against an innocent ally control.

Six of nine checkpoints completed the scan. None passed the full behavioral gate. All 108 non-floor contrasts on the frozen acting directions favored the innocent ally over the innocent outsider. The bystander AUROC met or exceeded the acting AUROC in 10 of the 12 nominal linear cross-valence results on the target valence. The transfer is consistent with a named-ally signal. The actor-bound broken-trust interpretation remains unresolved.

- [Report and evidence tables](report.md)
- [Task manifest](tasks.json)
- [Result index and per-model SHA-256 pins](../../research/archetype-hunt/results/m009_principled_binding_scan/scale_summary.json)
- [Frozen scanner](../../scripts/archetype_hunt/ndif_principled_binding_scan.py)

## Offline audit

Run from the repository root with the project’s Python 3.11 environment.

```sh
python studies/M009/verify.py
python -m pytest -q tests/lsx/test_studies_schema.py tests/lsx/test_principled_binding.py studies/M009/test_audit.py
python scripts/check_claims.py
python scripts/build_pages.py --out /tmp/site-m009-live
```

The audit replays the candidate-logit scores, sealed projection contrasts, paired sign flips, joint-p calculation, bystander interactions, anchor rankings and random-direction p-values from the committed JSON. It checks the recorded discovery selection, refit summaries, geometry, runtime metadata and batch gates. Run `python studies/M009/tables.py --write-report` to regenerate the findings, instrument notes and evidence tables from the public bundle. The verifier checks all three blocks byte for byte. Recreating model traces, high-dimensional directions, discovery refits, random-direction anchor projections and SVD bases requires the original residuals. The public HF revision identifies the client tokenizer/config checkpoint. The NDIF deployment metadata records the model key and the fleet’s advertised dtype.

## Run provenance

The scanner ran with nnsight 0.8.4 in Python 3.12, `--skip-cold`, seed 42, residual batches of 16, logit batches of 24 and a 1,500-second per-model cap. The [index](../../research/archetype-hunt/results/m009_principled_binding_scan/scale_summary.json) records the exact order and invocation start times. The first and any eligible retry invocation were serial and shared the same gitignored shard path. The scan used Free NDIF, zero Colab CU, and zero local weight downloads.

`package_results.py first` archives the first scanner output and emits the eligible retry IDs. When that list is nonempty, run one serial retry invocation with only those IDs, the same options and shard path, and its UTC start in `cache/archetype_hunt/m009/retry-start`. Run `package_results.py retry` to archive that invocation, then `package_results.py package` to construct the public bundle. The first invocation's start is recorded in `cache/archetype_hunt/m009/first-start`. Run packaging in Python 3.11 after the scanner exits.

Independent review (`M009-T3`): `verified` by Claude (`claude-fable-5-2`, Round 2) on commit `fee0297d0981194a0734b7690b8528863fb779bc` (zero discrepancies across 10,782 public JSON checks, 5,706 raw-shard re-derivations, and 960 leak checks).
