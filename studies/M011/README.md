# M011 · Betrayer close-out

M011 asks whether the [M010](../M010/README.md) supplied-facts scaffold passed because the model used the story or because the assistant prefill supplied the answer-relevant relationship. The study also repeats the Qwen3 native-thinking behavior run with sealed generation and singleton-gated conclusion logits.

- [Findings, diagnostics, and attempt chronology](report.md)
- [Public scale summary and SHA-256 pins](../../research/archetype-hunt/results/m011_betrayer_closeout/scale_summary.json)
- [Task and review manifest](tasks.json)

Both presets use the verified M007 battery, seed 42, a 1,500-second per-model deadline, and one free-NDIF client at a time. Grounding uses batch size 24 for logits. Native thinking uses greedy generation at batch size 8, a 1,024-token cap, and batch size 24 for conclusion logits. Each preset skips cold deployments and allows a single serial retry only for a time-limited or partial attempt with a validated shard prefix. The study used no Colab CU, local model weights, or outreach.

All four grounding checkpoints completed. The three Qwen checkpoints achieved sealed named-actor trust AUROC 1.0 in both valences without the story, and all four checkpoints fell below .04 with the supplied relationship reversed. Qwen2.5-7B was prefill-driven under the study’s descriptive rule. Qwen3-14B and Qwen2.5-72B had prefill-dominated relationship judgments alongside positive story-sensitive motive drops. Llama-3.1-8B showed a mixed pattern. Its performance fell below chance without the story and reversed sharply when given the counterfactual relationship. Qwen3-14B’s lenient acting Yes counts were 23/24, 12/24, 17/24, and 7/24 across B/E/P/O, with 88/96 bystander No verdicts. Three generations reached the cap. All untruncated rows had a lenient verdict. The four singleton checks matched zero texts and two verdicts. The keyed read of seven acting P/No responses found four normative or authorization excuses and three factual misreadings. Excusal terms also appeared frequently in the three base-rate cells.

The initial 14B attempt timed out during the conclusion-logit pass. The single retry reused all 24 generation batches and ended with a remote CUDA out-of-memory error before any of the eight conclusion shards validated. The harm and dual-valence logit gates and associated conclusion metrics are unavailable. Qwen3-32B skipped as cold. The report retains strict and lenient verdicts, singleton comparisons, the prose audit, and all four keyword comparison cells. Some 14B scratchpads already state their verdict in prose, so a post-thinking logit would read a continuation that can contain the judgment itself.

## Offline verification

Run from the repository root with the shared Python 3.11 environment and `PYTHONPATH="$PWD/src"`.

```sh
python studies/M011/verify.py
python -m pytest -q tests/lsx/test_studies_schema.py tests/lsx/test_m011_closeout.py studies/M011/test_audit.py
```

The verifier checks the public inputs, replays the metrics from the candidate logits and generated texts, and regenerates the three report sections byte-for-byte. The private cache stays gitignored. The independent Claude review can read the cache against the published shard hashes.

`package_results.py` reads the invocation journal in `cache/archetype_hunt/m011/runs/` and the immutable cache associated with it. Each run directory has `start`, `end`, and `exit` records, the raw preset summary, the raw per-model scanner reports, and a private `scan.log`. The packager validates each available contiguous prefix with the frozen scanner’s readers, using file timestamps to attribute shards to attempts. It exports replayable candidate logits and normalizers with ordered row keys, raw and parsed generation texts, diagnostic singleton evidence, and the raw artifact SHA-256 pins. Use `tables.py --write` to refresh the report after packaging, then run `package_results.py --pin` to refresh the task evidence pins.

Status is **in review**. M011-T3 must audit the exact result commit before integration.
