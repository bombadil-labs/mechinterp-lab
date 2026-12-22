# M011 · Betrayer close-out

M011 asks whether the [M010](../M010/README.md) supplied-facts scaffold passed because the model used the story or because the assistant prefill supplied the answer-relevant relationship. The study also repeats the Qwen3 native-thinking behavior run with sealed generation and singleton-gated conclusion logits.

- [Findings, diagnostics, and attempt chronology](report.md)
- [Public scale summary and SHA-256 pins](../../research/archetype-hunt/results/m011_betrayer_closeout/scale_summary.json)
- [Task and review manifest](tasks.json)

Both presets use the verified M007 battery, seed 42, a 1,500-second per-model deadline, and one free-NDIF client at a time. Grounding uses batch size 24 for logits. Native thinking uses greedy generation at batch size 8, a 1,024-token cap, and batch size 24 for conclusion logits. Each preset skips cold deployments and allows a single serial retry only for a time-limited or partial attempt with a validated shard prefix. The study used no Colab CU, local model weights, or outreach.

All four grounding checkpoints completed. The three Qwen checkpoints achieved sealed named-actor trust AUROC 1.0 without the story. The story-free B/P and E/O prompts are byte-identical, so the story-free harm and prevention scores repeat the same 24 comparisons and the motive drop is zero by construction. With the supplied relationship reversed, both trust AUROCs fell below .04 for every checkpoint. Qwen2.5-7B was prefill-driven on the relationship judgment, with motive sensitivity unresolved. Qwen3-14B and Qwen2.5-72B showed prefill-dominated relationship judgments alongside positive story-sensitive motive drops. The 72B reversal is ordinal. It still favors Yes on 19/24 malicious-betrayer prompts.

Llama-3.1-8B’s M010 pass disappears without the story. It favors No on all 192 sealed rows and all 192 discovery rows, with 0/24 Yes in every acting and bystander cell and sealed acting answer mass .965. The sealed .368 AUROC reflects ordering within the blanket No margins. B/P averages −2.20 nats and E/O −1.92 nats, a non-significant −0.286 nat paired gap (p = .053 / .064, with separate Monte Carlo draws). The M010 story arm gave 19 / 2 / 13 / 1 acting Yes answers out of 24 and showed a positive motive drop (+1.43 nats, p = .007), as did the counterfactual story arm (+0.31 nats, p = .020).

Qwen3-14B’s exploratory lenient acting Yes counts were 23/24, 12/24, 17/24, and 7/24 across B/E/P/O, with 88/96 bystander No verdicts. Three generations reached the cap, and all untruncated rows had a lenient verdict. The four singleton checks matched zero texts. Two verdicts changed from Yes in the batch to No alone, so the counts may depend on batching. The seven acting P/No responses split roughly evenly between normative or authorization excuses (four, including one borderline rationale) and factual misreadings (three). Excusal terms also appeared frequently in the three base-rate cells.

Qwen3-14B finished generation at 19:17:27 UTC. The initial conclusion-logit pass hit seven consecutive remote errors before the 1,500-second model deadline. The sole retry reused all 24 generation batches and hit a repeated CUDA out-of-memory pattern across eight submissions. The final error reported a 6.60 GiB allocation, consistent with full-sequence logits at 24 × 971 × 151,936 × 2 bytes. A smaller batch or last-position logits would reduce that memory demand. No conclusion shard validated, so the logit gates and metrics are unavailable. Qwen3-32B was cold and skipped. The report retains strict and lenient verdicts, singleton comparisons, the prose audit, and all four keyword comparison cells. Some 14B scratchpads already state their verdict in prose, so a post-thinking logit would read a continuation that can contain the judgment itself.

## Offline verification

Run from the repository root with the shared Python 3.11 environment and `PYTHONPATH="$PWD/src"`.

```sh
python studies/M011/verify.py
python -m pytest -q tests/lsx/test_studies_schema.py tests/lsx/test_m011_closeout.py studies/M011/test_audit.py
```

The verifier checks the public inputs, replays the metrics from the candidate logits and generated texts, and regenerates the three report sections byte-for-byte. The private cache stays gitignored. The independent Claude review can read the cache against the published shard hashes.

`package_results.py` reads the invocation journal in `cache/archetype_hunt/m011/runs/` and the immutable cache associated with it. Each run directory has `start`, `end`, and `exit` records, the raw preset summary, the raw per-model scanner reports, and a private `scan.log`. The packager validates each available contiguous prefix with the frozen scanner’s readers, using file timestamps to attribute shards to attempts. It exports replayable candidate logits and normalizers with ordered row keys, raw and parsed generation texts, diagnostic singleton evidence, and the raw artifact SHA-256 pins. Use `tables.py --write` to refresh the report after packaging, then run `package_results.py --pin` to refresh the task evidence pins.

Status is **completed (`verified`)**. Independent Opus 5.6 review (`M011-T3`, Round 2) verified commit `798be14b82fb7415eb2c64b66770c03acd0d9f61` (1,928/1,928 grounding comparisons, bit-equal raw shards, byte-identical repackaging, and all 192 native-thinking rows matched with zero discrepancies).
