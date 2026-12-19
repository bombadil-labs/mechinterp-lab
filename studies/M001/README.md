# Study M001 · Phase 8B Llama Stage A Judge Disagreement vs. Legacy C11 Pattern

- **Program:** `shame-axis` (Phase 8B follow-up diagnostic; dry run of MechInterp Lab's `M`-series workflow)
- **Status:** `authorized` (`0 CU`, offline committed artifacts only — no inference, no relabeling, no new claims)
- **Primary discriminator:** Using only surviving committed Phase 8B Llama artifacts on `main` (`research/shame-axis/results/phase8_track8b/stage_a.json`, `summary.json`, and `research/shame-axis/notes/phase8_track8b_judge_cal_v2.md`), can we locate where Stage A Llama cross-judge disagreement (`κ_R = 0.7898`) sits relative to the legacy Track 7B C11 partial-repair pattern and relative to truncation (`61` truncated replies, `8` void cells), and where do committed artifacts end in a precise evidence gap?
- **Author / Reviewer split:** Author `codex` (`gpt-6.3-astra`) → Independent reviewer `claude` (`claude-fable-5-2`) on the exact result commit.

## Scope boundaries & stop tests

1. **Artifact sufficiency first (`M001-T1`):** Inventory every surviving committed Phase 8B Stage A artifact and explicitly separate what is directly recoverable (`by_seed_judge`, `truncation`, `void_cells`, pooled `κ_R`) from what is absent (per-item raw reply JSONLs and per-item judge caches lived in gitignored `cache/track8b/` and were removed when PR #84's worktree was pruned).
2. **Separate truncation from disagreement (`M001-T2`):** Analyze judge-pair divergence across arms, seeds, and cells (`C01` vs. `C11`, sealed vs. retention) while explicitly separating the `8` void/truncated cells from non-truncated cells, and compare quantitatively against legacy Track 7B G1 v2 (`κ_R = 0.704`: `C01 = 0.808`, `C11 = 0.595`).
3. **Accept a precise evidence gap as a valid outcome:** Do **not** run any model inference, do **not** relabel or synthesize missing item-level grades, and do **not** add or edit any claim verdicts in `research/shame-axis/claims.yaml`.
4. **Independent review (`M001-T3`):** A different model family checks every reported number against committed JSONs on the exact result commit before integration.

See [`tasks.json`](tasks.json) for the machine-readable T3-only task graph.
