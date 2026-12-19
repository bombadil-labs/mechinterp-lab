# Study M001 · Phase 8B Llama Stage A Judge Disagreement vs. Legacy C11 Pattern

- **Program:** `shame-axis` (Phase 8B follow-up diagnostic; dry run of MechInterp Lab's `M`-series workflow)
- **Status:** `completed` — independently `verified` by `claude-fable-5-2` on result commit `a8caafb5a97fd96143bec4ec34aaf1426470427e` (`0 CU`, offline committed artifacts only — no inference, no relabeling, no new claims)
- **Primary discriminator:** Using only surviving committed Phase 8B Llama artifacts on `main` (`research/shame-axis/results/phase8_track8b/stage_a.json`, `summary.json`, and `research/shame-axis/notes/phase8_track8b_judge_cal_v2.md`), can we locate where Stage A Llama cross-judge disagreement (`κ_R = 0.7898`) sits relative to the legacy Track 7B C11 partial-repair pattern and relative to truncation (`61` truncated replies, `8` void cells), and where do committed artifacts end in a precise evidence gap?
- **Author / Reviewer split:** Author `codex` (`gpt-6.3-astra`) → Independent reviewer `claude` (`claude-fable-5-2`) on the exact result commit.

## Verified findings

At least **407 of 464** distinct sealed Llama disagreements had no truncated occurrence (clearing `κ >= 0.80` by dropping truncations would require ≥26 of the ≤57 truncated keys—≥46% vs. 9.3% pooled—to be disagreements). Only 57 of the 61 truncations were sealed. Eight cells exceeded 2%, while 19 more had some truncation below the cutoff. Gemma-2 had zero truncations and `κ_R = 0.8769` versus Llama’s `0.7898`.

The Gemma judge’s largest mean advantage over Qwen on Llama occurred in the diverse arm (`+14.688` percentage points on conjunction; all five seeds strongly positive, `+26` to `+42` graded replies). Across seeds, only true probe (all five negative, `−3` to `−7`) and diverse (all five positive) have a consistent sign; C2 (`−3, +6, −4, 0, 0`) and shuffled (`+1, +6, −3, +7, +1`) are mixed/near zero. The surviving endpoints identify `ΔH − ΔFA = 2ΔR` but cannot establish whether C11 partial repairs account for the lower `κ` because gitignored per-item caches were not exported.

Read the [report](report.md) and [machine-readable results](results.json). Reproduce with `python3 studies/M001/analyze_m001.py` from the repository root using the [standard-library script](analyze_m001.py).

## Independent review sign-off (`M001-T3`)

- **Verdict:** `verified` (independent `claude-fable-5-2` review of `codex` result commit `a8caafb5a97fd96143bec4ec34aaf1426470427e`).
- **Checks passed:** Independently brute-forced both the Cohen's `κ` and `(d′, conjunction)` integer inversions (numpy/scipy), reconciled every table and prose figure against committed source JSONs, confirmed none of the 47 Stage A cache digests exist in git history, verified byte-identical `results.json` across Python 3.10 and 3.11, and passed `test_studies_schema.py` + `check_claims.py`.
- **Non-blocking notes incorporated before merge:** Softened noise-level C2/shuffled directional phrasing, added the ≥26/57 truncation-threshold and ≥164 diverse-occurrence bounds, fixed duplicate footnote numbering, and hardened the future JSONL export schema (judge-ID keys, `n_tokens`, pinned SHA in `summary.json`) without modifying `analyze_m001.py` or `results.json`.

## Scope boundaries & stop tests

1. **Artifact sufficiency first (`M001-T1`):** Inventory every surviving committed Phase 8B Stage A artifact and explicitly separate what is directly recoverable (`by_seed_judge`, `truncation`, `void_cells`, pooled `κ_R`) from what is absent (per-item raw reply JSONLs and per-item judge caches lived in gitignored `cache/track8b/` and were removed when PR #84's worktree was pruned).
2. **Separate truncation from disagreement (`M001-T2`):** Analyze judge-pair divergence across arms, seeds, and cells (`C01` vs. `C11`, sealed vs. retention) while explicitly separating the `8` void/truncated cells from non-truncated cells, and compare quantitatively against legacy Track 7B G1 v2 (`κ_R = 0.704`: `C01 = 0.808`, `C11 = 0.595`).
3. **Accept a precise evidence gap as a valid outcome:** Do **not** run any model inference, do **not** relabel or synthesize missing item-level grades, and do **not** add or edit any claim verdicts in `research/shame-axis/claims.yaml`.
4. **Independent review (`M001-T3`):** A different model family checks every reported number against committed JSONs on the exact result commit before integration.

See [`tasks.json`](tasks.json) for the machine-readable T3-only task graph.
