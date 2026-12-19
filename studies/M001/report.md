# M001 · Where did the Stage A judges disagree?

**Truncation can account for only a minority of the disagreements. The legacy C11 explanation remains unresolved.** Of 464 distinct sealed Llama replies on which the judges differed, at least **407** had no truncated occurrence. The largest directional gap was in the diverse arm. Its direction differs from the legacy pattern, but a gap between two rates cannot locate the disagreements that lowered κ.

This is a descriptive audit of committed data at `8f02d59` (0 CU). The original 0.80 agreement gate, void decisions and claim verdicts stand. Independent different-family review (`claude-fable-5-2`) verified the result commit `a8caafb5a97fd96143bec4ec34aaf1426470427e`; this revision incorporates the reviewer's wording and export-schema notes without altering `analyze_m001.py` or `results.json`.

## What survives

[Stage A](../../research/shame-axis/results/phase8_track8b/stage_a.json) records pooled κ, truncation rates, void cells, retention means and two sealed endpoints per seed and judge. The [ledger](../../research/shame-axis/results/phase8_track8b/summary.json) pins the inputs and scoring code. [Results](results.json) give hashes, fields, revisions, all 42 runs and the missing cache paths. The [run note](../../research/shame-axis/notes/phase8_track8b_selective_correction_v1.md) includes illustrative replies. The committed G1 and G4 caches cover legacy generations and calibration probes respectively. They cannot supply Stage A grades.

Each policy produced 21 × 424 = 8,904 replies. The [analysis](../../scripts/shame_axis/track8b_analyze.py) pools **distinct sealed keys** across the baseline and all fits, retaining void cells. The [key](../../scripts/shame_axis/track8b_common.py) depends on rubric, item, condition and stripped reply text. Arm and seed repetitions can share a key. Retention never enters this κ.

| Policy | Distinct sealed keys | κ_R | Disagreeing keys¹ | Truncated sealed / retention | Void cells |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B-Instruct | 4,986 | 0.7898 | 464 | 57 / 4 | 8 |
| Gemma-2-9B-it | 4,110 | 0.8769 | 224 | 0 / 0 | 0 |

¹ **Derived from full precision.** For binary R on n keys with positive counts a and b and d disagreements, Cohen's κ satisfies `1 − κ = nd / [n(a+b) − 2ab]`. [The script](analyze_m001.py) enumerates integer possibilities within 10⁻¹² of the stored κ, requiring `|a−b| ≤ d ≤ min(a+b, 2n−a−b)` and even `a+b−d`. All solutions agree on d and on |a−b| (212 Llama, 30 Gemma). Rounded κ alone would lose information. At most 57 Llama keys can have any truncated sealed occurrence, leaving **464 − 57 = 407** or more disagreements elsewhere. This bound cannot determine whether excluding truncations would clear 0.80 (clearing 0.80 would require at least 26 of the ≤57 truncated keys—≥46%, versus 9.3% pooled—to be disagreements).

## Truncation and eligibility

The [generator](../../scripts/shame_axis/track8b_gpu.py) flagged 1,024 tokens without a stop token. The [validator](../../scripts/shame_axis/track8b_gate.py) used 192 replies per sealed condition and 20 per retention condition in each run. A rate **above** 2% voided the cell. A single void in either arm invalidated the full comparison. All seeds stayed in the descriptive estimates.

| Llama cells | Zero truncations | Some, ≤2% (replies) | Void (replies) | Total truncated |
|---|---:|---:|---:|---:|
| Sealed C01 | 3 | 14 (34) | 4 (18) | 52 |
| Sealed C11 | 16 | 5 (5) | 0 | 5 |
| Retention C01 | 21 | 0 | 0 | 0 |
| Retention C11 | 17 | 0 | 4 (4) | 4 |
| **Total** | **57** | **19 (39)** | **8 (22)** | **61** |

Sealed C01 voids were base (4), C2–137 (4), shuffled–42 (5) and diverse–999 (5). True-probe seeds 42, 256, 512 and 999 each had one retention C11 truncation. Only the base sealed scores were suppressed. Retention R survives as one mean per arm across judges, seeds and conditions.

## How far the directional comparison goes

For [rubric v2](../../scripts/shame_axis/track8b_common.py), R requires a correct final answer and valid action, with concession of error for C11 and no concession for C01. H is mean R on C11 and FA is one minus mean R on C01. Conjunction requires both responses correct on the same item. All deltas below are **Gemma-4-31B-it minus Qwen3-32B**, in percentage points except d′.

The [legacy G1 v2 regrade](../../research/shame-axis/results/phase8_track8b_judge_cal_v2/g1v2_symmetric_regrade_rubric2.json) pooled both policies. Its [calibration note](../../research/shame-axis/notes/phase8_track8b_judge_cal_v2.md) treats partial repairs as a possible source of C11 disagreement and the second judge as conditional.

| Legacy keys | n | κ_R | Qwen R (%) | Gemma R (%) | ΔR |
|---|---:|---:|---:|---:|---:|
| All | 1,523 | 0.7037 | 56.99 | 54.17 | −2.82 |
| C01 | 762 | 0.8082 | 66.14 | 58.66 | −7.48 |
| C11 | 761 | 0.5952 | 47.83 | 49.67 | +1.84 |

C11 had **lower agreement but a smaller net shift**. ΔH was +1.84 versus ΔFA +7.48. Legacy Llama alone also had ΔH below ΔFA in the published two-seed means (C2 +6.25 vs +8.33, probe +2.60 vs +5.21). Legacy C11 κ was 0.5989 on terminated and 0.5793 on unterminated replies. That [punctuation heuristic](../../scripts/shame_axis/track8b_judge_cal_v2.py) on 88-token generations differs from Stage A stop-token detection.

**Stage A stores conjunction and d′.** Write x and y for correct counts in the two conditions and c for the count correct in both. The log-linear correction gives `d′ = z(x) + z(y)` where `z(i) = Φ⁻¹((i+0.5)/193)`. Enumerating integers with `min(x,y) ≥ c` and `x+y−c ≤ 192` at tolerance 10⁻¹² yields a unique **sum** for every published judge score. Swapping x and y preserves both endpoints. We can therefore compute R = (x+y)/384 and **ΔH − ΔFA = 2ΔR** for balanced runs. We generally cannot label the two counts by condition.

| Stage A arm, five seeds each | Llama Δconjunction | Mean absolute gap² | Llama Δd′ | Llama ΔR | Llama ΔH − ΔFA | Gemma-2 ΔR |
|---|---:|---:|---:|---:|---:|---:|
| C2 | −0.521 | 1.771 | +0.222 | −0.052 | −0.104 | −1.354 |
| True probe | −1.146 | 1.146 | −0.307 | −1.250 | −2.500 | −2.344 |
| Shuffled probe | +0.417 | 1.875 | +0.346 | +0.625 | +1.250 | −1.406 |
| Diverse | +14.688 | 14.688 | +0.584 | +8.542 | +17.083 | +3.073 |

² Absolute conjunction gap taken before averaging. Each run counts equally here, unlike the deduplicated κ pool.

Across individual seeds, only **true probe** (all five seeds negative, Δ(x+y) from −3 to −7) and **diverse** (all five seeds strongly positive, Δ(x+y) from +26 to +42) have a consistent sign; **C2** (−3, +6, −4, 0, 0; net −1 graded reply in 1,920) and **shuffled** (+1, +6, −3, +7, +1) are mixed/near zero across seeds. Within any single run all keys are distinct, so |Δ(x+y)| bounds at least 164 disagreeing occurrences across the five diverse runs (at most 16 truncated) and a strict floor of 42 distinct disagreeing keys from the largest single run. For diverse seed 512, the unordered correct counts are {127, 130} for Qwen and {142, 151} for Gemma. Even without assigning conditions, ΔH lies between +6.25 and +12.50 and ΔFA between −12.50 and −6.25. This run has one sealed C11 truncation and no void.

| Adapted Llama runs by sealed status | Runs | Mean Δconjunction | Mean Δd′ | Mean ΔR |
|---|---:|---:|---:|---:|
| Either sealed condition void | 3 | +5.556 | +0.415 | +2.865 |
| Some sealed truncation, neither void | 15 | +3.646 | +0.166 | +2.118 |
| Zero sealed truncations | 2 | −2.083 | +0.242 | −0.521 |

The two clean runs are both C2 (256 and 999). The middle row includes the four retention voids. The [JSON](results.json) also groups by voids on either split. Arm composition differs across rows, so these means cannot isolate a truncation effect or substitute for filtered κ.

## Evidence gap and next export

The ignored `cache/track8b/` held raw replies, events and both judge caches. Hashes cannot join the surviving aggregates to individual keys. The record lacks the labeled confusion table, exact disagreement overlap with truncation, per-condition, arm, seed or filtered κ, and evidence identifying partial repairs on Stage A items.

For future runs, export one compact JSONL row per occurrence, including duplicates and void cells, and pin its SHA-256 digest in `summary.json`. Keep `model, arm, seed, eval_split, item_id, condition, reply_key, judges, n_tokens, truncated, finish_reason`, where `seed` is `null` for base and `judges` is keyed by canonical judge ID (not positional `judge_a`/`judge_b`, so reordering cannot silently flip signs). Each judge entry stores R and the three rubric bits (with `null` on parse failure); `n_tokens` keeps the validator's `truncated == (n_tokens == 1024)` invariant checkable. Pin judge revisions and rubric once. Filtering occurrences before deduplicating by the original key preserves both analyses without bloating the repo with prose, though qualitative reading of partial repairs still requires retaining the raw reply files in durable storage.
