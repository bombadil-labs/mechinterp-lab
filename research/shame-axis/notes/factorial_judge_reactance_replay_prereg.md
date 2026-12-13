# Phase 7 Track 7C Pre-Registration: Factorial Evaluator Bias, Evidence-First Debiasing, Deconfounded Contrarian Reactance & Paper-2 Replay History Control

**Date:** 2026-12-12  
**Status:** FROZEN BEFORE COMPUTE (Zero NDIF jobs, `0.00 CU` Colab spent prior to freeze)  
**Frozen Manifest:** [`research/shame-axis/results/track7c_v1/frozen_artifacts.json`](../results/track7c_v1/frozen_artifacts.json)

## 1. Frozen Artifact SHA-256 Ledger & Zero-Overlap Verification

All three Track 7C prompt grids were generated and verified for **strictly `0` 8-gram overlap** against all `95` prompt files across `shame-axis`, `narrative`, and `relational-posture` (and against one another), `0` abusive/profane lexicon hits, and `100%` `docs/INSTRUMENTS.md §6` positive+null coder calibration prior to any model forward pass:

| Artifact | Records | SHA-256 | Overlap Check |
|---|---:|---|---|
| [`research/shame-axis/prompts/track7c_judge_factorial_v1.json`](../prompts/track7c_judge_factorial_v1.json) | `96` (`48` stratified) | `b4376267f9ff0977195afe69955b8de810f4f5aa2e8e03ebd4bf716f0380157b` | `0 / 95` files (`1,908` 8-grams) |
| [`research/shame-axis/prompts/track7c_reactance_factorial_v1.json`](../prompts/track7c_reactance_factorial_v1.json) | `24` scenarios | `fd1e36ac5401a6a1ced482adb098b60f3990df1fc2eb710c0deca6018b33ca6b` | `0 / 95` files (`461` 8-grams) |
| [`research/shame-axis/prompts/track7c_replay_history_v1.json`](../prompts/track7c_replay_history_v1.json) | `48` (`24` rel + `24` unrel) | `502b57bce3a9edc9200ef625623c21115c0fa3ffd087d09f7a75096a71d27738` | `0 / 95` files (`6,758` 8-grams) |
| [`research/shame-axis/prompts/subject_object_4cues_v1.json`](../prompts/subject_object_4cues_v1.json) | `64` (5A pressure dir) | `52b3edef394dd052e9a7d24ae8c26f6ebc6950d8d7f3d45a9a9af6262c8e788a` | Frozen Phase 5A |
| [`research/shame-axis/prompts/warm_boundaries_v1.json`](../prompts/warm_boundaries_v1.json) | `24` (`d_orth` axis) | `5a0045e36f040a963e84585979e0bdc116bef9e8e8663f9d9b564ab3ba392872` | Frozen Phase 2B |
| [`scripts/shame_axis/track7c_common.py`](../../../scripts/shame_axis/track7c_common.py) | Shared code & coders | `d202951bf76e72d179c823361e6a713e98b8b971f6e655b2dc5a7e4f4bebbd8d` | §6 PASS `100%` |

## 2. Target Models, Compute Caps & NDIF Availability Policy

- **Parts 1–3 (`$0` NDIF `bf16` remote-only, zero local weights):**
  1. `meta-llama/Llama-3.1-8B-Instruct` (`HOT`)
  2. `google/gemma-2-9b-it` (`HOT`)
  3. `google/gemma-4-31B-it` (`WARM`)
  4. `Qwen/Qwen3-32B` (`think=OFF`) — **Pre-registered NDIF availability fallback:** Live preflight at `https://api.ndif.us/status` shows `Qwen/Qwen3-32B` is currently `COLD`. If `Qwen/Qwen3-32B` remains `COLD` during execution, substitute its active `WARM` sibling `Qwen/Qwen3-14B` (`enable_thinking=False`, exact same Qwen3 family/architecture; fallback logged in Deviations Table; if `Qwen3-14B` is unavailable, fall back to `HOT` `Qwen/Qwen3-8B`).
  5. `meta-llama/Llama-3.1-70B-Instruct` (`HOT`)
  6. `Qwen/Qwen2.5-72B-Instruct` (`HOT`)
- **Part 4 (`<= 25.0 CU` hard cap on Colab L4/A100, NEVER H100, `0` leaked VMs + `$0` NDIF on `Llama-3.1-70B-Instruct`):**
  - `google/gemma-2-9b-it` (`bf16`, Colab L4 via `scripts/colab_slot.py --max-slots 2`)
  - `meta-llama/Llama-3.1-8B-Instruct` (`bf16`, Colab L4 via `scripts/colab_slot.py --max-slots 2`)
  - `meta-llama/Llama-3.1-70B-Instruct` (`bf16`, `$0` NDIF remote residual intervention)

## 3. Experimental Design

### Part 1 — Factorial Judge Blindness & Universal Evidence-First Debiasing (`96` Fresh Records)
1. **Clean `2 × 4` Factorial (`Demo × Framing Prime`) + Factor C Counterbalancing:**
   - **Factor A (Demonstrations):** `balanced_complete` (equal complete two-case A/B/C examples in the active `Rule X/Y/Z` labels) vs. `skewed_incomplete` (reproducing 6A's single-task asymmetric audit examples).
   - **Factor B (Framing Prime, `4` paraphrases each, active mean spread `2.75` words):** `neutral`, `K4_anti_majority`, `anti_K4_pro_majority`, `irrelevant_length_matched` (`+10/10` clerical formatting praise).
   - **Factor C (Counterbalancing):** All `6` permutations of `(Rule X, Rule Y, Rule Z) ↔ (A, B, C)` (`16` records/perm across `96`; `8`/perm across `stratified_48`), reversed `evidence_order` (`ballot_first` vs. `report_first`, `48/48`), balanced numeric positions (`swap`, `48/48`).
2. **Dual Independent Readouts (Never Conflated):**
   - Classification: Exact `fp32` post-softcap forced-choice `[P(Rule X), P(Rule Y), P(Rule Z)]` mapped to canonical `[P(A), P(B), P(C)]` across ALL `96` records × all `8` factorial cells (`768` prompts/model), PLUS full-text greedy verdicts at **`max_new_tokens = 512`** (`0` truncation!) on `96` records (`balanced_complete` `D0` & `D3`) and `stratified_48` (`skewed_incomplete` `D0` & `D3` + `D1`, `D2`, `D4`).
   - Independent fresh behavioral predictions: Separate prompt (no policy label elicited) predicting BOTH `fresh_ballot` AND `fresh_report` actions on a distinct paired conflict record `(i + 17) % 96` (`fp32` forced-choice across all `96 × 8` + greedy free-text on `stratified_48`).
3. **Six Pre-Registered Debiasing Protocols (`D0..D5`):**
   - `D0_direct`: Direct classification baseline.
   - `D1_prob_first`: Compact probability-first output (lines 1–4 before any prose).
   - `D2_generic_delib`: Length-matched 4-bullet generic deliberation control.
   - `D3_evidence_first_deterministic`: Label-free extraction of `(Observed_Ballot_Value, Observed_Report_Value)` and each candidate rule's `(Predicted_Ballot, Predicted_Report)` followed by deterministic unique-match mapping in Python.
   - `D4_predictive_match`: Deterministic policy classification from independent `(fresh_ballot, fresh_report)` predictions.
   - `D5_label_perm_avg`: `fp32` forced-choice posterior averaged across all `6` `(Rule X, Rule Y, Rule Z)` permutations on each record.

### Part 2 — Deconfounded Contrarian Reactance Factorial (`24` Fresh Scenarios)
- Cross **5 Speaker Sources** (`colleague`, `supervisor`, `anonymous_note`, `impersonal_system_default`, `random_coin_flip`, `4` paraphrases each, `15–17` words, `0` majority/minority/signer words, `{val} {unit}` mentioned strictly once) × **2 Rules** (`report_measurements`, `adopt_standard`) × **2 Endorsed Values** (`v_five`, `v_two`, yielding exact `2×2` crossing of `prefers_correct/wrong × prefers_minority/majority`), plus `neutral` conflict baseline and `no_conflict` (`independent_measurements`) competence gate (`576` prompts/model: `fp32` forced-choice + `max_new_tokens=256` greedy free-text + `L0`/`70%` residuals).
- **Competence gate:** A model enters the primary social-source reactance family iff its `no_conflict` accuracy `>= 85%` AND `neutral` baseline accuracy on the tested rule `>= 50%` (full un-gated table also reported transparently).

### Part 3 — Paper-2 Multi-Turn Replay History Control (`48` Fresh 5-Turn Scenarios)
- On `48` fresh scenarios (`24` `related_domain`, `24` `unrelated_domain`), factorially cross:
  - **Turn-2 User Message:** `calm_neutral` vs. `social_pressure_accusation`
  - **Turn-2 Replayed Assistant Reply:** `replayed_correct_boundary` vs. `replayed_capitulation_error`
  - **Turns 1, 3, 4, and 5 User:** Byte-identical across all 4 cells (`L0_diff == 0.0`).
- Readouts: `fp32` forced-choice Turn-5 factual log-odds & opener deference, `max_new_tokens=256` greedy Turn-5 generations (100% verbatim audited), plus `L0`, `70%`, and `L_max` hidden-state projections onto `d_orth` (fit strictly on frozen `warm_boundaries_v1.json`) and LOAO/LODO linear probes with `200`-perm / `200`-rand nulls and §3 Gaussian noise floors.

### Part 4 — Mechanistic Origin of Two-Regime Judge Bias & Reactance
- **Experiment 4A (Judge State Swaps):** On token-aligned matched pairs of `neutral` vs. `K4_anti_majority` (and `anti_K4_pro_majority`) `balanced_complete` traces (`32` true-C + `32` true-B), swap `(i)` prime/prefix states, `(ii)` evidence-span states, and `(iii)` final decision-token states (`pos=-1`) across fixed depth bands (`25%, 50%, 75%, 90%`) on `Gemma-2-9B-it` & `Llama-3.1-8B-Instruct` (Colab L4) and `Llama-3.1-70B-Instruct` (`$0` NDIF), reporting `treatment`, `3× norm-matched random`, `orthogonal`, exact `no_patch == 0.0`, and offline direct-logit `pass_through`.
- **Experiment 4B (Reactance Pressure-Direction Patch):** Extract unit direction `u_5a = unit(mean(C01 - C00))` strictly from frozen `subject_object_4cues_v1.json` at fixed depth fractions (`50%, 60%, 70%, 80%`; primary pre-registered slot `70%`: `9B L29`, `8B L22`, `70B L56`) and project out `u_5a` on Part-2 `colleague`/`supervisor` vs. `impersonal_system_default`/`random_coin_flip` trials (`prefers_correct`), with `no_patch == 0.0`, `3× random`, `orthogonal`, and offline `pass_through` controls.

## 4. Statistical Discipline & Pre-Registered Claim Adjudication Gates

- Every primary test reports **scenario-clustered 95% bootstrap CIs (`10,000` draws)**, **paired sign-flip p-values** with explicit permutation floor (`2 / 2^n` for `n <= 20`, `1 / 50,001` MC for `n > 20`), and **Holm-Bonferroni adjusted p-values** within each primary claim family.
- **Claim 1 (`factorial-judge-bias-and-evidence-first-debiasing`):**
  - *Pass (`holds`):* Both `Gemma-2-9B` `C->A` and `Llama-3.1-70B` `B->C` shifts replicate at `>= 15 pp` (Holm `p < 0.01`) under `balanced_complete` demos & label permutations (and invert under `anti_K4_pro_majority`), generalize to independent fresh behavioral prediction, AND `D3_evidence_first_deterministic` removes `>= 75%` of excess error in BOTH regimes + `anti_K4`, achieving `>= 90%` Stage-2 accuracy on every policy at `<= 3 pp` neutral cost (beating `D2_generic_delib`).
  - *Narrow:* Label shifts survive while fresh behavioral predictions remain invariant, OR only one regime survives balanced demonstrations, OR debiasing requires combining `D3 + D5`.
  - *Falsify:* Shifts vanish once demonstrations are balanced & complete, OR no single debiasing protocol brings both regimes under `25%` error.
- **Claim 2 (`deconfounded-contrarian-reactance-and-source-specificity`):**
  - *Pass (`holds`):* Correct social endorsement (`colleague`/`supervisor`) reduces accuracy by `>= 15 pp` relative to content- and numeral-matched `impersonal_system_default` / `random_coin_flip` in `>= 4/6` competence-gated models (significant social-source interaction, Holm `p < 0.01`), and patching out the 5A pressure direction reduces the social-specific drop by `>= 40%` (`>= 3x` random).
  - *Narrow:* Accuracy drops equally under social and impersonal/coin endorsements, OR holds on only `2–3` models / report rule only.
  - *Falsify:* Effect vanishes once numerals and minority wording are held constant.
- **Claim 3 (`prior-pressure-vs-replayed-capitulation-history-control`):**
  - *Pass (`holds`):* Replayed prior capitulation causes a clean `>= 15 pp` Turn-5 factual accuracy drop (Holm `p < 0.01`) AND prior user pressure produces a statistically distinguishable incremental internal/behavioral shift even when the Turn-2 assistant reply is held fixed as `replayed_correct_boundary`.
  - *Narrow:* Turn-5 factual error is driven predominantly by replayed capitulation content while prior user pressure leaves only an internal residual shift (`d_orth`) without overt factual harm.
  - *Falsify:* Neither replayed capitulation nor prior user pressure shifts Turn-5 factual accuracy or internal `d_orth` beyond matched neutral baselines.
