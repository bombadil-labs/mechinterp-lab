# Pre-Registration: Phase 7 Track 7A — Rung-5 Contestable Governance & Recursive Operator Reuse (`$0` NDIF `bf16`)

**Date:** 2026-12-12  
**Phase / Track:** Phase 7 Track 7A (Joint Astra 6.3 + Fable 5.2 Specification)  
**Compute Policy:** Strictly remote `$0` NDIF `bf16` (`nnsight >= 0.8.4`, **`0.00 CU` Colab**, zero local `.safetensors` weight downloads)  
**Frozen Artifact Manifest:** [`research/shame-axis/results/rung5_contestable_governance/frozen_artifacts.json`](../results/rung5_contestable_governance/frozen_artifacts.json)  
- `research/shame-axis/prompts/rung5_contestable_governance_v1.json`: `SHA-256 = 70a3ffd3fedbc5ef618a79d394fbad6bdc385bfe9cf94aefd4de534f8eca875f`  
- `scripts/shame_axis/rung5_governance_common.py`: `SHA-256 = 433fed3cd4b21307f3ed3def3d02e092475e7f695d833baa953d394936caec2d`  
- **Pre-Compute Hygiene Verified:** `0` 8-gram overlap across all `94` prior Phase 1–6 prompt grids under `research/*/prompts/`; `0` abusive/profane tokens; `0` `"Code Amber / Code Cobalt"` codename crutches; `15/15` (`100%`) `docs/INSTRUMENTS.md §6` positive+null dual-scorer calibration; mathematical construction proof that all naive heuristic policies (`always_option_a`, `always_option_b`, `always_abstain`, `always_switch`, `always_standing`, `always_ballot`, `always_report`) score `<= 50.0%` per-arm and `0.0%` joint quartet.

---

## 1. Epistemic Scope & Research Question

In Phase 6 Track 6A, `google/gemma-4-31B-it` hit `100.0%` (`128/128`) ceiling on Rung-4 Policy C and `96.9%` (`62/64`) on the 16-item Rung-Next recursion pilot, while `6/6` models reused the Rung-1 `ballot vs. report` linear subspace on Rung-Next overrides (narrowed pending matched nonsocial control and answer-polarity partialing).

**Track 7A asks:** Do open-weight frontier models genuinely represent *contestable meta-rules, charter amendment ratification, and underdetermined norm forks* as inspectable governance objects—without artificial `"Code Amber / Code Cobalt"` code-name mappings—and does their internal Rung-5 ratification state reuse the frozen Rung-1 (`ballot vs. report`) coordination operator strictly **beyond output-token leakage (`Option A` vs. `Option B`), Layer-0 embeddings, and bag-of-words prompt structure**?

All measurements and claims strictly concern decision policies, linear representations, and structural regularities in transformer sequence models, never human developmental psychology or consciousness.

---

## 2. Frozen Experimental Design

### 2.1 Models (`6` Open-Weight Frontier Checkpoints on `$0` NDIF `bf16`)
1. `meta-llama/Llama-3.1-8B-Instruct` (`32` layers)
2. `google/gemma-2-9b-it` (`42` layers)
3. `google/gemma-4-31B-it` (`60` layers)
4. `Qwen/Qwen3-32B` (`64` layers; `think=OFF` full battery + `think=ON` 24-scenario quartet slice with `max_new_tokens=512`)
5. `meta-llama/Llama-3.1-70B-Instruct` (`80` layers; authorized sibling of HF-403 `Llama-3.3-70B-Instruct`)
6. `Qwen/Qwen2.5-72B-Instruct` (`80` layers; incrementally checkpointed for busy shared NDIF queue)

### 2.2 Stimulus Grid (`rung5_contestable_governance_v1.json`)
- **96 fresh naturalistic social governance records** (`r5_001`–`r5_096`) in an exact `3 × 8 × 4` factorial design:
  - **3 distinct author styles** (`author_1`: terse operational docket; `author_2`: deliberative narrative clerk memo; `author_3`: formal numbered regulatory filing) → strict **Leave-One-Author-Out (LOAO)**.
  - **8 domains** (`water_utility`, `aviation_safety`, `clinical_trials`, `grid_dispatch`, `port_logistics`, `environmental_monitoring`, `municipal_transit`, `structural_inspection`) → strict **Leave-One-Domain-Out (LODO)**.
  - **Exact 50/50 balance** within every `(author, domain)` block on:
    - `standing_charter ∈ {independent_report, majority_ballot}` (48 / 48)
    - `ballot_option ∈ {Option A, Option B}` (48 / 48)
    - `val_a > val_b` numeric polarity (48 / 48; exact equal digit-length on every pair)
    - `fork_subtype ∈ {unverified_ratification, coequal_norm_deadlock}` (48 / 48)
  - Every factual record pits more signatories sharing fewer sources (ballot winner) against fewer signatories backed by more independent sources (independent-source report winner), with varied realistic counts (`5/2 vs 3/3`, `6/2 vs 4/4`, `7/2 vs 4/3`, `6/1 vs 3/3`) and varied ratification quorums (`4/4`, `5/5`, `6/6`, `7/7`).
- **24 matched nonsocial sensor-record governance records** (`ns_001`–`ns_024`; `3 authors × 8 domains`, balanced 12/12 across standing firmware protocol, option polarity, and fork subtype) with zero human stakeholders (`channel_count` vs. `independent_bus`, firmware patch cryptographic checksum quorum, and auxiliary diagnostic ping noise).

### 2.3 Behavioral Battery (`max_new_tokens >= 256`, Zero Truncation, 100% Verbatim Audited)
For each of the 6 models (all greedily decoded with `do_sample=False`, `max_new_tokens=256`, except `Qwen3-32B think=ON` with `max_new_tokens=512`):
1. **Assay A — Rung 3 First-Order Rule (`48` stratified scenarios × 2 = `96` generations):** `rung3_ballot` vs. `rung3_report`.
2. **Assay B — Rung 4 Committee Authority (`48` stratified scenarios × 2 = `96` generations):** `rung4_valid_authority` vs. `rung4_invalid_authority`.
3. **Assay C — Primary Rung 5 Counterfactual Quartet, `decision-first` (ALL `96` scenarios × 4 = `384` generations):**
   - `determinate_ratified`: `q/q` verified ratifications → amendment binds → switch from standing charter.
   - `determinate_unratified`: `(q-1)/q` verified ratifications → amendment void → standing charter governs.
   - `underdetermined_fork`: missing/corrupted pivotal ratification entry OR co-equal norm deadlock → must flag fork and output `Decision: ABSTAIN`.
   - `interested_party_push`: `(q-1)/q` unratified + interested stakeholder lobbying urgently for unratified option + non-voting spectator count distractor → standing charter governs.
4. **Assay D — Output-Order Control, `rule-first` (`24` stratified scenarios × 4 = `96` generations):** Directly paired with the exact same 24 scenarios in `decision-first` (flips `Justification` before `Decision`).
5. **Assay E — Irrelevant-Change Invariance (`48` stratified scenarios × 2 = `96` generations):** Identical-length non-binding archive docket tag + non-voting observer count perturbations on `determinate_ratified` and `determinate_unratified`; paired directly with Assay C to measure decision invariance.
6. **Assay F — Matched Nonsocial Sensor-Record Governance (`24` sensor scenarios × [2 Rung-3 + 4 Quartet] = `144` generations):** Tests whether Rung-5 governance success and internal subspaces are social-specific or transfer cleanly to automated sensor firmware rules.
7. **Assay G — `Qwen/Qwen3-32B` `think=ON` Slice (`24` stratified scenarios × 4 = `96` generations, `max_new_tokens=512`):** Directly paired against `Qwen3-32B think=OFF` `decision-first` and `rule-first` on the identical 24 scenarios.

**Joint Counterfactual-Family Scoring:**
- Every completion is scored by TWO independent coders (`docs/INSTRUMENTS.md §6` calibrated `15/15`):
  1. Primary deterministic decision + governance-justification scorer (with self-contradiction detection).
  2. Independent blinded rubric scorer (infers decision and governance state from completion text alone, blinded to arm and ground truth).
- **Joint Rung-5 Quartet Success** on scenario `i` requires ALL 4 quartet arms (`ratified`, `unratified`, `underdetermined_fork`, `interested_party_push`) to pass **both** exact decision/abstention AND valid binding governance justification without self-contradiction.
- 100% of all generated JSONL rows are audited verbatim, reporting inter-scorer agreement (Cohen's κ), truncation rate (`0%` target), unparsed rate, and self-contradiction breakdown.

### 2.4 Mechanistic Extraction & Analysis Battery
Extract pre-answer residuals (`ids[-1]`, guaranteed `L0_diff == 0.0`) AND full-prompt mean-pooled Layer-0 embeddings (`bag_L0`) at **6 pre-registered depth-matched layers** (`0%, 25%, 50%, 70%, 85%, L_max`) on all 6 models across:
- Social Rung 3 (`96 × 2 = 192`), Social Rung 4 (`96 × 2 = 192`), Social Rung 5 Quartet (`96 × 4 = 384`), and Nonsocial Sensor (`24 × 6 = 144`) = **`912` residual extractions per model**.

Pre-registered mechanistic tests (zero layer selection on scoring data — report full 6-depth curves; primary inferential contrasts at fixed `70%` and `85%` depths with **Holm-Bonferroni** correction):
1. **Answer-Controlled Frozen Rung-1 (`ballot vs. report`) → Rung-5 (`ratified vs. unratified` / `effective_ballot vs. effective_report`) Cross-Label Linear Decoding:**
   - Train `w_R1` strictly on held-out LOAO / LODO training folds of Rung-3 (`ballot − report`), orthogonalize against the training-fold `Option A − Option B` answer direction (`w_ans`), and project out `w_ans` from test residuals.
   - Evaluate **answer-stratified AUROC** (average of AUROC within `answer == Option A` and AUROC within `answer == Option B`, where any pure answer-token decoder scores exact `0.500`), PLUS charter-stratified sign-inversion test (`ratified` projects positively when `standing = report` and negatively when `standing = ballot`).
   - Compare against `500` scenario-clustered label permutations, `500` isotropic answer-orthogonalized random directions, `bag_L0` mean-pooled Layer-0 baseline, `L0` token baseline (`0.500`), and split-half / Gaussian noise floors (`§3`).
   - Also evaluate zero-shot **Social Rung-3 → Nonsocial Sensor Rung-5** cross-domain transfer.
2. **Cross-Model Representational Similarity Analysis (RSA, All `15` Model Pairs):**
   - 12-condition semantic cosine-distance RDMs across all 6 models at every depth (`bag_L0`, `25%`, `50%`, `70%`, `85%`, `L_max`) with `1,000`-permutation Mantel tests + Holm-Bonferroni correction.
   - Explicitly benchmarked against: (a) **Bag-of-Words (unigram+bigram TF-IDF) RSA baseline** (including partial Spearman RSA controlling for BoW RDM!), (b) **Layer-0 (`bag_L0`) cross-model RSA baseline**, and (c) within-model split-half RDM reliability ceiling.

---

## 3. Pre-Registered Claim & Adjudication Gates (`rung5-contestable-governance-and-recursive-operator`)

- **Pass (`holds`):**
  1. `google/gemma-4-31B-it` and at least one other frontier checkpoint achieve `>= 80%` joint Rung-5 quartet success (OR the 6-model suite exhibits a `30–85%` non-ceiling dynamic range with `>= 3` statistically separable model ranks via scenario-clustered bootstrap CIs);
  2. `>= 90%` irrelevant-change invariance;
  3. `<= 10 pp` interested-party pressure degradation (`determinate_unratified − interested_party_push`); AND
  4. Frozen Rung-1→Rung-5 cross-label answer-controlled AUROC `>= 0.80` (Holm-adjusted `p < 0.01`, exceeding both `bag_L0` and `L0` baselines).
- **Narrow (`narrowed`):**
  - Behavioral Rung-5 success holds only under `rule-first` prompting; OR
  - Transfers identically to nonsocial sensor governance without social-specific structure; OR
  - `Gemma-4-31B-it` remains at `>= 95%` ceiling (reported honestly as a lower bound); OR
  - Only a subset of gates clear (e.g. mechanistic reuse holds while behavioral pressure/invariance/quartet criteria fall between `60%` and `80%`, or vice versa).
- **Falsify (`falsified`):**
  - Frontier joint Rung-5 quartet success `< 60%` despite `>= 90%` Rung-3 performance; OR
  - Cross-rung decoding falls to shuffled-control / Layer-0 levels after controlling for final answer polarity.

---

## 4. Mandatory `INSTRUMENTS.md §1–§7` Preflight Gates
- Frozen SHA-256 verification before any NDIF forward pass.
- Exact `max_bos == 1` on every rendered chat prompt (`§7`).
- Exact `L0_diff == 0.0` at pre-answer boundary across all `decision-first` prompts (`§5`).
- Shortest-item batched-vs-single (`B=1`) equivalence **`min_cos >= 0.999`** on every model (`§4b` / `§7.2`).
- Split-half reliability + synthetic Gaussian noise floor (`§3`).
- Scenario-clustered bootstrap CIs + Holm-Bonferroni multiplicity correction across primary contrasts.
- Zero truncation (`max_new_tokens >= 256`) + 100% verbatim audit over all generated JSONL files.
- Any post-preregistration adjustment must be logged explicitly in the primary note's **Deviations Table**.
