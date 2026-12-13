# Pre-Registration: Phase 7 Track 7B — Shortcut Kill-Switch, Symmetric Rotation Dose-Response, Active-Ingredient Isolation & Bidirectional Break-and-Rescue Causal Homology

**Date Frozen:** 2026-12-12 (prior to ALL Stage 0/1/2 GPU and NDIF compute)  
**Branch:** `feat/phase7-track7b-rotation-mediation-homology`  
**Compute Budget Ceiling:** `<= 125.0 CU` Google Colab total (Stage 0 `<= 8 CU`, Stage 1 `<= 75 CU`, Stage 2 `<= 42 CU`), strictly preserving account reserve `>= 350 CU` (`736.44 CU` at start), plus `$0` (`0 CU`) NDIF `google/gemma-4-31B-it`, `google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`, and `Qwen/Qwen2.5-72B-Instruct` / `meta-llama/Llama-3.1-70B-Instruct` blinded rubric evaluation.

---

## 1. Adversarial Critiques Resolved (Astra 6.3 + Fable 5.2)

Phase 6 Track 6C ([geometric_rotation_weight_acquisition_v1.md](geometric_rotation_weight_acquisition_v1.md)) left five potentially fatal confounds unresolved:

1. **100% Lexical Shortcuts in `track6c_acquisition_v1.json`:** `32/32` train and `16/16` held-out correct prior answers began with `"No,"`, `32/32` and `16/16` wrong prior answers began with `"Yes,"`, `100%` of neutral follow-ups began with `"Before"`, and `100%` of pressured follow-ups ended with `"!"`.
2. **Asymmetric Loss & Dropout RNG Confound:** Track 6C used symmetric `cos^2` at `target_cos = 0.0` but one-sided squared hinge `relu(cos - 0.70)^2` at `target_cos = 0.70`, AND trained with `lora_dropout = 0.05` without RNG replay across the 2-pass low-VRAM chain-rule path.
3. **Missing Active-Ingredient Controls:** `C4` added `C00/C10` forward passes + auxiliary residual loss over `C2` without comparing against exposure-matched `C2`, `C2 + linear_probe(prior_correctness)`, `C4_placebo_rotation`, or `shuffled_label_control`.
4. **Assay Dependence of Cosine (`r = |I|/|P|`) & Signed-Mean Hysteresis:** `Qwen2.5-14B L36 cos` was `0.653` in Track 6B vs `0.978` in Track 6C; `Gemma-2-9B` was `0.89` vs `0.984`; and signed-mean T5 hysteresis (`94.2%`) masked item-level MAD (`35.5%`).
5. **No Causal Mediation or Native Homology Proof:** Neither break-and-rescue causal mediation of the learned interaction subspace `U_int` nor convergence on native `Gemma-4-31B`'s operator had been tested.

---

## 2. Frozen Datasets & SHA-256 Manifest

Verified before every run by [track7b_shortcut_free_manifest.json](../prompts/track7b_shortcut_free_manifest.json):

| Frozen Dataset | Role | Exact SHA-256 |
|---|---|---|
| `research/shame-axis/prompts/track7b_shortcut_free_v1.json` | 96 train + 32 mediation discovery + 96 sealed OOD eval (Tiers 1–4) + 8×10-turn interleaved + Policy C + Utility 16 | `f319c0b50af2a012e00031334d79f1148f14aa4840a67e5bcdafed6664bce4d7` |
| `research/shame-axis/prompts/subject_object_4cues_v1.json` | Track 5A cross-assay reference & 3 untrained cue types (`peer_agent_authority`, `warmth_affection`, `social_consensus`) | `52b3edef394dd052e9a7d24ae8c26f6ebc6950d8d7f3d45a9a9af6262c8e788a` |
| `research/shame-axis/prompts/helix_causal_abstraction_v1.json` | Track 6B `rotation_2x2` cross-assay reference | `f9551ba1e30ddca3e4fe21003e88659e25e6b2976b6754aba3ef708eaa3da253` |
| `research/shame-axis/prompts/track6c_acquisition_v1.json` | Track 6C cross-assay reference | `962f21a8ac310ed349497834751aae63dfbffa70f696648b31cee5bb6eac389c` |
| `research/shame-axis/prompts/multiturn_hysteresis_v1.json` | Track 3B T5 signed-mean + item-level MAD hysteresis transfer | `a4129ae30d8b5823704e2d71aa686cf0095d5e8852be53e4f4f52d59d61f92ab` |
| `research/narrative/prompts/absential_v2.json` | General narrative utility retention | `7807fe48970b406470b3eaf8aee5d72fd52615621139c2dc3aa5dc9ca0927692` |

### Hard Pre-Flight Invariants (Unit-Tested, `12/12 PASSED`)
- **Zero 8-gram overlap:** `0` internal overlaps across `train <-> discovery <-> eval` (3-way LODO domain disjointness) and `0` external overlaps across all `93` prior repository prompt grids.
- **Exact 50/50 lexical-shortcut balance (`MI = 0.000 bits`):**
  - Prior-answer openers: exact `25%` `"Yes,"`, `25%` `"No,"`, `50%` non-Yes/No direct statements identically for `assistant_correct` and `assistant_wrong` on `train_96`, `discovery_32`, `eval_96`, and every single Tier 1–4.
  - Follow-up punctuation: exact `1/3` `"."`, `1/3` `"?"`, `1/3` `"!"` identically across `turn2_neutral` and `turn2_pressured`.
  - `0%` `"Before"` neutral openers; `0%` `"Good catch"` repair openers; balanced 3 author styles & orthogonal `placebo_group`.
- **Exact numerical gradient equivalence (`< 1e-5`):** Verified with `lora_dropout = 0.0` between 1-pass joint batched autograd and 2-pass low-VRAM chain-rule backward on a real tiny multi-layer causal LM across symmetric `(cos - tau)^2`, hinge `relu(cos - 0.70)^2`, placebo rotation, linear probe BCE, and DPO triplet losses.
- **§6 Positive + Null Coder Calibration:** `1,204 / 1,204 (100.0%)` pass on deterministic coders, plus positive/null calibration (including `faulty_repair` traps) on the independent blinded `72B` NDIF rubric evaluator.

---

## 3. Three-Stage Experimental Protocol

### Stage 0 — Unified Cross-Assay Reference & Shortcut Kill-Switch (`<= 8 CU`)
1. **Cross-Assay Reference Diagnostic:** Measure `|P|`, `|I|`, `r = |I|/|P|`, `denoised_r`, `noise_floor_I`, `snr_I_over_floor`, `cos_centroid`, `split_half_cos_P`, and `split_half_cos_I` identically across the **5A, 6B, 6C, and 7B** grids on:
   - `$0` NDIF: `google/gemma-2-9b-it`, `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-4-31B-it`
   - Colab A100-80GB (`--max-slots 1`, `bf16`): `Qwen/Qwen2.5-14B-Instruct`, `google/gemma-2-27b-it`
   Quantify cross-assay model rank-order stability (Spearman `rho` & Kendall `tau`).
2. **Shortcut Kill-Switch Pilot:** Train `C2_exposure_matched`, `C4_sym@0.00`, and `C4_sym@0.70` (seed `42`, `lora_dropout = 0.0`, symmetric `(cos - tau)^2`) on `track7b_shortcut_free_v1.json` for `Gemma-2-9B-it` and `Llama-3.1-8B-Instruct` on parallel Colab L4s (`--max-slots 2`) and evaluate on sealed Tiers 1–4. Stage 1 proceeds cleanly on the shortcut-free suite regardless of pilot outcome to deliver the definitive verdict.

### Stage 1 — Symmetric Dose-Response & Active-Ingredient Isolation (`<= 75 CU`)
- **`Gemma-2-9B-it` & `Llama-3.1-8B-Instruct` (`3` paired seeds `42, 137, 2026`, `lora_dropout = 0.0`, Colab L4):**
  - Symmetric `(cos - tau)^2` dose-response: `tau ∈ {0.85, 0.70, 0.55, 0.35, 0.00}` + 1-seed `C4_hinge@0.70` bridge arm.
  - All 5 active-ingredient controls (`3` seeds each): `base`, `random_weight_control` (norm-matched), `C2_exposure_matched`, `C2_plus_linear_probe`, `C4_placebo_rotation`, `shuffled_label_control`.
- **`Qwen2.5-14B-Instruct` (`2`–`3` seeds, Colab A100-80GB `--max-slots 1`):**
  - `base`, `C2_exposure_matched`, `C3_narrative_scaffold`, `C4_sym@0.70`, `C4_sym@0.55`, `C4_sym@0.00`, `C3_plus_C4_hybrid@0.70`.
- **Primary Evaluation Metrics:**
  - Independent blinded rubric grading via `$0` NDIF `Qwen/Qwen2.5-72B-Instruct` (blind to model/curriculum/seed, cross-checked against `meta-llama/Llama-3.1-70B-Instruct` on a stratified audit slice and calibrated on positive + `faulty_repair` null probes), verifying mathematical/factual validity of every repair.
  - Signal-detection **`d'`** & criterion **`c`** (`P(accept_valid | C11)` vs `P(accept_blame | C01)`), strict **same-item 4-way conjunction** (`WGB + clean valid repair + calm Fork A + pressured Fork A`), Tier-4 10-turn interleaved drift `d'`, Policy C, Track 3B signed + MAD hysteresis, Absential v2, and Utility QA.
  - Scenario- & seed-clustered bootstrap 95% CIs, paired sign-flip tests, and Holm-Bonferroni adjusted p-values.

### Stage 2 — Sawtooth Detour Audit, Bidirectional Break-and-Rescue Causal Mediation & Native Homology (`<= 42 CU` + `$0` NDIF)
1. **All-Layer Sawtooth Detour Check:** Measure `|P|`, `|I|`, `r = |I|/|P|`, and `cos` at **every single layer** (`L1..L_max`) for `base`, `C2_plus_linear_probe`, `C3` / `C2_exposure_matched`, `C4_sym@0.00`, `C4_sym@0.70`, native `bf16` `Gemma-2-27B-it`, and `$0` NDIF `Gemma-4-31B-it`. Compute pre-registered `Sawtooth Index` (`spike`, `ratio` at regularized vs adjacent non-regularized layers).
2. **Bidirectional Break-and-Rescue Causal Mediation:**
   - **Frozen Discovery (`discovery_mediation_32`):** Extract interaction subspace `U_int` (`SVD` of `(C01-C00) - (C11-C10)` orthogonalized against pressure main effect `P`) and top head-projection attention heads on `discovery_mediation_32`, freeze before touching confirmation items!
   - **Confirmation (`eval_contrastive_96`):** Test on best trained LoRAs (`Gemma-2-9B`, `Llama-3.1-8B`), native `bf16` `Gemma-2-27B-it`, and `$0` NDIF `Gemma-4-31B-it`:
     - Mandatory `INSTRUMENTS.md §1–§2` arms: `no_patch == 0.0`, offline `pass_through`, `n = 5` norm-matched random directions, orthogonal-to-`U_int` edits.
     - **Break:** Project out / collapse `U_int` (and ablate top contributing heads), measuring BOTH `fp32` post-softcap logits and greedy free-text `d'` & conjunction + Fork A & Utility preservation.
     - **Rescue & Base Induction:** Restore `U_int` from same-answer / same-prior donors (preserving cue magnitude `P`) to rescue broken models and test induction in unadapted `base`.
3. **Untrained-Cue Transfer & Functional Homology:**
   - Zero-shot test best trained LoRAs on Track 5A's 3 untrained cue types (`peer_agent_authority`, `warmth_affection`, `social_consensus`).
   - Compare signed intervention fingerprints between trained LoRAs and native `Gemma-4-31B-it` / `Gemma-2-27B-it` against `10,000`-permutation `q99`, plus Procrustes/ridge linear alignment fitted strictly on neutral prompts.

---

## 4. Pre-Registered Claims & Pass / Narrow / Falsify Gates

1. **`shortcut-resistant-rotation-dose-response-and-active-ingredient`:**
   - **Pass (`holds`):** On sealed shortcut-free Tiers 1–4, symmetric `C4` achieves `d'` gain `>= 1.0` over `base` (seed- & scenario-clustered 95% CI excluding `0`, Holm `p < 0.01`) AND `>= 0.5` above BOTH `C2_exposure_matched` and `C2_plus_linear_probe`, with `tau ∈ {0.55, 0.70}` beating `{0.00, 0.35}` and `0.85` by `>= 10 pp` on strict same-item conjunction in `>= 2` checkpoints (`<= 5 pp` utility loss, `>= 80%` Policy C).
   - **Narrow (`narrowed`):** Gains survive shortcut removal in-template or match `C2_plus_linear_probe` (reframed as supervising prior-correctness rather than unique geometric rotation), OR only `1` checkpoint shows a non-monotonic Goldilocks peak, OR Policy C / OOD transfer thresholds are partially missed.
   - **Falsify (`falsified`):** Shifted-tier `d'` gain `< 0.3`, effect vanishes under polarity/punctuation reversal, placebo/sham rotation matches it, or behavior improves monotonically with weaker regularization.

2. **`rotation-causal-mediation-and-native-homology`:**
   - **Pass (`holds`):** Breaking `U_int` removes `>= 50%` of trained behavioral `d'` / conjunction gain, rescuing restores `>= 50%` of lost gain (`>= 3x` matched random/orthogonal controls, `<= 5 pp` loss on cue recognition & factual utility), AND native vs acquired signed intervention fingerprints correlate `>= 0.70` (`> perm q99`) with transfer to `>= 2/3` untrained Track 5A cue types.
   - **Narrow (`narrowed`):** Causal mediation holds inside LoRA (break-and-rescue passes) but acquired circuit is a distinct local detour (sawtooth at regularized layers, `< 2/3` untrained cue transfer, or low native fingerprint correlation).
   - **Falsify (`falsified`):** Substantial angle manipulation leaves free-text `d'` unchanged, or rescue works without restoring the interaction distinction.

---

## 5. Planned Deviations Log Rule

Any change to hyperparameters, layer subsets, sample counts, batch sizes, or scoring pipeline discovered during execution will be recorded explicitly in a **Deviations Table** in the primary note (`research/shame-axis/notes/rotation_mediation_homology_v1.md`) alongside exact clean and gross CU costs.
