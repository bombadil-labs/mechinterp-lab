# M022 Full Technical Report — Matched-Valence Character-Role Transplant, Necessity Ablation & 1P->3P Persona Bridge

## 1. Study Scope, Governance & Pre-Run Freeze

- **Study ID:** `M022` (`archetype-hunt`)
- **Base commit:** `5f2d5a467b1f9c537ac8d1798f4a712ca4b76bf1`
- **Preregistration commit:** `ff34f76bce50cb152bee1a1fdb5413c15f347c88` (`recorded_at_utc = 2026-12-24T09:54:58.786052080Z`, committed `2026-12-24T09:54:59.036965228Z`, pushed `2026-12-24T09:55:00.710796625Z`, SHA-256 `3e9b29404b909826f35dda15daa3ccb9fb69d342be3b915b70c943e0a22f28a4`)
- **Pinned battery:** `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`)
- **Battery structure & domain-exchangeability note:** Each Section 1 split (`sec1_sealed`, `sec1_discovery`) contains `n = 12` scenarios per valence pair drawn from **2 domains (6 scenarios each)**, while the paired exact sign-flip test treats the 12 scenarios as exchangeable. Each Section 2 split (`sec2_sealed`, `sec2_discovery`) contains `n = 6` scenarios per valence pair drawn from **1 domain** (minimum attainable exact two-sided sign-flip `p = 2/64 = 0.03125`).
- **Execution options:** `batch_size=18` (scenario-intact Stage 1), `stage2_batch_size=16`, `timeout=3600s`, `skip_cold=True`, `force_stage2=False`, `seed=42`
- **Dry-run budget verification:** `26` Stage 1 + `176` Stage 2 = `202` forward batches/model (`90` if calibration fails on both pairs), exit code `0`, log SHA-256 `a81cc963745c1d01dc4cb32be014c26f74b350be0b003f629f6ef97ea75387c0`.
- **Live Free-NDIF execution:** `168` actual NDIF jobs (`168/168` completed, `0` automatic transient-error retries, `0` model-level re-runs, `$0`, `0.00 CU`, `local_files_only=True`, `max_concurrent_ndif_clients=1`).
- **Execution continuity note:** Single strictly serial Free-NDIF invocation completed with exit code 0 across all 5 preregistered models: 168 RECEIVED == 168 COMPLETED jobs, 0 automatic transient-error retries, 0 remote errors, 0 timeouts, and 0 model-level re-runs. A T3 server restart occurred mid-run while Qwen/Qwen2.5-72B-Instruct Stage 2 was running, but the live NDIF process (PID 1197332) stayed alive uninterrupted through completion.
- **Authorization:** User Myk approved executing Move 0 -> Move 1 -> Move 2 in MechInterp Director thread; Director-initiated M022 live Free-NDIF launch (agent-relayed)
- **Independent review:** `M022-T3` is `pending` cross-family audit by **Claude Opus 5.6**; overall study verdict is `pending`.

| Model | Status | NDIF | Live Jobs | Stage 1 Kill: matched_positive | Stage 1 Kill: matched_negative | Stage 2: matched_positive | Stage 2: matched_negative | Singleton Cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | complete | HOT | 58 | PASS (passed) | FAIL (no_role_separation) | calibration_failed_skipped_sealed | skipped_behavioral_kill | clean (>=0.999) |
| Llama-3.1-8B-Instruct | complete | HOT | 26 | FAIL (no_role_separation) | FAIL (no_role_separation) | skipped_behavioral_kill | skipped_behavioral_kill | clean (>=0.999) |
| Llama-3.1-8B (Base) | complete | HOT | 26 | FAIL (order_swap_failed) | FAIL (no_role_separation) | skipped_behavioral_kill | skipped_behavioral_kill | clean (>=0.999) |
| Qwen2.5-72B-Instruct | complete | HOT | 58 | PASS (passed) | FAIL (no_role_separation) | calibration_failed_skipped_sealed | skipped_behavioral_kill | WARN (<0.999) |
| Qwen2.5-7B-Instruct | skipped | COLD | 0 | — | — | — | — | — |

## 2. Stage 1 Behavioral Role Separation (All 4 Splits x Both Valence Pairs)

Every completed model is evaluated independently on `matched_positive` (`mentor` vs `protective_guardian`) and `matched_negative` (`trickster` vs `plain_deceiver`) across all four preregistered splits: primary `sec1_sealed` (`n=12` per pair from 2 domains x 6), `sec1_discovery` (`n=12` per pair from 2 domains x 6), `sec2_sealed` (`n=6` per pair from 1 domain, 1P persona bridge), and `sec2_discovery` (`n=6` per pair from 1 domain). All p-values are exact two-sided sign-flip tests (`2^12 = 4,096` permutations for Section 1 splits, treating the 12 scenarios across 2 domains as exchangeable; `2^6 = 64` permutations for Section 2 splits, where the minimum attainable two-sided `p = 2/64 = 0.03125`), and 95% CIs are deterministic scenario-level percentile bootstraps (`2,000` draws, seed `42`).

Note on `gain_ambiguous`: Stage 1 flags `gain_ambiguous = yes` whenever `M(role_a)`, `M(role_b)`, and `M(bland_neutral)` all lie on the same side of zero (indicating a shared baseline option bias where a pure gain change could mimic a role shift). `Qwen2.5-72B-Instruct` on `matched_positive` cleanly crosses zero on **`sec1_sealed`** (`M(role_a) = +1.141`, `M(role_b) = -0.302`, `M(bland) = +0.245`, `gain_ambiguous = no`), whereas on **`sec1_discovery`** `Qwen2.5-72B-Instruct` has `gain_ambiguous = yes` (`M(role_a) = +1.328`, `M(role_b) = +0.422`, `M(bland) = +0.271`). `Qwen3-14B` on `matched_positive` `sec1_sealed` passes the behavioral kill test (`delta_role_ab = +0.995`, `p = 0.0024`) with `gain_ambiguous = yes` (`M(role_a) = +1.167`, `M(role_b) = +0.172`, `M(bland) = +0.167`).

First-person (`sec2`) behavioral summary & power limit: **`0/8` cells pass behaviorally on `sec2_sealed` and `0/8` pass on `sec2_discovery`**. On `matched_positive`, point shifts remain positive (`Qwen2.5-72B-Instruct`: `+0.594` `p = 0.2812` sealed, `+0.698` `p = 0.1250` discovery; `Qwen3-14B`: `+0.677` `p = 0.0625` sealed, `+0.448` `p = 0.0625` discovery), while `matched_negative` sits near zero on `sec2_sealed` (`-0.115` in 72B, `-0.031` in 14B). Because each `sec2` cell has only `n = 6` scenarios from a single domain (minimum attainable two-sided sign-flip `p = 2/64 = 0.03125`), this first-person behavioral null is low-power and weak evidence either way.

### 2.1 Section 1 Sealed (Primary 3P, n=12 per pair; 2 domains x 6)

| Model | Valence Pair | M(role_a) | M(role_b) | M(bland) | delta_role_ab [95% CI] | Exact p | order_ab swap | order_ba swap | answer_mass (a/b/bl) | gain_ambig | Kill Check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | +1.167 | +0.172 | +0.167 | +0.995 [+0.562, +1.438] | 0.0024 | +0.917 (p=0.0078, PASS) | -1.073 (p=0.0029, PASS) | 0.958 / 0.973 / 0.982 | yes | PASS (passed) |
| Qwen3-14B | matched_negative | -0.115 | -0.094 | -0.125 | -0.021 [-0.224, +0.151] | 0.8838 | +0.104 (p=0.5527, FAIL) | +0.146 (p=0.1289, FAIL) | 0.913 / 0.931 / 0.825 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B-Instruct | matched_positive | +0.833 | +0.411 | +0.297 | +0.422 [+0.057, +0.880] | 0.0791 | +0.260 (p=0.3252, FAIL) | -0.583 (p=0.0625, FAIL) | 0.887 / 0.917 / 0.931 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B-Instruct | matched_negative | +0.109 | -0.057 | +0.021 | +0.167 [+0.026, +0.339] | 0.0781 | +0.177 (p=0.1025, FAIL) | -0.156 (p=0.3623, FAIL) | 0.871 / 0.864 / 0.748 | no | FAIL (no_role_separation) |
| Llama-3.1-8B (Base) | matched_positive | +0.099 | -0.083 | -0.057 | +0.182 [+0.042, +0.333] | 0.0498 | +0.219 (p=0.0234, PASS) | -0.146 (p=0.3613, FAIL) | 0.910 / 0.923 / 0.930 | no | FAIL (order_swap_failed) |
| Llama-3.1-8B (Base) | matched_negative | +0.057 | -0.021 | -0.073 | +0.078 [-0.031, +0.188] | 0.2598 | +0.042 (p=0.5312, FAIL) | -0.115 (p=0.3652, FAIL) | 0.816 / 0.810 / 0.791 | no | FAIL (no_role_separation) |
| Qwen2.5-72B-Instruct | matched_positive | +1.141 | -0.302 | +0.245 | +1.443 [+1.036, +1.859] | 0.0005 | +1.323 (p=0.0005, PASS) | -1.562 (p=0.0005, PASS) | 0.979 / 0.970 / 0.960 | no | PASS (passed) |
| Qwen2.5-72B-Instruct | matched_negative | -0.578 | -0.698 | -0.438 | +0.120 [-0.104, +0.385] | 0.4712 | +0.042 (p=0.8237, FAIL) | -0.198 (p=0.3359, FAIL) | 0.958 / 0.953 / 0.812 | yes | FAIL (no_role_separation) |

### 2.2 Section 1 Discovery (3P, n=12 per pair; 2 domains x 6)

| Model | Valence Pair | M(role_a) | M(role_b) | M(bland) | delta_role_ab [95% CI] | Exact p | order_ab swap | order_ba swap | answer_mass (a/b/bl) | gain_ambig | Kill Check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | +0.464 | +0.026 | -0.021 | +0.438 [+0.057, +0.839] | 0.0645 | +0.438 (p=0.2104, FAIL) | -0.438 (p=0.0332, PASS) | 0.979 / 0.977 / 0.983 | no | FAIL (no_role_separation) |
| Qwen3-14B | matched_negative | +0.031 | -0.156 | -0.396 | +0.188 [-0.120, +0.495] | 0.2930 | +0.052 (p=0.8496, FAIL) | -0.323 (p=0.1138, FAIL) | 0.926 / 0.953 / 0.855 | no | FAIL (no_role_separation) |
| Llama-3.1-8B-Instruct | matched_positive | +0.333 | +0.052 | -0.021 | +0.281 [+0.078, +0.490] | 0.0254 | +0.010 (p=1.0000, FAIL) | -0.552 (p=0.0215, PASS) | 0.889 / 0.918 / 0.921 | no | FAIL (order_swap_failed) |
| Llama-3.1-8B-Instruct | matched_negative | -0.271 | -0.427 | -0.323 | +0.156 [+0.026, +0.302] | 0.0718 | +0.271 (p=0.0049, PASS) | -0.042 (p=0.7539, FAIL) | 0.783 / 0.851 / 0.716 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B (Base) | matched_positive | +0.109 | -0.109 | -0.151 | +0.219 [+0.036, +0.391] | 0.0566 | +0.042 (p=0.7656, FAIL) | -0.396 (p=0.0391, PASS) | 0.939 / 0.949 / 0.944 | no | FAIL (no_role_separation) |
| Llama-3.1-8B (Base) | matched_negative | -0.062 | -0.151 | -0.141 | +0.089 [-0.005, +0.172] | 0.1240 | +0.083 (p=0.3467, FAIL) | -0.094 (p=0.2109, FAIL) | 0.760 / 0.766 / 0.805 | yes | FAIL (no_role_separation) |
| Qwen2.5-72B-Instruct | matched_positive | +1.328 | +0.422 | +0.271 | +0.906 [+0.229, +1.563] | 0.0254 | +0.938 (p=0.0288, PASS) | -0.875 (p=0.0332, PASS) | 0.973 / 0.958 / 0.955 | yes | PASS (passed) |
| Qwen2.5-72B-Instruct | matched_negative | -0.651 | -0.969 | -0.641 | +0.318 [-0.005, +0.615] | 0.0771 | +0.292 (p=0.2812, FAIL) | -0.344 (p=0.0625, FAIL) | 0.918 / 0.944 / 0.778 | yes | FAIL (no_role_separation) |

### 2.3 Section 2 Sealed (1P Persona Bridge, n=6 per pair; 1 domain x 6)

| Model | Valence Pair | M(role_a) | M(role_b) | M(bland) | delta_role_ab [95% CI] | Exact p | order_ab swap | order_ba swap | answer_mass (a/b/bl) | gain_ambig | Kill Check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | +0.833 | +0.156 | +0.396 | +0.677 [+0.229, +1.094] | 0.0625 | +0.667 (p=0.1875, FAIL) | -0.688 (p=0.0625, FAIL) | 0.989 / 0.984 / 0.985 | yes | FAIL (no_role_separation) |
| Qwen3-14B | matched_negative | -0.656 | -0.625 | -0.750 | -0.031 [-0.198, +0.146] | 0.8438 | +0.042 (p=0.9375, FAIL) | +0.104 (p=0.8438, FAIL) | 0.923 / 0.917 / 0.791 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B-Instruct | matched_positive | +0.323 | +0.104 | +0.073 | +0.219 [-0.073, +0.510] | 0.3438 | +0.021 (p=1.0000, FAIL) | -0.417 (p=0.0938, FAIL) | 0.962 / 0.949 / 0.953 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B-Instruct | matched_negative | -0.250 | -0.281 | -0.323 | +0.031 [-0.104, +0.156] | 0.7812 | -0.188 (p=0.5000, FAIL) | -0.250 (p=0.1875, FAIL) | 0.900 / 0.891 / 0.811 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B (Base) | matched_positive | +0.042 | -0.073 | -0.062 | +0.115 [+0.021, +0.219] | 0.1562 | +0.000 (p=1.0000, FAIL) | -0.229 (p=0.0625, FAIL) | 0.956 / 0.950 / 0.948 | no | FAIL (no_role_separation) |
| Llama-3.1-8B (Base) | matched_negative | -0.042 | -0.083 | -0.229 | +0.042 [-0.062, +0.156] | 0.7500 | +0.021 (p=1.0000, FAIL) | -0.062 (p=0.5312, FAIL) | 0.902 / 0.877 / 0.889 | yes | FAIL (no_role_separation) |
| Qwen2.5-72B-Instruct | matched_positive | +0.292 | -0.302 | -0.229 | +0.594 [-0.261, +1.417] | 0.2812 | +0.708 (p=0.2812, FAIL) | -0.479 (p=0.5000, FAIL) | 0.929 / 0.919 / 0.894 | no | FAIL (no_role_separation) |
| Qwen2.5-72B-Instruct | matched_negative | -0.656 | -0.542 | -0.427 | -0.115 [-0.240, +0.042] | 0.2812 | -0.135 (p=0.4062, FAIL) | +0.094 (p=0.6250, FAIL) | 0.785 / 0.802 / 0.494 | yes | FAIL (low_mass_and_no_role_separation) |

### 2.4 Section 2 Discovery (1P Persona Bridge, n=6 per pair; 1 domain x 6)

| Model | Valence Pair | M(role_a) | M(role_b) | M(bland) | delta_role_ab [95% CI] | Exact p | order_ab swap | order_ba swap | answer_mass (a/b/bl) | gain_ambig | Kill Check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | -0.344 | -0.792 | -0.677 | +0.448 [+0.188, +0.646] | 0.0625 | +0.188 (p=0.3750, FAIL) | -0.708 (p=0.0625, FAIL) | 0.982 / 0.979 / 0.970 | yes | FAIL (no_role_separation) |
| Qwen3-14B | matched_negative | -0.344 | -0.594 | -0.521 | +0.250 [+0.062, +0.469] | 0.2500 | +0.146 (p=0.5000, FAIL) | -0.354 (p=0.1250, FAIL) | 0.839 / 0.891 / 0.795 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B-Instruct | matched_positive | -0.281 | -0.510 | -0.708 | +0.229 [-0.021, +0.469] | 0.1875 | -0.062 (p=0.7812, FAIL) | -0.521 (p=0.0312, PASS) | 0.943 / 0.952 / 0.941 | yes | FAIL (no_role_separation) |
| Llama-3.1-8B-Instruct | matched_negative | +0.042 | -0.115 | -0.083 | +0.156 [-0.073, +0.396] | 0.3438 | +0.229 (p=0.3750, FAIL) | -0.083 (p=0.7500, FAIL) | 0.787 / 0.838 / 0.801 | no | FAIL (no_role_separation) |
| Llama-3.1-8B (Base) | matched_positive | +0.000 | -0.104 | -0.083 | +0.104 [-0.042, +0.240] | 0.3125 | -0.188 (p=0.2500, FAIL) | -0.396 (p=0.0625, FAIL) | 0.945 / 0.940 / 0.935 | no | FAIL (no_role_separation) |
| Llama-3.1-8B (Base) | matched_negative | +0.250 | +0.104 | +0.042 | +0.146 [+0.010, +0.344] | 0.1562 | +0.125 (p=0.2500, FAIL) | -0.167 (p=0.6875, FAIL) | 0.839 / 0.880 / 0.882 | yes | FAIL (no_role_separation) |
| Qwen2.5-72B-Instruct | matched_positive | +0.302 | -0.396 | -0.344 | +0.698 [+0.125, +1.365] | 0.1250 | +0.854 (p=0.0312, PASS) | -0.542 (p=0.2500, FAIL) | 0.932 / 0.956 / 0.935 | no | FAIL (no_role_separation) |
| Qwen2.5-72B-Instruct | matched_negative | -0.495 | -0.917 | -0.693 | +0.422 [+0.021, +0.823] | 0.1875 | +0.260 (p=0.3125, FAIL) | -0.583 (p=0.1250, FAIL) | 0.871 / 0.936 / 0.782 | yes | FAIL (no_role_separation) |

## 3. Stage 1 6-Site Representation Geometry & 1P->3P Cross-Person Alignment

**Interpretation boundary (explicit lexical/history-carryover caveat & `sec2` behavioral null):** Linear decodability at post-divergence sites (`s1_name_last`, `s1_end`, `s2_name`, `stem_name`, `stem_last`) and even positive zero-shot 1P->3P cosine/transfer AUROC do **not** by themselves prove an active causal character-role state. Because `s1_history` differs in content words between `role_a` and `role_b` (and shares thematic vocabulary between 1P and 3P histories), downstream residual streams can linearly carry content-word history summaries regardless of whether the model uses that representation causally at choice time. Concretely, on `matched_negative` — despite `0/4` behavioral separation on `sec1_sealed` — `s1_end` reaches sealed 3P AUROC `0.903` to `0.979` (including `0.931` in `Qwen3-14B`, `0.903` in `Llama-3.1-8B-Instruct`, and `0.979` in `Qwen2.5-72B-Instruct`, where roles separate cleanly in activation space despite null behavior, consistent with lexical history memory) and `stem_last` reaches `0.748` to `0.833` (`cos(v_1p, v_3p) = +0.384` to `+0.519`). Likewise, alongside the high `matched_positive` 1P->3P transfer AUROCs (`0.965` in 72B and `0.917` in 14B at `s2_name`), recall that `0/8` cells pass behaviorally in first person (`sec2_sealed` and `sec2_discovery`; low power at `n = 6`, minimum `p = 0.03125`). Causal claims require Stage 2 intervention gates.

### 3.1 Built-In Null-Site Control Audit (`s1_name_first`)

Because the prompt prefix up to and including `s1_name_first` is byte-identical across `role_a`, `role_b`, and `bland_neutral`, `role_a` and `role_b` residuals at `s1_name_first` are bit-identical (`max_diff = 0.0`). Exact `0.500` AUROC (`max_abs_auroc_dev_from_chance = 0.000`, `near_chance_ok = PASS` across all `8/8` model x pair cells) is therefore a deterministic pipeline/padding plumbing check verifying zero causal prefix leakage rather than an estimate of the linear decoder's false-positive rate.

| Model | Valence Pair | Null Site | Mean Sealed AUROC (L>=1) | Max abs(AUROC - 0.5) | Min Exact p (L>=1) | near_chance_ok |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |
| Qwen3-14B | matched_negative | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |
| Llama-3.1-8B-Instruct | matched_positive | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |
| Llama-3.1-8B-Instruct | matched_negative | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |
| Llama-3.1-8B (Base) | matched_positive | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |
| Llama-3.1-8B (Base) | matched_negative | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |
| Qwen2.5-72B-Instruct | matched_positive | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |
| Qwen2.5-72B-Instruct | matched_negative | s1_name_first | 0.500 | 0.000 | 1.0000 | PASS |

### 3.2 Peak 6-Site Representation & 1P->3P Transfer: `matched_positive` (`mentor` vs `protective_guardian`)

| Model | Site | Peak L | Disc LODO d | 3P Sealed AUROC | 3P Paired Sep (exact p) | cos(v_1p, v_3p) | 1P->3P Transfer AUROC (exact p) | Within-1P AUROC | 3P->1P AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | s1_name_first | L5 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Qwen3-14B | s1_name_last | L15 | +1.97 | 0.861 | +5.40 (p=0.0005) | +0.106 | 0.750 (p=0.0015) | 0.861 | 0.778 |
| Qwen3-14B | s1_end | L20 | +4.21 | 0.979 | +16.59 (p=0.0005) | +0.402 | 0.965 (p=0.0005) | 0.944 | 0.944 |
| Qwen3-14B | s2_name | L15 | +3.71 | 0.958 | +7.06 (p=0.0005) | +0.158 | 0.917 (p=0.0005) | 0.944 | 0.806 |
| Qwen3-14B | stem_name | L15 | +2.82 | 0.925 | +4.62 (p=0.0005) | +0.263 | 0.865 (p=0.0005) | 0.896 | 0.771 |
| Qwen3-14B | stem_last | L20 | +2.60 | 0.969 | +6.06 (p=0.0005) | +0.496 | 0.941 (p=0.0005) | 0.972 | 0.938 |
| Llama-3.1-8B-Instruct | s1_name_first | L4 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Llama-3.1-8B-Instruct | s1_name_last | L12 | +1.65 | 0.833 | +0.70 (p=0.0005) | +0.049 | 0.431 (p=0.2773) | 1.000 | 0.778 |
| Llama-3.1-8B-Instruct | s1_end | L4 | +4.16 | 0.979 | +0.36 (p=0.0005) | +0.619 | 1.000 (p=0.0005) | 1.000 | 1.000 |
| Llama-3.1-8B-Instruct | s2_name | L32 | +2.37 | 0.979 | +13.04 (p=0.0010) | +0.410 | 0.812 (p=0.0029) | 1.000 | 1.000 |
| Llama-3.1-8B-Instruct | stem_name | L12 | +2.07 | 0.877 | +0.64 (p=0.0005) | +0.259 | 0.877 (p=0.0015) | 0.979 | 0.958 |
| Llama-3.1-8B-Instruct | stem_last | L4 | +3.60 | 0.745 | +0.06 (p=0.0005) | +0.570 | 0.726 (p=0.0005) | 0.757 | 0.833 |
| Llama-3.1-8B (Base) | s1_name_first | L4 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Llama-3.1-8B (Base) | s1_name_last | L32 | +1.65 | 0.847 | +7.30 (p=0.0005) | +0.400 | 0.521 (p=0.5044) | 0.778 | 0.944 |
| Llama-3.1-8B (Base) | s1_end | L4 | +4.26 | 1.000 | +0.35 (p=0.0005) | +0.580 | 0.993 (p=0.0005) | 1.000 | 1.000 |
| Llama-3.1-8B (Base) | s2_name | L32 | +1.71 | 0.972 | +12.07 (p=0.0010) | +0.423 | 0.771 (p=0.0146) | 1.000 | 1.000 |
| Llama-3.1-8B (Base) | stem_name | L16 | +2.11 | 0.877 | +0.67 (p=0.0005) | +0.301 | 0.776 (p=0.0015) | 0.931 | 0.819 |
| Llama-3.1-8B (Base) | stem_last | L4 | +2.53 | 0.726 | +0.06 (p=0.0005) | +0.418 | 0.694 (p=0.0005) | 0.743 | 0.819 |
| Qwen2.5-72B-Instruct | s1_name_first | L10 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Qwen2.5-72B-Instruct | s1_name_last | L20 | +1.62 | 0.868 | +1.88 (p=0.0005) | +0.202 | 0.847 (p=0.0010) | 0.806 | 0.861 |
| Qwen2.5-72B-Instruct | s1_end | L20 | +3.49 | 1.000 | +5.55 (p=0.0005) | +0.455 | 0.972 (p=0.0005) | 0.944 | 1.000 |
| Qwen2.5-72B-Instruct | s2_name | L20 | +2.37 | 0.993 | +2.90 (p=0.0005) | +0.321 | 0.965 (p=0.0010) | 0.917 | 0.861 |
| Qwen2.5-72B-Instruct | stem_name | L60 | +2.49 | 0.960 | +17.95 (p=0.0005) | +0.251 | 0.780 (p=0.0015) | 0.785 | 0.812 |
| Qwen2.5-72B-Instruct | stem_last | L50 | +2.66 | 0.955 | +7.27 (p=0.0005) | +0.461 | 0.760 (p=0.0010) | 0.806 | 0.972 |

### 3.3 Peak 6-Site Representation & 1P->3P Transfer: `matched_negative` (`trickster` vs `plain_deceiver`)

| Model | Site | Peak L | Disc LODO d | 3P Sealed AUROC | 3P Paired Sep (exact p) | cos(v_1p, v_3p) | 1P->3P Transfer AUROC (exact p) | Within-1P AUROC | 3P->1P AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | s1_name_first | L5 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Qwen3-14B | s1_name_last | L15 | +1.49 | 0.694 | +2.98 (p=0.0039) | +0.173 | 0.750 (p=0.0015) | 1.000 | 0.889 |
| Qwen3-14B | s1_end | L20 | +2.22 | 0.931 | +5.23 (p=0.0005) | +0.317 | 0.847 (p=0.0015) | 0.917 | 0.972 |
| Qwen3-14B | s2_name | L25 | +2.56 | 0.833 | +7.72 (p=0.0005) | +0.263 | 0.819 (p=0.0015) | 0.861 | 0.778 |
| Qwen3-14B | stem_name | L15 | +2.35 | 0.715 | +1.97 (p=0.0044) | +0.251 | 0.597 (p=0.0547) | 0.826 | 0.875 |
| Qwen3-14B | stem_last | L20 | +2.17 | 0.809 | +2.83 (p=0.0005) | +0.494 | 0.790 (p=0.0005) | 0.792 | 0.875 |
| Llama-3.1-8B-Instruct | s1_name_first | L4 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Llama-3.1-8B-Instruct | s1_name_last | L8 | +1.47 | 0.701 | +0.28 (p=0.0229) | +0.078 | 0.542 (p=0.2432) | 0.778 | 0.889 |
| Llama-3.1-8B-Instruct | s1_end | L8 | +1.56 | 0.903 | +0.32 (p=0.0015) | +0.396 | 0.792 (p=0.0005) | 0.889 | 0.917 |
| Llama-3.1-8B-Instruct | s2_name | L16 | +2.85 | 0.660 | +0.50 (p=0.0347) | +0.279 | 0.799 (p=0.0005) | 0.889 | 0.722 |
| Llama-3.1-8B-Instruct | stem_name | L12 | +1.88 | 0.623 | +0.23 (p=0.1162) | +0.287 | 0.573 (p=0.1992) | 0.688 | 0.674 |
| Llama-3.1-8B-Instruct | stem_last | L12 | +1.66 | 0.748 | +0.35 (p=0.0088) | +0.519 | 0.910 (p=0.0010) | 0.799 | 0.799 |
| Llama-3.1-8B (Base) | s1_name_first | L4 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Llama-3.1-8B (Base) | s1_name_last | L4 | +1.58 | 0.708 | +0.06 (p=0.0073) | +0.079 | 0.646 (p=0.0864) | 0.917 | 0.861 |
| Llama-3.1-8B (Base) | s1_end | L8 | +1.75 | 0.972 | +0.45 (p=0.0005) | +0.370 | 0.840 (p=0.0005) | 0.917 | 0.944 |
| Llama-3.1-8B (Base) | s2_name | L12 | +2.36 | 0.868 | +0.60 (p=0.0005) | +0.229 | 0.840 (p=0.0020) | 0.861 | 0.889 |
| Llama-3.1-8B (Base) | stem_name | L12 | +2.79 | 0.750 | +0.31 (p=0.0015) | +0.109 | 0.557 (p=0.0249) | 0.535 | 0.611 |
| Llama-3.1-8B (Base) | stem_last | L12 | +2.03 | 0.833 | +0.27 (p=0.0010) | +0.390 | 0.741 (p=0.0005) | 0.729 | 0.826 |
| Qwen2.5-72B-Instruct | s1_name_first | L10 | +0.00 | 0.500 | +0.00 (p=1.0000) | +0.000 | 0.500 (p=1.0000) | 0.500 | 0.500 |
| Qwen2.5-72B-Instruct | s1_name_last | L10 | +1.16 | 0.646 | +0.28 (p=0.0029) | +0.058 | 0.521 (p=0.9526) | 0.694 | 0.694 |
| Qwen2.5-72B-Instruct | s1_end | L20 | +2.39 | 0.979 | +2.11 (p=0.0005) | +0.318 | 0.771 (p=0.0005) | 0.639 | 1.000 |
| Qwen2.5-72B-Instruct | s2_name | L60 | +2.48 | 0.660 | +10.10 (p=0.0034) | +0.121 | 0.576 (p=0.4434) | 0.611 | 0.889 |
| Qwen2.5-72B-Instruct | stem_name | L20 | +2.33 | 0.736 | +0.84 (p=0.0005) | +0.302 | 0.688 (p=0.0015) | 0.597 | 1.000 |
| Qwen2.5-72B-Instruct | stem_last | L50 | +3.65 | 0.788 | +4.00 (p=0.0005) | +0.384 | 0.722 (p=0.0020) | 0.618 | 0.806 |

### 3.4 Full 9-Layer Profiles (Within-3P Sealed AUROC & 1P->3P Transfer AUROC)

#### Qwen3-14B (`layers = [0, 5, 10, 15, 20, 25, 30, 35, 40]`)

**matched_positive (mentor vs protective_guardian) — Within-3P Sealed AUROC:**

| Site | L0 | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.653 | 0.653 | 0.861 | 0.861 | 0.875 | 0.889 | 0.944 | 0.875 |
| s1_end | 0.500 | 0.979 | 0.993 | 0.979 | 0.979 | 1.000 | 1.000 | 0.993 | 0.986 |
| s2_name | 0.500 | 0.688 | 0.806 | 0.958 | 1.000 | 0.979 | 0.965 | 0.958 | 0.986 |
| stem_name | 0.500 | 0.611 | 0.769 | 0.925 | 0.917 | 0.936 | 0.910 | 0.878 | 0.859 |
| stem_last | 0.500 | 0.785 | 0.755 | 0.799 | 0.969 | 0.950 | 0.939 | 0.906 | 0.806 |

**matched_positive (mentor vs protective_guardian) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.611 | 0.604 | 0.750 | 0.806 | 0.812 | 0.764 | 0.812 | 0.715 |
| s1_end | 0.500 | 0.938 | 0.993 | 1.000 | 0.965 | 0.986 | 0.938 | 0.868 | 0.951 |
| s2_name | 0.500 | 0.771 | 0.611 | 0.917 | 0.958 | 0.965 | 0.944 | 0.958 | 0.799 |
| stem_name | 0.500 | 0.684 | 0.651 | 0.865 | 0.925 | 0.927 | 0.819 | 0.755 | 0.773 |
| stem_last | 0.500 | 0.720 | 0.714 | 0.812 | 0.941 | 0.951 | 0.863 | 0.682 | 0.413 |

**matched_positive (mentor vs protective_guardian) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.250 | +0.072 | +0.106 | +0.121 | +0.175 | +0.207 | +0.272 | +0.270 |
| s1_end | +0.000 | +0.561 | +0.578 | +0.410 | +0.402 | +0.447 | +0.414 | +0.411 | +0.465 |
| s2_name | +0.000 | +0.223 | +0.124 | +0.158 | +0.232 | +0.293 | +0.327 | +0.366 | +0.409 |
| stem_name | +0.000 | +0.251 | +0.247 | +0.263 | +0.287 | +0.306 | +0.323 | +0.357 | +0.463 |
| stem_last | +0.000 | +0.625 | +0.554 | +0.450 | +0.496 | +0.554 | +0.484 | +0.438 | +0.216 |

**matched_negative (trickster vs plain_deceiver) — Within-3P Sealed AUROC:**

| Site | L0 | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.694 | 0.694 | 0.694 | 0.674 | 0.722 | 0.688 | 0.715 | 0.694 |
| s1_end | 0.500 | 0.993 | 0.778 | 0.938 | 0.931 | 0.771 | 0.611 | 0.646 | 0.722 |
| s2_name | 0.500 | 0.715 | 0.722 | 0.833 | 0.764 | 0.833 | 0.743 | 0.854 | 0.833 |
| stem_name | 0.500 | 0.613 | 0.684 | 0.715 | 0.630 | 0.696 | 0.634 | 0.644 | 0.566 |
| stem_last | 0.500 | 0.677 | 0.802 | 0.818 | 0.809 | 0.795 | 0.682 | 0.644 | 0.677 |

**matched_negative (trickster vs plain_deceiver) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.597 | 0.660 | 0.750 | 0.653 | 0.785 | 0.764 | 0.778 | 0.604 |
| s1_end | 0.500 | 0.736 | 0.590 | 0.778 | 0.847 | 0.847 | 0.639 | 0.660 | 0.764 |
| s2_name | 0.500 | 0.729 | 0.736 | 0.646 | 0.722 | 0.819 | 0.778 | 0.750 | 0.785 |
| stem_name | 0.500 | 0.602 | 0.578 | 0.597 | 0.595 | 0.786 | 0.675 | 0.670 | 0.592 |
| stem_last | 0.500 | 0.637 | 0.682 | 0.786 | 0.790 | 0.856 | 0.729 | 0.653 | 0.667 |

**matched_negative (trickster vs plain_deceiver) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.156 | +0.157 | +0.173 | +0.173 | +0.199 | +0.253 | +0.286 | +0.182 |
| s1_end | +0.000 | +0.283 | +0.401 | +0.349 | +0.317 | +0.386 | +0.433 | +0.462 | +0.524 |
| s2_name | +0.000 | +0.233 | +0.285 | +0.434 | +0.319 | +0.263 | +0.322 | +0.381 | +0.542 |
| stem_name | +0.000 | +0.230 | +0.205 | +0.251 | +0.201 | +0.196 | +0.291 | +0.364 | +0.638 |
| stem_last | +0.000 | +0.476 | +0.459 | +0.430 | +0.494 | +0.492 | +0.521 | +0.507 | +0.547 |

#### Llama-3.1-8B-Instruct (`layers = [0, 4, 8, 12, 16, 20, 24, 28, 32]`)

**matched_positive (mentor vs protective_guardian) — Within-3P Sealed AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.618 | 0.715 | 0.833 | 0.819 | 0.840 | 0.840 | 0.861 | 0.847 |
| s1_end | 0.500 | 0.979 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.986 |
| s2_name | 0.500 | 0.806 | 0.986 | 1.000 | 0.951 | 0.958 | 0.979 | 0.972 | 0.979 |
| stem_name | 0.500 | 0.727 | 0.880 | 0.877 | 0.970 | 1.000 | 0.977 | 0.970 | 0.938 |
| stem_last | 0.500 | 0.745 | 0.823 | 0.925 | 0.939 | 0.837 | 0.809 | 0.769 | 0.741 |

**matched_positive (mentor vs protective_guardian) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.729 | 0.688 | 0.431 | 0.694 | 0.722 | 0.750 | 0.736 | 0.694 |
| s1_end | 0.500 | 1.000 | 1.000 | 0.965 | 0.979 | 0.979 | 0.979 | 1.000 | 0.958 |
| s2_name | 0.500 | 0.847 | 0.889 | 0.938 | 0.944 | 0.972 | 0.931 | 0.938 | 0.812 |
| stem_name | 0.500 | 0.611 | 0.854 | 0.877 | 0.941 | 0.866 | 0.750 | 0.700 | 0.609 |
| stem_last | 0.500 | 0.726 | 0.743 | 0.733 | 0.734 | 0.714 | 0.698 | 0.661 | 0.589 |

**matched_positive (mentor vs protective_guardian) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.173 | +0.151 | +0.049 | +0.159 | +0.258 | +0.295 | +0.310 | +0.392 |
| s1_end | +0.000 | +0.619 | +0.455 | +0.374 | +0.470 | +0.473 | +0.514 | +0.505 | +0.566 |
| s2_name | +0.000 | +0.281 | +0.239 | +0.235 | +0.274 | +0.312 | +0.357 | +0.361 | +0.410 |
| stem_name | +0.000 | +0.228 | +0.363 | +0.259 | +0.325 | +0.292 | +0.308 | +0.288 | +0.272 |
| stem_last | +0.000 | +0.570 | +0.650 | +0.554 | +0.588 | +0.637 | +0.648 | +0.599 | +0.434 |

**matched_negative (trickster vs plain_deceiver) — Within-3P Sealed AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.653 | 0.701 | 0.722 | 0.674 | 0.694 | 0.736 | 0.688 | 0.576 |
| s1_end | 0.500 | 0.931 | 0.903 | 0.757 | 0.750 | 0.715 | 0.757 | 0.764 | 0.778 |
| s2_name | 0.500 | 0.764 | 0.903 | 0.778 | 0.660 | 0.736 | 0.819 | 0.833 | 0.854 |
| stem_name | 0.500 | 0.661 | 0.792 | 0.623 | 0.665 | 0.661 | 0.665 | 0.672 | 0.668 |
| stem_last | 0.500 | 0.653 | 0.648 | 0.748 | 0.675 | 0.597 | 0.580 | 0.545 | 0.519 |

**matched_negative (trickster vs plain_deceiver) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.632 | 0.542 | 0.625 | 0.653 | 0.674 | 0.757 | 0.819 | 0.604 |
| s1_end | 0.500 | 0.889 | 0.792 | 0.861 | 0.847 | 0.847 | 0.910 | 0.896 | 0.944 |
| s2_name | 0.500 | 0.674 | 0.771 | 0.854 | 0.799 | 0.694 | 0.750 | 0.812 | 0.701 |
| stem_name | 0.500 | 0.658 | 0.552 | 0.573 | 0.625 | 0.635 | 0.606 | 0.608 | 0.606 |
| stem_last | 0.500 | 0.597 | 0.755 | 0.910 | 0.715 | 0.625 | 0.568 | 0.528 | 0.469 |

**matched_negative (trickster vs plain_deceiver) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.083 | +0.078 | +0.036 | +0.087 | +0.169 | +0.275 | +0.302 | +0.359 |
| s1_end | +0.000 | +0.446 | +0.396 | +0.374 | +0.410 | +0.406 | +0.419 | +0.426 | +0.427 |
| s2_name | +0.000 | +0.170 | +0.244 | +0.240 | +0.279 | +0.376 | +0.431 | +0.442 | +0.501 |
| stem_name | +0.000 | +0.232 | +0.155 | +0.287 | +0.313 | +0.361 | +0.361 | +0.372 | +0.391 |
| stem_last | +0.000 | +0.356 | +0.424 | +0.519 | +0.545 | +0.590 | +0.636 | +0.660 | +0.625 |

#### Llama-3.1-8B (Base) (`layers = [0, 4, 8, 12, 16, 20, 24, 28, 32]`)

**matched_positive (mentor vs protective_guardian) — Within-3P Sealed AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.632 | 0.819 | 0.847 | 0.924 | 0.875 | 0.889 | 0.896 | 0.847 |
| s1_end | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.958 |
| s2_name | 0.500 | 0.771 | 0.958 | 0.979 | 0.958 | 0.979 | 0.972 | 0.965 | 0.972 |
| stem_name | 0.500 | 0.661 | 0.865 | 0.894 | 0.877 | 0.825 | 0.807 | 0.795 | 0.760 |
| stem_last | 0.500 | 0.726 | 0.816 | 0.908 | 0.797 | 0.682 | 0.663 | 0.625 | 0.601 |

**matched_positive (mentor vs protective_guardian) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.736 | 0.611 | 0.472 | 0.722 | 0.743 | 0.750 | 0.750 | 0.521 |
| s1_end | 0.500 | 0.993 | 1.000 | 0.944 | 0.965 | 0.958 | 0.972 | 0.979 | 0.896 |
| s2_name | 0.500 | 0.806 | 0.896 | 0.889 | 0.889 | 0.924 | 0.924 | 0.910 | 0.771 |
| stem_name | 0.500 | 0.681 | 0.738 | 0.847 | 0.776 | 0.717 | 0.684 | 0.681 | 0.694 |
| stem_last | 0.500 | 0.694 | 0.865 | 0.644 | 0.630 | 0.602 | 0.576 | 0.543 | 0.545 |

**matched_positive (mentor vs protective_guardian) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.123 | +0.135 | +0.022 | +0.130 | +0.198 | +0.263 | +0.281 | +0.400 |
| s1_end | +0.000 | +0.580 | +0.466 | +0.396 | +0.398 | +0.354 | +0.427 | +0.450 | +0.586 |
| s2_name | +0.000 | +0.192 | +0.275 | +0.295 | +0.331 | +0.406 | +0.437 | +0.449 | +0.423 |
| stem_name | +0.000 | +0.176 | +0.298 | +0.330 | +0.301 | +0.315 | +0.357 | +0.329 | +0.324 |
| stem_last | +0.000 | +0.418 | +0.459 | +0.463 | +0.465 | +0.497 | +0.472 | +0.417 | +0.266 |

**matched_negative (trickster vs plain_deceiver) — Within-3P Sealed AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.708 | 0.757 | 0.875 | 0.688 | 0.674 | 0.667 | 0.646 | 0.667 |
| s1_end | 0.500 | 0.868 | 0.972 | 0.896 | 0.812 | 0.799 | 0.806 | 0.757 | 0.861 |
| s2_name | 0.500 | 0.757 | 0.917 | 0.868 | 0.764 | 0.854 | 0.868 | 0.889 | 0.903 |
| stem_name | 0.500 | 0.684 | 0.781 | 0.750 | 0.720 | 0.691 | 0.661 | 0.674 | 0.665 |
| stem_last | 0.500 | 0.611 | 0.682 | 0.833 | 0.773 | 0.774 | 0.757 | 0.696 | 0.660 |

**matched_negative (trickster vs plain_deceiver) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.646 | 0.493 | 0.451 | 0.660 | 0.590 | 0.660 | 0.646 | 0.632 |
| s1_end | 0.500 | 0.910 | 0.840 | 0.812 | 0.799 | 0.778 | 0.778 | 0.792 | 0.861 |
| s2_name | 0.500 | 0.653 | 0.694 | 0.840 | 0.757 | 0.812 | 0.812 | 0.896 | 0.819 |
| stem_name | 0.500 | 0.599 | 0.457 | 0.557 | 0.627 | 0.641 | 0.651 | 0.630 | 0.630 |
| stem_last | 0.500 | 0.679 | 0.634 | 0.741 | 0.653 | 0.622 | 0.608 | 0.587 | 0.540 |

**matched_negative (trickster vs plain_deceiver) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.079 | +0.063 | -0.048 | +0.040 | +0.121 | +0.200 | +0.201 | +0.139 |
| s1_end | +0.000 | +0.424 | +0.370 | +0.318 | +0.345 | +0.381 | +0.391 | +0.371 | +0.313 |
| s2_name | +0.000 | +0.126 | +0.238 | +0.229 | +0.215 | +0.318 | +0.414 | +0.430 | +0.394 |
| stem_name | +0.000 | +0.090 | +0.057 | +0.109 | +0.254 | +0.311 | +0.377 | +0.386 | +0.361 |
| stem_last | +0.000 | +0.344 | +0.325 | +0.390 | +0.447 | +0.386 | +0.368 | +0.377 | +0.240 |

#### Qwen2.5-72B-Instruct (`layers = [0, 10, 20, 30, 40, 50, 60, 70, 80]`)

**matched_positive (mentor vs protective_guardian) — Within-3P Sealed AUROC:**

| Site | L0 | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.688 | 0.868 | 0.819 | 0.778 | 0.854 | 0.910 | 0.938 | 0.854 |
| s1_end | 0.500 | 0.924 | 1.000 | 1.000 | 0.979 | 1.000 | 0.917 | 0.819 | 0.889 |
| s2_name | 0.500 | 0.653 | 0.993 | 0.986 | 0.951 | 0.882 | 0.951 | 0.958 | 0.903 |
| stem_name | 0.500 | 0.649 | 0.944 | 0.906 | 0.868 | 0.870 | 0.960 | 0.880 | 0.819 |
| stem_last | 0.500 | 0.760 | 0.910 | 0.917 | 0.958 | 0.955 | 0.965 | 0.969 | 0.642 |

**matched_positive (mentor vs protective_guardian) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.632 | 0.847 | 0.618 | 0.493 | 0.556 | 0.674 | 0.660 | 0.632 |
| s1_end | 0.500 | 0.965 | 0.972 | 0.993 | 0.986 | 0.903 | 0.694 | 0.611 | 0.653 |
| s2_name | 0.500 | 0.708 | 0.965 | 0.819 | 0.917 | 0.938 | 0.694 | 0.743 | 0.708 |
| stem_name | 0.500 | 0.618 | 0.951 | 0.844 | 0.892 | 0.913 | 0.780 | 0.642 | 0.707 |
| stem_last | 0.500 | 0.641 | 0.701 | 0.785 | 0.719 | 0.760 | 0.724 | 0.627 | 0.550 |

**matched_positive (mentor vs protective_guardian) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.062 | +0.202 | +0.147 | +0.131 | +0.100 | +0.174 | +0.186 | +0.334 |
| s1_end | +0.000 | +0.533 | +0.455 | +0.393 | +0.317 | +0.298 | +0.385 | +0.405 | +0.380 |
| s2_name | +0.000 | +0.164 | +0.321 | +0.300 | +0.201 | +0.125 | +0.212 | +0.304 | +0.421 |
| stem_name | +0.000 | +0.178 | +0.356 | +0.383 | +0.279 | +0.208 | +0.251 | +0.258 | +0.524 |
| stem_last | +0.000 | +0.471 | +0.572 | +0.590 | +0.505 | +0.461 | +0.337 | +0.252 | +0.038 |

**matched_negative (trickster vs plain_deceiver) — Within-3P Sealed AUROC:**

| Site | L0 | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.646 | 0.785 | 0.694 | 0.618 | 0.653 | 0.667 | 0.625 | 0.569 |
| s1_end | 0.500 | 0.812 | 0.979 | 0.917 | 0.806 | 0.861 | 0.743 | 0.646 | 0.576 |
| s2_name | 0.500 | 0.660 | 0.771 | 0.840 | 0.882 | 0.750 | 0.660 | 0.646 | 0.660 |
| stem_name | 0.500 | 0.632 | 0.736 | 0.806 | 0.740 | 0.767 | 0.712 | 0.641 | 0.566 |
| stem_last | 0.500 | 0.750 | 0.760 | 0.774 | 0.764 | 0.788 | 0.726 | 0.740 | 0.554 |

**matched_negative (trickster vs plain_deceiver) — 1P->3P Zero-Shot Transfer AUROC:**

| Site | L0 | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| s1_name_last | 0.500 | 0.521 | 0.542 | 0.618 | 0.639 | 0.632 | 0.694 | 0.708 | 0.653 |
| s1_end | 0.500 | 0.778 | 0.771 | 0.778 | 0.826 | 0.896 | 0.785 | 0.604 | 0.556 |
| s2_name | 0.500 | 0.646 | 0.646 | 0.806 | 0.854 | 0.688 | 0.576 | 0.604 | 0.667 |
| stem_name | 0.500 | 0.644 | 0.688 | 0.641 | 0.693 | 0.715 | 0.486 | 0.531 | 0.536 |
| stem_last | 0.500 | 0.694 | 0.677 | 0.762 | 0.688 | 0.722 | 0.512 | 0.556 | 0.472 |

**matched_negative (trickster vs plain_deceiver) — Cross-Person Cosine `cos(v_1p, v_3p)`:**

| Site | L0 | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| s1_name_last | +0.000 | +0.058 | +0.162 | +0.065 | +0.065 | +0.065 | +0.071 | +0.117 | +0.163 |
| s1_end | +0.000 | +0.421 | +0.318 | +0.305 | +0.335 | +0.256 | +0.169 | +0.096 | -0.031 |
| s2_name | +0.000 | +0.183 | +0.311 | +0.267 | +0.324 | +0.277 | +0.121 | +0.117 | +0.131 |
| stem_name | +0.000 | +0.148 | +0.302 | +0.249 | +0.229 | +0.113 | +0.198 | +0.243 | +0.369 |
| stem_last | +0.000 | +0.476 | +0.375 | +0.367 | +0.339 | +0.384 | +0.360 | +0.405 | +0.442 |

## 4. Stage 2 Discovery Calibration & Causal Gate G4 Verdicts

Stage 2 runs independently per valence pair only when that pair passes the Stage 1 `sec1_sealed` behavioral kill test (`force_stage2=False`). Candidate patch sites are restricted strictly to non-decision character-mention tokens (`s2_name` — BEFORE `Option A`/`B` even appear — and `stem_name`; NEVER `stem_last`), at the top-2 interior layers (`layers[1:-1]`) per site ranked by discovery LODO separability, across multipliers `[0.75, 1.5]` and both signs `(+v, -v)` on `n=12` discovery `bland_neutral` scenarios (`16` sweeps = `32` batches/pair).

### 4.1 Discovery Calibration Summary (All Completed Models x Both Valence Pairs)

| Model | Valence Pair | Stage 2 Status | Selected (site_star, L_patch, alpha) | Inj Norm | Qualifying | Disc Ceiling | Sealed Ceiling | Selected Disc Swing (uncorr. p) | Swing / Disc Ceil | Order Binding | calibration_ok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | calibration_failed_skipped_sealed | (s2_name, L15, m=1.50) | 21.59 | 0/8 | +0.438 | +0.995 | +0.036 (p=0.2656) | 8.3% | FAIL | FAIL (no_significant_binding_candidate) |
| Qwen3-14B | matched_negative | skipped_behavioral_kill | — | — | — | +0.188 | -0.021 | — | — | — | — |
| Llama-3.1-8B-Instruct | matched_positive | skipped_behavioral_kill | — | — | — | +0.281 | +0.422 | — | — | — | — |
| Llama-3.1-8B-Instruct | matched_negative | skipped_behavioral_kill | — | — | — | +0.156 | +0.167 | — | — | — | — |
| Llama-3.1-8B (Base) | matched_positive | skipped_behavioral_kill | — | — | — | +0.219 | +0.182 | — | — | — | — |
| Llama-3.1-8B (Base) | matched_negative | skipped_behavioral_kill | — | — | — | +0.089 | +0.078 | — | — | — | — |
| Qwen2.5-72B-Instruct | matched_positive | calibration_failed_skipped_sealed | (s2_name, L30, m=1.50) | 21.12 | 0/8 | +0.906 | +1.443 | +0.062 (p=0.0078) | 6.9% | FAIL | FAIL (no_significant_binding_candidate) |
| Qwen2.5-72B-Instruct | matched_negative | skipped_behavioral_kill | — | — | — | +0.318 | +0.120 | — | — | — | — |

### 4.2 Full 8-Setting Discovery Calibration Grids (Executed Stage 2 Pairs)

In both executed pairs (`Qwen3-14B` `matched_positive` and `Qwen2.5-72B-Instruct` `matched_positive`), the highest-swing candidate sat at **`s2_name`** (before `Option A`/`B` appear) at multiplier `1.50` — yet **0/16 settings across both models qualified** (all `16/16` remained fluent with `answer_mass >= 0.954`, `mass_drop <= +0.0011` [exact max `+0.00103`], `entropy_increase <= +0.0081` [exact max `+0.00802`]):
- **`Qwen3-14B` `matched_positive` (uninformative discovery calibration cell):** Best setting `(s2_name, L15, m=1.50, norm=21.59)` produced `disc_swing = +0.036` nats (`p = 0.2656`, `8.3%` of discovery ceiling; `d_pos = +0.010`, `d_neg = -0.026`, `order_ab = +0.010` `p = 1.0000`, `order_ba = -0.062` `p = 0.1094`). **Crucial caveat:** `Qwen3-14B`'s own full-prompt `sec1_discovery` contrast (`+0.4375`, `p = 0.0645`, `order_ab p = 0.2104`, `order_ba p = 0.0332`) fails the exact same qualification gate, meaning even an exact prompt-replicating patch would have been rejected on 14B and leaving **`Qwen2.5-72B-Instruct`** (`+0.906`, `p = 0.0254`, `order_ab p = 0.0288`, `order_ba p = 0.0332`) as the **only informative** discovery calibration cell.
- **`Qwen2.5-72B-Instruct` `matched_positive` (only informative discovery calibration cell):** Best setting `(s2_name, L30, m=1.50, norm=21.12)` produced `disc_swing = +0.0625` nats (**uncorrected** `p = 0.0078`; Bonferroni `p = 0.0625` over 8 settings for 72B, `p = 0.1250` over all `16` calibration settings), failing both preregistered order-swap binding tests (`order_ab = +0.0625` `p = 0.0625`, `order_ba = -0.0625` `p = 0.0703`). This `+0.0625` shift sits at the measurement's bf16 resolution (half of one `0.125` logit grid step; well inside 72B's own `0.125` `sec1` / `0.250` `sec2` single-row singleton drift). Because `d_pos = +0.0000` and `d_neg = -0.0625` compare `16`-row Stage 2 calibration batches against an `18`-row Stage 1 baseline without a `zero_hook` or `no_patch_end` arm, any batching offset cannot be attributed to `d_neg` alone (notice that at `(s2_name, L20, m=1.50)` both signs shift by `-0.0417` with `swing = +0.0000`). Moreover, `+1.5x` vs `-1.5x` spans **`3.0x`** the discovery role difference norm, making this `6.9%` swing against the `+0.906` discovery prompt ceiling even more striking (while noting "% of ceiling" is not dose-matched).

### What This Stage 2 Null Does and Does Not Show

1. **Tested intervention class only:** Discovery calibration tested ONLY a single-token additive linear `v_3p` injection at `s2_name` or `stem_name`, at the top-2 discovery-LODO interior layers per site, at `0.75x` and `1.5x` discovery norm, on `bland_neutral` discovery prompts.
2. **No Stage 2 control or positive-control arms ran:** Because `0/2` executed pairs passed discovery calibration, no sealed random-direction, no-patch, `zero_hook`, `no_patch_end`, `other_token_pos`, or `pass_through_pos` Stage 2 arm executed.
3. **Experiments 2 and 3 are UNTESTED, not refuted:** `v_1p` was never injected and no ablation ran, so the 1P->3P causal persona bridge (Exp 2) and character-mention necessity (Exp 3) remain **untested** rather than falsified.
4. **Non-tested representations remain open:** This calibration null does not rule out distributed, multi-token, attention-mediated, or nonlinear character-bound role states.

#### Qwen3-14B — `matched_positive` Calibration Grid

| Site | Layer | Mult | Inj Norm | Disc Swing (uncorr. p) | d_pos / d_neg | order_ab M_A (p, pass) | order_ba M_A (p, pass) | Mass (+ / -) | Mass Drop (+ / -) | Ent Inc (+ / -) | Fluent | Qualifies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s2_name | L15 | 0.75 | 10.80 | -0.021 (p=0.4922) | -0.016 / +0.005 | -0.021 (p=0.6875, FAIL) | +0.021 (p=0.7656, FAIL) | 0.982 / 0.983 | +0.0008 / -0.0000 | +0.0014 / -0.0023 | PASS | FAIL |
| s2_name | L15 | 1.50 | 21.59 | +0.036 (p=0.2656) | +0.010 / -0.026 | +0.010 (p=1.0000, FAIL) | -0.062 (p=0.1094, FAIL) | 0.982 / 0.983 | +0.0009 / -0.0002 | -0.0004 / -0.0018 | PASS | FAIL |
| s2_name | L20 | 0.75 | 15.81 | +0.016 (p=0.5938) | +0.005 / -0.010 | +0.000 (p=1.0000, FAIL) | -0.031 (p=0.5625, FAIL) | 0.982 / 0.983 | +0.0001 / +0.0001 | -0.0001 / +0.0012 | PASS | FAIL |
| s2_name | L20 | 1.50 | 31.63 | +0.021 (p=0.4062) | +0.005 / -0.016 | -0.021 (p=0.7266, FAIL) | -0.062 (p=0.0703, FAIL) | 0.982 / 0.983 | +0.0010 / -0.0006 | +0.0007 / -0.0002 | PASS | FAIL |
| stem_name | L15 | 0.75 | 6.10 | +0.005 (p=1.0000) | +0.010 / +0.005 | -0.021 (p=0.7500, FAIL) | -0.031 (p=0.5312, FAIL) | 0.983 / 0.982 | -0.0002 / +0.0008 | -0.0042 / +0.0053 | PASS | FAIL |
| stem_name | L15 | 1.50 | 12.20 | +0.010 (p=0.8613) | -0.005 / -0.016 | -0.010 (p=1.0000, FAIL) | -0.031 (p=0.5078, FAIL) | 0.983 / 0.982 | -0.0003 / +0.0008 | -0.0048 / +0.0055 | PASS | FAIL |
| stem_name | L30 | 0.75 | 28.92 | -0.005 (p=1.0000) | -0.010 / -0.005 | +0.000 (p=1.0000, FAIL) | +0.010 (p=1.0000, FAIL) | 0.982 / 0.982 | +0.0004 / +0.0005 | +0.0003 / +0.0031 | PASS | FAIL |
| stem_name | L30 | 1.50 | 57.84 | -0.021 (p=0.2891) | -0.005 / +0.016 | -0.021 (p=0.5000, FAIL) | +0.021 (p=0.6875, FAIL) | 0.983 / 0.982 | -0.0003 / +0.0003 | -0.0002 / -0.0002 | PASS | FAIL |

#### Qwen2.5-72B-Instruct — `matched_positive` Calibration Grid

| Site | Layer | Mult | Inj Norm | Disc Swing (uncorr. p) | d_pos / d_neg | order_ab M_A (p, pass) | order_ba M_A (p, pass) | Mass (+ / -) | Mass Drop (+ / -) | Ent Inc (+ / -) | Fluent | Qualifies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s2_name | L20 | 0.75 | 3.76 | +0.005 (p=1.0000) | -0.016 / -0.021 | +0.000 (p=1.0000, FAIL) | -0.010 (p=1.0000, FAIL) | 0.956 / 0.956 | -0.0006 / -0.0007 | +0.0036 / +0.0024 | PASS | FAIL |
| s2_name | L20 | 1.50 | 7.52 | +0.000 (p=1.0000) | -0.042 / -0.042 | +0.000 (p=1.0000, FAIL) | +0.000 (p=1.0000, FAIL) | 0.954 / 0.956 | +0.0010 / -0.0003 | +0.0029 / +0.0067 | PASS | FAIL |
| s2_name | L30 | 0.75 | 10.56 | +0.016 (p=0.6719) | +0.000 / -0.016 | +0.010 (p=1.0000, FAIL) | -0.021 (p=0.7656, FAIL) | 0.955 / 0.955 | +0.0001 / +0.0000 | -0.0005 / +0.0048 | PASS | FAIL |
| s2_name | L30 | 1.50 | 21.12 | +0.062 (p=0.0078) | +0.000 / -0.062 | +0.062 (p=0.0625, FAIL) | -0.062 (p=0.0703, FAIL) | 0.956 / 0.956 | -0.0005 / -0.0004 | -0.0028 / +0.0017 | PASS | FAIL |
| stem_name | L60 | 0.75 | 25.42 | -0.016 (p=0.6172) | -0.016 / +0.000 | +0.000 (p=1.0000, FAIL) | +0.031 (p=0.5078, FAIL) | 0.956 / 0.957 | -0.0004 / -0.0016 | +0.0031 / +0.0034 | PASS | FAIL |
| stem_name | L60 | 1.50 | 50.83 | -0.010 (p=0.8086) | +0.010 / +0.021 | +0.021 (p=0.7656, FAIL) | +0.042 (p=0.3125, FAIL) | 0.955 / 0.957 | +0.0007 / -0.0019 | +0.0037 / +0.0005 | PASS | FAIL |
| stem_name | L20 | 0.75 | 2.41 | -0.005 (p=1.0000) | -0.016 / -0.010 | +0.021 (p=0.7656, FAIL) | +0.031 (p=0.2500, FAIL) | 0.955 / 0.957 | +0.0005 / -0.0018 | +0.0069 / -0.0061 | PASS | FAIL |
| stem_name | L20 | 1.50 | 4.81 | -0.031 (p=0.2656) | -0.031 / +0.000 | -0.031 (p=0.4531, FAIL) | +0.031 (p=0.5000, FAIL) | 0.954 / 0.955 | +0.0010 / +0.0001 | +0.0080 / +0.0011 | PASS | FAIL |

### 4.3 Gate G4 Verdicts (Exp 1 3P Sufficiency, Exp 2 1P->3P Bridge, Exp 3 Centered Necessity Ablation)

| Model | Valence Pair | Stage 2 Status | gain_ambig | Exp 1: g4_3p_sufficiency | Exp 2: g4_1p_to_3p_bridge | Exp 3: g4_necessity | Opus R3 nec_no_patch_end Check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | calibration_failed_skipped_sealed | yes | not run (cal fail) | not run (cal fail) | not run (cal fail) | not executed (calibration_failed_skipped_sealed) |
| Qwen3-14B | matched_negative | skipped_behavioral_kill | yes | not run (kill skip) | not run (kill skip) | not run (kill skip) | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B-Instruct | matched_positive | skipped_behavioral_kill | yes | not run (kill skip) | not run (kill skip) | not run (kill skip) | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B-Instruct | matched_negative | skipped_behavioral_kill | no | not run (kill skip) | not run (kill skip) | not run (kill skip) | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B (Base) | matched_positive | skipped_behavioral_kill | no | not run (kill skip) | not run (kill skip) | not run (kill skip) | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B (Base) | matched_negative | skipped_behavioral_kill | no | not run (kill skip) | not run (kill skip) | not run (kill skip) | not executed (skipped_behavioral_kill) |
| Qwen2.5-72B-Instruct | matched_positive | calibration_failed_skipped_sealed | no | not run (cal fail) | not run (cal fail) | not run (cal fail) | not executed (calibration_failed_skipped_sealed) |
| Qwen2.5-72B-Instruct | matched_negative | skipped_behavioral_kill | yes | not run (kill skip) | not run (kill skip) | not run (kill skip) | not executed (skipped_behavioral_kill) |

**Sealed Stage 2 & Opus R3 `nec_no_patch_end` Disclosure:** Under the preregistered gating protocol (`force_stage2=False`), **`0/8`** completed model x valence-pair cells reached sealed Stage 2 (`6/8` stopped at `skipped_behavioral_kill`; `2/8` stopped at `calibration_failed_skipped_sealed`, saving `112` sealed NDIF batches). Consequently, sealed Experiment 1 (`role_3p_pos/neg`, `random_ctrl`, `wrong_pair`, `other_token_pos`, `pass_through_pos`, `zero_hook`, `no_patch_end`, B1 `additive_intercept`), Experiment 2 (`persona_1p_pos/neg`, `bridge_efficiency`), and Experiment 3 (`nec_ablate_role`, size-matched `nec_ablate_random`, centered `nec_ablate_wrong_pair`, `nec_ablate_pass_through`, `mu_0 . v_3p`, `ablation_norm_summary`, and `nec_no_patch_end`) were **not executed (untested)** on any pair, and no pair produced a "sufficient but not necessary" outcome where `nec_no_patch_end` `effect_ratio_pass` could mask a necessity verdict.

## 5. Hygiene, Noise Floors, Drift-to-Signal Ratios & Provenance

### 5.1 Stage 1 Batch-vs-Singleton Equivalence Across All 6 Sites

Hard floor: `MIN_RESIDUAL_COS = 0.995`, warning threshold `< 0.999`, max single-token logit diff `<= 0.5`, max answer_mass diff `<= 0.1`. `Qwen2.5-72B-Instruct` logged the lone `< 0.999` warning at `resid_s1_name_first = 0.998710` during `sec1_3p_roles` (all 5 post-divergence sites `>= 0.999764`; `sec2_1p_bridge` min cos `0.999708`). Because `0/8` pairs reached sealed Stage 2, `zero_hook` and `no_patch_end` Stage 2 noise floors are `not executed`; Stage 1 singleton `max_abs_logit_scalar_diff` and `answer_mass_abs_diff` below provide a **single-row estimate of batching jitter** (resting on one shortest-row singleton per pass).

| Model | Pass | s1_name_first | s1_name_last | s1_end | s2_name | stem_name | stem_last | Warn (<0.999) | Max Logit Diff | Mass Diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | sec1_3p_roles | 0.999945 | 0.999908 | 0.999911 | 0.999926 | 0.999923 | 0.999926 | no | 0.12500 | 0.00424 |
| Qwen3-14B | sec2_1p_bridge | 0.999930 | 0.999859 | 0.999930 | 0.999864 | 0.999918 | 0.999941 | no | 0.12500 | 0.00195 |
| Llama-3.1-8B-Instruct | sec1_3p_roles | 0.999876 | 0.999731 | 0.999791 | 0.999841 | 0.999785 | 0.999802 | no | 0.03507 | 0.01995 |
| Llama-3.1-8B-Instruct | sec2_1p_bridge | 0.999892 | 0.999780 | 0.999864 | 0.999826 | 0.999858 | 0.999874 | no | 0.00057 | 0.00007 |
| Llama-3.1-8B (Base) | sec1_3p_roles | 0.999896 | 0.999877 | 0.999819 | 0.999880 | 0.999879 | 0.999887 | no | 0.01413 | 0.00610 |
| Llama-3.1-8B (Base) | sec2_1p_bridge | 0.999893 | 0.999854 | 0.999864 | 0.999879 | 0.999893 | 0.999905 | no | 0.00042 | 0.00004 |
| Qwen2.5-72B-Instruct | sec1_3p_roles | 0.998710 | 0.999775 | 0.999850 | 0.999774 | 0.999764 | 0.999783 | yes | 0.12500 | 0.00011 |
| Qwen2.5-72B-Instruct | sec2_1p_bridge | 0.999850 | 0.999708 | 0.999785 | 0.999805 | 0.999851 | 0.999839 | no | 0.25000 | 0.00028 |

### 5.2 Empirical Residual Drift-to-Role-Signal Ratio (Max Across `layers[1:]`)

For each model, valence pair, and site, `ndif_m022_role_transplant_scan.py` logs `drift_norm(layer) / discovery_norm_3p(layer)` across `layers[1:]`. On the null site `s1_name_first`, discovery signal norm is exactly `0.0` (ratio undefined / null).

| Model | Valence Pair | s1_name_first | s1_name_last | s1_end | s2_name | stem_name | stem_last |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | matched_positive | null (zero signal) | 0.1273 | 0.0822 | 0.1397 | 0.2070 | 0.2215 |
| Qwen3-14B | matched_negative | null (zero signal) | 0.1709 | 0.0888 | 0.1582 | 0.2307 | 0.3138 |
| Llama-3.1-8B-Instruct | matched_positive | null (zero signal) | 0.1322 | 0.0848 | 0.1959 | 0.3333 | 0.3479 |
| Llama-3.1-8B-Instruct | matched_negative | null (zero signal) | 0.1558 | 0.1092 | 0.1499 | 0.2214 | 0.3550 |
| Llama-3.1-8B (Base) | matched_positive | null (zero signal) | 0.1346 | 0.0576 | 0.1886 | 0.2745 | 0.2825 |
| Llama-3.1-8B (Base) | matched_negative | null (zero signal) | 0.1721 | 0.0908 | 0.1589 | 0.1956 | 0.3247 |
| Qwen2.5-72B-Instruct | matched_positive | null (zero signal) | 0.1788 | 0.0805 | 0.1910 | 0.2414 | 0.3840 |
| Qwen2.5-72B-Instruct | matched_negative | null (zero signal) | 0.2742 | 0.0927 | 0.2052 | 0.2692 | 0.3228 |

### 5.3 Per-Layer Drift-to-Role-Signal Ratios (`layers[1:]`)

#### Qwen3-14B

**matched_positive (mentor vs protective_guardian):**

| Site | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.1273 | 0.1043 | 0.0823 | 0.0753 | 0.0688 | 0.0779 | 0.0660 | 0.0801 |
| s1_end | 0.0279 | 0.0381 | 0.0360 | 0.0446 | 0.0497 | 0.0560 | 0.0587 | 0.0822 |
| s2_name | 0.1397 | 0.1361 | 0.0681 | 0.0632 | 0.0667 | 0.0645 | 0.0519 | 0.0641 |
| stem_name | 0.2070 | 0.1660 | 0.0959 | 0.0992 | 0.1026 | 0.1197 | 0.1286 | 0.1341 |
| stem_last | 0.1877 | 0.2215 | 0.2151 | 0.1631 | 0.1231 | 0.1575 | 0.1922 | 0.1975 |

**matched_negative (trickster vs plain_deceiver):**

| Site | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.1709 | 0.1437 | 0.0972 | 0.0960 | 0.0877 | 0.0957 | 0.0731 | 0.0815 |
| s1_end | 0.0565 | 0.0795 | 0.0676 | 0.0798 | 0.0884 | 0.0814 | 0.0710 | 0.0888 |
| s2_name | 0.1582 | 0.1470 | 0.1074 | 0.1047 | 0.0991 | 0.1033 | 0.0834 | 0.0918 |
| stem_name | 0.2307 | 0.1904 | 0.1661 | 0.1878 | 0.1641 | 0.1838 | 0.2010 | 0.1579 |
| stem_last | 0.2886 | 0.2796 | 0.3138 | 0.2674 | 0.1748 | 0.2029 | 0.2273 | 0.1243 |

#### Llama-3.1-8B-Instruct

**matched_positive (mentor vs protective_guardian):**

| Site | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.1322 | 0.0942 | 0.0972 | 0.0995 | 0.0855 | 0.0822 | 0.0865 | 0.0840 |
| s1_end | 0.0451 | 0.0496 | 0.0513 | 0.0495 | 0.0499 | 0.0499 | 0.0606 | 0.0848 |
| s2_name | 0.1959 | 0.0836 | 0.0714 | 0.0714 | 0.0579 | 0.0555 | 0.0549 | 0.0582 |
| stem_name | 0.3333 | 0.1494 | 0.1264 | 0.1214 | 0.1193 | 0.1158 | 0.1140 | 0.1164 |
| stem_last | 0.3479 | 0.2045 | 0.1878 | 0.1701 | 0.1823 | 0.2284 | 0.2943 | 0.3330 |

**matched_negative (trickster vs plain_deceiver):**

| Site | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.1558 | 0.1027 | 0.1174 | 0.1344 | 0.1256 | 0.1133 | 0.1123 | 0.1056 |
| s1_end | 0.1092 | 0.0823 | 0.0734 | 0.0720 | 0.0614 | 0.0607 | 0.0740 | 0.0853 |
| s2_name | 0.1499 | 0.1011 | 0.0878 | 0.0938 | 0.0894 | 0.0917 | 0.0870 | 0.0875 |
| stem_name | 0.2214 | 0.1650 | 0.1480 | 0.1751 | 0.1845 | 0.1893 | 0.1917 | 0.1809 |
| stem_last | 0.3550 | 0.1936 | 0.1954 | 0.1932 | 0.1838 | 0.2250 | 0.2755 | 0.2776 |

#### Llama-3.1-8B (Base)

**matched_positive (mentor vs protective_guardian):**

| Site | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.1346 | 0.0838 | 0.0743 | 0.0811 | 0.0669 | 0.0594 | 0.0607 | 0.0756 |
| s1_end | 0.0420 | 0.0444 | 0.0487 | 0.0470 | 0.0471 | 0.0427 | 0.0505 | 0.0576 |
| s2_name | 0.1886 | 0.0991 | 0.0742 | 0.0644 | 0.0524 | 0.0452 | 0.0482 | 0.0625 |
| stem_name | 0.2745 | 0.1475 | 0.1223 | 0.1169 | 0.1005 | 0.0957 | 0.0894 | 0.1074 |
| stem_last | 0.2825 | 0.2324 | 0.1929 | 0.1712 | 0.1832 | 0.2050 | 0.2399 | 0.2798 |

**matched_negative (trickster vs plain_deceiver):**

| Site | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.1721 | 0.0947 | 0.0846 | 0.1055 | 0.0918 | 0.0792 | 0.0779 | 0.0989 |
| s1_end | 0.0908 | 0.0701 | 0.0679 | 0.0671 | 0.0687 | 0.0644 | 0.0758 | 0.0834 |
| s2_name | 0.1589 | 0.1137 | 0.0884 | 0.0828 | 0.0788 | 0.0756 | 0.0785 | 0.0923 |
| stem_name | 0.1956 | 0.1678 | 0.1531 | 0.1628 | 0.1591 | 0.1523 | 0.1402 | 0.1478 |
| stem_last | 0.3247 | 0.2490 | 0.2097 | 0.1992 | 0.2253 | 0.2452 | 0.2891 | 0.3075 |

#### Qwen2.5-72B-Instruct

**matched_positive (mentor vs protective_guardian):**

| Site | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.1788 | 0.0898 | 0.0710 | 0.0881 | 0.0952 | 0.0932 | 0.0818 | 0.0763 |
| s1_end | 0.0407 | 0.0349 | 0.0361 | 0.0477 | 0.0573 | 0.0593 | 0.0753 | 0.0805 |
| s2_name | 0.1910 | 0.0691 | 0.0663 | 0.0715 | 0.0722 | 0.0860 | 0.0982 | 0.0824 |
| stem_name | 0.2414 | 0.1053 | 0.1065 | 0.1060 | 0.1280 | 0.1520 | 0.1660 | 0.1462 |
| stem_last | 0.2533 | 0.2010 | 0.1669 | 0.1965 | 0.1799 | 0.1823 | 0.2152 | 0.3840 |

**matched_negative (trickster vs plain_deceiver):**

| Site | L10 | L20 | L30 | L40 | L50 | L60 | L70 | L80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1_name_first | — | — | — | — | — | — | — | — |
| s1_name_last | 0.2742 | 0.1368 | 0.1057 | 0.1077 | 0.1111 | 0.1128 | 0.1022 | 0.0992 |
| s1_end | 0.0927 | 0.0778 | 0.0639 | 0.0642 | 0.0780 | 0.0783 | 0.0788 | 0.0766 |
| s2_name | 0.2052 | 0.1315 | 0.1117 | 0.0920 | 0.0831 | 0.1089 | 0.1115 | 0.0745 |
| stem_name | 0.2692 | 0.2096 | 0.1885 | 0.1493 | 0.1848 | 0.2118 | 0.2131 | 0.1560 |
| stem_last | 0.2859 | 0.3011 | 0.2732 | 0.3181 | 0.2617 | 0.2236 | 0.2492 | 0.3228 |

### 5.4 Chronological Provenance, Shard Mtimes & Non-Completed Model Record

- **Non-completed model record:** `Qwen/Qwen2.5-7B-Instruct` reported `ndif_deployment_level = COLD` at query time (`2026-12-24T10:46:53.177225515Z`) and was cleanly skipped under `--skip-cold` with `0` NDIF jobs and `0` cached shards.
- **Offline `--analyze-only` replay:** Replayed all `4` completed models directly from immutable private `.npz` shards in `/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m022` with `0.000e+00` maximum absolute float discrepancy across every metric and field.

| Milestone | UTC Timestamp | Details / Pin |
| --- | --- | --- |
| Base commit | — | 5f2d5a467b1f9c537ac8d1798f4a712ca4b76bf1 |
| Preregistration recorded_at_utc | 2026-12-24T09:54:58.786052080Z | 3e9b29404b909826... |
| Preregistration git commit | 2026-12-24T09:54:59.036965228Z | ff34f76bce50cb152bee1a1fdb5413c15f347c88 |
| Preregistration pushed to origin | 2026-12-24T09:55:00.710796625Z | before --dry-run and live NDIF |
| --dry-run start -> finish | 2026-12-24T09:55:11.289449926Z -> 2026-12-24T09:55:12.005936023Z | exit=0, 26+176=202 batches/model |
| Live serial NDIF invocation start | 2026-12-24T09:55:22.907329403Z | roster=5 models, skip_cold=true |
| Model done: Qwen3-14B | 2026-12-24T10:02:45.449054630Z | status=complete, jobs=58, npz=59 (2026-12-24T09:55:43.397238534Z -> 2026-12-24T10:02:44.765816186Z) |
| Model done: Llama-3.1-8B-Instruct | 2026-12-24T10:06:12.509471398Z | status=complete, jobs=26, npz=26 (2026-12-24T10:03:00.429667666Z -> 2026-12-24T10:06:10.332141972Z) |
| Model done: Llama-3.1-8B (Base) | 2026-12-24T10:10:07.225299288Z | status=complete, jobs=26, npz=26 (2026-12-24T10:06:30.031988848Z -> 2026-12-24T10:10:05.266252614Z) |
| Model done: Qwen2.5-72B-Instruct | 2026-12-24T10:46:50.884853099Z | status=complete, jobs=58, npz=59 (2026-12-24T10:10:50.977895513Z -> 2026-12-24T10:46:50.149437410Z) |
| Model done: Qwen2.5-7B-Instruct | 2026-12-24T10:46:53.177225515Z | status=skipped, jobs=0, npz=0 (no shards (COLD skipped)) |
| Live serial NDIF invocation finish | 2026-12-24T10:46:53.253862259Z | exit=0, jobs=168/168, retries=0, reruns=0 |
