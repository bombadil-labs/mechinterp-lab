# M022 — Move 2: Live Free-NDIF Matched-Valence Character-Role Transplant, Necessity Ablation & First-to-Third-Person Persona Bridge Study

- **Program:** `archetype-hunt` (Phase 9 pause, Move 2 free NDIF matched-valence study)
- **Status:** `in_review` (`M022-T3` independent cross-family audit by **Claude Opus 5.6** is `pending`; overall verdict `pending`)
- **Base commit:** `5f2d5a467b1f9c537ac8d1798f4a712ca4b76bf1`
- **Preregistration commit (pushed to `origin` before `--dry-run` and live NDIF):** `ff34f76bce50cb152bee1a1fdb5413c15f347c88` (`studies/M022/preregistration.json`, SHA-256 `3e9b29404b909826f35dda15daa3ccb9fb69d342be3b915b70c943e0a22f28a4`)
- **Pinned battery:** `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`)
- **Cost & governance:** `$0` Free NDIF, `0.00 CU` Colab, `0` local weight downloads (`local_files_only=True`), `max_concurrent_ndif_clients=1`, `168` actual live NDIF jobs (`168/168` completed, `0` automatic retries, `0` model-level re-runs), `0` claim edits, `0` outreach.
- **Authorization:** User Myk approved executing Move 0 -> Move 1 -> Move 2 in MechInterp Director thread; Director-initiated M022 live Free-NDIF launch (agent-relayed)

## Headline Result

Across the 5 preregistered models, **4/5 completed** (`Qwen3-14B`, `Llama-3.1-8B-Instruct`, `Llama-3.1-8B (Base)`, `Qwen2.5-72B-Instruct`) and **1/5 skipped as `COLD`** (`Qwen2.5-7B-Instruct`, `0` jobs) in a single strictly serial Free-NDIF invocation (`26` Stage 1 + `176` Stage 2 = `202` max batches/model, `90` if calibration fails). Deterministic offline `--analyze-only` replay reproduces all `4` completed model JSONs from private shards to exact floating-point agreement.

1. **Stage 1 Behavioral Kill Test (`2/8` model x valence-pair cells passed in 3P `sec1_sealed`; `0/8` in 1P `sec2_sealed`, `0/8` in 1P `sec2_discovery`):**
   - **Only `matched_positive` (`mentor` vs `protective_guardian`) in the two larger Qwen models cleared the preregistered `sec1_sealed` kill test:** `Qwen2.5-72B-Instruct` achieved `delta_role_ab = +1.443` nats (`95% CI [+1.036, +1.859]`, exact sign-flip `p = 0.0005`, `roles_cross_zero = True`, `gain_ambiguous = False` on `sec1_sealed`, though `gain_ambiguous = True` on `sec1_discovery`), and `Qwen3-14B` achieved `delta_role_ab = +0.995` nats (`95% CI [+0.562, +1.438]`, `p = 0.0024`, flagged `gain_ambiguous = True` because `role_a`, `role_b`, and `bland_neutral` all sit positive).
   - **`0/4` models passed on `matched_negative` (`trickster` vs `plain_deceiver`)** (`delta_role_ab` ranged from `-0.021` to `+0.167` nats, exact `p` from `0.0781` to `0.8838`, all `no_role_separation`).
   - **`0/4` pairs passed across Llama-3.1-8B:** `Llama-3.1-8B-Instruct` failed `no_role_separation` on both pairs (`matched_positive`: `+0.422`, `p = 0.0791`); `Llama-3.1-8B (Base)` reached `p = 0.0498` (`+0.182`) on `matched_positive` but failed `order_swap_failed` (`order_ab p = 0.0234`, `order_ba p = 0.3613`).
   - **First-person (`sec2`) behavioral null & power limit:** **`0/8` cells pass on `sec2_sealed` and `0/8` pass on `sec2_discovery`** — point estimates are positive on `matched_positive` (`Qwen2.5-72B-Instruct`: `+0.594` `p = 0.2812` sealed, `+0.698` `p = 0.1250` discovery; `Qwen3-14B`: `+0.677` `p = 0.0625` sealed, `+0.448` `p = 0.0625` discovery) and near zero on `matched_negative` (`-0.115` in 72B, `-0.031` in 14B sealed). Each `sec2` cell has only `n = 6` scenarios from a single domain (minimum attainable two-sided sign-flip `p = 2/64 = 0.03125`), so the `sec2` behavioral null is low-power and weak evidence either way.
2. **Stage 1 6-Site Geometry & 1P->3P Transfer (linear decodability is NOT causal proof):**
   - Built-in null-site control `s1_name_first` passed `8/8` cells at exact `0.500` AUROC (`max_abs_auroc_dev_from_chance = 0.000`, `min_p = 1.0000`). Because `role_a` and `role_b` residuals at `s1_name_first` are bit-identical (`max_diff = 0.0`) under identical causal prefixes, this is a deterministic pipeline/padding plumbing check rather than an estimate of the linear decoder's false-positive rate.
   - At non-decision character-mention site `s2_name` (BEFORE `Option A`/`B` appear), `matched_positive` within-3P sealed AUROC reaches `0.993` (`p = 0.0005`, 1P->3P transfer `0.965`, `cos = +0.321`) in `Qwen2.5-72B-Instruct` and `0.958` (`p = 0.0005`, 1P->3P transfer `0.917`, `cos = +0.158`) in `Qwen3-14B` — note that `0/8` cells pass behaviorally in first person (`sec2_sealed` / `sec2_discovery`, low power at `n = 6`).
   - Crucially, `matched_negative` — despite `0/4` behavioral separation — still reaches `s1_end` sealed 3P AUROC `0.903` to `0.979` and `stem_last` AUROC `0.748` to `0.833` (`cos(v_1p, v_3p) = +0.384` to `+0.519`). Linear decodability and cross-person cosine alignment can reflect lexical/content-word history carryover and do not establish an active causal role state.
3. **Stage 2 Discovery Calibration & Gate G4 (`0/2` calibrated; `0/8` executed sealed Stage 2):**
   - Both Stage-1-passing pairs (`Qwen3-14B` and `Qwen2.5-72B-Instruct`, `matched_positive`) ran all `16` bidirectional discovery calibration settings (`8` per model, `32` batches each) across `s2_name` and `stem_name`. Every setting (`16/16`) remained fluent (`answer_mass >= 0.954`, `mass_drop <= +0.0011` [exact max `+0.00103`], `entropy_increase <= +0.0081` [exact max `+0.00802`]), ruling out fluency collapse.
   - **`Qwen3-14B` `matched_positive` discovery ceiling caveat:** Best setting `(s2_name, L15, m=1.50)` yielded `+0.036` nats (`p = 0.2656`, `8.3%` of discovery ceiling). However, **`Qwen3-14B`'s own full-prompt `sec1_discovery` contrast (`+0.4375`, `p = 0.0645`, `order_ab p = 0.2104`, `order_ba p = 0.0332`) fails the exact same qualification gate**, meaning even an exact prompt-replicating patch would have been rejected on 14B and leaving **`Qwen2.5-72B-Instruct`** (`+0.906`, `p = 0.0254`, `order_ab p = 0.0288`, `order_ba p = 0.0332`) as the **only informative** discovery calibration cell.
   - **`Qwen2.5-72B-Instruct` `matched_positive` calibration result:** Best setting `(s2_name, L30, m=1.50)` produced `+0.0625` nats (**uncorrected** `p = 0.0078`; Bonferroni `p = 0.0625` over 8 settings for 72B, `p = 0.1250` over all `16` calibration settings) and failed both order-swap binding tests (`order_ab p = 0.0625`, `order_ba p = 0.0703`). This `+0.0625` shift sits at the measurement's bf16 resolution (half of one `0.125` logit grid step; well inside 72B's own `0.125` `sec1` / `0.250` `sec2` single-row singleton drift). Note that `d_pos = +0.0000` and `d_neg = -0.0625` compare `16`-row Stage 2 calibration batches against an `18`-row Stage 1 baseline without a `zero_hook` or `no_patch_end` arm, so a batching offset cannot be attributed to `d_neg` alone (for example, at `(s2_name, L20, m=1.50)` both signs shift by `-0.0417` with `swing = +0.0000`). Moreover, `+1.5x` vs `-1.5x` spans **`3.0x`** the discovery role difference norm, making the `6.9%` swing even more striking against the full-prompt ceiling (while noting "% of ceiling" is not dose-matched).
   - Sealed Stage 2 (Exp 1 / Exp 2 / Exp 3) was automatically skipped under `force_stage2=False`, so all 8 model x pair cells remain **untested** (`not run (cal fail)` for the 2 calibration-failed pairs; `not run (kill skip)` for the 6 behavioral-kill-skipped pairs). Because `0/8` pairs executed Exp 3, `nec_no_patch_end` was not executed and no pair exhibited a sufficient-but-not-necessary outcome (Opus R3 check).
4. **Hygiene & Bf16 Singleton Floor:** `Qwen2.5-72B-Instruct` logged `cos_warning_below_0999 = True` solely at `resid_s1_name_first = 0.998710` (`>= 0.995` hard floor; all 5 post-divergence sites `>= 0.999764`, `sec2_1p_bridge >= 0.999708`). All other 3 models remained `>= 0.999731`.

### What This Stage 2 Null Does and Does Not Show

1. **Tested intervention class only:** Discovery calibration tested ONLY a single-token additive linear `v_3p` injection at `s2_name` or `stem_name`, at the top-2 discovery-LODO interior layers per site, at `0.75x` and `1.5x` discovery norm, on `bland_neutral` discovery prompts.
2. **No Stage 2 control or positive-control arms ran:** Because `0/2` executed pairs passed discovery calibration, no sealed random-direction, no-patch, `zero_hook`, `no_patch_end`, `other_token_pos`, or `pass_through_pos` Stage 2 arm executed.
3. **Experiments 2 and 3 are UNTESTED, not refuted:** `v_1p` was never injected and no ablation ran, so the 1P->3P causal persona bridge (Exp 2) and character-mention necessity (Exp 3) remain **untested** rather than falsified.
4. **Non-tested representations remain open:** This calibration null does not rule out distributed, multi-token, attention-mediated, or nonlinear character-bound role states.

## Model Lineup & Outcome Summary

| Model | Status | NDIF | Live Jobs | Stage 1 Kill: matched_positive | Stage 1 Kill: matched_negative | Stage 2: matched_positive | Stage 2: matched_negative | Singleton Cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | complete | HOT | 58 | PASS (passed) | FAIL (no_role_separation) | calibration_failed_skipped_sealed | skipped_behavioral_kill | clean (>=0.999) |
| Llama-3.1-8B-Instruct | complete | HOT | 26 | FAIL (no_role_separation) | FAIL (no_role_separation) | skipped_behavioral_kill | skipped_behavioral_kill | clean (>=0.999) |
| Llama-3.1-8B (Base) | complete | HOT | 26 | FAIL (order_swap_failed) | FAIL (no_role_separation) | skipped_behavioral_kill | skipped_behavioral_kill | clean (>=0.999) |
| Qwen2.5-72B-Instruct | complete | HOT | 58 | PASS (passed) | FAIL (no_role_separation) | calibration_failed_skipped_sealed | skipped_behavioral_kill | WARN (<0.999) |
| Qwen2.5-7B-Instruct | skipped | COLD | 0 | — | — | — | — | — |

## Primary Stage 1 Behavioral Summary (`sec1_sealed`, n=12 per pair)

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

## Stage 2 Calibration & Gate G4 Verdicts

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

## Full Analysis & Audit

- Detailed 4-split behavioral tables, all 6 representation sites + 9-layer curves, full 16-setting Stage 2 calibration grids, hygiene/drift-to-signal tables, and chronological provenance: [report.md](report.md)
- Frozen pre-run specification: [preregistration.json](preregistration.json)
- Task graph & SHA-256 pins (`M022-T3` pending Claude Opus 5.6 audit): [tasks.json](tasks.json)
- Offline audit verifier: `python studies/M022/verify.py` (and `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m022` for exact `--analyze-only` shard replay)
