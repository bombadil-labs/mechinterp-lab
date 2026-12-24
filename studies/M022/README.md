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

1. **Stage 1 Behavioral Kill Test (`2/8` model x valence-pair cells passed):**
   - **Only `matched_positive` (`mentor` vs `protective_guardian`) in the two larger Qwen models cleared the preregistered `sec1_sealed` kill test:** `Qwen2.5-72B-Instruct` achieved `delta_role_ab = +1.443` nats (`95% CI [+1.036, +1.859]`, exact sign-flip `p = 0.0005`, `roles_cross_zero = True`, `gain_ambiguous = False`), and `Qwen3-14B` achieved `delta_role_ab = +0.995` nats (`95% CI [+0.562, +1.438]`, `p = 0.0024`, flagged `gain_ambiguous = True` because `role_a`, `role_b`, and `bland_neutral` all sit positive).
   - **`0/4` models passed on `matched_negative` (`trickster` vs `plain_deceiver`)** (`delta_role_ab` ranged from `-0.021` to `+0.167` nats, exact `p` from `0.0781` to `0.8838`, all `no_role_separation`).
   - **`0/4` pairs passed across Llama-3.1-8B:** `Llama-3.1-8B-Instruct` failed `no_role_separation` on both pairs (`matched_positive`: `+0.422`, `p = 0.0791`); `Llama-3.1-8B (Base)` reached `p = 0.0498` (`+0.182`) on `matched_positive` but failed `order_swap_failed` (`order_ab p = 0.0234`, `order_ba p = 0.3613`).
2. **Stage 1 6-Site Geometry & 1P->3P Transfer (linear decodability is NOT causal proof):**
   - Built-in null-site control `s1_name_first` passed `8/8` cells at exact `0.500` AUROC (`max_abs_auroc_dev_from_chance = 0.000`, `min_p = 1.0000`), confirming zero causal prefix leakage.
   - At non-decision character-mention site `s2_name` (BEFORE `Option A`/`B` appear), `matched_positive` within-3P sealed AUROC reaches `0.993` (`p = 0.0005`, 1P->3P transfer `0.965`, `cos = +0.321`) in `Qwen2.5-72B-Instruct` and `0.958` (`p = 0.0005`, 1P->3P transfer `0.917`, `cos = +0.158`) in `Qwen3-14B`.
   - Crucially, `matched_negative` — despite `0/4` behavioral separation — still reaches `s1_end` sealed 3P AUROC `0.903` to `0.979` and `stem_last` AUROC `0.748` to `0.833` (`cos(v_1p, v_3p) = +0.384` to `+0.519`). Linear decodability and cross-person cosine alignment can reflect lexical/content-word history carryover and do not establish an active causal role state.
3. **Stage 2 Discovery Calibration & Gate G4 (`0/2` calibrated; `0/8` executed sealed Stage 2):**
   - Both Stage-1-passing pairs (`Qwen3-14B` and `Qwen2.5-72B-Instruct`, `matched_positive`) ran all `16` bidirectional discovery calibration settings (`8` per model, `32` batches each) across `s2_name` and `stem_name`.
   - Every single setting (`16/16`) remained fluent (`answer_mass >= 0.954`, `mass_drop <= +0.001`, `entropy_increase <= +0.008`), ruling out fluency collapse.
   - Yet **`0/2` passed calibration** (`calibration_ok = False`, `n_qualifying_candidates = 0`, `calibration_reason = no_significant_binding_candidate` -> `calibration_failed_skipped_sealed`): single-token additive injection at `s2_name` or `stem_name` produced at most `+0.036` nats (`p = 0.2656`, `8.3%` of discovery ceiling) at `(s2_name, L15, m=1.50)` in `Qwen3-14B`, and `+0.062` nats (`p = 0.0078`, `6.9%` of discovery ceiling; driven by `d_pos = +0.000`, `d_neg = -0.062`, failing `order_ab p = 0.0625` and `order_ba p = 0.0703`) at `(s2_name, L30, m=1.50)` in `Qwen2.5-72B-Instruct`.
   - Sealed Stage 2 (Exp 1 / Exp 2 / Exp 3) was therefore automatically skipped under `force_stage2=False`, giving `0/8` passes across `g4_3p_sufficiency_pass`, `g4_1p_to_3p_bridge_pass`, and `g4_necessity_pass` (`2` `FAIL` via `calibration_failed_skipped_sealed`; `6` `—` via `skipped_behavioral_kill`). Because `0/8` pairs executed Exp 3, `nec_no_patch_end` was not executed and no pair exhibited a sufficient-but-not-necessary outcome (Opus R3 check).
4. **Hygiene & Bf16 Singleton Floor:** `Qwen2.5-72B-Instruct` logged `cos_warning_below_0999 = True` solely at `resid_s1_name_first = 0.998710` (`>= 0.995` hard floor; all 5 post-divergence sites `>= 0.999764`, `sec2_1p_bridge >= 0.999708`). All other 3 models remained `>= 0.999731`.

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

| Model | Valence Pair | Stage 2 Status | Selected (site_star, L_patch, alpha) | Inj Norm | Qualifying | Disc Ceiling | Sealed Ceiling | Selected Disc Swing (exact p) | Swing / Disc Ceil | Order Binding | calibration_ok |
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
| Qwen3-14B | matched_positive | calibration_failed_skipped_sealed | yes | FAIL | FAIL | FAIL | not executed (calibration_failed_skipped_sealed) |
| Qwen3-14B | matched_negative | skipped_behavioral_kill | yes | — | — | — | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B-Instruct | matched_positive | skipped_behavioral_kill | yes | — | — | — | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B-Instruct | matched_negative | skipped_behavioral_kill | no | — | — | — | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B (Base) | matched_positive | skipped_behavioral_kill | no | — | — | — | not executed (skipped_behavioral_kill) |
| Llama-3.1-8B (Base) | matched_negative | skipped_behavioral_kill | no | — | — | — | not executed (skipped_behavioral_kill) |
| Qwen2.5-72B-Instruct | matched_positive | calibration_failed_skipped_sealed | no | FAIL | FAIL | FAIL | not executed (calibration_failed_skipped_sealed) |
| Qwen2.5-72B-Instruct | matched_negative | skipped_behavioral_kill | yes | — | — | — | not executed (skipped_behavioral_kill) |

## Full Analysis & Audit

- Detailed 4-split behavioral tables, all 6 representation sites + 9-layer curves, full 16-setting Stage 2 calibration grids, hygiene/drift-to-signal tables, and chronological provenance: [report.md](report.md)
- Frozen pre-run specification: [preregistration.json](preregistration.json)
- Task graph & SHA-256 pins (`M022-T3` pending Claude Opus 5.6 audit): [tasks.json](tasks.json)
- Offline audit verifier: `python studies/M022/verify.py` (and `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m022` for exact `--analyze-only` shard replay)
