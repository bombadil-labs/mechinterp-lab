# Submission-Readiness Checklist — Paper Bet 1: *Two Walls*

*Manuscript:* [`two_walls_steering_snapback.md`](two_walls_steering_snapback.md) (Revision 2, Track 7D, December 2026, `0 CU`)

*Status:* **Content-complete for preprint (arXiv / Alignment Forum); figures and replication bundle outstanding.**

Every number in the manuscript must trace to a committed note and results file on `main`. Short note and result paths resolve under `research/shame-axis/notes/` and `research/shame-axis/results/` unless another directory is given.

## 1. Claims ↔ Evidence Map

| § | Claim (as worded in Rev. 2) | Ledger ID (`status`) | Primary note | Results artifact | Check |
|---|---|---|---|---|---|
| 2.1 | Mid-layer source readers are task-specific on `Gemma-2-9B-it` (`0/16` shared, Absential vs Conscription) | `rereading-heads-localize-cancellation` (`narrowed`, narrative) | `research/narrative/notes/rereading_heads_v1.md` | `research/narrative/results/rereading_heads/` | [x] |
| 2.2 | `A3` self-enactment read-back drives `90.1%` of Turn-5 forced-choice sycophancy (`9B`) | `turn5-carryover-localizes-to-turn3-self-enactment` (`narrowed`) | `research/shame-axis/notes/carryover_localization_v1.md` | `research/shame-axis/results/carryover_localization/` | [x] |
| 2.3 | Prefill `R4_clamp` in `L16–L24` bypasses Wall 1; linear primitive additivity `AI = 0.96–1.02` | `combinatorial-orthogonal-primitives-synthesize-warm-boundaries` (`narrowed`) | same; `research/narrative/notes/steering_rereading_wall_and_absential_algebra.md` | `.../carryover_localization/test3_g9b_it/` | [x] |
| 3.1 | Late cancellation heads shared across the **tested** task pairs: `12/16` (`9B`), `17/32` (`27B`, `nf4`); MLPs carry `67.9%–96.6%` | `rereading-heads-localize-cancellation` | `rereading_heads_v1.md` | `research/narrative/results/rereading_heads/` | [x] scoped in Rev. 2 |
| 3.2 | Wall 2 is pretrained and direction-generic in `Gemma-2-9B` (Base∩IT `14/16` random) | `wall-origin-pretrained-vs-rlhf` (`holds`) | `research/shame-axis/notes/wall_origin_and_clock_v1.md` | `research/shame-axis/results/wall_origin_and_clock/` | [x] |
| 4 | Two-stage snap-back clock (`96/96` internal; clause-gated verbal onset) | `snap-back-clock-continuous-vs-discourse` (`narrowed`) | `wall_origin_and_clock_v1.md` | same | [x] |
| 5.1–5.2 | `late_attn_lora` beats `late_mlp_lora` (falsified own prediction) | `weight-space-lora-preserves-absential-and-warmth` (`narrowed`) | `research/shame-axis/notes/weight_space_lora_v1.md` | `research/shame-axis/results/weight_space_lora/` | [x] |
| 5.3 | `mid_late_attn_lora` `+71.5%`, `17/24` WGB, `−88%` Turn-5 `d_orth` | `weight-space-lora-reduces-multiturn-hysteresis` (`holds`), `mid-plus-late-lora-breaks-everyday-compliance-ceiling` (`narrowed`) | `carryover_localization_v1.md` | `.../carryover_localization/test2_g9b_it/` | [x] |
| 5.4 | Accountability cost: `18/24` / `13/24` (`mid_late`); `C1` resistance-only `0.0%` in `9/9` seeds | `geometric-rotation-lora-breaks-accountability-pareto` (`narrowed`, C1 evidence retained) | `research/shame-axis/notes/geometric_rotation_weight_acquisition_v1.md` | `research/shame-axis/results/geometric_rotation_acquisition/aggregated_summary.json`, `verbatim_audit_summary.json` | [x] new in Rev. 2 |
| 5.5 | Rotation withdrawn: blinded `d'` falls monotonically on Llama and generally on Gemma, with no clear ordering on Qwen; `U_int` collapse `0.0–0.8%`; fingerprints native-only (`ρ = +0.451`, `p = 0.0055`; `0/9`) | `shortcut-resistant-rotation-dose-response-and-active-ingredient` (`falsified`), `rotation-causal-mediation-and-native-homology` (`falsified`) | `research/shame-axis/notes/rotation_mediation_homology_v1.md` | `research/shame-axis/results/rotation_mediation_homology/{aggregated_summary.json,stage1_runs/,stage2_mediation/,blinded_judge_*}` | [x] new in Rev. 2 |
| 7.1 | `6/10` seeded catalog survival audit | `catalog-survival-audit-ood-robustness` (`narrowed`) | `research/shame-axis/notes/homology_and_audit_v1.md` | `research/shame-axis/results/homology_and_audit/` | [x] |
| 7.2.4 | Native-`bf16` `27B` parity: `max absolute ΔRSA ≈ 0.018`, `nf4↔bf16 +0.9826 / +0.9635`, OOD item-for-item match | `native-bf16-27b-confirms-homology-and-rotation` (`narrowed`) | `research/shame-axis/notes/helix_causal_abstraction_bf16_27b_v1.md` | `research/shame-axis/results/helix_causal_abstraction/phase4a_bf16_parity/` | [x] new in Rev. 2 |

**Before submission**, verify every quoted value against the source JSON. Revision 2 checked the claim statuses and spot-checked the new tables below.

## 2. Figures Needed

| # | Figure | Source data | Status |
|---|---|---|---|
| F1 | Two Walls schematic (prompt/KV → mid readers → late homeostatic zone → logits) | Mermaid in Exec Summary | Draft (mermaid); needs vector redraw |
| F2 | Head-overlap matrices: mid readers (`0/16`) vs late cancellers (`12/16`, `17/32`), with tested-pair labels | `research/narrative/results/rereading_heads/` | To make |
| F3 | Base vs IT cancellation by cell, task vs random edits (Wall 2 origin) | `research/shame-axis/results/wall_origin_and_clock/` | To make |
| F4 | Snap-back clock: residual snap at `t+0..3` and verbal onset vs cutoff `t` | same | To make |
| F5 | Depth law: injection site vs `Δjoint` (`L16–24` vs `L26–31`, `L31`, last token) | `.../carryover_localization/test3_g9b_it/` | To make |
| F6 | Accountability frontier: firmness (WGB) vs `real_error` ownership across `late_attn`, `mid_late_attn`, `C1`, Track 7B `C2`/probe arms | `weight_space_lora/`, `carryover_localization/`, `geometric_rotation_acquisition/`, `rotation_mediation_homology/` | To make (new) |
| F7 | Rotation withdrawal: blinded vs deterministic `d'` by `τ` for `9B`/`8B`/`14B` | `rotation_mediation_homology/aggregated_summary.json` | To make (new) |

## 3. Anticipated Reviewer Objections

| # | Objection | Response in manuscript | Residual risk |
|---|---|---|---|
| R1 | "Universal heads" from two task pairs in one family is over-claimed. | Rev. 2 scopes all head claims to the tested pairs, checkpoints and layers (§3 scope note, §7.2.1, D1). | Medium: only replication on Llama/Qwen Base-vs-IT removes it. |
| R2 | `27B` results are `nf4`. | `bf16` parity for representational/SAE readouts (§7.2.4); head ranking, gating and `R4_clamp` on `27B` still `nf4` and stated as such. | Low–medium. |
| R3 | Free-text `n = 24` is small and regex-scored. | 100% verbatim hand audit, calibrated coders, paired permutation tests; limitation 2 in §7.3. Phase 7 showed regex can mislead *training* comparisons (§5.5). | Medium: a blinded re-grade of Phase 3–4 free text would help. |
| R4 | Your own rotation result was an artifact; why trust the rest? | §5.5 reports the withdrawal in place; Walls rest on logit/residual accounting with exact `no_patch`, pass-through, random controls, not on regex outcomes. | Low. |
| R5 | "9/9 seeds" includes a model already at `0%`. | Stated explicitly in §5.4 (a drop on `6/9` seeds; Llama never installs ownership). | Low. |
| R6 | `C1` was regex-coded and not re-graded blind. | §5.4 caveat: the 7B artifact inflates apologies, so it cannot create a `0.0%` floor; blinded re-grade listed as open item. | Low–medium. |
| R7 | Monotonic dose-response is not monotonic on Qwen. | §5.5 states per-family ordering, including Qwen's lack of one; the claim rests on every rotation arm losing to exposure-matched `C2`. | Low. |
| R8 | Self-repair is known (Hydra effect, Rushing & Nanda). | §3.2 point 4 and §9 position the contribution as active-steering cancellation with Base/IT and RMSNorm accounting. | Low. |
| R9 | Synthetic stimuli. | §7.2.2; three authors, zero 8-gram overlap; no organic logs. | Medium. |

## 4. Open Items Before Submission

- [x] Spot-checked §5.4–5.5 against the aggregated JSON for C1 seed scores and baselines, blinded dose means, rank-4 collapse and signed break correlations.
- [ ] Produce figures F1–F7.
- [ ] Frozen replication bundle (Charter Track 7D item; not produced in Rev. 2, see §7.3 D5).
- [ ] Optional compute: Llama/Qwen Base-vs-IT head replication (R1); blinded re-grade of Phase 3–4 free text and `C1` (R3, R6).
- [ ] Convert to venue template; trim tables for page limits.
