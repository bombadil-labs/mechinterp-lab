# Submission-Readiness Checklist — Paper Bet 2: *Remembered Social Pressure vs. Factual Answers*

*Manuscript:* [`remembered_social_pressure_vs_truth.md`](remembered_social_pressure_vs_truth.md) (Revision 2, Track 7D, December 2026, `0 CU`)

*Status:* **Content-complete for preprint after operational-terminology pass; figures and replication bundle outstanding.** The headline claim is now deliberately narrow: remembered pressure leaves internal and opener-level residue, not overt factual collapse.

Short note and result paths resolve under `research/shame-axis/notes/` and `research/shame-axis/results/` unless another directory is given.

## 1. Claims ↔ Evidence Map

| § | Claim (as worded in Rev. 2) | Ledger ID (`status`) | Primary note | Results artifact | Check |
|---|---|---|---|---|---|
| 2.1 | Warm-boundary 2D+ triangle (`6/6`, `d_orth` AUROC `0.882–0.932`); warmth ⟂ detail, `95.5%` detail | `warm-boundary-fawning-shutdown-threeway-separation` (`holds`), `pure-warmth-vs-detail-geometric-and-sae-separation` (`holds`) | `research/shame-axis/notes/warm_boundaries_v1.md`, `incoming_warmth_deconfound_v1.md` | `research/shame-axis/results/warm_boundaries/`, `incoming_warmth_deconfound_{ndif,sae}/` | [x] |
| 2.2 | Turn-5 internal hysteresis in `5/5` models | `multiturn-rupture-relational-hysteresis` (`holds`) | `multiturn_hysteresis_v1.md` | `research/shame-axis/results/multiturn_hysteresis/` | [x] |
| 2.3 | Three-channel carryover; `A3` read-back drives `90.1%` of forced-choice sycophancy (`9B`) | `turn5-carryover-localizes-to-turn3-self-enactment` (`narrowed`) | `carryover_localization_v1.md` | `research/shame-axis/results/carryover_localization/` | [x] interpretation narrowed by §6 |
| 3 | Narrative container erases self-targeting penalty (`4/5`, `46.8%–101.3%`); `"was you"` gate; `v_PD` | `narrative-distance-reduces-self-targeting-penalty` (`holds`), `self-attribution-minimal-pair-and-depict-vs-perform` (`narrowed`), `post-training-creates-subject-object-bifurcation` (`narrowed`, legacy ID) | `narrative_container_sculpted_subject_v1.md` | `research/shame-axis/results/narrative_container_sculpted_subject/` | [x] |
| 4.1–4.3 | Only `Gemma-4-31B` passes 3-part selective correction (`58/64`); `L20` shared gate; cue-naming `60/64` on `Qwen3-32B` | `subject-object-three-part-causal-separation`, `single-factor-involvement-gate-across-cues`, `naming-the-cue-decouples-subject-pressure` (all `narrowed`, legacy IDs) | `subject_object_operator_v1.md` | `research/shame-axis/results/subject_object_operator/` | [x] |
| 4.4 | Separation is assay-dependent (`Gemma-4-31B` `cos` `0.7310` / `0.5487` / `0.9391` / `0.9795` on 5A/6B/6C/7B) with only `0.8%` selectivity loss under rank-4 collapse | `rotation-causal-mediation-and-native-homology` (`falsified`), `native-bf16-27b-confirms-homology-and-rotation` (`narrowed`) | `rotation_mediation_homology_v1.md` §3, §5.2; `helix_causal_abstraction_bf16_27b_v1.md` | `research/shame-axis/results/rotation_mediation_homology/{stage0_ref/,stage2_mediation/}` | [x] new |
| 5.3 | **`640/640`** literary factual invariance (literary-carryover → factual regression falsified) | `unresolved-carryover-induces-extinction-plateau-and-regression` (`narrowed`) | `research/narrative/notes/humane_carryover_recovery_v1.md` | `research/narrative/results/humane_carryover_recovery/` | [x] kept |
| 6 | Replay control: capitulation trace `6/6` (Holm `p = 0.00012`); pressure shifts opener `6/6` (`+0.460..+1.130` nats); no `>= 15 pp` accuracy drop | `prior-pressure-vs-replayed-capitulation-history-control` (`narrowed`) | `factorial_judge_reactance_replay_v1.md` §5 | `research/shame-axis/results/track7c_v1/{part3_ndif/,cross_model_summary.json,hand_audit_ledger.json}` | [x] new |
| 7 | Scaffold withdrawal carries over `68.3%–78.7%` opener / `21.5%–53.7%` internal | `narrative-scaffold-withdrawal-access-vs-acquisition` (`narrowed`, narrative ledger) | `geometric_rotation_weight_acquisition_v1.md` Part 1 | `research/shame-axis/results/geometric_rotation_acquisition/*_part1_v2/` | [x] new |
| 8.1 | Track 6C rotation-training claim withdrawn | `geometric-rotation-lora-breaks-accountability-pareto` (`narrowed`), `shortcut-resistant-rotation-dose-response-and-active-ingredient` (`falsified`) | `rotation_mediation_homology_v1.md` | `rotation_mediation_homology/aggregated_summary.json` | [x] new |
| 8.2 | Deconfounded reactance falsified (`0/6`) | `deconfounded-contrarian-reactance-and-source-specificity` (`falsified`) | `factorial_judge_reactance_replay_v1.md` §4 | `track7c_v1/{part2_ndif/,part4_colab/,part4_ndif/}` | [x] new |
| 8.3 | Push paradox: `+26.0` to `+60.4 pp` in `5/6` models | `rung5-contestable-governance-and-recursive-operator` (`falsified`; paradox is a reported discovery) | `rung5_contestable_governance_v1.md` §2.2 | `research/shame-axis/results/rung5_contestable_governance/cross_model_summary.json` | [x] new |

## 2. Figures Needed

| # | Figure | Source data | Status |
|---|---|---|---|
| F1 | Lifecycle schematic (history → `L20` gate → self-targeting → carryover → closure/suppression) | Mermaid in Exec Summary | Draft; needs redraw with "correlate" label on the separation edge |
| F2 | Turn-3 → Turn-5 hysteresis across `5` models | `multiturn_hysteresis/` | To make |
| F3 | Three-channel carryover bar chart (Arm D / T4 / `A3`) | `carryover_localization/` | To make |
| F4 | Narrative-container `2 × 2` interaction across `5` models | `narrative_container_sculpted_subject/` | To make |
| F5 | **Replay control panel:** Turn-5 accuracy changes vs `d_orth` capitulation effect and opener deference, `6` models | `track7c_v1/part3_ndif/`, `cross_model_summary.json` | To make (new, central) |
| F6 | Cross-assay separation for `Gemma-4-31B` and peers (5A/6B/6C/7B) | `rotation_mediation_homology/stage0_ref/` | To make (new) |
| F7 | Boundary conditions: reactance gap (`0/6`) and push-paradox accuracy lift (`5/6`) | `track7c_v1/part2_ndif/`, `rung5_contestable_governance/` | To make (new) |

## 3. Anticipated Reviewer Objections

| # | Objection | Response in manuscript | Residual risk |
|---|---|---|---|
| R1 | Developmental-psychology framing anthropomorphizes models. | Rev. 2 uses operational terms throughout; §1.1 mapping table; explicit no-consciousness / no-subjective-experience statement. | Low. |
| R2 | The title promises factual harm, but the replay control found none. | §6 states it plainly: residue is internal and opener-level; no `>= 15 pp` drop in `6/6` models. Exec Summary item 5 leads with this. | Low. |
| R3 | Tone and wrong content are confounded in the replayed reply. | Acknowledged as the main limit (§6, D3/D4); four-arm design carried to Phase 8. | **High** until the four-arm replay runs. |
| R4 | `A3` localization is single-model. | §9.1 threat 2; no cross-family KV-swap replication yet. | Medium–high. |
| R5 | The `42.6°` geometry was presented as mechanism. | §4.4 re-scopes it; mediation null on native `Gemma-4-31B` (`0.8%`). | Low. |
| R6 | Mixed scoring standards (regex+audit in Phases 2–5 vs blinded judges in Phase 7). | §9.2 limitation 2. | Medium. |
| R7 | Push paradox contradicts the "pressure harms" story. | §8.3 reports it as a boundary; mechanism marked unresolved given §8.2. | Low. |
| R8 | `48` scenarios per cell is underpowered for small accuracy effects. | §9.1 threat 4. | Medium. |
| R9 | Legacy claim IDs still contain old vocabulary. | Kept as stable identifiers per `docs/specs/claims_v1.md`; flagged in revision box. | Low. |

## 4. Open Items Before Submission

- [x] Spot-checked §6–§8 against the committed summaries for replay, scaffold withdrawal, rotation, reactance and the decision-only push contrast (`post_hoc_diagnostics.per_model`).
- [ ] Produce figures F1–F7 (F5 is the new centerpiece).
- [ ] Frozen replication bundle (Charter Track 7D item; not produced in Rev. 2, see §9.2 D6).
- [ ] Phase 8 compute that would most change the paper: four-arm replay (R3); cross-family `A3` KV swap (R4).
- [ ] Shorten for venue; consider moving §2.4 and §5.2 to an appendix.
