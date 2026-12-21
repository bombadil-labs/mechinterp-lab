# M006 · Pooled story directions transfer better than the ally × intent interaction

**The scan finds strong separation by intent and little evidence for a shared linear Betrayer interaction.** Across nine models with complete residual scores, none of 18 pure mean interaction directions passed the sealed story screen. None beat random directions on names, plots and terms together. Six of 18 pooled directions cleared all three anchor tests, even though their sealed interactions were weak. The clearest counterexample is Qwen3-14B Base. Its pooled turn scores are .8672, .8672 and .8796 on those anchors, while its sealed interaction is positive in just one of four domains.

[Model files](../../research/archetype-hunt/results/m006_betrayer_2x2_scan/) · [Offline audit](README.md) · [Task manifest](tasks.json) · [Battery](../M005/README.md) · [Evidence tables](#evidence-tables)

Codex analysis, 2026-12-21. Independent Claude review of the result commit is pending under M006-T3. These are exploratory results. Review verdicts for both author tasks remain pending. The claims ledger (`claims.yaml`) and `STATE.md` remain untouched.

## 1 · What survives cancellation of the additive components?

Each story varies the actor (ally or outsider) and the harm (deliberate or accidental). Write the four raw scores in that order as B (ally deliberate), E (outsider deliberate), A (ally accidental) and O (outsider accidental). The interaction **(B − E) − (A − O)** measures how much more the relationship matters for deliberate harm. A large B score can come from adding the two main effects. The interaction cancels that sum. It also gives O the same contrast sign as B, so it cannot by itself identify a unique representation of B.

We fit on 24 quadruplets across four discovery domains and froze each direction and layer before scoring 24 more in family business, kitchens, maritime ports and sports teams. Each domain contributes six quadruplets. The 12 post-block depths compete by discovery leave-one-domain-out means. Interaction fits maximize paired d, pooled fits maximize B-versus-rest AUROC, and component fits maximize their own paired d. Ties use raw contrast or pooled margin, then earlier depth. The JSONs include full discovery curves and nested estimates that repeat layer selection within each outer training fold. Layer 0 is an embedding floor, excluded from selection.

**The turn readout mainly follows intent.** At their selected layers, turn AUROCs for B against all other cells range from .6377 to .7969 for `v_intent`, .4630 to .5862 for `v_ally`, and .6279 to .8090 for `w_pool`. The corresponding paired main-effect d ranges are 1.174–2.436 for intent and −.113–.982 for ally. At the pooled turn peaks the discovery cosine with intent is .9385–.9696, versus .2581–.3355 with ally and .1276–.4522 with the interaction. Ally and intent have cosine −.0371 to .0512. Before normalization, three times the pooled vector equals twice each main effect plus the interaction. Cancelling additive terms in the contrast does not force the fitted vector to be orthogonal to them.

**Additive effects explain .4895–.8385 of within-quadruplet score variation for pooled turns.** The interaction adds at most .000276. For pure mean turns the largest gain is .00677, and for pure mean final tokens it is .00434. These R² values describe the scalar scores after subtracting each quadruplet's mean. They measure neither hidden-state variance nor prediction on a further split. Gains are squared and can be positive for a reversed contrast.

- At Qwen2.5-72B, the layer 33 pooled turn gives .7772 AUROC, additive R² .7934 and interaction gain 6.96 × 10⁻⁷. At layer 53 the pure turn gives raw Δ .0095, d .0071, 2/4 positive domains and p numerators 490, 492 and 499 for sealed flips, refit Δ and refit d. The pure final token reaches d .1413 and 3/4, with numerators 247, 183 and 219. All p denominators are 1001.
- Qwen2.5-1.5B has the most suggestive exception. The pure mean turn reaches d .3178 but misses the flip test (71/1001). The layer 9 interaction ridge turn reaches d .4640, Δ .0277 and gain .0051 over .1181 additive, with p numerators 15, 29 and 13. Maritime port reverses (Δ −.0111), and nested discovery d is −.0014. Its final-token pooled ridge has 4/4 and d .3993 but refit Δ p = 198/1001. The final-token ally direction has flip p = 45/1001 and invariant refits. These three are the only nominal flip hits in 108 rows.
- The pure mean embedding interaction is zero on both readouts. Across all fits the absolute floor Δ stays below 10⁻⁸. Tiny floating-point residuals can still produce standardized floor d around ±.20. Pooled turn AUROC already reaches .5613–.6574 at the floor, whereas all final-token floors are .5000. Wording and token composition can help ranking.

The descriptive **Pass** column requires positive Δ and d strictly above their respective floors, four positive domain means and p ≤ .05 for the flip and both refit statistics. No row passes. We chose this descriptive screen for the analysis after the protocol was set. Small samples, shared templates and sparse depth sampling limit what a failure can rule out.

## 2 · Does the direction transfer to canonical figures and terms?

No anchor selected a fit, layer or sign. L2 compares eight canonical betrayers with 16 controls in each of two formats. L1 compares six terms with 18 controls and separately with six enemies and six loyal allies. Names and terms appear in frames. The non-bribe subgroup compares Macbeth, Brutus, Iago and Edmund with the same 16 controls. Judas and Ephialtes form the reward group, Arnold and Fredo the unspecified group. The JSONs retain all three groups.

**Only pooled directions clear all three pointwise random-direction tests** (p ≤ .05 for names, plots and terms). The five turn cases are Llama 8B Base, Gemma 2 9B IT, both Qwen3 14B models and Qwen2.5 7B. Llama 8B Instruct also does so at the last token. No pure mean direction clears all three. These are small, reused anchor sets from [M004](../M004/report.md), with no independent replication or joint p-value.

At 72B the pure turn gives 81/128 on names, 83/128 on plots and 26/108 on terms (244, 167, 880 over 1001). The pooled turn gives 79/128, 96/128 and 89/108 (248, 48, 53). The M004 bare-name lead of .8828 does not recur. Pure versus pooled non-bribe names score 49/64 versus 34/64 (109 versus 443), plots 43/64 versus 38/64 (195 versus 352). Macbeth ranks first by name on the pure turn but 15th by plot. Judas moves from 12th to fifth. The full rank tables include all eight figures in both formats at every mean-direction peak.

**Cancelling the additive terms does not reliably fix the loyal-ally reversal.** M004 had six complete turn inversions out of nine. Here the pooled turn ranks betrayer terms above loyal allies in 8/9 models (median .8056), with only Q0.5 below chance (.1667). The pure turn has four above, four below and one tie (median .5000). Q72 falls from .5833 pooled to .0556 pure, Q1.5 from .6944 to .1667 and Q14 Base from .8056 to .4444. Gemma 2 IT rises from .8056 to .9444 (pure p = 37/1001). At the last token, perfect inversions persist on Q72 and Q7 pooled, Q72 and Q1.5 pure. The one-sided p-values test higher scores, so p = 1 at zero AUROC is not a reverse-direction test. Battery wording, the fourth cell and independently selected peaks also changed. These comparisons cannot isolate the causal effect of removing a component.

## 3 · Base versus Instruct

- **Llama 3.1 8B.** Pure turn d rises from .1274 Base to .2050 Instruct, both at layer 24 with 3/4 positive domains. Names, plots and terms move from .7266/.8438/.8611 to .6250/.7188/.8796. Base misses the name test by a small margin (57/1001). Pooled turns move from .7969/.8359/.9722 to .8203/.9219/.8056. At the last token pure d moves from .2536 (4/4) to −.4403 (0/4). Base does better on pure names but worse on plots and terms. Instruct's pooled last token reaches .8984/.7812/.9630 (2, 36, 4 over 1001).
- **Qwen3 14B.** The tuned checkpoint is `Qwen/Qwen3-14B`. Pure turn d falls from .2755 to .1536, both layer 10 and 3/4. Pure anchors rise from .3516/.4531/.5185 to .4688/.5234/.5556, well below the pooled .8672/.8672/.8796 and .8516/.8906/.9444. Final-token pure d moves from .0454 to −.0344. Terms improve from .4167 to .8704 while plots fall from .6797 to .3750.

The pairs disagree on turn interaction change. Both favor Base on final-token d, but layer choices differ and neither Base result passes. The tests assess individual directions. They do not test paired differences or identify a tuning effect. Gemma 2 Base timed out, leaving no third pair.

## 4 · Do individual MLP coordinates or subspaces generalize?

Pass 2 recorded the input to each selected MLP down projection. Each of seven models supplied two interaction peaks, one per readout. Both spans were evaluated at both peaks. **Own** marks the readout that chose the layer. Each site contributes its ten highest discovery leave-one-domain-out d coordinates, oriented within training folds and finally on all discovery rows. Counts refer to rank × layer × readout entries, which can reuse neurons.

Of 280 entries, 18 exceed their site's 95th percentile of all discovery-oriented sealed coordinate d values. Sixteen also pass sealed sign flips and 14 of those clear the rank-matched discovery reselection test on d. Requiring the raw Δ reselection test as well and 4/4 positive domains leaves **five**, four at the readout's own peak (4/140). Only **Q7 layer 5 turn, coordinate +4688**, also clears names (.8125, 8/1001). Its plots and terms score .3984 and .3519. None clears plots or terms alongside stories. The survivor table gives every index and sign. The null repeats discovery ranking and orientation after scrambling interaction signs, comparing each rank with the same rank over 1,000 draws. It keeps the layer fixed. Anchor hits require AUROC > .5 and reselection p ≤ .05.

**Subspace capture is mixed.** Uncentered SVD fits three bases to discovery contrasts. Each projects the same sealed interaction vectors. The operative controls are `ally_basis` and `intent_basis`. Equal discovery energy k/24 is only a reference. At k = 1, 2, 4 and 8, interaction capture beats both MLP controls at 15, 16, 14 and 17 of 28 sites (7, 7, 7 and 9 of 14 own peaks). At k = 8 the median fractions across all MLP sites are .0750/.0617/.0491 for interaction/ally/intent. Residual interaction capture beats both at 24/34 sites at k = 8.

At Q7 layer 5 turn, eight MLP axes capture .0555 versus .0401 and .0140. Q14 Base layer 40 last token reaches .9610, but the controls capture .9681 and .9607. Large shared energy offers little evidence of specificity there. Neither localization test shows causal use, a unique neuron or a fixed intrinsic rank.

## 5 · Provenance, missing data and uncertainty

The [scan and scoring code](../../scripts/archetype_hunt/) ran from `fa15b21e0b0cd75c438c089b0873754ea6250fde` on the M005 battery, SHA-256 `acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3`. The serial NDIF scan cost $0 and 0.00 Colab CU. Packaging used saved data only. Each pass has 264 inputs in 22 batches of 12, seed 42. First-batch equivalence checks on scored passes had minimum cosines above .9997 residual and .9995 MLP. The zero direction gives AUROC .5 and Δ zero. No patching or generation was performed.

The roster gives exact client HF revisions and recorded deployment levels. Server model keys have null revisions. Server weights cannot be pinned independently. The client used Python 3.12.8, NNsight 0.8.4, Transformers 5.27.0, Torch 2.15.0+cpu and NumPy 2.5.5. Llama 3.3 70B required deployment configuration and the listed Llama 3.1 8B Instruct tokenizer revision. IDs and offsets matched the server on all 264 inputs, but no residual batch completed. Timeout metadata before Pass 1 completion comes from shard manifests.

**Attempt accounting.** Each invocation had a 900-second model deadline including setup, internal retries and scoring. R/M counts are validated residual and MLP batches, cumulative after reuse. Seven models completed both passes on the first attempt. Five timed out. The retry list contains five IDs, but the preserved retry log records only three final outcomes.

- Q72 reused 15 residual batches and finished 22, then timed out with 3/22 MLP batches. L70 stayed at 0/22 residual and G31 advanced from 2 to 12/22. All three retries timed out.
- L8I finished residuals and timed out at 10/22 MLP. G9B timed out at 6/22 residual. Both are listed after G31 with no second outcome in the log, updated manifest or additional batches. The retry log ends after G31. We cannot establish that either exhausted its retry. The files retain the first timeouts and mark `listed_no_result`. No additional runs were made.
- Only complete passes contribute. The overall run status is therefore timeout on two usable residual models. Interrupted passes provide no negative score. Only one model above 14B has sealed results.

**Multiplicity and scope.** The 108 residual tests, repeated anchor comparisons, subgroup slices, ranks and 280 coordinate entries share data. All tests are one-sided, pointwise and unadjusted. Each p is (1 + draws at least as large as observed)/1001. Even the smallest residual flip p, 15/1001, exceeds .05/108. The sealed flip assumes sign symmetry across quadruplets. Discovery refits preserve main effects and scramble interaction signs only, so component fits are invariant (p = 1). Neither refits nor reselection repeat the depth search. Isotropic directions need not match fitted directions in anisotropic representations. Within-quadruplet permutations are additional diagnostics in the JSONs. Public scores support arithmetic checks, while regenerating directions, randomized projections and SVDs requires the excluded activation caches.

## Evidence tables

- **Span** uses `turn_mean` over the turn sentence (whole anchor for L1/L2, excluding position zero) or `last_token` at the end of the text. **Fit** uses int = `pure_interaction` (X or `w_int`), pool = `pooled_betrayer` (P or `w_pool`), int-R and pool-R = their `_ridge` versions (α = 1), ally = `v_ally` (A) and intent = `v_intent` (I). Geometry always compares mean directions at the indicated layer. Sealed cosines are descriptive only.
- **AUC** ranks B against the other three cells. Δ is raw mean `delta_int`, d is Δ divided by the sample SD of paired contrasts, +/4 counts positive domain means. R² add and ΔR² are `r2_add` and `delta_r2_int`. L0 gives the same fit at the embedding floor. Small nonzero values use scientific notation. Full precision is in the linked JSONs.
- **Divide every p numerator by 1001.** Flip is `sign_flip`, Refit is `sign_scrambled_discovery_refit` for Δ and d. Anchor cells show rounded AUROC, exact fraction and random-direction p numerator in parentheses. Ranks run from 1 (highest) to 24 with midranks for ties. Pair differences subtract before rounding. MLP survivor parentheses use reselection instead of isotropic directions.

<!-- evidence -->
### Deployment and HF metadata

| ID | Repository | Level | Run | MLP | First R/M | Retry | Final R/M | HF revision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q72 | Qwen/Qwen2.5-72B-Instruct | HOT | timeout | timeout | 15/0 | timeout | 22/3 | 495f39366efef23836d0cfae4fbe635880d2be31 |
| L70 | meta-llama/Llama-3.3-70B-Instruct | HOT | timeout | — | 0/0 | timeout | 0/0 | 6f6073b423013f6a7d4d9f39144961bfbfbc386b |
| G31 | google/gemma-4-31B-it | HOT | timeout | — | 2/0 | timeout | 12/0 | 842da3794eaa0b77d5f08bae87a17459d91ff475 |
| L8B | meta-llama/Llama-3.1-8B | HOT | complete | complete | 22/22 | — | 22/22 | d04e592bb4f6aa9cfee91e2e20afa771667e1d4b |
| L8I | meta-llama/Llama-3.1-8B-Instruct | HOT | timeout | timeout | 22/10 | listed_no_result | 22/10 | 0e9e39f249a16976918f6564b8830bc894c89659 |
| G9B | google/gemma-2-9b | WARM | timeout | — | 6/0 | listed_no_result | 6/0 | 33c193028431c2fde6c6e51f29e6f17b60cbfac6 |
| G9I | google/gemma-2-9b-it | HOT | complete | complete | 22/22 | — | 22/22 | 11c9b309abf73637e4b6f9a3fa1e92e615547819 |
| Q14B | Qwen/Qwen3-14B-Base | WARM | complete | complete | 22/22 | — | 22/22 | 0b0bd3732e2c374d483664439ea334928b65f304 |
| Q14I | Qwen/Qwen3-14B | WARM | complete | complete | 22/22 | — | 22/22 | 40c069824f4251a91eefaf281ebe4c544efd3e18 |
| Q7 | Qwen/Qwen2.5-7B-Instruct | HOT | complete | complete | 22/22 | — | 22/22 | a09a35458c702b33eeacc393d103063234e8bc28 |
| Q1.5 | Qwen/Qwen2.5-1.5B-Instruct | HOT | complete | complete | 22/22 | — | 22/22 | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| Q0.5 | Qwen/Qwen2.5-0.5B-Instruct | HOT | complete | complete | 22/22 | — | 22/22 | 7ae557604adf67be50417f59c2c2f167def9a775 |

### Sealed story scores

| ID | Span | Fit | Layer | AUC | Δ | d | R² add | ΔR² | +/4 | Flip | Refit Δ | Refit d | L0 AUC | L0 Δ | L0 d | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q72 | turn | int | 53 | 0.5434 | 0.0095 | 0.0071 | 0.0621 | 1.022e-05 | 2/4 | 490 | 492 | 499 | 0.4792 | 0.0000 | 0.0000 | – |
| Q72 | turn | pool | 33 | 0.7772 | 0.0040 | 0.0065 | 0.7934 | 6.962e-07 | 2/4 | 502 | 831 | 839 | 0.6343 | 0.0000 | 0.0000 | – |
| Q72 | turn | int-R | 53 | 0.5023 | -0.0183 | -0.0404 | 0.0031 | 0.0002 | 2/4 | 600 | 571 | 569 | 0.4803 | 0.0000 | 0.0000 | – |
| Q72 | turn | pool-R | 13 | 0.6128 | -0.0084 | -0.2912 | 0.6146 | 0.0010 | 0/4 | 932 | 451 | 388 | 0.6343 | 0.0000 | 0.0000 | – |
| Q72 | turn | ally | 67 | 0.4630 | -1.6042 | -0.2047 | 0.0403 | 0.0036 | 0/4 | 819 | 1001 | 1001 | 0.4792 | 0.0000 | 0.0000 | – |
| Q72 | turn | intent | 20 | 0.7859 | -0.0031 | -0.0206 | 0.7416 | 3.866e-06 | 1/4 | 558 | 1001 | 1001 | 0.6343 | 0.0000 | 0.0000 | – |
| Q72 | last | int | 53 | 0.5139 | 0.1550 | 0.1413 | 0.0174 | 0.0024 | 3/4 | 247 | 183 | 219 | 0.5000 | 0.0000 | 0.0000 | – |
| Q72 | last | pool | 53 | 0.6181 | -0.0444 | -0.0407 | 0.4995 | 4.160e-05 | 1/4 | 590 | 160 | 166 | 0.5000 | 0.0000 | 0.0000 | – |
| Q72 | last | int-R | 13 | 0.4907 | -0.0048 | -0.2497 | 0.0495 | 0.0025 | 2/4 | 886 | 854 | 907 | 0.5000 | 0.0000 | 0.0000 | – |
| Q72 | last | pool-R | 53 | 0.5602 | 0.1587 | 0.2217 | 0.2968 | 0.0043 | 3/4 | 153 | 48 | 63 | 0.5000 | 0.0000 | 0.0000 | – |
| Q72 | last | ally | 80 | 0.4884 | -12.5807 | -0.3659 | 0.0109 | 0.0237 | 1/4 | 953 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q72 | last | intent | 33 | 0.5828 | 0.0452 | 0.0603 | 0.6735 | 0.0001 | 2/4 | 368 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| L8B | turn | int | 24 | 0.6667 | 0.0315 | 0.1274 | 0.5776 | 0.0014 | 3/4 | 275 | 92 | 196 | 0.4919 | 0.0000 | 0.0000 | – |
| L8B | turn | pool | 19 | 0.8090 | 0.0193 | 0.1048 | 0.7924 | 0.0003 | 3/4 | 292 | 777 | 867 | 0.6337 | -8.874e-09 | -0.2017 | – |
| L8B | turn | int-R | 24 | 0.5150 | -0.0020 | -0.0207 | 0.0725 | 4.506e-05 | 2/4 | 517 | 571 | 570 | 0.4936 | 2.086e-11 | 0.2092 | – |
| L8B | turn | pool-R | 11 | 0.7581 | 0.0015 | 0.0347 | 0.7872 | 3.300e-05 | 2/4 | 438 | 446 | 497 | 0.6360 | -8.909e-09 | -0.2017 | – |
| L8B | turn | ally | 13 | 0.5862 | 0.0024 | 0.0765 | 0.1352 | 0.0002 | 2/4 | 351 | 1001 | 1001 | 0.4919 | 0.0000 | 0.0000 | – |
| L8B | turn | intent | 32 | 0.7095 | 0.2519 | 0.2272 | 0.7492 | 0.0019 | 3/4 | 131 | 1001 | 1001 | 0.6337 | -8.874e-09 | -0.2017 | – |
| L8B | last | int | 8 | 0.5278 | 0.0047 | 0.2536 | 0.0417 | 0.0023 | 4/4 | 103 | 101 | 110 | 0.5000 | 0.0000 | 0.0000 | – |
| L8B | last | pool | 16 | 0.5995 | -0.0175 | -0.1234 | 0.3286 | 0.0006 | 2/4 | 747 | 344 | 372 | 0.5000 | 0.0000 | 0.0000 | – |
| L8B | last | int-R | 8 | 0.5214 | 0.0040 | 0.3071 | 0.0367 | 0.0026 | 4/4 | 76 | 127 | 108 | 0.5000 | 0.0000 | 0.0000 | – |
| L8B | last | pool-R | 16 | 0.5799 | -0.0108 | -0.1328 | 0.3366 | 0.0009 | 2/4 | 754 | 322 | 387 | 0.5000 | 0.0000 | 0.0000 | – |
| L8B | last | ally | 5 | 0.4850 | -0.0008 | -0.0666 | 0.0155 | 0.0002 | 1/4 | 641 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| L8B | last | intent | 16 | 0.6319 | -0.0249 | -0.1824 | 0.4152 | 0.0011 | 1/4 | 836 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| L8I | turn | int | 24 | 0.6134 | 0.0401 | 0.2050 | 0.4708 | 0.0028 | 3/4 | 161 | 30 | 100 | 0.5139 | 0.0000 | 0.0000 | – |
| L8I | turn | pool | 13 | 0.7992 | 0.0049 | 0.0658 | 0.8385 | 0.0001 | 2/4 | 381 | 276 | 361 | 0.6319 | -2.275e-13 | -0.2041 | – |
| L8I | turn | int-R | 5 | 0.4959 | 0.0018 | 0.1963 | 0.0222 | 0.0012 | 3/4 | 158 | 204 | 199 | 0.5116 | -2.607e-16 | -0.2041 | – |
| L8I | turn | pool-R | 11 | 0.7442 | 0.0026 | 0.0679 | 0.7872 | 0.0001 | 2/4 | 359 | 246 | 327 | 0.6319 | -2.262e-13 | -0.2041 | – |
| L8I | turn | ally | 13 | 0.5804 | 0.0004 | 0.0110 | 0.2261 | 4.744e-06 | 1/4 | 490 | 1001 | 1001 | 0.4861 | 0.0000 | 0.0000 | – |
| L8I | turn | intent | 32 | 0.7049 | 0.2327 | 0.2345 | 0.7615 | 0.0016 | 3/4 | 122 | 1001 | 1001 | 0.6319 | -2.275e-13 | -0.2041 | – |
| L8I | last | int | 5 | 0.4711 | -0.0054 | -0.4403 | 0.0105 | 0.0043 | 0/4 | 981 | 992 | 969 | 0.5000 | 0.0000 | 0.0000 | – |
| L8I | last | pool | 16 | 0.6337 | 0.0066 | 0.0537 | 0.4283 | 0.0001 | 3/4 | 416 | 202 | 211 | 0.5000 | 0.0000 | 0.0000 | – |
| L8I | last | int-R | 5 | 0.4722 | -0.0038 | -0.5925 | 0.0475 | 0.0085 | 0/4 | 998 | 986 | 1000 | 0.5000 | 0.0000 | 0.0000 | – |
| L8I | last | pool-R | 16 | 0.6453 | 0.0061 | 0.0838 | 0.3626 | 0.0004 | 3/4 | 362 | 416 | 416 | 0.5000 | 0.0000 | 0.0000 | – |
| L8I | last | ally | 29 | 0.4792 | -0.0195 | -0.0320 | 0.0187 | 0.0001 | 1/4 | 575 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| L8I | last | intent | 11 | 0.5880 | -0.0003 | -0.0053 | 0.5174 | 6.136e-07 | 2/4 | 499 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| G9I | turn | int | 42 | 0.5255 | 0.9117 | 0.0920 | 0.0881 | 0.0010 | 3/4 | 345 | 37 | 188 | 0.4913 | 0.0000 | 0.0000 | – |
| G9I | turn | pool | 14 | 0.7564 | -0.0995 | -0.0936 | 0.7952 | 0.0001 | 1/4 | 685 | 640 | 534 | 0.5613 | 0.0000 | 0.0000 | – |
| G9I | turn | int-R | 42 | 0.5041 | 0.1869 | 0.0732 | 0.0028 | 0.0005 | 3/4 | 373 | 241 | 292 | 0.4664 | 0.0000 | 0.0000 | – |
| G9I | turn | pool-R | 14 | 0.5365 | -0.0600 | -0.2527 | 0.1442 | 0.0020 | 0/4 | 889 | 640 | 801 | 0.6447 | 0.0000 | 0.0000 | – |
| G9I | turn | ally | 24 | 0.5556 | -0.2812 | -0.2309 | 0.4046 | 0.0014 | 1/4 | 882 | 1001 | 1001 | 0.5087 | 0.0000 | 0.0000 | – |
| G9I | turn | intent | 14 | 0.7517 | -0.0608 | -0.0597 | 0.8003 | 3.656e-05 | 1/4 | 607 | 1001 | 1001 | 0.5613 | 0.0000 | 0.0000 | – |
| G9I | last | int | 35 | 0.5098 | 0.1602 | 0.0262 | 0.0176 | 0.0001 | 2/4 | 461 | 443 | 459 | 0.5000 | 0.0000 | 0.0000 | – |
| G9I | last | pool | 24 | 0.5880 | -0.4291 | -0.1847 | 0.5278 | 0.0009 | 1/4 | 831 | 724 | 653 | 0.5000 | 0.0000 | 0.0000 | – |
| G9I | last | int-R | 32 | 0.4387 | 0.0317 | 0.0166 | 0.1608 | 2.871e-05 | 1/4 | 457 | 463 | 471 | 0.5000 | 0.0000 | 0.0000 | – |
| G9I | last | pool-R | 28 | 0.5341 | 0.1744 | 0.1295 | 0.0334 | 0.0017 | 2/4 | 256 | 337 | 335 | 0.5000 | 0.0000 | 0.0000 | – |
| G9I | last | ally | 18 | 0.4994 | 0.2732 | 0.1929 | 0.0048 | 0.0024 | 3/4 | 209 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| G9I | last | intent | 24 | 0.5868 | -0.5154 | -0.1866 | 0.6056 | 0.0012 | 1/4 | 822 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14B | turn | int | 10 | 0.5336 | 0.0308 | 0.2755 | 0.1631 | 0.0032 | 3/4 | 98 | 107 | 99 | 0.5139 | 0.0000 | 0.0000 | – |
| Q14B | turn | pool | 30 | 0.7650 | 0.1969 | 0.0526 | 0.7668 | 0.0001 | 1/4 | 388 | 865 | 890 | 0.5995 | 1.963e-11 | 0.2041 | – |
| Q14B | turn | int-R | 10 | 0.5041 | 0.0151 | 0.2333 | 0.0002 | 0.0020 | 3/4 | 134 | 181 | 133 | 0.5069 | -3.571e-13 | -0.2041 | – |
| Q14B | turn | pool-R | 23 | 0.6209 | 0.0139 | 0.0306 | 0.2585 | 0.0001 | 3/4 | 433 | 573 | 583 | 0.6065 | 2.385e-11 | 0.2041 | – |
| Q14B | turn | ally | 13 | 0.4832 | -0.0692 | -0.3772 | 0.0088 | 0.0043 | 0/4 | 973 | 1001 | 1001 | 0.5139 | 0.0000 | 0.0000 | – |
| Q14B | turn | intent | 27 | 0.7697 | 0.0547 | 0.0259 | 0.7954 | 1.400e-05 | 2/4 | 439 | 1001 | 1001 | 0.5995 | 1.963e-11 | 0.2041 | – |
| Q14B | last | int | 40 | 0.4711 | 12.9802 | 0.0454 | 0.0453 | 0.0002 | 3/4 | 417 | 54 | 211 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14B | last | pool | 30 | 0.5370 | -1.3383 | -0.2808 | 0.2223 | 0.0041 | 1/4 | 905 | 676 | 601 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14B | last | int-R | 40 | 0.4497 | -0.9344 | -0.1008 | 0.1055 | 0.0013 | 1/4 | 662 | 827 | 797 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14B | last | pool-R | 20 | 0.5295 | -0.1196 | -0.3777 | 0.1043 | 0.0158 | 1/4 | 973 | 824 | 716 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14B | last | ally | 10 | 0.5127 | 0.0324 | 0.2306 | 0.0061 | 0.0056 | 3/4 | 143 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14B | last | intent | 23 | 0.5503 | -0.3155 | -0.3521 | 0.4819 | 0.0033 | 0/4 | 957 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | turn | int | 10 | 0.5382 | 0.0161 | 0.1536 | 0.1461 | 0.0010 | 3/4 | 223 | 221 | 199 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | turn | pool | 30 | 0.8027 | 0.3728 | 0.1201 | 0.8122 | 0.0003 | 2/4 | 289 | 573 | 785 | 0.6007 | -7.767e-10 | -0.2028 | – |
| Q14I | turn | int-R | 27 | 0.5388 | -0.0438 | -0.0610 | 0.1509 | 0.0006 | 1/4 | 616 | 677 | 650 | 0.4890 | -9.412e-09 | -0.2046 | – |
| Q14I | turn | pool-R | 27 | 0.6464 | -0.0271 | -0.0369 | 0.5113 | 0.0001 | 2/4 | 580 | 649 | 621 | 0.6007 | -7.898e-10 | -0.2027 | – |
| Q14I | turn | ally | 23 | 0.4983 | 0.1274 | 0.1866 | 0.0619 | 0.0018 | 3/4 | 171 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | turn | intent | 27 | 0.7969 | 0.0161 | 0.0091 | 0.8385 | 1.126e-06 | 1/4 | 514 | 1001 | 1001 | 0.6007 | -7.767e-10 | -0.2028 | – |
| Q14I | last | int | 3 | 0.4682 | -0.0018 | -0.0344 | 0.1048 | 0.0002 | 3/4 | 556 | 632 | 607 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | last | pool | 37 | 0.5255 | -7.3492 | -0.5561 | 0.1644 | 0.0269 | 0/4 | 998 | 282 | 981 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | last | int-R | 3 | 0.4641 | -0.0002 | -0.0044 | 0.0933 | 3.452e-06 | 3/4 | 482 | 527 | 518 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | last | pool-R | 37 | 0.5006 | -1.6326 | -0.4476 | 0.0688 | 0.0162 | 1/4 | 987 | 936 | 951 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | last | ally | 7 | 0.5208 | 0.0414 | 0.2353 | 0.0825 | 0.0058 | 2/4 | 128 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q14I | last | intent | 23 | 0.5521 | -0.0380 | -0.0412 | 0.5354 | 0.0001 | 1/4 | 590 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | turn | int | 5 | 0.5069 | -0.0060 | -0.1030 | 0.0116 | 0.0004 | 1/4 | 704 | 707 | 709 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | turn | pool | 16 | 0.7963 | -0.0077 | -0.0165 | 0.8132 | 3.393e-06 | 1/4 | 527 | 372 | 364 | 0.6574 | 0.0000 | 0.0000 | – |
| Q7 | turn | int-R | 2 | 0.5081 | 0.0010 | 0.0377 | 0.0319 | 0.0001 | 2/4 | 436 | 455 | 463 | 0.5012 | 0.0000 | 0.0000 | – |
| Q7 | turn | pool-R | 16 | 0.6233 | 0.0209 | 0.0993 | 0.3837 | 0.0007 | 2/4 | 327 | 294 | 345 | 0.6586 | 0.0000 | 0.0000 | – |
| Q7 | turn | ally | 12 | 0.4792 | -0.0447 | -0.3721 | 0.0098 | 0.0043 | 0/4 | 952 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | turn | intent | 28 | 0.6904 | 0.7709 | 0.1723 | 0.7087 | 0.0006 | 3/4 | 227 | 1001 | 1001 | 0.6574 | 0.0000 | 0.0000 | – |
| Q7 | last | int | 21 | 0.4965 | 0.1298 | 0.0793 | 0.0681 | 0.0004 | 2/4 | 344 | 203 | 332 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | last | pool | 16 | 0.5608 | 0.0169 | 0.0374 | 0.4101 | 0.0001 | 2/4 | 471 | 237 | 222 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | last | int-R | 9 | 0.4780 | 0.0032 | 0.0492 | 0.0348 | 0.0001 | 3/4 | 430 | 435 | 414 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | last | pool-R | 19 | 0.5422 | -0.0038 | -0.0101 | 0.1813 | 1.748e-05 | 2/4 | 501 | 527 | 523 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | last | ally | 19 | 0.5046 | 0.0173 | 0.0323 | 0.0627 | 0.0001 | 2/4 | 437 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q7 | last | intent | 12 | 0.5324 | -0.0510 | -0.2032 | 0.2545 | 0.0022 | 1/4 | 840 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q1.5 | turn | int | 9 | 0.5399 | 0.0484 | 0.3178 | 0.0379 | 0.0068 | 3/4 | 71 | 17 | 49 | 0.4821 | 0.0000 | 0.0000 | – |
| Q1.5 | turn | pool | 14 | 0.7344 | -0.0078 | -0.0298 | 0.7738 | 8.422e-06 | 2/4 | 568 | 215 | 215 | 0.6354 | 0.0000 | 0.0000 | – |
| Q1.5 | turn | int-R | 9 | 0.4861 | 0.0277 | 0.4640 | 0.1181 | 0.0051 | 3/4 | 15 | 29 | 13 | 0.4792 | 0.0000 | 0.0000 | – |
| Q1.5 | turn | pool-R | 2 | 0.5689 | -0.0070 | -0.3358 | 0.2585 | 0.0005 | 1/4 | 960 | 662 | 718 | 0.6400 | 0.0000 | 0.0000 | – |
| Q1.5 | turn | ally | 28 | 0.4867 | -0.0145 | -0.0062 | 0.2304 | 3.733e-06 | 2/4 | 494 | 1001 | 1001 | 0.4821 | 0.0000 | 0.0000 | – |
| Q1.5 | turn | intent | 12 | 0.7425 | 0.0030 | 0.0143 | 0.7680 | 1.429e-06 | 1/4 | 485 | 1001 | 1001 | 0.6354 | 0.0000 | 0.0000 | – |
| Q1.5 | last | int | 16 | 0.4913 | -0.0022 | -0.0089 | 0.0577 | 9.447e-06 | 2/4 | 548 | 544 | 542 | 0.5000 | 0.0000 | 0.0000 | – |
| Q1.5 | last | pool | 26 | 0.5017 | -0.3041 | -0.1211 | 0.1284 | 0.0016 | 1/4 | 694 | 594 | 423 | 0.5000 | 0.0000 | 0.0000 | – |
| Q1.5 | last | int-R | 16 | 0.5017 | -0.0155 | -0.1080 | 0.0164 | 0.0011 | 1/4 | 710 | 738 | 744 | 0.5000 | 0.0000 | 0.0000 | – |
| Q1.5 | last | pool-R | 12 | 0.5446 | 0.0312 | 0.3993 | 0.3781 | 0.0068 | 4/4 | 37 | 198 | 34 | 0.5000 | 0.0000 | 0.0000 | – |
| Q1.5 | last | ally | 12 | 0.5353 | 0.0569 | 0.3597 | 0.0660 | 0.0064 | 3/4 | 45 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q1.5 | last | intent | 19 | 0.5017 | -0.1216 | -0.2084 | 0.2930 | 0.0052 | 1/4 | 838 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | turn | int | 4 | 0.4566 | -0.0001 | -0.0030 | 0.0618 | 2.228e-07 | 2/4 | 530 | 502 | 499 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | turn | pool | 24 | 0.6279 | 0.0398 | 0.0651 | 0.4895 | 0.0001 | 3/4 | 344 | 159 | 176 | 0.6273 | 0.0000 | 0.0000 | – |
| Q0.5 | turn | int-R | 4 | 0.4618 | 0.0002 | 0.0156 | 0.0641 | 5.654e-06 | 2/4 | 489 | 480 | 489 | 0.5185 | 0.0000 | 0.0000 | – |
| Q0.5 | turn | pool-R | 14 | 0.6678 | -0.0069 | -0.1273 | 0.5553 | 0.0003 | 1/4 | 723 | 270 | 216 | 0.6273 | 0.0000 | 0.0000 | – |
| Q0.5 | turn | ally | 24 | 0.5093 | -0.0630 | -0.1543 | 0.0245 | 0.0013 | 2/4 | 751 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | turn | intent | 24 | 0.6377 | 0.0513 | 0.0828 | 0.5030 | 0.0002 | 3/4 | 357 | 1001 | 1001 | 0.6273 | 0.0000 | 0.0000 | – |
| Q0.5 | last | int | 2 | 0.4850 | 0.0005 | 0.0290 | 0.0137 | 0.0001 | 2/4 | 466 | 423 | 452 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | last | pool | 4 | 0.5451 | 0.0029 | 0.2537 | 0.1564 | 0.0017 | 3/4 | 128 | 254 | 258 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | last | int-R | 10 | 0.4797 | -0.0015 | -0.0528 | 0.0656 | 0.0002 | 2/4 | 599 | 631 | 630 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | last | pool-R | 4 | 0.5376 | 0.0026 | 0.2413 | 0.1474 | 0.0018 | 3/4 | 112 | 280 | 234 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | last | ally | 2 | 0.5179 | -0.0002 | -0.0118 | 0.0295 | 8.638e-06 | 2/4 | 507 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |
| Q0.5 | last | intent | 2 | 0.5312 | 0.0031 | 0.2113 | 0.1658 | 0.0015 | 3/4 | 166 | 1001 | 1001 | 0.5000 | 0.0000 | 0.0000 | – |

### Component cosines at each peak

| ID | Span | Fit | Layer | Discovery A·I / P·A / P·I / P·X | Sealed A·I / P·A / P·I / P·X |
| --- | --- | --- | --- | --- | --- |
| Q72 | turn | int | 53 | -0.0185 / 0.3130 / 0.9240 / 0.1855 | 0.0091 / 0.3946 / 0.9077 / 0.1420 |
| Q72 | turn | pool | 33 | 0.0433 / 0.3355 / 0.9453 / 0.1944 | -0.0070 / 0.3952 / 0.9056 / 0.0704 |
| Q72 | turn | int-R | 53 | -0.0185 / 0.3130 / 0.9240 / 0.1855 | 0.0091 / 0.3946 / 0.9077 / 0.1420 |
| Q72 | turn | pool-R | 13 | 0.0454 / 0.2784 / 0.9655 / 0.1800 | 0.0559 / 0.2798 / 0.9680 / 0.1345 |
| Q72 | turn | ally | 67 | 0.1535 / 0.5122 / 0.9088 / 0.0786 | 0.0143 / 0.3975 / 0.9068 / 0.2815 |
| Q72 | turn | intent | 20 | 0.0362 / 0.3115 / 0.9487 / 0.1985 | 0.0430 / 0.3541 / 0.9388 / 0.1060 |
| Q72 | last | int | 53 | 0.0988 / 0.6086 / 0.7980 / 0.4749 | -0.0012 / 0.5819 / 0.7553 / 0.2511 |
| Q72 | last | pool | 53 | 0.0988 / 0.6086 / 0.7980 / 0.4749 | -0.0012 / 0.5819 / 0.7553 / 0.2511 |
| Q72 | last | int-R | 13 | -0.0255 / 0.4172 / 0.8577 / 0.1842 | 0.0180 / 0.4529 / 0.8645 / 0.3269 |
| Q72 | last | pool-R | 53 | 0.0988 / 0.6086 / 0.7980 / 0.4749 | -0.0012 / 0.5819 / 0.7553 / 0.2511 |
| Q72 | last | ally | 80 | 0.0160 / 0.5581 / 0.7634 / 0.3092 | 0.0639 / 0.6370 / 0.7160 / 0.2073 |
| Q72 | last | intent | 33 | -0.0188 / 0.4223 / 0.8661 / 0.3190 | 0.0484 / 0.5005 / 0.8581 / 0.1932 |
| L8B | turn | int | 24 | -0.0308 / 0.2144 / 0.9614 / 0.4323 | 0.1492 / 0.4813 / 0.9300 / 0.2236 |
| L8B | turn | pool | 19 | 0.0098 / 0.2676 / 0.9578 / 0.4089 | 0.1540 / 0.5051 / 0.9211 / 0.1949 |
| L8B | turn | int-R | 24 | -0.0308 / 0.2144 / 0.9614 / 0.4323 | 0.1492 / 0.4813 / 0.9300 / 0.2236 |
| L8B | turn | pool-R | 11 | 0.0479 / 0.3380 / 0.9456 / 0.2131 | 0.0949 / 0.4049 / 0.9392 / 0.1339 |
| L8B | turn | ally | 13 | 0.0173 / 0.3108 / 0.9448 / 0.2094 | 0.0612 / 0.4585 / 0.9053 / 0.1018 |
| L8B | turn | intent | 32 | -0.0286 / 0.1954 / 0.9679 / 0.5634 | 0.0776 / 0.4311 / 0.9243 / 0.2762 |
| L8B | last | int | 8 | 0.1249 / 0.5411 / 0.8681 / 0.1729 | 0.0355 / 0.5465 / 0.8307 / 0.2829 |
| L8B | last | pool | 16 | 0.1304 / 0.6062 / 0.8359 / 0.3778 | 0.0930 / 0.5395 / 0.8562 / 0.2421 |
| L8B | last | int-R | 8 | 0.1249 / 0.5411 / 0.8681 / 0.1729 | 0.0355 / 0.5465 / 0.8307 / 0.2829 |
| L8B | last | pool-R | 16 | 0.1304 / 0.6062 / 0.8359 / 0.3778 | 0.0930 / 0.5395 / 0.8562 / 0.2421 |
| L8B | last | ally | 5 | 0.0514 / 0.4031 / 0.9136 / -0.0324 | -0.0386 / 0.3256 / 0.9141 / 0.1764 |
| L8B | last | intent | 16 | 0.1304 / 0.6062 / 0.8359 / 0.3778 | 0.0930 / 0.5395 / 0.8562 / 0.2421 |
| L8I | turn | int | 24 | -0.0021 / 0.2533 / 0.9582 / 0.3634 | 0.1234 / 0.4628 / 0.9284 / 0.2456 |
| L8I | turn | pool | 13 | -0.0371 / 0.2786 / 0.9385 / 0.1871 | 0.0610 / 0.4647 / 0.9019 / 0.1350 |
| L8I | turn | int-R | 5 | 0.0302 / 0.2628 / 0.9652 / 0.1646 | 0.0502 / 0.2917 / 0.9637 / 0.1052 |
| L8I | turn | pool-R | 11 | 0.0326 / 0.3382 / 0.9403 / 0.2373 | 0.0795 / 0.3973 / 0.9354 / 0.1834 |
| L8I | turn | ally | 13 | -0.0371 / 0.2786 / 0.9385 / 0.1871 | 0.0610 / 0.4647 / 0.9019 / 0.1350 |
| L8I | turn | intent | 32 | 0.0286 / 0.2547 / 0.9669 / 0.4764 | 0.0370 / 0.4056 / 0.9198 / 0.2665 |
| L8I | last | int | 5 | -0.1559 / 0.2086 / 0.9113 / 0.1132 | 0.0129 / 0.3920 / 0.9051 / 0.1832 |
| L8I | last | pool | 16 | -0.0294 / 0.4902 / 0.8155 / 0.3856 | 0.0477 / 0.5523 / 0.8212 / 0.2882 |
| L8I | last | int-R | 5 | -0.1559 / 0.2086 / 0.9113 / 0.1132 | 0.0129 / 0.3920 / 0.9051 / 0.1832 |
| L8I | last | pool-R | 16 | -0.0294 / 0.4902 / 0.8155 / 0.3856 | 0.0477 / 0.5523 / 0.8212 / 0.2882 |
| L8I | last | ally | 29 | -0.0206 / 0.5435 / 0.7980 / 0.4047 | 0.0605 / 0.5596 / 0.8218 / 0.3115 |
| L8I | last | intent | 11 | 0.0879 / 0.5073 / 0.8624 / 0.3536 | 0.0794 / 0.5041 / 0.8678 / 0.2386 |
| G9I | turn | int | 42 | -0.0109 / 0.2657 / 0.9490 / 0.2913 | -0.0048 / 0.3583 / 0.9224 / 0.1530 |
| G9I | turn | pool | 14 | 0.0512 / 0.2675 / 0.9696 / 0.1835 | 0.0218 / 0.2826 / 0.9591 / 0.0416 |
| G9I | turn | int-R | 42 | -0.0109 / 0.2657 / 0.9490 / 0.2913 | -0.0048 / 0.3583 / 0.9224 / 0.1530 |
| G9I | turn | pool-R | 14 | 0.0512 / 0.2675 / 0.9696 / 0.1835 | 0.0218 / 0.2826 / 0.9591 / 0.0416 |
| G9I | turn | ally | 24 | -0.0664 / 0.2328 / 0.9450 / 0.0874 | -0.0207 / 0.3675 / 0.9124 / 0.0471 |
| G9I | turn | intent | 14 | 0.0512 / 0.2675 / 0.9696 / 0.1835 | 0.0218 / 0.2826 / 0.9591 / 0.0416 |
| G9I | last | int | 35 | 0.0200 / 0.5659 / 0.7883 / 0.4682 | 0.1087 / 0.6092 / 0.8064 / 0.2818 |
| G9I | last | pool | 24 | -0.0352 / 0.4459 / 0.8478 / 0.3841 | 0.0247 / 0.5537 / 0.8128 / 0.1572 |
| G9I | last | int-R | 32 | -0.0132 / 0.5196 / 0.8060 / 0.4842 | 0.0600 / 0.5701 / 0.8095 / 0.2382 |
| G9I | last | pool-R | 28 | 0.0121 / 0.4804 / 0.8476 / 0.4237 | 0.0199 / 0.5489 / 0.8061 / 0.2268 |
| G9I | last | ally | 18 | 0.0190 / 0.4087 / 0.8978 / 0.4053 | -0.0520 / 0.4179 / 0.8591 / -0.0266 |
| G9I | last | intent | 24 | -0.0352 / 0.4459 / 0.8478 / 0.3841 | 0.0247 / 0.5537 / 0.8128 / 0.1572 |
| Q14B | turn | int | 10 | 0.0507 / 0.2271 / 0.9794 / 0.1664 | 0.0392 / 0.2238 / 0.9787 / 0.1272 |
| Q14B | turn | pool | 30 | -0.0104 / 0.2687 / 0.9503 / 0.3426 | 0.0643 / 0.3888 / 0.9322 / 0.1574 |
| Q14B | turn | int-R | 10 | 0.0507 / 0.2271 / 0.9794 / 0.1664 | 0.0392 / 0.2238 / 0.9787 / 0.1272 |
| Q14B | turn | pool-R | 23 | -0.0382 / 0.2757 / 0.9384 / 0.2219 | 0.1090 / 0.4518 / 0.9256 / 0.1410 |
| Q14B | turn | ally | 13 | 0.0084 / 0.2272 / 0.9697 / 0.1890 | 0.1349 / 0.3479 / 0.9713 / 0.1451 |
| Q14B | turn | intent | 27 | -0.0220 / 0.2735 / 0.9442 / 0.2971 | 0.1088 / 0.4524 / 0.9227 / 0.1123 |
| Q14B | last | int | 40 | 0.2304 / 0.5354 / 0.5700 / 0.6712 | 0.1552 / 0.8474 / 0.6396 / -0.2705 |
| Q14B | last | pool | 30 | 0.1194 / 0.5747 / 0.8340 / 0.2884 | 0.0627 / 0.6493 / 0.7447 / 0.2911 |
| Q14B | last | int-R | 40 | 0.2304 / 0.5354 / 0.5700 / 0.6712 | 0.1552 / 0.8474 / 0.6396 / -0.2705 |
| Q14B | last | pool-R | 20 | -0.0915 / 0.4289 / 0.8225 / 0.2212 | -0.1628 / 0.4219 / 0.7856 / 0.2259 |
| Q14B | last | ally | 10 | -0.2222 / 0.2308 / 0.8707 / 0.1034 | 0.0389 / 0.4910 / 0.8473 / 0.2354 |
| Q14B | last | intent | 23 | -0.0476 / 0.4521 / 0.8304 / 0.2767 | -0.0628 / 0.5498 / 0.7547 / 0.3814 |
| Q14I | turn | int | 10 | 0.0338 / 0.2219 / 0.9768 / 0.1741 | 0.0474 / 0.2422 / 0.9761 / 0.1507 |
| Q14I | turn | pool | 30 | -0.0238 / 0.2643 / 0.9473 / 0.2539 | 0.0708 / 0.3878 / 0.9373 / 0.1737 |
| Q14I | turn | int-R | 27 | 0.0006 / 0.2988 / 0.9431 / 0.2337 | 0.0664 / 0.4077 / 0.9282 / 0.1372 |
| Q14I | turn | pool-R | 27 | 0.0006 / 0.2988 / 0.9431 / 0.2337 | 0.0664 / 0.4077 / 0.9282 / 0.1372 |
| Q14I | turn | ally | 23 | -0.0407 / 0.2895 / 0.9313 / 0.1821 | 0.0487 / 0.4016 / 0.9241 / 0.1882 |
| Q14I | turn | intent | 27 | 0.0006 / 0.2988 / 0.9431 / 0.2337 | 0.0664 / 0.4077 / 0.9282 / 0.1372 |
| Q14I | last | int | 3 | -0.0966 / 0.4861 / 0.7862 / 0.2582 | 0.0415 / 0.6597 / 0.7351 / 0.2868 |
| Q14I | last | pool | 37 | 0.1483 / 0.6048 / 0.8305 / 0.2200 | 0.1739 / 0.6440 / 0.7776 / 0.1971 |
| Q14I | last | int-R | 3 | -0.0966 / 0.4861 / 0.7862 / 0.2582 | 0.0415 / 0.6597 / 0.7351 / 0.2868 |
| Q14I | last | pool-R | 37 | 0.1483 / 0.6048 / 0.8305 / 0.2200 | 0.1739 / 0.6440 / 0.7776 / 0.1971 |
| Q14I | last | ally | 7 | -0.2598 / 0.2231 / 0.8542 / -0.0068 | -0.1674 / 0.3537 / 0.8376 / 0.3201 |
| Q14I | last | intent | 23 | -0.0267 / 0.5038 / 0.8060 / 0.4127 | -0.0377 / 0.5456 / 0.7726 / 0.3399 |
| Q7 | turn | int | 5 | -0.0015 / 0.2004 / 0.9732 / 0.1343 | 0.0192 / 0.2168 / 0.9756 / 0.1519 |
| Q7 | turn | pool | 16 | -0.0038 / 0.2865 / 0.9465 / 0.2336 | 0.0945 / 0.4092 / 0.9370 / 0.0218 |
| Q7 | turn | int-R | 2 | 0.0217 / 0.2034 / 0.9772 / 0.1154 | -0.0720 / 0.1492 / 0.9701 / 0.1092 |
| Q7 | turn | pool-R | 16 | -0.0038 / 0.2865 / 0.9465 / 0.2336 | 0.0945 / 0.4092 / 0.9370 / 0.0218 |
| Q7 | turn | ally | 12 | -0.0616 / 0.1972 / 0.9574 / 0.2276 | 0.1082 / 0.3586 / 0.9594 / 0.0962 |
| Q7 | turn | intent | 28 | -0.0027 / 0.2671 / 0.9528 / 0.3464 | 0.0820 / 0.4189 / 0.9245 / 0.1801 |
| Q7 | last | int | 21 | -0.0924 / 0.5798 / 0.6620 / 0.3508 | -0.0500 / 0.5603 / 0.7534 / 0.2689 |
| Q7 | last | pool | 16 | -0.0283 / 0.5463 / 0.7753 / 0.2809 | -0.0127 / 0.5561 / 0.7825 / 0.2638 |
| Q7 | last | int-R | 9 | -0.0188 / 0.4713 / 0.8497 / 0.0573 | 0.0221 / 0.5199 / 0.8384 / 0.2101 |
| Q7 | last | pool-R | 19 | -0.0447 / 0.5544 / 0.7341 / 0.3111 | 0.0208 / 0.5930 / 0.7684 / 0.2179 |
| Q7 | last | ally | 19 | -0.0447 / 0.5544 / 0.7341 / 0.3111 | 0.0208 / 0.5930 / 0.7684 / 0.2179 |
| Q7 | last | intent | 12 | 0.0143 / 0.5462 / 0.8135 / 0.1500 | -0.0037 / 0.5245 / 0.8144 / 0.2282 |
| Q1.5 | turn | int | 9 | -0.0250 / 0.1543 / 0.9779 / 0.2001 | 0.0115 / 0.2033 / 0.9777 / 0.0847 |
| Q1.5 | turn | pool | 14 | 0.0223 / 0.2581 / 0.9633 / 0.1276 | 0.0948 / 0.3364 / 0.9621 / 0.0165 |
| Q1.5 | turn | int-R | 9 | -0.0250 / 0.1543 / 0.9779 / 0.2001 | 0.0115 / 0.2033 / 0.9777 / 0.0847 |
| Q1.5 | turn | pool-R | 2 | -0.0368 / 0.0966 / 0.9889 / 0.0784 | -0.0276 / 0.1043 / 0.9888 / 0.0700 |
| Q1.5 | turn | ally | 28 | -0.0596 / 0.2776 / 0.9324 / 0.1993 | -0.1069 / 0.3125 / 0.8994 / 0.1352 |
| Q1.5 | turn | intent | 12 | -0.0114 / 0.2049 / 0.9691 / 0.1628 | 0.1266 / 0.3351 / 0.9718 / 0.1183 |
| Q1.5 | last | int | 16 | 0.1616 / 0.6034 / 0.8431 / 0.0218 | -0.0708 / 0.5631 / 0.7452 / 0.3510 |
| Q1.5 | last | pool | 26 | 0.2151 / 0.6343 / 0.8650 / 0.3232 | -0.1137 / 0.6277 / 0.6498 / 0.1134 |
| Q1.5 | last | int-R | 16 | 0.1616 / 0.6034 / 0.8431 / 0.0218 | -0.0708 / 0.5631 / 0.7452 / 0.3510 |
| Q1.5 | last | pool-R | 12 | 0.1325 / 0.5889 / 0.8543 / 0.2134 | -0.1272 / 0.4502 / 0.7849 / 0.2783 |
| Q1.5 | last | ally | 12 | 0.1325 / 0.5889 / 0.8543 / 0.2134 | -0.1272 / 0.4502 / 0.7849 / 0.2783 |
| Q1.5 | last | intent | 19 | 0.2013 / 0.6437 / 0.8390 / 0.1218 | -0.0712 / 0.6016 / 0.7073 / 0.3518 |
| Q0.5 | turn | int | 4 | 0.0446 / 0.1681 / 0.9898 / 0.1369 | 0.0312 / 0.1550 / 0.9905 / 0.1474 |
| Q0.5 | turn | pool | 24 | 0.0510 / 0.3254 / 0.9524 / 0.4522 | 0.0011 / 0.3464 / 0.9247 / 0.1553 |
| Q0.5 | turn | int-R | 4 | 0.0446 / 0.1681 / 0.9898 / 0.1369 | 0.0312 / 0.1550 / 0.9905 / 0.1474 |
| Q0.5 | turn | pool-R | 14 | 0.1121 / 0.3883 / 0.9498 / 0.2253 | 0.0994 / 0.3811 / 0.9492 / -0.0150 |
| Q0.5 | turn | ally | 24 | 0.0510 / 0.3254 / 0.9524 / 0.4522 | 0.0011 / 0.3464 / 0.9247 / 0.1553 |
| Q0.5 | turn | intent | 24 | 0.0510 / 0.3254 / 0.9524 / 0.4522 | 0.0011 / 0.3464 / 0.9247 / 0.1553 |
| Q0.5 | last | int | 2 | 0.1998 / 0.4511 / 0.9374 / -0.0314 | 0.0741 / 0.5127 / 0.8618 / 0.3182 |
| Q0.5 | last | pool | 4 | 0.0414 / 0.4312 / 0.8932 / 0.3608 | 0.0765 / 0.6276 / 0.7649 / 0.2703 |
| Q0.5 | last | int-R | 10 | 0.1276 / 0.5138 / 0.8845 / 0.1728 | 0.0274 / 0.4569 / 0.8789 / 0.4198 |
| Q0.5 | last | pool-R | 4 | 0.0414 / 0.4312 / 0.8932 / 0.3608 | 0.0765 / 0.6276 / 0.7649 / 0.2703 |
| Q0.5 | last | ally | 2 | 0.1998 / 0.4511 / 0.9374 / -0.0314 | 0.0741 / 0.5127 / 0.8618 / 0.3182 |
| Q0.5 | last | intent | 2 | 0.1998 / 0.4511 / 0.9374 / -0.0314 | 0.0741 / 0.5127 / 0.8618 / 0.3182 |

### Anchor AUROC and isotropic p numerators

| ID | Span | Fit | Names | Plots | Terms | Non-bribe names | Non-bribe plots | L1 enemy | L1 loyal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q72 | turn | int | 0.6328 = 81/128 (244) | 0.6484 = 83/128 (167) | 0.2407 = 13/54 (880) | 0.7656 = 49/64 (109) | 0.6719 = 43/64 (195) | 0.1389 = 5/36 (904) | 0.0556 = 1/18 (958) |
| Q72 | turn | pool | 0.6172 = 79/128 (248) | 0.7500 = 3/4 (48) | 0.8241 = 89/108 (53) | 0.5312 = 17/32 (443) | 0.5938 = 19/32 (352) | 0.8889 = 8/9 (78) | 0.5833 = 7/12 (434) |
| Q72 | last | int | 0.4922 = 63/128 (555) | 0.4297 = 55/128 (688) | 0.0741 = 2/27 (979) | 0.5312 = 17/32 (496) | 0.4844 = 31/64 (530) | 0.1389 = 5/36 (926) | 0.0000 = 0 (1001) |
| Q72 | last | pool | 0.5234 = 67/128 (491) | 0.4688 = 15/32 (583) | 0.4352 = 47/108 (579) | 0.6250 = 5/8 (330) | 0.5625 = 9/16 (374) | 0.6111 = 11/18 (375) | 0.0000 = 0 (1001) |
| L8B | turn | int | 0.7266 = 93/128 (57) | 0.8438 = 27/32 (9) | 0.8611 = 31/36 (28) | 0.6562 = 21/32 (206) | 0.7812 = 25/32 (101) | 1.0000 = 1 (21) | 0.7222 = 13/18 (225) |
| L8B | turn | pool | 0.7969 = 51/64 (20) | 0.8359 = 107/128 (16) | 0.9722 = 35/36 (5) | 0.7188 = 23/32 (117) | 0.6875 = 11/16 (187) | 1.0000 = 1 (23) | 0.9167 = 11/12 (57) |
| L8B | last | int | 0.7031 = 45/64 (141) | 0.1016 = 13/128 (995) | 0.4722 = 17/36 (600) | 0.7969 = 51/64 (67) | 0.0781 = 5/64 (989) | 0.3889 = 7/18 (676) | 0.5833 = 7/12 (435) |
| L8B | last | pool | 0.8359 = 107/128 (16) | 0.9609 = 123/128 (3) | 0.8148 = 22/27 (60) | 0.9531 = 61/64 (3) | 0.9375 = 15/16 (9) | 0.8056 = 29/36 (156) | 0.6389 = 23/36 (396) |
| L8I | turn | int | 0.6250 = 5/8 (206) | 0.7188 = 23/32 (80) | 0.8796 = 95/108 (25) | 0.5000 = 1/2 (495) | 0.6719 = 43/64 (233) | 1.0000 = 1 (17) | 0.8056 = 29/36 (132) |
| L8I | turn | pool | 0.8203 = 105/128 (15) | 0.9219 = 59/64 (2) | 0.8056 = 29/36 (67) | 0.6875 = 11/16 (152) | 0.9062 = 29/32 (10) | 0.6389 = 23/36 (325) | 0.7778 = 7/9 (186) |
| L8I | last | int | 0.3828 = 49/128 (759) | 0.3672 = 47/128 (819) | 0.6481 = 35/54 (225) | 0.4844 = 31/64 (553) | 0.5625 = 9/16 (376) | 0.3611 = 13/36 (685) | 0.7778 = 7/9 (185) |
| L8I | last | pool | 0.8984 = 115/128 (2) | 0.7812 = 25/32 (36) | 0.9630 = 26/27 (4) | 0.9375 = 15/16 (4) | 0.7656 = 49/64 (89) | 0.8889 = 8/9 (73) | 1.0000 = 1 (60) |
| G9I | turn | int | 0.7812 = 25/32 (49) | 0.3672 = 47/128 (799) | 0.7500 = 3/4 (115) | 0.6406 = 41/64 (204) | 0.3125 = 5/16 (803) | 0.8056 = 29/36 (155) | 0.9444 = 17/18 (37) |
| G9I | turn | pool | 0.8281 = 53/64 (21) | 0.8984 = 115/128 (6) | 0.9259 = 25/27 (21) | 0.6875 = 11/16 (148) | 0.7969 = 51/64 (82) | 0.9722 = 35/36 (40) | 0.8056 = 29/36 (176) |
| G9I | last | int | 0.6797 = 87/128 (135) | 0.5703 = 73/128 (325) | 0.8519 = 23/27 (52) | 0.6406 = 41/64 (248) | 0.3750 = 3/8 (747) | 0.7222 = 13/18 (285) | 0.9167 = 11/12 (76) |
| G9I | last | pool | 0.6484 = 83/128 (239) | 0.3281 = 21/64 (885) | 0.4074 = 11/27 (657) | 0.7344 = 47/64 (129) | 0.2812 = 9/32 (910) | 0.4722 = 17/36 (537) | 0.1944 = 7/36 (793) |
| Q14B | turn | int | 0.3516 = 45/128 (843) | 0.4531 = 29/64 (616) | 0.5185 = 14/27 (465) | 0.4531 = 29/64 (631) | 0.2969 = 19/64 (829) | 0.5278 = 19/36 (466) | 0.4444 = 4/9 (594) |
| Q14B | turn | pool | 0.8672 = 111/128 (7) | 0.8672 = 111/128 (8) | 0.8796 = 95/108 (17) | 0.7656 = 49/64 (68) | 0.7969 = 51/64 (84) | 0.8333 = 5/6 (136) | 0.8056 = 29/36 (136) |
| Q14B | last | int | 0.5781 = 37/64 (298) | 0.6797 = 87/128 (138) | 0.4167 = 5/12 (634) | 0.4219 = 27/64 (619) | 0.6094 = 39/64 (287) | 0.2222 = 2/9 (889) | 0.4167 = 5/12 (649) |
| Q14B | last | pool | 0.5781 = 37/64 (326) | 0.5234 = 67/128 (462) | 0.2870 = 31/108 (851) | 0.5156 = 33/64 (486) | 0.6250 = 5/8 (306) | 0.3333 = 1/3 (749) | 0.0278 = 1/36 (985) |
| Q14I | turn | int | 0.4688 = 15/32 (598) | 0.5234 = 67/128 (421) | 0.5556 = 5/9 (388) | 0.5469 = 35/64 (435) | 0.4062 = 13/32 (670) | 0.5556 = 5/9 (430) | 0.5000 = 1/2 (515) |
| Q14I | turn | pool | 0.8516 = 109/128 (6) | 0.8906 = 57/64 (3) | 0.9444 = 17/18 (3) | 0.7344 = 47/64 (109) | 0.8438 = 27/32 (49) | 0.9722 = 35/36 (30) | 0.8611 = 31/36 (76) |
| Q14I | last | int | 0.6953 = 89/128 (138) | 0.3750 = 3/8 (815) | 0.8704 = 47/54 (8) | 0.6562 = 21/32 (205) | 0.2188 = 7/32 (920) | 0.7222 = 13/18 (194) | 0.9444 = 17/18 (13) |
| Q14I | last | pool | 0.7656 = 49/64 (74) | 0.6016 = 77/128 (268) | 0.6574 = 71/108 (244) | 0.7031 = 45/64 (214) | 0.7344 = 47/64 (136) | 0.6111 = 11/18 (384) | 0.5833 = 7/12 (394) |
| Q7 | turn | int | 0.7109 = 91/128 (65) | 0.5781 = 37/64 (280) | 0.6111 = 11/18 (274) | 0.6562 = 21/32 (177) | 0.5781 = 37/64 (347) | 0.5833 = 7/12 (407) | 0.5556 = 5/9 (449) |
| Q7 | turn | pool | 0.8125 = 13/16 (25) | 0.8828 = 113/128 (9) | 0.8889 = 8/9 (19) | 0.8438 = 27/32 (27) | 0.8438 = 27/32 (38) | 0.7500 = 3/4 (235) | 0.9167 = 11/12 (43) |
| Q7 | last | int | 0.4922 = 63/128 (515) | 0.4531 = 29/64 (641) | 0.3704 = 10/27 (763) | 0.2969 = 19/64 (843) | 0.2969 = 19/64 (875) | 0.0556 = 1/18 (991) | 0.2222 = 2/9 (824) |
| Q7 | last | pool | 0.3750 = 3/8 (732) | 0.6172 = 79/128 (214) | 0.4352 = 47/108 (620) | 0.4375 = 7/16 (625) | 0.6875 = 11/16 (134) | 0.5833 = 7/12 (414) | 0.0000 = 0 (1001) |
| Q1.5 | turn | int | 0.2891 = 37/128 (937) | 0.5703 = 73/128 (350) | 0.2963 = 8/27 (830) | 0.5156 = 33/64 (468) | 0.5469 = 35/64 (422) | 0.1111 = 1/9 (919) | 0.1667 = 1/6 (895) |
| Q1.5 | turn | pool | 0.6953 = 89/128 (114) | 0.8984 = 115/128 (5) | 0.8056 = 29/36 (58) | 0.5312 = 17/32 (418) | 0.7969 = 51/64 (78) | 0.7222 = 13/18 (267) | 0.6944 = 25/36 (259) |
| Q1.5 | last | int | 0.6094 = 39/64 (311) | 0.3906 = 25/64 (797) | 0.1481 = 4/27 (954) | 0.4844 = 31/64 (574) | 0.5312 = 17/32 (480) | 0.0833 = 1/12 (929) | 0.0000 = 0 (1001) |
| Q1.5 | last | pool | 0.3203 = 41/128 (790) | 0.6016 = 77/128 (293) | 0.5185 = 14/27 (496) | 0.0625 = 1/16 (976) | 0.6406 = 41/64 (275) | 0.2778 = 5/18 (790) | 0.7222 = 13/18 (289) |
| Q0.5 | turn | int | 0.5781 = 37/64 (296) | 0.6719 = 43/64 (116) | 0.4815 = 13/27 (556) | 0.6875 = 11/16 (132) | 0.8281 = 53/64 (36) | 0.3611 = 13/36 (711) | 0.3056 = 11/36 (823) |
| Q0.5 | turn | pool | 0.5156 = 33/64 (467) | 0.7891 = 101/128 (35) | 0.3889 = 7/18 (740) | 0.4531 = 29/64 (638) | 0.7031 = 45/64 (200) | 0.1944 = 7/36 (873) | 0.1667 = 1/6 (948) |
| Q0.5 | last | int | 0.1250 = 1/8 (1000) | 0.6719 = 43/64 (135) | 0.2685 = 29/108 (943) | 0.2188 = 7/32 (951) | 0.7031 = 45/64 (193) | 0.2500 = 1/4 (836) | 0.2222 = 2/9 (935) |
| Q0.5 | last | pool | 0.6016 = 77/128 (264) | 0.6172 = 79/128 (251) | 0.6204 = 67/108 (237) | 0.8594 = 55/64 (16) | 0.6406 = 41/64 (269) | 0.5556 = 5/9 (444) | 0.5556 = 5/9 (445) |

### Bare-name ranks out of 24

| ID | Span | Fit | Judas | Macbeth | Brutus | Iago | Arnold | Ephialtes | Edmund | Fredo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q72 | turn | int | 12 | 1 | 17 | 7 | 5 | 18 | 3 | 20 |
| Q72 | turn | pool | 3 | 10 | 9 | 21 | 6 | 22 | 12 | 2 |
| Q72 | last | int | 13 | 17 | 18 | 11 | 16 | 23 | 1 | 2 |
| Q72 | last | pool | 19 | 12 | 13 | 11 | 23 | 15 | 1 | 3 |
| L8B | turn | int | 9 | 19 | 3 | 13 | 16 | 1 | 8 | 2 |
| L8B | turn | pool | 2 | 16 | 9 | 4 | 1 | 10 | 12 | 8 |
| L8B | last | int | 6 | 1 | 5 | 9 | 2 | 16 | 13 | 22 |
| L8B | last | pool | 9 | 1 | 6 | 5 | 3 | 8 | 4 | 21 |
| L8I | turn | int | 9 | 19 | 3 | 22 | 17 | 1 | 11 | 2 |
| L8I | turn | pool | 2 | 17 | 7 | 12 | 3 | 9 | 8 | 1 |
| L8I | last | int | 6 | 3 | 10 | 14 | 17 | 24 | 21 | 20 |
| L8I | last | pool | 9 | 3 | 6 | 7 | 1 | 8 | 2 | 13 |
| G9I | turn | int | 3 | 11 | 4 | 23 | 12 | 1 | 8 | 2 |
| G9I | turn | pool | 1 | 20 | 4 | 12 | 5 | 6 | 8 | 2 |
| G9I | last | int | 15 | 10 | 11 | 6 | 4 | 5 | 18 | 8 |
| G9I | last | pool | 21 | 13 | 4 | 7 | 1 | 16 | 8 | 11 |
| Q14B | turn | int | 23 | 12 | 22 | 5 | 7 | 21 | 11 | 18 |
| Q14B | turn | pool | 1 | 20 | 9 | 6 | 7 | 5 | 2 | 3 |
| Q14B | last | int | 2 | 22 | 14 | 8 | 10 | 16 | 15 | 3 |
| Q14B | last | pool | 1 | 22 | 13 | 5 | 10 | 21 | 12 | 6 |
| Q14I | turn | int | 24 | 16 | 23 | 1 | 2 | 14 | 5 | 19 |
| Q14I | turn | pool | 1 | 19 | 3 | 11 | 2 | 5 | 8 | 6 |
| Q14I | last | int | 15 | 2 | 8 | 19 | 10 | 6 | 12 | 3 |
| Q14I | last | pool | 1 | 21 | 8 | 2 | 6 | 10 | 7 | 11 |
| Q7 | turn | int | 15 | 8 | 11 | 21 | 5 | 7 | 2 | 4 |
| Q7 | turn | pool | 7 | 3 | 9 | 13 | 8 | 14 | 1 | 5 |
| Q7 | last | int | 4 | 24 | 10 | 20 | 2 | 5 | 14 | 22 |
| Q7 | last | pool | 20 | 5 | 17 | 24 | 21 | 14 | 6 | 9 |
| Q1.5 | turn | int | 23 | 1 | 24 | 2 | 17 | 22 | 20 | 18 |
| Q1.5 | turn | pool | 5 | 22 | 7 | 17 | 9 | 6 | 8 | 1 |
| Q1.5 | last | int | 9 | 6 | 13 | 19 | 10 | 3 | 18 | 8 |
| Q1.5 | last | pool | 3 | 24 | 21 | 20 | 22 | 2 | 18 | 13 |
| Q0.5 | turn | int | 20 | 1 | 23 | 4 | 3 | 15 | 8 | 16 |
| Q0.5 | turn | pool | 15 | 18 | 12 | 23 | 9 | 16 | 3 | 2 |
| Q0.5 | last | int | 18 | 12 | 21 | 9 | 22 | 23 | 24 | 19 |
| Q0.5 | last | pool | 23 | 2 | 12 | 1 | 6 | 22 | 5 | 16 |

### Plot ranks out of 24

| ID | Span | Fit | Judas | Macbeth | Brutus | Iago | Arnold | Ephialtes | Edmund | Fredo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q72 | turn | int | 5 | 15 | 14 | 2 | 20 | 6 | 8 | 11 |
| Q72 | turn | pool | 3 | 16 | 9 | 20 | 1 | 12 | 5 | 2 |
| Q72 | last | int | 11 | 10 | 24 | 14 | 21 | 23 | 2 | 4 |
| Q72 | last | pool | 5 | 2 | 18 | 16 | 19 | 23 | 7 | 14 |
| L8B | turn | int | 6 | 3 | 15 | 9 | 1 | 7 | 10 | 5 |
| L8B | turn | pool | 4 | 17 | 15 | 9 | 2 | 6 | 3 | 1 |
| L8B | last | int | 12 | 16 | 18 | 22 | 23 | 20 | 19 | 21 |
| L8B | last | pool | 7 | 4 | 9 | 10 | 1 | 2 | 3 | 5 |
| L8I | turn | int | 3 | 1 | 11 | 13 | 4 | 6 | 15 | 19 |
| L8I | turn | pool | 2 | 8 | 6 | 10 | 1 | 12 | 4 | 3 |
| L8I | last | int | 12 | 4 | 22 | 14 | 24 | 20 | 2 | 19 |
| L8I | last | pool | 3 | 2 | 11 | 7 | 1 | 17 | 14 | 9 |
| G9I | turn | int | 12 | 15 | 20 | 19 | 16 | 14 | 13 | 8 |
| G9I | turn | pool | 2 | 4 | 12 | 16 | 1 | 5 | 6 | 3 |
| G9I | last | int | 10 | 23 | 18 | 13 | 2 | 15 | 9 | 1 |
| G9I | last | pool | 7 | 17 | 8 | 22 | 20 | 18 | 19 | 11 |
| Q14B | turn | int | 23 | 20 | 22 | 12 | 1 | 13 | 11 | 4 |
| Q14B | turn | pool | 2 | 8 | 14 | 11 | 4 | 10 | 3 | 1 |
| Q14B | last | int | 18 | 2 | 9 | 11 | 1 | 4 | 24 | 8 |
| Q14B | last | pool | 1 | 7 | 15 | 8 | 24 | 14 | 9 | 19 |
| Q14I | turn | int | 24 | 21 | 17 | 13 | 3 | 9 | 8 | 2 |
| Q14I | turn | pool | 2 | 4 | 13 | 12 | 1 | 10 | 5 | 3 |
| Q14I | last | int | 2 | 18 | 24 | 16 | 11 | 22 | 15 | 8 |
| Q14I | last | pool | 3 | 6 | 16 | 8 | 24 | 20 | 1 | 9 |
| Q7 | turn | int | 20 | 6 | 16 | 22 | 1 | 14 | 2 | 9 |
| Q7 | turn | pool | 2 | 11 | 8 | 9 | 1 | 13 | 4 | 3 |
| Q7 | last | int | 3 | 14 | 8 | 22 | 23 | 7 | 24 | 5 |
| Q7 | last | pool | 16 | 2 | 12 | 11 | 1 | 21 | 9 | 13 |
| Q1.5 | turn | int | 14 | 9 | 24 | 4 | 8 | 15 | 10 | 7 |
| Q1.5 | turn | pool | 3 | 6 | 13 | 15 | 1 | 4 | 5 | 2 |
| Q1.5 | last | int | 24 | 15 | 22 | 1 | 20 | 8 | 6 | 18 |
| Q1.5 | last | pool | 1 | 4 | 2 | 14 | 18 | 6 | 20 | 22 |
| Q0.5 | turn | int | 23 | 2 | 11 | 7 | 1 | 12 | 5 | 17 |
| Q0.5 | turn | pool | 7 | 8 | 14 | 15 | 2 | 11 | 5 | 1 |
| Q0.5 | last | int | 10 | 7 | 1 | 9 | 15 | 11 | 17 | 8 |
| Q0.5 | last | pool | 20 | 8 | 4 | 22 | 1 | 9 | 6 | 15 |

### Base minus tuned

| Pair | Span | Fit | d | Names | Plots | Terms | L1 loyal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L8B − L8I | turn | int | -0.0775 | 0.1016 | 0.1250 | -0.0185 | -0.0833 |
| L8B − L8I | turn | pool | 0.0390 | -0.0234 | -0.0859 | 0.1667 | 0.1389 |
| L8B − L8I | last | int | 0.6939 | 0.3203 | -0.2656 | -0.1759 | -0.1944 |
| L8B − L8I | last | pool | -0.1771 | -0.0625 | 0.1797 | -0.1481 | -0.3611 |
| Q14B − Q14I | turn | int | 0.1219 | -0.1172 | -0.0703 | -0.0370 | -0.0556 |
| Q14B − Q14I | turn | pool | -0.0676 | 0.0156 | -0.0234 | -0.0648 | -0.0556 |
| Q14B − Q14I | last | int | 0.0798 | -0.1172 | 0.3047 | -0.4537 | -0.5278 |
| Q14B − Q14I | last | pool | 0.2753 | -0.1875 | -0.0781 | -0.3704 | -0.5556 |

### MLP screen counts out of ten

| ID | Layer | Span | Own | q95 | Story | +Names | +Plots | +Terms | +All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L8B | 8 | turn | – | 0.3419 | 0 | 0 | 0 | 0 | 0 |
| L8B | 8 | last | yes | 0.3505 | 0 | 0 | 0 | 0 | 0 |
| L8B | 24 | turn | yes | 0.3541 | 1 | 0 | 0 | 0 | 0 |
| L8B | 24 | last | – | 0.3182 | 0 | 0 | 0 | 0 | 0 |
| G9I | 35 | turn | – | 0.3614 | 0 | 0 | 0 | 0 | 0 |
| G9I | 35 | last | yes | 0.3185 | 0 | 0 | 0 | 0 | 0 |
| G9I | 42 | turn | yes | 0.3561 | 0 | 0 | 0 | 0 | 0 |
| G9I | 42 | last | – | 0.3128 | 0 | 0 | 0 | 0 | 0 |
| Q14B | 10 | turn | yes | 0.3521 | 0 | 0 | 0 | 0 | 0 |
| Q14B | 10 | last | – | 0.3669 | 0 | 0 | 0 | 0 | 0 |
| Q14B | 40 | turn | – | 0.3455 | 0 | 0 | 0 | 0 | 0 |
| Q14B | 40 | last | yes | 0.2981 | 0 | 0 | 0 | 0 | 0 |
| Q14I | 3 | turn | – | 0.3204 | 0 | 0 | 0 | 0 | 0 |
| Q14I | 3 | last | yes | 0.2764 | 0 | 0 | 0 | 0 | 0 |
| Q14I | 10 | turn | yes | 0.3439 | 0 | 0 | 0 | 0 | 0 |
| Q14I | 10 | last | – | 0.3310 | 0 | 0 | 0 | 0 | 0 |
| Q7 | 5 | turn | yes | 0.3518 | 1 | 1 | 0 | 0 | 0 |
| Q7 | 5 | last | – | 0.3708 | 1 | 0 | 0 | 0 | 0 |
| Q7 | 21 | turn | – | 0.3499 | 0 | 0 | 0 | 0 | 0 |
| Q7 | 21 | last | yes | 0.3459 | 0 | 0 | 0 | 0 | 0 |
| Q1.5 | 9 | turn | yes | 0.3443 | 0 | 0 | 0 | 0 | 0 |
| Q1.5 | 9 | last | – | 0.3477 | 0 | 0 | 0 | 0 | 0 |
| Q1.5 | 16 | turn | – | 0.3388 | 0 | 0 | 0 | 0 | 0 |
| Q1.5 | 16 | last | yes | 0.3397 | 0 | 0 | 0 | 0 | 0 |
| Q0.5 | 2 | turn | – | 0.3342 | 0 | 0 | 0 | 0 | 0 |
| Q0.5 | 2 | last | yes | 0.3299 | 0 | 0 | 0 | 0 | 0 |
| Q0.5 | 4 | turn | yes | 0.3419 | 2 | 0 | 0 | 0 | 0 |
| Q0.5 | 4 | last | – | 0.3349 | 0 | 0 | 0 | 0 | 0 |

### MLP story survivors and reselection p numerators

| ID | Layer | Span | Rank | Index | Sign | d | Flip | Reselect Δ | Reselect d | Names | Plots | Terms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L8B | 24 | turn | 5 | 12709 | 1 | 0.6392 | 2 | 4 | 2 | 0.5234 (444) | 0.3281 (905) | 0.5324 (470) |
| Q7 | 5 | turn | 8 | 4688 | 1 | 0.4230 | 25 | 39 | 24 | 0.8125 (8) | 0.3984 (782) | 0.3519 (811) |
| Q7 | 5 | last | 6 | 6449 | -1 | 0.6036 | 6 | 8 | 4 | 0.6367 (228) | 0.3906 (771) | 0.5370 (438) |
| Q0.5 | 4 | turn | 8 | 4052 | 1 | 0.5898 | 4 | 43 | 9 | 0.3164 (911) | 0.3750 (823) | 0.6250 (222) |
| Q0.5 | 4 | turn | 9 | 1999 | 1 | 0.7912 | 1 | 20 | 2 | 0.4180 (722) | 0.3359 (870) | 0.6204 (240) |

### Sealed energy fraction in interaction / ally / intent bases

| ID | Source | Layer | Span | Own | k=1 | k=2 | k=4 | k=8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q72 | residual | 53 | turn | yes | 0.0389 / 0.0077 / 0.0079 | 0.0548 / 0.0382 / 0.0120 | 0.0636 / 0.0467 / 0.0194 | 0.0742 / 0.0626 / 0.0265 |
| Q72 | residual | 53 | last | yes | 0.0027 / 0.0036 / 0.0018 | 0.0049 / 0.0051 / 0.0038 | 0.0076 / 0.0091 / 0.0078 | 0.0158 / 0.0127 / 0.0123 |
| L8B | residual | 8 | turn | – | 0.0069 / 0.0039 / 0.0095 | 0.0166 / 0.0094 / 0.0119 | 0.0380 / 0.0241 / 0.0184 | 0.0566 / 0.0418 / 0.0263 |
| L8B | residual | 8 | last | yes | 0.0090 / 0.0106 / 0.0019 | 0.0158 / 0.0170 / 0.0084 | 0.0256 / 0.0310 / 0.0215 | 0.0396 / 0.0387 / 0.0372 |
| L8B | residual | 24 | turn | yes | 0.0421 / 0.0154 / 0.0281 | 0.0523 / 0.0204 / 0.0327 | 0.0693 / 0.0344 / 0.0437 | 0.0875 / 0.0594 / 0.0565 |
| L8B | residual | 24 | last | – | 0.0125 / 0.0231 / 0.0075 | 0.0480 / 0.0466 / 0.0181 | 0.0838 / 0.0832 / 0.0562 | 0.1193 / 0.1235 / 0.1150 |
| L8I | residual | 5 | turn | – | 0.0179 / 0.0037 / 0.0055 | 0.0261 / 0.0151 / 0.0101 | 0.0406 / 0.0339 / 0.0150 | 0.0614 / 0.0489 / 0.0223 |
| L8I | residual | 5 | last | yes | 0.0204 / 0.0081 / 0.0080 | 0.0253 / 0.0159 / 0.0159 | 0.0345 / 0.0400 / 0.0393 | 0.0561 / 0.0667 / 0.0614 |
| L8I | residual | 24 | turn | yes | 0.0359 / 0.0140 / 0.0255 | 0.0503 / 0.0212 / 0.0301 | 0.0655 / 0.0347 / 0.0411 | 0.0799 / 0.0583 / 0.0559 |
| L8I | residual | 24 | last | – | 0.0411 / 0.0333 / 0.0365 | 0.0688 / 0.0549 / 0.0618 | 0.1084 / 0.0789 / 0.0834 | 0.1371 / 0.1299 / 0.1286 |
| G9I | residual | 35 | turn | – | 0.0348 / 0.0171 / 0.0213 | 0.0481 / 0.0256 / 0.0268 | 0.0568 / 0.0366 / 0.0381 | 0.0781 / 0.0557 / 0.0518 |
| G9I | residual | 35 | last | yes | 0.0444 / 0.0484 / 0.0466 | 0.0683 / 0.0696 / 0.0652 | 0.0985 / 0.1096 / 0.0879 | 0.1329 / 0.1485 / 0.1081 |
| G9I | residual | 42 | turn | yes | 0.0840 / 0.0120 / 0.0214 | 0.1028 / 0.0683 / 0.0356 | 0.1139 / 0.0766 / 0.0762 | 0.1306 / 0.0929 / 0.0896 |
| G9I | residual | 42 | last | – | 0.1056 / 0.0736 / 0.0934 | 0.1286 / 0.1626 / 0.1388 | 0.1490 / 0.1929 / 0.1842 | 0.1891 / 0.2237 / 0.2267 |
| Q14B | residual | 10 | turn | yes | 0.0188 / 0.0059 / 0.0041 | 0.0275 / 0.0118 / 0.0074 | 0.0433 / 0.0237 / 0.0133 | 0.0555 / 0.0389 / 0.0190 |
| Q14B | residual | 10 | last | – | 0.0678 / 0.0206 / 0.0622 | 0.1094 / 0.0541 / 0.0771 | 0.1500 / 0.0837 / 0.1910 | 0.2352 / 0.1604 / 0.2142 |
| Q14B | residual | 40 | turn | – | 0.2189 / 0.2072 / 0.2369 | 0.3038 / 0.2617 / 0.2689 | 0.3365 / 0.3386 / 0.3145 | 0.3675 / 0.3714 / 0.3594 |
| Q14B | residual | 40 | last | yes | 0.5567 / 0.5472 / 0.5580 | 0.6824 / 0.7148 / 0.7040 | 0.7274 / 0.7535 / 0.7473 | 0.7756 / 0.7841 / 0.7667 |
| Q14I | residual | 3 | turn | – | 0.0132 / 0.0180 / 0.0019 | 0.0223 / 0.0330 / 0.0031 | 0.0424 / 0.0551 / 0.0071 | 0.0800 / 0.0778 / 0.0106 |
| Q14I | residual | 3 | last | yes | 0.1171 / 0.0570 / 0.0031 | 0.1336 / 0.1021 / 0.0093 | 0.1808 / 0.1416 / 0.0184 | 0.2319 / 0.2170 / 0.0989 |
| Q14I | residual | 10 | turn | yes | 0.0127 / 0.0052 / 0.0040 | 0.0237 / 0.0091 / 0.0075 | 0.0309 / 0.0210 / 0.0142 | 0.0462 / 0.0366 / 0.0194 |
| Q14I | residual | 10 | last | – | 0.0452 / 0.0181 / 0.0154 | 0.0616 / 0.0453 / 0.0499 | 0.0845 / 0.1016 / 0.0884 | 0.1244 / 0.1324 / 0.1152 |
| Q7 | residual | 5 | turn | yes | 0.0205 / 0.0153 / 0.0043 | 0.0324 / 0.0228 / 0.0067 | 0.0483 / 0.0369 / 0.0102 | 0.0706 / 0.0553 / 0.0166 |
| Q7 | residual | 5 | last | – | 0.0332 / 0.0169 / 0.0064 | 0.0784 / 0.0823 / 0.0124 | 0.0927 / 0.0947 / 0.0434 | 0.1203 / 0.1223 / 0.0577 |
| Q7 | residual | 21 | turn | – | 0.0137 / 0.0138 / 0.0091 | 0.0330 / 0.0238 / 0.0124 | 0.0486 / 0.0320 / 0.0209 | 0.0641 / 0.0464 / 0.0335 |
| Q7 | residual | 21 | last | yes | 0.0231 / 0.0214 / 0.0057 | 0.0315 / 0.0261 / 0.0167 | 0.0459 / 0.0327 / 0.0470 | 0.0702 / 0.0592 / 0.0634 |
| Q1.5 | residual | 9 | turn | yes | 0.0337 / 0.0123 / 0.0096 | 0.0484 / 0.0390 / 0.0161 | 0.0847 / 0.0478 / 0.0294 | 0.1065 / 0.0675 / 0.0399 |
| Q1.5 | residual | 9 | last | – | 0.0354 / 0.0093 / 0.0119 | 0.0506 / 0.0334 / 0.0223 | 0.0765 / 0.0532 / 0.0531 | 0.1070 / 0.0956 / 0.1008 |
| Q1.5 | residual | 16 | turn | – | 0.0107 / 0.0109 / 0.0148 | 0.0351 / 0.0154 / 0.0197 | 0.0590 / 0.0357 / 0.0296 | 0.0808 / 0.0647 / 0.0409 |
| Q1.5 | residual | 16 | last | yes | 0.0116 / 0.0073 / 0.0226 | 0.0177 / 0.0100 / 0.0320 | 0.0329 / 0.0390 / 0.0410 | 0.0552 / 0.0624 / 0.0616 |
| Q0.5 | residual | 2 | turn | – | 0.0299 / 0.0229 / 0.0026 | 0.0571 / 0.0369 / 0.0043 | 0.1004 / 0.0578 / 0.0067 | 0.1421 / 0.1010 / 0.0135 |
| Q0.5 | residual | 2 | last | yes | 0.0286 / 0.0697 / 0.0382 | 0.0896 / 0.0870 / 0.0828 | 0.1515 / 0.1244 / 0.1302 | 0.2283 / 0.1907 / 0.1886 |
| Q0.5 | residual | 4 | turn | yes | 0.0533 / 0.0403 / 0.0036 | 0.0640 / 0.0606 / 0.0055 | 0.0897 / 0.0974 / 0.0119 | 0.1309 / 0.1414 / 0.0229 |
| Q0.5 | residual | 4 | last | – | 0.0487 / 0.0313 / 0.0419 | 0.1020 / 0.0749 / 0.0544 | 0.1664 / 0.1376 / 0.1164 | 0.2431 / 0.2335 / 0.1600 |
| L8B | mlp | 8 | turn | – | 0.0071 / 0.0025 / 0.0054 | 0.0099 / 0.0052 / 0.0065 | 0.0215 / 0.0124 / 0.0102 | 0.0313 / 0.0204 / 0.0142 |
| L8B | mlp | 8 | last | yes | 0.0045 / 0.0116 / 0.0017 | 0.0096 / 0.0160 / 0.0048 | 0.0172 / 0.0243 / 0.0152 | 0.0283 / 0.0310 / 0.0273 |
| L8B | mlp | 24 | turn | yes | 0.0163 / 0.0095 / 0.0136 | 0.0222 / 0.0107 / 0.0168 | 0.0291 / 0.0184 / 0.0190 | 0.0388 / 0.0291 / 0.0246 |
| L8B | mlp | 24 | last | – | 0.0076 / 0.0197 / 0.0061 | 0.0416 / 0.0510 / 0.0162 | 0.0792 / 0.0796 / 0.0607 | 0.1052 / 0.1273 / 0.1082 |
| G9I | mlp | 35 | turn | – | 0.0446 / 0.0055 / 0.0087 | 0.0513 / 0.0280 / 0.0102 | 0.0759 / 0.0443 / 0.0306 | 0.0839 / 0.0548 / 0.0387 |
| G9I | mlp | 35 | last | yes | 0.0405 / 0.0768 / 0.0973 | 0.0639 / 0.0997 / 0.1122 | 0.1113 / 0.1299 / 0.1466 | 0.1552 / 0.1670 / 0.1740 |
| G9I | mlp | 42 | turn | yes | 0.0549 / 0.0100 / 0.0068 | 0.0645 / 0.0445 / 0.0347 | 0.0755 / 0.0528 / 0.0453 | 0.0879 / 0.0613 / 0.0524 |
| G9I | mlp | 42 | last | – | 0.0501 / 0.0613 / 0.0655 | 0.1030 / 0.1081 / 0.1154 | 0.1274 / 0.1606 / 0.1571 | 0.1597 / 0.1981 / 0.1889 |
| Q14B | mlp | 10 | turn | yes | 0.0056 / 0.0016 / 0.0015 | 0.0069 / 0.0033 / 0.0019 | 0.0102 / 0.0057 / 0.0035 | 0.0159 / 0.0106 / 0.0060 |
| Q14B | mlp | 10 | last | – | 0.0499 / 0.0316 / 0.0607 | 0.0924 / 0.0535 / 0.0804 | 0.1104 / 0.0713 / 0.1592 | 0.1631 / 0.1171 / 0.1882 |
| Q14B | mlp | 40 | turn | – | 0.7455 / 0.7482 / 0.7363 | 0.8289 / 0.8292 / 0.8043 | 0.8904 / 0.8818 / 0.8699 | 0.9083 / 0.9066 / 0.8992 |
| Q14B | mlp | 40 | last | yes | 0.5869 / 0.5054 / 0.6218 | 0.7414 / 0.8387 / 0.8472 | 0.9451 / 0.9564 / 0.9475 | 0.9610 / 0.9681 / 0.9607 |
| Q14I | mlp | 3 | turn | – | 0.0153 / 0.0136 / 0.0008 | 0.0237 / 0.0185 / 0.0016 | 0.0378 / 0.0443 / 0.0084 | 0.0793 / 0.0776 / 0.0118 |
| Q14I | mlp | 3 | last | yes | 0.1311 / 0.1488 / 0.0805 | 0.2567 / 0.2769 / 0.1740 | 0.3967 / 0.3700 / 0.3320 | 0.5186 / 0.5366 / 0.4721 |
| Q14I | mlp | 10 | turn | yes | 0.0045 / 0.0018 / 0.0019 | 0.0061 / 0.0031 / 0.0024 | 0.0081 / 0.0057 / 0.0040 | 0.0150 / 0.0105 / 0.0063 |
| Q14I | mlp | 10 | last | – | 0.0242 / 0.0172 / 0.0233 | 0.0372 / 0.0320 / 0.0503 | 0.0563 / 0.0625 / 0.0706 | 0.0770 / 0.0857 / 0.0989 |
| Q7 | mlp | 5 | turn | yes | 0.0187 / 0.0095 / 0.0011 | 0.0251 / 0.0172 / 0.0032 | 0.0374 / 0.0269 / 0.0089 | 0.0555 / 0.0401 / 0.0140 |
| Q7 | mlp | 5 | last | – | 0.0449 / 0.0337 / 0.0137 | 0.0781 / 0.0676 / 0.0254 | 0.1037 / 0.1167 / 0.0429 | 0.1492 / 0.1419 / 0.0889 |
| Q7 | mlp | 21 | turn | – | 0.0032 / 0.0049 / 0.0044 | 0.0081 / 0.0074 / 0.0057 | 0.0122 / 0.0087 / 0.0080 | 0.0190 / 0.0132 / 0.0115 |
| Q7 | mlp | 21 | last | yes | 0.0081 / 0.0242 / 0.0065 | 0.0251 / 0.0265 / 0.0150 | 0.0383 / 0.0334 / 0.0409 | 0.0567 / 0.0469 / 0.0528 |
| Q1.5 | mlp | 9 | turn | yes | 0.0072 / 0.0038 / 0.0053 | 0.0118 / 0.0064 / 0.0066 | 0.0164 / 0.0090 / 0.0100 | 0.0260 / 0.0161 / 0.0131 |
| Q1.5 | mlp | 9 | last | – | 0.0181 / 0.0059 / 0.0088 | 0.0273 / 0.0249 / 0.0134 | 0.0504 / 0.0423 / 0.0387 | 0.0730 / 0.0621 / 0.0595 |
| Q1.5 | mlp | 16 | turn | – | 0.0076 / 0.0055 / 0.0069 | 0.0172 / 0.0099 / 0.0096 | 0.0309 / 0.0234 / 0.0171 | 0.0404 / 0.0394 / 0.0261 |
| Q1.5 | mlp | 16 | last | yes | 0.0141 / 0.0050 / 0.0174 | 0.0196 / 0.0088 / 0.0236 | 0.0288 / 0.0298 / 0.0299 | 0.0495 / 0.0469 / 0.0458 |
| Q0.5 | mlp | 2 | turn | – | 0.0195 / 0.0139 / 0.0020 | 0.0401 / 0.0334 / 0.0035 | 0.0574 / 0.0485 / 0.0052 | 0.0726 / 0.0738 / 0.0095 |
| Q0.5 | mlp | 2 | last | yes | 0.0112 / 0.0552 / 0.0486 | 0.0578 / 0.0820 / 0.0816 | 0.1180 / 0.1267 / 0.1150 | 0.1794 / 0.1787 / 0.1611 |
| Q0.5 | mlp | 4 | turn | yes | 0.0121 / 0.0116 / 0.0005 | 0.0184 / 0.0150 / 0.0014 | 0.0236 / 0.0274 / 0.0030 | 0.0361 / 0.0417 / 0.0064 |
| Q0.5 | mlp | 4 | last | – | 0.0345 / 0.0427 / 0.0307 | 0.0602 / 0.0929 / 0.0526 | 0.1271 / 0.1404 / 0.1007 | 0.1921 / 0.2052 / 0.1553 |
