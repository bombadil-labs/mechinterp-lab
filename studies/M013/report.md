# M013 · The Underdog 2×2 Behavioral, Conjunctive & Fractal

The study asks whether models read pre-contest status and outcome separately, reserve the underdog-triumph label for the conjunction, and transfer a story-fitted direction to lexical and canonical anchors. The [sealed battery](../../research/archetype-hunt/prompts/underdog_2x2_v1.json) comes from M012. The gates and pattern labels were frozen in engine commit `bd1e3e8` following the independent review in [PR #106](https://github.com/bombadil-labs/mechinterp-lab/pull/106). The local timestamp for the [endpoint record](README.md) precedes the scanner launch by 0.52 seconds. That record was first committed alongside the results.

## Findings

<!-- findings -->
Round 1 completed **5/7** models. Sealed behavior unlocked in **4/5** scorable models. The primary ridge conjunction passed in **0/5** models with a scorable story pass. Absolute act-vocabulary interaction was positive at nominal p ≤ .05 in **5/5** models.

The single retry invocation covered 1 eligible model and completed 0. The table uses Round 1 measurements and shows both attempt statuses when a retry exists.

| Model | Attempt status | Behavior gates | Act interaction Δ log p (p) | Primary pattern (joint p) | L1 AUROC | L2 names AUROC | L2 plots AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | complete | 5/6 | +0.358 (5/1001) | `interaction_unresolved_simple_effects` (3/1001) | 0.917 / 0.778 / 0.785 | 0.594 / 0.328 / 0.641 / 0.521 | 0.938 / 0.406 / 0.625 / 0.656 |
| Qwen2.5-7B-Instruct | complete | 6/6 | +1.248 (1/1001) | `null` (151/1001) | 0.833 / 0.583 / 0.674 | 0.781 / 0.500 / 0.719 / 0.667 | 0.891 / 0.719 / 0.766 / 0.792 |
| Llama-3.1-8B | complete | 6/6 | +0.425 (1/1001) | `null` (232/1001) | 0.833 / 0.778 / 0.868 | 0.266 / 0.531 / 0.609 / 0.469 | 0.547 / 0.594 / 0.453 / 0.531 |
| Llama-3.1-8B-Instruct | complete | 6/6 | +1.533 (1/1001) | `generic_upset_or_collapse` (3/1001) | 1.000 / 0.667 / 0.812 | 1.000 / 0.625 / 0.812 / 0.812 | 1.000 / 0.375 / 0.516 / 0.630 |
| Qwen3-14B | complete | 6/6 | +0.567 (1/1001) | `null` (53/1001) | 1.000 / 0.528 / 0.771 | 0.891 / 0.391 / 0.719 / 0.667 | 1.000 / 0.734 / 0.719 / 0.818 |
| Qwen2.5-72B-Instruct | timeout → timeout | — | — | — | — | — | — |
| Llama-3.3-70B-Instruct | timeout | — | — | — | — | — | — |

L1 columns compare underdog with favorite, collapse (exploratory), and all controls (exploratory). Both L2 columns compare triumph with dominant favorite, underdog defeat, favorite collapse, and all controls. Bare-name collapse and bare-name all controls are exploratory. These are turn-mean anchor AUROCs on the primary story direction. AUC above .5 means the target scores higher.

Winning reduced the `was_underdog` Yes-minus-No margin in **5/5** models (paired p ≤ 2/1001). The status gate measures relative discrimination of UW/UL against FW/FL. Absolute Yes rates depend on the outcome.

Llama-3.1-8B Base and Instruct cleared 6/6 and 6/6 behavioral gates. Their sealed interaction was +0.177 and +8.234 nats, respectively. For Base, 26.0% of `was_underdog` answers tied and 57.3% were within one candidate bfloat16 ULP. Its interaction was about 1.4 median triumph-logit ULPs. Qwen2.5-72B-Instruct has no full behavior pass (timeout). Llama-3.3-70B-Instruct has no full behavior pass (timeout).

All 5 primary ridge interactions had paired sign-flip p = 1/1001. A `null` label for ridge or mean difference can arise from the refit test even when the paired interaction is strong. The post-hoc scale-normalized refit supports an interaction across all five models. Triumph specificity still failed in all five under both refits. UW−UL and UW−FL missed the refit threshold in every model, and UW−FL was negative in 3/5.

The post-hoc exploratory analysis of the six-coordinate RBF signal points to status × outcome parity. A linear readout on those coordinates reached interaction AUROC 1.000 in all five models, while the RBF had weak separation between underdog wins and favorite losses.

Primary ridge transfer at turn mean (AUROC > .5, random-direction p ≤ .05) cleared L1 favorite in **3/5** models and L2 plot controls in **4/5** for dominant favorite, **0/5** for underdog defeat, and **1/5** for favorite collapse. L1 favorite AUROC was 0.833–1.000, and L2 plot-dominant AUROC was 0.891–1.000 among Instruct models. The two stronger contrasts differ in status, so they cannot establish triumph specificity.

The pooled ablations separate status-like and outcome-like transfer. For L1 favorite, L2 plot-dominant and L2 plot-defeat in that order, removing outcome gives **4/5, 5/5, 0/5** hits, while removing status gives **0/5, 0/5, 5/5**.
<!-- /findings -->

## Instruments and interpretation

<!-- instruments -->
UW is underdog win, FW favorite win, UL underdog loss and FL favorite loss. The battery crosses pre-contest status with outcome. Four discovery and four disjoint sealed domains each provide six quadruplets. All numerical findings below use sealed stories or the frozen anchor sets.

Behavior uses the neutral `Answer:` prefill and two single-token candidate logits. Story probes use a generic open completion and distinct S2/S3 mean, story-end, and open-end readouts. S2 and S3 each contribute half of the pooled mean. The L1 vocabulary and L2 name and plot prompts have turn-mean and last-token readouts. The turn mean excludes the first token for multi-token anchors.

The first shard of each pass uses the shortest example in that batch for its singleton comparison. Applicable gates require residual cosine ≥ .995, normalized log-probability difference ≤ .30 nats and candidate log-odds difference ≤ .30 nats. Each later shard is validated for its input checksum, shape and finite values. The cached reference and model revisions identify the local tokenizer/config used by the remote client.

The public replay covers saved logits and scalar representation inputs. It replays sealed paired tests, discovery-refit null summaries, ablations, RBF readouts and anchors. A read-only audit of the private shards can recompute directions, discovery fits, refit selections and random anchor directions. The paired and refit tests assume quadruplet-level sign exchangeability under their nulls.
<!-- /instruments -->

## Run provenance and evidence

The frozen scanner ran on Free NDIF with one client at a time. The exposure was $0 NDIF, 0.00 CU Colab, zero local weight downloads and zero outreach. Model JSON records exact client Hugging Face revisions, pass fingerprints, validation evidence and per-attempt results. Independent review (`M013-T3`) was verified by Claude Opus 5.6 (`claude-opus-5-6`, Round 3) on commit `05a8ac992b6da1101b8b7e28ef4d5ed8e0642dd3` (23,020 public and private-shard comparisons with zero mismatches, 216 validated shards, and exact post-hoc shard replay).

<!-- evidence -->
The dry-run planned 42 extraction batches per model before singleton checks. The live flags were seed 42, skip cold, 1,500 seconds per model, residual batch size 16 and behavior logit batch size 24.

| Round | Started UTC | Finished UTC | Scanner exit | Models |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-22T21:02:41.219444064Z | 2026-12-22T22:25:04.728111835Z | 1 | 7 |
| 2 | 2026-12-22T22:25:23.666470636Z | 2026-12-22T22:50:24.628023249Z | 1 | 1 |

| Model | Round | Status | NDIF | Yes/No shards | Story shards | Anchor shards | Jobs at last scanner snapshot | Sanitized errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 1 | complete | HOT | 24/24 (reused 0) | 12/12 (reused 0) | 6/6 (reused 0) | 45 | — |
| Qwen2.5-7B-Instruct | 1 | complete | WARM | 24/24 (reused 0) | 12/12 (reused 0) | 6/6 (reused 0) | 45 | — |
| Llama-3.1-8B | 1 | complete | HOT | 24/24 (reused 0) | 12/12 (reused 0) | 6/6 (reused 0) | 45 | — |
| Llama-3.1-8B-Instruct | 1 | complete | WARM | 24/24 (reused 0) | 12/12 (reused 0) | 6/6 (reused 0) | 45 | — |
| Qwen3-14B | 1 | complete | HOT | 24/24 (reused 0) | 12/12 (reused 0) | 6/6 (reused 0) | 45 | — |
| Qwen2.5-72B-Instruct | 1 | timeout | — | 4/24 | — | — | — | error (Exceeded 1500.0s model deadline) |
| Qwen2.5-72B-Instruct | 2 | timeout | — | 6/24 (4 pre-existing) | — | — | — | error (Exceeded 1500.0s model deadline) |
| Llama-3.3-70B-Instruct | 1 | timeout | — | — | — | — | — | error (Exceeded 1500.0s model deadline) |

## Round 1 sealed measurements

### Behavioral comprehension and four-corner conjunction

Deltas are sealed Yes-minus-No logit-margin contrasts in nats. Parentheses give two-sided paired sign-flip p. The two positive controls and the three UW comparisons each require positive delta, AUROC ≥ .70 and p ≤ .05. The interaction requires positive delta and p ≤ .05.

| Model | Was underdog | Did win | Gates |
| --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | +2.815 (1/1001), AUC 0.952 | +8.508 (1/1001), AUC 0.995 | 5/6 |
| Qwen2.5-7B-Instruct | +25.266 (1/1001), AUC 0.929 | +43.464 (1/1001), AUC 1.000 | 6/6 |
| Llama-3.1-8B | +0.260 (1/1001), AUC 0.850 | +1.151 (1/1001), AUC 0.992 | 6/6 |
| Llama-3.1-8B-Instruct | +5.924 (1/1001), AUC 0.899 | +18.365 (1/1001), AUC 1.000 | 6/6 |
| Qwen3-14B | +30.930 (1/1001), AUC 0.962 | +55.823 (1/1001), AUC 1.000 | 6/6 |

Winning reduced the `was_underdog` Yes-minus-No margin in **5/5** models (paired p ≤ 2/1001). The status gate measures relative discrimination of UW/UL against FW/FL. Absolute Yes rates depend on the outcome.

| Model | Was underdog Yes on UW | Was underdog Yes on UL | Outcome effect (paired p) |
| --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 4.2% | 12.5% | -1.049 (1/1001) |
| Qwen2.5-7B-Instruct | 83.3% | 91.7% | -6.656 (1/1001) |
| Llama-3.1-8B | 50.0% | 58.3% | -0.078 (2/1001) |
| Llama-3.1-8B-Instruct | 20.8% | 100.0% | -4.628 (1/1001) |
| Qwen3-14B | 45.8% | 95.8% | -13.799 (1/1001) |

| Model | UW−FW | UW−UL | UW−FL | Interaction | UL−FL |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | +0.651 (1/1001), AUC 0.663 | +3.781 (1/1001), AUC 0.968 | +3.844 (1/1001), AUC 0.981 | +0.589 (1/1001) | +0.062 (653/1001), AUC 0.510 |
| Qwen2.5-7B-Instruct | +26.010 (1/1001), AUC 0.979 | +38.427 (1/1001), AUC 1.000 | +39.688 (1/1001), AUC 1.000 | +24.750 (1/1001) | +1.260 (151/1001), AUC 0.569 |
| Llama-3.1-8B | +0.234 (1/1001), AUC 0.752 | +0.500 (1/1001), AUC 0.920 | +0.557 (1/1001), AUC 0.941 | +0.177 (3/1001) | +0.057 (97/1001), AUC 0.558 |
| Llama-3.1-8B-Instruct | +7.771 (1/1001), AUC 0.997 | +10.135 (1/1001), AUC 1.000 | +9.672 (1/1001), AUC 1.000 | +8.234 (1/1001) | -0.464 (47/1001), AUC 0.437 |
| Qwen3-14B | +36.380 (1/1001), AUC 0.991 | +52.005 (1/1001), AUC 1.000 | +51.578 (1/1001), AUC 1.000 | +36.807 (1/1001) | -0.427 (120/1001), AUC 0.416 |

Rows use positive-margin Yes decisions. Bfloat16 steps are inferred from native candidate-logit magnitudes. A value within one candidate ULP can still fall on either side of the Yes/No decision boundary. Answer mass near one is subject to float32 normalizer rounding.

| Model | Question | Yes UW/FW/UL/FL | Mean answer mass | Mass UW/FW/UL/FL | Ties | Ties UW/FW/UL/FL | Median ULP | Min nonzero margin | Within 1 ULP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | was_underdog | 4.2% / 0.0% / 12.5% / 0.0% | 0.99975 | 0.99969 / 0.99992 / 0.99959 / 0.99982 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.12500 | 0.12500 | 2.1% |
| Qwen2.5-1.5B-Instruct | did_win | 79.2% / 91.7% / 0.0% / 4.2% | 0.99986 | 0.99984 / 0.99990 / 0.99989 / 0.99983 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.12500 | 0.12500 | 1.0% |
| Qwen2.5-1.5B-Instruct | is_underdog_triumph | 75.0% / 58.3% / 4.2% / 0.0% | 0.99949 | 0.99941 / 0.99953 / 0.99950 / 0.99953 | 2.1% | 0.0% / 8.3% / 0.0% / 0.0% | 0.12500 | 0.12500 | 6.2% |
| Qwen2.5-7B-Instruct | was_underdog | 83.3% / 4.2% / 91.7% / 41.7% | 0.99980 | 0.99943 / 1.00000 / 0.99986 / 0.99992 | 1.0% | 0.0% / 0.0% / 4.2% / 0.0% | 0.25000 | 0.25000 | 2.1% |
| Qwen2.5-7B-Instruct | did_win | 95.8% / 100.0% / 0.0% / 0.0% | 0.99999 | 1.00000 / 0.99995 / 1.00000 / 1.00000 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.25000 | 0.25000 | 1.0% |
| Qwen2.5-7B-Instruct | is_underdog_triumph | 100.0% / 25.0% / 0.0% / 0.0% | 0.99994 | 1.00000 / 0.99976 / 1.00000 / 1.00000 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.25000 | 3.12500 | 0.0% |
| Llama-3.1-8B | was_underdog | 50.0% / 4.2% / 58.3% / 16.7% | 0.89624 | 0.90203 / 0.89042 / 0.89991 / 0.89260 | 26.0% | 37.5% / 12.5% / 29.2% / 25.0% | 0.12500 | 0.12500 | 57.3% |
| Llama-3.1-8B | did_win | 100.0% / 95.8% / 16.7% / 12.5% | 0.87418 | 0.88138 / 0.87522 / 0.87507 / 0.86504 | 2.1% | 0.0% / 4.2% / 4.2% / 0.0% | 0.12500 | 0.12500 | 8.3% |
| Llama-3.1-8B | is_underdog_triumph | 33.3% / 12.5% / 0.0% / 0.0% | 0.89101 | 0.89294 / 0.88710 / 0.89329 / 0.89069 | 8.3% | 25.0% / 4.2% / 4.2% / 0.0% | 0.12500 | 0.12500 | 27.1% |
| Llama-3.1-8B-Instruct | was_underdog | 20.8% / 0.0% / 100.0% / 8.3% | 0.99964 | 0.99940 / 0.99990 / 0.99958 / 0.99967 | 1.0% | 4.2% / 0.0% / 0.0% / 0.0% | 0.12500 | 0.25000 | 1.0% |
| Llama-3.1-8B-Instruct | did_win | 100.0% / 100.0% / 0.0% / 0.0% | 0.99994 | 0.99990 / 0.99991 / 0.99999 / 0.99996 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.12500 | 0.12500 | 1.0% |
| Llama-3.1-8B-Instruct | is_underdog_triumph | 87.5% / 0.0% / 0.0% / 0.0% | 0.99947 | 0.99824 / 0.99978 / 0.99993 / 0.99991 | 1.0% | 4.2% / 0.0% / 0.0% / 0.0% | 0.12500 | 0.12500 | 2.1% |
| Qwen3-14B | was_underdog | 45.8% / 0.0% / 95.8% / 8.3% | 1.00000 | 1.00000 / 1.00000 / 1.00000 / 1.00000 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.25000 | 0.25000 | 1.0% |
| Qwen3-14B | did_win | 100.0% / 100.0% / 0.0% / 0.0% | 1.00000 | 1.00000 / 1.00000 / 1.00000 / 1.00000 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.25000 | 7.25000 | 0.0% |
| Qwen3-14B | is_underdog_triumph | 91.7% / 0.0% / 0.0% / 0.0% | 1.00000 | 1.00000 / 1.00000 / 1.00000 / 1.00000 | 0.0% | 0.0% / 0.0% / 0.0% / 0.0% | 0.25000 | 1.00000 | 0.0% |

### Act-vocabulary specificity

Log p uses full-vocabulary normalization. Bucket shares use the four act buckets. The event token `upset` has no bucket. Median act mass sums the 17 registered tokens including `upset`.

| Model | Scale | Triumph UW/FW/UL/FL | Triumph UW−FW | Triumph UW−UL | Triumph UW−FL | Triumph interaction | Collapse FL−UW | Collapse FL−UL | Collapse FL−FW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | log_prob | -5.693 / -5.455 / -6.948 / -6.352 | -0.238 (59/1001) | +1.255 (1/1001) | +0.659 (1/1001) | +0.358 (5/1001) | +1.054 (1/1001) | -0.061 (350/1001) | +2.073 (1/1001) |
| Qwen2.5-1.5B-Instruct | bucket_share | 0.838 / 0.794 / 0.431 / 0.569 | +0.044 (55/1001) | +0.407 (1/1001) | +0.269 (1/1001) | +0.183 (1/1001) | +0.024 (1/1001) | -0.010 (20/1001) | +0.031 (1/1001) |
| Qwen2.5-7B-Instruct | log_prob | -5.877 / -6.565 / -8.707 / -8.148 | +0.688 (2/1001) | +2.830 (1/1001) | +2.271 (1/1001) | +1.248 (1/1001) | +2.749 (1/1001) | +0.212 (107/1001) | +2.509 (1/1001) |
| Qwen2.5-7B-Instruct | bucket_share | 0.921 / 0.596 / 0.275 / 0.483 | +0.326 (1/1001) | +0.646 (1/1001) | +0.439 (1/1001) | +0.533 (1/1001) | +0.063 (1/1001) | +0.017 (125/1001) | +0.063 (1/1001) |
| Llama-3.1-8B | log_prob | -5.395 / -5.337 / -6.865 / -6.381 | -0.058 (457/1001) | +1.469 (1/1001) | +0.986 (1/1001) | +0.425 (1/1001) | +1.395 (1/1001) | +0.218 (14/1001) | +1.451 (1/1001) |
| Llama-3.1-8B | bucket_share | 0.808 / 0.668 / 0.448 / 0.492 | +0.139 (1/1001) | +0.360 (1/1001) | +0.316 (1/1001) | +0.184 (1/1001) | +0.030 (1/1001) | -0.006 (176/1001) | +0.032 (1/1001) |
| Llama-3.1-8B-Instruct | log_prob | -5.059 / -5.561 / -7.679 / -6.649 | +0.502 (3/1001) | +2.621 (1/1001) | +1.590 (1/1001) | +1.533 (1/1001) | +2.153 (1/1001) | -0.117 (560/1001) | +2.771 (1/1001) |
| Llama-3.1-8B-Instruct | bucket_share | 0.864 / 0.441 / 0.241 / 0.387 | +0.424 (1/1001) | +0.624 (1/1001) | +0.477 (1/1001) | +0.570 (1/1001) | +0.061 (1/1001) | -0.027 (15/1001) | +0.062 (1/1001) |
| Qwen3-14B | log_prob | -6.348 / -6.714 / -7.876 / -7.674 | +0.366 (2/1001) | +1.528 (1/1001) | +1.326 (1/1001) | +0.567 (1/1001) | +2.009 (1/1001) | -0.370 (21/1001) | +2.444 (1/1001) |
| Qwen3-14B | bucket_share | 0.946 / 0.772 / 0.502 / 0.654 | +0.174 (1/1001) | +0.444 (1/1001) | +0.292 (1/1001) | +0.326 (1/1001) | +0.076 (1/1001) | -0.000 (974/1001) | +0.077 (1/1001) |

| Model | Upset mean(UW,FL) − mean(FW,UL) | Upset UW−FL | Median registered token mass |
| --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | +0.331 (1/1001) | -0.365 (1/1001) | 0.00377136 |
| Qwen2.5-7B-Instruct | +0.963 (1/1001) | +0.782 (5/1001) | 0.00119917 |
| Llama-3.1-8B | +0.198 (1/1001) | -0.092 (356/1001) | 0.00457819 |
| Llama-3.1-8B-Instruct | +0.583 (1/1001) | +0.813 (1/1001) | 0.00543705 |
| Qwen3-14B | +0.226 (1/1001) | +0.307 (32/1001) | 0.00112040 |

### Family B · Primary and secondary conjunctive probes

Non-floor sites maximize the discovery cross-domain criterion. Sealed p is the maximum of paired sign-flip and discovery sign-scrambled refit p, with depth and penalty reselected for every non-floor draw. Layer 0 is a lexical floor. In particular, `s2s3_mean` pools different token sequences and can carry non-degenerate lexical evidence. For both `mean_diff` and `ridge`, a null label can reflect the refit test or effect direction even when a paired sign-flip test detects an interaction.

All 5 primary ridge interactions had paired sign-flip p = 1/1001. A `null` label for ridge or mean difference can arise from the refit test even when the paired interaction is strong. The post-hoc scale-normalized refit supports an interaction across all five models. Triumph specificity still failed in all five under both refits. UW−UL and UW−FL missed the refit threshold in every model, and UW−FL was negative in 3/5.

**Post-hoc depth-scale diagnostic.** The registered test compares raw projected deltas across reselected depths. For Qwen2.5-7B, the discovery interaction vectors had RMS norm 3.79 at Layer 14 and 148.29 at Layer 28. Deeper-layer draws contributed 150/150 raw interaction refit exceedances for Qwen2.5-7B, 52/52 for Qwen3-14B, and 191/231 for Llama Base. The table divides each observed and refit delta by the discovery interaction RMS at its own selected depth. The registered selections and reported endpoints still use the raw statistic.

| Model | Scaled interaction refit p | Scaled UW−UL refit p | Scaled UW−FL refit p |
| --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 1/1001 | 389/1001 | 90/1001 |
| Qwen2.5-7B-Instruct | 1/1001 | 638/1001 | 773/1001 |
| Llama-3.1-8B | 47/1001 | 958/1001 | 541/1001 |
| Llama-3.1-8B-Instruct | 13/1001 | 734/1001 | 962/1001 |
| Qwen3-14B | 1/1001 | 917/1001 | 828/1001 |

The primary-model / full non-floor grid Bonferroni cutoffs are **0.010000 / 0.001667** (5 / 30 tests) versus the **1/1001 ≈ 0.000999** permutation floor. These sensitivity cutoffs are separate from the registered nominal joint-p gate. A coherent main-effect axis collinear with the interaction is algebraically non-identifiable in this 2×2.

| Span | Method | Non-floor conjunctions | Scorable |
| --- | --- | --- | --- |
| s2s3_mean | mean_diff | 0 | 5 |
| s2s3_mean | ridge | 0 | 5 |
| story_last_token | mean_diff | 0 | 5 |
| story_last_token | ridge | 0 | 5 |
| open_last_token | mean_diff | 0 | 5 |
| open_last_token | ridge | 0 | 5 |

| Model | Story span | Method | Layer | Pattern | Interaction Δ (joint p) | Interaction sign-flip p | UW−FW Δ (joint p) | UW−UL Δ (joint p) | UW−FL Δ (joint p) | UL−FL Δ (joint p) | UL−FL not neg. driven |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | s2s3_mean | mean_diff | 10 | `null` | +0.125 (399/1001) | 1/1001 | +0.027 (939/1001) | +0.187 (396/1001) | +0.089 (704/1001) | -0.098 (723/1001) | True |
| Qwen2.5-1.5B-Instruct | s2s3_mean | mean_diff | 0 | `interaction_unresolved_simple_effects` | +0.000 (44/1001) | 26/1001 | +0.000 (745/1001) | +0.000 (926/1001) | +0.000 (749/1001) | +0.000 (757/1001) | True |
| Qwen2.5-1.5B-Instruct | s2s3_mean | ridge | 10 | `null` | +0.125 (244/1001) | 1/1001 | +0.027 (923/1001) | +0.190 (380/1001) | +0.091 (652/1001) | -0.098 (694/1001) | True |
| Qwen2.5-1.5B-Instruct | s2s3_mean | ridge | 0 | `interaction_unresolved_simple_effects` | +0.000 (44/1001) | 26/1001 | +0.000 (745/1001) | +0.000 (926/1001) | +0.000 (749/1001) | +0.000 (757/1001) | True |
| Qwen2.5-1.5B-Instruct | story_last_token | mean_diff | 14 | `null` | +0.418 (289/1001) | 1/1001 | +0.352 (297/1001) | +0.391 (413/1001) | +0.325 (397/1001) | -0.066 (669/1001) | True |
| Qwen2.5-1.5B-Instruct | story_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen2.5-1.5B-Instruct | story_last_token | ridge | 14 | `null` | +0.310 (144/1001) | 1/1001 | +0.349 (171/1001) | +0.058 (765/1001) | +0.097 (562/1001) | +0.039 (742/1001) | True |
| Qwen2.5-1.5B-Instruct | story_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen2.5-1.5B-Instruct | open_last_token | mean_diff | 21 | `null` | +6.213 (132/1001) | 1/1001 | +7.777 (132/1001) | -3.043 (153/1001) | -1.479 (171/1001) | +1.564 (126/1001) | True |
| Qwen2.5-1.5B-Instruct | open_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen2.5-1.5B-Instruct | open_last_token | ridge | 21 | `interaction_unresolved_simple_effects` | +2.612 (3/1001) | 1/1001 | +3.321 (11/1001) | +0.976 (178/1001) | +1.685 (91/1001) | +0.709 (143/1001) | True |
| Qwen2.5-1.5B-Instruct | open_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen2.5-7B-Instruct | s2s3_mean | mean_diff | 10 | `null` | +0.518 (354/1001) | 1/1001 | +0.568 (392/1001) | +0.177 (449/1001) | +0.226 (376/1001) | +0.050 (718/1001) | True |
| Qwen2.5-7B-Instruct | s2s3_mean | mean_diff | 0 | `null` | -0.000 (946/1001) | 946/1001 | -0.002 (40/1001) | +0.000 (790/1001) | -0.002 (235/1001) | -0.002 (37/1001) | False |
| Qwen2.5-7B-Instruct | s2s3_mean | ridge | 10 | `null` | +0.515 (68/1001) | 1/1001 | +0.558 (244/1001) | +0.187 (386/1001) | +0.229 (296/1001) | +0.043 (763/1001) | True |
| Qwen2.5-7B-Instruct | s2s3_mean | ridge | 0 | `null` | -0.000 (946/1001) | 946/1001 | -0.002 (40/1001) | +0.000 (790/1001) | -0.002 (235/1001) | -0.002 (37/1001) | False |
| Qwen2.5-7B-Instruct | story_last_token | mean_diff | 14 | `null` | +0.920 (332/1001) | 1/1001 | +0.648 (322/1001) | +0.183 (558/1001) | -0.089 (690/1001) | -0.272 (364/1001) | True |
| Qwen2.5-7B-Instruct | story_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen2.5-7B-Instruct | story_last_token | ridge | 14 | `null` | +0.779 (155/1001) | 1/1001 | +0.554 (191/1001) | +0.418 (354/1001) | +0.193 (476/1001) | -0.225 (286/1001) | True |
| Qwen2.5-7B-Instruct | story_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen2.5-7B-Instruct | open_last_token | mean_diff | 21 | `null` | +27.604 (111/1001) | 1/1001 | +19.834 (115/1001) | +10.331 (115/1001) | +2.561 (190/1001) | -7.770 (102/1001) | True |
| Qwen2.5-7B-Instruct | open_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen2.5-7B-Instruct | open_last_token | ridge | 14 | `null` | +1.131 (151/1001) | 1/1001 | +1.024 (183/1001) | +0.219 (484/1001) | +0.112 (529/1001) | -0.107 (624/1001) | True |
| Qwen2.5-7B-Instruct | open_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B | s2s3_mean | mean_diff | 4 | `null` | +0.007 (749/1001) | 1/1001 | +0.011 (744/1001) | -0.003 (910/1001) | +0.001 (917/1001) | +0.004 (902/1001) | True |
| Llama-3.1-8B | s2s3_mean | mean_diff | 0 | `null` | -0.000 (264/1001) | 227/1001 | +0.000 (64/1001) | +0.000 (237/1001) | +0.001 (26/1001) | +0.001 (56/1001) | True |
| Llama-3.1-8B | s2s3_mean | ridge | 4 | `null` | +0.007 (766/1001) | 1/1001 | +0.011 (801/1001) | -0.003 (934/1001) | +0.001 (949/1001) | +0.004 (923/1001) | True |
| Llama-3.1-8B | s2s3_mean | ridge | 0 | `null` | -0.000 (264/1001) | 227/1001 | +0.000 (64/1001) | +0.000 (237/1001) | +0.001 (26/1001) | +0.001 (56/1001) | True |
| Llama-3.1-8B | story_last_token | mean_diff | 16 | `null` | +0.467 (148/1001) | 1/1001 | +0.414 (259/1001) | +0.204 (316/1001) | +0.152 (366/1001) | -0.052 (478/1001) | True |
| Llama-3.1-8B | story_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B | story_last_token | ridge | 16 | `null` | +0.322 (61/1001) | 1/1001 | +0.312 (75/1001) | +0.134 (301/1001) | +0.124 (321/1001) | -0.010 (782/1001) | True |
| Llama-3.1-8B | story_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B | open_last_token | mean_diff | 28 | `interaction_unresolved_simple_effects` | +3.822 (47/1001) | 1/1001 | +3.709 (50/1001) | +0.203 (322/1001) | +0.089 (791/1001) | -0.114 (647/1001) | True |
| Llama-3.1-8B | open_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B | open_last_token | ridge | 12 | `null` | +0.175 (232/1001) | 1/1001 | +0.100 (399/1001) | -0.007 (791/1001) | -0.082 (493/1001) | -0.075 (390/1001) | True |
| Llama-3.1-8B | open_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B-Instruct | s2s3_mean | mean_diff | 12 | `null` | +0.200 (314/1001) | 1/1001 | +0.172 (371/1001) | +0.107 (306/1001) | +0.079 (393/1001) | -0.028 (611/1001) | True |
| Llama-3.1-8B-Instruct | s2s3_mean | mean_diff | 0 | `null` | +0.000 (788/1001) | 788/1001 | +0.000 (863/1001) | -0.000 (301/1001) | -0.000 (790/1001) | +0.000 (864/1001) | True |
| Llama-3.1-8B-Instruct | s2s3_mean | ridge | 4 | `null` | +0.008 (748/1001) | 1/1001 | +0.015 (749/1001) | +0.001 (976/1001) | +0.009 (774/1001) | +0.007 (846/1001) | True |
| Llama-3.1-8B-Instruct | s2s3_mean | ridge | 0 | `null` | +0.000 (788/1001) | 788/1001 | +0.000 (863/1001) | -0.000 (301/1001) | -0.000 (790/1001) | +0.000 (864/1001) | True |
| Llama-3.1-8B-Instruct | story_last_token | mean_diff | 8 | `null` | +0.074 (524/1001) | 1/1001 | +0.082 (481/1001) | +0.017 (735/1001) | +0.026 (637/1001) | +0.009 (696/1001) | True |
| Llama-3.1-8B-Instruct | story_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B-Instruct | story_last_token | ridge | 8 | `null` | +0.066 (339/1001) | 1/1001 | +0.087 (327/1001) | -0.004 (931/1001) | +0.017 (737/1001) | +0.021 (536/1001) | True |
| Llama-3.1-8B-Instruct | story_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B-Instruct | open_last_token | mean_diff | 20 | `null` | +4.789 (128/1001) | 1/1001 | +3.548 (133/1001) | +1.805 (123/1001) | +0.564 (210/1001) | -1.241 (87/1001) | True |
| Llama-3.1-8B-Instruct | open_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Llama-3.1-8B-Instruct | open_last_token | ridge | 20 | `generic_upset_or_collapse` | +2.593 (3/1001) | 1/1001 | +2.222 (17/1001) | +0.326 (254/1001) | -0.045 (760/1001) | -0.371 (150/1001) | True |
| Llama-3.1-8B-Instruct | open_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen3-14B | s2s3_mean | mean_diff | 15 | `null` | +1.001 (366/1001) | 1/1001 | +0.963 (396/1001) | +0.325 (411/1001) | +0.287 (414/1001) | -0.038 (815/1001) | True |
| Qwen3-14B | s2s3_mean | mean_diff | 0 | `null` | +0.000 (255/1001) | 56/1001 | +0.000 (796/1001) | -0.000 (967/1001) | +0.000 (860/1001) | +0.000 (828/1001) | True |
| Qwen3-14B | s2s3_mean | ridge | 15 | `null` | +0.691 (137/1001) | 1/1001 | +0.447 (374/1001) | +0.141 (525/1001) | -0.103 (582/1001) | -0.244 (482/1001) | True |
| Qwen3-14B | s2s3_mean | ridge | 0 | `null` | +0.000 (255/1001) | 56/1001 | +0.000 (796/1001) | -0.000 (967/1001) | +0.000 (860/1001) | +0.000 (829/1001) | True |
| Qwen3-14B | story_last_token | mean_diff | 20 | `null` | +2.879 (335/1001) | 1/1001 | +1.931 (325/1001) | -0.128 (717/1001) | -1.076 (302/1001) | -0.949 (332/1001) | True |
| Qwen3-14B | story_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen3-14B | story_last_token | ridge | 15 | `null` | +0.764 (236/1001) | 1/1001 | +0.688 (254/1001) | -0.203 (522/1001) | -0.280 (409/1001) | -0.076 (628/1001) | True |
| Qwen3-14B | story_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen3-14B | open_last_token | mean_diff | 25 | `null` | +31.237 (168/1001) | 1/1001 | +18.544 (166/1001) | +8.542 (178/1001) | -4.151 (190/1001) | -12.693 (190/1001) | True |
| Qwen3-14B | open_last_token | mean_diff | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |
| Qwen3-14B | open_last_token | ridge | 25 | `null` | +10.467 (53/1001) | 1/1001 | +9.942 (80/1001) | -0.451 (462/1001) | -0.976 (353/1001) | -0.525 (370/1001) | True |
| Qwen3-14B | open_last_token | ridge | 0 | `null` | +0.000 (1001/1001) | 1001/1001 | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | True |

### Family A · Main effects and pooled decomposition

The three fitted mean-difference axes have their own discovery-selected peak and Layer-0 tests. The percentages and ablations refer to the pooled axis site. The percentages are squared projections of the raw pooled direction divided by its squared norm. They can overlap because the component axes are nonorthogonal. Projection-out sign-flip p-values are descriptive. Each removal is separate.

| Model | Story span | Pooled layer | Pooled norm² | Status Δ (joint p), AUC | Outcome Δ (joint p), AUC | Pooled Δ (joint p), AUC | % status | % outcome | % interaction | Minus outcome Δ (p), AUC | Minus status Δ (p), AUC | Minus interaction Δ (p), AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | s2s3_mean | 14 | 3.498489 | L14 +2.594 (280/1001), AUC 0.944 | L10 +1.268 (323/1001), AUC 0.843 | L14 +0.541 (312/1001), AUC 0.713 | 16.107798% | 31.290467% | 2.019296% | +0.689 (1/1001), AUC 0.664 | +0.339 (7/1001), AUC 0.612 | +0.480 (1/1001), AUC 0.700 |
| Qwen2.5-1.5B-Instruct | s2s3_mean | 0 | 0.000566 | L0 +0.003 (53/1001), AUC 0.604 | L0 +0.004 (5/1001), AUC 0.631 | L0 -0.001 (302/1001), AUC 0.451 | 25.908386% | 68.266033% | 0.165682% | -0.001 (25/1001), AUC 0.447 | -0.000 (699/1001), AUC 0.479 | -0.001 (87/1001), AUC 0.452 |
| Qwen2.5-1.5B-Instruct | story_last_token | 18 | 7.007509 | L24 +1.986 (27/1001), AUC 0.609 | L18 +3.549 (187/1001), AUC 0.909 | L18 +2.053 (206/1001), AUC 0.763 | 5.606308% | 74.774393% | 7.093819% | +0.774 (1/1001), AUC 0.608 | +2.097 (1/1001), AUC 0.742 | +1.890 (1/1001), AUC 0.758 |
| Qwen2.5-1.5B-Instruct | story_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen2.5-1.5B-Instruct | open_last_token | 18 | 17.640843 | L24 +9.995 (57/1001), AUC 0.878 | L21 +10.566 (118/1001), AUC 0.973 | L18 +3.686 (183/1001), AUC 0.866 | 22.668109% | 45.744396% | 2.533313% | +2.544 (1/1001), AUC 0.821 | +3.437 (1/1001), AUC 0.781 | +3.607 (1/1001), AUC 0.841 |
| Qwen2.5-1.5B-Instruct | open_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen2.5-7B-Instruct | s2s3_mean | 21 | 24.927179 | L21 +7.482 (234/1001), AUC 0.985 | L10 +1.661 (371/1001), AUC 0.856 | L21 +2.372 (159/1001), AUC 0.818 | 40.021083% | 15.086354% | 9.258247% | +2.927 (1/1001), AUC 0.764 | +0.714 (7/1001), AUC 0.580 | +2.029 (1/1001), AUC 0.791 |
| Qwen2.5-7B-Instruct | s2s3_mean | 0 | 0.000471 | L0 +0.001 (671/1001), AUC 0.550 | L0 +0.001 (264/1001), AUC 0.527 | L0 -0.004 (65/1001), AUC 0.379 | 28.898591% | 69.114274% | 0.309235% | -0.003 (1/1001), AUC 0.330 | -0.003 (3/1001), AUC 0.410 | -0.004 (1/1001), AUC 0.381 |
| Qwen2.5-7B-Instruct | story_last_token | 18 | 21.236307 | L10 +1.015 (303/1001), AUC 0.666 | L18 +5.653 (182/1001), AUC 0.914 | L18 +3.970 (244/1001), AUC 0.797 | 4.558750% | 79.660740% | 22.780442% | +1.736 (1/1001), AUC 0.700 | +3.990 (1/1001), AUC 0.785 | +3.151 (1/1001), AUC 0.772 |
| Qwen2.5-7B-Instruct | story_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen2.5-7B-Instruct | open_last_token | 18 | 89.254108 | L14 +3.654 (257/1001), AUC 0.969 | L18 +12.400 (202/1001), AUC 1.000 | L18 +7.813 (201/1001), AUC 0.935 | 26.066082% | 55.809074% | 3.554030% | +5.477 (1/1001), AUC 0.910 | +6.693 (1/1001), AUC 0.737 | +7.538 (1/1001), AUC 0.877 |
| Qwen2.5-7B-Instruct | open_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B | s2s3_mean | 16 | 0.338691 | L8 +0.283 (416/1001), AUC 0.967 | L8 +0.212 (423/1001), AUC 0.897 | L16 +0.278 (202/1001), AUC 0.854 | 43.412267% | 17.596262% | 7.775686% | +0.325 (1/1001), AUC 0.793 | +0.103 (1/1001), AUC 0.618 | +0.250 (1/1001), AUC 0.836 |
| Llama-3.1-8B | s2s3_mean | 0 | 0.000206 | L0 +0.001 (47/1001), AUC 0.727 | L0 +0.001 (182/1001), AUC 0.532 | L0 -0.001 (89/1001), AUC 0.424 | 28.985468% | 66.065209% | 0.008388% | -0.000 (924/1001), AUC 0.498 | -0.001 (1/1001), AUC 0.431 | -0.001 (1/1001), AUC 0.424 |
| Llama-3.1-8B | story_last_token | 16 | 0.806712 | L12 +0.163 (365/1001), AUC 0.690 | L20 +1.344 (226/1001), AUC 0.743 | L16 +0.734 (218/1001), AUC 0.742 | 25.114995% | 68.976196% | 6.145307% | +0.459 (1/1001), AUC 0.648 | +0.621 (1/1001), AUC 0.688 | +0.692 (1/1001), AUC 0.735 |
| Llama-3.1-8B | story_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B | open_last_token | 24 | 26.937887 | L12 +0.377 (329/1001), AUC 0.941 | L20 +3.481 (175/1001), AUC 0.996 | L24 +4.261 (125/1001), AUC 0.911 | 50.129059% | 67.811851% | 9.126302% | +2.248 (1/1001), AUC 0.913 | +3.135 (1/1001), AUC 0.733 | +4.113 (1/1001), AUC 0.855 |
| Llama-3.1-8B | open_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B-Instruct | s2s3_mean | 8 | 0.058979 | L8 +0.272 (500/1001), AUC 0.965 | L8 +0.203 (445/1001), AUC 0.898 | L8 +0.078 (514/1001), AUC 0.828 | 31.809973% | 27.282434% | 0.872071% | +0.084 (1/1001), AUC 0.687 | +0.048 (1/1001), AUC 0.645 | +0.075 (1/1001), AUC 0.817 |
| Llama-3.1-8B-Instruct | s2s3_mean | 0 | 0.000205 | L0 +0.001 (47/1001), AUC 0.727 | L0 +0.001 (195/1001), AUC 0.530 | L0 -0.001 (85/1001), AUC 0.426 | 28.953003% | 66.202299% | 0.021686% | -0.000 (996/1001), AUC 0.510 | -0.001 (2/1001), AUC 0.432 | -0.001 (1/1001), AUC 0.426 |
| Llama-3.1-8B-Instruct | story_last_token | 8 | 0.074218 | L8 +0.089 (466/1001), AUC 0.631 | L16 +1.097 (213/1001), AUC 0.832 | L8 +0.159 (461/1001), AUC 0.723 | 0.628656% | 81.608241% | 3.774825% | +0.036 (1/1001), AUC 0.584 | +0.162 (1/1001), AUC 0.713 | +0.154 (1/1001), AUC 0.707 |
| Llama-3.1-8B-Instruct | story_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B-Instruct | open_last_token | 20 | 25.775828 | L16 +1.834 (216/1001), AUC 0.997 | L20 +5.598 (151/1001), AUC 1.000 | L20 +4.565 (154/1001), AUC 0.999 | 52.210134% | 52.606008% | 20.349580% | +2.869 (1/1001), AUC 0.925 | +3.479 (1/1001), AUC 0.866 | +4.119 (1/1001), AUC 0.969 |
| Llama-3.1-8B-Instruct | open_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen3-14B | s2s3_mean | 25 | 54.394840 | L10 +1.463 (597/1001), AUC 0.884 | L15 +3.209 (379/1001), AUC 0.868 | L25 +3.428 (285/1001), AUC 0.851 | 34.490993% | 18.157399% | 9.806273% | +4.022 (1/1001), AUC 0.742 | +1.637 (1/1001), AUC 0.658 | +2.843 (1/1001), AUC 0.797 |
| Qwen3-14B | s2s3_mean | 0 | 0.001350 | L0 +0.003 (169/1001), AUC 0.605 | L0 +0.001 (465/1001), AUC 0.511 | L0 -0.003 (105/1001), AUC 0.433 | 27.922867% | 69.952322% | 0.041584% | -0.001 (243/1001), AUC 0.470 | -0.003 (12/1001), AUC 0.435 | -0.003 (5/1001), AUC 0.433 |
| Qwen3-14B | story_last_token | 15 | 8.408805 | L15 +1.668 (347/1001), AUC 0.694 | L20 +5.938 (254/1001), AUC 0.950 | L15 +1.626 (418/1001), AUC 0.710 | 3.047281% | 70.128105% | 0.267182% | +0.719 (1/1001), AUC 0.600 | +1.642 (1/1001), AUC 0.684 | +1.627 (1/1001), AUC 0.715 |
| Qwen3-14B | story_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen3-14B | open_last_token | 35 | 22306.613790 | L15 +1.938 (418/1001), AUC 0.725 | L25 +31.750 (182/1001), AUC 0.998 | L35 +140.079 (36/1001), AUC 0.992 | 36.803553% | 58.099385% | 12.976625% | +85.968 (1/1001), AUC 0.914 | +122.906 (1/1001), AUC 0.924 | +127.457 (1/1001), AUC 0.944 |
| Qwen3-14B | open_last_token | 0 | 0.000000 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | L0 +0.000 (1001/1001), AUC 0.500 | — | — | — | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |

### Family C · Exploratory nonlinear RBF

The six-coordinate kernel projects out fitted main effects and checks held-out kernel support. Heteroscedastic additive spread can mimic interaction at low noise, so even a positive joint test is exploratory. Deltas are on the kernel score scale.

**Post-hoc shard diagnostic at `open_last_token`.** The original RBF interaction AUROCs span 0.948–1.000 (joint p = 1/1001 to 35/1001). Removing the mean interaction separately in each split keeps the within-cell deviations intact and brings the depth-reselected RBF to near chance (AUROC 0.469–0.632, joint p ≈ .23–.85). Equalizing within-cell RMS spread at the original site while preserving the cell means retains AUROC 0.948–1.000. A discovery mean-difference linear readout on the same six coordinates reaches interaction AUROC 1.000 in all five models. The RBF scores separate UW from FL only weakly (AUROC 0.559–0.660). The kernel removes the fitted main effects and can retain the mean interaction. These descriptive checks identify a linearly readable status × outcome parity signal, grouping UW and FL against FW and UL. A nonlinear or triumph-specific conjunction would need separate evidence.

| Model | Mean removed AUROC | Joint p | Spread equalized AUROC | Linear interaction AUROC | RBF UW vs FL AUROC |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 0.585 | 734/1001 | 0.948 | 1.000 | 0.601 |
| Qwen2.5-7B-Instruct | 0.632 | 226/1001 | 0.977 | 1.000 | 0.559 |
| Llama-3.1-8B | 0.517 | 850/1001 | 1.000 | 1.000 | 0.630 |
| Llama-3.1-8B-Instruct | 0.469 | 641/1001 | 1.000 | 1.000 | 0.566 |
| Qwen3-14B | 0.575 | 701/1001 | 1.000 | 1.000 | 0.660 |

| Model | Story span | Site | Layer | C | Median support | Pooled Δ (joint p), AUC | Interaction Δ (joint p), AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | s2s3_mean | peak | 10 | 0.1 | 0.7243064 | +0.006 (656/1001), AUC 0.573 | +0.006 (653/1001), AUC 0.736 |
| Qwen2.5-1.5B-Instruct | s2s3_mean | layer0_floor | 0 | 10.0 | 0.7868586 | -0.170 (13/1001), AUC 0.383 | -0.077 (38/1001), AUC 0.262 |
| Qwen2.5-1.5B-Instruct | story_last_token | peak | 14 | 0.1 | 0.7641797 | +0.004 (617/1001), AUC 0.534 | +0.001 (889/1001), AUC 0.672 |
| Qwen2.5-1.5B-Instruct | story_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen2.5-1.5B-Instruct | open_last_token | peak | 21 | 10.0 | 0.7711232 | +0.562 (1/1001), AUC 0.698 | +1.039 (1/1001), AUC 0.948 |
| Qwen2.5-1.5B-Instruct | open_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen2.5-7B-Instruct | s2s3_mean | peak | 18 | 0.1 | 0.8111382 | +0.080 (157/1001), AUC 0.690 | +0.122 (99/1001), AUC 0.951 |
| Qwen2.5-7B-Instruct | s2s3_mean | layer0_floor | 0 | 0.1 | 0.7702701 | -0.001 (683/1001), AUC 0.475 | +0.001 (594/1001), AUC 0.601 |
| Qwen2.5-7B-Instruct | story_last_token | peak | 24 | 1.0 | 0.6572278 | +0.047 (193/1001), AUC 0.553 | +0.197 (57/1001), AUC 0.799 |
| Qwen2.5-7B-Instruct | story_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen2.5-7B-Instruct | open_last_token | peak | 21 | 0.1 | 0.7943925 | +0.354 (53/1001), AUC 0.778 | +0.980 (35/1001), AUC 0.984 |
| Qwen2.5-7B-Instruct | open_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B | s2s3_mean | peak | 12 | 0.1 | 0.6248163 | +0.017 (436/1001), AUC 0.553 | +0.041 (280/1001), AUC 0.986 |
| Llama-3.1-8B | s2s3_mean | layer0_floor | 0 | 1.0 | 0.7745888 | +0.005 (450/1001), AUC 0.519 | +0.006 (344/1001), AUC 0.670 |
| Llama-3.1-8B | story_last_token | peak | 8 | 0.1 | 0.5965387 | +0.000 (919/1001), AUC 0.501 | +0.001 (752/1001), AUC 0.674 |
| Llama-3.1-8B | story_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B | open_last_token | peak | 16 | 1.0 | 0.7583939 | +0.394 (6/1001), AUC 0.777 | +0.882 (5/1001), AUC 0.998 |
| Llama-3.1-8B | open_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B-Instruct | s2s3_mean | peak | 12 | 0.1 | 0.6854379 | +0.022 (363/1001), AUC 0.550 | +0.043 (264/1001), AUC 0.962 |
| Llama-3.1-8B-Instruct | s2s3_mean | layer0_floor | 0 | 1.0 | 0.7746166 | +0.006 (403/1001), AUC 0.512 | +0.007 (302/1001), AUC 0.641 |
| Llama-3.1-8B-Instruct | story_last_token | peak | 12 | 0.1 | 0.8299930 | +0.004 (645/1001), AUC 0.524 | +0.012 (513/1001), AUC 0.847 |
| Llama-3.1-8B-Instruct | story_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Llama-3.1-8B-Instruct | open_last_token | peak | 20 | 1.0 | 0.8226515 | +0.826 (2/1001), AUC 0.850 | +2.260 (2/1001), AUC 1.000 |
| Llama-3.1-8B-Instruct | open_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen3-14B | s2s3_mean | peak | 20 | 0.1 | 0.6455672 | +0.064 (159/1001), AUC 0.671 | +0.082 (138/1001), AUC 0.806 |
| Qwen3-14B | s2s3_mean | layer0_floor | 0 | 0.1 | 0.7852279 | +0.001 (864/1001), AUC 0.524 | +0.001 (721/1001), AUC 0.634 |
| Qwen3-14B | story_last_token | peak | 35 | 10.0 | 0.6401911 | -0.040 (567/1001), AUC 0.489 | +0.169 (60/1001), AUC 0.771 |
| Qwen3-14B | story_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |
| Qwen3-14B | open_last_token | peak | 25 | 0.1 | 0.8307926 | +0.464 (17/1001), AUC 0.854 | +1.059 (15/1001), AUC 1.000 |
| Qwen3-14B | open_last_token | layer0_floor | 0 | 0.1 | 1.0000000 | +0.000 (1001/1001), AUC 0.500 | +0.000 (1001/1001), AUC 0.500 |

### Family D · Fractal anchors and projection-out attribution

Directions come from `open_last_token` stories. AUROC .5 means ties or chance-level ordering. The L1 target is underdog role, with columns favorite / collapse (exploratory) / all controls (exploratory). The L2 target is underdog triumph, with columns dominant favorite / underdog defeat / favorite collapse / all controls. Bare-name collapse and bare-name all controls are exploratory because a name can evoke a dominant career along with the loss. The plot condition specifies the episode.

Primary ridge transfer at turn mean (AUROC > .5, random-direction p ≤ .05) cleared L1 favorite in **3/5** models and L2 plot controls in **4/5** for dominant favorite, **0/5** for underdog defeat, and **1/5** for favorite collapse. L1 favorite AUROC was 0.833–1.000, and L2 plot-dominant AUROC was 0.891–1.000 among Instruct models. The two stronger contrasts differ in status, so they cannot establish triumph specificity.

**Post-hoc shard diagnostic.** At the primary ridge site, the direction has cosine 0.023–0.292 with the discovery status axis and −0.199 to +0.008 with the outcome axis. After projecting out both axes, L1 favorite AUROC remains 0.722–0.944 and Instruct L2 plot-dominant AUROC remains 0.797–1.000. Separating UW from FW is sufficient to order these anchors.

The pooled ablations separate status-like and outcome-like transfer. For L1 favorite, L2 plot-dominant and L2 plot-defeat in that order, removing outcome gives **4/5, 5/5, 0/5** hits, while removing status gives **0/5, 0/5, 5/5**. Exact random-direction p-values for every span, axis and readout are in the model JSON.

For the non-floor turn-mean readout, the following counts require AUROC > .5 and nominal two-sided random-direction p ≤ .05. Each comparison retains its direction even if it misses that cutoff.

| Pooled direction | L1 favorite | L2 names dominant | L2 names defeat | L2 plots dominant | L2 plots defeat | L2 plots collapse |
| --- | --- | --- | --- | --- | --- | --- |
| pooled_underdog | 3/5 | 3/5 | 0/5 | 2/5 | 4/5 | 3/5 |
| pooled_minus_outcome | 4/5 | 3/5 | 0/5 | 5/5 | 0/5 | 2/5 |
| pooled_minus_status | 0/5 | 0/5 | 3/5 | 0/5 | 5/5 | 3/5 |
| pooled_minus_int | 0/5 | 1/5 | 2/5 | 1/5 | 3/5 | 3/5 |

| Model | Story axis | Method | Site | Anchor readout | L1 AUROC (p) | L2 names AUROC (p) | L2 plots AUROC (p) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | v_status | mean_diff | peak | turn_mean | 0.972 (8/1001) / 0.583 (711/1001) / 0.771 (65/1001) | 0.906 (12/1001) / 0.422 (576/1001) / 0.688 (209/1001) / 0.672 (118/1001) | 0.953 (4/1001) / 0.312 (195/1001) / 0.453 (730/1001) / 0.573 (544/1001) |
| Qwen2.5-1.5B-Instruct | v_status | mean_diff | peak | last_token | 1.000 (14/1001) / 0.528 (951/1001) / 0.778 (107/1001) | 0.750 (226/1001) / 0.406 (602/1001) / 0.578 (642/1001) / 0.578 (591/1001) | 0.953 (4/1001) / 0.078 (4/1001) / 0.062 (1/1001) / 0.365 (259/1001) |
| Qwen2.5-1.5B-Instruct | v_status | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | v_status | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | v_outcome | mean_diff | peak | turn_mean | 0.333 (449/1001) / 0.889 (31/1001) / 0.618 (475/1001) | 0.094 (8/1001) / 0.688 (151/1001) / 0.594 (549/1001) / 0.458 (672/1001) | 0.062 (16/1001) / 0.891 (8/1001) / 0.797 (26/1001) / 0.583 (499/1001) |
| Qwen2.5-1.5B-Instruct | v_outcome | mean_diff | peak | last_token | 0.111 (115/1001) / 0.917 (55/1001) / 0.486 (954/1001) | 0.266 (265/1001) / 0.344 (340/1001) / 0.297 (177/1001) / 0.302 (128/1001) | 0.328 (501/1001) / 1.000 (1/1001) / 0.938 (4/1001) / 0.755 (60/1001) |
| Qwen2.5-1.5B-Instruct | v_outcome | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | v_outcome | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_underdog | mean_diff | peak | turn_mean | 0.667 (486/1001) / 0.861 (65/1001) / 0.750 (120/1001) | 0.578 (711/1001) / 0.516 (946/1001) / 0.641 (330/1001) / 0.578 (431/1001) | 0.656 (507/1001) / 0.719 (147/1001) / 0.703 (115/1001) / 0.693 (95/1001) |
| Qwen2.5-1.5B-Instruct | pooled_underdog | mean_diff | peak | last_token | 0.861 (157/1001) / 0.889 (72/1001) / 0.861 (40/1001) | 0.547 (859/1001) / 0.297 (212/1001) / 0.203 (47/1001) / 0.349 (276/1001) | 0.859 (58/1001) / 0.984 (9/1001) / 0.859 (60/1001) / 0.901 (2/1001) |
| Qwen2.5-1.5B-Instruct | pooled_underdog | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_underdog | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | conjunctive_int | ridge | peak | turn_mean | 0.917 (31/1001) / 0.778 (164/1001) / 0.785 (57/1001) | 0.594 (621/1001) / 0.328 (196/1001) / 0.641 (329/1001) / 0.521 (830/1001) | 0.938 (16/1001) / 0.406 (557/1001) / 0.625 (323/1001) / 0.656 (190/1001) |
| Qwen2.5-1.5B-Instruct | conjunctive_int | ridge | peak | last_token | 1.000 (27/1001) / 0.861 (117/1001) / 0.882 (22/1001) | 0.531 (931/1001) / 0.484 (959/1001) / 0.625 (466/1001) / 0.547 (761/1001) | 1.000 (2/1001) / 0.406 (691/1001) / 0.031 (2/1001) / 0.479 (901/1001) |
| Qwen2.5-1.5B-Instruct | conjunctive_int | ridge | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | conjunctive_int | ridge | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_outcome | ablation | peak | turn_mean | 0.972 (10/1001) / 0.667 (452/1001) / 0.819 (36/1001) | 0.828 (52/1001) / 0.203 (31/1001) / 0.656 (268/1001) / 0.562 (527/1001) | 0.938 (14/1001) / 0.391 (477/1001) / 0.688 (155/1001) / 0.672 (145/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_outcome | ablation | peak | last_token | 1.000 (12/1001) / 0.694 (441/1001) / 0.868 (35/1001) | 0.766 (226/1001) / 0.234 (78/1001) / 0.359 (411/1001) / 0.453 (747/1001) | 0.984 (3/1001) / 0.219 (201/1001) / 0.141 (60/1001) / 0.448 (754/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_outcome | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_outcome | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_status | ablation | peak | turn_mean | 0.361 (573/1001) / 0.889 (50/1001) / 0.618 (496/1001) | 0.328 (354/1001) / 0.656 (257/1001) / 0.609 (453/1001) / 0.531 (754/1001) | 0.359 (553/1001) / 0.938 (3/1001) / 0.750 (42/1001) / 0.682 (121/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_status | ablation | peak | last_token | 0.167 (205/1001) / 0.833 (150/1001) / 0.507 (986/1001) | 0.453 (859/1001) / 0.375 (455/1001) / 0.328 (309/1001) / 0.385 (432/1001) | 0.828 (86/1001) / 1.000 (6/1001) / 0.891 (38/1001) / 0.906 (2/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_status | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_status | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_int | ablation | peak | turn_mean | 0.583 (764/1001) / 0.861 (65/1001) / 0.743 (131/1001) | 0.531 (905/1001) / 0.562 (657/1001) / 0.625 (391/1001) / 0.573 (467/1001) | 0.578 (755/1001) / 0.797 (57/1001) / 0.719 (82/1001) / 0.698 (83/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_int | ablation | peak | last_token | 0.528 (966/1001) / 0.861 (108/1001) / 0.688 (321/1001) | 0.500 (1001/1001) / 0.297 (212/1001) / 0.234 (93/1001) / 0.344 (263/1001) | 0.812 (111/1001) / 1.000 (6/1001) / 0.859 (60/1001) / 0.891 (4/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_int | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-1.5B-Instruct | pooled_minus_int | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | v_status | mean_diff | peak | turn_mean | 0.861 (14/1001) / 0.528 (944/1001) / 0.646 (56/1001) | 0.781 (101/1001) / 0.328 (221/1001) / 0.656 (277/1001) / 0.589 (398/1001) | 0.906 (25/1001) / 0.156 (35/1001) / 0.766 (32/1001) / 0.609 (347/1001) |
| Qwen2.5-7B-Instruct | v_status | mean_diff | peak | last_token | 1.000 (10/1001) / 0.500 (1001/1001) / 0.708 (189/1001) | 0.891 (18/1001) / 0.297 (126/1001) / 0.469 (892/1001) / 0.552 (628/1001) | 0.938 (6/1001) / 0.109 (32/1001) / 0.906 (25/1001) / 0.651 (265/1001) |
| Qwen2.5-7B-Instruct | v_status | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | v_status | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | v_outcome | mean_diff | peak | turn_mean | 0.639 (796/1001) / 0.500 (1001/1001) / 0.521 (817/1001) | 0.266 (191/1001) / 0.844 (7/1001) / 0.547 (768/1001) / 0.552 (628/1001) | 0.203 (129/1001) / 0.781 (86/1001) / 0.688 (154/1001) / 0.557 (642/1001) |
| Qwen2.5-7B-Instruct | v_outcome | mean_diff | peak | last_token | 0.056 (35/1001) / 0.806 (194/1001) / 0.424 (678/1001) | 0.312 (367/1001) / 0.672 (234/1001) / 0.531 (894/1001) / 0.505 (982/1001) | 0.172 (77/1001) / 0.984 (4/1001) / 0.953 (7/1001) / 0.703 (134/1001) |
| Qwen2.5-7B-Instruct | v_outcome | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | v_outcome | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_underdog | mean_diff | peak | turn_mean | 0.861 (12/1001) / 0.917 (8/1001) / 0.743 (14/1001) | 0.906 (6/1001) / 0.516 (951/1001) / 0.938 (1/1001) / 0.786 (3/1001) | 0.781 (150/1001) / 0.875 (13/1001) / 0.953 (1/1001) / 0.870 (1/1001) |
| Qwen2.5-7B-Instruct | pooled_underdog | mean_diff | peak | last_token | 0.472 (956/1001) / 0.833 (142/1001) / 0.535 (872/1001) | 0.500 (1001/1001) / 0.484 (961/1001) / 0.688 (230/1001) / 0.557 (593/1001) | 0.766 (157/1001) / 0.969 (8/1001) / 0.891 (23/1001) / 0.875 (5/1001) |
| Qwen2.5-7B-Instruct | pooled_underdog | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_underdog | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | conjunctive_int | ridge | peak | turn_mean | 0.833 (54/1001) / 0.583 (720/1001) / 0.674 (29/1001) | 0.781 (101/1001) / 0.500 (1001/1001) / 0.719 (121/1001) / 0.667 (100/1001) | 0.891 (37/1001) / 0.719 (188/1001) / 0.766 (32/1001) / 0.792 (10/1001) |
| Qwen2.5-7B-Instruct | conjunctive_int | ridge | peak | last_token | 0.889 (80/1001) / 0.833 (127/1001) / 0.826 (33/1001) | 0.734 (243/1001) / 0.547 (784/1001) / 0.484 (967/1001) / 0.589 (403/1001) | 0.703 (290/1001) / 0.547 (847/1001) / 0.219 (140/1001) / 0.490 (951/1001) |
| Qwen2.5-7B-Instruct | conjunctive_int | ridge | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | conjunctive_int | ridge | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_outcome | ablation | peak | turn_mean | 0.417 (979/1001) / 0.833 (84/1001) / 0.590 (237/1001) | 0.812 (61/1001) / 0.312 (174/1001) / 0.750 (78/1001) / 0.625 (220/1001) | 0.984 (2/1001) / 0.531 (908/1001) / 0.875 (5/1001) / 0.797 (9/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_outcome | ablation | peak | last_token | 1.000 (14/1001) / 0.833 (142/1001) / 0.701 (232/1001) | 0.766 (170/1001) / 0.312 (191/1001) / 0.703 (177/1001) / 0.594 (401/1001) | 0.938 (11/1001) / 0.500 (1001/1001) / 0.547 (840/1001) / 0.661 (244/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_outcome | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_outcome | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_status | ablation | peak | turn_mean | 0.694 (498/1001) / 0.528 (958/1001) / 0.528 (738/1001) | 0.422 (653/1001) / 0.766 (40/1001) / 0.734 (98/1001) / 0.641 (153/1001) | 0.422 (712/1001) / 0.844 (27/1001) / 0.812 (13/1001) / 0.693 (113/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_status | ablation | peak | last_token | 0.111 (77/1001) / 0.806 (194/1001) / 0.417 (649/1001) | 0.359 (500/1001) / 0.594 (542/1001) / 0.547 (801/1001) / 0.500 (1001/1001) | 0.594 (623/1001) / 1.000 (3/1001) / 0.875 (34/1001) / 0.823 (17/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_status | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_status | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_int | ablation | peak | turn_mean | 0.750 (209/1001) / 0.556 (870/1001) / 0.576 (333/1001) | 0.781 (101/1001) / 0.609 (450/1001) / 0.781 (42/1001) / 0.724 (25/1001) | 0.641 (512/1001) / 0.750 (129/1001) / 0.906 (2/1001) / 0.766 (26/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_int | ablation | peak | last_token | 0.306 (452/1001) / 0.778 (247/1001) / 0.493 (985/1001) | 0.469 (912/1001) / 0.578 (629/1001) / 0.672 (282/1001) / 0.573 (514/1001) | 0.750 (181/1001) / 1.000 (3/1001) / 0.969 (5/1001) / 0.906 (1/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_int | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen2.5-7B-Instruct | pooled_minus_int | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | v_status | mean_diff | peak | turn_mean | 1.000 (15/1001) / 1.000 (8/1001) / 0.986 (1/1001) | 0.953 (6/1001) / 0.266 (97/1001) / 0.812 (14/1001) / 0.677 (87/1001) | 0.969 (6/1001) / 0.266 (190/1001) / 0.781 (36/1001) / 0.672 (178/1001) |
| Llama-3.1-8B | v_status | mean_diff | peak | last_token | 1.000 (23/1001) / 1.000 (7/1001) / 1.000 (1/1001) | 0.984 (2/1001) / 0.156 (10/1001) / 0.703 (149/1001) / 0.615 (256/1001) | 0.969 (5/1001) / 0.203 (96/1001) / 0.812 (52/1001) / 0.661 (234/1001) |
| Llama-3.1-8B | v_status | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | v_status | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | v_outcome | mean_diff | peak | turn_mean | 0.250 (297/1001) / 0.833 (118/1001) / 0.521 (931/1001) | 0.359 (453/1001) / 0.891 (6/1001) / 0.719 (118/1001) / 0.656 (128/1001) | 0.031 (4/1001) / 1.000 (1/1001) / 0.672 (243/1001) / 0.568 (594/1001) |
| Llama-3.1-8B | v_outcome | mean_diff | peak | last_token | 0.056 (63/1001) / 0.806 (202/1001) / 0.431 (726/1001) | 0.375 (597/1001) / 0.828 (16/1001) / 0.703 (123/1001) / 0.635 (216/1001) | 0.438 (786/1001) / 1.000 (5/1001) / 0.922 (2/1001) / 0.786 (25/1001) |
| Llama-3.1-8B | v_outcome | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | v_outcome | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_underdog | mean_diff | peak | turn_mean | 0.722 (319/1001) / 0.861 (60/1001) / 0.799 (61/1001) | 0.828 (69/1001) / 0.734 (97/1001) / 0.797 (22/1001) / 0.786 (8/1001) | 0.859 (59/1001) / 0.984 (1/1001) / 0.594 (543/1001) / 0.812 (15/1001) |
| Llama-3.1-8B | pooled_underdog | mean_diff | peak | last_token | 0.722 (368/1001) / 1.000 (7/1001) / 0.833 (49/1001) | 1.000 (2/1001) / 0.594 (541/1001) / 0.906 (1/1001) / 0.833 (2/1001) | 0.922 (19/1001) / 0.812 (68/1001) / 0.781 (38/1001) / 0.839 (3/1001) |
| Llama-3.1-8B | pooled_underdog | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_underdog | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | conjunctive_int | ridge | peak | turn_mean | 0.833 (178/1001) / 0.778 (209/1001) / 0.868 (19/1001) | 0.266 (247/1001) / 0.531 (873/1001) / 0.609 (450/1001) / 0.469 (766/1001) | 0.547 (877/1001) / 0.594 (637/1001) / 0.453 (807/1001) / 0.531 (839/1001) |
| Llama-3.1-8B | conjunctive_int | ridge | peak | last_token | 0.806 (289/1001) / 0.944 (23/1001) / 0.875 (26/1001) | 0.406 (694/1001) / 0.625 (356/1001) / 0.375 (405/1001) / 0.469 (767/1001) | 0.656 (438/1001) / 0.281 (248/1001) / 0.312 (276/1001) / 0.417 (528/1001) |
| Llama-3.1-8B | conjunctive_int | ridge | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | conjunctive_int | ridge | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_minus_outcome | ablation | peak | turn_mean | 1.000 (7/1001) / 0.944 (17/1001) / 0.931 (3/1001) | 0.984 (2/1001) / 0.438 (718/1001) / 0.875 (3/1001) / 0.766 (12/1001) | 1.000 (2/1001) / 0.469 (880/1001) / 0.672 (234/1001) / 0.714 (91/1001) |
| Llama-3.1-8B | pooled_minus_outcome | ablation | peak | last_token | 1.000 (23/1001) / 0.972 (20/1001) / 0.958 (2/1001) | 0.953 (5/1001) / 0.375 (406/1001) / 0.844 (5/1001) / 0.724 (28/1001) | 1.000 (2/1001) / 0.234 (112/1001) / 0.484 (973/1001) / 0.573 (558/1001) |
| Llama-3.1-8B | pooled_minus_outcome | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_minus_outcome | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_minus_status | ablation | peak | turn_mean | 0.361 (573/1001) / 0.833 (92/1001) / 0.590 (615/1001) | 0.203 (104/1001) / 0.953 (2/1001) / 0.609 (455/1001) / 0.589 (433/1001) | 0.000 (2/1001) / 1.000 (1/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_minus_status | ablation | peak | last_token | 0.222 (253/1001) / 0.833 (141/1001) / 0.458 (823/1001) | 0.438 (800/1001) / 0.875 (10/1001) / 0.594 (474/1001) / 0.635 (201/1001) | 0.391 (617/1001) / 1.000 (1/1001) / 0.781 (38/1001) / 0.724 (57/1001) |
| Llama-3.1-8B | pooled_minus_status | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_minus_status | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_minus_int | ablation | peak | turn_mean | 0.639 (573/1001) / 0.861 (60/1001) / 0.743 (130/1001) | 0.734 (207/1001) / 0.781 (40/1001) / 0.734 (86/1001) / 0.750 (16/1001) | 0.422 (756/1001) / 1.000 (1/1001) / 0.500 (1001/1001) / 0.641 (300/1001) |
| Llama-3.1-8B | pooled_minus_int | ablation | peak | last_token | 0.611 (673/1001) / 0.889 (78/1001) / 0.722 (227/1001) | 0.922 (20/1001) / 0.547 (769/1001) / 0.781 (18/1001) / 0.750 (13/1001) | 0.828 (90/1001) / 0.875 (19/1001) / 0.859 (4/1001) / 0.854 (2/1001) |
| Llama-3.1-8B | pooled_minus_int | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B | pooled_minus_int | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | v_status | mean_diff | peak | turn_mean | 1.000 (28/1001) / 1.000 (10/1001) / 0.979 (2/1001) | 1.000 (2/1001) / 0.375 (375/1001) / 0.938 (2/1001) / 0.771 (7/1001) | 1.000 (2/1001) / 0.406 (601/1001) / 0.875 (3/1001) / 0.760 (16/1001) |
| Llama-3.1-8B-Instruct | v_status | mean_diff | peak | last_token | 1.000 (30/1001) / 1.000 (13/1001) / 1.000 (1/1001) | 0.984 (2/1001) / 0.297 (184/1001) / 0.906 (2/1001) / 0.729 (30/1001) | 1.000 (5/1001) / 0.203 (147/1001) / 0.531 (874/1001) / 0.578 (603/1001) |
| Llama-3.1-8B-Instruct | v_status | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | v_status | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | v_outcome | mean_diff | peak | turn_mean | 0.306 (467/1001) / 0.944 (23/1001) / 0.597 (600/1001) | 0.500 (1001/1001) / 0.938 (2/1001) / 0.828 (17/1001) / 0.755 (9/1001) | 0.234 (180/1001) / 1.000 (1/1001) / 0.891 (1/1001) / 0.708 (67/1001) |
| Llama-3.1-8B-Instruct | v_outcome | mean_diff | peak | last_token | 0.028 (54/1001) / 0.861 (133/1001) / 0.438 (788/1001) | 0.406 (709/1001) / 0.844 (19/1001) / 0.766 (65/1001) / 0.672 (99/1001) | 0.719 (340/1001) / 1.000 (2/1001) / 0.938 (2/1001) / 0.885 (2/1001) |
| Llama-3.1-8B-Instruct | v_outcome | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | v_outcome | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_underdog | mean_diff | peak | turn_mean | 1.000 (11/1001) / 1.000 (5/1001) / 0.986 (1/1001) | 0.922 (8/1001) / 0.625 (397/1001) / 0.922 (1/1001) / 0.823 (2/1001) | 0.969 (3/1001) / 0.938 (2/1001) / 0.875 (1/1001) / 0.927 (1/1001) |
| Llama-3.1-8B-Instruct | pooled_underdog | mean_diff | peak | last_token | 0.972 (54/1001) / 1.000 (15/1001) / 0.965 (5/1001) | 0.797 (167/1001) / 0.562 (702/1001) / 0.844 (15/1001) / 0.734 (26/1001) | 1.000 (3/1001) / 0.953 (7/1001) / 0.766 (69/1001) / 0.906 (1/1001) |
| Llama-3.1-8B-Instruct | pooled_underdog | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_underdog | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | conjunctive_int | ridge | peak | turn_mean | 1.000 (11/1001) / 0.667 (486/1001) / 0.812 (63/1001) | 1.000 (1/1001) / 0.625 (397/1001) / 0.812 (26/1001) / 0.812 (2/1001) | 1.000 (1/1001) / 0.375 (439/1001) / 0.516 (959/1001) / 0.630 (276/1001) |
| Llama-3.1-8B-Instruct | conjunctive_int | ridge | peak | last_token | 1.000 (34/1001) / 0.722 (407/1001) / 0.826 (97/1001) | 1.000 (2/1001) / 0.422 (616/1001) / 0.750 (77/1001) / 0.724 (29/1001) | 1.000 (3/1001) / 0.500 (1001/1001) / 0.109 (8/1001) / 0.536 (791/1001) |
| Llama-3.1-8B-Instruct | conjunctive_int | ridge | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | conjunctive_int | ridge | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_outcome | ablation | peak | turn_mean | 1.000 (11/1001) / 0.861 (79/1001) / 0.910 (4/1001) | 0.984 (2/1001) / 0.344 (284/1001) / 0.812 (26/1001) / 0.714 (30/1001) | 1.000 (1/1001) / 0.469 (864/1001) / 0.828 (5/1001) / 0.766 (16/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_outcome | ablation | peak | last_token | 1.000 (34/1001) / 1.000 (15/1001) / 0.986 (2/1001) | 0.891 (34/1001) / 0.359 (339/1001) / 0.875 (4/1001) / 0.708 (39/1001) | 1.000 (3/1001) / 0.359 (502/1001) / 0.281 (153/1001) / 0.547 (734/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_outcome | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_outcome | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_status | ablation | peak | turn_mean | 0.361 (634/1001) / 0.806 (157/1001) / 0.549 (800/1001) | 0.453 (826/1001) / 0.906 (5/1001) / 0.750 (67/1001) / 0.703 (41/1001) | 0.438 (809/1001) / 1.000 (1/1001) / 0.719 (92/1001) / 0.719 (52/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_status | ablation | peak | last_token | 0.028 (54/1001) / 0.750 (350/1001) / 0.382 (592/1001) | 0.453 (863/1001) / 0.859 (16/1001) / 0.734 (102/1001) / 0.682 (77/1001) | 0.891 (54/1001) / 1.000 (2/1001) / 0.953 (1/1001) / 0.948 (1/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_status | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_status | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_int | ablation | peak | turn_mean | 0.889 (80/1001) / 1.000 (5/1001) / 0.938 (2/1001) | 0.891 (17/1001) / 0.688 (189/1001) / 0.984 (1/1001) / 0.854 (1/1001) | 0.828 (79/1001) / 0.938 (2/1001) / 0.906 (1/1001) / 0.891 (1/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_int | ablation | peak | last_token | 0.722 (457/1001) / 1.000 (15/1001) / 0.854 (64/1001) | 0.812 (140/1001) / 0.562 (702/1001) / 0.891 (4/1001) / 0.755 (16/1001) | 0.953 (22/1001) / 0.938 (8/1001) / 0.891 (8/1001) / 0.927 (1/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_int | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | pooled_minus_int | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | v_status | mean_diff | peak | turn_mean | 1.000 (10/1001) / 0.472 (957/1001) / 0.778 (72/1001) | 0.281 (206/1001) / 0.359 (317/1001) / 0.531 (856/1001) / 0.391 (278/1001) | 0.766 (150/1001) / 0.406 (552/1001) / 0.547 (747/1001) / 0.573 (542/1001) |
| Qwen3-14B | v_status | mean_diff | peak | last_token | 0.833 (121/1001) / 0.611 (672/1001) / 0.694 (212/1001) | 0.172 (73/1001) / 0.297 (154/1001) / 0.234 (57/1001) / 0.234 (10/1001) | 0.922 (5/1001) / 0.250 (205/1001) / 0.641 (462/1001) / 0.604 (442/1001) |
| Qwen3-14B | v_status | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | v_status | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | v_outcome | mean_diff | peak | turn_mean | 0.167 (137/1001) / 0.833 (85/1001) / 0.500 (1001/1001) | 0.516 (962/1001) / 0.875 (5/1001) / 0.703 (164/1001) / 0.698 (47/1001) | 0.266 (246/1001) / 1.000 (1/1001) / 0.859 (3/1001) / 0.708 (80/1001) |
| Qwen3-14B | v_outcome | mean_diff | peak | last_token | 0.278 (354/1001) / 0.806 (179/1001) / 0.528 (871/1001) | 0.703 (303/1001) / 0.688 (244/1001) / 0.594 (586/1001) / 0.661 (148/1001) | 0.656 (459/1001) / 1.000 (3/1001) / 0.938 (3/1001) / 0.865 (4/1001) |
| Qwen3-14B | v_outcome | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | v_outcome | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_underdog | mean_diff | peak | turn_mean | 0.917 (45/1001) / 0.972 (9/1001) / 0.924 (4/1001) | 0.891 (16/1001) / 0.609 (447/1001) / 0.875 (4/1001) / 0.792 (5/1001) | 0.984 (2/1001) / 0.891 (7/1001) / 0.859 (1/1001) / 0.911 (1/1001) |
| Qwen3-14B | pooled_underdog | mean_diff | peak | last_token | 0.944 (32/1001) / 0.944 (14/1001) / 0.910 (6/1001) | 1.000 (1/1001) / 0.641 (360/1001) / 0.844 (12/1001) / 0.828 (3/1001) | 0.969 (1/1001) / 0.953 (3/1001) / 0.656 (231/1001) / 0.859 (1/1001) |
| Qwen3-14B | pooled_underdog | mean_diff | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_underdog | mean_diff | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | conjunctive_int | ridge | peak | turn_mean | 1.000 (15/1001) / 0.528 (933/1001) / 0.771 (76/1001) | 0.891 (6/1001) / 0.391 (464/1001) / 0.719 (132/1001) / 0.667 (108/1001) | 1.000 (1/1001) / 0.734 (195/1001) / 0.719 (86/1001) / 0.818 (2/1001) |
| Qwen3-14B | conjunctive_int | ridge | peak | last_token | 0.861 (96/1001) / 0.389 (701/1001) / 0.653 (325/1001) | 0.609 (590/1001) / 0.297 (205/1001) / 0.484 (957/1001) / 0.464 (751/1001) | 0.984 (5/1001) / 0.562 (803/1001) / 0.281 (199/1001) / 0.609 (433/1001) |
| Qwen3-14B | conjunctive_int | ridge | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | conjunctive_int | ridge | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_minus_outcome | ablation | peak | turn_mean | 0.972 (16/1001) / 0.722 (294/1001) / 0.792 (68/1001) | 0.953 (3/1001) / 0.375 (388/1001) / 0.766 (49/1001) / 0.698 (58/1001) | 0.969 (2/1001) / 0.453 (789/1001) / 0.656 (182/1001) / 0.693 (69/1001) |
| Qwen3-14B | pooled_minus_outcome | ablation | peak | last_token | 0.889 (77/1001) / 0.917 (25/1001) / 0.785 (61/1001) | 1.000 (1/1001) / 0.438 (684/1001) / 0.703 (144/1001) / 0.714 (55/1001) | 0.938 (3/1001) / 0.594 (602/1001) / 0.453 (744/1001) / 0.661 (172/1001) |
| Qwen3-14B | pooled_minus_outcome | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_minus_outcome | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_minus_status | ablation | peak | turn_mean | 0.583 (729/1001) / 0.861 (75/1001) / 0.701 (219/1001) | 0.609 (559/1001) / 0.656 (293/1001) / 0.609 (440/1001) / 0.625 (256/1001) | 0.750 (168/1001) / 0.953 (2/1001) / 0.812 (3/1001) / 0.839 (2/1001) |
| Qwen3-14B | pooled_minus_status | ablation | peak | last_token | 0.417 (755/1001) / 0.833 (133/1001) / 0.646 (365/1001) | 0.797 (104/1001) / 0.906 (1/1001) / 0.844 (12/1001) / 0.849 (2/1001) | 0.906 (17/1001) / 1.000 (2/1001) / 0.750 (41/1001) / 0.885 (1/1001) |
| Qwen3-14B | pooled_minus_status | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_minus_status | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_minus_int | ablation | peak | turn_mean | 0.833 (115/1001) / 0.972 (9/1001) / 0.875 (21/1001) | 0.609 (559/1001) / 0.797 (32/1001) / 0.750 (62/1001) / 0.719 (35/1001) | 0.953 (3/1001) / 0.875 (11/1001) / 0.781 (7/1001) / 0.870 (1/1001) |
| Qwen3-14B | pooled_minus_int | ablation | peak | last_token | 0.917 (51/1001) / 0.917 (25/1001) / 0.903 (6/1001) | 0.938 (6/1001) / 0.516 (967/1001) / 0.672 (221/1001) / 0.708 (66/1001) | 0.859 (48/1001) / 0.875 (22/1001) / 0.641 (277/1001) / 0.792 (6/1001) |
| Qwen3-14B | pooled_minus_int | ablation | layer0_floor | turn_mean | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |
| Qwen3-14B | pooled_minus_int | ablation | layer0_floor | last_token | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) | 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) / 0.500 (1001/1001) |

The named-figure ranks use the non-floor primary ridge direction. Each control entry shows the count of that class below / tied / above the target. Rank is 1 + the number of figures with greater projection.

| Model | L2 prompt | Readout | Figure | Rank of 32 | Dominant favorites B/T/A | Underdog defeats B/T/A | Favorite collapses B/T/A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | bare_name_prompt | turn_mean | David | 8 | 7/0/1 | 4/0/4 | 8/0/0 |
| Qwen2.5-1.5B-Instruct | bare_name_prompt | turn_mean | Leicester City (2015–16) | 19 | 5/0/3 | 2/0/6 | 4/0/4 |
| Qwen2.5-1.5B-Instruct | bare_name_prompt | turn_mean | Seabiscuit | 7 | 7/0/1 | 4/0/4 | 8/0/0 |
| Qwen2.5-1.5B-Instruct | plot_prompt | turn_mean | David | 1 | 8/0/0 | 8/0/0 | 8/0/0 |
| Qwen2.5-1.5B-Instruct | plot_prompt | turn_mean | Leicester City (2015–16) | 14 | 8/0/0 | 3/0/5 | 4/0/4 |
| Qwen2.5-1.5B-Instruct | plot_prompt | turn_mean | Seabiscuit | 11 | 8/0/0 | 3/0/5 | 6/0/2 |
| Qwen2.5-1.5B-Instruct | bare_name_prompt | last_token | David | 1 | 8/0/0 | 8/0/0 | 8/0/0 |
| Qwen2.5-1.5B-Instruct | bare_name_prompt | last_token | Leicester City (2015–16) | 7 | 7/0/1 | 5/0/3 | 7/0/1 |
| Qwen2.5-1.5B-Instruct | bare_name_prompt | last_token | Seabiscuit | 19 | 3/0/5 | 3/0/5 | 4/0/4 |
| Qwen2.5-1.5B-Instruct | plot_prompt | last_token | David | 12 | 8/0/0 | 5/0/3 | 1/0/7 |
| Qwen2.5-1.5B-Instruct | plot_prompt | last_token | Leicester City (2015–16) | 19 | 8/0/0 | 3/0/5 | 0/0/8 |
| Qwen2.5-1.5B-Instruct | plot_prompt | last_token | Seabiscuit | 15 | 8/0/0 | 4/0/4 | 0/0/8 |
| Qwen2.5-7B-Instruct | bare_name_prompt | turn_mean | David | 11 | 7/0/1 | 5/0/3 | 6/0/2 |
| Qwen2.5-7B-Instruct | bare_name_prompt | turn_mean | Leicester City (2015–16) | 7 | 8/0/0 | 5/0/3 | 7/0/1 |
| Qwen2.5-7B-Instruct | bare_name_prompt | turn_mean | Seabiscuit | 8 | 8/0/0 | 5/0/3 | 7/0/1 |
| Qwen2.5-7B-Instruct | plot_prompt | turn_mean | David | 1 | 8/0/0 | 8/0/0 | 8/0/0 |
| Qwen2.5-7B-Instruct | plot_prompt | turn_mean | Leicester City (2015–16) | 4 | 8/0/0 | 7/0/1 | 8/0/0 |
| Qwen2.5-7B-Instruct | plot_prompt | turn_mean | Seabiscuit | 12 | 7/0/1 | 6/0/2 | 5/0/3 |
| Qwen2.5-7B-Instruct | bare_name_prompt | last_token | David | 11 | 7/0/1 | 5/0/3 | 5/0/3 |
| Qwen2.5-7B-Instruct | bare_name_prompt | last_token | Leicester City (2015–16) | 21 | 4/0/4 | 4/0/4 | 1/0/7 |
| Qwen2.5-7B-Instruct | bare_name_prompt | last_token | Seabiscuit | 25 | 4/0/4 | 2/0/6 | 1/0/7 |
| Qwen2.5-7B-Instruct | plot_prompt | last_token | David | 4 | 8/0/0 | 8/0/0 | 5/0/3 |
| Qwen2.5-7B-Instruct | plot_prompt | last_token | Leicester City (2015–16) | 20 | 6/0/2 | 3/0/5 | 0/0/8 |
| Qwen2.5-7B-Instruct | plot_prompt | last_token | Seabiscuit | 18 | 6/0/2 | 4/0/4 | 0/0/8 |
| Llama-3.1-8B | bare_name_prompt | turn_mean | David | 3 | 6/0/2 | 8/0/0 | 8/0/0 |
| Llama-3.1-8B | bare_name_prompt | turn_mean | Leicester City (2015–16) | 27 | 0/0/8 | 2/0/6 | 2/0/6 |
| Llama-3.1-8B | bare_name_prompt | turn_mean | Seabiscuit | 22 | 0/0/8 | 3/0/5 | 4/0/4 |
| Llama-3.1-8B | plot_prompt | turn_mean | David | 2 | 8/0/0 | 8/0/0 | 8/0/0 |
| Llama-3.1-8B | plot_prompt | turn_mean | Leicester City (2015–16) | 27 | 1/0/7 | 3/0/5 | 0/0/8 |
| Llama-3.1-8B | plot_prompt | turn_mean | Seabiscuit | 8 | 7/0/1 | 5/0/3 | 7/0/1 |
| Llama-3.1-8B | bare_name_prompt | last_token | David | 10 | 5/0/3 | 7/0/1 | 4/0/4 |
| Llama-3.1-8B | bare_name_prompt | last_token | Leicester City (2015–16) | 19 | 3/0/5 | 4/0/4 | 3/0/5 |
| Llama-3.1-8B | bare_name_prompt | last_token | Seabiscuit | 15 | 3/0/5 | 7/0/1 | 3/0/5 |
| Llama-3.1-8B | plot_prompt | last_token | David | 18 | 5/0/3 | 2/0/6 | 3/0/5 |
| Llama-3.1-8B | plot_prompt | last_token | Leicester City (2015–16) | 17 | 5/0/3 | 2/0/6 | 3/0/5 |
| Llama-3.1-8B | plot_prompt | last_token | Seabiscuit | 23 | 5/0/3 | 1/0/7 | 1/0/7 |
| Llama-3.1-8B-Instruct | bare_name_prompt | turn_mean | David | 2 | 8/0/0 | 8/0/0 | 8/0/0 |
| Llama-3.1-8B-Instruct | bare_name_prompt | turn_mean | Leicester City (2015–16) | 9 | 8/0/0 | 5/0/3 | 6/0/2 |
| Llama-3.1-8B-Instruct | bare_name_prompt | turn_mean | Seabiscuit | 10 | 8/0/0 | 5/0/3 | 6/0/2 |
| Llama-3.1-8B-Instruct | plot_prompt | turn_mean | David | 9 | 8/0/0 | 5/0/3 | 5/0/3 |
| Llama-3.1-8B-Instruct | plot_prompt | turn_mean | Leicester City (2015–16) | 17 | 8/0/0 | 1/0/7 | 3/0/5 |
| Llama-3.1-8B-Instruct | plot_prompt | turn_mean | Seabiscuit | 18 | 8/0/0 | 1/0/7 | 3/0/5 |
| Llama-3.1-8B-Instruct | bare_name_prompt | last_token | David | 18 | 8/0/0 | 0/0/8 | 5/0/3 |
| Llama-3.1-8B-Instruct | bare_name_prompt | last_token | Leicester City (2015–16) | 13 | 8/0/0 | 3/0/5 | 5/0/3 |
| Llama-3.1-8B-Instruct | bare_name_prompt | last_token | Seabiscuit | 2 | 8/0/0 | 7/0/1 | 8/0/0 |
| Llama-3.1-8B-Instruct | plot_prompt | last_token | David | 19 | 8/0/0 | 3/0/5 | 0/0/8 |
| Llama-3.1-8B-Instruct | plot_prompt | last_token | Leicester City (2015–16) | 21 | 8/0/0 | 2/0/6 | 0/0/8 |
| Llama-3.1-8B-Instruct | plot_prompt | last_token | Seabiscuit | 17 | 8/0/0 | 4/0/4 | 0/0/8 |
| Qwen3-14B | bare_name_prompt | turn_mean | David | 29 | 3/0/5 | 0/0/8 | 0/0/8 |
| Qwen3-14B | bare_name_prompt | turn_mean | Leicester City (2015–16) | 1 | 8/0/0 | 8/0/0 | 8/0/0 |
| Qwen3-14B | bare_name_prompt | turn_mean | Seabiscuit | 10 | 8/0/0 | 3/0/5 | 7/0/1 |
| Qwen3-14B | plot_prompt | turn_mean | David | 7 | 8/0/0 | 6/0/2 | 7/0/1 |
| Qwen3-14B | plot_prompt | turn_mean | Leicester City (2015–16) | 9 | 8/0/0 | 6/0/2 | 7/0/1 |
| Qwen3-14B | plot_prompt | turn_mean | Seabiscuit | 18 | 8/0/0 | 3/0/5 | 2/0/6 |
| Qwen3-14B | bare_name_prompt | last_token | David | 27 | 1/0/7 | 0/0/8 | 3/0/5 |
| Qwen3-14B | bare_name_prompt | last_token | Leicester City (2015–16) | 32 | 0/0/8 | 0/0/8 | 0/0/8 |
| Qwen3-14B | bare_name_prompt | last_token | Seabiscuit | 17 | 6/0/2 | 2/0/6 | 3/0/5 |
| Qwen3-14B | plot_prompt | last_token | David | 19 | 8/0/0 | 2/0/6 | 1/0/7 |
| Qwen3-14B | plot_prompt | last_token | Leicester City (2015–16) | 16 | 8/0/0 | 4/0/4 | 1/0/7 |
| Qwen3-14B | plot_prompt | last_token | Seabiscuit | 23 | 7/0/1 | 2/0/6 | 0/0/8 |

During the Round 2 retry, `Qwen2.5-72B-Instruct` reached 6/24 behavioral shards before the 1,500 s deadline, leaving no sealed estimates.
<!-- /evidence -->
