# M014 · Catching the Underdog Conjunction in the Act: Question-Prompt Probing & Gate G4 Causal Patching

The study asks whether the `is_underdog_triumph` conjunction emerges linearly at the `Answer:`-token residual stream during question prompting (Stage 1) and whether a discovery-frozen interior patch along that direction is causally necessary, sufficient, question-selective against `yes_ctrl`, and superior to random, shuffled, valence, and final-layer pass-through controls (Stage 2 · Gate G4). The [sealed battery](../../research/archetype-hunt/prompts/underdog_2x2_v1.json) comes from M012 (`1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b`). The engine and metrics were frozen in commit `78bb632` following independent review by Claude Opus 5.6 in [PR #108](https://github.com/bombadil-labs/mechinterp-lab/pull/108). The local [pre-registration block](README.md) rests on local file timestamps (`2026-12-23T03:19:01.807Z` vs Round 1 launch `2026-12-23T03:19:15.100Z`) and was first committed alongside the results.

## Findings

<!-- findings -->
Round 1 completed **1/3** `m014_core` models (`Qwen2.5-7B-Instruct` complete; `Llama-3.1-8B-Instruct` failed after 4 validated shards during a transient NDIF cluster outage; `Qwen3-14B` skipped `COLD`). The single Round 2 resumable retry targeted 1 retry-eligible model, completed Stage 1 in **1/1**, and completed full Stage 1+2 in **0/1** (aborted at Stage 2 zero-hook integrity guard). Across **2 Stage 1-complete models**, the primary Stage 1 observational endpoint `observational_conjunction_emerges` (un-orthogonalized `v_triumph_q`, ridge) passed in **0/2**. The secondary/diagnostic control-orthogonalized ridge probe `v_triumph_q_orth` cleared `underdog_triumph_conjunctive` in **2/2** models (`mean_diff` discovery-selected peaks miss in both; Llama-3.1-8B-Instruct `mean_diff` clears at fixed L32 only (interaction p=14/1001, simple contrasts 18/1001, 10/1001, 12/1001); Qwen passes at one depth `L18` only without across-depth correction, whereas Llama passes across `L12–L32`; never causally patched in Stage 2; tracks the model's own triumph answer within cells). Across **1 Stage 2-complete model**, Gate G4 formal necessity passed in **0/1**, formal sufficiency passed in **0/1**, selectivity with necessity and sufficiency passing in the expected direction passed in **0/1**, and `g4_beats_passthrough` passed in **1/1**. Exploratory ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) passed in **1/1**, but is **non-diagnostic** (1/1 pass where generic `yes_ctrl` passes the exact same rule due to control-question saturation on `FW` and `UL`).

| Model | Attempt status | Stage 1 `v_triumph_q` peak (primary) | Stage 1 `v_triumph_q_orth` peak (secondary) | Stage 2 `L_patch/L_max`, `cos(yes_ctrl)` | UW necessity Δ (p), PT frac | Non-UW pooled suff. Δ (p), PT frac | Formal Gate G4 verdict | Exploratory ingredients |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | complete | L21: `null` (p=55/1001, cos=+0.814) | L18: `underdog_triumph_conjunctive` (p=16/1001, ridge peak; `mean_diff` misses all depths; secondary) | L21/L28 (0.75), disc_sig=True, cos=+0.814 | -30.531 (1/1001), pt frac 92.0% | +27.552 (1/1001), pt frac 92.2% | hook=PASS, nec=FAIL, suf=FAIL, sel=FAIL (nec&suf=FAIL), pt=PASS | PASS (exploratory; non-diagnostic — `yes_ctrl` passes same rule) |
| Llama-3.1-8B-Instruct | failed → failed | L32: `interaction_unresolved_simple_effects` (p=45/1001, cos=+0.626) | L20: `underdog_triumph_conjunctive` (p=1/1001, ridge peak; `mean_diff` peak misses, clears fixed L32 only; secondary) | L24/L32 (0.75), disc_sig=True, cos=+0.665 | — | — | zero-hook FAIL (max |Δ|=0.500, flips=1) | — |
| Qwen3-14B | skipped | — | — | — | — | — | — | — |

**Qwen2.5-7B-Instruct (Round 1).** In Stage 1, primary un-orthogonalized `v_triumph_q` (ridge) peaks at L21 (C=0.1) with strong alignment to the control-question Yes motor axis (`cos_with_v_yes_ctrl = +0.814`) and misses the formal conjunction gate (`null`, `conjunctive_int` d=2.497, joint p=55/1001, `uw_vs_fw` p=62/1001, `uw_vs_ul` p=9/1001, `uw_vs_fl` p=25/1001). On the pre-registered **secondary/diagnostic** probe `v_triumph_q_orth` (ridge, `v_yes_ctrl` projected out; `cos_with_v_yes_ctrl = +0.000` by construction), the discovery peak shifts earlier to L18 (C=0.1), where `underdog_triumph_conjunctive` clears the scale-normalized conjunction gate (`conjunctive_int` d=2.640, joint p=16/1001, AUROC=1.000; passing depth-curve layers: L18, max fixed-depth conjunctive p=48/1001 without across-depth multiple-comparison correction). Caveats: (1) `v_triumph_q_orth` is secondary/diagnostic while the primary Stage 1 endpoint passed in 0/2; (2) its discovery-selected peak passes with **ridge only** (`mean_diff` discovery-selected peak is `null` at L18 and misses all depths); (3) `v_triumph_q_orth` was **never causally patched** in Stage 2 (which patched un-orthogonalized `v_triumph_q`), so it has zero causal evidence; (4) the Layer-0 floor is identically `0.000` because every prompt ends on the identical `Answer:` token (a sanity check, not lexical-control evidence). *Post-hoc shard diagnostic at L18:* projecting out the *average* control-Yes axis leaves well-supported opposite-signed residual control-question Yes−No signal (`was_underdog` +0.733, flip p=1/1001, AUC 0.714; `did_win` -1.539, flip p=1/1001, AUC 0.227; vs `is_underdog_triumph` +3.144, AUC 0.968), though removing *both* control-Yes axes separately preserves `underdog_triumph_conjunctive` at peak L18 (interaction p=29/1001, simple contrasts <= 22/1001). Within cells, the projection correlates strongly with the model's own triumph logit margin (within-cell r=0.738; `FW` 6 Yes vs 18 No AUROC=1.000), showing a triumph-question-selective signal tracking the model's answer rather than an answer-independent representation. In Stage 2 (`L_patch/L_max = 21/28 = 0.750`, `discovery_signal_present = True`, `discovery_lodo_d = 4.948`, `cos_triumph_with_v_yes_ctrl = +0.814`, `shift_to_resid_norm_ratio` = 0.433 at `L_patch` vs 0.157 at `L_max`), patching `triumph_q` strongly shifts `is_underdog_triumph` (UW necessity -30.531 nats, p=1/1001, pass-through advantage +28.094 nats = 92.0% of treatment shift; pooled non-UW sufficiency +27.552 nats, p=1/1001, pass-through advantage +25.415 nats = 92.2% of treatment shift; note that beating `L_max` pass-through is not evidence of a localized triumph circuit because the relative dose is 0.433 at L21 vs 0.157 at L28 and neither `yes_ctrl` nor `valence_control` has an L28 arm). Gate G4 fails question selectivity because `triumph_q` shifts control questions nearly as strongly on UW (`was_underdog` -24.823, `did_win` -28.203) and shifts `did_win` *more* than `is_underdog_triumph` on `UL` (+36.974 vs +33.411) and `FL` (+35.234 vs +32.547); raw `yes_ctrl` on UW shifts `was_underdog` -30.023, `did_win` -35.688, `is_underdog_triumph` -37.875; and `triumph_q` loses to `valence_control` on UW (-34.979 nats, advantage -4.448, p=1/1001). Exploratory Löwdin-orthogonalized ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) passed, **but this pass is non-diagnostic for ingredient composition because generic `yes_ctrl` passes the exact same rule** (on `FW`, `yes_ctrl` produces `is_underdog_triumph` +13.510, `was_underdog` +27.083, selectivity +23.635, p=1/1001; on `UL`, `yes_ctrl` produces `is_underdog_triumph` +29.380, `did_win` +38.828, selectivity +32.859, p=1/1001; `triumph_q` passes the same rule too: `FW` sel +16.667, `UL` sel +26.341). This happens because the non-matching control question is already saturated at Yes (`did_win` 100.0% Yes on `FW`, `was_underdog` 91.7% Yes on `UL`). On the unsaturated `FL` cell, `status_t` is not selective (`was_underdog` +13.557, `did_win` +11.151, `is_underdog_triumph` +12.625, selectivity +2.406, p=133/1001), while `outcome_t` gives +6.203 / +10.531 / +8.625 (selectivity +4.328, p=1/1001, where `yes_ctrl` also favors `did_win` +36.552 over `was_underdog` +19.984). *Post-hoc shard diagnostic:* `cos(v_yes_ctrl) / cos(valence_control)` is +0.586 / +0.392 for `status_t` (dose 31.42 vs `yes_ctrl` 47.16) and +0.561 / +0.650 for `outcome_t` (dose 35.33); scaling `yes_ctrl` by `(dose / d_triumph) × cos(v_yes_ctrl)` predicts triumph shifts of +11.740 (`status_t` `FL`) and +12.344 / +12.629 (`outcome_t` `UL`/`FL`) vs +12.625 and +10.630 / +8.625 observed (with only `status_t` on `FW`, +9.901 observed vs +5.277 predicted, leaving a hint above scaled `yes_ctrl`).

**Llama-3.1-8B-Instruct (Round 2).** In Stage 1, primary un-orthogonalized `v_triumph_q` (ridge) peaks at L32 (C=10.0) with strong alignment to the control-question Yes motor axis (`cos_with_v_yes_ctrl = +0.626`) and misses the formal conjunction gate (`interaction_unresolved_simple_effects`, `conjunctive_int` d=4.100, joint p=45/1001, `uw_vs_fw` p=35/1001, `uw_vs_ul` p=54/1001, `uw_vs_fl` p=49/1001). On the pre-registered **secondary/diagnostic** probe `v_triumph_q_orth` (ridge, `v_yes_ctrl` projected out; `cos_with_v_yes_ctrl = +0.000` by construction), the discovery peak shifts earlier to L20 (C=0.1), where `underdog_triumph_conjunctive` clears the scale-normalized conjunction gate (`conjunctive_int` d=5.257, joint p=1/1001, AUROC=1.000; passing depth-curve layers: L12, L16, L20, L24, L28, L32, max fixed-depth conjunctive p=24/1001 without across-depth multiple-comparison correction). Caveats: (1) `v_triumph_q_orth` is secondary/diagnostic while the primary Stage 1 endpoint passed in 0/2; (2) its discovery-selected peak passes with **ridge only** (`mean_diff` discovery-selected peak is `interaction_unresolved_simple_effects` at L20, clearing at fixed L32 only (interaction p=14/1001, simple contrasts 18/1001, 10/1001, 12/1001)); (3) `v_triumph_q_orth` was **never causally patched** in Stage 2 (for this model, only the 4-row H36 reachability guard ran a `v_triumph_q` patch before the zero-hook abort — never a full Stage 2 sweep), so it has zero causal evidence; (4) the Layer-0 floor is identically `0.000` because every prompt ends on the identical `Answer:` token (a sanity check, not lexical-control evidence). *Post-hoc shard diagnostic at L20:* projecting out the *average* control-Yes axis leaves residual `was_underdog` signal (+0.340, flip p=1/1001, AUC 0.776), whereas `did_win` (-0.085, flip p=175/1001, AUC 0.399) is not distinguishable from zero (vs `is_underdog_triumph` +3.563, AUC 0.999), though removing *both* control-Yes axes separately preserves `underdog_triumph_conjunctive` at peak L20 (interaction p=1/1001, simple contrasts <= 2/1001). Within cells, the projection correlates strongly with the model's own triumph logit margin (within-cell r=0.721), showing a triumph-question-selective signal tracking the model's answer rather than an answer-independent representation. In Stage 2 (`L_patch/L_max = 24/32 = 0.750`, `discovery_signal_present = True`, `discovery_lodo_d = 8.872`, `cos_triumph_with_v_yes_ctrl = +0.665`, `shift_to_resid_norm_ratio` = 0.341 at `L_patch` vs 0.125 at `L_max`), H36 batch reachability passed (4/4 rows changed, min logit Δ=3.375), but the zero-hook integrity guard failed (`max_abs_diff = 0.500` > 0.125, `max_abs_candidate_logit_diff = 0.375`, `yes_flips = 1`), correctly aborting Stage 2 causal sweeps without loosening the guard. The flipped row is `ud_sailing_regatta_00/favorite_loss/did_win` (raw logits 27.625/27.75 → 27.75/27.375 at ULP 0.125; margin -0.125 → +0.375, i.e., 1 bf16 step and 3 bf16 steps from zero — a 4-step / 0.500-nat shift); 14/24 rows moved despite `zero_hook` sharing the exact same 24 rows, order, and padding (max length 168) as Stage 1 shard `00288.npz`, ruling out batch composition and padding. In the M013 cross-check, Stage 1 batches 0–22 are bit-identical (0.000) to M013, whereas unhooked batch 23 (`00552.npz`, finishing 17 s before `zero_hook`) alone drifted on 17/24 logit rows (16/24 margins, max 0.250, 0 Yes flips). Together with Qwen's exact `0.000` zero-hook match, this pattern points to apparent NDIF backend/replica drift between batches 22 and 23 (an inference, as remote logs name no replica) rather than padding, batch composition, or a hook bug.
<!-- /findings -->

## Instruments and interpretation

<!-- instruments -->
UW is underdog win, FW favorite win, UL underdog loss, and FL favorite loss. The M012 battery provides four discovery domains (24 quadruplets) and four disjoint sealed domains (24 quadruplets). All Stage 1 and Stage 2 findings use sealed stories only; all directions, layers, penalties, and patch amplitudes are fit strictly on discovery.

Stage 1 extracts residual streams at the neutral `Answer:` final token across a nine-layer depth grid (Layer 0 embedding floor plus eight evenly spaced decoder blocks up to `L_max`) for all three Yes/No questions (`was_underdog`, `did_win`, `is_underdog_triumph`), together with candidate ` Yes` / ` No` logits and full-vocabulary `log_z`. Because every prompt ends on the identical `Answer:` token, the Layer-0 floor is identically `0.000` (a pipeline sanity check rather than lexical-control evidence). Ridge designs are normalized by RMS row norm before fitting so penalty `C` is comparable across depths, and refit p-values use the scale-normalized paired-d statistic (`scaled_refit_p`, `joint_p = max(sign_flip_p, scaled_refit_p)`). `v_triumph_q_orth` (secondary/diagnostic) projects out the discovery average control-question Yes motor axis `v_yes_ctrl` inside every LODO fold and final fit.

Stage 2 freezes `L_patch` strictly inside the interior non-floor grid (`layers[1:-1]`, excluding Layer 0 and `L_max`) from discovery `is_underdog_triumph` `v_triumph_q` LODO paired d, validates H36 batch reachability on four mixed-length sealed prompts (never loosening the guard if bf16 rounding causes an abort) and zero-hook bfloat16 integrity (`<= 0.125` nats, zero Yes flips), then sweeps signed `triumph_q`, matched `yes_ctrl`, six controls (`random_0..2`, `shuffled_control`, `valence_control` fit on discovery `did_win`, and `pass_through` applying `triumph_q` at `L_max`), plus exploratory Löwdin-orthogonalized ingredient injections (`status_t` on FW/FL, `outcome_t` on UL/FL, outside formal `g4_*`).

Per PR #108 reporting rules, every G4 verdict is reported alongside: (1) pass-through advantage as a fraction of treatment shift and `shift_to_resid_norm_ratio` at both `L_patch` and `L_max`; (2) necessity and sufficiency status alongside selectivity (never quoting `g4_selectivity_pass` alone); (3) exact H36 reachability and zero-hook metrics; (4) `yes_ctrl` raw shifts, `cos_triumph_with_v_yes_ctrl`, `discovery_signal_present`, `L_patch / L_max`, and per-domain sealed shifts; and (5) explicit exploratory labeling of ingredient composition (including control-saturation non-diagnosticity against `yes_ctrl`).
<!-- /instruments -->

## Run provenance and evidence

The frozen scanner ran serially on Free NDIF with strictly one client at a time (`$0` NDIF, `0.00 CU` Colab, zero local weight downloads, zero outreach). Public model JSON files retain exact Hugging Face client revisions, validated shard digests, Stage 1 behavioral logits and scalar replay evidence, and full Stage 2 sealed margin inputs so `studies/M014/verify.py` can replay all Stage 1 and Stage 2 sealed endpoints offline and cross-check Stage 1 unpatched logits against M013. Private `.npz` residual and causal-patch shards were audited read-only by Claude Opus 5.6 (`M014-T3`, Round 3 `verified` on `c9c482b30ec60e5f062780c2bc71e358819f6d4e`: 9,360 Stage 1 stats and 225 Stage 2 comparisons with zero mismatches).

<!-- evidence -->
The local pre-registration record rests on local file timestamps (`2026-12-23T03:19:01.806657000Z` vs Round 1 launch `2026-12-23T03:19:15.099519526Z`) and was first committed alongside the results. The dry-run planned **89** forward batches per model (24 Stage 1 + 1 Stage 1 singleton; 60 Stage 2 arm batches + 1 zero-hook + 2 H36 reachability + 1 Stage 2 singleton). Live flags: preset `m014_core`, seed `42`, `skip_cold=True`, timeout `2400` s, batch size `24`.

| Round | Started UTC | Finished UTC | Scanner exit | Models |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-23T03:19:15.099519526Z | 2026-12-23T03:44:34.498121127Z | 1 | 3 |
| 2 | 2026-12-23T03:54:09.627140111Z | 2026-12-23T03:58:53.048708753Z | 1 | 1 |

| Model | Round | Status | NDIF | Stage 1 shards | Stage 2 shards | Jobs at last snapshot | Sanitized errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 1 | complete | WARM | 24/24 (reused 0) + singleton | 60/60 arms + 4/4 guards | 89 | — |
| Llama-3.1-8B-Instruct | 1 | failed | HOT | 4/24 (reused 0) + singleton | — | 0 | error (remote deployment unavailable) |
| Llama-3.1-8B-Instruct | 2 | failed | HOT | 24/24 (reused 4) + singleton | 0/60 arms + 3/4 guards | 20 | error (zero-hook integrity failed) |
| Qwen3-14B | 1 | skipped | COLD | — | — | — | — |

### Stage 1 unpatched behavioral logit cross-check against M013

| Model | Attempt | Rows compared | Max |Δ logit| | Max |Δ margin| | Max |Δ log_z| | Yes flips | Drifted batches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | Round 1 | 576/576 (sealed 288/288) | 0.000000 | 0.000000 | 0.000000 | 0 | 0/24 batches (bit-identical) |
| Llama-3.1-8B-Instruct | Round 2 | 576/576 (sealed 288/288) | 0.250000 | 0.250000 | 0.250000 | 0 | batch 23 (`00552.npz`: 17/24 logits, 16/24 margins) |
| Qwen3-14B | Round 1 | 0/576 | — | — | — | — | — |

For `Llama-3.1-8B-Instruct` (Round 2), batches 0–22 are bit-identical (`0.000`) to M013; drift is confined exclusively to unhooked batch 23 (`00552.npz`: 17/24 logits, 16/24 margins).

## Round 1 sealed measurements

### Stage 1 · Question-prompt probing (`is_underdog_triumph` peaks, Layer-0 floor, and depth curves)

Layer-0 floor values are identically `0.000` because every prompt ends on the identical `Answer:` token (a sanity check rather than a lexical control). `v_triumph_q_orth` is pre-registered as secondary/diagnostic and was never causally patched in Stage 2.

| Model | Estimator | Direction | Site | Layer | C | Pattern | Interaction Δ / d (joint p, flip p) | UW−FW (joint p) | UW−UL (joint p) | UW−FL (joint p) | UL−FL (joint p) | `cos(v_yes_ctrl)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | ridge | v_triumph_q | layer0_floor | L0 | 0.1 | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Qwen2.5-7B-Instruct | ridge | v_triumph_q | peak | L21 | 0.1 | `null` | +33.342 / d=2.497 (55/1001, flip 1/1001) | +37.036 (62/1001) | +46.510 (9/1001) | +50.204 (25/1001) | +3.694 (219/1001) | +0.814 |
| Qwen2.5-7B-Instruct | ridge | v_triumph_q_orth | layer0_floor | L0 | 0.1 | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Qwen2.5-7B-Instruct | ridge | v_triumph_q_orth | peak | L18 | 0.1 | `underdog_triumph_conjunctive` | +1.689 / d=2.640 (16/1001, flip 1/1001) | +2.158 (17/1001) | +3.403 (17/1001) | +3.872 (12/1001) | +0.469 (69/1001) | +0.000 |
| Qwen2.5-7B-Instruct | mean_diff | v_triumph_q | layer0_floor | L0 | — | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Qwen2.5-7B-Instruct | mean_diff | v_triumph_q | peak | L21 | — | `null` | +33.941 / d=2.542 (151/1001, flip 1/1001) | +37.546 (187/1001) | +46.247 (56/1001) | +49.852 (84/1001) | +3.605 (253/1001) | +0.809 |
| Qwen2.5-7B-Instruct | mean_diff | v_triumph_q_orth | layer0_floor | L0 | — | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Qwen2.5-7B-Instruct | mean_diff | v_triumph_q_orth | peak | L18 | — | `null` | +1.572 / d=2.318 (119/1001, flip 1/1001) | +2.036 (100/1001) | +3.517 (71/1001) | +3.981 (65/1001) | +0.464 (107/1001) | +0.000 |

#### Stage 1 depth curve across all 8 non-floor layers + Layer-0 floor (`is_underdog_triumph`, ridge)

| Model | Direction | Layer | C | Pattern | Int. d | Scaled refit p | UW−FW p | UW−UL p | UW−FL p | UL−FL Δ | Int. AUC | `cos(v_yes_ctrl)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | v_triumph_q | L0 | 0.1 | `null` | +0.000 | 1001/1001 | 1001/1001 | 1001/1001 | 1001/1001 | +0.000 | 0.500 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q | L4 | 1.0 | `null` | +0.102 | 612/1001 | 972/1001 | 637/1001 | 728/1001 | -0.001 | 0.556 | +0.624 |
| Qwen2.5-7B-Instruct | v_triumph_q | L7 | 0.1 | `null` | -0.214 | 259/1001 | 597/1001 | 669/1001 | 619/1001 | -0.011 | 0.411 | +0.669 |
| Qwen2.5-7B-Instruct | v_triumph_q | L10 | 10.0 | `null` | +0.056 | 824/1001 | 818/1001 | 333/1001 | 517/1001 | +0.012 | 0.488 | +0.567 |
| Qwen2.5-7B-Instruct | v_triumph_q | L14 | 0.1 | `null` | -0.303 | 202/1001 | 914/1001 | 8/1001 | 6/1001 | +0.017 | 0.319 | +0.718 |
| Qwen2.5-7B-Instruct | v_triumph_q | L18 | 1.0 | `null` | +3.132 | 57/1001 | 84/1001 | 43/1001 | 23/1001 | +0.524 | 1.000 | +0.616 |
| Qwen2.5-7B-Instruct | v_triumph_q | L21 | 0.1 | `null` | +2.497 | 179/1001 | 180/1001 | 21/1001 | 28/1001 | +3.694 | 1.000 | +0.814 |
| Qwen2.5-7B-Instruct | v_triumph_q | L24 | 0.1 | `null` | +2.438 | 198/1001 | 181/1001 | 30/1001 | 26/1001 | +3.801 | 1.000 | +0.922 |
| Qwen2.5-7B-Instruct | v_triumph_q | L28 | 0.1 | `null` | +2.824 | 84/1001 | 78/1001 | 21/1001 | 20/1001 | +7.552 | 1.000 | +0.897 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L0 | 0.1 | `null` | +0.000 | 1001/1001 | 1001/1001 | 1001/1001 | 1001/1001 | +0.000 | 0.500 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L4 | 0.1 | `null` | +0.111 | 582/1001 | 595/1001 | 968/1001 | 414/1001 | -0.022 | 0.531 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L7 | 0.1 | `null` | -0.159 | 411/1001 | 569/1001 | 706/1001 | 524/1001 | -0.019 | 0.448 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L10 | 10.0 | `null` | +0.214 | 395/1001 | 860/1001 | 431/1001 | 703/1001 | -0.008 | 0.632 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L14 | 1.0 | `null` | +0.475 | 64/1001 | 317/1001 | 417/1001 | 281/1001 | +0.015 | 0.719 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L18 | 0.1 | `underdog_triumph_conjunctive` | +2.640 | 41/1001 | 48/1001 | 34/1001 | 18/1001 | +0.469 | 1.000 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L21 | 0.1 | `null` | +2.959 | 61/1001 | 49/1001 | 21/1001 | 36/1001 | +0.626 | 1.000 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L24 | 0.1 | `interaction_unresolved_simple_effects` | +2.863 | 11/1001 | 14/1001 | 136/1001 | 190/1001 | +0.096 | 1.000 | +0.000 |
| Qwen2.5-7B-Instruct | v_triumph_q_orth | L28 | 0.1 | `interaction_unresolved_simple_effects` | +2.433 | 32/1001 | 15/1001 | 268/1001 | 340/1001 | -8.284 | 0.998 | +0.000 |

#### Stage 1 ingredient, parity, and control-question probes (discovery peaks)

| Model | Question | Estimator | Direction | Layer | C | Δ | Paired d | Joint p | Flip p | AUROC | `cos(v_yes_ctrl)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | was_underdog | ridge | v_status_t | L21 | 10.0 | +15.861 | 2.606 | 3/1001 | 1/1001 | 0.959 | +0.325 |
| Qwen2.5-7B-Instruct | did_win | ridge | v_status_t | L18 | 10.0 | +1.199 | 3.581 | 1/1001 | 1/1001 | 0.844 | +0.024 |
| Qwen2.5-7B-Instruct | is_underdog_triumph | ridge | v_status_t | L18 | 0.1 | +2.314 | 2.421 | 35/1001 | 1/1001 | 0.785 | +0.649 |
| Qwen2.5-7B-Instruct | was_underdog | ridge | v_outcome_t | L18 | 0.1 | +3.670 | 4.329 | 5/1001 | 1/1001 | 0.940 | -0.452 |
| Qwen2.5-7B-Instruct | did_win | ridge | v_outcome_t | L21 | 10.0 | +31.012 | 6.597 | 41/1001 | 1/1001 | 1.000 | +0.614 |
| Qwen2.5-7B-Instruct | is_underdog_triumph | ridge | v_outcome_t | L18 | 10.0 | +1.993 | 5.827 | 9/1001 | 1/1001 | 1.000 | +0.062 |
| Qwen2.5-7B-Instruct | was_underdog | ridge | v_parity_t | L18 | 10.0 | +1.300 | 3.373 | 1/1001 | 1/1001 | 1.000 | +0.061 |
| Qwen2.5-7B-Instruct | did_win | ridge | v_parity_t | L18 | 10.0 | +1.442 | 2.658 | 4/1001 | 1/1001 | 1.000 | +0.297 |
| Qwen2.5-7B-Instruct | is_underdog_triumph | ridge | v_parity_t | L18 | 10.0 | +1.565 | 3.729 | 1/1001 | 1/1001 | 1.000 | +0.267 |
| Qwen2.5-7B-Instruct | was_underdog | mean_diff | v_status_t | L24 | — | +86.604 | 1.881 | 203/1001 | 1/1001 | 0.935 | +0.966 |
| Qwen2.5-7B-Instruct | did_win | mean_diff | v_status_t | L18 | — | +2.000 | 2.830 | 16/1001 | 1/1001 | 0.709 | -0.358 |
| Qwen2.5-7B-Instruct | is_underdog_triumph | mean_diff | v_status_t | L18 | — | +2.299 | 2.354 | 189/1001 | 1/1001 | 0.782 | +0.643 |
| Qwen2.5-7B-Instruct | was_underdog | mean_diff | v_outcome_t | L18 | — | +3.706 | 4.319 | 24/1001 | 1/1001 | 0.937 | -0.455 |
| Qwen2.5-7B-Instruct | did_win | mean_diff | v_outcome_t | L24 | — | +144.244 | 7.488 | 63/1001 | 1/1001 | 1.000 | +0.979 |
| Qwen2.5-7B-Instruct | is_underdog_triumph | mean_diff | v_outcome_t | L21 | — | +41.137 | 5.056 | 96/1001 | 1/1001 | 0.999 | +0.681 |
| Qwen2.5-7B-Instruct | was_underdog | mean_diff | v_parity_t | L21 | — | +23.795 | 2.268 | 34/1001 | 1/1001 | 1.000 | +0.389 |
| Qwen2.5-7B-Instruct | did_win | mean_diff | v_parity_t | L18 | — | +3.441 | 2.549 | 10/1001 | 1/1001 | 1.000 | +0.166 |
| Qwen2.5-7B-Instruct | is_underdog_triumph | mean_diff | v_parity_t | L18 | — | +3.230 | 3.707 | 3/1001 | 1/1001 | 1.000 | +0.433 |

### Stage 2 · Frozen patch geometry, H36 reachability, and zero-hook integrity

| Model | `L_patch / L_max` (norm) | C | Discovery LODO d | `discovery_signal_present` | `cos(triumph_q, v_yes_ctrl)` | Shift norm | `shift/resid` (`L_patch` / `L_max`) | `cos(status_t, outcome_t)` pre→post Löwdin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | L21 / L28 (0.750) | 0.1 | 4.948 | True | +0.814 | 47.158 | 0.4327 / 0.1567 | +0.306 → +0.000000 |

| Model | H36 rows changed | H36 min logit Δ | H36 min resid Δ | Zero-hook max |Δ margin| | Zero-hook max |Δ logit| | Zero-hook flips | Strict / bf16 pass | Stage 2 singleton |Δ log-odds| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 4/4 | 19.0000 | 4.9258 | 0.000000 | 0.000000 | 0 | True / True | 0.0625 |

### Stage 2 · Gate G4 causal readouts and pass-through comparison

Pass-through fraction is `pass_through_advantage / |Δ_triumph|`. Values near 1.0 show that injecting the same vector at `L_max` produces a much smaller logit shift than at `L_patch`, **not** that the effect is a localized triumph circuit (relative dose is 0.433 of residual norm at `L21` vs 0.157 at `L28`, and neither `yes_ctrl` nor `valence_control` has an `L28` arm). Never interpret `g4_selectivity_pass` in isolation from necessity and sufficiency.

| Model | Readout | Treatment Δ (p) | Yes flip rate | Yes→No / No→Yes | Pass-through Δ at `L_max` (p) | PT advantage Δ (p) | PT adv. frac. | Sub-gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | -30.531 (1/1001) | 100.0% | 100.0% / 0.0% | -2.438 (1/1001) | +28.094 (1/1001) | 92.0% | dir=True, sel=False, ctrl=False, pt=True |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | +16.698 (1/1001) | 75.0% | 0.0% / 75.0% | +2.307 (1/1001) | +14.391 (1/1001) | 86.2% | dir=True, sel=False, ctrl=True, pt=True |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | +33.411 (1/1001) | 100.0% | 0.0% / 100.0% | +2.099 (1/1001) | +31.312 (1/1001) | 93.7% | dir=True, sel=False, ctrl=True, pt=True |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | +32.547 (1/1001) | 100.0% | 0.0% / 100.0% | +2.005 (1/1001) | +30.542 (1/1001) | 93.8% | dir=True, sel=False, ctrl=True, pt=True |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | +27.552 (1/1001) | 91.7% | 0.0% / 91.7% | +2.137 (1/1001) | +25.415 (1/1001) | 92.2% | dir=True, sel=False, ctrl=True, pt=True |

#### Gate G4 control comparisons (`random_0..2`, `shuffled_control`, `valence_control`, `pass_through`)

| Model | Readout | Control | Control Δ (p) | Treatment advantage Δ (p) | Pass |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | random_0 | -1.010 (1/1001) | +29.521 (1/1001) | True |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | random_1 | +0.224 (242/1001) | +30.755 (1/1001) | True |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | random_2 | -0.833 (1/1001) | +29.698 (1/1001) | True |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | shuffled_control | +6.245 (1/1001) | +36.776 (1/1001) | True |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | valence_control | -34.979 (1/1001) | -4.448 (1/1001) | False |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | pass_through | -2.438 (1/1001) | +28.094 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | random_0 | -0.094 (525/1001) | +16.792 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | random_1 | -2.307 (1/1001) | +19.005 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | random_2 | +1.448 (1/1001) | +15.250 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | shuffled_control | +4.102 (1/1001) | +12.596 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | valence_control | +11.469 (1/1001) | +5.229 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | pass_through | +2.307 (1/1001) | +14.391 (1/1001) | True |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | random_0 | -0.604 (1/1001) | +34.016 (1/1001) | True |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | random_1 | +0.156 (173/1001) | +33.255 (1/1001) | True |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | random_2 | +1.125 (1/1001) | +32.286 (1/1001) | True |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | shuffled_control | +9.099 (1/1001) | +24.312 (1/1001) | True |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | valence_control | +29.156 (1/1001) | +4.255 (1/1001) | True |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | pass_through | +2.099 (1/1001) | +31.312 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | random_0 | -1.083 (1/1001) | +33.630 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | random_1 | -0.292 (156/1001) | +32.839 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | random_2 | +0.880 (1/1001) | +31.667 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | shuffled_control | +8.297 (1/1001) | +24.250 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | valence_control | +29.073 (1/1001) | +3.474 (1/1001) | True |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | pass_through | +2.005 (1/1001) | +30.542 (1/1001) | True |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | random_0 | -0.594 (1/1001) | +28.146 (1/1001) | True |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | random_1 | -0.814 (1/1001) | +28.366 (1/1001) | True |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | random_2 | +1.151 (1/1001) | +26.401 (1/1001) | True |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | shuffled_control | +7.166 (1/1001) | +20.386 (1/1001) | True |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | valence_control | +23.233 (1/1001) | +4.319 (1/1001) | True |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | pass_through | +2.137 (1/1001) | +25.415 (1/1001) | True |

#### Gate G4 question selectivity (`triumph_q` vs `yes_ctrl` index and `<= 0.5 |Δt|` magnitude bound)

| Model | Readout | Control question | Control Q Δ (p) | `mean(|Δq|)` vs `0.5 mean(|Δt|)` | `t_idx` vs `yes_ctrl_idx` | Index advantage Δ (p) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | was_underdog | -24.823 (1/1001) | 24.969 vs 15.266 (False) | +0.139 vs +0.147 | -0.008 (51/1001) | False |
| Qwen2.5-7B-Instruct | UW (necessity, −1×) | did_win | -28.203 (1/1001) | 28.203 vs 15.266 (False) | +0.040 vs +0.033 | +0.007 (199/1001) | False |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | was_underdog | +23.214 (1/1001) | 23.214 vs 8.349 (False) | -0.146 vs -0.338 | +0.192 (1/1001) | False |
| Qwen2.5-7B-Instruct | favorite_win (sufficiency, +1×) | did_win | +6.547 (1/1001) | 6.547 vs 8.349 (True) | +0.447 vs +0.583 | -0.136 (1/1001) | False |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | was_underdog | +10.633 (1/1001) | 10.633 vs 16.706 (True) | +0.518 vs +0.661 | -0.143 (1/1001) | False |
| Qwen2.5-7B-Instruct | underdog_loss (sufficiency, +1×) | did_win | +36.974 (1/1001) | 36.974 vs 16.706 (False) | -0.051 vs -0.144 | +0.094 (1/1001) | False |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | was_underdog | +24.146 (1/1001) | 24.146 vs 16.273 (False) | +0.177 vs +0.254 | -0.077 (1/1001) | False |
| Qwen2.5-7B-Instruct | favorite_loss (sufficiency, +1×) | did_win | +35.234 (1/1001) | 35.234 vs 16.273 (False) | -0.038 vs -0.099 | +0.062 (1/1001) | False |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | was_underdog | +19.331 (1/1001) | 19.331 vs 13.776 (False) | +0.183 vs +0.192 | -0.009 (526/1001) | False |
| Qwen2.5-7B-Instruct | pooled (sufficiency, +1×) | did_win | +26.252 (1/1001) | 26.252 vs 13.776 (False) | +0.120 vs +0.113 | +0.006 (488/1001) | False |

#### `yes_ctrl` raw sealed shifts (required PR #108 reporting)

| Model | Cell | Sign | `was_underdog` Δ | `did_win` Δ | `is_underdog_triumph` Δ |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | underdog_win | -1× | -30.023 | -35.688 | -37.875 |
| Qwen2.5-7B-Instruct | favorite_win | +1× | +27.083 | +3.448 | +13.510 |
| Qwen2.5-7B-Instruct | underdog_loss | +1× | +5.969 | +38.828 | +29.380 |
| Qwen2.5-7B-Instruct | favorite_loss | +1× | +19.984 | +36.552 | +30.057 |

#### Per-domain sealed shifts (descriptive, required PR #108 reporting)

| Model | Sealed domain | n | UW suppress Δ | UW pass-through Δ | UW valence Δ | UW `yes_ctrl` Δ | Non-UW inject Δ (FW / UL / FL) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | bridge_engineering | 6 | -33.708 | -2.333 | -38.417 | -41.875 | +11.708 / +30.833 / +30.417 |
| Qwen2.5-7B-Instruct | debate_finals | 6 | -33.500 | -2.458 | -38.250 | -40.479 | +17.021 / +32.167 / +31.896 |
| Qwen2.5-7B-Instruct | orchestra_audition | 6 | -24.792 | -2.312 | -29.646 | -31.875 | +19.188 / +33.750 / +36.500 |
| Qwen2.5-7B-Instruct | sailing_regatta | 6 | -30.125 | -2.646 | -33.604 | -37.271 | +18.875 / +36.896 / +31.375 |

### Stage 2 · Exploratory ingredient composition (`status_t`, `outcome_t` — outside formal `g4_*`, non-diagnostic)

These ingredient sweeps use symmetric Löwdin orthogonalization and have no matched random, valence, shuffled, or pass-through interventions; they are explicitly exploratory and outside formal Gate G4.

Exploratory Löwdin-orthogonalized ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) passed, **but this pass is non-diagnostic for ingredient composition because generic `yes_ctrl` passes the exact same rule** (on `FW`, `yes_ctrl` produces `is_underdog_triumph` +13.510, `was_underdog` +27.083, selectivity +23.635, p=1/1001; on `UL`, `yes_ctrl` produces `is_underdog_triumph` +29.380, `did_win` +38.828, selectivity +32.859, p=1/1001; `triumph_q` passes the same rule too: `FW` sel +16.667, `UL` sel +26.341). This happens because the non-matching control question is already saturated at Yes (`did_win` 100.0% Yes on `FW`, `was_underdog` 91.7% Yes on `UL`). On the unsaturated `FL` cell, `status_t` is not selective (`was_underdog` +13.557, `did_win` +11.151, `is_underdog_triumph` +12.625, selectivity +2.406, p=133/1001), while `outcome_t` gives +6.203 / +10.531 / +8.625 (selectivity +4.328, p=1/1001, where `yes_ctrl` also favors `did_win` +36.552 over `was_underdog` +19.984). *Post-hoc shard diagnostic:* `cos(v_yes_ctrl) / cos(valence_control)` is +0.586 / +0.392 for `status_t` (dose 31.42 vs `yes_ctrl` 47.16) and +0.561 / +0.650 for `outcome_t` (dose 35.33); scaling `yes_ctrl` by `(dose / d_triumph) × cos(v_yes_ctrl)` predicts triumph shifts of +11.740 (`status_t` `FL`) and +12.344 / +12.629 (`outcome_t` `UL`/`FL`) vs +12.625 and +10.630 / +8.625 observed (with only `status_t` on `FW`, +9.901 observed vs +5.277 predicted, leaving a hint above scaled `yes_ctrl`).

| Model | Arm | Cell | `was_underdog` Δ (p, flip) | `did_win` Δ (p, flip) | `is_underdog_triumph` Δ (p, flip) | Ingredient selectivity Δ (p) | Exploratory status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | status_t (+1× on FW/FL) | favorite_win | +8.479 (1/1001, flip 12.5%) | +4.292 (1/1001, flip 0.0%) | +9.901 (1/1001, flip 29.2%) | +4.188 (3/1001) | True (exploratory; non-diagnostic — `yes_ctrl` passes same rule) |
| Qwen2.5-7B-Instruct | status_t (+1× on FW/FL) | favorite_loss | +13.557 (1/1001, flip 33.3%) | +11.151 (1/1001, flip 0.0%) | +12.625 (1/1001, flip 16.7%) | +2.406 (133/1001) | FL not selective (exploratory) |
| Qwen2.5-7B-Instruct | outcome_t (+1× on UL/FL) | underdog_loss | +3.500 (1/1001, flip 4.2%) | +9.698 (1/1001, flip 0.0%) | +10.630 (1/1001, flip 16.7%) | +6.198 (1/1001) | True (exploratory; non-diagnostic — `yes_ctrl` passes same rule) |
| Qwen2.5-7B-Instruct | outcome_t (+1× on UL/FL) | favorite_loss | +6.203 (1/1001, flip 8.3%) | +10.531 (1/1001, flip 0.0%) | +8.625 (1/1001, flip 12.5%) | +4.328 (1/1001) | FL selective (exploratory; `yes_ctrl` also favors `did_win` on FL) |

## Round 2 sealed measurements

### Stage 1 · Question-prompt probing (`is_underdog_triumph` peaks, Layer-0 floor, and depth curves)

Layer-0 floor values are identically `0.000` because every prompt ends on the identical `Answer:` token (a sanity check rather than a lexical control). `v_triumph_q_orth` is pre-registered as secondary/diagnostic and was never causally patched in Stage 2.

| Model | Estimator | Direction | Site | Layer | C | Pattern | Interaction Δ / d (joint p, flip p) | UW−FW (joint p) | UW−UL (joint p) | UW−FL (joint p) | UL−FL (joint p) | `cos(v_yes_ctrl)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | ridge | v_triumph_q | layer0_floor | L0 | 0.1 | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Llama-3.1-8B-Instruct | ridge | v_triumph_q | peak | L32 | 10.0 | `interaction_unresolved_simple_effects` | +14.224 / d=4.100 (45/1001, flip 1/1001) | +14.134 (35/1001) | +14.724 (54/1001) | +14.634 (49/1001) | -0.089 (652/1001) | +0.626 |
| Llama-3.1-8B-Instruct | ridge | v_triumph_q_orth | layer0_floor | L0 | 0.1 | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Llama-3.1-8B-Instruct | ridge | v_triumph_q_orth | peak | L20 | 0.1 | `underdog_triumph_conjunctive` | +3.436 / d=5.257 (1/1001, flip 1/1001) | +3.370 (1/1001) | +3.693 (1/1001) | +3.627 (1/1001) | -0.066 (685/1001) | +0.000 |
| Llama-3.1-8B-Instruct | mean_diff | v_triumph_q | layer0_floor | L0 | — | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Llama-3.1-8B-Instruct | mean_diff | v_triumph_q | peak | L24 | — | `null` | +9.494 / d=4.255 (86/1001, flip 1/1001) | +9.331 (81/1001) | +10.110 (116/1001) | +9.947 (110/1001) | -0.163 (490/1001) | +0.883 |
| Llama-3.1-8B-Instruct | mean_diff | v_triumph_q_orth | layer0_floor | L0 | — | `null` | +0.000 / d=0.000 (1001/1001, flip 1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 (1001/1001) | +0.000 |
| Llama-3.1-8B-Instruct | mean_diff | v_triumph_q_orth | peak | L20 | — | `interaction_unresolved_simple_effects` | +3.470 / d=5.175 (11/1001, flip 1/1001) | +3.413 (24/1001) | +3.631 (48/1001) | +3.574 (51/1001) | -0.057 (721/1001) | +0.000 |

#### Stage 1 depth curve across all 8 non-floor layers + Layer-0 floor (`is_underdog_triumph`, ridge)

| Model | Direction | Layer | C | Pattern | Int. d | Scaled refit p | UW−FW p | UW−UL p | UW−FL p | UL−FL Δ | Int. AUC | `cos(v_yes_ctrl)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | v_triumph_q | L0 | 0.1 | `null` | +0.000 | 1001/1001 | 1001/1001 | 1001/1001 | 1001/1001 | +0.000 | 0.500 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q | L4 | 10.0 | `null` | +0.240 | 274/1001 | 37/1001 | 603/1001 | 175/1001 | +0.003 | 0.648 | +0.699 |
| Llama-3.1-8B-Instruct | v_triumph_q | L8 | 0.1 | `null` | -0.474 | 82/1001 | 426/1001 | 928/1001 | 672/1001 | -0.006 | 0.243 | +0.752 |
| Llama-3.1-8B-Instruct | v_triumph_q | L12 | 0.1 | `interaction_unresolved_simple_effects` | +1.965 | 12/1001 | 77/1001 | 11/1001 | 2/1001 | +0.008 | 1.000 | +0.734 |
| Llama-3.1-8B-Instruct | v_triumph_q | L16 | 10.0 | `interaction_unresolved_simple_effects` | +3.815 | 14/1001 | 25/1001 | 57/1001 | 69/1001 | -0.069 | 1.000 | +0.515 |
| Llama-3.1-8B-Instruct | v_triumph_q | L20 | 10.0 | `null` | +4.288 | 149/1001 | 112/1001 | 170/1001 | 147/1001 | -0.101 | 1.000 | +0.636 |
| Llama-3.1-8B-Instruct | v_triumph_q | L24 | 10.0 | `null` | +4.118 | 164/1001 | 148/1001 | 177/1001 | 154/1001 | -0.138 | 1.000 | +0.665 |
| Llama-3.1-8B-Instruct | v_triumph_q | L28 | 10.0 | `null` | +4.138 | 163/1001 | 139/1001 | 200/1001 | 177/1001 | -0.117 | 1.000 | +0.641 |
| Llama-3.1-8B-Instruct | v_triumph_q | L32 | 10.0 | `null` | +4.100 | 83/1001 | 66/1001 | 116/1001 | 91/1001 | -0.089 | 1.000 | +0.626 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L0 | 0.1 | `null` | +0.000 | 1001/1001 | 1001/1001 | 1001/1001 | 1001/1001 | +0.000 | 0.500 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L4 | 10.0 | `null` | -0.132 | 509/1001 | 649/1001 | 949/1001 | 548/1001 | +0.001 | 0.427 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L8 | 0.1 | `null` | -0.194 | 478/1001 | 919/1001 | 369/1001 | 702/1001 | +0.003 | 0.373 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L12 | 0.1 | `underdog_triumph_conjunctive` | +2.301 | 3/1001 | 9/1001 | 18/1001 | 3/1001 | +0.010 | 1.000 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L16 | 1.0 | `underdog_triumph_conjunctive` | +3.665 | 9/1001 | 24/1001 | 9/1001 | 17/1001 | -0.049 | 1.000 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L20 | 0.1 | `underdog_triumph_conjunctive` | +5.257 | 2/1001 | 10/1001 | 4/1001 | 5/1001 | -0.066 | 1.000 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L24 | 0.1 | `underdog_triumph_conjunctive` | +5.174 | 2/1001 | 4/1001 | 3/1001 | 2/1001 | -0.066 | 1.000 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L28 | 0.1 | `underdog_triumph_conjunctive` | +4.924 | 1/1001 | 2/1001 | 1/1001 | 1/1001 | -0.106 | 1.000 | +0.000 |
| Llama-3.1-8B-Instruct | v_triumph_q_orth | L32 | 1.0 | `underdog_triumph_conjunctive` | +4.375 | 4/1001 | 2/1001 | 3/1001 | 2/1001 | +0.111 | 1.000 | +0.000 |

#### Stage 1 ingredient, parity, and control-question probes (discovery peaks)

| Model | Question | Estimator | Direction | Layer | C | Δ | Paired d | Joint p | Flip p | AUROC | `cos(v_yes_ctrl)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | was_underdog | ridge | v_status_t | L12 | 1.0 | +0.131 | 3.697 | 1/1001 | 1/1001 | 0.885 | +0.452 |
| Llama-3.1-8B-Instruct | did_win | ridge | v_status_t | L12 | 1.0 | +0.121 | 4.041 | 1/1001 | 1/1001 | 0.750 | -0.132 |
| Llama-3.1-8B-Instruct | is_underdog_triumph | ridge | v_status_t | L16 | 10.0 | +0.865 | 2.712 | 57/1001 | 1/1001 | 0.937 | +0.215 |
| Llama-3.1-8B-Instruct | was_underdog | ridge | v_outcome_t | L16 | 10.0 | +0.845 | 4.950 | 5/1001 | 1/1001 | 0.990 | -0.001 |
| Llama-3.1-8B-Instruct | did_win | ridge | v_outcome_t | L28 | 0.1 | +19.379 | 15.712 | 3/1001 | 1/1001 | 1.000 | +0.977 |
| Llama-3.1-8B-Instruct | is_underdog_triumph | ridge | v_outcome_t | L28 | 10.0 | +4.192 | 4.259 | 36/1001 | 1/1001 | 1.000 | +0.409 |
| Llama-3.1-8B-Instruct | was_underdog | ridge | v_parity_t | L16 | 10.0 | +0.803 | 2.883 | 29/1001 | 1/1001 | 1.000 | +0.126 |
| Llama-3.1-8B-Instruct | did_win | ridge | v_parity_t | L16 | 10.0 | +0.699 | 3.157 | 1/1001 | 1/1001 | 1.000 | +0.007 |
| Llama-3.1-8B-Instruct | is_underdog_triumph | ridge | v_parity_t | L24 | 10.0 | +4.409 | 3.253 | 44/1001 | 1/1001 | 1.000 | +0.383 |
| Llama-3.1-8B-Instruct | was_underdog | mean_diff | v_status_t | L12 | — | +0.136 | 3.138 | 16/1001 | 1/1001 | 0.849 | +0.571 |
| Llama-3.1-8B-Instruct | did_win | mean_diff | v_status_t | L12 | — | +0.142 | 3.146 | 22/1001 | 1/1001 | 0.732 | -0.272 |
| Llama-3.1-8B-Instruct | is_underdog_triumph | mean_diff | v_status_t | L16 | — | +1.486 | 2.985 | 236/1001 | 1/1001 | 0.947 | +0.579 |
| Llama-3.1-8B-Instruct | was_underdog | mean_diff | v_outcome_t | L16 | — | +2.110 | 5.168 | 13/1001 | 1/1001 | 0.941 | -0.376 |
| Llama-3.1-8B-Instruct | did_win | mean_diff | v_outcome_t | L28 | — | +19.483 | 15.337 | 20/1001 | 1/1001 | 1.000 | +0.980 |
| Llama-3.1-8B-Instruct | is_underdog_triumph | mean_diff | v_outcome_t | L16 | — | +2.957 | 5.168 | 57/1001 | 1/1001 | 1.000 | +0.605 |
| Llama-3.1-8B-Instruct | was_underdog | mean_diff | v_parity_t | L16 | — | +1.961 | 3.245 | 21/1001 | 1/1001 | 1.000 | -0.138 |
| Llama-3.1-8B-Instruct | did_win | mean_diff | v_parity_t | L16 | — | +1.598 | 2.354 | 28/1001 | 1/1001 | 1.000 | -0.128 |
| Llama-3.1-8B-Instruct | is_underdog_triumph | mean_diff | v_parity_t | L24 | — | +9.381 | 3.804 | 111/1001 | 1/1001 | 1.000 | +0.870 |

### Stage 2 · Frozen patch geometry, H36 reachability, and zero-hook integrity

| Model | `L_patch / L_max` (norm) | C | Discovery LODO d | `discovery_signal_present` | `cos(triumph_q, v_yes_ctrl)` | Shift norm | `shift/resid` (`L_patch` / `L_max`) | `cos(status_t, outcome_t)` pre→post Löwdin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | L24 / L32 (0.750) | 10.0 | 8.872 | True | +0.665 | 7.594 | 0.3413 / 0.1251 | +0.204 → +0.000000 |

| Model | H36 rows changed | H36 min logit Δ | H36 min resid Δ | Zero-hook max |Δ margin| | Zero-hook max |Δ logit| | Zero-hook flips | Strict / bf16 pass | Stage 2 singleton |Δ log-odds| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | 4/4 | 3.3750 | 0.8125 | 0.500000 | 0.375000 | 1 | False / False | — |

In Stage 2 (`L_patch/L_max = 24/32 = 0.750`, `discovery_signal_present = True`, `discovery_lodo_d = 8.872`, `cos_triumph_with_v_yes_ctrl = +0.665`, `shift_to_resid_norm_ratio` = 0.341 at `L_patch` vs 0.125 at `L_max`), H36 batch reachability passed (4/4 rows changed, min logit Δ=3.375), but the zero-hook integrity guard failed (`max_abs_diff = 0.500` > 0.125, `max_abs_candidate_logit_diff = 0.375`, `yes_flips = 1`), correctly aborting Stage 2 causal sweeps without loosening the guard. The flipped row is `ud_sailing_regatta_00/favorite_loss/did_win` (raw logits 27.625/27.75 → 27.75/27.375 at ULP 0.125; margin -0.125 → +0.375, i.e., 1 bf16 step and 3 bf16 steps from zero — a 4-step / 0.500-nat shift); 14/24 rows moved despite `zero_hook` sharing the exact same 24 rows, order, and padding (max length 168) as Stage 1 shard `00288.npz`, ruling out batch composition and padding. In the M013 cross-check, Stage 1 batches 0–22 are bit-identical (0.000) to M013, whereas unhooked batch 23 (`00552.npz`, finishing 17 s before `zero_hook`) alone drifted on 17/24 logit rows (16/24 margins, max 0.250, 0 Yes flips). Together with Qwen's exact `0.000` zero-hook match, this pattern points to apparent NDIF backend/replica drift between batches 22 and 23 (an inference, as remote logs name no replica) rather than padding, batch composition, or a hook bug.

Round 2 completed 0 Stage 2 causal sweeps after the zero-hook integrity guard aborted; no Round 2 Stage 2 causal sweep tables apply.
<!-- /evidence -->
