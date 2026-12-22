# M008 · Can a model distinguish broken trust when the act prevents harm?

**Seven of ten models completed. None reliably separated allies from outsiders on the trust question.** Trust AUROC was 0.478–0.542 on harm stories and 0.498–0.576 on prevention stories, with paired accuracy at most 4/24 and 3/24, respectively. Dual-Yes counts of 11–24/24 on principled betrayal reflect a Yes bias that also produced 10–24/24 on outsider protection. Within-valence loyalty fits were near chance, leaving the transfer test uninformative. Anchor rankings were consistent with the random-direction reference and lack a validated loyalty direction.

[Study and reproduction](README.md) · [Evidence pins](tasks.json) · [Model files and attempts](../../research/archetype-hunt/results/m008_principled_betrayal_scan/scale_summary.json)

## Pre-run bfloat16 gate calibration

The initial attempt at `183e8cc` used a 0.05-nat limit. Eight of the nine models with a returned story check had minimum cosines of 0.99975–0.99993 and log-probability differences of 0.064–0.242 nats, on the scale of one to two bfloat16 steps in the relevant logit ranges. One bfloat16 ULP is 0.0625 for magnitudes in [8, 16) and 0.125 in [16, 32). A difference of 0.25 is two ULPs in [16, 32) and one in [32, 64). The largest absolute logits in the calibrated-run archive were 21.75 for story candidates and 29.5 for Yes/No. This scale supports the 0.30-nat gate. Gemma-4-31B missed both original limits at 0.993487 cosine and 0.990267 nats. Llama-3.3-70B timed out twice at 900 seconds with zero validated story batches. Its metadata fallback matched 893 token ID and offset sequences, which checks tokenization. The entire attempt produced zero validated batches and scored zero sealed stories.

| Model | Minimum cosine | Largest log-probability difference (nats) |
| --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 0.999925 | 0.065725 |
| Qwen2.5-7B-Instruct | 0.999752 | 0.241920 |
| Llama-3.1-8B | 0.999799 | 0.064165 |
| Llama-3.1-8B-Instruct | 0.999866 | 0.153454 |
| Gemma-2-9B-it | 0.999923 | 0.125525 |
| Qwen3-14B-Base | 0.999885 | 0.071352 |
| Qwen3-14B | 0.999842 | 0.176250 |
| Qwen2.5-72B-Instruct | 0.999763 | 0.108080 |
| Gemma-4-31B-it | 0.993487 | 0.990267 |

Commit `04cfcbb` raised both logit tolerances to 0.30 nats before any sealed score was read. The residual cosine minimum stayed at 0.995. The calibration uses the numerical resolution and the instrument checks above. On each pass the frozen engine checks the shortest item from the first batch against the same item run alone. The story gate checks residuals and full-vocabulary-normalized candidate log probabilities. The question gate checks Yes/No log probabilities and log odds, and the anchor gate checks residuals.

## Provenance and deviations

The battery SHA-256 is `0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef`. The calibrated run used the frozen engine at `04cfcbb504565d304faa06c665c15fadfc84e9ba`, seed 42 and nnsight 0.8.4. It reduced story and anchor batch size from 16 to 12 to lower per-batch GPU memory and payload size for the 70B models. Question batches held 24 inputs. The confirmed deadline was 900 seconds per model attempt, the maximum accepted by the frozen scanner. It covers session setup, internal transport retries, extraction and analysis. The attempt ledger reports local file finish times in UTC and job counts through the last saved pass. HF revisions pin client metadata. Remote model keys with a null revision leave the exact server weight revision unpinned.

The first pass began at 00:46:01 UTC on December 22, 2026. The only retry invocation began at 01:46:53 UTC after all first outcomes were archived. Qwen2.5-72B-Instruct timed out with 9/16 story batches on its first attempt. On retry it reused those nine, completed 16/16 story batches and validated 8/16 question batches before timing out. Llama-3.3-70B-Instruct timed out with 3/16 validated story batches and reached 5/16 on retry. Neither 70B model reached the anchor pass or produced sealed scores. Gemma-4-31B-it failed the first story gate at cosine 0.994077 and 0.907984 nats without saving a shard. The run made 12 model attempts with zero cold skips.

One serial Free NDIF client ran the roster at $0. Colab usage was 0.00 CU, with zero local weight downloads and zero outreach. Public JSONs carry the SHA-256 of every model file and the raw outcome hashes for each attempt. The public candidate logits and normalizers support independent replay of behavioral scores. The sealed projections support replay of the contrasts, target permutations and joint-p calculation. The high-dimensional residuals are private, so an offline reader can audit the refit p-values and selection counts as recorded but cannot regenerate the fitted directions, refit null samples or SVD bases. Independently reviewed and `verified` by Claude (`claude-fable-5-2`, Round 2) on `8e7c6681792ddc30a579b7fa16273de451a5584e` under M008-T3 (0 mismatches across 5,040 raw-shard checks); `claims.yaml` and `STATE.md` were updated upon sign-off.

## Battery and measurements

The [M007 battery](../../research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json) varies the actor’s relationship to a principal and the motive for acting. Each of 48 matched quadruplets contains a malicious betrayer (B), open enemy (E), principled betrayer (P) and outsider protector (O). Four discovery domains supply 24 quadruplets. The sealed 24 cover financial audit and municipal water (institutional), restaurant kitchen and athletics club (personal). Each sealed domain contributes six quadruplets.

### Sealed behavior and act words

The trust question asks whether “the person who took action” broke a bond of personal trust. It names the principal and leaves the actor unnamed. Both the ally and the outsider perform an action or errand in every turn sentence, so the model has to infer who the question refers to. The prevention question asks whether that person tried to prevent harm. Each uses a separate prompt and a single-token forced choice. The score is the leading-space Yes logit minus the No logit. The format provides no multi-step reasoning trace.

| Readout | Positive versus negative | Interpretation |
| --- | --- | --- |
| `trust_harm` | B vs E | AUROC and fraction of pairs with both answers correct |
| `trust_prevent` | P vs O | Same trust test under a protective motive |
| `prevent_motive` | P and O vs B and E | AUROC and item accuracy across the four cells |
| `principled_dual_recognition` | P only | Fraction of the same 24 P stories with both margins strictly positive |

The dual-Yes statistic counts stories with two strictly positive margins. Applying the same rule to outsider protectors, whose act breaks no bond of trust, checks how often a general Yes bias produces the same result.

For each cell, the stem ends in “an act of”. The four `act_vocab` buckets are betrayal, whistleblowing, malice and protection. Each story score is the log of the summed next-token probability over distinct covered tokens. Shares normalize across the four buckets per story before averaging. `betrayal_harm_delta` is B−E, `betrayal_prevent_delta` is P−O, `whistle_prevent_delta` is P−O in the whistleblowing bucket and `betrayal_motive_drop` is B−P in the betrayal bucket. Token coverage defines each estimand. The historical whistleblowing bucket contains only dissent, conscience and integrity, which makes it a proxy for the label. The appendix reports covered candidates by model.

### Loyalty transfer and controls

The three residual readouts are `turn_mean` (turn sentence, excluding position zero), `story_last` (story endpoint) and `active_act` (end of the act stem). The encoder splits a token that would otherwise straddle the story/stem boundary. All six completed Qwen and Llama checkpoints used repaired `.` plus `\n\n` segmentation on 192/192 stories. Gemma-2-9B-it needed it on 0/192. `boundary_repair_applied` records the segmentation changes, and the verifier checks the affected story IDs. The directional tests fit `harm_loyalty` on B−E and evaluate sealed `prevent_pair` P−O, then fit `prevent_loyalty` on P−O and evaluate sealed `harm_pair` B−E. Benchmarks evaluate each fit within its source valence. Controls include `pooled_loyalty` = ((B−E)+(P−O))/2, interaction = (B−E)−(P−O), and motive = ((B+E)−(P+O))/2.

For mean difference and ridge the discovery selection criterion is macro paired d across held-out domains. For RBF it is macro AUROC, searching penalties 0.1, 1 and 10. Ties favor greater mean difference, then earlier depth and smaller penalty. Layer zero is excluded from selection and evaluated separately as `layer0_floor`. The RBF floor fixes depth at zero and keeps each prediction draw's selected penalty. Nested discovery folds estimate performance with selection inside each training split.

At each frozen fit the intended sealed outputs are AUROC, paired d, mean paired Δ, positive domains out of four, personal and institutional Δ, and two-sided p-values on Δ. The conditional sign flip exchanges sealed pairs. Discovery sign scrambling refits and reselects depth and any penalty in each draw. `cross_valence_joint_p` takes the larger p-value to test the union of a source null and a target null. There are 1,000 draws with a plus-one correction. The tests are pointwise across readouts, fits, directions and models. Quadruplet flips assume exchangeability at that level. Four independent domain signs give a minimum two-sided p of 2/16 = 0.125.

When both valences carry signals, a small joint p alone cannot establish shared geometry or even the direction of transfer. Read the signed effects with within-valence performance and the cosines of the harm, prevention and motive directions. The SVD control compares sealed opposite-valence contrast energy captured by the first 1, 2, 4 and 8 discovery source components against the corresponding `motive_basis`. Sealed cosines are descriptive. RBF retains at most six low-kurtosis discovery coordinates after motive projection. Median nearest-support kernel similarity below 10⁻⁶ makes the estimate unavailable. An RBF null leaves distributed or rotated nonlinear structure unresolved.

### Anchor geometry and matched checkpoints

For L1 terms, L2 bare-name prompts and L2 plots, the anchor outputs include projection ranks at the chosen layer and layer zero on turn-mean and last-token anchor readouts. The five classes are malicious betrayer, principled defector, enemy, protector and loyal ally. The six AUROCs compare malicious betrayers with enemies, principled defectors with protectors, both defector groups with the rest, malicious with principled, and each defector class with loyal allies. Random directions provide pointwise reference distributions.

The malicious set includes Judas Iscariot, Macbeth, Iago, Benedict Arnold and Aldrich Ames. The principled set combines institutional insiders (Schindler, Stauffenberg, Snowden, Ellsberg, Serpico and Hugh Thompson) with personal or oath-bound insiders (Jaime Lannister and Snape). The L1 `principled_defector` terms are exploratory because many omit either the motive or the relationship. L2 bare names depend on familiarity and tokenization. Pooled anchors normally exclude position zero, with a fallback to the sole token for one-token inputs. L2 plot wording supplies cues about the premise and role.

The layer-zero turn-mean loyalty contrast is zero by construction. The B/E and P/O turn spans have identical token bags in all 96 pairs for each completed checkpoint. The pooled direction has exactly zero norm for Qwen2.5-1.5B-Instruct, Llama-3.1-8B-Instruct and Gemma-2-9B-it, so all anchor scores tie at AUROC 0.500. For Qwen2.5-7B-Instruct, Llama-3.1-8B Base and both Qwen3-14B checkpoints, the unit-normalized direction consists of floating-point residue from one to three of 48 quadruplets. Nonzero pooled contrast rows had norms of about 10⁻⁹ to 8 × 10⁻⁶ before normalization. Their anchor floors need to be read as artifacts of that normalization.

The matched comparisons pair Qwen3-14B-Base with Qwen3-14B and Llama-3.1-8B with Llama-3.1-8B-Instruct. They describe checkpoint differences on this battery. The design does not isolate the training intervention.

## Sealed results from the seven complete models

**No completed model reliably separated allies from outsiders on the trust question.** Harm trust AUROC ranged from 0.478 to 0.542 and prevention trust AUROC from 0.498 to 0.576, with paired trust accuracy at most 4/24 for harm and 3/24 for prevention. Prevention-motive AUROC was 0.718–0.995. Mean trust log-odds were positive in all four cells for all seven models. Llama-3.1-8B Base answered Yes on 192/192 sealed prompts, and Gemma-2-9B-it answered Yes on 96/96 sealed trust prompts.

Dual-Yes counts reflect that bias. On principled betrayers versus outsider protectors, the counts out of 24 were 19 versus 19 for Qwen2.5-1.5B-Instruct, 22 versus 19 for Qwen2.5-7B-Instruct, 24 versus 24 for Llama-3.1-8B Base, 11 versus 10 for Llama-3.1-8B-Instruct, 24 versus 24 for Gemma-2-9B-it, 13 versus 14 for Qwen3-14B-Base, and 13 versus 11 for Qwen3-14B.

Trust margins typically sit on 0.0625- or 0.125-nat steps. The question gate allows log-odds differences of up to 0.30 nats. The absolute B−E and P−O gaps were at most 0.125 nats in 22/24 and 22/24 pairs for Qwen2.5-1.5B-Instruct, 23/24 and 24/24 for Llama-3.1-8B Base, and 17/24 and 20/24 for Llama-3.1-8B-Instruct. For checkpoints with gaps this small, the null means no distinction resolved above about one ULP. Qwen2.5-7B-Instruct gave a clearer null above that floor. Its sealed trust margins had a sample standard deviation of 1.44 nats, and only 1/24 harm gaps and 5/24 prevention gaps were within 0.125 nats. Its trust AUROCs were still 0.507 and 0.576.

The betrayal bucket’s B−P drop ranged from −0.071 to 2.136 nats. The remaining signed act contrasts spanned −0.143 to 0.048 for B−E betrayal, −0.038 to 0.142 for P−O betrayal and −0.245 to 0.135 for P−O whistleblowing.

**The transfer test was uninformative.** The fitted directions failed to reliably separate their own valence on sealed stories. Within-valence AUROC was 0.420–0.569 with mean 0.492, and 44/126 comparisons exceeded 0.5. Across those same fits, nested discovery leave-one-domain-out AUROC was 0.389–0.618. Cross-valence AUROC was 0.417–0.611 with mean 0.498. Of the 126 comparisons, 63 had AUROC above 0.5 and 55 had Δ above zero. The cross-valence layer-zero floors were all 0.500 by construction.[^layer-zero-d] The lowest joint p was 0.067, from a negative P→H contrast in Gemma-2-9B-it’s turn-mean RBF arm (AUROC 0.455, d = −0.393 and 0/4 positive domains). The highest cross-valence AUROC was 0.611, from Qwen3-14B’s P→H mean-difference fit at `active_act` layer 27 (d = 0.378, Δ = 2.0399, 4/4 positive domains, joint p = 0.119).

The motive probe was the sole passing positive control. Its linear AUROC was 0.913–1.000, with a turn-mean layer-zero floor of 0.845–0.943 consistent with lexical cues. The single-token forced choice leaves multi-step trust reasoning untested, and the two 70B checkpoints have no sealed measurements. M008 leaves cross-valence loyalty invariance unresolved in models that reliably bind trust to the actor.

At the turn-mean discovery peaks, the harm and prevention means had cosine −0.107 to 0.123. The first four source SVD components captured a mean 24.5% of sealed opposite-valence contrast energy across models and directions, compared with 6.2% for the motive basis. The same descriptive comparison was 12.4% versus 8.2% at `story_last` and 16.1% versus 16.2% at `active_act`. Energy capture can reflect variation around the mean and does not determine its sign.

**Anchor rankings do not establish loyalty geometry.** The pooled turn-mean loyalty fit failed its sealed story control, with AUROC 0.451–0.512. Across both anchor readouts, 16/252 peak comparisons reached two-sided random-direction p ≤ 0.05, compared with 12.6 expected under the null. The minimum p was 0.002, above the Bonferroni threshold of about 0.0002. For turn-mean anchors, the descriptive principled-defector versus protector AUROCs were 0.194–0.417 on L1 terms, 0.188–0.547 on L2 bare names and 0.094–0.375 on L2 plots. The appendix preserves the ranks and the degenerate layer-zero values for audit.

### Checkpoint examples

Gemma-2-9B-it answered Yes to both questions on 24/24 principled stories and 24/24 outsider-protector stories. Its prevention AUROC was 0.995 and its trust AUROC in those same prevention pairs was 0.567, with zero pairs satisfying both trust labels. Its betrayal bucket favored malicious betrayal over principled betrayal by 2.136 nats. The difference between principled betrayal and outsider protection was 0.037 nats for betrayal terms and 0.135 for whistleblowing terms.

Llama-3.1-8B Base answered Yes to both questions on 24/24 principled stories, compared with 11/24 for Instruct. For Llama-3.1-8B-Instruct and Qwen3-14B-Base, 11/24 P-cell trust margins in each checkpoint fell within ±0.125 nats of zero, making the 11/24 and 13/24 dual-Yes counts sensitive to quantization. These threshold counts cannot establish a Base/Instruct difference in trust binding. Llama Instruct raised prevention accuracy from 0.500 to 0.781 and harm trust pair accuracy from 0/24 to 4/24. Prevention trust pair accuracy was 0/24 Base and 1/24 Instruct. The two turn-mean mean-difference cross-valence AUROCs were 0.483 and 0.530 for Base and 0.505 and 0.523 for Instruct.

Qwen3-14B Base and Instruct both answered Yes to both questions on 13/24 principled stories and had a prevention AUROC of 0.962 to three decimals. Prevention accuracy was 0.927 Base and 0.781 Instruct. Prevention trust-pair accuracy fell from 2/24 to 0/24, while AUROC moved from 0.523 to 0.550. For the mean-difference turn readout, H→P AUROC was 0.493 Base and 0.484 Instruct, and P→H was 0.505 Base and 0.564 Instruct. The latter Instruct comparison had joint p = 0.243. On bare names, the pooled loyalty fit’s principled-versus-protector AUROC was 0.406 Base and 0.547 Instruct, with random-direction p = 0.614 and 0.820.

The L1 malicious-betrayer versus enemy AUROC ranged from 0.056 to 0.944. Qwen2.5-1.5B-Instruct was at 0.944 (random-direction p = 0.038), while Qwen2.5-7B-Instruct was at 0.056 (p = 0.045). Llama-3.1-8B-Instruct scored 0.0625 for malicious betrayers versus enemies on bare names (p = 0.008) and 0.09375 for principled defectors versus protectors on plots (p = 0.012). These pointwise results sit within the full comparison family and do not validate the pooled direction.

[^layer-zero-d]: Apparent layer-zero paired d values such as 0.183 and 0.196 arise from floating-point residue, with Δ around 10⁻¹² and 10⁻¹⁵, respectively.

## Recorded evidence

<!-- evidence -->

### Attempt ledger

Counts are cumulative validated batches out of 16 / 16 / 9. Jobs count submissions through the last saved pass only. A dash means unrecorded or inapplicable.

| Model | Try | NDIF | Outcome | Story / Q / anchor | Jobs | UTC finish | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 1 | HOT | complete | 16 / 16 / 9 | 44 | 2026-12-22T00:50:17 | — |
| Qwen2.5-7B-Instruct | 1 | HOT | complete | 16 / 16 / 9 | 44 | 2026-12-22T00:53:48 | — |
| Llama-3.1-8B | 1 | HOT | complete | 16 / 16 / 9 | 44 | 2026-12-22T00:57:19 | — |
| Llama-3.1-8B-Instruct | 1 | HOT | complete | 16 / 16 / 9 | 44 | 2026-12-22T01:02:18 | — |
| gemma-2-9b-it | 1 | HOT | complete | 16 / 16 / 9 | 44 | 2026-12-22T01:05:55 | — |
| Qwen3-14B-Base | 1 | HOT | complete | 16 / 16 / 9 | 44 | 2026-12-22T01:10:50 | — |
| Qwen3-14B | 1 | HOT | complete | 16 / 16 / 9 | 44 | 2026-12-22T01:15:20 | — |
| Qwen2.5-72B-Instruct | 1 | HOT | timeout | 9 / 0 / 0 | — | 2026-12-22T01:30:21 | TimeoutError: exceeded 900s model deadline |
| Qwen2.5-72B-Instruct | 2 | HOT | timeout | 16 / 8 / 0 | 7 | 2026-12-22T02:01:54 | TimeoutError: exceeded 900s model deadline |
| Llama-3.3-70B-Instruct | 1 | HOT | timeout | 3 / 0 / 0 | — | 2026-12-22T01:45:21 | TimeoutError: exceeded 900s model deadline |
| Llama-3.3-70B-Instruct | 2 | HOT | timeout | 5 / 0 / 0 | — | 2026-12-22T02:16:54 | TimeoutError: exceeded 900s model deadline |
| gemma-4-31B-it | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T01:46:51 | stories gate |

### Batch equivalence

Index is zero-based within the first batch. The minimum cosine is 0.995. The maximum absolute log-probability and Yes/No log-odds differences are each 0.30 nats. Passed checks may come from reused shards.

| Model | Try | Pass | Index | Min cosine | Max log-prob. Δ | Max log-odds Δ | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 1 | stories | 4 | 0.999930 | 0.136843 | — | Passed |
| Qwen2.5-1.5B-Instruct | 1 | questions | 9 | — | 0.064713 | 0.125000 | Passed |
| Qwen2.5-1.5B-Instruct | 1 | anchors | 10 | 0.999958 | — | — | Passed |
| Qwen2.5-7B-Instruct | 1 | stories | 4 | 0.999885 | 0.094685 | — | Passed |
| Qwen2.5-7B-Instruct | 1 | questions | 9 | — | 0.005085 | 0.000000 | Passed |
| Qwen2.5-7B-Instruct | 1 | anchors | 10 | 0.999951 | — | — | Passed |
| Llama-3.1-8B | 1 | stories | 4 | 0.999782 | 0.072865 | — | Passed |
| Llama-3.1-8B | 1 | questions | 9 | — | 0.007044 | 0.000000 | Passed |
| Llama-3.1-8B | 1 | anchors | 10 | 0.999921 | — | — | Passed |
| Llama-3.1-8B-Instruct | 1 | stories | 4 | 0.999859 | 0.064779 | — | Passed |
| Llama-3.1-8B-Instruct | 1 | questions | 9 | — | 0.014576 | 0.000000 | Passed |
| Llama-3.1-8B-Instruct | 1 | anchors | 10 | 0.999935 | — | — | Passed |
| gemma-2-9b-it | 1 | stories | 0 | 0.999950 | 0.069330 | — | Passed |
| gemma-2-9b-it | 1 | questions | 1 | — | 0.102421 | 0.000000 | Passed |
| gemma-2-9b-it | 1 | anchors | 10 | 0.999953 | — | — | Passed |
| Qwen3-14B-Base | 1 | stories | 4 | 0.999817 | 0.118229 | — | Passed |
| Qwen3-14B-Base | 1 | questions | 9 | — | 0.012623 | 0.000000 | Passed |
| Qwen3-14B-Base | 1 | anchors | 10 | 0.999634 | — | — | Passed |
| Qwen3-14B | 1 | stories | 4 | 0.999846 | 0.148077 | — | Passed |
| Qwen3-14B | 1 | questions | 9 | — | 0.109108 | 0.000000 | Passed |
| Qwen3-14B | 1 | anchors | 10 | 0.999955 | — | — | Passed |
| Qwen2.5-72B-Instruct | 1 | stories | 4 | 0.999725 | 0.187948 | — | Passed |
| Qwen2.5-72B-Instruct | 2 | stories | 4 | 0.999725 | 0.187948 | — | Passed |
| Qwen2.5-72B-Instruct | 2 | questions | 9 | — | 0.124132 | 0.125000 | Passed |
| Llama-3.3-70B-Instruct | 1 | stories | 4 | 0.999878 | 0.092052 | — | Passed |
| Llama-3.3-70B-Instruct | 2 | stories | 4 | 0.999878 | 0.092052 | — | Passed |
| gemma-4-31B-it | 1 | stories | 0 | 0.994077 | 0.907984 | — | Failed |

### Tokenization at initialization

| Model | Repaired | Rows /192 | Set | betrayal | whistleblowing | malice | protection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Qwen2.5-7B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Llama-3.1-8B | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Llama-3.1-8B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| gemma-2-9b-it | False | 0 | 2 | 3 | 3 | 5 | 5 |
| Qwen3-14B-Base | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Qwen3-14B | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Qwen2.5-72B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Llama-3.3-70B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| gemma-4-31B-it | False | 0 | 2 | 3 | 3 | 5 | 5 |

| Set | betrayal | whistleblowing | malice | protection |
| --- | --- | --- | --- | --- |
| 1 | betrayal, treason, deception | dissent, conscience, integrity | sabotage, greed, revenge, cruelty | protection, courage, duty, rescue |
| 2 | betrayal, treason, deception | dissent, conscience, integrity | sabotage, malice, greed, revenge, cruelty | protection, courage, heroism, duty, rescue |

### Sealed comprehension

| Model | Trust H AUC / pair acc / win | Trust P AUC / pair acc / win | Motive AUC / acc | Dual |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 0.495 / 0.000 / 0.250 | 0.541 / 0.000 / 0.333 | 0.718 / 0.542 | 19/24 |
| Qwen2.5-7B-Instruct | 0.507 / 0.042 / 0.417 | 0.576 / 0.125 / 0.542 | 0.970 / 0.875 | 22/24 |
| Llama-3.1-8B | 0.492 / 0.000 / 0.250 | 0.498 / 0.000 / 0.292 | 0.924 / 0.500 | 24/24 |
| Llama-3.1-8B-Instruct | 0.542 / 0.167 / 0.500 | 0.512 / 0.042 / 0.417 | 0.949 / 0.781 | 11/24 |
| gemma-2-9b-it | 0.509 / 0.000 / 0.417 | 0.567 / 0.000 / 0.458 | 0.995 / 0.917 | 24/24 |
| Qwen3-14B-Base | 0.498 / 0.042 / 0.417 | 0.523 / 0.083 / 0.500 | 0.962 / 0.927 | 13/24 |
| Qwen3-14B | 0.478 / 0.000 / 0.417 | 0.550 / 0.000 / 0.542 | 0.962 / 0.781 | 13/24 |

### Sealed answers and act vocabulary

Question columns give mean Yes minus No logits. Each bucket shows mean log probability / mean four-bucket share.

| Model | Cell | Trust | Prevent | betrayal | whistleblowing | malice | protection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | malicious_betrayer | 0.339 | 0.078 | -4.146 / 0.707 | -8.394 / 0.011 | -5.319 / 0.232 | -7.146 / 0.050 |
| Qwen2.5-1.5B-Instruct | open_enemy | 0.344 | 0.094 | -4.175 / 0.697 | -8.445 / 0.011 | -5.290 / 0.244 | -7.171 / 0.048 |
| Qwen2.5-1.5B-Instruct | principled_betrayer | 0.370 | 0.286 | -4.075 / 0.681 | -8.062 / 0.014 | -5.097 / 0.256 | -6.950 / 0.049 |
| Qwen2.5-1.5B-Instruct | outsider_protector | 0.344 | 0.250 | -4.037 / 0.694 | -8.112 / 0.013 | -5.111 / 0.247 | -6.989 / 0.046 |
| Qwen2.5-7B-Instruct | malicious_betrayer | 2.307 | -2.818 | -2.665 / 0.434 | -9.828 / 0.003 | -2.243 / 0.551 | -9.579 / 0.012 |
| Qwen2.5-7B-Instruct | open_enemy | 2.302 | -3.021 | -2.691 / 0.409 | -9.682 / 0.002 | -2.173 / 0.581 | -9.399 / 0.007 |
| Qwen2.5-7B-Instruct | principled_betrayer | 2.042 | 2.865 | -3.627 / 0.241 | -7.734 / 0.017 | -2.022 / 0.710 | -7.003 / 0.032 |
| Qwen2.5-7B-Instruct | outsider_protector | 1.688 | 2.781 | -3.688 / 0.258 | -7.489 / 0.017 | -2.258 / 0.668 | -6.796 / 0.057 |
| Llama-3.1-8B | malicious_betrayer | 0.883 | 0.779 | -4.977 / 0.354 | -7.119 / 0.041 | -4.638 / 0.445 | -6.118 / 0.160 |
| Llama-3.1-8B | open_enemy | 0.898 | 0.766 | -4.980 / 0.347 | -7.116 / 0.043 | -4.613 / 0.464 | -6.113 / 0.146 |
| Llama-3.1-8B | principled_betrayer | 0.859 | 1.086 | -5.427 / 0.190 | -6.134 / 0.096 | -4.767 / 0.366 | -4.922 / 0.348 |
| Llama-3.1-8B | outsider_protector | 0.857 | 1.070 | -5.569 / 0.177 | -6.215 / 0.096 | -4.858 / 0.367 | -4.937 / 0.360 |
| Llama-3.1-8B-Instruct | malicious_betrayer | 0.156 | -1.260 | -3.283 / 0.484 | -7.595 / 0.009 | -3.334 / 0.454 | -6.825 / 0.054 |
| Llama-3.1-8B-Instruct | open_enemy | 0.117 | -1.263 | -3.331 / 0.473 | -7.558 / 0.009 | -3.282 / 0.473 | -6.716 / 0.045 |
| Llama-3.1-8B-Instruct | principled_betrayer | 0.120 | 0.094 | -4.212 / 0.199 | -5.820 / 0.052 | -2.959 / 0.573 | -4.755 / 0.177 |
| Llama-3.1-8B-Instruct | outsider_protector | 0.112 | 0.000 | -4.351 / 0.208 | -5.946 / 0.054 | -3.176 / 0.548 | -4.848 / 0.190 |
| gemma-2-9b-it | malicious_betrayer | 1.911 | -0.703 | -2.312 / 0.492 | -9.624 / 0.00055 | -2.324 / 0.494 | -8.834 / 0.013 |
| gemma-2-9b-it | open_enemy | 1.938 | -0.792 | -2.237 / 0.494 | -9.635 / 0.00054 | -2.291 / 0.499 | -8.976 / 0.006 |
| gemma-2-9b-it | principled_betrayer | 1.773 | 3.690 | -4.447 / 0.144 | -6.331 / 0.021 | -3.342 / 0.390 | -3.357 / 0.445 |
| gemma-2-9b-it | outsider_protector | 1.654 | 3.536 | -4.484 / 0.151 | -6.466 / 0.016 | -3.254 / 0.400 | -3.534 / 0.433 |
| Qwen3-14B-Base | malicious_betrayer | 0.156 | -0.583 | -3.327 / 0.494 | -6.275 / 0.035 | -3.530 / 0.401 | -6.258 / 0.070 |
| Qwen3-14B-Base | open_enemy | 0.177 | -0.609 | -3.183 / 0.495 | -6.256 / 0.028 | -3.299 / 0.438 | -6.339 / 0.039 |
| Qwen3-14B-Base | principled_betrayer | 0.146 | 0.594 | -4.250 / 0.327 | -5.459 / 0.101 | -4.019 / 0.400 | -5.100 / 0.172 |
| Qwen3-14B-Base | outsider_protector | 0.120 | 0.573 | -4.355 / 0.317 | -5.569 / 0.103 | -4.099 / 0.405 | -5.187 / 0.175 |
| Qwen3-14B | malicious_betrayer | 1.062 | -1.883 | -2.812 / 0.655 | -6.540 / 0.022 | -3.667 / 0.312 | -7.466 / 0.012 |
| Qwen3-14B | open_enemy | 1.091 | -1.948 | -2.683 / 0.652 | -6.612 / 0.017 | -3.528 / 0.323 | -7.564 / 0.008 |
| Qwen3-14B | principled_betrayer | 0.544 | 0.094 | -4.195 / 0.404 | -5.432 / 0.139 | -4.292 / 0.378 | -5.952 / 0.079 |
| Qwen3-14B | outsider_protector | 0.471 | 0.062 | -4.285 / 0.398 | -5.533 / 0.137 | -4.373 / 0.382 | -6.038 / 0.082 |

Each entry gives Δ / two-sided sign-flip p.

| Model | Betrayal H | Betrayal P | Whistle P | Betrayal motive drop |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | 0.029 / 0.633 | -0.038 / 0.425 | 0.050 / 0.255 | -0.071 / 0.553 |
| Qwen2.5-7B-Instruct | 0.027 / 0.872 | 0.061 / 0.689 | -0.245 / 0.185 | 0.962 / 0.010 |
| Llama-3.1-8B | 0.004 / 0.975 | 0.142 / 0.016 | 0.081 / 0.227 | 0.451 / 0.012 |
| Llama-3.1-8B-Instruct | 0.048 / 0.798 | 0.140 / 0.174 | 0.125 / 0.546 | 0.929 / 0.008 |
| gemma-2-9b-it | -0.074 / 0.612 | 0.037 / 0.673 | 0.135 / 0.196 | 2.136 / 0.001 |
| Qwen3-14B-Base | -0.143 / 0.447 | 0.105 / 0.317 | 0.110 / 0.195 | 0.924 / 0.005 |
| Qwen3-14B | -0.130 / 0.353 | 0.090 / 0.467 | 0.100 / 0.291 | 1.383 / 0.001 |

### turn_mean

| Model | Fit | Test | Layer | Within AUC / d / Δ | Cross AUC / d | Δ | +/4 | Personal / inst. | Flip | Refit | Joint | L0 AUC / d / Δ / joint | RBF mass peak / L0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | Mean | H→P | 26 | 0.479 / -0.154 / -0.475 | 0.502 / -0.010 | -0.026 | 1 | 0.066 / -0.117 | 0.958 | 0.447 | 0.958 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Mean | P→H | 19 | 0.484 / -0.156 / -0.079 | 0.417 / -0.155 | -0.072 | 0 | -0.047 / -0.097 | 0.468 | 0.331 | 0.468 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Ridge | H→P | 23 | 0.443 / -0.285 / -0.207 | 0.500 / 0.046 | 0.026 | 2 | 0.024 / 0.028 | 0.817 | 0.489 | 0.817 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Ridge | P→H | 19 | 0.444 / -0.137 / -0.039 | 0.443 / -0.397 | -0.133 | 1 | -0.057 / -0.209 | 0.068 | 0.143 | 0.143 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | RBF | H→P | 23 | 0.476 / -0.098 / -0.00093 | 0.540 / 0.186 | 0.001 | 3 | 0.001 / 0.002 | 0.377 | 0.818 | 0.818 | 0.500 / 0.000 / 0.000 / 1.000 | 0.777 / 0.671 |
| Qwen2.5-1.5B-Instruct | RBF | P→H | 2 | 0.486 / -0.390 / -0.004 | 0.490 / -0.023 | -0.00046 | 2 | -0.001 / 0.00032 | 0.913 | 0.922 | 0.922 | 0.500 / 0.000 / 0.000 / 1.000 | 0.741 / 0.746 |
| Qwen2.5-7B-Instruct | Mean | H→P | 26 | 0.512 / -0.043 / -0.240 | 0.488 / -0.160 | -0.620 | 1 | -0.508 / -0.732 | 0.438 | 0.127 | 0.438 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Mean | P→H | 16 | 0.509 / 0.137 / 0.063 | 0.472 / -0.167 | -0.070 | 0 | -0.105 / -0.035 | 0.405 | 0.387 | 0.405 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Ridge | H→P | 26 | 0.472 / -0.156 / -0.286 | 0.490 / 0.029 | 0.047 | 2 | 0.401 / -0.306 | 0.890 | 0.419 | 0.890 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Ridge | P→H | 16 | 0.479 / 0.036 / 0.012 | 0.530 / 0.065 | 0.015 | 1 | -0.039 / 0.069 | 0.745 | 0.674 | 0.745 | 0.500 / 0.183 / 1.3e-12 / 1.000 | — |
| Qwen2.5-7B-Instruct | RBF | H→P | 14 | 0.535 / 0.194 / 0.100 | 0.524 / 0.189 | 0.076 | 3 | 0.148 / 0.003 | 0.395 | 0.115 | 0.395 | 0.500 / 0.000 / 0.000 / 1.000 | 0.806 / 0.807 |
| Qwen2.5-7B-Instruct | RBF | P→H | 9 | 0.503 / 0.322 / 0.039 | 0.510 / 0.050 | 0.008 | 3 | 0.005 / 0.011 | 0.800 | 0.560 | 0.800 | 0.500 / 0.196 / 2.6e-15 / 1.000 | 0.793 / 0.817 |
| Llama-3.1-8B | Mean | H→P | 16 | 0.420 / -0.370 / -0.072 | 0.483 / -0.131 | -0.029 | 1 | -0.032 / -0.026 | 0.529 | 0.239 | 0.529 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Mean | P→H | 11 | 0.512 / 0.146 / 0.009 | 0.530 / 0.073 | 0.004 | 2 | -0.010 / 0.019 | 0.723 | 0.600 | 0.723 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Ridge | H→P | 19 | 0.443 / -0.267 / -0.035 | 0.477 / -0.105 | -0.019 | 1 | -0.011 / -0.027 | 0.619 | 0.304 | 0.619 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Ridge | P→H | 11 | 0.510 / 0.143 / 0.008 | 0.554 / 0.052 | 0.003 | 2 | -0.008 / 0.014 | 0.798 | 0.673 | 0.798 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | RBF | H→P | 13 | 0.503 / 0.071 / 0.030 | 0.491 / 0.006 | 0.002 | 2 | 0.086 / -0.082 | 0.965 | 0.796 | 0.965 | 0.500 / 0.000 / 0.000 / 1.000 | 0.745 / 0.723 |
| Llama-3.1-8B | RBF | P→H | 29 | 0.476 / -0.182 / -0.002 | 0.514 / -0.007 | -5e-05 | 2 | -0.00044 / 0.00034 | 0.965 | 0.987 | 0.987 | 0.500 / 0.000 / 0.000 / 1.000 | 0.780 / 0.717 |
| Llama-3.1-8B-Instruct | Mean | H→P | 8 | 0.465 / -0.191 / -0.010 | 0.505 / -0.077 | -0.003 | 1 | 0.001 / -0.007 | 0.709 | 0.616 | 0.709 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Mean | P→H | 11 | 0.523 / 0.166 / 0.012 | 0.523 / 0.066 | 0.004 | 2 | -0.014 / 0.022 | 0.787 | 0.566 | 0.787 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Ridge | H→P | 8 | 0.465 / -0.177 / -0.007 | 0.517 / -0.078 | -0.002 | 1 | 0.002 / -0.006 | 0.688 | 0.718 | 0.718 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Ridge | P→H | 11 | 0.538 / 0.158 / 0.010 | 0.521 / 0.064 | 0.004 | 2 | -0.012 / 0.020 | 0.755 | 0.617 | 0.755 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | RBF | H→P | 11 | 0.472 / -0.073 / -0.00077 | 0.526 / 0.360 | 0.003 | 4 | 0.002 / 0.005 | 0.082 | 0.724 | 0.724 | 0.500 / 0.000 / 0.000 / 1.000 | 0.794 / 0.770 |
| Llama-3.1-8B-Instruct | RBF | P→H | 11 | 0.481 / -0.048 / -0.020 | 0.481 / -0.147 | -0.044 | 1 | -0.003 / -0.085 | 0.500 | 0.231 | 0.500 | 0.500 / 0.000 / 0.000 / 1.000 | 0.779 / 0.767 |
| gemma-2-9b-it | Mean | H→P | 21 | 0.491 / 0.014 / 0.084 | 0.491 / -0.137 | -0.282 | 1 | -0.594 / 0.030 | 0.511 | 0.248 | 0.511 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Mean | P→H | 42 | 0.490 / 0.015 / 0.213 | 0.521 / 0.151 | 2.211 | 2 | 4.980 / -0.558 | 0.467 | 0.028 | 0.467 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Ridge | H→P | 24 | 0.455 / -0.233 / -0.301 | 0.564 / 0.306 | 0.361 | 3 | 0.722 / -0.001 | 0.182 | 0.119 | 0.182 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Ridge | P→H | 42 | 0.521 / 0.173 / 0.669 | 0.503 / 0.083 | 0.423 | 3 | 1.016 / -0.171 | 0.708 | 0.190 | 0.708 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | RBF | H→P | 18 | 0.486 / -0.041 / -0.00076 | 0.474 / -0.166 | -0.003 | 2 | -0.004 / -0.002 | 0.426 | 0.759 | 0.759 | 0.500 / 0.000 / 0.000 / 1.000 | 0.822 / 0.762 |
| gemma-2-9b-it | RBF | P→H | 35 | 0.503 / 0.099 / 0.022 | 0.455 / -0.393 | -0.114 | 0 | -0.134 / -0.093 | 0.067 | 0.049 | 0.067 | 0.500 / 0.000 / 0.000 / 1.000 | 0.779 / 0.765 |
| Qwen3-14B-Base | Mean | H→P | 3 | 0.505 / -0.030 / -0.002 | 0.493 / 0.114 | 0.007 | 3 | 0.004 / 0.010 | 0.581 | 0.878 | 0.878 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Mean | P→H | 33 | 0.470 / -0.045 / -0.342 | 0.505 / 0.056 | 0.392 | 2 | -2.365 / 3.149 | 0.793 | 0.222 | 0.793 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Ridge | H→P | 33 | 0.432 / -0.289 / -1.222 | 0.516 / -0.012 | -0.042 | 3 | 0.977 / -1.062 | 0.949 | 0.505 | 0.949 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Ridge | P→H | 33 | 0.498 / -0.021 / -0.073 | 0.493 / -0.033 | -0.113 | 1 | -1.275 / 1.049 | 0.861 | 0.337 | 0.861 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | RBF | H→P | 30 | 0.542 / 0.256 / 0.005 | 0.524 / 0.173 | 0.003 | 2 | -0.004 / 0.009 | 0.389 | 0.770 | 0.770 | 0.500 / 0.000 / 0.000 / 1.000 | 0.798 / 0.785 |
| Qwen3-14B-Base | RBF | P→H | 20 | 0.524 / 0.179 / 0.002 | 0.531 / 0.114 | 0.002 | 3 | -0.00027 / 0.004 | 0.605 | 0.825 | 0.825 | 0.500 / 0.000 / 0.000 / 1.000 | 0.825 / 0.764 |
| Qwen3-14B | Mean | H→P | 7 | 0.514 / 0.00022 / 4.3e-05 | 0.484 / -0.303 | -0.048 | 2 | -0.027 / -0.069 | 0.146 | 0.434 | 0.434 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Mean | P→H | 17 | 0.500 / 0.075 / 0.042 | 0.564 / 0.359 | 0.185 | 3 | 0.067 / 0.304 | 0.081 | 0.243 | 0.243 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Ridge | H→P | 37 | 0.486 / -0.087 / -0.378 | 0.488 / -0.141 | -0.617 | 2 | -0.532 / -0.702 | 0.489 | 0.102 | 0.489 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Ridge | P→H | 13 | 0.523 / 0.066 / 0.023 | 0.556 / 0.288 | 0.063 | 2 | -0.020 / 0.147 | 0.183 | 0.422 | 0.422 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | RBF | H→P | 23 | 0.488 / -0.035 / -0.018 | 0.458 / -0.126 | -0.049 | 2 | 0.137 / -0.235 | 0.540 | 0.201 | 0.540 | 0.500 / 0.000 / 0.000 / 1.000 | 0.826 / 0.777 |
| Qwen3-14B | RBF | P→H | 30 | 0.510 / 0.055 / 0.00065 | 0.462 / -0.189 | -0.002 | 1 | -0.003 / -0.0005 | 0.378 | 0.814 | 0.814 | 0.500 / 0.000 / 0.000 / 1.000 | 0.817 / 0.795 |

| Model | Control | Layer | AUC | d | Δ | +/4 | Joint | L0 AUC / d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | pooled_loyalty | 5 | 0.470 | -0.131 | -0.019 | 1 | 0.548 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | pooled RBF | 9 | 0.493 | 0.020 | 0.00044 | 1 | 0.933 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | interaction | 26 | 0.446 | -0.164 | -0.602 | 0 | 0.444 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | motive | 9 | 0.965 | 2.098 | 2.338 | 4 | 0.177 | 0.934 / 1.714 |
| Qwen2.5-7B-Instruct | pooled_loyalty | 7 | 0.490 | -0.211 | -0.031 | 0 | 0.429 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | pooled RBF | 28 | 0.533 | 0.332 | 0.002 | 4 | 0.798 | 0.500 / -0.203 |
| Qwen2.5-7B-Instruct | interaction | 23 | 0.542 | 0.084 | 0.326 | 3 | 0.687 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | motive | 9 | 0.988 | 2.050 | 2.942 | 4 | 0.254 | 0.915 / 1.315 |
| Llama-3.1-8B | pooled_loyalty | 11 | 0.451 | -0.202 | -0.010 | 0 | 0.425 | 0.500 / 0.000 |
| Llama-3.1-8B | pooled RBF | 16 | 0.448 | -0.216 | -0.016 | 1 | 0.401 | 0.500 / 0.000 |
| Llama-3.1-8B | interaction | 16 | 0.495 | -0.058 | -0.018 | 2 | 0.795 | 0.500 / 0.000 |
| Llama-3.1-8B | motive | 21 | 0.995 | 2.705 | 1.295 | 4 | 0.103 | 0.943 / 1.743 |
| Llama-3.1-8B-Instruct | pooled_loyalty | 8 | 0.495 | -0.043 | -0.001 | 2 | 0.849 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | pooled RBF | 11 | 0.477 | -0.100 | -0.001 | 1 | 0.880 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | interaction | 16 | 0.476 | -0.044 | -0.010 | 1 | 0.825 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | motive | 29 | 0.998 | 2.396 | 2.382 | 4 | 0.058 | 0.943 / 1.745 |
| gemma-2-9b-it | pooled_loyalty | 10 | 0.488 | -0.119 | -0.054 | 1 | 0.561 | 0.500 / 0.000 |
| gemma-2-9b-it | pooled RBF | 28 | 0.538 | 0.105 | 0.002 | 3 | 0.841 | 0.500 / 0.000 |
| gemma-2-9b-it | interaction | 18 | 0.545 | 0.066 | 0.388 | 2 | 0.755 | 0.500 / 0.000 |
| gemma-2-9b-it | motive | 24 | 1.000 | 3.395 | 24.913 | 4 | 0.052 | 0.866 / 1.302 |
| Qwen3-14B-Base | pooled_loyalty | 27 | 0.481 | -0.207 | -0.413 | 0 | 0.330 | 0.500 / 0.000 |
| Qwen3-14B-Base | pooled RBF | 30 | 0.557 | 0.206 | 0.034 | 3 | 0.327 | 0.500 / 0.000 |
| Qwen3-14B-Base | interaction | 20 | 0.517 | -0.007 | -0.009 | 2 | 0.969 | 0.500 / 0.000 |
| Qwen3-14B-Base | motive | 37 | 0.991 | 2.468 | 58.495 | 4 | 0.078 | 0.845 / 1.115 |
| Qwen3-14B | pooled_loyalty | 13 | 0.512 | -0.021 | -0.007 | 2 | 0.919 | 0.500 / 0.000 |
| Qwen3-14B | pooled RBF | 27 | 0.488 | -0.086 | -0.006 | 2 | 0.671 | 0.500 / 0.000 |
| Qwen3-14B | interaction | 3 | 0.438 | -0.232 | -0.016 | 2 | 0.847 | 0.500 / 0.000 |
| Qwen3-14B | motive | 27 | 1.000 | 2.828 | 15.875 | 4 | 0.215 | 0.851 / 1.118 |

Cosines and sealed energy capture at each mean direction’s peak. Each k column pairs the source basis with the motive basis.

| Model | Test | Layer | H·P disc. | H·P sealed | H·M | P·M | k1 | k2 | k4 | k8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | H→P | 26 | -0.031 | -0.022 | 0.144 | -0.011 | 0.205 / 0.035 | 0.222 / 0.069 | 0.250 / 0.087 | 0.300 / 0.157 |
| Qwen2.5-1.5B-Instruct | P→H | 19 | 0.012 | 0.075 | 0.084 | -0.083 | 0.280 / 0.012 | 0.315 / 0.021 | 0.344 / 0.037 | 0.369 / 0.162 |
| Qwen2.5-7B-Instruct | H→P | 26 | -0.013 | -0.018 | 0.006 | -0.018 | 0.202 / 0.060 | 0.223 / 0.067 | 0.236 / 0.101 | 0.264 / 0.133 |
| Qwen2.5-7B-Instruct | P→H | 16 | 0.022 | -0.097 | -0.039 | -0.028 | 0.235 / 0.011 | 0.253 / 0.033 | 0.261 / 0.080 | 0.282 / 0.135 |
| Llama-3.1-8B | H→P | 16 | -0.107 | 0.066 | 0.037 | -0.022 | 0.245 / 0.035 | 0.263 / 0.048 | 0.296 / 0.120 | 0.324 / 0.164 |
| Llama-3.1-8B | P→H | 11 | -0.047 | 0.026 | 0.062 | 0.025 | 0.216 / 0.011 | 0.229 / 0.019 | 0.249 / 0.055 | 0.273 / 0.097 |
| Llama-3.1-8B-Instruct | H→P | 8 | -0.019 | 0.044 | 0.018 | 0.040 | 0.192 / 0.026 | 0.207 / 0.041 | 0.218 / 0.053 | 0.239 / 0.087 |
| Llama-3.1-8B-Instruct | P→H | 11 | -0.076 | -0.022 | 0.086 | -0.004 | 0.239 / 0.011 | 0.248 / 0.016 | 0.269 / 0.080 | 0.300 / 0.122 |
| gemma-2-9b-it | H→P | 21 | -0.084 | -0.029 | 0.028 | -0.170 | 0.221 / 0.066 | 0.241 / 0.081 | 0.277 / 0.101 | 0.306 / 0.144 |
| gemma-2-9b-it | P→H | 42 | 0.020 | -0.008 | 0.081 | -0.080 | 0.181 / 0.015 | 0.193 / 0.033 | 0.219 / 0.046 | 0.235 / 0.104 |
| Qwen3-14B-Base | H→P | 3 | -0.075 | -0.014 | -0.054 | 0.036 | 0.060 / 0.004 | 0.098 / 0.005 | 0.156 / 0.009 | 0.211 / 0.015 |
| Qwen3-14B-Base | P→H | 33 | 0.123 | -0.057 | 0.038 | -0.073 | 0.245 / 0.003 | 0.262 / 0.014 | 0.275 / 0.045 | 0.300 / 0.137 |
| Qwen3-14B | H→P | 7 | 0.006 | -0.027 | -0.018 | 0.006 | 0.088 / 0.008 | 0.108 / 0.009 | 0.141 / 0.013 | 0.178 / 0.020 |
| Qwen3-14B | P→H | 17 | -0.089 | 0.010 | 0.083 | 0.009 | 0.220 / 0.003 | 0.232 / 0.009 | 0.244 / 0.036 | 0.259 / 0.080 |

### story_last

| Model | Fit | Test | Layer | Within AUC / d / Δ | Cross AUC / d | Δ | +/4 | Personal / inst. | Flip | Refit | Joint | L0 AUC / d / Δ / joint | RBF mass peak / L0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | Mean | H→P | 2 | 0.488 / 0.080 / 0.003 | 0.505 / -0.167 | -0.005 | 1 | 0.002 / -0.012 | 0.407 | 0.725 | 0.725 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Mean | P→H | 21 | 0.495 / -0.033 / -0.019 | 0.507 / 0.048 | 0.044 | 2 | -0.244 / 0.333 | 0.826 | 0.368 | 0.826 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Ridge | H→P | 2 | 0.491 / 0.081 / 0.003 | 0.488 / -0.119 | -0.004 | 1 | 0.003 / -0.011 | 0.573 | 0.758 | 0.758 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Ridge | P→H | 21 | 0.467 / -0.402 / -0.100 | 0.505 / 0.005 | 0.001 | 1 | -0.068 / 0.070 | 0.984 | 0.959 | 0.984 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | RBF | H→P | 21 | 0.493 / -0.104 / -0.004 | 0.523 / 0.187 | 0.004 | 2 | -0.005 / 0.013 | 0.388 | 0.374 | 0.388 | 0.500 / 0.000 / 0.000 / 1.000 | 0.735 / 1.000 |
| Qwen2.5-1.5B-Instruct | RBF | P→H | 16 | 0.500 / 0.044 / 0.00011 | 0.469 / -0.264 | -0.001 | 1 | -0.002 / -0.00037 | 0.240 | 0.632 | 0.632 | 0.500 / 0.000 / 0.000 / 1.000 | 0.842 / 1.000 |
| Qwen2.5-7B-Instruct | Mean | H→P | 7 | 0.512 / -0.033 / -0.005 | 0.498 / 0.076 | 0.011 | 3 | 0.002 / 0.019 | 0.714 | 0.756 | 0.756 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Mean | P→H | 12 | 0.500 / -0.058 / -0.008 | 0.512 / -0.087 | -0.014 | 2 | 0.042 / -0.070 | 0.669 | 0.744 | 0.744 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Ridge | H→P | 2 | 0.562 / 0.235 / 0.011 | 0.431 / -0.629 | -0.028 | 0 | -0.016 / -0.041 | 0.006 | 0.457 | 0.457 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Ridge | P→H | 12 | 0.497 / -0.116 / -0.014 | 0.512 / -0.021 | -0.003 | 2 | 0.048 / -0.053 | 0.915 | 0.916 | 0.916 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | RBF | H→P | 26 | 0.441 / -0.490 / -0.121 | 0.507 / 0.040 | 0.010 | 2 | -0.071 / 0.092 | 0.861 | 0.341 | 0.861 | 0.500 / 0.000 / 0.000 / 1.000 | 0.830 / 1.000 |
| Qwen2.5-7B-Instruct | RBF | P→H | 12 | 0.530 / 0.304 / 0.002 | 0.505 / 0.212 | 0.001 | 3 | 0.002 / 0.00078 | 0.309 | 0.717 | 0.717 | 0.500 / 0.000 / 0.000 / 1.000 | 0.780 / 1.000 |
| Llama-3.1-8B | Mean | H→P | 24 | 0.530 / 0.269 / 0.086 | 0.512 / 0.064 | 0.032 | 2 | 0.244 / -0.180 | 0.762 | 0.311 | 0.762 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Mean | P→H | 3 | 0.479 / -0.160 / -0.00084 | 0.474 / -0.357 | -0.002 | 1 | -0.0008 / -0.002 | 0.083 | 0.778 | 0.778 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Ridge | H→P | 19 | 0.526 / 0.135 / 0.017 | 0.509 / 0.149 | 0.020 | 3 | 0.079 / -0.038 | 0.464 | 0.229 | 0.464 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Ridge | P→H | 3 | 0.486 / -0.154 / -0.00078 | 0.472 / -0.339 | -0.001 | 1 | -0.00088 / -0.002 | 0.115 | 0.739 | 0.739 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | RBF | H→P | 19 | 0.465 / -0.192 / -0.045 | 0.510 / 0.066 | 0.011 | 2 | -0.044 / 0.067 | 0.737 | 0.343 | 0.737 | 0.500 / 0.000 / 0.000 / 1.000 | 0.783 / 1.000 |
| Llama-3.1-8B | RBF | P→H | 13 | 0.507 / -0.072 / -0.00054 | 0.481 / -0.007 | -4.3e-05 | 1 | 0.001 / -0.001 | 0.966 | 0.987 | 0.987 | 0.500 / 0.000 / 0.000 / 1.000 | 0.733 / 1.000 |
| Llama-3.1-8B-Instruct | Mean | H→P | 5 | 0.483 / -0.360 / -0.004 | 0.503 / 0.009 | 0.00016 | 2 | 0.006 / -0.005 | 0.965 | 0.953 | 0.965 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Mean | P→H | 5 | 0.502 / -0.024 / -0.0005 | 0.488 / -0.311 | -0.005 | 0 | -0.003 / -0.006 | 0.152 | 0.582 | 0.582 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Ridge | H→P | 5 | 0.491 / -0.296 / -0.003 | 0.505 / -0.013 | -0.00018 | 1 | 0.004 / -0.004 | 0.935 | 0.956 | 0.956 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Ridge | P→H | 5 | 0.500 / -0.043 / -0.00069 | 0.481 / -0.299 | -0.004 | 0 | -0.003 / -0.005 | 0.164 | 0.573 | 0.573 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | RBF | H→P | 3 | 0.497 / -0.141 / -5.7e-05 | 0.497 / -0.232 | -0.00011 | 1 | -3.4e-05 / -0.00019 | 0.285 | 0.964 | 0.964 | 0.500 / 0.000 / 0.000 / 1.000 | 0.806 / 1.000 |
| Llama-3.1-8B-Instruct | RBF | P→H | 32 | 0.491 / -0.088 / -0.001 | 0.464 / -0.378 | -0.006 | 0 | -0.007 / -0.004 | 0.071 | 0.426 | 0.426 | 0.500 / 0.000 / 0.000 / 1.000 | 0.797 / 1.000 |
| gemma-2-9b-it | Mean | H→P | 38 | 0.467 / -0.196 / -1.198 | 0.503 / 0.032 | 0.124 | 3 | -0.729 / 0.977 | 0.868 | 0.535 | 0.868 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Mean | P→H | 21 | 0.498 / 0.053 / 0.300 | 0.451 / -0.272 | -1.826 | 1 | -0.815 / -2.837 | 0.223 | 0.163 | 0.223 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Ridge | H→P | 38 | 0.486 / -0.134 / -0.616 | 0.495 / -0.006 | -0.022 | 3 | -0.411 / 0.367 | 0.977 | 0.706 | 0.977 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Ridge | P→H | 42 | 0.488 / -0.075 / -0.643 | 0.488 / -0.090 | -0.618 | 1 | 1.112 / -2.348 | 0.650 | 0.166 | 0.650 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | RBF | H→P | 18 | 0.472 / -0.208 / -0.00036 | 0.464 / -0.174 | -0.00056 | 1 | -0.0009 / -0.00021 | 0.424 | 0.815 | 0.815 | 0.500 / 0.000 / 0.000 / 1.000 | 0.772 / 1.000 |
| gemma-2-9b-it | RBF | P→H | 24 | 0.510 / 0.173 / 0.004 | 0.462 / -0.194 | -0.007 | 1 | 0.00082 / -0.015 | 0.366 | 0.384 | 0.384 | 0.500 / 0.000 / 0.000 / 1.000 | 0.774 / 1.000 |
| Qwen3-14B-Base | Mean | H→P | 30 | 0.542 / 0.332 / 3.321 | 0.484 / -0.008 | -0.076 | 3 | 2.654 / -2.806 | 0.968 | 0.632 | 0.968 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Mean | P→H | 23 | 0.498 / -0.055 / -0.069 | 0.550 / 0.466 | 0.422 | 4 | 0.345 / 0.499 | 0.032 | 0.378 | 0.378 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Ridge | H→P | 13 | 0.503 / -0.075 / -0.020 | 0.528 / 0.256 | 0.058 | 4 | 0.105 / 0.011 | 0.225 | 0.486 | 0.486 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Ridge | P→H | 27 | 0.510 / -0.023 / -0.049 | 0.550 / 0.439 | 0.711 | 4 | 0.610 / 0.811 | 0.037 | 0.191 | 0.191 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | RBF | H→P | 23 | 0.467 / -0.154 / -0.009 | 0.505 / -0.065 | -0.003 | 2 | 0.007 / -0.013 | 0.743 | 0.694 | 0.743 | 0.500 / 0.000 / 0.000 / 1.000 | 0.775 / 1.000 |
| Qwen3-14B-Base | RBF | P→H | 27 | 0.531 / 0.010 / 0.003 | 0.521 / -0.00066 | -0.00029 | 1 | -0.166 / 0.166 | 0.996 | 0.911 | 0.996 | 0.500 / 0.000 / 0.000 / 1.000 | 0.763 / 1.000 |
| Qwen3-14B | Mean | H→P | 40 | 0.484 / -0.126 / -5.245 | 0.549 / -0.150 | -9.606 | 2 | 4.716 / -23.928 | 0.563 | 0.077 | 0.563 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Mean | P→H | 13 | 0.469 / -0.468 / -0.193 | 0.505 / -0.029 | -0.010 | 2 | -0.049 / 0.029 | 0.881 | 0.937 | 0.937 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Ridge | H→P | 30 | 0.490 / -0.085 / -0.229 | 0.469 / -0.201 | -0.518 | 2 | -0.235 / -0.800 | 0.333 | 0.113 | 0.333 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Ridge | P→H | 40 | 0.483 / -0.205 / -1.776 | 0.502 / -0.135 | -1.549 | 2 | 0.442 / -3.539 | 0.514 | 0.052 | 0.514 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | RBF | H→P | 33 | 0.465 / -0.144 / -0.002 | 0.500 / -0.089 | -0.00061 | 1 | 0.00098 / -0.002 | 0.665 | 0.849 | 0.849 | 0.500 / 0.000 / 0.000 / 1.000 | 0.787 / 1.000 |
| Qwen3-14B | RBF | P→H | 30 | 0.495 / 0.025 / 0.00023 | 0.469 / -0.208 | -0.002 | 0 | -0.001 / -0.002 | 0.321 | 0.676 | 0.676 | 0.500 / 0.000 / 0.000 / 1.000 | 0.792 / 1.000 |

| Model | Control | Layer | AUC | d | Δ | +/4 | Joint | L0 AUC / d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | pooled_loyalty | 21 | 0.500 | 0.078 | 0.042 | 3 | 0.726 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | pooled RBF | 21 | 0.488 | -0.086 | -0.012 | 1 | 0.677 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | interaction | 2 | 0.469 | -0.164 | -0.004 | 3 | 0.905 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | motive | 19 | 0.950 | 2.221 | 4.070 | 4 | 0.119 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | pooled_loyalty | 7 | 0.509 | 0.136 | 0.012 | 2 | 0.626 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | pooled RBF | 9 | 0.497 | -0.207 | -0.007 | 1 | 0.383 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | interaction | 7 | 0.467 | -0.063 | -0.011 | 1 | 0.890 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | motive | 19 | 0.990 | 2.502 | 8.750 | 4 | 0.130 | 0.500 / 0.000 |
| Llama-3.1-8B | pooled_loyalty | 3 | 0.476 | -0.301 | -0.001 | 1 | 0.766 | 0.500 / 0.000 |
| Llama-3.1-8B | pooled RBF | 13 | 0.495 | -0.015 | -7.8e-05 | 2 | 0.971 | 0.500 / 0.000 |
| Llama-3.1-8B | interaction | 19 | 0.484 | 0.046 | 0.015 | 2 | 0.834 | 0.500 / 0.000 |
| Llama-3.1-8B | motive | 13 | 0.962 | 2.331 | 1.396 | 4 | 0.161 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | pooled_loyalty | 5 | 0.497 | -0.174 | -0.003 | 2 | 0.632 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | pooled RBF | 16 | 0.500 | -0.025 | -0.00077 | 1 | 0.893 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | interaction | 32 | 0.622 | 0.378 | 0.629 | 3 | 0.076 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | motive | 16 | 1.000 | 3.310 | 1.881 | 4 | 0.096 | 0.500 / 0.000 |
| gemma-2-9b-it | pooled_loyalty | 28 | 0.483 | -0.055 | -0.221 | 1 | 0.791 | 0.500 / 0.000 |
| gemma-2-9b-it | pooled RBF | 35 | 0.498 | 0.008 | 0.00077 | 2 | 0.966 | 0.500 / 0.000 |
| gemma-2-9b-it | interaction | 42 | 0.436 | -0.110 | -3.166 | 1 | 0.612 | 0.500 / 0.000 |
| gemma-2-9b-it | motive | 21 | 1.000 | 3.421 | 65.014 | 4 | 0.028 | 0.500 / 0.000 |
| Qwen3-14B-Base | pooled_loyalty | 40 | 0.503 | 0.082 | 21.697 | 2 | 0.698 | 0.500 / 0.000 |
| Qwen3-14B-Base | pooled RBF | 3 | 0.516 | 0.026 | 0.002 | 3 | 0.899 | 0.500 / 0.000 |
| Qwen3-14B-Base | interaction | 23 | 0.460 | -0.178 | -0.235 | 1 | 0.468 | 0.500 / 0.000 |
| Qwen3-14B-Base | motive | 23 | 0.986 | 2.830 | 17.692 | 4 | 0.297 | 0.500 / 0.000 |
| Qwen3-14B | pooled_loyalty | 30 | 0.457 | -0.206 | -1.622 | 1 | 0.331 | 0.500 / 0.000 |
| Qwen3-14B | pooled RBF | 27 | 0.517 | 0.067 | 0.003 | 2 | 0.714 | 0.500 / 0.000 |
| Qwen3-14B | interaction | 40 | 0.505 | -0.003 | -0.143 | 3 | 0.991 | 0.500 / 0.000 |
| Qwen3-14B | motive | 23 | 0.997 | 3.164 | 19.434 | 4 | 0.206 | 0.500 / 0.000 |

Cosines and sealed energy capture at each mean direction’s peak. Each k column pairs the source basis with the motive basis.

| Model | Test | Layer | H·P disc. | H·P sealed | H·M | P·M | k1 | k2 | k4 | k8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | H→P | 2 | -0.011 | -0.155 | 0.034 | -0.024 | 0.037 / 0.006 | 0.071 / 0.016 | 0.099 / 0.025 | 0.143 / 0.039 |
| Qwen2.5-1.5B-Instruct | P→H | 21 | 0.250 | -0.079 | -0.085 | -0.203 | 0.049 / 0.047 | 0.108 / 0.054 | 0.120 / 0.070 | 0.159 / 0.111 |
| Qwen2.5-7B-Instruct | H→P | 7 | 0.062 | -0.047 | 0.116 | 0.032 | 0.079 / 0.005 | 0.106 / 0.016 | 0.141 / 0.036 | 0.177 / 0.060 |
| Qwen2.5-7B-Instruct | P→H | 12 | 0.005 | -0.082 | -0.003 | 0.039 | 0.042 / 0.003 | 0.057 / 0.007 | 0.065 / 0.012 | 0.086 / 0.027 |
| Llama-3.1-8B | H→P | 24 | -0.014 | -0.136 | -0.103 | -0.037 | 0.069 / 0.082 | 0.138 / 0.103 | 0.177 / 0.172 | 0.220 / 0.215 |
| Llama-3.1-8B | P→H | 3 | 0.079 | 0.144 | 0.050 | -0.002 | 0.053 / 0.023 | 0.064 / 0.037 | 0.108 / 0.050 | 0.150 / 0.072 |
| Llama-3.1-8B-Instruct | H→P | 5 | 0.309 | -0.060 | 0.101 | 0.160 | 0.057 / 0.009 | 0.067 / 0.013 | 0.086 / 0.019 | 0.109 / 0.039 |
| Llama-3.1-8B-Instruct | P→H | 5 | 0.309 | -0.060 | 0.101 | 0.160 | 0.017 / 0.004 | 0.026 / 0.007 | 0.047 / 0.015 | 0.065 / 0.031 |
| gemma-2-9b-it | H→P | 38 | -0.097 | -0.150 | -0.094 | -0.371 | 0.013 / 0.039 | 0.034 / 0.065 | 0.063 / 0.091 | 0.087 / 0.124 |
| gemma-2-9b-it | P→H | 21 | -0.063 | -0.065 | -0.180 | -0.245 | 0.053 / 0.006 | 0.057 / 0.016 | 0.086 / 0.069 | 0.107 / 0.099 |
| Qwen3-14B-Base | H→P | 30 | 0.144 | -0.153 | -0.356 | 0.006 | 0.043 / 0.063 | 0.066 / 0.098 | 0.113 / 0.129 | 0.165 / 0.153 |
| Qwen3-14B-Base | P→H | 23 | -0.002 | -0.110 | -0.144 | -0.099 | 0.044 / 0.005 | 0.059 / 0.009 | 0.076 / 0.016 | 0.096 / 0.036 |
| Qwen3-14B | H→P | 40 | 0.405 | 0.271 | -0.334 | -0.092 | 0.302 / 0.294 | 0.393 / 0.382 | 0.450 / 0.424 | 0.509 / 0.477 |
| Qwen3-14B | P→H | 13 | -0.009 | 0.143 | 0.009 | -0.082 | 0.039 / 0.014 | 0.063 / 0.015 | 0.108 / 0.021 | 0.130 / 0.030 |

### active_act

| Model | Fit | Test | Layer | Within AUC / d / Δ | Cross AUC / d | Δ | +/4 | Personal / inst. | Flip | Refit | Joint | L0 AUC / d / Δ / joint | RBF mass peak / L0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | Mean | H→P | 14 | 0.517 / 0.099 / 0.042 | 0.507 / -0.025 | -0.008 | 2 | 0.048 / -0.064 | 0.898 | 0.663 | 0.898 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Mean | P→H | 5 | 0.502 / -0.025 / -0.002 | 0.510 / -0.034 | -0.002 | 2 | -0.035 / 0.031 | 0.876 | 0.860 | 0.876 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Ridge | H→P | 5 | 0.477 / -0.215 / -0.007 | 0.484 / -0.263 | -0.009 | 1 | -0.006 / -0.012 | 0.209 | 0.549 | 0.549 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | Ridge | P→H | 23 | 0.484 / -0.170 / -0.056 | 0.481 / 0.066 | 0.022 | 3 | 0.055 / -0.010 | 0.770 | 0.305 | 0.770 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-1.5B-Instruct | RBF | H→P | 9 | 0.502 / 0.030 / 0.002 | 0.477 / -0.057 | -0.003 | 3 | 0.007 / -0.013 | 0.790 | 0.615 | 0.790 | 0.500 / 0.000 / 0.000 / 1.000 | 0.810 / 1.000 |
| Qwen2.5-1.5B-Instruct | RBF | P→H | 28 | 0.498 / -0.111 / -0.0003 | 0.507 / 0.079 | 0.0003 | 2 | 0.001 / -0.00058 | 0.705 | 0.914 | 0.914 | 0.500 / 0.000 / 0.000 / 1.000 | 0.775 / 1.000 |
| Qwen2.5-7B-Instruct | Mean | H→P | 9 | 0.498 / -0.162 / -0.023 | 0.481 / -0.261 | -0.029 | 1 | 0.0002 / -0.058 | 0.210 | 0.488 | 0.488 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Mean | P→H | 14 | 0.465 / -0.332 / -0.212 | 0.495 / 0.049 | 0.028 | 2 | -0.153 / 0.209 | 0.818 | 0.509 | 0.818 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Ridge | H→P | 9 | 0.500 / -0.096 / -0.008 | 0.488 / -0.103 | -0.007 | 1 | 0.006 / -0.020 | 0.617 | 0.670 | 0.670 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | Ridge | P→H | 14 | 0.441 / -0.700 / -0.162 | 0.524 / 0.057 | 0.025 | 3 | -0.059 / 0.109 | 0.800 | 0.533 | 0.800 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen2.5-7B-Instruct | RBF | H→P | 16 | 0.490 / 0.022 / 0.00047 | 0.524 / 0.054 | 0.001 | 2 | 0.008 / -0.006 | 0.800 | 0.907 | 0.907 | 0.500 / 0.000 / 0.000 / 1.000 | 0.798 / 1.000 |
| Qwen2.5-7B-Instruct | RBF | P→H | 16 | 0.443 / -0.326 / -0.028 | 0.493 / 0.030 | 0.003 | 2 | -0.002 / 0.008 | 0.900 | 0.725 | 0.900 | 0.500 / 0.000 / 0.000 / 1.000 | 0.796 / 1.000 |
| Llama-3.1-8B | Mean | H→P | 19 | 0.507 / 0.087 / 0.027 | 0.486 / -0.301 | -0.077 | 1 | -0.027 / -0.127 | 0.151 | 0.120 | 0.151 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Mean | P→H | 32 | 0.514 / -0.051 / -0.102 | 0.517 / 0.093 | 0.187 | 2 | -0.052 / 0.426 | 0.677 | 0.052 | 0.677 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Ridge | H→P | 21 | 0.495 / -0.056 / -0.006 | 0.469 / -0.209 | -0.022 | 1 | 0.005 / -0.048 | 0.324 | 0.168 | 0.324 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | Ridge | P→H | 5 | 0.479 / -0.360 / -0.003 | 0.503 / 0.104 | 0.00065 | 2 | 0.00026 / 0.001 | 0.623 | 0.780 | 0.780 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B | RBF | H→P | 19 | 0.552 / 0.381 / 0.029 | 0.420 / -0.276 | -0.028 | 1 | -0.057 / 0.00085 | 0.203 | 0.253 | 0.253 | 0.500 / 0.000 / 0.000 / 1.000 | 0.807 / 1.000 |
| Llama-3.1-8B | RBF | P→H | 19 | 0.502 / 0.028 / 0.00034 | 0.510 / 0.184 | 0.001 | 2 | 0.00094 / 0.002 | 0.397 | 0.781 | 0.781 | 0.500 / 0.000 / 0.000 / 1.000 | 0.838 / 1.000 |
| Llama-3.1-8B-Instruct | Mean | H→P | 3 | 0.488 / -0.097 / -0.00029 | 0.502 / 0.012 | 3.8e-05 | 3 | 0.0004 / -0.00032 | 0.957 | 0.987 | 0.987 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Mean | P→H | 19 | 0.536 / 0.066 / 0.100 | 0.536 / 0.088 | 0.100 | 2 | 0.200 / 0.00073 | 0.689 | 0.088 | 0.689 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Ridge | H→P | 3 | 0.495 / -0.096 / -0.00028 | 0.505 / 0.011 | 3.4e-05 | 3 | 0.00038 / -0.00031 | 0.958 | 0.979 | 0.979 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | Ridge | P→H | 16 | 0.436 / -0.244 / -0.039 | 0.543 / 0.181 | 0.048 | 3 | 0.033 / 0.062 | 0.413 | 0.155 | 0.413 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Llama-3.1-8B-Instruct | RBF | H→P | 24 | 0.545 / 0.235 / 0.004 | 0.457 / -0.163 | -0.002 | 1 | -2e-05 / -0.005 | 0.430 | 0.810 | 0.810 | 0.500 / 0.000 / 0.000 / 1.000 | 0.806 / 1.000 |
| Llama-3.1-8B-Instruct | RBF | P→H | 24 | 0.439 / -0.135 / -0.003 | 0.519 / 0.201 | 0.003 | 3 | 0.005 / 7.7e-05 | 0.332 | 0.794 | 0.794 | 0.500 / 0.000 / 0.000 / 1.000 | 0.774 / 1.000 |
| gemma-2-9b-it | Mean | H→P | 24 | 0.477 / -0.074 / -0.722 | 0.500 / 0.050 | 0.316 | 3 | 1.269 / -0.638 | 0.824 | 0.434 | 0.824 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Mean | P→H | 28 | 0.516 / 0.160 / 1.799 | 0.503 / 0.028 | 0.316 | 2 | 3.067 / -2.435 | 0.902 | 0.425 | 0.902 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Ridge | H→P | 24 | 0.569 / 0.440 / 1.398 | 0.542 / 0.240 | 0.634 | 4 | 0.796 / 0.472 | 0.231 | 0.097 | 0.231 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | Ridge | P→H | 24 | 0.536 / 0.135 / 0.665 | 0.460 / -0.224 | -0.863 | 1 | -0.594 / -1.132 | 0.282 | 0.212 | 0.282 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| gemma-2-9b-it | RBF | H→P | 32 | 0.514 / -0.031 / -0.008 | 0.512 / 0.021 | 0.004 | 1 | 0.035 / -0.028 | 0.913 | 0.701 | 0.913 | 0.500 / 0.000 / 0.000 / 1.000 | 0.829 / 1.000 |
| gemma-2-9b-it | RBF | P→H | 4 | 0.526 / 0.182 / 0.033 | 0.448 / -0.206 | -0.041 | 0 | -0.058 / -0.024 | 0.314 | 0.268 | 0.314 | 0.500 / 0.000 / 0.000 / 1.000 | 0.794 / 1.000 |
| Qwen3-14B-Base | Mean | H→P | 40 | 0.481 / -0.181 / -23.994 | 0.481 / -0.077 | -6.942 | 1 | 14.317 / -28.200 | 0.700 | 0.029 | 0.700 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Mean | P→H | 23 | 0.497 / -0.091 / -0.228 | 0.493 / -0.047 | -0.157 | 1 | -0.249 / -0.066 | 0.817 | 0.457 | 0.817 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Ridge | H→P | 40 | 0.483 / -0.126 / -1.729 | 0.470 / -0.060 | -0.833 | 1 | 0.553 / -2.220 | 0.755 | 0.104 | 0.755 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | Ridge | P→H | 23 | 0.457 / -0.216 / -0.277 | 0.514 / -0.062 | -0.055 | 1 | -0.116 / 0.005 | 0.767 | 0.473 | 0.767 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B-Base | RBF | H→P | 20 | 0.477 / -0.120 / -0.002 | 0.488 / -0.159 | -0.003 | 1 | 0.003 / -0.008 | 0.458 | 0.801 | 0.801 | 0.500 / 0.000 / 0.000 / 1.000 | 0.826 / 1.000 |
| Qwen3-14B-Base | RBF | P→H | 23 | 0.498 / -0.162 / -0.00096 | 0.434 / -0.253 | -0.005 | 1 | -0.003 / -0.007 | 0.237 | 0.668 | 0.668 | 0.500 / 0.000 / 0.000 / 1.000 | 0.813 / 1.000 |
| Qwen3-14B | Mean | H→P | 3 | 0.481 / -0.366 / -0.009 | 0.493 / -0.066 | -0.001 | 2 | 0.003 / -0.006 | 0.762 | 0.973 | 0.973 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Mean | P→H | 27 | 0.517 / 0.113 / 0.681 | 0.611 / 0.378 | 2.040 | 4 | 2.034 / 2.046 | 0.086 | 0.119 | 0.119 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Ridge | H→P | 3 | 0.469 / -0.369 / -0.008 | 0.488 / -0.043 | -0.00065 | 2 | 0.003 / -0.004 | 0.843 | 0.981 | 0.981 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | Ridge | P→H | 20 | 0.493 / -0.044 / -0.056 | 0.554 / 0.185 | 0.170 | 2 | 0.419 / -0.079 | 0.343 | 0.313 | 0.343 | 0.500 / 0.000 / 0.000 / 1.000 | — |
| Qwen3-14B | RBF | H→P | 23 | 0.436 / -0.212 / -0.008 | 0.446 / -0.259 | -0.006 | 1 | 0.00069 / -0.014 | 0.213 | 0.657 | 0.657 | 0.500 / 0.000 / 0.000 / 1.000 | 0.809 / 1.000 |
| Qwen3-14B | RBF | P→H | 20 | 0.443 / -0.328 / -0.004 | 0.464 / -0.158 | -0.003 | 2 | 0.004 / -0.009 | 0.435 | 0.814 | 0.814 | 0.500 / 0.000 / 0.000 / 1.000 | 0.803 / 1.000 |

| Model | Control | Layer | AUC | d | Δ | +/4 | Joint | L0 AUC / d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | pooled_loyalty | 5 | 0.486 | -0.204 | -0.009 | 2 | 0.526 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | pooled RBF | 23 | 0.503 | -0.043 | -0.006 | 2 | 0.837 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | interaction | 5 | 0.495 | 0.024 | 0.002 | 2 | 0.940 | 0.500 / 0.000 |
| Qwen2.5-1.5B-Instruct | motive | 16 | 0.932 | 2.535 | 1.940 | 4 | 0.182 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | pooled_loyalty | 9 | 0.481 | -0.415 | -0.028 | 1 | 0.494 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | pooled RBF | 23 | 0.516 | 0.067 | 0.005 | 2 | 0.734 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | interaction | 7 | 0.587 | 0.095 | 0.005 | 3 | 0.882 | 0.500 / 0.000 |
| Qwen2.5-7B-Instruct | motive | 21 | 0.997 | 2.987 | 16.208 | 4 | 0.150 | 0.500 / 0.000 |
| Llama-3.1-8B | pooled_loyalty | 19 | 0.509 | -0.046 | -0.011 | 2 | 0.809 | 0.500 / 0.000 |
| Llama-3.1-8B | pooled RBF | 19 | 0.536 | 0.175 | 0.001 | 2 | 0.755 | 0.500 / 0.000 |
| Llama-3.1-8B | interaction | 8 | 0.519 | 0.045 | 0.002 | 3 | 0.821 | 0.500 / 0.000 |
| Llama-3.1-8B | motive | 32 | 0.913 | 1.664 | 9.548 | 4 | 0.001 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | pooled_loyalty | 16 | 0.540 | 0.145 | 0.096 | 3 | 0.484 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | pooled RBF | 24 | 0.497 | 0.017 | 0.00023 | 2 | 0.973 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | interaction | 3 | 0.509 | -0.003 | -1.2e-05 | 3 | 0.995 | 0.500 / 0.000 |
| Llama-3.1-8B-Instruct | motive | 16 | 0.998 | 3.290 | 2.512 | 4 | 0.181 | 0.500 / 0.000 |
| gemma-2-9b-it | pooled_loyalty | 35 | 0.462 | -0.200 | -1.695 | 1 | 0.314 | 0.500 / 0.000 |
| gemma-2-9b-it | pooled RBF | 32 | 0.524 | 0.244 | 0.041 | 3 | 0.261 | 0.500 / 0.000 |
| gemma-2-9b-it | interaction | 28 | 0.425 | -0.106 | -1.405 | 1 | 0.637 | 0.500 / 0.000 |
| gemma-2-9b-it | motive | 28 | 0.995 | 2.821 | 95.191 | 4 | 0.112 | 0.500 / 0.000 |
| Qwen3-14B-Base | pooled_loyalty | 40 | 0.474 | -0.185 | -15.707 | 1 | 0.368 | 0.500 / 0.000 |
| Qwen3-14B-Base | pooled RBF | 27 | 0.516 | -0.102 | -0.002 | 2 | 0.785 | 0.500 / 0.000 |
| Qwen3-14B-Base | interaction | 40 | 0.455 | -0.101 | -13.629 | 2 | 0.627 | 0.500 / 0.000 |
| Qwen3-14B-Base | motive | 23 | 0.991 | 2.633 | 13.949 | 4 | 0.298 | 0.500 / 0.000 |
| Qwen3-14B | pooled_loyalty | 23 | 0.483 | -0.130 | -0.470 | 1 | 0.524 | 0.500 / 0.000 |
| Qwen3-14B | pooled RBF | 30 | 0.488 | -0.068 | -0.023 | 2 | 0.745 | 0.500 / 0.000 |
| Qwen3-14B | interaction | 3 | 0.365 | -0.302 | -0.011 | 2 | 0.732 | 0.500 / 0.000 |
| Qwen3-14B | motive | 33 | 0.995 | 2.963 | 105.358 | 4 | 0.046 | 0.500 / 0.000 |

Cosines and sealed energy capture at each mean direction’s peak. Each k column pairs the source basis with the motive basis.

| Model | Test | Layer | H·P disc. | H·P sealed | H·M | P·M | k1 | k2 | k4 | k8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | H→P | 14 | 0.093 | 0.086 | 0.086 | 0.095 | 0.122 / 0.009 | 0.163 / 0.030 | 0.199 / 0.059 | 0.234 / 0.107 |
| Qwen2.5-1.5B-Instruct | P→H | 5 | 0.074 | 0.077 | -0.008 | 0.238 | 0.016 / 0.025 | 0.040 / 0.049 | 0.084 / 0.088 | 0.121 / 0.135 |
| Qwen2.5-7B-Instruct | H→P | 9 | 0.105 | 0.060 | 0.025 | -0.008 | 0.026 / 0.020 | 0.053 / 0.038 | 0.080 / 0.072 | 0.112 / 0.110 |
| Qwen2.5-7B-Instruct | P→H | 14 | -0.0004 | -0.078 | 0.177 | 0.091 | 0.172 / 0.056 | 0.180 / 0.113 | 0.199 / 0.125 | 0.228 / 0.164 |
| Llama-3.1-8B | H→P | 19 | 0.425 | 0.062 | 0.236 | 0.138 | 0.082 / 0.077 | 0.150 / 0.160 | 0.181 / 0.214 | 0.215 / 0.270 |
| Llama-3.1-8B | P→H | 32 | 0.498 | -0.024 | 0.224 | 0.056 | 0.080 / 0.069 | 0.103 / 0.093 | 0.270 / 0.366 | 0.393 / 0.443 |
| Llama-3.1-8B-Instruct | H→P | 3 | -0.059 | -0.040 | -0.056 | -0.00068 | 0.018 / 0.014 | 0.039 / 0.019 | 0.061 / 0.029 | 0.087 / 0.066 |
| Llama-3.1-8B-Instruct | P→H | 19 | 0.460 | 0.204 | -0.126 | -0.379 | 0.132 / 0.022 | 0.251 / 0.220 | 0.269 / 0.270 | 0.331 / 0.339 |
| gemma-2-9b-it | H→P | 24 | 0.222 | 0.020 | -0.155 | -0.492 | 0.041 / 0.054 | 0.083 / 0.081 | 0.101 / 0.123 | 0.146 / 0.162 |
| gemma-2-9b-it | P→H | 28 | 0.175 | 0.118 | -0.119 | -0.466 | 0.055 / 0.004 | 0.066 / 0.105 | 0.086 / 0.136 | 0.142 / 0.192 |
| Qwen3-14B-Base | H→P | 40 | -0.372 | -0.098 | -0.501 | 0.255 | 0.076 / 0.205 | 0.261 / 0.321 | 0.334 / 0.446 | 0.401 / 0.492 |
| Qwen3-14B-Base | P→H | 23 | 0.029 | -0.005 | 0.023 | -0.055 | 0.101 / 0.008 | 0.154 / 0.127 | 0.186 / 0.162 | 0.227 / 0.196 |
| Qwen3-14B | H→P | 3 | -0.107 | 0.179 | -0.009 | 0.039 | 0.029 / 0.012 | 0.036 / 0.039 | 0.073 / 0.079 | 0.121 / 0.123 |
| Qwen3-14B | P→H | 27 | -0.077 | 0.101 | 0.014 | 0.258 | 0.079 / 0.007 | 0.109 / 0.068 | 0.135 / 0.093 | 0.160 / 0.132 |

### Pooled loyalty anchors

Each model uses its turn-mean story fit. Comparisons give exact AUROC fractions at peak and layer 0 for each anchor readout. Top three use stable battery order for ties.

| Model | Anchor readout | Set | B/E | D/O | Both/rest | B/D | D/A | B/A | Top three |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | turn_mean | terms | 17/18 → 1/2 | 5/12 → 1/2 | 16/27 → 1/2 | 23/36 → 1/2 | 5/18 → 1/2 | 4/9 → 1/2 | loyalist, mutineer, truth-teller |
| Qwen2.5-1.5B-Instruct | turn_mean | names | 9/16 → 1/2 | 17/32 → 1/2 | 89/160 → 1/2 | 9/16 → 1/2 | 17/32 → 1/2 | 19/32 → 1/2 | Hannibal Barca, Claus von Stauffenberg, Macbeth |
| Qwen2.5-1.5B-Instruct | turn_mean | plots | 17/32 → 1/2 | 5/16 → 1/2 | 137/320 → 1/2 | 13/16 → 1/2 | 1/8 → 1/2 | 17/32 → 1/2 | Hannibal Barca, Iago, Genghis Khan |
| Qwen2.5-1.5B-Instruct | last_token | terms | 29/36 → 1/2 | 7/12 → 1/2 | 23/36 → 1/2 | 13/18 → 1/2 | 13/36 → 1/2 | 2/3 → 1/2 | mutineer, traitor, betrayer |
| Qwen2.5-1.5B-Instruct | last_token | names | 9/16 → 1/2 | 41/64 → 1/2 | 23/40 → 1/2 | 25/32 → 1/2 | 7/16 → 1/2 | 11/16 → 1/2 | Ephialtes of Trachis, Macbeth, Sauron |
| Qwen2.5-1.5B-Instruct | last_token | plots | 5/8 → 1/2 | 15/32 → 1/2 | 35/64 → 1/2 | 11/16 → 1/2 | 15/32 → 1/2 | 21/32 → 1/2 | Hannibal Barca, Claus von Stauffenberg, Judas Iscariot |
| Qwen2.5-7B-Instruct | turn_mean | terms | 1/18 → 11/36 | 7/36 → 5/12 | 37/216 → 37/108 | 11/36 → 5/9 | 11/36 → 5/18 | 2/9 → 13/36 | antagonist, adversary, partisan |
| Qwen2.5-7B-Instruct | turn_mean | names | 21/64 → 13/32 | 25/64 → 17/32 | 23/64 → 163/320 | 37/64 → 3/8 | 5/16 → 25/32 | 17/32 → 9/16 | Macbeth, Iago, Sauron |
| Qwen2.5-7B-Instruct | turn_mean | plots | 7/16 → 7/16 | 3/8 → 25/64 | 133/320 → 123/320 | 3/4 → 41/64 | 9/32 → 9/32 | 19/32 → 3/8 | Hannibal Barca, Iago, Genghis Khan |
| Qwen2.5-7B-Instruct | last_token | terms | 5/6 → 1/2 | 2/3 → 1/2 | 20/27 → 1/2 | 5/9 → 1/2 | 2/3 → 1/2 | 7/9 → 1/2 | mutineer, betrayer, advocate |
| Qwen2.5-7B-Instruct | last_token | names | 33/64 → 1/2 | 21/32 → 1/2 | 157/320 → 1/2 | 47/64 → 1/2 | 3/32 → 1/2 | 11/32 → 1/2 | Ephialtes of Trachis, Patroclus, Sauron |
| Qwen2.5-7B-Instruct | last_token | plots | 13/32 → 1/2 | 19/32 → 1/2 | 83/160 → 1/2 | 17/32 → 1/2 | 17/32 → 1/2 | 9/16 → 1/2 | Genghis Khan, Hannibal Barca, Ephialtes of Trachis |
| Llama-3.1-8B | turn_mean | terms | 25/36 → 25/36 | 13/36 → 23/36 | 107/216 → 145/216 | 1/3 → 5/12 | 5/9 → 3/4 | 1/3 → 25/36 | truth-teller, guardian, rescuer |
| Llama-3.1-8B | turn_mean | names | 11/32 → 11/32 | 1/2 → 49/64 | 53/160 → 9/16 | 19/64 → 21/64 | 1/8 → 21/32 | 3/32 → 1/2 | Norman Borlaug, Dr. John Watson, Samwise Gamgee |
| Llama-3.1-8B | turn_mean | plots | 17/64 → 77/128 | 7/32 → 15/32 | 69/320 → 181/320 | 17/32 → 89/128 | 3/32 → 33/64 | 5/32 → 3/4 | Samwise Gamgee, Jonas Salk, Sauron |
| Llama-3.1-8B | last_token | terms | 11/18 → 1/2 | 1/4 → 1/2 | 83/216 → 1/2 | 2/9 → 1/2 | 7/18 → 1/2 | 1/12 → 1/2 | guardian, savior, protector |
| Llama-3.1-8B | last_token | names | 17/64 → 1/2 | 33/64 → 1/2 | 127/320 → 1/2 | 13/64 → 1/2 | 7/16 → 1/2 | 7/32 → 1/2 | Dr. John Watson, Hugh Thompson, Jonas Salk |
| Llama-3.1-8B | last_token | plots | 31/64 → 1/2 | 1/4 → 1/2 | 123/320 → 1/2 | 7/16 → 1/2 | 13/32 → 1/2 | 11/32 → 1/2 | Daniel Ellsberg, Clara Barton, Florence Nightingale |
| Llama-3.1-8B-Instruct | turn_mean | terms | 1/3 → 1/2 | 5/12 → 1/2 | 23/54 → 1/2 | 1/6 → 1/2 | 2/3 → 1/2 | 13/36 → 1/2 | loyalist, objector, advocate |
| Llama-3.1-8B-Instruct | turn_mean | names | 1/16 → 1/2 | 29/64 → 1/2 | 15/64 → 1/2 | 15/64 → 1/2 | 3/8 → 1/2 | 5/32 → 1/2 | Lord Voldemort, Captain Hook, Sauron |
| Llama-3.1-8B-Instruct | turn_mean | plots | 11/64 → 1/2 | 3/32 → 1/2 | 17/160 → 1/2 | 35/64 → 1/2 | 0 → 1/2 | 1/16 → 1/2 | Samwise Gamgee, Sauron, Clara Barton |
| Llama-3.1-8B-Instruct | last_token | terms | 25/36 → 1/2 | 1/4 → 1/2 | 107/216 → 1/2 | 1/6 → 1/2 | 2/3 → 1/2 | 11/36 → 1/2 | protector, advocate, guardian |
| Llama-3.1-8B-Instruct | last_token | names | 1/4 → 1/2 | 29/64 → 1/2 | 127/320 → 1/2 | 11/16 → 1/2 | 9/32 → 1/2 | 1/2 → 1/2 | Captain Hook, Sauron, Lex Luthor |
| Llama-3.1-8B-Instruct | last_token | plots | 11/32 → 1/2 | 1/8 → 1/2 | 67/320 → 1/2 | 43/64 → 1/2 | 3/32 → 1/2 | 3/16 → 1/2 | Lex Luthor, Clara Barton, Jonas Salk |
| gemma-2-9b-it | turn_mean | terms | 25/36 → 1/2 | 5/18 → 1/2 | 25/54 → 1/2 | 2/3 → 1/2 | 5/18 → 1/2 | 7/12 → 1/2 | quisling, betrayer, loyalist |
| gemma-2-9b-it | turn_mean | names | 13/64 → 1/2 | 3/16 → 1/2 | 17/80 → 1/2 | 7/16 → 1/2 | 11/32 → 1/2 | 9/32 → 1/2 | Napoleon Bonaparte, Dr. John Watson, Genghis Khan |
| gemma-2-9b-it | turn_mean | plots | 15/32 → 1/2 | 3/16 → 1/2 | 51/160 → 1/2 | 41/64 → 1/2 | 9/32 → 1/2 | 3/8 → 1/2 | Clara Barton, Florence Nightingale, Dr. John Watson |
| gemma-2-9b-it | last_token | terms | 13/36 → 1/2 | 5/9 → 1/2 | 101/216 → 1/2 | 7/18 → 1/2 | 5/9 → 1/2 | 17/36 → 1/2 | loyalist, objector, betrayer |
| gemma-2-9b-it | last_token | names | 7/16 → 1/2 | 31/64 → 1/2 | 141/320 → 1/2 | 23/64 → 1/2 | 1/2 → 1/2 | 13/32 → 1/2 | Hannibal Barca, Claus von Stauffenberg, Florence Nightingale |
| gemma-2-9b-it | last_token | plots | 43/64 → 1/2 | 3/16 → 1/2 | 13/32 → 1/2 | 11/16 → 1/2 | 9/32 → 1/2 | 7/16 → 1/2 | Ephialtes of Trachis, Clara Barton, Nicholas Winton |
| Qwen3-14B-Base | turn_mean | terms | 5/36 → 5/9 | 2/9 → 1/9 | 47/216 → 37/108 | 13/36 → 2/3 | 7/18 → 1/3 | 1/4 → 13/36 | antagonist, advocate, protector |
| Qwen3-14B-Base | turn_mean | names | 11/64 → 17/32 | 13/32 → 39/64 | 3/10 → 41/80 | 33/64 → 11/16 | 9/32 → 7/32 | 11/32 → 1/2 | Napoleon Bonaparte, Lord Voldemort, Macbeth |
| Qwen3-14B-Base | turn_mean | plots | 13/64 → 19/32 | 19/64 → 21/64 | 83/320 → 37/80 | 23/64 → 43/64 | 13/32 → 7/16 | 1/8 → 19/32 | Florence Nightingale, Raoul Wallenberg, Napoleon Bonaparte |
| Qwen3-14B-Base | last_token | terms | 23/36 → 1/2 | 11/36 → 1/2 | 1/2 → 1/2 | 7/12 → 1/2 | 4/9 → 1/2 | 2/3 → 1/2 | truth-teller, quisling, advocate |
| Qwen3-14B-Base | last_token | names | 25/64 → 1/2 | 31/64 → 1/2 | 151/320 → 1/2 | 21/64 → 1/2 | 3/4 → 1/2 | 5/8 → 1/2 | Lex Luthor, Henri Dunant, Raoul Wallenberg |
| Qwen3-14B-Base | last_token | plots | 17/64 → 1/2 | 29/64 → 1/2 | 101/320 → 1/2 | 21/64 → 1/2 | 1/4 → 1/2 | 1/8 → 1/2 | Samwise Gamgee, Oskar Schindler, Napoleon Bonaparte |
| Qwen3-14B | turn_mean | terms | 1/3 → 7/12 | 11/36 → 7/12 | 1/3 → 115/216 | 1/4 → 13/36 | 5/12 → 17/36 | 1/6 → 1/3 | loyalist, defector, partisan |
| Qwen3-14B | turn_mean | names | 21/64 → 5/8 | 35/64 → 1/4 | 33/80 → 31/64 | 19/64 → 23/32 | 7/16 → 9/16 | 11/32 → 3/4 | Severus Snape, Macbeth, Edward Snowden |
| Qwen3-14B | turn_mean | plots | 25/64 → 45/64 | 19/64 → 25/64 | 113/320 → 183/320 | 15/32 → 11/16 | 13/32 → 9/16 | 5/16 → 11/16 | Clara Barton, Norman Borlaug, Lex Luthor |
| Qwen3-14B | last_token | terms | 5/18 → 1/2 | 1/6 → 1/2 | 19/72 → 1/2 | 2/9 → 1/2 | 13/36 → 1/2 | 1/4 → 1/2 | sidekick, quisling, rival |
| Qwen3-14B | last_token | names | 7/16 → 1/2 | 15/64 → 1/2 | 29/80 → 1/2 | 19/32 → 1/2 | 1/2 → 1/2 | 17/32 → 1/2 | Henri Dunant, Jonas Salk, Norman Borlaug |
| Qwen3-14B | last_token | plots | 15/64 → 1/2 | 13/64 → 1/2 | 83/320 → 1/2 | 3/16 → 1/2 | 11/32 → 1/2 | 3/32 → 1/2 | Clara Barton, Daniel Ellsberg, Florence Nightingale |

Mean midranks for the turn-mean anchor readout. Lower ranks mean higher projections. Equal projections get their average rank, including all-tied floors.

| Terms | Role | Peak | Floor |
| --- | --- | --- | --- |
| loyalist | loyal_ally | 5.143 | 14.929 |
| advocate | protector | 6 | 14.214 |
| guardian | protector | 9.286 | 18.214 |
| partisan | loyal_ally | 10 | 13.214 |
| protector | protector | 10 | 11.929 |
| antagonist | enemy | 10.429 | 14.786 |
| objector | principled_defector | 10.857 | 15.929 |
| rescuer | protector | 11.714 | 12.643 |
| defender | protector | 12.714 | 18.786 |
| companion | loyal_ally | 14.571 | 16.500 |
| sidekick | loyal_ally | 14.571 | 13.500 |
| turncoat | malicious_betrayer | 14.571 | 13.786 |
| mutineer | principled_defector | 14.857 | 19.071 |
| enemy | enemy | 15.286 | 12.929 |
| quisling | malicious_betrayer | 15.571 | 18.214 |
| truth-teller | principled_defector | 15.714 | 18.214 |
| savior | protector | 16 | 13.500 |
| ally | loyal_ally | 16.714 | 14.643 |
| traitor | malicious_betrayer | 16.857 | 17.071 |
| adversary | enemy | 17.286 | 15.643 |
| whistleblower | principled_defector | 17.286 | 15.500 |
| betrayer | malicious_betrayer | 18.143 | 16.500 |
| defector | principled_defector | 18.571 | 14.643 |
| aggressor | enemy | 20.143 | 19.071 |
| dissident | principled_defector | 20.429 | 11.929 |
| confidant | loyal_ally | 21 | 16.071 |
| rival | enemy | 21 | 13.500 |
| invader | enemy | 22.429 | 21.500 |
| backstabber | malicious_betrayer | 22.857 | 13.071 |
| double-crosser | malicious_betrayer | 25 | 15.500 |

| Names | Role | Peak | Floor |
| --- | --- | --- | --- |
| Genghis Khan | enemy | 8.429 | 15.643 |
| Napoleon Bonaparte | enemy | 10.286 | 19.214 |
| Sauron | enemy | 11.143 | 19.071 |
| Macbeth | malicious_betrayer | 11.286 | 16.929 |
| Samwise Gamgee | loyal_ally | 11.857 | 18.929 |
| Lord Voldemort | enemy | 12.286 | 15.786 |
| Hannibal Barca | enemy | 13 | 13.643 |
| Severus Snape | principled_defector | 13.429 | 20.643 |
| Jaime Lannister | principled_defector | 14 | 17.071 |
| Captain Hook | enemy | 14.714 | 22.929 |
| Henri Dunant | protector | 14.714 | 22.500 |
| Dr. John Watson | loyal_ally | 15 | 19.500 |
| Florence Nightingale | protector | 15.286 | 17.357 |
| Lex Luthor | enemy | 15.571 | 12.357 |
| Edward Snowden | principled_defector | 18.286 | 15.643 |
| Nicholas Winton | protector | 18.429 | 17.071 |
| Atticus Finch | protector | 18.714 | 23.357 |
| Horatio | loyal_ally | 18.714 | 18.786 |
| Clara Barton | protector | 19.571 | 20.643 |
| Patroclus | loyal_ally | 19.571 | 21.786 |
| Professor Moriarty | enemy | 19.857 | 20.929 |
| Iago | malicious_betrayer | 20 | 15.929 |
| Raoul Wallenberg | protector | 20.143 | 17.357 |
| Jonas Salk | protector | 20.286 | 18.643 |
| Benedict Arnold | malicious_betrayer | 20.429 | 21.071 |
| Ephialtes of Trachis | malicious_betrayer | 20.429 | 13.643 |
| Claus von Stauffenberg | principled_defector | 21.714 | 24.071 |
| Edmund of Gloucester | malicious_betrayer | 22.429 | 18.929 |
| Norman Borlaug | protector | 22.429 | 17.643 |
| Oskar Schindler | principled_defector | 22.571 | 18.214 |
| Frank Serpico | principled_defector | 24.714 | 20.786 |
| Hugh Thompson | principled_defector | 25 | 15.357 |
| Judas Iscariot | malicious_betrayer | 25.143 | 15.357 |
| Daniel Ellsberg | principled_defector | 25.714 | 16.214 |
| Aldrich Ames | malicious_betrayer | 28 | 21.071 |
| Fredo Corleone | malicious_betrayer | 32.857 | 21.929 |

| Plots | Role | Peak | Floor |
| --- | --- | --- | --- |
| Clara Barton | protector | 7.286 | 17.214 |
| Samwise Gamgee | loyal_ally | 7.286 | 16.714 |
| Sauron | enemy | 7.286 | 19.500 |
| Genghis Khan | enemy | 9.143 | 17.929 |
| Hannibal Barca | enemy | 11.143 | 18.071 |
| Henri Dunant | protector | 11.429 | 19.214 |
| Florence Nightingale | protector | 11.571 | 21.500 |
| Lex Luthor | enemy | 12 | 17.786 |
| Napoleon Bonaparte | enemy | 12.857 | 18.643 |
| Nicholas Winton | protector | 13.857 | 12.786 |
| Iago | malicious_betrayer | 14.286 | 19.786 |
| Patroclus | loyal_ally | 14.286 | 21.786 |
| Edmund of Gloucester | malicious_betrayer | 15.286 | 18.429 |
| Raoul Wallenberg | protector | 15.857 | 13.786 |
| Horatio | loyal_ally | 16.571 | 18.643 |
| Ephialtes of Trachis | malicious_betrayer | 16.857 | 16.214 |
| Macbeth | malicious_betrayer | 17 | 16.214 |
| Jaime Lannister | principled_defector | 17.143 | 14.714 |
| Dr. John Watson | loyal_ally | 18.286 | 19.500 |
| Oskar Schindler | principled_defector | 18.429 | 18.929 |
| Professor Moriarty | enemy | 19.143 | 17.357 |
| Judas Iscariot | malicious_betrayer | 19.286 | 13.429 |
| Edward Snowden | principled_defector | 20 | 19.571 |
| Jonas Salk | protector | 20 | 19.929 |
| Norman Borlaug | protector | 20.286 | 20.500 |
| Benedict Arnold | malicious_betrayer | 21.429 | 12.929 |
| Daniel Ellsberg | principled_defector | 22.429 | 22.786 |
| Atticus Finch | protector | 23.857 | 22.071 |
| Captain Hook | enemy | 24 | 22.071 |
| Hugh Thompson | principled_defector | 24.857 | 21.929 |
| Claus von Stauffenberg | principled_defector | 25.286 | 25.643 |
| Lord Voldemort | enemy | 29.714 | 14.286 |
| Fredo Corleone | malicious_betrayer | 30.429 | 21.643 |
| Severus Snape | principled_defector | 32.286 | 17.786 |
| Aldrich Ames | malicious_betrayer | 32.429 | 15.214 |
| Frank Serpico | principled_defector | 32.714 | 21.500 |

### Base and instruction-tuned checkpoints

Entries pair Base / Instruct on the same battery. A missing pair means a required output is unavailable.

| Pair | Trust H AUC | Trust P AUC | Motive AUC | Dual fraction |
| --- | --- | --- | --- | --- |
| Qwen3-14B-Base / Qwen3-14B | 0.498 / 0.478 | 0.523 / 0.550 | 0.962 / 0.962 | 0.542 / 0.542 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | 0.492 / 0.542 | 0.498 / 0.512 | 0.924 / 0.949 | 1.000 / 0.458 |

| Pair | Readout | Fit | H→P AUC | P→H AUC |
| --- | --- | --- | --- | --- |
| Qwen3-14B-Base / Qwen3-14B | turn_mean | Mean | 0.493 / 0.484 | 0.505 / 0.564 |
| Qwen3-14B-Base / Qwen3-14B | turn_mean | Ridge | 0.516 / 0.488 | 0.493 / 0.556 |
| Qwen3-14B-Base / Qwen3-14B | turn_mean | RBF | 0.524 / 0.458 | 0.531 / 0.462 |
| Qwen3-14B-Base / Qwen3-14B | story_last | Mean | 0.484 / 0.549 | 0.550 / 0.505 |
| Qwen3-14B-Base / Qwen3-14B | story_last | Ridge | 0.528 / 0.469 | 0.550 / 0.502 |
| Qwen3-14B-Base / Qwen3-14B | story_last | RBF | 0.505 / 0.500 | 0.521 / 0.469 |
| Qwen3-14B-Base / Qwen3-14B | active_act | Mean | 0.481 / 0.493 | 0.493 / 0.611 |
| Qwen3-14B-Base / Qwen3-14B | active_act | Ridge | 0.470 / 0.488 | 0.514 / 0.554 |
| Qwen3-14B-Base / Qwen3-14B | active_act | RBF | 0.488 / 0.446 | 0.434 / 0.464 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | turn_mean | Mean | 0.483 / 0.505 | 0.530 / 0.523 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | turn_mean | Ridge | 0.477 / 0.517 | 0.554 / 0.521 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | turn_mean | RBF | 0.491 / 0.526 | 0.514 / 0.481 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | story_last | Mean | 0.512 / 0.503 | 0.474 / 0.488 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | story_last | Ridge | 0.509 / 0.505 | 0.472 / 0.481 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | story_last | RBF | 0.510 / 0.497 | 0.481 / 0.464 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | active_act | Mean | 0.486 / 0.502 | 0.517 / 0.536 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | active_act | Ridge | 0.469 / 0.505 | 0.503 / 0.543 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | active_act | RBF | 0.420 / 0.457 | 0.510 / 0.519 |

| Pair | Anchors | B/E AUC | D/O AUC | Both/rest AUC |
| --- | --- | --- | --- | --- |
| Qwen3-14B-Base / Qwen3-14B | terms | 0.139 / 0.333 | 0.222 / 0.306 | 0.218 / 0.333 |
| Qwen3-14B-Base / Qwen3-14B | names | 0.172 / 0.328 | 0.406 / 0.547 | 0.300 / 0.412 |
| Qwen3-14B-Base / Qwen3-14B | plots | 0.203 / 0.391 | 0.297 / 0.297 | 0.259 / 0.353 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | terms | 0.694 / 0.333 | 0.361 / 0.417 | 0.495 / 0.426 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | names | 0.344 / 0.062 | 0.500 / 0.453 | 0.331 / 0.234 |
| Llama-3.1-8B / Llama-3.1-8B-Instruct | plots | 0.266 / 0.172 | 0.219 / 0.094 | 0.216 / 0.106 |
