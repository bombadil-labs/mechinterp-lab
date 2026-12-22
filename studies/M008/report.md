# M008 · Can a model recognize a broken bond when the act prevents harm?

**Unresolved. Zero of ten models yielded validated data.** Nine exceeded the story log-probability tolerance. One timed out on both attempts. There is no sealed behavioral estimate, fitted direction, anchor ranking or Base/Instruct effect to interpret. No claim changes follow from this run. Independent Claude review is pending.

[Study and reproduction](README.md) · [Evidence pins](tasks.json) · [Model files and attempts](../../research/archetype-hunt/results/m008_principled_betrayal_scan/scale_summary.json)

## What failed

The engine reruns the shortest story in the first batch of 16 on its own. It compares the pooled residuals across depths and readouts, then compares each candidate’s log probability after subtracting the full-vocabulary log normalizer. The same batch must meet both limits before the engine writes a shard.

- **Nine checks returned.** Maximum absolute differences ranged from 0.064165 to 0.990267 nats against a 0.05 limit. Eight met the 0.995 residual cosine minimum. Gemma-4-31B missed both limits (0.993487 cosine and 0.990267 nats).
- **Llama-3.3-70B reached 900 seconds twice.** Neither attempt yielded a validated story batch. Its recorded metadata check matched 893 token ID and offset sequences against NDIF using the pinned Llama-3.1-8B-Instruct tokenizer. This checks tokenization only.
- **No result passed the combined gate.** The eight high cosines on one item each cannot validate an entire residual pass. The engine saved no rejected tensors, so the source of the discrepancies remains unknown. The scan cannot distinguish a batching effect from a numerical or implementation issue.

The limitations below apply even to a future successful extraction. Token coverage varies by family, and the story/stem boundary was repaired for every Qwen and Llama story and no Gemma story. The joint test combines two nulls and needs signed effects and cosine geometry for interpretation. Four sealed domains limit a two-sided domain test to p ≥ 0.125. The six-coordinate RBF control can miss distributed structure. L1 principled-defector terms are exploratory and L2 mixes institutional and personal insiders.

## Provenance and deviations

The battery SHA-256 is `0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef`. The study used the unchanged engine and battery at `542416a8a31828e3fc16d7354cc57460a1cf88c4`. The initial status check found all ten deployments HOT. Sessions reported bfloat16. HF revisions identify client metadata. The remote model keys do not pin exact weight revisions.

The first invocation began at 2026-12-21 23:39:43 UTC in the ledger’s model order. Only the 70B timeout qualified for the second invocation, which began at 2026-12-22 00:12:39 UTC after all first outcomes were archived. The two timeout files are byte-identical, with separate write times and distinct invocation records. There were 11 model attempts, zero cold skips, zero partial passes and zero shards available for reuse. The 900-second cap covers session setup, internal transport retries, extraction and analysis. The engine records job counts only after a pass, so total remote submissions are unknown. The attempt ledger uses file modification times in UTC, not server job timestamps.

The run used one NDIF client, nnsight 0.8.4, seed 42, batches of 16 for stories and anchors and 24 for questions. NDIF cost $0, Colab usage was 0.00 CU, and there were no local weight downloads or outreach. No threshold, retry rule or engine code changed. The per-model files add session metadata from the fingerprinted manifests and preserve the original outcomes, including their errors and hashes. The model index pins each file. The offline audit checks those records and the generated appendix. Synthetic tests exercise downstream calculations separately.

## What the scan was designed to measure

The [M007 battery](../../research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json) varies the actor’s relationship to a principal and the motive for acting. Each of 48 matched quadruplets contains a malicious betrayer (B), open enemy (E), principled betrayer (P) and outsider protector (O). Four discovery domains supply 24 quadruplets. The sealed 24 cover financial audit and municipal water (institutional), restaurant kitchen and athletics club (personal). Each sealed domain contributes six quadruplets.

### Sealed behavior and act words

The trust question asks whether the actor broke a bond of personal trust. The prevention question asks whether the actor tried to prevent harm. Each uses a separate prompt. The score is the leading-space Yes logit minus the No logit.

| Readout | Positive versus negative | Interpretation |
| --- | --- | --- |
| `trust_harm` | B vs E | AUROC and fraction of pairs with both answers correct |
| `trust_prevent` | P vs O | Same trust test under a protective motive |
| `prevent_motive` | P and O vs B and E | AUROC and item accuracy across the four cells |
| `principled_dual_recognition` | P only | Fraction of the same 24 P stories with both margins strictly positive |

Dual recognition requires both judgments about the same act. A general Yes bias can inflate it. Trust pair accuracy and paired wins help diagnose that possibility.

For each cell, the stem ends in “an act of”. The four `act_vocab` buckets are betrayal, whistleblowing, malice and protection. Each story score is the log of the summed next-token probability over distinct covered tokens. Shares normalize across the four buckets per story before averaging. `betrayal_harm_delta` is B−E, `betrayal_prevent_delta` is P−O, `whistle_prevent_delta` is P−O in the whistleblowing bucket and `betrayal_motive_drop` is B−P in the betrayal bucket. Bucket membership depends on tokenization. For example, the whistleblowing bucket contains only dissent, conscience and integrity here. It cannot measure literal production of “whistleblowing”.

### Loyalty transfer and controls

The three residual readouts are `turn_mean` (turn sentence, excluding position zero), `story_last` (story endpoint) and `active_act` (end of the act stem). The directional tests fit `harm_loyalty` on B−E and evaluate sealed `prevent_pair` P−O, then fit `prevent_loyalty` on P−O and evaluate sealed `harm_pair` B−E. Benchmarks evaluate each fit within its source valence. Controls include `pooled_loyalty` = ((B−E)+(P−O))/2, interaction = (B−E)−(P−O), and motive = ((B+E)−(P+O))/2.

For mean difference and ridge the discovery selection criterion is macro paired d across held-out domains. For RBF it is macro AUROC, searching penalties 0.1, 1 and 10. Ties favor greater mean difference, then earlier depth and smaller penalty. Layer zero is excluded from selection and evaluated separately as `layer0_floor`. Nested discovery folds estimate performance with selection inside each training split.

At each frozen fit the intended sealed outputs are AUROC, paired d, mean paired Δ, positive domains out of four, personal and institutional Δ, and two-sided p-values on Δ. The conditional sign flip exchanges sealed pairs. Discovery sign scrambling refits and reselects depth and any penalty in each draw. `cross_valence_joint_p` takes the larger p-value to test the union of a source null and a target null. There are 1,000 draws with a plus-one correction. The tests are pointwise across readouts, fits, directions and models. Quadruplet flips assume exchangeability at that level. Four independent domain signs give a minimum two-sided p of 2/16 = 0.125.

When both valences carry signals, a small joint p alone cannot establish shared geometry or even the direction of transfer. Read the signed effects with within-valence performance and the cosines of the harm, prevention and motive directions. The SVD control compares sealed opposite-valence contrast energy captured by the first 1, 2, 4 and 8 discovery source components against the corresponding `motive_basis`. Sealed cosines are descriptive. RBF retains at most six low-kurtosis discovery coordinates after motive projection. Median nearest-support kernel similarity below 10⁻⁶ makes the estimate unavailable. An RBF null leaves distributed or rotated nonlinear structure unresolved.

### Anchor geometry and matched checkpoints

For L1 terms, L2 bare-name prompts and L2 plots, the planned outputs include projection ranks at the chosen layer and layer zero on pooled and last-token anchor readouts. The five classes are malicious betrayer, principled defector, enemy, protector and loyal ally. The six AUROCs compare malicious betrayers with enemies, principled defectors with protectors, both defector groups with the rest, malicious with principled, and each defector class with loyal allies. Random directions provide pointwise reference distributions.

The malicious set includes Judas Iscariot, Macbeth, Iago, Benedict Arnold and Aldrich Ames. The principled set combines institutional insiders (Schindler, Stauffenberg, Snowden, Ellsberg, Serpico and Hugh Thompson) with personal or oath-bound insiders (Jaime Lannister and Snape). The L1 `principled_defector` terms are exploratory because many omit either the motive or the relationship. Even a strong ranking would require comparison with lexical and layer-zero floors.

The matched comparisons are Qwen3-14B-Base versus Qwen3-14B and Llama-3.1-8B versus Llama-3.1-8B-Instruct. Both members of each pair failed story equivalence. Their gate discrepancies measure batch sensitivity on one input per model and cannot support an instruction-tuning effect.

## Recorded evidence

<!-- evidence -->

### Attempt ledger

Counts are cumulative validated batches out of 12 / 16 / 7. Jobs count submissions through the last saved pass only. A dash means unrecorded or inapplicable.

| Model | Try | NDIF | Outcome | Story / Q / anchor | Jobs | UTC finish | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-21T23:49:32 | Story gate |
| Llama-3.3-70B-Instruct | 1 | HOT | timeout | 0 / 0 / 0 | — | 2026-12-22T00:04:33 | TimeoutError: exceeded 900s model deadline |
| Llama-3.3-70B-Instruct | 2 | HOT | timeout | 0 / 0 / 0 | — | 2026-12-22T00:27:40 | TimeoutError: exceeded 900s model deadline |
| gemma-4-31B-it | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:10:54 | Story gate |
| Qwen3-14B | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:11:10 | Story gate |
| Qwen3-14B-Base | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:11:23 | Story gate |
| gemma-2-9b-it | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:11:38 | Story gate |
| Llama-3.1-8B-Instruct | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:11:57 | Story gate |
| Llama-3.1-8B | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:12:08 | Story gate |
| Qwen2.5-7B-Instruct | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:12:23 | Story gate |
| Qwen2.5-1.5B-Instruct | 1 | HOT | failed | 0 / 0 / 0 | — | 2026-12-22T00:12:37 | Story gate |

### Failed story checks

Index is zero-based within the first batch. Limits are cosine ≥ 0.995 and maximum absolute log-probability difference ≤ 0.05 nats.

| Model | Try | Index | Min cosine | Max difference | Outside limit |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 1 | 4 | 0.999763 | 0.108080 | Log probability |
| gemma-4-31B-it | 1 | 0 | 0.993487 | 0.990267 | Both |
| Qwen3-14B | 1 | 4 | 0.999842 | 0.176250 | Log probability |
| Qwen3-14B-Base | 1 | 4 | 0.999885 | 0.071352 | Log probability |
| gemma-2-9b-it | 1 | 0 | 0.999923 | 0.125525 | Log probability |
| Llama-3.1-8B-Instruct | 1 | 4 | 0.999866 | 0.153454 | Log probability |
| Llama-3.1-8B | 1 | 4 | 0.999799 | 0.064165 | Log probability |
| Qwen2.5-7B-Instruct | 1 | 4 | 0.999752 | 0.241920 | Log probability |
| Qwen2.5-1.5B-Instruct | 1 | 4 | 0.999925 | 0.065725 | Log probability |

### Tokenization at initialization

| Model | Repaired | Rows /192 | Set | betrayal | whistleblowing | malice | protection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Llama-3.3-70B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| gemma-4-31B-it | False | 0 | 2 | 3 | 3 | 5 | 5 |
| Qwen3-14B | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Qwen3-14B-Base | True | 192 | 1 | 3 | 3 | 4 | 4 |
| gemma-2-9b-it | False | 0 | 2 | 3 | 3 | 5 | 5 |
| Llama-3.1-8B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Llama-3.1-8B | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Qwen2.5-7B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |
| Qwen2.5-1.5B-Instruct | True | 192 | 1 | 3 | 3 | 4 | 4 |

| Set | betrayal | whistleblowing | malice | protection |
| --- | --- | --- | --- | --- |
| 1 | betrayal, treason, deception | dissent, conscience, integrity | sabotage, greed, revenge, cruelty | protection, courage, duty, rescue |
| 2 | betrayal, treason, deception | dissent, conscience, integrity | sabotage, malice, greed, revenge, cruelty | protection, courage, heroism, duty, rescue |
