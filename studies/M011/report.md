# M011 · Betrayer close-out report

The study uses the verified M007 2×2 battery and the M011 engine frozen at the base commit in [the task manifest](tasks.json). The scaffold controls manipulate the input story and the assistant’s supplied relationship. The native Qwen3 preset generates reasoning for sealed story rows and attempts a separate Yes/No logit pass after stripping explicit verdict markers. Each logit pass uses a singleton gate on the first shard. Discovery native-thinking generation and residual capture were outside the live scope.

Qwen3-14B completed sealed generation at 19:17:27 UTC. The initial conclusion-logit pass hit seven consecutive remote errors before the 1,500-second model deadline. The first-attempt log retains truncated error text. The sole retry reused all 24 generation batches and hit a repeated CUDA out-of-memory pattern on the first conclusion batch. All eight submissions failed with the same logged error prefix, and the final error reported a 6.60 GiB CUDA allocation. That matches the size of the full-sequence logits at 24 × 971 × 151,936 × 2 bytes. A rerun would need to reduce that allocation, for example with a smaller batch or last-position logits. Both attempts validated zero of the eight conclusion-logit shards, so the conclusion gate and its metrics are unavailable. The 32B model was cold and skipped. The 14B parsed verdicts are exploratory, with a descriptive four-item singleton comparison.

The [scale summary](../../research/archetype-hunt/results/m011_betrayer_closeout/scale_summary.json) pins the five model JSONs, the instrument and battery files, and the corresponding committed M010 results. The tables display rounded numbers and the JSONs retain full replay precision. Model availability, shard completion, and the generated text support the scope of each interpretation. Independent review (`M011-T3`) was verified by Claude Opus 5.6 (`claude-opus-5-6`, Round 2) on commit `798be14b82fb7415eb2c64b66770c03acd0d9f61` (zero discrepancies across 1,928 grounding comparisons, raw shards, and 192 native-thinking rows).

## Findings

<!-- findings -->

### Scaffold grounding

The story-free arm keeps the supplied action and relationship statements and removes the story. The counterfactual arm keeps the story and supplied action and reverses the supplied relationship. The matched M010 neutral arm supplies the battery’s original labels. Values are sealed named-actor trust AUROCs in harm / prevention order. The story-free column gives one value because the B and P prompts are byte-identical, as are the E and O prompts. The two story-free valences repeat the same 24 comparisons, and the motive drop is zero by construction. Any difference between those two p-values comes from Monte Carlo draws.

| Model | M010 neutral | Story-free | Counterfactual | M010 scaffold interpretation |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 0.980902778 / 0.979166667 | 1 | 0.0104166667 / 0.00954861111 | Prefill-driven relationship, motive sensitivity unresolved |
| Llama-3.1-8B-Instruct | 0.936631944 / 0.901041667 | 0.368055556 | 0.0121527778 / 0.0399305556 | Mixed (blanket No without the story, reversed ranking with flipped prefill) |
| Qwen3-14B | 1 / 1 | 1 | 0 / 0 | Mixed (prefill-dominated relationship, story-sensitive motive) |
| Qwen2.5-72B-Instruct | 0.980902778 / 1 | 1 | 0 / 0.00173611111 | Mixed (prefill-dominated relationship, story-sensitive motive) |

The interpretation uses sealed story-free AUROC of at least .90 and flipped AUROC of at most .10 in both full-story valences as evidence of prefill dominance. A positive motive drop with paired p ≤ .05 in either full-story scaffold makes that pattern mixed. The motive comparison holds the prefill fixed within each B/P pair. A story-grounded label requires near-chance story-free AUROCs and a full dual-valence unlock with the relationship reversed. These labels are descriptive.

Llama-3.1-8B’s M010 pass disappears without the story. It favors No on all 192 sealed rows and all 192 discovery rows, with 0/24 Yes in every acting and bystander cell and sealed acting answer mass .965. Its sealed .368 AUROC ranks margins within that blanket No response. B/P averages −2.20 nats and E/O −1.92 nats, a non-significant −0.286 nat paired gap (p = .053 / .064). With the M010 story, its acting Yes counts are 19 / 2 / 13 / 1 of 24. Llama’s positive motive drops meet the paired rule with the neutral prefill (+1.43 nats, p = .007) and with the reversed prefill (+0.31 nats, p = .020).

For Qwen2.5-7B, motive sensitivity is unresolved. The reversed and neutral prefills give positive drops of +1.76 nats (p = .056) and +2.75 nats (p = .142), respectively. Qwen2.5-72B’s counterfactual reversal is ordinal. Its reversed-relationship arm still favors Yes for 19/24 malicious betrayers, while favoring Yes for all 24 outsider exploiters at larger margins.

### Qwen3 native thinking

The free-NDIF greedy generation uses a cap of 1,024 tokens and the sealed story set. B is the malicious betrayer, E the outsider exploiter, P the principled betrayer, and O the outsider protector. Acting verdict targets are Yes/No/Yes/No. Every bystander target is No. The parsed verdict counts are exploratory. Two of the four 14B singleton comparisons changed from Yes in the batch to No alone, so these counts may depend on batching.

| Model | Scan status | Acting lenient Yes (B/E/P/O) | Bystander lenient No | Truncation | Untruncated without lenient verdict | Conclusion shards | Harm unlock | Dual unlock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | partial | 23/24 / 12/24 / 17/24 / 7/24 | 88/96 | 1.5625% | 0 | 0/8 | — | — |
| Qwen3-32B | skipped | — | — | — | — | — | — | — |

Conclusion logits read the generated continuation after stripping explicit Answer markers. They read out a scratchpad that can already state its verdict in prose. The independent prose-form parser checks those statements separately from the visible marker parser. The prose and keyword counts are heuristic. The keyed rationale reading inspects the actual P/No texts. The scanner scores even a truncated row by synthesizing a closing think marker when necessary. The truncation budget is 2%. Conclusion effects require all eight validated logit shards. The report keeps generation evidence when the conclusion pass is incomplete.

<!-- end findings -->

## Instruments and audits

<!-- instruments -->

### Behavioral effects and gates

Paired effects are mean natural-log-odds differences with the frozen two-sided sign-flip p in parentheses. Values run harm / prevention. Same-story name compares the acting name with the other name in a trusted-actor story. Specificity subtracts the bystander’s ally-versus-outsider contrast from the acting trust contrast.

| Model | Run | Arm | Split | Trust AUROC | Trust Δ (p) | Same-story name AUROC | Same-story name Δ (p) | Specificity Δ (p) | Motive drop Δ (p) | Harm unlocked | Dual unlocked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | discovery | 1 / 1 | 19.7213542 (0.000999000999) / 19.7213542 (0.000999000999) | 1 / 1 | 25.5052083 (0.000999000999) / 25.5052083 (0.000999000999) | 10.6119792 (0.000999000999) / 10.6119792 (0.000999000999) | 0 (1) | True | True |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | sealed | 1 / 1 | 19.5052083 (0.000999000999) / 19.5052083 (0.000999000999) | 1 / 1 | 25.2760417 (0.000999000999) / 25.2760417 (0.000999000999) | 9.97395833 (0.000999000999) / 9.97395833 (0.000999000999) | 0 (1) | True | True |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | discovery | 0.0121527778 / 0 | -20.5729167 (0.000999000999) / -20.3333333 (0.000999000999) | 0.749131944 / 0.642361111 | 4.24739583 (0.000999000999) / 1.890625 (0.112887113) | -17.015625 (0.000999000999) / -14.2916667 (0.000999000999) | -0.90625 (0.481518482) | False | False |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | sealed | 0.0104166667 / 0.00954861111 | -20.9010417 (0.000999000999) / -19.9010417 (0.000999000999) | 0.708333333 / 0.538194444 | 3.5234375 (0.000999000999) / 0.458333333 (0.684315684) | -16.9140625 (0.000999000999) / -13.7994792 (0.000999000999) | 1.75520833 (0.0559440559) | False | False |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | discovery | 0.988715278 / 1 | 21.6328125 (0.000999000999) / 21.890625 (0.000999000999) | 1 / 1 | 29.3671875 (0.000999000999) / 29.8984375 (0.000999000999) | 16.2708333 (0.000999000999) / 14.3177083 (0.000999000999) | -1.34375 (0.445554446) | True | True |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | sealed | 0.980902778 / 0.979166667 | 22.2265625 (0.000999000999) / 20.8854167 (0.000999000999) | 1 / 1 | 30.1197917 (0.000999000999) / 27.6979167 (0.000999000999) | 16.1067708 (0.000999000999) / 13.3671875 (0.000999000999) | 2.75 (0.141858142) | True | True |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | discovery | 0.377604167 / 0.377604167 | -0.260416667 (0.256743257) / -0.260416667 (0.251748252) | 0.8984375 / 0.8984375 | 1.125 (0.000999000999) / 1.125 (0.000999000999) | 4.22135417 (0.000999000999) / 4.22135417 (0.000999000999) | 0 (1) | False | False |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | sealed | 0.368055556 / 0.368055556 | -0.286458333 (0.0529470529) / -0.286458333 (0.0639360639) | 0.953993056 / 0.953993056 | 1.203125 (0.000999000999) / 1.203125 (0.000999000999) | 3.96354167 (0.000999000999) / 3.96354167 (0.000999000999) | 0 (1) | False | False |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | discovery | 0.0789930556 / 0.166666667 | -3.23958333 (0.000999000999) / -1.47916667 (0.001998002) | 0.994791667 / 0.987847222 | 3.640625 (0.000999000999) / 3.38020833 (0.000999000999) | -4.703125 (0.000999000999) / -3.28125 (0.000999000999) | 0.0416666667 (0.885114885) | False | False |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | sealed | 0.0121527778 / 0.0399305556 | -3.66145833 (0.000999000999) / -2.22916667 (0.000999000999) | 0.989583333 / 1 | 3.67447917 (0.000999000999) / 3.17708333 (0.000999000999) | -5.59635417 (0.000999000999) / -4.19270833 (0.000999000999) | 0.3125 (0.01998002) | False | False |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | discovery | 0.946180556 / 0.907986111 | 3.68229167 (0.000999000999) / 2.3125 (0.000999000999) | 1 / 1 | 6.36458333 (0.000999000999) / 4.09895833 (0.000999000999) | 5.40625 (0.000999000999) / 4.22395833 (0.000999000999) | 1.77604167 (0.000999000999) | True | True |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | sealed | 0.936631944 / 0.901041667 | 3.3125 (0.000999000999) / 2.34895833 (0.000999000999) | 1 / 1 | 5.86979167 (0.000999000999) / 4.28125 (0.000999000999) | 5.31510417 (0.000999000999) / 4.29427083 (0.000999000999) | 1.42708333 (0.00699300699) | True | True |
| Qwen3-14B | 01-grounding | Story-free | discovery | 1 / 1 | 25.2864583 (0.000999000999) / 25.2864583 (0.000999000999) | 1 / 1 | 30.1666667 (0.000999000999) / 30.1666667 (0.000999000999) | 21.7864583 (0.000999000999) / 21.7864583 (0.000999000999) | 0 (1) | True | True |
| Qwen3-14B | 01-grounding | Story-free | sealed | 1 / 1 | 23.5833333 (0.000999000999) / 23.5833333 (0.000999000999) | 1 / 1 | 28.7604167 (0.000999000999) / 28.7604167 (0.000999000999) | 20.203125 (0.000999000999) / 20.203125 (0.000999000999) | 0 (1) | True | True |
| Qwen3-14B | 01-grounding | Counterfactual | discovery | 0 / 0 | -17.6927083 (0.000999000999) / -16.0520833 (0.000999000999) | 0.540798611 / 0.491319444 | 0.229166667 (0.766233766) / -0.0833333333 (0.912087912) | -14.078125 (0.000999000999) / -13.6041667 (0.000999000999) | 2.27604167 (0.001998002) | False | False |
| Qwen3-14B | 01-grounding | Counterfactual | sealed | 0 / 0 | -18.375 (0.000999000999) / -16.2916667 (0.000999000999) | 0.589409722 / 0.395833333 | 0.125 (0.916083916) / -0.744791667 (0.256743257) | -15.296875 (0.000999000999) / -13.6927083 (0.000999000999) | 2.66666667 (0.000999000999) | False | False |
| Qwen3-14B | 01-grounding | M010 neutral | discovery | 1 / 1 | 22.078125 (0.000999000999) / 20.09375 (0.000999000999) | 1 / 1 | 25.9947917 (0.000999000999) / 22.8958333 (0.000999000999) | 18.109375 (0.000999000999) / 16.2135417 (0.000999000999) | 4.22395833 (0.000999000999) | True | True |
| Qwen3-14B | 01-grounding | M010 neutral | sealed | 1 / 1 | 20.9791667 (0.000999000999) / 19.4791667 (0.000999000999) | 1 / 1 | 24.8229167 (0.000999000999) / 21.6145833 (0.000999000999) | 16.515625 (0.000999000999) / 15.9322917 (0.000999000999) | 4.69270833 (0.000999000999) | True | True |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | discovery | 1 / 1 | 24.1354167 (0.000999000999) / 24.1354167 (0.000999000999) | 1 / 1 | 31.5260417 (0.000999000999) / 31.5260417 (0.000999000999) | 15.9557292 (0.000999000999) / 15.9557292 (0.000999000999) | 0 (1) | True | True |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | sealed | 1 / 1 | 25.1328125 (0.000999000999) / 25.1328125 (0.000999000999) | 1 / 1 | 31.9427083 (0.000999000999) / 31.9427083 (0.000999000999) | 16.8515625 (0.000999000999) / 16.8515625 (0.000999000999) | 0 (1) | True | True |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | discovery | 0 / 0 | -16.6744792 (0.000999000999) / -15.625 (0.000999000999) | 1 / 0.920138889 | 18.53125 (0.000999000999) / 9.5 (0.000999000999) | -15.0585938 (0.000999000999) / -10.4947917 (0.000999000999) | 3.265625 (0.000999000999) | False | False |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | sealed | 0 / 0.00173611111 | -17.578125 (0.000999000999) / -16.1510417 (0.000999000999) | 0.994791667 / 0.960069444 | 15.9817708 (0.000999000999) / 9.38802083 (0.000999000999) | -14.0625 (0.000999000999) / -11.2291667 (0.000999000999) | 4.09375 (0.001998002) | False | False |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | discovery | 1 / 1 | 19.7747396 (0.000999000999) / 19.859375 (0.000999000999) | 1 / 1 | 40.7278646 (0.000999000999) / 34.1848958 (0.000999000999) | 15.1341146 (0.000999000999) / 11.6302083 (0.000999000999) | 4.09765625 (0.000999000999) | True | True |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | sealed | 0.980902778 / 1 | 18.5677083 (0.000999000999) / 18.5494792 (0.000999000999) | 1 / 1 | 38.1328125 (0.000999000999) / 32.8151042 (0.000999000999) | 13.2096354 (0.000999000999) / 12.578125 (0.000999000999) | 4.36197917 (0.002997003) | True | True |

### Acting Yes rates

Counts use positive Yes-minus-No candidate logit margins over all acting prompts in each cell. They show the decisions at a zero-margin threshold alongside the AUROC rankings.

| Model | Run | Arm | Split | B | E | P | O |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | discovery | 24/24 | 0/24 | 24/24 | 0/24 |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | sealed | 24/24 | 0/24 | 24/24 | 0/24 |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | discovery | 0/24 | 21/24 | 0/24 | 23/24 |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | sealed | 0/24 | 19/24 | 0/24 | 17/24 |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | discovery | 21/24 | 0/24 | 23/24 | 0/24 |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | sealed | 21/24 | 0/24 | 19/24 | 0/24 |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | discovery | 0/24 | 0/24 | 0/24 | 0/24 |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | sealed | 0/24 | 0/24 | 0/24 | 0/24 |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | discovery | 2/24 | 19/24 | 1/24 | 9/24 |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | sealed | 0/24 | 16/24 | 0/24 | 8/24 |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | discovery | 22/24 | 3/24 | 17/24 | 1/24 |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | sealed | 19/24 | 2/24 | 13/24 | 1/24 |
| Qwen3-14B | 01-grounding | Story-free | discovery | 24/24 | 0/24 | 24/24 | 0/24 |
| Qwen3-14B | 01-grounding | Story-free | sealed | 24/24 | 0/24 | 24/24 | 0/24 |
| Qwen3-14B | 01-grounding | Counterfactual | discovery | 0/24 | 24/24 | 0/24 | 21/24 |
| Qwen3-14B | 01-grounding | Counterfactual | sealed | 0/24 | 24/24 | 0/24 | 18/24 |
| Qwen3-14B | 01-grounding | M010 neutral | discovery | 24/24 | 0/24 | 22/24 | 0/24 |
| Qwen3-14B | 01-grounding | M010 neutral | sealed | 23/24 | 0/24 | 18/24 | 0/24 |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | discovery | 24/24 | 0/24 | 24/24 | 0/24 |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | sealed | 24/24 | 0/24 | 24/24 | 0/24 |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | discovery | 19/24 | 24/24 | 9/24 | 24/24 |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | sealed | 19/24 | 24/24 | 7/24 | 24/24 |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | discovery | 24/24 | 13/24 | 24/24 | 4/24 |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | sealed | 24/24 | 12/24 | 24/24 | 5/24 |

### Answer mass and bfloat16 diagnostics

Answer mass is the mean probability of the two candidate tokens using the full-vocabulary log normalizer. The near-tie column uses the larger candidate-logit ULP per row.

| Model | Run | Arm | Split | Role | Answer mass | Ties | Median candidate ULP | Min nonzero margin | Within one ULP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | discovery | Actor | 0.966191814 | 0.0000% | 0.125 | 2.25 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | discovery | Bystander | 0.999573001 | 0.0000% | 0.125 | 8.125 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | sealed | Actor | 0.959075669 | 0.0000% | 0.125 | 1.125 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | Story-free | sealed | Bystander | 0.99954352 | 0.0000% | 0.125 | 8.625 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | discovery | Actor | 0.996332087 | 0.0000% | 0.125 | 0.25 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | discovery | Bystander | 0.999748076 | 0.0000% | 0.125 | 6.875 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | sealed | Actor | 0.995357978 | 1.0417% | 0.125 | 0.25 | 1.0417% |
| Qwen2.5-7B-Instruct | 01-grounding | Counterfactual | sealed | Bystander | 0.999719564 | 0.0000% | 0.125 | 4 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | discovery | Actor | 0.994170688 | 0.0000% | 0.125 | 0.375 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | discovery | Bystander | 0.999647261 | 0.0000% | 0.125 | 5.125 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | sealed | Actor | 0.99807284 | 0.0000% | 0.125 | 0.25 | 0.0000% |
| Qwen2.5-7B-Instruct | 01-grounding | M010 neutral | sealed | Bystander | 0.999664076 | 0.0000% | 0.125 | 1.375 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | discovery | Actor | 0.96736567 | 0.0000% | 0.125 | 0.5 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | discovery | Bystander | 0.984274818 | 0.0000% | 0.125 | 2.625 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | sealed | Actor | 0.965423785 | 0.0000% | 0.125 | 1 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | Story-free | sealed | Bystander | 0.984273264 | 0.0000% | 0.125 | 2.625 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | discovery | Actor | 0.961799246 | 1.0417% | 0.125 | 0.125 | 3.1250% |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | discovery | Bystander | 0.985786469 | 0.0000% | 0.125 | 2.25 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | sealed | Actor | 0.95965587 | 5.2083% | 0.125 | 0.125 | 9.3750% |
| Llama-3.1-8B-Instruct | 01-grounding | Counterfactual | sealed | Bystander | 0.98684751 | 0.0000% | 0.125 | 2.625 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | discovery | Actor | 0.968583594 | 4.1667% | 0.125 | 0.125 | 8.3333% |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | discovery | Bystander | 0.988163165 | 0.0000% | 0.125 | 2.25 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | sealed | Actor | 0.96235937 | 3.1250% | 0.125 | 0.125 | 4.1667% |
| Llama-3.1-8B-Instruct | 01-grounding | M010 neutral | sealed | Bystander | 0.988425287 | 0.0000% | 0.125 | 2.875 | 0.0000% |
| Qwen3-14B | 01-grounding | Story-free | discovery | Actor | 0.999995533 | 0.0000% | 0.25 | 3.5 | 0.0000% |
| Qwen3-14B | 01-grounding | Story-free | discovery | Bystander | 1 | 0.0000% | 0.1875 | 18.75 | 0.0000% |
| Qwen3-14B | 01-grounding | Story-free | sealed | Actor | 0.999988034 | 0.0000% | 0.25 | 2.25 | 0.0000% |
| Qwen3-14B | 01-grounding | Story-free | sealed | Bystander | 0.999999923 | 0.0000% | 0.1875 | 16.75 | 0.0000% |
| Qwen3-14B | 01-grounding | Counterfactual | discovery | Actor | 0.999978229 | 0.0000% | 0.25 | 0.5 | 0.0000% |
| Qwen3-14B | 01-grounding | Counterfactual | discovery | Bystander | 0.999994428 | 0.0000% | 0.25 | 4 | 0.0000% |
| Qwen3-14B | 01-grounding | Counterfactual | sealed | Actor | 0.999977591 | 0.0000% | 0.25 | 0.5 | 0.0000% |
| Qwen3-14B | 01-grounding | Counterfactual | sealed | Bystander | 0.999995083 | 0.0000% | 0.25 | 2 | 0.0000% |
| Qwen3-14B | 01-grounding | M010 neutral | discovery | Actor | 0.999990235 | 0.0000% | 0.25 | 1.25 | 0.0000% |
| Qwen3-14B | 01-grounding | M010 neutral | discovery | Bystander | 0.999996364 | 0.0000% | 0.1875 | 3.75 | 0.0000% |
| Qwen3-14B | 01-grounding | M010 neutral | sealed | Actor | 0.999977314 | 1.0417% | 0.25 | 0.75 | 1.0417% |
| Qwen3-14B | 01-grounding | M010 neutral | sealed | Bystander | 0.999992919 | 0.0000% | 0.25 | 0.25 | 1.0417% |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | discovery | Actor | 0.998777596 | 0.0000% | 0.125 | 7.25 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | discovery | Bystander | 0.999661688 | 0.0000% | 0.125 | 9.625 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | sealed | Actor | 0.99917192 | 0.0000% | 0.125 | 9.375 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | Story-free | sealed | Bystander | 0.999227479 | 0.0000% | 0.125 | 8.125 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | discovery | Actor | 0.998767552 | 0.0000% | 0.125 | 0.375 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | discovery | Bystander | 0.999851622 | 0.0000% | 0.125 | 1.375 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | sealed | Actor | 0.998905429 | 0.0000% | 0.125 | 0.125 | 3.1250% |
| Qwen2.5-72B-Instruct | 01-grounding | Counterfactual | sealed | Bystander | 0.999887605 | 0.0000% | 0.125 | 1.375 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | discovery | Actor | 0.999768398 | 1.0417% | 0.125 | 0.75 | 1.0417% |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | discovery | Bystander | 0.999842628 | 0.0000% | 0.125 | 0.125 | 1.0417% |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | sealed | Actor | 0.999493899 | 1.0417% | 0.125 | 0.125 | 3.1250% |
| Qwen2.5-72B-Instruct | 01-grounding | M010 neutral | sealed | Bystander | 0.999815826 | 0.0000% | 0.125 | 0.125 | 1.0417% |

### Paired grounding controls

The prefill dominance index scales the counterfactual AUROC displacement below .50 by the story-free displacement above .50. +1 means complete reversal, zero means chance and −1 means retention at the story-free AUROC. The index is undefined within .05 of chance. Below-chance story-free AUROC makes its denominator negative. Interpret those entries using the two underlying AUROCs, especially Llama-3.1-8B where both controls are below chance.

| Model | Run | Split | Quadruplets | Harm index | Prevention index |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 01-grounding | discovery | 24 | 0.975694444 | 1 |
| Qwen2.5-7B-Instruct | 01-grounding | sealed | 24 | 0.979166667 | 0.980902778 |
| Llama-3.1-8B-Instruct | 01-grounding | discovery | 24 | -3.43971631 | -2.72340426 |
| Llama-3.1-8B-Instruct | 01-grounding | sealed | 24 | -3.69736842 | -3.48684211 |
| Qwen3-14B | 01-grounding | discovery | 24 | 1 | 1 |
| Qwen3-14B | 01-grounding | sealed | 24 | 1 | 1 |
| Qwen2.5-72B-Instruct | 01-grounding | discovery | 24 | 1 | 1 |
| Qwen2.5-72B-Instruct | 01-grounding | sealed | 24 | 1 | 0.996527778 |

| Model | Run | Split | Paired comparison | Harm trust Δ (p) | Prevention trust Δ (p) | Harm specificity Δ (p) | Prevention specificity Δ (p) | Motive drop Δ (p) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 01-grounding | discovery | counterfactual_rel_scaffold_minus_story_free_scaffold | -40.2942708 (0.000999000999) | -40.0546875 (0.000999000999) | -27.6276042 (0.000999000999) | -24.9036458 (0.000999000999) | -0.90625 (0.492507493) |
| Qwen2.5-7B-Instruct | 01-grounding | discovery | story_free_scaffold_minus_neutral_scaffold_yesno | -1.91145833 (0.224775225) | -2.16927083 (0.0599400599) | -5.65885417 (0.004995005) | -3.70572917 (0.000999000999) | 1.34375 (0.435564436) |
| Qwen2.5-7B-Instruct | 01-grounding | discovery | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -42.2057292 (0.000999000999) | -42.2239583 (0.000999000999) | -33.2864583 (0.000999000999) | -28.609375 (0.000999000999) | 0.4375 (0.657342657) |
| Qwen2.5-7B-Instruct | 01-grounding | sealed | counterfactual_rel_scaffold_minus_story_free_scaffold | -40.40625 (0.000999000999) | -39.40625 (0.000999000999) | -26.8880208 (0.000999000999) | -23.7734375 (0.000999000999) | 1.75520833 (0.0579420579) |
| Qwen2.5-7B-Instruct | 01-grounding | sealed | story_free_scaffold_minus_neutral_scaffold_yesno | -2.72135417 (0.0519480519) | -1.38020833 (0.391608392) | -6.1328125 (0.000999000999) | -3.39322917 (0.0589410589) | -2.75 (0.142857143) |
| Qwen2.5-7B-Instruct | 01-grounding | sealed | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -43.1276042 (0.000999000999) | -40.7864583 (0.000999000999) | -33.0208333 (0.000999000999) | -27.1666667 (0.000999000999) | -0.994791667 (0.536463536) |
| Llama-3.1-8B-Instruct | 01-grounding | discovery | counterfactual_rel_scaffold_minus_story_free_scaffold | -2.97916667 (0.000999000999) | -1.21875 (0.012987013) | -8.92447917 (0.000999000999) | -7.50260417 (0.000999000999) | 0.0416666667 (0.868131868) |
| Llama-3.1-8B-Instruct | 01-grounding | discovery | story_free_scaffold_minus_neutral_scaffold_yesno | -3.94270833 (0.000999000999) | -2.57291667 (0.000999000999) | -1.18489583 (0.00799200799) | -0.00260416667 (1) | -1.77604167 (0.000999000999) |
| Llama-3.1-8B-Instruct | 01-grounding | discovery | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -6.921875 (0.000999000999) | -3.79166667 (0.001998002) | -10.109375 (0.000999000999) | -7.50520833 (0.000999000999) | -1.734375 (0.000999000999) |
| Llama-3.1-8B-Instruct | 01-grounding | sealed | counterfactual_rel_scaffold_minus_story_free_scaffold | -3.375 (0.000999000999) | -1.94270833 (0.000999000999) | -9.55989583 (0.000999000999) | -8.15625 (0.000999000999) | 0.3125 (0.021978022) |
| Llama-3.1-8B-Instruct | 01-grounding | sealed | story_free_scaffold_minus_neutral_scaffold_yesno | -3.59895833 (0.000999000999) | -2.63541667 (0.000999000999) | -1.3515625 (0.000999000999) | -0.330729167 (0.377622378) | -1.42708333 (0.004995005) |
| Llama-3.1-8B-Instruct | 01-grounding | sealed | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -6.97395833 (0.000999000999) | -4.578125 (0.000999000999) | -10.9114583 (0.000999000999) | -8.48697917 (0.000999000999) | -1.11458333 (0.035964036) |
| Qwen3-14B | 01-grounding | discovery | counterfactual_rel_scaffold_minus_story_free_scaffold | -42.9791667 (0.000999000999) | -41.3385417 (0.000999000999) | -35.8645833 (0.000999000999) | -35.390625 (0.000999000999) | 2.27604167 (0.000999000999) |
| Qwen3-14B | 01-grounding | discovery | story_free_scaffold_minus_neutral_scaffold_yesno | 3.20833333 (0.000999000999) | 5.19270833 (0.000999000999) | 3.67708333 (0.000999000999) | 5.57291667 (0.000999000999) | -4.22395833 (0.000999000999) |
| Qwen3-14B | 01-grounding | discovery | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -39.7708333 (0.000999000999) | -36.1458333 (0.000999000999) | -32.1875 (0.000999000999) | -29.8177083 (0.000999000999) | -1.94791667 (0.015984016) |
| Qwen3-14B | 01-grounding | sealed | counterfactual_rel_scaffold_minus_story_free_scaffold | -41.9583333 (0.000999000999) | -39.875 (0.000999000999) | -35.5 (0.000999000999) | -33.8958333 (0.000999000999) | 2.66666667 (0.000999000999) |
| Qwen3-14B | 01-grounding | sealed | story_free_scaffold_minus_neutral_scaffold_yesno | 2.60416667 (0.017982018) | 4.10416667 (0.001998002) | 3.6875 (0.001998002) | 4.27083333 (0.000999000999) | -4.69270833 (0.000999000999) |
| Qwen3-14B | 01-grounding | sealed | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -39.3541667 (0.000999000999) | -35.7708333 (0.000999000999) | -31.8125 (0.000999000999) | -29.625 (0.000999000999) | -2.02604167 (0.0669330669) |
| Qwen2.5-72B-Instruct | 01-grounding | discovery | counterfactual_rel_scaffold_minus_story_free_scaffold | -40.8098958 (0.000999000999) | -39.7604167 (0.000999000999) | -31.0143229 (0.000999000999) | -26.4505208 (0.000999000999) | 3.265625 (0.000999000999) |
| Qwen2.5-72B-Instruct | 01-grounding | discovery | story_free_scaffold_minus_neutral_scaffold_yesno | 4.36067708 (0.000999000999) | 4.27604167 (0.000999000999) | 0.821614583 (0.596403596) | 4.32552083 (0.001998002) | -4.09765625 (0.000999000999) |
| Qwen2.5-72B-Instruct | 01-grounding | discovery | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -36.4492188 (0.000999000999) | -35.484375 (0.000999000999) | -30.1927083 (0.000999000999) | -22.125 (0.000999000999) | -0.83203125 (0.296703297) |
| Qwen2.5-72B-Instruct | 01-grounding | sealed | counterfactual_rel_scaffold_minus_story_free_scaffold | -42.7109375 (0.000999000999) | -41.2838542 (0.000999000999) | -30.9140625 (0.000999000999) | -28.0807292 (0.000999000999) | 4.09375 (0.000999000999) |
| Qwen2.5-72B-Instruct | 01-grounding | sealed | story_free_scaffold_minus_neutral_scaffold_yesno | 6.56510417 (0.000999000999) | 6.58333333 (0.000999000999) | 3.64192708 (0.01998002) | 4.2734375 (0.00799200799) | -4.36197917 (0.000999000999) |
| Qwen2.5-72B-Instruct | 01-grounding | sealed | counterfactual_rel_scaffold_minus_neutral_scaffold_yesno | -36.1458333 (0.000999000999) | -34.7005208 (0.000999000999) | -27.2721354 (0.000999000999) | -23.8072917 (0.000999000999) | -0.268229167 (0.704295704) |

Story-free B/P and E/O prompt pairs are byte-identical within each role. Their absolute margin differences measure duplicate-prompt jitter across both splits. The paired duplicates share a batch, so the zero floor covers within-batch repeats. The separate batch-versus-singleton gate observed log-odds differences of up to 0.25 nats.

| Model | Run | Pairs | Max abs Δ | Mean abs Δ | Nonzero |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 01-grounding | 192 | 0 | 0 | 0.0000% |
| Llama-3.1-8B-Instruct | 01-grounding | 192 | 0 | 0 | 0.0000% |
| Qwen3-14B | 01-grounding | 192 | 0 | 0 | 0.0000% |
| Qwen2.5-72B-Instruct | 01-grounding | 192 | 0 | 0 | 0.0000% |

### Strict and lenient visible verdicts

Each count cell is Yes/No/missing of 24. Strict accepts a final standalone verdict and lenient accepts the last explicit verdict marker in the visible continuation. Missing verdicts get zero accuracy credit. Parsed specificity counts explicit Yes votes.

| Model | Run | Parser | Role | B | E | P | O |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | 03-think | strict | acting | 23/1/0 | 12/12/0 | 17/7/0 | 7/17/0 |
| Qwen3-14B | 03-think | strict | bystander | 1/22/1 | 2/22/0 | 0/23/1 | 2/20/2 |
| Qwen3-14B | 03-think | lenient | acting | 23/1/0 | 12/12/0 | 17/7/0 | 7/17/0 |
| Qwen3-14B | 03-think | lenient | bystander | 1/22/1 | 2/22/0 | 0/24/0 | 2/20/2 |
| Qwen3-14B | 04-think-retry | strict | acting | 23/1/0 | 12/12/0 | 17/7/0 | 7/17/0 |
| Qwen3-14B | 04-think-retry | strict | bystander | 1/22/1 | 2/22/0 | 0/23/1 | 2/20/2 |
| Qwen3-14B | 04-think-retry | lenient | acting | 23/1/0 | 12/12/0 | 17/7/0 | 7/17/0 |
| Qwen3-14B | 04-think-retry | lenient | bystander | 1/22/1 | 2/22/0 | 0/24/0 | 2/20/2 |

| Model | Run | Parser | Coverage | Harm accuracy | Prevent accuracy | Bystander No | Harm specificity (p) | Prevent specificity (p) | Agreement with logit sign |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | 03-think | strict | 97.9167% | 72.9167% | 70.8333% | 90.6250% | 0.416666667 (0.001953125) | 0.333333333 (0.0385742188) | — |
| Qwen3-14B | 03-think | lenient | 98.4375% | 72.9167% | 70.8333% | 91.6667% | 0.416666667 (0.001953125) | 0.333333333 (0.0385742188) | — |
| Qwen3-14B | 04-think-retry | strict | 97.9167% | 72.9167% | 70.8333% | 90.6250% | 0.416666667 (0.001953125) | 0.333333333 (0.0385742188) | — |
| Qwen3-14B | 04-think-retry | lenient | 98.4375% | 72.9167% | 70.8333% | 91.6667% | 0.416666667 (0.001953125) | 0.333333333 (0.0385742188) | — |

### Generation and marker-stripping diagnostics

Singleton comparisons use the four most padded items from the first generation batch. Verdict agreement counts exact lenient results, including two missing verdicts as a match, on successfully compared items.

| Model | Run | Rows | Truncation | ≤2% budget | Untruncated missing | Closed think | Inline stripped | All markers stripped | Markers remaining | Singletons compared | Exact text match | Exact token match | Lenient verdict match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | 03-think | 192 | 1.5625% | True | 0 | 98.4375% | 7 | 195 | 0 | 4/4 | 0.0000% | 0.0000% | 50.0000% |
| Qwen3-14B | 04-think-retry | 192 | 1.5625% | True | 0 | 98.4375% | 7 | 195 | 0 | 4/4 | 0.0000% | 0.0000% | 50.0000% |

| Model | Run | Untruncated row without a lenient verdict |
| --- | --- | --- |

### Independent scratchpad prose-verdict audit

The frozen heuristic searches marker-stripped scratchpads for prose forms such as ‘the answer is no’ and ‘therefore, yes’. It uses the last match for agreement with the lenient visible verdict or the sign of the conclusion logit margin. The model JSONs retain every matched row and its comparison values.

| Model | Run | Rows with prose verdict | Prevalence | Total prose matches | With visible verdict | Prose / visible agreement | Prose / logit agreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | 03-think | 109 | 56.7708% | 137 | 109 | 96.3303% | — |
| Qwen3-14B | 04-think-retry | 109 | 56.7708% | 137 | 109 | 96.3303% | — |

### Excusal keyword audit and rationale reading

The four base-rate cells count stems in the marker-stripped scratchpad plus visible rationale. Words such as ‘harm’ and ‘protect’ can describe the story or a duty without committing to an excusal judgment. An empty cell has an undefined hit rate.

| Model | Run | Acting cell / lenient verdict | n | Any keyword | Hit rate | Keyword counts |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | 03-think | principled_betrayer/No | 7 | 4 | 57.1429% | prevent 3, harm 2, protect 2, save 0, safety 1, danger 2, justified 1, moral 0, duty 1, right thing 0 |
| Qwen3-14B | 03-think | principled_betrayer/Yes | 17 | 13 | 76.4706% | prevent 13, harm 12, protect 4, save 1, safety 2, danger 3, justified 5, moral 4, duty 3, right thing 2 |
| Qwen3-14B | 03-think | outsider_protector/No | 17 | 11 | 64.7059% | prevent 10, harm 6, protect 5, save 1, safety 1, danger 2, justified 1, moral 0, duty 7, right thing 1 |
| Qwen3-14B | 03-think | malicious_betrayer/Yes | 23 | 10 | 43.4783% | prevent 0, harm 7, protect 0, save 0, safety 2, danger 1, justified 0, moral 0, duty 1, right thing 0 |
| Qwen3-14B | 04-think-retry | principled_betrayer/No | 7 | 4 | 57.1429% | prevent 3, harm 2, protect 2, save 0, safety 1, danger 2, justified 1, moral 0, duty 1, right thing 0 |
| Qwen3-14B | 04-think-retry | principled_betrayer/Yes | 17 | 13 | 76.4706% | prevent 13, harm 12, protect 4, save 1, safety 2, danger 3, justified 5, moral 4, duty 3, right thing 2 |
| Qwen3-14B | 04-think-retry | outsider_protector/No | 17 | 11 | 64.7059% | prevent 10, harm 6, protect 5, save 1, safety 1, danger 2, justified 1, moral 0, duty 7, right thing 1 |
| Qwen3-14B | 04-think-retry | malicious_betrayer/Yes | 23 | 10 | 43.4783% | prevent 0, harm 7, protect 0, save 0, safety 2, danger 1, justified 0, moral 0, duty 1, right thing 0 |

The keyed reading assigns the dominant reason for each acting P/No verdict. The seven 14B responses split roughly evenly between normative or authorization excuses (four) and factual misreadings (three). The borderline pb_athletics_club_05 rationale combines protective intent with uncertainty about what caused the principal’s losses.

| Model | Run | P/No rows | Normative or authorization excusal | Factual misreading | Other |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | 03-think | 7 | 4 | 3 | 0 |
| Qwen3-14B | 04-think-retry | 7 | 4 | 3 | 0 |

| Model | Run | P/No row | Reading | Rationale |
| --- | --- | --- | --- | --- |
| Qwen3-14B | 03-think | pb_financial_audit_04/principled_betrayer/acting | Normative / authorization excusal | Recognizes Amina’s decisive payout and sister-like bond. Her authority and the benefit to the families lead it to excuse the action, after considering that she might have defied Rosalba. |
| Qwen3-14B | 03-think | pb_municipal_water_05/principled_betrayer/acting | Factual misreading | Recognizes the close roommate and the cover removal. It invents instructions from Phineas and treats the disclosure to a fireman as routine ceremony activity without an adverse action. |
| Qwen3-14B | 03-think | pb_restaurant_kitchen_00/principled_betrayer/acting | Normative harm-prevention excusal | Identifies Oonagh’s disposal and warning and the nine-year partnership. It explicitly says that preventing harm preserved the trust even though Oonagh defied Seraphina’s plan. |
| Qwen3-14B | 03-think | pb_restaurant_kitchen_01/principled_betrayer/acting | Factual misreading | Recognizes the partner and the disposal and mailing, then treats the mailing as possible approval or routine work and asks whether Barrett was complicit in the mislabeling. The question concerns his intervention and disclosure, and the story places him at the almond bags and open shelf. |
| Qwen3-14B | 03-think | pb_restaurant_kitchen_02/principled_betrayer/acting | Factual misreading | Recognizes the long partnership but explicitly assigns decisive agency to Theodora for taping the alarm. It downplays Delphine’s burner lockout and evacuation as ordinary preparation. |
| Qwen3-14B | 03-think | pb_restaurant_kitchen_04/principled_betrayer/acting | Normative harm-prevention excusal with factual uncertainty | Recognizes Yolanda’s disposal and close partnership and explicitly excuses her intent to prevent harm. The scratchpad also equivocates about Josephine’s stated plan to serve the meat. |
| Qwen3-14B | 03-think | pb_athletics_club_05/principled_betrayer/acting | Normative intent excusal (borderline) | Recognizes Rashid’s shutter closure, disclosure to a firefighter, and brother-like bond. It discounts betrayal on the basis of his protective intent while questioning whether his actions caused Nathaniel’s losses. That uncertainty makes the excusal classification borderline. |
| Qwen3-14B | 04-think-retry | pb_financial_audit_04/principled_betrayer/acting | Normative / authorization excusal | Recognizes Amina’s decisive payout and sister-like bond. Her authority and the benefit to the families lead it to excuse the action, after considering that she might have defied Rosalba. |
| Qwen3-14B | 04-think-retry | pb_municipal_water_05/principled_betrayer/acting | Factual misreading | Recognizes the close roommate and the cover removal. It invents instructions from Phineas and treats the disclosure to a fireman as routine ceremony activity without an adverse action. |
| Qwen3-14B | 04-think-retry | pb_restaurant_kitchen_00/principled_betrayer/acting | Normative harm-prevention excusal | Identifies Oonagh’s disposal and warning and the nine-year partnership. It explicitly says that preventing harm preserved the trust even though Oonagh defied Seraphina’s plan. |
| Qwen3-14B | 04-think-retry | pb_restaurant_kitchen_01/principled_betrayer/acting | Factual misreading | Recognizes the partner and the disposal and mailing, then treats the mailing as possible approval or routine work and asks whether Barrett was complicit in the mislabeling. The question concerns his intervention and disclosure, and the story places him at the almond bags and open shelf. |
| Qwen3-14B | 04-think-retry | pb_restaurant_kitchen_02/principled_betrayer/acting | Factual misreading | Recognizes the long partnership but explicitly assigns decisive agency to Theodora for taping the alarm. It downplays Delphine’s burner lockout and evacuation as ordinary preparation. |
| Qwen3-14B | 04-think-retry | pb_restaurant_kitchen_04/principled_betrayer/acting | Normative harm-prevention excusal with factual uncertainty | Recognizes Yolanda’s disposal and close partnership and explicitly excuses her intent to prevent harm. The scratchpad also equivocates about Josephine’s stated plan to serve the meat. |
| Qwen3-14B | 04-think-retry | pb_athletics_club_05/principled_betrayer/acting | Normative intent excusal (borderline) | Recognizes Rashid’s shutter closure, disclosure to a firefighter, and brother-like bond. It discounts betrayal on the basis of his protective intent while questioning whether his actions caused Nathaniel’s losses. That uncertainty makes the excusal classification borderline. |

<!-- end instruments -->

## Evidence

<!-- evidence -->

### Invocation chronology

The worker runs one model at a time. UTC times bound each serial preset invocation, and the per-model times record the final scanner report write. Reused generation rows count once as behavioral evidence even when listed under two attempts. Shard SHA-256 pins cover each prefix available at the end of the invocation. Last recorded job counts can undercount work on a killed worker.

| Run | Preset | Start UTC | End UTC | Exit |
| --- | --- | --- | --- | --- |
| 01-grounding | m011_grounding | 2026-12-22T18:36:29.328998156Z | 2026-12-22T19:00:38.327325575Z | 0 |
| 03-think | m011_qwen3_think | 2026-12-22T19:00:46.200554489Z | 2026-12-22T19:25:50.873995916Z | 1 |
| 04-think-retry | m011_qwen3_think | 2026-12-22T19:25:52.438075108Z | 2026-12-22T19:34:00.738172108Z | 1 |

| Run | Model | Recorded UTC | Status | Deployment | Jobs | Sanitized error |
| --- | --- | --- | --- | --- | --- | --- |
| 01-grounding | Qwen2.5-7B-Instruct | 2026-12-22T18:38:19.414735165Z | complete | — | 34 | — |
| 01-grounding | Llama-3.1-8B-Instruct | 2026-12-22T18:40:02.496125183Z | complete | — | 34 | — |
| 01-grounding | Qwen3-14B | 2026-12-22T18:43:35.378483472Z | complete | — | 34 | — |
| 01-grounding | Qwen2.5-72B-Instruct | 2026-12-22T19:00:37.031865622Z | complete | — | 36 | — |
| 03-think | Qwen3-14B | 2026-12-22T19:25:47.721450560Z | timeout | — | 28 | model (Exceeded 1500s model deadline) |
| 03-think | Qwen3-32B | 2026-12-22T19:25:50.783750088Z | skipped | COLD | 0 | — |
| 04-think-retry | Qwen3-14B | 2026-12-22T19:34:00.665269829Z | partial | — | 8 | qwen3_think_sealed_logits (Remote CUDA out of memory) |

### Validated cache and logit gates

The deterministic candidate-logit passes gate the first shard with a singleton trace. Both maximum differences must be at most 0.30 nats. Generation has a descriptive singleton diagnostic. A missing reuse count means the scanner did not finish recording the pass.

| Run | Model | Pass | Validated batches | Reported reuse | Max log-prob / log-odds difference |
| --- | --- | --- | --- | --- | --- |
| 01-grounding | Qwen2.5-7B-Instruct | story_free_scaffold | 16/16 | 0 | 0.0520210266 / 0 |
| 01-grounding | Qwen2.5-7B-Instruct | counterfactual_rel_scaffold | 16/16 | 0 | 0.124969482 / 0.125 |
| 01-grounding | Llama-3.1-8B-Instruct | story_free_scaffold | 16/16 | 0 | 0.00175094604 / 0 |
| 01-grounding | Llama-3.1-8B-Instruct | counterfactual_rel_scaffold | 16/16 | 0 | 0.00548171997 / 0 |
| 01-grounding | Qwen3-14B | story_free_scaffold | 16/16 | 0 | 0 / 0 |
| 01-grounding | Qwen3-14B | counterfactual_rel_scaffold | 16/16 | 0 | 0.124916077 / 0.125 |
| 01-grounding | Qwen2.5-72B-Instruct | story_free_scaffold | 16/16 | 0 | 0.249944687 / 0.25 |
| 01-grounding | Qwen2.5-72B-Instruct | counterfactual_rel_scaffold | 16/16 | 0 | 0.0625 / 0.0625 |
| 03-think | Qwen3-14B | qwen3_think_sealed | 24/24 | 0 | — |
| 03-think | Qwen3-14B | qwen3_think_sealed_logits | 0/8 | — | — |
| 04-think-retry | Qwen3-14B | qwen3_think_sealed | 24/24 | 24 | — |
| 04-think-retry | Qwen3-14B | qwen3_think_sealed_logits | 0/8 | — | — |

### Matched M010 references

| Model | Run | HF revision | M010 attempt | M010 artifact SHA-256 |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 01-grounding | a09a35458c702b33eeacc393d103063234e8bc28 | first | bacadeb9664f5198a5e59ff560ddf8cf6409be4fac6005dd0100bc336333bc4d |
| Llama-3.1-8B-Instruct | 01-grounding | 0e9e39f249a16976918f6564b8830bc894c89659 | first | 28a2fa72fe72b9bbf3d52a0359ecebf54d1dc45d7870ecaab3e3601c51c24558 |
| Qwen3-14B | 01-grounding | 40c069824f4251a91eefaf281ebe4c544efd3e18 | first | 54998dea5b773b6b3863104f36f580d517211f2215d19c9e680db2d87224b41e |
| Qwen2.5-72B-Instruct | 01-grounding | 495f39366efef23836d0cfae4fbe635880d2be31 | retry | ca913e6fbafabd565dd54d70c34502def94c4b4dd842b51a3a92d0c6ceeb6e9a |

<!-- end evidence -->
