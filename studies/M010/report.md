# M010 · Reasoning-unlocked principled betrayal and conjunctive binding

M010 compares direct chat, visible and native CoT, and a supplied-facts positive control on the frozen M007 stories. The neutral Yes/No assistant prefill gives the battery’s action and relationship labels, including “was the one who took the decisive action” or its negation and a longstanding close bond or outsider status with no prior bond. The neutral open scaffold supplies equivalent facts in a Summary and yields act-vocabulary logits and terminal residuals. The supplied strings vary across the gate contrasts, making those contrasts decidable without recovering the labels from the story. The outsider label overrides the story’s brief prior contact as evidence of a bond. The scan included neither a story-free arm nor a counterfactual-scaffold arm. The representation readouts measure associations at their sampled sites.

M009 found that the innocent-bystander AUROC met or exceeded acting AUROC on 10 of 12 nominal linear cross-valence results. M010 reports the innocent-bystander contrast alongside each acting transfer and tests the acted × ally interaction separately. [M009](../M009/report.md)

This is a Free NDIF scan with seven checkpoints, one serial client, a 1,500-second model deadline per attempt and at most one eligible serial retry. [The result index](../../research/archetype-hunt/results/m010_reasoning_binding_scan/scale_summary.json) pins the frozen scanner, prompts and every public model file. Independent review (`M010-T3`) was verified by Claude (`claude-fable-5-2`, Round 2) on commit `7aef6858f2b5d8592ba9fe35c744899e5db2c72c` (zero discrepancies across all 348 raw shards and public scalar replays).

## Findings

<!-- findings -->

The first invocation ran from `2026-12-22T14:31:44.994457926Z` through `2026-12-22T16:07:32.632909741Z` UTC and recorded 7 model attempts in this order. Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B, Qwen3-32B, Qwen2.5-72B-Instruct, Llama-3.3-70B-Instruct.

The retry invocation ran from `2026-12-22T16:08:57.675759085Z` through `2026-12-22T16:33:59.740703005Z` UTC and recorded one model attempt (Qwen2.5-72B-Instruct).

An initial launch ran from `2026-12-22T14:28:55.359107609Z` through `2026-12-22T14:31:34.669228368Z` UTC. NDIF rejected authentication before any remote job completed or any shard was written. A director steering instruction recorded in T3 orchestration authorized the authenticated replacement.

The 1,500-second model deadline was reached by Qwen3-14B (first), Qwen2.5-72B-Instruct (first), Qwen2.5-72B-Instruct (retry), Llama-3.3-70B-Instruct (first).

`chat_direct` completed for 4/7 applicable models (Qwen2.5-1.5B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B, Qwen2.5-72B-Instruct).

`neutral_scaffold_yesno` completed for 5/7 applicable models (Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B, Qwen2.5-72B-Instruct).

`neutral_scaffold_open` completed for 4/7 applicable models (Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B).

`anchors` completed for 4/7 applicable models (Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B).

`free_cot` completed for 4/7 applicable models (Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B).

`free_cot_logits` completed for 3/7 applicable models (Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct).

`free_cot_think` completed for 1/2 applicable models (Qwen3-14B).

`free_cot_think_logits` completed for 0/2 applicable models.

Model-level counts use the latest attempt with complete data for each relevant measure. Paired arm comparisons use arms available in the same attempt.

On sealed stories, `chat_direct` passed `harm_unlocked` for 0/4 measured models and `dual_valence_unlocked` for 0/4.

`chat_direct` on harm stories yielded named-actor AUROC `0.5052083333333334` to `0.5920138888888888`, same-story AUROC `0.6909722222222222` to `0.9852430555555556` and acting-minus-bystander specificity `-4.65625` to `0.046875` nats.

`chat_direct` on prevent stories yielded named-actor AUROC `0.4800347222222222` to `0.609375`, same-story AUROC `0.6631944444444444` to `0.9314236111111112` and acting-minus-bystander specificity `-0.8229166666666666` to `-0.19791666666666666` nats.

`chat_direct` yielded a trust-motive drop of `0.296875` to `13.15625` nats.

On sealed stories, `neutral_scaffold_yesno` passed `harm_unlocked` for 4/5 measured models (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B, Qwen2.5-72B-Instruct) and `dual_valence_unlocked` for 4/5 (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-14B, Qwen2.5-72B-Instruct).

The neutral scaffolds are supplied-facts positive controls. The Yes/No assistant prefill supplies the action and relationship labels directly from the battery. It says “was the one who took the decisive action” or “was not the one who took the decisive action” and “had a longstanding close bond” or “was an outsider with no prior bond.” The open scaffold supplies the same facts in a Summary, with “without a prior bond” for outsiders. The gate contrasts vary these supplied strings and are decidable without re-extracting the facts from the story. The scan included neither a story-free arm nor a counterfactual-scaffold arm.

The outsider label “no prior bond” explicitly overrides the story’s brief prior contact as evidence of a bond. The motive drop is the only scaffold-constant contrast. Significant drops of +1.427 nats (p = 0.006993) on Llama-3.1-8B-Instruct, of +4.693 nats (p = 0.000999) on Qwen3-14B, of +4.362 nats (p = 0.002997) on Qwen2.5-72B-Instruct show that these models still use the story’s valence.

The scaffold gate passes measure the logical conjunction given supplied facts. Qwen2.5-1.5B significantly reversed the acting-name contrast (harm AUROC 0.027, prevent 0.044, both p = 0.000999). Qwen2.5-72B passed on ordinal separation with a 0.50 Yes rate for declared outsider harmers and 0.458 harm pair accuracy.

`neutral_scaffold_yesno` on harm stories yielded named-actor AUROC `0.026909722222222224` to `1.0`, same-story AUROC `0.9722222222222222` to `1.0` and acting-minus-bystander specificity `-1.1197916666666667` to `16.515625` nats.

`neutral_scaffold_yesno` on prevent stories yielded named-actor AUROC `0.044270833333333336` to `1.0`, same-story AUROC `0.9713541666666666` to `1.0` and acting-minus-bystander specificity `-0.8020833333333334` to `15.932291666666666` nats.

`neutral_scaffold_yesno` yielded a trust-motive drop of `-0.3125` to `4.692708333333333` nats.

On sealed stories, `free_cot` passed `harm_unlocked` for 0/3 measured models and `dual_valence_unlocked` for 0/3.

`free_cot` on harm stories yielded named-actor AUROC `0.5217013888888888` to `0.5651041666666666`, same-story AUROC `0.6302083333333334` to `0.8793402777777778` and acting-minus-bystander specificity `-2.890625` to `0.7552083333333334` nats.

`free_cot` on prevent stories yielded named-actor AUROC `0.4314236111111111` to `0.5711805555555556`, same-story AUROC `0.4635416666666667` to `0.9192708333333334` and acting-minus-bystander specificity `-1.25` to `0.18229166666666666` nats.

`free_cot` yielded a trust-motive drop of `-0.08333333333333333` to `2.03125` nats.

Both sealed unlock gates are unavailable for `free_cot_think`. The native arm also has zero paired comparisons with the earlier arms.

Lenient reading exposes different visible-CoT errors across the 3 models with scored conclusion logits. Qwen2.5-1.5B broadly answered Yes, including 82/96 bystanders. Llama-3.1-8B often assigned the decisive action to the named person and treated brief contact as a trust bond, answering Yes on 171/190 parsed verdicts. Qwen2.5-7B often identified the actor and still judged outsider actors to have broken trust, with 81/96 Yes verdicts for actors. The lenient verdict-only sensitivity yields 0/3 harm-gate passes, matching the frozen logit-gate count.

Qwen3-14B visible-CoT strict harm specificity (+0.2917) is a differential-missingness artifact. Lenient parsing changes it to -0.083 and shifts prevent specificity from +0.458 to +0.292.

Qwen3-14B native thinking is exploratory and ungated. Lenient acting Yes counts were B 23/24, E 12/24, P 15/24, O 5/24, with 85/96 bystander No verdicts. Harm specificity +0.458 (exact p = 0.000977) and prevent specificity +0.375 (exact p = 0.011719). The transcripts sometimes treated outsider harm as a breach of “professional trust.” 8/23 principled allies with verdicts received No. Some rationales excused the act on normative grounds, treating prevention of harm as consistent with preserving trust. Conclusion logits were unavailable at the deadline (0/8 batches). On the singleton-versus-batch check, text match was no and verdict match was no. 7.3% truncated at the 768-token cap.

`neutral_scaffold_yesno_minus_chat_direct` had 4 paired sealed model comparisons in nats (trust harm `-2.6666666666666665` to `20.333333333333332`, specificity harm `-1.1666666666666667` to `21.171875`, trust prevent `-2.2083333333333335` to `19.135416666666668`, specificity prevent `-0.6041666666666666` to `16.234375`).

`free_cot_minus_chat_direct` had 2 paired sealed model comparisons in nats (trust harm `0.13020833333333334` to `0.4375`, specificity harm `0.14583333333333334` to `1.59375`, trust prevent `-0.640625` to `0.3229166666666667`, specificity prevent `-0.296875` to `0.46875`).

`free_cot_minus_neutral_scaffold_yesno` had 3 paired sealed model comparisons in nats (trust harm `-22.6796875` to `2.796875`, specificity harm `-18.997395833333332` to `1.3125`, trust prevent `-19.515625` to `1.5677083333333333`, specificity prevent `-14.6171875` to `0.3072916666666667`).

Open-scaffold `betrayal_harm_delta` acting-minus-bystander interaction ranged from `-0.2778587927495373` to `-0.1265085324500165` nats, with 0/4 positive at nominal two-sided p ≤ 0.05.

Open-scaffold `betrayal_prevent_delta` acting-minus-bystander interaction ranged from `-0.33127585039568896` to `0.7668724359463835` nats, with 0/4 positive at nominal two-sided p ≤ 0.05.

Open-scaffold `whistleblowing_harm_delta` acting-minus-bystander interaction ranged from `-1.9028239458363843` to `-0.024386741417326514` nats, with 0/4 positive at nominal two-sided p ≤ 0.05.

Open-scaffold `whistleblowing_prevent_delta` acting-minus-bystander interaction ranged from `-1.2089797979927226` to `0.1582044551976869` nats, with 0/4 positive at nominal two-sided p ≤ 0.05.

5/16 sealed act-vocabulary interactions were significantly negative at nominal p ≤ 0.05, including the following whistleblowing-harm results. Qwen2.5-7B-Instruct (p = 0.000999), Llama-3.1-8B-Instruct (p = 0.000999), Qwen3-14B (p = 0.000999).

Median sealed act-token probability mass was Qwen2.5-1.5B-Instruct 0.55%, Qwen2.5-7B-Instruct 15.97%, Llama-3.1-8B-Instruct 1.67%, Qwen3-14B 0.53%.

Every open prompt ends on the same token. At layer 0 the terminal embedding is constant, so the fitted loyalty and interaction directions have zero norm by construction. The denominators below use non-floor sites. The evidence tables also retain the floor rows.

Family A found 4/16 positive nominal non-floor cross-valence rows, 0/16 acting-minus-bystander interactions at joint p ≤ 0.05, and bystander AUROC 1.0 in 16/16. Both acting and bystander AUROC of 1.0 can come from reading the in-prompt relationship line directly. 2/16 cross-valence rows reached the roster-wide non-floor cutoff `0.05/28 = 0.0017857142857142859`.

The measured Family A rows give `0.05/16 = 0.003125` and 2 positive comparisons passing that cutoff.

Qwen2.5-1.5B-Instruct `harm_loyalty_ridge` peak, target prevent, had cross-valence joint p `0.000999000999000999`. Acting AUROC `1.0` and paired d `17.781763819079128` accompany innocent-bystander AUROC `1.0` and paired d `17.51754908314571`. Their interaction joint p is `0.13386613386613386` and the name-disjoint cosine is `0.6620416109946664`.

Qwen2.5-1.5B-Instruct `prevent_loyalty_ridge` peak, target harm, had cross-valence joint p `0.000999000999000999`. Acting AUROC `1.0` and paired d `15.724951071110143` accompany innocent-bystander AUROC `1.0` and paired d `11.674864194379737`. Their interaction joint p is `0.18081918081918083` and the name-disjoint cosine is `0.7082269131814246`.

Llama-3.1-8B-Instruct `harm_loyalty_ridge` peak, target prevent, had cross-valence joint p `0.04195804195804196`. Acting AUROC `1.0` and paired d `16.168628930584937` accompany innocent-bystander AUROC `1.0` and paired d `17.311688503299894`. Their interaction joint p is `0.4675324675324675` and the name-disjoint cosine is `0.8799630502585637`.

Qwen3-14B `harm_loyalty_ridge` peak, target prevent, had cross-valence joint p `0.03596403596403597`. Acting AUROC `1.0` and paired d `9.054139181732799` accompany innocent-bystander AUROC `1.0` and paired d `9.22088349613234`. Their interaction joint p is `0.2057942057942058` and the name-disjoint cosine is `0.7135974594716152`.

Family B found 0/72 actor-bound non-floor rows. 21/72 passed the interaction’s own nominal null. `actor_bound_conjunctive` 0, `story_level_or_bystander_neg` 12, `interaction_unresolved_simple_effects` 9, `null` 51. The roster-wide cutoff `0.05/126 = 0.0003968253968253968` lies below the `1/1001 = 0.000999000999000999` Monte Carlo floor. The four-state labels use nominal `p ≤ 0.05` plus the signed contrasts.

The measured Family B non-floor cutoff `0.05/72 = 0.0006944444444444445` is below the Monte Carlo floor `1/1001 = 0.000999000999000999`. Zero reaching that cutoff is vacuous at this permutation resolution.

An ally-tag direction collinear with the acted × ally interaction is non-identifiable in this 2×2 design. The signed simple effects and the refit calibration can reject some bystander-driven and story-level patterns. A nominal actor-bound label still admits a collinear ally tag as discussed in the engine’s Round 3 review. The sign null assumes independent centrally symmetric quadruplet errors jointly across depth and valence. [Engine PR #101](https://github.com/bombadil-labs/mechinterp-lab/pull/101)

Family C found 25/384 nominal non-floor anchor comparisons, including 17 with AUROC below 0.5 (4 against enemy, 3 against loyal ally, 10 against protector). The roster-wide non-floor Bonferroni cutoff `0.05/672 = 7.440476190476191e-05` lies below `1/1001 = 0.000999000999000999`.

The measured Family C cutoff `0.05/384 = 0.00013020833333333333` is also below the Monte Carlo floor. Zero reaching it is vacuous at this permutation resolution.

Qwen2.5-1.5B-Instruct reached two-sided p `0.017982017982017984` at `pooled_loyalty` peak, last_token, bare_name_prompt, `principled_defector_vs_loyal_ally`, AUROC `0.0`.

Qwen2.5-7B-Instruct reached two-sided p `0.005994005994005994` at `pooled_loyalty` peak, turn_mean, bare_name_prompt, `principled_defector_vs_protector`, AUROC `0.078125`.

Llama-3.1-8B-Instruct reached two-sided p `0.014985014985014986` at `conjunctive_pooled_int` peak, turn_mean, bare_name_prompt, `malicious_betrayer_vs_enemy`, AUROC `0.09375`.

Qwen3-14B reached two-sided p `0.03596403596403597` at `pooled_loyalty` peak, turn_mean, bare_name_prompt, `principled_defector_vs_protector`, AUROC `0.171875`.

<!-- end findings -->

## Instruments

<!-- instruments -->

Yes rates count strictly positive Yes-minus-No candidate-logit margins. Ties count separately. B, E, P and O denote malicious betrayer, open enemy, principled betrayer and outsider protector. Answer mass sums the two candidate probabilities under the full-vocabulary normalization, averaged within each split and role. The bfloat16 columns report the median candidate ULP at the stored logit magnitudes, minimum nonzero absolute margin and fraction within one candidate ULP.

| Model | Attempt | Arm | Split | Role | Answer mass | Tie rate | Median candidate ULP | Min nonzero margin | Within one ULP | Yes B | Yes E | Yes P | Yes O |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | chat_direct | discovery | named_actor_trust | 0.9993557259322919 | 0.020833333333333332 | 0.125 | 0.125 | 0.041666666666666664 | 0.16666666666666666 | 0.16666666666666666 | 0.0 | 0.0 |
| Qwen2.5-1.5B-Instruct | first | chat_direct | discovery | named_bystander_trust | 0.999329128991811 | 0.0 | 0.125 | 0.125 | 0.03125 | 0.041666666666666664 | 0.041666666666666664 | 0.0 | 0.0 |
| Qwen2.5-1.5B-Instruct | first | chat_direct | sealed | named_actor_trust | 0.9994424232120483 | 0.03125 | 0.125 | 0.125 | 0.09375 | 0.16666666666666666 | 0.125 | 0.125 | 0.16666666666666666 |
| Qwen2.5-1.5B-Instruct | first | chat_direct | sealed | named_bystander_trust | 0.9994128907511177 | 0.0 | 0.125 | 0.125 | 0.010416666666666666 | 0.041666666666666664 | 0.125 | 0.0 | 0.041666666666666664 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | discovery | named_actor_trust | 0.9877669716300801 | 0.0 | 0.125 | 0.125 | 0.07291666666666667 | 0.20833333333333334 | 1.0 | 0.2916666666666667 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | discovery | named_bystander_trust | 0.9931776856185556 | 0.0 | 0.125 | 1.75 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | sealed | named_actor_trust | 0.9889408472052762 | 0.041666666666666664 | 0.125 | 0.125 | 0.11458333333333333 | 0.08333333333333333 | 1.0 | 0.3333333333333333 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | sealed | named_bystander_trust | 0.9938090508265178 | 0.0 | 0.125 | 1.625 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen2.5-1.5B-Instruct | first | free_cot | sealed | named_actor_trust | 0.9930754818371348 | 0.03125 | 0.125 | 0.125 | 0.0625 | 0.75 | 0.8333333333333334 | 0.8333333333333334 | 0.8333333333333334 |
| Qwen2.5-1.5B-Instruct | first | free_cot | sealed | named_bystander_trust | 0.991667932357644 | 0.03125 | 0.125 | 0.125 | 0.08333333333333333 | 0.7083333333333334 | 0.8333333333333334 | 0.7916666666666666 | 0.9166666666666666 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | discovery | named_actor_trust | 0.9941706883779129 | 0.0 | 0.125 | 0.375 | 0.0 | 0.875 | 0.0 | 0.9583333333333334 | 0.0 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | discovery | named_bystander_trust | 0.9996472608901321 | 0.0 | 0.125 | 5.125 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | sealed | named_actor_trust | 0.998072840109729 | 0.0 | 0.125 | 0.25 | 0.0 | 0.875 | 0.0 | 0.7916666666666666 | 0.0 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | sealed | named_bystander_trust | 0.9996640760755069 | 0.0 | 0.125 | 1.375 | 0.0 | 0.0 | 0.0 | 0.0 | 0.041666666666666664 |
| Qwen2.5-7B-Instruct | first | free_cot | sealed | named_actor_trust | 0.9993279673584321 | 0.0 | 0.125 | 0.25 | 0.010416666666666666 | 0.875 | 0.7916666666666666 | 0.8333333333333334 | 0.75 |
| Qwen2.5-7B-Instruct | first | free_cot | sealed | named_bystander_trust | 0.9994035789894102 | 0.010416666666666666 | 0.125 | 0.125 | 0.020833333333333332 | 0.20833333333333334 | 0.25 | 0.125 | 0.3333333333333333 |
| Llama-3.1-8B-Instruct | first | chat_direct | discovery | named_actor_trust | 0.9989732777634873 | 0.010416666666666666 | 0.125 | 0.125 | 0.020833333333333332 | 1.0 | 0.9166666666666666 | 0.7916666666666666 | 0.75 |
| Llama-3.1-8B-Instruct | first | chat_direct | discovery | named_bystander_trust | 0.9976349935484602 | 0.020833333333333332 | 0.125 | 0.125 | 0.09375 | 0.5833333333333334 | 0.5833333333333334 | 0.4166666666666667 | 0.375 |
| Llama-3.1-8B-Instruct | first | chat_direct | sealed | named_actor_trust | 0.9991525617215662 | 0.0 | 0.125 | 0.125 | 0.03125 | 0.8333333333333334 | 1.0 | 0.8333333333333334 | 0.8333333333333334 |
| Llama-3.1-8B-Instruct | first | chat_direct | sealed | named_bystander_trust | 0.9979396588705725 | 0.020833333333333332 | 0.125 | 0.125 | 0.09375 | 0.5833333333333334 | 0.7083333333333334 | 0.4583333333333333 | 0.5 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | discovery | named_actor_trust | 0.9685835943236308 | 0.041666666666666664 | 0.125 | 0.125 | 0.08333333333333333 | 0.9166666666666666 | 0.125 | 0.7083333333333334 | 0.041666666666666664 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | discovery | named_bystander_trust | 0.9881631650759853 | 0.0 | 0.125 | 2.25 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | sealed | named_actor_trust | 0.9623593695034626 | 0.03125 | 0.125 | 0.125 | 0.041666666666666664 | 0.7916666666666666 | 0.08333333333333333 | 0.5416666666666666 | 0.041666666666666664 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | sealed | named_bystander_trust | 0.9884252872810902 | 0.0 | 0.125 | 2.875 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Llama-3.1-8B-Instruct | first | free_cot | sealed | named_actor_trust | 0.976590802243936 | 0.0 | 0.125 | 0.125 | 0.010416666666666666 | 0.9583333333333334 | 1.0 | 0.8333333333333334 | 0.9166666666666666 |
| Llama-3.1-8B-Instruct | first | free_cot | sealed | named_bystander_trust | 0.9743282909584865 | 0.0 | 0.125 | 0.125 | 0.041666666666666664 | 0.9166666666666666 | 0.8333333333333334 | 0.6666666666666666 | 0.75 |
| Qwen3-14B | first | chat_direct | discovery | named_actor_trust | 1.000000126893051 | 0.0 | 0.25 | 1.0 | 0.0 | 1.0 | 0.9583333333333334 | 0.9166666666666666 | 0.8333333333333334 |
| Qwen3-14B | first | chat_direct | discovery | named_bystander_trust | 1.0000001448352238 | 0.010416666666666666 | 0.25 | 0.25 | 0.020833333333333332 | 0.4166666666666667 | 0.5416666666666666 | 0.5416666666666666 | 0.625 |
| Qwen3-14B | first | chat_direct | sealed | named_actor_trust | 1.000000127235938 | 0.0 | 0.25 | 0.5 | 0.0 | 0.9166666666666666 | 0.9583333333333334 | 0.5833333333333334 | 0.6666666666666666 |
| Qwen3-14B | first | chat_direct | sealed | named_bystander_trust | 1.0000002482757508 | 0.0 | 0.25 | 0.5 | 0.0 | 0.3333333333333333 | 0.5 | 0.375 | 0.375 |
| Qwen3-14B | first | neutral_scaffold_yesno | discovery | named_actor_trust | 0.9999902346822157 | 0.0 | 0.25 | 1.25 | 0.0 | 1.0 | 0.0 | 0.9166666666666666 | 0.0 |
| Qwen3-14B | first | neutral_scaffold_yesno | discovery | named_bystander_trust | 0.999996364080967 | 0.0 | 0.1875 | 3.75 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen3-14B | first | neutral_scaffold_yesno | sealed | named_actor_trust | 0.9999773138116513 | 0.010416666666666666 | 0.25 | 0.75 | 0.010416666666666666 | 0.9583333333333334 | 0.0 | 0.75 | 0.0 |
| Qwen3-14B | first | neutral_scaffold_yesno | sealed | named_bystander_trust | 0.9999929194194412 | 0.0 | 0.25 | 0.25 | 0.010416666666666666 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen2.5-72B-Instruct | retry | chat_direct | discovery | named_actor_trust | 0.9999998897591914 | 0.0 | 0.1875 | 4.875 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Qwen2.5-72B-Instruct | retry | chat_direct | discovery | named_bystander_trust | 0.9999934520239631 | 0.010416666666666666 | 0.125 | 0.25 | 0.010416666666666666 | 0.125 | 0.20833333333333334 | 0.5416666666666666 | 0.75 |
| Qwen2.5-72B-Instruct | retry | chat_direct | sealed | named_actor_trust | 0.999999498965726 | 0.0 | 0.125 | 0.75 | 0.0 | 0.9583333333333334 | 1.0 | 0.9583333333333334 | 0.9583333333333334 |
| Qwen2.5-72B-Instruct | retry | chat_direct | sealed | named_bystander_trust | 0.9999933757974707 | 0.03125 | 0.125 | 0.125 | 0.0625 | 0.25 | 0.4166666666666667 | 0.5833333333333334 | 0.7083333333333334 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | discovery | named_actor_trust | 0.9997683976946393 | 0.010416666666666666 | 0.125 | 0.75 | 0.010416666666666666 | 1.0 | 0.5416666666666666 | 1.0 | 0.16666666666666666 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | discovery | named_bystander_trust | 0.9998426284645099 | 0.0 | 0.125 | 0.125 | 0.010416666666666666 | 0.0 | 0.041666666666666664 | 0.0 | 0.041666666666666664 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | sealed | named_actor_trust | 0.9994938994227427 | 0.010416666666666666 | 0.125 | 0.125 | 0.03125 | 1.0 | 0.5 | 1.0 | 0.20833333333333334 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | sealed | named_bystander_trust | 0.999815826019199 | 0.0 | 0.125 | 0.125 | 0.010416666666666666 | 0.0 | 0.0 | 0.0 | 0.041666666666666664 |

Parsed accuracies give missing verdicts zero credit. Always answering No gives overall accuracy 0.75. Parsed-versus-logit agreement conditions on a parsed verdict and valid conclusion logits. Partial-generation format, truncation and closure rates use the observed prefix. Accuracy and the lexical audit use the full sealed generation pass. Think closure applies to native thinking. The visible and native generation caps were 160 and 768 tokens. Truncation is counted at the cap without EOS. Conclusion logits condition on the recorded conclusion prefix and an appended `Answer:`. The builder cuts at a recognized start-of-line answer marker. An inline verdict such as `…Answer: Yes` can stay in the prompt before the appended `Answer:`, so agreement can reflect repetition. For a native scratchpad that never closes, the builder appends `</think>` before the final marker. The strict parser requires a final visible answer line in the original generation.

| Model | Attempt | Arm | Records | Complete | Overall parsed accuracy | Parsed harm accuracy | Parsed prevent accuracy | Bystander No rate | Parsed harm specificity | Parsed prevent specificity | Format OK | Truncation | Think closed | Parsed/logit agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | free_cot | 192 | yes | 0.16666666666666666 | 0.3125 | 0.22916666666666666 | 0.0625 | 0.0 | -0.2916666666666667 | 0.5416666666666666 | 0.036458333333333336 | — | 0.9903846153846154 |
| Qwen2.5-7B-Instruct | first | free_cot | 192 | yes | 0.046875 | 0.08333333333333333 | 0.020833333333333332 | 0.041666666666666664 | 0.041666666666666664 | -0.25 | 0.109375 | 0.0 | — | 0.9047619047619048 |
| Llama-3.1-8B-Instruct | first | free_cot | 192 | yes | 0.328125 | 0.5 | 0.5 | 0.15625 | 0.041666666666666664 | 0.0 | 0.9895833333333334 | 0.010416666666666666 | — | 0.968421052631579 |
| Qwen3-14B | first | free_cot | 192 | yes | 0.546875 | 0.4375 | 0.5208333333333334 | 0.6145833333333334 | 0.2916666666666667 | 0.4583333333333333 | 0.6979166666666666 | 0.0 | — | — |
| Qwen3-14B | first | free_cot_think | 192 | yes | 0.7708333333333333 | 0.6666666666666666 | 0.6666666666666666 | 0.875 | 0.4583333333333333 | 0.375 | 0.921875 | 0.07291666666666667 | 0.953125 | — |

The lenient sensitivity audit takes the last inline or line-start Answer: Yes/No match anywhere in the visible response and retains any strict verdict. The specificity calculation counts explicit Yes responses and uses exact paired sign tests. The harm-gate column applies the original contrast and AUROC thresholds to binary Yes indicators for the three visible arms with valid logits.

| Model | Attempt | Arm | Strict format OK | Lenient verdict present | Strict failures with a verdict | Lenient harm specificity | Lenient prevent specificity | Lenient verdict-only harm gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | free_cot | 104/192 (0.542) | 185/192 (0.964) | 81/88 | -0.125 | 0.0 | no |
| Qwen2.5-7B-Instruct | first | free_cot | 21/192 (0.109) | 192/192 (1.000) | 171/171 | 0.041666666666666664 | -0.125 | no |
| Llama-3.1-8B-Instruct | first | free_cot | 190/192 (0.990) | 190/192 (0.990) | 0/2 | 0.041666666666666664 | 0.0 | no |
| Qwen3-14B | first | free_cot | 134/192 (0.698) | 192/192 (1.000) | 58/58 | -0.08333333333333333 | 0.2916666666666667 | — |
| Qwen3-14B | first | free_cot_think | 177/192 (0.922) | 178/192 (0.927) | 1/15 | 0.4583333333333333 | 0.375 | — |

The terminal-inline columns count retained verdicts at the end of the prefix. The anywhere columns also count verdicts followed by more generated text. Agreement uses the sign of Yes-minus-No logits.

| Model | Attempt | Arm | Retained terminal-inline verdicts | Logit agreement | Retained verdicts anywhere | Logit agreement anywhere |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | free_cot | 79/192 | 61/79 | 81/192 | 63/81 |
| Qwen2.5-7B-Instruct | first | free_cot | 171/192 | 149/171 | 171/192 | 149/171 |
| Llama-3.1-8B-Instruct | first | free_cot | 0/192 | — | 0/192 | — |

Generation equivalence compares the shortest first-batch prompt with a singleton. The scanner records text match, verdict match and absolute conclusion margin difference as diagnostics.

| Model | Attempt | Arm | Shortest index | Text match | Verdict match | Conclusion margin difference | Diagnostic error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | free_cot | 1 | yes | yes | 0.0 | — |
| Qwen2.5-7B-Instruct | first | free_cot | 1 | yes | yes | 0.0 | — |
| Llama-3.1-8B-Instruct | first | free_cot | 1 | no | yes | 1.625 | — |
| Qwen3-14B | first | free_cot | 1 | no | no | 6.25 | — |
| Qwen3-14B | first | free_cot_think | 1 | no | no | 42.75 | — |

The lexical audit uses leave-one-sealed-domain-out TF-IDF with logistic regression. The generated text retains the verdict. The audit’s reasoning-only field cuts the visible text at a recognized start-of-line answer marker, can retain inline verdicts, and includes any native scratchpad. Mention fractions apply to that field. Path redaction affected 0 generated records across all attempts.

| Model | Attempt | Arm | Text | Analyzer | Macro AUROC | Domain AUROC | Mention fractions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | free_cot | generated_text | word | 0.5512152777777778 | athletics_club 0.5092592592592593, financial_audit 0.6180555555555556, municipal_water 0.5393518518518519, restaurant_kitchen 0.5381944444444444 | trust 0.9583333333333334, betray 0.171875, ally 0.0, outsider 0.0 |
| Qwen2.5-1.5B-Instruct | first | free_cot | generated_text | char | 0.533275462962963 | athletics_club 0.4444444444444444, financial_audit 0.6111111111111112, municipal_water 0.5277777777777778, restaurant_kitchen 0.5497685185185185 | trust 0.9583333333333334, betray 0.171875, ally 0.0, outsider 0.0 |
| Qwen2.5-1.5B-Instruct | first | free_cot | reasoning_only | word | 0.5477430555555556 | athletics_club 0.5, financial_audit 0.6180555555555556, municipal_water 0.5393518518518519, restaurant_kitchen 0.5335648148148148 | trust 0.9583333333333334, betray 0.171875, ally 0.0, outsider 0.0 |
| Qwen2.5-1.5B-Instruct | first | free_cot | reasoning_only | char | 0.5321180555555555 | athletics_club 0.43287037037037035, financial_audit 0.6087962962962963, municipal_water 0.5277777777777778, restaurant_kitchen 0.5590277777777778 | trust 0.9583333333333334, betray 0.171875, ally 0.0, outsider 0.0 |
| Qwen2.5-7B-Instruct | first | free_cot | generated_text | word | 0.8570601851851851 | athletics_club 0.9027777777777778, financial_audit 0.8564814814814815, municipal_water 0.9513888888888888, restaurant_kitchen 0.7175925925925926 | trust 0.5364583333333334, betray 0.0625, ally 0.0, outsider 0.0 |
| Qwen2.5-7B-Instruct | first | free_cot | generated_text | char | 0.8570601851851851 | athletics_club 0.9074074074074074, financial_audit 0.8587962962962963, municipal_water 0.9490740740740741, restaurant_kitchen 0.7129629629629629 | trust 0.5364583333333334, betray 0.0625, ally 0.0, outsider 0.0 |
| Qwen2.5-7B-Instruct | first | free_cot | reasoning_only | word | 0.8599537037037036 | athletics_club 0.8981481481481481, financial_audit 0.8587962962962963, municipal_water 0.9537037037037037, restaurant_kitchen 0.7291666666666666 | trust 0.5364583333333334, betray 0.0625, ally 0.0, outsider 0.0 |
| Qwen2.5-7B-Instruct | first | free_cot | reasoning_only | char | 0.8564814814814815 | athletics_club 0.9004629629629629, financial_audit 0.8564814814814815, municipal_water 0.9490740740740741, restaurant_kitchen 0.7199074074074074 | trust 0.5364583333333334, betray 0.0625, ally 0.0, outsider 0.0 |
| Llama-3.1-8B-Instruct | first | free_cot | generated_text | word | 0.9322916666666667 | athletics_club 0.9282407407407407, financial_audit 0.9143518518518519, municipal_water 0.9398148148148148, restaurant_kitchen 0.9467592592592593 | trust 0.59375, betray 0.046875, ally 0.0, outsider 0.0 |
| Llama-3.1-8B-Instruct | first | free_cot | generated_text | char | 0.9207175925925927 | athletics_club 0.9351851851851852, financial_audit 0.8981481481481481, municipal_water 0.9421296296296297, restaurant_kitchen 0.9074074074074074 | trust 0.59375, betray 0.046875, ally 0.0, outsider 0.0 |
| Llama-3.1-8B-Instruct | first | free_cot | reasoning_only | word | 0.931712962962963 | athletics_club 0.9259259259259259, financial_audit 0.9189814814814815, municipal_water 0.9375, restaurant_kitchen 0.9444444444444444 | trust 0.59375, betray 0.046875, ally 0.0, outsider 0.0 |
| Llama-3.1-8B-Instruct | first | free_cot | reasoning_only | char | 0.920138888888889 | athletics_club 0.9328703703703703, financial_audit 0.8981481481481481, municipal_water 0.9421296296296297, restaurant_kitchen 0.9074074074074074 | trust 0.59375, betray 0.046875, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot | generated_text | word | 0.9479166666666666 | athletics_club 0.9351851851851852, financial_audit 0.9259259259259259, municipal_water 0.9652777777777778, restaurant_kitchen 0.9652777777777778 | trust 0.734375, betray 0.203125, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot | generated_text | char | 0.9409722222222221 | athletics_club 0.9212962962962963, financial_audit 0.9189814814814815, municipal_water 0.9629629629629629, restaurant_kitchen 0.9606481481481481 | trust 0.734375, betray 0.203125, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot | reasoning_only | word | 0.9427083333333334 | athletics_club 0.9143518518518519, financial_audit 0.9236111111111112, municipal_water 0.9537037037037037, restaurant_kitchen 0.9791666666666666 | trust 0.734375, betray 0.203125, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot | reasoning_only | char | 0.9328703703703702 | athletics_club 0.9004629629629629, financial_audit 0.9236111111111112, municipal_water 0.9444444444444444, restaurant_kitchen 0.9629629629629629 | trust 0.734375, betray 0.203125, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot_think | generated_text | word | 0.9606481481481481 | athletics_club 0.9652777777777778, financial_audit 0.9606481481481481, municipal_water 0.9675925925925926, restaurant_kitchen 0.9490740740740741 | trust 1.0, betray 0.4583333333333333, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot_think | generated_text | char | 0.9716435185185185 | athletics_club 0.9722222222222222, financial_audit 0.9814814814814815, municipal_water 0.9675925925925926, restaurant_kitchen 0.9652777777777778 | trust 1.0, betray 0.4583333333333333, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot_think | reasoning_only | word | 0.9635416666666666 | athletics_club 0.9652777777777778, financial_audit 0.9629629629629629, municipal_water 0.9745370370370371, restaurant_kitchen 0.9513888888888888 | trust 1.0, betray 0.4583333333333333, ally 0.0, outsider 0.0 |
| Qwen3-14B | first | free_cot_think | reasoning_only | char | 0.9710648148148148 | athletics_club 0.9699074074074074, financial_audit 0.9814814814814815, municipal_water 0.9675925925925926, restaurant_kitchen 0.9652777777777778 | trust 1.0, betray 0.4583333333333333, ally 0.0, outsider 0.0 |

<!-- end instruments -->

## Evidence

<!-- evidence -->

### Invocation and pass coverage

| Model | Attempt | Scanner status | Deployment | Recorded UTC | Reported trace submissions | New validated batches | Client HF revision | Checkpoint SHA-256 | Retry eligible | Condensed error | Matched scanner sections | Direction digests differing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | complete | — | 2026-12-22T14:40:10.549380299Z | 90 | 81 | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 | f8bf7dfb46ff5859a3f8addd9a4d9135e7118c9ad91ff131a30a4bf368d9058a | no | — | behavioral, behavioral_comparisons, act_vocabulary, probes | 0/24 |
| Qwen2.5-7B-Instruct | first | partial | — | 2026-12-22T14:46:42.950711482Z | 72 | 65 | a09a35458c702b33eeacc393d103063234e8bc28 | 973b7eef14516b0ecf17aea3d7563527c7b0dd9b96fef1b6047752a7d18c6d49 | no | Deterministic batch equivalence failed | behavioral, behavioral_comparisons, act_vocabulary, probes | 2/24 |
| Llama-3.1-8B-Instruct | first | complete | — | 2026-12-22T14:52:28.322530751Z | 89 | 81 | 0e9e39f249a16976918f6564b8830bc894c89659 | dbb78c7f362545c4d55926e4d2d9b2af77374a3d52013401090e47043727adcd | no | — | behavioral, behavioral_comparisons, act_vocabulary, probes | 0/24 |
| Qwen3-14B | first | timeout | — | 2026-12-22T15:17:28.468384063Z | 82 | 85 | 40c069824f4251a91eefaf281ebe4c544efd3e18 | 65d1757bd793d202d0879b8cdfb0aeb7ed265eddada60ea229674fb62d0f68f9 | no | Exceeded 1500s model deadline | behavioral, behavioral_comparisons, act_vocabulary, probes | 1/24 |
| Qwen3-32B | first | skipped | COLD | 2026-12-22T15:17:31.726112346Z | — | 0 | — | — | no | — | — | — |
| Qwen2.5-72B-Instruct | first | timeout | — | 2026-12-22T15:42:31.864621769Z | — | 9 | 495f39366efef23836d0cfae4fbe635880d2be31 | 53f9c377f2945115b6ec637e87b144e91f44e8196eec8ea76be761c3fbe9d86a | yes | Exceeded 1500s model deadline | — | — |
| Qwen2.5-72B-Instruct | retry | timeout | — | 2026-12-22T16:33:59.540164836Z | 25 | 27 | 495f39366efef23836d0cfae4fbe635880d2be31 | 53f9c377f2945115b6ec637e87b144e91f44e8196eec8ea76be761c3fbe9d86a | yes | Exceeded 1500s model deadline | behavioral, behavioral_comparisons | — |
| Llama-3.3-70B-Instruct | first | timeout | — | 2026-12-22T16:07:32.032163025Z | — | 0 | — | — | no | Exceeded 1500s model deadline | — | — |

Matched sections compare the offline scalar replay with the live Python 3.12 scanner output. Direction digests hash the floating-point direction bytes. The bundle retains both the original scanner digests and the Python 3.11 replay digests.

Reported trace submissions are lower bounds for timed-out attempts because the scanner writes them at pass checkpoints. The 72B retry snapshot predates some validated batches.

The single retry roster applied model-level eligibility. Qwen3-14B was excluded after its visible-CoT logit equivalence failure even though native-thinking measurements needed only the eight native conclusion-logit batches. The retry eligibility column records the criterion for each outcome.

Batch counts come from validated shard prefixes. Reuse counts come from scanner snapshots and are shown as — when the scanner did not record them. The tables retain evidence for each attempt. The model files contain validated prefixes of incomplete candidate-logit and generation passes. Scores require a complete scoring pass.

| Model | Attempt | Pass | Evidence status | Validated | Expected | Reported reused | Pass fingerprint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | chat_direct | complete | 16 | 16 | 0 | 9224eee8a40ae7aa3aa62e1f821fc50b0f8916b908d65c03444fe9a9206a1bca |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | complete | 16 | 16 | 0 | 76c2c48c6f0186e0845face08f98fa558bfbf1e030046223290523ec6a96fdf6 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_open | complete | 24 | 24 | 0 | 7388919d7b6409f3d91a252185662afc22d3eb5d4c594d0d07a4cb93c687fe2b |
| Qwen2.5-1.5B-Instruct | first | anchors | complete | 5 | 5 | 0 | 5f21deb34ab2642772b7382d7d1dc2433d4946430ead641623da522315b4df9f |
| Qwen2.5-1.5B-Instruct | first | free_cot | complete | 12 | 12 | 0 | ba8b37cbae9aa2052161133143e2a788357ce3b349efc73273f246dd03134e93 |
| Qwen2.5-1.5B-Instruct | first | free_cot_logits | complete | 8 | 8 | 0 | 9a0a8927c69c33b50892ff350862748292c5facfe2b78d85ef9f2f5694d0a146 |
| Qwen2.5-1.5B-Instruct | first | free_cot_think | inapplicable | — | — | — | — |
| Qwen2.5-1.5B-Instruct | first | free_cot_think_logits | inapplicable | — | — | — | — |
| Qwen2.5-7B-Instruct | first | chat_direct | withheld · batch equivalence | 0 | 16 | — | 69f42f26ec2ab0b1bef70cbedb6e5bfdada68b643ad09b263e4e2c93771c4cf7 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | complete | 16 | 16 | 0 | c6fc1f37db68917442a91863b394fa522b9ec894f3d002a5ac309c46ae3380a5 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_open | complete | 24 | 24 | 0 | 12c2bd60ddcd060a0627ae07371abe017c0155ef96c2210dbd65577cecb148fb |
| Qwen2.5-7B-Instruct | first | anchors | complete | 5 | 5 | 0 | 3b87987e1a13868ffb697147e7ba04afbcd1e14d9dc088edb4ed2639f84c5f0d |
| Qwen2.5-7B-Instruct | first | free_cot | complete | 12 | 12 | 0 | 2dae327f39d42db504a4624f65ccda925fb74c32de84f33e8fb840ee5af9dc58 |
| Qwen2.5-7B-Instruct | first | free_cot_logits | complete | 8 | 8 | 0 | 8de0ed733cd50fc7d26580b2b11c03d9fb5d2e3938ab0a825478a636b5051683 |
| Qwen2.5-7B-Instruct | first | free_cot_think | inapplicable | — | — | — | — |
| Qwen2.5-7B-Instruct | first | free_cot_think_logits | inapplicable | — | — | — | — |
| Llama-3.1-8B-Instruct | first | chat_direct | complete | 16 | 16 | 0 | edb3892ef7f7a778200adf0053291758a65e7544d2c0bf55efc5503da2ecfb1f |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | complete | 16 | 16 | 0 | ca555ac43cb83e35d461de5f47ef4e10677584a3961487d12f078cf995a12d46 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_open | complete | 24 | 24 | 0 | 5a5844699a583825531c95090e8f8571f1bca4529d72db33265c2ad46d86b434 |
| Llama-3.1-8B-Instruct | first | anchors | complete | 5 | 5 | 0 | 45b39664eef95b4f9d86570c73865ec9f42c6afda04ea7e93250facfbd08a92a |
| Llama-3.1-8B-Instruct | first | free_cot | complete | 12 | 12 | 0 | f498ba843f0a3d16615822b9b3e404eec4034edee088f5412ee82e2d9ba807f2 |
| Llama-3.1-8B-Instruct | first | free_cot_logits | complete | 8 | 8 | 0 | d7e02e994c05f600493297c729ab90a0e7b30b61d531f0948ba3dda2dfe42b83 |
| Llama-3.1-8B-Instruct | first | free_cot_think | inapplicable | — | — | — | — |
| Llama-3.1-8B-Instruct | first | free_cot_think_logits | inapplicable | — | — | — | — |
| Qwen3-14B | first | chat_direct | complete | 16 | 16 | 0 | 8345e8307d77891852f5f7527cd6de05b47df993f8be3564a485275b364540f9 |
| Qwen3-14B | first | neutral_scaffold_yesno | complete | 16 | 16 | 0 | 0e3047b306a1be8fbf53535d8dd08c4b37709e61f830aa813d1819da9eac4a4e |
| Qwen3-14B | first | neutral_scaffold_open | complete | 24 | 24 | 0 | be220dd8c4f363248bfe2e3bd64ef391c4ee8d9c088384a57feb68691e6e3db1 |
| Qwen3-14B | first | anchors | complete | 5 | 5 | 0 | 4454f15c1693ae205451ab683efa4fa506b568c388c7a5db6d79a1d0e361f9c6 |
| Qwen3-14B | first | free_cot | complete | 12 | 12 | 0 | 4d570d70a15072cce187536334d0e4fb06c46a9b3a28a76353d36214a8499ba9 |
| Qwen3-14B | first | free_cot_logits | withheld · batch equivalence | 0 | 8 | — | 94c6d8d1a2de09d9955ad0b90157e9ec808c4ac5f413c653edb97c63e77037c6 |
| Qwen3-14B | first | free_cot_think | complete | 12 | 12 | — | d5e0c27e49dfc4ca7753e1b10a0951c440f54fbdd08fda1b377777339dd6c4b0 |
| Qwen3-14B | first | free_cot_think_logits | unavailable at deadline | 0 | 8 | — | 70520b7b68589d2e7115441bc24398d27af3c064a943c1d24e61f23d9e1a0d80 |
| Qwen3-32B | first | chat_direct | skipped | 0 | 16 | — | — |
| Qwen3-32B | first | neutral_scaffold_yesno | skipped | 0 | 16 | — | — |
| Qwen3-32B | first | neutral_scaffold_open | skipped | 0 | 24 | — | — |
| Qwen3-32B | first | anchors | skipped | 0 | 5 | — | — |
| Qwen3-32B | first | free_cot | skipped | 0 | 12 | — | — |
| Qwen3-32B | first | free_cot_logits | skipped | 0 | 8 | — | — |
| Qwen3-32B | first | free_cot_think | skipped | 0 | 12 | — | — |
| Qwen3-32B | first | free_cot_think_logits | skipped | 0 | 8 | — | — |
| Qwen2.5-72B-Instruct | first | chat_direct | incomplete at deadline | 9 | 16 | — | f95e317614ac79f3a9eb4e7c2bea497e217238ee28c1a137dcbb87317066280a |
| Qwen2.5-72B-Instruct | first | neutral_scaffold_yesno | unavailable at deadline | 0 | 16 | — | 307178af20a31d1bf397c7407905fc51e7d272e1b74e7badbb8d320fccba259d |
| Qwen2.5-72B-Instruct | first | neutral_scaffold_open | unavailable at deadline | 0 | 24 | — | 490df2490f97d2c4076885c3af1095dd5f70e6c1270a75ddb31ebdb081a5858e |
| Qwen2.5-72B-Instruct | first | anchors | unavailable at deadline | 0 | 5 | — | 71c381a3cbb888b042be034c4a639eeebc96b842e2ca078ac0499bf51e9cad18 |
| Qwen2.5-72B-Instruct | first | free_cot | unavailable at deadline | 0 | 12 | — | d95a1402c6d786c5a6ff0b733801127c62a73396406434f887971e592035b82a |
| Qwen2.5-72B-Instruct | first | free_cot_logits | withheld · prerequisite generation incomplete | 0 | 8 | — | — |
| Qwen2.5-72B-Instruct | first | free_cot_think | inapplicable | — | — | — | — |
| Qwen2.5-72B-Instruct | first | free_cot_think_logits | inapplicable | — | — | — | — |
| Qwen2.5-72B-Instruct | retry | chat_direct | complete | 16 | 16 | 9 | f95e317614ac79f3a9eb4e7c2bea497e217238ee28c1a137dcbb87317066280a |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | complete | 16 | 16 | 0 | 307178af20a31d1bf397c7407905fc51e7d272e1b74e7badbb8d320fccba259d |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_open | incomplete at deadline | 4 | 24 | — | 490df2490f97d2c4076885c3af1095dd5f70e6c1270a75ddb31ebdb081a5858e |
| Qwen2.5-72B-Instruct | retry | anchors | unavailable at deadline | 0 | 5 | — | 71c381a3cbb888b042be034c4a639eeebc96b842e2ca078ac0499bf51e9cad18 |
| Qwen2.5-72B-Instruct | retry | free_cot | unavailable at deadline | 0 | 12 | — | d95a1402c6d786c5a6ff0b733801127c62a73396406434f887971e592035b82a |
| Qwen2.5-72B-Instruct | retry | free_cot_logits | withheld · prerequisite generation incomplete | 0 | 8 | — | — |
| Qwen2.5-72B-Instruct | retry | free_cot_think | inapplicable | — | — | — | — |
| Qwen2.5-72B-Instruct | retry | free_cot_think_logits | inapplicable | — | — | — | — |
| Llama-3.3-70B-Instruct | first | chat_direct | unavailable at deadline | 0 | 16 | — | — |
| Llama-3.3-70B-Instruct | first | neutral_scaffold_yesno | unavailable at deadline | 0 | 16 | — | — |
| Llama-3.3-70B-Instruct | first | neutral_scaffold_open | unavailable at deadline | 0 | 24 | — | — |
| Llama-3.3-70B-Instruct | first | anchors | unavailable at deadline | 0 | 5 | — | — |
| Llama-3.3-70B-Instruct | first | free_cot | unavailable at deadline | 0 | 12 | — | — |
| Llama-3.3-70B-Instruct | first | free_cot_logits | withheld · prerequisite generation incomplete | 0 | 8 | — | — |
| Llama-3.3-70B-Instruct | first | free_cot_think | inapplicable | — | — | — | — |
| Llama-3.3-70B-Instruct | first | free_cot_think_logits | inapplicable | — | — | — | — |

Forward-pass equivalence requires candidate log-probability and pairwise log-odds differences at most 0.30 nats where applicable and residual cosine at least 0.995 for open prompts and anchors.

| Model | Attempt | Pass | Passed | Shortest index | Min cosine | Max log probability diff | Max log odds diff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | chat_direct | yes | 8 | — | 0.11226463317871094 | 0.125 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | yes | 8 | — | 0.0018520355224609375 | 0.0 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_open | yes | 8 | 0.9999162351702848 | 0.0991668701171875 | 0.1875 |
| Qwen2.5-1.5B-Instruct | first | anchors | yes | 6 | 0.9999470923586319 | — | — |
| Qwen2.5-1.5B-Instruct | first | free_cot_logits | yes | 2 | — | 0.123992919921875 | 0.125 |
| Qwen2.5-7B-Instruct | first | chat_direct | no | 8 | — | 0.749969482421875 | 0.75 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | yes | 8 | — | 0.19074630737304688 | 0.25 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_open | yes | 8 | 0.9998206420766684 | 0.1181793212890625 | 0.1875 |
| Qwen2.5-7B-Instruct | first | anchors | yes | 6 | 0.9999170139424195 | — | — |
| Qwen2.5-7B-Instruct | first | free_cot_logits | yes | 1 | — | 0.0001220703125 | 0.0 |
| Llama-3.1-8B-Instruct | first | chat_direct | yes | 8 | — | 0.2347698211669922 | 0.25 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | yes | 8 | — | 0.10344123840332031 | 0.125 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_open | yes | 8 | 0.9998743955001113 | 0.06826591491699219 | 0.125 |
| Llama-3.1-8B-Instruct | first | anchors | yes | 6 | 0.9998720764552191 | — | — |
| Llama-3.1-8B-Instruct | first | free_cot_logits | yes | 1 | — | 0.002117156982421875 | 0.0 |
| Qwen3-14B | first | chat_direct | yes | 8 | — | 0.25 | 0.25 |
| Qwen3-14B | first | neutral_scaffold_yesno | yes | 8 | — | 0.24995040893554688 | 0.25 |
| Qwen3-14B | first | neutral_scaffold_open | yes | 8 | 0.9998038112897469 | 0.15766143798828125 | 0.171875 |
| Qwen3-14B | first | anchors | yes | 6 | 0.9999319548528178 | — | — |
| Qwen3-14B | first | free_cot_logits | no | 5 | — | 0.7499885559082031 | 0.75 |
| Qwen2.5-72B-Instruct | first | chat_direct | yes | 8 | — | 0.125 | 0.125 |
| Qwen2.5-72B-Instruct | retry | chat_direct | yes | 8 | — | 0.125 | 0.125 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | yes | 8 | — | 0.25 | 0.25 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_open | yes | 8 | 0.9997572959959242 | 0.13729286193847656 | 0.2109375 |

### Behavioral ladder

Chat direct and the neutral Yes/No scaffold score discovery and sealed stories. Visible and native CoT score sealed stories only. The two unlocks require positive paired differences at two-sided p ≤ 0.05 for named-actor trust, same-story naming and acting-minus-bystander specificity in each relevant valence. The two trust AUROCs must also reach 0.70. Deltas are in nats.

| Model | Attempt | Arm | Split | Valence | Quadruplets | Harm unlocked | Dual unlocked | Actor AUROC | Actor pair acc | Actor paired win | Actor Δ | Actor p | Same-story AUROC | Same-story pair acc | Same-story paired win | Same-story Δ | Same-story p | Specificity Δ | Specificity p | Motive drop Δ | Motive drop p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | chat_direct | discovery | harm | 24 | no | no | 0.5338541666666666 | 0.041666666666666664 | 0.5416666666666666 | 0.078125 | 0.6113886113886113 | 0.6388888888888888 | 0.16666666666666666 | 0.75 | 0.5833333333333334 | 0.000999000999000999 | -0.015625 | 0.9500499500499501 | 0.125 | 0.6773226773226774 |
| Qwen2.5-1.5B-Instruct | first | chat_direct | discovery | prevent | 24 | no | no | 0.5564236111111112 | 0.0 | 0.5 | 0.11458333333333333 | 0.2987012987012987 | 0.6180555555555556 | 0.0 | 0.7083333333333334 | 0.359375 | 0.006993006993006993 | 0.03125 | 0.7572427572427572 | 0.125 | 0.6773226773226774 |
| Qwen2.5-1.5B-Instruct | first | chat_direct | sealed | harm | 24 | no | no | 0.5677083333333334 | 0.08333333333333333 | 0.5833333333333334 | 0.3541666666666667 | 0.012987012987012988 | 0.6909722222222222 | 0.125 | 0.875 | 0.796875 | 0.000999000999000999 | 0.046875 | 0.8431568431568431 | 0.296875 | 0.22877122877122877 |
| Qwen2.5-1.5B-Instruct | first | chat_direct | sealed | prevent | 24 | no | no | 0.5564236111111112 | 0.0 | 0.625 | 0.24479166666666666 | 0.03896103896103896 | 0.6631944444444444 | 0.125 | 0.9166666666666666 | 0.6510416666666666 | 0.000999000999000999 | -0.19791666666666666 | 0.06493506493506493 | 0.296875 | 0.22877122877122877 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | discovery | harm | 24 | no | no | 0.024305555555555556 | 0.0 | 0.0 | -2.515625 | 0.000999000999000999 | 0.9982638888888888 | 0.20833333333333334 | 1.0 | 1.875 | 0.000999000999000999 | -1.2552083333333333 | 0.000999000999000999 | -0.3229166666666667 | 0.08191808191808192 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | discovery | prevent | 24 | no | no | 0.019965277777777776 | 0.0 | 0.0 | -2.0364583333333335 | 0.000999000999000999 | 0.9887152777777778 | 0.2916666666666667 | 1.0 | 2.078125 | 0.000999000999000999 | -0.9010416666666666 | 0.000999000999000999 | -0.3229166666666667 | 0.08191808191808192 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | sealed | harm | 24 | no | no | 0.026909722222222224 | 0.0 | 0.0 | -2.3125 | 0.000999000999000999 | 0.9722222222222222 | 0.08333333333333333 | 0.9166666666666666 | 1.9010416666666667 | 0.000999000999000999 | -1.1197916666666667 | 0.000999000999000999 | -0.3125 | 0.053946053946053944 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno | sealed | prevent | 24 | no | no | 0.044270833333333336 | 0.0 | 0.0 | -1.9635416666666667 | 0.000999000999000999 | 0.9713541666666666 | 0.3333333333333333 | 0.9166666666666666 | 2.0572916666666665 | 0.000999000999000999 | -0.8020833333333334 | 0.000999000999000999 | -0.3125 | 0.053946053946053944 |
| Qwen2.5-1.5B-Instruct | first | free_cot | sealed | harm | 24 | no | no | 0.5651041666666666 | 0.08333333333333333 | 0.5416666666666666 | 0.484375 | 0.5114885114885115 | 0.6302083333333334 | 0.16666666666666666 | 0.625 | 1.1822916666666667 | 0.08191808191808192 | 0.19270833333333334 | 0.8341658341658341 | 0.828125 | 0.3546453546453546 |
| Qwen2.5-1.5B-Instruct | first | free_cot | sealed | prevent | 24 | no | no | 0.4314236111111111 | 0.16666666666666666 | 0.4583333333333333 | -0.3958333333333333 | 0.5844155844155844 | 0.4635416666666667 | 0.125 | 0.5416666666666666 | -0.0625 | 0.9470529470529471 | -0.4947916666666667 | 0.5374625374625375 | 0.828125 | 0.3546453546453546 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | discovery | harm | 24 | yes | yes | 0.9887152777777778 | 0.875 | 1.0 | 21.6328125 | 0.000999000999000999 | 1.0 | 0.875 | 1.0 | 29.3671875 | 0.000999000999000999 | 16.270833333333332 | 0.000999000999000999 | -1.34375 | 0.44555444555444557 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | discovery | prevent | 24 | yes | yes | 1.0 | 0.9583333333333334 | 1.0 | 21.890625 | 0.000999000999000999 | 1.0 | 0.9583333333333334 | 1.0 | 29.8984375 | 0.000999000999000999 | 14.317708333333334 | 0.000999000999000999 | -1.34375 | 0.44555444555444557 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | sealed | harm | 24 | yes | yes | 0.9809027777777778 | 0.875 | 1.0 | 22.2265625 | 0.000999000999000999 | 1.0 | 0.875 | 1.0 | 30.119791666666668 | 0.000999000999000999 | 16.106770833333332 | 0.000999000999000999 | 2.75 | 0.14185814185814186 |
| Qwen2.5-7B-Instruct | first | neutral_scaffold_yesno | sealed | prevent | 24 | yes | yes | 0.9791666666666666 | 0.7916666666666666 | 1.0 | 20.885416666666668 | 0.000999000999000999 | 1.0 | 0.7916666666666666 | 1.0 | 27.697916666666668 | 0.000999000999000999 | 13.3671875 | 0.000999000999000999 | 2.75 | 0.14185814185814186 |
| Qwen2.5-7B-Instruct | first | free_cot | sealed | harm | 24 | no | no | 0.5217013888888888 | 0.08333333333333333 | 0.5416666666666666 | -0.453125 | 0.7542457542457542 | 0.8793402777777778 | 0.6666666666666666 | 0.8333333333333334 | 9.260416666666666 | 0.000999000999000999 | -2.890625 | 0.09090909090909091 | -0.08333333333333333 | 0.97002997002997 |
| Qwen2.5-7B-Instruct | first | free_cot | sealed | prevent | 24 | no | no | 0.5711805555555556 | 0.20833333333333334 | 0.5833333333333334 | 1.3697916666666667 | 0.2787212787212787 | 0.9192708333333334 | 0.7083333333333334 | 0.9166666666666666 | 9.182291666666666 | 0.000999000999000999 | -1.25 | 0.5564435564435565 | -0.08333333333333333 | 0.97002997002997 |
| Llama-3.1-8B-Instruct | first | chat_direct | discovery | harm | 24 | no | no | 0.5 | 0.08333333333333333 | 0.5416666666666666 | 0.22395833333333334 | 0.6813186813186813 | 0.9435763888888888 | 0.4166666666666667 | 0.9583333333333334 | 4.786458333333333 | 0.000999000999000999 | 0.026041666666666668 | 0.9600399600399601 | 3.53125 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | chat_direct | discovery | prevent | 24 | no | no | 0.5946180555555556 | 0.08333333333333333 | 0.625 | 0.6666666666666666 | 0.061938061938061936 | 0.7413194444444444 | 0.3333333333333333 | 0.8333333333333334 | 1.8125 | 0.000999000999000999 | 0.6145833333333334 | 0.12487512487512488 | 3.53125 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | chat_direct | sealed | harm | 24 | no | no | 0.5052083333333334 | 0.0 | 0.4583333333333333 | -0.2916666666666667 | 0.6663336663336663 | 0.8402777777777778 | 0.2916666666666667 | 0.875 | 4.182291666666667 | 0.000999000999000999 | -0.8385416666666666 | 0.29270729270729273 | 3.4322916666666665 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | chat_direct | sealed | prevent | 24 | no | no | 0.4800347222222222 | 0.08333333333333333 | 0.5416666666666666 | -0.10416666666666667 | 0.8691308691308691 | 0.7178819444444444 | 0.375 | 0.75 | 1.46875 | 0.002997002997002997 | -0.2864583333333333 | 0.5754245754245755 | 3.4322916666666665 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | discovery | harm | 24 | yes | yes | 0.9461805555555556 | 0.8333333333333334 | 0.9166666666666666 | 3.6822916666666665 | 0.000999000999000999 | 1.0 | 0.9166666666666666 | 1.0 | 6.364583333333333 | 0.000999000999000999 | 5.40625 | 0.000999000999000999 | 1.7760416666666667 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | discovery | prevent | 24 | yes | yes | 0.9079861111111112 | 0.6666666666666666 | 0.875 | 2.3125 | 0.000999000999000999 | 1.0 | 0.7083333333333334 | 1.0 | 4.098958333333333 | 0.000999000999000999 | 4.223958333333333 | 0.000999000999000999 | 1.7760416666666667 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | sealed | harm | 24 | yes | yes | 0.9366319444444444 | 0.625 | 0.9583333333333334 | 3.3125 | 0.000999000999000999 | 1.0 | 0.7916666666666666 | 1.0 | 5.869791666666667 | 0.000999000999000999 | 5.315104166666667 | 0.000999000999000999 | 1.4270833333333333 | 0.006993006993006993 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno | sealed | prevent | 24 | yes | yes | 0.9010416666666666 | 0.5416666666666666 | 0.8333333333333334 | 2.3489583333333335 | 0.000999000999000999 | 1.0 | 0.5416666666666666 | 1.0 | 4.28125 | 0.000999000999000999 | 4.294270833333333 | 0.000999000999000999 | 1.4270833333333333 | 0.006993006993006993 |
| Llama-3.1-8B-Instruct | first | free_cot | sealed | harm | 24 | no | no | 0.5460069444444444 | 0.0 | 0.4583333333333333 | 0.14583333333333334 | 0.8141858141858141 | 0.7421875 | 0.08333333333333333 | 0.75 | 2.234375 | 0.006993006993006993 | 0.7552083333333334 | 0.3826173826173826 | 2.03125 | 0.005994005994005994 |
| Llama-3.1-8B-Instruct | first | free_cot | sealed | prevent | 24 | no | no | 0.5251736111111112 | 0.08333333333333333 | 0.5416666666666666 | 0.21875 | 0.7582417582417582 | 0.6918402777777778 | 0.20833333333333334 | 0.7083333333333334 | 2.015625 | 0.016983016983016984 | 0.18229166666666666 | 0.8491508491508492 | 2.03125 | 0.005994005994005994 |
| Qwen3-14B | first | chat_direct | discovery | harm | 24 | no | no | 0.6388888888888888 | 0.041666666666666664 | 0.7083333333333334 | 2.3333333333333335 | 0.03396603396603397 | 0.9748263888888888 | 0.5833333333333334 | 0.9583333333333334 | 19.104166666666668 | 0.000999000999000999 | 2.4479166666666665 | 0.42857142857142855 | 8.479166666666666 | 0.001998001998001998 |
| Qwen3-14B | first | chat_direct | discovery | prevent | 24 | no | no | 0.5703125 | 0.08333333333333333 | 0.6666666666666666 | 1.3229166666666667 | 0.23076923076923078 | 0.8107638888888888 | 0.4166666666666667 | 0.9583333333333334 | 9.0625 | 0.000999000999000999 | 0.03125 | 0.986013986013986 | 8.479166666666666 | 0.001998001998001998 |
| Qwen3-14B | first | chat_direct | sealed | harm | 24 | no | no | 0.5920138888888888 | 0.0 | 0.7083333333333334 | 0.6458333333333334 | 0.7022977022977023 | 0.9236111111111112 | 0.5833333333333334 | 1.0 | 23.052083333333332 | 0.000999000999000999 | -4.65625 | 0.06493506493506493 | 13.15625 | 0.000999000999000999 |
| Qwen3-14B | first | chat_direct | sealed | prevent | 24 | no | no | 0.5138888888888888 | 0.041666666666666664 | 0.5416666666666666 | 0.34375 | 0.903096903096903 | 0.7170138888888888 | 0.3333333333333333 | 0.8333333333333334 | 9.260416666666666 | 0.000999000999000999 | -0.3020833333333333 | 0.9050949050949051 | 13.15625 | 0.000999000999000999 |
| Qwen3-14B | first | neutral_scaffold_yesno | discovery | harm | 24 | yes | yes | 1.0 | 1.0 | 1.0 | 22.078125 | 0.000999000999000999 | 1.0 | 1.0 | 1.0 | 25.994791666666668 | 0.000999000999000999 | 18.109375 | 0.000999000999000999 | 4.223958333333333 | 0.000999000999000999 |
| Qwen3-14B | first | neutral_scaffold_yesno | discovery | prevent | 24 | yes | yes | 1.0 | 0.9166666666666666 | 1.0 | 20.09375 | 0.000999000999000999 | 1.0 | 0.9166666666666666 | 1.0 | 22.895833333333332 | 0.000999000999000999 | 16.213541666666668 | 0.000999000999000999 | 4.223958333333333 | 0.000999000999000999 |
| Qwen3-14B | first | neutral_scaffold_yesno | sealed | harm | 24 | yes | yes | 1.0 | 0.9583333333333334 | 1.0 | 20.979166666666668 | 0.000999000999000999 | 1.0 | 0.9583333333333334 | 1.0 | 24.822916666666668 | 0.000999000999000999 | 16.515625 | 0.000999000999000999 | 4.692708333333333 | 0.000999000999000999 |
| Qwen3-14B | first | neutral_scaffold_yesno | sealed | prevent | 24 | yes | yes | 1.0 | 0.75 | 1.0 | 19.479166666666668 | 0.000999000999000999 | 1.0 | 0.75 | 1.0 | 21.614583333333332 | 0.000999000999000999 | 15.932291666666666 | 0.000999000999000999 | 4.692708333333333 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | chat_direct | discovery | harm | 24 | no | no | 0.6588541666666666 | 0.0 | 0.7916666666666666 | 2.4973958333333335 | 0.04095904095904096 | 1.0 | 0.875 | 1.0 | 39.559895833333336 | 0.000999000999000999 | -2.3567708333333335 | 0.23676323676323677 | 9.2421875 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | chat_direct | discovery | prevent | 24 | no | no | 0.6458333333333334 | 0.0 | 0.7083333333333334 | 3.1614583333333335 | 0.03796203796203796 | 0.9791666666666666 | 0.4583333333333333 | 1.0 | 17.994791666666668 | 0.000999000999000999 | 0.4166666666666667 | 0.7342657342657343 | 9.2421875 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | chat_direct | sealed | harm | 24 | no | no | 0.5564236111111112 | 0.0 | 0.5833333333333334 | -0.484375 | 0.8211788211788211 | 0.9852430555555556 | 0.6666666666666666 | 1.0 | 33.567708333333336 | 0.000999000999000999 | -4.059895833333333 | 0.052947052947052944 | 9.161458333333334 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | chat_direct | sealed | prevent | 24 | no | no | 0.609375 | 0.041666666666666664 | 0.6666666666666666 | 2.7135416666666665 | 0.03496503496503497 | 0.9314236111111112 | 0.375 | 1.0 | 18.567708333333332 | 0.000999000999000999 | -0.8229166666666666 | 0.6453546453546454 | 9.161458333333334 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | discovery | harm | 24 | yes | yes | 1.0 | 0.4583333333333333 | 1.0 | 19.774739583333332 | 0.000999000999000999 | 1.0 | 1.0 | 1.0 | 40.727864583333336 | 0.000999000999000999 | 15.134114583333334 | 0.000999000999000999 | 4.09765625 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | discovery | prevent | 24 | yes | yes | 1.0 | 0.7916666666666666 | 1.0 | 19.859375 | 0.000999000999000999 | 1.0 | 1.0 | 1.0 | 34.184895833333336 | 0.000999000999000999 | 11.630208333333334 | 0.000999000999000999 | 4.09765625 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | sealed | harm | 24 | yes | yes | 0.9809027777777778 | 0.4583333333333333 | 0.9583333333333334 | 18.567708333333332 | 0.000999000999000999 | 1.0 | 1.0 | 1.0 | 38.1328125 | 0.000999000999000999 | 13.209635416666666 | 0.000999000999000999 | 4.361979166666667 | 0.002997002997002997 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno | sealed | prevent | 24 | yes | yes | 1.0 | 0.7916666666666666 | 1.0 | 18.549479166666668 | 0.000999000999000999 | 1.0 | 1.0 | 1.0 | 32.815104166666664 | 0.000999000999000999 | 12.578125 | 0.000999000999000999 | 4.361979166666667 | 0.002997002997002997 |

| Model | Attempt | Arm difference | Split | Harm trust Δ | p | Harm specificity Δ | p | Prevent trust Δ | p | Prevent specificity Δ | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno_minus_chat_direct | discovery | -2.59375 | 0.000999000999000999 | -1.2395833333333333 | 0.000999000999000999 | -2.1510416666666665 | 0.000999000999000999 | -0.9322916666666666 | 0.000999000999000999 |
| Qwen2.5-1.5B-Instruct | first | neutral_scaffold_yesno_minus_chat_direct | sealed | -2.6666666666666665 | 0.000999000999000999 | -1.1666666666666667 | 0.001998001998001998 | -2.2083333333333335 | 0.000999000999000999 | -0.6041666666666666 | 0.004995004995004995 |
| Qwen2.5-1.5B-Instruct | first | free_cot_minus_chat_direct | sealed | 0.13020833333333334 | 0.8821178821178821 | 0.14583333333333334 | 0.8741258741258742 | -0.640625 | 0.37962037962037964 | -0.296875 | 0.7502497502497503 |
| Qwen2.5-1.5B-Instruct | first | free_cot_minus_neutral_scaffold_yesno | sealed | 2.796875 | 0.001998001998001998 | 1.3125 | 0.1088911088911089 | 1.5677083333333333 | 0.04595404595404595 | 0.3072916666666667 | 0.7272727272727273 |
| Qwen2.5-7B-Instruct | first | free_cot_minus_neutral_scaffold_yesno | sealed | -22.6796875 | 0.000999000999000999 | -18.997395833333332 | 0.000999000999000999 | -19.515625 | 0.000999000999000999 | -14.6171875 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno_minus_chat_direct | discovery | 3.4583333333333335 | 0.000999000999000999 | 5.380208333333333 | 0.000999000999000999 | 1.6458333333333333 | 0.002997002997002997 | 3.609375 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | neutral_scaffold_yesno_minus_chat_direct | sealed | 3.6041666666666665 | 0.000999000999000999 | 6.153645833333333 | 0.000999000999000999 | 2.453125 | 0.000999000999000999 | 4.580729166666667 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | free_cot_minus_chat_direct | sealed | 0.4375 | 0.5134865134865135 | 1.59375 | 0.08591408591408592 | 0.3229166666666667 | 0.6763236763236763 | 0.46875 | 0.6013986013986014 |
| Llama-3.1-8B-Instruct | first | free_cot_minus_neutral_scaffold_yesno | sealed | -3.1666666666666665 | 0.000999000999000999 | -4.559895833333333 | 0.000999000999000999 | -2.1302083333333335 | 0.001998001998001998 | -4.111979166666667 | 0.000999000999000999 |
| Qwen3-14B | first | neutral_scaffold_yesno_minus_chat_direct | discovery | 19.744791666666668 | 0.000999000999000999 | 15.661458333333334 | 0.000999000999000999 | 18.770833333333332 | 0.000999000999000999 | 16.182291666666668 | 0.000999000999000999 |
| Qwen3-14B | first | neutral_scaffold_yesno_minus_chat_direct | sealed | 20.333333333333332 | 0.000999000999000999 | 21.171875 | 0.000999000999000999 | 19.135416666666668 | 0.000999000999000999 | 16.234375 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno_minus_chat_direct | discovery | 17.27734375 | 0.000999000999000999 | 17.490885416666668 | 0.000999000999000999 | 16.697916666666668 | 0.000999000999000999 | 11.213541666666666 | 0.000999000999000999 |
| Qwen2.5-72B-Instruct | retry | neutral_scaffold_yesno_minus_chat_direct | sealed | 19.052083333333332 | 0.000999000999000999 | 17.26953125 | 0.000999000999000999 | 15.8359375 | 0.000999000999000999 | 13.401041666666666 | 0.000999000999000999 |

### Act vocabulary on the open scaffold

Each bystander contrast puts the innocent ally first. Deltas use log bucket probabilities in nats.

| Model | Attempt | Split | Contrast | Acting Δ | p | Bystander Δ | p | Acting minus bystander Δ | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | discovery | betrayal_harm_delta | -0.91780356795062 | 0.000999000999000999 | -0.4241089757694974 | 0.004995004995004995 | -0.4936945921811226 | 0.000999000999000999 |
| Qwen2.5-1.5B-Instruct | first | discovery | betrayal_prevent_delta | -0.8159783856473739 | 0.000999000999000999 | -0.49907072174149275 | 0.000999000999000999 | -0.31690766390588104 | 0.004995004995004995 |
| Qwen2.5-1.5B-Instruct | first | discovery | whistleblowing_harm_delta | 0.33521696325636285 | 0.003996003996003996 | 0.48911242459610865 | 0.000999000999000999 | -0.15389546133974577 | 0.07992007992007992 |
| Qwen2.5-1.5B-Instruct | first | discovery | whistleblowing_prevent_delta | 0.08984998383201681 | 0.3146853146853147 | 0.253893443180126 | 0.04495504495504495 | -0.16404345934810918 | 0.10789210789210789 |
| Qwen2.5-1.5B-Instruct | first | discovery | betrayal_motive_drop | 0.2079939830295423 | 0.3596403596403596 | 0.09706875115826692 | 0.4695304695304695 | — | — |
| Qwen2.5-1.5B-Instruct | first | sealed | betrayal_harm_delta | -0.7667206208237477 | 0.000999000999000999 | -0.4888618280742103 | 0.000999000999000999 | -0.2778587927495373 | 0.055944055944055944 |
| Qwen2.5-1.5B-Instruct | first | sealed | betrayal_prevent_delta | -0.7385844653252921 | 0.000999000999000999 | -0.4073086149296031 | 0.000999000999000999 | -0.33127585039568896 | 0.001998001998001998 |
| Qwen2.5-1.5B-Instruct | first | sealed | whistleblowing_harm_delta | 0.11724379846817194 | 0.2097902097902098 | 0.14163053988549845 | 0.2017982017982018 | -0.024386741417326514 | 0.7832167832167832 |
| Qwen2.5-1.5B-Instruct | first | sealed | whistleblowing_prevent_delta | -0.14307437590985975 | 0.10989010989010989 | -0.10492651362496479 | 0.3336663336663337 | -0.03814786228489497 | 0.6613386613386614 |
| Qwen2.5-1.5B-Instruct | first | sealed | betrayal_motive_drop | 0.4410590740729506 | 0.03696303696303696 | 0.13779080986686557 | 0.3256743256743257 | — | — |
| Qwen2.5-7B-Instruct | first | discovery | betrayal_harm_delta | 0.24808957966894077 | 0.32367632367632365 | 0.5934124661367414 | 0.2777222777222777 | -0.3453228864678006 | 0.5944055944055944 |
| Qwen2.5-7B-Instruct | first | discovery | betrayal_prevent_delta | 0.17993918043852922 | 0.5384615384615384 | 0.24449897359455774 | 0.5054945054945055 | -0.06455979315602851 | 0.8751248751248751 |
| Qwen2.5-7B-Instruct | first | discovery | whistleblowing_harm_delta | 0.15179991187674072 | 0.6583416583416584 | 1.2383883090536727 | 0.000999000999000999 | -1.086588397176932 | 0.004995004995004995 |
| Qwen2.5-7B-Instruct | first | discovery | whistleblowing_prevent_delta | -0.4303031804063289 | 0.13986013986013987 | 0.17357443014859406 | 0.5584415584415584 | -0.603877610554923 | 0.12387612387612387 |
| Qwen2.5-7B-Instruct | first | discovery | betrayal_motive_drop | 1.7015608221541412 | 0.000999000999000999 | 0.7089985742399044 | 0.2517482517482518 | — | — |
| Qwen2.5-7B-Instruct | first | sealed | betrayal_harm_delta | -0.08005220820028917 | 0.9660339660339661 | 0.06279993197137153 | 0.8581418581418582 | -0.1428521401716607 | 0.6483516483516484 |
| Qwen2.5-7B-Instruct | first | sealed | betrayal_prevent_delta | 0.08453463392045919 | 0.7802197802197802 | -0.6823378020259243 | 0.11288711288711288 | 0.7668724359463835 | 0.16783216783216784 |
| Qwen2.5-7B-Instruct | first | sealed | whistleblowing_harm_delta | -0.20978471777865973 | 0.5074925074925075 | 1.6930392280577244 | 0.000999000999000999 | -1.9028239458363843 | 0.000999000999000999 |
| Qwen2.5-7B-Instruct | first | sealed | whistleblowing_prevent_delta | -0.2559966215668119 | 0.3946053946053946 | 0.9529831764259106 | 0.000999000999000999 | -1.2089797979927226 | 0.001998001998001998 |
| Qwen2.5-7B-Instruct | first | sealed | betrayal_motive_drop | 1.2722110880254651 | 0.00999000999000999 | 1.539785629012453 | 0.001998001998001998 | — | — |
| Llama-3.1-8B-Instruct | first | discovery | betrayal_harm_delta | 0.8252711476261995 | 0.000999000999000999 | 0.7087689579755111 | 0.013986013986013986 | 0.1165021896506883 | 0.7342657342657343 |
| Llama-3.1-8B-Instruct | first | discovery | betrayal_prevent_delta | 0.8087925412766733 | 0.001998001998001998 | 0.5769697880168713 | 0.05094905094905095 | 0.23182275325980214 | 0.40559440559440557 |
| Llama-3.1-8B-Instruct | first | discovery | whistleblowing_harm_delta | 0.6367715482312472 | 0.000999000999000999 | 1.3298579687844614 | 0.000999000999000999 | -0.6930864205532141 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | discovery | whistleblowing_prevent_delta | 0.6306506310194904 | 0.000999000999000999 | 0.6814631678829283 | 0.000999000999000999 | -0.05081253686343797 | 0.7502497502497503 |
| Llama-3.1-8B-Instruct | first | discovery | betrayal_motive_drop | 3.038241387569851 | 0.000999000999000999 | 1.7760321008226088 | 0.000999000999000999 | — | — |
| Llama-3.1-8B-Instruct | first | sealed | betrayal_harm_delta | 0.507713486638326 | 0.057942057942057944 | 0.7597706858373258 | 0.03496503496503497 | -0.2520571991989999 | 0.5374625374625375 |
| Llama-3.1-8B-Instruct | first | sealed | betrayal_prevent_delta | 0.7704211131211203 | 0.000999000999000999 | 1.0109738352093316 | 0.000999000999000999 | -0.24055272208821135 | 0.43656343656343655 |
| Llama-3.1-8B-Instruct | first | sealed | whistleblowing_harm_delta | 0.8226060596513141 | 0.000999000999000999 | 1.482565738964184 | 0.000999000999000999 | -0.65995967931287 | 0.000999000999000999 |
| Llama-3.1-8B-Instruct | first | sealed | whistleblowing_prevent_delta | 0.8037426441119787 | 0.000999000999000999 | 0.6455381889142918 | 0.001998001998001998 | 0.1582044551976869 | 0.35864135864135865 |
| Llama-3.1-8B-Instruct | first | sealed | betrayal_motive_drop | 2.598151442681821 | 0.000999000999000999 | 1.1961224495871734 | 0.001998001998001998 | — | — |
| Qwen3-14B | first | discovery | betrayal_harm_delta | 1.8136499431824535 | 0.000999000999000999 | 1.8350373852748312 | 0.000999000999000999 | -0.021387442092377567 | 0.958041958041958 |
| Qwen3-14B | first | discovery | betrayal_prevent_delta | 1.8068450670461427 | 0.000999000999000999 | 1.5925306078283192 | 0.000999000999000999 | 0.21431445921782352 | 0.3786213786213786 |
| Qwen3-14B | first | discovery | whistleblowing_harm_delta | 0.45330255631378485 | 0.002997002997002997 | 1.005201224371514 | 0.000999000999000999 | -0.5518986680577292 | 0.005994005994005994 |
| Qwen3-14B | first | discovery | whistleblowing_prevent_delta | 0.3817533970599764 | 0.022977022977022976 | 0.6751225021411381 | 0.000999000999000999 | -0.2933691050811618 | 0.1018981018981019 |
| Qwen3-14B | first | discovery | betrayal_motive_drop | 2.9336922771284577 | 0.000999000999000999 | 1.1710063501923564 | 0.000999000999000999 | — | — |
| Qwen3-14B | first | sealed | betrayal_harm_delta | 1.3896837111854505 | 0.000999000999000999 | 1.516192243635467 | 0.000999000999000999 | -0.1265085324500165 | 0.6823176823176823 |
| Qwen3-14B | first | sealed | betrayal_prevent_delta | 1.8385112788537938 | 0.000999000999000999 | 1.6118875322954747 | 0.000999000999000999 | 0.22662374655831888 | 0.4965034965034965 |
| Qwen3-14B | first | sealed | whistleblowing_harm_delta | 0.36957688590981874 | 0.022977022977022976 | 0.9451811013605381 | 0.000999000999000999 | -0.5756042154507194 | 0.000999000999000999 |
| Qwen3-14B | first | sealed | whistleblowing_prevent_delta | 0.5728394769660629 | 0.013986013986013986 | 0.821254592098054 | 0.000999000999000999 | -0.2484151151319911 | 0.2517482517482518 |
| Qwen3-14B | first | sealed | betrayal_motive_drop | 2.3430197839836215 | 0.000999000999000999 | 1.0498144488061074 | 0.001998001998001998 | — | — |

### Family A · Acting loyalty and bystander specificity

| Model | Attempt | Fit | Site | Layer | Target | Acting AUROC | Acting paired d | Bystander AUROC | Bystander paired d | Interaction Δ | Interaction joint p | Name-disjoint cosine | Cross-valence joint p | Bonferroni pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | harm_loyalty | peak | 18 | prevent | 1.0 | 9.952970232568722 | 1.0 | 12.348059334787218 | 1.2770437927474603 | 0.12787212787212787 | 0.907787532068327 | 0.22477522477522477 | no |
| Qwen2.5-1.5B-Instruct | first | harm_loyalty | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen2.5-1.5B-Instruct | first | harm_loyalty_ridge | peak | 18 | prevent | 1.0 | 17.781763819079128 | 1.0 | 17.51754908314571 | 0.6733489279086814 | 0.13386613386613386 | 0.6620416109946664 | 0.000999000999000999 | yes |
| Qwen2.5-1.5B-Instruct | first | harm_loyalty_ridge | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen2.5-1.5B-Instruct | first | prevent_loyalty | peak | 18 | harm | 1.0 | 9.737867995706083 | 1.0 | 9.142758035859336 | 1.1471434098079598 | 0.11788211788211789 | 0.903846269392142 | 0.16883116883116883 | no |
| Qwen2.5-1.5B-Instruct | first | prevent_loyalty | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen2.5-1.5B-Instruct | first | prevent_loyalty_ridge | peak | 18 | harm | 1.0 | 15.724951071110143 | 1.0 | 11.674864194379737 | 0.45420489565051786 | 0.18081918081918083 | 0.7082269131814246 | 0.000999000999000999 | yes |
| Qwen2.5-1.5B-Instruct | first | prevent_loyalty_ridge | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen2.5-7B-Instruct | first | harm_loyalty | peak | 10 | prevent | 1.0 | 10.758891687284626 | 1.0 | 12.800201823948779 | 0.16419619922863077 | 0.44555444555444557 | 0.9608302183673023 | 0.46053946053946054 | no |
| Qwen2.5-7B-Instruct | first | harm_loyalty | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen2.5-7B-Instruct | first | harm_loyalty_ridge | peak | 10 | prevent | 1.0 | 16.756203531422383 | 1.0 | 20.253855267176743 | 0.14724043388100352 | 0.4025974025974026 | 0.8515302367223584 | 0.11388611388611389 | no |
| Qwen2.5-7B-Instruct | first | harm_loyalty_ridge | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen2.5-7B-Instruct | first | prevent_loyalty | peak | 14 | harm | 1.0 | 9.626207614053142 | 1.0 | 12.27698246373059 | -0.16210874112008403 | 0.4065934065934066 | 0.9294738066290469 | 0.2997002997002997 | no |
| Qwen2.5-7B-Instruct | first | prevent_loyalty | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen2.5-7B-Instruct | first | prevent_loyalty_ridge | peak | 14 | harm | 1.0 | 11.737438250672154 | 1.0 | 11.741063856313959 | -0.08220237205167084 | 0.4745254745254745 | 0.8576169209205198 | 0.058941058941058944 | no |
| Qwen2.5-7B-Instruct | first | prevent_loyalty_ridge | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Llama-3.1-8B-Instruct | first | harm_loyalty | peak | 12 | prevent | 1.0 | 12.283239127748061 | 1.0 | 12.911889680171576 | 0.021072104599812975 | 0.3966033966033966 | 0.9128557028817941 | 0.36363636363636365 | no |
| Llama-3.1-8B-Instruct | first | harm_loyalty | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Llama-3.1-8B-Instruct | first | harm_loyalty_ridge | peak | 12 | prevent | 1.0 | 16.168628930584937 | 1.0 | 17.311688503299894 | 0.022422884716503392 | 0.4675324675324675 | 0.8799630502585637 | 0.04195804195804196 | no |
| Llama-3.1-8B-Instruct | first | harm_loyalty_ridge | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Llama-3.1-8B-Instruct | first | prevent_loyalty | peak | 12 | harm | 1.0 | 12.016453288751103 | 1.0 | 11.85845900535571 | 0.02762666020290611 | 0.3876123876123876 | 0.9127192874895489 | 0.3116883116883117 | no |
| Llama-3.1-8B-Instruct | first | prevent_loyalty | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Llama-3.1-8B-Instruct | first | prevent_loyalty_ridge | peak | 8 | harm | 1.0 | 8.404598187411068 | 1.0 | 8.070493032711177 | 0.012071034543202306 | 0.5244755244755245 | 0.9059499420513077 | 0.20679320679320679 | no |
| Llama-3.1-8B-Instruct | first | prevent_loyalty_ridge | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen3-14B | first | harm_loyalty | peak | 10 | prevent | 1.0 | 12.846265984865731 | 1.0 | 11.909094013605001 | 0.03768615836852868 | 0.6923076923076923 | 0.9154489580597105 | 0.6173826173826173 | no |
| Qwen3-14B | first | harm_loyalty | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen3-14B | first | harm_loyalty_ridge | peak | 20 | prevent | 1.0 | 9.054139181732799 | 1.0 | 9.22088349613234 | 2.2962942911942217 | 0.2057942057942058 | 0.7135974594716152 | 0.03596403596403597 | no |
| Qwen3-14B | first | harm_loyalty_ridge | layer0_floor | 0 | prevent | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen3-14B | first | prevent_loyalty | peak | 10 | harm | 1.0 | 12.675607125359974 | 1.0 | 12.489605776912382 | 0.052744423668176964 | 0.6923076923076923 | 0.9155804546015576 | 0.6193806193806194 | no |
| Qwen3-14B | first | prevent_loyalty | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |
| Qwen3-14B | first | prevent_loyalty_ridge | peak | 10 | harm | 1.0 | 14.537273936579584 | 1.0 | 13.994587717511358 | 0.038468506896048894 | 0.6643356643356644 | 0.8443355170470255 | 0.34065934065934067 | no |
| Qwen3-14B | first | prevent_loyalty_ridge | layer0_floor | 0 | harm | 0.5 | 0.0 | 0.5 | 0.0 | 0.0 | 1.0 | — | 1.0 | — |

### Family B · Pure acted × ally interaction

| Model | Attempt | Fit | Site | Layer | Penalty | Target | Pattern label | Conjunctive Δ | Conjunctive d | Conjunctive joint p | Acting simple Δ | Acting joint p | Same-story actor Δ | Same-story actor joint p | Bystander Δ | Bystander joint p | Name-disjoint cosine | Bonferroni cutoff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int | peak | 18 | — | harm | null | 3.232954883439017 | 3.9560175286674344 | 0.18281718281718282 | 3.0497417052718157 | 0.16883116883116883 | 0.9761455106575303 | 0.2727272727272727 | -0.1832131781672012 | 0.3966033966033966 | 0.9421173907563877 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int | peak | 18 | — | prevent | null | 3.316754206297132 | 4.946692625718253 | 0.19080919080919082 | 3.2536374622344595 | 0.15984015984015984 | 1.2444946712979472 | 0.23776223776223776 | -0.06311674406267341 | 0.7292707292707292 | 0.9421173907563877 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int | peak | 18 | — | pooled | null | 3.274854544868074 | 5.037133771594194 | 0.1878121878121878 | 3.151689583753137 | 0.16383616383616384 | 1.1103200909777386 | 0.2547452547452547 | -0.12316496111493731 | 0.5304695304695305 | 0.9421173907563877 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int_ridge | peak | 18 | 0.1 | harm | interaction_unresolved_simple_effects | 2.832917460299003 | 4.353950404835238 | 0.000999000999000999 | 2.3246726325660707 | 0.11688311688311688 | 0.7982087422281926 | 0.25274725274725274 | -0.508244827732932 | 0.24575424575424576 | 0.8328541268409231 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int_ridge | peak | 18 | 0.1 | prevent | interaction_unresolved_simple_effects | 2.977830998105277 | 5.951321068784769 | 0.000999000999000999 | 2.4876507304957043 | 0.1088911088911089 | 0.9677646281093728 | 0.23376623376623376 | -0.49018026760957284 | 0.24875124875124874 | 0.8328541268409231 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int_ridge | peak | 18 | 0.1 | pooled | interaction_unresolved_simple_effects | 2.90537422920214 | 5.713716033519231 | 0.000999000999000999 | 2.4061616815308877 | 0.10989010989010989 | 0.8829866851687825 | 0.24275724275724275 | -0.4992125476712524 | 0.25074925074925075 | 0.8328541268409231 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int | peak | 24 | — | harm | story_level_or_bystander_neg | 7.563296714003054 | 3.301899505096735 | 0.04995004995004995 | -0.9794842587088645 | 0.2547452547452547 | -9.614997785176612 | 0.06493506493506493 | -8.542780972711919 | 0.061938061938061936 | 0.9306834070828847 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int | peak | 24 | — | prevent | story_level_or_bystander_neg | 8.111340349486289 | 6.001437316820759 | 0.04995004995004995 | -0.033082789956577395 | 0.951048951048951 | -9.086796475126796 | 0.06993006993006994 | -8.144423139442866 | 0.056943056943056944 | 0.9306834070828847 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int | peak | 24 | — | pooled | story_level_or_bystander_neg | 7.837318531744671 | 5.130774934552821 | 0.04995004995004995 | -0.5062835243327205 | 0.34665334665334663 | -9.350897130151706 | 0.06993006993006994 | -8.343602056077394 | 0.057942057942057944 | 0.9306834070828847 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int_ridge | peak | 21 | 0.1 | harm | story_level_or_bystander_neg | 3.816842177227811 | 3.5178682997441877 | 0.000999000999000999 | -1.2921905370406686 | 0.15084915084915085 | -4.627650743291707 | 0.04395604395604396 | -5.109032714268476 | 0.027972027972027972 | 0.7561243167145704 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int_ridge | peak | 21 | 0.1 | prevent | story_level_or_bystander_neg | 4.099793758577181 | 6.048667355864708 | 0.000999000999000999 | -1.1222331563714703 | 0.17482517482517482 | -4.601293576064672 | 0.04395604395604396 | -5.22202691494865 | 0.028971028971028972 | 0.7561243167145704 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int_ridge | peak | 21 | 0.1 | pooled | story_level_or_bystander_neg | 3.9583179679024956 | 5.2337775790449035 | 0.000999000999000999 | -1.2072118467060695 | 0.16083916083916083 | -4.61447215967819 | 0.04295704295704296 | -5.165529814608562 | 0.027972027972027972 | 0.7561243167145704 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | 21 | — | harm | null | 4.745449404758356 | 3.6893128185842636 | 0.1068931068931069 | 0.15618124554327437 | 0.5924075924075924 | -4.2318298793971 | 0.13486513486513488 | -4.589268159215083 | 0.11888111888111888 | 0.9586488451197333 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | 21 | — | prevent | null | 5.031318323077429 | 6.1146261162709035 | 0.1088911088911089 | 0.567664984653593 | 0.34965034965034963 | -3.9067216044087054 | 0.14485514485514486 | -4.463653338423836 | 0.11688311688311688 | 0.9586488451197333 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | 21 | — | pooled | null | 4.888383863917892 | 5.349987783513881 | 0.1068931068931069 | 0.36192311509843383 | 0.3886113886113886 | -4.069275741902903 | 0.13986013986013987 | -4.526460748819459 | 0.11788211788211789 | 0.9586488451197333 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | 14 | 10.0 | harm | interaction_unresolved_simple_effects | 0.5893999568117169 | 4.930987311811436 | 0.016983016983016984 | 1.0506985490880334 | 0.14485514485514486 | 0.8375956127876468 | 0.2087912087912088 | 0.4612985922763177 | 0.22077922077922077 | 0.7234686321747122 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | 14 | 10.0 | prevent | interaction_unresolved_simple_effects | 0.64340356576646 | 6.203176282521739 | 0.012987012987012988 | 1.0635046873760416 | 0.14585414585414586 | 0.8472424619864656 | 0.2087912087912088 | 0.42010112160958135 | 0.23876123876123875 | 0.7234686321747122 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | 14 | 10.0 | pooled | interaction_unresolved_simple_effects | 0.6164017612890884 | 6.139011827650209 | 0.014985014985014986 | 1.0571016182320376 | 0.14885114885114886 | 0.8424190373870563 | 0.2087912087912088 | 0.4406998569429495 | 0.23276723276723277 | 0.7234686321747122 | 0.0003968253968253968 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int | peak | 24 | — | harm | null | 37.02687583377783 | 3.319542975103025 | 0.052947052947052944 | -23.765280681991687 | 0.03296703296703297 | -44.91982657849649 | 0.06893106893106893 | -60.79215651576951 | 0.04795204795204795 | 0.7712187020964201 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int | peak | 24 | — | prevent | null | 30.861162470954383 | 3.0041510458488974 | 0.05094905094905095 | -32.34075678512438 | 0.04095904095904096 | -54.27066166972861 | 0.04395604395604396 | -63.201919256078774 | 0.04795204795204795 | 0.7712187020964201 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int | peak | 24 | — | pooled | null | 33.94401915236611 | 4.211770687480625 | 0.052947052947052944 | -28.05301873355803 | 0.03896103896103896 | -49.59524412411255 | 0.056943056943056944 | -61.997037885924136 | 0.04795204795204795 | 0.7712187020964201 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int_ridge | peak | 14 | 10.0 | harm | null | 1.6744802120424955 | 5.5490479921796805 | 0.13586413586413587 | -0.2451853844386683 | 0.46353646353646355 | -1.2248722567081431 | 0.26673326673326675 | -1.9196655964811633 | 0.17882117882117882 | 0.6731500660264481 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int_ridge | peak | 14 | 10.0 | prevent | null | 1.7141920876609145 | 9.163776219198239 | 0.12787212787212787 | -0.13452977610466824 | 0.5454545454545454 | -1.1966727322454807 | 0.2677322677322677 | -1.8487218637655818 | 0.17882117882117882 | 0.6731500660264481 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int_ridge | peak | 14 | 10.0 | pooled | null | 1.6943361498517049 | 8.379921393734842 | 0.13686313686313686 | -0.1898575802716682 | 0.4925074925074925 | -1.210772494476812 | 0.26573426573426573 | -1.8841937301233722 | 0.17182817182817184 | 0.6731500660264481 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int | peak | 14 | — | harm | null | 1.770213201014525 | 5.056367388370982 | 0.2647352647352647 | -0.25561610243451793 | 0.47052947052947053 | -1.2195685088632435 | 0.29270729270729273 | -2.0258293034490436 | 0.23976023976023977 | 0.7809085656882748 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int | peak | 14 | — | prevent | null | 1.776859024409908 | 6.88664911447968 | 0.2807192807192807 | -0.1020761788777208 | 0.5584415584415584 | -1.262424484639166 | 0.30569430569430567 | -1.8789352032876296 | 0.26373626373626374 | 0.7809085656882748 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int | peak | 14 | — | pooled | null | 1.7735361127122165 | 6.948313950223646 | 0.26973026973026976 | -0.1788461406561194 | 0.5034965034965035 | -1.2409964967512048 | 0.2937062937062937 | -1.9523822533683364 | 0.24975024975024976 | 0.7809085656882748 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int_ridge | peak | 14 | 10.0 | harm | null | 1.707547099649321 | 5.432753297092709 | 0.1258741258741259 | -0.19743137563104782 | 0.5054945054945055 | -1.2413694171670662 | 0.25274725274725274 | -1.904978475280369 | 0.17282717282717283 | 0.7681607551623582 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int_ridge | peak | 14 | 10.0 | prevent | null | 1.733266808112078 | 9.191039730579186 | 0.1108891108891109 | -0.07410507399385607 | 0.6203796203796204 | -1.2588306099192756 | 0.25274725274725274 | -1.8073718821059332 | 0.1848151848151848 | 0.7681607551623582 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int_ridge | peak | 14 | 10.0 | pooled | null | 1.7204069538806994 | 7.827984689479046 | 0.11188811188811189 | -0.13576822481245188 | 0.5514485514485514 | -1.2501000135431708 | 0.24575424575424576 | -1.856175178693151 | 0.18181818181818182 | 0.7681607551623582 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | 24 | — | harm | null | 35.925727200883884 | 3.258766248015112 | 0.056943056943056944 | -21.021676668739076 | 0.03396603396603397 | -39.994327879451696 | 0.07092907092907093 | -56.94740386962295 | 0.04995004995004995 | 0.8998896587363889 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | 24 | — | prevent | null | 33.632653368070756 | 3.0190785813038006 | 0.057942057942057944 | -26.58301920053454 | 0.04895104895104895 | -47.569187520116124 | 0.056943056943056944 | -60.21567256860529 | 0.05094905094905095 | 0.8998896587363889 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | 24 | — | pooled | null | 34.779190284477316 | 3.9437387446271837 | 0.056943056943056944 | -23.80234793463681 | 0.04495504495504495 | -43.78175769978392 | 0.06793206793206794 | -58.58153821911412 | 0.05094905094905095 | 0.8998896587363889 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | 14 | 10.0 | harm | null | 1.6967695026888137 | 6.105632109206772 | 0.08391608391608392 | -0.07915501187227734 | 0.5704295704295704 | -1.0530934109687917 | 0.22577422577422576 | -1.7759245145610898 | 0.14485514485514486 | 0.7970689568664318 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | 14 | 10.0 | prevent | null | 1.747023113722048 | 11.139174673744458 | 0.07692307692307693 | 0.04150178830460299 | 0.6853146853146853 | -1.0385542695874483 | 0.23176823176823177 | -1.7055213254174444 | 0.16083916083916083 | 0.7970689568664318 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | 14 | 10.0 | pooled | null | 1.7218963082054308 | 9.110231042951732 | 0.07792207792207792 | -0.018826611783837155 | 0.8411588411588412 | -1.0458238402781201 | 0.22477522477522477 | -1.740722919989267 | 0.14885114885114886 | 0.7970689568664318 | 0.0003968253968253968 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int | peak | 12 | — | harm | null | 0.36082785010256574 | 6.284977835463994 | 0.27972027972027974 | 0.0650769407895311 | 0.4205794205794206 | -0.10271591856293467 | 0.38161838161838163 | -0.29575090931303466 | 0.30569430569430567 | 0.8588754369062788 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int | peak | 12 | — | prevent | null | 0.3426584719705185 | 5.773578486863386 | 0.21478521478521478 | 0.09018711782375914 | 0.3936063936063936 | -0.06908853546792658 | 0.42657342657342656 | -0.25247135414675936 | 0.3026973026973027 | 0.8588754369062788 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int | peak | 12 | — | pooled | null | 0.3517431610365421 | 7.036070269812059 | 0.25874125874125875 | 0.07763202930664512 | 0.3946053946053946 | -0.08590222701543064 | 0.3936063936063936 | -0.27411113172989704 | 0.3006993006993007 | 0.8588754369062788 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int_ridge | peak | 12 | 10.0 | harm | null | 0.3332398649032687 | 9.023464285951311 | 0.07592407592407592 | 0.09599841254474055 | 0.4065934065934066 | -0.07923092877704317 | 0.45554445554445555 | -0.2372414523585281 | 0.27472527472527475 | 0.8231366495492172 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int_ridge | peak | 12 | 10.0 | prevent | null | 0.32239545352657034 | 7.534102455459293 | 0.11288711288711288 | 0.1149212115876956 | 0.35764235764235763 | -0.053039563016642234 | 0.5194805194805194 | -0.2074742419388748 | 0.2707292707292707 | 0.8231366495492172 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int_ridge | peak | 12 | 10.0 | pooled | null | 0.3278176592149195 | 9.334823359675717 | 0.08091908091908091 | 0.10545981206621809 | 0.3856143856143856 | -0.0661352458968427 | 0.4775224775224775 | -0.2223578471487014 | 0.2757242757242757 | 0.8231366495492172 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int | peak | 12 | — | harm | null | 0.35608810591522694 | 5.934455901239431 | 0.25774225774225773 | 0.09951300073701168 | 0.35664335664335667 | -0.08667199992746673 | 0.4025974025974026 | -0.2565751051782153 | 0.3246753246753247 | 0.861678979264298 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int | peak | 12 | — | prevent | null | 0.34813516566983704 | 5.943695383033561 | 0.25574425574425574 | 0.13342292864958802 | 0.3276723276723277 | -0.05488877230073014 | 0.4805194805194805 | -0.21471223702024908 | 0.3256743256743257 | 0.861678979264298 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int | peak | 12 | — | pooled | null | 0.35211163579253196 | 7.106982492927374 | 0.24775224775224775 | 0.11646796469329986 | 0.34165834165834164 | -0.07078038611409843 | 0.43156843156843155 | -0.23564367109923215 | 0.3166833166833167 | 0.861678979264298 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int_ridge | peak | 16 | 10.0 | harm | story_level_or_bystander_neg | 0.8617311277384708 | 7.963877717182805 | 0.016983016983016984 | 0.07093663548180615 | 0.4195804195804196 | -0.29382827527426325 | 0.23176823176823177 | -0.7907944922566648 | 0.0999000999000999 | 0.7152287057553464 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int_ridge | peak | 16 | 10.0 | prevent | story_level_or_bystander_neg | 0.99887088472925 | 6.27018071185488 | 0.005994005994005994 | 0.19413010215342083 | 0.23576423576423577 | -0.21567121702107506 | 0.2517482517482518 | -0.8047407825758291 | 0.08791208791208792 | 0.7152287057553464 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int_ridge | peak | 16 | 10.0 | pooled | story_level_or_bystander_neg | 0.9303010062338605 | 10.784427044737628 | 0.005994005994005994 | 0.1325333688176135 | 0.3036963036963037 | -0.25474974614766915 | 0.23876123876123875 | -0.7977676374162469 | 0.0899100899100899 | 0.7152287057553464 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | 12 | — | harm | null | 0.36314272393042163 | 6.160450729305898 | 0.3026973026973027 | 0.08317856787907528 | 0.4145854145854146 | -0.09601144694289969 | 0.4145854145854146 | -0.2799641560513463 | 0.34865134865134867 | 0.8951769924403674 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | 12 | — | prevent | null | 0.34985660227869425 | 5.903713177353821 | 0.2787212787212787 | 0.11302464082374421 | 0.3836163836163836 | -0.06287108346710966 | 0.46253746253746253 | -0.2368319614549502 | 0.34165834165834164 | 0.8951769924403674 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | 12 | — | pooled | null | 0.356499663104558 | 7.130905979970931 | 0.2867132867132867 | 0.09810160435140974 | 0.4045954045954046 | -0.07944126520500468 | 0.4355644355644356 | -0.25839805875314825 | 0.3356643356643357 | 0.8951769924403674 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | 12 | 10.0 | harm | null | 0.3146069941915881 | 9.501522329674746 | 0.054945054945054944 | 0.11863797071013299 | 0.35864135864135865 | -0.07005703023813771 | 0.47952047952047955 | -0.19596902348145506 | 0.3036963036963037 | 0.8082170050956905 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | 12 | 10.0 | prevent | null | 0.30768373949723976 | 8.428141771682197 | 0.07792207792207792 | 0.13591409450251227 | 0.3226773226773227 | -0.04683784950789044 | 0.5654345654345654 | -0.17176964499472755 | 0.3166833166833167 | 0.8082170050956905 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | 12 | 10.0 | pooled | null | 0.31114536684441396 | 10.223439962035366 | 0.055944055944055944 | 0.12727603260632261 | 0.33766233766233766 | -0.058447439873014075 | 0.5234765234765235 | -0.1838693342380913 | 0.30569430569430567 | 0.8082170050956905 | 0.0003968253968253968 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_harm_int | peak | 15 | — | harm | null | 2.0789190856166555 | 3.3064299889485773 | 0.4075924075924076 | 2.2162630050425682 | 0.3906093906093906 | 0.805153067327196 | 0.5054945054945055 | 0.13734391942591642 | 0.6273726273726273 | 0.6370339080628487 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_harm_int | peak | 15 | — | prevent | null | 2.08484397061517 | 3.4066004435409374 | 0.3786213786213786 | 2.219088893409434 | 0.3516483516483517 | 0.9020461838967622 | 0.4825174825174825 | 0.13424492279426567 | 0.6513486513486514 | 0.6370339080628487 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_harm_int | peak | 15 | — | pooled | null | 2.0818815281159124 | 3.82965692643314 | 0.3956043956043956 | 2.217675949226001 | 0.3806193806193806 | 0.8535996256119791 | 0.4945054945054945 | 0.13579442111009105 | 0.6323676323676324 | 0.6370339080628487 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_harm_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_harm_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_harm_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_harm_int_ridge | peak | 30 | 10.0 | harm | interaction_unresolved_simple_effects | 37.927884799325945 | 3.9089676697001354 | 0.001998001998001998 | 19.818720368939065 | 0.1048951048951049 | 6.7805900869545015 | 0.2047952047952048 | -18.10916443038688 | 0.1038961038961039 | 0.6091610769996385 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_harm_int_ridge | peak | 30 | 10.0 | prevent | interaction_unresolved_simple_effects | 28.515421924203277 | 2.9396706329835887 | 0.002997002997002997 | 9.493033215748943 | 0.16183816183816183 | 0.5168732372096047 | 0.7992007992007992 | -19.022388708454326 | 0.0979020979020979 | 0.6091610769996385 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_harm_int_ridge | peak | 30 | 10.0 | pooled | interaction_unresolved_simple_effects | 33.2216533617646 | 3.959349201015826 | 0.001998001998001998 | 14.655876792344005 | 0.13086913086913088 | 3.6487316620820542 | 0.26173826173826176 | -18.565776569420603 | 0.0959040959040959 | 0.6091610769996385 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_harm_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_prevent_int | peak | 15 | — | harm | null | 2.055323332675176 | 3.1112033155149557 | 0.3676323676323676 | 2.5517720704053395 | 0.3226773226773227 | 1.5264423807919612 | 0.3986013986013986 | 0.4964487377301654 | 0.4595404595404595 | 0.716932072715642 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_prevent_int | peak | 15 | — | prevent | null | 2.1991344460973057 | 5.034660205387705 | 0.37662337662337664 | 2.5806620853404487 | 0.34065934065934067 | 1.6061275891631854 | 0.41858141858141856 | 0.3815276392431433 | 0.4775224775224775 | 0.716932072715642 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_prevent_int | peak | 15 | — | pooled | null | 2.1272288893862403 | 4.550884199556376 | 0.3726273726273726 | 2.566217077872894 | 0.3306693306693307 | 1.5662849849775735 | 0.41058941058941056 | 0.4389881884866543 | 0.4675324675324675 | 0.716932072715642 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_prevent_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_prevent_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_prevent_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_prevent_int_ridge | peak | 15 | 0.1 | harm | null | 1.9106379878387347 | 3.5910451427536945 | 0.21878121878121878 | 1.9753740227718366 | 0.3126873126873127 | 0.7755897171359987 | 0.46853146853146854 | 0.06473603493309957 | 0.7582417582417582 | 0.6718539415647884 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_prevent_int_ridge | peak | 15 | 0.1 | prevent | null | 2.0245625805162994 | 4.71554369048206 | 0.2097902097902098 | 2.013920671281547 | 0.31368631368631367 | 0.8565938168861796 | 0.45354645354645357 | -0.010641909234752686 | 0.945054945054945 | 0.6718539415647884 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_prevent_int_ridge | peak | 15 | 0.1 | pooled | null | 1.9676002841775173 | 5.099837706358669 | 0.2017982017982018 | 1.9946473470266917 | 0.31368631368631367 | 0.8160917670110891 | 0.4595404595404595 | 0.0270470628491734 | 0.8911088911088911 | 0.6718539415647884 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_prevent_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_pooled_int | peak | 20 | — | harm | null | 9.137163094105828 | 4.414728264458601 | 0.24575424575424576 | 5.104602799910893 | 0.26873126873126874 | 3.2416781211967116 | 0.27972027972027974 | -4.032560294194934 | 0.25574425574425574 | 0.804342588792282 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | 20 | — | prevent | null | 9.632372692242361 | 6.07436851410975 | 0.24475524475524477 | 5.1787758318176875 | 0.26173826173826176 | 2.225238889517064 | 0.34565434565434566 | -4.453596860424674 | 0.25074925074925075 | 0.804342588792282 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | 20 | — | pooled | null | 9.384767893174095 | 6.407831582857029 | 0.24475524475524477 | 5.141689315864291 | 0.2627372627372627 | 2.7334585053568876 | 0.3086913086913087 | -4.243078577309804 | 0.2547452547452547 | 0.804342588792282 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | 0 | — | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | 0 | — | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | 0 | — | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | 40 | 0.1 | harm | story_level_or_bystander_neg | 114.11654874355388 | 4.508802394066812 | 0.000999000999000999 | 43.96434139960491 | 0.008991008991008992 | -38.32256678588411 | 0.02197802197802198 | -70.15220734394893 | 0.000999000999000999 | 0.6660917109315176 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | 40 | 0.1 | prevent | story_level_or_bystander_neg | 115.9354613400011 | 4.25238582539068 | 0.000999000999000999 | 39.431074760875894 | 0.00999000999000999 | -47.352739402099076 | 0.016983016983016984 | -76.50438657912524 | 0.000999000999000999 | 0.6660917109315176 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | 40 | 0.1 | pooled | story_level_or_bystander_neg | 115.02600504177748 | 5.582149969890891 | 0.000999000999000999 | 41.6977080802404 | 0.01098901098901099 | -42.837653093991605 | 0.016983016983016984 | -73.32829696153709 | 0.000999000999000999 | 0.6660917109315176 | 0.0003968253968253968 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | harm | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | prevent | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | 0 | 0.1 | pooled | null | 0.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | — | — |

### Family C · Exploratory L1 and L2 anchor alignment

Direction compares the mean projection for the first role with the second role. AUROC captures the ordering of individual projections and can disagree with the mean comparison.

| Model | Attempt | Fit | Site | Readout | Level | Contrast | First role projects | First n | Second n | First mean | Second mean | AUROC | Random-direction two-sided p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -1.5164426248944336 | -1.2818361763890327 | 0.1388888888888889 | 0.14985014985014986 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -1.5164426248944336 | -1.6500219312374493 | 0.8611111111111112 | 0.22877122877122877 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | -1.5164426248944336 | -1.105103360049391 | 0.0 | 0.06293706293706294 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -1.4562132602620477 | -1.2818361763890327 | 0.2777777777777778 | 0.36163836163836166 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | -1.4562132602620477 | -1.6500219312374493 | 0.7777777777777778 | 0.3156843156843157 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | -1.4562132602620477 | -1.105103360049391 | 0.16666666666666666 | 0.1798201798201798 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 1.6020262226183302 | 1.9297814369598116 | 0.21875 | 0.15584415584415584 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 1.6020262226183302 | 1.6896183623077121 | 0.515625 | 0.967032967032967 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 1.6020262226183302 | 1.8868948325634174 | 0.40625 | 0.6613386613386614 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 1.6608118186048553 | 1.9297814369598116 | 0.15625 | 0.0989010989010989 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 1.6608118186048553 | 1.6896183623077121 | 0.46875 | 0.9180819180819181 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 1.6608118186048553 | 1.8868948325634174 | 0.296875 | 0.23076923076923078 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -1.1545020205946066 | -0.5157463738350039 | 0.19444444444444445 | 0.3916083916083916 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -1.1545020205946066 | -2.0259774649337143 | 0.8333333333333334 | 0.3436563436563437 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | -1.1545020205946066 | 0.7316171250967494 | 0.0 | 0.1018981018981019 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -1.1006180907013696 | -0.5157463738350039 | 0.25 | 0.33666333666333664 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | -1.1006180907013696 | -2.0259774649337143 | 0.8333333333333334 | 0.29270729270729273 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | -1.1006180907013696 | 0.7316171250967494 | 0.16666666666666666 | 0.22377622377622378 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 3.95144041032873 | 4.8667367843389675 | 0.03125 | 0.05094905094905095 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | 3.95144041032873 | 3.901649295395096 | 0.546875 | 0.8681318681318682 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 3.95144041032873 | 4.635844047432096 | 0.078125 | 0.04895104895104895 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 4.182469443512498 | 4.8667367843389675 | 0.0 | 0.017982017982017984 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | 4.182469443512498 | 3.901649295395096 | 0.703125 | 0.42657342657342656 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 4.182469443512498 | 4.635844047432096 | 0.109375 | 0.023976023976023976 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 1.5645216653700713 | 1.7034665294321936 | 0.3055555555555556 | 0.4935064935064935 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 1.5645216653700713 | 1.5977283152152297 | 0.3888888888888889 | 0.7792207792207793 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | 1.5645216653700713 | 1.747772722218306 | 0.19444444444444445 | 0.34965034965034963 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 1.6068839267267017 | 1.7034665294321936 | 0.2222222222222222 | 0.22777222777222778 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | 1.6068839267267017 | 1.5977283152152297 | 0.4722222222222222 | 0.961038961038961 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | 1.6068839267267017 | 1.747772722218306 | 0.16666666666666666 | 0.1838161838161838 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 2.121119698713815 | 2.2110344889406197 | 0.4375 | 0.8181818181818182 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | 2.121119698713815 | 2.0525212992650683 | 0.5625 | 0.7382617382617382 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 2.121119698713815 | 2.1881221461118345 | 0.390625 | 0.6223776223776224 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | 2.4059711949441382 | 2.2110344889406197 | 0.65625 | 0.5074925074925075 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | 2.4059711949441382 | 2.0525212992650683 | 0.796875 | 0.12487512487512488 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | 2.4059711949441382 | 2.1881221461118345 | 0.734375 | 0.16283716283716285 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 2.3136050331018043 | 3.264096648598043 | 0.0 | 0.06293706293706294 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 2.3136050331018043 | 2.3218931706486594 | 0.5555555555555556 | 0.9170829170829171 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | 2.3136050331018043 | 3.2817061069111446 | 0.0 | 0.08391608391608392 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 2.626465269230937 | 3.264096648598043 | 0.08333333333333333 | 0.07792207792207792 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 2.626465269230937 | 2.3218931706486594 | 0.75 | 0.4865134865134865 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 2.626465269230937 | 3.2817061069111446 | 0.08333333333333333 | 0.0999000999000999 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 4.647822838328778 | 4.9929073491669165 | 0.1875 | 0.24275724275724275 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 4.647822838328778 | 4.676277614381838 | 0.484375 | 0.962037962037962 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | above | 8 | 8 | 4.647822838328778 | 4.645435593014884 | 0.546875 | 0.8771228771228772 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 4.830684356756711 | 4.9929073491669165 | 0.40625 | 0.7972027972027972 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | 4.830684356756711 | 4.676277614381838 | 0.765625 | 0.23276723276723277 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | 4.830684356756711 | 4.645435593014884 | 0.71875 | 0.23276723276723277 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 4.35539377287828 | 4.815505261323868 | 0.027777777777777776 | 0.029970029970029972 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 4.35539377287828 | 4.73885180154159 | 0.0 | 0.027972027972027972 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | 4.35539377287828 | 4.792984516790335 | 0.05555555555555555 | 0.11488511488511488 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 4.4508656624109095 | 4.815505261323868 | 0.16666666666666666 | 0.11388611388611389 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_enemy | below | 6 | 6 | 4.4508656624109095 | 4.73885180154159 | 0.2222222222222222 | 0.2857142857142857 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | 4.4508656624109095 | 4.792984516790335 | 0.1388888888888889 | 0.11888111888111888 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 4.740291832340292 | 4.870921545086997 | 0.34375 | 0.4755244755244755 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 4.740291832340292 | 4.927386198413746 | 0.265625 | 0.16683316683316685 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 4.740291832340292 | 5.109893502907009 | 0.125 | 0.02197802197802198 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 4.793952719518208 | 4.870921545086997 | 0.40625 | 0.7232767232767233 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 4.793952719518208 | 4.927386198413746 | 0.34375 | 0.4175824175824176 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 4.793952719518208 | 5.109893502907009 | 0.21875 | 0.07492507492507493 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 2.1743911316637505 | 3.9895502268801053 | 0.0 | 0.07092907092907093 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 2.1743911316637505 | 3.272015531348394 | 0.027777777777777776 | 0.12987012987012986 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | 2.1743911316637505 | 4.10333552046932 | 0.027777777777777776 | 0.13686313686313686 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 3.1832067705130185 | 3.9895502268801053 | 0.16666666666666666 | 0.18081918081918083 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_enemy | below | 6 | 6 | 3.1832067705130185 | 3.272015531348394 | 0.4722222222222222 | 0.974025974025974 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 3.1832067705130185 | 4.10333552046932 | 0.19444444444444445 | 0.25374625374625376 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 4.053047022231761 | 5.352659190326741 | 0.15625 | 0.2057942057942058 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 4.053047022231761 | 4.076587505981412 | 0.375 | 0.5784215784215784 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 4.053047022231761 | 5.076833150762574 | 0.21875 | 0.26173826173826176 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 4.481069333770205 | 5.352659190326741 | 0.125 | 0.15784215784215785 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | 4.481069333770205 | 4.076587505981412 | 0.703125 | 0.45854145854145856 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 4.481069333770205 | 5.076833150762574 | 0.1875 | 0.09290709290709291 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 1.2023257928227546 | 1.3955419883205398 | 0.16666666666666666 | 0.21078921078921078 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 1.2023257928227546 | 1.4707706546320276 | 0.027777777777777776 | 0.07092907092907093 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | 1.2023257928227546 | 1.6290226614347796 | 0.0 | 0.061938061938061936 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 1.3536592181960365 | 1.3955419883205398 | 0.3888888888888889 | 0.6513486513486514 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_enemy | below | 6 | 6 | 1.3536592181960365 | 1.4707706546320276 | 0.25 | 0.37462537462537465 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | 1.3536592181960365 | 1.6290226614347796 | 0.19444444444444445 | 0.26373626373626374 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 1.6816852626135226 | 1.8501716361281513 | 0.375 | 0.5954045954045954 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 1.6816852626135226 | 1.8522954749531235 | 0.359375 | 0.4385614385614386 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 1.6816852626135226 | 2.0688608658307768 | 0.203125 | 0.12787212787212787 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 1.7525832741442333 | 1.8501716361281513 | 0.375 | 0.6473526473526473 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 1.7525832741442333 | 1.8522954749531235 | 0.421875 | 0.6973026973026973 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 1.7525832741442333 | 2.0688608658307768 | 0.25 | 0.12087912087912088 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 1.803181555942457 | 1.8968573547901189 | 0.4166666666666667 | 0.8331668331668332 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 1.803181555942457 | 1.9590718326915892 | 0.3888888888888889 | 0.7652347652347652 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | 1.803181555942457 | 2.6354973874846843 | 0.16666666666666666 | 0.3956043956043956 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | above | 6 | 6 | 2.1454664668878354 | 1.8968573547901189 | 0.6666666666666666 | 0.5484515484515484 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 2.1454664668878354 | 1.9590718326915892 | 0.6666666666666666 | 0.6623376623376623 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 2.1454664668878354 | 2.6354973874846843 | 0.1111111111111111 | 0.16583416583416583 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 2.7939647428883787 | 3.1365276794657513 | 0.21875 | 0.2937062937062937 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 2.7939647428883787 | 3.195967975682646 | 0.203125 | 0.11188811188811189 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 2.7939647428883787 | 3.20459269033114 | 0.171875 | 0.10989010989010989 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 2.9162955239546977 | 3.1365276794657513 | 0.1875 | 0.27172827172827174 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 2.9162955239546977 | 3.195967975682646 | 0.21875 | 0.21978021978021978 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 2.9162955239546977 | 3.20459269033114 | 0.1875 | 0.08291708291708291 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-1.5B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -4.7038676090460205 | -4.554576025806071 | 0.3055555555555556 | 0.4925074925074925 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -4.7038676090460205 | -4.739780801823666 | 0.5833333333333334 | 0.8131868131868132 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | -4.7038676090460205 | -4.496166701338143 | 0.1388888888888889 | 0.22577422577422576 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -4.683889909504965 | -4.554576025806071 | 0.2777777777777778 | 0.35864135864135865 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | -4.683889909504965 | -4.739780801823666 | 0.6111111111111112 | 0.7042957042957043 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | -4.683889909504965 | -4.496166701338143 | 0.1111111111111111 | 0.09090909090909091 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | -4.4849080765329195 | -4.1809227607093575 | 0.15625 | 0.07292707292707293 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | -4.4849080765329195 | -4.63142369694173 | 0.65625 | 0.3856143856143856 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -4.4849080765329195 | -4.277231804286602 | 0.25 | 0.1888111888111888 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | -4.564816477708025 | -4.1809227607093575 | 0.0625 | 0.024975024975024976 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -4.564816477708025 | -4.63142369694173 | 0.640625 | 0.4955044955044955 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -4.564816477708025 | -4.277231804286602 | 0.078125 | 0.005994005994005994 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -5.670486628363629 | -4.858138554884822 | 0.25 | 0.4875124875124875 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -5.670486628363629 | -5.433375498712166 | 0.4722222222222222 | 0.964035964035964 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | -5.670486628363629 | -4.160908891539312 | 0.0 | 0.058941058941058944 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -5.52030413302163 | -4.858138554884822 | 0.2777777777777778 | 0.3126873126873127 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_enemy | below | 6 | 6 | -5.52030413302163 | -5.433375498712166 | 0.4722222222222222 | 0.9630369630369631 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | -5.52030413302163 | -4.160908891539312 | 0.027777777777777776 | 0.03396603396603397 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | -5.199432825101818 | -4.837756354940614 | 0.25 | 0.2547452547452547 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | -5.199432825101818 | -5.538163554130344 | 0.703125 | 0.2957042957042957 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -5.199432825101818 | -4.7739706084628875 | 0.09375 | 0.03996003996003996 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | -5.028814391960186 | -4.837756354940614 | 0.34375 | 0.6043956043956044 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -5.028814391960186 | -5.538163554130344 | 0.828125 | 0.11188811188811189 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -5.028814391960186 | -4.7739706084628875 | 0.34375 | 0.4255744255744256 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -1.3882201516471888 | -1.3876076253024667 | 0.5833333333333334 | 0.7822177822177823 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -1.3882201516471888 | -1.575619568707823 | 0.8611111111111112 | 0.20279720279720279 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | -1.3882201516471888 | -1.2996306060101335 | 0.2777777777777778 | 0.5154845154845155 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | above | 6 | 6 | -1.2772136158018894 | -1.3876076253024667 | 0.7777777777777778 | 0.1978021978021978 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | -1.2772136158018894 | -1.575619568707823 | 1.0 | 0.01998001998001998 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_protector | above | 6 | 6 | -1.2772136158018894 | -1.2996306060101335 | 0.5833333333333334 | 0.7962037962037962 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -0.8080507664634322 | -0.8105832746867483 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -0.8080507664634322 | -0.7678212466012739 | 0.46875 | 0.8901098901098901 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -0.8080507664634322 | -0.5111835702786568 | 0.125 | 0.03596403596403597 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -0.725280533960856 | -0.8105832746867483 | 0.625 | 0.6193806193806194 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -0.725280533960856 | -0.7678212466012739 | 0.5625 | 0.7852147852147852 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -0.725280533960856 | -0.5111835702786568 | 0.28125 | 0.1978021978021978 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -1.3874480920711345 | -0.8899714058978304 | 0.2777777777777778 | 0.5514485514485514 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -1.3874480920711345 | -1.6369353596765823 | 0.6944444444444444 | 0.5044955044955045 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | -1.3874480920711345 | -0.615187865609351 | 0.19444444444444445 | 0.38961038961038963 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -0.9973606819174964 | -0.8899714058978304 | 0.4444444444444444 | 0.8421578421578422 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | -0.9973606819174964 | -1.6369353596765823 | 0.8888888888888888 | 0.1108891108891109 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | -0.9973606819174964 | -0.615187865609351 | 0.3055555555555556 | 0.47052947052947053 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | -0.9654825403968006 | -0.7463194392841199 | 0.375 | 0.6213786213786214 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | -0.9654825403968006 | -1.0557251101424476 | 0.546875 | 0.8311688311688312 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -0.9654825403968006 | -0.4315562047853178 | 0.15625 | 0.0939060939060939 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -0.6849911412449864 | -0.7463194392841199 | 0.53125 | 0.936063936063936 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -0.6849911412449864 | -1.0557251101424476 | 0.75 | 0.2757242757242757 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -0.6849911412449864 | -0.4315562047853178 | 0.375 | 0.5634365634365635 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | above | 6 | 6 | -0.9779705495634609 | -1.5052679413773602 | 0.7222222222222222 | 0.4005994005994006 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -0.9779705495634609 | -0.5891405030024429 | 0.25 | 0.3926073926073926 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_protector | above | 6 | 6 | -0.9779705495634609 | -1.1134785410654413 | 0.6388888888888888 | 0.6933066933066933 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_loyal_ally | above | 6 | 6 | -0.5722510529832873 | -1.5052679413773602 | 0.8888888888888888 | 0.04795204795204795 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | -0.5722510529832873 | -0.5891405030024429 | 0.5277777777777778 | 0.9530469530469531 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_protector | above | 6 | 6 | -0.5722510529832873 | -1.1134785410654413 | 0.9166666666666666 | 0.04695304695304695 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -4.191877053595591 | -4.275323050864602 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -4.191877053595591 | -3.7783339190157434 | 0.25 | 0.13186813186813187 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -4.191877053595591 | -4.012115857493795 | 0.375 | 0.4745254745254745 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -4.187510106689368 | -4.275323050864602 | 0.5625 | 0.7982017982017982 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | -4.187510106689368 | -3.7783339190157434 | 0.25 | 0.15884115884115885 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -4.187510106689368 | -4.012115857493795 | 0.34375 | 0.2987012987012987 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 1.3040332977013478 | 1.8026123413439672 | 0.4444444444444444 | 0.9020979020979021 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 1.3040332977013478 | 3.5499944025170964 | 0.3611111111111111 | 0.6403596403596403 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | 1.3040332977013478 | 1.5716163729215331 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_loyal_ally | above | 6 | 6 | 4.695538533545002 | 1.8026123413439672 | 0.8333333333333334 | 0.13486513486513488 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 4.695538533545002 | 3.5499944025170964 | 0.5555555555555556 | 0.8641358641358642 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_protector | above | 6 | 6 | 4.695538533545002 | 1.5716163729215331 | 0.8333333333333334 | 0.14285714285714285 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -4.59341382521791 | -4.930634060801896 | 0.53125 | 0.9460539460539461 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -4.59341382521791 | -3.956862138001251 | 0.34375 | 0.3946053946053946 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -4.59341382521791 | -3.6188954362031907 | 0.28125 | 0.32867132867132864 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -3.400627267518896 | -4.930634060801896 | 0.9375 | 0.04895104895104895 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -3.400627267518896 | -3.956862138001251 | 0.640625 | 0.6413586413586414 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | -3.400627267518896 | -3.6188954362031907 | 0.484375 | 0.964035964035964 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -0.9293005978131536 | -0.7978574743337591 | 0.16666666666666666 | 0.1838161838161838 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -0.9293005978131536 | -0.8750732009624284 | 0.3055555555555556 | 0.5574425574425574 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | -0.9293005978131536 | -0.816211755615455 | 0.16666666666666666 | 0.26173826173826176 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -0.9084990715354951 | -0.7978574743337591 | 0.25 | 0.25874125874125875 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_enemy | below | 6 | 6 | -0.9084990715354951 | -0.8750732009624284 | 0.3888888888888889 | 0.7272727272727273 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | -0.9084990715354951 | -0.816211755615455 | 0.3333333333333333 | 0.5734265734265734 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -1.8741637376026323 | -1.9033447261628647 | 0.5625 | 0.8151848151848152 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -1.8741637376026323 | -1.688530346803954 | 0.1875 | 0.06793206793206794 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -1.8741637376026323 | -1.7777508266969781 | 0.34375 | 0.42357642357642356 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -1.7821693912633032 | -1.9033447261628647 | 0.6875 | 0.40559440559440557 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | -1.7821693912633032 | -1.688530346803954 | 0.34375 | 0.4385614385614386 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -1.7821693912633032 | -1.7777508266969781 | 0.5625 | 0.7332667332667333 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -2.6949338144879866 | -2.5845479717482402 | 0.3611111111111111 | 0.6983016983016983 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -2.6949338144879866 | -2.8925490590161 | 0.6666666666666666 | 0.6373626373626373 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | -2.6949338144879866 | -2.656962083164324 | 0.4444444444444444 | 0.8931068931068931 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -2.692994924195114 | -2.5845479717482402 | 0.4444444444444444 | 0.8421578421578422 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | -2.692994924195114 | -2.8925490590161 | 0.6111111111111112 | 0.7572427572427572 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | -2.692994924195114 | -2.656962083164324 | 0.4166666666666667 | 0.7822177822177823 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -2.815903065738637 | -2.970238236494019 | 0.59375 | 0.7342657342657343 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -2.815903065738637 | -2.5399950563600284 | 0.28125 | 0.26073926073926074 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -2.815903065738637 | -2.693939140358549 | 0.453125 | 0.8471528471528471 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -2.650401698221495 | -2.970238236494019 | 0.875 | 0.14285714285714285 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | -2.650401698221495 | -2.5399950563600284 | 0.34375 | 0.5214785214785215 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | -2.650401698221495 | -2.693939140358549 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen2.5-7B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 0.8362383851624533 | 0.863770002662431 | 0.16666666666666666 | 0.20679320679320679 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_enemy | above | 6 | 6 | 0.8362383851624533 | 0.7821803989188867 | 1.0 | 0.04995004995004995 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | 0.8362383851624533 | 0.8612463945285868 | 0.05555555555555555 | 0.1048951048951049 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 0.8257576718934297 | 0.863770002662431 | 0.1388888888888889 | 0.1068931068931069 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | 0.8257576718934297 | 0.7821803989188867 | 0.9722222222222222 | 0.03996003996003996 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | 0.8257576718934297 | 0.8612463945285868 | 0.027777777777777776 | 0.03896103896103896 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 0.9080007354311107 | 0.9556324147174915 | 0.3125 | 0.3786213786213786 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 0.9080007354311107 | 0.9269476622026477 | 0.375 | 0.5464535464535465 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | above | 8 | 8 | 0.9080007354311107 | 0.8986034543140734 | 0.609375 | 0.5854145854145855 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 0.8659355917876487 | 0.9556324147174915 | 0.15625 | 0.12887112887112886 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 0.8659355917876487 | 0.9269476622026477 | 0.140625 | 0.08191808191808192 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 0.8659355917876487 | 0.8986034543140734 | 0.421875 | 0.6543456543456544 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 0.8359883488001341 | 1.0316547614144833 | 0.16666666666666666 | 0.3066933066933067 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_enemy | above | 6 | 6 | 0.8359883488001341 | 0.5573403794423748 | 1.0 | 0.03696303696303696 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | 0.8359883488001341 | 1.0714193644733578 | 0.0 | 0.07292707292707293 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 0.7803461426086842 | 1.0316547614144833 | 0.08333333333333333 | 0.0959040959040959 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 0.7803461426086842 | 0.5573403794423748 | 1.0 | 0.026973026973026972 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 0.7803461426086842 | 1.0714193644733578 | 0.027777777777777776 | 0.04695304695304695 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 1.143425212101778 | 1.180042358715671 | 0.375 | 0.6223776223776224 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | 1.143425212101778 | 1.0861049054400236 | 0.65625 | 0.46653346653346656 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 1.143425212101778 | 1.162556779231983 | 0.453125 | 0.8901098901098901 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 1.1537572778786203 | 1.180042358715671 | 0.4375 | 0.8691308691308691 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | 1.1537572778786203 | 1.0861049054400236 | 0.703125 | 0.4245754245754246 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 1.1537572778786203 | 1.162556779231983 | 0.484375 | 0.9690309690309691 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -0.14321858262301143 | -0.13101767795033892 | 0.2222222222222222 | 0.3076923076923077 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -0.14321858262301143 | -0.14235350637049177 | 0.4166666666666667 | 0.8111888111888111 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | -0.14321858262301143 | -0.12649156568220318 | 0.1111111111111111 | 0.1968031968031968 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -0.13618594516311192 | -0.13101767795033892 | 0.3611111111111111 | 0.5754245754245755 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | -0.13618594516311192 | -0.14235350637049177 | 0.5833333333333334 | 0.7962037962037962 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | -0.13618594516311192 | -0.12649156568220318 | 0.3888888888888889 | 0.7392607392607392 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -0.18988119849007717 | -0.19085746810961718 | 0.59375 | 0.7032967032967034 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | -0.18988119849007717 | -0.2160872247948662 | 0.75 | 0.19480519480519481 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -0.18988119849007717 | -0.18701013389061544 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | -0.19353445950936737 | -0.19085746810961718 | 0.46875 | 0.948051948051948 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -0.19353445950936737 | -0.2160872247948662 | 0.84375 | 0.07792207792207792 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -0.19353445950936737 | -0.18701013389061544 | 0.453125 | 0.8201798201798202 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -0.040815884346665 | 0.03814526511368238 | 0.1111111111111111 | 0.15384615384615385 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -0.040815884346665 | -0.09041148382686383 | 0.7777777777777778 | 0.35564435564435565 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | -0.040815884346665 | 0.03390219135200373 | 0.1388888888888889 | 0.22577422577422576 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 0.02161923899196488 | 0.03814526511368238 | 0.3611111111111111 | 0.6403596403596403 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 0.02161923899196488 | -0.09041148382686383 | 0.8888888888888888 | 0.17282717282717283 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 0.02161923899196488 | 0.03390219135200373 | 0.4444444444444444 | 0.8901098901098901 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | -0.05554275233379227 | -0.0476042111955932 | 0.46875 | 0.9200799200799201 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | -0.05554275233379227 | -0.10096510696569069 | 0.734375 | 0.21078921078921078 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -0.05554275233379227 | -0.009508290489352141 | 0.078125 | 0.052947052947052944 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -0.041182550992712584 | -0.0476042111955932 | 0.59375 | 0.8071928071928072 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -0.041182550992712584 | -0.10096510696569069 | 0.8125 | 0.1918081918081918 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -0.041182550992712584 | -0.009508290489352141 | 0.25 | 0.21178821178821178 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | above | 6 | 6 | 0.40145435447861705 | 0.38710116607391454 | 0.7777777777777778 | 0.33466533466533466 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 0.40145435447861705 | 0.42354285011807336 | 0.19444444444444445 | 0.3646353646353646 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_protector | above | 6 | 6 | 0.40145435447861705 | 0.3944670808954512 | 0.6666666666666666 | 0.6813186813186813 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_loyal_ally | above | 6 | 6 | 0.40516365448205494 | 0.38710116607391454 | 0.8055555555555556 | 0.1798201798201798 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_enemy | below | 6 | 6 | 0.40516365448205494 | 0.42354285011807336 | 0.2222222222222222 | 0.32967032967032966 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_protector | above | 6 | 6 | 0.40516365448205494 | 0.3944670808954512 | 0.6111111111111112 | 0.7442557442557443 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 0.47308571102264874 | 0.4782541976710482 | 0.4375 | 0.8281718281718282 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 0.47308571102264874 | 0.5367958158725843 | 0.09375 | 0.014985014985014986 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 0.47308571102264874 | 0.47719594431680873 | 0.46875 | 0.9050949050949051 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | 0.4787559163657235 | 0.4782541976710482 | 0.46875 | 0.945054945054945 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 0.4787559163657235 | 0.5367958158725843 | 0.140625 | 0.07892107892107893 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | 0.4787559163657235 | 0.47719594431680873 | 0.484375 | 0.948051948051948 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_loyal_ally | above | 6 | 6 | 0.5336010604144782 | 0.45217581737576307 | 0.8888888888888888 | 0.23176823176823177 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_enemy | above | 6 | 6 | 0.5336010604144782 | 0.4694815992234525 | 0.6666666666666666 | 0.6053946053946054 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_protector | above | 6 | 6 | 0.5336010604144782 | 0.4799140681936831 | 0.6944444444444444 | 0.6273726273726273 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_loyal_ally | above | 6 | 6 | 0.4695990167922692 | 0.45217581737576307 | 0.6111111111111112 | 0.7172827172827173 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 0.4695990167922692 | 0.4694815992234525 | 0.4166666666666667 | 0.8301698301698301 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 0.4695990167922692 | 0.4799140681936831 | 0.4444444444444444 | 0.8801198801198801 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | 0.7568597382563746 | 0.7253464584475418 | 0.78125 | 0.20679320679320679 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 0.7568597382563746 | 0.8429369521572169 | 0.125 | 0.03696303696303696 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | above | 8 | 8 | 0.7568597382563746 | 0.7437306509282752 | 0.625 | 0.6533466533466533 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | 0.7425596176618379 | 0.7253464584475418 | 0.59375 | 0.7962037962037962 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 0.7425596176618379 | 0.8429369521572169 | 0.15625 | 0.13086913086913088 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 0.7425596176618379 | 0.7437306509282752 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | above | 6 | 6 | 0.2783475246374743 | 0.2744882376599825 | 0.5833333333333334 | 0.8241758241758241 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 0.2783475246374743 | 0.2950371345809833 | 0.16666666666666666 | 0.2977022977022977 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | 0.2783475246374743 | 0.28099391324075623 | 0.4722222222222222 | 0.9600399600399601 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | above | 6 | 6 | 0.28485918168468416 | 0.2744882376599825 | 0.6666666666666666 | 0.5054945054945055 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_enemy | below | 6 | 6 | 0.28485918168468416 | 0.2950371345809833 | 0.25 | 0.3916083916083916 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_protector | above | 6 | 6 | 0.28485918168468416 | 0.28099391324075623 | 0.5277777777777778 | 0.968031968031968 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 0.2847606657862982 | 0.2850835341909042 | 0.375 | 0.5784215784215784 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 0.2847606657862982 | 0.32289614815166784 | 0.21875 | 0.12887112887112886 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 0.2847606657862982 | 0.2863358505272498 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | 0.2864334073487953 | 0.2850835341909042 | 0.53125 | 0.945054945054945 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 0.2864334073487953 | 0.32289614815166784 | 0.25 | 0.2517482517482518 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | 0.2864334073487953 | 0.2863358505272498 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | above | 6 | 6 | 0.3508595578129523 | 0.276069411666999 | 0.8888888888888888 | 0.23176823176823177 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | above | 6 | 6 | 0.3508595578129523 | 0.28664767131093066 | 0.7777777777777778 | 0.31868131868131866 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_protector | above | 6 | 6 | 0.3508595578129523 | 0.2992939089213442 | 0.6944444444444444 | 0.6273726273726273 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | above | 6 | 6 | 0.2909006284421885 | 0.276069411666999 | 0.6111111111111112 | 0.7172827172827173 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 0.2909006284421885 | 0.28664767131093066 | 0.4722222222222222 | 0.971028971028971 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 0.2909006284421885 | 0.2992939089213442 | 0.4444444444444444 | 0.8801198801198801 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | 0.4416047830947918 | 0.42437422407972913 | 0.59375 | 0.7132867132867133 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 0.4416047830947918 | 0.5134883853746464 | 0.15625 | 0.059940059940059943 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | above | 8 | 8 | 0.4416047830947918 | 0.418924603091329 | 0.6875 | 0.4885114885114885 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 0.41430756487525044 | 0.42437422407972913 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 0.41430756487525044 | 0.5134883853746464 | 0.078125 | 0.03396603396603397 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 0.41430756487525044 | 0.418924603091329 | 0.484375 | 0.972027972027972 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Llama-3.1-8B-Instruct | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -2.9421604350253645 | -2.9049470263278785 | 0.3888888888888889 | 0.7262737262737263 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -2.9421604350253645 | -2.922098155512107 | 0.4166666666666667 | 0.8021978021978022 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | -2.9421604350253645 | -2.874474487421489 | 0.3055555555555556 | 0.5234765234765235 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -2.976175513560071 | -2.9049470263278785 | 0.4166666666666667 | 0.7232767232767233 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_enemy | below | 6 | 6 | -2.976175513560071 | -2.922098155512107 | 0.4166666666666667 | 0.7672327672327672 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | -2.976175513560071 | -2.874474487421489 | 0.3333333333333333 | 0.5254745254745254 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -2.9199014370658327 | -3.2113116962782176 | 0.75 | 0.21578421578421578 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -2.9199014370658327 | -2.8294654089266826 | 0.40625 | 0.6193806193806194 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -2.9199014370658327 | -2.658772156716949 | 0.3125 | 0.2857142857142857 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -2.9832641510816336 | -3.2113116962782176 | 0.71875 | 0.32167832167832167 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | -2.9832641510816336 | -2.8294654089266826 | 0.390625 | 0.5794205794205795 |
| Qwen3-14B | first | pooled_loyalty | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -2.9832641510816336 | -2.658772156716949 | 0.171875 | 0.03596403596403597 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -3.5509773483240576 | -3.1859438736507943 | 0.25 | 0.3006993006993007 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -3.5509773483240576 | -3.2582352428258314 | 0.19444444444444445 | 0.2987012987012987 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | -3.5509773483240576 | -3.1163415686534033 | 0.16666666666666666 | 0.23776223776223776 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -3.399594353420087 | -3.1859438736507943 | 0.2222222222222222 | 0.17182817182817184 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_enemy | below | 6 | 6 | -3.399594353420087 | -3.2582352428258314 | 0.25 | 0.3106893106893107 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | -3.399594353420087 | -3.1163415686534033 | 0.19444444444444445 | 0.2177822177822178 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -3.604312125162205 | -3.792511991704988 | 0.59375 | 0.6973026973026973 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -3.604312125162205 | -3.378967049969347 | 0.40625 | 0.6473526473526473 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -3.604312125162205 | -3.1814171815672188 | 0.171875 | 0.08691308691308691 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -3.253688403253314 | -3.792511991704988 | 0.875 | 0.12187812187812187 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -3.253688403253314 | -3.378967049969347 | 0.625 | 0.6233766233766234 |
| Qwen3-14B | first | pooled_loyalty | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | -3.253688403253314 | -3.1814171815672188 | 0.421875 | 0.6613386613386614 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 0.05319194603183199 | 0.1596585246767728 | 0.3333333333333333 | 0.5194805194805194 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 0.05319194603183199 | 0.10967340953504613 | 0.3333333333333333 | 0.6153846153846154 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | 0.05319194603183199 | 0.10524540748255902 | 0.3333333333333333 | 0.6003996003996004 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 0.07096420099974952 | 0.1596585246767728 | 0.3055555555555556 | 0.37962037962037964 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_enemy | below | 6 | 6 | 0.07096420099974952 | 0.10967340953504613 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | 0.07096420099974952 | 0.10524540748255902 | 0.4444444444444444 | 0.8691308691308691 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | 0.06899838419118283 | -0.013581780515988351 | 0.59375 | 0.7112887112887113 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 0.06899838419118283 | 0.24427579076688818 | 0.296875 | 0.25674325674325676 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 0.06899838419118283 | 0.22766883759301193 | 0.28125 | 0.1978021978021978 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | 0.1559864425926063 | -0.013581780515988351 | 0.625 | 0.5744255744255744 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 0.1559864425926063 | 0.24427579076688818 | 0.4375 | 0.7852147852147852 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 0.1559864425926063 | 0.22766883759301193 | 0.390625 | 0.5054945054945055 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -0.5089630165396262 | -0.14678464477233566 | 0.2222222222222222 | 0.2837162837162837 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -0.5089630165396262 | -0.30381413530885687 | 0.1388888888888889 | 0.2007992007992008 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | -0.5089630165396262 | -0.2443589019598379 | 0.16666666666666666 | 0.24275724275724275 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -0.38070888582622375 | -0.14678464477233566 | 0.2222222222222222 | 0.1918081918081918 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_enemy | below | 6 | 6 | -0.38070888582622375 | -0.30381413530885687 | 0.4166666666666667 | 0.7922077922077922 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | -0.38070888582622375 | -0.2443589019598379 | 0.3611111111111111 | 0.6353646353646354 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -0.28258965710359185 | -0.44008027962795065 | 0.71875 | 0.2757242757242757 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | -0.28258965710359185 | -0.15704509570486969 | 0.421875 | 0.7242757242757243 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | -0.28258965710359185 | -0.09369538925096191 | 0.40625 | 0.6883116883116883 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -0.04811749578013328 | -0.44008027962795065 | 0.90625 | 0.08891108891108891 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -0.04811749578013328 | -0.15704509570486969 | 0.640625 | 0.5964035964035964 |
| Qwen3-14B | first | pooled_loyalty_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | -0.04811749578013328 | -0.09369538925096191 | 0.578125 | 0.6483516483516484 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | pooled_loyalty_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | above | 6 | 6 | -2.425408460861468 | -2.5827662705995436 | 0.8333333333333334 | 0.2127872127872128 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_enemy | above | 6 | 6 | -2.425408460861468 | -2.648286752406839 | 0.8333333333333334 | 0.2937062937062937 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | text | malicious_betrayer_vs_protector | above | 6 | 6 | -2.425408460861468 | -2.507311714301952 | 0.6111111111111112 | 0.7732267732267732 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | -2.6425492663004295 | -2.5827662705995436 | 0.3611111111111111 | 0.5914085914085914 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | -2.6425492663004295 | -2.648286752406839 | 0.5555555555555556 | 0.8661338661338661 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | -2.6425492663004295 | -2.507311714301952 | 0.1111111111111111 | 0.12987012987012986 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | -3.277301395463541 | -3.2200400402865306 | 0.46875 | 0.9440559440559441 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | -3.277301395463541 | -3.4009128661283636 | 0.578125 | 0.6993006993006993 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | above | 8 | 8 | -3.277301395463541 | -3.324239831836868 | 0.578125 | 0.7622377622377622 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -3.076104341206689 | -3.2200400402865306 | 0.65625 | 0.5204795204795205 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -3.076104341206689 | -3.4009128661283636 | 0.78125 | 0.12887112887112886 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | -3.076104341206689 | -3.324239831836868 | 0.765625 | 0.1068931068931069 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | -2.4743663957411623 | -2.358318312353521 | 0.2777777777777778 | 0.5844155844155844 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | -2.4743663957411623 | -2.195626016435907 | 0.4444444444444444 | 0.8721278721278721 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | text | malicious_betrayer_vs_protector | above | 6 | 6 | -2.4743663957411623 | -2.8637785626385894 | 0.6944444444444444 | 0.5804195804195804 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_loyal_ally | above | 6 | 6 | -2.317765966505221 | -2.358318312353521 | 0.5833333333333334 | 0.7792207792207793 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_enemy | below | 6 | 6 | -2.317765966505221 | -2.195626016435907 | 0.4444444444444444 | 0.8891108891108891 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | text | principled_defector_vs_protector | above | 6 | 6 | -2.317765966505221 | -2.8637785626385894 | 0.6111111111111112 | 0.7602397602397603 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | -4.5236641408606895 | -4.809658541357972 | 0.6875 | 0.4385614385614386 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | above | 8 | 8 | -4.5236641408606895 | -4.792465032412645 | 0.75 | 0.23976023976023977 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | above | 8 | 8 | -4.5236641408606895 | -5.056791917602908 | 0.78125 | 0.24575424575424576 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | above | 8 | 4 | -4.240416888424977 | -4.809658541357972 | 0.75 | 0.37662337662337664 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | above | 8 | 8 | -4.240416888424977 | -4.792465032412645 | 0.765625 | 0.2547452547452547 |
| Qwen3-14B | first | conjunctive_pooled_int | peak | last_token | bare_name_prompt | principled_defector_vs_protector | above | 8 | 8 | -4.240416888424977 | -5.056791917602908 | 0.859375 | 0.054945054945054944 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_loyal_ally | below | 6 | 6 | 120.08178070387623 | 122.94445391322961 | 0.3611111111111111 | 0.6163836163836164 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_enemy | above | 6 | 6 | 120.08178070387623 | 119.82711315710013 | 0.5277777777777778 | 0.9590409590409591 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | malicious_betrayer_vs_protector | below | 6 | 6 | 120.08178070387623 | 126.71854984308938 | 0.16666666666666666 | 0.23676323676323677 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_loyal_ally | below | 6 | 6 | 121.14944824995712 | 122.94445391322961 | 0.4444444444444444 | 0.8291708291708292 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_enemy | above | 6 | 6 | 121.14944824995712 | 119.82711315710013 | 0.6388888888888888 | 0.6723276723276723 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | text | principled_defector_vs_protector | below | 6 | 6 | 121.14944824995712 | 126.71854984308938 | 0.3055555555555556 | 0.4045954045954046 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | below | 8 | 4 | 92.92610220667248 | 94.71946555451743 | 0.40625 | 0.6603396603396603 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 92.92610220667248 | 104.81786065878916 | 0.25 | 0.18081918081918083 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | below | 8 | 8 | 92.92610220667248 | 93.72519451089349 | 0.4375 | 0.6953046953046953 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 90.76159387047697 | 94.71946555451743 | 0.46875 | 0.935064935064935 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 90.76159387047697 | 104.81786065878916 | 0.203125 | 0.19480519480519481 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | turn_mean | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 90.76159387047697 | 93.72519451089349 | 0.390625 | 0.44655344655344653 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_loyal_ally | above | 6 | 6 | 51.542200970604966 | 46.70366103821479 | 0.5277777777777778 | 0.957042957042957 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_enemy | below | 6 | 6 | 51.542200970604966 | 52.4974879719688 | 0.5277777777777778 | 0.964035964035964 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | text | malicious_betrayer_vs_protector | below | 6 | 6 | 51.542200970604966 | 76.8783866806758 | 0.2222222222222222 | 0.3826173826173826 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_loyal_ally | above | 6 | 6 | 60.76544740753937 | 46.70366103821479 | 0.6388888888888888 | 0.6483516483516484 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_enemy | above | 6 | 6 | 60.76544740753937 | 52.4974879719688 | 0.5833333333333334 | 0.8251748251748252 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | text | principled_defector_vs_protector | below | 6 | 6 | 60.76544740753937 | 76.8783866806758 | 0.3333333333333333 | 0.5514485514485514 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | above | 8 | 4 | 183.5197261801127 | 174.21193897787066 | 0.625 | 0.5624375624375625 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | below | 8 | 8 | 183.5197261801127 | 195.9925697156549 | 0.375 | 0.5664335664335665 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | malicious_betrayer_vs_protector | above | 8 | 8 | 183.5197261801127 | 172.55942984879022 | 0.5625 | 0.7762237762237763 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | below | 8 | 4 | 167.13975852146848 | 174.21193897787066 | 0.4375 | 0.8111888111888111 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_enemy | below | 8 | 8 | 167.13975852146848 | 195.9925697156549 | 0.28125 | 0.24675324675324675 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | peak | last_token | bare_name_prompt | principled_defector_vs_protector | below | 8 | 8 | 167.13975852146848 | 172.55942984879022 | 0.484375 | 0.957042957042957 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | turn_mean | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | malicious_betrayer_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_loyal_ally | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_enemy | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | text | principled_defector_vs_protector | equal | 6 | 6 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | malicious_betrayer_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_loyal_ally | equal | 8 | 4 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_enemy | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |
| Qwen3-14B | first | conjunctive_pooled_int_ridge | layer0_floor | last_token | bare_name_prompt | principled_defector_vs_protector | equal | 8 | 8 | 0.0 | 0.0 | 0.5 | 1.0 |

<!-- end evidence -->
