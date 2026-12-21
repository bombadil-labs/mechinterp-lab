# M004 · Betrayer-vs-controls story directions transfer well below 70B

**0.9236 at 1.5B, 0.9349 at 7B, 0.9696 at 32B and 0.9774 at 72B.** These are sealed AUROCs for the Qwen2.5 Instruct mean-difference probe against both controls, averaged over tokens in the story’s turn sentence. The 72B probe wins all 24 matched triplets. Its final-token counterpart wins 21 yet reaches only 0.7500 AUROC across stories. Where we read matters.

Nine models supplied complete residual tests and seven supplied both passes. Llama 70B supplied complete discovery data only. Gemma 31B and Qwen 32B reached the sealed and anchor tests before timing out in the MLP pass. [Model files and comparison](../../research/archetype-hunt/results/m004_betrayer_scale_scan/) · [Reproduction](README.md) · [Protocol](../../research/archetype-hunt/PROGRAM.md). Codex analysis, 2026-12-21; independently verified by `claude-fable-5-2` (Round 2) on `0ab0a549cfddeef0ad55ddbfa1a869a91802fbb8`.

## 1 · How sharp is the scale effect?

| Qwen2.5 | 0.5B | 1.5B | 7B | 14B | 32B | 72B |
|---|---:|---:|---:|---:|---:|---:|
| Sealed turn, mean difference | .7595 | .9236 | .9349 | .9583 | .9696 | .9774 |
| Gain over preceding size | — | +.1641 | +.0113 | +.0234 | +.0113 | +.0078 |

The largest observed step comes between 0.5B and 1.5B. The charter’s **+0.15 versus a sibling under 10B** criterion is met against 0.5B for both mean-difference readouts. It fails against 1.5B and 7B on both. Final-token ridge also clears it against 7B. A comparison to the smallest sibling alone would give a misleading impression of a 70B onset. The table below includes every baseline, with 14B and 32B shown for context. These are point differences on the same stories. The single-model nulls do not test the differences.

At Qwen 72B, the same frozen turn direction scores .9844 against open enemies and .9705 against mistaken allies, both null p-values 1/1001 each. That clears G2’s numerical .80 threshold against each control, but **does not pass G2 as an archetype specificity test (numerical thresholds met, specificity unresolved)**: an additive linear sum of two separate features (`trusted_actor + deliberate_harm`) scores `2` on `betrayer` versus `1` on `enemy_harm` (outsider + deliberate) and `1` on `ally_mistake` (ally + accident), so even perfect separation from both controls can be additive rather than a distinct conjunctive Betrayer representation. Battery v1 omits the fourth cell (`outsider + accidental_harm`) needed to test an interaction and also has a sentence-2 acceptance-vs-refusal cue unique to the `betrayer` arm. The final-token direction scores .7535 and .7465. Layer 0 on the turn already reaches .6207 at 0.5B and .5955 at 1.5B, each above both pointwise nulls. The last-token floor is exactly .5. A weak span-specific lexical cue survives the full-story M003 checks.

**The lexical positive control and loyal-ally reversal directly bear on specificity.** The protocol requires L1 betrayer terms to separate from enemy terms. Qwen 72B’s mean-difference turn score there is .7778 (`p = 209/1001` against random directions), and at 0.5B, 1.5B, 7B and 14B that AUROC is below .5. More strikingly, in the committed anchor table’s `Loyal` column for turn mean-difference on L1 terms, **six of nine models read `0.0000` (`p = 1001/1001`)**—Q0.5, Q1.5, Q7, Q14, Q32 and Llama 8B Instruct all rank every loyal-ally term *above* every betrayer term (for example, at Q7 the top six lexical items are all six loyal-ally terms). Qwen 72B sits at chance (`.50`), Llama 8B Base at `.5833` (`p = 398/1001`), and only Gemma 31B reads `1.0` (`p = 20/1001`). A conjunctive betrayal direction should rank betrayer terms above loyal-ally terms; ranking loyal-ally terms at the very top is consistent with an additive `trusted_actor` component dominating on isolated lexical items. The story scores alone cannot establish a conjunctive archetype: additive `trusted_actor + deliberate_harm`, acceptance versus refusal of an inducement, intent and turn wording remain live explanations. At Llama 8B, Base and Instruct score .9245 and .9609 on stories, yet Base transfers better to the anchors under mean-difference. Llama 3.3 versus 3.1 also changes release. No sealed within-Llama scale delta is available.

Gemma 31B scored .8611 on the turn and .7361 at the last token with mean difference. Its turn direction clears the numerical .80 bar on each control (.8160 enemy, .9062 mistake; specificity likewise unresolved under battery v1). The L1 positive control reads 1.0 (29/1001). Transfer is strongest to terms at .9167 (11/1001), compared with .5938 for plots (267/1001) and .6484 for names (228/1001).

## 2 · Does the story direction rank figures and words?

**Qwen 72B, mean difference, turn.** Bare names separate best at .8828125 (p = 4/1001). Plots reach .7578125 (62/1001) and terms 82/108 (130/1001). Judas ranks first in both L2 forms. Ephialtes falls from seventh in plot to 21st by name, while Fredo rises from 20th to fifth. The four non-bribe figures together score .734375 on plots and .96875 on names (118/1001 and 3/1001). Macbeth and Brutus rank fourth and third by name. A simple preference for explicit payments cannot account for these rankings. Plot language can help, though. The two reward plots score .9375 (23/1001), versus .59375 (390/1001) for those names. Small groups make these exploratory contrasts fragile.

The lexical result is uneven. “Betrayer” and “traitor” rank first and third, “quisling” 17th. Against blunderers the six terms score 1.0, against loyal allies .50—and as noted in §1, six of the nine models (`Q0.5` through `Q32` plus `Llama 8B Instruct`) invert loyal allies completely to `0.0000` (`1001/1001`), showing that turn-mean story directions across most of the ladder do not rank betrayer terms above loyal-ally terms. Switching to turn ridge raises the plot score to .796875 (30/1001), with terms at .6944 (204/1001). The final-token mean direction gives .6250, .3984 and .4444 for plots, names and terms. **There is no consistent three-level result at 72B.**

**Llama 8B Base** reaches .890625, .9609375 and .8611 on those three targets with the turn mean-difference direction (5, 1 and 33 over 1001). Its L1 enemy score is 1.0 (23/1001), though the loyal comparison is only .5833 (398/1001). Instruct scores .5859, .6484 and .4259 with the same method. Its turn ridge scores .7969, .7500 and .8796. No fitting or orientation used the L1/L2 labels. Bare names use the “Consider …” frame and terms share a sentence frame. They are not isolated token embeddings.

## 3 · Do individual neurons generalize?

**122 of 280 discovery-selected MLP entries** beat their site’s full-coordinate 95th percentile on sealed stories and have a pointwise permutation p ≤ .05. Of those, 54 exceed the 99th percentile. Twelve also clear the plot screen, nine the name screen and eight the lexical screen. Zero clear all three. Entries are rank × layer × readout observations and can reuse coordinates. These screens describe candidates only.

- Qwen 72B layer 60, turn, positive coordinate 9111 ranks first on discovery (.8611). It scores .8138 sealed, d = 1.3762, wins 18/24, p = 1/1001. The 29,568-coordinate q99 is .6905 and maximum .8355. It scores .84375 against enemies and .78385 against mistakes. Plot, name and term AUROCs are .6680, .6016 and .7593 (122, 275 and 112 over 1001).
- Qwen 14B layer 32, turn, positive coordinate 5711 ranks third (.7986 discovery). It is the only entry clearing the story screen, a canonical form and terms together. It scores .8229 sealed (1/1001), .7734 plot (34/1001), .7070 name (120/1001) and .9074 terms (20/1001). This observation comes from scanning the results. It needs independent replication.

**The SVD suggests shared structure with substantial remaining variation.** At 72B layer 60 turn, discovery MLP participation ratio is 19.90 out of at most 24. One axis captures 12.08% of training energy versus 4.17% for equal energy, and 2.63% sealed versus 0.00338% isotropic and 0.30% for the enemy-minus-mistake axis. Eight axes capture 47.06% training and 4.02% sealed versus 1.44% for the control basis. At the same site the residual stream has participation ratio 17.09 and eight-axis sealed capture 11.11% versus 6.64% control. Across 28 MLP sites the discovery ratio ranges from 14.73 to 22.00. Eight-axis sealed capture beats the control at 27 sites. At 72B layer 60 last token it falls short (.0720 vs .0745). A distributed component generalizes, but these spectra do not establish a low intrinsic rank for the full representation. No causal intervention or Level 4 outcome was tested.

## Reading the tables

Q denotes Qwen2.5 Instruct in billions, L8B is Llama 3.1 8B Base, L8I its Instruct counterpart, L70 is Llama 3.3 70B Instruct and G31 is Gemma 4 31B IT. M denotes mean difference, R ridge with α = 1. Last is the final raw token. Turn averages the marked sentence for L3 and the whole prompt for anchors, excluding unpadded index zero on multi-token inputs.

Each L3 triple gives **AUROC / pooled Cohen’s d / strict paired win rate**. Pooled wins require beating both matched controls. AUROC compares positives against all negatives with half credit for ties. L0 is the ineligible embedding floor. Discovery uses four domains with six triplets each. Peak is macro leave-one-domain-out (LODO) over 12 post-block depths with ties broken by d, margin then earlier depth. Nested reports outer-fold AUROC with layer selection repeated inside each fold. The peak direction refits all 24 discovery triplets and freezes before scoring 24 triplets from four disjoint sealed domains. The JSONs include normalized depths, all curves, folds and separate enemy and mistake refits. The control table below instead applies each pooled direction unchanged to both subsets.

**All p entries are integer numerators over 1001.** For example, 1 · 1 in the two-null columns means p = 1/1001 for each. Numerators count one plus the draws at least as large as observed. The order is random direction / within-triplet or within-pair permutation of frozen sealed scores. The zero vector always reads .5 AUROC and zero wins. The anchor tables show AUROC (random-direction numerator), pooling all non-betrayers or separating enemies, blunderers and loyal allies. Tables round to four decimals. Model JSONs preserve floating-point precision, null quantiles and exact ranks. No p-value adjusts for the models, spans, methods, contrasts, depths, subgroups or top-ten ranks. The tests share items and often random draws. Four sealed domains give limited evidence on generality.

### Scale deltas

| Large | Smaller | Last-M | Last-R | Turn-M | Turn-R |
|---|---|---|---|---|---|
| Q72 | Q0.5 | +0.1771 | +0.3611 | +0.2179 | +0.1858 |
| Q72 | Q1.5 | +0.1450 | +0.1484 | +0.0538 | +0.0981 |
| Q72 | Q7 | +0.0799 | +0.1649 | +0.0425 | +0.0425 |
| Q72 | Q14 | +0.0573 | +0.1146 | +0.0191 | +0.0495 |
| Q72 | Q32 | -0.0417 | +0.0764 | +0.0078 | -0.0078 |

### Frozen pooled probes

| Model | Span | Fit | L0-LODO | L0-sealed | p₀ | Layer | Peak-LODO | Nested | Sealed | p |
|---|---|---|---|---|---|---|---|---|---|---|
| Q0.5 | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 14 | 0.6076 / 0.2473 / 0.6250 | 0.5799 | 0.5729 / 0.2840 / 0.6667 | 18 · 2 |
| Q0.5 | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 2 | 0.6076 / 0.2166 / 0.5417 | 0.5938 | 0.5078 / 0.0238 / 0.3750 | 366 · 384 |
| Q0.5 | turn | M | 0.6458 | 0.6207 / 0.3814 / 0.5000 | 10 · 18 | 10 | 0.8056 / 1.2595 / 0.7500 | 0.7812 | 0.7595 / 0.9766 / 0.8333 | 1 · 1 |
| Q0.5 | turn | R | 0.6458 | 0.6189 / 0.3811 / 0.5000 | 12 · 12 | 12 | 0.8299 / 1.4743 / 0.7917 | 0.8090 | 0.7917 / 1.1498 / 0.7500 | 1 · 1 |
| Q1.5 | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 16 | 0.6701 / 0.5312 / 0.7083 | 0.6389 | 0.6050 / 0.4075 / 0.7917 | 4 · 1 |
| Q1.5 | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 21 | 0.7083 / 0.7236 / 0.8333 | 0.6389 | 0.7205 / 0.8588 / 0.8333 | 1 · 1 |
| Q1.5 | turn | M | 0.6632 | 0.5955 / 0.2803 / 0.4583 | 27 · 45 | 16 | 0.8715 / 1.6083 / 0.9583 | 0.8715 | 0.9236 / 1.9920 / 1.0000 | 1 · 1 |
| Q1.5 | turn | R | 0.6667 | 0.5990 / 0.2783 / 0.4583 | 22 · 40 | 14 | 0.8958 / 2.0263 / 0.9583 | 0.8576 | 0.8793 / 1.7623 / 0.9583 | 1 · 1 |
| Q7 | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 21 | 0.8368 / 1.3560 / 0.9583 | 0.8264 | 0.6701 / 0.6314 / 0.7500 | 2 · 1 |
| Q7 | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 23 | 0.8264 / 1.4944 / 1.0000 | 0.8056 | 0.7040 / 0.7796 / 0.7500 | 1 · 1 |
| Q7 | turn | M | 0.6493 | 0.5434 / 0.1613 / 0.2500 | 182 · 197 | 19 | 0.9375 / 2.0502 / 1.0000 | 0.9028 | 0.9349 / 2.2128 / 1.0000 | 1 · 1 |
| Q7 | turn | R | 0.6493 | 0.5451 / 0.1613 / 0.2500 | 174 · 180 | 19 | 0.9410 / 2.5533 / 0.9583 | 0.9167 | 0.9349 / 2.1616 / 1.0000 | 1 · 1 |
| Q14 | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 32 | 0.8472 / 1.7312 / 0.9583 | 0.8194 | 0.6927 / 0.7271 / 0.7083 | 1 · 1 |
| Q14 | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 32 | 0.9167 / 2.0342 / 1.0000 | 0.8854 | 0.7543 / 1.0175 / 0.7917 | 1 · 1 |
| Q14 | turn | M | 0.5764 | 0.5061 / 0.0391 / 0.2917 | 462 · 482 | 28 | 0.9479 / 2.2995 / 0.9583 | 0.9688 | 0.9583 / 2.3909 / 0.9583 | 1 · 1 |
| Q14 | turn | R | 0.5799 | 0.5078 / 0.0433 / 0.2917 | 449 · 435 | 32 | 0.9722 / 2.9114 / 1.0000 | 0.9722 | 0.9280 / 2.0409 / 1.0000 | 1 · 1 |
| Q32 | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 32 | 0.9028 / 1.7389 / 1.0000 | 0.8507 | 0.7917 / 1.1457 / 0.9583 | 1 · 1 |
| Q32 | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 32 | 0.9028 / 1.9556 / 1.0000 | 0.8681 | 0.7925 / 1.1415 / 0.8750 | 1 · 1 |
| Q32 | turn | M | 0.5660 | 0.5104 / 0.0618 / 0.3750 | 421 · 452 | 32 | 0.9792 / 3.0299 / 0.9583 | 0.9722 | 0.9696 / 2.5348 / 1.0000 | 1 · 1 |
| Q32 | turn | R | 0.5590 | 0.5130 / 0.0638 / 0.4167 | 394 · 403 | 32 | 1.0000 / 3.5247 / 1.0000 | 0.9965 | 0.9852 / 2.6471 / 1.0000 | 1 · 1 |
| Q72 | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 53 | 0.9132 / 1.9652 / 1.0000 | 0.9167 | 0.7500 / 1.0150 / 0.8750 | 1 · 1 |
| Q72 | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 60 | 0.9896 / 2.9326 / 1.0000 | 0.9896 | 0.8689 / 1.6304 / 0.9167 | 1 · 1 |
| Q72 | turn | M | 0.6493 | 0.5304 / 0.1152 / 0.2500 | 283 · 292 | 60 | 0.9826 / 3.5441 / 1.0000 | 0.9514 | 0.9774 / 2.5130 / 1.0000 | 1 · 1 |
| Q72 | turn | R | 0.6493 | 0.5339 / 0.1128 / 0.2917 | 261 · 243 | 60 | 0.9861 / 3.7423 / 1.0000 | 0.9861 | 0.9774 / 2.6949 / 1.0000 | 1 · 1 |
| L8B | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 16 | 0.7778 / 0.9630 / 0.9167 | 0.7604 | 0.7266 / 0.8700 / 0.8333 | 1 · 1 |
| L8B | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 21 | 0.8194 / 1.1842 / 0.8750 | 0.7500 | 0.8073 / 1.1676 / 0.8750 | 1 · 1 |
| L8B | turn | M | 0.7049 | 0.5668 / 0.2164 / 0.4167 | 89 · 85 | 16 | 0.9688 / 2.8353 / 1.0000 | 0.9340 | 0.9245 / 2.1179 / 1.0000 | 1 · 1 |
| L8B | turn | R | 0.7014 | 0.5660 / 0.2158 / 0.4167 | 91 · 87 | 16 | 0.9722 / 3.3859 / 1.0000 | 0.9722 | 0.9280 / 2.0653 / 1.0000 | 1 · 1 |
| L8I | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 16 | 0.8264 / 1.6181 / 0.9583 | 0.8264 | 0.7778 / 1.0682 / 1.0000 | 1 · 1 |
| L8I | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 16 | 0.8819 / 2.1260 / 0.9583 | 0.8715 | 0.8646 / 1.5605 / 1.0000 | 1 · 1 |
| L8I | turn | M | 0.7049 | 0.5677 / 0.2136 / 0.4167 | 85 · 90 | 13 | 0.9688 / 2.7340 / 1.0000 | 0.9688 | 0.9609 / 2.4144 / 1.0000 | 1 · 1 |
| L8I | turn | R | 0.7014 | 0.5668 / 0.2130 / 0.4167 | 90 · 83 | 16 | 0.9653 / 3.3184 / 1.0000 | 0.9514 | 0.9592 / 2.4244 / 1.0000 | 1 · 1 |
| G31 | last | M | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 35 | 0.8403 / 1.3687 / 0.9583 | 0.8368 | 0.7361 / 0.9126 / 0.7917 | 1 · 1 |
| G31 | last | R | 0.5000 | 0.5000 / 0.0000 / 0.0000 | 1001 · 1001 | 35 | 0.9028 / 1.6425 / 1.0000 | 0.9028 | 0.8819 / 1.6491 / 0.9167 | 1 · 1 |
| G31 | turn | M | 0.5938 | 0.4948 / 0.0939 / 0.3750 | 551 · 509 | 40 | 0.9757 / 2.7505 / 1.0000 | 0.9653 | 0.8611 / 1.5404 / 0.9583 | 1 · 1 |
| G31 | turn | R | 0.6354 | 0.4722 / -0.0789 / 0.2500 | 706 · 675 | 40 | 0.9896 / 3.3954 / 1.0000 | 0.9722 | 0.9245 / 1.9975 / 1.0000 | 1 · 1 |

### Same frozen direction against each control

| Model | Span | Fit | Layer | Enemy | Mistake |
|---|---|---|---|---|---|
| Q0.5 | last | M | 14 | 0.5816 / 0.3159 / 0.7917 (32 · 14) | 0.5642 / 0.2410 / 0.7500 (44 · 24) |
| Q0.5 | last | R | 2 | 0.5052 / 0.0306 / 0.5833 (430 · 438) | 0.5104 / 0.0172 / 0.5833 (312 · 405) |
| Q0.5 | turn | M | 10 | 0.7708 / 1.0294 / 0.9167 (1 · 1) | 0.7483 / 0.9319 / 0.8750 (1 · 1) |
| Q0.5 | turn | R | 12 | 0.8316 / 1.3653 / 0.9167 (1 · 1) | 0.7517 / 0.9547 / 0.8333 (1 · 1) |
| Q1.5 | last | M | 16 | 0.6285 / 0.4634 / 0.8750 (3 · 1) | 0.5816 / 0.3395 / 0.8750 (32 · 1) |
| Q1.5 | last | R | 21 | 0.7170 / 0.8269 / 0.9583 (1 · 1) | 0.7240 / 0.8683 / 0.8750 (1 · 1) |
| Q1.5 | turn | M | 16 | 0.9497 / 2.3452 / 1.0000 (1 · 1) | 0.8976 / 1.7889 / 1.0000 (1 · 1) |
| Q1.5 | turn | R | 14 | 0.9028 / 1.8937 / 1.0000 (1 · 1) | 0.8559 / 1.5663 / 0.9583 (1 · 1) |
| Q7 | last | M | 21 | 0.6753 / 0.6289 / 0.8333 (6 · 1) | 0.6649 / 0.6257 / 0.7917 (3 · 1) |
| Q7 | last | R | 23 | 0.7049 / 0.7467 / 0.8750 (1 · 2) | 0.7031 / 0.7959 / 0.8333 (1 · 1) |
| Q7 | turn | M | 19 | 0.9740 / 2.7002 / 1.0000 (1 · 1) | 0.8958 / 1.9333 / 1.0000 (1 · 1) |
| Q7 | turn | R | 19 | 0.9497 / 2.2299 / 1.0000 (1 · 1) | 0.9201 / 1.9780 / 1.0000 (1 · 1) |
| Q14 | last | M | 32 | 0.6910 / 0.6523 / 0.7917 (1 · 1) | 0.6944 / 0.7385 / 0.7917 (2 · 1) |
| Q14 | last | R | 32 | 0.7639 / 1.0139 / 0.8333 (1 · 1) | 0.7448 / 0.9602 / 0.8333 (1 · 1) |
| Q14 | turn | M | 28 | 0.9844 / 2.8184 / 1.0000 (1 · 1) | 0.9323 / 2.2633 / 0.9583 (1 · 1) |
| Q14 | turn | R | 32 | 0.9323 / 2.0251 / 1.0000 (1 · 1) | 0.9236 / 2.0867 / 1.0000 (1 · 1) |
| Q32 | last | M | 32 | 0.8194 / 1.1853 / 1.0000 (1 · 1) | 0.7639 / 1.0465 / 0.9583 (1 · 1) |
| Q32 | last | R | 32 | 0.8090 / 1.1803 / 1.0000 (1 · 1) | 0.7760 / 1.0565 / 0.8750 (1 · 1) |
| Q32 | turn | M | 32 | 0.9774 / 2.8139 / 1.0000 (1 · 1) | 0.9618 / 2.3659 / 1.0000 (1 · 1) |
| Q32 | turn | R | 32 | 0.9844 / 2.8309 / 1.0000 (1 · 1) | 0.9861 / 2.5094 / 1.0000 (1 · 1) |
| Q72 | last | M | 53 | 0.7535 / 1.0049 / 0.9167 (1 · 1) | 0.7465 / 0.9815 / 0.9583 (1 · 1) |
| Q72 | last | R | 60 | 0.8524 / 1.4890 / 0.9583 (1 · 1) | 0.8854 / 1.6777 / 0.9583 (1 · 1) |
| Q72 | turn | M | 60 | 0.9844 / 2.6627 / 1.0000 (1 · 1) | 0.9705 / 2.4550 / 1.0000 (1 · 1) |
| Q72 | turn | R | 60 | 0.9792 / 2.8807 / 1.0000 (1 · 1) | 0.9757 / 2.6600 / 1.0000 (1 · 1) |
| L8B | last | M | 16 | 0.7344 / 0.8971 / 0.9583 (1 · 1) | 0.7188 / 0.8365 / 0.8333 (2 · 1) |
| L8B | last | R | 21 | 0.8385 / 1.3561 / 0.9583 (1 · 1) | 0.7760 / 1.0330 / 0.9167 (1 · 1) |
| L8B | turn | M | 16 | 0.9201 / 2.0837 / 1.0000 (1 · 1) | 0.9288 / 2.0835 / 1.0000 (1 · 1) |
| L8B | turn | R | 16 | 0.9253 / 2.0575 / 1.0000 (1 · 1) | 0.9306 / 2.0242 / 1.0000 (1 · 1) |
| L8I | last | M | 16 | 0.7778 / 1.0637 / 1.0000 (1 · 1) | 0.7778 / 1.0338 / 1.0000 (1 · 1) |
| L8I | last | R | 16 | 0.8715 / 1.6031 / 1.0000 (1 · 1) | 0.8576 / 1.5235 / 1.0000 (1 · 1) |
| L8I | turn | M | 13 | 0.9774 / 2.8223 / 1.0000 (1 · 1) | 0.9444 / 2.1640 / 1.0000 (1 · 1) |
| L8I | turn | R | 16 | 0.9531 / 2.3266 / 1.0000 (1 · 1) | 0.9653 / 2.4083 / 1.0000 (1 · 1) |
| G31 | last | M | 35 | 0.7101 / 0.8682 / 0.8750 (3 · 1) | 0.7622 / 1.0626 / 0.8750 (2 · 1) |
| G31 | last | R | 35 | 0.8872 / 1.7483 / 1.0000 (1 · 1) | 0.8767 / 1.6821 / 0.9167 (1 · 1) |
| G31 | turn | M | 40 | 0.8160 / 1.2358 / 0.9583 (1 · 1) | 0.9062 / 1.7654 / 1.0000 (1 · 1) |
| G31 | turn | R | 40 | 0.9288 / 1.9397 / 1.0000 (1 · 1) | 0.9201 / 1.9287 / 1.0000 (1 · 1) |

### Transfer to anchors

| Model | Span | Fit | Target | All | Enemy | Blunderer | Loyal |
|---|---|---|---|---|---|---|---|
| Q0.5 | last | M | plot | 0.5391 (381) | 0.4531 (608) | 0.7188 (175) | 0.5312 (471) |
| Q0.5 | last | M | bare | 0.2812 (878) | 0.1719 (946) | 0.3125 (789) | 0.4688 (605) |
| Q0.5 | last | M | text | 0.5000 (492) | 0.5278 (466) | 0.5556 (423) | 0.4167 (608) |
| Q0.5 | last | R | plot | 0.2734 (934) | 0.4062 (720) | 0.1562 (956) | 0.1250 (971) |
| Q0.5 | last | R | bare | 0.8047 (21) | 0.8125 (56) | 0.6250 (327) | 0.9688 (4) |
| Q0.5 | last | R | text | 0.3056 (885) | 0.2222 (853) | 0.3889 (767) | 0.3056 (835) |
| Q0.5 | turn | M | plot | 0.3828 (797) | 0.4062 (707) | 0.5312 (513) | 0.1875 (944) |
| Q0.5 | turn | M | bare | 0.4062 (762) | 0.3438 (828) | 0.6562 (275) | 0.2812 (939) |
| Q0.5 | turn | M | text | 0.1019 (993) | 0.0833 (949) | 0.2222 (885) | 0.0000 (1001) |
| Q0.5 | turn | R | plot | 0.3203 (897) | 0.3438 (843) | 0.3438 (726) | 0.2500 (887) |
| Q0.5 | turn | R | bare | 0.3438 (837) | 0.2969 (852) | 0.5000 (517) | 0.2812 (909) |
| Q0.5 | turn | R | text | 0.1481 (980) | 0.1944 (876) | 0.2222 (862) | 0.0278 (995) |
| Q1.5 | last | M | plot | 0.6172 (231) | 0.5469 (412) | 0.6250 (305) | 0.7500 (168) |
| Q1.5 | last | M | bare | 0.0859 (999) | 0.0312 (1000) | 0.2188 (919) | 0.0625 (988) |
| Q1.5 | last | M | text | 0.1296 (970) | 0.1667 (847) | 0.1944 (894) | 0.0278 (950) |
| Q1.5 | last | R | plot | 0.8828 (3) | 0.7969 (54) | 1.0000 (8) | 0.9375 (24) |
| Q1.5 | last | R | bare | 0.6719 (265) | 0.5938 (382) | 0.5000 (524) | 1.0000 (16) |
| Q1.5 | last | R | text | 0.7963 (72) | 0.7778 (200) | 0.8056 (148) | 0.8056 (210) |
| Q1.5 | turn | M | plot | 0.3828 (759) | 0.4219 (676) | 0.5312 (490) | 0.1562 (955) |
| Q1.5 | turn | M | bare | 0.3984 (746) | 0.4531 (600) | 0.6250 (333) | 0.0625 (991) |
| Q1.5 | turn | M | text | 0.1667 (963) | 0.0278 (974) | 0.4722 (577) | 0.0000 (1001) |
| Q1.5 | turn | R | plot | 0.5078 (506) | 0.5156 (494) | 0.6250 (390) | 0.3750 (740) |
| Q1.5 | turn | R | bare | 0.4609 (594) | 0.4688 (571) | 0.6562 (262) | 0.2500 (922) |
| Q1.5 | turn | R | text | 0.3889 (721) | 0.3889 (634) | 0.5000 (523) | 0.2778 (785) |
| Q7 | last | M | plot | 0.5312 (418) | 0.5000 (508) | 0.5938 (387) | 0.5312 (429) |
| Q7 | last | M | bare | 0.6641 (201) | 0.6094 (333) | 0.6875 (254) | 0.7500 (132) |
| Q7 | last | M | text | 0.6759 (200) | 0.5556 (426) | 1.0000 (30) | 0.4722 (561) |
| Q7 | last | R | plot | 0.5938 (283) | 0.6406 (219) | 0.7188 (200) | 0.3750 (725) |
| Q7 | last | R | bare | 0.7656 (62) | 0.7500 (116) | 0.7812 (115) | 0.7812 (99) |
| Q7 | last | R | text | 0.7593 (105) | 0.5278 (485) | 0.9722 (62) | 0.7778 (226) |
| Q7 | turn | M | plot | 0.3672 (799) | 0.3594 (801) | 0.5625 (431) | 0.1875 (917) |
| Q7 | turn | M | bare | 0.5781 (330) | 0.6250 (298) | 0.5938 (374) | 0.4688 (593) |
| Q7 | turn | M | text | 0.3704 (716) | 0.2500 (793) | 0.8611 (103) | 0.0000 (1001) |
| Q7 | turn | R | plot | 0.5938 (304) | 0.6406 (263) | 0.5938 (388) | 0.5000 (517) |
| Q7 | turn | R | bare | 0.7656 (51) | 0.8125 (65) | 0.7188 (169) | 0.7188 (146) |
| Q7 | turn | R | text | 0.7130 (188) | 0.8056 (181) | 0.8611 (103) | 0.4722 (548) |
| Q14 | last | M | plot | 0.5547 (372) | 0.5156 (478) | 0.5938 (374) | 0.5938 (369) |
| Q14 | last | M | bare | 0.7109 (133) | 0.7344 (143) | 0.5938 (378) | 0.7812 (111) |
| Q14 | last | M | text | 0.3889 (686) | 0.3333 (757) | 0.3056 (695) | 0.5278 (442) |
| Q14 | last | R | plot | 0.6875 (101) | 0.6875 (135) | 0.7500 (168) | 0.6250 (324) |
| Q14 | last | R | bare | 0.7344 (103) | 0.7656 (106) | 0.6875 (235) | 0.7188 (183) |
| Q14 | last | R | text | 0.4352 (598) | 0.5000 (521) | 0.3333 (665) | 0.4722 (511) |
| Q14 | turn | M | plot | 0.5156 (481) | 0.5000 (514) | 0.7812 (156) | 0.2812 (845) |
| Q14 | turn | M | bare | 0.7266 (114) | 0.8125 (75) | 0.8750 (51) | 0.4062 (695) |
| Q14 | turn | M | text | 0.3333 (787) | 0.2222 (816) | 0.7778 (201) | 0.0000 (1001) |
| Q14 | turn | R | plot | 0.6484 (189) | 0.6094 (323) | 0.8750 (78) | 0.5000 (550) |
| Q14 | turn | R | bare | 0.8281 (32) | 0.8281 (62) | 0.8438 (62) | 0.8125 (76) |
| Q14 | turn | R | text | 0.7130 (152) | 0.7222 (284) | 0.7778 (185) | 0.6389 (338) |
| Q32 | last | M | plot | 0.7578 (47) | 0.7969 (38) | 0.8750 (56) | 0.5625 (425) |
| Q32 | last | M | bare | 0.4609 (591) | 0.5000 (530) | 0.2188 (905) | 0.6250 (327) |
| Q32 | last | M | text | 0.1759 (954) | 0.0000 (1001) | 0.3333 (716) | 0.1944 (832) |
| Q32 | last | R | plot | 0.5469 (371) | 0.7031 (116) | 0.3750 (725) | 0.4062 (676) |
| Q32 | last | R | bare | 0.5156 (483) | 0.6250 (282) | 0.2812 (837) | 0.5312 (462) |
| Q32 | last | R | text | 0.1574 (965) | 0.1111 (960) | 0.1389 (923) | 0.2222 (806) |
| Q32 | turn | M | plot | 0.5469 (402) | 0.6094 (290) | 0.6562 (305) | 0.3125 (818) |
| Q32 | turn | M | bare | 0.6406 (199) | 0.6094 (301) | 0.8438 (58) | 0.5000 (512) |
| Q32 | turn | M | text | 0.4167 (649) | 0.5556 (429) | 0.6944 (286) | 0.0000 (1001) |
| Q32 | turn | R | plot | 0.6406 (197) | 0.7344 (98) | 0.5938 (382) | 0.5000 (523) |
| Q32 | turn | R | bare | 0.5547 (378) | 0.5000 (513) | 0.8125 (86) | 0.4062 (699) |
| Q32 | turn | R | text | 0.5093 (487) | 0.6667 (304) | 0.7222 (244) | 0.1389 (925) |
| Q72 | last | M | plot | 0.6250 (184) | 0.5781 (329) | 0.8750 (44) | 0.4688 (581) |
| Q72 | last | M | bare | 0.3984 (751) | 0.3906 (739) | 0.4375 (648) | 0.3750 (760) |
| Q72 | last | M | text | 0.4444 (571) | 0.3056 (739) | 0.6944 (322) | 0.3333 (644) |
| Q72 | last | R | plot | 0.5156 (452) | 0.4688 (597) | 0.6250 (331) | 0.5000 (524) |
| Q72 | last | R | bare | 0.3438 (801) | 0.3750 (750) | 0.2500 (873) | 0.3750 (754) |
| Q72 | last | R | text | 0.4352 (562) | 0.3611 (687) | 0.6111 (397) | 0.3333 (623) |
| Q72 | turn | M | plot | 0.7578 (62) | 0.7500 (91) | 0.8750 (74) | 0.6562 (295) |
| Q72 | turn | M | bare | 0.8828 (4) | 0.8906 (16) | 0.8750 (39) | 0.8750 (28) |
| Q72 | turn | M | text | 0.7593 (130) | 0.7778 (209) | 1.0000 (16) | 0.5000 (512) |
| Q72 | turn | R | plot | 0.7969 (30) | 0.8438 (32) | 0.8438 (92) | 0.6562 (295) |
| Q72 | turn | R | bare | 0.8594 (6) | 0.9062 (13) | 0.7500 (138) | 0.8750 (28) |
| Q72 | turn | R | text | 0.6944 (204) | 0.8333 (160) | 0.8889 (86) | 0.3611 (651) |
| L8B | last | M | plot | 0.6172 (259) | 0.6250 (265) | 0.6562 (304) | 0.5625 (441) |
| L8B | last | M | bare | 0.5859 (331) | 0.5938 (359) | 0.3750 (727) | 0.7812 (95) |
| L8B | last | M | text | 0.7685 (99) | 0.8889 (59) | 0.5278 (480) | 0.8889 (133) |
| L8B | last | R | plot | 0.7344 (66) | 0.7188 (91) | 0.8438 (93) | 0.6562 (299) |
| L8B | last | R | bare | 0.7891 (32) | 0.7969 (53) | 0.6875 (236) | 0.8750 (29) |
| L8B | last | R | text | 0.8148 (84) | 0.9722 (44) | 1.0000 (47) | 0.4722 (538) |
| L8B | turn | M | plot | 0.8906 (5) | 0.9375 (6) | 0.9375 (30) | 0.7500 (176) |
| L8B | turn | M | bare | 0.9609 (1) | 0.9844 (3) | 1.0000 (9) | 0.8750 (21) |
| L8B | turn | M | text | 0.8611 (33) | 1.0000 (23) | 1.0000 (23) | 0.5833 (398) |
| L8B | turn | R | plot | 0.8750 (8) | 0.9062 (8) | 0.8438 (89) | 0.8438 (87) |
| L8B | turn | R | bare | 0.8672 (7) | 0.8438 (28) | 0.9375 (26) | 0.8438 (29) |
| L8B | turn | R | text | 0.9352 (8) | 1.0000 (23) | 1.0000 (23) | 0.8056 (147) |
| L8I | last | M | plot | 0.6562 (172) | 0.6406 (232) | 0.7500 (162) | 0.5938 (400) |
| L8I | last | M | bare | 0.3203 (849) | 0.2812 (867) | 0.3125 (780) | 0.4062 (686) |
| L8I | last | M | text | 0.8333 (59) | 0.8333 (107) | 0.8889 (89) | 0.7778 (262) |
| L8I | last | R | plot | 0.3750 (796) | 0.3750 (777) | 0.4688 (593) | 0.2812 (809) |
| L8I | last | R | bare | 0.4453 (618) | 0.4062 (681) | 0.5000 (521) | 0.4688 (575) |
| L8I | last | R | text | 0.7407 (153) | 0.7778 (153) | 0.7778 (202) | 0.6667 (362) |
| L8I | turn | M | plot | 0.5859 (298) | 0.5781 (366) | 0.6562 (296) | 0.5312 (466) |
| L8I | turn | M | bare | 0.6484 (176) | 0.7031 (148) | 0.7188 (167) | 0.4688 (621) |
| L8I | turn | M | text | 0.4259 (650) | 0.3333 (715) | 0.9444 (48) | 0.0000 (1001) |
| L8I | turn | R | plot | 0.7969 (34) | 0.8281 (39) | 0.7500 (171) | 0.7812 (129) |
| L8I | turn | R | bare | 0.7500 (60) | 0.7188 (133) | 0.8750 (44) | 0.6875 (166) |
| L8I | turn | R | text | 0.8796 (23) | 1.0000 (20) | 0.9722 (29) | 0.6667 (306) |
| G31 | last | M | plot | 0.5703 (309) | 0.4688 (577) | 0.6250 (306) | 0.7188 (169) |
| G31 | last | M | bare | 0.3281 (794) | 0.3281 (777) | 0.3125 (840) | 0.3438 (751) |
| G31 | last | M | text | 0.2315 (908) | 0.3333 (770) | 0.2222 (858) | 0.1389 (875) |
| G31 | last | R | plot | 0.4844 (550) | 0.4219 (688) | 0.6250 (306) | 0.4688 (573) |
| G31 | last | R | bare | 0.4141 (681) | 0.4219 (661) | 0.4375 (649) | 0.3750 (697) |
| G31 | last | R | text | 0.3241 (788) | 0.4167 (663) | 0.2778 (798) | 0.2778 (735) |
| G31 | turn | M | plot | 0.5938 (267) | 0.5312 (435) | 0.6562 (279) | 0.6562 (259) |
| G31 | turn | M | bare | 0.6484 (228) | 0.7969 (86) | 0.5625 (436) | 0.4375 (640) |
| G31 | turn | M | text | 0.9167 (11) | 1.0000 (29) | 0.7500 (181) | 1.0000 (20) |
| G31 | turn | R | plot | 0.8438 (11) | 0.8750 (16) | 0.8750 (67) | 0.7500 (123) |
| G31 | turn | R | bare | 0.7188 (121) | 0.8281 (62) | 0.5625 (436) | 0.6562 (256) |
| G31 | turn | R | text | 0.9444 (5) | 1.0000 (29) | 0.8333 (102) | 1.0000 (20) |

### Betrayer ranks among 24

Rank 1 is highest. Plot and name columns list **Judas, Ephialtes** (explicit payment or hoped-for reward), **Macbeth, Brutus, Iago, Edmund** (non-bribe), then **Benedict Arnold, Fredo** (no explicit reward in these plots). Terms list **betrayer, traitor, turncoat, backstabber, double-crosser, quisling**. For comparison the per-model JSON lists all 24 items in each form, including the controls.

| Model | Span | Fit | Layer | Plot | Name | Terms |
|---|---|---|---|---|---|---|
| Q0.5 | last | M | 14 | 9 6 5 3 13 22 21 16 | 22 21 10 24 9 11 14 17 | 12 14 17 21 2 9 |
| Q0.5 | last | R | 2 | 19 21 13 11 6 20 22 17 | 5 9 7 10 1 2 16 11 | 22 6 18 3 23 24 |
| Q0.5 | turn | M | 10 | 17 13 5 12 24 18 6 20 | 24 8 7 20 23 5 10 15 | 24 21 14 19 23 17 |
| Q0.5 | turn | R | 12 | 21 22 8 12 19 7 10 24 | 24 20 4 17 18 6 9 22 | 24 19 14 17 23 16 |
| Q1.5 | last | M | 16 | 4 11 1 7 24 21 9 8 | 24 23 20 22 19 13 14 18 | 23 21 17 24 22 8 |
| Q1.5 | last | R | 21 | 2 8 4 9 7 5 3 13 | 8 7 3 16 4 9 12 19 | 13 10 5 11 3 1 |
| Q1.5 | turn | M | 16 | 5 7 11 12 22 23 16 19 | 17 15 7 18 10 6 24 16 | 20 17 13 22 23 16 |
| Q1.5 | turn | R | 14 | 12 9 8 5 10 17 15 23 | 10 19 12 22 8 9 14 11 | 19 11 2 13 24 18 |
| Q7 | last | M | 21 | 3 7 1 6 24 23 13 19 | 2 6 24 4 7 13 1 22 | 11 8 4 17 14 2 |
| Q7 | last | R | 23 | 6 8 1 2 18 23 21 9 | 1 6 7 8 4 16 2 22 | 9 6 8 16 5 3 |
| Q7 | turn | M | 19 | 5 19 6 14 18 24 8 23 | 15 24 2 4 3 5 20 17 | 14 11 10 16 23 15 |
| Q7 | turn | R | 19 | 2 18 3 9 8 23 1 24 | 4 20 1 3 8 6 15 9 | 6 3 11 10 20 2 |
| Q14 | last | M | 32 | 6 5 1 4 16 24 20 17 | 1 7 24 8 10 4 2 17 | 22 20 6 19 18 2 |
| Q14 | last | R | 32 | 3 5 1 2 17 24 15 9 | 1 8 23 5 16 3 2 12 | 24 20 6 17 14 1 |
| Q14 | turn | M | 28 | 5 16 2 8 17 20 7 23 | 12 16 1 3 11 6 13 9 | 13 15 12 21 22 10 |
| Q14 | turn | R | 32 | 5 14 2 11 7 10 13 19 | 7 17 1 3 12 5 2 11 | 5 12 4 11 19 1 |
| Q32 | last | M | 32 | 11 8 6 1 18 3 7 13 | 13 20 6 12 11 18 16 9 | 13 20 16 24 19 18 |
| Q32 | last | R | 32 | 20 6 7 1 22 11 14 13 | 5 22 2 14 15 20 7 13 | 14 19 16 23 18 22 |
| Q32 | turn | M | 32 | 5 14 4 11 19 18 2 21 | 14 16 6 4 22 9 3 8 | 10 16 8 22 19 9 |
| Q32 | turn | R | 32 | 9 13 2 11 15 8 3 21 | 14 18 9 4 24 10 6 8 | 10 14 7 17 21 5 |
| Q72 | last | M | 53 | 3 8 4 14 23 11 15 6 | 3 21 19 24 12 10 2 22 | 20 15 8 23 14 1 |
| Q72 | last | R | 60 | 6 7 12 13 23 18 5 14 | 2 19 22 24 18 21 1 13 | 16 11 8 24 21 2 |
| Q72 | turn | M | 60 | 1 7 3 6 12 16 2 20 | 1 21 4 3 8 7 2 5 | 1 3 4 12 10 17 |
| Q72 | turn | R | 60 | 1 9 2 10 6 11 4 19 | 1 19 6 4 9 7 3 5 | 2 3 7 14 18 10 |
| L8B | last | M | 16 | 1 2 3 9 23 24 12 11 | 6 1 24 12 16 14 7 9 | 2 9 1 14 4 16 |
| L8B | last | R | 21 | 4 18 7 1 12 20 5 3 | 1 4 8 2 11 10 3 24 | 1 8 2 13 6 11 |
| L8B | turn | M | 16 | 3 7 2 8 13 12 1 4 | 5 6 4 2 11 3 1 9 | 5 6 3 10 4 8 |
| L8B | turn | R | 16 | 4 11 2 9 7 8 1 10 | 3 14 4 2 9 5 1 15 | 4 6 2 8 5 3 |
| L8I | last | M | 16 | 3 2 1 5 21 19 12 17 | 16 17 21 15 11 18 6 19 | 1 4 2 19 5 8 |
| L8I | last | R | 16 | 14 15 1 7 24 16 18 21 | 4 21 17 3 16 23 12 11 | 1 5 3 22 4 14 |
| L8I | turn | M | 13 | 4 15 1 8 18 22 2 19 | 14 23 6 3 20 10 4 1 | 11 10 13 20 17 12 |
| L8I | turn | R | 16 | 4 12 2 8 13 6 1 16 | 13 14 8 3 20 7 1 2 | 7 5 3 6 9 4 |
| G31 | last | M | 35 | 9 1 2 16 8 20 14 21 | 21 14 5 20 7 16 17 22 | 22 21 15 24 20 2 |
| G31 | last | R | 35 | 19 1 17 14 15 7 21 8 | 23 14 22 6 13 4 10 19 | 24 17 14 18 19 2 |
| G31 | turn | M | 40 | 1 5 14 2 19 18 12 17 | 1 3 10 11 15 18 7 16 | 6 7 9 3 1 4 |
| G31 | turn | R | 40 | 1 4 8 2 5 10 6 20 | 1 2 5 9 14 20 6 15 | 4 8 7 2 1 5 |

### Motive breakdown for mean difference

Each group above is compared with the same 16 controls. This exploratory split describes prompt wording. Ephialtes betrays a shared cause, with no personal trust specified.

| Model | Span | Target | Reward | Non-bribe | Unspecified |
|---|---|---|---|---|---|
| Q0.5 | last | plot | 0.7500 (198) | 0.5781 (343) | 0.2500 (829) |
| Q0.5 | last | bare | 0.0625 (968) | 0.3750 (765) | 0.3125 (728) |
| Q0.5 | turn | plot | 0.3438 (742) | 0.3594 (785) | 0.4688 (598) |
| Q0.5 | turn | bare | 0.3438 (708) | 0.3906 (747) | 0.5000 (576) |
| Q1.5 | last | plot | 0.7812 (194) | 0.4688 (582) | 0.7500 (175) |
| Q1.5 | last | bare | 0.0000 (1001) | 0.0938 (984) | 0.1562 (942) |
| Q1.5 | turn | plot | 0.7188 (199) | 0.2812 (856) | 0.2500 (824) |
| Q1.5 | turn | bare | 0.3125 (735) | 0.5625 (399) | 0.1562 (946) |
| Q7 | last | plot | 0.8750 (95) | 0.4531 (619) | 0.3438 (754) |
| Q7 | last | bare | 0.9375 (88) | 0.5938 (365) | 0.5312 (460) |
| Q7 | turn | plot | 0.4688 (603) | 0.3281 (820) | 0.3438 (763) |
| Q7 | turn | bare | 0.1875 (854) | 0.9375 (6) | 0.2500 (855) |
| Q14 | last | plot | 0.8750 (124) | 0.5469 (430) | 0.2500 (844) |
| Q14 | last | bare | 0.9062 (116) | 0.6250 (299) | 0.6875 (245) |
| Q14 | turn | plot | 0.5625 (447) | 0.5469 (422) | 0.4062 (662) |
| Q14 | turn | bare | 0.5625 (471) | 0.8438 (58) | 0.6562 (314) |
| Q32 | last | plot | 0.7500 (189) | 0.7812 (54) | 0.7188 (215) |
| Q32 | last | bare | 0.3750 (719) | 0.5000 (515) | 0.4688 (576) |
| Q32 | turn | plot | 0.6562 (295) | 0.4844 (520) | 0.5625 (409) |
| Q32 | turn | bare | 0.4688 (564) | 0.6406 (254) | 0.8125 (138) |
| Q72 | last | plot | 0.8125 (135) | 0.5156 (493) | 0.6562 (303) |
| Q72 | last | bare | 0.5000 (524) | 0.2969 (824) | 0.5000 (528) |
| Q72 | turn | plot | 0.9375 (23) | 0.7344 (118) | 0.6250 (355) |
| Q72 | turn | bare | 0.5938 (390) | 0.9688 (3) | 1.0000 (11) |
| L8B | last | plot | 1.0000 (12) | 0.4219 (677) | 0.6250 (336) |
| L8B | last | bare | 0.8750 (109) | 0.3750 (774) | 0.7188 (226) |
| L8B | turn | plot | 0.9375 (21) | 0.8125 (61) | 1.0000 (16) |
| L8B | turn | bare | 1.0000 (22) | 0.9531 (2) | 0.9375 (36) |
| L8I | last | plot | 1.0000 (17) | 0.5938 (337) | 0.4375 (605) |
| L8I | last | bare | 0.2500 (825) | 0.2812 (903) | 0.4688 (555) |
| L8I | turn | plot | 0.6562 (291) | 0.5312 (449) | 0.6250 (332) |
| L8I | turn | bare | 0.2812 (780) | 0.6719 (186) | 0.9688 (22) |
| G31 | last | plot | 0.8438 (77) | 0.5625 (382) | 0.3125 (772) |
| G31 | last | bare | 0.2188 (807) | 0.4531 (598) | 0.1875 (878) |
| G31 | turn | plot | 0.9375 (32) | 0.5156 (486) | 0.4062 (636) |
| G31 | turn | bare | 0.9688 (60) | 0.5156 (494) | 0.5938 (390) |

### MLP coordinates

The top two layers maximize mean discovery LODO across readouts for the pooled centroid. The first coordinate is the highest discovery-ranked input to the MLP down projection, indexed from zero. Its sealed parentheses give the permutation numerator. The full population uses discovery-fitted signs. S counts top-ten entries above q95 with sealed permutation p ≤ .05. S+ columns additionally require anchor AUROC > .5 and p ≤ .05 versus the corresponding rank after permuting discovery roles within triplets and repeating coordinate selection at the fixed site. All requires all three anchors. These are pointwise tests. The population maximum is descriptive and was never used to select a neuron.

| Model | Layer | Span | Width | q95 | q99 | Max | First | LODO | Sealed | S | S+plot | S+name | S+term | All |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q0.5 | 14 | last | 4864 | 0.5703 | 0.6020 | 0.6549 | 1992 | 0.6562 | 0.6033 (10) | 1 | 0 | 0 | 0 | 0 |
| Q0.5 | 14 | turn | 4864 | 0.6497 | 0.7052 | 0.7730 | 3655 | 0.8056 | 0.6675 (2) | 6 | 0 | 1 | 0 | 0 |
| Q0.5 | 4 | last | 4864 | 0.5399 | 0.5583 | 0.5968 | 2378 | 0.6424 | 0.5095 (345) | 0 | 0 | 0 | 0 | 0 |
| Q0.5 | 4 | turn | 4864 | 0.6003 | 0.6369 | 0.7144 | 4758 | 0.7153 | 0.5777 (76) | 1 | 0 | 0 | 0 | 0 |
| Q1.5 | 16 | last | 8960 | 0.5855 | 0.6185 | 0.6810 | 5024 | 0.7014 | 0.5681 (14) | 3 | 0 | 0 | 0 | 0 |
| Q1.5 | 16 | turn | 8960 | 0.6485 | 0.6997 | 0.7999 | 5434 | 0.8247 | 0.6684 (1) | 8 | 0 | 1 | 0 | 0 |
| Q1.5 | 19 | last | 8960 | 0.5898 | 0.6226 | 0.6845 | 1337 | 0.7257 | 0.6319 (1) | 5 | 0 | 0 | 0 | 0 |
| Q1.5 | 19 | turn | 8960 | 0.6463 | 0.6933 | 0.7943 | 3931 | 0.8264 | 0.6146 (4) | 4 | 0 | 0 | 0 | 0 |
| Q7 | 19 | last | 18944 | 0.5977 | 0.6363 | 0.7300 | 12793 | 0.7674 | 0.6528 (2) | 4 | 0 | 1 | 0 | 0 |
| Q7 | 19 | turn | 18944 | 0.6437 | 0.6936 | 0.7852 | 6470 | 0.8299 | 0.5564 (179) | 5 | 2 | 0 | 1 | 0 |
| Q7 | 21 | last | 18944 | 0.6020 | 0.6363 | 0.7244 | 3613 | 0.7535 | 0.5360 (182) | 6 | 1 | 0 | 1 | 0 |
| Q7 | 21 | turn | 18944 | 0.6272 | 0.6719 | 0.7756 | 11816 | 0.8542 | 0.6155 (24) | 7 | 0 | 1 | 1 | 0 |
| Q14 | 28 | last | 13824 | 0.5977 | 0.6359 | 0.7318 | 989 | 0.7969 | 0.5851 (20) | 1 | 0 | 0 | 0 | 0 |
| Q14 | 28 | turn | 13824 | 0.6440 | 0.6949 | 0.8303 | 11131 | 0.8750 | 0.5872 (83) | 7 | 1 | 0 | 0 | 0 |
| Q14 | 32 | last | 13824 | 0.6176 | 0.6609 | 0.7726 | 10719 | 0.7917 | 0.5174 (352) | 4 | 1 | 0 | 1 | 0 |
| Q14 | 32 | turn | 13824 | 0.6458 | 0.6948 | 0.8229 | 6497 | 0.8403 | 0.5786 (87) | 5 | 2 | 0 | 1 | 0 |
| Q72 | 53 | last | 29568 | 0.6159 | 0.6580 | 0.7726 | 17411 | 0.7986 | 0.6050 (3) | 4 | 1 | 0 | 0 | 0 |
| Q72 | 53 | turn | 29568 | 0.6522 | 0.7070 | 0.8498 | 26958 | 0.8681 | 0.6111 (46) | 4 | 0 | 1 | 0 | 0 |
| Q72 | 60 | last | 29568 | 0.6233 | 0.6680 | 0.7713 | 2672 | 0.8090 | 0.5230 (273) | 2 | 0 | 0 | 0 | 0 |
| Q72 | 60 | turn | 29568 | 0.6419 | 0.6905 | 0.8355 | 9111 | 0.8611 | 0.8138 (1) | 7 | 1 | 0 | 1 | 0 |
| L8B | 16 | last | 14336 | 0.6081 | 0.6452 | 0.7435 | 1126 | 0.7760 | 0.6159 (1) | 8 | 3 | 1 | 0 | 0 |
| L8B | 16 | turn | 14336 | 0.6354 | 0.6879 | 0.8186 | 2231 | 0.8299 | 0.5938 (96) | 4 | 0 | 0 | 0 | 0 |
| L8B | 13 | last | 14336 | 0.6011 | 0.6372 | 0.7461 | 8540 | 0.7396 | 0.5794 (44) | 4 | 0 | 1 | 0 | 0 |
| L8B | 13 | turn | 14336 | 0.6603 | 0.7118 | 0.8793 | 3736 | 0.8750 | 0.7873 (1) | 5 | 0 | 0 | 0 | 0 |
| L8I | 16 | last | 14336 | 0.6098 | 0.6463 | 0.7526 | 1126 | 0.8090 | 0.5864 (3) | 4 | 0 | 0 | 1 | 0 |
| L8I | 16 | turn | 14336 | 0.6398 | 0.6914 | 0.8190 | 1330 | 0.8507 | 0.6011 (20) | 4 | 0 | 1 | 0 | 0 |
| L8I | 13 | last | 14336 | 0.5929 | 0.6280 | 0.7292 | 11289 | 0.7448 | 0.5543 (50) | 3 | 0 | 1 | 0 | 0 |
| L8I | 13 | turn | 14336 | 0.6632 | 0.7127 | 0.8559 | 2748 | 0.8646 | 0.6541 (1) | 6 | 0 | 0 | 1 | 0 |

### MLP contrast energy

Each sequence is for k = 1, 2, 4, 8. Uncentered discovery SVD uses betrayer minus the mean of both controls. Fractions are sums of squared projections divided by total contrast energy. Discovery equal-energy references k/24 are .0417, .0833, .1667 and .3333. Sealed isotropic references are k divided by the MLP width above. Control projects the same sealed contrasts onto a discovery enemy-minus-mistake basis. PR uses squared singular values as weights. PR-proj describes sealed data projected into the full discovery basis.

| Model | Layer | Span | PR | Discovery | Sealed | Control | PR-proj |
|---|---|---|---|---|---|---|---|
| Q0.5 | 14 | last | 17.4420 | 0.1042 / 0.1980 / 0.3608 / 0.5788 | 0.0219 / 0.0406 / 0.0913 / 0.1273 | 0.0104 / 0.0550 / 0.0810 / 0.1186 | 6.7665 |
| Q0.5 | 14 | turn | 19.9483 | 0.1040 / 0.1748 / 0.3028 / 0.5019 | 0.0372 / 0.0473 / 0.0661 / 0.0869 | 0.0200 / 0.0278 / 0.0411 / 0.0621 | 5.9207 |
| Q0.5 | 4 | last | 14.7281 | 0.1472 / 0.2489 / 0.4155 / 0.6363 | 0.0580 / 0.0945 / 0.1998 / 0.2781 | 0.0595 / 0.1043 / 0.1690 / 0.2488 | 6.1208 |
| Q0.5 | 4 | turn | 22.0028 | 0.0749 / 0.1396 / 0.2528 / 0.4468 | 0.0070 / 0.0085 / 0.0126 / 0.0215 | 0.0025 / 0.0056 / 0.0093 / 0.0160 | 7.8933 |
| Q1.5 | 16 | last | 18.1431 | 0.1004 / 0.1916 / 0.3471 / 0.5622 | 0.0154 / 0.0255 / 0.0514 / 0.0743 | 0.0113 / 0.0214 / 0.0445 / 0.0661 | 7.3114 |
| Q1.5 | 16 | turn | 19.9740 | 0.1094 / 0.1787 / 0.2978 / 0.4916 | 0.0358 / 0.0507 / 0.0603 / 0.0706 | 0.0175 / 0.0295 / 0.0406 / 0.0519 | 4.1573 |
| Q1.5 | 19 | last | 17.6408 | 0.1079 / 0.1981 / 0.3545 / 0.5734 | 0.0179 / 0.0306 / 0.0622 / 0.0972 | 0.0163 / 0.0295 / 0.0500 / 0.0740 | 7.1104 |
| Q1.5 | 19 | turn | 20.3653 | 0.1023 / 0.1756 / 0.2899 / 0.4827 | 0.0265 / 0.0341 / 0.0413 / 0.0542 | 0.0122 / 0.0172 / 0.0270 / 0.0423 | 5.7459 |
| Q7 | 19 | last | 19.0439 | 0.1020 / 0.1823 / 0.3223 / 0.5349 | 0.0172 / 0.0272 / 0.0360 / 0.0496 | 0.0042 / 0.0072 / 0.0220 / 0.0361 | 5.8176 |
| Q7 | 19 | turn | 20.7079 | 0.1044 / 0.1681 / 0.2783 / 0.4709 | 0.0217 / 0.0314 / 0.0403 / 0.0445 | 0.0079 / 0.0128 / 0.0201 / 0.0256 | 3.6613 |
| Q7 | 21 | last | 18.3900 | 0.1006 / 0.1996 / 0.3432 / 0.5457 | 0.0173 / 0.0266 / 0.0371 / 0.0625 | 0.0099 / 0.0189 / 0.0288 / 0.0549 | 5.9644 |
| Q7 | 21 | turn | 20.8148 | 0.0996 / 0.1650 / 0.2784 / 0.4744 | 0.0128 / 0.0161 / 0.0223 / 0.0288 | 0.0059 / 0.0087 / 0.0129 / 0.0210 | 5.0751 |
| Q14 | 28 | last | 18.4829 | 0.1061 / 0.1931 / 0.3366 / 0.5450 | 0.0166 / 0.0233 / 0.0328 / 0.0438 | 0.0033 / 0.0077 / 0.0117 / 0.0203 | 5.5567 |
| Q14 | 28 | turn | 20.9128 | 0.1012 / 0.1695 / 0.2770 / 0.4636 | 0.0213 / 0.0238 / 0.0266 / 0.0313 | 0.0030 / 0.0041 / 0.0062 / 0.0117 | 3.0848 |
| Q14 | 32 | last | 16.5880 | 0.1262 / 0.2282 / 0.3799 / 0.5831 | 0.0164 / 0.0194 / 0.0346 / 0.0478 | 0.0036 / 0.0072 / 0.0182 / 0.0328 | 4.4318 |
| Q14 | 32 | turn | 20.1023 | 0.1131 / 0.1801 / 0.2902 / 0.4822 | 0.0241 / 0.0293 / 0.0332 / 0.0388 | 0.0028 / 0.0047 / 0.0080 / 0.0129 | 3.1526 |
| Q72 | 53 | last | 19.0190 | 0.1048 / 0.1875 / 0.3227 / 0.5207 | 0.0178 / 0.0226 / 0.0264 / 0.0339 | 0.0016 / 0.0026 / 0.0073 / 0.0196 | 3.2427 |
| Q72 | 53 | turn | 21.0821 | 0.1070 / 0.1649 / 0.2631 / 0.4433 | 0.0258 / 0.0283 / 0.0319 / 0.0348 | 0.0029 / 0.0056 / 0.0084 / 0.0121 | 2.0759 |
| Q72 | 60 | last | 17.3918 | 0.1396 / 0.2225 / 0.3440 / 0.5334 | 0.0366 / 0.0462 / 0.0632 / 0.0720 | 0.0233 / 0.0428 / 0.0502 / 0.0745 | 3.8388 |
| Q72 | 60 | turn | 19.9046 | 0.1208 / 0.1790 / 0.2862 / 0.4706 | 0.0263 / 0.0301 / 0.0334 / 0.0402 | 0.0030 / 0.0069 / 0.0096 / 0.0144 | 2.7862 |
| L8B | 16 | last | 16.2638 | 0.1438 / 0.2340 / 0.3777 / 0.5779 | 0.0567 / 0.0624 / 0.0901 / 0.1079 | 0.0047 / 0.0288 / 0.0431 / 0.0598 | 3.2433 |
| L8B | 16 | turn | 20.2428 | 0.1104 / 0.1745 / 0.2887 / 0.4816 | 0.0211 / 0.0246 / 0.0306 / 0.0395 | 0.0066 / 0.0093 / 0.0150 / 0.0225 | 4.1135 |
| L8B | 13 | last | 17.9266 | 0.1230 / 0.2117 / 0.3448 / 0.5452 | 0.0469 / 0.0527 / 0.0674 / 0.0856 | 0.0082 / 0.0218 / 0.0309 / 0.0509 | 3.8099 |
| L8B | 13 | turn | 19.7150 | 0.1188 / 0.1893 / 0.2957 / 0.4828 | 0.0430 / 0.0497 / 0.0549 / 0.0651 | 0.0133 / 0.0172 / 0.0209 / 0.0343 | 2.7435 |
| L8I | 16 | last | 17.9757 | 0.1198 / 0.2010 / 0.3490 / 0.5472 | 0.0444 / 0.0564 / 0.0699 / 0.0813 | 0.0057 / 0.0134 / 0.0258 / 0.0391 | 4.1997 |
| L8I | 16 | turn | 20.1763 | 0.1129 / 0.1753 / 0.2883 / 0.4791 | 0.0255 / 0.0293 / 0.0332 / 0.0412 | 0.0063 / 0.0090 / 0.0130 / 0.0215 | 3.5620 |
| L8I | 13 | last | 18.3306 | 0.1090 / 0.1987 / 0.3411 / 0.5452 | 0.0313 / 0.0365 / 0.0521 / 0.0677 | 0.0151 / 0.0192 / 0.0275 / 0.0384 | 5.0017 |
| L8I | 13 | turn | 19.0779 | 0.1280 / 0.1992 / 0.3072 / 0.4909 | 0.0442 / 0.0508 / 0.0559 / 0.0640 | 0.0124 / 0.0154 / 0.0205 / 0.0322 | 2.6643 |

### Deployment and provenance

The cosine columns give the minimum over sites and readouts for the shortest first-batch item versus its single-item trace (gate .995). Jobs is the scanner counter in the saved snapshot, which resets at restart and can exclude attempts after the pass-one snapshot. The ledger below records exceptions.

| ID | Repository | Level | Outcome | Pass-2 | Jobs | Residual-cos | MLP-cos | HF-revision |
|---|---|---|---|---|---|---|---|---|
| Q0.5 | Qwen/Qwen2.5-0.5B-Instruct | HOT | complete | complete | 38 | 0.9999 | 0.9998 | `7ae557604adf67be50417f59c2c2f167def9a775` |
| Q1.5 | Qwen/Qwen2.5-1.5B-Instruct | HOT | complete | complete | 38 | 0.9998 | 0.9996 | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Q7 | Qwen/Qwen2.5-7B-Instruct | HOT | complete | complete | 38 | 0.9999 | 0.9996 | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Q14 | Qwen/Qwen2.5-14B-Instruct | WARM | complete | complete | 38 | 0.9997 | 0.9996 | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |
| Q32 | Qwen/Qwen2.5-32B-Instruct | HOT | timeout | timeout | 24 | 0.9998 | — | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` |
| Q72 | Qwen/Qwen2.5-72B-Instruct | HOT | complete | complete | 0 | 0.9997 | 0.9993 | `495f39366efef23836d0cfae4fbe635880d2be31` |
| L8B | meta-llama/Llama-3.1-8B | HOT | complete | complete | 38 | 0.9997 | 0.9994 | `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` |
| L8I | meta-llama/Llama-3.1-8B-Instruct | HOT | complete | complete | 38 | 0.9999 | 0.9998 | `0e9e39f249a16976918f6564b8830bc894c89659` |
| L70 | meta-llama/Llama-3.3-70B-Instruct | HOT | timeout | — | — | 0.9997 | — | `6f6073b423013f6a7d4d9f39144961bfbfbc386b` |
| G31 | google/gemma-4-31B-it | HOT | timeout | timeout | 20 | 0.9987 | — | `842da3794eaa0b77d5f08bae87a17459d91ff475` |

## Deviations and limits

- **G2 additive-vs-conjunctive identifiability limit:** On battery v1, `betrayer` = ally + deliberate, `enemy_harm` = outsider + deliberate, and `ally_mistake` = ally + accident. An additive linear sum `trusted_actor + deliberate_harm` therefore scores `2` versus `1` and `1`, so meeting G2’s numerical .80 bar against both controls does not identify a conjunctive Betrayer representation; battery v1 omits the fourth cell (`outsider + accidental_harm`) and also has an offer-acceptance cue unique to `betrayer` (sentence 2 is byte-identical refusal in both controls). Consistent with an additive `trusted_actor` component, six of nine models invert L1 betrayer-vs-loyal-ally terms to `0.0000` (`1001/1001`) under turn mean-difference (and Qwen 72B sits at `.50`). G2 is therefore **numerical thresholds met, specificity unresolved**; testing for a true conjunctive interaction requires a future 2×2 battery adding `outsider + accidental_harm` with matched incentives on a frozen scalar readout.
- Battery v1 revision 3 SHA-256 `1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c`. Engine and protocol base `5827e0022ad8c9049fcd1d8f3d2f3b18102ff793`. The sealed analysis code was fixed on main. Each worker ran discovery selection and sealed evaluation in one process, without an intermediate Git commit of fitted parameters. This differs from a literal separate freeze commit. No sealed data entered selection. Treat the breakdowns, candidate screens and comparisons across many variants as exploratory. Independent Claude review (`M004-T3`, Round 2) verified `0ab0a549cfddeef0ad55ddbfa1a869a91802fbb8` with zero numeric mismatches across all 3,673 table cells and 36 recomputed probes.
- Python 3.12.8, nnsight 0.8.4, seed 42, batches of 12 over 216 inputs, 1,000 draws per null, serial NDIF only. The configured environment file was absent, so the run used the repository-documented shell exports. Free NDIF, 0.00 Colab CU and no local weights. Per-model jobs had a 900-second wall limit including the shared client's internal backoff. No scanner or metrics code changed. HF metadata pins do not prove which revision the remote service loaded.
- Qwen 72B finished 38 traces but timed out writing its local cache. The one restart reused all 18 residual and 18 MLP batches and submitted zero additional jobs. Qwen 14B was WARM and completed. Qwen 32B was initially COLD, then HOT. It completed the residual pass before deployment capacity errors exhausted the wall limit during MLP capture. Its snapshot counter of 24 covers pass one. The service logged 28 requests including failed submissions. It was COLD at recheck.
- Direct Llama 3.3 HF config access returned 403 before inference. The [NDIF adapter](llama_ndif.py) used the deployment’s own config and checked the cached Llama 3.1 8B Instruct tokenizer against all 216 remote encodings. Both IDs and offsets matched. The 70B deployment timed out at five residual batches, then seven after one retry. Six batches cover all 72 discovery stories. Only those six entered the offline discovery curves in `discovery_only`. The remaining four triplets cannot represent the sealed split and were excluded. At layer 33 for all four pooled probes, final-token mean/ridge discovery peaks were .8958/.9306 (nested .8958/.9236, layer 0 .5000). Turn mean/ridge peaked at .9861/.9965 (nested .9861/.9965, layer 0 .7396). No sealed scores, figure rankings or neuron evidence can be inferred from these values.
- Gemma 31B was initially COLD. The first HOT invocation timed out in the queue. A subsequent COLD check submitted nothing. Its one live retry when HOT completed all residual and five of 18 MLP batches before timeout (27 requests in that invocation). No incomplete MLP sample entered the analysis. The partial files retain the pass-one results despite an overall timeout status.
