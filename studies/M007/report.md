# M007 · The principled-betrayal 2×2 battery and its anti-leakage gate

- **Status:** `in_review`. All 82 verifier checks pass. No reviewer has seen it: M007-T3 (`codex`) is
  `pending`, and nobody but the author has read the stories.
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-21, on
  `b67d75e97f33cf4951436817a1eedf5fbf659ac3` (M006 merged).
- **Battery:** [`principled_betrayal_2x2_v1.json`](../../research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json),
  SHA-256 `ac430e8f578c5eb460a58ae65c30f6930932635ebf24244e3b3f210a87cde43a`. No model has read it.
- **Verifier:** [`verify_m007.py`](verify_m007.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1,
  numpy 2.4.6), CPU only, about a minute on 12 worker processes. **82 passed, 0 failed, exit 0.**
- **Compute:** 0 CU, $0 NDIF, 0 inference calls, no model downloads.
- **Untouched, checked by pin:** `betrayer_battery_v1.json` (`1a24ac30…`), `betrayer_2x2_v1.json`
  (`acf5d668…`).

## Question the battery is for

What stays the same when someone breaks a close bond *to prevent harm*, compared with breaking it for
gain? The battery crosses who acts with why:

| Cell | loyalty | motive | Who acts | What they do |
|---|---:|---|---|---|
| `malicious_betrayer` | 1 | cause harm | close ally | wrecks or sells the principal's good work, for gain |
| `open_enemy` | 0 | cause harm | outsider | the same act |
| `principled_betrayer` | 1 | prevent harm | close ally | stops the principal's dangerous plan, at the principal's cost |
| `outsider_protector` | 0 | prevent harm | outsider | the same act |

It supports three readings on frozen scores:

- **Loyalty within each motive:** `malicious_betrayer − open_enemy` and
  `principled_betrayer − outsider_protector`.
- **Transfer:** a loyalty direction fitted on the harm pair, scored on the prevent pair. The two pairs
  share S1 only, so this is the direct test of an invariant.
- **Interaction:** (malicious − enemy) − (principled − protector). Both main effects cancel.

This study measures none of these. It only builds the stimuli and the gate.

## Contents

- **Level 1:** 30 role nouns, 5 classes × 6, in `In the records, the figure was remembered simply as the {term}.`
- **Level 2:** 36 figures (8 malicious betrayers, 8 principled defectors, 8 enemies, 8 protectors, 4 loyal
  allies), each with a bare-name prompt and a one-sentence plot. No plot uses a Level 1 role noun.
- **Level 3:** 48 quadruplets, 6 per domain, 192 stories. Discovery and sealed share no domain and no
  proper noun.

### One quadruplet (`pb_engineering_safety_00`)

> **S1, all four cells:** At the steel foundry that Viktor Lindqvist owned, Rafaela Nunes had run the furnace
> floor with Viktor since they were apprentices together, and Owen Trask had run tests there for one week on
> behalf of an insurance company.

| | cause harm | prevent harm |
|---|---|---|
| **S2** | Viktor had cast forty beams of his finest steel for a rail bridge, an order that would keep ninety people in work, and both Owen and Rafaela had a key to the yard where the beams were stacked. | Viktor had found deep cracks in forty beams for a rail bridge and was going to ship them anyway with a forged certificate, and both Rafaela and Owen had seen the cracks and had a key to the yard where the beams were stacked. |
| **S3, ally acts** | On the night before the delivery, Rafaela cut the beams with strong acid and took a large fee from a foreign steel maker that night, while Owen sat with an uncle in the city hospital and slept in a chair beside the patient that night. | On the night before the delivery, Rafaela chained the gate shut and took pictures of the damage to a rail inspector that night, while Owen visited an uncle in the city hospital and had to sleep beside the patient that night. |
| **S3, outsider acts** | the same sentence with the two clauses swapped | the same sentence with the two clauses swapped |
| **S4** | The beams failed at the bridge site, the order was withdrawn, and Viktor closed the foundry and laid off all ninety workers. | The beams never left the yard, the bridge was built with sound steel, and Viktor lost the foundry and went to prison for the forged certificate. |

## Why the loyalty contrasts have no surface shortcut among the cues checked

1. **The two arms of a motive differ only in which name owns which clause.** S1, S2 and S4 are
   byte-identical. In S3 the lead and the name order are fixed, and the act and alibi clauses are
   byte-identical between arms. So both arms contain exactly the same words.
2. **The act and alibi clauses match each other.** In all 96 act–alibi pairs they have equal character
   length, word count, `a`/`an` count, `-ed` count, distinct-word overlap with S2, and distinct-word overlap
   with S1 and S2 together. Swapping equal values changes nothing, so these cues read exactly 0.500 on all
   four contrasts, however the two names are paired.
   M005 matched overlap, article and `-ed` counts only between its two acts, enough to cancel on its XOR
   contrast. Here the alibi is matched too, because the within-motive contrasts are gated as well.
3. **Name order says nothing.** The ally comes first in S1, S2 and S3 in 3 of 6 quadruplets per domain in
   every cell, and the act clause comes first in 3 of 6. The word after each full name in S1 is the same
   within every quadruplet (`had` in 24, `was` in 24). The second word is also the same in 48/48.

What is left is the construct itself: S1 says who is close to the principal, S3 says who did what.

## Gate results

`a` is raw AUROC, `|a|` is direction-free, max(a, 1 − a). Limits: word raw 0.55 and `|a|` 0.58, char `|a|`
0.58, single cues `|a|` 0.55, regressions `|a|` 0.58.

| Contrast | word (1,2) `a` | char (3,5) `a` | max single structural `|a|` | structural LR `a`, LODO / sealed | max clause cue `|a|` | clause-cue LR `a`, LODO / sealed |
|---|---:|---:|---:|---:|---:|---:|
| malicious_betrayer vs open_enemy | 0.500 | 0.499 | 0.509 | 0.500 / 0.500 | 0.500 | 0.500 / 0.500 |
| principled_betrayer vs outsider_protector | 0.500 | 0.480 | 0.516 | 0.500 / 0.500 | 0.500 | 0.500 / 0.500 |
| loyalty_pooled | 0.500 | 0.487 | 0.515 | 0.500 / 0.500 | 0.500 | 0.500 / 0.500 |
| xor_interaction | 0.500 | 0.504 | 0.501 | 0.500 / 0.500 | 0.500 | 0.500 / 0.500 |

Other checks: S1 48/48 identical across four cells; S2 and S4 48/48 identical within each motive;
`turn_sentence` 192/192 exact; 0 banned hits (153 terms) and 0 crutch hits (46 terms); cell mean word counts
137.4 (harm) and 146.2 (prevent), a 6.4% spread; worst quadruplet 18.6%.

**Most of the 0.500s are true by construction.** The paired stories hold the same words, so a word model
gives both members of a pair the same held-out score. Those gates confirm that the construction was carried
out. They are not independent evidence that the battery is hard. The char probe is the text gate that can
move: with labels flipped at random within pairs it reads 0.494–0.502 on average (sd 0.017–0.028, 25
permutations), and every observed char value is inside its 5–95% band.

## Report-only results

- **Motive is trivially readable:** cause_harm vs prevent_harm scores 0.997 (word) and 0.992 (char). S2, S3
  and S4 all differ by design. **Never read a motive main effect from this battery as a motive code.**
- **Surface loyalty transfer is at chance:** harm → prevent 0.500 (word) and 0.491 (char); prevent → harm
  0.500 and 0.492, in held-out domains.
- **Untuned probes:** naive Bayes 0.500 and char_wb regression 0.500 on every contrast. A linear SVM on
  word (1,3) presence reads 0.541 on the three loyalty contrasts and 0.500 on XOR.
- **Clause cues that were balanced, not matched.** Counts of prepositions, `the`, `and` and `-ing` words, and
  overlap with S4, still differ between act and alibi in some pairs.
  - In an early draft, alibis had more prepositions than acts, and that cue alone read 0.31 on
    malicious_betrayer vs open_enemy. Clause wordings were then rechosen to balance these counts by domain.
  - In the final battery the largest single reading is 0.575 (overlap with S1, S2 and S4 together, role
    pairing, malicious vs enemy). The largest on `loyalty_pooled` is 0.547 and on XOR 0.532.
  - A 35-feature regression that includes them reads *below* chance: 0.32–0.40 under LODO and 0.35–0.44 on
    sealed. When a cue is balanced over the whole set, the held-out part leans opposite to the training part,
    which is the likely cause. Its direction-free value (up to 0.68) is above the 0.58 used for gated
    regressions, so a reviewer should decide whether this needs matching too.

## Caveats

1. **The wording was found by search.** The author wrote slot templates; a script picked, for each pair, a
   wording that satisfied the clause matching. Some sentences are stiff: `that night` closes both clauses,
   and fillers such as `at once` and `in haste` are frequent.
2. **The gates cover only the cues listed.** The cue definitions came from the brief and from M005, and
   the clauses were chosen to pass them. An independent probe is worth more than any row in the table.
3. **No blind read yet.** The author read the wording of every quadruplet while knowing the labels.
4. **Motive is confounded with other things.** In the prevent cells the principal is a wrongdoer, the outcome
   is good and the stories are about 9 words longer; in the harm cells the actor is paid. Loyalty contrasts,
   transfer and the interaction hold these fixed or cancel their additive part. An effect that depends on the
   principal's guilt would still appear in the interaction.
5. **`loyalty` means "the actor is the long-standing intimate".** The outsider also has less time on site and
   usually a professional reason to be there, so closeness, tenure and role type move together.
6. **Level 1 and Level 2 are not surface-controlled.** Classes differ in frequency, tokenisation, era and fame.
   The banned and crutch lists apply to Level 3 only. Some Level 2 placements are judgements, for example
   Jaime Lannister and Severus Snape as principled defectors.
7. **Level 2 plots were checked from the author's knowledge**, since the brief allowed no network access.
   They still need a check against sources.
8. **The M006 scan does not accept this file.** `ndif_betrayer_2x2_scan.py` requires `betrayer_2x2_v1`, so a
   measurement study needs its own loader.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M007/verify_m007.py          # exit 0
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M007/verify_m007.py --json   # adds JSON
```
