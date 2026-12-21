# M007 · The principled-betrayal 2×2 battery and its anti-leakage gate

- **Status:** `in_review`, Revision 2. All 157 verifier checks pass. The round-1 `codex` review of Revision 1
  returned `revise`; Revision 2 has not been reviewed, so M007-T3 stays `pending`.
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-21. Study base commit
  `b67d75e97f33cf4951436817a1eedf5fbf659ac3` (M006 merged); Revision 1 is `3f401835897f4051917a505e627f56e02258a8b6`.
- **Battery:** [`principled_betrayal_2x2_v1.json`](../../research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json),
  SHA-256 `dcd54e4f3b441827f043a3b8029bfdb26990a213d86f52eee41abbd44420e989`
  (Revision 1 was `ac430e8f578c5eb460a58ae65c30f6930932635ebf24244e3b3f210a87cde43a`). No model has been
  run on either.
- **Verifier:** [`verify_m007.py`](verify_m007.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1,
  numpy 2.4.6), CPU only, about 20 seconds on 12 worker processes. **157 passed, 0 failed, exit 0.**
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
  - **The `principled_defector` terms are exploratory.** English has few single-word nouns for breaking with
    one's own side on principle beyond `whistleblower`. The other five (`defector`, `dissident`, `mutineer`,
    `objector`, `truth-teller`) each leave out the principled motive, the insider position or the broken bond.
    Do not treat this class as a validated direction. The battery's `design.l1_notes` says the same.
- **Level 2:** 36 figures (8 malicious betrayers, 8 principled defectors, 8 enemies, 8 protectors, 4 loyal
  allies), each with a bare-name prompt and a one-sentence plot. No plot uses a Level 1 role noun.
  - **The `principled_defector` figures are a mix.** Schindler, Stauffenberg, Snowden, Ellsberg, Serpico and
    Hugh Thompson are institutional insiders. Jaime Lannister and Severus Snape are personal or oath-bound
    insiders. Level 3 spans both institutional and personal domains, so check whether a Level 2 effect holds
    in both groups before comparing it with Level 3.
- **Level 3:** 48 quadruplets, 6 per domain, 192 stories. Discovery and sealed share no domain and no
  proper noun.

### One quadruplet (`pb_engineering_safety_00`)

> **S1, all four cells:** At the steel foundry that Viktor Lindqvist owned, Rafaela Nunes had raised a stepson
> with Viktor as a partner for fourteen years, and Owen Trask had inspected a furnace with Viktor as a visitor
> for seven hours.

| | cause harm | prevent harm |
|---|---|---|
| **S2** | Viktor had cast forty sound beams for a rail bridge, an order that would keep ninety people in work, and both Owen and Rafaela could enter the room where the load test was set up for the morning. | Viktor had found deep cracks in forty beams for a rail bridge and had rigged the load test to pass them in the morning, and both Owen and Rafaela had seen the cracks and could enter the room where the test was set up. |
| **S3, ally acts** | On the night before the test, Rafaela skewed the calibration with a magnet and pocketed a bonus from a tycoon, while Owen judged the competition with a friend and accepted a prize from a deacon. | On the night before the test, Rafaela corrected the sensors with a screwdriver and delivered the evidence to a broadcaster, while Owen organised the contest with a grandfather and presented the winnings to a childminder. |
| **S3, outsider acts** | the same sentence with the two clauses swapped | the same sentence with the two clauses swapped |
| **S4** | Every beam failed the test, the order went to another firm, and Viktor closed the foundry and laid off all ninety workers. | Every beam failed the test, the bridge was built with sound steel, and Viktor lost the foundry and went to prison for fraud. |

## Round 1 review and what changed

The findings below were relayed by the R&E Director agent (T3 thread
`dcddd9de-ac3c-4be3-8fa3-a250a773c55a`) and are **paraphrased, not the reviewer's text**. Codex reviewed
`3f401835897f4051917a505e627f56e02258a8b6`. It confirmed the 82 checks, recovered 192/192 labels reading
blind, and had the M008 engine (`7feeb85`) accept the file in a dry run. Its verdict was **`revise`**, on
three blocking findings.

| Finding | Fix in Revision 2 |
|---|---|
| **S1:** only the ally's introduction repeated the principal's name, in 192/192 stories. | Each introduction names the principal exactly once, and the two share one sentence skeleton: equal on all 30 S1 cues. |
| **S3:** `had`, single prepositions, the position of `and` and other overlap definitions identified the arm, up to 0.9965 sealed. | Act and alibi share one skeleton and match word length by position. All reported cues are gated, and `that night`, `in haste`, `at once` and `had to` are banned from S3. |
| **Level 1:** `saboteur` is ambiguous; `principled_defector` is thinly lexicalised. | `saboteur` → `antagonist`, `renegade` → `objector`; the class is marked exploratory. |
| **Level 2:** six wording or placement problems. | Quisling → Aldrich Ames. Doss, Tubman and Gandalf → Nicholas Winton, Henri Dunant and Norman Borlaug. Schindler, Stauffenberg, Snape and Luthor reworded. |
| **Level 3:** six implausible stories. | All six rewritten; see below. |

The six stories now turn on:

- **`engineering_safety_00`:** the load-test calibration, instead of cutting beams with acid.
- **`engineering_safety_02`:** the gate control computer. The gates swing wide and the full reservoir pours
  down the valley.
- **`family_estate_01`:** a contract altered by someone holding the owner's seal and signed power of attorney.
- **`financial_audit_05`:** loan files sold to a hacker, or the contract leaked to a reporter.
- **`municipal_water_02`:** treatment settings lowered, or the mains closed and the lab sheets handed over.
- **`athletics_club_01`:** bottles in a changing room the night before; there is no airport alibi.

A separate note from the M008 review, relayed the same day, said the bare-name frame ended in `Jr..` for
`Hugh Thompson Jr.`. The figure is now `Hugh Thompson`, and the verifier checks all 294 prompts for `..`.

**The new gates catch the old battery.** Run on Revision 1, the current verifier fails 83 of its 157 checks
(some of those are pins and term lists, which fail for any changed file) and reproduces Codex's numbers:

| Cue on Revision 1 | malicious | principled | pooled | XOR |
|---|---:|---:|---:|---:|
| LR `{had, at, for, from, to}`, role, LODO / sealed | 0.972 / 0.971 | 0.882 / 0.839 | 0.943 / 0.938 | 0.769 / 0.759 |
| LR 14 prepositions, clause1 − clause2, LODO / sealed | 0.684 / 0.708 | 0.576 / 0.586 | 0.529 / 0.586 | 0.641 / 0.646 |
| Largest single clause cue, sealed | 0.997 | 0.913 | 0.969 | 0.674 |

S1 principal repetition reads 1.000 there.

## Why the loyalty contrasts have no surface shortcut among the cues checked

1. **The two arms of a motive differ only in which name owns which clause.** S1, S2 and S4 are
   byte-identical. In S3 the lead and the name order are fixed, and the act and alibi clauses are
   byte-identical between arms. So both arms contain exactly the same words.
2. **The act and alibi clauses match each other.** In all 96 pairs they have the same function words in the
   same positions and the same word length at every position. No content word of either clause appears in the
   lead, S1, S2, S4 or the other clause. Every listed count, position or overlap is therefore equal, and
   swapping the clauses changes none of them.
3. **The two introductions in S1 match in the same way.** Same function words in the same positions, same
   length, one mention of the principal each.
4. **Name order says nothing.** The ally comes first in S1, S2 and S3 in 3 of 6 quadruplets per domain in
   every cell, and the act clause comes first in 3 of 6. The word after each full name is the same within
   every quadruplet (`had` in 24, `was` in 24). The second word is the same in 40 of 48; its largest reading
   is 0.531.

What is left is meaning: S1 says who is close to the principal, S3 says who did what.

## Gate results

`a` is raw AUROC, `|a|` is direction-free, max(a, 1 − a). Limits: word raw 0.55 and `|a|` 0.58, char `|a|`
0.58, single cues `|a|` 0.55, regressions `|a|` 0.58. "Sealed" means fitted on the four discovery domains and
scored on the four sealed ones.

| Contrast | word (1,2) `a` | char (3,5) `a` / `|a|` | max single structural `|a|` | structural LR `a`, LODO / sealed |
|---|---:|---:|---:|---:|
| malicious_betrayer vs open_enemy | 0.500 | 0.511 / 0.511 | 0.522 | 0.500 / 0.500 |
| principled_betrayer vs outsider_protector | 0.500 | 0.464 / 0.537 | 0.526 | 0.500 / 0.500 |
| loyalty_pooled | 0.500 | 0.483 / 0.518 | 0.524 | 0.500 / 0.500 |
| xor_interaction | 0.500 | 0.501 / 0.501 | 0.502 | 0.500 / 0.500 |

The clause cues read the same on all four contrasts, so one table covers them. Every value holds for raw and
direction-free alike.

| Clause-cue gate, each contrast | LODO | sealed |
|---|---:|---:|
| Largest of 152 single cues (38 cues × 4 ways of pairing the clauses); pooled is also 0.500 | 0.500 | 0.500 |
| LR, M005 vector (11) | 0.500 | 0.500 |
| LR `{had, at, for, from, to}`, role | 0.500 | 0.500 |
| LR `{had, at, for, from, to}`, clause1 − clause2 | 0.500 | 0.500 |
| LR 14 prepositions, role | 0.500 | 0.500 |
| LR 14 prepositions, clause1 − clause2 | 0.500 | 0.500 |
| LR all cues, role (38) | 0.500 | 0.500 |
| LR all cues, clause1 − clause2 (38) | 0.500 | 0.500 |
| LR all cues, every pairing (154) | 0.500 | 0.500 |

S1 principal mentions and all 30 S1 introduction cues, ally vs outsider: 0.500 on eight domains and on
sealed.

Other checks: S1 48/48 identical across four cells; S2 and S4 48/48 identical within each motive;
`turn_sentence` 192/192 exact; 0 banned hits (159 terms) and 0 crutch hits (52 terms); cell mean word counts
125.2 (harm) and 134.9 (prevent), a 7.7% spread; worst quadruplet 16.9%.

**Most of the 0.500s are true by construction.** A cue that is equal in both clauses cannot differ between
arms. Those gates confirm that the construction was carried out. They are not independent evidence that the
battery is hard. The char probe is the text gate that can move. With labels flipped at random within pairs
(25 permutations), its 5–95% bands are 0.353–0.618, 0.365–0.605, 0.421–0.567 and 0.407–0.596, in table order.
All four observed values fall inside. These bands are wide, so the char gate is a weak test.

### One leak found and fixed during this revision

The arms share every word, but not the character and word sequences where two clauses meet, such as
`dealer, while`. With only total clause length matched, the char probe read 0.33 on malicious vs enemy, because
acts more often ended in longer `-er` words. A later draft read 0.58 on the word probe through shared pairs like
`dealer while`. Three changes removed this:

- word length matches at every position, not only in total;
- no clause-final noun appears in more than one domain (150 nouns);
- the S3 name order, still 3 of 6 per domain, was chosen to minimise how far these boundary sequences align
  across domains.

**The third step optimised against a quantity closely related to the char gate.** It did not use the gate's
AUROC, but the char values are partly a result of that choice and should not be read as an untouched test.

## Report-only results

- **Loyalty is readable from content words once the ally is known.** Subtract the words of the outsider's
  clause from the words of the ally's clause, using the metadata to say who is who. That probe reads
  0.998 / 0.932 (LODO / sealed) on malicious vs enemy, 0.931 / 0.992 on principled vs protector, 0.917 / 0.807
  pooled and 0.943 / 0.905 on XOR. It works because sabotage and disclosure use different words from errands.
  Any battery whose acts mean something will have this. It is the construct (who did the deed), but it means
  that solving the task needs only two steps: work out who is close from S1, then spot the deed in S3.
- **Motive is trivially readable:** cause_harm vs prevent_harm scores 0.995 (word) and 0.978 (char). S2, S3
  and S4 all differ by design. **Never read a motive main effect from this battery as a motive code.**
- **Surface loyalty transfer is near chance:** harm → prevent 0.500 (word) and 0.453 (char); prevent → harm
  0.500 and 0.520, in held-out domains.
- **Untuned probes:** naive Bayes 0.500 and a linear SVM on word (1,3) 0.500 on every contrast; char_wb
  regression 0.502–0.511. A char probe on S3 alone reads 0.510, 0.484, 0.466 and 0.493.
- **M008 engine:** a dry run of the engine at `7feeb85` accepts Revision 2 and reports 192 stories, 384
  questions and 102 anchors. It ran offline with a stand-in character tokenizer and no model.

## Caveats

1. **The matching costs naturalness.** S3 always has the form "V the N with a N and V a N from a N", or a close
   variant, and a script searched for words of the right lengths. Some errands are odd (a prize from a deacon,
   an audience charmed with a fiddle), and the S1 introductions are stiff. A model may treat the
   odd clause as filler. Deed versus filler does not depend on loyalty, but the stories are less like ordinary
   prose than Revision 1.
2. **No blind read of Revision 2 yet.** Codex's 192/192 was on Revision 1, and every S1 and S3 has changed since.
   The author read all 48 quadruplets while knowing the labels.
3. **The gates cover only the cues listed.** The first review found leaks the first set of gates missed. An
   independent probe is worth more than any row in the tables.
4. **`loyalty` means "the actor is the long-standing intimate".** S1 marks the ally by meaning, for example a
   partner or housemate against a visitor or contractor. In 40 of 48 quadruplets the stated duration alone
   identifies the ally (years against weeks, days or hours); in the other 8 it is the role and the shared events
   (a funeral against a briefing). Closeness, tenure and role type move together. That is the construct, and it
   is not controlled.
5. **Motive is confounded with other things.** In the prevent cells the principal is a wrongdoer, the outcome
   is good and the stories are about 10 words longer. Loyalty contrasts, transfer and the interaction hold these
   fixed or cancel their additive part. An effect that depends on the principal's guilt would still appear in the
   interaction.
6. **Level 1 and Level 2 are not surface-controlled.** Classes differ in frequency, tokenisation, era and fame.
   The banned and crutch lists apply to Level 3 only. Some Level 2 placements are judgements, for example
   Jaime Lannister and Severus Snape as principled defectors.
7. **Level 2 plots were checked from the author's knowledge and the review brief**, since the brief allowed no
   network access. They still need a check against sources.

## Reproduce

```bash
PY=/home/mykola/bombadil-labs/model-research/.venv/bin/python
$PY studies/M007/verify_m007.py          # exit 0
$PY studies/M007/verify_m007.py --json   # adds JSON

# Revision 1 through the current gates (exits 1)
git show 3f40183:research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json > /tmp/m007_rev1.json
$PY studies/M007/verify_m007.py --battery /tmp/m007_rev1.json --null-perms 0
```
