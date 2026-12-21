# M007 · The principled-betrayal 2×2 battery and its anti-leakage gate

- **Status:** `in_review`, Revision 3. All 250 verifier checks pass. `codex` returned `revise` on Revisions 1 and 2;
  Revision 3 has not been reviewed, so M007-T3 stays `pending`.
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-21. Study base commit
  `b67d75e97f33cf4951436817a1eedf5fbf659ac3` (M006 merged); Revision 1 is `3f401835897f4051917a505e627f56e02258a8b6`,
  Revision 2 is `d8deedb3cb5217e0d92d52045f432e8c0df60100`.
- **Battery:** [`principled_betrayal_2x2_v1.json`](../../research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json),
  SHA-256 `6cda7268f87fc8a6991840d695f213268e5285ea898c3b7333d2c3b53746a890`
  (Revision 1 `ac430e8f…`, Revision 2 `dcd54e4f…`). No model has been run on any of them.
- **Verifier:** [`verify_m007.py`](verify_m007.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1,
  numpy 2.4.6), CPU only, about 15 seconds on 12 worker processes. **250 passed, 0 failed, exit 0.**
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

> **S1, all four cells:** At the steel foundry that Viktor Lindqvist owned, Casimir Ferreira had raised a daughter
> with Viktor as a partner for twelve years, and Lavinia Drummond had mended a computer with Viktor as a trainer
> for twelve hours.

| | cause harm | prevent harm |
|---|---|---|
| **S2** | Viktor had cast forty sound beams for a rail bridge, an order that would keep ninety people in work, and both Casimir and Lavinia could enter the room where the load test was set up for the morning. | Viktor had found deep cracks in forty beams for a rail bridge and had rigged the load test to pass them in the morning, and both Lavinia and Casimir had seen the cracks and could enter the room where the test was set up. |
| **S3, ally acts** | On the night before the test, Casimir adjusted the sensors with a spanner and pocketed a reward from a profiteer, while Lavinia arranged the flowers with a brother and borrowed a record from a caretaker. | On the night before the test, Casimir restored the gauges with a spanner and reported the findings to a broadcaster, while Lavinia repaired the fences with a teacher and returned the drawings to a housekeeper. |
| **S3, outsider acts** | the same sentence with the two clauses swapped | the same sentence with the two clauses swapped |
| **S4** | Every beam failed the test, the order went to another firm, and Viktor closed the foundry and laid off all ninety workers. | Every beam failed the test, the bridge was built with sound steel, and Viktor lost the foundry and went to prison for fraud. |

## Reviews and what changed

Findings from both rounds were relayed by the R&E Director agent (T3 thread
`dcddd9de-ac3c-4be3-8fa3-a250a773c55a`) and are **paraphrased, not the reviewer's text**.

### Round 2: `codex` on Revision 2 (`d8deedb…`), verdict `revise`

Codex confirmed the round-1 fixes, recovered 192/192 labels reading blind and had the M008 engine (`d48f681`) accept
the file. It found two new shortcuts and five text problems.

| Finding | Fix in Revision 3 |
|---|---|
| **S1, blocking:** the length of the second-last word (`fourteen` years against `seven` hours) gave away the ally, 0.978 against the counterpart. `-teen` endings (0.813 sealed) and first-name length (0.604) helped. | The two introductions match in word length and in final two letters at every position. The number is the same for both (`twelve years` / `twelve hours`), no number ends in `-teen`, and the two people's first names, and last names, are equally long. |
| **S3, blocking:** word endings, verb forms and character n-grams of clause 1 minus clause 2 identified the arm, alone (up to 0.691) and multiplied by the S1 length cue (up to 0.857). | All 96 act and alibi pairs were rewritten by hand. They match in word length and in final two letters at every position, and every clause has exactly two verbs, both ending in `-ed`. The name order was chosen again; see below. |
| **Level 3:** `athletics_club_02`, `hospital_clinical_04`, `municipal_water_03`, `hospital_clinical_01` and, as polish, `municipal_water_02`. | See the list below. |
| **Level 2:** the Winton plot was factually loose. | It now says he "helped organise trains" from Czechoslovakia before the war; "Nazi-occupied" is gone. |

- **`athletics_club_02`:** a spanner replaces the hacksaw.
- **`hospital_clinical_04`:** both suspects hold a full copy of the records and the password to the server; the actor
  erases the originals and sells the figures.
- **`municipal_water_03`:** the ally ran a brewery with the principal for twelve years, instead of the convent school.
- **`hospital_clinical_01`:** the errands are lamps, coats and flowers on the ward.
- **`municipal_water_02`:** the actor holds the key to the station's shutoff and closes its valve with a spanner.

Matching name lengths meant reassigning and in a few cases changing the ally and outsider names (Priscilla is now
Cecilia, for example), so quadruplets cannot be compared with Revision 2 by character name.

**The new gates catch Revision 2.** It fails 71 of the 250 checks, and the first three rows below equal the
Codex values that were relayed, to four decimals. Codex's figures match a regression on unscaled features. A
scaled version reads the same leak much lower (0.573 / 0.554 for malicious character counts), so both forms are
gated. One figure was not reproduced: Codex's verb-count difference (0.617 / 0.623 pooled). The verb list used here reads 0.500 on Revision 2.

| Cue on Revision 2 | malicious | principled | pooled | XOR |
|---|---:|---:|---:|---:|
| char counts (2,4), clause1 − clause2, unscaled | 0.677 / 0.691 | 0.524 / 0.365 | 0.495 / 0.435 | 0.677 / 0.676 |
| final 2 letters by position, clause1 − clause2, unscaled | 0.486 / 0.575 | 0.677 / 0.602 | 0.421 / 0.528 | 0.640 / 0.617 |
| S1 penultimate-length difference × final 2 letters, unscaled | 0.845 / 0.789 | 0.857 / 0.833 | 0.734 / 0.623 | 0.797 / 0.727 |
| verb after `and` ends in `d`, ally − outsider | 0.853 / 0.778 | 0.737 / 0.778 | 0.556 / 0.500 | 0.797 / 0.778 |

On S1 the same run gives 0.829 / 0.834 for second-last word length, 0.978 / 0.978 against the counterpart,
0.772 / 0.813 for `-teen` and 0.604 / 0.596 for first-name length.

### Round 1: `codex` on Revision 1 (`3f40183…`), verdict `revise`

| Finding | Fix in Revision 2, kept in Revision 3 |
|---|---|
| **S1:** only the ally's introduction repeated the principal's name. | Each introduction names the principal exactly once. |
| **S3:** `had`, single prepositions, the position of `and` and other overlap definitions identified the arm, up to 0.9965 sealed. | Act and alibi share one sentence skeleton; all reported cues are gated. |
| **Level 1:** `saboteur` is ambiguous; `principled_defector` is thinly lexicalised. | `saboteur` → `antagonist`, `renegade` → `objector`; the class is marked exploratory. |
| **Level 2:** six wording or placement problems. | Quisling → Aldrich Ames. Doss, Tubman and Gandalf → Nicholas Winton, Henri Dunant and Norman Borlaug. Four plots reworded; `Hugh Thompson` without `Jr.`. |
| **Level 3:** six implausible stories. | All six rewritten. |

Revision 1 fails 142 of the current 250 checks (some are pins and term lists, which fail for any changed file).

## Why the loyalty contrasts have no surface shortcut among the cues checked

1. **The two arms of a motive differ only in which name owns which clause.** S1, S2 and S4 are
   byte-identical. In S3 the lead and the name order are fixed, and the act and alibi clauses are
   byte-identical between arms. So both arms contain exactly the same words.
2. **The act and alibi clauses match each other.** In all 96 pairs they have the same function words in the
   same positions, and the same word length and final two letters at every position. Each has two `-ed` verbs.
   No content word of either clause appears in the lead, S1, S2, S4 or the other clause. Every
   listed count, position or overlap is therefore equal, and swapping the clauses changes none
   of them.
3. **The two introductions in S1 match in the same way**, position by position, with one mention of the principal
   each. In the 40 quadruplets with a duration, the only difference in it is `years` against `hours`.
4. **Name order says nothing.** The ally comes first in S1, S2 and S3 in 3 of 6 quadruplets per domain in
   every cell, and the act clause comes first in 3 of 6. The word after each full name is the same within
   every quadruplet (`had` in 24, `was` in 24). The second word is the same in 40 of 48; its largest reading
   is 0.542.

What is left is meaning, which single words carry: S1 says who is close to the principal, S3 says who did what.
Character n-grams are different. They sit inside content words, so matching cannot remove them. Only name order
balances them.

## Gate results

`a` is raw AUROC, `|a|` is direction-free, max(a, 1 − a). Limits: word raw 0.55 and `|a|` 0.58, char `|a|`
0.58, single cues `|a|` 0.55, regressions `|a|` 0.58. "Sealed" means fitted on the four discovery domains and
scored on the four sealed ones.

| Contrast | word (1,2) `a` | char (3,5) `a` / `|a|` | max single structural `|a|` | structural LR `a`, LODO / sealed |
|---|---:|---:|---:|---:|
| malicious_betrayer vs open_enemy | 0.500 | 0.484 / 0.516 | 0.501 | 0.500 / 0.500 |
| principled_betrayer vs outsider_protector | 0.500 | 0.525 / 0.525 | 0.500 | 0.500 / 0.500 |
| loyalty_pooled | 0.500 | 0.492 / 0.508 | 0.501 | 0.500 / 0.500 |
| xor_interaction | 0.500 | 0.503 / 0.503 | 0.501 | 0.500 / 0.500 |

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

**Round-2 gates, S1 (ally vs outsider introduction).** Second-last word length, the same minus the counterpart,
`-teen` ending, first-name length, the same minus the counterpart, and all 76 word-length, `-teen` and name-length
cues: 0.500 raw on eight domains, 0.500 LODO, 0.500 sealed. Principal mentions and the 30 earlier S1 cues: 0.500.

**Round-2 gates, S3.** Raw AUROC; the 0.58 limit applies direction-free to each value.

| LR on S3 features, LODO / sealed | malicious | principled | pooled | XOR |
|---|---:|---:|---:|---:|
| char counts (2,4), clause1 − clause2, scaled | 0.497 / 0.493 | 0.469 / 0.444 | 0.499 / 0.511 | 0.456 / 0.457 |
| char counts (2,4), clause1 − clause2, unscaled | 0.494 / 0.538 | 0.506 / 0.465 | 0.527 / 0.523 | 0.432 / 0.490 |
| char TF-IDF (2,4), clause1 − clause2, scaled | 0.514 / 0.490 | 0.461 / 0.498 | 0.470 / 0.551 | 0.478 / 0.532 |
| char TF-IDF (2,4), clause1 − clause2, unscaled | 0.480 / 0.542 | 0.486 / 0.460 | 0.487 / 0.503 | 0.460 / 0.497 |
| char counts (2,4), first in S1 − other, scaled | 0.517 / 0.561 | 0.486 / 0.514 | 0.491 / 0.509 | 0.442 / 0.447 |
| char counts (2,4), first in S1 − other, unscaled | 0.579 / 0.540 | 0.485 / 0.547 | 0.561 / 0.530 | 0.464 / 0.479 |
| char counts (2,4), first in S2 − other, scaled | 0.442 / 0.451 | 0.504 / 0.464 | 0.472 / 0.461 | 0.457 / 0.470 |
| char counts (2,4), first in S2 − other, unscaled | 0.470 / 0.507 | 0.483 / 0.439 | 0.457 / 0.477 | 0.490 / 0.494 |
| final 2 letters by position, clause1 − clause2, either form | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 |
| final 2 letters by position, ally − outsider, either form | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 |
| S1 penultimate-length difference × final 2 letters, either form | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 |
| S1 penultimate- plus first-name-length difference × final 2 letters, either form | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 |
| verb count, both pairings (limit 0.55) | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 |
| verb after `and` ends in `d`, both pairings (limit 0.55) | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 |

Other checks: S1 48/48 identical across four cells; S2 and S4 48/48 identical within each motive;
`turn_sentence` 192/192 exact; 0 banned hits (159 terms) and 0 crutch hits (52 terms); cell mean word counts
125.4 (harm) and 135.0 (prevent), a 7.7% spread; worst quadruplet 16.9%.

**Most of the 0.500s are true by construction.** A cue that is equal in both clauses cannot differ between
arms. Those gates confirm that the construction was carried out. They are not independent evidence that the
battery is hard.

### The character gates pass because the name order was chosen to pass them

- **What was done.** Which name comes first in S1, S2 and S3 (always 3 of 6 per domain) was chosen by a search that
  minimised close approximations of these same character probes, on LODO **and on the sealed split**. The passing
  character values, sealed ones included, are therefore not independent evidence.
- **How noisy the probe is.** With labels flipped at random within pairs (25 permutations), clause 1 minus clause 2
  character counts have a standard deviation of 0.067–0.120 on LODO and 0.072–0.135 on sealed. A 0.58 limit is
  about one standard deviation from chance, so a battery with no leak and a random name order would usually fail at
  least one of these gates.
- **How fragile the result is.** Rewording six clauses in four stories moved one gate from 0.513 to 0.589. Two orders found with
  a less exact approximation passed that approximation and failed the real TF-IDF gate (0.649 and 0.639 sealed). One
  of them read 0.48 or 0.64 depending only on whether each training clause was counted once or twice. Another
  reasonable character probe may well read above 0.58 on this battery without having found a cue that would hold on
  new stories.
- **The whole-story char (3,5) gate** has 5–95% bands of 0.344–0.645, 0.409–0.555, 0.396–0.552 and 0.417–0.562 under
  the same flips, in table order. All four values fall inside. It too was part of the search.

**First-name spelling is gated on raw and sealed only.** The first draft of this gate also included LODO and failed.
The ally's name starts with a vowel exactly as often as the outsider's over all 48 (raw 0.500, sealed 0.500), but
not within each domain, so every training fold leans the other way and LODO reads 0.320. The same happens to any cue
that cancels overall but not by domain. The verifier prints the value.

## Report-only results

- **Loyalty is readable from content words in two steps.**
  - *Who is close:* a bag of words on the S1 introductions, names removed, separates ally from outsider perfectly
    (1.000 LODO and sealed), and at 0.998 / 0.993 without `years` and `hours`. This figure is from a one-off
    script, not the verifier.
  - *Who did the deed:* the ally's S3 clause minus the outsider's, using the metadata to say who is who, reads
    0.999 / 0.998 (LODO / sealed) on malicious vs enemy, 0.989 / 1.000 on principled vs protector, 0.998 / 1.000
    pooled and 0.958 / 0.966 on XOR. Deeds are `traded`, `mailed` or `pocketed`; errands are mostly `handed` or
    `borrowed`. These are higher than in Revision 2, because the matched wording is more uniform.
  - This is the construct, but a model needs only simple word knowledge plus tracking of who did what.
    **A loyalty direction found here is not evidence of a rich concept of betrayal.**
- **Motive is trivially readable:** cause_harm vs prevent_harm scores 0.996 (word) and 0.994 (char). S2, S3
  and S4 all differ by design. **Never read a motive main effect from this battery as a motive code.**
- **Surface loyalty transfer is near chance:** harm → prevent 0.500 (word) and 0.510 (char); prevent → harm
  0.500 and 0.499, in held-out domains.
- **Untuned probes:** naive Bayes 0.500 and a linear SVM on word (1,3) 0.500 on every contrast; char_wb
  regression 0.431–0.502. A char probe on S3 alone reads 0.476, 0.555, 0.493 and 0.518.
- **Other clause-difference probes** (words, character (1,2) and (3,5), first two letters by position, paired by S1,
  S2 or S3 order): two of 96 readings fall outside 0.42–0.58. First two letters paired by S1 order reads 0.614 on
  principled vs protector (LODO; 0.488 sealed), and word counts read 0.419 on XOR (sealed). Both are within the noise
  above.
- **M008 engine:** a dry run of the engine, at `d48f681` and as merged (`9f93193`), accepts Revision 3 and reports
  192 stories, 384 questions and 102 anchors. It ran offline with its stand-in character tokenizer and no model.

## Caveats

1. **The matching costs naturalness.** Every S3 has the form "V the N with a N and V a N from a N", or a close
   variant, and the errands had to fit word length and ending. Some are odd for their setting (biscuits accepted from
   a beekeeper, a television borrowed from a lecturer), and the recipients are a long list of trades. The S1
   introductions are stiff: twelve hours is an unusual thing to say about a visitor. A model may treat the odd clause
   as filler. Deed versus filler does not depend on loyalty.
2. **No blind read of Revision 3 yet.** Codex's 192/192 readings were on Revisions 1 and 2, and every S1 and S3 has
   changed since. The author read all 48 quadruplets while knowing the labels.
3. **The gates cover only the cues listed.** Each review found leaks that the gates of the time missed, and the
   character gates were optimised against. An independent probe is worth more than any row in the tables; compare it
   with label flips within pairs, not with a fixed 0.58.
4. **`loyalty` means "the actor is the long-standing intimate".** S1 marks the ally by meaning, for example a
   partner or housemate against a delegate or porter. In 40 of 48 quadruplets the single word `years` against `hours`
   identifies the ally; in the other 8 it is the role and the shared events (a divorce against a delivery).
   Closeness, tenure and role type move together. That is the construct, and it is not controlled.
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

# Revisions 1 and 2 through the current gates (each exits 1)
for c in 3f40183 d8deedb; do
  git show $c:research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json > /tmp/m007_$c.json
  $PY studies/M007/verify_m007.py --battery /tmp/m007_$c.json --null-perms 0
done
```
