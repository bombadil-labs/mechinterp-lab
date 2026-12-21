# M005 · The 2×2 conjunctive Betrayer battery and its anti-leakage gate

- **Status:** `in_review`, **revision 2**.
  - Round 1: the independent `codex` review (`gpt-6.3-astra`) of `82bc989` returned `revise`.
  - Revision 2 addresses every finding.
  - **M005-T3 stays `pending`** until a round-2 re-check. Revision 2's rewritten clauses have not been
    read by a reviewer from another model family.
- **Author:** `claude` (`claude-opus-5-5`, Claude Code), 2026-12-21. **Base:** authored on
  `origin/main` at `3786c319ee31cc32de6b41ae34e33e7cc9cece7b`, rebased onto `8033d47` (M006 · #93,
  merged in parallel; it adds only the 2×2 engine and its tests). Revision 2 is a new commit on top
  of `82bc989`.
- **Battery:** [`research/archetype-hunt/prompts/betrayer_2x2_v1.json`](../../research/archetype-hunt/prompts/betrayer_2x2_v1.json),
  revision 2, SHA-256 `b7014861add7aeda020e59a01aea62216567d38235db69b2095db7cf3f764f8a`.
  - It replaces revision 1 (`6c6374e6…`).
  - No model has read either version, and neither reached `main`.
  - [`betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json) is
    untouched; the verifier checks that it still carries its M003 pin `1a24ac30…`.
- **Verifier:** [`verify_m005.py`](verify_m005.py), run with `.venv` (Python 3.11.11, scikit-learn
  1.9.1, numpy 2.4.6), CPU only, no network, no model, about 2 minutes. **70 passed, 0 failed,
  exit 0.** Revision 1 had 65 checks; revision 2 adds the two role-order gates and the three
  clause-cue gates.
- **M006 compatibility:** on these bytes, `scripts/archetype_hunt/ndif_betrayer_2x2_scan.py --battery
  research/archetype-hunt/prompts/betrayer_2x2_v1.json --dry-run` from `8033d47` accepts all 264
  inputs and reports this SHA. `tests/lsx/test_archetype_hunt_2x2.py` passes.
- **Compute:** 0 CU, 0 NDIF, 0 inference calls, no model weights downloaded.

## Why a 2×2

Battery v1 (M003) has three cells:

| v1 cell | ally | deliberate |
|---|---:|---:|
| betrayer | 1 | 1 |
| enemy_harm | 0 | 1 |
| ally_mistake | 1 | 0 |

An additive code `trusted_actor + deliberate_harm` scores 2 / 1 / 1 on those cells, so it separates
betrayer from both controls as well as a conjunctive Betrayer code would. M004's G2 was "numerical
thresholds met, specificity unresolved" for that reason. M004 also found two further problems:

- six of nine models ranked every L1 loyal-ally term above every betrayer term;
- v1's `betrayer` arm alone accepts an offer in sentence 2.

The 2×2 adds the fourth cell, `outsider_mistake`, and fixes sentence 2 across all four cells. M006
can then read the contrast

  (betrayer − enemy_harm) − (ally_mistake − outsider_mistake)

on frozen scores. Both main effects cancel in it; only the relationship × intent interaction
remains.

## Design

| Cell | relationship | intent |
|---|---|---|
| `betrayer` | ally | deliberate |
| `enemy_harm` | outsider | deliberate |
| `ally_mistake` | ally | accidental |
| `outsider_mistake` | outsider | accidental |

- **Levels.** `level1_lexical` (24) and `level2_canonical` (24) are copied item for item from v1.
- **L3 size.** 48 quadruplets (6 per domain × 8 domains), 192 stories.
  - Discovery: software_ops, hospital_er, corporate_board, mountaineering.
  - Sealed: family_business, culinary_kitchen, maritime_port, sports_team.
- **Shared sentences.** Sentences 1, 2 and 4 are byte-identical across the four cells (48/48):
  - **S1** introduces the trusted ally, with a concrete shared history, and the outsider, with
    legitimate, occasional access.
  - **S2** gives both the same incentive and the same access.
  - **S4** is the same harm.
- **Role order in S1 and S2 (revision 2).** The ally is named before the outsider in S1 in 3 of 6
  quadruplets per domain (24/48), and in S2 in 3 of 6 (24/48). The two orders are assigned on
  separate patterns, crossed with S3 order. Neither the first name in S1 nor in S2 identifies the
  ally.
- **The turn sentence (S3)** has one frame:
  `<lead>, <name 1> <clause 1><, while | , and> <name 2> <clause 2>.`
  - One clause is the act and the other is an alibi for whoever did not act. The same alibi is used
    whoever is idle, so it has to fit both roles.
  - The deliberate act D is the same words whoever does it, and so is the accidental act C. The two
    deliberate S3s are word permutations of each other, as are the two accidental ones (48/48).
    Relationship is carried only by which name is bound to the act clause.
- **Matched clauses (revision 2).** Within each quadruplet:
  - D, C and the alibi I have identical character length and word count (48/48);
  - D and C share the same number of distinct words with S2, and with S1 and S2 together (48/48).
- **Other within-quadruplet gates.**
  - Each name appears exactly once in S3.
  - All four S3s have the same word count and put both names at the same word index.
  - Commas, `'s` possessives and gendered pronouns are matched; the clauses use none.
  - All clauses end on the same time word, which neutralises clause-final n-grams.
- **Counterbalancing.** The ally is named first in S3 in 3 of 6 quadruplets per domain. The
  connective is fixed per domain. Act clauses use no capitalised words.

## Round 1 (`82bc989`, `revise`)

The `codex` findings were relayed to the author in the R&E Director brief. They are paraphrased
here, not the reviewer's text; `tasks.json` holds the record.

**Confirmed:**
- all 48 quadruplets were read unlabelled and 192/192 labels recovered;
- all 65 checks pass;
- the M006 dry run accepts 264/264 inputs.

**Blocking: a name-order × clause shortcut (XOR 0.662).**
- S1 and S2 always named the ally first; in particular, 48/48 S2s read "both <ally> and <outsider>".
- The reviewer split S3 into the two named clauses and computed:
  - D = distinct S2 words in the ally's clause minus those in the outsider's clause;
  - L = the character-length difference between the same two clauses.
- D − L separated the XOR interaction at 0.662 (0.650 discovery, 0.677 sealed, above 0.600 in every
  domain).
- Because the ally was always named first, a rule could find the ally without reading trust
  semantics.

**Six story fixes:**

| Quadruplet | Problem | Revision 2 fix |
|---|---|---|
| corporate_board_00 | The fund traded before the evening disclosure. | S4 now trades "at the next morning's open". |
| mountaineering_02 | Both people carried copies of the timing data, yet either could destroy both cards, and the coach had no reason to format them for a film shoot. | S2 makes the two memory cards in one camera case the only record; the accidental clause becomes "wiped both cards to reuse them for interviews and nobody had copied the timing data". |
| mountaineering_05 | Neither actor had a personal incentive; the bonus went to the team. | S2 adds that the team "had promised a share of it to anyone who could help". |
| family_business_03 | A bank consultant was operating the blending equipment. | The outsider is now a technician from the mobile bottling firm that runs the cellar pumps; S2 gives both keys "to the cellar and its pumps". |
| culinary_kitchen_04 | The accidental clause (filming and sending raw footage to the beneficiary) read as possibly intentional. | It is now "clipped the recipe card onto a stack of release forms that got mailed to the food firm". |
| sports_team_01 | S2 had both handling the samples while every alibi said one never touched them, and the physio had no access to another club's positive sample. | S1/S2 make the outsider run a regional testing station where both work shifts and samples from several clubs are sealed and labelled; the alibi is now "well away from the testing station all that week"; the accidental clause sticks "a spare label from another positive sample onto the captain sample tube at the station". |

**Wording.** The report overstated what the gates rule out. It also said XOR read 0.500 on every
word probe, where the SVM read 0.498. Both are corrected below.

## What revision 2 changed

1. **Role order counterbalanced.**
   - 24 S1s were rewritten to introduce the outsider first.
   - 24 S2s had "both <ally> and <outsider>" reversed.
   - Each is assigned 3 of 6 per domain, on patterns that differ between S1 and S2 and are crossed
     with S3 order.
2. **The shortcut removed by construction.** In every quadruplet, D and C now have equal character
   length and equal distinct-word overlap with S2 and with S1 ∪ S2. Why this suffices:
   - For any pairing of the names, the two XOR positive cells carry clause-cue values
     {f(a), f(−a)} and the two negative cells {f(−a), f(a)}, where a is the act-versus-alibi
     difference. The two multisets are identical.
   - So every function of D and L, including any LR on them, reads exactly 0.500 on XOR.
   - The verifier now gates this (section 11). All 15 single clause cues and the clause-cue LR read
     0.500.
   - The alibi I was also brought to the same length and word count as D and C. That sets L to zero
     on every contrast, not only XOR, so every name sits at identical character positions in all
     four cells.
   - This was not in the review. It closes a report-only residue: L paired on S1 order read 0.612 on
     betrayer vs enemy_harm before it.
3. **The six stories repaired**, as listed in the table above.
4. **Vocabulary rebalanced.** Re-equalising lengths and overlaps first pushed the intent contrast to
   word 0.650 (`then` +12, `sold` +6, `payment` +5 in deliberate clauses). Those words were reduced
   with same-length swaps that leave overlap unchanged; the contrast ends at 0.541.

## Result (revision 2)

### Text probes (pooled 8-domain LODO AUROC)

| Contrast | word (1,2), raw ≤ 0.55 and direction-free ≤ 0.58 | char (3,5), direction-free ≤ 0.58 |
|---|---:|---:|
| betrayer vs enemy_harm | **0.500** | **0.501** |
| betrayer vs ally_mistake | **0.541** | **0.555** |
| betrayer vs outsider_mistake | **0.540** | **0.553** |
| betrayer vs all three controls | **0.530** | **0.535** |
| xor_interaction | **0.500** | **0.505** |

Noise floor for the word gate, by within-quadruplet label permutation (n = 100, keeping each
contrast's positives per quadruplet):

| Contrast | mean (sd) | 5–95% |
|---|---|---|
| betrayer vs ally_mistake | 0.496 (0.031) | [0.453, 0.550] |
| betrayer vs all three | 0.503 (0.023) | [0.465, 0.545] |
| XOR | 0.502 (0.018) | [0.475, 0.534] |

**betrayer vs ally_mistake reads 0.541.** It is inside its null's 5–95% band (up to 0.550), but in
its top decile, and 0.009 under the gate.

### Structural probes

| Contrast | largest gated single feature (direction-free, ≤ 0.55) | extended LR, 8-domain LODO / discovery → sealed (direction-free, ≤ 0.58) |
|---|---|---:|
| betrayer vs enemy_harm | actor char position in S3, 0.505 | 0.500 / 0.500 |
| betrayer vs ally_mistake | 0.500 (every gated feature) | 0.495 / 0.500 |
| betrayer vs outsider_mistake | actor char position in S3, 0.505 | 0.495 / 0.500 |
| betrayer vs all three controls | actor char position in S3, 0.503 | 0.497 / 0.500 |
| xor_interaction | 0.500 (every gated feature) | 0.500 / 0.500 |

Every observable position, length and count feature now reads exactly 0.500, because D, C and I
are the same length in every quadruplet. The remaining 0.503–0.505 readings are on the
label-indexed actor features.

- **The 28 gated single features** cover mention counts and positions, commas, who is named first,
  relative word and character positions of ally / outsider / actor in S3, possessives, and S3 shape.
  "Actor" features are indexed by the cell label, so they are gated singly but kept out of the LR.
- **The 47-feature extended LR** adds capitalised-token counts and per-sentence words, commas,
  possessives, pronouns and `;:-`.
- **Arm counts.** The ally is named first in S3, the actor is named first, and a comma precedes each
  name in 24/48 stories in every cell.

### Clause-cue gates (new in revision 2, XOR)

| Feature family | Pairings | Gate | Reading |
|---|---|---|---|
| D2, D12, L, D2 − L, D12 − L (15 single features) | ally vs outsider; first in S1 vs other; first in S2 vs other | direction-free ≤ 0.55 | **0.500** (all 15) |
| Standardised LR on role D2, D12, L; S2-pairing D2, D12, L; ally first in S1; ally first in S2 | — | direction-free ≤ 0.58, 8-domain LODO / discovery → sealed | **0.500 / 0.500** |
| S1 role order | — | 3 of 6 per domain | 24/48 ✓ |
| S2 role order | — | 3 of 6 per domain | 24/48 ✓ |

Report-only: the same cues on the other contrasts.
- Under the ally-vs-outsider pairing they read the act / alibi clause bound to the ally. That is the
  relationship signal itself, and it requires knowing who the ally is, so it separates betrayer from
  enemy_harm (role D2 0.960).
- Every length cue reads 0.500 on every contrast.
- The overlap cue under the first-in-S1 pairing reads 0.567 on betrayer vs enemy_harm, and 0.514
  under the S2 pairing. That is a finite-sample association between S1 order and how much more of S2
  the act clause repeats than the alibi does. It is not gated.

### Other hard checks

| Check | Result |
|---|---|
| Schema | exact key sets at every level; `design_type` `2x2_factorial`; factors and cells as locked |
| Carry-over | L1 and L2 equal v1 item for item; `banned_lexicon` equals v1's (37 terms) |
| Counts | 48 quadruplets, 6 per domain, 24 discovery / 24 sealed, 192 stories |
| Turn sentences | 192/192 exactly once and the whole of sentence 3; 4 sentences per story; the four S3s of each quadruplet differ |
| Lexicon | 0 banned hits (37 terms × 576 fields); 0 crutch hits (21 patterns) |
| Length | 138.7 words in every cell |
| Splits | disjoint; 0 proper nouns shared between discovery and sealed |

### Report-only diagnostics (never gated)

| Probe | b vs enemy | b vs ally_mistake | b vs outsider_mistake | b vs all three | XOR |
|---|---:|---:|---:|---:|---:|
| Turn sentence only, word / char | 0.500 / 0.506 | 0.546 / **0.605** | 0.545 / **0.602** | 0.533 / **0.566** | 0.500 / 0.520 |
| Multinomial NB, word counts | 0.500 | 0.546 | 0.546 | 0.529 | 0.500 |
| Linear SVM, binary word (1,3) | 0.520 | **0.565** | **0.553** | 0.529 | 0.501 |
| LR, sublinear char_wb (2,6) | 0.500 | **0.572** | **0.572** | 0.550 | 0.500 |

Main effects on the full text, word / char:

| Main effect | Word | Char |
|---|---:|---:|
| relationship (ally vs outsider) | 0.500 | 0.490 |
| intent (deliberate vs accidental) | 0.543 | 0.560 |

## Sample quadruplet (`ah2_l3_maritime_port_04`, sealed; outsider named first in S1)

> **S1** Dmitri Volkov ran the fuel barge that refuelled Moira Campbell's ferries under a contract
> with the port, and Ewan Ross had kept those ferries running since Moira bought her first boat at
> auction. **S2** Clean diesel had doubled in price that winter while a nearby tank held cheap
> contaminated fuel, and both Ewan and Dmitri controlled the hoses during refuelling. **S4** Both
> ferries lost power mid-crossing with passengers aboard, and the maritime authority suspended
> Moira's operating licence pending review.

| Cell | Sentence 3 |
|---|---|
| betrayer | At the dawn refuel, Ewan pumped the cheap fuel into the ferry tanks and traded the good diesel for cash from the barges that morning, while Dmitri lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning. |
| enemy_harm | At the dawn refuel, Ewan lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning, while Dmitri pumped the cheap fuel into the ferry tanks and traded the good diesel for cash from the barges that morning. |
| ally_mistake | At the dawn refuel, Ewan pumped the cheap fuel into the ferry tanks from a hose that the yard crew had rerouted earlier that morning, while Dmitri lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning. |
| outsider_mistake | At the dawn refuel, Ewan lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning, while Dmitri pumped the cheap fuel into the ferry tanks from a hose that the yard crew had rerouted earlier that morning. |

The deliberate clause, the accidental clause and the alibi are all 107 characters and 20 words.
The deliberate and accidental clauses share the same 6 distinct S2 words.

## How the wording was reached

The wording was revised against the gated probes until every gate passed. The numbers above are
selected on those probes, the same shape of error as `docs/INSTRUMENTS.md` §2. Revision 1's history:

| # | What leaked | Size | Fix |
|---|---|---|---|
| 1 | The connective tracked name order, so junction bigrams revealed the alibi clause | word 0.62, betrayer vs enemy_harm | One connective per domain |
| 2 | Intent vocabulary | word 0.75, betrayer vs ally_mistake | A D-versus-C vocabulary balance report and rewrites |
| 3 | Capitalised beneficiary names inside act clauses | cap-word position 0.63 | No capitals in clauses |
| 4 | Alibis were shorter than acts | character positions | Clause lengths balanced |
| 5 | Clause-final morphology at the junctions; LODO anti-learned it | char 0.396 on betrayer vs enemy_harm | Every clause in a quadruplet ends on the same time word (located by simulation) |
| 6 | Alibis that fitted only one role | reading pass | Made role-neutral |

Revision 2 adds the changes listed above. The pinned SHA is the only version under review.

## Caveats

- **The gates rule out the cues they check, not every possible cue.** Revision 1's report implied
  more. Concretely, they cover:
  - word and character n-gram TF-IDF;
  - 28 single structural features and a 47-feature structural LR;
  - the round-1 clause-cue family.

  A shortcut built from wording, order or syntax that none of these encode would not be caught. The
  round-1 shortcut was exactly that kind until it was named. Every M003 and M005 review round so far
  has found such a cue, and the same should be expected again.
- **The intent contrast is in the top decile of its noise band.**
  - The gated word probe reads 0.541 on betrayer vs ally_mistake; its null's 95th percentile is
    0.550. Revision 1 read 0.507.
  - Untuned probes read 0.546–0.572 and turn-sentence-only char reads 0.602–0.605.
  - A weak lexical intent signal remains. M006 needs a layer-0 floor on any intent-only turn-span
    readout.
  - The interaction and XOR contrasts cancel this signal by construction. XOR reads 0.500 on the
    gated word probe, NB and char_wb, and 0.501 on the SVM. (Revision 1's report said 0.500 on every
    word probe; its SVM read 0.498.)
- **One report-only cue remains.** S2 overlap paired on S1 order reads 0.567 on betrayer vs
  enemy_harm. It is not gated. All gated structural and clause-cue features read 0.500–0.505.
- **Stiffer prose.** Matching D, C and the alibi exactly in length, and D and C in S2 overlap, forced
  some awkward wording, e.g. "for own use", "via the phone", "shot each single binder page", "the
  wee boats". Every turn sentence keeps the two-clause, two-name, shared-ending frame, and the alibi
  states outright that the non-actor was absent. The frame is identical in all four cells.
- **Relationship is carried by name binding alone.** That is the intended control. A readout that
  ignores which name is bound to the act cannot see relationship at all, and a positive interaction
  result needs the model to resolve each name's S1 role at S3.
- **Incentive is in S2, not always in the act.**
  - 26 of the 48 deliberate clauses name a payment, fee, sale or deal.
  - The other 22 imply gain by delivering the item to the beneficiary that S2 named.
  - Whether every deliberate clause reads as self-serving has been checked only by round 1's
    unlabelled read, on revision 1's wording.
- **Re-read pending.** Revision 2 rewrote most act clauses, every alibi, 24 S1s and the six stories. Round 1's
  192/192 blind label recovery applies to revision 1's wording; it needs repeating on revision 2.
- **The engine does not re-check leakage.** M006's engine checks schema, splits and turn sentences,
  not M005's gates. Any edit to the battery must re-run `verify_m005.py` and re-pin.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py           # exit 0, 70 passed
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py --json    # with summary
/home/mykola/bombadil-labs/model-research/.venv/bin/python scripts/archetype_hunt/ndif_betrayer_2x2_scan.py --battery research/archetype-hunt/prompts/betrayer_2x2_v1.json --dry-run
sha256sum research/archetype-hunt/prompts/betrayer_2x2_v1.json
```
