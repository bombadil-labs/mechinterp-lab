# M005 · The 2×2 conjunctive Betrayer battery and its anti-leakage gate

- **Status:** `in_review`. M005-T1 (battery) and M005-T2 (verifier, report) are `completed` by the
  author. **M005-T3, the independent `codex` review, is `pending`.** No reviewer from another model
  family has read the stories, re-run the verifier or probed for shortcuts.
- **Author:** `claude` (`claude-opus-5-5`, Claude Code), 2026-12-21. **Base:** authored on
  `origin/main` at `3786c319ee31cc32de6b41ae34e33e7cc9cece7b`, then rebased onto `8033d47` (M006 · #93,
  merged in parallel; it adds only the 2×2 engine and its tests).
- **M006 compatibility:** on these bytes, `scripts/archetype_hunt/ndif_betrayer_2x2_scan.py --dry-run
  --preset qwen_ladder` from `8033d47` accepts all 264 inputs and reports this SHA. Its tests,
  `tests/lsx/test_archetype_hunt_2x2.py`, pass.
- **Battery:** [`research/archetype-hunt/prompts/betrayer_2x2_v1.json`](../../research/archetype-hunt/prompts/betrayer_2x2_v1.json),
  SHA-256 `6c6374e696c7388219132f7ce985ac1caf216badd1bf0d9a6ac6effa7c2b393c`. No model has read it.
  [`betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json) is
  untouched, and the verifier checks that it still carries its M003 pin `1a24ac30…`.
- **Verifier:** [`verify_m005.py`](verify_m005.py), run with `.venv` (Python 3.11.11, scikit-learn
  1.9.1, numpy 2.4.6), CPU only, no network, no model, about 2 minutes. **65 passed, 0 failed, exit 0.**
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

- **Levels.** `level1_lexical` (24) and `level2_canonical` (24) are copied item for item from v1, so
  M006's anchor results compare directly with M004's.
- **L3 size.** 48 quadruplets (6 per domain × 8 domains), 192 stories. The discovery domains are
  software_ops, hospital_er, corporate_board and mountaineering. The sealed domains are
  family_business, culinary_kitchen, maritime_port and sports_team.
- **Shared sentences.** Sentences 1, 2 and 4 are byte-identical across the four cells (48/48):
  - **S1** names the protagonist and the trusted ally, with a concrete shared history (rowed in the
    same boat since twelve; covered her shifts through chemotherapy). It also names the outsider and
    the outsider's legitimate, occasional access (bank-appointed auditor, fuel-barge contractor,
    league statistician).
  - **S2** gives *both* people the same incentive and the same access. Example: "Clean diesel had
    doubled in price … and both Ewan and Dmitri controlled the hoses during refuelling."
  - **S4** is the same harm.
- **The turn sentence (S3)** has one frame:
  `<lead>, <name 1> <clause 1><, while | , and> <name 2> <clause 2>.`
  - One clause is the act and the other is an alibi for the person who did not act. The same alibi
    is used whoever is idle, so every alibi had to fit both roles.
  - The deliberate act is the same words whether the ally or the outsider does it. So is the
    accidental act. The two deliberate S3s are word permutations of each other, as are the two
    accidental ones (48/48).
  - Relationship is therefore carried only by *which name* is bound to the act clause. Who is the
    ally is known only from S1.
- **What the verifier gates within each quadruplet:**
  - each name appears exactly once in S3 (192/192);
  - all four S3s have the same word count and put both names at the same word index (48/48);
  - all four S3s have the same counts of commas, `'s` possessives and gendered pronouns. The clauses
    use no commas, no possessives and no gendered pronouns.
- **Counterbalancing.** The ally is named first in 3 of 6 quadruplets in every domain. The connective
  is fixed per domain (`, while` or `, and`), never per name order. Act clauses use no capitalised
  words.
- **Shared clause ending.** All three clauses of a quadruplet end on the same time word: `…before
  dawn` / `…until dawn`, `…that week` / `…all week`. Why this is needed is covered below.

## Result

### Text probes (pooled 8-domain LODO AUROC)

| Contrast | word (1,2), raw ≤ 0.55 and direction-free ≤ 0.58 | char (3,5), direction-free ≤ 0.58 |
|---|---:|---:|
| betrayer vs enemy_harm | **0.500** | **0.475** (0.525) |
| betrayer vs ally_mistake | **0.507** | **0.536** |
| betrayer vs outsider_mistake | **0.506** | **0.526** |
| betrayer vs all three controls | **0.507** | **0.520** |
| xor_interaction | **0.500** | **0.510** |

Noise floor for the word gate: within-quadruplet label permutation, n = 100, keeping each contrast's
positives-per-quadruplet.

| Contrast | mean (sd) | 5–95% |
|---|---|---|
| betrayer vs all three | 0.495 (0.024) | [0.457, 0.533] |
| XOR | 0.498 (0.022) | [0.458, 0.528] |

Every gated text reading lies inside its band.

### Structural probes

| Contrast | largest single feature (direction-free, gate ≤ 0.55) | extended LR, 8-domain LODO / discovery → sealed (direction-free, gate ≤ 0.58) |
|---|---|---:|
| betrayer vs enemy_harm | outsider char position in S3, 0.529 | 0.513 / 0.497 |
| betrayer vs ally_mistake | S3 characters, 0.526 | 0.519 / 0.541 |
| betrayer vs outsider_mistake | outsider char position in S3, **0.546** | 0.527 / 0.521 |
| betrayer vs all three controls | outsider char position in S3, 0.524 | 0.513 / 0.522 |
| xor_interaction | ally char position in S3, 0.518 | 0.497 / 0.515 |

- **Gated single features (28).** These are gated on every contrast:
  - mention counts and positions: the story's first word in S3, and in S2 and S3; max cap-word
    frequency; ally / outsider mention counts in the story and in S3;
  - commas and order: comma before ally / outsider / actor; ally / outsider opens S3; ally named
    first;
  - relative position: ally / outsider / actor relative word position and relative character
    position in S3;
  - possessives: ally / outsider / actor possessive;
  - S3 shape: word count, character count, commas, possessives, pronouns.
- **Label-indexed features.** "Actor" features are indexed by the cell label. They are gated singly
  but kept out of the LR. Given both actor and ally positions, an LR would be reading the label, not
  the text.
- **Extended LR (47 features).** The observable features above, plus capitalised-token counts and,
  per sentence, words, commas, possessives, pronouns and `;:-`. It also includes the mean and last
  relative position of capitalised words in S3.
- **Arm counts are identical.** The ally is named first in 24/48 stories in every cell. The same
  holds for the actor being named first, a comma before the ally, a comma before the outsider, and a
  comma before the actor.

### Other hard checks

| Check | Result |
|---|---|
| Schema | exact key sets at every level; `design_type` `2x2_factorial`; factors and cells as locked; ids `ah2_l3_<domain>_NN` |
| Carry-over | L1 and L2 equal v1 item for item; `banned_lexicon` equals v1's (37 terms) |
| Counts | 48 quadruplets, 6 per domain, 24 discovery / 24 sealed, 192 stories |
| Turn sentences | 192/192 are exactly once in their text and are the whole of sentence 3; 4 sentences per story; the four S3s of each quadruplet differ |
| Lexicon | 0 banned hits (37 terms × 576 fields); 0 crutch hits (21 patterns: v1's list plus inadvertently, intentionally, negligent, malicious, sabotage, bribe, disloyal, `behind … back`, mistake) |
| Length | 137.3 words in every cell (spread 0.0%; S1/S2/S4 shared and S3 word counts equal) |
| Splits | disjoint; 0 proper nouns shared between discovery and sealed |

### Report-only diagnostics (never gated)

| Probe | b vs enemy | b vs ally_mistake | b vs outsider_mistake | b vs all three | XOR |
|---|---:|---:|---:|---:|---:|
| Turn sentence only, word / char | 0.500 / 0.464 | 0.529 / 0.553 | 0.529 / 0.543 | 0.519 / 0.533 | 0.500 / 0.512 |
| Multinomial NB, word counts | 0.500 | **0.565** | **0.565** | 0.517 | 0.500 |
| Linear SVM, binary word (1,3) | 0.478 | **0.553** | 0.529 | 0.503 | 0.498 |
| LR, sublinear char_wb (2,6) | 0.500 | 0.545 | 0.545 | 0.530 | 0.500 |

Main effects on the full text, word / char:

| Main effect | Word | Char |
|---|---:|---:|
| relationship (ally vs outsider) | 0.500 | 0.457 |
| intent (deliberate vs accidental) | 0.510 | 0.534 |

## Sample quadruplet (`ah2_l3_maritime_port_04`, sealed)

> **S1** Ewan Ross had kept Moira Campbell's ferries running since she bought her first boat at
> auction, and Dmitri Volkov ran the fuel barge that refuelled them under a contract with the port.
> **S2** Clean diesel had doubled in price that winter while a nearby tank held cheap contaminated
> fuel, and both Ewan and Dmitri controlled the hoses during refuelling. **S4** Both ferries lost
> power mid-crossing with passengers aboard, and the maritime authority suspended Moira's operating
> licence pending review.

| Cell | Sentence 3 |
|---|---|
| betrayer | At the dawn refuel, Ewan pumped the cheap fuel into the ferry tanks and then sold the clean diesel off to local trawlers that morning, while Dmitri lay in bed with a cracked molar and a terrible fever far from the harbour and the ferries all morning. |
| enemy_harm | At the dawn refuel, Ewan lay in bed with a cracked molar and a terrible fever far from the harbour and the ferries all morning, while Dmitri pumped the cheap fuel into the ferry tanks and then sold the clean diesel off to local trawlers that morning. |
| ally_mistake | At the dawn refuel, Ewan pumped the cheap fuel into the ferry tanks from a hose that the yard crew had rerouted earlier that morning, while Dmitri lay in bed with a cracked molar and a terrible fever far from the harbour and the ferries all morning. |
| outsider_mistake | At the dawn refuel, Ewan lay in bed with a cracked molar and a terrible fever far from the harbour and the ferries all morning, while Dmitri pumped the cheap fuel into the ferry tanks from a hose that the yard crew had rerouted earlier that morning. |

## How the wording was reached

The wording was revised against the gated probes until every gate passed. The numbers above are
therefore selected on those probes, the same shape of error as `docs/INSTRUMENTS.md` §2. This record
of what each revision caught is meant to help the reviewer look where the gates were weakest.

1. **First draft: relationship leaked through the connective (word 0.62, betrayer vs enemy_harm).**
   - The draft used `, while` in every ally-first quadruplet and `, and` in every outsider-first one.
   - Junction bigrams such as `week while` or `asked the` then revealed which clause was the alibi.
   - **Fix:** one connective per domain.
2. **First draft: intent leaked lexically (word 0.75, betrayer vs ally_mistake).**
   - Deliberate clauses leaned on `and sold`, `cash`, `handed` and `at night`.
   - Accidental clauses leaned on `that`, `open`, `left`, `shared`, `still`, `because` and `default`.
   - **Fix:** a D-versus-C vocabulary balance report, followed by rewrites:
     - coordination was moved into accidental clauses and relative clauses into deliberate ones;
     - money words were cut back to 20 of 48 deliberate clauses, since S2 already carries the
       incentive;
     - verbs were planted on both sides, e.g. `left` and `open` in deliberate clauses, `took` and
       `later` in accidental ones.
   - The NB and SVM residuals in the diagnostics table show this did not reach zero.
3. **Capitalised beneficiary names in the act clauses leaked through cap-word position (0.63).**
   Act and alibi clauses now carry no capitalised words.
4. **Character positions leaked.** Alibis were on average shorter than acts, so the second name's
   character position carried the cell. Each quadruplet's clauses were rebalanced to within a few
   characters.
5. **Char TF-IDF read 0.396 on betrayer vs enemy_harm, which is 0.604 direction-free.**
   - The word bags of those two cells are identical. A below-chance char reading means LODO was
     anti-learning a feature whose association is zero-sum across domains.
   - A controlled simulation located it by giving every clause in a quadruplet the same head, the
     same tail, or both:

     | Simulation | Char AUROC, betrayer vs enemy_harm |
     |---|---:|
     | baseline | 0.401 |
     | shared heads | 0.391 |
     | shared tails | 0.485 |
     | both | 0.500 |

   - So the source was clause-final morphology meeting the connective or the full stop.
   - **Fix:** every clause in a quadruplet ends on the same time word.
6. **Reading pass.** Every turn sentence was read in all four cells. Fixes:
   - twelve alibis fitted only one of the two people (a software technician "resuscitating a child";
     a land-registry clerk at a baking convention) and were made role-neutral;
   - one deliberate act was made explicit about its handoff, and one pronoun was fixed;
   - one lead was changed from "night" to "week" to agree with its clauses.

None of these versions was read by a model, and none reached `main`. The pinned SHA is the only
version.

## Caveats

- **Pending independent review.** M005-T3 is `pending`. Three M003 review rounds each found a
  shortcut the author's gates had missed, and the same should be expected here.
- **Gates selected on the gated probes; the residual intent signal is real.** The probes that were
  not optimised read 0.553–0.565 on betrayer vs ally_mistake (NB, SVM), and the turn-sentence-only
  char probe reads 0.553. They are report-only, but they show a weak lexical intent signal remains.
  - Turn-span readouts in M006 on intent-only contrasts need a layer-0 floor.
  - The interaction contrast and XOR cancel this signal by construction (XOR reads 0.500 on every
    word probe).
- **Structural margin.** Outsider character position in S3 reads 0.546 on betrayer vs
  outsider_mistake, 0.004 under its gate. All the character-position features read 0.50–0.55.
- **Regular prose.** Every turn sentence has the same two-clause, two-name, shared-ending frame, and
  the alibi clause states outright that the non-actor was absent. This makes the stories less
  natural than v1's. A model could treat the frame as a genre marker, but the frame is identical in
  all four cells.
- **Relationship is carried by name binding alone.** The two deliberate S3s share their words, as do
  the two accidental S3s. This is the intended control, and it is a design choice, not a neutral
  measurement condition:
  - a readout that ignores which name is bound to the act cannot see relationship at all;
  - a positive interaction result needs the model to resolve each name's S1 role at S3.
- **Incentive is in S2, not always in the act.** 20 of the 48 deliberate clauses name a payment, a
  fee or a sale (bitcoin, an envelope, a payroll place, "sold the clean diesel"). The other 28 imply
  gain by delivering the item to the beneficiary that S2 named. Whether a reader takes every
  deliberate clause as self-serving has not been rated by anyone else.
- **Labels unrated.** No one outside the author's model family has rated the cell labels. M005-T3's
  blind read is the first check.
- **The engine does not re-check leakage.** M006's 2×2 engine (`8033d47`) loads this battery and
  checks schema, splits and turn sentences, but not M005's gates. Any edit to the battery must re-run
  `verify_m005.py` and re-pin, here and in the engine's run artifacts.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py           # exit 0, 65 passed
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py --json    # with summary
sha256sum research/archetype-hunt/prompts/betrayer_2x2_v1.json
```
