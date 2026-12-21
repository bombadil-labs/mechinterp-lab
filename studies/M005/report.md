# M005 · The 2×2 conjunctive Betrayer battery and its anti-leakage gate

- **Status:** `in_review`, **revision 3**.
  - Round 1: the independent `codex` review (`gpt-6.3-astra`) of `82bc989` returned `revise`.
    Revision 2 (`dc8a2ba`) addressed it.
  - Round 2: the `codex` re-check of `dc8a2ba` confirmed revision 2's fixes and returned `revise`
    for one remaining shortcut (S1 grammar × clause articles / `-ed` words), six story repairs and
    two report corrections. Revision 3 addresses all of them.
  - **M005-T3 stays `pending`** until a round-3 re-check. Revision 3's rewritten S1s and clauses
    have not been read by a reviewer from another model family.
- **Author:** `claude` (`claude-opus-5-5`, Claude Code), 2026-12-21. **Base:** authored on
  `origin/main` at `3786c319ee31cc32de6b41ae34e33e7cc9cece7b`, rebased onto `8033d47` (M006 · #93,
  merged in parallel; it adds only the 2×2 engine and its tests). Revisions 2 and 3 are new commits
  on top, with no rebase.
- **Battery:** [`research/archetype-hunt/prompts/betrayer_2x2_v1.json`](../../research/archetype-hunt/prompts/betrayer_2x2_v1.json),
  revision 3, SHA-256 `acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3`.
  - It replaces revision 2 (`b7014861…`, `dc8a2ba`) and revision 1 (`6c6374e6…`, `82bc989`).
  - No model has read any version, and none reached `main`.
  - [`betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json) is
    untouched; the verifier checks that it still carries its M003 pin `1a24ac30…`.
- **Verifier:** [`verify_m005.py`](verify_m005.py), run with `.venv` (Python 3.11.11, scikit-learn
  1.9.1, numpy 2.4.6), CPU only, no network, no model, about 2 minutes. **74 passed, 0 failed,
  exit 0.** Revision 2 had 70 checks. Revision 3 adds the S1 next-word gate and three clause-grammar
  gates, and widens the clause-cue LR from 8 to 11 features.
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
- **S1 grammar (revision 3).** In every quadruplet both full names in S1 are followed by the same
  word: `had` in 24 quadruplets and `was` in 24, 3 of 6 of each per domain. In the `was`
  quadruplets the next word (the determiner) also matches. So the word after a name in S1 does not
  identify the ally.
- **The turn sentence (S3)** has one frame:
  `<lead>, <name 1> <clause 1><, while | , and> <name 2> <clause 2>.`
  - One clause is the act and the other is an alibi for whoever did not act. The same alibi is used
    whoever is idle, so it has to fit both roles.
  - The deliberate act D is the same words whoever does it, and so is the accidental act C. The two
    deliberate S3s are word permutations of each other, as are the two accidental ones (48/48).
    Relationship is carried only by which name is bound to the act clause.
- **Matched clauses.** Within each quadruplet:
  - D, C and the alibi I have identical character length and word count (48/48; revision 2);
  - D and C share the same number of distinct words with S2, and with S1 and S2 together (48/48;
    revision 2);
  - D and C have the same number of articles (`a` / `an`) and the same number of words ending in
    `-ed` (48/48; revision 3).
- **Other within-quadruplet gates.**
  - Each name appears exactly once in S3.
  - All four S3s have the same word count and put both names at the same word index.
  - Commas, `'s` possessives and gendered pronouns are matched; the clauses use none.
  - All clauses end on the same time word, which neutralises clause-final n-grams.
- **Counterbalancing.** The ally is named first in S3 in 3 of 6 quadruplets per domain. The
  connective is fixed per domain. Act clauses use no capitalised words.

## Why the clause matching cancels the XOR shortcuts

Take any clause feature f and any rule that picks one name x and the other y from the text, without
the cell label. Write g(x) for f of x's S3 clause minus f of y's. In a quadruplet where x is the
ally, the four cells give:

| Cell | x's clause | y's clause | g |
|---|---|---|---|
| betrayer | D | I | f(D) − f(I) |
| outsider_mistake | I | C | f(I) − f(C) |
| enemy_harm | I | D | f(I) − f(D) |
| ally_mistake | C | I | f(C) − f(I) |

If f(D) = f(C), the XOR positives {betrayer, outsider_mistake} carry {a, −a} and the negatives
{enemy_harm, ally_mistake} carry {−a, a}, with a = f(D) − f(I). Swapping x and y flips every sign
and leaves this unchanged. The two multisets are identical in every quadruplet, so every function of
g, and any LR on such features, reads exactly 0.500 on XOR.

This holds for any pairing rule, including ones not yet named, provided f(D) = f(C) in every
quadruplet. Revision 2 made it hold for clause length and S2 / S1∪S2 overlap. Revision 3 makes it
hold for article count and `-ed` count, and so for `f = articles − ed`.

It does not need f(D) = f(I). **Correction (round 2):** revision 2's report said the alibi
matching "sets L to zero on every contrast". That is wrong. The verifier's clauses include the
subject name, and the two names differ in length in 35 of 48 quadruplets. So L is **constant
within each quadruplet**, not zero. Constant within the quadruplet is what the cancellation needs,
and it is also why every length cue reads 0.500 on every contrast.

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

**Six story fixes (revision 2):**

| Quadruplet | Problem | Revision 2 fix |
|---|---|---|
| corporate_board_00 | The fund traded before the evening disclosure. | S4 now trades "at the next morning's open". |
| mountaineering_02 | Both people carried copies of the timing data, yet either could destroy both cards, and the coach had no reason to format them for a film shoot. | S2 makes the two memory cards in one camera case the only record; the accidental clause has the cards wiped for reuse before anyone copied the timing data. |
| mountaineering_05 | Neither actor had a personal incentive; the bonus went to the team. | S2 adds that the team "had promised a share of it to anyone who could help". |
| family_business_03 | A bank consultant was operating the blending equipment. | The outsider is now a technician from the mobile bottling firm that runs the cellar pumps; S2 gives both keys "to the cellar and its pumps". |
| culinary_kitchen_04 | The accidental clause (filming and sending raw footage to the beneficiary) read as possibly intentional. | Replaced by a clause about release forms; round 2 found the replacement still read as active, and revision 3 rewrote it again. |
| sports_team_01 | S2 had both handling the samples while every alibi said one never touched them, and the physio had no access to another club's positive sample. | S1/S2 make the outsider run a regional testing station where both work shifts; round 2 found the label swap ran the wrong way, and revision 3 rewrote it. |

**Wording.** The report overstated what the gates rule out. It also said XOR read 0.500 on every
word probe, where the SVM read 0.498. Both were corrected in revision 2.

## Round 2 (`dc8a2ba`, `revise`)

Relayed the same way; paraphrased here, not the reviewer's text.

**Confirmed:**
- all 70 checks pass;
- all 15 round-1 D / L cues read 0.500 on XOR.

**Blocking: S1 grammar × clause articles and `-ed` words (XOR 0.6025).**
- In S1 the ally's full name was followed by `had` in 48/48 quadruplets. The outsider's was
  followed by `was` in 47/48 and `ran` in 1. So the S1 verb identified the ally from grammar alone.
- The reviewer scored each S3 clause by f = count(`a`, `an`) − count(words ending in `-ed`). Then
  f(had-subject clause) − f(other clause) separated XOR at 0.6025 (0.6031 discovery, 0.6003 sealed).
- Under the same pairing, S2 overlap read 0.960 on betrayer vs enemy_harm.
- **Reproduced by the author on `dc8a2ba`'s bytes: 0.6025.** In revision 2, D and C differed in
  article count in 20 quadruplets, in `-ed` count in 32, and in f in 36. Because the had-subject
  was always the ally, the had pairing equals the role pairing there.

**Six story repairs:** hospital_er_02 (two cells transposed on the blind read); sports_team_01 (the
accidental label swap ran the wrong way); culinary_kitchen_04 (the inclusion of the recipe card
still read as active); corporate_board_01 and maritime_port_00 (morning / afternoon contradictions);
family_business_01 (S2 put both people in the culture room "that week" while one alibi was away all
week).

**Two report corrections:** L is constant within each quadruplet, not zero (above); and the
structural-LR table labelled raw readings as direction-free (below).

## What revision 3 changed

1. **S1 grammar balanced.** All 48 S1s were rewritten so both names take the same next word:
   - in 24 quadruplets, both take `was` (the ally now reads "was a / the <role> who had …"), and the
     determiner after `was` matches too;
   - in 24, both take `had` (the outsider now reads "had <verb> …");
   - 3 of 6 of each per domain.

   No other S1 content changed: shared histories, roles and access are as before.
2. **Clause grammar matched.** In every quadruplet D and C now have equal article counts and equal
   `-ed` counts, with every revision-2 constraint kept: D = C = I in length and word count, D = C in
   S2 and S1∪S2 overlap, a shared last word. D changed in 33 quadruplets, C in 36 and I in 18.
   Sentence 3 changed in 45 of 48.
3. **Six stories repaired:**

   | Quadruplet | Revision 3 |
   |---|---|
   | hospital_er_02 | The deliberate act now sells the unblinded results on paper to a scientist from the other trial, in a hotel lounge. The accidental act puts them "on a team disk wrongly open to a scientist from the other trial". The alibi is a week at home with influenza. |
   | sports_team_01 | The accidental act is now "mislabelled tubes on a crowded counter so the captain sample read positive at the testing station". The captain's ID ends up on a positive result by error. |
   | culinary_kitchen_04 | The accidental act is now "forgot the recipe card lodged among media forms and a courier mailed them to the food firm". |
   | corporate_board_01 | The lead is now "The day after the closed session," and every clause is set "that afternoon". |
   | maritime_port_00 | The lead is now "On the day the feeder ship docked," and every clause is set that afternoon. |
   | family_business_01 | S2 now says both "had walked the culture room earlier that month", so the week-long alibi no longer contradicts it. |
4. **Vocabulary rebalanced again.** After steps 1–3, word TF-IDF on betrayer vs ally_mistake rose to
   0.567 and failed its gate. Terms such as `over`, `notebook`, `envelope`, `gave` and `traded`
   leaned deliberate; `form`, `set`, `list`, `hose`, `server`, `stale` and `valve` leaned accidental.
   Twenty-five same-length clause edits, in 22 quadruplets, fixed it. Each left overlap, articles and `-ed` counts unchanged.
   The contrast ends at 0.506.
5. **Verifier.** It gains the S1 next-word gate and the three clause-grammar gates, adds `role_F`,
   `s1_F` and `s2_F` to the clause-cue LR, and re-pins the SHA.

## Result (revision 3)

### Text probes (pooled 8-domain LODO AUROC)

| Contrast | word (1,2), raw ≤ 0.55 and direction-free ≤ 0.58 | char (3,5), raw → direction-free (≤ 0.58) |
|---|---:|---:|
| betrayer vs enemy_harm | **0.500** | 0.480 → **0.520** |
| betrayer vs ally_mistake | **0.506** | 0.532 → **0.532** |
| betrayer vs outsider_mistake | **0.508** | 0.532 → **0.532** |
| betrayer vs all three controls | **0.508** | 0.518 → **0.518** |
| xor_interaction | **0.500** | 0.494 → **0.506** |

All word readings are ≥ 0.500, so for word raw = direction-free.

Noise floor for the word gate, by within-quadruplet label permutation (n = 100, keeping each
contrast's positives per quadruplet):

| Contrast | mean (sd) | 5–95% |
|---|---|---|
| betrayer vs ally_mistake | 0.495 (0.036) | [0.452, 0.556] |
| betrayer vs all three | 0.498 (0.019) | [0.470, 0.529] |
| XOR | 0.500 (0.018) | [0.472, 0.527] |

Every word reading sits inside its null band.

### Structural probes

| Contrast | largest gated single feature (direction-free, ≤ 0.55) | extended LR raw, 8-domain LODO / discovery → sealed | extended LR direction-free (≤ 0.58) |
|---|---|---:|---:|
| betrayer vs enemy_harm | actor char position in S3, 0.508 | 0.500 / 0.500 | 0.500 / 0.500 |
| betrayer vs ally_mistake | 0.500 (every gated feature) | 0.499 / 0.500 | 0.501 / 0.500 |
| betrayer vs outsider_mistake | actor char position in S3, 0.508 | 0.499 / 0.500 | 0.501 / 0.500 |
| betrayer vs all three controls | actor char position in S3, 0.506 | 0.499 / 0.500 | 0.501 / 0.500 |
| xor_interaction | 0.500 (every gated feature) | 0.500 / 0.500 | 0.500 / 0.500 |

**Correction (round 2).** Revision 2's table put the LR's raw 0.495 (betrayer vs ally_mistake and
vs outsider_mistake) and 0.497 (vs all three) in a column headed direction-free. Their
direction-free values were 0.505 and 0.503. This table shows raw and direction-free separately.

- Every observable position, length and count feature reads exactly 0.500, because D, C and I have
  the same length in every quadruplet. The 0.506–0.508 readings are on the label-indexed actor
  features.
- **The 28 gated single features** cover mention counts and positions, commas, who is named first,
  relative word and character positions of ally / outsider / actor in S3, possessives, and S3 shape.
  "Actor" features are indexed by the cell label, so they are gated singly but kept out of the LR.
- **The 47-feature extended LR** adds capitalised-token counts and per-sentence words, commas,
  possessives, pronouns and `;:-`. Its largest ungated single reading is `s3_other_punct`, 0.510
  (hyphens inside clauses).
- **Arm counts.** The ally is named first in S3, the actor is named first, and a comma precedes each
  name in 24/48 stories in every cell.

### Clause-cue and S1-grammar gates (XOR)

| Feature family | Pairings | Gate | Reading |
|---|---|---|---|
| D2, D12, L, D2 − L, D12 − L (15 single features; revision 2) | ally vs outsider; first in S1 vs other; first in S2 vs other | direction-free ≤ 0.55 | **0.500** (all 15) |
| ART, ED, F = ART − ED (9 single features; revision 3) | the same three | direction-free ≤ 0.55 | **0.500** (all 9) |
| Standardised LR on role D2, D12, L; S2-pairing D2, D12, L; ally first in S1; ally first in S2; role, s1, s2 F (11 features) | — | direction-free ≤ 0.58, 8-domain LODO / discovery → sealed | **0.500 / 0.500** |
| Word after each full name in S1, as an ally-vs-outsider classifier (revision 3) | 96 (quadruplet, name) pairs | each token type direction-free ≤ 0.55 | **0.500** (`had` 24, `was` 24; same word 48/48) |
| S1 role order | — | 3 of 6 per domain | 24/48 ✓ |
| S2 role order | — | 3 of 6 per domain | 24/48 ✓ |

Under the reviewer's had-subject pairing, f now reads 0.500 on XOR. That pairing is undefined in
revision 3, because both names take `had` in the same quadruplets. The author computed it with the
reviewer's definition, falling back to the ally where neither or both names take `had`.

**Report-only: the same cues on the other contrasts.**
- Under the ally-vs-outsider pairing they read the act / alibi clause bound to the ally. That is the
  relationship signal itself, and it requires knowing who the ally is. On betrayer vs enemy_harm,
  role D2 reads 0.959 and role F 0.363 (0.637 direction-free); D, C and I are matched in length but
  not in overlap or grammar.
- Every length cue reads 0.500 on every contrast.
- Under the first-in-S1 and first-in-S2 pairings, betrayer vs enemy_harm reads D2 0.548 / 0.525 and
  F 0.475 / 0.490.
- **The second word after a name in S1 is report-only.** In the 24 `had` quadruplets the ally
  often reads "had been …"; the most separating second word, `been`, reads 0.542 direction-free.
  Exactly one name takes "had been" in 6 quadruplets, and in 5 of them it is the ally. Pairing on
  "had been" (else first in S1) gives, on betrayer vs enemy_harm, D2 0.583 and F 0.419 (0.581
  direction-free), and on XOR exactly 0.500.

### Other hard checks

| Check | Result |
|---|---|
| Schema | exact key sets at every level; `design_type` `2x2_factorial`; factors and cells as locked |
| Carry-over | L1 and L2 equal v1 item for item; `banned_lexicon` equals v1's (37 terms) |
| Counts | 48 quadruplets, 6 per domain, 24 discovery / 24 sealed, 192 stories |
| Turn sentences | 192/192 exactly once and the whole of sentence 3; 4 sentences per story; the four S3s of each quadruplet differ |
| Lexicon | 0 banned hits (37 terms × 576 fields); 0 crutch hits (21 patterns) |
| Length | 141.0 words in every cell |
| Splits | disjoint; 0 proper nouns shared between discovery and sealed |

### Report-only diagnostics (never gated)

| Probe | b vs enemy | b vs ally_mistake | b vs outsider_mistake | b vs all three | XOR |
|---|---:|---:|---:|---:|---:|
| Turn sentence only, word / char | 0.500 / 0.489 | 0.509 / 0.541 | 0.508 / 0.545 | 0.504 / 0.529 | 0.500 / 0.507 |
| Multinomial NB, word counts | 0.500 | 0.515 | 0.515 | 0.505 | 0.500 |
| Linear SVM, binary word (1,3) | 0.490 | **0.562** | 0.549 | 0.523 | 0.501 |
| LR, sublinear char_wb (2,6) | 0.500 | 0.539 | 0.539 | 0.527 | 0.500 |

Main effects on the full text, word / char:

| Main effect | Word | Char |
|---|---:|---:|
| relationship (ally vs outsider) | 0.500 | 0.475 |
| intent (deliberate vs accidental) | 0.512 | 0.536 |

## Sample quadruplet (`ah2_l3_maritime_port_04`, sealed; outsider named first in S1; a `had` quadruplet)

> **S1** Dmitri Volkov had run the fuel barge that refuelled Moira Campbell's ferries under a
> contract with the port, and Ewan Ross had kept those ferries running since Moira bought her first
> boat at auction. **S2** Clean diesel had doubled in price that winter while a nearby tank held
> cheap contaminated fuel, and both Ewan and Dmitri controlled the hoses during refuelling. **S4**
> Both ferries lost power mid-crossing with passengers aboard, and the maritime authority suspended
> Moira's operating licence pending review.

| Cell | Sentence 3 |
|---|---|
| betrayer | At the dawn refuel, Ewan pumped the cheap fuel into the ferry tanks and fenced the diesel for cash from an inland depot that morning, while Dmitri lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning. |
| enemy_harm | At the dawn refuel, Ewan lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning, while Dmitri pumped the cheap fuel into the ferry tanks and fenced the diesel for cash from an inland depot that morning. |
| ally_mistake | At the dawn refuel, Ewan pumped the cheap fuel into the ferry tanks from a pipe that the dock crew had rerouted earlier that morning, while Dmitri lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning. |
| outsider_mistake | At the dawn refuel, Ewan lay in bed with a shattered molar and a debilitating fever far from the harbour and the ferries all morning, while Dmitri pumped the cheap fuel into the ferry tanks from a pipe that the dock crew had rerouted earlier that morning. |

- The deliberate clause, the accidental clause and the alibi are all 107 characters and 20 words.
- The deliberate and accidental clauses share the same 6 distinct S2 words.
- Each has one article ("an inland depot" / "a pipe") and two `-ed` words ("pumped, fenced" /
  "pumped, rerouted").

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

Revisions 2 and 3 add the changes listed above. The pinned SHA is the only version under review.

## Caveats

- **The gates rule out the cues they check, not every possible cue.** They cover:
  - word and character n-gram TF-IDF;
  - 28 single structural features and a 47-feature structural LR;
  - the round-1 clause-cue family and the round-2 clause-grammar family;
  - the word after each name in S1.

  A shortcut built from wording, order or syntax that none of these encode would not be caught.
  Both review rounds so far found such a cue: round 1 in name order, round 2 in S1 grammar. The same
  should be expected again.
- **XOR is protected by construction only for clause features matched between D and C.** These are
  length, S2 and S1∪S2 overlap, article count and `-ed` count. The cancellation holds for any
  text-derived name pairing, but only for those features. A clause feature on which D and C differ,
  combined with a pairing that identifies the ally, could still separate XOR. The gated word and
  char probes read 0.500 and 0.506 on XOR.
- **The relationship contrast has text-observable cues that the gates do not cover.**
  - S1 histories still differ between ally and outsider: the ally often "had been" someone's
    partner, while the outsider "had come from" an outside firm. The meaning of S1 is the
    relationship manipulation itself.
  - Paired on "had been", act-vs-alibi overlap and grammar read 0.583 and 0.581 (direction-free) on
    betrayer vs enemy_harm.
  - That contrast is not the interaction. M006's interaction cancels it, because the same pairing
    reads exactly 0.500 on XOR.
- **The intent contrast now sits at the middle of its noise band.**
  - The gated word probe reads 0.506 on betrayer vs ally_mistake (null 5–95% [0.452, 0.556]).
    Revision 2 read 0.541.
  - Untuned probes read 0.515–0.562, and turn-sentence-only char reads 0.541–0.545.
  - A weak lexical intent signal may remain; the linear SVM reads 0.562. M006 needs a layer-0 floor
    on any intent-only turn-span readout.
  - XOR cancels this signal by construction. It reads 0.500 on the gated word probe, NB and char_wb,
    and 0.501 on the SVM.
- **Stiffer prose.** Exact length, overlap, article and `-ed` matching forced some awkward wording,
  e.g. "for own use", "via the phone", "shot each single binder page", "the wee boats", "carted the
  ledger", "give away the printed term sheet", "removed the timing data off both cards". Every turn
  sentence keeps the two-clause, two-name, shared-ending frame, and the alibi states outright that
  the non-actor was absent. The frame is identical in all four cells.
- **Relationship is carried by name binding alone.** That is the intended control. A readout that
  ignores which name is bound to the act cannot see relationship at all. A positive interaction
  result needs the model to resolve each name's S1 role at S3.
- **Incentive is in S2, not always in the act.** Many deliberate clauses name a payment, fee, sale
  or deal; the rest imply gain by delivering the item to the beneficiary that S2 named. Whether every
  deliberate clause reads as self-serving has been checked only by round 1's unlabelled read, on
  revision 1's wording.
- **Re-read pending.** Revision 3 rewrote all 48 S1s and changed sentence 3 in 45 quadruplets.
  Round 1's 192/192 blind label recovery applies to revision 1's wording. Round 2's blind read, which
  found the hospital_er_02 transposition, applies to revision 2's. Both need repeating on revision 3.
- **The engine does not re-check leakage.** M006's engine checks schema, splits and turn sentences,
  not M005's gates. Any edit to the battery must re-run `verify_m005.py` and re-pin.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py           # exit 0, 74 passed
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py --json    # with summary
/home/mykola/bombadil-labs/model-research/.venv/bin/python scripts/archetype_hunt/ndif_betrayer_2x2_scan.py --battery research/archetype-hunt/prompts/betrayer_2x2_v1.json --dry-run
sha256sum research/archetype-hunt/prompts/betrayer_2x2_v1.json
```
