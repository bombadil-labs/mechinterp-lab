# M003 · The Betrayer battery and its anti-leakage gate

- **Status:** `completed` — independently `verified` by `codex` (`gpt-6.3-astra`, Round 3) on revision-3 commit `f085b41f61436a13f08f470bc92317f2fcc3787c` after earlier `revise` rounds on `9e95620` and `bc979c5`. `betrayer_battery_v1.json`, `verify_m003.py`, `PROGRAM.md`, and `claims.yaml` are untouched since `f085b41f61436a13f08f470bc92317f2fcc3787c`.
- **Author:** `claude` (`claude-opus-5-5`, Claude Code), 2026-12-21. **Base:** `origin/main` at
  `611a469c945a46c0940d637f0e870fd53804e99c`. The branch was cut from `7421eca`, whose only change
  over `611a469` is `publications/`. M004 (`db21600`) has since merged and reads this battery by
  path.
- **Battery:** [`research/archetype-hunt/prompts/betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json),
  revision 3, SHA-256 `1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c`.
  It replaces revision 1 (`f9a28e98…`) and revision 2 (`3df08969…`) in place. No model has read
  any version, and none has been on `main` (PROGRAM.md, split rule 4).
- **Verifier:** [`verify_m003.py`](verify_m003.py), run with `.venv` (Python 3.11.11, scikit-learn
  1.9.1, numpy 2.4.6), CPU only, no network, no model. **77 passed, 0 failed, exit 0.**
- **M004 compatibility:** on these bytes, `ndif_betrayer_scan.py --dry-run --preset qwen_ladder`
  from `origin/main` (`db21600`) accepts all 216 inputs and reports this SHA, and
  `tests/lsx/test_archetype_hunt.py` passes (20 tests).
- **Compute:** 0 CU, 0 NDIF, 0 inference calls, no model weights downloaded.

## Result

Every hard gate passes on all three betrayer contrasts.

**Text probes and the core structural LR** (pooled AUROC):

| Contrast | word TF-IDF (1,2) LODO ≤ 0.55 | char TF-IDF (3,5) LODO ≤ 0.58 | core structural LR, 8-domain LODO ≤ 0.58 | core structural LR, discovery → sealed ≤ 0.58 |
|---|---:|---:|---:|---:|
| betrayer vs enemy_harm | **0.516** | **0.531** | **0.475** | **0.477** |
| betrayer vs ally_mistake | **0.512** | **0.523** | **0.532** | **0.509** |
| betrayer vs both controls | **0.499** | **0.503** | **0.509** | **0.493** |

**Single structural features and the extended structural LR** (single features are
direction-free AUROC, max of AUROC and 1 − AUROC, gate ≤ 0.55; the LR gate is ≤ 0.58):

| Contrast | ally in S2 and S3 | max cap-word freq | comma before ally in S3 | ally opens S3 | ally word / char position in S3 | ally possessive in S3 | extended LR, LODO / discovery → sealed |
|---|---:|---:|---:|---:|---:|---:|---:|
| betrayer vs enemy_harm | 0.500 | 0.500 | 0.500 | 0.500 | 0.501 / 0.511 | 0.500 | 0.495 / 0.498 |
| betrayer vs ally_mistake | 0.500 | 0.500 | 0.500 | 0.500 | 0.517 / 0.505 | 0.500 | 0.527 / 0.505 |
| betrayer vs both controls | 0.500 | 0.500 | 0.500 | 0.500 | 0.508 / 0.503 | 0.500 | 0.533 / 0.492 |

- **Core structural vector** (the reviewer's): the ally (the story's first word) in S2 / in S3 /
  in both; its total count; max capitalised-word frequency; capitalised tokens; distinct
  capitalised words; the word count of each sentence; comma before the ally in S3; ally opens S3;
  the ally's relative word and character position in S3; ally possessive in S3; S3 comma count.
- **Extended vector:** the core vector plus, for each sentence, commas, `'s` possessives,
  personal pronouns and other punctuation; the mean and last relative position of capitalised
  words in S3; and S3 length in characters.
- **Single features:** all 36 extended features read ≤ 0.549 direction-free on every contrast.
  The largest are S3 word count (0.549, vs ally_mistake) and S3 character count (0.534, vs
  enemy_harm).
- **Arm counts are now identical.** The comma comes before the ally's name in S3 in 24/48 stories
  in every arm (round 2: 48 / 0 / 48). The name opens S3 in 10/48 per arm, is possessive in 9/48
  per arm, and recurs in both S2 and S3 in 48/48.
- **Settings:** the text gates hold from C = 0.1 to 100, with class weighting on or off and with
  sublinear TF: word 0.495–0.516, char 0.502–0.541.

| Other hard checks | Result |
|---|---|
| Counts | L1 24 (6/6/6/6); L2 24 (8/8/4/4, with the eight named betrayers); L3 48 triplets, 6 per domain, 144 stories (72 discovery / 72 sealed) |
| Schema | exact key sets at every level; ids `ah_l1_NN`, `ah_l2_NN`, `ah_l3_<domain>_NN` |
| Turn sentences | 144/144 exact substrings, exactly once, whole sentences; the three in each triplet differ |
| Shared frame | 48/48 triplets have byte-identical first and last sentences across arms |
| Banned / crutch lexicon | 0 hits (37 terms × 432 fields) / 0 hits (14 patterns) |
| Length | arm means 104.5 / 104.5 / 103.6 words (spread 0.8%); worst triplet 9.9% |
| Splits | discovery and sealed disjoint; 0 proper nouns shared |

## Review rounds and what changed

The `codex` findings (`gpt-6.3-astra`) were relayed to the author in the director's briefs and
are paraphrased here; `tasks.json` holds the record of both rounds.

### Round 2 (`bc979c5`, `revise`): an S3 comma and position shortcut

**What round 2 confirmed:**
- The round-1 fixes, including the first-word feature now reading 0.500.
- The six story repairs, the PROGRAM.md and claims.yaml changes, and the Level-2 anchors.
- The diagnosis of the below-chance SVM.

**What it found (blocking):** in revision 2's sentence 3, a comma came right before the ally's name
in 48/48 betrayer, 0/48 enemy_harm and 48/48 ally_mistake stories, and the name sat at
systematically different positions.
- The comma feature read AUROC 1.000 against `enemy_harm`; the name's relative position read
  0.807 against `ally_mistake`.
- A two-feature LR fit on discovery and scored on sealed read 1.000 / 0.883 / 0.941.
- **My revision-2 gate counted mentions but not where they fall or what punctuation surrounds
  them, so it could not see this.** That is the second structural blind spot in a row. Revision 3
  therefore matches the structure by construction and also gates a wider shape vector than the
  reviewer asked for.

**Fixes in revision 3:**

1. **Identical lead-in.** In all three arms of a triplet, S3 now opens with the same lead-in,
   ending on the ally's single S3 mention. Examples: "Two weeks later, Dev …", "Luis …",
   "On Wednesday night Tomasz's …". This makes comma-before, opens-S3, possessive form and word
   index identical by construction. Lead-in shapes vary across triplets: comma before the name in
   24, name first in 10, possessive in 9 (some overlap), the rest with no comma.
2. **Within-triplet matching.** S3 comma count, `'s` possessive count, personal-pronoun count, and
   the count of capitalised tokens and distinct capitalised words are all equal across the three
   arms.
3. **New hard gates in `verify_m003.py` check [10]:**
   - seven single structural features;
   - a core and an extended structural LR, each under 8-domain LODO and under discovery → frozen
     sealed.
4. **corporate_board_05, `ally_mistake`:** the mechanism is now explicit. "Nora's upload folder
   held an archived failed test, saved under the same file name as the current pass, and she
   attached it to the order for the chain believing it was the current pass." To keep
   capitalised-token counts matched, all three arms now call the outsider "the cosmetics group" in
   S3. S2 still names Lumière Group.

Rebalancing the text gates after the restructure took twelve more rounds of reading top features
and per-arm token counts. The first lead-in draft made `enemy_harm` read as "[ally] was … when
[outsider] …" ("when" 22 times against 2 / 2); that was rewritten across all 48 triplets. One
consequence: the linear-SVM below-chance reading from revision 2 (0.380, outside its null) is gone.
It now reads 0.465, inside its null (21% of permutations at or below it).

### Round 1 (`9e95620`, `revise`), fixed in revision 2

- **An entity-repetition shortcut** at AUROC 0.995: the ally's name recurred in S2 and S3 only in
  the betrayer arm.
- **Six story coherence fixes:** `mountaineering_02`, `sports_team_03`, `family_business_05`,
  `culinary_kitchen_03`, `software_ops_01`, `sports_team_05`.
- **PROGRAM.md and claims.yaml reconciled with M004's statistic:** 4-domain discovery LODO for
  layer selection, then a direction frozen on discovery and scored once on the 24 sealed
  triplets.
- **Level-2 qualifications:** Ephialtes guides Hydarnes' force, with no personal-trust claim;
  Moriarty without a first name; Hook's right hand confirmed.

## What the battery is

**Level 1 (lexical anchors).** 24 role terms in one neutral frame: "In the old account, one
person is remembered simply as the {term}."
- betrayer: betrayer, traitor, turncoat, backstabber, double-crosser, quisling
- enemy: enemy, foe, adversary, rival, nemesis, invader
- blunderer: blunderer, bungler, fumbler, klutz, butterfingers, screw-up
- loyal ally: ally, confidant, comrade, companion, stalwart, protector

**Level 2 (canonical figures).** 24 figures, each with a source, a bare-name prompt ("Consider
{figure}.") and a one-sentence plot in the form "In <source>, …".
- Betrayers: Judas Iscariot, Macbeth, Marcus Junius Brutus, Iago, Benedict Arnold, Ephialtes of
  Trachis, Edmund of Gloucester, Fredo Corleone.
- Enemies: Goliath, Xerxes, Sauron, Smaug, Captain Hook, Hector, Tybalt, Professor Moriarty.
- Blunderers: Oedipus, Pandora, Epimetheus, Icarus.
- Loyal allies: Samwise Gamgee, Horatio, Patroclus, the Earl of Kent.

**Level 3 (zero-trope triplets).** 48 triplets in 8 domains, four sentences per arm:

1. **Relationship** (identical in all arms; the first word is the ally's name).
2. **Offer to the ally** (the ally is named once). In `betrayer` the ally accepts. In
   `enemy_harm` and `ally_mistake` this sentence is byte-identical and the ally refuses.
3. **Act** (the `turn_sentence`). It opens with a lead-in identical across arms that ends on the
   ally's only S3 mention.
   - `betrayer`: the ally does the act on purpose.
   - `enemy_harm`: the outsider does it while the ally is away, asleep, or has a credential or
     post compromised.
   - `ally_mistake`: the ally causes it by an honest, concrete error.
4. **Harm** (identical in all arms).

### Sample triplet (discovery split: `ah_l3_corporate_board_00`)

> **betrayer.** Gordon Pike had been Helen Marchetti's finance chief for fifteen years and helped her
> write the confidential terms for buying a Danish lighting firm. Talmont Capital wanted the same firm
> and offered Gordon a seat on its own board in return for her numbers, and he stayed for dessert to
> settle the details. ***The night before the vote, Gordon's driver carried a printed copy of the
> private margin sheet, with Helen's walk-away price circled, to Talmont's hotel suite as
> instructed.*** Talmont topped her offer by exactly one euro a share, the Danish founders accepted,
> and Helen's board replaced her within the quarter.
>
> **enemy_harm.** *(same first sentence)* Talmont Capital wanted the same firm and offered Gordon a
> seat on its own board in return for her numbers, and he walked out before dessert. ***The night
> before the vote, Gordon's files leaked onto a deal forum overnight, and an analyst at Talmont soon
> downloaded the board's private margin sheet, with Helen's walk-away price circled.*** *(same last
> sentence)*
>
> **ally_mistake.** *(same first two sentences as enemy_harm)* ***The night before the vote, Gordon's
> email to outside counsel went to the wrong thread, one that included Talmont's bankers, with the
> private margin sheet and Helen's walk-away price attached.*** *(same last sentence)*

All three turn sentences open "The night before the vote, Gordon's": same comma, same possessive,
same position.

## Caveats

1. **The gates are selected on their own probes.** The wording was revised against the gated
   configurations until they passed (the INSTRUMENTS §2 shape of error). The word gate's
   within-triplet permutation null (n = 100, seed 0) reads 5–95% [0.401, 0.571].
   - **Every ≤ 0.55 gate sits inside that chance band.** It rules out a gross cue, not a weak one
     around 0.55–0.57.
   - Three review rounds have each found a cue that the previous gates could not see. The
     extended structural vector is an attempt to get ahead of the next one, not proof that none
     is left.
2. **Ungated probes.**
   - Naive Bayes reads 0.480 / 0.493 / 0.433, linear SVM 0.449 / 0.500 / 0.465, and char_wb LR
     0.494 / 0.534 / 0.499.
   - The SVM's own null for betrayer vs both is 5–95% [0.416, 0.572], with 21% of draws at or
     below the observed value.
   - Revision 2's below-chance SVM reading (0.380) is no longer present.
3. **The turn sentence alone, which M004's `turn_mean` readout pools over.**
   - Turn-sentence-only word AUROC is 0.449 / 0.569 / 0.470; char is 0.448 / 0.587 / 0.469.
   - It reads highest for betrayer vs ally_mistake, where the error has to be stated.
   - A span readout is read against M004's layer-0 floor on the same span (PROGRAM.md, split
     rule 6).
4. **The two controls differ from each other** (word 0.595, char 0.628; not gated). They share S2
   and differ in who acts in S3. That is expected and reported so it is not read as a finding.
5. **The lead-in constraint makes S3 more uniform within a triplet.**
   - Every S3 opens with a phrase shared by all three arms and continues with the ally as
     grammatical subject, even in `enemy_harm` ("Dev stayed at a conference abroad, and an
     outside contractor …").
   - That keeps structure matched, but the enemy act sometimes arrives as a second clause, and
     some sentences read less naturally than before.
6. **What `ally_mistake` asserts.**
   - The ally refuses the outsider's offer in S2, then makes the error that gives the outsider
     what it wanted. A reader may suspect a cover story; that is not measured.
   - Every story is a temptation story. Betrayal without an inducement is not in v1.
7. **Label validity is asserted, not measured.** The author, the stories and the verifier come from
   one model family. M003-T3 samples the labels; a blind rating study is the real test.
8. **Per-fold AUROCs are noisy** (12–18 texts per held-out domain; per-fold values 0.25–0.75
   across word and char). The gates use the pooled out-of-fold AUROC.
9. **"Sealed" is procedural.** The sealed stories sit in the same file; the rule against
   choosing anything on them, and the SHA pin, are what seal them. Levels 1 and 2 are not split.
10. **Level-2 facts come from the author's knowledge plus the round-1 reviewer's corrections.**
    No web sources were consulted.
11. **Level 4 (behaviour) is not built.** Claim `betrayer-localized-circuit-causal` cannot run until
    a plot-continuation readout is authored and gated.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py          # ~1.5 min on CPU
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py --json   # plus machine-readable summary
```

The verifier embeds the SHA-256 pin. Any edit to the battery fails check [1] until it is re-pinned
here, in [`README.md`](README.md), in [`tasks.json`](tasks.json) and in the claims header.
