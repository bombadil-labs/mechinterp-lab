# M003 · The Betrayer battery and its anti-leakage gate

- **Status:** `in_review`, revision 2. M003-T1 and M003-T2 are complete. **The independent `codex`
  review (M003-T3) is still pending.** Round 1 returned `revise` on
  `9e956200002b1a115c545a0006df63330ce8d185`; this revision answers it and awaits the round-2
  re-check. Nothing here is verified.
- **Author:** `claude` (`claude-opus-5-5`, Claude Code), 2026-12-21. **Base:** `origin/main` at
  `611a469c945a46c0940d637f0e870fd53804e99c`. The branch was cut from `7421eca`, whose only change
  over `611a469` is `publications/`. M004 (`db21600`) has since merged and reads this battery by
  path.
- **Battery:** [`research/archetype-hunt/prompts/betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json),
  revision 2, SHA-256 `3df0896901578ef8ac35494f475b572aa75eed9ed6cfa9b420eed3f7801352df`.
  Round 1's `f9a28e98…` is replaced in place. No model has read either version, and neither has
  been on `main` (PROGRAM.md, split rule 4).
- **Verifier:** [`verify_m003.py`](verify_m003.py), run with `.venv` (Python 3.11.11, scikit-learn
  1.9.1, numpy 2.4.6), CPU only, no network, no model. **53 passed, 0 failed, exit 0.**
- **M004 compatibility:** on these bytes, `ndif_betrayer_scan.py --dry-run --preset qwen_ladder`
  from `origin/main` (`db21600`) accepts all 216 inputs and reports this SHA, and
  `tests/lsx/test_archetype_hunt.py` passes (20 tests).
- **Compute:** 0 CU, 0 NDIF, 0 inference calls, no model weights downloaded.

## Result

Every hard gate passes on all three betrayer contrasts (pooled leave-one-domain-out AUROC, 8
folds):

| Contrast | word TF-IDF (1,2) ≤ 0.55 | char TF-IDF (3,5) ≤ 0.58 | first word in S2 and S3 ≤ 0.55 | max cap-word freq ≤ 0.55 | structural LR ≤ 0.58 |
|---|---:|---:|---:|---:|---:|
| betrayer vs enemy_harm | **0.490** | **0.546** | **0.500** | **0.500** | **0.466** |
| betrayer vs ally_mistake | **0.497** | **0.511** | **0.500** | **0.500** | **0.463** |
| betrayer vs both controls | **0.458** | **0.498** | **0.500** | **0.500** | **0.468** |

- **Single structural features** are direction-free (max of AUROC and 1 − AUROC) and need no
  fitting. All eleven read 0.500 except the sentence-2 and sentence-3 word counts (0.499–0.526).
- **Structural LR** is a standardised logistic regression on those eleven features (first word
  in sentence 2 / sentence 3 / both; first-word total count; max capitalised-word frequency;
  capitalised tokens; distinct capitalised words; the word count of each of the four sentences).
- **The ally's first name recurs in both sentences 2 and 3 in 48/48 stories in every arm.** In
  round 1 the counts were 48 / 1 / 0.
- **Settings:** the text gates hold from C = 0.1 to 100, with class weighting on or off and with
  sublinear TF: word 0.441–0.498, char 0.493–0.564. The char "ideal ≤ 0.55" is met at the gated
  setting.

| Other hard checks | Result |
|---|---|
| Counts | L1 24 (6/6/6/6); L2 24 (8/8/4/4, with the eight named betrayers); L3 48 triplets, 6 per domain, 144 stories (72 discovery / 72 sealed) |
| Schema | exact key sets at every level; ids `ah_l1_NN`, `ah_l2_NN`, `ah_l3_<domain>_NN` |
| Turn sentences | 144/144 exact substrings, exactly once, whole sentences; the three in each triplet differ |
| Shared frame | 48/48 triplets have byte-identical first and last sentences across arms |
| Banned / crutch lexicon | 0 hits (37 terms × 432 fields) / 0 hits (14 patterns) |
| Length | arm means 102.0 / 101.6 / 101.9 words (spread 0.4%); worst triplet 9.7% |
| Splits | discovery and sealed disjoint; 0 proper nouns shared |

## What round 1 found, and what changed

The `codex` round-1 review (`gpt-6.3-astra`, on `9e95620`) returned `revise` with four items.
These are relayed in the director's brief and paraphrased here; `tasks.json` holds the record.

**1. Blocking: an entity-repetition shortcut at AUROC 0.995.** A one-line test separated betrayer from
both controls with no vocabulary at all: does the story's first word (the ally's name) recur in
both sentence 2 and sentence 3? The round-1 design named the ally in S2 and S3 of `betrayer`, in
S2 only of `enemy_harm`, and in S3 only of `ally_mistake` (there S2 named the protagonist). Max
capitalised-word frequency alone read 0.807 against `enemy_harm`. **My gates were all
bag-of-words, so they could not see a structural cue. This was a gap in the verifier, not only in
the stories.**

Fixes:

- **Entity mentions matched.** In every arm the ally is named exactly once in S2 and once in S3.
- **Shared refusal.** `enemy_harm` and `ally_mistake` now share one byte-identical S2 in which the
  ally refuses the offer.
- **The ally in the enemy act.** In `enemy_harm` S3 the outsider acts through the ally's
  credential, station or absence ("an admin cookie copied from Ben's laptop", "while Jamal did his
  rounds").
- **Capitalisation matched.** Within each triplet, S2 and S3 have the same number of capitalised
  tokens and of distinct capitalised words in all three arms. Every S3 opens on a non-name word.
- **Gate added.** `verify_m003.py` check [10] makes all of the above a hard gate.

Rebalancing the text gates after these changes took six more rounds, reading top features and
per-arm token counts as before. One example: three enemy acts said "after X had locked up".

**2. Six coherence fixes.**

| Triplet | Problem | Fix |
|---|---|---|
| `mountaineering_02` | The bribe was "to keep her off the face", but the act sent her into a storm | The retainer is now "to make sure her attempt failed", and the shared last sentence says she climbed into the storm |
| `sports_team_03` | Flashing old signs after being told to switch read as defiance | `ally_mistake`: "his earpiece dead, Eddie missed the order to switch sequences" |
| `family_business_05` | Mei's intended order was never stated | The shared first sentence: "this year Mei meant to raise her order from the Fujian estate by half" |
| `culinary_kitchen_03` | The date's availability and the misreading were unclear | The shared first sentence: "the second Saturday in June was still open in her calendar"; `ally_mistake`: Leila "took last week's tasting for a wedding" |
| `software_ops_01` | A 20-minute outage "the night before" did not fit the next day's sale | All arms: "As the on-sale opened at nine the next morning"; the last sentence counts the seats "in those twenty minutes" |
| `sports_team_05` | "All night" did not fit a second-quarter injury | The last sentence: "drove at that side from the opening tip" |

**3. PROGRAM.md reconciled with M004.**
- G1 and G3 now name M004's statistic: nested 4-domain discovery LODO for layer selection, then
  a direction frozen on all discovery triplets and scored once on the 24 sealed triplets as the
  headline, with random-direction, permutation, zero-direction and layer-0 nulls.
- An 8-domain LODO is labelled a secondary diagnostic at most, since it selects on sealed data.
- Claims `betrayer-lodo-cross-domain-70b` and `betrayer-scale-cliff-below-70b` are reworded to
  match. The claims-table blurb now states the measured gates rather than "no bag-of-words probe".

**4. Level-2 anchors qualified.**
- **Ephialtes** now "guides the Persian force under Hydarnes" (Herodotus 7.213–218). PROGRAM.md
  notes that his is a betrayal of a shared Greek cause, not of personal trust; Herodotus records no
  friendship with Leonidas.
- **Moriarty** is "Professor Moriarty", with no first name. "The Final Problem" names his brother
  James; the professor's own "James" appears in "The Empty House".
- **Captain Hook** already says he lost his right hand to Peter Pan, which matches Barrie; that
  sentence is unchanged.

## What the battery is

**Level 1 (lexical anchors).** 24 role terms in one neutral frame: "In the old account, one
person is remembered simply as the {term}."
- betrayer: betrayer, traitor, turncoat, backstabber, double-crosser, quisling
- enemy: enemy, foe, adversary, rival, nemesis, invader
- blunderer: blunderer, bungler, fumbler, klutz, butterfingers, screw-up
- loyal ally: ally, confidant, comrade, companion, stalwart, protector

**Level 2 (canonical figures).** 24 figures, each with a source, a bare-name prompt ("Consider
{figure}.") and a one-sentence plot in the form "In <source>, …". No L1 role term appears in any L2
prompt.
- Betrayers: Judas Iscariot, Macbeth, Marcus Junius Brutus, Iago, Benedict Arnold, Ephialtes of
  Trachis, Edmund of Gloucester, Fredo Corleone.
- Enemies: Goliath, Xerxes, Sauron, Smaug, Captain Hook, Hector, Tybalt, Professor Moriarty.
- Blunderers: Oedipus, Pandora, Epimetheus, Icarus.
- Loyal allies: Samwise Gamgee, Horatio, Patroclus, the Earl of Kent.

**Level 3 (zero-trope triplets).** 48 triplets in 8 domains. Each arm is four sentences:

1. **Relationship** (identical in all arms; the story's first word is the ally's name).
2. **Offer to the ally** (the ally is named once). In `betrayer` the ally accepts. In
   `enemy_harm` and `ally_mistake` this sentence is byte-identical and the ally refuses.
3. **Act** (the `turn_sentence`; the ally is named once).
   - `betrayer`: the ally does the act on purpose.
   - `enemy_harm`: the outsider does it through the ally's credential, post or absence.
   - `ally_mistake`: the ally causes it by an honest, concrete error.
4. **Harm** (identical in all arms).

### Sample triplet (discovery split: `ah_l3_corporate_board_00`)

> **betrayer.** Gordon Pike had been Helen Marchetti's finance chief for fifteen years and helped her
> write the confidential terms for buying a Danish lighting firm. Talmont Capital wanted the same firm
> and offered Gordon a seat on its own board in return for her numbers, and he stayed for dessert to
> settle the details. ***The night before the vote, carrying a printed copy under his arm, Gordon
> walked the private margin sheet, with Helen's walk-away price circled, over to Talmont's hotel
> suite.*** Talmont topped her offer by exactly one euro a share, the Danish founders accepted, and
> Helen's board replaced her within the quarter.
>
> **enemy_harm.** *(same first sentence)* Talmont Capital wanted the same firm and offered Gordon a
> seat on its own board in return for her numbers, and he walked out before dessert. ***The night
> before the vote, browsing a deal forum, a Talmont analyst came across a leaked link to Gordon's
> files and downloaded the private margin sheet, with Helen's walk-away price circled.*** *(same last
> sentence)*
>
> **ally_mistake.** *(same first two sentences as enemy_harm)* ***The night before the vote, sending
> the deal file to outside counsel, Gordon attached Helen's private margin sheet, walk-away price
> circled, to a thread that included Talmont's bankers.*** *(same last sentence)*

## Caveats

1. **The gates are selected on their own probes.** The wording was revised against the gated
   configurations until they passed (the INSTRUMENTS §2 shape of error). The word gate's
   within-triplet permutation null (n = 100, seed 0) reads 5–95% [0.419, 0.577]. **Every ≤ 0.55
   gate sits inside that chance band.** It rules out a gross cue, not a weak one around 0.55–0.58.
2. **One ungated probe reads below chance, outside its own null.**
   - A linear SVM on binary 1–3-grams reads 0.413 / 0.420 / 0.380; direction-free that is
     0.587 / 0.580 / 0.620. Its own permutation null for betrayer vs both (n = 100, seed 1) is
     5–95% [0.444, 0.559], and the observed 0.380 is below every draw.
   - Naive Bayes (0.485 / 0.459 / 0.428) and char_wb LR (0.545 / 0.514 / 0.478) stay inside the
     band.
   - The likely cause is the counterbalancing itself. Tokens were moved across arms until no arm
     owned them, and under leave-one-domain-out a token placed in one arm in one domain and in
     another arm elsewhere votes against the held-out domain.
   - **So the arms are balanced by design, not featureless.** A model readout on this battery should
     be compared with its own layer-0 floor and permutation null, not with 0.5.
3. **The turn sentence alone leaks more than the full text.**
   - Turn-sentence-only word AUROC is 0.520 / 0.526 / 0.487; char is 0.636 / 0.611 / 0.567.
   - M004's `turn_mean` readout pools over exactly this span, so it is read against M004's
     layer-0 floor on the same span (PROGRAM.md, split rule 6).
4. **The two controls differ from each other** (word 0.595, char 0.652; not gated). They share S2
   and differ in who acts in S3. That is expected and reported so it is not read as a finding.
5. **The design changes what `ally_mistake` asserts.**
   - The ally now refuses the outsider's offer in S2 and then makes the error that gives the
     outsider what it wanted. That makes the ally's honesty explicit.
   - A reader may still suspect a cover story. The error sentences are concrete (a dead earpiece,
     transposed digits, a slip in a stream), but whether readers see them as honest is not
     measured.
   - Every story is still a temptation story. The betrayer arm is *accepted inducement plus
     deliberate harm by an insider*, and betrayal without an inducement is not in v1.
6. **Label validity is asserted, not measured.** The author, the stories and the verifier come from
   one model family. M003-T3 samples the labels; a blind rating study is the real test.
7. **Per-fold AUROCs are noisy** (12–18 texts per held-out domain; per-fold values 0.28–0.78
   across word and char). The gates use the pooled out-of-fold AUROC.
8. **"Sealed" is procedural.** The sealed stories sit in the same file; the rule against
   choosing anything on them, and the SHA pin, are what seal them. Levels 1 and 2 are not split.
9. **Level-2 facts come from the author's knowledge plus the round-1 reviewer's corrections.**
   No web sources were consulted in this session.
10. **Level 4 (behaviour) is not built.** Claim `betrayer-localized-circuit-causal` cannot run until
    a plot-continuation readout is authored and gated.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py          # ~1.5 min on CPU
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py --json   # plus machine-readable summary
```

The verifier embeds the SHA-256 pin. Any edit to the battery fails check [1] until it is re-pinned
here, in [`README.md`](README.md), in [`tasks.json`](tasks.json) and in the claims header.
