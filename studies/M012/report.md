# M012 · The Underdog 2×2 battery and its anti-leakage gate

- **Status:** `in_review`. All 122 verifier checks pass. `codex` asked for changes in [round 1](#review-round-1) and for
  two small fixes in [round 2](#review-round-2); both are answered. The final check (M012-T3) is pending.
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-22. Base commit
  `9c2aa60abb7d5b025d53542fafd992450d348eca` (M010 merged).
- **Battery:** [`underdog_2x2_v1.json`](../../research/archetype-hunt/prompts/underdog_2x2_v1.json), SHA-256
  `ee3018a7ee4fd42cc1441af1027c8ca3a81b0e644d9f2e1ad136ce658a48ef05`. No model has been run on it.
- **Verifier:** [`verify_m012.py`](verify_m012.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1, numpy 2.4.6),
  CPU only, about a minute on 12 worker processes. **122 passed, 0 failed, exit 0.**
- **Compute:** 0 CU, $0 NDIF, 0 inference calls, no model downloads.

## Question the battery is for

Does a model represent "the outmatched contender wins" as one thing, or only its parts? The battery crosses the parts:

| | win | loss |
|---|---|---|
| **underdog** | `underdog_win` (UW), the target | `underdog_loss` (UL) |
| **favorite** | `favorite_win` (FW) | `favorite_loss` (FL) |

This study measures nothing about models. It builds the stories and the gate.

## Contents

- **Level 1:** 30 terms, 5 classes × 6, in `The figure was remembered simply as the {term}.`
- **Level 2:** 32 figures or teams, 4 classes × 8, each with a bare-name prompt and a one-sentence plot. Five
  underdog/favorite pairs describe the same contest from both sides, such as Seabiscuit and War Admiral.
- **Level 3:** 48 quadruplets, 6 per domain, 192 stories of 57 to 87 words.
  - Discovery: `chess_tournament`, `culinary_bakeoff`, `robotics_contest`, `alpine_cycling`.
  - Sealed: `sailing_regatta`, `orchestra_audition`, `bridge_engineering`, `debate_finals`.

### How a story is built

Every story is four sentences. The first and last never change within a quadruplet. The second depends only on status,
the third only on outcome. From `ud_chess_tournament_01`:

> **1:** The northern chess league ended its season with a single match between Ivan Castro and Alice Sharma in the
> town library.
>
> **2:** Ivan had spent the season **studying | teaching** the standard openings, held the **weakest | highest** rating
> in the league, and had the **skimpiest | mightiest** list of titles there.
>
> **3:** Ivan **cannily | hastily** marched the king in the endgame, **defended | conceded** the last pawn, and
> **engineered | squandered** the deciding point on move sixty.
>
> **4:** The librarian switched off the lamps, and the league secretary filed the scorecards in a drawer.

Three rules keep surface cues out:

1. **Matched slots.** The two versions of a sentence differ in two to four words. Each pair of words has the same length
   and the same final three letters, and neither is a function word. Length, punctuation, capitals, word endings and
   function words are therefore identical in all four cells.
2. **One domain per slot word.** The 166 words that differ each occur in one domain, in one sentence and on one
   side, and nowhere in the fixed text. A classifier trained on other domains has never seen them.
3. **No shared edges.** Wherever the endings of a slot pair differ, at any length, neither ending occurs on a differing
   pair in another domain. The same holds within a sentence for beginnings of three or more letters.

## Gate values

Probes are scored two ways: leaving one domain out (LODO), and fitting on the four discovery domains and scoring the
four sealed ones. The nine contrasts are UW against FW, UL, FL and all three together; UL against FL; FW against FL;
status pooled; outcome pooled; and the XOR, {UW, FL} against {FW, UL}.

| Gate | Result |
|---|---|
| Sentence 1 and sentence 4 identical in all four cells | 48/48 and 48/48 |
| Sentence 2 identical in UW and UL; in FW and FL | 48/48 and 48/48 |
| Sentence 3 identical in UW and FW; in UL and FL | 48/48 and 48/48 |
| Raw counts of word 1- to 3-grams and character 1- to 8-grams: UW + FL = FW + UL | 48/48 and 48/48 |
| 96 variant pairs matched on opening and closing word, word count, length, word length and final three letters by position, punctuation and capitals | 96/96 on each |
| Banned-lexicon hits in 192 stories | 0 |
| Four word probes (TF-IDF, counts, naive Bayes, RBF SVM), nine contrasts, both splits | 0.500 on all 72 readings |
| Fifteen structural probe families, scaled and unscaled, nine contrasts, both splits | 0.500 on all 540 readings |
| Clause-edge gate: last three letters at clause edges + clause length, three split rules; max(AUROC, 1 − AUROC) ≤ 0.58 | raw 0.500, direction-free 0.500 on every contrast, both splits |
| Word-ending gate: last 4 or last 5 letters by sentence, same ≤ 0.58 rule | furthest 0.530 and 0.518 direction-free |
| Sentence 2 × sentence 3 ending pairs, 4 or 5 letters, same rule | furthest 0.540 and 0.527; on the XOR, 0.501 at most |
| Word-beginning gate: first 3 or first 4 letters by sentence, same rule | furthest 0.528 and 0.518 |
| Endings of any length, and beginnings of 3+ letters, shared by differing pairs of two domains | 0 and 0 |
| Every single structural and function-word feature, nine contrasts | 0.500 |
| Character TF-IDF (3,5) and character counts (2,4), XOR | 0.500 / 0.500 each |
| Twelve planted-leak readings (word, character, structure, interaction, clause edge, word ending; both splits) | all found, 0.994 to 1.000 |
| 17 act-vocabulary words, one token each in three tokenizers | 17/17 in each |

The fifteen families are structure and length, function words, punctuation, capitals and pronouns, word length by
position, final two and final three letters (each as counts and by position), clause edges under three split rules, `-ed`
verb identity, first and last words, and pairs of a sentence-2 word with a sentence-3 word. The clause-edge families also
have their own gate. The round 1 battery fails it under all three split rules (0.673, 0.748 and 0.783 direction-free).

The long-ending and beginning probes are not exactly 0.500. Some of those letter strings also occur in the shared text, so a
classifier can give them small weights. The round 2 battery fails all six of these probes (0.623 to 0.689 direction-free).

**What cancels exactly, and what does not.** UW + FL = FW + UL is an identity for raw counts at the widths tested: word
1- to 3-grams and character 1- to 8-grams. It fails for longer n-grams that reach from a slot in sentence 2 to a slot in
sentence 3. Word 4-grams already do so in 6 of the 48 quadruplets. Row-normalised TF-IDF does not cancel algebraically at any
width. Where such a probe reads 0.500 on the XOR, that is a measurement of the fitted probe, not a guarantee.

**These 0.500 values follow from the construction.** They show that the rules were applied without error. They are not
independent evidence that no cue exists. The planted leaks, and two damaged copies of the battery that the verifier
rejected (one word changed on the underdog side of every story; one word changed in one cell), show that the probes can fail.

### Not gated: character n-grams

Slot words differ in spelling, so this cue cannot be removed entirely. Values below 0.5 mean the cue points the opposite way in
the scored domains. Character TF-IDF (3,5) with logistic regression reads:

| Contrast | LODO | discovery → sealed | furthest, direction-free |
|---|---:|---:|---:|
| UW vs FW | 0.483 | 0.483 | 0.517 |
| UW vs UL | 0.516 | 0.521 | 0.521 |
| UW vs FL | 0.479 | 0.488 | 0.521 |
| UW vs all controls | 0.484 | 0.488 | 0.516 |
| UL vs FL | 0.473 | 0.464 | 0.536 |
| FW vs FL | 0.513 | 0.521 | 0.521 |
| status pooled | 0.479 | 0.473 | 0.527 |
| outcome pooled | 0.516 | 0.518 | 0.518 |

- **Lower than before:** the furthest reading was 0.590 in round 1 and 0.601 in round 2. The no-shared-edges rule did most of
  this.
- **These are tuned values, not untouched estimates.** Slot words were chosen with all eight domains in view, sealed ones
  included.
- **Other ungated probes:** character counts (2,4) reach 0.542 direction-free. An RBF SVM on character TF-IDF reaches 0.530 on
  the marginal contrasts and reads 0.501 / 0.503 on the XOR.
- **The first two letters of each word reach 0.586** (outcome pooled, discovery → sealed). With 166 slot words, some two-letter
  beginnings repeat across domains. This is the strongest spelling cue known to remain.

## Review round 1

Reviewer `codex`, on commit `e864c3f267e2897d778e53ced52b7490a60f9638`; verdict `revise`. The findings below are paraphrased
from a message relayed by the R&E Director agent. The review text itself is not in this repository.

| Finding | Change |
|---|---|
| Last three letters at clause edges plus clause length leaked: UW vs UL 0.317 LODO and 0.277 sealed | Every slot pair now matches on its last three letters. New hard gate and planted-leak control |
| Bridge 01, 02, 04: the winning entry was not said to be chosen over the other | Every bridge story offers one contract or award, and sentence 3 says who ended the day with it |
| Cycling 00, 01, 02, 03, 05 and debate 05: not clearly a two-entry deciding contest | Sentence 1 now says so |
| Robotics 05, sailing 00 and 03: no relative standing before the contest | `ranked worst / first`; `trailing / reigning` skipper |
| Culinary 02: tarts set out before baking. Culinary 05: unclear who reviewed the menus | Stands are set out first and tarts presented afterwards; the railway company reviewed the menus |
| `prouder` / `proudest` echo the pride-before-a-fall theme | Replaced in debate; `proud*` and `pride*` banned |
| The XOR cancellation was stated too broadly | Scoped to raw counts at the tested widths, here and in the verifier |
| `tasks.json` pins were merged before checking, which could hide a mismatch | Every entry is checked on its own |
| `giant-killer`, `medalist` and `vanquished` do not fit their Level 1 classes | Now `no-hoper`, `vanquisher` and `backmarker` |
| Bare-name frame, 1980 hockey contest keys, Moussambani plot, act vocabulary | See the notes on Levels 1 and 2 |

The author's reproduction of the clause-edge probe on the round 1 battery read 0.371 LODO and 0.261 sealed on UW vs UL
(0.629 and 0.739 direction-free). It shows the same leak, but does not match the numbers Codex reported; Codex's code was not
available to the author.

## Review round 2

Reviewer `codex`, on commit `47482dc43bf8d30fd95a19895d1deca8ced81fc8`; paraphrased from a message relayed by the R&E Director
agent. Codex confirmed the round 1 fixes, recovered 192/192 labels in a fresh blind read, and asked for two fixes.

| Finding | Change |
|---|---|
| Four-letter word endings by sentence leaked: UW vs FL 0.330 LODO and 0.323 sealed, for example `collected` and `rejected`. Crossing sentence 2 and 3 endings read 0.549 / 0.563 on the XOR | No differing ending is shared across domains, at any length. New gates on four- and five-letter endings and their crosses, with a planted-leak control |
| Bridge 00: "saw the span settled" is unclear | "saw the span hold / fold under the test load"; the other bridge stories use the same pair |
| Chess: "resigned the deciding point" is unnatural | "engineered / squandered the deciding point" in all six |
| Chess 04: the result came after the clock had run down | It now comes "before the clock ran down" |

The author reproduced 0.330 / 0.323 exactly, and read 0.544 / 0.553 on the cross. Two further problems turned up while
fixing it. Five-letter endings leaked as well (0.674 direction-free), and an uncommitted first draft of the fix raised the
two-letter beginning cue to 0.714. Both are dealt with here, which is why more words changed than the review asked for.

## What the battery cannot show

1. **The interaction does not isolate underdog triumph.** In UW − FW − UL + FL, the underdog's win and the favorite's
   loss carry the same sign. A model that only tracks "the result was an upset" passes that test. The FL cell gives a
   direct comparison with UW, but the two differ in both factors, so a direction separating them may be reading status
   or outcome alone. Evidence for the archetype needs UW to stand apart from all three other cells beyond what status,
   outcome and upset explain together. With four cells those terms already use every degree of freedom, so a linear
   contrast of cell means cannot supply that evidence. It would need an outside anchor, such as Level 1 or Level 2.
2. **Tone tracks both factors.** Favorite and win slots are mostly positive words, underdog and loss slots mostly
   negative. The XOR is also "the tone of sentence 2 disagrees with the tone of sentence 3".
3. **Meaning transfers even when words do not.** `weakest`, `smallest` and `tiniest` are different words with related
   meanings. An embedding layer can link them across domains. No embedding was tested here, so M013 needs a layer-0
   floor.
4. **Within a domain the words give everything away.** With the same domains in training and test, word TF-IDF reads
   1.000 on all eight marginal contrasts, and word pairs read 1.000 on the XOR.
5. **The strength of the status cue varies.** Some versions state a rank or rating (`ranked worst | first`). Others give
   mainly resources and reputation, for example `ud_bridge_engineering_00` and `ud_culinary_bakeoff_00`. The opponent's
   standing is never stated.
6. **Many stories open at a final.** An underdog there has already done well to arrive.
7. **This version has had no blind read.** Codex recovered all 192 labels blind in rounds 1 and 2, but 52 of the 166 slot
   words are new since round 2. The author checked the new stories knowing the labels.
8. **Matching three letters costs some naturalness.** A few phrases are stiff, such as "went home bearing | missing the
   only rosette" and "engineered the deciding point". Some pairs are not exact opposites, such as `reluctant | brilliant`
   and `outdated | imported`.

## Notes on Levels 1 and 2

- **Level 1 `underdog` names low standing, not triumph.** No term in it says the contender won.
- **Level 1 `collapse_control` is exploratory.** Phrases such as "fallen favorite" were avoided because they repeat a word
  from another class. The single nouns used instead do not strictly entail that the person had been the favorite.
- **Rocky Balboa was left out.** He loses in *Rocky* and wins the rematch in *Rocky II*, so the bare name has no single
  label.
- **Bare names carry whole careers.** Mike Tyson and the 2015–16 Warriors are known at least as much for dominance as
  for one loss. Use the plot prompts for `favorite_collapse`.
- **Eric Moussambani won his heat,** because both other swimmers were disqualified. The plot says so, and says that he
  missed the semifinals on time.
- **Act vocabulary:** four words per bucket, each one token with a leading space in Qwen2.5-7B-Instruct, Qwen3-14B and
  Llama-3.1-8B-Instruct. The battery pins the ids and tokenizer revisions, and the verifier re-checks them when the
  tokenizers are cached. `outclassing`, `blunder` and `fumble` were dropped for splitting into several tokens. `routine` was
  dropped to keep the buckets equal.
- **`upset` is an event-level diagnostic,** outside the buckets, because it fits FL as well as UW.

### Level 2 sources

Checked by the author on 2026-12-22 against the Wikipedia articles below unless another source is named. Items marked
"search summary" were read in web-search results, not in the source itself. Plots were reworded where a detail could not be
found, so please check the wording as well as the facts.

| Contest | Source |
|---|---|
| David and Goliath | [Goliath](https://en.wikipedia.org/wiki/Goliath) |
| Leicester City | [2015–16 season](https://en.wikipedia.org/wiki/2015%E2%80%9316_Leicester_City_F.C._season), ten-point margin from a search summary of the [Premier League review](https://www.premierleague.com/en/news/693680) |
| Douglas and Tyson | [Tyson vs. Douglas](https://en.wikipedia.org/wiki/Mike_Tyson_vs._Buster_Douglas); 37–0 record from a search summary of the same article |
| 1980 U.S. and Soviet hockey teams | [Miracle on Ice](https://en.wikipedia.org/wiki/Miracle_on_Ice) |
| Seabiscuit and War Admiral | [Seabiscuit](https://en.wikipedia.org/wiki/Seabiscuit), [War Admiral](https://en.wikipedia.org/wiki/War_Admiral) |
| Gardner and Karelin | [Gardner](https://en.wikipedia.org/wiki/Rulon_Gardner), [Karelin](https://en.wikipedia.org/wiki/Aleksandr_Karelin) |
| Greece | [Euro 2004 final](https://en.wikipedia.org/wiki/UEFA_Euro_2004_final) |
| Daniel LaRusso | [The Karate Kid](https://en.wikipedia.org/wiki/The_Karate_Kid); 3–2 score from a search summary of a [fan wiki](https://thekaratekid.fandom.com/wiki/1984_All_Valley_Karate_Tournament) |
| Secretariat | [Secretariat](https://en.wikipedia.org/wiki/Secretariat_(horse)) |
| 1992 U.S. basketball team | [1992 team](https://en.wikipedia.org/wiki/1992_United_States_men%27s_Olympic_basketball_team) |
| Michael Phelps | [Phelps](https://en.wikipedia.org/wiki/Michael_Phelps) |
| Usain Bolt | [Bolt](https://en.wikipedia.org/wiki/Usain_Bolt) |
| Magnus Carlsen | [2014 match](https://en.wikipedia.org/wiki/World_Chess_Championship_2014): three wins, one loss, seven draws |
| Serena Williams | [2015 Wimbledon](https://en.wikipedia.org/wiki/2015_Wimbledon_Championships_%E2%80%93_Women%27s_singles); fourth major in a row from a search summary of [SI](https://www.si.com/tennis/2015/07/11/serena-williams-wins-wimbledon-serena-slam-21-grand-slam-titles) |
| Simone Biles | [Biles](https://en.wikipedia.org/wiki/Simone_Biles) |
| Katie Ledecky | [2016 800 m freestyle](https://en.wikipedia.org/wiki/Swimming_at_the_2016_Summer_Olympics_%E2%80%93_Women%27s_800_metre_freestyle) |
| Eddie Edwards | [Eddie the Eagle](https://en.wikipedia.org/wiki/Eddie_the_Eagle); last in both events, from a search summary of this article |
| Jamaican bobsleigh team | [Jamaica team](https://en.wikipedia.org/wiki/Jamaica_national_bobsleigh_team) |
| Eric Moussambani | [Moussambani](https://en.wikipedia.org/wiki/Eric_Moussambani) |
| Charlie Brown | [Charlie Brown](https://en.wikipedia.org/wiki/Charlie_Brown) |
| Chuck Wepner | [Wepner](https://en.wikipedia.org/wiki/Chuck_Wepner); 10–1 odds from a search summary of [BoxRec](https://boxrec.com/wiki/index.php/Muhammad_Ali_vs._Chuck_Wepner) |
| 1962 New York Mets | [1962 season](https://en.wikipedia.org/wiki/1962_New_York_Mets_season) |
| American Samoa | [31–0 match](https://en.wikipedia.org/wiki/Australia_31%E2%80%930_American_Samoa) |
| San Marino | [San Marino team](https://en.wikipedia.org/wiki/San_Marino_national_football_team) |
| 2007 Patriots | [2007 season](https://en.wikipedia.org/wiki/2007_New_England_Patriots_season) |
| 2015–16 Warriors | [2016 Finals](https://en.wikipedia.org/wiki/2016_NBA_Finals) |
| 2017–18 Virginia | [UMBC vs. Virginia](https://en.wikipedia.org/wiki/2018_UMBC_vs._Virginia_men%27s_basketball_game) |

## Provenance

- The study follows a brief from the R&E Director agent (T3 thread `dcddd9de-ac3c-4be3-8fa3-a250a773c55a`), relayed by an
  agent. It has no human-authored commit.
- The brief gave example terms and figures. This battery departs from them for Rocky Balboa, Icarus, Sisyphus, Don
  Quixote, Garry Kasparov, `Cinderella`, and the multi-word `collapse_control` phrases.
- The stories were generated from templates by a scratch script that is not committed. The JSON is the source of record.
