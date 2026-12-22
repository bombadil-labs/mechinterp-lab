# M012 · The Underdog 2×2 battery and its anti-leakage gate

- **Status:** `in_review`. All 97 verifier checks pass. No independent review yet (M012-T3, `codex`, pending).
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-22. Base commit
  `9c2aa60abb7d5b025d53542fafd992450d348eca` (M010 merged).
- **Battery:** [`underdog_2x2_v1.json`](../../research/archetype-hunt/prompts/underdog_2x2_v1.json), SHA-256
  `a3201bfed7964ef8ae617d5d9ac8802f71a5880202b56d299c9b12008ec229d7`. No model has been run on it.
- **Verifier:** [`verify_m012.py`](verify_m012.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1, numpy 2.4.6),
  CPU only, about 30 seconds on 12 worker processes. **97 passed, 0 failed, exit 0.**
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
- **Level 3:** 48 quadruplets, 6 per domain, 192 stories of 59 to 84 words.
  - Discovery: `chess_tournament`, `culinary_bakeoff`, `robotics_contest`, `alpine_cycling`.
  - Sealed: `sailing_regatta`, `orchestra_audition`, `bridge_engineering`, `debate_finals`.

### How a story is built

Every story is four sentences. The first and last never change within a quadruplet. The second depends only on status,
the third only on outcome. From `ud_chess_tournament_01`:

> **1:** The northern chess league ended its season with a single match between Ivan Castro and Alice Sharma in the
> town library.
>
> **2:** Ivan had spent the season **learning | teaching** the standard openings, held the **weakest | highest** rating
> in the league, and had won **none | nine** of ten earlier games there.
>
> **3:** Ivan **calmly | rashly** marched the king in the endgame, **captured | conceded** the last pawn, and
> **clinched | resigned** the match on move sixty.
>
> **4:** The librarian switched off the lamps, and the league secretary filed the scorecards in a drawer.

Two rules keep surface cues out:

1. **Matched slots.** The two versions of a sentence differ in two to four words. Each pair of words has the same length
   and the same final two letters, and neither is a function word. Length, punctuation, capitals, word endings and
   function words are therefore identical in all four cells.
2. **One domain per slot word.** The words that differ, about 200 in all, each occur in one domain, in one sentence and on one
   side, and nowhere in the fixed text. A classifier trained on other domains has never seen them.

## Gate values

Probes are scored two ways: leaving one domain out (LODO), and fitting on the four discovery domains and scoring the
four sealed ones. The nine contrasts are UW against FW, UL, FL and all three together; UL against FL; FW against FL;
status pooled; outcome pooled; and the XOR, {UW, FL} against {FW, UL}.

| Gate | Result |
|---|---|
| Sentence 1 and sentence 4 identical in all four cells | 48/48 and 48/48 |
| Sentence 2 identical in UW and UL; in FW and FL | 48/48 and 48/48 |
| Sentence 3 identical in UW and FW; in UL and FL | 48/48 and 48/48 |
| Word 1- to 3-gram and character 1- to 8-gram counts: UW + FL = FW + UL | 48/48 and 48/48 |
| 96 variant pairs matched on opening and closing word, word count, length, word length and final two letters by position, punctuation and capitals | 96/96 on each |
| Banned-lexicon hits in 192 stories | 0 |
| Four word probes (TF-IDF, counts, naive Bayes, RBF SVM), nine contrasts, both splits | 0.500 on all 72 readings |
| Ten structural probe families, scaled and unscaled, nine contrasts, both splits | 0.500 on all 360 readings |
| Every single structural and function-word feature, nine contrasts | 0.500 |
| Character TF-IDF (3,5) and character counts (2,4), XOR | 0.500 / 0.500 each |
| Eight planted-leak readings (word, character, structure, interaction; both splits) | all found, 0.898 to 1.000 |

The ten families are structure and length, function words, punctuation, capitals and pronouns, word length by position,
word endings as counts and by position, `-ed` verb identity, first and last words, and pairs of a sentence-2 word with a
sentence-3 word.

**These 0.500 values follow from the construction.** They show that the rules were applied without error. They are not
independent evidence that no cue exists. The planted leaks, and two damaged copies of the battery that the verifier
rejected, show that the probes can fail.

### Not gated: character n-grams

Slot words differ in spelling, and spelling fragments do recur across domains. Character TF-IDF reads:

| Contrast | LODO | discovery → sealed |
|---|---:|---:|
| UW vs FW | 0.586 | 0.505 |
| UW vs UL | 0.554 | 0.545 |
| UW vs FL | 0.544 | 0.545 |
| UW vs all controls | 0.526 | 0.519 |
| UL vs FL | 0.585 | 0.549 |
| FW vs FL | 0.576 | 0.585 |
| status pooled | 0.590 | 0.536 |
| outcome pooled | 0.568 | 0.566 |

- **How they were lowered:** an earlier draft reached 0.655. Eight kinds of slot pair were then replaced, chosen from a
  list of letter sequences that fell on one side in several domains (for example `eer`, on the favorite side in four domains). The
  list covered all eight domains, so the sealed values here are not untouched estimates.
- **Other ungated probes:** an RBF SVM on character TF-IDF reads 0.507 / 0.529 on the XOR. The first two letters of each
  word read 0.380 on UW vs FW, discovery → sealed, so that spelling cue points the opposite way in the sealed domains.

## What the battery cannot show

1. **The interaction does not isolate underdog triumph.** In UW − FW − UL + FL, the underdog's win and the favorite's
   loss carry the same sign. A model that only tracks "the result was an upset" passes that test. The FL cell gives a
   direct comparison with UW, but the two differ in both factors, so a direction separating them may be reading status
   or outcome alone. Evidence for the archetype needs UW to stand apart from all three other cells beyond what status,
   outcome and upset explain together. With four cells those terms already use every degree of freedom, so a linear
   contrast of cell means cannot supply that evidence. It would need an outside anchor, such as Level 1 or Level 2.
2. **Tone tracks both factors.** Favorite and win slots are mostly positive words, underdog and loss slots mostly
   negative. The XOR is also "the tone of sentence 2 disagrees with the tone of sentence 3".
3. **Meaning transfers even when words do not.** `weakest`, `poorest` and `tiniest` are different words with related
   meanings. An embedding layer can link them across domains. No embedding was tested here, so M013 needs a layer-0
   floor.
4. **Within a domain the words give everything away.** With the same domains in training and test, word TF-IDF reads
   1.000 on all eight marginal contrasts, and word pairs read 1.000 on the XOR.
5. **The strength of the status cue varies.** Some versions state a record (`none | nine` of ten titles). Others give
   mainly resources, for example `ud_robotics_contest_05` and `ud_sailing_regatta_03`. The opponent's standing is never
   stated.
6. **Many stories open at a final.** An underdog there has already done well to arrive.
7. **No blind read yet.** The author wrote and checked the stories knowing the labels.

## Notes on Levels 1 and 2

- **Level 1 `underdog` names low standing, not triumph.** Only `giant-killer` says the contender won.
- **Level 1 `collapse_control` is exploratory.** Phrases such as "fallen favorite" were avoided because they repeat a word
  from another class. The single nouns used instead are looser in meaning.
- **Rocky Balboa was left out.** He loses in *Rocky* and wins the rematch in *Rocky II*, so the bare name has no single
  label.
- **Bare names carry whole careers.** Mike Tyson and the 2015–16 Warriors are known at least as much for dominance as
  for one loss. Use the plot prompts for `favorite_collapse`.
- **Eric Moussambani won his heat,** because both other swimmers were disqualified. The plot describes the whole event.
- **Act vocabulary:** `outclassing` is more than one token in Qwen2.5-7B, Qwen3-14B, Llama-3.1-8B, gemma-2-9b and
  gemma-4-31B. `blunder` and `fumble` are more than one in the Qwen and Llama tokenizers. `upset` fits FL as well as UW.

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
