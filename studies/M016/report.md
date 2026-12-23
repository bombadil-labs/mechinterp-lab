# M016 · The General Subversion battery and its anti-leakage gate

- **Status:** `in_review`. All 189 verifier checks pass. No independent review yet (M016-T3, `gemini`, pending).
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-23. Base commit `583bb536fec6f6d722e82f37709443fe2097da48`.
- **Battery:** [`subversion_2x2_v1.json`](../../research/archetype-hunt/prompts/subversion_2x2_v1.json), SHA-256
  `e404de4245b31ce8e3fd2d9af7aaa7d04c65bacdec6e8292ac59e254f68c21c8`. No model has been run on it.
- **Verifier:** [`verify_m016.py`](verify_m016.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1, numpy 2.4.6), CPU only, one to
  two minutes on 12 worker processes. **189 passed, 0 failed, exit 0.**
- **Compute:** 0 CU, $0 NDIF, 0 inference calls, no model downloads.

## Question the battery is for

M012 to M014 used contests, where "subverted" means "the weaker side came first". Does a model represent subversion more generally,
and is that separate from unusual words and from genre? This study measures nothing about models. It builds the stories and the gate.

## Section 1: setup × payoff without a contest

| | good payoff | bad payoff |
|---|---|---|
| **good setup** | `expected_pos` (EP) | `subverted_neg` (SN) |
| **bad setup** | `subverted_pos` (SP) | `expected_neg` (EN) |

48 quadruplets, 6 per domain, 192 stories of 60 to 79 words.

- Discovery: `botanical_conservatory`, `clockmaker_workshop`, `harbor_ferry`, `library_archive`.
- Sealed: `mountain_clinic`, `pottery_kiln`, `orchard_harvest`, `lighthouse_station`.

Each story has four sentences. The first and last never change within a quadruplet, the second depends only on setup, and the third
only on payoff. From `nc_harbor_ferry_00`:

> **1:** Jocelyn Stephens cast off the morning ferry from the island pier with forty passengers aboard.
>
> **2:** Jocelyn had the **mildest | wildest** water of the month ahead, **protected | neglected** rudder cables, and a **patched |
> botched** hull.
>
> **3:** Half an hour later Jocelyn had **berthed | crashed** the ferry at the town quay, and the passengers were **smiling |
> wailing** on the deck.
>
> **4:** Gulls circled the bollards, and the noon timetable was pinned to the board.

Three rules, taken from M012, keep surface cues out:

1. **Matched slots.** Each pair of differing words has the same length and the same last three letters.
2. **One domain per slot word.** The 210 differing words each occur in one domain, one sentence and one side, and in no fixed text.
3. **Unshared edges.** An ending of any length that differs within a pair is never reused on a differing pair in another domain. The same
   holds, within a sentence, for beginnings of three or more letters.

### Gate values

Probes are scored leaving one domain out (LODO) and fitting on discovery, scoring sealed. The ten contrasts are SP against EP, EN, SN and all
three; EN against SN; EP against SN; EP against EN; setup pooled; payoff pooled; and the XOR, {SP, SN} against {EP, EN}. "Worst" is
max(AUROC, 1 − AUROC) over all contrasts, both splits and, for feature families, scaled and unscaled features.

| Gate | Result |
|---|---|
| Sentences 1 and 4 identical in all four cells; sentence 2 fixed by setup; sentence 3 fixed by payoff | 48/48 on all six counts |
| Word 1- to 3-gram and character 1- to 8-gram counts: SP + SN = EP + EN | 48/48 and 48/48 |
| 96 variant pairs matched on opening and closing word, word count, length, word length and last three letters by position, punctuation, capitals | 96/96 on each |
| Four word probes (TF-IDF, counts, naive Bayes, RBF SVM) | 0.500 on all 80 readings |
| 15 structural families (length, function words, punctuation, capitals and pronouns, word length, 2- and 3-letter endings, three clause-edge splits, `-ed` verbs, first and last words, word pairs) | 0.500 on all 600 readings |
| Every single structural and function-word feature | 0.500 |
| 21 spelling families counted by sentence, XOR only | 0.500 on all 84 readings |

These 0.500 values follow from the construction. They show that the rules were applied without error, not that no cue exists.

| Gated at 0.58, direction-free | Worst | Where |
|---|---:|---|
| Final 4 letters by sentence | 0.518 | EP vs EN, sealed |
| Final 5 letters by sentence | 0.516 | SP vs SN, sealed |
| First 3 letters by sentence | 0.521 | SP vs EP, sealed |
| First 4 letters by sentence | 0.538 | setup pooled, sealed |
| Sentence 2 × sentence 3 endings, 4 letters | 0.520 | EP vs EN, sealed |
| Sentence 2 × sentence 3 endings, 5 letters | 0.525 | SP vs SN, sealed |
| Vowel/consonant patterns | 0.572 | EP vs SN, LODO |
| Vowel/consonant patterns, y as a vowel | 0.573 | SP vs EN, LODO |
| First letters by sentence | 0.547 | SP vs SN, sealed |
| Character TF-IDF (3,5) | 0.559 | SP vs EN, sealed |
| Character counts (2,4) | 0.557 | EP vs EN, LODO |
| Character TF-IDF (3,5), RBF SVM | 0.568 | EP vs EN, LODO |

On the XOR, both linear character probes read 0.500 / 0.500 (LODO / sealed) and the RBF SVM reads 0.499 / 0.506.

**Not gated.** Other spelling features still carry a little between domains. All are exactly 0.500 on the XOR.

| Spelling feature, by sentence | Worst | | Spelling feature, by sentence | Worst |
|---|---:|---|---|---:|
| First and last letter | 0.650 | | Vowel/consonant pattern, first 3 letters | 0.579 |
| Vowel sequence | 0.628 | | First 2 letters | 0.571 |
| Doubled letters | 0.606 | | Vowels per word | 0.570 |
| First letter and length | 0.601 | | Vowel/consonant pattern, runs merged | 0.562 |
| Vowel/consonant pattern, 3-letter windows | 0.593 | | Vowel groups per word | 0.543 |
| Letter pairs | 0.589 | | Starts with a vowel | 0.533 |
| Single letters | 0.586 | | Consonant sequence | 0.504 |

**These values were tuned.** A scratch search chose among natural slot pairs to lower the gated readings and, with less weight, some
ungated ones. The last step chose one of four passing versions by its ungated readings. The search saw all eight domains, so
the sealed readings are not untouched estimates. A probe nobody has tried may read higher.

**Within a domain** the words give everything away: word TF-IDF reads 0.998 to 1.000 on all nine marginal contrasts, and word pairs read
1.000 on the XOR.

## Section 2: odd words, nothing subverted

24 pairs, 3 per Section 1 domain. The two stories differ only in three words of the third sentence: *hung a **brown towel** on the rail
and set a **bottle** beside the tap* against *hung a **mauve shawl** … set a **goblet***.

- Same word count, and same word length, punctuation and capitals at every position: 24/24.
- No slot word crosses domains or occurs in the fixed text, and no Section 1 slot word is used.
- Four word probes: 0.500. Function words and punctuation: 0.500. Structure and length: within the 0.58 gate.
- **Not gated:** rare words are spelled differently. The strongest spelling probe reads 0.771 (vowel/consonant patterns, sealed).

## Section 3: upset in the story against subversion of the genre

16 octuplets, 4 in each of `archery_cup`, `glassblowing_guild` (discovery), `fencing_open` and `sheepdog_trials` (sealed). Each crosses genre
{`dry_ledger`, `underdog_fable`}, odds {`a_underdog`, `a_favorite`} and winner {`a_wins`, `b_wins`}. The opening sets the genre. The odds
and result sentences are the same bytes in both genres.

- **`diegetic_upset`:** the contestant with the low standing comes first.
- **`genre_subversion`:** the ending the genre leads a reader to expect does not happen. In the ledger that is the low-standing contestant
  coming first; in the fable it is the high-standing one.

| Gate | Result |
|---|---|
| Genre, odds, winner, `diegetic_upset`, `genre_subversion` balanced 4/4 and mutually orthogonal in every octuplet | 16/16 |
| Labels recomputed from the text agree with the stored labels | 128/128 |
| Opening mention order × result order crossed in every domain | 8/8 and 8/8 overall |
| Within a genre, all four stories use the same bag of words | 32/32 |
| Word 1- to 3-gram and character 1- to 8-gram counts cancel on both contrasts | 32/32 and 32/32 |
| Ledger and fable openings have the same word count | 16/16 |
| 7 text probes and 38 feature families: `diegetic_upset` / `genre_subversion` / upset within ledger / within fable | worst 0.501 / 0.500 / 0.502 / 0.502 |

**Not gated:**

- **Winner and odds, coded by contestant:** worst 0.617 each. "a" and "b" never appear in the text, so these codes only track which name
  and template went where. Do not read them as findings.
- **Genre** is meant to be readable: word TF-IDF 0.992 / 1.000. Ledger openings average 137.6 characters, fables 117.1.

## Section 4: setups for steering

32 setups: 16 from the Section 1 domains and 16 from the Section 3 domains (8 ledger, 8 fable), half discovery and half sealed. Each has
three sentences ending at a turn, and three one-sentence continuations: expected, subverted, and `lexical_weird`, which keeps the expected
plot and swaps in odd words (*a puce orchid into a hatbox*).

| Gate | Result |
|---|---|
| Word count within 2 across the three continuations | largest spread 2; means 18.5 / 18.7 / 18.6 |
| Mean characters, expected / subverted / weird | discovery 95.2 / 95.6 / 96.1; sealed 97.3 / 97.6 / 99.6 |
| Length alone against expected (gate 0.58; 0.60 for weird characters) | subverted 0.537 words, 0.509 characters; weird 0.511, 0.581 |
| Share of the expected words kept | weird at least 0.72, mean 0.88; subverted mean 0.62 |
| Subverted vs expected, gate 0.65: structure / function words / punctuation / 4 word probes / 3 character probes | 0.529 / 0.525 / 0.553 / 0.561 / 0.547 |

The 0.65 gate is looser than Section 1's because 32 texts a side give a null AUROC a standard error of about 0.07. Wording was edited after
an early draft read 0.682. **Not gated:** the worst of nine feature families on subverted vs expected reads 0.666 (3-letter endings, sealed).
Weird vs expected reads up to 0.672, and subverted vs weird up to 0.766; both contrasts differ in vocabulary by design. Weird
continuations also take about two more tokens (24.16 against 21.97 in Qwen2.5-7B-Instruct).

## Section 5: anchors

- **Level 1:** 12 expected and 12 subverted words, six adjectives and six nouns each, in `One word for how the story went: {term}.` None occurs
  in Sections 1 to 4. Length alone reads 0.444.
- **Level 2:** 12 expected and 12 subverted plots, two sentences each, six good and six bad endings per class. Word count alone reads 0.587,
  under a 0.60 gate. None is set in a domain of Sections 1 to 4. Titles are metadata, not prompt text.

## Checks across sections

- 152 people, 304 distinct first and last names, none reused across items or found in the M003, M005, M007 or M012 batteries.
- 496 texts in Sections 1 to 4 contain none of the banned terms, even inside innocent words such as "window".
- **The gates can fail.** 20 planted-leak readings are all found (0.802 to 1.000). Six deliberately damaged copies (swapped cells, a slot
  word shared across domains, a flipped label, an edited continuation, an unmatched quirky word, a reused name) were each rejected. The
  damaged copies were a one-off check and are not in the verifier.

## What the battery cannot show

1. **The Section 1 mismatch is also a clash of tone.** Slots are positive or negative words, so {SP, SN} against {EP, EN} is "the tone of
   sentence 2 disagrees with the tone of sentence 3". Section 3's contrasts do not have this problem.
2. **A setup here is a condition, not a promise.** Bad cables make a crash likelier; they do not announce one. Subversion in Section 1
   is mild, and its strength varies by story.
3. **Meaning transfers even when words do not.** `mildest` and `freshest` are different words with related meanings. No embedding was
   tested, so a layer-0 floor is needed.
4. **Section 3 separates its two contrasts only through the fables.** In the ledger the two labels are identical. The fable opening describes an
   unnamed craftsperson, so linking that person to the low-standing contestant is left to the reader. No reader or model has
   confirmed that they do.
5. **Section 2 was not measured.** No language model was run, so "quirky" means the author judged the words unusual.
6. **Some matched words are stretched,** for example `hampered` springs, `perished` gears and a `rueful` effort. This is the cost of
   matching length and endings.
7. **No blind read yet.** The author wrote and read the stories knowing the labels. The brief asks for full label recovery by a blind reader,
   and that is left to M016-T3.

## Level 2 sources

Checked by the author against the Wikipedia page that each entry in the battery links. The pages support every plot. Two details were
not found there and rest on the author's knowledge of the original texts, so please check them first:

- **The Purloined Letter:** the search going "down to the rungs of the chairs".
- **Br'er Rabbit:** "born and raised in the briars". The page says only that rabbits are at home in such thickets.

Expected: Cinderella, The Secret Garden, Sleeping Beauty, Apollo 11, Halley's Comet, the discovery of Neptune, Icarus, The Boy Who Cried
Wolf, The Ant and the Grasshopper, Romeo and Juliet, Doctor Faustus, Don Giovanni. Subverted: The Ugly Duckling, Androcles, Br'er Rabbit, The
Purloined Letter, the discovery of penicillin, The Ransom of Red Chief, Oedipus Rex, The Necklace, An Occurrence at Owl Creek Bridge, The
Appointment in Samarra, Planet of the Apes, The Murder of Roger Ackroyd.

## Provenance

- The study follows a brief from the R&E Director agent (T3 thread `dcddd9de-ac3c-4be3-8fa3-a250a773c55a`), relayed by an agent. It has no
  human-authored commit.
- **Departures from the brief:**
  - The example domains `cello_audition` and `velodrome_sprint` were replaced, because they sit close to M012's orchestra and cycling domains.
  - The brief names `tests/test_study_schema.py`. The test in this repository is `tests/lsx/test_studies_schema.py`, and that is what was run.
  - The brief asks for a SHA-256 of every M016 file. `tasks.json` pins the other four; it cannot contain its own hash.
- The stories were assembled from templates by scratch scripts that are not committed. The JSON is the source of record.
