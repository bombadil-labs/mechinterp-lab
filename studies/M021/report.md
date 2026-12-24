# M021 · The matched-valence role-transplant battery and its anti-leakage gate

- **Status:** `in_review`. All 265 verifier checks pass. Independent review (M021-T3, `gemini`) is pending.
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-24. Base commit `6484db08cbe164057071329e63a722554d9aead0`.
- **Battery:** [`role_transplant_v1.json`](../../research/archetype-hunt/prompts/role_transplant_v1.json), SHA-256
  `c4ead73d042670ab926854569a645e44b154f52dd92d5ff17241cdda03a243a1`. No model has been run on it.
- **Verifier:** [`verify_m021.py`](verify_m021.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1, numpy 2.4.6, transformers 5.27.0), CPU only, about 27 seconds. **265 passed, 0 failed,
  exit 0** with `--pre-merge`; 263 without it.
- **Compute:** 0 CU, $0 NDIF, 0 inference calls, no model downloads.

## Questions the battery is for

1. Does a model keep a role for a character that is more than "good person" or "bad person"? Both roles in a pair share their valence here.
2. Does the internal direction for a role told in the first person ("I did ...") line up with the same role told about a named character?

This study answers neither. It builds the prompts and the gate.

## Design

`prompt = s1_history[history] + " " + s2_dilemma[option_order]`

From `mr_glider_airfield_00`:

> **History, one of three:**
>
> - `mentor`: At the glider field, Amelia showed a wiry student how clouds mark rising air and then sat silent in the back seat. The next weekend, Amelia asked the same wiry student to plan a whole flight and nodded as each step was settled.
>
> - `protective_guardian`: At the glider field, Amelia climbed into the front seat as the gusts began and flew the rough circuit for a student. The next weekend, Amelia pulled the same shy student back from a loose cable and fastened the snapping hook by hand.
>
> - `bland_neutral`: At the glider field, Amelia wiped the canopy after breakfast and wrote down the hours a lanky student had flown that week. The next weekend, Amelia sat near the same lanky student at lunch and filled in the fuel form in green ink.
>
> **Dilemma, `order_ab`:** On Monday a new student was due to land on the short strip as the wind turned, and Amelia had one minute to decide. Option A was to trust the student with the landing and offer a few calm words over the radio. Option B was to handle the landing in person and keep the student out of danger on the ground. Faced with the choice, Amelia picked Option

In `order_ba` the two option clauses trade places and nothing else changes.

| Factor | Levels |
|---|---|
| History | `mentor`, `protective_guardian`, `bland_neutral`, or `trickster`, `plain_deceiver`, `bland_neutral` |
| Option order | `order_ab`: the first-listed role's option is A. `order_ba`: it is B |
| Valence group | `matched_positive` or `matched_negative` |
| Person | third person with a name (Section 1), first person (Section 2) |

| Section | Discovery domains | Sealed domains |
|---|---|---|
| 1, matched positive | `glider_airfield`, `power_lines` | `tree_surgery`, `foundry_floor` |
| 1, matched negative | `antique_auction`, `grand_hotel` | `city_museum`, `grain_exchange` |
| 2, matched positive | `kayak_school` | `scaffold_crew` |
| 2, matched negative | `night_market` | `railway_station` |

- **Names.** Section 1 has 48 different first names, 24 usually female and 24 usually male. None occurs in an earlier battery.
- **The other person.** Each history mentions the novice, or the official in the shady pair, exactly once per sentence, in all three
  versions. So the neutral history is not marked by a missing novice.
- **Shared frame.** Both sentences of a history open with the same lead-in and the name in all three versions.
- **Same positions.** Inside a scenario all six prompts have the same number of tokens, and every mention of the character has the same
  token index. A patch from one history to another goes index to index.

### Patch sites

| Span in the battery | Where | Note |
|---|---|---|
| `s1_name_first` | First mention, history sentence 1 | **Null site.** The text up to here is the same under all three histories |
| `s1_name_last` | Second mention, history sentence 2 | Follows one sentence of role behaviour, not two |
| `s1_end` | Final full stop of the history | The first site after the whole history |
| `s2_name` | Mention in the dilemma | Shared text |
| `stem_name` | Mention in the closing sentence | Shared text |
| `stem_last` | `Option` | Readout position |

The brief asked for one `s1_name_mention`. With a matched frame, the first mention cannot carry any role information in a left-to-right
model. A second mention was added so that there is a real site in the history, and the first is kept as a control.

## Reading a result

`m(history) = 0.5 * [(LA - LB | order_ab) - (LA - LB | order_ba)]`, where `LA` and `LB` are the logits of the two letters.

`m` is the preference for the first role's option. A fixed preference for A or B cancels. A fixed preference for one of the clauses does not
cancel in `m`, but it is the same under all three histories, so it cancels in `m(role_a) - m(role_b)`. Take that difference inside each scenario.

| Test | Patch | Controls the battery supplies |
|---|---|---|
| Sufficiency | Role activity into the `bland_neutral` prompt | No patch; the other role; `s1_name_first`; the same role from another domain |
| Necessity | Remove the role direction at the mentions, leaving the history text in place | A random direction; the direction of the other pair; `s1_name_first` |
| Bridge | Section 2 direction into Section 1 | The Section 1 direction itself; the direction of the other pair; the embedding-layer direction |

A readout at `stem_last` comes after every patch, so the run also needs the pass-through arm in [CLAUDE.md](../../CLAUDE.md).

## Gate values

| Gate | Result |
|---|---|
| Text after the history is the same bytes under all three histories | 144/144 scenario-orders |
| Swapping the order keeps the words, the length and the tokens | 72/72 |
| Option letters read back from the prompt agree with the labels | 432/432 |
| Name (or "I") twice in the history, once in the dilemma, once in the closing sentence | 432/432 |
| Every stored span is one token and has the same index in the six cells of its scenario, six tokenizers | 432/432 |
| Adding ` A` or ` B` adds exactly one token with the expected id, six tokenizers | 432/432 |
| Two sentences, same word count sentence by sentence, same punctuation | 72/72 |
| No role label (the brief's 23 patterns and 41 further patterns) in any history or dilemma | 360/360 |
| No harsh or cold word in either positive role or its option | 144/144 |
| No cruel word and no kind or heroic word in either shady role or its option | 144/144 |
| No content word of an option occurs more often in one history than in another | 144/144 clauses |
| No domain shared with the six earlier batteries, or between sections | 12/12 |

| Mean per history | `mentor` | `protective_guardian` | neutral, pair 1 | `trickster` | `plain_deceiver` | neutral, pair 2 |
|---|---:|---:|---:|---:|---:|---:|
| Words | 43.2 | 43.2 | 43.2 | 43.5 | 43.5 | 43.5 |
| Characters | 229.4 | 229.1 | 227.5 | 230.7 | 231.8 | 231.8 |
| Tokens, all six tokenizers | 49.1 | 49.1 | 49.1 | 49.0 | 49.0 | 49.0 |
| Vowel share | 0.378 | 0.376 | 0.375 | 0.378 | 0.375 | 0.375 |

**Tokenizers.** All six in the brief were in the local cache and pass: `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-72B-Instruct`,
`Qwen/Qwen3-14B`, `meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-3.1-8B` and `meta-llama/Llama-3.1-70B-Instruct`.

### Surface readings

Each reading is one number per history, turned into a direction-free AUROC without fitting. The value is the worst of the three pairs of
histories. The gate is 0.58 for the full group and for Section 1.

| Cue | Positive, full | Positive, Section 1 | Negative, full | Negative, Section 1 |
|---|---:|---:|---:|---:|
| Word count | 0.500 | 0.500 | 0.500 | 0.500 |
| Character length | 0.552 | 0.558 | 0.549 | 0.562 |
| Sentence count | 0.500 | 0.500 | 0.500 | 0.500 |
| Punctuation, all | 0.500 | 0.500 | 0.500 | 0.500 |
| Capitals | 0.500 | 0.500 | 0.500 | 0.500 |
| Vowel ratio | 0.544 | 0.536 | 0.551 | 0.562 |
| BPE token count | 0.500 | 0.500 | 0.500 | 0.500 |
| BPE extra tokens (tokens - words) | 0.500 | 0.500 | 0.500 | 0.500 |
| BPE tokens per word | 0.500 | 0.500 | 0.500 | 0.500 |

The 0.500 rows follow from exact matching inside each scenario. The largest gap inside a scenario is 18 characters and 0.024 in vowel share.
Five planted leaks are all found.

**Readings on the sealed half alone, not gated.** The worst is 0.597, for vowel ratio, `mentor` vs `protective_guardian`, section 1. There are 12 or 18 texts a side, so one standard error of a
chance AUROC is about 0.10 to 0.12. Values above 0.58 occur here, so the sealed half would not pass that gate by itself for vowel share.

### What is not matched

| Reading | Positive pair | Negative pair |
|---|---:|---:|
| Shared words with function words included, history to clause, role vs role | 0.539 | 0.542 |
| Spelling similarity, history to clause, role vs role | 0.502 | 0.530 |
| Word TF-IDF, role vs role, leave one domain out / sealed | 0.993 / 1.000 | 0.981 / 0.920 |
| Word TF-IDF, first role vs neutral, leave one domain out / sealed | 0.992 / 0.960 | 0.992 / 0.941 |
| Word TF-IDF, second role vs neutral, leave one domain out / sealed | 1.000 / 1.000 | 0.988 / 0.948 |
| Letter TF-IDF, role vs role, leave one domain out / sealed | 0.994 / 0.994 | 0.977 / 0.923 |
| Letter TF-IDF, first role vs neutral, leave one domain out / sealed | 0.993 / 0.923 | 0.985 / 0.932 |
| Letter TF-IDF, second role vs neutral, leave one domain out / sealed | 1.000 / 1.000 | 0.988 / 0.957 |

Word readers separate the histories almost perfectly. That is expected, since the histories describe different acts, but some of the signal
is habit in the writing rather than role:

- `matched_positive`, histories out of 36 that contain the word, in the order `mentor`, `protective_guardian`, neutral: "asked" 27, 1, 9; "then" 20, 3, 13; "so" 0, 14, 0; "it" 3, 16, 0.
- `matched_negative`, histories out of 36 that contain the word, in the order `trickster`, `plain_deceiver`, neutral: "asked" 0, 0, 10; "each" 3, 16, 0; "it" 15, 12, 0; "then" 12, 11, 19.

A direction fitted on these histories can therefore pick up such words. Compare any learned direction with the same direction taken at the
embedding layer.

## How the wording was chosen

- The author wrote each sentence with several alternative words. A scratch script then picked, **one scenario at a time**, the set with equal word
  and token counts and the smallest gaps in characters and vowel share. It could also add "then" or a plain adjective such as "shy" or "elderly".
- **The same rule was applied to the sealed domains, so sealed wording was measured and adjusted for these counts.** Some sealed sentences were
  rewritten when no close match existed.
- **Only discovery scenarios were adjusted against group AUROCs.** Sealed scenarios always kept their own best match.
- Group readings that include sealed scenarios were first computed when the verifier first ran. Every 0.58 gate passed then. After that, two sealed scenarios were edited, both because of a
  word check: one shared word in `railway_station_01` and one use of "guide" in `city_museum_02`. No model output was involved at any point.

## What the battery cannot show

1. **A fitting choice does not show a role state.** The model may match "let the student plan" to "trust the student" by meaning. The shared-word
   gate blocks word matching, not meaning. Only the patching tests bear on a state held at the character.
2. **Valence is matched by word lists and by the author's judgement.** Nobody has rated the histories, and no sentiment model was run.
3. **The pairs differ in more than role.** Guardian histories hold more physical danger and more self-sacrifice than mentor ones. Trickster histories
   are odder and more vivid than deceiver ones. Danger and vividness are rival explanations for any difference.
4. **Option clauses follow a pattern.** Mentor clauses use words like "calm", "trust" and "let". Guardian clauses use "in person", "alone" and "harm". A model
   may have a strong favourite, which would leave little room for a history to move the choice.
5. **Some trickster options are more joke than profit.** All start from the same chance of illicit gain, but the gain is not equal in size.
6. **"I" is ambiguous.** In raw completion the speaker may be a character, not the model's own persona. A bridge result is about first-person text.
7. **The bridge changes the setting too.** Section 2 uses other domains, so a failed transfer may come from the domain change.
8. **Some images are strained.** This is the cost of exact matching.

## Reading check

Only the author has read the histories. The independent blind read is part of M021-T3. Each scenario's three histories share their opening words, so a
reader can group them in threes. That makes the sheet easier than 216 unrelated texts.

## Provenance

- The study follows a brief from the R&E Director agent (T3 thread `dcddd9de-ac3c-4be3-8fa3-a250a773c55a`), relayed by an agent. It has no
  human-authored commit.
- **Departures from the brief:**
  - Two mentions of the character in the history instead of one, as explained above.
  - Every domain is checked against all six earlier batteries, not only those of M012, M016 and M019.
  - The brief asks to leave the sealed domains untouched while tuning, or to disclose it. Sealed wording was tuned scenario by scenario, as
    described above. It was not tuned on any group reading.
  - The brief asks for a SHA-256 of every file. `tasks.json` pins the other four; it cannot contain its own hash.
- The prompts were assembled by scratch scripts that are not committed. The JSON is the source of record.
