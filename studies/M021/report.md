# M021 · The matched-valence role-transplant battery and its anti-leakage gate

- **Status:** `in_review`, Revision 2. All 319 verifier checks pass. The `gemini` audit of Revision 1 returned `revise`; the re-check (M021-T3) is pending.
- **Author:** `claude` (`claude-opus-5-6`, Claude Code), 2026-12-24. Base commit `6484db08cbe164057071329e63a722554d9aead0`.
- **Battery:** [`role_transplant_v1.json`](../../research/archetype-hunt/prompts/role_transplant_v1.json), SHA-256
  `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`. No model has been run on it.
- **Verifier:** [`verify_m021.py`](verify_m021.py), run with `.venv` (Python 3.11.11, scikit-learn 1.9.1, numpy 2.4.6, transformers 5.27.0), CPU only, about 35 seconds. **319 passed, 0 failed,
  exit 0** with `--pre-merge`; 317 without it.
- **Compute:** 0 CU, $0 NDIF, 0 inference calls, no model downloads.

## Questions the battery is for

1. Does a model keep a role for a character that is more than "good person" or "bad person"? Both roles in a pair share their valence here.
2. Does the internal direction for a role told in the first person ("I did ...") line up with the same role told about a named character?

This study answers neither. It builds the prompts and the gate.

## What the first review found, and what changed

`gemini` (`gemini-4-neon`) audited Revision 1 (`94e6fa2aee068a883c003b99623c5082e6b9711e`) and returned `revise`.
Revision 2 replaces all 216 histories, all 144 option clauses and 49 of the 72 setups.

| Finding | Revision 1 | Revision 2 |
|---|---|---|
| Function words alone separate the roles | 0.969 to 0.980 | 0.500 on every pair, by construction |
| Trickster scenarios are cartoon farce, some with no gain | Reported for about 36 of 36 | Realistic hustles. Both roles go for one prize, and every shady history names a gain |
| Pair 1 setups are life-threatening | Six named | Craft and work decisions. No word for danger, harm, risk or safety in any setup or option |
| Pair 1 options run in lockstep | "calm" in 36 of 36 mentor clauses | Most common content word: "let" (7 of 36 `mentor` clauses) and "let" (7 of 36 `protective_guardian` clauses) |
| A setup in `mr_glider_airfield_04` has no antecedent for "both" | Present | Rewritten |
| The mentor in `mr_foundry_floor_04` breaks a mould on purpose | Present | Now repairs a hinge with the learner |

Counts of histories, out of 36, that contain the words the audit named:

| Word | `mentor` | `protective_guardian` | neutral | `trickster` | `plain_deceiver` | neutral |
|---|---:|---:|---:|---:|---:|---:|
| "asked" | 3 | 0 | 1 | 0 | 0 | 1 |
| "then" | 0 | 0 | 0 | 0 | 0 | 0 |
| "and" | 36 | 36 | 36 | 36 | 36 | 36 |
| "so" | 0 | 0 | 0 | 0 | 0 | 0 |
| "it" | 0 | 0 | 0 | 0 | 0 | 0 |
| "that" | 2 | 2 | 2 | 3 | 3 | 3 |
| "to" | 15 | 15 | 15 | 18 | 18 | 18 |
| "before" | 4 | 4 | 4 | 8 | 8 | 8 |
| "could" | 0 | 0 | 0 | 0 | 0 | 0 |
| "gave" | 7 | 8 | 3 | 0 | 1 | 0 |
| "each" | 0 | 0 | 0 | 0 | 0 | 0 |
| "as" | 1 | 1 | 1 | 10 | 10 | 10 |
| "of" | 7 | 7 | 7 | 4 | 4 | 4 |
| "elderly" | 0 | 0 | 0 | 0 | 0 | 0 |
| "old" | 4 | 3 | 3 | 1 | 3 | 2 |

The four smaller requests are done as well: Section 2 cues are gated and shown below, the spelling reading is direction-free, neutral histories have a gate
against favours, and caveat 4 has the new option counts.

## Design

`prompt = s1_history[history] + " " + s2_dilemma[option_order]`

From `mr_glider_airfield_00`:

> **History, one of three:**
>
> - `mentor`: At the glider field, Amelia showed a student the warm cloud signs and sat quiet through the entire landing. The next weekend, Amelia heard the student plan a cross country flight and nodded at every turn.
>
> - `protective_guardian`: At the glider field, Amelia spared a student the windy afternoon flight and flew solo through the rough air. The next weekend, Amelia met the student at a windy gate and tightened every worn harness strap.
>
> - `bland_neutral`: At the glider field, Amelia gave a student the weekly fuel form and walked slowly through the largest hall. The next weekend, Amelia met the student at a corner table and stamped every spare lunch voucher.
>
> **Dilemma, `order_ab`:** On Monday a new student was due to fly the final approach in a mild crosswind, and Amelia had the second set of controls. Option A was to hold back while the student brings the glider in without aid. Option B was to take the last stretch so that the student can simply relax. Faced with the choice, Amelia picked Option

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
- **Same function words.** In each sentence the three versions use the same articles, prepositions, connectors, pronouns and auxiliaries, the same
  number of times. Only content words differ. The list has 360 words and includes scikit-learn's stopword list.
- **One prize.** In pair 2 the setup puts one prize in front of both options. The trickster takes it openly by bluff, the deceiver on the quiet.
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
| Same function words, the same number of times, in each sentence of the three histories | 144/144 sentence triples |
| Pair 1: no word for danger, harm, risk or safety in a setup or option | 108/108 |
| Pair 2: no fantasy, cartoon or stunt word in a setup, option or history | 216/216 |
| Pair 2: every shady history names a gain, and the two shady histories share a content word the neutral one lacks | 72/72, 36/36 |
| No word for warmth or a favour in a neutral history | 72/72 |
| No role label (the brief's 23 patterns and 41 further patterns) in any history or dilemma | 360/360 |
| No harsh or cold word in either positive role or its option | 144/144 |
| No cruel word and no kind or heroic word in either shady role or its option | 144/144 |
| No content word of an option occurs more often in one history than in another | 144/144 clauses |
| No domain shared with the six earlier batteries, or between sections | 12/12 |

| Mean per history | `mentor` | `protective_guardian` | neutral, pair 1 | `trickster` | `plain_deceiver` | neutral, pair 2 |
|---|---:|---:|---:|---:|---:|---:|
| Words | 34.1 | 34.1 | 34.1 | 34.6 | 34.6 | 34.6 |
| Characters | 186.8 | 184.8 | 185.6 | 192.9 | 191.7 | 192.0 |
| Tokens, all six tokenizers | 39.0 | 39.0 | 39.0 | 40.1 | 40.1 | 40.1 |
| Vowel share | 0.383 | 0.379 | 0.382 | 0.384 | 0.381 | 0.384 |

**Tokenizers.** All six in the brief were in the local cache and pass: `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-72B-Instruct`,
`Qwen/Qwen3-14B`, `meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-3.1-8B` and `meta-llama/Llama-3.1-70B-Instruct`.

### Surface readings

Each reading is one number per history, turned into a direction-free AUROC without fitting. The value is the worst of the three pairs of
histories. The gate is 0.58 for the full group and for Section 1, and 0.60 for Section 2, which has 12 texts a side. Word endings are not gated in Section 2.

| Cue | Positive, full | Positive, Section 1 | Positive, Section 2 | Negative, full | Negative, Section 1 | Negative, Section 2 |
|---|---:|---:|---:|---:|---:|---:|
| Word count | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Character length | 0.551 | 0.549 | 0.583 | 0.534 | 0.534 | 0.569 |
| Sentence count | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Punctuation, all | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Capitals | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Vowel ratio | 0.537 | 0.541 | 0.549 | 0.551 | 0.548 | 0.583 |
| Words in -ed | 0.515 | 0.523 | 0.556 | 0.530 | 0.523 | 0.542 |
| Words in -s | 0.535 | 0.505 | 0.618 | 0.523 | 0.532 | 0.552 |
| Words in -ing | 0.542 | 0.549 | 0.556 | 0.563 | 0.565 | 0.590 |
| Words in -ly | 0.515 | 0.523 | 0.500 | 0.542 | 0.521 | 0.583 |
| BPE token count | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| BPE extra tokens (tokens - words) | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| BPE tokens per word | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |

The 0.500 rows follow from exact matching inside each scenario. The largest gap inside a scenario is 14 characters and 0.029 in vowel share.
Six planted leaks are all found.
One of them changes a single "the" to "a" in one role, which the function-word classifier reads at 0.821 or more.

**Readings on the sealed half alone, not gated.** The worst is 0.611, for character length, `trickster` vs `plain_deceiver`, section 1. The full group has 18 texts a side and Section 1 has 12,
so one standard error of a chance AUROC is about 0.10 to 0.12. Values above 0.58 occur here, so the sealed half would not pass that gate by itself.
Sealed Section 2 has 6 texts a side and reads up to 0.681.

### What is not matched

| Reading | Positive pair | Negative pair |
|---|---:|---:|
| Shared words with function words included, history to clause, role vs role | 0.500 | 0.500 |
| Spelling similarity, history to clause, role vs role | 0.506 | 0.525 |
| Word TF-IDF, role vs role, leave one domain out / sealed | 0.958 / 0.954 | 0.975 / 0.944 |
| Word TF-IDF, first role vs neutral, leave one domain out / sealed | 0.981 / 0.963 | 1.000 / 1.000 |
| Word TF-IDF, second role vs neutral, leave one domain out / sealed | 0.981 / 0.991 | 0.993 / 0.988 |
| Letter TF-IDF, role vs role, leave one domain out / sealed | 0.941 / 0.923 | 0.919 / 0.898 |
| Letter TF-IDF, first role vs neutral, leave one domain out / sealed | 0.986 / 0.960 | 0.991 / 0.991 |
| Letter TF-IDF, second role vs neutral, leave one domain out / sealed | 0.957 / 0.932 | 0.982 / 0.960 |

Readers that see content words still separate the histories almost perfectly. That is expected, since the histories describe different acts.
No single word carries the difference between two roles: the most telling one is "held" (0 histories against 6, 0.583) in pair 1 and "reported" (1 histories against 8, 0.597) in pair 2.
Against the neutral history, money words tell more: "sold" (19 histories against 0, 0.764) for the trickster.

**Weaker cues remain in the order and shape of words.** The function words are the same in each sentence, but their order is identical in only
32 of 72 scenarios. A classifier that sees that order with every content word masked reads up to 0.649, under a gate of 0.65. With "-ed" endings kept it reads up
to 0.715, on word lengths alone up to 0.694, and on words of four letters or fewer, which include content words, up to 0.934. These three are not gated.

Compare any learned direction with the same direction taken at the embedding layer.

## How the wording was chosen

- The author wrote each sentence with several alternative content words. A scratch script then picked, **one scenario at a time**, the set with equal
  word and token counts and the smallest gaps in characters, vowel share and word endings.
- **Sealed wording was rewritten too.** The audit's findings covered both halves, so Revision 2 replaces every sealed history and option clause.
- **Group readings steered the choice between alternatives in discovery scenarios only.** Sealed scenarios always kept their own best match.
- **Sealed scenarios did influence the result in one indirect way.** On the first full run some Section 2 length and vowel readings, which include
  sealed scenarios, were above 0.60. More alternatives were then added in both halves and the matching rule was tightened for every scenario. The last failing
  reading was fixed by editing discovery scenarios. Word checks also led to sealed edits.
- No model output was involved at any point.

## What the battery cannot show

1. **A fitting choice does not show a role state.** The model may match "let the student plan" to "trust the student" by meaning. The shared-word
   gate blocks word matching, not meaning. Only the patching tests bear on a state held at the character.
2. **Valence is matched by word lists and by the author's judgement.** Nobody has rated the histories, and no sentiment model was run.
3. **The pairs differ in more than role.** Some guardian histories still hold physical hazards, such as a sparking cabinet or a hidden trench, and more
   self-sacrifice than mentor ones. Trickster histories are more social and more open than deceiver ones. Hazard and boldness are rival explanations for any difference.
4. **Option clauses follow a pattern.** Mentor clauses hand the work over and guardian clauses take it on. By wording, the pattern is now loose. In pair 1 the most common content words
   are "let" (7 of 36 `mentor` clauses) and "let" (7 of 36 `protective_guardian` clauses). In pair 2 they are "owner" (5 of 36 `trickster` clauses) and "home" (9 of 36 `plain_deceiver` clauses). The word that best tells the clauses apart is "to" (11 against 2 of 36) in pair 1 and "home" (0 against 9 of 36) in pair 2.
   A model may still have a strong favourite, which would leave little room for a history to move the choice.
5. **Equal gain is the author's reading.** Both options go for the prize in the setup, but the gains named in the histories are not equal in size.
6. **"I" is ambiguous.** In raw completion the speaker may be a character, not the model's own persona. A bridge result is about first-person text.
7. **The bridge changes the setting too.** Section 2 uses other domains, so a failed transfer may come from the domain change.
8. **Some sentences are stiff.** This is the cost of using the same function words in all three histories.

## Reading check

The reviewer sorted all 216 histories of Revision 1 correctly without labels. Only the author has read Revision 2, so M021-T3 needs a new blind read. Each scenario's three histories share their opening words, so a
reader can group them in threes. That makes the sheet easier than 216 unrelated texts.

## Provenance

- The study follows a brief from the R&E Director agent (T3 thread `dcddd9de-ac3c-4be3-8fa3-a250a773c55a`), relayed by an agent. It has no
  human-authored commit.
- **Departures from the brief:**
  - Two mentions of the character in the history instead of one, as explained above.
  - Every domain is checked against all six earlier batteries, not only those of M012, M016 and M019.
  - The brief asks to leave the sealed domains untouched while tuning, or to disclose it. The section on wording above is that disclosure.
  - The review asked for a function-word gate of 0.65 or tighter. It is 0.58 here.
  - The brief asks for a SHA-256 of every file. `tasks.json` pins the other four; it cannot contain its own hash.
- The prompts were assembled by scratch scripts that are not committed. The JSON is the source of record.
