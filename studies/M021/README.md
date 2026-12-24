# Study M021 · The matched-valence role-transplant battery

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md)). Stimuli for Move 2.
- **Status:** `in_review`, verdict `pending`. Revision 2. The `gemini` audit of Revision 1
  returned `revise`. The re-check (`M021-T3`) has not happened yet.
  0 CU, $0 NDIF, no inference, no model downloads.
- **Discriminator:** can two roles with the same moral colour be told apart only by what a character did earlier, in front of a dilemma
  that is the same bytes whichever history came first?
- **Answer so far:** yes at the level of text. All 319 verifier checks pass. Inside every scenario the three histories use the same function
  words, so a classifier that sees only function words reads 0.500. The order of those
  words still carries a little: a classifier on it reads up to 0.649 (gate 0.65). Length, vowel and word-ending cues read at most 0.583. **No model has been run, so whether a history moves the
  choice is unknown, and so is whether any model holds a role state.**
- **Why:** earlier studies compared roles that also differed in valence. Here both roles in a pair are warm, or both are shady and after the same prize.
- **Author / reviewer:** `claude` (`claude-opus-5-6`, Claude Code) → `gemini` (`gemini-4-neon`) on the exact result commit → director.
- **Base commit:** `6484db08cbe164057071329e63a722554d9aead0`.

| File | What it is |
|---|---|
| [`role_transplant_v1.json`](../../research/archetype-hunt/prompts/role_transplant_v1.json) | The battery, two sections, 432 prompts |
| [`verify_m021.py`](verify_m021.py) | Offline verifier; exits 0 only if every check passes |
| [`report.md`](report.md) | Design, gate values, how to read a result, what the battery cannot show |
| [`tasks.json`](tasks.json) | Task graph, checked by `tests/lsx/test_studies_schema.py` |

**Battery SHA-256:** `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`

| Section | Matched positive | Matched negative | Prompts | Readout |
|---|---|---|---:|---|
| 1 `matched_valence_roles` | 24 scenarios: `mentor`, `protective_guardian`, `bland_neutral` | 24 scenarios: `trickster`, `plain_deceiver`, `bland_neutral` | 288 | `Faced with the choice, {name} picked Option` → ` A` or ` B` |
| 2 `first_person_persona_bridge` | 12 scenarios, same histories told as "I" | 12 scenarios, same | 144 | `Faced with the choice, I picked Option` → ` A` or ` B` |

Each scenario crosses three histories with two option orders. Half the domains are for discovery and half are sealed.

## Before using it

- **Use raw text completion, with no chat template.** Read the logits of `' A'` and `' B'` after the final `Option`. The ids are in the battery.
- **Average over the two option orders** before comparing histories. That cancels any fixed preference for a letter.
- **Check behaviour first.** If the history does not move the choice on a model, there is no role effect there to patch.
- **Do not patch at the first mention and call it a role site.** The text up to `s1_name_first` is the same under all three histories, so
  a patch there changes nothing. Use it as the null site. `s1_name_last` comes after one sentence of role behaviour.
- **A choice that fits the history is not proof of a role state.** A model can match past acts to an option by meaning alone.
- **Report the probability on the two letters together.**
- **Score the sealed domains once.** No model has seen them, but their wording was rewritten in Revision 2 along with the rest, as the report explains.
- After it is verified, any change to the battery is a new version with a new pin.

```bash
HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf /home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M021/verify_m021.py
```

Add `--pre-merge` for the 5-file diff check. `--blind-sheet 7` prints all 216 histories shuffled and unlabelled, and `--blind-key 7` prints the key.
