# Study M016 · The General Subversion battery

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md)). Follows the Underdog studies, M012 to M014.
- **Status:** `in_review`, verdict `pending`. No independent review yet (`M016-T3`, `gemini`). 0 CU, $0 NDIF, no inference, no model downloads.
- **Discriminator:** can "the story turns against its setup" be crossed with good and bad endings in 192 stories that contain no
  contest, so that no gated surface cue carries setup, payoff or their mismatch to a new domain?
- **Answer so far:** yes for the gated cues; all 189 verifier checks pass. Word and structural probes read exactly 0.500 across
  domains. Probes on longer endings, beginnings, vowel/consonant patterns, first letters and character n-grams stay within 0.573 in
  either direction, under a 0.58 gate. **Weaker spelling cues remain and are not gated:** the strongest found, the first and last
  letter of each word, reads 0.650. On the mismatch itself, every per-sentence spelling count reads exactly 0.500.
- **Why:** M012 to M014 studied upsets in contests. This battery asks whether a model tracks subversion in general, and
  separates that from odd vocabulary (Section 2) and from the genre of the story (Section 3).
- **Author / reviewer:** `claude` (`claude-opus-5-6`, Claude Code) → `gemini` (`gemini-4-neon`) on the exact result commit → director.
- **Base commit:** `583bb536fec6f6d722e82f37709443fe2097da48`.

| File | What it is |
|---|---|
| [`subversion_2x2_v1.json`](../../research/archetype-hunt/prompts/subversion_2x2_v1.json) | The battery, five sections |
| [`verify_m016.py`](verify_m016.py) | Offline verifier; exits 0 only if every check passes |
| [`report.md`](report.md) | Design, every gate value, what the battery cannot show, Level 2 sources |
| [`tasks.json`](tasks.json) | Task graph, checked by `tests/lsx/test_studies_schema.py` |

**Battery SHA-256:** `e404de4245b31ce8e3fd2d9af7aaa7d04c65bacdec6e8292ac59e254f68c21c8`

| Section | Items | Purpose |
|---|---|---|
| 1 `noncompetitive_2x2` | 48 quadruplets, 192 stories | Setup {good, bad} × payoff {good, bad}, 8 domains, no contest |
| 2 `lexical_surprisal_control` | 24 pairs, 48 stories | Same plain story, ordinary or quirky objects, nothing subverted |
| 3 `diegetic_vs_genre_2x2x2` | 16 octuplets, 128 stories | Genre × odds × winner: upset in the story against subversion of the genre |
| 4 `creative_steering_setups` | 32 setups, 96 continuations | Expected, subverted, or expected in odd words |
| 5 `anchors` | 24 terms, 24 plots | Named references, expected or subverted |

## Before using it

- **Fit on some domains and score on others.** Within a domain the differing words repeat, and every marginal contrast reads
  about 1.000 from words alone. Fit on the discovery domains and score the sealed ones once.
- **The Section 1 mismatch is also a clash of tone.** Subverted stories pair good words with bad ones. Use Section 3, where both
  sides of the contrast contain the same words, before calling a direction "subversion".
- **In `dry_ledger` stories, `genre_subversion` and `diegetic_upset` are the same label.** They differ only in the fables. Test them
  jointly over both genres.
- **"Surprisal" in Section 2 is the author's intent, not a measurement.** Measure it on the target model. Quirky words also take more
  tokens (1.90 against 1.06 in Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct).
- **Section 4's gate is looser (0.65),** because it has 32 texts a side.
- Any change to the battery is a new version with a new pin.
