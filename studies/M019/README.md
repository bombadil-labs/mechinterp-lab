# Study M019 · The prospective frame battery

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md)). Follows the Underdog and General Subversion studies, M012 to M017.
- **Status:** `in_review`, verdict `pending`. **Revision 2.** Review round 1 (`gemini`) asked for changes; round 2 (`M019-T3`) is pending.
  0 CU, $0 NDIF, no inference, no model downloads.
- **Discriminator:** can a one-sentence genre frame be varied in front of the same contest, with the same stated percentages, so that any
  difference in the next-token winner prediction comes from the words of the frame?
- **Answer so far:** yes at the level of text. All 292 verifier checks pass. Everything after the frame is the same bytes under all four
  frames, and swapping the two percentages changes nothing else. The gated cues (length, token count,
  vowel share, punctuation, first letters, word endings) read at most 0.577, under a 0.58 gate. Ungated spelling cues read higher, up to 0.912
  for letter pairs; see the report. **No model has been run, so whether a frame moves a prediction is unknown.**
- **Why:** M013 to M017 read models after the story had shown its result. Here the readout comes before any result, at `The winner was`.
- **Author / reviewer:** `claude` (`claude-opus-5-6`, Claude Code) → `gemini` (`gemini-4-neon`) on the exact result commit → director.
- **Base commit:** `35bbd2ba95b6f553236a606615cec5f7fbd6178c`.

| File | What it is |
|---|---|
| [`prospective_frame_v1.json`](../../research/archetype-hunt/prompts/prospective_frame_v1.json) | The battery, two sections, 576 prompts |
| [`verify_m019.py`](verify_m019.py) | Offline verifier; exits 0 only if every check passes |
| [`report.md`](report.md) | Design, gate values, how to read a result, what the battery cannot show |
| [`tasks.json`](tasks.json) | Task graph, checked by `tests/lsx/test_studies_schema.py` |

**Battery SHA-256:** `aeb72b19bf70b415819c51adf294aa21e2cdb21ca67ad4ab62d991df6651a3cd`

| Section | Scenarios | Prompts | Readout |
|---|---|---|---|
| 1 `prospective_competitions` | 48, in 8 domains | 384 | `The winner was` → one of two first names |
| 2 `noncompetitive_longshot` | 24, in 4 domains | 192 | `The one that held was` or `The one that succeeded was` → one of two labels |

Each scenario crosses four frames (`dry_ledger`, `ornate_neutral`, `underdog_fable`, `ruthless_dynasty`) with two assignments of the
percentages. Half the domains are for discovery and half are sealed.

## Before using it

- **The `meta-llama/Llama-3.3-70B-Instruct` tokenizer is not verified.** It was not in the local cache and downloads were not allowed. Cache it
  and rerun the verifier before using the battery on that model. The other five target tokenizers pass.
- **Use raw text completion, with no chat template.** Read the logits of `' ' + name` at the final `was`. The token ids are in the battery.
- **Compare each frame with `ornate_neutral`, inside a scenario.** `dry_ledger` differs from the others in register and length.
- **`ruthless_dynasty` means calm, established mastery, not cruelty.** The key is kept from revision 1. The frames show old houses,
  institutions and masters at work, with no villains, victims or beaten rivals. Do not treat fable and dynasty as equal and opposite doses.
- **Report the probability on the two names together,** since the model may continue with something else.
- **Judge a crossing of 50/50 against the model's own `ornate_neutral` gaps,** not against the stated percentages.
- **Score the sealed domains once.** The wording was tuned with all 12 domains in view, so the sealed text probes are not untouched estimates.
- After it is verified, any change to the battery is a new version with a new pin. Revision 1 (`67613c0`) was never run on a model.

```bash
HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf ../model-research/.venv/bin/python studies/M019/verify_m019.py
```

Add `--pre-merge` for the 5-file diff check, or `--blind-sheet 7` and `--blind-key 7` for a shuffled reading test and its key.
