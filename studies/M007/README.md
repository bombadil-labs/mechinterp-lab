# Study M007 · The principled-betrayal (whistleblower) 2×2 battery

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md)). Follows
  [M005](../M005/README.md) (battery design) and [M006](../M006/README.md) (Betrayer interaction scan).
- **Status:** `in_review`. Independent review by `codex` (M007-T3) is `pending`. 0 CU, no inference, no
  downloads.
- **Discriminator:** can loyalty {close ally, outsider} × motive {cause harm, prevent harm} be crossed in 192
  stories so that none of the checked surface, structural or clause cues tells the ally-acts story from the
  outsider-acts story, within either motive, pooled, or in the interaction?
- **Answer so far:** yes for the cues checked; 82 of 82 verifier checks pass. This awaits review.
- **Why:** earlier Betrayer batteries only contain betrayal that does harm. Here one arm betrays a close ally to
  *stop* harm, so a later study can ask what the two kinds of betrayal share.
- **Author / reviewer:** `claude` (`claude-opus-5-6`, Claude Code) → `codex` on the exact result commit →
  director.
- **Base commit:** `b67d75e97f33cf4951436817a1eedf5fbf659ac3`.

| File | What it is |
|---|---|
| [`principled_betrayal_2x2_v1.json`](../../research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json) | The battery: 30 Level 1 terms, 36 Level 2 figures, 48 Level 3 quadruplets (192 stories) |
| [`verify_m007.py`](verify_m007.py) | Offline verifier; exits 0 only if every check passes |
| [`report.md`](report.md) | Design, gate tables, report-only results, caveats |
| [`tasks.json`](tasks.json) | Task graph, checked by `tests/lsx/test_studies_schema.py` |

**Battery SHA-256:** `ac430e8f578c5eb460a58ae65c30f6930932635ebf24244e3b3f210a87cde43a`

## Before using it

- Read loyalty **within** a motive, by transfer between motives, or through the interaction. Motive itself is
  readable from the words alone (0.997), so a motive main effect means nothing here.
- Fit on the four discovery domains and score the four sealed ones once.
- The M006 scan script accepts only `betrayer_2x2_v1`; this battery needs its own loader.
- Any change to the battery is a new version with a new pin.
