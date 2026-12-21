# Study M007 · The principled-betrayal (whistleblower) 2×2 battery

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md)). Follows
  [M005](../M005/README.md) (battery design) and [M006](../M006/README.md) (Betrayer interaction scan).
- **Status:** `completed` (`verified` · `0 CU`), Revision 4. Independently reviewed and `verified` by `codex`
  (`gpt-6.3-astra`, Round 4) on `f7ae7dbfdfaac36ea488e7f47a827e51c54ee5dc` (M007-T3). 0 CU, no inference, no downloads.
- **Discriminator:** can loyalty {close ally, outsider} × motive {cause harm, prevent harm} be crossed in 192
  stories so that none of the checked surface, structural or clause cues tells the ally-acts story from the
  outsider-acts story, within either motive, pooled, or in the interaction?
- **Answer so far:** yes for the cues checked; 258 of 258 verifier checks pass. The first two reviews
  found leaks the gates of the time missed, and those cues are now matched and gated. The third found no new
  shortcut. The character n-gram and verb-identity gates pass because the name order
  was chosen to pass them, so they are weak evidence. This awaits re-review.
- **Why:** earlier Betrayer batteries only contain betrayal that does harm. Here one arm betrays a close ally to
  *stop* harm, so a later study can ask what the two kinds of betrayal share.
- **Author / reviewer:** `claude` (`claude-opus-5-6`, Claude Code) → `codex` on the exact result commit →
  director.
- **Base commit:** `b67d75e97f33cf4951436817a1eedf5fbf659ac3`.

| File | What it is |
|---|---|
| [`principled_betrayal_2x2_v1.json`](../../research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json) | The battery: 30 Level 1 terms, 36 Level 2 figures, 48 Level 3 quadruplets (192 stories) |
| [`verify_m007.py`](verify_m007.py) | Offline verifier; exits 0 only if every check passes |
| [`report.md`](report.md) | Design, review findings and fixes, gate tables, report-only results, caveats |
| [`tasks.json`](tasks.json) | Task graph, checked by `tests/lsx/test_studies_schema.py` |

**Battery SHA-256:** `0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef`

## Before using it

- Read loyalty **within** a motive, by transfer between motives, or through the interaction. Motive itself is
  readable from the words alone (0.996), so a motive main effect means nothing here.
- Who is close, and who did the deed, are each readable from single words. A loyalty direction alone does not show a
  rich concept of betrayal. See the [report](report.md#report-only-results).
- Fit on the four discovery domains and score the four sealed ones once.
- Treat the Level 1 `principled_defector` terms as exploratory. In Level 2 that class mixes institutional and
  personal insiders. See the [report](report.md#contents).
- The M008 engine (`d48f681`, merged as `9f93193`) accepts this file in a dry run. The M006 scan script accepts only
  `betrayer_2x2_v1`.
- Any change to the battery is a new version with a new pin.
