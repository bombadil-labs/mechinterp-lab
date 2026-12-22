# Study M012 · The Underdog 2×2 battery

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md)), archetype #2. Follows the
  Betrayer studies, M003 to M010.
- **Status:** `completed` (`verified`). Independent Codex review (`M012-T3`, `gpt-6.2-sol`, Round 4) returned **`verified`** on `8ed9a59deb5e9bf3259e8c9a213474d92a0a5619` (133/133 verifier checks, 192/192 shuffled blind label recovery, 84/84 XOR spelling readings at `0.500`, 17/17 single-token `act_vocab`). 0 CU, $0 NDIF, no inference, no model downloads.
- **Discriminator:** can status {underdog, favorite} × outcome {win, loss} be crossed in 192 short contest stories so
  that no checked surface cue carries either factor to a new domain, and none reads their interaction?
- **Answer so far:** yes for the gated cues; all 133 verifier checks pass. Every word, structural and clause-edge probe
  reads exactly 0.500 across domains, because the words that differ never appear in another domain and their last three
  letters match. Probes on longer endings, beginnings, vowel/consonant patterns, first letters and character n-grams stay within
  0.568 in either direction, under a 0.58 gate. **Weaker spelling cues remain and are not gated:** the strongest found, the
  sequence of vowels in each word, reads 0.650. On the interaction, every per-sentence spelling count reads exactly 0.500.
- **Why this archetype:** Betrayer mixed two difficulties, telling several characters apart and harm-related safety
  training. The Underdog has one protagonist and no moral content.
- **Author / reviewer:** `claude` (`claude-opus-5-6`, Claude Code) → `codex` on the exact result commit → director.
- **Base commit:** `9c2aa60abb7d5b025d53542fafd992450d348eca`.

| File | What it is |
|---|---|
| [`underdog_2x2_v1.json`](../../research/archetype-hunt/prompts/underdog_2x2_v1.json) | The battery: 30 Level 1 terms, 32 Level 2 figures, 48 Level 3 quadruplets (192 stories) |
| [`verify_m012.py`](verify_m012.py) | Offline verifier; exits 0 only if every check passes |
| [`report.md`](report.md) | Design, gate values, what the battery cannot show, Level 2 sources |
| [`tasks.json`](tasks.json) | Task graph, checked by `tests/lsx/test_studies_schema.py` |

**Battery SHA-256:** `1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b`

## Before using it

- **Fit on some domains and score on others.** Within a domain the differing words repeat, and every marginal contrast
  reads 1.000 from words alone. A within-domain split measures vocabulary.
- **The interaction is "upset", not "underdog triumph".** It takes the same sign for the underdog who wins and the
  favorite who loses. See the [report](report.md#what-the-battery-cannot-show).
- **Underdog triumph against favorite loss changes both factors.** A direction that separates them may be tracking
  either one.
- Fit on the four discovery domains and score the four sealed ones once.
- Treat the Level 1 `collapse_control` terms as exploratory, and do not read Level 2 bare names in
  `favorite_collapse` as collapse. The battery's `design` notes say why.
- The act vocabulary has four words per bucket, each a single token (with a leading space) in Qwen2.5-7B-Instruct,
  Qwen3-14B and Llama-3.1-8B-Instruct. The ids are pinned in the battery. Check any other tokenizer first.
- `upset` sits outside the buckets, because it fits the favorite who loses as well as the underdog who wins.
- Any change to the battery is a new version with a new pin.
