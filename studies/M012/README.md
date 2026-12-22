# Study M012 · The Underdog 2×2 battery

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md)), archetype #2. Follows the
  Betrayer studies, M003 to M010.
- **Status:** `in_review`. `codex` asked for changes on `e864c3f` and for two small fixes on `47482dc`; this
  version answers both and awaits a final check, so M012-T3 is still pending. 0 CU, $0 NDIF, no inference, no model downloads.
- **Discriminator:** can status {underdog, favorite} × outcome {win, loss} be crossed in 192 short contest stories so
  that no checked surface cue carries either factor to a new domain, and none reads their interaction?
- **Answer so far:** yes for the cues checked; all 122 verifier checks pass. Every word, structural and clause-edge probe
  reads exactly 0.500 across domains, because the words that differ never appear in another domain and their last three
  letters match. Probes on longer word endings stay within 0.540. Character n-grams reach 0.542 and the first two letters
  of each word 0.586, in either direction; neither is gated.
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

**Battery SHA-256:** `ee3018a7ee4fd42cc1441af1027c8ca3a81b0e644d9f2e1ad136ce658a48ef05`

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
