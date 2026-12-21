# Study M003 · The Fractal Betrayer battery and its anti-leakage gate

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md) ·
  [claims](../../research/archetype-hunt/claims.yaml)). This study opens the line.
- **Status:** `in_review`, revision 3. M003-T1 and M003-T2 (authoring) are `completed`. **M003-T3,
  the independent `codex` review, is `pending`.** Round 1 returned `revise` on `9e95620`, round 2
  returned `revise` on `bc979c5`, and this revision awaits the round-3 re-check. Nothing here is
  verified yet. 0 CU, no inference, no model downloads.
- **Primary discriminator:** Can a 144-story zero-trope Betrayer battery be authored so that,
  before any model activation is read, no probe separates the betrayer arm from either control?
  The battery has 48 minimal-pair triplets (`betrayer` / `enemy_harm` / `ally_mistake`) across 4
  discovery and 4 sealed disjoint domains. "No probe" covers bag-of-words and structural ones:
  entity repetition, sentence-3 position and punctuation.
- **Author / reviewer split:** author `claude` (`claude-opus-5-5`, Claude Code) → independent reviewer
  `codex` (`gpt-6.3-astra`) on the exact result commit → director.
- **Base commit:** `611a469c945a46c0940d637f0e870fd53804e99c`. M004 (`db21600`), which reads this
  battery, has since merged.

## Deliverables

| File | What it is |
|---|---|
| [`research/archetype-hunt/PROGRAM.md`](../../research/archetype-hunt/PROGRAM.md) | Standing charter: the 4-Gate Archetype Standard with M004's discovery-LODO-then-frozen-sealed statistic, the 4-Level Fractal Betrayer, split rules, governance |
| [`research/archetype-hunt/claims.yaml`](../../research/archetype-hunt/claims.yaml) | Four pre-registered claims, all `open` |
| [`research/archetype-hunt/prompts/betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json) | The battery (revision 3): L1 24 terms, L2 24 canonical figures, L3 48 triplets / 144 stories |
| [`verify_m003.py`](verify_m003.py) | Offline verifier (stdlib + numpy + scikit-learn); exits 0 iff all 77 checks pass |
| [`report.md`](report.md) | Corpus design, exact numbers, both review rounds and their fixes, sample triplet, caveats |
| [`tasks.json`](tasks.json) | T3-only task graph and review rounds (validated by `tests/lsx/test_studies_schema.py`) |

**Battery SHA-256 (revision 3):** `1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c`.
It replaces revisions 1 (`f9a28e98…`) and 2 (`3df08969…`); no model read either.

## Result (pending review)

`verify_m003.py`: **77 passed, 0 failed.**

| Contrast | word LODO ≤ 0.55 | char LODO ≤ 0.58 | core structural LR, LODO / discovery → sealed ≤ 0.58 | extended structural LR, LODO / discovery → sealed ≤ 0.58 |
|---|---:|---:|---:|---:|
| betrayer vs enemy_harm | 0.516 | 0.531 | 0.475 / 0.477 | 0.495 / 0.498 |
| betrayer vs ally_mistake | 0.512 | 0.523 | 0.532 / 0.509 | 0.527 / 0.505 |
| betrayer vs both controls | 0.499 | 0.503 | 0.509 / 0.493 | 0.533 / 0.492 |

- **Single structural features (gated ≤ 0.55 direction-free):** ally in both S2 and S3, max
  cap-word frequency, comma before ally in S3, ally opens S3, ally possessive in S3, and the
  ally's word and character position in S3. All read between 0.500 and 0.517 on every contrast.
- **The round-2 shortcut is gone.** A comma precedes the ally's name in S3 in 24/48 stories in
  every arm (round 2: 48 / 0 / 48).
- **Text and lengths:** 0 banned and 0 crutch hits; 144/144 turn sentences are exact substrings;
  arm means are 104.5 / 104.5 / 103.6 words.
- **M004 compatibility:** the dry run from `origin/main` accepts all 216 inputs at this SHA, and
  M004's tests pass.

## Read before using the battery

- **The gates sit inside the noise band.** The wording was iterated against the gated probes. The
  word probe's permutation null reads 5–95% [0.401, 0.571].
- **Three review rounds have each found a cue the previous gates missed.** The extended
  structural vector is gated to get ahead of the next one, but it is not proof that none remains.
- **The turn sentence alone reads up to 0.587** (char, betrayer vs ally_mistake). M004's
  `turn_mean` readout needs its layer-0 floor on that span.
- **S3 is constrained.** It opens with a lead-in shared by all three arms, which makes some
  `enemy_harm` sentences read less naturally.
- **Every arm contains an offer to the ally.** Arm labels have not been rated by anyone outside the
  author's model family.

Full caveats: [`report.md`](report.md#caveats).

## Scope boundaries & stop tests

1. **M003-T1:** charter and claims only. `scripts/check_claims.py` passes. All claims are `open` and
   `pre_registered: true`.
2. **M003-T2:** battery and verifier. Complete when `verify_m003.py` exits 0 on the committed bytes,
   including every structural gate. Any later change is a new version (PROGRAM.md, split rule 4).
3. **M003-T3:** a different model family re-runs the verifier and reads at least 16 triplets
   (2 per domain) blind to arm labels. It also checks all 24 Level-2 facts and issues `verified` or
   `revise` on the exact commit.
4. **No inference, no compute.** No NDIF, Colab or local model calls in this study.

## Review trail

- **Round 1** (`codex` / `gpt-6.3-astra`, `9e95620`, `revise`).
  - Found an entity-repetition shortcut (0.995).
  - Requested six story fixes, alignment of PROGRAM.md with M004, and three Level-2
    qualifications.
  - All addressed in revision 2 (`bc979c5`).
- **Round 2** (`codex` / `gpt-6.3-astra`, `bc979c5`, `revise`).
  - Confirmed all round-1 fixes and the SVM diagnosis.
  - Found an S3 comma and position shortcut: 1.000 vs enemy_harm, and a two-feature
    discovery → sealed LR at 1.000 / 0.883 / 0.941.
  - Requested an explicit mechanism in `corporate_board_05`.
  - Both addressed in revision 3; see [`report.md`](report.md#round-2-bc979c5-revise-an-s3-comma-and-position-shortcut).
- **Round 3:** pending.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python -m pytest tests/lsx/test_studies_schema.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python scripts/check_claims.py
```
