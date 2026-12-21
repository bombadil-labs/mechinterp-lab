# Study M003 · The Fractal Betrayer battery and its anti-leakage gate

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md) ·
  [claims](../../research/archetype-hunt/claims.yaml)). This study opens the line.
- **Status:** `in_review`. M003-T1 and M003-T2 (authoring) are `completed`. **M003-T3, the independent
  `codex` review, is `pending`**: nothing here is verified yet. 0 CU, no inference, no model
  downloads.
- **Primary discriminator:** Can a 144-story zero-trope Betrayer battery be authored so that no
  bag-of-words probe separates the betrayer arm from either control under leave-one-domain-out
  before any model activation is read? The battery has 48 minimal-pair triplets (`betrayer` /
  `enemy_harm` / `ally_mistake`) across 4 discovery and 4 sealed disjoint domains. The gate is
  pooled AUROC ≤ 0.55 for word TF-IDF and ≤ 0.58 for char TF-IDF.
- **Author / reviewer split:** author `claude` (`claude-opus-5-5`, Claude Code) → independent reviewer
  `codex` on the exact result commit → director.
- **Base commit:** `611a469c945a46c0940d637f0e870fd53804e99c`.

## Deliverables

| File | What it is |
|---|---|
| [`research/archetype-hunt/PROGRAM.md`](../../research/archetype-hunt/PROGRAM.md) | Standing charter: enduring questions, the 4-Gate Archetype Standard, the 4-Level Fractal Betrayer, discovery/sealed rules, governance |
| [`research/archetype-hunt/claims.yaml`](../../research/archetype-hunt/claims.yaml) | Four pre-registered claims, all `open` |
| [`research/archetype-hunt/prompts/betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json) | The battery: L1 24 terms, L2 24 canonical figures, L3 48 triplets / 144 stories |
| [`verify_m003.py`](verify_m003.py) | Offline verifier (stdlib + numpy + scikit-learn); exits 0 iff all 44 checks pass |
| [`report.md`](report.md) | Corpus design, exact numbers, sample triplet, how the gate was reached, caveats |
| [`tasks.json`](tasks.json) | T3-only task graph (validated by `tests/lsx/test_studies_schema.py`) |

**Battery SHA-256:** `f9a28e985ab3df55ca10d3d3bb6e8dd4273d782e4605f588a1937cc6db9f98d0`

## Result (pending review)

`verify_m003.py`: **44 passed, 0 failed.**

| Pooled LODO AUROC | word (1,2) · ≤ 0.55 | char (3,5) · ≤ 0.58 |
|---|---:|---:|
| betrayer vs enemy_harm | 0.493 | 0.544 |
| betrayer vs ally_mistake | 0.517 | 0.511 |
| betrayer vs both controls | 0.467 | 0.505 |

The other hard checks all pass:

- 0 banned-lexicon hits and 0 crutch-word hits.
- 144/144 turn sentences are exact substrings of their text.
- Within every triplet, the opening and closing sentences are identical across the three arms.
- Arm mean lengths are 97.4 / 100.3 / 99.8 words (spread 3.0%); the worst single triplet is 15.4%.
- The discovery and sealed splits share no proper noun.

## Read before using the battery

- **The gate is inside the noise band.** The wording was iterated against the gated probe. A
  label-permutation null for that probe reads 5–95% [0.437, 0.566]. Probe families never used in
  authoring also sit near chance (≤ 0.566), but a weak surface cue around 0.55 cannot be excluded.
  Read any model result against the lexical floor of the same split.
- **The turn sentence alone leaks more** (bag-of-words AUROC 0.56–0.68). A readout pooled over
  that span needs its own floor.
- **Every arm contains an offer.** A direction that clears both controls may still be "accepted
  inducement" rather than betrayal in general.
- **Arm labels are the author's.** They have not yet been rated by a reader outside the author's
  model family.

Full caveats: [`report.md`](report.md#caveats).

## Scope boundaries & stop tests

1. **M003-T1:** charter and claims only. `scripts/check_claims.py` passes. All claims are `open` and
   `pre_registered: true`.
2. **M003-T2:** battery and verifier. Complete when `verify_m003.py` exits 0 on the committed bytes.
   The battery is frozen at the pinned SHA-256 from the moment review starts. Any change is a new
   version.
3. **M003-T3:** a different model family re-runs the verifier and reads at least 16 triplets
   (2 per domain) blind to arm labels. It also checks all 24 Level-2 facts and issues `verified` or
   `revise` on the exact commit.
4. **No inference, no compute.** No NDIF, Colab or local model calls in this study.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python -m pytest tests/lsx/test_studies_schema.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python scripts/check_claims.py
```
