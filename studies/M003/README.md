# Study M003 · The Fractal Betrayer battery and its anti-leakage gate

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md) ·
  [claims](../../research/archetype-hunt/claims.yaml)). This study opens the line.
- **Status:** `in_review`, revision 2. M003-T1 and M003-T2 (authoring) are `completed`. **M003-T3,
  the independent `codex` review, is `pending`.** Round 1 returned `revise` on `9e95620`, and this
  revision awaits the round-2 re-check. Nothing here is verified yet. 0 CU, no inference, no model
  downloads.
- **Primary discriminator:** Can a 144-story zero-trope Betrayer battery be authored so that,
  before any model activation is read, no probe separates the betrayer arm from either control
  under leave-one-domain-out? The battery has 48 minimal-pair triplets (`betrayer` / `enemy_harm` /
  `ally_mistake`) across 4 discovery and 4 sealed disjoint domains. Both kinds of probe count:
  bag-of-words and entity-repetition structure.
- **Author / reviewer split:** author `claude` (`claude-opus-5-5`, Claude Code) → independent reviewer
  `codex` (`gpt-6.3-astra`) on the exact result commit → director.
- **Base commit:** `611a469c945a46c0940d637f0e870fd53804e99c`. M004 (`db21600`), which reads this
  battery, has since merged.

## Deliverables

| File | What it is |
|---|---|
| [`research/archetype-hunt/PROGRAM.md`](../../research/archetype-hunt/PROGRAM.md) | Standing charter: the 4-Gate Archetype Standard with M004's discovery-LODO-then-frozen-sealed statistic, the 4-Level Fractal Betrayer, split rules, governance |
| [`research/archetype-hunt/claims.yaml`](../../research/archetype-hunt/claims.yaml) | Four pre-registered claims, all `open` |
| [`research/archetype-hunt/prompts/betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json) | The battery (revision 2): L1 24 terms, L2 24 canonical figures, L3 48 triplets / 144 stories |
| [`verify_m003.py`](verify_m003.py) | Offline verifier (stdlib + numpy + scikit-learn); exits 0 iff all 53 checks pass |
| [`report.md`](report.md) | Corpus design, exact numbers, the round-1 findings and fixes, sample triplet, caveats |
| [`tasks.json`](tasks.json) | T3-only task graph and review rounds (validated by `tests/lsx/test_studies_schema.py`) |

**Battery SHA-256 (revision 2):** `3df0896901578ef8ac35494f475b572aa75eed9ed6cfa9b420eed3f7801352df`
(round 1: `f9a28e985ab3df55ca10d3d3bb6e8dd4273d782e4605f588a1937cc6db9f98d0`; replaced before any
model read it)

## Result (pending review)

`verify_m003.py`: **53 passed, 0 failed.**

| Pooled LODO AUROC | word (1,2) ≤ 0.55 | char (3,5) ≤ 0.58 | first word in S2 and S3 ≤ 0.55 | max cap-word freq ≤ 0.55 | structural LR ≤ 0.58 |
|---|---:|---:|---:|---:|---:|
| betrayer vs enemy_harm | 0.490 | 0.546 | 0.500 | 0.500 | 0.466 |
| betrayer vs ally_mistake | 0.497 | 0.511 | 0.500 | 0.500 | 0.463 |
| betrayer vs both controls | 0.458 | 0.498 | 0.500 | 0.500 | 0.468 |

- **The round-1 shortcut is gone.** The ally's name now recurs in both S2 and S3 in 48/48 stories
  in every arm; in round 1 the counts were 48 / 1 / 0, which read AUROC 0.995.
- **Text and lengths:** 0 banned and 0 crutch hits; 144/144 turn sentences are exact substrings;
  arm means are 102.0 / 101.6 / 101.9 words.
- **M004 compatibility:** the dry run from `origin/main` accepts all 216 inputs at this SHA, and
  M004's tests pass.

## Read before using the battery

- **The gates sit inside the noise band.** The wording was iterated against the gated probes. The
  word probe's permutation null reads 5–95% [0.419, 0.577].
- **One ungated linear SVM reads below chance** (0.380 for betrayer vs both), outside its own null.
  The arms are balanced by design, not featureless. Compare model readouts with their own layer-0
  floor and permutation null.
- **The turn sentence alone leaks more** (char 0.57–0.64). M004's `turn_mean` readout needs its
  layer-0 floor on that span.
- **Every arm contains an offer to the ally.** In `ally_mistake` the ally refuses it before erring.
  Arm labels have not been rated by anyone outside the author's model family.

Full caveats: [`report.md`](report.md#caveats).

## Scope boundaries & stop tests

1. **M003-T1:** charter and claims only. `scripts/check_claims.py` passes. All claims are `open` and
   `pre_registered: true`.
2. **M003-T2:** battery and verifier. Complete when `verify_m003.py` exits 0 on the committed bytes,
   including the structural gates. Any later change is a new version (PROGRAM.md, split rule 4).
3. **M003-T3:** a different model family re-runs the verifier and reads at least 16 triplets
   (2 per domain) blind to arm labels. It also checks all 24 Level-2 facts and issues `verified` or
   `revise` on the exact commit.
4. **No inference, no compute.** No NDIF, Colab or local model calls in this study.

## Review trail

- **Round 1** (`codex` / `gpt-6.3-astra`, commit `9e95620`, `revise`).
  - Confirmed: M004 compatibility, all 24 L1 anchors, and all automated checks.
  - Blocking: an entity-repetition shortcut (AUROC 0.995).
  - Also requested: six story coherence fixes, aligning PROGRAM.md with M004's 4-domain discovery
    statistic, and three Level-2 qualifications (Ephialtes, Hook, Moriarty).
  - All four items are addressed in revision 2; see [`report.md`](report.md#what-round-1-found-and-what-changed).
- **Round 2:** pending.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python -m pytest tests/lsx/test_studies_schema.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python scripts/check_claims.py
```
