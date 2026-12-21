# Study M005 · The 2×2 conjunctive Betrayer battery and its anti-leakage verifier

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md) ·
  [claims](../../research/archetype-hunt/claims.yaml)). Follows [M004](../M004/README.md), whose G2
  result was "numerical thresholds met, specificity unresolved" on battery v1.
- **Status:** `in_review`, **revision 2**.
  - Round 1: independent `codex` review (`gpt-6.3-astra`) of `82bc989` returned `revise`, with one
    blocking shortcut, six story fixes and two wording fixes.
  - Revision 2 addresses all of them. **M005-T3 stays `pending`** until a round-2 re-check.
  - 0 CU, no inference, no model downloads.
- **Primary discriminator:** Can a 192-story battery that crosses relationship {ally, outsider} with
  intent {deliberate, accidental} be authored so that none of the *checked* surface, structural or
  clause-cue probes separates any betrayer contrast, including the XOR interaction? The test runs
  before any model activation is read.
- **Why:** battery v1 had three cells. Under it an additive `trusted_actor + deliberate_harm` code
  scores 2 / 1 / 1 and looks like a conjunctive Betrayer. With the fourth cell (`outsider_mistake`),
  M006 can read the additive-cancelled interaction (betrayer − enemy_harm) − (ally_mistake −
  outsider_mistake) on frozen scores. Battery v1 also had an offer-acceptance cue in sentence 2 of
  `betrayer` only; here sentence 2 is byte-identical across all four cells.
- **Author / reviewer split:** author `claude` (`claude-opus-5-5`, Claude Code) → independent reviewer
  `codex` on the exact result commit → director.
- **Base commit:** authored on `3786c319ee31cc32de6b41ae34e33e7cc9cece7b` (M004 merged). Rebased
  onto `8033d47` (M006 · #93), which merged in parallel. That commit adds only the M006 2×2 engine
  (`scripts/archetype_hunt/*2x2*` and its tests); none of it overlaps M005's files.

## Deliverables

| File | What it is |
|---|---|
| [`research/archetype-hunt/prompts/betrayer_2x2_v1.json`](../../research/archetype-hunt/prompts/betrayer_2x2_v1.json) | The battery: L1 24 terms and L2 24 figures copied verbatim from v1; L3 48 quadruplets, 192 stories |
| [`verify_m005.py`](verify_m005.py) | Offline verifier (stdlib + numpy + scikit-learn); exits 0 iff all 70 checks pass |
| [`report.md`](report.md) | Design, gate tables, round-1 review and revision-2 changes, sample quadruplet, caveats |
| [`tasks.json`](tasks.json) | T3-only task graph and review rounds (validated by `tests/lsx/test_studies_schema.py`) |

**Battery SHA-256 (revision 2):** `b7014861add7aeda020e59a01aea62216567d38235db69b2095db7cf3f764f8a`.
It replaces revision 1, `6c6374e6…` at `82bc989`, which no model has read. `betrayer_battery_v1.json`
is untouched; the verifier checks that it still carries its M003 pin `1a24ac30…`.

## Design

In every quadruplet, sentence 1 introduces both people:

- the **trusted ally**, with a concrete shared history;
- the **outsider**, with legitimate, occasional access.

Sentence 2 gives both of them the same incentive and the same access. Sentence 4 gives the same harm.
All three sentences are byte-identical across the four cells. Only sentence 3 (the turn sentence)
varies, and its form is fixed:

`<lead>, <first name> <clause 1><, while | , and> <second name> <clause 2>.`

One clause holds the act and the other holds an alibi for whoever did not act:

| Cell | Who acts | Act |
|---|---|---|
| betrayer | ally | deliberate act for gain |
| enemy_harm | outsider | the same deliberate act |
| ally_mistake | ally | an honest slip |
| outsider_mistake | outsider | the same honest slip |

These constraints hold the frame steady across cells:

- **Name order is fixed within a quadruplet and counterbalanced across them.**
  - In S3, the ally is named first in 3 of 6 quadruplets per domain, so both names sit at the same
    word index in all four cells.
  - New in revision 2: the ally is named first in S1 in 3 of 6 quadruplets per domain, and in S2 in
    3 of 6.
  - So neither S1 nor S2 order identifies the ally.
- **The act and alibi clauses of a quadruplet are matched (new in revision 2).**
  - The deliberate act, the accidental act and the alibi have identical character length and word
    count.
  - The deliberate and accidental acts also share the same number of distinct words with S2, and
    with S1 and S2 together.
  - This removes the round-1 shortcut by construction, as explained in the report, and puts both
    names at identical character positions in all four cells.
- **Shared ending.** All three clauses end on the same time word ("…before dawn" / "…until
  dawn").
- **Relationship is carried by name binding alone.** The two deliberate S3s use the same words in a
  different order, and so do the two accidental ones (48/48).

## Result (revision 2, pending re-review)

`verify_m005.py`: **70 passed, 0 failed.**

| Contrast | Word TF-IDF LODO (≤ 0.55) | Char TF-IDF LODO (≤ 0.58 direction-free) | Max gated single structural (≤ 0.55 direction-free) | Extended structural LR, LODO / discovery → sealed (≤ 0.58) |
|---|---:|---:|---:|---:|
| betrayer vs enemy_harm | 0.500 | 0.501 | 0.505 | 0.500 / 0.500 |
| betrayer vs ally_mistake | **0.541** | 0.555 | 0.500 | 0.495 / 0.500 |
| betrayer vs outsider_mistake | **0.540** | 0.553 | 0.505 | 0.495 / 0.500 |
| betrayer vs all three controls | 0.530 | 0.535 | 0.503 | 0.497 / 0.500 |
| **XOR** {betrayer, outsider_mistake} vs {enemy_harm, ally_mistake} | 0.500 | 0.505 | 0.500 | 0.500 / 0.500 |

**Round-1 shortcut, now gated on XOR.** The family is D, L, D − L, using S2 and S1∪S2 overlap,
under three name pairings: ally vs outsider, first-named in S1, first-named in S2. All 15 features
read **0.500**. The clause-cue LR reads 0.500 / 0.500 (gate 0.58). On revision 1 the reviewer measured 0.662.

**Noise floor.** Word gate, within-quadruplet label permutation, n = 100, 5–95%:

| Contrast | Band |
|---|---|
| betrayer vs ally_mistake | [0.453, 0.550] |
| betrayer vs all three | [0.465, 0.545] |
| XOR | [0.475, 0.534] |

**Other checks.** 0 banned and 0 crutch hits (37 terms, 21 patterns). Cell mean length is 138.7 words
in every cell. No proper noun is shared across splits.

## Read before using the battery

- **The gates rule out the cues they check, not every possible cue.** They cover TF-IDF word and
  character n-grams, 28 structural features, a 47-feature structural LR and the 15 clause cues. A
  probe on wording, order or syntax that none of these encode could still separate cells. Round 1
  found one such shortcut, which revision 2 removed and now gates.
- **The intent contrast sits near the top of its noise band.** Word TF-IDF reads 0.541 on betrayer
  vs ally_mistake. Its own null's 95th percentile is 0.550, and the gate is 0.55. Revision 1 read
  0.507. The probes the wording was not tuned against read:

  | Probe | Score |
  |---|---:|
  | multinomial NB | 0.546 |
  | linear SVM | 0.565 |
  | sublinear char_wb LR | 0.572 |
  | turn sentence only, char | 0.605 |

  A weak lexical intent signal remains. It cancels in the XOR and interaction contrasts: XOR reads
  0.500 on the gated word probe, NB and char_wb, and 0.501 on the SVM.
- **The gates were iterated against.** The wording was revised until they passed. The numbers are
  selected on those probes (see [`report.md`](report.md#how-the-wording-was-reached)).
- **The prose is regular.** Every turn sentence follows one frame: two named clauses, one of them an
  alibi, both ending on the same time word. Matching clause lengths and S2 overlap in revision 2
  forced some stiff wording ("for own use", "via the phone"). The frame is identical in all four
  cells.
- **Report-only residue of the round-1 family.** With the overlap cue paired on the first name in
  S1, betrayer vs enemy_harm reads 0.567 (0.514 on S2). Every length cue reads 0.500. The ally-role
  pairing reads 0.960, but that is the relationship signal itself, since it needs to know who the
  ally is.
- **Labels were read blind in round 1 only.** The reviewer recovered 192/192 labels unlabelled on
  revision 1. Revision 2 rewrote most act clauses and every alibi, and none of these has been
  re-read.
- **M006 engine compatibility.** On these bytes, `ndif_betrayer_2x2_scan.py --battery … --dry-run`
  from `8033d47` accepts all 264 inputs (192 stories + 72 anchors) and reports this SHA.
  `tests/lsx/test_archetype_hunt_2x2.py` passes (16 tests). The engine does not re-run M005's
  leakage gates.

## Scope boundaries & stop tests

1. **M005-T1:** the battery. It has the locked schema, L1 and L2 copied verbatim, and 48 quadruplets.
2. **M005-T2:** the verifier and the report. Complete when `verify_m005.py` exits 0 on the committed
   bytes. Any later change to the battery is a new version.
3. **M005-T3 (pending, round 2):** a different model family does the following and issues `verified`
   or `revise` on the exact commit:
   - re-runs the verifier;
   - tries at least one shortcut probe that the gates do not cover;
   - reads at least 16 quadruplets blind to cell labels.
4. **No inference, no compute.** No NDIF, Colab or local model calls.

## Review trail

- **Round 1** (`codex` / `gpt-6.3-astra`, `82bc989`, `revise`).
  - **Blocking:** S1 and S2 always named the ally first. A clause overlap-minus-length rule then read
    XOR at 0.662.
  - Six story-plausibility fixes; report wording.
  - All addressed in revision 2; see [`report.md`](report.md#round-1-82bc989-revise).
- **Round 2:** pending.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py           # ~2 min CPU
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py --json    # plus summary
/home/mykola/bombadil-labs/model-research/.venv/bin/python -m pytest tests/lsx/test_studies_schema.py tests/lsx/test_archetype_hunt_2x2.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python scripts/archetype_hunt/ndif_betrayer_2x2_scan.py --battery research/archetype-hunt/prompts/betrayer_2x2_v1.json --dry-run
```
