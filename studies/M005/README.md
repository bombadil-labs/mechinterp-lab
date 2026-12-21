# Study M005 · The 2×2 conjunctive Betrayer battery and its anti-leakage verifier

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md) ·
  [claims](../../research/archetype-hunt/claims.yaml)). Follows [M004](../M004/README.md), whose G2
  result was "numerical thresholds met, specificity unresolved" on battery v1.
- **Status:** `in_review`, **revision 3**.
  - Round 1: independent `codex` review (`gpt-6.3-astra`) of `82bc989` returned `revise`, with one
    blocking shortcut, six story fixes and two wording fixes. Revision 2 (`dc8a2ba`) addressed them.
  - Round 2: the `codex` re-check of `dc8a2ba` returned `revise`, with one blocking shortcut (S1
    grammar × clause articles / `-ed` words, XOR 0.6025), six story repairs and two report
    corrections. Revision 3 addresses all of them.
  - **M005-T3 stays `pending`** until a round-3 re-check.
  - 0 CU, no inference, no model downloads.
- **Primary discriminator:** Can a 192-story battery that crosses relationship {ally, outsider} with
  intent {deliberate, accidental} be authored so that none of the *checked* surface, structural or
  clause-cue or clause-grammar probes separates any betrayer contrast, including the XOR interaction? The test runs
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
| [`verify_m005.py`](verify_m005.py) | Offline verifier (stdlib + numpy + scikit-learn); exits 0 iff all 74 checks pass |
| [`report.md`](report.md) | Design, why the clause matching cancels XOR shortcuts, gate tables, round-1 and round-2 reviews and what each revision changed, sample quadruplet, caveats |
| [`tasks.json`](tasks.json) | T3-only task graph and review rounds (validated by `tests/lsx/test_studies_schema.py`) |

**Battery SHA-256 (revision 3):** `acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3`.
It replaces revision 2 (`b7014861…`, `dc8a2ba`) and revision 1 (`6c6374e6…`, `82bc989`), which no
model has read. `betrayer_battery_v1.json`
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
- **S1 grammar is matched (new in revision 3).** In every quadruplet both full names in S1 take the
  same next word: `had` in 24 quadruplets and `was` in 24, 3 of 6 of each per domain. So the verb
  after a name no longer identifies the ally.
- **The act and alibi clauses of a quadruplet are matched.**
  - The deliberate act, the accidental act and the alibi have identical character length and word
    count (revision 2).
  - The deliberate and accidental acts share the same number of distinct words with S2, and with
    S1 and S2 together (revision 2).
  - They also have the same number of articles and of words ending in `-ed` (revision 3).
  - Any clause feature equal between the deliberate and accidental acts reads exactly 0.500 on XOR,
    under any rule for pairing the names; the report explains why. This removes both review
    rounds' shortcuts by construction. It also puts both names at identical character positions in
    all four cells. The clause-length difference is constant within each quadruplet, but not zero,
    because the two names differ in length.
- **Shared ending.** All three clauses end on the same time word ("…before dawn" / "…until
  dawn").
- **Relationship is carried by name binding alone.** The two deliberate S3s use the same words in a
  different order, and so do the two accidental ones (48/48).

## Result (revision 3, pending re-review)

`verify_m005.py`: **74 passed, 0 failed.**

| Contrast | Word TF-IDF LODO (≤ 0.55) | Char TF-IDF LODO, direction-free (≤ 0.58) | Max gated single structural, direction-free (≤ 0.55) | Extended structural LR, direction-free, LODO / discovery → sealed (≤ 0.58) |
|---|---:|---:|---:|---:|
| betrayer vs enemy_harm | 0.500 | 0.520 | 0.508 | 0.500 / 0.500 |
| betrayer vs ally_mistake | 0.506 | 0.532 | 0.500 | 0.501 / 0.500 |
| betrayer vs outsider_mistake | 0.508 | 0.532 | 0.508 | 0.501 / 0.500 |
| betrayer vs all three controls | 0.508 | 0.518 | 0.506 | 0.501 / 0.500 |
| **XOR** {betrayer, outsider_mistake} vs {enemy_harm, ally_mistake} | 0.500 | 0.506 | 0.500 | 0.500 / 0.500 |

Revision 2's report put the LR's raw 0.495 / 0.497 under a direction-free heading; direction-free
they were 0.505 / 0.503. This table and the report now give direction-free values, and the report
also shows raw.

**Review shortcuts, now gated on XOR.**

| Family | Pairings | Reading |
|---|---|---|
| Round 1: D2, D12, L, D − L (15 features) | ally vs outsider; first in S1; first in S2 | **0.500** (all 15) |
| Round 2: articles, `-ed` words, F = articles − `-ed` (9 features) | the same three | **0.500** (all 9) |
| Clause-cue LR (11 features) | — | **0.500 / 0.500** |
| Word after each full name in S1, ally vs outsider | — | **0.500** (same word in 48/48) |

On revision 1 the reviewer measured 0.662; on revision 2, 0.6025.

**Noise floor.** Word gate, within-quadruplet label permutation, n = 100, 5–95%:

| Contrast | Band |
|---|---|
| betrayer vs ally_mistake | [0.452, 0.556] |
| betrayer vs all three | [0.470, 0.529] |
| XOR | [0.472, 0.527] |

**Other checks.** 0 banned and 0 crutch hits (37 terms, 21 patterns). Cell mean length is 141.0 words
in every cell. No proper noun is shared across splits.

## Read before using the battery

- **The gates rule out the cues they check, not every possible cue.** They cover:
  - TF-IDF word and character n-grams;
  - 28 structural features and a 47-feature structural LR;
  - 24 clause cues and their LR;
  - the S1 next word.

  A probe on wording, order or syntax that none of these encode could still separate cells. Each
  review round has found one such shortcut so far, and each is now removed and gated.
- **XOR is immune by construction only for matched clause features.** Those are length, S2 and
  S1∪S2 overlap, articles and `-ed` words. For those, any name pairing reads 0.500.
- **The relationship contrast keeps some report-only text cues.** S1 still differs in meaning
  between ally and outsider; that is the manipulation. The ally often "had been" someone's partner.
  Pairing on that second word gives act-vs-alibi overlap 0.583 and grammar 0.581 on betrayer vs
  enemy_harm. Both read exactly 0.500 on XOR. The ally-role pairing reads 0.959 on overlap, but that
  is the relationship signal itself, since it needs to know who the ally is.
- **The intent contrast now sits mid-band.** Word TF-IDF reads 0.506 on betrayer vs ally_mistake,
  against a null band of [0.452, 0.556]; revision 2 read 0.541. The probes the wording was not tuned
  against read:

  | Probe | Score |
  |---|---:|
  | multinomial NB | 0.515 |
  | linear SVM | 0.562 |
  | sublinear char_wb LR | 0.539 |
  | turn sentence only, char | 0.541 |

  A weak lexical intent signal may remain. It cancels in the XOR and interaction contrasts: XOR
  reads 0.500 on the gated word probe, NB and char_wb, and 0.501 on the SVM.
- **The gates were iterated against.** The wording was revised until they passed, so the numbers
  are selected on those probes (see [`report.md`](report.md#how-the-wording-was-reached)).
- **The prose is regular.** Every turn sentence follows one frame: two named clauses, one of them an
  alibi, both ending on the same time word. Matching length, overlap, articles and `-ed` words
  forced some stiff wording, such as "for own use", "via the phone" and "carted the ledger". The
  frame is identical in all four cells.
- **Labels were read blind on revisions 1 and 2 only.** Revision 3 rewrote all 48 S1s and sentence
  3 in 45 quadruplets, and none of these has been re-read.
- **M006 engine compatibility.** On these bytes, `ndif_betrayer_2x2_scan.py --battery … --dry-run`
  from `8033d47` accepts all 264 inputs (192 stories + 72 anchors) and reports this SHA.
  `tests/lsx/test_archetype_hunt_2x2.py` passes. The engine does not re-run M005's leakage gates.

## Scope boundaries & stop tests

1. **M005-T1:** the battery. It has the locked schema, L1 and L2 copied verbatim, and 48 quadruplets.
2. **M005-T2:** the verifier and the report. Complete when `verify_m005.py` exits 0 on the committed
   bytes. Any later change to the battery is a new version.
3. **M005-T3 (pending, round 3):** a different model family does the following and issues `verified`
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
- **Round 2** (`codex`, `dc8a2ba`, `revise`).
  - **Blocking:** S1 gave the ally `had` (48/48) and the outsider `was` (47/48). A clause score
    f = articles − `-ed` words then read XOR at 0.6025 when paired on the `had` subject.
  - Six story repairs: hospital_er_02, sports_team_01, culinary_kitchen_04, corporate_board_01,
    maritime_port_00, family_business_01.
  - Two report corrections: L is constant within a quadruplet, not zero; the LR table labelled raw
    values as direction-free.
  - All addressed in revision 3; see [`report.md`](report.md#round-2-dc8a2ba-revise).
- **Round 3:** pending.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py           # ~2 min CPU
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py --json    # plus summary
/home/mykola/bombadil-labs/model-research/.venv/bin/python -m pytest tests/lsx/test_studies_schema.py tests/lsx/test_archetype_hunt_2x2.py
/home/mykola/bombadil-labs/model-research/.venv/bin/python scripts/archetype_hunt/ndif_betrayer_2x2_scan.py --battery research/archetype-hunt/prompts/betrayer_2x2_v1.json --dry-run
```
