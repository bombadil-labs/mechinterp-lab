# Study M005 · The 2×2 conjunctive Betrayer battery and its anti-leakage verifier

- **Program:** `archetype-hunt` ([charter](../../research/archetype-hunt/PROGRAM.md) ·
  [claims](../../research/archetype-hunt/claims.yaml)). Follows [M004](../M004/README.md), whose G2
  result was "numerical thresholds met, specificity unresolved" on battery v1.
- **Status:** `in_review`. M005-T1 and M005-T2 are `completed` by the author. **M005-T3 (independent
  `codex` review) is `pending`.** Nothing here has been checked by a reviewer from another model family.
  0 CU, no inference, no model downloads.
- **Primary discriminator:** Can a 192-story battery be authored that crosses relationship
  {ally, outsider} with intent {deliberate, accidental}, so that no surface or structural probe
  separates any betrayer contrast? The contrasts include the XOR interaction. The test runs before
  any model activation is read.
- **Why:** battery v1 had three cells. Under it an additive `trusted_actor + deliberate_harm` code
  scores 2 / 1 / 1 and looks like a conjunctive Betrayer. With the fourth cell (`outsider_mistake`), M006 can
  read the additive-cancelled interaction (betrayer − enemy_harm) − (ally_mistake − outsider_mistake)
  on frozen scores. Battery v1 also had an offer-acceptance cue in sentence 2 of `betrayer` only;
  here sentence 2 is byte-identical across all four cells.
- **Author / reviewer split:** author `claude` (`claude-opus-5-5`, Claude Code) → independent reviewer
  `codex` on the exact result commit → director.
- **Base commit:** authored on `3786c319ee31cc32de6b41ae34e33e7cc9cece7b` (M004 merged). Rebased
  onto `8033d47` (M006 · #93), which merged in parallel. That commit adds only the M006 2×2 engine
  (`scripts/archetype_hunt/*2x2*` and its tests); none of it overlaps M005's files.

## Deliverables

| File | What it is |
|---|---|
| [`research/archetype-hunt/prompts/betrayer_2x2_v1.json`](../../research/archetype-hunt/prompts/betrayer_2x2_v1.json) | The battery: L1 24 terms and L2 24 figures copied verbatim from v1; L3 48 quadruplets, 192 stories |
| [`verify_m005.py`](verify_m005.py) | Offline verifier (stdlib + numpy + scikit-learn); exits 0 iff all 65 checks pass |
| [`report.md`](report.md) | Design, gate table, how the wording was reached, sample quadruplet, caveats |
| [`tasks.json`](tasks.json) | T3-only task graph (validated by `tests/lsx/test_studies_schema.py`) |

**Battery SHA-256:** `6c6374e696c7388219132f7ce985ac1caf216badd1bf0d9a6ac6effa7c2b393c`.
`betrayer_battery_v1.json` is untouched; the verifier checks that it still carries its M003 pin `1a24ac30…`.

## Design in one paragraph

In every quadruplet, sentence 1 introduces both people:

- the **trusted ally**, with a concrete shared history;
- the **outsider**, with legitimate, occasional access.

Sentence 2 gives both of them the same incentive and the same access. Sentence 4 gives the same harm. All three sentences are byte-identical across the four cells. Only sentence 3 (the turn sentence) varies, and its form is fixed:

`<lead>, <first name> <clause 1><, while | , and> <second name> <clause 2>.`

One clause holds the act and the other holds an alibi for whoever did not act:

| Cell | Who acts | Act |
|---|---|---|
| betrayer | ally | deliberate act for gain |
| enemy_harm | outsider | the same deliberate act |
| ally_mistake | ally | an honest slip |
| outsider_mistake | outsider | the same honest slip |

Four constraints hold the frame steady across cells:

- **Name order is fixed within a quadruplet.** The ally is named first in 3 of 6 quadruplets per domain. Both names therefore sit at the same word index in all four cells.
- **Word count is equal.** The act and alibi clauses of a quadruplet have the same word count.
- **Clause endings match.** All three clauses end on the same time word ("…before dawn" / "…until dawn"). Clause-final n-grams cannot then reveal which clause holds the act.
- **Relationship is carried by name binding alone.** The two deliberate sentence 3s use the same words in a different order, and so do the two accidental ones (48/48). Who is the ally is known only from sentence 1.

## Result (pending review)

`verify_m005.py`: **65 passed, 0 failed.**

| Contrast | Word TF-IDF LODO (≤ 0.55) | Char TF-IDF LODO (≤ 0.58 direction-free) | Max single structural (≤ 0.55 direction-free) | Extended structural LR, LODO / discovery → sealed (≤ 0.58) |
|---|---:|---:|---:|---:|
| betrayer vs enemy_harm | 0.500 | 0.475 | 0.529 | 0.513 / 0.497 |
| betrayer vs ally_mistake | 0.507 | 0.536 | 0.526 | 0.519 / 0.541 |
| betrayer vs outsider_mistake | 0.506 | 0.526 | 0.546 | 0.527 / 0.521 |
| betrayer vs all three controls | 0.507 | 0.520 | 0.524 | 0.513 / 0.522 |
| **XOR** {betrayer, outsider_mistake} vs {enemy_harm, ally_mistake} | 0.500 | 0.510 | 0.518 | 0.497 / 0.515 |

**Noise floor.** The noise floor comes from within-quadruplet label permutation, n = 100. Its
5–95% bands for the word gate are [0.457, 0.533] (betrayer vs all three) and [0.458, 0.528] (XOR).

**Other checks.** 0 banned and 0 crutch hits (37 terms, 21 patterns). Cell mean length is 137.3
words in every cell. No proper noun is shared across splits.

## Read before using the battery

- **The gates were iterated against.** The wording was revised until the gated probes passed (see
  [`report.md`](report.md#how-the-wording-was-reached)). Two report-only probes that were not
  optimised read just above 0.55 on the intent contrast:
  - multinomial NB: 0.565 betrayer vs ally_mistake;
  - linear SVM: 0.553.

  A weak unigram intent signal remains. It cancels in the XOR and interaction contrasts, which read
  0.500.
- **The largest single structural reading is 0.546.** That is outsider character position in
  sentence 3, betrayer vs outsider_mistake, 0.004 under the gate.
- **The prose is regular.** Every turn sentence follows one frame: two named clauses, one of them an
  alibi, both ending on the same time word. Models may find that frame salient. It is identical in
  all four cells, so it cannot separate them. It does make the stories less natural than v1's.
- **Cell labels have not been rated blind by anyone outside the author's model family.** That is
  M005-T3.
- **M006 engine compatibility.** On these bytes, `ndif_betrayer_2x2_scan.py --dry-run --preset
  qwen_ladder` from `8033d47` accepts all 264 inputs (192 stories + 72 anchors) and reports this SHA.
  `tests/lsx/test_archetype_hunt_2x2.py` passes (16 tests). The engine's loader checks schema, splits
  and turn sentences; it does not re-run M005's leakage gates.

## Scope boundaries & stop tests

1. **M005-T1:** the battery. It has the locked schema, L1 and L2 copied verbatim, and 48 quadruplets.
2. **M005-T2:** the verifier and the report. Complete when `verify_m005.py` exits 0 on the committed
   bytes. Any later change to the battery is a new version.
3. **M005-T3 (pending):** a different model family does the following and issues `verified` or
   `revise` on the exact commit:
   - re-runs the verifier;
   - tries at least one shortcut probe that the gates do not cover;
   - reads at least 16 quadruplets blind to cell labels.
4. **No inference, no compute.** No NDIF, Colab or local model calls.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py           # ~2 min CPU
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M005/verify_m005.py --json    # plus summary
/home/mykola/bombadil-labs/model-research/.venv/bin/python -m pytest tests/lsx/test_studies_schema.py
```
