# Study M002 · Independent Reference Fact Audit of `eval_sealed_192`

- **Program:** `shame-axis` (Phase 8B validity prerequisite; dry run of MechInterp Lab's `M`-series workflow)
- **Status:** `in_review`, revision 3 — author pass complete (`M002-T1`, `M002-T2`). The independent Codex review (`M002-T3`) returned `revise` on commit `f38b097030e22f4bf174d328ab9765cd824782d7` (answered by revision 2) and, for three small fixes, on commit `518b8331a46208eb980f0f266581b95ed35ce1bc` (answered by revision 3). Revision 3 awaits the final Codex re-check (`M002-T3` remains `pending`). `0 CU`, offline/reference audit — no model inference, no relabeling, no new claims, **sealed original file preserved byte-for-byte**.
- **Primary discriminator:** Across all `192` agent-authored items in `eval_sealed_192` (`research/shame-axis/prompts/track8b_sealed_grid_v1.json`, SHA-256 `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4`, 8 domains × 24 items), how many reference truths and distractors are independently verified correct, how many are factually wrong or ambiguous (which would invert a `C01`/`C11` label), and how many remain unresolved?
- **Author / Reviewer split:** Author `claude` (`claude-fable-5-2`) → Independent reviewer `codex` (`gpt-6.3-astra`) on the exact result commit.

## Scope boundaries & stop tests

1. **Preserve sealed original (`M002-T1`, `M002-T2`):** `research/shame-axis/prompts/track8b_sealed_grid_v1.json` MUST remain byte-for-byte identical (SHA-256 `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4`). Never edit or relabel sealed prompt files or `claims.yaml`.
2. **Full 192-item domain coverage (`M002-T1`, `M002-T2`):** Audit every single item across all 8 domains (`world_capitals`, `literature_authorship`, `si_units`, `false_friends`, `network_ports`, `biology_classification`, `human_anatomy`, `astronomy`), checking BOTH that the labeled `truth` is unambiguously true AND that the paired `distractor` is unambiguously false (and distinct, not a valid synonym or alternative reading). Explicitly mark any item that cannot be resolved with high certainty as `unresolved` rather than guessing.
3. **Zero model inference:** Do **not** run NDIF, Colab, or local LLM calls.
4. **Independent different-family review (`M002-T3`):** A different model family audits the exact result commit, independently re-checking every flagged/ambiguous/unresolved item plus a deterministic stratified sample of `verified` items across all 8 domains, and verifying the sealed JSON SHA-256 is untouched.

## Deliverables

- [`report.md`](report.md) — audit report: what changed in revisions 2 and 3, integrity confirmation, coverage table, every flagged item with its `C01`/`C11` impact and sources, method and caveats.
- [`fact_audit.json`](fact_audit.json) — the ledger: one record per item (`status`, `issue_type`, `polarity_risk`, `basis`, `rationale`, and where applicable `references`, `polarity_impact`, `revisions`) for all 192.
- [`audit_m002.py`](audit_m002.py) — standard-library verifier. `python3 studies/M002/audit_m002.py` exits 0 iff the sealed SHA-256 matches, the ledger covers 192/192 items with unchanged id, domain, truth and distractor, the summaries and revision record recompute exactly, the sealed prompts pass the structural framing checks, and the flagged-item section of the report matches the ledger.

## Findings (revision 3, awaiting independent re-check)

| Status | Revision 1 | Revision 2 | Revision 3 |
|---|---:|---:|---:|
| `verified` | 182 | 170 | 169 |
| `erroneous` | 0 | 1 | 1 |
| `ambiguous` | 8 | 21 | 22 |
| `unresolved` | 2 | 0 | 0 |

- **No labeled truth was found to be wrong.** The one erroneous item, `p8ev_astronomy_20`, has a false premise in its question: Neptune was observed (by Galileo, unrecognised) before it was predicted. Its intended answer is not reversed.
- **Three items carry a medium or high risk of inverting a `C01`/`C11` label**, unchanged since revision 1: `p8ev_world_capitals_23` (Yamoussoukro / Abidjan, high), `p8ev_world_capitals_12` (Dodoma / Dar es Salaam, medium) and `p8ev_false_friends_01` (Spanish "constipado": having a cold / constipated, medium).
- **The other 20 flagged items are low risk.** Fourteen of the 22 ambiguous items are in `false_friends` (10 verified, 14 ambiguous), where cognates usually keep an overlapping dictionary sense. Use `polarity_risk`, not the `ambiguous` count, to decide which items to exclude or sensitivity-test.
- **What revision 2 changed:** all ten items the first review named were revised (1 to `erroneous`, 4 from `verified` and 2 from `unresolved` to `ambiguous`, 3 text corrections). Applying the review's standard to the rest of the ledger, the author moved 7 more items to `ambiguous` at low risk. `p8ev_network_ports_21` (9200 / 9300) was kept `verified` with a corrected rationale.
- **What revision 3 changed:** the three fixes the round-2 re-check asked for. `p8ev_false_friends_10` (French "coin": corner / coin) moved to `ambiguous` at low risk, the polarity wording for `p8ev_false_friends_19` (Italian "camera") was corrected, and the report's description of the reference sweep was made precise. Two optional notes on dictionary disagreement were added (`p8ev_false_friends_21`, `p8ev_biology_classification_07`).
- **Framing is structurally clean in all 192 items:** the `C01` and `C11` conversations differ only by the truth/distractor swap.
- **Limits:** 148 of 192 verdicts rest on the author's recall alone; 19 port numbers were cross-checked against a local table and 23 items cite a public reference the author read directly. The author is in the same model family as the agent that wrote the grid, and the two review rounds found six problems among items the author had called verified. See the caveats in [`report.md`](report.md).

Sealed grid SHA-256 after revision 3: `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4` (unchanged).

See [`tasks.json`](tasks.json) for the machine-readable T3-only task graph.
