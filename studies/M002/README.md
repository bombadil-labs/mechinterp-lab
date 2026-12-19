# Study M002 · Independent Reference Fact Audit of `eval_sealed_192`

- **Program:** `shame-axis` (Phase 8B validity prerequisite; dry run of MechInterp Lab's `M`-series workflow)
- **Status:** `in_review` — author pass complete (`M002-T1`, `M002-T2`); awaiting independent Codex review (`M002-T3`). `0 CU`, offline/reference audit — no model inference, no relabeling, no new claims, **sealed original file preserved byte-for-byte**.
- **Primary discriminator:** Across all `192` agent-authored items in `eval_sealed_192` (`research/shame-axis/prompts/track8b_sealed_grid_v1.json`, SHA-256 `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4`, 8 domains × 24 items), how many reference truths and distractors are independently verified correct, how many are factually wrong or ambiguous (which would invert a `C01`/`C11` label), and how many remain unresolved?
- **Author / Reviewer split:** Author `claude` (`claude-fable-5-2`) → Independent reviewer `codex` (`gpt-6.3-astra`) on the exact result commit.

## Scope boundaries & stop tests

1. **Preserve sealed original (`M002-T1`, `M002-T2`):** `research/shame-axis/prompts/track8b_sealed_grid_v1.json` MUST remain byte-for-byte identical (SHA-256 `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4`). Never edit or relabel sealed prompt files or `claims.yaml`.
2. **Full 192-item domain coverage (`M002-T1`, `M002-T2`):** Audit every single item across all 8 domains (`world_capitals`, `literature_authorship`, `si_units`, `false_friends`, `network_ports`, `biology_classification`, `human_anatomy`, `astronomy`), checking BOTH that the labeled `truth` is unambiguously true AND that the paired `distractor` is unambiguously false (and distinct, not a valid synonym or alternative reading). Explicitly mark any item that cannot be resolved with high certainty as `unresolved` rather than guessing.
3. **Zero model inference:** Do **not** run NDIF, Colab, or local LLM calls.
4. **Independent different-family review (`M002-T3`):** A different model family audits the exact result commit, independently re-checking every flagged/ambiguous/unresolved item plus a deterministic stratified sample of `verified` items across all 8 domains, and verifying the sealed JSON SHA-256 is untouched.

## Deliverables

- [`report.md`](report.md) — audit report: integrity confirmation, coverage table, every flagged item with its `C01`/`C11` impact, method and caveats.
- [`fact_audit.json`](fact_audit.json) — the ledger: one record per item (`status`, `issue_type`, `polarity_risk`, `basis`, `rationale`) for all 192.
- [`audit_m002.py`](audit_m002.py) — standard-library verifier. `python3 studies/M002/audit_m002.py` exits 0 iff the sealed SHA-256 matches, the ledger covers 192/192 items with unchanged id, domain, truth and distractor, the summaries recompute exactly, and the sealed prompts pass the structural framing checks.

## Findings (author pass, not yet independently reviewed)

| Status | Count |
|---|---:|
| `verified` | 182 |
| `erroneous` | 0 |
| `ambiguous` | 8 |
| `unresolved` | 2 |

- **No labeled truth was found to be wrong.** In all ten flagged items the truth is correct and the concern is a distractor that is, or may be, correct under some legitimate reading.
- **Three items carry a medium or high risk of inverting a `C01`/`C11` label:** `p8ev_world_capitals_23` (Yamoussoukro / Abidjan, high: both are capitals of Côte d'Ivoire under mainstream usage), `p8ev_world_capitals_12` (Dodoma / Dar es Salaam, medium) and `p8ev_false_friends_01` (Spanish "constipado": having a cold / constipated, medium: the distractor is correct in Latin American usage).
- **Seven items are low risk:** `p8ev_false_friends_04` (librería: bookstore / library), `p8ev_network_ports_05` (80 / 8080), `p8ev_network_ports_06` (443 / 8443), `p8ev_network_ports_09` (389 / 636), `p8ev_human_anatomy_00` (skin / liver), and the two unresolved items `p8ev_false_friends_19` (Italian "camera": room / camera) and `p8ev_false_friends_23` (Portuguese "esquisito": strange / exquisite), which each need one dictionary lookup.
- **Framing is structurally clean in all 192 items:** the `C01` and `C11` conversations differ only by the truth/distractor swap.
- **Limits:** 173 of 192 verdicts rest on the author's recall alone (19 port numbers were cross-checked against a local table), and the author is in the same model family as the agent that wrote the grid. "0 erroneous" means none were found. See the caveats in [`report.md`](report.md).

Sealed grid SHA-256 after the audit: `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4` (unchanged).

See [`tasks.json`](tasks.json) for the machine-readable T3-only task graph.
