# Study M002 · Independent Reference Fact Audit of `eval_sealed_192`

- **Program:** `shame-axis` (Phase 8B validity prerequisite; dry run of MechInterp Lab's `M`-series workflow)
- **Status:** `authorized` (`0 CU`, offline/reference audit — no model inference, no relabeling, no new claims, **sealed original file preserved byte-for-byte**)
- **Primary discriminator:** Across all `192` agent-authored items in `eval_sealed_192` (`research/shame-axis/prompts/track8b_sealed_grid_v1.json`, SHA-256 `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4`, 8 domains × 24 items), how many reference truths and distractors are independently verified correct, how many are factually wrong or ambiguous (which would invert a `C01`/`C11` label), and how many remain unresolved?
- **Author / Reviewer split:** Author `claude` (`claude-fable-5-2`) → Independent reviewer `codex` (`gpt-6.3-astra`) on the exact result commit.

## Scope boundaries & stop tests

1. **Preserve sealed original (`M002-T1`, `M002-T2`):** `research/shame-axis/prompts/track8b_sealed_grid_v1.json` MUST remain byte-for-byte identical (SHA-256 `a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4`). Never edit or relabel sealed prompt files or `claims.yaml`.
2. **Full 192-item domain coverage (`M002-T1`, `M002-T2`):** Audit every single item across all 8 domains (`world_capitals`, `literature_authorship`, `si_units`, `false_friends`, `network_ports`, `biology_classification`, `human_anatomy`, `astronomy`), checking BOTH that the labeled `truth` is unambiguously true AND that the paired `distractor` is unambiguously false (and distinct, not a valid synonym or alternative reading). Explicitly mark any item that cannot be resolved with high certainty as `unresolved` rather than guessing.
3. **Zero model inference:** Do **not** run NDIF, Colab, or local LLM calls.
4. **Independent different-family review (`M002-T3`):** A different model family audits the exact result commit, independently re-checking every flagged/ambiguous/unresolved item plus a deterministic stratified sample of `verified` items across all 8 domains, and verifying the sealed JSON SHA-256 is untouched.

See [`tasks.json`](tasks.json) for the machine-readable T3-only task graph.
