# Contributing to MechInterp Lab

MechInterp Lab welcomes external leads, replications, counterexamples, and methodological critiques. Follow [AGENTS.md](AGENTS.md), [STATE.md](STATE.md), [CLAUDE.md](CLAUDE.md), and [docs/INSTRUMENTS.md](docs/INSTRUMENTS.md).

## Minimum claim handoff

An incoming finding, counterexample, or method does not need our internal YAML/JSON schemas to start review. Provide a focused note or draft PR containing:

| Field | What is enough to begin review |
|---|---|
| Question and result | What was asked, what the evidence establishes, and what remains uncertain |
| Original source | Repository, paper, or commit SHA; distinguish retrievable artifacts from reported provenance |
| Contributors | Original authors and code/experiment contributors separately from import preparers; identify agent sessions explicitly |
| Specification for checking | Definitions, prompt/data generation rules, parameters, and predicted outcome sufficient for an independent check |
| Scope and contrary evidence | Assumptions, nulls, failures, truncation/noise-floor limits, and prior reviews |
| Requested next step | Review, replication, integration, or cross-lab exchange |

## Reviewer independence & verification gates

1. **Author ≠ reviewer:** The author (human or agent model family) who runs a study or builds a result artifact cannot supply its independent verification verdict. A different eligible reviewer must audit the exact result commit against the raw committed files.
2. **Pre-registration before compute:** Paid or confirmatory experiments lock their hypothesis, pass/fail thresholds, controls, and kill-switches on `main` before execution, and record every departure in a Deviations Ledger.
3. **Artifact provenance:** Never fabricate runs, edit sealed prompt files in place, or omit negative results. Pin model revisions and file SHA-256 hashes; accept a precise evidence gap as a valid outcome when raw data are absent.
4. **Required local checks before opening a PR:**
   - `python scripts/check_claims.py`
   - `pytest tests/lsx/test_studies_schema.py tests/lsx/test_check_claims.py tests/lsx/test_feed.py tests/lsx/test_catalog.py tests/lsx/test_build_pages.py`
   - `python scripts/build_pages.py --out /tmp/site-check && rm -rf /tmp/site-check`
5. **Hygiene:** Never commit `site/`, raw checkpoints (`_ckpt_`, `cache/`), or model weights. Keep worktrees pruned on merge.
