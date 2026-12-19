# M-series studies · MechInterp Lab

Atomic studies under `studies/M<NNN>/` are the execution unit underneath MechInterp Lab's enduring research lines (`research/shame-axis`, `research/narrative`, `research/relational-posture`). Phases remain budget and reporting windows; each `M`-series study isolates **one primary discriminator**.

## Layout

Each study directory `studies/M<NNN>/` contains:
- `README.md` — plain-English study brief, discriminator, evidence pins, scope boundaries, and results/verdict summary.
- `tasks.json` — machine-readable T3-only task graph validated by `tests/lsx/test_studies_schema.py`.
- Optional compact analysis scripts/reports/JSONs committed after execution (never raw caches or model weights).

## Machine-readable task contract (`tasks.json`)

Every task inside `tasks.json` must declare:
- `id`: stable ID (`M001-T1`, `M001-T2`, …)
- `title`: concise imperative task description
- `status`: `pending` | `in_progress` | `completed` | `blocked` | `skipped`
- `priority`: `P0` | `P1` | `P2` | `P3` | `P4`
- `depends_on`: list of upstream task IDs in the same study (must form a DAG)
- `execution_channel`: `"t3_only"` (no Chat/Dispatch worker assignment)
- `role`: e.g. `author` | `independent_reviewer` | `director_gate`
- `access`: explicit scope (`read_only_committed_artifacts`, `write_study_artifacts`, etc.)
- `cost_estimate`: explicit resource estimate (`colab_cu`, `ndif_usd`, `inference_calls`, `notes`) — strictly separate from authorization
- `authorization`: `{status: "authorized" | "unauthorized" | "hold", authorized_by, max_colab_cu, notes}`
- `stop_test`: concrete condition that ends or halts the task (including accepting a precise evidence gap)
- `evidence_pin`: pinned git commit SHA and/or SHA-256 artifact hashes the task operates on
- `independent_review`: `{required, author_family, reviewer_family, reviewed_commit, verdict}` where `verdict` is `pending` | `verified` | `revise` | `not_applicable` and `reviewer_family != author_family` whenever `verdict` is terminal on a required review.
