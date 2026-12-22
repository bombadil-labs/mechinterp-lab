"""Pin the completed public result index for the pending independent review."""
from package_results import BASE, OUT, PINNED, ROOT, scan, sha, write

HERE = ROOT / "studies/M010"
INDEX = (OUT / "scale_summary.json").relative_to(ROOT).as_posix()
REVIEW = dict(required=True, author_family="codex", reviewer_family="claude", verdict="pending")
TASKS = (
    ("Run the frozen serial Free NDIF scan", "completed", "author", "free_ndif_and_local_shards", [],
     "Archive each outcome, validate shard prefixes and attempt at most one eligible serial retry.",
     "The frozen roster has 607 planned extraction batches before diagnostic singletons, setup checks, skips or retries."),
    ("Package and verify the public study bundle", "completed", "author", "local_replay", ["M010-T1"],
     "Replay public candidate logits, generated verdicts and scalar probe evidence and regenerate the report.",
     "Local CPU only."),
    ("Independently review the exact result commit", "pending", "independent_reviewer", "public_bundle_and_read_only_shards",
     ["M010-T2"], "Independently compare the public model evidence and report with validated private shard replays.",
     "Local CPU and read-only shard audit only."),
)
manifest = dict(
    schema_version=1, study_id="M010", title="Reasoning-unlocked principled betrayal and conjunctive binding",
    program="archetype-hunt", phase_window="Phase 9 pause, free NDIF only",
    status="in_review", verdict="pending", base_commit=BASE, battery_sha256=scan.BATTERY_SHA256,
    discriminator="How do supplied-facts and generated-reasoning conditions affect named broken-trust judgments, and do acted × ally probes survive bystander controls?",
    execution_channel="t3_only",
    constraints=dict(no_chat_workers=True, no_model_downloads=True, max_concurrent_ndif_clients=1,
                     max_seconds_per_attempt=1500, max_model_retries=1, max_colab_cu=0, ndif_usd=0,
                     no_claim_changes=True, no_outreach=True),
    tasks=[],
)
for i, task in enumerate(TASKS, 1):
    title, status, role, access, depends_on, stop_test, notes = task
    audit_files = [f"studies/M010/{name}" for name in
                   ("README.md", "verify.py", "report.md", "tables.py", "package_results.py", "probe_replay.py",
                    "test_audit.py")]
    artifacts = [*PINNED, INDEX] if i == 1 else [INDEX, *audit_files]
    manifest["tasks"].append(dict(
        id=f"M010-T{i}", title=title, status=status, priority="P0", execution_channel="t3_only",
        role=role, access=access, depends_on=depends_on, stop_test=stop_test,
        cost_estimate=dict(colab_cu=0, ndif_usd=0, inference_calls=607 if i == 1 else 0, notes=notes),
        authorization=dict(status="authorized", max_colab_cu=0, authorized_by="MechInterp Lab Director, T3 M010 brief"),
        evidence_pin=dict(base_commit=BASE, artifacts=artifacts,
                          sha256={path: sha(ROOT / path) for path in artifacts}),
        independent_review=REVIEW,
    ))

write(HERE / "tasks.json", manifest)
