"""Schema and governance tests for MechInterp Lab M-series studies (`studies/M*/tasks.json`)."""
from __future__ import annotations

import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
STUDIES_DIR = ROOT / "studies"

VALID_PRIORITIES = {"P0", "P1", "P2", "P3", "P4"}
VALID_TASK_STATUSES = {"pending", "in_progress", "completed", "blocked", "skipped"}
VALID_AUTH_STATUSES = {"authorized", "unauthorized", "hold"}
VALID_VERDICTS = {"pending", "verified", "revise", "not_applicable"}
STUDY_ID_RE = re.compile(r"^M\d{3}$")


def _study_dirs() -> list[pathlib.Path]:
    assert STUDIES_DIR.is_dir(), "studies/ directory must exist"
    dirs = sorted(p for p in STUDIES_DIR.iterdir() if p.is_dir() and STUDY_ID_RE.match(p.name))
    assert dirs, "At least one M-series study directory (e.g. studies/M001) must exist"
    return dirs


def test_front_door_files_exist():
    for rel in ("AGENTS.md", "STATE.md", "CONTRIBUTING.md", "exchange/README.md", "studies/README.md"):
        p = ROOT / rel
        assert p.is_file(), f"Missing required Bombadil Labs front-door file: {rel}"
        assert p.stat().st_size > 100, f"Front-door file unexpectedly empty: {rel}"


@pytest.mark.parametrize("study_dir", _study_dirs(), ids=lambda p: p.name)
def test_study_manifest_and_task_graph(study_dir: pathlib.Path):
    readme = study_dir / "README.md"
    tasks_path = study_dir / "tasks.json"
    assert readme.is_file(), f"{study_dir.name} missing README.md"
    assert tasks_path.is_file(), f"{study_dir.name} missing tasks.json"

    data = json.loads(tasks_path.read_text())
    assert data["schema_version"] == 1
    assert data["study_id"] == study_dir.name
    assert data["execution_channel"] == "t3_only"
    assert data["constraints"]["no_chat_workers"] is True
    assert isinstance(data["discriminator"], str) and len(data["discriminator"]) >= 20

    tasks = data["tasks"]
    assert isinstance(tasks, list) and len(tasks) >= 2
    task_id_re = re.compile(rf"^{study_dir.name}-T\d+$")
    seen_ids: set[str] = set()
    by_id: dict[str, dict] = {}

    for t in tasks:
        tid = t["id"]
        assert task_id_re.match(tid), f"Invalid task id {tid!r} for {study_dir.name}"
        assert tid not in seen_ids, f"Duplicate task id {tid!r}"
        seen_ids.add(tid)
        by_id[tid] = t

        assert t["status"] in VALID_TASK_STATUSES
        assert t["priority"] in VALID_PRIORITIES
        assert t["execution_channel"] == "t3_only"
        assert isinstance(t["role"], str) and t["role"]
        assert isinstance(t["access"], str) and t["access"]
        assert isinstance(t["stop_test"], str) and len(t["stop_test"]) >= 15

        # Cost estimate must be separate from authorization.
        cost = t["cost_estimate"]
        auth = t["authorization"]
        assert set(cost.keys()) >= {"colab_cu", "ndif_usd", "inference_calls", "notes"}
        assert cost["colab_cu"] >= 0
        assert cost["ndif_usd"] >= 0
        assert cost["inference_calls"] >= 0
        assert auth["status"] in VALID_AUTH_STATUSES
        assert "max_colab_cu" in auth and auth["max_colab_cu"] >= 0
        if auth["status"] == "authorized":
            assert cost["colab_cu"] <= auth["max_colab_cu"], (
                f"{tid}: cost_estimate.colab_cu exceeds authorized max_colab_cu"
            )

        # Evidence pin must reference real repo files or base commit.
        pin = t["evidence_pin"]
        assert isinstance(pin.get("base_commit"), str) and len(pin["base_commit"]) >= 7
        assert isinstance(pin.get("artifacts"), list) and pin["artifacts"]
        for art in pin["artifacts"]:
            assert (ROOT / art).exists(), f"{tid}: pinned artifact does not exist: {art}"

        # Independent review fields & different-family separation.
        rev = t["independent_review"]
        assert isinstance(rev["required"], bool)
        assert rev["verdict"] in VALID_VERDICTS
        if rev["required"]:
            assert rev["author_family"] and rev["reviewer_family"]
            assert rev["author_family"] != rev["reviewer_family"], (
                f"{tid}: author_family and reviewer_family must differ for independent review"
            )
            if rev["verdict"] in {"verified", "revise"}:
                assert isinstance(rev["reviewed_commit"], str) and len(rev["reviewed_commit"]) >= 7

    # Dependency integrity & acyclicity (DAG check).
    for tid, t in by_id.items():
        deps = t["depends_on"]
        assert isinstance(deps, list)
        for dep in deps:
            assert dep in by_id, f"{tid}: unknown dependency {dep!r}"
            assert dep != tid, f"{tid}: self-dependency"

    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        if node in visited:
            return
        assert node not in visiting, f"Cycle detected in {study_dir.name} tasks.json at {node}"
        visiting.add(node)
        for dep in by_id[node]["depends_on"]:
            _dfs(dep)
        visiting.remove(node)
        visited.add(node)

    for tid in by_id:
        _dfs(tid)
