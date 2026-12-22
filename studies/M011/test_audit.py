"""Regressions for archive-specific review and replay checks."""
from copy import deepcopy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_results import HERE, OUT, read, retryable, scan
from verify import check_chronology, check_generation, check_manifest, verify


@pytest.fixture(scope="module")
def bundle():
    index = read(OUT / "scale_summary.json")
    return index, {repo: read(OUT / pin["file"]) for repo, pin in index["models"].items()}


def test_offline_public_bundle():
    verify()


def test_rejects_out_of_order_invocations(bundle):
    index, models = bundle
    altered = deepcopy(index)
    altered["invocations"].reverse()
    with pytest.raises(AssertionError):
        check_chronology(altered, models)


def test_rejects_unverified_review_verdict(bundle):
    index, _ = bundle
    tasks = read(HERE / "tasks.json")
    tasks["tasks"][2]["independent_review"]["verdict"] = "pending"
    with pytest.raises(AssertionError):
        check_manifest(index, tasks)


@pytest.mark.parametrize("status,shards,errors,expected", [
    ("timeout", [], {}, False),
    ("timeout", [{"file": "00000.json"}], {}, True),
    ("partial", [{"file": "00000.npz"}], {}, True),
    ("failed", [{"file": "00000.npz"}], {"model": "Remote CUDA out of memory"}, True),
    ("failed", [{"file": "00000.npz"}], {"model": "NDIF authentication error"}, False),
    ("complete", [{"file": "00000.npz"}], {}, False),
])
def test_retry_requires_a_validated_prefix(status, shards, errors, expected):
    attempt = dict(status=status, errors=errors, passes={"pass": {"shards": shards}})
    assert retryable(attempt) is expected


def test_rejects_changed_parser_result(bundle):
    _, models = bundle
    item = next(attempt["passes"][scan.SEALED] for model in models.values()
                for attempt in model["attempts"].values()
                if attempt["passes"].get(scan.SEALED, {}).get("records"))
    changed = deepcopy(item)
    row = changed["records"][0]
    row["lenient_answer"] = "No" if row["lenient_answer"] == "Yes" else "Yes"
    with pytest.raises(AssertionError):
        check_generation(changed)
