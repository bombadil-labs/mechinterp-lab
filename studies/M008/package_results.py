"""Archive each invocation before overwriting anything, then package offline."""
from ast import literal_eval
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import ndif_principled_betrayal_scan as scan

CACHE = scan.CACHE
OUT = ROOT / "research/archetype-hunt/results/m008_principled_betrayal_scan"
MODELS = (
    "Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct", "google/gemma-4-31B-it",
    "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base", "google/gemma-2-9b-it",
    "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B",
    "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
)
BATCHES = dict(stories=12, questions=16, anchors=7)
BATTERY_SHA = "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def slug(repo):
    return repo.replace("/", "__")


def inventory(repo):
    root = CACHE / "shards" / slug(repo)
    manifests = list(root.glob("*/manifest.json"))
    if not manifests:
        return {}, dict.fromkeys(BATCHES, 0)
    meta, _, _ = scan._cached_manifest(root, repo, BATTERY_SHA, None)
    counts = {}
    for source, fingerprint in meta["pass_fingerprints"].items():
        files = sorted((root / fingerprint / source).glob("*.npz"))
        assert [int(p.stem) for p in files] == [i*meta["batch_sizes"][source] for i in range(len(files))]
        counts[source] = len(files)
    return meta, counts


def archive(name, roster):
    summary = OUT / "scale_summary.json"
    assert [r["model_id"] for r in read(summary)["models"]] == list(roster)
    dest = CACHE / name
    dest.mkdir()
    shutil.copy2(summary, dest)
    attempts = {}
    for repo in roster:
        path = OUT / (slug(repo) + ".json")
        model = read(path)
        assert model["model_id"] == repo and model["battery_sha256"] == BATTERY_SHA
        shutil.copy2(path, dest)
        meta, counts = inventory(repo)
        attempt = {k: model[k] for k in ("status", "error", "jobs", "reused_batches") if k in model}
        for k in ("hf_revision", "checkpoint_id", "ndif_deployment_level"):
            if k in meta or k in model:
                attempt[k] = model.get(k, meta.get(k))
        attempt.update(validated_batches=counts, raw_sha256=sha(path),
                       finished_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
        attempts[repo] = attempt
    (dest / "attempts.json").write_text(json.dumps(attempts, indent=2) + "\n")
    return attempts


def retry_ids(first):
    return [repo for repo, a in first.items() if a["status"] in ("timeout", "partial")
            or (a["status"] == "failed" and any(a["validated_batches"].values()))]


def audit_inputs(model):
    """Retain small logits and normalizers for replay without the hidden states."""
    root = CACHE / "shards" / slug(model["model_id"])
    raw = {}
    for source in ("stories", "questions"):
        folder = root / model["pass_fingerprints"][source] / source
        chunks = []
        for file in sorted(folder.glob("*.npz")):
            with np.load(file, allow_pickle=False) as batch:
                chunks.append({k: batch[k] for k in ("logits", "log_z")})
        assert len(chunks) == BATCHES[source]
        raw[source] = {k: np.concatenate([c[k] for c in chunks]).tolist() for k in chunks[0]}
    model["behavioral_inputs"] = raw


def package():
    first = read(CACHE / "first/attempts.json")
    retry = read(CACHE / "retry/attempts.json") if retry_ids(first) else {}
    assert list(first) == list(MODELS) and list(retry) == retry_ids(first)
    summary = dict(battery_sha256=BATTERY_SHA, seed=42, skip_cold=True, timeout=900,
                   batch_size=16, logit_batch_size=24, max_concurrent_ndif_clients=1,
                   first_roster=list(first), retry_roster=list(retry), models=[])
    for label, path in (("first_started_utc", CACHE / "start"), ("retry_started_utc", CACHE / "retry-start")):
        if path.exists():
            summary[label] = path.read_text().strip()
    for repo in MODELS:
        filename = slug(repo) + ".json"
        attempts = [a[repo] for a in (first, retry) if repo in a]
        for attempt, folder in zip(attempts, ("first", "retry")):
            raw = CACHE / folder / filename
            assert sha(raw) == attempt["raw_sha256"]
            if not any(attempt["validated_batches"].values()):
                attempt["raw_outcome"] = read(raw)
            prefix = "ValueError: Failed stories batch equivalence: "
            if attempt.get("error", "").startswith(prefix):
                attempt["failed_story_check"] = literal_eval(attempt["error"][len(prefix):])
        path = CACHE / ("retry" if repo in retry else "first") / filename
        model = read(path)
        meta, counts = inventory(repo)
        assert counts == attempts[-1]["validated_batches"]
        model = {**meta, **model, "attempts": attempts}
        if "behavioral" in model:
            audit_inputs(model)
        data = json.dumps(model, allow_nan=False, separators=(",", ":")) + "\n"
        (OUT / filename).write_text(data)
        row = {k: model[k] for k in ("model_id", "status", "hf_revision", "checkpoint_id",
                                     "ndif_deployment_level", "attempts") if k in model}
        summary["models"].append(dict(row, file=filename, sha256=sha(OUT / filename)))
    (OUT / "scale_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["first"]:
        print(*retry_ids(archive("first", MODELS)), sep="\n")
    elif sys.argv[1:] == ["retry"]:
        archive("retry", retry_ids(read(CACHE / "first/attempts.json")))
    elif sys.argv[1:] == ["package"]:
        package()
    else:
        sys.exit("Expected first, retry or package")
