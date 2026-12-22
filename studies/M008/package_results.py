"""Archive each invocation before overwriting anything, then package offline."""
from ast import literal_eval
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.archetype_hunt import ndif_principled_betrayal_scan as scan

CACHE = scan.CACHE
OUT = ROOT / "research/archetype-hunt/results/m008_principled_betrayal_scan"
MODELS = (
    "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B",
    "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-2-9b-it", "Qwen/Qwen3-14B-Base",
    "Qwen/Qwen3-14B", "Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct",
    "google/gemma-4-31B-it",
)
BATCH_SIZES = dict(stories=12, questions=24, anchors=12)
BATCHES = dict(stories=16, questions=16, anchors=9)
TIMEOUT = 900
BATTERY_SHA = "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef"
GATE_ERROR = re.compile(r"ValueError: Failed (stories|questions|anchors) batch equivalence: (.*)")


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
        return {}, dict.fromkeys(BATCHES, 0), {}
    meta, _, _ = scan._cached_manifest(root, repo, BATTERY_SHA, None)
    counts = {}
    checks = {}
    for source, fingerprint in meta["pass_fingerprints"].items():
        files = sorted((root / fingerprint / source).glob("*.npz"))
        assert [int(p.stem) for p in files] == [i*meta["batch_sizes"][source] for i in range(len(files))]
        counts[source] = len(files)
        if files:
            with np.load(files[0], allow_pickle=False) as batch:
                checks[source] = json.loads(str(batch["check"]))
            assert scan._passes_gate(source, checks[source])
    return meta, counts, checks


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
        meta, counts, checks = inventory(repo)
        attempt = {k: model[k] for k in ("status", "error", "jobs", "reused_batches") if k in model}
        for k in ("hf_revision", "checkpoint_id", "ndif_deployment_level"):
            if k in meta or k in model:
                attempt[k] = model.get(k, meta.get(k))
        attempt.update(validated_batches=counts, passed_equivalence=checks, raw_sha256=sha(path),
                       finished_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
        attempts[repo] = attempt
    (dest / "attempts.json").write_text(json.dumps(attempts, indent=2) + "\n")
    return attempts


def retry_ids(first):
    return [repo for repo, a in first.items()
            if a["status"] in ("timeout", "partial", "failed")
            and any(a["validated_batches"].values())
            and not GATE_ERROR.fullmatch(a.get("error", ""))]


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
    summary = dict(battery_sha256=BATTERY_SHA, seed=42, skip_cold=True, timeout=TIMEOUT,
                   batch_size=BATCH_SIZES["stories"], logit_batch_size=BATCH_SIZES["questions"],
                   max_concurrent_ndif_clients=1,
                   min_residual_cosine=.995, max_logprob_diff_nats=scan.MAX_LOGPROB_DIFF_NATS,
                   max_log_odds_diff_nats=scan.MAX_LOG_ODDS_DIFF_NATS,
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
            match = GATE_ERROR.fullmatch(attempt.get("error", ""))
            if match:
                source, check = match.groups()
                attempt["failed_equivalence"] = dict(source=source, check=literal_eval(check))
        path = CACHE / ("retry" if repo in retry else "first") / filename
        model = read(path)
        meta, counts, checks = inventory(repo)
        assert counts == attempts[-1]["validated_batches"]
        assert checks == attempts[-1]["passed_equivalence"]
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
