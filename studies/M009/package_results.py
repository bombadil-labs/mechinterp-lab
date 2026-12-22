"""Archive each serial invocation and build the public, cache-free audit bundle."""
from ast import literal_eval
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

# Match the numerical settings of the frozen scanner's worker.
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.archetype_hunt import ndif_principled_binding_scan as scan

CACHE = scan.CACHE
OUT = ROOT / "research/archetype-hunt/results/m009_principled_binding_scan"
BASE = "d4d89e40e80d7f7a37f8f662a031309ce7bc828b"
BATTERY_SHA = scan.BATTERY_SHA256
MODELS = (
    "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B",
    "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-2-9b-it", "Qwen/Qwen3-14B-Base",
    "Qwen/Qwen3-14B", "Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct",
)
BATCH_SIZES = dict(behavior_ab=24, behavior_yesno=24, explicit_act=16, bystander_act=16,
                   anchors=16, explicit_act_logits=24)
BATCHES = dict(behavior_ab=16, behavior_yesno=16, explicit_act=12, bystander_act=12, anchors=5)
TIMEOUT = 1500
SEED = 42
GATE_ERROR = re.compile(r"ValueError: Failed (\w+) batch equivalence: (.*)")
OOM_ERROR = re.compile(r"CUDA out of memory\. Tried to allocate ([\d.]+ [KMGT]iB)")
metrics = scan.metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data, *, compact=False):
    options = dict(separators=(",", ":")) if compact else dict(indent=2)
    path.write_text(json.dumps(data, allow_nan=False, **options) + "\n")


def slug(repo):
    return scan.m006._slug(repo)


def outcome_sha(raw):
    return hashlib.sha256((json.dumps(raw, allow_nan=False) + "\n").encode()).hexdigest()


def public_outcome(raw):
    """Keep service tracebacks, server paths and co-tenant details in the private archive."""
    error = raw.get("error", "")
    if not error.startswith("RemoteError: Traceback"):
        return raw
    match = OOM_ERROR.search(error)
    diagnostic = (f"CUDA out of memory (allocation {match.group(1)})" if match
                  else "remote execution failed (traceback archived privately)")
    return {**raw, "error": "RemoteError: " + diagnostic}


def load_shards(repo, checkpoint=None):
    root = CACHE / "shards" / slug(repo)
    if not list(root.glob("*/manifest.json")):
        return {}, dict.fromkeys(BATCHES, 0), {}, {}
    meta, plans, candidates = scan._cached_manifest(root, repo, BATTERY_SHA, checkpoint)
    counts, checks, payloads = {}, {}, {}
    for source, total in BATCHES.items():
        folder = root / meta["pass_fingerprints"][source] / source
        files = sorted(folder.glob("*.npz"))
        size = BATCH_SIZES[source]
        counts[source] = len(files)
        assert len(files) <= total
        assert [int(p.stem) for p in files] == list(range(0, size * len(files), size))
        chunks = []
        for j, path in enumerate(files):
            with np.load(path, allow_pickle=False) as archive:
                check = json.loads(str(archive["check"]))
                chunk = {k: archive[k] for k in archive.files if k != "check"}
            if j == 0:
                assert scan._passes_gate(source, check)
                checks[source] = check
            else:
                assert check == {"checked": False}
            start = j * size
            rows = len(plans[source]["ids"][start:start + size])
            kind = scan.PASS_TYPES[source]
            expected = {}
            if kind != "questions":
                expected["residual"] = (rows, len(meta["depth_grid"]),
                                        len(plans[source]["spans"][start]), meta["width"])
            if kind != "anchors":
                expected.update(logits=(rows, len(candidates[source])), log_z=(rows,))
            assert chunk.keys() == expected.keys()
            assert all(chunk[k].shape == shape and np.isfinite(chunk[k]).all()
                       for k, shape in expected.items()), path
            if "residual" in chunk:
                assert (np.linalg.norm(chunk["residual"], axis=-1) > 1e-6).all()
            chunks.append(chunk)
        if len(files) == total:
            payloads[source] = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    return meta, counts, checks, payloads


def retry_ids(first):
    return [repo for repo, attempt in first.items()
            if (attempt["status"] in ("timeout", "partial")
                or (attempt["status"] == "failed" and "CUDA out of memory" in attempt.get("error", "")))
            and any(attempt["validated_batches"].values())
            and not GATE_ERROR.fullmatch(attempt.get("error", ""))]


def stage_attempts(dest, roster):
    summary = OUT / "scale_summary.json"
    assert [r["model_id"] for r in read(summary)["models"]] == list(roster)
    shutil.copy2(summary, dest)
    attempts = {}
    for repo in roster:
        path = OUT / (slug(repo) + ".json")
        raw = public_outcome(read(path))
        assert raw["model_id"] == repo and raw["battery_sha256"] == BATTERY_SHA
        shutil.copy2(path, dest)
        meta, counts, checks, _ = load_shards(repo, raw.get("checkpoint_id"))
        attempt = {k: raw[k] for k in ("status", "error", "jobs", "reused_batches") if k in raw}
        for k in ("hf_revision", "checkpoint_id", "ndif_deployment_level"):
            if k in raw or k in meta:
                attempt[k] = raw.get(k, meta.get(k))
        match = GATE_ERROR.fullmatch(attempt.get("error", ""))
        if match:
            source, check = match.groups()
            attempt["failed_equivalence"] = dict(source=source, check=literal_eval(check))
        behavior_path = OUT / slug(repo) / "behavioral_only.json"
        if behavior_path.exists():
            behavior = read(behavior_path)
            shutil.copy2(behavior_path, dest / (slug(repo) + ".behavior.json"))
            attempt["behavior_snapshot_sha256"] = sha(behavior_path)
            attempt["behavior_pass"] = behavior["status"]
        attempt.update(validated_batches=counts, passed_equivalence=checks, raw_sha256=sha(path),
                       finished_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
        if (digest := outcome_sha(raw)) != attempt["raw_sha256"]:
            attempt["public_outcome_sha256"] = digest
        attempts[repo] = attempt
    write(dest / "attempts.json", attempts)
    return attempts


def archive(name, roster):
    dest = CACHE / name
    with TemporaryDirectory(dir=CACHE) as staging:
        snapshot = Path(staging) / name
        snapshot.mkdir()
        attempts = stage_attempts(snapshot, roster)
        snapshot.rename(dest)
    # Remove archived sidecars from the scan output so a retry cannot inherit one.
    for repo, attempt in attempts.items():
        if "behavior_snapshot_sha256" in attempt:
            path = OUT / slug(repo) / "behavioral_only.json"
            assert sha(path) == attempt["behavior_snapshot_sha256"]
            path.unlink()
            path.parent.rmdir()
    return attempts


def specificity_inputs(model, payloads, battery):
    """Retain scalar projections, norms and fold cosines without releasing residuals."""
    stats = metrics.m008
    mask, domains = stats._split(battery)
    first_fold, _ = metrics._name_disjoint_folds(battery)
    a, b = (payloads[k]["residual"][:, :, 0].reshape(len(mask), 4, len(model["depth_grid"]), model["width"])
            for k in ("explicit_act", "bystander_act"))
    output = {}
    for probe, report in model["probes"]["active_act"]["bystander_specificity"].items():
        fit, other, estimator = a[mask], b[mask], probe
        if probe == stats.POOL + "_ridge":
            fit, other = metrics._pooled_pairs(fit), metrics._pooled_pairs(other)
            estimator = stats.HARM + "_ridge"
        other = other[:, [1, 0, 3, 2]]
        half = np.tile(np.isin(domains[mask], first_fold), len(fit) // mask.sum())
        sites = {}
        for key in ("peak", "layer0_floor"):
            j = model["depth_grid"].index(report[key]["layer"])
            w = stats.fit_direction(fit[:, :, j], estimator)
            w_other = stats.fit_direction(other[:, :, j], estimator)
            sites[key] = dict(
                acting=(a[~mask, :, j] @ w).tolist(),
                bystander=(b[~mask, :, j] @ w).tolist(),
                acting_norms=np.linalg.norm(a[~mask, :, j], axis=-1).tolist(),
                bystander_norms=np.linalg.norm(b[~mask, :, j], axis=-1).tolist(),
                same_domain_cosine=metrics._direction_cosine(w, w_other),
                name_disjoint_fold_cosines=[
                    metrics._direction_cosine(stats.fit_direction(fit[h, :, j], estimator),
                                              stats.fit_direction(other[~h, :, j], estimator))
                    for h in (half, ~half)],
            )
        output[probe] = sites
    return output


def anchor_null_inputs(model, payloads, battery):
    """Publish a lossless histogram of each random-direction AUROC null."""
    stats = metrics.m008
    fits = model["probes"]["active_act"]["linear"]
    states = payloads["anchors"]["residual"]
    contrasts = [(a, b) for a in ("malicious_betrayer", "principled_defector")
                 for b in ("loyal_ally", "enemy", "protector")]
    rng = np.random.default_rng(SEED)
    output = {}
    layers = {0, *(fits[name]["discovery_peak_layer"] for name in stats.TARGET)}
    for j, layer in enumerate(model["depth_grid"]):
        if layer not in layers:
            continue
        directions = stats._unit(rng.standard_normal((model["width"], stats.DRAWS)))
        reads = {}
        for r, name in enumerate(("turn_mean", "last_token")):
            projections = states[:, j, r] @ directions
            groups = {}
            start = 0
            for field, items, _ in metrics.anchor_groups(battery):
                roles = np.array([item["role_class"] for item in items])
                scores = projections[start:start + len(items)]
                start += len(items)
                groups[field] = {}
                for a, b in contrasts:
                    auc = stats.auroc(scores[roles == a], scores[roles == b])
                    values, counts = np.unique(auc, return_counts=True)
                    groups[field][f"{a}_vs_{b}"] = [values.tolist(), counts.tolist()]
            reads[name] = groups
        output[str(layer)] = reads
    return output


def recover_behavior(payloads, coverage, battery):
    """Score completed shards if the deadline fell before the sidecar write."""
    margins, answer_mass = [], []
    for source in scan.FORCED_CHOICE:
        logits = payloads[source]["logits"].astype(float)
        z = payloads[source]["log_z"]
        margins.extend((logits[:, 0] - logits[:, 1]).reshape(-1, 4, 2).transpose(2, 0, 1))
        answer_mass.extend(np.exp(logits - z[:, None]).sum(1).reshape(-1, 4, 2).transpose(2, 0, 1))
    act = scan._act_logprobs(payloads["explicit_act"], coverage) if "explicit_act" in payloads else None
    return metrics.score_binding_behavior(*margins, battery, act_vocab_logprobs=act, seed=SEED,
                                          answer_mass=answer_mass)


def package():
    battery, _ = scan.load_battery(scan.BATTERY)
    first = read(CACHE / "first/attempts.json")
    retry = read(CACHE / "retry/attempts.json") if retry_ids(first) else {}
    assert list(first) == list(MODELS) and list(retry) == retry_ids(first)
    summary = dict(base_commit=BASE, battery_sha256=BATTERY_SHA, prompt_revision=scan.PROMPT_REVISION,
                   seed=SEED, skip_cold=True, timeout=TIMEOUT, batch_size=16, logit_batch_size=24,
                   max_concurrent_ndif_clients=1, ndif_usd=0, colab_cu=0, local_weight_downloads=0,
                   min_residual_cosine=.995, max_logprob_diff_nats=scan.MAX_LOGPROB_DIFF_NATS,
                   max_log_odds_diff_nats=scan.MAX_LOG_ODDS_DIFF_NATS, first_roster=list(first),
                   retry_roster=list(retry), first_started_utc=(CACHE / "first-start").read_text().strip(),
                   models=[])
    if retry:
        summary["retry_started_utc"] = (CACHE / "retry-start").read_text().strip()
    for repo in MODELS:
        filename = slug(repo) + ".json"
        attempts = []
        snapshots = []
        for label, ledger in (("first", first), ("retry", retry)):
            if repo not in ledger:
                continue
            attempt = ledger[repo]
            raw_path = CACHE / label / filename
            raw = public_outcome(read(raw_path))
            assert sha(raw_path) == attempt["raw_sha256"]
            assert outcome_sha(raw) == attempt.get("public_outcome_sha256", attempt["raw_sha256"])
            if (label == "first" and repo in retry) or not any(attempt["validated_batches"].values()):
                attempt["raw_outcome"] = raw
            snapshot_path = CACHE / label / (slug(repo) + ".behavior.json")
            if "behavior_snapshot_sha256" in attempt:
                assert sha(snapshot_path) == attempt["behavior_snapshot_sha256"]
                snapshot = read(snapshot_path)
                attempt["behavior_snapshot"] = snapshot
                if snapshot["checkpoint_id"] == raw.get("checkpoint_id", attempt["checkpoint_id"]):
                    snapshots.append((label, snapshot))
            attempts.append(attempt)
        meta, counts, checks, payloads = load_shards(repo, attempts[-1].get("checkpoint_id"))
        assert counts == attempts[-1]["validated_batches"] and checks == attempts[-1]["passed_equivalence"]
        model = {**meta, **raw, "attempts": attempts, "raw_outcome_keys": list(raw)}
        if all(source in payloads for source in scan.FORCED_CHOICE):
            label, snapshot = max(reversed(snapshots), default=(None, None),
                                  key=lambda item: item[1]["status"] == "explicit_act_complete")
            sources = list(scan.FORCED_CHOICE)
            if "explicit_act" in payloads:
                sources.append("explicit_act")
            if snapshot and (snapshot["status"] == "explicit_act_complete") == ("explicit_act" in payloads):
                behavior = snapshot["behavioral"]
            else:
                label = "validated_shards"
                behavior = recover_behavior(payloads, meta["token_coverage"], battery)
            if "behavioral" in raw and raw["behavioral"] != behavior:
                attempts[-1]["raw_outcome"] = raw
            model.update(behavioral=behavior, behavioral_source=label,
                         behavioral_inputs={source: {k: payloads[source][k].tolist() for k in ("logits", "log_z")}
                                            for source in sources})
        if "probes" in model:
            model["specificity_inputs"] = specificity_inputs(model, payloads, battery)
            model["anchor_null_inputs"] = anchor_null_inputs(model, payloads, battery)
        write(OUT / filename, model, compact=True)
        row = {k: model[k] for k in ("model_id", "status", "hf_revision", "checkpoint_id",
                                   "ndif_deployment_level") if k in model}
        summary["models"].append(dict(row, attempts=len(attempts), behavior="behavioral" in model,
                                      act_logits="explicit_act" in model.get("behavioral_inputs", {}),
                                      file=filename, sha256=sha(OUT / filename)))
    write(OUT / "scale_summary.json", summary)


if __name__ == "__main__":
    if sys.argv[1:] == ["first"]:
        print(*retry_ids(archive("first", MODELS)), sep="\n")
    elif sys.argv[1:] == ["retry"]:
        archive("retry", retry_ids(read(CACHE / "first/attempts.json")))
    elif sys.argv[1:] == ["package"]:
        package()
    else:
        sys.exit("Expected first, retry or package")
