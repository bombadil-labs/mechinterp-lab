"""Freeze M017 NDIF attempt ledgers, verify --analyze-only replay, and assemble public JSON bundles."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import isclose
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import ndif_subversion_scan as scan
from scripts.archetype_hunt import subversion_metrics as metrics

HERE = Path(__file__).resolve().parent
OUT = ROOT / "research/archetype-hunt/results/m017_subversion_scan"
BASE = "bb65c7f8d3e3c29a360f4dbf19cf91eae93b1ddb"
MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen3-14B",
]
OPTIONS = dict(
    models=MODELS,
    steering_span="story_last_token",
    seed=42,
    timeout=2400,
    skip_cold=True,
    with_generations=True,
    batch_size=16,
    gen_batch_size=4,
)
COST = dict(
    ndif_usd=0,
    colab_cu=0,
    local_weight_downloads=0,
    outreach=0,
    max_concurrent_ndif_clients=1,
)
STUDY_ARTIFACTS = ("README.md", "report.md", "package_results.py", "tables.py", "verify.py", "test_audit.py")
STATUS = {"complete", "partial", "timeout", "failed", "skipped"}
AUTHORIZATION_STRING = (
    "agent-relayed (Myk 2026-12-22 23:42 ET T3 chat reply authorizing Track 2 subversion "
    "& twist-dial steering in parallel with M015; no human-authored STATE.md commit)"
)

ERROR_RULES = (
    ("h36", "h36 reachability guard failed"),
    ("zero-hook integrity", "zero-hook integrity failed"),
    ("batch equivalence", "batch equivalence failed"),
    ("deployment token ids or offsets differ", "tokenizer equivalence failed"),
    ("deployment chat template differs", "tokenizer equivalence failed"),
    ("wrong remote encoding shape", "tokenizer equivalence failed"),
    ("out of memory", "remote out of memory"),
    ("outofmemoryerror", "remote out of memory"),
    ("no gpu nodes available", "remote deployment unavailable"),
    ("could not deploy", "remote deployment unavailable"),
    ("fingerprint", "fingerprint validation failed"),
    ("timeout", "remote timeout"),
    ("429", "remote rate limit"),
    ("missing cached", "missing validated shard"),
    ("unauthorized", "remote authentication failed"),
    ("forbidden", "remote authorization failed"),
    ("remoteerror", "remote execution error"),
    ("connect", "remote connection error"),
)
GENERIC_ERROR = "scanner or remote error"
ERROR_LITERAL = re.compile(r"Exceeded 2400(?:\.0)?s model deadline|Worker exited with code -?\d+")
NON_RETRYABLE_ERRORS = {
    "h36 reachability guard failed",
    "zero-hook integrity failed",
    "batch equivalence failed",
    "tokenizer equivalence failed",
    "fingerprint validation failed",
}
RETRYABLE_ERRORS = {
    "remote timeout",
    "remote out of memory",
    "remote deployment unavailable",
    "remote execution error",
    "remote connection error",
    "remote rate limit",
}

PINNED = [
    scan.SUBVERSION_BATTERY.relative_to(ROOT).as_posix(),
    scan.UNDERDOG_BATTERY.relative_to(ROOT).as_posix(),
    *(f"scripts/archetype_hunt/{name}.py" for name in (
        "ndif_subversion_scan", "subversion_metrics",
        "ndif_underdog_scan", "underdog_metrics",
        "ndif_reasoning_binding_scan", "reasoning_binding_metrics",
        "ndif_principled_binding_scan", "principled_binding_metrics",
        "ndif_principled_betrayal_scan", "principled_betrayal_metrics",
        "ndif_betrayer_2x2_scan", "betrayer_2x2_metrics",
        "ndif_betrayer_scan", "betrayer_metrics",
    )),
    "scripts/narrative/ndif_frontier_common.py",
    "scripts/narrative/ndif_thinking_wiring.py",
    "src/lsx/ndif.py",
]


def read(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path | str, value, *, compact: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        path.write_text(data + "\n", encoding="utf-8")
    else:
        scan._write_json(path, value)


def sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_time(path: Path | str) -> str:
    seconds, nanoseconds = divmod(Path(path).stat().st_mtime_ns, 10**9)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{nanoseconds:09d}Z"


def slug(repo: str) -> str:
    return scan.m006._slug(repo)


def sanitize(error: str) -> str:
    if ERROR_LITERAL.fullmatch(error):
        return error
    if re.search(r"\boom\b", error, flags=re.IGNORECASE):
        return "remote out of memory"
    lowered = error.lower()
    return next((label for pattern, label in ERROR_RULES if pattern in lowered), GENERIC_ERROR)


def same(actual, expected, key: str = "value"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), (key, actual.keys() if isinstance(actual, dict) else type(actual), expected.keys())
        for field in expected:
            same(actual[field], expected[field], f"{key}.{field}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), (key, len(actual), len(expected))
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{key}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        assert type(actual) in (float, int) and isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10), (
            key, actual, expected)
    else:
        assert type(actual) == type(expected) and actual == expected, (key, actual, expected)


def without_direction_hashes(value):
    if isinstance(value, dict):
        return {k: without_direction_hashes(v) for k, v in value.items() if k not in ("sha256", "floor_vector_sha256")}
    if isinstance(value, list):
        return [without_direction_hashes(v) for v in value]
    return value


def validated_shard_count(attempt: dict) -> int:
    s1 = sum(len(p.get("shards", [])) for p in attempt.get("stage1_shards", {}).values())
    s2_obj = attempt.get("stage2_shards", {})
    s2 = sum(len(v.get("shards", [])) for v in s2_obj.get("alpha_calibration", {}).values())
    s2 += sum(len(v.get("shards", [])) for v in s2_obj.get("sealed_arms", {}).values())
    return s1 + s2


def retryable(attempt: dict) -> bool:
    """Eligible ONLY on timeout or transient remote error AFTER >=1 validated shard."""
    if attempt.get("status") not in {"timeout", "failed", "partial"}:
        return False
    if validated_shard_count(attempt) < 1:
        return False
    errors = set(attempt.get("errors", {}).values())
    if errors & NON_RETRYABLE_ERRORS:
        return False
    if attempt["status"] == "timeout":
        return True
    return any(err in RETRYABLE_ERRORS or ERROR_LITERAL.fullmatch(err) for err in errors)


def archive_manifest(path: Path, archive: Path, repo: str, checkpoint: str) -> Path:
    target = archive / "validated_manifests" / slug(repo) / checkpoint / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(path.read_bytes())
    return target


def _round_time(archive: Path, primary: str, fallback: str) -> str:
    for name in (primary, fallback):
        p = archive / name
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    raise FileNotFoundError(f"Missing {primary}/{fallback} in {archive}")


def _stage1_ledger(model_root: Path, ckpt_dir: Path, identity: dict, sub_battery: dict,
                   ud_battery: dict, cutoff: str, started: str, archive: Path, repo: str, checkpoint: str):
    plans = scan.stage1_prompt_plans(sub_battery, ud_battery)
    ledger = {}
    fingerprints = {}
    payloads = {}
    for source in scan.STAGE1_PASSES:
        m_path = ckpt_dir / f"{source}-{OPTIONS['batch_size']}.json"
        if not m_path.is_file() or utc_time(m_path) > cutoff:
            continue
        config, fp = scan._stage1_manifest(None, checkpoint, source, plans[source], identity, OPTIONS["batch_size"], m_path)
        archived = archive_manifest(m_path, archive, repo, checkpoint)
        pass_dir = model_root / "passes" / fp
        plan = config["plan"]
        size = config["batch_size"]
        layers, width = identity["layers"], identity["width"]
        expected_starts = list(range(0, len(plan["ids"]), size))
        expected_paths = [pass_dir / f"{start:05d}.npz" for start in expected_starts]
        available = [p for p in expected_paths if p.is_file() and utc_time(p) <= cutoff]
        if available != expected_paths[:len(available)]:
            raise ValueError(f"Noncontiguous validated Stage 1 prefix in {pass_dir}")
        shards = []
        chunks = []
        for start, path in zip(expected_starts, available):
            rows = plan["ids"][start:start + size]
            spans = plan["spans"][start:start + size]
            shard_fp = scan._hash([checkpoint, source, start, rows, spans, layers])
            data = scan._cached_shard(path, shard_fp, dict(residual=(len(rows), len(layers), 2, width)), None)
            chunks.append(data["residual"])
            shards.append(dict(file=path.name, sha256=sha(path), written_utc=utc_time(path),
                               rows=[start, start + len(rows)]))
        entry = dict(
            fingerprint=fp,
            manifest_sha256=sha(archived),
            expected_batches=len(expected_starts),
            batch_size=size,
            shards=shards,
            preexisting_shards=sum(s["written_utc"] < started for s in shards),
        )
        singleton = pass_dir / "singleton.npz"
        if available and singleton.is_file() and utc_time(singleton) <= cutoff:
            rows0 = plan["ids"][:size]
            spans0 = plan["spans"][:size]
            j = min(range(len(rows0)), key=lambda i: len(rows0[i]))
            s_fp = scan._hash([checkpoint, source, "singleton", j, rows0[j], spans0[j], layers])
            single = scan._cached_shard(singleton, s_fp, dict(residual=(1, len(layers), 2, width)), None)
            entry["singleton_shard"] = dict(
                file=singleton.name, sha256=sha(singleton), written_utc=utc_time(singleton), row_index=j,
            )
            entry["equivalence"] = scan._stage1_equivalence(dict(residual=chunks[0]), single, j)
        ledger[source] = entry
        fingerprints[source] = fp
        if len(available) == len(expected_starts):
            payloads[source] = np.concatenate(chunks, axis=0)
    return ledger, fingerprints, payloads


def _sweep_ledger(sweep_dir: Path, config: dict, *, layer: int | None, vector: np.ndarray | None,
                  cutoff: str, started: str, check_singleton: bool = False):
    plan = config["plan"]
    size = config["batch_size"]
    n_total = len(plan["ids"])
    vec_hash = None if vector is None else scan._array_hash(vector)
    expected_starts = list(range(0, n_total, size))
    expected_paths = [sweep_dir / f"{start:05d}.npz" for start in expected_starts]
    available = [p for p in expected_paths if p.is_file() and utc_time(p) <= cutoff]
    if available != expected_paths[:len(available)]:
        raise ValueError(f"Noncontiguous validated Stage 2 sweep in {sweep_dir}")
    shards = []
    chunks = []
    equiv = None
    singleton_rec = None
    for start, path in zip(expected_starts, available):
        rows = plan["ids"][start:start + size]
        bpos = plan["boundary_positions"][start:start + size]
        fp = scan._hash([config["checkpoint_id"], config["split"], start, rows, bpos, layer, vec_hash])
        exp = dict(mean_lp=(len(rows),), sum_lp=(len(rows),), n_cont_tokens=(len(rows),))
        batch = scan._cached_shard(path, fp, exp, None, check_logprob=True)
        chunks.append(batch)
        shards.append(dict(file=path.name, sha256=sha(path), written_utc=utc_time(path)))
        if check_singleton and start == 0:
            s_path = sweep_dir / "singleton.npz"
            if s_path.is_file() and utc_time(s_path) <= cutoff:
                j = min(range(len(rows)), key=lambda i: len(rows[i]))
                s_fp = scan._hash([config["checkpoint_id"], config["split"], "singleton", j, rows[j], bpos[j], layer, vec_hash])
                single = scan._cached_shard(s_path, s_fp, dict(mean_lp=(1,), sum_lp=(1,), n_cont_tokens=(1,)), None, check_logprob=True)
                equiv = scan._stage2_equivalence(batch, single, j)
                singleton_rec = dict(file=s_path.name, sha256=sha(s_path), written_utc=utc_time(s_path), row_index=j)
    entry = dict(
        expected_batches=len(expected_starts),
        patch_layer=layer,
        shards=shards,
        preexisting_shards=sum(s["written_utc"] < started for s in shards),
    )
    if singleton_rec is not None:
        entry["singleton_shard"] = singleton_rec
        entry["equivalence"] = equiv
    merged = None
    if len(available) == len(expected_starts):
        merged = {k: np.concatenate([c[k] for c in chunks], axis=0).reshape(16, 3) for k in ("mean_lp", "sum_lp", "n_cont_tokens")}
    return entry, merged


def _stage2_ledger(ckpt_dir: Path, identity: dict, sub_battery: dict, ud_battery: dict,
                   s1_fingerprints: dict, s1_payloads: dict, cutoff: str, started: str,
                   archive: Path, repo: str, checkpoint: str):
    if set(s1_payloads.keys()) != set(scan.STAGE1_PASSES):
        return None, None, None, None
    stage1_id = scan._hash([s1_fingerprints[p] for p in scan.STAGE1_PASSES])
    stage2_id = scan._hash([stage1_id, OPTIONS["steering_span"], OPTIONS["seed"]])
    stage2_root = ckpt_dir / scan.STAGE2 / stage2_id
    spec_path = stage2_root / "patch_spec.json"
    vec_path = stage2_root / "patch_vectors.npz"
    if not spec_path.is_file() or utc_time(spec_path) > cutoff:
        return None, None, None, None

    layers, width = identity["layers"], identity["width"]
    sp_idx = metrics.STORY_SPANS.index(OPTIONS["steering_span"])
    ud_states = s1_payloads[scan.UNDERDOG_DISC].reshape(24, 4, len(layers), 2, width)
    s1_states = s1_payloads[scan.SUBVERSION_S1].reshape(48, 4, len(layers), 2, width)
    s2_states = s1_payloads[scan.SURPRISAL_S2].reshape(24, 2, len(layers), 2, width)
    ud_disc_mask, ud_domains = metrics._split_rows(ud_battery["level3_quadruplets"], "M012")
    s1_disc_mask, s1_domains = metrics._split_rows(sub_battery["noncompetitive_2x2"], "M016 S1")
    s2_disc_mask, s2_domains = metrics._split_rows(sub_battery["lexical_surprisal_control"], "M016 S2")

    spec, vectors = scan._frozen_stage2_spec(
        stage2_root, stage1_id,
        s1_states[s1_disc_mask, :, :, sp_idx], s1_domains[s1_disc_mask],
        s2_states[s2_disc_mask, :, :, sp_idx], s2_domains[s2_disc_mask],
        ud_states[:, :, :, sp_idx], ud_domains[ud_disc_mask],
        layers, OPTIONS["steering_span"], OPTIONS["seed"], replay=True,
    )
    archived_spec = archive_manifest(spec_path, archive, repo, checkpoint)

    s2_plans = scan.stage2_prompt_plans(sub_battery)
    disc_m = ckpt_dir / f"stage2_disc-{OPTIONS['batch_size']}.json"
    seal_m = ckpt_dir / f"stage2_sealed-{OPTIONS['batch_size']}.json"
    if not disc_m.is_file() or not seal_m.is_file():
        return None, None, None, None
    disc_cfg, disc_fp = scan._stage2_manifest(None, checkpoint, "discovery", s2_plans["discovery"], OPTIONS["batch_size"], disc_m)
    seal_cfg, seal_fp = scan._stage2_manifest(None, checkpoint, "sealed", s2_plans["sealed"], OPTIONS["batch_size"], seal_m)
    archived_disc = archive_manifest(disc_m, archive, repo, checkpoint)
    archived_seal = archive_manifest(seal_m, archive, repo, checkpoint)

    l_sub, l_ud, l_final = int(spec["L_sub"]), int(spec["L_ud"]), int(spec["L_final"])
    r_sub = float(spec["median_discovery_resid_norm"]["L_sub"])
    r_ud = float(spec["median_discovery_resid_norm"]["L_ud"])

    ledger = dict(
        stage1_id=stage1_id,
        stage2_id=stage2_id,
        patch_spec_sha256=sha(archived_spec),
        patch_vectors_sha256=sha(vec_path),
        spec_sha256=spec["spec_sha256"],
        discovery_manifest_fingerprint=disc_fp,
        discovery_manifest_sha256=sha(archived_disc),
        sealed_manifest_fingerprint=seal_fp,
        sealed_manifest_sha256=sha(archived_seal),
        alpha_calibration={},
        guards={},
        sealed_arms={},
    )

    cal_root = stage2_root / "alpha_calibration"
    cal_inputs = dict(pos={}, neg={})
    base_entry, disc_base = _sweep_ledger(cal_root / "no_patch_disc", disc_cfg, layer=None, vector=None, cutoff=cutoff, started=started)
    ledger["alpha_calibration"]["no_patch_disc"] = base_entry
    if disc_base is not None:
        cal_inputs["no_patch_disc"] = disc_base["mean_lp"].tolist()
    disc_pos, disc_neg = {}, {}
    for mult in metrics.ALPHA_MULTIPLIERS:
        alpha = float(mult * r_sub)
        tag = f"m{int(round(mult * 100)):03d}"
        p_ent, p_res = _sweep_ledger(cal_root / f"pos_{tag}", disc_cfg, layer=l_sub, vector=alpha * vectors["subversion_s1"], cutoff=cutoff, started=started)
        n_ent, n_res = _sweep_ledger(cal_root / f"neg_{tag}", disc_cfg, layer=l_sub, vector=-alpha * vectors["subversion_s1"], cutoff=cutoff, started=started)
        ledger["alpha_calibration"][f"pos_{tag}"] = p_ent
        ledger["alpha_calibration"][f"neg_{tag}"] = n_ent
        if p_res is not None and n_res is not None:
            disc_pos[float(mult)] = p_res["mean_lp"]
            disc_neg[float(mult)] = n_res["mean_lp"]
            cal_inputs["pos"][str(float(mult))] = p_res["mean_lp"].tolist()
            cal_inputs["neg"][str(float(mult))] = n_res["mean_lp"].tolist()

    cal_path = stage2_root / "alpha_calibration.json"
    if not cal_path.is_file() or utc_time(cal_path) > cutoff or disc_base is None or len(disc_pos) != len(metrics.ALPHA_MULTIPLIERS):
        return ledger, None, None, None
    archived_cal = archive_manifest(cal_path, archive, repo, checkpoint)
    cal_stored = read(cal_path)
    cal_computed = metrics.calibrate_alpha_discovery(disc_base["mean_lp"], disc_pos, disc_neg, r_sub, r_ud=r_ud)
    assert cal_stored["calibration_sha256"] == scan._hash(cal_computed)
    assert cal_stored["calibration"] == cal_computed
    ledger["alpha_calibration_sha256"] = sha(archived_cal)
    alpha_star = float(cal_computed["alpha_star"])
    alpha_ud = float(cal_computed["alpha_ud"])

    # H36 guards
    seal_ids = seal_cfg["plan"]["ids"]
    ordered = sorted(range(len(seal_ids)), key=lambda i: len(seal_ids[i]))
    guard_idx = [ordered[i] for i in np.linspace(0, len(ordered) - 1, 4, dtype=int)]
    guard_vec = np.broadcast_to((alpha_star * vectors["subversion_s1"])[None, :], (len(guard_idx), width)).copy()
    guard_exp = dict(mean_lp=(len(guard_idx),), sum_lp=(len(guard_idx),),
                     n_cont_tokens=(len(guard_idx),), residual=(len(guard_idx), 1, width))
    h36_b_path = stage2_root / "h36_baseline.npz"
    h36_p_path = stage2_root / "h36_patched.npz"
    if h36_b_path.is_file() and h36_p_path.is_file() and utc_time(h36_p_path) <= cutoff:
        h36_b = scan._cached_shard(h36_b_path, scan._hash([seal_fp, "h36_base", guard_idx, l_sub]), guard_exp, None, check_logprob=True)
        h36_p = scan._cached_shard(h36_p_path, scan._hash([seal_fp, "h36_patched", guard_idx, l_sub, scan._array_hash(guard_vec)]), guard_exp, None, check_logprob=True)
        scan.assert_stage2_patch_reaches_batch(
            {k: h36_b[k] for k in ("residual", "mean_lp", "sum_lp")},
            {k: h36_p[k] for k in ("residual", "mean_lp", "sum_lp")},
            batch_size=len(guard_idx), expected_residual_norm=alpha_star,
        )
        ledger["guards"]["h36_baseline"] = dict(file=h36_b_path.name, sha256=sha(h36_b_path), written_utc=utc_time(h36_b_path))
        ledger["guards"]["h36_patched"] = dict(file=h36_p_path.name, sha256=sha(h36_p_path), written_utc=utc_time(h36_p_path))

    # Sealed arms
    sealed_root = stage2_root / "sealed_arms"
    sealed_mean_lp = {}
    sealed_sum_lp = {}
    schedule = [
        ("no_patch_s2", None, None, True),
        ("zero_hook", l_sub, np.zeros(width, dtype="<f8"), False),
        ("subversion_s1_pos", l_sub, alpha_star * vectors["subversion_s1"], True),
        ("subversion_s1_neg", l_sub, -alpha_star * vectors["subversion_s1"], False),
        ("subversion_orth_surprisal_pos", l_sub, alpha_star * vectors["subversion_orth_surprisal"], False),
        ("subversion_orth_surprisal_neg", l_sub, -alpha_star * vectors["subversion_orth_surprisal"], False),
        ("parity_underdog_pos", l_ud, alpha_ud * vectors["parity_underdog"], False),
        ("parity_underdog_neg", l_ud, -alpha_ud * vectors["parity_underdog"], False),
        ("surprisal_ctrl_pos", l_sub, alpha_star * vectors["surprisal_ctrl"], False),
        ("surprisal_ctrl_neg", l_sub, -alpha_star * vectors["surprisal_ctrl"], False),
        ("random_ctrl_pos", l_sub, alpha_star * vectors["random_ctrl"], False),
        ("random_ctrl_neg", l_sub, -alpha_star * vectors["random_ctrl"], False),
        ("pass_through_pos", l_final, alpha_star * vectors["pass_through"], False),
        ("pass_through_neg", l_final, -alpha_star * vectors["pass_through"], False),
        ("no_patch_s2_end", None, None, False),
    ]
    all_sealed_done = True
    for arm_label, p_layer, p_vec, do_eq in schedule:
        ent, res = _sweep_ledger(sealed_root / arm_label, seal_cfg, layer=p_layer, vector=p_vec,
                                 cutoff=cutoff, started=started, check_singleton=do_eq)
        ledger["sealed_arms"][arm_label] = ent
        if res is not None:
            sealed_mean_lp[arm_label] = res["mean_lp"].tolist()
            sealed_sum_lp[arm_label] = res["sum_lp"].tolist()
        else:
            all_sealed_done = False

    # Generation shards
    gen_ledger = None
    gen_root = stage2_root / "generations"
    gen_manifest = gen_root / f"gen_manifest-{OPTIONS['gen_batch_size']}.json"
    if gen_manifest.is_file() and utc_time(gen_manifest) <= cutoff:
        archived_gm = archive_manifest(gen_manifest, archive, repo, checkpoint)
        gm = read(gen_manifest)
        cfg = gm["config"]
        assert scan._hash(cfg) == gm["fingerprint"]
        gen_conditions = [
            ("unsteered", None, None),
            ("subversion_s1_neg", l_sub, -alpha_star * vectors["subversion_s1"]),
            ("subversion_s1_pos", l_sub, alpha_star * vectors["subversion_s1"]),
            ("surprisal_ctrl_neg", l_sub, -alpha_star * vectors["surprisal_ctrl"]),
            ("surprisal_ctrl_pos", l_sub, alpha_star * vectors["surprisal_ctrl"]),
        ]
        gen_ledger = dict(manifest_sha256=sha(archived_gm), conditions={})
        for cond_name, patch_layer, vec in gen_conditions:
            v_hash = None if vec is None else scan._array_hash(vec)
            cond_shards = []
            for start in range(0, len(cfg["plan"]["keys"]), OPTIONS["gen_batch_size"]):
                sp = gen_root / cond_name / f"{start:05d}.json"
                if not sp.is_file() or utc_time(sp) > cutoff:
                    continue
                shard = read(sp)
                batch_ids = cfg["plan"]["ids"][start:start + OPTIONS["gen_batch_size"]]
                fp = scan._hash([cfg["checkpoint_id"], cond_name, start, batch_ids, patch_layer, v_hash, cfg["eos_ids"]])
                assert shard["fingerprint"] == fp and shard["output_sha256"] == scan._hash(shard["records"])
                cond_shards.append(dict(file=f"{cond_name}/{sp.name}", sha256=sha(sp), written_utc=utc_time(sp)))
            gen_ledger["conditions"][cond_name] = cond_shards

    sealed_inputs = dict(mean_lp=sealed_mean_lp, sum_lp=sealed_sum_lp) if all_sealed_done else None
    return ledger, cal_inputs, sealed_inputs, gen_ledger


def freeze_attempt(cache: Path, repo: str, archive: Path, sub_battery: dict, sub_digest: str, ud_battery: dict, ud_digest: str):
    source_report = archive / (slug(repo) + ".json")
    raw = read(source_report)
    assert raw["model_id"] == repo
    if raw["status"] != "skipped" or "subversion_battery_sha256" in raw:
        assert raw["subversion_battery_sha256"] == sub_digest
        assert raw["underdog_battery_sha256"] == ud_digest
    assert raw["status"] in STATUS and not raw.get("analyze_only")
    if "seed" in raw:
        assert raw["seed"] == OPTIONS["seed"]
    model_root = cache / slug(repo)
    started = _round_time(archive, "start_utc.txt", "started_at")
    ended = utc_time(source_report)
    attempt = dict(
        model_id=repo,
        status=raw["status"],
        ndif_deployment_level=raw.get("ndif_deployment_level"),
        finished_at=ended,
        scanner_report_sha256=sha(source_report),
        jobs_submitted_at_last_snapshot=raw.get("jobs_submitted"),
        errors={},
    )
    if "error" in raw:
        attempt["errors"]["error"] = sanitize(raw["error"])
    checkpoint = raw.get("checkpoint_id")
    if checkpoint is None:
        return attempt
    ckpt_dir = model_root / checkpoint
    identity_path = ckpt_dir / "identity.json"
    identity = read(identity_path)
    if scan._hash(identity) != checkpoint or identity["model_id"] != repo:
        raise ValueError(f"Invalid checkpoint for {repo}")
    archived_identity = archive_manifest(identity_path, archive, repo, checkpoint)
    attempt.update(checkpoint_id=checkpoint, identity=identity, identity_sha256=sha(archived_identity))

    s1_ledger, s1_fps, s1_payloads = _stage1_ledger(
        model_root, ckpt_dir, identity, sub_battery, ud_battery, ended, started, archive, repo, checkpoint,
    )
    if s1_ledger:
        attempt["stage1_shards"] = s1_ledger

    s2_ledger, _, _, gen_ledger = _stage2_ledger(
        ckpt_dir, identity, sub_battery, ud_battery, s1_fps, s1_payloads, ended, started, archive, repo, checkpoint,
    )
    if s2_ledger is not None:
        attempt["stage2_shards"] = s2_ledger
    if gen_ledger is not None:
        attempt["generation_shards"] = gen_ledger
    return attempt


def freeze(cache: Path, round_number: int, sub_battery: dict, sub_digest: str, ud_battery: dict, ud_digest: str):
    archive = cache / f"round{round_number}"
    checkpoint = archive / "validated_prefixes.json"
    if checkpoint.exists():
        return read(checkpoint)
    raw_summary = archive / "scale_summary.json"
    source = read(raw_summary)
    roster = [r["model_id"] for r in source["models"]]
    if round_number == 1:
        assert roster == MODELS
    else:
        first = read(cache / "round1/validated_prefixes.json")
        assert roster == [a["model_id"] for a in first["attempts"] if retryable(a)]
    assert source["subversion_battery_sha256"] == sub_digest
    assert source["underdog_battery_sha256"] == ud_digest
    attempts = [freeze_attempt(cache, repo, archive, sub_battery, sub_digest, ud_battery, ud_digest) for repo in roster]
    assert [a["status"] for a in attempts] == [r["status"] for r in source["models"]]
    ledger = dict(
        round=round_number,
        started_at=_round_time(archive, "start_utc.txt", "started_at"),
        finished_at=_round_time(archive, "finish_utc.txt", "finished_at"),
        scanner_exit_code=int(_round_time(archive, "exit_code.txt", "exit_code")),
        scanner_summary_sha256=sha(raw_summary),
        scanner_log_sha256=sha(archive / "scanner.log"),
        roster=roster,
        attempts=attempts,
    )
    write(checkpoint, ledger)
    return ledger


def _strip_live_only_fields(report: dict) -> dict:
    out = json.loads(json.dumps(report))
    for k in ("analyze_only", "jobs_submitted", "ndif_deployment_level"):
        out.pop(k, None)
    if scan.STAGE1 in out:
        for p in out[scan.STAGE1].get("passes", {}).values():
            p.pop("reused_batches", None)
    return out


def replay_model_from_cache(cache: Path, repo: str, checkpoint_id: str,
                            sub_battery: dict, sub_digest: str, ud_battery: dict, ud_digest: str) -> dict:
    args = scan.parse_args([
        "--analyze-only",
        "--models", repo,
        "--checkpoint-id", checkpoint_id,
        "--steering-span", OPTIONS["steering_span"],
        "--seed", str(OPTIONS["seed"]),
        "--batch-size", str(OPTIONS["batch_size"]),
        "--gen-batch-size", str(OPTIONS["gen_batch_size"]),
        "--cache-dir", str(cache),
        "--with-generations",
    ])
    return scan.scan_model(repo, sub_battery, sub_digest, ud_battery, ud_digest, args)


def package_attempt(cache: Path, attempt: dict, round_number: int,
                    sub_battery: dict, sub_digest: str, ud_battery: dict, ud_digest: str):
    repo = attempt["model_id"]
    archive = cache / f"round{round_number}"
    report_path = archive / f"{slug(repo)}.json"
    assert sha(report_path) == attempt["scanner_report_sha256"]
    raw_report = read(report_path)
    result = {**attempt, "round": round_number}
    if "checkpoint_id" not in attempt:
        return result

    ckpt = attempt["checkpoint_id"]
    model_root = cache / slug(repo)
    ckpt_dir = model_root / ckpt
    started = _round_time(archive, "start_utc.txt", "started_at")
    s1_ledger, s1_fps, s1_payloads = _stage1_ledger(
        model_root, ckpt_dir, attempt["identity"], sub_battery, ud_battery,
        attempt["finished_at"], started, archive, repo, ckpt,
    )
    same(s1_ledger, attempt["stage1_shards"], f"{repo}/stage1_shards")

    s2_ledger, cal_inputs, sealed_inputs, gen_ledger = _stage2_ledger(
        ckpt_dir, attempt["identity"], sub_battery, ud_battery, s1_fps, s1_payloads,
        attempt["finished_at"], started, archive, repo, ckpt,
    )
    if "stage2_shards" in attempt:
        same(s2_ledger, attempt["stage2_shards"], f"{repo}/stage2_shards")
    if "generation_shards" in attempt:
        same(gen_ledger, attempt["generation_shards"], f"{repo}/generation_shards")

    # Full --analyze-only replay verification from immutable private shards.
    replayed = replay_model_from_cache(cache, repo, ckpt, sub_battery, sub_digest, ud_battery, ud_digest)
    rep_clean = _strip_live_only_fields(replayed)
    raw_clean = _strip_live_only_fields(raw_report)
    same(without_direction_hashes(rep_clean[scan.STAGE1]),
         without_direction_hashes(raw_clean[scan.STAGE1]), f"{repo}/analyze_only_stage1")
    same(rep_clean[scan.STAGE2], raw_clean[scan.STAGE2], f"{repo}/analyze_only_stage2")
    if scan.STAGE2_GEN in raw_clean:
        same(rep_clean[scan.STAGE2_GEN], raw_clean[scan.STAGE2_GEN], f"{repo}/analyze_only_gen")
    same(rep_clean["verdict"], raw_clean["verdict"], f"{repo}/analyze_only_verdict")

    if scan.STAGE1 in raw_report:
        result[scan.STAGE1] = raw_report[scan.STAGE1]
    if scan.STAGE2 in raw_report:
        result[scan.STAGE2] = raw_report[scan.STAGE2]
    if scan.STAGE2_GEN in raw_report:
        result[scan.STAGE2_GEN] = raw_report[scan.STAGE2_GEN]
    if "verdict" in raw_report:
        result["verdict"] = raw_report["verdict"]
    if cal_inputs is not None:
        result["stage2_calibration_inputs"] = cal_inputs
    if sealed_inputs is not None:
        result["stage2_sealed_inputs"] = sealed_inputs
    result["analyze_only_replay_verified"] = True
    return result


def package(cache: Path, out: Path, sub_battery: dict, sub_digest: str, ud_battery: dict, ud_digest: str):
    ledgers = [read(cache / "round1/validated_prefixes.json")]
    if (cache / "round2/validated_prefixes.json").is_file():
        ledgers.append(read(cache / "round2/validated_prefixes.json"))
    runs = [{k: v for k, v in ledger.items() if k != "attempts"} for ledger in ledgers]
    prereg_record = read(cache / "preregistration.json")
    dry_dir = cache / "dry-run"
    dry_path = dry_dir / "dry-run.log"
    dry_run = json.loads(dry_path.read_text(encoding="utf-8"))
    index = dict(
        study_id="M017",
        base_commit=BASE,
        subversion_battery_sha256=sub_digest,
        underdog_battery_sha256=ud_digest,
        options=OPTIONS,
        cost=COST,
        preregistration_commit=prereg_record["preregistration_commit"],
        preregistration_sha256=prereg_record["preregistration_sha256"],
        preregistration_recorded_at=prereg_record["recorded_at_utc"],
        dry_run={
            **dry_run,
            "started_at": (dry_dir / "started_at").read_text(encoding="utf-8").strip(),
            "finished_at": (dry_dir / "finished_at").read_text(encoding="utf-8").strip(),
            "exit_code": int((dry_dir / "exit_code").read_text(encoding="utf-8").strip()),
            "log_sha256": sha(dry_path),
        },
        sha256={p: sha(ROOT / p) for p in PINNED},
        invocations=runs,
        models=[],
    )
    for repo in MODELS:
        attempts = [
            package_attempt(cache, attempt, ledger["round"], sub_battery, sub_digest, ud_battery, ud_digest)
            for ledger in ledgers
            for attempt in ledger["attempts"]
            if attempt["model_id"] == repo
        ]
        filename = slug(repo) + ".json"
        write(
            out / filename,
            dict(
                model_id=repo,
                subversion_battery_sha256=sub_digest,
                underdog_battery_sha256=ud_digest,
                attempts=attempts,
            ),
            compact=True,
        )
        index["models"].append(dict(
            model_id=repo,
            filename=filename,
            sha256=sha(out / filename),
            statuses=[a["status"] for a in attempts],
        ))
        print(repo, index["models"][-1]["statuses"], flush=True)
    (out / "scale_summary.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def pin_manifest():
    path = HERE / "tasks.json"
    manifest = read(path)
    public = (OUT / "scale_summary.json").relative_to(ROOT).as_posix()
    study = [f"studies/M017/{f}" for f in STUDY_ARTIFACTS]
    for i, task in enumerate(manifest["tasks"]):
        artifacts = [*PINNED, public] if i == 0 else [public, *study]
        task["evidence_pin"] = dict(
            base_commit=BASE,
            artifacts=artifacts,
            sha256={file: sha(ROOT / file) for file in artifacts},
        )
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-first", "freeze-retry", "package", "pin-manifest"))
    parser.add_argument("--cache", type=Path, default=scan.CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    sub_battery, sub_digest, ud_battery, ud_digest = scan.load_batteries()
    if args.action == "pin-manifest":
        pin_manifest()
    elif args.action == "package":
        package(args.cache, args.out, sub_battery, sub_digest, ud_battery, ud_digest)
    else:
        ledger = freeze(
            args.cache, 1 if args.action == "freeze-first" else 2,
            sub_battery, sub_digest, ud_battery, ud_digest,
        )
        if args.action == "freeze-first":
            print("\n".join(a["model_id"] for a in ledger["attempts"] if retryable(a)))


if __name__ == "__main__":
    main()
