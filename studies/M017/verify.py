"""Verify M017 provenance, Stage 1/Stage 2 offline replays, private shard replay, and report bytes."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import package_results as pack
import tables

DIGEST = re.compile(r"[a-f0-9]{64}")
UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z")


def digest(value: str) -> str:
    assert isinstance(value, str) and DIGEST.fullmatch(value), f"invalid SHA-256: {value!r}"
    return value


def timestamp(value: str) -> str:
    assert isinstance(value, str) and UTC.fullmatch(value), f"invalid UTC timestamp: {value!r}"
    datetime.fromisoformat(value)
    return value


def finite(values, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    assert array.shape == shape and np.isfinite(array).all(), (array.shape, shape)
    return array


def verify_manifest(index: dict, summary_path: Path):
    manifest = pack.read(pack.HERE / "tasks.json")
    assert manifest["study_id"] == "M017"
    verified = manifest["verdict"] == "verified"
    assert (manifest["status"], manifest["verdict"]) in {("in_review", "pending"), ("completed", "verified")}
    assert manifest["base_commit"] == pack.BASE
    assert manifest["subversion_battery_sha256"] == index["subversion_battery_sha256"]
    assert manifest["underdog_battery_sha256"] == index["underdog_battery_sha256"]
    c = manifest["constraints"]
    assert c["max_concurrent_ndif_clients"] == 1 and c["max_model_retries"] == 1
    assert c["max_seconds_per_attempt"] == 2400
    assert c["max_colab_cu"] == c["ndif_usd"] == 0
    assert all(c[k] is True for k in ("no_chat_workers", "no_model_downloads", "no_claim_changes", "no_outreach"))

    tasks = manifest["tasks"]
    assert [t["id"] for t in tasks] == ["M017-T1", "M017-T2", "M017-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed" if verified else "pending"]
    assert [t["depends_on"] for t in tasks] == [[], ["M017-T1"], ["M017-T2"]]
    rounds = manifest.get("review_rounds", [])
    expected_rounds = [
        (1, "M017-T3", "claude", "Opus 5.6", "0bc0306f27aea941e5beb948cb472247cfe47131", "revise"),
        (2, "M017-T3", "claude", "Opus 5.6", "b7bcb1d5d1ab0204e3d372be17007c469ea04adc", "revise"),
    ]
    if verified:
        expected_rounds.append(
            (3, "M017-T3", "claude", "Opus 5.6", "2544364533c27d598c07e09a310841299ec47fda", "verified")
        )
    assert len(rounds) == len(expected_rounds)
    for row, expected in zip(rounds, expected_rounds, strict=True):
        assert (row["round"], row["task_id"], row["reviewer_family"],
                row["reviewer_model"], row["reviewed_commit"], row["verdict"]) == expected

    public = summary_path.relative_to(pack.ROOT).as_posix()
    study = [f"studies/M017/{f}" for f in pack.STUDY_ARTIFACTS]
    for i, task in enumerate(tasks):
        assert task["authorization"]["authorized_by"] == pack.AUTHORIZATION_STRING
        assert "no human-authored STATE.md commit" in task["authorization"]["authorized_by"]
        rev = task["independent_review"]
        assert rev["required"] is True
        assert rev["author_family"] == "gemini"
        assert rev["reviewer_family"] == "claude"
        assert rev["reviewer_model"] == "Opus 5.6"
        assert rev["verdict"] == ("verified" if verified else "pending")
        if verified:
            assert rev["reviewed_commit"] == "2544364533c27d598c07e09a310841299ec47fda"
        pin = task["evidence_pin"]
        assert pin["base_commit"] == pack.BASE
        expected = [*index["sha256"], public] if i == 0 else [public, *study]
        assert set(pin["artifacts"]) == pin["sha256"].keys() == set(expected)
        for rel, expected_sha in pin["sha256"].items():
            assert pack.sha(pack.ROOT / rel) == digest(expected_sha), rel


def verify_invocations(index: dict, models: list[dict]):
    runs = index["invocations"]
    assert [r["round"] for r in runs] in ([1], [1, 2])
    assert runs[0]["roster"] == pack.MODELS
    eligible = [m["model_id"] for m in models if pack.retryable(m["attempts"][0])]
    if len(runs) == 2:
        assert runs[1]["roster"] == eligible
        assert runs[0]["finished_at"] <= runs[1]["started_at"]
    for r in runs:
        digest(r["scanner_summary_sha256"])
        digest(r["scanner_log_sha256"])
        rows = [a for m in models for a in m["attempts"] if a["round"] == r["round"]]
        assert [row["model_id"] for row in rows] == r["roster"]
        times = [timestamp(row["finished_at"]) for row in rows]
        assert times == sorted(set(times))
        assert timestamp(r["started_at"]) < min(times) <= max(times) <= timestamp(r["finished_at"])
        assert r["scanner_exit_code"] == int(any(a["status"] not in {"complete", "skipped"} for a in rows))


def verify_stage1_invariants(stage1: dict, layers: list[int]):
    an = stage1["analysis"]
    assert set(an.keys()) == set(pack.metrics.STORY_SPANS)
    for span in pack.metrics.STORY_SPANS:
        sp = an[span]
        assert set(sp.keys()) == {"underdog_disc", "subversion_s1", "surprisal_s2", "rocky_s3", "anchors_s5"}
        s1 = sp["subversion_s1"]
        for probe_key in ("v_subversion_s1", "v_subversion_orth_surprisal"):
            for method in ("ridge", "mean_diff"):
                pr = s1[probe_key][method]
                assert len(pr["depth_curve"]) == len(layers)
                pack.same(pr["layer0_floor"], pr["depth_curve"][0], f"{span}/{probe_key}/{method}/floor")
                pk = pr["peak"]
                assert pk["layer"] in layers[1:]
                assert pk["refit_layer_counts"]["0"] == 0
                cls = pack.metrics._classify_s1_subversion(pk["sealed"], p_key="joint_p")
                for k, v in cls.items():
                    pack.same(pk[k], v, f"{span}/{probe_key}/{method}/peak.{k}")
                if probe_key == "v_subversion_orth_surprisal":
                    assert abs(pk["cos_with_v_surprisal_at_layer"]) < 1e-10
                    dx = pk["sealed"]["subversion_xor"]["delta"]
                    ds = pk["sealed_surprisal"]["delta"]
                    expected_clean = bool(dx > 0 and abs(ds) <= 0.5 * dx)
                    assert pk["sealed_surprisal_clean"] is expected_clean
                    assert pk["surprisal_clean_subversion_pass"] is bool(pk["symmetric_subversion_pass"] and expected_clean)

        # Verify Rocky regime classification consistency
        rk = sp["rocky_s3"]
        for probe_key in ("v_diegetic_s3", "v_genre_subversion_s3"):
            for method in ("ridge", "mean_diff"):
                for site in ("peak", "layer0_floor"):
                    obj = rk["discovery_probes"][probe_key][method][site]
                    assert obj["rocky_regime"] == pack.metrics._rocky_regime(obj["sealed"])
        for dir_key, sites in rk["zero_shot_projections"].items():
            for site in ("peak", "layer0_floor"):
                obj = sites[site]
                assert obj["rocky_regime"] == pack.metrics._rocky_regime(obj["sealed"])


def verify_stage2_replay(attempt: dict, sub_battery: dict, layers: list[int]):
    metrics = pack.metrics
    s2 = attempt[pack.scan.STAGE2]
    spec = s2["patch_spec"]
    spec_copy = dict(spec)
    checksum = spec_copy.pop("spec_sha256")
    assert pack.scan._hash(spec_copy) == digest(checksum)
    assert spec["L_sub"] in layers[1:-1] and spec["L_ud"] in layers[1:-1] and spec["L_final"] == layers[-1]
    assert abs(spec["cos_orth_with_surprisal_at_L_sub"]) < 1e-12
    assert spec["pass_through_source"] == "exact_copy_of_subversion_s1_at_L_final"
    assert abs(spec["cos_pass_through_with_subversion_s1"] - 1.0) < 1e-12

    # 1. Replay discovery alpha calibration offline from committed public scalar inputs
    cal_in = attempt["stage2_calibration_inputs"]
    disc_base = finite(cal_in["no_patch_disc"], (16, 3))
    disc_pos = {float(m): finite(cal_in["pos"][str(float(m))], (16, 3)) for m in metrics.ALPHA_MULTIPLIERS}
    disc_neg = {float(m): finite(cal_in["neg"][str(float(m))], (16, 3)) for m in metrics.ALPHA_MULTIPLIERS}
    replayed_cal = metrics.calibrate_alpha_discovery(
        disc_base, disc_pos, disc_neg,
        float(spec["median_discovery_resid_norm"]["L_sub"]),
        r_ud=float(spec["median_discovery_resid_norm"]["L_ud"]),
    )
    pack.same(s2["alpha_calibration"], replayed_cal, "stage2/alpha_calibration")

    # 2. Replay all Stage 2 Gate G4 sealed scoring + subgroups + sum_lp offline from committed public scalar inputs
    seal_in = attempt["stage2_sealed_inputs"]
    mean_lp = {k: finite(v, (16, 3)) for k, v in seal_in["mean_lp"].items()}
    sum_lp = {k: finite(v, (16, 3)) for k, v in seal_in["sum_lp"].items()}
    no_patch_end = mean_lp["no_patch_s2_end"]
    sealed_meta = [r for r in sub_battery["creative_steering_setups"] if r["split"] == "sealed"]
    replayed_scoring = metrics.score_stage2_twist_dial(
        {k: v for k, v in mean_lp.items() if k != "no_patch_s2_end"},
        sealed_sum_lp={k: v for k, v in sum_lp.items() if k != "no_patch_s2_end"},
        setups=sealed_meta,
        calibration_ok=replayed_cal["calibration_ok"],
        no_patch_s2_end=no_patch_end,
        seed=pack.OPTIONS["seed"],
    )
    pack.same(s2["scoring"], replayed_scoring, "stage2/scoring")
    pack.same(attempt["verdict"], replayed_scoring["verdict"], "attempt/verdict")

    # 3. Verify guards consistency
    ch = s2["checks"]
    assert ch["reachability"]["rows_changed"] == ch["reachability"]["rows"] >= 2
    assert ch["unpatched_singleton"]["max_abs_logprob_diff"] <= pack.scan.MAX_EQUIV_LOGPROB_DIFF
    assert ch["patched_singleton"]["max_abs_logprob_diff"] <= pack.scan.MAX_EQUIV_LOGPROB_DIFF
    pack.same(ch["zero_hook"], replayed_scoring["zero_hook"], "stage2/checks.zero_hook")
    pack.same(ch["end_of_run_drift"], replayed_scoring["end_of_run_drift"], "stage2/checks.end_of_run_drift")
    assert all(v["all_rows_moved"] for v in ch["per_arm_movement"].values())


def verify_attempt(attempt: dict, model: str, run: dict, sub_battery: dict, sub_digest: str, ud_digest: str):
    scan = pack.scan
    assert attempt["model_id"] == model and attempt["status"] in pack.STATUS
    assert attempt["round"] == run["round"]
    digest(attempt["scanner_report_sha256"])
    allowed = {label for _, label in pack.ERROR_RULES} | {pack.GENERIC_ERROR}
    assert all(err in allowed or pack.ERROR_LITERAL.fullmatch(err) for err in attempt["errors"].values())

    if attempt["status"] == "skipped":
        assert attempt["ndif_deployment_level"] not in {"HOT", "WARM"}
        assert "checkpoint_id" not in attempt
        return

    ident = attempt["identity"]
    assert scan._hash(ident) == digest(attempt["checkpoint_id"])
    digest(attempt["identity_sha256"])
    assert ident["model_id"] == model
    assert ident["subversion_battery_sha256"] == sub_digest
    assert ident["underdog_battery_sha256"] == ud_digest
    assert re.fullmatch(r"[a-f0-9]{40}", ident["hf_revision"])
    assert ident["cache_revision"] == scan.CACHE_REVISION
    assert ident["layers"] == scan.depth_grid_9(ident["layers"][-1])
    assert type(ident["width"]) is int and ident["width"] > 0

    s1_sh = attempt["stage1_shards"]
    assert set(s1_sh.keys()) == set(scan.STAGE1_PASSES)
    for src, ent in s1_sh.items():
        digest(ent["fingerprint"])
        digest(ent["manifest_sha256"])
        assert len(ent["shards"]) == ent["expected_batches"]
        for sh in ent["shards"]:
            digest(sh["sha256"])
            assert timestamp(sh["written_utc"]) <= attempt["finished_at"]
        assert ent["equivalence"]["min_residual_cos"] >= scan.MIN_RESIDUAL_COS

    verify_stage1_invariants(attempt[scan.STAGE1], ident["layers"])
    verify_stage2_replay(attempt, sub_battery, ident["layers"])

    if scan.STAGE2_GEN in attempt and attempt[scan.STAGE2_GEN].get("status") == "complete":
        gen = attempt[scan.STAGE2_GEN]
        assert gen["n_setups"] == 8 and len(gen["setups"]) == 8
        assert gen["max_new_tokens"] == scan.GEN_MAX_NEW_TOKENS
        expected_ids = [s["setup_id"] for s in scan.select_generation_setups(sub_battery)]
        assert [s["setup_id"] for s in gen["setups"]] == expected_ids


def verify_private_cache(cache: Path, models: list[dict], sub_battery: dict, sub_digest: str, ud_battery: dict, ud_digest: str):
    checks = []
    for model in models:
        repo = model["model_id"]
        for attempt in model["attempts"]:
            if "checkpoint_id" not in attempt:
                continue
            ckpt = attempt["checkpoint_id"]
            replayed = pack.replay_model_from_cache(
                cache, repo, ckpt, sub_battery, sub_digest, ud_battery, ud_digest,
            )
            pack.same(
                pack.without_direction_hashes(pack._strip_live_only_fields(replayed)[pack.scan.STAGE1]),
                pack.without_direction_hashes(pack._strip_live_only_fields(attempt)[pack.scan.STAGE1]),
                f"{repo}/cache_stage1",
            )
            pack.same(replayed[pack.scan.STAGE2], attempt[pack.scan.STAGE2], f"{repo}/cache_stage2")
            if pack.scan.STAGE2_GEN in attempt:
                pack.same(replayed[pack.scan.STAGE2_GEN], attempt[pack.scan.STAGE2_GEN], f"{repo}/cache_gen")
            pack.same(replayed["verdict"], attempt["verdict"], f"{repo}/cache_verdict")
            checks.append(f"{repo}: private-shard --analyze-only exact replay")
    return checks


def verify_gfm_tables(text: str, label: str) -> int:
    """Verify every Markdown table has identical unescaped pipe counts across header, delimiter, and rows."""
    lines = text.splitlines()
    n_tables = 0
    i = 0
    while i < len(lines):
        if lines[i].startswith("|"):
            block_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                block_lines.append((i + 1, lines[i]))
                i += 1
            assert len(block_lines) >= 2, f"{label}: malformed table at line {block_lines[0][0]}"
            expected_pipes = len(re.findall(r"(?<!\\)\|", block_lines[0][1]))
            assert expected_pipes >= 3, f"{label}: table header too narrow at line {block_lines[0][0]}"
            delim_cells = [c.strip() for c in block_lines[1][1].strip().strip("|").split("|")]
            assert len(delim_cells) == expected_pipes - 1 and all(c == "---" for c in delim_cells), (
                f"{label}: invalid delimiter row at line {block_lines[1][0]}"
            )
            for lineno, row in block_lines[1:]:
                pipes = len(re.findall(r"(?<!\\)\|", row))
                assert pipes == expected_pipes, (
                    f"{label}: line {lineno} has {pipes} unescaped pipes, expected {expected_pipes}: {row[:120]}"
                )
            n_tables += 1
        else:
            i += 1
    assert n_tables >= 1, f"{label}: expected at least one GFM table"
    return n_tables


def verify(cache: Path | None = None):
    sub_battery, sub_sha, ud_battery, ud_sha = pack.scan.load_batteries()
    index, models = tables.load()
    assert index["study_id"] == "M017" and index["base_commit"] == pack.BASE
    assert index["subversion_battery_sha256"] == sub_sha == pack.scan.SUBVERSION_BATTERY_SHA256
    assert index["underdog_battery_sha256"] == ud_sha == pack.scan.UNDERDOG_BATTERY_SHA256
    pack.same(index["options"], pack.OPTIONS)
    pack.same(index["cost"], pack.COST)

    dry = index["dry_run"]
    assert re.fullmatch(r"[a-f0-9]{40}", index["preregistration_commit"])
    assert timestamp(index["preregistration_recorded_at"]) <= timestamp(dry["started_at"]) <= timestamp(dry["finished_at"])
    assert timestamp(dry["finished_at"]) < timestamp(index["invocations"][0]["started_at"])
    digest(dry["log_sha256"])
    assert dry["exit_code"] == 0
    assert dry["subversion_battery_sha256"] == sub_sha and dry["underdog_battery_sha256"] == ud_sha
    assert dry["models"] == pack.MODELS
    expected_budget = pack.scan.batch_budget(
        sub_battery, ud_battery, pack.OPTIONS["batch_size"],
        with_generations=pack.OPTIONS["with_generations"],
        gen_batch_size=pack.OPTIONS["gen_batch_size"],
    )
    pack.same(dry["stages"], expected_budget["stages"])
    assert dry["forward_batches_per_model"] == expected_budget["forward_batches_per_model"]

    assert set(index["sha256"]) == set(pack.PINNED)
    for rel, pin in index["sha256"].items():
        assert pack.sha(pack.ROOT / rel) == digest(pin), rel

    readme = (pack.HERE / "README.md").read_text(encoding="utf-8")
    assert hashlib.sha256(tables.block(readme, "preregistration").encode("utf-8")).hexdigest() == digest(
        index["preregistration_sha256"]
    )
    verify_manifest(index, pack.OUT / "scale_summary.json")
    checks = ["frozen batteries, engine, costs, preregistration SHA-256, and task pins"]

    verify_invocations(index, models)
    checks.append("serial invocation chronology and retry eligibility")

    assert [m["model_id"] for m in models] == pack.MODELS
    expected_files = {"scale_summary.json"}
    for pin, model in zip(index["models"], models, strict=True):
        repo = model["model_id"]
        filename = f"{pack.slug(repo)}.json"
        expected_files.add(filename)
        assert pin["model_id"] == repo and pin["filename"] == filename
        assert pack.sha(pack.OUT / filename) == digest(pin["sha256"])
        assert model["subversion_battery_sha256"] == sub_sha
        assert model["underdog_battery_sha256"] == ud_sha
        attempts = model["attempts"]
        assert [a["round"] for a in attempts] in ([1], [1, 2])
        pack.same(pin["statuses"], [a["status"] for a in attempts])
        checks.append(f"{repo}: file digest and attempt ledger")
        for i, attempt in enumerate(attempts):
            verify_attempt(attempt, repo, index["invocations"][i], sub_battery, sub_sha, ud_sha)
            checks.append(f"{repo}: Round {i + 1} Stage 1 invariants & Stage 2 calibration/G4 replay")
    assert {p.name for p in pack.OUT.iterdir()} == expected_files
    assert not any(p.suffix == ".npz" for p in pack.OUT.rglob("*")), "Private .npz found in public results!"

    report = (pack.HERE / "report.md").read_text(encoding="utf-8")
    for label, content in tables.sections(index, models).items():
        assert tables.block(report, label) == content + "\n", label
        checks.append(f"report {label} exact byte match")
    assert tables.block(readme, "findings") == tables.block(report, "findings")
    checks.append("README findings exact byte match")

    n_readme_tables = verify_gfm_tables(readme, "README.md")
    n_report_tables = verify_gfm_tables(report, "report.md")
    checks.append(f"GFM table pipe integrity ({n_readme_tables} README, {n_report_tables} report)")

    if cache is not None:
        checks.extend(verify_private_cache(cache, models, sub_battery, sub_sha, ud_battery, ud_sha))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None, help="Optional private shard cache for full --analyze-only replay")
    args = parser.parse_args()
    checks = verify(cache=args.cache)
    for item in checks:
        print(f"PASS {item}")
    print(f"{len(checks)}/{len(checks)} M017 audit checks passed")


if __name__ == "__main__":
    main()
