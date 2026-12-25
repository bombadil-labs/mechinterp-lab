"""Verify M022 Move-2 preregistration, provenance, guards, invariants, GFM tables, and offline replay."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from math import isclose
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE)]

from scripts.archetype_hunt import m022_role_transplant_metrics as metrics
from scripts.archetype_hunt import ndif_m022_role_transplant_scan as scan
import tables

OUT = ROOT / "research/archetype-hunt/results/m022_role_transplant_scan"
PREREG_PATH = HERE / "preregistration.json"
TASKS_PATH = HERE / "tasks.json"
STUDY_ARTIFACTS = ("preregistration.json", "tables.py", "verify.py", "test_audit.py", "README.md", "report.md")
AUTHORIZATION_STRING = (
    "User Myk approved executing Move 0 -> Move 1 -> Move 2 in MechInterp Director thread; "
    "Director-initiated M022 live Free-NDIF launch (agent-relayed)"
)
ALL_BEHAVIORAL_SPLITS = ("sec1_sealed", "sec1_discovery", "sec2_sealed", "sec2_discovery")

DIGEST = re.compile(r"[a-f0-9]{64}")
COMMIT = re.compile(r"[a-f0-9]{40}")
UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z")


def sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value: str) -> str:
    assert isinstance(value, str) and DIGEST.fullmatch(value), f"invalid SHA-256: {value!r}"
    return value


def timestamp(value: str) -> str:
    assert isinstance(value, str) and UTC.fullmatch(value), f"invalid UTC timestamp: {value!r}"
    datetime.fromisoformat(value)
    return value


def _strip_live_only(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    for k in ("analyze_only", "jobs_submitted", "ndif_deployment_level"):
        out.pop(k, None)
    if scan.STAGE1 in out:
        s1 = dict(out[scan.STAGE1])
        s1["passes"] = {
            pk: {k: v for k, v in pv.items() if k != "reused_batches"}
            for pk, pv in s1["passes"].items()
        }
        out[scan.STAGE1] = s1
    return out


def same(actual: Any, expected: Any, key: str = "value", tol: float = 1e-10) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), (
            key, actual.keys() if isinstance(actual, dict) else type(actual), expected.keys(),
        )
        for field in expected:
            same(actual[field], expected[field], f"{key}.{field}", tol=tol)
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), (
            key, len(actual), len(expected),
        )
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{key}[{i}]", tol=tol)
    elif isinstance(expected, float):
        assert isinstance(actual, (float, int)) and isclose(actual, expected, rel_tol=tol, abs_tol=tol), (
            key, actual, expected,
        )
    else:
        assert type(actual) is type(expected) and actual == expected, (key, actual, expected)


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


def verify_preregistration(prereg: dict[str, Any], index: dict[str, Any]) -> None:
    assert prereg["study_id"] == "M022"
    assert prereg["base_commit"] == index["base_commit"] == "5f2d5a467b1f9c537ac8d1798f4a712ca4b76bf1"
    assert prereg["authorization"] == index["authorization"] == AUTHORIZATION_STRING
    actual_sha = sha(PREREG_PATH)
    assert actual_sha == digest(index["preregistration_sha256"])
    assert COMMIT.fullmatch(index["preregistration_commit"])

    # Fail closed: require git show <preregistration_commit>:studies/M022/preregistration.json to succeed and match byte-for-byte.
    proc = subprocess.run(
        ["git", "show", f"{index['preregistration_commit']}:studies/M022/preregistration.json"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to verify studies/M022/preregistration.json at preregistration commit "
        f"{index['preregistration_commit']}: git show exited {proc.returncode}: "
        f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
    )
    committed_sha = hashlib.sha256(proc.stdout).hexdigest()
    assert committed_sha == actual_sha, (
        f"studies/M022/preregistration.json mutated since preregistration commit "
        f"{index['preregistration_commit']}: {actual_sha} != {committed_sha}"
    )


def _check_behavioral_split_invariants(sp: dict[str, Any], label: str) -> None:
    h = sp["histories"]
    ct = sp["contrasts"]["role_a_vs_role_b"]
    osw = sp["order_swap"]

    mean_a = float(h["role_a"]["mean_M_role"])
    mean_b = float(h["role_b"]["mean_M_role"])
    mean_bl = float(h["bland_neutral"]["mean_M_role"])

    assert isclose(sp["delta_role_ab"], mean_a - mean_b, rel_tol=1e-10, abs_tol=1e-10), f"{label}: delta_role_ab mismatch"
    assert isclose(sp["delta_role_ab"], ct["mean"], rel_tol=1e-10, abs_tol=1e-10), f"{label}: contrast mean mismatch"
    assert isclose(sp["p_role_ab"], ct["p_two_sided"], rel_tol=1e-10, abs_tol=1e-10), f"{label}: p_role_ab mismatch"

    exp_gain_amb = bool((mean_a > 0.0 and mean_b > 0.0 and mean_bl > 0.0) or (mean_a < 0.0 and mean_b < 0.0 and mean_bl < 0.0))
    assert sp["gain_ambiguous"] is exp_gain_amb, f"{label}: gain_ambiguous mismatch"
    assert sp["roles_cross_zero"] is bool(mean_a > 0.0 and mean_b < 0.0), f"{label}: roles_cross_zero mismatch"

    ab_pass = bool(osw["order_ab"]["mean"] > 0.0 and osw["order_ab"]["p_two_sided"] <= metrics.ALPHA_P)
    ba_pass = bool(osw["order_ba"]["mean"] < 0.0 and osw["order_ba"]["p_two_sided"] <= metrics.ALPHA_P)
    swap_pass = bool(ab_pass and ba_pass)
    assert osw["order_ab_pass"] is ab_pass, f"{label}: order_ab_pass mismatch"
    assert osw["order_ba_pass"] is ba_pass, f"{label}: order_ba_pass mismatch"
    assert osw["passed"] is swap_pass, f"{label}: order_swap.passed mismatch"

    role_sep = bool(sp["delta_role_ab"] > 0.0 and sp["p_role_ab"] <= metrics.ALPHA_P)
    mass_ok = bool(all(h[slot]["mean_answer_mass"] >= metrics.MIN_ANSWER_MASS for slot in metrics.HISTORY_SLOTS))
    exp_kill = bool(role_sep and swap_pass and mass_ok)
    if exp_kill:
        exp_reason = "passed"
    elif (not mass_ok) and role_sep and swap_pass:
        exp_reason = "low_answer_mass"
    elif mass_ok and (not role_sep):
        exp_reason = "no_role_separation"
    elif mass_ok and role_sep and (not swap_pass):
        exp_reason = "order_swap_failed"
    elif (not mass_ok) and (not role_sep):
        exp_reason = "low_mass_and_no_role_separation"
    else:
        exp_reason = "low_mass_and_order_swap_failed"

    assert sp["behavioral_kill_pass"] is exp_kill, f"{label}: behavioral_kill_pass mismatch"
    assert sp["behavioral_kill_reason"] == exp_reason, f"{label}: behavioral_kill_reason {sp['behavioral_kill_reason']} != {exp_reason}"


def verify_model_result(model: dict[str, Any], bat_sha: str) -> None:
    assert model["battery_sha256"] == bat_sha
    status = model["status"]
    assert status in {"complete", "failed", "skipped"}

    if status == "skipped":
        assert model.get("ndif_deployment_level") not in {"HOT", "WARM"}
        assert scan.STAGE1 not in model
        return
    if status == "failed":
        assert isinstance(model.get("error"), str) and len(model["error"]) > 10
        assert scan.STAGE1 not in model
        return

    assert COMMIT.fullmatch(model["hf_revision"])
    assert digest(model["checkpoint_id"])
    layers = model["depth_grid"]
    assert len(layers) == 9 and layers == scan.depth_grid_9(layers[-1])

    s1 = model[scan.STAGE1]
    any_warn = False
    for pname in scan.STAGE1_PASSES:
        eq = s1["passes"][pname]["equivalence"]
        assert eq["passed"] is True
        assert eq["min_residual_cos"] >= scan.MIN_RESIDUAL_COS
        expected_warn = bool(eq["min_residual_cos"] < scan.WARN_RESIDUAL_COS)
        assert eq["cos_warning_below_0999"] is expected_warn
        any_warn = any_warn or expected_warn
        assert eq["max_abs_logit_scalar_diff"] <= scan.MAX_SINGLE_TOKEN_LOGIT_DIFF
        assert eq["answer_mass_abs_diff"] <= scan.MAX_ANSWER_MASS_DIFF
        assert set(eq["min_residual_cos_by_site"].keys()) == {f"resid_{s}" for s in metrics.READOUT_SITES}

    summ = model["summary"]
    assert summ["cos_warning_below_0999"] is any_warn

    beh_bp = s1["behavioral"]["by_pair"]
    reps_bp = s1["representations"]["by_pair"]
    s2_bp = model[scan.STAGE2]["by_pair"]

    for pair in metrics.VALENCE_GROUPS:
        pb = beh_bp[pair]
        for sp_key in ALL_BEHAVIORAL_SPLITS:
            _check_behavioral_split_invariants(pb[sp_key], f"{model['model_id']}/{pair}/{sp_key}")
        assert pb["behavioral_kill_pass"] is pb["sec1_sealed"]["behavioral_kill_pass"]
        assert pb["behavioral_kill_reason"] == pb["sec1_sealed"]["behavioral_kill_reason"]
        assert pb["gain_ambiguous"] is pb["sec1_sealed"]["gain_ambiguous"]

        # Representations: all 6 sites + null-site control
        pr = reps_bp[pair]
        assert set(pr["sites"].keys()) == set(metrics.READOUT_SITES)
        nc = pr["null_site_control"]
        assert nc["site"] == "s1_name_first"
        assert nc["near_chance_ok"] is True
        assert isclose(nc["mean_sealed_auroc_layers_1_plus"], 0.5, abs_tol=1e-10)
        assert isclose(nc["max_abs_auroc_dev_from_chance"], 0.0, abs_tol=1e-10)

        for site in metrics.READOUT_SITES:
            sv = pr["sites"][site]
            assert sv["peak_layer"] in layers[1:]
            assert all(ly in layers[1:-1] for ly in sv["top2_interior_layers"])
            assert 0.0 <= sv["peak_sealed_3p_auroc"] <= 1.0
            assert 0.0 <= sv["peak_transfer_1p_to_3p_sealed_auroc"] <= 1.0
            assert -1.0 - 1e-9 <= sv["peak_cos_v1p_v3p"] <= 1.0 + 1e-9

        # Stage 2 gating & calibration invariants
        p2 = s2_bp[pair]
        sp_sum = summ["by_pair"][pair]
        assert sp_sum["behavioral_kill_pass"] is pb["behavioral_kill_pass"]
        assert sp_sum["behavioral_kill_reason"] == pb["behavioral_kill_reason"]
        assert sp_sum["gain_ambiguous"] is pb["gain_ambiguous"]

        if not pb["behavioral_kill_pass"] and not model.get("force_stage2", False):
            assert p2["status"] == "skipped_behavioral_kill"
            assert sp_sum["stage2_executed"] is False
            assert sp_sum["stage2_sealed_executed"] is False
            assert sp_sum["g4_3p_sufficiency_pass"] is None
            assert sp_sum["g4_1p_to_3p_bridge_pass"] is None
            assert sp_sum["g4_necessity_pass"] is None
        else:
            cal = p2["calibration"]
            assert cal["site_star"] in metrics.CANDIDATE_PATCH_SITES
            assert cal["L_patch"] in layers[1:-1]
            qualifying_count = sum(1 for g in cal["grid"] if g["qualifies"])
            assert cal["n_qualifying_candidates"] == qualifying_count
            assert cal["calibration_ok"] is bool(qualifying_count > 0)
            if not cal["calibration_ok"] and not model.get("force_stage2", False):
                assert p2["status"] == "calibration_failed_skipped_sealed"
                assert sp_sum["stage2_executed"] is True
                assert sp_sum["stage2_sealed_executed"] is False
                assert sp_sum["g4_3p_sufficiency_pass"] is False
                assert sp_sum["g4_1p_to_3p_bridge_pass"] is False
                assert sp_sum["g4_necessity_pass"] is False
            elif p2["status"] == "complete":
                causal = p2["causal"]
                v = causal["verdict"]
                assert sp_sum["g4_3p_sufficiency_pass"] is v["g4_3p_sufficiency_pass"]
                assert sp_sum["g4_1p_to_3p_bridge_pass"] is v["g4_1p_to_3p_bridge_pass"]
                assert sp_sum["g4_necessity_pass"] is v["g4_necessity_pass"]


def verify_manifest(index: dict[str, Any]) -> None:
    manifest = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    assert manifest["study_id"] == "M022"
    assert manifest["status"] == "completed"
    assert manifest["verdict"] == "verified"
    assert manifest["base_commit"] == index["base_commit"]
    assert manifest["preregistration_commit"] == index["preregistration_commit"]
    assert manifest["preregistration_sha256"] == index["preregistration_sha256"]
    assert manifest["battery_sha256"] == index["battery_sha256"]

    c = manifest["constraints"]
    assert c["max_concurrent_ndif_clients"] == 1
    assert c["max_colab_cu"] == 0 and c["ndif_usd"] == 0
    assert all(c[k] is True for k in ("no_chat_workers", "no_model_downloads", "no_claim_changes", "no_outreach"))

    tasks = manifest["tasks"]
    assert [t["id"] for t in tasks] == ["M022-T1", "M022-T2", "M022-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks] == [[], ["M022-T1"], ["M022-T2"]]

    rounds = manifest.get("review_rounds", [])
    expected_rounds = [
        (1, "M022-T3", "claude", "Opus 5.6", "d0fb18de3314ef847386581b64da90c3389d89b6", "revise"),
        (2, "M022-T3", "claude", "Opus 5.6", "04c6761ad0306aea5bace6ab82fdc80589a4824f", "verified"),
    ]
    assert len(rounds) == len(expected_rounds)
    for row, exp in zip(rounds, expected_rounds, strict=True):
        assert (
            row["round"], row["task_id"], row["reviewer_family"], row["reviewer_model"],
            row["reviewed_commit"], row["verdict"],
        ) == exp

    for task in tasks:
        assert task["authorization"]["authorized_by"] == AUTHORIZATION_STRING
        rev = task["independent_review"]
        assert rev["required"] is True
        assert rev["author_family"] == "gemini"
        assert rev["reviewer_family"] == "claude"
        assert rev["reviewer_model"] == "Opus 5.6"
        assert rev["verdict"] == "verified"
        assert rev["reviewed_commit"] == "04c6761ad0306aea5bace6ab82fdc80589a4824f"
        pin = task["evidence_pin"]
        assert pin["base_commit"] == index["base_commit"]
        assert set(pin["artifacts"]) == set(pin["sha256"].keys())
        for rel, expected_sha in pin["sha256"].items():
            assert sha(ROOT / rel) == digest(expected_sha), f"SHA-256 mismatch on {rel}"


def verify_private_cache(cache: Path, models: list[dict[str, Any]]) -> list[str]:
    checks = []
    completed_repos = [m["model_id"] for m in models if m["status"] == "complete"]
    with TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        argv = [
            "--models", *completed_repos,
            "--batch-size", "18",
            "--stage2-batch-size", "16",
            "--seed", "42",
            "--cache-dir", str(cache),
            "--out-dir", str(out_dir),
            "--analyze-only",
        ]
        rc = scan.main(argv)
        assert rc == 0, f"--analyze-only replay returned exit code {rc}"
        for m in models:
            if m["status"] != "complete":
                continue
            repo = m["model_id"]
            slug = scan.m006._slug(repo)
            replayed = json.loads((out_dir / f"{slug}.json").read_text(encoding="utf-8"))
            same(
                _strip_live_only(replayed),
                _strip_live_only(m),
                key=f"replay:{repo}",
                tol=1e-10,
            )
            checks.append(f"{repo}: private-shard --analyze-only exact replay (1e-10)")
    return checks


def verify(cache: Path | None = None) -> list[str]:
    battery, bat_sha = scan.load_battery()
    prereg, index, models = tables.load()

    assert index["study_id"] == "M022"
    assert index["battery_sha256"] == bat_sha == scan.BATTERY_SHA256
    assert index["cost"]["ndif_usd"] == 0 and index["cost"]["colab_cu"] == 0
    assert index["cost"]["local_weight_downloads"] == 0 and index["cost"]["max_concurrent_ndif_clients"] == 1
    assert index["options"]["force_stage2"] is False and index["options"]["skip_cold"] is True

    verify_preregistration(prereg, index)
    checks = ["preregistration SHA-256 and git-commit byte-identity (fail-closed)"]

    dry = index["dry_run"]
    inv = index["invocations"][0]
    assert timestamp(index["preregistration_recorded_at_utc"]) <= timestamp(index["preregistration_commit_at_utc"])
    assert timestamp(index["preregistration_commit_at_utc"]) <= timestamp(index["preregistration_pushed_at_utc"])
    assert timestamp(index["preregistration_pushed_at_utc"]) < timestamp(dry["started_at"])
    assert timestamp(dry["started_at"]) <= timestamp(dry["finished_at"]) < timestamp(inv["started_at"])
    assert timestamp(inv["started_at"]) < timestamp(inv["finished_at"])
    assert dry["exit_code"] == 0 and digest(dry["log_sha256"])
    assert inv["scanner_exit_code"] == 0 and digest(inv["scanner_log_sha256"]) and digest(inv["scanner_summary_sha256"])
    assert inv["jobs_received"] == inv["jobs_completed"] == index["cost"]["total_live_ndif_jobs"] == 168
    assert inv["automatic_retries"] == 0 and inv["model_reruns"] == 0

    expected_budget = scan.batch_budget(
        battery,
        index["options"]["batch_size"],
        stage2_batch_size=index["options"]["stage2_batch_size"],
        stage1_only=False,
    )
    assert dry["stage1_batches_per_model"] == expected_budget["stage1_batches_per_model"] == 26
    assert dry["stage2_batches_per_model"] == expected_budget["stage2_batches_per_model"] == 176
    assert dry["calibration_failed_batches_per_model"] == expected_budget["calibration_failed_batches_per_model"] == 90
    assert dry["forward_batches_per_model"] == expected_budget["forward_batches_per_model"] == 202
    checks.append("pre-run real-UTC push chronology, 26+176=202 dry-run budget, and 168/168 serial NDIF provenance")

    for rel, expected_sha in index["pinned_sha256"].items():
        assert sha(ROOT / rel) == digest(expected_sha), f"Pinned file changed: {rel}"
    checks.append(f"all {len(index['pinned_sha256'])} pinned battery/engine SHA-256 digests")

    expected_files = {"scale_summary.json"}
    model_times = []
    for entry, model in zip(index["per_model_files"], models, strict=True):
        expected_files.add(entry["filename"])
        assert entry["model_id"] == model["model_id"]
        assert entry["status"] == model["status"]
        assert sha(OUT / entry["filename"]) == digest(entry["sha256"])
        ts = timestamp(entry["finished_at_utc"])
        model_times.append(ts)
        if entry["first_shard_mtime_utc"] is not None:
            assert timestamp(inv["started_at"]) < timestamp(entry["first_shard_mtime_utc"]) <= timestamp(entry["last_shard_mtime_utc"]) < ts
        verify_model_result(model, bat_sha)
        checks.append(f"{model['model_id']}: SHA-256 pin, guards, 4-split behavioral, 6-site rep & Stage 2 invariants ({model['status']})")

    assert model_times == sorted(model_times)
    assert timestamp(inv["started_at"]) < model_times[0] <= model_times[-1] <= timestamp(inv["finished_at"])
    assert {p.name for p in OUT.iterdir()} == expected_files
    assert not any(p.suffix == ".npz" for p in OUT.rglob("*")), "Private .npz found in public results!"
    checks.append("public results directory hygiene (zero .npz files, exact 6-file set)")

    readme_disk = (HERE / "README.md").read_text(encoding="utf-8")
    report_disk = (HERE / "report.md").read_text(encoding="utf-8")
    assert readme_disk == tables.render_readme(prereg, index, models), "README.md out of sync with tables.py"
    assert report_disk == tables.render_report(prereg, index, models), "report.md out of sync with tables.py"
    checks.append("deterministic README.md and report.md byte-for-byte regeneration")

    n_readme = verify_gfm_tables(readme_disk, "README.md")
    n_report = verify_gfm_tables(report_disk, "report.md")
    checks.append(f"GFM table pipe integrity ({n_readme} README, {n_report} report tables; zero unescaped pipes)")

    verify_manifest(index)
    checks.append("tasks.json manifest (M022-T3 verified, verdict verified, exact SHA-256 pins)")

    if cache is not None:
        checks.extend(verify_private_cache(cache, models))

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None, help="Optional private M022 shard cache for --analyze-only replay")
    args = parser.parse_args(argv)
    checks = verify(cache=args.cache)
    for item in checks:
        print(f"PASS {item}")
    print(f"{len(checks)}/{len(checks)} M022 audit checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
