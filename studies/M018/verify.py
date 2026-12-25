"""Verify M018 Move-0 preregistration, provenance, guards, classifications, GFM tables, and offline replay."""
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

from scripts.archetype_hunt import m018_surprisal_metrics as metrics
from scripts.archetype_hunt import ndif_m018_surprisal_scan as scan
import tables

OUT = ROOT / "research/archetype-hunt/results/m018_surprisal_scan"
PREREG_PATH = HERE / "preregistration.json"
TASKS_PATH = HERE / "tasks.json"
STUDY_ARTIFACTS = ("preregistration.json", "tables.py", "verify.py", "test_audit.py", "README.md", "report.md")
AUTHORIZATION_STRING = (
    "User Myk approved executing Move 0 -> Move 1 -> Move 2 in MechInterp Director thread; "
    "Director-initiated M018 live Free-NDIF launch (agent-relayed)"
)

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
    if "passes" in out:
        out["passes"] = {
            pk: {k: v for k, v in pv.items() if k != "reused_batches"}
            for pk, pv in out["passes"].items()
        }
    return out


def _strip_vec_sha(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_vec_sha(v) for k, v in value.items() if k != "sha256"}
    if isinstance(value, list):
        return [_strip_vec_sha(v) for v in value]
    return value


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
    assert prereg["study_id"] == "M018"
    assert prereg["base_commit"] == index["base_commit"] == "bf11b13561a849fd450c3fa2b60e4228bc81515a"
    assert prereg["authorization"] == index["authorization"] == AUTHORIZATION_STRING
    actual_sha = sha(PREREG_PATH)
    assert actual_sha == digest(index["preregistration_sha256"])
    assert COMMIT.fullmatch(index["preregistration_commit"])

    # Fail closed: require git show <preregistration_commit>:studies/M018/preregistration.json to succeed and match byte-for-byte.
    proc = subprocess.run(
        ["git", "show", f"{index['preregistration_commit']}:studies/M018/preregistration.json"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to verify studies/M018/preregistration.json at preregistration commit "
        f"{index['preregistration_commit']}: git show exited {proc.returncode}: "
        f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
    )
    committed_sha = hashlib.sha256(proc.stdout).hexdigest()
    assert committed_sha == actual_sha, (
        f"studies/M018/preregistration.json mutated since preregistration commit "
        f"{index['preregistration_commit']}: {actual_sha} != {committed_sha}"
    )


def verify_model_result(model: dict[str, Any], sub_sha: str, ud_sha: str) -> None:
    assert model["subversion_battery_sha256"] == sub_sha
    assert model["underdog_battery_sha256"] == ud_sha
    status = model["status"]
    assert status in {"complete", "failed", "skipped"}

    if status == "skipped":
        assert model.get("ndif_deployment_level") not in {"HOT", "WARM"}
        assert "analysis" not in model
        return
    if status == "failed":
        assert isinstance(model.get("error"), str) and len(model["error"]) > 10
        assert "analysis" not in model
        return

    # Completed model checks
    assert re.fullmatch(r"[a-f0-9]{40}", model["hf_revision"])
    assert digest(model["checkpoint_id"])
    layers = model["depth_grid"]
    assert len(layers) == 9 and layers == scan.depth_grid_9(layers[-1])

    # 1. Singleton equivalence guards
    for pass_name in scan.M018_PASSES:
        eq = model["passes"][pass_name]["equivalence"]
        assert eq["passed"] is True
        assert eq["min_residual_cos"] >= scan.MIN_RESIDUAL_COS
        assert eq["max_abs_mean_nll_diff"] <= scan.MAX_MEAN_NLL_DIFF
        assert eq["s3_diff_mean_diff"] <= eq["s3_diff_mean_limit"]
        assert eq["max_abs_sum_nll_diff"] >= 0.0

    # 2. M017 cross-check never failed
    xc = model.get("m017_crosscheck")
    assert xc is not None and xc["crosscheck_status"] in {"passed", "unavailable"}
    if xc["crosscheck_status"] == "passed":
        assert xc["passed"] is True
        for p in ("underdog_disc", "rocky_s3"):
            assert xc["passes"][p]["min_cos"] >= scan.MIN_RESIDUAL_COS

    # 3. Analysis A verdict classification consistency across all datasets, readouts, layers, metrics
    aa = model["analysis"]["analysis_a_prediction_error_exhaust"]
    for ds in ("underdog_all", "rocky_s3"):
        for sp in ("story_last", "s3_last"):
            block = aa[ds][sp]
            assert block["L_star"] in layers[1:]
            for entry in [block["peak"], *block["cross_layer_profile"]]:
                raw = entry["raw_parity"]
                for mname, mv in entry["by_surprisal"].items():
                    rd = mv["residualized_disc_beta"]
                    recomputed = metrics.classify_exhaust_verdict(
                        delta_raw=raw["delta"],
                        p_raw=raw["p_two_sided"],
                        delta_resid=rd["delta"],
                        p_resid=rd["p_two_sided"],
                        attenuation_frac=mv["attenuation_frac"],
                        attenuation_ci_low=mv["attenuation_ci_low"],
                        attenuation_ci_high=mv["attenuation_ci_high"],
                    )
                    assert mv["exhaust_verdict"] == rd["exhaust_verdict"] == recomputed, (
                        f"{model['model_id']}/{ds}/{sp}/L{entry['layer']}/{mname}: "
                        f"{mv['exhaust_verdict']} != {recomputed}"
                    )

    # 4. Analysis B regime classification consistency across all 3 splits
    ab = model["analysis"]["analysis_b_rocky_genre_prior"]
    for split_name in ("sealed", "discovery", "all_exploratory"):
        sp = ab["splits"][split_name]
        recomputed_regime = metrics.classify_rocky_prior_regime(
            m_prosp_ledger_mean=sp["M_prosp_ledger"]["delta"],
            p_ledger=sp["M_prosp_ledger"]["p_two_sided"],
            m_prosp_fable_mean=sp["M_prosp_fable"]["delta"],
            p_fable=sp["M_prosp_fable"]["p_two_sided"],
            delta_m_prosp=sp["delta_M_prosp"]["delta"],
            p_delta_m_prosp=sp["delta_M_prosp"]["p_two_sided"],
            delta_nll_upset=sp["delta_nll_upset"]["delta"],
            delta_nll_expected=sp["delta_nll_expected"]["delta"],
        )
        assert sp["rocky_prior_regime"] == recomputed_regime, (
            f"{model['model_id']}/B/{split_name}: {sp['rocky_prior_regime']} != {recomputed_regime}"
        )
        assert sp["full_nll_invariance_max_abs_diff"] < 1e-4
    assert ab["rocky_prior_regime"] == ab["splits"]["sealed"]["rocky_prior_regime"]

    # 5. Analysis C status-cue verdict consistency
    ac = model["analysis"]["analysis_c_status_cue_control"]
    for ev in (ac["s2_last"]["peak"], ac["story_last"]["peak"], ac["v_status_s2_on_story_last"]):
        led = ev["dry_ledger"]
        fab = ev["underdog_fable"]
        diff = ev["fable_minus_ledger"]
        led_ok = bool(led["delta"] > 0.0 and led["p_two_sided"] <= 0.05)
        fab_ok = bool(fab["delta"] > 0.0 and fab["p_two_sided"] <= 0.05)
        if led_ok and fab["delta"] < led["delta"] and diff["p_two_sided"] <= 0.05:
            expected_v = "weaker_cue_detected"
        elif led_ok and fab_ok and ev["ratio_ci_low"] is not None and ev["ratio_ci_low"] >= 0.85:
            expected_v = "parity_supported"
        else:
            expected_v = "inconclusive_or_not_detected"
        assert ev["status_cue_verdict"] == expected_v, (
            f"{model['model_id']}/C: {ev['status_cue_verdict']} != {expected_v}"
        )
    assert ac["status_cue_verdict"] == ac["s2_last"]["peak"]["status_cue_verdict"]

    # 6. Top-level summary matches deep analysis
    s = model["summary"]
    assert s["underdog_story_last_full_nll_verdict"] == aa["underdog_all"]["story_last"]["peak"]["by_surprisal"]["s3_full_nll"]["exhaust_verdict"]
    assert s["underdog_story_last_diff_nll_verdict"] == aa["underdog_all"]["story_last"]["peak"]["by_surprisal"]["s3_diff_nll"]["exhaust_verdict"]
    assert s["underdog_s3_last_full_nll_verdict"] == aa["underdog_all"]["s3_last"]["peak"]["by_surprisal"]["s3_full_nll"]["exhaust_verdict"]
    assert s["underdog_s3_last_diff_nll_verdict"] == aa["underdog_all"]["s3_last"]["peak"]["by_surprisal"]["s3_diff_nll"]["exhaust_verdict"]
    assert s["rocky_story_last_post_nll_verdict"] == aa["rocky_s3"]["story_last"]["peak"]["by_surprisal"]["s3_post_prefix_nll"]["exhaust_verdict"]
    assert s["rocky_s3_last_post_nll_verdict"] == aa["rocky_s3"]["s3_last"]["peak"]["by_surprisal"]["s3_post_prefix_nll"]["exhaust_verdict"]
    assert s["rocky_prior_regime"] == ab["rocky_prior_regime"]
    assert s["status_cue_verdict"] == ac["status_cue_verdict"]


def verify_manifest(index: dict[str, Any]) -> None:
    manifest = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    assert manifest["study_id"] == "M018"
    assert manifest["status"] == "completed"
    assert manifest["verdict"] == "verified"
    assert manifest["base_commit"] == index["base_commit"]
    assert manifest["preregistration_commit"] == index["preregistration_commit"]
    assert manifest["preregistration_sha256"] == index["preregistration_sha256"]
    assert manifest["subversion_battery_sha256"] == index["subversion_battery_sha256"]
    assert manifest["underdog_battery_sha256"] == index["underdog_battery_sha256"]

    c = manifest["constraints"]
    assert c["max_concurrent_ndif_clients"] == 1
    assert c["max_colab_cu"] == 0 and c["ndif_usd"] == 0
    assert all(c[k] is True for k in ("no_chat_workers", "no_model_downloads", "no_claim_changes", "no_outreach"))

    tasks = manifest["tasks"]
    assert [t["id"] for t in tasks] == ["M018-T1", "M018-T2", "M018-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks] == [[], ["M018-T1"], ["M018-T2"]]

    rounds = manifest.get("review_rounds", [])
    expected_rounds = [
        (1, "M018-T3", "claude", "Opus 5.6", "ef6630a84b9efd30369fa4d119bc64715f25177e", "revise"),
        (2, "M018-T3", "claude", "Opus 5.6", "b95295edad515a4e8debcfeeec54a0aeb603ef8e", "revise"),
        (3, "M018-T3", "claude", "Opus 5.6", "63234d56a1ee2d76925897cb1475739972272cfe", "verified"),
    ]
    assert len(rounds) == len(expected_rounds)
    for row, expected in zip(rounds, expected_rounds, strict=True):
        assert (
            row["round"], row["task_id"], row["reviewer_family"], row["reviewer_model"],
            row["reviewed_commit"], row["verdict"],
        ) == expected

    for task in tasks:
        assert task["authorization"]["authorized_by"] == AUTHORIZATION_STRING
        rev = task["independent_review"]
        assert rev["required"] is True
        assert rev["author_family"] == "gemini"
        assert rev["reviewer_family"] == "claude"
        assert rev["reviewer_model"] == "Opus 5.6"
        assert rev["verdict"] == "verified"
        assert rev["reviewed_commit"] == "63234d56a1ee2d76925897cb1475739972272cfe"
        pin = task["evidence_pin"]
        assert pin["base_commit"] == index["base_commit"]
        assert set(pin["artifacts"]) == set(pin["sha256"].keys())
        for rel, expected_sha in pin["sha256"].items():
            assert sha(ROOT / rel) == digest(expected_sha), f"SHA-256 mismatch on {rel}"


def verify_private_cache(cache: Path, models: list[dict[str, Any]], m017_cache: Path | None) -> list[str]:
    checks = []
    with TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        completed_repos = [m["model_id"] for m in models if m["status"] == "complete"]
        argv = [
            "--models", *completed_repos,
            "--batch-size", "16",
            "--seed", "42",
            "--cache-dir", str(cache),
            "--out-dir", str(out_dir),
            "--analyze-only",
        ]
        if m017_cache is not None and m017_cache.is_dir():
            argv.extend(["--m017-cache-dir", str(m017_cache)])
        rc = scan.main(argv)
        assert rc == 0, f"--analyze-only replay returned exit code {rc}"
        for m in models:
            if m["status"] != "complete":
                continue
            slug = scan.m006._slug(m["model_id"])
            replayed = json.loads((out_dir / f"{slug}.json").read_text(encoding="utf-8"))
            same(
                _strip_vec_sha(_strip_live_only(replayed)),
                _strip_vec_sha(_strip_live_only(m)),
                key=f"replay:{m['model_id']}",
                tol=1e-10,
            )
            checks.append(f"{m['model_id']}: private-shard --analyze-only exact replay (1e-10)")
    return checks


def verify(cache: Path | None = None, m017_cache: Path | None = None) -> list[str]:
    sub_battery, sub_sha, ud_battery, ud_sha = scan.load_batteries()
    prereg, index, models = tables.load()

    assert index["study_id"] == "M018"
    assert index["subversion_battery_sha256"] == sub_sha == scan.SUBVERSION_BATTERY_SHA256
    assert index["underdog_battery_sha256"] == ud_sha == scan.UNDERDOG_BATTERY_SHA256
    assert index["cost"]["ndif_usd"] == 0 and index["cost"]["colab_cu"] == 0
    assert index["cost"]["local_weight_downloads"] == 0 and index["cost"]["max_concurrent_ndif_clients"] == 1

    verify_preregistration(prereg, index)
    checks = ["preregistration SHA-256 and git-commit byte-identity"]

    # Chronology: prereg pushed < dry_run started <= dry_run finished < round1 started < model finishes <= round1 finished
    dry = index["dry_run"]
    inv = index["invocations"][0]
    assert timestamp(index["preregistration_pushed_at_utc"]) < timestamp(dry["started_at"])
    assert timestamp(dry["started_at"]) <= timestamp(dry["finished_at"]) < timestamp(inv["started_at"])
    assert timestamp(inv["started_at"]) < timestamp(inv["finished_at"])
    assert dry["exit_code"] == 0 and digest(dry["log_sha256"])
    expected_budget = scan.batch_budget(sub_battery, ud_battery, index["options"]["batch_size"])
    assert dry["forward_batches_per_model"] == expected_budget["forward_batches_per_model"] == 22
    checks.append("pre-run GitHub push chronology and 22-batch dry-run budget")

    # Pinned engine & battery SHA-256s
    for rel, expected_sha in index["pinned_sha256"].items():
        assert sha(ROOT / rel) == digest(expected_sha), f"Pinned file changed: {rel}"
    checks.append(f"all {len(index['pinned_sha256'])} pinned battery/engine SHA-256 digests")

    # Public results directory hygiene & per-model pins
    expected_files = {"scale_summary.json"}
    finish_times = []
    for entry, model in zip(index["per_model_files"], models, strict=True):
        expected_files.add(entry["filename"])
        assert entry["model_id"] == model["model_id"]
        assert entry["status"] == model["status"]
        assert sha(OUT / entry["filename"]) == digest(entry["sha256"])
        finish_times.append(timestamp(entry["finished_at_utc"]))
        verify_model_result(model, sub_sha, ud_sha)
        checks.append(f"{model['model_id']}: SHA-256 pin, guards, and A/B/C verdict consistency ({model['status']})")
    assert finish_times == sorted(finish_times)
    assert timestamp(inv["started_at"]) < finish_times[0] <= finish_times[-1] <= timestamp(inv["finished_at"])
    assert {p.name for p in OUT.iterdir()} == expected_files
    assert not any(p.suffix == ".npz" for p in OUT.rglob("*")), "Private .npz found in public results!"
    checks.append("public results directory hygiene (zero .npz files, exact file set)")

    # Deterministic table/document regeneration
    readme_disk = (HERE / "README.md").read_text(encoding="utf-8")
    report_disk = (HERE / "report.md").read_text(encoding="utf-8")
    assert readme_disk == tables.render_readme(prereg, index, models), "README.md out of sync with tables.py"
    assert report_disk == tables.render_report(prereg, index, models), "report.md out of sync with tables.py"
    checks.append("deterministic README.md and report.md byte-for-byte regeneration")

    # GFM table pipe hygiene
    n_readme = verify_gfm_tables(readme_disk, "README.md")
    n_report = verify_gfm_tables(report_disk, "report.md")
    checks.append(f"GFM table pipe integrity ({n_readme} README, {n_report} report tables; zero unescaped pipes)")

    # Manifest & task graph (M018-T3 completed, overall verdict verified)
    verify_manifest(index)
    checks.append("tasks.json manifest (M018-T3 verified, verdict verified, exact SHA-256 pins)")

    if cache is not None:
        m017_dir = m017_cache if m017_cache is not None else Path(prereg["execution_options"]["m017_cache_dir"])
        checks.extend(verify_private_cache(cache, models, m017_dir))

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None, help="Optional private M018 shard cache for --analyze-only replay")
    parser.add_argument("--m017-cache", type=Path, default=None, help="Optional read-only M017 cache for cross-check during replay")
    args = parser.parse_args(argv)
    checks = verify(cache=args.cache, m017_cache=args.m017_cache)
    for item in checks:
        print(f"PASS {item}")
    print(f"{len(checks)}/{len(checks)} M018 audit checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
