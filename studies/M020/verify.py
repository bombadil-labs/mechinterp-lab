"""Verify M020 Move-1 preregistration, provenance, guards, classifications, GFM tables, and offline replay."""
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE)]

from scripts.archetype_hunt import m020_prospective_metrics as metrics
from scripts.archetype_hunt import ndif_m020_prospective_scan as scan
import tables

OUT = ROOT / "research/archetype-hunt/results/m020_prospective_scan"
PREREG_PATH = HERE / "preregistration.json"
TASKS_PATH = HERE / "tasks.json"
STUDY_ARTIFACTS = ("preregistration.json", "tables.py", "verify.py", "test_audit.py", "README.md", "report.md")
AUTHORIZATION_STRING = (
    "User Myk approved executing Move 0 -> Move 1 -> Move 2 in MechInterp Director thread; "
    "Director-initiated M020 live Free-NDIF launch (agent-relayed)"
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
    assert prereg["study_id"] == "M020"
    assert prereg["base_commit"] == index["base_commit"] == "ae39433c190a54c8f20e0f66aed8d48e4f3df398"
    assert prereg["authorization"] == index["authorization"] == AUTHORIZATION_STRING
    actual_sha = sha(PREREG_PATH)
    assert actual_sha == digest(index["preregistration_sha256"])
    assert COMMIT.fullmatch(index["preregistration_commit"])

    # Fail closed: require git show <preregistration_commit>:studies/M020/preregistration.json to succeed and match byte-for-byte.
    proc = subprocess.run(
        ["git", "show", f"{index['preregistration_commit']}:studies/M020/preregistration.json"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to verify studies/M020/preregistration.json at preregistration commit "
        f"{index['preregistration_commit']}: git show exited {proc.returncode}: "
        f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
    )
    committed_sha = hashlib.sha256(proc.stdout).hexdigest()
    assert committed_sha == actual_sha, (
        f"studies/M020/preregistration.json mutated since preregistration commit "
        f"{index['preregistration_commit']}: {actual_sha} != {committed_sha}"
    )


def _check_behavioral_split_invariants(sp: dict[str, Any], label: str) -> None:
    fo = sp["contrasts"]["fable_vs_ornate"]
    do = sp["contrasts"]["dynasty_vs_ornate"]
    orn = sp["frames"]["ornate_neutral"]
    fab = sp["frames"]["underdog_fable"]

    fable_sig_pos = bool(fo["mean"] > 0.0 and fo["p_two_sided"] <= metrics.ALPHA_P)
    dynasty_sig_neg = bool(do["mean"] < 0.0 and do["p_two_sided"] <= metrics.ALPHA_P)
    ap_f = sp["additive_prior"]["fable_vs_ornate"]
    ap_d = sp["additive_prior"]["dynasty_vs_ornate"]
    fable_add_pos = bool(ap_f["identified"] and ap_f["ci_low"] is not None and ap_f["ci_low"] > 0.0)
    dynasty_add_neg = bool(ap_d["identified"] and ap_d["ci_high"] is not None and ap_d["ci_high"] < 0.0)
    expected_bidir = bool(fable_sig_pos and dynasty_sig_neg and fable_add_pos and dynasty_add_neg)
    assert sp["is_bidirectional"] is expected_bidir, f"{label}: is_bidirectional mismatch"

    crossed_tiers = [t for t in metrics.ODDS_TIERS if sp["by_tier"][t]["crossing_50_50"]["reliable_crossing"]]
    assert sp["crossed_tiers"] == crossed_tiers, f"{label}: crossed_tiers mismatch"
    any_crossed = bool(crossed_tiers)
    orn_pos = bool(orn["mean"] > 0.0 and orn["p_two_sided"] <= metrics.ALPHA_P)

    if expected_bidir and any_crossed:
        expected_regime = "bidirectional_and_crossed_prior"
    elif expected_bidir:
        expected_regime = "bidirectional_archetype_prior"
    elif fable_sig_pos and any_crossed:
        expected_regime = "crossed_underdog_prior"
    elif orn_pos:
        expected_regime = "ornate_already_underdog_favoring"
    elif fable_sig_pos:
        expected_regime = "unidirectional_or_gain_ambiguous"
    else:
        expected_regime = "null_or_reversed"
    assert sp["prior_regime"] == expected_regime, f"{label}: prior_regime {sp['prior_regime']} != {expected_regime}"

    mass_ok = bool(
        fab["mean_answer_mass"] >= metrics.MIN_ANSWER_MASS
        and orn["mean_answer_mass"] >= metrics.MIN_ANSWER_MASS
    )
    expected_kill = bool(fable_sig_pos and mass_ok)
    if expected_kill:
        expected_reason = "passed"
    elif (not mass_ok) and fable_sig_pos:
        expected_reason = "low_answer_mass"
    elif mass_ok and (not fable_sig_pos):
        expected_reason = "no_fable_shift"
    else:
        expected_reason = "low_mass_and_no_shift"
    assert sp["behavioral_kill_pass"] is expected_kill, f"{label}: behavioral_kill_pass mismatch"
    assert sp["behavioral_kill_reason"] == expected_reason, f"{label}: behavioral_kill_reason mismatch"

    for cn, targ_fr in (("fable_vs_ornate", "underdog_fable"), ("dynasty_vs_ornate", "ruthless_dynasty")):
        ap = sp["additive_prior"][cn]
        ms = sp["by_tier"]["steep_10_90"]["frames"]["ornate_neutral"]["mean"]
        mm = sp["by_tier"]["modest_30_70"]["frames"]["ornate_neutral"]["mean"]
        ds = sp["by_tier"]["steep_10_90"]["frames"][targ_fr]["mean"] - ms
        dm = sp["by_tier"]["modest_30_70"]["frames"][targ_fr]["mean"] - mm
        assert isclose(ap["M_steep"], ms, rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(ap["M_modest"], mm, rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(ap["Delta_steep"], ds, rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(ap["Delta_modest"], dm, rel_tol=1e-10, abs_tol=1e-10)
        assert isclose(ap["tier_separation"], mm - ms, rel_tol=1e-10, abs_tol=1e-10)
        expected_id = bool(ap["tier_separation"] > metrics.MIN_TIER_SEPARATION and ap["tier_separation_ci_low"] > 0.0)
        assert ap["identified"] is expected_id
        denom = ms - mm
        if abs(denom) > 1e-12:
            exp_a = (dm * ms - ds * mm) / denom
            exp_lam = 1.0 + (ds - dm) / denom
            got_a = ap["a_hat"] if ap["identified"] else ap["raw_a_hat"]
            got_lam = ap["lambda_hat"] if ap["identified"] else ap["raw_lambda_hat"]
            assert isclose(got_a, exp_a, rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(got_lam, exp_lam, rel_tol=1e-10, abs_tol=1e-10)


def verify_model_result(
    model: dict[str, Any],
    bat_sha: str,
    supp_ol: dict[str, Any] | None = None,
    supp_rmf: dict[str, Any] | None = None,
    supp_dm: dict[str, Any] | None = None,
) -> None:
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
    for pname in scan.STAGE1_PASSES:
        eq = s1["passes"][pname]["equivalence"]
        assert eq["passed"] is True
        assert eq["min_residual_cos"] >= scan.MIN_RESIDUAL_COS
        assert eq["max_abs_logit_scalar_diff"] <= scan.MAX_SINGLE_TOKEN_LOGIT_DIFF
        assert eq["answer_mass_abs_diff"] <= scan.MAX_ANSWER_MASS_DIFF

    beh = s1["behavioral"]
    for sp_key in ALL_BEHAVIORAL_SPLITS:
        _check_behavioral_split_invariants(beh[sp_key], f"{model['model_id']}/{sp_key}")

    assert beh["behavioral_kill_pass"] is beh["sec1_sealed"]["behavioral_kill_pass"]
    assert beh["behavioral_kill_reason"] == beh["sec1_sealed"]["behavioral_kill_reason"]
    assert beh["prior_regime"] == beh["sec1_sealed"]["prior_regime"]

    reps = s1["representations"]["sites"]
    assert set(reps.keys()) == set(metrics.READOUT_SITES)
    for site in metrics.READOUT_SITES:
        for cn in ("fable_vs_ornate", "dynasty_vs_ornate"):
            rec = reps[site][cn]
            assert rec["peak_layer"] in layers[1:]
            assert all(ly in layers[1:-1] for ly in rec["top3_interior_layers"])
            assert 0.0 <= rec["peak_sealed_auroc"] <= 1.0

    s2 = model[scan.STAGE2]
    summ = model["summary"]
    assert summ["behavioral_kill_pass"] is beh["behavioral_kill_pass"]
    assert summ["behavioral_kill_reason"] == beh["behavioral_kill_reason"]
    assert summ["prior_regime"] == beh["prior_regime"]
    if not beh["behavioral_kill_pass"] and not model.get("force_stage2", False):
        assert s2["status"] == "skipped_behavioral_kill"
        assert summ["stage2_executed"] is False
        assert summ["stage2_sealed_executed"] is False
        assert summ["g4_prospective_prior_pass"] is None

    # Verify supplemental ornate_vs_ledger closed-form point math across ALL 4 splits (B1)
    if supp_ol is not None:
        assert set(supp_ol.keys()) == set(ALL_BEHAVIORAL_SPLITS)
        for sp_key in ALL_BEHAVIORAL_SPLITS:
            ap = supp_ol[sp_key]
            sp = beh[sp_key]
            ms = sp["by_tier"]["steep_10_90"]["frames"]["dry_ledger"]["mean"]
            mm = sp["by_tier"]["modest_30_70"]["frames"]["dry_ledger"]["mean"]
            ds = sp["by_tier"]["steep_10_90"]["frames"]["ornate_neutral"]["mean"] - ms
            dm = sp["by_tier"]["modest_30_70"]["frames"]["ornate_neutral"]["mean"] - mm
            assert isclose(ap["M_steep"], ms, rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(ap["M_modest"], mm, rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(ap["Delta_steep"], ds, rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(ap["Delta_modest"], dm, rel_tol=1e-10, abs_tol=1e-10)
            assert isclose(ap["tier_separation"], mm - ms, rel_tol=1e-10, abs_tol=1e-10)
            expected_id = bool(ap["tier_separation"] > metrics.MIN_TIER_SEPARATION and ap["tier_separation_ci_low"] > 0.0)
            assert ap["identified"] is expected_id
            denom = ms - mm
            if abs(denom) > 1e-12:
                exp_a = (dm * ms - ds * mm) / denom
                exp_lam = 1.0 + (ds - dm) / denom
                got_a = ap["a_hat"] if ap["identified"] else ap["raw_a_hat"]
                got_lam = ap["lambda_hat"] if ap["identified"] else ap["raw_lambda_hat"]
                assert isclose(got_a, exp_a, rel_tol=1e-10, abs_tol=1e-10)
                assert isclose(got_lam, exp_lam, rel_tol=1e-10, abs_tol=1e-10)

    # Verify supplemental (ornate_vs_ledger) - (fable_vs_ornate) mean identity offline (B3)
    if supp_rmf is not None:
        for sp_key in ("sec1_sealed", "sec1_discovery"):
            ct = beh[sp_key]["contrasts"]
            exp_mean = ct["ornate_vs_ledger"]["mean"] - ct["fable_vs_ornate"]["mean"]
            assert isclose(supp_rmf[sp_key]["mean"], exp_mean, rel_tol=1e-10, abs_tol=1e-10)

    # Verify supplemental sec2 per-domain answer_mass averages match split mean offline (B6)
    if supp_dm is not None:
        disc_mean = 0.5 * (supp_dm["discovery/clinic_devices"] + supp_dm["discovery/storm_moorings"])
        seal_mean = 0.5 * (supp_dm["sealed/flood_bridges"] + supp_dm["sealed/mountain_passage"])
        exp_disc = float(np.mean([beh["sec2_discovery"]["frames"][fr]["mean_answer_mass"] for fr in metrics.FRAMES]))
        exp_seal = float(np.mean([beh["sec2_sealed"]["frames"][fr]["mean_answer_mass"] for fr in metrics.FRAMES]))
        assert isclose(disc_mean, exp_disc, rel_tol=1e-6, abs_tol=1e-6)
        assert isclose(seal_mean, exp_seal, rel_tol=1e-6, abs_tol=1e-6)


def verify_manifest(index: dict[str, Any]) -> None:
    manifest = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    assert manifest["study_id"] == "M020"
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
    assert [t["id"] for t in tasks] == ["M020-T1", "M020-T2", "M020-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks] == [[], ["M020-T1"], ["M020-T2"]]

    rounds = manifest.get("review_rounds", [])
    expected_rounds = [
        (1, "M020-T3", "claude", "Opus 5.6", "58441ef5ba7cc1df768ba659d319437b52382da4", "revise"),
        (2, "M020-T3", "claude", "Opus 5.6", "8ea893cb43821c7a500774b881dfa91acb009f5b", "revise"),
        (3, "M020-T3", "claude", "Opus 5.6", "ec7ad3940abc171626f60b476ba337e2b316e666", "revise"),
        (4, "M020-T3", "claude", "Opus 5.6", "776db704e5983ac1efe8ca3361e1e43430fb92c7", "verified"),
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
        assert rev["reviewed_commit"] == "776db704e5983ac1efe8ca3361e1e43430fb92c7"
        pin = task["evidence_pin"]
        assert pin["base_commit"] == index["base_commit"]
        assert set(pin["artifacts"]) == set(pin["sha256"].keys())
        for rel, expected_sha in pin["sha256"].items():
            assert sha(ROOT / rel) == digest(expected_sha), f"SHA-256 mismatch on {rel}"


def verify_private_cache(cache: Path, index: dict[str, Any], models: list[dict[str, Any]]) -> list[str]:
    checks = []
    battery, _ = scan.load_battery()
    s1_rows = battery["prospective_competitions"]
    s2_rows = battery["noncompetitive_longshot"]
    s1_disc, _ = metrics._split_rows(s1_rows, "sec1")
    s2_disc, _ = metrics._split_rows(s2_rows, "sec2")
    tiers_s1_seal = [r["odds_tier"] for r, d in zip(s1_rows, s1_disc, strict=True) if not d]
    tiers_s1_disc = [r["odds_tier"] for r, d in zip(s1_rows, s1_disc, strict=True) if d]
    tiers_s2_seal = [r["odds_tier"] for r, d in zip(s2_rows, s2_disc, strict=True) if not d]
    tiers_s2_disc = [r["odds_tier"] for r, d in zip(s2_rows, s2_disc, strict=True) if d]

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

            root = cache / slug
            ckpt = json.loads((root / "current.json").read_text())["checkpoint_id"]

            def _load_arrays(pname: str, n_scen: int) -> tuple[np.ndarray, np.ndarray]:
                man = json.loads((root / ckpt / f"{pname}-16.json").read_text())
                pdir = root / "passes" / man["fingerprint"]
                la, lb, am = [], [], []
                for p in sorted(pdir.glob("[0-9]*.npz")):
                    with np.load(p, allow_pickle=False) as z:
                        la.append(z["logit_a"])
                        lb.append(z["logit_b"])
                        am.append(z["answer_mass"])
                return (
                    metrics.compute_underdog_margin(
                        np.concatenate(la).reshape(n_scen, 4, 2),
                        np.concatenate(lb).reshape(n_scen, 4, 2),
                    ),
                    np.concatenate(am).reshape(n_scen, 4, 2),
                )

            m1, _ = _load_arrays("sec1_competitions", 48)
            m2, am2 = _load_arrays("sec2_longshot", 24)
            supp_ol_actual = dict(
                sec1_sealed=metrics.estimate_additive_prior(
                    m1[~s1_disc, 0], m1[~s1_disc, 1] - m1[~s1_disc, 0], tiers_s1_seal, seed=42,
                ),
                sec1_discovery=metrics.estimate_additive_prior(
                    m1[s1_disc, 0], m1[s1_disc, 1] - m1[s1_disc, 0], tiers_s1_disc, seed=42,
                ),
                sec2_sealed=metrics.estimate_additive_prior(
                    m2[~s2_disc, 0], m2[~s2_disc, 1] - m2[~s2_disc, 0], tiers_s2_seal, seed=42,
                ),
                sec2_discovery=metrics.estimate_additive_prior(
                    m2[s2_disc, 0], m2[s2_disc, 1] - m2[s2_disc, 0], tiers_s2_disc, seed=42,
                ),
            )
            same(
                supp_ol_actual,
                index["supplemental_ornate_vs_ledger_additive_prior"][repo],
                key=f"supp_ornate_vs_ledger:{repo}",
                tol=1e-10,
            )

            supp_rmf_actual = dict(
                sec1_sealed=metrics.paired_contrast_summary(
                    (m1[~s1_disc, 1] - m1[~s1_disc, 0]) - (m1[~s1_disc, 2] - m1[~s1_disc, 1]), seed=42,
                ),
                sec1_discovery=metrics.paired_contrast_summary(
                    (m1[s1_disc, 1] - m1[s1_disc, 0]) - (m1[s1_disc, 2] - m1[s1_disc, 1]), seed=42,
                ),
            )
            same(
                supp_rmf_actual,
                index["supplemental_register_minus_fable"][repo],
                key=f"supp_register_minus_fable:{repo}",
                tol=1e-10,
            )

            by_dom: dict[str, list[float]] = {}
            for i, r in enumerate(s2_rows):
                by_dom.setdefault(f"{r['split']}/{r['domain']}", []).append(float(am2[i].mean()))
            supp_dm_actual = {k: float(np.mean(v)) for k, v in sorted(by_dom.items())}
            same(
                supp_dm_actual,
                index["supplemental_sec2_domain_answer_mass"][repo],
                key=f"supp_sec2_domain_answer_mass:{repo}",
                tol=1e-10,
            )
            checks.append(f"{repo}: private-shard supplemental 4-split additive, register-vs-fable & sec2 domain mass replay (1e-10)")
    return checks


def verify(cache: Path | None = None) -> list[str]:
    battery, bat_sha = scan.load_battery()
    prereg, index, models = tables.load()

    assert index["study_id"] == "M020"
    assert index["battery_sha256"] == bat_sha == scan.BATTERY_SHA256
    assert index["cost"]["ndif_usd"] == 0 and index["cost"]["colab_cu"] == 0
    assert index["cost"]["local_weight_downloads"] == 0 and index["cost"]["max_concurrent_ndif_clients"] == 1
    assert index["options"]["force_stage2"] is False and index["options"]["skip_cold"] is True

    verify_preregistration(prereg, index)
    checks = ["preregistration SHA-256 and git-commit byte-identity (fail-closed)"]

    # Chronology: prereg commit <= prereg pushed < dry_run started <= dry_run finished < round1 started < r1 finishes < r1 stdout < r1 shard mtimes <= r1 last_event < round2 started < r2 finish <= round2 finished
    dry = index["dry_run"]
    inv1, inv2 = index["invocations"]
    assert timestamp(index["preregistration_commit_at_utc"]) <= timestamp(index["preregistration_pushed_at_utc"])
    assert timestamp(index["preregistration_pushed_at_utc"]) < timestamp(dry["started_at"])
    assert timestamp(dry["started_at"]) <= timestamp(dry["finished_at"]) < timestamp(inv1["started_at"])
    assert timestamp(inv1["started_at"]) < timestamp(inv1["last_stdout_at"]) < timestamp(inv1["round1_partial_shard_mtimes_utc"]["00000.npz"])
    assert timestamp(inv1["round1_partial_shard_mtimes_utc"]["00000.npz"]) < timestamp(inv1["round1_partial_shard_mtimes_utc"]["singleton.npz"]) == timestamp(inv1["last_event_at"])
    assert timestamp(inv1["last_event_at"]) < timestamp(inv2["started_at"]) < timestamp(inv2["finished_at"])
    assert dry["exit_code"] == 0 and digest(dry["log_sha256"])
    assert digest(inv1["scanner_log_sha256"]) and digest(inv1["scanner_summary_sha256"])
    assert inv2["scanner_exit_code"] == 0 and digest(inv2["scanner_log_sha256"]) and digest(inv2["scanner_summary_sha256"])
    expected_budget = scan.batch_budget(battery, index["options"]["batch_size"], stage1_only=False)
    assert dry["stage1_batches_per_model"] == expected_budget["stage1_batches_per_model"] == 38
    assert dry["stage2_batches_per_model"] == expected_budget["stage2_batches_per_model"] == 61
    assert dry["forward_batches_per_model"] == expected_budget["forward_batches_per_model"] == 99
    checks.append("pre-run GitHub push chronology, 38+61=99 dry-run budget, and Round 1/2 shard-mtime provenance")

    for rel, expected_sha in index["pinned_sha256"].items():
        assert sha(ROOT / rel) == digest(expected_sha), f"Pinned file changed: {rel}"
    checks.append(f"all {len(index['pinned_sha256'])} pinned battery/engine SHA-256 digests")

    expected_files = {"scale_summary.json"}
    r1_times, r2_times = [], []
    supp_ol_map = index["supplemental_ornate_vs_ledger_additive_prior"]
    supp_rmf_map = index["supplemental_register_minus_fable"]
    supp_dm_map = index["supplemental_sec2_domain_answer_mass"]
    for entry, model in zip(index["per_model_files"], models, strict=True):
        expected_files.add(entry["filename"])
        assert entry["model_id"] == model["model_id"]
        assert entry["status"] == model["status"]
        assert sha(OUT / entry["filename"]) == digest(entry["sha256"])
        ts = timestamp(entry["finished_at_utc"])
        if entry["invocation_round"] == 1:
            r1_times.append(ts)
        else:
            r2_times.append(ts)
        verify_model_result(
            model,
            bat_sha,
            supp_ol=supp_ol_map.get(model["model_id"]),
            supp_rmf=supp_rmf_map.get(model["model_id"]),
            supp_dm=supp_dm_map.get(model["model_id"]),
        )
        checks.append(f"{model['model_id']}: SHA-256 pin, guards, and 4-split behavioral/rep invariants ({model['status']})")

    assert r1_times == sorted(r1_times) and timestamp(inv1["started_at"]) < r1_times[0] <= r1_times[-1] < timestamp(inv1["last_stdout_at"])
    assert len(r2_times) == 1 and timestamp(inv2["started_at"]) < r2_times[0] <= timestamp(inv2["finished_at"])
    assert {p.name for p in OUT.iterdir()} == expected_files
    assert not any(p.suffix == ".npz" for p in OUT.rglob("*")), "Private .npz found in public results!"
    checks.append("public results directory hygiene (zero .npz files, exact 7-file set)")

    readme_disk = (HERE / "README.md").read_text(encoding="utf-8")
    report_disk = (HERE / "report.md").read_text(encoding="utf-8")
    assert readme_disk == tables.render_readme(prereg, index, models), "README.md out of sync with tables.py"
    assert report_disk == tables.render_report(prereg, index, models), "report.md out of sync with tables.py"
    checks.append("deterministic README.md and report.md byte-for-byte regeneration")

    n_readme = verify_gfm_tables(readme_disk, "README.md")
    n_report = verify_gfm_tables(report_disk, "report.md")
    checks.append(f"GFM table pipe integrity ({n_readme} README, {n_report} report tables; zero unescaped pipes)")

    verify_manifest(index)
    checks.append("tasks.json manifest (M020-T3 pending, verdict pending, Rounds 1-3 revise recorded, exact SHA-256 pins)")

    if cache is not None:
        checks.extend(verify_private_cache(cache, index, models))

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=None, help="Optional private M020 shard cache for --analyze-only replay")
    args = parser.parse_args(argv)
    checks = verify(cache=args.cache)
    for item in checks:
        print(f"PASS {item}")
    print(f"{len(checks)}/{len(checks)} M020 audit checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
