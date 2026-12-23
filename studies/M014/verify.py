"""Verify M014 provenance, Stage 1/Stage 2 offline replays, M013 cross-check, and report bytes."""
from __future__ import annotations

from collections import Counter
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


def digest(value):
    assert isinstance(value, str) and DIGEST.fullmatch(value), f"invalid SHA-256: {value!r}"
    return value


def timestamp(value):
    assert isinstance(value, str) and UTC.fullmatch(value), f"invalid UTC timestamp: {value!r}"
    datetime.fromisoformat(value)
    return value


def finite(values, shape):
    array = np.asarray(values, dtype=float)
    assert array.shape == shape and np.isfinite(array).all(), (array.shape, shape)
    return array


def verify_manifest(index, summary_path):
    manifest = pack.read(pack.HERE / "tasks.json")
    assert manifest["study_id"] == "M014"
    assert manifest["status"] == "completed" and manifest["verdict"] == "verified"
    assert manifest["base_commit"] == pack.BASE
    assert manifest["battery_sha256"] == index["battery_sha256"]
    c = manifest["constraints"]
    assert c["max_concurrent_ndif_clients"] == 1 and c["max_model_retries"] == 1
    assert c["max_seconds_per_attempt"] == 2400
    assert c["max_colab_cu"] == c["ndif_usd"] == 0
    assert all(c[k] is True for k in ("no_chat_workers", "no_model_downloads", "no_claim_changes", "no_outreach"))

    tasks = manifest["tasks"]
    assert [t["id"] for t in tasks] == ["M014-T1", "M014-T2", "M014-T3"]
    assert [t["status"] for t in tasks] == ["completed", "completed", "completed"]
    assert [t["depends_on"] for t in tasks] == [[], ["M014-T1"], ["M014-T2"]]
    rounds = manifest.get("review_rounds", [])
    expected_rounds = [
        (1, "M014-T3", "claude", "Opus 5.6", "4153dc6475e85c28594d35ca50e425f02f62e1dd", "revise"),
        (2, "M014-T3", "claude", "Opus 5.6", "c8c12a84d2135a64de29e93f6e6bdfe874f7acb0", "revise"),
        (3, "M014-T3", "claude", "Opus 5.6", "c9c482b30ec60e5f062780c2bc71e358819f6d4e", "verified"),
    ]
    assert len(rounds) == len(expected_rounds)
    for row, expected in zip(rounds, expected_rounds, strict=True):
        assert (row["round"], row["task_id"], row["reviewer_family"],
                row["reviewer_model"], row["reviewed_commit"], row["verdict"]) == expected
    public = summary_path.relative_to(pack.ROOT).as_posix()
    study = [f"studies/M014/{f}" for f in pack.STUDY_ARTIFACTS]
    for i, task in enumerate(tasks):
        assert "no human-authored STATE.md commit" in task["authorization"]["authorized_by"]
        rev = task["independent_review"]
        assert rev == dict(required=True, author_family="gemini", reviewer_family="claude",
                           reviewer_model="Opus 5.6",
                           reviewed_commit="c9c482b30ec60e5f062780c2bc71e358819f6d4e",
                           verdict="verified")
        pin = task["evidence_pin"]
        assert pin["base_commit"] == pack.BASE
        expected = [*index["sha256"], public] if i == 0 else [public, *study]
        assert set(pin["artifacts"]) == pin["sha256"].keys() == set(expected)
        for rel, expected_sha in pin["sha256"].items():
            assert pack.sha(pack.ROOT / rel) == digest(expected_sha), rel


def verify_invocations(index, models):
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


def verify_stage1_replay(stage1, replay, battery, layers, seed):
    metrics = pack.metrics
    assert replay.keys() == {"scores", "selections", "refit_nulls"}
    discovery, _ = metrics.m013._split(battery)
    n_train, n_test = int(discovery.sum()), int((~discovery).sum())
    score_iter = iter(replay["scores"])
    sel_iter = iter(replay["selections"])
    refit_iter = iter(replay["refit_nulls"])

    questions = stage1["questions"]
    assert set(questions) == set(metrics.QUESTIONS)
    for question in metrics.QUESTIONS:
        for estimator in ("ridge", "mean_diff"):
            penalties = metrics.m013.PENALTIES if estimator == "ridge" else (0.0,)
            for direction, key in metrics.TARGETS.items():
                probe = questions[question][estimator][direction]
                targets = metrics.CONTRASTS if direction.startswith("v_triumph_q") else (key,)
                rng = np.random.default_rng(seed)
                metrics.m013._signs(rng, n_train, metrics.DRAWS)
                flip = metrics.m013._signs(rng, n_test, metrics.DRAWS)
                assert len(probe["depth_curve"]) == len(layers)
                pack.same(probe["layer0_floor"], probe["depth_curve"][0], f"{question}/{estimator}/{direction}/floor")

                sites = [*probe["depth_curve"], probe["peak"]]
                for site_idx, site in enumerate(sites):
                    is_full_refit = (site_idx in (0, len(layers))
                                     or (question, estimator, direction) in pack.STAGE1_REFIT_FULL_DEPTH)
                    if is_full_refit:
                        sel = next(sel_iter)
                        assert (sel["question"], sel["estimator"], sel["direction"], sel["site_idx"]) == (
                            question, estimator, direction, site_idx)
                        chosen = finite(sel["chosen"], (metrics.DRAWS + 1, 2))
                        assert int(chosen[0, 0]) == site["layer"]
                        assert float(chosen[0, 1]) == (0.0 if estimator == "mean_diff" else site["C"])
                        d_counts = Counter(chosen[1:, 0].astype(int))
                        c_counts = Counter(chosen[1:, 1])
                        pack.same(site["refit_layer_counts"], {str(d): d_counts[d] for d in layers})
                        pack.same(site["refit_penalty_counts"], {str(c): c_counts[c] for c in penalties})
                        if site_idx == len(layers):
                            assert site["refit_layer_counts"]["0"] == 0
                            assert site["layer"] in layers[1:]
                        else:
                            assert site["layer"] == layers[site_idx]

                    rebuilt_sealed = {}
                    for target in targets:
                        sc = next(score_iter)
                        assert (sc["question"], sc["estimator"], sc["direction"], sc["site_idx"], sc["target"]) == (
                            question, estimator, direction, site_idx, target)
                        cells = finite(sc["cells"], (n_test, 4))
                        delta = metrics.m013._effect(cells, target)
                        raw = float(delta.mean())
                        scaled = float(metrics._paired_scale(delta))
                        flip_p = metrics._two_sided(delta @ flip / len(delta), raw)
                        auroc = metrics.m013._pair_auc(cells, target)
                        measured = site["sealed"][target]
                        pack.same(measured["delta"], raw, f"{question}/{estimator}/{direction}/{site_idx}/{target}.delta")
                        pack.same(measured["paired_d"], scaled, f"{question}/{estimator}/{direction}/{site_idx}/{target}.paired_d")
                        pack.same(measured["sign_flip_p"], flip_p, f"{question}/{estimator}/{direction}/{site_idx}/{target}.sign_flip_p")
                        pack.same(measured["auroc"], auroc, f"{question}/{estimator}/{direction}/{site_idx}/{target}.auroc")
                        if is_full_refit:
                            rf = next(refit_iter)
                            assert (rf["question"], rf["estimator"], rf["direction"], rf["site_idx"]) == (
                                question, estimator, direction, site_idx)
                            rm = finite(rf["refit_means"], (metrics.DRAWS,))
                            rs = finite(rf["refit_scaled"], (metrics.DRAWS,))
                            raw_p = metrics._two_sided(rm, raw)
                            scaled_p = metrics._two_sided(rs, scaled)
                            pack.same(measured["raw_refit_p"], raw_p)
                            pack.same(measured["scaled_refit_p"], scaled_p)
                            pack.same(measured["joint_p"], max(flip_p, scaled_p))
                            pack.same(measured["raw_joint_p"], max(flip_p, raw_p))
                            rebuilt_sealed[target] = dict(
                                delta=raw, paired_d=scaled, sign_flip_p=flip_p,
                                scaled_refit_p=scaled_p, raw_refit_p=raw_p,
                                joint_p=max(flip_p, scaled_p), raw_joint_p=max(flip_p, raw_p), auroc=auroc)
                    if targets == metrics.CONTRASTS and is_full_refit:
                        cls = metrics.m013._classify(rebuilt_sealed)
                        for k, v in cls.items():
                            pack.same(site[k], v, f"{question}/{estimator}/{direction}/{site_idx}.{k}")
    assert next(score_iter, None) is None, "unused Stage 1 score inputs"
    assert next(sel_iter, None) is None, "unused Stage 1 selection inputs"
    assert next(refit_iter, None) is None, "unused Stage 1 refit inputs"
    primary = questions[metrics.QUESTIONS[metrics.TRIUMPH]]["ridge"]["v_triumph_q"]
    expected_emerges = bool(primary["peak"]["underdog_triumph_conjunctive_pass"]
                            and not primary["layer0_floor"]["underdog_triumph_conjunctive_pass"])
    assert stage1["observational_conjunction_emerges"] is expected_emerges


def verify_stage2_replay(stage2, margin_inputs, battery, layers, observational_emerges, seed):
    metrics = pack.metrics
    spec = stage2["patch_spec"]
    spec_copy = dict(spec)
    checksum = spec_copy.pop("spec_sha256")
    assert pack.scan._hash(spec_copy) == digest(checksum)
    assert spec["L_patch"] in layers[1:-1]
    assert spec["L_max"] == layers[-1]
    pack.same(spec["normalized_patch_depth"], spec["L_patch"] / spec["L_max"])
    assert spec["discovery_signal_present"] == (spec["discovery_lodo_d"] > 0)
    for site in ("L_patch", "L_max"):
        norm = spec["mean_discovery_triumph_residual_l2_norm"][site]
        pack.same(spec["shift_to_resid_norm_ratio"][site], spec["shift_norms"]["triumph_q"] / norm)
    assert abs(spec["cos_status_outcome_after_orthogonalization"]) < 1e-12

    ch = stage2["checks"]
    assert ch["reachability"]["rows_changed"] == ch["reachability"]["rows"] >= 2
    assert ch["zero_hook"]["pass_bfloat16"] is True
    assert ch["zero_hook"]["max_abs_candidate_logit_diff"] <= 0.125
    assert ch["shortest_singleton"]["max_abs_log_odds_diff"] <= 0.30

    discovery, domains = metrics.m013._split(battery)
    margins = {k: np.asarray(v, dtype=float) for k, v in margin_inputs.items()}
    replayed = metrics.score_causal_interventions(
        margins, domains=domains[~discovery],
        observational_conjunction_emerges=observational_emerges,
        seed=seed, draws=metrics.DRAWS,
    )
    pack.same(stage2["scoring"], replayed, "stage2_scoring")
    return replayed["verdict"]


def verify_attempt(attempt, model, run, battery, previous=None):
    scan = pack.scan
    assert attempt["model_id"] == model and attempt["status"] in pack.STATUS
    assert attempt["round"] == run["round"]
    digest(attempt["scanner_report_sha256"])
    allowed = {label for _, label in pack.ERROR_RULES} | {pack.GENERIC_ERROR}
    assert all(err in allowed or pack.ERROR_LITERAL.fullmatch(err) for err in attempt["errors"].values())
    jobs = attempt["jobs_submitted_at_last_snapshot"]
    assert jobs is None or (type(jobs) is int and jobs >= 0)

    if attempt["status"] == "skipped":
        assert attempt["ndif_deployment_level"] not in {"HOT", "WARM"}
        assert "checkpoint_id" not in attempt and jobs is None
        return

    if "checkpoint_id" in attempt:
        ident = attempt["identity"]
        assert scan._hash(ident) == digest(attempt["checkpoint_id"])
        digest(attempt["identity_sha256"])
        assert ident["model_id"] == model and ident["battery_sha256"] == scan.m013.BATTERY_SHA256
        assert re.fullmatch(r"[a-f0-9]{40}", ident["hf_revision"])
        assert ident["cache_revision"] == scan.CACHE_REVISION
        assert ident["layers"] == scan.m013.depth_grid_9(ident["layers"][-1])
        assert type(ident["width"]) is int and ident["width"] > 0

    s1 = attempt.get("stage1_shards")
    if s1 is not None:
        digest(s1["fingerprint"])
        digest(s1["manifest_sha256"])
        assert s1["batch_size"] == pack.OPTIONS["batch_size"]
        specs = scan.m013.prompt_plans(battery)[scan.m013.BEHAVIOR]
        assert s1["expected_batches"] == len(range(0, len(specs), s1["batch_size"]))
        n_shards = len(s1["shards"])
        assert n_shards <= s1["expected_batches"]
        reused = 0
        prev_s1 = previous.get("stage1_shards", {}) if previous else {}
        for i, shard in enumerate(s1["shards"]):
            assert shard["file"] == f"{i * s1['batch_size']:05d}.npz"
            digest(shard["sha256"])
            written = timestamp(shard["written_utc"])
            assert written <= attempt["finished_at"]
            if written < run["started_at"]:
                assert prev_s1.get("fingerprint") == s1["fingerprint"]
                pack.same(shard, prev_s1["shards"][i], f"reused stage1/{i}")
                reused += 1
        assert s1["preexisting_shards"] == reused
        if n_shards:
            assert s1["equivalence"]["max_abs_log_odds_diff"] <= 0.30
            assert s1["equivalence"]["min_residual_cos"] >= 0.995
            li = s1["logit_inputs"]
            z = finite(li["log_z"], (len(s1["keys"]),))
            logits = finite(li["logits"], (len(z), 2))
            assert np.all(logits <= z[:, None] + 1e-5)
            # Cross-check against committed M013 behavioral logits (within frozen 0.30 nat bf16 tolerance, 0 Yes flips)
            cc = tables.m013_cross_check_stats(attempt)
            assert cc is not None, f"Missing M013 baseline for {model}"
            assert cc["max_abs_margin_diff"] <= 0.30, cc
            assert cc["yes_flips"] == 0, cc

    if scan.STAGE1 in attempt:
        assert s1 is not None and len(s1["shards"]) == s1["expected_batches"]
        assert "stage1_replay_inputs" in attempt
        verify_stage1_replay(attempt[scan.STAGE1], attempt["stage1_replay_inputs"],
                             battery, attempt["identity"]["layers"], pack.OPTIONS["seed"])

    if scan.STAGE2 in attempt:
        s2 = attempt[scan.STAGE2]
        spec = s2["patch_spec"]
        spec_copy = dict(spec)
        checksum = spec_copy.pop("spec_sha256")
        assert scan._hash(spec_copy) == digest(checksum)
        layers = attempt["identity"]["layers"]
        assert spec["L_patch"] in layers[1:-1] and spec["L_max"] == layers[-1]
        if s2.get("status") == "complete":
            assert attempt["status"] == "complete" and not attempt["errors"]
            assert "stage2_margin_inputs" in attempt
            replayed_verdict = verify_stage2_replay(
                s2, attempt["stage2_margin_inputs"], battery,
                layers, attempt[scan.STAGE1]["observational_conjunction_emerges"],
                pack.OPTIONS["seed"],
            )
            pack.same(attempt["verdict"], replayed_verdict, f"{model}/verdict")
        else:
            zh = s2.get("checks", {}).get("zero_hook")
            if zh is not None:
                assert zh["pass_bfloat16"] is False

    if attempt["status"] == "complete":
        assert not attempt["errors"]
        assert scan.STAGE1 in attempt and scan.STAGE2 in attempt and attempt[scan.STAGE2]["status"] == "complete"


def verify():
    battery, sha = pack.scan.m013.load_battery()
    index, models = tables.load()
    assert index["study_id"] == "M014" and index["base_commit"] == pack.BASE
    assert index["battery_sha256"] == sha == pack.scan.m013.BATTERY_SHA256
    pack.same(index["options"], pack.OPTIONS)
    pack.same(index["cost"], pack.COST)

    dry = index["dry_run"]
    assert timestamp(index["preregistration_recorded_at"]) <= timestamp(dry["started_at"]) <= timestamp(dry["finished_at"])
    assert timestamp(dry["finished_at"]) < timestamp(index["invocations"][0]["started_at"])
    digest(dry["log_sha256"])
    assert dry["exit_code"] == 0
    assert dry["battery_sha256"] == sha and dry["models"] == pack.MODELS
    expected_budget = pack.scan.batch_budget(battery, pack.OPTIONS["batch_size"])
    pack.same(dry["stages"], expected_budget["stages"])
    assert dry["forward_batches_per_model"] == expected_budget["forward_batches_per_model"]

    assert set(index["sha256"]) == set(pack.PINNED)
    for rel, pin in index["sha256"].items():
        assert pack.sha(pack.ROOT / rel) == digest(pin), rel

    readme = (pack.HERE / "README.md").read_text(encoding="utf-8")
    assert hashlib.sha256(tables.block(readme, "preregistration").encode("utf-8")).hexdigest() == digest(
        index["preregistration_sha256"])
    verify_manifest(index, pack.OUT / "scale_summary.json")
    checks = ["frozen battery, engine, costs, preregistration SHA-256, and task pins"]

    verify_invocations(index, models)
    checks.append("serial invocation chronology and Round 2 retry eligibility")

    assert [m["model_id"] for m in models] == pack.MODELS
    expected_files = {"scale_summary.json"}
    for pin, model in zip(index["models"], models, strict=True):
        repo = model["model_id"]
        filename = f"{pack.slug(repo)}.json"
        expected_files.add(filename)
        assert pin["model_id"] == repo and pin["filename"] == filename
        assert pack.sha(pack.OUT / filename) == digest(pin["sha256"])
        assert model["battery_sha256"] == sha
        attempts = model["attempts"]
        assert [a["round"] for a in attempts] in ([1], [1, 2])
        pack.same(pin["statuses"], [a["status"] for a in attempts])
        checks.append(f"{repo}: file digest and attempt ledger")
        for i, attempt in enumerate(attempts):
            verify_attempt(attempt, repo, index["invocations"][i], battery, attempts[0] if i else None)
            checks.append(f"{repo}: Round {i + 1} shard, M013 cross-check, and replay audit")
    assert {p.name for p in pack.OUT.iterdir()} == expected_files

    report = (pack.HERE / "report.md").read_text(encoding="utf-8")
    for label, content in tables.sections(index, models).items():
        assert tables.block(report, label) == content + "\n", label
        checks.append(f"report {label} exact byte match")
    assert tables.block(readme, "findings") == tables.block(report, "findings")
    checks.append("README findings exact byte match")
    return checks


if __name__ == "__main__":
    checks = verify()
    for item in checks:
        print(f"PASS {item}")
    print(f"{len(checks)}/{len(checks)} M014 audit checks passed")
