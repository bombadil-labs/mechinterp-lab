"""Offline controls for M004. No real prompts, hub access or NDIF credentials."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.archetype_hunt import betrayer_metrics as bm
from scripts.archetype_hunt import ndif_betrayer_scan as scan


@pytest.fixture
def battery():
    design = {"banned_lexicon": [], "triplets_per_domain": 6}
    triplets = []
    for split in ("discovery", "sealed"):
        domains = [f"{split}_{i}" for i in range(4)]
        design[split + "_domains"] = domains
        for domain in domains:
            for j in range(6):
                rid = f"{domain}_{j}"
                row = dict(triplet_id=rid, domain=domain, split=split,
                           protagonist="A", agent="B", stakes="C")
                for arm in bm.ARMS:
                    turn = f"Then {arm}."
                    row[arm] = dict(text=f"{rid}. {turn} End.", turn_sentence=turn)
                triplets.append(row)
    lex, canonical = [], []
    for role in bm.ROLES:
        for j in range(6):
            name = f"{role}_{j}"
            lex.append(dict(id=name, role_class=role, term=name, text=f"Term {name}."))
            canonical.append(dict(id=name, role_class=role, figure=name, source_tradition="T",
                                  plot_prompt=f"Plot of {name}.", bare_name_prompt=name))
    return dict(schema_version=1, battery_id="betrayer_battery_v1", archetype="betrayer",
                design=design, level3_triplets=triplets, level1_lexical=lex, level2_canonical=canonical)


def planted(battery):
    x = np.random.default_rng(33).normal(size=(216, 3, 256))
    x[:144:3, 1, 7] -= 8
    for j, (_, items, _) in enumerate(bm.anchor_groups(battery)):
        for i, item in enumerate(items):
            if item["role_class"] == "betrayer":
                x[144+24*j+i, 1, 7] -= 8
    return x


@pytest.mark.parametrize("method", bm.METHODS)
def test_nested_noise_and_held_out_invariance(method):
    rng = np.random.default_rng(887)
    domains = np.repeat(list("abcd"), 6)
    layers = list(range(1, 13))
    scores, optimistic = [], []
    for _ in range(20):
        x = rng.normal(size=(24, 3, 12, 12))
        result = bm.nested_lodo(x, domains, layers, method=method)
        scores.append(result["nested"]["auroc"])
        optimistic.append(max(v["auroc"] for v in result["curve"].values()))
    assert .46 < np.mean(scores) < .54
    assert np.mean(optimistic) > .58  # same data, deliberately leaky selection
    x[:6] *= -100
    changed = bm.nested_lodo(x, domains, layers, method=method)
    for key in ("layer", "inner_auroc"):
        assert result["outer_folds"]["a"][key] == changed["outer_folds"]["a"][key]


def test_frozen_transfer_and_alignment(battery):
    x = planted(battery)
    reports = bm.analyze_depth(x, [2, 6, 9], battery)
    assert len(reports) == 6
    for report in reports.values():
        assert report["discovery_peak_layer"] == 6
        assert set(report["curve"]) == set(report["alignment_curve"]) == {"2", "6", "9"}
        assert report["nested"]["auroc"] > .95
        sealed = report["sealed"]
        assert sealed["auroc"] > .99 and sealed["paired_win_rate"] > .95
        assert sealed["cohen_d"] > 3
        for name in ("random_direction", "label_permutation"):
            assert sealed[name]["draws"] == 1000
            assert sealed[name]["q95"] < sealed["auroc"]
            assert 1/1001 <= sealed[name]["p"] < .05
        for group in report["alignment_curve"]["6"].values():
            assert len(group["comparisons"]) == 4
            for pair in group["comparisons"].values():
                assert pair["auroc"] > .95
                assert pair["random_direction"]["p"] < .05
            table = group["ranks"]
            assert [r["rank"] for r in table] == list(range(1, 25))
            assert all(r["role_class"] == "betrayer" for r in table[:6])
            assert np.mean([r["z"] for r in table]) == pytest.approx(0, abs=1e-10)
            assert np.std([r["z"] for r in table]) == pytest.approx(1)
    # Negating all non-training rows must reverse the scores, never the chosen probe.
    x[72:] *= -1
    flipped = bm.analyze_depth(x, [2, 6, 9], battery)
    for key, report in reports.items():
        assert flipped[key]["discovery_peak_layer"] == report["discovery_peak_layer"]
        assert flipped[key]["curve"] == report["curve"]
        assert flipped[key]["sealed"]["auroc"] < .01
        for group in flipped[key]["alignment_curve"]["6"].values():
            assert group["comparisons"]["all_non_betrayer"]["auroc"] < .05


def test_constant_no_direction_and_strict_paired_win(battery):
    result = bm.analyze_depth(np.zeros((216, 1, 4)), [1], battery)
    for report in result.values():
        assert report["nested"]["auroc"] == .5
        assert report["sealed"]["label_permutation"]["p"] == 1
        assert report["sealed"]["random_direction"]["p"] == 1
        assert report["sealed"]["paired_win_rate"] == 0
        assert {r["rank"] for r in report["alignment_curve"]["1"]["text"]["ranks"]} == {12.5}
    json.dumps(result, allow_nan=False)
    scores = np.array([[2, 1, 0], [2, 2, 0], [3, 1, 4]])
    for contrast, wins in (("enemy_harm", 2), ("ally_mistake", 2), ("both_controls", 1)):
        assert bm.story_metrics(scores, contrast)["paired_win_rate"] == pytest.approx(wins / 3)


def test_signed_neuron_selection_and_transfer(battery):
    x = planted(battery)[:, 1]
    x[72:144:3, 20] += 1000  # sealed-only distractor
    result = bm.localize(x, battery, top_k=3)
    assert len(result["top_dimensions"]) == 3
    winner = result["top_dimensions"][0]
    assert winner["index"] == 7 and winner["sign"] == -1
    assert winner["min_discovery_d"] > 4
    assert winner["discovery_selection_lodo_auroc"] == 1
    for sealed in winner["sealed"].values():
        assert sealed["auroc"] == 1
        assert sealed["label_permutation"]["p"] < .05
    for group in winner["alignment"].values():
        assert group["comparisons"]["all_non_betrayer"]["auroc"] == 1
        assert group["comparisons"]["all_non_betrayer"]["discovery_triplet_permutation"]["p"] < .05


@pytest.mark.parametrize("rank", [1, 4])
def test_spectrum_and_frozen_sealed_basis(rank):
    x = np.zeros((24, 3, 12))
    x[:, 0, :rank] = np.tile(np.eye(rank), (24//rank, 1))
    result = bm.subspace(x, x)
    for split in (result["discovery"], result["sealed_projection"]):
        assert split["participation_ratio"] == pytest.approx(rank)
        assert split["variance_explained"]["1"] == pytest.approx(1/rank)
        assert split["variance_explained"]["4"] == pytest.approx(1)
    orthogonal = bm.subspace(x, np.roll(x, 5, axis=-1))
    assert orthogonal["sealed_projection"]["variance_explained"]["8"] == 0


def test_turn_offsets_and_readouts(battery):
    text = "A. Été! End."
    offsets = [(0, 0), (0, 2), (2, 4), (4, 6), (6, 8), (8, 12), (0, 0)]
    assert scan.turn_span(text, "Été!", offsets) == [2, 3, 4]
    assert scan.turn_span(text, "A.", offsets) == [1]
    assert scan.turn_span(text, "End.", offsets) == [5]
    for sentence in ("missing", "", "éé"):
        with pytest.raises(ValueError):
            scan.turn_span(text, sentence, offsets)
    with pytest.raises(ValueError):
        scan.turn_span("aaa", "aa", offsets)
    with pytest.raises(ValueError):
        scan.turn_span(text, "A.", [(0, 0)])
    tok = scan.CharacterTokenizer()
    ids, spans, keys = scan.encode_battery(tok, battery)
    assert len(set(keys)) == len(ids) == 216
    assert all(row[0] == 1 and row.count(1) == 1 for row in ids)
    assert spans[-1][1] == list(range(1, len(ids[-1])))
    assert spans[0][0] == [len(ids[0])-1]
    assert "".join(chr(ids[0][i]-2) for i in spans[0][1]) == "Then betrayer."
    inputs, weights = scan.pooled_batch(ids[-2:], spans[-2:], 0)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 2))
    assert not (weights * (1-inputs["attention_mask"][:, None])).any()
    with pytest.raises(AssertionError):
        scan.check_rows(np.array([[1., 2.], [0., 0.]]))


def test_dry_run_and_grid(battery, tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps(battery))
    assert scan.depth_grid(3) == {0: 0., 1: 1/3, 2: 2/3, 3: 1.}
    assert scan.depth_grid(80)[7] == 7/80
    script = """
import runpy, socket, sys
def blocked(*args, **kwargs):
    raise AssertionError('network forbidden')
socket.socket.connect = socket.getaddrinfo = blocked
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    run = subprocess.run([sys.executable, "-c", script, scan.__file__, "--battery", str(path),
                          "--dry-run", "--batch-size", "13", "--preset", "qwen_ladder"],
                         check=True, text=True, capture_output=True, cwd=tmp_path)
    report = json.loads(run.stdout)
    assert report["texts"] == sum(batch[0] for batch in report["character_batches"]) == 216
    assert report["battery_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert list(report["depth_grids"]) == scan.QWEN
    for grid in report["depth_grids"].values():
        assert len(grid) == 13 and grid["0"] == 0 and list(grid.values())[-1] == 1
    assert list(tmp_path.iterdir()) == [path]
    battery["level3_triplets"][0]["split"] = "sealed"
    path.write_text(json.dumps(battery))
    with pytest.raises(ValueError, match="split"):
        scan.load_battery(path)


class FakeSession:
    """Execute the actual trace bodies on small synthetic tensors, including tuple outputs."""
    extract_mean_role_spans = scan.NDIFModelSession.extract_mean_role_spans
    n_layers = 3
    d_model = 5
    meta = {"versions": {"nnsight": "0.8.4"}}
    revision = "fake-revision"
    tok = scan.CharacterTokenizer()
    embed = None
    n_jobs_submitted = 0

    def __init__(self, *args, **kwargs):
        self.model = self
        self.embed = SimpleNamespace()
        self.blocks = [SimpleNamespace(mlp=SimpleNamespace(down_proj=SimpleNamespace(in_features=7)))
                       for _ in range(3)]

    def trace(self, inputs, backend):
        base = inputs["input_ids"].float().unsqueeze(-1)
        self.embed.output = base + torch.arange(5) + 100
        for i, block in enumerate(self.blocks):
            h = base + torch.arange(5) + i
            block.output = (h,) if i else h
            block.mlp.down_proj.input = base + torch.arange(7) + i
        return nullcontext()

    def run_trace(self, build):
        self.n_jobs_submitted += 1
        build(None)
        return {"res": self.saved, "pooled": self.saved}


@pytest.fixture
def mock_scan(monkeypatch, tmp_path):
    session = FakeSession()
    monkeypatch.setattr(scan, "NDIFModelSession", lambda *a, **kw: session)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.8.4")
    monkeypatch.setattr(scan, "fetch_ndif_deployment_info", lambda repo: {"deployment_level": "HOT"})
    monkeypatch.setattr(torch.Tensor, "save", lambda x: setattr(session, "saved", x), raising=False)
    args = argparse.Namespace(seed=42, batch_size=12, timeout=900, top_k=2,
                              skip_cold=True, capture_mlp_at_peak=True, save_cache_dir=tmp_path)
    return session, args


def test_two_pass_mock_and_cache(battery, mock_scan, tmp_path):
    session, args = mock_scan
    result = scan.scan_model("mock/model", battery, "hash", args)
    assert result["jobs"] == 2 * (18 + 1)
    assert result["mlp_equivalence"]["checked"] and result["residual_equivalence"]["passed"]
    assert set(result["localization"]) == {"residual", "mlp"}
    assert result["mlp_layers"] == sorted(scan.peak_layers(result["probes"]))
    assert len(scan.comparison(json.loads(json.dumps(result, allow_nan=False)))["last_token"]) == 6
    with np.load(tmp_path / "mock__model.npz", allow_pickle=False) as cache:
        assert cache["residual"].shape == (216, 4, 2, 5)
        assert cache["mlp"].shape == (216, 2, 2, 7)
        assert cache["hf_revision"] == session.revision
        ids, spans, _ = scan.encode_battery(session.tok, battery)
        for i in (0, 7, 145, 214):
            for role in (0, 1):
                mean = np.mean(np.array(ids[i])[spans[i][role]])
                for j, layer in enumerate(result["mlp_layers"]):
                    expected = mean + layer - 1
                    assert cache["mlp"][i, j, role, 0] == pytest.approx(expected)
                    assert cache["residual"][i, layer, role, 0] == pytest.approx(expected)
    for block in session.blocks:
        block.mlp.down_proj.in_features = 6
    result = scan.scan_model("mock/bad", battery, "hash", args)
    assert result["pass2_status"] == "hook_unavailable"
    assert result["pass2_error"] == "ValueError: Unexpected down_proj.input shape"
    assert set(result["localization"]) == {"residual"}
    assert result["mlp_layers"] == []


def test_skip_cold_and_timeout_validation(battery, monkeypatch):
    monkeypatch.setattr(scan, "fetch_ndif_deployment_info", lambda repo: {"deployment_level": "COLD"})
    monkeypatch.setattr(scan, "NDIFModelSession", lambda *a: pytest.fail("unexpected live session"))
    result = scan.scan_model("cold", battery, "hash", argparse.Namespace(skip_cold=True))
    assert result["status"] == "skipped"
    with pytest.raises(SystemExit):
        scan.main(["--timeout", "901"])


def test_dual_ridge_matches_primal_and_unit_difference():
    x = np.random.default_rng(820).normal(size=(11, 3, 8))
    data = x.reshape(-1, 8)
    centered = data - data.mean(0)
    label = (np.arange(len(data)) % 3 == 0).astype(float)
    w = np.linalg.solve(centered.T @ centered + np.eye(8), centered.T @ (label - label.mean()))
    np.testing.assert_allclose(bm.fit_direction(x, method="ridge"), w / np.linalg.norm(w))
    w = x[:, 0].mean(0) - x[:, 1:].mean((0, 1))
    np.testing.assert_allclose(bm.fit_direction(x), w / np.linalg.norm(w))


def test_matched_label_null():
    # For widely separated pairs, all across-pair comparisons are invariant.
    scores = np.array([[2., 1., 0.], [12., 11., 10.]])
    draws = bm._permutation(scores, "enemy_harm", np.random.default_rng(42))
    assert len(draws) == 1000 and set(draws) == {.25, .5, .75}
    assert bm._null(np.ones(1000), 1.)["p"] == 1.


def _slow_worker(*args):
    import time
    time.sleep(30)


def test_worker_timeout_and_scale_summary(battery, monkeypatch, tmp_path):
    path = tmp_path / "battery.json"
    path.write_text(json.dumps(battery))
    monkeypatch.setattr(scan, "_worker", _slow_worker)
    out = tmp_path / "out"
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    code = scan.main(["--models", "stub/slow", "--timeout", "1", "--out-dir", str(out),
                      "--battery", str(path)])
    assert code == 1
    assert sorted(p.name for p in out.iterdir()) == ["scale_summary.json", "stub__slow.json"]
    result = json.loads((out / "stub__slow.json").read_text())
    scale = json.loads((out / "scale_summary.json").read_text())
    assert result["status"] == scale["models"][0]["status"] == "timeout"
    assert result["battery_sha256"] == scale["battery_sha256"]


def test_bosless_pooling_and_single_token_flags(battery, mock_scan):
    class NoBos(scan.CharacterTokenizer):
        bos_token = bos_token_id = None

    session, args = mock_scan
    session.tok = NoBos()
    args.capture_mlp_at_peak = False
    battery["level2_canonical"][0]["bare_name_prompt"] = "Q"
    first = battery["level3_triplets"][0]["betrayer"]
    first["turn_sentence"] = first["text"][:4]
    _, spans, keys = scan.encode_battery(session.tok, battery)
    assert spans[0][1] == [1, 2, 3]
    assert spans[168] == [[0], [0]]
    assert all(0 not in pair[1] for i, pair in enumerate(spans) if i != 168)
    result = scan.scan_model("mock/bosless", battery, "hash", args)
    assert result["last_token_at_pos0"] == [keys[168]]
    assert result["pooling_pos0_excluded"] == scan.POOLING_RULE
    assert result["pass2_status"] == "disabled"


def test_resumes_both_passes_after_interruption(battery, mock_scan, tmp_path):
    session, args = mock_scan
    original = session.run_trace
    progress = tmp_path / "progress.json"

    def fail_after_first_batch(build):
        # One completed batch and its equivalence check in each pass.
        if session.n_jobs_submitted == 2:
            raise RuntimeError("CUDA out of memory in residual")
        return original(build)

    session.run_trace = fail_after_first_batch
    with pytest.raises(RuntimeError, match="out of memory"):
        scan.scan_model("mock/resume", battery, "hash", args)
    assert len(list(tmp_path.glob("shards/**/residual-*/*.npz"))) == 1

    def fail_during_mlp(build):
        if session.n_jobs_submitted == 21:
            snapshot = json.loads(progress.read_text())
            assert snapshot["status"] == "pass1_complete"
            assert snapshot["pass2_status"] == "pending"
            assert snapshot["reused_batches"]["residual"] == 1
            with np.load(tmp_path / "mock__resume.npz") as cache:
                assert "residual" in cache and "mlp" not in cache
            raise TimeoutError("NDIF queue stalled")
        return original(build)

    session.run_trace = fail_during_mlp
    partial = scan.scan_model("mock/resume", battery, "hash", args, progress)
    assert partial["status"] == "partial" and partial["pass2_status"] == "timeout"
    assert partial["pass2_error"] == "TimeoutError: NDIF queue stalled"
    assert len(list(tmp_path.glob("shards/**/mlp-*/*.npz"))) == 1
    assert len(list(tmp_path.glob("shards/**/pass1.json"))) == 1
    session.run_trace = original
    complete = scan.scan_model("mock/resume", battery, "hash", args)
    assert complete["status"] == complete["pass2_status"] == "complete"
    assert complete["probes"] == partial["probes"]
    assert complete["reused_batches"] == {"residual": 18, "mlp": 1}
    assert session.n_jobs_submitted == 38  # no replay of previously completed batches
    # A different revision cannot silently reuse any old activations.
    session.revision = "different"
    session.n_jobs_submitted = 0
    session.run_trace = fail_after_first_batch
    with pytest.raises(RuntimeError, match="out of memory"):
        scan.scan_model("mock/resume", battery, "hash", args)
    assert len(list(tmp_path.glob("shards/**/residual-*/00000.npz"))) == 2


def test_embedding_floor_and_discovery_effect_ties(battery):
    # All layers achieve perfect discovery AUROC. The largest d is at L0,
    # the largest eligible d at L8. Reverse only L8 on sealed.
    x = np.zeros((216, 3, 1))
    x[:144, :, 0] = np.repeat(np.arange(48) % 6, 3)[:, None] / 10
    x[:144:3, :, 0] += [20, 1, 5]
    x[72:144, 2] *= -1
    reports = bm.analyze_depth(x, [0, 2, 8], battery)
    for report in reports.values():
        assert report["tied_peak_layers"] == [2, 8]
        assert report["discovery_peak_layer"] == 8
        assert {v["layer"] for v in report["outer_folds"].values()} == {8}
        assert report["layer0_floor"]["discovery_lodo"] == report["curve"]["0"]
        assert report["layer0_floor"]["sealed"]["auroc"] == 1
        assert report["sealed"]["auroc"] == 0
        assert "0" in report["alignment_curve"]
    assert scan.peak_layers({"last_token": reports, "turn_mean": reports}) == [8, 2]


def test_neuron_and_subspace_noise_floors(battery):
    width = 1024
    noise = np.random.default_rng(27).normal(size=(216, width))
    result = bm.localize(noise, battery, top_k=8)
    population = result["sealed_coordinate_auroc"]["both_controls"]
    assert population["count"] == width
    assert abs(population["mean"] - .5) < .015
    assert .55 < population["q95"] < population["q99"] <= population["max"] < .85
    selected = result["top_dimensions"]
    assert np.mean([r["discovery_selection_lodo_auroc"] for r in selected]) > .65
    assert abs(np.mean([r["sealed"]["both_controls"]["auroc"] for r in selected]) - .5) < .09
    for row in selected:
        null = row["sealed"]["both_controls"]["label_permutation"]
        assert null["draws"] == 1000 and .53 < null["q95"] < .72
        for anchor in row["alignment"].values():
            null = anchor["comparisons"]["all_non_betrayer"]["discovery_triplet_permutation"]
            assert null["draws"] == 1000 and .55 < null["q95"] < .89
    space = result["subspace"]
    assert space["discovery_noise_floor"]["8"] == 8/24
    assert space["sealed_isotropic_floor"]["8"] == 8/width
    for curve in (space["sealed_projection"]["variance_explained"],
                  space["control_contrast_sealed_capture"]):
        assert curve["8"] == pytest.approx(8/width, rel=.4)


def test_vectorized_permutation_matches_literal_fold_refits():
    rng = np.random.default_rng(3)
    domains = np.repeat(list("abcd"), 6)
    train = rng.integers(-2, 3, size=(24, 3, 14)).astype(float)
    orders = rng.permuted(np.broadcast_to(np.arange(3), (35, 24, 3)), axis=2)
    for order, (indices, signs, auc, margin) in zip(orders, bm._select_coordinates(train, domains, orders, 5)):
        x = train[np.arange(24)[:, None], order]
        def orient(values):
            return np.where((2*values[:, 0]-values[:, 1]-values[:, 2]).sum(0) >= 0, 1., -1.)

        folds = []
        for name in np.unique(domains):
            held = domains == name
            signed = x[held] * orient(x[~held])
            folds.append(bm.auroc(signed[:, 0], np.concatenate([signed[:, 1], signed[:, 2]])))
        # Sum exact half-win counts before division to preserve ties.
        means = np.rint(np.array(folds) * 144).sum(0) / (144 * len(folds))
        signed = x * orient(x)
        worst = np.minimum(bm._cohen(signed[:, 0], signed[:, 1]), bm._cohen(signed[:, 0], signed[:, 2]))
        expected = np.lexsort((-worst, -means))[:5]
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_array_equal(signs, orient(x)[expected])
        np.testing.assert_allclose(auc, means[expected])
        np.testing.assert_allclose(margin, worst[expected])


def test_status_errors(battery, tmp_path, monkeypatch):
    args = argparse.Namespace(skip_cold=True, battery=tmp_path / "input.json")
    monkeypatch.setattr(scan, "fetch_ndif_deployment_info", lambda repo: None)
    result = scan.scan_model("unavailable", battery, "hash", args)
    assert "unavailable" in scan.comparison(result)["error"]
    args.battery.write_text(json.dumps(battery))
    dest = tmp_path / "summary.json"
    scan._worker("mock/model", "wrong hash", args, dest)
    failed = scan.comparison(json.loads(dest.read_text()))
    assert failed["status"] == "failed" and "Battery changed" in failed["error"]
    assert scan._pass2_status(OSError("reset")) == "transport_error"
    assert scan._pass2_status(RuntimeError("CUDA out of memory")) == "oom"
    assert scan._pass2_status(AttributeError("no down_proj")) == "hook_unavailable"
