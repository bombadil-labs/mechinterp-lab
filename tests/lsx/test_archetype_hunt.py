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
    assert bm.story_metrics(scores, "enemy_harm")["paired_win_rate"] == pytest.approx(1/3)


def test_signed_neuron_selection_and_transfer(battery):
    x = planted(battery)[:, 1]
    x[72:144:3, 20] += 1000  # sealed-only distractor
    result = bm.localize(x, battery, top_k=3)
    assert len(result["top_dimensions"]) == 3
    winner = result["top_dimensions"][0]
    assert winner["index"] == 7 and winner["sign"] == -1
    assert winner["min_discovery_d"] > 4
    assert winner["discovery_lodo_auroc"] == 1
    for sealed in winner["sealed"].values():
        assert sealed["auroc"] == 1
    for group in winner["alignment"].values():
        assert group["comparisons"]["all_non_betrayer"]["auroc"] == 1


@pytest.mark.parametrize("rank", [1, 4])
def test_spectrum_and_frozen_sealed_basis(rank):
    x = np.zeros((24, 3, 12))
    x[:, 0, :rank] = np.tile(np.eye(rank), (24//rank, 1))
    result = bm.subspace(x, x)
    for split in result.values():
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
    assert scan.depth_grid(3) == {1: 1/3, 2: 2/3, 3: 1.}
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
        assert len(grid) == 12 and list(grid.values())[-1] == 1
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
        self.blocks = [SimpleNamespace(mlp=SimpleNamespace(down_proj=SimpleNamespace(in_features=7)))
                       for _ in range(3)]

    def trace(self, inputs, backend):
        base = inputs["input_ids"].float().unsqueeze(-1)
        for i, block in enumerate(self.blocks):
            h = base + torch.arange(5) + i
            block.output = (h,) if i else h
            block.mlp.down_proj.input = base + torch.arange(7) + i
        return nullcontext()

    def run_trace(self, build):
        self.n_jobs_submitted += 1
        build(None)
        return {"res": self.saved, "pooled": self.saved}


def test_two_pass_mock_and_cache(battery, monkeypatch, tmp_path):
    session = FakeSession()
    monkeypatch.setattr(scan, "NDIFModelSession", lambda *a, **kw: session)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.8.4")
    monkeypatch.setattr(scan, "fetch_ndif_deployment_info", lambda repo: {"deployment_level": "HOT"})
    monkeypatch.setattr(torch.Tensor, "save", lambda x: setattr(session, "saved", x), raising=False)
    args = argparse.Namespace(seed=42, batch_size=12, timeout=900, top_k=2,
                              skip_cold=True, capture_mlp_at_peak=True, save_cache_dir=tmp_path)
    result = scan.scan_model("mock/model", battery, "hash", args)
    assert result["jobs"] == 2 * (18 + 1)
    assert result["mlp_equivalence"]["checked"] and result["residual_equivalence"]["passed"]
    assert set(result["localization"]) == {"residual", "mlp"}
    assert result["mlp_layers"] == sorted(scan.peak_layers(result["probes"]))
    assert len(scan.comparison(json.loads(json.dumps(result, allow_nan=False)))["last_token"]) == 6
    with np.load(tmp_path / "mock__model.npz", allow_pickle=False) as cache:
        assert cache["residual"].shape == (216, 3, 2, 5)
        assert cache["mlp"].shape == (216, 2, 2, 7)
        assert cache["hf_revision"] == session.revision
        ids, spans, _ = scan.encode_battery(session.tok, battery)
        for i in (0, 7, 145, 214):
            for role in (0, 1):
                mean = np.mean(np.array(ids[i])[spans[i][role]])
                for j, layer in enumerate(result["mlp_layers"]):
                    expected = mean + layer - 1
                    assert cache["mlp"][i, j, role, 0] == pytest.approx(expected)
                    assert cache["residual"][i, layer-1, role, 0] == pytest.approx(expected)
    for block in session.blocks:
        block.mlp.down_proj.in_features = 6
    result = scan.scan_model("mock/bad", battery, "hash", args)
    assert "mlp_note" in result and set(result["localization"]) == {"residual"}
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
