"""M014 calibration, causal controls and checkpoint replay without remote calls."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.archetype_hunt import ndif_underdog_circuit_scan as scan
from scripts.archetype_hunt import underdog_circuit_metrics as metrics

LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]
DOMAINS = np.repeat(np.arange(4), 6)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    def forbid(*args, **kwargs):
        pytest.fail("Attempted to open NDIF during offline verification")
    monkeypatch.setattr(scan.m013, "_open_session", forbid)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", forbid)
    monkeypatch.setattr(scan.m006, "_remote_encodings", forbid)


@pytest.fixture(scope="module")
def battery():
    return scan.m013.load_battery()


def _trial(rng, pattern, *, magnitude, main=0.):
    states = rng.normal(size=(48, 4, len(LAYERS), 10))
    j = 3
    states[:, :, j, 0] += magnitude * np.asarray(pattern)
    states[:, :, j, 1] += main * np.array([1, -1, 1, -1])
    states[:, :, j, 2] += main * np.array([1, 1, -1, -1])
    states *= np.geomspace(1., 40., len(LAYERS))[None, None, :, None]
    return states


@pytest.mark.parametrize("arm,pattern,magnitude,main,trials", [
    ("null", (0, 0, 0, 0), 0., 0., 120),
    ("parity", (1, -1, -1, 1), 5., 0., 30),
    ("triumph", (1, 0, 0, 0), 5., .7, 40),
])
def test_scale_normalized_monte_carlo(arm, pattern, magnitude, main, trials):
    rng = np.random.default_rng(90210)
    counts = Counter()
    for i in range(trials):
        x = _trial(rng, pattern, magnitude=magnitude, main=main)
        report = metrics.probe_question_direction(x[:24], x[24:], DOMAINS, LAYERS, draws=199, seed=53 + i)
        peak = report["peak"]
        stats = peak["sealed"]["conjunctive_int"]
        counts[peak["pattern_label"]] += 1
        counts["scaled"] += stats["scaled_refit_p"] <= .05
        counts["scaled_joint"] += stats["joint_p"] <= .05
        counts["raw_joint"] += stats["raw_joint_p"] <= .05
        assert stats["joint_p"] == max(stats["sign_flip_p"], stats["scaled_refit_p"])
        assert stats["raw_joint_p"] == max(stats["sign_flip_p"], stats["raw_refit_p"])
        assert sum(peak["refit_layer_counts"].values()) == 199
        assert peak["refit_layer_counts"]["0"] == 0
        assert [row["layer"] for row in report["depth_curve"]] == LAYERS
    if arm == "null":
        assert .01 <= counts["scaled"] / trials <= .10
        assert counts["scaled_joint"] / trials <= .08
    if arm == "parity":
        assert counts["underdog_triumph_conjunctive"] == 0
        assert counts["generic_upset_or_collapse"] / trials >= .90
    if arm == "triumph":
        assert counts["underdog_triumph_conjunctive"] / trials >= .90
        assert counts["scaled_joint"] - counts["raw_joint"] >= .25 * trials


def _question_states(seed=33):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(48, 4, 3, 9, 12)).astype("float32")
    status, outcome = np.array([1, -1, 1, -1]), np.array([1, 1, -1, -1])
    x[:, :, 0, :, 5] += 4 * status[None, :, None]
    x[:, :, 1, :, 5] += 4 * outcome[None, :, None]
    x[:, :, 2, 3, 0] += np.array([8, 0, 0, 0])
    x[:, :, 2, 3, 1] += status
    x[:, :, 2, 3, 2] += outcome
    # A stronger final-block signal must never be eligible for causal selection.
    x[:, :, 2, -1, 0] += np.array([100, 0, 0, 0])
    return x


def test_freeze_is_discovery_only(battery):
    data, _ = battery
    is_discovery, domains = metrics.m013._split(data)
    states = _question_states()
    logits = np.zeros((48, 4, 3, 2))
    spec, vectors = metrics.build_causal_patch_spec(states[is_discovery], domains[is_discovery], LAYERS)
    states[~is_discovery] = np.nan
    logits[~is_discovery] = np.inf
    replay, frozen = metrics.build_causal_patch_spec(states[is_discovery], domains[is_discovery], LAYERS)
    assert replay == spec
    assert spec["L_patch"] == 12 and spec["L_max"] == 32
    for name, vector in vectors.items():
        assert vector.tobytes() == frozen[name].tobytes()
        assert metrics._vector_record(vector)["sha256"] == spec["directions"][name]["sha256"]
        assert np.linalg.norm(vector) == pytest.approx(1.)
    for name in ("random_0", "random_1", "random_2", "shuffled_control"):
        assert spec["directions"][name]["matched_delta_norms"] == spec["shift_norms"]
    with pytest.raises(ValueError, match="four discovery domains"):
        metrics.build_causal_patch_spec(states, domains, LAYERS)


def test_motor_axis_exclusion_and_orthogonal_survival():
    states = _question_states()
    ctrl = states[:24, :, :2]
    target = states[:, :, 2].copy()
    target[:, 0, 3, 5] += 4
    output = metrics.probe_question_direction(target[:24], target[24:], DOMAINS, LAYERS,
                                              "v_triumph_q", motor_controls=ctrl)
    orth = metrics.probe_question_direction(target[:24], target[24:], DOMAINS, LAYERS,
                                            "v_triumph_q_orth", motor_controls=ctrl)
    assert output["depth_curve"][3]["cos_with_v_yes_ctrl"] > .1
    assert abs(orth["depth_curve"][3]["cos_with_v_yes_ctrl"]) < 1e-12
    assert orth["depth_curve"][3]["underdog_triumph_conjunctive_pass"]
    assert metrics._paired_scale(np.zeros(24)) == 0
    assert np.isfinite(metrics._paired_scale(np.ones(24)))


def _causal_margins(arm):
    n = 24
    baseline = np.broadcast_to(np.array([.5, -.5, -.5, -.5])[None, :, None], (n, 4, 3)).copy()
    effect = np.array([.1, .2, 3.])
    if arm == "generic":
        effect[:] = 3.
    values = dict(no_patch=baseline, zero_hook=baseline.ravel()[:24].copy(),
                  triumph_suppress_uw=baseline[:, :1] - effect,
                  triumph_inject_non_uw=baseline[:, 1:] + effect,
                  status_inject_fw_fl=baseline[:, (1, 3)] + np.array([2., .1, 1.]),
                  outcome_inject_ul_fl=baseline[:, (2, 3)] + np.array([.15, 3., 1.5]))
    for j, name in enumerate(metrics.CONTROLS):
        values[name] = baseline[:, :, 2] + (j + 1) * np.array([-.03, .03, .03, .03])
    if arm == "passthrough":
        values["pass_through"] = baseline[:, :, 2] + np.array([-4., 4., 4., 4.])
    if arm == "one_corner":
        values["triumph_inject_non_uw"][:, -1, 2] = baseline[:, -1, 2]
    if arm == "integrity":
        values["zero_hook"][0] += .13
    return values


@pytest.mark.parametrize("arm", ["triumph", "generic", "passthrough", "one_corner", "integrity"])
def test_causal_controls(arm):
    result = metrics.score_causal_interventions(_causal_margins(arm), observational_conjunction_emerges=True)
    verdict = result["verdict"]
    assert verdict["observational_conjunction_emerges"]
    assert verdict["g4_selectivity_pass"] == (arm not in ("generic", "one_corner"))
    assert verdict["g4_beats_passthrough"] == (arm not in ("passthrough", "one_corner"))
    assert verdict["g4_necessity_pass"] == (arm in ("triumph", "one_corner"))
    assert verdict["g4_sufficiency_pass"] == (arm == "triumph")
    assert verdict["g4_ingredient_composition_pass"] == (arm != "integrity")
    assert result["necessity"]["triumph"]["yes_to_no_rate"] == 1.
    assert result["sufficiency"]["pooled"]["triumph"]["no_to_yes_rate"] >= 2 / 3
    assert result["fl_status_minus_outcome"]["did_win"]["delta"] < 0


def test_h36_row_zero_only():
    x = np.zeros((4, 2))
    y = x.copy()
    y[0, 0] = 3.
    with pytest.raises(ValueError, match=r"H36.*\[1, 2, 3\]"):
        scan.assert_patch_reaches_batch({"logits": x}, {"logits": y}, batch_size=4)
    assert scan.assert_patch_reaches_batch({"logits": x}, {"logits": x + 1}, batch_size=4)["rows_changed"] == 4
    assert not metrics.hook_integrity(np.array([-.01]), np.array([.01]))["pass_bfloat16"]


@pytest.mark.parametrize("repo", scan.PRESETS["m014_core"])
def test_local_cached_tokenizers(repo, battery):
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, text=True).strip()
    hubs = [ROOT / "cache/hf/hub", Path(common).parent / "cache/hf/hub", Path.home() / ".cache/huggingface/hub"]
    if os.environ.get("HF_HUB_CACHE"):
        hubs.insert(0, Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        hubs.insert(0, Path(os.environ["HF_HOME"]) / "hub")
    data, _ = battery
    pin = data["design"]["act_vocab_token_ids"][repo]["revision"]
    for hub in hubs:
        snap = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / pin
        if (snap / "tokenizer.json").is_file() and (snap / "tokenizer_config.json").is_file():
            break
    else:
        pytest.skip(f"Pinned tokenizer snapshot unavailable for {repo}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    specs = scan.m013.prompt_plans(data)[scan.m013.BEHAVIOR]
    encoded = scan._encode(SimpleNamespace(repo_id=repo, tok=tok), specs, data)
    assert len(encoded["ids"]) == 576
    for ids in encoded["ids"]:
        prefix = tok.decode(ids, clean_up_tokenization_spaces=False)
        assert prefix.endswith("Answer:")
        if tok.bos_token_id is not None:
            assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
        if repo == "Qwen/Qwen3-14B":
            assert "<think>\n\n</think>" in prefix
    assert len(set(encoded["candidates"].values())) == 2


def test_checkpoint_resume_and_offline_cli(tmp_path, battery, monkeypatch):
    data, digest = battery
    repo = scan.PRESETS["m014_core"][0]
    specs = scan.m013.prompt_plans(data)[scan.m013.BEHAVIOR]
    keys = [row["key"] for row in specs]
    tokens = [[i, *([1] * (2 + i % 7))] for i in range(len(keys))]
    states = _question_states().reshape(-1, 9, 12)
    session = SimpleNamespace(repo_id=repo, tok=SimpleNamespace(padding_side="left", pad_token_id=0, bos_token_id=None),
                              revision="mock-sha", n_layers=32, d_model=12, meta={}, n_jobs_submitted=0)
    calls = Counter()
    fail = {"number": None}

    def mock_trace(session, rows, layers, candidates, *, layer=None, vectors=None, reachability=False):
        assert candidates == [101, 102]
        if session.n_jobs_submitted == fail["number"]:
            raise TimeoutError("mock interrupted checkpoint")
        session.n_jobs_submitted += 1
        indices = tuple(row[0] for row in rows)
        calls[(indices, tuple(layers), layer, None if vectors is None else vectors.tobytes())] += 1
        delta = np.zeros(len(rows)) if vectors is None else vectors[:, 0]
        result = {}
        if layers:
            result["residual"] = states[np.ix_(indices, [LAYERS.index(d) for d in layers])].copy()
        if reachability:
            result["residual"] = states[list(indices), LAYERS.index(layer), None, :] + vectors[:, None, :]
        margin = np.where(np.array(indices) % 5 == 0, 1., -1.) + delta
        result["logits"] = np.stack([margin, np.zeros(len(rows))], -1)
        result["log_z"] = logsumexp(result["logits"], axis=1)
        return result

    def encode(_session, requested, _battery):
        assert [row["key"] for row in requested] == keys
        return dict(ids=tokens, keys=keys, candidates={" Yes": 101, " No": 102})

    monkeypatch.setattr(scan.m013, "_open_session", lambda *args: session)
    monkeypatch.setattr(scan, "_encode", encode)
    monkeypatch.setattr(scan, "trace_batch", mock_trace)
    flags = ["--models", repo, "--cache-dir", str(tmp_path)]
    stage1 = scan.scan_model(repo, data, digest, scan.parse_args([*flags, "--stage1-only"]))
    assert session.n_jobs_submitted == 25
    assert scan.STAGE2 not in stage1
    assert stage1[scan.STAGE1]["shortest_singleton"]["min_residual_cos"] >= .995
    fail["number"] = 35
    with pytest.raises(TimeoutError, match="interrupted checkpoint"):
        scan.scan_model(repo, data, digest, scan.parse_args(flags))
    fail["number"] = None
    result = scan.scan_model(repo, data, digest, scan.parse_args(flags))
    assert result[scan.STAGE2]["checks"]["reachability"]["rows_changed"] == 4
    assert result[scan.STAGE2]["checks"]["zero_hook"]["strict_pass"]
    assert session.n_jobs_submitted == sum(calls.values()) == 73
    assert set(calls.values()) == {1}
    assert len(list(tmp_path.rglob("patch_spec.json"))) == 1
    assert len(list(tmp_path.rglob("patch_vectors.npz"))) == 1
    checkpoint_id = result["checkpoint_id"]

    def cli(*flags):
        return subprocess.run([sys.executable, str(Path(scan.__file__)), *flags], text=True,
                              check=True, cwd=ROOT, capture_output=True)

    dry = json.loads(cli("--dry-run").stdout)
    assert dry["forward_batches_per_model"] == 73
    assert dry["stages"][scan.STAGE1]["prompts"] == 576
    assert dry["stages"][scan.STAGE2]["sealed_stories"] == 96
    assert dry["models"] == scan.PRESETS["m014_core"]
    cli(*flags, "--analyze-only", "--checkpoint-id", checkpoint_id)
    replay = json.loads((tmp_path / "reports" / (scan.m006._slug(repo) + ".json")).read_text())
    assert replay["status"] == "complete"
    assert replay["jobs_submitted"] == 0
    assert replay[scan.STAGE1] == result[scan.STAGE1]
    assert replay[scan.STAGE2] == result[scan.STAGE2]

    frozen_path = next(tmp_path.rglob("patch_vectors.npz"))
    with np.load(frozen_path, allow_pickle=False) as stored:
        vectors = dict(stored)
    vectors["triumph_q"][0] += 1.
    np.savez(frozen_path, **vectors)
    with pytest.raises(ValueError, match="Frozen direction vector fingerprint"):
        scan.scan_model(repo, data, digest, scan.parse_args([*flags, "--analyze-only"]))


@pytest.mark.parametrize("as_tuple", [False, True])
def test_trace_patches_final_token_of_every_row(monkeypatch, as_tuple):
    from contextlib import contextmanager
    import torch

    saved = []
    monkeypatch.setattr(torch.Tensor, "save", lambda tensor: saved.append(tensor), raising=False)
    block = SimpleNamespace()
    original = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)

    class Head:
        @property
        def output(self):
            return block.output[0] if as_tuple else block.output

    class Model:
        @contextmanager
        def trace(self, inputs, *, backend):
            assert inputs["attention_mask"].tolist() == [[1, 1, 1], [0, 0, 1], [0, 1, 1], [1, 1, 1]]
            assert inputs["position_ids"].tolist() == [[0, 1, 2], [0, 0, 0], [0, 0, 1], [0, 1, 2]]
            hidden = original.clone()
            block.output = (hidden, None) if as_tuple else hidden
            yield object()
            assert torch.equal(hidden[:, :-1], original[:, :-1])

    def run_trace(build):
        build(None)
        return dict(zip(("residual", "logits", "log_z"), saved))

    session = SimpleNamespace(tok=SimpleNamespace(padding_side="left", pad_token_id=0), model=Model(),
                              embed=None, blocks=[block], lm_head=Head(), softcap=None,
                              d_model=2, run_trace=run_trace)
    vector = np.arange(8).reshape(4, 2) + 1
    output = scan.trace_batch(session, [[1, 2, 3], [4], [5, 6], [7, 8, 9]], (), [0, 1],
                              layer=1, vectors=vector, reachability=True)
    expected = original[:, -1].numpy() + vector
    np.testing.assert_array_equal(output["logits"], expected)
    np.testing.assert_array_equal(output["residual"][:, 0], expected)
