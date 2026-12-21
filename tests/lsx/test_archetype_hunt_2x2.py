"""M006 synthetic calibrations. No torch, remote requests or model downloads."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.archetype_hunt import betrayer_2x2_metrics as bm
from scripts.archetype_hunt import ndif_betrayer_2x2_scan as scan

ALLY = np.array([1, 0, 1, 0])
INTENT = np.array([1, 1, 0, 0])


@pytest.fixture
def battery():
    cells = {arm: {"relationship": "ally" if ally else "outsider",
                   "intent": "deliberate" if intent else "accidental"}
             for arm, ally, intent in zip(bm.ARMS, ALLY, INTENT)}
    design = dict(cells=cells, quadruplets_per_domain=6)
    rows = []
    for split in ("discovery", "sealed"):
        domains = [f"{split}_{i}" for i in range(4)]
        design[split + "_domains"] = domains
        for domain in domains:
            for j in range(6):
                rid = f"{domain}_{j}"
                row = dict(quadruplet_id=rid, domain=domain, split=split,
                           protagonist="A", ally="B", outsider="C", stakes="D")
                for arm in bm.ARMS:
                    turn = f"Then {arm}."
                    row[arm] = dict(text=f"{rid}. {turn} End.", turn_sentence=turn)
                rows.append(row)
    lex, canonical = [], []
    names = ["Judas Iscariot", "Macbeth", "Marcus Junius Brutus", "Iago", "Benedict Arnold",
             "Ephialtes of Trachis", "Edmund of Gloucester", "Fredo Corleone"]
    for role, count in zip(bm.ROLES, [8, 6, 6, 4]):
        for j in range(count):
            key = f"{role}_{j}"
            name = names[j] if role == "betrayer" else key
            lex.append(dict(id=key, role_class=role, term=name, text=f"Term {name}."))
            canonical.append(dict(id=key, role_class=role, figure=name, source_tradition="T",
                                  plot_prompt=f"Plot of {name}.", bare_name_prompt=name))
    return dict(schema_version=1, battery_id="betrayer_2x2_v1", archetype="betrayer",
                design_type="2x2_factorial", design=design, level3_quadruplets=rows,
                level1_lexical=lex, level2_canonical=canonical)


def synthetic(battery, signal=None):
    x = np.random.default_rng(41).normal(scale=.08, size=(264, 2, 64))
    stories = x[:192, 1].reshape(48, 4, -1)
    stories[:, :, 0] += 3 * ALLY
    stories[:, :, 1] += 3 * INTENT
    if signal is not None:
        stories[:, :, 2] += 3 * signal
        for j, (_, items, _) in enumerate(bm.anchor_groups(battery)):
            for i, item in enumerate(items):
                if item["role_class"] == "betrayer":
                    x[192+24*j+i, 1, 2] += 3
                elif item["role_class"] == "loyal_ally":
                    x[192+24*j+i, 1, 0] += 6  # adversarial loyal-ally reversal on the pooled probe
    return x


def test_raw_contrasts_r2_and_ties():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(24, 4))
    x[:, 0] += 2
    domains = np.repeat(list("abcd"), 6)
    m = bm.story_metrics(x, domains)
    b, e, a, o = x.T
    delta = b - e - a + o
    assert m["delta_int"] == pytest.approx(delta.mean())
    assert m["paired_t"] == pytest.approx(delta.mean() * np.sqrt(24) / delta.std(ddof=1))
    assert m["delta_ally"] == pytest.approx((b-e+a-o).mean() / 2)
    assert m["delta_intent"] == pytest.approx((b-a+e-o).mean() / 2)
    assert m["fraction_positive"] == (delta > 0).mean()
    assert m["domain_means"]["d"] == pytest.approx(delta[-6:].mean())
    y = (x - x.mean(1, keepdims=True)).ravel()
    design = np.stack([ALLY, INTENT, ALLY * INTENT], axis=1)
    for k, name in [(2, "r2_add"), (3, "r2_full")]:
        z = np.tile((design - design.mean(0))[:, :k], (24, 1))
        err = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
        assert m[name] == pytest.approx(1 - err @ err / (y @ y))
    shifted = bm.story_metrics(x + rng.normal(size=(24, 1))*100, domains)
    assert m["delta_r2_int"] == pytest.approx(shifted["delta_r2_int"])
    zero = bm.story_metrics(np.ones_like(x), domains)
    assert zero["delta_int"] == 0 and zero["auroc"] == .5 and zero["paired_win_rate"] == 0
    assert bm._null(np.ones(1000), 1.)["p"] == 1
    assert bm.rank_layers({str(i): dict(d_int=d, delta_int=m) for i, d, m in
                           [(0, 100, 100), (1, 2, 1), (2, 2, 2), (3, 2, 2)]}) == [2, 3, 1]


def test_additive_only(battery):
    reports = bm.analyze_depth(synthetic(battery), [0, 1], battery)
    pooled = reports[bm.POOL]["sealed"]
    assert pooled["auroc"] > .99 and pooled["paired_win_rate"] > .99
    assert pooled["within_quadruplet"]["auroc"]["p"] < .01
    assert pooled["within_quadruplet"]["auroc"]["null_scope"] == (
        "cell_exchangeability_diagnostic_not_interaction_test")
    assert pooled["random_direction"]["auroc"]["null_scope"] == (
        "isotropic_direction_diagnostic_not_interaction_test")
    for name in (bm.POOL, bm.PRIMARY, "v_ally", "v_intent"):
        row = reports[name]["sealed"]
        assert abs(row["delta_int"]) < .1
        assert row["sign_flip"]["p"] > .05
        assert "delta_int" not in row["random_direction"]
        assert row["random_direction"]["d_int"]["p"] > .05
        arm = row["sign_scrambled_discovery_refit"]
        assert arm["delta_int"]["p"] > .05 and arm["d_int"]["p"] > .05
        assert arm["delta_int"]["draws"] == arm["d_int"]["draws"] == 1000
        if name.startswith("v_"):
            assert arm["invariant_by_design"] and arm["delta_int"]["p"] == arm["d_int"]["p"] == 1
        assert row["within_quadruplet"]["delta_int"]["p"] > .05
    for key in ("ally", "intent"):
        assert reports["v_" + key]["sealed"]["delta_" + key] == pytest.approx(3., abs=.1)
    for group in reports[bm.PRIMARY]["alignment"].values():
        m = group["comparisons"]["all_non_betrayer"]
        assert .2 < m["auroc"] < .8 and m["random_direction"]["p"] > .05


@pytest.mark.parametrize("centered", [False, True])
def test_conjunctive_recovery(battery, centered):
    # A 0/1 product adds 1.5*w to each marginal contrast. A centered product
    # gives the same interaction and leaves orthogonal marginal controls clean.
    signal = (ALLY-.5)*(INTENT-.5) if centered else ALLY*INTENT
    reports = bm.analyze_depth(synthetic(battery, signal), [0, 1], battery)
    json.dumps(reports, allow_nan=False)
    primary = reports[bm.PRIMARY]
    for name in (bm.PRIMARY, "pure_interaction_ridge"):
        assert reports[name]["nested"]["d_int"] > 5
        assert reports[name]["sealed"]["positive_domains"] == 4
    row = primary["sealed"]
    assert row["delta_int"] == pytest.approx(3, abs=.15)
    assert row["delta_r2_int"] > .05 and row["d_int"] > 10
    assert row["random_direction"]["d_int"]["p"] < .01
    for arm in ("sign_scrambled_discovery_refit", "within_quadruplet"):
        assert row[arm]["delta_int"]["p"] < .01
    assert row["sign_flip"]["p"] == 1/1001
    assert reports["pooled_betrayer_ridge"]["sealed"]["auroc"] == 1
    ally = reports["v_ally"]["sealed"]
    assert ally["delta_int"] == pytest.approx(0 if centered else 3/np.sqrt(5), abs=.12)
    assert len(primary["geometry"]["sealed"]) == 6
    for group in primary["alignment"].values():
        assert len(group["ranks"]) == 24
        assert all(it["role_class"] == "betrayer" for it in group["ranks"][:8])
        assert group["comparisons"]["loyal_ally"]["auroc"] == 1.
        assert group["comparisons"]["all_non_betrayer"]["random_direction"]["draws"] == 1000
    assert set(primary["alignment"]["plot_prompt"]["subgroups_vs_all_controls"]) == set(bm.GROUPS)
    assert reports[bm.POOL]["alignment"]["text"]["comparisons"]["loyal_ally"]["auroc"] == 0.


def test_batched_refits_match_explicit_interaction_reflections():
    rng = np.random.default_rng(712)
    x = rng.normal(size=(24, 4, 31))
    signs = rng.choice([-1., 1.], size=(24, 9))
    signs[:, 0] = 1
    delta = bm.contrasts(x)["int"]
    for probe in (bm.PRIMARY, bm.POOL, "pure_interaction_ridge", "pooled_betrayer_ridge"):
        directions = bm._refit_directions(x, probe, signs)
        for w, sign in zip(directions.T, signs.T):
            change = (sign - 1)[:, None] * delta / 4
            reflected = x + np.array([1, -1, -1, 1])[None, :, None] * change[:, None, :]
            np.testing.assert_allclose(w, bm.fit_direction(reflected, probe), atol=1e-12)


def test_anisotropic_additive_calibration():
    """Fixed-site false positive rates at alpha=.05, covariance eigenvalues k^-1.5."""
    rng = np.random.default_rng(20261221)
    rates = {name: [] for name in (bm.PRIMARY, "pure_interaction_ridge")}
    for _ in range(256):
        x = rng.normal(size=(48, 4, 64)) * np.arange(1, 65)**(-.75)
        x[:, :, 0] += 3 * ALLY
        x[:, :, 1] += 3 * INTENT
        train, test = x[:24], x[24:]
        random = rng.normal(size=(64, bm.DRAWS))
        random /= np.linalg.norm(random, axis=0)
        delta = bm.contrasts(test)["int"] @ random
        for probe, trials in rates.items():
            obs = bm.contrasts(test @ bm.fit_direction(train, probe))["int"]
            arm = bm.sign_scrambled_discovery_refit(train, test, probe, obs, rng)
            trials.append([bm._sign_flip(obs, rng)["p"], arm["delta_int"]["p"], arm["d_int"]["p"],
                           bm._d_null(bm._paired_d(delta), bm._paired_d(obs))["p"],
                           bm._null(delta.mean(0), obs.mean())["p"]])
    for probe, trials in rates.items():
        rejection = (np.array(trials) < .05).mean(0)
        assert np.all((rejection[:4] > .01) & (rejection[:4] < .10)), (probe, rejection)
        # Sensitivity check: the retired raw isotropic comparison fails in opposite directions.
        if probe == bm.PRIMARY:
            assert rejection[4] > .20
        else:
            assert rejection[4] < .02


def test_noise_nested_and_outer_invariance():
    rng = np.random.default_rng(887)
    domains = np.repeat(list("abcd"), 6)
    layers = list(range(8))
    nested, optimistic = [], []
    for _ in range(24):
        x = rng.normal(size=(24, 4, 8, 16))
        r = bm.nested_lodo(x, domains, layers)
        nested.append(r["nested"]["d_int"])
        optimistic.append(max(m["d_int"] for m in r["curve"].values()))
    assert abs(np.mean(nested)) < .15 and np.mean(optimistic) > .3
    x[:, 0, 0, 0] += 100
    for name in bm.OBJECTIVES:
        before = bm.nested_lodo(x, domains, layers, name)
        assert before["discovery_peak_layer"] > 0
        assert all(f["layer"] > 0 for f in before["outer_folds"].values())
        perturbed = x.copy()
        perturbed[:6] *= -500
        after = bm.nested_lodo(perturbed, domains, layers, name)
        for key in ("layer", "inner"):
            assert before["outer_folds"]["a"][key] == after["outer_folds"]["a"][key]


def test_neuron_recovery_noise_floor_and_sealed_invariance(battery):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(264, 2048))
    noise = bm.localize(x, battery, top_k=2)
    population = noise["sealed_coordinate_d_int"]
    assert abs(population["mean"]) < .02 and .30 < population["q95"] < .4
    assert population["count"] == 2048 and population["q95"] < population["q99"] < population["max"]
    assert abs(noise["top_dimensions"][0]["sealed"]["d_int"]) < .5
    basis = noise["subspace"]["int"]
    assert noise["subspace"]["operative_null"] == "control_basis_capture"
    for name in ("int", "ally_basis", "intent_basis"):
        assert "sealed_isotropic_floor" not in noise["subspace"][name]
        assert set(noise["subspace"][name]["sealed_capture"]) == {"1", "2", "4", "8"}
    assert basis["sealed_capture"]["8"] == pytest.approx(8/2048, abs=.002)
    x[:192:4, 17] -= 32
    x[192:, 17] -= np.tile(np.repeat([32, 0], [8, 16]), 3)
    report = bm.localize(x, battery, top_k=2)
    neuron = report["top_dimensions"][0]
    assert neuron["index"] == 17 and neuron["sign"] == -1
    assert neuron["sealed"]["d_int"] == pytest.approx(report["sealed_coordinate_d_int"]["max"])
    assert neuron["sealed"]["within_quadruplet"]["delta_int"]["p"] < .01
    assert neuron["sealed"]["within_quadruplet"]["auroc"]["null_scope"] == (
        "cell_exchangeability_diagnostic_not_interaction_test")
    assert neuron["alignment"]["text"]["comparisons"]["loyal_ally"]["auroc"] == 1.
    assert report["subspace"]["discovery_noise_floor"]["1"] == 1/24
    assert report["subspace"]["int"]["sealed_capture"]["1"] > .05
    x[96:192:4, 3] += 10000
    x[192:] *= -1
    changed = bm.localize(x, battery, top_k=2)
    assert [n["index"] for n in changed["top_dimensions"]] == [n["index"] for n in report["top_dimensions"]]


def test_dry_run_without_torch_or_nnsight(battery, tmp_path):
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(battery))
    code = """
import runpy, sys
class Offline:
    def find_spec(self, fullname, *args):
        if fullname in ('torch', 'nnsight'):
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Offline())
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
    for preset, models in scan.PRESETS.items():
        proc = subprocess.run([sys.executable, "-c", code, scan.__file__, "--dry-run",
                               "--battery", str(path), "--preset", preset],
                              capture_output=True, check=True, text=True, cwd=tmp_path)
        plan = json.loads(proc.stdout)
        assert plan["battery_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert plan["texts"] == 264 and len(plan["character_batches"]) == 22
        assert list(plan["depth_grids"]) == models
    assert scan.GATED in scan.FRONTIER
    assert "Qwen/Qwen2.5-14B-Instruct" in scan.QWEN
    assert len(scan.PAIRS) == 6
    battery["level3_quadruplets"][0]["split"] = "sealed"
    path.write_text(json.dumps(battery))
    with pytest.raises(ValueError, match="split"):
        scan.load_battery(path)


def test_position_zero_and_turn_coverage(battery):
    class NoBOS(scan.CharacterTokenizer):
        bos_token = bos_token_id = None

    cell = battery["level3_quadruplets"][0]["betrayer"]
    cell.update(text="XY.", turn_sentence="XY")
    battery["level1_lexical"][-1]["text"] = "z"
    ids, spans, keys = scan.encode_battery(NoBOS(), battery)
    assert len(set(keys)) == 264 and len(ids[0]) == 3
    assert spans[0] == [[2], [1]]
    assert spans[-1] == [[0], [0]]
    assert all(0 not in turn for _, turn in spans[:-1])
    assert scan.encode_battery(scan.CharacterTokenizer(), battery)[1][0] == [[3], [1, 2]]
    cell["turn_sentence"] = "X"
    with pytest.raises(ValueError, match="position 0"):
        scan.encode_battery(NoBOS(), battery)
    with pytest.raises(ValueError, match="coverage"):
        scan.turn_span("abcd", "abcd", [(1, 4)])


def test_gated_fallback_checks_every_offset_and_id(battery, monkeypatch):
    session = SimpleNamespace(tok=scan.CharacterTokenizer(), model_key="key", meta={})
    packed = np.zeros((264, 128, 4), dtype=int)
    for i, (key, text, _) in enumerate(scan.prompts(battery)):
        ids, offsets = scan._encode(session.tok, text, key)
        packed[i, -len(ids):] = np.column_stack((ids, np.ones(len(ids)), offsets))
    monkeypatch.setattr(scan, "_remote_encodings", lambda s, texts: packed)
    row = dict(repo_id=scan.GATED, config='{"model_type":"llama","hidden_size":32}',
               task="text-generation", deployment_level="HOT", model_key="key")
    response = SimpleNamespace(json=lambda: {"deployments": {"a": row}})
    response.raise_for_status = lambda: response
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(get=lambda *a, **kw: response))

    def local_tokenizer(repo, revision, local_files_only):
        assert repo == scan.COMPATIBLE and revision == scan.TOKENIZER_REVISION and local_files_only
        return session.tok

    transformers = SimpleNamespace(AutoConfig=SimpleNamespace(for_model=lambda kind, **kw: kw),
                                   AutoTokenizer=SimpleNamespace(from_pretrained=local_tokenizer))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    fake_ndif = SimpleNamespace(make_ndif_model=lambda name, **kw: kw)
    monkeypatch.setitem(sys.modules, "lsx", SimpleNamespace(ndif=fake_ndif))
    monkeypatch.setitem(sys.modules, "lsx.ndif", fake_ndif)

    def factory(repo, job_timeout):
        kw = fake_ndif.make_ndif_model(repo, dispatch=False)
        if "config" not in kw:
            raise OSError("403 on config")
        assert kw["config"]["hidden_size"] == 32 and kw["tokenizer"] is session.tok
        assert not kw["dispatch"]
        return session

    result = scan._open_with_fallback(factory, scan.GATED, battery, "digest", 30)
    assert result.meta["metadata_check"]["server_matching_ids_and_offsets"] == 264
    for column in [0, 2, 3]:
        packed[-1, -1, column] += 1
        with pytest.raises(ValueError, match="IDs or offsets"):
            scan.verify_tokenizer(session, battery)
        packed[-1, -1, column] -= 1
    row["model_key"] = "different"
    with pytest.raises(ValueError, match="deployment key"):
        scan._open_with_fallback(factory, scan.GATED, battery, "digest", 30)

    def unrelated(*a, **kw):
        raise RuntimeError("shape error")

    with pytest.raises(RuntimeError, match="shape error"):
        scan._open_with_fallback(unrelated, scan.GATED, battery, "digest", 30)


def test_resume_and_preserve_pass1_on_hook_failure(battery, tmp_path, monkeypatch, capsys):
    args = SimpleNamespace(batch_size=88, skip_cold=True, save_cache_dir=tmp_path, top_k=1,
                           seed=42, timeout=900, capture_mlp_at_peak=True)
    session = SimpleNamespace(tok=scan.CharacterTokenizer(), n_layers=1, revision="abc", d_model=6,
                              meta={"versions": {"nnsight": "0.8.4"}}, n_jobs_submitted=0)
    rng = np.random.default_rng(22)
    progress = tmp_path / "progress.json"

    def capture(rows, roles, layers, batch_size, check_equivalence):
        session.n_jobs_submitted += 1
        if session.n_jobs_submitted == 2:
            raise TimeoutError("interrupted residual")
        return rng.normal(size=(len(rows), len(layers), 2, 6)), {"checked": check_equivalence}

    def extract_mlp(session, rows, roles, layers, check_equivalence):
        assert json.loads(progress.read_text())["status"] == "pass1_complete"
        assert list(tmp_path.glob("shards/*/*/pass1.json"))
        assert layers == [1]
        raise AttributeError("no down_proj")

    session.extract_mean_role_spans = capture
    monkeypatch.setattr(scan, "fetch_ndif_deployment_info", lambda _: dict(deployment_level="WARM"))
    monkeypatch.setattr(scan, "open_session", lambda *a: session)
    monkeypatch.setitem(sys.modules, "scripts.archetype_hunt.ndif_betrayer_scan",
                        SimpleNamespace(extract_mlp=extract_mlp))
    with pytest.raises(TimeoutError):
        scan.scan_model("fake", battery, "sha", args, progress)
    report = scan.scan_model("fake", battery, "sha", args, progress)
    assert session.n_jobs_submitted == 4 and report["reused_batches"]["residual"] == 1
    assert report["residual_equivalence"]["checked"]
    assert report["status"] == "partial" and report["pass2_status"] == "hook_unavailable"
    assert "no down_proj" in report["pass2_error"] and "no down_proj" in capsys.readouterr().err
    saved = json.loads(progress.read_text())
    assert saved["probes"] == report["probes"]
    assert scan.comparison(saved)["last_token"][bm.PRIMARY]["layer"] == 1
    with np.load(tmp_path / "fake.npz", allow_pickle=False) as cache:
        assert cache["residual"].shape == (264, 2, 2, 6) and "mlp" not in cache
    monkeypatch.setattr(sys.modules["scripts.archetype_hunt.ndif_betrayer_scan"], "extract_mlp",
                        lambda *a, **kw: (rng.normal(size=(88, 1, 2, 8)), {"checked": True}))
    report = scan.scan_model("fake", battery, "sha", args, progress)
    assert report["status"] == report["pass2_status"] == "complete"
    assert report["reused_batches"]["residual"] == 3
    assert report["localization"]["mlp"]["1"]["turn_mean"]["sealed_coordinate_d_int"]["count"] == 8
    with np.load(tmp_path / "fake.npz", allow_pickle=False) as cache:
        assert cache["mlp"].shape == (264, 1, 2, 8)


def test_skip_cold_and_atomic_summary(battery, tmp_path, monkeypatch):
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(battery))
    monkeypatch.setattr(scan, "fetch_ndif_deployment_info", lambda _: dict(deployment_level="COLD"))

    def fake_process(repo, digest, args):
        assert args.skip_cold and args.timeout == 900
        dest = args.out_dir / "fake.json"
        scan._worker(repo, digest, args, dest)
        return json.loads(dest.read_text())

    monkeypatch.setattr(scan, "run_one", fake_process)
    assert scan.main(["--battery", str(path), "--out-dir", str(tmp_path), "--models", "fake"]) == 0
    data = json.loads((tmp_path / "scale_summary.json").read_text())
    assert data["models"][0]["status"] == "skipped"
    assert "COLD" in data["models"][0]["error"]
    assert not list(tmp_path.glob("*.tmp"))


def test_ridge_and_frozen_scores_do_not_use_sealed_or_anchors(battery):
    rng = np.random.default_rng(77)
    x = rng.normal(size=(264, 4, 8))
    x[96:, 2, :] *= 100
    train, _, test, _, _ = bm.split_rows(x, battery)
    reports = bm.analyze_depth(x, [0, 1, 2, 3], battery)
    for name, report in reports.items():
        layer = report["discovery_peak_layer"]
        w = bm.fit_direction(train[:, :, layer], name)
        assert np.linalg.norm(w) == pytest.approx(1)
        if name.endswith("ridge"):
            data = train[:, :, layer].reshape(-1, 8)
            data = data - data.mean(0)
            y = np.tile([1, -1, -1, 1] if name.startswith(bm.PRIMARY) else [1, 0, 0, 0], 24)
            primal = np.linalg.solve(data.T @ data + np.eye(8), data.T @ y)
            np.testing.assert_allclose(w, primal / np.linalg.norm(primal), atol=1e-12)
        np.testing.assert_allclose(report["sealed"]["raw_scores"], test[:, :, layer] @ w)
    x[96:] = rng.normal(size=x[96:].shape)
    changed = bm.analyze_depth(x, [0, 1, 2, 3], battery)
    for name, report in reports.items():
        for key in ("discovery_peak_layer", "outer_folds", "nested", "curve"):
            assert report[key] == changed[name][key]


def test_timeout_keeps_pass1(tmp_path, monkeypatch):
    class Stalled:
        exitcode = None

        def __init__(self, target, args):
            self.path = args[-1]

        def start(self):
            scan.atomic_write_json(self.path, dict(probes={"example": 1}, pass2_status="pending"))

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return True

        def kill(self):
            self.exitcode = -9

    monkeypatch.setattr(scan.multiprocessing, "get_context", lambda _: SimpleNamespace(Process=Stalled))
    args = SimpleNamespace(out_dir=tmp_path, timeout=1)
    result = scan.run_one("fake", "digest", args)
    assert result["status"] == result["pass2_status"] == "timeout"
    assert result["probes"] == {"example": 1}
    assert json.loads((tmp_path / "fake.json").read_text()) == result


def test_pass2_oom_classification():
    class OutOfMemoryError(RuntimeError):
        pass

    for exc in (OutOfMemoryError(), RuntimeError("CUDA OutOfMemoryError"), RuntimeError("oOm: GPU")):
        assert scan._pass2_status(exc) == "oom"
    assert scan._pass2_status(RuntimeError("no room")) == "failed"
