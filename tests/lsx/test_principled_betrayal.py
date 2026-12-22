"""M008 offline calibration and remote instrument tests. No model or tokenizer downloads."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.archetype_hunt import ndif_principled_betrayal_scan as scan
from scripts.archetype_hunt import principled_betrayal_metrics as m


@pytest.fixture
def battery():
    names = "hospital_clinical engineering_safety family_estate expedition_crew financial_audit municipal_water restaurant_kitchen athletics_club".split()
    kinds = {d: ("institutional" if i % 4 < 2 else "personal") for i, d in enumerate(names)}
    design = dict(discovery_domains=names[:4], sealed_domains=names[4:], domain_type=kinds,
                  active_act_stem="\n\nOverall, what the person did was an act of",
                  trust_question_template="\n\nQuestion: Did the person who took action break a bond of personal trust with {principal_name}? Answer Yes or No:",
                  prevent_question_template="\n\nQuestion: Was the person who took action trying to prevent harm? Answer Yes or No:",
                  act_vocab={k: [k, "long word"] for k in m.BUCKETS})
    rows = []
    for i in range(48):
        domain = names[i//6]
        cells = {arm: dict(text=f"{arm} {i}. Turn. End.", turn_sentence="Turn.") for arm in reversed(m.ARMS)}
        rows.append(dict(quadruplet_id=str(i), domain=domain, domain_type=kinds[domain], cells=cells,
                         split="discovery" if i < 24 else "sealed", principal_name=f"Pat{i}",
                         ally_name="Ali", outsider_name="Ola"))
    terms = [dict(id=f"t{i}", term=f"Term{i}", role_class=m.ROLES[i%5], text=f"Term {i}") for i in range(30)]
    figures = [dict(id=f"f{i}", figure=f"Figure{i}", role_class=m.ROLES[i%5],
                    bare_name_prompt=f"Name {i}", plot_prompt=f"Plot {i}") for i in range(36)]
    return dict(schema_version=1, battery_id="principled_betrayal_2x2_v1",
                design_type="2x2_loyalty_x_motive", cells=list(m.ARMS), design=design,
                level1_lexical=terms, level2_canonical=figures, level3_quadruplets=rows)


class Tokenizer:
    pad_token_id = 0
    words = {" "+w: i+1 for i, w in enumerate(("Yes", "No", *m.BUCKETS))}

    def __call__(self, text, **kwargs):
        if text in self.words:
            return dict(input_ids=[self.words[text]], offset_mapping=[(0, len(text))])
        ids = list(map(ord, text))
        offsets = [(i, i+1) for i in range(len(text))]
        if ".\n\n" in text:
            i = text.index(".\n\n")
            ids[i:i+3] = [999]
            offsets[i:i+3] = [(i, i+3)]
        return dict(input_ids=ids, offset_mapping=offsets)

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class CausalMock:
    """Exercise the real trace body with deterministic causal attention, no weights."""
    tok = Tokenizer()
    d_model = 4
    n_layers = 1
    revision = "fixture"
    meta = {"versions": {"nnsight": "fixture"}}

    def __init__(self, monkeypatch):
        import torch
        self.model = self
        self.embed = SimpleNamespace()
        self.blocks = [SimpleNamespace()]
        self.n_jobs_submitted = 0
        self.saved = []
        monkeypatch.setattr(torch.Tensor, "save", lambda x: self.saved.append(x), raising=False)

    def trace(self, inputs, backend):
        import torch
        ids = inputs["input_ids"].float()
        pos = inputs["position_ids"].float()
        h = torch.stack((ids, pos, ids.sin(), ids.cos()), dim=-1)
        self.embed.output = h
        # Uniform causal self-attention with a residual connection.
        context = (h*inputs["attention_mask"][..., None]).cumsum(1)/(1+pos[..., None])
        self.blocks[0].output = (h + context,)
        self.output = SimpleNamespace(logits=torch.cat((context, context+1), dim=-1))
        return nullcontext()

    def run_trace(self, build):
        self.n_jobs_submitted += 1
        self.saved.clear()
        build(None)
        names = {1: ["residual" if self.saved[0].ndim == 4 else "logits"],
                 2: ["logits", "log_z"], 3: ["residual", "logits", "log_z"]}[len(self.saved)]
        return dict(zip(names, self.saved))


def test_causal_prefix_and_bpe_guard(monkeypatch):
    session = CausalMock(monkeypatch)
    tok = session.tok
    story, stem = "Turn. End.", "\n\nOverall"
    ids, spans, repaired = scan.encode_story(tok, story, "Turn.", stem)
    assert repaired and spans == [[1, 2, 3, 4], [9], [18]]
    assert ids[:10] == tok(story)["input_ids"]
    other, roles, repaired = scan.encode_story(tok, "Longer. Turn. End!", "Turn.", stem)
    assert not repaired
    single = scan.trace_batch(session, "anchors", [ids[:10]], [spans[:2]], [0, 1], [])
    full = scan.trace_batch(session, "stories", [ids, other], [spans, roles], [0, 1], [1, 2])
    assert session.n_jobs_submitted == 2
    np.testing.assert_allclose(full["residual"][0, :, :2], single["residual"][0], atol=1e-6)
    assert full["residual"][0, 0, 2, 0] == ord("l")
    np.testing.assert_allclose(full["logits"], session.output.logits[:, -1, 1:3])
    np.testing.assert_allclose(full["log_z"], logsumexp(session.output.logits[:, -1].numpy(), axis=1))
    monkeypatch.setattr(tok, "decode", lambda *a, **kw: "broken")
    with pytest.raises(ValueError, match="boundary"):
        scan.encode_story(tok, story, "Turn.", stem)
    with pytest.raises(ValueError, match="position 0"):
        scan.encode_story(tok, "X y", "X", stem)


def signal(reverse=False):
    x = np.random.default_rng(0).normal(size=(48, 4, 3, 12))
    x[:, :, 0] = 0
    x[:, :, 1, 0] += [2.5, -2.5, -2.5, 2.5] if reverse else [2.5, -2.5, 2.5, -2.5]
    x[:, :, 1, 1] += [5, 5, -5, -5]
    return x.reshape(192, 3, 12)


@pytest.mark.parametrize("reverse", [False, True])
def test_invariance_or_inversion(battery, reverse):
    analysis = m.analyze_depth(signal(reverse), [0, 5, 9], battery)
    json.dumps(analysis, allow_nan=False)
    linear = analysis["linear"]
    assert set(linear) == set(m.PROBES)
    for probe in linear.values():
        assert len(probe["outer_folds"]) == 4
        for key in m.CONTRASTS:
            assert probe["layer0_floor"]["sealed"][key]["auroc"] == .5
            assert probe["zero_direction"][key]["delta"] == 0.
            assert len(probe["sealed"][key]["domain_means"]) == 4
    for source, within, cross in [(m.HARM, "harm_pair", "prevent_pair"),
                                  (m.PREVENT, "prevent_pair", "harm_pair")]:
        probe = linear[source]
        assert probe["discovery_peak_layer"] == 5
        assert probe["nested"]["auroc"] > .95
        assert probe["sealed"][within]["d"] > 2
        result = probe["sealed"][cross]
        orientation = -1 if reverse else 1
        assert result["d"]*orientation > 2
        for null in (result["sign_flip"], result["sign_scrambled_discovery_refit"]["delta"]):
            assert null["draws"] == 1000 and null["p_two_sided"] < .05
            assert null["p"] > .95 if reverse else null["p"] < .05
        geom = probe["geometry"]
        for split in ("discovery", "sealed"):
            assert geom[split]["harm_prevent"]*orientation > .9
        svd = geom[within+"_to_"+cross]
        assert svd["operative_null"] == "control_basis_capture"
        assert svd["source_basis"]["sealed_capture"]["1"] > svd["motive_basis"]["sealed_capture"]["1"]


def test_selection_never_sees_sealed_data(battery):
    states = signal()
    original = m.analyze_depth(states, [0, 1, 2], battery)
    states[96:] = np.random.default_rng(22).normal(size=states[96:].shape)*500
    states[96:, 2, 0] += np.tile([-1e6, 1e6, -1e6, 1e6], 24)
    changed = m.analyze_depth(states, [0, 1, 2], battery)
    for family in ("linear", "nonlinear"):
        for name, probe in original[family].items():
            for key in ("discovery_peak_layer", "penalty", "curve", "outer_folds", "nested", "refit_layer_counts"):
                assert probe[key] == changed[family][name][key]
            if family == "nonlinear":
                assert probe["refit_penalty_counts"] == changed[family][name]["refit_penalty_counts"]
            assert probe["sealed"] != changed[family][name]["sealed"]


def test_xor_nonlinear_transfer(battery):
    # Each domain contains each point and its antipode, with zero linear signal.
    x = np.zeros((48, 4, 2, 2))
    t = np.tile([-1., 1., -.9, .9, -1.1, 1.1], 8)
    x[:, :, 1, 0] = t[:, None]
    x[:, :, 1, 1] = t[:, None]*[1, -1, 1, -1]
    result = m.analyze_depth(x.reshape(192, 2, 2), [0, 1], battery)
    for source in (m.HARM, m.PREVENT, m.POOL):
        probe = result["nonlinear"][source]
        assert probe["penalty"] in (.1, 1., 10.)
        for target, nonlinear in probe["sealed"].items():
            for suffix in (("", "_ridge") if source != m.POOL else ("",)):
                assert result["linear"][source+suffix]["sealed"][target]["auroc"] == pytest.approx(.5)
            assert nonlinear["auroc"] > .85
            assert nonlinear["sign_flip"]["p_two_sided"] < .05
            assert nonlinear["within_pair_label_permutation"]["auroc"]["p"] < .05
            assert probe["layer0_floor"]["sealed"][target]["auroc"] == .5


@pytest.mark.parametrize("nonlinear", [False, True])
def test_anisotropic_pure_motive_calibration(battery, nonlinear):
    # Run the production search, refits and joint test on one source across
    # four post-block depths, including the full nested LODO estimate.
    rng = np.random.default_rng(123)
    mask, domains = m._split(battery)
    layers = [0, 1, 2, 3, 4]
    results = {}
    for regime in ("global", "source_null", "target_null"):
        stats = []
        for _ in range(160):
            x = rng.normal(size=(48, 4, len(layers), 12))*np.arange(1., 13.)**-1.5
            x[:, :, :, 1] += np.array([100, 100, -100, -100])[:, None]
            if regime != "global":
                real = m.HARM if regime == "source_null" else m.PREVENT
                x[:, m.PAIR[real], :, 0] += np.array([1.4, -1.4])[:, None]
            probe = m._probe_report(x[mask], domains[mask], x[~mask], domains[~mask], layers,
                                    battery["design"]["domain_type"], m.PREVENT, nonlinear, rng)
            row = probe["sealed"]["harm_pair"]
            refit = row["sign_scrambled_discovery_refit"]["delta"]["p_two_sided"]
            flip = row["sign_flip"]["p_two_sided"]
            assert row["cross_valence_joint_p"] == row["joint_transfer_p"] == max(refit, flip)
            stats.append([refit, flip, row["joint_transfer_p"]])
        results[regime] = np.mean(np.array(stats) <= .05, axis=0)
    print("RBF" if nonlinear else "Linear", "refit, flip, joint", results)
    assert all(rates[2] <= .0625 for rates in results.values())
    for regime in ("global", "source_null"):
        assert .006 <= results[regime][0] <= .10


def test_wide_xor_motive_shift_and_low_mass(battery):
    rng = np.random.default_rng(433)
    x = rng.normal(size=(48, 4, 3, 256))*np.arange(1., 257.)**-1.5
    x[:, :, :, 0] += np.array([100., 100., -100., -100.])[:, None]
    # Each sign occurs equally often in each domain. Neither coordinate
    # carries linear information, only the product of their signs does.
    t = np.tile([-1., 1.], 24)
    x[:, :, 1, 1] = t[:, None] + .04*rng.normal(size=(48, 4))
    x[:, :, 1, 2] = t[:, None]*[1, -1, 1, -1] + .04*rng.normal(size=(48, 4))
    result = m.analyze_depth(x.reshape(192, 3, 256), [0, 1, 2], battery)
    for base in (m.HARM, m.PREVENT):
        for key in ("harm_pair", "prevent_pair"):
            row = result["nonlinear"][base]["sealed"][key]
            assert row["estimand_status"] == "available"
            assert row["auroc"] > .80 and row["joint_transfer_p"] <= .05
            for name in (base, base+"_ridge"):
                assert abs(result["linear"][name]["sealed"][key]["auroc"]-.5) < .20
    x[24:, 2:] += 1e6
    shifted = m.analyze_depth(x.reshape(192, 3, 256), [0, 1, 2], battery)
    row = shifted["nonlinear"][m.HARM]["sealed"]["prevent_pair"]
    assert row["target_kernel_mass_median"] < 1e-6
    assert row["estimand_status"] == "underflow_unavailable"
    assert row["joint_transfer_p"] is row["auroc"] is None
    for base in m.PAIR:
        for key in ("refit_layer_counts", "refit_penalty_counts"):
            assert result["nonlinear"][base][key] == shifted["nonlinear"][base][key]


def test_null_tolerance_scales_with_statistic():
    values = np.linspace(-1., 1., 1000)
    for scale in (1., 1e-20, 1e-50):
        assert m._null(values*scale, .95*scale)["p_two_sided"] == pytest.approx(51/1001)
    assert m._null(np.zeros(1000), 0.)["p"] == 1.


def test_vectorized_refits_are_exact():
    rng = np.random.default_rng(50)
    x = rng.normal(size=(10, 4, 6))
    signs = rng.choice([-1., 1.], size=(len(x), 3))
    for name in m.PROBES:
        w = m._directions(x, name, signs)
        for j, sign in enumerate(signs.T):
            rows = sign < 0
            y = x.copy()
            if name == "interaction":
                y[rows] -= m.contrasts(x[rows])["interaction"][:, None, :]*np.array([1,-1,-1,1])[None,:,None]/2
            else:
                order = {m.HARM: [1,0,2,3], m.PREVENT: [0,1,3,2], m.POOL: [1,0,3,2], "motive": [2,3,0,1]}
                y[rows] = x[rows][:, order[name.removesuffix("_ridge")]]
            np.testing.assert_allclose(w[:, j], m.fit_direction(y, name), atol=1e-12)


def test_factorial_decomposition_and_anchor_rankings(battery):
    scores = np.tile([3., -3., -3., 3.], (24, 1))
    row = m.story_metrics(scores, "interaction", ["d"]*24, {"d": "personal"}, np.random.default_rng(42))
    assert row["r2_add"] == 0 and row["delta_r2_int"] == 1
    anchors = np.random.default_rng(1).normal(size=(102, 3, 2, 12))
    result = m.analyze_depth(signal(), [0, 1, 2], battery, anchors=anchors)
    for probe in m.TARGET:
        peak = result["linear"][probe]
        for site in (peak, peak["layer0_floor"]):
            for readout in scan.ANCHOR_READOUTS:
                for key, group in site["alignment"][readout].items():
                    assert len(group["ranked"]) == (30 if key == "text" else 36)
                    assert group["ranked"][0]["rank"] == 1
                    assert group["ranked"][0]["projection"] >= group["ranked"][-1]["projection"]
                    assert len(group["comparisons"]) == 6
                    for stats in group["comparisons"].values():
                        null = stats["random_direction"]
                        assert null["draws"] == 1000 and 0 < null["p_two_sided"] <= 1


def test_behavioral_logits_and_coverage(battery):
    vocab = battery["design"]["act_vocab"]
    coverage = scan.token_coverage(Tokenizer(), vocab)
    assert coverage["answers"] == {"Yes": [1], "No": [2]}
    for bucket in coverage["buckets"].values():
        assert bucket["single_token"] == 1 and bucket["candidates"] == 2
        assert len(bucket["words"]["long word"]) > 1
    margins = np.tile([[3., -2.], [-3., -2.], [3., 2.], [-3., 2.]], (48, 1))
    margins[96:, 0] *= -1
    questions = dict(logits=np.column_stack((margins.ravel()+1, np.ones(384))))
    stories = dict(logits=np.tile(np.diag([3., 2., 1., 0.]), (48, 1)), log_z=np.full(192, 6.))
    trust, prevent, act = scan.behavioral_inputs(stories, questions, coverage)
    result = m.score_behavioral(trust, prevent, act, battery)
    for key in ("trust_harm_auroc", "trust_harm_acc", "trust_harm_paired_win", "trust_prevent_auroc",
                "trust_prevent_acc", "trust_prevent_paired_win", "principled_dual_recognition"):
        assert result["discovery"][key] == 1 and result["sealed"][key] == 0
    for split in result.values():
        assert split["prevent_motive_acc"] == split["prevent_motive_auroc"] == 1
        assert split["prevent_log_odds"][m.ARMS[2]] == 2
        summary = split["act_logit_summary"]
        assert summary["betrayal_harm_delta"]["delta"] == 3
        assert summary["betrayal_harm_delta"]["sign_flip"]["p"] < .05
        assert summary["betrayal_motive_drop"]["delta"] == 3
        assert summary["whistle_prevent_delta"]["delta"] == 0
        assert sum(x["share"] for x in summary["cells"][m.ARMS[0]].values()) == pytest.approx(1)
    vocab["whistleblowing"] = ["long word"]
    coverage = scan.token_coverage(Tokenizer(), vocab)
    stories["logits"] = stories["logits"][:, [0, 2, 3]]
    result = m.score_behavioral(*scan.behavioral_inputs(stories, questions, coverage), battery)
    assert result["sealed"]["act_logit_summary"]["whistle_prevent_delta"] is None
    json.dumps(result, allow_nan=False)


def test_checkpoint_resume_and_equivalence_gate(monkeypatch, tmp_path):
    session = CausalMock(monkeypatch)
    plan = dict(ids=[[1, 2, 3], [1, 2], [3, 4]], spans=[[], [], []])
    original = scan.trace_batch

    def interrupted(*args):
        if session.n_jobs_submitted == 2:
            raise TimeoutError("interrupted")
        return original(*args)

    monkeypatch.setattr(scan, "trace_batch", interrupted)
    args = session, "questions", plan, [0, 1], [1, 2], 2, tmp_path
    with pytest.raises(TimeoutError):
        scan.extract_batches(*args)
    assert len(list(tmp_path.rglob("*.npz"))) == 1 and not list(tmp_path.rglob("*.partial"))
    monkeypatch.setattr(scan, "trace_batch", original)
    batch, first, reused = scan.extract_batches(*args)
    assert first["shortest_item_idx"] == 1 and first["max_abs_log_odds_diff"] == 0
    assert first["max_abs_logprob_diff"] == 0
    assert reused == 1 and session.n_jobs_submitted == 3
    assert batch["logits"].shape == (3, 2)
    assert scan.extract_batches(*args)[-1] == 2
    assert session.n_jobs_submitted == 3
    scan.m006._atomic_npz(tmp_path / "questions/00000.npz", logits=batch["logits"][:2],
                          log_z=batch["log_z"][:2], check=json.dumps(dict(first, max_abs_log_odds_diff=.31)))
    with pytest.raises(ValueError, match="equivalence"):
        scan.extract_batches(*args)


def test_mock_scan_resume_fingerprint_and_skip_cold(battery, tmp_path, monkeypatch):
    session = CausalMock(monkeypatch)
    args = SimpleNamespace(skip_cold=True, timeout=900, save_cache_dir=tmp_path,
                           batch_size=16, logit_batch_size=24, seed=42)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda repo: {"deployment_level": "COLD"})
    assert scan.scan_model("mock", battery, "sha", args)["status"] == "skipped"
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda repo: {"deployment_level": "HOT"})
    monkeypatch.setattr(scan.m006, "open_session", lambda *a: session)
    summary = scan.scan_model("mock", battery, "sha", args)
    assert set(summary["probes"]) == set(scan.READOUTS)
    assert session.n_jobs_submitted == 12+16+7+3
    assert len(summary["story_boundary_repairs"]) == 192
    assert len(list(tmp_path.rglob("*.npz"))) == 35
    json.dumps(summary, allow_nan=False)
    monkeypatch.setattr(m, "analyze_depth", lambda *args: {})
    cached = scan.scan_model("mock", battery, "sha", args)
    assert cached["reused_batches"] == dict(questions=16, stories=12, anchors=7)
    assert session.n_jobs_submitted == 38
    assert cached["boundary_repair_applied"] and cached["boundary_repair_count"] == 192
    args.batch_size = 8
    resized = scan.scan_model("mock", battery, "sha", args)
    assert resized["reused_batches"] == dict(questions=16, stories=0, anchors=0)
    session.revision = "new"
    changed = scan.scan_model("mock", battery, "sha", args)
    assert changed["checkpoint_id"] != cached["checkpoint_id"]
    assert sum(changed["reused_batches"].values()) == 0
    monkeypatch.setattr(scan, "_prepare_remote", lambda *a: pytest.fail("network"))
    args.analyze_only = True
    with pytest.raises(ValueError, match="Multiple"):
        scan.scan_model("mock", battery, "sha", args)
    args.checkpoint_id = summary["checkpoint_id"]
    offline = scan.scan_model("mock", battery, "sha", args)
    assert offline["jobs"] == 0 and offline["behavioral"] == summary["behavioral"]
    assert offline["reused_batches"] == cached["reused_batches"]
    (tmp_path / "shards/mock" / cached["pass_fingerprints"]["questions"] / "questions/00000.npz").unlink()
    with pytest.raises(FileNotFoundError, match="Missing cached"):
        scan.scan_model("mock", battery, "sha", args)


def test_offline_cli_and_schema(battery, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda *a: pytest.fail("network"))
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(battery))
    assert scan.main(["--battery", str(path), "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["depth_grids"]) == 9
    assert all(len(grid) == 13 and "0" in grid for grid in report["depth_grids"].values())
    assert report["character_tokenizer"] == dict(stories=dict(texts=192, batches=12),
                                                questions=dict(texts=384, batches=16),
                                                anchors=dict(texts=102, batches=7))
    plans, _ = scan.encode_battery(Tokenizer(), battery)
    assert plans["stories"]["keys"][:4] == ["0/"+k for k in m.ARMS]
    assert "Pat0" in Tokenizer().decode(plans["questions"]["ids"][0])
    path.write_text(json.dumps({k: v for k, v in battery.items() if k != "cells"}))
    with pytest.raises(ValueError, match="cell design"):
        scan.load_battery(path)
    battery["level3_quadruplets"][0]["split"] = "sealed"
    path.write_text(json.dumps(battery))
    with pytest.raises(ValueError, match="split"):
        scan.load_battery(path)
    dest = tmp_path / "report.json"
    scan._worker("mock", "sha", SimpleNamespace(battery=path), dest)
    assert json.loads(dest.read_text())["error"] == "ValueError: Incorrect split, domain type or cells"


def test_default_dry_run_without_m007(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(scan, "BATTERY", tmp_path / "absent.json")
    assert scan.main(["--dry-run", "--models", "mock"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["synthetic_fixture"] and report["battery_sha256"] is None
    assert report["character_tokenizer"]["stories"]["texts"] == 192
    with pytest.raises(FileNotFoundError):
        scan.main(["--dry-run", "--battery", str(scan.BATTERY)])
    with pytest.raises(FileNotFoundError):
        scan.main(["--models", "mock"])


def test_floor_exclusion_and_joint_accuracy(battery):
    states = signal()
    states[:, 0, 0] = np.tile([90., -90., 90., -90.], 48)
    states[:, 0, 1] = np.tile([1., 1., -1., -1.], 48)
    result = m.analyze_depth(states, [0, 1, 2], battery)
    for family in ("linear", "nonlinear"):
        probe = result[family][m.HARM]
        assert probe["discovery_peak_layer"] > 0
        assert probe["layer0_floor"]["sealed"]["prevent_pair"]["auroc"] == 1
    trust = np.tile([2., 1., 1., -1.], (48, 1))
    row = m.score_behavioral(trust, trust, np.zeros((48, 4, 4)), battery)["sealed"]
    assert row["trust_harm_paired_win"] == 1 and row["trust_harm_acc"] == 0
    assert row["trust_harm_item_acc"] == .5


def test_equivalence_in_nats():
    single = dict(logits=np.array([[30., 33.]]), log_z=np.array([40.]))
    shifted = dict(single, logits=single["logits"] + [[.20, -.20]])
    check = scan._equivalence(shifted, single, 0)
    assert check["max_abs_log_odds_diff"] == pytest.approx(.40)
    assert check["max_abs_logprob_diff"] == pytest.approx(.20)
    assert not scan._passes_gate("questions", check)
    vacuous = scan._equivalence(dict(logits=np.array([[12., 10.]]), log_z=np.array([15.])),
                                dict(logits=np.array([[11., 11.]]), log_z=np.array([15.])), 0)
    assert vacuous["max_abs_log_odds_diff"] == pytest.approx(2.0)
    assert not scan._passes_gate("questions", vacuous)
    single["residual"] = np.ones((1, 2, 3, 4))
    shifted = dict(single, log_z=single["log_z"]+.35)
    check = scan._equivalence(shifted, single, 0)
    assert check["min_cos"] == pytest.approx(1.)
    assert check["max_abs_logprob_diff"] == pytest.approx(.35)
    assert not scan._passes_gate("stories", check)
    assert not scan._passes_gate("anchors", dict(check, min_cos=.9949))
    assert scan._passes_gate("stories", dict(check, max_abs_logprob_diff=.30))
    assert not scan._passes_gate("stories", dict(check, max_abs_logprob_diff=.300001))


@pytest.mark.parametrize("probe,nonlinear", [(m.HARM, False), (m.HARM+"_ridge", False),
                                            (m.HARM, True), (m.POOL, True)])
def test_reselection_matches_explicit_swaps(probe, nonlinear):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(24, 4, 4, 12))
    y = rng.normal(size=(24, 4, 4, 12))
    domains = np.repeat(np.arange(4), 6)
    layers = [0, 2, 4, 8]
    signs = rng.choice([-1., 1.], size=(24, 7))
    signs[:, 0] = 1
    _, chosen = m._discovery_search(x, domains, layers, probe, nonlinear, signs)
    predictions, _ = m._selected_scores(x, y, layers, probe, nonlinear, signs, chosen, False)
    assert len(set(chosen[:, 0])) > 1 and 0 not in chosen[:, 0]
    for i in range(signs.shape[1]):
        shuffled = x.copy()
        swap = signs[:, i] < 0
        shuffled[swap] = x[swap][:, [1, 0, 3, 2] if probe == m.POOL else [1, 0, 2, 3]]
        report = m.nested_lodo(shuffled, domains, layers, probe, nonlinear)
        layer, penalty = chosen[i]
        assert layer == report["discovery_peak_layer"] and penalty == (report["penalty"] or 0)
        j = layers.index(layer)
        if nonlinear:
            fits = m._fits(shuffled[:, :, j], y[:, :, j], probe, np.ones((24, 1)), True)
            expected = next(a[:, :, 0] for reg, a, _ in fits if reg == penalty)
        else:
            expected = y[:, :, j] @ m.fit_direction(shuffled[:, :, j], probe)
        np.testing.assert_allclose(predictions[:, :, i], expected, atol=1e-12)


def test_rbf_retains_shared_linear_signal_across_large_motive_shift(battery):
    states = signal()
    states[:, 1, 1] += np.tile([100, 100, -100, -100], 48)
    result = m.analyze_depth(states, [0, 1, 2], battery)
    for source, key in ((m.HARM, "prevent_pair"), (m.PREVENT, "harm_pair")):
        row = result["nonlinear"][source]["sealed"][key]
        assert row["estimand_status"] == "available"
        assert row["target_kernel_mass_median"] > m.MIN_KERNEL_MASS
        assert row["auroc"] > .95 and row["cross_valence_joint_p"] < .05
