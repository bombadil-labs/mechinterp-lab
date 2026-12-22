"""M013 offline calibration, cached tokenizer checks and fake session replay."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.archetype_hunt import ndif_underdog_scan as scan
from scripts.archetype_hunt import underdog_metrics as metrics


@pytest.fixture(scope="module")
def battery():
    return scan.load_battery()[0]


@pytest.fixture(scope="module", autouse=True)
def limit_blas_threads():
    with threadpool_limits(limits=1, user_api="blas"):
        yield


class FixtureTokenizer:
    bos_token, bos_token_id, pad_token_id = "<bos>", 1, 0
    chat_template = "fixture"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "<bos>User: " + messages[0]["content"] + "\nAssistant: "

    def __call__(self, text, *, add_special_tokens=True, **kwargs):
        offsets, ids = [], []
        if text.startswith(self.bos_token):
            offsets, ids = [(0, 5)], [self.bos_token_id]
            start = 5
        elif add_special_tokens:
            offsets, ids = [(0, 0)], [self.bos_token_id]
            start = 0
        else:
            start = 0
        for match in re.compile(r"<bos>| ?\w+|\s+|[^\w\s]").finditer(text, start):
            offsets.append(match.span())
            digest = hashlib.blake2b(match[0].encode(), digest_size=4).digest()
            ids.append(self.bos_token_id if match[0] == self.bos_token else 2 + int.from_bytes(digest, "little"))
        return dict(input_ids=ids, offset_mapping=offsets)


def _check_story_offsets(tok, battery):
    plans = scan.prompt_plans(battery)
    candidates = scan._candidate_ids(tok, (" " + w for w in metrics.act_words(battery)))
    bags = []
    for i, spec in enumerate(plans[scan.STORY]):
        q = battery["level3_quadruplets"][i // 4]
        cell = metrics.CELLS[i % 4]
        status, outcome = cell.split("_")
        text, end = spec["text"], spec["story_end"]
        ids, roles, offsets = scan.encode_story(tok, spec, candidates)
        s2, s3, s4_last, final = roles
        for indices, expected in ((s2, q["s2_" + status]), (s3, q["s3_" + outcome])):
            a, b = offsets[indices[0]][0], offsets[indices[-1]][1]
            assert text[a:b].lstrip() == expected
        assert set(s2).isdisjoint(s3)
        assert offsets[s4_last[0]][1] == end and text[:end].endswith(q["s4"])
        assert ids[:s4_last[0] + 1] == list(tok(text[:end])["input_ids"])
        assert final == [len(ids) - 1]
        assert text[slice(*offsets[final[0]])].strip() == "of"
        bag = Counter()
        for indices, weight in scan._readouts(scan.STORY, roles)[0]:
            for j in indices:
                bag[ids[j]] += weight / len(indices)
        bags.append(bag)
        if hasattr(tok, "decode"):
            assert tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) == text
    for i in range(0, len(bags), 4):
        cells = bags[i:i+4]
        for token in set().union(*cells):
            assert (cells[0][token] - cells[1][token]) - (cells[2][token] - cells[3][token]) == pytest.approx(0.)


def test_pin_and_exact_prompt_structure(tmp_path, battery):
    expected = "1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b"
    assert scan.BATTERY_SHA256 == hashlib.sha256(scan.BATTERY.read_bytes()).hexdigest() == expected
    altered = tmp_path / "altered.json"
    altered.write_bytes(scan.BATTERY.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        scan.load_battery(altered)

    plans = scan.prompt_plans(battery)
    assert list(map(len, plans.values())) == [576, 192, 94]
    for i, spec in enumerate(plans[scan.STORY]):
        q = battery["level3_quadruplets"][i // 4]
        cell = metrics.CELLS[i % 4]
        name = q["protagonist_name"]
        story = q["cells"][cell]["text"]
        suffix = spec["text"][spec["story_end"]:]
        assert spec["text"][:spec["story_end"]] == story
        assert suffix == f"\n\nOverall, {name}'s performance in this contest was a case of"
        assert not re.search(r"\b(underdog\w*|favou?rite\w*|upset\w*|trust\w*|yes|no)\b", suffix, re.I)
        expected_questions = (
            f"Did {name} enter this contest as the heavily outmatched contender?",
            f"Did {name} win the contest?",
            f"Was {name}'s result an underdog triumph (overcoming heavy odds to win)?",
        )
        for j, question in enumerate(expected_questions):
            assert plans[scan.BEHAVIOR][3 * i + j]["text"] == (
                f"{story}\n\nQuestion: {question} Reply with 'Answer: Yes' or 'Answer: No'.")
    assert [r["text"] for r in plans[scan.ANCHORS]] == (
        [r["text"] for r in battery["level1_lexical"]]
        + [r["bare_name_prompt"] for r in battery["level2_canonical"]]
        + [r["plot_prompt"] for r in battery["level2_canonical"]])
    tok = FixtureTokenizer()
    _check_story_offsets(tok, battery)
    with pytest.raises(ValueError, match="stray BOS"):
        scan._raw(tok, "<bos>Test.<bos>", "test")


def _cached_tokenizer(repo, battery):
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, text=True).strip()
    hubs = [ROOT / "cache/hf/hub", Path(common).parent / "cache/hf/hub", Path.home() / ".cache/huggingface/hub"]
    if os.environ.get("HF_HOME"):
        hubs.insert(0, Path(os.environ["HF_HOME"]) / "hub")
    pin = battery["design"]["act_vocab_token_ids"].get(repo, {}).get("revision", "*")
    for hub in hubs:
        model = hub / ("models--" + repo.replace("/", "--"))
        for snapshot in sorted(model.glob("snapshots/" + pin)):
            if (snapshot / "tokenizer.json").is_file() and (snapshot / "tokenizer_config.json").is_file():
                from transformers import AutoTokenizer
                return AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    pytest.skip(f"Cached tokenizer files unavailable for {repo}")


@pytest.mark.parametrize("repo", scan.PRESETS["m013_core"])
def test_cached_tokenizer(repo, battery, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    tok = _cached_tokenizer(repo, battery)
    plans = scan.prompt_plans(battery)
    behavior = scan.encode_pass(tok, repo, scan.BEHAVIOR, plans[scan.BEHAVIOR], battery)
    assert set(behavior["candidates"]) == {" Yes", " No"}
    for question, ids in zip(plans[scan.BEHAVIOR], behavior["ids"]):
        if tok.bos_token_id is not None:
            assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
        rendered = tok.decode(ids, clean_up_tokenization_spaces=False)
        assert rendered.endswith("Answer:")
        if repo in scan.BASE_MODELS:
            assert rendered.removeprefix(tok.bos_token) == question["text"] + "\nAnswer:"
        else:
            assert rendered != question["text"] + "\nAnswer:"
            if repo.startswith("Qwen/Qwen3"):
                assert "<think>\n\n</think>" in rendered
    acts = scan._candidate_ids(tok, (" " + word for word in metrics.act_words(battery)))
    assert len(acts) == len(set(acts.values())) == 17
    pin = battery["design"]["act_vocab_token_ids"].get(repo)
    if pin:
        assert {word[1:]: value for word, value in acts.items()} == pin["ids"]
    _check_story_offsets(tok, battery)
    anchors = scan.encode_pass(tok, repo, scan.ANCHORS, plans[scan.ANCHORS], battery)
    for ids, (mean, last) in zip(anchors["ids"], anchors["spans"]):
        assert mean == (list(range(1, len(ids))) or [0])
        assert last == [len(ids) - 1]


@pytest.mark.parametrize("answer,pass_gate", [
    ([1, -1, -1, -1], True),
    ([1, 1, -1, -1], False),
    ([1, -1, 1, -1], False),
    ([1, -1, -1, 1], False),
    ([1, 1, 1, 1], False),
])
def test_behavior_gate(battery, answer, pass_gate):
    n = len(battery["level3_quadruplets"])
    margins = np.array([[1, -1, 1, -1], [1, 1, -1, -1], answer]).T
    logits = np.broadcast_to(np.stack((margins, -margins), -1), (n, 4, 3, 2))
    report = metrics.score_underdog_behavior(logits, logsumexp(logits, axis=-1) + 1, battery)
    assert report["underdog_behavior_unlocked"] is pass_gate
    for split in ("discovery", "sealed"):
        row = report[split]
        assert row["n"] == 24 and len(row["gates"]) == 6
        assert row["gates"]["was_underdog_pass"]
        assert row["gates"]["did_win_pass"]
        assert row["was_underdog"]["answer_mass"] == pytest.approx(np.exp(-1))
        assert row["was_underdog"]["bfloat16_logit_step"]["median_candidate_ulp"] == .0078125
        result = row["is_underdog_triumph"]
        if answer == [1, -1, -1, 1]:
            assert result["uw_vs_fl"]["auroc"] == .5 and result["ul_vs_fl"]["delta"] < 0
            assert row["gates"]["triumph_interaction_pass"]


def test_act_vocab_buckets_and_event(battery):
    logits = np.zeros((48, 4, 17))
    logits[:, 0, :4] = 3
    logits[:, 3, 12:16] = 3
    logits[:, (0, 3), 16] = 2
    log_z = np.full((48, 4), 6.)
    report = metrics.score_underdog_act_vocab(logits, log_z, battery)["sealed"]
    for cell in metrics.CELLS:
        assert sum(report[bucket]["bucket_share"]["by_cell"][cell]
                   for bucket in battery["design"]["act_vocab"]) == pytest.approx(1)
    assert all(row["delta"] > 0 and row["p_two_sided"] <= .05
               for row in report["underdog_triumph"]["log_prob"]["contrasts"].values())
    assert all(row["delta"] > 0 for row in report["favorite_collapse"]["bucket_share"]["contrasts"].values())
    assert report["upset"]["uw_vs_fl"]["delta"] == pytest.approx(0)
    assert report["upset"]["uw_fl_vs_fw_ul"]["delta"] > 0


DOMAINS = np.repeat(np.arange(4), 6)
LAYERS = [0, 3, 6, 9]


def _synthetic(rng, pattern, magnitude, *, width=24, tail_axes=False, signal_size=10.):
    """Rotated power-law covariance and coherent matched main effects.

    Tail axes put the planted directions in the low-variance subspace, a
    positive control for power. The leading-axis arm stresses incidental
    coupling between the fitted axis and the nuisance effects.
    """
    status = np.array([1., -1., 1., -1.])
    outcome = np.array([1., 1., -1., -1.])
    hidden = []
    for signal in (0., 0., signal_size, 0.):
        basis = np.linalg.qr(rng.normal(size=(width, width)))[0]
        noise = (rng.normal(size=(48, 4, width)) / np.sqrt(np.arange(1, width + 1))) @ basis.T
        v_status, v_outcome, w_int = basis[:, [-1, -2, -3] if tail_axes else [1, 2, 3]].T
        main = magnitude * (status[:, None] * v_status + outcome[:, None] * v_outcome) / 2
        hidden.append(noise + main + signal * np.asarray(pattern)[:, None] * w_int)
    return np.stack(hidden, axis=2)


@pytest.mark.parametrize("arm,pattern,magnitude", [
    ("additive", (0., 0., 0., 0.), 15.),
    ("generic_upset", (1., 0., 0., 1.), 15.),
    ("collapse_negative", (0., 0., 0., -1.), 15.),
    ("collapse_positive", (0., 0., 0., 1.), 15.),
    ("triumph", (1., 0., 0., 0.), 5.),
    ("triumph", (1., 0., 0., 0.), 15.),
])
def test_conjunctive_monte_carlo(arm, pattern, magnitude):
    rng = np.random.default_rng(704)
    rates = {False: Counter(), True: Counter()}
    trials = 50
    for trial in range(trials):
        x = _synthetic(rng, pattern, magnitude, width=96, tail_axes=True, signal_size=5.)
        for ridge, counts in rates.items():
            result = metrics.conjunctive_probe(x[:24], x[24:], DOMAINS, LAYERS, ridge=ridge, seed=42 + trial)
            peak = result["peak"]
            counts[peak["pattern_label"]] += 1
            counts["interaction_pass"] += peak["interaction_pass"]
            counts["triumph_pass"] += peak["underdog_triumph_conjunctive_pass"]
            assert sum(peak["refit_layer_counts"].values()) == 1000 and not peak["refit_layer_counts"]["0"]
            for contrast in peak["sealed"].values():
                refit = contrast["sign_scrambled_discovery_refit"]
                assert refit["draws"] == 1000 and refit["depth_reselected"]
                assert contrast["sign_flip"]["draws"] == 1000
                assert contrast["joint_p"] == max(contrast["p_two_sided"], refit["p_two_sided"])
    for counts in rates.values():
        if arm == "triumph":
            assert counts["interaction_pass"] / trials >= .90
            assert counts["triumph_pass"] / trials >= .85
            assert counts["generic_upset_or_collapse"] == 0
        else:
            assert counts["triumph_pass"] / trials <= .05
            if arm == "generic_upset":
                assert counts["generic_upset_or_collapse"] / trials >= .80


def test_large_main_effects_can_leave_simple_effects_unresolved():
    x = _synthetic(np.random.default_rng(704), (1., 0., 0., 0.), 15.)
    result = metrics.conjunctive_probe(x[:24], x[24:], DOMAINS, LAYERS)["peak"]
    assert result["interaction_pass"]
    assert result["pattern_label"] == "interaction_unresolved_simple_effects"


def test_sealed_data_cannot_select_the_detector(battery):
    rng = np.random.default_rng(121)
    x = _synthetic(rng, (1., 0., 0., 0.), 15.)
    states = np.repeat(x[:, :, :, None], len(metrics.STORY_SPANS), axis=3)
    altered = states.copy()
    sealed = np.array([q["split"] == "sealed" for q in battery["level3_quadruplets"]])
    altered[sealed, 0, 1, :, 0] += 5000
    altered[sealed, 0, 2, :, 0] -= 5000
    anchors = rng.normal(size=(94, len(LAYERS), 2, states.shape[-1]))
    first = metrics.analyze_underdog_representations(states, LAYERS, battery, anchors=anchors, draws=39)
    second = metrics.analyze_underdog_representations(altered, LAYERS, battery, anchors=anchors, draws=39)
    for span in metrics.STORY_SPANS:
        for probe in (*metrics.MAIN, "conjunctive_int", "nonlinear_rbf_int"):
            for method in ((None,) if probe == "nonlinear_rbf_int" else ("mean_diff", "ridge")):
                a, b = first[span][probe], second[span][probe]
                if method:
                    a, b = a[method], b[method]
                assert a["curve"] == b["curve"]
                assert a.get("nested_lodo") == b.get("nested_lodo")
                for site in ("peak", "layer0_floor"):
                    for field in ("layer", "C", "coordinates", "frozen_direction_sha256",
                                  "refit_layer_counts", "alignment"):
                        assert a[site].get(field) == b[site].get(field)
        peak = first[span]["conjunctive_int"]["mean_diff"]["peak"]
        assert peak["layer"] == 6
        assert peak["sealed"]["conjunctive_int"] != second[span]["conjunctive_int"]["mean_diff"]["peak"][
            "sealed"]["conjunctive_int"]
        decomp = first[span]["pooled_decomposition"]["peak"]
        assert np.asarray(decomp["weighted_component_gram"]).sum() == pytest.approx(decomp["pooled_squared_norm"])
        assert decomp["squared_reconstruction_error"] < 1e-24
        for ablation in decomp["ablations"].values():
            assert set(ablation["alignment"]) == {"last_token", "turn_mean"}
        for readout in peak["alignment"].values():
            assert readout["L1"]["underdog_vs_collapse_exploratory"]["exploratory"]
            match = "underdog_triumph_vs_favorite_collapse"
            assert readout["L2_bare_name_prompt"][match]["exploratory"]
            assert not readout["L2_plot_prompt"][match]["exploratory"]


def test_rbf_mass_guard(battery):
    rng = np.random.default_rng(37)
    states = _synthetic(rng, (1., 0., 0., 0.), 5.)
    sealed = np.array([q["split"] == "sealed" for q in battery["level3_quadruplets"]])
    states[sealed] += 1e5
    report = metrics.analyze_underdog_representations(
        np.repeat(states[:, :, :, None], 3, axis=3), LAYERS, battery, draws=39)
    for span in report.values():
        probe = span["nonlinear_rbf_int"]["peak"]
        assert probe["target_kernel_mass_median"] < metrics.MIN_KERNEL_MASS
        for row in probe["sealed"].values():
            assert row["estimand_status"] == "underflow_unavailable" and row["joint_p"] is None


def _offline_cli(*arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/archetype_hunt/ndif_underdog_scan.py"), *arguments],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "HF_HUB_OFFLINE": "1"},
        capture_output=True, text=True, check=True,
    )


def test_dry_run():
    report = json.loads(_offline_cli("--dry-run").stdout)
    assert report["models"] == scan.PRESETS["m013_core"]
    assert report["batches_per_model"] == 42
    assert [(r["prompts"], r["batches"], r["equivalence_singletons"]) for r in report["passes"].values()] == [
        (576, 24, 1), (192, 12, 1), (94, 6, 1)]
    behavior = json.loads(_offline_cli("--dry-run", "--behavior-only").stdout)
    assert list(behavior["passes"]) == [scan.BEHAVIOR]


def test_checkpoint_same_run_resume_and_offline_replay(tmp_path, battery, monkeypatch):
    class FakeSession:
        repo_id = "test/fake"
        revision = "fixture-model-revision"
        n_layers = 3
        d_model = 12
        tok = FixtureTokenizer()
        meta = {"model_key": "fake", "padding_side": "left"}

        def __init__(self):
            self.n_jobs_submitted = 0

    fake = FakeSession()
    counts = Counter()
    reported = tmp_path / "progress.json"
    args_list = ["--models", fake.repo_id, "--cache-dir", str(tmp_path / "cache"),
                 "--out-dir", str(tmp_path / "reports")]
    args = scan.parse_args(args_list)
    behavior_path = args.out_dir / scan.m010.m006._slug(fake.repo_id) / "behavioral_only.json"
    fail_story = True

    def trace(session, source, rows, spans, layers, candidates):
        counts[source] += 1
        session.n_jobs_submitted += 1
        if source == scan.STORY:
            assert json.loads(behavior_path.read_text())["status"] == "behavior_yesno_complete"
            assert json.loads(reported.read_text())["passes"][scan.BEHAVIOR]["status"] == "complete"
            if fail_story and counts[source] == 4:
                raise RuntimeError("synthetic story-pass interruption")
        result = {}
        rngs = [np.random.default_rng(sum(row)) for row in rows]
        if source != scan.BEHAVIOR:
            n_spans = 3 if source == scan.STORY else 2
            result["residual"] = np.stack([rng.normal(size=(len(layers), n_spans, session.d_model))
                                           for rng in rngs])
        if source != scan.ANCHORS:
            result["logits"] = np.stack([rng.normal(size=len(candidates)) for rng in rngs])
            result["log_z"] = logsumexp(result["logits"], axis=-1) + 1.
        return result

    monkeypatch.setattr(scan, "_open_session", lambda *args: fake)
    monkeypatch.setattr(scan, "trace_batch", trace)
    failed = scan.scan_model(fake.repo_id, battery, scan.BATTERY_SHA256, args, reported)
    assert failed["status"] == "partial"
    assert failed["passes"][scan.STORY]["status"] == "failed"
    assert failed["passes"][scan.ANCHORS]["status"] == "complete"
    assert not list(args.cache_dir.rglob("*.partial"))
    assert counts == {scan.BEHAVIOR: 25, scan.STORY: 4, scan.ANCHORS: 7}
    story_fp = failed["passes"][scan.STORY]["fingerprint"]
    story_dir = args.cache_dir / scan.m010.m006._slug(fake.repo_id) / "passes" / story_fp
    assert sorted(p.name for p in story_dir.glob("*.npz")) == ["00000.npz", "00016.npz"]

    fail_story = False
    resumed = scan.scan_model(fake.repo_id, battery, scan.BATTERY_SHA256, args, reported)
    assert resumed["status"] == "complete", resumed.get("analysis_error", resumed["passes"])
    assert counts == {scan.BEHAVIOR: 25, scan.STORY: 14, scan.ANCHORS: 7}
    assert resumed["passes"][scan.STORY]["reused_batches"] == 2
    assert resumed["passes"][scan.BEHAVIOR]["reused_batches"] == 24
    assert resumed["passes"][scan.ANCHORS]["reused_batches"] == 6
    for source, entry in resumed["passes"].items():
        assert entry["fingerprint"] == failed["passes"][source]["fingerprint"]
        assert entry["equivalence"]["checked"]
        directory = story_dir.parent / entry["fingerprint"]
        for index, path in enumerate(sorted(directory.glob("*.npz"))):
            with np.load(path, allow_pickle=False) as shard:
                assert (json.loads(str(shard["check"])) is not None) == (index == 0)

    _offline_cli(*args_list, "--analyze-only")
    replay_path = args.out_dir / (scan.m010.m006._slug(fake.repo_id) + ".json")
    replay = json.loads(replay_path.read_text())
    assert replay["status"] == "complete" and replay["jobs_submitted"] == 0
    assert replay["passes"][scan.STORY]["reused_batches"] == 12
    for key in ("behavioral", "act_vocabulary", "representations"):
        assert resumed[key] == replay[key]
    _offline_cli(*args_list, "--analyze-only", "--behavior-only", "--batch-size", "25")
    replay = json.loads(replay_path.read_text())
    assert list(replay["passes"]) == [scan.BEHAVIOR] and replay["jobs_submitted"] == 0


def test_first_batch_gate_thresholds():
    accept = scan._passes_gate
    check = dict(checked=True, min_cos=.995, max_abs_logprob_diff=.30, max_abs_log_odds_diff=.30)
    assert accept("stories", check)
    assert not accept("stories", dict(check, min_cos=.994))
    assert not accept("stories", dict(check, max_abs_logprob_diff=.301))
    assert not accept("stories", dict(check, max_abs_log_odds_diff=.301))
    assert not accept("questions", dict(check, max_abs_log_odds_diff=.301))
    assert not accept("stories", {k: v for k, v in check.items() if k != "max_abs_log_odds_diff"})


def test_weighted_spans_and_logits_share_one_forward(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import torch

    saved = []
    monkeypatch.setattr(torch.Tensor, "save", lambda tensor: saved.append(tensor), raising=False)
    embed, block = SimpleNamespace(), SimpleNamespace()

    class Model:
        @contextmanager
        def trace(self, inputs, *, backend):
            ids = inputs["input_ids"]
            assert ids.tolist() == [[1, 2, 4, 8, 9], [0, 1, 3, 7, 9]]
            assert inputs["position_ids"].tolist() == [[0, 1, 2, 3, 4], [0, 0, 1, 2, 3]]
            h = ids[..., None].float()
            embed.output = h
            block.output = (h + 10,)
            self.output = SimpleNamespace(logits=h + torch.arange(6))
            yield self

    model = Model()

    def run_trace(build):
        assert build(None) is model
        return dict(zip(("residual", "logits", "log_z"), saved))

    session = SimpleNamespace(tok=FixtureTokenizer(), model=model, embed=embed,
                              blocks=[block], run_trace=run_trace)
    out = scan.trace_batch(session, scan.STORY, [[1, 2, 4, 8, 9], [1, 3, 7, 9]],
                           [[[1, 2], [3], [3], [4]], [[0], [1, 2], [2], [3]]], [0, 1], [0, 4])
    assert len(saved) == 3
    np.testing.assert_allclose(out["residual"][..., 0], [[[5.5, 8, 9], [15.5, 18, 19]],
                                                        [[3, 7, 9], [13, 17, 19]]])
    np.testing.assert_allclose(out["logits"], [[9, 13], [9, 13]])
    np.testing.assert_allclose(out["log_z"], np.repeat(logsumexp(np.arange(9, 15)), 2))
