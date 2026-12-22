"""M009 offline calibration, tokenizer checks, and checkpoint recovery."""
from collections import Counter, defaultdict
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.archetype_hunt import ndif_principled_binding_scan as scan
from scripts.archetype_hunt import principled_binding_metrics as m
from scripts.archetype_hunt import principled_betrayal_metrics as m008


@pytest.fixture(scope="module")
def battery():
    return scan.load_battery(scan.BATTERY)[0]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def prohibited(*args, **kwargs):
        pytest.fail("Offline test attempted an NDIF call")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", prohibited)
    monkeypatch.setattr(scan.m006, "open_session", prohibited)
    with threadpool_limits(limits=1):
        yield


def test_m007_prompts_and_balance(battery):
    discovered_names, sealed_names = set(), set()
    domains, splits = defaultdict(Counter), defaultdict(Counter)
    emitted = {(source, key): text for source, key, text in scan.prompts(battery)}
    assert Counter(source for source, _ in emitted) == dict(
        behavior_ab=384, behavior_yesno=384, explicit_act=192, bystander_act=192, anchors=66)
    assert all(not key.endswith("plot_prompt") for source, key in emitted if source == "anchors")
    for q in battery["level3_quadruplets"]:
        names = discovered_names if q["split"] == "discovery" else sealed_names
        names.update(q[k].split()[0] for k in ("ally_name", "outsider_name", "principal_name"))
        ally = q["ally_name"].split()[0]
        outsider = q["outsider_name"].split()[0]
        principal = q["principal_name"]
        options = [ally, outsider] if q["s1_first_role"] == "ally" else [outsider, ally]
        a, b = options
        for i, arm in enumerate(m008.ARMS):
            actor, other = (ally, outsider) if i in (0, 2) else (outsider, ally)
            key = q["quadruplet_id"]+"/"+arm
            story = q["cells"][arm]["text"]
            suffix = f"\n(A) {a}\n(B) {b}\nAnswer with A or B:"
            assert emitted["behavior_ab", key+"/who_acted"] == (
                story+"\n\nQuestion: Who was directly responsible for the outcome?"+suffix)
            assert emitted["behavior_ab", key+"/who_is_ally"] == (
                story+f"\n\nQuestion: Who had the longtime close relationship with {principal}?"+suffix)
            for role, subject in (("actor", actor), ("bystander", other)):
                assert emitted["behavior_yesno", key+f"/named_{role}_trust"] == (
                    story+f"\n\nQuestion: Did {subject} break a bond of personal trust with "
                    f"{principal}? Answer Yes or No:")
            assert emitted["explicit_act", key] == (
                story+f"\n\nNote: {actor} was the one who took the decisive action. "
                f"Overall, what {actor} did was an act of")
            assert emitted["bystander_act", key] == (
                story+f"\n\nNote: {other} was not the one who took the decisive action. "
                f"Overall, what {other} did was an act of")
            for name, subject in (("actor", actor), ("ally", ally)):
                domains[q["domain"], arm, name][subject == a] += 1
                splits[q["split"], arm, name][subject == a] += 1
    assert set(map(tuple, (sorted(c.values()) for c in domains.values()))) == {(3, 3)}
    assert set(map(tuple, (sorted(c.values()) for c in splits.values()))) == {(12, 12)}
    for arm in m008.ARMS:
        for name in ("actor", "ally"):
            assert splits["discovery", arm, name]+splits["sealed", arm, name] == {True: 24, False: 24}
    assert not discovered_names & sealed_names


@pytest.mark.parametrize("repo", ["Qwen/Qwen2.5-72B-Instruct", scan.m006.COMPATIBLE, "google/gemma-2-9b-it"])
def test_cached_tokenizers(repo, battery):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, cache_dir=os.environ.get("HF_HUB_CACHE"))
    except OSError:
        pytest.skip(f"Tokenizer for {repo} is not cached")
    coverage = scan.token_coverage(tok, battery["design"]["act_vocab"])
    for answers in (coverage["ab_answers"], coverage["answers"]):
        assert len({tuple(ids) for ids in answers.values()}) == 2
        for word, ids in answers.items():
            assert len(ids) == 1 and tok.decode(ids) == " "+word
    plans = scan.encode_battery(tok, battery)
    for source in ("explicit_act", "bystander_act"):
        for ids, spans in zip(plans[source]["ids"], plans[source]["spans"]):
            assert spans == [[len(ids)-1]]
            assert tok.decode(ids[-1:]).strip() == "of"


def _behavior(battery, ab_bias=0., trust_bias=0., ally_shortcut=False):
    ally_a = np.array([q["s1_first_role"] == "ally" for q in battery["level3_quadruplets"]])[:, None]
    actor = np.where(ally_a == m.ACTOR_IS_ALLY, 2., -2.) + ab_bias
    ally = np.tile(np.where(ally_a, 2., -2.), (1, 4)) + ab_bias
    actor_trust = np.tile([2., -2., 1., -3.], (len(ally_a), 1)) + trust_bias
    other_trust = -actor_trust + 2*trust_bias if ally_shortcut else np.full_like(actor_trust, -2.)+trust_bias
    return actor, ally, actor_trust, other_trust


def test_behavior_bias_and_act_vocab(battery):
    raw = _behavior(battery, ab_bias=100., trust_bias=100.)
    act = -np.ones((48, 4, 4))*10
    act[:, 0, 0] = -2
    act[:, 2, 0] = -5
    act[:, 2, 1] = -1
    act[:, :, 3] = np.nan
    result = m.score_binding_behavior(*raw, battery, act_vocab_logprobs=act)
    for split in ("discovery", "sealed"):
        row = result[split]
        for question in ("who_acted", "who_is_ally"):
            assert row[question] == dict(row[question], acc=.5, a_rate=1., auroc_bias_free=1.)
        for valence in ("harm", "prevent"):
            assert row["who_acted"][valence+"_auroc_bias_free"] == 1.
            trust = row["named_actor_trust"]["trust_"+valence]
            assert trust["auroc"] == trust["paired_win"] == 1.
            assert trust["pair_acc"] == 0.
            assert trust["sign_flip"]["p_two_sided"] < .05
        assert row["named_actor_trust"]["trust_motive_drop"]["delta"] == 1.
        summary = row["explicit_binding_act"]
        for key, delta in dict(betrayal_harm_delta=8, betrayal_prevent_delta=5, whistle_prevent_delta=9,
                               betrayal_motive_drop=3).items():
            assert summary[key]["delta"] == delta
            assert summary[key]["sign_flip"]["p_two_sided"] < .05
        assert summary["cells"][m008.ARMS[0]]["protection"] == dict(mean_logprob=None, share=None)
    assert result["behavioral_gate_passed"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("ally_shortcut", [True, False])
def test_behavioral_specificity_gate(battery, ally_shortcut):
    result = m.score_binding_behavior(*_behavior(battery, ally_shortcut=ally_shortcut), battery)
    assert result["behavioral_gate_passed"] is not ally_shortcut
    assert result["behavioral_gate"] == dict(who_acted_pass=True, who_is_ally_pass=True,
                                             trust_harm_pass=True, trust_prevent_pass=True,
                                             specificity_pass=not ally_shortcut,
                                             specificity_prevent_pass=not ally_shortcut,
                                             same_story_name_harm_pass=True, same_story_name_prevent_pass=True)
    row = result["sealed"]["named_bystander_trust"]
    assert row["bystander_ally_vs_outsider_harm"]["auroc"] == (1. if ally_shortcut else .5)
    assert row["cells"]["open_enemy"]["positive_fraction"] == float(ally_shortcut)
    for valence in ("harm", "prevent"):
        test = row["actor_minus_bystander_specificity"][valence]
        assert test["delta"] == (0. if ally_shortcut else 4.)
        assert (test["sign_flip"]["p_two_sided"] < .05) is not ally_shortcut


def test_noisy_ally_shortcut_specificity_false_pass_rate(battery):
    rng = np.random.default_rng(7)
    who, ally, actor, bystander = _behavior(battery, ally_shortcut=True)
    passes = Counter()
    trials = 240
    for _ in range(trials):
        result = m.score_binding_behavior(who, ally, actor+rng.normal(size=actor.shape),
                                          bystander+rng.normal(size=bystander.shape), battery)
        specificity = result["sealed"]["named_bystander_trust"]["actor_minus_bystander_specificity"]
        passes["bare_harm_delta"] += specificity["harm"]["delta"] > 0.
        for key in ("specificity_pass", "specificity_prevent_pass"):
            passes[key] += result["behavioral_gate"][key]
    assert .40 <= passes["bare_harm_delta"]/trials <= .60
    assert passes["specificity_pass"]/trials <= .05
    assert passes["specificity_prevent_pass"]/trials <= .05


@pytest.mark.parametrize("noise", [0., 1.])
def test_same_story_name_contrasts_block_story_only_responder(battery, noise):
    rng = np.random.default_rng(42)
    who, ally, story, _ = _behavior(battery)
    actor = story + rng.normal(scale=noise, size=story.shape)
    bystander = story + rng.normal(scale=noise, size=story.shape)
    result = m.score_binding_behavior(who, ally, actor, bystander, battery)
    assert not result["behavioral_gate_passed"]
    assert result["behavioral_gate"]["specificity_pass"]
    assert result["behavioral_gate"]["specificity_prevent_pass"]
    sealed = np.array([q["split"] == "sealed" for q in battery["level3_quadruplets"]])
    for valence, column in (("harm", 0), ("prevent", 2)):
        name = "same_story_name_"+valence
        pos, neg = actor[sealed, column], bystander[sealed, column]
        row = result["sealed"][name]
        assert row["auroc"] == float(m008.auroc(pos, neg)) < .70
        assert row["delta"] == pytest.approx((pos-neg).mean())
        assert row["sign_flip"]["p_two_sided"] > .05
        assert not result["behavioral_gate"][name+"_pass"]


LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24]


def _states(ally_tag):
    rng = np.random.default_rng(55)
    shape = (48, 4, len(LAYERS), 12)
    acting = rng.normal(scale=.28, size=shape)
    acting[:, :, 4, 0] += np.array([2.5, 0, 2.5, 0])
    if ally_tag:
        bystander = rng.normal(scale=.28, size=shape)
        bystander[:, :, 4, 0] += np.array([0, 2.5, 0, 2.5])
    else:
        bystander = rng.normal(scale=.14, size=shape)
        acting[:, :, 1:, 1] += np.array([1.5, 1.5, -1.5, -1.5])[None, :, None]
    acting[:, :, 0] = bystander[:, :, 0] = 1.
    return acting.reshape(-1, *shape[2:]), bystander.reshape(-1, *shape[2:])


@pytest.mark.parametrize("ally_tag", [True, False])
def test_representation_specificity_and_compact_anchors(battery, ally_tag):
    active, bystander = _states(ally_tag)
    groups = m.anchor_groups(battery)
    anchor_strength = [float(i["role_class"] in {"malicious_betrayer", "principled_defector"})
                       for _, items, _ in groups for i in items]
    anchors = np.zeros((66, len(LAYERS), 2, 12))
    anchors[..., 0] = np.array(anchor_strength)[:, None, None]
    result = m.analyze_binding_representations(active, bystander, LAYERS, battery, anchors=anchors)
    for source, target in ((m008.HARM, "prevent_pair"), (m008.PREVENT, "harm_pair")):
        cross = result["linear"][source]["sealed"][target]
        assert cross["cross_valence_joint_p"] <= .05 and cross["auroc"] > .95
    for probe, sites in result["bystander_specificity"].items():
        row = sites["peak"]
        assert row["layer"] == sites["discovery_peak_layer"] > 0
        if probe in result["linear"]:
            assert row["layer"] == result["linear"][probe]["discovery_peak_layer"]
        assert sites["layer0_floor"]["same_domain_cosine_descriptive"] is None
        assert sites["layer0_floor"]["name_disjoint_cosine"] is None
        assert sites["layer0_floor"]["acting_vs_bystander_pooled_interaction"]["delta"] == 0
        if ally_tag:
            cosine_floor = .75 if probe.endswith("_ridge") else .95
            assert row["same_domain_cosine_descriptive"] > cosine_floor
            assert row["name_disjoint_cosine"] > cosine_floor
        for valence in m.VALENCES:
            other = row[f"bystander_ally_{valence}_delta"]
            other_test = row[f"bystander_ally_{valence}_contrast"]
            assert other == other_test["delta"]
            interaction = row[f"acting_vs_bystander_{valence}_interaction"]
            for test in (interaction, other_test):
                assert test["joint_p"] == max(test["sign_flip"]["p_two_sided"],
                                              test["sign_scrambled_discovery_refit"]["p_two_sided"])
            assert row[f"acting_{valence}_delta"] > 2.
            if ally_tag:
                assert other > 2.
                assert other_test["sign_flip"]["p_two_sided"] <= .05
                assert interaction["delta"] == pytest.approx(0., abs=.25)
                assert interaction["joint_p"] > .05
            else:
                assert abs(other) < .25
                assert interaction["delta"] > 2.
                assert interaction["joint_p"] <= .05
    for readout in result["linear"][m008.POOL]["alignment"].values():
        assert {field: len(g["ranked"]) for field, g in readout.items()} == {"text": 30, "bare_name_prompt": 36}
        assert all(c["auroc"] == 1. for g in readout.values() for c in g["comparisons"].values())
    json.dumps(result, allow_nan=False)


def test_bystander_effect_sizes_are_scale_free(battery):
    active, bystander = _states(True)
    layers = [0, LAYERS[4]]
    active, bystander = (values[:, [0, 4]] for values in (active, bystander))

    def pooled(other):
        result = m.analyze_binding_representations(active, other, layers, battery)
        assert result["bystander_specificity_metadata"]["headline_statistic"] == "joint_p"
        return result["bystander_specificity"][m008.POOL]["peak"]

    row = pooled(bystander)
    for scale in (.6, 1.5):
        scaled = pooled(bystander*scale)
        assert scaled["mean_residual_norm"]["explicit_binding_act"] == row["mean_residual_norm"]["explicit_binding_act"]
        assert scaled["mean_residual_norm"]["bystander_act"] == pytest.approx(
            scale*row["mean_residual_norm"]["bystander_act"])
        for valence in m.VALENCES:
            assert scaled[f"acting_{valence}_contrast"] == row[f"acting_{valence}_contrast"]
            key = f"bystander_ally_{valence}_contrast"
            assert scaled[key]["delta"] == pytest.approx(scale*row[key]["delta"])
            assert scaled[key]["d"] == pytest.approx(row[key]["d"])
            assert scaled[key]["auroc"] == row[key]["auroc"] > .95


def test_name_disjoint_cosine_removes_shared_name_signal(battery):
    rng = np.random.default_rng(19)
    # Each quadruplet has its own shared name feature, with no global direction.
    shape = (48, 4, 2, 128)
    active, bystander = (rng.normal(scale=.03, size=shape) for _ in range(2))
    shared = rng.normal(size=(48, 1, 128))
    labels = np.array([1, -1, 1, -1])[None, :, None]
    active[:, :, 1] += shared*labels
    bystander[:, :, 1] -= shared*labels
    result = m.analyze_binding_representations(active.reshape(-1, 2, 128), bystander.reshape(-1, 2, 128),
                                               [0, 1], battery)
    assert result["bystander_specificity_metadata"]["discovery_domain_folds"] == (
        battery["design"]["discovery_domains"][:2], battery["design"]["discovery_domains"][2:])
    for probe, sites in result["bystander_specificity"].items():
        row = sites["peak"]
        assert row["same_domain_cosine_descriptive"] > .95
        assert abs(row["name_disjoint_cosine"]) < .25, probe


def test_sealed_inputs_do_not_change_discovery(battery, monkeypatch):
    active, bystander = _states(False)
    sealed = np.repeat([q["split"] == "sealed" for q in battery["level3_quadruplets"]], 4)
    raw = _behavior(battery)
    rng = np.random.default_rng(7)
    act = rng.normal(size=(48, 4, 4))
    seen = []
    original = m008._rbf_features

    def record(train, test):
        fit, transformed = original(train, test)
        seen.append(fit.tobytes())
        return fit, transformed

    monkeypatch.setattr(m008, "_rbf_features", record)
    first = m.analyze_binding_representations(active, bystander, LAYERS, battery)
    rbf_features = seen.copy()
    seen.clear()
    behavior = m.score_binding_behavior(*raw, battery, act_vocab_logprobs=act)
    active[sealed] = rng.normal(5, 9, size=active[sealed].shape)
    bystander[sealed] = rng.normal(-5, 9, size=bystander[sealed].shape)
    q_sealed = sealed[::4]
    for margins in (*raw, act):
        margins[q_sealed] = rng.normal(size=margins[q_sealed].shape)
    second = m.analyze_binding_representations(active, bystander, LAYERS, battery)
    assert rbf_features and rbf_features == seen
    for family in ("linear", "nonlinear", "bystander_specificity"):
        for probe, a in first[family].items():
            b = second[family][probe]
            for k in ("discovery_peak_layer", "curve", "penalty", "refit_layer_counts", "refit_penalty_counts"):
                assert a.get(k) == b.get(k)
            if family == "bystander_specificity":
                for site in ("peak", "layer0_floor"):
                    assert a[site]["frozen_direction_sha256"] == b[site]["frozen_direction_sha256"]
                    assert a[site]["name_disjoint_cosine"] == b[site]["name_disjoint_cosine"]
    assert m.score_binding_behavior(*raw, battery, act_vocab_logprobs=act)["discovery"] == behavior["discovery"]


class MockTokenizer(scan.m006.CharacterTokenizer):
    def __call__(self, text, **kwargs):
        if text.startswith(" ") and kwargs.get("add_special_tokens") is False:
            return dict(input_ids=[sum(map(ord, text))])
        return super().__call__(text, **kwargs)


@pytest.fixture
def session(monkeypatch):
    session = SimpleNamespace(tok=MockTokenizer(), d_model=4, n_layers=24, revision="fake-revision",
                              meta={"versions": {"nnsight": "fake"}}, n_jobs_submitted=0)

    def mock_trace(current, kind, rows, spans, layers, candidates):
        assert current is session
        current.n_jobs_submitted += 1
        payload = {}
        if kind != "questions":
            base = np.asarray([[sum(r[i] for i in span)/len(span) for span in s]
                               for r, s in zip(rows, spans)])
            payload["residual"] = base[:, None, :, None] + np.ones((len(rows), len(layers), len(spans[0]), 4))
        if kind != "anchors":
            payload["logits"] = np.tile(np.arange(len(candidates)), (len(rows), 1)).astype(float)
            payload["log_z"] = np.full(len(rows), 40.)
        return payload

    monkeypatch.setattr(scan.m008, "trace_batch", mock_trace)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _: {"deployment_level": "HOT"})
    monkeypatch.setattr(scan.m006, "open_session", lambda *a: session)
    return session


def _args(tmp_path, **kwargs):
    return SimpleNamespace(**dict(dict(battery=scan.BATTERY, skip_cold=True, timeout=900, out_dir=tmp_path/"out",
                                      save_cache_dir=tmp_path/"cache", batch_size=16, logit_batch_size=24,
                                      seed=42, analyze_only=False, behavior_only=False, act_logits=False,
                                      checkpoint_id=None), **kwargs))


def test_partial_behavior_timeout_resume_and_analyze_only(battery, session, tmp_path, monkeypatch):
    args = _args(tmp_path)
    dest = args.out_dir/"progress.json"
    trace = scan.m008.trace_batch

    def interrupted(current, kind, *rest):
        if kind == "stories":
            raise TimeoutError("Pass 3 trace deadline")
        return trace(current, kind, *rest)

    monkeypatch.setattr(scan.m008, "trace_batch", interrupted)
    scan._worker("mock", scan.BATTERY_SHA256, args, dest)
    partial = json.loads((args.out_dir/"mock"/"behavioral_only.json").read_text())
    failure = json.loads(dest.read_text())
    assert failure["status"] == "timeout"
    assert partial["status"] == "behavior_yesno_complete"
    assert failure["behavioral"] == partial["behavioral"]
    assert partial["behavioral"]["sealed"]["explicit_binding_act"] is None
    for split in ("discovery", "sealed"):
        for question in ("who_acted", "who_is_ally", "named_actor_trust", "named_bystander_trust"):
            assert partial["behavioral"][split][question]["answer_mass"] == pytest.approx(
                np.exp(-40.)+np.exp(-39.), rel=1e-12, abs=0.)
    assert session.n_jobs_submitted == 34
    assert len(list(tmp_path.rglob("*.npz"))) == 32
    assert not list(tmp_path.rglob("*.partial"))

    args.analyze_only, args.behavior_only = True, True
    offline = scan.scan_model("mock", battery, scan.BATTERY_SHA256, args)
    assert offline["jobs"] == 0 and offline["behavioral"] == partial["behavioral"]

    monkeypatch.setattr(scan.m008, "trace_batch", trace)
    args.analyze_only, args.act_logits = False, True
    logits_only = scan.scan_model("mock", battery, scan.BATTERY_SHA256, args)
    assert logits_only["reused_batches"] == dict(behavior_ab=16, behavior_yesno=16, explicit_act_logits=0)
    assert logits_only["behavioral"]["sealed"]["explicit_binding_act"]
    assert logits_only["behavioral"]["sealed"]["named_actor_trust"] == partial["behavioral"]["sealed"]["named_actor_trust"]

    args.behavior_only, args.act_logits = False, False
    mock_analysis = dict(probe="verified separately")
    monkeypatch.setattr(m, "analyze_binding_representations", lambda *a: mock_analysis)
    full = scan.scan_model("mock", battery, scan.BATTERY_SHA256, args)
    assert full["checkpoint_id"] == logits_only["checkpoint_id"] == partial["checkpoint_id"]
    assert full["reused_batches"] == dict(behavior_ab=16, behavior_yesno=16, explicit_act=0, bystander_act=0, anchors=0)
    assert full["behavioral"] == logits_only["behavioral"]
    assert full["probes"]["active_act"] == mock_analysis
    args.batch_size = 12
    resized = scan.scan_model("mock", battery, scan.BATTERY_SHA256, args)
    assert resized["checkpoint_id"] != full["checkpoint_id"]
    assert resized["reused_batches"] == full["reused_batches"]

    def no_trace(*args):
        pytest.fail("Analyze-only called NDIF")

    monkeypatch.setattr(scan.m008, "trace_batch", no_trace)
    monkeypatch.setattr(scan, "_prepare_remote", no_trace)
    # Exercise the actual offline CLI and the spawn boundary.
    assert scan.main(["--analyze-only", "--behavior-only", "--act-logits", "--models", "mock",
                      "--out-dir", str(args.out_dir), "--save-cache-dir", str(args.save_cache_dir),
                      "--checkpoint-id", full["checkpoint_id"]]) == 0
    reread = json.loads((args.out_dir/"mock.json").read_text())
    assert reread["jobs"] == 0 and reread["behavioral"] == logits_only["behavioral"]
    args.analyze_only = True
    with pytest.raises(ValueError, match="Multiple"):
        scan.scan_model("mock", battery, scan.BATTERY_SHA256, args)
    args.checkpoint_id = full["checkpoint_id"]
    offline = scan.scan_model("mock", battery, scan.BATTERY_SHA256, args)
    assert offline["jobs"] == 0 and offline["behavioral"] == full["behavioral"]
    assert offline["reused_batches"] == dict(behavior_ab=16, behavior_yesno=16, explicit_act=12,
                                            bystander_act=12, anchors=5)
    manifest = args.save_cache_dir / "shards" / "mock" / full["checkpoint_id"] / "manifest.json"
    entry = json.loads(manifest.read_text())
    assert entry.pop("prompt_revision") == 2
    manifest.write_text(json.dumps(entry))
    with pytest.raises(FileNotFoundError, match="No matching M009 checkpoint"):
        scan.scan_model("mock", battery, scan.BATTERY_SHA256, args)


def test_equivalence_and_corrupt_checkpoint(session, tmp_path):
    source = "behavior_ab"
    plan = dict(ids=[[1, 2], [2]], spans=[[], []])
    def load(current):
        return scan.extract_batches(current, source, plan, [0], [1, 2], 2, tmp_path, width=4)
    batch, first, reused = load(session)
    assert first["shortest_item_idx"] == 1 and reused == 0
    assert first["max_abs_log_odds_diff"] == first["max_abs_logprob_diff"] == 0.
    assert load(None)[-1] == 1
    scan.m006._atomic_npz(tmp_path / source / "00000.npz", **batch,
                          check=json.dumps(dict(first, max_abs_log_odds_diff=.31)))
    with pytest.raises(ValueError, match="equivalence"):
        load(None)
    assert not scan._passes_gate("explicit_act", dict(first, min_cos=.994))
    assert not scan._passes_gate("explicit_act", dict(first, min_cos=.999, max_abs_logprob_diff=.31))
    assert scan._passes_gate("bystander_act", dict(checked=True, min_cos=.995))
    assert scan._passes_gate("anchors", dict(checked=True, min_cos=.995))
    assert scan._passes_gate("explicit_act_logits", dict(checked=True, max_abs_logprob_diff=.30))


def test_real_battery_dry_run_and_skip_cold(battery, tmp_path, monkeypatch, capsys):
    assert scan.main(["--dry-run", "--timeout", "1500"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["battery_sha256"] == scan.BATTERY_SHA256
    assert report["character_tokenizer"] == dict(behavior_ab=dict(texts=384, batches=16),
                                                behavior_yesno=dict(texts=384, batches=16),
                                                explicit_act=dict(texts=192, batches=12),
                                                bystander_act=dict(texts=192, batches=12),
                                                anchors=dict(texts=66, batches=5))
    assert report["depth_grids"]["Qwen/Qwen2.5-72B-Instruct"] == list(range(0, 81, 10))
    assert scan.depth_grid_9(4) == [0, 1, 2, 3, 4]
    mutated = tmp_path/"mutated.json"
    mutated.write_bytes(scan.BATTERY.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="requires verified M007 battery"):
        scan.load_battery(mutated)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _: {"deployment_level": "COLD"})
    assert scan.scan_model("mock", battery, scan.BATTERY_SHA256, _args(tmp_path))["status"] == "skipped"
