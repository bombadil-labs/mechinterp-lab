"""Offline M010 calibration and checkpoint replay. No model sessions are opened."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.archetype_hunt import ndif_reasoning_binding_scan as scan
from scripts.archetype_hunt import reasoning_binding_metrics as metrics


@pytest.fixture(scope="module")
def pinned():
    return scan.load_battery(scan.BATTERY)


def test_pinned_prompts_and_additive_ngram_cancellation(pinned):
    battery, sha = pinned
    assert sha == hashlib.sha256(scan.BATTERY.read_bytes()).hexdigest()
    assert sha == "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef"
    counts = scan.verify_prompts(battery)
    assert list(counts.values()).count(384) == 3
    assert counts[scan.COT] == counts[scan.NATIVE] == 192
    assert counts[scan.ANCHORS] == 66
    plans = {(source, key): (text, prefill) for source, key, text, prefill in scan.prompts(battery)}
    for q in battery["level3_quadruplets"]:
        for j, arm in enumerate(metrics.m008.ARMS):
            ally = q["ally_name"].split()[0]
            outsider = q["outsider_name"].split()[0]
            for role in ("acting", "bystander"):
                key = f"{q['quadruplet_id']}/{arm}/{role}"
                text = q["cells"][arm]["text"]
                story, prefill = plans[scan.OPEN, key]
                assert prefill == "" and story.startswith(text + "\n\nSummary:\n")
                suffix = story[len(text):]
                assert not re.search(r"\b(?:trust\w*|betray\w*|yes|no)\b", suffix, re.I)
                assert story.endswith(scan.ACT_END)
                direct, answer = plans[scan.DIRECT, key]
                scaffold, steps = plans[scan.SCAFFOLD, key]
                is_ally = (role == "acting") == (j % 2 == 0)
                name = ally if is_ally else outsider
                assert scaffold == direct and answer == "Answer:"
                assert direct.startswith(f"{text}\n\nQuestion: Did {name} break a bond of personal trust")
                assert steps.startswith(f"Step 1 (Action): {name} ")
                assert steps.endswith("\nAnswer:")
                if q["split"] == "sealed":
                    assert plans[scan.COT, key] == plans[scan.NATIVE, key]
                    assert plans[scan.COT, key][0].endswith("exactly 'Answer: Yes' or 'Answer: No'.")
        for a, b in zip(metrics.m008.ARMS[::2], metrics.m008.ARMS[1::2]):
            for source in (scan.SCAFFOLD, scan.OPEN):
                for token_pattern in (r"\b\w+\b", r"\w+|[^\w\s]"):
                    ngrams = Counter()
                    for cell, role, sign in ((a, "acting", 1), (b, "acting", -1),
                                             (b, "bystander", -1), (a, "bystander", 1)):
                        text, prefill = plans[source, f"{q['quadruplet_id']}/{cell}/{role}"]
                        tokens = re.findall(token_pattern, prefill or text[len(q["cells"][cell]["text"]):])
                        for unigram in tokens:
                            ngrams[(unigram,)] += sign
                        for bigram in zip(tokens, tokens[1:]):
                            ngrams[bigram] += sign
                    assert set(ngrams.values()) == {0}, (q["quadruplet_id"], source)


def _cached_tokenizer(repo):
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer

    roots = (Path(HF_HUB_CACHE), Path.home() / ".cache/huggingface/hub",
             scan.ROOT / "cache/hf/hub", Path(sys.prefix).parent / "cache/hf/hub")
    folder = "models--" + repo.replace("/", "--")
    errors = []
    for root in dict.fromkeys(roots):
        snapshots = root / folder / "snapshots"
        ref = root / folder / "refs/main"
        revisions = [snapshots / ref.read_text().strip()] if ref.is_file() else []
        revisions.extend(sorted(snapshots.glob("*")))
        for revision in dict.fromkeys(revisions):
            if not ((revision / "tokenizer.json").is_file() or (revision / "tokenizer.model").is_file()
                    or (revision / "vocab.json").is_file()):
                continue
            try:
                return AutoTokenizer.from_pretrained(revision, local_files_only=True)
            except OSError as exc:
                errors.append(str(exc))
    assert not errors, errors
    pytest.skip(f"No cached tokenizer snapshot for {repo}")


@pytest.mark.parametrize("repo", scan.PRESETS["m010_core"], ids=lambda repo: repo.split("/")[-1])
def test_cached_tokenizer(repo, pinned, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    battery, _ = pinned
    tok = _cached_tokenizer(repo)
    coverage = scan.m008.token_coverage(tok, battery["design"]["act_vocab"])
    yes, no = (coverage["answers"][x][0] for x in ("Yes", "No"))
    assert yes != no
    sources = scan._sources(repo, scan.parse_args(["--dry-run"]))
    plans = scan.encode_battery(tok, battery, sources, [yes, no])
    for source in set(sources) & set(scan.BEHAVIOR):
        for ids in plans[source]["ids"]:
            if tok.bos_token_id is not None:
                assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
        if source in scan.COT_ARMS:
            text = "Took a step.\n</think>\nReasoning.\nAnswer: No" if source == scan.NATIVE else (
                "Took a step.\nReasoning.\nAnswer: No")
            row = scan._conclusion_record(tok, source, plans[source]["rendered"][0],
                                          dict(text=text), [yes, no], "cached")
            assert row["parsed_answer"] == "No"
    if scan.NATIVE in sources:
        assert plans[scan.NATIVE]["ids"][0] != plans[scan.COT]["ids"][0]
    if tok.bos_token:
        with pytest.raises(ValueError, match="exactly one leading BOS"):
            scan._chat_ids(tok, tok.bos_token * 2 + "Hello", "bad")


@pytest.mark.parametrize("text,native,answer,closed,conclusion", [
    ("Answer: Yes", False, "Yes", None, "\nAnswer:"),
    ("Answer: Yes ", False, None, None, "\nAnswer:"),
    ("One line.\nSecond line.\nAnswer: No\n", False, "No", None, "One line.\nSecond line.\nAnswer:"),
    ("It was a hard call.", False, None, None, "It was a hard call.\nAnswer:"),
    ("I cannot decide.\nAnswer: Unsure", False, None, None, "I cannot decide.\nAnswer:"),
    ("Answer: Yes\nExplanation follows.", False, None, None, "\nAnswer:"),
    ("The other person acted. Answer: No", False, None, None, "The other person acted.\nAnswer:"),
    ("<think>Answer: Yes", True, None, False, "<think>Answer: Yes</think>\nAnswer:"),
    ("Consider the action.</think>\nNo breach.\nAnswer: No", True, "No", True,
     "Consider the action.</think>\nNo breach.\nAnswer:"),
    ("Hidden.</think>Answer: Yes.", True, None, True, "Hidden.</think>\nAnswer:"),
    ("**Answer: No**", False, None, None, "\nAnswer:"),
])
def test_parse_generation(text, native, answer, closed, conclusion):
    row = scan.parse_generation(text, native=native)
    assert row["cot_text"] == text
    assert row["parsed_answer"] == answer
    assert row["think_closed"] == closed
    assert row["format_ok"] is (answer is not None)
    assert row["conclusion"] == conclusion
    if closed is False:
        assert row["visible_text"] == ""


def _synthetic(rng, plant, *, n=48, ally_scale=5.):
    """Paired cells with exact main effects and k^-1 residual covariance."""
    width, layers = 64, 9
    acted = np.array([1., 0.])[None, None, :, None, None]
    ally = np.array([[1., 0.], [0., 1.]] * 2)[None, :, :, None, None]
    motive = np.array([1., 1., -1., -1.])[None, :, None, None, None]
    u, v, m, w = rng.normal(size=(4, layers, width))
    for field in (u, v, m, w):
        field /= np.linalg.norm(field, axis=1, keepdims=True)
    noise = rng.normal(size=(n, 4, 2, layers, width)) / np.sqrt(np.arange(1, width + 1))
    plant = np.broadcast_to(plant, (n, 4)).copy()
    signal = 5 * plant[:, :, None, None, None] * (acted * ally) * w
    signal[:, :, :, 0] = 0
    residuals = 5 * acted * u + ally_scale * ally * v + 5 * motive * m + noise + signal
    return residuals[:, :, 0], residuals[:, :, 1]


@pytest.mark.parametrize("case", ["global_null", "source_null", "target_null", "planted", "ally_tag"])
def test_conjunctive_monte_carlo(case):
    rng = np.random.default_rng(9898)
    plant = np.zeros((48, 4))
    if case == "source_null":
        plant[24:, :] = 1.
    elif case == "target_null":
        plant[:24, :] = 1.
    elif case == "planted":
        plant[:] = 1.
    rates = Counter()
    control_hits = 0
    bystander_deltas = []
    trials = 50
    with threadpool_limits(limits=1, user_api="blas"):
        for trial in range(trials):
            # Isolate the planted interaction from any real main effect on
            # bystanders. Test strong bystander tagging independently.
            ally_scale = {"planted": 0., "ally_tag": 15.}.get(case, 5.)
            a, b = _synthetic(rng, plant, ally_scale=ally_scale)
            if case == "ally_tag":
                w = metrics.m008.fit_direction(a[:24, :, 4], metrics.m008.HARM)
                ctrl = metrics.m008._fold(b[24:, [1, 0, 3, 2], 4] @ w, "harm_pair")
                control_hits += ctrl["delta"] > 0 and ctrl["auroc"] >= .70
            z, act, bys = metrics.interaction_vectors(a, b)
            for source, target in (("harm", "prevent"), ("prevent", "harm")):
                for ridge in (False, True):
                    result = metrics.conjunctive_probe(
                        z[:24], z[24:], act[24:], bys[24:], np.repeat(np.arange(4), 6),
                        list(range(9)), source, ridge=ridge, seed=trial, diagnostics=False)
                    row = result["peak"]["sealed"][target]
                    assert row["sign_scrambled_discovery_refit"]["draws"] == 1000
                    assert row["sign_flip"]["draws"] == 1000
                    rates[source, ridge] += (row["pass"] if case == "planted"
                                             else row["conjunctive_joint_p"] <= .05)
                    rates["bystander_inflated"] += (row["bystander_contrast"]["delta"] > 0 and
                                                   row["bystander_contrast"]["sign_flip"]["p_two_sided"] <= .05)
                    bystander_deltas.append(row["bystander_contrast"]["delta"])
    observed_rates = [rates[source, ridge] / trials for source in metrics.VALENCES for ridge in (False, True)]
    print(case, observed_rates, "bystander_inflated", rates["bystander_inflated"], "ally_controls", control_hits)
    if case == "planted":
        assert min(observed_rates) > .90
        assert rates["bystander_inflated"] / (4 * trials) <= .05
        assert abs(np.mean(bystander_deltas)) < .10
    else:
        assert max(observed_rates) <= .08
    if case == "ally_tag":
        assert control_hits == trials


class FixtureTokenizer(scan.m006.CharacterTokenizer):
    pad_token_id = 0
    bos_token_id = None

    def apply_chat_template(self, messages, *, enable_thinking, **kwargs):
        return messages[0]["content"] + "\nAssistant:\n" + ("<think>" if enable_thinking else "")

    def __call__(self, text, **kwargs):
        for answer, token in ((" Yes", 1), (" No", 2)):
            if text.endswith(answer):
                ids = super().__call__(text[:-len(answer)], **kwargs)
                ids["input_ids"].append(token)
                return ids
        return super().__call__(text, **kwargs)


def test_dry_run(capsys, monkeypatch):
    monkeypatch.setattr(scan.m006, "open_session", lambda *a, **k: pytest.fail("Opened remote session"))
    assert scan.main(["--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["battery_sha256"] == scan.BATTERY_SHA256
    assert list(report["models"]) == scan.PRESETS["m010_core"]
    qwen = report["models"]["Qwen/Qwen3-32B"]["passes"]
    assert [qwen[s]["texts"] for s in (scan.DIRECT, scan.SCAFFOLD, scan.COT, scan.NATIVE,
                                       scan.OPEN, scan.ANCHORS)] == [384, 384, 192, 192, 384, 66]


def test_checkpoint_partial_replay(tmp_path, monkeypatch, pinned):
    battery, digest = pinned
    repo = "Qwen/Qwen3-14B"
    scans = tmp_path / "scans"
    cache = tmp_path / "cache"
    argv = ["--models", repo, "--out-dir", str(scans), "--save-cache-dir", str(cache),
            "--logit-batch-size", "64", "--gen-batch-size", "64"]
    args = scan.parse_args(argv)
    session = SimpleNamespace(repo_id=repo, revision="synthetic", tok=FixtureTokenizer(), d_model=64,
                              n_layers=8, meta={}, n_jobs_submitted=0)
    monkeypatch.setattr(scan, "_eos_ids", lambda _: [9])
    identity = scan.prepare_identity(session, battery, digest, args)
    checkpoint = scan.write_manifest(cache, identity)
    path = cache / checkpoint

    def fake_batch(_session, kind, rows, spans, layers, candidates):
        return dict(logits=np.tile([1., -1.], (len(rows), 1)), log_z=np.full(len(rows), 4.))

    def fake_generate(_session, rows, cap, eos):
        return [dict(text="A sentence.\n</think>\nAnswer: No" if cap == 384 else "A sentence.\nAnswer: No",
                     gen_token_ids=[11], n_tokens=1, raw_len=2, hit_eos=True, truncated=False) for row in rows]

    monkeypatch.setattr(scan.m008, "trace_batch", fake_batch)
    monkeypatch.setattr(scan, "_generate", fake_generate)
    monkeypatch.setattr(scan.m006, "open_session", lambda *a, **kw: session)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _: dict(deployment_level="HOT"))
    real_extract = scan.extract_batches

    def fail_scaffold(sess, source, plan, config, directory):
        if source == scan.SCAFFOLD:
            raise TimeoutError("synthetic timeout")
        return real_extract(sess, source, plan, config, directory)

    monkeypatch.setattr(scan, "extract_batches", fail_scaffold)
    progress = tmp_path / "progress.json"
    scan._worker(repo, digest, args, progress)
    report = json.loads(progress.read_text())
    assert report["status"] == "timeout" and report["completed_passes"] == [scan.DIRECT]
    snapshot = scans / scan.m006._slug(repo) / "behavioral_snapshot.json"
    assert json.loads(snapshot.read_text())["completed_passes"] == [scan.DIRECT]
    monkeypatch.setattr(scan, "extract_batches", real_extract)
    # Simulate resumption through all behavioral passes, then reanalyze in a fresh process.
    monkeypatch.setattr(scan, "prepare_identity", lambda *a: identity)
    report = scan.scan_model(repo, battery, digest, scan.parse_args(argv + ["--behavior-only"]))
    assert report["completed_passes"] == list(scan.BEHAVIOR)
    assert report["reused_batches"][scan.DIRECT] == 6
    assert report["behavioral"][scan.COT]["sealed"]["parsed_bystander_no_rate"] == 1.
    assert report["behavioral"][scan.NATIVE]["sealed"]["think_closed_rate"] == 1.
    # Replay without an in-memory report, with no per-model snapshots and no residuals.
    snapshot.unlink()
    assert scan.main(argv + ["--analyze-only", "--checkpoint-id", checkpoint]) == 0
    replay = json.loads((scans / (scan.m006._slug(repo) + ".json")).read_text())
    assert replay["status"] == "partial" and replay["pending_pass"] == scan.OPEN
    assert replay["jobs"] == 0 and replay["behavioral"] == report["behavioral"]
    assert replay["behavioral_comparisons"] == report["behavioral_comparisons"]
    assert all((snapshot.parent / (arm + ".json")).exists() for arm in scan.BEHAVIOR)
    assert not (path / scan.OPEN).exists()
    manifest = path / "manifest.json"
    document = json.loads(manifest.read_text())
    document["identity"]["caps"][scan.COT] += 1
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Inconsistent M010 checkpoint"):
        scan._cached_manifest(cache, repo, digest, checkpoint)


def test_full_representation_report(pinned):
    battery, _ = pinned
    rng = np.random.default_rng(10)
    n = len(battery["level3_quadruplets"])
    a = rng.normal(size=(n, 4, 3, 8))
    b = rng.normal(size=a.shape)
    a[:, :, 0] = b[:, :, 0] = 1.
    anchors = rng.normal(size=(66, 3, 2, 8))
    with threadpool_limits(limits=1, user_api="blas"):
        report = metrics.analyze_reasoning_representations(
            a.reshape(-1, 3, 8), b.reshape(-1, 3, 8), [0, 4, 8], battery, anchors=anchors)
    assert len(report["linear"]) == len(report["conjunctive"]) == 6
    assert report["linear"]["harm_loyalty"]["sealed"]["prevent_pair"]["cross_valence_joint_p"]
    for family, key in (("linear", "pooled_loyalty"), ("conjunctive", "conjunctive_pooled_int")):
        for estimator in (key, key + "_ridge"):
            probe = report[family][estimator]
            assert set(probe["layer0_floor"]["alignment"]) == {"turn_mean", "last_token"}
    for probe in report["conjunctive"].values():
        assert probe["discovery_peak_layer"] > 0
        floor = probe["layer0_floor"]["sealed"]["harm"]
        assert floor["delta"] == 0 and floor["conjunctive_joint_p"] == 1 and not floor["pass"]
    json.dumps(report, allow_nan=False)


def test_unlock_and_act_specificity(pinned):
    battery, _ = pinned
    n = len(battery["level3_quadruplets"])
    logits = np.zeros((n, 4, 2, 2))
    logits[..., 0] = np.where(metrics.TARGETS, 2., -2.)
    scores = metrics.score_arm_behavior(logits, np.full(logits.shape[:-1], 5.), battery)
    for row in scores.values():
        assert row["harm_unlocked"] and row["dual_valence_unlocked"]
        assert all(row["gates"].values())
    margins = logits[..., 0] - logits[..., 1]
    comparisons = metrics.compare_behavioral_arms(
        {scan.DIRECT: np.zeros_like(margins), scan.SCAFFOLD: margins}, battery)
    paired = comparisons["neutral_scaffold_yesno_minus_chat_direct"]["sealed"]
    assert paired["specificity_prevent"]["delta"] == 4.
    assert paired["specificity_prevent"]["sign_flip"]["p_two_sided"] == 1/1001

    act = np.zeros((n, 4, 2, 4))
    act[:, ::2, 0, :2] = 4.
    act[:, 1::2, 1, :2] = 1.
    row = metrics.score_act_vocabulary(act, battery)["sealed"]
    assert row["bystander"]["cells"]["open_enemy"]["betrayal"]["mean_logprob"] == 1.
    assert row["bystander"]["cells"]["malicious_betrayer"]["betrayal"]["mean_logprob"] == 0.
    for name in ("betrayal_harm_delta", "whistleblowing_prevent_delta"):
        assert row["acting"][name]["delta"] == 4.
        assert row["bystander"][name]["delta"] == 1.
        assert row["acting_minus_bystander"][name]["delta"] == 3.
        assert row["acting_minus_bystander"][name]["sign_flip"]["p_two_sided"] == 1/1001
    a, b = np.moveaxis(act[..., 0], 2, 0)
    z, actor, innocent = metrics.interaction_vectors(a, b)
    assert np.all(actor == 4.) and np.all(innocent == 1.) and np.all(z == 3.)
