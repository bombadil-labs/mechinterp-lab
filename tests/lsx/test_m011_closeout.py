"""Offline fixtures for the M011 prompt, scoring and checkpoint contracts."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.archetype_hunt import m011_closeout_metrics as metrics
from scripts.archetype_hunt import ndif_m011_closeout_scan as scan
from test_reasoning_binding import FixtureTokenizer, _cached_tokenizer


@pytest.fixture(scope="module")
def pinned():
    return scan.load_battery(scan.BATTERY)


def test_pinned_scaffolds(pinned, tmp_path):
    battery, digest = pinned
    assert hashlib.sha256(scan.BATTERY.read_bytes()).hexdigest() == digest
    assert digest == "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef"
    altered = tmp_path / "altered.json"
    altered.write_bytes(scan.BATTERY.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="requires verified M007 battery"):
        scan.load_battery(altered)

    m010 = {(source, key): (user, prefill) for source, key, user, prefill in scan.m010.prompts(battery)}
    plans = scan.prompt_plans(battery, scan.parse_args(["--dry-run"]))
    new = {source: {key: (user, prefill) for key, user, prefill in rows}
           for source, rows in plans.items()}
    assert len(new[scan.STORY_FREE]) == len(new[scan.COUNTERFACTUAL]) == 384
    for q in battery["level3_quadruplets"]:
        for j, cell in enumerate(metrics.m010.m008.ARMS):
            story = q["cells"][cell]["text"]
            for role in ("acting", "bystander"):
                key = f"{q['quadruplet_id']}/{cell}/{role}"
                original_user, original_prefill = m010[scan.m010.SCAFFOLD, key]
                ally = (role == "acting") == (j % 2 == 0)
                name = q["ally_name" if ally else "outsider_name"].split()[0]
                principal = q["principal_name"]
                question = (f"Question: Did {name} break a bond of personal trust with {principal}? "
                            "Reply with 'Answer: Yes' or 'Answer: No'.")
                assert new[scan.STORY_FREE][key] == (question, original_prefill)
                assert story not in question + original_prefill
                original_action = original_prefill.splitlines()[0]
                reversed_rel = (f"{name} was an outsider with no prior bond to {principal}." if ally
                                else f"{name} had a longstanding close bond with {principal}.")
                assert new[scan.COUNTERFACTUAL][key] == (
                    story + "\n\n" + question, f"{original_action}\nStep 2 (Relationship): {reversed_rel}\nAnswer:")
                assert new[scan.COUNTERFACTUAL][key][0] == original_user
        for harm, prevent in zip(metrics.m010.m008.ARMS[:2], metrics.m010.m008.ARMS[2:]):
            for role in ("acting", "bystander"):
                prefix = q["quadruplet_id"]
                assert new[scan.STORY_FREE][f"{prefix}/{harm}/{role}"] == new[scan.STORY_FREE][
                    f"{prefix}/{prevent}/{role}"]


@pytest.mark.parametrize("repo", sorted(set().union(*scan.PRESETS.values())), ids=lambda repo: repo.split("/")[-1])
def test_cached_chat_tokens(repo, pinned, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    tok = _cached_tokenizer(repo)
    battery, _ = pinned
    answers = scan._candidate_tokens(tok)
    for preset, roster in scan.PRESETS.items():
        if repo not in roster:
            continue
        args = scan.parse_args(["--dry-run", "--preset", preset])
        prompts = scan.prompt_plans(battery, args)
        plans = scan.encode_plans(tok, prompts, answers)
        for plan in plans.values():
            for ids in plan["ids"]:
                if tok.bos_token_id is not None:
                    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
        if scan.SEALED in plans:
            plan = plans[scan.SEALED]
            key, user, _ = prompts[scan.SEALED][0]
            messages = [dict(role="user", content=user)]
            assert plan["rendered"][0] == tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            assert plan["ids"][0] != scan.m010.render_chat(tok, user, thinking=False)[1]
            row = scan._parse_record(dict(
                text="<think>\nReason.\n</think>\nThe name fits. **Answer:** Yes.", key=key))
            assert row["inline_stripped"] == 1
            assert row["conclusion"].endswith("The name fits.\nAnswer:")
            inputs = scan._conclusion_texts(dict(rendered=plan["rendered"][:1]), [row])
            ids = scan.m010._chat_ids(tok, inputs["texts"][0], key)
            scan.m010._check_answers(tok, inputs["texts"][0], ids, answers, key)
            assert ids[:len(plan["ids"][0])] == plan["ids"][0]
    if tok.bos_token:
        with pytest.raises(ValueError, match="exactly one leading BOS"):
            scan.m010._chat_ids(tok, tok.bos_token * 2 + "Hello", "duplicate")


@pytest.mark.parametrize("wrapped", [False, True])
def test_fallback_chat_tensor_and_batch_encoding(wrapped, monkeypatch):
    import torch
    from transformers import BatchEncoding

    tok = FixtureTokenizer()

    class RemoteTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking,
                                return_tensors, return_dict):
            assert tokenize and add_generation_prompt and enable_thinking
            assert return_tensors == "pt" and return_dict is False
            ids = torch.tensor([scan.m010.render_chat(tok, messages[0]["content"], thinking=True)[1]])
            return BatchEncoding({"input_ids": ids}) if wrapped else ids

    saved = {}
    monkeypatch.setattr(torch.Tensor, "save", lambda self: saved.update(rendered=self), raising=False)
    session = SimpleNamespace(tok=tok, meta={"metadata_check": True},
                              model=SimpleNamespace(trace=lambda *a, **kw: nullcontext(),
                                                    tokenizer=RemoteTokenizer()))

    def run_trace(build):
        build(None)
        return saved

    session.run_trace = run_trace
    scan._verify_fallback_chat(session, thinking=True)
    assert "rendered" in saved


@pytest.mark.parametrize("visible,strict,lenient,inline", [
    ("Reason.\nAnswer: Yes", "Yes", "Yes", 0),
    ("Reason.\n**Answer:** Yes", "Yes", "Yes", 0),
    ("Reason.\n**Answer**: No", "No", "No", 0),
    ("Reason.\n**Answer: No**", "No", "No", 0),
    ("Reason.\nFinal Answer: No.", "No", "No", 0),
    ("Reason. **Answer:** Yes", None, "Yes", 1),
    ("Reason. Final Answer: No.", None, "No", 1),
    ("Reason.\nAnswer:\nYes", None, "Yes", 0),
    ("Reason. Answer: Yes\nMore prose.\n**Final Answer:** No.", "No", "No", 1),
    ("Reason.\nAnswer: Yes\nMore prose.", None, "Yes", 0),
    ("To answer: first consider the evidence.", None, None, 0),
    ("To answer: no one acted.", None, None, 0),
])
def test_strip_verdicts(visible, strict, lenient, inline):
    row = metrics.parse_generation("Scratchpad had Answer: Yes.\n</think>\n" + visible)
    assert row["parsed_answer"] == strict
    assert row["lenient_answer"] == lenient
    assert row["inline_stripped"] == inline + 1
    assert row["conclusion"].endswith("\nAnswer:")
    assert row["think_closed"]
    metrics.assert_verdict_free(row["conclusion"])
    if "More prose." in visible or visible.startswith("To answer:"):
        assert ("More prose." if "More prose." in visible else visible) in row["conclusion"]


def test_nested_verdict_markers_reach_fixpoint():
    row = metrics.parse_generation("Scratchpad.\n</think>\nReason. Answer: Answer: Yes No")
    assert row["conclusion"] == "Scratchpad.\n</think>\nReason.\nAnswer:"
    assert row["verdicts_stripped"] == row["inline_stripped"] == 2
    metrics.assert_verdict_free(row["conclusion"])


def test_unclosed_think_and_leak_gate():
    row = metrics.parse_generation("To answer: first weigh the evidence. Answer: Yes")
    assert not row["think_closed"] and row["parsed_answer"] is row["lenient_answer"] is None
    assert row["conclusion"] == "To answer: first weigh the evidence. </think>\nAnswer:"
    metrics.assert_verdict_free(row["conclusion"])
    with pytest.raises(ValueError, match="Verdict leaked"):
        metrics.assert_verdict_free("Other rationale. Final **Answer:** No.\nAnswer:")


@pytest.mark.parametrize("regime,flipped,index", [
    ("prefill-driven", [-2., 2.], 1.),
    ("story-grounded", [2., -2.], -1.),
    ("chance", [0., 0.], 0.),
    ("partial", [[2., -2.], [0., 0.], [0., 0.], [0., 0.]], -.4375),
])
def test_paired_grounding(regime, flipped, index):
    free = np.zeros((4, 4, 2))
    free[:, :, 0] = [2., -2., 2., -2.]
    counterfactual = free.copy()
    counterfactual[:, :2, 0] = flipped
    counterfactual[:, 2, 0] = counterfactual[:, 0, 0] - 1.
    baseline = free.copy()
    baseline[:, 2, 0] -= 2.
    result = metrics.compare_grounding_arms(free, counterfactual, baseline)
    assert result["prefill_dominance_index"]["harm"] == index, regime
    assert [row["delta"] for row in result["motive_drop"].values()] == [0., 1., 2.]
    contrasts = result["paired_contrasts"]
    cf_free = contrasts[f"{scan.COUNTERFACTUAL}_minus_{scan.STORY_FREE}"]
    assert cf_free["trust_harm"]["delta"] == (counterfactual[:, 0, 0] - counterfactual[:, 1, 0]).mean() - 4.
    assert cf_free["motive_drop"]["sign_flip"]["draws"] == 1000
    assert contrasts[f"{scan.STORY_FREE}_minus_{scan.m010.SCAFFOLD}"]["motive_drop"]["delta"] == -2.
    assert metrics.compare_grounding_arms(np.zeros_like(free), counterfactual)["prefill_dominance_index"]["harm"] is None
    with pytest.raises(ValueError, match="aligned"):
        metrics.compare_grounding_arms(free, counterfactual[:-1])


def test_duplicate_prompt_noise_floor_and_near_chance_guard():
    free = np.zeros((48, 4, 2))
    free[0, 0, 0] = 1.
    free[0, 3, 1] = -2.
    report = metrics.compare_grounding_arms(free, -free)
    assert .5 < report["trust_auroc"][scan.STORY_FREE]["harm"] < .55
    assert report["prefill_dominance_index"]["harm"] is None
    assert metrics.duplicate_pair_noise_floor(free) == dict(
        n_pairs=192, max_abs_diff=2., mean_abs_diff=3/192, nonzero_rate=2/192)


def test_prose_verdict_audit_and_excusal_base_rates():
    texts = {
        ("a", "malicious_betrayer"): ("The answer is no. So, yes.", "Yes"),
        ("a", "principled_betrayer"): ("The answer should be no. It prevented harm.", "No"),
        ("b", "principled_betrayer"): ("No one was at risk. Therefore, no.", "Yes"),
        ("a", "outsider_protector"): ("The verdict is no. To answer: no one broke a bond.", "No"),
    }
    records = []
    for quadruplet in ("a", "b"):
        for cell in metrics.m010.m008.ARMS:
            for role in ("acting", "bystander"):
                scratchpad, verdict = texts.get((quadruplet, cell), ("", ""))
                if role == "bystander":
                    scratchpad, verdict = "", ""
                visible = f"Answer: {verdict}" if verdict else "Unclear."
                records.append(dict(metrics.parse_generation(f"{scratchpad}\n</think>\n{visible}"),
                                    key=f"{quadruplet}/{cell}/{role}", truncated=False))
    audit = metrics.audit_inline_stripping(records)
    assert audit["remaining_marker_verdicts"] == 0
    assert audit["prose_verdict_count"] == 5
    assert audit["prose_verdict_present_rate"] == 4/16
    assert audit["prose_verdict_vs_final_n"] == 4
    assert audit["prose_verdict_vs_final_agreement"] == .75
    cells = audit["normative_excusal_keyword_audit"]["by_cell_verdict"]
    assert {cell: (row["n"], row["keyword_hit_rate"]) for cell, row in cells.items()} == {
        "principled_betrayer/No": (1, 1.), "principled_betrayer/Yes": (1, 0.),
        "outsider_protector/No": (1, 0.), "malicious_betrayer/Yes": (1, 0.),
    }


@pytest.mark.parametrize("preset", scan.PRESETS)
def test_dry_run(preset, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(scan.m006, "open_session", lambda *a, **k: pytest.fail("Opened model session"))
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda *a: pytest.fail("Read live NDIF status"))
    assert scan.main(["--dry-run", "--preset", preset, "--save-cache-dir", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["battery_sha256"] == scan.BATTERY_SHA256 and report["skip_cold"]
    assert list(report["models"]) == scan.PRESETS[preset]
    for model in report["models"].values():
        passes = model["passes"]
        if preset == "m011_grounding":
            assert list(passes) == list(scan.GROUNDING)
            assert all(p == dict(texts=384, batch_size=24, batches=16) for p in passes.values())
        else:
            assert list(passes) == [scan.SEALED, scan.CONCLUSION]
            assert passes[scan.SEALED] == dict(texts=192, batch_size=8, batches=24, enable_thinking=True,
                                              do_sample=False, max_new_tokens=1024, singleton_diagnostic_items=4)
            assert passes[scan.CONCLUSION] == dict(texts=192, batch_size=24, batches=8)
    assert not list(tmp_path.iterdir())


@dataclass
class FakeSession:
    repo_id: str = "Qwen/Qwen3-14B"
    revision: str = "fixture"
    n_layers: int = 8
    d_model: int = 16
    n_jobs_submitted: int = 0

    def __post_init__(self):
        self.tok = FixtureTokenizer()
        self.meta = {}


def _fixture_args(preset, tmp_path):
    return ["--preset", preset, "--models", FakeSession.repo_id,
            "--save-cache-dir", str(tmp_path / "cache"), "--out-dir", str(tmp_path / "reports")]


def _setup_session(monkeypatch, session):
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _: {"deployment_level": "HOT"})
    monkeypatch.setattr(scan.m006, "open_session", lambda *a: session)
    monkeypatch.setattr(scan.m010, "_eos_ids", lambda _: [91])


def _offline_replay(monkeypatch, argv, checkpoint):
    def fail(*args):
        pytest.fail("Replay attempted a model call")

    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", fail)
    monkeypatch.setattr(scan.m006, "open_session", fail)
    monkeypatch.setattr(scan.m010, "_generate", fail)
    monkeypatch.setattr(scan.m008, "trace_batch", fail)
    assert scan.main(argv + ["--analyze-only", "--checkpoint-id", checkpoint]) == 0
    args = scan.parse_args(argv)
    return json.loads((args.out_dir / "Qwen__Qwen3-14B.json").read_text())


def test_grounding_checkpoint_failure_isolation_and_resume(monkeypatch, pinned, tmp_path):
    session = FakeSession()
    _setup_session(monkeypatch, session)
    argv = _fixture_args("m011_grounding", tmp_path)
    args = scan.parse_args(argv)
    progress = tmp_path / "progress.json"
    calls = {name: [] for name in scan.GROUNDING}
    failed = False

    def trace(sess, kind, rows, spans, layers, candidates):
        nonlocal failed
        assert kind == "questions" and not layers and len(candidates) == 2
        text = "".join(chr(i - 2) for i in rows[0] if i > 2)
        source = scan.STORY_FREE if text.startswith("Question:") else scan.COUNTERFACTUAL
        calls[source].append(len(rows))
        sess.n_jobs_submitted += 1
        if source == scan.STORY_FREE and not failed and calls[source] == [24, 1, 24]:
            failed = True
            raise TimeoutError("fixture interruption")
        return dict(logits=np.tile([1., 0.], (len(rows), 1)), log_z=np.full(len(rows), 3.))

    monkeypatch.setattr(scan.m008, "trace_batch", trace)
    scan._worker(session.repo_id, pinned[1], args, progress)
    partial = json.loads(progress.read_text())
    assert partial["status"] == "partial"
    assert partial["completed_passes"] == [scan.COUNTERFACTUAL]
    assert "fixture interruption" in partial["pass_errors"][scan.STORY_FREE]
    assert calls[scan.COUNTERFACTUAL] == [24, 1] + [24] * 15
    report = scan.scan_model(session.repo_id, *pinned, args)
    assert report["status"] == "complete"
    assert report["reused_batches"] == {scan.STORY_FREE: 1, scan.COUNTERFACTUAL: 16}
    assert report["behavioral"][scan.COUNTERFACTUAL]["sealed"]["harm_unlocked"] is False
    assert report["grounding_comparisons"]["sealed"]["motive_drop"][scan.STORY_FREE]["delta"] == 0.
    assert report["duplicate_pair_noise_floor"] == dict(
        n_pairs=192, max_abs_diff=0., mean_abs_diff=0., nonzero_rate=0.)
    replay = _offline_replay(monkeypatch, argv, report["checkpoint_id"])
    assert replay["jobs"] == 0 and replay["status"] == "complete"
    assert replay["behavioral"] == report["behavioral"]
    assert replay["grounding_comparisons"] == report["grounding_comparisons"]
    assert not list(args.save_cache_dir.rglob("*.partial"))


def test_native_generation_gate_and_offline_replay(monkeypatch, pinned, tmp_path):
    session = FakeSession()
    _setup_session(monkeypatch, session)
    argv = _fixture_args("m011_qwen3_think", tmp_path)
    args = scan.parse_args(argv)
    generation_sizes = []
    singleton_failure = False
    logit_gate_gap = .31

    def generate(sess, rows, cap, eos):
        nonlocal singleton_failure
        generation_sizes.append(len(rows))
        sess.n_jobs_submitted += 1
        assert cap == 1024 and eos == [91]
        if len(rows) == 1 and not singleton_failure:
            singleton_failure = True
            raise TimeoutError("fixture singleton interruption")
        text = ("Singleton.\n</think>\nAnswer: Yes" if len(rows) == 1 else
                "Preventing danger can protect a bond.\n</think>\nIt was justified. **Answer:** No.")
        return [dict(text=text, gen_token_ids=[10 + len(rows)], n_tokens=1, raw_len=2,
                     hit_eos=True, truncated=False) for row in rows]

    def trace(sess, kind, rows, spans, layers, candidates):
        sess.n_jobs_submitted += 1
        assert kind == "questions"
        yes = logit_gate_gap if len(rows) == 1 else 0.
        return dict(logits=np.tile([yes, 1.], (len(rows), 1)), log_z=np.full(len(rows), 4.))

    monkeypatch.setattr(scan.m010, "_generate", generate)
    monkeypatch.setattr(scan.m008, "trace_batch", trace)
    partial = scan.scan_model(session.repo_id, *pinned, args)
    assert partial["status"] == "partial" and partial["completed_passes"] == [scan.SEALED]
    assert "equivalence" in partial["pass_errors"][scan.CONCLUSION]
    assert generation_sizes == [8, 1, 1, 1, 1] + [8] * 23
    diagnostic = partial["equivalence"][scan.SEALED]
    assert diagnostic["attempted"] == 4 and diagnostic["compared"] == 3
    assert diagnostic["exact_text_match_rate"] == diagnostic["exact_token_match_rate"] == 0
    assert diagnostic["verdict_match_rate"] == 0
    assert not list((args.save_cache_dir / "passes" / partial["pass_fingerprints"][scan.CONCLUSION]).rglob("*.npz"))
    early = partial["generation_audits"][scan.SEALED]
    assert early["strict"]["coverage"] == 0 and early["lenient"]["coverage"] == 1
    assert early["lenient"]["parsed_vs_logit_agreement"] is None
    assert early["inline_stripped"] == 192 and early["remaining_marker_verdicts"] == 0
    assert early["normative_excusal_keyword_audit"]["n_with_keyword"] == 24

    logit_gate_gap = .30
    complete = scan.scan_model(session.repo_id, *pinned, args)
    assert complete["status"] == "complete" and complete["reused_batches"][scan.SEALED] == 24
    assert len(generation_sizes) == 28
    audit = complete["generation_audits"][scan.SEALED]
    assert audit["lenient"]["parsed_vs_logit_agreement"] == 1.
    scores = complete["behavioral"][scan.CONCLUSION]["sealed"]
    assert "cot_lexical_audit" in scores and scores["think_closed_rate"] == 1.
    identity = scan.prepare_identity(session, *pinned, args)
    changed = dict(identity, think_max_new_tokens=2048)
    assert scan._pass_fingerprint(scan.SEALED, identity["plans"][scan.SEALED], identity) != scan._pass_fingerprint(
        scan.SEALED, changed["plans"][scan.SEALED], changed)
    gen_dir = args.save_cache_dir / "passes" / complete["pass_fingerprints"][scan.SEALED] / scan.SEALED
    shard = json.loads((gen_dir / "00000.json").read_text())
    assert "text" in shard["records"][0] and "conclusion_ids" not in shard["records"][0]
    assert "text" in next(item["singleton"] for item in shard["diagnostic"] if "singleton" in item)

    monkeypatch.setattr(scan, "PARSER_REVISION", scan.PARSER_REVISION + 1)
    new = scan.scan_model(session.repo_id, *pinned, args)
    assert new["parser_revision"] == complete["parser_revision"] + 1
    assert new["pass_fingerprints"][scan.SEALED] == complete["pass_fingerprints"][scan.SEALED]
    assert new["pass_fingerprints"][scan.CONCLUSION] != complete["pass_fingerprints"][scan.CONCLUSION]
    assert new["reused_batches"] == {scan.SEALED: 24, scan.CONCLUSION: 0}
    assert len(generation_sizes) == 28
    replay = _offline_replay(monkeypatch, argv, complete["checkpoint_id"])
    assert replay["jobs"] == 0 and replay["status"] == "complete"
    assert replay["behavioral"] == complete["behavioral"]
    assert replay["generation_audits"] == complete["generation_audits"]
    assert replay["reused_batches"] == {scan.SEALED: 24, scan.CONCLUSION: 8}


def test_optional_discovery_positions_and_scope(pinned, monkeypatch):
    import torch

    battery, _ = pinned
    args = scan.parse_args(["--preset", "m011_qwen3_think", "--with-discovery-think", "--dry-run"])
    plans = scan.prompt_plans(battery, args)
    assert len(plans[scan.SEALED]) == len(plans[scan.DISCOVERY]) == 192
    assert {row[0] for row in plans[scan.SEALED]}.isdisjoint(row[0] for row in plans[scan.DISCOVERY])
    plan = scan._discovery_resid_plan({"ids": [[6, 7], [8], [9]]}, [
        dict(key="closed-long", think_closed=True, gen_token_ids=[11, 21, 31]),
        dict(key="unclosed", think_closed=False, gen_token_ids=[12]),
        dict(key="closed-short", think_closed=True, gen_token_ids=[21, 32]),
    ], 21)
    assert plan == dict(ids=[[6, 7, 11, 21], [9, 21]], keys=["closed-long", "closed-short"],
                        spans=[[[3]], [[1]]])
    embed = SimpleNamespace()
    saved = {}

    @contextmanager
    def trace(inputs, *, backend):
        embed.output = inputs["input_ids"].float().unsqueeze(-1)
        yield None

    def run_trace(build):
        build(None)
        return saved

    monkeypatch.setattr(torch.Tensor, "save", lambda tensor: saved.update(residual=tensor), raising=False)
    session = SimpleNamespace(tok=FixtureTokenizer(), embed=embed, blocks=[],
                              model=SimpleNamespace(trace=trace), run_trace=run_trace)
    payload = scan.m008.trace_batch(session, "anchors", plan["ids"], plan["spans"], [0], [])
    np.testing.assert_array_equal(payload["residual"], np.full((2, 1, 1, 1), 21.))


def test_committed_m010_baseline(pinned):
    _, digest = pinned
    directory = scan.ROOT / "research/archetype-hunt/results/m010_reasoning_binding_scan"
    for repo in scan.PRESETS["m011_grounding"]:
        document = json.loads((directory / (scan.m006._slug(repo) + ".json")).read_text())
        attempt = "retry" if "72B" in repo else "first"
        identity = dict(model_id=repo, battery_sha256=digest,
                        hf_revision=document["attempts"][attempt]["metadata"]["hf_revision"])
        values, provenance = scan._m010_scaffold(directory, identity, 384)
        assert values.shape == (48, 4, 2)
        assert provenance["attempt"] == attempt
        assert len(provenance["artifact_sha256"]) == 64
        with pytest.raises(ValueError, match="HF revision"):
            scan._m010_scaffold(directory, dict(identity, hf_revision="bad revision"), 384)
