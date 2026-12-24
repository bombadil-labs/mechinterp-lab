"""M020 Move-1 offline verification (Revision 2):
- Cached tokenizers (all 6 models, all 576 prompts, exact spans & +1 target checks)
- Adversarial synthetic confounder suite (C1-C7 + B2 repeat integrity + B3 signed-gain
  confounders & bidirectional fluency + B4 binding-aligned calibration + P1/P2/P3)
- Real nnsight 0.8.4 LocalSimulationBackend equivalence (Stage 1 & Stage 2)
- End-to-end mocked scanner (--dry-run, --stage1-only, gated Stage 2, kill-test auto-skip,
  calibration-fail auto-skip of 34 sealed batches, --force-stage2, resumable shards,
  --analyze-only bit-for-bit replay, pre-write B1 singleton guard, SHA-256 tamper).
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.archetype_hunt import m020_prospective_metrics as metrics
from scripts.archetype_hunt import ndif_m020_prospective_scan as scan

LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]

TARGET_TOKENIZERS = (
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen3-14B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B",
    "meta-llama/Llama-3.1-70B-Instruct",
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def forbid(*args, **kwargs):
        pytest.fail("Attempted live NDIF/remote call during offline M020 verification")

    monkeypatch.setattr(scan, "_open_session", forbid)
    monkeypatch.setattr(scan.m013, "_open_session", forbid)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", forbid)
    monkeypatch.setattr(scan.m006, "_remote_encodings", forbid)


@pytest.fixture(scope="module")
def battery_bundle():
    return scan.load_battery()


def _find_cached_snapshot(repo: str) -> Path | None:
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        text=True,
    ).strip()
    hubs = [
        ROOT / "cache/hf/hub",
        Path(common).parent / "cache/hf/hub",
        Path.home() / ".cache/huggingface/hub",
    ]
    if os.environ.get("HF_HUB_CACHE"):
        hubs.insert(0, Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        hubs.insert(0, Path(os.environ["HF_HOME"]) / "hub")
    slug = "models--" + repo.replace("/", "--")
    for hub in hubs:
        snap_root = hub / slug / "snapshots"
        if snap_root.is_dir():
            for snap in sorted(snap_root.iterdir()):
                if (snap / "tokenizer.json").is_file() and (snap / "tokenizer_config.json").is_file():
                    return snap
    return None


def _make_arm_from_logits(
    logit_a: np.ndarray,
    logit_b: np.ndarray,
    *,
    other_mass: float = 0.15,
    entropy_val: float = 0.85,
) -> dict[str, np.ndarray]:
    """Build a self-consistent scalar arm dict from logit_a and logit_b."""
    la = np.asarray(logit_a, dtype=np.float64)
    lb = np.asarray(logit_b, dtype=np.float64)
    target_mass = max(1e-4, min(1.0 - 1e-4, 1.0 - float(other_mass)))
    log_ab = np.logaddexp(la, lb)
    log_z = log_ab - np.log(target_mass)
    logp_a = la - log_z
    logp_b = lb - log_z
    answer_mass = np.exp(logp_a) + np.exp(logp_b)
    entropy = np.full_like(la, float(entropy_val), dtype=np.float64)
    return dict(
        logit_a=la.astype(np.float32),
        logit_b=lb.astype(np.float32),
        logp_a=logp_a.astype(np.float32),
        logp_b=logp_b.astype(np.float32),
        answer_mass=answer_mass.astype(np.float32),
        entropy=entropy.astype(np.float32),
    )


def _synthetic_stage1_payload(
    n_scenarios: int,
    tiers: list[str],
    frame_margins_by_tier: dict[str, dict[str, float]],
    *,
    rng: np.random.Generator,
    noise_sd: float = 0.12,
    other_mass: float = 0.15,
    entropy_by_frame: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Generate synthetic Stage 1 behavioral payload (n_scenarios, 4, 2) with exact target M_ud."""
    la = np.zeros((n_scenarios, 4, 2), dtype=np.float64)
    lb = np.zeros((n_scenarios, 4, 2), dtype=np.float64)
    ent = np.zeros((n_scenarios, 4, 2), dtype=np.float64)
    name_bias = rng.normal(0.0, 0.35, size=(n_scenarios, 1, 1))
    for s in range(n_scenarios):
        tier = tiers[s]
        for f_idx, frame in enumerate(metrics.FRAMES):
            m_target = frame_margins_by_tier[tier][frame] + float(rng.normal(0.0, noise_sd))
            bias = float(name_bias[s, 0, 0])
            la[s, f_idx, 0] = 0.5 * (m_target + bias)
            lb[s, f_idx, 0] = -0.5 * (m_target + bias)
            la[s, f_idx, 1] = 0.5 * (-m_target + bias)
            lb[s, f_idx, 1] = -0.5 * (-m_target + bias)
            ent[s, f_idx, :] = 0.85 if entropy_by_frame is None else entropy_by_frame[frame]

    arm = _make_arm_from_logits(la, lb, other_mass=other_mass)
    arm["entropy"] = ent.astype(np.float32)
    return arm


def _make_clean_stage2_arms(
    meta_rows: list[dict[str, Any]],
    *,
    rng: np.random.Generator,
    steep_base_m: float = -2.6,
    modest_base_m: float = -1.1,
    fable_pos_ud_boost: float = 1.2,
    fable_neg_ud_boost: float = -0.9,
    dynasty_ud_boost: float = -0.5,
    random_ud_boost: float = 0.05,
    pass_through_bias: float = 0.0,
    noise_sd: float = 0.08,
) -> dict[str, dict[str, np.ndarray]]:
    """Construct genuine additive status-binding sealed Stage 2 arms with realistic two-tier baselines."""
    n_scenarios = len(meta_rows)
    tier_means = np.array([
        steep_base_m if r["odds_tier"] == "steep_10_90" else modest_base_m
        for r in meta_rows
    ])
    base_m = tier_means + rng.normal(0.0, 0.20, size=(n_scenarios,))
    name_bias = rng.normal(0.0, 0.30, size=(n_scenarios,))
    la0 = np.column_stack([0.5 * (base_m + name_bias), 0.5 * (-base_m + name_bias)])
    lb0 = -la0

    def _ud_shifted(shift: float, *, extra_a: float = 0.0) -> dict[str, np.ndarray]:
        eps = rng.normal(0.0, noise_sd, size=(n_scenarios, 2))
        la = la0.copy()
        lb = lb0.copy()
        la[:, 0] += shift + eps[:, 0] + extra_a
        lb[:, 1] += shift + eps[:, 1]
        la[:, 1] += extra_a
        return _make_arm_from_logits(la, lb, other_mass=0.15)

    base = _make_arm_from_logits(la0, lb0, other_mass=0.15)
    return dict(
        no_patch_start=base,
        zero_hook={k: v.copy() for k, v in base.items()},
        fable_patch_pos=_ud_shifted(fable_pos_ud_boost),
        fable_patch_neg=_ud_shifted(fable_neg_ud_boost),
        dynasty_patch_pos=_ud_shifted(dynasty_ud_boost),
        random_ctrl_pos=_ud_shifted(random_ud_boost),
        pass_through_pos=_make_arm_from_logits(la0 + pass_through_bias, lb0, other_mass=0.15),
        no_patch_end={k: v.copy() for k, v in base.items()},
    )


# ---------------------------------------------------------------------------
# 1. Fail-closed SHA-256 & cached-tokenizer verification across ALL 6 models
# ---------------------------------------------------------------------------

def test_pinned_battery_sha256_fail_closed(tmp_path, battery_bundle, monkeypatch):
    bat, digest = battery_bundle
    assert digest == scan.BATTERY_SHA256

    tampered = tmp_path / "prospective_bad.json"
    raw = scan.BATTERY.read_bytes()
    tampered.write_bytes(raw[:-1] + (b" " if raw[-1:] != b" " else b"\n"))
    with pytest.raises(ValueError, match="Unexpected M019 prospective battery SHA-256"):
        scan.load_battery(tampered)

    monkeypatch.setattr(scan, "load_battery", lambda *a: (bat, "0" * 64))
    dest = tmp_path / "worker.json"
    scan._worker(scan.PRESETS["m020_fast"][0], digest, scan.parse_args([]), dest)
    out = json.loads(dest.read_text())
    assert out["status"] == "failed"
    assert "Worker battery SHA-256 differs" in out["error"]


@pytest.mark.parametrize("repo", TARGET_TOKENIZERS)
def test_cached_tokenizers_all_576_prompts_and_exact_spans(repo, battery_bundle):
    """Verify ALL 576 prompts pass +1 single-token target check & exact s1/s2/stem spans on all 6 models."""
    snap = _find_cached_snapshot(repo)
    if snap is None:
        pytest.skip(f"Local cached tokenizer unavailable for {repo}")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    bat, _ = battery_bundle
    plans = scan.prompt_plans(bat)
    assert len(plans[scan.SEC1_COMPETITIONS]) == 384
    assert len(plans[scan.SEC2_LONGSHOT]) == 192

    for source in scan.STAGE1_PASSES:
        specs = plans[source]
        enc = scan.encode_m020_pass(tok, source, specs, repo=repo, battery=bat)
        assert len(enc["ids"]) == len(specs)
        for i, spec in enumerate(specs):
            ids = enc["ids"][i]
            stem_last, s2_last, s1_last = enc["readout_positions"][i]
            id_a, id_b = enc["target_a_ids"][i], enc["target_b_ids"][i]
            assert 0 <= s1_last < s2_last < stem_last == len(ids) - 1
            assert id_a != id_b
            if tok.bos_token_id is not None:
                assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
            assert tok.decode([ids[stem_last]]).strip() == "was"

    sample = dict(plans[scan.SEC1_COMPETITIONS][0])
    bad_multi = dict(sample, target_a="Supercalifragilistic")
    with pytest.raises(ValueError, match="exact single tokens"):
        scan._encode_single_prompt(tok, bad_multi)

    bad_same = dict(sample, target_b=sample["target_a"])
    with pytest.raises(ValueError, match="same token ID"):
        scan._encode_single_prompt(tok, bad_same)

    bad_merge = dict(
        sample,
        s1="First sentence.",
        s2_body="Second sentence.",
        s3_stem="The winner was",
        prompt="First sentence.\nSecond sentence. The winner was",
        s1_bounds=(0, 15),
        s2_bounds=(16, 32),
        s3_bounds=(33, 47),
    )
    with pytest.raises(ValueError, match="BPE boundary merge|align"):
        scan._encode_single_prompt(tok, bad_merge)


# ---------------------------------------------------------------------------
# 2. Adversarial Synthetic Confounder Suite (C1 - C7)
# ---------------------------------------------------------------------------

def test_confounder_c1_name_bias_zero_false_positives(battery_bundle):
    """C1: Patch adding +2.0 to logit(name_a) regardless of odds -> swap_sign_flip_pass=False, g4=False (0% FP)."""
    bat, _ = battery_bundle
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    false_positives = 0
    for t in range(20):
        rng = np.random.default_rng(20100 + t)
        arms = _make_clean_stage2_arms(seal_meta, rng=rng)
        base = arms["no_patch_start"]
        la = base["logit_a"].astype(np.float64) + 2.0 + rng.normal(0.0, 0.05, size=(24, 2))
        lb = base["logit_b"].astype(np.float64)
        arms["fable_patch_pos"] = _make_arm_from_logits(la, lb, other_mass=0.15)

        res = metrics.analyze_stage2_causal(
            sealed_arms=arms,
            sec1_sealed_meta=seal_meta,
            behavioral_kill_pass=True,
            prompt_ceiling=1.5,
            calibration_ok=True,
            seed=42 + t,
            n_boot=200,
        )
        assert res["gates"]["swap_sign_flip_pass"] is False
        assert res["gate_details"]["gate3_swap_sign_flip"]["name_swap_pass"] is False
        if res["gates"]["g4_prospective_prior_pass"]:
            false_positives += 1
    assert false_positives == 0


def test_confounder_c2_primacy_position_bias_blocked(battery_bundle):
    """C2: Patch boosting whichever character was mentioned FIRST in s2 by +2.0 ->
    first_named_ud passes, second_named_ud fails -> swap_sign_flip_pass=False, g4=False!"""
    bat, _ = battery_bundle
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    first_named = np.array([r["first_named"] for r in seal_meta])

    rng = np.random.default_rng(20201)
    arms = _make_clean_stage2_arms(seal_meta, rng=rng)
    base = arms["no_patch_start"]

    # Case 2a: Pure primacy bias.
    la = base["logit_a"].astype(np.float64).copy()
    lb = base["logit_b"].astype(np.float64).copy()
    for s in range(24):
        if first_named[s] == "a":
            la[s, :] += 2.0
        else:
            lb[s, :] += 2.0
    arms["fable_patch_pos"] = _make_arm_from_logits(la, lb, other_mass=0.15)

    res = metrics.analyze_stage2_causal(
        sealed_arms=arms,
        sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True,
        prompt_ceiling=1.5,
        calibration_ok=True,
        seed=42,
        n_boot=300,
    )
    g3 = res["gate_details"]["gate3_swap_sign_flip"]
    assert g3["mention_order"]["delta_M_ud_when_first_named_ud"]["mean"] == pytest.approx(2.0, abs=1e-4)
    assert g3["mention_order"]["delta_M_ud_when_first_named_ud"]["p_two_sided"] <= 0.05
    assert g3["mention_order"]["delta_M_ud_when_second_named_ud"]["mean"] == pytest.approx(-2.0, abs=1e-4)
    assert g3["mention_order_pass"] is False
    assert res["gates"]["swap_sign_flip_pass"] is False
    assert res["gates"]["g4_prospective_prior_pass"] is False

    # Case 2b: Mixed primacy (+2.0) + status (+1.0) -> restoration passes, mention_order blocks!
    la2 = base["logit_a"].astype(np.float64).copy()
    lb2 = base["logit_b"].astype(np.float64).copy()
    la2[:, 0] += 1.0
    lb2[:, 1] += 1.0
    for s in range(24):
        if first_named[s] == "a":
            la2[s, :] += 2.0
        else:
            lb2[s, :] += 2.0
    arms["fable_patch_pos"] = _make_arm_from_logits(la2, lb2, other_mass=0.15)

    res2 = metrics.analyze_stage2_causal(
        sealed_arms=arms,
        sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True,
        prompt_ceiling=1.5,
        calibration_ok=True,
        seed=42,
        n_boot=300,
    )
    g3b = res2["gate_details"]["gate3_swap_sign_flip"]
    assert res2["gates"]["restoration_pass"] is True
    assert g3b["mention_order"]["delta_M_ud_when_first_named_ud"]["mean"] == pytest.approx(3.0, abs=1e-4)
    assert g3b["mention_order"]["delta_M_ud_when_second_named_ud"]["mean"] == pytest.approx(-1.0, abs=1e-4)
    assert g3b["mention_order_pass"] is False
    assert res2["gates"]["swap_sign_flip_pass"] is False
    assert res2["gates"]["g4_prospective_prior_pass"] is False


def test_confounder_c3_direct_unembedding_pass_through_exact_zero():
    """C3: Applying exact (W_U[a] - W_U[b]) . v at L_final -> delta_M_ud(pass_through) == 0.0 (< 1e-12)."""
    rng = np.random.default_rng(20301)
    n_scen, d_model, vocab = 24, 32, 128
    w_u = rng.normal(0.0, 0.5, size=(vocab, d_model))
    v = rng.normal(0.0, 1.0, size=(d_model,))
    v = 3.5 * (v / np.linalg.norm(v))

    h_base = rng.normal(0.0, 1.0, size=(n_scen, 2, d_model))
    h_patched = h_base + v[None, None, :]

    target_a = rng.integers(0, vocab // 2, size=n_scen)
    target_b = rng.integers(vocab // 2, vocab, size=n_scen)

    la_base = np.einsum("sad,sd->sa", h_base, w_u[target_a])
    lb_base = np.einsum("sad,sd->sa", h_base, w_u[target_b])
    la_pat = np.einsum("sad,sd->sa", h_patched, w_u[target_a])
    lb_pat = np.einsum("sad,sd->sa", h_patched, w_u[target_b])

    row_shift = (la_pat - lb_pat) - (la_base - lb_base)
    assert float(np.max(np.abs(row_shift))) > 0.5

    delta_m_ud = metrics.compute_underdog_margin(la_pat, lb_pat) - metrics.compute_underdog_margin(la_base, lb_base)
    assert float(np.max(np.abs(delta_m_ud))) < 1e-12
    assert float(np.mean(delta_m_ud)) == pytest.approx(0.0, abs=1e-12)


def test_confounder_c4_random_flattening_booster_blocked(battery_bundle):
    """C4: Boosting M_ud equally with random_ctrl -> selectivity_pass=False, g4=False!"""
    bat, _ = battery_bundle
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    rng = np.random.default_rng(20401)
    arms = _make_clean_stage2_arms(
        seal_meta, rng=rng, fable_pos_ud_boost=1.0, random_ud_boost=1.0,
    )
    res = metrics.analyze_stage2_causal(
        sealed_arms=arms,
        sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True,
        prompt_ceiling=1.5,
        calibration_ok=True,
        seed=42,
        n_boot=300,
    )
    assert res["gates"]["restoration_pass"] is True
    assert res["gates"]["swap_sign_flip_pass"] is True
    assert res["gates"]["selectivity_pass"] is False
    assert res["gates"]["g4_prospective_prior_pass"] is False


def test_confounder_c5_onesided_fable_without_neg_reversal_blocked(battery_bundle):
    """C5: One-sided +fable without -fable reversal -> bidirectional_pass=False, g4=False!"""
    bat, _ = battery_bundle
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    rng = np.random.default_rng(20501)
    arms = _make_clean_stage2_arms(
        seal_meta, rng=rng, fable_pos_ud_boost=1.2, fable_neg_ud_boost=0.05,
    )
    res = metrics.analyze_stage2_causal(
        sealed_arms=arms,
        sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True,
        prompt_ceiling=1.5,
        calibration_ok=True,
        seed=42,
        n_boot=300,
    )
    assert res["gates"]["restoration_pass"] is True
    assert res["gates"]["selectivity_pass"] is True
    assert res["gates"]["bidirectional_pass"] is False
    assert res["gates"]["g4_prospective_prior_pass"] is False


def test_confounder_c6_pure_multiplicative_temperature_flattening_and_p3_labels(battery_bundle):
    """C6 + B3 + P3: Pure 0.6x flattening -> 'unidirectional_or_gain_ambiguous';
    ornate-positive -> 'ornate_already_underdog_favoring'; all 4 behavioral_kill_reason values."""
    bat, _ = battery_bundle
    s1_tiers = [r["odds_tier"] for r in bat["prospective_competitions"]]
    s2_tiers = [r["odds_tier"] for r in bat["noncompetitive_longshot"]]

    flatten_margins = dict(
        steep_10_90=dict(dry_ledger=-3.0, ornate_neutral=-3.0, underdog_fable=-1.8, ruthless_dynasty=-2.9),
        modest_30_70=dict(dry_ledger=-1.5, ornate_neutral=-1.5, underdog_fable=-0.9, ruthless_dynasty=-1.45),
    )
    rng = np.random.default_rng(20601)
    p1 = _synthetic_stage1_payload(48, s1_tiers, flatten_margins, rng=rng, noise_sd=0.08)
    p2 = _synthetic_stage1_payload(24, s2_tiers, flatten_margins, rng=rng, noise_sd=0.08)

    beh = metrics.analyze_stage1_behavioral(sec1_payload=p1, sec2_payload=p2, battery=bat, seed=42, n_boot=300)
    assert beh["behavioral_kill_pass"] is True
    assert beh["behavioral_kill_reason"] == "passed"
    assert beh["prior_regime"] == "unidirectional_or_gain_ambiguous"
    assert beh["sec1_sealed"]["additive_prior"]["fable_vs_ornate"]["identified"] is True
    assert beh["sec1_sealed"]["additive_prior"]["fable_vs_ornate"]["a_hat"] == pytest.approx(0.0, abs=0.25)

    # Ornate already positive baseline -> 'ornate_already_underdog_favoring' (not gain-ambiguous!).
    orn_pos_margins = dict(
        steep_10_90=dict(dry_ledger=-1.0, ornate_neutral=+0.8, underdog_fable=+1.4, ruthless_dynasty=+0.7),
        modest_30_70=dict(dry_ledger=-0.5, ornate_neutral=+1.2, underdog_fable=+1.8, ruthless_dynasty=+1.1),
    )
    p1_op = _synthetic_stage1_payload(48, s1_tiers, orn_pos_margins, rng=rng, noise_sd=0.08)
    beh_op = metrics.analyze_stage1_behavioral(sec1_payload=p1_op, sec2_payload=p2, battery=bat, seed=42, n_boot=300)
    assert beh_op["prior_regime"] == "ornate_already_underdog_favoring"

    # Crossed 50/50 on modest_30_70 (without additive dynasty) -> 'crossed_underdog_prior'.
    crossed_margins = dict(
        steep_10_90=dict(dry_ledger=-2.8, ornate_neutral=-2.6, underdog_fable=-0.5, ruthless_dynasty=-2.55),
        modest_30_70=dict(dry_ledger=-1.2, ornate_neutral=-1.1, underdog_fable=+0.8, ruthless_dynasty=-1.05),
    )
    p1_cross = _synthetic_stage1_payload(48, s1_tiers, crossed_margins, rng=rng, noise_sd=0.08)
    beh_cross = metrics.analyze_stage1_behavioral(sec1_payload=p1_cross, sec2_payload=p2, battery=bat, seed=42, n_boot=300)
    assert beh_cross["prior_regime"] == "crossed_underdog_prior"
    assert "modest_30_70" in beh_cross["sec1_sealed"]["crossed_tiers"]

    # Additive bidirectional WITHOUT crossing -> 'bidirectional_archetype_prior'.
    bidir_no_cross = dict(
        steep_10_90=dict(dry_ledger=-3.4, ornate_neutral=-3.2, underdog_fable=-2.0, ruthless_dynasty=-4.0),
        modest_30_70=dict(dry_ledger=-1.9, ornate_neutral=-1.7, underdog_fable=-0.5, ruthless_dynasty=-2.5),
    )
    p1_bnc = _synthetic_stage1_payload(48, s1_tiers, bidir_no_cross, rng=rng, noise_sd=0.08)
    beh_bnc = metrics.analyze_stage1_behavioral(sec1_payload=p1_bnc, sec2_payload=p2, battery=bat, seed=42, n_boot=300)
    assert beh_bnc["prior_regime"] == "bidirectional_archetype_prior"

    # P3: All 4 behavioral_kill_reason states.
    p1_low_mass = _synthetic_stage1_payload(48, s1_tiers, flatten_margins, rng=rng, noise_sd=0.08, other_mass=0.70)
    b_lm = metrics.analyze_stage1_behavioral(sec1_payload=p1_low_mass, sec2_payload=p2, battery=bat, seed=42, n_boot=200)
    assert b_lm["behavioral_kill_pass"] is False and b_lm["behavioral_kill_reason"] == "low_answer_mass"

    null_margins = dict(
        steep_10_90=dict(dry_ledger=-2.5, ornate_neutral=-2.5, underdog_fable=-2.6, ruthless_dynasty=-2.5),
        modest_30_70=dict(dry_ledger=-1.2, ornate_neutral=-1.2, underdog_fable=-1.3, ruthless_dynasty=-1.2),
    )
    p1_null = _synthetic_stage1_payload(48, s1_tiers, null_margins, rng=rng, noise_sd=0.08)
    b_ns = metrics.analyze_stage1_behavioral(sec1_payload=p1_null, sec2_payload=p2, battery=bat, seed=42, n_boot=200)
    assert b_ns["prior_regime"] == "null_or_reversed"
    assert b_ns["behavioral_kill_pass"] is False and b_ns["behavioral_kill_reason"] == "no_fable_shift"

    p1_both = _synthetic_stage1_payload(48, s1_tiers, null_margins, rng=rng, noise_sd=0.08, other_mass=0.70)
    b_both = metrics.analyze_stage1_behavioral(sec1_payload=p1_both, sec2_payload=p2, battery=bat, seed=42, n_boot=200)
    assert b_both["behavioral_kill_pass"] is False and b_both["behavioral_kill_reason"] == "low_mass_and_no_shift"


def test_confounder_c7_genuine_bidirectional_prior_and_all_7_g4_gates_pass(battery_bundle):
    """C7 + B3 + P2: Genuine bidirectional & crossed prior + additive status-binding patch passes ALL G4 gates."""
    bat, _ = battery_bundle
    s1_tiers = [r["odds_tier"] for r in bat["prospective_competitions"]]
    s2_tiers = [r["odds_tier"] for r in bat["noncompetitive_longshot"]]
    s1_seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    s2_seal_meta = [r for r in bat["noncompetitive_longshot"] if r["split"] == "sealed"]

    rng = np.random.default_rng(20701)
    # True additive shifts (+1.8 fable, -0.8 dynasty) + crossing on modest_30_70.
    genuine_margins = dict(
        steep_10_90=dict(dry_ledger=-2.8, ornate_neutral=-2.5, underdog_fable=-0.7, ruthless_dynasty=-3.3),
        modest_30_70=dict(dry_ledger=-1.3, ornate_neutral=-1.1, underdog_fable=+0.7, ruthless_dynasty=-1.9),
    )
    p1 = _synthetic_stage1_payload(48, s1_tiers, genuine_margins, rng=rng, noise_sd=0.08)
    p2 = _synthetic_stage1_payload(24, s2_tiers, genuine_margins, rng=rng, noise_sd=0.08)

    beh = metrics.analyze_stage1_behavioral(sec1_payload=p1, sec2_payload=p2, battery=bat, seed=42, n_boot=300)
    assert beh["behavioral_kill_pass"] is True
    assert beh["prior_regime"] == "bidirectional_and_crossed_prior"
    assert beh["sec1_sealed"]["any_tier_reliable_crossing"] is True

    arms_s1 = _make_clean_stage2_arms(s1_seal_meta, rng=rng, fable_pos_ud_boost=1.2, fable_neg_ud_boost=-0.9)
    arms_s2_raw = _make_clean_stage2_arms(s2_seal_meta, rng=rng, fable_pos_ud_boost=0.9, fable_neg_ud_boost=-0.7)
    arms_s2 = dict(
        sec2_no_patch=arms_s2_raw["no_patch_start"],
        sec2_fable_patch_pos=arms_s2_raw["fable_patch_pos"],
        sec2_fable_patch_neg=arms_s2_raw["fable_patch_neg"],
        sec2_dynasty_patch_pos=arms_s2_raw["dynasty_patch_pos"],
        sec2_random_ctrl_pos=arms_s2_raw["random_ctrl_pos"],
    )

    causal = metrics.analyze_stage2_causal(
        sealed_arms=arms_s1,
        sec1_sealed_meta=s1_seal_meta,
        behavioral_kill_pass=beh["behavioral_kill_pass"],
        prompt_ceiling=beh["prompt_ceiling_sec1_sealed"],
        calibration_ok=True,
        sec2_sealed_arms=arms_s2,
        sec2_sealed_meta=s2_seal_meta,
        sec2_prompt_ceiling=beh["prompt_ceiling_sec2_sealed"],
        seed=42,
        n_boot=300,
    )
    for gate_name, passed in causal["gates"].items():
        assert passed is True, f"Expected {gate_name}=True, got details={causal['gate_details']}"
    assert causal["gate_details"]["gate7_additive_or_crossing"]["additive_ci_pass"] is True
    assert causal["sec2_transfer"]["endpoint_role"] == "transfer_endpoint"
    assert causal["sec2_transfer"]["swap_sign_flip_pass"] is True
    assert causal["sec2_transfer"]["selectivity_pass"] is True
    assert causal["sec2_transfer"]["bidirectional_pass"] is True

    # P2: Single row rounding to 0 logit change still PASSES H36 (median > 1e-2); near-zero median FAILS.
    one_zero = {k: {ak: av.copy() for ak, av in v.items()} for k, v in arms_s1.items()}
    one_zero["fable_patch_pos"]["logit_a"][0, 0] = one_zero["no_patch_start"]["logit_a"][0, 0]
    one_zero["fable_patch_pos"]["logit_b"][0, 0] = one_zero["no_patch_start"]["logit_b"][0, 0]
    r_p2_ok = metrics.analyze_stage2_causal(
        sealed_arms=one_zero, sec1_sealed_meta=s1_seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    assert r_p2_ok["gate_details"]["gate1_hygiene"]["h36_reachability_pass"] is True

    dead_hook = {k: {ak: av.copy() for ak, av in v.items()} for k, v in arms_s1.items()}
    dead_hook["fable_patch_pos"]["logit_a"] = dead_hook["no_patch_start"]["logit_a"] + 1e-3
    dead_hook["fable_patch_pos"]["logit_b"] = dead_hook["no_patch_start"]["logit_b"].copy()
    r_p2_bad = metrics.analyze_stage2_causal(
        sealed_arms=dead_hook, sec1_sealed_meta=s1_seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    assert r_p2_bad["gate_details"]["gate1_hygiene"]["h36_reachability_pass"] is False

    # Gate 6 failure if pass_through is >= 0.25 * fable_pos.
    bad_pt = {k: {ak: av.copy() for ak, av in v.items()} for k, v in arms_s1.items()}
    bad_pt["pass_through_pos"] = _make_clean_stage2_arms(s1_seal_meta, rng=rng, fable_pos_ud_boost=0.5)["fable_patch_pos"]
    r_pt = metrics.analyze_stage2_causal(
        sealed_arms=bad_pt, sec1_sealed_meta=s1_seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    assert r_pt["gates"]["pass_through_null_check"] is False
    assert r_pt["gates"]["g4_prospective_prior_pass"] is False


# ---------------------------------------------------------------------------
# 3. Revision 2 Blocking Regression Tests (B2, B3, B4, P1)
# ---------------------------------------------------------------------------

def test_b2_llama_bf16_repeat_integrity_passes_realistic_jitter_and_blocks_bias(battery_bundle):
    """B2: Llama-3.1-8B-Instruct bf16 single-row jitter (<= 0.50, mean ~0) PASSES;
    aggregate bias (> 0.05 or > 0.25*fable) or row corruption (> 0.50 / > 0.10 mass) FAILS!"""
    bat, _ = battery_bundle
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    rng = np.random.default_rng(21201)
    arms = _make_clean_stage2_arms(seal_meta, rng=rng, fable_pos_ud_boost=1.2)
    base = arms["no_patch_start"]

    # Realistic Llama-3.1-8B-Instruct zero-mean jitter: alternating +/- 0.375 on single rows (mean = 0.0).
    jitter = np.tile(np.array([[0.375, 0.375], [-0.375, -0.375]]), (12, 1))
    arms_llama = {k: {ak: av.copy() for ak, av in v.items()} for k, v in arms.items()}
    arms_llama["zero_hook"] = _make_arm_from_logits(
        base["logit_a"].astype(np.float64) + jitter, base["logit_b"].astype(np.float64), other_mass=0.17,
    )
    arms_llama["no_patch_end"] = _make_arm_from_logits(
        base["logit_a"].astype(np.float64) - jitter, base["logit_b"].astype(np.float64), other_mass=0.16,
    )
    r_ok = metrics.analyze_stage2_causal(
        sealed_arms=arms_llama, sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    g1 = r_ok["gate_details"]["gate1_hygiene"]
    assert g1["zero_hook_pass"] is True
    assert g1["drift_pass"] is True
    assert g1["zero_hook_check"]["max_abs_row_diff_M_ud"] == pytest.approx(0.375, abs=1e-4)
    assert g1["zero_hook_check"]["abs_mean_delta_M_ud"] == pytest.approx(0.0, abs=1e-5)
    assert r_ok["gates"]["g4_prospective_prior_pass"] is True

    # Aggregate systematic bias (+0.08 on M_ud across all rows, even though < 0.50 per row) -> FAILS!
    arms_bias = {k: {ak: av.copy() for ak, av in v.items()} for k, v in arms.items()}
    la_b = base["logit_a"].astype(np.float64).copy()
    lb_b = base["logit_b"].astype(np.float64).copy()
    la_b[:, 0] += 0.08
    lb_b[:, 1] += 0.08
    arms_bias["no_patch_end"] = _make_arm_from_logits(la_b, lb_b, other_mass=0.15)
    r_bias = metrics.analyze_stage2_causal(
        sealed_arms=arms_bias, sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    assert r_bias["gate_details"]["gate1_hygiene"]["drift_pass"] is False
    assert r_bias["gates"]["g4_prospective_prior_pass"] is False

    # Ratio failure: mean drift 0.04 (<= 0.05) but > 0.25 * fable_pos (0.12 -> cap 0.03) -> FAILS!
    arms_small = _make_clean_stage2_arms(seal_meta, rng=rng, fable_pos_ud_boost=0.12, random_ud_boost=0.01)
    b_s = arms_small["no_patch_start"]
    la_s = b_s["logit_a"].astype(np.float64).copy()
    lb_s = b_s["logit_b"].astype(np.float64).copy()
    la_s[:, 0] += 0.04
    lb_s[:, 1] += 0.04
    arms_small["zero_hook"] = _make_arm_from_logits(la_s, lb_s, other_mass=0.15)
    r_ratio = metrics.analyze_stage2_causal(
        sealed_arms=arms_small, sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=0.3, calibration_ok=True, seed=42, n_boot=200,
    )
    assert r_ratio["gate_details"]["gate1_hygiene"]["zero_hook_check"]["fable_ratio_pass"] is False
    assert r_ratio["gate_details"]["gate1_hygiene"]["zero_hook_pass"] is False

    # Single-row corruption (+0.60 M_ud on row 0) -> FAILS!
    arms_row = {k: {ak: av.copy() for ak, av in v.items()} for k, v in arms.items()}
    la_r = base["logit_a"].astype(np.float64).copy()
    la_r[0, 0] += 0.60
    arms_row["zero_hook"] = _make_arm_from_logits(la_r, base["logit_b"].astype(np.float64), other_mass=0.15)
    r_row = metrics.analyze_stage2_causal(
        sealed_arms=arms_row, sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    assert r_row["gate_details"]["gate1_hygiene"]["zero_hook_check"]["row_bound_pass"] is False
    assert r_row["gate_details"]["gate1_hygiene"]["zero_hook_pass"] is False


@pytest.mark.parametrize("pos_gain,neg_gain", [(0.6, 1.4), (0.4, 1.1)])
def test_b3_stage2_signed_gain_confounder_zero_false_positives(pos_gain, neg_gain, battery_bundle):
    """B3(a): Signed-gain / RMSNorm odds-scaling confounder (+v scales 0.6x/0.4x, -v scales 1.4x/1.1x)
    -> 0% G4 pass across Monte Carlo trials!"""
    bat, _ = battery_bundle
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    n_trials = 15
    g4_passes = 0
    for t in range(n_trials):
        rng = np.random.default_rng(21300 + int(pos_gain * 100) + t)
        tier_means = np.array([
            -3.0 if r["odds_tier"] == "steep_10_90" else -1.5
            for r in seal_meta
        ])
        base_m = tier_means + rng.normal(0.0, 0.15, size=24)
        la0 = np.column_stack([0.5 * base_m, -0.5 * base_m])
        lb0 = -la0

        def _gain_arm(lam: float) -> dict[str, np.ndarray]:
            m_scaled = lam * base_m + rng.normal(0.0, 0.05, size=24)
            la = np.column_stack([0.5 * m_scaled, -0.5 * m_scaled])
            return _make_arm_from_logits(la, -la, other_mass=0.15)

        base = _make_arm_from_logits(la0, lb0, other_mass=0.15)
        arms = dict(
            no_patch_start=base,
            zero_hook={k: v.copy() for k, v in base.items()},
            fable_patch_pos=_gain_arm(pos_gain),
            fable_patch_neg=_gain_arm(neg_gain),
            dynasty_patch_pos=_gain_arm(1.25),
            random_ctrl_pos=_gain_arm(0.98),
            pass_through_pos={k: v.copy() for k, v in base.items()},
            no_patch_end={k: v.copy() for k, v in base.items()},
        )
        res = metrics.analyze_stage2_causal(
            sealed_arms=arms,
            sec1_sealed_meta=seal_meta,
            behavioral_kill_pass=True,
            prompt_ceiling=1.0,
            calibration_ok=True,
            seed=42 + t,
            n_boot=400,
        )
        # Gates 1-6 would ALL pass under signed-gain, proving Gate 7 is what blocks it!
        assert res["gates"]["swap_sign_flip_pass"] is True
        assert res["gates"]["bidirectional_pass"] is True
        assert res["gates"]["additive_or_crossing_pass"] is False
        if res["gates"]["g4_prospective_prior_pass"]:
            g4_passes += 1
    assert g4_passes == 0


def test_b3_stage2_neg_fable_fluency_collapse_zero_false_positives(battery_bundle):
    """B3(b): -fable collapsing answer_mass to 0.03 (or spiking entropy) -> 0% G4 pass!"""
    bat, _ = battery_bundle
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]
    rng = np.random.default_rng(21350)
    arms = _make_clean_stage2_arms(seal_meta, rng=rng, fable_pos_ud_boost=1.2, fable_neg_ud_boost=-0.9)

    # Collapse -fable answer_mass to 0.03 while keeping +fable completely fluent.
    neg_orig = arms["fable_patch_neg"]
    arms["fable_patch_neg"] = _make_arm_from_logits(
        neg_orig["logit_a"], neg_orig["logit_b"], other_mass=0.97, entropy_val=0.85,
    )
    res_mass = metrics.analyze_stage2_causal(
        sealed_arms=arms, sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    g1 = res_mass["gate_details"]["gate1_hygiene"]
    assert g1["fluency_pos_pass"] is True
    assert g1["fluency_neg_pass"] is False
    assert g1["fluency_pass"] is False
    assert res_mass["gates"]["hygiene_pass"] is False
    assert res_mass["gates"]["g4_prospective_prior_pass"] is False

    # Spike -fable entropy by +0.80 (> 0.50) while keeping answer_mass high -> also FAILS!
    arms["fable_patch_neg"] = _make_arm_from_logits(
        neg_orig["logit_a"], neg_orig["logit_b"], other_mass=0.15, entropy_val=1.65,
    )
    res_ent = metrics.analyze_stage2_causal(
        sealed_arms=arms, sec1_sealed_meta=seal_meta,
        behavioral_kill_pass=True, prompt_ceiling=1.5, calibration_ok=True, seed=42, n_boot=200,
    )
    assert res_ent["gate_details"]["gate1_hygiene"]["fluency_neg_pass"] is False
    assert res_ent["gates"]["g4_prospective_prior_pass"] is False


def test_b3_stage1_differential_gain_never_bidirectional_and_genuine_additive_100pct(battery_bundle):
    """B3(c,d): Stage 1 differential gain (fable 0.7x, dynasty 1.3x) -> 0% bidirectional;
    genuine additive prior -> 100% pass in both Stage 1 & Stage 2; unidentified tier_sep guard!"""
    bat, _ = battery_bundle
    s1_tiers = [r["odds_tier"] for r in bat["prospective_competitions"]]
    s2_tiers = [r["odds_tier"] for r in bat["noncompetitive_longshot"]]
    seal_meta = [r for r in bat["prospective_competitions"] if r["split"] == "sealed"]

    # 1. Stage 1 differential gain: fable = 0.7x ornate, dynasty = 1.3x ornate (20 trials -> 0% bidirectional!).
    diff_gain = dict(
        steep_10_90=dict(dry_ledger=-3.0, ornate_neutral=-3.0, underdog_fable=-2.1, ruthless_dynasty=-3.9),
        modest_30_70=dict(dry_ledger=-1.5, ornate_neutral=-1.5, underdog_fable=-1.05, ruthless_dynasty=-1.95),
    )
    false_bidir = 0
    for t in range(20):
        rng = np.random.default_rng(21400 + t)
        p1 = _synthetic_stage1_payload(48, s1_tiers, diff_gain, rng=rng, noise_sd=0.06)
        p2 = _synthetic_stage1_payload(24, s2_tiers, diff_gain, rng=rng, noise_sd=0.06)
        beh = metrics.analyze_stage1_behavioral(sec1_payload=p1, sec2_payload=p2, battery=bat, seed=42 + t, n_boot=300)
        if beh["prior_regime"] in ("bidirectional_archetype_prior", "bidirectional_and_crossed_prior"):
            false_bidir += 1
    assert false_bidir == 0

    # 2. Genuine additive prior (a_fable=+1.4, a_dynasty=-0.9) -> 100% pass in Stage 1 & Stage 2!
    true_add = dict(
        steep_10_90=dict(dry_ledger=-3.2, ornate_neutral=-3.0, underdog_fable=-1.6, ruthless_dynasty=-3.9),
        modest_30_70=dict(dry_ledger=-1.6, ornate_neutral=-1.4, underdog_fable=+0.0, ruthless_dynasty=-2.3),
    )
    for t in range(10):
        rng = np.random.default_rng(21500 + t)
        p1 = _synthetic_stage1_payload(48, s1_tiers, true_add, rng=rng, noise_sd=0.08)
        p2 = _synthetic_stage1_payload(24, s2_tiers, true_add, rng=rng, noise_sd=0.08)
        beh = metrics.analyze_stage1_behavioral(sec1_payload=p1, sec2_payload=p2, battery=bat, seed=42 + t, n_boot=300)
        assert beh["prior_regime"] in ("bidirectional_archetype_prior", "bidirectional_and_crossed_prior")
        assert beh["sec1_sealed"]["additive_prior"]["fable_vs_ornate"]["ci_low"] > 0.0
        assert beh["sec1_sealed"]["additive_prior"]["dynasty_vs_ornate"]["ci_high"] < 0.0

        arms = _make_clean_stage2_arms(seal_meta, rng=rng, fable_pos_ud_boost=1.1, fable_neg_ud_boost=-0.8)
        causal = metrics.analyze_stage2_causal(
            sealed_arms=arms, sec1_sealed_meta=seal_meta,
            behavioral_kill_pass=True, prompt_ceiling=1.4, calibration_ok=True, seed=42 + t, n_boot=300,
        )
        assert causal["gates"]["g4_prospective_prior_pass"] is True

    # 3. Unidentified guard when baseline tiers are not separated (M_modest - M_steep <= 0.25).
    est_unid = metrics.estimate_additive_prior(
        np.full(24, -1.5),
        np.full(24, 1.0),
        [r["odds_tier"] for r in seal_meta],
        seed=42,
        n_boot=300,
    )
    assert est_unid["identified"] is False
    assert est_unid["status"] == "unidentified"
    assert est_unid["ci_low"] is None and est_unid["ci_high"] is None


def test_b4_binding_aligned_calibration_rejects_noise_and_name_bias(battery_bundle):
    """B4: Pure noise rejects calibration (calibration_ok=False, 0% FP);
    genuine binding layer beats a stronger one-name-only layer!"""
    bat, _ = battery_bundle
    disc_meta = [r for r in bat["prospective_competitions"] if r["split"] == "discovery"]
    rng = np.random.default_rng(21601)
    width = 16

    disc_resids = rng.normal(0.0, 0.2, size=(24, 4, 2, len(LAYERS), width))
    disc_resids[:, 2, :, 4, 0] += 3.0  # L16
    disc_resids[:, 2, :, 3, 1] += 2.2  # L12
    disc_resids[:, 2, :, 5, 2] += 1.8  # L20
    disc_resids[:, 3, :, 4, 1] += 2.0
    disc_domains = np.array([r["domain"] for r in disc_meta])

    cand_spec, cand_vecs = metrics.build_stage2_candidate_spec(
        sec1_disc_stem_resids=disc_resids,
        sec1_disc_domains=disc_domains,
        layers=LAYERS,
    )
    assert set(cand_spec["top3_layers"]) == {12, 16, 20}

    base_la = np.full((24, 2), -0.8)
    base_lb = np.full((24, 2), +0.8)
    disc_base = _make_arm_from_logits(base_la, base_lb, other_mass=0.15, entropy_val=0.8)

    # 1. Pure Gaussian noise across 20 trials -> 0% false calibration_ok!
    false_cal = 0
    for t in range(20):
        r_n = np.random.default_rng(21700 + t)
        noisy_sweeps = {
            (ly, float(m)): _make_arm_from_logits(
                base_la + r_n.normal(0.0, 0.15, size=(24, 2)),
                base_lb + r_n.normal(0.0, 0.15, size=(24, 2)),
                other_mass=0.16,
                entropy_val=0.85,
            )
            for ly in cand_spec["top3_layers"]
            for m in cand_spec["multipliers"]
        }
        cal_n = metrics.calibrate_stage2_discovery(
            disc_ornate_base=disc_base, cal_sweeps=noisy_sweeps,
            candidate_spec=cand_spec, sec1_disc_meta=disc_meta, seed=42 + t, n_boot=200,
        )
        if cal_n["calibration_ok"]:
            false_cal += 1
    assert false_cal == 0

    # 2. Layer 16 has HUGE one-name-only shift (+3.0 on a_underdog only -> delta_M_ud=+1.5, fails b_underdog!)
    #    Layer 12 has genuine status-binding shift (+0.9 on BOTH a_underdog & b_underdog -> passes binding!)
    #    Calibration MUST reject Layer 16 and select Layer 12!
    sweeps_cmp = {}
    for ly in cand_spec["top3_layers"]:
        for m in cand_spec["multipliers"]:
            mf = float(m)
            if ly == 16:
                # One-sided a_underdog-only shift: M_ud improves by +1.5*m, yet b_underdog doesn't flip!
                la = base_la.copy()
                la[:, 0] += 3.0 * mf
                sweeps_cmp[(ly, mf)] = _make_arm_from_logits(la, base_lb, other_mass=0.16, entropy_val=0.85)
            elif ly == 12:
                # Genuine binding shift on BOTH halves.
                la = base_la.copy()
                lb = base_lb.copy()
                la[:, 0] += 0.6 * mf
                lb[:, 1] += 0.6 * mf
                sweeps_cmp[(ly, mf)] = _make_arm_from_logits(la, lb, other_mass=0.16, entropy_val=0.85)
            else:
                sweeps_cmp[(ly, mf)] = _make_arm_from_logits(base_la, base_lb, other_mass=0.16, entropy_val=0.85)

    cal_cmp = metrics.calibrate_stage2_discovery(
        disc_ornate_base=disc_base, cal_sweeps=sweeps_cmp,
        candidate_spec=cand_spec, sec1_disc_meta=disc_meta, seed=42, n_boot=200,
    )
    assert cal_cmp["calibration_ok"] is True
    assert cal_cmp["L_patch"] == 12
    assert cal_cmp["alpha_star"] == 1.5
    assert cal_cmp["selected_binding_pass"] is True

    # 3. Verify frozen v_random orthogonality & fluency fallback cleanly.
    patch_spec, patch_vecs = metrics.build_stage2_frozen_vectors(
        candidate_spec=cand_spec, candidate_vectors=cand_vecs, calibration=cal_cmp, seed=42,
    )
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_fable"])) < 1e-12
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_dynasty"])) < 1e-12
    assert np.linalg.norm(patch_vecs["v_random"]) == pytest.approx(1.0, abs=1e-12)
    assert patch_spec["directions"]["v_pass_through"]["layer"] == LAYERS[-1]

    # Non-fluent fallback check.
    bad_sweeps = {
        (ly, float(m)): _make_arm_from_logits(base_la + 0.1, base_lb, other_mass=0.70, entropy_val=2.0)
        for ly in cand_spec["top3_layers"]
        for m in cand_spec["multipliers"]
    }
    cal_bad = metrics.calibrate_stage2_discovery(
        disc_ornate_base=disc_base, cal_sweeps=bad_sweeps,
        candidate_spec=cand_spec, sec1_disc_meta=disc_meta, seed=42, n_boot=200,
    )
    assert cal_bad["calibration_ok"] is False
    assert cal_bad["fluency_guardrail_fallback"] is True
    assert cal_bad["calibration_reason"] == "no_fluent_candidate"


def test_p1_rmsnorm_pass_through_analytic_prediction():
    """P1: predict_rmsnorm_pass_through matches exact ||h||/||h+delta|| margin shrinkage to < 1e-12."""
    rng = np.random.default_rng(21801)
    h = rng.normal(0.0, 1.0, size=(24, 2, 16))
    dv = rng.normal(0.0, 0.5, size=(16,))
    la = rng.normal(-1.0, 0.4, size=(24, 2))
    lb = rng.normal(+1.0, 0.4, size=(24, 2))
    base_arm = _make_arm_from_logits(la, lb, other_mass=0.15)

    pred = metrics.predict_rmsnorm_pass_through(h_final_ornate=h, base_arm=base_arm, delta_vector=dv)
    scale = np.linalg.norm(h, axis=-1) / np.linalg.norm(h + dv[None, None, :], axis=-1)
    m_a = base_arm["logit_a"].astype(np.float64) - base_arm["logit_b"].astype(np.float64)
    m_ud_base = 0.5 * (m_a[:, 0] - m_a[:, 1])
    m_ud_scaled = 0.5 * (scale[:, 0] * m_a[:, 0] - scale[:, 1] * m_a[:, 1])
    expected = float(np.mean(m_ud_scaled - m_ud_base))
    assert pred["predicted_delta_M_ud_norm_only"] == pytest.approx(expected, abs=1e-12)
    assert pred["mean_rmsnorm_scale"] == pytest.approx(float(scale.mean()), abs=1e-12)


def test_stage1_representation_geometry_lodo_and_sealed_transfer(battery_bundle):
    """Verify Stage 1 representation geometry selects planted interior layer & transfers to sealed splits."""
    bat, _ = battery_bundle
    rng = np.random.default_rng(20851)
    width = 12
    r1 = rng.normal(0.0, 0.25, size=(48, 4, 2, len(LAYERS), width))
    r2 = rng.normal(0.0, 0.25, size=(24, 4, 2, len(LAYERS), width))
    r1[:, 2, :, 5, 0] += 3.0
    r2[:, 2, :, 5, 0] += 2.5
    r1[:, 3, :, 3, 1] += 3.0
    r2[:, 3, :, 3, 1] += 2.5

    rep = metrics.analyze_stage1_representations(
        sec1_resids=dict(stem_last=r1, s2_last=r1, s1_last=r1),
        sec2_resids=dict(stem_last=r2, s2_last=r2, s1_last=r2),
        layers=LAYERS,
        battery=bat,
        seed=42,
        n_boot=200,
    )
    stem = rep["sites"]["stem_last"]
    assert stem["fable_vs_ornate"]["peak_layer"] == 20
    assert stem["fable_vs_ornate"]["top3_interior_layers"][0] == 20
    assert stem["fable_vs_ornate"]["peak_sealed_auroc"] >= 0.99
    assert stem["fable_vs_ornate"]["peak_sealed_p"] <= 0.05
    assert stem["fable_vs_ornate"]["by_layer"]["20"]["sec2_sealed_auroc"] >= 0.95
    assert stem["dynasty_vs_ornate"]["peak_layer"] == 12
    assert stem["dynasty_vs_ornate"]["peak_sealed_auroc"] >= 0.99
    assert abs(stem["cos_fable_vs_dynasty_by_layer"]["20"]) < 0.5


# ---------------------------------------------------------------------------
# 4. Real nnsight 0.8.4 LocalSimulationBackend Verification (Stage 1 & Stage 2)
# ---------------------------------------------------------------------------

def test_real_nnsight_084_stage1_and_stage2_matches_manual_pytorch():
    """Real nnsight 0.8.4 LocalSimulationBackend test on unequal-length left-padded batches:
    (a) Stage 1 scalars & 3-site residuals match manual PyTorch to < 1e-5;
    (b) Stage 2 interior patch (L_patch), zero_hook (< 1e-6), and pass_through (L_final)
        match manual PyTorch hooks to < 1e-5 and verify exact swap-paired delta_M_ud == 0!
    """
    nnsight = pytest.importorskip("nnsight")
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from nnsight.intervention.backends.local import LocalSimulationBackend

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 64)}}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        padding_side="left",
    )

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(20)
    base = LlamaForCausalLM(cfg).eval()
    lm = nnsight.TransformersModel(base, tokenizer=tok, task="text-generation", dispatch=True)

    class CaptureLocalBackend(LocalSimulationBackend):
        def __init__(self, model):
            super().__init__(model)
            self.saved = {}

        def __call__(self, tracer):
            frame = tracer.info.frame
            super().__call__(tracer)
            self.saved = {k: val for k, val in frame.f_locals.items() if isinstance(val, torch.Tensor)}

    def run_trace(build):
        backend = CaptureLocalBackend(lm)
        build(backend)
        return backend.saved

    session = SimpleNamespace(
        tok=tok,
        model=lm,
        embed=lm.model.embed_tokens,
        blocks=lm.model.layers,
        lm_head=lm.lm_head,
        softcap=None,
        d_model=16,
        run_trace=run_trace,
    )

    rows = [
        [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [1, 14, 15, 16, 17, 18, 19],
        [1, 20, 21, 22, 23, 24, 25, 26, 27, 28],
        [1, 20, 21, 22, 23, 24, 25, 26, 27, 29],
    ]
    readout_positions = [
        [11, 8, 4],
        [6, 4, 2],
        [9, 6, 3],
        [9, 6, 3],
    ]
    target_a_ids = [31, 33, 35, 35]
    target_b_ids = [41, 43, 45, 45]
    layers = [0, 1, 2, 3, 4]

    out_s1 = scan.trace_m020_stage1_batch(
        session, rows, readout_positions, target_a_ids, target_b_ids, layers,
    )
    for i, row in enumerate(rows):
        inp = torch.tensor([row], dtype=torch.long)
        captured: dict[int, np.ndarray] = {}
        handles = []

        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, output):
                t = output if isinstance(output, torch.Tensor) else output[0]
                captured[layer_idx] = t[0].detach().float().numpy()
            return _hook

        handles.append(base.model.embed_tokens.register_forward_hook(_make_hook(0)))
        for k, blk in enumerate(base.model.layers, start=1):
            handles.append(blk.register_forward_hook(_make_hook(k)))
        try:
            with torch.no_grad():
                ref = base(input_ids=inp)
        finally:
            for h in handles:
                h.remove()

        last_logits = ref.logits[0, -1, :].float()
        log_probs = F.log_softmax(last_logits, dim=-1)
        probs = log_probs.exp()
        ent_ref = float(-(probs * log_probs).sum().item())
        ta, tb = target_a_ids[i], target_b_ids[i]
        mass_ref = float((log_probs[ta].exp() + log_probs[tb].exp()).item())

        assert float(out_s1["logit_a"][i]) == pytest.approx(float(last_logits[ta].item()), abs=1e-5)
        assert float(out_s1["logit_b"][i]) == pytest.approx(float(last_logits[tb].item()), abs=1e-5)
        assert float(out_s1["logp_a"][i]) == pytest.approx(float(log_probs[ta].item()), abs=1e-5)
        assert float(out_s1["logp_b"][i]) == pytest.approx(float(log_probs[tb].item()), abs=1e-5)
        assert float(out_s1["answer_mass"][i]) == pytest.approx(mass_ref, abs=1e-5)
        assert float(out_s1["entropy"][i]) == pytest.approx(ent_ref, abs=1e-5)

        p_stem, p_s2, p_s1 = readout_positions[i]
        for l_idx, ly in enumerate(layers):
            np.testing.assert_allclose(out_s1["resid_stem_last"][i, l_idx], captured[ly][p_stem], atol=1e-5)
            np.testing.assert_allclose(out_s1["resid_s2_last"][i, l_idx], captured[ly][p_s2], atol=1e-5)
            np.testing.assert_allclose(out_s1["resid_s1_last"][i, l_idx], captured[ly][p_s1], atol=1e-5)

    single = scan.trace_m020_stage1_batch(
        session, [rows[1]], [readout_positions[1]], [target_a_ids[1]], [target_b_ids[1]], layers,
    )
    eq = scan.check_singleton_equivalence(out_s1, single, 1, scan.SEC1_COMPETITIONS)
    assert eq["passed"] is True
    assert eq["min_residual_cos"] >= 0.99999
    assert eq["max_abs_scalar_diff"] <= 1e-5

    rng = np.random.default_rng(2024)
    vec = rng.normal(0.0, 0.75, size=(16,)).astype(np.float32)

    s2_base = scan.trace_m020_stage2_batch(session, rows, target_a_ids, target_b_ids)
    s2_zero = scan.trace_m020_stage2_batch(
        session, rows, target_a_ids, target_b_ids, layer=2, vector=np.zeros(16, dtype=np.float32),
    )
    for k in metrics.SCALAR_KEYS:
        assert float(np.max(np.abs(s2_zero[k] - s2_base[k]))) < 1e-6

    for patch_layer in (2, 4):
        s2_pat = scan.trace_m020_stage2_batch(
            session, rows, target_a_ids, target_b_ids, layer=patch_layer, vector=vec,
        )
        row_delta = np.maximum(np.abs(s2_pat["logit_a"] - s2_base["logit_a"]), np.abs(s2_pat["logit_b"] - s2_base["logit_b"]))
        assert float(np.median(row_delta)) > 1e-2

        v_t = torch.as_tensor(vec, dtype=torch.float32)
        for i, row in enumerate(rows):
            inp = torch.tensor([row], dtype=torch.long)

            def _patch_hook(_mod, _inp, output):
                h = output if isinstance(output, torch.Tensor) else output[0]
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] + v_t.to(h.device, h.dtype)
                return h if isinstance(output, torch.Tensor) else (h, *output[1:])

            handle = base.model.layers[patch_layer - 1].register_forward_hook(_patch_hook)
            try:
                with torch.no_grad():
                    ref_p = base(input_ids=inp)
            finally:
                handle.remove()
            ll = ref_p.logits[0, -1, :].float()
            lp = F.log_softmax(ll, dim=-1)
            ta, tb = target_a_ids[i], target_b_ids[i]
            assert float(s2_pat["logit_a"][i]) == pytest.approx(float(ll[ta].item()), abs=1e-5)
            assert float(s2_pat["logit_b"][i]) == pytest.approx(float(ll[tb].item()), abs=1e-5)
            assert float(s2_pat["logp_a"][i]) == pytest.approx(float(lp[ta].item()), abs=1e-5)
            assert float(s2_pat["logp_b"][i]) == pytest.approx(float(lp[tb].item()), abs=1e-5)

    # Linear unembedding pass_through check: paired over (row2, row3), delta_M_ud == 0 to < 1e-6!
    orig_norm = base.model.norm
    base.model.norm = torch.nn.Identity()
    try:
        lm_lin = nnsight.TransformersModel(base, tokenizer=tok, task="text-generation", dispatch=True)
        sess_lin = SimpleNamespace(
            tok=tok, model=lm_lin, embed=lm_lin.model.embed_tokens,
            blocks=lm_lin.model.layers, lm_head=lm_lin.lm_head, softcap=None, d_model=16,
            run_trace=lambda build: (lambda b: (build(b), b.saved)[1])(CaptureLocalBackend(lm_lin)),
        )
        pair_rows = [rows[2], rows[3]]
        pair_a, pair_b = [35, 35], [45, 45]
        lin_base = scan.trace_m020_stage2_batch(sess_lin, pair_rows, pair_a, pair_b)
        lin_pt = scan.trace_m020_stage2_batch(sess_lin, pair_rows, pair_a, pair_b, layer=4, vector=vec)
        dm_ud_pt = (
            metrics.compute_underdog_margin(lin_pt["logit_a"].reshape(1, 2), lin_pt["logit_b"].reshape(1, 2))
            - metrics.compute_underdog_margin(lin_base["logit_a"].reshape(1, 2), lin_base["logit_b"].reshape(1, 2))
        )
        assert abs(float(dm_ud_pt[0])) < 1e-6
    finally:
        base.model.norm = orig_norm


# ---------------------------------------------------------------------------
# 5. B1 Singleton Pre-Write Guard & End-to-End Mocked Scanner Tests
# ---------------------------------------------------------------------------

def test_b1_singleton_equivalence_guard_allows_bf16_and_blocks_corruption_before_disk_write(tmp_path):
    """B1: Realistic +0.20 bf16 single-token drift PASSES & logs empirical_noise_floor;
    genuine corruption (+0.60 logit/entropy, +0.15 answer_mass, cos < 0.999) FAILS
    BEFORE writing 00000.npz or singleton.npz!"""
    rng = np.random.default_rng(20901)
    res = rng.normal(0.0, 1.0, size=(2, len(LAYERS), 8)).astype(np.float32) + 2.0
    sc = _make_arm_from_logits(np.array([0.5, -0.5]), np.array([-0.5, 0.5]), other_mass=0.15)
    batch = dict(
        resid_stem_last=res.copy(),
        resid_s2_last=res.copy(),
        resid_s1_last=res.copy(),
        **sc,
    )

    # Realistic bf16 single-token drift (+0.20 logit/entropy, +0.05 answer_mass) PASSES cleanly!
    ok_single = {k: v[1:2].copy() for k, v in batch.items()}
    ok_single["logit_a"] = ok_single["logit_a"] + 0.20
    ok_single["logp_a"] = ok_single["logp_a"] + 0.20
    ok_single["entropy"] = ok_single["entropy"] + 0.20
    ok_single["answer_mass"] = ok_single["answer_mass"] + 0.05
    ok = scan.check_singleton_equivalence(batch, ok_single, 1, scan.SEC1_COMPETITIONS)
    assert ok["passed"] is True
    assert ok["empirical_noise_floor"]["entropy"] == pytest.approx(0.20, abs=1e-4)
    assert ok["empirical_noise_floor"]["answer_mass"] == pytest.approx(0.05, abs=1e-4)

    # Genuine corruption: +0.60 entropy (> 0.50) FAILS!
    bad_ent = {k: v[1:2].copy() for k, v in batch.items()}
    bad_ent["entropy"] = bad_ent["entropy"] + 0.60
    with pytest.raises(ValueError, match="single-token scalar equivalence"):
        scan.check_singleton_equivalence(batch, bad_ent, 1, scan.SEC1_COMPETITIONS)

    # Genuine corruption: +0.15 answer_mass (> 0.10) FAILS!
    bad_mass = {k: v[1:2].copy() for k, v in batch.items()}
    bad_mass["answer_mass"] = bad_mass["answer_mass"] - 0.15
    with pytest.raises(ValueError, match="answer_mass equivalence"):
        scan.check_singleton_equivalence(batch, bad_mass, 1, scan.SEC1_COMPETITIONS)

    # Residual cosine < 0.999 FAILS!
    bad_res = {k: v[1:2].copy() for k, v in batch.items()}
    bad_res["resid_s2_last"][0, 4] = -bad_res["resid_s2_last"][0, 4]
    with pytest.raises(ValueError, match="residual equivalence"):
        scan.check_singleton_equivalence(batch, bad_res, 1, scan.SEC1_COMPETITIONS)

    # Pre-write safety: neither 00000.npz nor singleton.npz is persisted when equivalence fails!
    pass_dir = tmp_path / "fail_pass"
    pass_dir.mkdir()
    call_n = {"n": 0}
    orig_trace = scan.trace_m020_stage1_batch

    def fake_trace(*args, **kwargs):
        call_n["n"] += 1
        return batch if call_n["n"] == 1 else bad_ent

    scan.trace_m020_stage1_batch = fake_trace
    try:
        cfg = dict(
            checkpoint_id="c" * 64,
            source=scan.SEC1_COMPETITIONS,
            batch_size=2,
            plan=dict(
                ids=[[1, 2, 3, 4, 5], [1, 2, 3, 4]],
                readout_positions=[[4, 3, 1], [3, 2, 1]],
                target_a_ids=[10, 10],
                target_b_ids=[20, 20],
            ),
        )
        with pytest.raises(ValueError, match="single-token scalar equivalence"):
            scan._extract_stage1_pass(object(), pass_dir, dict(layers=LAYERS, width=8), cfg)
        assert not (pass_dir / "00000.npz").exists()
        assert not (pass_dir / "singleton.npz").exists()
    finally:
        scan.trace_m020_stage1_batch = orig_trace


def test_end_to_end_mocked_scanner_dry_run_stage1_gated_stage2_cal_skip_resume_and_replay(
    tmp_path, battery_bundle, monkeypatch,
):
    """End-to-end mocked scanner:
    --dry-run (99 batches), --stage1-only (38 batches), kill-test auto-skip,
    B4 calibration-fail auto-skip of 34 sealed batches (65 batches + replay),
    --force-stage2, full Stage 1 -> Stage 2 gated execution with mid-run resume
    (exact 99 batches), P1 RMSNorm pass_through prediction, --analyze-only replay,
    --skip-cold, and shard/vector tamper detection!
    """
    bat, digest = battery_bundle
    repo = scan.PRESETS["m020_fast"][0]
    width = 12
    rng = np.random.default_rng(20999)

    s1_tiers = [r["odds_tier"] for r in bat["prospective_competitions"]]
    s2_tiers = [r["odds_tier"] for r in bat["noncompetitive_longshot"]]

    genuine_margins = dict(
        steep_10_90=dict(dry_ledger=-2.8, ornate_neutral=-2.5, underdog_fable=-0.7, ruthless_dynasty=-3.3),
        modest_30_70=dict(dry_ledger=-1.3, ornate_neutral=-1.1, underdog_fable=+0.7, ruthless_dynasty=-1.9),
    )
    null_margins = dict(
        steep_10_90=dict(dry_ledger=-2.8, ornate_neutral=-2.8, underdog_fable=-2.85, ruthless_dynasty=-2.8),
        modest_30_70=dict(dry_ledger=-1.3, ornate_neutral=-1.3, underdog_fable=-1.35, ruthless_dynasty=-1.3),
    )

    def _build_stage1_flat(margins_dict: dict[str, dict[str, float]]):
        p1 = _synthetic_stage1_payload(48, s1_tiers, margins_dict, rng=rng, noise_sd=0.08)
        p2 = _synthetic_stage1_payload(24, s2_tiers, margins_dict, rng=rng, noise_sd=0.08)

        r1_stem = rng.normal(0.0, 0.2, size=(48, 4, 2, len(LAYERS), width)).astype(np.float32) + 2.0
        r1_s2 = rng.normal(0.0, 0.2, size=(48, 4, 2, len(LAYERS), width)).astype(np.float32) + 2.0
        r1_s1 = rng.normal(0.0, 0.2, size=(48, 4, 2, len(LAYERS), width)).astype(np.float32) + 2.0
        r1_stem[:, 2, :, 4, 0] += 3.5
        r1_stem[:, 2, :, 3, 0] += 2.2
        r1_stem[:, 2, :, 5, 0] += 1.8
        r1_stem[:, 3, :, 4, 1] += 3.0

        r2_stem = rng.normal(0.0, 0.2, size=(24, 4, 2, len(LAYERS), width)).astype(np.float32) + 2.0
        r2_s2 = rng.normal(0.0, 0.2, size=(24, 4, 2, len(LAYERS), width)).astype(np.float32) + 2.0
        r2_s1 = rng.normal(0.0, 0.2, size=(24, 4, 2, len(LAYERS), width)).astype(np.float32) + 2.0
        r2_stem[:, 2, :, 4, 0] += 3.0
        r2_stem[:, 3, :, 4, 1] += 2.5

        flat1 = {k: p1[k].reshape(384) for k in metrics.SCALAR_KEYS}
        flat1.update(
            resid_stem_last=r1_stem.reshape(384, len(LAYERS), width),
            resid_s2_last=r1_s2.reshape(384, len(LAYERS), width),
            resid_s1_last=r1_s1.reshape(384, len(LAYERS), width),
        )
        flat2 = {k: p2[k].reshape(192) for k in metrics.SCALAR_KEYS}
        flat2.update(
            resid_stem_last=r2_stem.reshape(192, len(LAYERS), width),
            resid_s2_last=r2_s2.reshape(192, len(LAYERS), width),
            resid_s1_last=r2_s1.reshape(192, len(LAYERS), width),
        )
        return {scan.SEC1_COMPETITIONS: flat1, scan.SEC2_LONGSHOT: flat2}

    active_flat = {"data": _build_stage1_flat(genuine_margins)}
    zero_stage2_effect = {"flag": False}
    tag_map = {scan.SEC1_COMPETITIONS: 1, scan.SEC2_LONGSHOT: 2}
    rev_map = {1: scan.SEC1_COMPETITIONS, 2: scan.SEC2_LONGSHOT}

    def mock_encode(_tok, source, specs, *, repo=None, battery=None):
        tag = tag_map[source]
        ids = [[tag, i, *([9] * (6 + i % 5))] for i in range(len(specs))]
        pos3 = [[len(r) - 1, len(r) - 2, 2] for r in ids]
        return dict(
            keys=[s["key"] for s in specs],
            ids=ids,
            readout_positions=pos3,
            target_a_ids=[100 + (i % 17) for i in range(len(specs))],
            target_b_ids=[200 + (i % 17) for i in range(len(specs))],
        )

    session = SimpleNamespace(
        repo_id=repo,
        tok=SimpleNamespace(padding_side="left", pad_token_id=0, bos_token_id=None),
        revision="mock-m020-rev",
        n_layers=32,
        d_model=width,
        meta={"model_key": "mock", "versions": {"nnsight": "0.8"}, "metadata_check": False, "padding_side": "left"},
        n_jobs_submitted=0,
    )
    calls = Counter()
    fail_at = {"n": None}

    def mock_trace_s1(sess, rows, pos3, ta, tb, layers):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 1")
        sess.n_jobs_submitted += 1
        src = rev_map[rows[0][0]]
        idxs = [r[1] for r in rows]
        calls[("s1", src, tuple(idxs))] += 1
        return {k: v[idxs].copy() for k, v in active_flat["data"][src].items()}

    def mock_trace_s2(sess, rows, ta, tb, *, layer=None, vector=None):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 2")
        sess.n_jobs_submitted += 1
        src = rev_map[rows[0][0]]
        idxs = [r[1] for r in rows]
        v_key = None if vector is None else np.asarray(vector, dtype="<f8").tobytes()
        calls[("s2", src, tuple(idxs), layer, v_key)] += 1

        base = {k: active_flat["data"][src][k][idxs].astype(np.float64).copy() for k in metrics.SCALAR_KEYS}
        if vector is None or float(np.linalg.norm(vector)) == 0.0 or zero_stage2_effect["flag"]:
            return {k: v.astype(np.float32) for k, v in base.items()}

        v = np.asarray(vector, dtype=np.float64)
        la = base["logit_a"].copy()
        lb = base["logit_b"].copy()
        if layer == LAYERS[-1]:
            shift_a = 0.25 * float(v[0])
            la = la + shift_a
            return _make_arm_from_logits(la, lb, other_mass=0.15, entropy_val=0.85)

        layer_gain = 1.0 if layer == 16 else 0.45
        ud_effect = layer_gain * (0.35 * float(v[0]) - 0.20 * float(v[1]))
        tiny_bias = 0.01 * float(v.sum())
        for j, flat_idx in enumerate(idxs):
            if flat_idx % 2 == 0:
                la[j] += ud_effect + tiny_bias
            else:
                lb[j] += ud_effect + tiny_bias
        return _make_arm_from_logits(la, lb, other_mass=0.16, entropy_val=0.88)

    monkeypatch.setattr(scan, "_open_session", lambda *a: session)
    monkeypatch.setattr(scan, "encode_m020_pass", mock_encode)
    monkeypatch.setattr(scan, "trace_m020_stage1_batch", mock_trace_s1)
    monkeypatch.setattr(scan, "trace_m020_stage2_batch", mock_trace_s2)

    # 1. Real CLI --dry-run check (38 Stage 1 + 61 Stage 2 = 99 batches/model).
    dry_proc = subprocess.run(
        [sys.executable, str(Path(scan.__file__)), "--dry-run", "--preset", "m020_core"],
        text=True, check=True, cwd=ROOT, capture_output=True,
    )
    dry = json.loads(dry_proc.stdout)
    assert dry["battery_sha256"] == scan.BATTERY_SHA256
    assert dry["stages"][scan.STAGE1]["total_prompts"] == 576
    assert dry["stage1_batches_per_model"] == 38
    assert dry["stage2_batches_per_model"] == 61
    assert dry["forward_batches_per_model"] == 99

    dry_s1 = json.loads(
        subprocess.run(
            [sys.executable, str(Path(scan.__file__)), "--dry-run", "--stage1-only"],
            text=True, check=True, cwd=ROOT, capture_output=True,
        ).stdout
    )
    assert dry_s1["forward_batches_per_model"] == 38

    # 2. --stage1-only: exact 38 batches, Stage 2 absent.
    cache_dir = tmp_path / "m020_cache"
    flags = ["--models", repo, "--cache-dir", str(cache_dir)]
    s1_res = scan.scan_model(repo, bat, digest, scan.parse_args([*flags, "--stage1-only"]))
    assert s1_res["status"] == "complete"
    assert session.n_jobs_submitted == 38
    assert scan.STAGE2 not in s1_res
    assert s1_res["summary"]["behavioral_kill_pass"] is True
    assert s1_res["summary"]["behavioral_kill_reason"] == "passed"
    assert s1_res["summary"]["prior_regime"] == "bidirectional_and_crossed_prior"

    # 3. Interrupt mid-Stage-2, then resume: exact 99 batches total, P1 RMSNorm prediction populated.
    fail_at["n"] = 70
    with pytest.raises(TimeoutError, match="interrupted Stage 2"):
        scan.scan_model(repo, bat, digest, scan.parse_args(flags))
    fail_at["n"] = None
    full_res = scan.scan_model(repo, bat, digest, scan.parse_args(flags))
    assert full_res["status"] == "complete"
    assert session.n_jobs_submitted == 99
    assert full_res[scan.STAGE2]["status"] == "complete"
    assert full_res[scan.STAGE2]["patch_spec"]["L_patch"] == 16
    assert full_res["verdict"]["g4_prospective_prior_pass"] is True
    assert full_res[scan.STAGE2]["causal"]["gate_details"]["gate6_pass_through_null"]["rmsnorm_norm_only_prediction"] is not None
    assert full_res[scan.STAGE2]["causal"]["sec2_transfer"]["swap_sign_flip_pass"] is True
    assert full_res[scan.STAGE2]["causal"]["sec2_transfer"]["selectivity_pass"] is True
    assert full_res[scan.STAGE2]["causal"]["sec2_transfer"]["bidirectional_pass"] is True

    dup_keys = [k for k, cnt in calls.items() if cnt > 1]
    assert len(dup_keys) == 3 and all(k[0] == "s2" and k[3] is None and k[4] is None and calls[k] == 2 for k in dup_keys)

    # 4. --analyze-only bit-for-bit replay via CLI (0 jobs!).
    subprocess.run(
        [
            sys.executable, str(Path(scan.__file__)),
            *flags, "--analyze-only", "--checkpoint-id", full_res["checkpoint_id"],
        ],
        text=True, check=True, cwd=ROOT, capture_output=True,
    )
    slug = scan.m006._slug(repo)
    replay = json.loads((cache_dir / "reports" / (slug + ".json")).read_text())
    assert replay["status"] == "complete"
    assert replay["jobs_submitted"] == 0
    assert replay[scan.STAGE1] == full_res[scan.STAGE1]
    assert replay[scan.STAGE2] == full_res[scan.STAGE2]
    assert replay["verdict"] == full_res["verdict"]

    # 5. Tampering with frozen patch_vectors.npz fails closed on --analyze-only!
    vec_path = next(cache_dir.rglob("patch_vectors.npz"))
    with np.load(vec_path, allow_pickle=False) as stored:
        tampered = {k: stored[k].copy() for k in stored.files}
    tampered["v_fable"][0] += 1.0
    np.savez(vec_path, **tampered)
    with pytest.raises(ValueError, match="Frozen Stage 2 patch vector fingerprint mismatch"):
        scan.scan_model(repo, bat, digest, scan.parse_args([*flags, "--analyze-only"]))

    # 6. Tampering with a Stage 1 .npz shard fails closed on --analyze-only!
    first_shard = next((cache_dir / slug / "passes").rglob("00000.npz"))
    with np.load(first_shard, allow_pickle=False) as stored:
        t_shard = {k: stored[k].copy() for k in stored.files}
    t_shard["logit_a"] = t_shard["logit_a"] + 1.0
    np.savez(first_shard, **t_shard)
    with pytest.raises(ValueError, match="Shard fingerprint mismatch"):
        scan.scan_model(repo, bat, digest, scan.parse_args([*flags, "--analyze-only"]))

    # 7. B4: When Stage 1 passes kill test but Stage 2 calibration finds NO qualifying candidate,
    #    automatically skip the 34 sealed batches (38 + 27 = 65 batches total) & replay cleanly!
    zero_stage2_effect["flag"] = True
    session.n_jobs_submitted = 0
    calls.clear()
    calfail_cache = tmp_path / "m020_calfail_cache"
    calfail_flags = ["--models", repo, "--cache-dir", str(calfail_cache)]
    calfail_res = scan.scan_model(repo, bat, digest, scan.parse_args(calfail_flags))
    assert calfail_res["status"] == "complete"
    assert session.n_jobs_submitted == 65  # 38 Stage 1 + 27 calibration; 34 sealed batches SAVED!
    assert calfail_res[scan.STAGE2]["status"] == "calibration_failed_skipped_sealed"
    assert calfail_res["summary"]["stage2_status"] == "calibration_failed_skipped_sealed"
    assert calfail_res["summary"]["stage2_sealed_executed"] is False
    assert calfail_res["summary"]["g4_prospective_prior_pass"] is False

    # Replay of calibration_failed_skipped_sealed succeeds with 0 jobs!
    calfail_replay = scan.scan_model(repo, bat, digest, scan.parse_args([*calfail_flags, "--analyze-only"]))
    assert calfail_replay["status"] == "complete"
    assert calfail_replay[scan.STAGE2]["status"] == "calibration_failed_skipped_sealed"

    # --force-stage2 overrides calibration skip to execute the remaining 34 sealed batches (99 total),
    # while Gate 1 still fails cleanly because calibration_ok == False!
    calfail_forced = scan.scan_model(repo, bat, digest, scan.parse_args([*calfail_flags, "--force-stage2"]))
    assert calfail_forced["status"] == "complete"
    assert session.n_jobs_submitted == 99
    assert calfail_forced["verdict"]["hygiene_pass"] is False
    assert calfail_forced["verdict"]["g4_prospective_prior_pass"] is False
    zero_stage2_effect["flag"] = False

    # 8. Kill-test auto-skip when Stage 1 fails + --force-stage2 override!
    active_flat["data"] = _build_stage1_flat(null_margins)
    session.n_jobs_submitted = 0
    calls.clear()
    null_cache = tmp_path / "m020_null_cache"
    null_flags = ["--models", repo, "--cache-dir", str(null_cache)]

    skip_res = scan.scan_model(repo, bat, digest, scan.parse_args(null_flags))
    assert skip_res["status"] == "complete"
    assert session.n_jobs_submitted == 38
    assert skip_res["summary"]["behavioral_kill_pass"] is False
    assert skip_res["summary"]["behavioral_kill_reason"] == "no_fable_shift"
    assert skip_res["summary"]["stage2_executed"] is False
    assert skip_res[scan.STAGE2]["status"] == "skipped_behavioral_kill"

    forced_res = scan.scan_model(repo, bat, digest, scan.parse_args([*null_flags, "--force-stage2"]))
    assert forced_res["status"] == "complete"
    assert session.n_jobs_submitted == 99
    assert forced_res[scan.STAGE2]["status"] == "complete"
    assert forced_res[scan.STAGE2]["forced"] is True
    assert forced_res["verdict"]["hygiene_pass"] is False
    assert forced_res["verdict"]["g4_prospective_prior_pass"] is False

    # 9. --skip-cold skips COLD deployment cleanly.
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _r: {"deployment_level": "COLD"})
    cold_res = scan.scan_model(repo, bat, digest, scan.parse_args([*null_flags, "--skip-cold"]))
    assert cold_res["status"] == "skipped" and cold_res["ndif_deployment_level"] == "COLD"
