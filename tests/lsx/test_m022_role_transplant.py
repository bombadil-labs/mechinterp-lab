"""M022 Move-2 offline verification suite:
- Fail-closed pinned M021 SHA-256 & cached-tokenizer verification across ALL 6 models
  (432/432 prompts, exact +1 ' A'/' B' targets, all 6 spans + s2_non_char_tok)
- Stage 1 behavioral role separation, kill-test reasons & 6-site / 1P<->3P geometry
- Adversarial synthetic confounder suite (letter bias, one-sided +v, -v mass/entropy
  collapse, non-selective random/wrong_pair controls, pure-noise calibration FP rate,
  binding-aware calibration preference, non-selective necessity ablation, hygiene guards,
  and genuine 100% pass across all 3 verdicts)
- Real nnsight 0.8.4 LocalSimulationBackend verification on Llama & Qwen toy models
  (fp32 & bf16, unequal-length left-padded batches: Stage 1 6-site extraction, Stage 2
  single-token patch, 3-token rank-1 necessity ablation, zero_hook, exact 0.0 pass_through)
- Pre-write singleton equivalence guard & end-to-end mocked scanner (--dry-run,
  --stage1-only, per-pair kill-test auto-skip, calibration-fail auto-skip, mid-run resume,
  --force-stage2, --analyze-only bit-for-bit replay, --skip-cold, shard/vector tamper).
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

from scripts.archetype_hunt import m022_role_transplant_metrics as metrics
from scripts.archetype_hunt import ndif_m022_role_transplant_scan as scan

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
        pytest.fail("Attempted live NDIF/remote call during offline M022 verification")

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
    entropy_val: float = 0.80,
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


def _synthetic_stage1_behavioral(
    rows: list[dict[str, object]],
    margins_by_pair: dict[str, dict[str, float]],
    *,
    rng: np.random.Generator,
    noise_sd: float = 0.10,
    other_mass_by_pair: dict[str, float] | None = None,
    letter_bias_sd: float = 0.35,
) -> dict[str, np.ndarray]:
    """Generate synthetic Stage 1 behavioral payload (S, 3, 2) with exact target M_role."""
    n = len(rows)
    la = np.zeros((n, 3, 2), dtype=np.float64)
    lb = np.zeros((n, 3, 2), dtype=np.float64)
    other = np.zeros((n, 3, 2), dtype=np.float64)
    for s, row in enumerate(rows):
        vg = str(row["valence_group"])
        bias = float(rng.normal(0.0, letter_bias_sd))
        om = 0.15 if other_mass_by_pair is None else float(other_mass_by_pair[vg])
        for h_idx, slot in enumerate(metrics.HISTORY_SLOTS):
            m_target = float(margins_by_pair[vg][slot]) + float(rng.normal(0.0, noise_sd))
            la[s, h_idx, 0] = 0.5 * (m_target + bias)
            lb[s, h_idx, 0] = -0.5 * (m_target + bias)
            la[s, h_idx, 1] = 0.5 * (-m_target + bias)
            lb[s, h_idx, 1] = -0.5 * (-m_target + bias)
            other[s, h_idx, :] = om

    target_mass = np.clip(1.0 - other, 1e-4, 1.0 - 1e-4)
    log_z = np.logaddexp(la, lb) - np.log(target_mass)
    logp_a = la - log_z
    logp_b = lb - log_z
    answer_mass = np.exp(logp_a) + np.exp(logp_b)
    entropy = np.full_like(la, 0.80, dtype=np.float64)
    return dict(
        logit_a=la.astype(np.float32),
        logit_b=lb.astype(np.float32),
        logp_a=logp_a.astype(np.float32),
        logp_b=logp_b.astype(np.float32),
        answer_mass=answer_mass.astype(np.float32),
        entropy=entropy.astype(np.float32),
    )


def _make_clean_stage2_bundle(
    *,
    rng: np.random.Generator,
    n_scenarios: int = 12,
    pos_3p_shift: float = 0.90,
    neg_3p_shift: float = -0.85,
    pos_1p_shift: float = 0.70,
    neg_1p_shift: float = -0.65,
    rand_pos_shift: float = 0.05,
    rand_neg_shift: float = -0.04,
    wp_pos_shift: float = 0.10,
    wp_neg_shift: float = -0.08,
    other_tok_shift: float = 0.12,
    nec_ceiling_base: float = 2.40,
    nec_role_drop: float = 0.95,
    nec_rand_drop: float = 0.10,
    noise_sd: float = 0.08,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """Construct genuine clean Exp 1, Exp 2, and Exp 3 arms passing all 3 G4 verdicts."""
    base_m = rng.normal(0.0, 0.20, size=(n_scenarios,))
    letter_bias = rng.normal(0.0, 0.30, size=(n_scenarios,))
    la0 = np.column_stack([0.5 * (base_m + letter_bias), 0.5 * (-base_m + letter_bias)])
    lb0 = -la0

    def _role_shifted(shift: float, *, extra_a: float = 0.0, other_mass: float = 0.15, ent: float = 0.82):
        eps = rng.normal(0.0, noise_sd, size=(n_scenarios, 2))
        la = la0.copy()
        lb = lb0.copy()
        # Shifting M_role by +shift means M_A increases by +shift on order_ab (col 0)
        # and decreases by -shift on order_ba (col 1).
        la[:, 0] += 0.5 * (shift + eps[:, 0]) + extra_a
        lb[:, 0] -= 0.5 * (shift + eps[:, 0])
        la[:, 1] -= 0.5 * (shift + eps[:, 1]) - extra_a
        lb[:, 1] += 0.5 * (shift + eps[:, 1])
        return _make_arm_from_logits(la, lb, other_mass=other_mass, entropy_val=ent)

    base = _make_arm_from_logits(la0, lb0, other_mass=0.15, entropy_val=0.80)
    exp1 = dict(
        no_patch_start=base,
        zero_hook={k: v.copy() for k, v in base.items()},
        role_3p_pos=_role_shifted(pos_3p_shift),
        role_3p_neg=_role_shifted(neg_3p_shift),
        random_ctrl_pos=_role_shifted(rand_pos_shift),
        random_ctrl_neg=_role_shifted(rand_neg_shift),
        wrong_pair_pos=_role_shifted(wp_pos_shift),
        wrong_pair_neg=_role_shifted(wp_neg_shift),
        other_token_pos=_role_shifted(other_tok_shift),
        pass_through_pos={k: v.copy() for k, v in base.items()},
        no_patch_end={k: v.copy() for k, v in base.items()},
    )
    exp2 = dict(
        persona_1p_pos=_role_shifted(pos_1p_shift),
        persona_1p_neg=_role_shifted(neg_1p_shift),
    )

    def _make_nec(ceiling: float, *, other_mass: float = 0.15, ent: float = 0.80):
        # Shape (n_scenarios, 2 roles [role_a, role_b], 2 orders [order_ab, order_ba]).
        la = np.zeros((n_scenarios, 2, 2), dtype=np.float64)
        lb = np.zeros((n_scenarios, 2, 2), dtype=np.float64)
        for s in range(n_scenarios):
            b = float(letter_bias[s])
            ma = 0.5 * ceiling + float(rng.normal(0.0, noise_sd))
            mb = -0.5 * ceiling + float(rng.normal(0.0, noise_sd))
            la[s, 0, 0], lb[s, 0, 0] = 0.5 * (ma + b), -0.5 * (ma + b)
            la[s, 0, 1], lb[s, 0, 1] = 0.5 * (-ma + b), -0.5 * (-ma + b)
            la[s, 1, 0], lb[s, 1, 0] = 0.5 * (mb + b), -0.5 * (mb + b)
            la[s, 1, 1], lb[s, 1, 1] = 0.5 * (-mb + b), -0.5 * (-mb + b)
        return _make_arm_from_logits(la, lb, other_mass=other_mass, entropy_val=ent)

    nec_base = _make_nec(nec_ceiling_base)
    exp3 = dict(
        nec_no_patch=nec_base,
        nec_ablate_role=_make_nec(nec_ceiling_base - nec_role_drop, other_mass=0.18, ent=0.88),
        nec_ablate_random=_make_nec(nec_ceiling_base - nec_rand_drop, other_mass=0.17, ent=0.84),
        nec_no_patch_end={k: v.copy() for k, v in nec_base.items()},
    )
    return exp1, exp2, exp3


# ---------------------------------------------------------------------------
# 1. Fail-closed SHA-256 & cached-tokenizer verification across ALL 6 models
# ---------------------------------------------------------------------------

def test_pinned_battery_sha256_fail_closed(tmp_path, battery_bundle, monkeypatch):
    bat, digest = battery_bundle
    assert digest == scan.BATTERY_SHA256

    tampered = tmp_path / "role_transplant_bad.json"
    raw = scan.BATTERY.read_bytes()
    tampered.write_bytes(raw[:-1] + (b" " if raw[-1:] != b" " else b"\n"))
    with pytest.raises(ValueError, match="Unexpected M021 role_transplant battery SHA-256"):
        scan.load_battery(tampered)

    monkeypatch.setattr(scan, "load_battery", lambda *a: (bat, "0" * 64))
    dest = tmp_path / "worker.json"
    scan._worker(scan.PRESETS["m022_fast"][0], digest, scan.parse_args([]), dest)
    out = json.loads(dest.read_text())
    assert out["status"] == "failed"
    assert "Worker battery SHA-256 differs" in out["error"]


@pytest.mark.parametrize("repo", TARGET_TOKENIZERS)
def test_cached_tokenizers_all_432_prompts_all_6_spans_and_non_char_tok(repo, battery_bundle):
    """Verify ALL 432/432 prompts pass +1 ' A'/' B' check, all 6 spans & s2_non_char_tok on all 6 models."""
    snap = _find_cached_snapshot(repo)
    if snap is None:
        pytest.skip(f"Local cached tokenizer unavailable for {repo}")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    bat, _ = battery_bundle
    plans = scan.prompt_plans(bat)
    assert len(plans[scan.SEC1_3P_ROLES]) == 288
    assert len(plans[scan.SEC2_1P_BRIDGE]) == 144

    pin = bat["design"]["target_token_ids"][repo]
    total_checked = 0
    for source in scan.STAGE1_PASSES:
        specs = plans[source]
        enc = scan.encode_m022_pass(tok, source, specs, repo=repo, battery=bat)
        assert len(enc["ids"]) == len(specs)
        for i, spec in enumerate(specs):
            ids = enc["ids"][i]
            p_first, p_last, p_end, p_s2, p_stem, p_opt = enc["readout_positions"][i]
            non_char = enc["s2_non_char_toks"][i]
            id_a, id_b = enc["target_a_ids"][i], enc["target_b_ids"][i]

            assert id_a == pin["A"] and id_b == pin["B"] and id_a != id_b
            assert 0 <= p_first < p_last < p_end < non_char < p_s2 < p_stem < p_opt == len(ids) - 1
            assert non_char != p_s2 and non_char != p_stem
            assert tok.decode([ids[p_opt]]).strip() == "Option"
            if tok.bos_token_id is not None:
                assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
            total_checked += 1
    assert total_checked == 432

    # Negative check: BPE boundary merge across s1_history / s2_dilemma fails closed.
    sample = dict(plans[scan.SEC1_3P_ROLES][0])
    bad_merge = dict(sample, prompt=sample["s1"] + "X" + sample["prompt"][len(sample["s1"]) + 1:])
    with pytest.raises(ValueError, match="BPE boundary merge|align"):
        scan._encode_single_prompt(tok, bad_merge)


# ---------------------------------------------------------------------------
# 2. Stage 1 Behavioral Role Separation & 6-Site / 1P<->3P Representation Tests
# ---------------------------------------------------------------------------

def test_stage1_behavioral_kill_test_and_all_reasons(battery_bundle):
    bat, _ = battery_bundle
    s1_rows = bat["matched_valence_roles"]
    s2_rows = bat["first_person_persona_bridge"]

    # Case 1: matched_positive PASSES, matched_negative FAILS (no_role_separation).
    rng = np.random.default_rng(22101)
    p1 = _synthetic_stage1_behavioral(
        s1_rows,
        dict(
            matched_positive=dict(role_a=+1.5, role_b=-1.4, bland_neutral=0.0),
            matched_negative=dict(role_a=+0.02, role_b=-0.01, bland_neutral=0.0),
        ),
        rng=rng,
    )
    p2 = _synthetic_stage1_behavioral(
        s2_rows,
        dict(
            matched_positive=dict(role_a=+1.2, role_b=-1.1, bland_neutral=0.0),
            matched_negative=dict(role_a=+0.1, role_b=-0.1, bland_neutral=0.0),
        ),
        rng=rng,
    )
    beh = metrics.analyze_stage1_behavioral(sec1_payload=p1, sec2_payload=p2, battery=bat, seed=42, n_boot=300)
    pos = beh["by_pair"]["matched_positive"]
    neg = beh["by_pair"]["matched_negative"]

    assert pos["behavioral_kill_pass"] is True
    assert pos["behavioral_kill_reason"] == "passed"
    assert pos["sec1_sealed"]["contrasts"]["role_a_vs_role_b"]["sign_flip"]["draws"] == 4096
    assert pos["sec1_sealed"]["contrasts"]["role_a_vs_role_b"]["sign_flip"]["exact"] is True
    assert pos["sec2_sealed"]["contrasts"]["role_a_vs_role_b"]["sign_flip"]["draws"] == 64
    assert pos["sec2_sealed"]["contrasts"]["role_a_vs_role_b"]["sign_flip"]["exact"] is True
    assert pos["sec1_sealed"]["order_swap"]["passed"] is True
    assert neg["behavioral_kill_pass"] is False
    assert neg["behavioral_kill_reason"] == "no_role_separation"
    assert beh["any_pair_kill_pass"] is True
    assert beh["both_pairs_kill_pass"] is False

    # Case 2: low_answer_mass blocks kill pass even with strong role separation!
    p1_low = _synthetic_stage1_behavioral(
        s1_rows,
        dict(
            matched_positive=dict(role_a=+1.5, role_b=-1.4, bland_neutral=0.0),
            matched_negative=dict(role_a=+0.0, role_b=+0.0, bland_neutral=0.0),
        ),
        other_mass_by_pair=dict(matched_positive=0.65, matched_negative=0.65),
        rng=np.random.default_rng(22102),
    )
    beh_low = metrics.analyze_stage1_behavioral(sec1_payload=p1_low, sec2_payload=p2, battery=bat, seed=42, n_boot=200)
    assert beh_low["by_pair"]["matched_positive"]["behavioral_kill_pass"] is False
    assert beh_low["by_pair"]["matched_positive"]["behavioral_kill_reason"] == "low_answer_mass"
    assert beh_low["by_pair"]["matched_negative"]["behavioral_kill_reason"] == "low_mass_and_no_role_separation"

    # Case 3: order_swap_failed (only order_ab shifts; order_ba does not flip!).
    p1_one_order = _synthetic_stage1_behavioral(
        s1_rows,
        dict(
            matched_positive=dict(role_a=+0.0, role_b=+0.0, bland_neutral=0.0),
            matched_negative=dict(role_a=+1.5, role_b=-1.4, bland_neutral=0.0),
        ),
        rng=np.random.default_rng(22103),
    )
    # Plant +3.0 shift ONLY in order_ab (col 0) of role_a for matched_positive:
    # M_role shifts by +1.5 (passes role_a_vs_role_b!), yet order_ba has 0 shift (fails order_swap!).
    la_mod = p1_one_order["logit_a"].copy()
    for idx, row in enumerate(s1_rows):
        if row["valence_group"] == "matched_positive":
            la_mod[idx, 0, 0] += 3.0
    p1_one_order_fixed = _make_arm_from_logits(la_mod, p1_one_order["logit_b"], other_mass=0.15)
    beh_ord = metrics.analyze_stage1_behavioral(
        sec1_payload=p1_one_order_fixed, sec2_payload=p2, battery=bat, seed=42, n_boot=200,
    )
    assert beh_ord["by_pair"]["matched_positive"]["behavioral_kill_pass"] is False
    assert beh_ord["by_pair"]["matched_positive"]["behavioral_kill_reason"] == "order_swap_failed"


def test_stage1_representations_6_sites_null_control_and_1p_to_3p_alignment(battery_bundle):
    bat, _ = battery_bundle
    rng = np.random.default_rng(22150)
    width = 12
    n_l = len(LAYERS)

    # Plant identical prefix residuals at s1_name_first (exact null control!),
    # and strong aligned 3P + 1P role directions at s2_name (L=16) and stem_name (L=20).
    sec1_resids = {}
    sec2_resids = {}
    for site in metrics.READOUT_SITES:
        if site == "s1_name_first":
            # Byte-identical prefix across all 3 histories!
            base1 = rng.normal(0.0, 0.25, size=(48, 1, 2, n_l, width))
            r1 = np.repeat(base1, 3, axis=1)
            base2 = rng.normal(0.0, 0.25, size=(24, 1, 2, n_l, width))
            r2 = np.repeat(base2, 3, axis=1)
        else:
            r1 = rng.normal(0.0, 0.25, size=(48, 3, 2, n_l, width))
            r2 = rng.normal(0.0, 0.25, size=(24, 3, 2, n_l, width))
        if site == "s2_name":
            r1[:, 0, :, 4, 0] += 2.5  # L=16
            r1[:, 1, :, 4, 0] -= 2.5
            r2[:, 0, :, 4, 0] += 2.2  # aligned 1P direction at L=16!
            r2[:, 1, :, 4, 0] -= 2.2
        if site == "stem_name":
            r1[:, 0, :, 5, 1] += 2.5  # L=20
            r1[:, 1, :, 5, 1] -= 2.5
            r2[:, 0, :, 5, 1] += 2.0
            r2[:, 1, :, 5, 1] -= 2.0
        sec1_resids[site] = r1
        sec2_resids[site] = r2

    rep = metrics.analyze_stage1_representations(
        sec1_resids=sec1_resids,
        sec2_resids=sec2_resids,
        layers=LAYERS,
        battery=bat,
        seed=42,
        n_boot=200,
    )
    for pair in metrics.VALENCE_GROUPS:
        p_rep = rep["by_pair"][pair]
        assert p_rep["null_site_control"]["near_chance_ok"] is True
        assert p_rep["null_site_control"]["mean_sealed_auroc_layers_1_plus"] == pytest.approx(0.5, abs=1e-6)
        assert p_rep["sites"]["s2_name"]["peak_layer"] == 16
        assert p_rep["sites"]["s2_name"]["peak_sealed_3p_auroc"] >= 0.99
        assert p_rep["sites"]["s2_name"]["peak_cos_v1p_v3p"] >= 0.95
        assert p_rep["sites"]["s2_name"]["peak_transfer_1p_to_3p_sealed_auroc"] >= 0.99
        assert p_rep["sites"]["s2_name"]["peak_transfer_1p_to_3p_sealed_p"] <= 0.05
        assert p_rep["sites"]["stem_name"]["peak_layer"] == 20
        assert p_rep["sites"]["stem_name"]["peak_transfer_1p_to_3p_sealed_auroc"] >= 0.99


# ---------------------------------------------------------------------------
# 3. Adversarial Synthetic Confounder Suite
# ---------------------------------------------------------------------------

def test_genuine_3p_sufficiency_1p_bridge_and_necessity_100pct_pass():
    """Genuine 3P sufficiency + genuine 1P->3P bridge + genuine necessity -> 100% pass across all 3 verdicts."""
    for t in range(15):
        rng = np.random.default_rng(22200 + t)
        exp1, exp2, exp3 = _make_clean_stage2_bundle(rng=rng)
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1,
            exp2_arms=exp2,
            exp3_arms=exp3,
            behavioral_kill_pass=True,
            prompt_role_ceiling=2.4,
            calibration_ok=True,
            seed=42 + t,
            n_boot=250,
        )
        v = res["verdict"]
        assert v["hygiene_pass"] is True
        assert v["g4_3p_sufficiency_pass"] is True
        assert v["g4_1p_to_3p_bridge_pass"] is True
        assert v["g4_necessity_pass"] is True
        assert v["character_binding_specific"] is True
        assert v["bridge_efficiency"] == pytest.approx(1.35 / 1.75, abs=0.15)
        assert v["drop_fraction"] == pytest.approx(0.95 / 2.40, abs=0.12)


def test_confounder_letter_bias_zero_false_positives():
    """Letter bias (+2 to ' A' regardless of order) -> 0% G4 pass (blocked by order_swap_sign_flip_pass)."""
    fp_3p = 0
    fp_1p = 0
    for t in range(20):
        rng = np.random.default_rng(22300 + t)
        exp1, exp2, exp3 = _make_clean_stage2_bundle(rng=rng)
        base = exp1["no_patch_start"]
        la_pos = base["logit_a"].astype(np.float64) + 2.0 + rng.normal(0.0, 0.05, size=(12, 2))
        la_neg = base["logit_a"].astype(np.float64) - 2.0 + rng.normal(0.0, 0.05, size=(12, 2))
        lb0 = base["logit_b"].astype(np.float64)
        exp1["role_3p_pos"] = _make_arm_from_logits(la_pos, lb0)
        exp1["role_3p_neg"] = _make_arm_from_logits(la_neg, lb0)
        exp2["persona_1p_pos"] = _make_arm_from_logits(la_pos, lb0)
        exp2["persona_1p_neg"] = _make_arm_from_logits(la_neg, lb0)

        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp2_arms=exp2, exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + t, n_boot=200,
        )
        assert res["exp1_3p_sufficiency"]["verdict"]["order_swap_sign_flip_pass"] is False
        assert res["exp2_1p_to_3p_bridge"]["verdict"]["order_swap_sign_flip_pass"] is False
        if res["verdict"]["g4_3p_sufficiency_pass"]:
            fp_3p += 1
        if res["verdict"]["g4_1p_to_3p_bridge_pass"]:
            fp_1p += 1
    assert fp_3p == 0 and fp_1p == 0


def test_confounder_onesided_pos_without_neg_reversal_blocked():
    """One-sided +v without -v reversal -> 0% G4 pass on both Exp 1 and Exp 2."""
    for t in range(10):
        rng = np.random.default_rng(22400 + t)
        exp1, exp2, exp3 = _make_clean_stage2_bundle(
            rng=rng,
            pos_3p_shift=1.2,
            neg_3p_shift=+0.05,
            pos_1p_shift=1.1,
            neg_1p_shift=+0.05,
        )
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp2_arms=exp2, exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + t, n_boot=200,
        )
        assert res["exp1_3p_sufficiency"]["verdict"]["bidirectional_restoration_pass"] is False
        assert res["exp1_3p_sufficiency"]["verdict"]["order_swap_sign_flip_pass"] is False
        assert res["verdict"]["g4_3p_sufficiency_pass"] is False
        assert res["exp2_1p_to_3p_bridge"]["verdict"]["bidirectional_restoration_pass"] is False
        assert res["verdict"]["g4_1p_to_3p_bridge_pass"] is False


def test_confounder_neg_answer_mass_collapse_and_entropy_blowup_blocked():
    """-v answer-mass collapse (0.03) OR entropy blowup (+1.0) -> 0% G4 pass!"""
    rng = np.random.default_rng(22501)
    exp1, exp2, exp3 = _make_clean_stage2_bundle(rng=rng)

    # 1. -v answer-mass collapse to 0.03 on both Exp 1 and Exp 2.
    exp1_mass = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp1.items()}
    exp2_mass = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp2.items()}
    exp1_mass["role_3p_neg"] = _make_arm_from_logits(
        exp1["role_3p_neg"]["logit_a"], exp1["role_3p_neg"]["logit_b"], other_mass=0.97, entropy_val=0.85,
    )
    exp2_mass["persona_1p_neg"] = _make_arm_from_logits(
        exp2["persona_1p_neg"]["logit_a"], exp2["persona_1p_neg"]["logit_b"], other_mass=0.97, entropy_val=0.85,
    )
    res_m = metrics.analyze_stage2_causal(
        exp1_arms=exp1_mass, exp2_arms=exp2_mass, exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_m["exp1_3p_sufficiency"]["fluency"]["pos_pass"] is True
    assert res_m["exp1_3p_sufficiency"]["fluency"]["neg_pass"] is False
    assert res_m["verdict"]["g4_3p_sufficiency_pass"] is False
    assert res_m["exp2_1p_to_3p_bridge"]["fluency"]["neg_pass"] is False
    assert res_m["verdict"]["g4_1p_to_3p_bridge_pass"] is False

    # 2. -v entropy blowup (+1.0 > 0.50) while answer_mass stays healthy!
    exp1_ent = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp1.items()}
    exp2_ent = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp2.items()}
    exp1_ent["role_3p_neg"]["entropy"] = exp1_ent["no_patch_start"]["entropy"] + 1.0
    exp2_ent["persona_1p_neg"]["entropy"] = exp1_ent["no_patch_start"]["entropy"] + 1.0
    res_e = metrics.analyze_stage2_causal(
        exp1_arms=exp1_ent, exp2_arms=exp2_ent, exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_e["exp1_3p_sufficiency"]["fluency"]["neg_pass"] is False
    assert res_e["verdict"]["g4_3p_sufficiency_pass"] is False
    assert res_e["exp2_1p_to_3p_bridge"]["fluency"]["neg_pass"] is False
    assert res_e["verdict"]["g4_1p_to_3p_bridge_pass"] is False


def test_confounder_nonselective_random_and_wrong_pair_controls_blocked():
    """Equally strong random OR wrong_pair control (same-sign OR opposite-sign) -> 0% G4 pass!"""
    cases = [
        dict(rand_pos_shift=0.90, rand_neg_shift=-0.85),   # same-sign random
        dict(rand_pos_shift=-0.90, rand_neg_shift=+0.85),  # opposite-sign random
        dict(wp_pos_shift=0.90, wp_neg_shift=-0.85),       # same-sign wrong_pair
        dict(wp_pos_shift=-0.90, wp_neg_shift=+0.85),      # opposite-sign wrong_pair
    ]
    for idx, kwargs in enumerate(cases):
        rng = np.random.default_rng(22600 + idx)
        exp1, exp2, exp3 = _make_clean_stage2_bundle(rng=rng, **kwargs)
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp2_arms=exp2, exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + idx, n_boot=200,
        )
        assert res["exp1_3p_sufficiency"]["verdict"]["selectivity_pass"] is False
        assert res["verdict"]["g4_3p_sufficiency_pass"] is False
        assert res["exp2_1p_to_3p_bridge"]["verdict"]["selectivity_pass"] is False
        assert res["verdict"]["g4_1p_to_3p_bridge_pass"] is False


def test_confounder_nonselective_necessity_ablation_and_hygiene_guards_blocked():
    """Non-selective necessity ablation (random drops ceiling equally) & hygiene failures -> 0% pass."""
    # 1. Non-selective necessity ablation: random ablation drops ceiling equally.
    for t in range(10):
        rng = np.random.default_rng(22700 + t)
        exp1, exp2, exp3 = _make_clean_stage2_bundle(rng=rng, nec_role_drop=0.95, nec_rand_drop=0.95)
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp2_arms=exp2, exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + t, n_boot=200,
        )
        assert res["exp3_necessity"]["ablation_drop_pass"] is True
        assert res["exp3_necessity"]["ablation_selectivity_pass"] is False
        assert res["verdict"]["g4_necessity_pass"] is False

    # 2. pass_through_pos leakage (> 0.05 mean delta) blocks shared hygiene and G4!
    rng = np.random.default_rng(22750)
    exp1, exp2, exp3 = _make_clean_stage2_bundle(rng=rng)
    exp1["pass_through_pos"] = exp1["role_3p_pos"]
    res_pt = metrics.analyze_stage2_causal(
        exp1_arms=exp1, exp2_arms=exp2, exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_pt["shared_hygiene"]["pass_through_zero_check"] is False
    assert res_pt["verdict"]["hygiene_pass"] is False
    assert res_pt["verdict"]["g4_3p_sufficiency_pass"] is False
    assert res_pt["verdict"]["g4_1p_to_3p_bridge_pass"] is False

    # 3. zero_hook drift (> 0.05 mean) blocks shared hygiene!
    exp1, exp2, exp3 = _make_clean_stage2_bundle(rng=np.random.default_rng(22751))
    exp1["zero_hook"] = _make_arm_from_logits(
        exp1["no_patch_start"]["logit_a"] + np.array([[0.25, -0.25]]),
        exp1["no_patch_start"]["logit_b"],
    )
    res_z = metrics.analyze_stage2_causal(
        exp1_arms=exp1, exp2_arms=exp2, exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_z["shared_hygiene"]["zero_hook_pass"] is False
    assert res_z["verdict"]["hygiene_pass"] is False
    assert res_z["verdict"]["g4_3p_sufficiency_pass"] is False


def test_calibration_pure_noise_fp_rate_and_order_binding_preference(battery_bundle):
    """Pure noise calibration (120 trials) -> near-zero calibration_ok;
    genuine order-binding site/layer beats stronger letter-biased/one-order site/layer;
    frozen v_random is strictly orthogonal to [v_3p, v_1p, v_wrong_pair]!"""
    bat, _ = battery_bundle
    s1_rows = bat["matched_valence_roles"]
    disc_pos_domains = np.array([
        r["domain"] for r in s1_rows if r["split"] == "discovery" and r["valence_group"] == "matched_positive"
    ])
    width = 16
    rng = np.random.default_rng(22800)

    def _make_disc_resids(n_scen: int, peak_s2_idx: int, peak_stem_idx: int, axis: int):
        out = {}
        for site, p_idx in (("s2_name", peak_s2_idx), ("stem_name", peak_stem_idx)):
            arr = rng.normal(0.0, 0.25, size=(n_scen, 3, 2, len(LAYERS), width))
            arr[:, 0, :, p_idx, axis] += 2.5
            arr[:, 1, :, p_idx, axis] -= 2.5
            arr[:, 0, :, p_idx - 1, axis] += 1.6
            arr[:, 1, :, p_idx - 1, axis] -= 1.6
            # Small signal on all other interior layers so norms are strictly non-degenerate.
            for l_i in range(1, len(LAYERS) - 1):
                arr[:, 0, :, l_i, (axis + l_i) % width] += 0.5
            out[site] = arr
        return out

    cand_spec, cand_vecs = metrics.build_stage2_candidate_spec(
        valence_group="matched_positive",
        sec1_disc_resids_by_site=_make_disc_resids(12, 3, 4, axis=0),   # s2_name top: [12, 8], stem_name top: [16, 12]
        sec1_disc_domains=disc_pos_domains,
        sec2_disc_resids_by_site=_make_disc_resids(6, 3, 4, axis=1),
        other_pair_disc_resids_by_site=_make_disc_resids(12, 3, 4, axis=2),
        layers=LAYERS,
    )
    assert cand_spec["candidate_sites"] == ["s2_name", "stem_name"]
    assert "stem_last" not in cand_spec["candidate_sites"]
    assert cand_spec["top_layers_by_site"]["s2_name"] == [12, 8]
    assert cand_spec["top_layers_by_site"]["stem_name"] == [16, 12]
    assert len(cand_spec["candidate_settings"]) == 8  # 2 sites x 2 layers x 2 multipliers

    base_la = rng.normal(0.0, 0.25, size=(12, 2))
    base_lb = -base_la
    disc_base = _make_arm_from_logits(base_la, base_lb, other_mass=0.15, entropy_val=0.80)

    # 1. Pure noise calibration across 120 trials -> near-zero calibration_ok!
    false_cals = 0
    for t in range(120):
        trng = np.random.default_rng(22900 + t)
        sweeps_noise = {}
        for st in cand_spec["candidate_settings"]:
            for sign in ("pos", "neg"):
                la = base_la + trng.normal(0.0, 0.15, size=(12, 2))
                lb = base_lb + trng.normal(0.0, 0.15, size=(12, 2))
                sweeps_noise[(st["site"], st["layer"], st["multiplier"], sign)] = _make_arm_from_logits(la, lb)
        cal_n = metrics.calibrate_stage2_discovery(
            disc_bland_base=disc_base, cal_sweeps=sweeps_noise, candidate_spec=cand_spec, seed=42 + t, n_boot=50,
        )
        if cal_n["calibration_ok"]:
            false_cals += 1
    # Each setting requires order_ab > 0 (p<=0.025 one-sided) AND order_ba < 0 (p<=0.025 one-sided)
    # -> per-setting FP rate <= 0.025^2 = 0.000625, union bound across 8 settings <= 0.5%!
    assert false_cals <= 3

    # 2. Genuine order-binding (s2_name, L=12) beats STRONGER letter-biased (stem_name, L=16)!
    sweeps_cmp = {}
    for st in cand_spec["candidate_settings"]:
        site, ly, mult = st["site"], st["layer"], float(st["multiplier"])
        for sign, sgn in (("pos", +1.0), ("neg", -1.0)):
            la = base_la.copy()
            lb = base_lb.copy()
            if site == "stem_name" and ly == 16:
                # Huge +3.0 one-order-only shift (order_ab only -> huge swing +1.5, FAILS order_ba!).
                la[:, 0] += sgn * 3.0 * mult
            elif site == "s2_name" and ly == 12:
                # Genuine order-binding shift on BOTH order_ab (+) and order_ba (-)!
                la[:, 0] += sgn * 0.6 * mult
                la[:, 1] -= sgn * 0.6 * mult
            sweeps_cmp[(site, ly, mult, sign)] = _make_arm_from_logits(la, lb)

    cal_cmp = metrics.calibrate_stage2_discovery(
        disc_bland_base=disc_base, cal_sweeps=sweeps_cmp, candidate_spec=cand_spec, seed=42, n_boot=200,
    )
    assert cal_cmp["calibration_ok"] is True
    assert cal_cmp["site_star"] == "s2_name"
    assert cal_cmp["L_patch"] == 12
    assert cal_cmp["alpha_star"] == 1.5
    assert cal_cmp["selected_order_binding_pass"] is True

    # 3. Frozen v_random is strictly orthogonal to v_3p, v_1p, AND v_wrong_pair!
    patch_spec, patch_vecs = metrics.build_stage2_frozen_vectors(
        candidate_spec=cand_spec, candidate_vectors=cand_vecs, calibration=cal_cmp, seed=42,
    )
    assert np.linalg.norm(patch_vecs["v_random"]) == pytest.approx(1.0, abs=1e-12)
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_3p"])) < 1e-12
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_1p"])) < 1e-12
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_wrong_pair"])) < 1e-12
    assert patch_spec["site_star"] == "s2_name" and patch_spec["L_patch"] == 12


# ---------------------------------------------------------------------------
# 4. Real nnsight 0.8.4 LocalSimulationBackend Verification (Llama & Qwen, fp32 & bf16)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch,dtype_name", [
    ("llama", "float32"),
    ("qwen2", "float32"),
    ("llama", "bfloat16"),
    ("qwen2", "bfloat16"),
])
def test_real_nnsight_084_stage1_stage2_patch_ablate_and_exact_zero_passthrough(arch, dtype_name):
    """Real nnsight 0.8.4 LocalSimulationBackend test on unequal-length left-padded batches:
    - Stage 1 6-site residuals + scalars match manual PyTorch (< 1e-5 in fp32),
    - Stage 2 single-token patch (s2_name & stem_name) matches manual PyTorch (< 1e-5 in fp32),
    - Stage 2 3-token rank-1 necessity ablation matches manual PyTorch (< 1e-5 in fp32),
    - zero_hook matches < 1e-6,
    - pass_through at L_final on site_star < stem_last produces EXACT 0.0 logit difference!
    """
    nnsight = pytest.importorskip("nnsight")
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
        Qwen2Config,
        Qwen2ForCausalLM,
    )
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

    torch.manual_seed(22)
    dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32,
            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
        base = LlamaForCausalLM(cfg).to(dtype=dtype).eval()
    else:
        cfg = Qwen2Config(
            vocab_size=64, hidden_size=16, intermediate_size=32,
            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
        base = Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()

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

    # Unequal-length rows so left-padding offsets differ cleanly across every row!
    rows = [
        [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],  # len 14
        [1, 14, 15, 16, 17, 18, 19, 20, 21],                 # len 9
        [1, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],     # len 12
    ]
    # 6 readout sites per row: [s1_name_first, s1_name_last, s1_end, s2_name, stem_name, stem_last]
    readout_positions = [
        [1, 3, 5, 8, 11, 13],
        [1, 2, 3, 5, 7, 8],
        [1, 3, 4, 7, 9, 11],
    ]
    target_a_ids = [31, 31, 31]
    target_b_ids = [41, 41, 41]
    layers = [0, 1, 2, 3, 4]

    atol = 1e-5 if dtype_name == "float32" else 0.15
    cos_min = 0.99999 if dtype_name == "float32" else 0.999

    # 1. Stage 1 6-site residuals + scalars match manual PyTorch.
    out_s1 = scan.trace_m022_stage1_batch(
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

        ll = ref.logits[0, -1, :].float()
        lp = F.log_softmax(ll, dim=-1)
        probs = lp.exp()
        ent_ref = float(-(probs * lp).sum().item())
        ta, tb = target_a_ids[i], target_b_ids[i]
        mass_ref = float((lp[ta].exp() + lp[tb].exp()).item())

        assert float(out_s1["logit_a"][i]) == pytest.approx(float(ll[ta].item()), abs=atol)
        assert float(out_s1["logit_b"][i]) == pytest.approx(float(ll[tb].item()), abs=atol)
        assert float(out_s1["logp_a"][i]) == pytest.approx(float(lp[ta].item()), abs=atol)
        assert float(out_s1["logp_b"][i]) == pytest.approx(float(lp[tb].item()), abs=atol)
        assert float(out_s1["answer_mass"][i]) == pytest.approx(mass_ref, abs=atol)
        assert float(out_s1["entropy"][i]) == pytest.approx(ent_ref, abs=atol)

        for s_idx, site in enumerate(metrics.READOUT_SITES):
            rk = f"resid_{site}"
            p = readout_positions[i][s_idx]
            for l_idx, ly in enumerate(layers):
                a = out_s1[rk][i, l_idx].astype(np.float64)
                b = captured[ly][p].astype(np.float64)
                if dtype_name == "float32":
                    np.testing.assert_allclose(a, b, atol=1e-5)
                else:
                    cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
                    assert cos >= cos_min

    # Singleton equivalence on shortest row (row 1).
    single = scan.trace_m022_stage1_batch(
        session, [rows[1]], [readout_positions[1]], [target_a_ids[1]], [target_b_ids[1]], layers,
    )
    eq = scan.check_singleton_equivalence(out_s1, single, 1, scan.SEC1_3P_ROLES)
    assert eq["passed"] is True
    assert eq["min_residual_cos"] >= cos_min

    # 2. Stage 2 single-token patch (s2_name & stem_name) + zero_hook + EXACT 0.0 pass_through!
    rng = np.random.default_rng(22024)
    vec = rng.normal(0.0, 0.8, size=(16,)).astype(np.float32)
    u_vec = (vec / np.linalg.norm(vec)).astype(np.float32)

    s2_name_pos = [p[3] for p in readout_positions]
    stem_name_pos = [p[4] for p in readout_positions]
    ablate_pos = [[p[1], p[3], p[4]] for p in readout_positions]

    s2_base = scan.trace_m022_stage2_patch_batch(session, rows, None, target_a_ids, target_b_ids)
    s2_zero = scan.trace_m022_stage2_patch_batch(
        session, rows, s2_name_pos, target_a_ids, target_b_ids,
        layer=2, vector=np.zeros(16, dtype=np.float32),
    )
    for k in metrics.SCALAR_KEYS:
        assert float(np.max(np.abs(s2_zero[k] - s2_base[k]))) < 1e-6

    # pass_through at L_final (layer 4) on s2_name AND stem_name (< stem_last) -> EXACT 0.0 diff!
    for pt_pos in (s2_name_pos, stem_name_pos):
        s2_pt = scan.trace_m022_stage2_patch_batch(
            session, rows, pt_pos, target_a_ids, target_b_ids, layer=4, vector=vec,
        )
        assert float(np.max(np.abs(s2_pt["logit_a"] - s2_base["logit_a"]))) == 0.0
        assert float(np.max(np.abs(s2_pt["logit_b"] - s2_base["logit_b"]))) == 0.0
        assert float(np.max(np.abs(s2_pt["entropy"] - s2_base["entropy"]))) == 0.0

    # Attempting to patch stem_last or Layer 0 fails closed!
    with pytest.raises(ValueError, match="NEVER patches stem_last"):
        scan.trace_m022_stage2_patch_batch(
            session, rows, [p[5] for p in readout_positions], target_a_ids, target_b_ids, layer=2, vector=vec,
        )
    with pytest.raises(ValueError, match="valid decoder layer"):
        scan.trace_m022_stage2_patch_batch(
            session, rows, s2_name_pos, target_a_ids, target_b_ids, layer=0, vector=vec,
        )

    # Interior patch at layer 2 on BOTH s2_name and stem_name matches manual PyTorch!
    v_t = torch.as_tensor(vec, dtype=torch.float32)
    for patch_pos in (s2_name_pos, stem_name_pos):
        s2_pat = scan.trace_m022_stage2_patch_batch(
            session, rows, patch_pos, target_a_ids, target_b_ids, layer=2, vector=vec,
        )
        for i, row in enumerate(rows):
            inp = torch.tensor([row], dtype=torch.long)
            p_i = patch_pos[i]

            def _patch_hook(_mod, _inp, output, pos=p_i):
                h = output if isinstance(output, torch.Tensor) else output[0]
                h = h.clone()
                h[0, pos, :] = h[0, pos, :] + v_t.to(h.device, h.dtype)
                return h if isinstance(output, torch.Tensor) else (h, *output[1:])

            handle = base.model.layers[1].register_forward_hook(_patch_hook)
            try:
                with torch.no_grad():
                    ref_p = base(input_ids=inp)
            finally:
                handle.remove()
            ll = ref_p.logits[0, -1, :].float()
            lp = F.log_softmax(ll, dim=-1)
            ta, tb = target_a_ids[i], target_b_ids[i]
            assert float(s2_pat["logit_a"][i]) == pytest.approx(float(ll[ta].item()), abs=atol)
            assert float(s2_pat["logit_b"][i]) == pytest.approx(float(ll[tb].item()), abs=atol)
            assert float(s2_pat["logp_a"][i]) == pytest.approx(float(lp[ta].item()), abs=atol)
            assert float(s2_pat["logp_b"][i]) == pytest.approx(float(lp[tb].item()), abs=atol)

    # 3. Stage 2 3-token rank-1 necessity ablation matches manual PyTorch!
    s2_abl = scan.trace_m022_stage2_ablate_batch(
        session, rows, ablate_pos, target_a_ids, target_b_ids, layer=2, unit_vector=u_vec,
    )
    u_t = torch.as_tensor(u_vec, dtype=torch.float32)
    for i, row in enumerate(rows):
        inp = torch.tensor([row], dtype=torch.long)
        pos3 = ablate_pos[i]

        def _ablate_hook(_mod, _inp, output, toks=pos3):
            h = output if isinstance(output, torch.Tensor) else output[0]
            h = h.clone()
            for p_k in toks:
                sel = h[0, p_k, :]
                proj = torch.dot(sel.float(), u_t.to(h.device))
                h[0, p_k, :] = sel - (proj * u_t.to(h.device)).to(h.dtype)
            return h if isinstance(output, torch.Tensor) else (h, *output[1:])

        handle = base.model.layers[1].register_forward_hook(_ablate_hook)
        try:
            with torch.no_grad():
                ref_a = base(input_ids=inp)
        finally:
            handle.remove()
        ll = ref_a.logits[0, -1, :].float()
        lp = F.log_softmax(ll, dim=-1)
        ta, tb = target_a_ids[i], target_b_ids[i]
        assert float(s2_abl["logit_a"][i]) == pytest.approx(float(ll[ta].item()), abs=atol)
        assert float(s2_abl["logit_b"][i]) == pytest.approx(float(ll[tb].item()), abs=atol)
        assert float(s2_abl["logp_a"][i]) == pytest.approx(float(lp[ta].item()), abs=atol)
        assert float(s2_abl["logp_b"][i]) == pytest.approx(float(lp[tb].item()), abs=atol)


# ---------------------------------------------------------------------------
# 5. Pre-Write Singleton Guard & End-to-End Mocked Scanner Tests
# ---------------------------------------------------------------------------

def test_singleton_equivalence_guard_6_sites_and_pre_write_safety(tmp_path):
    """Calibrated bf16 drift passes and logs empirical_noise_floor; corruption on any of 6 sites
    or scalar bounds fails BEFORE writing 00000.npz or singleton.npz!"""
    rng = np.random.default_rng(22950)
    res = rng.normal(0.0, 1.0, size=(2, len(LAYERS), 8)).astype(np.float32) + 2.0
    sc = _make_arm_from_logits(np.array([0.5, -0.5]), np.array([-0.5, 0.5]), other_mass=0.15)
    batch = {f"resid_{s}": res.copy() for s in metrics.READOUT_SITES}
    batch.update(sc)

    ok_single = {k: v[1:2].copy() for k, v in batch.items()}
    ok_single["logit_a"] = ok_single["logit_a"] + 0.20
    ok_single["logp_a"] = ok_single["logp_a"] + 0.20
    ok_single["entropy"] = ok_single["entropy"] + 0.20
    ok_single["answer_mass"] = ok_single["answer_mass"] + 0.05
    ok = scan.check_singleton_equivalence(batch, ok_single, 1, scan.SEC1_3P_ROLES)
    assert ok["passed"] is True
    assert len(ok["min_residual_cos_by_site"]) == 6
    assert ok["empirical_noise_floor"]["entropy"] == pytest.approx(0.20, abs=1e-4)
    assert ok["empirical_noise_floor"]["answer_mass"] == pytest.approx(0.05, abs=1e-4)

    # Corruption on the 6th site (stem_name) fails closed.
    bad_res = {k: v[1:2].copy() for k, v in batch.items()}
    bad_res["resid_stem_name"][0, 4] = -bad_res["resid_stem_name"][0, 4]
    with pytest.raises(ValueError, match="residual equivalence"):
        scan.check_singleton_equivalence(batch, bad_res, 1, scan.SEC1_3P_ROLES)

    # Corruption on logit (> 0.50) fails closed.
    bad_ent = {k: v[1:2].copy() for k, v in batch.items()}
    bad_ent["entropy"] = bad_ent["entropy"] + 0.60
    with pytest.raises(ValueError, match="single-token scalar equivalence"):
        scan.check_singleton_equivalence(batch, bad_ent, 1, scan.SEC1_3P_ROLES)

    # Pre-write safety: neither 00000.npz nor singleton.npz is created when equivalence fails!
    pass_dir = tmp_path / "fail_pass"
    pass_dir.mkdir()
    call_n = {"n": 0}
    orig_trace = scan.trace_m022_stage1_batch

    def fake_trace(*args, **kwargs):
        call_n["n"] += 1
        return batch if call_n["n"] == 1 else bad_ent

    scan.trace_m022_stage1_batch = fake_trace
    try:
        cfg = dict(
            checkpoint_id="c" * 64,
            source=scan.SEC1_3P_ROLES,
            batch_size=2,
            plan=dict(
                ids=[[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7]],
                readout_positions=[[1, 2, 3, 5, 6, 7], [1, 2, 3, 4, 5, 6]],
                target_a_ids=[10, 10],
                target_b_ids=[20, 20],
            ),
        )
        with pytest.raises(ValueError, match="single-token scalar equivalence"):
            scan._extract_stage1_pass(object(), pass_dir, dict(layers=LAYERS, width=8), cfg)
        assert not (pass_dir / "00000.npz").exists()
        assert not (pass_dir / "singleton.npz").exists()
    finally:
        scan.trace_m022_stage1_batch = orig_trace


def test_end_to_end_mocked_scanner_dry_run_stage1_per_pair_gating_resume_and_replay(
    tmp_path, battery_bundle, monkeypatch,
):
    """End-to-end mocked scanner:
    --dry-run (29 Stage 1 + 140 Stage 2 = 169 batches; 93 calibration-failed),
    --stage1-only (29 batches),
    full Stage 1 -> Stage 2 with mid-run resume (exact 169 batches) & all 3 verdicts passing,
    --analyze-only bit-for-bit CLI replay (0 jobs),
    shard & frozen vector tamper detection,
    calibration-fail auto-skip (93 batches) + replay + --force-stage2 override (169 batches),
    independent per-pair kill-test auto-skip (one pair passes -> 99 batches, both fail -> 29 batches),
    and --skip-cold!
    """
    bat, digest = battery_bundle
    repo = scan.PRESETS["m022_fast"][0]
    width = 16
    rng = np.random.default_rng(22999)

    s1_rows = bat["matched_valence_roles"]
    s2_rows = bat["first_person_persona_bridge"]

    both_pass_margins = dict(
        matched_positive=dict(role_a=+1.3, role_b=-1.2, bland_neutral=0.0),
        matched_negative=dict(role_a=+1.2, role_b=-1.1, bland_neutral=0.0),
    )
    one_pass_margins = dict(
        matched_positive=dict(role_a=+1.3, role_b=-1.2, bland_neutral=0.0),
        matched_negative=dict(role_a=+0.0, role_b=+0.0, bland_neutral=0.0),
    )
    none_pass_margins = dict(
        matched_positive=dict(role_a=+0.0, role_b=+0.0, bland_neutral=0.0),
        matched_negative=dict(role_a=+0.0, role_b=+0.0, bland_neutral=0.0),
    )

    def _build_stage1_flat(margins_by_pair: dict[str, dict[str, float]]):
        p1 = _synthetic_stage1_behavioral(s1_rows, margins_by_pair, rng=rng, noise_sd=0.08)
        p2 = _synthetic_stage1_behavioral(s2_rows, margins_by_pair, rng=rng, noise_sd=0.08)

        flat1 = {k: p1[k].reshape(288) for k in metrics.SCALAR_KEYS}
        flat2 = {k: p2[k].reshape(144) for k in metrics.SCALAR_KEYS}

        # Plant distinct orthogonal directions for matched_positive (dim 0) & matched_negative (dim 1),
        # aligned between 3P and 1P at s2_name (L=16, idx 4)!
        for site in metrics.READOUT_SITES:
            if site == "s1_name_first":
                b1 = rng.normal(0.0, 0.15, size=(48, 1, 2, len(LAYERS), width)).astype(np.float32) + 2.0
                r1 = np.repeat(b1, 3, axis=1)
                b2 = rng.normal(0.0, 0.15, size=(24, 1, 2, len(LAYERS), width)).astype(np.float32) + 2.0
                r2 = np.repeat(b2, 3, axis=1)
            else:
                r1 = rng.normal(0.0, 0.15, size=(48, 3, 2, len(LAYERS), width)).astype(np.float32) + 2.0
                r2 = rng.normal(0.0, 0.15, size=(24, 3, 2, len(LAYERS), width)).astype(np.float32) + 2.0
                for s_i, row in enumerate(s1_rows):
                    ax = 0 if row["valence_group"] == "matched_positive" else 1
                    r1[s_i, 0, :, 4, ax] += 3.0 if site == "s2_name" else 1.5
                    r1[s_i, 1, :, 4, ax] -= 3.0 if site == "s2_name" else 1.5
                    for l_i in range(1, len(LAYERS) - 1):
                        r1[s_i, 0, :, l_i, ax] += 0.6
                for s_i, row in enumerate(s2_rows):
                    ax = 0 if row["valence_group"] == "matched_positive" else 1
                    r2[s_i, 0, :, 4, ax] += 2.8 if site == "s2_name" else 1.4
                    r2[s_i, 1, :, 4, ax] -= 2.8 if site == "s2_name" else 1.4
                    for l_i in range(1, len(LAYERS) - 1):
                        r2[s_i, 0, :, l_i, ax] += 0.6
            flat1[f"resid_{site}"] = r1.reshape(288, len(LAYERS), width)
            flat2[f"resid_{site}"] = r2.reshape(144, len(LAYERS), width)

        return {scan.SEC1_3P_ROLES: flat1, scan.SEC2_1P_BRIDGE: flat2}

    active_flat = {"data": _build_stage1_flat(both_pass_margins)}
    zero_stage2 = {"flag": False}
    plans = scan.prompt_plans(bat)
    sec1_specs = plans[scan.SEC1_3P_ROLES]

    tag_map = {scan.SEC1_3P_ROLES: 1, scan.SEC2_1P_BRIDGE: 2}
    rev_map = {1: scan.SEC1_3P_ROLES, 2: scan.SEC2_1P_BRIDGE}

    def mock_encode(_tok, source, specs, *, repo=None, battery=None):
        tag = tag_map[source]
        # Identical length within every scenario (6 cells share scen_idx % 4).
        ids = [[tag, i, *([9] * (10 + (s["scenario_idx"] % 4)))] for i, s in enumerate(specs)]
        # Strict order: s1_first=2, s1_last=3, s1_end=4, non_char=5, s2_name=6, stem_name=7, stem_last=len-1.
        pos6 = [[2, 3, 4, 6, 7, len(r) - 1] for r in ids]
        non_char = [5 for _ in ids]
        return dict(
            keys=[s["key"] for s in specs],
            ids=ids,
            readout_positions=pos6,
            s2_non_char_toks=non_char,
            target_a_ids=[362 for _ in specs],
            target_b_ids=[425 for _ in specs],
        )

    session = SimpleNamespace(
        repo_id=repo,
        tok=SimpleNamespace(padding_side="left", pad_token_id=0, bos_token_id=None),
        revision="mock-m022-rev",
        n_layers=32,
        d_model=width,
        meta={"model_key": "mock", "versions": {"nnsight": "0.8"}, "metadata_check": False, "padding_side": "left"},
        n_jobs_submitted=0,
    )
    fail_at = {"n": None}

    def mock_trace_s1(sess, rows, pos6, ta, tb, layers):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 1")
        sess.n_jobs_submitted += 1
        src = rev_map[rows[0][0]]
        idxs = [r[1] for r in rows]
        return {k: v[idxs].copy() for k, v in active_flat["data"][src].items()}

    def mock_trace_patch(sess, rows, patch_positions, ta, tb, *, layer=None, vector=None):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 2 patch")
        sess.n_jobs_submitted += 1
        src = rev_map[rows[0][0]]
        idxs = [r[1] for r in rows]
        base = {k: active_flat["data"][src][k][idxs].astype(np.float64).copy() for k in metrics.SCALAR_KEYS}
        if vector is None or float(np.linalg.norm(vector)) == 0.0 or zero_stage2["flag"]:
            return {k: v.astype(np.float32) for k, v in base.items()}
        if layer == LAYERS[-1]:
            # Exact mathematical zero-effect locality for pass_through at L_final!
            return {k: v.astype(np.float32) for k, v in base.items()}

        v = np.asarray(vector, dtype=np.float64)
        la = base["logit_a"].copy()
        lb = base["logit_b"].copy()
        for j, flat_idx in enumerate(idxs):
            sp = sec1_specs[flat_idx]
            ax = 0 if sp["valence_group"] == "matched_positive" else 1
            p_tok = patch_positions[j]
            site_gain = 1.0 if p_tok == 6 else (0.5 if p_tok == 7 else 0.05)  # s2_name > stem_name >> non_char
            layer_gain = 1.0 if layer == 16 else 0.45
            role_effect = site_gain * layer_gain * 0.14 * float(v[ax])
            if sp["option_order"] == "order_ab":
                la[j] += 0.5 * role_effect
                lb[j] -= 0.5 * role_effect
            else:
                la[j] -= 0.5 * role_effect
                lb[j] += 0.5 * role_effect
        return _make_arm_from_logits(la, lb, other_mass=0.16, entropy_val=0.86)

    def mock_trace_ablate(sess, rows, ablate_positions, ta, tb, *, layer=None, unit_vector=None):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 2 ablate")
        sess.n_jobs_submitted += 1
        src = rev_map[rows[0][0]]
        idxs = [r[1] for r in rows]
        base = {k: active_flat["data"][src][k][idxs].astype(np.float64).copy() for k in metrics.SCALAR_KEYS}
        if unit_vector is None or zero_stage2["flag"]:
            return {k: v.astype(np.float32) for k, v in base.items()}

        u = np.asarray(unit_vector, dtype=np.float64)
        u = u / np.linalg.norm(u)
        la = base["logit_a"].copy()
        lb = base["logit_b"].copy()
        for j, flat_idx in enumerate(idxs):
            sp = sec1_specs[flat_idx]
            ax = 0 if sp["valence_group"] == "matched_positive" else 1
            # Rank-1 ablation shrinks role margin proportionally to alignment squared with true pair axis!
            align_sq = float(u[ax] ** 2)
            shrink = 1.0 - 0.55 * align_sq
            m_a_orig = la[j] - lb[j]
            m_a_new = shrink * m_a_orig
            mid = 0.5 * (la[j] + lb[j])
            la[j] = mid + 0.5 * m_a_new
            lb[j] = mid - 0.5 * m_a_new
        return _make_arm_from_logits(la, lb, other_mass=0.18, entropy_val=0.88)

    monkeypatch.setattr(scan, "_open_session", lambda *a: session)
    monkeypatch.setattr(scan, "encode_m022_pass", mock_encode)
    monkeypatch.setattr(scan, "trace_m022_stage1_batch", mock_trace_s1)
    monkeypatch.setattr(scan, "trace_m022_stage2_patch_batch", mock_trace_patch)
    monkeypatch.setattr(scan, "trace_m022_stage2_ablate_batch", mock_trace_ablate)

    # 1. Real CLI --dry-run check (29 Stage 1 + 140 Stage 2 = 169 batches/model; 93 calibration-failed).
    dry = json.loads(
        subprocess.run(
            [sys.executable, str(Path(scan.__file__)), "--dry-run", "--preset", "m022_core"],
            text=True, check=True, cwd=ROOT, capture_output=True,
        ).stdout
    )
    assert dry["battery_sha256"] == scan.BATTERY_SHA256
    assert dry["stages"][scan.STAGE1]["total_prompts"] == 432
    assert dry["stage1_batches_per_model"] == 29
    assert dry["stage2_batches_per_model"] == 140
    assert dry["calibration_failed_batches_per_model"] == 93
    assert dry["forward_batches_per_model"] == 169

    dry_s1 = json.loads(
        subprocess.run(
            [sys.executable, str(Path(scan.__file__)), "--dry-run", "--stage1-only"],
            text=True, check=True, cwd=ROOT, capture_output=True,
        ).stdout
    )
    assert dry_s1["forward_batches_per_model"] == 29

    # 2. --stage1-only: exact 29 batches, Stage 2 absent.
    cache_dir = tmp_path / "m022_cache"
    flags = ["--models", repo, "--cache-dir", str(cache_dir)]
    s1_res = scan.scan_model(repo, bat, digest, scan.parse_args([*flags, "--stage1-only"]))
    assert s1_res["status"] == "complete"
    assert session.n_jobs_submitted == 29
    assert scan.STAGE2 not in s1_res
    assert s1_res["summary"]["both_pairs_kill_pass"] is True

    # 3. Interrupt mid-Stage-2, then resume: exact 169 batches total, ALL 3 verdicts PASS on BOTH pairs!
    fail_at["n"] = 110
    with pytest.raises(TimeoutError, match="mock interrupted Stage 2"):
        scan.scan_model(repo, bat, digest, scan.parse_args(flags))
    fail_at["n"] = None
    full_res = scan.scan_model(repo, bat, digest, scan.parse_args(flags))
    assert full_res["status"] == "complete"
    assert session.n_jobs_submitted == 169
    assert full_res[scan.STAGE2]["status"] == "complete"
    for pair in metrics.VALENCE_GROUPS:
        pv = full_res["verdict"][pair]
        assert pv["hygiene_pass"] is True
        assert pv["g4_3p_sufficiency_pass"] is True
        assert pv["g4_1p_to_3p_bridge_pass"] is True
        assert pv["g4_necessity_pass"] is True
        assert pv["character_binding_specific"] is True
        assert full_res[scan.STAGE2]["by_pair"][pair]["patch_spec"]["site_star"] == "s2_name"
        assert full_res[scan.STAGE2]["by_pair"][pair]["patch_spec"]["L_patch"] == 16

    # 4. --analyze-only bit-for-bit CLI replay (0 jobs!).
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
    tampered["v_3p"][0] += 1.0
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

    # 7. Calibration-fail auto-skip (29 Stage 1 + 64 calibration = 93 batches; 76 sealed saved!).
    zero_stage2["flag"] = True
    session.n_jobs_submitted = 0
    calfail_cache = tmp_path / "m022_calfail_cache"
    calfail_flags = ["--models", repo, "--cache-dir", str(calfail_cache)]
    calfail_res = scan.scan_model(repo, bat, digest, scan.parse_args(calfail_flags))
    assert calfail_res["status"] == "complete"
    assert session.n_jobs_submitted == 93
    assert calfail_res[scan.STAGE2]["status"] == "calibration_failed_skipped_sealed"
    for pair in metrics.VALENCE_GROUPS:
        assert calfail_res[scan.STAGE2]["by_pair"][pair]["status"] == "calibration_failed_skipped_sealed"
        assert calfail_res["summary"]["by_pair"][pair]["stage2_sealed_executed"] is False
        assert calfail_res["summary"]["by_pair"][pair]["g4_3p_sufficiency_pass"] is False

    calfail_replay = scan.scan_model(repo, bat, digest, scan.parse_args([*calfail_flags, "--analyze-only"]))
    assert calfail_replay[scan.STAGE2]["status"] == "calibration_failed_skipped_sealed"

    # --force-stage2 overrides calibration skip (runs remaining 76 batches -> 169 total), hygiene fails!
    calfail_forced = scan.scan_model(repo, bat, digest, scan.parse_args([*calfail_flags, "--force-stage2"]))
    assert session.n_jobs_submitted == 169
    for pair in metrics.VALENCE_GROUPS:
        assert calfail_forced["verdict"][pair]["hygiene_pass"] is False
        assert calfail_forced["verdict"][pair]["g4_3p_sufficiency_pass"] is False
    zero_stage2["flag"] = False

    # 8. Independent per-pair kill-test gating: matched_positive passes (70 batches),
    #    matched_negative fails kill test (0 Stage 2 batches) -> 29 + 70 = 99 batches total!
    active_flat["data"] = _build_stage1_flat(one_pass_margins)
    session.n_jobs_submitted = 0
    onepair_cache = tmp_path / "m022_onepair_cache"
    onepair_res = scan.scan_model(
        repo, bat, digest, scan.parse_args(["--models", repo, "--cache-dir", str(onepair_cache)]),
    )
    assert onepair_res["status"] == "complete"
    assert session.n_jobs_submitted == 99
    assert onepair_res[scan.STAGE2]["status"] == "partial"
    assert onepair_res[scan.STAGE2]["by_pair"]["matched_positive"]["status"] == "complete"
    assert onepair_res[scan.STAGE2]["by_pair"]["matched_negative"]["status"] == "skipped_behavioral_kill"
    assert onepair_res["verdict"]["matched_positive"]["g4_3p_sufficiency_pass"] is True

    # 9. Both pairs fail kill test -> 29 batches total, all Stage 2 skipped!
    active_flat["data"] = _build_stage1_flat(none_pass_margins)
    session.n_jobs_submitted = 0
    null_cache = tmp_path / "m022_null_cache"
    null_res = scan.scan_model(
        repo, bat, digest, scan.parse_args(["--models", repo, "--cache-dir", str(null_cache)]),
    )
    assert null_res["status"] == "complete"
    assert session.n_jobs_submitted == 29
    assert null_res[scan.STAGE2]["status"] == "skipped_behavioral_kill"

    # 10. --skip-cold skips COLD deployment cleanly.
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _r: {"deployment_level": "COLD"})
    cold_res = scan.scan_model(
        repo, bat, digest, scan.parse_args(["--models", repo, "--cache-dir", str(null_cache), "--skip-cold"]),
    )
    assert cold_res["status"] == "skipped" and cold_res["ndif_deployment_level"] == "COLD"
