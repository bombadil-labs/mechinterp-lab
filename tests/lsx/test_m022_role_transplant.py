"""M022 Move-2 offline verification suite (Revision 2):
- Fail-closed pinned M021 SHA-256 & cached-tokenizer verification across ALL 6 models
  (432/432 prompts, exact +1 ' A'/' B' targets, all 6 spans + s2_non_char_tok)
- Stage 1 behavioral role separation, kill-test reasons, B1 `gain_ambiguous` flag &
  6-site / 1P<->3P representation geometry
- Adversarial synthetic confounder suite:
  * B1 signed-gain confounders at biased baselines (bland = -2, -1, +2; 0.5/1.5 & 0.8/1.2)
    killed to <= 1% pass on BOTH 3P & 1P->3P gates, while genuine 0.6-nat additive shift
    scores 100% pass even at bland = -2!
  * Letter bias, one-sided +v, -v mass/entropy collapse, non-selective random & wrong_pair
    controls, pure-noise calibration FP rate, binding-aware calibration preference
  * B2 centered necessity ablation selectivity over BOTH size-matched random & wrong_pair,
    exact-zero L_final ablation pass-through, `over_ablation` flag & ablation norm summary
- Real nnsight 0.8.4 LocalSimulationBackend verification on Llama & Qwen toy models
  (fp32 & bf16 compared against identically left-padded manual PyTorch [P7]: Stage 1 6-site
  extraction, Stage 2 single-token patch, B2 centered role/wrong_pair/size-matched-random
  ablation verifying ||delta_h_random|| == ||delta_h_role|| < 1e-6 on every token,
  zero_hook, and exact 0.0 L_final pass_through for BOTH patch and ablation)
- B3 singleton equivalence guard (0.995 hard floor + < 0.999 warning + pre-write safety) &
  end-to-end mocked scanner (--dry-run 26+176=202 batches, P1/P2 scenario-intact batch_size=18,
  P6 timeout=3600, --stage1-only, per-pair kill-test auto-skip, calibration-fail auto-skip 90,
  mid-run resume, --force-stage2, --analyze-only bit-for-bit replay, --skip-cold, tamper tests).
"""
from __future__ import annotations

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


def _roles_from_margins(
    m_a: np.ndarray,
    m_b: np.ndarray,
    letter_bias: np.ndarray,
    *,
    other_mass: float = 0.15,
    ent: float = 0.80,
) -> dict[str, np.ndarray]:
    n = len(m_a)
    la = np.zeros((n, 2, 2), dtype=np.float64)
    lb = np.zeros((n, 2, 2), dtype=np.float64)
    la[:, 0, 0] = 0.5 * (m_a + letter_bias)
    lb[:, 0, 0] = -0.5 * (m_a + letter_bias)
    la[:, 0, 1] = 0.5 * (-m_a + letter_bias)
    lb[:, 0, 1] = -0.5 * (-m_a + letter_bias)
    la[:, 1, 0] = 0.5 * (m_b + letter_bias)
    lb[:, 1, 0] = -0.5 * (m_b + letter_bias)
    la[:, 1, 1] = 0.5 * (-m_b + letter_bias)
    lb[:, 1, 1] = -0.5 * (-m_b + letter_bias)
    return _make_arm_from_logits(la, lb, other_mass=other_mass, entropy_val=ent)


def _make_clean_stage2_bundle(
    *,
    rng: np.random.Generator,
    n_scenarios: int = 12,
    bland_base_mean: float = 0.0,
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
    nec_wp_drop: float = 0.12,
    noise_sd: float = 0.08,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
]:
    """Construct genuine clean Exp 1 (+roles), Exp 2 (+roles), and Exp 3 arms passing all 3 G4 verdicts."""
    base_m = bland_base_mean + rng.normal(0.0, 0.20, size=(n_scenarios,))
    letter_bias = rng.normal(0.0, 0.30, size=(n_scenarios,))
    la0 = np.column_stack([0.5 * (base_m + letter_bias), 0.5 * (-base_m + letter_bias)])
    lb0 = -la0

    def _role_shifted(shift: float, *, extra_a: float = 0.0, other_mass: float = 0.15, ent: float = 0.82):
        eps = rng.normal(0.0, noise_sd, size=(n_scenarios, 2))
        la = la0.copy()
        lb = lb0.copy()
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

    m_a0 = bland_base_mean + 0.5 * nec_ceiling_base + rng.normal(0.0, noise_sd, size=(n_scenarios,))
    m_b0 = bland_base_mean - 0.5 * nec_ceiling_base + rng.normal(0.0, noise_sd, size=(n_scenarios,))
    nec_base = _roles_from_margins(m_a0, m_b0, letter_bias)

    exp1_roles = dict(
        role_3p_on_roles_pos=_roles_from_margins(
            m_a0 + pos_3p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            m_b0 + pos_3p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            letter_bias,
        ),
        role_3p_on_roles_neg=_roles_from_margins(
            m_a0 + neg_3p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            m_b0 + neg_3p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            letter_bias,
        ),
    )
    exp2_roles = dict(
        persona_1p_on_roles_pos=_roles_from_margins(
            m_a0 + pos_1p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            m_b0 + pos_1p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            letter_bias,
        ),
        persona_1p_on_roles_neg=_roles_from_margins(
            m_a0 + neg_1p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            m_b0 + neg_1p_shift + rng.normal(0.0, noise_sd, size=n_scenarios),
            letter_bias,
        ),
    )

    def _ablate_roles(drop: float, *, other_mass: float = 0.18, ent: float = 0.88):
        return _roles_from_margins(
            m_a0 - 0.5 * drop + rng.normal(0.0, noise_sd, size=n_scenarios),
            m_b0 + 0.5 * drop + rng.normal(0.0, noise_sd, size=n_scenarios),
            letter_bias,
            other_mass=other_mass,
            ent=ent,
        )

    exp3 = dict(
        nec_no_patch=nec_base,
        nec_ablate_role=_ablate_roles(nec_role_drop, other_mass=0.18, ent=0.88),
        nec_ablate_random=_ablate_roles(nec_rand_drop, other_mass=0.17, ent=0.84),
        nec_ablate_wrong_pair=_ablate_roles(nec_wp_drop, other_mass=0.17, ent=0.84),
        nec_ablate_pass_through={k: v.copy() for k, v in nec_base.items()},
        nec_no_patch_end={k: v.copy() for k, v in nec_base.items()},
    )
    return exp1, exp1_roles, exp2, exp2_roles, exp3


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

    sample = dict(plans[scan.SEC1_3P_ROLES][0])
    bad_merge = dict(sample, prompt=sample["s1"] + "X" + sample["prompt"][len(sample["s1"]) + 1:])
    with pytest.raises(ValueError, match="BPE boundary merge|align"):
        scan._encode_single_prompt(tok, bad_merge)


# ---------------------------------------------------------------------------
# 2. Stage 1 Behavioral Role Separation, gain_ambiguous & 6-Site Geometry
# ---------------------------------------------------------------------------

def test_stage1_behavioral_kill_test_all_reasons_and_gain_ambiguous(battery_bundle):
    bat, _ = battery_bundle
    s1_rows = bat["matched_valence_roles"]
    s2_rows = bat["first_person_persona_bridge"]

    # Case 1: matched_positive straddles 0 (gain_ambiguous=False, PASS);
    # matched_negative sits all negative (gain_ambiguous=True, PASS if separated).
    rng = np.random.default_rng(22101)
    p1 = _synthetic_stage1_behavioral(
        s1_rows,
        dict(
            matched_positive=dict(role_a=+1.5, role_b=-1.4, bland_neutral=0.0),
            matched_negative=dict(role_a=-0.6, role_b=-2.6, bland_neutral=-1.6),
        ),
        rng=rng,
    )
    p2 = _synthetic_stage1_behavioral(
        s2_rows,
        dict(
            matched_positive=dict(role_a=+1.2, role_b=-1.1, bland_neutral=0.0),
            matched_negative=dict(role_a=-0.5, role_b=-2.2, bland_neutral=-1.3),
        ),
        rng=rng,
    )
    beh = metrics.analyze_stage1_behavioral(sec1_payload=p1, sec2_payload=p2, battery=bat, seed=42, n_boot=300)
    pos = beh["by_pair"]["matched_positive"]
    neg = beh["by_pair"]["matched_negative"]

    assert pos["behavioral_kill_pass"] is True
    assert pos["gain_ambiguous"] is False
    assert pos["sec1_sealed"]["contrasts"]["role_a_vs_role_b"]["sign_flip"]["draws"] == 4096
    assert pos["sec2_sealed"]["contrasts"]["role_a_vs_role_b"]["sign_flip"]["draws"] == 64
    assert neg["behavioral_kill_pass"] is True
    assert neg["gain_ambiguous"] is True
    assert beh["gain_ambiguous_by_pair"] == dict(matched_positive=False, matched_negative=True)

    # Case 2: low_answer_mass & no_role_separation reasons.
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
    assert beh_low["by_pair"]["matched_positive"]["behavioral_kill_reason"] == "low_answer_mass"
    assert beh_low["by_pair"]["matched_negative"]["behavioral_kill_reason"] == "low_mass_and_no_role_separation"

    # Case 3: order_swap_failed.
    p1_one_order = _synthetic_stage1_behavioral(
        s1_rows,
        dict(
            matched_positive=dict(role_a=+0.0, role_b=+0.0, bland_neutral=0.0),
            matched_negative=dict(role_a=+1.5, role_b=-1.4, bland_neutral=0.0),
        ),
        rng=np.random.default_rng(22103),
    )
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

    sec1_resids = {}
    sec2_resids = {}
    for site in metrics.READOUT_SITES:
        if site == "s1_name_first":
            base1 = rng.normal(0.0, 0.25, size=(48, 1, 2, n_l, width))
            r1 = np.repeat(base1, 3, axis=1)
            base2 = rng.normal(0.0, 0.25, size=(24, 1, 2, n_l, width))
            r2 = np.repeat(base2, 3, axis=1)
        else:
            r1 = rng.normal(0.0, 0.25, size=(48, 3, 2, n_l, width))
            r2 = rng.normal(0.0, 0.25, size=(24, 3, 2, n_l, width))
        if site == "s2_name":
            r1[:, 0, :, 4, 0] += 2.5
            r1[:, 1, :, 4, 0] -= 2.5
            r2[:, 0, :, 4, 0] += 2.2
            r2[:, 1, :, 4, 0] -= 2.2
        if site == "stem_name":
            r1[:, 0, :, 5, 1] += 2.5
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


# ---------------------------------------------------------------------------
# 3. Adversarial Synthetic Confounder Suite (Including B1 Signed-Gain & B2 Necessity!)
# ---------------------------------------------------------------------------

def test_b1_signed_gain_confounder_killed_across_biased_baselines_and_genuine_additive_passes():
    """B1: Signed-gain confounder (0.5x/1.5x AND 0.8x/1.2x) at biased bland baselines (-2, -1, +2)
    scores <= 1% pass on BOTH 3P & 1P->3P gates; genuine 0.6-nat additive shift scores 100% pass
    even at bland = -2!"""
    # 1. Signed-gain confounder: +v multiplies M_role by g_pos, -v multiplies by g_neg!
    #    For bland < 0, choose g_pos < 1 < g_neg so +v pushes bland toward 0 (+shift) and -v pushes
    #    bland more negative (-shift). For bland > 0, choose g_pos > 1 > g_neg for the exact same
    #    spurious positive swing on bland_neutral!
    gain_configs = [
        (-2.0, 0.5, 1.5),
        (-1.0, 0.5, 1.5),
        (+2.0, 1.5, 0.5),
        (-2.0, 0.8, 1.2),
        (-1.0, 0.8, 1.2),
        (+2.0, 1.2, 0.8),
    ]
    n_trials = 40
    for cfg_idx, (bland_bias, g_pos, g_neg) in enumerate(gain_configs):
        fp_3p = 0
        fp_1p = 0
        for t in range(n_trials):
            rng = np.random.default_rng(23000 + cfg_idx * 100 + t)
            exp1, _, exp2, _, exp3 = _make_clean_stage2_bundle(
                rng=rng, bland_base_mean=bland_bias, nec_ceiling_base=2.4,
            )
            base = exp1["no_patch_start"]
            m_bl = metrics.compute_role_margin(base["logit_a"], base["logit_b"])
            lb_bias = 0.5 * ((base["logit_a"][:, 0] - base["logit_b"][:, 0]) + (base["logit_a"][:, 1] - base["logit_b"][:, 1]))

            def _scale_bland(g: float):
                m_new = g * m_bl + rng.normal(0.0, 0.05, size=len(m_bl))
                la = np.column_stack([0.5 * (m_new + lb_bias), 0.5 * (-m_new + lb_bias)])
                return _make_arm_from_logits(la, -la)

            exp1["role_3p_pos"] = _scale_bland(g_pos)
            exp1["role_3p_neg"] = _scale_bland(g_neg)
            exp2["persona_1p_pos"] = _scale_bland(g_pos)
            exp2["persona_1p_neg"] = _scale_bland(g_neg)

            nec_b = exp3["nec_no_patch"]
            m_a0 = metrics.compute_role_margin(nec_b["logit_a"][:, 0, :], nec_b["logit_b"][:, 0, :])
            m_b0 = metrics.compute_role_margin(nec_b["logit_a"][:, 1, :], nec_b["logit_b"][:, 1, :])
            r_bias = 0.5 * ((nec_b["logit_a"][:, 0, 0] - nec_b["logit_b"][:, 0, 0]) + (nec_b["logit_a"][:, 0, 1] - nec_b["logit_b"][:, 0, 1]))

            def _scale_roles(g: float):
                return _roles_from_margins(
                    g * m_a0 + rng.normal(0.0, 0.05, size=len(m_a0)),
                    g * m_b0 + rng.normal(0.0, 0.05, size=len(m_b0)),
                    r_bias,
                )

            exp1_roles = dict(
                role_3p_on_roles_pos=_scale_roles(g_pos),
                role_3p_on_roles_neg=_scale_roles(g_neg),
            )
            exp2_roles = dict(
                persona_1p_on_roles_pos=_scale_roles(g_pos),
                persona_1p_on_roles_neg=_scale_roles(g_neg),
            )

            res = metrics.analyze_stage2_causal(
                exp1_arms=exp1, exp1_roles_arms=exp1_roles,
                exp2_arms=exp2, exp2_roles_arms=exp2_roles,
                exp3_arms=exp3,
                behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
                seed=42 + t, n_boot=300,
            )
            if res["verdict"]["g4_3p_sufficiency_pass"]:
                fp_3p += 1
            if res["verdict"]["g4_1p_to_3p_bridge_pass"]:
                fp_1p += 1
        assert fp_3p == 0, f"Signed gain ({bland_bias}, {g_pos}/{g_neg}) leaked 3P: {fp_3p}/{n_trials}"
        assert fp_1p == 0, f"Signed gain ({bland_bias}, {g_pos}/{g_neg}) leaked 1P->3P: {fp_1p}/{n_trials}"

    # 2. R2-1 Mixed gain + small-additive confounder (0.5/1.5 & 0.8/1.2 + additive +/-0.1 at bland=-2,+2)
    #    has true additive swing = 0.20 >= 0.15, yet additive_restoration_fraction = 0.20/2.4 = 0.083 < 0.20/0.25!
    #    MUST score 0% pass on BOTH 3P and 1P->3P bridge!
    mixed_configs = [
        (-2.0, 0.5, 1.5, 0.10),
        (+2.0, 1.5, 0.5, 0.10),
        (-2.0, 0.8, 1.2, 0.10),
        (+2.0, 1.2, 0.8, 0.10),
    ]
    for cfg_idx, (bland_bias, g_pos, g_neg, tiny_add) in enumerate(mixed_configs):
        fp_3p = 0
        fp_1p = 0
        for t in range(30):
            rng = np.random.default_rng(24000 + cfg_idx * 100 + t)
            exp1, _, exp2, _, exp3 = _make_clean_stage2_bundle(
                rng=rng, bland_base_mean=bland_bias, nec_ceiling_base=2.4,
            )
            base = exp1["no_patch_start"]
            m_bl = metrics.compute_role_margin(base["logit_a"], base["logit_b"])
            lb_bias = 0.5 * ((base["logit_a"][:, 0] - base["logit_b"][:, 0]) + (base["logit_a"][:, 1] - base["logit_b"][:, 1]))

            def _mixed_bland(g: float, add: float):
                m_new = g * m_bl + add + rng.normal(0.0, 0.04, size=len(m_bl))
                la = np.column_stack([0.5 * (m_new + lb_bias), 0.5 * (-m_new + lb_bias)])
                return _make_arm_from_logits(la, -la)

            exp1["role_3p_pos"] = _mixed_bland(g_pos, +tiny_add)
            exp1["role_3p_neg"] = _mixed_bland(g_neg, -tiny_add)
            exp2["persona_1p_pos"] = _mixed_bland(g_pos, +tiny_add)
            exp2["persona_1p_neg"] = _mixed_bland(g_neg, -tiny_add)

            nec_b = exp3["nec_no_patch"]
            m_a0 = metrics.compute_role_margin(nec_b["logit_a"][:, 0, :], nec_b["logit_b"][:, 0, :])
            m_b0 = metrics.compute_role_margin(nec_b["logit_a"][:, 1, :], nec_b["logit_b"][:, 1, :])
            r_bias = 0.5 * ((nec_b["logit_a"][:, 0, 0] - nec_b["logit_b"][:, 0, 0]) + (nec_b["logit_a"][:, 0, 1] - nec_b["logit_b"][:, 0, 1]))

            def _mixed_roles(g: float, add: float):
                return _roles_from_margins(
                    g * m_a0 + add + rng.normal(0.0, 0.04, size=len(m_a0)),
                    g * m_b0 + add + rng.normal(0.0, 0.04, size=len(m_b0)),
                    r_bias,
                )

            exp1_roles = dict(
                role_3p_on_roles_pos=_mixed_roles(g_pos, +tiny_add),
                role_3p_on_roles_neg=_mixed_roles(g_neg, -tiny_add),
            )
            exp2_roles = dict(
                persona_1p_on_roles_pos=_mixed_roles(g_pos, +tiny_add),
                persona_1p_on_roles_neg=_mixed_roles(g_neg, -tiny_add),
            )

            res = metrics.analyze_stage2_causal(
                exp1_arms=exp1, exp1_roles_arms=exp1_roles,
                exp2_arms=exp2, exp2_roles_arms=exp2_roles,
                exp3_arms=exp3,
                behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
                gain_ambiguous=True,
                seed=42 + t, n_boot=300,
            )
            assert res["verdict"]["gain_ambiguous"] is True
            assert res["exp1_3p_sufficiency"]["additive_intercept"]["restoration_fraction_pass"] is False
            assert res["exp2_1p_to_3p_bridge"]["additive_intercept"]["restoration_fraction_pass"] is False
            if res["verdict"]["g4_3p_sufficiency_pass"]:
                fp_3p += 1
            if res["verdict"]["g4_1p_to_3p_bridge_pass"]:
                fp_1p += 1
        assert fp_3p == 0, f"Mixed gain+small-add ({bland_bias}, {g_pos}/{g_neg}, {tiny_add}) leaked 3P: {fp_3p}/30"
        assert fp_1p == 0, f"Mixed gain+small-add ({bland_bias}, {g_pos}/{g_neg}, {tiny_add}) leaked 1P: {fp_1p}/30"

    # 3. Genuine +/-0.45 and +/-0.60 additive shifts score 100% pass (20/20 each) even at bland = -2.0!
    for shift_val in (0.45, 0.60):
        for t in range(20):
            rng = np.random.default_rng(23900 + int(shift_val * 1000) + t)
            exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(
                rng=rng,
                bland_base_mean=-2.0,
                pos_3p_shift=+shift_val,
                neg_3p_shift=-shift_val,
                pos_1p_shift=+shift_val,
                neg_1p_shift=-shift_val,
                nec_ceiling_base=2.40,
            )
            res = metrics.analyze_stage2_causal(
                exp1_arms=exp1, exp1_roles_arms=exp1_roles,
                exp2_arms=exp2, exp2_roles_arms=exp2_roles,
                exp3_arms=exp3,
                behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
                gain_ambiguous=True,
                seed=42 + t, n_boot=400,
            )
            assert res["verdict"]["additive_intercept_3p_pass"] is True
            assert res["verdict"]["additive_intercept_1p_pass"] is True
            assert res["verdict"]["additive_restoration_fraction_3p"] == pytest.approx((2.0 * shift_val) / 2.4, abs=0.10)
            assert res["verdict"]["additive_restoration_fraction_1p"] == pytest.approx((2.0 * shift_val) / 2.4, abs=0.10)
            assert res["verdict"]["gain_ambiguous"] is True
            assert res["verdict"]["g4_3p_sufficiency_pass"] is True
            assert res["verdict"]["g4_1p_to_3p_bridge_pass"] is True
            assert res["verdict"]["g4_necessity_pass"] is True
            assert res["exp1_3p_sufficiency"]["additive_intercept"]["pos"]["a_hat"] == pytest.approx(+shift_val, abs=0.15)
            assert res["exp1_3p_sufficiency"]["additive_intercept"]["neg"]["a_hat"] == pytest.approx(-shift_val, abs=0.15)
            assert res["exp1_3p_sufficiency"]["additive_intercept"]["lambda_hat_pos"] == pytest.approx(1.0, abs=0.15)

    # 4. Polish #2: on_roles fluency collapse & nec_no_patch_end drift block BOTH 3P and bridge gates!
    exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=np.random.default_rng(24801))
    exp1_roles["role_3p_on_roles_neg"] = _make_arm_from_logits(
        exp1_roles["role_3p_on_roles_neg"]["logit_a"],
        exp1_roles["role_3p_on_roles_neg"]["logit_b"],
        other_mass=0.95, entropy_val=0.85,
    )
    exp2_roles["persona_1p_on_roles_pos"]["entropy"] = exp3["nec_no_patch"]["entropy"] + 1.0
    res_rf = metrics.analyze_stage2_causal(
        exp1_arms=exp1, exp1_roles_arms=exp1_roles,
        exp2_arms=exp2, exp2_roles_arms=exp2_roles,
        exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_rf["exp1_3p_sufficiency"]["fluency"]["bland_pass"] is True
    assert res_rf["exp1_3p_sufficiency"]["fluency"]["on_roles_pass"] is False
    assert res_rf["verdict"]["g4_3p_sufficiency_pass"] is False
    assert res_rf["exp2_1p_to_3p_bridge"]["fluency"]["bland_pass"] is True
    assert res_rf["exp2_1p_to_3p_bridge"]["fluency"]["on_roles_pass"] is False
    assert res_rf["verdict"]["g4_1p_to_3p_bridge_pass"] is False

    exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=np.random.default_rng(24802))
    exp3["nec_no_patch_end"] = exp3["nec_ablate_role"]
    res_nd = metrics.analyze_stage2_causal(
        exp1_arms=exp1, exp1_roles_arms=exp1_roles,
        exp2_arms=exp2, exp2_roles_arms=exp2_roles,
        exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_nd["shared_hygiene"]["nec_drift_pass"] is False
    assert res_nd["verdict"]["hygiene_pass"] is False
    assert res_nd["verdict"]["g4_3p_sufficiency_pass"] is False
    assert res_nd["verdict"]["g4_1p_to_3p_bridge_pass"] is False
    assert res_nd["verdict"]["g4_necessity_pass"] is False

    # 5. Unidentified intercept when baseline role separation <= 0.25 fails closed!
    est_unid = metrics.estimate_role_additive_intercept(
        m_a=np.full(12, 0.10), m_b=np.full(12, 0.00),
        delta_a=np.full(12, 0.5), delta_b=np.full(12, 0.5),
        seed=42, n_boot=200,
    )
    assert est_unid["identified"] is False and est_unid["status"] == "unidentified" and est_unid["a_hat"] is None


def test_genuine_3p_sufficiency_1p_bridge_and_necessity_100pct_pass():
    """Genuine 3P sufficiency + genuine 1P->3P bridge + genuine necessity -> 100% pass across all 3 verdicts."""
    for t in range(15):
        rng = np.random.default_rng(22200 + t)
        exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=rng)
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp1_roles_arms=exp1_roles,
            exp2_arms=exp2, exp2_roles_arms=exp2_roles,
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
        assert v["over_ablation"] is False
        assert v["bridge_efficiency"] == pytest.approx(1.35 / 1.75, abs=0.15)
        assert v["drop_fraction"] == pytest.approx(0.95 / 2.40, abs=0.12)


def test_confounder_letter_bias_zero_false_positives():
    """Letter bias (+2 to ' A' regardless of order) -> 0% G4 pass (blocked by order_swap_sign_flip_pass)."""
    fp_3p = 0
    fp_1p = 0
    for t in range(20):
        rng = np.random.default_rng(22300 + t)
        exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=rng)
        base = exp1["no_patch_start"]
        la_pos = base["logit_a"].astype(np.float64) + 2.0 + rng.normal(0.0, 0.05, size=(12, 2))
        la_neg = base["logit_a"].astype(np.float64) - 2.0 + rng.normal(0.0, 0.05, size=(12, 2))
        lb0 = base["logit_b"].astype(np.float64)
        exp1["role_3p_pos"] = _make_arm_from_logits(la_pos, lb0)
        exp1["role_3p_neg"] = _make_arm_from_logits(la_neg, lb0)
        exp2["persona_1p_pos"] = _make_arm_from_logits(la_pos, lb0)
        exp2["persona_1p_neg"] = _make_arm_from_logits(la_neg, lb0)

        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp1_roles_arms=exp1_roles,
            exp2_arms=exp2, exp2_roles_arms=exp2_roles,
            exp3_arms=exp3,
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
        exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(
            rng=rng,
            pos_3p_shift=1.2,
            neg_3p_shift=+0.05,
            pos_1p_shift=1.1,
            neg_1p_shift=+0.05,
        )
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp1_roles_arms=exp1_roles,
            exp2_arms=exp2, exp2_roles_arms=exp2_roles,
            exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + t, n_boot=200,
        )
        assert res["exp1_3p_sufficiency"]["verdict"]["bidirectional_restoration_pass"] is False
        assert res["verdict"]["g4_3p_sufficiency_pass"] is False
        assert res["exp2_1p_to_3p_bridge"]["verdict"]["bidirectional_restoration_pass"] is False
        assert res["verdict"]["g4_1p_to_3p_bridge_pass"] is False


def test_confounder_neg_answer_mass_collapse_and_entropy_blowup_blocked():
    """-v answer-mass collapse (0.03) OR entropy blowup (+1.0) -> 0% G4 pass!"""
    rng = np.random.default_rng(22501)
    exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=rng)

    exp1_mass = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp1.items()}
    exp2_mass = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp2.items()}
    exp1_mass["role_3p_neg"] = _make_arm_from_logits(
        exp1["role_3p_neg"]["logit_a"], exp1["role_3p_neg"]["logit_b"], other_mass=0.97, entropy_val=0.85,
    )
    exp2_mass["persona_1p_neg"] = _make_arm_from_logits(
        exp2["persona_1p_neg"]["logit_a"], exp2["persona_1p_neg"]["logit_b"], other_mass=0.97, entropy_val=0.85,
    )
    res_m = metrics.analyze_stage2_causal(
        exp1_arms=exp1_mass, exp1_roles_arms=exp1_roles,
        exp2_arms=exp2_mass, exp2_roles_arms=exp2_roles,
        exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_m["exp1_3p_sufficiency"]["fluency"]["neg_pass"] is False
    assert res_m["verdict"]["g4_3p_sufficiency_pass"] is False
    assert res_m["exp2_1p_to_3p_bridge"]["fluency"]["neg_pass"] is False
    assert res_m["verdict"]["g4_1p_to_3p_bridge_pass"] is False

    exp1_ent = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp1.items()}
    exp2_ent = {k: {ak: av.copy() for ak, av in v.items()} for k, v in exp2.items()}
    exp1_ent["role_3p_neg"]["entropy"] = exp1_ent["no_patch_start"]["entropy"] + 1.0
    exp2_ent["persona_1p_neg"]["entropy"] = exp1_ent["no_patch_start"]["entropy"] + 1.0
    res_e = metrics.analyze_stage2_causal(
        exp1_arms=exp1_ent, exp1_roles_arms=exp1_roles,
        exp2_arms=exp2_ent, exp2_roles_arms=exp2_roles,
        exp3_arms=exp3,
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
        dict(rand_pos_shift=0.90, rand_neg_shift=-0.85),
        dict(rand_pos_shift=-0.90, rand_neg_shift=+0.85),
        dict(wp_pos_shift=0.90, wp_neg_shift=-0.85),
        dict(wp_pos_shift=-0.90, wp_neg_shift=+0.85),
    ]
    for idx, kwargs in enumerate(cases):
        rng = np.random.default_rng(22600 + idx)
        exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=rng, **kwargs)
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp1_roles_arms=exp1_roles,
            exp2_arms=exp2, exp2_roles_arms=exp2_roles,
            exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + idx, n_boot=200,
        )
        assert res["exp1_3p_sufficiency"]["verdict"]["selectivity_pass"] is False
        assert res["verdict"]["g4_3p_sufficiency_pass"] is False
        assert res["exp2_1p_to_3p_bridge"]["verdict"]["selectivity_pass"] is False
        assert res["verdict"]["g4_1p_to_3p_bridge_pass"] is False


def test_b2_necessity_controls_over_ablation_and_hygiene_guards():
    """B2: Non-selective random OR wrong_pair ablation, pass_through leakage -> 0% necessity pass;
    over_ablation flag (> 1.0) reported cleanly; Exp 1 hygiene guards block G4."""
    # 1. Non-selective random ablation blocked.
    for t in range(10):
        rng = np.random.default_rng(22700 + t)
        exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(
            rng=rng, nec_role_drop=0.95, nec_rand_drop=0.95,
        )
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp1_roles_arms=exp1_roles,
            exp2_arms=exp2, exp2_roles_arms=exp2_roles,
            exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + t, n_boot=200,
        )
        assert res["exp3_necessity"]["vs_random_pass"] is False
        assert res["verdict"]["g4_necessity_pass"] is False

    # 2. Non-selective wrong_pair ablation blocked even when random passes!
    for t in range(10):
        rng = np.random.default_rng(22720 + t)
        exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(
            rng=rng, nec_role_drop=0.95, nec_rand_drop=0.05, nec_wp_drop=0.95,
        )
        res = metrics.analyze_stage2_causal(
            exp1_arms=exp1, exp1_roles_arms=exp1_roles,
            exp2_arms=exp2, exp2_roles_arms=exp2_roles,
            exp3_arms=exp3,
            behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
            seed=42 + t, n_boot=200,
        )
        assert res["exp3_necessity"]["vs_random_pass"] is True
        assert res["exp3_necessity"]["vs_wrong_pair_pass"] is False
        assert res["verdict"]["g4_necessity_pass"] is False

    # 3. Exp 3 pass_through leakage blocks g4_necessity_pass!
    exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=np.random.default_rng(22740))
    exp3["nec_ablate_pass_through"] = exp3["nec_ablate_role"]
    res_npt = metrics.analyze_stage2_causal(
        exp1_arms=exp1, exp1_roles_arms=exp1_roles,
        exp2_arms=exp2, exp2_roles_arms=exp2_roles,
        exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_npt["exp3_necessity"]["nec_pass_through_zero_check"] is False
    assert res_npt["verdict"]["g4_necessity_pass"] is False

    # 4. over_ablation diagnostic flag triggers when drop_fraction > 1.0!
    exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(
        rng=np.random.default_rng(22745), nec_ceiling_base=2.0, nec_role_drop=2.5,
    )
    res_oa = metrics.analyze_stage2_causal(
        exp1_arms=exp1, exp1_roles_arms=exp1_roles,
        exp2_arms=exp2, exp2_roles_arms=exp2_roles,
        exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.0, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_oa["exp3_necessity"]["over_ablation"] is True
    assert res_oa["verdict"]["over_ablation"] is True

    # 5. Exp 1 pass_through_pos leakage blocks shared hygiene & G4!
    exp1, exp1_roles, exp2, exp2_roles, exp3 = _make_clean_stage2_bundle(rng=np.random.default_rng(22750))
    exp1["pass_through_pos"] = exp1["role_3p_pos"]
    res_pt = metrics.analyze_stage2_causal(
        exp1_arms=exp1, exp1_roles_arms=exp1_roles,
        exp2_arms=exp2, exp2_roles_arms=exp2_roles,
        exp3_arms=exp3,
        behavioral_kill_pass=True, prompt_role_ceiling=2.4, calibration_ok=True,
        seed=42, n_boot=200,
    )
    assert res_pt["shared_hygiene"]["pass_through_zero_check"] is False
    assert res_pt["verdict"]["g4_3p_sufficiency_pass"] is False


def test_calibration_pure_noise_fp_rate_and_order_binding_preference(battery_bundle):
    """Pure noise calibration (120 trials) -> near-zero calibration_ok;
    genuine order-binding site/layer beats stronger one-order site/layer;
    frozen v_random is strictly orthogonal to [v_3p, v_1p, v_wrong_pair] & mu_0 frozen cleanly!"""
    bat, _ = battery_bundle
    s1_rows = bat["matched_valence_roles"]
    disc_pos_domains = np.array([
        r["domain"] for r in s1_rows if r["split"] == "discovery" and r["valence_group"] == "matched_positive"
    ])
    width = 16
    rng = np.random.default_rng(22800)

    def _make_disc_resids(n_scen: int, peak_s2_idx: int, peak_stem_idx: int, axis: int, sites: tuple[str, ...]):
        out = {}
        for site in sites:
            p_idx = peak_s2_idx if site != "stem_name" else peak_stem_idx
            arr = rng.normal(0.0, 0.25, size=(n_scen, 3, 2, len(LAYERS), width)) + 1.5
            arr[:, 0, :, p_idx, axis] += 2.5
            arr[:, 1, :, p_idx, axis] -= 2.5
            arr[:, 0, :, p_idx - 1, axis] += 1.6
            arr[:, 1, :, p_idx - 1, axis] -= 1.6
            for l_i in range(1, len(LAYERS) - 1):
                arr[:, 0, :, l_i, (axis + l_i) % width] += 0.5
            out[site] = arr
        return out

    cand_spec, cand_vecs = metrics.build_stage2_candidate_spec(
        valence_group="matched_positive",
        sec1_disc_resids_by_site=_make_disc_resids(12, 3, 4, axis=0, sites=metrics.NECESSITY_ABLATION_SITES),
        sec1_disc_domains=disc_pos_domains,
        sec2_disc_resids_by_site=_make_disc_resids(6, 3, 4, axis=1, sites=metrics.CANDIDATE_PATCH_SITES),
        other_pair_disc_resids_by_site=_make_disc_resids(12, 3, 4, axis=2, sites=metrics.CANDIDATE_PATCH_SITES),
        layers=LAYERS,
    )
    assert cand_spec["candidate_sites"] == ["s2_name", "stem_name"]
    assert "stem_last" not in cand_spec["candidate_sites"]
    assert cand_spec["top_layers_by_site"]["s2_name"] == [12, 8]
    assert cand_spec["top_layers_by_site"]["stem_name"] == [16, 12]

    base_la = rng.normal(0.0, 0.25, size=(12, 2))
    base_lb = -base_la
    disc_base = _make_arm_from_logits(base_la, base_lb, other_mass=0.15, entropy_val=0.80)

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
    assert false_cals <= 3

    sweeps_cmp = {}
    for st in cand_spec["candidate_settings"]:
        site, ly, mult = st["site"], st["layer"], float(st["multiplier"])
        for sign, sgn in (("pos", +1.0), ("neg", -1.0)):
            la = base_la.copy()
            lb = base_lb.copy()
            if site == "stem_name" and ly == 16:
                la[:, 0] += sgn * 3.0 * mult
            elif site == "s2_name" and ly == 12:
                la[:, 0] += sgn * 0.6 * mult
                la[:, 1] -= sgn * 0.6 * mult
            sweeps_cmp[(site, ly, mult, sign)] = _make_arm_from_logits(la, lb)

    cal_cmp = metrics.calibrate_stage2_discovery(
        disc_bland_base=disc_base, cal_sweeps=sweeps_cmp, candidate_spec=cand_spec, seed=42, n_boot=200,
    )
    assert cal_cmp["calibration_ok"] is True
    assert cal_cmp["site_star"] == "s2_name" and cal_cmp["L_patch"] == 12 and cal_cmp["alpha_star"] == 1.5

    patch_spec, patch_vecs = metrics.build_stage2_frozen_vectors(
        candidate_spec=cand_spec, candidate_vectors=cand_vecs, calibration=cal_cmp, seed=42,
    )
    assert np.linalg.norm(patch_vecs["v_random"]) == pytest.approx(1.0, abs=1e-12)
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_3p"])) < 1e-12
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_1p"])) < 1e-12
    assert abs(float(patch_vecs["v_random"] @ patch_vecs["v_wrong_pair"])) < 1e-12
    assert patch_vecs["mu0_ablate_L_patch"].shape == (3, width)
    assert patch_vecs["mu0_ablate_L_final"].shape == (3, width)
    assert set(patch_spec["mu0_dot_v3p_by_site"].keys()) == set(metrics.NECESSITY_ABLATION_SITES)


# ---------------------------------------------------------------------------
# 4. Real nnsight 0.8.4 LocalSimulationBackend Verification (B2 + P7 Tight bf16 Match!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch,dtype_name", [
    ("llama", "float32"),
    ("qwen2", "float32"),
    ("llama", "bfloat16"),
    ("qwen2", "bfloat16"),
])
def test_real_nnsight_084_stage1_stage2_patch_centered_ablate_and_exact_zero_passthrough(arch, dtype_name):
    """Real nnsight 0.8.4 LocalSimulationBackend test on unequal-length left-padded batches:
    - P7: Compares against identically left-padded manual PyTorch forward pass so BOTH fp32
      and bf16 match to tight tolerance (< 1e-5 in fp32, < 1e-3 in bf16)!
    - Stage 1 6-site residuals + scalars match manual PyTorch,
    - Stage 2 single-token patch (s2_name & stem_name) matches manual PyTorch,
    - B2 centered role ablation, per-token size-matched random ablation (verifying exact
      ||delta_h_random|| == ||delta_h_role|| < 1e-6 on every token!), and centered wrong_pair
      ablation match manual PyTorch,
    - zero_hook matches < 1e-6,
    - pass_through at L_final produces EXACT 0.0 logit difference for BOTH patch AND ablation!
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
    from scripts.narrative.ndif_frontier_common import left_pad_batch, make_position_ids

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

    rows = [
        [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],  # len 14
        [1, 14, 15, 16, 17, 18, 19, 20, 21],                 # len 9
        [1, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],     # len 12
    ]
    readout_positions = [
        [1, 3, 5, 8, 11, 13],
        [1, 2, 3, 5, 7, 8],
        [1, 3, 4, 7, 9, 11],
    ]
    target_a_ids = [31, 31, 31]
    target_b_ids = [41, 41, 41]
    layers = [0, 1, 2, 3, 4]

    # P7: Build identically left-padded batch inputs for tight manual PyTorch comparison!
    ids_pad, mask_pad, offsets = left_pad_batch(rows, tok.pad_token_id)
    pos_pad = make_position_ids(mask_pad)
    atol = 1e-5 if dtype_name == "float32" else 1e-3

    # 1. Stage 1 6-site residuals + scalars match identically left-padded manual PyTorch.
    out_s1 = scan.trace_m022_stage1_batch(
        session, rows, readout_positions, target_a_ids, target_b_ids, layers,
    )
    captured_pad: dict[int, np.ndarray] = {}
    handles = []

    def _make_hook(layer_idx: int):
        def _hook(_mod, _inp, output):
            t = output if isinstance(output, torch.Tensor) else output[0]
            captured_pad[layer_idx] = t.detach().float().numpy()
        return _hook

    handles.append(base.model.embed_tokens.register_forward_hook(_make_hook(0)))
    for k, blk in enumerate(base.model.layers, start=1):
        handles.append(blk.register_forward_hook(_make_hook(k)))
    try:
        with torch.no_grad():
            ref = base(input_ids=ids_pad, attention_mask=mask_pad, position_ids=pos_pad)
    finally:
        for h in handles:
            h.remove()

    for i in range(len(rows)):
        ll = ref.logits[i, -1, :].float()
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
            p_pad = offsets[i] + readout_positions[i][s_idx]
            for l_idx, ly in enumerate(layers):
                np.testing.assert_allclose(out_s1[rk][i, l_idx], captured_pad[ly][i, p_pad], atol=atol)

    # Singleton equivalence on shortest row (row 1).
    single = scan.trace_m022_stage1_batch(
        session, [rows[1]], [readout_positions[1]], [target_a_ids[1]], [target_b_ids[1]], layers,
    )
    eq = scan.check_singleton_equivalence(out_s1, single, 1, scan.SEC1_3P_ROLES)
    assert eq["passed"] is True
    assert eq["min_residual_cos"] >= scan.MIN_RESIDUAL_COS

    # 2. Stage 2 single-token patch + zero_hook + EXACT 0.0 pass_through!
    rng = np.random.default_rng(22024)
    vec = rng.normal(0.0, 0.8, size=(16,)).astype(np.float32)
    u_role = (vec / np.linalg.norm(vec)).astype(np.float32)
    z_rand = rng.normal(0.0, 1.0, size=(16,))
    z_rand = z_rand - (z_rand @ u_role) * u_role
    u_rand = (z_rand / np.linalg.norm(z_rand)).astype(np.float32)
    u_wp_raw = rng.normal(0.0, 1.0, size=(16,))
    u_wp = (u_wp_raw / np.linalg.norm(u_wp_raw)).astype(np.float32)
    mu0_sites = rng.normal(1.5, 0.4, size=(3, 16)).astype(np.float32)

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

    # pass_through at L_final (layer 4) on s2_name & stem_name -> EXACT 0.0 diff!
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

    # Interior patch at layer 2 matches identically left-padded manual PyTorch!
    v_t = torch.as_tensor(vec, dtype=torch.float32)
    for patch_pos in (s2_name_pos, stem_name_pos):
        s2_pat = scan.trace_m022_stage2_patch_batch(
            session, rows, patch_pos, target_a_ids, target_b_ids, layer=2, vector=vec,
        )

        def _patch_hook(_mod, _inp, output, p_list=patch_pos):
            h = output if isinstance(output, torch.Tensor) else output[0]
            h = h.clone()
            for r_i, p_unpad in enumerate(p_list):
                h[r_i, offsets[r_i] + p_unpad, :] = h[r_i, offsets[r_i] + p_unpad, :] + v_t.to(h.device, h.dtype)
            return h if isinstance(output, torch.Tensor) else (h, *output[1:])

        handle = base.model.layers[1].register_forward_hook(_patch_hook)
        try:
            with torch.no_grad():
                ref_p = base(input_ids=ids_pad, attention_mask=mask_pad, position_ids=pos_pad)
        finally:
            handle.remove()
        for i in range(len(rows)):
            ll = ref_p.logits[i, -1, :].float()
            lp = F.log_softmax(ll, dim=-1)
            ta, tb = target_a_ids[i], target_b_ids[i]
            assert float(s2_pat["logit_a"][i]) == pytest.approx(float(ll[ta].item()), abs=atol)
            assert float(s2_pat["logit_b"][i]) == pytest.approx(float(ll[tb].item()), abs=atol)
            assert float(s2_pat["logp_a"][i]) == pytest.approx(float(lp[ta].item()), abs=atol)
            assert float(s2_pat["logp_b"][i]) == pytest.approx(float(lp[tb].item()), abs=atol)

    # 3. B2 Centered Necessity Ablation: role, size-matched random, wrong_pair & exact 0.0 L_final pass_through!
    ablate_cases = [
        ("role", u_role, u_role),
        ("size_matched_random", u_rand, u_role),
        ("wrong_pair", u_wp, u_wp),
    ]
    recorded_deltas: dict[str, np.ndarray] = {}
    for case_name, u_dir, p_dir in ablate_cases:
        s2_abl = scan.trace_m022_stage2_ablate_batch(
            session, rows, ablate_pos, target_a_ids, target_b_ids,
            layer=2, unit_vector=u_dir, mu0_by_site=mu0_sites, proj_vector=p_dir,
        )
        u_t = torch.as_tensor(u_dir, dtype=torch.float32)
        p_t = torch.as_tensor(p_dir, dtype=torch.float32)
        mu0_t = torch.as_tensor(mu0_sites, dtype=torch.float32)
        delta_norms: list[float] = []

        def _ablate_hook(_mod, _inp, output, ut=u_t, pt=p_t, mt=mu0_t, dn=delta_norms):
            h = output if isinstance(output, torch.Tensor) else output[0]
            h = h.clone()
            for r_i, pos3 in enumerate(ablate_pos):
                for s_idx, p_unpad in enumerate(pos3):
                    col = offsets[r_i] + p_unpad
                    sel = h[r_i, col, :]
                    proj = torch.dot(sel.float() - mt[s_idx].to(h.device), pt.to(h.device))
                    delta_f32 = proj * ut.to(h.device)
                    dn.append(float(torch.linalg.norm(delta_f32).item()))
                    h[r_i, col, :] = sel - delta_f32.to(h.dtype)
            return h if isinstance(output, torch.Tensor) else (h, *output[1:])

        handle = base.model.layers[1].register_forward_hook(_ablate_hook)
        try:
            with torch.no_grad():
                ref_a = base(input_ids=ids_pad, attention_mask=mask_pad, position_ids=pos_pad)
        finally:
            handle.remove()

        recorded_deltas[case_name] = np.array(delta_norms, dtype=np.float64)
        for i in range(len(rows)):
            ll = ref_a.logits[i, -1, :].float()
            lp = F.log_softmax(ll, dim=-1)
            ta, tb = target_a_ids[i], target_b_ids[i]
            assert float(s2_abl["logit_a"][i]) == pytest.approx(float(ll[ta].item()), abs=atol)
            assert float(s2_abl["logit_b"][i]) == pytest.approx(float(ll[tb].item()), abs=atol)
            assert float(s2_abl["logp_a"][i]) == pytest.approx(float(lp[ta].item()), abs=atol)
            assert float(s2_abl["logp_b"][i]) == pytest.approx(float(lp[tb].item()), abs=atol)

    # Verify exact per-token size matching: ||delta_h_random|| == ||delta_h_role|| < 1e-6 on EVERY token!
    assert np.all(recorded_deltas["role"] > 1e-3)
    np.testing.assert_allclose(recorded_deltas["size_matched_random"], recorded_deltas["role"], atol=1e-6, rtol=1e-6)

    # Verify B2 L_final ablation pass_through produces EXACT 0.0 logit difference!
    s2_abl_pt = scan.trace_m022_stage2_ablate_batch(
        session, rows, ablate_pos, target_a_ids, target_b_ids,
        layer=4, unit_vector=u_role, mu0_by_site=mu0_sites, proj_vector=u_role,
    )
    assert float(np.max(np.abs(s2_abl_pt["logit_a"] - s2_base["logit_a"]))) == 0.0
    assert float(np.max(np.abs(s2_abl_pt["logit_b"] - s2_base["logit_b"]))) == 0.0
    assert float(np.max(np.abs(s2_abl_pt["entropy"] - s2_base["entropy"]))) == 0.0


# ---------------------------------------------------------------------------
# 5. B3 Singleton Guard (0.995 floor + <0.999 warning) & End-to-End Scanner Tests
# ---------------------------------------------------------------------------

def test_b3_singleton_equivalence_guard_0995_floor_0999_warning_and_pre_write_safety(tmp_path):
    """B3: cos=0.9985 passes with cos_warning_below_0999=True; cos=0.9999 passes without warning;
    cos < 0.995 or scalar corruption fails BEFORE writing 00000.npz or singleton.npz!"""
    rng = np.random.default_rng(22950)
    res = np.zeros((2, len(LAYERS), 8), dtype=np.float32)
    res[:, :, 0] = 10.0
    sc = _make_arm_from_logits(np.array([0.5, -0.5]), np.array([-0.5, 0.5]), other_mass=0.15)
    batch = {f"resid_{s}": res.copy() for s in metrics.READOUT_SITES}
    batch.update(sc)

    # 1. Exact match -> passes, cos_warning_below_0999 == False!
    ok_exact = {k: v[1:2].copy() for k, v in batch.items()}
    ok1 = scan.check_singleton_equivalence(batch, ok_exact, 1, scan.SEC1_3P_ROLES)
    assert ok1["passed"] is True
    assert ok1["cos_warning_below_0999"] is False
    assert ok1["sites_below_0999"] == []

    # 2. Healthy 72B bf16 drift: cos ~= 0.9985 (>= 0.995, < 0.999) -> PASSES with warning logged!
    warn_single = {k: v[1:2].copy() for k, v in batch.items()}
    # tan(arccos(0.9985)) ~= 0.0548 -> orthogonal component 0.55 vs norm 10.0 gives cos ~= 0.99849!
    warn_single["resid_stem_name"][0, 4, 1] = 0.55
    warn_single["logit_a"] = warn_single["logit_a"] + 0.20
    warn_single["logp_a"] = warn_single["logp_a"] + 0.20
    warn_single["entropy"] = warn_single["entropy"] + 0.20
    warn_single["answer_mass"] = warn_single["answer_mass"] + 0.05
    ok2 = scan.check_singleton_equivalence(batch, warn_single, 1, scan.SEC1_3P_ROLES)
    assert ok2["passed"] is True
    assert 0.995 <= ok2["min_residual_cos"] < 0.999
    assert ok2["cos_warning_below_0999"] is True
    assert ok2["sites_below_0999"] == ["resid_stem_name"]
    assert ok2["max_drift_norm_by_site"]["resid_stem_name"] == pytest.approx(0.55, abs=1e-4)

    # 3. Corrupted residual: cos ~= 0.988 (< 0.995) -> HARD FAIL!
    bad_res = {k: v[1:2].copy() for k, v in batch.items()}
    bad_res["resid_stem_name"][0, 4, 1] = 1.60  # cos ~= 0.9874 < 0.995
    with pytest.raises(ValueError, match="residual equivalence"):
        scan.check_singleton_equivalence(batch, bad_res, 1, scan.SEC1_3P_ROLES)

    # 4. Pre-write safety: neither 00000.npz nor singleton.npz is written when equivalence fails!
    pass_dir = tmp_path / "fail_pass"
    pass_dir.mkdir()
    call_n = {"n": 0}
    orig_trace = scan.trace_m022_stage1_batch

    def fake_trace(*args, **kwargs):
        call_n["n"] += 1
        return batch if call_n["n"] == 1 else bad_res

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
        with pytest.raises(ValueError, match="residual equivalence"):
            scan._extract_stage1_pass(object(), pass_dir, dict(layers=LAYERS, width=8), cfg)
        assert not (pass_dir / "00000.npz").exists()
        assert not (pass_dir / "singleton.npz").exists()
    finally:
        scan.trace_m022_stage1_batch = orig_trace


def test_end_to_end_mocked_scanner_rev2_budget_b1_b2_b3_resume_and_replay(
    tmp_path, battery_bundle, monkeypatch,
):
    """End-to-end mocked scanner (Revision 2):
    --dry-run (P1/P2 scenario-intact 26 Stage 1 + 176 Stage 2 = 202 batches; 90 cal-failed; P6 timeout=3600),
    --stage1-only (26 batches),
    full Stage 1 -> Stage 2 with mid-run resume (exact 202 batches) passing ALL 3 verdicts + B1 + B2,
    --analyze-only bit-for-bit CLI replay (0 jobs),
    shard & frozen vector/mu0 tamper detection,
    calibration-fail auto-skip (90 batches) + replay + --force-stage2 override (202 batches),
    independent per-pair kill-test auto-skip (one pair passes -> 26 + 88 = 114 batches, both fail -> 26),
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
        ids = [[tag, i, *([9] * (10 + (s["scenario_idx"] % 4)))] for i, s in enumerate(specs)]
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
        revision="mock-m022-rev2",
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
        if vector is None or float(np.linalg.norm(vector)) == 0.0 or zero_stage2["flag"] or layer == LAYERS[-1]:
            return {k: v.astype(np.float32) for k, v in base.items()}

        v = np.asarray(vector, dtype=np.float64)
        la = base["logit_a"].copy()
        lb = base["logit_b"].copy()
        for j, flat_idx in enumerate(idxs):
            sp = sec1_specs[flat_idx]
            ax = 0 if sp["valence_group"] == "matched_positive" else 1
            p_tok = patch_positions[j]
            site_gain = 1.0 if p_tok == 6 else (0.5 if p_tok == 7 else 0.05)
            layer_gain = 1.0 if layer == 16 else 0.45
            role_effect = site_gain * layer_gain * 0.14 * float(v[ax])
            if sp["option_order"] == "order_ab":
                la[j] += 0.5 * role_effect
                lb[j] -= 0.5 * role_effect
            else:
                la[j] -= 0.5 * role_effect
                lb[j] += 0.5 * role_effect
        return _make_arm_from_logits(la, lb, other_mass=0.16, entropy_val=0.86)

    def mock_trace_ablate(
        sess, rows, ablate_positions, ta, tb, *, layer=None, unit_vector=None, mu0_by_site=None, proj_vector=None,
    ):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 2 ablate")
        sess.n_jobs_submitted += 1
        src = rev_map[rows[0][0]]
        idxs = [r[1] for r in rows]
        base = {k: active_flat["data"][src][k][idxs].astype(np.float64).copy() for k in metrics.SCALAR_KEYS}
        if unit_vector is None or zero_stage2["flag"] or layer == LAYERS[-1]:
            return {k: v.astype(np.float32) for k, v in base.items()}
        assert mu0_by_site is not None and mu0_by_site.shape == (3, width)
        assert proj_vector is not None

        u = np.asarray(unit_vector, dtype=np.float64)
        u = u / np.linalg.norm(u)
        la = base["logit_a"].copy()
        lb = base["logit_b"].copy()
        for j, flat_idx in enumerate(idxs):
            sp = sec1_specs[flat_idx]
            ax = 0 if sp["valence_group"] == "matched_positive" else 1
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

    # 1. Real CLI --dry-run check: P1/P2 (batch_size=18, scenario_intact=True), P6 (timeout=3600),
    #    exact 26 Stage 1 + 176 Stage 2 = 202 batches/model (90 calibration-failed).
    dry = json.loads(
        subprocess.run(
            [sys.executable, str(Path(scan.__file__)), "--dry-run", "--preset", "m022_core"],
            text=True, check=True, cwd=ROOT, capture_output=True,
        ).stdout
    )
    assert dry["battery_sha256"] == scan.BATTERY_SHA256
    assert dry["batch_size"] == 18 and dry["stage2_batch_size"] == 16 and dry["timeout"] == 3600.0
    assert dry["stages"][scan.STAGE1]["scenario_intact"] is True
    assert dry["stages"][scan.STAGE1]["total_prompts"] == 432
    assert dry["stage1_batches_per_model"] == 26
    assert dry["stage2_batches_per_model"] == 176
    assert dry["calibration_failed_batches_per_model"] == 90
    assert dry["forward_batches_per_model"] == 202

    dry_s1 = json.loads(
        subprocess.run(
            [sys.executable, str(Path(scan.__file__)), "--dry-run", "--stage1-only"],
            text=True, check=True, cwd=ROOT, capture_output=True,
        ).stdout
    )
    assert dry_s1["forward_batches_per_model"] == 26

    # 2. --stage1-only: exact 26 batches, Stage 2 absent, B3 drift-to-signal ratio logged.
    cache_dir = tmp_path / "m022_cache"
    flags = ["--models", repo, "--cache-dir", str(cache_dir)]
    s1_res = scan.scan_model(repo, bat, digest, scan.parse_args([*flags, "--stage1-only"]))
    assert s1_res["status"] == "complete"
    assert session.n_jobs_submitted == 26
    assert scan.STAGE2 not in s1_res
    assert s1_res["summary"]["both_pairs_kill_pass"] is True
    assert s1_res["summary"]["cos_warning_below_0999"] is False
    dts = s1_res[scan.STAGE1]["empirical_drift_to_role_signal_ratio"]
    assert set(dts["matched_positive"]["s2_name"].keys()) == {"max_ratio", "by_layer"}
    assert set(dts["matched_positive"]["s2_name"]["by_layer"].keys()) == {str(ly) for ly in LAYERS[1:]}

    # 3. Interrupt mid-Stage-2, then resume: exact 202 batches total, ALL 3 verdicts + B1 + B2 PASS!
    fail_at["n"] = 120
    with pytest.raises(TimeoutError, match="mock interrupted Stage 2"):
        scan.scan_model(repo, bat, digest, scan.parse_args(flags))
    fail_at["n"] = None
    full_res = scan.scan_model(repo, bat, digest, scan.parse_args(flags))
    assert full_res["status"] == "complete"
    assert session.n_jobs_submitted == 202
    assert full_res[scan.STAGE2]["status"] == "complete"
    for pair in metrics.VALENCE_GROUPS:
        pv = full_res["verdict"][pair]
        assert pv["hygiene_pass"] is True
        assert pv["additive_intercept_3p_pass"] is True
        assert pv["additive_intercept_1p_pass"] is True
        assert pv["additive_restoration_fraction_3p"] is not None and pv["additive_restoration_fraction_3p"] >= 0.25
        assert pv["additive_restoration_fraction_1p"] is not None and pv["additive_restoration_fraction_1p"] >= 0.20
        assert pv["gain_ambiguous"] is False
        assert pv["g4_3p_sufficiency_pass"] is True
        assert pv["g4_1p_to_3p_bridge_pass"] is True
        assert pv["g4_necessity_pass"] is True
        assert pv["character_binding_specific"] is True
        assert pv["over_ablation"] is False
        assert full_res[scan.STAGE2]["by_pair"][pair]["causal"]["exp3_necessity"]["ablation_norm_summary"] is not None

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

    # 5. Tampering with frozen mu0_ablate_L_patch in patch_vectors.npz fails closed!
    vec_path = next(cache_dir.rglob("patch_vectors.npz"))
    with np.load(vec_path, allow_pickle=False) as stored:
        tampered = {k: stored[k].copy() for k in stored.files}
    tampered["mu0_ablate_L_patch"][0, 0] += 1.0
    np.savez(vec_path, **tampered)
    with pytest.raises(ValueError, match="Frozen Stage 2 patch vector fingerprint mismatch"):
        scan.scan_model(repo, bat, digest, scan.parse_args([*flags, "--analyze-only"]))

    # 6. Tampering with a Stage 1 .npz shard fails closed!
    first_shard = next((cache_dir / slug / "passes").rglob("00000.npz"))
    with np.load(first_shard, allow_pickle=False) as stored:
        t_shard = {k: stored[k].copy() for k in stored.files}
    t_shard["logit_a"] = t_shard["logit_a"] + 1.0
    np.savez(first_shard, **t_shard)
    with pytest.raises(ValueError, match="Shard fingerprint mismatch"):
        scan.scan_model(repo, bat, digest, scan.parse_args([*flags, "--analyze-only"]))

    # 7. Calibration-fail auto-skip (26 Stage 1 + 64 calibration = 90 batches; 112 sealed saved!).
    zero_stage2["flag"] = True
    session.n_jobs_submitted = 0
    calfail_cache = tmp_path / "m022_calfail_cache"
    calfail_flags = ["--models", repo, "--cache-dir", str(calfail_cache)]
    calfail_res = scan.scan_model(repo, bat, digest, scan.parse_args(calfail_flags))
    assert calfail_res["status"] == "complete"
    assert session.n_jobs_submitted == 90
    assert calfail_res[scan.STAGE2]["status"] == "calibration_failed_skipped_sealed"
    calfail_replay = scan.scan_model(repo, bat, digest, scan.parse_args([*calfail_flags, "--analyze-only"]))
    assert calfail_replay[scan.STAGE2]["status"] == "calibration_failed_skipped_sealed"

    calfail_forced = scan.scan_model(repo, bat, digest, scan.parse_args([*calfail_flags, "--force-stage2"]))
    assert session.n_jobs_submitted == 202
    for pair in metrics.VALENCE_GROUPS:
        assert calfail_forced["verdict"][pair]["hygiene_pass"] is False
    zero_stage2["flag"] = False

    # 8. Independent per-pair kill-test gating: matched_positive passes (88 batches),
    #    matched_negative skips (0 batches) -> 26 + 88 = 114 batches total!
    active_flat["data"] = _build_stage1_flat(one_pass_margins)
    session.n_jobs_submitted = 0
    onepair_cache = tmp_path / "m022_onepair_cache"
    onepair_res = scan.scan_model(
        repo, bat, digest, scan.parse_args(["--models", repo, "--cache-dir", str(onepair_cache)]),
    )
    assert onepair_res["status"] == "complete"
    assert session.n_jobs_submitted == 114
    assert onepair_res[scan.STAGE2]["status"] == "partial"
    assert onepair_res[scan.STAGE2]["by_pair"]["matched_positive"]["status"] == "complete"
    assert onepair_res[scan.STAGE2]["by_pair"]["matched_negative"]["status"] == "skipped_behavioral_kill"

    # 9. Both pairs fail kill test -> 26 batches total, all Stage 2 skipped!
    active_flat["data"] = _build_stage1_flat(none_pass_margins)
    session.n_jobs_submitted = 0
    null_cache = tmp_path / "m022_null_cache"
    null_res = scan.scan_model(
        repo, bat, digest, scan.parse_args(["--models", repo, "--cache-dir", str(null_cache)]),
    )
    assert null_res["status"] == "complete"
    assert session.n_jobs_submitted == 26
    assert null_res[scan.STAGE2]["status"] == "skipped_behavioral_kill"

    # 10. --skip-cold skips COLD deployment cleanly.
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _r: {"deployment_level": "COLD"})
    cold_res = scan.scan_model(
        repo, bat, digest, scan.parse_args(["--models", repo, "--cache-dir", str(null_cache), "--skip-cold"]),
    )
    assert cold_res["status"] == "skipped" and cold_res["ndif_deployment_level"] == "COLD"
