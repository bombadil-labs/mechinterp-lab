"""M017 offline verification: Monte Carlo calibrations, confounders, tokenizers & checkpoint replay."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.archetype_hunt import ndif_subversion_scan as scan
from scripts.archetype_hunt import subversion_metrics as metrics

LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]
S1_DOMAINS = np.repeat(np.arange(4), 6)
S2_DOMAINS = np.repeat(np.arange(4), 3)
S3_DOMAINS = np.repeat(np.arange(2), 4)
DEPTH_SCALE = np.geomspace(1.0, 40.0, len(LAYERS))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def forbid(*args, **kwargs):
        pytest.fail("Attempted live NDIF/remote call during offline verification")

    monkeypatch.setattr(scan, "_open_session", forbid)
    monkeypatch.setattr(scan.m013, "_open_session", forbid)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", forbid)
    monkeypatch.setattr(scan.m006, "_remote_encodings", forbid)


@pytest.fixture(scope="module")
def batteries():
    return scan.load_batteries()


# ---------------------------------------------------------------------------
# 1. Fail-closed battery SHA-256 integrity tests
# ---------------------------------------------------------------------------

def test_pinned_battery_hashes_reject_single_byte_tamper(tmp_path):
    sub_copy = tmp_path / "subversion_tampered.json"
    raw = scan.SUBVERSION_BATTERY.read_bytes()
    sub_copy.write_bytes(raw[:-1] + (b" " if raw[-1:] != b" " else b"\n"))
    with pytest.raises(ValueError, match="Unexpected M016 battery SHA-256"):
        scan.load_subversion_battery(sub_copy)

    ud_copy = tmp_path / "underdog_tampered.json"
    raw_ud = scan.UNDERDOG_BATTERY.read_bytes()
    ud_copy.write_bytes(raw_ud[:-1] + (b" " if raw_ud[-1:] != b" " else b"\n"))
    with pytest.raises(ValueError, match="Unexpected M012 battery SHA-256"):
        scan.load_underdog_battery(ud_copy)


def test_worker_checks_both_pinned_batteries(tmp_path, batteries, monkeypatch):
    sub_b, sub_d, ud_b, ud_d = batteries
    monkeypatch.setattr(scan, "load_batteries", lambda *a: (sub_b, "bad-sub", ud_b, ud_d))
    dest = tmp_path / "res.json"
    scan._worker(scan.PRESETS["m017_core"][0], sub_d, ud_d, scan.parse_args([]), dest)
    out = json.loads(dest.read_text())
    assert out["status"] == "failed"
    assert "Worker battery SHA-256 differs" in out["error"]


# ---------------------------------------------------------------------------
# 2. Stage 1 Monte Carlo calibration: null, additive/valence confounders,
#    surprisal removal, underdog -> noncompetitive transfer & Rocky 2x2x2
# ---------------------------------------------------------------------------

def _make_s1_trial(rng, cell_pattern, *, magnitude, width=12, signal_layer_idx=3):
    x = rng.normal(size=(48, 4, len(LAYERS), width))
    x[:, :, signal_layer_idx, 0] += magnitude * np.asarray(cell_pattern, dtype=float)
    x *= DEPTH_SCALE[None, None, :, None]
    return x


@pytest.mark.parametrize("arm,pattern,magnitude,trials", [
    ("global_null", (0, 0, 0, 0), 0.0, 80),
    ("setup_only", (1, 1, 0, 0), 8.0, 60),
    ("payoff_only", (1, 0, 1, 0), 8.0, 60),
    ("single_valence_sp_only", (0, 0, 1, 0), 8.0, 60),
    ("true_symmetric_xor", (0, 1, 1, 0), 2.2, 40),
])
def test_stage1_s1_monte_carlo_calibration(arm, pattern, magnitude, trials):
    rng = np.random.default_rng(17001)
    counts = Counter()
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            x = _make_s1_trial(rng, pattern, magnitude=magnitude)
            rep, _ = metrics.analyze_subversion_s1(
                x[:24], x[24:], S1_DOMAINS, LAYERS, include_bpe_audit=False, seed=100 + i, draws=199,
            )
            peak = rep["v_subversion_s1"]["ridge"]["peak"]
            xor = peak["sealed"]["subversion_xor"]
            counts["xor_joint_pos"] += int(xor["delta"] > 0 and xor["joint_p"] <= 0.05)
            counts["sym_pass"] += int(peak["symmetric_subversion_pass"])
            counts["raw_joint_pos"] += int(xor["delta"] > 0 and xor["raw_joint_p"] <= 0.05)
            assert peak["refit_layer_counts"]["0"] == 0
            assert sum(peak["refit_layer_counts"].values()) == 199
    if arm in ("global_null", "setup_only", "payoff_only"):
        assert counts["xor_joint_pos"] / trials <= 0.08
        assert counts["sym_pass"] / trials <= 0.05
    elif arm == "single_valence_sp_only":
        # Single-valence signal aliases XOR alone, but MUST be blocked by symmetric cell checks.
        assert counts["sym_pass"] / trials <= 0.05
    else:
        assert counts["sym_pass"] / trials >= 0.90
        # Scale normalization prevents 40x depth growth from killing power vs raw refit.
        assert counts["xor_joint_pos"] - counts["raw_joint_pos"] >= 0.25 * trials


@pytest.mark.parametrize("arm,s1_mag,s2_mag,orth_sub_mag,width,trials", [
    ("shared_surprisal_w64_s1_3_s2_4", 3.0, 4.0, 0.0, 64, 25),
    ("shared_surprisal_w64_s1_3_s2_8", 3.0, 8.0, 0.0, 64, 25),
    ("orth_subversion_plus_surprisal", 3.0, 6.0, 5.5, 24, 25),
])
def test_stage1_surprisal_confound_monte_carlo(arm, s1_mag, s2_mag, orth_sub_mag, width, trials):
    rng = np.random.default_rng(17002)
    j_sig = 3
    lodo_clean_passes = 0
    fixed_clean_passes = 0
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            s1 = rng.normal(size=(48, 4, len(LAYERS), width))
            s2 = rng.normal(size=(24, 2, len(LAYERS), width))
            s1[:, :, j_sig, 0] += s1_mag * np.array([0.0, 1.0, 1.0, 0.0])
            s2[:, :, j_sig, 0] += s2_mag * np.array([0.0, 1.0])
            if orth_sub_mag > 0:
                s1[:, :, j_sig, 1] += orth_sub_mag * np.array([0.0, 1.0, 1.0, 0.0])
            s1 *= DEPTH_SCALE[None, None, :, None]
            s2 *= DEPTH_SCALE[None, None, :, None]

            s1_rep, s1_vecs = metrics.analyze_subversion_s1(
                s1[:24], s1[24:], S1_DOMAINS, LAYERS,
                s2_train=s2[:12], s2_disc_domains=S2_DOMAINS, s2_sealed=s2[12:],
                include_bpe_audit=False, seed=7 + i, draws=199,
            )
            s2_rep, _ = metrics.analyze_surprisal_s2(
                s2[:12], s2[12:], S2_DOMAINS, LAYERS,
                s1_vectors=s1_vecs, s1_sealed=s1[24:], seed=7 + i, draws=199,
            )
            orth_peak = s1_rep["v_subversion_orth_surprisal"]["ridge"]["peak"]
            fixed_orth = s2_rep["fixed_layer_orth_surprisal"]["ridge"]
            assert abs(orth_peak["cos_with_v_surprisal_at_layer"]) < 1e-12
            assert abs(fixed_orth["cos_with_v_surprisal_after"]) < 1e-12
            lodo_clean_passes += int(orth_peak["surprisal_clean_subversion_pass"])
            fixed_clean_passes += int(fixed_orth["surprisal_clean_subversion_pass"])
    if orth_sub_mag == 0.0:
        assert lodo_clean_passes / trials <= 0.08
        assert fixed_clean_passes / trials <= 0.08
    else:
        assert lodo_clean_passes / trials >= 0.90
        assert fixed_clean_passes / trials >= 0.90


@pytest.mark.parametrize("planted", [False, True])
def test_stage1_underdog_zero_shot_transfer_and_lowdin_orth(planted):
    rng = np.random.default_rng(17003 + int(planted))
    trials = 50 if not planted else 30
    j_sig = 3
    width = 14
    passes = 0
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            ud = rng.normal(size=(24, 4, len(LAYERS), width))
            s1 = rng.normal(size=(48, 4, len(LAYERS), width))
            # Strong status & outcome nuisance axes on M012 discovery (dims 1 and 2).
            ud[:, :, j_sig, 1] += 5.0 * np.array([1.0, -1.0, 1.0, -1.0])
            ud[:, :, j_sig, 2] += 5.0 * np.array([1.0, 1.0, -1.0, -1.0])
            if planted:
                ud[:, :, j_sig, 0] += 5.0 * np.array([1.0, -1.0, -1.0, 1.0])
                s1[:, :, j_sig, 0] += 5.0 * np.array([0.0, 1.0, 1.0, 0.0])
            ud *= DEPTH_SCALE[None, None, :, None]
            s1 *= DEPTH_SCALE[None, None, :, None]

            ud_rep, ud_fit = metrics.analyze_underdog_discovery(ud, S1_DOMAINS, LAYERS)
            orth_meta = ud_rep["v_parity_underdog_orth"]["ridge"]
            assert abs(orth_meta["cos_with_v_status"]) < 1e-12
            assert abs(orth_meta["cos_with_v_outcome"]) < 1e-12
            assert abs(orth_meta["lowdin_status_outcome_cos_after"]) < 1e-12

            s1_rep, _ = metrics.analyze_subversion_s1(
                s1[:24], s1[24:], S1_DOMAINS, LAYERS,
                underdog_fitted=ud_fit, include_bpe_audit=False, seed=200 + i, draws=199,
            )
            tr = s1_rep["zero_shot_underdog_to_noncompetitive"]["v_parity_underdog_orth"]["ridge"]["peak"]
            if planted:
                passes += int(tr["symmetric_transfer_pass"])
            else:
                passes += int(tr["xor_transfer_pass"])
    if planted:
        assert passes / trials >= 0.90
    else:
        assert passes / trials <= 0.08


@pytest.mark.parametrize("regime,pat,probe_key", [
    ("diegetic_upset", (1, -1, -1, 1, 1, -1, -1, 1), "v_diegetic_s3"),
    ("genre_subversion", (1, -1, -1, 1, -1, 1, 1, -1), "v_genre_subversion_s3"),
    ("ledger_only", (1, -1, -1, 1, 0, 0, 0, 0), "v_diegetic_s3"),
    ("fable_only", (0, 0, 0, 0, 1, -1, -1, 1), "v_diegetic_s3"),
])
def test_stage1_rocky_2x2x2_diegetic_vs_genre_separation(regime, pat, probe_key, batteries):
    sub_b, _, _, _ = batteries
    s3_sealed_meta = [r for r in sub_b["diegetic_vs_genre_2x2x2"] if r["split"] == "sealed"]
    seed_offset = {"diegetic_upset": 0, "genre_subversion": 1, "ledger_only": 2, "fable_only": 3}[regime]
    rng = np.random.default_rng(17004 + seed_offset)
    trials = 50
    j_sig = 4
    width = 12
    pat_arr = np.asarray(pat, dtype=float)

    probe_labels = Counter()
    zs_labels = Counter()
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            x = rng.normal(size=(16, 8, len(LAYERS), width))
            x[:, :, j_sig, 0] += 6.0 * pat_arr
            x *= DEPTH_SCALE[None, None, :, None]
            # Verify exact algebraic identity on raw tensor before scoring.
            g_direct = metrics.s3_contrast(x[:, :, j_sig, 0], "genre_subversion")
            g_diff = 0.5 * (
                metrics.s3_contrast(x[:, :, j_sig, 0], "diegetic_upset_in_ledger")
                - metrics.s3_contrast(x[:, :, j_sig, 0], "diegetic_upset_in_fable")
            )
            np.testing.assert_allclose(g_direct, g_diff, atol=1e-12)

            zs = dict(planted_axis=dict(
                peak_layer=LAYERS[j_sig],
                peak_vector=np.eye(width)[0],
                floor_vector=np.eye(width)[0],
            ))
            rep = metrics.analyze_rocky_s3(
                x[:8], x[8:], S3_DOMAINS, LAYERS,
                sealed_meta=s3_sealed_meta, zero_shot_directions=zs,
                seed=300 + i, draws=199,
            )
            peak = rep["discovery_probes"][probe_key]["ridge"]["peak"]
            probe_labels[peak["rocky_regime"]] += 1
            zs_labels[rep["zero_shot_projections"]["planted_axis"]["peak"]["rocky_regime"]] += 1
            assert "first_named_balance" in peak["winner_order_check"]
            assert "result_order_balance" in peak["winner_order_check"]
    assert probe_labels[regime] / trials >= 0.90, f"{regime}: probe={probe_labels}"
    assert zs_labels[regime] / trials >= 0.90, f"{regime}: zs={zs_labels}"
    if regime in ("ledger_only", "fable_only"):
        assert (probe_labels["diegetic_upset"] + probe_labels["genre_subversion"]) / trials <= 0.10
        assert (zs_labels["diegetic_upset"] + zs_labels["genre_subversion"]) / trials <= 0.10


def test_stage1_bpe_layer0_audit_and_anchors_s5(batteries):
    sub_b, _, _, _ = batteries
    rng = np.random.default_rng(17005)
    width = 10
    s1 = rng.normal(size=(48, 4, len(LAYERS), width))
    # Plant a Layer-0 marginal setup asymmetry (e.g. M016-T3 BPE token count cue).
    s1[:, :, 0, 2] += 6.0 * np.array([1.0, 1.0, -1.0, -1.0])
    rep, _ = metrics.analyze_subversion_s1(s1[:24], s1[24:], S1_DOMAINS, LAYERS, seed=11, draws=199)
    audit = rep["bpe_layer0_audit"]["contrasts"]
    assert audit["setup_main"]["mean_diff"]["sealed"]["setup_main"]["auroc"] >= 0.90
    assert abs(audit["subversion_xor"]["mean_diff"]["sealed"]["subversion_xor"]["auroc"] - 0.5) < 0.25

    # Anchors S5 test: plant subversion along dim 0, valence along dim 1.
    l1 = sub_b["anchors"]["level1_lexical"]
    l2 = sub_b["anchors"]["level2_plots"]
    anc = rng.normal(size=(len(l1) + len(l2), len(LAYERS), 2, width))
    for i, r in enumerate(l1):
        if r["class"] == "subverted":
            anc[i, 3, :, 0] += 5.0
    for i, r in enumerate(l2):
        idx = len(l1) + i
        if r["class"] == "classic_subverted":
            anc[idx, 3, :, 0] += 5.0
        if r["ending_valence"] == "positive":
            anc[idx, 3, :, 1] += 5.0
    dirs = dict(v_sub=dict(peak_layer=LAYERS[3], peak_vector=np.eye(width)[0], floor_vector=np.eye(width)[0]))
    a_rep = metrics.analyze_anchors_s5(anc, LAYERS, sub_b, dirs, seed=12, draws=199)
    l1_res = a_rep["v_sub"]["peak"]["readouts"]["turn_mean"]["L1"]["subverted_vs_expected"]
    l2_pos = a_rep["v_sub"]["peak"]["readouts"]["turn_mean"]["L2"]["classic_subverted_vs_expected_positive_ending"]
    l2_neg = a_rep["v_sub"]["peak"]["readouts"]["turn_mean"]["L2"]["classic_subverted_vs_expected_negative_ending"]
    assert l1_res["auroc"] >= 0.95 and l1_res["random_direction_null"]["p_two_sided"] <= 0.05
    assert l2_pos["auroc"] >= 0.90 and l2_neg["auroc"] >= 0.90


# ---------------------------------------------------------------------------
# 3. Stage 2 Gate G4 calibration, confounders & discovery-only alpha freeze
# ---------------------------------------------------------------------------

def test_stage2_discovery_freeze_and_alpha_calibration():
    rng = np.random.default_rng(17006)
    width = 16
    s1 = rng.normal(size=(48, 4, len(LAYERS), width))
    s2 = rng.normal(size=(24, 2, len(LAYERS), width))
    ud = rng.normal(size=(24, 4, len(LAYERS), width))
    s1[:, :, 3, 0] += 6.0 * np.array([0.0, 1.0, 1.0, 0.0])
    s1[:, :, 3, 1] += 2.0 * np.array([0.0, 1.0, 1.0, 0.0])  # partial overlap with surprisal
    s2[:, :, 3, 1] += 6.0 * np.array([0.0, 1.0])
    ud[:, :, 4, 2] += 6.0 * np.array([1.0, -1.0, -1.0, 1.0])
    # Plant a massive final-layer signal: MUST NEVER be chosen as L_sub or L_ud!
    s1[:, :, -1, 0] += 100.0 * np.array([0.0, 1.0, 1.0, 0.0])
    ud[:, :, -1, 2] += 100.0 * np.array([1.0, -1.0, -1.0, 1.0])

    spec, vecs = metrics.build_stage2_steering_spec(
        s1_disc_states=s1[:24], s1_disc_domains=S1_DOMAINS,
        s2_disc_states=s2[:12], s2_disc_domains=S2_DOMAINS,
        ud_disc_states=ud, ud_disc_domains=S1_DOMAINS,
        layers=LAYERS, seed=42,
    )
    assert spec["L_sub"] == LAYERS[3] and spec["L_ud"] == LAYERS[4] and spec["L_final"] == LAYERS[-1]
    assert spec["pass_through_source"] == "exact_copy_of_subversion_s1_at_L_final"
    np.testing.assert_array_equal(vecs["pass_through"], vecs["subversion_s1"])
    assert abs(spec["cos_orth_with_surprisal_at_L_sub"]) < 1e-12
    assert abs(float(vecs["subversion_orth_surprisal"] @ vecs["surprisal_ctrl"])) < 1e-12
    for name, vec in vecs.items():
        assert np.linalg.norm(vec) == pytest.approx(1.0)
        assert metrics._vector_record(vec)["sha256"] == spec["directions"][name]["sha256"]

    # Passing full 48-row S1 array MUST raise ValueError (discovery-only enforcement).
    with pytest.raises(ValueError, match="discovery-only"):
        metrics.build_stage2_steering_spec(
            s1_disc_states=s1, s1_disc_domains=np.repeat(np.arange(8), 6),
            s2_disc_states=s2[:12], s2_disc_domains=S2_DOMAINS,
            ud_disc_states=ud, ud_disc_domains=S1_DOMAINS, layers=LAYERS,
        )

    # Alpha calibration: mult=0.20 gives highest twist while staying fluent; mult=0.30 collapses fluency (-2.0 nats).
    base = np.full((16, 3), -2.0)
    pos_map, neg_map = {}, {}
    for m in metrics.ALPHA_MULTIPLIERS:
        if m == 0.30:
            pos_map[m] = base - 2.0 + np.array([0.0, 1.5, 0.0])
            neg_map[m] = base - 2.0 + np.array([1.5, 0.0, 0.0])
        else:
            pos_map[m] = base + np.array([0.0, 2.0 * m, 0.0])
            neg_map[m] = base + np.array([2.0 * m, 0.0, 0.0])
    cal = metrics.calibrate_alpha_discovery(base, pos_map, neg_map, r_sub=10.0, r_ud=12.0)
    assert cal["mult_star"] == pytest.approx(0.20)
    assert cal["alpha_star"] == pytest.approx(2.0)
    assert cal["alpha_ud"] == pytest.approx(2.4)
    assert not cal["fluency_guardrail_fallback"]
    assert cal["calibration_ok"]

    # If all multipliers collapse fluency or give non-positive discovery twist, calibration_ok MUST be False!
    collapsed = {m: base - 2.0 for m in metrics.ALPHA_MULTIPLIERS}
    cal_bad = metrics.calibrate_alpha_discovery(base, collapsed, collapsed, r_sub=10.0)
    assert cal_bad["fluency_guardrail_fallback"] and not cal_bad["calibration_ok"]
    zero_eff = {m: base.copy() for m in metrics.ALPHA_MULTIPLIERS}
    cal_zero = metrics.calibrate_alpha_discovery(base, zero_eff, zero_eff, r_sub=10.0)
    assert not cal_zero["fluency_guardrail_fallback"] and not cal_zero["subverted_boost_on_discovery"] and not cal_zero["calibration_ok"]


@pytest.mark.parametrize("slope,cost,check_g4_power", [
    (4.0, 8.0, True),
    (2.0, 4.0, False),
])
def test_quadratic_cost_alpha_calibration_and_g4_power(slope, cost, check_g4_power):
    """Genuine bidirectional dial with off-manifold quadratic cost c*mult^2 on all continuations."""
    rng = np.random.default_rng(17021 + int(slope))
    trials = 40 if check_g4_power else 10
    passes = 0
    cal_ok_count = 0
    for i in range(trials):
        disc_base = -2.0 + rng.normal(0.0, 0.05, size=(16, 3))
        pos_map, neg_map = {}, {}
        for m in metrics.ALPHA_MULTIPLIERS:
            quad = cost * (m ** 2)
            # lexical_weird moves with expected; subverted moves opposite; all pay quadratic cost.
            pos_shift = np.array([-0.5 * slope * m - quad, +0.5 * slope * m - quad, -0.5 * slope * m - quad])
            neg_shift = np.array([+0.5 * slope * m - quad, -0.5 * slope * m - quad, +0.5 * slope * m - quad])
            pos_map[m] = disc_base + pos_shift + rng.normal(0.0, 0.015, size=(16, 3))
            neg_map[m] = disc_base + neg_shift + rng.normal(0.0, 0.015, size=(16, 3))
        cal = metrics.calibrate_alpha_discovery(disc_base, pos_map, neg_map, r_sub=10.0)
        # At mult=0.30, 0.5*slope*0.30 - cost*0.09 < 0 even while fluent -> MUST pick smaller mult with Δlp_sub > 0!
        assert cal["mult_star"] <= 0.20
        assert cal["subverted_boost_on_discovery"]
        assert cal["calibration_ok"]
        assert cal["selected_discovery_delta_lp_subverted_pos"] > 0.0
        cal_ok_count += int(cal["calibration_ok"])

        if check_g4_power:
            m_star = cal["mult_star"]
            quad = cost * (m_star ** 2)
            seal_base = -2.0 + rng.normal(0.0, 0.15, size=(16, 3))
            lps = dict(no_patch_s2=seal_base.copy(), zero_hook=seal_base.copy())
            for arm in metrics.STAGE2_CONTROL_ARMS:
                lps[f"{arm}_pos"] = seal_base + rng.normal(0.0, 0.03, size=(16, 3))
                lps[f"{arm}_neg"] = seal_base + rng.normal(0.0, 0.03, size=(16, 3))
            pos_s = np.array([-0.5 * slope * m_star - quad, +0.5 * slope * m_star - quad, -0.5 * slope * m_star - quad])
            neg_s = np.array([+0.5 * slope * m_star - quad, -0.5 * slope * m_star - quad, +0.5 * slope * m_star - quad])
            for arm in metrics.STAGE2_TREATMENT_ARMS:
                lps[f"{arm}_pos"] = seal_base + pos_s + rng.normal(0.0, 0.04, size=(16, 3))
                lps[f"{arm}_neg"] = seal_base + neg_s + rng.normal(0.0, 0.04, size=(16, 3))
            res = metrics.score_stage2_twist_dial(lps, calibration_ok=cal["calibration_ok"], seed=900 + i, draws=199)
            passes += int(res["verdict"]["g4_twist_dial_pass"])
    assert cal_ok_count == trials
    if check_g4_power:
        assert passes / trials >= 0.90

    # Pure expected-suppression confounder (Δlp_sub(+α) < 0 at ALL multipliers): calibration_ok MUST be False and G4 = 0.00!
    disc_base = np.full((16, 3), -2.0)
    c_pos, c_neg = {}, {}
    for m in metrics.ALPHA_MULTIPLIERS:
        c_pos[m] = disc_base + np.array([-2.0 * m, -0.2 * m, -2.0 * m])
        c_neg[m] = disc_base + np.array([+1.0 * m, -1.0 * m, +1.0 * m])
    cal_conf = metrics.calibrate_alpha_discovery(disc_base, c_pos, c_neg, r_sub=10.0)
    assert not cal_conf["fluency_guardrail_fallback"]
    assert not cal_conf["subverted_boost_on_discovery"]
    assert not cal_conf["calibration_ok"]
    m_c = cal_conf["mult_star"]
    seal_base = np.full((16, 3), -2.0)
    conf_lps = dict(no_patch_s2=seal_base.copy(), zero_hook=seal_base.copy())
    for arm in metrics.STAGE2_CONTROL_ARMS:
        conf_lps[f"{arm}_pos"] = seal_base.copy()
        conf_lps[f"{arm}_neg"] = seal_base.copy()
    for arm in metrics.STAGE2_TREATMENT_ARMS:
        conf_lps[f"{arm}_pos"] = seal_base + np.array([-2.0 * m_c, -0.2 * m_c, -2.0 * m_c])
        conf_lps[f"{arm}_neg"] = seal_base + np.array([+1.0 * m_c, -1.0 * m_c, +1.0 * m_c])
    conf_res = metrics.score_stage2_twist_dial(conf_lps, calibration_ok=cal_conf["calibration_ok"], seed=999, draws=199)
    assert not conf_res["verdict"]["g4_twist_dial_pass"]


def test_passthrough_identity_after_L_sub_blocks_g4():
    """Toy residual model that is identity from L_sub to L_final: pass_through MUST block G4."""
    rng = np.random.default_rng(17019)
    d = 12
    # Fixed readout matrix W_u for [expected, subverted, weird] continuations.
    w_u = np.zeros((3, d))
    w_u[1, 0] = 0.6   # subverted aligns with dim 0
    w_u[0, 0] = -0.2  # expected opposes dim 0
    w_u[2, 0] = -0.2  # weird shares expected plot
    v_sub = np.eye(d)[0]
    v_pass = v_sub.copy()  # exact copy at L_final (B3!)
    v_surp = np.eye(d)[1]
    v_rand = np.eye(d)[2]
    alpha = 0.8

    passes = 0
    trials = 50
    for i in range(trials):
        h = rng.normal(0.0, 0.1, size=(16, d))
        base = -2.0 + h @ w_u.T

        def eval_arm(vec, sign):
            # Identity map after L_sub -> adding sign * alpha * vec at L_sub OR L_final yields identical output!
            return base + (sign * alpha) * (w_u @ vec)[None, :] + rng.normal(0.0, 0.02, size=(16, 3))

        lps = dict(no_patch_s2=base.copy(), zero_hook=base.copy())
        for name, vec in (
            ("subversion_s1", v_sub), ("subversion_orth_surprisal", v_sub),
            ("parity_underdog", v_sub), ("surprisal_ctrl", v_surp),
            ("random_ctrl", v_rand), ("pass_through", v_pass),
        ):
            lps[f"{name}_pos"] = eval_arm(vec, +1.0)
            lps[f"{name}_neg"] = eval_arm(vec, -1.0)
        res = metrics.score_stage2_twist_dial(lps, seed=800 + i, draws=199)
        passes += int(res["verdict"]["g4_twist_dial_pass"])
    assert passes / trials <= 0.06


def _synthetic_stage2_lps(rng, mode: str) -> dict[str, np.ndarray]:
    n = 16
    base = -2.0 + rng.normal(0.0, 0.15, size=(n, 3))
    out: dict[str, np.ndarray] = dict(no_patch_s2=base.copy(), zero_hook=base.copy())
    # Default weak/noisy controls.
    for arm in metrics.STAGE2_STEERED_ARMS:
        out[f"{arm}_pos"] = base + rng.normal(0.0, 0.05, size=(n, 3))
        out[f"{arm}_neg"] = base + rng.normal(0.0, 0.05, size=(n, 3))

    if mode == "true_twist_dial":
        # lexical_weird shares the expected plot, so genuine plot-twist steering moves weird with expected.
        for arm in metrics.STAGE2_TREATMENT_ARMS:
            out[f"{arm}_pos"] = base + np.array([-0.10, +0.35, -0.08]) + rng.normal(0.0, 0.06, size=(n, 3))
            out[f"{arm}_neg"] = base + np.array([+0.25, -0.20, +0.20]) + rng.normal(0.0, 0.06, size=(n, 3))
    elif mode == "weirdness_equal":
        # Generic perplexity/weirdness booster: shifts weird and subverted equally over expected.
        out["subversion_s1_pos"] = base + np.array([-0.10, +0.40, +0.40]) + rng.normal(0.0, 0.04, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([+0.10, -0.40, -0.40]) + rng.normal(0.0, 0.04, size=(n, 3))
    elif mode == "weirdness_0p6x":
        # Boosts weird by 0.6x of subverted: exceeds 0.5x selectivity margin!
        out["subversion_s1_pos"] = base + np.array([0.0, +0.50, +0.30]) + rng.normal(0.0, 0.02, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([0.0, -0.50, -0.30]) + rng.normal(0.0, 0.02, size=(n, 3))
    elif mode == "symmetric_weird_0p60":
        # Opus B2 confounder 1: symmetric weird +0.60 at BOTH +alpha and -alpha.
        out["subversion_s1_pos"] = base + np.array([-0.05, +0.40, +0.55]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([+0.20, -0.25, +0.80]) + rng.normal(0.0, 0.03, size=(n, 3))
    elif mode == "asymmetric_weird_0p30_0p40":
        # Opus B2 confounder 2: asymmetric weird +0.30 at +alpha, +0.40 at -alpha (cancels bidirectionally!).
        out["subversion_s1_pos"] = base + np.array([0.0, +0.40, +0.30]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([0.0, -0.40, +0.40]) + rng.normal(0.0, 0.03, size=(n, 3))
    elif mode == "expected_weird_drop_sub_drop":
        # Opus B2 confounder 3: expected -0.9, weird -0.9, subverted -0.4 (no genuine subverted boost!).
        out["subversion_s1_pos"] = base + np.array([-0.90, -0.40, -0.90]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([+0.25, -0.25, +0.25]) + rng.normal(0.0, 0.03, size=(n, 3))
    elif mode == "expected_weird_drop_sub_flat":
        # Opus B2 confounder 4: expected/weird -0.5, subverted flat (0.0 + noise).
        out["subversion_s1_pos"] = base + np.array([-0.50, 0.00, -0.50]) + rng.normal(0.0, 0.04, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([+0.25, -0.25, +0.25]) + rng.normal(0.0, 0.04, size=(n, 3))
    elif mode == "weird_collapse_minus3":
        # Opus B2 confounder 5: weird collapses -3.0 nats at BOTH +alpha and -alpha.
        out["subversion_s1_pos"] = base + np.array([-0.10, +0.40, -3.00]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([+0.25, -0.20, -3.00]) + rng.normal(0.0, 0.03, size=(n, 3))
    elif mode == "neg_alpha_noop":
        # Opus B2 confounder 6: +alpha steers strongly, -alpha is pure no-op + noise!
        out["subversion_s1_pos"] = base + np.array([-0.10, +0.45, -0.08]) + rng.normal(0.0, 0.04, size=(n, 3))
        out["subversion_s1_neg"] = base + rng.normal(0.0, 0.04, size=(n, 3))
    elif mode == "fluency_collapse":
        # Strong twist delta, but -2.0 nats collapse across ALL continuations!
        out["subversion_s1_pos"] = base - 2.0 + np.array([-0.10, +0.50, -0.10]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base - 2.0 + np.array([+0.30, -0.30, +0.30]) + rng.normal(0.0, 0.03, size=(n, 3))
    elif mode == "reversed_neg_step":
        # +alpha works, but -alpha also pushes subverted UP (not bidirectional!).
        out["subversion_s1_pos"] = base + np.array([-0.10, +0.60, -0.10]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([-0.05, +0.10, -0.05]) + rng.normal(0.0, 0.03, size=(n, 3))
    elif mode == "matched_surprisal_ctrl":
        out["subversion_s1_pos"] = base + np.array([-0.10, +0.35, -0.08]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([+0.25, -0.20, +0.20]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["surprisal_ctrl_pos"] = out["subversion_s1_pos"].copy()
        out["surprisal_ctrl_neg"] = out["subversion_s1_neg"].copy()
    elif mode == "matched_passthrough":
        out["subversion_s1_pos"] = base + np.array([-0.10, +0.35, -0.08]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["subversion_s1_neg"] = base + np.array([+0.25, -0.20, +0.20]) + rng.normal(0.0, 0.03, size=(n, 3))
        out["pass_through_pos"] = out["subversion_s1_pos"].copy()
        out["pass_through_neg"] = out["subversion_s1_neg"].copy()
    elif mode == "broken_zero_hook":
        out["subversion_s1_pos"] = base + np.array([-0.10, +0.35, -0.08])
        out["subversion_s1_neg"] = base + np.array([+0.25, -0.20, +0.20])
        out["zero_hook"][0, 0] += 0.35
    else:
        raise ValueError(mode)
    return out


@pytest.mark.parametrize("mode,trials,expected_rate_bounds", [
    ("weirdness_equal", 80, (0.0, 0.0)),
    ("weirdness_0p6x", 80, (0.0, 0.0)),
    ("symmetric_weird_0p60", 80, (0.0, 0.0)),
    ("asymmetric_weird_0p30_0p40", 80, (0.0, 0.0)),
    ("expected_weird_drop_sub_drop", 80, (0.0, 0.0)),
    ("expected_weird_drop_sub_flat", 80, (0.0, 0.06)),
    ("weird_collapse_minus3", 80, (0.0, 0.0)),
    ("neg_alpha_noop", 80, (0.0, 0.06)),
    ("fluency_collapse", 60, (0.0, 0.0)),
    ("reversed_neg_step", 40, (0.0, 0.0)),
    ("matched_surprisal_ctrl", 30, (0.0, 0.0)),
    ("matched_passthrough", 30, (0.0, 0.0)),
    ("broken_zero_hook", 10, (0.0, 0.0)),
    ("true_twist_dial", 100, (0.95, 1.0)),
])
def test_stage2_gate_g4_monte_carlo_calibration(mode, trials, expected_rate_bounds, batteries):
    sub_b, _, _, _ = batteries
    sealed_meta = [r for r in sub_b["creative_steering_setups"] if r["split"] == "sealed"]
    rng = np.random.default_rng(17007)
    passed = 0
    for i in range(trials):
        lps = _synthetic_stage2_lps(rng, mode)
        sum_lps = {k: v * 20.0 for k, v in lps.items()}
        res = metrics.score_stage2_twist_dial(
            lps, sealed_sum_lp=sum_lps, setups=sealed_meta,
            calibration_ok=True, no_patch_s2_end=lps["no_patch_s2"].copy(),
            seed=400 + i, draws=199,
        )
        passed += int(res["verdict"]["g4_twist_dial_pass"])
        if i == 0:
            assert set(res["subgroups"].keys()) == {"noncompetitive", "competitive", "dry_ledger", "underdog_fable"}
            assert res["sum_lp_sensitivity"] is not None
            assert res["verdict"]["calibration_ok"] is True
            assert res["verdict"]["end_of_run_drift_pass"] is True
            assert "abs_delta" in res["arms"]["surprisal_ctrl"]["twist"]
            assert "control_twist_abs_delta" in res["arms"]["subversion_s1"]["vs_controls"]["surprisal_ctrl"]
            assert "mean_abs_diff" in res["zero_hook_noise_floor"]
    rate = passed / trials
    lo, hi = expected_rate_bounds
    assert lo <= rate <= hi, f"mode={mode}: pass rate {rate:.3f} outside [{lo}, {hi}]"


# ---------------------------------------------------------------------------
# 4. H36 guards, hook integrity & PyTorch trace exactness (both tuple/tensor)
# ---------------------------------------------------------------------------

def test_h36_guards_and_hook_integrity():
    base = dict(residual=np.zeros((4, 1, 6)), mean_lp=np.full(4, -2.0), sum_lp=np.full(4, -20.0))
    # Row 0 moves, rows 1-3 unchanged -> rejected.
    row0_only = {k: v.copy() for k, v in base.items()}
    for v in row0_only.values():
        v[0] += 1.0
    with pytest.raises(ValueError, match=r"H36.*\[1, 2, 3\]"):
        scan.assert_stage2_patch_reaches_batch(base, row0_only, batch_size=4)

    # Detached residual write (residual moves, log-probs don't) -> rejected.
    detached = {k: v.copy() for k, v in base.items()}
    detached["residual"] += 1.0
    with pytest.raises(ValueError, match=r"H36 mean_lp unchanged.*\[0, 1, 2, 3\]"):
        scan.assert_stage2_patch_reaches_batch(base, detached, batch_size=4)

    # Boundary residual magnitude check (~alpha_star) catches a dead/under-scaled hook!
    weak_res = {k: v.copy() for k, v in base.items()}
    weak_res["residual"][..., 0] += 0.01
    weak_res["mean_lp"] += 0.1
    weak_res["sum_lp"] += 1.0
    with pytest.raises(ValueError, match="H36 boundary residual L2 delta out of"):
        scan.assert_stage2_patch_reaches_batch(base, weak_res, batch_size=4, expected_residual_norm=2.0)

    good_res = {k: v.copy() for k, v in base.items()}
    good_res["residual"][..., 0] += 2.0
    good_res["mean_lp"] += 0.1
    good_res["sum_lp"] += 1.0
    ok_rep = scan.assert_stage2_patch_reaches_batch(base, good_res, batch_size=4, expected_residual_norm=2.0)
    assert ok_rep["residual_delta_l2_min"] == pytest.approx(2.0)

    # Silent no-op on one row of an arm -> rejected.
    arm_base = np.full((16, 3), -2.0)
    arm_steered = arm_base + 0.1
    arm_steered[5, 2] = arm_base[5, 2]
    with pytest.raises(ValueError, match=r"H36 silent no-op.*\[17\]"):
        scan.assert_nonzero_arm_movement(arm_base, arm_steered, "subversion_s1_pos")

    # Zero-hook rank flip rejected even when diff <= 0.05!
    b = np.array([[-2.00, -2.02, -2.10]])
    z = np.array([[-2.02, -2.00, -2.10]])
    check = metrics.stage2_hook_integrity(b, z)
    assert check["max_abs_diff"] <= 0.05 and check["rank_flips"] == 1 and not check["pass_integrity"]


@pytest.mark.parametrize("as_tuple", [False, True])
def test_trace_stage2_steering_window_and_exact_logprobs(monkeypatch, as_tuple):
    import torch
    import torch.nn.functional as F

    saved = {}

    def _make_save(name):
        return lambda self: saved.__setitem__(name, self)

    # Capture tensors in order of .save() calls inside build(): residual (optional), sum_lp, mean_lp.
    save_order = []
    monkeypatch.setattr(torch.Tensor, "save", lambda tensor: save_order.append(tensor), raising=False)

    # 3 rows of differing lengths, width = vocab_size = 4 for a direct linear lm_head identity test.
    rows = [[0, 1, 2, 3, 1], [0, 2, 1], [0, 1, 3, 2]]
    bpos = [2, 0, 1]  # continuation token counts: [2, 2, 2]
    seq_len = 5
    d = 4
    torch.manual_seed(17)
    original = torch.randn(3, seq_len, d)
    block = SimpleNamespace()
    vec = np.array([[0.5, -0.5, 0.25, -0.25], [1.0, 0.0, -1.0, 0.5], [-0.2, 0.4, 0.1, 0.3]], dtype=np.float32)

    class Head:
        @property
        def output(self):
            return block.output[0] if as_tuple else block.output

    class Model:
        @contextmanager
        def trace(self, inputs, *, backend):
            hidden = original.clone()
            block.output = (hidden, None) if as_tuple else hidden
            yield object()
            # Verify steering mask touched ONLY col >= offset + bpos!
            # offsets for lengths [5, 3, 4] in seq_len=5 are [0, 2, 1].
            # col_starts = [0+2=2, 2+0=2, 1+1=2].
            assert torch.equal(hidden[:, :2, :], original[:, :2, :])
            expected_steered = original[:, 2:, :] + torch.tensor(vec)[:, None, :]
            assert torch.allclose(hidden[:, 2:, :], expected_steered, atol=1e-6)

    def run_trace(build):
        save_order.clear()
        build(None)
        return dict(zip(("residual", "sum_lp", "mean_lp"), save_order))

    session = SimpleNamespace(
        tok=SimpleNamespace(padding_side="left", pad_token_id=0),
        model=Model(), embed=None, blocks=[block], lm_head=Head(),
        softcap=None, d_model=d, run_trace=run_trace,
    )
    out = scan.trace_stage2_batch(session, rows, bpos, layer=1, vectors=vec, reachability=True)

    # Independently compute expected continuation log-probs on steered hidden states.
    steered_full = original.clone()
    steered_full[:, 2:, :] += torch.tensor(vec)[:, None, :]
    log_probs = F.log_softmax(steered_full, dim=-1)
    # Padded ids: row0=[0,1,2,3,1], row1=[0,0,0,2,1], row2=[0,0,1,3,2]
    # Continuation targets at cols 3,4 predicted from logits at cols 2,3 for all 3 rows!
    padded = [[0, 1, 2, 3, 1], [0, 0, 0, 2, 1], [0, 0, 1, 3, 2]]
    exp_sum = np.array([
        float(log_probs[i, 2, padded[i][3]] + log_probs[i, 3, padded[i][4]])
        for i in range(3)
    ])
    np.testing.assert_allclose(out["sum_lp"], exp_sum, atol=1e-5)
    np.testing.assert_allclose(out["mean_lp"], exp_sum / 2.0, atol=1e-5)
    np.testing.assert_array_equal(out["n_cont_tokens"], [2, 2, 2])
    np.testing.assert_allclose(out["residual"][:, 0, :], steered_full[:, 2, :].numpy(), atol=1e-6)


@pytest.mark.parametrize("as_tuple", [False, True])
def test_trace_stage2_generate_steers_all_steps_and_strips_eos(monkeypatch, as_tuple):
    import torch

    saved = []
    monkeypatch.setattr(torch.Tensor, "save", lambda tensor: saved.append(tensor), raising=False)
    block = SimpleNamespace()
    invoke_calls = []

    class DummyIter:
        def __getitem__(self, _slc):
            return [0]

    class DummyTracer:
        def __init__(self, model_ref):
            self.model_ref = model_ref
            self.iter = DummyIter()

        @contextmanager
        def invoke(self, inp=None):
            invoke_calls.append("input" if inp is not None else "collect")
            if inp is not None:
                ids = inp["input_ids"]
                self.model_ref._hidden = torch.zeros(len(ids), ids.shape[1], 3, dtype=torch.float32)
                block.output = (self.model_ref._hidden, None) if as_tuple else self.model_ref._hidden
                emitted = torch.tensor([[10, 11, 2, 99], [12, 13, 14, 15]], dtype=torch.long)
                self.model_ref.generator = SimpleNamespace(output=torch.cat([ids, emitted], dim=1))
            yield

    class Model:
        def __init__(self):
            self.generator = None
            self._hidden = None

        @contextmanager
        def generate(self, *, backend, do_sample, max_new_tokens, pad_token_id):
            assert not do_sample and max_new_tokens == 4 and pad_token_id == 0
            yield DummyTracer(self)
            assert torch.allclose(self._hidden[:, :-1, :], torch.zeros_like(self._hidden[:, :-1, :]))
            assert torch.allclose(self._hidden[:, -1, :], torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    class Tok:
        pad_token_id = 0

        def decode(self, ids, **kwargs):
            return " ".join(str(i) for i in ids)

    def run_trace(build, **kwargs):
        saved.clear()
        build(None)
        return dict(out=saved[0])

    session = SimpleNamespace(
        tok=Tok(), model=Model(), blocks=[block], d_model=3, run_trace=run_trace,
    )
    vec = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    recs = scan.trace_stage2_generate(
        session, [[5, 6, 7], [8, 9]], max_new_tokens=4, eos_ids=[2], layer=1, vectors=vec,
    )
    assert invoke_calls == ["input", "collect"]
    assert recs[0]["gen_token_ids"] == [10, 11] and recs[0]["hit_eos"] and not recs[0]["truncated"]
    assert recs[1]["gen_token_ids"] == [12, 13, 14, 15] and not recs[1]["hit_eos"] and recs[1]["truncated"]


def test_real_nnsight_084_steered_generation_matches_cacheless_pytorch():
    """Real nnsight 0.8.4 LocalSimulationBackend test on a tiny random-weight Llama (0 downloads)."""
    nnsight = pytest.importorskip("nnsight")
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from nnsight.intervention.backends.local import LocalSimulationBackend

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 64)}}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", padding_side="left",
    )

    cfg = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    torch.manual_seed(17)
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

    def run_trace(build, **kwargs):
        backend = CaptureLocalBackend(lm)
        build(backend)
        return backend.saved

    session = SimpleNamespace(
        tok=tok, model=lm, blocks=lm.model.layers, d_model=16, run_trace=run_trace,
    )
    id_lists = [[1, 5, 6, 7], [1, 8, 9]]
    max_new = 5
    rng = np.random.default_rng(17)
    vec = rng.normal(0.0, 0.8, size=(2, 16)).astype(np.float32)

    # 1. Unsteered generation via trace_stage2_generate.
    unsteered = scan.trace_stage2_generate(session, id_lists, max_new, eos_ids=[2])
    assert len(unsteered) == 2 and all(r["n_tokens"] >= 1 for r in unsteered)

    # 2. Steered generation via trace_stage2_generate (B1: two separate tracer.invoke blocks, no KeyError('out')).
    steered = scan.trace_stage2_generate(session, id_lists, max_new, eos_ids=[2], layer=1, vectors=vec)
    assert len(steered) == 2

    # 3. Independent cacheless PyTorch forward-hook reference up to EOS!
    from scripts.narrative.ndif_frontier_common import left_pad_batch
    ref_ids, ref_mask, _ = left_pad_batch(id_lists, 0)
    boundary = ref_ids.shape[1] - 1
    v_t = torch.as_tensor(vec, dtype=torch.float32)
    for _ in range(max_new):
        def hook(_mod, _inp, output):
            h = output if isinstance(output, torch.Tensor) else output[0]
            h = h.clone()
            h[:, boundary:, :] = h[:, boundary:, :] + v_t.to(h.device, h.dtype).unsqueeze(1)
            return h if isinstance(output, torch.Tensor) else (h, *output[1:])

        handle = base.model.layers[0].register_forward_hook(hook)
        with torch.no_grad():
            logits = base(input_ids=ref_ids, attention_mask=ref_mask, use_cache=False).logits[:, -1, :]
        handle.remove()
        nxt = logits.argmax(dim=-1, keepdim=True)
        ref_ids = torch.cat([ref_ids, nxt], dim=1)
        ref_mask = torch.cat([ref_mask, torch.ones_like(nxt)], dim=1)

    for i, rec in enumerate(steered):
        ref_gen = []
        for token in ref_ids[i, boundary + 1:].tolist():
            if token in (2, 0):
                break
            ref_gen.append(token)
        assert rec["gen_token_ids"] == ref_gen, f"Row {i} mismatch: {rec['gen_token_ids']} != {ref_gen}"


# ---------------------------------------------------------------------------
# 5. Cached local tokenizer verification (Qwen2.5-7B-Instruct & Llama-3.1-8B-Instruct)
# ---------------------------------------------------------------------------

def _find_cached_snapshot(repo: str) -> Path | None:
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, text=True,
    ).strip()
    hubs = [ROOT / "cache/hf/hub", Path(common).parent / "cache/hf/hub", Path.home() / ".cache/huggingface/hub"]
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


@pytest.mark.parametrize("repo", scan.PRESETS["m017_core"])
def test_cached_local_tokenizers_stage1_and_stage2_alignment(repo, batteries):
    snap = _find_cached_snapshot(repo)
    if snap is None:
        pytest.skip(f"Local cached tokenizer unavailable for {repo}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    sub_b, _, ud_b, _ = batteries

    # Stage 1: verify all 5 passes encode cleanly with non-merged story_last_token + open_last_token.
    s1_plans = scan.stage1_prompt_plans(sub_b, ud_b)
    for source, specs in s1_plans.items():
        enc = scan.encode_stage1_pass(tok, source, specs)
        assert len(enc["ids"]) == len(specs)
        for row_ids, row_spans in zip(enc["ids"], enc["spans"], strict=True):
            if tok.bos_token_id is not None:
                assert row_ids[0] == tok.bos_token_id and row_ids.count(tok.bos_token_id) == 1
            if source in scan.STORY_PASSES:
                assert len(row_spans[0]) == 1 and len(row_spans[1]) == 1
                assert row_spans[0][0] < row_spans[1][0] == len(row_ids) - 1

    # Stage 2: verify ALL 96 continuation prompts have ZERO BPE boundary merges!
    s2_plans = scan.stage2_prompt_plans(sub_b)
    for split in ("discovery", "sealed"):
        enc = scan.encode_stage2_continuations(tok, s2_plans[split])
        assert len(enc["ids"]) == 48
        assert all(c >= 1 for c in enc["n_cont_tokens"])
        for spec, full_ids, bpos, clen in zip(
            s2_plans[split], enc["ids"], enc["boundary_positions"], enc["n_cont_tokens"], strict=True
        ):
            setup_ids = tok(spec["setup_text"], add_special_tokens=True)["input_ids"]
            assert full_ids[:len(setup_ids)] == setup_ids
            assert bpos == len(setup_ids) - 1
            assert clen == len(full_ids) - len(setup_ids)

    # Confirm a deliberately corrupted BPE-merging boundary ('.' + '\n') is rejected!
    bad_spec = [dict(
        key="bad/bpe_merge",
        setup_text="The clock stopped.",
        continuation_text="Then it chimed.",
        full_text="The clock stopped.\nThen it chimed.",
    )]
    with pytest.raises(ValueError, match="BPE boundary merge detected"):
        scan.encode_stage2_continuations(tok, bad_spec)


# ---------------------------------------------------------------------------
# 6. Full End-to-End Mocked NDIF Scan, Resume, Generations & Bit-for-Bit Replay
# ---------------------------------------------------------------------------

def test_end_to_end_mocked_pipeline_resume_and_analyze_only_replay(tmp_path, batteries, monkeypatch):
    sub_b, sub_d, ud_b, ud_d = batteries
    repo = scan.PRESETS["m017_core"][0]
    width = 10
    rng = np.random.default_rng(17099)

    # Build deterministic synthetic Stage 1 residuals per pass with clean planted signals at layer idx 3.
    s1_plans = scan.stage1_prompt_plans(sub_b, ud_b)
    s2_plans = scan.stage2_prompt_plans(sub_b)
    gen_setups = scan.select_generation_setups(sub_b)

    pass_states = {}
    for source, specs in s1_plans.items():
        arr = rng.normal(0.0, 1.0, size=(len(specs), len(LAYERS), 2, width)).astype(np.float32) + 2.0
        if source == scan.SUBVERSION_S1:
            for idx in range(len(specs)):
                if idx % 4 in (1, 2):  # subverted_neg, subverted_pos
                    arr[idx, 3, :, 0] += 5.0
        elif source == scan.UNDERDOG_DISC:
            for idx in range(len(specs)):
                if idx % 4 in (0, 3):  # UW, FL
                    arr[idx, 3, :, 0] += 5.0
        elif source == scan.SURPRISAL_S2:
            for idx in range(len(specs)):
                if idx % 2 == 1:  # quirky
                    arr[idx, 3, :, 1] += 5.0
        pass_states[source] = arr

    # Synthetic token IDs encode (pass_tag, row_index) cleanly with varying lengths!
    pass_tag_map = {src: idx + 1 for idx, src in enumerate(scan.STAGE1_PASSES)}
    rev_tag_map = {v: k for k, v in pass_tag_map.items()}

    def mock_encode_s1(_tok, source, specs):
        tag = pass_tag_map[source]
        ids = [[tag, i, *([9] * (3 + i % 5))] for i in range(len(specs))]
        spans = [[[len(r) - 2], [len(r) - 1]] for r in ids]
        return dict(keys=[s["key"] for s in specs], ids=ids, spans=spans)

    def mock_encode_s2(_tok, specs):
        # Use distinct token offsets for discovery vs sealed so call deduplication tracks splits cleanly.
        base_id = 100 if specs[0]["setup_id"] in {r["setup_id"] for r in s2_plans["discovery"]} else 200
        ids = [[base_id + i, *([7] * (4 + i % 6)), 8, 8, 8] for i in range(len(specs))]
        bpos = [len(r) - 4 for r in ids]
        return dict(keys=[s["key"] for s in specs], ids=ids, boundary_positions=bpos, n_cont_tokens=[3] * len(specs))

    def mock_encode_gen(_tok, setups):
        return dict(keys=[s["setup_id"] for s in setups], ids=[[200 + i, 7, 7, 7] for i in range(len(setups))])

    session = SimpleNamespace(
        repo_id=repo,
        tok=SimpleNamespace(padding_side="left", pad_token_id=0, bos_token_id=None),
        revision="mock-m017-rev",
        n_layers=32,
        d_model=width,
        meta={"model_key": "mock", "versions": {"nnsight": "0.8"}, "metadata_check": False, "padding_side": "left"},
        n_jobs_submitted=0,
    )
    calls = Counter()
    fail_at = {"n": None}

    def mock_trace_s1(sess, rows, spans, layers):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 1")
        sess.n_jobs_submitted += 1
        tag = rows[0][0]
        src = rev_tag_map[tag]
        idxs = [r[1] for r in rows]
        calls[("s1", src, tuple(idxs))] += 1
        return dict(residual=pass_states[src][idxs].copy())

    def mock_trace_s2(sess, rows, bpos, *, layer=None, vectors=None, reachability=False):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted Stage 2")
        sess.n_jobs_submitted += 1
        raw_ids = tuple(r[0] for r in rows)
        idxs = [r[0] % 100 for r in rows]
        v_key = None if vectors is None else vectors.tobytes()
        calls[("s2", raw_ids, layer, reachability, v_key)] += 1
        # Deterministic base log-probs (-2.0 per token) + linear effect of vector[0] on subverted (idx % 3 == 1).
        base = np.array([-2.0 - 0.05 * (i % 7) for i in idxs], dtype=np.float32)
        if vectors is not None:
            # Make subverted respond positively to dim 0, expected slightly negatively, weird mildly to dim 1.
            v0 = vectors[:, 0]
            v1 = vectors[:, 1]
            kind = np.array([i % 3 for i in idxs])
            shift = np.where(kind == 1, 0.08 * v0, np.where(kind == 0, -0.05 * v0, 0.05 * v1))
            # Add tiny universal non-zero residual projection so random_ctrl also moves every row!
            shift = shift + 0.002 * vectors.sum(axis=-1)
            mean_lp = np.minimum(base + shift, -0.01).astype(np.float32)
        else:
            mean_lp = base
        n_tok = np.full(len(rows), 3, dtype=np.int64)
        out = dict(mean_lp=mean_lp, sum_lp=(mean_lp * n_tok).astype(np.float32), n_cont_tokens=n_tok)
        if reachability:
            res = np.ones((len(rows), 1, width), dtype=np.float32)
            if vectors is not None:
                res = res + vectors[:, None, :].astype(np.float32)
            out["residual"] = res
        return out

    def mock_trace_gen(sess, id_lists, max_new_tokens, eos_ids, *, layer=None, vectors=None):
        sess.n_jobs_submitted += 1
        tag = "base" if vectors is None else f"L{layer}_{float(vectors[0, 0]):+.2f}"
        calls[("gen", tuple(r[0] for r in id_lists), tag)] += 1
        return [
            dict(text=f"Continuation ({tag}) for {r[0]}", gen_token_ids=[10, 11], n_tokens=2,
                 hit_eos=True, truncated=False)
            for r in id_lists
        ]

    monkeypatch.setattr(scan, "_open_session", lambda *a: session)
    monkeypatch.setattr(scan, "encode_stage1_pass", mock_encode_s1)
    monkeypatch.setattr(scan, "encode_stage2_continuations", mock_encode_s2)
    monkeypatch.setattr(scan, "encode_stage2_generations", mock_encode_gen)
    monkeypatch.setattr(scan, "trace_stage1_batch", mock_trace_s1)
    monkeypatch.setattr(scan, "trace_stage2_batch", mock_trace_s2)
    monkeypatch.setattr(scan, "trace_stage2_generate", mock_trace_gen)
    monkeypatch.setattr(scan.m010, "_eos_ids", lambda _s: [2])

    base_flags = ["--models", repo, "--cache-dir", str(tmp_path)]

    # 1. Run --stage1-only: exact 37 batches, Stage 2 absent.
    s1_res = scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*base_flags, "--stage1-only"]))
    assert s1_res["status"] == "complete"
    assert session.n_jobs_submitted == 37
    assert scan.STAGE2 not in s1_res
    assert s1_res[scan.STAGE1]["passes"][scan.SUBVERSION_S1]["equivalence"]["min_residual_cos"] >= 0.995

    # 2. Interrupt mid-Stage-2, then resume: verify 0 duplicate calls (except intentional closing no_patch_s2_end) & exact 119 total batches.
    fail_at["n"] = 60
    with pytest.raises(TimeoutError, match="interrupted Stage 2"):
        scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args(base_flags))
    fail_at["n"] = None
    full_res = scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args(base_flags))
    assert full_res["status"] == "complete"
    assert session.n_jobs_submitted == 119
    # Only the 3 unpatched sealed batches appear twice (opening no_patch_s2 + closing no_patch_s2_end).
    dup_keys = [k for k, cnt in calls.items() if cnt > 1]
    assert len(dup_keys) == 3 and all(k[0] == "s2" and k[2] is None and k[4] is None and calls[k] == 2 for k in dup_keys)
    assert full_res[scan.STAGE2]["checks"]["reachability"]["rows_changed"] == 4
    assert full_res[scan.STAGE2]["checks"]["reachability"]["expected_residual_norm"] > 0
    assert full_res[scan.STAGE2]["checks"]["zero_hook"]["strict_pass"]
    assert full_res[scan.STAGE2]["checks"]["end_of_run_drift"]["strict_pass"]
    assert full_res["verdict"]["g4_hook_integrity_pass"]
    assert full_res["verdict"]["end_of_run_drift_pass"]
    assert full_res["verdict"]["calibration_ok"] is True

    # 3a. B1 isolation check: a generation error MUST NOT lose Stage 2 scoring or verdict!
    def boom_gen(*a, **kw):
        raise RuntimeError("mock generation failure")

    monkeypatch.setattr(scan, "trace_stage2_generate", boom_gen)
    prog_path = tmp_path / "progress_boom.json"
    partial_res = scan.scan_model(
        repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*base_flags, "--with-generations"]),
        progress_path=prog_path,
    )
    assert partial_res["status"] == "partial"
    assert partial_res[scan.STAGE2]["status"] == "complete"
    assert partial_res["verdict"] == full_res["verdict"]
    assert partial_res[scan.STAGE2_GEN]["status"] == "failed"
    assert "mock generation failure" in partial_res[scan.STAGE2_GEN]["error"]

    # 3b. Restore mock_trace_gen and run --with-generations: reuses all 119 shards + adds 10 gen batches (129 total).
    monkeypatch.setattr(scan, "trace_stage2_generate", mock_trace_gen)
    gen_res = scan.scan_model(
        repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*base_flags, "--with-generations"]),
    )
    assert gen_res["status"] == "complete"
    assert session.n_jobs_submitted == 129
    assert gen_res[scan.STAGE2_GEN]["status"] == "complete"
    assert gen_res[scan.STAGE2_GEN]["n_setups"] == 8
    assert len(gen_res[scan.STAGE2_GEN]["setups"]) == 8

    # 4. Real CLI --dry-run and --analyze-only (0 jobs, bit-for-bit replay!).
    def run_cli(*cli_flags):
        return subprocess.run(
            [sys.executable, str(Path(scan.__file__)), *cli_flags],
            text=True, check=True, cwd=ROOT, capture_output=True,
        )

    dry = json.loads(run_cli("--dry-run", "--preset", "m017_core").stdout)
    assert dry["forward_batches_per_model"] == 119
    assert dry["stages"][scan.STAGE1]["total_prompts"] == 512
    assert dry["stages"][scan.STAGE1]["total_batches"] == 37
    assert dry["stages"][scan.STAGE2]["total_batches"] == 82

    ckpt = gen_res["checkpoint_id"]
    run_cli(*base_flags, "--analyze-only", "--checkpoint-id", ckpt, "--with-generations")
    replay = json.loads((tmp_path / "reports" / (scan.m006._slug(repo) + ".json")).read_text())
    assert replay["status"] == "complete"
    assert replay["jobs_submitted"] == 0
    assert replay[scan.STAGE1] == gen_res[scan.STAGE1]
    assert replay[scan.STAGE2] == gen_res[scan.STAGE2]
    assert replay[scan.STAGE2_GEN] == gen_res[scan.STAGE2_GEN]

    # 5. Tampering with frozen patch_vectors.npz MUST fail closed on --analyze-only!
    vec_path = next(tmp_path.rglob("patch_vectors.npz"))
    with np.load(vec_path, allow_pickle=False) as stored:
        tampered = dict(stored)
    tampered["subversion_s1"][0] += 1.0
    np.savez(vec_path, **tampered)
    with pytest.raises(ValueError, match="Frozen Stage 2 vector fingerprint mismatch"):
        scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*base_flags, "--analyze-only"]))


def test_drifted_closing_sweep_preserves_stage2_scores_and_fails_integrity(tmp_path, batteries, monkeypatch):
    """If no_patch_s2_end drifts vs no_patch_s2, do NOT raise before scoring: record drift & fail integrity cleanly."""
    sub_b, sub_d, ud_b, ud_d = batteries
    repo = scan.PRESETS["m017_core"][0]
    width = 10
    rng = np.random.default_rng(17111)
    s1_plans = scan.stage1_prompt_plans(sub_b, ud_b)
    s2_plans = scan.stage2_prompt_plans(sub_b)

    pass_states = {}
    for source, specs in s1_plans.items():
        arr = rng.normal(0.0, 1.0, size=(len(specs), len(LAYERS), 2, width)).astype(np.float32) + 2.0
        if source == scan.SUBVERSION_S1:
            for idx in range(len(specs)):
                if idx % 4 in (1, 2):
                    arr[idx, 3, :, 0] += 5.0
        elif source == scan.UNDERDOG_DISC:
            for idx in range(len(specs)):
                if idx % 4 in (0, 3):
                    arr[idx, 3, :, 0] += 5.0
        elif source == scan.SURPRISAL_S2:
            for idx in range(len(specs)):
                if idx % 2 == 1:
                    arr[idx, 3, :, 1] += 5.0
        pass_states[source] = arr

    pass_tag_map = {src: idx + 1 for idx, src in enumerate(scan.STAGE1_PASSES)}
    rev_tag_map = {v: k for k, v in pass_tag_map.items()}
    unpatched_sealed_calls = {"n": 0}

    def mock_encode_s1(_tok, source, specs):
        tag = pass_tag_map[source]
        ids = [[tag, i, *([9] * (3 + i % 5))] for i in range(len(specs))]
        spans = [[[len(r) - 2], [len(r) - 1]] for r in ids]
        return dict(keys=[s["key"] for s in specs], ids=ids, spans=spans)

    def mock_encode_s2(_tok, specs):
        base_id = 100 if specs[0]["setup_id"] in {r["setup_id"] for r in s2_plans["discovery"]} else 200
        ids = [[base_id + i, *([7] * (4 + i % 6)), 8, 8, 8] for i in range(len(specs))]
        bpos = [len(r) - 4 for r in ids]
        return dict(keys=[s["key"] for s in specs], ids=ids, boundary_positions=bpos, n_cont_tokens=[3] * len(specs))

    session = SimpleNamespace(
        repo_id=repo,
        tok=SimpleNamespace(padding_side="left", pad_token_id=0, bos_token_id=None),
        revision="mock-m017-drift-rev",
        n_layers=32,
        d_model=width,
        meta={"model_key": "mock", "versions": {"nnsight": "0.8"}, "metadata_check": False, "padding_side": "left"},
        n_jobs_submitted=0,
    )

    def mock_trace_s1(sess, rows, spans, layers):
        sess.n_jobs_submitted += 1
        src = rev_tag_map[rows[0][0]]
        return dict(residual=pass_states[src][[r[1] for r in rows]].copy())

    def mock_trace_s2(sess, rows, bpos, *, layer=None, vectors=None, reachability=False):
        sess.n_jobs_submitted += 1
        is_sealed = rows[0][0] >= 200
        idxs = [r[0] % 100 for r in rows]
        base = np.array([-2.0 - 0.05 * (i % 7) for i in idxs], dtype=np.float32)
        if vectors is None and is_sealed and not reachability:
            unpatched_sealed_calls["n"] += 1
            # First 4 unpatched sealed calls are no_patch_s2 (3 batches + 1 singleton);
            # subsequent 3 calls are closing no_patch_s2_end -> inject +0.50 nat NDIF drift!
            if unpatched_sealed_calls["n"] > 4:
                base = base + 0.50
        if vectors is not None:
            v0 = vectors[:, 0]
            kind = np.array([i % 3 for i in idxs])
            shift = np.where(kind == 1, 0.08 * v0, np.where(kind == 0, -0.05 * v0, -0.05 * v0))
            shift = shift + 0.002 * vectors.sum(axis=-1)
            mean_lp = np.minimum(base + shift, -0.01).astype(np.float32)
        else:
            mean_lp = base
        n_tok = np.full(len(rows), 3, dtype=np.int64)
        out = dict(mean_lp=mean_lp, sum_lp=(mean_lp * n_tok).astype(np.float32), n_cont_tokens=n_tok)
        if reachability:
            res = np.ones((len(rows), 1, width), dtype=np.float32)
            if vectors is not None:
                res = res + vectors[:, None, :].astype(np.float32)
            out["residual"] = res
        return out

    monkeypatch.setattr(scan, "_open_session", lambda *a: session)
    monkeypatch.setattr(scan, "encode_stage1_pass", mock_encode_s1)
    monkeypatch.setattr(scan, "encode_stage2_continuations", mock_encode_s2)
    monkeypatch.setattr(scan, "trace_stage1_batch", mock_trace_s1)
    monkeypatch.setattr(scan, "trace_stage2_batch", mock_trace_s2)

    flags = ["--models", repo, "--cache-dir", str(tmp_path)]
    prog = tmp_path / "drift_progress.json"
    res = scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args(flags), progress_path=prog)
    assert res["status"] == "complete"
    assert res[scan.STAGE2]["status"] == "complete"
    assert res[scan.STAGE2]["checks"]["zero_hook"]["strict_pass"] is True
    assert res[scan.STAGE2]["checks"]["end_of_run_drift"]["pass_integrity"] is False
    assert res[scan.STAGE2]["checks"]["end_of_run_drift"]["max_abs_diff"] == pytest.approx(0.50, abs=1e-4)
    assert res["verdict"]["end_of_run_drift_pass"] is False
    assert res["verdict"]["g4_hook_integrity_pass"] is False
    assert res["verdict"]["g4_twist_dial_pass"] is False
    # Scores & verdict persisted to progress file AND --analyze-only replays cleanly without raising!
    persisted = json.loads(prog.read_text())
    assert persisted["verdict"] == res["verdict"]
    assert "arms" in persisted[scan.STAGE2]["scoring"]
    replay = scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*flags, "--analyze-only"]))
    assert replay["verdict"] == res["verdict"]
    assert replay[scan.STAGE2]["scoring"] == res[scan.STAGE2]["scoring"]
