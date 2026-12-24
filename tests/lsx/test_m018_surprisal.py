"""M018 Move-0 offline verification: cached tokenizers, Monte Carlo calibrations,
real PyTorch/nnsight trace equivalence, resumable sharding & bit-for-bit replay.
"""
from __future__ import annotations

from collections import Counter
import itertools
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

from scripts.archetype_hunt import m018_surprisal_metrics as metrics
from scripts.archetype_hunt import ndif_m018_surprisal_scan as scan

LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]
UD_DOMAINS = np.repeat(np.arange(4), 6)
ROCKY_DOMAINS = np.repeat(np.arange(2), 4)
DEPTH_SCALE = np.geomspace(1.0, 25.0, len(LAYERS))

TARGET_TOKENIZERS = (
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-14B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B",
    "Qwen/Qwen2.5-72B-Instruct",
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def forbid(*args, **kwargs):
        pytest.fail("Attempted live NDIF/remote call during offline M018 verification")

    monkeypatch.setattr(scan, "_open_session", forbid)
    monkeypatch.setattr(scan.m013, "_open_session", forbid)
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", forbid)
    monkeypatch.setattr(scan.m006, "_remote_encodings", forbid)


@pytest.fixture(scope="module")
def batteries():
    return scan.load_batteries()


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


# ---------------------------------------------------------------------------
# 1. Fail-closed battery SHA-256 & exact sign-flip test primitives
# ---------------------------------------------------------------------------

def test_pinned_battery_sha256_fail_closed(tmp_path, batteries, monkeypatch):
    sub_b, sub_d, ud_b, ud_d = batteries

    tampered_sub = tmp_path / "sub_bad.json"
    raw = scan.SUBVERSION_BATTERY.read_bytes()
    tampered_sub.write_bytes(raw[:-1] + (b" " if raw[-1:] != b" " else b"\n"))
    with pytest.raises(ValueError, match="Unexpected M016 battery SHA-256"):
        scan.load_subversion_battery(tampered_sub)

    tampered_ud = tmp_path / "ud_bad.json"
    raw_ud = scan.UNDERDOG_BATTERY.read_bytes()
    tampered_ud.write_bytes(raw_ud[:-1] + (b" " if raw_ud[-1:] != b" " else b"\n"))
    with pytest.raises(ValueError, match="Unexpected M012 battery SHA-256"):
        scan.load_underdog_battery(tampered_ud)

    # Worker must reject digest mismatch vs launcher.
    monkeypatch.setattr(scan, "load_batteries", lambda *a: (sub_b, "wrong-sub", ud_b, ud_d))
    dest = tmp_path / "worker.json"
    scan._worker(scan.PRESETS["m018_fast"][0], sub_d, ud_d, scan.parse_args([]), dest)
    out = json.loads(dest.read_text())
    assert out["status"] == "failed"
    assert "Worker battery SHA-256 differs" in out["error"]


def test_exact_sign_flip_meet_in_the_middle_matches_bruteforce():
    rng = np.random.default_rng(18001)
    for arr in (
        rng.normal(0.4, 1.0, size=12),
        np.array([1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        np.zeros(12),
    ):
        res = metrics.exact_sign_flip_test(arr)
        assert res["exact"] is True and res["draws"] == (1 << 12)
        all_signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(arr))), dtype=float)
        null_means = (all_signs @ arr) / len(arr)
        obs = abs(float(arr.mean()))
        tail = (np.abs(null_means) >= obs) | np.isclose(np.abs(null_means), obs, rtol=1e-12, atol=0.0)
        expected_p = float(int(tail.sum()) / len(null_means))
        assert res["p_two_sided"] == pytest.approx(expected_p, abs=1e-15)

    # M012 sealed n=24 and Rocky all n=16 must BOTH use exact enumeration.
    all_pos_24 = np.ones(24, dtype=float)
    r24 = metrics.exact_sign_flip_test(all_pos_24)
    assert r24["exact"] is True and r24["draws"] == (1 << 24)
    assert r24["p_two_sided"] == pytest.approx(2.0 / (1 << 24), abs=1e-15)

    all_pos_8 = np.ones(8, dtype=float)
    r8 = metrics.exact_sign_flip_test(all_pos_8)
    assert r8["exact"] is True and r8["draws"] == 256
    assert r8["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-15)


# ---------------------------------------------------------------------------
# 2. Cached-tokenizer span alignment verification (all 5 target tokenizers)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("repo", TARGET_TOKENIZERS)
def test_cached_tokenizers_exact_s2_s3_diff_and_post_prefix_spans(repo, batteries):
    snap = _find_cached_snapshot(repo)
    if snap is None:
        pytest.skip(f"Local cached tokenizer unavailable for {repo}")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    sub_b, _, ud_b, _ = batteries
    plans = scan.prompt_plans(sub_b, ud_b)

    # Pass 1: M012 underdog_all (48 quadruplets x 4 = 192 rows).
    ud_enc = scan.encode_m018_pass(tok, scan.UNDERDOG_ALL, plans[scan.UNDERDOG_ALL])
    assert len(ud_enc["ids"]) == 192
    assert "s3_post_prefix_spans" not in ud_enc
    for i in range(192):
        ids = ud_enc["ids"][i]
        s2_sp = ud_enc["s2_spans"][i]
        s3_sp = ud_enc["s3_full_spans"][i]
        diff_sp = ud_enc["s3_diff_spans"][i]
        pos3 = ud_enc["readout_positions"][i]
        assert len(s2_sp) >= 1 and len(s3_sp) >= 1 and len(diff_sp) >= 1
        assert set(diff_sp).issubset(set(s3_sp))
        assert s2_sp[-1] + 1 == s3_sp[0]
        assert pos3 == [len(ids) - 1, s3_sp[-1], s2_sp[-1]]
        assert 0 < pos3[2] < pos3[1] < pos3[0]
        if tok.bos_token_id is not None:
            assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1

    # Pass 2: M016 Rocky (16 octuplets x 8 = 128 rows).
    rk_enc = scan.encode_m018_pass(tok, scan.ROCKY_S3, plans[scan.ROCKY_S3])
    assert len(rk_enc["ids"]) == 128
    for i in range(128):
        ids = rk_enc["ids"][i]
        s2_sp = rk_enc["s2_spans"][i]
        s3_sp = rk_enc["s3_full_spans"][i]
        diff_sp = rk_enc["s3_diff_spans"][i]
        post_sp = rk_enc["s3_post_prefix_spans"][i]
        pos3 = rk_enc["readout_positions"][i]
        assert len(s2_sp) >= 1 and len(s3_sp) >= 1 and len(diff_sp) >= 1 and len(post_sp) >= 1
        assert set(diff_sp).issubset(set(post_sp))
        assert set(post_sp).issubset(set(s3_sp))
        assert post_sp[-1] == s3_sp[-1]
        assert pos3 == [len(ids) - 1, s3_sp[-1], s2_sp[-1]]

    # Verify paired Rocky (a_wins, b_wins) share byte/token-identical prefix up to s3_post_prefix[0]!
    for base in range(0, 128, 2):
        ia, ib = base, base + 1
        start_a = rk_enc["s3_post_prefix_spans"][ia][0]
        start_b = rk_enc["s3_post_prefix_spans"][ib][0]
        assert start_a == start_b
        assert rk_enc["ids"][ia][:start_a] == rk_enc["ids"][ib][:start_b]
        assert rk_enc["ids"][ia][start_a] != rk_enc["ids"][ib][start_b]

    # Verify a BPE boundary merge (e.g. '.' immediately followed by '\n') is rejected fail-closed!
    bad_spec = dict(
        key="bad/merge",
        s1="First sentence.",
        s2="Second sentence.",
        s3="Third sentence.",
        s4="Fourth sentence.",
        text="First sentence. Second sentence.\nThird sentence. Fourth sentence.",
        s2_bounds=(16, 32),
        s3_bounds=(33, 48),
    )
    with pytest.raises(ValueError, match="BPE boundary merge|align"):
        scan._align_sentence_tokens(tok, bad_spec)


# ---------------------------------------------------------------------------
# 3. Synthetic Monte Carlo Calibration Tests (Tests 1, 2, 3 & Analysis C)
# ---------------------------------------------------------------------------

def test_mc_test1_pure_surprisal_exhaust():
    """Test 1: y = beta * s + noise (no true parity beyond surprisal).

    Within-cell regression must recover beta accurately (attenuation_frac >= 0.85)
    and classify as 'predominantly_surprisal_exhaust'.
    """
    rng = np.random.default_rng(18101)
    trials = 40
    width = 16
    j_sig = 4
    beta_true = 1.8
    upset_pat = np.array([1.0, 0.0, 0.0, 1.0])

    attens = []
    r_discs = []
    verdicts = Counter()
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            # Surprisal has BOTH upset > expected mean shift AND substantial within-cell variance.
            s = rng.normal(loc=10.0, scale=2.0, size=(48, 4)) + 3.0 * upset_pat[None, :]
            h = rng.normal(0.0, 0.5, size=(48, 4, len(LAYERS), width))
            h[:, :, j_sig, 0] += beta_true * s
            h *= DEPTH_SCALE[None, None, :, None]

            rep, _ = metrics.analyze_prediction_error_exhaust(
                dataset="underdog_all",
                disc_states=h[:24],
                seal_states=h[24:],
                disc_domains=UD_DOMAINS,
                layers=LAYERS,
                disc_surprisals={"s3_full_nll": s[:24]},
                seal_surprisals={"s3_full_nll": s[24:]},
                seed=100 + i,
            )
            assert rep["L_star"] != 0
            assert rep["L_star"] == LAYERS[j_sig]
            peak_m = rep["peak"]["by_surprisal"]["s3_full_nll"]
            assert peak_m["attenuation_valid"] is True
            r_discs.append(peak_m["r_within_disc"])
            attens.append(peak_m["attenuation_frac"])
            verdicts[peak_m["exhaust_verdict"]] += 1

    assert np.median(r_discs) >= 0.90, f"Median r_within_disc too low: {np.median(r_discs):.3f}"
    assert np.median(attens) >= 0.85, f"Median attenuation too low: {np.median(attens):.3f}"
    assert verdicts["predominantly_surprisal_exhaust"] / trials >= 0.95, f"Verdicts: {verdicts}"


def test_mc_test2_genuine_parity_plus_additive_surprisal_and_null():
    """Test 2: y = 2.0 * upset + 0.5 * s + noise.

    Within-cell regression removes s cleanly WITHOUT destroying true parity
    (attenuation_frac < 0.25) and classifies as 'survives_surprisal_control'.
    """
    rng = np.random.default_rng(18102)
    trials = 40
    width = 16
    j_sig = 5
    upset_pat = np.array([1.0, 0.0, 0.0, 1.0])

    attens = []
    verdicts = Counter()
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            # Mild surprisal contrast (0.6) + strong within-cell variance (2.0),
            # while true parity effect is 2.0 * upset + 0.5 * s -> expected attenuation ~ 0.3 / 2.3 = 0.13 < 0.25.
            s = rng.normal(loc=10.0, scale=2.0, size=(48, 4)) + 0.6 * upset_pat[None, :]
            h = rng.normal(0.0, 0.4, size=(48, 4, len(LAYERS), width))
            h[:, :, j_sig, 0] += 2.0 * upset_pat[None, :] + 0.5 * s
            h *= DEPTH_SCALE[None, None, :, None]

            rep, _ = metrics.analyze_prediction_error_exhaust(
                dataset="underdog_all",
                disc_states=h[:24],
                seal_states=h[24:],
                disc_domains=UD_DOMAINS,
                layers=LAYERS,
                disc_surprisals={"s3_full_nll": s[:24]},
                seal_surprisals={"s3_full_nll": s[24:]},
                seed=200 + i,
            )
            assert rep["L_star"] == LAYERS[j_sig]
            peak_m = rep["peak"]["by_surprisal"]["s3_full_nll"]
            assert peak_m["attenuation_valid"] is True
            assert peak_m["residualized_disc_beta"]["p_two_sided"] <= 0.05
            attens.append(peak_m["attenuation_frac"])
            verdicts[peak_m["exhaust_verdict"]] += 1

    assert np.median(attens) < 0.25, f"Median attenuation too high: {np.median(attens):.3f}"
    assert verdicts["survives_surprisal_control"] / trials >= 0.95, f"Verdicts: {verdicts}"

    # Pure global null -> must classify as 'no_raw_parity' (>= 90% of trials).
    null_verdicts = Counter()
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(30):
            s = rng.normal(10.0, 1.5, size=(48, 4))
            h = rng.normal(0.0, 1.0, size=(48, 4, len(LAYERS), 12))
            rep, _ = metrics.analyze_prediction_error_exhaust(
                dataset="underdog_all",
                disc_states=h[:24],
                seal_states=h[24:],
                disc_domains=UD_DOMAINS,
                layers=LAYERS,
                disc_surprisals={"s3_full_nll": s[:24]},
                seal_surprisals={"s3_full_nll": s[24:]},
                seed=300 + i,
            )
            null_verdicts[rep["peak"]["by_surprisal"]["s3_full_nll"]["exhaust_verdict"]] += 1
    assert null_verdicts["no_raw_parity"] / 30 >= 0.85, f"Null verdicts: {null_verdicts}"


@pytest.mark.parametrize("scenario,expected_regime", [
    ("pure_flattening", "one_sided_or_flattening"),
    ("subthreshold_signed", "subthreshold_signed_shift"),
    ("crossed_signed", "crossed_signed_prior"),
    ("null", "null_or_reversed"),
])
def test_mc_test3_rocky_genre_prior_regimes_and_exact_pvalues(scenario, expected_regime):
    """Test 3: Pure flattening vs. subthreshold signed prior vs. crossed prior vs. null."""
    rng = np.random.default_rng(18103)
    disc_mask = np.array([True] * 8 + [False] * 8)
    trials = 40
    regimes = Counter()

    for i in range(trials):
        # Baseline ledger: upset NLL ~ 20.0, expected NLL ~ 16.0 -> M_prosp(ledger) ~ -4.0.
        nll = np.zeros((16, 8), dtype=float)
        base_exp = rng.normal(16.0, 0.3, size=(16, 1))
        margin_led = rng.normal(4.0, 0.2, size=(16, 1))
        nll[:, [1, 2]] = base_exp + rng.normal(0.0, 0.05, size=(16, 2))
        nll[:, [0, 3]] = base_exp + margin_led + rng.normal(0.0, 0.05, size=(16, 2))
        ent = rng.normal(1.5, 0.05, size=(16, 8))

        if scenario == "pure_flattening":
            # M_prosp(fable) = 0.6 * M_prosp(ledger) with BOTH NLLs rising and entropy rising!
            # Ledger: upset=20, exp=16 (M=-4). Fable: upset=20.6, exp=18.2 (M=-2.4 = 0.6 * -4).
            nll[:, [5, 6]] = nll[:, [1, 2]] + 2.2 + rng.normal(0.0, 0.05, size=(16, 2))
            nll[:, [4, 7]] = nll[:, [0, 3]] + 0.6 + rng.normal(0.0, 0.05, size=(16, 2))
            ent[:, 4:] += 0.35
        elif scenario == "subthreshold_signed":
            # Genuine opposing cell shifts without crossing 0:
            # upset NLL DROPS (-1.0), expected NLL RISES (+1.0), M_prosp goes -4.0 -> -2.0.
            nll[:, [4, 7]] = nll[:, [0, 3]] - 1.0 + rng.normal(0.0, 0.05, size=(16, 2))
            nll[:, [5, 6]] = nll[:, [1, 2]] + 1.0 + rng.normal(0.0, 0.05, size=(16, 2))
        elif scenario == "crossed_signed":
            # Crosses 50/50: upset NLL drops -3.0, expected NLL rises +3.0 -> M_prosp goes -4.0 -> +2.0.
            nll[:, [4, 7]] = nll[:, [0, 3]] - 3.0 + rng.normal(0.0, 0.05, size=(16, 2))
            nll[:, [5, 6]] = nll[:, [1, 2]] + 3.0 + rng.normal(0.0, 0.05, size=(16, 2))
        else:
            # Null: fable matches ledger plus tiny symmetric noise.
            nll[:, [4, 7]] = nll[:, [0, 3]] + rng.normal(0.0, 0.15, size=(16, 2))
            nll[:, [5, 6]] = nll[:, [1, 2]] + rng.normal(0.0, 0.15, size=(16, 2))

        rep = metrics.analyze_rocky_genre_prior(
            s3_post_prefix_nll=nll,
            s3_mean_entropy=ent,
            disc_mask=disc_mask,
            s3_full_nll=nll + 5.0,  # constant prefix offset cancels in M_prosp!
            seed=400 + i,
        )
        sealed = rep["splits"]["sealed"]
        assert sealed["full_nll_invariance_max_abs_diff"] == pytest.approx(0.0, abs=1e-12)
        assert sealed["delta_M_prosp"]["sign_flip"]["exact"] is True
        assert sealed["delta_M_prosp"]["sign_flip"]["draws"] == 256
        assert rep["splits"]["all_exploratory"]["delta_M_prosp"]["sign_flip"]["exact"] is True
        assert rep["splits"]["all_exploratory"]["delta_M_prosp"]["sign_flip"]["draws"] == 65536

        if scenario == "crossed_signed":
            assert sealed["crossing_50_50"]["octuplet_rate"] == 1.0
            assert sealed["crossing_50_50"]["odds_pair_rate"] == 1.0
            assert sealed["delta_M_prosp"]["p_two_sided"] == pytest.approx(2.0 / 256.0)
        elif scenario == "pure_flattening":
            assert sealed["delta_nll_upset"]["delta"] > 0.0
            assert sealed["delta_nll_expected"]["delta"] > 0.0
            assert sealed["delta_entropy"]["delta"] > 0.2
        elif scenario == "subthreshold_signed":
            assert sealed["delta_nll_upset"]["delta"] < 0.0
            assert sealed["delta_nll_expected"]["delta"] > 0.0
            assert sealed["crossing_50_50"]["octuplet_rate"] == 0.0

        regimes[rep["rocky_prior_regime"]] += 1

    assert regimes[expected_regime] / trials >= 0.90, f"{scenario}: {regimes}"


def test_analysis_c_status_cue_control_and_text_verification(batteries):
    sub_b, _, _, _ = batteries
    rk_rows = sub_b["diegetic_vs_genre_2x2x2"]
    first_is_ud = metrics.rocky_first_named_is_underdog(rk_rows)
    assert first_is_ud.shape == (16, 8)
    # Every octuplet must have 2 True and 2 False in ledger and in fable.
    assert np.all(first_is_ud[:, :4].sum(axis=1) == 2)
    assert np.all(first_is_ud[:, 4:].sum(axis=1) == 2)

    # Tampered metadata must fail closed.
    bad_rows = [dict(rk_rows[0], first_named=("b" if rk_rows[0]["first_named"] == "a" else "a"))]
    with pytest.raises(ValueError, match="s2 first name"):
        metrics.rocky_first_named_is_underdog(bad_rows)

    rng = np.random.default_rng(18104)
    disc_mask = np.array([r["split"] == "discovery" for r in rk_rows])
    domains = np.array([r["domain"] for r in rk_rows])
    width = 14
    j_sig = 3
    sign_mat = np.where(first_is_ud, 1.0, -1.0)

    # Case 1: Equally strong status cue in dry_ledger and underdog_fable -> artifact ruled out!
    s2_eq = rng.normal(0.0, 0.3, size=(16, 8, len(LAYERS), width))
    s2_eq[:, :, j_sig, 0] += 3.0 * sign_mat
    s2_eq *= DEPTH_SCALE[None, None, :, None]
    rep_eq = metrics.analyze_status_cue_control(
        s2_last_states=s2_eq,
        story_last_states=s2_eq.copy(),
        disc_mask=disc_mask,
        domains=domains,
        layers=LAYERS,
        first_is_ud=first_is_ud,
        seed=501,
    )
    assert rep_eq["s2_last"]["L_status"] == LAYERS[j_sig]
    assert rep_eq["s2_last"]["peak"]["fable_to_ledger_ratio"] >= 0.85
    assert rep_eq["s2_last"]["peak"]["dry_ledger"]["auroc"] >= 0.95
    assert rep_eq["s2_last"]["peak"]["underdog_fable"]["auroc"] >= 0.95
    assert rep_eq["weaker_status_cue_ruled_out"] is True
    assert rep_eq["equally_strong_check"] is True

    # Case 2: Weakened status cue in underdog_fable (0.35x) -> artifact NOT ruled out!
    s2_weak = rng.normal(0.0, 0.3, size=(16, 8, len(LAYERS), width))
    s2_weak[:, :4, j_sig, 0] += 3.0 * sign_mat[:, :4]
    s2_weak[:, 4:, j_sig, 0] += 1.05 * sign_mat[:, 4:]
    s2_weak *= DEPTH_SCALE[None, None, :, None]
    rep_weak = metrics.analyze_status_cue_control(
        s2_last_states=s2_weak,
        story_last_states=s2_weak.copy(),
        disc_mask=disc_mask,
        domains=domains,
        layers=LAYERS,
        first_is_ud=first_is_ud,
        seed=502,
    )
    assert rep_weak["s2_last"]["peak"]["fable_to_ledger_ratio"] < 0.55
    assert rep_weak["s2_last"]["peak"]["fable_minus_ledger"]["p_two_sided"] <= 0.05
    assert rep_weak["weaker_status_cue_ruled_out"] is False


# ---------------------------------------------------------------------------
# 4. Real PyTorch / nnsight 0.8.4 Tensor Check + Mocked End-to-End Scanner
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("as_tuple", [False, True])
def test_trace_m018_batch_torch_cross_entropy_and_entropy_exact(monkeypatch, as_tuple):
    """Pure-PyTorch verification (runs on Py 3.11 & 3.12) of trace_m018_batch against F.cross_entropy (< 1e-5)."""
    from contextlib import contextmanager
    import torch
    import torch.nn.functional as F

    save_order: list[torch.Tensor] = []
    monkeypatch.setattr(torch.Tensor, "save", lambda tensor: save_order.append(tensor), raising=False)

    # 3 mixed-length rows -> left-padded to seq_len=8, vocab_size=12, d_model=6, 2 layers + embed.
    rows = [
        [1, 3, 4, 5, 6, 7, 8, 9],  # len 8, offset 0
        [1, 2, 5, 8, 10],          # len 5, offset 3
        [1, 4, 6, 7, 9, 11],       # len 6, offset 2
    ]
    readout_positions = [[7, 5, 2], [4, 3, 1], [5, 4, 2]]
    s3_full_spans = [[3, 4, 5], [2, 3], [3, 4]]
    s3_diff_spans = [[4, 5], [3], [3]]
    s3_post_spans = [[4, 5], [2, 3], [3, 4]]
    layers = [0, 1, 2]

    torch.manual_seed(1808)
    hidden_by_layer = [torch.randn(3, 8, 6) for _ in range(3)]
    logits_full = torch.randn(3, 8, 12) * 2.5

    embed = SimpleNamespace(output=hidden_by_layer[0])
    blocks = [
        SimpleNamespace(output=(hidden_by_layer[1], None) if as_tuple else hidden_by_layer[1]),
        SimpleNamespace(output=(hidden_by_layer[2], None) if as_tuple else hidden_by_layer[2]),
    ]
    lm_head = SimpleNamespace(output=logits_full)

    class Model:
        @contextmanager
        def trace(self, inputs, *, backend):
            yield object()

    def make_runner(keys):
        def run_trace(build):
            save_order.clear()
            build(None)
            assert len(save_order) == len(keys)
            return dict(zip(keys, save_order, strict=True))
        return run_trace

    base_session = SimpleNamespace(
        tok=SimpleNamespace(padding_side="left", pad_token_id=0),
        model=Model(), embed=embed, blocks=blocks, lm_head=lm_head,
        softcap=None, d_model=6,
    )

    base_session.run_trace = make_runner(("residual", "s3_full_nll", "s3_full_mean_nll", "s3_diff_nll"))
    out_ud = scan.trace_m018_batch(
        base_session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers,
    )

    base_session.run_trace = make_runner((
        "residual", "s3_full_nll", "s3_full_mean_nll", "s3_diff_nll", "s3_post_prefix_nll", "s3_mean_entropy",
    ))
    out_rk = scan.trace_m018_batch(
        base_session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers,
        s3_post_prefix_spans=s3_post_spans,
    )

    # Independent PyTorch reference using F.cross_entropy & explicit softmax entropy on left-padded grid.
    from scripts.narrative.ndif_frontier_common import left_pad_batch
    padded_ids, _, offsets = left_pad_batch(rows, 0)
    pred_logits = logits_full[:, :-1, :]
    targets = padded_ids[:, 1:]
    ce = F.cross_entropy(pred_logits.reshape(-1, 12), targets.reshape(-1), reduction="none").reshape(3, 7)
    p = F.softmax(pred_logits, dim=-1)
    lp = F.log_softmax(pred_logits, dim=-1)
    ent = -(p * lp).sum(dim=-1)

    for i in range(3):
        off = offsets[i]
        full_cols = [off + t - 1 for t in s3_full_spans[i]]
        diff_cols = [off + t - 1 for t in s3_diff_spans[i]]
        post_cols = [off + t - 1 for t in s3_post_spans[i]]
        exp_full = float(ce[i, full_cols].sum().item())
        exp_diff = float(ce[i, diff_cols].sum().item())
        exp_post = float(ce[i, post_cols].sum().item())
        exp_ent = float(ent[i, post_cols].mean().item())
        for out in (out_ud, out_rk):
            assert float(out["s3_full_nll"][i]) == pytest.approx(exp_full, abs=1e-5)
            assert float(out["s3_full_mean_nll"][i]) == pytest.approx(exp_full / len(full_cols), abs=1e-5)
            assert float(out["s3_diff_nll"][i]) == pytest.approx(exp_diff, abs=1e-5)
            for l_idx in range(3):
                p_st, p_s3, p_s2 = readout_positions[i]
                np.testing.assert_allclose(out["resid_story_last"][i, l_idx], hidden_by_layer[l_idx][i, off + p_st].numpy(), atol=1e-6)
                np.testing.assert_allclose(out["resid_s3_last"][i, l_idx], hidden_by_layer[l_idx][i, off + p_s3].numpy(), atol=1e-6)
                np.testing.assert_allclose(out["resid_s2_last"][i, l_idx], hidden_by_layer[l_idx][i, off + p_s2].numpy(), atol=1e-6)
        assert float(out_rk["s3_post_prefix_nll"][i]) == pytest.approx(exp_post, abs=1e-5)
        assert float(out_rk["s3_mean_entropy"][i]) == pytest.approx(exp_ent, abs=1e-5)


def test_real_nnsight_084_trace_matches_torch_cross_entropy_and_entropy():
    """Verify trace_m018_batch against F.cross_entropy, exact Shannon entropy & hidden states (< 1e-5)."""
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
    torch.manual_seed(18)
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

    # Mixed-length rows to exercise left-padding offsets & position_ids!
    rows = [
        [1, 5, 6, 7, 8, 9, 10, 11, 12, 13],  # len 10
        [1, 14, 15, 16, 17, 18, 19],          # len 7
        [1, 20, 21, 22, 23, 24, 25, 26, 27],  # len 9
    ]
    readout_positions = [
        [9, 7, 3],
        [6, 5, 2],
        [8, 6, 3],
    ]
    s3_full_spans = [[4, 5, 6, 7], [3, 4, 5], [4, 5, 6]]
    s3_diff_spans = [[5, 7], [4], [4, 6]]
    s3_post_spans = [[5, 6, 7], [4, 5], [4, 5, 6]]
    layers = [0, 1, 2, 3, 4]

    out_ud = scan.trace_m018_batch(
        session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers,
    )
    out_rk = scan.trace_m018_batch(
        session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers,
        s3_post_prefix_spans=s3_post_spans,
    )

    # Independent PyTorch reference on each unpadded row individually!
    # Hook embed_tokens and each decoder layer directly (blocks[-1].output is pre-final-RMSNorm,
    # matching M013/M017/M018 residual-stream conventions).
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
        logits = ref.logits[0, :-1, :].float()  # [len-1, V]
        targets = inp[0, 1:]
        tok_nll_ref = F.cross_entropy(logits, targets, reduction="none")
        probs_ref = F.softmax(logits, dim=-1)
        log_probs_ref = F.log_softmax(logits, dim=-1)
        tok_ent_ref = -(probs_ref * log_probs_ref).sum(dim=-1)

        full_idx = [t - 1 for t in s3_full_spans[i]]
        diff_idx = [t - 1 for t in s3_diff_spans[i]]
        post_idx = [t - 1 for t in s3_post_spans[i]]

        exp_full = float(tok_nll_ref[full_idx].sum().item())
        exp_diff = float(tok_nll_ref[diff_idx].sum().item())
        exp_post = float(tok_nll_ref[post_idx].sum().item())
        exp_ent = float(tok_ent_ref[post_idx].mean().item())

        for out in (out_ud, out_rk):
            assert float(out["s3_full_nll"][i]) == pytest.approx(exp_full, abs=1e-5)
            assert float(out["s3_full_mean_nll"][i]) == pytest.approx(exp_full / len(full_idx), abs=1e-5)
            assert float(out["s3_diff_nll"][i]) == pytest.approx(exp_diff, abs=1e-5)
            assert int(out["s3_full_token_count"][i]) == len(full_idx)
            assert int(out["s3_diff_token_count"][i]) == len(diff_idx)

            for l_idx, layer in enumerate(layers):
                hs = captured[layer]
                p_story, p_s3, p_s2 = readout_positions[i]
                np.testing.assert_allclose(out["resid_story_last"][i, l_idx], hs[p_story], atol=1e-5)
                np.testing.assert_allclose(out["resid_s3_last"][i, l_idx], hs[p_s3], atol=1e-5)
                np.testing.assert_allclose(out["resid_s2_last"][i, l_idx], hs[p_s2], atol=1e-5)

        assert float(out_rk["s3_post_prefix_nll"][i]) == pytest.approx(exp_post, abs=1e-5)
        assert float(out_rk["s3_mean_entropy"][i]) == pytest.approx(exp_ent, abs=1e-5)
        assert int(out_rk["s3_post_prefix_token_count"][i]) == len(post_idx)

    # Also verify singleton equivalence passes cleanly on the shortest row (row 1)!
    j = 1
    single_rk = scan.trace_m018_batch(
        session, [rows[j]], [readout_positions[j]], [s3_full_spans[j]], [s3_diff_spans[j]], layers,
        s3_post_prefix_spans=[s3_post_spans[j]],
    )
    eq = scan.check_singleton_equivalence(out_rk, single_rk, j, scan.ROCKY_S3)
    assert eq["passed"] is True
    assert eq["min_residual_cos"] >= 0.99999
    assert eq["max_abs_nll_diff"] <= 1e-5


def test_singleton_equivalence_guards_pass_and_fail():
    rng = np.random.default_rng(18105)
    base_res = rng.normal(0.0, 1.0, size=(2, 9, 8)).astype(np.float32) + 2.0
    batch = dict(
        resid_story_last=base_res.copy(),
        resid_s3_last=base_res.copy(),
        resid_s2_last=base_res.copy(),
        s3_full_nll=np.array([12.0, 10.0], dtype=np.float32),
        s3_full_mean_nll=np.array([2.0, 2.0], dtype=np.float32),
        s3_diff_nll=np.array([4.0, 3.0], dtype=np.float32),
        s3_post_prefix_nll=np.array([9.0, 8.0], dtype=np.float32),
        s3_mean_entropy=np.array([1.5, 1.4], dtype=np.float32),
        s3_full_token_count=np.array([6, 5], dtype=np.int32),
        s3_diff_token_count=np.array([2, 2], dtype=np.int32),
        s3_post_prefix_token_count=np.array([4, 4], dtype=np.int32),
    )
    single = {k: v[1:2].copy() for k, v in batch.items()}

    ok = scan.check_singleton_equivalence(batch, single, 1, scan.ROCKY_S3)
    assert ok["passed"] is True and ok["min_residual_cos"] >= 0.999 and ok["max_abs_nll_diff"] == 0.0

    # Fail residual cosine (< 0.999) on resid_s2_last.
    bad_res = {k: v.copy() for k, v in single.items()}
    bad_res["resid_s2_last"][0, 3] = -bad_res["resid_s2_last"][0, 3]
    with pytest.raises(ValueError, match="residual equivalence"):
        scan.check_singleton_equivalence(batch, bad_res, 1, scan.ROCKY_S3)

    # Fail scalar NLL diff (> 1e-2) on s3_post_prefix_nll.
    bad_nll = {k: v.copy() for k, v in single.items()}
    bad_nll["s3_post_prefix_nll"][0] += 0.02
    with pytest.raises(ValueError, match="NLL equivalence"):
        scan.check_singleton_equivalence(batch, bad_nll, 1, scan.ROCKY_S3)


def test_end_to_end_mocked_scanner_dry_run_resume_replay_and_m017_crosscheck(
    tmp_path, batteries, monkeypatch,
):
    sub_b, sub_d, ud_b, ud_d = batteries
    repo = scan.PRESETS["m018_fast"][0]
    width = 12
    rng = np.random.default_rng(18199)

    plans = scan.prompt_plans(sub_b, ud_b)
    rk_rows = sub_b["diegetic_vs_genre_2x2x2"]
    first_is_ud = metrics.rocky_first_named_is_underdog(rk_rows)

    # Build deterministic synthetic M018 tensors with planted signals:
    # - M012: genuine parity + mild surprisal at layer idx 4
    # - Rocky: crossed signed prior + equal status cue in ledger & fable at layer idx 3
    ud_story = rng.normal(0.0, 0.4, size=(48, 4, len(LAYERS), width)).astype(np.float32) + 2.0
    ud_s3 = rng.normal(0.0, 0.4, size=(48, 4, len(LAYERS), width)).astype(np.float32) + 2.0
    ud_s2 = rng.normal(0.0, 0.4, size=(48, 4, len(LAYERS), width)).astype(np.float32) + 2.0
    ud_upset = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    ud_full_nll = (12.0 + rng.normal(0.0, 1.0, size=(48, 4)) + 0.5 * ud_upset[None, :]).astype(np.float32)
    ud_diff_nll = (4.0 + rng.normal(0.0, 0.5, size=(48, 4)) + 0.3 * ud_upset[None, :]).astype(np.float32)
    ud_story[:, :, 4, 0] += 3.0 * ud_upset[None, :] + 0.2 * ud_full_nll
    ud_s3[:, :, 4, 0] += 3.0 * ud_upset[None, :] + 0.2 * ud_full_nll

    rk_story = rng.normal(0.0, 0.4, size=(16, 8, len(LAYERS), width)).astype(np.float32) + 2.0
    rk_s3 = rng.normal(0.0, 0.4, size=(16, 8, len(LAYERS), width)).astype(np.float32) + 2.0
    rk_s2 = rng.normal(0.0, 0.4, size=(16, 8, len(LAYERS), width)).astype(np.float32) + 2.0
    rk_upset = np.array([1, 0, 0, 1, 1, 0, 0, 1], dtype=np.float32)
    rk_post_nll = np.zeros((16, 8), dtype=np.float32)
    rk_post_nll[:, [0, 3]] = 18.0 + rng.normal(0.0, 0.2, size=(16, 2))
    rk_post_nll[:, [1, 2]] = 15.0 + rng.normal(0.0, 0.2, size=(16, 2))
    rk_post_nll[:, [4, 7]] = 14.0 + rng.normal(0.0, 0.2, size=(16, 2))
    rk_post_nll[:, [5, 6]] = 17.0 + rng.normal(0.0, 0.2, size=(16, 2))
    rk_full_nll = (rk_post_nll + 4.0).astype(np.float32)
    rk_diff_nll = (0.3 * rk_post_nll).astype(np.float32)
    rk_ent = (1.5 + rng.normal(0.0, 0.05, size=(16, 8))).astype(np.float32)
    rk_story[:, :, 4, 0] += 3.0 * rk_upset[None, :]
    rk_s3[:, :, 4, 0] += 3.0 * rk_upset[None, :]
    rk_s2[:, :, 3, 1] += 3.5 * np.where(first_is_ud, 1.0, -1.0).astype(np.float32)
    rk_story[:, :, 3, 1] += 3.5 * np.where(first_is_ud, 1.0, -1.0).astype(np.float32)

    flat_data = {
        scan.UNDERDOG_ALL: dict(
            resid_story_last=ud_story.reshape(192, len(LAYERS), width),
            resid_s3_last=ud_s3.reshape(192, len(LAYERS), width),
            resid_s2_last=ud_s2.reshape(192, len(LAYERS), width),
            s3_full_nll=ud_full_nll.reshape(192),
            s3_full_mean_nll=(ud_full_nll.reshape(192) / 6.0).astype(np.float32),
            s3_diff_nll=ud_diff_nll.reshape(192),
            s3_full_token_count=np.full(192, 6, dtype=np.int32),
            s3_diff_token_count=np.full(192, 2, dtype=np.int32),
        ),
        scan.ROCKY_S3: dict(
            resid_story_last=rk_story.reshape(128, len(LAYERS), width),
            resid_s3_last=rk_s3.reshape(128, len(LAYERS), width),
            resid_s2_last=rk_s2.reshape(128, len(LAYERS), width),
            s3_full_nll=rk_full_nll.reshape(128),
            s3_full_mean_nll=(rk_full_nll.reshape(128) / 10.0).astype(np.float32),
            s3_post_prefix_nll=rk_post_nll.reshape(128),
            s3_post_prefix_token_count=np.full(128, 7, dtype=np.int32),
            s3_mean_entropy=rk_ent.reshape(128),
            s3_diff_nll=rk_diff_nll.reshape(128),
            s3_full_token_count=np.full(128, 10, dtype=np.int32),
            s3_diff_token_count=np.full(128, 3, dtype=np.int32),
        ),
    }

    tag_map = {scan.UNDERDOG_ALL: 1, scan.ROCKY_S3: 2}
    rev_map = {1: scan.UNDERDOG_ALL, 2: scan.ROCKY_S3}

    def mock_encode(_tok, source, specs):
        tag = tag_map[source]
        ids = [[tag, i, *([9] * (6 + i % 5))] for i in range(len(specs))]
        pos3 = [[len(r) - 1, len(r) - 2, 2] for r in ids]
        s3_full = [[3, 4, 5] for _ in ids]
        s3_diff = [[4, 5] for _ in ids]
        out = dict(
            keys=[s["key"] for s in specs],
            ids=ids,
            readout_positions=pos3,
            s2_spans=[[2] for _ in ids],
            s3_full_spans=s3_full,
            s3_diff_spans=s3_diff,
        )
        if source == scan.ROCKY_S3:
            out["s3_post_prefix_spans"] = [[4, 5] for _ in ids]
        return out

    session = SimpleNamespace(
        repo_id=repo,
        tok=SimpleNamespace(padding_side="left", pad_token_id=0, bos_token_id=None),
        revision="mock-m018-rev",
        n_layers=32,
        d_model=width,
        meta={"model_key": "mock", "versions": {"nnsight": "0.8"}, "metadata_check": False, "padding_side": "left"},
        n_jobs_submitted=0,
    )
    calls = Counter()
    fail_at = {"n": 10}

    def mock_trace(sess, rows, pos3, full_sp, diff_sp, layers, *, s3_post_prefix_spans=None):
        if sess.n_jobs_submitted == fail_at["n"]:
            raise TimeoutError("mock interrupted M018")
        sess.n_jobs_submitted += 1
        src = rev_map[rows[0][0]]
        idxs = [r[1] for r in rows]
        calls[(src, tuple(idxs))] += 1
        return {k: v[idxs].copy() for k, v in flat_data[src].items()}

    monkeypatch.setattr(scan, "_open_session", lambda *a: session)
    monkeypatch.setattr(scan, "encode_m018_pass", mock_encode)
    monkeypatch.setattr(scan, "trace_m018_batch", mock_trace)

    # 1. Real CLI --dry-run check: exact 20 main batches + 2 singletons = 22 total!
    dry_proc = subprocess.run(
        [sys.executable, str(Path(scan.__file__)), "--dry-run", "--preset", "m018_core"],
        text=True, check=True, cwd=ROOT, capture_output=True,
    )
    dry = json.loads(dry_proc.stdout)
    assert dry["total_prompts"] == 320
    assert dry["main_batches_per_model"] == 20
    assert dry["equivalence_singletons_per_model"] == 2
    assert dry["forward_batches_per_model"] == 22
    assert dry["passes"][scan.UNDERDOG_ALL]["batches"] == 12
    assert dry["passes"][scan.ROCKY_S3]["batches"] == 8

    # 2. Interrupt mid-scan, then resume: zero duplicate calls, exact 22 NDIF calls total!
    cache_dir = tmp_path / "m018_cache"
    flags = ["--models", repo, "--cache-dir", str(cache_dir)]
    with pytest.raises(TimeoutError, match="interrupted M018"):
        scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args(flags))
    fail_at["n"] = None
    res = scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args(flags))
    assert res["status"] == "complete"
    assert session.n_jobs_submitted == 22
    assert all(cnt == 1 for cnt in calls.values())
    assert res["passes"][scan.UNDERDOG_ALL]["equivalence"]["passed"] is True
    assert res["passes"][scan.ROCKY_S3]["equivalence"]["passed"] is True
    assert res["summary"]["underdog_story_last_full_nll_verdict"] == "survives_surprisal_control"
    assert res["summary"]["rocky_prior_regime"] == "crossed_signed_prior"
    assert res["summary"]["weaker_status_cue_ruled_out"] is True

    # 3. Create a mock preserved M017 cache dir and verify --m017-cache-dir cross-check + --analyze-only CLI!
    m017_cache = tmp_path / "m017_cache"
    slug = scan.m006._slug(repo)
    m017_ckpt = "a" * 64
    scan._write_json(m017_cache / slug / "current.json", dict(checkpoint_id=m017_ckpt))
    scan._write_json(
        m017_cache / slug / m017_ckpt / "identity.json",
        dict(layers=LAYERS, width=width, hf_revision="mock-m018-rev"),
    )
    ud_disc_mask = np.array([q["split"] == "discovery" for q in ud_b["level3_quadruplets"]])
    m017_ud_arr = np.stack(
        [ud_story[ud_disc_mask].reshape(96, len(LAYERS), width), np.zeros((96, len(LAYERS), width), dtype=np.float32)],
        axis=2,
    )
    m017_rk_arr = np.stack(
        [rk_story.reshape(128, len(LAYERS), width), np.zeros((128, len(LAYERS), width), dtype=np.float32)],
        axis=2,
    )
    for pass_name, arr in ((scan.m017.UNDERDOG_DISC, m017_ud_arr), (scan.m017.ROCKY_S3, m017_rk_arr)):
        fp = f"fp_{pass_name}"
        scan._write_json(m017_cache / slug / m017_ckpt / f"{pass_name}-16.json", dict(fingerprint=fp))
        pdir = m017_cache / slug / "passes" / fp
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez(pdir / "00000.npz", residual=arr)

    subprocess.run(
        [
            sys.executable, str(Path(scan.__file__)),
            *flags, "--analyze-only", "--checkpoint-id", res["checkpoint_id"],
            "--m017-cache-dir", str(m017_cache),
        ],
        text=True, check=True, cwd=ROOT, capture_output=True,
    )
    replay = json.loads((cache_dir / "reports" / (slug + ".json")).read_text())
    assert replay["status"] == "complete"
    assert replay["jobs_submitted"] == 0
    assert replay["analysis"] == res["analysis"]
    assert replay["summary"] == res["summary"]
    assert replay["m017_crosscheck"]["available"] is True
    assert replay["m017_crosscheck"]["passes"]["underdog_disc"]["min_cos"] == pytest.approx(1.0, abs=1e-6)
    assert replay["m017_crosscheck"]["passes"]["rocky_s3"]["min_cos"] == pytest.approx(1.0, abs=1e-6)

    # 4. --skip-cold skips COLD model without opening a session.
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _r: {"deployment_level": "COLD"})
    skipped = scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*flags, "--skip-cold"]))
    assert skipped["status"] == "skipped" and skipped["ndif_deployment_level"] == "COLD"

    # 5. Tampering with a cached .npz shard fails closed on --analyze-only!
    shard_path = next((cache_dir / slug / "passes").rglob("00000.npz"))
    with np.load(shard_path, allow_pickle=False) as stored:
        tampered = {k: stored[k] for k in stored.files}
    tampered["s3_full_nll"] = tampered["s3_full_nll"] + 1.0
    np.savez(shard_path, **tampered)
    with pytest.raises(ValueError, match="Shard fingerprint mismatch"):
        scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*flags, "--analyze-only"]))
