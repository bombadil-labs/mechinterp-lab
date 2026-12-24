"""M018 Move-0 offline verification: cached tokenizers, adversarial Monte Carlo
calibrations (B1-B5, P1-P4), real PyTorch/nnsight s3-windowed trace equivalence,
resumable sharding & bit-for-bit replay.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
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
# 1. Fail-closed battery SHA-256 & exact sign-flip test primitives (incl. P2)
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

    monkeypatch.setattr(scan, "load_batteries", lambda *a: (sub_b, "wrong-sub", ud_b, ud_d))
    dest = tmp_path / "worker.json"
    scan._worker(scan.PRESETS["m018_fast"][0], sub_d, ud_d, scan.parse_args([]), dest)
    out = json.loads(dest.read_text())
    assert out["status"] == "failed"
    assert "Worker battery SHA-256 differs" in out["error"]


def test_exact_sign_flip_meet_in_the_middle_and_near_zero_tie_p1():
    """Verify exact sign-flip vs brute force and P2 near-zero cancellation tie -> p = 1.0."""
    rng = np.random.default_rng(18001)
    for arr in (
        rng.normal(0.4, 1.0, size=12),
        np.array([1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        np.zeros(12),
    ):
        res = metrics.exact_sign_flip_test(arr)
        assert res["exact"] is True and res["draws"] == (1 << 12)
        all_signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(arr))), dtype=float)
        null_sums = all_signs @ arr
        obs_sum = abs(float(arr.sum()))
        tol = max(1e-12, 1e-12 * float(np.sum(np.abs(arr))))
        expected_p = 1.0 if obs_sum <= tol else float(int((np.abs(null_sums) >= obs_sum - tol).sum()) / len(null_sums))
        assert res["p_two_sided"] == pytest.approx(expected_p, abs=1e-15)

    # P2 regression: floating-point cancellation near zero (nonzero residue within 1e-12 * sum(|x|))
    # MUST yield exact p = 1.0 for BOTH n <= 10 (direct) and n > 10 (meet-in-the-middle)!
    near_zero_8 = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0 + 1e-13], dtype=np.float64)
    assert 0.0 < abs(float(near_zero_8.sum())) < 1e-12
    assert metrics.exact_sign_flip_test(near_zero_8)["p_two_sided"] == 1.0

    near_zero_16 = np.concatenate([near_zero_8, near_zero_8])
    assert 0.0 < abs(float(near_zero_16.sum())) < 1e-12
    assert metrics.exact_sign_flip_test(near_zero_16)["p_two_sided"] == 1.0

    near_zero_24 = np.concatenate([near_zero_8, near_zero_8, near_zero_8])
    assert 0.0 < abs(float(near_zero_24.sum())) < 1e-12
    r_nz24 = metrics.exact_sign_flip_test(near_zero_24)
    assert r_nz24["exact"] is True and r_nz24["p_two_sided"] == 1.0

    # All-positive exact extremes.
    r24 = metrics.exact_sign_flip_test(np.ones(24, dtype=float))
    assert r24["exact"] is True and r24["draws"] == (1 << 24)
    assert r24["p_two_sided"] == pytest.approx(2.0 / (1 << 24), abs=1e-15)

    r8 = metrics.exact_sign_flip_test(np.ones(8, dtype=float))
    assert r8["exact"] is True and r8["draws"] == 256
    assert r8["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-15)


# ---------------------------------------------------------------------------
# 2. Cached-tokenizer whole-word s3_diff & span alignment (B5, all 5 tokenizers)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("repo", TARGET_TOKENIZERS)
def test_cached_tokenizers_whole_word_s3_diff_and_exact_spans(repo, batteries):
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
    assert ud_enc["max_s3_len"] == max(len(sp) for sp in ud_enc["s3_full_spans"])
    assert "s3_post_prefix_spans" not in ud_enc
    for i, spec in enumerate(plans[scan.UNDERDOG_ALL]):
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

    # B5 check on M012 shared-suffix words: verify every differing whole word is fully decoded
    # inside s3_diff (no dropped suffixes like '-ily' on cheerily/sleepily).
    for q_idx, q in enumerate(ud_b["level3_quadruplets"]):
        w_spans, l_spans = scan._whole_word_diff_char_spans(q["s3_win"], q["s3_loss"], q["quadruplet_id"])
        win_words = [q["s3_win"][a:b] for a, b in w_spans]
        loss_words = [q["s3_loss"][a:b] for a, b in l_spans]
        # Cell 0 is underdog_win, cell 2 is underdog_loss.
        win_row = 4 * q_idx + 0
        loss_row = 4 * q_idx + 2
        win_decoded = tok.decode([ud_enc["ids"][win_row][t] for t in ud_enc["s3_diff_spans"][win_row]])
        loss_decoded = tok.decode([ud_enc["ids"][loss_row][t] for t in ud_enc["s3_diff_spans"][loss_row]])
        for word in win_words:
            assert word in win_decoded, f"{repo} {q['quadruplet_id']} win missing whole word {word!r} in {win_decoded!r}"
        for word in loss_words:
            assert word in loss_decoded, f"{repo} {q['quadruplet_id']} loss missing whole word {word!r} in {loss_decoded!r}"

    # Pass 2: M016 Rocky (16 octuplets x 8 = 128 rows).
    rk_enc = scan.encode_m018_pass(tok, scan.ROCKY_S3, plans[scan.ROCKY_S3])
    assert len(rk_enc["ids"]) == 128
    assert rk_enc["max_s3_len"] == max(len(sp) for sp in rk_enc["s3_full_spans"])
    for i, spec in enumerate(plans[scan.ROCKY_S3]):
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

        # B5 explicit check on gx_archery_cup_01: must capture Mirela and Janet, NOT 'took home the'!
        if spec["group_id"] == "gx_archery_cup_01":
            diff_text = tok.decode([ids[t] for t in diff_sp])
            assert "Mirela" in diff_text and "Janet" in diff_text, f"{repo}: bad gx_archery_cup_01 diff: {diff_text!r}"
            assert "took" not in diff_text and "cup" not in diff_text, f"{repo}: bleed in diff: {diff_text!r}"

    # Paired Rocky (a_wins, b_wins) share exact token prefix up to s3_post_prefix[0].
    for base in range(0, 128, 2):
        ia, ib = base, base + 1
        start_a = rk_enc["s3_post_prefix_spans"][ia][0]
        start_b = rk_enc["s3_post_prefix_spans"][ib][0]
        assert start_a == start_b
        assert rk_enc["ids"][ia][:start_a] == rk_enc["ids"][ib][:start_b]
        assert rk_enc["ids"][ia][start_a] != rk_enc["ids"][ib][start_b]

    # Deliberate BPE boundary merge must fail closed.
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
# 3. Adversarial Monte Carlo Calibration Tests (B2, B3, B4 & P1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("story_nll_sd", [2.0, 6.0])
def test_mc_b4_pure_surprisal_exhaust_with_large_story_nll_sd(story_nll_sd):
    """B4(a): Pure exhaust with large story NLL SD (2.0 & 6.0) -> 100% predominantly_surprisal_exhaust."""
    rng = np.random.default_rng(18101 + int(story_nll_sd))
    trials = 30
    width = 16
    j_sig = 4
    beta_true = 1.8
    upset_pat = np.array([1.0, 0.0, 0.0, 1.0])

    attens = []
    verdicts = Counter()
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            # Story-level NLL intercept dominates variance (82-96%, matching real M017 residuals!),
            # while residual state depends purely on surprisal (plus independent story intercept!).
            story_s = rng.normal(0.0, story_nll_sd, size=(48, 1))
            story_h_unrelated = rng.normal(0.0, 5.0, size=(48, 1))
            within_s = rng.normal(0.0, 1.2, size=(48, 4))
            s = 10.0 + story_s + within_s + 2.5 * upset_pat[None, :]

            h = rng.normal(0.0, 0.4, size=(48, 4, len(LAYERS), width))
            h[:, :, j_sig, 0] += beta_true * s + story_h_unrelated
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
                n_boot=500,
            )
            assert rep["L_star"] == LAYERS[j_sig]
            pm = rep["peak"]["by_surprisal"]["s3_full_nll"]
            assert pm["demeaning"] == "two_way_story_and_cell"
            assert pm["attenuation_valid"] is True
            assert pm["attenuation_ci_low"] is not None
            attens.append(pm["attenuation_frac"])
            verdicts[pm["exhaust_verdict"]] += 1

    assert np.median(attens) >= 0.90, f"sd={story_nll_sd}: median atten={np.median(attens):.3f}"
    # Under true delta_resid = 0, ~2.5% of trials can hit random one-sided p_resid <= 0.05 (< 0).
    assert verdicts["predominantly_surprisal_exhaust"] / trials >= 0.90, f"sd={story_nll_sd}: {verdicts}"
    assert verdicts["survives_surprisal_control"] == 0, f"sd={story_nll_sd}: false survive {verdicts}"


def test_mc_b4_true_parity_plus_shared_story_factor_and_additive_surprisal():
    """B4(b): True parity + strong shared story factor -> 100% survives_surprisal_control."""
    rng = np.random.default_rng(18102)
    trials = 30
    width = 16
    j_sig = 5
    upset_pat = np.array([1.0, 0.0, 0.0, 1.0])

    # Part 1: Pure story-level confound (shared story factor SD=6.0 in BOTH y and s, true beta=0,
    # while cell-only demeaning would hallucinate huge beta and falsely destroy parity!).
    verdicts_confound = Counter()
    attens_confound = []
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            shared_story = rng.normal(0.0, 6.0, size=(48, 1))
            s = 10.0 + shared_story + rng.normal(0.0, 1.0, size=(48, 4)) + 2.0 * upset_pat[None, :]
            h = rng.normal(0.0, 0.35, size=(48, 4, len(LAYERS), width))
            h[:, :, j_sig, 0] += 2.5 * upset_pat[None, :] + 1.5 * shared_story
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
                n_boot=500,
            )
            pm = rep["peak"]["by_surprisal"]["s3_full_nll"]
            attens_confound.append(pm["attenuation_frac"])
            verdicts_confound[pm["exhaust_verdict"]] += 1

    assert abs(float(np.median(attens_confound))) < 0.15
    assert verdicts_confound["survives_surprisal_control"] == trials, f"Confound verdicts: {verdicts_confound}"

    # Part 2: Genuine parity + additive surprisal (y = 2.0 * upset + 0.5 * s + noise).
    verdicts_add = Counter()
    attens_add = []
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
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
                seed=300 + i,
                n_boot=500,
            )
            pm = rep["peak"]["by_surprisal"]["s3_full_nll"]
            attens_add.append(pm["attenuation_frac"])
            verdicts_add[pm["exhaust_verdict"]] += 1

    assert np.median(attens_add) < 0.25
    assert verdicts_add["survives_surprisal_control"] / trials >= 0.95, f"Additive verdicts: {verdicts_add}"


def test_mc_b4_small_n_rocky_unlinked_surprisal_and_edge_verdicts():
    """B4(c,d,e): Small-N Rocky unlinked surprisal, negative attenuation & overcorrection verdicts."""
    rng = np.random.default_rng(18109)
    trials = 30
    width = 12
    j_sig = 3
    rk_upset = np.array([1, 0, 0, 1, 1, 0, 0, 1], dtype=float)

    # B4(c): True Rocky parity + completely UNLINKED surprisal that also has an upset contrast.
    # On small-N Rocky (8 discovery octuplets), must NOT falsely over-call exhaust!
    verdicts = Counter()
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(trials):
            s = rng.normal(10.0, 1.5, size=(16, 8)) + 2.5 * rk_upset[None, :]
            h = rng.normal(0.0, 0.5, size=(16, 8, len(LAYERS), width))
            h[:, :, j_sig, 0] += 3.0 * rk_upset[None, :]
            h *= DEPTH_SCALE[None, None, :, None]

            rep, _ = metrics.analyze_prediction_error_exhaust(
                dataset="rocky_s3",
                disc_states=h[:8],
                seal_states=h[8:],
                disc_domains=ROCKY_DOMAINS,
                layers=LAYERS,
                disc_surprisals={"s3_post_prefix_nll": s[:8]},
                seal_surprisals={"s3_post_prefix_nll": s[8:]},
                seed=350 + i,
                n_boot=500,
            )
            verdicts[rep["peak"]["by_surprisal"]["s3_post_prefix_nll"]["exhaust_verdict"]] += 1
    assert verdicts["predominantly_surprisal_exhaust"] / trials <= 0.05, f"False exhaust on Rocky: {verdicts}"

    # B4(d): Negative attenuation (-5%) with marginal p_resid = 0.06 -> MUST be 'inconclusive'!
    assert metrics.classify_exhaust_verdict(
        delta_raw=1.0, p_raw=0.01, delta_resid=1.05, p_resid=0.06,
        attenuation_frac=-0.05, attenuation_ci_low=-0.30, attenuation_ci_high=0.20,
    ) == "inconclusive"

    # B4(e) & R2-2: Overcorrection / reversal requires bootstrap CI confirmation (attenuation_ci_low > 1.0)!
    assert metrics.classify_exhaust_verdict(
        delta_raw=1.0, p_raw=0.01, delta_resid=-0.40, p_resid=0.20,
        attenuation_frac=1.40, attenuation_ci_low=1.05, attenuation_ci_high=1.80,
    ) == "overcorrected_or_reversed"
    assert metrics.classify_exhaust_verdict(
        delta_raw=1.0, p_raw=0.01, delta_resid=-0.15, p_resid=0.02,
        attenuation_frac=1.15, attenuation_ci_low=1.02, attenuation_ci_high=1.35,
    ) == "overcorrected_or_reversed"

    # R2-2 regression: unconfirmed reversal (attenuation_ci_low <= 1.0) MUST return 'inconclusive'!
    assert metrics.classify_exhaust_verdict(
        delta_raw=1.0, p_raw=0.01, delta_resid=-0.15, p_resid=0.02,
        attenuation_frac=1.15, attenuation_ci_low=0.90, attenuation_ci_high=1.35,
    ) == "inconclusive"
    assert metrics.classify_exhaust_verdict(
        delta_raw=1.0, p_raw=0.01, delta_resid=-0.50, p_resid=0.15,
        attenuation_frac=1.50, attenuation_ci_low=-0.40, attenuation_ci_high=3.20,
    ) == "inconclusive"

    # Raw parity fails -> 'no_raw_parity'.
    assert metrics.classify_exhaust_verdict(
        delta_raw=0.5, p_raw=0.12, delta_resid=0.1, p_resid=0.50,
        attenuation_frac=0.80, attenuation_ci_low=0.40, attenuation_ci_high=1.10,
    ) == "no_raw_parity"


@pytest.mark.parametrize("scenario,expected_regime", [
    ("ledger_positive_1_to_3", "ledger_already_underdog_favoring"),
    ("temperature_flattening_T3", "ambiguous_subthreshold_shift_or_flattening"),
    ("subthreshold_signed", "ambiguous_subthreshold_shift_or_flattening"),
    ("same_sign_flattening", "one_sided_or_non_prior"),
    ("crossed_signed", "crossed_signed_prior"),
    ("null", "null_or_reversed"),
])
def test_mc_b2_b3_rocky_genre_prior_regimes_and_adversarial_controls(scenario, expected_regime):
    """B2 & B3: Positive ledger, -4->0 flattening, T=3 temperature scaling, crossed prior & null."""
    rng = np.random.default_rng(18103)
    disc_mask = np.array([True] * 8 + [False] * 8)
    trials = 40
    regimes = Counter()

    for i in range(trials):
        nll = np.zeros((16, 8), dtype=float)
        ent = rng.normal(1.5, 0.05, size=(16, 8))

        if scenario == "ledger_positive_1_to_3":
            # Ledger already favors underdog (+1), fable favors it more (+3) -> NEVER 'crossed_signed_prior'!
            nll[:, [0, 3]] = 15.0 + rng.normal(0.0, 0.1, size=(16, 2))
            nll[:, [1, 2]] = 16.0 + rng.normal(0.0, 0.1, size=(16, 2))
            nll[:, [4, 7]] = 14.0 + rng.normal(0.0, 0.1, size=(16, 2))
            nll[:, [5, 6]] = 17.0 + rng.normal(0.0, 0.1, size=(16, 2))
        elif scenario == "temperature_flattening_T3":
            # Exact T=3 temperature scaling on a 2-outcome logit prior (logits = [+z/2, -z/2]):
            # Raises temperature -> lowers upset NLL AND raises expected NLL AND raises entropy!
            z = rng.normal(2.2, 0.15, size=(16, 2))  # P(exp) ~ 0.90, P(upset) ~ 0.10 at T=1
            p_exp_1 = 1.0 / (1.0 + np.exp(-z))
            p_up_1 = 1.0 - p_exp_1
            p_exp_3 = 1.0 / (1.0 + np.exp(-z / 3.0))
            p_up_3 = 1.0 - p_exp_3
            nll[:, [1, 2]] = -np.log(p_exp_1)
            nll[:, [0, 3]] = -np.log(p_up_1)
            nll[:, [5, 6]] = -np.log(p_exp_3)
            nll[:, [4, 7]] = -np.log(p_up_3)
            h1 = -(p_exp_1 * np.log(p_exp_1) + p_up_1 * np.log(p_up_1)).mean(axis=1, keepdims=True)
            h3 = -(p_exp_3 * np.log(p_exp_3) + p_up_3 * np.log(p_up_3)).mean(axis=1, keepdims=True)
            ent[:, :4] = h1 + rng.normal(0.0, 0.01, size=(16, 4))
            ent[:, 4:] = h3 + rng.normal(0.0, 0.01, size=(16, 4))
        else:
            base_exp = rng.normal(16.0, 0.3, size=(16, 1))
            margin_led = rng.normal(4.0, 0.2, size=(16, 1))
            nll[:, [1, 2]] = base_exp + rng.normal(0.0, 0.05, size=(16, 2))
            nll[:, [0, 3]] = base_exp + margin_led + rng.normal(0.0, 0.05, size=(16, 2))

            if scenario == "same_sign_flattening":
                nll[:, [5, 6]] = nll[:, [1, 2]] + 2.2 + rng.normal(0.0, 0.05, size=(16, 2))
                nll[:, [4, 7]] = nll[:, [0, 3]] + 0.6 + rng.normal(0.0, 0.05, size=(16, 2))
                ent[:, 4:] += 0.35
            elif scenario == "subthreshold_signed":
                nll[:, [4, 7]] = nll[:, [0, 3]] - 1.0 + rng.normal(0.0, 0.05, size=(16, 2))
                nll[:, [5, 6]] = nll[:, [1, 2]] + 1.0 + rng.normal(0.0, 0.05, size=(16, 2))
            elif scenario == "crossed_signed":
                nll[:, [4, 7]] = nll[:, [0, 3]] - 3.0 + rng.normal(0.0, 0.05, size=(16, 2))
                nll[:, [5, 6]] = nll[:, [1, 2]] + 3.0 + rng.normal(0.0, 0.05, size=(16, 2))
            else:
                nll[:, [4, 7]] = nll[:, [0, 3]] + rng.normal(0.0, 0.15, size=(16, 2))
                nll[:, [5, 6]] = nll[:, [1, 2]] + rng.normal(0.0, 0.15, size=(16, 2))

        rep = metrics.analyze_rocky_genre_prior(
            s3_post_prefix_nll=nll,
            s3_mean_entropy=ent,
            disc_mask=disc_mask,
            s3_full_nll=nll + 5.0,
            seed=400 + i,
        )
        sealed = rep["splits"]["sealed"]
        assert sealed["full_nll_invariance_max_abs_diff"] == pytest.approx(0.0, abs=1e-12)
        assert sealed["delta_M_prosp"]["sign_flip"]["exact"] is True
        assert sealed["delta_M_prosp"]["sign_flip"]["draws"] == 256

        if scenario == "temperature_flattening_T3":
            assert rep["rocky_prior_regime"] != "crossed_signed_prior"
            assert sealed["entropy_flattening_diagnostic"]["entropy_increased_significantly"] is True
            assert sealed["delta_nll_upset"]["delta"] < 0.0
            assert sealed["delta_nll_expected"]["delta"] > 0.0
        elif scenario == "crossed_signed":
            assert sealed["crossing_gates"]["ledger_reliably_negative"] is True
            assert sealed["crossing_gates"]["fable_reliably_positive"] is True
            assert sealed["crossing_gates"]["delta_reliably_positive"] is True
            assert sealed["crossing_50_50"]["octuplet_rate"] == 1.0
            assert sealed["delta_M_prosp"]["p_two_sided"] == pytest.approx(2.0 / 256.0)

        regimes[rep["rocky_prior_regime"]] += 1

    assert regimes[expected_regime] / trials >= 0.90, f"{scenario}: {regimes}"
    if scenario != "crossed_signed":
        assert regimes["crossed_signed_prior"] == 0, f"{scenario} falsely crossed: {regimes}"

    # B2 adversarial check: -4 -> 0 flattening (M_prosp(fable) noisy around 0) MUST NOT cross > 5%!
    flat_zero_crosses = 0
    for i in range(60):
        nll = np.zeros((16, 8), dtype=float)
        nll[:, [1, 2]] = 16.0
        nll[:, [0, 3]] = 20.0
        nll[:, [5, 6]] = 18.0 + rng.normal(0.0, 0.3, size=(16, 2))
        nll[:, [4, 7]] = 18.0 + rng.normal(0.0, 0.3, size=(16, 2))
        ent = np.full((16, 8), 1.5)
        ent[:, 4:] = 2.0
        rep = metrics.analyze_rocky_genre_prior(
            s3_post_prefix_nll=nll, s3_mean_entropy=ent, disc_mask=disc_mask, seed=700 + i,
        )
        flat_zero_crosses += int(rep["rocky_prior_regime"] == "crossed_signed_prior")
    assert flat_zero_crosses / 60 <= 0.05, f"-4->0 false crossings too high: {flat_zero_crosses}/60"

    # NP3 regression: near-zero ledger (+0.05, p=0.60) MUST NOT trigger 'ledger_already_underdog_favoring'!
    assert metrics.classify_rocky_prior_regime(
        m_prosp_ledger_mean=0.05, p_ledger=0.60,
        m_prosp_fable_mean=0.10, p_fable=0.50,
        delta_m_prosp=0.05, p_delta_m_prosp=0.70,
        delta_nll_upset=-0.03, delta_nll_expected=0.02,
    ) == "null_or_reversed"
    assert metrics.classify_rocky_prior_regime(
        m_prosp_ledger_mean=0.05, p_ledger=0.60,
        m_prosp_fable_mean=1.20, p_fable=0.01,
        delta_m_prosp=1.15, p_delta_m_prosp=0.01,
        delta_nll_upset=-0.60, delta_nll_expected=0.55,
    ) == "ambiguous_subthreshold_shift_or_flattening"


def test_analysis_c_status_cue_control_bootstrap_ci_and_verdicts(batteries):
    """P1: Status-cue control bootstrap 95% CI on fable/ledger ratio & 3-state verdict."""
    sub_b, _, _, _ = batteries
    rk_rows = sub_b["diegetic_vs_genre_2x2x2"]
    first_is_ud = metrics.rocky_first_named_is_underdog(rk_rows)
    assert first_is_ud.shape == (16, 8)
    assert np.all(first_is_ud[:, :4].sum(axis=1) == 2)
    assert np.all(first_is_ud[:, 4:].sum(axis=1) == 2)

    bad_rows = [dict(rk_rows[0], first_named=("b" if rk_rows[0]["first_named"] == "a" else "a"))]
    with pytest.raises(ValueError, match="s2 first name"):
        metrics.rocky_first_named_is_underdog(bad_rows)

    rng = np.random.default_rng(18104)
    disc_mask = np.array([r["split"] == "discovery" for r in rk_rows])
    domains = np.array([r["domain"] for r in rk_rows])
    width = 14
    j_sig = 3
    sign_mat = np.where(first_is_ud, 1.0, -1.0)

    # Case 1: Clean equal status cue -> parity_supported (ratio_ci_low >= 0.85).
    s2_eq = rng.normal(0.0, 0.2, size=(16, 8, len(LAYERS), width))
    s2_eq[:, :, j_sig, 0] += 3.5 * sign_mat
    s2_eq *= DEPTH_SCALE[None, None, :, None]
    rep_eq = metrics.analyze_status_cue_control(
        s2_last_states=s2_eq,
        story_last_states=s2_eq.copy(),
        disc_mask=disc_mask,
        domains=domains,
        layers=LAYERS,
        first_is_ud=first_is_ud,
        seed=501,
        n_boot=500,
    )
    assert rep_eq["s2_last"]["L_status"] == LAYERS[j_sig]
    assert rep_eq["ratio_ci_low"] is not None and rep_eq["ratio_ci_low"] >= 0.85
    assert rep_eq["ratio_ci_low"] <= rep_eq["s2_last"]["peak"]["fable_to_ledger_ratio"] <= rep_eq["ratio_ci_high"]
    assert rep_eq["status_cue_verdict"] == "parity_supported"
    assert rep_eq["weaker_status_cue_not_detected"] is True

    # Case 2: Weakened status cue in fable (0.35x) -> weaker_cue_detected.
    s2_weak = rng.normal(0.0, 0.25, size=(16, 8, len(LAYERS), width))
    s2_weak[:, :4, j_sig, 0] += 3.5 * sign_mat[:, :4]
    s2_weak[:, 4:, j_sig, 0] += 1.2 * sign_mat[:, 4:]
    s2_weak *= DEPTH_SCALE[None, None, :, None]
    rep_weak = metrics.analyze_status_cue_control(
        s2_last_states=s2_weak,
        story_last_states=s2_weak.copy(),
        disc_mask=disc_mask,
        domains=domains,
        layers=LAYERS,
        first_is_ud=first_is_ud,
        seed=502,
        n_boot=500,
    )
    assert rep_weak["s2_last"]["peak"]["fable_to_ledger_ratio"] < 0.55
    assert rep_weak["status_cue_verdict"] == "weaker_cue_detected"
    assert rep_weak["weaker_status_cue_not_detected"] is False

    # Case 3: Noisy fable ratio ~ 0.90 with wide CI (ratio_ci_low < 0.85) -> inconclusive_or_not_detected.
    s2_noisy = rng.normal(0.0, 0.15, size=(16, 8, len(LAYERS), width))
    s2_noisy[:, :4, j_sig, 0] += 3.0 * sign_mat[:, :4]
    # Half of sealed fable octuplets strong (1.2x), half weaker (0.6x) -> mean ~ 0.90, p_diff > 0.05, CI spans < 0.85!
    fable_scales = np.array([1.2, 0.6, 1.2, 0.6, 1.2, 0.6, 1.2, 0.6] * 2)[:, None]
    s2_noisy[:, 4:, j_sig, 0] += 3.0 * fable_scales * sign_mat[:, 4:]
    s2_noisy *= DEPTH_SCALE[None, None, :, None]
    rep_noisy = metrics.analyze_status_cue_control(
        s2_last_states=s2_noisy,
        story_last_states=s2_noisy.copy(),
        disc_mask=disc_mask,
        domains=domains,
        layers=LAYERS,
        first_is_ud=first_is_ud,
        seed=503,
        n_boot=500,
    )
    assert rep_noisy["ratio_ci_low"] < 0.85
    assert rep_noisy["status_cue_verdict"] == "inconclusive_or_not_detected"
    assert rep_noisy["weaker_status_cue_not_detected"] is True


# ---------------------------------------------------------------------------
# 4. Real PyTorch / nnsight 0.8.4 s3-Windowed Trace Check (B5, P3) + Guards (B1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("as_tuple", [False, True])
def test_trace_m018_batch_torch_cross_entropy_and_per_token_s3(monkeypatch, as_tuple):
    """Pure-PyTorch check (Py 3.11 & 3.12): s3-windowed logit slice, F.cross_entropy & per-token arrays."""
    import torch
    import torch.nn.functional as F
    from scripts.narrative.ndif_frontier_common import left_pad_batch

    save_order: list[torch.Tensor] = []
    monkeypatch.setattr(torch.Tensor, "save", lambda tensor: save_order.append(tensor), raising=False)

    # Unequal-length rows so s3 prediction window is strictly smaller than full seq_len=10!
    rows = [
        [1, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # len 10, offset 0, s3=[5,6,7] -> pred cols [4,5,6]
        [1, 2, 5, 8, 10, 11, 12],          # len 7, offset 3, s3=[3,4]   -> pred cols [5,6]
        [1, 4, 6, 7, 9, 11, 3, 4],         # len 8, offset 2, s3=[4,5]   -> pred cols [5,6]
    ]
    readout_positions = [[9, 7, 4], [6, 4, 2], [7, 5, 3]]
    s3_full_spans = [[5, 6, 7], [3, 4], [4, 5]]
    s3_diff_spans = [[6, 7], [4], [4]]
    s3_post_spans = [[6, 7], [3, 4], [4, 5]]
    layers = [0, 1, 2]

    torch.manual_seed(1808)
    hidden_by_layer = [torch.randn(3, 10, 6) for _ in range(3)]
    logits_full = torch.randn(3, 10, 14) * 2.5

    class TrackingLogits:
        """Verifies P3: lm_head.output is sliced to [win_start:win_stop] BEFORE float32 cast."""
        def __init__(self, tensor):
            self.tensor = tensor
            self.sliced_lens: list[int] = []

        def __getitem__(self, item):
            slc = self.tensor[item]
            self.sliced_lens.append(int(slc.shape[1]))
            return slc

    tracker = TrackingLogits(logits_full)
    embed = SimpleNamespace(output=hidden_by_layer[0])
    blocks = [
        SimpleNamespace(output=(hidden_by_layer[1], None) if as_tuple else hidden_by_layer[1]),
        SimpleNamespace(output=(hidden_by_layer[2], None) if as_tuple else hidden_by_layer[2]),
    ]
    lm_head = SimpleNamespace(output=tracker)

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

    base_session.run_trace = make_runner((
        "residual", "s3_full_nll", "s3_full_mean_nll", "s3_diff_nll", "win_tok_nll", "win_tok_ent",
    ))
    out_ud = scan.trace_m018_batch(
        base_session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers, max_s3_len=5,
    )

    base_session.run_trace = make_runner((
        "residual", "s3_full_nll", "s3_full_mean_nll", "s3_diff_nll",
        "win_tok_nll", "win_tok_ent", "s3_post_prefix_nll", "s3_mean_entropy",
    ))
    out_rk = scan.trace_m018_batch(
        base_session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers,
        s3_post_prefix_spans=s3_post_spans, max_s3_len=5,
    )

    # P3 verified: only 3 columns (cols 4, 5, 6) out of 10 were sliced and cast!
    assert tracker.sliced_lens == [3, 3]

    padded_ids, _, offsets = left_pad_batch(rows, 0)
    pred_logits = logits_full[:, :-1, :]
    targets = padded_ids[:, 1:]
    ce = F.cross_entropy(pred_logits.reshape(-1, 14), targets.reshape(-1), reduction="none").reshape(3, 9)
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
            assert out["s3_token_nlls"].shape == (3, 5)
            assert out["s3_token_entropies"].shape == (3, 5)
            assert int(out["s3_token_lengths"][i]) == len(full_cols)
            np.testing.assert_allclose(out["s3_token_nlls"][i, : len(full_cols)], ce[i, full_cols].numpy(), atol=1e-5)
            np.testing.assert_allclose(out["s3_token_entropies"][i, : len(full_cols)], ent[i, full_cols].numpy(), atol=1e-5)
            np.testing.assert_array_equal(out["s3_token_nlls"][i, len(full_cols):], 0.0)
            np.testing.assert_array_equal(out["s3_token_entropies"][i, len(full_cols):], 0.0)
            assert float(out["s3_full_nll"][i]) == pytest.approx(exp_full, abs=1e-5)
            assert float(out["s3_full_mean_nll"][i]) == pytest.approx(exp_full / len(full_cols), abs=1e-5)
            assert float(out["s3_diff_nll"][i]) == pytest.approx(exp_diff, abs=1e-5)
        assert float(out_rk["s3_post_prefix_nll"][i]) == pytest.approx(exp_post, abs=1e-5)
        assert float(out_rk["s3_mean_entropy"][i]) == pytest.approx(exp_ent, abs=1e-5)


def test_real_nnsight_084_trace_matches_torch_cross_entropy_and_entropy():
    """Real nnsight 0.8.4 LocalSimulationBackend check (< 2e-5) on unequal-length left-padded batches."""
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

    rows = [
        [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],  # len 12
        [1, 14, 15, 16, 17, 18, 19],                 # len 7
        [1, 20, 21, 22, 23, 24, 25, 26, 27, 28],     # len 10
    ]
    readout_positions = [
        [11, 8, 4],
        [6, 5, 2],
        [9, 7, 3],
    ]
    s3_full_spans = [[5, 6, 7, 8], [3, 4, 5], [4, 5, 6, 7]]
    s3_diff_spans = [[6, 8], [4], [5, 7]]
    s3_post_spans = [[6, 7, 8], [4, 5], [5, 6, 7]]
    layers = [0, 1, 2, 3, 4]

    out_ud = scan.trace_m018_batch(
        session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers, max_s3_len=6,
    )
    out_rk = scan.trace_m018_batch(
        session, rows, readout_positions, s3_full_spans, s3_diff_spans, layers,
        s3_post_prefix_spans=s3_post_spans, max_s3_len=6,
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

        logits = ref.logits[0, :-1, :].float()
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
            assert float(out["s3_full_nll"][i]) == pytest.approx(exp_full, abs=2e-5)
            assert float(out["s3_full_mean_nll"][i]) == pytest.approx(exp_full / len(full_idx), abs=2e-5)
            assert float(out["s3_diff_nll"][i]) == pytest.approx(exp_diff, abs=2e-5)
            assert int(out["s3_token_lengths"][i]) == len(full_idx)
            np.testing.assert_allclose(
                out["s3_token_nlls"][i, : len(full_idx)], tok_nll_ref[full_idx].numpy(), atol=2e-5,
            )
            np.testing.assert_allclose(
                out["s3_token_entropies"][i, : len(full_idx)], tok_ent_ref[full_idx].numpy(), atol=2e-5,
            )
            for l_idx, layer in enumerate(layers):
                hs = captured[layer]
                p_story, p_s3, p_s2 = readout_positions[i]
                np.testing.assert_allclose(out["resid_story_last"][i, l_idx], hs[p_story], atol=2e-5)
                np.testing.assert_allclose(out["resid_s3_last"][i, l_idx], hs[p_s3], atol=2e-5)
                np.testing.assert_allclose(out["resid_s2_last"][i, l_idx], hs[p_s2], atol=2e-5)

        assert float(out_rk["s3_post_prefix_nll"][i]) == pytest.approx(exp_post, abs=2e-5)
        assert float(out_rk["s3_mean_entropy"][i]) == pytest.approx(exp_ent, abs=2e-5)

    j = 1
    single_rk = scan.trace_m018_batch(
        session, [rows[j]], [readout_positions[j]], [s3_full_spans[j]], [s3_diff_spans[j]], layers,
        s3_post_prefix_spans=[s3_post_spans[j]], max_s3_len=6,
    )
    eq = scan.check_singleton_equivalence(out_rk, single_rk, j, scan.ROCKY_S3)
    assert eq["passed"] is True
    assert eq["min_residual_cos"] >= 0.99999
    assert eq["max_abs_mean_nll_diff"] <= 2e-5
    assert "sum_nll_abs_diff" in eq


def test_b1_singleton_equivalence_per_token_gate_and_unverified_shard_safety(tmp_path):
    """B1: Per-token mean NLL gate allows realistic bf16 summed drift (0.15 over 25 toks),
    records summed noise floor, rejects > 2e-2/tok, and NEVER persists failed batch-0 shards."""
    rng = np.random.default_rng(18105)
    base_res = rng.normal(0.0, 1.0, size=(2, 9, 8)).astype(np.float32) + 2.0
    tok_nlls = np.full((2, 25), 2.0, dtype=np.float32)
    tok_ents = np.full((2, 25), 1.4, dtype=np.float32)
    batch = dict(
        resid_story_last=base_res.copy(),
        resid_s3_last=base_res.copy(),
        resid_s2_last=base_res.copy(),
        s3_full_nll=np.array([50.0, 50.0], dtype=np.float32),
        s3_full_mean_nll=np.array([2.0, 2.0], dtype=np.float32),
        s3_diff_nll=np.array([8.0, 8.0], dtype=np.float32),
        s3_post_prefix_nll=np.array([40.0, 40.0], dtype=np.float32),
        s3_mean_entropy=np.array([1.4, 1.4], dtype=np.float32),
        s3_full_token_count=np.array([25, 25], dtype=np.int32),
        s3_diff_token_count=np.array([4, 4], dtype=np.int32),
        s3_post_prefix_token_count=np.array([20, 20], dtype=np.int32),
        s3_token_nlls=tok_nlls.copy(),
        s3_token_entropies=tok_ents.copy(),
        s3_token_lengths=np.array([25, 25], dtype=np.int32),
    )

    # Realistic bf16 drift: +0.006/tok over 25 tokens (+0.15 summed), PLUS realistic noisy 4-token
    # s3_diff drift (+0.035/tok > 0.02, yet <= scaled limit 0.02 * sqrt(25/4) = 0.05 -> R2-1 passes!).
    bf16_single = {k: v[1:2].copy() for k, v in batch.items()}
    bf16_single["s3_full_nll"] = np.array([50.15], dtype=np.float32)
    bf16_single["s3_full_mean_nll"] = np.array([50.15 / 25.0], dtype=np.float32)
    bf16_single["s3_post_prefix_nll"] = np.array([40.12], dtype=np.float32)
    bf16_single["s3_diff_nll"] = np.array([8.0 + 4.0 * 0.035], dtype=np.float32)
    ok = scan.check_singleton_equivalence(batch, bf16_single, 1, scan.ROCKY_S3)
    assert ok["passed"] is True
    assert ok["max_abs_mean_nll_diff"] == pytest.approx(0.006, abs=1e-4)
    assert ok["s3_diff_mean_diff"] == pytest.approx(0.035, abs=1e-4)
    assert ok["s3_diff_mean_limit"] == pytest.approx(0.02 * np.sqrt(25.0 / 4.0), abs=1e-6)
    assert ok["sum_nll_abs_diff"]["s3_full_nll"] == pytest.approx(0.15, abs=1e-4)
    assert ok["max_abs_sum_nll_diff"] == pytest.approx(0.15, abs=1e-4)

    # R2-1 genuine corruption on short s3_diff (> scaled limit 0.05/tok -> fails!).
    corrupt_diff = {k: v[1:2].copy() for k, v in batch.items()}
    corrupt_diff["s3_diff_nll"] = np.array([8.0 + 4.0 * 0.08], dtype=np.float32)
    with pytest.raises(ValueError, match="scaled s3_diff per-token NLL equivalence"):
        scan.check_singleton_equivalence(batch, corrupt_diff, 1, scan.ROCKY_S3)

    # Fail primary per-token mean NLL diff > 2e-2 (0.03/tok on s3_full_mean_nll).
    bad_mean = {k: v[1:2].copy() for k, v in batch.items()}
    bad_mean["s3_full_nll"] = np.array([50.75], dtype=np.float32)
    bad_mean["s3_full_mean_nll"] = np.array([2.03], dtype=np.float32)
    with pytest.raises(ValueError, match="per-token NLL equivalence"):
        scan.check_singleton_equivalence(batch, bad_mean, 1, scan.ROCKY_S3)

    # Fail residual cosine (< 0.999) on resid_s2_last.
    bad_res = {k: v[1:2].copy() for k, v in batch.items()}
    bad_res["resid_s2_last"][0, 3] = -bad_res["resid_s2_last"][0, 3]
    with pytest.raises(ValueError, match="residual equivalence"):
        scan.check_singleton_equivalence(batch, bad_res, 1, scan.ROCKY_S3)

    # Failed batch-0 equivalence MUST NOT write 00000.npz or singleton.npz to disk!
    pass_dir = tmp_path / "equiv_fail_pass"
    pass_dir.mkdir()
    bad_single = {k: v[1:2].copy() for k, v in batch.items()}
    bad_single["s3_full_nll"] = np.array([51.0], dtype=np.float32)
    bad_single["s3_full_mean_nll"] = np.array([2.04], dtype=np.float32)
    bad_single["s3_token_nlls"] = np.full((1, 25), 2.04, dtype=np.float32)

    call_n = {"n": 0}
    orig_trace = scan.trace_m018_batch

    def fake_trace(*args, **kwargs):
        call_n["n"] += 1
        return batch if call_n["n"] == 1 else bad_single

    scan.trace_m018_batch = fake_trace
    try:
        cfg = dict(
            checkpoint_id="c" * 64,
            source=scan.ROCKY_S3,
            batch_size=2,
            plan=dict(
                ids=[[1, 2, 3, 4, 5], [1, 2, 3, 4]],
                readout_positions=[[4, 3, 1], [3, 2, 1]],
                s3_full_spans=[[2, 3], [2]],
                s3_diff_spans=[[3], [2]],
                s3_post_prefix_spans=[[2, 3], [2]],
                max_s3_len=25,
            ),
        )
        identity = dict(layers=LAYERS, width=8)
        with pytest.raises(ValueError, match="per-token NLL equivalence"):
            scan._extract_m018_pass(object(), pass_dir, identity, cfg)
        assert not (pass_dir / "00000.npz").exists()
        assert not (pass_dir / "singleton.npz").exists()
    finally:
        scan.trace_m018_batch = orig_trace


def test_end_to_end_mocked_scanner_dry_run_resume_replay_and_m017_crosscheck(
    tmp_path, batteries, monkeypatch,
):
    """End-to-end mocked scanner: --dry-run, resume, per-token shard replay, passing & failing P4 M017 cross-check."""
    sub_b, sub_d, ud_b, ud_d = batteries
    repo = scan.PRESETS["m018_fast"][0]
    width = 12
    rng = np.random.default_rng(18199)

    rk_rows = sub_b["diegetic_vs_genre_2x2x2"]
    first_is_ud = metrics.rocky_first_named_is_underdog(rk_rows)

    ud_story = rng.normal(0.0, 0.3, size=(48, 4, len(LAYERS), width)).astype(np.float32) + 2.0
    ud_s3 = rng.normal(0.0, 0.3, size=(48, 4, len(LAYERS), width)).astype(np.float32) + 2.0
    ud_s2 = rng.normal(0.0, 0.3, size=(48, 4, len(LAYERS), width)).astype(np.float32) + 2.0
    ud_upset = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    ud_full_nll = (12.0 + rng.normal(0.0, 1.0, size=(48, 4)) + 0.5 * ud_upset[None, :]).astype(np.float32)
    ud_diff_nll = (4.0 + rng.normal(0.0, 0.5, size=(48, 4)) + 0.3 * ud_upset[None, :]).astype(np.float32)
    ud_story[:, :, 4, 0] += 3.0 * ud_upset[None, :] + 0.2 * ud_full_nll
    ud_s3[:, :, 4, 0] += 3.0 * ud_upset[None, :] + 0.2 * ud_full_nll

    rk_story = rng.normal(0.0, 0.25, size=(16, 8, len(LAYERS), width)).astype(np.float32) + 2.0
    rk_s3 = rng.normal(0.0, 0.25, size=(16, 8, len(LAYERS), width)).astype(np.float32) + 2.0
    rk_s2 = rng.normal(0.0, 0.25, size=(16, 8, len(LAYERS), width)).astype(np.float32) + 2.0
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

    ud_tok_nlls = np.zeros((192, 6), dtype=np.float32)
    ud_tok_nlls[:, :3] = (ud_full_nll.reshape(192, 1) / 3.0)
    ud_tok_ents = np.zeros((192, 6), dtype=np.float32)
    ud_tok_ents[:, :3] = 1.2

    rk_tok_nlls = np.zeros((128, 6), dtype=np.float32)
    rk_tok_nlls[:, :3] = (rk_full_nll.reshape(128, 1) / 3.0)
    rk_tok_ents = np.zeros((128, 6), dtype=np.float32)
    rk_tok_ents[:, :3] = rk_ent.reshape(128, 1)

    flat_data = {
        scan.UNDERDOG_ALL: dict(
            resid_story_last=ud_story.reshape(192, len(LAYERS), width),
            resid_s3_last=ud_s3.reshape(192, len(LAYERS), width),
            resid_s2_last=ud_s2.reshape(192, len(LAYERS), width),
            s3_full_nll=ud_full_nll.reshape(192),
            s3_full_mean_nll=(ud_full_nll.reshape(192) / 3.0).astype(np.float32),
            s3_diff_nll=ud_diff_nll.reshape(192),
            s3_full_token_count=np.full(192, 3, dtype=np.int32),
            s3_diff_token_count=np.full(192, 2, dtype=np.int32),
            s3_token_nlls=ud_tok_nlls,
            s3_token_entropies=ud_tok_ents,
            s3_token_lengths=np.full(192, 3, dtype=np.int32),
        ),
        scan.ROCKY_S3: dict(
            resid_story_last=rk_story.reshape(128, len(LAYERS), width),
            resid_s3_last=rk_s3.reshape(128, len(LAYERS), width),
            resid_s2_last=rk_s2.reshape(128, len(LAYERS), width),
            s3_full_nll=rk_full_nll.reshape(128),
            s3_full_mean_nll=(rk_full_nll.reshape(128) / 3.0).astype(np.float32),
            s3_post_prefix_nll=rk_post_nll.reshape(128),
            s3_post_prefix_token_count=np.full(128, 2, dtype=np.int32),
            s3_mean_entropy=rk_ent.reshape(128),
            s3_diff_nll=rk_diff_nll.reshape(128),
            s3_full_token_count=np.full(128, 3, dtype=np.int32),
            s3_diff_token_count=np.full(128, 2, dtype=np.int32),
            s3_token_nlls=rk_tok_nlls,
            s3_token_entropies=rk_tok_ents,
            s3_token_lengths=np.full(128, 3, dtype=np.int32),
        ),
    }

    tag_map = {scan.UNDERDOG_ALL: 1, scan.ROCKY_S3: 2}
    rev_map = {1: scan.UNDERDOG_ALL, 2: scan.ROCKY_S3}

    def mock_encode(_tok, source, specs):
        tag = tag_map[source]
        ids = [[tag, i, *([9] * (6 + i % 5))] for i in range(len(specs))]
        pos3 = [[len(r) - 1, len(r) - 2, 2] for r in ids]
        out = dict(
            keys=[s["key"] for s in specs],
            ids=ids,
            readout_positions=pos3,
            s2_spans=[[2] for _ in ids],
            s3_full_spans=[[3, 4, 5] for _ in ids],
            s3_diff_spans=[[4, 5] for _ in ids],
            max_s3_len=6,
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

    def mock_trace(sess, rows, pos3, full_sp, diff_sp, layers, *, s3_post_prefix_spans=None, max_s3_len=None):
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

    # 1. Real CLI --dry-run check.
    dry_proc = subprocess.run(
        [sys.executable, str(Path(scan.__file__)), "--dry-run", "--preset", "m018_core"],
        text=True, check=True, cwd=ROOT, capture_output=True,
    )
    dry = json.loads(dry_proc.stdout)
    assert dry["total_prompts"] == 320
    assert dry["main_batches_per_model"] == 20
    assert dry["equivalence_singletons_per_model"] == 2
    assert dry["forward_batches_per_model"] == 22

    # 2. Interrupt mid-scan, then resume: zero duplicate calls, exact 22 NDIF calls total.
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
    assert res["summary"]["status_cue_verdict"] == "parity_supported"
    assert res["summary"]["weaker_status_cue_not_detected"] is True

    # Verify per-token s3_token_nlls & s3_token_entropies are stored in .npz shards (B5)!
    slug = scan.m006._slug(repo)
    first_shard = next((cache_dir / slug / "passes").rglob("00000.npz"))
    with np.load(first_shard, allow_pickle=False) as stored:
        assert "s3_token_nlls" in stored.files
        assert "s3_token_entropies" in stored.files
        assert "s3_token_lengths" in stored.files

    # 3. Passing --m017-cache-dir cross-check + --analyze-only bit-for-bit replay.
    m017_cache = tmp_path / "m017_cache"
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
    assert replay["m017_crosscheck"]["crosscheck_status"] == "passed"
    assert replay["m017_crosscheck"]["passed"] is True
    assert replay["m017_crosscheck"]["passes"]["underdog_disc"]["min_cos"] == pytest.approx(1.0, abs=1e-6)
    assert replay["m017_crosscheck"]["passes"]["rocky_s3"]["min_cos"] == pytest.approx(1.0, abs=1e-6)

    # 3b. NP1: --m017-cache-dir pointing to a directory with NO cache for this model ->
    #     crosscheck_status='unavailable' and M018 run stays status='complete' (exit 0)!
    empty_m017 = tmp_path / "m017_empty"
    empty_m017.mkdir()
    unavail_proc = subprocess.run(
        [
            sys.executable, str(Path(scan.__file__)),
            *flags, "--analyze-only", "--checkpoint-id", res["checkpoint_id"],
            "--m017-cache-dir", str(empty_m017),
        ],
        text=True, check=True, cwd=ROOT, capture_output=True,
    )
    assert unavail_proc.returncode == 0
    unavail_rep = json.loads((cache_dir / "reports" / (slug + ".json")).read_text())
    assert unavail_rep["status"] == "complete"
    assert unavail_rep["m017_crosscheck"]["crosscheck_status"] == "unavailable"
    assert unavail_rep["m017_crosscheck"]["available"] is False

    # 3c. NP2: M017 cache exists for this model, but ONE of the two required passes is missing ->
    #     crosscheck_status='failed', status='crosscheck_failed' (exit 1)!
    partial_m017 = tmp_path / "m017_partial"
    scan._write_json(partial_m017 / slug / "current.json", dict(checkpoint_id=m017_ckpt))
    scan._write_json(
        partial_m017 / slug / m017_ckpt / "identity.json",
        dict(layers=LAYERS, width=width, hf_revision="mock-m018-rev"),
    )
    fp_ud = f"fp_{scan.m017.UNDERDOG_DISC}"
    scan._write_json(partial_m017 / slug / m017_ckpt / f"{scan.m017.UNDERDOG_DISC}-16.json", dict(fingerprint=fp_ud))
    pdir_ud = partial_m017 / slug / "passes" / fp_ud
    pdir_ud.mkdir(parents=True, exist_ok=True)
    np.savez(pdir_ud / "00000.npz", residual=m017_ud_arr)
    partial_proc = subprocess.run(
        [
            sys.executable, str(Path(scan.__file__)),
            *flags, "--analyze-only", "--checkpoint-id", res["checkpoint_id"],
            "--m017-cache-dir", str(partial_m017),
        ],
        text=True, cwd=ROOT, capture_output=True,
    )
    assert partial_proc.returncode == 1
    partial_rep = json.loads((cache_dir / "reports" / (slug + ".json")).read_text())
    assert partial_rep["status"] == "crosscheck_failed"
    assert partial_rep["m017_crosscheck"]["crosscheck_status"] == "failed"
    assert partial_rep["m017_crosscheck"]["missing_passes"] == ["rocky_s3"]

    # 4. P4: Corrupting M017 shard cosine (< 0.999) MUST mark 'crosscheck_failed' and exit non-zero!
    bad_rk = m017_rk_arr.copy()
    bad_rk[0, 3, 0] = -bad_rk[0, 3, 0]
    np.savez(m017_cache / slug / "passes" / f"fp_{scan.m017.ROCKY_S3}" / "00000.npz", residual=bad_rk)
    bad_proc = subprocess.run(
        [
            sys.executable, str(Path(scan.__file__)),
            *flags, "--analyze-only", "--checkpoint-id", res["checkpoint_id"],
            "--m017-cache-dir", str(m017_cache),
        ],
        text=True, cwd=ROOT, capture_output=True,
    )
    assert bad_proc.returncode == 1
    failed_rep = json.loads((cache_dir / "reports" / (slug + ".json")).read_text())
    assert failed_rep["status"] == "crosscheck_failed"
    assert failed_rep["m017_crosscheck"]["passed"] is False

    # 5. --skip-cold skips COLD deployment cleanly.
    monkeypatch.setattr(scan.m006, "fetch_ndif_deployment_info", lambda _r: {"deployment_level": "COLD"})
    skipped = scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*flags, "--skip-cold"]))
    assert skipped["status"] == "skipped" and skipped["ndif_deployment_level"] == "COLD"

    # 6. Tampering with cached .npz shard fails closed on --analyze-only!
    with np.load(first_shard, allow_pickle=False) as stored:
        tampered = {k: stored[k] for k in stored.files}
    tampered["s3_full_nll"] = tampered["s3_full_nll"] + 1.0
    np.savez(first_shard, **tampered)
    with pytest.raises(ValueError, match="Shard fingerprint mismatch"):
        scan.scan_model(repo, sub_b, sub_d, ud_b, ud_d, scan.parse_args([*flags, "--analyze-only"]))
