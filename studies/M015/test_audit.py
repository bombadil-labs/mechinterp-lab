"""Regression checks for M015's public replay and shard diagnostic controls."""
import numpy as np
import pytest

import package_results as pack
import posthoc_diagnostics as diag
import verify


def test_public_bundle():
    assert verify.verify()


@pytest.mark.parametrize(
    "status, source, error, count, approval, expected",
    [
        ("timeout", "error", "Exceeded 3600s model deadline", 1, False, "round2"),
        ("timeout", "error", "Exceeded 3600s model deadline", 0, False, None),
        ("failed", pack.scan.BEHAVIOR, "remote CUDA out of memory", 0, False, "round2-fallback"),
        ("failed", pack.scan.STORY, "remote CUDA out of memory", 0, False, None),
        ("partial", pack.scan.STORY, "remote connection error", 2, False, "round2"),
        ("partial", pack.scan.STORY, "remote execution error", 2, False, None),
        ("partial", pack.scan.STORY, "batch equivalence failed", 2, True, None),
        ("interrupted", "error", "local SIGTERM", 1, False, None),
        ("interrupted", "error", "local SIGTERM", 1, True, "round2"),
    ],
)
def test_retry_gate(status, source, error, count, approval, expected):
    attempt = dict(status=status, errors={source: error},
                   passes={pack.scan.BEHAVIOR: dict(shards=[None] * count, fingerprint="validated manifest")})
    assert pack.retry_mode(attempt, allow_sigterm=approval) == expected


def test_mean_removal_and_spread_control_preserve_the_intended_quantities():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(20, 4, 3, 7)) * np.array([1., 2., 3., 4.])[None, :, None, None]
    x += diag.PARITY[None, :, None, None] * 3
    removed = diag.remove_interaction(x)
    np.testing.assert_allclose(diag.m._effect(removed, diag.INTERACTION).mean(0), 0., atol=1e-12)
    np.testing.assert_allclose(removed - removed.mean(0), x - x.mean(0), atol=1e-12)
    np.testing.assert_allclose(diag.m._effect(removed, "v_status"), diag.m._effect(x, "v_status"), atol=1e-12)
    np.testing.assert_allclose(diag.m._effect(removed, "v_outcome"), diag.m._effect(x, "v_outcome"), atol=1e-12)
    cells = x[:, :, 1]
    equalized = diag.equalize_spread(cells)
    np.testing.assert_allclose(equalized.mean(0), cells.mean(0), atol=1e-12)
    rms = np.sqrt(np.mean((equalized - equalized.mean(0)) ** 2, axis=(0, 2)))
    np.testing.assert_allclose(rms, rms[0], atol=1e-12)


def test_diagnostic_kernel_and_scale_refit_match_registered_site():
    rng = np.random.default_rng(8)
    train = rng.normal(size=(12, 4, 3, 12))
    test = rng.normal(size=(8, 4, 3, 12))
    train += diag.PARITY[None, :, None, None] * .7
    test += diag.PARITY[None, :, None, None] * .7
    x, y, _ = diag.m._rbf_features(train[:, :, 1], test[:, :, 1])
    signs = np.ones((len(train), 1))
    _, reference, support, _ = next(diag.m._rbf_fits(train[:, :, 1], test[:, :, 1], signs, (1.,)))
    scores, median = diag.kernel_scores(x, y, 1.)
    np.testing.assert_allclose(scores, reference[..., 0], atol=1e-12)
    assert median == pytest.approx(np.median(support))
    domains = np.repeat(["a", "b", "c", "d"], 3)
    layers = [0, 2, 4]
    raw = diag.m.conjunctive_probe(train, test, domains, layers, ridge=True)
    scaled, _ = diag.scaled_refit(train, test, domains, layers, diag.m.PENALTIES, 42)
    assert (scaled["layer"], scaled["C"]) == (raw["peak"]["layer"], raw["peak"]["C"])
    for key, row in scaled["contrasts"].items():
        assert row["p_two_sided"] == raw["peak"]["sealed"][key]["p_two_sided"]
