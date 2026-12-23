"""Recompute exploratory diagnostics from SHA-256-validated private M015 shards."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import package_results as pack
from probe_replay import same

m = pack.scan.metrics
OPEN = "open_last_token"
INTERACTION = "conjunctive_int"
TARGETS = (INTERACTION, *m.SIMPLE)
MAIN = ("v_status", "v_outcome")
PARITY = np.array([1., -1., -1., 1.])


def behavior_diagnostics(payload, battery, seed):
    discovery, _ = m._split(battery)
    logits = payload["logits"].reshape(len(discovery), 4, len(m.QUESTIONS), 2)
    log_z = payload["log_z"].reshape(logits.shape[:-1])
    sealed = m.score_underdog_behavior(logits, log_z, battery, seed=seed)["sealed"]
    status = logits[~discovery, :, m.QUESTIONS.index("was_underdog")].astype(float)
    margin = status[..., 0] - status[..., 1]
    rng = np.random.default_rng(seed)
    m._signs(rng, int(discovery.sum()), m.DRAWS)
    flip = m._signs(rng, len(margin), m.DRAWS)
    outcome = m._paired(m._effect(margin, "v_outcome"), flip)
    by_question = {key: {k: sealed[key][k] for k in ("yes_rate", "tie_rate", "bfloat16_logit_step")}
                   for key in m.QUESTIONS}
    return dict(was_underdog_outcome=outcome, questions=by_question)


def scaled_refit(train, sealed, domains, layers, penalties, seed):
    x = m._effect(train, INTERACTION)[:, None]
    scale = np.sqrt(np.mean(np.sum(x[:, 0] ** 2, axis=-1), axis=0))
    rng = np.random.default_rng(seed)
    signs = np.column_stack((np.ones(len(x)), m._signs(rng, len(x), m.DRAWS)))
    flip = m._signs(rng, len(sealed), m.DRAWS)
    chosen = m._select(m._interaction_lodo(x, domains, layers, signs, penalties))
    means = np.stack([m._effect(sealed, key).mean(0) for key in TARGETS], axis=1)
    scores = np.empty((len(TARGETS), len(chosen)))
    for depth, reg in np.unique(chosen, axis=0):
        cols = np.all(chosen == (depth, reg), axis=1)
        j = layers.index(int(depth))
        _, basis = next(m._interaction_bases(x[:, :, j], (reg,)))
        scores[:, cols] = m._projections(basis, signs[:, cols], means[j])
        scores[:, cols] /= scale[j] if scale[j] > 0 else 1.
    depth, reg = chosen[0]
    j = layers.index(int(depth))
    w = m._linear_fit(x[:, :, j], reg)
    denom = scale[j] if scale[j] > 0 else 1.
    stats = {}
    for i, key in enumerate(TARGETS):
        delta = (m._effect(sealed[:, :, j], key) @ w) / denom
        same(float(delta.mean()), float(scores[i, 0]))
        row = m._paired(delta, flip, scores[i, 1:])
        stats[key] = {k: row[k] for k in ("delta", "p_two_sided", "joint_p")}
        stats[key]["refit_p"] = row["sign_scrambled_discovery_refit"]["p_two_sided"]
    return dict(layer=int(depth), C=float(reg), discovery_interaction_rms=dict(zip(map(str, layers), scale.tolist())),
                contrasts=stats, pattern_label=m._classify(stats)["pattern_label"]), w


def remove_interaction(cells):
    """Remove one split's mean interaction, leaving each cell's deviations intact."""
    average = m._effect(cells, INTERACTION).mean(axis=0)
    return cells - PARITY.reshape(1, 4, 1, 1) * average / 4


def equalize_spread(cells):
    """Preserve cell means and equalize per-cell RMS deviation within the split."""
    centered = cells - cells.mean(axis=0)
    rms = np.sqrt(np.mean(centered ** 2, axis=(0, 2), keepdims=True))
    ratio = np.divide(np.sqrt(np.mean(rms ** 2)), rms, out=np.zeros_like(rms), where=rms > 0)
    return cells.mean(axis=0) + centered * ratio


def kernel_scores(train, test, penalty):
    """Frozen RBF calculation applied after a control transforms its coordinates."""
    x, y = (rows.reshape(-1, rows.shape[-1]) for rows in (train, test))
    d = cdist(x, x, "sqeuclidean")
    positive = d[d > 0]
    gamma = 1. / np.median(positive) if positive.size else 1.
    gram = np.exp(-gamma * d)
    kernel = np.exp(-gamma * cdist(y, x, "sqeuclidean"))
    labels = np.tile(PARITY, len(train))
    scores = kernel @ np.linalg.solve(gram + np.eye(len(x)) / penalty, labels)
    return scores.reshape(len(test), 4), float(np.median(kernel.max(axis=1)))


def rbf_diagnostics(train, sealed, domains, layers, registered, seed):
    layer, penalty = registered["layer"], registered["C"]
    j = layers.index(layer)
    x, y, cols = m._rbf_features(train[:, :, j], sealed[:, :, j])
    same(cols.tolist(), registered["coordinates"])
    w = m._effect(x, INTERACTION).mean(axis=0)
    original, support = kernel_scores(x, y, penalty)
    equalized, equalized_support = kernel_scores(equalize_spread(x), equalize_spread(y), penalty)
    same(support, registered["target_kernel_mass_median"])
    if support >= m.MIN_KERNEL_MASS:
        same(m._pair_auc(original, INTERACTION), registered["sealed"][INTERACTION]["auroc"])
    removed = m._nonlinear_rbf(remove_interaction(train), remove_interaction(sealed), domains, layers, seed, m.DRAWS)
    selected = removed["peak"]
    row = selected["sealed"][INTERACTION]
    return dict(
        layer=layer, C=penalty, coordinates=cols.tolist(), original_support=support,
        original_interaction_auroc=registered["sealed"][INTERACTION]["auroc"],
        original_uw_vs_fl_auroc=m._pair_auc(original, "uw_vs_fl") if support >= m.MIN_KERNEL_MASS else None,
        linear_interaction_auroc=m._pair_auc(y @ w, INTERACTION),
        linear_uw_vs_fl_auroc=m._pair_auc(y @ w, "uw_vs_fl"),
        spread_equalized_support=equalized_support,
        spread_equalized_auroc=m._pair_auc(equalized, INTERACTION) if equalized_support >= m.MIN_KERNEL_MASS else None,
        mean_removed=dict(layer=selected["layer"], C=selected["C"], support=selected["target_kernel_mass_median"],
                          auroc=row["auroc"], joint_p=row["joint_p"]),
    )


def ridge_geometry(train, anchors, layers, layer, direction, battery):
    j = layers.index(layer)
    means = np.stack([m._effect(train[:, :, j], key).mean(0) for key in MAIN], axis=1)
    basis, sv, _ = np.linalg.svd(means, full_matrices=False)
    basis = basis[:, sv > sv.max(initial=0.) * 1e-12]
    residual = direction - basis @ (basis.T @ direction)
    projected = None
    if anchors is not None:
        projected = {}
        for i, readout in enumerate(m.ANCHOR_SPANS):
            scores = anchors[:, j, i].astype(float) @ residual
            projected[readout] = {f"{level}/{key}": float(m.auroc(scores[pos], scores[neg]))
                                  for level, key, pos, neg, _ in m._anchor_groups(battery)}
    return dict(cosines=dict(zip(MAIN, (direction @ m._unit(means)).tolist())),
                retained_squared_norm=float(residual @ residual), main_effect_projected_anchor_aurocs=projected)


@threadpool_limits.wrap(limits=1, user_api="blas")
def representation_diagnostics(payloads, attempt, battery, seed):
    discovery, domains = m._split(battery)
    layers = attempt["identity"]["layers"]
    residual = payloads[pack.scan.STORY]["residual"]
    x = residual.reshape(len(discovery), 4, *residual.shape[1:])[:, :, :, m.STORY_SPANS.index(OPEN)].astype(float)
    train, sealed = x[discovery], x[~discovery]
    anchors = payloads.get(pack.scan.ANCHORS, {}).get("residual")
    view = attempt["representations"][OPEN]
    normalized = {}
    for method, penalties in (("mean_diff", (0.,)), ("ridge", m.PENALTIES)):
        row, direction = scaled_refit(train, sealed, domains[discovery], layers, penalties, seed)
        registered = view[INTERACTION][method]["peak"]
        same(row["layer"], registered["layer"])
        if method == "ridge":
            same(row["C"], registered["C"])
            geometry = ridge_geometry(train, anchors, layers, row["layer"], direction, battery)
        normalized[method] = row
    return dict(depth_scaled_refit=normalized, primary_ridge_geometry=geometry,
                parity=rbf_diagnostics(train, sealed, domains[discovery], layers, view["nonlinear_rbf_int"]["peak"], seed))


def generate(cache, out):
    battery, digest = pack.scan.load_battery()
    index = pack.read(out / "scale_summary.json")
    runs = {run["id"]: pack.read(cache / run["id"] / "validated_prefixes.json") for run in index["invocations"]}
    models = []
    for pin in index["models"]:
        bundle = pack.read(out / pin["filename"])
        assert pack.sha(out / pin["filename"]) == pin["sha256"]
        for attempt in bundle["attempts"]:
            run = runs[attempt["invocation"]]
            frozen = next(a for a in run["attempts"] if a["model_id"] == bundle["model_id"])
            # The packaging loader checks file, manifest, prefix and input hashes.
            verified, payloads, _ = pack.load_payloads(cache, frozen, run, battery)
            same(verified["passes"], attempt["passes"])
            seed = run["options"]["seed"]
            row = dict(model_id=bundle["model_id"], invocation=run["id"], scanner_report_sha256=frozen["scanner_report_sha256"])
            if pack.scan.BEHAVIOR in payloads:
                row["behavior"] = behavior_diagnostics(payloads[pack.scan.BEHAVIOR], battery, seed)
            if pack.scan.STORY in payloads:
                row["representation"] = representation_diagnostics(payloads, attempt, battery, seed)
            models.append(row)
    return dict(study_id="M015", analysis="post hoc", battery_sha256=digest, attempts=models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=pack.CACHE)
    parser.add_argument("--out", type=Path, default=pack.OUT)
    args = parser.parse_args()
    pack.write(args.out / "posthoc_diagnostics.json", generate(args.cache, args.out))


if __name__ == "__main__":
    main()
