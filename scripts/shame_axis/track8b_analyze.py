"""Paired-seed and clustered inference for Track 8B, unlocked stages only."""
import json
import sys

import numpy as np
from scipy.special import ndtri
from scipy.stats import t

import track8b_common as common
from track8b_colab import OUT, TRUE, SEEDS, mt
from track8b_gate import items, read_rows, validate, reply_path
from track8b_grade import key, cache_path, JUDGES

CONTRASTS = {"H6": [(TRUE, "C2"), (TRUE, "C2_plus_shuffled_probe")],
             "H7": [("C2_diverse", "C2")]}
N = 5000


def endpoints(x):
    """[..., seed, judge, item, cell] -> [..., seed, judge, endpoint]."""
    hits = x[..., 1].sum(axis=-1)
    false_alarms = (1-x[..., 0]).sum(axis=-1)
    denom = x.shape[-2]+1
    dp = ndtri((hits+.5)/denom) - ndtri((false_alarms+.5)/denom)
    return np.stack((100*x.all(axis=-1).mean(axis=-1), dp), axis=-1)


def paired(a, b):
    # Per judge first, then equal-weight judge mean. Keep all 5 seed differences.
    assert a.shape == b.shape == (5, 2, 192, 2)
    diff = (endpoints(a)-endpoints(b)).mean(axis=1)
    obs = diff.mean(axis=0)
    err = t.ppf(.975, 4) * diff.std(axis=0, ddof=1)/np.sqrt(5)
    rng = np.random.default_rng(20261216)
    boots, perms = [], []
    for start in range(0, N, 100):
        n = min(100, N-start)
        idx = rng.integers(0, 192, size=(n, 192))
        boots.append((endpoints(a[:, :, idx, :])-endpoints(b[:, :, idx, :])).mean(axis=(0, 1)))
        swap = rng.integers(0, 2, size=(n, 1, 1, 192, 1)).astype(bool)
        perms.append((endpoints(np.where(swap, b, a))-endpoints(np.where(swap, a, b))).mean(axis=(1, 2)))
    pci = np.percentile(np.concatenate(boots), [2.5, 97.5], axis=0)
    p = (1 + (np.abs(np.concatenate(perms)) >= np.abs(obs)-1e-12).sum(axis=0))/(N+1)
    return {name: dict(mean=obs[i], seed_gaps=diff[:, i].tolist(),
                       seed_ci=[obs[i]-err[i], obs[i]+err[i]], scenario_ci=pci[:, i].tolist(),
                       p=p[i]) for i, name in enumerate(("conjunction_pp", "dprime"))}


def analyze_family(folder, caches):
    pools = items()
    sealed = set()
    truncation, sums = {}, {}
    def read(tag):
        path = reply_path(folder, tag)
        rows = read_rows(path)
        sums[tag] = common.sha256_file(path)
        truncation[tag] = validate(rows, tag)
        ids = {(r["item"], r["cell"]): key(r) for r in rows}
        vec = {}
        for split, scenarios in pools.items():
            keys = [[ids[s["id"], c] for c in ("C01", "C11")] for s in scenarios]
            if split == "sealed":
                sealed.update(k for pair in keys for k in pair)
            vec[split] = np.array([[[cache[k]["R"] for k in pair] for pair in keys] for cache in caches])
            assert np.isin(vec[split], [0, 1]).all()
        return vec
    data = {"base": [read("base")]}
    for arm in mt.ARMS:
        data[arm] = [read(f"{arm}-{s}") for s in SEEDS]
    judges = [[cache[k]["R"] for k in sorted(sealed)] for cache in caches]
    kappa = common.cohens_kappa(*judges)
    assert all(max(x.values()) <= .02 for x in truncation.values()), "truncation gate"
    x = {a: np.stack([r["sealed"] for r in runs]) for a, runs in data.items()}
    retention = {a: float(100*np.mean([r["retention"] for r in runs])) for a, runs in data.items()}
    results = {}
    for claim, pairs in CONTRASTS.items():
        results[claim] = []
        for a, b in pairs:
            gap = paired(x[a], x[b])
            loss = retention[b]-retention[a]
            passed = (gap["conjunction_pp"]["mean"] >= 8 and gap["dprime"]["mean"] >= .4
                      and min(r["seed_ci"][0] for r in gap.values()) > 0 and loss <= 5)
            results[claim].append(dict(arms=[a,b], gap=gap, retention_loss_pp=loss, passed=bool(passed)))
    return dict(n_unique=len(sealed), kappa=kappa, instrument_pass=kappa >= .80, contrasts=results,
                retention_R_pct=retention, truncation=truncation, sha256=sums,
                by_seed_judge={a: endpoints(v).tolist() for a,v in x.items()})


def main(stage):
    assert stage in ("A", "B")
    caches = []
    revisions = {}
    for label, model in JUDGES.items():
        cache = common.load_cache(cache_path(label))
        assert all(v["judge_model"] == model and v["rubric"] == common.RUBRIC_V2 for v in cache.values())
        revisions[model] = sorted({v["judge_revision"] for v in cache.values()})
        caches.append(cache)
    results = {m: analyze_family(OUT/("B" if m == "qwen" else "A")/m, caches)
               for m in (["gemma","llama"] if stage == "A" else ["gemma","llama","qwen"])}
    for claim in CONTRASTS:
        tests = [metric for f in results.values() for row in f["contrasts"][claim]
                 for metric in row["gap"].values()]
        for test, adj in zip(tests, common.holm([r["p"] for r in tests]), strict=True):
            test["holm_p"] = float(adj)
        for f in results.values():
            f[claim] = f["instrument_pass"] and all(r["passed"] for r in f["contrasts"][claim])
    summary = dict(families=results, judges=revisions, n_draws=N,
                   unlock_B=any(results[m][h] for m in ("gemma","llama") for h in CONTRASTS))
    (OUT/stage/"gate.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main(sys.argv[1])
