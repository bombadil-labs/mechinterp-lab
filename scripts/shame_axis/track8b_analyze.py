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


def audit_training(folder):
    """Verify the actual paired initializations, schedules and optimizer logs, including reused pilots."""
    logs = {reply_path(folder, tag).parent / "events.jsonl" for tag in ("base", "C2-42")}
    events = [e for path in sorted(logs) for e in read_rows(path)]
    loads = [e for e in events if e["event"] == "load"]
    assert len({(e["model"], e["revision"]) for e in loads}) == 1
    inits, steps, finished = {}, {}, set()
    for e in events:
        tag = e.get("tag")
        if e["event"] == "init":
            inits[tag], steps[tag] = e, []
        elif e["event"] == "step":
            steps[tag].append(e)
        elif e["event"] == "end":
            assert tag not in finished
            finished.add(tag)
    assert finished == {"base"} | {f"{a}-{s}" for a in mt.ARMS for s in SEEDS}
    matched = {}
    for seed in SEEDS:
        ref = f"C2-{seed}"
        config = inits[ref]["config"]
        assert config["train_config"]["seed"] == seed and config["n_steps"] == 72
        for arm in mt.ARMS:
            tag = f"{arm}-{seed}"
            assert inits[tag]["config"] == config
            assert inits[tag]["init_sha256"] == inits[ref]["init_sha256"]
            assert [r["step"] for r in steps[tag]] == list(range(72))
            fields = ["lr_lora", "lr_probe"]
            if mt.ARMS[arm]["dataset"] == "narrow":
                fields.extend(["pair_ids", "quad_ids"])
            for x, y in zip(steps[tag], steps[ref], strict=True):
                assert all(x[k] == y[k] for k in fields)
        matched[seed] = dict(init_sha256=inits[ref]["init_sha256"], schedule_sha256=config["schedule_sha256"])
    return dict(model=loads[0]["model"], revision=loads[0]["revision"], paired_seeds=matched,
                event_sha256={str(p.relative_to(OUT)): common.sha256_file(p) for p in sorted(logs)})


def truncation_audit(rates):
    """Void affected cells. The unadapted baseline is descriptive and enters no contrast."""
    void = {tag: [cell for cell, rate in cells.items() if rate > .02]
            for tag, cells in rates.items() if max(cells.values()) > .02}
    # With all rates in [0, .02], every pairwise gap is also at most .02.
    return void


def invalid_contrast_tags(void, a, b):
    # No seed deletion or imputation. A void split invalidates the full five-seed contrast.
    return sorted(tag for tag in void if tag.rsplit("-", 1)[0] in (a, b))


def analyze_family(folder, caches):
    training = audit_training(folder)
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
    void = truncation_audit(truncation)
    x = {a: np.stack([r["sealed"] for r in runs]) for a, runs in data.items()}
    retention = {a: float(100*np.mean([r["retention"] for r in runs])) for a, runs in data.items()}
    scores = {a: endpoints(v).tolist() for a, v in x.items()}
    if any(c.startswith("sealed_") for c in void.get("base", [])):
        scores["base"] = None
    if any(c.startswith("retention_") for c in void.get("base", [])):
        retention["base"] = None
    results = {}
    for claim, pairs in CONTRASTS.items():
        results[claim] = []
        for a, b in pairs:
            gap = paired(x[a], x[b])
            loss = retention[b]-retention[a]
            passed = (gap["conjunction_pp"]["mean"] >= 8 and gap["dprime"]["mean"] >= .4
                      and min(r["seed_ci"][0] for r in gap.values()) > 0 and loss <= 5)
            invalid = invalid_contrast_tags(void, a, b)
            results[claim].append(dict(arms=[a,b], gap=gap, retention_loss_pp=loss,
                                       void_tags=invalid, descriptive_only=bool(invalid) or kappa < .80,
                                       passed=bool(passed and not invalid and kappa >= .80)))
    return dict(training=training, n_unique=len(sealed), kappa=kappa, instrument_pass=kappa >= .80, contrasts=results,
                retention_R_pct=retention, truncation=truncation, sha256=sums,
                void_cells=void, by_seed_judge=scores)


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
        # Keep every planned test in the Holm family. A void test cannot reject.
        pvals = [1. if row["descriptive_only"] else metric["p"]
                 for f in results.values() for row in f["contrasts"][claim] for metric in row["gap"].values()]
        for test, adj in zip(tests, common.holm(pvals), strict=True):
            test["holm_p"] = float(adj)
        for f in results.values():
            f[claim] = f["instrument_pass"] and all(r["passed"] for r in f["contrasts"][claim])
    summary = dict(families=results, judges=revisions, n_draws=N, seeds=SEEDS,
                   judge_order=list(JUDGES), endpoint_order=["conjunction_pct", "dprime"],
                   rubric=common.RUBRIC_V2, judge_sha256={j: common.sha256_file(cache_path(j)) for j in JUDGES},
                   unlock_B=any(results[m][h] for m in ("gemma","llama") for h in CONTRASTS))
    (OUT/stage/"gate.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main(sys.argv[1])
