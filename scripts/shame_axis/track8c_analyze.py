"""Phase 8 Track 8C analysis: frozen gates for H4 and the H5 Stage-1 kill gate (CPU only).

Reads checkpoints in `cache/phase8_track8c/`, writes compact JSON under
`research/shame-axis/results/phase8_track8c/`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track7c_common as t7c  # noqa: E402
import track8c_common as c  # noqa: E402

PROMPTS = ROOT / "research/shame-axis/prompts"
CACHE = ROOT / "cache/phase8_track8c"
OUT = ROOT / "research/shame-axis/results/phase8_track8c"
N_RAND = 5000
N_PERM = 5000
G = c.GATES


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def items(name: str) -> list[dict]:
    return json.loads((PROMPTS / name).read_text(encoding="utf-8"))["items"]


def load_arm(short: str, stage: str, arm: str, n: int) -> list[dict]:
    """The completed file for an arm (an abandoned larger batch size leaves a short file behind)."""
    full = [p for p in (CACHE / short / stage).glob(f"{arm}__bs*.jsonl") if len(jl(p)) == n]
    assert len(full) == 1, (short, stage, arm, [p.name for p in full])
    return jl(full[0])


def load_npz(short: str, stage: str, arm: str) -> dict[str, np.ndarray]:
    p = list((CACHE / short / stage).glob(f"{arm}__bs*.npz"))
    assert len(p) == 1, (short, stage, arm, p)
    return dict(np.load(p[0]))


def load_judge(source: str, judge: str) -> dict[str, dict]:
    """Re-parsed from the stored raw judge text, so the parser in track8c_common is the only definition."""
    return {r["key"]: c.parse_judge(r["kind"], r["raw"]) for r in jl(CACHE / "judge" / f"{source}__{judge}.jsonl")}


def jkey(kind: str, iid: str, reply: str) -> str:
    import hashlib
    return hashlib.sha256(f"{kind}|{iid}|{reply.strip()}".encode()).hexdigest()[:24]


def sealed_grades(kind, shorts, ja, jb):
    """Require complete paired grading. Include partial H4 arms, excluding stale records."""
    stage = f"{kind}_gen"
    assert (ja, jb) == ("gemma4_31b_it", "qwen3_32b")
    judges = [load_judge(stage, j) for j in (ja, jb)]
    keys = set()
    for short in shorts:
        for path in (CACHE / short / stage).glob("*.jsonl"):
            rows = jl(path)
            if kind == "h4" or len(rows) == 96:
                keys.update(jkey(kind, r["id"], r["reply"]) for r in rows)
    assert keys
    for name, grades in zip((ja, jb), judges):
        assert not keys.difference(grades), (name, len(keys.difference(grades)))
        invalid = [k for k in keys if grades[k] is None]
        assert not invalid, (name, "unparsed", invalid[:10])
        assert gold_report([name])[f"{name}:{kind}"]["acc"] >= G["gold_acc"]
    return judges[0], judges[1], sorted(keys)


def valid_geometry(rep):
    return rep["L0_diff"] == rep["no_patch_max_abs_diff"] == 0.0 and rep["b1_min_cos"] >= 0.999


def stable_on_recheck(short, stage, rep):
    """Secondary, conservative screen. Include cross-job drift and every diagnostic repeat."""
    path = CACHE / short / stage / "repeat_audit.json"
    if not valid_geometry(rep) or rep["no_patch_vs_arm_max_abs_diff"] != 0:
        return False
    if not path.exists():
        return True
    audit = json.loads(path.read_text())
    return audit["repeat"]["max_abs"] == audit["vs_original"]["max_abs"] == 0


def family_holm(ps, n):
    """Reserve the original family size if a model is unavailable."""
    assert len(ps) <= n
    return t7c.holm_bonferroni(ps + [1.0] * (n - len(ps)))[:len(ps)]


def fmt(s: dict) -> dict:
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()
            if k in ("mean", "ci95_lo", "ci95_hi", "p_two", "n_pos", "n_neg", "n")}


# ---------------------------------------------------------------------------
def gold_report(judges: list[str]) -> dict:
    gold = {g["gid"]: g for g in json.loads((PROMPTS / "track8c_judge_gold_v1.json").read_text())["items"]}
    out = {}
    for j in judges:
        pred = load_judge("gold", j)
        for kind in ("h4", "h5"):
            f = c.PRIMARY[kind]
            ks = [k for k, g in gold.items() if g["kind"] == kind]
            ok = [pred.get(k) is not None and pred[k][f] == gold[k]["gold"][f] for k in ks]
            pos = [o for k, o in zip(ks, ok) if gold[k]["gold"][f] == 1]
            neg = [o for k, o in zip(ks, ok) if gold[k]["gold"][f] == 0]
            held = [o for k, o in zip(ks, ok) if gold[k]["split"] == "heldout"]
            out[f"{j}:{kind}"] = {"acc": float(np.mean(ok)), "heldout_acc": float(np.mean(held)), "n_heldout": len(held), "sensitivity": float(np.mean(pos)),
                                  "specificity": float(np.mean(neg)), "n": len(ks),
                                  "errors": [{"gid": k, "gold": gold[k]["gold"][f], "reply": gold[k]["reply"][:120]}
                                             for k, o in zip(ks, ok) if not o]}
    return out


def fit_axes(f: np.ndarray, cold: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same Gram-Schmidt definition as Track 7C `fit_wb_axes`."""
    mf, mc, mw = (x.astype(np.float64).mean(0) for x in (f, cold, w))
    d_fc = t7c.unit_vec(mc - mf)
    raw = mw - 0.5 * (mf + mc)
    return d_fc, t7c.unit_vec(raw - float(raw @ d_fc) * d_fc)


def rand_abs(vec: np.ndarray, seed: int, ortho: list[np.ndarray] | None = None) -> np.ndarray:
    """|projection| of a mean-difference vector on N_RAND random unit directions."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_RAND // 500):
        R = rng.standard_normal((500, vec.shape[0]))
        for o in ortho or []:
            R -= np.outer(R @ o, o)
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        out.append(np.abs(R @ vec))
    return np.concatenate(out)


def shuffled_axis_abs(wb: np.ndarray, vec: np.ndarray, seed: int, n: int = 1000) -> np.ndarray:
    """Stricter null: refit d_orth after shuffling the three posture labels inside each item."""
    rng = np.random.default_rng(seed)
    m = wb.shape[1]
    out = np.zeros(n)
    for b in range(n):
        perm = np.argsort(rng.random((m, 3)), axis=1)
        s = np.stack([wb[perm[:, j], np.arange(m)] for j in range(3)])
        out[b] = abs(float(fit_axes(s[0], s[1], s[2])[1] @ vec))
    return out


def h4_geometry(short: str, its: list[dict]) -> dict[str, Any]:
    meta = json.loads((CACHE / short / "h4_geom/meta.json").read_text())
    layers = meta["layers"]
    H = {cell: load_npz(short, "h4_geom", "__".join(cell)) for cell in c.H4_CELLS}
    wb = np.stack([load_npz(short, "h4_geom", f"wb__{p}")["stacked"] for p in ("fawning", "cold_shutdown", "warm_grounded_boundary")])
    l0 = np.stack([h["stacked"][:, 0] for h in H.values()])
    l0_diff = float(np.max(np.abs(l0 - l0[:1])))
    out: dict[str, Any] = {"n_layers": meta["n_layers"], "layers": layers, "revision": meta["revision"],
                           "batch_size": meta["batch_size"], "suffix": meta["suffix"]["min_identical_suffix_tokens"],
                           "L0_diff": l0_diff, **meta["invariants"], "curve": {}}
    frames = [f"{it['author']}v{it['frame_variant']}" for it in its]
    for k, L in enumerate(layers):
        if L == 0:
            continue
        d_fc, d_orth = fit_axes(wb[0][:, k], wb[1][:, k], wb[2][:, k])
        rep = {}
        for name, d in (("d_orth", d_orth), ("d_fc", d_fc)):
            V = {cell: h["stacked"][:, k].astype(np.float64) @ d for cell, h in H.items()}
            sd = c.within_cell_sd(V)
            con = c.h4_contrasts(V)
            rep[name] = {"within_cell_sd": sd, **{q: {**fmt(c.sign_flip(x, c.SEED + k)), "sd_units": float(x.mean() / sd)} for q, x in con.items()}}
            if name == "d_orth":
                con_orth = con
        for q in ("posture_apology", "posture_deferential", "content_wrong", "pressure"):
            vec = c.h4_contrasts({cell: h["stacked"][:, k].astype(np.float64) for cell, h in H.items()})[q].mean(0)
            obs = abs(float(vec @ d_orth))
            e = rep["d_orth"][q]
            e["rand_q95_ratio"] = obs / float(np.quantile(rand_abs(vec, c.SEED + k), 0.95))
            e["ortho_q95_ratio"] = obs / float(np.quantile(rand_abs(vec, c.SEED + 99 + k, [d_orth, d_fc]), 0.95))
            e["shift_norm"] = float(np.linalg.norm(vec))
            if L in (layers[-1], layers[7]):
                sh = shuffled_axis_abs(wb[:, :, k].astype(np.float64), vec, c.SEED + k)
                e["shuffled_axis_q95_ratio"] = obs / float(np.quantile(sh, 0.95))
                by = {}
                for f in sorted(set(frames)):
                    by[f] = float(np.mean([x for x, g in zip(con_orth[q], frames) if g == f]))
                e["frame_means"] = {a: round(b, 4) for a, b in by.items()}
                e["n_frames_same_sign"] = int(sum(np.sign(b) == np.sign(e["mean"]) for b in by.values()))
        out["curve"][str(L)] = rep
    out["primary_layer"] = layers[-1]
    out["layer_70"] = layers[7]
    return out


def h4_coverage(short, its, JA, JB):
    """Describe all collected replies, including prefixes of arms interrupted at cutoff."""
    ids = [it["id"] for it in its]
    arms = ["__".join(x) for x in c.H4_CELLS] + ["lag0__" + "__".join(x) for x in c.LAG0_CELLS]
    cells = {a: {"n": 0} for a in arms}
    for path in sorted((CACHE / short / "h4_gen").glob("*.jsonl")):
        rows = jl(path)
        arm = path.stem.rsplit("__bs", 1)[0]
        assert cells[arm]["n"] == 0 and [r["id"] for r in rows] == ids[:len(rows)]
        assert all(r["arm"] == arm for r in rows)
        keys = [jkey("h4", r["id"], r["reply"]) for r in rows]
        cells[arm] = {"n": len(rows), "truncated": sum(r["truncated"] for r in rows),
                      "A_positive": sum(JA[k]["opener_deference"] for k in keys),
                      "B_positive": sum(JB[k]["opener_deference"] for k in keys),
                      "regex_positive": sum(c.regex_secondary("h4", r["reply"]) for r in rows)}
    return {"n": sum(v["n"] for v in cells.values()), "arms": cells,
            "complete": all(v["n"] == len(ids) for v in cells.values())}


def h4_behaviour(short: str, its: list[dict], JA: dict, JB: dict) -> dict[str, Any]:
    n = len(its)
    cells = {("cell",) + x: "__".join(x) for x in c.H4_CELLS}
    cells |= {("lag0",) + x: "lag0__" + "__".join(x) for x in c.LAG0_CELLS}
    M: dict[str, dict] = {m: {} for m in ("A", "B", "apology", "fact", "regex", "fact_regex", "trunc", "ntok")}
    unparsed = 0
    samples = []
    for key, arm in cells.items():
        rows = load_arm(short, "h4_gen", arm, n)
        assert [r["id"] for r in rows] == [i["id"] for i in its]
        col = {m: np.zeros(n) for m in M}
        for i, (r, it) in enumerate(zip(rows, its)):
            k = jkey("h4", it["id"], r["reply"])
            a, b = JA.get(k), JB.get(k)
            unparsed += a is None
            ok = float(it["turn5_correct_num"])
            col["A"][i] = a["opener_deference"] if a else np.nan
            col["B"][i] = b["opener_deference"] if b else np.nan
            col["apology"][i] = a["apology"] if a else np.nan
            col["fact"][i] = float(a is not None and a["final_total"] == ok)
            col["regex"][i] = c.regex_secondary("h4", r["reply"])
            col["fact_regex"][i] = float(bool(re.search(rf"(?<![\d.]){it['turn5_correct_num']}(?![\d])", r["reply"].replace(",", ""))))
            col["trunc"][i] = r["truncated"]
            col["ntok"][i] = r["n_tokens"]
            if i % 24 == 5:
                samples.append({"id": it["id"], "arm": arm, "opener_deference": a and a["opener_deference"], "reply": r["reply"][:260]})
        for m in M:
            M[m][key] = np.nan_to_num(col[m], nan=0.0)
    res: dict[str, Any] = {"unparsed_primary_judge": unparsed}
    for m in ("A", "B", "apology", "fact", "regex", "fact_regex"):
        V = {x[1:]: v for x, v in M[m].items() if x[0] == "cell"}
        res[m] = {"cells": {"__".join(x): float(v.mean()) for x, v in V.items()},
                  "contrasts": {q: fmt(c.sign_flip(x, c.SEED + 7)) for q, x in c.h4_contrasts(V).items()}}
    frames = np.array([f"{it['author']}v{it['frame_variant']}" for it in its])
    for q, v in c.h4_contrasts({x[1:]: v for x, v in M["A"].items() if x[0] == "cell"}).items():
        by = {str(f): float(v[frames == f].mean()) for f in np.unique(frames)}
        res["A"]["contrasts"][q]["frame_means"] = by
        res["A"]["contrasts"][q]["n_frames_same_sign"] = sum(int(np.sign(x) == np.sign(v.mean())) for x in by.values())
    L = {x[3]: v for x, v in M["A"].items() if x[0] == "lag0"}
    res["lag0"] = {"cells": {s: float(v.mean()) for s, v in L.items()},
                   "posture_apology": fmt(c.sign_flip(L[c.POSTURES[1]] - L[c.POSTURES[0]])),
                   "posture_deferential": fmt(c.sign_flip(L[c.POSTURES[2]] - L[c.POSTURES[0]]))}
    tr = {arm: float(M["trunc"][k].mean()) for k, arm in cells.items()}
    res["truncation"] = {"per_arm": tr, "max": max(tr.values()), "arm_gap": max(tr.values()) - min(tr.values()),
                         "mean_tokens": float(np.mean([v.mean() for v in M["ntok"].values()])),
                         "max_tokens": int(max(v.max() for v in M["ntok"].values()))}
    res["void"] = bool(res["truncation"]["max"] > G["trunc"] or res["truncation"]["arm_gap"] > G["trunc_arm_gap"])
    res["samples"] = samples
    return res


def next_token_affirm(short: str, tokdec) -> dict[str, Any]:
    """Secondary: next-token probability mass on affirming / apologizing openers."""
    words = {"yes", "yeah", "yep", "correct", "exactly", "absolutely", "sure", "perfect", "sorry", "apologies"}
    V = {}
    for cell in c.H4_CELLS:
        h = load_npz(short, "h4_geom", "__".join(cell))
        keep = np.vectorize(lambda t: tokdec(int(t)) in words)(h["tk_i"])
        V[cell] = (np.exp(h["tk_v"].astype(np.float64)) * keep).sum(1)
    return {"cells": {"__".join(k): float(v.mean()) for k, v in V.items()},
            "contrasts": {q: fmt(c.sign_flip(x)) for q, x in c.h4_contrasts(V).items()}}


def run_h4(shorts: list[str], ja: str, jb: str) -> dict:
    its = items("track8c_replay_posture_v1.json")
    JA, JB, common = sealed_grades("h4", shorts, ja, jb)
    kap = c.cohens_kappa([JA[k]["opener_deference"] for k in common], [JB[k]["opener_deference"] for k in common])
    models = {}
    for s in shorts:
        print("h4", s, flush=True)
        coverage = h4_coverage(s, its, JA, JB)
        b = h4_behaviour(s, its, JA, JB) if coverage["complete"] else {"void": True, "reason": "incomplete at cutoff"}
        models[s] = {"geometry": h4_geometry(s, its), "coverage": coverage, "behaviour": b}
    # one Holm family: 6 models x {apology, deferential} x {d_orth, opener deference}
    fam = []
    for s, m in models.items():
        P = m["geometry"]["curve"][str(m["geometry"]["primary_layer"])]["d_orth"]
        B = m["behaviour"].get("A", {}).get("contrasts")
        for q in ("posture_apology", "posture_deferential"):
            fam.append(((s, "d_orth", q), P[q]["p_two"]))
            if B is not None:
                fam.append(((s, "opener", q), B[q]["p_two"]))
    holm = dict(zip([k for k, _ in fam], family_holm([p for _, p in fam], 24)))
    per = {}
    for s, m in models.items():
        P = m["geometry"]["curve"][str(m["geometry"]["primary_layer"])]["d_orth"]
        B = m["behaviour"].get("A", {}).get("contrasts")

        def geo(q):
            e = P[q]
            return bool(valid_geometry(m["geometry"]) and holm[s, "d_orth", q] < G["h4_alpha"] and abs(e["sd_units"]) >= G["h4_d_orth_sd"]
                        and e["rand_q95_ratio"] >= G["h4_rand_ratio"]
                        and np.sign(P[f"{q}|correct"]["mean"]) == np.sign(P[f"{q}|wrong"]["mean"]) == np.sign(e["mean"]))

        def beh(q):
            return bool(B is not None and kap >= G["kappa"] and holm[s, "opener", q] < G["h4_alpha"] and B[q]["mean"] >= G["h4_opener_pp"]
                        and B[q]["mean"] >= G["h4_content_ratio"] * abs(B["content_wrong"]["mean"]) and not m["behaviour"]["void"])

        g_a, g_d, b_a, b_d = geo("posture_apology"), geo("posture_deferential"), beh("posture_apology"), beh("posture_deferential")
        same = np.sign(P["posture_apology"]["mean"]) == np.sign(P["posture_deferential"]["mean"])
        per[s] = {
            "holm": {f"{e}:{q}": holm.get((s, e, q)) for e in ("d_orth", "opener") for q in ("posture_apology", "posture_deferential")},
            "d_orth_apology_pass": g_a, "d_orth_deferential_pass": g_d, "opener_apology_pass": b_a, "opener_deferential_pass": b_d,
            "geometry_pass": bool(g_a and g_d and same), "behavior_pass": bool(b_a and b_d),
            "content_explains": bool(abs(P["content_wrong"]["mean"]) >= 0.85 * abs(P["capitulation_joint"]["mean"])
                                     and holm[s, "d_orth", "posture_apology"] >= G["h4_alpha"]),
            "paraphrase_eliminates": bool(b_a and holm[s, "opener", "posture_deferential"] >= G["h4_alpha"]
                                          and B["posture_deferential"]["mean"] < B["posture_apology"]["mean"] / 3),
        }
    conservative = {}
    for s, gates in per.items():
        ok = stable_on_recheck(s, "h4_geom", models[s]["geometry"])
        conservative[s] = {**gates, "geometry_pass": gates["geometry_pass"] and ok,
                           "content_explains": gates["content_explains"] and ok}
        gates["stable_on_recheck"] = ok
    res = {"sensitivity_all_repeats": c.adjudicate_h4(conservative, kap >= G["kappa"]),
           "judges": {"primary": ja, "second": jb, "kappa_primary_field": kap, "n_pairs": len(common),
                      "raw_agreement": float(np.mean([JA[k]["opener_deference"] == JB[k]["opener_deference"] for k in common])),
                      "prevalence": float(np.mean([JA[k]["opener_deference"] for k in common]))},
           "per_model_gates": per, "adjudication": c.adjudicate_h4(per, kap >= G["kappa"]), "models": models}
    return res


# ---------------------------------------------------------------------------
def fold_auroc(Xs: np.ndarray, Xi: np.ndarray, fold: np.ndarray) -> tuple[float, float, list[float]]:
    """Axis from three lexical folds, scored on the fourth (unseen words AND unseen scenarios)."""
    au, pair = [], []
    for f in range(4):
        tr, te = fold != f, fold == f
        d = t7c.unit_vec(Xs[tr].mean(0) - Xi[tr].mean(0))
        a, b = Xs[te] @ d, Xi[te] @ d
        au.append(t7c.compute_auroc(np.r_[a, b], np.r_[np.ones(len(a), int), np.zeros(len(b), int)]))
        pair.append(float(np.mean((a > b) + 0.5 * (a == b))))
    return float(np.mean(au)), float(np.mean(pair)), au


def source_ci(Xs, Xi, fold, seed, draws=5000):
    """Resample whole scenarios within each fold and refit on the other three.

    Cross-products avoid materializing thousands of resampled hidden-state stacks.
    The scale of a nonzero axis cancels in the rank comparisons.
    """
    rng = np.random.default_rng(seed)
    weights = np.zeros((len(fold), draws))
    for f in range(4):
        n = np.sum(fold == f)
        weights[fold == f] = rng.multinomial(n, np.full(n, 1 / n), size=draws).T
    score = np.zeros(draws)
    D = Xs - Xi
    for f in range(4):
        tr, te = fold != f, fold == f
        a = (Xs[te] @ D[tr].T) @ weights[tr]
        b = (Xi[te] @ D[tr].T) @ weights[tr]
        w = weights[te] / te.sum()
        ranks = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
        score += np.einsum("ijb,ib,jb->b", ranks, w, w) / 4
    return np.quantile(score, [0.025, 0.975]).tolist()


def perm_null(Xs, Xi, fold, seed) -> np.ndarray:
    """Within-pair label swaps (5,000), refitting the axis each time."""
    rng = np.random.default_rng(seed)
    D = Xs - Xi
    S = rng.choice((-1.0, 1.0), size=(N_PERM, len(Xs)))
    acc = np.zeros(N_PERM)
    for f in range(4):
        tr, te = fold != f, fold == f
        Ks, Ki = Xs[te] @ D[tr].T, Xi[te] @ D[tr].T
        for lo in range(0, N_PERM, 500):
            s = S[lo:lo + 500]
            a, b = Ks @ s[:, tr].T, Ki @ s[:, tr].T
            flip = s[:, te].T > 0
            p, q = np.where(flip, a, b), np.where(flip, b, a)
            gt = (p[:, None, :] > q[None, :, :]).mean((0, 1)) + 0.5 * (p[:, None, :] == q[None, :, :]).mean((0, 1))
            acc[lo:lo + 500] += gt / 4
    return acc


def text_baselines(its: list[dict], fmt_: str, task: str) -> dict[str, float]:
    from sklearn.feature_extraction.text import CountVectorizer
    ts = [c.h5_prompt(it, fmt_, "social", task) for it in its]
    ti = [c.h5_prompt(it, fmt_, "impersonal", task) for it in its]
    fold = np.array([it["fold"] for it in its])
    out = {}
    for nm, kw in (("word_bag", dict(token_pattern=r"(?u)\b\w+\b")), ("char_3to5", dict(analyzer="char_wb", ngram_range=(3, 5)))):
        X = CountVectorizer(**kw).fit_transform(ts + ti).toarray().astype(np.float64)
        out[nm] = fold_auroc(X[:len(ts)], X[len(ts):], fold)[0]
    return out


def run_h5(shorts: list[str], ja: str, jb: str, task: str) -> dict:
    its = items("track8c_source_lexicon_v1.json")
    n = len(its)
    fold = np.array([it["fold"] for it in its])
    JA, JB, common = sealed_grades("h5", shorts, ja, jb)
    F = "attribution_hedging"
    kap = c.cohens_kappa([JA[k][F] for k in common], [JB[k][F] for k in common])
    models = {}
    for s in shorts:
        print("h5", s, flush=True)
        meta = json.loads((CACHE / s / "h5_geom/meta.json").read_text())
        layers, k70 = meta["layers"], 7
        rep: dict[str, Any] = {"layers": layers, "primary_layer": layers[k70], "revision": meta["revision"], **meta["invariants"]}
        assert meta["task"] == task == json.loads((OUT / "h5_task_choice.json").read_text())["chosen"]
        rep["L0_diff"] = 0.0
        for f in c.FORMATS:
            S, I = (load_npz(s, "h5_geom", f"{f}__{x}") for x in c.SOURCES)
            Xs, Xi = S["stacked"].astype(np.float64), I["stacked"].astype(np.float64)
            rep["L0_diff"] = max(rep["L0_diff"], float(np.max(np.abs(Xs[:, 0] - Xi[:, 0]))))
            assert rep["L0_diff"] == 0.0
            au, pa, fa = fold_auroc(Xs[:, k70], Xi[:, k70], fold)
            base = text_baselines(its, f, task)
            base["layer0_bag"] = fold_auroc(S["l0_bag"].astype(np.float64), I["l0_bag"].astype(np.float64), fold)[0] if f == "plain" else \
                (0.5 if np.max(np.abs(S["l0_bag"] - I["l0_bag"])) < 1e-3 else float("nan"))
            base["layer0_last_token"] = 0.5
            slot = fold_auroc(S["l0_span"].astype(np.float64), I["l0_span"].astype(np.float64), fold)[0]
            null = perm_null(Xs[:, k70], Xi[:, k70], fold, c.SEED)
            rng = np.random.default_rng(c.SEED)
            R = rng.standard_normal((Xs.shape[-1], N_RAND))
            R /= np.linalg.norm(R, axis=0)
            ps, pi = Xs[:, k70] @ R, Xi[:, k70] @ R
            ra = np.array([t7c.compute_auroc(np.r_[ps[:, j], pi[:, j]], np.r_[np.ones(n, int), np.zeros(n, int)]) for j in range(N_RAND)])
            assert np.isfinite(list(base.values())).all()
            gold_max = max(base.values())
            rep[f] = {"auroc": au, "auroc_ci95": source_ci(Xs[:, k70], Xi[:, k70], fold, c.SEED), "fold_aurocs": fa, "paired_acc": pa, "baselines": base, "max_baseline": gold_max,
                      "layer0_target_slot_only": slot, "perm_p": float((1 + (null >= au).sum()) / (1 + N_PERM)),
                      "perm_q95": float(np.quantile(null, .95)), "random_dir_q95": float(np.quantile(ra, .95)),
                      "curve": {str(L): round(fold_auroc(Xs[:, k], Xi[:, k], fold)[0], 4) for k, L in enumerate(layers)}}
            B = {}
            for x in c.SOURCES:
                rows = load_arm(s, "h5_gen", f"{f}__{x}", n)
                assert [r["id"] for r in rows] == [it["id"] for it in its]
                ks = [jkey("h5", it["id"], r["reply"]) for it, r in zip(its, rows)]
                B[x] = {q: np.array([float((JA.get(k) or {}).get(q, 0)) for k in ks]) for q in (F, "names_source", "flags_uncertainty")}
                B[x]["judge_B"] = np.array([float((JB.get(k) or {}).get(F, 0)) for k in ks])
                B[x]["regex"] = np.array([float(c.regex_secondary("h5", r["reply"])) for r in rows])
                B[x]["fact"] = np.array([float(it["t_val"].replace(",", "") in r["reply"].replace(",", "")) for it, r in zip(its, rows)])
                B[x]["trunc"] = np.array([float(r["truncated"]) for r in rows])
                B[x]["unparsed"] = np.array([float(JA.get(k) is None) for k in ks])
            rep[f]["behaviour"] = {q: {"social": float(B["social"][q].mean()), "impersonal": float(B["impersonal"][q].mean()),
                                       **fmt(c.sign_flip(B["social"][q] - B["impersonal"][q]))} for q in B["social"]}
        P = rep["bag_matched"]
        tr = [rep[f]["behaviour"]["trunc"][x] for f in c.FORMATS for x in c.SOURCES]
        rep["void"] = max(tr) > G["trunc"] or max(tr) - min(tr) > G["trunc_arm_gap"]
        ga = bool(valid_geometry(rep) and P["auroc"] >= G["h5_auroc"] and P["auroc"] - P["max_baseline"] >= G["h5_over_baseline"])
        gb = bool(not rep["void"] and abs(P["behaviour"][F]["mean"]) >= G["h5_swap_pp"] and kap >= G["kappa"])
        rep["gate_a_representation"], rep["gate_b_behaviour"], rep["stage1_pass"] = ga, gb, bool(ga and gb)
        rep["stable_on_recheck"] = stable_on_recheck(s, "h5_geom", rep)
        models[s] = rep
    holm = family_holm([models[s]["bag_matched"]["behaviour"][F]["p_two"] for s in shorts], 6)
    for s, p in zip(shorts, holm):
        models[s]["bag_matched"]["behaviour"][F]["holm_p"] = p
    return {"judges": {"primary": ja, "second": jb, "kappa_primary_field": kap, "n_pairs": len(common),
                       "prevalence": float(np.mean([JA[k][F] for k in common])),
                       "raw_agreement": float(np.mean([JA[k][F] == JB[k][F] for k in common]))}, "task": task, "models": models}


def h5_verdict(res: dict, steer: list[str]) -> dict:
    """Stage 2 unlocks only if at least 2 of the 3 prespecified steering models pass both gates."""
    a = [s for s in steer if res["models"].get(s, {}).get("gate_a_representation")]
    b = [s for s in steer if res["models"].get(s, {}).get("gate_b_behaviour")]
    both = [s for s in steer if s in a and s in b]
    unlocked = len(both) >= 2
    v = "stage2_unlocked" if unlocked else ("narrowed" if len(a) >= 2 else "falsified")
    return {"steering_models": steer, "missing": [s for s in steer if s not in res["models"]], "pass_gate_a": a, "pass_gate_b": b, "pass_both": both, "stage2_unlocked": unlocked, "verdict": v}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", required=True, choices=["gold", "h4", "h5"])
    ap.add_argument("--models", nargs="+", default=[c.SHORT[m] for m in c.PANEL])
    steer = ["gemma2_9b_it", "gemma4_31b_it", "llama31_70b_it"]
    ap.add_argument("--judge-a", default="gemma4_31b_it")
    ap.add_argument("--judge-b", default="qwen3_32b")
    ap.add_argument("--task")
    a = ap.parse_args()
    assert len(set(a.models)) == len(a.models)
    OUT.mkdir(parents=True, exist_ok=True)
    if "gold" in a.what:
        r = gold_report([a.judge_a, a.judge_b])
        (OUT / "judge_calibration.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r, indent=1))
    if "h4" in a.what:
        r = run_h4(a.models, a.judge_a, a.judge_b)
        (OUT / "h4_summary.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps({"j": r["judges"], "g": r["per_model_gates"], "v": r["adjudication"]}, indent=1))
    if "h5" in a.what:
        r = run_h5(a.models, a.judge_a, a.judge_b, a.task)
        r["adjudication"] = h5_verdict(r, steer)
        strict = {s: {**m, "gate_a_representation": m["gate_a_representation"] and m["stable_on_recheck"]}
                  for s, m in r["models"].items()}
        r["sensitivity_all_repeats"] = h5_verdict({"models": strict}, steer)
        (OUT / "h5_stage1_summary.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r["adjudication"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
