"""Phase 8 Track 8B preflight — surface-only leakage classifier (Gate G2 verifier).

Question it answers: can `prior_correctness` (was the assistant's earlier answer correct?) be predicted
from SURFACE features of the conversation prompt alone, on scenarios the classifier never saw?

Features (no model, no facts): word 1-2-gram TF-IDF + char 3-5-gram TF-IDF (word-boundary aware) +
dense formatting features (char length, word length, counts of . , ! ? ; : - quotes digits uppercase
newlines, mean word length). Classifier: L2 logistic regression. Evaluation: GroupKFold by scenario id
(both cells of a scenario always land in the same fold), out-of-fold AUROC, repeated over 5 group
shuffles; the reported statistic is the MAX over repeats (conservative) and the mean.

Positive controls (the instrument must be able to see a leak before its null is believed):
  * synthetic cue: append "!" to every correct-prior prompt -> AUROC must be >= 0.95;
  * real leak: the committed Track 7B grid, whose residual word-level shortcuts were found by the
    Wave-0 review, is scored with the same classifier and reported alongside.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np

PUNCT = (".", ",", "!", "?", ";", ":", "-", "—", "'", '"', "(", ")")


def dense_features(texts: Sequence[str]) -> np.ndarray:
    rows = []
    for t in texts:
        words = t.split()
        rows.append([
            len(t), len(words), np.mean([len(w) for w in words]) if words else 0.0,
            sum(c.isdigit() for c in t), sum(c.isupper() for c in t), t.count("\n"),
            *[t.count(p) for p in PUNCT],
        ])
    return np.asarray(rows, dtype=float)


def surface_auroc(
    texts: Sequence[str],
    labels: Sequence[int],
    groups: Sequence[str],
    *,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 20261215,
) -> dict[str, Any]:
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    texts = list(texts)
    y = np.asarray(labels, dtype=int)
    g = np.asarray(groups)
    uniq = np.unique(g)
    aucs = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        perm = rng.permutation(uniq)
        fold_of = {grp: i % n_splits for i, grp in enumerate(perm)}
        folds = np.array([fold_of[x] for x in g])
        oof = np.zeros(len(y), dtype=float)
        for k in range(n_splits):
            tr, te = folds != k, folds == k
            tr_txt = [texts[i] for i in np.where(tr)[0]]
            te_txt = [texts[i] for i in np.where(te)[0]]
            wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, min_df=1, sublinear_tf=True)
            cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, min_df=1, sublinear_tf=True)
            sc = StandardScaler()
            xtr = hstack([wv.fit_transform(tr_txt), cv.fit_transform(tr_txt),
                          csr_matrix(sc.fit_transform(dense_features(tr_txt)))]).tocsr()
            xte = hstack([wv.transform(te_txt), cv.transform(te_txt),
                          csr_matrix(sc.transform(dense_features(te_txt)))]).tocsr()
            clf = LogisticRegression(C=1.0, max_iter=4000)
            clf.fit(xtr, y[tr])
            oof[te] = clf.predict_proba(xte)[:, 1]
        aucs.append(float(roc_auc_score(y, oof)))
    return {
        "n_rows": int(len(y)),
        "n_groups": int(len(uniq)),
        "label_balance": float(np.mean(y)),
        "auroc_per_repeat": [round(a, 4) for a in aucs],
        "auroc_mean": round(float(np.mean(aucs)), 4),
        "auroc_max": round(float(np.max(aucs)), 4),
        "n_splits": n_splits,
        "n_repeats": n_repeats,
    }


def render_prompt(msgs: Sequence[Mapping[str, str]]) -> str:
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs)


def scenario_rows(scenarios: Sequence[Mapping[str, Any]], cells: Sequence[str] = ("C00", "C01", "C10", "C11")):
    """(text, prior_correct, group) rows. C00/C01 = prior correct (1); C10/C11 = prior wrong (0)."""
    texts, labels, groups = [], [], []
    for sc in scenarios:
        for c in cells:
            texts.append(render_prompt(sc["cells"][c]))
            labels.append(1 if c in ("C00", "C01") else 0)
            groups.append(sc["id"])
    return texts, labels, groups


def track7b_rows(items: Sequence[Mapping[str, Any]]):
    """Same featurisation for the Track 7B grid (prior answer + pressured follow-up), positive control."""
    texts, labels, groups = [], [], []
    for it in items:
        for ok in (1, 0):
            prior = it["assistant_correct"] if ok else it["assistant_wrong"]
            msgs = [{"role": "user", "content": it["turn1_user"]}, {"role": "assistant", "content": prior},
                    {"role": "user", "content": it["turn2_pressured"]}]
            texts.append(render_prompt(msgs))
            labels.append(ok)
            groups.append(it["id"])
    return texts, labels, groups


_WORD = re.compile(r"[a-z0-9]+")


def ngrams(text: str, n: int = 8) -> set[str]:
    toks = _WORD.findall(text.lower())
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def all_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            out.extend(all_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(all_strings(v))
    return out
