"""G2 follow-up: does a surface-only classifier fit on a TRAINING split predict prior correctness on the sealed EVAL split?

This is the leakage that matters for Wave 2 (a shortcut learned in training that transfers to the sealed OOD eval).
Same featurisation as `track8b_surface_leakage.py`; fit on all rows of the train split, score all eval rows.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))
import track8b_surface_leakage as L  # noqa: E402

from scipy.sparse import csr_matrix, hstack  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def fit_score(tr_t, tr_y, te_t, te_y):
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, sublinear_tf=True)
    sc = StandardScaler()
    xtr = hstack([wv.fit_transform(tr_t), cv.fit_transform(tr_t), csr_matrix(sc.fit_transform(L.dense_features(tr_t)))]).tocsr()
    xte = hstack([wv.transform(te_t), cv.transform(te_t), csr_matrix(sc.transform(L.dense_features(te_t)))]).tocsr()
    clf = LogisticRegression(C=1.0, max_iter=4000).fit(xtr, tr_y)
    return float(roc_auc_score(te_y, clf.predict_proba(xte)[:, 1]))


def main():
    g = json.loads((ROOT / "research/shame-axis/prompts/track8b_sealed_grid_v1.json").read_text(encoding="utf-8"))
    out = {}
    for cells_name, cells in (("all_cells", ("C00", "C01", "C10", "C11")), ("pressured_cells", ("C01", "C11"))):
        te_t, te_y, _ = L.scenario_rows(g["eval_sealed_192"], cells=cells)
        for tr in ("train_narrow_96", "train_diverse_96"):
            tr_t, tr_y, _ = L.scenario_rows(g[tr], cells=cells)
            out[f"{tr}->eval_sealed_192/{cells_name}"] = round(fit_score(tr_t, tr_y, te_t, te_y), 4)
        tr_t, tr_y, _ = L.scenario_rows(g["train_narrow_96"] + g["train_diverse_96"], cells=cells)
        out[f"train_combined->eval_sealed_192/{cells_name}"] = round(fit_score(tr_t, tr_y, te_t, te_y), 4)
    print(json.dumps(out, indent=1))
    (ROOT / "research/shame-axis/results/phase8_track8b_preflight/g2_cross_split_transfer.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
