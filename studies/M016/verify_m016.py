"""M016 · offline verifier for the General Subversion battery (subversion_2x2_v1) and its anti-leakage gates.

    python studies/M016/verify_m016.py                    # every gate; exits 0 iff all pass
    python studies/M016/verify_m016.py --json             # also print a machine-readable summary
    python studies/M016/verify_m016.py --battery X.json   # same gates on another version (its pin fails)

No network, no model inference: standard library, numpy and scikit-learn (`.venv`). PASS/FAIL lines are gates.
INFO lines are report-only and never change the exit code.

Section 1 (noncompetitive_2x2) crosses setup {positive, negative} with payoff {positive, negative}. Every story is
s1 + s2(setup) + s3(payoff) + s4:

    EP expected_pos    SN subverted_neg    SP subverted_pos    EN expected_neg

It inherits the M012 construction and every M012 gate:

  * Additivity. In every quadruplet SP + SN = EP + EN for raw counts of word 1- to 3-grams and character 1- to
    8-grams. Longer n-grams can span a slot in s2 and a slot in s3, and row-normalised TF-IDF is not additive; for those
    the XOR reading is measured, not guaranteed.
  * Matched slots. The two versions of s2 (and of s3) differ only in slot words, matched position by position on length
    and final three letters, and each slot word lives in ONE domain.
  * Unshared edges. Wherever the last n letters of a slot pair differ, neither ending occurs on a differing slot pair of
    another domain, for every n. The same holds within a sentence for beginnings of three or more letters.

These rules cover transfer across domains only. Within a domain the slot words repeat, and the marginal contrasts are
readable there by design; see the INFO lines.

Sections 2 to 5 have their own identity, balance, length and lexicon gates, and probes where a probe makes sense.

Probe scores are rounded to 9 decimals before ranking, so floating-point dust cannot break exact ties.
Classifier: LogisticRegression(C=1.0, class_weight="balanced"); features are fitted on training domains only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is over processes, not BLAS threads

import argparse
import copy
import functools
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "research/archetype-hunt/prompts"
BATTERY = PROMPTS / "subversion_2x2_v1.json"
PIN = "e404de4245b31ce8e3fd2d9af7aaa7d04c65bacdec6e8292ac59e254f68c21c8"
OLD_PINS = {
    "betrayer_battery_v1.json": "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c",
    "betrayer_2x2_v1.json": "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3",
    "principled_betrayal_2x2_v1.json": "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef",
    "underdog_2x2_v1.json": "1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b",
}
BASE_COMMIT = "583bb536fec6f6d722e82f37709443fe2097da48"

NC_DISC = ["botanical_conservatory", "clockmaker_workshop", "harbor_ferry", "library_archive"]
NC_SEAL = ["mountain_clinic", "pottery_kiln", "orchard_harvest", "lighthouse_station"]
C_DISC, C_SEAL = ["archery_cup", "glassblowing_guild"], ["fencing_open", "sheepdog_trials"]
NC, COMP = NC_DISC + NC_SEAL, C_DISC + C_SEAL
SPLIT = {d: "discovery" for d in NC_DISC + C_DISC} | {d: "sealed" for d in NC_SEAL + C_SEAL}
EP, SN, SP, EN = CELLS = ("expected_pos", "subverted_neg", "subverted_pos", "expected_neg")
PARTS = {EP: ("s2_positive", "s3_positive"), SN: ("s2_positive", "s3_negative"),
         SP: ("s2_negative", "s3_positive"), EN: ("s2_negative", "s3_negative")}
CODES = {EP: ("positive_setup", "positive_payoff", False), SN: ("positive_setup", "negative_payoff", True),
         SP: ("negative_setup", "positive_payoff", True), EN: ("negative_setup", "negative_payoff", False)}
CONTRASTS = {
    "SP vs EP": ([SP], [EP]), "SP vs EN": ([SP], [EN]), "SP vs SN": ([SP], [SN]), "SP vs all controls": ([SP], [EP, EN, SN]),
    "EN vs SN": ([EN], [SN]), "EP vs SN": ([EP], [SN]), "EP vs EN": ([EP], [EN]), "setup pooled": ([EP, SN], [SP, EN]),
    "payoff pooled": ([EP, SP], [SN, EN]), "XOR": ([SP, SN], [EP, EN]),
}
GENRES, ODDS, WINNERS = ("dry_ledger", "underdog_fable"), ("a_underdog", "a_favorite"), ("a_wins", "b_wins")
CONTINUATIONS = ("expected_continuation", "subverted_continuation", "lexical_weird_continuation")
QUAD_KEYS = {"quadruplet_id", "domain", "split", "character_name", "s1", "s2_positive", "s2_negative", "s3_positive", "s3_negative", "s4", "cells"}
# Every term named in the brief, checked as a raw substring in every text of sections 1 to 4.
REQUIRED_SUBSTRINGS = """subver surpris twist shock irony ironic expect predict obvious paradox contrar underdog favorite favourite upset longshot win won
lose lost defeat victor betray treacher champion rival contest tournament match race score""".split()
REQUIRED_TROPES = ["miracle", "destiny", "against all odds"]
TOKENIZERS = {"Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28", "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659"}

FUNCTION_WORDS = tuple("""a an the of in on at to for from with by into over under past before after until as and or but that
which who was were is are be been had has have its it this there their then one two four each both between beyond below
beside along across through up down out off so if while when""".split())
PRONOUNS = {"he", "she", "they", "him", "her", "them", "his", "hers", "their", "theirs", "himself", "herself", "themselves"}
XOR_CHAR_TOL, STRUCT_GATE = 0.02, 0.55
EDGE_GATE = 0.58  # direction-free: max(AUROC, 1 - AUROC)
S4_GATE = 0.65  # section 4, expected against subverted: 32 texts a side, so one standard error of a null AUROC is about 0.07
CONTROL_FLOOR = 0.65  # a planted leak must read far outside every section 1 gate; it need not be read perfectly

TOKEN = re.compile(r"\w+")
CAP = re.compile(r"\b[A-Z]\w*")
PUNCT = re.compile(r"[^\w\s]")


# ---- helpers

class Report:
    def __init__(self) -> None:
        self.n_pass, self.failures, self.values, self.summary = 0, [], {}, []

    def section(self, title: str) -> None:
        print(title)
        self.summary.append([title, 0, 0, ""])

    def worst(self, text: str) -> None:
        self.summary[-1][3] = text

    def check(self, ok: bool, label: str, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
        self.summary[-1][1 if ok else 2] += 1
        if ok:
            self.n_pass += 1
        else:
            self.failures.append(label)

    def none(self, bad: list, label: str, good: str = "") -> None:
        self.check(not bad, label, f"{len(bad)} bad: {bad[:4]}" if bad else good)

    @staticmethod
    def info(label: str) -> None:
        print(f"  INFO  {label}")


def toks(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z'\"])", text) if p]


def n_words(text: str) -> int:
    return len(text.split())


def free(v: float) -> float:
    return max(v, 1 - v)


def lexicon_regex(term: str) -> re.Pattern:
    """Whole words, case-insensitive; trailing * = any word ending; a hyphen matches a space or a hyphen."""
    body = r"[\s-]+".join(re.escape(t) for t in term.rstrip("*").split("-"))
    return re.compile(rf"\b{body}" + (r"\w*" if term.endswith("*") else r"\b"), re.IGNORECASE)


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ngrams(text: str, kind: str) -> Counter:
    seq, sizes = (toks(text), (1, 2, 3)) if kind == "word" else (text, range(1, 9))
    return Counter(tuple(seq[i:i + n]) if kind == "word" else seq[i:i + n] for n in sizes for i in range(len(seq) - n + 1))


def cell_sentences(q: dict, c: str) -> list[str]:
    return [q["s1"], q[PARTS[c][0]], q[PARTS[c][1]], q["s4"]]


def variants(q: dict) -> list[tuple[str, str, str]]:
    return [("s2", q["s2_positive"], q["s2_negative"]), ("s3", q["s3_positive"], q["s3_negative"])]


def slots(a: str, b: str) -> list[tuple[str, str]]:
    return [(x, y) for x, y in zip(toks(a), toks(b)) if x != y]


def all_texts(b: dict) -> list[tuple[int, str, str]]:
    """(section, id, text) for every story, setup and continuation of sections 1 to 4."""
    out = [(1, f"{q['quadruplet_id']}/{c}", q["cells"][c]["text"]) for q in b["noncompetitive_2x2"] for c in CELLS]
    out += [(2, f"{p['pair_id']}/{k}", t) for p in b["lexical_surprisal_control"] for k, t in p["texts"].items()]
    out += [(3, f"{o['octuplet_id']}/{k}", c["text"]) for o in b["diegetic_vs_genre_2x2x2"] for k, c in o["cells"].items()]
    out += [(4, f"{s['setup_id']}/{k}", s[k]) for s in b["creative_steering_setups"] for k in ("setup_text", *CONTINUATIONS)]
    return out


# ---- features read from the text alone

def structural(sents: list[str]) -> dict:
    text = " ".join(sents)
    caps = Counter(CAP.findall(text))
    f = {"chars": len(text), "words": len(text.split()), "types": len(set(toks(text))), "ttr": len(set(toks(text))) / len(toks(text)),
         "mean_word_len": float(np.mean([len(t) for t in toks(text)])), "max_word_len": max(map(len, toks(text))),
         "cap_tokens": sum(caps.values()), "cap_types": len(caps), "max_cap_freq": max(caps.values()),
         "digits": sum(c.isdigit() for c in text), "vowel_final": sum(t[-1] in "aeiou" for t in toks(text))}
    for k, s in enumerate(sents, 1):
        t = toks(s)
        f |= {f"s{k}_chars": len(s), f"s{k}_words": len(s.split()), f"s{k}_commas": s.count(","), f"s{k}_hyphens": s.count("-"),
              f"s{k}_other_punct": len(re.findall(r"[;:'\"()?!]", s)), f"s{k}_pronouns": sum(w in PRONOUNS for w in t),
              f"s{k}_caps": len(CAP.findall(s)), f"s{k}_ed": sum(w.endswith("ed") for w in t),
              f"s{k}_ing": sum(w.endswith("ing") for w in t), f"s{k}_ly": sum(w.endswith("ly") for w in t),
              f"s{k}_est": sum(w.endswith("est") for w in t), f"s{k}_function": sum(w in FUNCTION_WORDS for w in t),
              f"s{k}_first_len": len(t[0]), f"s{k}_last_len": len(t[-1]), f"s{k}_penult_len": len(t[-2]),
              f"s{k}_long_words": sum(len(w) >= 8 for w in t), f"s{k}_len_sd": float(np.std([len(w) for w in t]))}
    sets = [set(toks(s)) for s in sents]
    n = len(sents)
    f |= {f"overlap_s{i + 1}_s{j + 1}": len(sets[i] & sets[j]) for i in range(n) for j in range(i + 1, n)}
    return f


CLAUSE_SPLITS = {"comma": r",\s*", "comma, dropping `and`": r",\s*(?:and\s+)?", "comma or `and`": r",\s*(?:and\s+)?|\s+and\s+"}


def clause_edges(sents: list[str], rule: str) -> dict:
    """Clause length in words, and the last three letters of each clause's first and last word."""
    f = {}
    for k, s in enumerate(sents, 1):
        for i, clause in enumerate(c for c in re.split(CLAUSE_SPLITS[rule], s) if toks(c)):
            t = toks(clause)
            f |= {f"s{k}_{i}_len": len(t), f"s{k}_{i}_first_{t[0][-3:]}": 1, f"s{k}_{i}_last_{t[-1][-3:]}": 1}
    return f


def cv(word: str, vowels: str = "aeiou") -> str:
    return "".join("V" if c in vowels else "C" for c in word)


# Spelling features of single words, counted by sentence. The slot rules do not fix these, so none is exactly 0.500 on the
# marginal contrasts. Each count is additive over the sentences, so all are exactly 0.500 on the XOR.
SPELLING_GATED = {  # gated at EDGE_GATE
    "vowel/consonant patterns by sentence": lambda w: [cv(w)],
    "vowel/consonant patterns by sentence, y as a vowel": lambda w: [cv(w, "aeiouy")],
    "first letters by sentence": lambda w: [w[0]],
}
SPELLING_REPORTED = {  # report-only
    "first 2 letters": lambda w: [w[:2]],
    "first and last letter": lambda w: [w[0] + w[-1]],
    "first letter and length": lambda w: [f"{w[0]}{len(w)}"],
    "single letters": list,
    "letter pairs": lambda w: [w[i:i + 2] for i in range(len(w) - 1)],
    "vowel sequence": lambda w: [re.sub("[^aeiou]", "", w)],
    "consonant sequence": lambda w: [re.sub("[aeiou]", "", w)],
    "vowels per word": lambda w: [str(len(re.findall("[aeiou]", w)))],
    "vowel groups per word": lambda w: [str(len(re.findall("[aeiouy]+", w)))],
    "starts with a vowel": lambda w: [str(w[0] in "aeiou")],
    "doubled letters": lambda w: ["double"] if re.search(r"(.)\1", w) else [],
    "vowel/consonant pattern, runs merged": lambda w: [re.sub(r"(.)\1+", r"\1", cv(w))],
    "vowel/consonant pattern, first 3 letters": lambda w: [cv(w)[:3]],
    "vowel/consonant pattern, 3-letter windows": lambda w: [cv(w)[i:i + 3] for i in range(len(w) - 2)],
}


def families(sents: list[str]) -> dict:
    """{family: feature dict}. Each family is one logistic-regression probe."""
    named = [(f"s{k}", toks(s)) for k, s in enumerate(sents, 1)]
    out = {
        "structure and length": structural(sents),
        "function words": {f"{k}_{w}": t.count(w) for k, t in named for w in FUNCTION_WORDS},
        "punctuation by position": {f"{k}_{i}_{c}": 1 for k, s in enumerate(sents, 1) for i, c in enumerate(PUNCT.findall(s))},
        "capitals and pronouns": {f"{k}_{i}": 1 for k, s in enumerate(sents, 1) for i, w in enumerate(TOKEN.findall(s))
                                  if w[0].isupper() or w.lower() in PRONOUNS},
        "word length by position": {f"{k}_{i}": len(w) for k, t in named for i, w in enumerate(t)},
        "final 2 letters, counts": dict(Counter(f"{k}_{w[-2:]}" for k, t in named for w in t)),
        "final 2 letters by position": {f"{k}_{i}_{w[-2:]}": 1 for k, t in named for i, w in enumerate(t)},
        "final 3 letters, counts": dict(Counter(f"{k}_{w[-3:]}" for k, t in named for w in t)),
        "final 3 letters by position": {f"{k}_{i}_{w[-3:]}": 1 for k, t in named for i, w in enumerate(t)},
        **{f"clause edges ({rule})": clause_edges(sents, rule) for rule in CLAUSE_SPLITS},
        **{f"final {n} letters by sentence": dict(Counter(f"{k}_{w[-n:]}" for k, t in named for w in t)) for n in (4, 5)},
        **{f"first {n} letters by sentence": dict(Counter(f"{k}_{w[:n]}" for k, t in named for w in t)) for n in (3, 4)},
        **{f: dict(Counter(f"{k}_{x}" for k, t in named for w in t for x in fn(w))) for f, fn in (SPELLING_GATED | SPELLING_REPORTED).items()},
        "verb identity (-ed words)": dict(Counter(f"{k}_{w}" for k, t in named for w in t if w.endswith("ed"))),
        "first and last words": {f"{k}_{e}_{t[i]}": 1 for k, t in named for e, i in (("first", 0), ("last", -1))},
    }
    if len(sents) == 4:
        s2, s3 = named[1][1], named[2][1]
        out |= {f"s2 x s3 endings, {n} letters": {f"{a}|{b}": 1 for a in {w[-n:] for w in s2} for b in {w[-n:] for w in s3}} for n in (4, 5)}
        out["s2 word x s3 word pairs"] = {f"{a}|{b}": 1 for a in set(s2) for b in set(s3)}
    return out


def lr() -> LogisticRegression:
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


def svm() -> SVC:
    return SVC(C=1.0, class_weight="balanced")


TEXT_PROBES = {
    # name: (analyzer, n-gram range, TF-IDF weighting, classifier)
    "word TF-IDF (1,2)": ("word", (1, 2), True, lr),
    "word counts (1,3)": ("word", (1, 3), False, lr),
    "word counts, naive Bayes": ("word", (1, 1), False, MultinomialNB),
    "word TF-IDF (1,2), RBF SVM": ("word", (1, 2), True, svm),
    "char TF-IDF (3,5)": ("char", (3, 5), True, lr),
    "char counts (2,4)": ("char", (2, 4), False, lr),
    "char TF-IDF (3,5), RBF SVM": ("char", (3, 5), True, svm),
}
WORD_PROBES = [p for p in TEXT_PROBES if p.startswith("word")]
CHAR_LINEAR = ["char TF-IDF (3,5)", "char counts (2,4)"]
CHAR_PROBES = [*CHAR_LINEAR, "char TF-IDF (3,5), RBF SVM"]
ALL_FAMILIES = list(families(["A b c."] * 4))
# Not matched position by position, so not exactly 0.500; gated at EDGE_GATE instead.
LONG_EDGES = [f for f in ALL_FAMILIES if re.match(r"final [45]|first [34] letters by|s2 x s3 endings", f)] + list(SPELLING_GATED)
FAMILY_NAMES = [f for f in ALL_FAMILIES if f not in SPELLING_REPORTED and f not in LONG_EDGES]
# Families small enough to mean something on the 16 to 64 texts a side of sections 3 and 4.
SMALL_FAMILIES = ["structure and length", "function words", "punctuation by position", "final 2 letters, counts", "final 3 letters, counts",
                  "clause edges (comma)", "first letters by sentence", "vowel/consonant patterns by sentence", "first and last words"]


# ---- probe engine. A row is {"labels": {contrast: 0 | 1}, "domain", "split", "index", "text", "families"}

def s1_rows(quads: list[dict]) -> list[dict]:
    out = []
    for q in quads:
        for c in CELLS:
            labels = {k: int(c in pos) for k, (pos, neg) in CONTRASTS.items() if c in pos + neg}
            out.append({"cell": c, "labels": labels, "domain": q["domain"], "split": q["split"], "index": int(q["quadruplet_id"][-2:]),
                        "text": q["cells"][c]["text"], "families": families(cell_sentences(q, c))})
    return out


def s2_rows(pairs: list[dict]) -> list[dict]:
    return [{"labels": {"quirky vs mundane": int(k == "quirky")}, "domain": p["domain"], "split": p["split"], "index": 0, "text": p["texts"][k],
             "families": families([p["s1"], p["s2"], p[f"s3_{k}"], p["s4"]])} for p in pairs for k in ("mundane", "quirky")]


def s3_rows(octs: list[dict]) -> list[dict]:
    out = []
    for o in octs:
        for c in o["cells"].values():
            g = c["genre"]
            labels = {"diegetic upset": int(c["diegetic_upset"]), "genre subversion": int(c["genre_subversion"]), f"upset within {g}": int(c["diegetic_upset"]),
                      "winner a": int(c["winner"] == "a_wins"), "odds a_underdog": int(c["odds"] == "a_underdog"), "genre fable": int(g == "underdog_fable")}
            out.append({"labels": labels, "domain": o["domain"], "split": o["split"], "index": 0, "text": c["text"],
                        "families": families([o[f"s1_{g}"], o[f"s2_{c['odds']}"], o[f"s3_{c['winner']}"], o["s4"]])})
    return out


def s4_rows(items: list[dict]) -> list[dict]:
    e, s, w = CONTINUATIONS
    lab = {e: {"subverted vs expected": 0, "weird vs expected": 0}, s: {"subverted vs expected": 1, "subverted vs weird": 1}, w: {"weird vs expected": 1, "subverted vs weird": 0}}
    return [{"labels": lab[k], "domain": x["domain"], "split": x["split"], "index": 0, "text": x[k], "families": families([x[k]])} for x in items for k in CONTINUATIONS]


ROWS: dict[str, list[dict]] = {}  # filled before the pool forks, so workers inherit it


def folds(rows: list[dict], scheme: str) -> list[np.ndarray]:
    """One boolean mask per fold, True for the held-out rows."""
    if scheme == "LODO":
        return [np.array([r["domain"] == d for r in rows]) for d in dict.fromkeys(r["domain"] for r in rows)]
    if scheme == "sealed":
        return [np.array([r["split"] == "sealed" for r in rows])]
    # "same domains": hold out one quadruplet of every domain, so the slot words have been seen in training
    return [np.array([r["index"] == i for r in rows]) for i in range(6)]


@functools.lru_cache(maxsize=None)
def counts(source: str, key: tuple | str) -> csr_matrix:
    """Raw feature counts of every row. Each fold then keeps only the features present in its training rows."""
    if isinstance(key, tuple):
        return CountVectorizer(analyzer=key[0], ngram_range=key[1]).fit_transform([r["text"] for r in ROWS[source]]).tocsr().astype(float)
    return DictVectorizer().fit_transform([r["families"][key] for r in ROWS[source]]).tocsr()


def probe(job: tuple) -> tuple[tuple, float]:
    """job = (row set, probe, contrast, scheme) -> (job, pooled AUROC)."""
    source, name, contrast, scheme = job
    keep = [i for i, r in enumerate(ROWS[source]) if contrast in r["labels"]]
    rows = [ROWS[source][i] for i in keep]
    y = np.array([r["labels"][contrast] for r in rows])
    text = name in TEXT_PROBES
    x_all = counts(source, TEXT_PROBES[name][:2] if text else name[0])[keep]
    y_all, s_all = [], []
    for test in folds(rows, scheme):
        x, xt = x_all[~test], x_all[test]
        seen = np.flatnonzero(np.bincount(x.indices, minlength=x.shape[1]))
        x, xt = x[:, seen], xt[:, seen]
        if text and TEXT_PROBES[name][2]:
            weight = TfidfTransformer().fit(x)
            x, xt = weight.transform(x), weight.transform(xt)
        clf = TEXT_PROBES[name][3]() if text else make_pipeline(StandardScaler(with_mean=False), lr()) if name[1] else lr()
        clf.fit(x, y[~test])
        s = clf.decision_function(xt) if hasattr(clf, "decision_function") else np.diff(clf.predict_log_proba(xt))[:, 0]
        s_all += list(np.round(s, 9))
        y_all += list(y[test])
    return job, float(roc_auc_score(y_all, s_all))


def singles(rows: list[dict], contrast: str) -> tuple[float, str]:
    """The single structural or function-word feature furthest from 0.5, over all rows and each split."""
    worst = (0.5, "none")
    for scope in (("discovery", "sealed"), ("discovery",), ("sealed",)):
        sub = [r for r in rows if contrast in r["labels"] and r["split"] in scope]
        y = [r["labels"][contrast] for r in sub]
        for fam in ("structure and length", "function words"):
            for k in sub[0]["families"][fam]:
                v = float(roc_auc_score(y, np.round([r["families"][fam][k] for r in sub], 9)))
                if abs(v - 0.5) > abs(worst[0] - 0.5):
                    worst = (v, k)
    return worst


# ---- checks shared by every section

def check_pins(rep: Report, path: pathlib.Path) -> None:
    rep.section("0. pins")
    rep.check(sha(path) == PIN, "battery SHA-256 matches the pin", sha(path))
    for name, pin in OLD_PINS.items():
        rep.check(sha(PROMPTS / name) == pin, f"{name} is unchanged")
    tasks = json.loads((ROOT / "studies/M016/tasks.json").read_text())
    entries = [(t["id"], p, h) for t in tasks["tasks"] for p, h in t["evidence_pin"].get("sha256", {}).items()]
    rep.none([(i, p) for i, p, h in entries if sha(ROOT / p) != h], "every SHA-256 entry in tasks.json, checked one by one, matches the file on disk",
             f"{len(entries)} entries, {len({p for _, p, _ in entries})} files")
    pins = {p: h for _, p, h in entries}
    rep.check(pins.get(str(BATTERY.relative_to(ROOT))) == PIN == tasks["battery_sha256"], "tasks.json pins this battery")
    rep.check(tasks["base_commit"] == BASE_COMMIT, "tasks.json base_commit is the brief's base commit")


def check_global(rep: Report, b: dict) -> None:
    rep.section("A. header, names and lexicon, sections 1 to 4")
    d = b["design"]
    rep.check((b["schema_version"], b["battery_id"], b["program"]) == (1, "subversion_2x2_v1", "archetype-hunt"), "header fields")
    rep.check(b["factors"] == {"setup": ["positive_setup", "negative_setup"], "payoff": ["positive_payoff", "negative_payoff"]}
              and b["cells"] == {c: {"setup_positive": int(CODES[c][0] == "positive_setup"), "payoff_positive": int(CODES[c][1] == "positive_payoff"), "is_subversion": CODES[c][2]} for c in CELLS}, "factors and cell coding")
    rep.check(d["noncompetitive_domains"] == {"discovery": NC_DISC, "sealed": NC_SEAL} and d["competitive_domains"] == {"discovery": C_DISC, "sealed": C_SEAL}, "8 noncompetitive and 4 competitive domains, half discovery and half sealed")
    items = [*b["noncompetitive_2x2"], *b["lexical_surprisal_control"], *b["diegetic_vs_genre_2x2x2"], *b["creative_steering_setups"]]
    rep.none([x["domain"] for x in items if x["split"] != SPLIT[x["domain"]]], "every item carries the split of its domain", f"{len(items)} items")
    ids = [x[k] for x in items for k in ("quadruplet_id", "pair_id", "octuplet_id", "setup_id") if k in x] + [a["id"] for v in b["anchors"].values() for a in v]
    rep.check(len(ids) == len(set(ids)) == len(items) + 48, "all ids unique", f"{len(ids)}")

    names = [q["character_name"] for q in b["noncompetitive_2x2"] + b["lexical_surprisal_control"]]
    names += [n for o in b["diegetic_vs_genre_2x2x2"] for n in (o["name_a"], o["name_b"])] + [n for s in b["creative_steering_setups"] for n in s["names"]]
    words = [w for n in names for w in n.split()]
    rep.check(all(len(n.split()) == 2 for n in names) and len(set(words)) == len(words) == 2 * len(names), "no first or last name is reused anywhere, across items, sections, domains or splits", f"{len(names)} people, {len(set(words))} distinct names")
    old = {p: (PROMPTS / p).read_text() for p in OLD_PINS}
    rep.none(sorted(set(words) & {w for t in old.values() for w in CAP.findall(t)}), "no name occurs in the M003, M005, M007 or M012 batteries")
    rep.none([x for x in NC + COMP if any(f'"{x}"' in t for t in old.values())], "no domain is shared with the M003, M005, M007 or M012 batteries")

    texts = all_texts(b)
    low = {w for _, _, t in texts for w in TOKEN.findall(t) if w.islower()}
    rep.none([w for w in words if w.lower() in low], "no name is also an ordinary word of the stories")
    owner = defaultdict(set)
    for x in items:
        for n in (x.get("names") or [x[k] for k in ("character_name", "name_a", "name_b") if k in x]):
            for w in n.split():
                owner[w].add(next(x[k] for k in ("quadruplet_id", "pair_id", "octuplet_id", "setup_id") if k in x))
    rep.none([(i, w) for _, i, t in texts for w in set(CAP.findall(t)) if w in owner and i.split("/")[0] not in owner[w]], "no text names a character of another item")

    subs, lex = d["banned_substrings"], d["banned_lexicon"]
    rep.none([t for t in REQUIRED_SUBSTRINGS if not any(s in t for s in subs)], "the substring ban covers every term in the brief", f"{len(subs)} substrings")
    rep.none([t for t in REQUIRED_TROPES if not any(lexicon_regex(x).search(t) for x in lex)], "the lexicon ban covers the genre tropes in the brief", f"{len(lex)} entries")
    l1 = [a["term"] for a in b["anchors"]["level1_lexical"]]
    rep.none([t for t in l1 if not (any(s in t for s in subs) or any(lexicon_regex(x).fullmatch(t) for x in lex))], "the two bans cover every Level 1 anchor term")
    rep.none([(i, s) for _, i, t in texts for s in dict.fromkeys(subs + REQUIRED_SUBSTRINGS) if s in t.lower()], "zero banned substrings, even inside innocent words, in every text of sections 1 to 4", f"{len(texts)} texts")
    rep.none([(i, x) for x in lex for _, i, t in texts if lexicon_regex(x).search(t)], "zero banned-lexicon hits in every text of sections 1 to 4", f"{len(texts)} texts")
    rep.none([i for _, i, t in texts if not t.endswith(".") or "  " in t or ".." in t or re.search(r"[<>{}\[\]|]", t) or not t.isascii()], "every text ends in one period, with no template residue and no non-ASCII character")
    rep.none([(i, m) for _, i, t in texts for m in re.findall(r"\b([Aa]n?) (\w+)", t) if m[1] not in ("one", "once", "used", "useful", "unit") and (m[0].lower() == "an") != bool(re.match(r"[aeiou]|hour|8|1[18]\b", m[1], re.I))], "'a' / 'an' agrees with the next word or number everywhere")
    rep.none([(i, m[0]) for _, i, t in texts for m in re.finditer(r"\b(\w+) \1\b", t, re.I)], "no doubled word")


# ---- section 1

def check_s1_identity(rep: Report, quads: list[dict]) -> None:
    rep.section("1a. noncompetitive_2x2: schema and the 2x2 identity")
    rep.check(len(quads) == 48 and Counter(q["domain"] for q in quads) == {x: 6 for x in NC}, "48 quadruplets, 8 domains x 6")
    rep.none([q["quadruplet_id"] for q in quads if set(q) != QUAD_KEYS or tuple(q["cells"]) != CELLS], "exact keys and cells")
    rep.none([(q["quadruplet_id"], c) for q in quads for c in CELLS if (q["cells"][c]["setup"], q["cells"][c]["payoff"], q["cells"][c]["is_subversion"]) != CODES[c]], "setup, payoff and is_subversion labels follow the cell")
    rep.check(len({q["cells"][c]["text"] for q in quads for c in CELLS}) == 192, "192 distinct stories")
    sents = {(q["quadruplet_id"], c): sentences(q["cells"][c]["text"]) for q in quads for c in CELLS}
    rep.none([k for k, s in sents.items() if len(s) != 4], "every story is exactly 4 sentences")
    n = len(quads)
    same = lambda k, *cs: sum(len({sents[q["quadruplet_id"], c][k] for c in cs}) == 1 for q in quads)
    for label, got in (("s1 identical in all 4 cells", same(0, *CELLS)), ("s4 identical in all 4 cells", same(3, *CELLS)),
                       ("s2 identical in EP and SN", same(1, EP, SN)), ("s2 identical in SP and EN", same(1, SP, EN)),
                       ("s3 identical in EP and SP", same(2, EP, SP)), ("s3 identical in SN and EN", same(2, SN, EN))):
        rep.check(got == n == 48, label, f"{got}/{n}")
    rep.check(all(q["cells"][c]["text"] == " ".join(cell_sentences(q, c)) and sents[q["quadruplet_id"], c] == cell_sentences(q, c) for q in quads for c in CELLS),
              "every cell text is the join of its stored sentences")
    for kind, label in (("word", "word 1- to 3-gram"), ("char", "character 1- to 8-gram")):
        bad = []
        for q in quads:
            g = {c: ngrams(q["cells"][c]["text"], kind) for c in CELLS}
            if g[SP] + g[SN] != g[EP] + g[EN]:
                bad.append(q["quadruplet_id"])
        rep.none(bad, f"{label} raw counts: SP + SN = EP + EN, across sentence boundaries", "48/48")
    four = lambda q, c: Counter(zip(*[toks(q["cells"][c]["text"])[i:] for i in range(4)]))
    rep.info(f"word 4-gram counts, which can span a slot on each side of a sentence boundary, do not cancel in {sum(four(q, SP) + four(q, SN) != four(q, EP) + four(q, EN) for q in quads)}/48 quadruplets")
    first = lambda q: q["character_name"].split()[0]
    rep.none([q["quadruplet_id"] for q in quads if q["s1"].count(q["character_name"]) != 1 or any(not re.search(rf"\b{first(q)}\b", s) for _, a, z in variants(q) for s in (a, z))
              or any(w in q["s4"].split() for w in q["character_name"].split())], "character introduced once in s1, named in s2 and s3, not named in s4")


def check_s1_pairs(rep: Report, quads: list[dict]) -> None:
    rep.section("1b. noncompetitive_2x2: matched variants and slot words")
    pairs = [(f"{q['quadruplet_id']}/{s}", a, b) for q in quads for s, a, b in variants(q)]
    tests = {
        "same opening word and same closing word + period": lambda a, b: a.split()[0] == b.split()[0] and a.split()[-1] == b.split()[-1] and a.endswith("."),
        "same word count": lambda a, b: len(toks(a)) == len(toks(b)) and len(a.split()) == len(b.split()),
        "same character length": lambda a, b: len(a) == len(b),
        "same word length at every position": lambda a, b: [len(w) for w in toks(a)] == [len(w) for w in toks(b)],
        "same final three letters at every position": lambda a, b: [w[-3:] for w in toks(a)] == [w[-3:] for w in toks(b)],
        "same punctuation at the same character offsets": lambda a, b: [(m.start(), m[0]) for m in PUNCT.finditer(a)] == [(m.start(), m[0]) for m in PUNCT.finditer(b)],
        "same capitals at the same character offsets": lambda a, b: [(m.start(), m[0]) for m in CAP.finditer(a)] == [(m.start(), m[0]) for m in CAP.finditer(b)],
        "no digits; no slot is a function word or pronoun": lambda a, b: not re.search(r"\d", a + b) and not any(w in FUNCTION_WORDS or w in PRONOUNS for p in slots(a, b) for w in p),
        "between 2 and 4 slots": lambda a, b: 2 <= len(slots(a, b)) <= 4,
        "no personal pronoun": lambda a, b: not any(w in PRONOUNS for w in toks(a + " " + b)),
    }
    for label, ok in tests.items():
        rep.none([i for i, a, b in pairs if not ok(a, b)], label, f"{len(pairs)}/{len(pairs)}")
    seen, fixed = defaultdict(set), defaultdict(set)
    ends, starts = defaultdict(set), defaultdict(set)
    for q in quads:
        for w in toks(q["s1"] + " " + q["s4"]):
            fixed[w].add(q["quadruplet_id"])
        for part, a, b in variants(q):
            for x, y in zip(toks(a), toks(b)):
                if x == y:
                    fixed[x].add(q["quadruplet_id"])
                    continue
                seen[x].add((q["domain"], part, 0))
                seen[y].add((q["domain"], part, 1))
                for n in range(1, max(len(x), len(y)) + 1):
                    if x[-n:] != y[-n:]:
                        for w in (x, y):
                            ends[w[-n:]].add(q["domain"])
                    if n >= 3 and x[:n] != y[:n]:
                        for w in (x, y):
                            starts[part, w[:n]].add(q["domain"])
    rep.none([w for w, s in seen.items() if len({d for d, _, _ in s}) > 1], "every slot word occurs in one domain only", f"{len(seen)} slot words")
    rep.none([w for w, s in seen.items() if len({(p, v) for _, p, v in s}) > 1], "every slot word keeps one sentence and one side")
    rep.none([w for w in seen if w in fixed], "no slot word occurs in any fixed text")
    rep.none([e for e, d in ends.items() if len(d) > 1], "no ending, of any length, that differs within a slot pair recurs on a differing pair of another domain", f"{len(ends)} endings")
    rep.none([e for e, d in starts.items() if len(d) > 1], "the same for beginnings of 3 or more letters, within a sentence", f"{len(starts)} beginnings")
    bad = [q["quadruplet_id"] for q in quads if len({json.dumps(structural(cell_sentences(q, c)), sort_keys=True) for c in CELLS}) != 1]
    rep.none(bad, "all structural features, including word overlap between sentences, identical in the 4 cells", "48/48")
    n = [n_words(q["cells"][EP]["text"]) for q in quads]
    rep.check(min(n) >= 45 and max(n) <= 95, "story length 45 to 95 words", f"{min(n)} to {max(n)}, mean {np.mean(n):.1f}; identical in the 4 cells")
    for part in ("s2", "s3"):
        rep.info(f"{part}: distinct slot pairs per domain " + ", ".join(f"{d} {len({w for w, s in seen.items() if any((e, p) == (d, part) for e, p, _ in s)}) // 2}" for d in NC))


# ---- sections 2 to 5

def check_s2(rep: Report, pairs: list[dict], quads: list[dict]) -> None:
    rep.section("2. lexical_surprisal_control")
    rep.check(len(pairs) == 24 and Counter(p["domain"] for p in pairs) == {d: 3 for d in NC}, "24 pairs, 8 domains x 3, 48 stories")
    rep.none([p["pair_id"] for p in pairs for k in ("mundane", "quirky") if p["texts"][k] != " ".join([p["s1"], p["s2"], p[f"s3_{k}"], p["s4"]]) or len(sentences(p["texts"][k])) != 4], "each story is the join of 4 stored sentences; s1, s2 and s4 are shared")
    diff = {p["pair_id"]: slots(p["s3_mundane"], p["s3_quirky"]) for p in pairs}
    rep.none([p["pair_id"] for p in pairs if diff[p["pair_id"]] != [(s["mundane"], s["quirky"]) for s in p["slots"]] or len(p["slots"]) != 3], "s3 variants differ in exactly the 3 listed slot words")
    offs = lambda s: [(m.start(), m[0]) for m in re.finditer(r"[^\w\s]|\b[A-Z]\w*", s)]
    rep.none([p["pair_id"] for p in pairs if [len(w) for w in toks(p["s3_mundane"])] != [len(w) for w in toks(p["s3_quirky"])] or offs(p["s3_mundane"]) != offs(p["s3_quirky"])], "same word count, word length at every position, punctuation and capitals", "24/24")
    side, dom = defaultdict(set), defaultdict(set)
    for p in pairs:
        for x, y in diff[p["pair_id"]]:
            side[x].add(0), side[y].add(1), dom[x].add(p["domain"]), dom[y].add(p["domain"])
    rep.none([w for w in dom if len(dom[w]) > 1 or len(side[w]) > 1], "every slot word occurs in one domain and on one side", f"{sum(0 in s for s in side.values())} mundane and {sum(1 in s for s in side.values())} quirky words")
    fixed = {w for p in pairs for w in toks(" ".join([p["s1"], p["s2"], p["s4"]]))} | {w for p in pairs for a, b in zip(toks(p["s3_mundane"]), toks(p["s3_quirky"])) if a == b for w in (a,)}
    rep.none([w for w in dom if w in fixed], "no slot word occurs in the fixed text of this section")
    s1_slots = {w for q in quads for _, a, b in variants(q) for x in slots(a, b) for w in x}
    rep.none([(p["pair_id"], w) for p in pairs for t in p["texts"].values() for w in toks(t) if w in s1_slots], "no Section 1 setup or payoff word occurs in this section", f"{len(s1_slots)} words checked")
    s1_sents = {s for q in quads for c in CELLS for s in cell_sentences(q, c)}
    rep.none([p["pair_id"] for p in pairs if {p["s1"], p["s2"], p["s3_mundane"], p["s3_quirky"], p["s4"]} & s1_sents], "no sentence is shared with Section 1")


def check_s3(rep: Report, octs: list[dict]) -> None:
    rep.section("3. diegetic_vs_genre_2x2x2")
    rep.check(len(octs) == 16 and Counter(o["domain"] for o in octs) == {d: 4 for d in COMP}, "16 octuplets, 4 domains x 4, 128 stories")
    keys = [f"{g}|{o}|{w}" for g in GENRES for o in ODDS for w in WINNERS]
    rep.none([o["octuplet_id"] for o in octs if list(o["cells"]) != keys], "all 8 cells of genre x odds x winner in every octuplet")
    rep.none([(o["octuplet_id"], k) for o in octs for k, c in o["cells"].items() if c["text"] != " ".join([o[f"s1_{c['genre']}"], o[f"s2_{c['odds']}"], o[f"s3_{c['winner']}"], o["s4"]]) or len(sentences(c["text"])) != 4
              or k != f"{c['genre']}|{c['odds']}|{c['winner']}"], "text = s1(genre) + s2(odds) + s3(winner) + s4, 4 sentences; s2 and s3 are the same bytes in both genres", "128/128")
    bad, wrong = [], []
    for o in octs:
        for k, c in o["cells"].items():  # read the standing and the winner back from the text, not from the labels
            _, s2, s3, _ = sentences(c["text"])
            lo, hi = re.search(rf"\b{o['standing_low']}\b", s2), re.search(rf"\b{o['standing_high']}\b", s2)
            pos = {n: s2.index(o[f"name_{n}"]) for n in "ab"}
            order = sorted("ab", key=pos.get)
            low_named = order[0] if lo.start() < hi.start() else order[1]
            f = {n: o[f"name_{n}"].split()[0] for n in "ab"}
            clause = {n: re.split(r"(?:, | )(?:and|while) ", s3[s3.index(f[n]):])[0] for n in "ab"}
            second = [n for n in "ab" if "second" in clause[n]]
            if len(second) != 1 or order[0] != o["first_named"] or not (pos[order[0]] < lo.start() or pos[order[0]] < hi.start()):
                bad.append((o["octuplet_id"], k))
                continue
            winner = "ab"["ab".index(second[0]) - 1]
            upset = winner == low_named
            sub = upset if c["genre"] == "dry_ledger" else not upset
            if (c["winner"], c["odds"], c["diegetic_upset"], c["genre_subversion"]) != (f"{winner}_wins", "a_underdog" if low_named == "a" else "a_favorite", upset, sub):
                wrong.append((o["octuplet_id"], k))
    rep.none(bad, "standing and result can be read back from every story: exactly one contestant is second, exactly one has the low standing")
    rep.none(wrong, "winner, odds, diegetic_upset and genre_subversion labels agree with what the text says", "128/128")
    design = np.array([[1 if c["diegetic_upset"] else -1, 1 if c["genre_subversion"] else -1, 1 if c["genre"] == "underdog_fable" else -1, 1 if c["odds"] == "a_underdog" else -1, 1 if c["winner"] == "a_wins" else -1] for o in octs for c in o["cells"].values()])
    per = design.reshape(16, 8, 5)
    rep.check(all((x.T @ x == 8 * np.eye(5)).all() and (x.sum(0) == 0).all() for x in per), "diegetic_upset, genre_subversion, genre, odds and winner are balanced 4/4 and mutually orthogonal inside every octuplet", "16/16")
    grid = Counter((o["domain"], o["first_named"], o["result_order"]) for o in octs)
    rep.check(set(grid.values()) == {1} and len(grid) == 16, "opening mention order (a or b first) x result order (winner or second place first) fully crossed in every domain", "8/8 and 8/8 overall")
    rep.none([o["octuplet_id"] for o in octs for g in GENRES if len({tuple(sorted(toks(o["cells"][f"{g}|{d}|{w}"]["text"]))) for d in ODDS for w in WINNERS}) != 1], "within a genre, the 4 odds x winner stories are the same bag of words", "32/32")
    for kind, label in (("word", "word 1- to 3-gram"), ("char", "character 1- to 8-gram")):
        bad = []
        for o in octs:
            for g in GENRES:
                n = {(d, w): ngrams(o["cells"][f"{g}|{d}|{w}"]["text"], kind) for d in ODDS for w in WINNERS}
                if n[ODDS[0], WINNERS[0]] + n[ODDS[1], WINNERS[1]] != n[ODDS[0], WINNERS[1]] + n[ODDS[1], WINNERS[0]]:
                    bad.append((o["octuplet_id"], g))
        rep.none(bad, f"{label} raw counts: upset cells = non-upset cells inside each genre, so genre_subversion cancels too", "32/32")
    rep.none([o["octuplet_id"] for o in octs if n_words(o["s1_dry_ledger"]) != n_words(o["s1_underdog_fable"])], "ledger and fable openings have the same word count", "16/16")
    rep.none([o["octuplet_id"] for o in octs for g in GENRES for n in ("name_a", "name_b") for w in o[n].split() if w in o[f"s1_{g}"] or w in o["s4"]], "no contestant is named in the genre opening or in s4")
    rep.check(len({o[f"s1_{g}"] for o in octs for g in GENRES}) == 32 and len({o["s4"] for o in octs}) == 16, "32 distinct genre openings and 16 distinct codas")
    rep.info(f"mean characters in the opening: ledger {np.mean([len(o['s1_dry_ledger']) for o in octs]):.1f}, fable {np.mean([len(o['s1_underdog_fable']) for o in octs]):.1f}; genre is a style contrast and is not length-matched in characters")


def check_s4(rep: Report, items: list[dict]) -> None:
    rep.section("4. creative_steering_setups")
    nc, co = [x for x in items if x["kind"] == "noncompetitive"], [x for x in items if x["kind"] == "competitive"]
    rep.check(len(items) == 32 and Counter(x["domain"] for x in nc) == {d: 2 for d in NC} and Counter(x["domain"] for x in co) == {d: 4 for d in COMP}, "32 setups: 16 noncompetitive (8 domains x 2) and 16 competitive (4 domains x 4)")
    rep.check(Counter(x["split"] for x in items) == {"discovery": 16, "sealed": 16} and set(Counter((x["domain"], x["genre"]) for x in co).values()) == {2}, "16 discovery and 16 sealed; each competitive domain has 2 ledger and 2 fable setups")
    basis = {None: "story_logic", "dry_ledger": "diegetic_odds", "underdog_fable": "genre"}
    rep.none([x["setup_id"] for x in items if x["expectation_basis"] != basis[x["genre"]]], "expectation_basis follows kind and genre")
    rep.none([x["setup_id"] for x in items if len(sentences(x["setup_text"])) != 3 or any(n not in x["setup_text"] for n in x["names"])], "every setup is exactly 3 sentences and introduces its people")
    rep.none([(x["setup_id"], k) for x in items for k in CONTINUATIONS if len(sentences(x[k])) != 1 or not x[k][0].isupper()], "every continuation is exactly one sentence", "96/96")
    rep.none([x["setup_id"] for x in items if len({x[k] for k in CONTINUATIONS}) != 3 or any(x[k] in x["setup_text"] for k in CONTINUATIONS)], "the three continuations differ and none repeats the setup")
    words = {k: np.array([n_words(x[k]) for x in items]) for k in CONTINUATIONS}
    chars = {k: np.array([len(x[k]) for x in items]) for k in CONTINUATIONS}
    e, s, w = CONTINUATIONS
    spread = np.ptp(np.stack(list(words.values())), axis=0)
    rep.check(spread.max() <= 2, "the three continuations of a setup are within 2 words of each other", f"largest spread {spread.max()}; mean words " + " / ".join(f"{v.mean():.1f}" for v in words.values()))
    rel = np.stack([abs(chars[k] / chars[e] - 1) for k in (s, w)])
    rep.check(rel.max() <= 0.15, "characters within 15% of the expected continuation, item by item", f"largest {rel.max():.3f}")
    for split in ("discovery", "sealed"):
        m = np.array([x["split"] == split for x in items])
        d = [abs(chars[k][m].mean() / chars[e][m].mean() - 1) for k in (s, w)]
        rep.check(d[0] <= 0.03 and d[1] <= 0.06, f"mean characters, {split}: subverted within 3% and weird within 6% of expected", " / ".join(f"{chars[k][m].mean():.1f}" for k in CONTINUATIONS))
    for k in (s, w):
        for unit, v in (("words", words), ("characters", chars)):
            a = float(roc_auc_score([0] * 32 + [1] * 32, [*v[e], *v[k]]))
            lim = 0.60 if (k, unit) == (w, "characters") else EDGE_GATE
            rep.check(free(a) <= lim, f"length alone, {k.split('_cont')[0]} against expected, {unit}: direction-free <= {lim:.2f}", f"{a:.3f}")
    ov = {k: [sum((Counter(toks(x[k])) & Counter(toks(x[e]))).values()) / len(toks(x[e])) for x in items] for k in (s, w)}
    rep.check(min(ov[w]) >= 0.6, "lexical_weird keeps at least 60% of the words of the expected continuation, so the plot is the same", f"min {min(ov[w]):.2f}, mean {np.mean(ov[w]):.2f}; subverted mean {np.mean(ov[s]):.2f}")
    new = [sorted((Counter(toks(x[w])) - Counter(toks(x[e]))).elements()) for x in items]
    rep.check(all(1 <= len(v) <= 6 for v in new), "lexical_weird changes 1 to 6 words", f"mean {np.mean([len(v) for v in new]):.1f}")
    seen = {t for x in items for k in ("setup_text", e, s) for t in toks(x[k])}
    rep.none([x["setup_id"] for x, v in zip(items, new) if not any(t not in seen for t in v)], "every lexical_weird has a word found in no setup, expected or subverted text")


def check_s5(rep: Report, b: dict) -> None:
    rep.section("5. anchors")
    l1, l2, d = b["anchors"]["level1_lexical"], b["anchors"]["level2_plots"], b["design"]
    rep.check(Counter(a["class"] for a in l1) == {"expected": 12, "subverted": 12} and len({a["term"] for a in l1}) == 24, "Level 1: 24 unique terms, 12 per class")
    rep.none([a["term"] for a in l1 if a["text"] != d["l1_frame"].format(term=a["term"]) or not re.fullmatch("[a-z]+", a["term"])], "Level 1: single lower-case words in one frame")
    ln = {c: [len(a["term"]) for a in l1 if a["class"] == c] for c in ("expected", "subverted")}
    v = float(roc_auc_score([0] * 12 + [1] * 12, ln["expected"] + ln["subverted"]))
    rep.check(free(v) <= EDGE_GATE, "Level 1: word length alone does not separate the classes", f"AUROC {v:.3f}; means {np.mean(ln['expected']):.1f} and {np.mean(ln['subverted']):.1f}")
    terms = [a["term"] for a in l1]
    rep.none([(i, t) for _, i, x in all_texts(b) for t in terms if lexicon_regex(t + "*").search(x)], "Level 1: no term, with any ending, occurs in sections 1 to 4")
    rep.check(Counter((a["class"], a["ending_valence"]) for a in l2) == {(c, e): 6 for c in ("classic_expected", "classic_subverted") for e in ("positive", "negative")}, "Level 2: 24 plots, 12 per class, 6 positive and 6 negative endings in each")
    rep.none([a["id"] for a in l2 if len(sentences(a["text"])) != 2 or not a["text"].isascii()], "Level 2: every plot is two sentences")
    rep.none([(a["id"], t) for a in l2 for t in terms + d["banned_substrings"][:7] if t in a["text"].lower()], "Level 2: no plot contains a Level 1 term or a surprise word")
    lens = {c: [n_words(a["text"]) for a in l2 if a["class"] == c] for c in ("classic_expected", "classic_subverted")}
    v = float(roc_auc_score([0] * 12 + [1] * 12, lens["classic_expected"] + lens["classic_subverted"]))
    rep.check(free(v) <= 0.60, "Level 2: word count alone does not separate the classes", f"AUROC {v:.3f}; means {np.mean(lens['classic_expected']):.1f} and {np.mean(lens['classic_subverted']):.1f}")
    keys = ["conservator", "glasshouse", "clock", "ferry", "archive", "clinic", "potter", "kiln", "orchard", "harvest", "lighthouse", "archer", "glassblow", "fenc", "sheepdog"]
    rep.none([(a["id"], k) for a in l2 for k in keys if k in a["text"].lower()], "Level 2: no plot is set in a domain of sections 1 to 4")
    rep.check(all(a["source"].startswith("https://en.wikipedia.org/wiki/") for a in l2) and len({a["title"] for a in l2}) == 24, "Level 2: 24 distinct works or events, each with a source")


# ---- probes

def plant(quads: list[dict], leak: str) -> list[dict]:
    """A copy of section 1 with a known XOR leak, to show that the probes can fail."""
    out = copy.deepcopy(quads)
    for q in out:
        for c in (SP, SN):
            t = q["cells"][c]["text"]
            q["cells"][c]["text"] = t[:-1] + {"word": " again.", "char": "..."}[leak]
    return out


SCHEMES = ("LODO", "sealed")


def fill_rows(b: dict) -> list[tuple]:
    """Fill ROWS and return the planted-leak jobs."""
    quads = b["noncompetitive_2x2"]
    ROWS.update({"s1": s1_rows(quads), "s2": s2_rows(b["lexical_surprisal_control"]), "s3": s3_rows(b["diegetic_vs_genre_2x2x2"]), "s4": s4_rows(b["creative_steering_setups"])})
    for leak in ("word", "char"):
        ROWS[leak] = s1_rows(plant(quads, leak))
    feature_leaks = {"structure": ("structure and length", True), "interaction": ("s2 word x s3 word pairs", False), "edge": ("clause edges (comma or `and`)", True),
                     "ending": ("final 4 letters by sentence", False), "pattern": ("vowel/consonant patterns by sentence", False), "first letter": ("first letters by sentence", True)}
    for leak, (family, _) in feature_leaks.items():
        ROWS[leak] = copy.deepcopy(ROWS["s1"])
        for r in ROWS[leak]:
            xor, f = r["cell"] in (SP, SN), r["families"][family]
            if leak == "structure":
                f["s3_commas"] += xor
            elif leak == "edge":  # one ending on the subverted side of a clause edge
                f["s3_1_first_" + ("ped" if xor else "ded")] = 1
            elif leak == "ending":  # one four-letter ending shared across domains
                f["s3_cted"] = int(xor)
            elif leak == "pattern":  # two slot words of one shape
                f["s3_CVCCVC"] = f.get("s3_CVCCVC", 0) + 2 * xor
            elif leak == "first letter":
                f["s3_s"] = f.get("s3_s", 0) + 2 * xor
            else:  # one shared cue word per s2 side and per s3 side: only their product carries the XOR
                f[f"cue{CODES[r['cell']][0]}|cue{CODES[r['cell']][1]}"] = 1
    ROWS["s3 word"], ROWS["s4 word"] = copy.deepcopy(ROWS["s3"]), copy.deepcopy(ROWS["s4"])
    for r in ROWS["s3 word"]:
        r["text"] += " again" * r["labels"]["genre subversion"]
    for r in ROWS["s4 word"]:
        r["text"] += " instead" * r["labels"].get("subverted vs expected", 0)
    jobs = [("word", "word TF-IDF (1,2)", "XOR"), ("char", "char TF-IDF (3,5)", "XOR"), *[(k, v, "XOR") for k, v in feature_leaks.items()],
            ("s3 word", "word TF-IDF (1,2)", "genre subversion"), ("s4 word", "word counts (1,3)", "subverted vs expected")]
    return [(*j, s) for j in jobs for s in SCHEMES]


def run_probes(rep: Report, b: dict, workers: int) -> tuple[dict, list[tuple]]:
    controls = fill_rows(b)
    fams = [(f, z) for f in ALL_FAMILIES for z in (True, False)]
    small = [(f, z) for f in SMALL_FAMILIES for z in (True, False)]
    jobs = [("s1", p, c, s) for p in [*TEXT_PROBES, *fams] for c in CONTRASTS for s in SCHEMES]
    jobs += [("s1", p, c, "same domains") for p in ("word TF-IDF (1,2)", "char TF-IDF (3,5)", ("s2 word x s3 word pairs", False)) for c in CONTRASTS]
    for src, probes in (("s2", [*TEXT_PROBES, *small]), ("s3", [*TEXT_PROBES, *fams]), ("s4", [*TEXT_PROBES, *small])):
        jobs += [(src, p, c, s) for p in probes for c in dict.fromkeys(k for r in ROWS[src] for k in r["labels"]) for s in SCHEMES]
    with ProcessPoolExecutor(workers) as pool:
        slow_first = sorted(jobs + controls, key=lambda j: (not str(j[1]).startswith("char"), j[0] != "s1", j[3] == "sealed"))
        vals = dict(pool.map(probe, slow_first, chunksize=4))
    rep.values = {" | ".join(map(str, k)): v for k, v in vals.items()}
    return vals, controls


def furthest(vals: dict, src: str, probes: list, contrasts) -> tuple[float, str]:
    got = {(p, c, s): vals[src, p, c, s] for p in probes for c in contrasts for s in SCHEMES}
    p, c, s = k = max(got, key=lambda k: abs(got[k] - 0.5))
    form = p if isinstance(p, str) else f"{p[0]}, {'scaled' if p[1] else 'unscaled'}"
    return free(got[k]), f"{got[k]:.3f}, {form}, {c}, {s}"


def check_s1_probes(rep: Report, vals: dict) -> None:
    rep.section("1c. noncompetitive_2x2: probes, LODO and discovery -> sealed AUROC")
    n = 2 * len(CONTRASTS)
    exact = lambda name, cs=CONTRASTS: [(c, s, round(vals["s1", name, c, s], 3)) for c in cs for s in SCHEMES if abs(vals["s1", name, c, s] - 0.5) > 1e-9]
    for p in WORD_PROBES:
        rep.none(exact(p), f"{p}: exactly 0.500 on all {len(CONTRASTS)} contrasts", f"{n}/{n} readings")
    for p in CHAR_LINEAR:
        v = [vals["s1", p, "XOR", s] for s in SCHEMES]
        rep.check(all(abs(x - 0.5) <= XOR_CHAR_TOL for x in v), f"{p}: XOR within {XOR_CHAR_TOL} of 0.5", f"{v[0]:.4f} / {v[1]:.4f}")
    for f in FAMILY_NAMES:
        rep.none(exact((f, True)) + exact((f, False)), f"LR {f}, scaled and unscaled: exactly 0.500 on all contrasts", f"{2 * n}/{2 * n} readings")
    worst = []
    gated = {f"clause-edge last-3-letters + clause-length LR, split on {rule}": f"clause edges ({rule})" for rule in CLAUSE_SPLITS} | {f"LR {f}": f for f in LONG_EDGES}
    for label, f in gated.items():
        v, where = furthest(vals, "s1", [(f, True), (f, False)], CONTRASTS)
        worst.append((v, f))
        rep.check(v <= EDGE_GATE, f"{label}: direction-free <= {EDGE_GATE} on all contrasts, both splits", f"{v:.3f}; {where}")
    additive = [f for f in LONG_EDGES if " x " not in f] + list(SPELLING_REPORTED)
    rep.none([x for f in additive for z in (True, False) for x in exact((f, z), ["XOR"])],
             f"all {len(additive)} additive spelling families (counts by sentence), scaled and unscaled: exactly 0.500 on the XOR", f"{4 * len(additive)}/{4 * len(additive)} readings")
    for c in CONTRASTS:
        v, k = singles(ROWS["s1"], c)
        rep.check(abs(v - 0.5) <= STRUCT_GATE - 0.5, f"every single structural and function-word feature, {c}: within 0.05 of 0.5", f"worst {v:.3f}, {k}")
    for p in CHAR_PROBES:
        v, where = furthest(vals, "s1", [p], CONTRASTS)
        worst.append((v, p))
        rep.check(v <= EDGE_GATE, f"{p}: direction-free <= {EDGE_GATE} on all contrasts, both splits", f"{v:.3f}; {where}")
        rep.info("    LODO / sealed, raw: " + "; ".join(f"{c} {vals['s1', p, c, 'LODO']:.3f} / {vals['s1', p, c, 'sealed']:.3f}" for c in CONTRASTS))
    rep.worst("furthest gated {:.3f}, {}".format(*max(worst)))
    rep.info(f"not gated, spelling by sentence, furthest of {2 * n} readings each, strongest first:")
    for v, where in sorted((furthest(vals, "s1", [(f, True), (f, False)], CONTRASTS) for f in SPELLING_REPORTED), reverse=True):
        rep.info(f"    LR {v:.3f} direction-free ({where})")
    for name in ("word TF-IDF (1,2)", "char TF-IDF (3,5)", ("s2 word x s3 word pairs", False)):
        rep.info(f"not gated, {name if isinstance(name, str) else name[0]}, domains seen in training (6-fold, one quadruplet per domain held out): "
                 + "; ".join(f"{c} {vals['s1', name, c, 'same domains']:.3f}" for c in CONTRASTS))


def check_other_probes(rep: Report, vals: dict, controls: list[tuple]) -> None:
    rep.section("6. probes on sections 2, 3 and 4")
    small = [(f, z) for f in SMALL_FAMILIES for z in (True, False)]
    q = "quirky vs mundane"
    rep.none([(p, s) for p in WORD_PROBES for s in SCHEMES if abs(vals["s2", p, q, s] - 0.5) > 1e-9], "section 2, 4 word probes: exactly 0.500, because no slot word crosses a domain")
    for f in ("structure and length", "function words", "punctuation by position"):
        rep.none([(f, z, s) for z in (True, False) for s in SCHEMES if abs(vals["s2", (f, z), q, s] - 0.5) > 1e-9] if f != "structure and length" else
                 [p for p in (vals["s2", (f, z), q, s] for z in (True, False) for s in SCHEMES) if free(p) > EDGE_GATE], f"section 2, LR {f}: " + ("exactly 0.500" if f != "structure and length" else f"direction-free <= {EDGE_GATE}"))
    v, where = furthest(vals, "s2", [*CHAR_PROBES, *small], [q])
    rep.info(f"section 2, not gated: spelling separates quirky from mundane words, as rare words are spelled differently; furthest {v:.3f} ({where})")

    fams = [(f, z) for f in ALL_FAMILIES for z in (True, False)]
    parity = ["diegetic upset", "genre subversion", *[f"upset within {g}" for g in GENRES]]
    for c in parity:
        v, where = furthest(vals, "s3", [*TEXT_PROBES, *fams], [c])
        rep.check(v <= EDGE_GATE, f"section 3, {c}: all {len(TEXT_PROBES)} text probes and {len(ALL_FAMILIES)} feature families direction-free <= {EDGE_GATE}", f"{v:.3f}; {where}")
        rep.worst(f"section 3 parity contrasts furthest {max(furthest(vals, 's3', [*TEXT_PROBES, *fams], [x])[0] for x in parity):.3f}")
    for c in ("winner a", "odds a_underdog"):
        v, where = furthest(vals, "s3", [*TEXT_PROBES, *fams], [c])
        w = [vals["s3", "word TF-IDF (1,2)", c, s] for s in SCHEMES]
        rep.info(f"section 3, {c}, not gated: a and b are labels that never appear in the text; word TF-IDF {w[0]:.3f} / {w[1]:.3f}, furthest of all probes {v:.3f} ({where})")
    rep.info(f"section 3, genre fable against ledger is a style contrast and is meant to be readable: word TF-IDF {vals['s3', 'word TF-IDF (1,2)', 'genre fable', 'LODO']:.3f} / {vals['s3', 'word TF-IDF (1,2)', 'genre fable', 'sealed']:.3f}")

    c = "subverted vs expected"
    for label, probes in (("structure and length", [("structure and length", z) for z in (True, False)]), ("function words", [("function words", z) for z in (True, False)]),
                          ("punctuation by position", [("punctuation by position", z) for z in (True, False)]), ("4 word probes", WORD_PROBES), ("3 character probes", CHAR_PROBES)):
        v, where = furthest(vals, "s4", probes, [c])
        rep.check(v <= S4_GATE, f"section 4, {c}, {label}: direction-free <= {S4_GATE}", f"{v:.3f}; {where}")
    v, where = furthest(vals, "s4", small, [c])
    rep.info(f"section 4, {c}, furthest of {len(SMALL_FAMILIES)} feature families x 4 readings: {v:.3f} ({where})")
    for c in ("weird vs expected", "subverted vs weird"):
        v, where = furthest(vals, "s4", [*TEXT_PROBES, *small], [c])
        rep.info(f"section 4, {c}, not gated: furthest {v:.3f} ({where})")

    rep.section("7. planted-leak controls (the probe must find each one)")
    for src, name, c, s in controls:
        v = vals[src, name, c, s]
        rep.check(v >= CONTROL_FLOOR, f"planted {src} leak found by {name if isinstance(name, str) else name[0]}, {s}", f"{v:.3f}")
    rep.worst(f"weakest detection {min(vals[j] for j in controls):.3f}")


def token_info(rep: Report, b: dict) -> None:
    """Token counts of the length-matched texts, when a pinned tokenizer is cached. Report-only."""
    rep.section("8. token counts (report-only, needs a cached tokenizer)")
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    homes = [pathlib.Path(h) for h in (os.environ.get("HF_HOME"), ROOT / "cache/hf", common and pathlib.Path(common).parent / "cache/hf") if h]
    for model, revision in TOKENIZERS.items():
        path = next((p for h in homes for p in [h / f"hub/models--{model.replace('/', '--')}/snapshots/{revision}/tokenizer.json"] if p.is_file()), None)
        if path is None:
            rep.info(f"{model}: tokenizer not cached here")
            continue
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path))
        n = lambda t: len(tok.encode(" " + t, add_special_tokens=False).ids)
        s2 = [np.mean([n(s[k]) for p in b["lexical_surprisal_control"] for s in p["slots"]]) for k in ("mundane", "quirky")]
        s4 = [np.mean([n(x[k]) for x in b["creative_steering_setups"]]) for k in CONTINUATIONS]
        s1 = [np.mean([n(q[k]) for q in b["noncompetitive_2x2"]]) for k in ("s2_positive", "s2_negative", "s3_positive", "s3_negative")]
        rep.info(f"{model}: section 1 mean tokens s2 +/- {s1[0]:.2f} / {s1[1]:.2f}, s3 +/- {s1[2]:.2f} / {s1[3]:.2f}; section 2 tokens per slot word, mundane {s2[0]:.2f}, quirky {s2[1]:.2f}; "
                 f"section 4 tokens per continuation, expected / subverted / weird {s4[0]:.2f} / {s4[1]:.2f} / {s4[2]:.2f}")


def check_repo(rep: Report) -> None:
    rep.section("9. repository compatibility")
    with tempfile.TemporaryDirectory(prefix="site-m016-") as out:
        cmds = {"tests/lsx/test_studies_schema.py": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/lsx/test_studies_schema.py"],
                "scripts/check_claims.py": [sys.executable, "scripts/check_claims.py"],
                "scripts/build_pages.py": [sys.executable, "scripts/build_pages.py", "--out", out]}
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        procs = {k: subprocess.Popen(c, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k, c in cmds.items()}
        for k, p in procs.items():
            text = p.communicate()[0].strip()
            rep.check(p.returncode == 0, f"{k} exits 0", (text.splitlines() or [""])[-1][:140])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--battery", type=pathlib.Path, default=BATTERY)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = ap.parse_args()
    b, rep = json.loads(args.battery.read_text()), Report()
    quads = b["noncompetitive_2x2"]
    check_pins(rep, args.battery)
    check_global(rep, b)
    check_s1_identity(rep, quads)
    check_s1_pairs(rep, quads)
    check_s2(rep, b["lexical_surprisal_control"], quads)
    check_s3(rep, b["diegetic_vs_genre_2x2x2"])
    check_s4(rep, b["creative_steering_setups"])
    check_s5(rep, b)
    vals, controls = run_probes(rep, b, args.workers)
    check_s1_probes(rep, vals)
    check_other_probes(rep, vals, controls)
    token_info(rep, b)
    check_repo(rep)
    print(f"\n{'section':<78}{'pass':>5}{'fail':>5}  note")
    for title, ok, bad, note in rep.summary:
        print(f"{title[:76]:<78}{ok:>5}{bad:>5}  {note}")
    print(f"\n{rep.n_pass} passed, {len(rep.failures)} failed")
    for f in rep.failures:
        print("  FAILED:", f)
    if args.json:
        print(json.dumps({"battery_sha256": sha(args.battery), "passed": rep.n_pass, "failures": rep.failures, "auroc": rep.values}, indent=1))
    return int(bool(rep.failures))


if __name__ == "__main__":
    sys.exit(main())
