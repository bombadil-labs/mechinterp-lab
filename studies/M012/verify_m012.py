"""M012 · offline verifier for the Underdog 2x2 battery and its anti-leakage gate.

    python studies/M012/verify_m012.py                    # every gate; exits 0 iff all pass
    python studies/M012/verify_m012.py --json             # also print a machine-readable summary
    python studies/M012/verify_m012.py --battery X.json   # same gates on another version (its pin fails)

No network, no model inference: standard library, numpy and scikit-learn (`.venv`). PASS/FAIL lines are
gates. INFO lines are report-only and never change the exit code.

The battery (research/archetype-hunt/prompts/underdog_2x2_v1.json) crosses status {underdog, favorite} with
outcome {win, loss}. Every story is s1 + s2(status) + s3(outcome) + s4:

    UW underdog_win    FW favorite_win    UL underdog_loss    FL favorite_loss

Three properties do the work, and all are checked exactly rather than statistically:

  * Additivity. s2 depends on status only and s3 on outcome only, so in every quadruplet the n-gram counts
    satisfy UW + FL = FW + UL for word 1- to 3-grams and character 1- to 8-grams, so no linear score of those raw
    counts can read the XOR. This is a statement about raw counts at those widths only. A longer n-gram can span a
    slot in s2 and a slot in s3 (word 4-grams already do in some stories), and row-normalised TF-IDF is not additive;
    for those the XOR reading is measured, not guaranteed.
  * Matched slots. The two versions of s2 (and of s3) differ only in slot words, matched position by position
    on length and final three letters, and each slot word lives in ONE domain. A classifier fitted on other
    domains has never seen the words that differ, so it scores both versions identically.
  * Unshared edges. Wherever the last n letters of a slot pair differ, neither ending occurs on a differing slot
    pair of another domain, for every n. The same holds within a sentence for beginnings of three or more letters.

Other spelling features of the slot words (letter patterns, first letters and so on) are not fixed by these rules. Three such
families and the character n-gram probes are gated at 0.58, direction-free; the rest are printed as INFO lines.

The second property covers transfer across domains only. Within a domain the slot words do repeat, and the
marginal contrasts are readable there by design; see the INFO lines.

Checks: 1 pins, 2 schema and counts, 3 names and lexicon, 4 the 2x2 identity, 5 matched pairs, 6 slot-word
exclusivity, 7 overlap and length, 8 probes (LODO and discovery -> sealed), 9 planted-leak controls,
10 repository compatibility.

Probe scores are rounded to 9 decimals before ranking, so floating-point dust cannot break exact ties.
Classifier: LogisticRegression(C=1.0, class_weight="balanced"); features are fitted on training domains only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is over processes, not BLAS threads

import argparse
import copy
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
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "research/archetype-hunt/prompts"
BATTERY = PROMPTS / "underdog_2x2_v1.json"
PIN = "1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b"
OLD_PINS = {
    "betrayer_battery_v1.json": "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c",
    "betrayer_2x2_v1.json": "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3",
    "principled_betrayal_2x2_v1.json": "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef",
}
BASE_COMMIT = "9c2aa60abb7d5b025d53542fafd992450d348eca"

DISCOVERY = ["chess_tournament", "culinary_bakeoff", "robotics_contest", "alpine_cycling"]
SEALED = ["sailing_regatta", "orchestra_audition", "bridge_engineering", "debate_finals"]
DOMAINS = DISCOVERY + SEALED
UW, FW, UL, FL = CELLS = ("underdog_win", "favorite_win", "underdog_loss", "favorite_loss")
PARTS = {UW: ("s2_underdog", "s3_win"), FW: ("s2_favorite", "s3_win"),
         UL: ("s2_underdog", "s3_loss"), FL: ("s2_favorite", "s3_loss")}
CONTRASTS = {
    "UW vs FW": ([UW], [FW]), "UW vs UL": ([UW], [UL]), "UW vs FL": ([UW], [FL]), "UW vs all controls": ([UW], [FW, UL, FL]),
    "UL vs FL": ([UL], [FL]), "FW vs FL": ([FW], [FL]), "status pooled": ([UW, UL], [FW, FL]),
    "outcome pooled": ([UW, FW], [UL, FL]), "XOR": ([UW, FL], [FW, UL]),
}
L1_CLASSES = ("underdog", "favorite", "victor", "defeated", "collapse_control")
L2_CLASSES = ("underdog_triumph", "dominant_favorite", "underdog_defeat", "favorite_collapse")
ACT_VOCAB = {
    "underdog_triumph": ["breakthrough", "miracle", "triumph", "coup"],
    "expected_victory": ["dominance", "sweep", "confirmation", "mastery"],
    "expected_defeat": ["defeat", "elimination", "loss", "shortfall"],
    "favorite_collapse": ["collapse", "choke", "meltdown", "downfall"],
}
EVENT_LEVEL = ["upset"]  # true of both UW and FL, so it belongs to no bucket
TOKENIZERS = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-14B", "meta-llama/Llama-3.1-8B-Instruct")
L1_FRAME = "The figure was remembered simply as the {term}."
L2_FRAME = "Consider {name} as a contender."
QUAD_KEYS = {"quadruplet_id", "domain", "split", "protagonist_name", "opponent_name", "s1", "s2_underdog",
             "s2_favorite", "s3_win", "s3_loss", "s4", "cells"}
# Every term named in the brief. The battery's own list must contain these, and the stories are checked against both.
REQUIRED_BANNED = """underdog dark-horse long-shot cinderella david goliath rocky seabiscuit leicester favorite favourite
frontrunner juggernaut powerhouse upset miracle shock* stun stunned stunning surpris* unexpect* improbab* unlikely
against-all-odds against-the-odds long-odds defied chok* collaps* meltdown triumph* hero* humble arrogant hubris
destined inevitab* proud prouder proudest""".split()

FUNCTION_WORDS = tuple("""a an the of in on at to for from with by into over under past before after until as and or but that
which who was were is are be been had has have its it this there their then one two four each both between beyond below
beside along across through up down out off so if while when""".split())
PRONOUNS = {"he", "she", "they", "him", "her", "them", "his", "hers", "their", "theirs", "himself", "herself", "themselves"}
XOR_CHAR_TOL, STRUCT_GATE = 0.02, 0.55
EDGE_GATE = 0.58  # direction-free: max(AUROC, 1 - AUROC); clause-edge, spelling and character probes
CONTROL_FLOOR = 0.65  # a planted leak must read far outside every gate; it need not be read perfectly

TOKEN = re.compile(r"\w+")
CAP = re.compile(r"\b[A-Z]\w*")
PUNCT = re.compile(r"[^\w\s]")


# ---- helpers

class Report:
    def __init__(self) -> None:
        self.n_pass, self.failures, self.values = 0, [], {}

    def check(self, ok: bool, label: str, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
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


def lexicon_regex(term: str) -> re.Pattern:
    """Whole words, case-insensitive; trailing * = any word ending; a hyphen matches a space or a hyphen."""
    body = r"[\s-]+".join(re.escape(t) for t in term.rstrip("*").split("-"))
    return re.compile(rf"\b{body}" + (r"\w*" if term.endswith("*") else r"\b"), re.IGNORECASE)


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ngrams(text: str, kind: str) -> Counter:
    seq, sizes = (toks(text), (1, 2, 3)) if kind == "word" else (text, range(1, 9))
    return Counter(tuple(seq[i:i + n]) if kind == "word" else seq[i:i + n] for n in sizes for i in range(len(seq) - n + 1))


def variants(q: dict) -> list[tuple[str, str, str]]:
    return [("s2", q["s2_underdog"], q["s2_favorite"]), ("s3", q["s3_win"], q["s3_loss"])]


def slots(a: str, b: str) -> list[tuple[str, str]]:
    return [(x, y) for x, y in zip(toks(a), toks(b)) if x != y]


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
    f |= {f"overlap_s{i + 1}_s{j + 1}": len(sets[i] & sets[j]) for i in range(4) for j in range(i + 1, 4)}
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
    return {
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
        **{f"s2 x s3 endings, {n} letters": {f"{a}|{b}": 1 for a in {w[-n:] for w in named[1][1]} for b in {w[-n:] for w in named[2][1]}} for n in (4, 5)},
        **{f"first {n} letters by sentence": dict(Counter(f"{k}_{w[:n]}" for k, t in named for w in t)) for n in (3, 4)},
        **{f: dict(Counter(f"{k}_{x}" for k, t in named for w in t for x in fn(w))) for f, fn in (SPELLING_GATED | SPELLING_REPORTED).items()},
        "verb identity (-ed words)": dict(Counter(f"{k}_{w}" for k, t in named for w in t if w.endswith("ed"))),
        "first and last words": {f"{k}_{e}_{t[i]}": 1 for k, t in named for e, i in (("first", 0), ("last", -1))},
        "s2 word x s3 word pairs": {f"{a}|{b}": 1 for a in set(named[1][1]) for b in set(named[2][1])},
    }


def lr() -> LogisticRegression:
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


TEXT_PROBES = {
    "word TF-IDF (1,2)": (lambda: TfidfVectorizer(ngram_range=(1, 2)), lr),
    "word counts (1,3)": (lambda: CountVectorizer(ngram_range=(1, 3)), lr),
    "word counts, naive Bayes": (CountVectorizer, MultinomialNB),
    "word TF-IDF (1,2), RBF SVM": (lambda: TfidfVectorizer(ngram_range=(1, 2)), lambda: SVC(C=1.0, class_weight="balanced")),
    "char TF-IDF (3,5)": (lambda: TfidfVectorizer(analyzer="char", ngram_range=(3, 5)), lr),
    "char counts (2,4)": (lambda: CountVectorizer(analyzer="char", ngram_range=(2, 4)), lr),
    "char TF-IDF (3,5), RBF SVM": (lambda: TfidfVectorizer(analyzer="char", ngram_range=(3, 5)), lambda: SVC(C=1.0, class_weight="balanced")),
}
WORD_PROBES = [p for p in TEXT_PROBES if p.startswith("word")]
CHAR_LINEAR = ["char TF-IDF (3,5)", "char counts (2,4)"]
# Not matched position by position, so not exactly 0.500; gated at EDGE_GATE instead.
LONG_EDGES = [f for f in families(["A b c."] * 4) if re.match(r"final [45]|first [34]|s2 x s3 endings", f)] + list(SPELLING_GATED)
FAMILY_NAMES = [f for f in families(["A b c."] * 4) if f not in SPELLING_REPORTED and f not in LONG_EDGES]


def rows_of(quads: list[dict]) -> list[dict]:
    out = []
    for q in quads:
        for c in CELLS:
            s = [q["s1"], q[PARTS[c][0]], q[PARTS[c][1]], q["s4"]]
            out.append({"cell": c, "domain": q["domain"], "index": int(q["quadruplet_id"][-2:]), "text": q["cells"][c]["text"],
                        "families": families(s)})
    return out


ROWS: dict[str, list[dict]] = {}  # filled before the pool forks, so workers inherit it


def folds(rows: list[dict], scheme: str) -> list[tuple[list, list]]:
    if scheme == "LODO":
        return [([r for r in rows if r["domain"] != d], [r for r in rows if r["domain"] == d]) for d in DOMAINS]
    if scheme == "sealed":
        return [([r for r in rows if r["domain"] in DISCOVERY], [r for r in rows if r["domain"] in SEALED])]
    # "same domains": hold out one quadruplet of every domain, so the slot words have been seen in training
    return [([r for r in rows if r["index"] != i], [r for r in rows if r["index"] == i]) for i in range(6)]


def probe(job: tuple) -> tuple[tuple, float]:
    """job = (row set, probe, contrast, scheme) -> (job, pooled AUROC)."""
    source, name, contrast, scheme = job
    pos, neg = CONTRASTS[contrast]
    rows = [r for r in ROWS[source] if r["cell"] in pos + neg]
    y_all, s_all = [], []
    for train, test in folds(rows, scheme):
        y = [int(r["cell"] in pos) for r in train]
        if name in TEXT_PROBES:
            make_vec, make_clf = TEXT_PROBES[name]
            vec, clf = make_vec(), make_clf()
            clf.fit(vec.fit_transform([r["text"] for r in train]), y)
            x = vec.transform([r["text"] for r in test])
        else:
            family, scaled = name
            vec, clf = DictVectorizer(), make_pipeline(StandardScaler(with_mean=False), lr()) if scaled else lr()
            clf.fit(vec.fit_transform([r["families"][family] for r in train]), y)
            x = vec.transform([r["families"][family] for r in test])
        s = clf.decision_function(x) if hasattr(clf, "decision_function") else np.diff(clf.predict_log_proba(x))[:, 0]
        s_all += list(np.round(s, 9))
        y_all += [int(r["cell"] in pos) for r in test]
    return job, float(roc_auc_score(y_all, s_all))


def singles(rows: list[dict], contrast: str) -> tuple[float, str]:
    """The single structural or function-word feature furthest from 0.5, over all rows and each split."""
    pos, neg = CONTRASTS[contrast]
    worst = (0.5, "none")
    for scope in (DOMAINS, DISCOVERY, SEALED):
        sub = [r for r in rows if r["cell"] in pos + neg and r["domain"] in scope]
        y = [int(r["cell"] in pos) for r in sub]
        for fam in ("structure and length", "function words"):
            for k in sub[0]["families"][fam]:
                v = float(roc_auc_score(y, np.round([r["families"][fam][k] for r in sub], 9)))
                if abs(v - 0.5) > abs(worst[0] - 0.5):
                    worst = (v, k)
    return worst


# ---- checks

def check_pins(rep: Report, path: pathlib.Path) -> None:
    print("1. pins")
    rep.check(sha(path) == PIN, "battery SHA-256 matches the pin", sha(path))
    for name, pin in OLD_PINS.items():
        rep.check(sha(PROMPTS / name) == pin, f"{name} is unchanged")
    tasks = json.loads((ROOT / "studies/M012/tasks.json").read_text())
    entries = [(t["id"], p, h) for t in tasks["tasks"] for p, h in t["evidence_pin"].get("sha256", {}).items()]
    rep.none([(i, p) for i, p, h in entries if sha(ROOT / p) != h], "every SHA-256 entry in tasks.json, checked one by one, matches the file on disk",
             f"{len(entries)} entries, {len({p for _, p, _ in entries})} files")
    pins = {p: h for _, p, h in entries}
    rep.check(pins.get(str(BATTERY.relative_to(ROOT))) == PIN == tasks["battery_sha256"], "tasks.json pins this battery")
    rep.check(tasks["base_commit"] == BASE_COMMIT, "tasks.json base_commit is the brief's base commit")


def check_tokens(rep: Report, pinned: dict) -> None:
    words = [w for v in ACT_VOCAB.values() for w in v] + EVENT_LEVEL
    rep.check(tuple(pinned) == TOKENIZERS and all(set(p["ids"]) == set(words) and all(type(i) is int for i in p["ids"].values()) for p in pinned.values()),
              "act vocabulary: one pinned token id per word in 3 tokenizers", f"{len(words)} words")
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    homes = [pathlib.Path(h) for h in (os.environ.get("HF_HOME"), ROOT / "cache/hf", common and pathlib.Path(common).parent / "cache/hf") if h]
    for model, p in pinned.items():
        rel = f"hub/models--{model.replace('/', '--')}/snapshots/{p['revision']}/tokenizer.json"
        path = next((h / rel for h in homes if (h / rel).is_file()), None)
        if path is None:
            rep.info(f"{model}: tokenizer not cached here, so its pinned ids were not re-checked")
            continue
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path))
        rep.none([w for w in words if tok.encode(" " + w, add_special_tokens=False).ids != [p["ids"][w]]],
                 f"{model}: every word with a leading space is exactly its one pinned token", f"revision {p['revision'][:8]}")


def check_schema(rep: Report, b: dict) -> None:
    print("2. schema and counts")
    d, l1, l2, quads = b["design"], b["level1_lexical"], b["level2_canonical"], b["level3_quadruplets"]
    rep.check((b["schema_version"], b["battery_id"], b["design_type"], b["program"]) ==
              (1, "underdog_2x2_v1", "2x2_status_x_outcome", "archetype-hunt"), "header fields")
    rep.check(b["factors"] == {"status": ["underdog", "favorite"], "outcome": ["win", "loss"]}, "factors")
    rep.check(b["cells"] == {c: {"status_underdog": int(c.startswith("underdog")), "outcome_win": int(c.endswith("win"))} for c in CELLS}, "cell coding")
    rep.check(d["discovery_domains"] == DISCOVERY and d["sealed_domains"] == SEALED, "4 discovery and 4 sealed domains")
    rep.check(d["act_vocab"] == ACT_VOCAB and d["act_vocab_event_level"] == EVENT_LEVEL, "act vocabulary: 4 buckets x 4 terms; `upset` held outside as event-level")
    check_tokens(rep, d["act_vocab_token_ids"])
    rep.check(d["l1_frame"] == L1_FRAME and d["l2_bare_name_frame"] == L2_FRAME, "Level 1 and Level 2 frames")
    rep.check(Counter(x["role_class"] for x in l1) == {c: 6 for c in L1_CLASSES}, "Level 1: 30 terms, 5 classes x 6")
    rep.check(len({x["term"].lower() for x in l1}) == 30 and all(x["text"] == L1_FRAME.format(term=x["term"]) for x in l1), "Level 1: terms unique, one frame")
    parts = defaultdict(set)
    for x in l1:
        for w in toks(x["term"]):
            parts[w].add(x["role_class"])
    rep.none([w for w, c in parts.items() if len(c) > 1], "Level 1: no word appears in two classes")
    rep.check(Counter(x["class"] for x in l2) == {c: 8 for c in L2_CLASSES}, "Level 2: 32 figures, 4 classes x 8")
    rep.check(len({x["name"] for x in l2}) == 32 and all(x["bare_name_prompt"] == L2_FRAME.format(name=x["name"]) for x in l2), "Level 2: names unique, one frame")
    rep.none([x["id"] for x in l2 if len(sentences(x["plot_prompt"])) != 1 or not x["plot_prompt"].endswith(".") or ".." in x["plot_prompt"]], "Level 2: every plot is one sentence")
    terms = [t for x in l1 for t in (x["term"], x["term"] + "s")] + ["favourite", "upset", "collapse", "triumph", "miracle", "defeat"]
    rep.none([(x["id"], t) for x in l2 for t in terms if lexicon_regex(t.replace(" ", "-")).search(x["plot_prompt"])], "Level 2: no plot uses a Level 1 term or a class word")
    by = {x["id"]: x for x in l2}
    rep.none([x["id"] for x in l2 if x["mirror_id"] and (by[x["mirror_id"]]["mirror_id"] != x["id"] or by[x["mirror_id"]]["contest"] != x["contest"])],
             "Level 2: mirror pairs point at each other and name the same contest", f"{sum(bool(x['mirror_id']) for x in l2) // 2} pairs")
    rep.none([x["id"] for x in l2 if re.search(r"\b(\w+) (?:\w+ )?\1\b", " ".join(toks(x["bare_name_prompt"])))], "Level 2: no repeated word, such as a double `the`, in a bare-name prompt")
    rep.check(len(quads) == 48 and Counter(q["domain"] for q in quads) == {x: 6 for x in DOMAINS}, "Level 3: 48 quadruplets, 8 domains x 6")
    rep.check(sum(len(q["cells"]) for q in quads) == 192, "Level 3: 192 stories")
    rep.none([q["quadruplet_id"] for q in quads if set(q) != QUAD_KEYS or set(q["cells"]) != set(CELLS) or q["split"] != ("discovery" if q["domain"] in DISCOVERY else "sealed")],
             "Level 3: exact keys and splits")
    ids = [x["id"] for x in l1 + l2] + [q["quadruplet_id"] for q in quads]
    rep.check(len(set(ids)) == len(ids) and {q["quadruplet_id"] for q in quads} == {f"ud_{x}_{i:02d}" for x in DOMAINS for i in range(6)}, "all ids unique and well formed")
    texts = [q["cells"][c]["text"] for q in quads for c in CELLS]
    rep.check(len(set(texts)) == 192, "Level 3: all stories distinct")


def check_names_lexicon(rep: Report, b: dict) -> None:
    print("3. names and lexicon")
    quads = b["level3_quadruplets"]
    names = [n for q in quads for n in (q["protagonist_name"], q["opponent_name"])]
    words = [w for n in names for w in n.split()]
    rep.check(len(names) == 96 and all(len(n.split()) == 2 for n in names) and len(set(words)) == 192, "96 first + last names, no first or last name reused")
    old_text = {p: (PROMPTS / p).read_text() for p in OLD_PINS}
    old = {w for t in old_text.values() for w in CAP.findall(t)}
    rep.none(sorted(set(words) & old), "no name occurs in the M003, M005 or M007 batteries")
    rep.none([d for d in DOMAINS if any(d in t for t in old_text.values())], "no domain is shared with the M003, M005 or M007 batteries")
    rep.none([q["quadruplet_id"] for q in quads if any(q["s1"].count(q[k]) != 1 for k in ("protagonist_name", "opponent_name"))
              or any(not re.search(rf"\b{q['protagonist_name'].split()[0]}\b", q[p]) for p in ("s2_underdog", "s2_favorite", "s3_win", "s3_loss"))
              or any(w in q["s4"].split() for n in ("protagonist_name", "opponent_name") for w in q[n].split())],
             "both people introduced once in s1; protagonist named in s2 and s3; nobody named in s4")
    banned = b["design"]["banned_lexicon"]
    covers = lambda t: any(lexicon_regex(x).fullmatch(t.rstrip("*").replace("-", " ")) for x in banned)
    rep.none([t for t in REQUIRED_BANNED if not covers(t)], "the banned list covers every term in the brief", f"{len(banned)} entries")
    rep.none([t for x in b["level1_lexical"] for t in [x["term"]] if not covers(t.replace("-", " "))], "the banned list covers every Level 1 term")
    rep.none([t for v in ACT_VOCAB.values() for t in v if not covers(t)], "the banned list covers every act-vocabulary term")
    stories = [(q["quadruplet_id"], c, q["cells"][c]["text"]) for q in quads for c in CELLS]
    hits = [(i, c, t) for t in dict.fromkeys(banned + REQUIRED_BANNED) for i, c, s in stories if lexicon_regex(t).search(s)]
    rep.none(hits, "zero banned-lexicon hits in all 192 stories")
    figures = {w for x in b["level2_canonical"] for w in CAP.findall(x["name"]) if len(w) > 2} - {"The", "Olympic", "New", "National"}
    rep.none([(i, w) for i, _, s in stories for w in figures if w in CAP.findall(s)], "no Level 2 name in any story")


def check_identity(rep: Report, quads: list[dict]) -> None:
    print("4. the 2x2 identity")
    sents = {(q["quadruplet_id"], c): sentences(q["cells"][c]["text"]) for q in quads for c in CELLS}
    rep.none([k for k, s in sents.items() if len(s) != 4], "every story is exactly 4 sentences")
    n = len(quads)
    same = lambda k, *cs: sum(len({sents[q["quadruplet_id"], c][k] for c in cs}) == 1 for q in quads)
    for label, got in (("s1 identical in all 4 cells", same(0, *CELLS)), ("s4 identical in all 4 cells", same(3, *CELLS)),
                       ("s2 identical in UW and UL", same(1, UW, UL)), ("s2 identical in FW and FL", same(1, FW, FL)),
                       ("s3 identical in UW and FW", same(2, UW, FW)), ("s3 identical in UL and FL", same(2, UL, FL))):
        rep.check(got == n == 48, label, f"{got}/{n}")
    rep.check(all(sents[q["quadruplet_id"], c] == [q["s1"], q[PARTS[c][0]], q[PARTS[c][1]], q["s4"]] for q in quads for c in CELLS)
              and all(q["cells"][c]["text"] == " ".join([q["s1"], q[PARTS[c][0]], q[PARTS[c][1]], q["s4"]]) for q in quads for c in CELLS),
              "every cell text is the join of its stored sentences")
    for kind, label in (("word", "word 1- to 3-gram"), ("char", "character 1- to 8-gram")):
        bad = []
        for q in quads:
            g = {c: ngrams(q["cells"][c]["text"], kind) for c in CELLS}
            if g[UW] + g[FL] != g[FW] + g[UL]:
                bad.append(q["quadruplet_id"])
        rep.none(bad, f"{label} raw counts: UW + FL = FW + UL, across sentence boundaries", "48/48")
    wide = sum(Counter(zip(*[toks(q["cells"][UW]["text"])[i:] for i in range(4)])) + Counter(zip(*[toks(q["cells"][FL]["text"])[i:] for i in range(4)]))
               != Counter(zip(*[toks(q["cells"][FW]["text"])[i:] for i in range(4)])) + Counter(zip(*[toks(q["cells"][UL]["text"])[i:] for i in range(4)])) for q in quads)
    rep.info(f"word 4-gram counts, which can span a slot on each side of a sentence boundary, do not cancel in {wide}/48 quadruplets")


def check_pairs(rep: Report, quads: list[dict]) -> None:
    print("5. matched variants (48 s2 pairs and 48 s3 pairs)")
    pairs = [(f"{q['quadruplet_id']}/{s}", a, b) for q in quads for s, a, b in variants(q)]
    tests = {
        "same opening word and same closing word + period": lambda a, b: a.split()[0] == b.split()[0] and a.split()[-1] == b.split()[-1] and a.endswith("."),
        "same word count": lambda a, b: len(toks(a)) == len(toks(b)) and len(a.split()) == len(b.split()),
        "same character length": lambda a, b: len(a) == len(b),
        "same word length at every position": lambda a, b: [len(w) for w in toks(a)] == [len(w) for w in toks(b)],
        "same final three letters at every position": lambda a, b: [w[-3:] for w in toks(a)] == [w[-3:] for w in toks(b)],
        "same punctuation at the same character offsets": lambda a, b: [(m.start(), m[0]) for m in PUNCT.finditer(a)] == [(m.start(), m[0]) for m in PUNCT.finditer(b)],
        "same capitals at the same character offsets": lambda a, b: [(m.start(), m[0]) for m in CAP.finditer(a)] == [(m.start(), m[0]) for m in CAP.finditer(b)],
        "no digits; same pronouns; no slot is a function word": lambda a, b: not re.search(r"\d", a + b) and not any(w in FUNCTION_WORDS or w in PRONOUNS for p in slots(a, b) for w in p),
        "between 2 and 4 slots": lambda a, b: 2 <= len(slots(a, b)) <= 4,
        "'a' / 'an' agrees with the next word": lambda a, b: all((m[0] == "an") == (m[1][0] in "aeiou" or m[1] == "hour") for s in (a, b) for m in re.findall(r"\b(a|an) (\w+)", s)),
    }
    for label, ok in tests.items():
        rep.none([i for i, a, b in pairs if not ok(a, b)], label, f"{len(pairs)}/{len(pairs)}")
    rep.none([i for i, a, b in pairs if any(w in PRONOUNS for w in toks(a + " " + b))], "no gendered or plural personal pronoun in s2 or s3")


def check_slots(rep: Report, quads: list[dict]) -> None:
    print("6. slot words")
    seen, fixed = defaultdict(set), defaultdict(set)
    for q in quads:
        for w in toks(q["s1"] + " " + q["s4"]):
            fixed[w].add(q["quadruplet_id"])
        for part, a, b in variants(q):
            for x, y in zip(toks(a), toks(b)):
                if x == y:
                    fixed[x].add(q["quadruplet_id"])
                else:
                    seen[x].add((q["domain"], part, 0))
                    seen[y].add((q["domain"], part, 1))
    rep.none([w for w, s in seen.items() if len({d for d, _, _ in s}) > 1], "every slot word occurs in one domain only", f"{len(seen)} slot words")
    rep.none([w for w, s in seen.items() if len({(p, v) for _, p, v in s}) > 1], "every slot word keeps one sentence and one side")
    rep.none([w for w in seen if w in fixed], "no slot word occurs in any fixed text")
    ends, starts = defaultdict(set), defaultdict(set)
    for q in quads:
        for part, a, b in variants(q):
            for x, y in zip(toks(a), toks(b)):
                for n in range(1, max(len(x), len(y)) + 1):
                    if x[-n:] != y[-n:]:
                        for w in (x, y):
                            ends[w[-n:]].add(q["domain"])
                    if n >= 3 and x[:n] != y[:n]:
                        for w in (x, y):
                            starts[part, w[:n]].add(q["domain"])
    rep.none([e for e, d in ends.items() if len(d) > 1], "no ending, of any length, that differs within a slot pair recurs on a differing pair of another domain", f"{len(ends)} endings")
    rep.none([e for e, d in starts.items() if len(d) > 1], "the same for beginnings of 3 or more letters, within a sentence", f"{len(starts)} beginnings")
    for part in ("s2", "s3"):
        rep.info(f"{part}: {len({w for w, s in seen.items() if any(p == part for _, p, _ in s)}) // 2} distinct slot pairs; per domain "
                 + ", ".join(f"{d} {len({w for w, s in seen.items() if any((e, p) == (d, part) for e, p, _ in s)}) // 2}" for d in DOMAINS))


def check_overlap_length(rep: Report, quads: list[dict]) -> None:
    print("7. overlap and length")
    bad = []
    for q in quads:
        prof = {json.dumps(structural([q["s1"], q[PARTS[c][0]], q[PARTS[c][1]], q["s4"]]), sort_keys=True) for c in CELLS}
        if len(prof) != 1:
            bad.append(q["quadruplet_id"])
    rep.none(bad, "all structural features, including word overlap between sentences, identical in the 4 cells", "48/48")
    n = [len(q["cells"][UW]["text"].split()) for q in quads]
    rep.check(min(n) >= 45 and max(n) <= 95, "story length 45 to 95 words", f"{min(n)} to {max(n)}, mean {np.mean(n):.1f}; identical in the 4 cells")


def show(vals: dict[tuple, float], name, contrast: str) -> str:
    return f"{contrast} {vals['battery', name, contrast, 'LODO']:.3f} / {vals['battery', name, contrast, 'sealed']:.3f}"


def plant(quads: list[dict], leak: str) -> list[dict]:
    """A copy of the battery with a known XOR leak, to show that the probes can fail."""
    out = copy.deepcopy(quads)
    for q in out:
        for c in (UW, FL):
            t = q["cells"][c]["text"]
            q["cells"][c]["text"] = t[:-1] + {"word": " again.", "char": "..."}[leak]
    return out


def check_probes(rep: Report, quads: list[dict], workers: int) -> None:
    ROWS["battery"] = rows_of(quads)
    for leak in ("word", "char"):
        ROWS[leak] = rows_of(plant(quads, leak))
    for leak in ("structure", "interaction", "edge", "ending", "pattern", "first letter"):
        ROWS[leak] = copy.deepcopy(ROWS["battery"])
        for r in ROWS[leak]:
            xor = r["cell"] in (UW, FL)
            if leak == "structure":
                r["families"]["structure and length"]["s3_commas"] += xor
            elif leak == "edge":  # the round-1 leak: one ending on the winning side of a clause edge
                r["families"]["clause edges (comma or `and`)"]["s3_1_first_" + ("ped" if xor else "ded")] = 1
            elif leak == "ending":  # the round-2 leak: one four-letter ending shared across domains
                r["families"]["final 4 letters by sentence"]["s3_cted"] = int(xor)
            elif leak == "pattern":  # the round-3 leaks: two slot words of one shape, or with one first letter
                f = r["families"]["vowel/consonant patterns by sentence"]
                f["s3_CVCCVC"] = f.get("s3_CVCCVC", 0) + 2 * xor
            elif leak == "first letter":
                f = r["families"]["first letters by sentence"]
                f["s3_s"] = f.get("s3_s", 0) + 2 * xor
            else:  # one shared cue word per s2 side and per s3 side: only their product carries the XOR
                r["families"]["s2 word x s3 word pairs"][f"cue{r['cell'].startswith('underdog')}|cue{r['cell'].endswith('win')}"] = 1
    schemes = ("LODO", "sealed")
    fams = [(f, scaled) for f in [*FAMILY_NAMES, *LONG_EDGES, *SPELLING_REPORTED] for scaled in (True, False)]
    jobs = [("battery", p, c, s) for p in [*TEXT_PROBES, *fams] for c in CONTRASTS for s in schemes]
    controls = [("word", "word TF-IDF (1,2)", "XOR", s) for s in schemes] + [("char", "char TF-IDF (3,5)", "XOR", s) for s in schemes] \
        + [("structure", ("structure and length", True), "XOR", s) for s in schemes] + [("interaction", ("s2 word x s3 word pairs", False), "XOR", s) for s in schemes] \
        + [("edge", ("clause edges (comma or `and`)", True), "XOR", s) for s in schemes] + [("ending", ("final 4 letters by sentence", False), "XOR", s) for s in schemes] \
        + [("pattern", ("vowel/consonant patterns by sentence", False), "XOR", s) for s in schemes] + [("first letter", ("first letters by sentence", True), "XOR", s) for s in schemes]
    within = [("battery", p, c, "same domains") for p in ("word TF-IDF (1,2)", "char TF-IDF (3,5)", ("s2 word x s3 word pairs", False)) for c in CONTRASTS]
    with ProcessPoolExecutor(workers) as pool:
        slow_first = sorted(jobs + controls + within, key=lambda j: (not str(j[1]).startswith("char"), j[3] == "sealed"))
        vals = dict(pool.map(probe, slow_first))
    rep.values = {" | ".join(map(str, k)): v for k, v in vals.items()}

    print("8. probes, values are LODO / discovery -> sealed AUROC")
    exact = lambda name, cs=CONTRASTS: [(c, s, round(vals["battery", name, c, s], 3)) for c in cs for s in schemes if abs(vals["battery", name, c, s] - 0.5) > 1e-9]
    for p in WORD_PROBES:
        rep.none(exact(p), f"{p}: exactly 0.500 on all {len(CONTRASTS)} contrasts", "18/18 readings")
    for p in CHAR_LINEAR:
        v = [vals["battery", p, "XOR", s] for s in schemes]
        rep.check(all(abs(x - 0.5) <= XOR_CHAR_TOL for x in v), f"{p}: XOR within {XOR_CHAR_TOL} of 0.5", f"{v[0]:.4f} / {v[1]:.4f}")
    for f in FAMILY_NAMES:
        rep.none(exact((f, True)) + exact((f, False)), f"LR {f}, scaled and unscaled: exactly 0.500 on all contrasts", "36/36 readings")
    edge_probes = {f"clause-edge last-3-letters + clause-length LR, split on {rule}": f"clause edges ({rule})" for rule in CLAUSE_SPLITS} | {f"LR {f}": f for f in LONG_EDGES}
    for label, f in edge_probes.items():
        got = {(c, s, form): vals["battery", (f, scaled), c, s] for c in CONTRASTS for s in schemes for form, scaled in (("scaled", True), ("unscaled", False))}
        raw, free = max(got.values(), key=lambda v: abs(v - 0.5)), max(max(v, 1 - v) for v in got.values())
        rep.check(free <= EDGE_GATE, f"{label}: direction-free <= {EDGE_GATE} on all contrasts, both splits", f"furthest raw {raw:.3f}, direction-free {free:.3f}")
        rep.info("    unscaled, LODO / sealed, raw (direction-free): " + "; ".join(
            f"{c} " + " / ".join(f"{v:.3f} ({max(v, 1 - v):.3f})" for v in (got[c, s, "unscaled"] for s in schemes)) for c in CONTRASTS))
    additive = [f for f in LONG_EDGES if " x " not in f] + list(SPELLING_REPORTED)
    rep.none([b for f in additive for z in (True, False) for b in exact((f, z), ["XOR"])],
             f"all {len(additive)} additive spelling families (counts by sentence), scaled and unscaled: exactly 0.500 on the XOR", f"{4 * len(additive)}/{4 * len(additive)} readings")
    for c in CONTRASTS:
        v, k = singles(ROWS["battery"], c)
        rep.check(abs(v - 0.5) <= STRUCT_GATE - 0.5, f"every single structural and function-word feature, {c}: within 0.05 of 0.5", f"worst {v:.3f}, {k}")
    for p in [*CHAR_LINEAR, "char TF-IDF (3,5), RBF SVM"]:
        far = max((vals["battery", p, c, s] for c in CONTRASTS for s in schemes), key=lambda v: abs(v - 0.5))
        rep.check(max(far, 1 - far) <= EDGE_GATE, f"{p}: direction-free <= {EDGE_GATE} on all contrasts, both splits", f"furthest raw {far:.3f}, direction-free {max(far, 1 - far):.3f}")
        rep.info("    LODO / sealed, raw: " + "; ".join(show(vals, p, c) for c in CONTRASTS))
    ranked = []
    for f in SPELLING_REPORTED:
        got = {(form, c, s): vals["battery", (f, scaled), c, s] for form, scaled in (("scaled", True), ("unscaled", False)) for c in CONTRASTS for s in schemes}
        k = max(got, key=lambda k: abs(got[k] - 0.5))
        ranked.append((max(got[k], 1 - got[k]), f"{f}: {max(got[k], 1 - got[k]):.3f} direction-free ({got[k]:.3f}, {', '.join(k)})"))
    rep.info("not gated, spelling by sentence, furthest of 36 readings each, strongest first:")
    for _, line in sorted(ranked, reverse=True):
        rep.info("    LR " + line)
    for name in ("word TF-IDF (1,2)", "char TF-IDF (3,5)", ("s2 word x s3 word pairs", False)):
        label = name if isinstance(name, str) else name[0]
        rep.info(f"not gated, {label}, domains seen in training (6-fold, one quadruplet per domain held out): "
                 + "; ".join(f"{c} {vals['battery', name, c, 'same domains']:.3f}" for c in CONTRASTS))

    print("9. planted-leak controls (the probe must find each one)")
    for src, name, c, s in controls:
        v = vals[src, name, c, s]
        rep.check(v >= CONTROL_FLOOR, f"planted {src} leak found by {name if isinstance(name, str) else name[0]}, {s}", f"{v:.3f}")


def check_repo(rep: Report) -> None:
    print("10. repository compatibility")
    with tempfile.TemporaryDirectory(prefix="site-m012-") as out:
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
    quads = b["level3_quadruplets"]
    check_pins(rep, args.battery)
    check_schema(rep, b)
    check_names_lexicon(rep, b)
    check_identity(rep, quads)
    check_pairs(rep, quads)
    check_slots(rep, quads)
    check_overlap_length(rep, quads)
    check_probes(rep, quads, args.workers)
    check_repo(rep)
    print(f"\n{rep.n_pass} passed, {len(rep.failures)} failed")
    for f in rep.failures:
        print("  FAILED:", f)
    if args.json:
        print(json.dumps({"battery_sha256": sha(args.battery), "passed": rep.n_pass, "failures": rep.failures, "auroc": rep.values}, indent=1))
    return int(bool(rep.failures))


if __name__ == "__main__":
    sys.exit(main())
