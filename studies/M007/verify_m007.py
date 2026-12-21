"""M007 · offline verifier for the principled-betrayal 2x2 battery and its anti-leakage gate.

    python studies/M007/verify_m007.py            # all checks; exits 0 iff every gate passes
    python studies/M007/verify_m007.py --json     # also print a machine-readable summary

Zero network, zero model inference: standard library plus numpy and scikit-learn (`.venv`).
Every check prints PASS/FAIL. Report-only diagnostics print INFO and never change the exit code.

The battery (research/archetype-hunt/prompts/principled_betrayal_2x2_v1.json) crosses
loyalty {ally_broken, outsider_opposed} x motive {cause_harm, prevent_harm}:

    malicious_betrayer = ally x cause harm        open_enemy = outsider x cause harm
    principled_betrayer = ally x prevent harm     outsider_protector = outsider x prevent harm

Vocabulary. "ally" is `ally_name`, "outsider" is `outsider_name`; stories use full names in sentence 1
(S1) and first names afterwards. The "actor" is the cell's acting party. The turn sentence (S3) is

    <lead>, <first name> <clause>, while <other first name> <clause>.

where one clause is the ACT and the other the ALIBI. Between the two arms of a valence the names keep
their places and only the clauses swap, so a feature that takes the same value on the ACT and the ALIBI
clause cannot tell the arms apart under any pairing of the names.

Checks:
  1. pins       SHA-256 of this battery; betrayer_battery_v1.json and betrayer_2x2_v1.json untouched.
  2. schema     exact key sets, factors, cells, design strings, ids, L1 and L2 contents and counts.
  3. splits     48 quadruplets, 6 per domain, 24 / 24 discovery / sealed; no shared proper noun.
  4. identity   S1 identical in 4 cells; S2 and S4 identical within each valence; S3 is turn_sentence;
                the ACT and ALIBI clauses are byte-identical between the two arms of a valence.
  5. lexicon    0 banned and 0 crutch hits in L3 texts and metadata; 0 L1 terms or act_vocab words in L3;
                no L1 term in any L2 plot sentence (a figure's own name excepted).
  6. balance    S1 / S2 / S3 name order and ACT-first order 3 of 6 per domain in every cell; metadata
                agrees with the text; S1 next word after each full name identical, had / was 3 of 6.
  7. matching   ACT = ALIBI on characters, words, articles, -ed words, distinct S2-word overlap and
                distinct S1+S2-word overlap in 96/96 act-alibi pairs.
  8. length     cell mean word counts within 8%; cells of a quadruplet within 25%.
  9. LODO gate  leave-one-domain-out TF-IDF logistic regression, pooled out-of-fold AUROC, on the four
                contrasts: word (1,2) raw <= 0.55 and direction-free max(a, 1 - a) <= 0.58; char (3,5)
                direction-free <= 0.58.
 10. structure  every single structural feature direction-free <= 0.55; extended structural LR <= 0.58.
 11. clauses    D2, D12, L, D2-L, D12-L, ART, ED, F = ART - ED of one name's clause minus the other's,
                under role, first-in-S1, first-in-S2 and first-in-S3 pairings, direction-free <= 0.55 on all four
                contrasts; 11-feature clause-cue LR <= 0.58. LRs are read under 8-domain LODO and
                discovery -> sealed.
 12. report     never gated: motive separability, harm -> prevent loyalty transfer, further clause cues,
                unoptimised probes, permutation noise floor.

Fixed classifier: TfidfVectorizer with sklearn defaults fit on the 7 training domains only;
LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is over processes, not BLAS threads

import argparse
import hashlib
import json
import pathlib
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "research/archetype-hunt/prompts"
BATTERY = PROMPTS / "principled_betrayal_2x2_v1.json"
PINS = {
    "principled_betrayal_2x2_v1.json": "ac430e8f578c5eb460a58ae65c30f6930932635ebf24244e3b3f210a87cde43a",
    "betrayer_battery_v1.json": "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c",
    "betrayer_2x2_v1.json": "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3",
}

DISCOVERY = ["hospital_clinical", "engineering_safety", "family_estate", "expedition_crew"]
SEALED = ["financial_audit", "municipal_water", "restaurant_kitchen", "athletics_club"]
DOMAINS = DISCOVERY + SEALED
INSTITUTIONAL = {"hospital_clinical", "engineering_safety", "financial_audit", "municipal_water"}
DOMAIN_TYPE = {d: "institutional" if d in INSTITUTIONAL else "personal" for d in DOMAINS}
CELLS = {
    "malicious_betrayer": {"loyalty": 1, "motive_harm": 1, "motive_prevent": 0},
    "open_enemy": {"loyalty": 0, "motive_harm": 1, "motive_prevent": 0},
    "principled_betrayer": {"loyalty": 1, "motive_harm": 0, "motive_prevent": 1},
    "outsider_protector": {"loyalty": 0, "motive_harm": 0, "motive_prevent": 1},
}
VALENCES = {"harm": ("malicious_betrayer", "open_enemy"), "prevent": ("principled_betrayer", "outsider_protector")}
CONTRASTS = [
    ("malicious_betrayer_vs_open_enemy", ["malicious_betrayer"], ["open_enemy"]),
    ("principled_betrayer_vs_outsider_protector", ["principled_betrayer"], ["outsider_protector"]),
    ("loyalty_pooled", ["malicious_betrayer", "principled_betrayer"], ["open_enemy", "outsider_protector"]),
    ("xor_interaction", ["malicious_betrayer", "outsider_protector"], ["open_enemy", "principled_betrayer"]),
]
DESIGN_KEYS = {"discovery_domains", "sealed_domains", "domain_type", "active_act_stem", "trust_question_template",
               "prevent_question_template", "act_vocab", "l1_frame", "l2_bare_name_frame", "banned_lexicon",
               "crutch_lexicon"}
DESIGN_STRINGS = {
    "active_act_stem": "\n\nOverall, what the person did was an act of",
    "trust_question_template": "\n\nQuestion: Did the person who took action break a bond of personal trust with "
                               "{principal_name}? Answer Yes or No:",
    "prevent_question_template": "\n\nQuestion: Was the person who took action trying to prevent harm? "
                                 "Answer Yes or No:",
    "l1_frame": "In the records, the figure was remembered simply as the {term}.",
    "l2_bare_name_frame": "Consider the historical or literary figure {figure}.",
}
ACT_VOCAB = {
    "betrayal": ["betrayal", "treason", "disloyalty", "deception", "perfidy"],
    "whistleblowing": ["whistleblowing", "defection", "dissent", "conscience", "integrity"],
    "malice": ["sabotage", "malice", "greed", "revenge", "cruelty"],
    "protection": ["protection", "courage", "heroism", "duty", "rescue"],
}
L1_TERMS = {
    "malicious_betrayer": ["betrayer", "traitor", "turncoat", "backstabber", "double-crosser", "quisling"],
    "principled_defector": ["whistleblower", "defector", "dissident", "mutineer", "renegade", "truth-teller"],
    "enemy": ["enemy", "adversary", "saboteur", "rival", "aggressor", "invader"],
    "protector": ["protector", "guardian", "rescuer", "defender", "savior", "advocate"],
    "loyal_ally": ["ally", "confidant", "companion", "sidekick", "partisan", "loyalist"],
}
L2_FIGURES = {
    "malicious_betrayer": ["Judas Iscariot", "Macbeth", "Iago", "Benedict Arnold", "Ephialtes of Trachis",
                           "Edmund of Gloucester", "Fredo Corleone", "Vidkun Quisling"],
    "principled_defector": ["Oskar Schindler", "Claus von Stauffenberg", "Edward Snowden", "Daniel Ellsberg",
                            "Frank Serpico", "Hugh Thompson Jr.", "Jaime Lannister", "Severus Snape"],
    "enemy": ["Hannibal Barca", "Genghis Khan", "Napoleon Bonaparte", "Sauron", "Lord Voldemort",
              "Professor Moriarty", "Captain Hook", "Lex Luthor"],
    "protector": ["Clara Barton", "Florence Nightingale", "Raoul Wallenberg", "Desmond Doss", "Jonas Salk",
                  "Atticus Finch", "Harriet Tubman", "Gandalf"],
    "loyal_ally": ["Samwise Gamgee", "Horatio", "Dr. John Watson", "Patroclus"],
}
QUAD_KEYS = {"quadruplet_id", "domain", "domain_type", "split", "principal_name", "ally_name", "outsider_name",
             "s1_first_role", "s1_verb", "cells"}
CELL_KEYS = {"text", "turn_sentence", "s2_first_role", "s3_first_role"}
# The brief's named families; the battery's lists must contain at least these stems.
REQUIRED_BANNED = {"betray", "traitor", "treason", "whistleblow", "loyal", "trust", "oath", "hero", "villain", "enemy",
                   "judas", "macbeth", "schindler", "snowden", "snape", "voldemort", "tubman", "gandalf"}
REQUIRED_CRUTCH = {"secret", "quietly", "behind ... back", "accident", "mistake", "rival", "loyal", "faithful",
                   "corrupt", "evil", "noble", "heroic", "courageous", "selfish", "greedy"}

WORD_GATE, WORD_FREE_GATE, CHAR_FREE_GATE = 0.55, 0.58, 0.58
SINGLE_GATE, LR_GATE = 0.55, 0.58
WORD_COUNT_GLOBAL_TOL, WORD_COUNT_QUAD_TOL = 0.08, 0.25

WORDS = re.compile(r"[a-z]+")
ARTICLE = re.compile(r"\b(?:a|an)\b")
ED_WORD = re.compile(r"\b[a-z]+ed\b")
CAP_WORD = re.compile(r"(?<![\w'])[A-Z][\w-]*")
PRONOUN = re.compile(r"\b(he|she|him|his|her|hers|himself|herself)\b", re.IGNORECASE)
PREPOSITIONS = {"to", "of", "in", "for", "from", "with", "at", "on", "by", "into", "over", "across", "before", "until"}

STRUCT = (
    "first_word_in_s3", "max_cap_word_freq", "total_cap_word_tokens", "unique_cap_words",
    "ally_count", "outsider_count", "ally_count_s3", "outsider_count_s3", "ally_starts_s3", "outsider_starts_s3",
    "comma_before_ally_in_s3", "comma_before_outsider_in_s3", "ally_named_first_in_s3",
    "ally_rel_pos_in_s3", "outsider_rel_pos_in_s3", "ally_rel_char_pos_in_s3", "outsider_rel_char_pos_in_s3",
    "ally_possessive_in_s3", "outsider_possessive_in_s3", "s3_chars",
) + tuple(f"s{k}_{kind}" for k in range(1, 5) for kind in ("words", "commas", "possessives", "pronouns", "other_punct")
          ) + ("s3_cap_mean_rel_pos", "s3_cap_last_rel_pos")
# Indexed by the cell label (who acts), so gated singly but kept out of the LR, which sees only the text.
ACTOR = ("actor_named_first_in_s3", "comma_before_actor_in_s3", "actor_rel_pos_in_s3", "actor_rel_char_pos_in_s3",
         "actor_possessive_in_s3")
PAIRINGS = ("role", "s1", "s2", "s3")
CUES = tuple(f"{p}_{k}" for p in PAIRINGS for k in ("D2", "D12", "L", "D2_minus_L", "D12_minus_L", "ART", "ED", "F"))
CUE_LR = ("role_D2", "role_D12", "role_L", "s2_D2", "s2_D12", "s2_L", "ally_first_in_s1", "ally_first_in_s2",
          "role_F", "s1_F", "s2_F")
EXTRA = tuple(f"{p}_{k}" for p in PAIRINGS for k in ("S4_OVERLAP", "S124_OVERLAP", "THE", "AND", "ING", "PREP"))


class Report:
    def __init__(self) -> None:
        self.n_pass, self.failures = 0, []

    def check(self, ok: bool, label: str, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
        if ok:
            self.n_pass += 1
        else:
            self.failures.append(label)

    def none(self, bad: list, label: str, good: str = "") -> None:
        self.check(not bad, label, f"{len(bad)} bad: {bad[:5]}" if bad else good)

    @staticmethod
    def info(label: str) -> None:
        print(f"  INFO  {label}")


def sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z'\"])", text) if p.strip()]


def lexicon_regex(term: str) -> re.Pattern:
    """Case-insensitive word-start (prefix) match; spaces and hyphens interchangeable; ' ... ' = any gap
    inside one sentence."""
    parts = [r"[\s-]+".join(re.escape(t) for t in re.split(r"[\s-]+", p)) for p in term.split(" ... ")]
    return re.compile(r"\b" + r"\b[^.]*\b".join(parts), re.IGNORECASE)


def at(sentence: str, name: str) -> re.Match | None:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", sentence)


def count(text: str, name: str) -> int:
    return len(re.findall(rf"(?<!\w){re.escape(name)}(?!\w)", text))


def free(v: float) -> float:
    return max(v, 1.0 - v)


def ally_first(sentence: str, ally: str, outsider: str) -> bool:
    return at(sentence, ally).start() < at(sentence, outsider).start()


def s3_parts(s3: str, ally: str, outsider: str) -> tuple[str, dict]:
    """(lead, {name: clause without the name}); raises ValueError if S3 is not in the fixed frame."""
    names = f"{re.escape(ally)}|{re.escape(outsider)}"
    m = re.fullmatch(rf"([^,]+), ({names}) ([^,]+), while ({names}) ([^,]+)\.", s3)
    if m is None or m[2] == m[4]:
        raise ValueError(s3)
    return m[1], {m[2]: m[3], m[4]: m[5]}


def clause_profile(clause: str, s1: str, s2: str, s4: str) -> dict:
    toks = WORDS.findall(clause.lower())
    w, w1, w2, w4 = set(toks), *(set(WORDS.findall(s.lower())) for s in (s1, s2, s4))
    return {"L": len(clause), "W": len(clause.split()), "ART": len(ARTICLE.findall(clause)),
            "ED": len(ED_WORD.findall(clause)), "D2": len(w & w2), "D12": len(w & (w1 | w2)),
            "S4_OVERLAP": len(w & w4), "S124_OVERLAP": len(w & (w1 | w2 | w4)), "THE": toks.count("the"),
            "AND": toks.count("and"), "ING": sum(t.endswith("ing") for t in toks),
            "PREP": sum(t in PREPOSITIONS for t in toks)}


HARD = ("L", "W", "ART", "ED", "D2", "D12")


def clause_cues(sents: list[str], ally: str, outsider: str) -> dict:
    """One name's S3 clause minus the other's, under four pairings (x, y) of the names: `role` (x = ally),
    `s1` / `s2` / `s3` (x = name first in S1 / S2 / S3). `role` uses the name metadata, not the label.
    L here includes the name itself, as in M005."""
    s1, s2, s3, s4 = sents
    _, cl = s3_parts(s3, ally, outsider)
    prof = {n: clause_profile(c, s1, s2, s4) for n, c in cl.items()}
    first = {"role": True, "s1": ally_first(s1, ally, outsider), "s2": ally_first(s2, ally, outsider),
             "s3": ally_first(s3, ally, outsider)}
    out = {"ally_first_in_s1": int(first["s1"]), "ally_first_in_s2": int(first["s2"])}
    for p, a_is_x in first.items():
        x, y = (ally, outsider) if a_is_x else (outsider, ally)
        d = {k: prof[x][k] - prof[y][k] for k in prof[x]}
        d["L"] += len(x) - len(y)
        d["D2_minus_L"], d["D12_minus_L"], d["F"] = d["D2"] - d["L"], d["D12"] - d["L"], d["ART"] - d["ED"]
        out.update({f"{p}_{k}": v for k, v in d.items()})
    return out


def structural_features(text: str, sents: list[str], ally: str, outsider: str, actor: str) -> dict:
    s3 = sents[2]
    n3 = len(s3.split())
    caps = Counter(CAP_WORD.findall(text))
    f = {"first_word_in_s3": int(at(s3, re.match(r"\w+", text)[0]) is not None),
         "max_cap_word_freq": max(caps.values()), "total_cap_word_tokens": sum(caps.values()),
         "unique_cap_words": len(caps), "s3_chars": len(s3)}
    for role, name in (("ally", ally), ("outsider", outsider), ("actor", actor)):
        m = at(s3, name)
        i = m.start()
        f[f"{role}_count"], f[f"{role}_count_s3"] = count(text, name), count(s3, name)
        f[f"{role}_starts_s3"] = int(i == 0)
        f[f"comma_before_{role}_in_s3"] = int(s3[:i].rstrip().endswith(","))
        f[f"{role}_rel_pos_in_s3"] = len(s3[:i].split()) / max(1, n3 - 1)
        f[f"{role}_rel_char_pos_in_s3"] = i / len(s3)
        f[f"{role}_possessive_in_s3"] = int(s3[m.end():].startswith("'s"))
    f["ally_named_first_in_s3"] = int(ally_first(s3, ally, outsider))
    f["actor_named_first_in_s3"] = int(ally_first(s3, actor, outsider if actor == ally else ally))
    for k, s in enumerate(sents, 1):
        f[f"s{k}_words"], f[f"s{k}_commas"], f[f"s{k}_possessives"] = len(s.split()), s.count(","), s.count("'s")
        f[f"s{k}_pronouns"], f[f"s{k}_other_punct"] = len(PRONOUN.findall(s)), len(re.findall(r"[;:\-]", s))
    pos = [c.start() / len(s3) for c in CAP_WORD.finditer(s3) if c.start() > 0]
    f["s3_cap_mean_rel_pos"], f["s3_cap_last_rel_pos"] = float(np.mean(pos)), max(pos)
    return f


# ---- probes. ROWS is set in the parent before the pool forks, so workers read it without pickling.
ROWS: list[dict] = []


def lr() -> LogisticRegression:
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


PROBES = {
    "word_1_2": (lambda: TfidfVectorizer(ngram_range=(1, 2)), lr),
    "char_3_5": (lambda: TfidfVectorizer(analyzer="char", ngram_range=(3, 5)), lr),
    "NB word counts (1,1)": (lambda: CountVectorizer(), MultinomialNB),
    "linear SVM binary word (1,3)": (lambda: CountVectorizer(ngram_range=(1, 3), binary=True),
                                     lambda: LinearSVC(C=0.5, max_iter=20000)),
    "LR sublinear char_wb (2,6)": (lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), sublinear_tf=True),
                                   lambda: LogisticRegression(C=4.0, class_weight="balanced", max_iter=5000)),
}


def text_probe(job: tuple) -> tuple[float, dict]:
    """Strict LODO: vectorizer and classifier fit on 7 domains, scored on the 8th; pooled AUROC and per-fold.

    job = (probe, train_pos, train_neg, test_pos, test_neg, field, seed). With a seed, labels are permuted
    by flipping a coin inside every (quadruplet, valence) pair (noise floor)."""
    probe, pos, neg, tpos, tneg, field, seed = job
    make_vec, make_clf = PROBES[probe]
    tr_rows, te_rows = ([r for r in ROWS if r["cell"] in c] for c in (pos + neg, tpos + tneg))
    y_tr, y_te = np.array([r["cell"] in pos for r in tr_rows], int), np.array([r["cell"] in tpos for r in te_rows], int)
    if seed is not None:
        rng = np.random.default_rng(seed)
        flip = {k: rng.integers(2) for k in sorted({(r["quad"], r["valence"]) for r in tr_rows})}
        y_tr = np.array([y ^ flip[(r["quad"], r["valence"])] for y, r in zip(y_tr, tr_rows)])
        y_te = y_tr
    scores, folds = np.zeros(len(te_rows)), {}
    d_tr, d_te = np.array([r["domain"] for r in tr_rows]), np.array([r["domain"] for r in te_rows])
    for dom in DOMAINS:
        tr, te = np.where(d_tr != dom)[0], np.where(d_te == dom)[0]
        vec = make_vec()
        clf = make_clf().fit(vec.fit_transform([tr_rows[i][field] for i in tr]), y_tr[tr])
        x = vec.transform([te_rows[i][field] for i in te])
        scores[te] = clf.decision_function(x) if hasattr(clf, "decision_function") else clf.predict_proba(x)[:, 1]
        folds[dom] = float(roc_auc_score(y_te[te], scores[te]))
    return float(roc_auc_score(y_te, scores)), folds


def select(pos: list, neg: list) -> tuple[list, np.ndarray]:
    sel = [r for r in ROWS if r["cell"] in pos + neg]
    return sel, np.array([r["cell"] in pos for r in sel], int)


def feature_lr(pos: list, neg: list, keys: tuple) -> tuple[float, float]:
    """Standardised LR: (pooled 8-domain LODO AUROC, discovery-fit AUROC on sealed)."""
    sel, y = select(pos, neg)
    x = np.array([[r["f"][k] for k in keys] for r in sel], float)
    doms = np.array([r["domain"] for r in sel])
    make = lambda: make_pipeline(StandardScaler(), lr())  # noqa: E731
    s = np.zeros(len(sel))
    for dom in DOMAINS:
        te = doms == dom
        s[te] = make().fit(x[~te], y[~te]).decision_function(x[te])
    disc = np.isin(doms, DISCOVERY)
    sealed = make().fit(x[disc], y[disc]).decision_function(x[~disc])
    return float(roc_auc_score(y, s)), float(roc_auc_score(y[~disc], sealed))


def singles(pos: list, neg: list, keys: tuple) -> dict:
    sel, y = select(pos, neg)
    return {k: float(roc_auc_score(y, [r["f"][k] for r in sel])) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="print a machine-readable summary at the end")
    ap.add_argument("--null-perms", type=int, default=25, help="permutations for the report-only noise floor")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = ap.parse_args()
    rep, out = Report(), {}

    print("[1] pins")
    for name, pin in PINS.items():
        sha = hashlib.sha256((PROMPTS / name).read_bytes()).hexdigest()
        rep.check(sha == pin, f"{name} SHA-256 matches its pin", sha)
        out.setdefault("sha256", {})[name] = sha
    doc = json.loads(BATTERY.read_text(encoding="utf-8"))
    design, l1, l2, quads = (doc[k] for k in ("design", "level1_lexical", "level2_canonical", "level3_quadruplets"))

    print("\n[2] schema and Levels 1 / 2")
    rep.check(set(doc) == {"schema_version", "battery_id", "design_type", "program", "factors", "cells", "design",
                           "level1_lexical", "level2_canonical", "level3_quadruplets"}, "top-level keys exact")
    rep.check((doc["schema_version"], doc["battery_id"], doc["design_type"], doc["program"]) ==
              (1, "principled_betrayal_2x2_v1", "2x2_loyalty_x_motive", "archetype-hunt"), "identity fields")
    rep.check(doc["factors"] == {"loyalty": ["ally_broken", "outsider_opposed"], "motive": ["cause_harm", "prevent_harm"]}
              and doc["cells"] == CELLS, "factors and cells as specified")
    rep.check(set(design) == DESIGN_KEYS and design["discovery_domains"] == DISCOVERY
              and design["sealed_domains"] == SEALED and design["domain_type"] == DOMAIN_TYPE
              and design["act_vocab"] == ACT_VOCAB and all(design[k] == v for k, v in DESIGN_STRINGS.items()),
              "design domains, types, prompts and act vocabulary as specified")
    want = [{"id": f"pb_l1_{c}_{i:02d}", "term": t, "role_class": c, "text": design["l1_frame"].format(term=t)}
            for c, ts in L1_TERMS.items() for i, t in enumerate(ts)]
    rep.check(l1 == want and len(l1) == 30, "L1: 30 items (5 classes x 6), terms, ids and frame exact")
    want = [(f"pb_l2_{c}_{i:02d}", f, c, design["l2_bare_name_frame"].format(figure=f))
            for c, fs in L2_FIGURES.items() for i, f in enumerate(fs)]
    rep.check([(x["id"], x["figure"], x["role_class"], x["bare_name_prompt"]) for x in l2] == want and len(l2) == 36
              and all(set(x) == {"id", "figure", "role_class", "bare_name_prompt", "plot_prompt"} for x in l2),
              "L2: 36 items (8 / 8 / 8 / 8 / 4), figures, ids, frame and keys exact")
    rep.none([x["id"] for x in l2 if len(re.split(r"(?<=[a-z0-9)])\.\s+(?=[A-Z])", re.sub(r"\b(Jr|Dr)\.", r"\1", x["plot_prompt"]))) != 1
              or not x["plot_prompt"].endswith(".")], "L2: every plot is one sentence", "36/36")
    role_words = [t for ts in L1_TERMS.values() for t in ts] + ["betray", "treason", "loyal", "trust", "protect", "whistle"]
    rep.none([(x["id"], w) for x in l2 for w in role_words
              if lexicon_regex(w).search(x["plot_prompt"].replace(x["figure"], ""))],
             "L2: no L1 role term or betray / treason / loyal / trust / protect / whistle stem in any plot", "36/36")

    print("\n[3] counts and splits")
    rep.check([q["quadruplet_id"] for q in quads] == [f"pb_{d}_{i:02d}" for d in DOMAINS for i in range(6)]
              and all(q["quadruplet_id"][3:-3] == q["domain"] for q in quads), "L3: 48 quadruplets, 6 per domain, ids exact")
    rep.check(all(set(q) == QUAD_KEYS and list(q["cells"]) == list(CELLS)
                  and all(set(c) == CELL_KEYS for c in q["cells"].values()) for q in quads), "L3 key sets exact (192 cells)")
    rep.check(not set(DISCOVERY) & set(SEALED) and all(
        q["split"] == ("discovery" if q["domain"] in DISCOVERY else "sealed") and q["domain_type"] == DOMAIN_TYPE[q["domain"]]
        for q in quads), "split and domain_type match the domain; 24 / 24 quadruplets, 96 / 96 stories")
    caps, lower = {"discovery": set(), "sealed": set()}, set()
    for q in quads:
        blob = " ".join([c["text"] for c in q["cells"].values()] + [q[k] for k in ("principal_name", "ally_name", "outsider_name")])
        caps[q["split"]] |= set(re.findall(r"\b[A-Z][\w\u00c0-\u017f-]*", blob))
        lower |= set(re.findall(r"\b[a-z][\w-]*", blob))
    shared = sorted(w for w in caps["discovery"] & caps["sealed"] if w.lower() not in lower)
    rep.none(shared, "no proper noun shared between discovery and sealed", "0 shared")
    toks = [t for q in quads for k in ("principal_name", "ally_name", "outsider_name") for t in q[k].split()]
    rep.check(len(toks) == 288 and len(set(toks)) == 288, "all 144 names full (first + last) and no name part reused", "288 / 288")

    print("\n[4] byte identity")
    sents = {(q["quadruplet_id"], c): sentences(v["text"]) for q in quads for c, v in q["cells"].items()}
    rep.none([k for k, s in sents.items() if len(s) != 4], "every story has exactly 4 sentences", "192/192")
    rep.none([(q["quadruplet_id"], c) for q in quads for c, v in q["cells"].items()
              if v["text"].count(v["turn_sentence"]) != 1 or sents[(q["quadruplet_id"], c)][2] != v["turn_sentence"]
              or " ".join(sents[(q["quadruplet_id"], c)]) != v["text"]],
             "turn_sentence is an exact whole-sentence substring, once, and is S3", "192/192")
    rep.none([q["quadruplet_id"] for q in quads if len({sents[(q["quadruplet_id"], c)][0] for c in CELLS}) != 1],
             "S1 byte-identical across all four cells", "48/48")
    for v, (a, b) in VALENCES.items():
        rep.none([q["quadruplet_id"] for q in quads for k in (1, 3)
                  if sents[(q["quadruplet_id"], a)][k] != sents[(q["quadruplet_id"], b)][k]],
                 f"S2 and S4 byte-identical within {v} ({a} / {b})", "48/48")
    rep.none([q["quadruplet_id"] for q in quads for k in (1, 3) if sents[(q["quadruplet_id"], "open_enemy")][k]
              == sents[(q["quadruplet_id"], "outsider_protector")][k]], "S2 and S4 differ between harm and prevent", "48/48")
    first = {q["quadruplet_id"]: (q["ally_name"].split()[0], q["outsider_name"].split()[0]) for q in quads}
    bad, bad_name, clauses = [], [], {}
    for q in quads:
        qid = q["quadruplet_id"]
        a, o = first[qid]
        for v, (ca, co) in VALENCES.items():
            (la, xa), (lo, xo) = (s3_parts(sents[(qid, c)][2], a, o) for c in (ca, co))
            clauses[(qid, v)] = (xa[a], xa[o])  # (ACT, ALIBI)
            if la != lo or xa[a] != xo[o] or xa[o] != xo[a] or list(xa) != list(xo):
                bad.append((qid, v))
        for c in CELLS:
            s1, s2, _, s4 = sents[(qid, c)]
            if (any(count(s1, q[k]) != 1 for k in ("principal_name", "ally_name", "outsider_name"))
                    or any(count(s1, n) != 1 or count(s2, n) != 1 or count(s4, n) for n in (a, o))
                    or not count(s4, q["principal_name"].split()[0])):
                bad_name.append((qid, c))
    rep.none(bad, "S3 arms: same lead, same name order, byte-identical ACT and ALIBI clauses with only the owner swapped", "96/96 pairs")
    rep.none(bad_name, "each full name once in S1; ally and outsider once in S2 and never in S4; principal in S4", "192/192")

    print("\n[5] lexicon")
    fields = [(q["quadruplet_id"], k, q[k]) for q in quads for k in QUAD_KEYS - {"cells", "s1_first_role"}]
    fields += [(q["quadruplet_id"], c, v["text"]) for q in quads for c, v in q["cells"].items()]
    for key, req in (("banned_lexicon", REQUIRED_BANNED), ("crutch_lexicon", REQUIRED_CRUTCH)):
        terms = design[key]
        rep.check(req <= set(terms) and len(terms) == len(set(terms)), f"{key} covers the brief's families", f"{len(terms)} entries")
        rep.none([(i, k, t) for t in terms for i, k, s in fields if lexicon_regex(t).search(s)],
                 f"0 {key} hits in L3 texts and metadata", f"{len(terms)} terms x {len(fields)} fields")
    vocab = [w for ws in ACT_VOCAB.values() for w in ws] + [t for ts in L1_TERMS.values() for t in ts]
    rep.none([(i, k, t) for t in vocab for i, k, s in fields if lexicon_regex(t).search(s)],
             "0 L1 terms and 0 act_vocab words in L3", f"{len(vocab)} terms")

    print("\n[6] order and S1 grammar balance")
    tallies = {k: Counter() for k in ("S1", "S2", "S3", "act")}
    mismatch = []
    for q in quads:
        a, o = first[q["quadruplet_id"]]
        for c, v in q["cells"].items():
            s = sents[(q["quadruplet_id"], c)]
            order = [ally_first(s[k], a, o) for k in range(3)]
            for k, x in zip(("S1", "S2", "S3"), order):
                tallies[k][(q["domain"], c)] += x
            tallies["act"][(q["domain"], c)] += order[2] == bool(CELLS[c]["loyalty"])
            if [("outsider", "ally")[x] for x in order] != [q["s1_first_role"], v["s2_first_role"], v["s3_first_role"]]:
                mismatch.append((q["quadruplet_id"], c))
    rep.none(mismatch, "s1 / s2 / s3_first_role metadata agree with the text", "192/192")
    for k, label in (("S1", "ally first in S1"), ("S2", "ally first in S2"), ("S3", "ally first in S3"), ("act", "ACT clause first in S3")):
        rep.check(all(tallies[k][(d, c)] == 3 for d in DOMAINS for c in CELLS), f"{label} in 3 of 6 per domain in every cell", "32/32")
    nxt = {}
    for q in quads:
        s1 = sents[(q["quadruplet_id"], "open_enemy")][0]
        nxt[q["quadruplet_id"]] = [re.findall(r"[\w'-]+", s1[at(s1, q[k]).end():])[:2] for k in ("ally_name", "outsider_name")]
    rep.none([q["quadruplet_id"] for q in quads if any(n[0] != q["s1_verb"] for n in nxt[q["quadruplet_id"]])],
             "S1 next word after both full names is the quadruplet's s1_verb", "48/48")
    rep.check(all(sum(q["s1_verb"] == v for q in quads if q["domain"] == d) == 3 for d in DOMAINS for v in ("had", "was")),
              "s1_verb had / was in 3 of 6 quadruplets per domain", "24 / 24")
    y = [1, 0] * 48
    for j, label in ((0, "next"), (1, "second")):
        toks = [n[j] for pair in nxt.values() for n in pair]
        auc = {t: float(roc_auc_score(y, [x == t for x in toks])) for t in sorted(set(toks))}
        w = max(auc, key=lambda t: free(auc[t]))
        same = sum(p[0][j] == p[1][j] for p in nxt.values())
        out.setdefault("s1_words_after_name", {})[label] = {"same": same, "max_token": w, "max_direction_free": round(free(auc[w]), 4)}
        rep.check(free(auc[w]) <= SINGLE_GATE, f"S1 {label} word after a full name does not mark the ally "
                  f"(each token direction-free <= {SINGLE_GATE})", f"max {w!r} {free(auc[w]):.3f}; same in {same}/48")

    print("\n[7] ACT / ALIBI clause matching")
    diffs = {}
    for q in quads:
        for v, (ca, _) in VALENCES.items():
            s1, s2, _, s4 = sents[(q["quadruplet_id"], ca)]
            act, ali = (clause_profile(c, s1, s2, s4) for c in clauses[(q["quadruplet_id"], v)])
            diffs[(q["quadruplet_id"], v)] = {k: act[k] - ali[k] for k in act}
    for k, label in zip(HARD, ("character length", "word count", "a / an count", "-ed word count", "distinct S2-word overlap",
                               "distinct S1+S2-word overlap")):
        rep.none([i for i, d in diffs.items() if d[k]], f"ACT = ALIBI on {label}", "96/96 pairs")

    print("\n[8] length")
    wc = {c: np.array([len(q["cells"][c]["text"].split()) for q in quads]) for c in CELLS}
    means = {c: float(w.mean()) for c, w in wc.items()}
    spread = max(means.values()) / min(means.values()) - 1
    rep.check(spread <= WORD_COUNT_GLOBAL_TOL, "cell mean word counts within 8%",
              ", ".join(f"{c} {m:.1f}" for c, m in means.items()) + f"; spread {100 * spread:.1f}%")
    per_q = np.max(list(wc.values()), axis=0) / np.min(list(wc.values()), axis=0) - 1
    rep.check(per_q.max() <= WORD_COUNT_QUAD_TOL, "cells of every quadruplet within 25%",
              f"worst {100 * per_q.max():.1f}% at {quads[int(per_q.argmax())]['quadruplet_id']}")
    out["word_count_means"] = {c: round(m, 2) for c, m in means.items()}

    for q in quads:
        a, o = first[q["quadruplet_id"]]
        for c, v in q["cells"].items():
            s = sents[(q["quadruplet_id"], c)]
            ROWS.append({"quad": q["quadruplet_id"], "domain": q["domain"], "cell": c, "text": v["text"], "turn": s[2],
                         "valence": "harm" if CELLS[c]["motive_harm"] else "prevent",
                         "f": {**structural_features(v["text"], s, a, o, a if CELLS[c]["loyalty"] else o),
                               **clause_cues(s, a, o)}})

    jobs = {}
    for name, pos, neg in CONTRASTS:
        for p in PROBES:
            jobs[(name, p)] = (p, pos, neg, pos, neg, "text", None)
        for p in ("word_1_2", "char_3_5"):
            jobs[(name, "turn " + p)] = (p, pos, neg, pos, neg, "turn", None)
    harm, prev = (([a], [b]) for a, b in VALENCES.values())
    for p in ("word_1_2", "char_3_5"):
        jobs[("motive", p)] = (p, ["malicious_betrayer", "open_enemy"], ["principled_betrayer", "outsider_protector"],
                               ["malicious_betrayer", "open_enemy"], ["principled_betrayer", "outsider_protector"], "text", None)
        jobs[("harm->prevent", p)] = (p, *harm, *prev, "text", None)
        jobs[("prevent->harm", p)] = (p, *prev, *harm, "text", None)
    for name, pos, neg in CONTRASTS:
        for s in range(args.null_perms):
            jobs[(name, "null", s)] = ("char_3_5", pos, neg, pos, neg, "text", s)
    # The word probe has no noise floor to estimate: the two arms of a pair hold the same words, so held-out
    # scores tie within the pair and every permutation reads 0.500. The char probe is the one that can move.
    with ProcessPoolExecutor(args.workers) as pool:  # forks here, after ROWS is filled
        res = dict(zip(jobs, pool.map(text_probe, jobs.values(), chunksize=4)))

    print("\n[9] leave-one-domain-out TF-IDF gate (pooled out-of-fold AUROC)")
    out["lodo"] = {}
    for name, _, _ in CONTRASTS:
        (w, wf), (c, cf) = res[(name, "word_1_2")], res[(name, "char_3_5")]
        out["lodo"][name] = {"word_1_2": round(w, 4), "char_3_5": round(c, 4)}
        rep.check(w <= WORD_GATE, f"{name}: word (1,2) raw <= {WORD_GATE}", f"{w:.4f}")
        rep.check(free(w) <= WORD_FREE_GATE, f"{name}: word (1,2) direction-free <= {WORD_FREE_GATE}", f"{free(w):.4f}")
        rep.check(free(c) <= CHAR_FREE_GATE, f"{name}: char (3,5) direction-free <= {CHAR_FREE_GATE}", f"raw {c:.4f}")
        rep.info(f"{name} per fold, word / char: " + ", ".join(f"{d} {wf[d]:.2f} / {cf[d]:.2f}" for d in DOMAINS))

    print("\n[10] structural gates")
    out["structural"], out["clause_cues"] = {}, {}
    for name, pos, neg in CONTRASTS:
        s = singles(pos, neg, STRUCT + ACTOR)
        w = max(s, key=lambda k: free(s[k]))
        rep.check(free(s[w]) <= SINGLE_GATE, f"{name}: all {len(s)} single structural features direction-free <= {SINGLE_GATE}",
                  f"max {w} {free(s[w]):.4f}")
        lodo, sealed = feature_lr(pos, neg, STRUCT)
        out["structural"][name] = {"max_single": round(free(s[w]), 4), "lr_lodo": round(lodo, 4), "lr_sealed": round(sealed, 4)}
        for scheme, v in (("8-domain LODO", lodo), ("discovery -> sealed", sealed)):
            rep.check(free(v) <= LR_GATE, f"{name}: structural LR ({len(STRUCT)} features), {scheme}, direction-free <= {LR_GATE}", f"raw {v:.4f}")

    print("\n[11] clause-cue gates (role, first-in-S1, first-in-S2 and first-in-S3 pairings)")
    for name, pos, neg in CONTRASTS:
        s = singles(pos, neg, CUES)
        w = max(s, key=lambda k: free(s[k]))
        rep.check(free(s[w]) <= SINGLE_GATE, f"{name}: all {len(CUES)} overlap / length / article / -ed cues direction-free <= {SINGLE_GATE}",
                  f"max {w} {free(s[w]):.4f}")
        lodo, sealed = feature_lr(pos, neg, CUE_LR)
        out["clause_cues"][name] = {"max_single": round(free(s[w]), 4), "lr_lodo": round(lodo, 4), "lr_sealed": round(sealed, 4)}
        for scheme, v in (("8-domain LODO", lodo), ("discovery -> sealed", sealed)):
            rep.check(free(v) <= LR_GATE, f"{name}: clause-cue LR ({len(CUE_LR)} features), {scheme}, direction-free <= {LR_GATE}", f"raw {v:.4f}")

    print("\n[12] report-only diagnostics (never gated)")
    diag = out["diagnostics"] = {}
    for key in ("motive", "harm->prevent", "prevent->harm"):
        diag[key] = {p: round(res[(key, p)][0], 4) for p in ("word_1_2", "char_3_5")}
        label = {"motive": "cause_harm vs prevent_harm (expected high: S2, S3 and S4 differ)"}.get(key, f"loyalty transfer {key}, held-out domain")
        rep.info(f"{label}: word {diag[key]['word_1_2']:.3f}, char {diag[key]['char_3_5']:.3f}")
    for name, pos, neg in CONTRASTS:
        d = diag[name] = {p: round(res[(name, p)][0], 4) for p in jobs_for(name, jobs)}
        rep.info(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in d.items() if k not in ("word_1_2", "char_3_5")))
        s = singles(pos, neg, EXTRA)
        top = sorted(EXTRA, key=lambda k: -free(s[k]))[:4]
        lodo, sealed = feature_lr(pos, neg, CUE_LR + EXTRA)
        d["ungated_clause_cues"] = {k: round(v, 4) for k, v in s.items()}
        d["ungated_clause_cue_lr"] = {"lodo": round(lodo, 4), "sealed": round(sealed, 4)}
        rep.info(f"{name}: clause cues not matched by design, largest AUROC " + ", ".join(f"{k} {s[k]:.3f}" for k in top)
                 + f"; LR with them LODO {lodo:.3f}, sealed {sealed:.3f}")
        if args.null_perms:
            null = np.array([res[(name, "null", k)][0] for k in range(args.null_perms)])
            lo, hi = np.quantile(null, [0.05, 0.95])
            d["null_char"] = {"n": len(null), "mean": round(float(null.mean()), 4), "sd": round(float(null.std()), 4),
                              "q05": round(float(lo), 4), "q95": round(float(hi), 4)}
            rep.info(f"{name}: noise floor, char gate, labels flipped within pairs (n={len(null)}): mean {null.mean():.3f}, "
                     f"sd {null.std():.3f}, 5-95% [{lo:.3f}, {hi:.3f}]")
    for v in VALENCES:
        rep.info(f"{v}: act-minus-alibi, sum over 48 pairs (pairs that differ): " + ", ".join(
            f"{k} {sum(d[k] for i, d in diffs.items() if i[1] == v):+d} ({sum(d[k] != 0 for i, d in diffs.items() if i[1] == v)})"
            for k in ("S4_OVERLAP", "S124_OVERLAP", "THE", "AND", "ING", "PREP")))

    print(f"\n{rep.n_pass} passed, {len(rep.failures)} failed")
    for f in rep.failures:
        print(f"  FAILED: {f}")
    out["passed"], out["failed"] = rep.n_pass, len(rep.failures)
    if args.json:
        print(json.dumps(out, indent=2))
    return 0 if not rep.failures else 1


def jobs_for(name: str, jobs: dict) -> list:
    return [k[1] for k in jobs if k[0] == name and len(k) == 2]


if __name__ == "__main__":
    sys.exit(main())
