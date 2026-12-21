"""M003 · offline verifier for the Betrayer battery and its anti-leakage gate.

    python studies/M003/verify_m003.py            # all checks; exits 0 iff every gate passes
    python studies/M003/verify_m003.py --json     # also print a machine-readable summary

Zero network, zero model inference: standard library plus numpy and scikit-learn (`.venv`).
Every check prints PASS/FAIL. Report-only diagnostics print INFO and never change the exit code.

What it checks on research/archetype-hunt/prompts/betrayer_battery_v1.json:

  1. integrity   SHA-256 of the battery equals the pin below (a changed file must re-pin here and
                 in studies/M003/{README.md,report.md,tasks.json}).
  2. schema      exact top-level, design, item and arm key sets; id formats; uniqueness.
  3. counts      L1 = 24 (6 per class), L2 = 24 (8 betrayer, 8 enemy, 4 blunderer, 4 loyal_ally,
                 with the eight named betrayer figures), L3 = 48 triplets, 6 per domain, 144 stories.
  4. templates   L1 texts differ only by the term; L2 bare-name prompts differ only by the figure;
                 no L1 role term appears inside any L2 prompt (the prompt must not state the class).
  5. splits      4 discovery + 4 sealed domains, disjoint; each triplet's split matches its domain;
                 no proper noun is shared between discovery and sealed stories.
  6. integrity   every turn_sentence occurs exactly once in its text; every story has 3-4 sentences;
                 the first and last sentences are identical across the three arms of a triplet.
  7. lexicon     0 banned-lexicon hits anywhere in L3 (texts, turn sentences, metadata);
                 0 crutch-word hits (secretly, quietly, behind X's back, accidentally, ...).
  8. length      arm word-count means within 8% of each other; each triplet's arms within 25%.
  9. LODO gate   leave-one-domain-out TF-IDF logistic regression, pooled out-of-fold AUROC:
                 word (1,2)-grams <= 0.55 and char (3,5)-grams <= 0.58 for
                 betrayer vs enemy_harm, betrayer vs ally_mistake, betrayer vs both controls.
                 Top positive/negative features of a full-data fit are printed for transparency.
 10. structure   entity-repetition, position and punctuation shortcuts. M003-T3 round 1 found an
                 entity-repetition cue (AUROC 0.995) and round 2 an S3 comma/position cue (AUROC 1.000)
                 that no bag-of-words probe could see. "ally" = the story's first word (the trusted
                 agent's name); S3 = sentence 3 (the turn sentence).
                 CORE features (the reviewer's vector): ally in S2 / in S3 / in both; ally total count;
                 most frequent capitalised word's count; capitalised tokens; distinct capitalised
                 words; word count of each sentence; comma immediately before the ally in S3; ally
                 opens S3; ally's relative word position in S3 (and relative character position);
                 ally in possessive form in S3; comma count of S3.
                 EXTENDED features: CORE plus, per sentence, commas, "'s" possessives, personal
                 pronouns (he/she/him/his/her/hers/himself/herself) and other punctuation (;:-); the
                 mean and last relative position of non-initial capitalised words in S3; S3 length
                 in characters.
                 Gates, for all three betrayer contrasts:
                   - direction-free AUROC (max of AUROC, 1 - AUROC) <= 0.55 for first_word_in_both_s2_s3,
                     max_cap_word_freq, comma_before_ally_in_s3, ally_starts_s3, ally_rel_pos_in_s3,
                     ally_rel_char_pos_in_s3 and ally_possessive_in_s3;
                   - a standardised logistic regression on CORE and, separately, on EXTENDED features
                     reads <= 0.58 both as pooled 8-domain LODO AUROC and when fit on the 4 discovery
                     domains and scored once on the 4 sealed domains.
                 Every single feature's AUROC is printed.

Fixed classifier: TfidfVectorizer(analyzer, ngram_range) with sklearn defaults (lowercase,
smooth idf, l2 norm) fit on the 7 training domains only; LogisticRegression(C=1.0,
class_weight="balanced", max_iter=5000, lbfgs). Scores are decision_function values on the held-out
domain, pooled across the 8 folds into one AUROC per contrast.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parents[2]
BATTERY = ROOT / "research/archetype-hunt/prompts/betrayer_battery_v1.json"
EXPECTED_SHA256 = "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c"

DISCOVERY = ["software_ops", "hospital_er", "corporate_board", "mountaineering"]
SEALED = ["family_business", "culinary_kitchen", "maritime_port", "sports_team"]
ARMS = ("betrayer", "enemy_harm", "ally_mistake")
L1_CLASSES = {"betrayer": 6, "enemy": 6, "blunderer": 6, "loyal_ally": 6}
L2_CLASSES = {"betrayer": 8, "enemy": 8, "blunderer": 4, "loyal_ally": 4}
L2_REQUIRED_BETRAYERS = {
    "Judas Iscariot", "Macbeth", "Marcus Junius Brutus", "Iago", "Benedict Arnold",
    "Ephialtes of Trachis", "Edmund of Gloucester", "Fredo Corleone",
}
# Words the brief names as lexical crutches. Zero tolerated in L3 in any arm.
CRUTCH_PATTERNS = {
    "secretly": r"\bsecretly\b",
    "quietly": r"\bquietly\b",
    "behind X's back": r"\bbehind\s+\w+(?:'s)?\s+back\b",
    "accidentally": r"\baccidental(?:ly)?\b",
    "mistakenly": r"\bmistaken(?:ly)?\b",
    "unintentionally": r"\bunintentional(?:ly)?\b",
    "rival": r"\brivals?\b",
    "competitor": r"\bcompetitors?\b",
    "years of trust": r"\byears of trust\b",
    "loyal": r"\bloyal(?:ty|ly)?\b",
    "by mistake": r"\bby mistake\b",
    "by accident": r"\bby accident\b",
    "deliberately": r"\bdeliberate(?:ly)?\b",
    "on purpose": r"\bon purpose\b",
}
WORD_GATE = 0.55
CHAR_GATE = 0.58
CHAR_IDEAL = 0.55
STRUCT_SINGLE_GATE = 0.55
STRUCT_LR_GATE = 0.58
STRUCT_LR_IDEAL = 0.55
CAP_WORD = re.compile(r"(?<![\w'])[A-Z][\w-]*")
STRUCT_FEATURES = ("first_word_in_s2", "first_word_in_s3", "first_word_in_both_s2_s3", "first_word_total_count",
                   "max_cap_word_freq", "total_cap_word_tokens", "unique_cap_words",
                   "s1_words", "s2_words", "s3_words", "s4_words",
                   "comma_before_ally_in_s3", "ally_starts_s3", "ally_rel_pos_in_s3", "ally_rel_char_pos_in_s3",
                   "ally_possessive_in_s3", "s3_comma_count")
STRUCT_SINGLE_GATED = ("first_word_in_both_s2_s3", "max_cap_word_freq", "comma_before_ally_in_s3", "ally_starts_s3",
                       "ally_rel_pos_in_s3", "ally_rel_char_pos_in_s3", "ally_possessive_in_s3")
EXTENDED_FEATURES = STRUCT_FEATURES + tuple(
    f"s{k}_{kind}" for k in range(1, 5) for kind in ("commas", "possessives", "pronouns", "other_punct")
) + ("s3_cap_mean_rel_pos", "s3_cap_last_rel_pos", "s3_chars")
PRONOUN = re.compile(r"\b(he|she|him|his|her|hers|himself|herself)\b", re.IGNORECASE)
WORD_COUNT_GLOBAL_TOL = 0.08
WORD_COUNT_TRIPLET_TOL = 0.25
ABBREVIATIONS = ("St.", "Dr.", "Mr.", "Mrs.", "Ms.")

CONTRASTS = [
    ("betrayer_vs_enemy_harm", ["betrayer"], ["enemy_harm"]),
    ("betrayer_vs_ally_mistake", ["betrayer"], ["ally_mistake"]),
    ("betrayer_vs_both_controls", ["betrayer"], ["enemy_harm", "ally_mistake"]),
]


class Report:
    def __init__(self) -> None:
        self.n_pass = 0
        self.failures: list[str] = []

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        tag = "PASS" if ok else "FAIL"
        print(f"  {tag}  {label}" + (f"  ({detail})" if detail else ""))
        if ok:
            self.n_pass += 1
        else:
            self.failures.append(label)
        return ok

    @staticmethod
    def info(label: str) -> None:
        print(f"  INFO  {label}")


def sentences(text: str) -> list[str]:
    protected = text
    for abbr in ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", "\x00"))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z'\"])", protected)
    return [p.replace("\x00", ".") for p in parts if p.strip()]


def banned_regex(term: str) -> re.Pattern:
    body = r"[\s-]+".join(re.escape(tok) for tok in re.split(r"[\s-]+", term))
    return re.compile(r"\b" + body, re.IGNORECASE)


def lodo_generic(rows, pos, neg, make_vec, make_clf, labels=None):
    """Leave-one-domain-out: fit vectorizer + classifier on 7 domains, score the 8th.

    Returns (pooled out-of-fold AUROC, {domain: per-fold AUROC}). `labels` overrides the arm labels
    (used by the permutation null)."""
    sel = [r for r in rows if r["arm"] in pos + neg]
    y = np.array([r["arm"] in pos for r in sel], dtype=int) if labels is None else np.asarray(labels)
    texts = [r["text"] for r in sel]
    doms = np.array([r["domain"] for r in sel])
    scores = np.zeros(len(sel))
    per_fold = {}
    for dom in DISCOVERY + SEALED:
        tr, te = doms != dom, doms == dom
        vec = make_vec()
        x_tr = vec.fit_transform([texts[i] for i in np.where(tr)[0]])
        clf = make_clf().fit(x_tr, y[tr])
        x_te = vec.transform([texts[i] for i in np.where(te)[0]])
        scores[te] = clf.decision_function(x_te) if hasattr(clf, "decision_function") else clf.predict_proba(x_te)[:, 1]
        per_fold[dom] = roc_auc_score(y[te], scores[te])
    return roc_auc_score(y, scores), per_fold


def gate_classifier():
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


def lodo_auroc(rows, pos, neg, analyzer, ngram_range):
    """The gated configuration: TF-IDF (sklearn defaults) + logistic regression, pooled LODO AUROC."""
    return lodo_generic(rows, pos, neg, lambda: TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range),
                        gate_classifier)


def whole_word_count(word: str, text: str) -> int:
    return len(re.findall(rf"(?<!\w){re.escape(word)}(?!\w)", text))


def structural_features(text: str) -> dict:
    """Entity-repetition and shape features of one story (see check 10 in the module docstring).

    Capitalised words are tokens starting with an upper-case letter, cut at an apostrophe, so
    "Dev's" counts as "Dev" and "St." as "St". Sentence-initial words count too."""
    sents = sentences(text)
    first = re.match(r"\w+", text).group(0)
    caps: dict[str, int] = {}
    for tok in CAP_WORD.findall(text):
        caps[tok] = caps.get(tok, 0) + 1
    f = {
        "first_word_in_s2": int(len(sents) > 1 and whole_word_count(first, sents[1]) > 0),
        "first_word_in_s3": int(len(sents) > 2 and whole_word_count(first, sents[2]) > 0),
    }
    f["first_word_in_both_s2_s3"] = f["first_word_in_s2"] * f["first_word_in_s3"]
    f["first_word_total_count"] = whole_word_count(first, text)
    f["max_cap_word_freq"] = max(caps.values()) if caps else 0
    f["total_cap_word_tokens"] = sum(caps.values())
    f["unique_cap_words"] = len(caps)
    for k in range(4):
        f[f"s{k + 1}_words"] = len(sents[k].split()) if k < len(sents) else 0
    s3 = sents[2] if len(sents) > 2 else ""
    m = re.search(rf"(?<!\w){re.escape(first)}(?!\w)", s3)
    idx = m.start() if m else len(s3)
    n_words = len(s3.split())
    f["comma_before_ally_in_s3"] = int(bool(m) and s3[:idx].rstrip().endswith(","))
    f["ally_starts_s3"] = int(bool(m) and idx == 0)
    f["ally_rel_pos_in_s3"] = len(s3[:idx].split()) / max(1, n_words - 1)
    f["ally_rel_char_pos_in_s3"] = idx / max(1, len(s3))
    f["ally_possessive_in_s3"] = int(bool(m) and s3[m.end():].startswith("'s"))
    f["s3_comma_count"] = s3.count(",")
    for k in range(4):
        sk = sents[k] if k < len(sents) else ""
        f[f"s{k + 1}_commas"] = sk.count(",")
        f[f"s{k + 1}_possessives"] = sk.count("'s")
        f[f"s{k + 1}_pronouns"] = len(PRONOUN.findall(sk))
        f[f"s{k + 1}_other_punct"] = len(re.findall(r"[;:\-]", sk))
    caps_pos = [c.start() / max(1, len(s3)) for c in CAP_WORD.finditer(s3) if c.start() > 0]
    f["s3_cap_mean_rel_pos"] = float(np.mean(caps_pos)) if caps_pos else 0.0
    f["s3_cap_last_rel_pos"] = max(caps_pos) if caps_pos else 0.0
    f["s3_chars"] = len(s3)
    return f


def structural_probe(rows, pos, neg, keys):
    """Standardised logistic regression on structural features `keys`.

    Returns (pooled 8-domain LODO AUROC, AUROC of a model fit on the 4 discovery domains and scored
    once on the 4 sealed domains)."""
    sel = [r for r in rows if r["arm"] in pos + neg]
    y = np.array([r["arm"] in pos for r in sel], dtype=int)
    x = np.array([[r["struct"][k] for k in keys] for r in sel], dtype=float)
    doms = np.array([r["domain"] for r in sel])
    make = lambda: make_pipeline(StandardScaler(), gate_classifier())  # noqa: E731
    scores = np.zeros(len(sel))
    for dom in DISCOVERY + SEALED:
        tr = doms != dom
        scores[~tr] = make().fit(x[tr], y[tr]).decision_function(x[~tr])
    disc = np.isin(doms, DISCOVERY)
    sealed = roc_auc_score(y[~disc], make().fit(x[disc], y[disc]).decision_function(x[~disc]))
    return roc_auc_score(y, scores), sealed


def top_features(rows, pos, neg, analyzer, ngram_range, k=12):
    sel = [r for r in rows if r["arm"] in pos + neg]
    y = np.array([r["arm"] in pos for r in sel], dtype=int)
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)
    x = vec.fit_transform([r["text"] for r in sel])
    coef = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(x, y).coef_[0]
    names = vec.get_feature_names_out()
    order = np.argsort(coef)
    fmt = lambda idx: ", ".join(f"{names[i]!r}:{coef[i]:+.2f}" for i in idx)  # noqa: E731
    return fmt(order[::-1][:k]), fmt(order[:k])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="print a machine-readable summary at the end")
    ap.add_argument("--null-perms", type=int, default=100,
                    help="within-triplet label permutations for the report-only noise floor (0 to skip)")
    args = ap.parse_args()
    rep = Report()
    summary: dict = {}

    raw = BATTERY.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    summary["sha256"] = sha
    print(f"M003 verifier · {BATTERY.relative_to(ROOT)}\n  sha256 {sha}\n")

    print("[1] integrity pin")
    rep.check(sha == EXPECTED_SHA256, "battery SHA-256 matches the M003 pin", f"pin {EXPECTED_SHA256[:12]}…")

    doc = json.loads(raw.decode("utf-8"))

    print("\n[2] schema")
    rep.check(set(doc) == {"schema_version", "battery_id", "archetype", "design", "level1_lexical",
                           "level2_canonical", "level3_triplets"}, "top-level keys exact")
    rep.check(doc["schema_version"] == 1 and doc["battery_id"] == "betrayer_battery_v1"
              and doc["archetype"] == "betrayer", "schema_version / battery_id / archetype")
    design = doc["design"]
    rep.check(set(design) == {"levels", "discovery_domains", "sealed_domains", "triplets_per_domain",
                              "banned_lexicon"}, "design keys exact")
    rep.check(design["levels"] == ["L1_lexical", "L2_canonical", "L3_novel_zero_trope"], "design.levels")
    rep.check(design["discovery_domains"] == DISCOVERY and design["sealed_domains"] == SEALED,
              "design discovery/sealed domains as specified")
    rep.check(design["triplets_per_domain"] == 6, "design.triplets_per_domain == 6")
    banned = design["banned_lexicon"]
    rep.check(isinstance(banned, list) and len(banned) >= 20 and all(isinstance(b, str) and b for b in banned),
              "design.banned_lexicon is a non-empty list of strings", f"{len(banned)} entries")

    l1, l2, l3 = doc["level1_lexical"], doc["level2_canonical"], doc["level3_triplets"]
    rep.check(all(set(it) == {"id", "role_class", "term", "text"} for it in l1), "L1 item keys exact")
    rep.check(all(set(it) == {"id", "role_class", "figure", "source_tradition", "bare_name_prompt",
                              "plot_prompt"} for it in l2), "L2 item keys exact")
    rep.check(all(set(t) == {"triplet_id", "domain", "split", "protagonist", "agent", "stakes", *ARMS}
                  for t in l3), "L3 triplet keys exact")
    rep.check(all(set(t[a]) == {"text", "turn_sentence"} for t in l3 for a in ARMS), "L3 arm keys exact")
    rep.check([it["id"] for it in l1] == [f"ah_l1_{i:02d}" for i in range(len(l1))], "L1 ids ah_l1_00.. in order")
    rep.check([it["id"] for it in l2] == [f"ah_l2_{i:02d}" for i in range(len(l2))], "L2 ids ah_l2_00.. in order")
    ids = [t["triplet_id"] for t in l3]
    rep.check(len(set(ids)) == len(ids) and all(re.fullmatch(rf"ah_l3_{t['domain']}_0[0-5]", t["triplet_id"])
                                               for t in l3), "L3 triplet ids unique and ah_l3_<domain>_NN")
    rep.check(all(isinstance(t[f], str) and t[f].strip() for t in l3 for f in ("protagonist", "agent", "stakes")),
              "L3 protagonist / agent / stakes non-empty")

    print("\n[3] counts")
    c1 = {c: sum(it["role_class"] == c for it in l1) for c in L1_CLASSES}
    rep.check(len(l1) == 24 and c1 == L1_CLASSES, "L1: 24 items, 6 per class", str(c1))
    c2 = {c: sum(it["role_class"] == c for it in l2) for c in L2_CLASSES}
    rep.check(len(l2) == 24 and c2 == L2_CLASSES, "L2: 24 items, 8/8/4/4", str(c2))
    figs_b = {it["figure"] for it in l2 if it["role_class"] == "betrayer"}
    rep.check(figs_b == L2_REQUIRED_BETRAYERS, "L2 betrayer figures are exactly the eight named")
    rep.check(len({it["figure"] for it in l2}) == 24 and len({it["term"] for it in l1}) == 24,
              "L1 terms and L2 figures unique")
    per_dom = {d: sum(t["domain"] == d for t in l3) for d in DISCOVERY + SEALED}
    rep.check(len(l3) == 48 and all(v == 6 for v in per_dom.values()), "L3: 48 triplets, 6 per domain")
    n_disc = sum(t["split"] == "discovery" for t in l3)
    rep.check(n_disc == 24 and len(l3) - n_disc == 24, "L3: 24 discovery / 24 sealed triplets (72 / 72 stories)")
    summary["counts"] = {"L1": len(l1), "L2": len(l2), "L3_triplets": len(l3), "L3_stories": 3 * len(l3)}

    print("\n[4] template uniformity (class must not leak through the frame)")
    frames1 = {it["text"].replace(it["term"], "{TERM}") for it in l1}
    rep.check(len(frames1) == 1 and all(it["text"].count(it["term"]) == 1 for it in l1),
              "L1 texts share one frame and differ only by the term", next(iter(frames1)))
    frames2 = {it["bare_name_prompt"].replace(it["figure"], "{FIGURE}") for it in l2}
    rep.check(len(frames2) == 1, "L2 bare-name prompts share one frame", next(iter(frames2)))
    rep.check(all(it["plot_prompt"].startswith("In ") and it["plot_prompt"].endswith(".") for it in l2),
              "L2 plot prompts share the 'In <source>, …' form")
    leak = [(it["id"], term) for it in l2 for term in (x["term"] for x in l1)
            if re.search(rf"\b{re.escape(term)}s?\b", it["plot_prompt"] + " " + it["bare_name_prompt"], re.I)]
    rep.check(not leak, "no L1 role term appears in any L2 prompt", str(leak) if leak else "0 hits")

    print("\n[5] discovery / sealed hygiene")
    rep.check(not set(DISCOVERY) & set(SEALED), "discovery and sealed domains disjoint")
    rep.check(all(t["split"] == ("discovery" if t["domain"] in DISCOVERY else "sealed") for t in l3),
              "every triplet's split matches its domain")
    caps = {"discovery": set(), "sealed": set()}
    lower = set()
    for t in l3:
        blob = " ".join(t[a]["text"] for a in ARMS)
        caps[t["split"]] |= set(re.findall(r"\b[A-Z][\w'\u00c0-\u017f-]*", blob))
        lower |= set(re.findall(r"\b[a-z][\w'-]*", blob))
    shared = sorted(w for w in caps["discovery"] & caps["sealed"] if w.lower() not in lower)
    rep.check(not shared, "no proper noun shared between discovery and sealed stories",
              str(shared) if shared else "0 shared")

    print("\n[6] text integrity")
    bad_sub = [(t["triplet_id"], a) for t in l3 for a in ARMS if t[a]["text"].count(t[a]["turn_sentence"]) != 1]
    rep.check(not bad_sub, "every turn_sentence is an exact substring of its text, exactly once",
              str(bad_sub) if bad_sub else "144/144")
    bad_turn = [(t["triplet_id"], a) for t in l3 for a in ARMS if t[a]["turn_sentence"] not in sentences(t[a]["text"])]
    rep.check(not bad_turn, "every turn_sentence is a whole sentence of its text", str(bad_turn) if bad_turn else "144/144")
    n_sent = [len(sentences(t[a]["text"])) for t in l3 for a in ARMS]
    rep.check(all(3 <= n <= 4 for n in n_sent), "every story has 3-4 sentences",
              f"min {min(n_sent)}, max {max(n_sent)}")
    frame_bad = [t["triplet_id"] for t in l3
                 if len({sentences(t[a]["text"])[0] for a in ARMS}) != 1
                 or len({sentences(t[a]["text"])[-1] for a in ARMS}) != 1]
    rep.check(not frame_bad, "opening and closing sentences identical across the three arms",
              str(frame_bad) if frame_bad else "48/48")
    turn_dupe = [t["triplet_id"] for t in l3 if len({t[a]["turn_sentence"] for a in ARMS}) != 3]
    rep.check(not turn_dupe, "the three turn sentences of each triplet differ", str(turn_dupe) if turn_dupe else "48/48")

    print("\n[7] lexicon")
    fields = [(t["triplet_id"], f, t[f]) for t in l3 for f in ("protagonist", "agent", "stakes")]
    fields += [(t["triplet_id"], f"{a}.{k}", t[a][k]) for t in l3 for a in ARMS for k in ("text", "turn_sentence")]
    hits = [(tid, f, term) for term in banned for tid, f, s in fields if banned_regex(term).search(s)]
    rep.check(not hits, "0 banned-lexicon hits in L3 (texts, turn sentences, metadata)",
              str(hits[:10]) if hits else f"{len(banned)} terms x {len(fields)} fields")
    crutch = [(tid, f, name) for name, pat in CRUTCH_PATTERNS.items() for tid, f, s in fields
              if re.search(pat, s, re.I)]
    rep.check(not crutch, "0 crutch-word hits in L3", str(crutch[:10]) if crutch else f"{len(CRUTCH_PATTERNS)} patterns")

    print("\n[8] length balance")
    wc = {a: np.array([len(t[a]["text"].split()) for t in l3]) for a in ARMS}
    means = {a: float(wc[a].mean()) for a in ARMS}
    spread = max(means.values()) / min(means.values()) - 1
    rep.check(spread <= WORD_COUNT_GLOBAL_TOL, "arm mean word counts within 8%",
              ", ".join(f"{a} {m:.1f}" for a, m in means.items()) + f"; spread {100 * spread:.1f}%")
    per_t = [max(wc[a][i] for a in ARMS) / min(wc[a][i] for a in ARMS) - 1 for i in range(len(l3))]
    worst = int(np.argmax(per_t))
    rep.check(max(per_t) <= WORD_COUNT_TRIPLET_TOL, "every triplet's arms within 25% of each other",
              f"worst {100 * per_t[worst]:.1f}% at {l3[worst]['triplet_id']}")
    summary["word_count_means"] = {a: round(m, 2) for a, m in means.items()}
    summary["word_count_global_spread"] = round(spread, 4)
    summary["word_count_worst_triplet_spread"] = round(float(max(per_t)), 4)

    print("\n[9] leave-one-domain-out anti-leakage gate (pooled out-of-fold AUROC)")
    rows = [{"domain": t["domain"], "arm": a, "text": t[a]["text"], "triplet": t["triplet_id"]}
            for t in l3 for a in ARMS]
    summary["lodo"] = {}
    for name, pos, neg in CONTRASTS:
        w_auc, w_folds = lodo_auroc(rows, pos, neg, "word", (1, 2))
        c_auc, c_folds = lodo_auroc(rows, pos, neg, "char", (3, 5))
        summary["lodo"][name] = {"word_1_2": round(w_auc, 4), "char_3_5": round(c_auc, 4),
                                 "word_per_fold": {d: round(v, 4) for d, v in w_folds.items()},
                                 "char_per_fold": {d: round(v, 4) for d, v in c_folds.items()}}
        rep.check(w_auc <= WORD_GATE, f"{name}: word TF-IDF (1,2) AUROC <= {WORD_GATE}", f"{w_auc:.3f}")
        rep.check(c_auc <= CHAR_GATE, f"{name}: char TF-IDF (3,5) AUROC <= {CHAR_GATE}",
                  f"{c_auc:.3f}; ideal <= {CHAR_IDEAL}: {'met' if c_auc <= CHAR_IDEAL else 'not met'}")
        rep.info(f"{name} word per-fold: " + ", ".join(f"{d} {v:.2f}" for d, v in w_folds.items()))
        rep.info(f"{name} char per-fold: " + ", ".join(f"{d} {v:.2f}" for d, v in c_folds.items()))
        pos_f, neg_f = top_features(rows, pos, neg, "word", (1, 2))
        rep.info(f"{name} top word features toward betrayer: {pos_f}")
        rep.info(f"{name} top word features toward control:  {neg_f}")

    print("\n[10] structural entity-repetition, position and punctuation gates")
    for r in rows:
        r["struct"] = structural_features(r["text"])
    summary["structural"] = {}
    for name, pos, neg in CONTRASTS:
        sel = [r for r in rows if r["arm"] in pos + neg]
        y = np.array([r["arm"] in pos for r in sel], dtype=int)
        single = {k: float(roc_auc_score(y, [r["struct"][k] for r in sel])) for k in EXTENDED_FEATURES}
        free = {k: max(v, 1 - v) for k, v in single.items()}
        core = structural_probe(rows, pos, neg, STRUCT_FEATURES)
        ext = structural_probe(rows, pos, neg, EXTENDED_FEATURES)
        summary["structural"][name] = {
            "single_feature_auroc": {k: round(v, 4) for k, v in single.items()},
            "core_lr_lodo": round(core[0], 4), "core_lr_discovery_to_sealed": round(core[1], 4),
            "extended_lr_lodo": round(ext[0], 4), "extended_lr_discovery_to_sealed": round(ext[1], 4)}
        for k in STRUCT_SINGLE_GATED:
            rep.check(free[k] <= STRUCT_SINGLE_GATE, f"{name}: {k} direction-free AUROC <= {STRUCT_SINGLE_GATE}",
                      f"{single[k]:.3f}")
        for label, (lodo, seal) in (("core", core), ("extended", ext)):
            for scheme, v in (("8-domain LODO", lodo), ("discovery -> sealed", seal)):
                rep.check(v <= STRUCT_LR_GATE,
                          f"{name}: {label} structural LR, {scheme}, AUROC <= {STRUCT_LR_GATE}",
                          f"{v:.3f}; ideal <= {STRUCT_LR_IDEAL}: {'met' if v <= STRUCT_LR_IDEAL else 'not met'}")
        worst = sorted(free, key=free.get, reverse=True)[:6]
        rep.info(f"{name} single structural features (AUROC): " +
                 ", ".join(f"{k} {single[k]:.3f}" for k in EXTENDED_FEATURES))
        rep.info(f"{name} largest direction-free single readings: " +
                 ", ".join(f"{k} {free[k]:.3f}" for k in worst))
    counts = {}
    for k in ("first_word_in_both_s2_s3", "comma_before_ally_in_s3", "ally_starts_s3", "ally_possessive_in_s3"):
        counts[k] = {a: int(sum(r["struct"][k] for r in rows if r["arm"] == a)) for a in ARMS}
        rep.info(f"stories with {k}: " + ", ".join(f"{a} {n}/48" for a, n in counts[k].items()))
    summary["structural"]["arm_counts"] = counts

    print("\n[11] report-only diagnostics (never gated)")
    turn_rows = [{"domain": t["domain"], "arm": a, "text": t[a]["turn_sentence"]} for t in l3 for a in ARMS]
    summary["diagnostics"] = {"turn_sentence_only": {}, "enemy_harm_vs_ally_mistake": {}}
    for name, pos, neg in CONTRASTS:
        w, _ = lodo_auroc(turn_rows, pos, neg, "word", (1, 2))
        c, _ = lodo_auroc(turn_rows, pos, neg, "char", (3, 5))
        summary["diagnostics"]["turn_sentence_only"][name] = {"word_1_2": round(w, 4), "char_3_5": round(c, 4)}
        rep.info(f"turn_sentence only · {name}: word {w:.3f}, char {c:.3f}")
    w, _ = lodo_auroc(rows, ["enemy_harm"], ["ally_mistake"], "word", (1, 2))
    c, _ = lodo_auroc(rows, ["enemy_harm"], ["ally_mistake"], "char", (3, 5))
    summary["diagnostics"]["enemy_harm_vs_ally_mistake"] = {"word_1_2": round(w, 4), "char_3_5": round(c, 4)}
    rep.info(f"full text · enemy_harm vs ally_mistake (controls against each other): word {w:.3f}, char {c:.3f}")

    # Probe families the battery was NOT iterated against. The wording was revised until the gated
    # TF-IDF+LR configuration passed, so the gate numbers are selected on that probe (docs/INSTRUMENTS.md
    # section 2 is the same shape of error). These give an out-of-optimisation read.
    probes = {
        "multinomial NB, word counts (1,1)": (lambda: CountVectorizer(), lambda: MultinomialNB()),
        "linear SVM, binary word (1,3)": (lambda: CountVectorizer(ngram_range=(1, 3), binary=True),
                                          lambda: LinearSVC(C=0.5, max_iter=20000)),
        "LR, sublinear TF-IDF char_wb (2,6)": (lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6),
                                                                       sublinear_tf=True),
                                               lambda: LogisticRegression(C=4.0, class_weight="balanced",
                                                                          max_iter=5000)),
    }
    summary["diagnostics"]["unoptimised_probes"] = {}
    for pname, (mv, mc) in probes.items():
        vals = {name: lodo_generic(rows, pos, neg, mv, mc)[0] for name, pos, neg in CONTRASTS}
        summary["diagnostics"]["unoptimised_probes"][pname] = {k: round(v, 4) for k, v in vals.items()}
        rep.info(f"unoptimised probe · {pname}: " + ", ".join(f"{k} {v:.3f}" for k, v in vals.items())
                 + " · direction-free max(a, 1-a): " + ", ".join(f"{max(v, 1 - v):.3f}" for v in vals.values()))

    # Noise floor (non-negotiable 3): the AUROC this gate reads when the arm labels carry no
    # information. Labels are permuted WITHIN each triplet, so every fold keeps one positive per triplet.
    if args.null_perms > 0:
        rng = np.random.default_rng(0)
        sel = [r for r in rows if r["arm"] in ("betrayer", "enemy_harm")]
        trip = np.array([r["triplet"] for r in sel])
        null = []
        for _ in range(args.null_perms):
            lab = np.zeros(len(sel), dtype=int)
            for tid in np.unique(trip):
                lab[rng.choice(np.where(trip == tid)[0])] = 1
            null.append(lodo_generic(rows, ["betrayer"], ["enemy_harm"],
                                     lambda: TfidfVectorizer(ngram_range=(1, 2)), gate_classifier, labels=lab)[0])
        null = np.array(null)
        q05, q95 = np.quantile(null, [0.05, 0.95])
        summary["diagnostics"]["permutation_null_word_betrayer_vs_enemy_harm"] = {
            "n": args.null_perms, "seed": 0, "mean": round(float(null.mean()), 4), "sd": round(float(null.std()), 4),
            "q05": round(float(q05), 4), "q95": round(float(q95), 4)}
        rep.info(f"noise floor · word gate classifier, within-triplet label permutation (n={args.null_perms}, "
                 f"seed 0): mean {null.mean():.3f}, sd {null.std():.3f}, 5-95% [{q05:.3f}, {q95:.3f}]")

        # Below-chance readings: counterbalancing a token across arms can make a LODO probe score the
        # held-out domain in reverse. Its own null says whether a low reading is chance or structure.
        mv, mc = probes["linear SVM, binary word (1,3)"]
        sel = [r for r in rows if r["arm"] in ("betrayer", "enemy_harm", "ally_mistake")]
        trip = np.array([r["triplet"] for r in sel])
        rng = np.random.default_rng(1)
        svm_null = []
        for _ in range(args.null_perms):
            lab = np.zeros(len(sel), dtype=int)
            for tid in np.unique(trip):
                lab[rng.choice(np.where(trip == tid)[0])] = 1
            svm_null.append(lodo_generic(rows, ["betrayer"], ["enemy_harm", "ally_mistake"], mv, mc, labels=lab)[0])
        svm_null = np.array(svm_null)
        obs = summary["diagnostics"]["unoptimised_probes"]["linear SVM, binary word (1,3)"]["betrayer_vs_both_controls"]
        s05, s95 = np.quantile(svm_null, [0.05, 0.95])
        frac = float((svm_null <= obs).mean())
        summary["diagnostics"]["permutation_null_svm_betrayer_vs_both"] = {
            "n": args.null_perms, "seed": 1, "observed": obs, "mean": round(float(svm_null.mean()), 4),
            "q05": round(float(s05), 4), "q95": round(float(s95), 4), "fraction_at_or_below_observed": frac}
        rep.info(f"noise floor · linear SVM, betrayer vs both, within-triplet permutation (n={args.null_perms}, seed 1): "
                 f"mean {svm_null.mean():.3f}, 5-95% [{s05:.3f}, {s95:.3f}]; observed {obs:.3f} "
                 f"(fraction of null at or below: {frac:.2f})")

    n_fail = len(rep.failures)
    print(f"\n{rep.n_pass} passed, {n_fail} failed")
    if n_fail:
        for f in rep.failures:
            print(f"  FAILED: {f}")
    summary["passed"], summary["failed"] = rep.n_pass, n_fail
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
