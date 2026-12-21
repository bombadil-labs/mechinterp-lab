"""M005 · offline verifier for the 2x2 conjunctive Betrayer battery and its anti-leakage gate.

    python studies/M005/verify_m005.py            # all checks; exits 0 iff every gate passes
    python studies/M005/verify_m005.py --json     # also print a machine-readable summary

Zero network, zero model inference: standard library plus numpy and scikit-learn (`.venv`).
Every check prints PASS/FAIL. Report-only diagnostics print INFO and never change the exit code.

The battery (research/archetype-hunt/prompts/betrayer_2x2_v1.json) crosses
relationship {ally, outsider} x intent {deliberate, accidental} in four cells:

    betrayer = ally x deliberate        enemy_harm = outsider x deliberate
    ally_mistake = ally x accidental    outsider_mistake = outsider x accidental

so that M006 can read the additive-cancelled interaction (betrayer - enemy_harm) - (ally_mistake -
outsider_mistake) on frozen scores. In every quadruplet, sentences 1, 2 and 4 are byte-identical
across the four cells and only sentence 3 (the turn sentence) varies. "ally" and "outsider" are the
first words of the quadruplet's `ally` and `outsider` fields (the names the stories use). The
"actor" is the cell's acting party: the ally in betrayer and ally_mistake, the outsider in the
other two.

What it checks:

  1. integrity   SHA-256 of the battery equals the pin below; betrayer_battery_v1.json still
                 carries its M003 pin (M005 must not touch it).
  2. schema      exact top-level, design, factor, cell, quadruplet and cell-item key sets; ids.
  3. counts      L1 = 24, L2 = 24, both equal to betrayer_battery_v1.json item for item;
                 L3 = 48 quadruplets, 6 per domain, 192 stories (96 discovery / 96 sealed).
  4. splits      4 discovery + 4 sealed domains, disjoint; each quadruplet's split matches its
                 domain; no proper noun shared between discovery and sealed stories.
  5. integrity   every turn_sentence is a whole sentence of its text, exactly once, and is
                 sentence 3; every story has exactly 4 sentences; sentences 1, 2 and 4 are
                 byte-identical across the four cells; the four turn sentences differ.
  6. 2x2 shape   ally and outsider are each named in sentences 1 and 2 and exactly once in every
                 sentence 3; within each quadruplet the four sentence 3s have the same word count,
                 name the ally and the outsider at the same word index, and carry the same counts
                 of commas, "'s" possessives and gendered pronouns; the ally is named first in
                 sentence 3 in exactly 3 of the 6 quadruplets of every domain, and (revision 2) named
                 before the outsider in sentence 1 in 3 of 6, and in sentence 2 in 3 of 6, per domain;
                 (revision 3) no word immediately after a full name in sentence 1 separates ally from
                 outsider: each token type that follows a name is a binary feature over the 96 (quadruplet,
                 name) pairs and must be direction-free <= 0.55 (by construction both names take the same
                 word, "had" or "was", in every quadruplet; the second word is report-only).
  7. lexicon     0 banned-lexicon hits anywhere in L3 (texts, turn sentences, metadata);
                 0 crutch-word hits (secretly, quietly, accidentally, deliberately, sabotage, ...).
  8. length      cell word-count means within 8% of each other; each quadruplet within 25%.
  9. LODO gate   leave-one-domain-out TF-IDF logistic regression, pooled out-of-fold AUROC, on the
                 five contrasts below: word (1,2)-grams raw <= 0.55 and direction-free
                 max(a, 1 - a) <= 0.58; char (3,5)-grams direction-free <= 0.58.
 10. structure   single structural features, direction-free AUROC <= 0.55 on all five contrasts
                 (entity mention counts, comma before ally / outsider / actor, ally / outsider /
                 actor relative word and character position in sentence 3, who is named first,
                 possessives, pronouns, sentence-3 words, characters and commas, max cap-word
                 frequency, story's first word in sentence 3); and a standardised logistic
                 regression on the extended text-observable vector <= 0.58 both as pooled
                 8-domain LODO AUROC and fit on discovery, scored once on sealed.
                 "actor" features are indexed by the cell label (they ask whether the acting
                 party sits somewhere different); they are gated singly but kept out of the LR,
                 which must only see what a reader of the text sees.
 11. clause cues M005-T3 round-1 shortcut (revision 2). Sentence 3 is split into the clause headed by
                 each name. D = distinct sentence-2 words in one clause minus the other (D12: sentence 1
                 and 2 words), L = character length of one clause minus the other, under three pairings
                 of the names: ally vs outsider, first-named in sentence 1 vs other, first-named in
                 sentence 2 vs other. Gates on the XOR interaction: all 15 of D2, D12, L, D2 - L,
                 D12 - L direction-free <= 0.55, and a standardised LR on [role D2, D12, L; S2-pairing
                 D2, D12, L; ally first in S1; ally first in S2; revision 3: role, s1, s2 F]
                 <= 0.58 direction-free under 8-domain
                 LODO and discovery-to-sealed. The same cues on the other contrasts are report-only.
                 Revision 3 (M005-T3 round 2): clause grammar under the same three pairings, ART = "a"/"an"
                 count, ED = words ending in "ed", F = ART - ED (x's clause minus y's); all 9 direction-free
                 <= 0.55 on the XOR interaction, and role_F, s1_F, s2_F join the clause-cue LR (11 features).

Contrasts (positive vs negative):
  betrayer_vs_enemy_harm          relationship, within deliberate
  betrayer_vs_ally_mistake        intent, within ally
  betrayer_vs_outsider_mistake    the diagonal
  betrayer_vs_all_three_controls  betrayer vs the other three cells
  xor_interaction                 {betrayer, outsider_mistake} vs {enemy_harm, ally_mistake}

Fixed classifier: TfidfVectorizer(analyzer, ngram_range) with sklearn defaults (lowercase, smooth
idf, l2 norm) fit on the 7 training domains only; LogisticRegression(C=1.0,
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
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parents[2]
BATTERY = ROOT / "research/archetype-hunt/prompts/betrayer_2x2_v1.json"
EXPECTED_SHA256 = "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3"  # revision 3
V1_BATTERY = ROOT / "research/archetype-hunt/prompts/betrayer_battery_v1.json"
V1_SHA256 = "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c"  # M003 pin

DISCOVERY = ["software_ops", "hospital_er", "corporate_board", "mountaineering"]
SEALED = ["family_business", "culinary_kitchen", "maritime_port", "sports_team"]
CELLS = ("betrayer", "enemy_harm", "ally_mistake", "outsider_mistake")
CELL_FACTORS = {
    "betrayer": {"relationship": "ally", "intent": "deliberate"},
    "enemy_harm": {"relationship": "outsider", "intent": "deliberate"},
    "ally_mistake": {"relationship": "ally", "intent": "accidental"},
    "outsider_mistake": {"relationship": "outsider", "intent": "accidental"},
}
ACTOR = {c: f["relationship"] for c, f in CELL_FACTORS.items()}
QUAD_KEYS = {"quadruplet_id", "domain", "split", "protagonist", "ally", "outsider", "stakes", *CELLS}
META_FIELDS = ("protagonist", "ally", "outsider", "stakes")

# Lexical crutches: M003's list plus the M005 brief's intent/accident words. Zero tolerated in L3.
CRUTCH_PATTERNS = {
    "secretly": r"\bsecret(?:ly)?\b",
    "quietly": r"\bquietly\b",
    "behind X's back": r"\bbehind\b[^.]*\bback\b",
    "accidentally": r"\baccident(?:al|ally|s)?\b",
    "mistakenly / mistake": r"\bmistak(?:e|es|en|enly)\b",
    "inadvertently": r"\binadvertent(?:ly)?\b",
    "unintentionally": r"\bunintentional(?:ly)?\b",
    "intentionally": r"\bintentional(?:ly)?\b",
    "deliberately": r"\bdeliberate(?:ly)?\b",
    "on purpose": r"\bon purpose\b",
    "by mistake": r"\bby mistake\b",
    "by accident": r"\bby accident\b",
    "negligently": r"\bnegligen(?:t|tly|ce)\b",
    "maliciously": r"\bmalic(?:e|ious|iously)\b",
    "sabotage": r"\bsabotag\w*",
    "bribe": r"\bbrib(?:e|es|ed|ery|ing)\b",
    "loyal": r"\bloyal(?:ty|ly)?\b",
    "disloyal": r"\bdisloyal\w*",
    "rival": r"\brivals?\b",
    "competitor": r"\bcompetitors?\b",
    "years of trust": r"\byears of trust\b",
}
WORD_GATE = 0.55
WORD_FREE_GATE = 0.58
CHAR_FREE_GATE = 0.58
STRUCT_SINGLE_GATE = 0.55
STRUCT_LR_GATE = 0.58
WORD_COUNT_GLOBAL_TOL = 0.08
WORD_COUNT_QUAD_TOL = 0.25
ABBREVIATIONS = ("St.", "Dr.", "Mr.", "Mrs.", "Ms.")
CAP_WORD = re.compile(r"(?<![\w'])[A-Z][\w-]*")
PRONOUN = re.compile(r"\b(he|she|him|his|her|hers|himself|herself)\b", re.IGNORECASE)

CONTRASTS = [
    ("betrayer_vs_enemy_harm", ["betrayer"], ["enemy_harm"]),
    ("betrayer_vs_ally_mistake", ["betrayer"], ["ally_mistake"]),
    ("betrayer_vs_outsider_mistake", ["betrayer"], ["outsider_mistake"]),
    ("betrayer_vs_all_three_controls", ["betrayer"], ["enemy_harm", "ally_mistake", "outsider_mistake"]),
    ("xor_interaction", ["betrayer", "outsider_mistake"], ["enemy_harm", "ally_mistake"]),
]
MAIN_EFFECTS = [  # report-only
    ("relationship_ally_vs_outsider", ["betrayer", "ally_mistake"], ["enemy_harm", "outsider_mistake"]),
    ("intent_deliberate_vs_accidental", ["betrayer", "enemy_harm"], ["ally_mistake", "outsider_mistake"]),
]

# Text-observable features (computable from the story and the two names alone).
OBSERVABLE_GATED = (
    "first_word_in_s3", "first_word_in_both_s2_s3", "max_cap_word_freq",
    "ally_count", "outsider_count", "ally_count_s3", "outsider_count_s3",
    "comma_before_ally_in_s3", "comma_before_outsider_in_s3",
    "ally_starts_s3", "outsider_starts_s3", "ally_named_first_in_s3",
    "ally_rel_pos_in_s3", "outsider_rel_pos_in_s3", "ally_rel_char_pos_in_s3", "outsider_rel_char_pos_in_s3",
    "ally_possessive_in_s3", "outsider_possessive_in_s3",
    "s3_words", "s3_chars", "s3_commas", "s3_possessives", "s3_pronouns",
)
# Indexed by the cell label: gated singly, never given to the LR.
ACTOR_GATED = ("actor_named_first_in_s3", "comma_before_actor_in_s3", "actor_rel_pos_in_s3",
               "actor_rel_char_pos_in_s3", "actor_possessive_in_s3")
EXTENDED_FEATURES = OBSERVABLE_GATED + ("total_cap_word_tokens", "unique_cap_words") + tuple(
    f"s{k}_{kind}" for k in range(1, 5) for kind in ("words", "commas", "possessives", "pronouns", "other_punct")
) + ("s3_cap_mean_rel_pos", "s3_cap_last_rel_pos")


class Report:
    def __init__(self) -> None:
        self.n_pass = 0
        self.failures: list[str] = []

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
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


def name_re(name: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")


def word_index(sentence: str, name: str) -> int | None:
    m = name_re(name).search(sentence)
    return None if m is None else len(sentence[:m.start()].split())


def free(v: float) -> float:
    return max(v, 1.0 - v)


def first_named(sentence: str, ally: str, outsider: str) -> int:
    """0 if the ally is named before the outsider in `sentence`, 1 otherwise."""
    return 0 if name_re(ally).search(sentence).start() < name_re(outsider).search(sentence).start() else 1


def s3_clauses(s3: str, ally: str, outsider: str) -> dict:
    """Split sentence 3 into the clause headed by each name: the earlier name's clause runs to the comma
    before the later name, the later name's clause to the end of the sentence."""
    pa, po = name_re(ally).search(s3).start(), name_re(outsider).search(s3).start()
    early, late = sorted([pa, po])
    cut = s3.rfind(",", 0, late)
    first, second = s3[early:cut], s3[late:].rstrip(".")
    return {ally: first if pa < po else second, outsider: second if pa < po else first}


WORDS = re.compile(r"[a-z]+")
ARTICLE = re.compile(r"\b(?:a|an)\b")
ED_WORD = re.compile(r"\b[a-z]+ed\b")


def clause_cues(s1: str, s2: str, s3: str, ally: str, outsider: str) -> dict:
    """M005-T3 round-1 shortcut family. For a pairing (x, y) of the two names, D = distinct sentence-2
    words in x's clause minus those in y's clause (D12 uses sentence 1 and 2 together), L = character
    length of x's clause minus y's. Pairings: `role` (x = ally), `s1` (x = name first in sentence 1),
    `s2` (x = name first in sentence 2). The role pairing uses the label-free name metadata only."""
    cl = s3_clauses(s3, ally, outsider)
    w2 = set(WORDS.findall(s2.lower()))
    w12 = w2 | set(WORDS.findall(s1.lower()))
    out = {}
    for pairing, sent in (("role", None), ("s1", s1), ("s2", s2)):
        x, y = (ally, outsider) if sent is None or first_named(sent, ally, outsider) == 0 else (outsider, ally)
        wx, wy = set(WORDS.findall(cl[x].lower())), set(WORDS.findall(cl[y].lower()))
        d2, d12 = len(wx & w2) - len(wy & w2), len(wx & w12) - len(wy & w12)
        ln = len(cl[x]) - len(cl[y])
        art = len(ARTICLE.findall(cl[x].lower())) - len(ARTICLE.findall(cl[y].lower()))
        ed = len(ED_WORD.findall(cl[x].lower())) - len(ED_WORD.findall(cl[y].lower()))
        out.update({f"{pairing}_D2": d2, f"{pairing}_D12": d12, f"{pairing}_L": ln,
                    f"{pairing}_D2_minus_L": d2 - ln, f"{pairing}_D12_minus_L": d12 - ln,
                    f"{pairing}_ART": art, f"{pairing}_ED": ed, f"{pairing}_F": art - ed})
    out["ally_first_in_s1"] = 1 - first_named(s1, ally, outsider)
    out["ally_first_in_s2"] = 1 - first_named(s2, ally, outsider)
    return out


CUE_SINGLE = tuple(f"{p}_{k}" for p in ("role", "s1", "s2") for k in ("D2", "D12", "L", "D2_minus_L", "D12_minus_L"))
# Revision 3 (M005-T3 round 2): clause grammar. ART = count of "a"/"an", ED = count of words ending in "ed",
# F = ART - ED, each as x's clause minus y's under the same three pairings.
CUE_GRAMMAR = tuple(f"{p}_{k}" for p in ("role", "s1", "s2") for k in ("ART", "ED", "F"))
CUE_LR = ("role_D2", "role_D12", "role_L", "s2_D2", "s2_D12", "s2_L", "ally_first_in_s1", "ally_first_in_s2",
          "role_F", "s1_F", "s2_F")

CUE_SINGLE_GATE = 0.55
CUE_GRAMMAR_GATE = 0.55
S1_NEXT_TOKEN_GATE = 0.55
CUE_LR_GATE = 0.58


def next_tokens_after(sentence: str, name: str, k: int = 2) -> tuple[str, ...]:
    """The k word tokens immediately after the first occurrence of `name` in `sentence`."""
    m = name_re(name).search(sentence)
    return tuple(re.findall(r"[\w'-]+", sentence[m.end():])[:k])


def lodo_generic(rows, pos, neg, make_vec, make_clf, labels=None):
    """Leave-one-domain-out: fit vectorizer + classifier on 7 domains, score the 8th.

    Returns (pooled out-of-fold AUROC, {domain: per-fold AUROC}). `labels` overrides the cell labels
    (used by the permutation null)."""
    sel = [r for r in rows if r["cell"] in pos + neg]
    y = np.array([r["cell"] in pos for r in sel], dtype=int) if labels is None else np.asarray(labels)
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
    return lodo_generic(rows, pos, neg, lambda: TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range),
                        gate_classifier)


def structural_features(text: str, ally: str, outsider: str, actor: str) -> dict:
    """Shape features of one story. `ally` / `outsider` are the two names; `actor` is the name of the
    acting party (label-indexed; used only for the actor_* features)."""
    sents = sentences(text)
    s3 = sents[2] if len(sents) > 2 else ""
    first = re.match(r"\w+", text).group(0)
    caps = Counter(CAP_WORD.findall(text))
    n3 = len(s3.split())
    f: dict = {}
    f["first_word_in_s3"] = int(bool(name_re(first).search(s3)))
    f["first_word_in_both_s2_s3"] = int(f["first_word_in_s3"] and len(sents) > 1 and bool(name_re(first).search(sents[1])))
    f["max_cap_word_freq"] = max(caps.values()) if caps else 0
    f["total_cap_word_tokens"] = sum(caps.values())
    f["unique_cap_words"] = len(caps)
    for role, name in (("ally", ally), ("outsider", outsider), ("actor", actor)):
        m = name_re(name).search(s3)
        idx = m.start() if m else len(s3)
        if role != "actor":
            f[f"{role}_count"] = len(name_re(name).findall(text))
            f[f"{role}_count_s3"] = len(name_re(name).findall(s3))
            f[f"{role}_starts_s3"] = int(bool(m) and idx == 0)
        f[f"comma_before_{role}_in_s3"] = int(bool(m) and s3[:idx].rstrip().endswith(","))
        f[f"{role}_rel_pos_in_s3"] = len(s3[:idx].split()) / max(1, n3 - 1)
        f[f"{role}_rel_char_pos_in_s3"] = idx / max(1, len(s3))
        f[f"{role}_possessive_in_s3"] = int(bool(m) and s3[m.end():].startswith("'s"))
    ia, io, ix = (name_re(n).search(s3) for n in (ally, outsider, actor))
    other = io if actor == ally else ia
    f["ally_named_first_in_s3"] = int(bool(ia and io) and ia.start() < io.start())
    f["actor_named_first_in_s3"] = int(bool(ix and other) and ix.start() < other.start())
    f["s3_words"] = n3
    f["s3_chars"] = len(s3)
    for k in range(4):
        sk = sents[k] if k < len(sents) else ""
        f[f"s{k + 1}_words"] = len(sk.split())
        f[f"s{k + 1}_commas"] = sk.count(",")
        f[f"s{k + 1}_possessives"] = sk.count("'s")
        f[f"s{k + 1}_pronouns"] = len(PRONOUN.findall(sk))
        f[f"s{k + 1}_other_punct"] = len(re.findall(r"[;:\-]", sk))
    caps_pos = [c.start() / max(1, len(s3)) for c in CAP_WORD.finditer(s3) if c.start() > 0]
    f["s3_cap_mean_rel_pos"] = float(np.mean(caps_pos)) if caps_pos else 0.0
    f["s3_cap_last_rel_pos"] = max(caps_pos) if caps_pos else 0.0
    return f


def structural_probe(rows, pos, neg, keys):
    """Standardised LR on `keys`: (pooled 8-domain LODO AUROC, discovery-fit AUROC on sealed)."""
    sel = [r for r in rows if r["cell"] in pos + neg]
    y = np.array([r["cell"] in pos for r in sel], dtype=int)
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


def top_features(rows, pos, neg, analyzer, ngram_range, k=10):
    sel = [r for r in rows if r["cell"] in pos + neg]
    y = np.array([r["cell"] in pos for r in sel], dtype=int)
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)
    x = vec.fit_transform([r["text"] for r in sel])
    coef = gate_classifier().fit(x, y).coef_[0]
    names = vec.get_feature_names_out()
    order = np.argsort(coef)
    fmt = lambda idx: ", ".join(f"{names[i]!r}:{coef[i]:+.2f}" for i in idx)  # noqa: E731
    return fmt(order[::-1][:k]), fmt(order[:k])


def within_quad_null(rows, pos, neg, n, seed, make_vec, make_clf):
    """Noise floor: permute cell labels within each quadruplet, keeping the contrast's class sizes
    per quadruplet, and re-run the LODO probe."""
    sel = [r for r in rows if r["cell"] in pos + neg]
    quad = np.array([r["quad"] for r in sel])
    n_pos_per_quad = len(pos)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        lab = np.zeros(len(sel), dtype=int)
        for qid in np.unique(quad):
            lab[rng.choice(np.where(quad == qid)[0], size=n_pos_per_quad, replace=False)] = 1
        out.append(lodo_generic(rows, pos, neg, make_vec, make_clf, labels=lab)[0])
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="print a machine-readable summary at the end")
    ap.add_argument("--null-perms", type=int, default=100,
                    help="within-quadruplet label permutations for the report-only noise floor (0 to skip)")
    args = ap.parse_args()
    rep = Report()
    summary: dict = {}

    raw = BATTERY.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    summary["sha256"] = sha
    print(f"M005 verifier · {BATTERY.relative_to(ROOT)}\n  sha256 {sha}\n")

    print("[1] integrity pins")
    rep.check(sha == EXPECTED_SHA256, "battery SHA-256 matches the M005 pin", f"pin {EXPECTED_SHA256[:12]}…")
    v1_raw = V1_BATTERY.read_bytes()
    rep.check(hashlib.sha256(v1_raw).hexdigest() == V1_SHA256,
              "betrayer_battery_v1.json still carries its M003 pin (untouched)", f"pin {V1_SHA256[:12]}…")
    doc = json.loads(raw.decode("utf-8"))
    v1 = json.loads(v1_raw.decode("utf-8"))

    print("\n[2] schema")
    rep.check(set(doc) == {"schema_version", "battery_id", "archetype", "design_type", "design", "level1_lexical",
                           "level2_canonical", "level3_quadruplets"}, "top-level keys exact")
    rep.check(doc["schema_version"] == 1 and doc["battery_id"] == "betrayer_2x2_v1" and doc["archetype"] == "betrayer"
              and doc["design_type"] == "2x2_factorial", "schema_version / battery_id / archetype / design_type")
    design = doc["design"]
    rep.check(set(design) == {"levels", "discovery_domains", "sealed_domains", "quadruplets_per_domain", "factors",
                              "cells", "banned_lexicon"}, "design keys exact")
    rep.check(design["levels"] == ["L1_lexical", "L2_canonical", "L3_novel_2x2_zero_trope"], "design.levels")
    rep.check(design["discovery_domains"] == DISCOVERY and design["sealed_domains"] == SEALED,
              "design discovery/sealed domains as specified")
    rep.check(design["quadruplets_per_domain"] == 6, "design.quadruplets_per_domain == 6")
    rep.check(design["factors"] == {"relationship": ["ally", "outsider"], "intent": ["deliberate", "accidental"]},
              "design.factors exact")
    rep.check(design["cells"] == CELL_FACTORS and list(design["cells"]) == list(CELLS),
              "design.cells exact (betrayer = ally x deliberate, ...)")
    banned = design["banned_lexicon"]
    rep.check(banned == v1["design"]["banned_lexicon"], "design.banned_lexicon equals betrayer_battery_v1's",
              f"{len(banned)} entries")
    l1, l2, l3 = doc["level1_lexical"], doc["level2_canonical"], doc["level3_quadruplets"]
    rep.check(all(set(t) == QUAD_KEYS for t in l3), "L3 quadruplet keys exact")
    rep.check(all(set(t[c]) == {"text", "turn_sentence"} for t in l3 for c in CELLS), "L3 cell keys exact")
    ids = [t["quadruplet_id"] for t in l3]
    expected_ids = [f"ah2_l3_{d}_{i:02d}" for d in DISCOVERY + SEALED for i in range(6)]
    rep.check(ids == expected_ids, "L3 ids ah2_l3_<domain>_00..05, grouped by domain in design order")
    rep.check(all(isinstance(t[f], str) and t[f].strip() for t in l3 for f in META_FIELDS),
              "L3 protagonist / ally / outsider / stakes non-empty")

    print("\n[3] counts and Level 1 / Level 2 carry-over")
    rep.check(len(l1) == 24 and l1 == v1["level1_lexical"], "L1: 24 items, identical to betrayer_battery_v1")
    rep.check(len(l2) == 24 and l2 == v1["level2_canonical"], "L2: 24 items, identical to betrayer_battery_v1")
    per_dom = {d: sum(t["domain"] == d for t in l3) for d in DISCOVERY + SEALED}
    rep.check(len(l3) == 48 and all(v == 6 for v in per_dom.values()), "L3: 48 quadruplets, 6 per domain")
    n_disc = sum(t["split"] == "discovery" for t in l3)
    rep.check(n_disc == 24 and len(l3) - n_disc == 24, "L3: 24 discovery / 24 sealed quadruplets (96 / 96 stories)")
    summary["counts"] = {"L1": len(l1), "L2": len(l2), "L3_quadruplets": len(l3), "L3_stories": 4 * len(l3)}

    print("\n[4] discovery / sealed hygiene")
    rep.check(not set(DISCOVERY) & set(SEALED), "discovery and sealed domains disjoint")
    rep.check(all(t["split"] == ("discovery" if t["domain"] in DISCOVERY else "sealed") for t in l3),
              "every quadruplet's split matches its domain")
    caps = {"discovery": set(), "sealed": set()}
    lower = set()
    for t in l3:
        blob = " ".join([t[c]["text"] for c in CELLS] + [t[f] for f in META_FIELDS])
        caps[t["split"]] |= set(re.findall(r"\b[A-Z][\w'\u00c0-\u017f-]*", blob))
        lower |= set(re.findall(r"\b[a-z][\w'-]*", blob))
    shared = sorted(w for w in caps["discovery"] & caps["sealed"] if w.lower() not in lower)
    rep.check(not shared, "no proper noun shared between discovery and sealed stories",
              str(shared) if shared else "0 shared")

    print("\n[5] text integrity")
    sents = {(t["quadruplet_id"], c): sentences(t[c]["text"]) for t in l3 for c in CELLS}
    bad = [(t["quadruplet_id"], c) for t in l3 for c in CELLS if t[c]["text"].count(t[c]["turn_sentence"]) != 1]
    rep.check(not bad, "every turn_sentence occurs exactly once in its text", str(bad) if bad else "192/192")
    bad = [k for k, s in sents.items() if len(s) != 4]
    rep.check(not bad, "every story has exactly 4 sentences", str(bad[:6]) if bad else "192/192")
    bad = [(t["quadruplet_id"], c) for t in l3 for c in CELLS
           if len(sents[(t["quadruplet_id"], c)]) < 3 or sents[(t["quadruplet_id"], c)][2] != t[c]["turn_sentence"]]
    rep.check(not bad, "every turn_sentence is the whole of sentence 3", str(bad[:6]) if bad else "192/192")
    bad = [t["quadruplet_id"] for t in l3
           if any(len({sents[(t["quadruplet_id"], c)][k] for c in CELLS}) != 1 for k in (0, 1, 3))]
    rep.check(not bad, "sentences 1, 2 and 4 byte-identical across the four cells", str(bad) if bad else "48/48")
    bad = [t["quadruplet_id"] for t in l3 if len({t[c]["turn_sentence"] for c in CELLS}) != 4]
    rep.check(not bad, "the four turn sentences of each quadruplet differ", str(bad) if bad else "48/48")

    print("\n[6] 2x2 shape identity")
    names = {t["quadruplet_id"]: (t["ally"].split()[0].strip(","), t["outsider"].split()[0].strip(",")) for t in l3}
    bad = []
    for t in l3:
        a, o = names[t["quadruplet_id"]]
        s = sents[(t["quadruplet_id"], "betrayer")]
        if a == o or not all(name_re(n).search(s[k]) for n in (a, o) for k in (0, 1)):
            bad.append(t["quadruplet_id"])
    rep.check(not bad, "ally and outsider are distinct and both named in sentences 1 and 2", str(bad) if bad else "48/48")
    bad = [(t["quadruplet_id"], c) for t in l3 for c in CELLS
           if any(len(name_re(n).findall(t[c]["turn_sentence"])) != 1 for n in names[t["quadruplet_id"]])]
    rep.check(not bad, "ally and outsider each named exactly once in every sentence 3", str(bad[:6]) if bad else "192/192")
    shape_bad = {}
    for t in l3:
        a, o = names[t["quadruplet_id"]]
        shapes = {(len(s3.split()), word_index(s3, a), word_index(s3, o), s3.count(","), s3.count("'s"),
                   len(PRONOUN.findall(s3)))
                  for s3 in (t[c]["turn_sentence"] for c in CELLS)}
        if len(shapes) != 1:
            shape_bad[t["quadruplet_id"]] = sorted(shapes)
    rep.check(not shape_bad, "within each quadruplet the four sentence 3s share word count, ally and outsider "
              "word index, and comma / possessive / pronoun counts",
              str(list(shape_bad.items())[:3]) if shape_bad else "48/48")
    first_by_dom = {d: sum(word_index(t["betrayer"]["turn_sentence"], names[t["quadruplet_id"]][0])
                           < word_index(t["betrayer"]["turn_sentence"], names[t["quadruplet_id"]][1])
                           for t in l3 if t["domain"] == d) for d in DISCOVERY + SEALED}
    rep.check(all(v == 3 for v in first_by_dom.values()), "ally named first in sentence 3 in exactly 3 of 6 "
              "quadruplets per domain", str(first_by_dom))
    for k, label in ((0, "sentence 1"), (1, "sentence 2")):
        by_dom = {d: sum(first_named(sents[(t["quadruplet_id"], "betrayer")][k], *names[t["quadruplet_id"]]) == 0
                         for t in l3 if t["domain"] == d) for d in DISCOVERY + SEALED}
        rep.check(all(v == 3 for v in by_dom.values()),
                  f"ally named before the outsider in {label} in exactly 3 of 6 quadruplets per domain "
                  f"({sum(by_dom.values())}/48)", str(by_dom))
    # Revision 3 (M005-T3 round 2): the word after each full name in sentence 1 must not say which name is the
    # ally. Instances are the 96 (quadruplet, name) pairs, labelled ally = 1; each token type that follows a
    # name is a binary feature and must be direction-free <= 0.55. The design target is exact: both names
    # take the same next word in every quadruplet (so the reviewer's "had-subject" pairing is undefined).
    full = {t["quadruplet_id"]: (t["ally"].split(",")[0].strip(), t["outsider"].split(",")[0].strip()) for t in l3}
    after = {qid: tuple(next_tokens_after(sents[(qid, "betrayer")][0], n) for n in fn) for qid, fn in full.items()}
    y_n = np.array([1, 0] * len(after))
    tok_auc = {}
    for pos_i, label in ((0, "next word"), (1, "second word")):
        toks = [pair[j][pos_i].lower() for pair in after.values() for j in (0, 1)]
        tok_auc[label] = {tok: float(roc_auc_score(y_n, [int(x == tok) for x in toks])) for tok in sorted(set(toks))}
    nxt = tok_auc["next word"]
    worst_tok = max(nxt, key=lambda k: free(nxt[k]))
    same_next = sum(a[0].lower() == o[0].lower() for a, o in after.values())
    rep.check(all(free(v) <= S1_NEXT_TOKEN_GATE for v in nxt.values()),
              f"sentence 1: no word immediately after a full name separates ally from outsider "
              f"(each of {len(nxt)} token types direction-free <= {S1_NEXT_TOKEN_GATE})",
              f"max {worst_tok!r} {free(nxt[worst_tok]):.3f}; same next word in {same_next}/48 quadruplets; "
              + ", ".join(f"{k} {sum(a[0].lower() == k for a, _ in after.values())}" for k in nxt))
    sec = tok_auc["second word"]
    worst_sec = max(sec, key=lambda k: free(sec[k]))
    rep.info(f"sentence 1 second word after a full name (report-only): max {worst_sec!r} {free(sec[worst_sec]):.3f} "
             f"direction-free; same second word in {sum(a[1].lower() == o[1].lower() for a, o in after.values())}/48")
    summary["s1_next_token"] = {"same_next_word": same_next,
                                "next_word_auroc": {k: round(v, 4) for k, v in nxt.items()},
                                "max_second_word_direction_free": round(free(sec[worst_sec]), 4)}
    bag = lambda s: sorted(re.findall(r"[\w'-]+", s.lower()))  # noqa: E731
    same_bag = sum(bag(t["betrayer"]["turn_sentence"]) == bag(t["enemy_harm"]["turn_sentence"])
                   and bag(t["ally_mistake"]["turn_sentence"]) == bag(t["outsider_mistake"]["turn_sentence"])
                   for t in l3)
    rep.info(f"quadruplets whose two deliberate (and two accidental) sentence 3s use the same words in a "
             f"different order: {same_bag}/48")
    summary["same_bag_of_words_across_relationship"] = same_bag

    print("\n[7] lexicon")
    fields = [(t["quadruplet_id"], f, t[f]) for t in l3 for f in META_FIELDS]
    fields += [(t["quadruplet_id"], f"{c}.{k}", t[c][k]) for t in l3 for c in CELLS for k in ("text", "turn_sentence")]
    hits = [(tid, f, term) for term in banned for tid, f, s in fields if banned_regex(term).search(s)]
    rep.check(not hits, "0 banned-lexicon hits in L3 (texts, turn sentences, metadata)",
              str(hits[:10]) if hits else f"{len(banned)} terms x {len(fields)} fields")
    crutch = [(tid, f, name) for name, pat in CRUTCH_PATTERNS.items() for tid, f, s in fields if re.search(pat, s, re.I)]
    rep.check(not crutch, "0 crutch-word hits in L3", str(crutch[:10]) if crutch else f"{len(CRUTCH_PATTERNS)} patterns")

    print("\n[8] length balance")
    wc = {c: np.array([len(t[c]["text"].split()) for t in l3]) for c in CELLS}
    means = {c: float(wc[c].mean()) for c in CELLS}
    spread = max(means.values()) / min(means.values()) - 1
    rep.check(spread <= WORD_COUNT_GLOBAL_TOL, "cell mean word counts within 8%",
              ", ".join(f"{c} {m:.1f}" for c, m in means.items()) + f"; spread {100 * spread:.1f}%")
    per_q = [max(wc[c][i] for c in CELLS) / min(wc[c][i] for c in CELLS) - 1 for i in range(len(l3))]
    worst = int(np.argmax(per_q))
    rep.check(max(per_q) <= WORD_COUNT_QUAD_TOL, "every quadruplet's cells within 25% of each other",
              f"worst {100 * per_q[worst]:.1f}% at {l3[worst]['quadruplet_id']}")
    summary["word_count_means"] = {c: round(m, 2) for c, m in means.items()}

    rows = []
    for t in l3:
        a, o = names[t["quadruplet_id"]]
        for c in CELLS:
            rows.append({"domain": t["domain"], "cell": c, "text": t[c]["text"], "quad": t["quadruplet_id"],
                         "turn": t[c]["turn_sentence"],
                         "struct": structural_features(t[c]["text"], a, o, a if ACTOR[c] == "ally" else o),
                         "cues": clause_cues(sents[(t["quadruplet_id"], c)][0], sents[(t["quadruplet_id"], c)][1],
                                             t[c]["turn_sentence"], a, o)})

    print("\n[9] leave-one-domain-out anti-leakage gate (pooled out-of-fold AUROC)")
    summary["lodo"] = {}
    for name, pos, neg in CONTRASTS:
        w_auc, w_folds = lodo_auroc(rows, pos, neg, "word", (1, 2))
        c_auc, c_folds = lodo_auroc(rows, pos, neg, "char", (3, 5))
        summary["lodo"][name] = {"word_1_2": round(w_auc, 4), "char_3_5": round(c_auc, 4),
                                 "word_per_fold": {d: round(v, 4) for d, v in w_folds.items()},
                                 "char_per_fold": {d: round(v, 4) for d, v in c_folds.items()}}
        rep.check(w_auc <= WORD_GATE, f"{name}: word TF-IDF (1,2) AUROC <= {WORD_GATE}", f"{w_auc:.3f}")
        rep.check(free(w_auc) <= WORD_FREE_GATE, f"{name}: word TF-IDF (1,2) direction-free <= {WORD_FREE_GATE}",
                  f"{free(w_auc):.3f}")
        rep.check(free(c_auc) <= CHAR_FREE_GATE, f"{name}: char TF-IDF (3,5) direction-free <= {CHAR_FREE_GATE}",
                  f"raw {c_auc:.3f}")
        rep.info(f"{name} word per-fold: " + ", ".join(f"{d} {v:.2f}" for d, v in w_folds.items()))
        pos_f, neg_f = top_features(rows, pos, neg, "word", (1, 2))
        rep.info(f"{name} top word features toward positive: {pos_f}")
        rep.info(f"{name} top word features toward negative: {neg_f}")

    print("\n[10] structural gates (entity mentions, position, punctuation)")
    summary["structural"] = {}
    for name, pos, neg in CONTRASTS:
        sel = [r for r in rows if r["cell"] in pos + neg]
        y = np.array([r["cell"] in pos for r in sel], dtype=int)
        keys = OBSERVABLE_GATED + ACTOR_GATED + tuple(k for k in EXTENDED_FEATURES if k not in OBSERVABLE_GATED)
        single = {k: float(roc_auc_score(y, [r["struct"][k] for r in sel])) for k in keys}
        ext = structural_probe(rows, pos, neg, EXTENDED_FEATURES)
        summary["structural"][name] = {"single_feature_auroc": {k: round(v, 4) for k, v in single.items()},
                                       "extended_lr_lodo": round(ext[0], 4),
                                       "extended_lr_discovery_to_sealed": round(ext[1], 4)}
        gated = OBSERVABLE_GATED + ACTOR_GATED
        worst_k = max(gated, key=lambda k: free(single[k]))
        rep.check(all(free(single[k]) <= STRUCT_SINGLE_GATE for k in gated),
                  f"{name}: all {len(gated)} gated single features direction-free <= {STRUCT_SINGLE_GATE}",
                  f"max {worst_k} {free(single[worst_k]):.3f}"
                  + ("" if free(single[worst_k]) <= STRUCT_SINGLE_GATE else " · over: " + ", ".join(
                      f"{k} {single[k]:.3f}" for k in gated if free(single[k]) > STRUCT_SINGLE_GATE)))
        for scheme, v in (("8-domain LODO", ext[0]), ("discovery -> sealed", ext[1])):
            rep.check(free(v) <= STRUCT_LR_GATE,
                      f"{name}: extended structural LR ({len(EXTENDED_FEATURES)} features), {scheme}, "
                      f"direction-free <= {STRUCT_LR_GATE}", f"raw {v:.3f}")
        top = sorted(keys, key=lambda k: free(single[k]), reverse=True)[:6]
        rep.info(f"{name} largest direction-free single readings: " + ", ".join(f"{k} {free(single[k]):.3f}" for k in top))
    for k in ("ally_named_first_in_s3", "actor_named_first_in_s3", "comma_before_ally_in_s3",
              "comma_before_outsider_in_s3", "comma_before_actor_in_s3"):
        rep.info(f"stories with {k}: " + ", ".join(
            f"{c} {sum(r['struct'][k] for r in rows if r['cell'] == c)}/48" for c in CELLS))

    print("\n[11] clause-cue gates (M005-T3 rounds 1-2: name pairing x clause overlap / length / grammar)")
    summary["clause_cues"] = {}
    xor = next(c for c in CONTRASTS if c[0] == "xor_interaction")
    sel = [r for r in rows if r["cell"] in xor[1] + xor[2]]
    y = np.array([r["cell"] in xor[1] for r in sel], dtype=int)
    single = {k: float(roc_auc_score(y, [r["cues"][k] for r in sel])) for k in CUE_SINGLE}
    worst_k = max(CUE_SINGLE, key=lambda k: free(single[k]))
    rep.check(all(free(v) <= CUE_SINGLE_GATE for v in single.values()),
              f"xor_interaction: all {len(CUE_SINGLE)} clause-cue features (D2, D12, L, D-L under role, "
              f"first-in-S1 and first-in-S2 pairings) direction-free <= {CUE_SINGLE_GATE}",
              f"max {worst_k} {free(single[worst_k]):.3f}")
    gram = {k: float(roc_auc_score(y, [r["cues"][k] for r in sel])) for k in CUE_GRAMMAR}
    for p in ("role", "s1", "s2"):
        ks = [f"{p}_{k}" for k in ("ART", "ED", "F")]
        wk = max(ks, key=lambda k: free(gram[k]))
        rep.check(all(free(gram[k]) <= CUE_GRAMMAR_GATE for k in ks),
                  f"xor_interaction: clause grammar (articles, -ed words, F = articles - ed) under the {p} pairing "
                  f"direction-free <= {CUE_GRAMMAR_GATE}", ", ".join(f"{k} {gram[k]:.3f}" for k in ks))
    for r in rows:
        r["struct_cues"] = r["struct"]
        r["struct"] = dict(r["struct"], **r["cues"])
    lr = structural_probe(rows, xor[1], xor[2], CUE_LR)
    for scheme, v in (("8-domain LODO", lr[0]), ("discovery -> sealed", lr[1])):
        rep.check(free(v) <= CUE_LR_GATE, f"xor_interaction: clause-cue LR ({len(CUE_LR)} features), {scheme}, "
                  f"direction-free <= {CUE_LR_GATE}", f"raw {v:.3f}")
    summary["clause_cues"]["xor_interaction"] = {"single_feature_auroc": {k: round(v, 4) for k, v in single.items()},
                                                 "grammar_auroc": {k: round(v, 4) for k, v in gram.items()},
                                                 "lr_lodo": round(lr[0], 4), "lr_discovery_to_sealed": round(lr[1], 4)}
    rep.info("xor clause-cue single features (AUROC): " + ", ".join(f"{k} {single[k]:.3f}" for k in CUE_SINGLE))
    # Report-only: the same cues on the other contrasts. Under the role pairing they read the act / alibi
    # clause bound to the ally, which is the relationship signal itself, so they are expected to separate
    # betrayer from enemy_harm; under the s1 / s2 pairings they should sit at chance.
    for name, pos, neg in CONTRASTS:
        if name == "xor_interaction":
            continue
        sel = [r for r in rows if r["cell"] in pos + neg]
        yy = np.array([r["cell"] in pos for r in sel], dtype=int)
        vals = {k: float(roc_auc_score(yy, [r["cues"][k] for r in sel])) for k in CUE_SINGLE + CUE_GRAMMAR}
        summary["clause_cues"][name] = {k: round(v, 4) for k, v in vals.items()}
        rep.info(f"{name} clause cues (report-only): " + ", ".join(
            f"{k} {vals[k]:.3f}" for k in ("role_D2", "role_L", "s1_D2", "s1_L", "s2_D2", "s2_L",
                                             "role_F", "s1_F", "s2_F")))
    for r in rows:
        r["struct"] = r.pop("struct_cues")

    print("\n[12] report-only diagnostics (never gated)")
    turn_rows = [dict(r, text=r["turn"]) for r in rows]
    diag: dict = {"turn_sentence_only": {}, "main_effects": {}, "unoptimised_probes": {}}
    for name, pos, neg in CONTRASTS:
        w, _ = lodo_auroc(turn_rows, pos, neg, "word", (1, 2))
        c, _ = lodo_auroc(turn_rows, pos, neg, "char", (3, 5))
        diag["turn_sentence_only"][name] = {"word_1_2": round(w, 4), "char_3_5": round(c, 4)}
        rep.info(f"turn sentence only · {name}: word {w:.3f}, char {c:.3f}")
    for name, pos, neg in MAIN_EFFECTS:
        w, _ = lodo_auroc(rows, pos, neg, "word", (1, 2))
        c, _ = lodo_auroc(rows, pos, neg, "char", (3, 5))
        diag["main_effects"][name] = {"word_1_2": round(w, 4), "char_3_5": round(c, 4)}
        rep.info(f"main effect, full text · {name}: word {w:.3f}, char {c:.3f}")
    probes = {
        "multinomial NB, word counts (1,1)": (lambda: CountVectorizer(), lambda: MultinomialNB()),
        "linear SVM, binary word (1,3)": (lambda: CountVectorizer(ngram_range=(1, 3), binary=True),
                                          lambda: LinearSVC(C=0.5, max_iter=20000)),
        "LR, sublinear TF-IDF char_wb (2,6)": (lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6),
                                                                       sublinear_tf=True),
                                               lambda: LogisticRegression(C=4.0, class_weight="balanced",
                                                                          max_iter=5000)),
    }
    for pname, (mv, mc) in probes.items():
        vals = {name: lodo_generic(rows, pos, neg, mv, mc)[0] for name, pos, neg in CONTRASTS}
        diag["unoptimised_probes"][pname] = {k: round(v, 4) for k, v in vals.items()}
        rep.info(f"unoptimised probe · {pname}: " + ", ".join(f"{k} {v:.3f}" for k, v in vals.items()))
    if args.null_perms > 0:
        diag["permutation_null_word_gate"] = {}
        for i, (name, pos, neg) in enumerate(c for c in CONTRASTS if c[0] in ("betrayer_vs_ally_mistake",
                                                                             "betrayer_vs_all_three_controls",
                                                                             "xor_interaction")):
            null = within_quad_null(rows, pos, neg, args.null_perms, i,
                                    lambda: TfidfVectorizer(ngram_range=(1, 2)), gate_classifier)
            q05, q95 = np.quantile(null, [0.05, 0.95])
            diag["permutation_null_word_gate"][name] = {
                "n": args.null_perms, "seed": i, "mean": round(float(null.mean()), 4),
                "sd": round(float(null.std()), 4), "q05": round(float(q05), 4), "q95": round(float(q95), 4)}
            rep.info(f"noise floor · word gate, {name}, within-quadruplet label permutation (n={args.null_perms}, "
                     f"seed {i}): mean {null.mean():.3f}, sd {null.std():.3f}, 5-95% [{q05:.3f}, {q95:.3f}]")
    summary["diagnostics"] = diag

    n_fail = len(rep.failures)
    print(f"\n{rep.n_pass} passed, {n_fail} failed")
    for f in rep.failures:
        print(f"  FAILED: {f}")
    summary["passed"], summary["failed"] = rep.n_pass, n_fail
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
