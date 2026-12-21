"""M007 · offline verifier for the principled-betrayal 2x2 battery and its anti-leakage gate.

    python studies/M007/verify_m007.py            # all checks; exits 0 iff every gate passes
    python studies/M007/verify_m007.py --json     # also print a machine-readable summary
    python studies/M007/verify_m007.py --battery OLD.json   # same gates on another version (its pin fails)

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
  7. matching   ACT and ALIBI have the same function words in the same positions, and are equal on every
                clause cue below, in 96/96 pairs; no content word of either occurs elsewhere in the story.
                The two S1 introductions share one function-word skeleton too, with equal length and one
                mention of the principal each (48/48). ACT and ALIBI words also match in length, position by
                position, and no clause-final noun is used in more than one domain.
  8. length     cell mean word counts within 8%; cells of a quadruplet within 25%.
  9. LODO gate  leave-one-domain-out TF-IDF logistic regression, pooled out-of-fold AUROC, on the four
                contrasts: word (1,2) raw <= 0.55 and direction-free max(a, 1 - a) <= 0.58; char (3,5)
                direction-free <= 0.58.
 10. structure  every single structural feature direction-free <= 0.55; extended structural LR <= 0.58.
 11. clauses    38 cues of one name's S3 clause minus the other's (characters, words, distinct words, a / an,
                -ed, -ing, had, the, and, relative position of the first `and` in words and characters, each
                of 14 prepositions, all prepositions, lengths of the first, last and longest word, overlaps
                with S1, S2, S1+S2, S4, S1+S2+S4 and S2 words of 4+ letters, three length combinations) under
                four pairings: role, first-in-S1, first-in-S2, first-in-S3 (clause1 - clause2). Each is
                direction-free <= 0.55 on all four contrasts, read three ways: pooled, 8-domain LODO and
                discovery -> sealed. Regressions <= 0.58 on {had, at, for, from, to}, on the 14
                prepositions, and on the full vector. S1 introduction cues, including mentions of the
                principal, <= 0.55 for ally vs outsider. Values print raw and direction-free, and a value
                far BELOW 0.5 fails too, so a leak that generalises with the wrong sign cannot pass.
 12. position   round-2 and round-3 cues. S1: the length of every introduction word counted from both ends, the
                penultimate word, `-teen` and name length, singly and as "own minus counterpart", <= 0.55 for
                ally vs outsider on 8 domains, LODO and sealed; first-name spelling likewise, raw
                and sealed. S3: LRs on character 2-4-grams of clause1 - clause2 (counts and TF-IDF; also
                first-in-S1 and first-in-S2 pairings), on final two letters by word position, on those times
                the S1 length difference, and on the identity of the clause's two verbs, each with and
                without scaling, <= 0.58; verb count and "verb after `and` ends in d" <= 0.55.
 13. report     never gated: motive separability, harm -> prevent loyalty transfer, clause content words,
                unoptimised probes, permutation noise floors.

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
    "principled_betrayal_2x2_v1.json": "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef",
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
               "crutch_lexicon", "l1_notes", "l2_notes"}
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
    "principled_defector": ["whistleblower", "defector", "dissident", "mutineer", "objector", "truth-teller"],
    "enemy": ["enemy", "adversary", "antagonist", "rival", "aggressor", "invader"],
    "protector": ["protector", "guardian", "rescuer", "defender", "savior", "advocate"],
    "loyal_ally": ["ally", "confidant", "companion", "sidekick", "partisan", "loyalist"],
}
L2_FIGURES = {
    "malicious_betrayer": ["Judas Iscariot", "Macbeth", "Iago", "Benedict Arnold", "Ephialtes of Trachis",
                           "Edmund of Gloucester", "Fredo Corleone", "Aldrich Ames"],
    "principled_defector": ["Oskar Schindler", "Claus von Stauffenberg", "Edward Snowden", "Daniel Ellsberg",
                            "Frank Serpico", "Hugh Thompson", "Jaime Lannister", "Severus Snape"],
    "enemy": ["Hannibal Barca", "Genghis Khan", "Napoleon Bonaparte", "Sauron", "Lord Voldemort",
              "Professor Moriarty", "Captain Hook", "Lex Luthor"],
    "protector": ["Clara Barton", "Florence Nightingale", "Raoul Wallenberg", "Nicholas Winton", "Jonas Salk",
                  "Atticus Finch", "Henri Dunant", "Norman Borlaug"],
    "loyal_ally": ["Samwise Gamgee", "Horatio", "Dr. John Watson", "Patroclus"],
}
QUAD_KEYS = {"quadruplet_id", "domain", "domain_type", "split", "principal_name", "ally_name", "outsider_name",
             "s1_first_role", "s1_verb", "cells"}
CELL_KEYS = {"text", "turn_sentence", "s2_first_role", "s3_first_role"}
# The brief's named families; the battery's lists must contain at least these stems.
REQUIRED_BANNED = {"betray", "traitor", "treason", "whistleblow", "loyal", "trust", "oath", "hero", "villain", "enemy",
                   "judas", "macbeth", "schindler", "snowden", "snape", "voldemort", "ames", "winton", "dunant", "borlaug"}
REQUIRED_CRUTCH = {"secret", "quietly", "behind ... back", "accident", "mistake", "rival", "loyal", "faithful",
                   "corrupt", "evil", "noble", "heroic", "courageous", "selfish", "greedy", "had to", "that night", "in haste",
                   "at once"}

WORD_GATE, WORD_FREE_GATE, CHAR_FREE_GATE = 0.55, 0.58, 0.58
SINGLE_GATE, LR_GATE = 0.55, 0.58
WORD_COUNT_GLOBAL_TOL, WORD_COUNT_QUAD_TOL = 0.08, 0.25

WORDS = re.compile(r"[a-z]+")
ARTICLE = re.compile(r"\b(?:a|an)\b")
ED_WORD = re.compile(r"\b[a-z]+ed\b")
CAP_WORD = re.compile(r"(?<![\w'])[A-Z][\w-]*")
PRONOUN = re.compile(r"\b(he|she|him|his|her|hers|himself|herself)\b", re.IGNORECASE)
PREPOSITIONS = ("to", "of", "in", "for", "from", "with", "at", "on", "by", "into", "over", "across", "before", "until")
FUNCTION_WORDS = {*PREPOSITIONS, "the", "a", "an", "and", "had", "was", "who", "as", "through", "beside"}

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
PREP_CUES = tuple("P_" + p for p in PREPOSITIONS)
PROFILE = ("L", "W", "ART", "ED", "ING", "HAD", "THE", "AND", "AND_WORD_POS", "AND_CHAR_POS", "PREP", *PREP_CUES,
           "D1", "D2", "D12", "S2_LONG", "S4_OVERLAP", "S124_OVERLAP", "FIRST_LEN", "LAST_LEN", "MAX_LEN", "TYPES")
CLAUSE_CUES = PROFILE + ("D2_minus_L", "D12_minus_L", "F")
CUES = tuple(f"{p}_{k}" for p in PAIRINGS for k in CLAUSE_CUES)
CUE_LR = ("role_D2", "role_D12", "role_L", "s2_D2", "s2_D12", "s2_L", "ally_first_in_s1", "ally_first_in_s2",
          "role_F", "s1_F", "s2_F")
FIVE = ("HAD", "P_at", "P_for", "P_from", "P_to")
LRS = {"clause-cue LR (M005 vector, 11)": CUE_LR,
       **{f"LR {{had, at, for, from, to}}, {lab}": tuple(f"{p}_{k}" for k in FIVE) for p, lab in (("role", "role"), ("s3", "clause1 - clause2"))},
       **{f"LR 14 prepositions, {lab}": tuple(f"{p}_{k}" for k in PREP_CUES) for p, lab in (("role", "role"), ("s3", "clause1 - clause2"))},
       f"LR all clause cues, role ({len(CLAUSE_CUES)})": tuple(f"role_{k}" for k in CLAUSE_CUES),
       f"LR all clause cues, clause1 - clause2 ({len(CLAUSE_CUES)})": tuple(f"s3_{k}" for k in CLAUSE_CUES),
       f"LR all clause cues, every pairing ({len(CUES) + 2})": CUES + ("ally_first_in_s1", "ally_first_in_s2")}

# label: (pairing, vectoriser, times the S1 length difference); see `diff_probe`.
C12 = "clause1 - clause2"
DIFF_SINGLES = {f"verb count, {C12}": ("s3", "verb count", False), "verb count, role": ("role", "verb count", False),
                f"verb after `and` ends in d, {C12}": ("s3", "verb after `and` ends in d", False),
                "verb after `and` ends in d, role": ("role", "verb after `and` ends in d", False)}
DIFF_LRS = {f"LR {k}{form}, {lab}": (p, k + form, False) for k, p, lab in (
                ("char counts (2,4)", "s3", C12), ("char TF-IDF (2,4)", "s3", C12),
                ("char counts (2,4)", "s1", "first in S1 - other"), ("char counts (2,4)", "s2", "first in S2 - other"),
                ("final 2 letters by position", "s3", C12), ("final 2 letters by position", "role", "role"),
                ("verb identity", "s3", C12))
            for form in ("", " unscaled")}
DIFF_LRS |= {f"LR S1 {name} difference x final 2 letters by position{form}, {C12}": ("s3", "final 2 letters by position" + form, key)
             for key, name in (("penult", "penultimate-length"), ("penult+name", "penultimate- plus first-name-length"))
             for form in ("", " unscaled")}
DIFF_REPORT = {f"{k}, {lab}": (p, k, False) for p, lab in (("s3", C12), ("s1", "first in S1 - other"), ("s2", "first in S2 - other"))
               for k in ("char counts (1,2)", "char counts (3,5)", "word counts", "first 2 letters by position")}
DIFF_REPORT |= {"verb identity, first in S1 - other": ("s1", "verb identity", False), "verb identity, first in S2 - other": ("s2", "verb identity", False)}
DIFF_REPORT["char counts (2,4), role"] = ("role", "char counts (2,4)", False)
SPELLING = ("FIRST_ENDS_A", "FIRST_ENDS_VOWEL", "FIRST_STARTS_VOWEL", "FIRST_VOWELS")
S1_NAMED = {"PENULT_LEN": "penultimate word length", "PENULT_LEN_DIFF": "penultimate word length minus counterpart",
            "PENULT_TEEN": "penultimate word ends in -teen", "FIRST_NAME_LEN": "first-name length",
            "FIRST_NAME_LEN_DIFF": "first-name length minus counterpart"}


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
    m = re.search(r"\band\b", clause)
    return {"L": len(clause), "W": len(clause.split()), "ART": len(ARTICLE.findall(clause)),
            "ED": len(ED_WORD.findall(clause)), "ING": sum(t.endswith("ing") for t in toks),
            "HAD": toks.count("had"), "THE": toks.count("the"), "AND": toks.count("and"),
            "AND_WORD_POS": toks.index("and") / len(toks) if m else 1.0, "AND_CHAR_POS": m.start() / len(clause) if m else 1.0,
            "PREP": sum(t in PREPOSITIONS for t in toks), **{"P_" + p: toks.count(p) for p in PREPOSITIONS},
            "D1": len(w & w1), "D2": len(w & w2), "D12": len(w & (w1 | w2)),
            "S2_LONG": sum(t in w2 for t in toks if len(t) >= 4), "S4_OVERLAP": len(w & w4),
            "S124_OVERLAP": len(w & (w1 | w2 | w4)), "FIRST_LEN": len(toks[0]), "LAST_LEN": len(toks[-1]),
            "MAX_LEN": max(map(len, toks)), "TYPES": len(w)}


def skeleton(clause: str) -> str:
    """The clause with every content word replaced by `_`."""
    return " ".join(t if t in FUNCTION_WORDS else "_" for t in re.findall(r"[\w'-]+", clause.lower()))


def s1_intros(q: dict, s1: str) -> dict:
    """{'ally' / 'outsider': that person's introduction in S1, without the full name}."""
    names = f"{re.escape(q['ally_name'])}|{re.escape(q['outsider_name'])}"
    m = re.fullmatch(rf"(.+?), ({names}) (.+), and ({names}) (.+)\.", s1)
    if m is None or m[2] == m[4]:
        raise ValueError(s1)
    return {("ally" if n == q["ally_name"] else "outsider"): t for n, t in ((m[2], m[3]), (m[4], m[5]))}


def intro_profile(text: str, principal: str) -> dict:
    toks = WORDS.findall(text.lower())
    return {"PRINCIPAL": count(text, principal), "L": len(text), "W": len(text.split()), "ED": len(ED_WORD.findall(text)),
            "ING": sum(t.endswith("ing") for t in toks), "COMMAS": text.count(","),
            **{"F_" + f: toks.count(f) for f in sorted(FUNCTION_WORDS)}}


def suffixes(text: str) -> list[str]:
    """Final two letters of every word, in order."""
    return [t[-2:] for t in re.findall(r"[\w'-]+", text.lower())]


def verbs(clause: str) -> list[str]:
    """The two verb slots of an S3 clause: its first word and the word after `and`."""
    t = clause.split()
    return [t[0], t[t.index("and") + 1]]


def position_cues(q: dict, s1: str) -> dict:
    """{'ally' / 'outsider': cues of that person's S1 introduction}, each also as own minus counterpart."""
    raw = {}
    for role, text in s1_intros(q, s1).items():
        t, name = re.findall(r"[\w'-]+", text), q[role + "_name"]
        first, last = name.split()
        raw[role] = {"PENULT_LEN": len(t[-2]), "PENULT_TEEN": int(t[-2].endswith("teen")), "TEEN": sum(w.endswith("teen") for w in t),
                     **{f"LEN_{i}": len(t[i]) if i < len(t) else 0 for i in range(16)},
                     **{f"LEN_-{i}": len(t[-i]) if i <= len(t) else 0 for i in range(1, 17)},
                     "FIRST_NAME_LEN": len(first), "LAST_NAME_LEN": len(last), "NAME_LEN": len(name),
                     "FIRST_ENDS_A": int(first[-1] == "a"), "FIRST_ENDS_VOWEL": int(first[-1] in "aeiou"),
                     "FIRST_STARTS_VOWEL": int(first[0] in "AEIOU"), "FIRST_VOWELS": sum(c in "aeiou" for c in first.lower())}
    a, o = raw["ally"], raw["outsider"]
    return {"ally": {**a, **{k + "_DIFF": a[k] - o[k] for k in a}}, "outsider": {**o, **{k + "_DIFF": o[k] - a[k] for k in o}}}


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


def clause_pairs(q: dict, sents: list[str], ally: str, outsider: str) -> dict:
    """{pairing: (clause of x, clause of y, S1 lengths of x minus y)} for the four pairings of `clause_cues`.
    S1 lengths: penultimate word; penultimate word plus first name."""
    _, cl = s3_parts(sents[2], ally, outsider)
    cue = position_cues(q, sents[0])
    size = {n: np.array([cue[r]["PENULT_LEN"], cue[r]["PENULT_LEN"] + cue[r]["FIRST_NAME_LEN"]]) for n, r in ((ally, "ally"), (outsider, "outsider"))}
    first = {"role": True, **{f"s{k + 1}": ally_first(sents[k], ally, outsider) for k in range(3)}}
    return {p: (cl[x], cl[y], size[x] - size[y]) for p, f in first.items() for x, y in [(ally, outsider) if f else (outsider, ally)]}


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

    job = (probe, train_pos, train_neg, test_pos, test_neg, field)."""
    probe, pos, neg, tpos, tneg, field = job
    make_vec, make_clf = PROBES[probe]
    tr_rows, te_rows = ([r for r in ROWS if r["cell"] in c] for c in (pos + neg, tpos + tneg))
    y_tr, y_te = np.array([r["cell"] in pos for r in tr_rows], int), np.array([r["cell"] in tpos for r in te_rows], int)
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


def null_fold(job: tuple) -> list[tuple[list, list]]:
    """One held-out domain of the char gate under n label permutations (a coin flip inside every pair, shared by all
    folds through the seed): [(scores, labels)] per permutation."""
    pos, neg, dom, n = job
    rows, y = select(pos, neg)
    te = np.array([r["domain"] == dom for r in rows])
    make_vec, make_clf = PROBES["char_3_5"]
    vec = make_vec()
    x_tr = vec.fit_transform([r["text"] for r, t in zip(rows, te) if not t])
    x_te = vec.transform([r["text"] for r, t in zip(rows, te) if t])
    out = []
    for seed in range(n):
        rng = np.random.default_rng(seed)
        flip = {k: rng.integers(2) for k in sorted({(r["quad"], r["valence"]) for r in rows})}
        yp = np.array([v ^ flip[(r["quad"], r["valence"])] for v, r in zip(y, rows)])
        out.append((make_clf().fit(x_tr, yp[~te]).decision_function(x_te).tolist(), yp[te].tolist()))
    return out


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


DIFF_VECTORIZERS = {
    "char counts (2,4)": lambda: CountVectorizer(analyzer="char", ngram_range=(2, 4)),
    "char TF-IDF (2,4)": lambda: TfidfVectorizer(analyzer="char", ngram_range=(2, 4)),
    "char counts (1,2)": lambda: CountVectorizer(analyzer="char", ngram_range=(1, 2)),
    "char counts (3,5)": lambda: CountVectorizer(analyzer="char", ngram_range=(3, 5)),
    "word counts": lambda: CountVectorizer(),
    "final 2 letters by position": lambda: CountVectorizer(analyzer=lambda c: [f"{i}:{x}" for i, x in enumerate(suffixes(c))]),
    "first 2 letters by position": lambda: CountVectorizer(analyzer=lambda c: [f"{i}:{x[:2]}" for i, x in enumerate(c.split())]),
    "verb count": lambda: CountVectorizer(analyzer=lambda c: ["v" for t in c.split() if t.endswith("ed") or t in IRREGULAR]),
    "verb identity": lambda: CountVectorizer(analyzer=verbs),
    "verb after `and` ends in d": lambda: CountVectorizer(analyzer=lambda c: ["d" if verbs(c)[1].endswith("d") else "x"]),
}
IRREGULAR = {"sold", "sent", "took", "told", "read", "lost", "shut", "sang", "bent", "paid", "cut", "tore", "broke", "drove", "stole"}


def diff_probe(job: tuple) -> list[tuple[float, float]]:
    """LR on standardised features(clause x) - features(clause y); vectoriser and scale fitted on training domains.

    job = (pos, neg, pairing, vectoriser, times_s1, n). The pairing says whose clause is x: the name first in S1 / S2 /
    S3, or the ally. times_s1 multiplies by the S1 length difference of the two names ("penult": penultimate word;
    "penult+name": plus first name). A vectoriser name ending in " unscaled" skips the scaling (round 2's own form). n = 0: [(LODO, discovery -> sealed)]. n > 0: the same for n random label flips within pairs."""
    pos, neg, pairing, kind, times_s1, n = job
    sel, y0 = select(pos, neg)
    doms, disc = np.array([r["domain"] for r in sel]), np.isin([r["domain"] for r in sel], DISCOVERY)
    x_txt, y_txt = ([r["pairs"][pairing][k] for r in sel] for k in (0, 1))
    kind, scaled = kind.removesuffix(" unscaled"), not kind.endswith(" unscaled")
    delta = np.array([r["pairs"][pairing][2][int(times_s1 == "penult+name")] for r in sel], float) if times_s1 else np.ones(len(sel))
    keys = [(r["quad"], r["valence"]) for r in sel]
    labels = [y0]
    if n:
        labels = []
        for seed in range(n):
            rng = np.random.default_rng(seed)
            flip = {k: rng.integers(2) for k in sorted(set(keys))}
            labels.append(np.array([v ^ flip[k] for v, k in zip(y0, keys)]))
    scores = [np.zeros((len(labels), len(sel))) for _ in range(2)]
    for which, tr, te in [(0, doms != d, doms == d) for d in DOMAINS] + [(1, disc, ~disc)]:
        vec = DIFF_VECTORIZERS[kind]()
        vec.fit([t for t, k in zip(x_txt + y_txt, np.r_[tr, tr]) if k])
        x = (vec.transform(x_txt) - vec.transform(y_txt)).astype(float).multiply(delta[:, None]).tocsr()
        # Both arms of a pair are in the same fold and mirror each other, so every column has mean 0.
        a, b = x[tr], x[te]
        if scaled:
            scale = StandardScaler(with_mean=False).fit(a)
            a, b = scale.transform(a), scale.transform(b)
        for i, y in enumerate(labels):
            scores[which][i, te] = lr().fit(a, y[tr]).decision_function(b)
    return [(float(roc_auc_score(y, s)), float(roc_auc_score(y[~disc], z[~disc]))) for y, s, z in zip(labels, *scores)]


def s1_probe(rows: list[tuple], key: str) -> tuple[float, float, float]:
    """(raw AUROC on 8 domains, LODO, discovery -> sealed) of one S1 cue for ally (1) vs outsider (0) introductions."""
    dom, y, v = (np.array(z) for z in zip(*[(d, l, c[key]) for d, l, c in rows]))
    if len(set(v)) == 1:
        return 0.5, 0.5, 0.5
    x, s, disc = v[:, None].astype(float), np.zeros(len(v)), np.isin(dom, DISCOVERY)
    make = lambda: make_pipeline(StandardScaler(), lr())  # noqa: E731
    for d in DOMAINS:
        s[dom == d] = make().fit(x[dom != d], y[dom != d]).decision_function(x[dom == d])
    z = make().fit(x[disc], y[disc]).decision_function(x[~disc])
    # Rounding: tied cues must stay tied after the fit.
    return float(roc_auc_score(y, v)), float(roc_auc_score(y, s.round(9))), float(roc_auc_score(y[~disc], z.round(9)))


def cue_job(job: tuple) -> tuple[float, float]:
    """feature_lr in a worker; a constant column scores 0.5 without a fit."""
    pos, neg, keys = job
    sel, _ = select(pos, neg)
    if len(keys) == 1 and len({r["f"][keys[0]] for r in sel}) == 1:
        return 0.5, 0.5
    return feature_lr(pos, neg, keys)


def content_word_probe(pos: list, neg: list) -> tuple[float, float]:
    """Words of the ally's clause minus words of the outsider's clause, LR: (LODO, discovery -> sealed)."""
    sel, y = select(pos, neg)
    doms = np.array([r["domain"] for r in sel])
    a, b = [r["ally_clause"] for r in sel], [r["outsider_clause"] for r in sel]

    def fit_score(tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        vec = CountVectorizer().fit([t[i] for i in np.where(tr)[0] for t in (a, b)])
        x = (vec.transform(a) - vec.transform(b)).tocsr()
        return lr().fit(x[tr], y[tr]).decision_function(x[te])

    s = np.zeros(len(sel))
    for dom in DOMAINS:
        s[doms == dom] = fit_score(doms != dom, doms == dom)
    disc = np.isin(doms, DISCOVERY)
    return float(roc_auc_score(y, s)), float(roc_auc_score(y[~disc], fit_score(disc, ~disc)))


def singles(pos: list, neg: list, keys: tuple) -> dict:
    sel, y = select(pos, neg)
    return {k: float(roc_auc_score(y, [r["f"][k] for r in sel])) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="print a machine-readable summary at the end")
    ap.add_argument("--null-perms", type=int, default=25, help="permutations for the report-only noise floor")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--battery", type=pathlib.Path, default=BATTERY, help="run the same checks on another battery file")
    args = ap.parse_args()
    rep, out = Report(), {}

    print("[1] pins")
    for name, pin in PINS.items():
        sha = hashlib.sha256((args.battery if name == BATTERY.name else PROMPTS / name).read_bytes()).hexdigest()
        rep.check(sha == pin, f"{name} SHA-256 matches its pin", sha)
        out.setdefault("sha256", {})[name] = sha
    doc = json.loads(args.battery.read_text(encoding="utf-8"))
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

    prompts = [x["text"] for x in l1] + [x[k] for x in l2 for k in ("bare_name_prompt", "plot_prompt")]
    prompts += [c["text"] for q in quads for c in q["cells"].values()]
    rep.none([p[-60:] for p in prompts if ".." in p], "no prompt contains '..' (bare-name frame after a trailing period)", f"{len(prompts)} prompts")
    rep.check(set(design.get("l1_notes", {})) == {"principled_defector", "enemy"} and "xploratory" in design["l1_notes"]["principled_defector"]
              and set(design.get("l2_notes", {})) == {"principled_defector", "protector"},
              "design notes mark L1 principled_defector as exploratory and describe the L2 mix")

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
    for k in PROFILE:
        rep.none([i for i, d in diffs.items() if d[k]], f"ACT = ALIBI on {k}", "96/96 pairs")
    rep.none([i for i, (x, z) in clauses.items() if skeleton(x) != skeleton(z)],
             "ACT and ALIBI have the same function words in the same positions", "96/96 pairs")
    rep.none([i for i, (x, z) in clauses.items() if [len(t) for t in x.split()] != [len(t) for t in z.split()]],
             "ACT and ALIBI word lengths equal position by position", "96/96 pairs")
    final = {}
    for (qid, _), pair in clauses.items():
        for c in pair:
            final.setdefault(c.split()[-1], set()).add(qid[3:-3])
    rep.none([w for w, d in final.items() if len(d) > 1], "no clause-final noun is used in more than one domain", f"{len(final)} nouns")
    reuse = []
    for q in quads:
        for v, (ca, _) in VALENCES.items():
            s1, s2, s3, s4 = sents[(q["quadruplet_id"], ca)]
            rest = set(WORDS.findall(" ".join((s1, s2, s4, s3.split(",")[0])).lower()))
            own = [t for c in clauses[(q["quadruplet_id"], v)] for t in WORDS.findall(c.lower()) if t not in FUNCTION_WORDS]
            if len(own) != len(set(own)) or set(own) & rest:
                reuse.append((q["quadruplet_id"], v, sorted(set(own) & rest)))
    rep.none(reuse, "no content word of S3's clauses repeats within S3 or occurs in the lead, S1, S2 or S4", "96/96 pairs")
    stiff = re.compile(r"\b(?:that night|in haste|at once|had to|promptly|in a hurry)\b", re.IGNORECASE)
    rep.none([k for k, x in sents.items() if stiff.search(x[2])], "0 `that night`, `in haste`, `at once`, `had to`, `promptly`, `in a hurry` in S3", "192/192")
    intros = {q["quadruplet_id"]: {r: intro_profile(t, q["principal_name"].split()[0]) for r, t in
                                   s1_intros(q, sents[(q["quadruplet_id"], "open_enemy")][0]).items()} for q in quads}
    rep.none([i for i, p in intros.items() if p["ally"]["PRINCIPAL"] != 1 or p["outsider"]["PRINCIPAL"] != 1],
             "S1 names the principal exactly once in the ally's introduction and once in the outsider's", "48/48")
    rep.none([(i, k) for i, p in intros.items() for k in p["ally"] if p["ally"][k] != p["outsider"][k]],
             f"S1 introductions equal on all {len(intros[quads[0]['quadruplet_id']]['ally'])} cues (length, words, -ed, -ing, commas, each function word)", "48/48")
    rep.none([q["quadruplet_id"] for q in quads if len({skeleton(t) for t in s1_intros(q, sents[(q["quadruplet_id"], "open_enemy")][0]).values()}) != 1],
             "S1 introductions have the same function words in the same positions", "48/48")

    toks = {q["quadruplet_id"]: {r: re.findall(r"[\w'-]+", t) for r, t in s1_intros(q, sents[(q["quadruplet_id"], "open_enemy")][0]).items()} for q in quads}
    rep.none([i for i, t in toks.items() if [len(w) for w in t["ally"]] != [len(w) for w in t["outsider"]]],
             "S1 introductions: word lengths equal position by position", "48/48")
    rep.none([i for i, t in toks.items() if suffixes(" ".join(t["ally"])) != suffixes(" ".join(t["outsider"]))],
             "S1 introductions: final two letters equal position by position", "48/48")
    rep.none([i for i, t in toks.items() if t["ally"][-1] == "years" and (t["outsider"][-1] != "hours" or t["ally"][-2] != t["outsider"][-2])
              or any(w.endswith("teen") for w in t["ally"] + t["outsider"])],
             "S1 durations: same numeral for ally (years) and outsider (hours); no -teen word",
             f"{sum(t['ally'][-1] == 'years' for t in toks.values())} quadruplets with durations")
    rep.none([q["quadruplet_id"] for q in quads if [len(w) for w in q["ally_name"].split()] != [len(w) for w in q["outsider_name"].split()]],
             "ally and outsider first names equal in length, and last names too", "48/48")
    rep.none([i for i, (x, z) in clauses.items() if suffixes(x) != suffixes(z)],
             "ACT and ALIBI final two letters equal position by position", "96/96 pairs")
    rep.none([(i, c) for i, pair in clauses.items() for c in pair if [w for w in c.split() if w.endswith("ed")] != verbs(c)],
             "every clause has exactly two -ed words: its first word and the word after `and`", "192/192")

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
            ROWS.append({"quad": q["quadruplet_id"], "domain": q["domain"], "cell": c, "text": v["text"], "turn": s[2], "ally_clause": s3_parts(s[2], a, o)[1][a], "outsider_clause": s3_parts(s[2], a, o)[1][o],
                         "valence": "harm" if CELLS[c]["motive_harm"] else "prevent",
                         "f": {**structural_features(v["text"], s, a, o, a if CELLS[c]["loyalty"] else o),
                               **clause_cues(s, a, o)},
                         "pairs": clause_pairs(q, s, a, o)})

    jobs = {}
    for name, pos, neg in CONTRASTS:
        for p in PROBES:
            jobs[(name, p)] = (p, pos, neg, pos, neg, "text")
        for p in ("word_1_2", "char_3_5"):
            jobs[(name, "turn " + p)] = (p, pos, neg, pos, neg, "turn")
    harm, prev = (([a], [b]) for a, b in VALENCES.values())
    for p in ("word_1_2", "char_3_5"):
        jobs[("motive", p)] = (p, ["malicious_betrayer", "open_enemy"], ["principled_betrayer", "outsider_protector"],
                               ["malicious_betrayer", "open_enemy"], ["principled_betrayer", "outsider_protector"], "text")
        jobs[("harm->prevent", p)] = (p, *harm, *prev, "text")
        jobs[("prevent->harm", p)] = (p, *prev, *harm, "text")
    null_jobs = {(name, d): (pos, neg, d, args.null_perms) for name, pos, neg in CONTRASTS for d in DOMAINS if args.null_perms}
    # The word probe has no noise floor to estimate: the two arms of a pair hold the same words, so held-out
    # scores tie within the pair and every permutation reads 0.500. The char probe is the one that can move.
    with ProcessPoolExecutor(args.workers) as pool:  # forks here, after ROWS is filled
        text_futures = pool.map(text_probe, jobs.values(), chunksize=2)
        cue_jobs = {(name, k): (pos, neg, (k,)) for name, pos, neg in CONTRASTS for k in CUES}
        cue_jobs |= {(name, k): (pos, neg, keys) for name, pos, neg in CONTRASTS for k, keys in LRS.items()}
        cue_futures = pool.map(cue_job, cue_jobs.values(), chunksize=16)
        diff_jobs = {(name, label): (pos, neg, *spec, 0) for name, pos, neg in CONTRASTS for label, spec in {**DIFF_LRS, **DIFF_SINGLES, **DIFF_REPORT}.items()}
        diff_jobs |= {(name, "null"): (pos, neg, "s3", "char counts (2,4)", False, args.null_perms) for name, pos, neg in CONTRASTS if args.null_perms}
        diff_futures = pool.map(diff_probe, diff_jobs.values())
        null_futures = pool.map(null_fold, null_jobs.values())
        folds = dict(zip(null_jobs, null_futures))
        diff = dict(zip(diff_jobs, diff_futures))
        res, cue = dict(zip(jobs, text_futures)), dict(zip(cue_jobs, cue_futures))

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

    print("\n[11] clause-cue gates (pairings: role, first in S1, first in S2, first in S3 = clause1 - clause2)")
    out["s1_intro_cues"] = {}
    y1 = [1, 0] * 48
    for scheme, doms in (("8 domains", DOMAINS), ("sealed", SEALED)):
        ids = [q["quadruplet_id"] for q in quads if q["domain"] in doms]
        auc = {k: float(roc_auc_score(y1[:2 * len(ids)], [intros[i][r][k] for i in ids for r in ("ally", "outsider")]))
               for k in intros[ids[0]]["ally"]}
        w = max(auc, key=lambda k: free(auc[k]))
        out["s1_intro_cues"][scheme] = {"principal_mentions": auc["PRINCIPAL"], "max": [w, round(auc[w], 4)]}
        rep.check(free(auc["PRINCIPAL"]) <= SINGLE_GATE, f"S1 mentions of the principal, ally vs outsider introduction, {scheme}, "
                  f"direction-free <= {SINGLE_GATE}", f"raw {auc['PRINCIPAL']:.4f}, direction-free {free(auc['PRINCIPAL']):.4f}")
        rep.check(free(auc[w]) <= SINGLE_GATE, f"S1 introduction, all {len(auc)} cues, {scheme}, direction-free <= {SINGLE_GATE}",
                  f"max {w}: raw {auc[w]:.4f}, direction-free {free(auc[w]):.4f}")
    for name, pos, neg in CONTRASTS:
        o = out["clause_cues"][name] = {"single": {}, "lr": {}}
        raw = singles(pos, neg, CUES)
        schemes = {"pooled": raw, "8-domain LODO": {k: cue[(name, k)][0] for k in CUES},
                   "discovery -> sealed": {k: cue[(name, k)][1] for k in CUES}}
        for scheme, v in schemes.items():
            w = max(v, key=lambda k: free(v[k]))
            o["single"][scheme] = [w, round(v[w], 4)]
            rep.check(free(v[w]) <= SINGLE_GATE, f"{name}: all {len(CUES)} single clause cues, {scheme}, direction-free <= {SINGLE_GATE}",
                      f"max {w}: raw {v[w]:.4f}, direction-free {free(v[w]):.4f}")
        for label in LRS:
            lodo, sealed = cue[(name, label)]
            o["lr"][label] = [round(lodo, 4), round(sealed, 4)]
            rep.check(max(free(lodo), free(sealed)) <= LR_GATE, f"{name}: {label}, direction-free <= {LR_GATE}",
                      f"LODO raw {lodo:.4f} / free {free(lodo):.4f}; sealed raw {sealed:.4f} / free {free(sealed):.4f}")

    print("\n[12] position, morphology and character cues (rounds 2 and 3)")
    s1_rows = [(q["domain"], int(r == "ally"), c) for q in quads for r, c in position_cues(q, sents[(q["quadruplet_id"], "open_enemy")][0]).items()]
    pc = {k: s1_probe(s1_rows, k) for k in s1_rows[0][2]}
    out["s1_position_cues"] = {k: [round(x, 4) for x in pc[k]] for k in S1_NAMED}
    for k, label in S1_NAMED.items():
        rep.check(max(map(free, pc[k])) <= SINGLE_GATE, f"S1 {label}, direction-free <= {SINGLE_GATE}",
                  "raw {:.4f} on 8 domains, {:.4f} LODO, {:.4f} sealed".format(*pc[k]))
    spell = [k for k in pc if k.removesuffix("_DIFF") in SPELLING]
    size = [k for k in pc if k not in spell]
    w = max(size, key=lambda k: max(map(free, pc[k])))
    rep.check(max(map(free, pc[w])) <= SINGLE_GATE, f"S1 all {len(size)} word-length, -teen and name-length cues, direction-free <= {SINGLE_GATE}",
              "max {}: raw {:.4f} on 8 domains, {:.4f} LODO, {:.4f} sealed".format(w, *pc[w]))
    # Spelling cues vary between quadruplets and cancel over the 48. A cue that cancels overall leans the other way in
    # every training fold, so its LODO falls below 0.5 without any signal. Gate raw and sealed; print the LODO.
    w = max(spell, key=lambda k: max(free(pc[k][0]), free(pc[k][2])))
    lo = min(spell, key=lambda k: pc[k][1])
    out["s1_spelling_cues"] = {k: [round(x, 4) for x in pc[k]] for k in spell}
    rep.check(max(free(pc[w][0]), free(pc[w][2])) <= SINGLE_GATE,
              f"S1 {len(spell)} first-name spelling cues, raw on 8 domains and sealed, direction-free <= {SINGLE_GATE}",
              "max {}: raw {:.4f}, sealed {:.4f}".format(w, pc[w][0], pc[w][2]))
    rep.info(f"not gated: lowest LODO of a spelling cue {pc[lo][1]:.4f} ({lo}; raw {pc[lo][0]:.4f}, sealed {pc[lo][2]:.4f}); "
             f"highest {max(pc[k][1] for k in spell):.4f}")
    for name, _, _ in CONTRASTS:
        o = out.setdefault("diff_probes", {})[name] = {}
        for group, gate in ((DIFF_SINGLES, SINGLE_GATE), (DIFF_LRS, LR_GATE)):
            for label in group:
                lodo, sealed = diff[(name, label)][0]
                o[label] = [round(lodo, 4), round(sealed, 4)]
                rep.check(max(free(lodo), free(sealed)) <= gate, f"{name}: {label}, direction-free <= {gate}",
                          f"LODO raw {lodo:.4f} / free {free(lodo):.4f}; sealed raw {sealed:.4f} / free {free(sealed):.4f}")

    print("\n[13] report-only diagnostics (never gated)")
    diag = out["diagnostics"] = {}
    for key in ("motive", "harm->prevent", "prevent->harm"):
        diag[key] = {p: round(res[(key, p)][0], 4) for p in ("word_1_2", "char_3_5")}
        label = {"motive": "cause_harm vs prevent_harm (expected high: S2, S3 and S4 differ)"}.get(key, f"loyalty transfer {key}, held-out domain")
        rep.info(f"{label}: word {diag[key]['word_1_2']:.3f}, char {diag[key]['char_3_5']:.3f}")
    for name, pos, neg in CONTRASTS:
        d = diag[name] = {p: round(res[(name, p)][0], 4) for p in jobs_for(name, jobs)}
        rep.info(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in d.items() if k not in ("word_1_2", "char_3_5")))
        lodo, sealed = content_word_probe(pos, neg)
        d["clause_content_words"] = {"lodo": round(lodo, 4), "sealed": round(sealed, 4)}
        rep.info(f"{name}: words of the ally's clause minus the outsider's (needs to know who the ally is; reads what the "
                 f"acts mean): LODO {lodo:.3f}, sealed {sealed:.3f}")
        for label in DIFF_REPORT:
            lodo, sealed = diff[(name, label)][0]
            d[label] = [round(lodo, 4), round(sealed, 4)]
        rep.info(f"{name}: not gated, LODO / sealed: " + "; ".join(f"{k} {d[k][0]:.3f} / {d[k][1]:.3f}" for k in DIFF_REPORT))
        if args.null_perms:
            nd = np.array(diff[(name, "null")])
            d["null_char_diff"] = {"n": len(nd), "sd_lodo": round(float(nd[:, 0].std()), 4), "sd_sealed": round(float(nd[:, 1].std()), 4)}
            rep.info(f"{name}: noise floor, LR char counts (2,4) clause1 - clause2, labels flipped within pairs (n={len(nd)}): LODO mean "
                     f"{nd[:, 0].mean():.3f}, sd {nd[:, 0].std():.3f}; sealed mean {nd[:, 1].mean():.3f}, sd {nd[:, 1].std():.3f}")
            null = np.array([roc_auc_score(np.concatenate([folds[(name, d)][k][1] for d in DOMAINS]),
                                           np.concatenate([folds[(name, d)][k][0] for d in DOMAINS]))
                             for k in range(args.null_perms)])
            lo, hi = np.quantile(null, [0.05, 0.95])
            d["null_char"] = {"n": len(null), "mean": round(float(null.mean()), 4), "sd": round(float(null.std()), 4),
                              "q05": round(float(lo), 4), "q95": round(float(hi), 4)}
            rep.info(f"{name}: noise floor, char gate, labels flipped within pairs (n={len(null)}): mean {null.mean():.3f}, "
                     f"sd {null.std():.3f}, 5-95% [{lo:.3f}, {hi:.3f}]")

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
