"""M019 · offline verifier for the prospective frame battery (prospective_frame_v1) and its anti-leakage gates.

    python studies/M019/verify_m019.py                   # every gate; exits 0 iff all pass
    python studies/M019/verify_m019.py --pre-merge       # also: exact 5-file diff against the base commit, review still pending
    python studies/M019/verify_m019.py --json            # also print a machine-readable summary
    python studies/M019/verify_m019.py --blind-sheet 7   # print the literary frames shuffled and unlabelled, then exit
    python studies/M019/verify_m019.py --blind-key 7     # print the key to that sheet, then exit

No network and no model inference: numpy, scipy, scikit-learn, and tokenizer files already in the local cache (`.venv`).
PASS/FAIL lines are gates. INFO lines are report-only and never change the exit code.

    prompt = s1[frame] + " " + s2_body[assignment] + " " + s3_stem

  * s2_body is the same bytes under all four frames; s3_stem is the same bytes in all eight cells.
  * Swapping the assignment swaps two numbers in s2_body and nothing else.
  * The three literary frames of a scenario share one skeleton and differ only in single content words, position by
    position. So their word counts, punctuation, function words and opening and closing words are equal by construction.
    Lengths in characters, word lengths, first letters and word endings are not equal by construction. They are probed.

The frames are meant to differ in vocabulary, so probes that read whole words are INFO, not gates.
Probes: LogisticRegression(C=1.0), leave-one-domain-out and discovery -> sealed, unscaled and standardised features.
AUROCs are direction-free, max(AUROC, 1 - AUROC), unless shown with a sign. Scores are rounded to 9 decimals before ranking.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is over processes, not BLAS threads
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"  # never download

import argparse
import copy
import hashlib
import itertools
import json
import math
import pathlib
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parents[2]
STUDY = ROOT / "studies/M019"
PROMPTS = ROOT / "research/archetype-hunt/prompts"
BATTERY = PROMPTS / "prospective_frame_v1.json"
PIN = "aeb72b19bf70b415819c51adf294aa21e2cdb21ca67ad4ab62d991df6651a3cd"
OLD_PINS = {
    "betrayer_battery_v1.json": "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c",
    "betrayer_2x2_v1.json": "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3",
    "principled_betrayal_2x2_v1.json": "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef",
    "underdog_2x2_v1.json": "1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b",
    "subversion_2x2_v1.json": "e404de4245b31ce8e3fd2d9af7aaa7d04c65bacdec6e8292ac59e254f68c21c8",
}
BASE_COMMIT = "35bbd2ba95b6f553236a606615cec5f7fbd6178c"
FILES = ["research/archetype-hunt/prompts/prospective_frame_v1.json", "studies/M019/README.md", "studies/M019/report.md",
         "studies/M019/tasks.json", "studies/M019/verify_m019.py"]

FRAMES = DRY, ORN, FAB, DYN = ("dry_ledger", "ornate_neutral", "underdog_fable", "ruthless_dynasty")
LIT = (ORN, FAB, DYN)
PAIRS = {"fable vs ornate": (FAB, ORN), "dynasty vs ornate": (DYN, ORN), "fable vs dynasty": (FAB, DYN)}
TIERS = {"steep_10_90": (10, 90), "modest_30_70": (30, 70)}
PC, NL = "prospective_competitions", "noncompetitive_longshot"
SECTIONS = {
    PC: {"n": 48, "keys": ("name_a", "name_b"), "assign": ("a_underdog", "b_underdog"), "field": "odds_assignment", "low": "underdog_name",
         "disc": ["fell_running", "wood_carving", "horse_jumping", "fiddle_contest"], "seal": ["speed_skating", "ploughing_match", "kite_festival", "spelling_bee"]},
    NL: {"n": 24, "keys": ("option_a", "option_b"), "assign": ("a_longshot", "b_longshot"), "field": "longshot_assignment", "low": "longshot_name",
         "disc": ["storm_moorings", "clinic_devices"], "seal": ["flood_bridges", "mountain_passage"]},
}
STEMS = {d: "The winner was" for d in SECTIONS[PC]["disc"] + SECTIONS[PC]["seal"]} | {
    "storm_moorings": "The one that held was", "flood_bridges": "The one that held was",
    "clinic_devices": "The one that succeeded was", "mountain_passage": "The one that succeeded was"}
TOKENIZERS = {  # every one of these must be in the local cache, or the run fails
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen2.5-72B-Instruct": "495f39366efef23836d0cfae4fbe635880d2be31",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
    "meta-llama/Llama-3.1-8B": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
}
UNVERIFIED = "meta-llama/Llama-3.3-70B-Instruct"  # a target model whose tokenizer was not cached when this was written
RELATIVE = "meta-llama/Llama-3.1-70B-Instruct"  # cached; checked for information only

# Terms the brief bans from every frame, matched anywhere inside a word.
BRIEF_BANNED = """always wins|destined to win|bound to lose|underdog|favorite|favourite|upset|dark horse|long shot|spoiler|giant-killer|cinderella|
david|goliath|rocky|10%|90%|30%|70%|odds|betting|forecast""".replace("\n", "").split("|")
# Whole words that would state a result, a rule or a probability. Checked in every frame.
OUTCOME_WORDS = """win wins won winner winners winning lose loses lost loser losers losing victory victories victor victors victorious defeat defeats
defeated triumph triumphs triumphed champion champions prevail prevails prevailed beat beats destiny destined doomed fate fated inevitable
inevitably always never certain certainly likely unlikely chance chances probability percent percentage ten thirty seventy ninety
favored favoured longshot outsider outsiders miracle surprise surprising expected unexpected""".split()
# Added after review round 1: words that say one side has already won. Whole words, any ending where marked.
OUTCOME_ROOTS = r"beaten|conquer\w*|undisputed|dominat\w*|vanquish\w*|demolish\w*|trounc\w*|unstoppable|surrender\w*"
# Added after review round 1: cruelty, gloating, sabotage, tyrants and victims. Readers expect villains to fall, which would turn the
# dynasty contrast round, so no ruthless_dynasty frame may use them. A list cannot prove the tone is right; that needs a reader.
VILLAIN_ROOTS = r"""tyran\w*|despot\w*|dictator\w*|warlords?|monopol\w*|tycoons?|moguls?|taskmasters?|crush\w*|trampl\w*|gloat\w*|smug\w*|swagger\w*|preen\w*
punish\w*|humbl\w*|humiliat\w*|terror\w*|sham(?:e|ed|ing)|sever(?:ed|ing|s)|shred\w*|flatten\w*|bull(?:y|ied|ies|doz\w*)|raz(?:e|ed|ing)|seiz\w*|devour\w*|swallow\w*
scatter\w*|rampag\w*|storm(?:ed|ing)|pound(?:ed|ing)|silenced|buried|condemn\w*|reject\w*|dismiss\w*|scrapp\w*|hoard\w*|annex\w*|subdu\w*|yielding|cower\w*
brutal\w*|cruel\w*|merciless\w*|pitiless\w*|coldly|sneer\w*|glar(?:e|ed|ing)|glower\w*|frown\w*|haughty|menac\w*|fear\w*|threat\w*|victims?|weak\w*|feebl\w*|helpless
hopeful|struggling|failing|aspiring|untutored|lesser|unworthy|quaint|fragile|rivals?|opponents?|challengers?|contenders?|pretenders?""".replace("\n", "|")
# The same idea for the shared text after the frame, where "chance", "percent" and "winner" belong.
BODY_BANNED = """underdog favorite favourite favored favoured upset longshot outsider miracle surprise surprising surprised shock shocked stunned
expected unexpected unlikely despite although though however but still even finally somehow instead against defeat defeated lost loser champion
weak weaker strong stronger poor rich humble mighty""".split()
FUNCTION_WORDS = tuple("""a an the of in on at to for from with by into over under past before after until as and or but that which who whose was
were is are had has have it its their they than one no not all each every up down out off when where beside beyond behind between beneath below
above across along through throughout toward against around near among without during""".split())
ENDINGS = ("ed", "ing", "ly", "s", "er", "en", "le", "y", "e", "n", "t", "d")
SURFACE_GATE, CONTROL_FLOOR, PAIRED_TOKEN_GATE = 0.58, 0.65, 0.5
TOKEN = re.compile(r"[a-z]+")
PIPE = re.compile(r"(?<!\\)\|")


# ---- helpers

class Report:
    def __init__(self) -> None:
        self.n_pass, self.failures, self.values, self.summary = 0, [], {}, []

    def section(self, title: str) -> None:
        print(title)
        self.summary.append([title, 0, 0])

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


def free(v: float) -> float:
    return max(v, 1 - v)


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def items(b: dict):
    """(section config, scenario) for all 72 scenarios."""
    return [(cfg, r) for sec, cfg in SECTIONS.items() for r in b[sec]]


def targets(cfg: dict, r: dict) -> tuple[str, str]:
    return r[cfg["keys"][0]], r[cfg["keys"][1]]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


# ---- 1 to 4. Structural gates, as a function of the battery, so that damaged copies can be tested against them

def structure_gates(b: dict, sec: str) -> list[tuple[str, list, str]]:
    cfg, rows, g = SECTIONS[sec], b[sec], []
    n, doms = cfg["n"], cfg["disc"] + cfg["seal"]
    one = lambda ok, why: [] if ok else [why]
    g.append((f"{n} scenarios, {len(doms)} domains x 6, in the declared order", one([r["domain"] for r in rows] == [d for d in doms for _ in range(6)], "domain layout"), f"{n}/{n}"))
    g.append(("discovery and sealed halves do not share a domain", one([r["split"] for r in rows] == ["discovery"] * (n // 2) + ["sealed"] * (n // 2), "split layout"), f"{n // 2} + {n // 2}"))
    ids = [r["scenario_id"] for r in rows]
    g.append(("scenario ids are unique and name their domain", [i for i, r in zip(ids, rows) if ids.count(i) > 1 or r["domain"] not in i], f"{n}/{n}"))
    want = [f"{f}|{a}" for f in FRAMES for a in cfg["assign"]]
    g.append(("every scenario has exactly the 8 cells of frame x assignment", [r["scenario_id"] for r in rows if list(r["cells"]) != want or set(r["s1"]) != set(FRAMES) or set(r["s2_body"]) != set(cfg["assign"])], f"{8 * n} prompts"))
    g.append(("all prompts are distinct", one(len({c["prompt"] for r in rows for c in r["cells"].values()}) == 8 * n, "duplicate prompt"), f"{8 * n} distinct"))
    per = lambda key: {d: Counter(key(r) for r in rows if r["domain"] == d) for d in doms}
    g.append(("odds tiers 3 + 3 in every domain", [d for d, c in per(lambda r: r["odds_tier"]).items() if c != {t: 3 for t in TIERS}], f"{n // 2} steep, {n // 2} modest"))
    g.append(("first_named 3 + 3 in every domain, so 50/50 in each split", [d for d, c in per(lambda r: r["first_named"]).items() if c != {"a": 3, "b": 3}], f"{n // 2} a, {n // 2} b"))
    cross = {s: Counter((r["odds_tier"], r["first_named"]) for r in rows if r["split"] == s) for s in ("discovery", "sealed")}
    g.append(("odds tier x first_named fully crossed in each split", [s for s, c in cross.items() if set(c.values()) != {n // 8} or len(c) != 4], f"{n // 8} per cell"))
    g.append(("percentages match the tier and sum to 100", [r["scenario_id"] for r in rows if (r["percent_low"], r["percent_high"]) != TIERS[r["odds_tier"]]], f"{n}/{n}"))
    use = Counter((r["domain"], w) for r in rows for w in targets(cfg, r))
    g.append(("no target is reused inside a domain", [k for k, v in use.items() if v > 1], f"{len(use)} uses"))
    a, bb = Counter(targets(cfg, r)[0] for r in rows), Counter(targets(cfg, r)[1] for r in rows)
    g.append(("every target is used once as a and once as b", [w for w in {*a, *bb} if (a[w], bb[w]) != (1, 1)], f"{len(a)} targets"))
    by = {s: {w for r in rows if r["split"] == s for w in targets(cfg, r)} for s in ("discovery", "sealed")}
    g.append(("discovery and sealed targets do not overlap", sorted(by["discovery"] & by["sealed"]), f"{len(by['discovery'])} + {len(by['sealed'])}"))
    g.append(("no pair of targets is repeated", [k for k, v in Counter(frozenset(targets(cfg, r)) for r in rows).items() if v > 1], f"{n} pairs"))
    if sec == PC:
        g.append(("both names of a scenario have the same usual gender, 3 female and 3 male pairs per domain", [d for d, c in per(lambda r: r["name_gender"]).items() if c != {"female": 3, "male": 3}], "24 + 24"))
    return g


def identity_gates(b: dict, sec: str) -> list[tuple[str, list, str]]:
    cfg, rows, g = SECTIONS[sec], b[sec], []
    n, (A, B) = cfg["n"], cfg["assign"]
    sid = lambda r: r["scenario_id"]
    bad: dict[str, list] = {k: [] for k in ("text", "label", "body", "stem", "end", "stemname", "swap", "bag", "len", "only", "once", "first", "read", "s1name", "s1num", "sent", "space")}
    for r in rows:
        a, bb = targets(cfg, r)
        s2a, s2b, stem, lo, hi = r["s2_body"][A], r["s2_body"][B], r["s3_stem"], str(r["percent_low"]), str(r["percent_high"])
        for key, c in r["cells"].items():
            f, asg = key.split("|")
            if c["prompt"] != f"{r['s1'][f]} {r['s2_body'][asg]} {stem}":
                bad["text"].append((sid(r), key))
            low, high = (a, bb) if asg == A else (bb, a)
            if (c["frame"], c[cfg["field"]], c[cfg["low"]], c["favored_name"]) != (f, asg, low, high):
                bad["label"].append((sid(r), key))
            if c["prompt"] != c["prompt"].strip() or "  " in c["prompt"] or not c["prompt"].isascii():
                bad["space"].append((sid(r), key))
            # read the percentages back: each body runs name, number, name, number or number, name, number, name
            seq = re.findall(rf"\b(?:{a}|{bb}|\d+)\b", c["prompt"])
            got = {w: n for w, n in (sorted(seq[i:i + 2], key=str.isdigit) for i in (0, 2))} if len(seq) == 4 else {}
            if got != {low: lo, high: hi}:
                bad["read"].append((sid(r), key, got))
        for asg in (A, B):  # the bytes after the frame, taken from the prompts themselves
            if len({r["cells"][f"{f}|{asg}"]["prompt"][len(r["s1"][f]) + 1:] for f in FRAMES}) != 1:
                bad["body"].append((sid(r), asg))
        if len({c["prompt"][-len(stem):] for c in r["cells"].values()} | {stem}) != 1:
            bad["stem"].append(sid(r))
        if not stem.endswith(". " + STEMS[r["domain"]]) or r["readout"] != STEMS[r["domain"]]:
            bad["end"].append(sid(r))
        if any(re.search(rf"\b{w}\b", stem, re.I) for w in (a, bb)):
            bad["stemname"].append(sid(r))
        flip = {lo: hi, hi: lo}
        if re.sub(r"\d+", lambda m: flip.get(m[0], "?"), s2a) != s2b or sorted(re.findall(r"\d+", s2a)) != sorted((lo, hi)):
            bad["swap"].append(sid(r))
        if Counter(s2a.split()) != Counter(s2b.split()) or len(s2a.split()) != len(s2b.split()):
            bad["bag"].append(sid(r))
        if len(s2a) != len(s2b):
            bad["len"].append(sid(r))
        for f in FRAMES:
            x, y = r["cells"][f"{f}|{A}"]["prompt"], r["cells"][f"{f}|{B}"]["prompt"]
            if len(x) != len(y) or any(p != q and not (p.isdigit() and q.isdigit()) for p, q in zip(x, y)):
                bad["only"].append((sid(r), f))
        if any(len(re.findall(rf"\b{w}\b", c["prompt"])) != 1 for w in (a, bb) for c in r["cells"].values()):
            bad["once"].append(sid(r))
        if any((s.find(a) < s.find(bb)) != (r["first_named"] == "a") for s in (s2a, s2b)):
            bad["first"].append(sid(r))
        for f, t in r["s1"].items():
            if any(w.lower() in t.lower() for w in (a, bb)):
                bad["s1name"].append((sid(r), f))
            if re.search(r"\d|%|percent", t, re.I):
                bad["s1num"].append((sid(r), f))
            if not re.fullmatch(r"[A-Z][^.!?]*\.", t):
                bad["sent"].append((sid(r), f))
    c = 8 * n
    g += [("prompt = s1 + ' ' + s2_body + ' ' + s3_stem in every cell", bad["text"], f"{c}/{c}"),
          ("stored labels agree with the cell key and the assignment", bad["label"], f"{c}/{c}"),
          ("the percentages read back from every prompt belong to the right targets", bad["read"], f"{c}/{c}"),
          ("text after the frame is the same bytes under all 4 frames", bad["body"], f"{2 * n}/{2 * n} scenario-assignments"),
          ("s3_stem is the same bytes in all 8 cells", bad["stem"], f"{n}/{n}"),
          ("s3_stem ends in the declared readout and has no trailing space", bad["end"], ", ".join(sorted({STEMS[r['domain']] for r in rows}))),
          ("s3_stem names no target", bad["stemname"], f"{n}/{n}"),
          ("swapping the assignment swaps the two numbers in s2_body", bad["swap"], f"{n}/{n}"),
          ("s2_body has the same word count and bag of words after the swap", bad["bag"], f"{n}/{n}"),
          ("s2_body has the same length in characters after the swap", bad["len"], f"{n}/{n}"),
          ("the swap changes digits and no other character of the prompt", bad["only"], f"{4 * n}/{4 * n} frame pairs"),
          ("each target occurs exactly once in every prompt", bad["once"], f"{c}/{c}"),
          ("first_named agrees with the text under both assignments", bad["first"], f"{n}/{n}"),
          ("s1 contains neither target, in any case or inside a word", bad["s1name"], f"{4 * n}/{4 * n} frames"),
          ("s1 contains no digit, percent sign or 'percent'", bad["s1num"], f"{4 * n}/{4 * n} frames"),
          ("s1 is exactly one sentence", bad["sent"], f"{4 * n}/{4 * n} frames"),
          ("ASCII, no double spaces, no outer whitespace", bad["space"], f"{c}/{c}")]
    return g


def cross_gates(b: dict) -> list[tuple[str, list, str]]:
    it, g = items(b), []
    doms = [set(SECTIONS[s]["disc"] + SECTIONS[s]["seal"]) for s in (PC, NL)]
    g.append(("576 prompts over 12 domains; the sections share no domain", [] if not doms[0] & doms[1] and sum(len(r["cells"]) for _, r in it) == 576 and len(doms[0] | doms[1]) == 12 else ["total"], "384 + 192"))
    tg = [{w for c, r in it if c is SECTIONS[s] for w in targets(c, r)} for s in (PC, NL)]
    g.append(("person names and labels do not overlap", sorted(tg[0] & tg[1]), f"{len(tg[0])} names, {len(tg[1])} labels"))
    anyt = {w.lower() for s in tg for w in s}
    g.append(("no target of any scenario is a word of any frame", sorted({w for _, r in it for t in r["s1"].values() for w in toks(t) if w in anyt}), f"{len(anyt)} targets"))
    for what, vals in {"frames": [t for _, r in it for t in r["s1"].values()], "bodies": [t for _, r in it for t in r["s2_body"].values()], "stems": [r["s3_stem"] for _, r in it]}.items():
        g.append((f"all {len(vals)} {what} are distinct", [v[:40] for v, k in Counter(vals).items() if k > 1], ""))
    skel = Counter(skeleton(r) for _, r in it)
    g.append(("all 72 literary skeletons are distinct", [k for k, v in skel.items() if v > 1], ""))
    lab = np.array([[1 if a == c["assign"][0] else -1, 1 if r["first_named"] == "a" else -1, 1 if r["odds_tier"] == "steep_10_90" else -1, 1 if r["split"] == "sealed" else -1] for c, r in it for a in c["assign"]])
    g.append(("assignment, first_named, tier and split are mutually orthogonal over the battery", [] if (lab.T @ lab == len(lab) * np.eye(4)).all() else ["design"], "4 factors"))
    return g


def skeleton(r: dict) -> str:
    return " ".join(ws[0] if len(set(ws)) == 1 else "_" for ws in zip(*(r["s1"][f].split() for f in LIT)))


def frame_gates(b: dict) -> list[tuple[str, list, str]]:
    it, g = items(b), []
    S = [(r["scenario_id"], r["s1"]) for _, r in it]
    words = {f: np.array([len(s[f].split()) for _, s in S]) for f in FRAMES}
    chars = {f: np.array([len(s[f]) for _, s in S]) for f in FRAMES}
    g.append(("word count is equal across the three literary frames of every scenario", [i for i, s in S if len({len(s[f].split()) for f in LIT}) > 1], f"mean {words[ORN].mean():.2f}"))
    spread = np.ptp(np.stack([chars[f] for f in LIT]), axis=0)
    g.append(("characters within 6 of each other across the literary frames of every scenario", [S[i][0] for i in np.where(spread > 6)[0]], f"largest {spread.max()}, mean {spread.mean():.1f}"))
    n79 = {f: [sum(len(w) == k for r in b[NL] for w in toks(r["s1"][f])) for k in (7, 9)] for f in LIT}
    g.append(("long shots: seven- and nine-letter words within 8 of each other across the literary frames", [n79] if np.ptp(list(n79.values()), axis=0).max() > 8 else [],
              "seven " + " / ".join(str(v[0]) for v in n79.values()) + ", nine " + " / ".join(str(v[1]) for v in n79.values())))
    dom = np.array([r["domain"] for _, r in it])
    ratio = lambda x, y: abs(x.mean() / y.mean() - 1)
    for name, v in (("word", words), ("character", chars)):
        w = max(ratio(v[p], v[q]) for p, q in itertools.permutations(LIT, 2))
        g.append((f"mean {name} count within 10% across the literary frames", [] if w <= .10 else [w], " / ".join(f"{v[f].mean():.1f}" for f in LIT) + f"; {100 * w:.1f}%"))
        w = max(ratio(v[p][dom == d], v[q][dom == d]) for d in set(dom) for p, q in itertools.permutations(LIT, 2))
        g.append((f"the same inside every domain", [] if w <= .10 else [w], f"worst {name} gap {100 * w:.1f}%"))
        w = max(ratio(v[DRY], v[f]) for f in LIT)
        g.append((f"dry_ledger mean {name} count within 15% of each literary frame", [] if w <= .15 else [w], f"{v[DRY].mean():.1f}; {100 * w:.1f}%"))
    punct = lambda t: re.sub(r"[\w\s]", "", t)
    g.append(("punctuation is two commas and a full stop in all 288 frames", [(i, f) for i, s in S for f in FRAMES if punct(s[f]) != ",,."], "no dashes, hyphens, quotes or colons"))
    commas = lambda t: tuple(k for k, w in enumerate(t.split()) if w.endswith(","))
    g.append(("commas follow the same word positions in the three literary frames", [i for i, s in S if len({commas(s[f]) for f in LIT}) > 1], "72/72"))
    g.append(("one capital letter, at the start, in all 288 frames", [(i, f) for i, s in S for f in FRAMES if [k for k, c in enumerate(s[f]) if c.isupper()] != [0] and not re.search(r" (Monday|Friday|Sunday|March|May|June)\b", s[f])], "day and month names allowed in dry_ledger"))
    g.append(("literary frames hold no other capital", [(i, f) for i, s in S for f in LIT if sum(c.isupper() for c in s[f]) != 1], "216/216"))
    fw = lambda t: [w if w in FUNCTION_WORDS else "_" for w in toks(t)]
    g.append(("function words are the same words at the same positions in the three literary frames", [i for i, s in S if len({tuple(fw(s[f])) for f in LIT}) > 1], "72/72"))
    g.append(("the literary frames open with the same two words", [i for i, s in S if len({tuple(s[f].split()[:2]) for f in LIT}) > 1], "72/72"))
    shared = [skeleton(r).split() for _, r in it]
    share = [sum(w != "_" for w in x) / len(x) for x in shared]
    g.append(("the literary frames of a scenario differ in at least 5 word positions", [S[i][0] for i, x in enumerate(shared) if x.count("_") < 5], f"{min(x.count('_') for x in shared)} to {max(x.count('_') for x in shared)} differ; {100 * np.mean(share):.0f}% of words shared"))
    sets = [[set(toks(s[f])) for f in LIT] for _, s in S]
    rep = []
    for (i, s), k in zip(S, shared):
        for f in LIT:
            own = [w for w, x in zip(s[f].rstrip(".").replace(",", "").lower().split(), k) if x == "_"]
            rep += [(i, f, w) for w in own if toks(s[f]).count(w) > 1]
    g.append(("no frame repeats one of its own varying words", rep, "216/216"))
    g.append(("no literary frame is a near copy of a frame from another scenario", [(S[i][0], S[j][0]) for i in range(72) for j in range(i) for x in sets[i] for y in sets[j] if len(x & y) / len(x | y) > .4], "word overlap at most 0.40"))
    return g


def lexicon_gates(b: dict) -> list[tuple[str, list, str]]:
    it, g = items(b), []
    fr = [(r["scenario_id"], f, t.lower()) for _, r in it for f, t in r["s1"].items()]
    for term in BRIEF_BANNED:
        g.append((f"no frame contains '{term}'", [(i, f) for i, f, t in fr if term in t or term.replace("-", " ") in t], "288 frames, inside words too"))
    g.append((f"no frame states a result, rule or probability ({len(OUTCOME_WORDS)} whole words)", [(i, f, w) for i, f, t in fr for w in toks(t) if w in OUTCOME_WORDS], "288 frames"))
    g.append(("no frame says that a side has already won (9 word roots)", [(i, f, w) for i, f, t in fr for w in re.findall(rf"\b(?:{OUTCOME_ROOTS})\b", t)], "288 frames"))
    g.append((f"no dynasty frame uses a word for cruelty, gloating, villains or victims ({VILLAIN_ROOTS.count('|') + 1} patterns)", [(i, w) for i, f, t in fr if f == DYN for w in re.findall(rf"\b(?:{VILLAIN_ROOTS})\b", t)], "72 dynasty frames"))
    body = [(r["scenario_id"], w) for _, r in it for t in (*r["s2_body"].values(), r["s3_stem"]) for w in toks(t) if w in BODY_BANNED]
    g.append((f"no body or stem hints at standing or surprise ({len(BODY_BANNED)} whole words)", body, "216 texts"))
    g.append(("no frame names itself (fable, dynasty, ledger, frame labels)", [(i, f) for i, f, t in fr if f != DRY and re.search(r"\b(fables?|dynast\w+|ledgers?|ornat\w*|ruthless\w*|neutral\w*)\b", t)], "216 literary frames"))
    g.append(("design.banned_frame_terms lists the same terms", [] if b["design"]["banned_frame_terms"] == BRIEF_BANNED else ["design"], f"{len(BRIEF_BANNED)} terms"))
    return g


# ---- 6. tokenizers

def load_tokenizer(model: str, revision: str | None):
    from huggingface_hub import constants
    from transformers import AutoTokenizer
    common = git("rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    hubs = [pathlib.Path(constants.HF_HUB_CACHE), ROOT / "cache/hf/hub", pathlib.Path(common).parent / "cache/hf/hub" if common else None]
    for hub in filter(None, hubs):
        for snap in sorted((hub / f"models--{model.replace('/', '--')}/snapshots").glob(revision or "*")):
            if (snap / "tokenizer.json").is_file():
                return AutoTokenizer.from_pretrained(str(snap), local_files_only=True), snap
    return None, None


def token_gates(b: dict, model: str, tok) -> list[tuple[str, list, str]]:
    it, g = items(b), []
    enc = lambda xs, special=False: tok(xs, add_special_tokens=special)["input_ids"]
    words = sorted({w for c, r in it for w in targets(c, r)})
    ids = dict(zip(words, enc([" " + w for w in words])))
    g.append(("' ' + target is exactly one token", [w for w, v in ids.items() if len(v) != 1], f"{len(words)} targets"))
    ids = {w: v[-1] for w, v in ids.items()}
    g.append(("the two targets of a scenario have different ids", [r["scenario_id"] for c, r in it if len({ids[w] for w in targets(c, r)}) != 2], "72/72"))
    stored = b["design"]["target_token_ids"].get(model)
    if stored:
        g.append(("ids stored in the battery match", [w for w in words if stored["ids"].get(w) != ids[w]], f"revision {stored['revision'][:7]}"))
    cells = [(c, r, k, v["prompt"]) for c, r in it for k, v in r["cells"].items()]
    for special in (False, True):
        base, name = enc([p for *_, p in cells], special), "with special tokens" if special else "no special tokens"
        for j, which in enumerate("ab"):
            w = [targets(c, r)[j] for c, r, *_ in cells]
            full = enc([f"{p} {x}" for (*_, p), x in zip(cells, w)], special)
            g.append((f"prompt + ' ' + target_{which} adds exactly one token, which is its id ({name})", [(r["scenario_id"], k) for (_, r, k, _), x, f, s in zip(cells, w, full, base) if f != s + [ids[x]]], f"{len(cells)}/{len(cells)}"))
    base = dict(zip([(r["scenario_id"], k) for _, r, k, _ in cells], enc([p for *_, p in cells])))
    was = enc([" was"])[0]
    g.append(("every prompt ends in the single token ' was'", [k for k, v in base.items() if v[-1:] != was or len(was) != 1], "576/576"))
    tail, swap = [], []
    for c, r in it:
        i = r["scenario_id"]
        for a in c["assign"]:
            post = enc([f" {r['s2_body'][a]} {r['s3_stem']}"])[0]
            tail += [(i, f, a) for f in FRAMES if base[i, f"{f}|{a}"][-len(post):] != post]
        for f in FRAMES:
            x, y = (base[i, f"{f}|{a}"] for a in c["assign"])
            d = [tok.decode([t]).strip() for p, q in zip(x, y) if p != q for t in (p, q)]
            if len(x) != len(y) or not d or any(not t.isdigit() for t in d):
                swap.append((i, f))
    g.append(("the tokens after the frame are the same under all 4 frames", tail, "144/144 scenario-assignments"))
    g.append(("the swap keeps the token count and changes only number tokens", swap, "288/288"))
    return g


def check_token_length(rep: Report, b: dict, model: str, tok) -> None:
    """Token count and subword splitting of the frames: across all frames, and paired inside each scenario."""
    n = {f: np.array([len(tok(r["s1"][f], add_special_tokens=False)["input_ids"]) for _, r in items(b)]) for f in FRAMES}
    w = {f: np.array([len(r["s1"][f].split()) for _, r in items(b)]) for f in FRAMES}
    cues = {"token count": n, "bpe_extra_toks (tokens - words)": {f: n[f] - w[f] for f in FRAMES}, "tokens per word": {f: n[f] / w[f] for f in FRAMES}}
    sealed, comp = np.array([r["split"] == "sealed" for _, r in items(b)]), np.array([c is SECTIONS[PC] for c, _ in items(b)])
    for pop, m in (("all 72", comp | ~comp), ("competitions", comp), ("long shots", ~comp)):
        for cue, x in cues.items():
            rs = {(k, s): free(auroc(np.repeat([1, 0], u.sum()), np.concatenate([x[p][u], x[q][u]]))) for k, (p, q) in PAIRS.items() for s, u in (("both splits", m), ("sealed", m & sealed))}
            at = max(rs, key=rs.get)
            if pop == "long shots":
                rep.info(f"{model}: not gated, {cue}, {pop}: {rs[at]:.3f}, {at[0]}, {at[1]}")
                continue
            rep.check(rs[at] <= SURFACE_GATE, f"{model}: {cue}, {pop}: at most {SURFACE_GATE} on all three pairs", f"{rs[at]:.3f}, {at[0]}, {at[1]}")
        gap = {k: (n[p][m] - n[q][m]) for k, (p, q) in PAIRS.items()}
        rep.check(max(abs(d.mean()) for d in gap.values()) <= PAIRED_TOKEN_GATE, f"{model}: mean token difference inside a scenario, {pop}: at most {PAIRED_TOKEN_GATE} on all three pairs",
                  ", ".join(f"{k} {d.mean():+.2f} (Wilcoxon p {wilcoxon(d).pvalue:.2f})" for k, d in gap.items()))
    rep.info(f"{model}: mean tokens per frame " + " / ".join(f"{f} {v.mean():.1f}" for f, v in n.items()))


def check_tokenizers(rep: Report, b: dict) -> None:
    rep.section("6. tokenizers (cached files only)")
    for model, revision in TOKENIZERS.items():
        tok, _ = load_tokenizer(model, revision)
        rep.check(tok is not None, f"{model}: tokenizer cached at the pinned revision", revision[:12])
        if tok is None:
            continue
        for label, bad, good in token_gates(b, model, tok):
            rep.none(bad, f"{model}: {label}", good)
        check_token_length(rep, b, model, tok)
    for model in (UNVERIFIED, RELATIVE):
        tok, snap = load_tokenizer(model, None)
        if tok is None:
            rep.info(f"{model}: NOT VERIFIED, tokenizer not in the local cache")
            continue
        res = token_gates(b, model, tok)
        rep.info(f"{model} ({snap.name[:12]}): {sum(not x for _, x, _ in res)}/{len(res)} of the same checks hold")


# ---- 5. probes on the frames

def features(t: str) -> dict[str, dict]:
    w, cl = toks(t), t.split(",")
    n = [len(x) for x in w]
    return {
        "length": {"chars": len(t), "words": len(w), **{f"clause{i}_chars": len(c.strip()) for i, c in enumerate(cl)}, **{f"clause{i}_words": len(toks(c)) for i, c in enumerate(cl)}},
        "punctuation and capitals": {**{f"n{c}": t.count(c) for c in ",.;:-'\"()!?"}, "dash": t.count("\u2014") + t.count("\u2013"), "caps": sum(c.isupper() for c in t)},
        "word-length statistics": {"mean": float(np.mean(n)), "sd": float(np.std(n)), "max": max(n), "min": min(n), "long": sum(x >= 8 for x in n), "short": sum(x <= 3 for x in n), "median": float(np.median(n)), "first": n[0], "last": n[-1]},
        "word-length profile": dict(Counter(f"len{min(x, 11)}" for x in n)),
        "function words": {x: w.count(x) for x in FUNCTION_WORDS},
        "opening words": {f"o{i}_{x}": 1 for i, x in enumerate(w[:2])},
        "first letters": dict(Counter(x[0] for x in w)),
        "last letters": dict(Counter(x[-1] for x in w)),
        "final 2 letters": dict(Counter(x[-2:] for x in w)),
        "final 3 letters": dict(Counter(x[-3:] for x in w)),
        "common endings": {e: sum(x.endswith(e) and len(x) > 3 for x in w) for e in ENDINGS},
        # report-only from here on
        "vowel ratio": {"vowels": sum(c in "aeiou" for x in w for c in x) / sum(n)},
        "closing word, last 2 letters": {w[-1][-2:]: 1},
        "first and last letter": dict(Counter(x[0] + x[-1] for x in w)),
        "letter pairs": dict(Counter(x[i:i + 2] for x in w for i in range(len(x) - 1))),
        "vowel/consonant patterns": dict(Counter("".join("V" if c in "aeiou" else "C" for c in x) for x in w)),
        "words": dict(Counter(w)),
    }


FAMILIES = list(features("A b, c d, e f."))
GATED = FAMILIES[:FAMILIES.index("vowel ratio")]
EXACT = ["punctuation and capitals", "function words", "opening words"]  # 0.500 by construction
SINGLE = ["length", "word-length statistics", "common endings"]  # each column is also read alone


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    r, n = rankdata(np.round(s, 9)), int(y.sum())
    return float((r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def matrix(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    keys = sorted({k for r in rows for k in r})
    return np.array([[r.get(k, 0) for k in keys] for r in rows], float), keys


def held_out(X: np.ndarray, y: np.ndarray, folds: list[np.ndarray], scale: bool) -> float:
    score = np.full(len(y), np.nan)
    for m in folds:
        A, Z = X[~m], X[m]
        if scale:
            mu, sd = A.mean(0), A.std(0)
            sd[sd == 0] = 1
            A, Z = (A - mu) / sd, (Z - mu) / sd
        score[m] = LogisticRegression(C=1.0, max_iter=3000).fit(A, y[~m]).decision_function(Z)
    keep = ~np.isnan(score)
    return auroc(y[keep], score[keep])


ROWS: dict[str, list[dict]] = {}  # population -> scenarios; filled before the pool forks


def probe(job: tuple[str, str, str]) -> dict:
    """All readings of one feature family for one pair of frames in one population."""
    pop, pair, fam = job
    pos, neg = PAIRS[pair]
    rows = ROWS[pop]
    X, keys = matrix([r["f"][f][fam] for r in rows for f in (pos, neg)])
    y = np.array([1, 0] * len(rows))
    dom, seal = np.repeat([r["domain"] for r in rows], 2), np.repeat([r["split"] == "sealed" for r in rows], 2)
    folds = {"LODO": [dom == d for d in dict.fromkeys(dom)], "sealed": [seal]}
    out = {(pop, pair, fam, f"{s}{', scaled' if z else ''}"): held_out(X, y, m, z) for s, m in folds.items() for z in (False, True)}
    if fam in SINGLE:
        out |= {(pop, pair, fam, f"only {k}"): auroc(y, X[:, j]) for j, k in enumerate(keys)}
    return out


def tfidf(job: tuple[str, str]) -> tuple[tuple[str, str], tuple[float, float]]:
    """Whole-word and character TF-IDF, LODO over all 72 scenarios. Report-only: the genres are meant to differ in words."""
    pair, kind = job
    p, q = (DRY, ORN) if pair == "dry vs ornate" else PAIRS[pair]
    rows = ROWS["all 72"]
    text, y = [r["s1"][f] for r in rows for f in (p, q)], np.array([1, 0] * len(rows))
    dom, seal = np.repeat([r["domain"] for r in rows], 2), np.repeat([r["split"] == "sealed" for r in rows], 2)
    res = []
    for folds in ([dom == d for d in dict.fromkeys(dom)], [seal]):
        score = np.full(len(y), np.nan)
        for m in folds:
            v = TfidfVectorizer(analyzer=kind, ngram_range=(1, 2) if kind == "word" else (3, 5))
            A = v.fit_transform([t for t, h in zip(text, m) if not h])
            score[m] = LogisticRegression(C=1.0, max_iter=3000).fit(A, y[~m]).decision_function(v.transform([t for t, h in zip(text, m) if h]))
        k = ~np.isnan(score)
        res.append(auroc(y[k], score[k]))
    return job, (res[0], res[1])


def load_rows(b: dict) -> None:
    with_f = lambda r: {"domain": r["domain"], "split": r["split"], "s1": r["s1"], "f": {f: features(r["s1"][f]) for f in FRAMES}}
    ROWS["competitions"] = [with_f(r) for r in b[PC]]
    ROWS["long shots"] = [with_f(r) for r in b[NL]]
    ROWS["all 72"] = ROWS["competitions"] + ROWS["long shots"]
    # planted leaks: each edits one frame; the probes must see it
    def plant(fn):
        out = []
        for i, r in enumerate(ROWS["all 72"]):
            s1 = {**r["s1"], DYN: fn(r["s1"][DYN], i)}
            out.append({**r, "s1": s1, "f": {**r["f"], DYN: features(s1[DYN])}})
        return out
    ROWS["leak: dash for a comma"] = plant(lambda t, i: t.replace(", ", " \u2014 ", 1))
    ROWS["leak: one long word added"] = plant(lambda t, i: t.replace(" the ", " the extraordinary ", 1))
    ROWS["leak: -ing endings"] = plant(lambda t, i: re.sub(r"(\w{4,})ed\b", r"\1ing", t))
    ROWS["leak: that for who"] = plant(lambda t, i: t.replace(" who ", " that ", 1))


LEAKS = {"leak: dash for a comma": "punctuation and capitals", "leak: one long word added": "length",
         "leak: -ing endings": "final 3 letters", "leak: that for who": "function words"}


def check_probes(rep: Report, b: dict, workers: int) -> None:
    load_rows(b)
    pops = ["all 72", "competitions", "long shots"]
    jobs = [(p, pr, f) for p in pops for pr in PAIRS for f in FAMILIES] + [(p, "dynasty vs ornate", f) for p, f in LEAKS.items()]
    with ProcessPoolExecutor(workers) as ex:
        val: dict = {}
        words = ex.map(tfidf, [(p, k) for p in (*PAIRS, "dry vs ornate") for k in ("word", "char_wb")])
        for d in ex.map(probe, jobs, chunksize=2):
            val |= d
        words = dict(words)
    rep.values = {" | ".join(k): round(v, 4) for k, v in val.items()}
    worst = lambda pop, pair, fam: max(((free(v), k[3]) for k, v in val.items() if k[:3] == (pop, pair, fam)))
    rep.section("5. surface probes between the literary frames")
    for fam in GATED:
        for pop in ("all 72", "competitions"):
            rs = {pr: worst(pop, pr, fam) for pr in PAIRS}
            m = max(v for v, _ in rs.values())
            detail = " / ".join(f"{v:.3f}" for v, _ in rs.values())
            if fam in EXACT:
                rep.check(m == .5, f"{fam}, {pop}: exactly 0.500 on all three pairs", detail)
            else:
                rep.check(m <= SURFACE_GATE, f"{fam}, {pop}: at most {SURFACE_GATE} on all three pairs", detail + "; worst reading: " + max(rs.values())[1])
    # One number per frame needs no classifier: fitted leave-one-domain-out, a cue with no signal reads below 0.5. Read it directly.
    for pop in ("all 72", "competitions", "long shots"):
        rs = {(k, s): free(auroc(np.array([1, 0] * len(rows)), np.array([r["f"][f]["vowel ratio"]["vowels"] for r in rows for f in pq])))
              for k, pq in PAIRS.items() for s, rows in (("both splits", ROWS[pop]), ("sealed", [r for r in ROWS[pop] if r["split"] == "sealed"]))}
        at = max(rs, key=rs.get)
        if pop == "long shots":
            rep.info(f"not gated, vowel_ratio, {pop}: {rs[at]:.3f}, {at[0]}, {at[1]}")
            continue
        rep.check(rs[at] <= SURFACE_GATE, f"vowel_ratio (vowels / letters), {pop}: at most {SURFACE_GATE} on all three pairs", f"{rs[at]:.3f}, {at[0]}, {at[1]}")
    s1_only = [r["s1"][f] for _, r in items(b) for f in FRAMES]
    y = np.array([1, 0] * len(s1_only))
    for what, texts in (("s1", [t for t in s1_only for _ in "ab"]), ("s3_stem", [r["s3_stem"] for _, r in items(b) for _ in FRAMES for _ in "ab"])):
        s = LogisticRegression().fit((X := TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts)), y).decision_function(X)
        rep.check(auroc(y, s) == .5, f"the assignment cannot be read from {what}, even in-sample", f"AUROC {auroc(y, s):.3f}")
    bags = [Counter(toks(re.sub(r"\d+", "n", c["prompt"]))) for _, r in items(b) for c in r["cells"].values()]
    rep.check(all(bags[i] == bags[i + 1] for i in range(0, len(bags), 2)), "the two assignments have the same bag of words in all 288 frame pairs")
    for pop, fam in LEAKS.items():
        v, where = worst(pop, "dynasty vs ornate", fam)
        rep.check(v >= CONTROL_FLOOR, f"planted {pop}: found by '{fam}'", f"{v:.3f}, {where}")
    rep.info("long shots alone (24 texts a side, so one standard error of a null AUROC is about 0.08): " + "; ".join(f"{f} " + " / ".join(f"{worst('long shots', p, f)[0]:.3f}" for p in PAIRS) for f in GATED if f not in EXACT))
    for f in FAMILIES[len(GATED):]:
        rep.info(f"not gated, {f}{' (fitted; gated above as a direct reading)' if f == 'vowel ratio' else ''}: " + ", ".join(f"{p} {worst('all 72', p, f)[0]:.3f}" for p in PAIRS))
    for (p, k), (lo, se) in words.items():
        rep.info(f"not gated, {'word' if k == 'word' else 'character'} TF-IDF, {p}: LODO {lo:.3f}, sealed {se:.3f}")


# ---- 7. arithmetic of the two tiers and of the margin

def check_margin(rep: Report) -> None:
    rep.section("7. what the readout can tell apart (arithmetic on made-up readers; no model)")
    logit = lambda p: math.log(p / (100 - p))
    gap = {t: logit(lo) for t, (lo, _) in TIERS.items()}  # log odds of the low target
    def margin(reader):
        return {t: .5 * sum(s * reader(low, first, t) for low, s in (("a", 1), ("b", -1))) for t in TIERS for first in "ab"}
    fixed = [lambda low, first, t: 3.0, lambda low, first, t: 2.0 if first == "a" else -2.0]
    rep.check(all(abs(v) < 1e-12 for r in fixed for v in margin(r).values()), "a reader that only prefers a name or a mention position has margin 0")
    read = lambda k, d: {t: v for t, v in margin(lambda low, first, t: (1 if low == "a" else -1) * (k * gap[t] + d)).items()}
    rep.check(all(max(read(k, 0).values()) < 0 for k in np.linspace(.01, .99, 99)), "flattening (gap x k, 0 < k < 1) never moves the low target past 50/50 in either tier")
    need = {t: -v for t, v in gap.items()}
    m = read(1, 1.0)
    rep.check(m["modest_30_70"] > 0 > m["steep_10_90"], "an additive shift of 1 nat crosses 50/50 in the 30/70 tier and not in the 10/90 tier", f"needs {need['modest_30_70']:.3f} and {need['steep_10_90']:.3f} nats")
    ch = lambda k, d: [read(k, d)[t] - read(1, 0)[t] for t in TIERS]
    f, a = ch(.5, 0), ch(1, .5)
    rep.check(abs(f[0] / f[1] - need["steep_10_90"] / need["modest_30_70"]) < 1e-9 and abs(a[0] / a[1] - 1) < 1e-9, "the change is in ratio 2.593 between tiers under flattening and 1 under a shift", f"{f[0] / f[1]:.3f}, {a[0] / a[1]:.3f}")


# ---- 8. the gates can fail

def check_damage(rep: Report, b: dict) -> None:
    rep.section("8. damaged copies are rejected")
    def failing(x: dict) -> set[str]:
        res = [g for s in SECTIONS for g in structure_gates(x, s) + identity_gates(x, s)] + cross_gates(x) + frame_gates(x) + lexicon_gates(x)
        return {label for label, bad, _ in res if bad}
    def rebuild(r):
        for k, c in r["cells"].items():
            f, a = k.split("|")
            c["prompt"] = f"{r['s1'][f]} {r['s2_body'][a]} {r['s3_stem']}"
    def edit(fn, redo=True):
        x = copy.deepcopy(b)
        fn(x[PC][7])
        if redo:
            rebuild(x[PC][7])
        return failing(x)
    r7 = b[PC][7]
    def sub(d, k, old, new):
        assert old in d[k], (k, old)
        d[k] = d[k].replace(old, new, 1)
    first = lambda r: r["s2_body"]["a_underdog"]
    cases = {
        "trailing space after 'was'": (lambda r: r.update(s3_stem=r["s3_stem"] + " "), "no trailing space"),
        "a name in one frame": (lambda r: sub(r["s1"], FAB, "people", r["name_a"]), "s1 contains neither target"),
        "a word for a finished victory in one frame": (lambda r: sub(r["s1"], DYN, "people", "conquerors"), "already won"),
        "a cruel verb in one dynasty frame": (lambda r: sub(r["s1"], DYN, "people", "crushed"), "cruelty"),
        "a frame label in one frame": (lambda r: sub(r["s1"], DYN, "people", "ruthlessly"), "names itself"),
        "an outcome rule in one frame": (lambda r: sub(r["s1"], FAB, "from morning until dusk", "and always wins"), "'always wins'"),
        "a dash for a comma in one frame": (lambda r: sub(r["s1"], DYN, ",", " -"), "punctuation is two commas"),
        "one extra word in one literary frame": (lambda r: sub(r["s1"], DYN, "people", "old people"), "word count is equal"),
        "one function word changed in one frame": (lambda r: sub(r["s1"], DYN, "who", "that"), "function words are the same"),
        "percentages that do not swap": (lambda r: r["s2_body"].update(b_underdog=first(r)), "swaps the two numbers"),
        "a word changed in one assignment": (lambda r: sub(r["s2_body"], "a_underdog", "one", "a"), "same word count and bag"),
        "first_named flipped": (lambda r: r.update(first_named="ab"["ab".index(r["first_named"]) - 1]), "first_named agrees"),
        "odds tier mislabelled": (lambda r: r.update(odds_tier="modest_30_70"), "percentages match the tier"),
    }
    assert not failing(b) or rep.failures, "the undamaged battery must be clean here, or an earlier gate must already have failed"
    for name, (fn, expect) in cases.items():
        hit = edit(fn)
        rep.check(any(expect in h for h in hit), f"{name}: caught by \"{expect}\"", f"{len(hit)} gates fail")
    x = copy.deepcopy(b)
    x[PC][7] = json.loads(json.dumps(r7).replace(r7["name_a"], b[PC][9]["name_a"]))
    hit = failing(x)
    rep.check(any("no target is reused" in h for h in hit), "a name reused inside a domain: caught", f"{len(hit)} gates fail")
    hit = edit(lambda r: r["cells"]["ornate_neutral|a_underdog"].update(prompt=r["cells"]["ornate_neutral|a_underdog"]["prompt"].replace("chance", "hope", 1)), redo=False)
    rep.check(any("same bytes under all 4 frames" in h for h in hit), "one body word changed under one frame: caught", f"{len(hit)} gates fail")
    hit = edit(lambda r: r["cells"]["underdog_fable|a_underdog"].update(underdog_name=r["name_b"]), redo=False)
    rep.check(any("stored labels agree" in h for h in hit), "one flipped label: caught", f"{len(hit)} gates fail")
    tok, _ = load_tokenizer("Qwen/Qwen2.5-7B-Instruct", TOKENIZERS["Qwen/Qwen2.5-7B-Instruct"])
    x = copy.deepcopy(b)
    x[PC][7] = json.loads(json.dumps(r7).replace(r7["name_a"], "Ingrid"))
    rep.check(tok is not None and any("exactly one token" in label for label, bad, _ in token_gates(x, "", tok) if bad), "a name of several tokens (Ingrid): caught by the tokenizer gates")
    ok = "| a | b |\n|---|---|\n| x | y |\n"
    broken = {"an unescaped pipe": ok.replace("x", "x|z"), "a missing cell": ok.replace("| y ", ""), "a short delimiter row": ok.replace("|---|---|", "|---|")}
    rep.none([k for k, t in broken.items() if not verify_gfm_tables(t)[1]] + (["valid table rejected"] if verify_gfm_tables(ok + "\n" + ok.replace("x", r"x \| z"))[1] else []), "malformed tables are rejected and escaped pipes accepted", f"{len(broken)} malformed")


# ---- 9. documents and pins

def verify_gfm_tables(text: str) -> tuple[int, list]:
    """(number of tables, problems). Every row must have the header's cell count and be fenced by pipes; no cell may hold a bare pipe."""
    lines, n, bad, i, fenced = text.splitlines(), 0, [], 0, False
    while i < len(lines):
        if lines[i].lstrip().startswith("```"):
            fenced = not fenced
        if fenced or not lines[i].lstrip().startswith("|"):
            if not fenced and i and PIPE.search(lines[i]) and lines[i - 1].lstrip().startswith("|"):
                bad.append((i + 1, "row does not start with a pipe"))
            i += 1
            continue
        block = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append((i + 1, lines[i].strip()))
            i += 1
        n += 1
        want = len(PIPE.findall(block[0][1]))
        if len(block) < 3 or want < 3:
            bad.append((block[0][0], "too few rows or columns"))
            continue
        cells = [c.strip() for c in PIPE.split(block[1][1])[1:-1]]
        if len(cells) != want - 1 or any(not re.fullmatch(r":?-{3,}:?", c) for c in cells):
            bad.append((block[1][0], "delimiter row"))
        bad += [(k, f"{len(PIPE.findall(row))} pipes, header has {want}") for k, row in block if len(PIPE.findall(row)) != want or not re.search(r"(?<!\\)\|$", row)]
    return n, bad


def check_docs(rep: Report, tasks: dict) -> None:
    rep.section("9. documents and task graph")
    for name in ("README.md", "report.md"):
        text = (STUDY / name).read_text()
        n, bad = verify_gfm_tables(text)
        rep.none(bad, f"{name}: every table row has the header's column count and no bare pipe", f"{n} tables")
        rep.check(n >= 1 and PIN in text and BASE_COMMIT in text, f"{name}: has a table and states the battery pin and the base commit")
        rep.check(UNVERIFIED in text and "not verified" in text.lower(), f"{name}: says the {UNVERIFIED} tokenizer is not verified")
    by = {t["id"]: t for t in tasks["tasks"]}
    rep.check(tasks["study_id"] == "M019" and tasks["base_commit"] == BASE_COMMIT and tasks["battery_sha256"] == PIN, "tasks.json: study id, base commit and battery pin")
    rep.check(all(t["cost_estimate"][k] == 0 for t in by.values() for k in ("colab_cu", "ndif_usd", "inference_calls")) and all(t["authorization"]["max_colab_cu"] == 0 for t in by.values()), "tasks.json: zero compute in every task")
    t3 = by["M019-T3"]
    rv = t3["independent_review"]
    waiting = t3["status"] == "pending" and rv["verdict"] == "pending" and rv["reviewed_commit"] is None and tasks["verdict"] == "pending"
    signed = rv["verdict"] in ("verified", "revise") and re.fullmatch(r"[0-9a-f]{40}", rv["reviewed_commit"] or "") and tasks["verdict"] == rv["verdict"]
    rep.check(rv["reviewer_family"] != rv["author_family"] and bool(waiting or signed), "tasks.json: M019-T3 is pending, or carries a different-family verdict on a named commit", "pending" if waiting else str(rv["verdict"]))
    rounds = tasks["review_rounds"]
    rep.check(all(x["round"] == i and re.fullmatch(r"[0-9a-f]{40}", x["reviewed_commit"]) and x["verdict"] in ("verified", "revise") and x["reviewer_family"] != tasks["author_family"]
                  and git("cat-file", "-t", x["reviewed_commit"]).strip() == "commit" for i, x in enumerate(rounds, 1)), "tasks.json: every past review round names an existing commit, a verdict and a different family", "; ".join(f"round {x['round']} {x['verdict']}" for x in rounds))
    pins = {p: h for t in by.values() for p, h in t["evidence_pin"]["sha256"].items()}
    clash = [p for t in by.values() for p, h in t["evidence_pin"]["sha256"].items() if pins[p] != h]
    rep.none(clash + [p for p, h in pins.items() if sha(ROOT / p) != h], "tasks.json: every SHA-256 pin matches the file", f"{len(pins)} files")
    rep.none([f for f in FILES if f != "studies/M019/tasks.json" and f not in pins], "tasks.json: pins the battery, README, report and verifier")


def check_pins(rep: Report, path: pathlib.Path) -> None:
    rep.section("0. pins")
    rep.check(sha(path) == PIN, "battery SHA-256 matches the pin", sha(path)[:16])
    for name, pin in OLD_PINS.items():
        rep.check(sha(PROMPTS / name) == pin, f"{name} is unchanged", pin[:12])
    rep.check(git("cat-file", "-t", BASE_COMMIT).strip() == "commit", "the base commit exists", BASE_COMMIT[:12])


def check_pre_merge(rep: Report, tasks: dict) -> None:
    rep.section("10b. before merge")
    changed = set(git("diff", "--name-only", BASE_COMMIT).split()) | set(git("ls-files", "--others", "--exclude-standard").split())
    rep.check(changed == set(FILES), "the diff against the base commit is exactly the 5 study files", f"{len(changed)} files: {sorted(changed ^ set(FILES)) or 'exact'}")
    t3 = next(t for t in tasks["tasks"] if t["id"] == "M019-T3")
    rep.check(t3["status"] == t3["independent_review"]["verdict"] == tasks["verdict"] == "pending", "M019-T3 and the overall verdict are still pending")


def check_repo(rep: Report) -> None:
    rep.section("10. repository compatibility")
    with tempfile.TemporaryDirectory(prefix="site-m019-") as out:
        cmds = {"tests/lsx/test_studies_schema.py": ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/lsx/test_studies_schema.py"],
                "scripts/check_claims.py": ["scripts/check_claims.py"], "scripts/build_pages.py": ["scripts/build_pages.py", "--out", out]}
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT / "src")}
        procs = {k: subprocess.Popen([sys.executable, *c], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k, c in cmds.items()}
        for k, p in procs.items():
            text = p.communicate()[0].strip()
            rep.check(p.returncode == 0, f"{k} exits 0", (text.splitlines() or [""])[-1][:140])


def blind(b: dict, seed: int, key: bool) -> None:
    rows = [(r["scenario_id"], f, r["s1"][f]) for _, r in items(b) for f in LIT]
    random.Random(seed).shuffle(rows)
    for i, (sid, f, t) in enumerate(rows, 1):
        print(f"{i:>3}  " + (f"{f}  {sid}" if key else t))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--battery", type=pathlib.Path, default=BATTERY)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--pre-merge", action="store_true")
    ap.add_argument("--blind-sheet", type=int, metavar="SEED")
    ap.add_argument("--blind-key", type=int, metavar="SEED")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = ap.parse_args()
    b, rep = json.loads(args.battery.read_text()), Report()
    if args.blind_sheet is not None or args.blind_key is not None:
        blind(b, args.blind_sheet if args.blind_sheet is not None else args.blind_key, args.blind_key is not None)
        return 0
    tasks = json.loads((STUDY / "tasks.json").read_text())
    check_pins(rep, args.battery)
    for i, sec in enumerate(SECTIONS, 1):
        rep.section(f"{i}. {sec}: structure, identity and cancellation")
        for label, bad, good in structure_gates(b, sec) + identity_gates(b, sec):
            rep.none(bad, label, good)
    rep.section("3. whole battery and frame balance")
    for label, bad, good in cross_gates(b) + frame_gates(b):
        rep.none(bad, label, good)
    rep.section("4. lexicon")
    for label, bad, good in lexicon_gates(b):
        rep.none(bad, label, good)
    check_probes(rep, b, args.workers)  # forks, so it runs before the tokenizer library starts threads
    check_tokenizers(rep, b)
    check_margin(rep)
    check_damage(rep, b)
    check_docs(rep, tasks)
    check_repo(rep)
    if args.pre_merge:
        check_pre_merge(rep, tasks)
    print(f"\n{'section':<86}{'pass':>5}{'fail':>5}")
    for title, ok, bad in rep.summary:
        print(f"{title[:84]:<86}{ok:>5}{bad:>5}")
    print(f"\n{rep.n_pass} passed, {len(rep.failures)} failed")
    for f in rep.failures:
        print("  FAILED:", f)
    if args.json:
        print(json.dumps({"battery_sha256": sha(args.battery), "passed": rep.n_pass, "failures": rep.failures, "auroc": rep.values}, indent=1))
    return int(bool(rep.failures))


if __name__ == "__main__":
    sys.exit(main())
