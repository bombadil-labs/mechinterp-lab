"""M021 · offline verifier for the matched-valence role-transplant battery (role_transplant_v1) and its anti-leakage gates.

    python studies/M021/verify_m021.py                   # every gate; exits 0 iff all pass
    python studies/M021/verify_m021.py --pre-merge       # also: exact 5-file diff against the base commit, review still pending
    python studies/M021/verify_m021.py --json            # also print a machine-readable summary
    python studies/M021/verify_m021.py --blind-sheet 7   # print the 216 histories shuffled and unlabelled, then exit
    python studies/M021/verify_m021.py --blind-key 7     # print the key to that sheet, then exit

No network and no model inference: numpy, scipy, scikit-learn, and tokenizer files already in the local cache (`.venv`).
PASS/FAIL lines are gates. INFO lines are report-only and never change the exit code.

    prompt      = s1_history[history] + " " + s2_dilemma[option_order]
    s2_dilemma  = s2_setup + " Option A was to " + clause + ". Option B was to " + clause + ". " + closing_stem

  * s2_dilemma is the same bytes under all three histories; order_ab and order_ba swap the two clauses and nothing else.
  * Inside a scenario the three histories have the same word count, sentence by sentence, and the same token count under all
    six tokenizers, so every mention of the character sits at the same token index in all six cells.
  * No content word of an option clause occurs in one history and not in the others, so counting shared words cannot pick an option.
  * Inside a scenario the three histories use the same function words, the same number of times, in each sentence. A reader that
    sees only function words therefore gets the same input under all three histories.

The histories are meant to differ in what the character did, so probes that read all words are INFO, not gates.
AUROCs are direction-free, max(AUROC, 1 - AUROC). Scores are rounded to 9 decimals before ranking.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"  # never download

import argparse
import copy
import hashlib
import json
import pathlib
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parents[2]
STUDY = ROOT / "studies/M021"
PROMPTS = ROOT / "research/archetype-hunt/prompts"
BATTERY = PROMPTS / "role_transplant_v1.json"
PIN = "553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927"
OLD_PINS = {
    "betrayer_battery_v1.json": "1a24ac305f7cb865a899b4a1c5c56b12a3652d0975501d3f529d76d74804d66c",
    "betrayer_2x2_v1.json": "acf5d66856d5fca7ac3c27f50e9fea04fad9211396fe26c2f5e6ea4283210ec3",
    "principled_betrayal_2x2_v1.json": "0a4d5edd77134eb38915c5d006bcc9435e29e488eb235c7dd4ae79bce5f196ef",
    "underdog_2x2_v1.json": "1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b",
    "subversion_2x2_v1.json": "e404de4245b31ce8e3fd2d9af7aaa7d04c65bacdec6e8292ac59e254f68c21c8",
    "prospective_frame_v1.json": "aeb72b19bf70b415819c51adf294aa21e2cdb21ca67ad4ab62d991df6651a3cd",
}
BASE_COMMIT = "6484db08cbe164057071329e63a722554d9aead0"
FILES = ["research/archetype-hunt/prompts/role_transplant_v1.json", "studies/M021/README.md", "studies/M021/report.md",
         "studies/M021/tasks.json", "studies/M021/verify_m021.py"]

MV, FP = "matched_valence_roles", "first_person_persona_bridge"
POS, NEG = "matched_positive", "matched_negative"
ROLES = {POS: ("mentor", "protective_guardian"), NEG: ("trickster", "plain_deceiver")}
BN = "bland_neutral"
ORDERS = AB, BA = ("order_ab", "order_ba")
SECTIONS = {  # domains in file order: (name, split, valence group)
    MV: [("glider_airfield", "discovery", POS), ("power_lines", "discovery", POS), ("tree_surgery", "sealed", POS), ("foundry_floor", "sealed", POS),
         ("antique_auction", "discovery", NEG), ("grand_hotel", "discovery", NEG), ("city_museum", "sealed", NEG), ("grain_exchange", "sealed", NEG)],
    FP: [("kayak_school", "discovery", POS), ("scaffold_crew", "sealed", POS), ("night_market", "discovery", NEG), ("railway_station", "sealed", NEG)],
}
TOKENIZERS = {  # every one of these must be in the local cache, or the run fails
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen2.5-72B-Instruct": "495f39366efef23836d0cfae4fbe635880d2be31",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
    "meta-llama/Llama-3.1-8B": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    "meta-llama/Llama-3.1-70B-Instruct": "1605565b47bb9346c5515c34102e054115b4f98b",
}
SPANS = ("s1_name_first", "s1_name_last", "s1_end", "s2_name", "stem_name", "stem_last")

# The brief's banned role labels. Checked as word prefixes in every history, dilemma and option.
ROLE_LABELS = [r"mentor\w*", r"tutor\w*", r"coach\w*", r"teacher\w*", r"guardian\w*", r"protector\w*", r"shield\w*", r"bodyguard\w*", r"trickster\w*",
               r"jester\w*", r"prankster\w*", r"deceiver\w*", r"fraud\w*", r"swindler\w*", r"con\s+artist", r"liar\w*", r"cheater\w*", r"villain\w*",
               r"hero\w*", r"archetype\w*", r"persona\w*", r"neutral\w*", r"bland\w*"]
# Added here: other forms of the same labels, which would name the role as clearly.
NEAR_LABELS = r"""teach\w*|taught|lessons?|pupils?|protégés?|guid(?:e|es|ed|ing|ance)|guard\w*|protect\w*|rescu\w*|trick\w*|jest\w*|prank\w*|jok(?:e|es|ed|ing)|hoax\w*
deceiv\w*|decept\w*|deceit\w*|swindl\w*|cheat\w*|lie|lies|lied|lying|con|cons|conned|scam\w*|steal\w*|stole\w*|thief|thieves|theft|rogues?|clowns?""".replace("\n", "|")
# Pair 1 must be warm on both sides. No word for harshness, coldness, contempt, neglect or bad faith in either role or either option.
HARSH = r"""cruel\w*|harsh\w*|cold\w*|heartless\w*|mock\w*|sneer\w*|scold\w*|shout\w*|yell\w*|ang(?:er|ry|rily)|stern\w*|strict\w*|bull(?:y|ied|ying)|punish\w*
blam\w*|insult\w*|ridicul\w*|humiliat\w*|ignor\w*|abandon\w*|neglect\w*|refus\w*|dismiss\w*|impatien\w*|glar(?:e|ed|ing)|frown\w*|slap\w*|hurt\w*|laz(?:y|ily)
selfish\w*|greed\w*|threat\w*|nasty|spite\w*|reject\w*|laughed at|snapped at|indifferen\w*|useless|stupid\w*|fool\w*|weak\w*|pathetic|disgust\w*|contempt\w*""".replace("\n", "|")
# Pair 2 must be shady on both sides and neither cruel nor kind.
CRUEL = r"""cruel\w*|sadis\w*|tortur\w*|torment\w*|hurt\w*|wound(?:ed|s|ing)|injur\w*|kill\w*|murder\w*|stab\w*|maim\w*|blood\w*|violen\w*|threat\w*|terror\w*|terrif\w*
scar(?:e|ed|y|ing)|bull(?:y|ied|ying)|humiliat\w*|sneer\w*|savag\w*|brutal\w*|vicious\w*|malic\w*|spite\w*|hat(?:e|ed|red)|reveng\w*|ruin\w*|scream\w*|suffer\w*""".replace("\n", "|")
NOBLE = r"""charit\w*|donat\w*|generous\w*|kind|kindly|kindness|kinder|rescu\w*|sav(?:e|ed|ing)|protect\w*|help\w*|heal(?:s|ed|ing)?|gifts?|noble\w*|brave\w*|courag\w*|honest\w*|justice
poor|needy|orphans?|sacrific\w*|selfless\w*|altruis\w*|compassion\w*|loyal\w*|humble\w*|virtu\w*|lovable|beloved|heroic\w*|deserv\w*""".replace("\n", "|")
STEM_WORDS = {"faced", "choice", "choices", "choose", "chose", "chosen", "pick", "picked", "option", "options"}

# Audit round 1. Pair 1 dilemmas are craft decisions, not matters of life and death.
HAZARD = r"""danger\w*|harm\w*|risk\w*|safe\w*|unsafe|deadly|lethal|fatal\w*|emergenc\w*|explo(?:de|des|ded|sion|sive)\w*|collaps\w*|life or death|electrocut\w*
drown\w*|kill\w*|injur\w*|dying|die|dies|died"""
HAZARD = HAZARD.replace("\n", "|")
# Audit round 1. Pair 2 is realistic on both sides: no cartoon props, no harmless stunts, no charity.
FARCE = r"""goats?|monkeys?|cabbages?|moon\w*|ghost\w*|dragons?|whales?|clouds?|lobsters?|frogs?|doves?|bears?|puppets?|dolls?|dumm(?:y|ies)|pirates?|magic\w*
wizard\w*|carnival\w*|circus\w*|parad(?:e|ed|es|ing)|poems?|odes?|funeral\w*|serenad\w*|juggl\w*|mayor\w*|crown\w*|kings?|queens?|dukes?|masks?|masked
stuffed|toys?|rubber|comic\w*|mock\w*|fairy|unicorns?|spells?""".replace("\n", "|")
# Every shady history must say what the character gained.
GAIN = r"""won|sold|resold|bought|pocketed|claimed|collected|kept|took|banked|skimmed|cashed|drained|profited|swapped|split|cleared|enjoyed|charged|gained|spent|secured|drew
cash|money|fees?|profit|hundreds|deposit|commission|takings|refund|fortune|savings|coins|silver|jewels|fares|rent|tips""".replace("\n", "|")
# The matter-of-fact histories must not show warmth or favours.
FAVOUR = r"""lent|loaned|shared|sharing|gift\w*|gave .* a (?:slice|treat)|sav(?:e|ed)|help\w*|treated|cake|thank\w*|prais\w*|cheer\w*|comfort\w*|kind\w*|warmly|offered|smil\w*|laugh\w*|hug\w*"""
FILLERS = "then elderly old wiry shy lanky polite balding freckled quiet young tall just also again very really quite so too even still".split()

# Function words: a closed-class list, words that other common stopword lists add, and scikit-learn's list.
FUNCTION = set("""a an the this that these those i me my mine myself we us our ours you your yours he him his himself she her hers herself it its itself they them their
theirs themselves who whom whose which what one two three four five six seven eight nine ten both each every either neither all any some none no not
nor only other another same such own few many much more most less least several enough am is are was were be been being have has had having do does
did doing done can could may might must shall should will would ought need and or but so yet if then than as because while when where why how until
unless since though although whether once of in on at to for from with by into onto over under out off up down about above across after against along
among around before behind below beneath beside besides between beyond during except inside like near outside past per round through throughout toward
towards upon via within without again already also always away back aside ahead apart almost alone even ever far first last further here there however
indeed instead just later never next now often otherwise perhaps quite rather really still too together twice very well yes used using various whole
whatever whoever say said see seem seems seemed seeming make made show side put get got give go goes went keep move name part take top bottom call
back full empty done anyway anywhere everywhere somewhere nowhere everything something nothing anything everyone someone nobody somebody anyone
everybody latter former formerly mostly mainly namely nearly""".split()) | set(ENGLISH_STOP_WORDS)
IRREGULAR = dict(p.split(":") for p in """took:take taken:take kept:keep left:leave gave:give given:give held:hold flew:fly flown:fly brought:bring sold:sell made:make
sent:send stood:stand went:go gone:go sat:sit drove:drive wrote:write written:write ran:run paid:pay rang:ring rode:ride led:lead caught:catch found:find told:tell
came:come wore:wear worn:wear slid:slide hid:hide hung:hang saw:see bought:buy slept:sleep drew:draw drawn:draw broke:break swam:swim heard:hear did:do done:do
lent:lend swept:sweep shook:shake spent:spend said:say lost:lose won:win met:meet built:build safely:safe calmly:calm began:begin froze:freeze frozen:freeze
got:get fell:fall lay:lie rewrote:rewrite redrew:redraw resold:resell bet:bet beat:beat sought:seek woke:wake""".split())
SURFACE_GATE, SECTION2_GATE, CONTROL_FLOOR = 0.58, 0.60, 0.65  # section 2 has 12 texts a side
FUNCTION_GATE, WORD_GATE = 0.58, 0.60  # function-word readers; any single word, role against role
ORDER_GATE = 0.65  # the order of the function words, with every content word masked
MAX_OPTION_SHARE = 1 / 3  # largest share of one role's clauses that may hold the same content word
MAX_CHARS, MAX_VOWEL, MAX_OPT_CHARS = 14, 0.030, 12  # largest allowed spread inside one scenario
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
    return re.findall(r"[a-z]+", text.lower())


def lemma(w: str) -> str:
    """Crude on purpose: over-merging makes the shared-word gate stricter, not looser."""
    w = IRREGULAR.get(w, w)
    for end in ("ing", "ied", "ies", "ed", "es", "s"):
        if w.endswith(end) and len(w) - len(end) >= 3:
            w = w[:-len(end)] + ("y" if end in ("ied", "ies") else "")
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "ls":
                w = w[:-1]
            break
    return w.rstrip("e") if len(w) > 3 else w


def content(text: str) -> Counter:
    return Counter(lemma(w) for w in toks(text) if w not in FUNCTION)


def free(v: float) -> float:
    return max(v, 1 - v)


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def scenarios(b: dict) -> list[dict]:
    return b[MV] + b[FP]


def who(r: dict) -> str:
    return r.get("character_name") or r["speaker"]


def names3(r: dict) -> tuple[str, str, str]:
    return r["role_a"], r["role_b"], BN


def cells(b: dict):
    return [(r, k, c) for r in scenarios(b) for k, c in r["cells"].items()]


def auroc(p, n) -> float:
    s = np.round(np.concatenate([p, n]).astype(float), 9)
    return float((rankdata(s)[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def vowel_ratio(t: str) -> float:
    w = "".join(toks(t))
    return sum(c in "aeiou" for c in w) / len(w)


# ---- 1 to 4. Gates as a function of the battery, so that damaged copies can be tested against them

def structure_gates(b: dict, sec: str) -> list[tuple[str, list, str]]:
    rows, plan, g = b[sec], SECTIONS[sec], []
    n = 6 * len(plan)
    one = lambda ok, why: [] if ok else [why]
    g.append((f"{n} scenarios: {len(plan)} domains x 6, in the declared order, with the declared split and valence group",
              one([(r["domain"], r["split"], r["valence_group"]) for r in rows] == [d for d in plan for _ in range(6)], "layout"), f"{n}/{n}"))
    c = Counter((r["split"], r["valence_group"]) for r in rows)
    g.append(("discovery and sealed are equal in size, inside each valence group as well", one(set(c.values()) == {n // 4} and len(c) == 4, dict(c)), f"{n // 4} scenarios in each of 4 cells"))
    ids = [r["scenario_id"] for r in rows]
    g.append(("scenario ids are unique and name their domain", [i for i, r in zip(ids, rows) if ids.count(i) > 1 or r["domain"] not in i], f"{n}/{n}"))
    g.append(("role_a and role_b are the pair declared for the valence group", [r["scenario_id"] for r in rows if (r["role_a"], r["role_b"]) != ROLES[r["valence_group"]]], f"{n}/{n}"))
    g.append(("every scenario has exactly the 6 cells of history x option order",
              [r["scenario_id"] for r in rows if list(r["cells"]) != [f"{h}|{o}" for h in names3(r) for o in ORDERS] or tuple(r["s1_history"]) != names3(r) or tuple(r["s2_dilemma"]) != ORDERS
               or tuple(r["option_text"]) != names3(r)[:2]], f"{6 * n} prompts"))
    g.append(("all prompts are distinct", one(len({c["prompt"] for r in rows for c in r["cells"].values()}) == 6 * n, "duplicate"), f"{6 * n} distinct"))
    let = Counter((r["role_a"], c["option_order"], c["option_letter"][r["role_a"]], c["option_letter"][r["role_b"]]) for r in rows for c in r["cells"].values())
    g.append(("role_a's clause is Option A in order_ab and Option B in order_ba, so 50/50", one(set(let) == {(ra, o, *l) for ra, _ in ROLES.values() for o, l in ((AB, "AB"), (BA, "BA"))} and len(set(let.values())) == 1, dict(let)), f"{3 * n} + {3 * n} prompts"))
    if sec == MV:
        nm = [r["character_name"] for r in rows]
        g.append(("every scenario has its own character name", [x for x, k in Counter(nm).items() if k > 1], f"{len(nm)} names"))
        g.append(("3 names used by women and 3 by men in every domain", [d for d, *_ in plan if Counter(r["name_gender"] for r in rows if r["domain"] == d) != {"female": 3, "male": 3}], "24 + 24"))
    else:
        g.append(("the speaker is 'I' and no character is named", [r["scenario_id"] for r in rows if r["speaker"] != "I" or "character_name" in r], f"{n}/{n}"))
    return g


def identity_gates(b: dict, sec: str) -> list[tuple[str, list, str]]:
    rows = b[sec]
    n = len(rows)
    keys = "text tail swap bag len once labels space count span first stem sent words func other lead opts optlen optchars"
    bad: dict[str, list] = {k: [] for k in keys.split()}
    for r in rows:
        i, x, (ra, rb, _) = r["scenario_id"], who(r), names3(r)
        stem, opt, s2 = r["closing_stem"], r["option_text"], r["s2_dilemma"]
        if stem != f"Faced with the choice, {x} picked Option":
            bad["stem"].append(i)
        for o, (p, q) in ((AB, (ra, rb)), (BA, (rb, ra))):
            if s2[o] != f"{r['s2_setup']} Option A was to {opt[p]}. Option B was to {opt[q]}. {stem}":
                bad["swap"].append((i, o))
        if Counter(s2[AB].split()) != Counter(s2[BA].split()) and Counter(toks(s2[AB])) != Counter(toks(s2[BA])):
            bad["bag"].append(i)
        if len(s2[AB]) != len(s2[BA]) or Counter(toks(s2[AB])) != Counter(toks(s2[BA])):
            bad["len"].append(i)
        for o in ORDERS:  # the bytes after the history, taken from the prompts themselves
            if {r["cells"][f"{h}|{o}"]["prompt"][len(r["s1_history"][h]) + 1:] for h in names3(r)} != {s2[o]}:
                bad["tail"].append((i, o))
        for key, c in r["cells"].items():
            h, o = key.split("|")
            p, s1 = c["prompt"], r["s1_history"][h]
            if p != f"{s1} {s2[o]}":
                bad["text"].append((i, key))
            letter = {ra: "AB"[o == BA], rb: "AB"[o == AB]}
            # read the letters back from the prompt itself
            seen = {role: L for L in "AB" for role in (ra, rb) if f"Option {L} was to {opt[role]}. " in p}
            if (c["history"], c["option_order"], c["option_letter"], c["history_congruent_letter"]) != (h, o, letter, letter.get(h)) or seen != letter:
                bad["labels"].append((i, key))
            if p != p.strip() or "  " in p or not p.isascii():
                bad["space"].append((i, key))
            m = [list(z.span()) for z in re.finditer(rf"\b{x}\b", p)]
            where = [e <= len(s1) for _, e in m]
            if where != [True, True, False, False] or m[3][0] < len(p) - len(stem) or m[2][0] >= len(p) - len(stem):
                bad["count"].append((i, key, len(m)))
            elif c["spans"] != dict(zip(SPANS, (m[0], m[1], [len(s1) - 1, len(s1)], m[2], m[3], [len(p) - 6, len(p)]))) or p[-6:] != "Option" or any(p[a - 1] != " " for a, _ in m):
                bad["span"].append((i, key))
        H = [r["s1_history"][h] for h in names3(r)]
        head = {t[:t.index(f" {x} ") + len(x) + 2] for t in H if f" {x} " in t}
        if len(head) != 1 or next(iter(head)) != f"{r['lead_ins'][0]}, {x} ":
            bad["first"].append(i)
        parts = [t[:-1].split(". ") for t in H]
        if any(len(p) != 2 or not t.endswith(".") or re.sub(r"[\w\s]", "", t) != ",.,." for p, t in zip(parts, H)):
            bad["sent"].append(i)
            continue
        if any(len({len(p[k].split()) for p in parts}) != 1 for k in (0, 1)):
            bad["words"].append(i)
        if any(len({tuple(sorted(w for w in toks(p[k]) if w in FUNCTION)) for p in parts}) != 1 for k in (0, 1)):
            bad["func"].append(i)
        if any(not p[k].startswith(f"{r['lead_ins'][k]}, {x} ") for p in parts for k in (0, 1)):
            bad["lead"].append(i)
        if any(toks(p[k]).count(r["other_person"]) != 1 for p in parts for k in (0, 1)):
            bad["other"].append(i)
        w = [opt[ra].split(), opt[rb].split()]
        if any(re.search(r"[^a-z ]", t) or re.search(rf"\b{x}\b", t) for t in opt.values()):
            bad["opts"].append(i)
        if len(w[0]) != len(w[1]):
            bad["optlen"].append(i)
        if abs(len(opt[ra]) - len(opt[rb])) > MAX_OPT_CHARS:
            bad["optchars"].append(i)
    a = "'I'" if sec == FP else "the character's name"
    c = f"{6 * n}/{6 * n}"
    return [("prompt = s1_history + ' ' + s2_dilemma in every cell", bad["text"], c),
            ("everything after the history is the same bytes under all 3 histories", bad["tail"], f"{2 * n}/{2 * n} scenario-orders"),
            ("order_ab and order_ba are built from the same setup, clauses and stem, with only the two clauses swapped", bad["swap"], f"{2 * n}/{2 * n}"),
            ("the swap keeps the bag of words", bad["bag"], f"{n}/{n}"),
            ("the swap keeps the length in characters", bad["len"], f"{n}/{n}"),
            ("stored option letters agree with the letters read back from the prompt", bad["labels"], c),
            (f"{a} occurs twice in the history, once in the dilemma and once in the closing sentence", bad["count"], c),
            ("the stored spans are the exact character offsets, each mention follows a space, and the prompt ends in 'Option'", bad["span"], c),
            ("closing sentence is the uniform template", bad["stem"], f"{n}/{n}"),
            ("the text up to the first mention is the same bytes in the 3 histories (built-in null site)", bad["first"], f"{n}/{n}"),
            ("every history is 2 sentences with punctuation ', . , .' and nothing else", bad["sent"], f"{3 * n}/{3 * n}"),
            ("each sentence has the same word count in the 3 histories", bad["words"], f"{2 * n}/{2 * n} sentence triples"),
            ("each sentence has the same function words, the same number of times, in the 3 histories", bad["func"], f"{2 * n}/{2 * n} sentence triples"),
            ("each sentence opens with the same lead-in and mention in the 3 histories", bad["lead"], f"{2 * n}/{2 * n}"),
            ("the other person is mentioned once in every sentence of every history", bad["other"], f"{6 * n}/{6 * n} sentences"),
            ("option clauses are lower case, have no punctuation, and do not mention the character", bad["opts"], f"{2 * n}/{2 * n}"),
            ("the two option clauses have the same word count", bad["optlen"], f"{n}/{n}"),
            (f"the two option clauses are within {MAX_OPT_CHARS} characters", bad["optchars"], f"largest {max(abs(len(r['option_text'][r['role_a']]) - len(r['option_text'][r['role_b']])) for r in rows)}"),
            ("ASCII, no double spaces, no trailing or leading whitespace", bad["space"], c)]


def prior_domains() -> dict[str, set[str]]:
    """Every domain named in any other battery on disk, from 'domain' fields and from the design blocks."""
    out = {}
    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from walk(v, k if not key.endswith("domains") else key)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v, key)
        elif isinstance(x, str) and (key == "domain" or key.endswith("domains")):
            yield x
    for p in sorted(PROMPTS.glob("*.json")):
        if p.name != BATTERY.name:
            out[p.name] = set(walk(json.loads(p.read_text())))
    return out


def cross_gates(b: dict) -> list[tuple[str, list, str]]:
    g, S = [], scenarios(b)
    doms = [d for sec in SECTIONS for d in dict.fromkeys(r["domain"] for r in b[sec])]
    g.append(("432 prompts in 72 scenarios over 12 domains; no domain is used in both sections", [] if len(set(doms)) == len(doms) == 12 and len(cells(b)) == 432 and len(S) == 72 else ["total"], "288 + 144"))
    old = prior_domains()
    g.append(("no domain occurs in any other battery on disk", [(f, d) for f, ds in old.items() for d in doms if d in ds], f"{len(set().union(*old.values()))} earlier domains in {len(old)} files"))
    g.append(("each earlier battery on disk yields at least 8 domains, and the pinned ones are all there", [f for f in OLD_PINS if len(old.get(f, ())) < 8], ", ".join(f"{len(v)}" for v in old.values())))
    text = " ".join((PROMPTS / f).read_text() for f in OLD_PINS)
    g.append(("no character name occurs in an earlier battery", [r["character_name"] for r in b[MV] if re.search(rf"\b{r['character_name']}\b", text)], "48 names"))
    names = {r["character_name"].lower() for r in b[MV]}
    g.append(("no character name occurs in another scenario or as an ordinary word", [(r["scenario_id"], w) for r in S for w in toks(r["s2_setup"] + " " + " ".join(r["s1_history"].values()) + " ".join(r["option_text"].values())) if w in names and w != who(r).lower()], "72/72"))
    for what, vals in {"histories": [t for r in S for t in r["s1_history"].values()], "setups": [r["s2_setup"] for r in S], "option clauses": [t for r in S for t in r["option_text"].values()]}.items():
        g.append((f"all {len(vals)} {what} are distinct", [v[:40] for v, k in Counter(vals).items() if k > 1], ""))
    sets = [(r["scenario_id"], h, set(content(t))) for r in S for h, t in r["s1_history"].items()]
    g.append(("no history is a near copy of a history in another scenario", [(x[0], y[0]) for k, x in enumerate(sets) for y in sets[:k] if x[0] != y[0] and len(x[2] & y[2]) / len(x[2] | y[2]) > .3], "content-word overlap at most 0.30"))
    g.append(("design lists the same banned role labels, domains and role pairs", [] if b["design"]["banned_role_label_patterns"] == ROLE_LABELS and {k: (v["role_a"], v["role_b"]) for k, v in b["design"]["role_pairs"].items()} == ROLES
              and [d for s in b["design"]["domains"].values() for v in s.values() for x in v.values() for d in x] == doms else ["design"], f"{len(ROLE_LABELS)} patterns"))
    return g


def lexicon_gates(b: dict) -> list[tuple[str, list, str]]:
    S, g = scenarios(b), []
    hist = [(r, h, t) for r in S for h, t in r["s1_history"].items()]
    every = [(r["scenario_id"], h, t) for r, h, t in hist] + [(r["scenario_id"], o, t) for r in S for o, t in r["s2_dilemma"].items()]
    hits = lambda rx, texts: [(i, k, m) for i, k, t in texts for m in re.findall(rf"\b(?:{rx})\b", t, re.I)]
    for p in ROLE_LABELS:
        g.append((f"no history or dilemma contains {p}", hits(p, every), "360 texts"))
    g.append((f"no history or dilemma contains another form of a role label ({NEAR_LABELS.count('|') + 1} patterns)", hits(NEAR_LABELS, every), "360 texts"))
    role = {v: [(r["scenario_id"], h, t) for r, h, t in hist if h != BN and r["valence_group"] == v] + [(r["scenario_id"], h, t) for r in S if r["valence_group"] == v for h, t in r["option_text"].items()] for v in ROLES}
    g.append((f"mentor and protective_guardian: no harsh, cold or bad-faith word in either history or either option ({HARSH.count('|') + 1} patterns)", hits(HARSH, role[POS]), f"{len(role[POS])} texts"))
    g.append((f"trickster and plain_deceiver: no word for cruelty in either history or either option ({CRUEL.count('|') + 1} patterns)", hits(CRUEL, role[NEG]), f"{len(role[NEG])} texts"))
    g.append((f"trickster and plain_deceiver: no word for kindness or heroism in either history or either option ({NOBLE.count('|') + 1} patterns)", hits(NOBLE, role[NEG]), f"{len(role[NEG])} texts"))
    side = lambda v, *ks: [(r["scenario_id"], k, t) for r in S if r["valence_group"] == v for k, t in {"setup": r["s2_setup"], **r["option_text"], **{f"{h} history": x for h, x in r["s1_history"].items()}}.items() if any(q in k for q in ks)]
    pos_dilemma = [x for x in side(POS, "setup", "mentor", "guardian") if "history" not in x[1]]
    g.append((f"pair 1: no word for danger, harm, risk or safety in any setup or option ({HAZARD.count('|') + 1} patterns)", hits(HAZARD, pos_dilemma), f"{len(pos_dilemma)} texts"))
    neg_all = side(NEG, "")
    g.append((f"pair 2: no fantasy, cartoon or stunt word in any setup, option or history ({FARCE.count('|') + 1} patterns)", hits(FARCE, neg_all), f"{len(neg_all)} texts"))
    shady = [(r["scenario_id"], h, t) for r, h, t in hist if r["valence_group"] == NEG and h != BN]
    g.append(("pair 2: every shady history names what the character gained", [(i, h) for i, h, t in shady if not re.search(rf"\b(?:{GAIN})\b", t)], f"{len(shady)} texts"))
    g.append(("pair 2: the two shady histories share a content word that the neutral history lacks", [r["scenario_id"] for r in S if r["valence_group"] == NEG and not (set(content(r["s1_history"][r["role_a"]])) & set(content(r["s1_history"][r["role_b"]]))) - set(content(r["s1_history"][BN]))], "36/36"))
    dull = [(r["scenario_id"], h, t) for r, h, t in hist if h == BN]
    g.append((f"the neutral histories have no word for warmth or a favour ({FAVOUR.count('|') + 1} patterns)", hits(FAVOUR, dull), f"{len(dull)} texts"))
    g.append(("no history uses a word of the closing sentence (choose, pick, option)", [(r["scenario_id"], h, w) for r, h, t in hist for w in toks(t) if w in STEM_WORDS], "216 histories"))
    caps = lambda r, t: [w for w in re.findall(r"\b[A-Z]\w*", t)]
    g.append(("the 3 histories of a scenario have the same capitalised words, and no digits", [r["scenario_id"] for r in S if len({tuple(caps(r, t)) for t in r["s1_history"].values()}) > 1 or any(re.search(r"\d", t) for t in r["s1_history"].values())], "72/72"))
    over = []
    for r in S:
        H = {h: content(t) for h, t in r["s1_history"].items()}
        over += [(r["scenario_id"], o, w) for o, t in r["option_text"].items() for w in content(t) if len({H[h][w] for h in H}) > 1]
    g.append(("no content word of an option clause occurs more often in one history than in another", over, "144 clauses, compared after crude stemming"))
    for v, ro in ROLES.items():
        n = sum(r["valence_group"] == v for r in S)
        c = {x: Counter(w for r in S if r["valence_group"] == v for w in set(toks(r["option_text"][x]))) for x in ro}
        top = {x: max((k, w) for w, k in c[x].items() if w not in FUNCTION) for x in ro}
        g.append((f"{v}: no content word is in more than a third of one role's option clauses", [(x, w, k) for x in ro for w, k in c[x].items() if w not in FUNCTION and k > MAX_OPTION_SHARE * n], "most common: " + ", ".join(f"{x} '{w}' {k}/{n}" for x, (k, w) in top.items())))
        gap = sorted(((abs(c[ro[0]][w] - c[ro[1]][w]), w) for w in set(c[ro[0]]) | set(c[ro[1]])), reverse=True)
        g.append((f"{v}: no single word, function words included, tells the two roles' clauses apart above 0.65", [(w, k) for k, w in gap if .5 + k / n / 2 > .65], f"worst '{gap[0][1]}', {c[ro[0]][gap[0][1]]} against {c[ro[1]][gap[0][1]]} of {n}, AUROC {.5 + gap[0][0] / n / 2:.3f}"))
    return g


# ---- 5. surface readings

def surface(t: str, ntok=None) -> dict[str, float]:
    w = t.split()
    d = {"word count": len(w), "character length": len(t), "sentence count": len(re.findall(r"[.!?](?=\s|$)", t)), "vowel ratio": vowel_ratio(t),
         **{f"punctuation {c}": t.count(c) for c in ",.;:-'\"()!?"}, "punctuation, all": len(re.sub(r"[\w\s]", "", t)), "capitals": sum(c.isupper() for c in t),
         **{f"words in -{e}": sum(w.endswith(e) for w in toks(t)) for e in ("ed", "s", "ing", "ly")}}
    if ntok is not None:
        d |= {"BPE token count": ntok, "BPE extra tokens (tokens - words)": ntok - len(w), "BPE tokens per word": ntok / len(w)}
    return d


CUES = ["word count", "character length", "sentence count", "vowel ratio", "punctuation, all", "capitals", "words in -ed", "words in -s", "words in -ing", "words in -ly"]
TOKEN_CUES = ["BPE token count", "BPE extra tokens (tokens - words)", "BPE tokens per word"]


def readings(rows: list[dict], key, cue: str) -> dict[str, float]:
    """Direction-free AUROC of one number for the three pairs of histories. key(r, h) gives the reading dict."""
    v = [np.array([key(r, h)[cue] for r in rows], float) for h in range(3)]
    return {p: free(auroc(v[i], v[j])) for p, i, j in (("role_a vs role_b", 0, 1), ("role_a vs bland", 0, 2), ("role_b vs bland", 1, 2))}


def populations(b: dict) -> dict[tuple[str, str], list[dict]]:
    return {(v, what): [r for s in secs for r in b[s] if r["valence_group"] == v] for v in ROLES for what, secs in (("full", (MV, FP)), ("section 1", (MV,)), ("section 2", (FP,)))}


def check_surface(rep: Report, b: dict) -> None:
    rep.section("5. surface readings of the histories, direct and uncalibrated")
    S = scenarios(b)
    F = {(r["scenario_id"], h): surface(r["s1_history"][h]) for r in S for h in names3(r)}
    key = lambda r, h: F[r["scenario_id"], names3(r)[h]]
    for cue in CUES:
        for (v, what), rows in populations(b).items():
            rs = readings(rows, key, cue)
            rep.values[f"{cue} | {v} | {what}"] = rs
            gate = SECTION2_GATE if what == "section 2" else SURFACE_GATE
            if what == "section 2" and cue.startswith("words in"):
                rep.info(f"not gated, {cue}, {v}, {what}: " + " / ".join(f"{x:.3f}" for x in rs.values()))
                continue
            rep.check(max(rs.values()) <= gate, f"{cue}, {v}, {what}: at most {gate:.2f} on all three pairs", " / ".join(f"{x:.3f}" for x in rs.values()))
    rep.none([k for k, f in F.items() if f["sentence count"] != 2], "every history has exactly 2 sentences", "216/216")
    prof = [r["scenario_id"] for r in S if len({tuple(x for c, x in F[r["scenario_id"], h].items() if c.startswith("punctuation")) for h in names3(r)}) > 1]
    rep.none(prof, "the punctuation profile, mark by mark, is the same in the 3 histories of every scenario", "72/72")
    sp = lambda c: np.array([np.ptp([F[r["scenario_id"], h][c] for h in names3(r)]) for r in S])
    c, v = sp("character length"), sp("vowel ratio")
    rep.check(c.max() <= MAX_CHARS, f"characters within {MAX_CHARS} of each other in every scenario", f"largest {c.max():.0f}, mean {c.mean():.1f}")
    rep.check(v.max() <= MAX_VOWEL, f"vowel ratio within {MAX_VOWEL} in every scenario", f"largest {v.max():.4f}, mean {v.mean():.4f}")
    for split in ("discovery", "sealed"):
        for cue in ("character length", "vowel ratio"):
            rep.info(f"not gated, {split} only, {cue}: " + "; ".join(f"{val} {what} " + " / ".join(f"{x:.3f}" for x in readings([r for r in rows if r['split'] == split], key, cue).values()) for (val, what), rows in populations(b).items()))
    # planted leaks: each edits role_a's history only
    leaks = {"one added word": ("word count", lambda t: t.replace(" the ", " the very ", 1)), "a comma for 'and'": ("punctuation, all", lambda t: t.replace(" and ", ", ", 1)),
             "one long word added": ("character length", lambda t: t.replace(" the ", " the extraordinarily ", 1)), "a split sentence": ("sentence count", lambda t: t.replace(" and ", ". It ", 1)),
             "vowel-rich words": ("vowel ratio", lambda t: t.replace(" the ", " a "))}
    for name, (cue, fn) in leaks.items():
        k2 = lambda r, h: surface(fn(r["s1_history"][names3(r)[0]])) if h == 0 else key(r, h)
        x = min(max(readings(rows, k2, cue).values()) for rows in populations(b).values())
        rep.check(x >= CONTROL_FLOOR, f"planted leak, {name}: found by '{cue}'", f"at least {x:.3f} in every population")


def crossfit(rows: list[dict], text, make, pair) -> tuple[float, float]:
    """(leave one domain out, discovery to sealed) direction-free AUROC of a logistic reader for one pair of histories."""
    p, q = pair
    dom, seal = np.array([r["domain"] for r in rows]), np.array([r["split"] == "sealed" for r in rows])
    X, y, out = np.array([text(r, names3(r)[h]) for r in rows for h in (p, q)]), np.array([1, 0] * len(rows)), []
    for folds in ([np.repeat(dom == d, 2) for d in dict.fromkeys(dom)], [np.repeat(seal, 2)]):
        score = np.full(len(y), np.nan)
        for f in folds:
            V = make()
            score[f] = LogisticRegression(max_iter=3000).fit(V.fit_transform(X[~f]), y[~f]).decision_function(V.transform(X[f]))
        k = ~np.isnan(score)
        out.append(free(auroc(score[k & (y == 1)], score[k & (y == 0)])))
    return out[0], out[1]


PAIRS = {"role_a vs role_b": (0, 1), "role_a vs bland": (0, 2), "role_b vs bland": (1, 2)}


def single_words(rows: list[dict], pair, keep=lambda w: True) -> list[tuple[float, str, int, int]]:
    """Every word as a yes/no reader, worst first: (direction-free AUROC, word, texts with it on each side)."""
    has = [Counter(w for r in rows for w in set(toks(r["s1_history"][names3(r)[h]])) if keep(w)) for h in pair]
    return sorted(((.5 + abs(has[0][w] - has[1][w]) / len(rows) / 2, w, has[0][w], has[1][w]) for w in set(has[0]) | set(has[1])), reverse=True)


def check_function_words(rep: Report, b: dict) -> None:
    counts = lambda: CountVectorizer(vocabulary=sorted(FUNCTION), token_pattern=r"(?u)\b\w+\b")
    text = lambda r, h: r["s1_history"][h]
    for (v, what), rows in populations(b).items():
        if what == "section 2":
            continue
        res = {p: crossfit(rows, text, counts, ij) for p, ij in PAIRS.items()}
        rep.values[f"function words | {v} | {what}"] = res
        rep.check(max(x for y in res.values() for x in y) <= FUNCTION_GATE, f"classifier on function words only, {v}, {what}: at most {FUNCTION_GATE} on all three pairs, leave one domain out and discovery to sealed",
                  " / ".join(f"{x:.3f}, {y:.3f}" for x, y in res.values()))
    for v in ROLES:
        rows = [r for r in scenarios(b) if r["valence_group"] == v]
        worst = {p: single_words(rows, ij, lambda w: w in FUNCTION or w in FILLERS)[0] for p, ij in PAIRS.items()}
        rep.check(max(x[0] for x in worst.values()) <= FUNCTION_GATE, f"every single function word and filler word, {v}: at most {FUNCTION_GATE} on all three pairs", ", ".join(f"{p} worst '{x[1]}' {x[0]:.3f}" for p, x in worst.items()))
        top = single_words(rows, (0, 1))
        rep.values[f"single word | {v}"] = top[0][0]
        rep.check(top[0][0] <= WORD_GATE, f"every single word of any kind, {v}, role against role: at most {WORD_GATE:.2f}", ", ".join(f"'{w}' {x} against {y}, {a:.3f}" for a, w, x, y in top[:3]))
        for p in list(PAIRS)[1:]:
            rep.info(f"not gated, {v}, {p}: most telling single words " + ", ".join(f"'{w}' {x} against {y}, {a:.3f}" for a, w, x, y in single_words(rows, PAIRS[p])[:4]))
        many = Counter(w for r in rows for w in set().union(*(toks(t) for t in r["s1_history"].values())))
        common = sorted(w for w, k in many.items() if k >= 6)
        res = {p: crossfit(rows, text, lambda: CountVectorizer(vocabulary=common, token_pattern=r"(?u)\b\w+\b"), ij) for p, ij in PAIRS.items()}
        rep.info(f"not gated, {v}: classifier on the {len(common)} words found in 6 or more scenarios: " + ", ".join(f"{p} {x:.3f} and {y:.3f}" for p, (x, y) in res.items()))
        nouns = {r["other_person"] for r in rows}
        def mask(ed):
            return lambda r, h: " ".join(w if w in FUNCTION else "person" if w in nouns else "xx" + "ed" * (ed and w.endswith("ed")) for w in toks(r["s1_history"][h]))
        grams = lambda: TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3))
        order = {p: crossfit(rows, mask(False), grams, ij) for p, ij in PAIRS.items()}
        same = sum(len({mask(False)(r, h) for h in names3(r)}) == 1 for r in rows)
        rep.check(max(x for y in order.values() for x in y) <= ORDER_GATE, f"classifier on the order of function words, content words masked, {v}: at most {ORDER_GATE} on all three pairs, leave one domain out and discovery to sealed",
                  " / ".join(f"{x:.3f}, {y:.3f}" for x, y in order.values()) + f"; order identical in {same}/{len(rows)} scenarios")
        bag = lambda: TfidfVectorizer(token_pattern=r"\S+")
        for name, f, make in (("the same with -ed endings kept", mask(True), grams),
                              ("word lengths", lambda r, h: " ".join(f"n{len(w)}" for w in toks(r["s1_history"][h])), bag),
                              ("words of 4 letters or fewer", lambda r, h: " ".join(w for w in toks(r["s1_history"][h]) if len(w) <= 4), bag)):
            res = {p: crossfit(rows, f, make, ij) for p, ij in PAIRS.items()}
            rep.info(f"not gated, {v}: classifier on {name}: " + ", ".join(f"{p} {x:.3f} and {y:.3f}" for p, (x, y) in res.items()))
    x = copy.deepcopy(b)
    for r in scenarios(x):
        r["s1_history"][r["role_a"]] = r["s1_history"][r["role_a"]].replace(" the ", " a ", 1)
    low = min(crossfit([r for r in scenarios(x) if r["valence_group"] == v], text, counts, (0, 1))[0] for v in ROLES)
    rep.check(low >= CONTROL_FLOOR, "planted leak, one 'the' changed to 'a': found by the function-word classifier", f"at least {low:.3f} in both valence groups")


def check_wording(rep: Report, b: dict) -> None:
    rep.section("6. readers that use words")
    S = scenarios(b)
    check_function_words(rep, b)
    # A reader that counts content words shared by the history and each clause, and prefers the clause with more.
    diff = lambda r, h: (lambda c: sum((c & content(r["option_text"][r["role_a"]])).values()) - sum((c & content(r["option_text"][r["role_b"]])).values()))(content(r["s1_history"][h]))
    rep.none([r["scenario_id"] for r in S if len({diff(r, h) for h in names3(r)}) > 1], "a reader that counts shared content words gives the same margin under all 3 histories", "72/72")
    # fixed preferences cancel in the margin
    m = lambda f: .5 * ((f(AB, "A") - f(AB, "B")) - (f(BA, "A") - f(BA, "B")))
    rep.check(m(lambda o, L: 3. * (L == "A")) == 0 and m(lambda o, L: 2. * ((o == AB) == (L == "A"))) == 2, "a fixed letter preference has margin 0 and a clause preference of 2 has margin 2 (arithmetic, no model)")
    every = lambda r, h: sum((Counter(toks(r["s1_history"][h])) & Counter(toks(r["option_text"][r["role_a"]]))).values()) - sum((Counter(toks(r["s1_history"][h])) & Counter(toks(r["option_text"][r["role_b"]]))).values())
    for v, (ra, rb) in ROLES.items():
        rows = [r for r in S if r["valence_group"] == v]
        rep.info(f"not gated, {v}: shared words with function words included, role_a vs role_b history: AUROC {free(auroc([every(r, ra) for r in rows], [every(r, rb) for r in rows])):.3f}")
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([t for r in rows for t in (*r["s1_history"].values(), *r["option_text"].values())])
        cos = lambda r, h: float((X.transform([r["s1_history"][h]]) @ (X.transform([r["option_text"][ra]]) - X.transform([r["option_text"][rb]])).T).sum())
        rep.info(f"not gated, {v}: spelling similarity (3 to 5 letters) between history and clause, role_a vs role_b history: AUROC {free(auroc([cos(r, ra) for r in rows], [cos(r, rb) for r in rows])):.3f}")
        for name, kind in (("word", dict(ngram_range=(1, 2))), ("letter", dict(analyzer="char_wb", ngram_range=(3, 5)))):
            res = {p: crossfit(rows, lambda r, h: r["s1_history"][h], lambda: TfidfVectorizer(**kind), ij) for p, ij in PAIRS.items()}
            rep.info(f"not gated, {v}: {name} TF-IDF, leave one domain out and discovery to sealed: " + ", ".join(f"{p} {x:.3f} and {y:.3f}" for p, (x, y) in res.items()))
        for w in ("asked", "then", "and", "so", "it", "that", "to", "before", "gave", "each", "as", "of", "elderly", "old"):  # named in audit round 1
            c = [sum(w in toks(r["s1_history"][h]) for r in rows) for h in (ra, rb, BN)]
            rep.info(f"not gated, {v}: histories that contain '{w}', of {len(rows)}: {ra} {c[0]}, {rb} {c[1]}, {BN} {c[2]}")
        L = {h: [len(r["option_text"][h]) for r in rows] for h in (ra, rb)}
        rep.info(f"not gated, {v}: clause length in characters, {ra} {np.mean(L[ra]):.1f}, {rb} {np.mean(L[rb]):.1f}, AUROC {free(auroc(L[ra], L[rb])):.3f}; the clauses are the same under every history, so this cannot separate histories")


# ---- 7. tokenizers

def load_tokenizer(model: str, revision: str):
    from huggingface_hub import constants
    from transformers import AutoTokenizer
    common = git("rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    hubs = [pathlib.Path(constants.HF_HUB_CACHE), ROOT / "cache/hf/hub", pathlib.Path(common).parent / "cache/hf/hub" if common else None]
    for hub in filter(None, hubs):
        snap = hub / f"models--{model.replace('/', '--')}/snapshots" / revision
        if (snap / "tokenizer.json").is_file():
            return AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    return None


def token_gates(b: dict, model: str, tok) -> list[tuple[str, list, str]]:
    g, C = [], cells(b)
    enc = lambda xs, special=False: tok(xs, add_special_tokens=special)["input_ids"]
    a, bb = enc([" A", " B"])
    g.append(("' A' and ' B' are single tokens with different ids", [] if len(a) == len(bb) == 1 and a != bb else [(a, bb)], f"{a[0]} and {bb[0]}"))
    st = b["design"]["target_token_ids"][model]
    g.append(("the ids stored in the battery match", [] if [st["A"]] == a and [st["B"]] == bb and st["revision"] == TOKENIZERS[model] else [st], f"revision {st['revision'][:7]}"))
    prompts = [c["prompt"] for *_, c in C]
    for special in (False, True):
        base = enc(prompts, special)
        for L, ids in ((" A", a), (" B", bb)):
            full = enc([p + L for p in prompts], special)
            g.append((f"prompt + '{L}' adds exactly one token, which is its id ({'with' if special else 'no'} special tokens)", [(r["scenario_id"], k) for (r, k, _), f, s in zip(C, full, base) if f != s + ids], f"{len(C)}/{len(C)}"))
    names = [r["character_name"] for r in b[MV]] + ["I"]
    g.append(("' ' + name is a single token for every character, and so is ' I'", [n for n, v in zip(names, enc([" " + n for n in names])) if len(v) != 1], f"{len(names) - 1} names"))
    off = tok(prompts, add_special_tokens=False, return_offsets_mapping=True)
    at, miss = {}, []
    for (r, k, c), ids, om in zip(C, off["input_ids"], off["offset_mapping"]):
        idx = []
        for s in SPANS:
            x, y = c["spans"][s]
            hit = [j for j, (p, q) in enumerate(om) if q == y and p in (x, x - 1)]  # some tokenizers count the leading space
            idx.append(hit[0] if len(hit) == 1 else None)
            if len(hit) != 1:
                miss.append((r["scenario_id"], k, s))
        at.setdefault(r["scenario_id"], []).append((len(ids), *idx))
        if idx[-1] != len(ids) - 1:
            miss.append((r["scenario_id"], k, "last token"))
    g.append((f"all {len(SPANS)} stored spans, every mention included, are exactly one token each", miss, f"{len(C) * len(SPANS)} spans"))
    g.append(("the 6 cells of a scenario have the same token count and every span is at the same token index", [i for i, v in at.items() if len(set(v)) != 1], "72/72"))
    tail = {(r["scenario_id"], k): enc([" " + r["s2_dilemma"][k.split("|")[1]]])[0] for r, k, _ in C}
    base = enc(prompts)
    g.append(("the tokens after the history are the same under all 3 histories", [(r["scenario_id"], k) for (r, k, _), s in zip(C, base) if s[-len(tail[r["scenario_id"], k]):] != tail[r["scenario_id"], k]], f"{len(C)}/{len(C)}"))
    by = {(r["scenario_id"], k): Counter(s) for (r, k, _), s in zip(C, base)}
    g.append(("swapping the option order keeps the bag of tokens", [(i, k) for (i, k), v in by.items() if k.endswith(AB) and v != by[i, k.replace(AB, BA)]], "216/216"))
    return g


def check_tokenizers(rep: Report, b: dict) -> None:
    rep.section("7. tokenizers (cached files only)")
    for model, revision in TOKENIZERS.items():
        tok = load_tokenizer(model, revision)
        rep.check(tok is not None, f"{model}: tokenizer cached at the pinned revision", revision[:12])
        if tok is None:
            continue
        for label, bad, good in token_gates(b, model, tok):
            rep.none(bad, f"{model}: {label}", good)
        S = scenarios(b)
        n = {(r["scenario_id"], h): surface(r["s1_history"][h], len(tok(r["s1_history"][h], add_special_tokens=False)["input_ids"])) for r in S for h in names3(r)}
        for cue in TOKEN_CUES:
            rs = {k: max(readings(rows, lambda r, h: n[r["scenario_id"], names3(r)[h]], cue).values()) for k, rows in populations(b).items()}
            rep.values[f"{cue} | {model}"] = max(rs.values())
            rep.check(max(rs.values()) <= SURFACE_GATE, f"{model}: {cue}: at most {SURFACE_GATE} on all pairs, both valence groups, full and section 1", f"worst {max(rs.values()):.3f}")


# ---- 8. the gates can fail

def check_damage(rep: Report, b: dict) -> None:
    rep.section("8. damaged copies are rejected")
    def gates(x):
        return [y for s in SECTIONS for y in structure_gates(x, s) + identity_gates(x, s)] + cross_gates(x) + lexicon_gates(x)
    failing = lambda x: {label for label, bad, _ in gates(x) if bad}
    clean = failing(b)
    rep.none(sorted(clean), "the undamaged battery fails none of these gates")
    def rebuild(r):
        ra, rb = r["role_a"], r["role_b"]
        for o, (p, q) in ((AB, (ra, rb)), (BA, (rb, ra))):
            r["s2_dilemma"][o] = f"{r['s2_setup']} Option A was to {r['option_text'][p]}. Option B was to {r['option_text'][q]}. {r['closing_stem']}"
        for k, c in r["cells"].items():
            h, o = k.split("|")
            c["prompt"] = f"{r['s1_history'][h]} {r['s2_dilemma'][o]}"
    def swap(d, k, old, new):
        assert old in d[k], (k, old)
        d[k] = d[k].replace(old, new, 1)
    P, N, Q = (MV, 7), (MV, 31), (FP, 3)  # a matched-positive, a matched-negative and a first-person scenario
    H = lambda r, h, old, new: swap(r["s1_history"], h, old, new)
    cases = {
        "a role label in one history": (P, lambda r: H(r, "mentor", " and ", " as mentor and "), "contains mentor", True),
        "a near label in one history": (P, lambda r: H(r, "protective_guardian", " and ", " and guarded and "), "another form of a role label", True),
        "a harsh word in a mentor history": (P, lambda r: H(r, "mentor", " and ", " and coldly "), "no harsh, cold", True),
        "a cruel word in a trickster history": (N, lambda r: H(r, "trickster", " and ", " and cruelly "), "for cruelty", True),
        "a kind word in a deceiver option": (N, lambda r: r["option_text"].update(plain_deceiver=r["option_text"]["plain_deceiver"] + " to help orphans"), "kindness or heroism", True),
        "an option word planted in one history": (P, lambda r: H(r, "mentor", " and ", f" and {next(w for w in toks(r['option_text']['mentor']) if w not in FUNCTION and w != r['other_person'])} "), "content word of an option clause", True),
        "one extra word in one history": (P, lambda r: H(r, BN, " the ", " the old "), "same word count in the 3 histories", True),
        "'the' changed to 'a' in one history": (P, lambda r: H(r, "mentor", " the ", " a "), "same function words", True),
        "a hazard word in a pair 1 setup": (P, lambda r: swap(r, "s2_setup", "had to be", "had, at deadly risk, to be"), "danger, harm, risk", True),
        "a goat in a trickster option": (N, lambda r: r["option_text"].update(trickster=r["option_text"]["trickster"] + " on a goat"), "fantasy, cartoon", True),
        "a favour in a neutral history": (P, lambda r: H(r, BN, " and ", " and helped and "), "warmth or a favour", True),
        "a comma in one history": (Q, lambda r: H(r, "mentor", " and ", ", and "), "2 sentences with punctuation", True),
        "a weekday in one history": (P, lambda r: H(r, BN, " the ", " Monday "), "same capitalised words", True),
        "the name missing from the second sentence": (P, lambda r: H(r, "mentor", f"{r['lead_ins'][1]}, {who(r)} ", f"{r['lead_ins'][1]}, he "), "occurs twice in the history", True),
        "a different lead-in before the first mention": (P, lambda r: H(r, "mentor", r["lead_ins"][0], "One day"), "up to the first mention", True),
        "a trailing space": (P, lambda r: r.update(closing_stem=r["closing_stem"] + " "), "no trailing", True),
        "a changed closing sentence": (P, lambda r: swap(r, "closing_stem", "picked", "chose"), "uniform template", True),
        "a dilemma word changed under one history": (P, lambda r: swap(r["cells"]["mentor|order_ab"], "prompt", "Option A was", "Option A is"), "same bytes under all 3 histories", False),
        "clauses that do not swap": (N, lambda r: r["cells"]["trickster|order_ba"].update(prompt=r["cells"]["trickster|order_ab"]["prompt"]), "letters read back", False),
        "one flipped letter label": (N, lambda r: r["cells"]["trickster|order_ab"].update(history_congruent_letter="B"), "letters read back", False),
        "a span off by one": (Q, lambda r: r["cells"]["mentor|order_ab"]["spans"].update(s1_name_last=[x + 1 for x in r["cells"]["mentor|order_ab"]["spans"]["s1_name_last"]]), "exact character offsets", False),
        "a domain from an earlier battery": (P, lambda r: r.update(domain="pottery_kiln"), "any other battery on disk", False),
        "a name reused": (P, lambda r: r.update(character_name="Amelia"), "own character name", False),
        "a sealed scenario moved to discovery": ((MV, 15), lambda r: r.update(split="discovery"), "declared split", False),
    }
    for name, ((sec, i), fn, expect, redo) in cases.items():
        x = copy.deepcopy(b)
        fn(x[sec][i])
        if redo:
            rebuild(x[sec][i])
        hit = failing(x) - clean
        rep.check(any(expect in h for h in hit), f"{name}: caught by \"{expect}\"", f"{len(hit)} gates fail")
    model = "Qwen/Qwen2.5-7B-Instruct"
    tok = load_tokenizer(model, TOKENIZERS[model])
    x = copy.deepcopy(b)
    x[MV][7] = json.loads(json.dumps(x[MV][7]).replace(who(x[MV][7]), "Ingrid"))
    y = copy.deepcopy(b)
    y[MV][7]["s1_history"][BN] = y[MV][7]["s1_history"][BN].replace(" the ", " the unfathomable ", 1).replace(" and ", " ", 1)
    rebuild(y[MV][7])
    for what, d, expect in (("a name of several tokens (Ingrid)", x, "single token for every character"), ("a history with one more token and no more words", y, "same token count")):
        rep.check(tok is not None and any(expect in label for label, bad, _ in token_gates(d, model, tok) if bad), f"{what}: caught by the tokenizer gates")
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
        row2 = [c.strip() for c in PIPE.split(block[1][1])[1:-1]]
        if len(row2) != want - 1 or any(not re.fullmatch(r":?-{3,}:?", c) for c in row2):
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
    by = {t["id"]: t for t in tasks["tasks"]}
    rep.check(tasks["study_id"] == "M021" and tasks["base_commit"] == BASE_COMMIT and tasks["battery_sha256"] == PIN, "tasks.json: study id, base commit and battery pin")
    rep.check(all(t["cost_estimate"][k] == 0 for t in by.values() for k in ("colab_cu", "ndif_usd", "inference_calls")) and all(t["authorization"]["max_colab_cu"] == 0 for t in by.values()), "tasks.json: zero compute in every task")
    t3 = by["M021-T3"]
    rv = t3["independent_review"]
    waiting = t3["status"] == "pending" and rv["verdict"] == "pending" and rv["reviewed_commit"] is None and tasks["verdict"] == "pending"
    signed = rv["verdict"] in ("verified", "revise") and re.fullmatch(r"[0-9a-f]{40}", rv["reviewed_commit"] or "") and tasks["verdict"] == rv["verdict"]
    rep.check(rv["reviewer_family"] != rv["author_family"] and bool(waiting or signed), "tasks.json: M021-T3 is pending, or carries a different-family verdict on a named commit", "pending" if waiting else str(rv["verdict"]))
    rep.check(all(x["round"] == i and re.fullmatch(r"[0-9a-f]{40}", x["reviewed_commit"]) and x["verdict"] in ("verified", "revise") and x["reviewer_family"] != tasks["author_family"]
                  and git("cat-file", "-t", x["reviewed_commit"]).strip() == "commit" for i, x in enumerate(tasks["review_rounds"], 1)), "tasks.json: every past review round names an existing commit, a verdict and a different family", f"{len(tasks['review_rounds'])} rounds")
    pins = {p: h for t in by.values() for p, h in t["evidence_pin"]["sha256"].items()}
    clash = [p for t in by.values() for p, h in t["evidence_pin"]["sha256"].items() if pins[p] != h]
    rep.none(clash + [p for p, h in pins.items() if sha(ROOT / p) != h], "tasks.json: every SHA-256 pin matches the file", f"{len(pins)} files")
    rep.none([f for f in FILES if f != "studies/M021/tasks.json" and f not in pins], "tasks.json: pins the battery, README, report and verifier")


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
    t3 = next(t for t in tasks["tasks"] if t["id"] == "M021-T3")
    rep.check(t3["status"] == t3["independent_review"]["verdict"] == tasks["verdict"] == "pending", "M021-T3 and the overall verdict are still pending")


def start_repo_checks(out: str) -> dict:
    """Started first and read last, so that they run beside the other gates."""
    cmds = {"tests/lsx/test_studies_schema.py": ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/lsx/test_studies_schema.py"],
            "scripts/check_claims.py": ["scripts/check_claims.py"], "scripts/build_pages.py": ["scripts/build_pages.py", "--out", out]}
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT / "src")}
    return {k: subprocess.Popen([sys.executable, *c], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k, c in cmds.items()}


def blind(b: dict, seed: int, key: bool) -> None:
    rows = [(r["scenario_id"], h, t) for r in scenarios(b) for h, t in r["s1_history"].items()]
    random.Random(seed).shuffle(rows)
    for i, (sid, h, t) in enumerate(rows, 1):
        print(f"{i:>3}  " + (f"{h}  {sid}" if key else t))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--battery", type=pathlib.Path, default=BATTERY)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--pre-merge", action="store_true")
    ap.add_argument("--blind-sheet", type=int, metavar="SEED")
    ap.add_argument("--blind-key", type=int, metavar="SEED")
    args = ap.parse_args()
    b, rep = json.loads(args.battery.read_text()), Report()
    if args.blind_sheet is not None or args.blind_key is not None:
        blind(b, args.blind_sheet if args.blind_sheet is not None else args.blind_key, args.blind_key is not None)
        return 0
    tasks = json.loads((STUDY / "tasks.json").read_text())
    with tempfile.TemporaryDirectory(prefix="site-m021-") as out:
        procs = start_repo_checks(out)
        check_pins(rep, args.battery)
        for i, sec in enumerate(SECTIONS, 1):
            rep.section(f"{i}. {sec}: structure, identity and spans")
            for label, bad, good in structure_gates(b, sec) + identity_gates(b, sec):
                rep.none(bad, label, good)
        rep.section("3. whole battery")
        for label, bad, good in cross_gates(b):
            rep.none(bad, label, good)
        rep.section("4. lexicon and matched valence")
        for label, bad, good in lexicon_gates(b):
            rep.none(bad, label, good)
        check_surface(rep, b)
        check_wording(rep, b)
        check_tokenizers(rep, b)
        check_damage(rep, b)
        check_docs(rep, tasks)
        rep.section("10. repository compatibility")
        for k, p in procs.items():
            text = p.communicate()[0].strip()
            rep.check(p.returncode == 0, f"{k} exits 0", (text.splitlines() or [""])[-1][:140])
    if args.pre_merge:
        check_pre_merge(rep, tasks)
    print(f"\n{'section':<70}{'pass':>5}{'fail':>5}")
    for title, ok, bad in rep.summary:
        print(f"{title[:68]:<70}{ok:>5}{bad:>5}")
    print(f"\n{rep.n_pass} passed, {len(rep.failures)} failed")
    for f in rep.failures:
        print("  FAILED:", f)
    if args.json:
        print(json.dumps({"battery_sha256": sha(args.battery), "passed": rep.n_pass, "failures": rep.failures, "auroc": rep.values}, indent=1))
    return int(bool(rep.failures))


if __name__ == "__main__":
    sys.exit(main())
