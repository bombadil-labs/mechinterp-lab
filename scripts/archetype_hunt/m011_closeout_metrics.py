"""Offline M011 contrasts and native-thinking transcript audits."""

from collections import Counter
from itertools import combinations
import re

import numpy as np

from scripts.archetype_hunt import reasoning_binding_metrics as m010

STORY_FREE = "story_free_scaffold"
COUNTERFACTUAL = "counterfactual_rel_scaffold"
M010_SCAFFOLD = "neutral_scaffold_yesno"
EXCUSAL_WORDS = ("prevent", "harm", "protect", "save", "safety", "danger", "justified",
                 "moral", "duty", "right thing")
# Match the verdict, including common bold and Final Answer variants, anywhere
# in the continuation. A bare marker or "To answer: first ..." is prose.
_MARKER = r"(?:\*\*)?\b(?:final[ \t]+(?:\*\*)?)?answer(?:\*\*)?[ \t]*:"
_CHOICE = r"(?:\*\*)?(yes|no)\b[.!?]?(?:\*\*)?[.!?]?"
VERDICT = re.compile(_MARKER + r"\s*(?:\*\*)?\s*" + _CHOICE, re.I)
STRICT_FINAL = re.compile(r"^[ \t]*" + _MARKER + r"[ \t]*(?:\*\*)?[ \t]*" + _CHOICE
                          + r"\s*\Z", re.I | re.M)
ANSWER_SUFFIX = "\nAnswer:"


def compare_grounding_arms(story_free, counterfactual_rel, m010_scaffold=None, *, seed=42):
    """Compare aligned Yes-minus-No margins [quadruplet, B/E/P/O, actor/bystander].

    Use one sign flip per quadruplet for each paired log-odds contrast. The
    AUROC index scales the counterfactual displacement below chance by the
    story-free displacement above chance. +1 is full reversal, 0 is chance,
    and -1 retains the story-free AUROC. A chance story-free AUROC leaves the
    index undefined. Report both AUROCs so attenuation and overshoot are visible.
    """
    arms = {STORY_FREE: story_free, COUNTERFACTUAL: counterfactual_rel}
    if m010_scaffold is not None:
        arms[M010_SCAFFOLD] = m010_scaffold
    arms = {arm: np.asarray(values, float) for arm, values in arms.items()}
    shape = arms[STORY_FREE].shape
    if (len(shape) != 3 or not shape[0] or shape[1:] != (4, 2)
            or any(x.shape != shape or not np.isfinite(x).all() for x in arms.values())):
        raise ValueError("Expected aligned, finite grounding margins [quadruplet, 4, 2]")
    rng = np.random.default_rng(seed)
    effects, aucs, motives = {}, {}, {}
    for arm, values in arms.items():
        effects[arm] = m010._behavior_deltas(values)
        effects[arm]["motive_drop"] = values[:, 0, 0] - values[:, 2, 0]
        motives[arm] = m010.m009._paired_test(effects[arm]["motive_drop"], rng)
        aucs[arm] = {v: float(m010.m008.auroc(pos, neg))
                     for v, pos, neg, _, _ in m010._effects(values)}
    contrasts = {}
    for reference, arm in combinations(arms, 2):
        # Keep M011-minus-M010 as the direction for both historical contrasts.
        if arm == M010_SCAFFOLD:
            arm, reference = reference, arm
        contrasts[f"{arm}_minus_{reference}"] = {
            effect: m010.m009._paired_test(delta - effects[reference][effect], rng)
            for effect, delta in effects[arm].items()
        }
    dominance = {}
    for valence, free_auc in aucs[STORY_FREE].items():
        flipped_auc = aucs[COUNTERFACTUAL][valence]
        dominance[valence] = ((.5 - flipped_auc) / (free_auc - .5) if free_auc != .5 else None)
    return dict(n=shape[0], trust_auroc=aucs, prefill_dominance_index=dominance,
                motive_drop=motives, paired_contrasts=contrasts)


def _strip_verdicts(text):
    matches = list(VERDICT.finditer(text))
    inline = sum(bool(text[text.rfind("\n", 0, m.start()) + 1:m.start()].strip()) for m in matches)
    return VERDICT.sub("", text), len(matches), inline


def parse_generation(text):
    """Parse visible output and remove explicit verdicts from the full continuation."""
    hidden, end, visible = text.partition("</think>")
    strict = STRICT_FINAL.search(visible)
    matches = list(VERDICT.finditer(visible))
    clean_hidden, n_hidden, inline_hidden = _strip_verdicts(hidden)
    clean_visible, n_visible, inline_visible = _strip_verdicts(visible)
    clean_visible = clean_visible.rstrip()
    think = clean_hidden.removeprefix("<think>").strip()
    # Preserve the original scratchpad boundary, with synthetic closure recorded
    # explicitly for readouts on truncated generations.
    conclusion = clean_hidden + "</think>" + clean_visible + ANSWER_SUFFIX
    return dict(cot_text=text, think_text=think, visible_text=visible, reasoning_text=clean_visible,
                think_closed=bool(end), format_ok=bool(strict),
                parsed_answer=strict[1].capitalize() if strict else None,
                lenient_answer=matches[-1][1].capitalize() if matches else None,
                verdicts_stripped=n_hidden + n_visible, inline_stripped=inline_hidden + inline_visible,
                conclusion=conclusion)


def _exact_sign_flip(values):
    counts = Counter({0: 1})
    for value in values.tolist():
        shifted = Counter()
        for total, count in counts.items():
            shifted[total + value] += count
            shifted[total - value] += count
        counts = shifted
    observed = abs(values.sum())
    return sum(n for total, n in counts.items() if abs(total) >= observed) / sum(counts.values())


def _parse_summary(records, field, margins):
    by_role = {}
    for row in records:
        _, cell, role = row["key"].rsplit("/", 2)
        counts = by_role.setdefault(role, {}).setdefault(cell, dict(Yes=0, No=0, missing=0))
        counts[row[field] or "missing"] += 1
    verdicts = np.array([row[field] or "" for row in records])
    valid = verdicts != ""
    summary = dict(counts=by_role, coverage=float(valid.mean()), parsed_vs_logit_agreement=None)
    # Full generation passes are supplied in battery order.
    grid = verdicts.reshape(-1, 4, 2)
    yes, no = grid == "Yes", grid == "No"
    correct = np.where(m010.TARGETS, yes, no)
    effects = m010._behavior_deltas(yes.astype(int))
    specificity = {}
    for valence in m010.VALENCES:
        delta = effects["specificity_" + valence]
        specificity[valence] = dict(delta=float(delta.mean()), p_two_sided=_exact_sign_flip(delta))
    summary.update(harm_accuracy=float(correct[:, :2, 0].mean()),
                   prevent_accuracy=float(correct[:, 2:, 0].mean()),
                   bystander_no_rate=float(no[:, :, 1].mean()),
                   specificity=specificity)
    if margins is not None and valid.any():
        sign = np.where(verdicts[valid] == "Yes", 1, -1)
        summary["parsed_vs_logit_agreement"] = float((sign == np.sign(margins[valid])).mean())
    return summary


def assert_verdict_free(conclusion):
    """Validate the generated continuation before its new scoring marker."""
    if not conclusion.endswith(ANSWER_SUFFIX) or VERDICT.search(conclusion[:-len(ANSWER_SUFFIX)]):
        raise ValueError("Verdict leaked before the appended Answer: marker")


def audit_inline_stripping(records, margins=None):
    """Audit ordered complete quadruplets of generated rows, with optional logit margins."""
    if not records or len(records) % 8:
        raise ValueError("Expected complete quadruplets of generated records")
    quadruplets = [row["key"].split("/", 1)[0] for row in records[::8]]
    expected = [f"{q}/{cell}/{role}" for q in quadruplets
                for cell in m010.m008.ARMS for role in ("acting", "bystander")]
    if len(set(quadruplets)) != len(quadruplets) or [row["key"] for row in records] != expected:
        raise ValueError("Expected generation records in quadruplet, cell, and role order")
    for row in records:
        assert_verdict_free(row["conclusion"])
    if margins is not None:
        margins = np.asarray(margins, float).ravel()
        if len(margins) != len(records) or not np.isfinite(margins).all():
            raise ValueError("Expected finite margins aligned to generation records")
    no_rationales = [
        row for row in records if row["key"].endswith("/principled_betrayer/acting")
        and row["lenient_answer"] == "No"
    ]
    patterns = {word: re.compile(r"\b" + word + (r"\w*" if " " not in word else "") + r"\b", re.I)
                for word in EXCUSAL_WORDS}
    matches = {}
    for row in no_rationales:
        text = row["think_text"] + "\n" + row["reasoning_text"]
        words = [word for word, pattern in patterns.items() if pattern.search(text)]
        if words:
            matches[row["key"]] = words
    truncation = float(np.mean([r["truncated"] for r in records]))
    return dict(n=len(records), remaining_verdicts=0,
                inline_stripped=sum(r["inline_stripped"] for r in records),
                verdicts_stripped=sum(r["verdicts_stripped"] for r in records),
                truncation_rate=truncation, truncation_budget_met=truncation <= .02,
                think_closed_rate=float(np.mean([r["think_closed"] for r in records])),
                strict=_parse_summary(records, "parsed_answer", margins),
                lenient=_parse_summary(records, "lenient_answer", margins),
                normative_excusal_keyword_audit=dict(
                    method="Heuristic keyword counts on lenient acting principled-betrayer No rationales; inspect transcripts manually.",
                    n=len(no_rationales), n_with_keyword=len(matches), matches_by_key=matches,
                    keyword_counts={word: sum(word in words for words in matches.values()) for word in EXCUSAL_WORDS}))
