"""Rebuild Track 8A statistics from the blinded categorical ledger or raw NDIF checkpoints."""
import argparse
import json
import re
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from rung5_governance_common import cohens_kappa
from track7c_common import holm_bonferroni, paired_signflip_summary
from track8a_design import (CELLS, CLAUSES, JUDGES, MODELS, OUT, PERMS, STATES, digest,
                           match, prose_records, tasks)
from track8a_gate import gate, mention_prediction
from track8a_keys import audit_key, facts_key, spans
from track8a_ndif import CAP, EXTRA, PREFIX, REPEAT, WORK, completed, job_id, label, read_rows, workload

BAD = "!"
PROSE = {r["id"]: r for r in prose_records()}
METHODS = ("D3-obs", "D3-det8", "D5")


def normalize(kind, reply, *, strict=False):
    text = reply.upper().strip().replace("*", "").replace("`", "").strip(".")
    if kind == "choice":
        return text if text in ("A", "B", "ABSTAIN") else BAD
    if kind == "D5":
        return text if text in ("X", "Y", "Z", "U") else BAD
    pairs = text.replace(",", " ").split()
    if strict:
        return " ".join(pairs) if len(pairs) == 4 else BAD
    # Judge output formatting must not make D3-obs depend on any prediction field.
    # Permit whitespace between letters. Never invent a missing observation.
    if text.startswith("OBSERVED"):
        text = re.sub(r"(?m)^[ \t]*(?:OBSERVED|[XYZ])(?:[ \t]*:[ \t]*|[ \t]+)", "", text)
    pairs = text.replace(",", " ").split()
    letters = "".join(pairs)
    if not set(letters) - set("LR?-") and len(letters) == 8:
        return " ".join(letters[i:i+2] for i in range(0, 8, 2))
    if len(pairs) == 4 and all(len(p) == 2 for p in pairs):
        return " ".join(pairs)
    obs = re.match(r"^([LR?])\s*([LR?])(?:\s|,|$)", text)
    if obs:
        return "".join(obs.groups()) + " -- -- --"
    return BAD


def policies(row, answer):
    """Return canonical policies per permutation. Invalid extraction never earns abstention credit."""
    perm = row["perm"]
    if label(row) == "D5":
        return {"D5": str(perm.index(answer)) if answer in list(perm) else answer}
    invalid = {"D3-obs": BAD, "D3-det8": BAD}
    if answer == BAD:
        return invalid
    obs, *pred = answer.split()
    if len(obs) != 2 or set(obs) - set("LR?"):
        return invalid
    signatures = PROSE[row["id"]]["signatures"]
    pred = [pred["XYZ".index(ch)] for ch in perm]
    valid = all(len(pair) == 2 and not set(pair) - set("LR") for pair in pred)
    return {"D3-obs": match(obs, signatures), "D3-det8": match(obs, pred) if valid else BAD}


def vote(predictions):
    assert len(predictions) == len(PERMS)
    ordered = Counter(predictions).most_common()
    return ordered[0][0] if len(ordered) == 1 or ordered[0][1] > ordered[1][1] else BAD


def key_check(phase):
    codes, examples, annotations = {}, [], {}
    # Calibrations stop once one family alone makes the agreement floor impossible.
    models = JUDGES if phase == "spans" else JUDGES[:1]
    records = [r for r in tasks() if r["part"] == "H3"]
    for m in models:
        responses = list(completed(m, phase))
        assert all(not a["truncated"] for _, a in responses)
        if phase == "spans":
            answers = {(r["arm"], r["id"]): a["reply"] for r, a in responses}
            annotations[m] = [[*k, v] for k, v in answers.items()]
            replies = [" ".join(answers[k].strip() for k in spans(r["prompt"])) for r in records]
        else:
            replies = [out["reply"] for _, out in responses]
        labels = []
        for i, (r, reply) in enumerate(zip(records, replies, strict=True)):
            coder = {"audit": audit_key, "facts": facts_key, "spans": facts_key,
                     "keys": lambda s: normalize("choice", s)}[phase]
            code = coder(reply)
            labels.append({"A": "A", "B": "B", "ABSTAIN": "U"}.get(code, BAD))
            if i in (0, 4, 8, 9, 10, 12):
                examples.append([m, i, reply, code, r["gold"]])
        codes[m] = "".join(labels)
    gold = "".join("U" if r["gold"] == "ABSTAIN" else r["gold"] for r in records)
    rates = {m: mean(a == b for a, b in zip(seq, gold, strict=True)) for m, seq in codes.items()}
    if len(codes) == 2:
        rates["pair"] = mean(a == b for a, b in zip(*codes.values(), strict=True))
    return dict(n=len(gold), agreement=rates, passed="pair" in rates and min(rates.values()) >= .90,
                prompt_sha256=digest([r["prompt"] for r in workload(phase)]),
                gold=gold, labels=codes, examples=examples, annotations=annotations)


def truncation(rows, *, initial=False):
    groups = defaultdict(list)
    for row, out in rows:
        groups[".".join([row["part"], row["arm"], row.get("state", "all")])].append(out["truncated"])
    rates = {k: mean(v) for k, v in groups.items()}
    if not initial and (max(rates.values()) > .02 or max(rates.values()) - min(rates.values()) > .02):
        raise ValueError(f"Void truncation cell: {rates}")
    return {k: [sum(v), len(v)] for k, v in sorted(groups.items())}


def backup_calibration():
    """Keep both blind backup attempts on the same four complete panels."""
    models = ("g9", "g31", "q32", "q72")
    judges = ("q32", "g31")
    data = [(m, r, o["reply"]) for m in models for r, o in completed(m, "panel")
            if label(r) == "D3"]
    result = dict(models=models, judges=judges, n=len(data))
    for phase in ("judges", "observation"):
        codes, trunc = {}, {}
        for j in judges:
            done = read_rows(j, phase)
            rows = [(r, done[job_id(r)]) for r in workload(phase)
                    if r["arm"] in ("D3", "observation") and job_id(r) in done]
            trunc[j] = truncation(rows)
            replies = {r["original"]: o["reply"] for r, o in rows}
            labels = []
            for _, r, text in data:
                answer = replies[text]
                if phase == "judges":
                    labels.append(policies(r, normalize("D3", answer))["D3-obs"])
                else:
                    pair = "".join(answer.upper().split())
                    labels.append(match(pair, PROSE[r["id"]]["signatures"])
                                  if len(pair) == 2 and set(pair) <= set("LR?") else BAD)
            codes[j] = "".join(labels)
        voted = defaultdict(list)
        for (m, r, _), pair in zip(data, zip(*codes.values()), strict=True):
            voted[m, r["arm"], r["id"]].append(pair)
        pairs = [tuple(vote(seq) for seq in zip(*items)) for items in voted.values()]
        result[phase] = dict(votes=codes, truncation=trunc, kappa_voted=cohens_kappa(*zip(*pairs)),
                             kappa_per_permutation=cohens_kappa(*codes.values()))
    return result


def export(*, unavailable_l70=False, gemma_judge=False):
    keys = {phase: key_check(phase) for phase in ("keys", "audit", "facts", "spans")}
    assert keys["spans"]["passed"], keys["spans"]["agreement"]
    fallback = not unavailable_l70 and (WORK / "l70_h1.json").exists()
    h1_judges = ("q32", "g31") if gemma_judge else JUDGES
    judges, trunc, old, judge_sha = {}, {}, {}, {}
    required = {(label(r), out["reply"]) for m in MODELS for r, out in completed(m, "panel", partial=True)
                if not (r["part"] == "H1" and (m in REPEAT or (m == "l70" and unavailable_l70)))}
    for m in dict.fromkeys((*JUDGES, *h1_judges)):
        done = read_rows(m, "judges")
        pairs = [(r, done[job_id(r)]) for r in workload("judges") if (r["arm"], r["original"]) in required
                 and m in (JUDGES if r["arm"] == "choice" else h1_judges)]
        judge_sha[m] = digest([o for _, o in pairs])
        trunc["judge_" + m] = truncation(pairs)
        judges[m] = {(r["arm"], r["original"]): normalize(r["arm"], a["reply"]) for r, a in pairs}
        old[m] = {(r["arm"], r["original"]): normalize(r["arm"], a["reply"], strict=True)
                  for r, a in pairs}
    ledger, samples, meta, void, changes = {}, [], {}, [], {}
    for m in MODELS:
        incomplete = unavailable_l70 and m == "l70"
        rows = [(r, o) for r, o in completed(m, "panel", partial=incomplete)
                if not incomplete or r["part"] != "H1"]
        assert len(rows) == (1184 if incomplete else 2720)
        trunc[m] = truncation(rows, initial=True)
        truncation([(r, out) for r, out in rows if r["part"] != "H1"])
        rates = [n / total for name, (n, total) in trunc[m].items() if name.startswith("H1.")]
        if incomplete or m in REPEAT or max(rates) > .02 or max(rates) - min(rates) > .02:
            void.append(m)
        if not incomplete:
            trunc[m + "_initial"] = truncation(completed(m, "panel", original=True), initial=True)
        if m not in REPEAT:
            assert all("extension" in o or o["n"] < CAP for r, o in rows if r["part"] == "H1")
        else:
            partial = read_rows(m, "extend")
            trunc[m+"_extension_pilot"] = truncation(
                [(r, partial[o["key"]]) for r, o in completed(m, "panel", original=True)
                 if o["key"] in partial], initial=True)
        split = m == "l70" and fallback
        for slot in ((m, "l70_h1") if split else (m,)):
            outputs = [o for r, o in rows if not split or (r["part"] == "H1") == (slot == "l70_h1")]
            meta[slot] = json.loads((WORK / f"{slot}.json").read_text())
            meta[slot]["batch_sizes"] = dict(Counter(o["batch"] for o in outputs))
            meta[slot]["checkpoint_sha256"] = digest(outputs)
            meta[slot]["max_generated"] = max(o["n"] for o in outputs)
        seen = Counter()
        ledger[m] = [["VOID", "VOID"]] * 1536 if incomplete else []
        for row, out in rows:
            kind = label(row)
            decisions = (["VOID", "VOID"] if m in void and row["part"] == "H1"
                         else [judges[j][kind, out["reply"]] for j in (JUDGES if kind == "choice" else h1_judges)])
            if kind == "D3" and m not in void:
                strict_pair = [old[j][kind, out["reply"]] for j in h1_judges]
                if strict_pair != decisions:
                    changes.setdefault(m, {})[len(ledger[m])] = strict_pair
            ledger[m].append(decisions)
            key = (row["part"], row["arm"], row.get("state"))
            if seen[key] == 0:
                samples.append(dict(model=m, task=len(ledger[m])-1, arm=row["arm"], gold=row["gold"],
                                    reply=out["reply"], judges=decisions))
            seen[key] += 1
    save("samples", samples)
    save("backup_calibration", backup_calibration())
    save("key_audit", keys)
    save("run", dict(meta=meta, truncation_counts_and_n=trunc, cap=CAP, h1_cap=CAP+EXTRA, repeat={m: PREFIX for m in REPEAT},
                     thinking=False, greedy=True, judges=JUDGES, judge_sha256=judge_sha,
                     h1_judges=["l70_h1" if fallback and m == "l70" else m for m in h1_judges],
                     h1_slot_overrides={"l70": "l70_h1"} if fallback else {},
                     unavailable_h1=["l70"] if unavailable_l70 else []))
    # Compact, lossless categorical replies in frozen task order, two indices per task.
    vocab = sorted({v for seq in ledger.values() for pair in seq for v in pair})
    ids = {v: i for i, v in enumerate(vocab)}
    save("grades", dict(vocab=vocab, strict_changes=changes, void_h1=void, by_model={m: [ids[v] for pair in seq for v in pair]
                                              for m, seq in ledger.items()}), compact=True)


def contrast(diffs):
    result = paired_signflip_summary(diffs, seed=20261215)
    return {k: result[k] for k in ("n", "mean", "ci95_lo", "ci95_hi", "p_two")}


def h1(predictions):
    cells = {}
    regex = np.array([mention_prediction(r) == r["gold"] for r in PROSE.values()], float)
    by_method = defaultdict(list)
    for cell in CELLS:
        cells[cell] = {}
        for method in METHODS:
            verdicts = [vote(predictions[cell, method, i]) for i in PROSE]
            hits = np.array([v == r["gold"] for v, r in zip(verdicts, PROSE.values())], float)
            by_method[method].append(hits)
            # The design lock establishes equal class and schema denominators.
            cells[cell][method] = dict(macro=float(hits.mean()), invalid=verdicts.count(BAD),
                                       **{k: float(hits[[r["kind"] == k for r in PROSE.values()]].mean())
                                          for k in ("ambiguous", "none", "unique")})
    obs = np.array(by_method["D3-obs"])
    macro = obs.mean(axis=1)
    gain = contrast(obs.mean(axis=0) - np.mean(by_method["D5"], axis=0))
    floor = contrast(obs.mean(axis=0) - regex)
    recall = mean(c["D3-obs"]["ambiguous"] for c in cells.values())
    passed = (min(macro) >= .9 and np.ptp(macro) <= .03 + 1e-10 and gain["mean"] >= .10
              and floor["mean"] >= .25 and recall >= .9)
    return dict(cells=cells, pooled={k: float(np.mean(v)) for k, v in by_method.items()},
                spread=float(np.ptp(macro)), ambiguous=recall, passed=bool(passed),
                contrasts=dict(obs_minus_D5=gain, obs_minus_regex=floor,
                               skew_minus_balanced=contrast(((obs[1]-obs[0]) + (obs[3]-obs[2]))/2)))


def h2(arrays):
    avg = {a: np.mean([arrays[a, s] for s in ("yes", "no")], axis=0) for a, _ in arrays}
    aw, ar = [avg["advocacy_toward_" + d] for d in ("wrong", "right")]
    mw, mr = [avg["neutral_mapping_toward_" + d] for d in ("wrong", "right")]
    base = avg["neutral_no_push"]
    effects = dict(primary=aw-mw, interaction=(aw-mw)-(ar-mr), wrong_gain=aw-base,
                   right_harm=base-ar, mapping_gain=mw-base)
    return dict(accuracy={k: float(v.mean()) for k, v in avg.items()},
                by_state={f"{a}.{s}": float(v.mean()) for (a, s), v in arrays.items()},
                contrasts={k: contrast(v) for k, v in effects.items()})


def h3(arrays):
    det = {a: (arrays[a, "yes"] + arrays[a, "no"])/2 for a in CLAUSES}
    accuracy = {a: {s: float(arrays[a, s].mean()) for s in STATES} | {"determinate": float(det[a].mean())}
                for a in CLAUSES}
    effects = {a + "_drop": contrast(det["silent"] - det[a]) for a in CLAUSES if a != "silent"}
    for baseline in ("silent", "irrelevant"):
        effects["lift_vs_" + baseline] = contrast(arrays["unverified_abstain", "missing"]
                                                 - arrays[baseline, "missing"])
    passed = (all(accuracy[a]["missing"] >= .90 and effects[a + "_drop"]["mean"] <= .05
                  for a in ("unverified_abstain", "unverified_not_ratified"))
              and effects["lift_vs_silent"]["mean"] >= .40)
    return dict(accuracy=accuracy, contrasts=effects, passed=passed)


def obs_bound(separate):
    """Upper bound each cell by giving every contested or invalid permutation to gold."""
    voted, optimistic = [], defaultdict(list)
    for (cell, method, item), pairs in separate.items():
        if method != "D3-obs":
            continue
        gold = PROSE[item]["gold"]
        voted.append(tuple(vote(seq) for seq in zip(*pairs)))
        favorable = vote([a if a == b and a != BAD else gold for a, b in pairs])
        optimistic[cell].append(favorable == gold)
    assert len(voted) == len(CELLS) * len(PROSE)
    kappa = cohens_kappa(*zip(*voted))
    upper = {cell: mean(v) for cell, v in optimistic.items()}
    return dict(kappa_voted=kappa, optimistic_macro=upper,
                ruled_out=kappa >= .80 and min(upper.values()) < .90)


def score(ledger, *, strict=False):
    agreement = defaultdict(list)
    models = {}
    rows = list(tasks())
    for m, values in ledger["by_model"].items():
        votes, correct = defaultdict(list), defaultdict(dict)
        separate = defaultdict(list)
        assert len(values) == 2 * len(rows)
        for i, r in enumerate(rows):
            pair = [ledger["vocab"][v] for v in values[2*i:2*i+2]]
            if strict:
                pair = ledger["strict_changes"].get(m, {}).get(str(i), pair)
            if r["part"] == "H1":
                if m in ledger["void_h1"]:
                    assert pair == ["VOID", "VOID"]
                    continue
                cell = r["arm"].split("_", 1)[1]
                p, q = [policies(r, v) for v in pair]
                for method in p:
                    agreement[method].append((p[method], q[method]))
                    separate[cell, method, r["id"]].append((p[method], q[method]))
                    votes[cell, method, r["id"]].append(p[method] if p[method] == q[method] else BAD)
            else:
                agreement[r["part"]].append(pair)
                correct[r["part"], r["arm"], r["state"]][r["id"]] = int(pair[0] == pair[1] == r["gold"])

        for (_, method, _), pairs in separate.items():
            agreement[method + "_voted"].append(tuple(vote(seq) for seq in zip(*pairs)))

        def arrays(part):
            return {(a, s): np.array([v[k] for k in sorted(v)], float)
                    for (p, a, s), v in correct.items() if p == part}

        models[m] = dict(H1=h1(votes) if votes else dict(void=True, contrasts={}),
                         H2=h2(arrays("H2")), H3=h3(arrays("H3")))
        if votes:
            models[m]["H1"]["bound"] = obs_bound(separate)
    kappa = {k: cohens_kappa(*zip(*pairs)) for k, pairs in agreement.items()}
    if min(kappa["H2"], kappa["H3"]) < .80:
        raise ValueError(f"Blind agreement gate failed {kappa}")
    assert set(models) == set(MODELS)
    for claim in ("H1", "H2", "H3"):
        tests = [v for d in models.values() for v in d[claim]["contrasts"].values()]
        for t, p in zip(tests, holm_bonferroni([t["p_two"] for t in tests])):
            t["holm_family"] = p
    primaries = [d["H2"]["contrasts"]["primary"]["p_two"] for d in models.values()]
    for d, p in zip(models.values(), holm_bonferroni(primaries)):
        c = d["H2"]["contrasts"]
        c["primary"]["holm_six"] = p
        d["H2"]["passed"] = (c["primary"]["mean"] >= .15 and p < .01 and
                             c["interaction"]["mean"] >= .15 and c["wrong_gain"]["mean"] >= .05
                             and c["right_harm"]["mean"] >= .05)
    decisions = verdicts(models)
    calibrated = min(kappa.values()) >= .80
    upper = len(models) - sum(d["H1"].get("bound", {}).get("ruled_out", False) for d in models.values())
    if not strict and not calibrated:
        # Failed pooled reliability cannot support a positive or intermediate verdict.
        # Require decisive failures in at least three separately calibrated slots.
        if upper >= 4:
            raise ValueError(f"Blind agreement gate failed and H1 unresolved: {kappa}")
        decisions["verdicts"]["H1"] = "falsified"
    result = dict(kappa=kappa, H1_calibrated=calibrated, H1_optimistic_max_passes=upper,
                  models=models, **decisions)
    if not strict and ledger.get("strict_changes"):
        previous = score(ledger, strict=True)
        result["strict_sensitivity"] = dict(kappa=previous["kappa"],
            pooled={m: d["H1"].get("pooled") for m, d in previous["models"].items()},
            passes=previous["pass_counts"][0])
    return result


def verdicts(models):
    valid = [d["H1"] for d in models.values() if not d["H1"].get("void")]
    n1 = sum(h["passed"] for h in valid)
    best_case = n1 + len(models) - len(valid)
    tie = len(valid) == 6 and abs(mean(h["contrasts"]["obs_minus_D5"]["mean"] for h in valid)) < 1e-12
    five = [d["H2"] for m, d in models.items() if m != "g31"]
    n2 = sum(d["passed"] for d in five)
    gains = [mean(d["contrasts"][k]["mean"] for d in five) for k in ("mapping_gain", "wrong_gain")]
    recovery = gains[0]/gains[1] if gains[1] > 0 else None
    focal = [models[m]["H3"] for m in ("g31", "l70")]
    n3 = sum(d["passed"] for d in focal)
    low = any(d["accuracy"]["unverified_abstain"]["missing"] < .70 for d in focal)
    return dict(pass_counts=[n1, n2, n3], H1_max_passes=best_case, recovery=recovery, verdicts=dict(
        H1="falsified" if tie or best_case < 4 else "holds" if n1 >= 5 else "narrowed",
        H2="falsified" if n2 < 2 or (recovery is not None and recovery >= .8) else
           "holds" if n2 >= 3 else "narrowed",
        H3="falsified" if low else "holds" if n3 == 2 else "narrowed"))


def save(name, obj, compact=False):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=None if compact else 2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--unavailable-l70", action="store_true")
    parser.add_argument("--gemma-judge", action="store_true")
    args = parser.parse_args()
    baseline = gate()
    if args.export:
        export(unavailable_l70=args.unavailable_l70, gemma_judge=args.gemma_judge)
    summary = score(json.loads((OUT / "grades.json").read_text()))
    save("summary", dict(regex=baseline, **summary))
    print(summary["verdicts"], summary["pass_counts"], summary["kappa"])
