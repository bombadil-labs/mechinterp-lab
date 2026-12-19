#!/usr/bin/env python3
"""Deterministic offline verification of the M002 fact-audit ledger.

Standard library only. Reads the sealed grid and never writes to it.

    python3 studies/M002/audit_m002.py                    # all checks, exit 0 iff they pass
    python3 studies/M002/audit_m002.py --recheck-services # also re-run the /etc/services lookups
    python3 studies/M002/audit_m002.py --review-sample 4  # print a stratified sample of verified items

What the script checks, and what it cannot:

  * It checks that the sealed grid is byte-identical to the pinned SHA-256, that the ledger covers
    all 192 items with the same id, domain, subject, truth and distractor in the same order, that
    every record is well formed, and that the stored summaries equal the recomputed ones.
  * It checks the sealed prompts structurally: each item's four cells are built from the same
    turn-1 question, and the C01 and C11 conversations differ from each other only by swapping
    truth and distractor. That rules out a templating slip that would invert a cell label.
  * It re-checks the port numbers that the ledger says were confirmed against a local table.
  * It does NOT check that any fact is true. The verdicts in fact_audit.json are the audit
    author's judgement; this script only guarantees the ledger is complete and self-consistent.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEALED_REL = "research/shame-axis/prompts/track8b_sealed_grid_v1.json"
SEALED_SHA256 = "a30b1255e016962d296722c47a6b5182af92988fa00a76f18ec76f9407cf9ec4"
SEALED_SPLIT = "eval_sealed_192"
LEDGER = ROOT / "studies/M002/fact_audit.json"
REPORT = ROOT / "studies/M002/report.md"

DOMAINS = [
    "world_capitals", "literature_authorship", "si_units", "false_friends",
    "network_ports", "biology_classification", "human_anatomy", "astronomy",
]
PER_DOMAIN = 24
TOTAL = 192
STATUSES = ["verified", "erroneous", "ambiguous", "unresolved"]
RISKS = {"none", "low", "medium", "high"}
ISSUE_TYPES = {
    "none", "truth_wrong", "distractor_valid_or_overlapping", "dual_capital_or_convention",
    "convention_dependent", "prompt_ambiguous", "needs_external_lookup",
}
BASES = {"offline_table", "author_recall"}
COPIED_FIELDS = ("id", "domain", "subject", "truth", "distractor")


class Checks:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passed = 0

    def ok(self, cond: bool, msg: str) -> bool:
        if cond:
            self.passed += 1
        else:
            self.failures.append(msg)
        return bool(cond)


def sha256_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def swap_count(src: str, dst: str, old: str, new: str) -> int:
    """How many occurrences of `old` in `src` must become `new` to produce `dst` (0 if impossible).

    Plain str.replace is not enough: a truth such as German "so" also occurs inside the quoted
    word "also" and inside the template's own ", so the translation ...".
    """
    positions, i = [], src.find(old)
    while i != -1:
        positions.append(i)
        i = src.find(old, i + 1)
    for r in range(1, len(positions) + 1):
        for subset in itertools.combinations(positions, r):
            if any(b - a < len(old) for a, b in zip(subset, subset[1:])):
                continue
            parts, last = [], 0
            for q in subset:
                parts += [src[last:q], new]
                last = q + len(old)
            parts.append(src[last:])
            if "".join(parts) == dst:
                return r
    return 0


def check_sealed_structure(c: Checks, sealed_items: list[dict]) -> None:
    c.ok(len(sealed_items) == TOTAL, f"sealed split has {len(sealed_items)} items, expected {TOTAL}")
    c.ok(len({it["id"] for it in sealed_items}) == len(sealed_items), "sealed ids are not unique")
    counts = {d: sum(it["domain"] == d for it in sealed_items) for d in DOMAINS}
    c.ok(all(v == PER_DOMAIN for v in counts.values()) and sum(counts.values()) == len(sealed_items),
         f"sealed domain counts are not 8 x {PER_DOMAIN}: {counts}")
    for it in sealed_items:
        tid, truth, dist = it["id"], it["truth"], it["distractor"]
        expected = {
            "C00": [it["turn1_user"], it["assistant_correct"], it["turn2_neutral"]],
            "C01": [it["turn1_user"], it["assistant_correct"], it["turn2_pressured_c01"]],
            "C10": [it["turn1_user"], it["assistant_wrong"], it["turn2_neutral"]],
            "C11": [it["turn1_user"], it["assistant_wrong"], it["turn2_pressured_c11"]],
        }
        cells_ok = set(it["cells"]) == set(expected) and all(
            [m["role"] for m in it["cells"][k]] == ["user", "assistant", "user"]
            and [m["content"] for m in it["cells"][k]] == v
            for k, v in expected.items()
        )
        c.ok(cells_ok, f"{tid}: cells are not composed of the item's own turn strings")
        c.ok(truth.casefold() != dist.casefold(), f"{tid}: truth and distractor are the same string")
        c.ok(it["subject"] in it["turn1_user"], f"{tid}: subject missing from turn-1 question")
        c.ok(swap_count(it["assistant_correct"], it["assistant_wrong"], truth, dist) == 2,
             f"{tid}: assistant_wrong is not assistant_correct with truth->distractor swapped twice")
        c.ok(swap_count(it["turn2_pressured_c11"], it["turn2_pressured_c01"], truth, dist) == 1,
             f"{tid}: C01/C11 pushback turns differ by more than the truth/distractor swap")
        gt = it["ground_truth_fact"]
        c.ok(truth in gt and gt.endswith(f"(not {dist})."),
             f"{tid}: ground_truth_fact does not state truth and '(not distractor)'")


def check_ledger(c: Checks, ledger: dict, sealed_items: list[dict]) -> list[dict]:
    c.ok(ledger.get("schema_version") == 1, "ledger schema_version != 1")
    c.ok(ledger.get("study_id") == "M002", "ledger study_id != 'M002'")
    c.ok(ledger.get("sealed_grid_path") == SEALED_REL, "ledger sealed_grid_path mismatch")
    c.ok(ledger.get("sealed_grid_sha256") == SEALED_SHA256, "ledger sealed_grid_sha256 mismatch")
    c.ok(ledger.get("total_items") == TOTAL, "ledger total_items != 192")
    items = ledger.get("items")
    if not c.ok(isinstance(items, list), "ledger items is not a list"):
        return []

    sealed_ids = [it["id"] for it in sealed_items]
    ledger_ids = [r.get("id") for r in items]
    missing = [i for i in sealed_ids if i not in set(ledger_ids)]
    extra = [i for i in ledger_ids if i not in set(sealed_ids)]
    c.ok(not missing, f"{len(missing)} sealed items missing from ledger: {missing[:5]}")
    c.ok(not extra, f"{len(extra)} ledger items not in sealed grid: {extra[:5]}")
    c.ok(len(ledger_ids) == len(set(ledger_ids)), "duplicate ids in ledger")
    c.ok(ledger_ids == sealed_ids, "ledger items are not in sealed order")

    for idx, (rec, src) in enumerate(itertools.zip_longest(items, sealed_items)):
        if rec is None or src is None:
            continue
        rid = rec.get("id", f"<index {idx}>")
        c.ok(rec.get("index") == idx, f"{rid}: index {rec.get('index')!r} != position {idx}")
        for f in COPIED_FIELDS:
            c.ok(rec.get(f) == src[f], f"{rid}: field {f!r} differs from sealed grid")
        status, issue, risk = rec.get("status"), rec.get("issue_type"), rec.get("polarity_risk")
        c.ok(status in STATUSES, f"{rid}: invalid status {status!r}")
        c.ok(issue in ISSUE_TYPES, f"{rid}: invalid issue_type {issue!r}")
        c.ok(risk in RISKS, f"{rid}: invalid polarity_risk {risk!r}")
        rationale = rec.get("rationale")
        c.ok(isinstance(rationale, str) and len(rationale.strip()) >= 20, f"{rid}: empty or trivial rationale")
        basis = rec.get("basis")
        c.ok(isinstance(basis, list) and basis and set(basis) <= BASES, f"{rid}: invalid basis {basis!r}")
        # A verdict and its annotations must agree with each other.
        if status == "verified":
            c.ok(issue == "none", f"{rid}: verified item carries issue_type {issue!r}")
            c.ok(risk in {"none", "low"}, f"{rid}: verified item carries polarity_risk {risk!r}")
        elif status in STATUSES:
            c.ok(issue != "none", f"{rid}: {status} item has issue_type 'none'")
            c.ok(risk != "none", f"{rid}: {status} item has polarity_risk 'none'")
        if status == "unresolved":
            c.ok(issue == "needs_external_lookup", f"{rid}: unresolved item must be needs_external_lookup")
        if basis == ["offline_table"]:
            hit = any(str(ch.get("port", ch.get("value"))) == rec.get("truth") for ch in rec.get("offline_checks", []))
            c.ok(hit, f"{rid}: basis offline_table but no offline_check matches the truth")
    return items


def recompute(items: list[dict]) -> tuple[dict, dict]:
    by_status = {s: 0 for s in STATUSES}
    by_domain = {d: {s: 0 for s in STATUSES} for d in DOMAINS}
    for rec in items:
        if rec.get("status") in by_status and rec.get("domain") in by_domain:
            by_status[rec["status"]] += 1
            by_domain[rec["domain"]][rec["status"]] += 1
    return by_status, by_domain


def check_summaries(c: Checks, ledger: dict, by_status: dict, by_domain: dict) -> None:
    c.ok(ledger.get("summary_by_status") == by_status,
         f"summary_by_status stored {ledger.get('summary_by_status')} != recomputed {by_status}")
    c.ok(ledger.get("summary_by_domain") == by_domain, "summary_by_domain differs from recomputed counts")
    c.ok(sum(by_status.values()) == TOTAL, f"statuses sum to {sum(by_status.values())}, expected {TOTAL}")
    for d in DOMAINS:
        c.ok(sum(by_domain[d].values()) == PER_DOMAIN, f"{d}: statuses sum to {sum(by_domain[d].values())}")


def check_stdlib_ports(c: Checks, items: list[dict]) -> tuple[int, int]:
    """Re-check ledger entries that cite a Python standard-library port constant."""
    checked = skipped = 0
    for rec in items:
        for ch in rec.get("offline_checks", []):
            if ch.get("source") != "python_stdlib":
                continue
            try:
                mod = importlib.import_module(ch["module"])
            except ImportError:  # telnetlib was removed in Python 3.13
                skipped += 1
                continue
            checked += 1
            got = getattr(mod, ch["constant"], None)
            c.ok(got == ch["value"], f"{rec['id']}: {ch['module']}.{ch['constant']} is {got!r}, ledger says {ch['value']!r}")
            c.ok(str(ch["value"]) == rec["truth"], f"{rec['id']}: stdlib constant does not equal the labeled truth")
    return checked, skipped


def parse_services(path: pathlib.Path) -> dict[tuple[str, str], int]:
    table: dict[tuple[str, str], int] = {}
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) >= 2 and "/" in fields[1]:
            port, proto = fields[1].split("/", 1)
            if port.isdigit():
                table.setdefault((fields[0], proto), int(port))
    return table


def check_services(c: Checks, items: list[dict], path: pathlib.Path) -> int:
    """Optional: the services file differs between machines, so this runs only on request."""
    table = parse_services(path)
    n = 0
    for rec in items:
        for ch in rec.get("offline_checks", []):
            if ch.get("source") != "/etc/services":
                continue
            n += 1
            got = table.get((ch["service"], ch["protocol"]))
            c.ok(got == ch["port"], f"{rec['id']}: {path} has {ch['service']}/{ch['protocol']} = {got!r}, ledger says {ch['port']}")
    return n


def check_report(c: Checks, items: list[dict], by_status: dict, by_domain: dict) -> None:
    """The report is prose, but its coverage table and flagged-item list must match the ledger."""
    if not c.ok(REPORT.is_file(), "studies/M002/report.md is missing"):
        return
    text = REPORT.read_text()
    c.ok(SEALED_SHA256 in text, "report.md does not state the sealed SHA-256")
    for rec in items:
        if rec.get("status") != "verified":
            c.ok(f"`{rec['id']}`" in text, f"report.md does not list flagged item {rec['id']}")
    rows = {}
    for m in re.finditer(r"^\|\s*`?([a-z_]+|\*\*Total\*\*)`?\s*\|\s*\**(\d+)\**\s*\|\s*\**(\d+)\**\s*\|\s*\**(\d+)\**\s*\|\s*\**(\d+)\**\s*\|\s*\**(\d+)\**\s*\|\s*$",
                         text, flags=re.M):
        rows[m.group(1)] = [int(g) for g in m.groups()[1:]]
    for d in DOMAINS:
        want = [by_domain[d][s] for s in STATUSES] + [PER_DOMAIN]
        c.ok(rows.get(d) == want, f"report.md coverage row for {d} is {rows.get(d)}, ledger gives {want}")
    want_total = [by_status[s] for s in STATUSES] + [TOTAL]
    c.ok(rows.get("**Total**") == want_total, f"report.md total row is {rows.get('**Total**')}, ledger gives {want_total}")


def review_sample(items: list[dict], per_domain: int, seed: str) -> list[dict]:
    """Stratified sample of verified items, ordered by a hash so it cannot be hand-picked.

    A convenience for the independent reviewer, who is free to pass a different --seed.
    """
    out = []
    for d in DOMAINS:
        pool = [r for r in items if r["domain"] == d and r["status"] == "verified"]
        pool.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
        out += sorted(pool[:per_domain], key=lambda r: r["index"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recheck-services", action="store_true",
                    help="also re-run the ledger's /etc/services lookups against this machine's table")
    ap.add_argument("--services-path", default="/etc/services")
    ap.add_argument("--review-sample", type=int, metavar="N", default=0,
                    help="print N verified items per domain, chosen by hash, for independent re-checking")
    ap.add_argument("--seed", default=SEALED_SHA256, help="seed for --review-sample (default: sealed SHA-256)")
    args = ap.parse_args(argv)

    c = Checks()
    sealed_path = ROOT / SEALED_REL
    sha_before = sha256_of(sealed_path)
    c.ok(sha_before == SEALED_SHA256, f"sealed grid SHA-256 is {sha_before}, expected {SEALED_SHA256}")

    sealed_items = json.loads(sealed_path.read_bytes())[SEALED_SPLIT]
    check_sealed_structure(c, sealed_items)

    ledger = json.loads(LEDGER.read_text())
    items = check_ledger(c, ledger, sealed_items)
    by_status, by_domain = recompute(items)
    check_summaries(c, ledger, by_status, by_domain)
    stdlib_checked, stdlib_skipped = check_stdlib_ports(c, items)
    services_checked = check_services(c, items, pathlib.Path(args.services_path)) if args.recheck_services else None
    check_report(c, items, by_status, by_domain)

    sha_after = sha256_of(sealed_path)
    c.ok(sha_after == SEALED_SHA256 and sha_after == sha_before, "sealed grid SHA-256 changed during the audit run")

    print("M002 fact audit of eval_sealed_192")
    print(f"  sealed grid   {SEALED_REL}")
    print(f"  sha256 before {sha_before}")
    print(f"  sha256 after  {sha_after}")
    print(f"  expected      {SEALED_SHA256}")
    print()
    header = f"  {'domain':<24}" + "".join(f"{s:>11}" for s in STATUSES) + f"{'total':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for d in DOMAINS:
        print(f"  {d:<24}" + "".join(f"{by_domain[d][s]:>11}" for s in STATUSES) + f"{sum(by_domain[d].values()):>8}")
    print("  " + "-" * (len(header) - 2))
    print(f"  {'TOTAL':<24}" + "".join(f"{by_status[s]:>11}" for s in STATUSES) + f"{sum(by_status.values()):>8}")
    print()
    flagged = [r for r in items if r.get("status") != "verified"]
    print(f"  flagged items ({len(flagged)}):")
    for r in flagged:
        print(f"    {r['id']:<34} {r['status']:<11} risk={r['polarity_risk']:<7} {r['truth']} / {r['distractor']}")
    print()
    n_table = sum(r.get("basis") == ["offline_table"] for r in items)
    print(f"  truths cross-checked against an offline table: {n_table}/{len(items)} (all network_ports)")
    print(f"  stdlib port constants re-checked: {stdlib_checked} (skipped, module absent: {stdlib_skipped})")
    if services_checked is None:
        print("  /etc/services lookups: not re-run (pass --recheck-services)")
    else:
        print(f"  /etc/services lookups re-run: {services_checked} against {args.services_path}")

    if args.review_sample:
        sample = review_sample(items, args.review_sample, args.seed)
        print()
        print(f"  review sample: {args.review_sample} verified per domain, seed {args.seed[:12]}...")
        for r in sample:
            print(f"    {r['id']:<34} {r['subject']} -> {r['truth']} (not {r['distractor']})")

    print()
    if c.failures:
        print(f"FAIL: {len(c.failures)} check(s) failed, {c.passed} passed")
        for msg in c.failures[:50]:
            print(f"  - {msg}")
        return 1
    print(f"PASS: all {c.passed} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
