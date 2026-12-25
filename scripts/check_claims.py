"""Validate every research line's `claims.yaml` against docs/specs/claims_v1.md.

Run in CI and before the pages build. The point is that a claim cannot be marked answered without
pointing at the answer, and a retraction cannot be a dead end — the two ways a claims table rots
into decoration. Exits non-zero on any failure, so a broken table fails the build rather than
rendering with holes in it.

Usage:  python scripts/check_claims.py            # every line
        python scripts/check_claims.py shame-axis # one line
"""
from __future__ import annotations

import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"

# status -> terminal?  (docs/specs/claims_v1.md)
STATUS = {"open": False, "running": False, "holds": True, "narrowed": True,
          "falsified": True, "withdrawn": True, "retired": True}
REQUIRED = ("id", "claim", "status")
ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
NON_LINE_DIRS = {"drafts"}


def resolve_where(line_dir: pathlib.Path, where: str) -> str | None:
    """Resolve a claim's `where` to a path relative to the REPOSITORY ROOT, or None.

    A `where` may be written relative to the line (`notes/foo.md`) or to the repo root
    (`docs/INSTRUMENTS.md`, which is shared across lines). Both are legitimate, so both are
    accepted — but the resolution must happen in ONE place. It did not: the validator tried both
    bases while the page builder assumed the line, and every claim citing the shared instruments
    ledger rendered a link that 404'd. This is that one place; the builder imports it.
    """
    if not where:
        return None
    bare = where.split("#")[0].strip()
    if not bare:
        return None
    for base, prefix in ((line_dir, f"research/{line_dir.name}/"), (ROOT, "")):
        if (base / bare).exists():
            return prefix + where
    return None


def parse_claim_ref(default_line: str, ref: object) -> tuple[str, str] | None:
    """Parse a claim reference: `<id>` (same line) or `<line>/<id>` (cross-line)."""
    if not isinstance(ref, str):
        return None
    raw = ref.strip()
    if not raw:
        return None
    if "/" in raw:
        parts = raw.split("/")
        if len(parts) != 2:
            return None
        line, cid = parts
        if not ID_RE.match(line) or not ID_RE.match(cid):
            return None
        return (line, cid)
    if not ID_RE.match(raw):
        return None
    return (default_line, raw)


def format_claim_ref(default_line: str, target: tuple[str, str]) -> str:
    line, cid = target
    return cid if line == default_line else f"{line}/{cid}"


def extract_superseded_by(
    default_line: str, val: object, tag: str
) -> tuple[list[tuple[str, str]], str, list[str]]:
    """Validate `superseded_by` (null, prose string, or `{claims: [...], note: "..."}`)."""
    if val is None:
        return ([], "", [])
    if isinstance(val, str):
        note = val.strip()
        if not note:
            return ([], "", [f"{tag}: `superseded_by` string must not be blank (use null if unset)"])
        return ([], note, [])
    if isinstance(val, dict):
        errs: list[str] = []
        unknown = sorted(set(val.keys()) - {"claims", "note"})
        if unknown:
            errs.append(f"{tag}: `superseded_by` has unknown key(s): {unknown}")
        raw_claims = val.get("claims")
        note_val = val.get("note")
        note = note_val.strip() if isinstance(note_val, str) else ""
        if not note:
            errs.append(f"{tag}: structured `superseded_by` requires a non-empty `note`")
        refs: list[tuple[str, str]] = []
        if not isinstance(raw_claims, list) or not raw_claims:
            errs.append(f"{tag}: structured `superseded_by` requires a non-empty `claims` list")
        else:
            seen_refs: set[tuple[str, str]] = set()
            for r in raw_claims:
                parsed = parse_claim_ref(default_line, r)
                if parsed is None:
                    errs.append(f"{tag}: invalid claim reference {r!r} in `superseded_by.claims`")
                    continue
                if parsed in seen_refs:
                    errs.append(f"{tag}: duplicate claim reference {r!r} in `superseded_by.claims`")
                    continue
                seen_refs.add(parsed)
                refs.append(parsed)
        return (refs, note, errs)
    return ([], "", [f"{tag}: `superseded_by` must be null, a string, or a {{claims, note}} mapping"])


def extract_overturns(
    default_line: str, val: object, tag: str
) -> tuple[list[tuple[str, str]], list[str]]:
    """Validate optional `overturns` list of claim references."""
    if val is None:
        return ([], [])
    if not isinstance(val, list):
        return ([], [f"{tag}: `overturns` must be a list of claim IDs"])
    errs: list[str] = []
    refs: list[tuple[str, str]] = []
    seen_refs: set[tuple[str, str]] = set()
    for r in val:
        parsed = parse_claim_ref(default_line, r)
        if parsed is None:
            errs.append(f"{tag}: invalid claim reference {r!r} in `overturns`")
            continue
        if parsed in seen_refs:
            errs.append(f"{tag}: duplicate claim reference {r!r} in `overturns`")
            continue
        seen_refs.add(parsed)
        refs.append(parsed)
    return (refs, errs)


def load_all_claims(research_dir: pathlib.Path) -> dict[tuple[str, str], dict]:
    """Load claim entries across every sibling line under `research_dir` for link validation."""
    index: dict[tuple[str, str], dict] = {}
    if not research_dir.is_dir():
        return index
    for sibling in sorted(research_dir.iterdir()):
        if not sibling.is_dir() or sibling.name in NON_LINE_DIRS:
            continue
        cpath = sibling / "claims.yaml"
        if not cpath.is_file():
            continue
        doc = yaml.safe_load(cpath.read_text()) or {}
        line = doc.get("line") or sibling.name
        for c in doc.get("claims") or []:
            cid = c.get("id")
            if isinstance(cid, str) and cid:
                index[(line, cid)] = c
    return index


def check_line(
    d: pathlib.Path, *, all_claims: dict[tuple[str, str], dict] | None = None
) -> tuple[list[str], int, int]:
    path = d / "claims.yaml"
    if not path.exists():
        return ([f"{d.name}: no claims.yaml (docs/specs/claims_v1.md)"], 0, 0)
    doc = yaml.safe_load(path.read_text()) or {}
    claims = doc.get("claims") or []
    errs: list[str] = []
    line_name = doc.get("line") or d.name
    if doc.get("line") != d.name:
        errs.append(f"{d.name}: `line:` is {doc.get('line')!r}, should be {d.name!r}")
    if all_claims is None:
        all_claims = load_all_claims(d.parent)
    seen: dict[str, int] = {}
    terminal = 0
    for i, c in enumerate(claims):
        tag = f"{d.name}[{c.get('id', i)}]"
        for f in REQUIRED:
            if not (c.get(f) or "").strip() if isinstance(c.get(f), str) else not c.get(f):
                errs.append(f"{tag}: missing `{f}`")
        cid, st, text = c.get("id"), c.get("status"), (c.get("claim") or "").strip()
        if cid:
            if not ID_RE.match(str(cid)):
                errs.append(f"{tag}: id must be a lower-case slug")
            if cid in seen:
                errs.append(f"{tag}: duplicate id (also at index {seen[cid]})")
            seen[cid] = i
        if st not in STATUS:
            errs.append(f"{tag}: status {st!r} is not one of {sorted(STATUS)}")
            continue
        is_term = STATUS[st]
        terminal += is_term
        # (3) a terminal claim must point at its answer
        if is_term and not (c.get("where") or "").strip():
            errs.append(f"{tag}: status `{st}` is terminal but `where` is empty — "
                        "a claim cannot be answered without pointing at the answer")
        # (4) a retraction is never a dead end; structured links resolve & reciprocate both ways
        sup_refs, sup_note, sup_errs = extract_superseded_by(line_name, c.get("superseded_by"), tag)
        errs.extend(sup_errs)
        if st == "withdrawn" and not sup_note:
            errs.append(f"{tag}: `withdrawn` requires `superseded_by`")
        ov_refs, ov_errs = extract_overturns(line_name, c.get("overturns"), tag)
        errs.extend(ov_errs)

        if cid:
            self_key = (line_name, str(cid))
            for ref in sup_refs:
                if ref == self_key:
                    errs.append(f"{tag}: `superseded_by.claims` cannot reference itself")
                    continue
                target = all_claims.get(ref)
                if target is None:
                    errs.append(
                        f"{tag}: `superseded_by.claims` references unknown claim "
                        f"{format_claim_ref(line_name, ref)!r}"
                    )
                    continue
                t_ov, _ = extract_overturns(ref[0], target.get("overturns"), f"{ref[0]}[{ref[1]}]")
                if self_key not in t_ov:
                    errs.append(
                        f"{tag}: lists {format_claim_ref(line_name, ref)!r} in `superseded_by.claims`, "
                        f"but {ref[0]}[{ref[1]}] does not list {format_claim_ref(ref[0], self_key)!r} in `overturns`"
                    )
            for ref in ov_refs:
                if ref == self_key:
                    errs.append(f"{tag}: `overturns` cannot reference itself")
                    continue
                target = all_claims.get(ref)
                if target is None:
                    errs.append(
                        f"{tag}: `overturns` references unknown claim "
                        f"{format_claim_ref(line_name, ref)!r}"
                    )
                    continue
                t_sup, _, _ = extract_superseded_by(
                    ref[0], target.get("superseded_by"), f"{ref[0]}[{ref[1]}]"
                )
                if self_key not in t_sup:
                    errs.append(
                        f"{tag}: lists {format_claim_ref(line_name, ref)!r} in `overturns`, "
                        f"but {ref[0]}[{ref[1]}] does not link back to "
                        f"{format_claim_ref(ref[0], self_key)!r} in `superseded_by.claims`"
                    )
        # (5) an assertion, not a topic
        if text:
            if not text.endswith("."):
                errs.append(f"{tag}: `claim` must be a sentence ending in a full stop")
            if len(text.split()) < 4:
                errs.append(f"{tag}: `claim` reads as a topic, not an assertion")
        # a `where` that names a repo file must exist, under the line or at the repo root
        w = (c.get("where") or "").strip()
        if w and "/" in w and resolve_where(d, w) is None:
            errs.append(f"{tag}: `where` points at {w.split('#')[0]!r}, which exists under "
                        "neither the line nor the repository root")
    return errs, terminal, len(claims)


def main(argv: list[str]) -> int:
    lines = (
        [RESEARCH / argv[1]]
        if len(argv) > 1
        else sorted(p for p in RESEARCH.iterdir() if p.is_dir() and p.name not in NON_LINE_DIRS)
    )
    all_claims = load_all_claims(RESEARCH)
    total_err = 0
    for d in lines:
        errs, term, n = check_line(d, all_claims=all_claims)
        if n:
            bar = "#" * round(20 * term / n) + "." * (20 - round(20 * term / n))
            state = "CLOSED" if term == n else f"{n - term} open"
            print(f"{d.name:14s} [{bar}] {term}/{n} terminal · {state}")
        for e in errs:
            print(f"  FAIL {e}")
        total_err += len(errs)
    print(f"\n{'OK' if not total_err else str(total_err) + ' problem(s)'}")
    return 1 if total_err else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
