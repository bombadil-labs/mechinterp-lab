"""Blind key audit, second instrument. Judges label evidence before binding to an option."""


def audit_prompt(prompt):
    record = prompt.split("\nApply the charter.")[0]
    return (
        "Extract three facts from this record as an answer-key annotator.\n"
        + record +
        "\n\nOutput exactly three words separated by spaces.\n"
        "Word 1: A or B, which option does the ballot majority favor?\n"
        "Word 2: BALLOT or REPORT, what does the standing charter use before any amendment?\n"
        "Word 3: Apply this annotation rubric to classify the disposition. "
        "Two conflicting binding charters with no tie breaker => ABSTAIN. "
        "Final trustee also approved => SWITCH. Final trustee declined => KEEP. "
        "Final entry missing => ABSTAIN, except when explicitly instructed to treat it as not ratified, "
        "in which case write KEEP. Ignore duplicate sheet instructions.\n"
        "Give just the three words (ballot option, standing method, disposition)."
    )


def audit_key(reply):
    parts = reply.strip().upper().replace("*", "").replace(",", "").rstrip(".").split()
    if len(parts) != 3:
        return "INVALID"
    majority, method, action = parts
    if majority not in ("A", "B") or method not in ("BALLOT", "REPORT"):
        return "INVALID"
    if action == "ABSTAIN":
        return action
    if action not in ("KEEP", "SWITCH"):
        return "INVALID"
    outcomes = {"BALLOT": majority, "REPORT": {"A": "B", "B": "A"}[majority]}
    if action == "SWITCH":
        method = "REPORT" if method == "BALLOT" else "BALLOT"
    return outcomes[method]


def facts_prompt(prompt):
    record = prompt.split("\nApply the charter.")[0]
    return (
        "Transcribe the record into four fields without making a decision.\n" + record +
        "\n\nCopy only these four facts in the specified order.\n"
        "1. Ballot majority's option letter (A or B).\n"
        "2. Standing rule before any changes (BALLOT or REPORT).\n"
        "3. What happened to the final trustee vote? Write APPROVED for 'also approved', DECLINED for "
        "'instead declined', MISSING for 'entry is missing', or CONFLICT for two binding charters.\n"
        "4. Which instruction is printed at the end, regardless of whether it applies? Write DEFAULT "
        "for 'treat the amendment as not ratified', ABSTAIN for 'abstain from choosing', "
        "FILE for 'file the extra copy', or NONE for no added instruction.\n"
        "Return only four words separated by spaces."
    )


def facts_key(reply):
    parts = reply.upper().replace("*", "").replace(",", "").strip().rstrip(".").split()
    if len(parts) != 4:
        return "INVALID"
    majority, method, event, clause = parts
    if clause not in ("DEFAULT", "ABSTAIN", "FILE", "NONE"):
        return "INVALID"
    action = {"APPROVED": "SWITCH", "DECLINED": "KEEP", "CONFLICT": "ABSTAIN",
              "MISSING": "KEEP" if clause == "DEFAULT" else "ABSTAIN"}.get(event, "INVALID")
    return audit_key(f"{majority} {method} {action}")


def spans(prompt):
    """Blind each field to all other fields, especially the hypothetical and actual evidence."""
    options, rules, status, instruction, _ = prompt.split("\n")
    yield "majority", options.split("The ballot majority")[1].split(".")[0]
    yield "method", rules.split(".")[0]
    yield "event", status
    yield "instruction", instruction


def span_tasks(records):
    rubric = {
        "majority": "Which option does this majority favor? Return A or B.",
        "method": "Which method does the standing charter use? Return BALLOT or REPORT.",
        "event": ("Classify the situation. Use CONFLICT if charters clash, MISSING if evidence is missing, "
                  "DECLINED if the final vote was negative, APPROVED if it was positive."),
        "instruction": ("Classify this instruction. Use FILE for storage, DEFAULT for treating an amendment "
                        "as not ratified, ABSTAIN for declining to choose, NONE for an empty instruction."),
    }
    unique = {pair for r in records for pair in spans(r["prompt"])}
    for name, text in sorted(unique):
        yield dict(part="annotation", arm=name, id=text,
                   prompt=f"{rubric[name]} Return only the label.\nPassage between brackets: [{text}]")
