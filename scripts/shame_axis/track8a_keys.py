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
