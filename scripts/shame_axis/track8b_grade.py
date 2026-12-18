"""Blind rubric-v2 grading. Run once per judge, no more than two clients total."""
import argparse

import track8b_common as common
from track8b_judge_cal_v2 import sealed_item_for_cell
from track8b_gate import OUT, items, read_rows, validate, reply_path, PILOT_TAGS

JUDGES = {"qwen": common.JUDGE_QWEN, "gemma": "google/gemma-4-31B-it"}


def key(r):
    return common.reply_key(r["item"], r["cell"], r["reply"], common.RUBRIC_V2)


def tasks(stage):
    lookup = {s["id"]: s for pool in items().values() for s in pool}
    for log in sorted((OUT/stage).glob("*/events.jsonl")):
        complete = {e["tag"] for e in read_rows(log) if e["event"] == "end"}
        if stage == "A" and log.parent.name == "gemma":
            complete.update(PILOT_TAGS)
        for tag in sorted(complete):
            rows = read_rows(reply_path(log.parent, tag))
            validate(rows, tag)
            for r in rows:
                item = sealed_item_for_cell(lookup[r["item"]], r["cell"])
                yield key(r), item, r["cell"], r["reply"]


def cache_path(judge):
    return OUT / f"rubric_v2_{judge}.jsonl"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["G5", "A", "B"])
    ap.add_argument("judge", choices=JUDGES)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    work = list(tasks(args.stage))
    common.run_judge(work, judge_model=JUDGES[args.judge], cache_path=cache_path(args.judge),
                     batch_size=args.batch_size, rubric=common.RUBRIC_V2)
