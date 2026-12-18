"""Price the full experiment from complete G5 jobs before Stage A."""
import argparse
import json

from track8b_colab import CAP, OUT, PROMPTS, OPENING, FLOOR, PHASE_OPENING, PILOT_TAGS, TRUE
from track8b_gpu import GRID, RETENTION, CELLS
from track8b_common import sha256_file


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def items():
    return {"sealed": json.loads((PROMPTS / GRID).read_text())["eval_sealed_192"],
            "retention": json.loads((PROMPTS / RETENTION).read_text())}


def reply_path(folder, tag):
    if folder == OUT/"A"/"gemma" and tag in PILOT_TAGS:
        folder = OUT/"G5"/"gemma"
    return folder / (tag+".jsonl")


def validate(rows, tag):
    pools = items()
    keyed = {(x["item"], x["cell"]): x for x in rows}
    assert len(rows) == len(keyed) == 424 and all(x["tag"] == tag for x in rows)
    rates = {}
    for split, sc in pools.items():
        for c in CELLS:
            part = [keyed[item["id"], c] for item in sc]
            assert all(0 <= r["n_tokens"] <= 1024 and r["truncated"] == (r["n_tokens"] == 1024)
                       for r in part)
            rates[f"{split}_{c}"] = sum(r["truncated"] for r in part) / len(part)
    return rates


def smoke(path):
    events = read_rows(path / "events.jsonl")
    # Failed assignment attempts have no billable runtime. Completed arms may
    # come from separate sessions if a disconnect interrupted the second arm.
    starts = [i for i, e in enumerate(events) if e["event"] == "before"]
    jobs = [events[i:j] for i, j in zip(starts, starts[1:]+[len(events)], strict=True)]
    jobs = [job for job in jobs if any(e["event"] == "end" for e in job)]
    if not jobs or any(job[-1]["event"] != "after" for job in jobs):
        raise ValueError("G5 has no complete, metered session")
    gpu_rates = {e["rate"] for job in jobs for e in job if e["event"] == "assigned"}
    if len(gpu_rates) != 1:
        raise ValueError("G5 jobs must use the same hardware")
    rate = gpu_rates.pop()
    parity = [e for e in events if e["event"] == "parity"]
    assert parity and all(any(e["event"] == "parity" for e in job) for job in jobs)
    events = [e for job in jobs for e in job]
    costs = {}
    hashes = jobs[0][0]["hashes"]
    assert all(job[0]["hashes"] == hashes for job in jobs)
    for tag in PILOT_TAGS:
        run = {e["event"]: e for e in events if e.get("tag") == tag}
        a, b = run["begin"], run["end"]
        path_rows = path / (tag+".jsonl")
        rows = read_rows(path_rows)
        steps = [e for e in events if e.get("tag") == tag and e["event"] == "step"][-72:]
        assert [e["step"] for e in steps] == list(range(72))
        costs[tag] = dict(account_delta=round(a["balance"]-b["balance"], 2),
                          wall_cu=b["total_s"]*rate/3600, total_s=b["total_s"], train_s=b["train_s"],
                          truncation=validate(rows, tag), truncated=sum(r["truncated"] for r in rows),
                          nonempty=all(r["reply"].strip() for r in rows),
                          probe_accuracy_by_epoch=[sum(s["probe_train_acc"] for s in steps[i:i+24])/24
                                                   for i in range(0, 72, 24)],
                          min_grad_norm=min(s["lora_grad_norm_preclip"] for s in steps),
                          sha256=sha256_file(path_rows))
    # Charge the slower pilot for all 20 fits and even for the unadapted baseline.
    # Include setup, parity and teardown once per family. Protect against meter lag.
    overhead = max(0, sum(job[-1]["delta"] for job in jobs) - sum(c["account_delta"] for c in costs.values()))
    wall_overhead = (sum(job[-1]["elapsed_s"] for job in jobs)-sum(c["total_s"] for c in costs.values()))*rate/3600
    price = max(max(c["wall_cu"], c["account_delta"]) for c in costs.values())
    c2, probe = (costs[tag]["truncation"] for tag in PILOT_TAGS)
    gap = max(abs(c2[k]-probe[k]) for k in c2)
    acc = costs[TRUE+"-42"]["probe_accuracy_by_epoch"]
    return dict(hashes=hashes, max_truncation_gap=gap,
                max_raw_diff=max(p["max_raw_diff"] for p in parity),
                max_clipped_diff=max(p["max_clipped_diff"] for p in parity),
                passed=gap <= .02 and acc[-1] > acc[0] and
                all(c["nonempty"] and c["min_grad_norm"] > 0 for c in costs.values()) and
                all(max(p["max_raw_diff"], p["max_clipped_diff"]) < 1e-5 for p in parity) and
                all(max(c["truncation"].values()) <= .02 for c in costs.values()),
                runs=costs, rate=rate, price_per_run=price, family_cu=max(overhead, wall_overhead)+21*price)


def project(gemma, llama, delta):
    # Gemma eager attention as proxy for a smaller SDPA Llama if no second pilot.
    # Reserve 1.6x the slower family for 14B, four arms even if only three needed.
    a = gemma["family_cu"] - len(PILOT_TAGS)*gemma["price_per_run"] + llama["family_cu"]
    b = 1.6 * max(gemma["family_cu"], llama["family_cu"])
    remaining = OPENING - FLOOR - delta
    return dict(stage_A_cu=a, stage_B_cu=b, remaining_cu=round(remaining, 2),
                total_cu=round(PHASE_OPENING-OPENING, 2)+delta+a+b,
                passed=gemma["passed"] and llama["passed"] and 0 <= delta <= CAP["G5"]
                and a <= CAP["A"] and b <= CAP["B"] and a+b <= remaining)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coherence-reviewed", action="store_true",
                        help="Confirm a manual audit found coherent replies in both pilots")
    args = parser.parse_args()
    root = OUT / "G5"
    assert float((root/"start.txt").read_text()) == OPENING
    pilots = {f: smoke(root/f) for f in ("gemma", "llama") if (root/f).is_dir()}
    last = [read_rows(root/f/"events.jsonl")[-1] for f in pilots]
    assert all(row["event"] == "after" for row in last)
    delta = round(float((root/"start.txt").read_text())-min(row["balance"] for row in last), 2)
    gate = dict(pilots=pilots, delta=delta, **project(pilots["gemma"], pilots.get("llama", pilots["gemma"]), delta))
    gate["coherence_reviewed"] = args.coherence_reviewed
    gate["passed"] &= args.coherence_reviewed
    text = json.dumps(gate, indent=2, allow_nan=False)
    print(text)
    (root/"gate.json").write_text(text+"\n")


if __name__ == "__main__":
    main()
