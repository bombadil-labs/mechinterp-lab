"""Price the full experiment from complete G5 jobs before Stage A."""
import json

from track8b_colab import CAP, OUT, PROMPTS, TRUE
from track8b_gpu import GRID, RETENTION, CELLS
from track8b_common import sha256_file


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def items():
    return {"sealed": json.loads((PROMPTS / GRID).read_text())["eval_sealed_192"],
            "retention": json.loads((PROMPTS / RETENTION).read_text())}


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
    for tag in ("C2-42", TRUE+"-42"):
        run = {e["event"]: e for e in events if e.get("tag") == tag}
        a, b = run["begin"], run["end"]
        path_rows = path / (tag+".jsonl")
        costs[tag] = dict(account_delta=round(a["balance"]-b["balance"], 2),
                          wall_cu=b["total_s"]*rate/3600, total_s=b["total_s"], train_s=b["train_s"],
                          truncation=validate(read_rows(path_rows), tag), sha256=sha256_file(path_rows))
    # Charge the slower pilot for all 20 fits and even for the unadapted baseline.
    # Include setup, parity and teardown once per family. Protect against meter lag.
    overhead = max(0, sum(job[-1]["delta"] for job in jobs) - sum(c["account_delta"] for c in costs.values()))
    wall_overhead = (sum(job[-1]["elapsed_s"] for job in jobs)-sum(c["total_s"] for c in costs.values()))*rate/3600
    price = max(max(c["wall_cu"], c["account_delta"]) for c in costs.values())
    return dict(passed=all(max(p["max_raw_diff"], p["max_clipped_diff"]) < 1e-5 for p in parity) and
                all(max(c["truncation"].values()) <= .02 for c in costs.values()),
                runs=costs, rate=rate, family_cu=max(overhead, wall_overhead)+21*price)


def project(gemma, llama, delta):
    # Gemma eager attention as proxy for a smaller SDPA Llama if no second pilot.
    # Reserve 1.6x the slower family for 14B, four arms even if only three needed.
    a = gemma["family_cu"] + llama["family_cu"]
    b = 1.6 * max(gemma["family_cu"], llama["family_cu"])
    return dict(stage_A_cu=a, stage_B_cu=b, total_cu=delta+a+b,
                passed=gemma["passed"] and llama["passed"] and 0 <= delta <= CAP["G5"]
                and a <= CAP["A"] and b <= CAP["B"] and delta+a+b <= 115)


def main():
    root = OUT / "G5"
    pilots = {f: smoke(root/f) for f in ("gemma", "llama") if (root/f).is_dir()}
    last = [read_rows(root/f/"events.jsonl")[-1] for f in pilots]
    assert all(row["event"] == "after" for row in last)
    delta = round(float((root/"start.txt").read_text())-min(row["balance"] for row in last), 2)
    gate = dict(pilots=pilots, delta=delta, **project(pilots["gemma"], pilots.get("llama", pilots["gemma"]), delta))
    text = json.dumps(gate, indent=2, allow_nan=False)
    print(text)
    (root/"gate.json").write_text(text+"\n")


if __name__ == "__main__":
    main()
