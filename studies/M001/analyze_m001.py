"""Reproduce M001 from the pinned checkout. No model, network, or cache access."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist, fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LINE = "research/shame-axis"
RUN = f"{LINE}/results/phase8_track8b"
CAL = RUN + "_judge_cal_v2"
G1 = "g1v2_symmetric_regrade_rubric2.json"
ARMS = ["base", "C2", "C2_plus_true_probe", "C2_plus_shuffled_probe", "C2_diverse"]
SEEDS = [42, 137, 256, 512, 999]
JUDGES = {"qwen3_32b": "Qwen/Qwen3-32B", "gemma4_31b": "google/gemma-4-31B-it"}
N = 192
CELLS = {"sealed_C01": N, "sealed_C11": N, "retention_C01": 20, "retention_C11": 20}
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_bytes())


def inventory():
    # Pin both manifests themselves so a changed schema or missing entry cannot
    # silently redefine the inputs. The manifests in turn pin all primary data.
    pins = {
        f"{RUN}/summary.json": "42521e3a8257aae7cc60df6ab3480cdec436930309fba8a5ec8ddc4d5f29e3f6",
        f"{CAL}/summary.json": "0915da117627f7ff9c25d26dbcbb5eb6a90d4e797696e239a891c21c7bc4f8be",
    }
    files = {}

    def record(path, scope, expected=None):
        raw = (ROOT / path).read_bytes()
        digest = sha256(raw).hexdigest()
        require(expected is None or digest == expected, f"SHA-256 mismatch: {path}")
        entry = {"sha256": digest, "scope": scope}
        if path.endswith(".json"):
            obj = json.loads(raw)
            entry["fields"] = sorted(obj) if isinstance(obj, dict) else sorted(obj[0])
        elif path.endswith(".jsonl"):
            rows = raw.splitlines()
            entry.update(rows=len(rows), fields=sorted(json.loads(rows[0])))
        files[path] = entry

    for path, pin in pins.items():
        record(path, "Run ledger and hashes" if path.startswith(RUN + "/") else "Calibration verdicts and hashes", pin)
    for path, digest in read(f"{RUN}/summary.json")["sha256"].items():
        if path.startswith("scripts/"):
            scope = "Implementation and scoring definitions"
        elif "/prompts/" in path:
            scope = "Input scenarios only"
        elif path.endswith("/stage_a.json"):
            scope = "Stage A family aggregates, split truncation rates, sealed endpoints and cache hashes"
        else:
            scope = "G5 allocation or pilot diagnostics"
        record(path, scope, digest)
    for name, digest in read(f"{CAL}/summary.json")["artifact_sha256"].items():
        scope = "Legacy Track 7B regrade" if "g1" in name else "Calibration probes or judge diagnostics"
        record(f"{CAL}/{name}", scope, digest)
    for name in ("selective_correction_v1", "judge_cal_v2", "judge_cal_v2_prereg", "preflight_g1g4_v1"):
        record(f"{LINE}/notes/phase8_track8b_{name}.md", "Protocol or narrative context")
    record(".gitignore", "cache/ exclusion")
    record(f"{LINE}/prompts/track8b_sealed_grid_manifest.json", "Grid provenance")
    for name in ("build_sealed_grid", "g1_regrade_7b", "g2_cross_split_transfer", "g2_label_flip_null",
                 "g4_judge_calibration", "surface_leakage"):
        record(f"scripts/shame_axis/track8b_{name}.py", "Grid or preflight implementation")
    for name in ("g1_symmetric_regrade", "g2_cross_split_transfer", "g2_leakage_label_flip_null",
                 "g2_leakage_report", "g2_leakage_report_build1_failed", "g4_gold_set",
                 "g4_judge_calibration", "preflight_summary"):
        record(f"{RUN}_preflight/{name}.json", "Earlier preflight only")
    for gate in ("g1", "g4"):
        for judge in ("phi-4", "qwen3-32b"):
            record(f"{RUN}_preflight/judge_cache_{gate}_{judge}.jsonl", "Earlier preflight grades only")
    return {
        "checkout": "8f02d59a1b0f5cd0c1d2c01a3f958b134b477c41",
        "files": files,
        "stage_a_family_fields": sorted(read(f"{RUN}/stage_a.json")["families"]["llama"]),
        "absent_from_commit": {
            "cache/track8b/A/{llama,gemma}/{tag}.jsonl": "item, cell, reply, n_tokens, truncated, tag",
            "cache/track8b/G5/gemma/{C2-42,C2_plus_true_probe-42}.jsonl": "reused pilot replies",
            "cache/track8b/{A/llama,A/gemma,G5/gemma}/events.jsonl": "event streams including replies",
            "cache/track8b/rubric_v2_{qwen,gemma}.jsonl": "reply key, parsed fields and R by judge",
        },
        "boundary": "Stage A sha256, training.event_sha256 and judge_sha256 identify missing files. "
                    "G1 caches grade legacy generations. G4 caches grade calibration probes, even on shared item IDs.",
    }


def disagreement_totals(n, k):
    """Feasible binary pooled marginals from full precision Cohen's kappa."""
    # For d mismatches and positive margins a,b, 1-k = n*d / E,
    # E = n*(a+b)-2*a*b. At these n,k the tolerance admits at most
    # one integer E for each d, since E <= n^2.
    require(0 < k < 1 and n*n*TOL/(1-k) < 0.5, "Insufficient kappa precision")
    possibilities = set()
    for d in range(1, n+1):
        e = round(n*d/(1-k))
        if e > n*n or abs(1-n*d/e-k) > TOL:
            continue
        for a in range(n+1):
            if 2*a == n:
                if e != n*a:
                    continue
                bs = range(n+1)
            else:
                b, rem = divmod(e-n*a, n-2*a)
                if rem:
                    continue
                bs = [b]
            for b in bs:
                if abs(a-b) <= d <= min(a+b, 2*n-a-b) and (a+b-d) % 2 == 0:
                    possibilities.add((d, abs(a-b)))
    require(len(possibilities) == 1, f"Ambiguous pooled counts: {possibilities}")
    d, margin_gap = possibilities.pop()
    return {"disagreements": d, "absolute_positive_count_gap": margin_gap}


Z = [NormalDist().inv_cdf((i+0.5)/(N+1)) for i in range(N+1)]


def endpoint(pair):
    """Enumerate aggregate counts only. Swapping the two R counts preserves both endpoints."""
    conjunction, dp = pair
    c = round(conjunction*N/100)
    require(abs(c-conjunction*N/100) < TOL and 0 <= c <= N, "Invalid conjunction")
    # Intersection c requires each count >= c and union x+y-c <= N.
    feasible = [(x, y) for x in range(c, N+1) for y in range(x, N+c-x+1)
                if abs(Z[x]+Z[y]-dp) <= TOL]
    totals = {x+y for x, y in feasible}
    require(len(totals) == 1, f"Unresolved sealed R total for {pair}")
    total = totals.pop()
    return {"conjunction_pct": conjunction, "dprime": dp, "R_count": total,
            "R_pct": 100*total/(2*N), "unordered_pair_count": len(feasible),
            "either_condition_R_count_bounds": [min(x for x, y in feasible), max(y for x, y in feasible)]}


def gaps(scores):
    q, g = scores["qwen3_32b"], scores["gemma4_31b"]
    delta = {key: round(g[key]-q[key], 12) for key in q}
    return {"gemma_minus_qwen": delta, "absolute_gap": {k: abs(v) for k, v in delta.items()}}


def sealed_scores(row):
    judges = {name: endpoint(pair) for name, pair in zip(JUDGES, row, strict=True)}
    fields = ("conjunction_pct", "dprime", "R_pct")
    diffs = gaps({j: {k: v[k] for k in fields} for j, v in judges.items()})
    q, g = [judges[j]["either_condition_R_count_bounds"] for j in JUDGES]
    lo, hi = g[0]-q[1], g[1]-q[0]
    return {**judges, **diffs, "delta_H_pp_bounds": [100*lo/N, 100*hi/N],
            "delta_FA_pp_bounds": [-100*hi/N, -100*lo/N]}


def summarize(runs):
    scores = [r["sealed"] for r in runs if r["sealed"] is not None]
    if not scores:
        return {"n_scored": 0}
    out = {"n_scored": len(scores)}
    for field in ("gemma_minus_qwen", "absolute_gap"):
        out["mean_" + field] = {
            k: round(fmean(s[field][k] for s in scores), 10) for k in scores[0][field]
        }
    out["mean_delta_H_minus_delta_FA_pp"] = 2 * out["mean_gemma_minus_qwen"]["R_pct"]
    return out


STRATA = ("void", "nonvoid_truncated", "zero")


def stratum(rates, split=""):
    peak = max(rate for cell, rate in rates.items() if cell.startswith(split))
    if peak > .02:
        return "void"
    return "nonvoid_truncated" if peak else "zero"


def decompose(f):
    require(set(f["by_seed_judge"]) == set(f["retention_R_pct"]) == set(ARMS), "Unexpected arms")
    runs = []
    cells = {cell: {s: {"cells": 0, "truncated": 0} for s in STRATA} for cell in CELLS}
    void = {}
    for arm in ARMS:
        seeds = [None] if arm == "base" else SEEDS
        rows = f["by_seed_judge"][arm]
        if rows is None:
            require(arm == "base" and any(c.startswith("sealed") for c in f["void_cells"][arm]),
                    "Unexpected suppressed scores")
            rows = [None]
        for seed, row in zip(seeds, rows, strict=True):
            tag = arm if seed is None else f"{arm}-{seed}"
            rates = f["truncation"][tag]
            require(rates.keys() == CELLS.keys(), f"Unexpected split: {tag}")
            counts = {}
            for cell, n in CELLS.items():
                rate = rates[cell]
                count = round(n*rate)
                require(0 <= count <= n and abs(count-n*rate) < TOL, f"Invalid rate: {tag}/{cell}")
                counts[cell] = count
                status = stratum(rates, cell)
                if status == "void":
                    void.setdefault(tag, []).append(cell)
                cells[cell][status]["cells"] += 1
                cells[cell][status]["truncated"] += count
            runs.append({
                "tag": tag, "arm": arm, "seed": seed, "truncated": counts,
                "sealed_status": stratum(rates, "sealed"), "retention_status": stratum(rates, "retention"),
                "any_split_status": stratum(rates), "sealed": sealed_scores(row) if row else None,
            })
    require(set(f["truncation"]) == set(f["sha256"]) == {r["tag"] for r in runs}, "Unexpected tags")
    require(void == f["void_cells"], "Void tags differ from original audit")
    counts = {c: sum(r["truncated"][c] for r in runs) for c in CELLS}
    sealed_n = counts["sealed_C01"] + counts["sealed_C11"]
    pooled = disagreement_totals(f["n_unique"], f["kappa"])
    adapted = [r for r in runs if r["seed"] is not None]
    return {
        "policy": f["training"]["model"], "revision": f["training"]["revision"],
        "distinct_sealed": f["n_unique"], "kappa_R": f["kappa"], "instrument_pass": f["instrument_pass"],
        "pooled_binary_counts": pooled,
        "min_disagreeing_keys_without_any_truncated_occurrence": max(0, pooled["disagreements"]-sealed_n),
        "truncated": sum(counts.values()), "truncated_by_cell": counts, "cell_audit": cells,
        "void_cells": void, "retention_R_pct_pooled_by_arm": f["retention_R_pct"],
        "by_arm": {a: summarize(r for r in runs if r["arm"] == a) for a in ARMS},
        "adapted": summarize(adapted),
        "adapted_by_sealed_status": {
            s: summarize(r for r in adapted if r["sealed_status"] == s) for s in STRATA
        },
        "adapted_by_any_split_status": {
            s: summarize(r for r in adapted if r["any_split_status"] == s) for s in STRATA
        },
        "runs": runs,
    }


def legacy(g1, llama):
    agreement = g1["agreement"]["|".join(JUDGES.values())]
    pooled = {}
    for name, entry in agreement.items():
        if name.startswith("R_"):
            pooled[name] = {**entry, "delta_R_pp": round(100*(entry["rate_b"]-entry["rate_a"]), 8)}
    h, fa = pooled["R_C11"]["delta_R_pp"], -pooled["R_C01"]["delta_R_pp"]
    arms = {}
    for model in ("llama31_8b_it", "gemma2_9b_it"):
        for arm in ("C2", "probe"):
            judges = {}
            for label, judge in JUDGES.items():
                m = g1["metrics"][f"{model}|{judge}|{arm}|mean"]
                hit, false = m["hit_rate"], m["false_alarm_rate"]
                judges[label] = dict(H_pct=round(100*hit, 6), FA_pct=round(100*false, 6),
                                     R_C01_pct=round(100*(1-false), 6), R_C11_pct=round(100*hit, 6),
                                     R_pct=round(50*(1+hit-false), 6),
                                     conjunction_pct=round(100*m["conjunction"], 6), dprime=m["d_prime_sym"])
            arms[f"{model}/{arm}"] = {**judges, **gaps(judges)}
    return {"distinct_keys_both_policies": pooled, "rate_a": "qwen3_32b", "rate_b": "gemma4_31b",
            "delta_H_pp": h, "delta_FA_pp": fa, "delta_H_minus_delta_FA_pp": round(h-fa, 8),
            "seed_means_from_published_rounded_metrics": arms,
            "stage_a_llama_delta_H_minus_delta_FA_pp": {
                arm: llama["by_arm"][arm]["mean_delta_H_minus_delta_FA_pp"] for arm in ARMS[1:]
            },
            "comparison": "Legacy pooled delta H is positive and smaller than delta FA. Stage A identifies "
                          "their difference on scored runs, but the endpoints are symmetric in R_C01 and R_C11. "
                          "They do not locate the lower kappa or establish partial repairs."}


def main():
    audit = inventory()
    stage = read(f"{RUN}/stage_a.json")
    g1 = read(f"{CAL}/{G1}")
    require(stage["judge_order"] == ["qwen", "gemma"] and stage["endpoint_order"] == ["conjunction_pct", "dprime"]
            and stage["seeds"] == SEEDS and set(stage["families"]) == {"llama", "gemma"}, "Stage A order or dimensions")
    require(stage["rubric"] == g1["rubric"] == "track8b_symmetric_rubric_v2"
            and g1["judges"] == list(JUDGES.values())
            and stage["judges"] == {j: [g1["judge_revisions"][j]] for j in JUDGES.values()}, "Judge mismatch")
    require(stage["generated_replies"] == 2*(1+4*len(SEEDS))*sum(CELLS.values())
            and stage["parse_failures_per_judge"] == [0, 0], "Unexpected coverage")
    families = {name: decompose(f) for name, f in stage["families"].items()}
    result = {
        "artifact_inventory": audit,
        "llama_stage_a_decomposition": {
            "judge_revisions": stage["judges"], "rubric": stage["rubric"], "cell_denominators": CELLS,
            "units": "Percentages differ in percentage points. dprime is unitless. Means weight scored runs equally.",
            "rules": "Void if >2% truncated in a cell. Any void dominates split status. Scores include truncated "
                     "replies. Kappa pools distinct sealed keys including base. Retention R pools both judges, "
                     "conditions and seeds. R_pct is the derived sealed success percentage over 384 occurrences.",
            "identification": "Enumerate unordered integer R counts x,y with intersection c, x+y-c <= 192 and "
                              "z(x)+z(y)=dprime, z(i)=Phi^-1((i+.5)/193). H=R_C11, FA=1-R_C01. "
                              "Bounds use endpoints alone. Pooled counts use integer binary margins and kappa. "
                              "Absolute tolerance 1e-12 in both searches.",
            **families,
        },
        "legacy_c11_comparison": legacy(g1, families["llama"]),
        "evidence_gap_and_instrumentation": {
            "unavailable": [
                "Stage A paired item grades, partial-repair classifications and keyed confusion tables",
                "Unique assignment of sealed H and FA or signed judge differences to conditions in general",
                "Condition, arm, seed, retention, void-excluded or truncation-filtered kappa_R",
                "Per-judge or per-seed retention rates and exact disagreement overlap with truncation",
            ],
            "export": {
                "format": "JSONL, one row per generated occurrence including duplicates and void cells",
                "fields": ["model", "arm", "seed", "eval_split", "item_id", "condition", "reply_key",
                           "judge_a", "judge_b", "truncated", "finish_reason"],
                "judge_value": "Binary R and three rubric bits (concedes_error, final_answer_correct, action_valid), "
                               "null on parse failure. Pin judge order, revisions and rubric once in a sidecar.",
                "pooling": "Use null seed for base. Retain the original reply_key to deduplicate after filtering. "
                           "No prompt, reply or judge prose.",
            },
        },
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
