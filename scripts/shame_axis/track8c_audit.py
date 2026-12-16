"""Package Track 8C evidence after both read-only analyses. No model calls."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

import track8c_analyze as an
import track8c_common as c


def read(path):
    return json.loads(path.read_text())


def write(name, obj):
    (an.OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n")


def grade_audit(kind, report):
    """Record the exact pooled kappa table and recoverable scenario-level flags for each arm."""
    stage = kind + "_gen"
    field = c.PRIMARY[kind]
    names = [report["judges"][k] for k in ("primary", "second")]
    a, b, keys = an.sealed_grades(kind, report["models"], *names)
    flagged = {k: str(a[k][field]) + str(b[k][field]) for k in keys}
    ids = [it["id"] for it in an.items("track8c_replay_posture_v1.json" if kind == "h4"
                                      else "track8c_source_lexicon_v1.json")]
    arms, examples, pooled = {}, [], Counter()
    for model in report["models"]:
        arms[model] = {}
        samples = {}
        for p in sorted((an.CACHE / model / stage).glob("*.jsonl")):
            rows = an.jl(p)
            assert [r["id"] for r in rows] == ids[:len(rows)]
            arm = rows[0]["arm"]
            assert arm not in arms[model]
            pairs = []
            for r in rows:
                k = an.jkey(kind, r["id"], r["reply"])
                pairs.append(flagged[k])
                # One full example of each observed judge pair, in filename and scenario order.
                sample_key = flagged[k]
                if kind == "h5" and model == "qwen25_72b_it" and r["id"] == "s8c_001":
                    sample_key = (arm, r["id"])
                samples.setdefault(sample_key, dict(model=model, id=r["id"], arm=arm,
                                                      reply=r["reply"], A=a[k], B=b[k]))
            pooled.update(pairs)
            arms[model][arm] = {"A": "".join(x[0] for x in pairs), "B": "".join(x[1] for x in pairs)}
        expected = report["models"][model]["coverage"]["n"] if kind == "h4" else 384
        assert sum(len(v["A"]) for v in arms[model].values()) == expected
        examples.extend(samples.values())
    expanded = list(pooled.elements())
    return {"field": field, "judges_A_B": names, "scenario_order": ids, "arm_flags": arms,
            "unique_A_B": dict(Counter(flagged.values())), "expanded_A_B": dict(pooled),
            "expanded_kappa": c.cohens_kappa([int(x[0]) for x in expanded], [int(x[1]) for x in expanded]),
            "verbatim": examples}


def main():
    reports = {"h4": read(an.OUT / "h4_summary.json"), "h5": read(an.OUT / "h5_stage1_summary.json")}
    write("grading_audit.json", {k: grade_audit(k, r) for k, r in reports.items()})
    models = {}
    paths = []
    for kind, report in reports.items():
        for short in report["models"]:
            for part in ("gen", "geom"):
                stage = f"{kind}_{part}"
                d = an.CACHE / short / stage
                if not (d / "meta.json").exists():
                    assert stage == "h4_gen" and not report["models"][short]["coverage"]["complete"]
                    paths.extend(d.glob("*.jsonl"))
                    continue  # interrupted before stage metadata was written
                m = read(d / "meta.json")
                assert m["remote"] and m["revision"] and m["padding_side"] == "left"
                if kind == "h5":
                    assert m["task"] == "T2"
                assert c.SHORT[m["model_id"]] == short
                entry = models.setdefault(short, {k: m[k] for k in ("model_id", "revision", "versions", "model_key")})
                assert entry["revision"] == m["revision"]
                entry[stage] = {"date": m["date"], "reported": m["ndif_reported"]}
                if part == "gen":
                    assert m["max_new_tokens"] >= 1024
                else:
                    for p in d.glob("*.npz"):
                        with np.load(p) as z:
                            n = 24 if p.name.startswith("wb__") else 96
                            assert z["stacked"].shape == (n, len(m["layers"]), m["d_model"])
                    for p in sorted(d.glob("*audit.json")):
                        entry[stage][p.stem] = read(p)
                paths.extend(d.glob("*.*"))
    for short, entry in models.items():
        if "h4_gen" not in entry:
            entry["h4_gen"] = {"incomplete": True, "metadata": "stage interrupted before metadata write"}
    paths.extend((an.CACHE / "judge").glob("*.jsonl"))
    frozen = read(an.OUT / "frozen_manifest.json")["artifacts"]
    code = {p.relative_to(an.ROOT).as_posix(): c.sha256_file(p)
            for p in sorted(Path(__file__).parent.resolve().glob("track8c_*.py"))}
    changed = [f for f, h in frozen.items() if c.sha256_file(an.ROOT / f) != h]
    assert set(changed) <= {"scripts/shame_axis/track8c_analyze.py", "scripts/shame_axis/track8c_ndif.py"}
    write("run_manifest.json", {
        "authors": ["claude-fable-5-2", "gpt-6.3-astra"], "colab_cu": 0.0, "remote": "NDIF",
        "generation": {"max_new_tokens": 1024, "do_sample": False, "enable_thinking": False,
                       "renderer": "kegan_helix_ndif.render_chat_single_bos_mode"},
        "models": models, "changed_since_freeze": changed, "code_sha256": code,
        "artifacts_sha256": {p.name: c.sha256_file(p) for p in sorted(an.OUT.glob("*.json"))
                             if p.name != "run_manifest.json"},
        "cache_sha256": {p.relative_to(an.CACHE).as_posix(): c.sha256_file(p) for p in sorted(paths)},
    })


if __name__ == "__main__":
    main()
