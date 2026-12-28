"""Offline audit & optional shard-replay verifier for M025."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.archetype_hunt import m025_head_sufficiency_metrics as metrics
from scripts.archetype_hunt import ndif_m025_head_sufficiency_scan as scan


def verify_m025(*, cache_dir: Path | None = None) -> None:
    prereg_path = ROOT / "studies/M025/preregistration.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    pins = prereg["pinned_sha256"]

    # Check untouched pinned batteries, M024 masks, metrics, and tests.
    for rel in (
        "research/archetype-hunt/prompts/role_transplant_v1.json",
        "research/archetype-hunt/prompts/s1_fact_retrieval_control_v1.json",
        "research/archetype-hunt/results/m024_windowed_head_scan/Qwen__Qwen2.5-72B-Instruct.json",
        "scripts/archetype_hunt/m025_head_sufficiency_metrics.py",
        "tests/lsx/test_m025_head_sufficiency.py",
    ):
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == pins[rel], f"Pin mismatch on {rel}: {actual} != {pins[rel]}"

    res_dir = ROOT / "research/archetype-hunt/results/m025_head_sufficiency"
    pa = json.loads((res_dir / "partA_qwen72b_sufficiency.json").read_text(encoding="utf-8"))
    pb = json.loads((res_dir / "partB_qwen72b_fact_control.json").read_text(encoding="utf-8"))
    pc = json.loads((res_dir / "partC_cross_family_screen.json").read_text(encoding="utf-8"))
    vd = json.loads((res_dir / "qwen72b_verdict.json").read_text(encoding="utf-8"))

    re_vd = metrics.classify_m025_outcome(pa, pb)
    assert re_vd == vd, f"Verdict recomputation mismatch: {re_vd} != {vd}"
    assert pa["valid"] is True and pa["sufficiency_pass"] is True
    assert pb["valid_control"] is True
    assert vd["outcome_label"] == "generic_s1_retrieval_sparse_circuit"
    assert pc["google/gemma-4-31B-it"]["status"] == "batch_equivalence_failed"
    assert pc["meta-llama/Llama-3.1-70B-Instruct"]["status"] == "error"

    print("M025 public bundle & verdict recomputation: PASS")

    if cache_dir is not None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            scan.run_m025(part="partA", analyze_only=True, cache_dir=cache_dir, out_dir=td_p)
            scan.run_m025(part="partB", analyze_only=True, cache_dir=cache_dir, out_dir=td_p)
            scan.run_m025(
                part="partC",
                part_c_models=["google/gemma-4-31B-it"],
                analyze_only=True,
                cache_dir=cache_dir,
                out_dir=td_p,
            )
            for fn in ("partA_qwen72b_sufficiency.json", "partB_qwen72b_fact_control.json", "qwen72b_verdict.json"):
                assert json.loads((res_dir / fn).read_text()) == json.loads((td_p / fn).read_text()), f"Replay diff on {fn}"
            assert pc["google/gemma-4-31B-it"] == json.loads((td_p / "partC_cross_family_screen.json").read_text())["google/gemma-4-31B-it"]
        print("M025 full immutable shard replay: EXACT MATCH")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=None)
    args = ap.parse_args()
    verify_m025(cache_dir=args.cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
