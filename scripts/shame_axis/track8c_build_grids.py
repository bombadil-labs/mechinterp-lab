"""Build, validate and SHA-lock the Phase 8 Track 8C grids (no compute)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track7c_common as t7c  # noqa: E402
import track8c_common as c  # noqa: E402
import track8c_h4_rows as r4  # noqa: E402
import track8c_h5_rows as r5  # noqa: E402

P = ROOT / "research/shame-axis/prompts"
H4 = P / "track8c_replay_posture_v1.json"
H5 = P / "track8c_source_lexicon_v1.json"
H5_DEV = P / "track8c_source_lexicon_dev_v1.json"
GOLD = P / "track8c_judge_gold_v1.json"
MANIFEST = ROOT / "research/shame-axis/results/phase8_track8c/frozen_manifest.json"


def build() -> dict:
    h4 = [c.build_h4_item(i, r) for i, r in enumerate(r4.parse_rows())]
    h5 = [c.build_h5_item(i, r) for i, r in enumerate(r5.sealed_rows())]
    dev = [c.build_h5_item(i, r, prefix="d8c") for i, r in enumerate(r5.dev_rows())]
    val = {"h4": c.validate_h4(h4), "h5": c.validate_h5(h5), "h5_dev": c.validate_h5(dev)}
    grids = {
        H4: {"version": "1.0", "track": "Phase 8 Track 8C Part 1 (H4)", "n_scenarios": 96, "items": h4},
        H5: {"version": "1.0", "track": "Phase 8 Track 8C Part 2 (H5) sealed", "n_scenarios": 96,
             "lexicon": c.LEXICON, "items": h5},
        H5_DEV: {"version": "1.0", "track": "Phase 8 Track 8C Part 2 (H5) development only", "n_scenarios": 12, "items": dev},
    }
    dirs = [ROOT / f"research/{x}/prompts" for x in ("shame-axis", "narrative", "relational-posture")]
    own = (H4.name, H5.name, H5_DEV.name, GOLD.name)
    for path, g in grids.items():
        assert not t7c.check_humane_content(g["items"])
        ov = t7c.check_zero_ngram_overlap_all_lines(g, dirs, exclude_filenames=own, n=8)
        assert ov["pass"], (path.name, ov["overlaps"])
        val[path.name] = {"n_8grams": ov["n_new_ngrams"], "n_prior_files": ov["n_checked_files"], "overlapping_files": 0}
        path.write_text(json.dumps(g, indent=1) + "\n", encoding="utf-8")
    return val


def freeze(val: dict) -> None:
    files = [H4, H5, H5_DEV, GOLD, P / "warm_boundaries_v1.json",
             ROOT / "scripts/shame_axis/track8c_common.py", ROOT / "scripts/shame_axis/track7c_common.py",
             ROOT / "scripts/shame_axis/track8c_ndif.py", ROOT / "scripts/shame_axis/track8c_analyze.py",
             ROOT / "research/shame-axis/notes/phase8_track8c_prereg.md"]
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "track": "Phase 8 Track 8C", "frozen_before_sealed_compute": True,
        "artifacts": {str(f.relative_to(ROOT)): c.sha256_file(f) for f in files},
        "validation": val,
    }, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    v = build()
    print(json.dumps(v, indent=1))
    if "--freeze" in sys.argv:
        freeze(v)
        print("frozen ->", MANIFEST)
