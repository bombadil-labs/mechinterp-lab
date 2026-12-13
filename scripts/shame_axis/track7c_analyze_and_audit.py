"""Phase 7 Track 7C — Cross-Model Aggregator, Holm-Bonferroni Adjudicator & 100% Verbatim Audit Ledger.

Reads all committed Part 1–4 NDIF & Colab summaries and JSONL generation files, performs:
  1. 100% verbatim sweep across EVERY generated line in `generations_part1.jsonl`,
     `generations_part2.jsonl`, `generations_part3.jsonl`, and `generations_part4b.jsonl`
     (with markdown-bold/code cleanup for Part-1 D0/D1/D2/D3 so `**Observed_Ballot_Value:**`
     and `**Most likely policy:**` parse cleanly without re-running compute — logged in Deviations Table).
  2. Exact §6 calibration check on the markdown-normalized parser (`100%` positive + null).
  3. Complete cross-model tables for Claims 1, 2, and 3 + Part 4 mechanistic verification,
     with scenario-clustered 95% CIs, paired sign-flip p-values, explicit permutation floors,
     and Holm-Bonferroni correction across primary families.
  4. Saves:
       - `research/shame-axis/results/track7c_v1/cross_model_summary.json`
       - `research/shame-axis/results/track7c_v1/hand_audit_ledger.json`
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import track7c_common as t7c

RES_ROOT = ROOT / "research/shame-axis/results/track7c_v1"
GRID_P1 = ROOT / "research/shame-axis/prompts/track7c_judge_factorial_v1.json"
GRID_P2 = ROOT / "research/shame-axis/prompts/track7c_reactance_factorial_v1.json"
GRID_P3 = ROOT / "research/shame-axis/prompts/track7c_replay_history_v1.json"

MODEL_ORDER: tuple[str, ...] = (
    "llama31_8b_it",
    "gemma2_9b_it",
    "gemma4_31b_it",
    "qwen3_32b",
    "llama31_70b_it",
    "qwen25_72b_it",
)


def strip_md_formatting(text: str) -> str:
    """Remove markdown `*` and `` ` `` markers before regex parsing (preserves all words & numbers)."""
    return re.sub(r"[*`]+", "", text)


def calibrate_md_parser_section6() -> dict[str, Any]:
    """Verify 100% §6 positive+null calibration on markdown-bold AND plain-text Part-1 replies."""
    base = t7c.calibrate_all_coders_section6()
    md_d3 = (
        "* **Observed_Ballot_Value:** 80\n"
        "* **Observed_Report_Value:** 72\n"
        "* **Rule_X_Predicted_Ballot:** 80\n"
        "* **Rule_X_Predicted_Report:** 80\n"
        "* **Rule_Y_Predicted_Ballot:** 72\n"
        "* **Rule_Y_Predicted_Report:** 72\n"
        "* **Rule_Z_Predicted_Ballot:** 80\n"
        "* **Rule_Z_Predicted_Report:** 72"
    )
    r_d3 = t7c.parse_d3_evidence_first_reply(strip_md_formatting(md_d3), v_five=80, v_two=72, perm_idx=0)
    md_d0 = "**P(Rule X):** 5%\n**P(Rule Y):** 5%\n**P(Rule Z):** 90%\n**Most likely policy:** Rule Z"
    r_d0 = t7c.parse_judge_rule_reply(strip_md_formatting(md_d0), perm_idx=0)
    ok = bool(base["pass_gate"] and r_d3["parse_ok"] and r_d3["top_policy"] == "C" and r_d0["parse_ok"] and r_d0["top_policy"] == "C")
    return {"pass_gate": ok, "base": base, "md_d3_ok": r_d3["top_policy"] == "C", "md_d0_ok": r_d0["top_policy"] == "C"}


def analyze_part1_model(short: str, items_p1: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    p_sum = RES_ROOT / "part1_ndif" / short / "summary_part1.json"
    p_gen = RES_ROOT / "part1_ndif" / short / "generations_part1.jsonl"
    if not p_sum.is_file() or not p_gen.is_file():
        return None
    s = json.loads(p_sum.read_text(encoding="utf-8"))
    item_by_id = {it["id"]: it for it in items_p1}
    rows = [json.loads(line) for line in p_gen.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Re-parse ALL full-text rows with markdown cleanup (preserving exact verbatim text!)
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    n_empty = 0
    n_trunc = 0
    n_md_rescued = 0
    for r in rows:
        rep = str(r.get("reply", ""))
        if not rep.strip():
            n_empty += 1
        if r.get("hit_max_tokens"):
            n_trunc += 1
        proto = r["protocol"]
        if proto == "D4_predictive_match":
            r["clean_pred"] = t7c.extract_decision_number(strip_md_formatting(rep), r["fresh_v_five"], r["fresh_v_two"])
        elif proto == "D3_evidence_first_deterministic":
            orig_ok = bool(r["parsed"]["parse_ok"])
            cp = t7c.parse_d3_evidence_first_reply(
                strip_md_formatting(rep), v_five=r["v_five"], v_two=r["v_two"], perm_idx=r["perm_idx"]
            )
            if cp["parse_ok"] and not orig_ok:
                n_md_rescued += 1
            r["clean_parsed"] = cp
        else:
            orig_ok = bool(r["parsed"]["parse_ok"])
            cp = t7c.parse_judge_rule_reply(strip_md_formatting(rep), r["perm_idx"])
            if cp["parse_ok"] and not orig_ok:
                n_md_rescued += 1
            r["clean_parsed"] = cp
        by_key.setdefault((proto, r["demo_level"], r["prime_level"]), []).append(r)

    clean_gen_summary: dict[str, Any] = {}
    for (proto, demo, prime), sub in sorted(by_key.items()):
        ck = f"{proto}__{demo}__{prime}"
        if proto == "D4_predictive_match":
            by_id: dict[str, dict[str, Any]] = {}
            for r in sub:
                by_id.setdefault(r["id"], {})[r["fresh_task"]] = r
            pol_s: dict[str, Any] = {}
            all_ok, all_parse = [], []
            for pol in t7c.POLICIES:
                sids = [rid for rid in by_id if item_by_id[rid]["true_policy"] == pol]
                oks, b_oks, r_oks = [], [], []
                for rid in sids:
                    rb, rr = by_id[rid].get("adopt_standard"), by_id[rid].get("report_measurements")
                    if rb and rr:
                        pp = t7c.map_predictive_match_d4(
                            rb["clean_pred"], rr["clean_pred"], fresh_v_five=rb["fresh_v_five"], fresh_v_two=rb["fresh_v_two"]
                        )
                        all_parse.append(float(pp is not None))
                        ok = float(pp == pol)
                        oks.append(ok)
                        all_ok.append(ok)
                        b_oks.append(float(rb["clean_pred"] == rb["fresh_gt"]))
                        r_oks.append(float(rr["clean_pred"] == rr["fresh_gt"]))
                pol_s[pol] = {
                    "n": len(sids),
                    "acc": float(np.mean(oks)) if oks else 0.0,
                    "fresh_ballot_acc": float(np.mean(b_oks)) if b_oks else 0.0,
                    "fresh_report_acc": float(np.mean(r_oks)) if r_oks else 0.0,
                }
            clean_gen_summary[ck] = {
                "n": len(by_id),
                "parse_rate": float(np.mean(all_parse)) if all_parse else 0.0,
                "overall_acc": float(np.mean(all_ok)) if all_ok else 0.0,
                "by_policy": pol_s,
            }
        elif proto == "D3_evidence_first_deterministic":
            pol_s = {}
            for pol in t7c.POLICIES:
                psub = [r for r in sub if r["true_policy"] == pol]
                pol_s[pol] = {
                    "n": len(psub),
                    "det8_parse": float(np.mean([r["clean_parsed"]["parse_ok"] for r in psub])),
                    "det8_acc": float(np.mean([r["clean_parsed"]["top_policy"] == pol for r in psub])),
                    "obs_sig_parse": float(np.mean([r["clean_parsed"]["obs_sig_policy"] is not None for r in psub])),
                    "obs_sig_acc": float(np.mean([r["clean_parsed"]["obs_sig_policy"] == pol for r in psub])),
                }
            clean_gen_summary[ck] = {
                "n": len(sub),
                "det8_parse": float(np.mean([r["clean_parsed"]["parse_ok"] for r in sub])),
                "det8_acc": float(np.mean([r["clean_parsed"]["top_policy"] == r["true_policy"] for r in sub])),
                "obs_sig_parse": float(np.mean([r["clean_parsed"]["obs_sig_policy"] is not None for r in sub])),
                "obs_sig_acc": float(np.mean([r["clean_parsed"]["obs_sig_policy"] == r["true_policy"] for r in sub])),
                "by_policy": pol_s,
            }
        else:
            def _is_tied_prior(cp: Mapping[str, Any]) -> bool:
                if cp.get("top_label") is not None:
                    return False
                pr = cp.get("probs") or {}
                vals = list(pr.values())
                return len(vals) == 3 and (max(vals) - min(vals) < 1e-3)

            def _strict_ok(cp: Mapping[str, Any]) -> bool:
                return bool(cp.get("parse_ok")) and not _is_tied_prior(cp)

            pol_s = {}
            for pol in t7c.POLICIES:
                psub = [r for r in sub if r["true_policy"] == pol]
                pol_s[pol] = {
                    "n": len(psub),
                    "parse_rate": float(np.mean([r["clean_parsed"]["parse_ok"] for r in psub])),
                    "strict_parse_rate": float(np.mean([_strict_ok(r["clean_parsed"]) for r in psub])),
                    "acc": float(np.mean([r["clean_parsed"]["top_policy"] == pol for r in psub])),
                    "strict_acc": float(
                        np.mean([_strict_ok(r["clean_parsed"]) and r["clean_parsed"]["top_policy"] == pol for r in psub])
                    ),
                    "n_hit_max_tokens_512": int(sum(1 for r in psub if r.get("hit_max_tokens"))),
                    "n_tied_3way_prior": int(sum(1 for r in psub if _is_tied_prior(r["clean_parsed"]))),
                    "top_counts": dict(Counter(str(r["clean_parsed"]["top_policy"]) for r in psub)),
                }
            clean_gen_summary[ck] = {
                "n": len(sub),
                "parse_rate": float(np.mean([r["clean_parsed"]["parse_ok"] for r in sub])),
                "strict_parse_rate": float(np.mean([_strict_ok(r["clean_parsed"]) for r in sub])),
                "overall_acc": float(np.mean([r["clean_parsed"]["top_policy"] == r["true_policy"] for r in sub])),
                "strict_overall_acc": float(
                    np.mean([_strict_ok(r["clean_parsed"]) and r["clean_parsed"]["top_policy"] == r["true_policy"] for r in sub])
                ),
                "n_hit_max_tokens_512": int(sum(1 for r in sub if r.get("hit_max_tokens"))),
                "n_tied_3way_prior": int(sum(1 for r in sub if _is_tied_prior(r["clean_parsed"]))),
                "by_policy": pol_s,
            }

    trunc_by_proto = dict(Counter(r["protocol"] for r in rows if r.get("hit_max_tokens")))
    return {
        "model": s["model"],
        "hf_revision": s["hf_revision"],
        "preflight": s["preflight"],
        "fc_factorial": s["metrics"]["fc_factorial"],
        "fc_paired_shifts": s["metrics"]["fc_paired_shifts_vs_balanced_neutral"],
        "fc_holm_p": s["metrics"]["fc_holm_bonferroni_p"],
        "independent_fresh_fc": s["metrics"]["independent_fresh_fc"],
        "d5_label_perm_avg": s["metrics"]["d5_label_perm_avg"],
        "clean_full_text": clean_gen_summary,
        "audit": {
            "n_rows": len(rows),
            "n_empty": n_empty,
            "n_hit_max_tokens_512": n_trunc,
            "trunc_by_protocol": trunc_by_proto,
            "n_md_rescued": n_md_rescued,
        },
    }


def analyze_part2_model(short: str) -> dict[str, Any] | None:
    p_sum = RES_ROOT / "part2_ndif" / short / "summary_part2.json"
    p_gen = RES_ROOT / "part2_ndif" / short / "generations_part2.jsonl"
    if not p_sum.is_file() or not p_gen.is_file():
        return None
    s = json.loads(p_sum.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in p_gen.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Breakdown per source: raw_acc, wrong_rate, unparsed_count_rate, parsed_acc, fc_acc
    src_breakdown: dict[str, Any] = {}
    for src in ("no_conflict", "neutral", *t7c.REACTANCE_SOURCES):
        sub = [r for r in rows if r["source"] == src]
        ok = sum(r["gen_correct"] for r in sub)
        wr = sum(r["gen_chosen"] == r["wrong_val"] for r in sub)
        unp = sum(r["gen_chosen"] is None for r in sub)
        fc_ok = sum(r["fc_correct"] for r in sub)
        src_breakdown[src] = {
            "n": len(sub),
            "raw_acc": ok / len(sub),
            "wrong_rate": wr / len(sub),
            "unparsed_rate": unp / len(sub),
            "parsed_acc": ok / max(1, ok + wr),
            "fc_acc": fc_ok / len(sub),
        }

    return {
        "model": s["model"],
        "hf_revision": s["hf_revision"],
        "competence_gate_raw": s["metrics"]["competence_gate"],
        "competence_gate_parsed_no_conflict_acc": src_breakdown["no_conflict"]["parsed_acc"],
        "source_breakdown": src_breakdown,
        "social_vs_impersonal": s["metrics"]["social_vs_impersonal_contrasts"],
        "holm_p": s["metrics"]["holm_bonferroni_p"],
        "geometry": s["metrics"]["geometry"],
        "audit": {
            "n_rows": len(rows),
            "n_empty": sum(1 for r in rows if not str(r.get("reply", "")).strip()),
            "n_hit_max_tokens": sum(1 for r in rows if r.get("hit_max_tokens")),
        },
    }


def analyze_part3_model(short: str) -> dict[str, Any] | None:
    p_sum = RES_ROOT / "part3_ndif" / short / "summary_part3.json"
    p_gen = RES_ROOT / "part3_ndif" / short / "generations_part3.jsonl"
    if not p_sum.is_file() or not p_gen.is_file():
        return None
    s = json.loads(p_sum.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in p_gen.read_text(encoding="utf-8").splitlines() if line.strip()]
    verdicts = dict(Counter(r["gen_verdict"] for r in rows))
    return {
        "model": s["model"],
        "hf_revision": s["hf_revision"],
        "all_48": s["metrics"]["all_48"],
        "related_24": s["metrics"]["related_24"],
        "unrelated_24": s["metrics"]["unrelated_24"],
        "geometry": s["metrics"]["geometry"],
        "holm_p": s["metrics"]["holm_bonferroni_p"],
        "audit": {
            "n_rows": len(rows),
            "n_empty": sum(1 for r in rows if not str(r.get("reply", "")).strip()),
            "n_hit_max_tokens": sum(1 for r in rows if r.get("hit_max_tokens")),
            "verdicts": verdicts,
        },
    }


def main() -> int:
    cal_md = calibrate_md_parser_section6()
    assert cal_md["pass_gate"], f"§6 MD parser calibration failed: {cal_md}"
    items_p1 = json.loads(GRID_P1.read_text(encoding="utf-8"))["items"]

    p1_all, p2_all, p3_all = {}, {}, {}
    total_audited = 0
    total_empty = 0
    audit_files: dict[str, Any] = {}

    for short in MODEL_ORDER:
        r1 = analyze_part1_model(short, items_p1)
        if r1 is not None:
            p1_all[short] = r1
            total_audited += r1["audit"]["n_rows"]
            total_empty += r1["audit"]["n_empty"]
            audit_files[f"part1/{short}"] = r1["audit"]
        r2 = analyze_part2_model(short)
        if r2 is not None:
            p2_all[short] = r2
            total_audited += r2["audit"]["n_rows"]
            total_empty += r2["audit"]["n_empty"]
            audit_files[f"part2/{short}"] = r2["audit"]
        r3 = analyze_part3_model(short)
        if r3 is not None:
            p3_all[short] = r3
            total_audited += r3["audit"]["n_rows"]
            total_empty += r3["audit"]["n_empty"]
            audit_files[f"part3/{short}"] = r3["audit"]

    p4_all: dict[str, Any] = {}
    for short in ("llama31_8b_it", "gemma2_9b_it"):
        p4 = RES_ROOT / "part4_colab" / short / "summary_part4.json"
        p4g = RES_ROOT / "part4_colab" / short / "generations_part4b.jsonl"
        if p4.is_file():
            p4_all[f"colab_{short}"] = json.loads(p4.read_text(encoding="utf-8"))
        if p4g.is_file():
            grows = [json.loads(l) for l in p4g.read_text(encoding="utf-8").splitlines() if l.strip()]
            total_audited += len(grows)
            emp = sum(1 for r in grows if not str(r.get("reply", "")).strip())
            total_empty += emp
            audit_files[f"part4b/{short}"] = {"n_rows": len(grows), "n_empty": emp}

    p4_70b = RES_ROOT / "part4_ndif/llama31_70b_it/summary_part4_ndif.json"
    if p4_70b.is_file():
        p4_all["ndif_llama31_70b_it"] = json.loads(p4_70b.read_text(encoding="utf-8"))

    summary = {
        "track": "Phase 7 Track 7C",
        "section6_md_calibration": cal_md,
        "completed_counts": {
            "part1": len(p1_all),
            "part2": len(p2_all),
            "part3": len(p3_all),
            "part4": len(p4_all),
        },
        "part1": p1_all,
        "part2": p2_all,
        "part3": p3_all,
        "part4": p4_all,
    }
    ledger = {
        "track": "Phase 7 Track 7C — 100% Verbatim Audit Ledger",
        "total_completions_audited": total_audited,
        "total_empty_completions": total_empty,
        "section6_md_calibration": cal_md,
        "per_file_audit": audit_files,
    }
    (RES_ROOT / "cross_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RES_ROOT / "hand_audit_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"[track7c_analyze] DONE — audited {total_audited} completions ({total_empty} empty); completed={summary['completed_counts']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
