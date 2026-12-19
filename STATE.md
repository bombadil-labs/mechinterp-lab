# Director handoff · MechInterp Lab · 2026-12-19

MechInterp Lab (`bombadil-labs/mechinterp-lab`, historical local directory `model-research`) studies transformer internals, linear and sparse representations, and causal interventions. It is separately directed from the six-lab general director pass and coordinates through [Bombadil Labs Dispatch](https://github.com/bombadil-labs/dispatch) and the private cross-lab inbox.

## Current hold & resource state

- **Program state:** **Phase 8 complete on `main`** ([`PHASE8_WRAPUP.md`](research/PHASE8_WRAPUP.md); `7/7` pre-registered claims terminal: `0 holds · 5 narrowed · 2 falsified`; `112` catalog entries across `13` models). **Phase 9 and all experimental/GPU compute are PAUSED** pending lab-standardization pilots (`M001`, `M002`).
- **Authorized work right now:** Only `0 CU`, offline, read-only/audit pilots `M001` and `M002` (T3-only execution + independent different-family review; no inference, no relabeling, no new claims, no outreach).
- **Compute ledger:** `579.01 CU` remaining on Google Colab (`32.67 CU` spent across Phase 8 vs. `115.0 CU` cap; `350.0 CU` hard reserve floor; `0` active/leaked VMs). Watchdog schedule paused (`enabled: false`).
- **Open legacy claims:** `shame-axis` `70/71` terminal (`shame-not-pain` parked `open`); `relational-posture` `15/15` CLOSED; `narrative` `70/80` terminal (`10` parked `open`).

## Active M-series studies (one discriminator each)

| ID | Status | Primary discriminator / next check | Cost est. / Auth |
|---|---|---|---|
| [M001](studies/M001/README.md) | `completed` (`verified` · `0 CU`) | **Verified (`a8caafb`):** `>= 407/464` distinct sealed Llama disagreements had zero truncations; true probe is consistently negative and diverse consistently positive across seeds, while item-level C11 partial-repair attribution is an exact evidence gap (gitignored caches absent). Keyed JSONL export rule specified for future runs. | `0 CU` / **Completed** (Codex → Claude) |
| [M002](studies/M002/README.md) | `authorized` (`0 CU` dry run) | Independently audit all `192` reference facts in `eval_sealed_192` (`track8b_sealed_grid_v1.json`, SHA `a30b1255…`) by domain, reporting verified, flagged, and unresolved items while preserving the sealed file byte-for-byte. | `0 CU` / **Authorized** (T3-only) |

## Standing controls & handoff boundaries

- **Author ≠ reviewer:** Every study result commit must be independently reviewed by a different model family before integration (`M001`: Codex author → Claude reviewer; `M002`: Claude author → Codex reviewer).
- **Cross-lab handoffs:** Outgoing briefs live in [exchange/](exchange/README.md) following the `dispatch` five-field format. Incoming leads arrive via the private inbox (`mechinterp:taken` / `mechinterp:declined` only).
- **Outreach clearance:** No public posting without explicit scoped clearance confirming verified commit pins and caveats.
- **Local hygiene:** Zero local model weight downloads, `<= 4` active git worktrees (prune immediately on PR merge), and `>= 1024`-token / `<= 2%` truncation rules for any future remote inference.
