# Director handoff · MechInterp Lab · 2026-12-21

MechInterp Lab (`bombadil-labs/mechinterp-lab`, historical local directory `model-research`) studies transformer internals, linear and sparse representations, and causal interventions. It is separately directed from the six-lab general director pass and coordinates through [Bombadil Labs Dispatch](https://github.com/bombadil-labs/dispatch) and the private cross-lab inbox.

## Current hold & resource state

- **Program state:** **Phase 8 complete on `main`** ([`PHASE8_WRAPUP.md`](research/PHASE8_WRAPUP.md); `7/7` pre-registered claims terminal: `0 holds · 5 narrowed · 2 falsified`; `112` catalog entries across `13` models). **`archetype-hunt`** ([`PROGRAM.md`](research/archetype-hunt/PROGRAM.md), `$0` NDIF / `0 CU` Colab) completed and independently verified **`M003`** and **`M004`** (`2/6` claims terminal: `2 falsified · 4 open`). **Phase 9 `shame-axis` Colab GPU training remains PAUSED.**
- **Authorized work right now:** Holding cleanly after `M004` verification (`0.00 CU` Colab spent, `0` active delegates, zero outreach) awaiting direction on `M005` (2×2 conjunctive battery / Base-vs-Instruct / causal patching).
- **Compute ledger:** `579.01 CU` remaining on Google Colab (`32.67 CU` spent across Phase 8 vs. `115.0 CU` cap; `350.0 CU` hard reserve floor; `0` active/leaked VMs). Watchdog schedule paused (`enabled: false`).
- **Open claims:** `archetype-hunt` `2/6` terminal (`2` falsified, `4` open); `shame-axis` `70/71` terminal (`shame-not-pain` parked `open`); `relational-posture` `15/15` CLOSED; `narrative` `70/80` terminal (`10` parked `open`).

## Active M-series studies (one discriminator each)

| ID | Status | Primary discriminator / next check | Cost est. / Auth |
|---|---|---|---|
| [M001](studies/M001/README.md) | `completed` (`verified` · `0 CU`) | **Verified (`a8caafb`):** `>= 407/464` distinct sealed Llama disagreements had zero truncations; true probe is consistently negative and diverse consistently positive across seeds, while item-level C11 partial-repair attribution is an exact evidence gap (gitignored caches absent). Keyed JSONL export rule specified for future runs. | `0 CU` / **Completed** (Codex → Claude) |
| [M002](studies/M002/README.md) | `completed` (`verified` · `0 CU`) | **Verified (`317bff3`):** All `192` `eval_sealed_192` items audited (`169 verified · 1 erroneous · 22 ambiguous · 0 unresolved`; sealed SHA `a30b1255…` untouched). Zero labeled truths inverted; 1 false prompt premise (`p8ev_astronomy_20`, caught by Codex review) and 3 medium/high polarity-risk items (`Yamoussoukro/Abidjan`, `Dodoma/Dar es Salaam`, Spanish `constipado`). | `0 CU` / **Completed** (Claude → Codex, 3 rounds) |
| [M003](studies/M003/README.md) | `completed` (`verified` · `0 CU`) | **Verified (`f085b41`):** Sealed `betrayer_battery_v1.json` (SHA `1a24ac30…`: `24` L1 lexical, `24` L2 canonical, `48` L3 triplets = `144` zero-trope stories across 4 discovery + 4 sealed domains). `77/77` checks pass: word LODO `0.499–0.516`, char LODO `0.503–0.531`, 36-feature structural LR `0.492–0.533`. | `0 CU` / **Completed** (Opus → Codex, 3 rounds) |
| [M004](studies/M004/README.md) | `completed` (`verified` · `$0` NDIF) | **Verified (`0ab0a54`):** `9` complete residual + `7` MLP models (`Qwen2.5` 0.5B→72B, `Llama-3.1-8B` Base/Instruct, `Gemma-4-31B`; `Llama-3.3-70B` discovery-only). Falsified 70B scale-cliff (story separation arrives at `1.5B`: `.9236` vs `.9774` at `72B`) and strict 72B 3-level pre-reg; L1 loyal-ally reversal (`0.0000` in 6/9 models) flags additive `trusted_actor + deliberate_harm` confound. Sharp leads: `Qwen-72B` bare names `.8828` (non-bribe `.9688`, `p=3/1001`) & `Llama-8B Base` 3-level `.9609 / .8906 / .8611`. | `0 CU` / **Completed** (Codex → Claude, 2 rounds) |

## Standing controls & handoff boundaries

- **Author ≠ reviewer:** Every study result commit must be independently reviewed by a different model family before integration (`M001`: Codex author → Claude reviewer; `M002`: Claude author → Codex reviewer).
- **Cross-lab handoffs:** Outgoing briefs live in [exchange/](exchange/README.md) following the `dispatch` five-field format. Incoming leads arrive via the private inbox (`mechinterp:taken` / `mechinterp:declined` only).
- **Outreach clearance:** No public posting without explicit scoped clearance confirming verified commit pins and caveats.
- **Local hygiene:** Zero local model weight downloads, `<= 4` active git worktrees (prune immediately on PR merge), and `>= 1024`-token / `<= 2%` truncation rules for any future remote inference.
