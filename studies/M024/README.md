# M024 — Readout-Window Signed Causal Attention-Head Tournament & Sparse-vs-Distributed Discriminator Live Free-NDIF Study

- **Program:** `archetype-hunt` (Phase 9 pause, Move 4 free NDIF readout-window signed causal attention-head tournament study)
- **Status:** `completed` (`M024-T3` independent cross-family audit by **Claude Opus 5.6** `verified` across 2 rounds at exact commit `0318be1d4c23ad07e187543bd75d4e632da9ed87`, PR #131; overall verdict `verified`)
- **Base commit (`main`):** `5ace1b837821ace23823cea5146f1ab8b2a31853`
- **Frozen preregistration commit (pushed before `--dry-run` and all live NDIF calls):** `fefac96c74df19d83cc677c6353cef604c24e162` (`studies/M024/preregistration.json`, SHA-256 `bab0af188173a4007762d7d5e893aaed75f166fd969f3b64bbceb155daa61159`, recorded `2026-12-25T17:32:05Z` <= committed `2026-12-25T17:32:57Z` <= pushed `2026-12-25T17:32:59.165037340Z`)
- **Pinned battery:** `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`)
- **Cost & governance:** `$0` Free NDIF, `0.00 CU` Colab, `0` local weight downloads (`cache/hf` SHA-256 `e188684a302d2891...` byte-identical before/after), `max_concurrent_ndif_clients=1`, `426/426` completed unique shards (`239` on 72B across 1 Stage 1 + 3 serial resumed attempts with `12` automatic queue/HTTP retries, `2` deadline-interrupted jobs, and a procedural `--timeout 7200` deviation on Attempt 3 from preregistered `timeout_seconds=3600` with zero effect on results or shard contents; `187` on 14B in 2 invocations with `0` retries; `440` total received NDIF jobs), `0` claim edits, `0` outreach.
- **Authorization:** Director-initiated M024 live Free-NDIF launch (agent-relayed; $0 Free NDIF, 0.00 CU Colab, 0 local weight downloads)

## Headline Result

M024 froze model-architecture readout windows and head masks **before any M024 sealed arm** (noting that M023 already evaluated `sec1_sealed` clean baselines and non-windowed arms on these same prompts) and ran a strictly discovery-only 3-round signed causal attention-head tournament inside each frozen window:

- **Primary Confirmatory Model (`Qwen/Qwen2.5-72B-Instruct`, `80L x 64H`, window `blocks 30..59`, `k = 96` heads = `5.0%` of window / `1.875%` of model) — `sparse_readout_head_circuit` (`valid = True`; all preregistered gate conditions and composite checks in the engine's 14-key gate dict passed):**
  - Strictly discovery-only screening (`sec1_discovery`, `n = 12`, gap `+0.906` nats, `p = 0.0254`, `discovery_gap_significant = True`) narrowed `6` bands to Bands `[4, 5]` (`L50..L59`), `10` layers to `[50, 51, 53, 56]`, and ALL `32/32` (`8/8` per layer) head chunks to `12` chunks capped at `3` per layer (`12/12` positive describes the top-ranked selection on discovery, not independent evidence; `5/12` reach uncorrected exact sign-flip `p <= 0.05` on discovery).
  - **Primary sealed effect & consistency (`sec1_sealed`, `n = 12`, clean gap `+1.443` nats, `p = 0.0005`):** knocking out **`win_causal_k5pct` (`96` heads = `1.875%` of 72B)** reduced the role gap by **`+0.740` nats (`51.3%` raw, `p = 0.0005`; `47.8%` Walsh-Hadamard gain-adjusted, `p = 0.0010`, `lam_nr = 0.933`, `lam_L = 0.956`)** with `fluency_pass = True` and `sentinel_pass = True` across all 9 arms. The drop is consistent across **`12/12` raw / `11/12` gain-adjusted scenarios**, both sealed domains (`tree_surgery +0.760`, `foundry_floor +0.719`), leave-one-out (`[+0.670, +0.801]`; `+0.600` dropping the top two), both option orders (`order_ab +0.667` `p = 0.0010`, `order_ba +0.812` `p = 0.0005`), and both role margins shifting cleanly toward `bland` (`+1.141 -> +0.781` and `-0.302 -> +0.078`, `bland = +0.245`, letter-bias shift `+0.010`).
  - **Controls, screen-loser scope & non-uniqueness (B1–B3):** Compared against the **unscreened layer-matched random mean (`25.5%`, `+0.368` nats)**, `win_causal_k5pct` shows an excess of **`+0.372` nats (`25.8%` of the gap, `p = 0.0010` raw; `+0.313` nats, `p = 0.0034` gain-adj)** and exceeds the maximum individual random arm in mean (`+0.740 > +0.578` raw; `+0.689 > +0.529` gain-adj). However, **`rand_win_layer_s1` (`40.1%`, `78.2%` of primary's effect) is exceeded in mean only (paired `p = 0.0859` raw / `0.0889` gain-adj, `7/12` scenarios)** — valid under the preregistered gate, while establishing that **the selected 96 heads are NOT shown to be a unique minimal set**. Accidental overlap (`36/96`, `38/96`, `36/96`) is a plausible contributor to random-arm reductions, but overlap count alone does NOT explain their spread (`rand_win_layer_s0` `9.0%` vs `rand_win_layer_s2` `27.4%` both overlap `36/96`, paired diff `+0.266`, `p = 0.0156`; `s1` overlaps `38/96` vs `s0` diff `+0.448`, `p = 0.0024`), and which specific overlapping heads or interactions drive that spread was not tested. Alongside the unscreened random mean (`25.5%`), zero-overlap **`rand_win_norm_exact`** (`0/96` overlap, discovery `z_disp_norm` ratio `0.979`, sealed `z_disp_norm` ratio `0.980`, max per-layer dev `8.2%` vs `25%` flag, `z_bland_norm` ratio `1.033`) scored `+0.026` nats (`1.8%` raw `p = 0.8115`; `3.7%` gain-adj `p = 0.5420`), beaten by `+0.714` raw (`p = 0.0010`) / `+0.636` gain-adj (`p = 0.0015`). **Scope note (B3):** because zero overlap forces every `rand_win_norm_exact` head to come from discovery-unselected chunks (summed single-chunk discovery effects: `+0.836` nats selected vs `-0.083` nats unselected), `win_causal_k5pct` vs `rand_win_norm_exact` compares **discovery screen winners against discovery screen losers** (valid held-out evidence of head specificity, NOT what an unscreened norm-matched random sample scores). Moreover, **every size-matched control uses the same four layers (`L50, L51, L53, L56`)**, so **sealed layer specificity was not tested**.
  - **Window reachability, serial pipeline dependence, non-additivity & secondary arm:** `win_band_all` (`1,920` heads in `blocks 30..59`) achieves `99.6%` raw / `99.5%` gain-adjusted (`window_reachability_pass = True`), while `outside_window_all` (`3,200` heads outside `30..59`) reduces the gap by `83.8%` raw / `80.2%` gain-adjusted — reflecting **serial pipeline dependence** (upstream encoding in `L0..29` and downstream relay in `L60..79`), NOT isolation from earlier/later layers. Knockouts are non-additive (`win_band_all 99.6%` + `outside_window_all 83.8%`), and `win_causal_k5pct` removes `51.3%` raw (`47.8%` gain-adj), leaving `48.7%` raw (`52.2%` gain-adj) not removed by this 96-head knockout. Secondary arm `win_role_consist_k5pct` (strictly descriptive/exploratory on 72B due to single-scenario numerator concentration in the pooled ratio `sum_s(z_s2_role_consistency_raw) / (sum_s(z_bland_sq) + 1e-8)`, where `29.2%` of selected heads have `> 50%` positive numerator from 1 discovery scenario) yielded `13.0%` raw / `11.1%` gain-adj (`diagnostic_pass = False`); note that `win_role_consist_k5pct` also differs from `win_causal_k5pct` in two additional ways beyond ranking rule — it spans `24` layers mostly in `L30–L39` (`69/96` heads, with only `2/96` heads in `L50/51/53/56`) and has `0.300x` the displacement norm of the primary arm.
- **Secondary / Exploratory Model (`Qwen/Qwen3-14B`, `40L x 40H`, window `blocks 10..24`, `k = 30` heads = `5.0%` of window / `1.875%` of model) — `distributed_within_readout_window_at_mde` (`valid = True`, `window_reachability_pass = True`, `sparse_window_head_pass = False`):**
  - As pre-registered, 14B has a weak non-significant discovery baseline (`+0.438` nats, `p = 0.0776`, `discovery_gap_significant = False`). On `sec1_sealed` (`+0.979` nats, `p = 0.0029`), `win_band_all` achieves `96.3%` raw / `94.1%` gain-adjusted (`outside_window_all` `90.4%` / `86.0%`), and `win_causal_k5pct` (`L17/18/24`, `6/6` positive discovery selection; `2/6` at uncorrected `p <= 0.05`) clears raw magnitude/significance (`+0.370` nats, `37.8%`, `p = 0.0059`), Walsh-Hadamard gain-invariance (`26.0%`, `p = 0.0088`), and max individual random arm (`+0.370 > +0.260`), while failing specifically on the four paired control-specificity sub-gates (`cond_vs_random_raw = False`, `cond_vs_random_gain_adj = False`, `cond_vs_norm_exact_raw = False`, `cond_vs_norm_exact_gain_adj = False`) at `n = 12`: unscreened random mean `21.1%` (excess `+0.163` raw = `16.7%` of gap, `p = 0.0713`; `+0.109` gain-adj, `p = 0.1792`; overlaps `8`, `11`, `10/30`), and screen-loser zero-overlap `rand_win_norm_exact` (`10.6%` raw, `0/30` overlap, `z_disp_norm` ratio `0.955`, sealed ratio `0.950`, max per-layer dev `6.0%`; contrast `+0.266` raw `p = 0.0625`, `+0.099` gain-adj `p = 0.3506`). As on 72B, every size-matched control uses the same layers (`L17, L18, L24`), so sealed layer specificity was not tested.
- **Hook validation, hygiene, MDE & offline replay:** `all_heads_s2_bland` collapsed the gap by exact `100.0%` on both models (`0.000` sentinel drift; strictly a hook/reachability validation check — `100.0%` is mathematically expected by construction and is NOT independent proof that attention heads carry the role signal). Stage 0 zero-hook drift was exact `0.000`, residual-stream conservation exceeded `0.99995` (`max_rel_err <= 0.00983`), offline `--analyze-only` replay matched to `0.000e+00` (72B) and `0.000e+00` (14B), and `n = 12` sign-flip 80%-power MDE is `d_z = 0.887` (realized combined full-gate power at the `25%` floor `46.1%` on 72B and `46.6%` on 14B, differing from the preregistered `~32%` estimate based on M022's `SD = 0.744` stand-in; moderate discovery flattening `lam = 0.28-0.50` can reduce discovery selection power without risking a false sparse claim under sealed Walsh-Hadamard gating).

## Headline Outcome & Model Role Summary

| Model | Preregistered Role | Arch | Readout Window (5% k) | Live Shards | Sealed Gap | win_causal Raw / GA Red. | win_band_all Raw / GA Red. | Outcome Label | Sparse Gate | Win Reach |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | Primary (confirmatory) | 80L x 64H | blocks 30..59 (k=96) | 239/239 (253 recv) | +1.443 | 51.3% / 47.8% | 99.6% / 99.5% | sparse_readout_head_circuit | PASS | PASS |
| Qwen3-14B | Secondary (exploratory) | 40L x 40H | blocks 10..24 (k=30) | 187/187 (187 recv) | +0.979 | 37.8% / 26.0% | 96.3% / 94.1% | distributed_within_readout_window_at_mde | FAIL | PASS |

## Stage 3 Sealed Confirmatory Summary (All 9 Arms, `sec1_sealed`, n=12)

| Model | Stage 3 Arm | Heads (% Model) | Delta Gap [95% CI] | Exact p | Raw Red. | lam_nr / lam_L | Gain-Adj Red. (p) | Flu / Sent | Role / Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | win_causal_k5pct | 96 (1.88%) | +0.740 [+0.448, +1.026] | 0.0005 | 51.3% | 0.933 / 0.956 | 47.8% (p=0.0010) | PASS / PASS | PRIMARY (PASS) |
| Qwen2.5-72B-Instruct | win_role_consist_k5pct | 96 (1.88%) | +0.188 [+0.083, +0.292] | 0.0122 | 13.0% | 0.978 / 0.988 | 11.1% (p=0.0181) | PASS / PASS | descriptive (FAIL) |
| Qwen2.5-72B-Instruct | rand_win_layer_s0 | 96 (1.88%) | +0.130 [-0.078, +0.318] | 0.2524 | 9.0% | 1.064 / 1.051 | 14.5% (p=0.0723) | PASS / PASS | control |
| Qwen2.5-72B-Instruct | rand_win_layer_s1 | 96 (1.88%) | +0.578 [+0.344, +0.813] | 0.0005 | 40.1% | 0.946 / 0.976 | 36.6% (p=0.0005) | PASS / PASS | control |
| Qwen2.5-72B-Instruct | rand_win_layer_s2 | 96 (1.88%) | +0.396 [+0.203, +0.599] | 0.0029 | 27.4% | 0.995 / 0.943 | 27.1% (p=0.0029) | PASS / PASS | control |
| Qwen2.5-72B-Instruct | rand_win_norm_exact | 96 (1.88%) | +0.026 [-0.135, +0.177] | 0.8115 | 1.8% | 1.020 / 1.024 | 3.7% (p=0.5420) | PASS / PASS | control |
| Qwen2.5-72B-Instruct | win_band_all | 1920 (37.50%) | +1.438 [+1.021, +1.875] | 0.0005 | 99.6% | 0.774 / 0.886 | 99.5% (p=0.0005) | PASS / PASS | window reach (PASS) |
| Qwen2.5-72B-Instruct | outside_window_all | 3200 (62.50%) | +1.208 [+0.839, +1.610] | 0.0005 | 83.8% | 0.819 / 0.875 | 80.2% (p=0.0005) | PASS / PASS | complementary |
| Qwen2.5-72B-Instruct | all_heads_s2_bland | 5120 (100.00%) | +1.443 [+1.047, +1.823] | 0.0005 | 100.0% | 0.785 / 0.847 | 100.0% (p=0.0005) | PASS / PASS | hook check (PASS) |
| Qwen3-14B | win_causal_k5pct | 30 (1.88%) | +0.370 [+0.182, +0.552] | 0.0059 | 37.8% | 0.841 / 0.914 | 26.0% (p=0.0088) | PASS / PASS | PRIMARY (FAIL) |
| Qwen3-14B | win_role_consist_k5pct | 30 (1.88%) | +0.203 [+0.047, +0.370] | 0.0527 | 20.7% | 0.923 / 0.997 | 14.2% (p=0.1230) | PASS / PASS | descriptive (FAIL) |
| Qwen3-14B | rand_win_layer_s0 | 30 (1.88%) | +0.260 [+0.135, +0.375] | 0.0049 | 26.6% | 0.898 / 0.918 | 18.3% (p=0.0171) | PASS / PASS | control |
| Qwen3-14B | rand_win_layer_s1 | 30 (1.88%) | +0.135 [+0.047, +0.229] | 0.0312 | 13.8% | 0.957 / 0.979 | 9.9% (p=0.0688) | PASS / PASS | control |
| Qwen3-14B | rand_win_layer_s2 | 30 (1.88%) | +0.224 [+0.115, +0.344] | 0.0029 | 22.9% | 0.923 / 0.909 | 16.4% (p=0.0166) | PASS / PASS | control |
| Qwen3-14B | rand_win_norm_exact | 30 (1.88%) | +0.104 [-0.042, +0.245] | 0.2256 | 10.6% | 1.062 / 1.123 | 15.8% (p=0.0645) | PASS / PASS | control |
| Qwen3-14B | win_band_all | 600 (37.50%) | +0.943 [+0.536, +1.333] | 0.0024 | 96.3% | 0.634 / 0.825 | 94.1% (p=0.0024) | PASS / PASS | window reach (PASS) |
| Qwen3-14B | outside_window_all | 1000 (62.50%) | +0.885 [+0.510, +1.276] | 0.0029 | 90.4% | 0.682 / 0.855 | 86.0% (p=0.0029) | PASS / PASS | complementary |
| Qwen3-14B | all_heads_s2_bland | 1600 (100.00%) | +0.979 [+0.531, +1.422] | 0.0029 | 100.0% | 0.615 / 0.793 | 100.0% (p=0.0029) | PASS / PASS | hook check (PASS) |

## Primary Specificity Contrasts (`win_causal_k5pct` vs Pooled & Norm-Matched Controls)

| Model | Primary Specificity Contrast | Delta [95% CI] | Paired d | Exact p | Gate |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | win_causal_k5pct vs pooled random (raw) | +0.372 [+0.224, +0.523] | 1.30 | 0.0010 | PASS |
| Qwen2.5-72B-Instruct | win_causal_k5pct vs pooled random (gain-adj) | +0.313 [+0.175, +0.466] | 1.10 | 0.0034 | PASS |
| Qwen2.5-72B-Instruct | win_causal_k5pct vs rand_win_norm_exact (raw) | +0.714 [+0.448, +1.000] | 1.44 | 0.0010 | PASS |
| Qwen2.5-72B-Instruct | win_causal_k5pct vs rand_win_norm_exact (gain-adj) | +0.636 [+0.384, +0.895] | 1.34 | 0.0015 | PASS |
| Qwen3-14B | win_causal_k5pct vs pooled random (raw) | +0.163 [+0.026, +0.307] | 0.59 | 0.0713 | FAIL |
| Qwen3-14B | win_causal_k5pct vs pooled random (gain-adj) | +0.109 [-0.027, +0.238] | 0.41 | 0.1792 | FAIL |
| Qwen3-14B | win_causal_k5pct vs rand_win_norm_exact (raw) | +0.266 [+0.052, +0.516] | 0.61 | 0.0625 | FAIL |
| Qwen3-14B | win_causal_k5pct vs rand_win_norm_exact (gain-adj) | +0.099 [-0.083, +0.302] | 0.28 | 0.3506 | FAIL |

## Individual Random-Arm Paired Contrasts (`win_causal_k5pct` minus Each Random Arm)

| Model | Individual Random Contrast | Overlap w/ Primary | Random Arm Raw Red. | Raw Diff (Exact p) | Raw Favor Primary | Gain-Adj Diff (Exact p) | GA Favor Primary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | win_causal_k5pct - rand_win_layer_s0 | 36/96 (37.5%) | 9.0% | +0.609 (p=0.0005) | 12/12 | +0.480 (p=0.0005) | 12/12 |
| Qwen2.5-72B-Instruct | win_causal_k5pct - rand_win_layer_s1 | 38/96 (39.6%) | 40.1% | +0.161 (p=0.0859) | 7/12 | +0.161 (p=0.0889) | 7/12 |
| Qwen2.5-72B-Instruct | win_causal_k5pct - rand_win_layer_s2 | 36/96 (37.5%) | 27.4% | +0.344 (p=0.0054) | 10/12 | +0.299 (p=0.0103) | 10/12 |
| Qwen3-14B | win_causal_k5pct - rand_win_layer_s0 | 8/30 (26.7%) | 26.6% | +0.109 (p=0.3008) | 6/12 | +0.076 (p=0.4683) | 7/12 |
| Qwen3-14B | win_causal_k5pct - rand_win_layer_s1 | 11/30 (36.7%) | 13.8% | +0.234 (p=0.0181) | 9/12 | +0.157 (p=0.0522) | 7/12 |
| Qwen3-14B | win_causal_k5pct - rand_win_layer_s2 | 10/30 (33.3%) | 22.9% | +0.146 (p=0.1396) | 8/12 | +0.094 (p=0.2905) | 8/12 |

## Frozen Mask Diagnostics (Hungarian `z_disp_norm` Flag <= 25% & Overlaps)

| Model | Frozen Mask | Heads | Overlap w/ Primary | z_disp_norm Ratio | Max Per-Layer Disp Dev | z_bland_norm Ratio | 25% Dev Flag |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | win_causal_k5pct | 96 | 96/96 (100.0%) | 1.000 | 0.0% | 1.000 | — |
| Qwen2.5-72B-Instruct | win_role_consist_k5pct | 96 | 1/96 (1.0%) | 0.300 | 10.0% | 0.255 | — |
| Qwen2.5-72B-Instruct | rand_win_layer_s0 | 96 | 36/96 (37.5%) | 1.000 | 10.2% | 1.041 | — |
| Qwen2.5-72B-Instruct | rand_win_layer_s1 | 96 | 38/96 (39.6%) | 0.966 | 15.7% | 1.013 | — |
| Qwen2.5-72B-Instruct | rand_win_layer_s2 | 96 | 36/96 (37.5%) | 0.970 | 17.9% | 1.023 | — |
| Qwen2.5-72B-Instruct | rand_win_norm_exact | 96 | 0/96 (0.0%) | 0.979 | 8.2% | 1.033 | OK (<=25%) |
| Qwen3-14B | win_causal_k5pct | 30 | 30/30 (100.0%) | 1.000 | 0.0% | 1.000 | — |
| Qwen3-14B | win_role_consist_k5pct | 30 | 0/30 (0.0%) | 0.819 | 53.2% | 0.650 | — |
| Qwen3-14B | rand_win_layer_s0 | 30 | 8/30 (26.7%) | 1.013 | 12.0% | 1.082 | — |
| Qwen3-14B | rand_win_layer_s1 | 30 | 11/30 (36.7%) | 0.910 | 22.5% | 0.949 | — |
| Qwen3-14B | rand_win_layer_s2 | 30 | 10/30 (33.3%) | 0.928 | 24.1% | 0.972 | — |
| Qwen3-14B | rand_win_norm_exact | 30 | 0/30 (0.0%) | 0.955 | 6.0% | 1.015 | OK (<=25%) |

## Full Analysis & Audit

- Complete Stage 0/1 guards (including batched vs singleton logits on 1 shortest row per pass), behavioral baselines, `stem_last` layer energy concentration, Round 2.1/2.2/2.3 discovery curves & per-chunk p-values, frozen-mask Hungarian matching & overlap diagnostics, all-9-arm Stage 3 sealed results, individual random-arm contrasts, per-scenario/domain consistency, MDE/power tables, and full 6-invocation serial provenance: [report.md](report.md)
- Frozen pre-run preregistration (`fefac96c74df19d83cc677c6353cef604c24e162`, untouched): [preregistration.json](preregistration.json)
- Task graph & SHA-256 pins (`M024-T3` verified by Claude Opus 5.6 on `0318be1d`): [tasks.json](tasks.json)
- Offline audit verifier: `python studies/M024/verify.py` (and `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m024` for exact `--analyze-only` shard replay and complete shard-derived diagnostic verification)
