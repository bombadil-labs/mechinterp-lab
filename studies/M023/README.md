# M023 — 72B Role Retrieval: Distributed s1_history Span Routing & Sparse Attention-Head Knockout Live Free-NDIF Study

- **Program:** `archetype-hunt` (Phase 9 pause, Move 3 free NDIF distributed span routing and sparse attention-head knockout study)
- **Status:** `completed` (`M023-T3` independent cross-family audit by **Claude Opus 5.6** `verified` across 3 rounds at exact commit `2f311a2a2558b857943826aa16b48c89e0723d53`, PR #127; overall verdict `verified`)
- **Base commit (PR #126 zero-`.weight` Revision 3 engine on `main`):** `19a2fd9e94eab3fc863ea5b7d79322fc54abfce7`
- **Preregistration v2 commit (pushed before Revision 3 `--dry-run` and live NDIF):** `19c98e38750a24247e13fd4e5e47d048c5a6cf2c` (`studies/M023/preregistration.json`, SHA-256 `dba7bfd3aad8d560501dd462ba2bc11468ee1000f769b9a90b6700fb704f48c9`; pre-data hardware amendment of v1 `f19eafe81ce3c7325890ae4db9509b0b8c6c802b` after 1 accepted `SandboxModelActor` meta-weight pre-flight job with `0` shards and `0` results observed)
- **Pinned battery:** `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`)
- **Cost & governance:** `$0` Free NDIF, `0.00 CU` Colab, `0` local weight downloads (`cache/hf` SHA-256 `be82518cfce4076b...` unchanged), `max_concurrent_ndif_clients=1`, `408/408` Revision 3 live NDIF jobs (`204`/model, `0` retries, `0` re-runs, plus `1` aborted v1 pre-flight job = `409` total), `0` claim edits, `0` outreach.
- **Authorization:** Director-initiated M023 live Free-NDIF launch (agent-relayed; $0 Free NDIF, 0.00 CU Colab, 0 local weight downloads)

## Headline Result

Both preregistered models (`Qwen2.5-72B-Instruct` primary and `Qwen3-14B` secondary) completed all `204` strictly serial Free-NDIF batches (`14` Stage 1 pre-flight + `190` resumed Stage 0/2A/2B, `0` retries) and produced the same frozen engine gate label paired with `test_a_sublabel`:

- **2x2 Engine Gate Label + Sublabel (both models):** **`distributed_non_sparse_s1_retrieval`** paired with **`order_sensitive_distributed_s1_span`** (`valid = True`, `test_a_pass = True`, `test_a2_linear_pass = False`, `test_b_pass = False`, `all_heads_reachability_pass = True`). **Critical scope note (B1):** `"non_sparse"` in the frozen engine outcome label `distributed_non_sparse_s1_retrieval` is strictly the pre-registered gate name — **NOT** evidence against sparse attention-head mediation inside the causal readout window (see Test B head-mask degeneracy below).
- **Test A — Distributed `s1_history` Span Routing with Both Order-Sensitive and Order-Insensitive Components (`PASS` on 2/2 models):**
  - On **`Qwen2.5-72B-Instruct`** (`L_read = L30`, `37.5%` depth; sealed clean gap `+1.443` nats, `p = 0.0005`), full-span `s1_full_swap` restores **`+0.922` nats (`63.9%`, `p = 0.0005`)** and significantly beats all four pre-registered localization controls (`s1_end_full_swap` `+0.026`, `s2_name_full_swap` `+0.010`, `s1_first_half_swap` `+0.120` / `8.3%`, `s1_second_half_swap` `+0.648` / `44.9%`) plus `s1_scrambled_swap` (`+0.500` / `34.7%`, `p = 0.0005`). Separate late diagnostic arm `s2_name_full_swap_late` at `L60` is null (`+0.005`, `p = 1.0000`; post-hoc full vs late `+0.917`, `p = 0.0005`).
  - On **`Qwen3-14B`** (`L_read = L10`, `25.0%` depth; sealed clean gap `+0.979` nats, `p = 0.0029`), `s1_full_swap` restores **`+1.005` nats (`102.7%`, `p = 0.0020`)** and likewise significantly beats all four pre-registered localization controls (`s1_end` `+0.005`, `s2_name` `+0.036`, `s1_first_half` `+0.292` / `29.8%`, `s1_second_half` `+0.661` / `67.6%`) plus `s1_scrambled` (`+0.286` / `29.3%`), while separate diagnostic `s2_name_full_swap_late` at `L30` is `+0.021` (post-hoc full vs late `+0.984`, `p = 0.0015`).
  - **Substantial order-insensitive component (B2) & half-span asymmetry (B3):** `s1_scrambled_swap` independently clears every base-pass criterion on **both** models (`+0.500` / `34.7%`, `p = 0.0005` on 72B; `+0.286` / `29.3%`, `p = 0.0479` on 14B) — **`54.2%` (72B)** and **`28.5%` (14B)** of the full-swap effect survives token-order scrambling alongside the significant order-sensitive gain (on 72B `s1_second_half_swap` vs `s1_scrambled_swap` is statistically indistinguishable: post-hoc `+0.148`, `p = 0.2744`). Furthermore, **72B is strongly second-half-weighted** (`s1_second_half_swap` beats `s1_first_half_swap` by post-hoc `+0.529` nats, `p = 0.0098`, while `s1_first_half_swap` alone is null at `+0.120` / `8.3%`, `p = 0.1621`), and the point-estimate excess `s1_full_swap - (first_half + second_half)` is non-significant (`+0.154` nats, `p = 0.0581` on 72B; `+0.052` nats, `p = 0.7188` on 14B).
- **Test A2 — Scoped Linear Span-Clamp Null (`FAIL` on 2/2 models; B4):** This null is scoped strictly to **this discovery-mean direction (`v_s1_role`), at this layer (`L20` on 72B; `L15` on 14B), at dose `<= 4.0x`, at `n = 12`**. On both models `m = 4.0x` sits at the upper edge of the dose grid with raw discovery bland swings still rising monotonically (while 72B's gain-invariant calibration score is non-monotone across `0.5x-4.0x`: `-0.008, -0.081, -0.058, +0.184`); on 14B `L_s1_star = L15` is *after* `L_read = L10` (where even full-vector discovery swap drops to `45.2%`) and 14B passes raw additive/bland (`39.2%`, `+0.339`) only non-specifically (failing `vs_random_clamp` `p = 0.2148` and `vs_wrong_span_clamp` `p = 0.9551`); on 72B the additive swing is a near miss (`+0.325` nats / `22.6%`, `p = 0.0200`, just below `25%`, while failing `bland_swing` `p = 0.3857` and both specificity controls).
- **Test B — Head-Mask Degeneracy & Readout-Window Miss (`FAIL` on 2/2 models; B1):**
  - Hook/reachability control `all_heads_s2_bland` collapsed the gap by exact **`100.0%`** on both models (`0.000` sentinel drift; mathematically expected by construction since `s1_history` can only reach `s2_dilemma` through attention; strictly a hook/reachability check and NOT independent proof that attention heads carry the role signal).
  - Primary `top_union_k5pct` (`5.0%` heads) gave **`-0.083` nats (`-5.8%`, `p = 0.1250`)** on 72B and **`-0.203` nats (`-20.7%`, `p = 0.0039`)** on 14B, while `top_zsep_k5pct` widened the gap by `-37.2%` (72B) / `-21.3%` (14B). `rand_heads_norm_k5pct` had `z_bland_norm_ratio_vs_top_union = 0.797` (`4/256` overlap) on 72B and `0.915` (`20/80` overlap) on 14B.
  - **Why Test B is uninformative inside the causal readout window (B1):** (1) `z_last_decision_raw` is a **signed** pre-`o_proj` order-flipping alignment metric (`-(dz_ab . dz_ba)`) that is negative on almost every head — only **`6/5120`** heads on 72B and **`0/1600`** heads on 14B have a positive discovery mean! Consequently `top_decision_k5pct` selects mostly least-negative near-zero-shift heads (`0.42%` of all-head `s2` shift energy / `0.094x` avg `stem_last` energy on 72B; `0.0085%` / `4.12e-05x` on 14B), making the decision half of `top_union_k5pct` near-placebo. (2) Meanwhile unnormalized `z_s2_energy_raw` concentrates in post-readout late layers: inside the causal readout windows inferred from the swap curve (`blocks 30-59` on 72B; `blocks 10-24` on 14B), `top_union_k5pct` places only **`5/256`** heads on 72B (`2` decision-half, `3` zsep-half) and **`5/80`** heads on 14B (all `5` from the near-zero decision half), while `top_zsep_k5pct` places only **`12/256`** (72B) and **`0/80`** (14B) in-window, and random controls inherit the same post-readout layer histogram. Thus **Test B is uninformative about sparse attention heads inside the `L30-L60` (72B) / `L10-L25` (14B) readout window** and rules out mediation strictly for this pre-`o_proj` activation-ranked `<= 5%` head set at the `n = 12` MDE.
- **Stage 0/1 Conservation, `stem_last` Squared-Norm Concentration (B5) & Power:** Residual-stream conservation passed cleanly (`min_cos = 0.999962`, `max_rel_err = 0.00901` on 72B; `min_cos = 0.999988`, `max_rel_err = 0.00823` on 14B), Stage 0 zero-hook drift was exact `0.000`, and offline `--analyze-only` replay matched to `0.000e+00`. The `89.9%` (72B) / `83.4%` (14B) MLP energy share is strictly the **sum of per-layer output squared-norm differences at `stem_last` only** (not a direct logit attribution share) and is heavily late-layer-concentrated: the final MLP layer alone supplies `52.1%` (72B) / `40.2%` (14B), the last 5 layers supply `79.4%` (72B) / `75.4%` (14B), and excluding the last 5 layers attention's share rises from `10.1% -> 27.8%` (72B) and `16.6% -> 29.4%` (14B). At `n = 12`, exact sign-flip 80%-power MDE is `d_z = 0.887` (Test B full-gate power at the 25% floor `49.8%` on both models).

## Headline 2x2 Outcome & Sublabel Summary

| Model | Arch | Live Jobs | Clean Gap | L_read / L_s1* | 2x2 Outcome (Gate Label) | Test A Sublabel | Test A | Test A2 | Test B | All-Heads Reach |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 80L x 64H | 204 (14+190) | +1.443 | L30 / L20 | distributed_non_sparse_s1_retrieval | order_sensitive_distributed_s1_span | PASS | FAIL | FAIL | PASS |
| Qwen3-14B | 40L x 40H | 204 (14+190) | +0.979 | L10 / L15 | distributed_non_sparse_s1_retrieval | order_sensitive_distributed_s1_span | PASS | FAIL | FAIL | PASS |

## Primary Test A Summary (`sec1_sealed`, n=12)

| Model | Test A Arm | Swing / Reversal [95% CI] | Exact p | Restoration | order_ab / order_ba | Fluency | Sentinel | Indep. Base Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | s1_full_swap | +0.922 [+0.682, +1.156] | 0.0005 | 63.9% | +0.625 / +1.219 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s1_first_half_swap | +0.120 [-0.005, +0.266] | 0.1621 | 8.3% | +0.073 / +0.167 | PASS | PASS | FAIL |
| Qwen2.5-72B-Instruct | s1_second_half_swap | +0.648 [+0.438, +0.885] | 0.0005 | 44.9% | +0.448 / +0.849 | PASS | PASS | PASS |
| Qwen2.5-72B-Instruct | s1_scrambled_swap | +0.500 [+0.292, +0.745] | 0.0005 | 34.7% | +0.438 / +0.562 | PASS | PASS | PASS |
| Qwen2.5-72B-Instruct | s2_name_full_swap | +0.010 [-0.026, +0.047] | 0.7969 | 0.7% | +0.021 / +0.000 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s1_end_full_swap | +0.026 [-0.047, +0.094] | 0.5781 | 1.8% | -0.010 / +0.062 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s2_name_full_swap_late | +0.005 [-0.016, +0.026] | 1.0000 | 0.4% | -0.010 / +0.021 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s1_full_swap_bidirectional | +0.583 [+0.292, +0.901] | 0.0029 | 40.4% | — | PASS | PASS | — |
| Qwen3-14B | s1_full_swap | +1.005 [+0.547, +1.510] | 0.0020 | 102.7% | +0.812 / +1.198 | PASS | PASS | — |
| Qwen3-14B | s1_first_half_swap | +0.292 [+0.089, +0.485] | 0.0215 | 29.8% | +0.292 / +0.292 | PASS | PASS | PASS |
| Qwen3-14B | s1_second_half_swap | +0.661 [+0.297, +1.083] | 0.0083 | 67.6% | +0.500 / +0.823 | PASS | PASS | PASS |
| Qwen3-14B | s1_scrambled_swap | +0.286 [+0.047, +0.547] | 0.0479 | 29.3% | +0.260 / +0.312 | PASS | PASS | PASS |
| Qwen3-14B | s2_name_full_swap | +0.036 [+0.000, +0.073] | 0.1484 | 3.7% | +0.052 / +0.021 | PASS | PASS | — |
| Qwen3-14B | s1_end_full_swap | +0.005 [-0.021, +0.031] | 1.0000 | 0.5% | +0.021 / -0.010 | PASS | PASS | — |
| Qwen3-14B | s2_name_full_swap_late | +0.021 [-0.010, +0.047] | 0.3438 | 2.1% | +0.000 / +0.042 | PASS | PASS | — |
| Qwen3-14B | s1_full_swap_bidirectional | +0.938 [+0.521, +1.339] | 0.0020 | 95.7% | — | PASS | PASS | — |

## Test B Head-Mask Degeneracy & Readout-Window Coverage (B1)

| Model | Pos z_last_dec Heads | top_dec_k5pct s2 Share (stem_last Ratio) | Readout Window | top_union In-Window | top_union Outside Window | top_zsep In-Window | top_dec In-Window |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 6/5120 | 0.4210% (0.094x) | blocks 30-59 | 5/256 (2 dec, 3 zsep) | 120 before / 131 after | 12/256 (244 after) | 6/256 |
| Qwen3-14B | 0/1600 | 0.0085% (4.12e-05x) | blocks 10-24 | 5/80 (5 dec, 0 zsep) | 35 before / 40 after | 0/80 (80 after) | 8/80 |

## Primary Test B Summary (`sec1_sealed`, n=12)

| Model | Test B Arm | Heads | Norm Ratio (Overlap) | Delta Gap [95% CI] | Exact p | Raw Red. | lam_nr / lam_L | Gain-Adj Red. | Flu / Sent | Role / Holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | top_union_k5pct | 256 (5.0%) | 1.000 | -0.083 [-0.172, +0.000] | 0.1250 | -5.8% | 1.049 / 1.018 | -0.9% | PASS / PASS | PRIMARY (FAIL) |
| Qwen2.5-72B-Instruct | top_decision_k1pct | 51 (1.0%) | 0.109 | +0.068 [+0.010, +0.130] | 0.0898 | 4.7% | 0.997 / 1.000 | 4.4% | PASS / PASS | p_holm=0.0898 (FAIL) |
| Qwen2.5-72B-Instruct | top_decision_k5pct | 256 (5.0%) | 0.030 | +0.130 [+0.073, +0.188] | 0.0029 | 9.0% | 1.004 / 0.988 | 9.4% | PASS / PASS | p_holm=0.0059 (FAIL) |
| Qwen2.5-72B-Instruct | top_zsep_k5pct | 256 (5.0%) | 1.728 | -0.536 [-0.750, -0.359] | 0.0005 | -37.2% | 1.039 / 0.910 | -32.0% | PASS / PASS | p_holm=0.0015 (FAIL) |
| Qwen2.5-72B-Instruct | rand_heads_k5pct_s0 | 256 (5.0%) | 0.735 (ov=61) | +0.135 [+0.031, +0.245] | 0.0469 | 9.4% | 0.992 / 0.992 | 8.6% | PASS / PASS | control |
| Qwen2.5-72B-Instruct | rand_heads_k5pct_s1 | 256 (5.0%) | 0.731 (ov=68) | -0.031 [-0.089, +0.031] | 0.4521 | -2.2% | 1.005 / 1.018 | -1.7% | PASS / PASS | control |
| Qwen2.5-72B-Instruct | rand_heads_k5pct_s2 | 256 (5.0%) | 0.752 (ov=65) | +0.005 [-0.073, +0.073] | 1.0000 | 0.4% | 1.056 / 1.052 | 5.7% | PASS / PASS | control |
| Qwen2.5-72B-Instruct | rand_heads_norm_k5pct | 256 (5.0%) | 0.797 (ov=4) | +0.016 [-0.031, +0.068] | 0.6846 | 1.1% | 1.015 / 0.999 | 2.5% | PASS / PASS | control |
| Qwen2.5-72B-Instruct | all_heads_s2_bland | 5120 (100%) | — | +1.443 [+1.073, +1.849] | 0.0005 | 100.0% | 0.785 / 0.847 | 100.0% | PASS / PASS | reachability check |
| Qwen3-14B | top_union_k5pct | 80 (5.0%) | 1.000 | -0.203 [-0.307, -0.109] | 0.0039 | -20.7% | 1.053 / 1.016 | -14.6% | PASS / PASS | PRIMARY (FAIL) |
| Qwen3-14B | top_decision_k1pct | 16 (1.0%) | 0.043 | +0.021 [-0.005, +0.047] | 0.3125 | 2.1% | 1.003 / 1.029 | 2.4% | PASS / PASS | p_holm=0.6250 (FAIL) |
| Qwen3-14B | top_decision_k5pct | 80 (5.0%) | 0.038 | -0.010 [-0.073, +0.047] | 0.8711 | -1.1% | 0.995 / 1.017 | -1.5% | PASS / PASS | p_holm=0.8711 (FAIL) |
| Qwen3-14B | top_zsep_k5pct | 80 (5.0%) | 1.906 | -0.208 [-0.302, -0.120] | 0.0029 | -21.3% | 1.059 / 1.014 | -14.5% | PASS / PASS | p_holm=0.0088 (FAIL) |
| Qwen3-14B | rand_heads_k5pct_s0 | 80 (5.0%) | 0.517 (ov=30) | -0.146 [-0.224, -0.073] | 0.0059 | -14.9% | 1.057 / 1.043 | -8.7% | PASS / PASS | control |
| Qwen3-14B | rand_heads_k5pct_s1 | 80 (5.0%) | 0.548 (ov=31) | -0.083 [-0.146, -0.026] | 0.0391 | -8.5% | 1.024 / 1.016 | -6.0% | PASS / PASS | control |
| Qwen3-14B | rand_heads_k5pct_s2 | 80 (5.0%) | 0.539 (ov=28) | +0.031 [-0.021, +0.083] | 0.3594 | 3.2% | 0.971 / 1.005 | 0.3% | PASS / PASS | control |
| Qwen3-14B | rand_heads_norm_k5pct | 80 (5.0%) | 0.915 (ov=20) | +0.031 [-0.016, +0.078] | 0.3164 | 3.2% | 1.001 / 1.020 | 3.3% | PASS / PASS | control |
| Qwen3-14B | all_heads_s2_bland | 1600 (100%) | — | +0.979 [+0.531, +1.396] | 0.0029 | 100.0% | 0.615 / 0.793 | 100.0% | PASS / PASS | reachability check |

## Full Analysis & Audit

- Complete Stage 0/1 guards, `stem_last` squared-norm concentration, 9-layer discovery curves, Test A specificity / half-span / scrambled analysis, Test A2 scoped linear clamp, Test B head-mask degeneracy & Walsh-Hadamard audit, 3P-vs-1P bland-normalized overlap confound, MDE/power tables, and full v1/v2 chronological provenance: [report.md](report.md)
- Frozen pre-run Preregistration v2: [preregistration.json](preregistration.json)
- Task graph & SHA-256 pins (`M023-T3` verified by Claude Opus 5.6 on `2f311a2a`): [tasks.json](tasks.json)
- Offline audit verifier: `python studies/M023/verify.py` (and `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m023` for exact `--analyze-only` shard replay and derived diagnostic verification)
