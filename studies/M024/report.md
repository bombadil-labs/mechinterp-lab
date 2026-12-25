# M024 Full Technical Report — Readout-Window Signed Causal Attention-Head Tournament & Sparse-vs-Distributed Discriminator Live Free-NDIF Study

## 1. Study Scope, Frozen Preregistration & Governance

- **Study ID:** `M024` (`archetype-hunt`, `CACHE_REVISION = 2`)
- **Base commit (`main`):** `5ace1b837821ace23823cea5146f1ab8b2a31853`
- **Frozen preregistration:** Committed `2026-12-25T17:32:57Z` / pushed `2026-12-25T17:32:59.165037340Z` at `fefac96c74df19d83cc677c6353cef604c24e162` (`studies/M024/preregistration.json`, SHA-256 `bab0af188173a4007762d7d5e893aaed75f166fd969f3b64bbceb155daa61159`, `recorded_at_utc = 2026-12-25T17:32:05Z` strictly `<=` commit and push timestamps; 100% byte-identical and untouched since push). Readout windows and head masks were frozen **before any M024 sealed arm** (noting that M023 already evaluated `sec1_sealed` clean baselines and non-windowed arms on these same prompts).
- **Pinned inputs (0 edits to `scripts/` or `prompts/`):** `role_transplant_v1.json` (`553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`), `m024_windowed_head_metrics.py` (`2b3b8c5f5f1acb53ea5a66fca87c50947450402d0ef3f6596bf7ac89cec49664`), `ndif_m024_windowed_head_scan.py` (`dbd6c57ea0c3892c4401fef3fc07f78e0916c405b70cd9d9f7a934e2bf14eb11`), plus all 8 shared upstream modules.
- **Target model roles:** **`Qwen/Qwen2.5-72B-Instruct`** is the **primary confirmatory model** (`blocks 30..59`, `6` bands, `k = 96` heads = `5.0%` of window / `1.875%` of model, `239` planned batches; strong discovery baseline `+0.906` nats, `p = 0.0254`). **`Qwen/Qwen3-14B`** is explicitly the **secondary / exploratory model** (`blocks 10..24`, `5` bands, `k = 30` heads = `5.0%` of window / `1.875%` of model, `187` planned batches; weak non-significant discovery baseline `+0.438` nats, `p = 0.0776`).
- **Execution & budget:** `preset = m024_core`, `batch_size = 18` (scenario-intact), `seed = 42`, `max_concurrent_ndif_clients = 1`. Offline `--dry-run` (`HF_HUB_OFFLINE=1`) verified exact `239` batches on 72B and `187` on 14B (`426` total) with `all_s1_lengths_equal = True`.
- **Live Free-NDIF execution, procedural timeout deviation & offline replay:** `426/426` unique shards completed across 6 strictly serial invocations (`440` total received jobs including `12` automatic transient queue/HTTP retries and `2` in-flight jobs interrupted at 3600s deadlines on 72B), `$0` NDIF, `0.00 CU` Colab, `0` local weight downloads (`cache/hf` SHA-256 `e188684a302d2891bdc89071f7b79e3ba33b05e075bf1130223b0119a4f120ac` byte-identical before and after). **Procedural deviation note (N1):** 72B Attempt 3 passed `--timeout 7200`, deviating from preregistered `timeout_seconds: 3600` to let remaining Stage 2/3 batches complete without interrupting an in-flight job; `--timeout` controls only the local worker wall-clock deadline and has zero effect on results or shard contents. Offline `--analyze-only` replay (`HF_HUB_OFFLINE=1`) reproduced both model JSONs from `/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m024` with `max_abs_diff = 0.000e+00` (72B) and `0.000e+00` (14B).
- **Independent review status:** `M024-T3` and overall verdict are **`verified`** across 2 rounds by **Claude Opus 5.6** at exact commit `0318be1d4c23ad07e187543bd75d4e632da9ed87` (PR #131).

| Model | Preregistered Role | Arch | Readout Window (5% k) | Live Shards | Sealed Gap | win_causal Raw / GA Red. | win_band_all Raw / GA Red. | Outcome Label | Sparse Gate | Win Reach |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | Primary (confirmatory) | 80L x 64H | blocks 30..59 (k=96) | 239/239 (253 recv) | +1.443 | 51.3% / 47.8% | 99.6% / 99.5% | sparse_readout_head_circuit | PASS | PASS |
| Qwen3-14B | Secondary (exploratory) | 40L x 40H | blocks 10..24 (k=30) | 187/187 (187 recv) | +0.979 | 37.8% / 26.0% | 96.3% / 94.1% | distributed_within_readout_window_at_mde | FAIL | PASS |

## 2. Stage 0/1 Guards, Behavioral Baselines & Layer Attribution

### 2.1 Stage 0 Zero-Hook & Stage 1 Singleton / Residual-Stream Conservation Guards

For logits in `[16, 32)`, the bf16 ULP is exact `0.125`. The Stage 1 singleton equivalence guard compared **one shortest row per pass** (not every row) between batched (`00000.npz`) and singleton (`singleton.npz`) traces; every checked shortest row stays within **at most one bf16 ULP (`<= 0.125`)**: 72B `sec1_discovery` row `12` batched `27.250/29.000` vs singleton `27.375/29.000` (`max_diff = 0.125`); 72B `sec1_sealed` row `6` batched `31.500/29.750` vs singleton `31.500/29.875` (`max_diff = 0.125`); 14B `sec1_discovery` row `12` batched `23.750/25.500` vs singleton `23.625/25.375` (`max_diff = 0.125`); and 14B `sec1_sealed` row `6` batched `26.000/25.125` vs singleton `26.000/25.125` (`max_diff = 0.000776`). All residual-stream conservation cosines exceed `0.99995` (`max_rel_err <= 0.00983`) and Stage 0 zero-hook knockout drift is exact `0.000` on both models.

| Model | Stage 1 Pass | Singleton Min Cos | Max Singleton Logit Diff (1 shortest row/pass) | Mass Diff | z_last / z_s2 Cos | Conserv Min Cos | Conserv Max RelErr | Stage 0 Zero-Hook | Guard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | sec1_discovery | 0.999813 | 0.125 (batched 27.250/29.000 vs singleton 27.375/29.000) | 0.0001 | 0.99984 / 0.99989 | 0.999954 | 0.00983 | 0.000 | PASS |
| Qwen2.5-72B-Instruct | sec1_sealed | 0.999785 | 0.125 (batched 31.500/29.750 vs singleton 31.500/29.875) | 0.0000 | 0.99980 / 0.99996 | 0.999962 | 0.00901 | 0.000 | PASS |
| Qwen3-14B | sec1_discovery | 0.999981 | 0.125 (batched 23.750/25.500 vs singleton 23.625/25.375) | 0.0045 | 0.99987 / 0.99994 | 0.999982 | 0.00943 | 0.000 | PASS |
| Qwen3-14B | sec1_sealed | 0.999980 | 0.001 (batched 26.000/25.125 vs singleton 26.000/25.125) | 0.0001 | 0.99989 / 0.99992 | 0.999988 | 0.00823 | 0.000 | PASS |

### 2.2 Stage 1 Behavioral Baselines (`sec1_discovery` & `sec1_sealed`, n=12 each)

Both models replicate M023's clean behavioral gaps identically: `Qwen/Qwen2.5-72B-Instruct` has a significant discovery baseline (`+0.906` nats, `p = 0.0254`, `discovery_gap_significant = True`) and strong sealed baseline (`+1.443` nats, `p = 0.0005`), whereas secondary/exploratory `Qwen/Qwen3-14B` has a weak non-significant discovery baseline (`+0.438` nats, `p = 0.0776`, `discovery_gap_significant = False`) alongside a significant sealed baseline (`+0.979` nats, `p = 0.0029`).

| Model | Split | n | M(role_a) | M(role_b) | M(bland) | Role Gap [95% CI] | Exact p | order_ab / order_ba | Answer Mass | Non-Role / Letter RMS | Disc Sig / Role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | sec1_discovery | 12 | +1.328 | +0.422 | +0.271 | +0.906 [+0.250, +1.584] | 0.0254 | +0.938 / +0.875 | 0.962 | 1.356 / 1.019 | yes |
| Qwen2.5-72B-Instruct | sec1_sealed | 12 | +1.141 | -0.302 | +0.245 | +1.443 [+1.047, +1.844] | 0.0005 | +1.323 / +1.562 | 0.970 | 0.882 / 0.744 | confirmatory |
| Qwen3-14B | sec1_discovery | 12 | +0.453 | +0.016 | -0.021 | +0.438 [+0.047, +0.849] | 0.0776 | +0.438 / +0.438 | 0.980 | 1.134 / 1.004 | no |
| Qwen3-14B | sec1_sealed | 12 | +1.161 | +0.182 | +0.188 | +0.979 [+0.536, +1.412] | 0.0029 | +0.865 / +1.094 | 0.971 | 1.148 / 1.039 | confirmatory |

### 2.3 Zero-`.weight` `stem_last` Squared-Norm Energy Concentration

As established in M023, the `attn_vs_mlp_energy_share` metric is strictly the sum of per-layer output squared-norm differences at `stem_last` only (not a direct logit attribution share) and is concentrated in the final layers: the final MLP layer supplies `52.1%` (72B) / `40.2%` (14B) and the last 5 layers supply `79.4%` (72B) / `75.4%` (14B), while excluding the last 5 layers raises attention's share to `27.8%` (72B) / `29.4%` (14B).

| Model | All-Layer Attn / MLP Sq-Norm Share (stem_last) | Final MLP Layer Share | Last-5 Layers Total Share | Last-5 MLP Share | Excl. Last-5 Attn / MLP Share |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 10.1% / 89.9% | 52.1% | 79.4% | 75.0% | 27.8% / 72.2% |
| Qwen3-14B | 16.6% / 83.4% | 40.2% | 75.4% | 66.1% | 29.4% / 70.6% |

## 3. Stage 2 — Strictly Discovery-Only Signed Causal Head Tournament

No sealed prompt ever entered Round 2.1, Round 2.2, Round 2.3, or head-mask freezing. Moderate discovery flattening (`lam = 0.28-0.50`) can modestly reduce discovery selection power without risking a false sparse claim because Stage 3 sealed Walsh-Hadamard gating rejects pure flattening (`0/16` false positives). In practice, discovery `lambda_non_role` stayed high across every screened band, layer, and chunk (`>= 0.721` on 72B; `>= 0.877` on 14B) with `100%` fluency and sentinel pass.

### 3.1 Round 2.1 — Disjoint Readout-Window Band Screen

| Model | Band | Layers | Disc Delta Gap | Disc Gain-Adj | Selection Score (min) | lam_nr | Flu / Sent | Round 2.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | band 0 | L30..L34 | +0.010 | -0.111 | -0.111 | 0.880 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | band 1 | L35..L39 | +0.078 | +0.051 | +0.051 | 0.969 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | band 2 | L40..L44 | +0.005 | -0.032 | -0.032 | 0.960 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | band 3 | L45..L49 | +0.234 | +0.185 | +0.185 | 0.931 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | band 4 | L50..L54 | +0.740 | +0.690 | +0.690 | 0.772 | PASS / PASS | SELECTED |
| Qwen2.5-72B-Instruct | band 5 | L55..L59 | +0.500 | +0.343 | +0.343 | 0.721 | PASS / PASS | SELECTED |
| Qwen3-14B | band 0 | L10..L12 | +0.042 | +0.050 | +0.042 | 1.021 | PASS / PASS | — |
| Qwen3-14B | band 1 | L13..L15 | +0.182 | +0.150 | +0.150 | 0.887 | PASS / PASS | — |
| Qwen3-14B | band 2 | L16..L18 | +0.245 | +0.227 | +0.227 | 0.915 | PASS / PASS | SELECTED |
| Qwen3-14B | band 3 | L19..L21 | +0.172 | +0.140 | +0.140 | 0.892 | PASS / PASS | — |
| Qwen3-14B | band 4 | L22..L24 | +0.214 | +0.182 | +0.182 | 0.877 | PASS / PASS | SELECTED |

### 3.2 Round 2.2 — Single-Layer Screen Inside Top 2 Bands

| Model | Layer | Disc Delta Gap | Disc Gain-Adj | Selection Score (min) | lam_nr | Flu / Sent | Round 2.2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | L50 | +0.312 | +0.262 | +0.262 | 0.921 | PASS / PASS | SELECTED |
| Qwen2.5-72B-Instruct | L51 | +0.193 | +0.134 | +0.134 | 0.924 | PASS / PASS | SELECTED |
| Qwen2.5-72B-Instruct | L52 | +0.151 | +0.103 | +0.103 | 0.941 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | L53 | +0.182 | +0.113 | +0.113 | 0.913 | PASS / PASS | SELECTED |
| Qwen2.5-72B-Instruct | L54 | +0.039 | +0.031 | +0.031 | 0.990 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | L55 | +0.044 | -0.056 | -0.056 | 0.895 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | L56 | +0.234 | +0.176 | +0.176 | 0.919 | PASS / PASS | SELECTED |
| Qwen2.5-72B-Instruct | L57 | +0.078 | +0.040 | +0.040 | 0.956 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | L58 | +0.083 | +0.054 | +0.054 | 0.966 | PASS / PASS | — |
| Qwen2.5-72B-Instruct | L59 | +0.005 | -0.021 | -0.021 | 0.972 | PASS / PASS | — |
| Qwen3-14B | L16 | +0.026 | +0.024 | +0.024 | 0.995 | PASS / PASS | — |
| Qwen3-14B | L17 | +0.078 | +0.070 | +0.070 | 0.977 | PASS / PASS | SELECTED |
| Qwen3-14B | L18 | +0.141 | +0.124 | +0.124 | 0.948 | PASS / PASS | SELECTED |
| Qwen3-14B | L22 | -0.031 | -0.022 | -0.031 | 1.021 | PASS / PASS | — |
| Qwen3-14B | L23 | +0.078 | +0.063 | +0.063 | 0.960 | PASS / PASS | — |
| Qwen3-14B | L24 | +0.130 | +0.106 | +0.106 | 0.927 | PASS / PASS | SELECTED |

### 3.3 Round 2.3 — All-Chunk Causal Screen (`8/8` Chunks/Layer) & Pooled-Ratio Disclosure

Inside each selected layer, heads were partitioned into 8 equal chunks ordered by the **pooled ratio** `sum_s(z_s2_role_consistency_raw) / (sum_s(z_bland_sq) + 1e-8)` (not claimed to be outlier-proof), and **ALL `8/8` chunks per selected layer** (`32` on 72B; `24` on 14B) were tested causally on `sec1_discovery` before freezing the top `k_chunks` (`12` on 72B; `6` on 14B) subject to `max_chunks_per_layer = 3` (`<= 37.5%` per layer). On both models, `12/12` (72B, `3/3/3/3` across `L50/L51/L53/L56`) and `6/6` (14B, `3/1/2` across `L17/L18/L24`) selected chunks had positive discovery scores — describing the top-ranked selection on discovery, not independent evidence. **Per-chunk significance honesty (B4):** individually on `sec1_discovery`, only **`5/12`** selected chunks on 72B (`2/6` on 14B) reach uncorrected exact two-sided sign-flip `p <= 0.05` (e.g., `L50_c6` moved discovery by `+0.117` nats / `12.9%`, `p = 0.0557`; `L53_c6` by `+0.026` / `2.9%`, `p = 0.5430`; and `L56_c5` by `+0.026` / `2.9%`, `p = 0.7812`). Testing all `8/8` chunks causally allowed `win_causal_k5pct` to select lower-pooled-ratio chunks (such as `L50_c7`, `p = 0.0195`, and `L51_c5`, `p = 0.0312`). Meanwhile, the unscreened pooled-ratio arm `win_role_consist_k5pct` exhibited single-scenario numerator concentration on 72B (mean top-1 scenario positive share `37.2%`, median `30.0%`, `29.2%` of selected heads `> 50%` from 1 scenario, vs `14.7%` mean and `0.0%` `> 50%` on 14B) AND differed from `win_causal_k5pct` in two additional ways: spanning `24` layers mostly in `L30–L39` (`69/96` heads; only `2/96` in `L50/51/53/56`) with `0.300x` primary displacement norm.

| Model | Chunk | Layer | Heads | Mean Pooled Ratio | Disc Delta Gap | Disc Gain-Adj | Selection Score | Disc Raw p (Sel.) | lam_nr | Round 2.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | L50_c0 | L50 | 8 | +0.485 | +0.083 | +0.057 | +0.057 | 0.0234 | 0.969 | SELECTED |
| Qwen2.5-72B-Instruct | L50_c1 | L50 | 8 | +0.414 | -0.005 | -0.012 | -0.012 | — | 0.993 | — |
| Qwen2.5-72B-Instruct | L50_c2 | L50 | 8 | +0.359 | +0.021 | +0.008 | +0.008 | — | 0.986 | — |
| Qwen2.5-72B-Instruct | L50_c3 | L50 | 8 | +0.327 | -0.052 | -0.047 | -0.052 | — | 1.006 | — |
| Qwen2.5-72B-Instruct | L50_c4 | L50 | 8 | +0.291 | +0.000 | +0.005 | +0.000 | — | 1.006 | — |
| Qwen2.5-72B-Instruct | L50_c5 | L50 | 8 | +0.259 | +0.026 | -0.008 | -0.008 | — | 0.963 | — |
| Qwen2.5-72B-Instruct | L50_c6 | L50 | 8 | +0.235 | +0.117 | +0.089 | +0.089 | 0.0557 | 0.966 | SELECTED |
| Qwen2.5-72B-Instruct | L50_c7 | L50 | 8 | +0.187 | +0.073 | +0.066 | +0.066 | 0.0195 | 0.992 | SELECTED |
| Qwen2.5-72B-Instruct | L51_c0 | L51 | 8 | +0.485 | +0.125 | +0.127 | +0.125 | 0.0381 | 1.003 | SELECTED |
| Qwen2.5-72B-Instruct | L51_c1 | L51 | 8 | +0.412 | -0.078 | -0.081 | -0.081 | — | 0.997 | — |
| Qwen2.5-72B-Instruct | L51_c2 | L51 | 8 | +0.371 | +0.016 | +0.013 | +0.013 | — | 0.997 | — |
| Qwen2.5-72B-Instruct | L51_c3 | L51 | 8 | +0.343 | +0.005 | -0.009 | -0.009 | — | 0.985 | — |
| Qwen2.5-72B-Instruct | L51_c4 | L51 | 8 | +0.297 | +0.070 | +0.058 | +0.058 | 0.1250 | 0.986 | SELECTED |
| Qwen2.5-72B-Instruct | L51_c5 | L51 | 8 | +0.255 | +0.068 | +0.040 | +0.040 | 0.0312 | 0.968 | SELECTED |
| Qwen2.5-72B-Instruct | L51_c6 | L51 | 8 | +0.224 | -0.026 | -0.044 | -0.044 | — | 0.981 | — |
| Qwen2.5-72B-Instruct | L51_c7 | L51 | 8 | +0.172 | -0.029 | -0.034 | -0.034 | — | 0.994 | — |
| Qwen2.5-72B-Instruct | L53_c0 | L53 | 8 | +0.545 | +0.062 | +0.034 | +0.034 | 0.0977 | 0.967 | SELECTED |
| Qwen2.5-72B-Instruct | L53_c1 | L53 | 8 | +0.453 | +0.036 | +0.013 | +0.013 | — | 0.973 | — |
| Qwen2.5-72B-Instruct | L53_c2 | L53 | 8 | +0.414 | +0.042 | +0.025 | +0.025 | — | 0.981 | — |
| Qwen2.5-72B-Instruct | L53_c3 | L53 | 8 | +0.382 | +0.078 | +0.027 | +0.027 | 0.2959 | 0.942 | SELECTED |
| Qwen2.5-72B-Instruct | L53_c4 | L53 | 8 | +0.362 | -0.026 | -0.017 | -0.026 | — | 1.009 | — |
| Qwen2.5-72B-Instruct | L53_c5 | L53 | 8 | +0.339 | -0.039 | -0.033 | -0.039 | — | 1.006 | — |
| Qwen2.5-72B-Instruct | L53_c6 | L53 | 8 | +0.302 | +0.026 | +0.026 | +0.026 | 0.5430 | 1.000 | SELECTED |
| Qwen2.5-72B-Instruct | L53_c7 | L53 | 8 | +0.211 | +0.026 | +0.019 | +0.019 | — | 0.992 | — |
| Qwen2.5-72B-Instruct | L56_c0 | L56 | 8 | +0.550 | -0.062 | -0.058 | -0.062 | — | 1.005 | — |
| Qwen2.5-72B-Instruct | L56_c1 | L56 | 8 | +0.459 | +0.078 | +0.039 | +0.039 | 0.0449 | 0.955 | SELECTED |
| Qwen2.5-72B-Instruct | L56_c2 | L56 | 8 | +0.428 | +0.013 | -0.035 | -0.035 | — | 0.949 | — |
| Qwen2.5-72B-Instruct | L56_c3 | L56 | 8 | +0.401 | +0.029 | +0.026 | +0.026 | 0.5254 | 0.997 | SELECTED |
| Qwen2.5-72B-Instruct | L56_c4 | L56 | 8 | +0.372 | +0.047 | +0.010 | +0.010 | — | 0.959 | — |
| Qwen2.5-72B-Instruct | L56_c5 | L56 | 8 | +0.334 | +0.026 | +0.054 | +0.026 | 0.7812 | 1.033 | SELECTED |
| Qwen2.5-72B-Instruct | L56_c6 | L56 | 8 | +0.270 | -0.016 | -0.015 | -0.016 | — | 1.000 | — |
| Qwen2.5-72B-Instruct | L56_c7 | L56 | 8 | +0.195 | +0.018 | +0.010 | +0.010 | — | 0.991 | — |
| Qwen3-14B | L17_c0 | L17 | 5 | +0.310 | +0.026 | +0.017 | +0.017 | — | 0.978 | — |
| Qwen3-14B | L17_c1 | L17 | 5 | +0.259 | +0.031 | +0.025 | +0.025 | 0.4336 | 0.984 | SELECTED |
| Qwen3-14B | L17_c2 | L17 | 5 | +0.241 | +0.047 | +0.058 | +0.047 | 0.2109 | 1.028 | SELECTED |
| Qwen3-14B | L17_c3 | L17 | 5 | +0.224 | +0.016 | +0.013 | +0.013 | — | 0.993 | — |
| Qwen3-14B | L17_c4 | L17 | 5 | +0.193 | -0.052 | -0.052 | -0.052 | — | 1.000 | — |
| Qwen3-14B | L17_c5 | L17 | 5 | +0.173 | -0.078 | -0.067 | -0.078 | — | 1.023 | — |
| Qwen3-14B | L17_c6 | L17 | 5 | +0.150 | +0.047 | +0.043 | +0.043 | 0.0312 | 0.991 | SELECTED |
| Qwen3-14B | L17_c7 | L17 | 5 | +0.095 | -0.031 | -0.029 | -0.031 | — | 1.005 | — |
| Qwen3-14B | L18_c0 | L18 | 5 | +0.375 | +0.005 | +0.011 | +0.005 | — | 1.013 | — |
| Qwen3-14B | L18_c1 | L18 | 5 | +0.288 | +0.000 | +0.001 | +0.000 | — | 1.003 | — |
| Qwen3-14B | L18_c2 | L18 | 5 | +0.258 | +0.073 | +0.060 | +0.060 | 0.2109 | 0.965 | SELECTED |
| Qwen3-14B | L18_c3 | L18 | 5 | +0.237 | +0.005 | +0.014 | +0.005 | — | 1.021 | — |
| Qwen3-14B | L18_c4 | L18 | 5 | +0.209 | -0.016 | -0.019 | -0.019 | — | 0.992 | — |
| Qwen3-14B | L18_c5 | L18 | 5 | +0.175 | +0.000 | +0.001 | +0.000 | — | 1.002 | — |
| Qwen3-14B | L18_c6 | L18 | 5 | +0.153 | +0.016 | +0.006 | +0.006 | — | 0.977 | — |
| Qwen3-14B | L18_c7 | L18 | 5 | +0.095 | +0.005 | +0.012 | +0.005 | — | 1.016 | — |
| Qwen3-14B | L24_c0 | L24 | 5 | +0.382 | -0.005 | -0.011 | -0.011 | — | 0.987 | — |
| Qwen3-14B | L24_c1 | L24 | 5 | +0.272 | -0.016 | -0.011 | -0.016 | — | 1.010 | — |
| Qwen3-14B | L24_c2 | L24 | 5 | +0.250 | +0.104 | +0.092 | +0.092 | 0.0293 | 0.965 | SELECTED |
| Qwen3-14B | L24_c3 | L24 | 5 | +0.236 | -0.016 | -0.012 | -0.016 | — | 1.009 | — |
| Qwen3-14B | L24_c4 | L24 | 5 | +0.215 | +0.026 | +0.021 | +0.021 | 0.6172 | 0.989 | SELECTED |
| Qwen3-14B | L24_c5 | L24 | 5 | +0.188 | -0.021 | -0.020 | -0.021 | — | 1.001 | — |
| Qwen3-14B | L24_c6 | L24 | 5 | +0.172 | -0.026 | -0.024 | -0.026 | — | 1.005 | — |
| Qwen3-14B | L24_c7 | L24 | 5 | +0.148 | +0.005 | +0.005 | +0.005 | — | 1.000 | — |

### 3.4 Frozen Mask Diagnostics (Hungarian `z_disp_norm` Flag <= 25% & Random-Control Overlaps)

Per preregistration Clause 3, `rand_win_norm_exact` matches non-treatment heads 1-to-1 inside each exact layer via Hungarian assignment on discovery mean `z_disp_norm = ||z_role - z_bland||`, with an explicit **per-layer `z_disp_norm` deviation flag threshold of `> 25%`**. On both models the flag was **NOT triggered**: on 72B overall discovery `z_disp_norm_ratio_vs_primary = 0.979` (sealed ratio `0.980`), max per-layer abs deviation = **`8.2%` (`<= 25%`)**, overall `z_bland_norm_ratio_vs_primary = 1.033`, and overlap with primary = **`0/96`**; on 14B overall discovery `z_disp_norm_ratio_vs_primary = 0.955` (sealed ratio `0.950`), max per-layer abs deviation = **`6.0%` (`<= 25%`)**, overall `z_bland_norm_ratio_vs_primary = 1.015`, and overlap with primary = **`0/30`**. Unrestricted layer-histogram-matched random draws (`rand_win_layer_s0/1/2`) overlap `36-38/96` (`37.5%-39.6%`) on 72B and `8-11/30` (`26.7%-36.7%`) on 14B, matching the expected hypergeometric overlap when `<= 37.5%` of each layer is selected. Note that **every size-matched control (`rand_win_layer_s0/1/2` and `rand_win_norm_exact`) uses the exact same selected layers (`L50, L51, L53, L56` on 72B; `L17, L18, L24` on 14B)**, so sealed layer specificity was not tested.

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

## 4. Stage 3 — Sealed Confirmatory Evaluation (All 9 Arms, `sec1_sealed`, n=12)

### 4.1 Complete All-9-Arm Results & Walsh-Hadamard Gain-Invariance Audit

`all_heads_s2_bland` is framed strictly as a hook and causal-reachability validation check (`100.0%` gap reduction is mathematically expected by construction when all heads across `s2_dilemma` are replaced with bland activations, and is NOT independent proof that attention heads carry the role signal). Every sealed arm on both models passed both fluency and zero-drift sentinel checks (`9/9` arms).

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

### 4.2 Primary Specificity Contrasts, Individual Random Arms, Screen-Loser Scope & Sealed Consistency

- **`Qwen/Qwen2.5-72B-Instruct` (Primary Confirmatory -> `sparse_readout_head_circuit`; all preregistered gate conditions and composite checks in the engine's 14-key gate dict passed):** `win_causal_k5pct` (`96` heads = `5.0%` of readout window = `1.875%` of model, `24` heads each in `L50, L51, L53, L56`) cuts `51.3%` raw (`47.8%` gain-adjusted) of the sealed role gap (`p = 0.0005` raw, `0.0010` gain-adj), leaving `48.7%` raw (`52.2%` gain-adjusted) not removed by this 96-head knockout (note knockouts are non-additive: `win_band_all` `99.6%` + `outside_window_all` `83.8%`).
  - **Individual random arms & non-uniqueness (B1 & B2):** Compared against the **unscreened random mean (`25.5%`, `+0.368` nats)**, primary's excess is **`+0.372` nats (`25.8%` of the gap, `p = 0.0010` raw; `+0.313` nats, `p = 0.0034` gain-adj)**, and primary exceeds every individual random arm in mean. Individually, primary beats `rand_win_layer_s0` (`+0.609`, `p = 0.0005`, `12/12`) and `rand_win_layer_s2` (`+0.344`, `p = 0.0054`, `10/12`), whereas **`rand_win_layer_s1` (`40.1%`, `78.2%` of primary's effect) is exceeded in mean only (paired `p = 0.0859` raw / `0.0889` gain-adj, `7/12` scenarios)** — valid under the preregistered gate, while showing that **the selected 96 heads are NOT shown to be a unique minimal set**. Accidental overlap (`36/96`, `38/96`, `36/96`) is a plausible contributor, but overlap count alone does NOT explain the random-arm spread (`s2 - s0 = +0.266`, `p = 0.0156` despite identical `36/96` overlap; `s1 - s0 = +0.448`, `p = 0.0024`; `s1 - s2 = +0.182`, `p = 0.0156`), and which specific overlapping heads or head interactions drive that spread was not tested.
  - **Screen-loser scope for `rand_win_norm_exact` & layer-specificity scope (B3):** Alongside the unscreened random mean (`25.5%`, excess `+0.372` = `25.8%` of the gap), zero-overlap `rand_win_norm_exact` (`0/96` overlap, sealed `z_disp_norm` ratio `0.980`) produces only `1.8%` raw (`p = 0.8115`) / `3.7%` gain-adj (`p = 0.5420`). Because zero overlap forces every `rand_win_norm_exact` head to come from discovery-unselected chunks (summed single-chunk discovery effects: `+0.836` nats across 12 selected chunks vs `-0.083` nats across 20 unselected chunks), `win_causal_k5pct` vs `rand_win_norm_exact` compares **discovery screen winners against discovery screen losers** (valid held-out evidence of head specificity, NOT what an unscreened norm-matched random sample scores). Because every size-matched control uses the exact same four layers (`L50, L51, L53, L56`), **sealed layer specificity was not tested**. Meanwhile, `win_band_all` (`1,920` heads in `blocks 30..59`) accounts for `99.6%` raw / `99.5%` gain-adj, and `outside_window_all` (`3,200` heads outside `30..59`) accounts for `83.8%` raw / `80.2%` gain-adj — reflecting **serial pipeline dependence** (upstream encoding in `L0..29` and downstream relay in `L60..79`), NOT isolation from earlier/later layers. Secondary descriptive arm `win_role_consist_k5pct` (`13.0%` raw / `11.1%` gain-adj; `24` layers mostly in `L30–L39`, only `2/96` in `L50/51/53/56`, `0.300x` displacement norm) failed to clear controls (`diagnostic_pass = False`).
- **`Qwen/Qwen3-14B` (Secondary / Exploratory -> `distributed_within_readout_window_at_mde`):** Inside `blocks 10..24`, `win_band_all` (`600` heads) carries `96.3%` raw / `94.1%` gain-adjusted (`window_reachability_pass = True`). `win_causal_k5pct` (`30` heads = `1.875%` of model in `L17, L18, L24`) clears raw magnitude/significance (`37.8%`, `p = 0.0059`), gain-invariance (`26.0%`, `p = 0.0088`), both orders (`order_ab = +0.365` `p = 0.0146`, `order_ba = +0.375` `p = 0.0205`), max individual random arm, and hygiene, and exceeds screen-loser `rand_win_norm_exact` (`10.6%` raw / `15.8%` gain-adj; discovery chunk sums `+0.328` selected vs `-0.182` unselected) and unscreened random mean (`21.1%`, excess `+0.163` = `16.7%` of gap) in point estimate, but fails specifically on the four paired control-specificity sub-gates (`cond_vs_random_raw = False`, `cond_vs_random_gain_adj = False`, `cond_vs_norm_exact_raw = False`, `cond_vs_norm_exact_gain_adj = False`) at `n = 12` (`vs_random` `p = 0.0713` raw / `0.1792` gain-adj; `vs_norm_exact` `p = 0.0625` raw / `0.3506` gain-adj). Per preregistration, this exploratory null rules out large sparse excess (`>= d_z = 0.887`) at `n = 12` under a weak discovery baseline (`p = 0.0776`) rather than proving zero sparse structure on 14B; sealed layer specificity was likewise not tested.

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

| Model | Individual Random Contrast | Overlap w/ Primary | Random Arm Raw Red. | Raw Diff (Exact p) | Raw Favor Primary | Gain-Adj Diff (Exact p) | GA Favor Primary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | win_causal_k5pct - rand_win_layer_s0 | 36/96 (37.5%) | 9.0% | +0.609 (p=0.0005) | 12/12 | +0.480 (p=0.0005) | 12/12 |
| Qwen2.5-72B-Instruct | win_causal_k5pct - rand_win_layer_s1 | 38/96 (39.6%) | 40.1% | +0.161 (p=0.0859) | 7/12 | +0.161 (p=0.0889) | 7/12 |
| Qwen2.5-72B-Instruct | win_causal_k5pct - rand_win_layer_s2 | 36/96 (37.5%) | 27.4% | +0.344 (p=0.0054) | 10/12 | +0.299 (p=0.0103) | 10/12 |
| Qwen3-14B | win_causal_k5pct - rand_win_layer_s0 | 8/30 (26.7%) | 26.6% | +0.109 (p=0.3008) | 6/12 | +0.076 (p=0.4683) | 7/12 |
| Qwen3-14B | win_causal_k5pct - rand_win_layer_s1 | 11/30 (36.7%) | 13.8% | +0.234 (p=0.0181) | 9/12 | +0.157 (p=0.0522) | 7/12 |
| Qwen3-14B | win_causal_k5pct - rand_win_layer_s2 | 10/30 (33.3%) | 22.9% | +0.146 (p=0.1396) | 8/12 | +0.094 (p=0.2905) | 8/12 |

### 4.3 Per-Scenario, Per-Domain & Margin-Shift Consistency (`win_causal_k5pct`, `sec1_sealed`)

On primary confirmatory 72B, `win_causal_k5pct` reduces the role gap on **`12/12` raw / `11/12` gain-adjusted scenarios**, equally across both held-out domains (`tree_surgery +0.760`, `foundry_floor +0.719`), remains strongly positive under leave-one-out (`[+0.670, +0.801]`) and even after dropping the top two scenarios (`+0.600`), shifts both role margins symmetrically toward `bland` (`role_a +1.141 -> +0.781`, `role_b -0.302 -> +0.078`, `bland = +0.245`) with minimal letter-bias shift (`+0.010`), and maintains near-exact displacement-norm parity on sealed data (`sealed z_disp_norm ratio = 0.980`).

| Model | Scenarios > 0 | Sealed Domains | Leave-One-Out Range (Drop Top-2) | Option Orders (Exact p) | Role Margins Toward Bland | Letter-Bias Shift | Sealed z_disp Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 12/12 raw / 11/12 GA | tree +0.760 / foundry +0.719 | [+0.670, +0.801] (drop-2: +0.600) | ab +0.667 (p=0.0010) / ba +0.812 (p=0.0005) | a: +1.141->+0.781; b: -0.302->+0.078 (bland +0.245) | +0.010 | 0.980 |
| Qwen3-14B | 10/12 raw / 9/12 GA | tree +0.281 / foundry +0.458 | [+0.307, +0.420] (drop-2: +0.275) | ab +0.365 (p=0.0146) / ba +0.375 (p=0.0205) | a: +1.161->+0.776; b: +0.182->+0.167 (bland +0.188) | +0.091 | 0.950 |

## 5. Statistical Power, `n = 12` MDE & Full-Gate Power at the 25% Floor

On `n = 12` sealed scenarios (`4,096` exact two-sided sign-flip permutations, `alpha = 0.05`), the 80%-power sign-flip MDE is **`d_z_80 = 0.887`**. Realized combined magnitude-plus-significance full-gate power right at the `25%` reduction floor is **`46.1%`** on 72B (`80%` full-gate MDE `0.506` nats / `35.1%` of ceiling) and **`46.6%`** on 14B (`80%` full-gate MDE `0.340` nats / `34.7%` of ceiling). Note (N7): realized 72B full-gate power (`46.1%`, using realized paired `SD = 0.528`) is higher than the preregistered `~32%` estimate, which used M022's clean-gap `SD = 0.744` as a pre-run stand-in.

| Model | Primary Arm | n | Sign-Flip d_z_80 | Paired SD | 80% Sign-Flip MDE (% Ceil) | Full-Gate Power @ 25% Floor | 80% Full-Gate MDE (% Ceil) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | win_causal_k5pct | 12 | 0.887 | 0.528 | 0.468 (32.4%) | 46.1% | 0.506 (35.1%) |
| Qwen3-14B | win_causal_k5pct | 12 | 0.887 | 0.351 | 0.311 (31.8%) | 46.6% | 0.340 (34.7%) |

## 6. Chronological Execution Provenance & Verification

All 6 strictly serial Free-NDIF invocations ran with max_concurrent_ndif_clients = 1 (Stage 1 pre-flight on Qwen3-14B and Qwen2.5-72B-Instruct, full scan on Qwen3-14B, and 3 strictly serial resumed attempts on Qwen2.5-72B-Instruct under shared Free NDIF queue congestion). Qwen3-14B completed 187/187 unique shards in 2 invocations (11 + 176) with 0 automatic retries and 0 timeouts. Qwen2.5-72B-Instruct completed 239/239 unique shards across 4 invocations (11 Stage 1 + 31 Attempt 1 [3600s deadline] + 57 Attempt 2 [3600s deadline] + 140 Attempt 3 [--timeout 7200, procedural deviation from preregistered timeout_seconds=3600 with zero effect on results or shard contents, exit 0]), with 12 automatic transient NDIF queue/HTTP retries and 2 in-flight jobs interrupted at the 3600s worker deadlines (253 received / 239 completed on 72B; 440 total received / 426 unique completed shards across both models). HF_HOME cache hash remained byte-identical (e188684a302d2891bdc89071f7b79e3ba33b05e075bf1130223b0119a4f120ac) before and after all live runs (0 local weight downloads).

| Milestone | UTC Timestamp | Details / Pin |
| --- | --- | --- |
| Verified base commit on main | — | 5ace1b837821ace23823cea5146f1ab8b2a31853 |
| Preregistration v1 recorded / committed / pushed (frozen) | 2026-12-25T17:32:05Z / 2026-12-25T17:32:57Z / 2026-12-25T17:32:59.165037340Z | fefac96c74df19d83cc677c6353cef604c24e162 (sha bab0af188173a400...) |
| Offline --dry-run (HF_HUB_OFFLINE=1) | 2026-12-25T17:33:07.877128426Z -> 2026-12-25T17:33:11.392740537Z | exit=0, 72B=239 / 14B=187 (426 total), all_s1_lengths_equal=True |
| stage1_preflight (Qwen3-14B, timeout=3600s) | 2026-12-25T17:33:26.649827571Z -> 2026-12-25T17:34:19.523246728Z | exit=0, completed=11/11 recv, retries=0, cum_shards=11 |
| stage1_preflight (Qwen2.5-72B-Instruct, timeout=3600s) | 2026-12-25T17:34:33.289690126Z -> 2026-12-25T17:50:37.470041805Z | exit=0, completed=11/11 recv, retries=0, cum_shards=11 |
| full_scan_resumed (Qwen3-14B, timeout=3600s) | 2026-12-25T17:50:57.875950178Z -> 2026-12-25T17:58:22.625080216Z | exit=0, completed=176/176 recv, retries=0, cum_shards=187 |
| full_scan_resumed_attempt1 (Qwen2.5-72B-Instruct, timeout=3600s) | 2026-12-25T17:58:32.139526425Z -> 2026-12-25T18:58:33.692183000Z | exit=1, completed=31/33 recv, retries=1, cum_shards=42; Exceeded 3600s per-attempt worker deadline under Free NDIF queue congestion; 31 new immutable shards preserved. |
| full_scan_resumed_attempt2 (Qwen2.5-72B-Instruct, timeout=3600s) | 2026-12-25T18:59:05.049569412Z -> 2026-12-25T19:59:08.041562000Z | exit=1, completed=57/63 recv, retries=5, cum_shards=99; Exceeded 3600s per-attempt worker deadline under Free NDIF queue congestion (4 queue-timeout retries + 1 HTTP retry); 57 new immutable shards preserved. |
| full_scan_resumed_attempt3 (Qwen2.5-72B-Instruct, timeout=7200s) | 2026-12-25T19:59:22.026992723Z -> 2026-12-25T21:38:18.363891969Z | exit=0, completed=140/146 recv, retries=6, cum_shards=239; Completed all remaining 140 shards (239/239 total) with --timeout 7200 (procedural deviation from preregistered timeout_seconds=3600, zero effect on results/shards); 6 automatic 300s queue-timeout retries. |
| Offline --analyze-only replay (HF_HUB_OFFLINE=1) | 2026-12-25T21:38:31.294036757Z -> 2026-12-25T21:38:39.080099154Z | 72B max_abs_diff=0.000e+00, 14B max_abs_diff=0.000e+00 |

### Reproduction & Audit Commands

```bash
# Public bundle audit (recursive field-by-field scale_summary verification vs per-model JSONs)
HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=src \
  /home/mykola/bombadil-labs/model-research/.venv312/bin/python studies/M024/verify.py

# Full private-shard --analyze-only replay & complete recursive audit_diagnostics verification
HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=src \
  /home/mykola/bombadil-labs/model-research/.venv312/bin/python studies/M024/verify.py \
  --cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m024

# Offline audit test suite
HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=src \
  /home/mykola/bombadil-labs/model-research/.venv312/bin/python -m pytest studies/M024/test_audit.py -v
```
