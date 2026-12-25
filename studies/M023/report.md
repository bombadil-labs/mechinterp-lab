# M023 Full Technical Report — 72B Role Retrieval: Distributed s1_history Span Routing & Sparse Attention-Head Knockout Live Free-NDIF Study

## 1. Study Scope, Pre-Data v1->v2 Amendment & Governance

- **Study ID:** `M023` (`archetype-hunt`, `CACHE_REVISION = 3`)
- **Base commit (PR #126 zero-`.weight` Revision 3 engine merged to `main`):** `19a2fd9e94eab3fc863ea5b7d79322fc54abfce7`
- **Preregistration v1 pre-flight chronology (B7):** Committed `2026-12-25T15:31:42Z` / pushed `2026-12-25T15:31:44.009490074Z` (`f19eafe81ce3c7325890ae4db9509b0b8c6c802b`, SHA-256 `a3998300b64683071edb024fea0b1214a50eee6b23931ba23a54fa21d3d290b1`). After a clean offline v1 `--dry-run` (`15:31:53.073Z -> 15:31:56.565Z`), three pre-flight attempts ran on `Qwen/Qwen3-14B --stage1-only`: (1) `15:32:07.045Z` exited locally (~2s, estimated finish `15:32:09Z`) with `OfflineModeIsEnabled` inside `nnsight` `to_model_key()` (`0` NDIF jobs, `0` cache files); (2) `15:33:43.761Z -> 15:33:53.762Z` (`task-66.log` exact mtime, killed `15:34:03Z` during retry-1 backoff) wrote the revision-2 manifest `sec1_matched_positive-18.json` and `scan.lock` at `15:33:49.175Z` before immediate NDIF auth rejection (`Missing or invalid API key` in a non-interactive shell; `0` accepted/queued NDIF jobs, `0` shards); (3) `15:34:32.073Z -> 15:36:02.450Z` (`task-77.log` exact mtime; interactive shell with `NDIF_API_KEY`) updated revision-2 `identity.json` at `15:34:38.385Z` and submitted **`1` accepted NDIF job** (`92a5682ad0c24dafbd332276b6605c31`), which aborted fail-closed after 1m 22s on `SandboxModelActor` meta-weight isolation (`NotImplementedError: Cannot copy out of meta tensor; no data!` on `lm_head.weight`), writing `0` `.npz` shards and exposing `0` results. `o_proj.inputs[0][0]`, `mlp.output`, `blocks.output`, `final_norm.inputs[0][0]`, and `lm_head.output` executed cleanly across all 40 layers.
- **Preregistration v2 (frozen pre-data amendment & P7 timestamp note):** Committed `2026-12-25T15:55:53Z` / pushed `2026-12-25T15:55:54.959107126Z` (`19c98e38750a24247e13fd4e5e47d048c5a6cf2c`, SHA-256 `dba7bfd3aad8d560501dd462ba2bc11468ee1000f769b9a90b6700fb704f48c9`) BEFORE any Revision 3 `--dry-run` or live NDIF call. Note (P7): `studies/M023/preregistration.json` (frozen untouched at `19c98e38`) carries a manually rounded `recorded_at_utc` of `2026-12-25T15:56:00Z`, 7 seconds after its git commit (`15:55:53Z`) and 5 seconds after GitHub push (`15:55:54.959Z`). Pins the Opus-5.6-verified PR #126 Revision 3 engine (`m023_role_retrieval_metrics.py` SHA-256 `5a3e00e728d2c152c2ce933403cdc3ad8527e775fb25abe3c9e332a075534573`, `ndif_m023_role_retrieval_scan.py` SHA-256 `c5b44d13cdb1acee3a07edfcecfc331d1fb693ddd8c27395a50d19089b87075c`), battery `role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`), and all Opus 5.6 epistemological scope clauses.
- **Execution & budget:** `preset = m023_core` (`Qwen/Qwen2.5-72B-Instruct`, `Qwen/Qwen3-14B`), `batch_size = 18` (scenario-intact), `seed = 42`, `max_concurrent_ndif_clients = 1`. Offline `--dry-run` (`HF_HUB_OFFLINE=1`) verified exact `204` batches/model (`14` Stage 1 + `2` Stage 0 + `68` Stage 2A discovery + `84` Stage 2A sealed + `36` Stage 2B sealed) and `all_s1_lengths_equal = True`.
- **Live Free-NDIF & offline replay:** `408/408` Revision 3 jobs completed (`14` Stage 1 + `190` resumed Stage 0/2 per model, `0` retries, `0` timeouts, `0` model re-runs; plus `1` aborted v1 pre-flight job = `409` total accepted NDIF jobs), `$0` NDIF, `0.00 CU` Colab, `0` local weight downloads (`cache/hf` hash `be82518cfce4076b6a9f95eca7f69069446e2551fbd081a656d17a110ea1ab84` byte-identical before and after; `HF_HUB_OFFLINE` unset solely during live `nnsight 0.8.4` `to_model_key()` metadata canonicalization with `dispatch=False`). Offline `--analyze-only` replay (`HF_HUB_OFFLINE=1`) reproduced both model JSONs from `/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m023` with `max_abs_diff = 0.000e+00` (72B) and `0.000e+00` (14B).
- **Independent review:** `M023-T3` is `verified` across 3 rounds by **Claude Opus 5.6** at exact commit `2f311a2a2558b857943826aa16b48c89e0723d53` (PR #127); overall study verdict is `verified`.

| Model | Arch | Live Jobs | Clean Gap | L_read / L_s1* | 2x2 Outcome (Gate Label) | Test A Sublabel | Test A | Test A2 | Test B | All-Heads Reach |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 80L x 64H | 204 (14+190) | +1.443 | L30 / L20 | distributed_non_sparse_s1_retrieval | order_sensitive_distributed_s1_span | PASS | FAIL | FAIL | PASS |
| Qwen3-14B | 40L x 40H | 204 (14+190) | +0.979 | L10 / L15 | distributed_non_sparse_s1_retrieval | order_sensitive_distributed_s1_span | PASS | FAIL | FAIL | PASS |

## 2. Stage 0/1 Guards, Behavioral Baselines & Zero-`.weight` Layer Attribution

### 2.1 Stage 0 Zero-Hook & Stage 1 Singleton / Residual-Stream Conservation Guards

Max singleton logit differences sit at `0.125` (`sec1` on both models, `sec2` on 14B) and `0.250` (`sec2` on 72B), well within the `0.500` guard. Note on bf16 ULP (B6 / R2-1): for logits in `[16, 32)` (e.g., 72B `sec2` shortest row: batched `28.875/29.000` vs singleton `29.125/29.250`, both on the `0.125` ULP grid), the bf16 ULP is `0.125`, so `0.250` on 72B `sec2` is a **two-step (two-ULP)** max singleton logit difference rather than a single ULP. All singleton residual cosines exceed `0.99995`, all `z_last`/`z_s2` energy cosines exceed `0.99976`, all full-pass residual-stream conservation cosines exceed `0.99995` (`max_rel_err <= 0.00983`, well inside `>= 0.995` and `<= 0.10`), and Stage 0 zero-hook drift is exact `0.000` on both swap and knockout hooks.

| Model | Stage 1 Pass | Singleton Min Cos | Max Singleton Logit Diff | Mass Diff | z_last / z_s2 Cos | Conserv Min Cos | Conserv Max RelErr | Stage 0 Zero-Hook (Swap / KO) | Guard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | sec1_matched_positive | 0.999957 | 0.125 (batched 27.250/29.000 vs singleton 27.375/29.000) | 0.0001 | 0.99984 / 0.99989 | 0.999954 | 0.00983 | 0.000 / 0.000 | PASS |
| Qwen2.5-72B-Instruct | sec2_matched_positive | 0.999988 | 0.250 (batched 28.875/29.000 vs singleton 29.125/29.250) | 0.0003 | 0.99988 / 0.99998 | 0.999967 | 0.00824 | 0.000 / 0.000 | PASS |
| Qwen3-14B | sec1_matched_positive | 0.999994 | 0.125 (batched 23.750/25.500 vs singleton 23.625/25.375) | 0.0045 | 0.99987 / 0.99994 | 0.999982 | 0.00943 | 0.000 / 0.000 | PASS |
| Qwen3-14B | sec2_matched_positive | 0.999994 | 0.125 (batched 24.250/25.750 vs singleton 24.250/25.625) | 0.0003 | 0.99976 / 0.99994 | 0.999988 | 0.00730 | 0.000 / 0.000 | PASS |

### 2.2 Stage 1 Behavioral Baselines (All 4 Splits; `matched_positive`: `mentor` vs `protective_guardian`)

Note on domain exchangeability & `sec2` power: each Section 1 split (`sec1_sealed`, `sec1_discovery`) has `n = 12` scenarios from 2 domains (6 each), treated as exchangeable by the exact two-sided sign-flip test (`4,096` permutations). Each Section 2 1P-bridge split has `n = 6` scenarios from 1 domain (`64` permutations, minimum attainable two-sided `p = 2/64 = 0.03125`).

| Model | Split | n | M(role_a) | M(role_b) | M(bland) | Role Gap [95% CI] | Exact p | order_ab / order_ba | Answer Mass | Non-Role / Letter RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | sec1_sealed | 12 | +1.141 | -0.302 | +0.245 | +1.443 [+1.073, +1.833] | 0.0005 | +1.323 / +1.562 | 0.970 | 0.882 / 0.744 |
| Qwen2.5-72B-Instruct | sec1_discovery | 12 | +1.328 | +0.422 | +0.271 | +0.906 [+0.271, +1.562] | 0.0254 | +0.938 / +0.875 | 0.962 | 1.356 / 1.019 |
| Qwen2.5-72B-Instruct | sec2_sealed | 6 | +0.292 | -0.302 | -0.229 | +0.594 [-0.281, +1.417] | 0.2812 | +0.708 / +0.479 | 0.914 | 0.979 / 1.080 |
| Qwen2.5-72B-Instruct | sec2_discovery | 6 | +0.302 | -0.396 | -0.344 | +0.698 [+0.104, +1.323] | 0.1250 | +0.854 / +0.542 | 0.941 | 0.802 / 0.897 |
| Qwen3-14B | sec1_sealed | 12 | +1.161 | +0.182 | +0.188 | +0.979 [+0.552, +1.422] | 0.0029 | +0.865 / +1.094 | 0.971 | 1.148 / 1.039 |
| Qwen3-14B | sec1_discovery | 12 | +0.453 | +0.016 | -0.021 | +0.438 [+0.042, +0.865] | 0.0776 | +0.438 / +0.438 | 0.980 | 1.134 / 1.004 |
| Qwen3-14B | sec2_sealed | 6 | +0.865 | +0.156 | +0.396 | +0.708 [+0.292, +1.157] | 0.0625 | +0.667 / +0.750 | 0.986 | 1.550 / 1.551 |
| Qwen3-14B | sec2_discovery | 6 | -0.354 | -0.792 | -0.698 | +0.438 [+0.156, +0.656] | 0.0625 | +0.125 / +0.750 | 0.976 | 1.123 / 1.219 |

### 2.3 Zero-`.weight` Layer-Level Attention vs MLP Attribution & Late-Layer Concentration (B5)

Per Opus 5.6's review of PR #126, layer-level `attn_vs_mlp_energy_share` and `*_positive_share` are reported as primary diagnostics rather than raw `attn_vs_mlp_decision_share`. Across all 4 splits of both models, `attention_positive_share` and `mlp_positive_share` are `None` (zero layers had positive net order-flipping decision dot-product at `stem_last`, because order-invariant role-difference components dominate layer-output dot products). **Exact definition & late-layer concentration (B5):** the `89.9%` (72B) / `83.4%` (14B) MLP figure is strictly the **sum of per-layer output squared-norm differences at `stem_last` only** (NOT a direct logit attribution share). Moreover, it is overwhelmingly concentrated at the top of the network: the **final MLP layer alone** supplies `52.1%` (72B) / `40.2%` (14B) of that total sum, and the **last 5 layers** supply `79.4%` (72B) / `75.4%` (14B); excluding the last 5 layers, attention's squared-norm share rises from `10.1% -> 27.8%` on 72B and `16.6% -> 29.4%` on 14B.

| Model | Split | Resid Conserv Cos | Resid Max RelErr | Attn Sq-Norm Share (stem_last) | MLP Sq-Norm Share (stem_last) | Positive Decision Share | Raw Decision Share (Ref Only) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | sec1_sealed | 0.999962 | 0.00901 | 10.1% | 89.9% | none (0 pos layers) | 14.6% / 85.4% |
| Qwen2.5-72B-Instruct | sec1_discovery | 0.999954 | 0.00983 | 7.7% | 92.3% | none (0 pos layers) | 8.9% / 91.1% |
| Qwen2.5-72B-Instruct | sec2_sealed | 0.999967 | 0.00824 | 5.6% | 94.4% | none (0 pos layers) | 6.4% / 93.6% |
| Qwen2.5-72B-Instruct | sec2_discovery | 0.999977 | 0.00790 | 3.5% | 96.5% | none (0 pos layers) | 4.1% / 95.9% |
| Qwen3-14B | sec1_sealed | 0.999988 | 0.00823 | 16.6% | 83.4% | none (0 pos layers) | 15.3% / 84.7% |
| Qwen3-14B | sec1_discovery | 0.999982 | 0.00943 | 15.1% | 84.9% | none (0 pos layers) | 14.2% / 85.8% |
| Qwen3-14B | sec2_sealed | 0.999988 | 0.00699 | 19.1% | 80.9% | none (0 pos layers) | 20.0% / 80.0% |
| Qwen3-14B | sec2_discovery | 0.999989 | 0.00730 | 13.3% | 86.7% | none (0 pos layers) | 13.0% / 87.0% |

| Model | All-Layer Attn / MLP Sq-Norm Share | Final MLP Layer Share | Last-5 Layers Total Share | Last-5 MLP Share | Excl. Last-5 Attn / MLP Share |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 10.1% / 89.9% | 52.1% | 79.4% | 75.0% | 27.8% / 72.2% |
| Qwen3-14B | 16.6% / 83.4% | 40.2% | 75.4% | 66.1% | 29.4% / 70.6% |

## 3. Stage 2A — Discovery Target Freeze, Distributed `s1_history` Swap (Test A) & Linear Clamp (Test A2)

### 3.1 Strictly Discovery-Only 9-Layer `s1_full_swap` Curve & `h_s1_mean` LODO

Both models show a sharp mid-depth phase transition in `sec1_discovery` (P2 exact values): on `Qwen2.5-72B-Instruct`, `s1_full_swap` discovery reversal is `100.0%` at `L0`, `110.9%` at `L10`, `145.4%` at `L20`, and `120.1%` at `L30` (`L_read = L30`, `37.5%` depth; discovery `L30` reversal `+1.089`, `p = 0.0005`), decaying across `L40` (`59.2%`) and `L50` (`-21.3%`) to saturate at `-102.3%` by `L60` (role information already read out into `s2_dilemma`). On `Qwen3-14B`, discovery reversal is `100.0%` at `L0`, `90.5%` at `L5`, and `142.9%` at `L10` (`L_read = L10`, `25.0%` depth), dropping to `45.2%` at `L15`, `-40.5%` at `L20`, and `-103.6%` by `L25`. **14B depth caveat (P1):** on `Qwen3-14B`, `L10` (`25.0%` depth) is the shallowest eligible grid layer and the only grid layer qualifying as `L_read`; furthermore, 14B's `sec1_discovery` clean gap (`p = 0.0776`) and `L10` discovery reversal (`+0.625`, `p = 0.0693`) are both non-significant, so 14B's `102.7%` sealed restoration at `25%` depth provides weaker mid-network localization evidence than 72B's `L30` (`37.5%` depth). Both `L == 0` and `L == n_layers` are excluded from `L_read` and `L_s1_star` selection.

| Model | Layer | Depth | Disc Swap Reversal | Disc Restoration | L_read Eligible | Disc h_s1 LODO Scale | Selected Role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | L0 | 0.0% | +0.906 | 100.0% | no | — | — |
| Qwen2.5-72B-Instruct | L10 | 12.5% | +1.005 | 110.9% | no | — | — |
| Qwen2.5-72B-Instruct | L20 | 25.0% | +1.318 | 145.4% | yes | 3.94 (AUROC 0.903) | L_s1_star |
| Qwen2.5-72B-Instruct | L30 | 37.5% | +1.089 | 120.1% | yes | 3.43 (AUROC 1.000) | L_read |
| Qwen2.5-72B-Instruct | L40 | 50.0% | +0.536 | 59.2% | yes | 3.07 (AUROC 0.972) | — |
| Qwen2.5-72B-Instruct | L50 | 62.5% | -0.193 | -21.3% | yes | 2.47 (AUROC 0.972) | — |
| Qwen2.5-72B-Instruct | L60 | 75.0% | -0.927 | -102.3% | yes | 2.50 (AUROC 0.972) | L_late |
| Qwen2.5-72B-Instruct | L70 | 87.5% | -0.885 | -97.7% | yes | 1.23 (AUROC 0.819) | — |
| Qwen2.5-72B-Instruct | L80 | 100.0% | -0.906 | -100.0% | no | — | — |
| Qwen3-14B | L0 | 0.0% | +0.438 | 100.0% | no | — | — |
| Qwen3-14B | L5 | 12.5% | +0.396 | 90.5% | no | — | — |
| Qwen3-14B | L10 | 25.0% | +0.625 | 142.9% | yes | 3.62 (AUROC 0.861) | L_read |
| Qwen3-14B | L15 | 37.5% | +0.198 | 45.2% | yes | 3.94 (AUROC 1.000) | L_s1_star |
| Qwen3-14B | L20 | 50.0% | -0.177 | -40.5% | yes | 3.81 (AUROC 1.000) | — |
| Qwen3-14B | L25 | 62.5% | -0.453 | -103.6% | yes | 3.35 (AUROC 1.000) | — |
| Qwen3-14B | L30 | 75.0% | -0.432 | -98.8% | yes | 3.31 (AUROC 1.000) | L_late |
| Qwen3-14B | L35 | 87.5% | -0.438 | -100.0% | yes | 2.95 (AUROC 1.000) | — |
| Qwen3-14B | L40 | 100.0% | -0.438 | -100.0% | no | — | — |

### 3.2 Sealed Test A Arms, Scrambled Component (B2) & Half-Span Asymmetry (B3)

Every Test A arm passed both fluency and live-sentinel drift checks on both models. Notice also the discovery-to-sealed drop on `s1_full_swap_bidirectional` (P3): bidirectional reversal drops from `120.1%` (discovery) to `40.4%` (sealed, `+0.583` nats, `p = 0.0029`) on 72B and from `142.9%` (discovery) to `95.7%` (sealed, `+0.938` nats, `p = 0.0020`) on 14B.

- **`Qwen2.5-72B-Instruct` (`L_read = L30`):** `s1_full_swap` restores `+0.922` nats (`63.9%`, `p = 0.0005`), beating all four pre-registered localization controls (`s1_end`, `s2_name`, `s1_first_half`, `s1_second_half`) and `s1_scrambled_swap`. **Substantial order-insensitive component (B2):** `s1_scrambled_swap` independently clears every base-pass criterion (`+0.500` nats / `34.7%`, `p = 0.0005`), meaning **`54.2%` of the full-swap effect survives token-order scrambling**, and `s1_second_half_swap` vs `s1_scrambled_swap` is statistically indistinguishable (post-hoc diff `+0.148` nats, `p = 0.2744`). **Half-span asymmetry & non-significant super-additivity (B3):** 72B is strongly second-half-weighted (`s1_second_half_swap` `+0.648` / `44.9%`, `p = 0.0005` beats `s1_first_half_swap` `+0.120` / `8.3%`, `p = 0.1621` by post-hoc `+0.529` nats, `p = 0.0098`); meanwhile the point-estimate excess `s1_full_swap - (first_half + second_half) = +0.154` nats does **not** clear `p <= 0.05` (post-hoc **`p = 0.0581`**). Single-token swaps at `s1_end` (`+0.026`) and `s2_name` at `L30` (`+0.010`) — plus separate late diagnostic arm `s2_name_full_swap_late` at `L60` (`+0.005`, post-hoc full vs late `+0.917`, `p = 0.0005`) — are all null (`< 2%` of ceiling). Test A gain diagnostic: `lambda_bland_non_role_mean = 1.070`, `lambda_bland_letter_mean = 1.042`.
- **`Qwen3-14B` (`L_read = L10`):** `s1_full_swap` restores `+1.005` nats (`102.7%`, `p = 0.0020`). `s1_scrambled_swap` independently clears base-pass (`+0.286` / `29.3%`, `p = 0.0479`, **`28.5%`** of full swap), while `s1_second_half_swap` (`+0.661` / `67.6%`) exceeds `s1_scrambled_swap` (post-hoc `+0.375`, `p = 0.0469`). Both halves independently clear base-pass (`s1_first_half_swap = +0.292` / `29.8%`, post-hoc second vs first half `+0.370`, `p = 0.1479`), `s1_full_swap` significantly beats both halves (`p = 0.0059` and `0.0078`), and `s1_full_swap - (first_half + second_half) = +0.052` (`p = 0.7188`). Separate diagnostic arm `s2_name_full_swap_late` at `L30` is `+0.021` (post-hoc full vs late `+0.984`, `p = 0.0015`). Test A gain diagnostic: `lambda_bland_non_role_mean = 1.115`, `lambda_bland_letter_mean = 1.043`.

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

### 3.3 Test A Paired Specificity Contrasts (Pre-Registered + Post-Hoc Diagnostics)

| Model | Paired Contrast | Status | Delta [95% CI] | Paired d | Exact p | Gate / Role |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_end | preregistered | +0.896 [+0.630, +1.188] | 1.76 | 0.0005 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s2_name | preregistered | +0.911 [+0.640, +1.162] | 1.92 | 0.0005 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_first_half | preregistered | +0.802 [+0.536, +1.062] | 1.69 | 0.0005 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_second_half | preregistered | +0.273 [+0.125, +0.458] | 0.88 | 0.0059 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_scrambled | preregistered | +0.422 [+0.265, +0.568] | 1.46 | 0.0015 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s2_name_late (post hoc) | post hoc | +0.917 | — | 0.0005 | diagnostic |
| Qwen2.5-72B-Instruct | s1_second_half_vs_first_half (post hoc) | post hoc | +0.529 | — | 0.0098 | diagnostic |
| Qwen2.5-72B-Instruct | s1_second_half_vs_scrambled (post hoc) | post hoc | +0.148 | — | 0.2744 | diagnostic |
| Qwen2.5-72B-Instruct | s1_full_minus_(first+second) (post hoc) | post hoc | +0.154 | — | 0.0581 | diagnostic |
| Qwen3-14B | s1_full_vs_s1_end | preregistered | +1.000 [+0.552, +1.469] | 1.16 | 0.0020 | PASS |
| Qwen3-14B | s1_full_vs_s2_name | preregistered | +0.969 [+0.500, +1.443] | 1.11 | 0.0020 | PASS |
| Qwen3-14B | s1_full_vs_s1_first_half | preregistered | +0.714 [+0.276, +1.208] | 0.86 | 0.0059 | PASS |
| Qwen3-14B | s1_full_vs_s1_second_half | preregistered | +0.344 [+0.167, +0.510] | 1.08 | 0.0078 | PASS |
| Qwen3-14B | s1_full_vs_s1_scrambled | preregistered | +0.719 [+0.344, +1.094] | 1.03 | 0.0049 | PASS |
| Qwen3-14B | s1_full_vs_s2_name_late (post hoc) | post hoc | +0.984 | — | 0.0015 | diagnostic |
| Qwen3-14B | s1_second_half_vs_first_half (post hoc) | post hoc | +0.370 | — | 0.1479 | diagnostic |
| Qwen3-14B | s1_second_half_vs_scrambled (post hoc) | post hoc | +0.375 | — | 0.0469 | diagnostic |
| Qwen3-14B | s1_full_minus_(first+second) (post hoc) | post hoc | +0.052 | — | 0.7188 | diagnostic |

### 3.4 Secondary Test A2 — Scoped Linear `s1_history` Span Clamp (`s1_span_linear_clamp`; B4)

**Exact scope (B4):** This Test A2 null is strictly scoped to **this discovery-mean direction (`v_s1_role`), at this layer (`L20` on 72B; `L15` on 14B), at dose `<= 4.0x`, at `n = 12`** — it does not rule out all rank-1 linear interventions at other layers, higher doses, or differently estimated directions. Three specific limitations apply: (a) `m = 4.0x` sits at the **upper edge of the dose grid** `(0.5x, 1.0x, 2.0x, 4.0x)` on both models with raw discovery bland swings still rising monotonically (while 72B's gain-invariant calibration score is non-monotone across `0.5x-4.0x`: `-0.008, -0.081, -0.058, +0.184`); (b) on 14B, `L_s1_star = L15` is **after** `L_read = L10` (where even full-vector discovery swap drops to `45.2%`), and 14B's sealed clamp clears raw additive (`39.2%`, `p = 0.0015`) and bland (`+0.339`, `p = 0.0039`) thresholds while failing BOTH specificity controls (`vs_random_clamp = +0.141`, `p = 0.2148`; `vs_wrong_span_clamp = +0.010`, `p = 0.9551`); and (c) on 72B, the additive swing is a **near miss** (`+0.325` nats / `22.6%`, `p = 0.0200`, just below the `25%` floor, while failing `bland_swing = +0.068`, `p = 0.3857` and both specificity controls).

| Model | Calibrated Clamp | Cal | Additive Swing (Rest, p) | Bland Swing (p) | vs Random Clamp (p) | vs Wrong-Span Clamp (p) | Add | Bland | vs Rand | vs Wrong | Test A2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | L20 (m=4.0x, a=13.66) | PASS | +0.325 (22.6%, p=0.0200) | +0.068 (p=0.3857) | +0.115 (p=0.4058) | +0.052 (p=0.6387) | FAIL | FAIL | FAIL | FAIL | FAIL |
| Qwen3-14B | L15 (m=4.0x, a=42.47) | PASS | +0.384 (39.2%, p=0.0015) | +0.339 (p=0.0039) | +0.141 (p=0.2148) | +0.010 (p=0.9551) | PASS | PASS | FAIL | FAIL | FAIL |

## 4. Stage 2B — Sparse Attention-Head Counterfactual `bland` Knockout (Test B)

### 4.1 Head-Mask Degeneracy, Readout-Window Miss (B1), Reachability (P5) & Norm-Ratio Audit (P4)

- **Head-mask degeneracy & post-readout window miss (B1):** `z_last_decision_raw` is a **signed** pre-`o_proj` order-flipping alignment metric (`-(dz_ab . dz_ba)` at `stem_last`) — NOT unsigned — and it is negative on almost every head: only **`6/5120`** heads on 72B and **`0/1600`** heads on 14B have a positive discovery mean. Consequently, `top_decision_k5pct` picks mostly least-negative (near-zero-shift) heads carrying only **`0.4210%`** of all-head `s2` role-shift energy (`0.094x` average `stem_last` energy) on 72B and **`0.0085%`** (`4.12e-05x` average `stem_last` energy) on 14B, making the decision half of `top_union_k5pct` (`128/256` on 72B; `40/80` on 14B) near-placebo. Meanwhile unnormalized `z_s2_energy_raw` concentrates heavily in post-readout late layers: inside the causal readout windows inferred from the discovery swap curve (`blocks 30-59` on 72B; `blocks 10-24` on 14B), `top_union_k5pct` places only **`5/256`** heads on 72B (`2` decision-half, `3` zsep-half; `120` before block 30, `131` in blocks 60-79) and **`5/80`** heads on 14B (all `5` from the near-zero decision half; `35` before block 10, `40` in blocks 25-39), while `top_zsep_k5pct` places only **`12/256`** (72B) and **`0/80`** (14B) inside the window; all random controls inherit the same post-readout layer histogram. **Therefore, Test B is uninformative about sparse attention heads inside the `L30-L60` (72B) / `L10-L25` (14B) readout window, and `"non_sparse"` in the frozen engine gate label `distributed_non_sparse_s1_retrieval` is strictly the pre-registered gate name — NOT evidence against sparse head mediation inside the readout window.**
- **Gap-widening `top_zsep_k5pct`, norm mismatch & 14B random widening (P4):** Knocking out `top_zsep_k5pct` *widened* the sealed role gap by `37.2%` on 72B (`delta_gap = -0.536` nats, `p_holm = 0.0015`, gain-adjusted `-32.0%`; beats pooled random by post-hoc `-0.573` nats, `p = 0.0005`) and `21.3%` on 14B (`delta_gap = -0.208` nats, `p_holm = 0.0088`, gain-adjusted `-14.5%`; vs pooled random `-0.142`, `p = 0.0146`). Crucially, **no random arm matches `top_zsep_k5pct`'s high baseline bland norm** (`1.728x` on 72B / `1.906x` on 14B vs `<= 0.797x` / `<= 0.915x` for `rand_heads_norm_k5pct`). Furthermore, on 14B two of three layer-matched random arms also widened the gap (`rand_heads_k5pct_s0 = -14.9%`, `p = 0.0059`; `rand_heads_k5pct_s1 = -8.5%`, `p = 0.0391`) and `top_union_k5pct` did not significantly differ from `rand_heads_k5pct_s0` (post-hoc `-0.057` nats, `p = 0.1973`).
- **`all_heads_s2_bland` reachability framing (P5):** `all_heads_s2_bland` reduced the role gap by exact `100.0%` on both models with `0.000` sentinel drift (`sentinel_pass = True`). This `100.0%` collapse is mathematically expected by construction since `s1_history` can only reach `s2_dilemma` through attention; it is strictly a hook and causal-reachability validation check, NOT independent proof that attention heads carry the role signal.
- **`rand_heads_norm_k5pct` norm-matching ratio & overlap:** On `Qwen2.5-72B-Instruct`, `rand_heads_norm_k5pct` achieved `z_bland_norm_ratio_vs_top_union = 0.7969` (`4/256` overlap, vs `0.731-0.752` and `61-68/256` overlap for unconditioned random arms). On `Qwen3-14B`, `rand_heads_norm_k5pct` achieved `z_bland_norm_ratio_vs_top_union = 0.9146` (`20/80` overlap, vs `0.518-0.548` and `28-31/80` overlap for unconditioned random arms).

| Model | Pos z_last_dec Heads | top_dec_k5pct s2 Share (stem_last Ratio) | Readout Window | top_union In-Window | top_union Outside Window | top_zsep In-Window | top_dec In-Window |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 6/5120 | 0.4210% (0.094x) | blocks 30-59 | 5/256 (2 dec, 3 zsep) | 120 before / 131 after | 12/256 (244 after) | 6/256 |
| Qwen3-14B | 0/1600 | 0.0085% (4.12e-05x) | blocks 10-24 | 5/80 (5 dec, 0 zsep) | 35 before / 40 after | 0/80 (80 after) | 8/80 |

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

### 4.2 Exploratory 3P (`sec1`) vs 1P (`sec2`) Cross-Perspective Head Overlap & Norm Confound (P6)

Across both models and both splits, the unnormalized raw pre-`o_proj` head rankings (`z_last_decision_raw` and `z_s2_energy_raw`) show high cross-perspective correlation between 3P and 1P histories (`Spearman rho = 0.957` to `0.995`, top-5% Jaccard `0.695` to `0.818`; on 72B sealed `z_s2_energy_raw`, `rho = 0.9934`, Jaccard `0.747`). **Quantifying the baseline-scale confound (P6):** `z_s2_energy_raw` correlates tightly with per-head baseline activation norm `z_bland_norm` (`Spearman rho = 0.9779` sealed / `0.9791` discovery on 72B; `0.9606` / `0.9615` on 14B). Under bland-normalized `z_s2_energy_norm`, sealed 3P-vs-1P top-5% Jaccard drops sharply from **`0.747 -> 0.283`** on 72B (`rho = 0.8856`, `113/256` overlap) and from **`0.758 -> 0.553`** on 14B (`rho = 0.9526`, `57/80` overlap). Thus the high raw overlap reflects substantial shared per-head/per-layer baseline activation scale across perspectives rather than a shared sparse causal circuit.

| Model | Split | Pre-o_proj Head Metric | 3P vs 1P Spearman rho | Top-5% Overlap | Jaccard | Hypergeom p / Role |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | discovery | z_last_decision_raw | 0.9768 | 219/256 (of 5120) | 0.747 | 1.50e-302 |
| Qwen2.5-72B-Instruct | discovery | z_s2_energy_raw | 0.9917 | 214/256 (of 5120) | 0.718 | 1.81e-288 |
| Qwen2.5-72B-Instruct | sealed | z_last_decision_raw | 0.9678 | 210/256 (of 5120) | 0.695 | 1.30e-277 |
| Qwen2.5-72B-Instruct | sealed | z_s2_energy_raw | 0.9934 | 219/256 (of 5120) | 0.747 | 1.50e-302 |
| Qwen2.5-72B-Instruct | sealed | z_s2_energy_norm (bland-normalized) | 0.8856 | 113/256 (of 5120) | 0.283 | norm-confound check |
| Qwen3-14B | discovery | z_last_decision_raw | 0.9836 | 72/80 (of 1600) | 0.818 | 5.02e-106 |
| Qwen3-14B | discovery | z_s2_energy_raw | 0.9942 | 70/80 (of 1600) | 0.778 | 7.25e-100 |
| Qwen3-14B | sealed | z_last_decision_raw | 0.9573 | 67/80 (of 1600) | 0.720 | 2.78e-91 |
| Qwen3-14B | sealed | z_s2_energy_raw | 0.9950 | 69/80 (of 1600) | 0.758 | 6.33e-97 |
| Qwen3-14B | sealed | z_s2_energy_norm (bland-normalized) | 0.9526 | 57/80 (of 1600) | 0.553 | norm-confound check |

## 5. `n = 12` Minimum Detectable Effect (MDE) & Combined Full-Gate Power Disclosure

On `n = 12` sealed scenarios (`4,096` exact two-sided sign-flip draws, `alpha = 0.05`), the exact sign-flip 80%-power MDE is `d_z = 0.887`. Pre-run calibration against 72B's M022 clean-gap SD (`0.744`) placed a-priori combined magnitude+significance full-gate power right at the `25%` floor near `~32%`. Below are the exact observed paired-SD sign-flip MDEs and combined full-gate powers at the `25%` floor for both models (any null rules out large effects `>= d_z 0.887` rather than proving zero effect).

| Model | Primary Test | n | Sign-Flip d_z_80 | Paired SD | 80% Sign-Flip MDE (% Ceil) | Full-Gate Power @ 25% Floor | 80% Full-Gate MDE (% Ceil) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | Test A (s1_full_swap) | 12 | 0.887 | 0.459 | 0.407 (28.2%) | 48.7% | 0.477 (33.1%) |
| Qwen2.5-72B-Instruct | Test B (top_union_k5pct) | 12 | 0.887 | 0.161 | 0.142 (9.9%) | 49.8% | 0.400 (27.7%) |
| Qwen3-14B | Test A (s1_full_swap) | 12 | 0.887 | 0.873 | 0.774 (79.1%) | 13.4% | 0.775 (79.1%) |
| Qwen3-14B | Test B (top_union_k5pct) | 12 | 0.887 | 0.183 | 0.162 (16.6%) | 49.8% | 0.290 (29.6%) |

## 6. Chronological Provenance, Shard Integrity & Offline Replay

| Milestone | UTC Timestamp | Details / Pin |
| --- | --- | --- |
| Preregistration v1 commit & push | 2026-12-25T15:31:42Z / 2026-12-25T15:31:44.009490074Z | f19eafe81ce3c7325890ae4db9509b0b8c6c802b (sha a3998300b6468307...) |
| v1_preflight_attempt1_offline_env (Qwen3-14B) | 2026-12-25T15:32:07.044630989Z -> 2026-12-25T15:32:09.000000000Z | exit=1, jobs=0/0; Local OfflineModeIsEnabled in nnsight to_model_key() with HF_HUB_OFFLINE=1; 0 NDIF jobs, 0 cache files. |
| v1_preflight_attempt2_missing_api_key (Qwen3-14B) | 2026-12-25T15:33:43.761338808Z -> 2026-12-25T15:33:53.761838000Z | exit=1, jobs=0/0; Wrote revision-2 sec1_matched_positive-18.json and scan.lock at 15:33:49.175Z; rejected immediately at NDIF auth (Missing or invalid API key in non-interactive shell; 0 NDIF jobs accepted/queued). |
| v1_preflight_attempt3_sandbox_meta_abort (Qwen3-14B) | 2026-12-25T15:34:32.072778162Z -> 2026-12-25T15:36:02.450322000Z | exit=1, jobs=0/1; Updated revision-2 identity.json at 15:34:38.385Z; 1 accepted NDIF job aborted fail-closed on SandboxModelActor meta-weight isolation (NotImplementedError); 0 shards written, 0 results observed; fixed in PR #126. |
| Verified base commit (PR #126 on main) | — | 19a2fd9e94eab3fc863ea5b7d79322fc54abfce7 |
| Preregistration v2 commit & push (frozen) | 2026-12-25T15:55:53Z / 2026-12-25T15:55:54.959107126Z | 19c98e38750a24247e13fd4e5e47d048c5a6cf2c (sha dba7bfd3aad8d560...; recorded_at_utc rounded to 2026-12-25T15:56:00Z) |
| v2 --dry-run (HF_HUB_OFFLINE=1) | 2026-12-25T15:56:01.493551685Z -> 2026-12-25T15:56:04.955975087Z | exit=0, 204 batches/model (14+2+68+84+36), all_s1_lengths_equal=True |
| v2_stage1_preflight (Qwen3-14B) | 2026-12-25T15:56:10.605949297Z -> 2026-12-25T15:57:51.724866030Z | exit=0, jobs=14/14, retries=0 |
| v2_stage1_preflight (Qwen2.5-72B-Instruct) | 2026-12-25T15:58:08.644604128Z -> 2026-12-25T16:00:04.033133384Z | exit=0, jobs=14/14, retries=0 |
| v2_full_scan_resumed (Qwen3-14B) | 2026-12-25T16:00:24.710839276Z -> 2026-12-25T16:08:21.145875129Z | exit=0, jobs=190/190, retries=0 |
| v2_full_scan_resumed (Qwen2.5-72B-Instruct) | 2026-12-25T16:08:30.476801212Z -> 2026-12-25T16:26:58.604188448Z | exit=0, jobs=190/190, retries=0 |
| Offline --analyze-only replay (HF_HUB_OFFLINE=1) | 2026-12-25T16:27:13.335580333Z -> 2026-12-25T16:27:22.380727214Z | 72B max_abs_diff=0.000e+00, 14B max_abs_diff=0.000e+00 |
