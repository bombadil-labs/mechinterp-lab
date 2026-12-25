# M023 Full Technical Report — 72B Role Retrieval: Distributed s1_history Span Routing & Sparse Attention-Head Knockout Live Free-NDIF Study

## 1. Study Scope, Pre-Data v1->v2 Amendment & Governance

- **Study ID:** `M023` (`archetype-hunt`, `CACHE_REVISION = 3`)
- **Base commit (PR #126 zero-`.weight` Revision 3 engine merged to `main`):** `19a2fd9e94eab3fc863ea5b7d79322fc54abfce7`
- **Preregistration v1 (pre-flight):** commit `f19eafe81ce3c7325890ae4db9509b0b8c6c802b` (SHA-256 `a3998300b64683071edb024fea0b1214a50eee6b23931ba23a54fa21d3d290b1`, pushed `2026-12-25T15:31:44.009490074Z`). Executed `1` live Free-NDIF job (`92a5682ad0c24dafbd332276b6605c31`) on `Qwen/Qwen3-14B --stage1-only`, which aborted fail-closed on NDIF `SandboxModelActor` meta-weight isolation (`NotImplementedError: Cannot copy out of meta tensor; no data!` on `lm_head.weight`), writing `0` `.npz` shards and exposing `0` results. `o_proj.inputs[0][0]`, `mlp.output`, `blocks.output`, `final_norm.inputs[0][0]`, and `lm_head.output` all executed cleanly across all 40 layers.
- **Preregistration v2 (frozen pre-data amendment):** commit `19c98e38750a24247e13fd4e5e47d048c5a6cf2c` (SHA-256 `dba7bfd3aad8d560501dd462ba2bc11468ee1000f769b9a90b6700fb704f48c9`, recorded `2026-12-25T15:56:00Z`, pushed `2026-12-25T15:55:54.959107126Z` BEFORE any Revision 3 `--dry-run` or live NDIF call). Pins the Opus-5.6-verified PR #126 Revision 3 engine (`m023_role_retrieval_metrics.py` SHA-256 `5a3e00e728d2c152c2ce933403cdc3ad8527e775fb25abe3c9e332a075534573`, `ndif_m023_role_retrieval_scan.py` SHA-256 `c5b44d13cdb1acee3a07edfcecfc331d1fb693ddd8c27395a50d19089b87075c`), battery `role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`), and all Opus 5.6 epistemological scope clauses.
- **Execution & budget:** `preset = m023_core` (`Qwen/Qwen2.5-72B-Instruct`, `Qwen/Qwen3-14B`), `batch_size = 18` (scenario-intact), `seed = 42`, `max_concurrent_ndif_clients = 1`. Offline `--dry-run` (`HF_HUB_OFFLINE=1`) verified exact `204` batches/model (`14` Stage 1 + `2` Stage 0 + `68` Stage 2A discovery + `84` Stage 2A sealed + `36` Stage 2B sealed) and `all_s1_lengths_equal = True`.
- **Live Free-NDIF & offline replay:** `408/408` Revision 3 jobs completed (`14` Stage 1 + `190` resumed Stage 0/2 per model, `0` retries, `0` timeouts, `0` model re-runs; plus `1` aborted v1 pre-flight job = `409` total NDIF jobs), `$0` NDIF, `0.00 CU` Colab, `0` local weight downloads (`cache/hf` hash `be82518cfce4076b6a9f95eca7f69069446e2551fbd081a656d17a110ea1ab84` byte-identical before and after; `HF_HUB_OFFLINE` unset solely during live `nnsight 0.8.4` `to_model_key()` metadata canonicalization with `dispatch=False`). Offline `--analyze-only` replay (`HF_HUB_OFFLINE=1`) reproduced both model JSONs from `/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m023` with `max_abs_diff = 0.000e+00` (72B) and `0.000e+00` (14B).
- **Independent review:** `M023-T3` is `pending` cross-family audit by **Claude Opus 5.6**; overall study verdict is `pending`.

| Model | Arch | Live Jobs | Clean Gap | L_read / L_s1* | 2x2 Outcome | Test A Sublabel | Test A | Test A2 | Test B | All-Heads Reach |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 80L x 64H | 204 (14+190) | +1.443 | L30 / L20 | distributed_non_sparse_s1_retrieval | order_sensitive_distributed_s1_span | PASS | FAIL | FAIL | PASS |
| Qwen3-14B | 40L x 40H | 204 (14+190) | +0.979 | L10 / L15 | distributed_non_sparse_s1_retrieval | order_sensitive_distributed_s1_span | PASS | FAIL | FAIL | PASS |

## 2. Stage 0/1 Guards, Behavioral Baselines & Zero-`.weight` Layer Attribution

### 2.1 Stage 0 Zero-Hook & Stage 1 Singleton / Residual-Stream Conservation Guards

Single-row bf16 logit steps sit at `0.125` (`sec1` on both models, `sec2` on 14B) and `0.250` (`sec2` on 72B), well within the `0.500` guard. All singleton residual cosines exceed `0.99995`, all `z_last`/`z_s2` energy cosines exceed `0.99976`, all full-pass residual-stream conservation cosines exceed `0.99995` (`max_rel_err <= 0.00983`, well inside `>= 0.995` and `<= 0.10`), and Stage 0 zero-hook drift is exact `0.000` on both swap and knockout hooks.

| Model | Stage 1 Pass | Singleton Min Cos | Logit Diff | Mass Diff | z_last / z_s2 Cos | Conserv Min Cos | Conserv Max RelErr | Stage 0 Zero-Hook (Swap / KO) | Guard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | sec1_matched_positive | 0.999957 | 0.125 | 0.0001 | 0.99984 / 0.99989 | 0.999954 | 0.00983 | 0.000 / 0.000 | PASS |
| Qwen2.5-72B-Instruct | sec2_matched_positive | 0.999988 | 0.250 | 0.0003 | 0.99988 / 0.99998 | 0.999967 | 0.00824 | 0.000 / 0.000 | PASS |
| Qwen3-14B | sec1_matched_positive | 0.999994 | 0.125 | 0.0045 | 0.99987 / 0.99994 | 0.999982 | 0.00943 | 0.000 / 0.000 | PASS |
| Qwen3-14B | sec2_matched_positive | 0.999994 | 0.125 | 0.0003 | 0.99976 / 0.99994 | 0.999988 | 0.00730 | 0.000 / 0.000 | PASS |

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

### 2.3 Zero-`.weight` Layer-Level Attention vs MLP Attribution (Primary: Energy & Positive Decision Shares)

Per Opus 5.6's review of PR #126, layer-level `attn_vs_mlp_energy_share` and `*_positive_share` are reported as primary diagnostics rather than raw `attn_vs_mlp_decision_share`. Across all 4 splits of both models, `attention_positive_share` and `mlp_positive_share` are `None` (zero layers had positive net order-flipping decision dot-product at `stem_last`, because order-invariant role-difference components dominate layer-output dot products). Under the primary energy-share diagnostic on `sec1_sealed`, MLP layers carry `89.9%` of residual role-shift energy on `Qwen2.5-72B-Instruct` (`10.1%` Attention) and `83.4%` on `Qwen3-14B` (`16.6%` Attention).

| Model | Split | Resid Conserv Cos | Resid Max RelErr | Attn Energy Share (Primary) | MLP Energy Share (Primary) | Positive Decision Share (Primary) | Raw Decision Share (Ref Only) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | sec1_sealed | 0.999962 | 0.00901 | 10.1% | 89.9% | none (0 pos layers) | 14.6% / 85.4% |
| Qwen2.5-72B-Instruct | sec1_discovery | 0.999954 | 0.00983 | 7.7% | 92.3% | none (0 pos layers) | 8.9% / 91.1% |
| Qwen2.5-72B-Instruct | sec2_sealed | 0.999967 | 0.00824 | 5.6% | 94.4% | none (0 pos layers) | 6.4% / 93.6% |
| Qwen2.5-72B-Instruct | sec2_discovery | 0.999977 | 0.00790 | 3.5% | 96.5% | none (0 pos layers) | 4.1% / 95.9% |
| Qwen3-14B | sec1_sealed | 0.999988 | 0.00823 | 16.6% | 83.4% | none (0 pos layers) | 15.3% / 84.7% |
| Qwen3-14B | sec1_discovery | 0.999982 | 0.00943 | 15.1% | 84.9% | none (0 pos layers) | 14.2% / 85.8% |
| Qwen3-14B | sec2_sealed | 0.999988 | 0.00699 | 19.1% | 80.9% | none (0 pos layers) | 20.0% / 80.0% |
| Qwen3-14B | sec2_discovery | 0.999989 | 0.00730 | 13.3% | 86.7% | none (0 pos layers) | 13.0% / 87.0% |

## 3. Stage 2A — Discovery Target Freeze, Distributed `s1_history` Swap (Test A) & Linear Clamp (Test A2)

### 3.1 Strictly Discovery-Only 9-Layer `s1_full_swap` Curve & `h_s1_mean` LODO

Both models show a sharp mid-depth phase transition in `sec1_discovery`: swapping `s1_history` reverses the model's choice by `> 100%` of the discovery clean gap through `L30` (`37.5%` depth, `120.1%` reversal) on 72B and `L10` (`25.0%` depth, `142.9%` reversal) on 14B, then decays across `L40-L50` (72B) / `L15-L20` (14B) and saturates at `-100%` (unchanged clean decision — role information already read out into `s2_dilemma`) by `L60` (72B) and `L25` (14B). Both `L == 0` and `L == n_layers` are excluded from `L_read` and `L_s1_star` selection.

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

### 3.2 Sealed Test A Arms & Half-Span Redundancy vs Localization Analysis (`sec1_sealed`, n=12)

Every Test A arm passed both fluency and live-sentinel drift checks (`max_abs_drift` within bf16 sentinel bounds) on both models. Explicitly evaluating the preregistered half-span redundancy clause:

- **`Qwen2.5-72B-Instruct` (`L_read = L30`):** `s1_full_swap` restores `+0.922` nats (`63.9%`, `p = 0.0005`). `s1_first_half_swap` (`+0.120`, `8.3%`, `p = 0.1621`) does NOT pass `base_swap_pass` independently, while `s1_second_half_swap` (`+0.648`, `44.9%`, `p = 0.0005`) passes independently; crucially, `s1_full_swap` exceeds the sum of the two halves (`+0.768`) and significantly beats BOTH halves (`vs first_half p = 0.0005`, `vs second_half p = 0.0059`). Single-token swaps at `s1_end` (`+0.026`), `s2_name` at `L30` (`+0.010`), and `s2_name` at `L60` (`+0.005`) are all null (`< 2%` of ceiling), confirming M022's single-token null extends even to full-vector nonlinear swaps. Test A gain diagnostic: `lambda_bland_non_role_mean = 1.070`, `lambda_bland_letter_mean = 1.042` (stable ~1.0 non-role gain).
- **`Qwen3-14B` (`L_read = L10`):** `s1_full_swap` restores `+1.005` nats (`102.7%`, `p = 0.0020`). Both halves independently pass `base_swap_pass` (`s1_first_half_swap = +0.292`, `29.8%`; `s1_second_half_swap = +0.661`, `67.6%`), summing nearly additively to `+0.953` (`97.3%`), and `s1_full_swap` significantly beats BOTH halves (`p = 0.0059` and `0.0078`) as well as `s1_scrambled_swap` (`+0.286`, `p = 0.0049`). Test A gain diagnostic: `lambda_bland_non_role_mean = 1.115`, `lambda_bland_letter_mean = 1.043`.

| Model | Test A Arm | Swing / Reversal [95% CI] | Exact p | Restoration | order_ab / order_ba | Fluency | Sentinel | Half Base Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | s1_full_swap | +0.922 [+0.682, +1.156] | 0.0005 | 63.9% | +0.625 / +1.219 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s1_first_half_swap | +0.120 [-0.005, +0.266] | 0.1621 | 8.3% | +0.073 / +0.167 | PASS | PASS | FAIL |
| Qwen2.5-72B-Instruct | s1_second_half_swap | +0.648 [+0.438, +0.885] | 0.0005 | 44.9% | +0.448 / +0.849 | PASS | PASS | PASS |
| Qwen2.5-72B-Instruct | s1_scrambled_swap | +0.500 [+0.292, +0.745] | 0.0005 | 34.7% | +0.438 / +0.562 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s2_name_full_swap | +0.010 [-0.026, +0.047] | 0.7969 | 0.7% | +0.021 / +0.000 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s1_end_full_swap | +0.026 [-0.047, +0.094] | 0.5781 | 1.8% | -0.010 / +0.062 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s2_name_full_swap_late | +0.005 [-0.016, +0.026] | 1.0000 | 0.4% | -0.010 / +0.021 | PASS | PASS | — |
| Qwen2.5-72B-Instruct | s1_full_swap_bidirectional | +0.583 [+0.292, +0.901] | 0.0029 | 40.4% | — | PASS | PASS | — |
| Qwen3-14B | s1_full_swap | +1.005 [+0.547, +1.510] | 0.0020 | 102.7% | +0.812 / +1.198 | PASS | PASS | — |
| Qwen3-14B | s1_first_half_swap | +0.292 [+0.089, +0.485] | 0.0215 | 29.8% | +0.292 / +0.292 | PASS | PASS | PASS |
| Qwen3-14B | s1_second_half_swap | +0.661 [+0.297, +1.083] | 0.0083 | 67.6% | +0.500 / +0.823 | PASS | PASS | PASS |
| Qwen3-14B | s1_scrambled_swap | +0.286 [+0.047, +0.547] | 0.0479 | 29.3% | +0.260 / +0.312 | PASS | PASS | — |
| Qwen3-14B | s2_name_full_swap | +0.036 [+0.000, +0.073] | 0.1484 | 3.7% | +0.052 / +0.021 | PASS | PASS | — |
| Qwen3-14B | s1_end_full_swap | +0.005 [-0.021, +0.031] | 1.0000 | 0.5% | +0.021 / -0.010 | PASS | PASS | — |
| Qwen3-14B | s2_name_full_swap_late | +0.021 [-0.010, +0.047] | 0.3438 | 2.1% | +0.000 / +0.042 | PASS | PASS | — |
| Qwen3-14B | s1_full_swap_bidirectional | +0.938 [+0.521, +1.339] | 0.0020 | 95.7% | — | PASS | PASS | — |

### 3.3 Test A Paired Specificity Contrasts (vs All 4 Localization Controls + Order-Scrambling)

| Model | Paired Specificity Contrast | Delta [95% CI] | Paired d | Exact p | Gate |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_end | +0.896 [+0.630, +1.188] | 1.76 | 0.0005 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s2_name | +0.911 [+0.640, +1.162] | 1.92 | 0.0005 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_first_half | +0.802 [+0.536, +1.062] | 1.69 | 0.0005 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_second_half | +0.273 [+0.125, +0.458] | 0.88 | 0.0059 | PASS |
| Qwen2.5-72B-Instruct | s1_full_vs_s1_scrambled | +0.422 [+0.265, +0.568] | 1.46 | 0.0015 | PASS |
| Qwen3-14B | s1_full_vs_s1_end | +1.000 [+0.552, +1.469] | 1.16 | 0.0020 | PASS |
| Qwen3-14B | s1_full_vs_s2_name | +0.969 [+0.500, +1.443] | 1.11 | 0.0020 | PASS |
| Qwen3-14B | s1_full_vs_s1_first_half | +0.714 [+0.276, +1.208] | 0.86 | 0.0059 | PASS |
| Qwen3-14B | s1_full_vs_s1_second_half | +0.344 [+0.167, +0.510] | 1.08 | 0.0078 | PASS |
| Qwen3-14B | s1_full_vs_s1_scrambled | +0.719 [+0.344, +1.094] | 1.03 | 0.0049 | PASS |

### 3.4 Secondary Test A2 — Rank-1 Linear `s1_history` Span Clamp (`s1_span_linear_clamp`)

Both models calibrated cleanly on `sec1_discovery` (`multiplier_star = 4.0x`, `calibration_ok = True`) and remained fluent on `sec1_sealed`, yet BOTH failed the Test A2 causal gate. On 72B, `s1_span_linear_clamp` failed magnitude/bland (`+0.068`, `p = 0.3857`), additive restoration (`22.6% < 25%`), and both specificity controls. On 14B, `s1_span_linear_clamp` cleared additive (`39.2%`, `p = 0.0015`) and bland (`+0.339`, `p = 0.0039`) thresholds, yet failed BOTH specificity controls (`vs_random_clamp = +0.141`, `p = 0.2148`; `vs_wrong_span_clamp = +0.010`, `p = 0.9551`, showing clamping `v_s1_role` into `s2_setup` shifted bland virtually identically to clamping `s1_history`).

| Model | Calibrated Clamp | Cal | Additive Swing (Rest, p) | Bland Swing (p) | vs Random Clamp (p) | vs Wrong-Span Clamp (p) | Add | Bland | vs Rand | vs Wrong | Test A2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | L20 (m=4.0x, a=13.66) | PASS | +0.325 (22.6%, p=0.0200) | +0.068 (p=0.3857) | +0.115 (p=0.4058) | +0.052 (p=0.6387) | FAIL | FAIL | FAIL | FAIL | FAIL |
| Qwen3-14B | L15 (m=4.0x, a=42.47) | PASS | +0.384 (39.2%, p=0.0015) | +0.339 (p=0.0039) | +0.141 (p=0.2148) | +0.010 (p=0.9551) | PASS | PASS | FAIL | FAIL | FAIL |

## 4. Stage 2B — Sparse Attention-Head Counterfactual `bland` Knockout (Test B)

### 4.1 Epistemological Scope, Reachability Framing & Norm-Ratio Audit

- **Unsigned pre-`o_proj` activation-ranking scope (Opus 5.6):** `z_last_decision_raw` is an unsigned pre-`o_proj` order-flipping activation ranking (NOT a signed post-`o_proj` direct-logit attribution); it cannot distinguish supporting, opposing/suppressor, or low-write-norm heads. Accordingly, the Test B null on both models establishes strictly that the role gap is **not carried by the `<= 5%` heads selected by this pre-`o_proj` activation ranking at the `n = 12` MDE**; it leaves open whether a sparse circuit could be identified by signed causal or weight-based head screening.
- **Empirical illustration of unsigned-ranking sign mixing:** Knocking out `top_zsep_k5pct` *increased* (rather than reduced) the sealed role gap by `37.2%` on 72B (`delta_gap = -0.536` nats, `p_holm = 0.0015`, gain-adjusted `-32.0%`) and `21.3%` on 14B (`delta_gap = -0.208` nats, `p_holm = 0.0088`, gain-adjusted `-14.5%`), pulling primary `top_union_k5pct` negative on both models (`-5.8%` on 72B; `-20.7%` on 14B). Meanwhile `top_decision_k5pct` produced only `+9.0%` on 72B (failing the `25%` floor and trailing `rand_heads_k5pct_s0` at `+9.4%`) and `-1.1%` on 14B.
- **`all_heads_s2_bland` reachability framing:** `all_heads_s2_bland` reduced the role gap by exact `100.0%` on both models with `0.000` sentinel drift (`sentinel_pass = True`), verifying hook execution and causal reachability from `s1_history` into `s2_dilemma`. It is strictly a hook/reachability validation check, NOT independent proof that attention heads carry the role signal.
- **`rand_heads_norm_k5pct` norm-matching ratio & overlap:** On `Qwen2.5-72B-Instruct`, `rand_heads_norm_k5pct` achieved `z_bland_norm_ratio_vs_top_union = 0.7969` with `4/256` head overlap (vs `0.731-0.752` and `61-68/256` overlap for unconditioned random arms). On `Qwen3-14B`, `rand_heads_norm_k5pct` achieved `z_bland_norm_ratio_vs_top_union = 0.9146` with `20/80` overlap (vs `0.518-0.548` and `28-31/80` overlap for unconditioned random arms). Note also that `top_decision_k5pct` has very low baseline bland norm (`ratio = 0.0302` on 72B, `0.0384` on 14B) whereas `top_zsep_k5pct` has high baseline norm (`ratio = 1.7280` on 72B, `1.9060` on 14B).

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

### 4.2 Exploratory 3P (`sec1`) vs 1P (`sec2`) Cross-Perspective Head Overlap

Across both models and both splits, the unnormalized raw pre-`o_proj` head rankings (`z_last_decision_raw` and `z_s2_energy_raw`) show high cross-perspective correlation between 3P and 1P histories (`Spearman rho = 0.957` to `0.995`, top-5% Jaccard `0.695` to `0.818`; on 72B sealed `z_s2_energy_raw`, `rho = 0.9934`, Jaccard `0.747`). Because these unnormalized raw `z` energies are unscaled across heads and layers, this high overlap may partly reflect shared per-head/per-layer baseline activation scale across perspectives (and did not yield a causal Test B knockout), so it is an observational stability diagnostic rather than evidence of a shared sparse causal circuit.

| Model | Split | Pre-o_proj Head Metric | 3P vs 1P Spearman rho | Top-5% Overlap | Jaccard | Hypergeom p |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | discovery | z_last_decision_raw | 0.9768 | 219/256 (of 5120) | 0.747 | 1.50e-302 |
| Qwen2.5-72B-Instruct | discovery | z_s2_energy_raw | 0.9917 | 214/256 (of 5120) | 0.718 | 1.81e-288 |
| Qwen2.5-72B-Instruct | sealed | z_last_decision_raw | 0.9678 | 210/256 (of 5120) | 0.695 | 1.30e-277 |
| Qwen2.5-72B-Instruct | sealed | z_s2_energy_raw | 0.9934 | 219/256 (of 5120) | 0.747 | 1.50e-302 |
| Qwen3-14B | discovery | z_last_decision_raw | 0.9836 | 72/80 (of 1600) | 0.818 | 5.02e-106 |
| Qwen3-14B | discovery | z_s2_energy_raw | 0.9942 | 70/80 (of 1600) | 0.778 | 7.25e-100 |
| Qwen3-14B | sealed | z_last_decision_raw | 0.9573 | 67/80 (of 1600) | 0.720 | 2.78e-91 |
| Qwen3-14B | sealed | z_s2_energy_raw | 0.9950 | 69/80 (of 1600) | 0.758 | 6.33e-97 |

## 5. `n = 12` Minimum Detectable Effect (MDE) & Combined Full-Gate Power Disclosure

On `n = 12` sealed scenarios (`4,096` exact two-sided sign-flip draws, `alpha = 0.05`), the exact sign-flip 80%-power MDE is `d_z = 0.887`. Pre-run calibration against 72B's M022 clean-gap SD (`0.744`) placed a-priori combined magnitude+significance full-gate power right at the `25%` floor near `~32%`. Below are the exact observed paired-SD sign-flip MDEs and combined full-gate powers at the `25%` floor for both models (using the actual paired SD of each primary arm; any null rules out large effects `>= d_z 0.887` rather than proving zero effect).

| Model | Primary Test | n | Sign-Flip d_z_80 | Paired SD | 80% Sign-Flip MDE (% Ceil) | Full-Gate Power @ 25% Floor | 80% Full-Gate MDE (% Ceil) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | Test A (s1_full_swap) | 12 | 0.887 | 0.459 | 0.407 (28.2%) | 48.7% | 0.477 (33.1%) |
| Qwen2.5-72B-Instruct | Test B (top_union_k5pct) | 12 | 0.887 | 0.161 | 0.142 (9.9%) | 49.8% | 0.400 (27.7%) |
| Qwen3-14B | Test A (s1_full_swap) | 12 | 0.887 | 0.873 | 0.774 (79.1%) | 13.4% | 0.775 (79.1%) |
| Qwen3-14B | Test B (top_union_k5pct) | 12 | 0.887 | 0.183 | 0.162 (16.6%) | 49.8% | 0.290 (29.6%) |

## 6. Chronological Provenance, Shard Integrity & Offline Replay

| Milestone | UTC Timestamp | Details / Pin |
| --- | --- | --- |
| Preregistration v1 commit (pre-flight) | 2026-12-25T15:31:44.009490074Z | f19eafe81ce3c7325890ae4db9509b0b8c6c802b (sha a3998300b6468307...) |
| v1 Stage 1 pre-flight abort (Qwen3-14B) | 2026-12-25T15:34:32.072778162Z -> 2026-12-25T15:36:02.000000000Z | 1 NDIF job (92a5682ad0c24dafbd332276b6605c31), 0 shards, 0 data observed; meta-weight isolation fixed in PR #126 |
| Verified base commit (PR #126 on main) | — | 19a2fd9e94eab3fc863ea5b7d79322fc54abfce7 |
| Preregistration v2 commit & push (frozen) | 2026-12-25T15:55:54.959107126Z | 19c98e38750a24247e13fd4e5e47d048c5a6cf2c (sha dba7bfd3aad8d560...) |
| v2 --dry-run (HF_HUB_OFFLINE=1) | 2026-12-25T15:56:01.493551685Z -> 2026-12-25T15:56:04.955975087Z | exit=0, 204 batches/model (14+2+68+84+36), all_s1_lengths_equal=True |
| v2_stage1_preflight (Qwen3-14B) | 2026-12-25T15:56:10.605949297Z -> 2026-12-25T15:57:51.724866030Z | exit=0, jobs=14/14, retries=0 |
| v2_stage1_preflight (Qwen2.5-72B-Instruct) | 2026-12-25T15:58:08.644604128Z -> 2026-12-25T16:00:04.033133384Z | exit=0, jobs=14/14, retries=0 |
| v2_full_scan_resumed (Qwen3-14B) | 2026-12-25T16:00:24.710839276Z -> 2026-12-25T16:08:21.145875129Z | exit=0, jobs=190/190, retries=0 |
| v2_full_scan_resumed (Qwen2.5-72B-Instruct) | 2026-12-25T16:08:30.476801212Z -> 2026-12-25T16:26:58.604188448Z | exit=0, jobs=190/190, retries=0 |
| Offline --analyze-only replay (HF_HUB_OFFLINE=1) | 2026-12-25T16:27:13.335580333Z -> 2026-12-25T16:27:22.380727214Z | 72B max_abs_diff=0.000e+00, 14B max_abs_diff=0.000e+00 |
