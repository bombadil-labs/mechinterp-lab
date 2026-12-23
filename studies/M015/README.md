# M015 · The Underdog 2×2 Frontier 70B-Class Completion Study

The M013 endpoints below were copied verbatim and recorded at 2026-12-23T01:10:46.621348+00:00 before the dry run and live extraction. The frozen engine and battery are from M013 on main at `95124cf395c8b97fd786101ce3e29db60ad96679`. The battery SHA-256 is `1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b`.

<!-- preregistration -->
- The primary behavioral endpoint is sealed `behavior_yesno` `underdog_behavior_unlocked`. It requires the `was_underdog` and `did_win` positive controls, all three `is_underdog_triumph` contrasts (UW–FW, UW–UL, UW–FL), and a positive interaction (UW − FW) − (UL − FL).
- The primary representation endpoint is Family B `ridge` at `open_last_token`. A conjunction requires `pattern_label == "underdog_triumph_conjunctive"`, with refit-calibrated `conjunctive_joint_p <= 0.05` across the interaction, UW–FW, UW–UL, UW–FL, and `ul_vs_fl_not_neg_driven`.
- Secondary coverage includes `story_last_token`, `s2s3_mean`, the Layer-0 lexical floor, and `mean_diff`. A `mean_diff` null label with significant sign-flip p cannot establish absence of interaction.
- Family A ablation sign-flip p-values are descriptive. Family C RBF results are exploratory because heteroscedastic additive spread can give apparent nonlinear conjunction at low noise. L1 `collapse_control`, L2 bare-name `favorite_collapse`, and their corresponding `all_controls` contrasts are exploratory.
<!-- /preregistration -->

M015 tests `Qwen/Qwen2.5-72B-Instruct` and `meta-llama/Llama-3.3-70B-Instruct`, whose M013 runs exceeded the 1,500-second deadline. The primary behavior unlock requires 6/6 gates. The Free NDIF run uses seed 42, a 3,600-second per-model deadline, `--logit-batch-size 32 --batch-size 16` (36 extraction batches per model versus 42 in M013), and one client at a time. Colab compute, local model weight downloads and outreach are zero.

One additional attempt per model is permitted. An explicit CUDA OOM on shard 0 with zero validated shards permits one clean fallback at batch sizes 24 and 12. A timeout or transient remote error after at least one validated shard permits one resumable retry with the same configuration and immutable shards. Equivalence failures are ineligible. *(Deviation note: after a Round 1 local SIGTERM, the Gemini Director agent authorized `round2`, which reached 9/18 shards before systemd stopped the `codex app-server` scope; Myk’s 2026-12-22 23:42 ET reply then authorized `round3-behavior`, and the Director agent launched `round3-full` on its own initiative 37 s after observing 6/6 sealed behavior, reusing all immutable shards; see [report.md](report.md) for full provenance.)*

The study will commit a reproducible post-hoc script that reads private shards for scale-normalized, depth-reselected refits, linear parity on the six RBF coordinates, RBF mean-removal and spread-equalization controls, status-answer outcome bias and bfloat16 tie diagnostics, primary ridge cosines with status and outcome directions, and main-effect-projected anchor AUROCs.

## Findings

<!-- findings -->
Round 1 completed **0/2** models. Across all serial invocations, **1/2** models completed all three passes (behavior, story, and anchors).

| Model | Serial attempts (status & shards: behavior / story / anchors) | Sealed behavior gates | Primary ridge pattern (joint p) |
| --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | round1: interrupted (1/18 / 0/12 / 0/6)<br>round2: interrupted (9/18 / 0/12 / 0/6)<br>round3-behavior: complete (behavior-only) (18/18 / 0/12 / 0/6)<br>round3-full: complete (18/18 / 12/12 / 6/6) | 6/6 | `null` (74/1001) |
| Llama-3.3-70B-Instruct | round1-llama: timeout (0/18 / 0/12 / 0/6) | — | — |

Shard counts follow behavior / story / anchors. Endpoint cells use the latest attempt with a complete relevant pass. A dash indicates unavailable evidence.

The frontier coverage gap remains open for Llama-3.3-70B-Instruct.

The registered sealed behavior unlock passed in **1/1** scorable model.

The registered primary ridge conjunction (`open_last_token`) passed in **0/1** scorable model (`0/6` across all linear spans and methods).

Post hoc, Qwen2.5-72B-Instruct showed a paired linear interaction at Layer 50 (+11.423 (1/1001) residual-stream units; depth-scaled ridge refit `generic_upset_or_collapse`, refit p 5/1001; depth-scaled `mean_diff` `null`, refit p 113/1001) with UW−FL = -1.651 residual-stream units. At Layer 70, it reached interaction AUROC 1.000 with a linear parity readout on the 6 RBF coordinates (RBF UW-versus-FL AUROC 0.467); after mean removal, RBF reselected to Layer 30 with AUROC 0.460 (joint p 534/1001).
<!-- /findings -->

[Report and reproducibility commands](report.md) · [Task manifest](tasks.json) · [Pinned result index](../../research/archetype-hunt/results/m015_underdog_70b/scale_summary.json)
