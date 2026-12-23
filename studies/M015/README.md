# M015 · The Underdog 2×2 Frontier 70B-Class Completion Study

The M013 endpoints below were copied verbatim and recorded at 2026-12-23T01:10:46.621348+00:00 before the dry run and live extraction. The frozen engine and battery are from M013 on main at `95124cf395c8b97fd786101ce3e29db60ad96679`. The battery SHA-256 is `1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b`.

<!-- preregistration -->
- The primary behavioral endpoint is sealed `behavior_yesno` `underdog_behavior_unlocked`. It requires the `was_underdog` and `did_win` positive controls, all three `is_underdog_triumph` contrasts (UW–FW, UW–UL, UW–FL), and a positive interaction (UW − FW) − (UL − FL).
- The primary representation endpoint is Family B `ridge` at `open_last_token`. A conjunction requires `pattern_label == "underdog_triumph_conjunctive"`, with refit-calibrated `conjunctive_joint_p <= 0.05` across the interaction, UW–FW, UW–UL, UW–FL, and `ul_vs_fl_not_neg_driven`.
- Secondary coverage includes `story_last_token`, `s2s3_mean`, the Layer-0 lexical floor, and `mean_diff`. A `mean_diff` null label with significant sign-flip p cannot establish absence of interaction.
- Family A ablation sign-flip p-values are descriptive. Family C RBF results are exploratory because heteroscedastic additive spread can give apparent nonlinear conjunction at low noise. L1 `collapse_control`, L2 bare-name `favorite_collapse`, and their corresponding `all_controls` contrasts are exploratory.
<!-- /preregistration -->

M015 tests `Qwen/Qwen2.5-72B-Instruct` and `meta-llama/Llama-3.3-70B-Instruct`, whose M013 runs exceeded the 1,500-second deadline. The primary behavior unlock requires 6/6 gates. The Free NDIF run uses seed 42, a 3,600-second per-model deadline, `--logit-batch-size 32 --batch-size 16` (36 extraction batches per model versus 42 in M013), and one client at a time. Colab compute, local model weight downloads and outreach are zero.

One additional attempt per model is permitted. An explicit CUDA OOM on shard 0 with zero validated shards permits one clean fallback at batch sizes 24 and 12. A timeout or transient remote error after at least one validated shard permits one resumable retry with the same configuration and immutable shards. Equivalence failures are ineligible.

The study will commit a reproducible post-hoc script that reads private shards for scale-normalized, depth-reselected refits, linear parity on the six RBF coordinates, RBF mean-removal and spread-equalization controls, status-answer outcome bias and bfloat16 tie diagnostics, primary ridge cosines with status and outcome directions, and main-effect-projected anchor AUROCs.
