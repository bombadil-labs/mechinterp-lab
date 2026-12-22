# M013 · The Underdog 2×2 Behavioral, Conjunctive & Fractal

The gates and pattern labels were frozen in engine commit `bd1e3e8e613812e49e9776851b1e0f98b76d0162`. The local endpoint record below predates the scanner launch by 0.52 seconds and was first committed with the results. The M012 battery SHA-256 is `1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b`.

<!-- preregistration -->
- The primary behavioral endpoint is sealed `behavior_yesno` `underdog_behavior_unlocked`. It requires the `was_underdog` and `did_win` positive controls, all three `is_underdog_triumph` contrasts (UW–FW, UW–UL, UW–FL), and a positive interaction (UW − FW) − (UL − FL).
- The primary representation endpoint is Family B `ridge` at `open_last_token`. A conjunction requires `pattern_label == "underdog_triumph_conjunctive"`, with refit-calibrated `conjunctive_joint_p <= 0.05` across the interaction, UW–FW, UW–UL, UW–FL, and `ul_vs_fl_not_neg_driven`.
- Secondary coverage includes `story_last_token`, `s2s3_mean`, the Layer-0 lexical floor, and `mean_diff`. A `mean_diff` null label with significant sign-flip p cannot establish absence of interaction.
- Family A ablation sign-flip p-values are descriptive. Family C RBF results are exploratory because heteroscedastic additive spread can give apparent nonlinear conjunction at low noise. L1 `collapse_control`, L2 bare-name `favorite_collapse`, and their corresponding `all_controls` contrasts are exploratory.
<!-- /preregistration -->

## Round 1

<!-- findings -->
Round 1 completed **5/7** models. Sealed behavior unlocked in **4/5** scorable models. The primary ridge conjunction passed in **0/5** models with a scorable story pass. Absolute act-vocabulary interaction was positive at nominal p ≤ .05 in **5/5** models.

The single retry invocation covered 1 eligible model and completed 0. The table uses Round 1 measurements and shows both attempt statuses when a retry exists.

| Model | Attempt status | Behavior gates | Act interaction Δ log p (p) | Primary pattern (joint p) | L1 AUROC | L2 names AUROC | L2 plots AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | complete | 5/6 | +0.358 (5/1001) | `interaction_unresolved_simple_effects` (3/1001) | 0.917 / 0.778 / 0.785 | 0.594 / 0.328 / 0.641 / 0.521 | 0.938 / 0.406 / 0.625 / 0.656 |
| Qwen2.5-7B-Instruct | complete | 6/6 | +1.248 (1/1001) | `null` (151/1001) | 0.833 / 0.583 / 0.674 | 0.781 / 0.500 / 0.719 / 0.667 | 0.891 / 0.719 / 0.766 / 0.792 |
| Llama-3.1-8B | complete | 6/6 | +0.425 (1/1001) | `null` (232/1001) | 0.833 / 0.778 / 0.868 | 0.266 / 0.531 / 0.609 / 0.469 | 0.547 / 0.594 / 0.453 / 0.531 |
| Llama-3.1-8B-Instruct | complete | 6/6 | +1.533 (1/1001) | `generic_upset_or_collapse` (3/1001) | 1.000 / 0.667 / 0.812 | 1.000 / 0.625 / 0.812 / 0.812 | 1.000 / 0.375 / 0.516 / 0.630 |
| Qwen3-14B | complete | 6/6 | +0.567 (1/1001) | `null` (53/1001) | 1.000 / 0.528 / 0.771 | 0.891 / 0.391 / 0.719 / 0.667 | 1.000 / 0.734 / 0.719 / 0.818 |
| Qwen2.5-72B-Instruct | timeout → timeout | — | — | — | — | — | — |
| Llama-3.3-70B-Instruct | timeout | — | — | — | — | — | — |

L1 columns compare underdog with favorite, collapse (exploratory), and all controls (exploratory). Both L2 columns compare triumph with dominant favorite, underdog defeat, favorite collapse, and all controls. Bare-name collapse and bare-name all controls are exploratory. These are turn-mean anchor AUROCs on the primary story direction. AUC above .5 means the target scores higher.

Winning reduced the `was_underdog` Yes-minus-No margin in **5/5** models (paired p ≤ 2/1001). The status gate measures relative discrimination of UW/UL against FW/FL. Absolute Yes rates depend on the outcome.

Llama-3.1-8B Base and Instruct cleared 6/6 and 6/6 behavioral gates. Their sealed interaction was +0.177 and +8.234 nats, respectively. For Base, 26.0% of `was_underdog` answers tied and 57.3% were within one candidate bfloat16 ULP. Its interaction was about 1.4 median triumph-logit ULPs. Qwen2.5-72B-Instruct has no full behavior pass (timeout). Llama-3.3-70B-Instruct has no full behavior pass (timeout).

All 5 primary ridge interactions had paired sign-flip p = 1/1001. A `null` label for ridge or mean difference can arise from the refit test even when the paired interaction is strong. The post-hoc scale-normalized refit supports an interaction across all five models. Triumph specificity still failed in all five under both refits. UW−UL and UW−FL missed the refit threshold in every model, and UW−FL was negative in 3/5.

The post-hoc exploratory analysis of the six-coordinate RBF signal points to status × outcome parity. A linear readout on those coordinates reached interaction AUROC 1.000 in all five models, while the RBF had weak separation between underdog wins and favorite losses.

Primary ridge transfer at turn mean (AUROC > .5, random-direction p ≤ .05) cleared L1 favorite in **3/5** models and L2 plot controls in **4/5** for dominant favorite, **0/5** for underdog defeat, and **1/5** for favorite collapse. L1 favorite AUROC was 0.833–1.000, and L2 plot-dominant AUROC was 0.891–1.000 among Instruct models. The two stronger contrasts differ in status, so they cannot establish triumph specificity.

The pooled ablations separate status-like and outcome-like transfer. For L1 favorite, L2 plot-dominant and L2 plot-defeat in that order, removing outcome gives **4/5, 5/5, 0/5** hits, while removing status gives **0/5, 0/5, 5/5**.
<!-- /findings -->

[Report and evidence tables](report.md) · [Task manifest](tasks.json) · [Result index and per-model SHA-256 pins](../../research/archetype-hunt/results/m013_underdog_scan/scale_summary.json)

## Offline audit

Run from the repository root in the project’s Python 3.11 environment with `PYTHONPATH=src`.

```sh
python studies/M013/verify.py
python -m pytest -q tests/lsx/test_studies_schema.py tests/lsx/test_underdog.py studies/M013/test_audit.py
python scripts/check_claims.py
python scripts/build_pages.py --out /tmp/site-m013-live
```

The verifier replays behavioral logit margins and answer mass, act-vocabulary deltas and mass, the sealed projection and RBF estimands, and anchor scores and random-direction AUROC nulls. Public evidence retains sealed observations and refit null samples. Reconstructing the fits themselves requires the original private residual shards.

Each invocation has a private archive containing its start and finish timestamps, scanner output and original summary. `package_results.py freeze-first` validates the archived first-round prefixes and prints eligible retry models. If a retry ran, `package_results.py freeze-retry` freezes its separate archive. `package_results.py package` rebuilds the combined seven-model bundle. Run `tables.py --write-report` to regenerate the report blocks, then `package_results.py pin-manifest` to pin the final public bytes. Independent review (`M013-T3`) was verified by Claude Opus 5.6 (`claude-opus-5-6`, Round 3) on commit `05a8ac992b6da1101b8b7e28ef4d5ed8e0642dd3`.

Model JSON keeps attempts in invocation order. Pass rows follow battery order, then UW/FW/UL/FL, then question order for `behavior_yesno`. Candidate IDs are recorded in column order. Each prefix lists every validated shard, its input hash, exact file SHA-256 and write timestamp. Private shards can be located under `cache/archetype_hunt/m013/<model-slug>/passes/<pass-fingerprint>/` in the run worktree. A retry reuses immutable shards when its configuration fingerprint matches. Skipped or uncollected passes provide no experimental estimate.

The model files retain live scanner direction SHA-256 values where available. The Python 3.11 replay compares numerical estimands because fitted direction bytes can differ across NumPy and BLAS builds. The result index records exploratory anchor contrasts that govern this study's interpretation of the frozen scanner fields.
