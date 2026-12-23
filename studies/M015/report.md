# M015 · The Underdog 2×2 Frontier 70B-Class Completion Study

M013’s 1,500-second deadline left the two frontier checkpoints without a complete 2×2 scan. M015 repeats the frozen endpoints on the sealed M012 battery with a longer per-model budget. UW, FW, UL and FL denote underdog win, favorite win, underdog loss and favorite loss.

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

## Execution and provenance

<!-- provenance -->
The endpoint record was written at 2026-12-23T01:10:46.621348000Z and committed as `b8628d8e47e962815ca10aae44384c392ace388b` before the dry run began at 2026-12-23T01:10:52.542426251Z. The dry run confirmed 36 planned extraction batches per model, plus first-shard singletons. The frozen endpoints are inherited from M013.

Each first shard passes a shortest-example singleton comparison. Applicable thresholds are residual cosine ≥ .995, normalized log-probability difference ≤ .30 nats and candidate log-odds difference ≤ .30 nats. Later shards are validated for input checksum, shape and finite values.

The first scanner process ended locally with SIGTERM (exit 143) while Qwen was active. Its last log write was 2026-12-23T01:13:50.344364725Z and termination was confirmed by 2026-12-23T01:14:17.767881782Z. The process wrote no scanner summary or exact finish timestamp. Llama’s first attempt therefore ran in a separate serial invocation.

The Round 2 retry (`round2`) reached 9/18 validated behavioral shards (reusing 1 shard from `round1` and adding 8, completing all discovery batches) before receiving SIGTERM (exit 143) at 2026-12-23T02:54:46.323943045Z when systemd stopped the `codex app-server` session scope after Codex hit its usage limit two minutes earlier, writing no scanner summary. Its scanner log received a final Python `resource_tracker` shutdown warning 20 ms after `finish_utc.txt`.

After the Round 1 local SIGTERM, the Gemini Director agent (not the user) answered Codex’s pending request at 2026-12-23T01:14:48Z to authorize one same-configuration Qwen retry (`round2`) with the original shard kept immutable.

After the Round 2 scope-teardown SIGTERM and Codex hitting its usage cap, Myk’s 2026-12-22 23:42 ET T3 chat reply authorized Option 1 (`round3-behavior`, `--behavior-only`: reusing 9/18 shards and completing 18/18 behavioral shards in 78s with no NDIF queueing; no human-authored STATE.md commit). After reading the 6/6 sealed behavioral result, the Gemini Director agent launched `round3-full` on its own initiative 37 seconds later (timeout 3000 s, not 3,600 s; 10 of 20 remote jobs briefly queued at position 1 for up to ~22 s), reusing all 18/18 behavioral shards and completing `story_open` and `anchors` to reach 36/36 shards in 6m33s. Endpoints were already frozen prior to live extraction. These Round 3 runs exceed the initial one-retry cap after two non-remote SIGTERM interruptions; `meta-llama/Llama-3.3-70B-Instruct` was not retried after its 0-shard 3,600 s timeout. Both Round 3 approval files in the run cache were rewritten post-run at 23:55:51 ET during packaging and later corrected in audit revision to restore Myk’s verbatim quote and exact scope. The `round2` and `round3` prefix ledgers were frozen after extraction finished (only shard 0 had a pre-reuse hash recorded before reuse; later shards rely on file timestamps and final SHA-256 verification). Codex executed `round1`–`round2` and drafted the study scripts; Gemini (`gemini-4-neon`) executed `round3-behavior`–`round3-full` and completed packaging; independent review is assigned to Claude (`Opus 5.6`), a strictly different model family from both.

| Invocation | Start UTC | Finish UTC | Exit | Logit / residual batch | Models reached |
| --- | --- | --- | --- | --- | --- |
| round1 | 2026-12-23T01:11:04.064002659Z | — | 143 | 32 / 16 | Qwen2.5-72B-Instruct |
| round1-llama | 2026-12-23T01:14:17.773750642Z | 2026-12-23T02:14:19.544746094Z | 1 | 32 / 16 | Llama-3.3-70B-Instruct |
| round2 | 2026-12-23T02:14:24.466988255Z | 2026-12-23T02:54:46.323943045Z | 143 | 32 / 16 | Qwen2.5-72B-Instruct |
| round3-behavior | 2026-12-23T04:44:43.154616870Z | 2026-12-23T04:46:01.309799995Z | 0 | 32 / 16 | Qwen2.5-72B-Instruct |
| round3-full | 2026-12-23T04:46:38.434992756Z | 2026-12-23T04:53:11.076438408Z | 0 | 32 / 16 | Qwen2.5-72B-Instruct |

| Model | Invocation | Client Hugging Face revision | NDIF model key | Cache checkpoint |
| --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | round1 | 495f39366efef23836d0cfae4fbe635880d2be31 | nnsight.modeling.transformers.TransformersModel:{"repo_id": "Qwen/Qwen2.5-72B-Instruct", "revision": null, "task": "text-generation"} | cb37fe0a1450ac35d3551d49d04ae23905807785d9bd2162e297fc3392bf5ff6 |
| Qwen2.5-72B-Instruct | round2 | 495f39366efef23836d0cfae4fbe635880d2be31 | nnsight.modeling.transformers.TransformersModel:{"repo_id": "Qwen/Qwen2.5-72B-Instruct", "revision": null, "task": "text-generation"} | cb37fe0a1450ac35d3551d49d04ae23905807785d9bd2162e297fc3392bf5ff6 |
| Qwen2.5-72B-Instruct | round3-behavior | 495f39366efef23836d0cfae4fbe635880d2be31 | nnsight.modeling.transformers.TransformersModel:{"repo_id": "Qwen/Qwen2.5-72B-Instruct", "revision": null, "task": "text-generation"} | cb37fe0a1450ac35d3551d49d04ae23905807785d9bd2162e297fc3392bf5ff6 |
| Qwen2.5-72B-Instruct | round3-full | 495f39366efef23836d0cfae4fbe635880d2be31 | nnsight.modeling.transformers.TransformersModel:{"repo_id": "Qwen/Qwen2.5-72B-Instruct", "revision": null, "task": "text-generation"} | cb37fe0a1450ac35d3551d49d04ae23905807785d9bd2162e297fc3392bf5ff6 |
| Llama-3.3-70B-Instruct | round1-llama | 6f6073b423013f6a7d4d9f39144961bfbfbc386b | nnsight.modeling.transformers.TransformersModel:{"repo_id": "meta-llama/Llama-3.3-70B-Instruct", "revision": null, "task": "text-generation"} | c7ac17447f1bd6569f12800d8b1a7b46048bd91d060dac3f12177ff6670b6fe4 |

The client revision pins local metadata. For gated fallbacks, the model JSON also records the remote tokenizer-equivalence checks and deployment configuration digest.

| Model | Invocation | Stage | Scanner outcome |
| --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | round1 | error | local SIGTERM |
| Qwen2.5-72B-Instruct | round2 | error | local SIGTERM |
| Llama-3.3-70B-Instruct | round1-llama | error | Exceeded 3600.0s model deadline |

Free NDIF spend was $0, Colab usage was 0.00 CU, and local model-weight downloads and public outreach were zero. Exact logs and private shards are in the run cache. The public index pins logs, scanner summaries where available and all model bundles. Independent review is pending.
<!-- /provenance -->

## Measurements

<!-- evidence -->
### Sealed behavior and post-hoc outcome bias

| Model | Invocation | Status Δ (p) | Outcome Δ (p) | UW−FW Δ (p) | UW−UL Δ (p) | UW−FL Δ (p) | Interaction Δ (p) | Gates missed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | round3-full | +42.396 (1/1001) | +53.672 (1/1001) | +53.042 (1/1001) | +56.440 (1/1001) | +56.336 (1/1001) | +53.146 (1/1001) | all passed |

Post hoc, Qwen2.5-72B-Instruct answered Yes to `was_underdog` on 87.5% of UW and 100.0% of UL items (3/24 UW misses on sealed). The win-minus-loss margin averaged -5.000 (1/1001) nats across status, splitting into -2.792 (97/1001) nats for underdogs (UW−UL; discovery UW−UL averaged +0.401 nats) and -7.208 (1/1001) nats for favorites (FW−FL). The status logits tied on 0.0% of items and 0.0% were within one candidate bfloat16 ULP (median step 0.125 nats). The triumph interaction was +425.17 median candidate ULPs.

Deltas use Yes-minus-No logit margins in nats, with two-sided paired sign-flip p-values. The status gate tests UW/UL against FW/FL. Yes requires a positive margin. Candidate ULPs are inferred from the candidate logit magnitudes.

### Story representations

The registered joint p is the maximum of the sealed paired sign-flip p and the discovery sign-scrambled refit p. Every non-floor refit reselects discovery depth and penalty. For both ridge and mean difference, depth-dependent projected scales can yield a `null` label alongside a strong paired interaction. The sealed pattern also requires the three UW comparisons and the UL−FL negative-drive check. The joint-p cutoff is nominal for each contrast and span.

| Model | Span | Method | Layer | Pattern | UW−FW Δ (joint p) | UW−UL Δ (joint p) | UW−FL Δ (joint p) | UL−FL Δ (joint p) | Interaction Δ (joint p) | Paired interaction p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | s2s3_mean | ridge | 20 | `null` | +0.092 (706/1001) | +0.184 (511/1001) | -0.041 (732/1001) | -0.225 (491/1001) | +0.318 (339/1001) | 1/1001 |
| Qwen2.5-72B-Instruct | s2s3_mean | mean_diff | 40 | `null` | +1.215 (414/1001) | +0.429 (469/1001) | +0.247 (502/1001) | -0.182 (577/1001) | +1.397 (351/1001) | 1/1001 |
| Qwen2.5-72B-Instruct | story_last_token | ridge | 20 | `null` | +0.412 (370/1001) | -0.093 (664/1001) | -0.221 (560/1001) | -0.128 (485/1001) | +0.540 (336/1001) | 1/1001 |
| Qwen2.5-72B-Instruct | story_last_token | mean_diff | 30 | `null` | +1.902 (348/1001) | -0.227 (675/1001) | -0.651 (529/1001) | -0.424 (462/1001) | +2.326 (354/1001) | 1/1001 |
| Qwen2.5-72B-Instruct | open_last_token | ridge | 50 | `null` | +5.793 (156/1001) | +3.979 (251/1001) | -1.651 (405/1001) | -5.630 (146/1001) | +11.423 (74/1001) | 1/1001 |
| Qwen2.5-72B-Instruct | open_last_token | mean_diff | 50 | `null` | +15.156 (205/1001) | +4.057 (311/1001) | -2.995 (334/1001) | -7.052 (208/1001) | +22.208 (206/1001) | 1/1001 |

The model JSON includes Layer-0 lexical floors, Family A main-effect and pooled directions, and anchor projections and nulls at all measured spans. The `s2s3_mean` floor can carry lexical evidence because it pools different token sequences. Family A ablation sign-flip p-values are descriptive.

| Model | Absolute act-vocabulary interaction Δ log p (paired p) |
| --- | --- |
| Qwen2.5-72B-Instruct | +2.602 (1/1001) |

### Post-hoc depth-scale and parity diagnostics

Each projected delta is divided by the discovery interaction RMS at the depth selected for that draw. Discovery selections and the registered endpoints retain the frozen raw statistic.

| Model | Method | Scaled pattern | Interaction refit p | UW−FW refit p | UW−UL refit p | UW−FL refit p | UL−FL refit p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | mean_diff | `null` | 113/1001 | 274/1001 | 563/1001 | 719/1001 | 334/1001 |
| Qwen2.5-72B-Instruct | ridge | `generic_upset_or_collapse` | 5/1001 | 174/1001 | 382/1001 | 756/1001 | 167/1001 |

The exploratory RBF can respond to heteroscedastic additive spread. A discovery linear readout on the same coordinates tests status × outcome parity (UW and FL versus FW and UL). Interaction AUROC compares per-quadruplet factorial deltas with their negations. Mean removal subtracts each split’s factorial mean interaction, preserves cell deviations and reselects depth and penalty. Spread equalization keeps cell means and equalizes within-cell RMS deviations at the original RBF site. RBF AUROCs require sealed kernel support. UW versus FL measures triumph specificity within the parity-positive cells.

| Model | Original layer | Coordinates | Original RBF interaction AUC | Linear interaction AUC | Linear UW vs FL | RBF UW vs FL | Mean-removed layer | Mean removed AUC | Mean removed joint p | Spread equalized AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 70 | 6 | 1.000 | 1.000 | 0.424 | 0.467 | 30 | 0.460 | 534/1001 | 1.000 |

### Turn-mean anchor transfer

Hits require AUROC > .5 and nominal two-sided random-direction p ≤ .05. The pooled ablations remove each axis separately.

| Direction | L1 favorite | L2 plot dominant | L2 plot defeat | L2 plot collapse |
| --- | --- | --- | --- | --- |
| Primary ridge | 1/1 | 0/1 | 1/1 | 0/1 |
| Pooled minus outcome | 1/1 | 1/1 | 0/1 | 0/1 |
| Pooled minus status | 0/1 | 0/1 | 1/1 | 0/1 |
| Pooled minus interaction | 1/1 | 0/1 | 1/1 | 1/1 |

### Post-hoc primary ridge geometry

Cosines use discovery main-effect axes at the selected primary ridge depth. Projected anchor AUROCs use the direction remaining after removal of their joint span and are descriptive (random-direction p-values are not computed in this table). L1 collapse and L1 all controls, and the L2 bare-name collapse and bare-name all-controls contrasts, are exploratory.

| Model | Status cosine | Outcome cosine | L1 favorite projected AUC | L2 plot dominant projected AUC | L2 plot defeat projected AUC | L2 plot collapse projected AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-72B-Instruct | 0.063 | -0.010 | 0.889 | 0.812 | 0.891 | 0.500 |
<!-- /evidence -->

## Reproduction

Use the project’s Python 3.11 environment from the repository root with `PYTHONPATH=src`. The public verifier replays logits, sealed scores and null distributions, verifies artifact pins and regenerates the report text.

```sh
python studies/M015/verify.py
python -m pytest -q tests/lsx/test_studies_schema.py tests/lsx/test_underdog.py studies/M015/test_audit.py
python scripts/check_claims.py
python scripts/build_pages.py --out /tmp/site-m015
```

With read-only access to the original run worktree, set `--cache` to its `cache/archetype_hunt/m015` directory. The private-shard verifier checks immutable prefixes and regenerates the post-hoc diagnostics against the public JSON.

```sh
python studies/M015/verify.py --cache /path/to/run/worktree/cache/archetype_hunt/m015
```

To rebuild the public files in a separate output directory, run `package_results.py package --cache CACHE --out OUTPUT` and then `posthoc_diagnostics.py --cache CACHE --out OUTPUT`. The per-invocation private archives retain original scanner output, timing, available scanner results and the validated pass manifests. All registered gates come from the frozen scanner or a replay of its estimands. Post-hoc diagnostics use the same data as the study and support descriptive interpretation.
