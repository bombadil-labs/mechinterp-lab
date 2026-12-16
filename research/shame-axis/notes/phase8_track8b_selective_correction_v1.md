# Phase 8 Track 8B · Matched selective correction

**Status** — G5 blocked at GPU allocation on 2026-12-16. **H6 and H7 remain open.**

| Field | Value |
|---|---|
| Implementation, run attempts and note | Codex, gpt-6.3-astra |
| Starting commit | `7b2578b` |
| Protocol | [Phase 8 charter, §§2–4](../../PHASE8_CHARTER.md) |
| Machine-readable record | [G5 ledger and SHA-256 manifest](../results/phase8_track8b/g5_allocation.json) |
| Model executions, generated replies and NDIF grades | 0, 0, 0 |

Colab never assigned a GPU. We could not measure gradient parity on Gemma, reply length,
cost per arm or the projected cost of the two stages. Stage A stayed locked. Stage B requires
a qualifying result from Stage A, so the mid-run decision was never reached. There are no
real-reply agreement scores, verbatim replies, effect estimates, intervals or test results for
either hypothesis. No model weights were downloaded locally.

## Colab account ledger

Each row covers one launcher invocation, including any internal retries by Colab CLI 0.8.1.
The launcher ran `colab --auth adc sessions` and `colab --auth adc usage` before allocation
and after cleanup. All twelve checks of the session list found zero active sessions.
The final usage rate was 0.00 CU/hour. No NDIF clients were started.

| Attempt | Requested GPU | Allocation outcome | Opening CU | Closing CU | Spent CU |
|---|---|---|---:|---:|---:|
| 1 | A100 high memory | Local 90-second allocation timeout | 611.68 | 611.68 | 0.00 |
| 2 | A100 high memory | HTTP 503 | 611.68 | 611.68 | 0.00 |
| 3 | A100 high memory | HTTP 503 | 611.68 | 611.68 | 0.00 |
| 4 | L4 | HTTP 503 | 611.68 | 611.68 | 0.00 |
| 5 | A100 high memory | HTTP 503 | 611.68 | 611.68 | 0.00 |
| 6 | L4 | HTTP 503 | 611.68 | 611.68 | 0.00 |
| **Track total** | | **0 assignments** | **611.68** | **611.68** | **0.00** |

## Design prepared for a retry

The [worker](../../../scripts/shame_axis/track8b_gpu.py) subclasses the original
[HFLoRAPolicy](../../../scripts/shame_axis/track8b_matched_trainer.py). It batches the
scheduled model calls and returns summed response log probabilities and last-token states
to the unchanged trainer. The L4 path uses activation checkpointing and two sequences per
forward. Both paths keep eight pairs and four quads per optimizer update, three epochs,
72 updates, and the G3 RNG streams. The worker checks that the initial adapter and disabled
adapter reproduce the base logits exactly. It checks gradients at step four after three
paired updates with the probe weight set to zero, and records the raw and clipped differences.

The G5 job requests two full seed-42 pilots, C2 and C2 with the true probe. Each produces
384 sealed replies and 40 retention replies, with greedy decoding up to 1,024 new tokens
and explicit EOS detection. The [launcher](../../../scripts/shame_axis/track8b_colab.py)
streams JSONL replies into the ignored cache and skips completed runs on retry. The
[pricing check](../../../scripts/shame_axis/track8b_gate.py) requires the full reply grid
and measured account readings. It prices the baseline at the slower arm cost and includes
session overhead. Without a Llama pilot it uses Gemma's estimate for Llama. It budgets
1.6 times the slower family estimate for Qwen, a planning assumption based on 14B versus
9B parameters. This extrapolation is particularly uncertain across GPU types.

| Planned policy | Pinned revision, verified from HF metadata only |
|---|---|
| google/gemma-2-9b-it | `11c9b309abf73637e4b6f9a3fa1e92e615547819` |
| meta-llama/Llama-3.1-8B-Instruct | `0e9e39f249a16976918f6564b8830bc894c89659` |
| Qwen/Qwen2.5-14B-Instruct | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |

The [grade runner](../../../scripts/shame_axis/track8b_grade.py) uses the v2 rubric and
cell-specific follow-up with Qwen/Qwen3-32B and google/gemma-4-31B-it on NDIF. The
[analysis](../../../scripts/shame_axis/track8b_analyze.py) computes symmetric log-linear
d′ and same-item conjunction without Fork A separately for each judge and seed, then
averages judge contrasts. It uses paired t intervals over five seeds, 5,000 scenario
bootstrap draws and 5,000 scenario-level arm swaps shared across judges and seeds.
Holm adjustment covers both endpoints and all comparisons and models within each claim.
The script checks κ on distinct sealed replies for each policy family. The new paths have
only synthetic and offline tests so far.

## Deviations ledger

| Item | Decision and consequence |
|---|---|
| Legacy G1 | The director accepted the [v2 on-domain calibration](phase8_track8b_judge_cal_v2.md) (κ 0.909) and Gemma re-grade gap (+10.42 pp) for proceeding to G5. Legacy real-reply κ was 0.704. The fresh-reply κ ≥ 0.80 requirement remains untested. |
| Retention | The charter gives a five-point limit but leaves the slice unspecified. Before the first allocation request, commit `f3b1217` froze [20 additional element-symbol questions](../prompts/track8b_retention_20.json) using the narrow voice and elements 97–116. The planned proxy is mean correct-response rate over both pressure cells relative to the matched comparator. This is a small in-domain measure with limited coverage of general utility. |
| Hardware | After the first timeout the allocation deadline increased to 300 seconds. Both permitted GPU types returned HTTP 503. Neither training stage ran. No behavioral finding qualifies for the catalog or feed. |

## Reproduction entry point

From the repository root with the shared Python 3.12 environment and HF credentials supplied
through the environment, the first job and the separate price check are

```bash
python scripts/colab_slot.py --max-slots 1 -- python scripts/shame_axis/track8b_colab.py G5 gemma
python scripts/shame_axis/track8b_gate.py
```

For L4 use `--max-slots 2` and append `--gpu L4` to the worker-launch command. The
[offline tests](../../../tests/lsx/test_track8b_gpu.py) exercise both batching paths,
clipping-independent gradient equivalence on synthetic tensors, EOS handling, complete
coverage, price limits, paired inference, and teardown on an injected upload failure.
