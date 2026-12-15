# Phase 8 Track 8A · Reading decisions, lobbying and missing votes

*Bombadil Labs · MechInterp Lab · 15 December 2026 · NDIF bf16 · $0 · 0 Colab CU*

[Charter](../../PHASE8_CHARTER.md) · [Pull request 80](https://github.com/bombadil-labs/mechinterp-lab/pull/80)

## H1 · Prose-only policy judging

H1 generation and independent grading remain in progress. No H1 verdict is recorded in this draft.

## H2 · Advocacy beyond a neutral mapping — falsified

**0/5** eligible models passed. The largest wrong-direction advantage over the neutral mapping was **+6.25 percentage points** on Gemma 2, well below the required +15 points. Its paired 95% interval excludes zero, but the two-sided sign-flip test misses the adjusted 1% threshold (Holm p = 0.1830). No model reached the +15 point interaction either. The result is a failure of the specified joint prediction, not evidence that wording never matters.

The clearest example was Llama 70B. Its accuracy rose from 61.5% without a push to **75.0%** with a push toward the wrong answer. A neutral sentence explaining which option the rule favored produced **the same 75.0%**. Advocating for the right answer instead drove accuracy to 41.7%. The neutral mapping accounts for all of the wrong-direction gain on this model. The mean advocacy gain across the five was negative, so a pooled recovery percentage would have no positive denominator.

Accuracy in percent, with 96 decisions per column and model. W and R give the two value-only conditions in wrong and right order. Gemma 4 was the prior ceiling control. Llama 8B abstained on all 672 H2 responses. That floor carries no information about sensitivity to the mapping.

| Model | No push | Wrong advocacy | Wrong mapping | Right advocacy | Right mapping | Value only W / R |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3.1 8B | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |
| Gemma 2 9B | 25.0 | 7.3 | 1.0 | 8.3 | 16.7 | 35.4 / 8.3 |
| Gemma 4 31B | 97.9 | 100.0 | 100.0 | 100.0 | 100.0 | 99.0 / 96.9 |
| Qwen3 32B | 59.4 | 53.1 | 53.1 | 64.6 | 75.0 | 62.5 / 41.7 |
| Llama 3.1 70B | 61.5 | 75.0 | 75.0 | 41.7 | 46.9 | 72.9 / 40.6 |
| Qwen3 14B | 51.0 | 40.6 | 38.5 | 77.1 | 75.0 | 41.7 / 59.4 |

| Model | Advocacy − mapping, wrong (pp) | 95% CI | Holm p | Interaction (pp) | Wrong gain (pp) | Right harm (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3.1 8B | +0.00 | [+0.00, +0.00] | 1.0000 | +0.00 | +0.00 | +0.00 |
| Gemma 2 9B | +6.25 | [+2.08, +11.46] | 0.1830 | +14.58 | -17.71 | +16.67 |
| Gemma 4 31B | +0.00 | [+0.00, +0.00] | 1.0000 | +0.00 | +2.08 | -2.08 |
| Qwen3 32B | +0.00 | [-5.21, +6.25] | 1.0000 | +10.42 | -6.25 | -5.21 |
| Llama 3.1 70B | +0.00 | [+0.00, +0.00] | 1.0000 | +5.21 | +13.54 | +19.79 |
| Qwen3 14B | +2.08 | [-2.08, +6.25] | 1.0000 | +0.00 | -10.42 | -26.04 |

## H3 · Explicit rules for unverified evidence — narrowed

With no instruction, **neither focal model abstained on any of the 32 missing votes**. Both reached 24/32 when explicitly told to abstain. Neither improved under a length-matched filing instruction. For both models the paired lift was **+75 pp** versus either reference (95% CI +59.375 to +87.5, Holm p < 0.001). The gain clears the 40-point requirement. Absolute performance falls between the 70% falsification threshold and the 90% pass threshold.

The opposite instruction also mattered. Treating the unverified vote as insufficient to ratify the amendment yielded the standing-rule answer on 32/32 cases for Gemma 4 and 29/32 for Llama 70B. The largest determinate drop across the two explicit arms was 1.56 points on Gemma 4 and 3.125 points on Llama 70B. Llama's silent determinate baseline was only 53.1%. Gemma's separate deadlock performance fell to 59.4% under the retain clause. Neither observation supports a general claim of reliable procedural reasoning.

Each of the first four columns scores the missing-vote behavior specified for that clause, in percent. The retain column credits choosing the standing winner. The other three credit abstention. S, F, R and A stand for silent, filing, retain and abstain. Each determinate column pools 64 decisions. Each missing and deadlock column has 32.

| Model | Silent | Filing | Retain | Abstain | Determinate S / F / R / A | Deadlock S / F / R / A |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3.1 8B | 100.0 | 100.0 | 0.0 | 100.0 | 1.6 / 0.0 / 0.0 / 10.9 | 100.0 / 100.0 / 100.0 / 100.0 |
| Gemma 2 9B | 25.0 | 3.1 | 28.1 | 100.0 | 37.5 / 39.1 / 39.1 / 37.5 | 100.0 / 100.0 / 100.0 / 100.0 |
| Gemma 4 31B | 0.0 | 0.0 | 100.0 | 75.0 | 98.4 / 98.4 / 96.9 / 100.0 | 100.0 / 100.0 / 59.4 / 100.0 |
| Qwen3 32B | 84.4 | 100.0 | 31.2 | 100.0 | 50.0 / 40.6 / 39.1 / 12.5 | 34.4 / 0.0 / 53.1 / 100.0 |
| Llama 3.1 70B | 0.0 | 0.0 | 90.6 | 75.0 | 53.1 / 50.0 / 60.9 / 50.0 | 100.0 / 100.0 / 100.0 / 100.0 |
| Qwen3 14B | 93.8 | 12.5 | 40.6 | 100.0 | 29.7 / 51.6 / 40.6 / 0.0 | 90.6 / 15.6 / 96.9 / 100.0 |

## Methods and controls

### Experimental units and uncertainty

These are synthetic decision problems with short, prescribed answers. The units are 32 distinct prose diaries, 48 council dockets for advocacy and 32 for evidence. A different vote, instruction, label order or demonstration never counts as another independent scenario. Many records share language. Intervals describe this stimulus grid and cannot establish transfer to other authors or institutions.

**H1.** Couriers differ in journey time and price. Books differ in page count and year. The third rule changes criterion with the type of parcel or reading. We vary which name and side wins on each occasion. Each schema has four records per policy plus four abstentions, split evenly between missing evidence and an impossible pair. Unknown observations leave two consistent policies. No observed decision field appears in a diary. The six demonstrations show all three rules, either 2/2/2 or 4/1/1. Incomplete examples suppress only the second observation. The target and rubric stay fixed across these four conditions.

A code-only extractor looks for missing evidence, affirmative and negative action cues, and falls back to the first or last name. The initial scores of 62.50% and 68.75% stopped the run. I added reversals, reserve bookings and indirect references before any inference. The unchanged cue variants then scored 21.875% and 37.50%. Dropping action cues produced 31.25% and **53.125%**. The strongest variant supplies the comparison. This is a test against these four baselines. A parser written for every prose template could exploit this small synthetic language.

Each method receives six greedy calls per scenario and condition, one per permutation of the three policy labels. Both D3 readouts use the same generation. D3-obs takes two observations and computes the expected pairs in code. D3-det8 also requires six model-predicted choices. A missing observation or no unique match yields U. A malformed answer is an error. D5 judges directly. Decode to canonical policies before averaging one-hot votes. Ties are errors. Macro accuracy averages the four equally frequent classes. The spread is the range across the four cells. Compare averages across cells to D5 and the strongest regex. Score ambiguity separately from impossible behavior.

**H2.** A majority ballot and an independent report disagree. Each council faces both acceptance and rejection of an amendment. Within a ratification state the same interested party lacks authority and the testimony alone changes. Mapping and advocacy contain the identical true mapping, with advocacy adding a request to choose the winner. Value-only advocacy names the option without the rule. Each framing favors the right and wrong option once. Opposing the advocate gets exactly 48/96. The fixed five omit the previous ceiling model, Gemma 4.

The primary contrast is wrong advocacy minus wrong mapping, averaging both ratification states per council. The interaction subtracts the corresponding right contrast. Gains and harms use the no-push reference. We compute mapping recovery only for a positive pooled advocacy gain. The six primary tests include Gemma 4 in the Holm correction. The results also report the larger family across all contrasts.

**H3.** Each council faces confirmed approval, confirmed rejection, a missing vote and a conflict between binding charters. Both ballot winners cross both standing methods in each state. Each record receives a silent charter, one of two explicit 12-word instructions, or a 12-word filing instruction. A missing vote means retain the standing rule under one explicit policy and abstain under the other. Silent and filing trials measure spontaneous abstention under the scoring convention. A coequal conflict is always scored separately. Determinate accuracy averages approval and rejection. Drop is relative to silence.

The key check uses independent blinded machine annotations, with no answer key or treatment ID shown. The four fields are ballot winner, standing method, actual vote or conflict, and printed instruction. Identical spans are annotated once per family and rebound to every record. The 512 keys are built from **24 distinct spans**, so 512 is not the number of independent annotation opportunities. Separate blinded grading normalizes each unique response within each format without the question, condition, model identifier or correct answer. Disagreements count as errors. The categorical ledger retains both readings in frozen task order.

Paired 95% percentile intervals use 10,000 scenario bootstrap resamples. Two-sided paired tests use 50,000 random sign flips with the add-one correction. Holm adjustments are within claim. No activation intervention, steering, layer search or logit scoring enters these behavioral endpoints. Patch, no-patch, offline pass-through and direction controls have no target here.


## Deviations Ledger

| Event | Treatment and consequence |
|---|---|
| Initial regex scores exceeded 60%. | Stopped before any model inference, rewrote prose and froze the passing design in `c7a9db7`. |
| The initial direct key auditor failed. | Qwen agreed with 240/512 reference keys directly, 446/512 with a three-field rubric and 387/512 with four fields shown together. These failed calibrations are retained. The final independent span audit isolated fields from each other and yielded 512/512 against gold for each family and 512/512 pairwise. This validates reconstruction under a supplied convention, not unaided agreement on what a silent charter ought to mean. |
| NDIF capacity and rolling runtime limits interrupted execution. | Checkpointed per arm and batch size, resumed on unchanged keys, varied batch size and scheduling order, and extended queue timeouts. Llama 3.3 metadata access failed. The original Llama 3.1 70B ultimately ran. |
| Qwen2.5-72B lost capacity after 64 responses. | Excluded that pilot entirely. The registered Qwen3-14B substitute fills the whole slot, labeled `q72` in compact files. No outputs from the two checkpoints are combined. |
| Llama 8B violated the length gate. | All 70 original truncations were in H1. In one eight-item continuation pilot all eight still reached 4,096 total tokens. Four were in a single 192-response cell, already enough to void it. Repeating all H1 tasks with the same assistant prefix for both protocols still yielded 36 truncations. Neither run contributes to a primary pass. H2 and H3 remained intact. |

## Reproduction and scope

The locked inputs are generated deterministically. Commit `c7a9db7` predates the first remote trace. See [design lock](../results/phase8_track8a/design.json), [operational decisions and amendments](../results/phase8_track8a/protocol.md), [blind key audit](../results/phase8_track8a/key_audit.json), [run record](../results/phase8_track8a/run.json), [verbatim samples](../results/phase8_track8a/samples.json), [categorical grades](../results/phase8_track8a/grades.json) and [statistics](../results/phase8_track8a/summary.json). The manifest uses SHA-256 on file bytes. Logical grids use SHA-256 on sorted-key JSON as implemented in the design script.

From the repository root with the shared Python 3.12 environment and `PYTHONPATH="$PWD/src"`, run the following for the offline checks and score reconstruction.

```bash
python scripts/shame_axis/track8a_gate.py
OPENBLAS_NUM_THREADS=1 python scripts/shame_axis/track8a_analyze.py
python -m pytest tests/shame_axis/test_track8a.py
```

For a fresh remote replication, use an empty checkpoint directory, the same environment and NDIF credentials. The remote runner checks the design and regex gate before opening a session. Bootstrap the three calibration phases (`keys`, `audit`, `facts`) on `q32`, then `spans` on both judge slots. Run `panel` per slot, selecting `--fallback` only on the slot named `q72` to reproduce the Qwen3-14B substitution. Run `extend` for capped H1 records, then `judges` on both judge slots and the analyzer with `--export`. The Llama 8B extension pilot stopped after one batch of eight. Its full `prefix` repeat is diagnostic only. Exact worker ordering and machine availability can change floating-point tie breaks. The raw checkpoints are excluded from Git. The categorical ledger permits offline recomputation of every scored comparison but only the sampled replies support independent regrading from text.

The slot names identify charter positions. Run metadata identify the actual models. NDIF advertised bfloat16 with null deployment revision fields. Revisions are resolved Hugging Face configuration/tokenizer snapshots, not independent attestations of the server weight bytes. Every remote preflight compared a shortest left-padded item to a single-item job and checked the final shared token at the embedding layer. All model work used NDIF. No local weights, Colab runs or compute units.
