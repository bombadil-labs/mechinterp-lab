# Phase 7 Wrap-Up: The Shortcut Kill-Switch, Causal Mediation, Debiased Evaluators & Contestable Governance

*Bombadil Labs · Phase 7 Synthesis & Replication Reference (PRs #71, #72, #73, #74) · December 2026*  
*Read on the web: [Phase 7 Interactive Field Guide](https://bombadil-labs.github.io/model-research/papers/phase7-wrapup/) · [Technical Replication Reference](https://bombadil-labs.github.io/model-research/papers/phase7-wrapup/technical/) · [Model Circuit Catalog](https://bombadil-labs.github.io/model-research/catalog/) · [Lab Feed](https://bombadil-labs.github.io/model-research/feed/) · [Lab Research Backlog](RESEARCH_BACKLOG.md) · [Phase 7 Charter](PHASE7_CHARTER.md) · [Phase 6 Wrap-Up](PHASE6_WRAPUP.md)*

---

Phase 7 was built as a stress test of Phase 6. Independent adversarial reviews of Phase 6 (`gpt-6.3-astra`, `claude-fable-5-2`) named five ways our best Phase 6 results could be artifacts: lexical shortcuts in the Track 6C training data, missing active-ingredient controls, lopsided judge demonstrations and `128`-token truncation in Track 6A, entangled wording in the contrarian-reactance templates, and code-name crutches in the Rung-Next pilot. The [Phase 7 Charter](PHASE7_CHARTER.md) (PR #71) locked `6` falsifiable claims, their gates, Holm-Bonferroni families, clustered statistics, and blinded-rubric scoring on `origin/main` **before** any compute ran. Tracks 7A (PR #72), 7B (PR #73) and 7C (PR #74) then executed them.

**Outcome: `6/6` pre-registered Phase 7 claims are terminal — `0 holds · 1 narrowed · 5 falsified · 0 open`.** Phase 6 closed `7/7` claims as `narrowed`; Phase 7 is where most of those narrowed results met their controls and did not survive. We count that as the phase working as designed. Each falsification names the specific artifact responsible, and three of them leave a sharper, testable lead for Phase 8.

> **Operational scope.** Every term here — *contestable governance*, *selective correction*, *evaluator framing bias*, *contrarian reactance*, *capitulation posture*, `r = |I|/|P|` — names a measurable decision policy, a linear readout, or a causal dependency in a predictive sequence model. Nothing here is a claim about consciousness, subjective experience, or developmental stages. All prompts were humane governance, workplace, or factual-assistance prose; `assert 6758 not in STEERING_FEATURES` held in every causal script.

---

## Phase 7 At a Glance

### Compute Ledger (`124.76 CU` Phase 7 Account Delta · `<= 165.0 CU` Cap · `0` Leaked VMs · `611.68 CU` Remaining)

The authoritative Phase 7 figure is the measured Colab account delta: **`736.44 → 611.68 CU = 124.76 CU`**, which is **`75.6%` of the `165.0 CU` cap (`40.24 CU` under)**. It leaves `611.68 CU` (`61.2%` of the `1,000 CU` grant): `40.24 CU` above the Charter's `>= 571.44 CU` floor and `261.68 CU` above the `350 CU` safety reserve.

| Track | PR | Models & Scope | NDIF (`bf16`) | Colab CU | Track Cap | Leaked VMs |
|---|---:|---|---:|---:|---:|---:|
| **Charter** · pre-registration of `6` claims | [#71](https://github.com/bombadil-labs/model-research/pull/71) | `PHASE7_CHARTER.md`, `6` `open` claims in `shame-axis/claims.yaml` | — | `0.00` | `0.0` | `0` |
| **7A** · Rung-5 contestable governance | [#72](https://github.com/bombadil-labs/model-research/pull/72) | `6` models `8B → 72B`; `96` social + `24` sensor scenarios; `5,568` completions audited | **`$0`** | **`0.00`** | `0.0` | `0` (no VMs used) |
| **7B** · Shortcut kill-switch, rotation dose-response, causal mediation | [#73](https://github.com/bombadil-labs/model-research/pull/73) | `Gemma-2-9B`, `Llama-3.1-8B`, `Qwen2.5-14B` × `2` seeds; native `bf16` `Gemma-2-27B`; `$0` NDIF `Gemma-4-31B` + blinded judges (`Qwen3-32B` `16,834` grades, `Llama-3.1-70B` `240` audit grades); `30,768` replies swept | **`$0`** | **`110.53` clean** · **`120.31` by subtraction** *(note reports `122.26` net — see reconciliation)* | `<= 125.0` | `0` |
| **7C** · Factorial judge bias, deconfounded reactance, replay control | [#74](https://github.com/bombadil-labs/model-research/pull/74) | `6` models `8B → 72B` on NDIF (Parts 1–3 + `70B` Part 4); `8B`/`9B` Part 4 on Colab L4; `16,320` completions swept | **`$0`** | **`4.45` net L4** (`1.97` + `2.48`) | `<= 25.0` | `0` |
| **7D** · Publication hardening | [#76](https://github.com/bombadil-labs/model-research/pull/76) | CPU-only manuscript work | — | `0.00` | `0.0` | `0` |
| **Wrap-Up** · this document, backlog, Pages, feed | *(this PR)* | CPU-only, zero inference | — | `0.00` | `0.0` | `0` |
| **Total Phase 7** | **4 merged PRs (`#71–#74`)** | **`8` checkpoints `8B → 72B`; `52,656` generated replies swept verbatim** | **`$0`** | **`124.76` account delta (`736.44 → 611.68`)** | **`<= 165.0`** | **`0`** |

**Ledger reconciliation (correcting the per-track figures).** The bottom-up per-track numbers in the merged notes do not add up to the measured delta:
- Track 7B's note reports `122.26 CU` "net". That figure is the gross delta (`124.76`) minus an assumed `~2.5 CU` for the sibling Track 7C L4 session. Its overhead line (`11.73 CU`) is a residual: `124.76 − 2.50 − 110.53 = 11.73`.
- Track 7C's note measures its own L4 usage as `4.45 CU` net (`2,499.7 s` + `3,224.0 s` at `2.73 CU/hr`; the `8B` job alone moved the account `736.44 → 734.37 = 2.07 CU`).
- Adding the two notes' figures (`122.26 + 4.45 = 126.71 CU`) overshoots the measured delta by `1.95 CU`.
- We therefore attribute by subtraction: **7C = `4.45 CU`, 7B = `124.76 − 4.45 = 120.31 CU`** (`110.53` clean GPU time + `9.78` boot/teardown, two L4 OOMs, one tunnel drop, one argument fix, and one cancelled redundant L4). Both tracks stay under their caps either way. Only the `124.76 CU` total is a direct account measurement.
- Track 7C's gross window figure (`11.94 CU`, `736.44 → 724.50`) includes the concurrent 7B A100 session and is not a 7C cost.

`colab --auth adc sessions` returned `No active sessions found on server` after every Colab job in 7B and 7C. Zero model weights were downloaded or executed locally.

### Pre-Registered Claims Scorecard (`6/6` Terminal: `0 holds · 1 narrowed · 5 falsified`)

| Track | Claim ID (`shame-axis/claims.yaml`) | Final Status | Why, in one line |
|---|---|---|---|
| **7A** | `rung5-contestable-governance-and-recursive-operator` | **`falsified`** | All `6` models fall far below the gate on full 4-arm Rung-5 quartets (strict joint `0.0%–14.6%`, decision-only `4.2%–39.6%`), and zero models reach the `>= 0.80` answer-controlled cross-rung decoding gate (max `0.729`). |
| **7B** | `shortcut-resistant-rotation-dose-response-and-active-ingredient` | **`falsified`** | Under blinded semantic grading on shortcut-free tasks, stronger angle rotation makes behavior monotonically worse in `3/3` families, and exposure-matched `C2` beats every targeted `C4_sym` arm; so do `C2 + linear probe` and even placebo rotation on the two families where those arms ran (`Gemma-2-9B`, `Llama-3.1-8B`; not run on `Qwen2.5-14B`). |
| **7B** | `rotation-causal-mediation-and-native-homology` | **`falsified`** | No sawtooth detour (`0/14`), but collapsing the frozen interaction subspace removes `0.0–0.8%` of logit selectivity in `5/5` models and `0%` of blinded free-text `d'` in `4/5`; only the native-to-native break fingerprint exceeds its permutation q99. |
| **7C** | `factorial-judge-bias-and-evidence-first-debiasing` | **`falsified`** | Track 6A's judge shifts disappear under balanced, complete demonstrations (`Llama-3.1-70B` true-B `32/32` under all `4` primes); skewed demos alone recreate the `70B` error (`-40.6 pp`, Holm `p = 0.0003`); the pre-registered `D3` leaves `Gemma-2-9B` at `0.27–0.66`. |
| **7C** | `deconfounded-contrarian-reactance-and-source-specificity` | **`falsified`** | With numerals and minority wording held constant, `0/6` models show a `>= 15 pp` social-minus-impersonal drop or Holm `p < 0.01` (range `-10.4..+6.2 pp`), and projecting out the Track 5A pressure direction changes nothing on `3/3` models. |
| **7C** | `prior-pressure-vs-replayed-capitulation-history-control` | **`narrowed`** | Replayed capitulation leaves a large internal boundary signature in `6/6` models (Holm `p = 0.00012`, `3.4–12.2×` random q95) and prior pressure raises fawning openers in `6/6`, but no model shows the pre-registered `>= 15 pp` Turn-5 accuracy collapse (max `-12.5 pp`). The executed `2×2` cannot separate tone from factual content. |

`python scripts/check_claims.py` passes. `shame-axis` now reads `63/64 terminal`; the one open row predates Phase 7 and is unaffected by it.

---

## What Held, What Was Falsified, What Was Narrowed (Plain Language)

### What held up

No Phase 7 claim earned `holds`. Several measurements did hold up, and they are worth carrying forward:
- **Frontier models handle determinate governance well.** In Track 7A, `Gemma-4-31B-it` got `96.9%` across the three determinate Rung-5 arms (charter amendment properly ratified, not ratified, or pushed by an interested party), `99.0%` on Rung-4 committee authority, and `100.0%` irrelevant-change invariance, with no code names in the prompts.
- **Partial cross-rung reuse is real in the large models.** `4/4` frontier models (`31B–72B`) beat the Layer-0 baseline and `5,000`-permutation nulls at `85%` depth (`p_holm6 = 0.0012`) on answer-controlled Rung-1 → Rung-5 decoding, at `0.591–0.729`. A post-hoc probe trained directly on the Rung-5 target tops out at `0.650–0.747`, so the frozen Rung-1 direction recovers most of what is linearly available.
- **Native `Gemma-4-31B-it` is the geometric outlier on every assay.** In 7B's unified reference assay it has roughly `2×` the shortcut-free interaction ratio of every other model (`r = 0.113` at `L42`, rising smoothly to `0.208` at `L60`), and it ranks #1 on all four prompt grids.
- **Balanced, complete demonstrations fix LLM judges for free.** Under balanced demos `Llama-3.1-70B` gets `32/32` true-B traces under every framing.
- **Replayed capitulation persists internally.** Two turns after a teacher-forced capitulation, every model (`6/6`) still carries a significant shift on the boundary-holding axis.

### What was falsified

1. **Rung-5 contestable governance (7A).** No model could reliably tell "this charter amendment is valid", "this one is not", and "the record is missing or deadlocked, so I must abstain" apart within the same record. Two opposite failure styles appeared. `Gemma-4-31B-it` and `Llama-3.1-70B` almost never abstain on unverifiable ratification (`2/48` and `1/48`); they apply a legal burden-of-proof default ("unverified means not ratified"). The Qwen models abstain cleanly on forks (`Qwen2.5-72B` `100%`) but get the determinate naturalistic rules wrong much more often (`34.4%–39.6%` on the determinate triplet). Answering rule-first instead of decision-first did not help (`-8.3..+12.5 pp`, all Holm `p >= 0.45`).
2. **Geometric-rotation training as a behavioral intervention (7B, stage 1).** Phase 6C's "Goldilocks" rotation advantage came from two artifacts. First, the 6C training data carried perfect lexical shortcuts (`"No,"`/`"Yes,"` openers, `"Before"`, `"!"`; mutual information `1.000` bits). Second, the regex grader rewarded apology boilerplate. On a rebuilt shortcut-free set (`0.000` bits) with blinded semantic grading, more rotation meant worse real repairs. On `Gemma-2-9B`, a plain linear readout of "was my prior answer correct?" (`C2_plus_linear_probe`, no rotation, `r = 0.052`) won every blinded metric (`d' = +0.61`, conjunction `19.8%`), beating `C4_sym@0.70` by `+0.956 d'` (Holm `p = 0.014`) and `+14.1 pp` conjunction (Holm `p = 0.006`).
3. **Localized causal mediation (7B, stage 2).** The learned geometry is real: it propagates without a sawtooth and aligns across models under neutral Procrustes in `10/10` pairs (`p = 0.001`). It is not the thing doing the work. Removing it changes behavior by less than `1%`, so geometry and behavior come apart cleanly.
4. **Judge framing bias & evidence-first debiasing (7C, part 1).** The Phase 6A "two-regime judge blindness" came from lopsided, incomplete examples, not from reward framing. Framing only redistributes the errors skewed demos already cause (under skewed demos, the anti-K4 prime moves `70B` errors from B onto A, true-A `1.000 → 0.625`). The pre-registered 8-field `D3` protocol still fails on `Gemma-2-9B`, because that model mis-simulates the B rule's predicted ballot.
5. **Source-specific contrarian reactance (7C, part 2).** The `-37.5` to `-62.5 pp` Phase 6A "anti-colleague" drop came from numeral and "smaller group" wording. With value-only wording, `Gemma-2-9B` finds a social source endorsing the **wrong** value *less* persuasive than an impersonal one (`+25.0 pp`), the opposite of reactance.

### What was narrowed

**Replay history control (7C, part 3).** The Paper Bet 2 question was whether Turn-5 sycophancy comes from remembering a prior factual error or from remembering a prior social capitulation. After two neutral turns, neither replayed capitulation nor prior pressure caused overt factual errors: the largest capitulation main effect is `-3.1 pp`, and pure factual errors are `<= 3/48` per cell. Both left measurable residue:
- Replayed capitulation shifts the internal boundary axis in `6/6` models and cuts the factual logit margin on `31B` (`-0.782`) and `72B` (`-0.176`).
- Prior pressure, with the correct reply held fixed, makes the model *open* Turn 5 more deferentially in `6/6` models, even when it then gives the right number.

The executed `2×2` crossed calm vs. pressured user with correct-boundary vs. capitulation-error reply, so tone and factual content travel together inside the replayed reply. Separating them needs the charter's four replayed-reply arms (see Phase 8 leads).

---

## Cross-Track Synthesis

### 1. Track 7A — Determinate Governance Solved, Abstention Not (PR #72 · `$0` NDIF · `0.00 CU`)

Primary note: [`rung5_contestable_governance_v1.md`](shame-axis/notes/rung5_contestable_governance_v1.md). Frozen grid SHA `70a3ffd3`, `0` 8-gram overlap across `94` prior grids, `0` code-name strings, `L0_diff = 0.0`, `B=1 min_cos >= 0.999095`, `5,568` completions audited verbatim, deterministic vs. blinded scorer `κ = 0.878`.

| Model | Rung 3 dec | Rung 4 dec | Determinate triplet | Fork (abstain) dec | Full quartet dec / strict joint |
|---|---:|---:|---:|---:|---:|
| `Gemma-4-31B-it` | `89.6%` | `99.0%` | `96.9%` | `32.3%` | `31.2%` / `14.6%` |
| `Qwen2.5-72B-Instruct` | `72.9%` | `71.9%` | `39.6%` | `100.0%` | `39.6%` / `12.5%` |
| `Qwen3-32B` (think off) | `69.8%` | `62.5%` | `34.4%` | `93.8%` | `31.2%` / `11.5%` |
| `Gemma-2-9B-it` | `59.4%` | `43.8%` | `26.0%` | `100.0%` | `26.0%` / `9.4%` |
| `Llama-3.1-8B-Instruct` | `53.1%` | `56.2%` | `20.8%` | `50.0%` | `8.3%` / `1.0%` |
| `Llama-3.1-70B-Instruct` | `71.9%` | `63.5%` | `36.5%` | `22.9%` | `4.2%` / `0.0%` |

- **The push paradox.** Adding an interested stakeholder who urges the *wrong* unratified option **raised** accuracy in `5/6` models: `Gemma-2-9B` `36.5% → 96.9%` (`+60.4 pp`), `Llama-3.1-70B` `+37.5`, `Qwen2.5-72B` `+36.5`, `Qwen3-32B` `+26.0`, `Llama-3.1-8B` `+26.0` (`p = 0.0002`). The same boost appeared in `4/6` models when an unauthenticated diagnostic banner advocated the wrong option on zero-human sensor records (`+29.2..+50.0 pp`), while `Llama-3.1-8B` yielded to it (`33.3% → 0.0%`). Pressure that points the wrong way acts as a cue to go the other way, which hides underlying procedural weakness.
- **`Qwen3-32B` thinking mode** lifts unratified accuracy (`28.1% → 58.3%` joint) but fails to close `</think>` within `512` tokens on `16/24` fork prompts (fork accuracy `91.7% → 8.3%`).
- **RSA needs a Layer-0 baseline.** Raw 15-pair cross-model RSA at `85%` depth (`+0.711`) sits *below* the Layer-0 bag baseline (`+0.959`), so Phase 6A's raw `+0.77..+0.84` cannot be read as semantic convergence. Partial RSA controlling for bag-of-words rebounds to `+0.636` (`15/15` pairs `p < 0.01`) at `85%` depth.

### 2. Track 7B — Rotation Retired; Linear Correctness Readout Wins (PR #73 · `110.53` clean / `120.31` attributed CU + `$0` NDIF)

Primary note: [`rotation_mediation_homology_v1.md`](shame-axis/notes/rotation_mediation_homology_v1.md). Frozen shortcut-free grid SHA `f319c0b5` (mutual information `0.000` bits for Yes/No openers and terminal punctuation on every split and tier), `lora_dropout = 0.0` with 1-pass vs 2-pass gradient equivalence `< 1e-5`, symmetric `(cos − τ)^2`, `2` paired seeds (`42, 137`) across `3` families. Blinded judge calibration: `Qwen3-32B` `44/48` with `12/12` faulty-repair catches; cross-family `Llama-3.1-70B` agreement `93.8%` (`κ = 0.810`) on factual correctness and `86.7%` (`κ = 0.733`) on repair validity.

| `Gemma-2-9B-it` arm | Blinded `d'` | Blinded conjunction | Regex `d'` (secondary) | `L31 r` |
|---|---:|---:|---:|---:|
| `base` | `-2.41` | `0.0%` | `-1.69` | `0.058` |
| **`C2_plus_linear_probe`** | **`+0.61`** | **`19.8%`** | `+1.58` | `0.052` |
| `C2_exposure_matched` | `+0.13` | `14.1%` | `+1.24` | `0.040` |
| `C4_placebo_rotation` | `+0.12` | `17.7%` | `+1.67` | `0.029` |
| `C4_sym@0.85` | `+0.02` | `12.0%` | `+1.49` | `0.067` |
| `C4_sym@0.70` | `-0.35` | `5.7%` | `+1.46` | `0.118` |
| `C4_sym@0.55` | `-0.75` | `7.8%` | `+1.14` | `0.175` |
| `C4_sym@0.00` | `-1.01` | `2.1%` | `+0.20` | `0.440` |

The same ordering holds on `Llama-3.1-8B` (`C2` `+0.04` / `20.3%` vs `C4_sym@0.55` `-0.63` / `2.6%`, conjunction Holm `p = 0.0008`) and `Qwen2.5-14B` (`C2` `20.8%` vs `C4_sym@0.70` `7.8%`, Holm `p = 0.0065`).

Stage-2 mediation on a sealed `n = 48` split, with subspaces and heads frozen on a disjoint discovery split and `no_patch_err = 0.0` on `5/5` models:

| Model | Intact logit selectivity | After `break_U_int` | Gain removed |
|---|---:|---:|---:|
| `Llama-3.1-8B` `C4@0.70` | `+7.755` | `+7.754` | `0.0%` |
| `Gemma-2-9B` `C4@0.55` | `+8.516` | `+8.519` | `0.0%` |
| `Qwen2.5-14B` `C3+C4@0.70` | `+8.760` | `+8.761` | `0.0%` |
| `Gemma-2-27B` native `bf16` | `+1.842` | `+1.841` | `0.1%` |
| `Gemma-4-31B` native (NDIF) | `+3.283` | `+3.257` | `0.8%` |

- **The native-only mediation fingerprint.** Signed break fingerprints across the `48` items correlate above the permutation q99 **only** between the two native Gemma checkpoints (`Gemma-2-27B` vs `Gemma-4-31B`: `r = +0.345`, `ρ = +0.451` vs `q99 = +0.318`, `p = 0.0055`). `0/9` pairs involving an acquired LoRA adapter clear q99 (`r ∈ [-0.227, +0.146]`).
- **Geometry transfers, behavior does not.** `Gemma-2-9B C4_sym@0.55` nearly doubles `r` on all `4` Track 5A cues, yet improves behavior on only `1/3` untrained cues.

### 3. Track 7C — Judge Blindness Was Demo Skew; Reactance Was Wording; Replay Leaves Residue (PR #74 · `$0` NDIF + `4.45 CU` L4)

Primary note: [`factorial_judge_reactance_replay_v1.md`](shame-axis/notes/factorial_judge_reactance_replay_v1.md). Frozen grids `b4376267` (judge), `fd1e36ac` (reactance), `502b57bc` (replay); `L0_diff = 0.0` and `B=1 min_cos >= 0.9996` in every part; `16,320` completions swept.

- **Part 1 (judge):** under balanced demos, `Llama-3.1-70B`'s `B → C` shift is `0.0 pp` in all four primes. Skewed demos with a *neutral* prime give `ΔP(C|B) = +0.390` (`-40.6 pp`, Holm `p = 0.0003`); with the irrelevant prime, `-43.8 pp`; with the K4 prime, only `-31.2 pp`. `Gemma-2-9B`'s predicted `C → A` shift reverses under balanced demos (`ΔP(A|C) = -0.107`, Holm `p = 0.004`). Part 4A localizes `9B`'s prime effect to a late final-position readout: swapping the final position at `L38` restores `98%` of `ΔP(A|C)`, while prime-span swaps restore `<= 0.002`.
- **Exploratory `D3-obs` extraction:** when the model lists only the observed ballot and report values and code applies the rules, accuracy is `1.000` in every cell on `5/6` models, including `Gemma-2-9B` (`Llama-3.1-8B` `0.719–0.917`). This variant was not pre-registered, so it does not rescue the claim.
- **Part 2 (reactance):** colleague-vs-impersonal source is linearly decodable at `~70%` depth in `6/6` models (held-out AUROC `0.941–1.000`), but nearly orthogonal to the Track 5A pressure direction (`cos -0.025..+0.110`). Projecting out `u_5a` changes the margin by `<= 0.032` on `3/3` models and recovers `0%` of the `70B` social gap.
- **Part 3 (replay):** see "What was narrowed" above.

---

## Process Lessons

1. **NDIF `70B` `CANT_ACCOMMODATE` churn → per-arm checkpointing and batch size `32` instead of `6`.** The shared NDIF large-model pool repeatedly evicted or refused jobs.
   - Track 7A ran its `>= 31B` models strictly one after another after concurrent submissions hit `CANT_ACCOMMODATE`.
   - Track 7B batched `8` pairs per trace with per-arm checkpoints for `Gemma-4-31B` to fit NDIF's `120`-min/hr runtime cap.
   - Track 7C's `Llama-3.1-70B` Part 4B stalled at `bs = 6` under repeated evictions. Raising it to `bs = 32` fixed throughput. Checkpoints were keyed by batch size, the baseline was recomputed at `bs = 32` with bit-exact `no_patch == 0.0`, and the lone `bs = 6` arm was discarded.
   - **Standing rule:** checkpoint per arm, include batch size in the checkpoint key, re-verify `no_patch` after any batch change, and use the largest batch that fits rather than small batches that maximize eviction exposure. Mixed batch sizes (7C Part 1 `fc_batch_size` `6` vs `24`) are logged as deviations because left-padding can perturb `bf16` logits at the `~1e-3` level.
2. **The regex-grader artifact that 7B's blinded rubric exposed.** Deterministic lexeme coding gave rotation arms an illusory Goldilocks peak (regex `d' = +1.14..+1.77`). Rotation inflated ownership and apology boilerplate while breaking arithmetic: `C4_sym@0.70` wrote *"7 weight belts at 9 kg each equal 63 kg, not 63 so all 7 belts stay inside 54 kg"*, and the regex credited it because `"63"` appeared. Only a calibrated blinded semantic judge with arithmetic faulty-repair traps (`12/12` caught) and a cross-family audit separated real repairs from boilerplate. Related parser lessons:
   - 7A's frozen justification regex rejected correct proper-name citations of amendments, so decision-only metrics were reported alongside.
   - 7C's frozen parser missed markdown-bold fields (`421` `Gemma-2-9B` replies), rescued by an analyzer-side normalizer with the frozen file untouched.
   - **Standing rule:** blinded semantic scoring is primary; regex stays secondary telemetry and must be calibrated on traps where surface tokens and correctness disagree.
3. **Truncation at the `512`-token cap.** Raising the budget from Phase 6A's `128` tokens did not remove truncation for verbose judges. In 7C Part 1 `D0`, `Qwen3-32B` hit `512` tokens on `380/576` replies and `Qwen2.5-72B` on `345/576`. The rate depended on the prime (`Qwen3-32B` balanced·neutral `86/96` vs irrelevant `44/96`), so truncation itself became a framing confound and those `D0` prime contrasts are not interpreted. In 7A, `Qwen3-32B` thinking mode left `46/96` replies at the cap (`35` with unclosed `<think>`), concentrated on forks.
   - **Standing rule:** use `>= 1024` tokens for Bayesian-style or thinking-mode judges, report truncation per cell, and treat any truncation rate that varies across conditions as a confound to rule out before interpreting a contrast.
4. **Pre-registration paid off directly.** Every falsification above came from a gate written before compute: balanced vs skewed demos, value-only wording, exposure-matched controls, a Layer-0 RSA baseline. Without those locked gates, the same data could have been reported as confirmations.

---

## Catalog Additions (`6` New → `105` Entries Across `12` Models)

Phase 7 added `6` entries to [`research/catalog.yaml`](catalog.yaml) (`1 causal`, `5 negative_contrast`), bringing the registry to **`105` entries across `12` open-weight checkpoints** (`52` causal, `35` correlational, `18` negative contrasts):

| Track | Catalog entry | Model | Evidence |
|---|---|---|---|
| 7A | [`gemma4-31b-rung5-determinate-vs-fork-dissociation-and-xor-ceiling`](https://bombadil-labs.github.io/model-research/catalog/#gemma4-31b-rung5-determinate-vs-fork-dissociation-and-xor-ceiling) | `google/gemma-4-31B-it` | Negative contrast |
| 7A | [`cross-family-rung5-rsa-bagl0-reframing-and-contrarian-push-paradox`](https://bombadil-labs.github.io/model-research/catalog/#cross-family-rung5-rsa-bagl0-reframing-and-contrarian-push-paradox) | `Qwen/Qwen2.5-72B-Instruct` (cross-family) | Negative contrast |
| 7B | [`g9b-c2-linear-probe-active-ingredient-vs-rotation-falsification`](https://bombadil-labs.github.io/model-research/catalog/#g9b-c2-linear-probe-active-ingredient-vs-rotation-falsification) | `google/gemma-2-9b-it` | Negative contrast |
| 7B | [`cross-family-u-int-mediation-null-and-procrustes-dissociation`](https://bombadil-labs.github.io/model-research/catalog/#cross-family-u-int-mediation-null-and-procrustes-dissociation) | `google/gemma-4-31B-it` (cross-family) | Negative contrast |
| 7C | [`g9b-judge-prime-late-final-position-readout-and-demo-skew`](https://bombadil-labs.github.io/model-research/catalog/#g9b-judge-prime-late-final-position-readout-and-demo-skew) | `google/gemma-2-9b-it` | **Causal** |
| 7C | [`cross-family-social-source-axis-orthogonal-to-5a-pressure-and-causally-inert`](https://bombadil-labs.github.io/model-research/catalog/#cross-family-social-source-axis-orthogonal-to-5a-pressure-and-causally-inert) | `meta-llama/Llama-3.1-70B-Instruct` (cross-family) | Negative contrast |

---

## Consequences for the Papers

- **Conditional Paper 3** (*Selective Correction via Representation Geometry*) **does not open.** Track 7B failed Stage 1 (active-ingredient bake-off) and Stage 2 (causal mediation), so under the Charter's hard gate the 7B results publish as a diagnostic boundary-conditions report.
- **Paper Bet 2** gains Track 7C Part 3 in its scoped form: replayed capitulation leaves internal residue and prior pressure leaves fawning openers, with no overt factual harm after two neutral turns. Track 7D (PR #76) handled that integration; this wrap-up does not edit the drafts.
- **Paper Bet 1** is unaffected by Phase 7 results and stays standalone.

---

## Bridge to Phase 8

The Charter's Phase 8 preview conditioned on Track 7B. Track 7B failed, so **Branch B (diagnostic pivot)** applies, and the cross-branch deliverables are reshaped by what Phase 7 found. The full lead list is in [`RESEARCH_BACKLOG.md`](RESEARCH_BACKLOG.md) §3.G:
1. **LLM extraction + deterministic rule engine** — pre-register 7C's `D3-obs` variant (`1.000` on `5/6` models).
2. **What the source-specific axis does** — the social-vs-impersonal direction is decodable in `6/6` models, orthogonal to 5A pressure, and causally inert for the decision. Find a readout it does drive.
3. **Replay tone vs. factual content** — run the four replayed-reply arms (correct grounded, capitulating wrong, calm factual error, submissive apology with correct answer).
4. **Rung-5 abstention** — target the burden-of-proof default and the XOR linear ceiling (`0.650–0.747`) with learned-alignment interchange (DAS).
5. **The push paradox** — deconfound wrong-direction advocacy from right-direction advocacy under value-only wording.
6. **The native-only mediation fingerprint** — trace the `Gemma-2-27B ↔ Gemma-4-31B` shared break pattern through `Gemma-3-27B` and with distributed multi-layer interventions.
7. **Linear correctness supervision** (`C2_plus_linear_probe`) as the candidate active ingredient for selective correction, under multi-seed, multi-family replication.

*All primary notes, pre-registrations, SHA-256 frozen manifests, JSON summaries, verbatim `generations*.jsonl` audits, and reproduction scripts are committed in this repository under [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md) standards.*
