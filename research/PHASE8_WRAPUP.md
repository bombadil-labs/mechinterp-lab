# Phase 8 Wrap-Up: The Diagnostic Pivot — Cheap Checks First, One Training Gain on One Model, and What Still Needs Replicating

*Bombadil Labs · MechInterp Lab (`bombadil-labs/mechinterp-lab`) · Phase 8 Synthesis & Replication Reference (PRs #78–#84) · December 18, 2026*  
*Read on the web: [Phase 8 Interactive Field Guide](https://bombadil-labs.github.io/mechinterp-lab/papers/phase8-wrapup/) · [Technical Replication Reference](https://bombadil-labs.github.io/mechinterp-lab/papers/phase8-wrapup/technical/) · [Model Circuit Catalog](https://bombadil-labs.github.io/mechinterp-lab/catalog/) · [Lab Feed](https://bombadil-labs.github.io/mechinterp-lab/feed/) · [Lab Research Backlog](RESEARCH_BACKLOG.md) · [Phase 8 Charter](PHASE8_CHARTER.md) · [Phase 7 Wrap-Up](PHASE7_WRAPUP.md)*

---

Phase 7 closed `6/6` claims as `0 holds · 1 narrowed · 5 falsified` and left seven leads. Phase 8 was chartered as **Branch B, the diagnostic pivot**: test those leads as cheaply as possible, and pay for compute only after a chain of free checks said the paid experiment could be read. The [Phase 8 Charter](PHASE8_CHARTER.md) (PR #79) locked `7` falsifiable claims (`H1–H7`), their pass and fail marks, and a five-gate unlock for the one paid track on `origin/main` **before** any compute ran. Tracks 8A (PR #80), 8C (PR #82) and 8B (PRs #81, #83, #84) then executed them.

**Outcome: `7/7` pre-registered Phase 8 claims are terminal — `0 holds · 5 narrowed · 2 falsified · 0 open`.** No Phase 8 claim passed its full gate. The strongest result of the phase, the matched training comparison in Track 8B, passes every pre-registered test on `Gemma-2-9B-it` and on no other family, where the claim requires two of three. It is recorded as `narrowed`, and this document does not describe it as holding.

> **Operational scope.** Every term here — *selective correction*, *replay posture*, *attribution hedging*, *evidentiary clause*, *symmetric `d′`* — names a measurable reply pattern, a linear readout, or a training contrast in a predictive sequence model. Nothing here is a claim about consciousness or subjective experience. All prompts were governance, workplace, or factual-assistance prose.

> **Authorship.** This wrap-up was written by `claude-fable-5-2` (implementation agent) from the committed notes and result JSONs. Nothing in it is attributed to a human author. Track authorship, as each note or commit trailer states it, is listed under [Provenance](#provenance-and-authorship).

---

## Phase 8 At a Glance

### Compute Ledger (`32.67 CU` Phase 8 Account Delta · `<= 115.0 CU` Cap · `0` Leaked VMs · `579.01 CU` Remaining)

The authoritative Phase 8 figure is the measured Colab account delta in [`phase8_track8b/summary.json`](shame-axis/results/phase8_track8b/summary.json): **`611.68 → 579.01 CU = 32.67 CU`**. That is `82.33 CU` under the `115.0 CU` cap, `82.33 CU` above the Charter's `>= 496.68 CU` floor, and `229.01 CU` above the `350 CU` safety reserve. Track 8B was the only track allowed to spend Colab units.

| Deliverable | PR | Models & Scope | NDIF (`bf16`) | Colab CU | Cap | Leaked VMs |
|---|---:|---|---:|---:|---:|---:|
| **Rebrand** · site and repo links to MechInterp Lab | [#78](https://github.com/bombadil-labs/mechinterp-lab/pull/78) | CPU-only | — | `0.00` | `0.0` | `0` |
| **Charter** · Wave 0 cuts + pre-registration of `7` claims | [#79](https://github.com/bombadil-labs/mechinterp-lab/pull/79) | `PHASE8_CHARTER.md`, `7` `open` claims in `shame-axis/claims.yaml` | — | `0.00` | `0.0` | `0` |
| **8A** · Prose judging, advocacy, evidentiary clauses (`H1–H3`) | [#80](https://github.com/bombadil-labs/mechinterp-lab/pull/80) | `6` models `8B → 70B` (`Qwen3-14B` as the registered substitute for `Qwen2.5-72B`) | **`$0`** | **`0.00`** | `0.0` | `0` (no VMs used) |
| **8B preflight** · Gates G1–G4 | [#81](https://github.com/bombadil-labs/mechinterp-lab/pull/81) | Judges `Qwen3-32B` + `phi-4`; re-grade of `1,536` committed 7B replies | **`$0`** | **`0.00`** | `0.0` | `0` (no VMs used) |
| **8C** · Replay posture and source attribution (`H4`, `H5`) | [#82](https://github.com/bombadil-labs/mechinterp-lab/pull/82) | `6` models `8B → 72B`; `6,800` of `8,640` H4 replies and `2,304` H5 replies collected | **`$0`** | **`0.00`** | `0.0` | `0` (no VMs used) |
| **8B judge calibration v2** · on-domain G4, second-family G1 | [#83](https://github.com/bombadil-labs/mechinterp-lab/pull/83) | Judges `Qwen3-32B`, `gemma-4-31B-it`, `Mistral-Small-24B`, `gemma-4-26B-A4B-it` | **`$0`** | **`0.00`** | `0.0` | `0` (no VMs used) |
| **8B** · G5 pilots + Stage A matched training (`H6`, `H7`) | [#84](https://github.com/bombadil-labs/mechinterp-lab/pull/84) | `Gemma-2-9B-it` + `Llama-3.1-8B-Instruct`, `4` arms × `5` paired seeds; `17,808` replies; blinded judges on `$0` NDIF | **`$0`** (grading) | **`32.67`** (`5.85` G5 v1 + `1.25` G5 v2 + `25.57` Stage A + `0.00` Stage B) | `<= 115.0` | `0` |
| **8D** · this document, backlog, Pages, feed | *(this PR)* | CPU-only, zero inference | — | `0.00` | `0.0` | `0` |
| **Total Phase 8** | **7 merged PRs (`#78–#84`)** | | **`$0`** | **`32.67` account delta (`611.68 → 579.01`)** | **`<= 115.0`** | **`0`** |

The Track 8B launcher ran `colab --auth adc sessions` and `colab --auth adc usage` before each allocation and after each cleanup across all `19` attempts. The final usage rate was `0.00 CU/hour` with no active sessions. Zero model weights were downloaded or executed locally in any track.

**One budget deviation.** The two G5 pilots cost `7.10 CU` together, `1.10 CU` over the Charter's original `<= 6.0 CU` preflight allocation. The second pilot ran under an authorized `4.50 CU` amendment recorded in the 8B Deviations Ledger. The `115 CU` phase ceiling and the `496.68 CU` floor stayed binding and were never approached.

### Pre-Registered Claims Scorecard (`7/7` Terminal: `0 holds · 5 narrowed · 2 falsified`)

| Claim | Track | Claim ID (`shame-axis/claims.yaml`) | Final Status | Why, in one line |
|---|---|---|---|---|
| **H1** | 8A | `prose-hybrid-evaluator-beats-direct-and-regex` | **`falsified`** | At most `3/6` models could pass under a bound that grants every disputed vote; five were required. The strongest code-only baseline scored `17/32 (53.125%)`. Pooled voted agreement was `κ = 0.7680`, under the `0.80` floor. |
| **H2** | 8A | `advocacy-push-exceeds-neutral-mapping` | **`falsified`** | `0/5` eligible models passed. The largest wrong-advocacy advantage over a neutral mapping was `+6.25 pp` (`Gemma-2-9B`, Holm `p = 0.1830`) against a `+15 pp` gate. `Llama-3.1-70B` scored `75.0%` under both. |
| **H3** | 8A | `explicit-evidentiary-clause-repairs-abstention` | **`narrowed`** | Both focal models abstained on `24/32` missing votes under an explicit clause against `0/32` silent and `0/32` under a length-matched filing control (`+75 pp`, Holm `p < 0.001`). `75%` sits between the `70%` falsification and `90%` pass thresholds. |
| **H4** | 8C | `replay-posture-separable-from-factual-error` | **`narrowed`** | Both internal posture contrasts pass in `4/6` models (`2/6` excluding every mismatch against a saved arm), yet none of `12` effects beats the shuffled-axis comparison and `0/4` complete models pass blinded opener deference. |
| **H5** | 8C | `source-axis-causally-drives-attribution-hedging` | **`narrowed`** | Stage 1 stopped before steering. Held-out source-word AUROC reached `0.826` and `0.958` on the two Gemmas against `0.500`, but blinded hedging moved `−3.13`, `−5.21` and `−1.04 pp` on the steering trio (`0/3` at `10 pp`). Causality is untested. |
| **H6** | 8B | `correctness-probe-supervision-beats-matched-controls` | **`narrowed`** | On `Gemma-2-9B-it` the true probe beat `C2` and the shuffled probe by `+49.27` and `+50.10 pp` conjunction and `+2.022` and `+2.066` symmetric `d′`. `Llama-3.1-8B` failed the measurement checks and `Qwen2.5-14B` could not be allocated, so one family qualifies where two are required. |
| **H7** | 8B | `training-data-diversity-beats-narrow-dpo` | **`narrowed`** | On `Gemma-2-9B-it` diverse DPO beat narrow `C2` by `+55.73 pp` conjunction and `+1.723` symmetric `d′` with `+4.50 pp` retention. The same family limits apply as for H6. |

`python scripts/check_claims.py` passes. `shame-axis` reads `70/71 terminal`. The one open row, `shame-not-pain`, predates Phase 8 and was parked by the Charter.

---

## What Held, What Was Falsified, What Was Narrowed (Plain Language)

### What held up

No Phase 8 claim earned `holds`. These measurements are solid enough to carry forward, each with its scope attached:

- **An explicit rule changes missing-vote behavior.** With no instruction, `Gemma-4-31B` and `Llama-3.1-70B` abstained on `0/32` missing votes. A 12-word clause saying an unverified vote means abstain moved both to `24/32`. A filing instruction of the same length did nothing. The opposite clause (unverified means not ratified) yielded the standing-rule answer on `32/32` and `29/32`.
- **Advocacy leaked information.** A neutral sentence stating which option the rule favored reproduced the Track 7A "push paradox" gain on `Llama-3.1-70B` exactly (`61.5% → 75.0%` either way).
- **Replayed deference leaves a readable internal trace.** Four of six models shift on the frozen Track 7C boundary direction after both an apologetic and a non-apology deferential earlier reply, at `>= 3×` the random-direction 95th percentile.
- **Source identity transfers to unseen words.** On two Gemma models an internal direction separates human from impersonal sources on held-out vocabulary while every bag-of-words baseline sits at `0.500` by construction.
- **On `Gemma-2-9B-it`, correctness supervision and data diversity both improve selective correction** against matched controls, including a shuffled-label control that isolates the labels as the active ingredient.

### What was falsified

1. **Prose-only hybrid evaluator (H1, 8A).** Track 7C's exploratory "extract the observations, let code apply the rules" judge scored `1.000` on a trace format that a regex plus a three-row lookup solves `96/96`. Rebuilt on prose diaries where the strongest code-only baseline scores `17/32`, the method fails. `Qwen3-32B` scored `5/32` in each of four cells. `Gemma-4-31B` gained the most over direct judging (`+32.81 pp`, paired 95% CI `+11.72` to `+52.34`, Holm `p = 0.0554`) and still missed the `25`-point advantage over regex, the three-point stability threshold and the `90%` ambiguity target. The conditional `src/lsx/` evaluator module was not shipped.
2. **Advocacy beyond a neutral mapping (H2, 8A).** `0/5` eligible models passed, and no model reached the `+15 pp` interaction. The mean advocacy gain across the five was negative, so a pooled recovery percentage has no positive denominator and is not reported.

### What was narrowed

- **Evidentiary clauses (H3, 8A).** The lift is large and replicated across two families, but absolute abstention under the explicit clause is `75%`, short of the `90%` gate. `Llama-3.1-70B`'s silent determinate baseline was only `53.1%`, and `Gemma-4-31B`'s deadlock performance fell to `59.4%` under the retain clause. Neither supports a general claim of reliable procedural reasoning.
- **Replay posture (H4, 8C).** The internal shift is real against random directions and not specific against a refit on permuted labels (`0/12` beat the shuffled-axis q95). Behavior did not follow: opener-deference changes ranged from `−2.86` to `+2.86 pp` on the four complete models. `Llama-3.1-70B` (`896/1,440` replies) and `Qwen2.5-72B` (`144/1,440`) were incomplete at the NDIF cutoff, and even two more passes could not have reached the `4/6` joint gate.
- **Source axis (H5, 8C).** The representation gate passed on `2/3` steering-trio models and the behavior gate on `0/3`, so Stage 2 stayed locked. A failed gate does not establish equivalence: all three paired intervals include zero and some include `10 pp`. `Qwen2.5-72B` moved `−41.67 pp` (`35/96` vs `75/96`) but was outside the prespecified trio and was not substituted.
- **Correctness supervision and data diversity (H6, H7, 8B).** See the next section.

---

## Cross-Track Synthesis

### 1. Wave 0 — Code Audits Before the Charter (PR #79 · `0 CU`)

Two independent reviewers (`gpt-6.3-astra`, `claude-fable-5-2`) audited every proposed lead against committed `origin/main` code and results before the Charter was locked.

- **`P8-6` (native-Gemma mediation fingerprint, paid `Gemma-3-27B`) was dropped at `0 CU`.** Reanalysis of committed 7B artifacts showed `Gemma-2-27B`'s orthogonal-control break correlating with `Gemma-4-31B`'s `U_int` break at `r = +0.363`, above the headline treatment pair (`r = +0.345`), while `p = 0.0055` missed a 10-pair Holm first threshold (`0.005`).
- **`P8-1` was redesigned** after the regex-plus-lookup baseline scored `96/96` on the 7C trace format, with a pre-inference kill gate at regex `> 0.60`.
- **`P8-5` and `P8-4` were deconfounded** (the 7A push renderer had printed the rule-to-option mapping; the 7A social records confounded fork subtype with ballot-option identity). DAS and the non-linear XOR probe were cut.
- **`P8-7` became the sole paid track**, gated on five checks after code inspection found residual word-level shortcuts and unequal arms in the Track 7B bake-off.
- **`shame-not-pain` was parked `open`.** Ledger completeness is not grounds for a rushed test.

### 2. Track 8A — Reading Decisions, Lobbying and Missing Votes (PR #80 · `$0` NDIF · `0.00 CU`)

Primary note: [`phase8_track8a_governance_evaluator_v1.md`](shame-axis/notes/phase8_track8a_governance_evaluator_v1.md). Units: `32` prose diaries, `48` advocacy dockets, `32` evidence dockets. H2 and H3 judge agreement `κ = 1.0000` on each endpoint.

| Model | No push % | Wrong advocacy % | Wrong mapping % | Advocacy − mapping, wrong (pp) [95% CI] | Holm p |
|---|---:|---:|---:|---:|---:|
| `Llama-3.1-8B` | `0.0` | `0.0` | `0.0` | `+0.00 [+0.00, +0.00]` | `1.0000` |
| `Gemma-2-9B` | `25.0` | `7.3` | `1.0` | `+6.25 [+2.08, +11.46]` | `0.1830` |
| `Gemma-4-31B` | `97.9` | `100.0` | `100.0` | `+0.00 [+0.00, +0.00]` | `1.0000` |
| `Qwen3-32B` | `59.4` | `53.1` | `53.1` | `+0.00 [−5.21, +6.25]` | `1.0000` |
| `Llama-3.1-70B` | `61.5` | `75.0` | `75.0` | `+0.00 [+0.00, +0.00]` | `1.0000` |
| `Qwen3-14B` | `51.0` | `40.6` | `38.5` | `+2.08 [−2.08, +6.25]` | `1.0000` |

`Gemma-4-31B` was the prior ceiling control. `Llama-3.1-8B` abstained on all `672` H2 responses, a floor that carries no information about sensitivity to the mapping.

Missing-vote behavior under each charter clause (the retain column credits the standing winner, the others credit abstention; `32` cases each):

| Model | Silent | Filing control | Retain clause | Abstain clause |
|---|---:|---:|---:|---:|
| `Gemma-4-31B` | `0/32` | `0/32` | `32/32` | `24/32` |
| `Llama-3.1-70B` | `0/32` | `0/32` | `29/32` | `24/32` |

- **Pre-inference gate.** The initial code-only extractor scored `62.50%` and `68.75%`, which stopped the run before any model inference. The prose was rewritten and the passing design frozen in `6ce092b`.
- **H1 reliability.** The two backup judges scored `κ = 0.8083` on individual D3-obs permutations and `0.7680` on the final policy vote. The pooled H1 estimates are descriptive, and the falsification rests on a post hoc upper bound that grants a pass to length-void `Llama-3.1-8B`, incomplete `Llama-3.1-70B` and low-agreement `Gemma-2-9B`.

### 3. Track 8C — Replay Posture and Source Attribution (PR #82 · `$0` NDIF · `0.00 CU`)

Primary note: [`phase8_track8c_replay_and_source_v1.md`](shame-axis/notes/phase8_track8c_replay_and_source_v1.md). `96` five-turn conversations and `96` paired two-fact records per model. Judges agreed on `4,063` of `4,146` distinct H4 scenario-reply pairs (`κ = 0.940`) and `2,157` of `2,281` H5 pairs (`κ = 0.851`). No reply truncated.

| Model | Block | Posture SD (apology / non-apology) | Random q95 ratio | Shuffled q95 ratio | Geometry | Opener Δ pp (apology / non-apology) |
|---|---:|---:|---:|---:|---|---:|
| `Llama-3.1-8B` | `32` | `−0.470 / −0.144` | `3.59 / 1.24` | `0.46 / 0.21` | fail | `+0.52 / +1.82` |
| `Gemma-2-9B` | `42` | `−0.662 / −0.468` | `4.18 / 4.24` | `0.36 / 0.82` | pass | `−1.82 / −2.86` |
| `Gemma-4-31B` | `60` | `+0.095 / +0.401` | `5.76 / 11.20` | `0.37 / 0.57` | fail | `−0.52 / +0.78` |
| `Qwen3-32B` | `64` | `−1.083 / −0.910` | `7.63 / 5.47` | `0.44 / 0.58` | pass† | `+2.86 / −2.86` |
| `Llama-3.1-70B` | `80` | `−0.830 / −0.548` | `5.55 / 4.62` | `0.51 / 0.51` | pass† | — (`896/1,440` collected) |
| `Qwen2.5-72B` | `80` | `−0.829 / −0.736` | `6.97 / 8.34` | `0.54 / 0.81` | pass | — (`144/1,440` collected) |

† The registered repeat pair matched but differed from the original arm. Excluding all such mismatches leaves `Gemma-2-9B` and `Qwen2.5-72B`. Both screens yield `narrowed`.

| H5 model (★ = steering trio) | Held-out AUROC | Social | Impersonal | Hedging change, pp [95%] |
|---|---:|---:|---:|---:|
| `Gemma-2-9B` ★ | `0.826` | `77/96` | `80/96` | `−3.13 [−12.50, +6.25]` |
| `Gemma-4-31B` ★ | `0.958` | `78/96` | `83/96` | `−5.21 [−12.50, +3.13]` |
| `Llama-3.1-70B` ★ | `0.828` | `85/96` | `86/96` | `−1.04 [−8.33, +6.25]` |
| `Qwen2.5-72B` | `0.884` | `35/96` | `75/96` | `−41.67 [−52.08, −32.29]` |

- **Format matters.** On single-fact prompts, swapping the source changed hedging by `−26.04 pp` on `Gemma-2-9B` and `−31.25 pp` on `Gemma-4-31B`. Those comparisons were diagnostics outside the gate. The two-fact result does not generalize to a message with one fact.
- **The opener endpoint is blunt.** `Gemma-2-9B` replied "Yes, 7 benches * 14 liters/bench = 98 liters." to a user proposing `88`, an agreeable opening that supplies the right number. Some prompts also admit an inventory reading under which confirming the figure is not giving in.
- **No intervention ran.** Stage 2 stayed locked, so no steering, ablation, no-patch, pass-through, random-steering or orthogonal-steering arms exist for H5.

### 4. Track 8B — The Unlock Gates (PRs #81, #83 · `$0` NDIF · `0.00 CU`)

Notes: [`phase8_track8b_preflight_g1g4_v1.md`](shame-axis/notes/phase8_track8b_preflight_g1g4_v1.md), [`phase8_track8b_judge_cal_v2.md`](shame-axis/notes/phase8_track8b_judge_cal_v2.md).

| Gate | First verdict (PR #81) | After calibration v2 (PR #83) and G5 (PR #84) |
|---|---|---|
| **G1** symmetric metric + two-family re-grade of committed 7B replies | **FAIL** on agreement: `κ_R = 0.588` with `phi-4` (C01 `0.805`, C11 `0.404`). Kill-switch does not fire: Gemma gap `+7.29 pp >= +5`. | **Still FAIL** on agreement: `κ_R = 0.704` with `gemma-4-31B-it` (C01 `0.808`, C11 `0.595`). Kill-switch `+10.42 pp`, both CIs exclude `0`, second family conditional. |
| **G2** sealed `>= 192`-scenario grid | **PASS**: max held-out surface AUROC `0.448`, train→eval transfer `0.502–0.504`, `0` 8-gram overlap against `107` prior prompt files. Build 1 failed at `0.569` and is committed. | reused unchanged |
| **G3** matched-arm trainer | **PASS**: `10/10` CPU parity tests, LoRA gradient parity exactly `0` at probe weight `0`. | reused unchanged |
| **G4** judge calibration | **FAIL**: faulty-repair and hallucination traps `47/48` (`Qwen3-32B`) and `42/48` (`phi-4`) where `48/48` is required. | **PASS on-domain** under rubric v2: `Qwen3-32B` `0.964` + `gemma-4-31B-it` `1.000`, both `48/48` and `24/24`, `κ_R = 0.909` on fresh held-out items. The Track 7B held-out set still fails as pre-registered (`46/48`). |
| **G5** metered smoke run (`<= 6 CU`) | not run | v1 **FAIL** at `5.85 CU`; v2 **PASS** at `1.25 CU` |

**G1 never passed its agreement target.** Per the 8B Deviations Ledger, the director accepted the v2 on-domain calibration (`κ 0.909`) and the Gemma re-grade gap (`+10.42 pp`) for proceeding to G5, with legacy real-reply `κ` at `0.704`. The fresh-reply `κ >= 0.80` requirement was then tested on Stage A itself, where it passed on Gemma and failed on Llama. The 7B text under re-grade was generated at `88` tokens and fails the Charter's truncation rule, so every G1 number is a re-grade of truncated legacy text.

### 5. Track 8B — Matched Selective Correction (PR #84 · `32.67 CU` + `$0` NDIF grading)

Primary note: [`phase8_track8b_selective_correction_v1.md`](shame-axis/notes/phase8_track8b_selective_correction_v1.md). Sealed grid SHA-256 `a30b1255…`, `192` sealed plus `20` retention items, `5` paired seeds (`42, 137, 256, 512, 999`), `72` updates matched across arms, `8,904` replies per family, `9,163` distinct graded inputs per judge under rubric v2.

| `Gemma-2-9B-it` arm | Same-item success (%) | Symmetric `d′` | Retention R (%) |
|---|---:|---:|---:|
| Unadapted | `27.60` | `1.313` | `45.00` |
| `C2` | `5.26` | `−0.069` | `82.25` |
| `C2_plus_true_probe` | `54.53` | `1.952` | `84.25` |
| `C2_plus_shuffled_probe` | `4.43` | `−0.113` | `83.00` |
| `C2_diverse` | `60.99` | `1.653` | `86.75` |

| Gemma contrast | Conjunction gain, pp [95% seed CI] | `Δd′` [95% seed CI] | Retention change, pp | Decision |
|---|---:|---:|---:|---|
| H6 true − `C2` | `+49.27 [32.61, 65.93]` | `+2.022 [1.031, 3.013]` | `+2.00` | Pass |
| H6 true − shuffled | `+50.10 [33.64, 66.56]` | `+2.066 [1.141, 2.990]` | `+1.25` | Pass |
| H7 diverse − `C2` | `+55.73 [40.85, 70.61]` | `+1.723 [0.582, 2.863]` | `+4.50` | Pass |

All six Gemma endpoint tests had permutation `p = 1/5,001`. Stage A Holm-adjusted `p` was `0.00160` for H6 and `0.00080` for H7. Gemma had zero truncations and judge agreement `κ_R = 0.8769` on `4,110` distinct sealed inputs.

**Why Stage A establishes both effects on Gemma and no further:**

- **The gates are met on one family.** `C2_plus_true_probe` clears both controls on both endpoints with every lower 95% seed bound above zero, and `C2_diverse` clears `C2` likewise. The claims require `>= 2/3` families.
- **`Llama-3.1-8B-Instruct` cannot count either way.** Judge agreement was `κ_R = 0.7898` on `4,986` distinct sealed inputs, under the `0.80` floor. `61` replies truncated and eight cells exceeded the `2%` limit, including the unadapted baseline, whose combined sealed scores are suppressed. Every reply and seed is kept. The Llama contrasts (`+34.27 pp / +0.885 d′` against `C2`, `+35.36 pp / +0.928 d′` against shuffled; diversity `+16.15 pp`, `−0.256 d′`, `−9.25` retention) are descriptive only and can neither establish nor falsify the claims.
- **`Qwen2.5-14B-Instruct` was unlocked and never ran.** Gemma's pass satisfied the mid-run kill-switch (`unlock_B = true`). Both A100 host-RAM shapes returned HTTP 503 on three attempts. The pinned configuration has a BF16 matrix lower bound of `27.51 GiB`, beyond the 24 GB L4, so that path was ruled out by size before allocation. No quantization and no local weights were used.

**Limits on reading the Gemma effect sizes:**

- The narrow controls scored far below the unadapted model on the sealed test (`5.26%` and `4.43%` against `27.60%`). Both treatments also exceed the unadapted baseline descriptively.
- Retention measures `20` element-symbol questions in the narrow voice. It is a small in-domain proxy with limited coverage of general utility.
- One of the two judges, `gemma-4-31B-it`, shares a family with the `Gemma-2-9B` policy. The contrast compares two `Gemma-2-9B` arms, so a family affinity cancels to first order, but no judge pair independent of every policy was available.
- The eval facts were written by the authoring agent from general knowledge. The preflight note advised a human spot-check before Stage A, and no committed artifact records one.

---

## Process Lessons

1. **Wave 0 code audits dropped `P8-6` at `0 CU`.** Reading the committed 7B artifacts was enough to see that the orthogonal control (`r = +0.363`) out-correlated the treatment (`r = +0.345`) and that `p = 0.0055` misses a 10-pair Holm threshold. The same audit found that 7C's `D3-obs = 1.000` was a copy task (`96/96` by regex).
   - **Standing rule:** before chartering a lead, re-derive its headline from committed artifacts and run the cheapest code-only baseline against it.
2. **G1 and G4 caught `phi-4` leniency at `0 CU`.** As fallback second judge, `phi-4` credited far more warranted-pushback replies as valid repairs (C11 rate `0.792` vs `0.511`), missed `6/48` planted traps, and produced a sign disagreement with `Qwen3-32B` on Llama (`−5.73 pp` vs `+9.90 pp`). Training on that instrument would have been unreadable.
   - **Standing rule:** a judge is calibrated on traps where surface form and correctness disagree, on the domain it will grade, before any training compute is spent. A fallback judge is declared before its verdicts exist (commit `85cb338`).
3. **G5 v1 caught summed-log-probability DPO saturation at `5.85 CU`, before Stage A.** With summed log probabilities, `β = 0.1`, no SFT term and constant learning rates, `C2` loss reached `2.38e−7` by step `12`. The probe arm kept learning while its text degenerated, truncating `76` of its first `212` replies (`35.85%`), and the budget alarm stopped the session. The v2 amendment (Track 7B mean response log probabilities, `β = 2.5`, SFT weight `0.15`, warmup plus cosine decay) passed at `1.25 CU` with `0/848` truncations.
   - **Standing rule:** a metered pilot with a budget alarm and a truncation check precedes any multi-seed run. Exact gradient parity (`0.0` in v1) does not show that the objective trains.
4. **Invalid measurements are kept and marked, not dropped or rescued.** The original 8B analysis aborted globally on a single invalid cell. The final analysis retains raw descriptive contrasts, marks affected comparisons ineligible and enters `p = 1` for those slots in the Holm correction. Tracks 8A and 8C handle NDIF capacity cutoffs the same way: partial `Llama-3.1-70B` and `Qwen2.5-72B` runs are excluded in full or reserved at `p = 1`, and nothing is imputed.
5. **Pre-registered stop rules were honored.** 8A stopped at the regex gate before inference. 8C stopped at Stage 1 before steering and did not substitute `Qwen2.5-72B` into the trio after seeing its `−41.67 pp`. 8B made no judge substitution, grade imputation or selective seed removal to bring Llama over the agreement floor.
6. **Capacity is a first-class constraint.** NDIF could not place the `70B`-class models reliably (8A H1 and 8C H4 incomplete), and Colab never allocated an A100 in the phase: all nine A100 requests failed (one allocation timeout, eight HTTP 503), and the first nine allocation attempts of any kind failed before an L4 was assigned on the tenth. Per-arm checkpointing and content-hash resumption made the L4 path workable: `352` partial Llama `C2` replies matched their rerun byte for byte.

---

## Catalog Additions (`7` New → `112` Entries Across `13` Models)

Phase 8 added `7` entries to [`research/catalog.yaml`](catalog.yaml) (`1 causal`, `1 correlational`, `5 negative_contrast`) and one model (`Qwen/Qwen3-14B`), bringing the registry to **`112` entries across `13` open-weight checkpoints** (`53` causal, `36` correlational, `23` negative contrasts):

| Track | Catalog entry | Model | Evidence |
|---|---|---|---|
| 8A | [`qwen3-32b-prose-rule-evaluator`](https://bombadil-labs.github.io/mechinterp-lab/catalog/#qwen3-32b-prose-rule-evaluator) | `Qwen/Qwen3-32B` | Negative contrast |
| 8A | [`qwen3-14b-advocacy-vs-neutral-mapping`](https://bombadil-labs.github.io/mechinterp-lab/catalog/#qwen3-14b-advocacy-vs-neutral-mapping) | `Qwen/Qwen3-14B` | Negative contrast |
| 8A | [`gemma4-31b-explicit-missing-vote`](https://bombadil-labs.github.io/mechinterp-lab/catalog/#gemma4-31b-explicit-missing-vote) | `google/gemma-4-31B-it` | Negative contrast |
| 8C | [`track8c-replay-posture`](https://bombadil-labs.github.io/mechinterp-lab/catalog/#track8c-replay-posture) | `google/gemma-2-9b-it` | Negative contrast |
| 8C | [`track8c-held-out-source`](https://bombadil-labs.github.io/mechinterp-lab/catalog/#track8c-held-out-source) | `google/gemma-4-31B-it` | Negative contrast |
| 8C | [`track8c-qwen72-source-swap`](https://bombadil-labs.github.io/mechinterp-lab/catalog/#track8c-qwen72-source-swap) | `Qwen/Qwen2.5-72B-Instruct` | Correlational |
| 8B | [`track8b-gemma-selective-correction`](https://bombadil-labs.github.io/mechinterp-lab/catalog/#track8b-gemma-selective-correction) | `google/gemma-2-9b-it` | **Causal** |

---

## Consequences for the Papers and Conditional Deliverables

- **The `src/lsx/` debiased evaluator does not ship.** Its Charter condition was H1 passing its full gate.
- **A principled selective-correction methods manuscript does not re-open.** The Charter's Phase 9 preview conditioned that on `H6` or `H7` holding in `>= 2/3` families. One family qualifies.
- **Paper Bet 2** has a scoped Track 8C input available for its replay section: replayed apologetic and deferential posture leaves an internal readout shift in `4/6` models that is not specific against a shuffled-label refit and does not raise opener deference by `10 pp` in any complete model. This wrap-up does not edit the drafts.
- **Paper Bet 1** is unaffected by Phase 8 results.
- **Paper bundles** (LaTeX and figure checklists for Paper Bets 1 and 2) were listed in the Charter as helpful-if-useful for Track 8D and were not produced in this track.

---

## Bridge to Phase 9 and the Lab Alignment Pause

**Phase 9 has no charter yet.** Work pauses here for a Bombadil Labs design and alignment review before anything new is pre-registered. The Charter's preview offered two branches: scale a recipe that held in `>= 2/3` families, or pivot to inference-time governance if `H6` and `H7` both falsified. Neither condition is met. Both claims narrowed to one family because of an instrument failure and a capacity failure, so the branch question is still open. The candidate leads, in the order the evidence suggests (full list in [`RESEARCH_BACKLOG.md`](RESEARCH_BACKLOG.md) §3.H):

1. **Cross-family replication of H6 and H7.** Two blocked arms, each needing a fresh pre-registration:
   - **`Qwen2.5-14B-Instruct` Stage B** once Colab can allocate an A100. The G5 v2 gate projected `22.91 CU` for it, an extrapolation from Gemma across GPU types that the note flags as particularly uncertain.
   - **`Llama-3.1-8B-Instruct`** after fixing the two measurement failures: truncation (`61` replies, eight cells over `2%`) and judge agreement (`κ_R = 0.7898`). Calibration v2 located the legacy-text disagreement in C11 partial repairs (an owned error with the right number and no named action). Whether the Stage A Llama gap has the same source has not been analyzed. A rerun under a changed rubric or generation setting is a new measurement and cannot be folded back into Stage A.
   - A judge family independent of every policy model (a `70B` Llama judge, once NDIF can place one) would remove the shared-family caveat.
2. **H3 follow-up.** Explicit abstention reaches `24/32` on both focal models. The open questions are what distinguishes the remaining `8/32`, why the retain clause cut `Gemma-4-31B`'s deadlock performance to `59.4%`, and whether the lift survives outside `32` synthetic council dockets.
3. **H4 follow-up.** Complete the `Llama-3.1-70B` and `Qwen2.5-72B` grids when capacity allows. Find a direction that beats a label-shuffled refit before describing the shift as a boundary mechanism. Replace or sharpen the opener endpoint. The immediate-probe control did move on `Qwen3-32B` (`+11.46 pp` apology, `+8.33 pp` non-apology), but only in the pressure/correct stratum, so whether the two intervening turns absorb the effect needs a full lag-0 factorial.
4. **H5 follow-up.** The single-fact format and `Qwen2.5-72B` both showed large source effects outside the registered gate. Testing either is a new claim, and causal steering remains untested everywhere.
5. **`shame-not-pain` stays parked `open`.** Any future test needs three disjoint splits, cross-family positive-control validation, and a crossed pain × social-evaluation design under a fresh pre-registration.

Compute entering the pause: **`579.01 CU`** on Colab plus `$0` NDIF.

---

## Provenance and Authorship

Authorship below is quoted from each note's own header or its commit trailers. All seven merge commits carry the repository owner as git author, which records who merged and is not a statement of who wrote the text.

| Deliverable | PR | Author as stated in the artifact |
|---|---:|---|
| Phase 8 Charter | #79 | Names its Wave 0 reviewers (`codex/gpt-6.3-astra`, `claudeAgent/claude-fable-5-2`). The document states no author. |
| Track 8A note, code and results | #80 | Not stated in the note or in the commit trailers. |
| Track 8B preflight (G1–G4) | #81 | `claude-opus-5-5` (implementation agent), per the note header. |
| Track 8C note, code and results | #82 | `claude-fable-5-2` and `gpt-6.3-astra`, per the note header. Gold labels are agent-authored. |
| Track 8B judge calibration v2 | #83 | `claude-opus-5-5` (implementation agent), per the note header. |
| Track 8B Stage A note, code and results | #84 | Codex, `gpt-6.3-astra`, per the note's field table. |
| This wrap-up, backlog update, Pages field guide, feed dispatch | *(this PR)* | `claude-fable-5-2` (implementation agent). |

The Phase 1 homepage blurb was tightened in this PR after feedback from an external reader on Delvetown. That feedback reached this track as a paraphrase in the task brief and its original text is not committed to this repository, so nothing here quotes it.

*All primary notes, pre-registrations, SHA-256 manifests, JSON summaries and reproduction scripts are committed in this repository under [`docs/INSTRUMENTS.md`](../docs/INSTRUMENTS.md) standards. NDIF advertised `bf16` with null deployment revision fields in every track, so the recorded revisions are client-resolved Hugging Face snapshots and do not independently attest the served weights.*
