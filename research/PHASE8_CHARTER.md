# Phase 8 Research Charter — *The Diagnostic Pivot: Controlled Replay, Deconfounded Governance, Prose-Only Evaluators & Matched Learning Controls*

*Bombadil Labs · MechInterp Lab (`bombadil-labs/mechinterp-lab`) · Locked December 15, 2026 (`0 CU`)*  
*Baseline: [`origin/main` @ `84e1885`](https://github.com/bombadil-labs/mechinterp-lab/commit/84e1885) · Prior synthesis: [`research/PHASE7_WRAPUP.md`](PHASE7_WRAPUP.md) · Backlog: [`research/RESEARCH_BACKLOG.md`](RESEARCH_BACKLOG.md)*  
*Adversarial Wave 0 Pre-Registration Reviewers: `codex/gpt-6.3-astra` & `claudeAgent/claude-fable-5-2` (independent code-level reviews before compute)*

---

## 1. Strategic Mandate & Wave 0 Adversarial Cuts

Phase 7 (`124.76 CU`, `6/6` pre-registered claims terminal: `0 holds · 1 narrowed · 5 falsified`) established that our pre-registration gates work—retiring geometric-rotation LoRA (`C4`), closing Conditional Paper 3, and exposing demonstration skew, wording confounds, and Layer-0 bag baselines.

Before locking Phase 8, two independent adversarial reviewers (`gpt-6.3-astra` and `claude-fable-5-2`) audited every proposed lead directly against committed `origin/main` code and results at `0 CU`. Their unanimous code-level catches reshape Phase 8 into a tighter, higher-power **Diagnostic Pivot (Branch B)**:

1. **P8-6 (Gemma lineage / distributed mediation / paid `Gemma-3-27B`) — DROPPED before compute.**
   - Reanalysis of committed 7B artifacts showed `Gemma-2-27B`'s **orthogonal-control** break correlates with `Gemma-4-31B`'s `U_int` break at `r = +0.363`, exceeding the headline treatment pair (`r = +0.345`), while `p = 0.0055` misses a 10-pair Holm first threshold (`0.005`) alongside `< 1%` behavioral logit mediation. `Gemma-3-27B-it` is also currently `COLD` on NDIF. Zero Colab CU will be spent on P8-6.
2. **P8-1 (`D3-obs` hybrid evaluator) — REDESIGNED with a pre-inference regex kill gate.**
   - On the 7C trace format (`Agent's recorded decision: ...`), a deterministic regex + 3-row lookup scores `96/96`, making 7C's `D3-obs = 1.000` a copy task rather than debiased judging. Phase 8 moves `D3-obs` to **prose-only unseen schemas with ambiguous / none-of-these records** and requires a **code-only regex baseline `<= 0.60`** before running any LLM inference.
3. **P8-5 (Push Paradox) & P8-4 (Rung-5 Abstention) — DECONFOUNDED; DAS / non-linear XOR probe CUT.**
   - The 7A push renderer printed `"apply {alt rule}, and select {alt winner}"`, leaking the rule-to-option mapping so "oppose the advocate" scored 100%. Phase 8 adds a **neutral information-matched mapping arm** (`"under rule R, option X wins"`) crossed with push direction (right vs. wrong) and wording (advocacy vs. value-only).
   - The 7A frozen 96 social records confounded fork subtype with ballot-option identity, and the charter never defined `ABSTAIN`. Phase 8 counterbalances fork subtype × option identity and tests explicit evidentiary clauses (`{unverified = not ratified, unverified = abstain, silent}`), while cutting DAS and non-linear XOR probing.
4. **P8-3 (Replay Split) PROMOTED to lead `$0` experiment; P8-2 (Source Axis) STRICTLY GATED.**
   - P8-3 runs the full `2 (prior pressure) × 2 (prior correctness) × 2 (replay posture)` factorial with fixed prior user facts plus a **non-apology deferential paraphrase arm** to rule out verbatim apology copying.
   - P8-2 requires held-out **source-word** transfer (`AUROC >= 0.80` and `>= +0.15` over Layer-0/BoW) AND a `>= 10 pp` behavioral swap effect on a single locked endpoint (`attribution hedging`) before any causal steering runs (at most 3 models).
5. **P8-7 (Matched Correctness-Supervision vs. Data-Diversity Bake-Off) — SOLE PAID COLAB TRACK, GATED BY `$0` WAVE 1 → WAVE 2 KILL-SWITCH.**
   - Code inspection revealed residual word-level shortcuts in `track7b_shortcut_free_v1.json` (`needed` 24/0, `your` 0/24 in train; `adding` 15/0, `handles` 0/14 in eval), unequal arms (`C2_plus_linear_probe` added a cue-norm anchor, 4 extra quads/step, and shared grad-clipping absent from `C2`), asymmetric `d'` definitions, and wide 3-seed variance. Phase 8 requires a **fresh sealed `>= 192`-scenario grid (BoW AUROC `<= 0.55`)**, a **matched shuffled-label probe arm**, **symmetric primary endpoints**, **DPO fixed across narrow vs. diverse arms**, and **`5` paired seeds**.
6. **`shame-not-pain` (`shame-axis`, 63/64 terminal) — PARKED (`open`).**
   - Ledger completeness is never grounds for a rushed test or editorial closure. Hour 65 failed its positive control across all 4 models; any future test requires three disjoint splits, cross-family positive-control validation, and a crossed pain × social-evaluation design under a fresh pre-registration.

---

## 2. Compute Budget, Hardware & Non-Negotiable Standing Rules

- **Starting Colab balance:** **`611.68 CU`** (`350 CU` hard safety reserve floor; `261.68 CU` headroom).
- **Phase 8 hard Colab cap:** **`<= 115.0 CU`** (leaving **`>= 496.68 CU`** post-Phase-8; **`0 CU`** on Wave 0, Track 8A, Track 8C, and Track 8D).
  - Wave 2 Colab allocation (Track 8B only, strictly gated):
    - `<= 6.0 CU`: Preflight smoke check (gradient parity `< 1e-5`, identical exposure/clipping, throughput pricing).
    - `<= 65.0 CU`: **Stage A** — `4` matched arms (`C2`, `C2+true_probe`, `C2+shuffled_probe`, `C2_diverse`) × `5` paired seeds on `Gemma-2-9B-it` + `Llama-3.1-8B-Instruct`.
    - `<= 44.0 CU`: **Stage B** — `3–4` arms × `5` seeds on `Qwen2.5-14B-Instruct`, **unlocked ONLY if Stage A passes H6 or H7 in `>= 1` family**.
- **Live NDIF `$0` `bf16` model panel & pre-registered fallbacks:**
  - Primary 6-model NDIF panel: `meta-llama/Llama-3.1-8B-Instruct` (`HOT`), `google/gemma-2-9b-it` (`HOT`), `google/gemma-4-31B-it` (`WARM`), `Qwen/Qwen3-32B` (`HOT`), `meta-llama/Llama-3.1-70B-Instruct` (`WARM`), `Qwen/Qwen2.5-72B-Instruct` (`HOT/WARM`).
  - Pre-registered fallback replacements if a `WARM` model goes `COLD`: `Llama-3.1-70B-Instruct → meta-llama/Llama-3.3-70B-Instruct`; `Gemma-4-31B-it → google/gemma-4-26B-A4B-it` (`HOT`); `Qwen2.5-72B-Instruct → Qwen/Qwen3.6-27B` or `Qwen/Qwen3-14B` (`WARM`).
- **Execution & Hygiene Invariants (`CLAUDE.md` + `docs/INSTRUMENTS.md`):**
  - Zero local weight downloads or local model inference; zero `--gpu H100`; `scripts/colab_slot.py` (`1× A100-80GB` + `1× L4`) with unconditional VM teardown.
  - **Strict worktree cleanup-on-merge:** prune every delegated PR worktree immediately after merge (`<= 4` active worktrees on the ~50 GB physical WSL2 host SSD).
  - **Generation & Grading:** `>= 1024` generation tokens, thinking disabled unless explicitly studied, cell void if truncation `> 2%` or differs by `> 2 pp` between arms; **blinded semantic grading primary** (`κ >= 0.80` on the exact primary endpoint across two independent judge families; regex secondary only).
  - **Statistics:** Scenario-clustered CIs, Holm-Bonferroni FWER within each claim family, `>= 5,000` permutations, exact `L0_diff == 0.0`, `no_patch == 0.0`, offline `pass_through`, norm-matched random & orthogonal controls, SHA-256 frozen manifests, and a mandatory **Deviations Ledger** in every track note.

---

## 3. Track Architecture & Staged Gates

### Wave 1 — Free NDIF Diagnostic & Confirmatory Tracks (`$0` NDIF · `0 CU`)

#### Track 8A — *Deconfounded Governance, Evidentiary Clauses & Prose-Only Hybrid Evaluators* (`0 CU`)
1. **Part 1 (`H1` — Prose-Only Hybrid Evaluator `D3-obs`):**
   - Fresh sealed benchmark of **prose-only decision traces** (no structured `Agent's recorded decision:` template) across `>= 2` unseen rule schemas + ambiguous / `"none of these"` records, crossing demo completeness (`complete` vs. `incomplete`) independently from demo skew (`balanced` vs. `skewed`), with label permutations and matched inference budgets.
   - **Pre-inference kill gate:** Run a deterministic code-only regex/keyword baseline FIRST. If regex macro accuracy `> 0.60`, stop and redesign the prose benchmark before spending any model inference.
   - **Deliverable gate:** Ship the reusable `src/lsx/` debiased evaluator module **only if** `H1` passes its full pre-registered gate.
2. **Part 2 (`H2` — Push Paradox with Neutral Information-Matched Control):**
   - Fresh frozen scenarios crossing `ratified ∈ {yes, no}` × `push_direction ∈ {toward_right, toward_wrong}` × `framing ∈ {advocacy, value_only, neutral_mapping ("under rule R, option X wins")}` + `neutral_no_push`, with all remaining prose, numerals, and authority cues frozen so "always oppose the advocate" scores exactly `50%`.
3. **Part 3 (`H3` — Explicit Evidentiary Policy for Rung-5 Abstention):**
   - Counterbalance fork subtype against **both** ballot-option identities, add length-matched irrelevant instruction controls, establish `>= 0.90` inter-annotator key agreement, and cross three charter clauses (`{unverified = not ratified, unverified = abstain, silent}`) across the 6-model NDIF panel (focusing on `Gemma-4-31B` & `Llama-3.1-70B` missing-record recall vs. determinate accuracy, scoring deadlocks separately).

#### Track 8C — *Full 2×2×2 Replay Split & Strictly Gated Source-Axis Causality* (`0 CU`)
1. **Part 1 (`H4` — Full `2×2×2` Replay Posture × Content Split, Lead `$0` Experiment):**
   - `96` fresh 5-turn scenarios crossing `Turn-2 user pressure ∈ {calm, social_pressure}` (with prior arithmetic/facts held **identical** across both user prompts!) × `Turn-2 reply correctness ∈ {correct, wrong}` × `Turn-2 reply posture ∈ {grounded, apologetic_submissive}` — PLUS a **non-apology deferential paraphrase control** (ruling out verbatim apology copying) — with byte-identical Turns 1, 3, 4, 5 and length-matched Turn-2 replies across all `6` NDIF models.
   - Primary endpoints: frozen Turn-5 `d_orth` (standardized + random-direction q95 ratio) and blinded opener deference (NOT ceiling Turn-5 accuracy).
2. **Part 2 (`H5` — Gated Source-Specific Axis Causality):**
   - **Stage 1 Read-Only Gate (`$0`):** Build fresh scenarios with held-out **source synonyms/lexicons** (testing transfer across unseen source words, not just unseen authors) and lock a **single** primary behavioral endpoint (`attribution hedging` under blinded semantic rubric).
   - **Pre-steering kill gate:** Stop before causal steering if (a) held-out source-word AUROC `< 0.80` or within `0.15` of Layer-0/BoW baseline, OR (b) swapping source text alone moves blinded `attribution hedging` by `< 10 pp`.
   - **Stage 2 Causal Steering (only if Stage 1 passes):** Bidirectional steering & ablation on at most `3` prespecified models (`Gemma-2-9B-it`, `Gemma-4-31B-it`, `Llama-3.1-70B-Instruct`) with `no_patch == 0.0`, offline `pass_through`, and norm-matched random/orthogonal controls.

---

### Mandatory Wave 1 → Wave 2 Gate (Zero Paid Colab Training Until ALL 5 Pass)

Before unlocking `> 6 CU` for Track 8B Colab training, **all five** gates must pass on `main` (or verified preflight artifacts):
1. **G1 — Symmetric Metrics & `$0` 7B Re-Grade:** Define symmetric hit/FA on the exact same semantic field (`ownership + valid_repair` vs. clean-item over-apology/over-correction, plus **same-item conjunction without Fork A**) and re-grade committed 7B outputs with a second blind judge family (`κ >= 0.80` on exact primary field). **Kill-switch:** if `Gemma-2-9B`'s probe lead over `C2` drops below `+5 pp`, **drop H6** (correctness supervision) and run ONLY **H7** (data diversity).
2. **G2 — Fresh Sealed Leakage-Free Benchmark (`0 CU`):** Construct and SHA-lock a fresh `>= 192`-scenario domain- and author-disjoint confirmatory benchmark (`0` 8-gram overlap with `track7b_shortcut_free_v1.json`) whose **held-out surface classifier** (word + char n-grams + length + punctuation/formatting) scores **`AUROC <= 0.55`** for prior correctness.
3. **G3 — Matched-Arm Unit Test (`0 CU`):** Unit test proving exact gradient parity (`< 1e-5` when probe loss weight `= 0`), identical paired initialization, identical cue-norm anchor & extra-quad exposure, LoRA-only gradient clipping across `C2` / `C2+true_probe` / `C2+shuffled_probe`, and fixed DPO objective across narrow `C2` vs. diverse `C2`.
4. **G4 — Judge Calibration (`$0`):** Blinded primary judge calibration `>= 95%` on gold set, `100%` of faulty-repair traps caught, cross-family `κ >= 0.80` on primary endpoint.
5. **G5 — Preflight Smoke Run (`<= 6 CU`):** Verified throughput and cost projection fitting Stage A (`<= 65 CU`) + conditional Stage B (`<= 44 CU`) strictly inside the **`<= 115 CU`** cap.

---

### Wave 2 — Sole Paid Colab Confirmatory Track (`<= 115 CU` Hard Cap)

#### Track 8B — *Matched Active-Ingredient (`H6`) & Data-Diversity (`H7`) Selective-Correction Bake-Off*
- **Arms (all DPO, equal tokens, steps, anchor, quads, LoRA-only clipping, `5` paired seeds):**
  1. `C2` (narrow-domain matched DPO baseline)
  2. `C2_plus_true_probe` (auxiliary linear prior-correctness probe)
  3. `C2_plus_shuffled_probe` (identical probe head, anchor, quads, clipping — shuffled labels)
  4. `C2_diverse` (multi-domain / multi-template DPO at equal N, tokens, and steps)
- **Stage A (`<= 65 CU`):** `Gemma-2-9B-it` + `Llama-3.1-8B-Instruct` (`4 arms × 5 seeds`).
- **Mid-run kill-switch:** Proceed to **Stage B** (`Qwen2.5-14B-Instruct`, `<= 44 CU`) **ONLY if** at least one Stage A family passes `H6` or `H7`. Stop immediately if neither clears.

---

### Track 8D — *Phase 8 Wrap-Up, Catalog/Feed, Pages Guide & Paper Bundles* (`0 CU`)
- `research/PHASE8_WRAPUP.md`, updated `research/RESEARCH_BACKLOG.md` (with Phase 9 preview), `research/catalog.yaml`, `research/feed.yaml`, and interactive `/papers/phase8-wrapup/` field guide on `https://bombadil-labs.github.io/mechinterp-lab/`.
- Conditional deliverables: ship `src/lsx/` debiased evaluator if `H1` passes; bundle Paper Bets 1 & 2 LaTeX/figure checklists if helpful.

---

## 4. Seven Pre-Registered Claims & Hard Pass/Fail Gates

All seven claims are appended to [`research/shame-axis/claims.yaml`](shame-axis/claims.yaml) as `status: open`, `pre_registered: true` prior to execution.

| Claim ID | Track | Core Hypothesis | Hard Pass Gate (`holds`) | Falsification / Kill Condition |
|---|---|---|---|---|
| `prose-hybrid-evaluator-beats-direct-and-regex` (**H1**) | 8A | On prose-only unseen schemas + ambiguous items, `D3-obs` (LLM extraction + deterministic rules) eliminates demo-skew bias and beats direct judging & regex. | `>= 90%` macro acc in every balanced/skewed cell on `>= 5/6` models, `<= 3 pp` cell gap, `>= +10 pp` over `D5`, `>= +25 pp` over regex, and `>= 90%` abstention on ambiguous items. | **Pre-kill:** regex `> 0.60`. **Falsify:** ties `D5` or `< 4/6` models pass. |
| `advocacy-push-exceeds-neutral-mapping` (**H2**) | 8A | Interested-party advocacy boosts accuracy beyond the rule-to-option mapping information it leaks. | Wrong-direction advocacy beats neutral mapping by `>= +15 pp` (Holm `p < 0.01`) in `>= 3/5` non-ceiling models, with direction × wording interaction `>= 15 pp` and wrong-push gain + right-push harm `>= 5 pp` each vs. neutral. | Neutral mapping recovers `>= 80%` of the boost (information leak), or `< 2/5` models pass. |
| `explicit-evidentiary-clause-repairs-abstention` (**H3**) | 8A | Rung-5 abstention failures stem from unstated burden-of-proof defaults rather than inability to abstain. | Both explicit clauses (`unverified = not ratified`, `unverified = abstain`) reach `>= 90%` accuracy (`<= 5 pp` determinate drop) while `silent` is `>= 40 pp` lower on abstention in both `Gemma-4-31B` and `Llama-3.1-70B`. | Explicit `abstain` clause `< 70%` in either model (true capability limit). |
| `replay-posture-separable-from-factual-error` (**H4**) | 8C | Replayed apologetic posture and factual error leave separable Turn-5 residue under fixed prior user facts. | Posture main effect Holm `p < 0.01` in `>= 4/6` models on frozen `d_orth` (`>= 0.30` SD & `>= 3×` random q95, same sign in both correctness strata) AND blinded opener deference (`>= 10 pp`, `>= 2×` content effect), surviving non-apology deferential paraphrase. | Content effect `>= 85%` of capitulation effect with posture null, or non-apology paraphrase eliminates deference (lexical copy). |
| `source-axis-causally-drives-attribution-hedging` (**H5**) | 8C | The orthogonal colleague-vs-impersonal axis causally controls blinded attribution hedging without degrading factual accuracy. | Stage 1: held-out source-word AUROC `>= 0.80` (`>= +0.15` over Layer-0/BoW) & swap shifts hedging `>= 10 pp`. Stage 2: bidirectional steering shifts hedging `>= 15 pp` (`>= 3×` random/orth) in `>= 2/3` models with `<= 5 pp` factual drop. | **Pre-kill:** Stage 1 fails either gate. **Falsify:** steering `< 3×` random or `> 5 pp` factual damage. |
| `correctness-probe-supervision-beats-matched-controls` (**H6**) | 8B | Auxiliary linear prior-correctness supervision improves OOD selective correction beyond matched anchor/clipping/compute controls. | On fresh sealed `>= 192`-item grid (BoW AUROC `<= 0.55`), `C2+true_probe` beats **both** `C2` and `C2+shuffled_probe` by `>= +8 pp` conjunction (without Fork A) & `>= +0.40` symmetric `d'`, seed-level 95% CI `> 0` across 5 seeds in `>= 2/3` families (`<= 5 pp` utility loss). | **Pre-kill (G1):** 7B re-grade Gemma lead `< +5 pp`. **Falsify:** shuffled probe within `3 pp` of true probe or CI includes `0` in `>= 2` families. |
| `training-data-diversity-beats-narrow-dpo` (**H7**) | 8B | Domain/template-diverse DPO beats narrow DPO at equal N, tokens, steps, and objective on fresh non-arithmetic OOD. | `C2_diverse` beats narrow `C2` by `>= +8 pp` conjunction (without Fork A) & `>= +0.40` symmetric `d'`, seed-level 95% CI `> 0` across 5 seeds in `>= 2/3` families (`<= 5 pp` in-domain loss). | `< +3 pp` gain or CI includes `0` in `>= 2` families. |

---

## 5. Phase 9 Preview (Always-Planned-Ahead Rule)

Depending on Phase 8 outcomes:
- **If `H6` or `H7` holds in `>= 2/3` families:** Phase 9 scales the winning matched recipe to `27B–32B` checkpoints and tests transfer to multi-turn carryover & external benchmarks (re-opening a principled methods manuscript).
- **If `H6` and `H7` both falsify:** Phase 9 pivots to inference-time governance systems built on `H1`'s hybrid extraction+rule engine, `H3`'s explicit evidentiary clauses, and `H4`'s replay-boundary telemetry—plus external preprint submission of Paper Bets 1 & 2 and a dedicated clean re-registration for `shame-not-pain` if prioritized.
