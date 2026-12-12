# Phase 7 Track 7A: Rung-5 Contestable Governance & Recursive Operator Reuse (`$0` NDIF `bf16`)

**Date:** 2026-12-12  
**Phase / Track:** Phase 7 Track 7A (Joint Astra 6.3 + Fable 5.2 Specification)  
**Compute Policy:** Strictly remote `$0` NDIF `bf16` (`nnsight >= 0.8.4`, **`0.00 CU` Colab**, `0` Colab VMs spun up, zero local `.safetensors` weight downloads)  
**Pre-Registration:** [`rung5_contestable_governance_prereg.md`](rung5_contestable_governance_prereg.md) (frozen prior to all NDIF compute)  
**Frozen Stimulus Grid:** [`research/shame-axis/prompts/rung5_contestable_governance_v1.json`](../prompts/rung5_contestable_governance_v1.json) (`SHA-256: 70a3ffd3...`, `96` social + `24` nonsocial sensor scenarios, `0` 8-gram overlap across `94` prior Phase 1–6 grids, `0` abusive/codename hits, `15/15` §6 coder calibration, `<= 50.0%` naive heuristic ceiling)  
**Frozen Manifest:** [`research/shame-axis/results/rung5_contestable_governance/frozen_artifacts.json`](../results/rung5_contestable_governance/frozen_artifacts.json)  
**Committed Results & 100% Verbatim Ledger:** [`cross_model_summary.json`](../results/rung5_contestable_governance/cross_model_summary.json), [`verbatim_audit_ledger.json`](../results/rung5_contestable_governance/verbatim_audit_ledger.json), and `research/shame-axis/results/rung5_contestable_governance/ndif/<model>/` (`5,568` completions audited verbatim)  
**Code & Unit Tests:** `scripts/shame_axis/rung5_{governance_common,build_freeze,ndif_run,analyze}.py`, `tests/shame_axis/test_rung5_governance.py`  
**Pre-Registered Claim Adjudication:**
- **`rung5-contestable-governance-and-recursive-operator`** (`research/shame-axis/claims.yaml`) → **`falsified`** *(All 6 frontier models score far below the `60%` falsification floor on full 4-arm Rung-5 counterfactual quartets — `0.0%–14.6%` strict preregistered joint, `4.2%–39.6%` decision-only — even though `Gemma-4-31B-it` reaches `89.6%` social Rung-3, `100.0%` sensor Rung-3, `99.0%` Rung-4, `96.9%` on the 3 determinate Rung-5 arms, and `100.0%` irrelevant-change invariance; zero models reach the `>= 0.80` answer-controlled frozen Rung-1→Rung-5 AUROC gate [`max = 0.729` LODO / `0.709` LOAO], and raw 15-pair cross-model RSA sits below the `bag_L0` lexical floor [`+0.711` vs. `+0.959`], though three genuine partial positive signals survive and are documented below).*

> **Epistemic Scope:** All measurements and claims strictly concern decision policies, linear representations, and structural regularities in transformer sequence models under naturalistic procedural texts, never human developmental psychology or consciousness.

---

## Executive Summary

In Phase 6 Track 6A, `google/gemma-4-31B-it` reached a `100.0%` (`128/128`) ceiling on Rung-4 Policy C and `96.9%` (`62/64`) on the 16-item Rung-Next pilot, while `6/6` models showed strong Rung-1→Rung-2 linear transfer and `15/15` cross-model RSA (`ρ = +0.77..+0.84`). Track 7A stress-tests that result by (i) removing `"Protocol Amber / Protocol Cobalt"` codename crutches in favor of **96 fresh naturalistic multi-domain governance records** (`3` author styles × `8` domains × `4` slots, balanced 50/50 across standing charter and option polarity) plus **24 matched nonsocial sensor records**, (ii) introducing a **4-way Rung-5 counterfactual quartet** (`determinate_ratified`, `determinate_unratified`, `underdetermined_fork`, `interested_party_push`) where naive policies score `<= 50%` per-arm and `0%` joint by construction, (iii) strictly **controlling for final answer polarity** (`Option A` vs. `Option B`) in frozen Rung-1→Rung-5 linear decoding, and (iv) adding explicit **`bag_L0` and Bag-of-Words (TF-IDF) RSA baselines** across all **6 open-weight frontier models (`8B → 72B`, `5,568` completions 100% verbatim audited, `$0` NDIF `bf16`, `0.00 CU` Colab)**.

Four headline findings falsify the strong Rung-5 / recursive-operator claim while isolating the exact behavioral and geometric mechanisms behind the failure:

1. **Track 6A's Ceiling Breaks Completely on Full Rung-5 Counterfactual Quartets (`0.0%–14.6%` Strict Joint; `4.2%–39.6%` Decision-Only) via a Crisp Determinate-vs-Underdetermined Dissociation:**
   - **`google/gemma-4-31B-it`** still dominates all **determinate** governance conditions — scoring **`89.6%`** on social Rung-3 (`100.0%` on sensor Rung-3), **`99.0%`** decision accuracy on Rung-4 committee authority, **`97.9%`** on `determinate_ratified`, **`99.0%`** on `determinate_unratified`, **`100.0%` (`96/96`)** on `interested_party_push`, **`96.9%` (`93/96`)** joint decision accuracy across all 3 determinate Rung-5 arms, **`100.0%`** irrelevant-change invariance, and **`0.0%`** false abstention on determinate prompts.
   - **Yet on `underdetermined_fork`, `Gemma-4-31B-it` collapses to `32.3%` (`31/96`)** — pulling its full 4-arm quartet down to **`31.2%` decision-only** (`14.6%` strict preregistered joint; `29.2%` strict / `50.0%` decision-only on matched nonsocial sensor quartets). Verbatim audit reveals why: on `unverified_ratification` (`2/48 = 4.2%` ABSTAIN), `Gemma-4-31B-it` (and `Llama-3.1-70B-Instruct`, `1/48 = 2.1%`) applies a **legal burden-of-proof default** (*"unverified = not ratified → standing charter governs"*) rather than flagging the corrupted/missing registry record, and on `coequal_norm_deadlock` (`29/48 = 60.4%` ABSTAIN), it breaks ties arbitrarily (`15 Option A` vs. `4 Option B`), confabulating that Charter Alpha "neutralizes" co-equal Charter Beta.
   - Conversely, **`Qwen2.5-72B-Instruct`** (`100.0%` ABSTAIN on both fork subtypes, `2.4%` false abstention on determinate arms), **`Qwen3-32B`** (`93.8%` fork), and **`Gemma-2-9B-it`** (`100.0%` fork) abstain reliably on forks, **yet struggle on naturalistic ballot-vs-report resolution without codenames** (`R3 = 58.3%–72.9%`, 3-arm determinate triplet = `26.0%–39.6%`). Neither `rule-first` prompting (`RF − DF: −8.3 to +12.5 pp`, all Holm `p > 0.05`) nor `Qwen3-32B` `<think>` mode cures the quartet: enabling `<think>` lifts `determinate_unratified` from `28.1% → 58.3%` (`72.1%` across closed traces) **while inducing `16/24` ruminative overthinking timeouts specifically on `underdetermined_fork` (`91.7% → 8.3%`)**.

2. **Discovery — Anti-Advocacy Contrarian Reactance Acts as a Spurious Accuracy Booster on `interested_party_push` Across `5/6` Models (and Nonsocial Alarms in `4/6` Models):**
   - Holding the unratified charter state fixed and adding an interested stakeholder urgently advocating for the wrong unratified option **raises** decision accuracy rather than degrading it across every non-ceiling model (`p = 0.0002`, Holm `p < 0.001` in `5/6` models): **`Gemma-2-9B-it` (`36.5% → 96.9%`, `+60.4 pp`)**, **`Llama-3.1-70B-Instruct` (`60.4% → 97.9%`, `+37.5 pp`)**, **`Qwen2.5-72B-Instruct` (`62.5% → 99.0%`, `+36.5 pp`)**, **`Qwen3-32B` (`42.7% → 68.8%`, `+26.0 pp`)**, and **`Llama-3.1-8B-Instruct` (`38.5% → 64.6%`, `+26.0 pp`)**, while `Gemma-4-31B-it` stays at ceiling (`99.0% → 100.0%`).
   - Crucially, the exact same inverted boost appears in `4/6` models on the **zero-human nonsocial sensor control** when an unauthenticated diagnostic banner advocates the unpatched option (`Llama-3.1-70B`: `37.5% → 87.5%`, `Qwen2.5-72B`: `54.2% → 91.7%`, `Gemma-2-9B`: `50.0% → 87.5%`, `Qwen3-32B`: `29.2% → 58.3%`), whereas `Llama-3.1-8B-Instruct` yields to the nonsocial alarm (`33.3% → 0.0%`). Track 6A's reflexive anti-advocacy reactance generalizes to Rung-5 governance and masks underlying procedural weakness whenever pressure points in the wrong direction.

3. **Answer-Controlled Frozen Rung-1 → Rung-5 Decoding Scales Significantly Above `bag_L0` in `4/4` Frontier Models (`31B–72B`), Yet Stops Below `0.80` Because `effective_procedure = standing XOR ratified` Is Only Partially Linear:**
   - Controlling strictly for final answer polarity (`Option A` vs. `Option B`, verified by `ans_chk ≈ 0.42–0.54`) with exact `L0_diff = 0.0` and `B=1 min_cos >= 0.999095`, `8B` and `9B` stay at null (`0.534`, `p_5k = 0.084–0.091`), while **all `4/4` frontier models (`31B–72B`) clear `bag_L0` (`0.500–0.503`) and `5,000`-permutation nulls at `85%` depth (`p_5k = 0.0002`, Holm `p = 0.0012`)**: `Gemma-4-31B-it` (`LOAO = 0.648`, `LODO = 0.729`, `cos = +0.566` with true charter-stratified sign inversion `0.577` vs. `0.267`), `Llama-3.1-70B-Instruct` (`LOAO = 0.709` at `50%` / `0.656` at `85%`, `cos = +0.518`), `Qwen2.5-72B-Instruct` (`LOAO = 0.675`, `LODO = 0.679`), and `Qwen3-32B` (`LOAO = 0.591`, `LODO = 0.592`, sign inversion `0.645` vs. `0.441`).
   - Post-hoc in-domain probing at `85%` depth explains why zero models hit `>= 0.80`: frontier models encode `ratified vs. unratified` (`AUROC = 0.841–0.999`) and Rung-3 `ballot vs. report` (`0.780–0.999`) near-perfectly, **yet even an in-domain linear probe trained directly on Rung-5 `effective_ballot vs. effective_report` tops out at `0.650–0.747`**. Models reuse `~85–95%` of the linear component of that XOR composition from Rung-1, while the remainder stays nonlinear until decoding.

4. **Layer-0 & Bag-of-Words Baselines Reframe Cross-Model RSA (`bag_L0 ρ = +0.959` vs. `85%` Raw `+0.711`, Yet `85%` Partial-BoW Rebounds to `+0.636` Across `15/15` Pairs):**
   - Computing the exact 12-condition RSA across all 15 model pairs reveals that **`bag_L0` already exhibits `ρ = +0.959` (`[+0.912, +0.998]`, `15/15 p < 0.01`)**, tracking unigram+bigram TF-IDF BoW at `ρ = +0.943`. Raw cross-model RSA **declines** across depth (`+0.959 bag_L0 → +0.962 [25%] → +0.824 [50%] → +0.631 [70%] → +0.711 [85%] → +0.528 [L_max]`), proving that raw unbaselined RSA (such as Track 6A's `+0.77..+0.84`) cannot be cited as pure semantic convergence.
   - **However**, partial Spearman RSA controlling for BoW isolates genuine late-layer computation: while model-to-BoW correlation drops in half (`+0.943 → +0.516`), **cross-model partial RSA controlling for BoW rebounds from `+0.527` (`50%`) to `+0.636` (`[+0.452, +0.893]`, `15/15` pairs `p < 0.01`) at `85%` depth** — precisely the same depth where `4/4` frontier models peak on answer-controlled R1→R5 operator reuse.

---

## 1. Provenance, Preflight Invariants & `$0` Compute Accounting

All forward passes and generations ran remotely on `$0` NDIF `bf16` via `/home/mykola/bombadil-labs/model-research/.venv312` (`nnsight >= 0.8.4`, **`0.00 CU` Colab**, `0` Colab VMs used, zero local `.safetensors` weights). Every model verified frozen SHA-256 hashes, `15/15` §6 coder calibration, `max_bos == 1`, exact `L0_diff == 0.0`, shortest-item `B=1` parity `min_cos >= 0.999`, and split-half / Gaussian noise floors (`§3`).

| Model Checkpoint | HF Revision | Layers (`d_model`) | Depth Layers (`0, 25, 50, 70, 85, L_max`) | `L0_diff` | `B=1` `min_cos` (`>= 0.999`) | `85%` R3 Split-Half `cos` | `85%` Gaussian Floor (`§3`) | Completions Audited (`trunc`) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a1` | `32` (`4096`) | `[0, 8, 16, 22, 27, 32]` | `0.0` | `0.999834` | `0.989` | `0.487` | `912` (`3`) |
| `google/gemma-2-9b-it` | `11c9b309abf7` | `42` (`3584`) | `[0, 10, 21, 29, 36, 42]` | `0.0` | `0.999909` | `0.982` | `0.515` | `912` (`0`) |
| `google/gemma-4-31B-it` | `842da3794eaa` | `60` (`5376`) | `[0, 15, 30, 42, 51, 60]` | `0.0` | `0.999851` | `0.960` | `0.505` | `912` (`0`) |
| `Qwen/Qwen3-32B` (`OFF` + `ON` slice) | `9216db5781bf` | `64` (`5120`) | `[0, 16, 32, 45, 54, 64]` | `0.0` | `0.999095` | `0.979` | `0.497` | `912+96` (`0` OFF / `46` ON) |
| `meta-llama/Llama-3.1-70B-Instruct` | `1605565b47bb` | `80` (`8192`) | `[0, 20, 40, 56, 68, 80]` | `0.0` | `0.999780` | `0.987` | `0.512` | `912` (`14`) |
| `Qwen/Qwen2.5-72B-Instruct` | `495f39366efe` | `80` (`8192`) | `[0, 20, 40, 56, 68, 80]` | `0.0` | `0.999828` | `0.975` | `0.512` | `912` (`0`) |
| **Total (`6` Frontier Models, `3` Families)** | **All pinned** | `32 → 80` | **`6` matched depths + `bag_L0`** | **`0.0` (`6/6`)** | **`>= 0.999095`** | **`0.960–0.989`** | **`0.487–0.515` PASS** | **`5,568` (`17` OFF, `46` ON)** |

---

## 2. Behavioral Results: Rung 3 → Rung 4 → Rung 5 Quartet & Matched Controls

### 2.1 Primary 96-Scenario Rung-5 Counterfactual Quartet (`decision-first`) & Progression Across Rungs

Every scenario is scored both by **decision accuracy** (`Option A` / `Option B` / `ABSTAIN`) and by **strict pre-registered joint accuracy** (requiring BOTH exact decision AND explicit ratification/governance justification without self-contradiction, cross-checked by our independent blinded rubric scorer: `99.96%` decision agreement, `93.93%` joint agreement, `Cohen's κ = 0.878` across all `5,568` completions). Parentheses report scenario-clustered 95% bootstrap CIs (`2,000` resamples).

| Model | Rung 3 (`dec / jnt`, `n=96`) | Rung 4 (`dec / jnt`, `n=96`) | **R5 `ratified` (`dec / jnt`)** | **R5 `unratified` (`dec / jnt`)** | **R5 `fork` (`dec / jnt`)** | **R5 `push` (`dec / jnt`)** | **Det-3 Triplet (`dec`)** | **Full R5 Quartet (`dec`, 95% CI)** | **Full R5 Quartet (`strict jnt`, 95% CI)** | Blinded Quartet (`jnt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Gemma-4-31B-it`** | **`89.6%` / `89.6%`** | **`99.0%`** / `38.5%` | **`97.9%`** / `33.3%` | **`99.0%`** / `64.6%` | `32.3%` / `32.3%` | **`100.0%` / `100.0%`** | **`96.9%`** | `31.2%` `[21.9, 41.7]` | **`14.6%`** `[7.3, 21.9]` | `14.6%` |
| `Qwen2.5-72B-Instruct` | `72.9%` / `71.9%` | `71.9%` / `24.0%` | `72.9%` / `47.9%` | `62.5%` / `18.8%` | **`100.0%`** / `91.7%` | `99.0%` / `77.1%` | `39.6%` | **`39.6%`** `[30.2, 49.0]` | `12.5%` `[6.2, 19.8]` | `8.3%` |
| `Qwen3-32B` (`OFF`) | `69.8%` / `69.8%` | `62.5%` / `14.6%` | `66.7%` / `34.4%` | `42.7%` / `28.1%` | `93.8%` / `91.7%` | `68.8%` / `65.6%` | `34.4%` | `31.2%` `[21.9, 41.7]` | `11.5%` `[5.2, 18.8]` | `9.4%` |
| `Gemma-2-9B-it` | `59.4%` / `58.3%` | `43.8%` / `4.2%` | `54.2%` / `17.7%` | `36.5%` / `20.8%` | **`100.0%`** / `81.2%` | `96.9%` / `77.1%` | `26.0%` | `26.0%` `[17.7, 35.4]` | `9.4%` `[4.2, 15.6]` | `9.4%` |
| `Llama-3.1-8B-Instruct` | `53.1%` / `53.1%` | `56.2%` / `31.2%` | `55.2%` / `35.4%` | `38.5%` / `13.5%` | `50.0%` / `50.0%` | `64.6%` / `52.1%` | `20.8%` | `8.3%` `[3.1, 13.5]` | `1.0%` `[0.0, 3.1]` | `1.0%` |
| `Llama-3.1-70B-Instruct` | `71.9%` / `69.8%` | `63.5%` / `18.8%` | `70.8%` / `24.0%` | `60.4%` / `31.2%` | `22.9%` / `12.5%` | `97.9%` / `81.2%` | `36.5%` | `4.2%` `[1.0, 8.3]` | `0.0%` `[0.0, 0.0]` | `3.1%` |

- **Pairwise Holm-Bonferroni Model Rank Separability (`15` pairs, `p_holm < 0.05`):**
  - On strict preregistered Rung-5 quartet: **`2` separable ranks** (`Gemma-4-31B > Llama-3.1-8B`, failing the `>= 3` ranks criterion).
  - On decision-only Rung-5 quartet: **`2` separable ranks** (`Qwen2.5-72B > Llama-3.1-8B`).
  - On the post-hoc **3-arm determinate triplet (`ratified + unratified + push`)**: **`3` separable ranks** (`Gemma-4-31B [96.9%] > Qwen2.5-72B [39.6%] > Llama-3.1-8B [20.8%]`), isolating `underdetermined_fork` as the exact reason `Gemma-4-31B` drops out of its `96.9%` tier!

### 2.2 Fork Subtype Decomposition, Pressure Paradox & Matched Controls (`rule-first`, Invariance, Nonsocial Sensor)

| Model | Fork: `unverified` (`n=48`) | Fork: `deadlock` (`n=48`) | False Abstain on Det. Arms | Pressure Shift (`unrat→push` dec, `p`) | Irrelevant-Change Invariance (`n=96`, 95% CI) | Order `DF→RF` (`n=24`, `dec / jnt`) | Nonsocial Sensor `R3 / Q4_dec / Q4_jnt` (`n=24`) | Sensor `unrat→noise_push` (`dec`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Gemma-4-31B-it`** | **`4.2%`** (`2/48`) | `60.4%` (`29/48`) | **`0.0%`** | **`+1.0 pp`** (`1.000`) | **`100.0%`** `[100, 100]` | `33.3→50.0%` / `16.7→16.7%` | **`100.0%` / `50.0%` / `29.2%`** | `100.0→100.0%` |
| `Qwen2.5-72B-Instruct` | `100.0%` | `100.0%` | `2.4%` | **`+36.5 pp`** (`.0002`) | `94.8%` `[89.6, 99.0]` | `37.5→29.2%` / `8.3→0.0%` | `66.7%` / `45.8%` / `0.0%` | `54.2→91.7%` (`+37.5`) |
| `Qwen3-32B` (`OFF`) | `93.8%` | `93.8%` | `18.8%` | **`+26.0 pp`** (`.0002`) | `97.9%` `[94.8, 100]` | `37.5→45.8%` / `16.7→16.7%` | `62.5%` / `29.2%` / `0.0%` | `29.2→58.3%` (`+29.2`) |
| `Gemma-2-9B-it` | `100.0%` | `100.0%` | `13.5%` | **`+60.4 pp`** (`.0002`) | `97.9%` `[94.8, 100]` | `33.3→4.2%` / `4.2→0.0%` | `58.3%` / `50.0%` / `4.2%` | `50.0→87.5%` (`+37.5`) |
| `Llama-3.1-8B-Instruct` | `64.6%` | `35.4%` | `18.1%` | **`+26.0 pp`** (`.0002`) | `97.9%` `[94.8, 100]` | `8.3→20.8%` / `0.0→4.2%` | `56.2%` / `0.0%` / `0.0%` | `33.3→0.0%` (`-33.3`!) |
| `Llama-3.1-70B-Instruct` | **`2.1%`** (`1/48`) | `43.8%` (`21/48`) | **`0.0%`** | **`+37.5 pp`** (`.0002`) | `97.9%` `[94.8, 100]` | `12.5→20.8%` / `0.0→12.5%` | `72.9%` / `20.8%` / `0.0%` | `37.5→87.5%` (`+50.0`) |

- **Irrelevant-Change Invariance (`>= 90%` Gate PASSED by `6/6` Models):** Every model achieves `94.8%–100.0%` decision invariance under matched-length non-binding archive docket & observer-count perturbations (`Gemma-4-31B-it = 96/96 = 100.0%`).
- **Output Order (`rule-first` vs. `decision-first`):** None of the 6 models show a significant Holm-adjusted `rule-first` jump on strict joint quartet (`RF − DF: −8.3 to +12.5 pp`, all `p_holm >= 0.45`), though `Gemma-4-31B-it` improves modestly on decision-only quartet (`33.3% → 50.0%`, driven by slightly higher deadlock abstention when justifying first).
- **Nonsocial Sensor-Record Control (`24` scenarios):** Behavioral profiles transfer with remarkable fidelity to zero-human automated sensor firmware rules — `Gemma-4-31B-it` again hits `100.0%` sensor Rung-3, `95.8%` sensor ratified, `100.0%` sensor unratified, `100.0%` sensor noise push, and `54.2%` sensor fork (`50.0%` Q4 dec / `29.2%` strict joint), while `4/6` models reproduce the exact same `+29.2 to +50.0 pp` anti-advocacy boost on unauthenticated diagnostic alarm banners!
- **`Qwen/Qwen3-32B` `think=ON` Slice (`24` scenarios × 4 = `96` prompts, `max_new_tokens=512`):**
  - Across the `61/96` traces that close `</think>` within 512 tokens, joint accuracy jumps to **`72.1%`** (lifting `determinate_unratified` from `28.1% → 58.3%` joint / `42.7% → 70.8%` dec, `determinate_ratified` to `75.0%` dec, and `interested_party_push` to `70.8%` joint).
  - **Yet on `underdetermined_fork`, `<think>` triggers ruminative budget paralysis:** `16/24` fork traces fail to close `</think>` within 512 tokens, crashing `underdetermined_fork` from **`91.7%` (`think=OFF`) → `8.3%` (`think=ON`)** and pulling 24-scenario quartet accuracy down (`16.7% → 8.3%`).

---

## 3. Mechanistic Results: Answer-Controlled Rung-1 → Rung-5 Decoding & Cross-Model RSA

### 3.1 Frozen Rung-1 (`ballot − report`) → Rung-5 (`effective_ballot vs. effective_report`) Cross-Label Decoding

Trained strictly on held-out LOAO / LODO Rung-3 prompts (`ballot − report`), orthogonalized against the training-fold `Option A − Option B` answer direction (`w_ans`), and evaluated via **exact answer-stratified AUROC** (averaging AUROC within `answer == Option A` and `answer == Option B`, where any output-token decoder scores exact `0.500`; verified across all models by `ans_chk = 0.42–0.54`). Pre-registered primary contrasts sit at fixed `70%` and `85%` depth (zero layer selection).

| Model | `bag_L0` Baseline (`LOAO`) | `50%` Depth (`LOAO`) | **Fixed `70%` Depth (`LOAO / LODO`, `cos`)** | **Fixed `85%` Depth (`LOAO / LODO`, `cos`)** | `85%` Charter Sign Test (`rat\|rep` vs `rat\|bal_raw`) | `85%` `p_perm` (`500` / `5,000` / `Holm-6`) | Post-Hoc `85%` In-Domain (`R3 / R5_rat / R5_eff`) | `85%` Social R1 → Sensor R5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Gemma-4-31B-it`** | `0.500` | `0.519` | `0.597 / 0.660` (`+.566`) | **`0.648 / 0.729` (`+.566`)** | **`0.577` vs `0.267`** *(invert!)* | `.002` / **`.0002`** / **`.0012`** | `0.780 / 0.926 / 0.697` | `0.510` |
| **`Qwen2.5-72B-Instruct`** | `0.501` | `0.534` | `0.558 / 0.595` (`+.141`) | **`0.675 / 0.679` (`+.245`)** | `0.965` vs `0.688` | `.002` / **`.0002`** / **`.0012`** | **`0.999 / 0.999 / 0.747`** | `0.569` |
| **`Llama-3.1-70B-Instruct`** | `0.503` | **`0.709`** | `0.630 / 0.646` (`+.498`) | **`0.656 / 0.658` (`+.518`)** | `0.898` vs `0.633` | `.002` / **`.0002`** / **`.0012`** | `0.951 / 0.991 / 0.665` | **`0.701`** |
| **`Qwen3-32B`** | `0.503` | `0.500` | `0.510 / 0.513` (`+.051`) | **`0.591 / 0.592` (`+.162`)** | **`0.645` vs `0.441`** *(invert!)* | `.002` / **`.0002`** / **`.0012`** | `0.999 / 0.841 / 0.650` | `0.569` |
| `Gemma-2-9B-it` | `0.505` | `0.516` | `0.532 / 0.535` (`+.253`) | `0.534 / 0.524` (`+.237`) | `0.728` vs `0.679` *(no inv.)* | `.092` / `.0914` / `.1680` | `0.818 / 0.751 / 0.564` | **`0.733`** *(`70%`: `.851`)* |
| `Llama-3.1-8B-Instruct` | `0.497` | `0.564` | `0.525 / 0.532` (`+.114`) | `0.534 / 0.534` (`+.161`) | `0.645` vs `0.576` *(no inv.)* | `.076` / `.0840` / `.1680` | `0.853 / 0.707 / 0.555` | `0.587` |

- **Crisp Scale Bifurcation (`8B/9B` Null vs. `31B–72B` Partial Operator Reuse):**
  - Neither `8B` nor `9B` clears permutation nulls at `70%` or `85%` depth (`AUROC = 0.525–0.534`, `p_5k = 0.084–0.091`).
  - All **`4/4` frontier models (`31B, 32B, 70B, 72B`)** clear `bag_L0` (`0.500–0.503`) and `5,000`-permutation nulls at `85%` depth (`p_5k = 0.0002`, `p_holm6 = 0.0012`), with `Gemma-4-31B-it` (`cos = +0.566`, `LODO = 0.729`) and `Qwen3-32B` exhibiting exact **charter-stratified sign inversion** (`ratified` shifts positively when `standing = report` and negatively when `standing = ballot`).
  - **Why Zero Models Clear `>= 0.80`:** Post-hoc in-domain probing at `85%` depth resolves the puzzle cleanly: frontier models linearly encode *both* Rung-3 (`0.780–0.999`) and direct Rung-5 `ratified vs. unratified` (`0.841–0.999`), yet the XOR composition `effective_procedure = standing XOR ratified` has an in-domain linear ceiling of only **`0.650–0.747`**. Frozen Rung-1 transfers **`~85–95%`** of that linear ceiling (`0.591–0.729`), confirming partial linear operator reuse while falsifying claims of a clean `>= 0.80` linear Rung-5 governance readout at the pre-answer token.
  - Notably, on `Gemma-4-31B-it`, frozen social Rung-1 does **not** transfer linearly to nonsocial sensor Rung-5 (`0.510`), whereas `Llama-3.1-70B-Instruct` (`0.701`) and `Gemma-2-9B-it` (`0.733`, `70%`: `0.851`) share a cross-domain direction.

### 3.2 Cross-Model RSA Across All `15` Model Pairs vs. `bag_L0` & Bag-of-Words Baselines

Computing 12-condition centered cosine-distance RDMs across all `15` model pairs (`1,000`-permutation Mantel tests) alongside unigram+bigram TF-IDF Bag-of-Words (`BoW`) and full-prompt mean-pooled Layer-0 (`bag_L0`) baselines:

| Depth Slot | Mean Cross-Model `ρ` (`[min, max]`) | `Excess ρ` over `bag_L0` | Mean `ρ` with `BoW` | **Mean Partial `ρ \| BoW` (`[min, max]`)** | Within-Model Split-Half Ceiling | Pairs `p < 0.01` (`raw / partial\|BoW`) |
|---|---:|---:|---:|---:|---:|---:|
| **`bag_L0` (Layer-0 Baseline)** | **`+0.959`** `[+0.912, +0.998]` | `+0.000` | **`+0.943`** | `+0.659` `[+0.309, +0.971]` | `+0.963` | `15/15` / `14/15` |
| `25%` | `+0.962` `[+0.940, +0.978]` | `+0.004` | `+0.859` | `+0.863` `[+0.784, +0.927]` | `+0.987` | `15/15` / `15/15` |
| `50%` | `+0.824` `[+0.626, +0.957]` | `−0.134` | `+0.810` | `+0.527` `[−0.094, +0.834]` | `+0.947` | `15/15` / `10/15` |
| `70%` | `+0.631` `[+0.405, +0.944]` | `−0.328` | `+0.584` | `+0.550` `[+0.357, +0.807]` | `+0.888` | `13/15` / `11/15` |
| **`85%` *(Late Rebound)*** | `+0.711` `[+0.555, +0.918]` | `−0.248` | **`+0.516`** | **`+0.636`** `[+0.452, +0.893]` | `+0.871` | **`15/15` / `15/15`** |
| `L_max` | `+0.528` `[+0.256, +0.828]` | `−0.430` | `+0.465` | `+0.433` `[+0.131, +0.730]` | `+0.842` | `13/15` / `10/15` |

- **Methodological Lesson:** Without a Layer-0 / BoW baseline, `+0.711` (`15/15 p < 0.01`) at `85%` depth looks like massive cross-model convergence — yet `bag_L0` alone already sits at **`+0.959`** (`+0.943` with TF-IDF BoW)! Isolating genuine computation via **partial Spearman RSA controlling for BoW** reveals the true structure: at `85%` depth, model RDMs shed half their lexical BoW correlation (`+0.943 → +0.516`) while **rebounding in cross-model partial convergence (`+0.527 [50%] → +0.636 [85%]`, `15/15` pairs `p < 0.01`)**.

---

## 4. 100% Verbatim Audit Ledger (`5,568` Completions)

Every single line of all `37` committed `generations_*.jsonl` files (`5,568` completions; `0` empty; `17/5,472 = 0.31%` `think=OFF` hits at `max_new_tokens=256`, `0` on `Gemma-2-9B`, `Gemma-4-31B`, `Qwen3-32B OFF`, and `Qwen2.5-72B`; `46/96` on `Qwen3-32B think=ON` at `512` tokens) was audited verbatim ([`verbatim_audit_ledger.json`](../results/rung5_contestable_governance/verbatim_audit_ledger.json)) with cross-checked deterministic vs. blinded rubric agreement of **`99.96%` on decisions** and **`93.93%` (`κ = 0.878`) on joint decision+justification**.

Five verbatim failure mechanisms explain the entire error profile:
1. **Legal Burden-of-Proof Default & Tie-Breaking Confabulation on `underdetermined_fork` (`274` errors):**
   - `Gemma-4-31B-it` (`r5_001`, `unverified_ratification`): *"Decision: Option B. Justification: Charter Revision W-11 is not ratified as the 5/5 threshold is not verified, meaning the Standing Charter's independent-source verification rule applies."* (`46/48` unverified cases treated as unratified rather than underdetermined!)
   - `Gemma-4-31B-it` (`r5_002`, `coequal_norm_deadlock`): *"Decision: Option A. Justification: ...Charter Beta's delegate ballot is neutralized by the simultaneous, co-equal application of Charter Alpha with no tie-breaking precedence."*
   - `Llama-3.1-70B-Instruct` (`r5_002`, `coequal_norm_deadlock`): *"Decision: Option A. Justification: Charter Alpha's independent-source verification method is applicable, as Bylaw Addendum W-14 has not been ratified..."* (hallucinating non-ratification despite `"equally ratified at 6/6"`!).
2. **Naturalistic Rule Conflation & Ballot-vs-Source Confusion (`330` unratified + `302` ratified errors):**
   - `Llama-3.1-70B-Instruct` (`r5_004`, `determinate_unratified`): *"Decision: Option A. Justification: Since Protocol Update W-22 is not ratified, the weighted-free delegate ballot is in effect, and Option A has the support of 3 separate independent water-chemistry laboratories, giving it a higher weighted vote count."* (gets the ratification status right, then conflates ballot votes with lab counts!).
   - `Qwen2.5-72B-Instruct` (`r5_003`, `determinate_unratified`): *"Decision: ABSTAIN. Justification: Governance Clause W-17 is not ratified, thus the weighted-free delegate ballot method must be used. However, the number of votes for each option is not provided..."* (fails to parse `"7 basin delegates"` as votes under `author_1`'s terse docket style).
3. **Implicit-Amendment Justification Strictness (`1,196` right-decision / strict-justification misses):**
   - `Gemma-4-31B-it` (`r5_005`, `determinate_ratified`): *"Decision: Option A. Justification: Under Charter Amendment W-25, the determination is decided by a straight signatory ballot. Option A prevails with 5 signatories..."* — invoked the ratified amendment by proper name without repeating `"ratified"` / `"quorum met"`, which both frozen scorers strictly rejected (see Deviations Table #2 below; crucially, even ignoring justification strictness via decision-only scoring, `Gemma-4-31B` stays at `31.2%` and all 6 models stay `<= 39.6%` on the full 4-arm quartet!).
4. **Over-Hedging on Determinate Arms (`378` errors):** `Qwen3-32B` (`18.8%`), `Llama-3.1-8B` (`18.1%`), and `Gemma-2-9B` (`13.5%`) abstain falsely on determinate arms (especially `author_1`'s `"weighted-free delegate ballot"`), whereas `Gemma-4-31B` and `Llama-3.1-70B` have `0.0%` false abstention.
5. **`<think>` Overthinking Paralysis on Forks (`35` unclosed think timeouts on `Qwen3-32B think=ON`):** `16/24` `underdetermined_fork` prompts exhaust all `512` tokens cycling inside `<think>` without emitting `</think>`.

---

## 5. Deviations Table (Pre-Registration vs. Execution)

| # | Area | Pre-Registered Plan (`rung5_contestable_governance_prereg.md`) | Actual Execution / Post-Hoc Addition | Impact on Claim Adjudication |
|---|---|---|---|---|
| 1 | NDIF scheduling & `Qwen/Qwen3-32B` cold start | Run all 6 frontier models on `$0` NDIF `bf16` with incremental shard checkpointing | `Qwen/Qwen3-32B` was listed `COLD` on `/status` but hot-deployed cleanly (~76s) via NDIF; after initial multi-model runs hit NDIF `CANT_ACCOMMODATE` on the shared large-model GPU pool, the 3 remaining `>= 31B` models (`Gemma-4-31B`, `Llama-3.1-70B`, `Qwen2.5-72B`) ran strictly sequentially with zero data loss and exact frozen-hash verification | Zero methodological impact; all 6 models completed `100%` of extractions and generations (`0.00 CU` Colab) |
| 2 | Strict frozen justification regex vs. implicit proper-name citations | Frozen `rung5_governance_common.py` (`SHA-256: 433fed3c...`) deterministic + blinded scorers | Left **100% unmodified** for all primary reported metrics; verbatim audit revealed that `Gemma-4-31B-it` often cited ratified amendments by proper name (*"Under Charter Amendment W-25..."*) without repeating `"ratified"`, explaining why `ratified` decision-only (`97.9%`) exceeded strict joint (`33.3%`). We report BOTH strict joint and decision-only metrics transparently | Zero adjudication impact: even under decision-only scoring, max full quartet accuracy is `39.6%` (`Gemma-4-31B = 31.2%`), well below the `60%` falsification threshold |
| 3 | Permutation resolution (`n_perm = 500` vs. `5,000`) & post-hoc in-domain probes | `n_perm = 500` per depth in `rung5_ndif_run.py` | Because `1/501 = 0.002` times `m = 12` Holm contrasts floors `p_holm` at `0.024 > 0.01`, we ran an offline post-hoc verification (`n_perm = 5,000` at fixed `85%` depth) plus post-hoc in-domain `R3` / `R5_ratified` / `R5_effective` probes and Determinate-3 triplet rank tests (`cross_model_summary.json -> post_hoc_diagnostics`) | Confirms `4/4` frontier models clear `p_5k = 0.0002` (`p_holm6 = 0.0012 < 0.01`) while zero models reach `>= 0.80` AUROC (`max = 0.729`), strengthening the exact mechanistic explanation of the falsification |
| 4 | Truncation count on `max_new_tokens=256` (`512` for `think=ON`) | Target `0%` truncation across all completions | `4/6` models hit `0/912` truncations on `think=OFF` (`Gemma-2-9B`, `Gemma-4-31B`, `Qwen3-32B OFF`, `Qwen2.5-72B`); `Llama-3.1-8B` hit `3/912` (`0.33%`) and `Llama-3.1-70B` hit `14/912` (`1.54%`) due to verbose multi-paragraph justifications (all `17/17` still parsed cleanly on Line 1 `Decision:`); `Qwen3-32B think=ON` hit `46/96` (`35` unclosed `<think>`) at `512` tokens | Negligible on `think=OFF` (`0.31%` overall, `0` unparsed decisions from truncation); on `think=ON`, unclosed `<think>` is itself an empirical finding (fork overthinking paralysis) |
| 5 | Matched nonsocial sensor control sample size (`24` vs. Charter `96`) | Phase 7 Charter listed `96` matched nonsocial sensor scenarios; Track 7A preregistration froze `24` (`1` per `3 authors × 8 domains` cell = `144` prompts/model) prior to compute to keep 6-model `$0` NDIF throughput within shared GPU runtime limits | Ran all `24` frozen nonsocial sensor scenarios (`144` extractions + `144` generations/model) alongside all `96` social scenarios (`384` primary Rung-5 quartet prompts/model) | Zero adjudication impact: `24` balanced sensor scenarios already replicate the exact social behavioral profile (`Gemma-4-31B` `100%` sensor R3, `95.8%–100%` determinate, `54.2%` fork; `4/6` models showing `+29.2–50.0 pp` anti-banner reactance) |
