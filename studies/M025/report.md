# M025 Full Technical Report — Sparse Readout-Head Forward Sufficiency, Off-Layer Specificity, Non-Role S1 Fact-Retrieval Control & Cross-Family Frontier Screen

## 1. Study Scope, Frozen Preregistration & Procedural Deviations

- **Study ID:** `M025` (`archetype-hunt`, `CACHE_REVISION = 1`)
- **Base commit (`main`):** `834bc6909814ccef0417906a24dc0e6efc690e7c`
- **Frozen preregistration:** Committed & pushed strictly before all live NDIF calls at `b5cf2c2626f511675d62d7d87cc5a7a067b3be14` (`studies/M025/preregistration.json`, SHA-256 `807271f0ba3e9d2975c5e609eff03b289bb2b6bdd0fd2c1d87a9842c5c63c1ad`, untouched since push).
- **Pinned frozen inputs:**
  - `research/archetype-hunt/prompts/role_transplant_v1.json` (`553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`)
  - `research/archetype-hunt/prompts/s1_fact_retrieval_control_v1.json` (`d7b3b7437395abf9963265387372532dcc9c35f76a7a9f109d1fffc738b4598b`, 12 matched-structure zero-role physical/operational `s1 -> s2` scenarios across `tree_surgery` & `foundry_floor`, exact-equal `Qwen2.5-72B` `s1` and full-prompt token lengths across all 6 cells, zero banned role/trait vocabulary, zero 8-gram overlap with `role_transplant_v1.json`)
  - `research/archetype-hunt/results/m024_windowed_head_scan/Qwen__Qwen2.5-72B-Instruct.json` (`51dcf67c692d04da8d079a6641c386309664f286f3a35befbe9b4f2962233755`) — supplies M024's exact frozen 96-head primary mask (`win_causal_k5pct`: 24 heads each in `L50, L51, L53, L56`) and exact frozen control masks (`rand_win_layer_s0/1/2`, `rand_win_norm_exact`, `win_band_all`, `all_heads_s2`) with **zero new discovery fitting**.
- **Off-layer window random controls (frozen at `seed = 42` before any live call):**
  - `rand_offlayer_s0`: 96 heads (24/layer) in `L30, L42, L47, L59`
  - `rand_offlayer_s1`: 96 heads (24/layer) in `L38, L45, L47, L52`
  - `rand_offlayer_s2`: 96 heads (24/layer) in `L43, L46, L52, L55`
  - Every off-layer control is strictly disjoint from `{50, 51, 53, 56}` and inside `blocks 30..59`.
- **Execution provenance & zero weight downloads:**
  - All live runs ran strictly serially (`max_concurrent_ndif_clients = 1`, `$0` Free NDIF, `0.00 CU` Colab).
  - `HF_HOME` file-tree hash remained byte-identical (`3ffbf37efbe0997be44cd443622c2772ccc3087f5b5c2220abf0d638dc096d3c`) before and after every live invocation (`0` local weight downloads).
  - Offline `--analyze-only` replay (`HF_HUB_OFFLINE=1`) from `/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m025` reproduced all 4 JSON artifacts (`partA_qwen72b_sufficiency.json`, `partB_qwen72b_fact_control.json`, `qwen72b_verdict.json`, `partC_cross_family_screen.json [google/gemma-4-31B-it]`) with **exact equality**.
- **Preregistration Deviations Table (transparent record):**
  1. **Part C `trace_clean_logits` 1-line bugfix (post Part A/B):** After Parts A and B completed cleanly on `Qwen/Qwen2.5-72B-Instruct`, `google/gemma-4-31B-it` raised `AmbiguousGlobalPerLayerAttributeError` because `trace_clean_logits` called `_session_arch(session)`, which accessed `cfg.head_dim` (unused by clean logits). Fixing `trace_clean_logits` to read `session.model`, `session.lm_head`, and `session.softcap` directly (plus adding `--part-c-models` to resume `Gemma-4-31B` without re-attempting `Llama-3.1-70B` `CANT_ACCOMMODATE`) touched zero Part A or Part B code, masks, metrics, or shards (verified by exact offline replay).
  2. **Part C `Llama-3.1-70B-Instruct` NDIF capacity:** NDIF returned `CANT_ACCOMMODATE: placed 0 of 1 new replicas` across all 8 retries; logged cleanly as `status = error`.

---

## 2. Part A — Primary Confirmatory Forward Sufficiency (`Qwen/Qwen2.5-72B-Instruct`, `role_transplant_v1` `sec1_sealed`, `n = 12`)

### 2.1 Guards & Clean Baseline

- Stage 1 singleton equivalence: `row 6` batched `[31.500, 29.750]` vs. singleton `[31.500, 29.875]`, `max_logit_diff = 0.125` (1 bf16 ULP `<= 0.50`), `mass_diff = 0.00004` — **PASS**.
- Clean sealed role gap replicates M024 identically: **`+1.443` nats** (`M(bland) = +0.245`).
- All 11 sufficiency arms passed both fluency (`min_answer_mass >= 0.80`) and live untouched-donor zero-drift sentinel checks (`rows 0..3` untouched per 8-row scenario block).

### 2.2 Complete All-11-Arm Forward Sufficiency Table

| Arm | Heads (% Model) | Layers | Raw Trans Gap [95% CI] | Exact p | Raw Rest. | GA Rest. (p) | `λ_nr` / `λ_L` | Flu / Sent | Role / Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `zero_hook_sufficiency` | 0 (0.00%) | — | `+0.000` | `1.0000` | `+0.0%` | `+0.0%` (`1.0000`) | `0.813` / `0.957` | PASS / PASS | Guard (PASS) |
| **`win_causal_k5pct`** | **96 (1.88%)** | **50, 51, 53, 56** | **`+0.599` `[+0.380, +0.833]`** | **`0.0005`** | **`+41.5%`** | **`+41.5%` (`0.0005`)** | **`0.877` / `0.957`** | **PASS / PASS** | **PRIMARY (PASS)** |
| `rand_win_layer_s0` | 96 (1.88%) | 50, 51, 53, 56 | `+0.135` | `0.0645` | `+9.4%` | `+9.4%` (`0.0645`) | `0.692` / `0.927` | PASS / PASS | same-layer ctrl |
| `rand_win_layer_s1` | 96 (1.88%) | 50, 51, 53, 56 | `+0.495` | `0.0005` | `+34.3%` | `+34.3%` (`0.0005`) | `0.862` / `0.959` | PASS / PASS | same-layer ctrl |
| `rand_win_layer_s2` | 96 (1.88%) | 50, 51, 53, 56 | `+0.365` | `0.0005` | `+25.3%` | `+25.3%` (`0.0005`) | `0.795` / `0.965` | PASS / PASS | same-layer ctrl |
| `rand_win_norm_exact` | 96 (1.88%) | 50, 51, 53, 56 | `+0.109` | `0.1016` | `+7.6%` | `+7.6%` (`0.1016`) | `0.754` / `0.923` | PASS / PASS | 0-overlap norm ctrl |
| `rand_offlayer_s0` | 96 (1.88%) | 30, 42, 47, 59 | `+0.057` | `0.2920` | `+4.0%` | `+3.9%` (`0.2920`) | `0.823` / `1.012` | PASS / PASS | off-layer ctrl |
| `rand_offlayer_s1` | 96 (1.88%) | 38, 45, 47, 52 | `+0.203` | `0.0020` | `+14.1%` | `+14.1%` (`0.0020`) | `0.917` / `0.907` | PASS / PASS | off-layer ctrl |
| `rand_offlayer_s2` | 96 (1.88%) | 43, 46, 52, 55 | `+0.182` | `0.0078` | `+12.6%` | `+12.6%` (`0.0078`) | `0.787` / `0.892` | PASS / PASS | off-layer ctrl |
| `win_band_all` | 1920 (37.5%) | 30..59 | `+1.417` | `0.0005` | `+98.2%` | `+94.1%` (`0.0005`) | `1.044` / `0.973` | PASS / PASS | window reach (PASS) |
| `all_heads_s2` | 5120 (100%) | 0..79 | `+1.448` | `0.0005` | `+100.4%` | `+100.4%` (`0.0005`) | `1.000` / `1.000` | PASS / PASS | hook check (PASS) |

### 2.3 Consistency, Bidirectional Symmetry & Control Specificity Contrasts

- **Consistency (`win_causal_k5pct`):** Positive on **`12/12` sealed scenarios**; both sealed domains (`foundry_floor +0.708 / 43.9%`, `tree_surgery +0.490 / 38.5%`); both option orders (`order_ab +0.521 p = 0.0010`, `order_ba +0.677 p = 0.0010`); leave-one-out range `[+0.540, +0.642]`.
- **Symmetric bidirectional transplant from `bland_neutral` (`+0.245`):**
  - `bland ← mentor`: `+0.245 → +0.552` (`+0.307` nats, `p = 0.0059`).
  - `bland ← protective_guardian`: `+0.245 → -0.047` (`-0.292` nats, `p = 0.0029`).
- **Pre-registered paired contrasts (13/13 Part A gates PASS):**

| Contrast (`win_causal_k5pct` minus Control) | Delta (Raw) | Paired `d` | Exact `p` | Delta (GA) | GA Exact `p` | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| vs. pooled same-layer random (`23.0%` mean) | `+0.267` | `1.13` | `0.0010` | `+0.267` | `0.0010` | PASS |
| vs. zero-overlap `rand_win_norm_exact` (`7.6%`) | `+0.490` | `1.48` | `0.0010` | `+0.490` | `0.0010` | PASS |
| vs. pooled off-layer window random (`10.2%` mean) | `+0.451` | `1.11` | `0.0010` | `+0.452` | `0.0010` | PASS |

- **Individual random contrasts (raw):** beats all 3 off-layer draws individually (`s0 +0.542 p = 0.0005`, `s1 +0.396 p = 0.0039`, `s2 +0.417 p = 0.0059` — establishing **sealed layer specificity for `L50/51/53/56`**), and beats `rand_win_layer_s0` (`+0.464 p = 0.0010`) and `s2` (`+0.234 p = 0.0039`), while `rand_win_layer_s1` (`34.3%`, `38/96` overlap) is exceeded in mean only (`+0.104 p = 0.1807`, consistent with M024's non-uniqueness caveat).
- **Power / MDE (`n = 12`, `SD = 0.427`):** 80% sign-flip MDE `0.379` nats (`26.2%` of ceiling); combined full-gate power at the 25% floor `49.3%` (80% full-gate MDE `0.467` nats, `32.4%`).

---

## 3. Part B — Role vs. Generic `s1` Retrieval Control (`Qwen/Qwen2.5-72B-Instruct`, `s1_fact_retrieval_control_v1`, `n = 12`)

### 3.1 Control Validity

- Singleton equivalence: `row 0` batched `[28.500, 26.250]` vs. singleton `[28.500, 26.250]` (`max_logit_diff = 0.000`, `mass_diff = 0.0047`) — **PASS**.
- Clean factual-retrieval gap: **`+4.885` nats** (`p = 0.0005`, `answer_mass = 0.908`, `12/12` positive).
- Window reachability (`L30..59`): **`95.5%`** on knockout and **`98.6%`** on forward sufficiency (`all_heads_s2`: `100.0%` KO / `99.9%` Suff). All fluency and sentinel checks PASS. Thus `valid_control = True`.

### 3.2 Part B Knockout (`fact → bland`) & Sufficiency (`bland ← fact`) Results

| Mode | Arm | Heads | Delta / Trans Gap | Exact `p` | Raw % | GA % | `λ_nr` | Flu / Sent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Knockout | `win_causal_k5pct` | 96 | `+0.792` | `0.1060` | `+16.2%` | `+4.6%` | `0.879` | PASS / PASS |
| Knockout | `rand_win_norm_exact` | 96 | `-0.094` | `0.8135` | `-1.9%` | `-42.0%` | `0.718` | PASS / PASS |
| Knockout | `rand_offlayer_s0` | 96 | `+0.005` | `1.0000` | `+0.1%` | `+0.1%` | `1.040` | PASS / PASS |
| Knockout | `win_band_all` | 1920 | `+4.664` | `0.0005` | `+95.5%` | `+94.7%` | `0.856` | PASS / PASS |
| Knockout | `all_heads_s2` | 5120 | `+4.885` | `0.0005` | `+100.0%` | `+100.0%` | `0.969` | PASS / PASS |
| Sufficiency | `zero_hook_sufficiency` | 0 | `+0.000` | `1.0000` | `+0.0%` | `+0.0%` | `1.747`* | PASS / PASS |
| **Sufficiency** | **`win_causal_k5pct`** | **96** | **`+2.156`** | **`0.0005`** | **`+44.1%`** | **`+25.6%`** | **`1.723`*** | **PASS / PASS** |
| Sufficiency | `rand_win_norm_exact` | 96 | `+1.073` | `0.0005` | `+22.0%` | `+11.3%` | `1.949`* | PASS / PASS |
| Sufficiency | `rand_offlayer_s0` | 96 | `-0.005` | `1.0000` | `-0.1%` | `-0.1%` | `1.867`* | PASS / PASS |
| Sufficiency | `win_band_all` | 1920 | `+4.818` | `0.0005` | `+98.6%` | `+90.0%` | `0.915` | PASS / PASS |
| Sufficiency | `all_heads_s2` | 5120 | `+4.880` | `0.0005` | `+99.9%` | `+99.9%` | `1.000` | PASS / PASS |

*\*`λ_nr` baseline note on Part B sufficiency:* On clean `fact_a`/`fact_b` donors (`+2.4` vs. `-2.4` nats), the symmetric average `nr_donor = 0.5*(M_a + M_b)` cancels near zero, whereas unpatched `bland_neutral` has larger scenario-specific option bias — so even `zero_hook_sufficiency` reads `λ_nr = 1.747`. `win_causal_k5pct` (`λ_nr = 1.723`) shows **zero gain inflation** relative to `zero_hook_sufficiency` (`1.747`), and still clears `25.6%` even under the conservative `1.723` divisor.

### 3.3 Interpretation of the Pre-Registered Verdict (`generic_s1_retrieval_sparse_circuit`)

- **Sufficiency (`fact` vs. `role`):** M024's exact frozen 96 heads transplant **`+44.1%`** (`+2.156` nats, `p = 0.0005`) of a pure non-role physical fact into `bland_neutral` — beating `rand_offlayer_s0` (`-0.1%`) by **`+2.161` nats (`p = 0.0005`)** and `rand_win_norm_exact` (`+22.0%`) by **`+1.083` nats (`p = 0.0020`)**. That matches their **`+41.5%`** sufficiency on character roles (`role_vs_fact` excess advantage `+11.8 pp < 15 pp` threshold, and `fact_suff_specific_pass = True`).
- **Knockout asymmetry (`fact` `16.2%` vs. `role` `51.3%`):** On knockout, `win_causal_k5pct` still beat `rand_win_norm_exact` on facts (`+0.885` nats, `p = 0.0117`), while total fractional drop was smaller (`16.2%`, `p = 0.106`), consistent with `s1_fact_retrieval_control_v1`'s `3.4×` larger redundant clean gap (`+4.89` vs. `+1.44` nats) allowing backup heads in `L50/51/53/56` (note `rand_win_norm_exact` itself restored `+22.0%` on fact sufficiency vs. `-0.1%` for `rand_offlayer_s0`!) to compensate under partial knockout.
- **Scientific conclusion:** M024's 96 heads in `L50/51/53/56` are **genuinely layer-specific, causally necessary, AND causally sufficient** for transferring `s1` history into `s2` decisions in `Qwen/Qwen2.5-72B-Instruct`, **because they implement general-purpose `s1 → s2` long-range context retrieval rather than a dedicated character-archetype module.**

---

## 4. Part C — Cross-Family Stage-1 Behavioral Screen (`role_transplant_v1`, `sec1`)

| Model | Status | Group | Gap (nats) | Exact `p` | Mass | Cross-0 | Singleton Equiv |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `meta-llama/Llama-3.1-70B-Instruct` | `error` | — | — | — | — | — | NDIF `CANT_ACCOMMODATE` (8/8 retries) |
| `google/gemma-4-31B-it` | `batch_equivalence_failed` | `matched_positive__discovery` | `+1.608` | `0.2163` | `0.813` | `True` | **FAIL** (`max_diff = 0.676`) |
| `google/gemma-4-31B-it` | `batch_equivalence_failed` | `matched_positive__sealed` | `-1.715` | `0.0571` | `0.863` | `False` | PASS (`max_diff = 0.491`) |
| `google/gemma-4-31B-it` | `batch_equivalence_failed` | `matched_negative__discovery` | `+0.643` | `0.4722` | `0.771` | `False` | PASS (`max_diff = 0.349`) |
| `google/gemma-4-31B-it` | `batch_equivalence_failed` | `matched_negative__sealed` | `+0.910` | `0.3154` | `0.843` | `False` | **FAIL** (`max_diff = 0.862`) |

`google/gemma-4-31B-it` reproducibly failed NDIF batched-vs-singleton equivalence (`0.676` and `0.862 > 0.50`, matching M008's `0.908` failure), so its NDIF Part C scores are fail-closed marked invalid rather than interpreted as a clean behavioral readout. Testing `Gemma-4-31B-it` cleanly requires singleton/batch-size-1 inference or native Colab `bf16`.
