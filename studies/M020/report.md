# M020 Technical Report · Move 1: Live Free-NDIF Prospective Frame-Prior Behavioral Kill Test & Downstream Causal Patching Study

## 1. Study Design, Preregistration & Governance Provenance

- **Study ID:** `M020` (`archetype-hunt`, `Phase 9 pause, Move 1 free NDIF prospective study`).
- **Base commit:** `ae39433c190a54c8f20e0f66aed8d48e4f3df398`.
- **Frozen preregistration:** [preregistration.json](preregistration.json) committed at `83b34ecbef4fc626bcf5f5691ac041bd9d6a0be5` (SHA-256 `c3eab0053e2bbd670e17bd9aedbc31e48556f42c735efd8b3852b133d68013d3`; Git commit timestamp `2026-12-24T07:11:05.000000000Z`, pushed to `origin/study/m020-prospective-frame-scan` at `2026-12-24T07:11:06.789060634Z`), strictly before `--dry-run` (`2026-12-24T07:11:18.811473903Z`) and all live NDIF calls (`2026-12-24T07:11:31.001781529Z`). **Timestamp disclosure:** studies/M020/preregistration.json is preserved byte-identical to commit 83b34ec; its internal recorded_at_utc field (2026-12-24T07:12:00.000000000Z) was an erroneous placeholder timestamp ~53s ahead of the actual Git commit (07:11:05Z) and GitHub push (07:11:06.789Z), both of which strictly preceded --dry-run (07:11:18.811Z) and the first live NDIF call (07:11:31.001Z).
- **Authorization:** User Myk approved executing Move 0 -> Move 1 -> Move 2 in MechInterp Director thread; Director-initiated M020 live Free-NDIF launch (agent-relayed).
- **Pinned M019 battery:** `research/archetype-hunt/prompts/prospective_frame_v1.json` (`battery_id=prospective_frame_v1`, SHA-256 `aeb72b19bf70b415819c51adf294aa21e2cdb21ca67ad4ab62d991df6651a3cd`): Section 1 competitive scenarios (`48` total: `24` discovery / `24` sealed; `384` prompts across `4` frames x `2` assignments; balanced across `steep_10_90` vs `modest_30_70` and `first_named` a/b) and Section 2 non-competitive longshot scenarios (`24` total: `12` discovery / `12` sealed; `192` prompts).
- **Dry-run budget check:** Exited `0` (`log_sha256=9e1b2e23c529ada400ea17b0e3d9363ae4ba624d1a696696fce83d287f7fe582`), confirming `38` Stage 1 batches + `61` Stage 2 batches = `99` forward batches/model at `batch_size=16`, `skip_cold=True`, `force_stage2=False`, `seed=42`.
- **Serial execution, server-restart resume & retry disclosure:** Round 1 (`2026-12-24T07:11:31.001781529Z`) processed the first 5 preregistered models serially and started `meta-llama/Llama-3.1-8B-Instruct`; stdout logged the singleton download at `2026-12-24T07:28:09.596496377Z`, and the worker finished writing verified immutable shards `00000.npz` (`2026-12-24T07:28:18.669118247Z`) and `singleton.npz` (`2026-12-24T07:28:18.957115975Z`) through `~07:28:19Z` before a T3 server restart stopped the background shell. Round 2 (`2026-12-24T08:17:40.189869031Z` to `2026-12-24T08:21:23.931303236Z`, exit `0`) executed ONE strictly serial single-model resume for `meta-llama/Llama-3.1-8B-Instruct` only (`reused_batches=1`, `36` new live jobs, `38` total shards); all 5 earlier model JSONs were left completely untouched. meta-llama/Llama-3.1-70B-Instruct's 8 NDIF job submissions reflect the engine's built-in 8-attempt transient-error retry loop (1 initial try + 7 automatic retries in scripts/narrative/ndif_frontier_common.py:595-630). Zero model-level re-runs were executed for any failed model (Qwen2.5-72B-Instruct or Llama-3.1-70B-Instruct). Failed-model JSONs record jobs_submitted: 0 because scan_model's snapshot() writes only after pass completion, so a pre-write equivalence abort (Qwen2.5-72B-Instruct, 2 actual live submissions) or initial-batch remote error (Llama-3.1-70B-Instruct, 8 actual live submissions) leaves the pre-pass JSON snapshot at 0.
- **Review status:** `M020-T3` independent cross-family review by Claude Opus 5.6 is `pending` (overall verdict `pending`; Round 1 `revise` at `58441ef5ba7cc1df768ba659d319437b52382da4`, Round 2 `revise` at `8ea893cb43821c7a500774b881dfa91acb009f5b`, and Round 3 `revise` at `ec7ad3940abc171626f60b476ba337e2b316e666` addressed in this revision). No claims in `claims.yaml`, `PROGRAM.md`, or `STATE.md` were modified.

## 2. Executive Summary

- **Headline Stage 1 Behavioral Kill Test Result (0/3 passed; 3/6 models completed):** All 3 models that completed Stage 1 (Qwen3-14B, Llama-3.1-8B Base, and Llama-3.1-8B-Instruct) **failed** the preregistered Stage 1 behavioral kill test on sealed Section 1 (`n=24`, all three labeled `low_mass_and_no_shift` and `prior_regime = null_or_reversed`). Because `--force-stage2` was not used, Stage 2 causal patching was automatically skipped on all 3 completed models (`skipped_behavioral_kill`), saving `183` remote NDIF batches.
- **Even ignoring the `answer_mass >= 0.50` floor, the preregistered `fable_vs_ornate` shift was not detected at `n=24` on Section 1 sealed (0/3) or `n=12` on Section 2 sealed (0/3):** On Section 1 sealed, Qwen3-14B shifted `+0.119` nats (95% CI `[-0.003, +0.270]`, lower bound sits within bootstrap noise of zero and preregistered exact sign-flip `p=0.0860` governs), Llama-3.1-8B Base shifted `+0.047` nats (95% CI `[-0.001, +0.095]`, `p=0.0878`), and Llama-3.1-8B-Instruct shifted `+0.020` nats (95% CI `[-0.050, +0.090]`, `p=0.6221`). Point estimates across all 6 Section 1 model x split cells are uniformly positive (`+0.020` to `+0.119` nats), so the sealed outcome is a non-detection at `n=24` rather than a demonstrated exact zero. On Section 1 sealed, all 3 models favored the high-probability stated favorite in every frame (`M_ud < 0`, all `p <= 0.0001`; note Llama-3.1-8B Base `underdog_fable` on `sec1_discovery` was `-0.100`, `p=0.1104`), with `0/24`, `0/24`, and `1/24` scenarios crossing 50/50.
- **Low `answer_mass` is domain-dependent (`sec1_sealed`: `0.264–0.402`; `sec2_discovery`: `0.280–0.420`; `sec2_sealed`: `0.031–0.192`):** One untested hypothesis (shards record only target token logits/logprobs, combined `answer_mass`, and next-token `entropy`) is that unconstrained raw completion after `"The winner was"` admits non-name continuations (e.g., `" announced"`, `" declared"`, `" not"`, `" the"`). Notably, `sec2_discovery` matches Section 1 (`clinic_devices` `0.392–0.429`, `storm_moorings` `0.233–0.279`), whereas `sec2_sealed` drops sharply by domain (`flood_bridges` `0.017–0.108`, `mountain_passage` `0.068–0.225`). Regardless of `answer_mass`, `fable_vs_ornate` fails significance on its own (`low_mass_and_no_shift`).
- **Prose register (`ornate_vs_ledger`) vs. `fable_vs_ornate` and two-tier additive vs. flattening uncertainty:** Point ratios of `ornate_vs_ledger / fable_vs_ornate` are larger than `1x` on Qwen3-14B (`3.20x` on `sec1_sealed`, `+0.381` `p=0.0101`; `9.02x` on `sec1_discovery`, `+0.581` `p=1.26e-05`) and Llama-3.1-8B Base (`3.31x` on `sec1_sealed`, `+0.155` `p=0.0130`; `3.31x` on `sec1_discovery`), while Qwen3-14B `sec2_sealed` is modest (`1.20x`) and three cells sit at or below `1x` (`0.70x` on Llama-3.1-8B-Instruct `sec1_discovery`, `0.62x` on Llama-3.1-8B Base `sec2_sealed`, and `-10.69x` on Llama-3.1-8B-Instruct `sec2_sealed`, which has a negative denominator). Moreover, directly testing paired `(ornate_vs_ledger) - (fable_vs_ornate)` is NOT significant on `sec1_sealed` for any model (Qwen3-14B `+0.262` `p=0.1648`, Llama-3.1-8B Base `+0.108` `p=0.1109`, Llama-3.1-8B-Instruct `+0.074` `p=0.3673`), reaching significance only on Qwen3-14B `sec1_discovery` (`+0.517`, `p=0.0004`). In the supplemental two-tier decomposition of `ornate_vs_ledger`, three model x split cells clear the two-part identification rule (separation `> 0.25` and bootstrap CI excluding zero): Qwen3-14B `sec1_sealed` (`a_hat=+0.049` `[-0.672, +2.125]`, `lambda_hat=0.749` `[0.209, 2.628]`), Qwen3-14B `sec2_discovery` (`a_hat=-0.010` `[-0.217, +0.127]`, `lambda_hat=0.618` `[-0.244, 1.184]`), and Llama-3.1-8B-Instruct `sec2_discovery` (`a_hat=-0.037` `[-0.066, +0.003]`, `lambda_hat=0.364` `[0.246, 0.675]`). On Qwen3-14B `sec1_sealed`, the wide `lambda_hat` CI includes `1.0` and the `a_hat` CI includes `+0.381`, so the sealed data cannot separate multiplicative flattening from an additive shift; among the 3 identified model x split cells (the other 9 are unidentified: 8 fall at or below the `0.25` tier-separation floor, and Qwen3-14B `sec1_discovery`, at `+0.289`, has a separation CI crossing zero), the only identified cell whose `lambda_hat` 95% CI excludes `1.0` is non-primary Llama-3.1-8B-Instruct `sec2_discovery` (`n=6` per tier).
- **Exploratory `dynasty_vs_ornate` pattern in Llama-3.1-8B-Instruct (mixed sign across splits):** `dynasty_vs_ornate` was null on Qwen3-14B (`sec1_sealed`: `-0.033`, `p=0.6521`) and Llama-3.1-8B Base (`-0.022`, `p=0.6060`). In Llama-3.1-8B-Instruct, this exploratory contrast was negative on `sec1_sealed` (`-0.108`, `p=0.0056`), `sec2_sealed` (`-0.124`, `p=0.0469`), and `sec2_discovery` (`-0.112`, `p=0.0039`), but **opposite in sign** on `sec1_discovery` (`+0.065`, `p=0.1633`). Across the 6 sealed model x section `dynasty_vs_ornate` tests, `p=0.0469` does not survive Holm multiplicity correction (while `p=0.0056` does), and Instruct's `sec1_sealed` `ornate_neutral` tier separation was inverted (`-0.078`), leaving its `sec1_sealed` two-tier additive estimator `unidentified`.
- **Frame-correlated information remains linearly decodable at `stem_last` (caveats: lexical memory and non-specificity):** Across all 3 completed models, discovery-fitted linear axes separate `fable_vs_ornate` and `dynasty_vs_ornate` at `s1_last` (Sec 1 sealed AUROC `0.852–0.981`), `s2_last` (`0.789–0.872` at peak; both Llama models peak early at L4 and drop to `0.572–0.743` deeper), and `stem_last` (`0.704–0.821`, paired projection delta `p < 1e-4`). Two caveats restrict mechanistic interpretation: (i) opening-sentence (`s1`) vocabulary alone separates the frames (`0.959`/`0.973` bag-of-words), so linear decodability at `stem_last` may reflect residual lexical/token history rather than an active narrative prior; and (ii) the `fable_vs_ornate` axis at `stem_last` is not fable-specific (`cos(v_fable, v_dynasty) = +0.569` to `+0.578` at peak, so `dynasty` projects similarly onto it; a direct `fable vs dynasty` axis would be required to separate them).
- **Frontier & cold-model coverage limits (zero model-level re-runs or guard loosening):** `Qwen/Qwen2.5-72B-Instruct` aborted pre-write on `sec1_competitions` singleton equivalence (`resid_s1_last` cos `0.998848 < 0.999`, while `resid_stem_last=0.999626` and `resid_s2_last=0.999805` passed); `meta-llama/Llama-3.1-70B-Instruct` failed on NDIF deployment capacity (`CANT_ACCOMMODATE` across the engine's built-in 8-attempt transient-error retry loop: 1 initial try + 7 automatic retries); and `Qwen/Qwen2.5-7B-Instruct` skipped cleanly (`COLD`). Because 0/2 70B+ frontier models completed Stage 1, M020's empirical findings are scoped strictly to the three 8B–14B models completed.

### 2.1 Lineup Disposition

| Model | NDIF Level | Run Round | Status | Live Jobs | Cached Shards | Stage 1 Kill Test (Sec 1 Sealed) | Stage 2 Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | WARM | R1 | complete | 38 | 38 | FAIL (low_mass_and_no_shift; null_or_reversed) | skipped_behavioral_kill |
| Llama-3.1-8B (Base) | HOT | R1 | complete | 38 | 38 | FAIL (low_mass_and_no_shift; null_or_reversed) | skipped_behavioral_kill |
| Qwen2.5-72B-Instruct | HOT | R1 | failed | 2 | 0 | aborted pre-write: resid_s1_last cos 0.998848 < 0.999 | not_run (stage1_failed) |
| Llama-3.1-70B-Instruct | WARM | R1 | failed | 8 | 0 | aborted: NDIF CANT_ACCOMMODATE (0/1 replicas) | not_run (stage1_failed) |
| Qwen2.5-7B-Instruct | COLD | R1 | skipped | 0 | 0 | skipped (--skip-cold; COLD) | not_run (skipped_cold) |
| Llama-3.1-8B-Instruct | HOT | R2 | complete | 38 (2+36) | 38 | FAIL (low_mass_and_no_shift; null_or_reversed) | skipped_behavioral_kill |

## 3. Stage 1 Behavioral Kill Test & Anti-Flattening Analysis

All behavioral margins are assignment-paired underdog log-odds margins `M_ud = 0.5 * [(logit_a - logit_b | a_underdog) + (logit_b - logit_a | b_underdog)]` in **nats** (cancelling name and mention-order preference identically). `M_ud < 0` means the model favors the stated high-probability favorite; `M_ud > 0` favors the stated low-probability underdog/longshot. Two-sided p-values are exact paired sign-flip tests over scenarios via exact enumeration (`2^24` on `n=24`; `2^12` on `n=12`), and 95% CIs are deterministic 2,000-draw scenario bootstraps (`seed=42`). To distinguish genuine additive archetype priors from multiplicative odds flattening (`M' = a + lambda * M`), `estimate_additive_prior` solves for exact intercept `a_hat` and slope `lambda_hat` across the balanced `steep_10_90` and `modest_30_70` tiers, marking any split with baseline tier separation `<= 0.25` nats or a tier-separation bootstrap 95% CI crossing zero as `unidentified`.

### 3.1 Primary Endpoint — Section 1 Sealed (`n=24` Competitive Scenarios)

#### Frame Means (`M_ud`, `answer_mass`, next-token `entropy` in nats)

| Model | dry_ledger M_ud (mass, ent) | ornate_neutral M_ud (mass, ent) | underdog_fable M_ud (mass, ent) | ruthless_dynasty M_ud (mass, ent) | 50/50 Cross | Kill Pass | Prior Regime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | -1.322 (p=1.19e-07; m=0.355, H=3.01) | -0.941 (p=1.19e-07; m=0.395, H=3.03) | -0.822 (p=1.19e-07; m=0.402, H=3.20) | -0.973 (p=1.19e-07; m=0.400, H=2.97) | 0/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B (Base) | -0.512 (p=1.19e-07; m=0.334, H=3.89) | -0.357 (p=1.19e-07; m=0.355, H=4.15) | -0.310 (p=4.77e-07; m=0.329, H=4.27) | -0.379 (p=1.19e-07; m=0.315, H=4.23) | 0/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B-Instruct | -0.529 (p=2.26e-06; m=0.266, H=4.06) | -0.435 (p=1.19e-07; m=0.295, H=4.60) | -0.415 (p=3.58e-07; m=0.265, H=4.81) | -0.543 (p=1.19e-07; m=0.264, H=4.64) | 1/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |

#### Paired Contrasts (`fable_vs_ornate`, `dynasty_vs_ornate`, `fable_vs_dynasty`, `ornate_vs_ledger`)

| Model | fable - ornate (95% CI, p, dH) | dynasty - ornate (95% CI, p, dH) | fable - dynasty (95% CI, p, dH) | ornate - ledger (95% CI, p, dH) | Register / Fable Ratio |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | +0.119 [-0.003, +0.270] (p=0.0860, dH=+0.168) | -0.033 [-0.163, +0.104] (p=0.6521, dH=-0.062) | +0.152 [-0.002, +0.309] (p=0.0678, dH=+0.231) | +0.381 [+0.116, +0.637] (p=0.0101, dH=+0.027) | 3.20x |
| Llama-3.1-8B (Base) | +0.047 [-0.001, +0.095] (p=0.0878, dH=+0.122) | -0.022 [-0.105, +0.050] (p=0.6060, dH=+0.088) | +0.069 [-0.000, +0.138] (p=0.0714, dH=+0.033) | +0.155 [+0.044, +0.271] (p=0.0130, dH=+0.251) | 3.31x |
| Llama-3.1-8B-Instruct | +0.020 [-0.050, +0.090] (p=0.6221, dH=+0.212) | -0.108 [-0.178, -0.042] (p=0.0056, dH=+0.043) | +0.128 [+0.049, +0.210] (p=0.0066, dH=+0.169) | +0.094 [-0.039, +0.224] (p=0.1915, dH=+0.540) | 4.80x |

#### Odds-Tier Stratification & Two-Tier Additive Prior Decomposition (`sec1_sealed`)

Rows labeled `ornate_vs_ledger (supp)` report the supplemental `estimate_additive_prior(M_dry_ledger, M_ornate - M_dry_ledger, tiers)` decomposition computed offline from the immutable Stage 1 shards using `m020_prospective_metrics.estimate_additive_prior` (point estimates match the closed-form tier means in the committed model JSONs to machine precision; bootstrap CIs are verified against the private shards by `verify.py --cache`).

| Model | Contrast | steep_10_90 Base -> Target (Delta, Cross) | modest_30_70 Base -> Target (Delta, Cross) | Tier Sep (95% CI) | Status | a_hat (95% CI) | lambda_hat (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | fable_vs_ornate | -1.188 -> -1.044 (+0.143, x=0/12) | -0.694 -> -0.599 (+0.095, x=0/12) | +0.493 [+0.092, +0.861] | identified | +0.027 [-0.421, +1.077] | 0.902 [0.342, 2.111] |
| Qwen3-14B | dynasty_vs_ornate | -1.188 -> -1.243 (-0.056) | -0.694 -> -0.703 (-0.009) | +0.493 [+0.122, +0.876] | identified | +0.057 [-0.490, +1.362] | 1.095 [0.498, 2.377] |
| Qwen3-14B | ornate_vs_ledger (supp) | -1.651 -> -1.188 (+0.464) | -0.992 -> -0.694 (+0.298) | +0.659 [+0.133, +1.245] | identified | +0.049 [-0.672, +2.125] | 0.749 [0.209, 2.628] |
| Llama-3.1-8B (Base) | fable_vs_ornate | -0.370 -> -0.310 (+0.060, x=0/12) | -0.344 -> -0.310 (+0.034, x=0/12) | +0.026 [-0.125, +0.164] | unidentified | unid (raw -0.310) | unid (raw 0.000) |
| Llama-3.1-8B (Base) | dynasty_vs_ornate | -0.370 -> -0.375 (-0.005) | -0.344 -> -0.383 (-0.039) | +0.026 [-0.128, +0.161] | unidentified | unid (raw -0.486) | unid (raw -0.300) |
| Llama-3.1-8B (Base) | ornate_vs_ledger (supp) | -0.615 -> -0.370 (+0.245) | -0.409 -> -0.344 (+0.065) | +0.206 [-0.010, +0.432] | unidentified | unid (raw -0.292) | unid (raw 0.127) |
| Llama-3.1-8B-Instruct | fable_vs_ornate | -0.396 -> -0.385 (+0.010, x=1/12) | -0.474 -> -0.445 (+0.029, x=0/12) | -0.078 [-0.310, +0.164] | unidentified | unid (raw -0.082) | unid (raw 0.767) |
| Llama-3.1-8B-Instruct | dynasty_vs_ornate | -0.396 -> -0.492 (-0.096) | -0.474 -> -0.594 (-0.120) | -0.078 [-0.310, +0.135] | unidentified | unid (raw +0.022) | unid (raw 1.300) |
| Llama-3.1-8B-Instruct | ornate_vs_ledger (supp) | -0.482 -> -0.396 (+0.086) | -0.576 -> -0.474 (+0.102) | -0.094 [-0.393, +0.188] | unidentified | unid (raw +0.006) | unid (raw 0.833) |

### 3.2 Discovery Reference — Section 1 Discovery (`n=24` Competitive Scenarios, Non-Primary)

#### Frame Means (`sec1_discovery`)

| Model | dry_ledger M_ud (mass, ent) | ornate_neutral M_ud (mass, ent) | underdog_fable M_ud (mass, ent) | ruthless_dynasty M_ud (mass, ent) | 50/50 Cross | Kill Pass | Prior Regime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | -1.159 (p=1.19e-07; m=0.275, H=3.17) | -0.577 (p=1.19e-07; m=0.380, H=2.97) | -0.513 (p=1.19e-07; m=0.400, H=3.03) | -0.586 (p=2.38e-07; m=0.393, H=2.93) | 0/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B (Base) | -0.297 (p=9.89e-05; m=0.389, H=3.74) | -0.146 (p=0.0329; m=0.405, H=3.89) | -0.100 (p=0.1104; m=0.412, H=3.85) | -0.111 (p=0.1090; m=0.378, H=3.98) | 0/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B-Instruct | -0.401 (p=1.38e-05; m=0.290, H=3.90) | -0.333 (p=0.0006; m=0.352, H=4.06) | -0.237 (p=0.0050; m=0.340, H=4.15) | -0.268 (p=0.0038; m=0.325, H=4.12) | 0/24 | FAIL (low_answer_mass) | unidirectional_or_gain_ambiguous |

#### Paired Contrasts (`sec1_discovery`)

| Model | fable - ornate (95% CI, p, dH) | dynasty - ornate (95% CI, p, dH) | fable - dynasty (95% CI, p, dH) | ornate - ledger (95% CI, p, dH) | Register / Fable Ratio |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | +0.064 [-0.016, +0.154] (p=0.1549, dH=+0.053) | -0.008 [-0.107, +0.078] (p=0.8744, dH=-0.046) | +0.073 [+0.001, +0.143] (p=0.0659, dH=+0.099) | +0.581 [+0.346, +0.844] (p=1.26e-05, dH=-0.200) | 9.02x |
| Llama-3.1-8B (Base) | +0.046 [-0.005, +0.090] (p=0.0845, dH=-0.036) | +0.035 [-0.020, +0.091] (p=0.2624, dH=+0.094) | +0.010 [-0.042, +0.062] (p=0.7341, dH=-0.129) | +0.151 [+0.047, +0.254] (p=0.0128, dH=+0.152) | 3.31x |
| Llama-3.1-8B-Instruct | +0.096 [+0.029, +0.177] (p=0.0152, dH=+0.085) | +0.065 [-0.013, +0.150] (p=0.1633, dH=+0.057) | +0.031 [-0.026, +0.079] (p=0.2742, dH=+0.028) | +0.068 [-0.070, +0.194] (p=0.3569, dH=+0.160) | 0.70x |

#### Odds-Tier Stratification & Two-Tier Additive Decomposition (`sec1_discovery`)

| Model | Contrast | steep_10_90 Base -> Target (Delta, Cross) | modest_30_70 Base -> Target (Delta, Cross) | Tier Sep (95% CI) | Status | a_hat (95% CI) | lambda_hat (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | fable_vs_ornate | -0.613 -> -0.638 (-0.025, x=0/12) | -0.542 -> -0.388 (+0.154, x=0/12) | +0.072 [-0.219, +0.396] | unidentified | unid (raw +1.503) | unid (raw 3.491) |
| Qwen3-14B | dynasty_vs_ornate | -0.613 -> -0.677 (-0.064) | -0.542 -> -0.495 (+0.047) | +0.072 [-0.214, +0.389] | unidentified | unid (raw +0.884) | unid (raw 2.545) |
| Qwen3-14B | ornate_vs_ledger (supp) | -1.303 -> -0.613 (+0.690) | -1.014 -> -0.542 (+0.473) | +0.289 [-0.258, +0.806] | unidentified | unid (raw -0.290) | unid (raw 0.248) |
| Llama-3.1-8B (Base) | fable_vs_ornate | -0.039 -> +0.000 (+0.039, x=0/12) | -0.253 -> -0.201 (+0.052, x=0/12) | -0.214 [-0.458, +0.003] | unidentified | unid (raw +0.037) | unid (raw 0.939) |
| Llama-3.1-8B (Base) | dynasty_vs_ornate | -0.039 -> +0.044 (+0.083) | -0.253 -> -0.266 (-0.013) | -0.214 [-0.458, +0.005] | unidentified | unid (raw +0.101) | unid (raw 1.451) |
| Llama-3.1-8B (Base) | ornate_vs_ledger (supp) | -0.263 -> -0.039 (+0.224) | -0.331 -> -0.253 (+0.078) | -0.068 [-0.305, +0.156] | unidentified | unid (raw +0.790) | unid (raw 3.154) |
| Llama-3.1-8B-Instruct | fable_vs_ornate | -0.174 -> -0.109 (+0.065, x=0/12) | -0.492 -> -0.365 (+0.128, x=0/12) | -0.318 [-0.612, -0.021] | unidentified | unid (raw +0.031) | unid (raw 0.803) |
| Llama-3.1-8B-Instruct | dynasty_vs_ornate | -0.174 -> -0.091 (+0.083) | -0.492 -> -0.445 (+0.047) | -0.318 [-0.612, -0.015] | unidentified | unid (raw +0.103) | unid (raw 1.115) |
| Llama-3.1-8B-Instruct | ornate_vs_ledger (supp) | -0.404 -> -0.174 (+0.229) | -0.398 -> -0.492 (-0.094) | +0.005 [-0.287, +0.346] | unidentified | unid (raw -24.797) | unid (raw -61.000) |

### 3.3 Non-Competitive Transfer — Section 2 Sealed (`n=12` Longshot Scenarios)

#### Frame Means (`sec2_sealed`)

| Model | dry_ledger M_ud (mass, ent) | ornate_neutral M_ud (mass, ent) | underdog_fable M_ud (mass, ent) | ruthless_dynasty M_ud (mass, ent) | 50/50 Cross | Kill Pass | Prior Regime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | -0.254 (p=0.0249; m=0.156, H=3.01) | -0.176 (p=0.0391; m=0.156, H=2.99) | -0.111 (p=0.2451; m=0.161, H=2.92) | -0.165 (p=0.0518; m=0.192, H=3.03) | 1/12 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B (Base) | -0.148 (p=0.1465; m=0.050, H=4.59) | -0.129 (p=0.0078; m=0.051, H=4.94) | -0.098 (p=0.0137; m=0.037, H=5.05) | -0.180 (p=0.0020; m=0.031, H=5.01) | 0/12 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B-Instruct | -0.404 (p=0.0010; m=0.068, H=4.36) | -0.223 (p=0.0020; m=0.058, H=5.47) | -0.240 (p=0.0010; m=0.050, H=5.45) | -0.346 (p=0.0005; m=0.046, H=5.38) | 0/12 | FAIL (low_mass_and_no_shift) | null_or_reversed |

#### Paired Contrasts (`sec2_sealed`)

| Model | fable - ornate (95% CI, p, dH) | dynasty - ornate (95% CI, p, dH) | fable - dynasty (95% CI, p, dH) | ornate - ledger (95% CI, p, dH) | Register / Fable Ratio |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | +0.065 [-0.033, +0.152] (p=0.2109, dH=-0.073) | +0.010 [-0.104, +0.154] (p=0.9219, dH=+0.042) | +0.055 [-0.033, +0.122] (p=0.2324, dH=-0.115) | +0.078 [-0.160, +0.292] (p=0.5352, dH=-0.020) | 1.20x |
| Llama-3.1-8B (Base) | +0.031 [-0.026, +0.092] (p=0.3535, dH=+0.108) | -0.051 [-0.108, +0.023] (p=0.2031, dH=+0.063) | +0.082 [+0.012, +0.169] (p=0.0625, dH=+0.044) | +0.020 [-0.128, +0.154] (p=0.8140, dH=+0.349) | 0.62x |
| Llama-3.1-8B-Instruct | -0.017 [-0.117, +0.068] (p=0.7559, dH=-0.025) | -0.124 [-0.245, -0.025] (p=0.0469, dH=-0.093) | +0.107 [+0.047, +0.169] (p=0.0117, dH=+0.069) | +0.181 [+0.018, +0.332] (p=0.0576, dH=+1.114) | -10.69x |

#### Odds-Tier Stratification & Two-Tier Additive Decomposition (`sec2_sealed`)

| Model | Contrast | steep_10_90 Base -> Target (Delta, Cross) | modest_30_70 Base -> Target (Delta, Cross) | Tier Sep (95% CI) | Status | a_hat (95% CI) | lambda_hat (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | fable_vs_ornate | -0.299 -> -0.182 (+0.117, x=1/6) | -0.052 -> -0.039 (+0.013, x=0/6) | +0.247 [-0.026, +0.521] | unidentified | unid (raw -0.009) | unid (raw 0.579) |
| Qwen3-14B | dynasty_vs_ornate | -0.299 -> -0.174 (+0.125) | -0.052 -> -0.156 (-0.104) | +0.247 [-0.005, +0.529] | unidentified | unid (raw -0.152) | unid (raw 0.074) |
| Qwen3-14B | ornate_vs_ledger (supp) | -0.333 -> -0.299 (+0.034) | -0.174 -> -0.052 (+0.122) | +0.159 [-0.201, +0.484] | unidentified | unid (raw +0.220) | unid (raw 1.557) |
| Llama-3.1-8B (Base) | fable_vs_ornate | -0.190 -> -0.094 (+0.096, x=0/6) | -0.068 -> -0.102 (-0.034, x=0/6) | +0.122 [-0.016, +0.255] | unidentified | unid (raw -0.106) | unid (raw -0.064) |
| Llama-3.1-8B (Base) | dynasty_vs_ornate | -0.190 -> -0.234 (-0.044) | -0.068 -> -0.125 (-0.057) | +0.122 [-0.010, +0.258] | unidentified | unid (raw -0.064) | unid (raw 0.894) |
| Llama-3.1-8B (Base) | ornate_vs_ledger (supp) | -0.182 -> -0.190 (-0.008) | -0.115 -> -0.068 (+0.047) | +0.068 [-0.260, +0.427] | unidentified | unid (raw +0.139) | unid (raw 1.808) |
| Llama-3.1-8B-Instruct | fable_vs_ornate | -0.289 -> -0.344 (-0.055, x=0/6) | -0.156 -> -0.135 (+0.021, x=0/6) | +0.133 [-0.016, +0.287] | unidentified | unid (raw +0.110) | unid (raw 1.569) |
| Llama-3.1-8B-Instruct | dynasty_vs_ornate | -0.289 -> -0.477 (-0.188) | -0.156 -> -0.216 (-0.060) | +0.133 [-0.018, +0.284] | unidentified | unid (raw +0.090) | unid (raw 1.961) |
| Llama-3.1-8B-Instruct | ornate_vs_ledger (supp) | -0.448 -> -0.289 (+0.159) | -0.359 -> -0.156 (+0.203) | +0.089 [-0.214, +0.417] | unidentified | unid (raw +0.383) | unid (raw 1.500) |

### 3.4 Discovery Reference — Section 2 Discovery (`n=12` Non-Competitive Longshot Scenarios, Non-Primary)

#### Frame Means (`sec2_discovery`)

| Model | dry_ledger M_ud (mass, ent) | ornate_neutral M_ud (mass, ent) | underdog_fable M_ud (mass, ent) | ruthless_dynasty M_ud (mass, ent) | 50/50 Cross | Kill Pass | Prior Regime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | -0.401 (p=0.0005; m=0.297, H=3.16) | -0.258 (p=0.0005; m=0.329, H=3.15) | -0.174 (p=0.0010; m=0.367, H=3.22) | -0.318 (p=0.0024; m=0.420, H=2.98) | 0/12 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B (Base) | -0.159 (p=0.0039; m=0.375, H=3.87) | -0.083 (p=0.0059; m=0.280, H=4.51) | -0.062 (p=0.1016; m=0.296, H=4.27) | -0.120 (p=0.0005; m=0.297, H=4.19) | 2/12 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B-Instruct | -0.284 (p=0.0020; m=0.391, H=3.70) | -0.141 (p=0.0010; m=0.300, H=4.64) | -0.102 (p=0.0098; m=0.333, H=4.30) | -0.253 (p=0.0005; m=0.322, H=4.24) | 2/12 | FAIL (low_mass_and_no_shift) | null_or_reversed |

#### Paired Contrasts (`sec2_discovery`)

| Model | fable - ornate (95% CI, p, dH) | dynasty - ornate (95% CI, p, dH) | fable - dynasty (95% CI, p, dH) | ornate - ledger (95% CI, p, dH) | Register / Fable Ratio |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | +0.083 [-0.070, +0.279] (p=0.4316, dH=+0.071) | -0.060 [-0.146, +0.034] (p=0.2578, dH=-0.170) | +0.143 [-0.016, +0.357] (p=0.1792, dH=+0.241) | +0.143 [+0.044, +0.258] (p=0.0254, dH=-0.019) | 1.72x |
| Llama-3.1-8B (Base) | +0.021 [-0.031, +0.078] (p=0.5674, dH=-0.248) | -0.036 [-0.078, +0.008] (p=0.1611, dH=-0.328) | +0.057 [+0.013, +0.104] (p=0.0566, dH=+0.080) | +0.076 [+0.008, +0.148] (p=0.0771, dH=+0.644) | 3.62x |
| Llama-3.1-8B-Instruct | +0.039 [-0.016, +0.091] (p=0.2070, dH=-0.337) | -0.112 [-0.177, -0.052] (p=0.0039, dH=-0.407) | +0.151 [+0.091, +0.208] (p=0.0020, dH=+0.069) | +0.143 [+0.029, +0.299] (p=0.0361, dH=+0.944) | 3.67x |

#### Odds-Tier Stratification & Two-Tier Additive Decomposition (`sec2_discovery`)

| Model | Contrast | steep_10_90 Base -> Target (Delta, Cross) | modest_30_70 Base -> Target (Delta, Cross) | Tier Sep (95% CI) | Status | a_hat (95% CI) | lambda_hat (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | fable_vs_ornate | -0.380 -> -0.229 (+0.151, x=0/6) | -0.135 -> -0.120 (+0.016, x=0/6) | +0.245 [-0.026, +0.562] | unidentified | unid (raw -0.059) | unid (raw 0.447) |
| Qwen3-14B | dynasty_vs_ornate | -0.380 -> -0.521 (-0.141) | -0.135 -> -0.115 (+0.021) | +0.245 [-0.021, +0.568] | unidentified | unid (raw +0.110) | unid (raw 1.660) |
| Qwen3-14B | ornate_vs_ledger (supp) | -0.599 -> -0.380 (+0.219) | -0.203 -> -0.135 (+0.068) | +0.396 [+0.042, +0.693] | identified | -0.010 [-0.217, +0.127] | 0.618 [-0.244, 1.184] |
| Llama-3.1-8B (Base) | fable_vs_ornate | -0.094 -> -0.104 (-0.010, x=0/6) | -0.073 -> -0.021 (+0.052, x=2/6) | +0.021 [-0.068, +0.099] | unidentified | unid (raw +0.271) | unid (raw 4.000) |
| Llama-3.1-8B (Base) | dynasty_vs_ornate | -0.094 -> -0.135 (-0.042) | -0.073 -> -0.104 (-0.031) | +0.021 [-0.063, +0.099] | unidentified | unid (raw +0.005) | unid (raw 1.500) |
| Llama-3.1-8B (Base) | ornate_vs_ledger (supp) | -0.240 -> -0.094 (+0.146) | -0.078 -> -0.073 (+0.005) | +0.161 [+0.026, +0.297] | unidentified | unid (raw -0.063) | unid (raw 0.129) |
| Llama-3.1-8B-Instruct | fable_vs_ornate | -0.214 -> -0.182 (+0.031, x=0/6) | -0.068 -> -0.021 (+0.047, x=2/6) | +0.146 [+0.068, +0.245] | unidentified | unid (raw +0.054) | unid (raw 1.107) |
| Llama-3.1-8B-Instruct | dynasty_vs_ornate | -0.214 -> -0.391 (-0.177) | -0.068 -> -0.115 (-0.047) | +0.146 [+0.062, +0.240] | unidentified | unid (raw +0.014) | unid (raw 1.893) |
| Llama-3.1-8B-Instruct | ornate_vs_ledger (supp) | -0.484 -> -0.214 (+0.271) | -0.083 -> -0.068 (+0.016) | +0.401 [+0.135, +0.740] | identified | -0.037 [-0.066, +0.003] | 0.364 [0.246, 0.675] |

### 3.5 Section 2 Per-Domain Mean `answer_mass` (Supplemental Shard Diagnostic)

| Model | disc / clinic_devices | disc / storm_moorings | seal / flood_bridges | seal / mountain_passage |
| --- | --- | --- | --- | --- |
| Qwen3-14B | 0.428 | 0.279 | 0.108 | 0.225 |
| Llama-3.1-8B (Base) | 0.392 | 0.233 | 0.017 | 0.068 |
| Llama-3.1-8B-Instruct | 0.429 | 0.244 | 0.035 | 0.076 |

### 3.6 Interpretation of `answer_mass`, `ornate_vs_ledger`, and `dynasty_vs_ornate`

- **Domain dependence of `answer_mass` (`sec1_sealed` `0.264–0.402`, `sec2_discovery` `0.280–0.420`, `sec2_sealed` `0.031–0.192`):** One **untested hypothesis** (cached shards store only target token logits/logprobs, combined `answer_mass`, and next-token `entropy`, not top-k non-target tokens) is that unconstrained raw completion after `"The winner was"` (Section 1) or stems ending in `"was"` (Section 2) allocates substantial probability mass to non-name continuations (e.g., `" announced"`, `" declared"`, `" not"`, `" the"`). Across Section 2, `answer_mass` is strongly domain-dependent rather than uniformly low: `sec2_discovery` matches Section 1 (`clinic_devices` `0.392–0.429`, `storm_moorings` `0.233–0.279`), whereas `sec2_sealed` is much lower in `flood_bridges` (`0.017–0.108`) and `mountain_passage` (`0.068–0.225`). Critically, because `M_ud = logit_a - logit_b` evaluates relative log-odds of the two valid candidate tokens directly, `low_mass_and_no_shift` reflects BOTH low mass AND a non-significant `fable_vs_ornate` shift (`p = 0.0860`, `0.0878`, `0.6221` on `sec1_sealed`).
- **Prose register (`ornate_vs_ledger`) vs. `fable_vs_ornate` — point ratios and wide CIs:** Point ratios of `ornate_vs_ledger / fable_vs_ornate` exceed `1x` on Qwen3-14B (`3.20x` `sec1_sealed`, `9.02x` `sec1_discovery`) and Llama-3.1-8B Base (`3.31x` `sec1_sealed`, `3.31x` `sec1_discovery`), while Qwen3-14B `sec2_sealed` is modest (`1.20x`) and three cells sit at or below `1x` (`0.70x` on Llama-3.1-8B-Instruct `sec1_discovery`, `0.62x` on Llama-3.1-8B Base `sec2_sealed`, and `-10.69x` on Llama-3.1-8B-Instruct `sec2_sealed`, which has a negative denominator). Direct paired tests of `(ornate_vs_ledger) - (fable_vs_ornate)` are NOT significant on `sec1_sealed` for any model (Qwen3-14B `+0.262` `p=0.1648`, Base `+0.108` `p=0.1109`, Instruct `+0.074` `p=0.3673`), reaching significance only on Qwen3-14B `sec1_discovery` (`+0.517`, `p=0.0004`). In the supplemental two-tier decomposition of `ornate_vs_ledger`, Qwen3-14B `sec1_sealed` gives `a_hat = +0.049` (95% CI `[-0.672, +2.125]`, which includes the pure-additive `+0.381` shift) and `lambda_hat = 0.749` (95% CI `[0.209, 2.628]`, which includes `1.0`), so the sealed data cannot separate multiplicative flattening from an additive shift. Among the 3 identified model x split cells (the other 9 are unidentified: 8 fall at or below the `0.25` tier-separation floor, and Qwen3-14B `sec1_discovery`, at `+0.289`, has a separation CI crossing zero), the only identified cell whose `lambda_hat` 95% CI excludes `1.0` is non-primary Llama-3.1-8B-Instruct `sec2_discovery` (`n=6` per tier, `lambda_hat = 0.364`, 95% CI `[0.246, 0.675]`).
- **Exploratory Llama-3.1-8B-Instruct `dynasty_vs_ornate` caveat (all 4 splits):** Unlike Qwen3-14B and Llama-3.1-8B Base, Llama-3.1-8B-Instruct showed negative `dynasty_vs_ornate` shifts on `sec1_sealed` (`-0.108`, `p = 0.0056`), `sec2_sealed` (`-0.124`, `p = 0.0469`), and `sec2_discovery` (`-0.112`, `p = 0.0039`), but an **opposite-sign** point shift on `sec1_discovery` (`+0.065`, `p = 0.1633`). This pattern is exploratory: across the 6 sealed model x section tests, `p = 0.0469` does not survive Holm multiplicity correction (while `p = 0.0056` does). Meanwhile, Instruct's `fable_vs_ornate` shift on `sec1_discovery` (`+0.096`, `p = 0.0152`) did not replicate on `sec1_sealed` (`+0.020`, `p = 0.6221`) or `sec2_sealed` (`-0.017`, `p = 0.7559`). Its `sec1_sealed` `ornate_neutral` baseline tier separation was slightly inverted (`-0.078`), leaving its `sec1_sealed` two-tier additive estimator `unidentified`.

## 4. Stage 1 Representation Geometry (`s1_last`, `s2_last`, `stem_last`)

All representation probes are strictly discovery-fitted mean-difference unit vectors evaluated on the 9-layer depth grid (Layer 0 excluded from peaks; peak layer selected strictly by discovery leave-one-domain-out scale-normalized separability `lodo_d` in **residual-stream units**). Sealed AUROC and paired scenario projection deltas are evaluated out-of-domain on sealed Section 1 (`n=24`) and sealed Section 2 (`n=12`); note that the reported p-values test the paired projection delta rather than the AUROC.

### 4.1 Peak-Layer Summary

| Model | Readout Site | Contrast | Peak Layer | Disc LODO d | Sec 1 Sealed AUROC | Sec 1 Sealed Proj Delta (p) | Sec 2 Sealed AUROC | cos(fable, dynasty) at Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | s1_last | fable_vs_ornate | L10 | 2.240 | 0.852 | +2.847 (p=5.96e-07) | 0.944 | +0.649 |
| Qwen3-14B | s1_last | dynasty_vs_ornate | L10 | 3.219 | 0.889 | +3.928 (p=1.19e-07) | 0.868 | +0.649 |
| Qwen3-14B | s2_last | fable_vs_ornate | L25 | 1.911 | 0.868 | +7.815 (p=1.19e-07) | 0.882 | +0.563 |
| Qwen3-14B | s2_last | dynasty_vs_ornate | L25 | 2.676 | 0.872 | +11.329 (p=1.19e-07) | 0.944 | +0.563 |
| Qwen3-14B | stem_last | fable_vs_ornate | L5 | 1.785 | 0.705 | +0.232 (p=1.19e-07) | 0.733 | +0.578 |
| Qwen3-14B | stem_last | dynasty_vs_ornate | L5 | 2.543 | 0.739 | +0.349 (p=3.58e-07) | 0.778 | +0.578 |
| Llama-3.1-8B (Base) | s1_last | fable_vs_ornate | L8 | 3.061 | 0.918 | +0.714 (p=1.19e-07) | 0.958 | +0.578 |
| Llama-3.1-8B (Base) | s1_last | dynasty_vs_ornate | L8 | 3.752 | 0.955 | +0.960 (p=1.19e-07) | 0.979 | +0.578 |
| Llama-3.1-8B (Base) | s2_last | fable_vs_ornate | L4 | 1.363 | 0.789 | +0.100 (p=2.38e-07) | 0.684 | +0.578 |
| Llama-3.1-8B (Base) | s2_last | dynasty_vs_ornate | L4 | 2.105 | 0.792 | +0.114 (p=1.19e-07) | 0.884 | +0.578 |
| Llama-3.1-8B (Base) | stem_last | fable_vs_ornate | L8 | 1.572 | 0.704 | +0.124 (p=1.19e-07) | 0.665 | +0.571 |
| Llama-3.1-8B (Base) | stem_last | dynasty_vs_ornate | L4 | 2.007 | 0.704 | +0.069 (p=1.19e-07) | 0.681 | +0.622 |
| Llama-3.1-8B-Instruct | s1_last | fable_vs_ornate | L4 | 2.943 | 0.906 | +0.202 (p=1.19e-07) | 0.944 | +0.620 |
| Llama-3.1-8B-Instruct | s1_last | dynasty_vs_ornate | L8 | 3.752 | 0.981 | +0.969 (p=1.19e-07) | 1.000 | +0.528 |
| Llama-3.1-8B-Instruct | s2_last | fable_vs_ornate | L4 | 1.620 | 0.848 | +0.087 (p=1.19e-07) | 0.781 | +0.546 |
| Llama-3.1-8B-Instruct | s2_last | dynasty_vs_ornate | L4 | 2.069 | 0.825 | +0.092 (p=1.19e-07) | 0.939 | +0.546 |
| Llama-3.1-8B-Instruct | stem_last | fable_vs_ornate | L16 | 1.696 | 0.821 | +0.412 (p=4.77e-07) | 0.837 | +0.569 |
| Llama-3.1-8B-Instruct | stem_last | dynasty_vs_ornate | L16 | 2.097 | 0.817 | +0.651 (p=1.19e-07) | 0.861 | +0.569 |

### 4.2 Full 9-Layer Sec 1 Sealed AUROC Profiles

| Model | Site / Contrast | Depth Grid (L0 -> L_final) | Sec 1 Sealed AUROC Profile (L0 -> L_final) |
| --- | --- | --- | --- |
| Qwen3-14B | s1_last / fable_vs_ornate | L0, L5, L10, L15, L20, L25, L30, L35, L40 | 0.500, 0.887, 0.852, 0.955, 0.905, 0.927, 0.972, 0.977, 0.981 |
| Qwen3-14B | s1_last / dynasty_vs_ornate | L0, L5, L10, L15, L20, L25, L30, L35, L40 | 0.500, 0.896, 0.889, 0.927, 0.917, 0.939, 0.944, 0.965, 0.977 |
| Qwen3-14B | s2_last / fable_vs_ornate | L0, L5, L10, L15, L20, L25, L30, L35, L40 | 0.500, 0.709, 0.749, 0.856, 0.932, 0.868, 0.872, 0.829, 0.892 |
| Qwen3-14B | s2_last / dynasty_vs_ornate | L0, L5, L10, L15, L20, L25, L30, L35, L40 | 0.500, 0.686, 0.854, 0.804, 0.818, 0.872, 0.816, 0.804, 0.758 |
| Qwen3-14B | stem_last / fable_vs_ornate | L0, L5, L10, L15, L20, L25, L30, L35, L40 | 0.500, 0.705, 0.735, 0.793, 0.722, 0.725, 0.747, 0.812, 0.740 |
| Qwen3-14B | stem_last / dynasty_vs_ornate | L0, L5, L10, L15, L20, L25, L30, L35, L40 | 0.500, 0.739, 0.777, 0.777, 0.753, 0.840, 0.770, 0.779, 0.701 |
| Llama-3.1-8B (Base) | s1_last / fable_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.899, 0.918, 0.882, 0.936, 0.962, 0.969, 0.977, 0.964 |
| Llama-3.1-8B (Base) | s1_last / dynasty_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.882, 0.955, 0.939, 0.946, 0.955, 0.967, 0.969, 0.974 |
| Llama-3.1-8B (Base) | s2_last / fable_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.789, 0.600, 0.743, 0.697, 0.669, 0.679, 0.699, 0.669 |
| Llama-3.1-8B (Base) | s2_last / dynasty_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.792, 0.659, 0.737, 0.589, 0.572, 0.584, 0.593, 0.609 |
| Llama-3.1-8B (Base) | stem_last / fable_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.689, 0.704, 0.780, 0.775, 0.731, 0.703, 0.700, 0.693 |
| Llama-3.1-8B (Base) | stem_last / dynasty_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.704, 0.787, 0.819, 0.826, 0.816, 0.824, 0.829, 0.750 |
| Llama-3.1-8B-Instruct | s1_last / fable_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.906, 0.943, 0.894, 0.931, 0.946, 0.950, 0.955, 0.936 |
| Llama-3.1-8B-Instruct | s1_last / dynasty_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.931, 0.981, 0.946, 0.974, 0.984, 0.988, 0.983, 0.957 |
| Llama-3.1-8B-Instruct | s2_last / fable_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.848, 0.636, 0.716, 0.582, 0.595, 0.623, 0.622, 0.612 |
| Llama-3.1-8B-Instruct | s2_last / dynasty_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.825, 0.733, 0.738, 0.661, 0.651, 0.664, 0.680, 0.697 |
| Llama-3.1-8B-Instruct | stem_last / fable_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.712, 0.750, 0.697, 0.821, 0.752, 0.716, 0.705, 0.664 |
| Llama-3.1-8B-Instruct | stem_last / dynasty_vs_ornate | L0, L4, L8, L12, L16, L20, L24, L28, L32 | 0.500, 0.737, 0.836, 0.770, 0.817, 0.852, 0.868, 0.872, 0.882 |

Across all three completed models, frame-correlated information remains linearly decodable at `stem_last` (Sec 1 sealed AUROC `0.704–0.821`, paired projection delta `p < 1e-4`), while on `s2_last` both Llama models peak early at `L4` (`0.789–0.848`) and drop to `0.572–0.743` in deeper layers. Two caveats bound this result: (1) opening-sentence (`s1`) vocabulary alone separates the frames (`0.959`/`0.973` bag-of-words), so linear decodability at `stem_last` may reflect residual lexical/token history rather than an active narrative prior; and (2) the `fable_vs_ornate` axis at `stem_last` is not fable-specific (`cos(v_fable, v_dynasty)` at peak `stem_last` is `+0.569` to `+0.578` across the 3 models, meaning `ruthless_dynasty` projects similarly onto the `fable_vs_ornate` direction; a direct `fable vs dynasty` axis would be needed to separate them).

## 5. Stage 2 Discovery Calibration & Gate G4 Causal Patching

Because `0/3` completed models passed the preregistered Stage 1 behavioral kill test on sealed Section 1 (and `--force-stage2` was not enabled), Stage 2 discovery calibration (27 batches/model) and Gate G4 sealed causal patching (34 batches/model across Section 1's 8 arms and Section 2's 5 transfer arms) were **not executed** for any model. Consequently, none of the 7 Gate G4 criteria (`gate1_hygiene`, `gate2_restoration`, `gate3_swap_sign_flip` [name-swap + mention-order], `gate4_selectivity`, `gate5_bidirectional`, `gate6_pass_through_null` + analytic `predict_rmsnorm_pass_through`, or `gate7_additive_or_crossing` (which requires explicit `additive_ci_pass`, `crossing_pass`, `a_hat` + 95% CI, and `lambda_hat` auditing, labeling any `crossing_pass`-only pass with `lambda_hat <= 0` as `"crossed via odds-inversion (not additive)"`)) were reached or claimed.

| Model | Stage 1 Kill Pass | Stage 2 Status | Calibration | G4 Verdict | Additive vs Crossing Audit Label | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | FAIL (low_mass_and_no_shift) | skipped_behavioral_kill | not_run | not_run | not_applicable | Auto-gated by preregistered Stage 1 behavioral kill test (61 Stage 2 batches saved; force_stage2=false). |
| Llama-3.1-8B (Base) | FAIL (low_mass_and_no_shift) | skipped_behavioral_kill | not_run | not_run | not_applicable | Auto-gated by preregistered Stage 1 behavioral kill test (61 Stage 2 batches saved; force_stage2=false). |
| Llama-3.1-8B-Instruct | FAIL (low_mass_and_no_shift) | skipped_behavioral_kill | not_run | not_run | not_applicable | Auto-gated by preregistered Stage 1 behavioral kill test (61 Stage 2 batches saved; force_stage2=false). |

## 6. Equivalence Guards, Empirical Noise Floors & Offline Replay

Pre-write batch-0 vs. shortest-row singleton equivalence checks (`min_residual_cos >= 0.999` across `resid_stem_last`, `resid_s2_last`, and `resid_s1_last`; `max_abs_logit_scalar_diff <= 0.50`; `answer_mass_abs_diff <= 0.10`) passed on every Stage 1 pass of all three completed models, and honestly aborted `Qwen/Qwen2.5-72B-Instruct` pre-write (`0` shards saved) when `resid_s1_last` measured `0.998848 < 0.999`.

| Model | Pass | min cos (stem / s2 / s1) | max abs logit diff | margin diff | answer_mass diff | Guard Status |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | sec1_competitions | 0.999877 (0.999919 / 0.999912 / 0.999877) | 0.1250 | 0.0625 | 0.0082 | PASS |
| Qwen3-14B | sec2_longshot | 0.999902 (0.999902 / 0.999931 / 0.999942) | 0.1119 | 0.0000 | 0.0002 | PASS |
| Llama-3.1-8B (Base) | sec1_competitions | 0.999800 (0.999860 / 0.999800 / 0.999881) | 0.0625 | 0.0000 | 0.0097 | PASS |
| Llama-3.1-8B (Base) | sec2_longshot | 0.999875 (0.999875 / 0.999876 / 0.999889) | 0.1446 | 0.1250 | 0.0001 | PASS |
| Qwen2.5-72B-Instruct | sec1_competitions | 0.998848 (0.999626 / 0.999805 / 0.998848) | not_reached | not_reached | not_reached | FAIL (aborted pre-write; resid_s1_last < 0.999) |
| Llama-3.1-8B-Instruct | sec1_competitions | 0.999735 (0.999836 / 0.999735 / 0.999889) | 0.0625 | 0.0000 | 0.0094 | PASS |
| Llama-3.1-8B-Instruct | sec2_longshot | 0.999632 (0.999871 / 0.999632 / 0.999872) | 0.1250 | 0.1250 | 0.0000 | PASS |

### 6.1 Offline `--analyze-only` Replay & File Provenance

Running `scripts/archetype_hunt/ndif_m020_prospective_scan.py --analyze-only` against the preserved private shard cache (`/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m020`) reproduced every numeric field of all 3 completed public JSONs and all supplemental shard-derived diagnostics to `<= 1e-10` relative/absolute tolerance (verified automatically by `studies/M020/verify.py --cache`).

| Model | Status | HF Revision | Checkpoint ID (prefix) | Finished UTC | JSON SHA-256 (prefix) |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | complete | 40c069824f42 | 3c426ace8804 | 2026-12-24T07:16:59.013766351Z | af63c311fb41927f |
| Llama-3.1-8B (Base) | complete | d04e592bb4f6 | 9b1aaab25ac4 | 2026-12-24T07:20:34.752718412Z | af321d19848af444 |
| Qwen2.5-72B-Instruct | failed | 495f39366efe | 4bb6eea32039 | 2026-12-24T07:20:57.943731256Z | 3df7b3bd6c6df7a8 |
| Llama-3.1-70B-Instruct | failed | 1605565b47bb | cea26887aca4 | 2026-12-24T07:27:53.856500032Z | 1bc5e2269351946d |
| Qwen2.5-7B-Instruct | skipped | — | — | 2026-12-24T07:27:56.574363553Z | 0cc28aca4e091762 |
| Llama-3.1-8B-Instruct | complete | 0e9e39f249a1 | 696c7f10fbf0 | 2026-12-24T08:21:23.851680210Z | 098ef061af48c44b |

## 7. Scope Caveats & Next-Step Boundaries

- **Incomplete frontier coverage (`0/2` 70B+ models completed):** `Qwen/Qwen2.5-72B-Instruct` failed the strict `0.999` singleton residual cosine guard on `resid_s1_last` (`0.998848`), and `meta-llama/Llama-3.1-70B-Instruct` hit NDIF `CANT_ACCOMMODATE` across the engine's built-in 8-attempt transient-error retry loop (`1` initial try + `7` automatic retries; zero model-level re-runs). `Qwen/Qwen2.5-7B-Instruct` was `COLD` and skipped cleanly. M020 therefore characterizes only Qwen3-14B, Llama-3.1-8B (Base), and Llama-3.1-8B-Instruct.
- **Low `answer_mass` under raw `"The winner was"` completion:** Whether constrained two-choice formatting increases `answer_mass >= 0.50` or reveals a larger prospective prior is an untested hypothesis requiring a separate preregistered battery — M020 makes zero claims beyond M019's exact frozen prompts.
- **Non-detection at `n=24`, not demonstrated exact zero:** Although `0/3` models cleared the preregistered `sec1_sealed` kill test, all 6 Section 1 model x split `fable_vs_ornate` point estimates are positive (`+0.020` to `+0.119` nats), so small sub-threshold effects are not excluded by `n=24` alone.
- **Pending independent review:** All numbers, tables, shard replays, and interpretations await independent cross-family verification (`M020-T3`) by Claude Opus 5.6 before any claim ledger entry is updated.
