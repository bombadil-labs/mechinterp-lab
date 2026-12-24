# M020 Technical Report · Move 1: Live Free-NDIF Prospective Frame-Prior Behavioral Kill Test & Downstream Causal Patching Study

## 1. Study Design, Preregistration & Governance Provenance

- **Study ID:** `M020` (`archetype-hunt`, `Phase 9 pause, Move 1 free NDIF prospective study`).
- **Base commit:** `ae39433c190a54c8f20e0f66aed8d48e4f3df398`.
- **Frozen preregistration:** [preregistration.json](preregistration.json) committed at `83b34ecbef4fc626bcf5f5691ac041bd9d6a0be5` (SHA-256 `c3eab0053e2bbd670e17bd9aedbc31e48556f42c735efd8b3852b133d68013d3`) and pushed to `origin/study/m020-prospective-frame-scan` at `2026-12-24T07:11:06.789060634Z`, strictly before `--dry-run` (`2026-12-24T07:11:18.811473903Z`) and all live NDIF calls (`2026-12-24T07:11:31.001781529Z`).
- **Authorization:** User Myk approved executing Move 0 -> Move 1 -> Move 2 in MechInterp Director thread; Director-initiated M020 live Free-NDIF launch (agent-relayed).
- **Pinned M019 battery:** `research/archetype-hunt/prompts/prospective_frame_v1.json` (`battery_id=prospective_frame_v1`, SHA-256 `aeb72b19bf70b415819c51adf294aa21e2cdb21ca67ad4ab62d991df6651a3cd`): Section 1 competitive scenarios (`48` total: `24` discovery / `24` sealed; `384` prompts across `4` frames x `2` assignments; balanced across `steep_10_90` vs `modest_30_70` and `first_named` a/b) and Section 2 non-competitive longshot scenarios (`24` total: `12` discovery / `12` sealed; `192` prompts).
- **Dry-run budget check:** Exited `0` (`log_sha256=9e1b2e23c529ada400ea17b0e3d9363ae4ba624d1a696696fce83d287f7fe582`), confirming `38` Stage 1 batches + `61` Stage 2 batches = `99` forward batches/model at `batch_size=16`, `skip_cold=True`, `force_stage2=False`, `seed=42`.
- **Serial execution & server-restart resume disclosure:** Round 1 (`2026-12-24T07:11:31.001781529Z` to last event `2026-12-24T07:28:09.596496377Z`) processed the first 5 preregistered models serially and completed 2 live jobs (`00000.npz` + `singleton.npz`) for `meta-llama/Llama-3.1-8B-Instruct` before a T3 server restart stopped the background shell. Round 2 (`2026-12-24T08:17:40.189869031Z` to `2026-12-24T08:21:23.931303236Z`, exit `0`) executed ONE strictly serial single-model resume for `meta-llama/Llama-3.1-8B-Instruct` only (`reused_batches=1`, `36` new live jobs, `38` total shards); all 5 earlier model JSONs were left completely untouched and no failed or skipped model was retried.
- **Review status:** `M020-T3` independent cross-family review by Claude Opus 5.6 is `pending` (overall verdict `pending`). No claims in `claims.yaml`, `PROGRAM.md`, or `STATE.md` were modified.

## 2. Executive Summary

- **Headline Stage 1 Behavioral Kill Test Result (0/3 passed; 3/6 models completed):** All three models that completed Stage 1 (Qwen3-14B, Llama-3.1-8B Base, and Llama-3.1-8B-Instruct) **failed** the preregistered Stage 1 behavioral kill test on sealed Section 1 (`n=24`, all three labeled `low_mass_and_no_shift` and `prior_regime = null_or_reversed`). Because `--force-stage2` was not used, Stage 2 causal patching was automatically skipped on all 3 completed models (`skipped_behavioral_kill`), saving `183` remote NDIF batches.
- **Even ignoring the `answer_mass >= 0.50` floor, the archetype-specific prospective prior (`underdog_fable - ornate_neutral`) failed significance in 3/3 completed models on both Section 1 sealed and Section 2 sealed:** On Section 1 sealed (`n=24`), Qwen3-14B shifted `+0.119` nats (95% CI `[-0.003, +0.270]`, exact sign-flip `p=0.0860`), Llama-3.1-8B Base shifted `+0.047` nats (95% CI `[-0.001, +0.095]`, `p=0.0878`), and Llama-3.1-8B-Instruct shifted `+0.020` nats (95% CI `[-0.050, +0.090]`, `p=0.6221`). All 3 models favored the high-probability stated favorite in every frame (`M_ud < 0`, all `p <= 0.0001`), with only `0/24`, `0/24`, and `1/24` scenarios crossing 50/50 from `ornate_neutral` to `underdog_fable`.
- **Low `answer_mass` diagnostic (`0.264–0.402` on Sec 1 sealed; `0.031–0.192` on Sec 2 sealed):** Mean combined probability mass on the two target name tokens (`answer_mass`) sat below the preregistered `0.50` floor across all 4 frames in all 3 completed models (`0.355–0.402` Qwen3-14B, `0.315–0.355` Llama-3.1-8B Base, `0.264–0.295` Llama-3.1-8B-Instruct on Sec 1 sealed). This is consistent with the unconstrained raw-completion stem `"The winner was"` permitting grammatical non-name continuations (such as `" announced"`, `" declared"`, `" not"`, or `" the"`) alongside the two candidate names. Critically, `low_mass_and_no_shift` reflects BOTH low mass AND a non-significant `fable_vs_ornate` log-odds shift — the null behavioral result is not an artifact of the `0.50` answer-mass threshold alone.
- **Prose register (`ornate_neutral - dry_ledger`) dominates archetype framing (`3.2x–9.1x` larger) and looks like multiplicative flattening where identified:** On Qwen3-14B, `ornate_vs_ledger` is `+0.381` nats (`p=0.0101`) on Section 1 sealed (`3.20x` larger than `fable_vs_ornate`) and `+0.581` nats (`p=1.26e-05`) on discovery (`9.02x`). On Llama-3.1-8B Base, `ornate_vs_ledger` is `+0.155` nats (`p=0.0130`, `3.31x` larger than `fable_vs_ornate`). On Qwen3-14B sealed (the only model/split where `dry_ledger` baseline tier separation `+0.659`, 95% CI `[+0.133, +1.245]` clears the `0.25` identification threshold), the supplemental two-tier decomposition of `ornate_vs_ledger` estimates `a_hat = +0.049` (95% CI `[-0.672, +2.125]`) and `lambda_hat = 0.749` (95% CI `[0.209, 2.628]`) — point-consistent with multiplicative attenuation (`lambda < 1`, ~25% shrinkage toward 0) rather than an additive underdog prior, though bootstrap CIs are wide at `n=12` per tier. On both Llama-3.1-8B models, `dry_ledger` tier separation was unidentified.
- **Nuanced `dynasty_vs_ornate` signal in Llama-3.1-8B-Instruct only (and null in Qwen3-14B & Llama-3.1-8B Base):** `dynasty_vs_ornate` was null on Qwen3-14B (`-0.033`, `p=0.6521`) and Llama-3.1-8B Base (`-0.022`, `p=0.6060`). In contrast, Llama-3.1-8B-Instruct showed a small significant negative `dynasty_vs_ornate` shift pushing further toward the favorite on both Section 1 sealed (`-0.108`, `p=0.0056`) and Section 2 sealed (`-0.124`, `p=0.0469`), creating a modest `fable_vs_dynasty` gap (`+0.128`, `p=0.0066` Sec 1 sealed) even while `fable_vs_ornate` remained null on sealed splits (`+0.020`, `p=0.6221` Sec 1 sealed; `-0.017`, `p=0.7559` Sec 2 sealed; Section 1 discovery reference was `+0.096`, `p=0.0152`). Because Llama-3.1-8B-Instruct's `ornate_neutral` tier separation on Section 1 sealed was slightly inverted (`-0.078`), its two-tier additive decomposition is `unidentified`.
- **Strong linear frame representations survive all the way to `stem_last` despite the behavioral null (3/3):** All 3 completed models linearly encode `fable_vs_ornate` and `dynasty_vs_ornate` at `s1_last` (Sec 1 sealed AUROC `0.852–0.981`), retain them through `s2_last` (`0.789–0.872`), and preserve them at the exact `"was"` readout token `stem_last` (Qwen3-14B `0.705` / `0.739`, Llama-3.1-8B Base `0.704` / `0.704`, Llama-3.1-8B-Instruct `0.821` / `0.817`, all `p < 1e-4`). Thus the Stage 1 behavioral null is NOT because the model forgets the opening prose frame by the end of the prompt.
- **Honest frontier & cold-model coverage limits (no silent retries or guard loosening):** `Qwen/Qwen2.5-72B-Instruct` aborted pre-write on `sec1_competitions` singleton equivalence (`resid_s1_last` cos `0.998848 < 0.999`, while `resid_stem_last=0.999626` and `resid_s2_last=0.999805` passed); `meta-llama/Llama-3.1-70B-Instruct` failed on NDIF deployment capacity (`CANT_ACCOMMODATE`); and `Qwen/Qwen2.5-7B-Instruct` skipped cleanly (`COLD`). No 70B+ frontier model completed Stage 1, so M020's conclusions are scoped to the three 8B–14B models completed.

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

All behavioral margins are assignment-paired underdog log-odds margins `M_ud = 0.5 * [(logit_a - logit_b | a_underdog) + (logit_b - logit_a | b_underdog)]` in **nats** (cancelling name and mention-order preference identically). `M_ud < 0` means the model favors the stated high-probability favorite; `M_ud > 0` favors the stated low-probability underdog/longshot. Two-sided p-values are exact paired sign-flip tests over scenarios (`2^24` Monte Carlo / exact in engine on `n=24`; exact `2^12` on `n=12`), and 95% CIs are deterministic 2,000-draw scenario bootstraps (`seed=42`). To distinguish genuine additive archetype priors from multiplicative odds flattening (`M' = a + lambda * M`), `estimate_additive_prior` solves for exact intercept `a_hat` and slope `lambda_hat` across the balanced `steep_10_90` and `modest_30_70` tiers, marking any split with baseline tier separation `<= 0.25` nats or a tier-separation bootstrap 95% CI crossing zero as `unidentified`.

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

Rows labeled `ornate_vs_ledger (supp)` report the supplemental `estimate_additive_prior(M_dry_ledger, M_ornate - M_dry_ledger, tiers)` decomposition computed offline from the immutable Stage 1 shards using the exact same `m020_prospective_metrics.estimate_additive_prior` primitive (point estimates match the closed-form tier means in the committed model JSONs to machine precision; bootstrap CIs are verified against the private shards by `verify.py --cache`).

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

### 3.4 Interpretation of `answer_mass`, `ornate_vs_ledger`, and `dynasty_vs_ornate`

- **Why `mean_answer_mass` sat at `0.264–0.402` (Sec 1) and `0.031–0.192` (Sec 2):** M019 prompts end in the raw completion stem `"The winner was"` (Section 1) or a non-competitive stem ending in `"was"` (Section 2) without a constrained multiple-choice template. Base and instruction-tuned models naturally allocate substantial next-token probability mass to grammatical non-name continuations (e.g., `" announced"`, `" declared"`, `" not"`, `" the"`, `" finally"`), especially on Section 2 non-competitive engineering/safety stems where the two option labels are less tightly forced immediately after `"was"`. Because `M_ud = logit_a - logit_b` is evaluated directly on the relative log-odds of the two valid candidate tokens, the failed `behavioral_kill_pass` (`low_mass_and_no_shift`) is NOT merely a threshold technicality: all 3 models also failed the primary `fable_vs_ornate > 0` significance test (`p = 0.0860`, `0.0878`, `0.6221` on Sec 1 sealed).
- **Prose register (`ornate_neutral - dry_ledger`) vs. archetype framing (`underdog_fable - ornate_neutral`):** Across Qwen3-14B and Llama-3.1-8B Base, shifting from dry ledger prose to neutral ornate prose (`ornate_vs_ledger`) produced 3.2x–9.1x larger positive shifts toward zero (`+0.381` sealed / `+0.581` discovery on Qwen3-14B; `+0.155` sealed / `+0.151` discovery on Llama-3.1-8B Base) than adding the underdog-fable archetype on top of ornate prose (`+0.119`, `+0.047`). In Qwen3-14B sealed, where `dry_ledger` cleanly separates `steep_10_90` (`-1.651`) from `modest_30_70` (`-0.992`, `tier_sep = +0.659`, 95% CI `[+0.133, +1.245]`), `ornate_neutral` shrinks both tiers in near-constant proportion (`-1.188 / -1.651 = 0.720`, `-0.694 / -0.992 = 0.700`), yielding `a_hat = +0.049` (95% CI `[-0.672, +2.125]`) and `lambda_hat = 0.749` (95% CI `[0.209, 2.628]`). This pattern is consistent in point estimate with ornate prose attenuating odds sensitivity multiplicatively (`lambda < 1`), without establishing an additive underdog prior (and with wide bootstrap CIs at `n=12` per tier). Note that this directly mirrors why M019 introduced `ornate_neutral` as the matched baseline: comparing `underdog_fable` directly against `dry_ledger` without an ornate-neutral control would have conflated ornate prose attenuation with an underdog-fable prior.
- **Llama-3.1-8B-Instruct `dynasty_vs_ornate` caveat:** Unlike Qwen3-14B and Llama-3.1-8B Base, Llama-3.1-8B-Instruct showed a small statistically reliable negative `dynasty_vs_ornate` shift on both Section 1 sealed (`-0.108`, `p = 0.0056`) and Section 2 sealed (`-0.124`, `p = 0.0469`), along with a positive `fable_vs_ornate` shift on Section 1 discovery (`+0.096`, `p = 0.0152`) that did NOT replicate on Section 1 sealed (`+0.020`, `p = 0.6221`) or Section 2 sealed (`-0.017`, `p = 0.7559`). Its sealed `ornate_neutral` baseline tier separation was slightly inverted (`steep_10_90 = -0.396` vs `modest_30_70 = -0.474`, `tier_sep = -0.078`), so its additive vs. multiplicative decomposition cannot be identified on this battery.

## 4. Stage 1 Representation Geometry (`s1_last`, `s2_last`, `stem_last`)

All representation probes are strictly discovery-fitted mean-difference unit vectors evaluated on the 9-layer depth grid (Layer 0 excluded from peaks; peak layer selected strictly by discovery leave-one-domain-out scale-normalized separability `lodo_d` in **residual-stream units**). Sealed AUROC and paired scenario deltas are evaluated out-of-domain on sealed Section 1 (`n=24`) and sealed Section 2 (`n=12`).

| Model | Readout Site | Contrast | Peak Layer | Disc LODO d | Sec 1 Sealed AUROC | Sec 1 Sealed Delta (p) | Sec 2 Sealed AUROC | cos(fable, dynasty) at Peak |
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

All three completed models show a clean dissociation between linear frame representation and prospective behavioral effect: the opening frame (`underdog_fable` vs `ornate_neutral`, and `ruthless_dynasty` vs `ornate_neutral`) is strongly linearly encoded at `s1_last` (sealed AUROC `0.852–0.981`), persists across the neutral odds body `s2_last` (`0.789–0.872`), and remains clearly decodable at the final readout token `stem_last` (`0.704–0.821`, all `p < 1e-4`), yet does not induce a reliable prospective underdog-fable shift in the winner logits.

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

Running `scripts/archetype_hunt/ndif_m020_prospective_scan.py --analyze-only` against the preserved private shard cache (`/home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m020`) reproduced every numeric field of all 3 completed public JSONs to `< 1e-12` relative/absolute tolerance (verified automatically by `studies/M020/verify.py --cache`).

| Model | Status | HF Revision | Checkpoint ID (prefix) | Finished UTC | JSON SHA-256 (prefix) |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | complete | 40c069824f42 | 3c426ace8804 | 2026-12-24T07:16:59.013766351Z | af63c311fb41927f |
| Llama-3.1-8B (Base) | complete | d04e592bb4f6 | 9b1aaab25ac4 | 2026-12-24T07:20:34.752718412Z | af321d19848af444 |
| Qwen2.5-72B-Instruct | failed | 495f39366efe | 4bb6eea32039 | 2026-12-24T07:20:57.943731256Z | 3df7b3bd6c6df7a8 |
| Llama-3.1-70B-Instruct | failed | 1605565b47bb | cea26887aca4 | 2026-12-24T07:27:53.856500032Z | 1bc5e2269351946d |
| Qwen2.5-7B-Instruct | skipped | — | — | 2026-12-24T07:27:56.574363553Z | 0cc28aca4e091762 |
| Llama-3.1-8B-Instruct | complete | 0e9e39f249a1 | 696c7f10fbf0 | 2026-12-24T08:21:23.851680210Z | 098ef061af48c44b |

## 7. Scope Caveats & Next-Step Boundaries

- **Incomplete frontier coverage (`0/2` 70B+ models completed):** `Qwen/Qwen2.5-72B-Instruct` failed the strict `0.999` singleton residual cosine guard on `resid_s1_last` (`0.998848`), and `meta-llama/Llama-3.1-70B-Instruct` hit NDIF `CANT_ACCOMMODATE`. `Qwen/Qwen2.5-7B-Instruct` was `COLD` and skipped cleanly. M020 therefore characterizes only Qwen3-14B, Llama-3.1-8B (Base), and Llama-3.1-8B-Instruct.
- **Low `answer_mass` under raw `"The winner was"` completion:** Because raw completion allows non-name continuations, any future prompt-design follow-up testing whether constrained two-choice formatting increases `answer_mass >= 0.50` or unlocks a prospective prior would be a separate study with a new preregistered battery — M020 makes zero claims beyond M019's exact frozen prompts.
- **Pending independent review:** All numbers, tables, shard replays, and interpretations await independent cross-family verification (`M020-T3`) by Claude Opus 5.6 before any claim ledger entry is updated.
