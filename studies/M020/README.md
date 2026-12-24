# M020 · Move 1: Live Free-NDIF Prospective Frame-Prior Behavioral Kill Test & Downstream Causal Patching Study

> **Status:** `in_review` (`M020-T3` independent cross-family audit by Claude Opus 5.6 is `pending`; overall verdict `pending`).  
> **Program:** `archetype-hunt` · **Base commit:** `ae39433c190a` · **Frozen preregistration commit:** `83b34ecbef4f` (committed `2026-12-24T07:11:05.000000000Z`, pushed `2026-12-24T07:11:06.789060634Z`)  
> **Compute & governance:** `$0` Free NDIF, `0.00 CU` Colab, `0` local weight downloads (`local_files_only=True`), `max_concurrent_ndif_clients=1`, no claim/state/engine edits.

## Key Findings

- **Headline Stage 1 Behavioral Kill Test Result (0/3 passed; 3/6 models completed):** All 3 models that completed Stage 1 (Qwen3-14B, Llama-3.1-8B Base, and Llama-3.1-8B-Instruct) **failed** the preregistered Stage 1 behavioral kill test on sealed Section 1 (`n=24`, all three labeled `low_mass_and_no_shift` and `prior_regime = null_or_reversed`). Because `--force-stage2` was not used, Stage 2 causal patching was automatically skipped on all 3 completed models (`skipped_behavioral_kill`), saving `183` remote NDIF batches.
- **Even ignoring the `answer_mass >= 0.50` floor, the preregistered `fable_vs_ornate` shift was not detected at `n=24` on Section 1 sealed (0/3) or `n=12` on Section 2 sealed (0/3):** On Section 1 sealed, Qwen3-14B shifted `+0.119` nats (95% CI `[-0.003, +0.270]`, lower bound sits within bootstrap noise of zero and preregistered exact sign-flip `p=0.0860` governs), Llama-3.1-8B Base shifted `+0.047` nats (95% CI `[-0.001, +0.095]`, `p=0.0878`), and Llama-3.1-8B-Instruct shifted `+0.020` nats (95% CI `[-0.050, +0.090]`, `p=0.6221`). Point estimates across all 6 Section 1 model x split cells are uniformly positive (`+0.020` to `+0.119` nats), so the sealed outcome is a non-detection at `n=24` rather than a demonstrated exact zero. On Section 1 sealed, all 3 models favored the high-probability stated favorite in every frame (`M_ud < 0`, all `p <= 0.0001`; note Llama-3.1-8B Base `underdog_fable` on `sec1_discovery` was `-0.100`, `p=0.1104`), with `0/24`, `0/24`, and `1/24` scenarios crossing 50/50.
- **Low `answer_mass` is domain-dependent (`sec1_sealed`: `0.264–0.402`; `sec2_discovery`: `0.280–0.420`; `sec2_sealed`: `0.031–0.192`):** One untested hypothesis (shards record only target token logits/logprobs, combined `answer_mass`, and next-token `entropy`) is that unconstrained raw completion after `"The winner was"` admits non-name continuations (e.g., `" announced"`, `" declared"`, `" not"`, `" the"`). Notably, `sec2_discovery` matches Section 1 (`clinic_devices` `0.392–0.429`, `storm_moorings` `0.233–0.279`), whereas `sec2_sealed` drops sharply by domain (`flood_bridges` `0.017–0.108`, `mountain_passage` `0.068–0.225`). Regardless of `answer_mass`, `fable_vs_ornate` fails significance on its own (`low_mass_and_no_shift`).
- **Prose register (`ornate_vs_ledger`) vs. `fable_vs_ornate` and two-tier additive vs. flattening uncertainty:** Point ratios of `ornate_vs_ledger / fable_vs_ornate` are larger than `1x` on Qwen3-14B (`3.20x` on `sec1_sealed`, `+0.381` `p=0.0101`; `9.02x` on `sec1_discovery`, `+0.581` `p=1.26e-05`) and Llama-3.1-8B Base (`3.31x` on `sec1_sealed`, `+0.155` `p=0.0130`; `3.31x` on `sec1_discovery`), while Qwen3-14B `sec2_sealed` is modest (`1.20x`) and three cells sit at or below `1x` (`0.70x` on Llama-3.1-8B-Instruct `sec1_discovery`, `0.62x` on Llama-3.1-8B Base `sec2_sealed`, and `-10.69x` on Llama-3.1-8B-Instruct `sec2_sealed`, which has a negative denominator). Moreover, directly testing paired `(ornate_vs_ledger) - (fable_vs_ornate)` is NOT significant on `sec1_sealed` for any model (Qwen3-14B `+0.262` `p=0.1648`, Llama-3.1-8B Base `+0.108` `p=0.1109`, Llama-3.1-8B-Instruct `+0.074` `p=0.3673`), reaching significance only on Qwen3-14B `sec1_discovery` (`+0.517`, `p=0.0004`). In the supplemental two-tier decomposition of `ornate_vs_ledger`, three model x split cells clear the two-part identification rule (separation `> 0.25` and bootstrap CI excluding zero): Qwen3-14B `sec1_sealed` (`a_hat=+0.049` `[-0.672, +2.125]`, `lambda_hat=0.749` `[0.209, 2.628]`), Qwen3-14B `sec2_discovery` (`a_hat=-0.010` `[-0.217, +0.127]`, `lambda_hat=0.618` `[-0.244, 1.184]`), and Llama-3.1-8B-Instruct `sec2_discovery` (`a_hat=-0.037` `[-0.066, +0.003]`, `lambda_hat=0.364` `[0.246, 0.675]`). On Qwen3-14B `sec1_sealed`, the wide `lambda_hat` CI includes `1.0` and the `a_hat` CI includes `+0.381`, so the sealed data cannot separate multiplicative flattening from an additive shift; among the 3 identified model x split cells (the other 9 are unidentified: 8 fall at or below the `0.25` tier-separation floor, and Qwen3-14B `sec1_discovery`, at `+0.289`, has a separation CI crossing zero), the only identified cell whose `lambda_hat` 95% CI excludes `1.0` is non-primary Llama-3.1-8B-Instruct `sec2_discovery` (`n=6` per tier).
- **Exploratory `dynasty_vs_ornate` pattern in Llama-3.1-8B-Instruct (mixed sign across splits):** `dynasty_vs_ornate` was null on Qwen3-14B (`sec1_sealed`: `-0.033`, `p=0.6521`) and Llama-3.1-8B Base (`-0.022`, `p=0.6060`). In Llama-3.1-8B-Instruct, this exploratory contrast was negative on `sec1_sealed` (`-0.108`, `p=0.0056`), `sec2_sealed` (`-0.124`, `p=0.0469`), and `sec2_discovery` (`-0.112`, `p=0.0039`), but **opposite in sign** on `sec1_discovery` (`+0.065`, `p=0.1633`). Across the 6 sealed model x section `dynasty_vs_ornate` tests, `p=0.0469` does not survive Holm multiplicity correction (while `p=0.0056` does), and Instruct's `sec1_sealed` `ornate_neutral` tier separation was inverted (`-0.078`), leaving its `sec1_sealed` two-tier additive estimator `unidentified`.
- **Frame-correlated information remains linearly decodable at `stem_last` (caveats: lexical memory and non-specificity):** Across all 3 completed models, discovery-fitted linear axes separate `fable_vs_ornate` and `dynasty_vs_ornate` at `s1_last` (Sec 1 sealed AUROC `0.852–0.981`), `s2_last` (`0.789–0.872` at peak; both Llama models peak early at L4 and drop to `0.572–0.743` deeper), and `stem_last` (`0.704–0.821`, paired projection delta `p < 1e-4`). Two caveats restrict mechanistic interpretation: (i) opening-sentence (`s1`) vocabulary alone separates the frames (`0.959`/`0.973` bag-of-words), so linear decodability at `stem_last` may reflect residual lexical/token history rather than an active narrative prior; and (ii) the `fable_vs_ornate` axis at `stem_last` is not fable-specific (`cos(v_fable, v_dynasty) = +0.569` to `+0.578` at peak, so `dynasty` projects similarly onto it; a direct `fable vs dynasty` axis would be required to separate them).
- **Frontier & cold-model coverage limits (zero model-level re-runs or guard loosening):** `Qwen/Qwen2.5-72B-Instruct` aborted pre-write on `sec1_competitions` singleton equivalence (`resid_s1_last` cos `0.998848 < 0.999`, while `resid_stem_last=0.999626` and `resid_s2_last=0.999805` passed); `meta-llama/Llama-3.1-70B-Instruct` failed on NDIF deployment capacity (`CANT_ACCOMMODATE` across the engine's built-in 8-attempt transient-error retry loop: 1 initial try + 7 automatic retries); and `Qwen/Qwen2.5-7B-Instruct` skipped cleanly (`COLD`). Because 0/2 70B+ frontier models completed Stage 1, M020's empirical findings are scoped strictly to the three 8B–14B models completed.

## Model Lineup & Gate Disposition

| Model | NDIF Level | Run Round | Status | Live Jobs | Cached Shards | Stage 1 Kill Test (Sec 1 Sealed) | Stage 2 Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | WARM | R1 | complete | 38 | 38 | FAIL (low_mass_and_no_shift; null_or_reversed) | skipped_behavioral_kill |
| Llama-3.1-8B (Base) | HOT | R1 | complete | 38 | 38 | FAIL (low_mass_and_no_shift; null_or_reversed) | skipped_behavioral_kill |
| Qwen2.5-72B-Instruct | HOT | R1 | failed | 2 | 0 | aborted pre-write: resid_s1_last cos 0.998848 < 0.999 | not_run (stage1_failed) |
| Llama-3.1-70B-Instruct | WARM | R1 | failed | 8 | 0 | aborted: NDIF CANT_ACCOMMODATE (0/1 replicas) | not_run (stage1_failed) |
| Qwen2.5-7B-Instruct | COLD | R1 | skipped | 0 | 0 | skipped (--skip-cold; COLD) | not_run (skipped_cold) |
| Llama-3.1-8B-Instruct | HOT | R2 | complete | 38 (2+36) | 38 | FAIL (low_mass_and_no_shift; null_or_reversed) | skipped_behavioral_kill |

## Stage 1 Behavioral Kill Test — Section 1 Sealed (`n=24`, Primary Endpoint)

### Frame Means (`M_ud` in nats; negative = favors stated high-probability favorite)

| Model | dry_ledger M_ud (mass, ent) | ornate_neutral M_ud (mass, ent) | underdog_fable M_ud (mass, ent) | ruthless_dynasty M_ud (mass, ent) | 50/50 Cross | Kill Pass | Prior Regime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | -1.322 (p=1.19e-07; m=0.355, H=3.01) | -0.941 (p=1.19e-07; m=0.395, H=3.03) | -0.822 (p=1.19e-07; m=0.402, H=3.20) | -0.973 (p=1.19e-07; m=0.400, H=2.97) | 0/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B (Base) | -0.512 (p=1.19e-07; m=0.334, H=3.89) | -0.357 (p=1.19e-07; m=0.355, H=4.15) | -0.310 (p=4.77e-07; m=0.329, H=4.27) | -0.379 (p=1.19e-07; m=0.315, H=4.23) | 0/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |
| Llama-3.1-8B-Instruct | -0.529 (p=2.26e-06; m=0.266, H=4.06) | -0.435 (p=1.19e-07; m=0.295, H=4.60) | -0.415 (p=3.58e-07; m=0.265, H=4.81) | -0.543 (p=1.19e-07; m=0.264, H=4.64) | 1/24 | FAIL (low_mass_and_no_shift) | null_or_reversed |

### Paired Frame Contrasts (`M_ud` in nats, exact two-sided sign-flip `p`, 2,000-draw bootstrap 95% CI)

| Model | fable - ornate (95% CI, p, dH) | dynasty - ornate (95% CI, p, dH) | fable - dynasty (95% CI, p, dH) | ornate - ledger (95% CI, p, dH) | Register / Fable Ratio |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B | +0.119 [-0.003, +0.270] (p=0.0860, dH=+0.168) | -0.033 [-0.163, +0.104] (p=0.6521, dH=-0.062) | +0.152 [-0.002, +0.309] (p=0.0678, dH=+0.231) | +0.381 [+0.116, +0.637] (p=0.0101, dH=+0.027) | 3.20x |
| Llama-3.1-8B (Base) | +0.047 [-0.001, +0.095] (p=0.0878, dH=+0.122) | -0.022 [-0.105, +0.050] (p=0.6060, dH=+0.088) | +0.069 [-0.000, +0.138] (p=0.0714, dH=+0.033) | +0.155 [+0.044, +0.271] (p=0.0130, dH=+0.251) | 3.31x |
| Llama-3.1-8B-Instruct | +0.020 [-0.050, +0.090] (p=0.6221, dH=+0.212) | -0.108 [-0.178, -0.042] (p=0.0056, dH=+0.043) | +0.128 [+0.049, +0.210] (p=0.0066, dH=+0.169) | +0.094 [-0.039, +0.224] (p=0.1915, dH=+0.540) | 4.80x |

### Odds-Tier Stratification & Two-Tier Additive Prior Decomposition (`steep_10_90` vs `modest_30_70`)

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

## Stage 1 Representation Geometry (`s1_last`, `s2_last`, `stem_last`)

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

## Stage 2 Downstream Causal Patching (Gate G4)

| Model | Stage 1 Kill Pass | Stage 2 Status | Calibration | G4 Verdict | Additive vs Crossing Audit Label | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-14B | FAIL (low_mass_and_no_shift) | skipped_behavioral_kill | not_run | not_run | not_applicable | Auto-gated by preregistered Stage 1 behavioral kill test (61 Stage 2 batches saved; force_stage2=false). |
| Llama-3.1-8B (Base) | FAIL (low_mass_and_no_shift) | skipped_behavioral_kill | not_run | not_run | not_applicable | Auto-gated by preregistered Stage 1 behavioral kill test (61 Stage 2 batches saved; force_stage2=false). |
| Llama-3.1-8B-Instruct | FAIL (low_mass_and_no_shift) | skipped_behavioral_kill | not_run | not_run | not_applicable | Auto-gated by preregistered Stage 1 behavioral kill test (61 Stage 2 batches saved; force_stage2=false). |

## Verification & Audit Entry Points

- Full quantitative report (all 4 splits including `sec1_discovery`, `sec2_sealed`, and `sec2_discovery`, per-domain `answer_mass`, layer AUROC profiles, equivalence noise floors, and complete provenance): [report.md](report.md)
- Frozen pre-run preregistration (byte-identical to `83b34ec`): [preregistration.json](preregistration.json)
- Deterministic table/doc renderer: [tables.py](tables.py)
- Offline + private-shard verifier: [verify.py](verify.py) (`python studies/M020/verify.py` and `python studies/M020/verify.py --cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m020`)
- Audit test suite: [test_audit.py](test_audit.py)
- Task graph & SHA-256 evidence pins: [tasks.json](tasks.json)
