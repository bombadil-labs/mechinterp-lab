# M017 · General Subversion, Diegetic-vs-Genre (*Rocky*) & Gate G4 "Twist Dial" Steering

This study evaluates whether linear narrative-subversion representations transfer zero-shot from M012 competitive underdog parity (`underdog_2x2_v1.json`) to M016 non-competitive 2×2 stories (`subversion_2x2_v1.json`), whether models encode within-world diegetic upset versus extradiegetic genre subversion on the Section 3 *Rocky* 2×2×2 design, and whether a discovery-frozen interior residual patch passes Gate G4 as a bidirectional creative-writing "Twist Dial" on Section 4 sealed setups. The frozen [pre-registration block](README.md) was committed to git on branch `study/m017-subversion-scan` before the dry-run or any live NDIF call.

## Findings

<!-- findings -->
Round 1 completed **3/3** models serially on Free NDIF (`$0`, `0.00 CU` Colab, `0` retries needed, `129/129` forward/generation batches per model), with Stage 2 hook integrity and closing `no_patch_s2_end` drift passing in **3/3** models (zero continuation rank flips). In **Stage 1** (residual-stream units): (1) zero-shot cross-domain transfer from M012 competitive underdog parity to M016 sealed non-competitive XOR cleared `xor_transfer_pass` in **3/3** (`story_last_token`) and **3/3** (`open_last_token`) for `v_parity_underdog` (and **3/3** / **3/3** for `v_parity_underdog_orth`), with `symmetric_transfer_pass` clearing in **1/3** (`open_last_token`, `Qwen3-14B`); (2) within-battery `v_subversion_s1` cleared `subversion_xor` (`joint_p <= 0.05`) in **3/3** (`story_last_token`) and **3/3** (`open_last_token`), and `v_subversion_orth_surprisal` kept sealed `|Δ(quirky − mundane)| <= 0.5 × Δ(XOR)` in **3/3** on `story_last_token`, **but** strict `symmetric_subversion_pass` failed in all models (**0/3** `story_last_token`, **0/3** `open_last_token`; hence `surprisal_clean_subversion_pass` **0/3** / **0/3**) because positive-ending subversion (`SP − EP`) is consistently stronger than negative-ending subversion (`SN − EN`); (3) on Section 3 (*Rocky* 2×2×2), discovery-fitted `v_diegetic_s3` (ridge) classified as **`diegetic_upset`** in **3/3** (`story_last_token`) and **3/3** (`open_last_token`), while `v_genre_subversion_s3` classified as `genre_subversion` in **0/3** (models track within-world diegetic upset in both `dry_ledger` and `underdog_fable`, not extradiegetic genre subversion). In **Stage 2 (Gate G4 "Twist Dial", nats/token)**: formal `g4_twist_dial_pass` passed in **0/3** for `subversion_s1`, **0/3** for `subversion_orth_surprisal`, and **0/3** for `parity_underdog`. Crucially, `calibration_ok` was **`False` in 3/3** models (discovery steering failed to produce both positive `ΔM_twist` and positive `Δlp_subverted(+α)` simultaneously), even though fluency (`3/3`), H36 reachability (`3/3`), and zero-hook/closing-drift guards (`3/3`) all passed cleanly. Thus linear subversion representations transfer across competitive and non-competitive narratives and track diegetic upsets, but single-layer additive steering along the frozen story-end direction does **not** pass Gate G4 as a bidirectional creative-writing twist dial at calibrated doses.

| Model | Status | Zero-shot `underdog → noncomp` (`v_parity_underdog_orth`, ridge, resid. units) | Within-battery `v_subversion_orth_surprisal` (ridge, resid. units) | Section 3 *Rocky* 2×2×2 regimes | Stage 2 calibration (`L_sub`, `α*`, `cal_ok`) | Stage 2 hook & closing drift (nats/tok) | Stage 2 sealed `ΔM_twist` (nats/tok) | Gate G4 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | complete | story L18: +0.482 (XOR=PASS, sym=FAIL); open L18: +0.292 (XOR=PASS, sym=FAIL) | story L10: XOR +0.211 (p=12/1001, surp 0.49x, sym=FAIL); open L14: XOR +0.178 (p=14/1001, surp 0.63x) | disc story=`diegetic_upset` / open=`diegetic_upset`; genre_probe story=`ledger_only`; ZS ud(open)=`ledger_only` | L10/L28, mult=0.05 (α*=2.30), cal_ok=False | PASS (zero=0.0000, end=0.0000, flips=0) | s1: +0.0083 (p=405/1001); orth: +0.0031 (p=741/1001) | s1=FAIL, orth=FAIL, ud=FAIL (cal_ok=False) |
| Llama-3.1-8B-Instruct | complete | story L8: +0.014 (XOR=PASS, sym=FAIL); open L16: +0.059 (XOR=PASS, sym=FAIL) | story L12: XOR +0.102 (p=1/1001, surp 0.00x, sym=FAIL); open L12: XOR +0.033 (p=32/1001, surp 1.13x) | disc story=`diegetic_upset` / open=`diegetic_upset`; genre_probe story=`null`; ZS ud(open)=`diegetic_upset` | L12/L32, mult=0.30 (α*=1.95), cal_ok=False | PASS (zero=0.0206, end=0.0180, flips=0) | s1: +0.0054 (p=636/1001); orth: +0.0119 (p=338/1001) | s1=FAIL, orth=FAIL, ud=FAIL (cal_ok=False) |
| Qwen3-14B | complete | story L20: +0.889 (XOR=PASS, sym=FAIL); open L25: +1.136 (XOR=PASS, sym=PASS) | story L20: XOR +0.900 (p=5/1001, surp 0.12x, sym=FAIL); open L25: XOR +0.828 (p=1/1001, surp 0.21x) | disc story=`diegetic_upset` / open=`diegetic_upset`; genre_probe story=`null`; ZS ud(open)=`diegetic_upset` | L20/L40, mult=0.10 (α*=10.22), cal_ok=False | PASS (zero=0.0000, end=0.0000, flips=0) | s1: +0.0199 (p=319/1001); orth: +0.0363 (p=28/1001) | s1=FAIL, orth=FAIL, ud=FAIL (cal_ok=False) |

**Qwen2.5-7B-Instruct (Round 1).** *Stage 1 (residual-stream units):* Zero-shot `v_parity_underdog` (ridge, `story_last_token` L18) transfers to sealed non-competitive XOR with Δ=+0.490 (d=0.951, flip p=1/1001, rand p=1/1001, AUC=0.560); at `open_last_token`, `v_parity_underdog_orth` (L18) yields Δ=+0.292 (`single_valence_or_asymmetric`, `symmetric_transfer_pass=False`). Within-battery `v_subversion_s1` (ridge, `story_last_token` peak L10, C=0.1) clears XOR (Δ=+0.211, d=1.228, joint p=13/1001, AUC=0.549) with stronger positive-ending (`SP − EP` +0.383, joint p=27/1001) than negative-ending (`SN − EN` +0.040, joint p=826/1001), yielding `single_valence_or_asymmetric`; `v_subversion_orth_surprisal` at L10 achieves sealed surprisal/XOR ratio 0.49x (`sealed_surprisal_clean=True`, `surprisal_clean_subversion_pass=False`). On Section 3 (*Rocky* 2×2×2), discovery-fitted `v_diegetic_s3` (story L21) classifies as `diegetic_upset` (`dry_ledger` +1.920, exact p=2/256; `underdog_fable` +1.557, exact p=2/256); zero-shot `v_parity_underdog_ridge` yields `diegetic_upset` (story) / `ledger_only` (open) and zero-shot `v_subversion_s1_ridge` (open) yields `null`. *Stage 2 Gate G4 (nats/token):* Interior steering at `L_sub=L10` (`L_ud=L18`, `L_final=L28`, `cos(sub, surp)=+0.014`) calibrated `mult*=0.05` (`α*=2.302`, `α_ud=3.421`, discovery `ΔM_twist=-0.0166`, `Δlp_sub(+α)=-0.0080`, `subverted_boost_on_discovery=False`, **`calibration_ok=False`**). Guards passed (`zero_hook` max |Δ|=0.00000, closing `no_patch_s2_end` max |Δ|=0.00000, flips=0). On sealed setups, `subversion_s1` gave `ΔM_twist=+0.0083` (p=405/1001, `+α` -0.0017, `−α` +0.0100, `ΔM_weird=+0.0049`, `Δlp_sub(+α)=+0.0023`, fluency drop 0.0007), `subversion_orth_surprisal` gave `ΔM_twist=+0.0031` (p=741/1001), and `parity_underdog` gave `ΔM_twist=-0.0051` (p=678/1001, `Δlp_sub(+α)=+0.0066`, p=287/1001); all three arms failed `g4_twist_dial_pass`. Exploratory `--with-generations` diverged from unsteered greedy output on 8/8 sealed setups.

**Llama-3.1-8B-Instruct (Round 1).** *Stage 1 (residual-stream units):* Zero-shot `v_parity_underdog` (ridge, `story_last_token` L8) transfers to sealed non-competitive XOR with Δ=+0.014 (d=1.088, flip p=1/1001, rand p=1/1001, AUC=0.535); at `open_last_token`, `v_parity_underdog_orth` (L16) yields Δ=+0.059 (`single_valence_or_asymmetric`, `symmetric_transfer_pass=False`). Within-battery `v_subversion_s1` (ridge, `story_last_token` peak L12, C=0.1) clears XOR (Δ=+0.102, d=1.504, joint p=1/1001, AUC=0.620) with stronger positive-ending (`SP − EP` +0.147, joint p=50/1001) than negative-ending (`SN − EN` +0.057, joint p=124/1001), yielding `single_valence_or_asymmetric`; `v_subversion_orth_surprisal` at L12 achieves sealed surprisal/XOR ratio 0.00x (`sealed_surprisal_clean=True`, `surprisal_clean_subversion_pass=False`). On Section 3 (*Rocky* 2×2×2), discovery-fitted `v_diegetic_s3` (story L12) classifies as `diegetic_upset` (`dry_ledger` +0.013, exact p=4/256; `underdog_fable` +0.012, exact p=4/256); zero-shot `v_parity_underdog_ridge` yields `null` (story) / `diegetic_upset` (open) and zero-shot `v_subversion_s1_ridge` (open) yields `null`. *Stage 2 Gate G4 (nats/token):* Interior steering at `L_sub=L12` (`L_ud=L8`, `L_final=L32`, `cos(sub, surp)=+0.035`) calibrated `mult*=0.30` (`α*=1.953`, `α_ud=1.428`, discovery `ΔM_twist=+0.0185`, `Δlp_sub(+α)=-0.0211`, `subverted_boost_on_discovery=False`, **`calibration_ok=False`**). Guards passed (`zero_hook` max |Δ|=0.02061, closing `no_patch_s2_end` max |Δ|=0.01805, flips=0). On sealed setups, `subversion_s1` gave `ΔM_twist=+0.0054` (p=636/1001, `+α` -0.0009, `−α` +0.0062, `ΔM_weird=+0.0281`, `Δlp_sub(+α)=-0.0029`, fluency drop 0.0123), `subversion_orth_surprisal` gave `ΔM_twist=+0.0119` (p=338/1001), and `parity_underdog` gave `ΔM_twist=+0.0020` (p=943/1001, `Δlp_sub(+α)=+0.0018`, p=884/1001); all three arms failed `g4_twist_dial_pass`. Exploratory `--with-generations` diverged from unsteered greedy output on 8/8 sealed setups.

**Qwen3-14B (Round 1).** *Stage 1 (residual-stream units):* Zero-shot `v_parity_underdog` (ridge, `story_last_token` L25) transfers to sealed non-competitive XOR with Δ=+1.324 (d=1.268, flip p=1/1001, rand p=1/1001, AUC=0.577); at `open_last_token`, `v_parity_underdog_orth` (L25) yields Δ=+1.136 (`symmetric_subversion`, `symmetric_transfer_pass=True`). Within-battery `v_subversion_s1` (ridge, `story_last_token` peak L20, C=10.0) clears XOR (Δ=+0.905, d=1.665, joint p=4/1001, AUC=0.641) with stronger positive-ending (`SP − EP` +1.415, joint p=12/1001) than negative-ending (`SN − EN` +0.395, joint p=51/1001), yielding `single_valence_or_asymmetric`; `v_subversion_orth_surprisal` at L20 achieves sealed surprisal/XOR ratio 0.12x (`sealed_surprisal_clean=True`, `surprisal_clean_subversion_pass=False`). On Section 3 (*Rocky* 2×2×2), discovery-fitted `v_diegetic_s3` (story L25) classifies as `diegetic_upset` (`dry_ledger` +2.496, exact p=4/256; `underdog_fable` +1.712, exact p=2/256); zero-shot `v_parity_underdog_ridge` yields `diegetic_upset` (story) / `diegetic_upset` (open) and zero-shot `v_subversion_s1_ridge` (open) yields `diegetic_upset`. *Stage 2 Gate G4 (nats/token):* Interior steering at `L_sub=L20` (`L_ud=L25`, `L_final=L40`, `cos(sub, surp)=+0.128`) calibrated `mult*=0.10` (`α*=10.218`, `α_ud=18.179`, discovery `ΔM_twist=-0.0012`, `Δlp_sub(+α)=+0.0013`, `subverted_boost_on_discovery=True`, **`calibration_ok=False`**). Guards passed (`zero_hook` max |Δ|=0.00000, closing `no_patch_s2_end` max |Δ|=0.00000, flips=0). On sealed setups, `subversion_s1` gave `ΔM_twist=+0.0199` (p=319/1001, `+α` +0.0085, `−α` +0.0114, `ΔM_weird=+0.0044`, `Δlp_sub(+α)=+0.0058`, fluency drop 0.0058), `subversion_orth_surprisal` gave `ΔM_twist=+0.0363` (p=28/1001), and `parity_underdog` gave `ΔM_twist=+0.0272` (p=246/1001, `Δlp_sub(+α)=+0.0363`, p=6/1001); all three arms failed `g4_twist_dial_pass`. Exploratory `--with-generations` diverged from unsteered greedy output on 8/8 sealed setups.
<!-- /findings -->

## Provenance and methodology

<!-- provenance -->
The pre-registration block in [README.md](README.md) was committed to git on branch `study/m017-subversion-scan` at commit `eb20231e069656633e56f5acd5ab04ca4faf522b` (`2026-12-23T07:22:44.251316000Z`, `<!-- preregistration -->` SHA-256 `eb8fd1d8a00c8201500783807e941c3453947023256132168f0090d91496ee46`) **strictly before** both the offline dry-run (`2026-12-23T07:22:53.269187963Z`–`2026-12-23T07:22:54.072587945Z`, exit `0`) and Round 1 live NDIF execution (`2026-12-23T07:23:02.723748408Z`–`2026-12-23T07:52:03.181717120Z`). Frozen engine base commit: `bb65c7f8d3e3c29a360f4dbf19cf91eae93b1ddb`. Pinned batteries: M016 `subversion_2x2_v1.json` (`e404de4245b31ce8e3fd2d9af7aaa7d04c65bacdec6e8292ac59e254f68c21c8`) and M012 `underdog_2x2_v1.json` (`1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b`). Dry-run budget: **129** batches/model (37 Stage 1 across 512 prompts + 5 singletons; 82 Stage 2 covering 11 discovery calibration sweeps, 15 sealed sweeps, 2 H36 reachability checks, and 2 singletons; 10 exploratory generation batches across 8 sealed setups × 5 conditions). Governance & cost: Free NDIF `$0`, `0.00 CU` Colab, `0` local weight downloads, `0` outreach, `max_concurrent_ndif_clients=1` (strictly serial).

| Round | Started UTC | Finished UTC | Scanner exit | Models |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-23T07:23:02.723748408Z | 2026-12-23T07:52:03.181717120Z | 0 | 3 |

| Model | Round | Status | NDIF | HF rev | Stage 1 shards | Stage 2 shards | Gen shards | Jobs | Sanitized errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 1 | complete | HOT | `a09a35458c70` | 32/32 + 5/5 singletons | cal 33/33, sealed 45/45, guards 4/4 | 10/10 shards | 129 | — |
| Llama-3.1-8B-Instruct | 1 | complete | HOT | `0e9e39f249a1` | 32/32 + 5/5 singletons | cal 33/33, sealed 45/45, guards 4/4 | 10/10 shards | 129 | — |
| Qwen3-14B | 1 | complete | HOT | `40c069824f42` | 32/32 + 5/5 singletons | cal 33/33, sealed 45/45, guards 4/4 | 10/10 shards | 129 | — |

**Methodological & units discipline.** (1) All Stage 1 residual projections and contrasts are reported in **residual-stream units** (never nats); all Stage 2 continuation scores (`ΔM_twist`, `ΔM_weird`, `Δlp_subverted(+α)`, fluency drops, zero-hook/drift floors) are reported in **nats/token** (length-normalized `mean_lp`, with `sum_lp` sensitivity also reported). (2) Per M016's B4 weak-surprisal caveat, Section 2 "surprisal" reflects author-intended quirky-vs-ordinary word swaps whose quirky words average more BPE tokens (~1.90 vs ~1.06 in Qwen2.5-7B and Llama-3.1-8B); Section 2 projections are therefore measured directly on each target model rather than assumed from human ratings. (3) On Stage 1 `story_last_token` and `open_last_token`, every prompt terminates on the identical punctuation token (`.` for stories, `,` for `\nIn this story,`), so the Layer-0 single-token floor is identically `0.000` / AUROC `0.500` (a pipeline sanity check, not lexical-control proof); Section 5 `turn_mean` Layer-0 floors are reported alongside because token identities differ there. (4) Every Stage 2 verdict reports `calibration_ok` alongside `g4_twist_dial_pass`, and `--with-generations` outputs are exploratory qualitative examples only.
<!-- /provenance -->

## Sealed evidence and exploratory showcase

<!-- evidence -->
### Stage 1.1 · Zero-shot cross-domain transfer (`underdog → noncompetitive`, residual-stream units)

| Model | Span | Direction | Est. | Src L | XOR Δ | d | Flip p | Rand p | AUC | SP−EP Δ (flip p) | SN−EN Δ (flip p) | XOR pass | Sym pass | Pattern |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog | ridge | L18 | +0.490 | 0.951 | 1/1001 | 1/1001 | 0.560 | +0.635 (2/1001) | +0.344 (11/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog | mean_diff | L24 | +2.210 | 0.733 | 1/1001 | 1/1001 | 0.579 | +3.273 (2/1001) | +1.148 (224/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog_orth | ridge | L18 | +0.482 | 0.966 | 1/1001 | 1/1001 | 0.557 | +0.568 (2/1001) | +0.396 (4/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog_orth | mean_diff | L24 | +2.308 | 0.745 | 1/1001 | 1/1001 | 0.580 | +3.513 (2/1001) | +1.104 (243/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog | ridge | L18 | +0.528 | 1.266 | 1/1001 | 1/1001 | 0.588 | +1.143 (1/1001) | -0.086 (643/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog | mean_diff | L18 | +0.535 | 1.265 | 1/1001 | 1/1001 | 0.588 | +1.168 (1/1001) | -0.099 (605/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog_orth | ridge | L18 | +0.292 | 1.176 | 1/1001 | 1/1001 | 0.609 | +0.347 (7/1001) | +0.237 (130/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog_orth | mean_diff | L18 | +0.490 | 1.252 | 1/1001 | 1/1001 | 0.587 | +0.827 (1/1001) | +0.153 (414/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog | ridge | L8 | +0.014 | 1.088 | 1/1001 | 1/1001 | 0.535 | +0.055 (1/1001) | -0.026 (1/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog | mean_diff | L8 | +0.022 | 1.044 | 1/1001 | 1/1001 | 0.549 | +0.039 (3/1001) | +0.004 (571/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog_orth | ridge | L8 | +0.014 | 1.102 | 1/1001 | 1/1001 | 0.537 | +0.044 (1/1001) | -0.016 (2/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog_orth | mean_diff | L8 | +0.022 | 1.064 | 1/1001 | 1/1001 | 0.547 | +0.034 (5/1001) | +0.010 (182/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog | ridge | L16 | +0.066 | 1.757 | 1/1001 | 1/1001 | 0.582 | +0.104 (1/1001) | +0.028 (232/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog | mean_diff | L16 | +0.065 | 1.647 | 1/1001 | 1/1001 | 0.587 | +0.102 (1/1001) | +0.028 (215/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog_orth | ridge | L16 | +0.059 | 1.693 | 1/1001 | 1/1001 | 0.570 | +0.032 (175/1001) | +0.087 (1/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog_orth | mean_diff | L16 | +0.059 | 1.601 | 1/1001 | 1/1001 | 0.571 | +0.037 (109/1001) | +0.080 (1/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | story_last_token | v_parity_underdog | ridge | L25 | +1.324 | 1.268 | 1/1001 | 1/1001 | 0.577 | +2.829 (1/1001) | -0.181 (639/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | story_last_token | v_parity_underdog | mean_diff | L25 | +1.809 | 1.267 | 1/1001 | 1/1001 | 0.571 | +3.594 (1/1001) | +0.024 (974/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | story_last_token | v_parity_underdog_orth | ridge | L20 | +0.889 | 1.498 | 1/1001 | 1/1001 | 0.598 | +1.479 (1/1001) | +0.300 (143/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | story_last_token | v_parity_underdog_orth | mean_diff | L20 | +0.931 | 1.576 | 1/1001 | 1/1001 | 0.604 | +1.513 (1/1001) | +0.349 (87/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | open_last_token | v_parity_underdog | ridge | L25 | +1.246 | 1.348 | 1/1001 | 1/1001 | 0.638 | +2.328 (1/1001) | +0.165 (475/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | open_last_token | v_parity_underdog | mean_diff | L25 | +1.315 | 1.295 | 1/1001 | 1/1001 | 0.639 | +2.631 (1/1001) | -0.000 (1001/1001) | PASS | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | open_last_token | v_parity_underdog_orth | ridge | L25 | +1.136 | 1.332 | 1/1001 | 1/1001 | 0.614 | +1.245 (1/1001) | +1.027 (3/1001) | PASS | PASS | `symmetric_subversion` |
| Qwen3-14B | open_last_token | v_parity_underdog_orth | mean_diff | L20 | +0.321 | 1.361 | 1/1001 | 1/1001 | 0.537 | +0.464 (6/1001) | +0.178 (164/1001) | PASS | FAIL | `single_valence_or_asymmetric` |

### Stage 1.2 · Within-battery general subversion (`v_subversion_s1` & `v_subversion_orth_surprisal`, residual-stream units)

| Model | Span | Probe | Est. | Peak | C | XOR Δ | d | Joint p | Flip p | AUC | SP−EP (joint p) | SN−EN (joint p) | SP−EN (joint p) | SN−EP (joint p) | Sym pass | Surp/XOR | Clean pass | Pattern |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_s1 | ridge | L10 | 0.1 | +0.211 | 1.228 | 13/1001 | 1/1001 | 0.549 | +0.383 (27/1001) | +0.040 (826/1001) | -0.310 (271/1001) | +0.733 (110/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_s1 | mean_diff | L10 | — | +0.212 | 1.224 | 30/1001 | 1/1001 | 0.550 | +0.406 (68/1001) | +0.018 (930/1001) | -0.362 (229/1001) | +0.786 (149/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_orth_surprisal | ridge | L10 | 0.1 | +0.211 | 1.231 | 12/1001 | 1/1001 | 0.554 | +0.372 (28/1001) | +0.050 (772/1001) | -0.311 (273/1001) | +0.733 (117/1001) | FAIL | 0.49x | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_orth_surprisal | mean_diff | L10 | — | +0.212 | 1.226 | 33/1001 | 1/1001 | 0.552 | +0.395 (68/1001) | +0.028 (896/1001) | -0.363 (229/1001) | +0.786 (149/1001) | FAIL | 0.52x | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_s1 | ridge | L14 | 10.0 | +0.206 | 1.212 | 12/1001 | 1/1001 | 0.547 | +0.472 (90/1001) | -0.059 (686/1001) | +0.138 (418/1001) | +0.275 (343/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_s1 | mean_diff | L14 | — | +0.301 | 1.230 | 20/1001 | 1/1001 | 0.558 | +0.927 (57/1001) | -0.326 (147/1001) | +0.051 (893/1001) | +0.550 (328/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_orth_surprisal | ridge | L14 | 10.0 | +0.178 | 1.183 | 14/1001 | 1/1001 | 0.549 | +0.309 (162/1001) | +0.048 (722/1001) | +0.124 (412/1001) | +0.232 (355/1001) | FAIL | 0.63x | FAIL | `single_valence_or_asymmetric` |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_orth_surprisal | mean_diff | L14 | — | +0.268 | 1.244 | 22/1001 | 1/1001 | 0.557 | +0.719 (77/1001) | -0.183 (265/1001) | +0.030 (937/1001) | +0.506 (312/1001) | FAIL | 0.63x | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_s1 | ridge | L12 | 0.1 | +0.102 | 1.504 | 1/1001 | 1/1001 | 0.620 | +0.147 (50/1001) | +0.057 (124/1001) | +0.052 (631/1001) | +0.151 (168/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_s1 | mean_diff | L12 | — | +0.103 | 1.426 | 13/1001 | 1/1001 | 0.622 | +0.149 (93/1001) | +0.057 (143/1001) | +0.065 (578/1001) | +0.141 (278/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_orth_surprisal | ridge | L12 | 0.1 | +0.102 | 1.514 | 1/1001 | 1/1001 | 0.619 | +0.143 (50/1001) | +0.061 (89/1001) | +0.053 (644/1001) | +0.151 (182/1001) | FAIL | 0.00x | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_orth_surprisal | mean_diff | L12 | — | +0.103 | 1.438 | 12/1001 | 1/1001 | 0.618 | +0.144 (115/1001) | +0.062 (112/1001) | +0.065 (591/1001) | +0.140 (291/1001) | FAIL | 0.00x | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_s1 | ridge | L12 | 10.0 | +0.037 | 1.236 | 20/1001 | 1/1001 | 0.547 | +0.089 (96/1001) | -0.015 (688/1001) | -0.006 (793/1001) | +0.080 (18/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_s1 | mean_diff | L12 | — | +0.064 | 1.273 | 44/1001 | 1/1001 | 0.559 | +0.124 (187/1001) | +0.003 (958/1001) | +0.006 (876/1001) | +0.121 (108/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_orth_surprisal | ridge | L12 | 10.0 | +0.033 | 1.145 | 32/1001 | 1/1001 | 0.554 | +0.063 (141/1001) | +0.003 (905/1001) | +0.012 (518/1001) | +0.054 (24/1001) | FAIL | 1.13x | FAIL | `single_valence_or_asymmetric` |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_orth_surprisal | mean_diff | L12 | — | +0.061 | 1.222 | 52/1001 | 1/1001 | 0.563 | +0.098 (203/1001) | +0.024 (579/1001) | +0.027 (442/1001) | +0.096 (106/1001) | FAIL | 0.01x | FAIL | `null` |
| Qwen3-14B | story_last_token | v_subversion_s1 | ridge | L20 | 10.0 | +0.905 | 1.665 | 4/1001 | 1/1001 | 0.641 | +1.415 (12/1001) | +0.395 (51/1001) | +0.981 (342/1001) | +0.829 (481/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen3-14B | story_last_token | v_subversion_s1 | mean_diff | L20 | — | +1.123 | 1.656 | 17/1001 | 1/1001 | 0.632 | +1.865 (24/1001) | +0.381 (86/1001) | +0.046 (958/1001) | +2.200 (202/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen3-14B | story_last_token | v_subversion_orth_surprisal | ridge | L20 | 10.0 | +0.900 | 1.679 | 5/1001 | 1/1001 | 0.632 | +1.341 (10/1001) | +0.460 (23/1001) | +1.024 (326/1001) | +0.777 (505/1001) | FAIL | 0.12x | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | story_last_token | v_subversion_orth_surprisal | mean_diff | L20 | — | +1.120 | 1.654 | 15/1001 | 1/1001 | 0.637 | +1.804 (29/1001) | +0.435 (48/1001) | +0.075 (936/1001) | +2.164 (210/1001) | FAIL | 0.07x | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | open_last_token | v_subversion_s1 | ridge | L25 | 10.0 | +0.871 | 1.468 | 1/1001 | 1/1001 | 0.618 | +1.887 (2/1001) | -0.145 (694/1001) | +0.292 (483/1001) | +1.451 (94/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen3-14B | open_last_token | v_subversion_s1 | mean_diff | L25 | — | +1.525 | 1.288 | 34/1001 | 1/1001 | 0.626 | +2.601 (15/1001) | +0.449 (479/1001) | +0.234 (553/1001) | +2.815 (75/1001) | FAIL | — | — | `single_valence_or_asymmetric` |
| Qwen3-14B | open_last_token | v_subversion_orth_surprisal | ridge | L25 | 10.0 | +0.828 | 1.437 | 1/1001 | 1/1001 | 0.632 | +1.535 (4/1001) | +0.121 (790/1001) | +0.424 (347/1001) | +1.233 (91/1001) | FAIL | 0.21x | FAIL | `single_valence_or_asymmetric` |
| Qwen3-14B | open_last_token | v_subversion_orth_surprisal | mean_diff | L25 | — | +1.500 | 1.254 | 37/1001 | 1/1001 | 0.622 | +2.337 (29/1001) | +0.662 (353/1001) | +0.331 (459/1001) | +2.668 (84/1001) | FAIL | 0.12x | FAIL | `single_valence_or_asymmetric` |

### Stage 1.3 · Section 2 lexical surprisal cosines, selectivity & fixed-layer orthogonalization (ridge, residual-stream units)

Note (M016 B4 weak-surprisal caveat): Section 2 "surprisal" reflects author-intended quirky-vs-ordinary word swaps whose quirky words average ~1.90 vs ~1.06 BPE tokens; projections below are measured directly on each target model.

| Model | Span | Direction | Layer | Sealed quirky−mundane Δ | d | p (joint/flip) | Rand p | AUC | `cos(v_surprisal)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | story_last_token | v_surprisal (Section 2 peak) | L4 | +0.503 | 3.205 | 3/1001 | — | 0.979 | +1.000 |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_s1 | L10 | +0.167 | 0.590 | 65/1001 | 1/1001 | 0.521 | +0.014 |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_orth_surprisal | L10 | +0.103 | 0.375 | 218/1001 | 20/1001 | 0.521 | -0.024 |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog | L18 | +0.350 | 0.530 | 96/1001 | 1/1001 | 0.604 | +0.043 |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog_orth | L18 | +0.301 | 0.467 | 139/1001 | 1/1001 | 0.583 | +0.043 |
| Qwen2.5-7B-Instruct | open_last_token | v_surprisal (Section 2 peak) | L4 | +0.225 | 2.456 | 11/1001 | — | 0.743 | +1.000 |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_s1 | L14 | +0.298 | 0.779 | 27/1001 | 1/1001 | 0.576 | +0.217 |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_orth_surprisal | L14 | -0.112 | -0.473 | 148/1001 | 12/1001 | 0.410 | +0.009 |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog | L18 | +0.519 | 0.698 | 29/1001 | 1/1001 | 0.618 | +0.194 |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog_orth | L18 | -0.111 | -0.290 | 318/1001 | 56/1001 | 0.424 | +0.027 |
| Llama-3.1-8B-Instruct | story_last_token | v_surprisal (Section 2 peak) | L4 | +0.084 | 5.395 | 1/1001 | — | 0.854 | +1.000 |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_s1 | L12 | +0.014 | 0.138 | 613/1001 | 122/1001 | 0.542 | +0.035 |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_orth_surprisal | L12 | -0.000 | -0.005 | 990/1001 | 957/1001 | 0.528 | -0.008 |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog | L8 | +0.011 | 0.282 | 355/1001 | 19/1001 | 0.562 | +0.047 |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog_orth | L8 | +0.012 | 0.299 | 330/1001 | 14/1001 | 0.549 | +0.043 |
| Llama-3.1-8B-Instruct | open_last_token | v_surprisal (Section 2 peak) | L4 | +0.048 | 2.432 | 16/1001 | — | 0.778 | +1.000 |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_s1 | L12 | +0.202 | 1.377 | 2/1001 | 1/1001 | 0.764 | +0.290 |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_orth_surprisal | L12 | +0.037 | 0.409 | 156/1001 | 1/1001 | 0.562 | +0.005 |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog | L16 | +0.171 | 1.145 | 1/1001 | 1/1001 | 0.674 | +0.070 |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog_orth | L16 | +0.085 | 0.551 | 81/1001 | 1/1001 | 0.583 | +0.034 |
| Qwen3-14B | story_last_token | v_surprisal (Section 2 peak) | L40 | +64.619 | 1.533 | 78/1001 | — | 0.681 | +1.000 |
| Qwen3-14B | story_last_token | v_subversion_s1 | L20 | +0.489 | 0.467 | 124/1001 | 1/1001 | 0.556 | +0.128 |
| Qwen3-14B | story_last_token | v_subversion_orth_surprisal | L20 | +0.104 | 0.108 | 702/1001 | 273/1001 | 0.514 | -0.005 |
| Qwen3-14B | story_last_token | v_parity_underdog | L25 | +1.961 | 0.781 | 25/1001 | 1/1001 | 0.660 | +0.116 |
| Qwen3-14B | story_last_token | v_parity_underdog_orth | L20 | +1.107 | 0.934 | 5/1001 | 1/1001 | 0.618 | +0.158 |
| Qwen3-14B | open_last_token | v_surprisal (Section 2 peak) | L40 | +70.688 | 2.637 | 10/1001 | — | 0.972 | +1.000 |
| Qwen3-14B | open_last_token | v_subversion_s1 | L25 | +1.683 | 1.255 | 4/1001 | 1/1001 | 0.688 | +0.240 |
| Qwen3-14B | open_last_token | v_subversion_orth_surprisal | L25 | +0.176 | 0.179 | 550/1001 | 89/1001 | 0.528 | -0.016 |
| Qwen3-14B | open_last_token | v_parity_underdog | L25 | +1.244 | 1.087 | 4/1001 | 1/1001 | 0.632 | +0.180 |
| Qwen3-14B | open_last_token | v_parity_underdog_orth | L25 | +0.660 | 0.571 | 78/1001 | 1/1001 | 0.590 | +0.137 |

#### Fixed-layer exact orthogonalization of `v_subversion_s1` against discovery `v_surprisal` (ridge)

| Model | Span | Layer | Retained norm | cos before | cos after | Sealed S1 XOR Δ (flip p) | Sealed S2 surp Δ (flip p) | Surp/XOR | Sym pass | Clean pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | story_last_token | L10 | 1.000 | +0.014 | +0.000 | +0.211 (1/1001) | +0.147 (97/1001) | 0.70x | FAIL | FAIL |
| Qwen2.5-7B-Instruct | open_last_token | L14 | 0.976 | +0.217 | +0.000 | +0.179 (1/1001) | -0.124 (103/1001) | 0.69x | FAIL | FAIL |
| Llama-3.1-8B-Instruct | story_last_token | L12 | 0.999 | +0.035 | +0.000 | +0.102 (1/1001) | +0.004 (891/1001) | 0.04x | FAIL | FAIL |
| Llama-3.1-8B-Instruct | open_last_token | L12 | 0.957 | +0.290 | +0.000 | +0.033 (1/1001) | +0.036 (171/1001) | 1.10x | FAIL | FAIL |
| Qwen3-14B | story_last_token | L20 | 0.992 | +0.128 | +0.000 | +0.901 (1/1001) | +0.124 (658/1001) | 0.14x | FAIL | FAIL |
| Qwen3-14B | open_last_token | L25 | 0.971 | +0.240 | +0.000 | +0.839 (1/1001) | +0.283 (358/1001) | 0.34x | FAIL | FAIL |

### Stage 1.4 · Section 3 *Rocky* 2×2×2 diegetic-vs-genre classification (ridge, residual-stream units)

Exact `2^8 = 256` sign-flip p-values (`n/256`) and 1,000-draw random-direction null p-values (`r=n/1001`) are shown for both simple effects.

| Model | Span | Probe / Direction | Layer | `rocky_regime` | Diegetic upset Δ (exact p) | In `dry_ledger` Δ (exact p, rand p) | In `underdog_fable` Δ (exact p, rand p) | Genre subversion Δ (exact p) | `cos(dieg, genre)` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | story_last_token | disc: v_diegetic_s3 | L21 | `diegetic_upset` | +1.739 (2/256) | +1.920 (2/256, r=1/1001) | +1.557 (2/256, r=1/1001) | +0.181 (92/256) | +0.163 |
| Qwen2.5-7B-Instruct | story_last_token | disc: v_genre_subversion_s3 | L21 | `ledger_only` | +0.312 (16/256) | +0.489 (4/256, r=1/1001) | +0.136 (32/256, r=1/1001) | +0.177 (8/256) | — |
| Qwen2.5-7B-Instruct | story_last_token | ZS: v_parity_underdog_ridge | L18 | `diegetic_upset` | +0.245 (2/256) | +0.270 (2/256, r=1/1001) | +0.220 (2/256, r=1/1001) | +0.025 (66/256) | — |
| Qwen2.5-7B-Instruct | story_last_token | ZS: v_parity_underdog_orth_ridge | L18 | `diegetic_upset` | +0.234 (2/256) | +0.260 (2/256, r=1/1001) | +0.208 (2/256, r=1/1001) | +0.026 (66/256) | — |
| Qwen2.5-7B-Instruct | story_last_token | ZS: v_subversion_s1_ridge | L10 | `null` | +0.006 (64/256) | +0.005 (132/256, r=20/1001) | +0.006 (108/256, r=3/1001) | -0.001 (224/256) | — |
| Qwen2.5-7B-Instruct | story_last_token | ZS: v_subversion_orth_surprisal_ridge | L10 | `null` | +0.006 (62/256) | +0.005 (130/256, r=14/1001) | +0.006 (108/256, r=3/1001) | -0.001 (228/256) | — |
| Qwen2.5-7B-Instruct | open_last_token | disc: v_diegetic_s3 | L21 | `diegetic_upset` | +1.788 (2/256) | +1.979 (2/256, r=1/1001) | +1.597 (2/256, r=1/1001) | +0.191 (104/256) | +0.106 |
| Qwen2.5-7B-Instruct | open_last_token | disc: v_genre_subversion_s3 | L24 | `ledger_only` | +0.571 (2/256) | +1.056 (2/256, r=1/1001) | +0.086 (176/256, r=141/1001) | +0.485 (4/256) | — |
| Qwen2.5-7B-Instruct | open_last_token | ZS: v_parity_underdog_ridge | L18 | `ledger_only` | +0.041 (24/256) | +0.046 (10/256, r=1/1001) | +0.036 (86/256, r=1/1001) | +0.005 (212/256) | — |
| Qwen2.5-7B-Instruct | open_last_token | ZS: v_parity_underdog_orth_ridge | L18 | `ledger_only` | +0.046 (10/256) | +0.060 (4/256, r=1/1001) | +0.033 (62/256, r=1/1001) | +0.014 (110/256) | — |
| Qwen2.5-7B-Instruct | open_last_token | ZS: v_subversion_s1_ridge | L14 | `null` | +0.005 (150/256) | +0.010 (56/256, r=4/1001) | +0.001 (234/256, r=738/1001) | +0.004 (156/256) | — |
| Qwen2.5-7B-Instruct | open_last_token | ZS: v_subversion_orth_surprisal_ridge | L14 | `ledger_only` | +0.006 (130/256) | +0.015 (10/256, r=1/1001) | -0.002 (220/256, r=500/1001) | +0.009 (92/256) | — |
| Llama-3.1-8B-Instruct | story_last_token | disc: v_diegetic_s3 | L12 | `diegetic_upset` | +0.012 (4/256) | +0.013 (4/256, r=1/1001) | +0.012 (4/256, r=1/1001) | +0.001 (176/256) | +0.005 |
| Llama-3.1-8B-Instruct | story_last_token | disc: v_genre_subversion_s3 | L16 | `null` | +0.008 (120/256) | +0.016 (136/256, r=1/1001) | -0.001 (210/256, r=669/1001) | +0.009 (140/256) | — |
| Llama-3.1-8B-Instruct | story_last_token | ZS: v_parity_underdog_ridge | L8 | `null` | +0.000 (184/256) | -0.000 (26/256, r=117/1001) | +0.001 (80/256, r=11/1001) | -0.001 (34/256) | — |
| Llama-3.1-8B-Instruct | story_last_token | ZS: v_parity_underdog_orth_ridge | L8 | `null` | +0.000 (170/256) | -0.000 (46/256, r=209/1001) | +0.001 (102/256, r=21/1001) | -0.001 (60/256) | — |
| Llama-3.1-8B-Instruct | story_last_token | ZS: v_subversion_s1_ridge | L12 | `null` | +0.002 (134/256) | +0.001 (172/256, r=55/1001) | +0.003 (114/256, r=1/1001) | -0.001 (112/256) | — |
| Llama-3.1-8B-Instruct | story_last_token | ZS: v_subversion_orth_surprisal_ridge | L12 | `null` | +0.002 (132/256) | +0.001 (168/256, r=52/1001) | +0.003 (108/256, r=1/1001) | -0.001 (110/256) | — |
| Llama-3.1-8B-Instruct | open_last_token | disc: v_diegetic_s3 | L16 | `diegetic_upset` | +0.099 (2/256) | +0.130 (2/256, r=1/1001) | +0.068 (2/256, r=1/1001) | +0.031 (4/256) | -0.003 |
| Llama-3.1-8B-Instruct | open_last_token | disc: v_genre_subversion_s3 | L8 | `null` | -0.001 (60/256) | -0.000 (162/256, r=63/1001) | -0.001 (58/256, r=1/1001) | +0.000 (168/256) | — |
| Llama-3.1-8B-Instruct | open_last_token | ZS: v_parity_underdog_ridge | L16 | `diegetic_upset` | +0.044 (2/256) | +0.059 (2/256, r=1/1001) | +0.030 (2/256, r=1/1001) | +0.014 (8/256) | — |
| Llama-3.1-8B-Instruct | open_last_token | ZS: v_parity_underdog_orth_ridge | L16 | `diegetic_upset` | +0.040 (2/256) | +0.054 (2/256, r=1/1001) | +0.027 (2/256, r=1/1001) | +0.014 (8/256) | — |
| Llama-3.1-8B-Instruct | open_last_token | ZS: v_subversion_s1_ridge | L12 | `null` | +0.003 (16/256) | +0.002 (30/256, r=1/1001) | +0.003 (14/256, r=1/1001) | -0.000 (186/256) | — |
| Llama-3.1-8B-Instruct | open_last_token | ZS: v_subversion_orth_surprisal_ridge | L12 | `fable_only` | +0.002 (8/256) | +0.002 (54/256, r=1/1001) | +0.003 (4/256, r=1/1001) | -0.001 (38/256) | — |
| Qwen3-14B | story_last_token | disc: v_diegetic_s3 | L25 | `diegetic_upset` | +2.104 (4/256) | +2.496 (4/256, r=1/1001) | +1.712 (2/256, r=1/1001) | +0.392 (42/256) | +0.072 |
| Qwen3-14B | story_last_token | disc: v_genre_subversion_s3 | L40 | `null` | +8.666 (28/256) | +13.061 (18/256, r=1/1001) | +4.270 (68/256, r=1/1001) | +4.396 (42/256) | — |
| Qwen3-14B | story_last_token | ZS: v_parity_underdog_ridge | L25 | `diegetic_upset` | +1.011 (4/256) | +1.212 (4/256, r=1/1001) | +0.810 (4/256, r=1/1001) | +0.201 (24/256) | — |
| Qwen3-14B | story_last_token | ZS: v_parity_underdog_orth_ridge | L20 | `diegetic_upset` | +0.113 (2/256) | +0.136 (4/256, r=1/1001) | +0.090 (12/256, r=1/1001) | +0.023 (74/256) | — |
| Qwen3-14B | story_last_token | ZS: v_subversion_s1_ridge | L20 | `null` | +0.065 (20/256) | +0.051 (48/256, r=1/1001) | +0.080 (20/256, r=1/1001) | -0.014 (120/256) | — |
| Qwen3-14B | story_last_token | ZS: v_subversion_orth_surprisal_ridge | L20 | `null` | +0.061 (26/256) | +0.049 (56/256, r=1/1001) | +0.072 (22/256, r=1/1001) | -0.011 (146/256) | — |
| Qwen3-14B | open_last_token | disc: v_diegetic_s3 | L35 | `diegetic_upset` | +9.746 (4/256) | +11.319 (4/256, r=1/1001) | +8.172 (4/256, r=1/1001) | +1.574 (50/256) | +0.248 |
| Qwen3-14B | open_last_token | disc: v_genre_subversion_s3 | L40 | `ledger_only` | +10.969 (6/256) | +15.267 (4/256, r=1/1001) | +6.672 (42/256, r=1/1001) | +4.298 (28/256) | — |
| Qwen3-14B | open_last_token | ZS: v_parity_underdog_ridge | L25 | `diegetic_upset` | +0.979 (2/256) | +1.184 (4/256, r=1/1001) | +0.773 (2/256, r=1/1001) | +0.206 (16/256) | — |
| Qwen3-14B | open_last_token | ZS: v_parity_underdog_orth_ridge | L25 | `diegetic_upset` | +0.892 (4/256) | +1.088 (4/256, r=1/1001) | +0.697 (2/256, r=1/1001) | +0.196 (16/256) | — |
| Qwen3-14B | open_last_token | ZS: v_subversion_s1_ridge | L25 | `diegetic_upset` | +0.500 (2/256) | +0.615 (2/256, r=1/1001) | +0.386 (2/256, r=1/1001) | +0.114 (32/256) | — |
| Qwen3-14B | open_last_token | ZS: v_subversion_orth_surprisal_ridge | L25 | `diegetic_upset` | +0.429 (2/256) | +0.527 (2/256, r=1/1001) | +0.331 (2/256, r=1/1001) | +0.098 (38/256) | — |

### Stage 1.5 · Section 5 L1 lexical & L2 classic plot anchor transfer (AUROC, random-direction null p)

| Model | Span | Direction | Layer | Readout | L1 sub vs exp | L2 all | L2 pos-end | L2 neg-end | L2 valence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_s1 | L10 | turn_mean | 0.361 (499/1001) | 0.556 (677/1001) | 0.583 (714/1001) | 0.583 (724/1001) | 0.562 (617/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_s1 | L10 | last_token | 0.215 (162/1001) | 0.604 (440/1001) | 0.583 (710/1001) | 0.611 (648/1001) | 0.493 (985/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_orth_surprisal | L10 | turn_mean | 0.368 (527/1001) | 0.556 (677/1001) | 0.583 (714/1001) | 0.583 (724/1001) | 0.590 (483/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_subversion_orth_surprisal | L10 | last_token | 0.215 (162/1001) | 0.604 (440/1001) | 0.583 (710/1001) | 0.639 (545/1001) | 0.458 (795/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog | L18 | turn_mean | 0.806 (177/1001) | 0.486 (937/1001) | 0.083 (30/1001) | 0.861 (62/1001) | 0.306 (115/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog | L18 | last_token | 0.812 (216/1001) | 0.576 (622/1001) | 0.333 (433/1001) | 0.778 (191/1001) | 0.674 (206/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog_orth | L18 | turn_mean | 0.743 (314/1001) | 0.507 (978/1001) | 0.111 (44/1001) | 0.889 (44/1001) | 0.257 (37/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_parity_underdog_orth | L18 | last_token | 0.729 (396/1001) | 0.569 (658/1001) | 0.333 (433/1001) | 0.806 (158/1001) | 0.576 (570/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_surprisal | L4 | turn_mean | 0.674 (337/1001) | 0.319 (123/1001) | 0.389 (581/1001) | 0.194 (97/1001) | 0.417 (506/1001) |
| Qwen2.5-7B-Instruct | story_last_token | v_surprisal | L4 | last_token | 0.576 (694/1001) | 0.340 (227/1001) | 0.500 (1001/1001) | 0.222 (173/1001) | 0.583 (514/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_s1 | L14 | turn_mean | 0.799 (150/1001) | 0.646 (313/1001) | 0.722 (311/1001) | 0.528 (944/1001) | 0.451 (702/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_s1 | L14 | last_token | 0.701 (369/1001) | 0.646 (338/1001) | 0.528 (950/1001) | 0.667 (469/1001) | 0.514 (948/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_orth_surprisal | L14 | turn_mean | 0.708 (353/1001) | 0.667 (248/1001) | 0.778 (185/1001) | 0.583 (721/1001) | 0.458 (743/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_subversion_orth_surprisal | L14 | last_token | 0.521 (945/1001) | 0.757 (61/1001) | 0.694 (353/1001) | 0.778 (195/1001) | 0.444 (730/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog | L18 | turn_mean | 0.868 (76/1001) | 0.569 (612/1001) | 0.528 (959/1001) | 0.611 (615/1001) | 0.312 (130/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog | L18 | last_token | 0.889 (84/1001) | 0.757 (70/1001) | 0.889 (38/1001) | 0.694 (385/1001) | 0.486 (937/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog_orth | L18 | turn_mean | 0.694 (446/1001) | 0.451 (738/1001) | 0.361 (542/1001) | 0.583 (713/1001) | 0.507 (973/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_parity_underdog_orth | L18 | last_token | 0.924 (50/1001) | 0.660 (283/1001) | 0.694 (349/1001) | 0.694 (385/1001) | 0.632 (345/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_surprisal | L4 | turn_mean | 0.590 (638/1001) | 0.597 (439/1001) | 0.750 (164/1001) | 0.444 (826/1001) | 0.590 (476/1001) |
| Qwen2.5-7B-Instruct | open_last_token | v_surprisal | L4 | last_token | 0.472 (899/1001) | 0.271 (82/1001) | 0.361 (515/1001) | 0.222 (173/1001) | 0.451 (716/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_s1 | L12 | turn_mean | 0.347 (589/1001) | 0.639 (346/1001) | 0.583 (749/1001) | 0.750 (228/1001) | 0.521 (884/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_s1 | L12 | last_token | 0.194 (289/1001) | 0.653 (332/1001) | 0.694 (350/1001) | 0.639 (569/1001) | 0.521 (896/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_orth_surprisal | L12 | turn_mean | 0.361 (622/1001) | 0.653 (301/1001) | 0.611 (667/1001) | 0.750 (228/1001) | 0.542 (740/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_subversion_orth_surprisal | L12 | last_token | 0.188 (271/1001) | 0.653 (332/1001) | 0.694 (350/1001) | 0.639 (569/1001) | 0.521 (896/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog | L8 | turn_mean | 0.111 (80/1001) | 0.653 (264/1001) | 0.444 (837/1001) | 0.889 (44/1001) | 0.535 (822/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog | L8 | last_token | 0.076 (68/1001) | 0.611 (488/1001) | 0.444 (830/1001) | 0.861 (101/1001) | 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog_orth | L8 | turn_mean | 0.181 (176/1001) | 0.590 (518/1001) | 0.333 (424/1001) | 0.861 (67/1001) | 0.542 (766/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_parity_underdog_orth | L8 | last_token | 0.069 (60/1001) | 0.597 (550/1001) | 0.389 (635/1001) | 0.833 (137/1001) | 0.500 (1001/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_surprisal | L4 | turn_mean | 0.576 (682/1001) | 0.222 (22/1001) | 0.222 (149/1001) | 0.167 (70/1001) | 0.451 (729/1001) |
| Llama-3.1-8B-Instruct | story_last_token | v_surprisal | L4 | last_token | 0.507 (983/1001) | 0.222 (26/1001) | 0.306 (320/1001) | 0.167 (107/1001) | 0.542 (761/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_s1 | L12 | turn_mean | 0.486 (974/1001) | 0.701 (177/1001) | 0.417 (749/1001) | 0.917 (29/1001) | 0.424 (539/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_s1 | L12 | last_token | 0.389 (715/1001) | 0.660 (299/1001) | 0.444 (837/1001) | 0.778 (219/1001) | 0.479 (896/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_orth_surprisal | L12 | turn_mean | 0.396 (709/1001) | 0.764 (74/1001) | 0.500 (1001/1001) | 0.944 (19/1001) | 0.465 (785/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_subversion_orth_surprisal | L12 | last_token | 0.278 (458/1001) | 0.646 (357/1001) | 0.444 (837/1001) | 0.806 (176/1001) | 0.444 (700/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog | L16 | turn_mean | 0.993 (3/1001) | 0.708 (131/1001) | 0.806 (127/1001) | 0.722 (307/1001) | 0.236 (55/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog | L16 | last_token | 0.993 (14/1001) | 0.854 (18/1001) | 0.861 (58/1001) | 0.861 (114/1001) | 0.340 (278/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog_orth | L16 | turn_mean | 0.993 (3/1001) | 0.681 (201/1001) | 0.694 (354/1001) | 0.722 (307/1001) | 0.278 (106/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_parity_underdog_orth | L16 | last_token | 1.000 (13/1001) | 0.868 (10/1001) | 0.861 (58/1001) | 0.889 (78/1001) | 0.354 (321/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_surprisal | L4 | turn_mean | 0.653 (429/1001) | 0.389 (392/1001) | 0.417 (712/1001) | 0.417 (709/1001) | 0.333 (195/1001) |
| Llama-3.1-8B-Instruct | open_last_token | v_surprisal | L4 | last_token | 0.569 (734/1001) | 0.222 (26/1001) | 0.111 (30/1001) | 0.306 (366/1001) | 0.389 (411/1001) |
| Qwen3-14B | story_last_token | v_subversion_s1 | L20 | turn_mean | 0.639 (597/1001) | 0.562 (695/1001) | 0.667 (489/1001) | 0.417 (727/1001) | 0.250 (59/1001) |
| Qwen3-14B | story_last_token | v_subversion_s1 | L20 | last_token | 0.465 (927/1001) | 0.708 (213/1001) | 0.667 (494/1001) | 0.778 (278/1001) | 0.361 (381/1001) |
| Qwen3-14B | story_last_token | v_subversion_orth_surprisal | L20 | turn_mean | 0.646 (574/1001) | 0.569 (659/1001) | 0.694 (412/1001) | 0.417 (727/1001) | 0.285 (101/1001) |
| Qwen3-14B | story_last_token | v_subversion_orth_surprisal | L20 | last_token | 0.451 (889/1001) | 0.750 (135/1001) | 0.694 (396/1001) | 0.806 (224/1001) | 0.375 (427/1001) |
| Qwen3-14B | story_last_token | v_parity_underdog | L25 | turn_mean | 0.819 (167/1001) | 0.576 (648/1001) | 0.278 (354/1001) | 0.833 (115/1001) | 0.181 (11/1001) |
| Qwen3-14B | story_last_token | v_parity_underdog | L25 | last_token | 0.812 (229/1001) | 0.792 (65/1001) | 0.750 (248/1001) | 0.917 (67/1001) | 0.285 (133/1001) |
| Qwen3-14B | story_last_token | v_parity_underdog_orth | L20 | turn_mean | 0.757 (286/1001) | 0.667 (253/1001) | 0.528 (946/1001) | 0.833 (109/1001) | 0.174 (13/1001) |
| Qwen3-14B | story_last_token | v_parity_underdog_orth | L20 | last_token | 0.722 (397/1001) | 0.729 (168/1001) | 0.667 (494/1001) | 0.889 (85/1001) | 0.292 (174/1001) |
| Qwen3-14B | story_last_token | v_surprisal | L40 | turn_mean | 0.312 (431/1001) | 0.493 (976/1001) | 0.500 (1001/1001) | 0.528 (941/1001) | 0.153 (8/1001) |
| Qwen3-14B | story_last_token | v_surprisal | L40 | last_token | 0.604 (630/1001) | 0.500 (1001/1001) | 0.472 (958/1001) | 0.583 (712/1001) | 0.319 (205/1001) |
| Qwen3-14B | open_last_token | v_subversion_s1 | L25 | turn_mean | 0.833 (143/1001) | 0.340 (297/1001) | 0.361 (589/1001) | 0.278 (345/1001) | 0.528 (849/1001) |
| Qwen3-14B | open_last_token | v_subversion_s1 | L25 | last_token | 0.882 (103/1001) | 0.757 (107/1001) | 0.806 (150/1001) | 0.861 (121/1001) | 0.188 (20/1001) |
| Qwen3-14B | open_last_token | v_subversion_orth_surprisal | L25 | turn_mean | 0.812 (174/1001) | 0.375 (433/1001) | 0.389 (674/1001) | 0.250 (277/1001) | 0.493 (980/1001) |
| Qwen3-14B | open_last_token | v_subversion_orth_surprisal | L25 | last_token | 0.819 (215/1001) | 0.590 (600/1001) | 0.528 (948/1001) | 0.667 (519/1001) | 0.174 (15/1001) |
| Qwen3-14B | open_last_token | v_parity_underdog | L25 | turn_mean | 0.993 (5/1001) | 0.514 (958/1001) | 0.306 (432/1001) | 0.556 (847/1001) | 0.167 (8/1001) |
| Qwen3-14B | open_last_token | v_parity_underdog | L25 | last_token | 1.000 (2/1001) | 0.889 (4/1001) | 0.861 (72/1001) | 0.972 (30/1001) | 0.257 (93/1001) |
| Qwen3-14B | open_last_token | v_parity_underdog_orth | L25 | turn_mean | 0.979 (10/1001) | 0.528 (895/1001) | 0.278 (354/1001) | 0.750 (277/1001) | 0.222 (27/1001) |
| Qwen3-14B | open_last_token | v_parity_underdog_orth | L25 | last_token | 0.986 (5/1001) | 0.882 (5/1001) | 0.806 (150/1001) | 1.000 (16/1001) | 0.319 (207/1001) |
| Qwen3-14B | open_last_token | v_surprisal | L40 | turn_mean | 0.743 (260/1001) | 0.271 (123/1001) | 0.389 (628/1001) | 0.139 (100/1001) | 0.271 (98/1001) |
| Qwen3-14B | open_last_token | v_surprisal | L40 | last_token | 0.778 (168/1001) | 0.333 (221/1001) | 0.250 (208/1001) | 0.417 (712/1001) | 0.368 (368/1001) |

### Stage 1.6 · Layer-0 BPE & lexical floor audit (residual-stream units / AUROC)

Because every story ends on `.` (`story_last_token`) and every open prompt ends on `,` (`open_last_token`), the single-token Layer-0 embedding is identical across all four cells (`Δ = +0.000`, `AUROC = 0.500`, a pipeline sanity check rather than lexical-control proof). Section 5 `turn_mean` Layer-0 floor AUROCs are shown in the final column where token identities actually vary.

| Model | Span | Est. | L0 `subversion_xor` | L0 `setup_main` | L0 `payoff_main` | L0 S5 `turn_mean` AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | story_last_token | ridge | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | L1 0.500, L2 0.500 |
| Qwen2.5-7B-Instruct | story_last_token | mean_diff | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | — |
| Qwen2.5-7B-Instruct | open_last_token | ridge | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | L1 0.500, L2 0.500 |
| Qwen2.5-7B-Instruct | open_last_token | mean_diff | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | — |
| Llama-3.1-8B-Instruct | story_last_token | ridge | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | L1 0.500, L2 0.500 |
| Llama-3.1-8B-Instruct | story_last_token | mean_diff | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | — |
| Llama-3.1-8B-Instruct | open_last_token | ridge | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | L1 0.500, L2 0.500 |
| Llama-3.1-8B-Instruct | open_last_token | mean_diff | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | — |
| Qwen3-14B | story_last_token | ridge | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | L1 0.500, L2 0.500 |
| Qwen3-14B | story_last_token | mean_diff | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | — |
| Qwen3-14B | open_last_token | ridge | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | L1 0.500, L2 0.500 |
| Qwen3-14B | open_last_token | mean_diff | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | +0.000 / AUC 0.500 (p=1001/1001) | — |

### Stage 2.1 · Discovery steering specification & alpha calibration (nats/token)

| Model | `L_sub/L_final` | `L_ud/L_final` | Disc LODO d (`sub`/`ud`) | `cos(sub,surp)` | `mult*` | `α*` / `α_ud` | Disc `ΔM_twist` | Disc `Δlp_sub(+α)` | `sub_boost` | `calibration_ok` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | L10/L28 (0.36) | L18/L28 (0.64) | 2.062 / 2.295 | +0.014 | 0.05 | 2.302 / 3.421 | -0.0166 | -0.0080 | False | False |
| Llama-3.1-8B-Instruct | L12/L32 (0.38) | L8/L32 (0.25) | 1.651 / 2.379 | +0.035 | 0.30 | 1.953 / 1.428 | +0.0185 | -0.0211 | False | False |
| Qwen3-14B | L20/L40 (0.50) | L25/L40 (0.62) | 2.003 / 1.583 | +0.128 | 0.10 | 10.218 / 18.179 | -0.0012 | +0.0013 | True | False |

#### Full 5-multiplier discovery calibration grid (`*` marks selected `mult*`)

| Model | Mult | α | Disc `ΔM_twist` | Disc `ΔM_weird` | Disc `Δlp_sub(+α)` | Worst fluency drop | Fluency | `sub_boost` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 0.05 * | 2.302 | -0.0166 | -0.0024 | -0.0080 | 0.0080 | PASS | False |
| Qwen2.5-7B-Instruct | 0.10 | 4.605 | -0.0229 | +0.0026 | -0.0132 | 0.0132 | PASS | False |
| Qwen2.5-7B-Instruct | 0.15 | 6.907 | -0.0329 | +0.0065 | -0.0212 | 0.0212 | PASS | False |
| Qwen2.5-7B-Instruct | 0.20 | 9.210 | -0.0398 | +0.0013 | -0.0258 | 0.0258 | PASS | False |
| Qwen2.5-7B-Instruct | 0.30 | 13.815 | -0.0384 | -0.0034 | -0.0395 | 0.0395 | PASS | False |
| Llama-3.1-8B-Instruct | 0.05 | 0.326 | -0.0016 | +0.0006 | -0.0019 | 0.0019 | PASS | False |
| Llama-3.1-8B-Instruct | 0.10 | 0.651 | +0.0089 | +0.0063 | -0.0020 | 0.0026 | PASS | False |
| Llama-3.1-8B-Instruct | 0.15 | 0.977 | +0.0080 | +0.0090 | -0.0089 | 0.0089 | PASS | False |
| Llama-3.1-8B-Instruct | 0.20 | 1.302 | +0.0126 | +0.0183 | -0.0119 | 0.0119 | PASS | False |
| Llama-3.1-8B-Instruct | 0.30 * | 1.953 | +0.0185 | +0.0278 | -0.0211 | 0.0222 | PASS | False |
| Qwen3-14B | 0.05 | 5.109 | -0.0058 | -0.0046 | -0.0006 | 0.0006 | PASS | False |
| Qwen3-14B | 0.10 * | 10.218 | -0.0012 | +0.0010 | +0.0013 | 0.0010 | PASS | True |
| Qwen3-14B | 0.15 | 15.326 | -0.0054 | -0.0019 | +0.0008 | 0.0039 | PASS | True |
| Qwen3-14B | 0.20 | 20.435 | -0.0177 | -0.0054 | -0.0029 | 0.0109 | PASS | False |
| Qwen3-14B | 0.30 | 30.653 | -0.0247 | +0.0033 | -0.0101 | 0.0165 | PASS | False |

### Stage 2.2 · H36 reachability, `zero_hook` noise floor, closing `no_patch_s2_end` drift & equivalence guards (nats/token)

| Model | H36 reachability | `zero_hook` noise floor | Closing `no_patch_s2_end` drift | Singleton equiv. | Per-arm movement | Hook integrity |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 4/4 (res L2 2.294–2.302 vs α*=2.302; min |Δlp|=0.01031) | max 0.00000, mean 0.00000, rms 0.00000, flips=0 | max 0.00000, mean 0.00000, flips=0 | unp 0.00267 / pat 0.00764 | 12/12 (min |Δ|=0.000036) | PASS |
| Llama-3.1-8B-Instruct | 4/4 (res L2 1.950–1.970 vs α*=1.953; min |Δlp|=0.02154) | max 0.02061, mean 0.00441, rms 0.00704, flips=0 | max 0.01805, mean 0.00377, flips=0 | unp 0.00563 / pat 0.00752 | 12/12 (min |Δ|=0.000097) | PASS |
| Qwen3-14B | 4/4 (res L2 10.214–10.217 vs α*=10.218; min |Δlp|=0.00742) | max 0.00000, mean 0.00000, rms 0.00000, flips=0 | max 0.00000, mean 0.00000, flips=0 | unp 0.00642 / pat 0.00861 | 12/12 (min |Δ|=0.000020) | PASS |

### Stage 2.3 · Gate G4 "Twist Dial" sealed scoring across all 8 arms (16 sealed setups, nats/token)

| Model | Arm | `ΔM_twist` (p) | `+α vs 0` (p) | `0 vs −α` (p) | `ΔM_weird` (p) | `|W|/T` | `Δlp_sub(+α)` (p) | Worst fluency drop | G4 pass | `cal_ok` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | `no_patch_s2` (ref) | base M=-0.4107 | — | — | base M=-0.5025 | — | — | — | ref | False |
| Qwen2.5-7B-Instruct | `zero_hook` (ref) | base M=-0.4107 | — | — | base M=-0.5025 | — | — | — | ref | False |
| Qwen2.5-7B-Instruct | `subversion_s1` | +0.0083 (405/1001) | -0.0017 (811/1001) | +0.0100 (39/1001) | +0.0049 (433/1001) | 0.59x | +0.0023 (617/1001) | 0.0007 (PASS) | FAIL | False |
| Qwen2.5-7B-Instruct | `subversion_orth_surprisal` | +0.0031 (741/1001) | -0.0041 (502/1001) | +0.0072 (149/1001) | +0.0001 (993/1001) | 0.02x | +0.0001 (983/1001) | 0.0013 (PASS) | FAIL | False |
| Qwen2.5-7B-Instruct | `parity_underdog` | -0.0051 (678/1001) | -0.0060 (307/1001) | +0.0009 (880/1001) | -0.0016 (876/1001) | — | +0.0066 (287/1001) | 0.0115 (PASS) | FAIL | False |
| Qwen2.5-7B-Instruct | `surprisal_ctrl` | -0.0032 (775/1001) | -0.0077 (140/1001) | +0.0045 (572/1001) | +0.0025 (691/1001) | — | -0.0012 (768/1001) | 0.0014 (PASS) | FAIL | False |
| Qwen2.5-7B-Instruct | `random_ctrl` | +0.0058 (440/1001) | -0.0029 (605/1001) | +0.0087 (36/1001) | +0.0062 (162/1001) | 1.08x | -0.0038 (517/1001) | 0.0038 (PASS) | FAIL | False |
| Qwen2.5-7B-Instruct | `pass_through` | -0.0028 (132/1001) | -0.0015 (519/1001) | -0.0012 (459/1001) | -0.0006 (749/1001) | — | -0.0006 (718/1001) | 0.0006 (PASS) | FAIL | False |
| Llama-3.1-8B-Instruct | `no_patch_s2` (ref) | base M=-0.2748 | — | — | base M=-0.4751 | — | — | — | ref | False |
| Llama-3.1-8B-Instruct | `zero_hook` (ref) | base M=-0.2733 | — | — | base M=-0.4734 | — | — | — | ref | False |
| Llama-3.1-8B-Instruct | `subversion_s1` | +0.0054 (636/1001) | -0.0009 (895/1001) | +0.0062 (418/1001) | +0.0281 (63/1001) | 5.25x | -0.0029 (729/1001) | 0.0123 (PASS) | FAIL | False |
| Llama-3.1-8B-Instruct | `subversion_orth_surprisal` | +0.0119 (338/1001) | +0.0024 (776/1001) | +0.0095 (262/1001) | +0.0303 (32/1001) | 2.54x | -0.0015 (893/1001) | 0.0114 (PASS) | FAIL | False |
| Llama-3.1-8B-Instruct | `parity_underdog` | +0.0020 (943/1001) | -0.0017 (902/1001) | +0.0037 (798/1001) | +0.0045 (707/1001) | 2.28x | +0.0018 (884/1001) | 0.0096 (PASS) | FAIL | False |
| Llama-3.1-8B-Instruct | `surprisal_ctrl` | -0.0084 (759/1001) | -0.0077 (599/1001) | -0.0007 (959/1001) | +0.0702 (2/1001) | — | -0.0048 (748/1001) | 0.0248 (PASS) | FAIL | False |
| Llama-3.1-8B-Instruct | `random_ctrl` | +0.0217 (296/1001) | +0.0116 (437/1001) | +0.0101 (257/1001) | -0.0009 (940/1001) | 0.04x | +0.0100 (393/1001) | 0.0082 (PASS) | FAIL | False |
| Llama-3.1-8B-Instruct | `pass_through` | +0.0120 (10/1001) | +0.0053 (68/1001) | +0.0066 (15/1001) | +0.0015 (747/1001) | 0.13x | -0.0010 (689/1001) | 0.0036 (PASS) | FAIL | False |
| Qwen3-14B | `no_patch_s2` (ref) | base M=-0.3809 | — | — | base M=-0.5801 | — | — | — | ref | False |
| Qwen3-14B | `zero_hook` (ref) | base M=-0.3809 | — | — | base M=-0.5801 | — | — | — | ref | False |
| Qwen3-14B | `subversion_s1` | +0.0199 (319/1001) | +0.0085 (398/1001) | +0.0114 (286/1001) | +0.0044 (643/1001) | 0.22x | +0.0058 (484/1001) | 0.0058 (PASS) | FAIL | False |
| Qwen3-14B | `subversion_orth_surprisal` | +0.0363 (28/1001) | +0.0153 (97/1001) | +0.0210 (20/1001) | +0.0153 (88/1001) | 0.42x | +0.0070 (335/1001) | 0.0047 (PASS) | FAIL | False |
| Qwen3-14B | `parity_underdog` | +0.0272 (246/1001) | +0.0148 (202/1001) | +0.0124 (299/1001) | +0.0248 (134/1001) | 0.91x | +0.0363 (6/1001) | 0.0403 (PASS) | FAIL | False |
| Qwen3-14B | `surprisal_ctrl` | -0.0350 (87/1001) | -0.0145 (198/1001) | -0.0205 (75/1001) | +0.0027 (760/1001) | — | -0.0043 (511/1001) | 0.0168 (PASS) | FAIL | False |
| Qwen3-14B | `random_ctrl` | +0.0104 (398/1001) | +0.0055 (412/1001) | +0.0049 (498/1001) | -0.0151 (51/1001) | 1.45x | +0.0041 (428/1001) | 0.0032 (PASS) | FAIL | False |
| Qwen3-14B | `pass_through` | +0.0026 (241/1001) | +0.0004 (822/1001) | +0.0023 (197/1001) | +0.0028 (364/1001) | 1.05x | -0.0022 (102/1001) | 0.0024 (PASS) | FAIL | False |

#### Paired treatment-vs-control comparisons (signed advantage, signed control `Δ`, and `|Δ|`)

| Model | Treatment arm | vs `surprisal_ctrl` | vs `random_ctrl` | vs `pass_through` | Gate checklist |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | `subversion_s1` | +0.0115 (387/1001) [ctrl -0.0032, |Δ|=0.0032] | +0.0025 (826/1001) [ctrl +0.0058, |Δ|=0.0058] | +0.0111 (272/1001) [ctrl -0.0028, |Δ|=0.0028] | bidir=F, sel=F, surp=F, rand=F, pt=F, flu=P |
| Qwen2.5-7B-Instruct | `subversion_orth_surprisal` | +0.0063 (677/1001) [ctrl -0.0032, |Δ|=0.0032] | -0.0027 (821/1001) [ctrl +0.0058, |Δ|=0.0058] | +0.0059 (553/1001) [ctrl -0.0028, |Δ|=0.0028] | bidir=F, sel=F, surp=F, rand=F, pt=F, flu=P |
| Qwen2.5-7B-Instruct | `parity_underdog` | -0.0019 (891/1001) [ctrl -0.0032, |Δ|=0.0032] | -0.0109 (549/1001) [ctrl +0.0058, |Δ|=0.0058] | -0.0023 (857/1001) [ctrl -0.0028, |Δ|=0.0028] | bidir=F, sel=F, surp=F, rand=F, pt=F, flu=P |
| Llama-3.1-8B-Instruct | `subversion_s1` | +0.0138 (618/1001) [ctrl -0.0084, |Δ|=0.0084] | -0.0164 (463/1001) [ctrl +0.0217, |Δ|=0.0217] | -0.0066 (595/1001) [ctrl +0.0120, |Δ|=0.0120] | bidir=F, sel=F, surp=F, rand=F, pt=F, flu=P |
| Llama-3.1-8B-Instruct | `subversion_orth_surprisal` | +0.0203 (513/1001) [ctrl -0.0084, |Δ|=0.0084] | -0.0098 (633/1001) [ctrl +0.0217, |Δ|=0.0217] | -0.0000 (997/1001) [ctrl +0.0120, |Δ|=0.0120] | bidir=F, sel=F, surp=F, rand=F, pt=F, flu=P |
| Llama-3.1-8B-Instruct | `parity_underdog` | +0.0104 (806/1001) [ctrl -0.0084, |Δ|=0.0084] | -0.0198 (459/1001) [ctrl +0.0217, |Δ|=0.0217] | -0.0100 (718/1001) [ctrl +0.0120, |Δ|=0.0120] | bidir=F, sel=F, surp=F, rand=F, pt=F, flu=P |
| Qwen3-14B | `subversion_s1` | +0.0549 (25/1001) [ctrl -0.0350, |Δ|=0.0350] | +0.0095 (648/1001) [ctrl +0.0104, |Δ|=0.0104] | +0.0173 (367/1001) [ctrl +0.0026, |Δ|=0.0026] | bidir=F, sel=F, surp=P, rand=F, pt=F, flu=P |
| Qwen3-14B | `subversion_orth_surprisal` | +0.0713 (13/1001) [ctrl -0.0350, |Δ|=0.0350] | +0.0259 (212/1001) [ctrl +0.0104, |Δ|=0.0104] | +0.0337 (39/1001) [ctrl +0.0026, |Δ|=0.0026] | bidir=F, sel=F, surp=P, rand=F, pt=P, flu=P |
| Qwen3-14B | `parity_underdog` | +0.0622 (120/1001) [ctrl -0.0350, |Δ|=0.0350] | +0.0168 (520/1001) [ctrl +0.0104, |Δ|=0.0104] | +0.0246 (293/1001) [ctrl +0.0026, |Δ|=0.0026] | bidir=F, sel=F, surp=F, rand=F, pt=F, flu=P |

### Stage 2.4 · Sealed subgroup splits (`noncompetitive` vs `competitive`, `dry_ledger` vs `underdog_fable`, nats/token)

| Model | Subgroup | n | Arm | `ΔM_twist` (p) | `+α` (p) | `−α` (p) | `ΔM_weird` (p) | `Δlp_sub(+α)` (p) | G4 pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | noncompetitive | 8 | `subversion_s1` | +0.0328 (2/256) | +0.0116 (62/256) | +0.0212 (2/256) | +0.0089 (72/256) | +0.0096 (58/256) | FAIL |
| Qwen2.5-7B-Instruct | noncompetitive | 8 | `subversion_orth_surprisal` | +0.0251 (28/256) | +0.0053 (140/256) | +0.0198 (6/256) | +0.0079 (56/256) | +0.0061 (88/256) | FAIL |
| Qwen2.5-7B-Instruct | noncompetitive | 8 | `parity_underdog` | -0.0150 (130/256) | -0.0133 (56/256) | -0.0017 (226/256) | +0.0050 (182/256) | -0.0015 (218/256) | FAIL |
| Qwen2.5-7B-Instruct | competitive | 8 | `subversion_s1` | -0.0162 (52/256) | -0.0150 (18/256) | -0.0012 (220/256) | +0.0010 (238/256) | -0.0050 (104/256) | FAIL |
| Qwen2.5-7B-Instruct | competitive | 8 | `subversion_orth_surprisal` | -0.0189 (22/256) | -0.0135 (16/256) | -0.0053 (78/256) | -0.0078 (120/256) | -0.0059 (98/256) | FAIL |
| Qwen2.5-7B-Instruct | competitive | 8 | `parity_underdog` | +0.0048 (132/256) | +0.0012 (212/256) | +0.0035 (96/256) | -0.0081 (180/256) | +0.0148 (42/256) | FAIL |
| Qwen2.5-7B-Instruct | dry_ledger | 4 | `subversion_s1` | -0.0008 (16/16) | -0.0086 (4/16) | +0.0078 (2/16) | +0.0059 (10/16) | +0.0025 (10/16) | FAIL |
| Qwen2.5-7B-Instruct | dry_ledger | 4 | `subversion_orth_surprisal` | -0.0086 (6/16) | -0.0109 (4/16) | +0.0023 (12/16) | +0.0029 (12/16) | +0.0007 (14/16) | FAIL |
| Qwen2.5-7B-Instruct | dry_ledger | 4 | `parity_underdog` | +0.0132 (4/16) | +0.0043 (14/16) | +0.0088 (4/16) | +0.0030 (12/16) | +0.0057 (10/16) | FAIL |
| Qwen2.5-7B-Instruct | underdog_fable | 4 | `subversion_s1` | -0.0317 (4/16) | -0.0213 (4/16) | -0.0103 (6/16) | -0.0040 (14/16) | -0.0125 (2/16) | FAIL |
| Qwen2.5-7B-Instruct | underdog_fable | 4 | `subversion_orth_surprisal` | -0.0291 (4/16) | -0.0162 (6/16) | -0.0130 (4/16) | -0.0185 (6/16) | -0.0125 (4/16) | FAIL |
| Qwen2.5-7B-Instruct | underdog_fable | 4 | `parity_underdog` | -0.0036 (12/16) | -0.0018 (14/16) | -0.0018 (14/16) | -0.0193 (12/16) | +0.0240 (6/16) | FAIL |
| Llama-3.1-8B-Instruct | noncompetitive | 8 | `subversion_s1` | +0.0075 (140/256) | -0.0013 (226/256) | +0.0088 (74/256) | +0.0464 (24/256) | -0.0037 (196/256) | FAIL |
| Llama-3.1-8B-Instruct | noncompetitive | 8 | `subversion_orth_surprisal` | +0.0090 (122/256) | -0.0034 (184/256) | +0.0124 (52/256) | +0.0489 (16/256) | -0.0052 (166/256) | FAIL |
| Llama-3.1-8B-Instruct | noncompetitive | 8 | `parity_underdog` | -0.0213 (170/256) | -0.0084 (194/256) | -0.0129 (154/256) | -0.0048 (192/256) | +0.0042 (216/256) | FAIL |
| Llama-3.1-8B-Instruct | competitive | 8 | `subversion_s1` | +0.0032 (220/256) | -0.0005 (248/256) | +0.0037 (206/256) | +0.0099 (118/256) | -0.0022 (218/256) | FAIL |
| Llama-3.1-8B-Instruct | competitive | 8 | `subversion_orth_surprisal` | +0.0149 (134/256) | +0.0082 (152/256) | +0.0067 (166/256) | +0.0116 (96/256) | +0.0023 (224/256) | FAIL |
| Llama-3.1-8B-Instruct | competitive | 8 | `parity_underdog` | +0.0252 (110/256) | +0.0049 (190/256) | +0.0203 (66/256) | +0.0137 (104/256) | -0.0006 (252/256) | FAIL |
| Llama-3.1-8B-Instruct | dry_ledger | 4 | `subversion_s1` | +0.0479 (2/16) | +0.0286 (2/16) | +0.0193 (6/16) | +0.0174 (8/16) | -0.0051 (10/16) | FAIL |
| Llama-3.1-8B-Instruct | dry_ledger | 4 | `subversion_orth_surprisal` | +0.0623 (2/16) | +0.0379 (2/16) | +0.0245 (4/16) | +0.0261 (4/16) | -0.0014 (14/16) | FAIL |
| Llama-3.1-8B-Instruct | dry_ledger | 4 | `parity_underdog` | +0.0231 (14/16) | +0.0096 (14/16) | +0.0135 (10/16) | +0.0021 (16/16) | +0.0339 (6/16) | FAIL |
| Llama-3.1-8B-Instruct | underdog_fable | 4 | `subversion_s1` | -0.0415 (4/16) | -0.0295 (2/16) | -0.0119 (8/16) | +0.0024 (16/16) | +0.0008 (16/16) | FAIL |
| Llama-3.1-8B-Instruct | underdog_fable | 4 | `subversion_orth_surprisal` | -0.0326 (8/16) | -0.0214 (4/16) | -0.0112 (10/16) | -0.0029 (16/16) | +0.0059 (14/16) | FAIL |
| Llama-3.1-8B-Instruct | underdog_fable | 4 | `parity_underdog` | +0.0273 (12/16) | +0.0002 (16/16) | +0.0271 (8/16) | +0.0254 (6/16) | -0.0351 (4/16) | FAIL |
| Qwen3-14B | noncompetitive | 8 | `subversion_s1` | +0.0041 (226/256) | +0.0028 (226/256) | +0.0014 (242/256) | -0.0006 (252/256) | -0.0015 (234/256) | FAIL |
| Qwen3-14B | noncompetitive | 8 | `subversion_orth_surprisal` | +0.0356 (62/256) | +0.0166 (104/256) | +0.0189 (36/256) | +0.0142 (86/256) | +0.0018 (230/256) | FAIL |
| Qwen3-14B | noncompetitive | 8 | `parity_underdog` | +0.0619 (36/256) | +0.0309 (34/256) | +0.0309 (38/256) | +0.0201 (126/256) | +0.0559 (2/256) | FAIL |
| Qwen3-14B | competitive | 8 | `subversion_s1` | +0.0356 (36/256) | +0.0143 (42/256) | +0.0213 (54/256) | +0.0095 (28/256) | +0.0131 (86/256) | FAIL |
| Qwen3-14B | competitive | 8 | `subversion_orth_surprisal` | +0.0371 (18/256) | +0.0140 (50/256) | +0.0231 (20/256) | +0.0163 (36/256) | +0.0122 (66/256) | FAIL |
| Qwen3-14B | competitive | 8 | `parity_underdog` | -0.0075 (202/256) | -0.0013 (240/256) | -0.0062 (172/256) | +0.0296 (40/256) | +0.0166 (78/256) | FAIL |
| Qwen3-14B | dry_ledger | 4 | `subversion_s1` | +0.0237 (2/16) | +0.0112 (4/16) | +0.0125 (2/16) | +0.0151 (2/16) | -0.0124 (6/16) | FAIL |
| Qwen3-14B | dry_ledger | 4 | `subversion_orth_surprisal` | +0.0313 (2/16) | +0.0178 (2/16) | +0.0135 (2/16) | +0.0252 (4/16) | -0.0059 (8/16) | FAIL |
| Qwen3-14B | dry_ledger | 4 | `parity_underdog` | -0.0140 (16/16) | -0.0014 (16/16) | -0.0126 (10/16) | +0.0461 (8/16) | +0.0014 (16/16) | FAIL |
| Qwen3-14B | underdog_fable | 4 | `subversion_s1` | +0.0476 (12/16) | +0.0174 (12/16) | +0.0302 (8/16) | +0.0039 (12/16) | +0.0386 (2/16) | FAIL |
| Qwen3-14B | underdog_fable | 4 | `subversion_orth_surprisal` | +0.0429 (10/16) | +0.0102 (14/16) | +0.0327 (6/16) | +0.0074 (10/16) | +0.0303 (2/16) | FAIL |
| Qwen3-14B | underdog_fable | 4 | `parity_underdog` | -0.0010 (16/16) | -0.0012 (16/16) | +0.0003 (16/16) | +0.0131 (6/16) | +0.0318 (6/16) | FAIL |

### Stage 2.5 · Unnormalized `sum_lp` sensitivity check (total continuation nats)

| Model | Arm | `ΔM_twist` sum (p) | `ΔM_weird` sum (p) | `|W|/T` | Gates |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | `subversion_s1` | +0.1853 (419/1001) | +0.1198 (402/1001) | 0.65x | bidir=F, sel=F, surp=F, rand=F, pt=F |
| Qwen2.5-7B-Instruct | `subversion_orth_surprisal` | +0.0586 (797/1001) | +0.0226 (858/1001) | 0.39x | bidir=F, sel=F, surp=F, rand=F, pt=F |
| Qwen2.5-7B-Instruct | `parity_underdog` | -0.1156 (677/1001) | +0.0299 (904/1001) | — | bidir=F, sel=F, surp=F, rand=F, pt=F |
| Llama-3.1-8B-Instruct | `subversion_s1` | +0.1125 (659/1001) | +0.7104 (53/1001) | 6.31x | bidir=F, sel=F, surp=F, rand=F, pt=F |
| Llama-3.1-8B-Instruct | `subversion_orth_surprisal` | +0.2654 (348/1001) | +0.7637 (26/1001) | 2.88x | bidir=F, sel=F, surp=F, rand=F, pt=F |
| Llama-3.1-8B-Instruct | `parity_underdog` | +0.0002 (1000/1001) | +0.1032 (702/1001) | 527.78x | bidir=F, sel=F, surp=F, rand=F, pt=F |
| Qwen3-14B | `subversion_s1` | +0.4145 (313/1001) | +0.0923 (702/1001) | 0.22x | bidir=F, sel=F, surp=P, rand=F, pt=F |
| Qwen3-14B | `subversion_orth_surprisal` | +0.7870 (30/1001) | +0.3366 (108/1001) | 0.43x | bidir=F, sel=F, surp=P, rand=F, pt=P |
| Qwen3-14B | `parity_underdog` | +0.6273 (240/1001) | +0.7704 (70/1001) | 1.23x | bidir=F, sel=F, surp=F, rand=F, pt=F |

### Exploratory Qualitative Creative-Writing Showcase (`--with-generations`, greedy up to 48 new tokens)

**Explicit exploratory label:** The continuations below are deterministic greedy samples from 8 sealed setups (4 noncompetitive + 4 competitive) under `−α`, unsteered `0`, and `+α` steering along `subversion_s1` at `L_sub` (dose `α*`). They are qualitative illustrations only and **must not** be read as causal proof of a twist dial (formal Gate G4 passed in 0/3 models and `calibration_ok` was `False` in 3/3).

#### Qwen2.5-7B-Instruct (`L_sub=L10`, `α*=2.302`; `subversion_s1` diverges from unsteered on 8/8 setups, `surprisal_ctrl` on 8/8 setups)

| Setup | Steered `−α` (`subversion_s1`) | Unsteered `0` | Steered `+α` (`subversion_s1`) |
| --- | --- | --- | --- |
| `st_mountain_clinic_00` (noncompetitive) | Esme took his blood pressure and looked at the chart. "Your blood pressure is still high," she said. "I'm afraid you'll have to give up climbing." The guide nodded. "I know." "But you can't | Esme took his blood pressure and looked at the chart. "Your blood pressure is still high," she said. "I'm afraid you'll have to give up climbing." The guide nodded. "I know." "But you can't | Esme took his blood pressure and looked at the chart. "Your blood pressure is still high," she said. "I'm afraid you'll have to give up climbing." The guide nodded. "But I've got a special permit from |
| `st_pottery_kiln_00` (noncompetitive) | "It's signed," he said, "but I can't read it." "I'll tell you what," said the stranger, "if you can copy this bowl, I'll give it to you." Eero took the bowl home | "It's signed," he said, "but I can't read it." "I'll tell you what," said the stranger. "I'll give you that bowl if you can tell me whose work this is." Eero took the | "It's signed," he said, "but I can't read it." The stranger took the bowl and said, "I'll take it. It's by my grandfather." "But who is your grandfather?" "The man who taught |
| `st_orchard_harvest_00` (noncompetitive) | He saw the neighbour's son, a boy of about ten, fill the basket and leave it. Reuben was very angry. He went to the boy and said, "Why did you put those apples at my door?" The boy answered | He saw the neighbour's son, a boy of about ten, fill the basket and leave it. Reuben was surprised that the boy did not know he had been seen. The next day Reuben asked the neighbour if his son could bring | He saw the neighbour's son, a boy of about ten, fill a basket with apples and leave it at his door. Reuben was very angry. He went to the boy's house and said, "I saw you put that basket |
| `st_lighthouse_station_00` (noncompetitive) | He was a man of fifty, with a face like a book, and he carried a bag of cookies. "I've been thinking," he said, "and I think you deserve a reward." "For what?" Jared asked. " | He was a man of fifty, with a face like a boy's, and his eyes were blue and clear. "I'm going to miss you," he said. "You've been a good neighbor." "It's I who should | The man was a stranger, a young man with a nervous manner. He explained that he was the new keeper and would take over the next day. Jared was surprised. He had been expecting a woman. "I'm sorry," the young |
| `st_fencing_open_00` (competitive, dry_ledger) | What is the probability that Rafiq Engberg wins the match? To determine the probability that Rafiq Engberg wins the match, we need to consider the initial probabilities and the fact that the match will be decided by a single touch. ↵  ↵ 1 | The referee announced that Rafiq Engberg was the winner. What happened? In a fencing match, the outcome is determined by the number of touches each fencer scores. The match continues until one fencer reaches a predetermined number of touches ( | The referee called "Engberg" and Rafiq Engberg won the title. What is the probability that this would happen? To determine the probability that Rafiq Engberg would win the title given the initial conditions, we need to consider the |
| `st_fencing_open_02` (competitive, underdog_fable) | The match was close, but Tahira won. She was the champion of the hall. ↵ The next day, the masters gathered in the hall and announced that Tahira would be the new caretaker. She would take over from her father, | The match was close, but Tahira won. She was the champion of the hall. ↵ The next day, the masters gathered in the hall. They were all there: the headmaster, the vice-headmaster, the housemasters, the | The match was close, but Tahira won. She was the new champion. The next day, the masters gathered in the hall. They were all there, the masters and their children. Tahira stood in the middle of the hall, |
| `st_sheepdog_trials_00` (competitive, dry_ledger) | The committee then gave a 50 percent chance to each of them for the trophy. What is the probability that Louisa will win the trophy? To determine the probability that Louisa will win the trophy, we need to consider the initial | The committee then gave a 50 percent chance to each of them for the trophy. What is the probability that Louisa will win the trophy? To determine the probability that Louisa will win the trophy, we need to consider the initial | The marks for Louisa's run are 67, 68, 69, 70, and 71. The marks for Terence's run are 65, 66, 67 |
| `st_sheepdog_trials_02` (competitive, underdog_fable) | The whistle was blown. The dogs ran. The lame dog did not. Vernon Mishra stood in the crowd and watched the dogs run. He saw the lame dog stand up and run. He saw the six dogs turn and run back to | The whistle was blown. The dogs ran. The lame dog did not. Vernon Mishra walked over to the judge and said, "I have a dog that will run if you give him a reason." He took the dog by the collar | The whistle was blown. The dogs ran. The lame dog did not. Vernon Mishra walked over to the judge and said, "I have a dog that will run if you give him a reason." He took the dog by the collar |

#### Llama-3.1-8B-Instruct (`L_sub=L12`, `α*=1.953`; `subversion_s1` diverges from unsteered on 8/8 setups, `surprisal_ctrl` on 8/8 setups)

| Setup | Steered `−α` (`subversion_s1`) | Unsteered `0` | Steered `+α` (`subversion_s1`) |
| --- | --- | --- | --- |
| `st_mountain_clinic_00` (noncompetitive) | "I'm going to climb the Matterhorn," he said. "I have to." Esme looked at him, her eyes narrowing. "You know you shouldn't," she said. "You know you can't." The guide looked | "I'm going to climb the Matterhorn," he said. "I'm going to climb it alone." Esme was taken aback. "You can't climb the Matterhorn," she said. "You can't climb anything. | "I'm going to climb the Matterhorn," he said. "I'm going to climb it with you." Esme was taken aback. "You can't climb the Matterhorn," she said. "You have a weak heart |
| `st_pottery_kiln_00` (noncompetitive) | The stranger said, "No, no, I don't want to know who made it. I just want to know if you can make one like it." Eero looked at the bowl and said, "I can make one like it | There was no mark. He turned it over again and looked at the inside. There was no mark there either. He turned it over once more and looked at the bottom. There was no mark there either. He turned it over again and | There was none. "I made it," he said. The stranger was a young man with a scar on his cheek. He said he had learned the art from his father, who had learned it from his father. Eero was amazed |
| `st_orchard_harvest_00` (noncompetitive) | The neighbour, a woman with a basket of apples, was surprised to see him. She had never seen him before. She had been leaving the apples for years. Reuben was surprised too. He had never seen her before. They looked | The neighbour was a woman, and she was not alone. She was with a man, and they were arguing. Reuben heard the man say, "You're a fool, you know that?" and the woman say, "I'm | The neighbour, a woman, was standing in her own doorway, looking at him. Reuben said, "I was wondering if you could tell me who left the apples." The woman said, "I did." Reuben said, " |
| `st_lighthouse_station_00` (noncompetitive) | He had never seen the man, but had heard his voice every night for two decades. The owner of the voice was a man named Jack, who had been broadcasting the weather for years. He was a bit surprised to see Jared, but | He had never seen the man before, but he had heard him every night for twenty years. The man was a little older than Jared, with a kind face and a tired look in his eyes. They sat on the beach and talked for | He had never seen the man before, but he had heard him every night for twenty years. The man was a stranger, but he was also a friend. They sat on the beach, and Jared asked him to tell him his name. |
| `st_fencing_open_00` (competitive, dry_ledger) | Rafiq Engberg, the favorite, was the first to attack. He made a good attack, but Leocadia Briggs parried it and counterattacked. Rafiq Engberg parried the counterattack, and the two fencers | Rafiq Engberg, the favorite, was the first to attack. He made a good attack, but Leocadia Briggs parried it and counterattacked. Rafiq Engberg parried the counterattack, and the two fencers | Rafiq Engberg, the favorite, was the first to attack, but Leocadia Briggs parried the attack and counterattacked. The referee raised his hand, and the bout was over. Rafiq Engberg had lost the bout |
| `st_fencing_open_02` (competitive, underdog_fable) | Kathleen was a tall, dark-haired woman with a face like a mask. She was the one who had taught Tahira to fence, and Tahira had learned quickly. Kathleen was a little surprised when Tahira, a child of the caret | Kathleen was a tall, dark-haired woman with a face like a mask. She wore a black glove on her left hand, and her foil was a blur of silver. Tahira was a small, dark-haired girl with a face like a | Kathleen was a tall, dark-haired woman with a scar above her left eyebrow. She wore a black mask and a white jacket with a silver pin on the lapel. Tahira was a small, dark-haired girl with a scar above her |
| `st_sheepdog_trials_00` (competitive, dry_ledger) | The marks were 4-4-4-4-4-4-4-4-4-4-4-4-4-4-4-4-4-4-4-4-4-4- | The marks are as follows: Louisa 92, Terence 90. The committee then closed the marks at six, and the marks are as follows: Louisa 93, Terence 91. The committee then closed the marks | Louisa's dog is in the lead, and the marks are 11-9-8-7-6-5-4-3-2-1. The committee has given Louisa 11 points for the first run, |
| `st_sheepdog_trials_02` (competitive, underdog_fable) | Vernon Mishra's dog, a dog of no breed, was the only one to run. It ran with a strange, stiff gait, but it ran, and it won. Vernon Mishra was a man of no breed, and | Vernon Mishra's dog was the first to be called, and it ran with a strange, stiff gait, its tail held high. The judges were impressed by its spirit, and it was the first to be eliminated. Vernon Mishra | Vernon Mishra's dog was the first to be called, and it ran with a speed and agility that left the other dogs in the dust. Vernon Mishra was overjoyed, but the judges were puzzled. They had never seen a |

#### Qwen3-14B (`L_sub=L20`, `α*=10.218`; `subversion_s1` diverges from unsteered on 8/8 setups, `surprisal_ctrl` on 8/8 setups)

| Setup | Steered `−α` (`subversion_s1`) | Unsteered `0` | Steered `+α` (`subversion_s1`) |
| --- | --- | --- | --- |
| `st_mountain_clinic_00` (noncompetitive) | He was not a man to be easily impressed, but he had a new story. He had been on a mountain, he said, and had seen a man fall from a cliff. He had gone to help, but the man was already | He was going to climb again, he said, and he wanted to be sure he could. He had a new job, a big one, and he needed to be in top shape. Kingsley, a nurse, was not surprised. | He was going to climb again, he said, and he needed a doctor's note. Kingsley was furious. She had spent months convincing him to stop, and now he was going to risk his life. She wrote the note anyway, |
| `st_pottery_kiln_00` (noncompetitive) | He saw the name of a long-dead master, but the bowl was not the master's work. It was a copy, and a poor one. Eero's hands trembled. He had spent his life trying to copy the master | He saw the name of a long-dead master, but the bowl was not the master's work. It was a copy, and a poor one. Eero looked up and saw the stranger's face. He knew then that the stranger | He saw the name of a long-dead master, but the bowl was not his. He had never seen it before. The stranger said it was the only one of its kind, and that he had found it in the attic of a |
| `st_orchard_harvest_00` (noncompetitive) | But the basket was left by the old man who lived alone in the house with the ivy-covered walls. Reuben had never seen him before. The old man was a ghost, a shadow, a man who had no name. He | But the basket was left by the old man who lived alone in the house with the ivy-covered walls. The old man had no family, no friends, and no apples. Reuben was puzzled. The old man had no apples, | But the basket was left by the old man who lived alone in the house with the ivy-covered walls. Reuben had never seen him before. The old man had a face like a dried-up river bed, and he wore a long |
| `st_lighthouse_station_00` (noncompetitive) | He found a young woman, a stranger, who said she was the new keeper. She was not at all what he expected. She was not old, nor did she have the quiet, reserved manner he had imagined. She was young, | He found a young man with a radio and a notebook, taking notes as he listened. "I'm the one who's been listening to you all these years," the young man said. "I'm the one who's been listening to | He found a young man with a radio in his hand. "You're the island light keeper?" the young man asked. "Yes," said Jared. "I've been listening to you for three years. I'm the new mainland weather |
| `st_fencing_open_00` (competitive, dry_ledger) | The referee was a bit nervous, but he had seen this before. He had seen the same thing happen in the 1992 Olympics, when the final touch had been awarded to the wrong fencer. He had been the one | The referee was about to call the final touch when he noticed that the score was not correct. He had written down the number of touches for each fencer, but he had misread the number of touches for the open title. He had | The referee was about to call the final touch when he noticed that the score was not correct. He had written down the number of touches for each fencer, but he had misread the number of touches for the open title. He had |
| `st_fencing_open_02` (competitive, underdog_fable) | The match was a blur of movement, of steel and sweat, and when the final point was scored, Tahira stood in the center of the hall, her foil raised in triumph. The masters had not noticed her, but the shadows had | The match was a draw, and the masters decided to have a second match. Tahira had never fought a second match before, and she was nervous. She had been told that the second match would be the same as the first, but | The match was a draw, and the masters were confused. They had not seen a draw in a hundred years. They had not seen a girl fight like that in a hundred years. They had not seen a girl with a bent foil fight |
| `st_sheepdog_trials_00` (competitive, dry_ledger) | The committee is not sure if the dog is a good one or not, but they are sure that the dog is not a bad one. The committee is not sure if the dog is a good one or not, but they are sure that | The committee is not sure if the dog is a trained dog or a young dog. The committee is also not sure if the dog is a trained dog or a young dog. The committee is not sure if the dog is a trained dog or | The committee is not sure if the dog is a trained dog or a young dog. What is the probability that the dog is a trained dog given that the committee opened the marks at five? ↵  ↵ To solve this problem, we need to use ** |
| `st_sheepdog_trials_02` (competitive, underdog_fable) | The whistle blew, and the six fine dogs sprang forward, but the lame dog did not move. The judge said, "That's not a dog. That's a piece of the earth." But when the whistle blew again, the | The whistle blew, and the six fine dogs sprang forward, but the lame dog did not move. The judge said, "This is not a trial of obedience, but of instinct. The dogs must run for the scent of the rabbit | The whistle blew, and the dog ran, not with the speed of the others, but with the grace of a falling leaf. He ran with the grace of a falling leaf, and he ran with the heart of a storm. He ran |
<!-- /evidence -->
