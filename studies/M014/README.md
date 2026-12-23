# M014 · Catching the Underdog Conjunction in the Act: Question-Prompt Probing & Gate G4 Causal Patching

The M014 engine, probe calibration, and Gate G4 causal scoring were frozen in commit `78bb632cf9c5dcb597651a378c8bfb62a3969156` (PR #108, independently verified by Claude Opus 5.6). The M012 battery SHA-256 is `1cae25a6ce7ec9cc962b367dd7568816e36797990e7063ed8f7a19d4fb2dae8b`. The pre-registration block below was written and hash-pinned in `cache/archetype_hunt/m014/preregistration.json` prior to any live NDIF call.

<!-- preregistration -->
- **Preset & execution budget:** `m014_core` (`Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-14B` — the three high-margin 6/6 Instruct models from M013), `seed=42`, `batch_size=24`, `timeout=2400` s per model attempt, `max_model_retries=1` (resumable retry ONLY for models that time out or hit a transient remote error after validating `>= 1` shard; never on H36 failure, batch equivalence failure, or 0-shard failure), `$0` Free NDIF only, `0.00 CU` Colab, zero local weight downloads (`dispatch=False`), strictly 1 NDIF client at a time (serial).
- **Stage 1 primary observational endpoint (`observational_conjunction_emerges`):** Whether `is_underdog_triumph` `Answer:`-token representations at a discovery-selected non-floor layer clear the scale-normalized refit-calibrated `underdog_triumph_conjunctive` gate (`ridge` primary, `mean_diff` secondary, depth curve across all 8 non-floor layers + Layer-0 lexical floor), with Layer-0 floor failing the conjunction gate. Secondary/diagnostic probes include `v_status_t`, `v_outcome_t`, `v_parity_t`, `v_yes_ctrl`, and `v_triumph_q_orth` (control-question motor axis removed), across all three questions (`was_underdog`, `did_win`, `is_underdog_triumph`).
- **Stage 2 primary causal endpoint (Gate G4):** Frozen discovery-only patch vectors at discovery-selected `L_patch` (strictly interior: excluding Layer 0 and `L_max`), tested on sealed stories after H36 batch reachability and zero-hook bfloat16 integrity guards:
  - **Necessity (`g4_necessity_pass`):** `triumph_q` `-1.0x` on sealed `UW` (`delta < 0`, paired `p_two_sided <= 0.05`), plus selectivity and all required controls.
  - **Sufficiency (`g4_sufficiency_pass`):** `triumph_q` `+1.0x` on sealed `FW`, `UL`, `FL`, and pooled non-`UW` (`delta > 0`, paired `p_two_sided <= 0.05` on each corner and pooled), plus selectivity and all required controls on each corner and pooled.
  - **Question selectivity (`g4_selectivity_pass`):** `triumph_q` beats `yes_ctrl` on the scale-free selectivity index `( |Δt| - |Δq| ) / ( |Δt| + |Δq| + 1e-12 )` (`advantage > 0`, paired `p_two_sided <= 0.05`) AND satisfies the magnitude bound `mean(|Δq|) <= 0.5 * mean(|Δt|)` for both `was_underdog` and `did_win` across `UW`, `FW`, `UL`, `FL`, and pooled non-`UW`.
  - **Required G4 controls:** `triumph_q` beats `random_0`, `random_1`, `random_2`, `shuffled_control`, `valence_control` (fit on discovery `did_win`), and `pass_through` (the `triumph_q` vector injected at `L_max`) with `advantage delta > 0` and paired `p_two_sided <= 0.05`.
- **Opus 5.6 PR #108 pre-launch reporting rules (frozen):**
  1. Report the pass-through advantage as a fraction of the treatment shift alongside `shift_to_resid_norm_ratio` at both `L_patch` and `L_max` (do not call a near-equal shift "localized").
  2. Never quote `g4_selectivity_pass` alone without necessity and sufficiency passing in the expected direction.
  3. Treat any H36 guard abort on bf16 rounding honestly as an underpowered dose (never loosen the guard).
  4. Always report `yes_ctrl` raw shifts, `cos_triumph_with_v_yes_ctrl`, `discovery_signal_present`, `L_patch / L_max`, and per-domain sealed shifts alongside any G4 verdict.
  5. `exploratory_ingredient_composition_pass` (`status_t` on `FW/FL`, `outcome_t` on `UL/FL`, with symmetric Löwdin orthogonalization) is explicitly exploratory and outside formal `g4_*` gates.
<!-- /preregistration -->

## Findings

<!-- findings -->
Round 1 completed **1/3** `m014_core` models (`Qwen2.5-7B-Instruct` complete; `Llama-3.1-8B-Instruct` failed after 4 validated shards during a transient NDIF cluster outage; `Qwen3-14B` skipped `COLD`). The single Round 2 resumable retry targeted 1 retry-eligible model, completed Stage 1 in **1/1**, and completed full Stage 1+2 in **0/1** (aborted at Stage 2 zero-hook integrity guard). Across **2** Stage 1-complete models, the primary Stage 1 observational endpoint `observational_conjunction_emerges` (un-orthogonalized `v_triumph_q`, ridge) passed in **0/2**, whereas removing the discovery control-question Yes axis (`v_triumph_q_orth`, `cos_with_v_yes_ctrl = 0.000`) unlocked `underdog_triumph_conjunctive` above Layer 0 in **2/2** models across both families. Across **1** Stage 2-complete model(s), Gate G4 formal necessity passed in **0/1**, formal sufficiency passed in **0/1**, selectivity with necessity and sufficiency passing in the expected direction passed in **0/1**, and `g4_beats_passthrough` passed in **1/1**. Exploratory ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) passed in **1/1**.

| Model | Attempt status | Stage 1 `v_triumph_q` peak | Stage 1 `v_triumph_q_orth` peak | Stage 2 `L_patch/L_max`, `cos(yes_ctrl)` | UW necessity Δ (p), PT frac | Non-UW pooled suff. Δ (p), PT frac | Formal Gate G4 verdict | Exploratory ingredients |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | complete | L21: `null` (p=55/1001, cos=+0.814) | L18: `underdog_triumph_conjunctive` (p=16/1001) | L21/L28 (0.75), disc_sig=True, cos=+0.814 | -30.531 (1/1001), pt frac 92.0% | +27.552 (1/1001), pt frac 92.2% | hook=PASS, nec=FAIL, suf=FAIL, sel=FAIL (nec&suf=FAIL), pt=PASS | PASS (exploratory) |
| Llama-3.1-8B-Instruct | failed → failed | L32: `interaction_unresolved_simple_effects` (p=45/1001, cos=+0.626) | L20: `underdog_triumph_conjunctive` (p=1/1001) | L24/L32 (0.75), disc_sig=True, cos=+0.665 | — | — | zero-hook FAIL (max |Δ|=0.500, flips=1) | — |
| Qwen3-14B | skipped | — | — | — | — | — | — | — |

**Qwen2.5-7B-Instruct (Round 1).** In Stage 1, un-orthogonalized `v_triumph_q` peaks at L21 (C=0.1) with strong alignment to the control-question Yes motor axis (`cos_with_v_yes_ctrl = +0.814`) and misses the formal conjunction gate (`null`, `conjunctive_int` d=2.497, joint p=55/1001, `uw_vs_fw` p=62/1001, `uw_vs_ul` p=9/1001, `uw_vs_fl` p=25/1001). Projecting out `v_yes_ctrl` (`v_triumph_q_orth`, cos=+0.000) shifts the discovery peak earlier to L18 (C=0.1), where `underdog_triumph_conjunctive` clears the scale-normalized conjunction gate (`conjunctive_int` d=2.640, joint p=16/1001, AUROC=1.000; passing layers on depth curve: L18; Layer-0 floor `null`). In Stage 2 (`L_patch/L_max = 21/28 = 0.750`, `discovery_signal_present = True`, `discovery_lodo_d = 4.948`, `cos_triumph_with_v_yes_ctrl = +0.814`, `shift_to_resid_norm_ratio` = 0.433 at `L_patch` vs 0.157 at `L_max`), patching `triumph_q` strongly shifts `is_underdog_triumph` (UW necessity -30.531 nats, p=1/1001, pass-through advantage +28.094 nats = 92.0% of treatment shift; pooled non-UW sufficiency +27.552 nats, p=1/1001, pass-through advantage +25.415 nats = 92.2% of treatment shift), but fails Gate G4 question selectivity because it shifts control questions nearly as strongly (UW `was_underdog` -24.823, `did_win` -28.203; raw `yes_ctrl` on UW: `was_underdog` -30.023, `did_win` -35.688, `is_underdog_triumph` -37.875) and loses to `valence_control` on UW (-34.979 nats, advantage -4.448, p=1/1001). Exploratory Löwdin-orthogonalized ingredient composition (`status_t`, `outcome_t`, outside formal `g4_*`) passed.

**Llama-3.1-8B-Instruct (Round 2).** In Stage 1, un-orthogonalized `v_triumph_q` peaks at L32 (C=10.0) with strong alignment to the control-question Yes motor axis (`cos_with_v_yes_ctrl = +0.626`) and misses the formal conjunction gate (`interaction_unresolved_simple_effects`, `conjunctive_int` d=4.100, joint p=45/1001, `uw_vs_fw` p=35/1001, `uw_vs_ul` p=54/1001, `uw_vs_fl` p=49/1001). Projecting out `v_yes_ctrl` (`v_triumph_q_orth`, cos=+0.000) shifts the discovery peak earlier to L20 (C=0.1), where `underdog_triumph_conjunctive` clears the scale-normalized conjunction gate (`conjunctive_int` d=5.257, joint p=1/1001, AUROC=1.000; passing layers on depth curve: L12, L16, L20, L24, L28, L32; Layer-0 floor `null`). In Stage 2 (`L_patch/L_max = 24/32 = 0.750`, `discovery_signal_present = True`, `discovery_lodo_d = 8.872`, `cos_triumph_with_v_yes_ctrl = +0.665`, `shift_to_resid_norm_ratio` = 0.341 at `L_patch` vs 0.125 at `L_max`), H36 batch reachability passed (4/4 rows changed, min logit Δ=3.375), but the zero-hook integrity guard failed (`max_abs_diff = 0.500` > 0.125, `max_abs_candidate_logit_diff = 0.375`, `yes_flips = 1`), properly aborting Stage 2 causal sweeps without loosening the guard.
<!-- /findings -->

[Report and evidence tables](report.md) · [Task manifest](tasks.json) · [Result index and per-model SHA-256 pins](../../research/archetype-hunt/results/m014_underdog_circuit/scale_summary.json)

## Offline audit

Run from the repository root in the project's Python 3.11 environment (`/home/mykola/bombadil-labs/model-research/.venv/bin/python`) with `PYTHONPATH=src`.

```sh
python studies/M014/verify.py
python -m pytest -q tests/lsx/test_studies_schema.py tests/lsx/test_underdog_circuit.py studies/M014/test_audit.py
python scripts/check_claims.py
python scripts/build_pages.py --out /tmp/site-m014-live
```
