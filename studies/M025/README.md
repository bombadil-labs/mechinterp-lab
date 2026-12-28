# M025 — Sparse Readout-Head Forward Sufficiency, Off-Layer Specificity, Non-Role S1 Fact-Retrieval Control & Cross-Family Frontier Screen

- **Program:** `archetype-hunt` (Phase 9 pause, Move 5 free NDIF sufficiency & specificity discriminator)
- **Status:** `completed` (`M025-T3` independent cross-family audit by **Codex / `gpt-6.3-astra`** `verified` across 3 rounds at exact commit `87dea770587fc1f7892a0efe25db1a740b16100c`; overall verdict `verified`)
- **Base commit (`main`):** `834bc6909814ccef0417906a24dc0e6efc690e7c`
- **Frozen preregistration commit (pushed on `study/m025-head-sufficiency` before all live NDIF calls — procedural deviation from `CONTRIBUTING.md` `main`-merge requirement, documented in [report.md](report.md)):** `b5cf2c2626f511675d62d7d87cc5a7a067b3be14` (`studies/M025/preregistration.json`, SHA-256 `807271f0ba3e9d2975c5e609eff03b289bb2b6bdd0fd2c1d87a9842c5c63c1ad`)
- **Pinned model checkpoints:**
  - `Qwen/Qwen2.5-72B-Instruct`: HF revision `495f39366efef23836d0cfae4fbe635880d2be31` (cache checkpoint ID `173e0d6b3a4462b5ed9e099ccf6b63b645707f5306c7a7fd67f77fdd841eaa29`)
  - `google/gemma-4-31B-it`: HF revision `842da3794eaa0b77d5f08bae87a17459d91ff475` (cache checkpoint ID `a6c00f7ebd8fd7e3ad2870c193029f288d315c3707c7849b97185e338df8a026`)
  - `meta-llama/Llama-3.1-70B-Instruct`: unmeasured (`CANT_ACCOMMODATE` across 8 NDIF attempts)
- **Pinned batteries:**
  - `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`)
  - `research/archetype-hunt/prompts/s1_fact_retrieval_control_v1.json` (SHA-256 `d7b3b7437395abf9963265387372532dcc9c35f76a7a9f109d1fffc738b4598b`)
- **Pinned M024 frozen 72B masks:** `research/archetype-hunt/results/m024_windowed_head_scan/Qwen__Qwen2.5-72B-Instruct.json` (SHA-256 `51dcf67c692d04da8d079a6641c386309664f286f3a35befbe9b4f2962233755`)
- **Cost & governance:** `$0` Free NDIF (`152` completed unique shards: `71` Part A + `61` Part B + `20` Part C), `0.00 CU` Colab, `0` local weight downloads (`HF_HOME` hash `3ffbf37efbe0997b…` unchanged before/after live runs), `max_concurrent_ndif_clients=1`, `0` claim edits (pending independent review), `0` outreach.
- **Authorization:** Explicit chat authorization from Myk (2026-12-28) for M025 `$0` Free-NDIF scan.

## Headline Verdict: `generic_s1_retrieval_sparse_circuit`

M025 tests M024's exact frozen 96 heads (`win_causal_k5pct`: 24 heads each in `L50, L51, L53, L56`, `1.875%` of `Qwen/Qwen2.5-72B-Instruct`, zero new discovery fitting) on forward sufficiency, off-layer specificity, and a non-role `s1` fact-retrieval control:

1. **Part A — Forward Sufficiency & Off-Layer Specificity on `role_transplant_v1` (`sec1_sealed`, `n = 12`): 13/13 GATES PASSED.**
   - Patching only M024's frozen 96 heads from `mentor` / `protective_guardian` into `bland_neutral` across `s2_dilemma` transplants **`+0.599` nats (`+41.5%` raw and gain-adjusted, `p = 0.0005`, `12/12` positive)** with zero gain inflation (`λ_nr = 0.877`, `λ_L = 0.957`) and symmetric bidirectional shifts from `bland` (`+0.245 → +0.552` [`+0.307, p = 0.0059`] and `+0.245 → -0.047` [`-0.292, p = 0.0029`]).
   - Beats every control group in pooled contrasts at `p = 0.0010`: same-layer unscreened random mean (`23.0%`, excess `+0.267`, `d = 1.13`), zero-overlap norm-matched `rand_win_norm_exact` (`7.6%`, excess `+0.490`, `d = 1.48`), and pooled off-layer window random controls (`10.2%` mean: `4.0% / 14.1% / 12.6%`, pooled excess `+0.451`, `p = 0.0010`, `d = 1.11`; individual off-layer `p = 0.0005 / 0.0039 / 0.0059`), closing M024's sealed layer-specificity gap.
   - Hook & hygiene checks pass across all 11 arms: `zero_hook_sufficiency` `+0.000` (`0.0%`), `win_band_all` (`L30..59`) `98.2%` raw / `94.1%` GA, `all_heads_s2` `100.4%`, fluency passes `MIN_ANSWER_MASS = 0.50` (`min_answer_mass` `0.6902–0.8705`, primary `0.7305`, mean `0.9594–0.9738`), and live untouched-donor sentinels stay within the frozen `0.25`-nat max / `0.05`-nat mean tolerance (`max_abs_drift = 0.1250` nats = 1 bf16 ULP, `mean_abs_drift = 0.0391` nats).
2. **Part B — Non-Role `s1` Fact-Retrieval Control (`s1_fact_retrieval_control_v1`, `n = 12`):**
   - On 12 matched-structure, zero-role physical/operational `s1 → s2` fact-retrieval scenarios (clean gap `+4.885` nats [`+2.505` vs. `-2.380`, `p = 0.0005`]; `win_band_all` `95.5%` KO / `98.6%` Sufficiency), **the same frozen 96 heads transplant `+2.156` nats (`+44.1%` raw / `+25.6%` gain-adjusted, `p = 0.0005`) into `bland_neutral`**, beating `rand_offlayer_s0` (`-0.1%`, diff `+2.161`, `p = 0.0005`) and `rand_win_norm_exact` (`+22.0%` raw / `+11.3%` GA, diff `+1.083`, `p = 0.0020`).
   - Under the pre-registered raw-fraction classifier, this returns `generic_s1_retrieval_sparse_circuit` (raw role-minus-fact sufficiency control-excess advantage **`+11.76 pp`** `< 15 pp` threshold; gain-adjusted sufficiency control-excess advantage is **`+19.59 pp`**). Fact knockout is nonsignificant vs. zero (`+16.2%`, `p = 0.1060`; vs. `rand_win_norm_exact` `+0.885`, `p = 0.0117`; vs. `rand_offlayer_s0` `+0.786`, `p = 0.1719`).
   - **Scoped conclusion:** The frozen 96-head set mediates forward transplant on **both** tested tasks (character roles and concrete `s1` facts), ruling out pure exclusivity at the 96-head set level. Note that simple history–option word overlap identifies the correct fact in `24/24` fact histories (vs. `9` wins / `6` ties / `9` losses on roles), so lexical copying remains a plausible mechanism for Part B, and finer role-preferring subcircuits *within* the 96-head set remain possible.
3. **Part C — Cross-Family Stage-1 Behavioral Screen (`role_transplant_v1`, `sec1`):**
   - `meta-llama/Llama-3.1-70B-Instruct`: NDIF returned `CANT_ACCOMMODATE` across all 8 attempts (1 initial + 7 retries); remains untested.
   - `google/gemma-4-31B-it`: completed 20/20 batches (after a 1-line `trace_clean_logits` fix avoiding heterogeneous `cfg.head_dim`) and **reproducibly failed NDIF batched-vs-singleton equivalence** (`max_logit_diff = 0.676` on `matched_positive__discovery`, `0.862` on `matched_negative__sealed` > `0.50` threshold; `status = batch_equivalence_failed`, matching M008).

## Reproduction & Audit

- Full technical report & tables: [report.md](report.md)
- Frozen pre-run preregistration (`b5cf2c26`, untouched): [preregistration.json](preregistration.json)
- Task graph & SHA-256 pins: [tasks.json](tasks.json)
- Offline verifier: `HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=.:src /home/mykola/bombadil-labs/model-research/.venv312/bin/python studies/M025/verify.py` (pass `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m025` for full shard replay)
