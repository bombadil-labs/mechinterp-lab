# M025 — Sparse Readout-Head Forward Sufficiency, Off-Layer Specificity, Non-Role S1 Fact-Retrieval Control & Cross-Family Frontier Screen

- **Program:** `archetype-hunt` (Phase 9 pause, Move 5 free NDIF sufficiency & specificity discriminator)
- **Status:** `completed` (independent cross-family review `M025-T3` by `codex` / `gpt-6.3-astra` pending)
- **Base commit (`main`):** `834bc6909814ccef0417906a24dc0e6efc690e7c`
- **Frozen preregistration commit (pushed before all live NDIF calls):** `b5cf2c2626f511675d62d7d87cc5a7a067b3be14` (`studies/M025/preregistration.json`, SHA-256 `807271f0ba3e9d2975c5e609eff03b289bb2b6bdd0fd2c1d87a9842c5c63c1ad`)
- **Pinned batteries:**
  - `research/archetype-hunt/prompts/role_transplant_v1.json` (SHA-256 `553676ea9f416f0b7f4271ff2f0a03e8e74b2e3d75e71928f2982927dd7b6927`)
  - `research/archetype-hunt/prompts/s1_fact_retrieval_control_v1.json` (SHA-256 `d7b3b7437395abf9963265387372532dcc9c35f76a7a9f109d1fffc738b4598b`)
- **Pinned M024 frozen 72B masks:** `research/archetype-hunt/results/m024_windowed_head_scan/Qwen__Qwen2.5-72B-Instruct.json` (SHA-256 `51dcf67c692d04da8d079a6641c386309664f286f3a35befbe9b4f2962233755`)
- **Cost & governance:** `$0` Free NDIF, `0.00 CU` Colab, `0` local weight downloads (`HF_HOME` hash `3ffbf37efbe0997b…` byte-identical before and after all live invocations), `max_concurrent_ndif_clients=1`, `0` claim edits (pending independent review), `0` outreach.
- **Authorization:** Explicit chat authorization from Myk (2026-12-28) for M025 `$0` Free-NDIF scan.

## Headline Verdict: `generic_s1_retrieval_sparse_circuit`

M025 resolves all three questions left open by M024 using M024's exact frozen 96 heads (`win_causal_k5pct`: 24 heads each in `L50, L51, L53, L56`, `1.875%` of `Qwen/Qwen2.5-72B-Instruct`, zero new discovery fitting):

1. **Part A — Forward Sufficiency & Layer Specificity on `role_transplant_v1` (`sec1_sealed`, `n = 12`): 13/13 GATES PASSED.**
   - Patching only M024's frozen 96 heads from `mentor` / `protective_guardian` into `bland_neutral` across `s2_dilemma` transplants **`+0.599` nats (`+41.5%` raw AND `+41.5%` gain-adjusted, `p = 0.0005`, `12/12` scenarios positive)** with zero gain inflation (`λ_nr = 0.877`, `λ_L = 0.957`) and symmetric bidirectional shifts from `bland` (`+0.245 → +0.552` [`+0.307, p = 0.0059`] and `+0.245 → -0.047` [`-0.292, p = 0.0029`]).
   - Beats every control group at `p = 0.0010`: same-layer unscreened random mean (`23.0%`, excess `+0.267`, `d = 1.13`), zero-overlap norm-matched `rand_win_norm_exact` (`7.6%`, excess `+0.490`, `d = 1.48`), and **all three off-layer window random controls individually and pooled (`10.2%` mean: `4.0% / 14.1% / 12.6%`, excess `+0.451`, `p = 0.0010`, `d = 1.11`)** — closing M024's layer-specificity gap.
   - Hook & reachability checks pass cleanly: `zero_hook_sufficiency` `+0.000` (`0.0%`), `win_band_all` (`L30..59`) `98.2%` raw / `94.1%` GA, `all_heads_s2` `100.4%`, `11/11` fluency and live donor zero-drift sentinels PASS.
2. **Part B — Non-Role `s1` Fact-Retrieval Control (`s1_fact_retrieval_control_v1`, `n = 12`): DECISIVELY RULES OUT A DEDICATED ARCHETYPE MODULE.**
   - On 12 matched-structure, zero-role physical/operational `s1 → s2` fact-retrieval scenarios (metric vs. inch bolts, diesel vs. petrol, radio channel 4 vs. 9, etc.; clean gap `+4.885` nats, `p = 0.0005`; `win_band_all` `95.5%` KO / `98.6%` Sufficiency), **M024's exact same 96 "role" heads transplant `+2.156` nats (`+44.1%` raw, `p = 0.0005`) of pure physical facts into `bland_neutral`** — virtually identical to their `+41.5%` role sufficiency — crushing `rand_offlayer_s0` (`-0.1%`, `p = 1.000`, diff `+2.161`, `p = 0.0005`) and `rand_win_norm_exact` (`+22.0%`, diff `+1.083`, `p = 0.0020`).
   - Knockout on facts is smaller (`+16.2%`, `p = 0.106`) than on roles (`51.3%` in M024), consistent with the `3.4×` larger redundant factual gap (`+4.89` vs. `+1.44` nats), whereas forward transplant exposes that the same 96 heads in `L50/51/53/56` act as a **general-purpose `s1 → s2` long-range context-retrieval circuit**, not a character-archetype-specific module.
3. **Part C — Cross-Family Stage-1 Behavioral Screen (`role_transplant_v1`, `sec1`):**
   - `meta-llama/Llama-3.1-70B-Instruct`: NDIF returned `CANT_ACCOMMODATE` across all 8 retries (cluster full; remains untested).
   - `google/gemma-4-31B-it`: completed 20/20 batches after a 1-line Part-C-only bugfix avoiding heterogeneous `cfg.head_dim` access in `trace_clean_logits`, and **reproducibly failed NDIF batched-vs-singleton equivalence** (`max_logit_diff = 0.676` on `matched_positive__discovery`, `0.862` on `matched_negative__sealed` > `0.50` threshold; `status = batch_equivalence_failed`, matching M008).

## Reproduction & Audit

- Full technical report & tables: [report.md](report.md)
- Frozen pre-run preregistration (`b5cf2c26`, untouched): [preregistration.json](preregistration.json)
- Task graph & SHA-256 pins: [tasks.json](tasks.json)
- Offline verifier: `HF_HUB_OFFLINE=1 HF_HOME=/home/mykola/bombadil-labs/model-research/cache/hf PYTHONPATH=.:src /home/mykola/bombadil-labs/model-research/.venv312/bin/python studies/M025/verify.py` (pass `--cache /home/mykola/bombadil-labs/model-research/cache/archetype_hunt/m025` for full shard replay)
