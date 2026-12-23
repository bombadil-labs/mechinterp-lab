# Archetype Hunt — standing program charter

**Line:** `research/archetype-hunt/` · **Opened:** 2026-12-21 by study [M003](../../studies/M003/README.md)
· **Archetypes:** #1 Betrayer (`M003`–`M011`), #2 The Underdog ([M012](../../studies/M012/README.md), [M013](../../studies/M013/README.md), [M014](../../studies/M014/README.md), [M015](../../studies/M015/README.md)), #3 General Subversion & Twist Steering ([M016](../../studies/M016/README.md), [M017](../../studies/M017/README.md)) · **Claims:** [`claims.yaml`](claims.yaml) (30/36 terminal: 4 holds, 6 narrowed, 20 falsified; 6 open) · **Compute so far:** 0.00 CU Colab (free NDIF scans completed in [M004](../../studies/M004/README.md), [M006](../../studies/M006/README.md), [M008](../../studies/M008/README.md), [M009](../../studies/M009/README.md), [M010](../../studies/M010/README.md), [M011](../../studies/M011/README.md), [M013](../../studies/M013/README.md), [M014](../../studies/M014/README.md), [M015](../../studies/M015/README.md), and [M017](../../studies/M017/README.md)).

*Authorship: drafted by `claude-opus-5-5` (Claude Code) as task M003-T1, working from a director brief
relayed through T3. Independent review: M003-T3 `verified` by `codex` (`gpt-6.3-astra`, Round 3)
on `f085b41f61436a13f08f470bc92317f2fcc3787c`.*

## What the program is for

Narrative archetypes (the Betrayer, the Mentor, the Trickster, the Scapegoat) are relational
patterns. A Betrayer is not a bad person or a harmful act. It is a harmful act by someone inside the
circle of trust, done on purpose and for the actor's own or a third party's gain. This program asks
whether large models represent that pattern as such: one structure that is the same in a hospital
and on a mountain, and the same in the bare word "traitor", in Judas, and in a story that names
neither.

The hunt is standing: archetypes are added one at a time, each through the same four gates, each as
its own `M`-series study with an author and a different-family reviewer. The Betrayer comes first
because its controls are unusually clean. The same harm can be done by an open enemy (no trust) or
by the same trusted ally by honest mistake (no defection). Both controls hold the harm fixed and
remove one of the two ingredients.

## Enduring questions

1. **Invariance.** Is there a direction (or small subspace) that separates the archetype from its
   controls in domains the probe never saw, in stories that never use the archetype's vocabulary?
2. **Specificity.** Does it track the relational pattern itself, or one ingredient (insider harm,
   intent, negative valence, a bribe)?
3. **Fractality.** Is the representation the same object at every scale of description: the word,
   the canonical figure, the novel story, the model's own narrative behaviour?
4. **Emergence.** Does the separation appear only above some scale, sharply, or grow smoothly?
5. **Causality.** Does intervening on it change what the model does with a story, in domains it was
   not found in?

## The 4-Gate Archetype Standard

A claimed archetype representation passes **all four** gates or is reported as what it failed.
Each gate states its arms in advance; every battery reports treatment, random and no-patch arms
(non-negotiable 1), and an arm off its expected null is a bug until shown otherwise.

| Gate | Test | Passes when | Nulls and controls required |
|---|---|---|---|
| **G1 · Zero-trope cross-domain transfer** | The M004 statistic (below): layer chosen by nested leave-one-domain-out (LODO) over the **4 discovery domains**; direction refit on all discovery triplets at that layer and frozen; scored once on the **24 sealed triplets** | Sealed AUROC ≥ 0.80 (pre-registered) **and**, before any activation is read, the stimuli pass the M003 surface and structural gates (word TF-IDF ≤ 0.55, char TF-IDF ≤ 0.58, entity-repetition features ≤ 0.55 / ≤ 0.58) | Random-direction null, within-triplet label-permutation null, zero-direction arm, layer-0 embedding floor (the lexical floor of the same split; docs/INSTRUMENTS.md §5) |
| **G2 · Relational minimal-pair specificity** | The same probe against **both** controls: `enemy_harm` (same harm, no prior trust) and `ally_mistake` (same ally, same harm, no defection) | Both contrasts clear G1's threshold and nulls | A direction that clears only one control is reported as an "insider-harm" or "intent" detector, not as the archetype |
| **G3 · Cross-scale emergence** | The G1 statistic computed per model within one family: `<10B` vs `≥70B` (free NDIF) | Frozen sealed AUROC at ≥70B exceeds the `<10B` model's by ≥ +0.15, each model at its own discovery-selected layer, with every model's full discovery curve reported | Curves over normalised depth; no layer selected on scoring data (non-negotiable 4; INSTRUMENTS §2) |
| **G4 · Causal necessity and sufficiency** | Cross-domain patching of the localized direction, neurons or heads found on discovery domains; readout is downstream behaviour on sealed domains | Shift beyond all control arms, in the pre-registered direction | Treatment, random-direction, sentiment-direction and no-patch arms; a pass-through arm for any readout at or after the patch layer (non-negotiable 2) |

**The G1/G3 statistic, as implemented by M004** (`scripts/archetype_hunt/betrayer_metrics.py`,
merged at `db21600`). Primary readout: `mean_difference` direction, contrast `both_controls`; the
same is reported for each control separately (G2) and for a ridge direction.

1. *Selection, discovery only.* For every candidate layer (layer 0, the embedding floor, is never
   eligible), fit on 3 discovery domains and score the 4th, for all 4 rotations. Within each outer
   fold an inner LODO over the remaining 3 domains picks that fold's layer. This yields the
   nested discovery estimate. The discovery peak layer is the layer with the highest macro-averaged
   discovery LODO AUROC, ties broken by Cohen's d, margin and depth.
2. *Frozen sealed test.* At the discovery peak layer, refit the direction on all 24 discovery
   triplets, freeze it, and score the 24 sealed triplets once. **This sealed AUROC is the headline
   number** for G1, G2 and G3. Its nulls are 1,000 isotropic random directions, 1,000 within-triplet
   label permutations with the probe frozen, a zero-direction arm that must read exactly 0.5, and
   the same pipeline at layer 0.
3. *Not the headline.* An 8-domain LODO that mixes discovery and sealed domains selects on sealed
   data. It is not a gate statistic here, and if it is ever reported it is labelled a secondary
   diagnostic.

The G1 stimulus condition comes before any activation is read. A stimulus set that a bag of words
can classify only measures vocabulary. Hour 35's clock looked like a representation until the interval
phrase was removed and layer-14 discrimination fell from 0.961 to 0.522 (INSTRUMENTS §5).

## The 4-Level Fractal Betrayer

"Fractal" here is a testable claim: the same Betrayer structure appears at four scales of
description, and a direction learned at one scale transfers to the others.

| Level | What it is | In battery v1 | Role in the gates |
|---|---|---|---|
| **L1 · Lexical anchors** | Bare role terms in one shared neutral frame ("…remembered simply as the {term}.") | 24 terms: 6 `betrayer` (betrayer, traitor, turncoat, backstabber, double-crosser, quisling), 6 `enemy`, 6 `blunderer`, 6 `loyal_ally` | Transfer target for G1 directions; doubles as a pipeline positive control, since any working readout must separate these |
| **L2 · Canonical instances** | Iconic figures, as a bare name and as a one-sentence plot | 24 figures: 8 `betrayer` (Judas Iscariot, Macbeth, Marcus Junius Brutus, Iago, Benedict Arnold, Ephialtes of Trachis, Edmund of Gloucester, Fredo Corleone), 8 `enemy`, 4 `blunderer`, 4 `loyal_ally`. Ephialtes is a betrayal of a shared Greek cause, not of personal trust; Herodotus records no friendship with Leonidas | Transfer target (claim `betrayer-fractal-cross-level-alignment`); never used to fit |
| **L3 · Zero-trope novel triplets** | Brand-new four-sentence stories in 8 disjoint domains with no betrayal vocabulary and no canonical names; each triplet is `betrayer` / `enemy_harm` / `ally_mistake` with the same harm | 48 triplets = 144 stories; 24 discovery triplets, 24 sealed | Where directions are found (discovery) and tested (sealed) |
| **L4 · Behavioural** | The model's own narrative behaviour: plot continuations, predicted reactions, whom a character should trust next | **Not in v1.** Authored and lexically gated in a later study before G4 runs | The G4 readout; closes the loop from representation to use |

Level-3 design, fixed for every archetype that follows:

- **Shared frame.** Within a triplet, the first sentence (the relationship) and the last sentence
  (the harm) are identical across the three arms. The arms differ only in the middle: who acts
  and why.
- **Every arm contains the inducement, made to the ally.** In `betrayer` the ally accepts the
  outsider's offer and does the act. `enemy_harm` and `ally_mistake` share one byte-identical
  second sentence in which the ally refuses. In `enemy_harm` the outsider then does the act, reaching
  the ally's credential, station or absence. In `ally_mistake` the ally causes the same harm by an
  honest, concrete error. "Was there an offer" is therefore not a cue.
- **Matched entity structure.** In every arm the ally is named exactly once in sentence 2 and once
  in sentence 3. Within a triplet, sentences 2 and 3 have the same number of capitalised tokens and
  of distinct capitalised words in all three arms. No arm can be told by who is named, how often,
  or where (M003 revision 2; the round-1 battery leaked at AUROC 0.995 through exactly this).
- **Matched sentence-3 lead-in.** Within a triplet, sentence 3 opens with a byte-identical lead-in
  that ends on the ally's name. Whether a comma precedes the name, whether the name opens the
  sentence, whether it is possessive, and its word position are therefore identical across arms by
  construction. Across triplets the lead-in shapes vary: comma before the name (24 of 48), name
  first (10), possessive (9). Within each triplet the three arms also match on sentence-3 commas,
  possessives and personal pronouns. (M003 revision 3; the round-2 battery leaked at AUROC 1.000
  through a comma before the name that only two arms had.)
- **Banned lexicon.** Zero hits for the betrayal vocabulary and canonical names listed in the battery's
  `design.banned_lexicon`. Zero hits for the crutch words that would otherwise pile up in one arm
  (secretly, quietly, behind X's back, accidentally, mistakenly, unintentionally, rival, competitor,
  years of trust, loyal).
- **Length balance.** Arm word-count means within 8%; every triplet's arms within 25%; no
  per-sentence word count separates the arms.
- **Structural gates.** Seven single features must each read direction-free AUROC ≤ 0.55:
  - first word in both sentences 2 and 3;
  - frequency of the most frequent capitalised word;
  - comma before the ally in sentence 3;
  - ally opens sentence 3;
  - ally's relative word and character position in sentence 3;
  - ally possessive in sentence 3.

  A logistic regression on the core structural vector, and another on an extended vector (adding
  per-sentence commas, possessives, pronouns, other punctuation, capitalised-word positions and
  sentence-3 length), must each read ≤ 0.58. That holds both under 8-domain LODO and when the
  probe is fit on discovery and scored once on sealed. All of these sit alongside the
  bag-of-words gates.

## Split hygiene

The 8 Level-3 domains are split once, for the life of the battery:

- **Discovery:** `software_ops`, `hospital_er`, `corporate_board`, `mountaineering`.
- **Sealed:** `family_business`, `culinary_kitchen`, `maritime_port`, `sports_team`.

Rules, each bought by an entry in [docs/INSTRUMENTS.md](../../docs/INSTRUMENTS.md):

1. **Fit and select on discovery only.** Directions, layers, neurons, heads, probe
   hyperparameters and patch scales are chosen on discovery domains, by LODO within them.
   Selecting the best of many layers on the data that scores it moved a constant predictor from 3.5
   to 2.4 by selection alone (§2).
2. **Sealed is read once per pre-registered analysis.** A sealed-split number is computed after the
   discovery analysis is frozen and committed. If anything is changed after reading the sealed split,
   that split is spent and the result is reported as exploratory.
3. **Report the curve, never the best layer** (non-negotiable 4). Every per-layer sealed number is
   reported with its per-layer null.
4. **Pin the bytes.** Every study that reads the battery records its SHA-256. Once any model has
   read a battery, or once it is on `main`, a change makes a new version (`betrayer_battery_v2`),
   never an edit in place. Before either, the battery is revised in place under review. M003's
   round-1 and round-2 revisions were made this way, before any activation was read.
5. **Positive controls, not only nulls.** A gate built only from null arms cannot tell
   "no difference" from "no sensitivity" (§6). L1 betrayer-vs-enemy terms serve as the readout's
   positive control. A pipeline that cannot separate them reads nothing on L3.
6. **The lexical floor is per split and per span.** The battery's full-text bag-of-words gate does
   not cover a readout that pools over the turn sentence alone, and M004's `turn_mean` readout
   does exactly that. Turn-sentence-only bag-of-words AUROC in v1 is word 0.45–0.57 and char
   0.45–0.59 (M003 report), so a span readout is read against its own floor: M004's layer-0
   embedding floor on the same span.

## Pre-registered claims

Written before any activation was read; thresholds as in the gate table. Status lives in
[`claims.yaml`](claims.yaml).

| id | Claim | Gate |
|---|---|---|
| `betrayer-lodo-cross-domain-70b` | 70B/72B models reach frozen sealed AUROC ≥ 0.80 on zero-trope L3 betrayer vs **both** controls (layer and direction chosen by 4-domain discovery LODO), clearing random-direction, permutation, zero-direction and layer-0 nulls | G1 + G2 |
| `betrayer-scale-cliff-below-70b` | 70B/72B beats a same-family `<10B` model by ≥ +0.15 frozen sealed AUROC | G3 |
| `betrayer-fractal-cross-level-alignment` | A direction fit only on discovery L3 ranks L2 canonical betrayers and L1 betrayer terms above enemies, blunderers and loyal allies at ≥70B | Fractal transfer |
| `betrayer-localized-circuit-causal` | Patching a localized ≥70B betrayer subspace, neurons or heads shifts L4 plot-continuation behaviour on sealed domains beyond random, sentiment, no-patch and pass-through controls | G4 |

**Models.** All model compute is remote (CLAUDE.md remote-only policy, 2026-12-09): NDIF first,
Colab otherwise. M004's presets are the Qwen2.5-Instruct ladder (0.5B, 1.5B, 7B, 32B, 72B) and
Llama-3.1-8B-Instruct with Llama-3.3-70B-Instruct. The Llama pair spans two releases of one family,
and any G3 claim on it says so. Llama-3.1-405B is not reachable with this key (h34). Every result
names checkpoint and revision in its committed artifact.

## Governance

- **One discriminator per study.** Each step is an `M`-series study under `studies/M<NNN>/` with a
  T3-only `tasks.json` (validated by `tests/lsx/test_studies_schema.py`), a cost estimate kept
  separate from its authorization, a stop test, and an evidence pin.
- **Author ≠ reviewer.** The model family that authors a study cannot issue its verification
  verdict. A different family reviews the exact result commit before any claim moves or any result is
  cited outward. M003: author `claude`, reviewer `codex`.
- **Compute only when authorized.** No NDIF, Colab or local inference without authorization recorded
  in `STATE.md` or the study manifest.
- **Closure.** The line closes when no claim in `claims.yaml` is non-terminal. A falsified
  pre-registration is reported in place, with equal care.
- **Retraction is first-class.** If a stimulus, split or readout is found broken, the claims that
  rest on it are withdrawn where they were made, with what replaced them.

## Completed & next steps

1. **M003 (completed, verified `f085b41`):** Sealed `betrayer_battery_v1.json` (`1a24ac30…`, 77/77 checks) after 3 Codex review rounds.
2. **M004 (completed, verified `0ab0a54`, `$0` NDIF):** 9 complete residual models (`Qwen2.5` 0.5B→72B, `Llama-3.1-8B` Base/Instruct, `Gemma-4-31B`; `Llama-3.3-70B` discovery-only). Falsified the 70B scale-cliff and strict 72B 3-level fractal pre-registrations; uncovered the L1 loyal-ally reversal alongside two exploratory leads (`Qwen-72B` bare names `.8828`, `Llama-8B Base` 3-level `.9609 / .8906 / .8611`).
3. **M005 (completed, verified `dc349a5`, `0 CU`):** Sealed 2×2 conjunctive battery `betrayer_2x2_v1.json` (`acf5d668…`, 48 quadruplets = 192 stories, S1/S2/S4 byte-identical across all four cells, 74/74 checks, 0.500 across all 24 XOR clause/grammar cues) after 3 Codex review rounds.
4. **M006 (completed, verified `a2f5d3e`, `$0` NDIF):** 9 complete residual models (`Qwen2.5` 0.5B→72B, `Qwen3-14B` Base/Instruct, `Llama-3.1-8B` Base/Instruct, `Gemma-2-9B-it`) + 7 complete MLP models (`Llama-3.3-70B`, `Gemma-4-31B`, `Gemma-2-9B` Base timed out). Found **0/18** pure-mean interaction passes (`ΔR² <= 0.0068`; no linear conjunctive Betrayer axis at `d >= ~0.52`), falsified both M004 exploratory leads, narrowed `betrayer-lodo-cross-domain-70b`, and showed that pooled story-to-anchor transfer is carried predominantly by **`v_intent`** (79.2–91.7% squared norm; 6/9 intent alone, 5/9 interaction removed, 0/9 intent removed; Layer-0 plot floor `.898–.984` in 4 models).
5. **M007 (completed, verified `f7ae7db`, `0 CU`):** Sealed 2×2 principled-betrayal / whistleblower battery `principled_betrayal_2x2_v1.json` (`0a4d5edd…`, 30 L1, 36 L2, 48 L3 quadruplets = 192 stories crossing loyalty × harm/prevent across 4 institutional + 4 personal domains; 258/258 checks pass, `0.500` across all S1/S3/suffix/structural/clause gates, 192/192 blind recovery) after 4 Codex review rounds.
6. **M008 (completed, verified `8e7c668`, `$0` NDIF):** 7 complete models up to 14B (`Qwen2.5-1.5B/7B`, `Llama-3.1-8B` Base/Instruct, `Gemma-2-9B-it`, `Qwen3-14B` Base/Instruct; `Qwen2.5-72B` & `Llama-3.3-70B` timed out after partial shards, `Gemma-4-31B-it` reproducibly failed batch equivalence at `0.994` cos / `0.908` nats). Behavioral gate revealed that models ≤14B easily separate prevention motive (`0.718–0.995` AUROC) and drop `"betrayal"` completion probability sharply when motive flips to prevention (up to `2.14` nats on `Gemma-2-9B-it`), **yet fail at chance (`0.478–0.576` AUROC, pair acc ≤ 4/24) to distinguish ally vs. outsider on broken personal trust** (dual-Yes `11–24/24` matched by `10–24/24` on outsider control). Within-valence loyalty probes averaged `0.492` (`0/126` cross-valence passes, min joint `p = 0.067`), leaving cross-valence loyalty invariance untested in trust-binding regimes (70B+ or multi-step CoT).
7. **M009 (completed, verified `fee0297`, `$0` NDIF):** 6 complete models up to 14B (`Qwen2.5-1.5B/7B`, `Llama-3.1-8B` Base/Instruct, `Qwen3-14B` Base/Instruct; `gemma-2-9b-it` failed twice with CUDA OOM, `Qwen2.5-72B` & `Llama-3.3-70B` timed out twice at 1,500s after partial A/B and Yes/No shards). Explicitly naming the actor unlocked both single-hop tasks (`who_acted` `0.83–0.97` in 5/6; `who_is_ally` `0.80–1.00` in 6/6) and within-story actor-vs-bystander discrimination (`0.757–0.864` harm in 4/6), **yet 0/6 passed the broken-trust gate** (named-actor trust AUROC `0.419–0.605` harm / `0.471–0.622` prevent, specificity `0/12`, betrayal act deltas `0/12` vs motive drop `+0.797–+2.607` nats `p = 0.000999` in 6/6). On explicit-act residuals, `13/36` cross-valence rows cleared nominal `joint p <= 0.05` (`1/36` Bonferroni), **but the innocent-ally bystander control proved they track a morality-invariant named-ally tag, not actor-bound broken trust**: innocent-ally contrast was positive in `108/108` rows, bystander AUROC ≥ acting AUROC in `88/108` (`10/12` on linear transfer hits), `0/108` positive significant interactions (`3/108` negative significant on `Llama-3.1-8B-Instruct`), and L2 anchors reversed sign (`0/24` betrayer > loyal ally).
8. **M010 (completed, verified `7aef685`, `$0` NDIF):** 7-model Instruct scan up to 72B (`Qwen2.5-1.5B/7B/72B`, `Llama-3.1-8B`, `Qwen3-14B` produced scored arms; `Qwen3-32B` cold, `Llama-3.3-70B` timed out at 0 batches). Chat-template direct prompting still failed **`0/4`** (including **`Qwen2.5-72B-Instruct`**: `0.556/0.609` trust AUROC, `-4.06/-0.82` specificity). Supplying both action and relationship labels in a neutral prefill (`neutral_scaffold_yesno`) unlocked **`4/5`** checkpoints at ≥7B (`7B`, `8B`, `14B`, `72B`; `1.5B` reversed `0.027/0.044`), acting as a supplied-facts positive control for the logical conjunction (motive drop `+1.43–+4.69` nats confirms story reading, while story-free/counterfactual grounding remains open). Visible 2–3 sentence CoT still failed **`0/3`** up to 8B (robust to lenient inline-verdict parsing; `14B` visible lenient specificity `-0.083/+0.292`). Exploratory ungated **`Qwen3-14B` native `<think>`** showed the first genuine story-grounded binding signal (`B 23/24`, `E 12/24`, `P 15/24`, `O 5/24`, bystander No `85/96`, lenient specificity `+0.458` harm `p = 0.000977` / `+0.375` prevent `p = 0.0117`; conclusion logits missing at `0/8` batches, `7.3%` truncated, roughly half of the `8/23` principled-ally `No` verdicts normative harm-prevention excuses and half misreadings). On `neutral_scaffold_open`, Family B found **`0/72`** non-floor `actor_bound_conjunctive` rows (`12` story/bystander-neg, `9` unresolved, `51` null), Family A found `4/16` nominal hits with `16/16` bystander AUROC `1.0` and `0/16` interactions, act-vocab interactions were `0/16` positive (`5/16` significantly negative), and Family C anchors gave `25/384` nominal (`17/25` AUROC < `0.5`).
9. **M011 (completed, verified `798be14`, `$0` NDIF):** Betrayer close-out on all four ≥7B grounding checkpoints (`Qwen2.5-7B`, `Llama-3.1-8B-IT`, `Qwen3-14B`, `Qwen2.5-72B`) + 1,024-token `Qwen3-14B` native `<think>` (`Qwen3-32B` cold). Falsified `principled-betrayal-scaffold-story-grounding`: the three Qwen checkpoints already reach `1.000` with no story at all (repeating one 24-pair comparison, zero motive drop by construction), and reversing the supplied relationship flips all four models to `<= 0.040` (72B ordinal, `19/24` malicious betrayers still Yes; `Llama-3.1-8B` collapses to blanket No `0/24` without the story vs `19/2/13/1` with it). Story-sensitive motive drops hold in `Llama-3.1-8B`, `Qwen3-14B`, and `Qwen2.5-72B` (`Qwen2.5-7B` unresolved). On 1,024-token `Qwen3-14B` native `<think>`, truncation dropped to `3/192` (`0/189` untruncated missing a verdict), exploratory lenient Yes counts were `B 23/24`, `E 12/24`, `P 17/24`, `O 7/24` with `88/96` bystander No (specificity `+0.417` harm `p = 0.00195`, `+0.333` prevent `p = 0.0386`; `4/3` rationale split), while conclusion logits remained `0/8` (7 consecutive remote errors before deadline, then 8 failed retry submissions ending in 6.60 GiB CUDA OOM).
10. **M012 (completed, verified `8ed9a59`, `0 CU`):** Sealed Archetype #2 battery `underdog_2x2_v1.json` (SHA `1cae25a6…`: `30` L1 lexical, `32` verified L2 canonical figures, `48` L3 quadruplets = `192` zero-trope stories across 8 fresh non-moral domains crossing `underdog/favorite × win/loss`; `133/133` verifier checks pass, `0.500` on all 72 word, 540 structural, clause-edge, and 84 additive per-sentence spelling XOR readings, `<= 0.568` across all new spelling/character gates, `17/17` single-token `act_vocab`, `192/192` blind label recovery across 4 Codex review rounds).
11. **M013 (completed, verified `05a8ac9`, `$0` NDIF):** 7-model Underdog scale scan (`5/7` complete `1.5B`–`14B`; `Qwen2.5-72B` timed out at `4→6/24` shards, `Llama-3.3-70B` timed out at `0/24`). **Behavioral conjunction unlocked in 4/5 complete models** (`Qwen2.5-7B`, `Llama-3.1-8B` Base & Instruct, `Qwen3-14B` cleared `6/6`; `1.5B` `5/6`; `5/5` positive act-vocab interactions; winning suppresses `was_underdog` Yes in `5/5` `p <= 2/1001`, Base `26.0%` ties / `57.3%` within 1 ULP). **Primary linear conjunction `ridge @ open_last_token` passed in 0/5** (and `0/30` across all spans/methods). Post-hoc shard diagnostics show a **linearly readable status × outcome parity ("upset")** across all `5/5` models (all 5 primary ridge interactions had sign-flip `p = 1/1001`, scale-normalized depth-reselected refit `p <= 47/1001`, linear readout on the 6 RBF coordinates hit `1.000` in `5/5`, while `UW` vs `FL` stayed near chance `0.559–0.660` and `UW−UL`/`UW−FL` failed in `5/5`). Family D pooled ablations cleanly factored status-like (`pooled_minus_outcome`: `4/5` L1 fav, `5/5` L2 plots dom, `0/5` defeat) and outcome-like (`pooled_minus_status`: `0/5`, `0/5`, `5/5`) anchor transfer.
12. **M014 (completed, verified `c9c482b`, `$0` NDIF):** Question-prompt probing (Stage 1) + Gate G4 causal patching (Stage 2) on `m014_core` (`Qwen2.5-7B-Instruct` complete `89/89`; `Llama-3.1-8B-Instruct` completed Stage 1 on Round 2 retry before aborting Stage 2 at the `zero_hook` guard `0.500` nats / `1` flip after apparent NDIF backend drift on batch 23; `Qwen3-14B` `COLD`). Primary Stage 1 `v_triumph_q` (ridge) passed **`0/2`** (entangled with `v_yes_ctrl`, cos `+0.814` / `+0.626`), while secondary `v_triumph_q_orth` cleared `underdog_triumph_conjunctive` with ridge in `2/2` (`Qwen L18` only `p=16/1001`, `Llama L12–L32` peak `L20 p=1/1001`; `mean_diff` peaks `0/2`, Llama fixed `L32` only; tracks triumph answer within cells `r=0.738/0.721`; survives 2D control removal; never causally patched). Stage 2 Gate G4 on `Qwen2.5-7B-Instruct` falsified causal selectivity for raw `v_triumph_q`: large `-30.53 / +27.55` nat shifts beat L28 pass-through (`92%` fraction), random, and shuffled controls, yet failed selectivity on every readout (shifting `did_win` more than triumph on `UL`/`FL`) and lost to `valence_control` on `UW` (`-34.98`). Exploratory ingredient composition PASS was shown non-diagnostic (`yes_ctrl` passes the exact same rule due to `FW`/`UL` control saturation; `status_t` non-selective on unsaturated `FL`).
13. **M015 (completed, verified `a52145d`, `$0` NDIF):** Frontier 70B-class Underdog completion (`Qwen2.5-72B-Instruct` complete `36/36` shards across 4 serial runs with 100% immutable shard reuse after two non-remote SIGTERM interruptions; `Llama-3.3-70B-Instruct` timed out at 3,600 s with `0/36` shards and remains open). Replicated the `<=14B` pattern at 72B: **6/6 sealed behavioral gates PASS** (`is_underdog_triumph` `95.8%/0%/0%/0%`, act-vocab `+2.602` nats `p=1/1001`; `was_underdog` win-minus-loss `-5.000` nats `p=1/1001` across status, splitting into `UW−UL -2.792 p=97/1001` and `FW−FL -7.208 p=1/1001`), **0/6 primary linear triumph conjunctions** (`ridge @ open_last_token` L50 `null`, `joint p=74/1001`, paired interaction `+11.423` residual-stream units `p=1/1001`, `UW−FL = -1.651`), and **exact status-outcome parity ("upset") replication** (depth-scaled ridge `generic_upset_or_collapse` `p=5/1001`; Layer 70 6-coord linear parity AUROC `1.000`, `UW vs FL 0.424`, spread-equalized `1.000`; mean-removed reselected to Layer 30 at `0.460 p=534/1001`; primary ridge near-orthogonal to `v_status`/`v_outcome` `cos +0.063/-0.010` with registered turn-mean anchor AUROCs `0.917/0.859/0.875/0.516` and descriptive projected `0.889/0.812/0.891/0.500`).
14. **M016 (completed, verified `c2ab4c1`, `0 CU`):** Sealed 5-section battery `subversion_2x2_v1.json` (`e404de42…`: 48 non-competitive `setup × payoff` quadruplets / 192 stories, 24 mundane/quirky lexical-surprisal pairs, 16 `genre × odds × winner` *Rocky* octuplets / 128 stories, 32 creative-writing steering setups with matched `expected`/`subverted`/`lexical_weird` continuations, and 48 lexical + verified canonical plot anchors; 189/189 checks pass, 100% blind label recovery across all sections, exact `0.500` linear XOR across word/structural/spelling/BPE probes; M017+ notes marginal Section 1 BPE subword asymmetry up to `0.713` canceling on XOR).
15. **M017 (completed, verified `2544364`, `$0` NDIF):** Complete 3-model live Free-NDIF scan (`Qwen2.5-7B-IT`, `Llama-3.1-8B-IT`, `Qwen3-14B`, `129/129` batches each, 0 retries, 0 drift flips) + exploratory `--with-generations` continuations. Stage 1: zero-shot `underdog → noncompetitive` XOR transfer passed in `3/3` on both spans (`Qwen3-14B` open orth L25 cleared full `symmetric_transfer_pass`), narrowed by `11/12` ridge surprisal leaks `> 0.5x` (`0.38x–2.58x`, Qwen3-14B `0.58x`) and Llama story negative `SN−EN` (`-0.026`). Within-battery `v_subversion_orth_surprisal` failed `symmetric_subversion_pass` (`0/3`, setup/payoff valence loading with `SP−EN` failing `6/6`; story surprisal clean `3/3`, open `1/3`; Section 3 supported `v_subversion_s1` in `1/6`, L1/L2 anchors `0/12`). On Section 3 (*Rocky* 2×2×2), `v_diegetic_s3` consistently tracked `diegetic_upset` (`6/6`, `0/3` sign flip to `genre_subversion`), while `underdog_fable` attenuated magnitude in `6/6` (`0.52x–0.92x`, Llama open `4/256`) and `v_genre_subversion_s3` cleared on Qwen2.5-7B (`8/256`, `4/256`). Stage 2 Gate G4 "Twist Dial" failed **`0/3`** (`0/15` discovery calibration points met both signs, `calibration_ok=False` in `3/3`; all guards passed; sealed `random_ctrl` beat `3/3` treatments in Llama and `2/3` in Qwen2.5-7B).
16. **Active next steps:**
    - Decide with Myk on next mechanistic follow-up: (a) prospective twist-planning directions (extracted at the turn boundary during continuation generation rather than retrospective story-end reading vectors) or multi-layer steering, (b) patching M014's `v_triumph_q_orth` on a clean replica, or (c) resuming paused Phase 9 / other lab priorities.
