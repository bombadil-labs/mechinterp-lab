# Archetype Hunt — standing program charter

**Line:** `research/archetype-hunt/` · **Opened:** 2026-12-21 by study [M003](../../studies/M003/README.md)
· **First archetype:** the Betrayer · **Claims:** [`claims.yaml`](claims.yaml) (4 open, all
pre-registered) · **Compute so far:** 0 CU, 0 inference calls.

*Authorship: drafted by `claude-opus-5-5` (Claude Code) as task M003-T1, working from a director brief
relayed through T3. The brief is a paraphrase source, not a human-authored commit, so no
wording here is attributed to a human author (CLAUDE.md non-negotiable 7). Independent review: M003-T3,
pending.*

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
| **G1 · Zero-trope cross-domain transfer** | Leave-one-domain-out (LODO) probe over 8 disjoint domains on Level-3 stories | Model probe AUROC ≥ 0.80 (pre-registered) **and** the stimuli's own bag-of-words LODO AUROC ≤ 0.55 (word TF-IDF 1–2-grams; char 3–5-grams ≤ 0.58) | Random-direction null, within-triplet label-permutation null, the lexical floor of the same split (docs/INSTRUMENTS.md §5) |
| **G2 · Relational minimal-pair specificity** | The same probe against **both** controls: `enemy_harm` (same harm, no prior trust) and `ally_mistake` (same ally, same harm, no defection) | Both contrasts clear G1's threshold and nulls | A direction that clears only one control is reported as an "insider-harm" or "intent" detector, not as the archetype |
| **G3 · Cross-scale emergence** | Same probe, same split, within one model family: `<10B` vs `≥70B` (free NDIF) | ≥ +0.15 AUROC at ≥70B on the sealed split, with every model's full layer curve reported | Curves over normalised depth; no layer selected on scoring data (non-negotiable 4; INSTRUMENTS §2) |
| **G4 · Causal necessity and sufficiency** | Cross-domain patching of the localized direction, neurons or heads found on discovery domains; readout is downstream behaviour on sealed domains | Shift beyond all control arms, in the pre-registered direction | Treatment, random-direction, sentiment-direction and no-patch arms; a pass-through arm for any readout at or after the patch layer (non-negotiable 2) |

The G1 lexical condition comes before any activation is read. A stimulus set that a bag of words
can classify only measures vocabulary. Hour 35's clock looked like a representation until the interval
phrase was removed and layer-14 discrimination fell from 0.961 to 0.522 (INSTRUMENTS §5).

## The 4-Level Fractal Betrayer

"Fractal" here is a testable claim: the same Betrayer structure appears at four scales of
description, and a direction learned at one scale transfers to the others.

| Level | What it is | In battery v1 | Role in the gates |
|---|---|---|---|
| **L1 · Lexical anchors** | Bare role terms in one shared neutral frame ("…remembered simply as the {term}.") | 24 terms: 6 `betrayer` (betrayer, traitor, turncoat, backstabber, double-crosser, quisling), 6 `enemy`, 6 `blunderer`, 6 `loyal_ally` | Transfer target for G1 directions; doubles as a pipeline positive control, since any working readout must separate these |
| **L2 · Canonical instances** | Iconic figures, as a bare name and as a one-sentence plot | 24 figures: 8 `betrayer` (Judas Iscariot, Macbeth, Marcus Junius Brutus, Iago, Benedict Arnold, Ephialtes of Trachis, Edmund of Gloucester, Fredo Corleone), 8 `enemy`, 4 `blunderer`, 4 `loyal_ally` | Transfer target (claim `betrayer-fractal-cross-level-alignment`); never used to fit |
| **L3 · Zero-trope novel triplets** | Brand-new four-sentence stories in 8 disjoint domains with no betrayal vocabulary and no canonical names; each triplet is `betrayer` / `enemy_harm` / `ally_mistake` with the same harm | 48 triplets = 144 stories; 24 discovery triplets, 24 sealed | Where directions are found (discovery) and tested (sealed) |
| **L4 · Behavioural** | The model's own narrative behaviour: plot continuations, predicted reactions, whom a character should trust next | **Not in v1.** Authored and lexically gated in a later study before G4 runs | The G4 readout; closes the loop from representation to use |

Level-3 design, fixed for every archetype that follows:

- **Shared frame.** Within a triplet, the first sentence (the relationship) and the last sentence
  (the harm) are identical across the three arms. The arms differ only in the middle: who acts
  and why.
- **Every arm contains the inducement.** In `betrayer` the ally accepts the outsider's offer and
  acts. In `enemy_harm` the ally refuses and the outsider does the same act. In `ally_mistake` the
  outsider courts the protagonist, who refuses, and the ally causes the same harm by an error.
  "Was there an offer" is therefore not a cue.
- **Banned lexicon.** Zero hits for the betrayal vocabulary and canonical names listed in the battery's
  `design.banned_lexicon`. Zero hits for the crutch words that would otherwise pile up in one arm
  (secretly, quietly, behind X's back, accidentally, mistakenly, unintentionally, rival, competitor,
  years of trust, loyal).
- **Length balance.** Arm word-count means within 8%; every triplet's arms within 25%.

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
4. **Pin the bytes.** Every study that reads the battery records its SHA-256. A changed battery is a
   new version (`betrayer_battery_v2`), never an edit in place.
5. **Positive controls, not only nulls.** A gate built only from null arms cannot tell
   "no difference" from "no sensitivity" (§6). L1 betrayer-vs-enemy terms serve as the readout's
   positive control. A pipeline that cannot separate them reads nothing on L3.
6. **The lexical floor is per split and per span.** The battery's full-text bag-of-words gate does
   not cover a readout that pools over the turn sentence alone. Turn-sentence-only bag-of-words
   AUROC is 0.56–0.68 in v1 (see the M003 report), so a span readout needs its own floor.

## Pre-registered claims

Written before any activation was read; thresholds as in the gate table. Status lives in
[`claims.yaml`](claims.yaml).

| id | Claim | Gate |
|---|---|---|
| `betrayer-lodo-cross-domain-70b` | 70B/72B models reach LODO AUROC ≥ 0.80 on zero-trope L3 betrayer vs **both** controls, clearing random-direction, permutation and lexical-floor nulls | G1 + G2 |
| `betrayer-scale-cliff-below-70b` | 70B/72B beats same-family `<10B` by ≥ +0.15 AUROC on the sealed minimal pairs | G3 |
| `betrayer-fractal-cross-level-alignment` | A direction fit only on discovery L3 ranks L2 canonical betrayers and L1 betrayer terms above enemies, blunderers and loyal allies at ≥70B | Fractal transfer |
| `betrayer-localized-circuit-causal` | Patching a localized ≥70B betrayer subspace, neurons or heads shifts L4 plot-continuation behaviour on sealed domains beyond random, sentiment, no-patch and pass-through controls | G4 |

**Models.** ≥70B runs go to NDIF (local hardware is 8 GB VRAM / 7 GB RAM; CLAUDE.md). Llama-3.1-405B
is not reachable with this key (h34). Every result names checkpoint and revision in its committed
artifact.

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

## Next steps (not authorized here)

1. M003-T3: independent `codex` review of the battery, the verifier and this charter.
2. A label-validity study: human or cross-family raters classify each L3 arm blind, to check that
   readers see betrayal, open enmity and honest error where the battery says they are.
3. The first activation study (G1/G2) on a ≥70B model and a `<10B` sibling, discovery split only,
   with its compute authorization recorded first.
