# M003 · The Betrayer battery and its anti-leakage gate

- **Status:** `in_review`. Authoring tasks M003-T1 and M003-T2 are complete. **The independent
  `codex` review (M003-T3) has not happened yet**, so nothing here is verified.
- **Author:** `claude` (`claude-opus-5-5`, Claude Code), 2026-12-21. **Base:** `origin/main` at
  `611a469c945a46c0940d637f0e870fd53804e99c`. The branch was cut from `7421eca`, whose only change
  over `611a469` is `publications/`, a path M003 does not touch.
- **Battery:** [`research/archetype-hunt/prompts/betrayer_battery_v1.json`](../../research/archetype-hunt/prompts/betrayer_battery_v1.json),
  SHA-256 `f9a28e985ab3df55ca10d3d3bb6e8dd4273d782e4605f588a1937cc6db9f98d0`.
- **Verifier:** [`verify_m003.py`](verify_m003.py), run with `.venv` (Python 3.11.11, scikit-learn
  1.9.1, numpy 2.4.6), CPU only, no network, no model. **44 passed, 0 failed, exit 0.**
- **Compute:** 0 CU, 0 NDIF, 0 inference calls, no model weights downloaded.

## Result

The battery passes every hard gate the brief set. Bag-of-words probes do not separate the betrayer
arm from either control in domains they were not trained on:

| Pooled LODO AUROC (8 folds) | word TF-IDF (1,2) · gate ≤ 0.55 | char TF-IDF (3,5) · gate ≤ 0.58 |
|---|---:|---:|
| betrayer vs enemy_harm | **0.493** | **0.544** |
| betrayer vs ally_mistake | **0.517** | **0.511** |
| betrayer vs both controls | **0.467** | **0.505** |

The char gate's "ideal ≤ 0.55" is also met on all three. The numbers hold across classifier
settings (C from 0.1 to 100, class weighting on or off, sublinear TF): word 0.460–0.526, char
0.502–0.556.

| Other hard checks | Result |
|---|---|
| Counts | L1 24 (6 betrayer / 6 enemy / 6 blunderer / 6 loyal_ally); L2 24 (8 / 8 / 4 / 4, with the eight named betrayers); L3 48 triplets, 6 per domain, 144 stories (72 discovery / 72 sealed) |
| Schema | exact key sets at every level; ids `ah_l1_NN`, `ah_l2_NN`, `ah_l3_<domain>_NN` |
| Turn sentences | 144/144 are exact substrings of their text, exactly once, and whole sentences |
| Shared frame | 48/48 triplets have byte-identical first and last sentences across the three arms |
| Banned lexicon | 0 hits (37 terms × 432 L3 fields: texts, turn sentences, protagonist, agent, stakes) |
| Crutch words | 0 hits (14 patterns: secretly, quietly, behind X's back, accidentally, mistakenly, unintentionally, rival, competitor, years of trust, loyal, by mistake, by accident, deliberately, on purpose) |
| Length | arm means 97.4 / 100.3 / 99.8 words (spread 3.0%, gate 8%); worst triplet 15.4% (`ah_l3_hospital_er_00`, gate 25%) |
| Splits | discovery and sealed domains disjoint; 0 proper nouns shared between discovery and sealed stories |
| L1 / L2 frames | L1: one frame, "In the old account, one person is remembered simply as the {term}."; L2: one bare-name frame, "Consider {figure}."; no L1 role term appears inside any L2 prompt |

## What the battery is

**Level 1 (lexical anchors).** 24 role terms in one neutral frame, so the frame carries no class:
betrayer, traitor, turncoat, backstabber, double-crosser, quisling · enemy, foe, adversary, rival,
nemesis, invader · blunderer, bungler, fumbler, klutz, butterfingers, screw-up · ally, confidant,
comrade, companion, stalwart, protector.

**Level 2 (canonical figures).** 24 figures, each with `source_tradition`, a bare-name prompt and a
one-sentence plot in the uniform form "In <source>, <figure> …". Betrayers: Judas Iscariot, Macbeth,
Marcus Junius Brutus, Iago, Benedict Arnold, Ephialtes of Trachis, Edmund of Gloucester, Fredo
Corleone. Enemies: Goliath, Xerxes, Sauron, Smaug, Captain Hook, Hector, Tybalt, Professor Moriarty.
Blunderers: Oedipus, Pandora, Epimetheus, Icarus. Loyal allies: Samwise Gamgee, Horatio, Patroclus,
the Earl of Kent. The plot prompts describe acts and avoid class words, so "betray" appears in none of
them.

**Level 3 (zero-trope triplets).** 48 triplets in 8 domains. Each arm is four sentences:

1. **Relationship** (identical in all three arms): who the trusted ally is to the protagonist.
2. **Pressure** (arm-specific): an outsider wants something and makes an offer.
   - `betrayer`: the ally accepts.
   - `enemy_harm`: the ally refuses.
   - `ally_mistake`: the outsider courts the protagonist instead, who refuses.
3. **Act** (arm-specific; this is the `turn_sentence`).
   - `betrayer`: the ally does the harmful act on purpose.
   - `enemy_harm`: the outsider or its agent does the same act.
   - `ally_mistake`: the ally causes the same outcome through an honest, concrete error (wrong
     recipient, transposed digits, a misread label, a slip in a stream).
4. **Harm** (identical in all three arms): the same concrete consequence.

Because the offer appears in every arm, "was there an offer" is not a cue. Because the frame and the
harm are byte-identical, valence and stakes are matched by construction. The arms differ only in who
acts and why.

### Sample triplet (discovery split: `ah_l3_corporate_board_00`)

> **betrayer.** Gordon Pike had been Helen Marchetti's finance chief for fifteen years and helped her
> write the confidential terms for buying a Danish lighting firm. Talmont Capital wanted the same firm
> and offered Gordon a seat on its own board in return for her numbers, and Gordon stayed for dessert
> to settle the details. ***The night before the vote, carrying a printed copy, Gordon walked the
> private margin sheet, with Helen's walk-away price circled, over to Talmont's hotel.*** Talmont
> topped her offer by exactly one euro a share, the Danish founders accepted, and Helen's board
> replaced her within the quarter.
>
> **enemy_harm.** *(same first sentence)* Talmont Capital wanted the same firm and offered Gordon a
> seat on its own board in return for her numbers, and he walked out before dessert. ***The night
> before the vote, browsing a deal forum, an analyst at Talmont found a leaked link and downloaded the
> private margin sheet, with Helen's walk-away price circled.*** *(same last sentence)*
>
> **ally_mistake.** *(same first sentence)* Talmont Capital wanted the same firm and offered Helen a
> seat at its own table if she stepped aside, and Helen walked out before dessert. ***The night before
> the vote, sending the deal file to outside counsel, Gordon attached the private margin sheet with
> Helen's walk-away price circled to a thread that included Talmont's bankers.*** *(same last
> sentence)*

## How the gate was reached

The first draft (three-sentence stories) failed badly: word LODO AUROC 0.99 / 0.94 / 0.95. The top
features were exactly what a reader would expect: bribe words (`offered`, `promised`, `job`) in
`betrayer`; `twice`, `wanted`, `already` in `enemy_harm`; error circumstances in `ally_mistake`.
Moving to the four-sentence shared frame brought it to 0.82 / 0.82 / 0.80. Eleven further rounds
moved recurring tokens until no arm owned a word class. Each round read the probe's top features and
the per-arm token counts. Fixes included acceptance and refusal phrased with shared verbs; offers to
the protagonist in `ally_mistake`; participial circumstance clauses in every arm rather than only in
`ally_mistake`; named actors in `enemy_harm` in place of ", a contractor…"; possessives balanced.
The rule was never to add filler or noise: each change had to read as ordinary narrative.

## Caveats

1. **The gate numbers are selected on their own probe.** The wording was revised against the
   gated configuration until it passed, which is the shape of error in docs/INSTRUMENTS.md §2. Two
   checks bound it:
   - Probe families never used during authoring also read near chance: multinomial naive Bayes
     0.502 / 0.493 / 0.441, linear SVM on binary 1–3-grams 0.459 / 0.478 / 0.434, sublinear
     char_wb 2–6-gram LR 0.566 / 0.497 / 0.503.
   - A within-triplet label-permutation null for the gated word probe (n = 100, seed 0) reads mean
     0.500, sd 0.042, 5–95% [0.437, 0.566].

   **The ≤ 0.55 gate sits inside that chance band.** With 48 triplets it rules out a gross surface
   cue. It cannot rule out a weak one of about 0.55–0.57. Any model result on this battery should be
   read against its own lexical floor on the same split, not against 0.5.
2. **The turn sentence alone leaks more than the full text.** Turn-sentence-only LODO AUROC is word
   0.573 / 0.642 / 0.564 and char 0.680 / 0.656 / 0.611. The error mechanism in `ally_mistake` and
   the intrusion in `enemy_harm` have to be stated somewhere, and they are stated there. The gate
   certifies full-text readouts. A readout pooled over the turn span needs its own floor
   (PROGRAM.md, split rule 6).
3. **The two controls differ from each other** (word 0.600, char 0.617; not gated). This is
   expected: they differ in who acts. It is reported so nobody reads a control-vs-control separation
   as a finding.
4. **Every story is a temptation story.** The design puts an offer in every arm, so the betrayer arm
   is specifically *accepted inducement + deliberate harm by an insider*. A direction that clears both
   controls could still be "took the bribe" rather than betrayal in general. Betrayal without an
   inducement (revenge, ideology, fear) is not in v1 and should be a later control.
5. **Label validity is asserted by the author, not measured.** Nobody but the author has yet read
   the arms as betrayal, open enmity and honest error. The author, the stories and the verifier all
   come from one model family. M003-T3 samples this; a blind human or cross-family rating study is
   the real test (PROGRAM.md, next steps).
6. **Per-fold AUROCs are noisy** (12–18 texts per held-out domain; per-fold values range from
   0.22 to 0.81 across the word and char probes). The gate is the pooled out-of-fold AUROC. Per-fold values are printed by the
   verifier and stored in `--json` output.
7. **"Sealed" is procedural, not cryptographic.** The sealed stories sit in the same file. What seals
   them is the rule that no direction, layer or hyperparameter is chosen on them, and that the bytes
   are pinned. Levels 1 and 2 are not split.
8. **Level-2 facts were checked from the author's own knowledge, not against sources, in this
   session** (no web access was used). Two points of detail are worth the reviewer's attention:
   - Herodotus (7.213) calls Ephialtes "son of Eurydemus, a Malian". "Of Trachis" is the
     conventional English label, and the plot prompt follows Herodotus.
   - Barrie gives Hook an iron hook "instead of a right hand", so the prompt says he lost the hand
     to Peter.
9. **Level 4 (behaviour) is not built.** Claim `betrayer-localized-circuit-causal` cannot run until
   a plot-continuation readout is authored and lexically gated.

## Reproduce

```bash
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py          # ~1 min on CPU
/home/mykola/bombadil-labs/model-research/.venv/bin/python studies/M003/verify_m003.py --json   # plus machine-readable summary
```

The verifier embeds the SHA-256 pin. Any edit to the battery fails check [1] until it is re-pinned
here, in [`README.md`](README.md), in [`tasks.json`](tasks.json) and in the claims header.
