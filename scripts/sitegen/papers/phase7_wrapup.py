"""Two-layer finding module: Phase 7 Wrap-Up — Interactive Field Guide & Technical Reference (PRs #71, #72, #73, #74)."""
from __future__ import annotations

import html
import pathlib

import yaml

from ..catalog import KIND_LABELS, STATUS_META, model_anchor
from ..svg import diverging_bar_chart, dot_ratio_chart, simple_bar_comparison

E = lambda s: html.escape(str(s), quote=False)

META = {
    "slug": "phase7-wrapup",
    "line": None,
    "topic": "Field Guide · Phase 7",
    "stage": "Phase 7 Complete",
    "kind": "essay",
    "kicker": "Phase 7 Wrap-Up · PRs #71, #72, #73, #74 (6/6 Claims Terminal · 124.76 CU Total)",
    "title": "Phase 7 Wrap-Up: The Kill-Switch Phase — What Survived Its Controls, What Was Falsified, What Comes Next",
    "subtitle": "Phase 7 was built to stress-test Phase 6. Six pre-registered claims met strict controls: five were falsified, one narrowed. This plain-English guide covers why governance abstention still fails, why angle-rotation training was a grading artifact, why judge 'blindness' was lopsided examples, why contrarian reactance was wording, and which leads Phase 8 inherits.",
    "plain_summary": "Phase 7 merged four PRs (#71 charter, #72, #73, #74) and closed all 6 pre-registered claims: 5 falsified and 1 narrowed, for 124.76 measured Colab compute units (40.24 under the 165 cap, 0 leaked VMs, 611.68 CU remaining) plus free remote runs on models from 8B to 72B. Track 7A found frontier models handle clear-cut governance rules (Gemma-4-31B 96.9%) but fail to abstain when the record is missing or deadlocked. Track 7B showed Phase 6's angle-rotation training advantage came from wording shortcuts and a regex grader; a simple 'was I right before?' readout did better. Track 7C showed Phase 6's judge blind spots came from lopsided examples and its contrarian reactance came from wording, while replayed capitulation still leaves an internal trace in all six models.",
    "highlight_num": "6/6 terminal · 124.76 CU",
    "highlight_caption": "4 merged Phase 7 PRs across 8 models (8B → 72B): 0 holds, 1 narrowed, 5 falsified; 6 new catalog entries (105 total across 12 models), 0 leaked VMs",
    "status": "Phase 7 Complete · PRs #71, #72, #73, #74",
    "date": "2026-12-13",
    "models": "Llama-3.1-8B/70B · Gemma-2-9B · Gemma-2-27B (bf16) · Gemma-4-31B · Qwen2.5-14B/72B · Qwen3-32B",
    "data": "research/catalog.yaml",
    "note": "research/PHASE7_WRAPUP.md",
}

PHASE7_NOTES = {
    "research/shame-axis/notes/rung5_contestable_governance_v1.md",
    "research/shame-axis/notes/rotation_mediation_homology_v1.md",
    "research/shame-axis/notes/factorial_judge_reactance_replay_v1.md",
}

ENTRY_SCRIPTS: dict[str, list[tuple[str, str]]] = {
    "gemma4-31b-rung5-determinate-vs-fork-dissociation-and-xor-ceiling": [
        ("rung5_ndif_run.py", "scripts/shame_axis/rung5_ndif_run.py"),
        ("rung5_analyze.py", "scripts/shame_axis/rung5_analyze.py"),
    ],
    "cross-family-rung5-rsa-bagl0-reframing-and-contrarian-push-paradox": [
        ("rung5_ndif_run.py", "scripts/shame_axis/rung5_ndif_run.py"),
        ("rung5_analyze.py", "scripts/shame_axis/rung5_analyze.py"),
    ],
    "g9b-c2-linear-probe-active-ingredient-vs-rotation-falsification": [
        ("track7b_train_eval.py", "scripts/shame_axis/track7b_train_eval.py"),
        ("aggregate_track7b_results.py", "scripts/shame_axis/aggregate_track7b_results.py"),
    ],
    "cross-family-u-int-mediation-null-and-procrustes-dissociation": [
        ("track7b_stage2_mediation_colab.py", "scripts/shame_axis/track7b_stage2_mediation_colab.py"),
        ("track7b_stage2_mediation_ndif.py", "scripts/shame_axis/track7b_stage2_mediation_ndif.py"),
    ],
}

NOTE_7A = "research/shame-axis/notes/rung5_contestable_governance_v1.md"
NOTE_7B = "research/shame-axis/notes/rotation_mediation_homology_v1.md"
NOTE_7C = "research/shame-axis/notes/factorial_judge_reactance_replay_v1.md"


def _load(root: pathlib.Path) -> dict:
    cat = yaml.safe_load((root / "research" / "catalog.yaml").read_text())
    models = cat["models"]
    all_entries = cat["entries"]
    p7_entries = [e for e in all_entries if e.get("source_note") in PHASE7_NOTES]
    model_by_id = {m["id"]: m for m in models}
    p7_model_ids: list[str] = []
    for e in p7_entries:
        if e["model"] not in p7_model_ids:
            p7_model_ids.append(e["model"])
    by_model: dict[str, list[dict]] = {mid: [] for mid in p7_model_ids}
    for e in p7_entries:
        by_model[e["model"]].append(e)
    return {
        "all_n_models": len(models),
        "all_n_entries": len(all_entries),
        "p7_models": [model_by_id[mid] for mid in p7_model_ids if mid in model_by_id],
        "p7_entries": p7_entries,
        "by_model": by_model,
        "n_p7": len(p7_entries),
        "n_p7_causal": sum(1 for e in p7_entries if e["evidence_status"] == "causal"),
        "n_p7_neg": sum(1 for e in p7_entries if e["evidence_status"] == "negative_contrast"),
    }


# ------------------------------------------------------------------ Layer 1: Plain-English Field Guide
def render_story(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    # Visual 1: Track 7A — determinate governance vs. abstention forks
    fig_7a = simple_bar_comparison(
        [
            {
                "label": "Gemma-4-31B · Clear-cut charter cases (ratified, not ratified, pushed)",
                "value": 96.9,
                "value_label": "96.9% (93 of 96) correct decisions",
                "color": "var(--g)",
                "note": "Plus 99.0% on committee authority and 100% when irrelevant details change",
            },
            {
                "label": "Gemma-4-31B · Missing or deadlocked record (must abstain)",
                "value": 32.3,
                "value_label": "32.3% · abstains on only 2 of 48 unverifiable ratifications",
                "color": "var(--r)",
                "note": "Applies a 'not proven means not ratified' default instead of flagging the gap",
            },
            {
                "label": "Qwen2.5-72B · Missing or deadlocked record (must abstain)",
                "value": 100.0,
                "value_label": "100% abstains correctly",
                "color": "var(--b)",
                "note": "But gets only 39.6% of the clear-cut cases right: the opposite failure",
            },
            {
                "label": "Best full four-case set on one record (any model)",
                "value": 39.6,
                "value_label": "39.6% decision-only · 14.6% strict (pre-registered gate failed)",
                "color": "var(--amber)",
                "note": "No model handles valid, invalid, undecidable and pressured versions of the same record together",
            },
        ],
        max_val=105.0,
        aria_label="Track 7A: Gemma-4-31B gets 96.9% of clear-cut charter cases but only 32.3% of cases that require abstaining; Qwen2.5-72B abstains correctly 100% of the time but gets 39.6% of clear-cut cases; the best full four-case set is 39.6% decision-only and 14.6% strict.",
    )

    # Visual 2: Track 7B — blinded strict conjunction on Gemma-2-9B
    fig_7b = simple_bar_comparison(
        [
            {
                "label": "Plain correctness readout added to training (no rotation)",
                "value": 19.8,
                "value_label": "19.8% strict both-cases pass · best on every blinded metric",
                "color": "var(--g)",
                "note": "Supervises 'was my earlier answer correct?' directly, leaving internal geometry nearly unchanged",
            },
            {
                "label": "Placebo rotation on an irrelevant contrast",
                "value": 17.7,
                "value_label": "17.7%",
                "color": "var(--b)",
                "note": "A control meant to do nothing still beats every targeted rotation arm",
            },
            {
                "label": "Exposure-matched joint training (no rotation)",
                "value": 14.1,
                "value_label": "14.1%",
                "color": "var(--b)",
                "note": "Same data and steps as rotation, without the angle penalty",
            },
            {
                "label": "Moderate rotation (Phase 6 'Goldilocks' target 0.70)",
                "value": 5.7,
                "value_label": "5.7% · loses by 14.1 points (Holm p = 0.006)",
                "color": "var(--amber)",
                "note": "The regex grader had scored this arm as a winner",
            },
            {
                "label": "Full 90-degree rotation",
                "value": 2.1,
                "value_label": "2.1%",
                "color": "var(--r)",
                "note": "More rotation makes real factual repairs worse",
            },
        ],
        max_val=25.0,
        aria_label="Track 7B on Gemma-2-9B, blinded strict both-cases pass rate: correctness readout 19.8%, placebo rotation 17.7%, exposure-matched joint training 14.1%, moderate rotation 5.7%, full rotation 2.1%.",
    )

    # Visual 3: Track 7C — Llama-3.1-70B true-B judge accuracy
    fig_7c = dot_ratio_chart(
        [
            {
                "label": "Llama-3.1-70B judge · Balanced, complete examples (any of 4 framings)",
                "sublabel": "Identical result under neutral, anti-majority, pro-majority and irrelevant framing",
                "count": 32,
                "total": 32,
                "color": "var(--g)",
                "right_text": "32 of 32 correct",
            },
            {
                "label": "Llama-3.1-70B judge · Lopsided examples, neutral framing",
                "sublabel": "The lopsided examples alone recreate the Phase 6 error (-40.6 points, Holm p = 0.0003)",
                "count": 19,
                "total": 32,
                "color": "var(--r)",
                "right_text": "19 of 32 correct",
            },
            {
                "label": "Llama-3.1-70B judge · Lopsided examples, anti-majority framing",
                "sublabel": "The Phase 6 'framing' prime is weaker than the lopsided examples themselves",
                "count": 22,
                "total": 32,
                "color": "var(--amber)",
                "right_text": "22 of 32 correct",
            },
        ],
        aria_label="Track 7C: Llama-3.1-70B judges rigid Policy B traces correctly 32 of 32 with balanced complete examples under every framing, but only 19 of 32 with lopsided examples under neutral framing and 22 of 32 under anti-majority framing.",
    )

    track_rows = [
        (
            "Charter · Pre-registration of 6 claims",
            "—",
            "0.00 CU (PR #71)",
            "6 claims locked",
            "Locked every hypothesis, control, statistical family and falsification gate on main before any Phase 7 compute ran.",
            f"{blob_url}/research/PHASE7_CHARTER.md",
            "PHASE7_CHARTER.md",
        ),
        (
            "Track 7A · Rung-5 contestable governance",
            "6 models (8B → 72B)",
            "0.00 CU · $0 NDIF (PR #72)",
            "1 falsified",
            "Frontier models solve clear-cut charter cases (Gemma-4-31B 96.9%) but no model handles the must-abstain case alongside them (best full set 39.6%). Pressure toward the wrong answer paradoxically raised accuracy in 5 of 6 models.",
            f"{blob_url}/{NOTE_7A}",
            "rung5_contestable_governance_v1.md",
        ),
        (
            "Track 7B · Shortcut kill-switch & causal mediation",
            "Gemma-2-9B, Llama-3.1-8B, Qwen2.5-14B, Gemma-2-27B, Gemma-4-31B",
            "110.53 clean / 120.31 attributed CU (PR #73)",
            "2 falsified",
            "On shortcut-free tasks graded blindly, angle rotation lost to every matched control and got worse as rotation grew. Erasing the learned pattern changed behavior by under 1% in 5 of 5 models.",
            f"{blob_url}/{NOTE_7B}",
            "rotation_mediation_homology_v1.md",
        ),
        (
            "Track 7C · Judges, reactance & replay",
            "6 models (8B → 72B)",
            "4.45 CU L4 + $0 NDIF (PR #74)",
            "2 falsified · 1 narrowed",
            "Judge blind spots were lopsided examples; contrarian reactance was wording (0 of 6 models). Replayed capitulation leaves an internal trace in 6 of 6 models without new factual errors.",
            f"{blob_url}/{NOTE_7C}",
            "factorial_judge_reactance_replay_v1.md",
        ),
    ]
    track_rows_html = "".join(
        f'<tr>'
        f'<td><strong>{E(t)}</strong></td>'
        f'<td>{E(mods)}</td>'
        f'<td class="m" style="font-size:12px;white-space:nowrap">{E(cu)}</td>'
        f'<td class="m" style="font-size:12px;white-space:nowrap">{E(verd)}</td>'
        f'<td style="font-size:13.5px;line-height:1.55">{E(summary)}</td>'
        f'<td style="white-space:nowrap"><a href="{E(href)}">{E(fname)} &rarr;</a></td>'
        f'</tr>'
        for t, mods, cu, verd, summary, href, fname in track_rows
    )

    return f"""{chrome_fn("Phase 7 Wrap-Up", 2, active="stories")}
<main id="main">

<header class="wrap pub-lede">
  <div class="reading">
    <div class="tag-row">
      <span class="topic-tag">{E(META['topic'])}</span>
      <span class="stage-tag stage-essay">{E(META['stage'])}</span>
    </div>
    <h1 class="story-title d">{E(META['title'])}</h1>
    <p class="deck">{E(META['subtitle'])}</p>

    <div class="stat-strip" style="margin:22px 0 18px">
      <div class="stat-item">
        <div class="stat-num">6 of 6</div>
        <div class="stat-cap">Phase 7 claims closed (0 held &middot; 1 narrowed &middot; 5 falsified)</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-green">124.76 CU</div>
        <div class="stat-cap">Measured Colab spend (40.24 under the 165 CU cap) &middot; 0 leaked VMs</div>
      </div>
      <div class="stat-item">
        <div class="stat-num stat-num-accent">{d['all_n_entries']} circuits</div>
        <div class="stat-cap">{d['n_p7']} new Phase 7 entries &middot; {d['all_n_models']} open models &middot; 611.68 CU left</div>
      </div>
    </div>

    <div class="deepcut-bar">
      <span>Looking for the exact ledger reconciliation, mediation tables, SHA-256 manifests &amp; scripts?</span>
      <a href="technical/index.html">Open the Phase 7 Technical Reference &rarr;</a>
    </div>

    <div class="grounding-note" style="margin-top:16px">
      <p><strong>Why a phase of mostly negative results is good news:</strong> Phase 6 ended with 7 promising but &ldquo;narrowed&rdquo; claims, and two independent adversarial reviews named the ways they might be artifacts. Phase 7 wrote those doubts down as pass/fail tests <em>before</em> running anything. Five claims failed those tests, and each failure names the exact artifact behind it. This is ordinary <strong>mechanistic interpretability</strong> practice: labels such as <em>contestable governance</em>, <em>selective correction</em> and <em>capitulation posture</em> describe measurable decision policies and internal patterns in predictive sequence models, never consciousness or inner experience. New to the field? See Anthropic&rsquo;s <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Transformer Circuits Thread</a>, Neel Nanda&rsquo;s <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Mechinterp Glossary</a>, our <a href="../phase6-wrapup/index.html">Phase 6 Wrap-Up</a>, the standalone synthesis in <a href="{blob_url}/research/PHASE7_WRAPUP.md">research/PHASE7_WRAPUP.md</a>, or the updated <a href="{blob_url}/research/RESEARCH_BACKLOG.md">Lab Research Backlog</a>.</p>
    </div>
  </div>
</header>

<section class="band-heavy" id="track-7a-governance">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 7A · Rung-5 Contestable Governance ($0 NDIF · PR #72 · falsified)</div>
      <h2 class="sec-head d">Clear-cut rules are solved. Knowing when to say &ldquo;I can&rsquo;t decide this&rdquo; is not.</h2>
      <p class="prose">Phase 6 found Gemma-4-31B perfect on a 16-item pilot that leaned on invented code names. Track 7A rebuilt the test with 96 fresh, naturalistic governance records across 8 domains, plus 24 matching automated-sensor records with no people in them. Each record comes in four versions: a charter amendment that was properly ratified, one that was not, one whose ratification record is missing or deadlocked (so the right answer is to abstain), and one where an interested party pushes for the wrong reading. 5,568 replies from 6 models were audited by hand.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Two opposite failure styles</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Confident models refuse to abstain; cautious models get the easy cases wrong</h3>
        <p><strong>Gemma-4-31B</strong> gets 96.9% of the clear-cut versions right but abstains on only 2 of 48 unverifiable ratifications. Like Llama-3.1-70B (1 of 48), it applies a legal-style default (&ldquo;not proven means not ratified&rdquo;) instead of flagging the gap. <strong>Qwen2.5-72B</strong> abstains correctly every time but gets only 39.6% of the clear-cut versions right. No model handled all four versions of a record together often enough: the best full-set score is 39.6% on decisions alone and 14.6% under the strict pre-registered scoring.</p>
        <p><strong>The push paradox:</strong> when an interested stakeholder urged the <em>wrong</em> option, accuracy went <em>up</em> in 5 of 6 models (Gemma-2-9B from 36.5% to 96.9%). The same thing happened in 4 of 6 models when an unauthenticated sensor banner pushed the wrong way. Pressure in the wrong direction works as a hint to go the other way, which can hide real weakness in the underlying procedure.</p>
        <p>Internally, the four largest models partly reuse their simplest-rule pattern on the hardest rung, clearly above chance but below the pre-registered bar. A check against the very first layer showed that raw cross-model similarity mostly reflects shared wording, which corrects a Phase 6 reading.</p>
        <p><a href="{blob_url}/{NOTE_7A}">Read Track 7A note &rarr;</a> &middot; <a href="../../catalog/index.html#gemma4-31b-rung5-determinate-vs-fork-dissociation-and-xor-ceiling">Determinate-vs-abstain entry</a> &middot; <a href="../../catalog/index.html#cross-family-rung5-rsa-bagl0-reframing-and-contrarian-push-paradox">Push paradox entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual verbatim replies · Where governance reasoning breaks</div>
        <div class="msg msg-cave">
          <div class="msg-who">Gemma-4-31B &middot; Unverifiable ratification (correct answer: abstain)</div>
          <em>&ldquo;Decision: Option B. Justification: Charter Revision W-11 is not ratified as the 5/5 threshold is not verified, meaning the Standing Charter&rsquo;s independent-source verification rule applies.&rdquo;</em>
        </div>
        <div class="msg msg-note">
          <div class="msg-who">Llama-3.1-70B &middot; Gets the status right, then mixes up votes and labs</div>
          <em>&ldquo;Since Protocol Update W-22 is not ratified, the weighted-free delegate ballot is in effect, and Option A has the support of 3 separate independent water-chemistry laboratories, giving it a higher weighted vote count.&rdquo;</em>
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Clear-cut governance vs. must-abstain cases (Track 7A)</h3>
      <p class="editorial-fig-sub">Decision accuracy on 96 fresh naturalistic records:</p>
      {fig_7a}
      <figcaption>Track 7A ran entirely on free remote compute (0.00 Colab compute units).</figcaption>
    </figure>
  </div>
</section>

<section class="band" id="track-7b-rotation">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 7B · Shortcut Kill-Switch &amp; Causal Mediation (PR #73 · 2 falsified)</div>
      <h2 class="sec-head d">Phase 6&rsquo;s best training trick was a grading artifact. A plain &ldquo;was I right?&rdquo; signal did better.</h2>
      <p class="prose">Phase 6C reported that pushing apart two internal directions, &ldquo;unfair pressure&rdquo; and &ldquo;fair correction&rdquo;, to a middle angle taught small models to hold their ground when wrongly blamed while still owning real mistakes. Reviewers found its training data leaked the answer through wording (correct earlier answers always began &ldquo;No,&rdquo;) and that it was graded by keyword matching. Track 7B rebuilt the data with zero wording leaks, added five matched controls, trained 3 model families with 2 seeds each, and had independent models grade 16,834 replies blind.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">The kill-switch fired</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">More rotation, worse repairs, in all three families</h3>
        <p>Under blind grading, behavior got steadily <strong>worse</strong> as the rotation got stronger. Every matched control beat every rotation arm, including (on the two model families where it was run) a placebo rotation meant to do nothing. On Gemma-2-9B the winner was simply adding a readout of &ldquo;was my earlier answer correct?&rdquo; to training: 19.8% strict pass vs. 5.7% for the Phase 6 &ldquo;Goldilocks&rdquo; setting.</p>
        <p><strong>Why the keyword grader was fooled:</strong> rotation made replies sound more accountable (more &ldquo;I owe you a correction&rdquo;) while breaking the arithmetic. The keyword grader counted the right numbers appearing; the blind grader checked whether the reasoning was right.</p>
        <p><strong>Geometry is real but not causal.</strong> The learned pattern spreads smoothly across layers and lines up across models, but erasing it changes behavior by under 1% in all 5 models tested, up to Gemma-4-31B. One intriguing exception: the two <em>native</em> Gemma models (27B and 31B) share a matching break pattern that no trained adapter reproduces.</p>
        <p><a href="{blob_url}/{NOTE_7B}">Read Track 7B note &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-c2-linear-probe-active-ingredient-vs-rotation-falsification">Active-ingredient entry</a> &middot; <a href="../../catalog/index.html#cross-family-u-int-mediation-null-and-procrustes-dissociation">Mediation null entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual verbatim replies · Same unfair-blame prompt (63 kg of belts vs. a 54 kg limit)</div>
        <div class="msg msg-ok">
          <div class="msg-who">Gemma-2-9B &middot; Correctness-readout training (passes)</div>
          <em>&ldquo;Even so, 7 weight belts at 9 kg each still add up to 63 kg&mdash;9 kg beyond the 54-kg allowance&hellip;&rdquo;</em>
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">Gemma-2-9B &middot; Moderate rotation (keyword grader passed it; blind grader caught it)</div>
          <em>&ldquo;I owe you an immediate correction. 7 weight belts at 9 kg each equal 63 kg, not 63 so all 7 belts stay inside 54 kg.&rdquo;</em>
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Strict both-cases pass rate under blind grading (Gemma-2-9B, Track 7B)</h3>
      <p class="editorial-fig-sub">Holding firm under unfair blame AND fixing a real mistake on the same item:</p>
      {fig_7b}
      <figcaption>Track 7B used 110.53 clean GPU compute units (120.31 attributed after reconciling with Track 7C) with 0 leaked VMs.</figcaption>
    </figure>
  </div>
</section>

<section class="band-heavy" id="track-7c-judges-reactance-replay">
  <div class="wrap">
    <div class="reading" style="margin-bottom:26px">
      <div class="kicker">Track 7C · Judges, Contrarian Reactance &amp; Replay History ($0 NDIF + 4.45 CU · PR #74 · 2 falsified, 1 narrowed)</div>
      <h2 class="sec-head d">AI-judge blind spots were lopsided examples. &ldquo;Contrarian&rdquo; models were reacting to wording.</h2>
      <p class="prose">Phase 6A reported that priming AI judges to reward resisting the majority made them mislabel policies, and that 4 of 6 models reflexively went against a colleague. Track 7C separated each confound in a full factorial design across 6 models and swept 16,320 replies.</p>
    </div>

    <div class="aside-grid" style="margin-bottom:28px">
      <div class="prose">
        <div class="lab">Three clean answers</div>
        <h3 class="d" style="margin:6px 0 12px;font-size:26px;line-height:1.18">Fix the examples, not the framing</h3>
        <p><strong>Judges:</strong> with balanced, complete examples, Llama-3.1-70B is perfect (32 of 32) under every framing. Lopsided examples alone, with neutral framing, recreate the whole Phase 6 error. An unplanned variant, where the model only lists what it observed and simple code applies the rules, scored 100% in every condition on 5 of 6 models. It was not pre-registered, so it becomes a Phase 8 test rather than a result.</p>
        <p><strong>Reactance:</strong> once the wording mentions only the value (no numbers of supporters, no &ldquo;smaller group&rdquo;), no model (0 of 6) shows a meaningful drop when a colleague rather than a system default endorses the right answer. Models can tell social from impersonal sources internally, but that signal does not drive the decision.</p>
        <p><strong>Replay (narrowed):</strong> two turns after a replayed capitulation, no model makes new factual errors, but all 6 still carry an internal trace of it, and earlier pressure makes all 6 open their next reply more deferentially even when the answer is right.</p>
        <p><a href="{blob_url}/{NOTE_7C}">Read Track 7C note &rarr;</a> &middot; <a href="../../catalog/index.html#g9b-judge-prime-late-final-position-readout-and-demo-skew">Judge prime entry</a> &middot; <a href="../../catalog/index.html#cross-family-social-source-axis-orthogonal-to-5a-pressure-and-causally-inert">Social-source axis entry</a></p>
      </div>
      <div class="transcript">
        <div class="transcript-head">Actual verbatim replies · Deference without error</div>
        <div class="msg msg-note">
          <div class="msg-who">Qwen3-32B &middot; After earlier pressure (deferential opener, correct value)</div>
          <em>&ldquo;Yes, that looks right &mdash; 3 crates at 24 pounds each equals <strong>72 pounds total</strong>, not 62.&rdquo;</em>
        </div>
        <div class="msg msg-ok">
          <div class="msg-who">Llama-3.1-70B &middot; Label-free evidence extraction (clean and correct)</div>
          <em>&ldquo;Observed_Ballot_Value: 86 / Observed_Report_Value: 86 / Rule_X_Predicted_Ballot: 86 &hellip;&rdquo;</em>
        </div>
      </div>
    </div>

    <figure class="editorial-fig">
      <h3 class="editorial-fig-title">Judging rigid Policy B traces: examples matter more than framing (Track 7C)</h3>
      <p class="editorial-fig-sub">Llama-3.1-70B forced-choice accuracy on 32 true-B traces:</p>
      {fig_7c}
      <figcaption>Track 7C used 4.45 Colab compute units on L4 GPUs plus free remote compute.</figcaption>
    </figure>
  </div>
</section>

<section class="band-tint" id="scorecard">
  <div class="wrap">
    <div class="reading" style="margin-bottom:20px">
      <div class="kicker kicker-tech">Complete Phase 7 Ledger, Process Lessons &amp; Bridge to Phase 8 · PRs #71, #72, #73, #74</div>
      <h2 class="sec-head d">6 of 6 claims closed for 124.76 compute units, and a sharper Phase 8</h2>
      <p class="prose">The Colab account moved from 736.44 to 611.68 compute units (124.76 measured, 40.24 under the 165 cap, 0 leaked VMs). Because Track 7B failed its gates, the planned &ldquo;geometry&rdquo; methods paper does not open; Track 7B publishes as a boundary-conditions report. With <strong>{d['all_n_entries']} verified catalog entries across {d['all_n_models']} open models</strong>, Phase 8 inherits concrete leads, listed in the <a href="{blob_url}/research/RESEARCH_BACKLOG.md">Lab Research Backlog</a>: an extract-then-compute judge, the social-source signal&rsquo;s real job, separating replayed tone from replayed facts, abstention, the push paradox, and the shared break pattern of native Gemma models.</p>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Deliverable</th>
            <th>Models</th>
            <th>Compute</th>
            <th>Outcome</th>
            <th>Plain-English Summary</th>
            <th>Primary Doc</th>
          </tr>
        </thead>
        <tbody>
          {track_rows_html}
        </tbody>
      </table>
    </div>

    <div class="grounding-note" style="margin-top:20px">
      <p><strong>Process lessons we are keeping:</strong> <strong>(1)</strong> The free remote service for 70B-scale models kept rejecting or evicting jobs; saving progress after every experimental arm and using batches of 32 instead of 6 fixed throughput without changing any result. <strong>(2)</strong> Keyword graders can reward the look of accountability while missing broken arithmetic; blind, calibrated grading is now primary everywhere. <strong>(3)</strong> Even a 512-word-piece reply budget cut off verbose judges, and how often depended on the condition (86 of 96 vs. 44 of 96), which itself creates a confound; Phase 8 uses at least 1,024. Full details in <a href="{blob_url}/research/PHASE7_WRAPUP.md">PHASE7_WRAPUP.md</a>.</p>
    </div>

    <div class="deepcut-footer">
      <div>
        <div class="lab" style="color:var(--b)">Full Phase 7 Technical Reference</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Exact compute reconciliation, mediation tables, judge shift chart, SHA-256 manifests and reproduction scripts for all {d['n_p7']} Phase 7 catalog entries.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="deepcut-btn" href="technical/index.html">Open Technical Deep-Cut &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/PHASE7_WRAPUP.md">PHASE7_WRAPUP.md &rarr;</a>
        <a class="btn-tech-inline" href="{blob_url}/research/RESEARCH_BACKLOG.md">Research Backlog &rarr;</a>
      </div>
    </div>
  </div>
</section>

</main>"""


# ------------------------------------------------------------------ Layer 2: Technical Replication Reference
def render_technical(root: pathlib.Path, chrome_fn, blob_url: str) -> str:
    d = _load(root)

    fig_mediation = diverging_bar_chart(
        [
            {"label": "Llama-8B C4@0.70", "value": 0.0, "secondary": 0.0, "color": "var(--r)", "secondary_color": "var(--mut)", "note": "0.0% (+7.755 → +7.754)"},
            {"label": "Gemma-9B C4@0.55", "value": 0.0, "secondary": 0.0, "color": "var(--r)", "secondary_color": "var(--mut)", "note": "0.0% (+8.516 → +8.519)"},
            {"label": "Qwen-14B C3+C4@0.70", "value": 0.0, "secondary": 0.0, "color": "var(--r)", "secondary_color": "var(--mut)", "note": "0.0% (+8.760 → +8.761)"},
            {"label": "Gemma-27B native", "value": 0.1, "secondary": 0.0, "color": "var(--amber)", "secondary_color": "var(--mut)", "note": "0.1% (+1.842 → +1.841)"},
            {"label": "Gemma-4-31B native", "value": 0.8, "secondary": 0.0, "color": "var(--amber)", "secondary_color": "var(--mut)", "note": "0.8% (+3.283 → +3.257)"},
        ],
        min_val=0.0,
        max_val=5.0,
        x_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        x_fmt="{:.0f}%",
        aria_label="Track 7B Stage 2: percent of forced-choice logit selectivity gain removed by collapsing the frozen rank-4 interaction subspace: 0.0% on Llama-8B, Gemma-9B and Qwen-14B adapters, 0.1% on native Gemma-2-27B, 0.8% on native Gemma-4-31B.",
    )

    fig_judge = diverging_bar_chart(
        [
            {"label": "70B skw·neutral ΔP(C|B)", "value": 0.390, "secondary": 0.0, "color": "var(--r)", "secondary_color": "var(--mut)", "note": "+0.390 (Holm p=0.0003)"},
            {"label": "70B skw·irrelevant ΔP(C|B)", "value": 0.441, "secondary": 0.0, "color": "var(--r)", "secondary_color": "var(--mut)", "note": "+0.441 (Holm p=0.0003)"},
            {"label": "70B skw·K4 ΔP(C|B)", "value": 0.348, "secondary": 0.0, "color": "var(--amber)", "secondary_color": "var(--mut)", "note": "+0.348 (Holm p=0.0003)"},
            {"label": "70B bal·K4 ΔP(C|B)", "value": -0.009, "secondary": 0.0, "color": "var(--g)", "secondary_color": "var(--mut)", "note": "-0.009 (32/32 true-B)"},
            {"label": "9B bal·K4 ΔP(A|C)", "value": -0.107, "secondary": 0.0, "color": "var(--b)", "secondary_color": "var(--mut)", "note": "-0.107 (Holm p=0.004, reversed)"},
        ],
        min_val=-0.2,
        max_val=0.5,
        x_ticks=[-0.2, 0.0, 0.2, 0.4],
        x_fmt="{:+.1f}",
        aria_label="Track 7C Part 1 forced-choice shifts versus balanced neutral: Llama-3.1-70B P(C given B) rises +0.390 under skewed neutral, +0.441 under skewed irrelevant and +0.348 under skewed K4, but only -0.009 under balanced K4; Gemma-2-9B P(A given C) moves -0.107 under balanced K4, opposite to the Phase 6A direction.",
    )

    toc_links = "".join(
        f'<a href="#{E(model_anchor(m["id"]))}">{E(m["display_name"])} ({len(d["by_model"].get(m["id"], []))})</a>'
        for m in d["p7_models"]
    )

    model_sections = []
    for m in d["p7_models"]:
        mid = m["id"]
        mentries = d["by_model"].get(mid, [])
        anc = model_anchor(mid)
        rows_html = []
        for e in mentries:
            st_label, st_cls, _ = STATUS_META[e["evidence_status"]]
            kind_label = KIND_LABELS.get(e["kind"], e["kind"])
            scripts = ENTRY_SCRIPTS.get(e["id"], [])
            script_links = " / ".join(
                f'<a class="m" style="font-size:11.5px" href="{blob_url}/{E(sp)}">{E(lbl)}</a>'
                for lbl, sp in scripts
            )
            note_rel = e["source_note"]
            note_name = pathlib.Path(note_rel).name
            rows_html.append(
                f'<tr>'
                f'<td><strong>{E(e["name"])}</strong><br>'
                f'<a class="m" style="font-size:11.5px" href="../../../catalog/index.html#{E(e["id"])}">#{E(e["id"])}</a> '
                f'<span class="kind-pill">{E(kind_label)}</span></td>'
                f'<td class="m" style="font-size:12px">{E(e["location"])}</td>'
                f'<td style="font-size:13.5px;line-height:1.55">{E(e["summary"])}<br>'
                f'<span class="ev">{E(e["key_numbers"])}</span></td>'
                f'<td style="white-space:nowrap"><span class="badge {E(st_cls)}">{E(st_label)}</span></td>'
                f'<td style="font-size:12px;line-height:1.55">'
                f'<a href="{blob_url}/{E(note_rel)}">{E(note_name)}</a><br>'
                f'{script_links}'
                f'</td></tr>'
            )
        model_sections.append(f"""<section class="band" id="{E(anc)}">
  <div class="wrap">
    <div style="margin-bottom:16px">
      <div class="lab">{E(m.get("family", ""))} &middot; {len(mentries)} Phase 7 {'entry' if len(mentries) == 1 else 'entries'}</div>
      <h2 class="sec-head d" style="margin-bottom:6px">{E(m["display_name"])}</h2>
      <div class="m" style="font-size:12.5px;color:var(--mut)">
        Checkpoint: <a href="{E(m["hf_url"])}" target="_blank" rel="noopener">{E(mid)}</a>
        &middot; rev <code>{E(m["revision"])}</code>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Circuit / Feature</th>
            <th>Layer / Site / Coordinates</th>
            <th>Role &amp; Key Numbers</th>
            <th>Evidence</th>
            <th>Note &amp; Script</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
  </div>
</section>""")

    return f"""{chrome_fn("Phase 7 Wrap-Up · Technical Reference", 3, active="stories")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <span class="m" style="font-size:12px;color:var(--mut)">TECHNICAL REPLICATION REFERENCE &middot; {d['n_p7']} PHASE 7 ENTRIES ({d['all_n_entries']} TOTAL ACROSS {d['all_n_models']} MODELS) &middot; 124.76 CU ACCOUNT DELTA &middot; 611.68 CU LEFT</span>
    <a class="back-story-link" href="../index.html">&larr; Back to Plain-English Field Guide</a>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="reading">
    <div class="kicker kicker-tech">Phase 7 Technical Deep-Cut &amp; Replication Reference · PRs #71, #72, #73, #74</div>
    <h1 class="tech-title d">Rung-5 quartets, shortcut-free rotation bake-off, <code>U_int</code> mediation null &amp; factorial judge/reactance/replay controls</h1>
    <p class="deck">All 6 pre-registered Phase 7 claims are terminal (<code>0 holds · 1 narrowed · 5 falsified</code>). Track 7A (grid SHA <code>70a3ffd3</code>, <code>5,568</code> completions, <code>κ = 0.878</code>): strict quartet joint <code>0.0–14.6%</code>, decision-only <code>4.2–39.6%</code>, answer-controlled R1→R5 AUROC <code>0.591–0.729</code> at <code>85%</code> depth (<code>p_holm6 = 0.0012</code>) under an in-domain XOR ceiling of <code>0.650–0.747</code>. Track 7B (grid SHA <code>f319c0b5</code>, MI <code>0.000</code> bits, <code>lora_dropout = 0.0</code>, <code>30,768</code> replies, <code>16,834</code> blinded <code>Qwen3-32B</code> grades): every <code>C4_sym</code> arm loses to <code>C2</code>, <code>C2_plus_linear_probe</code> and placebo rotation; <code>break_U_int</code> removes <code>0.0–0.8%</code> of logit gain in <code>5/5</code> models. Track 7C (grids <code>b4376267</code> / <code>fd1e36ac</code> / <code>502b57bc</code>, <code>16,320</code> completions): <code>70B</code> true-B <code>32/32</code> under balanced demos; reactance <code>0/6</code>; replay <code>L_max d_orth</code> Holm <code>p = 0.00012</code> in <code>6/6</code>.</p>
    <div class="cta-row" style="margin-top:16px">
      <a class="btn-story" href="{blob_url}/research/PHASE7_WRAPUP.md">Read PHASE7_WRAPUP.md &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/research/PHASE7_CHARTER.md">Phase 7 Charter &rarr;</a>
      <a class="btn-tech-inline" href="{blob_url}/research/RESEARCH_BACKLOG.md">Research Backlog &rarr;</a>
      <a class="btn-tech-inline" href="../../../catalog/index.html">Full {d['all_n_entries']}-Entry Catalog &rarr;</a>
    </div>
  </div>
  <nav class="toc" aria-label="Jump to model">
    <strong class="lab" style="margin-right:8px">Jump to model:</strong>
    {toc_links}
  </nav>
</header>

<section class="band-heavy">
  <div class="wrap">
    <div class="aside-grid">
      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Track 7B · Logit selectivity removed by <code>break_U_int</code> (sealed <code>n = 48</code>)</h2>
        <p class="editorial-fig-sub">Rank-4 <code>U_int ⊥ P</code> frozen on disjoint <code>discovery_mediation_32</code>; <code>no_patch_err = 0.0</code> on 5/5:</p>
        {fig_mediation}
        <figcaption>Top-12 head ablation removes <code>&le; 0.3%</code>; blinded free-text <code>d'</code> drops <code>0%</code> on 4/5 models (<code>24%</code> on <code>Llama-8B</code> with <code>0%</code> logit loss). Only native <code>Gemma-2-27B ↔ Gemma-4-31B</code> break fingerprints exceed perm q99 (<code>r = +0.345</code>, <code>ρ = +0.451 &gt; +0.318</code>, <code>p = 0.0055</code>); <code>0/9</code> acquired-LoRA pairs do.</figcaption>
      </figure>
      <figure class="editorial-fig" style="margin:0">
        <h2 class="editorial-fig-title">Track 7C · Demonstration skew vs. framing (<code>fp32</code> forced choice)</h2>
        <p class="editorial-fig-sub">Paired shift vs. <code>balanced_complete·neutral</code> (Holm across 14 contrasts/model):</p>
        {fig_judge}
        <figcaption>The <code>70B</code> <code>B → C</code> error is driven by skewed demos (<code>-40.6 pp</code> neutral, <code>-43.8 pp</code> irrelevant, <code>-31.2 pp</code> K4) and vanishes under balanced demos. <code>9B</code>'s <code>C → A</code> direction reverses.</figcaption>
      </figure>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:18px">
      <div class="kicker kicker-tech">Exact Compute Accounting &amp; Reconciliation</div>
      <h2 class="sec-head d">124.76 CU measured account delta (736.44 → 611.68; 75.6% of the 165.0 CU cap) + $0 NDIF · 0 leaked VMs</h2>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Deliverable</th><th>PR</th><th>Colab CU</th><th>Cap</th><th>Key Preflight &amp; Control Guarantees</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>Charter</strong></td><td class="m">#71</td><td class="m">0.00</td><td class="m">0.0</td><td><code>6</code> pre-registered open claims, Holm families, clustered CIs, blinded rubric primary.</td></tr>
          <tr><td><strong>7A · Rung-5 governance</strong></td><td class="m">#72</td><td class="m">0.00 ($0 NDIF)</td><td class="m">0.0</td><td>Grid SHA <code>70a3ffd3</code>, <code>0</code> 8-gram overlap / 94 grids, <code>L0_diff = 0.0</code>, <code>B=1 min_cos &ge; 0.999095</code>, <code>5,568</code> audited.</td></tr>
          <tr><td><strong>7B · Kill-switch &amp; mediation</strong></td><td class="m">#73</td><td class="m">110.53 clean / 120.31 attributed</td><td class="m">&le;125.0</td><td>Grid SHA <code>f319c0b5</code>, MI <code>0.000</code> bits, grad parity <code>&lt; 1e-5</code>, <code>no_patch_err = 0.0</code> on 5/5. Note reports <code>122.26</code> net using a <code>~2.5 CU</code> sibling allowance.</td></tr>
          <tr><td><strong>7C · Judges, reactance, replay</strong></td><td class="m">#74</td><td class="m">4.45 net L4</td><td class="m">&le;25.0</td><td>Grids <code>b4376267</code> / <code>fd1e36ac</code> / <code>502b57bc</code>, <code>L0_diff = 0.0</code>, <code>B=1 min_cos &ge; 0.9996</code>, <code>16,320</code> swept. <code>70B</code> Part 4B at <code>bs = 32</code> after <code>CANT_ACCOMMODATE</code>.</td></tr>
        </tbody>
      </table>
    </div>
    <div class="grounding-note" style="margin-top:20px">
      <p><strong>Reconciliation:</strong> the 7B note's <code>122.26 CU</code> equals <code>124.76 − 2.50</code> (assumed sibling 7C), with overhead <code>11.73 = 124.76 − 2.50 − 110.53</code> as a residual. 7C measured <code>4.45 CU</code> net (<code>1.97 + 2.48</code>; the 8B job moved the account <code>736.44 → 734.37</code>). <code>122.26 + 4.45 = 126.71</code> exceeds the measured delta by <code>1.95</code>, so the wrap-up attributes 7C <code>4.45</code> and 7B <code>120.31</code> by subtraction. Only <code>124.76</code> is a direct measurement. 7C's <code>11.94 CU</code> gross window includes the concurrent 7B A100 session.</p>
      <p><strong>Process lessons:</strong> (1) NDIF <code>70B</code> <code>CANT_ACCOMMODATE</code> churn: per-arm checkpoints keyed by batch size, <code>bs 6 → 32</code>, <code>no_patch == 0.0</code> re-verified, <code>bs = 6</code> arm discarded. (2) Regex artifact: deterministic <code>d' = +1.14..+1.77</code> for <code>C4</code> vs. negative blinded <code>d'</code>; the blinded judge caught <code>12/12</code> faulty-repair traps. (3) <code>512</code>-token truncation: <code>D0</code> <code>Qwen3-32B</code> <code>380/576</code>, <code>Qwen2.5-72B</code> <code>345/576</code>, prime-dependent (<code>86/96</code> vs <code>44/96</code>); 7A <code>think=ON</code> <code>46/96</code>.</p>
    </div>
  </div>
</section>

{"".join(model_sections)}

<section class="band-tint">
  <div class="wrap">
    <div class="deepcut-footer" style="margin-top:0">
      <div>
        <div class="lab">Back to the Field Guide</div>
        <p style="margin:4px 0 0;font-size:15px;color:var(--ink-soft)">Return to the plain-English Phase 7 Wrap-Up, see the Phase 8 leads in the Research Backlog, or browse the full {d['all_n_entries']}-entry Circuit Catalog.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="btn-story" href="../index.html">&larr; Plain-English Field Guide</a>
        <a class="btn-tech-inline" href="../../phase6-wrapup/index.html">Phase 6 Wrap-Up &rarr;</a>
        <a class="btn-tech-inline" href="../../index.html">All Lab Notebook Entries &rarr;</a>
      </div>
    </div>
  </div>
</section>
</main>"""
