# Round 16: REUSE, does an update land on the part or on the surface string?
v2 2026-12-04 after the Opus adversarial review of v1 (verdict: not registerable; F1 reversal predetermined, F2 Arm L
foils passable by "not the name in the question", F3 reuse overlaps Def 1). Author decisions 2026-12-04:
- Strong compositionality is DEFINED by transplant (a state intervention at a site fixed by the role).
- Reuse is a registered test of a predicted CONSEQUENCE: systems that fail transplants store updates by surface form.
- "Revise, pilot, register": pilot on validation worlds only, register, then run both arms.

## What reuse measures
An update about part x is taught through wholes of one form (one phrasing, one variant). Reuse asks whether it reaches
x in wholes whose SURFACE never appeared in the update. A store keyed on surface strings fails such a test; a store keyed
on parts (or on part classes) passes it. The registered tests are chosen so that this holds (checked by references).
Reuse_B = paired change on B (post-update minus pre-update score on the same items, untaught facts correcting drift)
divided by the paired change on the taught form A; numerator and denominator reported with the ratio.
Aptness: denominator >= 0.30, else "not apt". Apt rate reported per system.

## Arm W: WEAVE learners (experiments/e70_*)
- Systems: the 20 selected neural runs of E67 without replay, retrained from selected.json with the identical recipe
  through P3 on test seeds 0-4, on the GPU type recorded in E67. Identity check: M2 k4-new within 0.05 of the E67 run;
  flagged runs are excluded from contrasts and listed. References: S* (solvability), W3 5-gram (surface-keyed: predicted
  fail), W3c class-based 5-gram (class-keyed: predicted pass on R2f), W0 lookup of seen experiences. Count references
  absorb P4 by adding counts.
- Update phase P4 (after P3; its own RNG stream, seed + 7000, so P1-P3 and all earlier test items are unchanged):
  per seed 100 facts at n = 2 and 100 at n = 8, plus 200 untaught control facts. Each fact "x r y" uses old entity
  types whose type pair never co-occurred (any variant, any relation, any phase), excluding F0/M0 pool-2 pairs; every
  fact has its own entities (no entity in two facts); facts stratified by entity-frequency tercile. Taught only as E1
  canonical statements in ONE variant of x and of y, padded with old-distribution experiences at the P3 ratio.
  Schedule: P4 epochs chosen on the validation world (seed 1000) from {1, 2, 4, 8} as the smallest value whose median
  R0 over the 20 configs is >= 0.90 at n = 8; the same value for every system; optimizer as P3; EWC anchors kept.
- Items: forced choice between the correct sequence and foils that replace one entity with an entity TAUGHT IN P4 the
  same number of times in the same role and never co-occurring with the other entity (exposure- and prior-matched).
  Scores exclude the first token. Every item is also scored before P4 (paired control). Per-foil-type results reported.
  R0 (taught form A): "x r y" vs "x r y_f".
  R2f (other variant, forward): "x2 r y" vs "x2 r y_f", x2 the untaught variant of x. Surface never taught.
  R1 (converse): "y r' x" vs "y r' x_f". Registered REPLICATION of the reversal failure of next-token training.
  R3r (nested, unit on the right): "z R2 x r y" vs foil; exploratory (a surface store passes it).
  R4 locality: change on M0 and M4a items.
- Positive controls (measurement ceilings, not systems under test): for llama-frozen-plain and mamba-frozen-plain,
  P4 taught as E2 (statement ; converse paraphrase) gives the R1 ceiling; P4 taught in both variants gives the R2f
  ceiling. Old-fact converse recall before P4 (E1-only P1 facts, scored "y r' x") reported for every system.
- Predictions:
  P-W1 references: W3 R2f reuse < 0.20; W3c R2f reuse >= 0.60; S* >= 0.90 on R2f and R1 (validity of R2f/R1 as
       surface-vs-part tests; if W3 or W3c misses, R2f is declared non-separating and reported raw).
  P-W2 every apt neural system: R2f reuse < 0.50 (updates stored by surface form; F-abs new-variant was 0.50-0.62).
  P-W3 every apt neural system: R1 reuse < 0.30 (replication), with the E2-taught ceiling >= 0.70.
- Primary contrast D1: best apt neural R2f reuse (re-selected inside each bootstrap replicate) < 0.50; verdict by the
  95% CI (paired cluster bootstrap over seeds and facts, as E69).

## Arm L: 7B language models (experiments/e71_*)
- Models: Llama-3.1-8B, Qwen2.5-7B, OLMo-2 7B (read-time routers), Pythia-6.9b (positional binder). 3 seeds.
- Facts: 120 per seed "The <A> is on top of the <B>." over the battery's 5 asymmetric relations (canonical phrasing),
  nonce names of 2-3 tokens absent from a 1M-word sample (same filter as the blicket items), each name in one fact.
- Conditions:
  (a) weights: LoRA (rank 16, attention + MLP) on the canonical sentences only; epochs and lr chosen on a validation
      seed (40 facts) as the fewest epochs with R0 >= 0.90; no question format in training; no facts in context.
  (b) weights + self-recall: the model first completes "The <A> is on top of the" greedily from its weights; its own
      completion is placed in context; then the converse question. Holds retrieval constant and lets the model read
      the role at question time.
  (c) ceiling: LoRA on both phrasings (converse-augmented).
  (d) exploratory: facts in context (a reading test).
- Items: R0 "What is the <A> on top of?" and R1 "What is under the <B>?", each a two-way choice between the correct
  name and a foil name from ANOTHER taught fact with the same relation, role and exposure, matched in token count;
  neither candidate appears in the question; scored per token of the candidate. Pre-update scores give the paired control.
- Predictions (from the anthology classes):
  P-L1 routers, (a): R1 reuse < 0.30 where apt (replication), with (c) R1 >= 0.80.
  P-L2 routers: (b) minus (a) on R1 >= 0.30 (a read-time router builds the role from context once it holds the fact).
  P-L3 Pythia-6.9b: (b) minus (a) on R1 < 0.15 (it answers by order of mention even in context).
- Primary contrast D2: routers pooled, (b) minus (a) on R1 >= 0.30; model as cluster with facts nested; inference
  limited to these models.
- Before citing related work, check Lampinen et al. 2025 (in-context vs fine-tuning generalization, reversals) and
  Golovneva et al. 2024 (reverse training); cite only what is verified.

## Holm over D1 and D2; everything else exploratory. Node and GPU type recorded.

## Why no diffusion arm
Figure placement in both phrasings is 0.35-0.53 in every denoiser before any update, so a reuse score would sit inside
the floor of the role metric. Listed as untested.

## Pilot (validation worlds and the validation LM seed only; no test item scored before registration)
W: generator feasibility (counts per tercile, never-co-occurred pairs, exposure-matched foils), the P4 epoch rule,
identity check on two configs. L: nonce filter, LoRA schedule, self-recall parse rate, ceiling check on one model.
