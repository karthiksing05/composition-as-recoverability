# Round 13: an anthology of inductive biases, inspected mechanistically
Registered 2026-12-02, before any round-13 run. Driver: author decision of 2026-12-02 to pivot the paper to "an
anthology of architectures / inductive biases, inspected mechanistically to reveal the way in which they are and aren't
compositional" ("Let's go for this"). Rounds 10-12 stay as reported: kappa did not rank reach at matched benchmark
scores (E46, E48, E51), and the context-agnostic score separated references from frontier systems without ranking the
frontier (E55, E57; E56 partial). The predictive claim of the paper becomes a categorical one, registered here.

## The battery (one per system; every test causal or on parts new to every fitted procedure)
B1 Binding locus. Roles fixed by meaning; converse paraphrase (text) or moved / occluded scenes (images).
   Measures: role transfer of a canonical-fitted role readout (0 = word order / place); causal: patch the first-mentioned
   noun (or the left region) vs the noun chosen by meaning, and read which role changes.
   POSITION if transfer < 0.30 and the first-mentioned patch changes the figure of canonical and the ground of converse
   wholes; MEANING if transfer >= 0.70 or the meaning-chosen patch writes the figure in both phrasings from the state.
B2 Combination operation. kappa of the whole state against the concatenation (1) and sum (0) references; swap
   displacements (CA, E55-E57) as a description. BLEND if kappa < 0.30 under every role assignment.
B3 Decomposition locus. Whole state built before any question vs the state the system's own procedure reads (question
   state, decoder input, denoiser read). PROCEDURE if the procedure state reaches the parts by meaning (>= 0.70) while the
   whole state does not (< 0.30); STATE if the whole state already does.
B4 One-role edit. Write a new part into one role in both phrasings, from the state, by an operator fixed in advance;
   pass = the written role changes and the other role is kept (PARTS-BACK S2 criterion: min(fig_to_C, gnd_kept) >= 0.8).
B5 New parts and additions. New parts in every role; parts added in sequence without loss of old wholes.
B6 Held-out compositional behavior. Converse answers, swapped-caption / swapped-place judgments, placement in both
   phrasings, PARTS-BACK S1-S5.

## Classes (assigned from B1-B3 only)
(a) Pooling / sum: B2 BLEND.
(b) Positional binding: not BLEND, B1 POSITION, B3 not PROCEDURE-by-meaning.
(c) Read-time routing: B1 POSITION in the whole state, B3 PROCEDURE (the answer is built by meaning at the query).
(d) Explicit role structure: B1 MEANING in the whole state (STATE).
A system that fits none is reported as unclassified with its battery values.

## Registered prediction (the categorical heuristic)
From the class alone, before B4/B6 are scored on the new cells:
(a) fails every test that needs the role (swapped captions / role questions near chance); keeps object identity.
(b) passes canonical wholes, fails converse phrasings and moved scenes (<= chance + 0.15; placement in both phrasings
    < 0.5).
(c) passes converse answers and new pairings (>= 0.85), fails the one-role edit from the state (B4 fail); a harness that
    assigns roles in code repairs the edit.
(d) passes B6 and the one-role edit.
Scoring: only cells not yet scored on 2026-12-02 count (the inventory notes/audit/R13_INVENTORY.md fixes which cells
exist). Supported: >= 80% of predicted new cells correct over >= 15 cells and every class represented by >= 2 systems.
Against: < 60% correct, or any class whose predictions fail on a majority of its new cells (that class is then dropped
or redefined openly, never silently).

## New systems (other inductive biases; ungated or already cached; no gated licence accepted)
- Recurrent / state-space LM: state-spaces/mamba-2.8b-hf (download, Apache-2.0).
- Encoder-decoder with a bidirectional encoder: google/flan-t5-xl (cached).
- Masked-diffusion LM: GSAI-ML/LLaDA-8B-Base (download, ungated) if it fits the A40 budget.
- Diffusion transformers' cross-attention (Lumina-Image 2.0, SANA, PixArt-Sigma; cached): B1 causal patch of the figure
  token vs the first-mentioned token, B4 one-object edit in both phrasings.
- Gap cells for existing systems: see R13_INVENTORY.md.

## Classes come from tests, never from names
The inventory (R13_INVENTORY.md) shows PARTS-BACK pointer and slot-attention variants, which sound like explicit role
structure, fail the one-role edit (E54). Every class below is assigned from B1-B3 values only; an architecture's name or
design intent never assigns a class.

## Sequence (keeps the prediction blind)
Phase A, classification (B1-B3, plus B6 where it is needed to place a system in class c):
- A1 E56 completed for all 7 models (running).
- A2 New LM architectures through the E43/E56 pipeline: Mamba-2.8b, Flan-T5-XL (encoder states; decoder answers),
  LLaDA-8B (masked-diffusion LM; answer by unmasking), 3 noun seeds.
- A3 SANA: quadrant kappa, swapped-place classifier and moved-photograph kappa (as E8grid/E31 for the other denoisers).
Phase A ends with notes/audit/R13_CLASSES.md: one class per system from B1-B3 by the rules above, and the predicted
outcome of every Phase-B cell, committed before any Phase-B number is read.
Phase B, predicted cells:
- B-LM One-role edit from the state before the question, operator fixed in advance (falsifier protocol of E43: patch the
  first-mentioned noun vs the noun chosen by meaning; write a new noun into the figure role in both phrasings, ground
  kept): Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, OLMo-2 13B, Pythia-6.9b, GPT-2 large, Mamba-2.8b, Flan-T5-XL, LLaDA-8B;
  plus converse answers (B6) for the three new architectures.
- B-DM One-object edit in both phrasings for SD 1.5, SDXL, PixArt-Sigma, Lumina-Image 2.0, SANA: replace the figure
  noun's text-token states by a new noun's states at the token chosen by meaning (and, as the positional operator, at
  the first-mentioned token), generate, and score with GroundingDINO whether the figure changes to the new noun in its
  place while the ground is kept; 50 pairs x 2 phrasings x 2 operators, seed fixed.
Scoring rule amendment: a class is scored only when >= 2 systems give it new cells; classes with fewer are reported
descriptively. The >= 15 new-cell and 80% / 60% thresholds stand.

Common rules as PLAN_R10/R12: compute nodes only, register before running, no system or seed dropped after scoring,
spot-check agent numbers, one node type per contrast where numbers are compared.

## Amendment 1 (2026-12-02 18:45, before any Phase-B run; stated openly)
- B1 rule: the meaning-chosen-noun patch needs a parser outside the state (the paper's falsifier reading), so it is
  removed from B1 and scored only in Phase B as the "oracle" edit. B1 MEANING now requires a canonical-fitted role
  readout of the state before the question to transfer >= 0.70. Added B1 POSITION evidence for the E56 models without
  period-probe transfer: CA across phrasings within 0.05 of the constructed copy-by-position value while CA within one
  phrasing is >= 0.85 (the state moves with the order of mention and with nothing else).
- B3 PROCEDURE for language models: converse answer accuracy >= 0.70 (the system's own procedure reaches the role by
  meaning) while B1 is POSITION. For diffusion models: placement of the figure in both phrasings >= 0.70.
- Phase A is committed in two parts: R13_CLASSES.md part 1 (systems whose B1-B3 already exist) now, part 2 (Mamba,
  Flan-T5, LLaDA, SANA) after A2/A3 report and before their Phase-B runs.
- Phase-B metrics, fixed now: LM edit score = min over phrasings of min(share of items whose figure answer becomes C,
  share whose ground answer stays the ground), from the E43 falsifier protocol (slot1, probe, oracle operators).
  PASS >= 0.80, FAIL < 0.60; a value in between counts as a miss for either prediction. Diffusion: identity edit =
  share of pairs where the new noun is detected and the replaced noun is not; role edit = share of pairs where the new
  noun is detected at the figure's place in both phrasings with the ground kept (GroundingDINO, E31 scoring).

## Amendment 2 (2026-12-02 23:55, before any Phase-B run on part-2 systems; stated openly)
Deviation found in part 1: R13_CLASSES.md part 1 placed the language models in class (c) although their ridge kappa
(0.08-0.21 under roles by meaning) is below the registered BLEND cut of 0.30; the table marked kappa "not used: B1
decides", which departs from the written B2 rule. Read literally, the rule would place every language model in class
(a), against role-question accuracy of 0.73-0.99 that existed before registration, because ridge kappa on 16-PC noun
codes is low in these states even for canonical sentences (LLaDA canonical kappa -0.08 with canonical role accuracy
1.00). Fix, applied to every system in both parts: BLEND requires the state to move the same way whichever role a part
fills, i.e. role specificity RS < 0.50 (sum: RS = 0; concatenation: RS = 1), or, where RS is not measured, kappa < 0.30
under every role assignment including roles by position. Part-1 classes do not change under the fix (LM RS 0.96-0.99;
pooled image embeddings kappa < 0 under fixed and moved places; composable diffusion an exact sum).

## E63 (registered 2026-12-03 04:00, exploratory; not part of the class test)
Driver: the Opus AC review of 3b9a861 (item 7): the identity-edit misses in E62dm are explained in the paper by "a noun's
identity spreads into later text states", untested; SDXL kept its original pooled embedding; PixArt's T5 is
bidirectional. Test, same 50 pairs, seeds, detector and metrics as E62dm, five denoisers: (i) MEANING edit as E62dm;
(ii) MEANING+LATER: patch the figure noun's tokens and every later token with the donor prompt's states (donor identical
except C in A's slot); (iii) for SDXL also the pooled embedding; (iv) ALL-TOKENS: the whole donor prompt's states
(ceiling: equals generating the donor prompt). Reading fixed now: if (ii) lifts the identity edit to >= 0.70 in a model
while (i) stays < 0.45, the account holds there; if (ii) stays within 0.10 of (i), it fails there. Reported as
exploratory in the appendix either way.
