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
