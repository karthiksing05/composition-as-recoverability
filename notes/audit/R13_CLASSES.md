# R13 classes and predictions, part 1 (systems whose B1-B3 exist on 2026-12-02)
Committed before any Phase-B run. Rules: PLAN_R13.md + Amendment 1. Values quoted from R13_INVENTORY.md and
experiments/results/e56/summary.txt (9b0a5d8). Part 2 (Mamba-2.8b, Flan-T5-XL, LLaDA-8B, SANA) follows after A2/A3.

## Classes
| System | B1 (state before the question / fixed scene) | B2 | B3 (own procedure) | Class |
|---|---|---|---|---|
| phi-4 | period transfer 0.12-0.23; E56 CA 0.475 vs copy-by-position 0.49, within-phrasing 0.954/0.960 -> POSITION | kappa 0.197 (not used: B1 decides) | converse acc 0.994 -> PROCEDURE | (c) |
| Qwen3-8B | period 0.12-0.23; CA 0.463, within 0.914/0.919 -> POSITION | kappa 0.084 | 0.992 -> PROCEDURE | (c) |
| Llama-3.1-8B | CA 0.464, within 0.907/0.918 -> POSITION | kappa 0.172 | 0.863 -> PROCEDURE | (c) |
| Mistral-7B | CA 0.453, within 0.882/0.896 -> POSITION | kappa 0.122 | 0.836 -> PROCEDURE | (c) |
| Qwen2.5-7B | CA 0.475, within 0.940/0.947 -> POSITION | kappa 0.104 | 0.835 -> PROCEDURE | (c) |
| OLMo-2 7B | CA 0.458, within 0.908/0.916 -> POSITION | kappa 0.130 | 0.730 -> PROCEDURE | (c) |
| OLMo-2 13B | period transfer in the 0.12-0.23 range of meaning-answerers -> POSITION | kappa 0.40-0.49 | answers 0.92 -> PROCEDURE | (c) |
| Pythia-6.9b | CA 0.480, within 0.967/0.970 -> POSITION | kappa 0.211 | 0.504 -> no | (b) |
| Pythia (other sizes), GPT-2 | transfer 0.07-0.10 -> POSITION | kappa 0.27-0.58 | answers 0.41-0.56 -> no | (b) |
| CLIP B/32, H/14, SigLIP, DINOv2 (quadrant states) | fixed 0.81-0.94, moved 0.24-0.45, occluded about -0.1 -> POSITION | not blend | matching at chance on swapped places -> no | (b) |
| Same encoders, pooled embedding (what matching reads) | n/a | kappa -0.67 to -0.15 -> BLEND | | (a) |
| SD 1.5, SDXL | moved kappa about -0.06; first-mentioned noun takes the first place -> POSITION | | placement both phrasings 0.352 / 0.385 -> no | (b) |
| PixArt-Sigma | moved -0.07 -> POSITION | | 0.410 -> no | (b) |
| Lumina-Image 2.0 | moved 0.21 -> POSITION | | 0.533 -> no | (b) |
| Composable diffusion | n/a | exact sum -> BLEND | | (a) |
| Mean-pooled text encoders with kappa < 0.30 (BERT etc.) | token-average transfer 0.00-0.05 | kappa 0.06-0.26 -> BLEND | | (a) |
| Parse + lexicon harness, GLIGEN planner | roles assigned in code by meaning -> MEANING | | | (d) |
| Glyph networks, recursive composers | no converse relation (B1 undefined) | | | descriptive only |
| PARTS-BACK systems | all cells already scored (E54) | | | descriptive only |

## Phase-B predictions (new cells; scored only after this file is committed)
Language models, E43 falsifier protocol, edit score as in Amendment 1 (PASS >= 0.80, FAIL < 0.60):
| System | Class | slot1 (fixed positional operator) | probe (fixed state operator) | oracle (meaning-chosen noun, parser outside the state) |
|---|---|---|---|---|
| Llama-3.1-8B | (c) | FAIL | FAIL | PASS |
| Mistral-7B | (c) | FAIL | FAIL | PASS |
| Qwen2.5-7B | (c) | FAIL | FAIL | PASS |
| OLMo-2 13B | (c) | FAIL | FAIL | PASS |
| Pythia-6.9b | (b) | FAIL | FAIL | FAIL |
| GPT-2 large | (b) | FAIL | FAIL | FAIL |
Reasoning from the class: (b) and (c) both bind by position in the state, so no operator fixed in advance writes one
role in both phrasings; (c) builds the role by meaning in its procedure, so a part written into the noun chosen by
meaning reaches the answer in both phrasings; (b) answers by order of mention, so the same write reaches the figure
answer in one phrasing only.

Diffusion models, one-object edit (50 pairs x 2 phrasings, seed fixed; GroundingDINO):
| System | Class | identity edit | role edit (figure in its place, both phrasings, ground kept) |
|---|---|---|---|
| SD 1.5 | (b) | PASS (>= 0.70) | FAIL (< 0.50) |
| SDXL | (b) | PASS | FAIL |
| PixArt-Sigma | (b) | PASS | FAIL |
| Lumina-Image 2.0 | (b) | PASS | FAIL |
Reasoning: (b) keeps object identity and binds the place to position, so swapping a noun's states swaps the object and
leaves its place to the order of mention.

Cells so far: 18 (LM) + 8 (diffusion) = 26 >= 15. Scored classes: (b) (8 systems) and (c) (4 systems). Classes (a)
and (d) have no new cells yet and are reported descriptively unless part 2 adds >= 2 systems to them.

# Part 2 (committed 2026-12-02 after A2/A3 reported for these systems, before any of their Phase-B runs)
Rules: PLAN_R13 + Amendments 1-2. Values: experiments/results/e60/summary.txt (LLaDA, Flan-T5) and
experiments/results/e61/summary.txt (SANA). Mamba-2.8b follows when its three seeds report.

| System | B1 | B2 | B3 | Class |
|---|---|---|---|---|
| LLaDA-8B-Base | whole 0.001, period 0.128, question 0.103; CA 0.481 vs copy-by-position 0.493, within-phrasing 0.953/0.958 -> POSITION | RS 0.968 -> not BLEND | converse acc 0.865 -> PROCEDURE | (c) |
| Flan-T5-XL | whole 0.004, period 0.343 (between cuts), question 0.499; CA 0.447 vs copy 0.495 (difference 0.048 < 0.05), within 0.862/0.888 -> POSITION (borderline) | RS 0.938 -> not BLEND | converse acc 0.882 -> PROCEDURE | (c), borderline on B1 |
| SANA | moved-photograph kappa 0.127 -> POSITION | quadrant kappa 0.773 -> not BLEND | placement both phrasings 0.438 -> no | (b) |

Phase-B predictions (same operators, metrics and thresholds as part 1; the class-to-prediction map is unchanged):
| System | Class | slot1 | probe | oracle |
|---|---|---|---|---|
| LLaDA-8B-Base | (c) | FAIL | FAIL | PASS |
| Flan-T5-XL | (c) | FAIL | FAIL | PASS |
| System | Class | identity edit | role edit |
| SANA | (b) | PASS (>= 0.70) | FAIL (< 0.50) |
Note: the identity-edit prediction for class (b) missed on all four part-1 denoisers (E62dm, 34bf9ee); it is kept
unchanged here because the class-to-prediction map is registered, and SANA's cell is scored like the others.
New cells in part 2: 6 (LM) + 2 (diffusion) = 8; total with part 1: 34.

# Part 3 (committed 2026-12-03 07:30, before any Mamba Phase-B run)
Mamba-2.8b (state-spaces/mamba-2.8b-hf), E60 seeds 1-2 (seed 0 queued after a bad-node failure; it will be added to the
table, and the class is re-checked when it reports; the margins below are wide).
| System | B1 | B2 | B3 | Class |
|---|---|---|---|---|
| Mamba-2.8b | period 0.150, question 0.128; CA 0.475 vs copy-by-position 0.492, within-phrasing 0.967/0.971 -> POSITION | RS 1.000 -> not BLEND | converse acc 0.526 (names the second-mentioned noun: canonical figure 0.195, converse figure 0.815) -> no | (b) |
Phase-B predictions (falsifier operators, Amendment 1 metric): slot1 FAIL, probe FAIL, oracle FAIL.
Seed 0 reported (2026-12-03 11:00): over seeds 0-2, period transfer 0.151, CA 0.473, within-phrasing 0.964/0.969, RS 1.000, converse acc 0.528 -> class (b) unchanged.
