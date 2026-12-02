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
