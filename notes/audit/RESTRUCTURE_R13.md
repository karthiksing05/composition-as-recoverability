# Paper restructure for the anthology pivot (2026-12-02; supersedes RESTRUCTURE_R12.md)

Fixed: title; "Composition is the study of parts and their combination through some operation."; the paragraph "The two
notions form a weak and a strong version of composition..."; the subset-hypothesis sentence. Body <= 8 pages; page 9
starts with the Impact Statement. Prose rules: docs/PAPER_STYLE.md equivalents in memory (active voice, no "rather
than", no "X, not Y", no clefts, no summary closers, "because" not causal "since").

## Main text
1. Introduction. Compositional systems are partly compositional; weak (recombines known parts) vs strong (composes the
   same way in every context and comes apart again); benchmarks see the weak form; we inspect architectures by their
   inductive biases with one causal battery, and the mechanism class predicts which compositional tests a system fails.
   Contributions: (i) definitions + recoverability as the decomposition test of context-free composition; (ii) what
   benchmarks test; (iii) a mechanistic battery and an anthology of four inductive biases over toy, image, diffusion
   (incl. current DiTs) and 7B-scale LMs (incl. SSM, encoder-decoder, masked-diffusion LM); (iv) a registered
   class-to-failure prediction; (v) PARTS-BACK.
2. Weak and Strong Compositionality (kept, trimmed).
3. What Compositional Benchmarks Test (kept).
4. A Mechanistic Battery: B1 binding locus, B2 combination operation, B3 decomposition locus, B4 one-role edit, B5 new
   parts and additions; how each is read causally; class rules (from B1-B3 only). Fold the old "Measuring
   Decomposition" section in here (kappa = B2/B3 instrument; CA = B2 description).
5. An Anthology of Inductive Biases. Centerpiece table: system x B1-B6 with class. One subsection per class:
   (a) Pooling and sum: CLIP/SigLIP pooled embeddings, mean-pooled text encoders, composable diffusion.
   (b) Positional binding: Pythia/GPT-2 (order of mention), CNN/ViT quadrant states, U-Net denoisers (place).
   (c) Read-time routing: phi-4, Qwen3-8B, OLMo-2, Llama-3.1-8B (roles built at the question), DiT cross/joint attention.
   (d) Explicit role structure: role-filler, HRR/TPR, constructed references, code harnesses; and the negative finding
       that slots and pointers do not yield it (PARTS-BACK).
   New architectures (Mamba, Flan-T5, LLaDA, SANA) placed by the battery.
6. Predicting Failures From the Mechanism: the registered test (R13_CLASSES.md -> Phase B cells), hit rate per class.
   Short paragraph: scalar scores (kappa, CA) separate classes and do not rank within one (E46/E48/E51/E55-E57).
7. PARTS-BACK (condensed): the benchmark on which classes separate.
8. Conclusion: which inductive biases give the strong form; benchmark design (hold parts out of every fitted procedure,
   move roles by paraphrase or scene, test capabilities that need parts back).

## Appendix moves
Glyph/recursive details, image-encoder position/occlusion, denoiser classifier, LM question-state details, harnesses,
matched-benchmark (E46/E48/E51), CA (E55-E57), per-system profiles (one block per system: battery values + sources).
