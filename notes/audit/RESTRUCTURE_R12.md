# Paper restructure for the 2026-12-02 goal (draft outline, before E55-E57 results)

Author goal: (1) compositional systems are only partially compositional, and decomposition matters (weak vs strong);
(2) show what benchmarks today check; (3) the importance of true compositional benchmarks; (4) a way to identify
whether models will do well on a task (heuristic: compositions that do not depend on context; recoverability isolates
it); (5) 7B LLMs and modern T2I diffusion models; (6) conclusion briefly justifies the nature of benchmarks.

Fixed text (word for word): "Composition is the study of parts and their combination through some operation."; the
paragraph "The two notions form a weak and a strong version of composition..."; the subset-hypothesis sentence.
Title fixed. Body <= 8 pages; page 9 starts with the Impact Statement.

## Target order (main text)
1. Introduction: partial compositionality; weak = recombines known parts, strong = compositions that hold in every
   context and come apart again; benchmarks on training parts see only the weak form; contributions.
2. Weak and Strong Compositionality: definitions; context-agnostic composition (each role carries the same code for a
   part whatever fills the other roles and however the whole is phrased); recoverability as the decomposition that
   isolates it; lookup lemma.
3. What Compositional Benchmarks Test (moved up from section 7 + spectrum appendix table): SCAN/COGS/CFQ/SLOG,
   Winoground/ARO, T2I-CompBench/GenEval, mechanistic tests; each scored on training parts = weak form. Compact table.
4. Measuring Composition: kappa (decomposition) + CA (context-agnostic composition, probe-free swap displacements).
5. Results across systems (condensed): glyph/recursive (toy, strong over decomposing state); image encoders and modern
   diffusion (FLUX, Lumina, PixArt; positional binding); 7B LLMs (roles built in the answering procedure, weak form).
6. PARTS-BACK: a benchmark for the strong form (E54; one-role edit separates; frontier fail).
7. Predicting task success: CA (E55-E57) vs kappa; within-family boundary (E46/E48/E51).
8. Conclusion: what recoverability/CA measure; why benchmarks must hold parts out of every fitted procedure, move
   roles by paraphrase/scene, and test capabilities that need parts back (brief justification).

## Cuts to fit
Harness paragraph -> appendix; recursive composers -> one sentence; denoiser classifier paragraph -> appendix;
shared-language section shrinks into section 3's table; case-study pointers only.
