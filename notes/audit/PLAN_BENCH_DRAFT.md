# DRAFT (not registered, not committed): a toy benchmark for composition interleaved with abstraction
2026-12-03. Author idea: composition is a template for efficient generalization; interleaved with abstraction it helps
OOD and continual learning under harsh conditions. Entities are abstracted, frequent patterns composed, the new
composite abstracted and composed again with the entities it frequently occurs with. Toy data so that abstraction is
easy and composition is the bottleneck. Goal: show which architectures fail these conditions, with references that pass.

## Prior work (Sonnet check 2026-12-03; verify each before citing)
- Closest generative / interleaving precedent: HVM, Wu, Thalmann, Dayan, Akata, Schulz, arXiv 2410.21332 (venue unverified),
  and its base HCM, Wu, Elteto, Dasgupta, Schulz, NeurIPS 2022. Models of chunking + abstract variables; not benchmarks,
  not continual, no architecture sweep.
- Closest continual counterpart: CFST / CGQA / COBJ, Liao et al., NeurIPS 2023 D&B. Flat real-image concepts, few-shot
  after a continual phase, CL methods only; no nesting, no chunk reuse, no one-example-per-part.
- Also: CompIL (arXiv 2511.09082; pseudo-replay), Zhou et al. NeurIPS 2026 workshop (robot curricula), C2Gen (NLI),
  SynDaCaTE (part-whole, not continual), Uselis et al. 2026 (linear orthogonal factors), Camposampiero et al. 2025
  (many backbones, not continual), PARSER, TRACX.
- Gap: hierarchical generator where a learned chunk becomes an entity + continual harsh constraints + reuse of a freshly
  learned chunk as a part + depth beyond training + one stream across many architectures + lookup calibration.

## Generator
- Level 0: K glyph entities (8x8, as the paper's glyph networks), each drawn with small nuisance jitter (stroke width,
  1-px shift). Abstraction at level 0 = recognizing the glyph type: deliberately easy.
- Relations: 3 asymmetric spatial relations (above, left-of, inside), each with two layouts that express the same meaning
  (canonical and converse arrangement cue, e.g. an arrow or marker that flips), so position never equals meaning.
- Level 1 chunks: a fixed set of frequent (relation, glyph, glyph) triples drawn with high frequency in the stream;
  everything else at low, Zipf-tailed frequency, so chunks are discoverable from statistics alone.
- Level >= 2: a chunk occupies one role of a higher relation as a unit (rendered at reduced scale in that slot), and
  frequent level-2 patterns become level-2 chunks.
- Task heads (architecture-agnostic): (a) role query: scene + role -> part (render or class); (b) completion: scene with
  one role masked -> the part; (c) one-role edit: scene + role + new part -> edited scene. Same targets for every system.

## Stream and harsh splits (one score each)
S0 new combinations of training parts (control: the lookup passes it).
S1 one-shot new glyph: seen once in one role; tested in every role, inside known chunks, both layouts.
S2 one-shot new chunk (interleaving test): a new frequent pattern seen 1-3 times; tested as a single part inside a
   relation it never appeared in.
S3 no replay: phases arrive in sequence; S0-S2 items of earlier phases scored after the last phase (forgetting).
S4 moved roles: test layouts that express the same meaning by the other cue.
S5 depth: nesting one level beyond the deepest seen.
S6 one-role edit (the paper's separating capability), on new parts.
Budget: fixed parameters and memory per system; the lookup over all seen wholes is given unlimited memory as a ceiling
for the weak form.

## Calibration (what makes it weed out the weak form)
- Lookup over every seen whole and chunk: must pass S0 and fail S1-S6 by construction (Lemma lookup). Any split a lookup
  passes is reported as weak-form.
- Strong reference: constructed shared role codes + a chunk library that adds a code per discovered chunk; must pass all
  splits. Second reference: a composer without abstraction (shared role codes, no chunk library) - predicted to fail S2
  and S5; an abstractor with weak composition (chunk library, positional binding) - predicted to fail S1, S4, S6.
- Score per split normalized between lookup (0) and strong reference (1), like kappa.

## Systems (matched tuning budget, as PARTS-BACK)
MLP, CNN, Llama-style transformer, Mamba-2, ViT, slot attention, tensor-product role-filler network; each plain, with
EWC, and with replay (replay breaks S3's rule; reported as an out-of-rules upper bound); an in-context transformer that
sees the stream; LLMs on a text rendering of the same stream (symbols for glyphs); optional: HCM/HVM-style chunkers and
TRELLIS-style interleaved learners as named mechanisms.

## Predictions to register when approved
Weak-form systems pass S0 and fail S1-S6 jointly; replay rescues S3 only; the two partial references fail exactly their
predicted splits; only the strong reference with a chunk library passes S2.

## Open decisions for the author
1. Scope: separate benchmark paper (recommended) or PARTS-BACK v2 inside "Weak and Strong Compositionality".
2. Modality: rendered glyphs only, or glyphs + a text rendering for LLMs from the start.
3. Whether interleaved learners from the author's other projects (TRELLIS) enter as systems or stay out.
