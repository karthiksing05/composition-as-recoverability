# Round 10: a predictive thesis tested on modern architectures and well-formed toy data
Registered 2026-12-01, before any round-10 run and before any E46 result was read.

Driver: author /goal ("a strong thesis backed robustly by modern architectures and tests and well-formed toy
datasets") and the 2026-12-01 Opus area-chair review (notes in session; items numbered as there).

## Thesis under test (author framing: no system composes "well" or "poorly")
Among systems with matched scores on benchmarks built from training parts, recoverability kappa of the state built
before any question predicts how far procedures added later reach unseen parts and roles.
The subset hypothesis stays as stated in the paper; this predictive claim is the headline test.

Common rules: compute nodes only; 3 seeds unless stated; same kappa protocol, references and part codes as the
experiment each one extends; results in experiments/results/<id>/; predictions fixed here and reported whichever
way they fall; no system or seed dropped after scoring; no gated licenses accepted (stop and report instead).

## E46 amendment (review item 7)
Add kappa levers that are not rank or ceiling bounds, at fixed state width m = 64: (i) an orthogonal rotation
followed by tanh with gain g in {0.5, 1, 2, 4} after the encoder, trained end to end; (ii) an anti-recovery penalty
lambda * R^2(linear probe of the state on the training glyphs) with lambda in {0.1, 1}. Add a nonlinear test-time
procedure T5: a 2-layer MLP head (hidden 64) trained by gradient descent for 200 steps on k in {4, 16} wholes on a
new task (are the two glyphs the same? / which role holds glyph g?), frozen encoder, scored on new glyphs.
Report partial Spearman rho of kappa against each effect controlling for m. Against the thesis: partial rho < 0.5
for T5.

## E48: matched-recipe VLMs differing only in vision backbone (review item 2)
Prismatic VLMs (TRI-ML/prismatic-vlms): one LLM, data and recipe; vision backbones CLIP ViT-L, SigLIP-SO400M,
DINOv2-L, DINOv2+SigLIP, ImageNet ViT-L (as many of these as are released without a gated license; >= 4 required,
else report and stop). Measure: kappa of each backbone's patch states on the E34 fixed and moved canvases and the
E45 occlusion canvas (new Tiny-ImageNet photographs, E34/E45 code); VLM role accuracy on the same canvases by forced
choice between the two class names ("Which object is on the left?" / "in front?"), both orders of the options;
benchmark covariate: k-NN (k = 20) accuracy of the backbone's pooled embedding on Tiny-ImageNet validation.
Prediction: Spearman rho(moved-canvas kappa, VLM moved-canvas role accuracy) >= 0.7 and partial rho controlling for
the benchmark >= 0.5. Against: rho < 0.3 or partial rho near 0 (|partial| < 0.2).

## E49: learned interchange interventions on pre-question states (review item 3)
Distributed alignment search on phi-4, Qwen3-8B, OLMo-2 7B, GPT-2 large, Pythia-1.4b, E43 sentences and nouns.
Causal variable: which mentioned noun is the figure (first or second), carried at all sentence tokens before the
question. A rotation subspace of dimension d in {1, 4, 16} is fitted on fitting nouns with sources of the other
phrasing, at each of 4 pre-question layers (the E43 layer and 1/4, 1/2, 3/4 depth). Interchange accuracy on new
nouns: after swapping the subspace from a source of the other phrasing, both role answers switch to the other
noun of the base sentence (figure and ground questions from the same cache), each direction separately.
Random-subspace control of the same d.
Reading fixed now: interchange >= 0.8 in both directions at some pre-question layer while E43 kappa < 0.3 means the
pre-question state carries a causal, linearly addressable role variable whose parts a linear probe does not return;
the paper then drops "the decomposition sits in the procedure" for that model and says the state splits roles from
parts. Interchange < 0.6 at every pre-question layer: the claim stands for that model. Between: reported as partial.

## E50: attribute binding at random positions in rendered scenes (review item 5)
Well-formed toy images: two objects (shapes from a 24-shape set rendered as filled silhouettes, multi-dSprites style)
at independent random positions and sizes, no overlap, one red and one blue; role = colour. Parts held out of the
probe: 8 shapes. Encoders: SigLIP2-SO400M, DINOv2-L, CLIP-H/14, the vision towers of Qwen2.5-VL-7B and
LLaVA-OneVision-7B, random-weight CLIP-B/32. Readout: E34 box features in random slot order (E42/E45), linear probe,
kappa against the E45 references, plus an empirical shuffled-role floor. Behavior: Qwen2.5-VL-7B and
LLaVA-OneVision-7B answer "What shape is the red object?" by forced choice among the two shapes present.
Position-only control must sit at chance. Prediction (behavior beyond the probe in vision): linear kappa < 0.3 in
every trained encoder while VLM accuracy >= 0.9. Against the weak-form reading: kappa >= 0.7 with VLM accuracy
near 0.5 (a strict inclusion by meaning in vision). Both outcomes are reported.

## E51: a learned scaffold on SCAN and COGS (review item 6)
SCAN add-jump (primary) and COGS lexical generalization (secondary). Three ~10M-parameter encoder-decoder types,
5 seeds each, trained to matched in-distribution accuracy >= 0.95: baseline transformer; transformer with
tensor-product role binding in the encoder; baseline + auxiliary recovery loss (a linear map from the encoder state
returns each primitive's embedding per role). Kappa: fixed linear probe of the pooled encoder state returning each
role's primitive, for primitives new to the probe, E2 references. Test-time reach: the network frozen except one
new token embedding fitted from k in {1, 4} examples of the new primitive alone; accuracy on its compositions.
Prediction: Spearman rho(kappa, reach) >= 0.7 over models x seeds and the highest-kappa type gains >= 0.3 over the
baseline at matched in-distribution accuracy. Against: no gain or a reversed gain.

## E52: joint-attention generation (review item 12)
FLUX.1-schnell (only if released without a gated license) on the E31 generation protocol (150 pairs x 2 phrasings
per relation, E31 scoring) and the E35 state protocol at fixed and moved places. Prediction (the Lumina reading):
figure placed in both phrasings >= 0.65, against <= 0.56 for SD 1.5. Against: <= 0.56.

## E53: calibration and statistics (review items 4, 9, 11; no new model runs beyond CPU/small GPU)
(a) Constructed states through the E43 probe protocol: explicit copy [e(x1); e(rel); e(x2)], canonical
    [e(fig); e(gnd)], role-by-meaning tensor binding, and the sum. Expected: copy role accuracy near 0.5 and kappa
    near 0; canonical kappa 1.
(b) Empirical floors: kappa recomputed against a shuffled-role reference for E34, E43, E45 (same features, labels
    permuted within whole), reported beside the sum reference.
(c) Cluster bootstrap over models (and seeds) for the transfer-accuracy correlation; permutation tests for every
    rho in E46-E48 and E47; kappa-against-layer curves for E34, E43, E45 with one registered layer rule per family
    (the E43 rule: validation nouns, layer maximizing role accuracy).

## Thesis decision rule (registered 2026-12-01 after E46 reported, before E48, E49, E50, E51 reported)
E46 failed its registered prediction: among glyph networks that pass the benchmark, kappa (0.59-0.84) did not rank
T1-T3 or T5, and low kappa never co-occurred with a passing benchmark. The paper reports this as a negative result.
The thesis wording follows the two remaining tests of the predictive claim, E48 (one VLM recipe, different vision
backbones) and E51 (SCAN models at matched in-distribution accuracy):
- Both meet their registered predictions: kappa predicts test-time reach across systems that share a recipe and
  differ in how their states keep parts; within a regime where states already keep their parts (E46) it does not
  rank reach. Headline = E48 + E51, with E46 as the stated boundary.
- Exactly one meets it: the thesis is stated as mixed, the passing setting as an instance and the failing one as a
  counterexample, both in the main text.
- Neither meets it: the paper drops "kappa predicts test-time reach" as a claim. Kappa is presented as a diagnostic
  that separates states that keep parts from states that blend them or bind roles to position, which benchmarks on
  training parts cannot see; the predictive reading is limited to within-family levers (E47) and named as untested
  beyond them.
E49 and E50 set the language-model and vision readings (weak form vs. role variables in the state) independently of
this rule.

## E49 amendment (registered 2026-12-01 after E49 smoke runs, before any production result)
Reason, stated openly: the smoke runs (Qwen3-8B interchange 1.00 at d = 4) swap a subspace over all sentence tokens,
which include the relation word. With base and source sharing nouns and order of mention, the relation word alone
fixes which noun is the figure, so an all-token swap can succeed by carrying the relation word's identity, with no
role written onto the nouns. Added position sets, each fitted and scored separately with the same d, layers and
controls: (P1) all sentence tokens (as registered); (P2) the two noun spans and the period, relation-word tokens and
the words between them excluded; (P3) the period token alone; (P4) the two noun spans alone.
Reading: the registered thresholds (>= 0.8 both directions / < 0.6 everywhere) apply to P2. A pass on P1 alone is
reported as "the relation word's code is causal", not as a role variable in the state. P3 and P4 locate the
variable. Full-replacement ceilings are reported per position set.

## E50 amendment (registered 2026-12-02 after the Opus review, before any run)
Reason: with slots in random order and colour as role, a linear probe must multiply shape by colour, so linear kappa
< 0.3 is expected even of an encoder that keeps each object whole. Controls on the cached E50 box features, same
splits, references and floors: (a) MLP probe (hidden 256, the E45 MLP-probe recipe) per encoder; (b) constructed
box states through the E50 readout: per-object [e(shape); colour one-hot] (additive tag) and e(shape) (x) colour
(tensor tag). Expected: (b) additive near the floor, tensor near 1. Reading: MLP kappa >= 0.7 in trained encoders
means the vision tower keeps the binding nonlinearly and the paper drops "binding in the language model" for vision;
MLP kappa < 0.3 keeps the weak-form reading; between = partial. Also report each VLM's option-position bias.
