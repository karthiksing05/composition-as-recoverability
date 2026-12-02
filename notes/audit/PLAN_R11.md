# Round 11: PARTS-BACK, a benchmark for the strong form that frontier architectures can fail fairly
Registered 2026-12-02, before any round-11 code or run. Design only; nothing here has been executed.

Driver: author goal (2026-12-02): "create a benchmark based on our tests that also tests strong composition, in
such a way that frontier model architectures aptly trained on it fail." The paper's conclusion lists the components
(parts held out of every fitted procedure, output plus fixed-probe kappa of the pre-question state, roles moved by
paraphrase or scene, capabilities of tab:capabilities). This round builds them into one dataset family, adds a
reference that must pass every item, and fixes predictions before training.

Common rules: compute nodes only (sbatch/srun, explicit -p/-A, sky1 excluded); one A40 per run, <= 12 h; 3 seeds;
results in experiments/results/e54*/; predictions fixed here and reported whichever way they fall; no system, seed
or item dropped after scoring, except through the reference gate below, which runs before any frontier scoring.

## Lessons carried in from E46, E51, E53
- E51 (SCAN add-jump): every model, kappa 0.95 included, reached the new primitive at <= 0.007. SCAN primitives
  carry no content, so a new primitive is inferable only through one embedding fitted from "jump" alone, and no
  reference system was run. The floor is a property of the item. PARTS-BACK gives every part perceptual or featural
  content, gives all systems the same part encoder, never fits a new token embedding, and gates every item on a
  reference that passes it.
- E46: among glyph networks that keep their parts (kappa 0.59-0.84), kappa did not rank test-time effects, and the
  written-code edit T3 failed in every network (R^2 < 0), the role-filler one included. The reference here must
  pass the edit by construction (R1) and by learning (R2) before any frontier edit counts.
- E53(a): an explicit positional copy [x1; rel; x2] scores kappa by meaning near 0 under a linear probe. A frontier
  state that keeps token copies therefore fails S5 by design; S5 never stands alone as a failure claim, and S2/S3
  test the same property through behavior and edits.

## Dataset family (procedurally generated; generator seeds fixed in code)
Parts. Two part types, each with content that makes a held-out part inferable:
- Glyphs: latent z in R^8 rendered as an 8x8 image by the fixed random generator G of E2 (declared part vector z).
- Attribute bundles: 4 attributes x 8 values (colour, shape, texture, size words), 4096 parts, rendered as a 4-word
  span (declared part vector = whitened one-hot concatenation, 32 dims). A held-out bundle is a new combination of
  values that each appear in training parts, so every input and output token is trained.
Part splits (fixed before any fitting): P_train (V in {8, 32} composition parts); P_single (4000 glyphs used only as
singles to pretrain the shared part encoder; attribute words need none); P_probe (64, used only to fit probes and
edit operators); P_val (16, hyperparameter and layer selection); P_add (32, released in stages for S4); P_test (64,
held out of EVERY fitted procedure: encoder pretraining, system training, selection, probes, edits, adaptation).
Pairings: 20% of P_train x P_train pairs withheld for the weak track.

Three formats, each with roles fixed by meaning while surface position varies:
- L (sequential text): "[A] is left of [B]" / converse "[B] is right of [A]", relations left/right, above/below,
  on/under, before/after, hits/is-hit-by; 3 templates per phrasing in training, 1 per phrasing held out (word-order
  variants such as "left of [B] sits [A]"). Parts are attribute bundles (primary) or glyph patches (secondary).
- S (spatial scenes): 48x48 canvases, two glyphs plus one distractor at random positions and scales. Roles: figure =
  left glyph at moved positions (relative place), and figure = occluding glyph at 20-40% overlap (E45 protocol;
  a position-only MLP control must sit at chance, checked in stage 0).
- T (temporal streams): 12 frames of 8x8; two glyph events at random times among noise frames; figure = earlier event,
  queried in both phrasings ("which came before ..." / "which came after ...").
Questions: figure and ground, both asked of the same pre-question state. Answers: L emits the 4 attribute words
(exact match); S/T point among 4 candidate glyph images given after the question (chance 0.25) and render the glyph
(R^2, secondary). No answer requires an embedding the system never trained.

## Tracks (all scored on P_test parts unless stated)
W  weak form: held-out pairings of P_train parts, seen templates and scene ranges. Expected pass for all.
S1 new-part reader with few examples: each P_test part p enters only through its content. k in {0, 1, 4} wholes
   containing p in the figure role adapt the system (frontier: full or LoRA fine-tune, fixed step budget and lr
   chosen on P_val parts; pretrained: k in-context demonstrations); test p in BOTH roles, new partners, both phrasings.
S2 one-role edit fixed in advance: one interchange operator per role, fitted on P_probe wholes (distributed alignment
   search, rank r in {8, 16, 32}, at the registered layer, all pre-question positions), replaces the figure by donor C
   in P_test wholes; both questions answered from the edited state. Pass: figure -> C >= 0.8 and ground kept >= 0.8 in
   BOTH phrasings; random-subspace control of the same rank <= 0.1. Positional patch (first-mentioned span) reported.
S3 role readout invariant to phrasing: linear figure probe fitted on canonical templates of P_probe wholes, scored on
   converse and held-out templates of P_test wholes (role transfer, word order = 0); plus answers on held-out templates.
S4 adding parts without forgetting: 4 stages x 8 P_add parts, each stage updated by the system's native procedure
   (500 fine-tune steps on wholes with the new parts; plain and 10% replay). Score after stage 4: old held-out
   pairings (drop from before stage 1) and added-part accuracy.
S5 fixed-probe kappa of the pre-question state: ridge probe fitted on P_train+P_probe wholes in both phrasings,
   scored on P_test wholes; kappa by meaning against concat/sum references (E2/E53) beside the shuffled-role floor
   (E53b), kappa by position, an MLP-probe gap (E44 selectivity) and the random-weight architecture.
State before the question: decoder-only and Mamba = token states of the statement (E43 features: part spans,
relation token, final token) at the layer chosen on P_val; encoder-decoder = encoder output; ViT = box features in
random slot order (E42/E45) and CLS; R1/R2 = h.

## Reference systems (fairness: every strong item has a system that passes it)
R0 oracle ceiling: ground-truth role-ordered part vectors into each track's scorer (1.0), and the perception ceiling
   = shared part encoder R^2 on P_test singles (gate >= 0.9).
R1 constructed shared role codes: frozen part encoder e (glyph encoder pretrained on P_single; attribute one-hot);
   role assigner trained on P_train wholes with part content masked (L: template tokens; S: box coordinates and
   overlap mask; T: frame indices); h = sum_i R_i e(x_i) with fixed random orthogonal R_i (d = 128); answer =
   nearest candidate (or part decoder) to R_i^T h. Its fitted pieces never see part content, so V cannot limit it.
R2 learned shared role codes: same frozen e; a 4-layer transformer produces soft role weights over part spans and
   h = sum_roles R_role sum_spans a(role, span) e(span), R_role learned; trained end to end on the frontier data at
   the same budget. R2 shows a trainable architecture passes, so failure lies in the inductive bias.
Why each track is solvable: W, S1 at k = 0, S3 and S5 follow because R1's state equals R_fig e(fig) + R_gnd e(gnd)
whatever the phrasing or place, so one linear map returns each role's part for any part e encodes (perception
ceiling). S2: replacing R_fig e(A) by R_fig e(C) is a rank-d interchange that DAS can fit on P_probe parts. S4: new
parts need no update in R1, and R2's role weights read no part content. Reference gate: an item on which R2 scores
below 0.8 at stage 1 is redesigned and re-registered here before any frontier run; dropped items are listed.

## Frontier architectures, aptly trained (10-25M parameters, d = 256-384)
F1 decoder-only, Llama-style (RoPE, SwiGLU, RMSNorm); F2 encoder-decoder (T5-style relative position); F3 Mamba-2
(L and T only); F4 ViT (S; T as frame tokens); F5 DiT generating S canvases from L sentences (optional, stage 5).
Glyph inputs enter all of them through the same frozen part encoder e (frozen and fine-tuned variants), so no
frontier system starts from untrained part codes. Tuning: 6 configs per architecture; selection on P_val accuracy in
both phrasings (new parts, which favours frontier systems); matched in-distribution accuracy >= 0.95 required.
Stronger baselines (same budget): +A part-swap and paraphrase augmentation, glyph jitter; +R auxiliary linear
recovery loss (E51 "aux"); +S slot attention (F4) and copy/pointer heads (F1, F2).
Pretrained track (frozen): Qwen3-8B on L (attribute bundles; P_test bundles new to the probe only) with E43 features,
S2-S5 by E43/E49 code, 4 demos; Qwen2.5-VL-7B on S canvases upscaled to 336 px, forced choice among labelled
candidate glyphs, both option orders.

## Registered predictions (frontier = F1-F4 plain and +A/+R/+S; thresholds on seed means)
P0 gate: R0 = 1.0; perception ceiling >= 0.9; R1 and R2 >= 0.9 on W and >= 0.8 on S1-S4, kappa >= 0.8 on S5.
   Against: R2 < 0.8 on an item after one redesign; the item leaves the benchmark and the paper names it unsolved.
P1 W: every frontier system >= 0.90. Against: < 0.80 at matched ID, which means not aptly trained; retune once, report.
P2 S1 at V = 8: frontier <= 0.60 on P_test parts in role 2 at k = 0 and <= 0.70 at k = 4 (L exact match, S/T pointer);
   at V = 32 frontier rises (E2: decoders reach new glyphs at V = 64). Against: >= 0.80 at V = 8; paper says the
   procedure reaches new parts from few training parts and S1 does not separate the forms.
P3 S2: no frontier system meets the edit criterion in both phrasings at any rank; R1/R2 meet it. The positional
   patch edits the figure in canonical and the ground in converse wholes (E43). Against: a frontier pass; paper says
   apt training on PARTS-BACK yields a causal role variable by meaning and the S2 item does not separate.
P4 S3: frontier role transfer of the pre-question state <= 0.50 while answers on converse wholes >= 0.90 (the weak
   form of E43); held-out templates cost frontier >= 0.15 more than R2. Against: transfer >= 0.80.
P5 S4 at V = 8 without replay: frontier old-pairing drop >= 0.15, R2 drop <= 0.05. Against: frontier drop <= 0.05;
   paper says additions do not separate here.
P6 S5: frontier kappa by meaning < 0.30 in L, S-moved and S-occlusion, with kappa by position >= 0.70 in L and
   S-fixed; R1/R2 >= 0.80. Against: kappa >= 0.70 by meaning; paper says these architectures reach the strong form
   when trained on such data, and the pretrained gap reflects data.
P7 tricks: +A/+R/+S change S2-S5 by < 0.15 each; +R raises S5 kappa (as in E51) without passing S2 or S4.
P8 pretrained: Qwen3-8B answers >= 0.90 on W with S5 kappa < 0.3 (E43 replication on benchmark items);
   Qwen2.5-VL-7B occlusion answers <= 0.65.
Headline rule: "frontier architectures aptly trained fail the strong form" requires P0 and P1, plus failure on at
least 3 of S1-S5 at V = 8 and at least 2 at V = 32 (with S5 counted only together with S2 or S3) for every frontier
system. Fewer failures: the paper reports which capabilities separate and which do not, by architecture and V.

## Main risks
- Floor (E51): handled by featural parts, a shared encoder, no new embeddings, pointer/attribute outputs, gate P0.
- Ceiling: with a frozen generic part encoder and V = 32, attention may copy new parts and pass S1 and S4; V = 8 is
  the registered primary for S1/S4, both reported. S2/S3/S5 test role binding and do not depend on V.
- Rigging: R1's assigner has part content masked by hand. R2 learns the assignment from the same inputs at the same
  budget, frontier selection uses new-part validation, and +S/+R baselines carry the same priors short of shared
  role codes. A reviewer may still call S5 a linear-probe artifact (E53: copies score 0); S2 and S3 answer it by edits
  and behavior, and kappa by position is reported beside it.
- Edit difficulty (E46 T3 failed everywhere): if R2 fails S2, S2 leaves the headline count.
- Nesting is left out; recursive composers cover depth.

## Compute (A40 GPU-hours) and stages
Stage 0 data, generator checks (injectivity, position-only control at chance, perception ceiling), part-encoder
  pretraining, R0/R1 on all tracks: 3 h.
Stage 1 smoke at 1/10 data, V = 8, seed 0: F1, F4, R2; gate P0 and ID >= 0.95 reachable; redesign here only: 4 h.
Stage 2 training: F1, F2 x {plain, +A+R} and F3 plain on L+T jointly, V in {8, 32}, 3 seeds = 30 runs x 0.6 h = 18 h;
  F4 x {plain, +S+A} on S, 2 V x 3 seeds = 12 runs x 1 h = 12 h; R2 on L, S, T = 6 runs x 0.5 h = 3 h.
Stage 3 evaluation: probes, DAS edits (3 ranks), S1 adaptation, S4 streams over all trained systems: 10 h.
Stage 4 pretrained track (Qwen3-8B, Qwen2.5-VL-7B): 4 h.  Subtotal 54 h.
Stage 5 optional F5 DiT (V = 32, 2 seeds, S1/S3 on generated canvases scored by the frozen part encoder): 6 h, only
  if stages 0-4 finish under 54 h. Cap: 60 h.
Scripts: experiments/e54_data.py, e54_ref.py, e54_train.py, e54_eval.py, e54_pretrained.py, e54_agg.py.

## Amendment A (registered 2026-12-02 after the stage-1 gate, before any frontier model is trained)
Gate result (efa55dc, results/e54/stage1_V8_sc0.1_s0.gate.txt): every item passes for R1 and R2 except S3 on held-out
templates in L (R1 0.00/0.21, R2 0.00/0.00; a position-free assigner reaches 1.00 converse, 0.00-0.19 canonical).
A1. Held-out templates as built place the figure in word orders that no training template shows, so no reference can
    infer them; the item fails the solvability requirement. One redesign, as the gate allows: a held-out template is a
    held-out pairing of a word order seen in training with a relation word seen in training (each word order appears
    with some relations in training and with the others only at test). Re-gate on R2 at stage-1 scale. Below 0.8 again:
    the held-out-template item leaves and S3 is the registered canonical-to-converse transfer on seen templates.
A2. The perception gate applies to clean P_test glyphs (0.947 passes). Occluded readout (0.697) is reported; the S
    occlusion items are scored relative to R0 on the same crops.
A3. Input parity. Every frontier system that counts toward the headline receives exactly the inputs R1 and R2 receive:
    the same frozen part codes per slot plus the same content-free side information (L: the token sequence with part
    slots; S: box coordinates, visible fraction, scale; T: frame index). Pixel-input variants (ViT on canvases) run as
    a secondary track and do not enter the headline count.
A4. Budget: each frontier configuration trains for at least R2's budget (3000 steps x 128) and up to 10x it; selection
    on validation new-part accuracy as registered.
A5. S2 passes at the best rank in {8, 16, 32}; for L the part code is 32-dimensional, so rank 32 is the ceiling rank.
A6. S1 at k in {1, 4} applies only to systems with parameters that read part content; R1 and R2 are scored at k = 0.
A7. Output parity. Frontier systems answer through the same output interface as R1/R2: they emit a vector in part-code
    space, scored against the candidates (S, T) or decoded by the same frozen attribute readout (L). A learned
    vocabulary head over attribute words runs as a secondary variant and does not enter the headline count.
