# Round 9: experiments answering the 2026-11-28 adversarial review (registered 2026-12-01, before any run)

Review verdict: weak reject. Issues answered by experiment here: 1 (hypothesis untested on a probe-failing
system), 3 (strong/weak line may come from reader breadth, not reader class), 4 (image roles carried by position).
Text-only issues (2, 5-9) are handled in the paper directly.

All runs: compute nodes only (srun/sbatch on overcap, explicit -A, exclusion list as in earlier rounds), scripts
under experiments/, results under experiments/results/<id>/, 3 seeds, same nouns/photos/splits/part codes as the
experiment each one extends. Predictions below are fixed now; results are reported whichever way they fall.

## E43: the falsifier on language models (extends E33/E21; phi-4, Qwen3-8B, OLMo-2 7B)

Whole = every token state of the sentence before any question (the cache the answer reads), at a layer chosen
on validation nouns. Prompt, nouns, relations, part codes, ridge and metric as E33.

(a) Linear probe of the whole. Features: concatenation of the two noun-token states, the relation's last token
    state and the period state. Fitted on BOTH phrasings of fitting nouns (Definition 2 places no restriction on
    phrasing). Targets: figure code and ground code. Scores on new nouns: kappa (both references), role accuracy
    (prediction nearer the right noun's code; chance 0.5), separately for canonical and converse. Same probe on
    the period state alone (the E11 'sem' readout made formal). Random-weight control: Pythia-1.4b step0.
(b) One-role edits fixed in advance (the same operation for every whole, chosen without parsing the sentence).
    Donor noun C (new) replaces the figure A. Edits:
      slot1    patch the first-mentioned noun's token states (all layers) with those of the same sentence
               with C in that slot
      probe    add W_fig^+ (c_C - c_A) at every sentence token at the selected layer, W_fig from (a)
      oracle   patch the slot that holds the figure (chosen by meaning, i.e. by an editor that parses);
               reported as the edit whose decomposition sits in the editor
    Outcome per edit and phrasing: P(figure answer = C) and P(ground answer unchanged), both questions asked
    from the same edited cache.
(c) Both role questions answered from one cache (accuracy on figure and ground questions).

Prediction (hypothesis): the whole fails the meaning-role linear probe (kappa < 0.3 on converse), and no fixed edit
edits one role by meaning in both phrasings: slot1 edits the figure in canonical sentences and the ground in
converse ones; probe moves the figure answer in at most the share of wholes where the probe reads the figure.
oracle succeeds in both phrasings.
Refutation (named in the paper): a fixed edit (slot1 or probe) with figure->C >= 0.8 and ground unchanged >= 0.8
in BOTH phrasings while the whole's linear-probe kappa < 0.3.

## E44: reader class against reader breadth (extends E2/E2-redecode; glyph networks V = 8, MLP/CNN/role-filler)

Frozen encoder of each network trained end to end on 8 glyphs. Readers trained on the frozen state with MATCHED
training parts, three breadths: (i) wholes of the 8 training glyphs, (ii) 64 other glyphs, (iii) 400 glyphs.
Reader classes: linear probe; MLP probe with hidden width 16, 64, 256; new decoder of the network's own
architecture. Score: R^2 on wholes of new glyphs, and on new glyphs in swapped roles. Control task (Hewitt & Liang):
same readers fitted to random part vectors assigned per glyph; selectivity = real - control.

Prediction: at matched breadth, reader class changes R^2 on new glyphs by less than breadth does (paper's
"the lag lies in the reader's training parts"), and the linear probe has the highest selectivity. If a nonlinear
reader at breadth (i) beats the linear probe at (i) by > 0.2 on new glyphs, the paper's linearity argument loses
its empirical support and the text says so.

## E45: roles that position cannot carry (extends E34/E42; CLIP-B/32, CLIP-H/14, SigLIP, DINOv2-L, random CLIP-B/32)

Canvas: two photographs at independent random positions with partial overlap; figure = the occluding photograph
("x in front of y"). Absolute position, relative position and order carry no role information by construction
(checked: a position-only MLP control must sit at chance). Readouts: box features in random slot order, linear
probe and MLP probe (as E42), kappa and role accuracy on new photographs. Own judgment: caption "x in front of y"
against the swapped caption (CLIP, SigLIP). Matcher: the fixed linear probe's assignment.

Prediction: the linear probe's kappa stays near 0 (< 0.3) in every encoder, so the image strict-inclusion claim
holds only for positional roles; an MLP probe may exceed it. If the linear probe reaches kappa >= 0.7 on
occlusion roles while the caption judgment sits near 0.5, image encoders show a strict inclusion by meaning and
the paper says so.

## E43b: follow-up to E43 (registered 2026-12-01 after E43, before any E43b run)

E43 left two gaps. (1) The probe edit (minimum-norm u, norm 2-14) moved no answer, while the hook check showed
random vectors need norm >= 100 to move answers, so E43 could not tell a missing role code from an edit too small.
(2) Probes fitted on both phrasings assign the figure role on 0.83-0.94 of converse sentences while kappa stays
0.04-0.22, and E11 showed the same for models that answer at chance.

(a) Probe-edit scale sweep. Same models, seeds, items, layer and u as E43. Edits alpha*u for alpha in {1, 10, 30,
    100}, and a control: a random direction with the same norm as alpha*u (3 draws). Also the same sweep at the
    layer two thirds of the way through the network. Outcome as E43 (figure -> C, ground unchanged, both questions
    from one edited cache, both phrasings).
    Refutation (unchanged thresholds, plus specificity): at some alpha and layer, figure -> C >= 0.8 and ground
    unchanged >= 0.8 in BOTH phrasings, with the random control at that norm giving figure -> C <= 0.1, while the
    whole's linear-probe kappa (E43) < 0.3.
    Prediction: no alpha meets it; large alpha either does nothing specific or breaks both answers.
(b) Behavior against the state in models that answer by word order. GPT-2 large and Pythia-1.4b (trained), plus
    the E43 random control, E43 part (a) only: whole and period probes fitted on both phrasings, role accuracy and
    kappa on converse sentences of new nouns, next to their answer accuracy on the same items.
    Prediction: role accuracy >= 0.8 while answers sit near 0.5, a strict inclusion by role assignment inside
    language models. If role accuracy < 0.65, the E11 reading (0.93-0.95) does not replicate and the paper drops it.

## F1: running example "a car to the left of a bus" (registered 2026-12-01, before any F1 run)

Author decision: thread one running example through the intro figure, Figure 1 and the page. Case selection is
fixed here, before generation, and each panel shows its listed item whatever the outcome.
- Pre-stated pair list for relation 'left' (figure first): (car, bus), (lamp, sofa), (clock, mirror), (book, plate).
  Prompts use the correct article ("a car", "an ..."). Converse: "a bus to the right of a car".
- Fig 1a (SD 1.5): seed 0, both phrasings, the first listed pair; the panel shows it and the caption reports how
  many of the four listed pairs place the figure correctly in both phrasings at seed 0 (scored as in E31/E35).
- Fig 1b (language models): phi-4 and Pythia-1.4b, the E9/E33 prompt with the 'left' relation, first listed pair,
  both phrasings; the panel shows their answers whatever they are.
- Fig 1c (SigLIP): photographs of the Tiny-ImageNet classes for car and bus (the first image of each class in the
  held-out photo split, index order); canvas, caption judgment and quadrant-probe readout as E17/E34 with the
  trained probe of seed 0; shown whatever the outcome.
- fig_intro (illustration): columns 3-4 use the same two photographs side by side and the CLIP-B/32 pooled
  embedding of the canvas and of its swap, with their cosine similarity printed as measured; column 2 relabelled
  "parts merged (as asked)".

## E46: recoverability predicts test-time reach at matched benchmark scores (registered 2026-12-01, before any run)

Author request: show that strong composition gives stronger test-time effects. Framing (author, 2026-12-01): no
system composes "well" or "poorly"; kappa is a heuristic that predicts how far procedures added at test time reach on
unseen parts. The test separates kappa from the benchmark: every network passes the same test on training parts.

Systems: glyph networks, V = 8 training glyphs, e2/e44 data, splits and part codes, 3 seeds each. Encoders chosen
to span kappa through the levers the propositions name: role-filler (shared role codes); end-to-end MLP and CNN;
MLP with state width m in {8, 16, 32} (width cap); asymmetric sum e(x) + 0.5 e(y) (proven ceiling); symmetric
blend e(x) + e(y) (kappa near 0). Every network trains until its own decoder reaches R^2 >= 0.9 on new pairings
of the 8 training glyphs (the benchmark); a network that cannot reach it is reported and left out of the fits.
Measured on each network: benchmark R^2; kappa of the fixed linear probe (e2 protocol, parts new to the probe).

Test-time effects, encoder frozen, nothing fitted inside the system:
  T1 few-shot new glyph: a linear reader fitted on k in {1, 4, 16} wholes holding one new glyph renders that glyph's
     wholes in new pairings (R^2).
  T2 additions: 32 glyphs added in sequence by written codes (e15 procedure); old-pair R^2 after the last addition
     and added-pair R^2.
  T3 one-role edit: write a donor's code into role 1 (e21 procedure); donor rendered in role 1 and role 2 kept (R^2).
  T4 new glyph in every role: new glyph in role 2 when the reader saw it only in role 1 (R^2).
Prediction: across all networks and seeds, Spearman rho(kappa, T) >= 0.7 for each of T1-T4 (T2 on old-pair R^2),
while benchmark R^2 spans <= 0.1 and rho(benchmark, T) < rho(kappa, T). If rho(kappa, T) < 0.5 for a test, the
paper says kappa does not predict that effect. Reported whichever way it falls; no network is dropped after scoring.

## E47: cross-system analysis from logged results (registered 2026-12-01, no new runs)

Every system in the paper with a logged kappa (or role transfer for language models) and a logged test-time effect on
parts or roles new to it (new-reader R^2, written-code additions, edits, deeper nesting, paraphrase retrieval,
harness repair). One row per system and effect, each number traced to its result file. Prediction: within each
family, systems with higher kappa show the larger test-time effect. Reported as a table with sources; no new
selection of layers, seeds or systems.
