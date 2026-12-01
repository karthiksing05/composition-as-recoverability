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
