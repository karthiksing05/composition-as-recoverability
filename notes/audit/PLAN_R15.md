# Round 15: WEAVE, a benchmark of composition interleaved with abstraction
Registered 2026-12-04 after author approval ("build the benchmark and test all the neural solutions, hold on TRELLIS"), before any system run on the final data; v2 after the Opus adversarial review of v1 (2026-12-03).
Driver: author decisions 2026-12-03 (replace PARTS-BACK in "Weak and Strong
Compositionality"; any data format every architecture can take; benchmark TRELLIS). Working name WEAVE.

## What changed from v1 and why (review items)
1 (fatal) Forced-choice behavior is the weak form by Definition 1 (a known unit in a new role is a new combination,
  spectrum.tex:71). v2 scores both forms and names them: behavioral splits = weak form over learned units; a fixed
  reader fitted on earlier wholes (U) and the one-role edit (E) = strong form.
2 (fatal) v1 foils all broke the chunk, so unit recognition alone passed M. v2 foils keep units intact and get the
  meaning or the copy wrong. The S-pos prediction is dropped.
3 Frequency equalled unit-hood. v2 adds false chunks (frequent n-grams that cross constituent boundaries and never move
  together), so only movement in paraphrases marks a unit, and adds n-gram, frequency-segmenter and retrieval weak
  references.
4 Variant confound and bracket leakage: M2 split into same-variant / new-variant; items whose competing bracket ever
  occurred are removed; M2 reported conditional on a level-1 retention probe.
5 S* learns everything from the stream; an oracle S* is a solvability ceiling only; minimum gap rule for normalizing.
6 TRELLIS: window >= 11, experiences up to 15 tokens, same 6-config selection as the neural systems, logZ with tie rate;
  S() (exact-span lookup) is not used. Ablation arms attribute any TRELLIS advantage.
7 Neural: frozen random tied token embeddings (primary), trained embeddings (secondary); P3 padded with fresh
  old-distribution experiences; kNN-LM retrieval baseline.
8 Chunk-and-class learners as baselines (HCM, HVM, ADIOS) where public code runs.
9 Statistics: 5 seeds, >= 100 distinct P3 chunks per k per seed, cluster bootstrap over chunks and seeds, five primary
  contrasts with Holm correction, verdicts by CI, an explicit inconclusive band; everything else exploratory.

## Generator (token sequences, experiences <= 15 tokens)
- Entities: 120 types x 2 surface variants; 60 held-out types for one-shot presentation. Variants share contexts.
- Relations: 4 asymmetric relations, each with a canonical and a converse word; relation words shared across levels.
- Units: true chunks are frequent level-1 statements that move as one unit in converse paraphrases
  ("[a r1 b] r2 y ; y r2' [a r1 b]"). False chunks are n-grams of matched frequency that cross a constituent boundary
  (e.g. "b r2 y" when b closes a true chunk) and never move together. Frequency alone cannot tell them apart.
- Statements: level 1 "x r y"; level 2 a unit in one role; level 3 a level-2 unit in a role (test only, plus a
  length-matched depth-2 control built with longer units, so depth is not confounded with length).
- Experiences: E1 statement alone; E2 statement ; converse paraphrase. Mix, Zipf exponent, chunk counts and rates fixed
  at registration from the pilot (target: >= 100 new P3 chunks per k per seed).
- Phases, no replay: P1 level 1 over 120 entities; P2 level 2 with P1 units; P3 new chunks at k in {2, 4, 8}
  presentations and one-shot held-out entities (each seen once in one E2 experience), padded with fresh
  old-distribution experiences; then tests.

## Tests
Weak form over learned units (forced choice among equal-length candidates of the same token multiset where possible):
  F0 new pairing of known entities vs scrambled foil (control).
  F2a a P3 unit placed in a new role vs a boundary-breaking foil. (F2b, a foil keeping a false chunk intact, was
     dropped after the pilot: side-confounded, see Pilot.)
  F-abs a unit in an unseen variant combination (same- vs new-variant reported apart).
  M0 level-1 converse of new pairings (control). M1 one-shot entity in every role (control).
  M2 converse of a level-2 whole whose P3 unit fills a role it never filled, k in {2, 4, 8}; foils keep the unit
     intact and get the meaning or copy wrong: no swap with converse word ("a r1 b r2' y"), swap without converse word
     ("y r2 a r1 b"), wrong copy ("y* r2' a r1 b"), plus one unit-breaking foil reported separately.
  M3 depth 3 vs the length-matched depth-2 control. M4 P1/P2 items after P3 (forgetting).
Strong form:
  U fixed reader: a reader fitted only on P1/P2 wholes over the system's representation (linear probe on hidden
    states at the selected layer; for TRELLIS and symbolic learners a logistic reader over parse features: spans,
    concept labels, relation token) predicts the top-level unit boundaries and which unit is the figure by meaning,
    on P3-unit wholes in both phrasings. Score = both correct in both phrasings.
  E one-role edit (vector-state systems; DAS interchange as PARTS-BACK S2): write a new P3 unit into the figure role
    in both phrasings with the ground kept. Symbolic learners: n/a, reported.

## References
Weak: W0 lookup of seen experiences; W1 positional copy; W2 first-relation split; W3 Kneser-Ney 5-gram LM (and a
class-based variant over variant classes); W4 frequency segmenter (BPE merges) + unit swap; W5 kNN retrieval LM; W6 seen-trigram rule.
Strong: S* learns r <-> r' from co-occurrence across ";", variant classes from shared contexts, units from movement in
E2 paraphrases, k_min chosen on a validation stream that contains false chunks; S*-oracle (given the generator's
tables) is a ceiling only. Partial: S-noabs (role codes and movement, no unit library).
Normalized score = (acc - max weak) / (S* - max weak), reported only where S* - max weak >= 0.20; otherwise the split
is declared non-separating and reported raw.

## Systems (6 configs each, selected on a validation stream's split scores)
Llama-style transformer, Mamba-2 (pure-PyTorch SSD), LSTM, window MLP, slot attention over tokens; frozen random tied
embeddings (primary) and trained embeddings (secondary); each plain, with EWC, and with replay (out-of-rules upper
bound). TRELLIS: Trellis3R225 (Chunking-Cobweb inside-outside 7d5b8227, prebuilt cobweb_cu_trellis), raw tokens,
incremental, no offline pass, configs over window {11, 15} x tau, score = parse logZ, tie rate reported; ablations
store="none" and token-named content. HCM / HVM / ADIOS where public code runs on this stream (else listed as untested).
Optional: Qwen2.5-7B in context on a stream excerpt (reported separately).

## Primary contrasts (Holm over five; 95% cluster-bootstrap CI; verdict = CI wholly past the threshold, else
inconclusive)
C1 Validity: S* - max weak (W0-W6) >= 0.20 on M2 (k = 4, new-variant). If it fails, the benchmark claim narrows
   to the splits that pass.
C2 Best neural system per architecture without replay vs S* on M2 (k = 4, new-variant): predicted gap >= 0.20.
C3 Strong form: fixed reader U on P3 units, best neural vs S*: predicted neural < 0.60, S* >= 0.90.
C4 Edit E, neural vs S*: predicted neural < 0.60 (as PARTS-BACK), S* >= 0.90.
C5 TRELLIS vs best neural on F-abs (new-variant, k = 4): predicted TRELLIS higher by >= 0.10 (its content names parts
   by context concept). TRELLIS on F2 at k <= 4 and on M1 (predicted fail: no slot equality) are exploratory.
Controls expected: F0, M0, M1 >= 0.85 for neural systems; replay lifts M4 only.

## Pilot (done 2026-12-04, no outcome read; experiments/e66_*, results/e66/pilot_sweep, uncommitted)
- 100 new P3 chunks per k, unseen in any variant before P3. Leak filtering leaves ~220 M2 items per (k, variant) cell.
- Rule-based design check: W0 chance everywhere; W1 0.00 on M2; W2 0.47-0.53 on M2 (right on unit-right prompts,
  wrong on unit-left), so the C1 gap must come from S* near 1. Kept balanced: a one-sided design hands the mirrored
  rule 1.0.
- F2b is side-confounded: its correct candidate always has the unit on the right, and a "seen trigram after the first
  relation" rule scores 1.00; the unit-left version is impossible (it reproduces a seen paraphrase). F2b is DROPPED;
  frequency-vs-unit separation rests on W3/W4 inside C1 on M2 and F2a.
- False/true chunk frequency ratio 0.48-0.60 (a paraphrase doubles a true chunk's token count). Knob: false chunks
  presented at twice the statement rate, target ratio >= 0.8 on token n-gram counts, verified before registration.
- M3 leaks 0.69: n_m3 = 1000 candidates to keep >= 250 items.
- TRELLIS cost grows superlinearly (0.25-0.37 s per experience at 2k; RSS ~1 GB per 1.2k experiences): P1 and P2 at
  10k experiences each, P3 at its natural size (~8k), window 11 primary and 15 only if RSS < 60 GB.
- Knobs: Zipf 0.6 (M2 leak 0.22), e2_p2 0.2, p3_sticky 1.0, items_per_chunk 6, val world seeded S+1000.
- Neural: 7.25M-parameter Llama-style LM, 2.4 steps/s on TITAN Xp, 0.4 GB.

## Scope at registration (author, 2026-12-04: "build the benchmark and test all the neural solutions, hold on TRELLIS")
- Run now: the generator (final knobs above, F2b dropped, false chunks at the rate that reaches the >= 0.8 ratio),
  weak references W0-W5, S*, S*-oracle, S-noabs, and all neural systems (5 architectures x 2 embedding regimes x
  {plain, EWC, replay}), with U and E for every neural system. Qwen2.5-7B in context is run as exploratory.
- Held: TRELLIS and the chunk-and-class learners (HCM, HVM, ADIOS). C5 stays registered as written and is run only when
  the author releases TRELLIS; nothing about it changes when it is run later.
- Holm with C5 pending: C1-C4 are corrected as members of the family of five with C5 placed last (thresholds alpha/5,
  alpha/4, alpha/3, alpha/2 in step-down order), which is conservative for C1-C4 whatever C5's later p-value is.
- Config selection: per (architecture, embedding regime, regime), 6 configs trained once on the validation world of
  seed 0 (seed 1000), selected by the mean of the split scores of F0, F2a, M0, M2 on that validation world; the selected config
  is then trained once per scored seed 0-4. Ties go to the smaller model. No test-world score is read before all
  selected runs finish.

## Final generator check (2026-12-04, data statistics and rules only; no system scored)
- False chunks: --false_rate 5.0 adds round(4k) extra level-2 E1 statements "[unit Rp y*]" per new chunk (no
  paraphrase), so the new-chunk false/true token n-gram ratio is rate/(rate+1) = 0.833 in every seed and k (2x gave 0.667).
  k therefore counts movement presentations (paraphrases); a new unit's surface frequency is about 5k. The >= 0.8
  criterion applies to the new P3 chunks, which carry every primary split; old chunks stay at 0.53 (P1 counts dominate)
  and enter only M4 and the P1/P2 fits of U and E. Other knobs as the Pilot section, chunk_zipf = zipf = 0.6, p_false 0.9.
- F2a demoted from primary to a weak-form control: the seen-trigram rule (prefer the candidate with most stream-seen
  trigrams) scores 0.90-0.96 on it (the correct candidate keeps the unit's trigram, the foil breaks it), so frequency alone
  passes F2a. It is added to the weak set as W6, and C1 rests on M2 alone, where W6 scores 0.22-0.27. F2a stays in the
  config-selection mean and is reported.
- Counts per seed (seeds 0-4): 100 new chunks per k unseen before P3; M2 450-502 items per (k, variant) cell; F2a
  372-451 per k; F-abs 410-442 per cell; M3 621-671 (control 670-755); M4 300+300; F0/M0/M1 500/500/480; experiences
  <= 11 tokens. W0 at chance, W1 0.00 and W2 0.44-0.54 on M2. Data: experiments/results/e66/data_final/seed{0..4}.

## Amendment 1 (2026-12-04, before any system run on the final test splits)
Found while building the references, on pilot seed 1 and the seed-0 validation world only (data_final test splits
untouched; data_final is regenerated under this amendment and the earlier copy is never scored):
1. Variant classes were unlearnable: statement partners are drawn uniformly, so the two variants of a type share no
   context beyond chance (S* class learning reached top-1 partner 25% even given the true class count), and every
   new-variant cell was unsolvable by any stream learner. Fix: each entity type gets a preferred partner set of 5 types
   (fixed per world); a level-1 statement draws its partner from that set with probability p_pref (default 0.7), else
   uniformly; both variants of a type share the set. Abstraction stays easy by design; the split scores test composition.
2. M3 right-side items were structurally ambiguous ("w Rq c R2 z" parses two ways at equal cost; S*-oracle 0.78). Fix:
   build the depth-3 item so that only one bracketing uses library units, and drop items where two do.
3. The leak filter ignored variants and skipped M4a. Fix: competing brackets are checked at the type level (any variant
   combination) for every split, M4a included.
4. Reporting (review item 4, not built before): M2 per system is also reported on the chunks whose level-1 statements
   the system still answers after P3 (M4a items sharing the chunk's entities), next to the unconditional score.
Design checks, all on validation worlds (seed S+1000) and data statistics only, before any test split is scored:
S*-oracle >= 0.97 on every split; S*'s learned variant classes pair >= 0.90 of entity types correctly (top-1);
W6 <= 0.35 on M2; all count checks of "Final generator check" still hold. p_pref may be adjusted only to meet the
class check and is fixed before the final data is generated. Predictions, contrasts and thresholds are unchanged. If S*
then clears C1 on the test seeds, that is a replication on new seeds of a property tuned on validation worlds, and is
reported as such.
Amendment 1 check (2026-12-04, validation worlds S+1000, S* selected on a second world S+2000; no test split scored):
p_pref 0.7 (not raised). Per seed 0-4: S*-oracle min over splits 0.985-0.995; S* exact variant pairing 0.95, 0.95,
0.958, 1.00, 0.95; W6 on M2 0.277-0.306; S* M2 0.993-1.00. Test-world counts: 100 new chunks per k unseen before P3,
ratio 0.833, M2 >= 370 per cell, M3 465-491, M3ctl 544-599, M4a 355-371. New split M4c (level-1 retention probe for
new-chunk entities) gives the join for M2_ret. Final data: experiments/results/e66/data_final_a1/seed{0..4}; the
pre-amendment data_final was deleted unscored.

## Amendment 2 (2026-12-04, neural training protocol; before any neural run on a test split)
- Epochs: P1 and P2 train 6 epochs each (batch 128, fresh AdamW, warmup + cosine per phase); P3 trains ONE pass, so a
  new chunk is seen exactly k times as registered. Secondary, plain regime only: P3 at 6 epochs (6k exposures), reported
  as a sensitivity check against undertraining, never in C2-C4.
- EWC: 2 architecture configs x lambda {0.1, 10, 1000} on a Fisher normalised to mean 1 (256 per-experience gradients
  per phase end, penalties to every earlier anchor). Replay: 3 configs x buffer share {0.25, 0.5}, up to 5000
  experiences per earlier phase (out of rules, upper bound).
- U: logistic probes on the last-token state at one layer (layer and L2 chosen on chunk-held-out P1/P2 wholes) read the
  unit side and the figure-by-meaning; score = 4 of 4 read-outs (2 x 2 phrasings), chance 1/16.
- E: DAS (e49 form, d in {8, 32}) at the U layer, nL/4 and nL/2, fitted on P1/P2 old-chunk swaps; headline (layer, d)
  chosen on fit-validation units; success = the edited whole wins a 3-way choice (target, unedited, wrong ground) in both
  directions; controls random subspace, no edit, full replacement.
- Every run records node and GPU type; contrasts between neural systems are checked for node-type confounds.

## Verdict on C1-C4 (2026-12-04; experiments/e69_stats.py, B = 4000 paired cluster-bootstrap replicates over seeds and
## chunks; Holm over five with C5 pending and last; results/e69/contrasts.json)
- C1 HOLDS: S* - max weak (W0-W6) on M2 k4 new-variant = 0.416, 95% CI [0.388, 0.439], p < 1/4000.
- C2 INCONCLUSIVE: S* - best neural without replay = 0.250, CI [0.196, 0.288], p = 0.042 > Holm 0.025. The best neural
  system is llama-frozen-plain (0.739); per architecture (exploratory) the gap is llama 0.25, slot 0.30, mamba 0.34,
  lstm 0.34, mlp 0.48, each p < 0.001 except llama.
- C3 HOLDS: U, max neural 0.270 [0.237, 0.304] (chance 1/16) vs S* 0.993 [0.989, 0.996].
- C4 HOLDS as registered: E, max neural 0.340 [0.319, 0.374] vs S* 0.997. Caveat for the write-up: the full-replacement
  control (exact source state at the edit layer) reaches only 0.0-0.89, and 0 for mlp and slot, so for those two the edit
  test cannot succeed and their E = 0 is uninformative; for llama, mamba and lstm, E sits at about half of the
  full-replacement ceiling.
- Secondary: P3 at 6 epochs (plain6) moves M2 by at most +0.03, so the single pass does not explain the gap. Neural
  systems often choose the unit-breaking foil when it is offered (M2 correct-vs-unitbreak 0.55-0.82). M2_ret equals M2
  (M4c ~ 1.0): forgetting of level 1 does not explain M2. Qwen2.5-7B in context (exploratory): M2 0.32-0.38.
