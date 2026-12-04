# Round 14: does weak-without-strong fail when a second reader uses the state?
Registered 2026-12-03, before any round-14 run. Driver: author request (2026-12-03) for evidence that the weak/strong
definitions explain how pretrained models fail by their own behavior, beyond the one-role edit we impose.

## Hypothesis, from the definitions
Weak compositionality: decomposition comes from a procedure trained for that purpose. Strong: the state built before any
question decomposes under roles fixed by meaning, for any reader fixed in advance. Read-time routers (R13 class c) answer
role questions by meaning while their state before the question binds by order of mention. Prediction: when a different
procedure reads that state (a denoiser conditioned on it, an embedding used for retrieval), the roles come out by order
of mention, although the same model's own question procedure reaches them by meaning. A strongly compositional encoder
would give the second reader the roles directly.

## E64 Text encoders inside text-to-image models (Gemma-2 in Lumina-Image 2.0 and SANA)
Encoders: google/gemma-2-2b (Lumina) and google/gemma-2-2b-it (SANA), both already cached (no new licence; HF_HUB_OFFLINE=1).
(i) Encoder battery, E60 pipeline unchanged (e60_lm_arch.py), 3 noun seeds: converse answer accuracy (own procedure,
    four demonstrations), period transfer, CA vs copy-by-position, RS. Class by R13 rules + Amendments 1-2.
(ii) Denoiser reading of the same captions: share of detected pairs with the figure in its place, canonical vs converse,
    150 pairs x 3 relations, E31/E62dm generation and GroundingDINO scoring, seeds as E62dm. Lumina's split already exists
    (Table tab:generation: 0.69-0.74 canonical, 0.54-0.69 converse), so its denoiser side is NOT blind; SANA's split is
    computed from existing E61/E62dm images if they hold both phrasings, otherwise generated now (blind).
Prediction (scored per encoder-denoiser pair):
  P64a: the encoder answers converse questions at >= 0.80 (class c).
  P64b: the denoiser's converse/canonical placement ratio < 0.90, while the encoder's converse/canonical answer ratio
        >= 0.95.
Reading: P64a and P64b hold -> a weak-only encoder's state fails a second reader (supports). P64a fails (Gemma answers by
order) -> Gemma is a positional binder and the pair tests nothing about routing (reported, not scored). P64a holds and
P64b fails -> the denoiser reads roles by meaning from a weak-only state (against).

## E65 LLM-based embedding models as the second reader (retrieval)
Embedders: intfloat/e5-mistral-7b-instruct (base Mistral-7B) and Alibaba-NLP/gte-Qwen2-7B-instruct (base Qwen2-7B);
ungated (MIT / Apache-2.0), download on a compute node. Base models' own converse accuracy: Mistral-7B from E43/E56 if it
is the same base version, otherwise rerun with E60; Qwen2-7B base run with E60 (3 seeds).
Items: the E43 noun pool (305 nouns, five relations), held-out nouns, 3 noun seeds, ~1000 items per seed. For query
q = canonical "a car on a bus": A = converse with the same meaning ("a bus under a car"), B = same relation word, nouns
swapped ("a bus on a car"), C = same noun order, converse relation word ("a car under a bus"). B and C mean the opposite
of q. Each embedder uses its documented query instruction for symmetric similarity.
Metric: meaning share = share of items with cos(q, A) > max(cos(q, B), cos(q, C)). References computed on the same items:
bag of words (unigram overlap), a positional reference (nouns by slot), and the base model's own converse accuracy.
Prediction: P65: meaning share < 0.60 for each embedder, while its base model answers converse questions at >= 0.80.
Reading: P65 holds -> retrieval reads the state by order (supports). Meaning share >= 0.80 -> contrastive training
installed the role in this reader; then a follow-up on the four held-out relation pairs of Appendix harness
(atop/beneath, within/holding, struck/was struck by, higher than/lower than) asks whether it holds beyond the trained
procedure (predicted drop >= 0.15; registered here, run only in that case). Between 0.60 and 0.80: inconclusive.

## Overall verdict
Supported if at least 3 of the 4 scored pairs (2 encoder-denoiser, 2 embedders) meet their prediction; against if at
most 1 does. Exploratory analyses are labelled as such.

Common rules as PLAN_R13: compute nodes only (overcap, exclude list), no python on the login node, register before
running, no seed or system dropped after scoring, spot-check agent numbers, one node type per compared contrast.

## Amendment 1 (2026-12-04, before any gemma-2-2b-it run; gemma-2-2b / Lumina already scored: P64a fails)
The cached google/gemma-2-2b-it holds config.json only, and the checkpoint is gated, so it is not downloaded. The SANA
encoder is instead the text encoder bundled with Efficient-Large-Model/Sana_1600M_1024px_diffusers (snapshot ac0da2ff;
text_encoder/ config `_name_or_path: google/gemma-2-2b-it`, identical hyperparameters; tokenizer/ from the same
snapshot). This is the state SANA's denoiser reads, so it serves the hypothesis directly; identity with Google's release
is not verified and is not needed for the claim. The bundle is a Gemma2Model without an LM head; answers use the tied
input embeddings as the output head (Gemma-2 ties them). Sanity check before scoring: no weights other than lm_head
newly initialized, and canonical accuracy reported as is. Predictions, thresholds and the overall verdict rule are
unchanged; with the Lumina pair unscorable, "supported" now needs all 3 remaining pairs.

## Verdict (2026-12-04)
- E64 gemma-2-2b / Lumina: P64a fails (converse acc 0.669, class b); pair not scored.
- E64 SANA bundled gemma-2-2b-it (Amendment 1): P64a holds (0.827, class c); P64b FAILS (placement ratio 0.998; SANA
  places the figure at 0.574 canonical, 0.573 converse, near the 0.50 floor: its denoiser uses roles little in either
  phrasing, so the miss does not show a denoiser reading roles by meaning; scored as registered, against).
- E65 e5-mistral-7b-instruct: P65 holds (meaning share 0.004, base Mistral-7B converse acc 0.836).
- E65 gte-Qwen2-7B-instruct: P65 holds (meaning share 0.058, base Qwen2-7B 0.820; seed 1 alone 0.798).
- Overall: 2 of 3 scorable pairs meet their prediction (4 registered, 1 unscorable) -> INCONCLUSIVE by the registered
  rule (supported needs >= 3 of 4, against <= 1).
- Registered mechanism reading corrected: the embedders do not read roles by order. Both prefer B (same words, nouns
  swapped; B-top 0.83-0.89) over A (same meaning, converse words): they rank by shared words, a pooling-class reader
  (R13 class a), although their base models answer converse questions by meaning. The reader, not the state, sets the
  class. This was not the registered reading and is reported as a miss of the mechanism description.
