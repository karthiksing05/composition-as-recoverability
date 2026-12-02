# Round 12: context-agnostic composition, measured geometrically
Registered 2026-12-02, before any round-12 run. Driver: author /goal of 2026-12-02 ("compositional systems have the
capacity to be context-agnostic in their compositions; decomposition/recoverability isolates this; a way to identify
whether models will perform well on a task; 7B LLMs; modern image-generation diffusion models").

Motivation (stated openly): ridge-probe kappa did not predict later reach (E46, E48, E51) and an auxiliary recovery loss
lifts it without changing behavior (E54 S5 vs S2). The only clean separator in E54 was the one-role edit S2, which
fails by spillover: writing a part into one role moves the other. Plato's Key (Hazy Research, 2026-11-25) finds that
geometric similarity chosen by mKNN does not predict functional transfer while a rigid map tested by function does.
We therefore register a probe-free geometric score of composition and test it against task success.

## The score: context-agnostic composition (CA)
State h(w) of a whole w with part x in role 1 and y in role 2, roles fixed by meaning, phrasing p (canonical or
converse; scene variant in images). For a swap x -> x' in role r inside context c = (other part, phrasing):
  D_r(x->x' | c) = h(w with x' in r, c) - h(w with x in r, c).
All parts in swaps are new to every fitted procedure (P_test). No probe or map is fitted for CA.
- Context invariance  CI_r = 1 - E_{swap} Var_c[D_r] / E_{swap,c} ||D_r - E D_r||^2   (share of displacement
  variance explained by the swap alone, across contexts; contexts include the other part AND the phrasing).
- Role specificity  RS = E ||D_1(s) - D_2(s)||^2 / E (||D_1(s)||^2 + ||D_2(s)||^2)  for the same swap s in the two
  roles, averaged over contexts (1 = orthogonal role codes, 0 = the two roles move the state identically; capped at 1).
- CA = mean_r CI_r x RS.
Constructed calibration (same pipeline, part vectors of each system): concatenation by meaning CA = 1; sum CA = 0
(RS = 0); explicit copy by position CA low under converse phrasing (CI falls). Secondary: CI with one orthogonal
map + scale per context fitted on P_train swaps (Plato's Key inside one model), scored on P_test.
Layer: chosen by function (validation-part one-role edit success where available), else the E43/E34 rule; all
layers reported as curves.

## E55: CA on the PARTS-BACK checkpoints (data_ext/e54; no training)
Every stage-2 system and reference, all formats, V in {8, 32}, 3 seeds; the state each system's S2/S5 items read.
Predictions: (a) references CA >= 0.8, every frontier system CA < 0.5; (b) across frontier systems x formats x V,
Spearman rho(CA, S2 edit score [min(fig_to_C, gnd_kept) at best rank]) >= 0.7, with rho(ridge kappa, S2) reported
beside it; (c) the +R recovery loss raises kappa by >= 0.2 more than it raises CA.
Against: rho(CA, S2) < 0.3, or CA no better than kappa (|rho_CA| - |rho_kappa| < 0.1).

## E56: CA in 7B-class language models vs compositional task success
Models (ungated or already cached; no new gated licenses): Qwen3-8B, OLMo-2-1124-7B, Llama-3.1-8B (cached),
gemma-2-9b (cached), vicuna-7b-v1.5, Pythia-6.9b, Qwen2.5-7B and Mistral-7B-v0.1 if downloadable without a gate;
phi-4 (14B) as a larger reference. E43 sentences, nouns, splits and relations; pre-question state (all sentence tokens,
and the noun-span + period set of E49 P2) at every 4th layer; 3 seeds of the noun split.
Task success (the thing to predict), measured on new nouns: answer accuracy on converse sentences (both role
questions), and role transfer. Predictions: Spearman rho(CA, converse answer accuracy) >= 0.7 over >= 7 models;
CA by phrasing is higher in models that answer by meaning than in models that answer by word order. Against: rho < 0.3.
Ridge kappa (E43 protocol) reported beside CA on the same models.

## E57: CA in modern text-to-image diffusion models vs placement success
Models: FLUX.1-schnell (Apache-2.0, cached), Lumina-Image-2.0, PixArt-Sigma (cached), SDXL and SD 1.5 as older
references; SANA or another ungated 2025 model if available without a gate. Task success: E31 generation protocol
(150 pairs x 2 phrasings per relation; figure placed in both phrasings), plus an object-swap edit check.
State: the text-conditioning tokens the denoiser reads and the denoiser's mid-block/joint-attention image tokens at a
fixed timestep. Predictions: rho(CA of the conditioning state, both-phrasing placement) >= 0.7 over >= 5 models;
FLUX/Lumina placement in both phrasings > 0.56 (SD 1.5). Against: rho < 0.3.

## Thesis rule (registered now)
If E55 and at least one of E56/E57 meet their predictions: the paper's heuristic is CA ("compositions that do not
depend on context"), recoverability is kept as the decomposition diagnostic that isolates it, and the abstract says
CA identifies systems that succeed on compositional tasks within the tested range. If only E55 holds: CA is stated as
a benchmark-level heuristic validated on trained-from-scratch systems, untested at scale. If E55 fails: report as a
negative result and keep the diagnostic framing of round 10.
Common rules as PLAN_R10 (compute nodes only, register before running, no system/seed dropped after scoring).
