# R13 inventory: systems x battery tests (read-only audit, 2026-12-02)

Source key (numbers are quoted as written; `F:n` = file key plus line n):
- R = icml2027/parts/results.tex; M = icml2027/main.tex; S = icml2027/parts/setup.tex; D = icml2027/parts/appendix_orig_defs.tex; C = icml2027/parts/cases.tex; Lim = icml2027/parts/limits.tex
- E54 = experiments/results/e54/agg_stage2_sc1.0.md (V=32 rows: text L 36-45, scenes S 46-56, streams T 57-66); E55 = experiments/results/e55/summary.txt (CA on E54 systems; V=32 rows L 15-24, S 36-45, T 57-66); E56 = experiments/results/e56/summary.txt; E57 = experiments/results/e57/summary.txt; E50 = experiments/results/e50/summary.txt; E51 = experiments/results/e51/summary.txt
- Cell status: F filled, P partial, M MISSING, N not applicable by design. No python run; no number inferred.

Battery: B1 binding locus (position vs meaning); B2 combination operation; B3 decomposition locus (state before question vs procedure); B4 one-role edit / spillover; B5 new-part capacity and additions; B6 held-out compositional behavior.
Classes: (a) pooling/sum, (b) positional binding, (c) read-time routing, (d) explicit role structure, unclear.

## 1. Toy networks (trained from scratch)

| Row | Class (proposed) | B1 binding locus | B2 combination | B3 decomposition locus | B4 one-role edit | B5 capacity / additions | B6 held-out behavior |
|---|---|---|---|---|---|---|---|
| Glyph MLP, CNN, role-filler | role-filler = (d); MLP, CNN = unclear: input pixels hold 0.91 and untrained encoders 0.82-0.83, so training adds little [R:303] | MISSING: relations are beside/over/occlude, no converse paraphrase [S:41] | role residual delta 0.02-0.04 [R:37]; broad-probe kappa 0.73 (V=8), 0.83 (V=64) [R:26] | V=8: broad probe 0.83-0.86 vs vocabulary probe 0.23-0.29 vs own decoder 0.20-0.34 [R:26]; new decoder 0.76 vs own 0.25 [R:28] | code swap renders donor 0.78 vs 0.81 sees donor; spill 0.16 vs 0.90 for natural direction [R:37]; matched-score networks: "the edit failed in every network" [R:50] | one new glyph in role 2: written vector keeps old pairs 0.98, new role 0.75, fine-tune 0.62/0.90 [R:39]; 32 additions: old pairs 0.99, new role 0.71 vs fine-tune 0.18 [R:39]; new part in new role kappa rank 0.58 [R:50] | own decoder new pairs 0.85-1.00; new glyphs 0.20-0.34 (V=8) to 0.85-0.91 (V=64) [R:26] |
| Glyph transformer | (b) proposed: 16 column tokens [S:34] | MISSING (as above) | delta 0.06-0.13 [R:37] | V=8 broad probe 0.59 [R:26] | MISSING (swap numbers are for "MLP, CNN and role-filler" [R:37]) | MISSING (repair table averages three architectures [R:225]) | new pairs 0.85-1.00 "except the transformer at V=8" [R:26] |
| Recursive composer (MLP) | unclear: nonlinear blend, no declared role maps | MISSING (no converse) | MISSING (no delta or kappa for trees) | own decomposer depth 3: 0.26 vs root probe 0.99 [R:61]; probe/bound table [R:71-75] | MISSING | decomposer trained with composer: 1.00, 1.00, 0.97 at depths 3-5; trained alone 0.74, 0.29, 0.09 [R:79]; "no condition transfers to depth 6" [R:79] | within training depths near perfect for w >= 32 [R:61] |
| Recursive composer (HRR) | (d) vector-symbolic binding with unitary role vectors [S:35] | MISSING | crosstalk loses about (2^n - 1)d/w; 0.96 depth 1 to -0.13 depth 5 [R:79] | probe exact whenever w >= 2^n d [R:79] | MISSING | same depth-bound table [R:71-75] | as above |
| Toy operators (14) | spans (a)-(d) by construction | N | lookup 1.00 on all except symmetric blends 0.52; half-rank 0.47; x+0.5y 0.80; HRR, MAP 0.44, 0.47; ceiling 1/2 [parts/calibration.tex:10] | N | N | N | N |

## 2. Image encoders and diffusion models

| Row | Class | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|---|
| CLIP B/32, CLIP H/14, SigLIP | (b) state keeps fixed places; output is (a) pooled embedding | fixed 0.81-0.94 vs moved 0.24-0.45 [R:95; M:248]; occluded, linear kappa -0.24 (B/32), -0.16 (H/14), -0.10 (SigLIP) [R:157]; position-only MLP picks figure 0.47 [R:155] | pooled embedding kappa -0.26/-0.67 (B/32 fixed/moved), -0.45/-0.57 (H/14), -0.15/-0.29 (SigLIP) [R:122]; constructed order state 1.00/1.00, position state 1.00/(-0.05, -0.03, -0.03) [R:120-121] | quadrant state 0.81-0.94 vs matching on swapped places 0.50-0.51 [R:95]; quadrant matcher 1.00 fixed, 0.89-0.95 moved [R:105] | MISSING | MISSING | wrong object 0.88-0.97, swapped 0.50-0.51 [R:95]; caption "in front of" 0.52, 0.50, 0.57 [R:157] |
| DINOv2 (S/L/G) | (b) as above, no text tower | moved 0.42 [R:95 caption]; occluded -0.08 [R:157]; image-only matching arrangement 0.51/0.52 [R:124] | pooled -0.30/-0.37 [R:122] | quadrant 0.91 fixed, 0.42 moved [R:123]; image matching objects 0.86/0.82 [R:125]. PARTIAL: no caption matching | MISSING | MISSING | PARTIAL (image-only matching only) |
| SD 1.5, SDXL | (b) U-Net convolutions lay out fixed places before training (random denoiser 0.79, 0.83) [R:130] | moved kappa -0.06 (SD 1.5), SDXL "--" [R:96-97]; first-mentioned noun takes first place at all thresholds [R:148]; both-phrasing placement 0.352 / 0.385 [E57:3-4]. PARTIAL | text-state CA (all/noun): SD 1.5 0.322/0.160, SDXL 0.280/0.119 [E57:11-14]; composable-diffusion swap identical to the last bit [R:150] | quadrant kappa 0.70 / 0.43 (0.66 at 1,024 px) vs classifier on swapped places 0.49-0.50 [R:96-98] | MISSING | MISSING | placement both phrasings 0.35 (SD 1.5), 0.39 (SDXL) [M:256]; "Figure in place" 0.47-0.56 [R:140] |
| PixArt-Sigma, Lumina-Image 2.0 | PixArt (c)? cross-attention, unclear; Lumina (c) joint attention, "may read the relation word" [R:148] | moved -0.07 / 0.21 [R:99-100]; Lumina canonical 0.69-0.74, converse 0.54-0.69 [R:143]; placement both phrasings 0.410 / 0.533 [E57:5-6] | CA all/noun: PixArt 0.188/0.181, Lumina 0.397/0.227 [E57:15-18] | quadrant 0.75 / 0.89 vs swapped-place classifier 0.59-0.61 / 0.66-0.68 [R:99-100] | MISSING | MISSING | both right 0.31-0.49 (PixArt), 0.49-0.57 (Lumina) [R:142-143] |
| SANA | (c)? unclear: not described in the paper | acc_conv 0.573, both_phr 0.438 [E57:7]. PARTIAL (no moved-photograph test) | CA all/noun 0.389/0.245 [E57:19-20]; SECONDARY image-token CA 0.331-0.344 [E57:41-46] | MISSING (no quadrant kappa, no classifier test) | MISSING | MISSING | placement 0.44 [M:256] |
| Cross-system (diffusion) | | | Spearman CA vs placement over 5 models: all-token rho = 0.600 (p=0.285), noun-token 0.800 (p=0.104) [E57:48-53] | | | | |

## 3. Language models

| Row | Class | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|---|
| phi-4 | (c) roles built at the question | question transfer 0.98; period 0.12-0.23 (range over meaning-answerers) [R:196, 204]; patching: slot1 figure 0.60-1.00 canonical, 0.01-0.18 converse; oracle 0.97-1.00 / 0.99 [R:246]; error items probe follows order of mention 0.69 (48 items) [R:220] | sentence-state kappa 0.19 [R:244]; unasked-role 0.56-0.61 [R:204]; E56 phi-4 JSON exists but summary has no phi-4 row. PARTIAL for CA | question state vs period: asked 0.81-0.98, unasked 0.56-0.61 [R:204]; both role questions from cached sentence tokens 0.97-0.99 [M:266] | probe edit 0.00 both phrasings; oracle 0.97-1.00; ground unchanged 0.88-1.00 [R:246]; scaled probe alpha=10 writes C as figure 0.10 [R:248] | MISSING ("testing them in pretrained models ... is the next step" [Lim:9]) | answer 0.99, invented 1.00 / transfer 0.75, flip 0.99/0.99, embedding 1.00 [R:196]; parse harness 1.00 [R:274] |
| Qwen3-8B | (c) | transfer 0.87 (0.81 second rule, 0.96 test-best) [R:178-182, 197]; slot1/oracle as phi-4; error probe 0.66 (64 items) [R:220] | falsifier kappa 0.07 [R:244]; E56: kappa_c 0.084, CA(P1) 0.463, CA(P2) 0.459, RS 0.97 [E56:7] | asked 0.81-0.98, unasked 0.44-0.50 [R:204]; E56 CAcan 0.914, CAcnv 0.919 | oracle 0.97-1.00/0.99; alpha=10: 0.21-0.24 [R:246-248] | MISSING | answer 0.99, transfer 0.87, invented 0.98/0.66, flip 0.84/0.99, embedding 0.92 [R:197]; E56 conv acc 0.992, transfer 0.985 [E56:7] |
| OLMo-2 13B | (c) | transfer 0.73; error probe 0.81 (1,245 items) [R:220, 198] | PARTIAL: only in kappa range 0.40-0.49 grouped with others [R:307]; no falsifier or CA | unasked 0.12-0.32 (OLMo-2 models) [R:204] | MISSING (falsifier run on phi-4, Qwen3-8B, OLMo-2 7B only [R:244]) | MISSING | answer 0.92, invented 0.79/0.53, flip 0.80/0.85, embedding 0.83 [R:198] |
| OLMo-2 7B | (c) with decomposition "inside its answering layers" [R:222] | transfer 0.20 (0.35 second rule, 0.52 test-best) [R:181]; only 0.21 of correct converse items return figure [R:220] | falsifier kappa 0.06 [R:244]; E56 JSON exists, summary lacks it | ridge/kernel/MLP probes at most 0.51, 0.56 on test set [R:222]; question patch flips 0.37 (layer 16), 0.85 (32) [R:189] | oracle 0.60/0.81; probe and oracle on converse ground 0.69, 0.64; alpha=10 writes C as figure 0.34-0.36 and as ground 0.34 [R:246-248] | MISSING | answer 0.77, invented 0.71/0.41 [R:199]; verify 0.94-0.98 converse; parse 1.00 [R:257, 273] |
| Pythia (7 sizes, 160M-12B) | (b) answers by order of mention | transfer 0.07-0.10; answers 0.41-0.56; test-best 0.40-0.47 [R:216, 183]; Pythia-1.4b names last noun [R:215] | kappa 0.27 (160M) to 0.56-0.58 (6.9B, 12B) [R:307]; avg-input embedding -0.21 to -0.49 [R:305]; E56 pythia-6.9b: kappa_c 0.211, CA(P1) 0.480, CA(P2) 0.476, CA cnv 0.970 [E56:6] | sentence states mark figure on 0.89 (Pythia-1.4b) yet kappa 0.05-0.10 [R:250]; token average transfer 0.00-0.05 [R:216] | MISSING (no slot1/oracle edit on Pythia) | MISSING | acc 0.504 (pythia-6.9b) [E56:6]; parse harness lifts Pythia-1.4B 0.51 to 0.98 [R:271] |
| GPT-2 (large and others) | (b) | transfer 0.07-0.10 [R:216] | kappa 0.44-0.50 (GPT-2 text encoders) [R:307]; "random weights in GPT-2 recover first noun 0.50-0.58" [R:309] | marks figure 0.86 yet kappa 0.05-0.10 [R:250] | MISSING | MISSING | verify 0.46-0.47; parse 0.82 [R:272] |
| Llama-3.1-8B (E56 only, not in paper) | (c)? proposed from meaning-answering | transfer 0.759 [E56:8]. PARTIAL (no patching) | CA(P1) 0.464, CA(P2) 0.455, CAcan 0.907, CAcnv 0.918 [E56:8]; kappa_c 0.172 | PARTIAL: Table 3 CA by layer 5-32 [E56:23-25] | MISSING | MISSING | conv acc 0.863, can f/g 0.87/0.91 [E56:8] |
| Mistral-7B, Qwen2.5-7B | unclear (not summarized) | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING (JSONs exist: e56/mistralai_Mistral-7B-v0.1_s0..2.json, e56/Qwen_Qwen2.5-7B_s0..2.json, but not in summary.txt [E56:1-9]) |
| Eleven text encoders (CLIP, T5, BERT, GPT-2) | (a)/(b) token-average states | caption probe: CLIP-L 0.95 canonical vs 0.08 converse; T5-XXL 0.70-1.00 vs 0.01-0.33; Gemma-2-2B 0.96-1.00 vs 0.00-0.14 [R:148] | kappa GPT-2 0.44-0.50, CLIP-H 0.36, others 0.06-0.26, random -0.11 to 0.15 [R:307] | token-average transfer 0.00-0.05 [R:216] | MISSING | MISSING | converse vs noun-swapped paraphrase 0.02-0.15; nouns 0.89-1.00 [R:211, 216] |

## 4. Vision-language, SCAN, other

| Row | Class | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|---|
| Prismatic VLMs (E48, 5 backbones, Vicuna-1.5 7B) | vision (b), language (c) | moved-canvas kappa -0.15 to -0.06; role accuracy 0.49-0.76; rho = 0.40 [R:52] | PARTIAL: kappa only, no CA | PARTIAL: backbone patch states vs language-model answer | MISSING | MISSING | 0.49-0.76 on both orders [R:52] |
| Qwen2.5-VL-7B, LLaVA-OneVision-7B, SigLIP2, DINOv2-L, CLIP-H (E50, attribute binding) | vision (b), language (c) | kappa -0.469(0.189) Qwen2.5-VL, -0.294(0.119) LLaVA-OV, -0.365(0.212) SigLIP2, -0.353(0.084) DINOv2-L, -0.523(0.044) CLIP-H, -0.965(0.092) random; position control 0.493(0.003) [E50:3-9] | same kappa vs floor -0.74 to -0.53 [R:162] | encoder state vs VLM answer: forced choice 0.997(0.003) Qwen2.5-VL, 0.994(0.008) LLaVA-OV [E50:11-12] | MISSING | MISSING | as B3 |
| SCAN add-jump (E51: plain, TPR role binding, aux recovery loss) | plain (c); TPR (d); aux unclear (supervised recovery) | MISSING | kappa: aux 0.95, TPR 0.35 +/- 0.68, plain -1.5 +/- 2.1 [R:54]; seed-0 sum reference R2 -26 | PARTIAL: encoder-state probe vs behavior (reach 0.00-0.01) [R:54] | MISSING | one new embedding; reach 0.00-0.01 on compositions [R:54] | held-out training commands 0.98-0.99 [R:54] |
| Composable diffusion (sum of concept scores) | (a) | swap leaves latent identical "to the last bit"; place words 0.51 [R:150] | exact sum (arithmetic) [R:150] | N | MISSING | MISSING | 0.51; guidance 3-12 gives left/right 0.36-0.48 [R:150] |
| Random hierarchy model | input only: (a) one-hot string | MISSING | input recovers new symbols at R2 -0.63 to -0.03 vs training symbols up to 0.90 over 144 settings [D:42]. PARTIAL (input only) | PARTIAL (input side) | MISSING | MISSING | MISSING ("trained networks on that grammar remain untested" [Lim:7]) |

## 5. Harnesses (code assigns the roles)

| Row | Class | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|---|
| Parse + lexicon harness | (d) code lexicon over ten training relation phrases | roles by meaning in code; first-mentioned-noun planner role accuracy 0.50, lexicon 1.00 [R:280-281] | N (no state) | nouns copied 0.97-1.00, relation phrase 0.77-0.82 (GPT-2 Large) or 0.99-1.00 [R:257] | MISSING | held-out relation phrases: "falls back on every item" [R:257]. PARTIAL | train 0.98 (Pythia-1.4B), 0.82, 1.00, 1.00, 1.00; new = direct [R:271-275] |
| Verify harness (network assigns) | inherits network binding | PARTIAL: helps only OLMo-2 7B (0.70-0.77 to 0.94-0.98), Pythia/GPT-2 0.37-0.54 [R:257] | N | N | MISSING | MISSING | verify train/new 0.43/0.39 (Pythia-1.4B), 0.95/0.94 (OLMo-2 7B) [R:271-273] |
| GLIGEN planner | (d) | planner = lexicon 0.93, phi-4 0.93, Qwen3-8B 0.92, OLMo-2 7B 0.77, first-mentioned 0.50, Pythia-1.4B 0.51 [R:279-286] | N | PARTIAL | GLIGEN puts first-slot noun in place on 0.94 (on, above), 0.89 (left of) [R:259]; no edit test. PARTIAL | MISSING | canonical 0.89-0.95, converse 0.88-0.94 (lexicon) vs SD 1.5 0.47-0.59 / 0.48-0.53 [R:279-281] |

## 6. PARTS-BACK (V=32 rows; V=8 rows in the same file). Columns: B1 = S3 (role-probe transfer) / S3ans / S2patch; B2 = CA [E55] and ridge kappa S5k; B3 = S5k vs S3; B4 = S2 edit (S2pass); B5 = S1k0 and S4; B6 = W, S1k4

Format L = text, S = scenes, T = streams; S3 is text only. E54 S5k and E55 CA cite the lines shown.

| Row | Class | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|---|
| llama_plain (decoder) L/S/T | (c) | L: S3 0.245, S3ans 0.544, patch 0.332/0.331 [E54:38] | CA 0.507 / 0.418 / 0.474 [E55:17,38,59]; S5k 0.992 / 0.076 / 0.549 | kappa vs transfer: L S5k 0.992 vs S3 0.245 [E54:38] | S2 0.238 / 0.202 / 0.341, S2pass 0.000 [E54:38,48,59] | S1k0 0.551/0.914/0.999; S4drop 0.000, S4add 1.000 (L) | W 1.000; S1k4 0.992 (L) |
| llama_ar (augmentation + recovery loss) | (c) + (d) loss | L: S3 1.000, S3ans 0.003, patch 0.001/0.001 [E54:36] | CA 0.619 / 0.462 / 0.586 [E55:15,36,57]; S5k 0.942 / -0.040 / 0.852 | S3 1.000 yet S3ans 0.003 | S2 0.003 / 0.653 / 0.268, S2pass 0.000 [E54:36,46,57] | S1k0 0.003 (L), 0.893, 0.872 | W 1.000; S1k4 0.895 (L) |
| llama_p (pointer) | (d) pointer output | L: S3 0.459, S3ans 1.000, patch 0.003/0.001 [E54:37] | CA 0.478 / 0.265 / 0.381 [E55:16,37,58]; S5k 0.997 / 0.050 / 0.647 | S3 0.459 vs S5k 0.997 | S2 0.003 / 0.000 / 0.000, S2pass 0.000 [E54:37,47,58] | S1k0 1.000 / 0.999 / 1.000 | W 1.000; S1k4 1.000 (L) |
| t5_plain | (c) encoder-decoder | L: S3 0.372, S3ans 0.043, patch 0.026/0.029 [E54:45] | CA 0.499 / 0.346 / 0.484 [E55:24,44,66]; S5k 0.988 / -0.091 / 0.585 | S3 0.372 vs S5k 0.988 | S2 0.026 / 0.601 / 0.421, S2pass 0.000 [E54:45,54,66] | S1k0 0.045 / 0.914 / 0.998 | W 1.000 (0.999 S) |
| t5_ar | (c) | L: S3 0.966, S3ans 0.003 [E54:43] | CA 0.508 / 0.479 / 0.603 [E55:22,42,64]; S5k 0.812 / -0.274 / 0.510 | | S2 0.001 / 0.697 / 0.644 [E54:43,52,64] | S1k0 0.004 / 0.885 / 0.890 | S1k4 0.936 (L) |
| t5_p (pointer) | (d) | L: S3 0.482, S3ans 1.000 [E54:44] | CA L 0.306, S 0.191, T 0.161 [E55:23,43,65]; S5k 0.998 / 0.099 / 0.799 | | S2 0.001 / 0.008 / 0.000 [E54:44,53,65] | S1k0 1.000 / 0.999 / 1.000 | S1k4 1.000 (L) |
| mamba_plain | unclear: recurrence, no attention | L: S3 0.869, S3ans 0.029, patch 0.013/0.020 [E54:39] | CA 0.498 (L), 0.486 (T) [E55:18,60]; S5k 0.949 / 0.694 (T) | S3 0.869 vs S5k 0.949 | S2 0.023 (L), 0.103 (T), S2pass 0.000 [E54:39,60] | S1k0 0.032 (L), 0.990 (T) | S1k4 0.681 (L) |
| vit_plain (scenes) | (c) | N (S3 text only) | CA 0.313 [E55:45]; S5k 0.061 [E54:55] | S5k 0.061 | S2 0.333, S2pass 0.000 | S1k0 0.899 | S1k4 0.992 |
| vit_sa (slot attention) | (d) | N | CA 0.825 [E55:46]; S5k -0.075 [E54:56] | | S2 0.387, S2pass 0.000 | S1k0 0.911 | S1k4 0.988 |
| r0 lookup ceiling, r1 constructed role codes, r2 learned shared role codes | (d) | S3 1.000, S3held r0 1.000, r1 0.663, r2 0.755 [E54:40-42] | CA r0/r1 1.000, r2 0.997 (L); 0.994 (S); 0.959 (T) [E55:19-21]; S5k nan | | S2 1.000 (L), 0.981 (S), 0.986 (T), S2pass 1.000 [E54:40,49,61] | S1k0 1.000 | W 1.000 |
| Paper summary | | | references CA 0.93-1.00, frontier 0.08-0.83, 33 of 44 below 0.5; rho(CA, edit) = 0.19, kappa -0.09 [R:330] | | no frontier system passes edit; best 0.70 on the weaker criterion [R:324] | new parts 0.87-1.00 (scenes, streams, V=32); fine-tuning lowers old pairings by at most 0.01 [R:324] | |

## 7. Tally of cells (32 rows above counting each table row once; PARTS-BACK families grouped as 5 rows: plain, ar, p, sa, references)

| Column | Filled | Partial | MISSING | N/A |
|---|---|---|---|---|
| B1 binding locus | 18 | 5 | 8 | 1 |
| B2 combination | 22 | 5 | 3 | 2 |
| B3 decomposition locus | 22 | 5 | 3 | 2 |
| B4 one-role edit | 9 | 1 | 21 | 1 |
| B5 capacity / additions | 8 | 2 | 21 | 1 |
| B6 held-out behavior | 27 | 1 | 3 | 1 |

## 8. Class assignment by row family (proposed)

- (a) pooling/sum: text encoders (token average), composable diffusion, pooled embeddings of image encoders (output side), random-hierarchy one-hot input.
- (b) positional binding: Pythia, GPT-2, glyph transformer (column tokens), CLIP/SigLIP/DINOv2 quadrant states, SD 1.5/SDXL (convolutional layout).
- (c) read-time routing: phi-4, Qwen3-8B, OLMo-2 7B/13B, Llama-3.1-8B, Lumina (joint attention), llama/t5/vit PARTS-BACK plain and ar; verify harness inherits the network.
- (d) explicit role structure: glyph role-filler, HRR composers, pointer (p) and slot-attention (sa) PARTS-BACK, references r0-r2, SCAN TPR, parse+lexicon and GLIGEN planner.
- unclear: glyph MLP/CNN (input holds parts), MLP recursive composer, PixArt-Sigma, SANA, Mamba-2, Mistral-7B, Qwen2.5-7B, aux-loss SCAN.

## 9. MISSING cells ranked by cost (cheapest first)

1. Re-aggregate E56 for all 7 models (JSONs for phi-4, OLMo-2 7B, Mistral-7B, Qwen2.5-7B already in experiments/results/e56/, summary.txt lists 3): fills B1/B2/B3/B6 for rows Mistral-7B and Qwen2.5-7B and CA for phi-4, OLMo-2 7B. No GPU; run the existing aggregator.
2. SANA quadrant kappa plus classifier choice (B3, and moved-photograph B1): weights are in the cache (E57 ran it), same pipeline as PixArt/Lumina; one GPU job.
3. B3 for Llama-3.1-8B (period vs question-state transfer): E43 pipeline applied to a model E56 already ran; one GPU job.
4. B4 (slot1 / oracle patch) for OLMo-2 13B, Llama-3.1-8B, Pythia-1.4b, GPT-2 large: the falsifier script exists and runs on cached models [R:244]; one GPU job per model.
5. B2 CA for OLMo-2 13B and the other Pythia sizes: reuse E56 code on cached checkpoints.
6. B1 for the random-hierarchy model and B4/B5 for it: train small networks on the grammar (new, small runs) [Lim:7].
7. B1 and B4 for glyph networks and recursive composers: add a converse relation or a swapped-role evaluation (new data, small training runs).
8. B5 (invented-word vector written into a role, nesting) for pretrained LMs [Lim:9]: new code on existing models.
9. B4 for image encoders and diffusion text states (writing a part into one quadrant / one role and reading the other): new patching code on existing models.
10. B5 for image encoders, diffusion and VLMs (additions without forgetting): needs a training protocol; the most expensive.
