# E47: recoverability against test-time effects, from logged results only

Registered in `notes/audit/PLAN_R9.md`, section E47 (2026-12-01). No new runs, no new choice of layers, seeds or systems. Built by `experiments/e47_build.py`, which reads every number from the cited line of a logged aggregate by field position. The same table, one row per system and effect, is in `notes/audit/E47_table.csv`; `source` columns give file:line and the key.

Prediction: within a family, systems with higher kappa show the larger test-time effect. Spearman rho is computed within each group of rows that share family, condition and effect measure (n >= 3 needed); a counterexample is a pair with kappa ordered one way and effect the other. Many counterexamples are small gaps (see the values); none is dropped.

70 traced rows. Kappa is the paper's kappa (against the concatenation and sum references) except where stated: language models use role transfer of the question state as the stand-in; recursive composers use the broad-probe R2 of the root state, because no normalized kappa is logged for them; glyph networks per architecture use the paper's formula applied to the logged pool_fresh_1 column and the logged m = 64 references (the pooled mean over cnn, mlp and slot reproduces the paper's 0.73 and 0.83).

## Table

| family | system | condition | kappa | effect measure | effect | kappa source | effect source |
|---|---|---|---|---|---|---|---|
| glyph networks (arch @ V=8, m=64) | cnn | V=8 networks, new glyphs | 0.692 | new decoder R2 on frozen encoder (redec_trained), new glyphs | 0.780 | `experiments/results/agg_r2.txt:191 field pool_fresh_1=0.827; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/audit_redec.out:9 redec_trained col cnn` |
| glyph networks (arch @ V=8, m=64) | mlp | V=8 networks, new glyphs | 0.750 | new decoder R2 on frozen encoder (redec_trained), new glyphs | 0.767 | `experiments/results/agg_r2.txt:195 field pool_fresh_1=0.856; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/audit_redec.out:9 redec_trained col mlp` |
| glyph networks (arch @ V=8, m=64) | slot | V=8 networks, new glyphs | 0.746 | new decoder R2 on frozen encoder (redec_trained), new glyphs | 0.730 | `experiments/results/agg_r2.txt:199 field pool_fresh_1=0.854; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/audit_redec.out:9 redec_trained col slot` |
| glyph networks (arch @ V=8, m=64) | tf | V=8 networks, new glyphs | 0.210 | new decoder R2 on frozen encoder (redec_trained), new glyphs | 0.553 | `experiments/results/agg_r2.txt:203 field pool_fresh_1=0.588; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/audit_redec.out:9 redec_trained col tf` |
| glyph networks (arch @ V=16, m=64) | cnn | k=32 sequential additions | 0.726 | old pairs kept: write minus fine-tune (heldout R2, base e2) | 0.600 | `experiments/results/agg_r2.txt:192 field pool_fresh_1=0.844; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/agg_e15.txt:57 write heldout=0.99; notes/audit/agg_e15.txt:54 finetune heldout=0.39` |
| glyph networks (arch @ V=16, m=64) | cnn | k=32 sequential additions | 0.726 | added glyph rendered in a never-shown role by written vector (role2 R2) | 0.730 | `experiments/results/agg_r2.txt:192 field pool_fresh_1=0.844; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/agg_e15.txt:57 write role2` |
| glyph networks (arch @ V=16, m=64) | mlp | k=32 sequential additions | 0.776 | old pairs kept: write minus fine-tune (heldout R2, base e2) | 0.830 | `experiments/results/agg_r2.txt:196 field pool_fresh_1=0.869; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/agg_e15.txt:61 write heldout=0.99; notes/audit/agg_e15.txt:58 finetune heldout=0.16` |
| glyph networks (arch @ V=16, m=64) | mlp | k=32 sequential additions | 0.776 | added glyph rendered in a never-shown role by written vector (role2 R2) | 0.720 | `experiments/results/agg_r2.txt:196 field pool_fresh_1=0.869; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/agg_e15.txt:61 write role2` |
| glyph networks (arch @ V=16, m=64) | slot | k=32 sequential additions | 0.782 | old pairs kept: write minus fine-tune (heldout R2, base e2) | 1.000 | `experiments/results/agg_r2.txt:200 field pool_fresh_1=0.872; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/agg_e15.txt:65 write heldout=1.0; notes/audit/agg_e15.txt:62 finetune heldout=0.0` |
| glyph networks (arch @ V=16, m=64) | slot | k=32 sequential additions | 0.782 | added glyph rendered in a never-shown role by written vector (role2 R2) | 0.700 | `experiments/results/agg_r2.txt:200 field pool_fresh_1=0.872; experiments/results/agg_r3.txt:265 concat_m64=0.980, :266 sum_m64=0.484` | `notes/audit/agg_e15.txt:65 write role2` |
| glyph networks (V=16 vs V=64 (non-tf pooled)) | V=16 | over, role 1 | 0.762 | code swap: donor rendered in role 1 (ctl_swap_left_donor_r1 R2) | 0.336 | `experiments/results/agg_r4_e2e5.txt:59 kappa (m=64, non-tf, pool readout) V=16` | `experiments/results/agg_r3.txt:132 ctl_swap_left_donor_r1` |
| glyph networks (V=16 vs V=64 (non-tf pooled)) | V=16 | over, role 1 | 0.762 | written vector renders new glyph in new role (newrole_out_net_r1 R2) | 0.233 | `experiments/results/agg_r4_e2e5.txt:59 kappa (m=64, non-tf, pool readout) V=16` | `experiments/results/agg_r3.txt:127 newrole_out_net_r1` |
| glyph networks (V=16 vs V=64 (non-tf pooled)) | V=64 | over, role 1 | 0.826 | code swap: donor rendered in role 1 (ctl_swap_left_donor_r1 R2) | 0.780 | `experiments/results/agg_r4_e2e5.txt:61 kappa (m=64, non-tf, pool readout) V=64` | `experiments/results/agg_r3.txt:132 ctl_swap_left_donor_r1` |
| glyph networks (V=16 vs V=64 (non-tf pooled)) | V=64 | over, role 1 | 0.826 | written vector renders new glyph in new role (newrole_out_net_r1 R2) | 0.812 | `experiments/results/agg_r4_e2e5.txt:61 kappa (m=64, non-tf, pool readout) V=64` | `experiments/results/agg_r3.txt:127 newrole_out_net_r1` |
| recursive composers (RAAM V=16, width x depth cell) | w=64, depth 3 | deeper nesting | 0.980 | decomposer trained with composer (jointfresh) fresh_r2 | 1.000 | `notes/audit/agg_e13b.txt:16 pop_r2 base w=64 depth 3` | `notes/audit/agg_e13b.txt:7 fresh_r2 jointfresh w=64 depth 3` |
| recursive composers (RAAM V=16, width x depth cell) | w=64, depth 4 | deeper nesting | 0.490 | decomposer trained with composer (jointfresh) fresh_r2 | 0.500 | `notes/audit/agg_e13b.txt:16 pop_r2 base w=64 depth 4` | `notes/audit/agg_e13b.txt:7 fresh_r2 jointfresh w=64 depth 4` |
| recursive composers (RAAM V=16, width x depth cell) | w=64, depth 5 | deeper nesting | 0.240 | decomposer trained with composer (jointfresh) fresh_r2 | 0.250 | `notes/audit/agg_e13b.txt:16 pop_r2 base w=64 depth 5` | `notes/audit/agg_e13b.txt:7 fresh_r2 jointfresh w=64 depth 5` |
| recursive composers (RAAM V=16, width x depth cell) | w=256, depth 3 | deeper nesting | 0.980 | decomposer trained with composer (jointfresh) fresh_r2 | 1.000 | `notes/audit/agg_e13b.txt:19 pop_r2 base w=256 depth 3` | `notes/audit/agg_e13b.txt:10 fresh_r2 jointfresh w=256 depth 3` |
| recursive composers (RAAM V=16, width x depth cell) | w=256, depth 4 | deeper nesting | 0.970 | decomposer trained with composer (jointfresh) fresh_r2 | 1.000 | `notes/audit/agg_e13b.txt:19 pop_r2 base w=256 depth 4` | `notes/audit/agg_e13b.txt:10 fresh_r2 jointfresh w=256 depth 4` |
| recursive composers (RAAM V=16, width x depth cell) | w=256, depth 5 | deeper nesting | 0.880 | decomposer trained with composer (jointfresh) fresh_r2 | 0.970 | `notes/audit/agg_e13b.txt:19 pop_r2 base w=256 depth 5` | `notes/audit/agg_e13b.txt:10 fresh_r2 jointfresh w=256 depth 5` |
| image encoders | CLIP-B/32 | fixed to moved photographs | 0.810 | linear matcher role assignment on moved canvases (role_acc, cond rand) | 0.919 | `experiments/results/e34/agg_kappa.csv:2 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:8 role_acc` |
| image encoders | CLIP-B/32 | fixed to moved photographs | 0.810 | kappa quad under moved photographs (cond rand) | 0.244 | `experiments/results/e34/agg_kappa.csv:2 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:8 kappa` |
| image encoders | CLIP-B/32 | caption matching, swapped places | 0.810 | image-text caption choice, swapped places (chance 0.50) | 0.501 | `experiments/results/e34/agg_kappa.csv:2 kappa (G2 quadrant averages, fixed)` | `notes/audit/agg_e17.txt:12 roles mean` |
| image encoders | CLIP-H/14 | fixed to moved photographs | 0.892 | linear matcher role assignment on moved canvases (role_acc, cond rand) | 0.887 | `experiments/results/e34/agg_kappa.csv:14 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:20 role_acc` |
| image encoders | CLIP-H/14 | fixed to moved photographs | 0.892 | kappa quad under moved photographs (cond rand) | 0.242 | `experiments/results/e34/agg_kappa.csv:14 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:20 kappa` |
| image encoders | CLIP-H/14 | caption matching, swapped places | 0.892 | image-text caption choice, swapped places (chance 0.50) | 0.509 | `experiments/results/e34/agg_kappa.csv:14 kappa (G2 quadrant averages, fixed)` | `notes/audit/agg_e17.txt:13 roles mean` |
| image encoders | DINOv2-L | fixed to moved photographs | 0.906 | linear matcher role assignment on moved canvases (role_acc, cond rand) | 0.973 | `experiments/results/e34/agg_kappa.csv:26 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:32 role_acc` |
| image encoders | DINOv2-L | fixed to moved photographs | 0.906 | kappa quad under moved photographs (cond rand) | 0.415 | `experiments/results/e34/agg_kappa.csv:26 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:32 kappa` |
| image encoders | SigLIP | fixed to moved photographs | 0.933 | linear matcher role assignment on moved canvases (role_acc, cond rand) | 0.951 | `experiments/results/e34/agg_kappa.csv:92 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:98 role_acc` |
| image encoders | SigLIP | fixed to moved photographs | 0.933 | kappa quad under moved photographs (cond rand) | 0.449 | `experiments/results/e34/agg_kappa.csv:92 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:98 kappa` |
| image encoders | SigLIP | caption matching, swapped places | 0.933 | image-text caption choice, swapped places (chance 0.50) | 0.507 | `experiments/results/e34/agg_kappa.csv:92 kappa (G2 quadrant averages, fixed)` | `notes/audit/agg_e17.txt:14 roles mean` |
| image encoders | random CLIP-B/32 | fixed to moved photographs | 0.683 | linear matcher role assignment on moved canvases (role_acc, cond rand) | 0.643 | `experiments/results/e34/agg_kappa.csv:58 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:64 role_acc` |
| image encoders | random CLIP-B/32 | fixed to moved photographs | 0.683 | kappa quad under moved photographs (cond rand) | -0.662 | `experiments/results/e34/agg_kappa.csv:58 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:64 kappa` |
| image encoders | random DINOv2-L | fixed to moved photographs | 0.628 | linear matcher role assignment on moved canvases (role_acc, cond rand) | 0.787 | `experiments/results/e34/agg_kappa.csv:70 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:76 role_acc` |
| image encoders | random DINOv2-L | fixed to moved photographs | 0.628 | kappa quad under moved photographs (cond rand) | -0.165 | `experiments/results/e34/agg_kappa.csv:70 kappa (G2 quadrant averages, fixed)` | `experiments/results/e34/agg_kappa.csv:76 kappa` |
| diffusion models | SD 1.5 | denoising classifier vs swapped places | 0.704 | diffusion classifier accuracy, swapped places (mean of above, beside) | 0.491 | `notes/audit/agg_e30_1024.txt:130 kappa trained-own G ALL (quadrant/center code against own part vectors; denoiser features)` | `notes/audit/agg_e30_1024.txt:239-240 roles mean` |
| diffusion models | SD 1.5 | moved photographs (e34 protocol) | 0.730 | linear matcher role assignment on moved canvases (role_acc) | 0.844 | `experiments/results/e34/agg_kappa.csv:82 kappa` | `experiments/results/e34/agg_kappa.csv:87 role_acc` |
| diffusion models | SDXL 512 | denoising classifier vs swapped places | 0.429 | diffusion classifier accuracy, swapped places (mean of above, beside) | 0.500 | `notes/audit/agg_e30_1024.txt:174 kappa trained-own G ALL (quadrant/center code against own part vectors; denoiser features)` | `notes/audit/agg_e30_1024.txt:241-242 roles mean` |
| diffusion models | SDXL 1024 | denoising classifier vs swapped places | 0.662 | diffusion classifier accuracy, swapped places (mean of above, beside) | 0.507 | `notes/audit/agg_e30_1024.txt:202 kappa trained-own G ALL (quadrant/center code against own part vectors; denoiser features)` | `notes/audit/agg_e30_1024.txt:243-244 roles mean` |
| diffusion models | PixArt-S | denoising classifier vs swapped places | 0.750 | diffusion classifier accuracy, swapped places (mean of above, beside) | 0.603 | `notes/audit/agg_e30_1024.txt:86 kappa trained-own G ALL (quadrant/center code against own part vectors; denoiser features)` | `notes/audit/agg_e30_1024.txt:237-238 roles mean` |
| diffusion models | PixArt-S | moved photographs (e34 protocol) | 0.827 | linear matcher role assignment on moved canvases (role_acc) | 0.843 | `experiments/results/e34/agg_kappa.csv:48 kappa` | `experiments/results/e34/agg_kappa.csv:53 role_acc` |
| diffusion models | Lumina | denoising classifier vs swapped places | 0.888 | diffusion classifier accuracy, swapped places (mean of above, beside) | 0.668 | `notes/audit/agg_e30_1024.txt:42 kappa trained-own G ALL (quadrant/center code against own part vectors; denoiser features)` | `notes/audit/agg_e30_1024.txt:233-234 roles mean` |
| diffusion models | Lumina | moved photographs (e34 protocol) | 0.882 | linear matcher role assignment on moved canvases (role_acc) | 0.904 | `experiments/results/e34/agg_kappa.csv:38 kappa` | `experiments/results/e34/agg_kappa.csv:43 role_acc` |
| language models (LMs) | phi-4 | role-question states | 0.977 | paraphrase retrieval: converse nearest of the two-question embedding (roleq pair) | 0.999 | `notes/audit/agg_e11.txt:22 query xfer_role_conv` | `notes/audit/agg_e14.txt:21 roleq pair` |
| language models (LMs) | phi-4 | harness on relation questions | 0.977 | parse-harness repair, training relations: parse minus direct accuracy | 0.013 | `notes/audit/agg_e11.txt:22 query xfer_role_conv` | `experiments/e35/agg_e36.log:68 direct=0.987 parse=1.0` |
| language models (LMs) | phi-4 | layout harness for generation | 0.977 | layout-planner repair: figure in place with planner minus SD 1.5 alone (ALL) | 0.408 | `notes/audit/agg_e11.txt:22 query xfer_role_conv` | `experiments/e35/agg_e37.log:14 ALL=0.93; experiments/e35/agg_e37.log:15 sd15 unplanned ALL=0.522` |
| language models (LMs) | phi-4 | one-role edit | 0.977 | oracle edit: figure becomes C, converse sentences (fig->C) | 0.991 | `notes/audit/agg_e11.txt:22 query xfer_role_conv` | `experiments/results/e43/summary.txt:84 oracle converse fig->C` |
| language models (LMs) | Qwen3-8B | role-question states | 0.874 | paraphrase retrieval: converse nearest of the two-question embedding (roleq pair) | 0.917 | `notes/audit/agg_e11.txt:14 query xfer_role_conv` | `notes/audit/agg_e14.txt:13 roleq pair` |
| language models (LMs) | Qwen3-8B | harness on relation questions | 0.874 | parse-harness repair, training relations: parse minus direct accuracy | 0.014 | `notes/audit/agg_e11.txt:14 query xfer_role_conv` | `experiments/e35/agg_e36.log:23 direct=0.986 parse=1.0` |
| language models (LMs) | Qwen3-8B | layout harness for generation | 0.874 | layout-planner repair: figure in place with planner minus SD 1.5 alone (ALL) | 0.398 | `notes/audit/agg_e11.txt:14 query xfer_role_conv` | `experiments/e35/agg_e37.log:11 ALL=0.92; experiments/e35/agg_e37.log:15 sd15 unplanned ALL=0.522` |
| language models (LMs) | Qwen3-8B | one-role edit | 0.874 | oracle edit: figure becomes C, converse sentences (fig->C) | 0.989 | `notes/audit/agg_e11.txt:14 query xfer_role_conv` | `experiments/results/e43/summary.txt:32 oracle converse fig->C` |
| language models (LMs) | OLMo-2 13B | role-question states | 0.730 | paraphrase retrieval: converse nearest of the two-question embedding (roleq pair) | 0.827 | `notes/audit/agg_e11.txt:6 query xfer_role_conv` | `notes/audit/agg_e14.txt:5 roleq pair` |
| language models (LMs) | OLMo-2 7B | role-question states | 0.198 | paraphrase retrieval: converse nearest of the two-question embedding (roleq pair) | 0.384 | `notes/audit/agg_e11.txt:10 query xfer_role_conv` | `notes/audit/agg_e14.txt:9 roleq pair` |
| language models (LMs) | OLMo-2 7B | harness on relation questions | 0.198 | parse-harness repair, training relations: parse minus direct accuracy | 0.227 | `notes/audit/agg_e11.txt:10 query xfer_role_conv` | `experiments/e35/agg_e36.log:38 direct=0.773 parse=1.0` |
| language models (LMs) | OLMo-2 7B | layout harness for generation | 0.198 | layout-planner repair: figure in place with planner minus SD 1.5 alone (ALL) | 0.248 | `notes/audit/agg_e11.txt:10 query xfer_role_conv` | `experiments/e35/agg_e37.log:12 ALL=0.77; experiments/e35/agg_e37.log:15 sd15 unplanned ALL=0.522` |
| language models (LMs) | OLMo-2 7B | one-role edit | 0.198 | oracle edit: figure becomes C, converse sentences (fig->C) | 0.812 | `notes/audit/agg_e11.txt:10 query xfer_role_conv` | `experiments/results/e43/summary.txt:58 oracle converse fig->C` |
| language models (LMs) | GPT-2 large | role-question states | 0.066 | paraphrase retrieval: converse nearest of the two-question embedding (roleq pair) | 0.001 | `notes/audit/agg_e11.txt:18 query xfer_role_conv` | `notes/audit/agg_e14.txt:17 roleq pair` |
| language models (LMs) | GPT-2 large | harness on relation questions | 0.066 | parse-harness repair, training relations: parse minus direct accuracy | 0.306 | `notes/audit/agg_e11.txt:18 query xfer_role_conv` | `experiments/e35/agg_e36.log:53 direct=0.513 parse=0.819` |
| language models (LMs) | GPT-2 large | layout harness for generation | 0.066 | layout-planner repair: figure in place with planner minus SD 1.5 alone (ALL) | -0.012 | `notes/audit/agg_e11.txt:18 query xfer_role_conv` | `experiments/e35/agg_e37.log:13 ALL=0.51; experiments/e35/agg_e37.log:15 sd15 unplanned ALL=0.522` |
| language models (LMs) | Pythia-1.4b | role-question states | 0.079 | paraphrase retrieval: converse nearest of the two-question embedding (roleq pair) | 0.002 | `notes/audit/agg_e11.txt:26 query xfer_role_conv` | `notes/audit/agg_e14.txt:25 roleq pair` |
| language models (LMs) | Pythia-1.4b | harness on relation questions | 0.079 | parse-harness repair, training relations: parse minus direct accuracy | 0.469 | `notes/audit/agg_e11.txt:26 query xfer_role_conv` | `experiments/e35/agg_e36.log:8 direct=0.514 parse=0.983` |
| language models (LMs) | Pythia-1.4b | layout harness for generation | 0.079 | layout-planner repair: figure in place with planner minus SD 1.5 alone (ALL) | -0.012 | `notes/audit/agg_e11.txt:26 query xfer_role_conv` | `experiments/e35/agg_e37.log:10 ALL=0.51; experiments/e35/agg_e37.log:15 sd15 unplanned ALL=0.522` |
| language models (text encoders) | BERT-base | sentence embeddings | 0.149 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.066 | `experiments/results/agg_r4_e4w.txt:149 kappa` | `notes/audit/agg_e18.txt:46 roles mean` |
| language models (text encoders) | BERT-large | sentence embeddings | 0.063 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.149 | `experiments/results/agg_r4_e4w.txt:150 kappa` | `notes/audit/agg_e18.txt:47 roles mean` |
| language models (text encoders) | CLIP-B/32 text | sentence embeddings | 0.188 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.115 | `experiments/results/agg_r4_e4w.txt:151 kappa` | `notes/audit/agg_e18.txt:48 roles mean` |
| language models (text encoders) | CLIP-H/14 text | sentence embeddings | 0.355 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.122 | `experiments/results/agg_r4_e4w.txt:152 kappa` | `notes/audit/agg_e18.txt:49 roles mean` |
| language models (text encoders) | SD1.5 CLIP-L | sentence embeddings | 0.259 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.104 | `experiments/results/agg_r4_e4w.txt:178 kappa` | `notes/audit/agg_e18.txt:50 roles mean` |
| language models (text encoders) | T5-base | sentence embeddings | 0.212 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.031 | `experiments/results/agg_r4_e4w.txt:179 kappa` | `notes/audit/agg_e18.txt:51 roles mean` |
| language models (text encoders) | T5-large | sentence embeddings | 0.155 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.148 | `experiments/results/agg_r4_e4w.txt:180 kappa` | `notes/audit/agg_e18.txt:52 roles mean` |
| language models (text encoders) | T5-small | sentence embeddings | 0.246 | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 0.021 | `experiments/results/agg_r4_e4w.txt:181 kappa` | `notes/audit/agg_e18.txt:53 roles mean` |

## Ordering by family

| family | pairs of systems | concordant | share concordant | groups |
|---|---|---|---|---|
| glyph networks | 14 | 9 | 0.64 | 5 |
| recursive composers | 15 | 15 | 1.00 | 1 |
| image encoders | 33 | 27 | 0.82 | 3 |
| diffusion models | 13 | 10 | 0.77 | 2 |
| language models | 38 | 29 | 0.76 | 4 |
| language models (text encoders) | 28 | 10 | 0.36 | 1 |

### Per group

| family | condition | effect measure | n | Spearman rho | verdict |
|---|---|---|---|---|---|
| glyph networks | V=8 networks, new glyphs | new decoder R2 on frozen encoder (redec_trained), new glyphs | 4 | 0.40 | 4/6 pairs concordant |
| glyph networks | k=32 sequential additions | old pairs kept: write minus fine-tune (heldout R2, base e2) | 3 | 1.00 | holds |
| glyph networks | k=32 sequential additions | added glyph rendered in a never-shown role by written vector (role2 R2) | 3 | -1.00 | 0/3 pairs concordant |
| glyph networks | over, role 1 | code swap: donor rendered in role 1 (ctl_swap_left_donor_r1 R2) | 2 | n/a (n<3) | holds |
| glyph networks | over, role 1 | written vector renders new glyph in new role (newrole_out_net_r1 R2) | 2 | n/a (n<3) | holds |
| recursive composers | deeper nesting | decomposer trained with composer (jointfresh) fresh_r2 | 6 | 0.95 | holds |
| image encoders | fixed to moved photographs | linear matcher role assignment on moved canvases (role_acc, cond rand) | 6 | 0.83 | 12/15 pairs concordant |
| image encoders | fixed to moved photographs | kappa quad under moved photographs (cond rand) | 6 | 0.89 | 13/15 pairs concordant |
| image encoders | caption matching, swapped places | image-text caption choice, swapped places (chance 0.50) | 3 | 0.50 | 2/3 pairs concordant |
| diffusion models | denoising classifier vs swapped places | diffusion classifier accuracy, swapped places (mean of above, beside) | 5 | 0.70 | 8/10 pairs concordant |
| diffusion models | moved photographs (e34 protocol) | linear matcher role assignment on moved canvases (role_acc) | 3 | 0.50 | 2/3 pairs concordant |
| language models | role-question states | paraphrase retrieval: converse nearest of the two-question embedding (roleq pair) | 6 | 1.00 | holds |
| language models | harness on relation questions | parse-harness repair, training relations: parse minus direct accuracy | 5 | -0.90 | 1/10 pairs concordant |
| language models | layout harness for generation | layout-planner repair: figure in place with planner minus SD 1.5 alone (ALL) | 5 | 0.97 | holds |
| language models | one-role edit | oracle edit: figure becomes C, converse sentences (fig->C) | 3 | 1.00 | holds |
| language models (text encoders) | sentence embeddings | paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean) | 8 | -0.36 | 10/28 pairs concordant |

### Counterexamples (kappa higher, effect lower)

- **glyph networks, V=8 networks, new glyphs, new decoder R2 on frozen encoder (redec_trained), new glyphs**
  - mlp (k=0.75, e=0.77) vs cnn (k=0.69, e=0.78)
  - slot (k=0.75, e=0.73) vs cnn (k=0.69, e=0.78)
- **glyph networks, k=32 sequential additions, added glyph rendered in a never-shown role by written vector (role2 R2)**
  - mlp (k=0.78, e=0.72) vs cnn (k=0.73, e=0.73)
  - slot (k=0.78, e=0.70) vs cnn (k=0.73, e=0.73)
  - slot (k=0.78, e=0.70) vs mlp (k=0.78, e=0.72)
- **image encoders, fixed to moved photographs, linear matcher role assignment on moved canvases (role_acc, cond rand)**
  - CLIP-H/14 (k=0.89, e=0.89) vs CLIP-B/32 (k=0.81, e=0.92)
  - SigLIP (k=0.93, e=0.95) vs DINOv2-L (k=0.91, e=0.97)
  - random CLIP-B/32 (k=0.68, e=0.64) vs random DINOv2-L (k=0.63, e=0.79)
- **image encoders, fixed to moved photographs, kappa quad under moved photographs (cond rand)**
  - CLIP-H/14 (k=0.89, e=0.24) vs CLIP-B/32 (k=0.81, e=0.24)
  - random CLIP-B/32 (k=0.68, e=-0.66) vs random DINOv2-L (k=0.63, e=-0.17)
- **image encoders, caption matching, swapped places, image-text caption choice, swapped places (chance 0.50)**
  - SigLIP (k=0.93, e=0.51) vs CLIP-H/14 (k=0.89, e=0.51)
- **diffusion models, denoising classifier vs swapped places, diffusion classifier accuracy, swapped places (mean of above, beside)**
  - SD 1.5 (k=0.70, e=0.49) vs SDXL 512 (k=0.43, e=0.50)
  - SD 1.5 (k=0.70, e=0.49) vs SDXL 1024 (k=0.66, e=0.51)
- **diffusion models, moved photographs (e34 protocol), linear matcher role assignment on moved canvases (role_acc)**
  - PixArt-S (k=0.83, e=0.84) vs SD 1.5 (k=0.73, e=0.84)
- **language models, harness on relation questions, parse-harness repair, training relations: parse minus direct accuracy**
  - phi-4 (k=0.98, e=0.01) vs Qwen3-8B (k=0.87, e=0.01)
  - phi-4 (k=0.98, e=0.01) vs OLMo-2 7B (k=0.20, e=0.23)
  - phi-4 (k=0.98, e=0.01) vs GPT-2 large (k=0.07, e=0.31)
  - phi-4 (k=0.98, e=0.01) vs Pythia-1.4b (k=0.08, e=0.47)
  - Qwen3-8B (k=0.87, e=0.01) vs OLMo-2 7B (k=0.20, e=0.23)
  - Qwen3-8B (k=0.87, e=0.01) vs GPT-2 large (k=0.07, e=0.31)
  - Qwen3-8B (k=0.87, e=0.01) vs Pythia-1.4b (k=0.08, e=0.47)
  - OLMo-2 7B (k=0.20, e=0.23) vs GPT-2 large (k=0.07, e=0.31)
  - OLMo-2 7B (k=0.20, e=0.23) vs Pythia-1.4b (k=0.08, e=0.47)
- **language models (text encoders), sentence embeddings, paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean)**
  - BERT-base (k=0.15, e=0.07) vs BERT-large (k=0.06, e=0.15)
  - T5-base (k=0.21, e=0.03) vs BERT-base (k=0.15, e=0.07)
  - T5-small (k=0.25, e=0.02) vs BERT-base (k=0.15, e=0.07)
  - CLIP-B/32 text (k=0.19, e=0.12) vs BERT-large (k=0.06, e=0.15)
  - CLIP-H/14 text (k=0.35, e=0.12) vs BERT-large (k=0.06, e=0.15)
  - SD1.5 CLIP-L (k=0.26, e=0.10) vs BERT-large (k=0.06, e=0.15)
  - T5-base (k=0.21, e=0.03) vs BERT-large (k=0.06, e=0.15)
  - T5-large (k=0.15, e=0.15) vs BERT-large (k=0.06, e=0.15)
  - T5-small (k=0.25, e=0.02) vs BERT-large (k=0.06, e=0.15)
  - SD1.5 CLIP-L (k=0.26, e=0.10) vs CLIP-B/32 text (k=0.19, e=0.12)
  - T5-base (k=0.21, e=0.03) vs CLIP-B/32 text (k=0.19, e=0.12)
  - CLIP-B/32 text (k=0.19, e=0.12) vs T5-large (k=0.15, e=0.15)
  - T5-small (k=0.25, e=0.02) vs CLIP-B/32 text (k=0.19, e=0.12)
  - CLIP-H/14 text (k=0.35, e=0.12) vs T5-large (k=0.15, e=0.15)
  - SD1.5 CLIP-L (k=0.26, e=0.10) vs T5-large (k=0.15, e=0.15)
  - T5-base (k=0.21, e=0.03) vs T5-large (k=0.15, e=0.15)
  - T5-small (k=0.25, e=0.02) vs T5-base (k=0.21, e=0.03)
  - T5-small (k=0.25, e=0.02) vs T5-large (k=0.15, e=0.15)

## Reading

- Recursive composers: the effect follows the probe R2 in every cell (rho 0.95; 15/15 pairs), but the probe R2 equals the bound of Proposition depth, so this row set restates the bound; no normalized kappa is logged.
- Language models: higher role transfer goes with larger paraphrase retrieval (15/15), larger oracle one-role edit (3/3, three systems) and larger layout-planner repair (10/10). The parse harness runs the other way (1/10 pairs concordant): its gain is largest where the model's own answers are worst, a ceiling effect, so a repair size is not an independent readout of kappa there.
- Image encoders: moved-photograph matcher accuracy follows quadrant kappa across trained and random weights (12/15), with the three breaks inside 0.03 to 0.08 of kappa; the swapped-place caption score sits at chance for all three encoders, so it does not order them.
- Diffusion models: the transformer denoisers (kappa 0.75, 0.89) classify swapped places above the U-Nets (0.43 to 0.70; at chance); within the U-Nets SD 1.5 has the higher kappa and the lower score, by 0.01 to 0.02. On moved photographs matcher accuracy is 0.84, 0.84, 0.90 for SD 1.5, PixArt, Lumina; PixArt and SD 1.5 tie to 0.001.
- Glyph networks: new-decoder R2 ranks the transformer lowest in both kappa and effect; among cnn, mlp and slot the kappa gaps are 0.00 to 0.06 and the effect gaps 0.01 to 0.05, in the opposite order. Written additions keep old pairs best in the network with the highest kappa (rho 1.0), while the new-role score is nearly flat (0.70 to 0.73) and runs against kappa. Across V=16 and V=64, kappa and both effects rise together (two points).
- Text encoders (a second language-model group): sentence-state kappa does not order paraphrase retrieval (rho -0.36). The effects there are 0.02 to 0.15, near the floor, and kappa is from the e4w selection, effect from e18's own selection.

## UNTRACED (not used)

- Patch flip rates at three quarters of the depth (paper Table lm: phi-4 0.99, Qwen3-8B 0.84, OLMo-2 13B 0.80): no aggregate file; per-seed JSON only (`experiments/results/e21`). Not used.
- Generation, figure in place (paper Table generation; SD 1.5 0.47 to 0.56, PixArt 0.44 to 0.60, Lumina 0.69 to 0.74): detections are scored from images under `experiments/results/e31`, which is not in the repo tree; no logged aggregate found. Not used.
- Matcher on fixed canvases (1.00) is logged at `e34/agg_kappa.csv` role_acc for the fixed condition and is 1.00 (0.9998 for random CLIP-B/32) for every system, so it carries no ordering information and no row uses it.
- U-Net kappa under 1,024 px for SDXL is logged (agg_e30_1024.txt:202); SD 1.5 at 1,024 px is not run. Lumina and PixArt classifier rows use the 1,024 px run (`lumina-1024`, `pixart-1024`), paired with the kappa lines of `lumina` and `pixart`, which the paper states run at 1,024 px (not re-checked in the logs).

