#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e48_dl_%j.out
# E48: download the five matched Prismatic checkpoints (TRI-ML/prismatic-vlms, MIT, not gated) and ungated vicuna config/tokenizer
export HF_HUB_ENABLE_HF_TRANSFER=0
PY=~/flash/miniconda3/envs/chunks/bin/python
$PY - <<'PYEOF'
from huggingface_hub import hf_hub_download, snapshot_download
import timm, torch
for m in ["clip-224px+7b","siglip-224px+7b","dinov2-224px+7b","in1k-224px+7b","dinosiglip-384px-resize-naive+7b"]:
    for f in ["config.json","checkpoints/latest-checkpoint.pt"]:
        p = hf_hub_download("TRI-ML/prismatic-vlms", f"{m}/{f}"); print(p, flush=True)
snapshot_download("lmsys/vicuna-7b-v1.5", allow_patterns=["*.json","tokenizer.model"])
for n in ["vit_large_patch14_clip_224.openai","vit_so400m_patch14_siglip_224","vit_large_patch14_reg4_dinov2.lvd142m","vit_large_patch16_224.augreg_in21k_ft_in1k","vit_so400m_patch14_siglip_384"]:
    timm.create_model(n, pretrained=True, num_classes=0); print(n, flush=True)
print("DONE")
PYEOF
