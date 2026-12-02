#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e57_dl_%j.out
# E57: check gating of SANA (and FLUX), download SANA only if ungated (no license acceptance).
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=/coc/flash10/ksingara3/home_cache/huggingface
PY=~/flash/miniconda3/envs/chunks/bin/python
timeout 3000 $PY - <<'PYEOF'
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
for r in ["black-forest-labs/FLUX.1-schnell", "Efficient-Large-Model/Sana_1600M_1024px_diffusers", "Efficient-Large-Model/Sana_600M_1024px_diffusers"]:
    try:
        i = api.model_info(r); print(r, "gated=", i.gated, "license=", i.card_data.license if i.card_data else None, flush=True)
    except Exception as e:
        print(r, "ERR", repr(e)[:200], flush=True)
r = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
try:
    i = api.model_info(r)
    if not i.gated:
        print([s.rfilename for s in i.siblings][:60])
        p = snapshot_download(r, allow_patterns=["*.json","*.txt","*.model","*.safetensors"], ignore_patterns=["*fp32*"] if False else None); print("DL", p, flush=True)
    else:
        print("SANA gated: skipped")
except Exception as e:
    print("SANA download failed", repr(e)[:300])
print("DONE")
PYEOF
