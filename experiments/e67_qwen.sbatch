#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -J e67qwen
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/experiments/results/e67/logs/qwen_%j.out
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12,bmo,walle
# 7B bf16 needs a 40GB+ card (a40).  usage: sbatch --export=ALL,WORLDS="data_final_a1/seed0/val" e67_qwen.sbatch ; scored: WORLDS="data_final_a1/seed0 ... seed4" only after go
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export HF_HOME=/coc/flash10/ksingara3/home_cache/huggingface HF_HUB_OFFLINE=1
i=0
for w in $WORLDS; do ~/flash/miniconda3/envs/chunks/bin/python e67_qwen.py --world $w --seed $i --tag "${TAG:-}"; i=$((i+1)); done
