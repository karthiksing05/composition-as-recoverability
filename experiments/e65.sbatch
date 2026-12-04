#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 02:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e65_%x_%j.out
# usage: sbatch -J e65_<tag> e65.sbatch <embedder repo> [extra args e.g. --followup]
R=/coc/flash10/ksingara3/compositionality-theory
cd $R/experiments
M=$1; shift
export HF_HUB_OFFLINE=1 HF_HOME=/coc/flash10/ksingara3/home_cache/huggingface
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
timeout 5400 ~/flash/miniconda3/envs/chunks/bin/python e65_embed.py --model $M --outdir $R/experiments/results/e65 "$@"
