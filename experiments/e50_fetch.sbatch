#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 2:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e50_fetch_%j.out
export HF_HOME=/coc/flash10/ksingara3/.cache/huggingface HF_HUB_CACHE=/coc/flash10/ksingara3/.cache/huggingface/hub
~/flash/miniconda3/envs/chunks/bin/python /coc/flash10/ksingara3/compositionality-theory/experiments/e50_fetch.py
