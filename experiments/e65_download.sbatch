#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 02:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e65_dl_%j.out
export HF_HOME=/coc/flash10/ksingara3/home_cache/huggingface
unset HF_HUB_OFFLINE
hostname
timeout 6600 ~/flash/miniconda3/envs/chunks/bin/python /coc/flash10/ksingara3/compositionality-theory/experiments/e65_download.py
