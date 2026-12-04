#!/bin/bash
#SBATCH -p overcap -A overcap --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH --gres gpu:1 -c 4 --mem 32G -t 00:30:00 -J e66nn -o results/e66/logs/neural_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
nvidia-smi --query-gpu=name,memory.total --format=csv
$HOME/flash/miniconda3/envs/chunks/bin/python e66_neural_timing.py
