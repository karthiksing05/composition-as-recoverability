#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e54_s2prep_%j.out
# pretrains the shared part encoders for seeds 1 and 2 (seed 0 exists) before the stage-2 array starts
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD
for s in 1 2; do ~/flash/miniconda3/envs/chunks/bin/python e54_train.py --prep --seed $s; done
