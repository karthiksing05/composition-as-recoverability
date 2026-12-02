#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e54_%x_%j.out
# frontier smoke (stage1f): one config (nconf 1), plain variant, V=8, scale 0.1, seed 0.  usage: sbatch -J name e54_frsmoke.sbatch <arch> "<fmts>"
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD
for f in $2; do
  ~/flash/miniconda3/envs/chunks/bin/python e54_train.py --fmt $f --arch $1 --V 8 --scale 0.1 --seed 0 --nconf 1 --variants plain --stage stage1f
done
