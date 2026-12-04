#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e62_%x_%j.out
# usage: sbatch -J e62_<tag> e62.sbatch <model> <seeds, e.g. 0+1+2> [outdir] [--small]
cd /coc/flash10/ksingara3/compositionality-theory/experiments
M=$1; SEEDS=${2:-0+1+2}; OUT=${3:-/coc/flash10/ksingara3/compositionality-theory/experiments/results/e62}; EXTRA=$4
FROZEN=$(mktemp -d); cp *.py $FROZEN/
export OMP_NUM_THREADS=8 PYTHONPATH=$FROZEN HF_HUB_OFFLINE=1
echo $M $SEEDS $OUT; hostname
for S in ${SEEDS//+/ }; do ~/flash/miniconda3/envs/chunks/bin/python $FROZEN/e43_falsifier.py --models $M --seeds $S --outdir $OUT $EXTRA; done
