#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e49_%x_%j.out
# usage: sbatch -J e49_<tag> --gres=gpu:a40:1 e49.sbatch <model> <seed> [outdir] [extra args...]
cd /coc/flash10/ksingara3/compositionality-theory/experiments
M=$1; S=$2; OUT=${3:-/coc/flash10/ksingara3/compositionality-theory/experiments/results/e49}; shift 3
FROZEN=$(mktemp -d -p /coc/flash10/ksingara3/compositionality-theory/slurm); cp *.py $FROZEN/
export OMP_NUM_THREADS=8 PYTHONPATH=$FROZEN HF_HUB_OFFLINE=1
echo $M $S $OUT "$@"; hostname
timeout 11h ~/flash/miniconda3/envs/chunks/bin/python $FROZEN/e49_das.py --model $M --seed $S --outdir $OUT --e43dir /coc/flash10/ksingara3/compositionality-theory/experiments/results/e43 --e43bdir /coc/flash10/ksingara3/compositionality-theory/experiments/results/e43b "$@"
rm -rf $FROZEN
