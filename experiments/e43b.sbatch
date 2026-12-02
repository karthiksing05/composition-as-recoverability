#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e43b_%x_%j.out
# usage: sbatch -J e43b_<tag> --gres=gpu:l40s:1 e43b.sbatch <model> <seed> <mode a|b> [outdir] [--small]
cd /coc/flash10/ksingara3/compositionality-theory/experiments
M=$1; S=$2; MODE=$3; OUT=${4:-/coc/flash10/ksingara3/compositionality-theory/experiments/results/e43b}; EXTRA=$5
FROZEN=$(mktemp -d); cp *.py $FROZEN/
export OMP_NUM_THREADS=8 PYTHONPATH=$FROZEN HF_HUB_OFFLINE=1
echo $M $S $MODE $OUT; hostname
~/flash/miniconda3/envs/chunks/bin/python $FROZEN/e43b_sweep.py --model $M --seed $S --mode $MODE --outdir $OUT --e43dir /coc/flash10/ksingara3/compositionality-theory/experiments/results/e43 $EXTRA
