#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e65b_%x_%j.out
# usage: sbatch -J e60_<tag> e60.sbatch <model> <seeds e.g. 0+1+2> [extra args e.g. --small]
R=/coc/flash10/ksingara3/compositionality-theory
cd $R/experiments
M=$1; SEEDS=${2:-0+1+2}; shift 2
FROZEN=$(mktemp -d -p $R/slurm); cp *.py $FROZEN/
export OMP_NUM_THREADS=8 PYTHONPATH=$FROZEN HF_HUB_OFFLINE=1 HF_HOME=/coc/flash10/ksingara3/home_cache/huggingface
case "$M" in *t5*) export HF_HUB_CACHE=/coc/flash10/ksingara3/.cache/huggingface/hub;; esac
echo $M $SEEDS "$@"; hostname
for S in ${SEEDS//+/ }; do
  timeout 11h ~/flash/miniconda3/envs/chunks/bin/python $FROZEN/e60_lm_arch.py --model $M --seed $S --outdir $R/experiments/results/e60 "$@"
done
rm -rf $FROZEN
