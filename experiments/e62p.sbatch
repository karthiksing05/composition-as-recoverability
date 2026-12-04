#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e62p_%x_%j.out
# usage: sbatch -J e62p_s<seed> e62p.sbatch <seed>
R=/coc/flash10/ksingara3/compositionality-theory
cd $R/experiments
FROZEN=$(mktemp -d -p $R/slurm); cp *.py $FROZEN/
export OMP_NUM_THREADS=8 PYTHONPATH=$FROZEN HF_HUB_OFFLINE=1
hostname
~/flash/miniconda3/envs/chunks/bin/python $FROZEN/e62p_pythia.py --seed $1 --outdir $R/experiments/results/e62
rm -rf $FROZEN
