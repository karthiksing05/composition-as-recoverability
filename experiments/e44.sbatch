#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH --array=0-2
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e44_%A_%a.out
export OMP_NUM_THREADS=8
cd /coc/flash10/ksingara3/compositionality-theory/experiments
FROZEN=$(mktemp -d); cp e2_glyph.py e44_reader_breadth.py $FROZEN/
cd $FROZEN
~/flash/miniconda3/envs/chunks/bin/python e44_reader_breadth.py --archs mlp,cnn,slot --seeds $SLURM_ARRAY_TASK_ID --outdir /coc/flash10/ksingara3/compositionality-theory/experiments/results/e44
