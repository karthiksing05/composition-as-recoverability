#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 03:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH --array=0-2
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e46_%A_%a.out
export OMP_NUM_THREADS=4
cd /coc/flash10/ksingara3/compositionality-theory/experiments
~/flash/miniconda3/envs/chunks/bin/python e46_testtime_reach.py --seeds $SLURM_ARRAY_TASK_ID --outdir results/e46
