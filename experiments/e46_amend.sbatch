#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH --array=0-5
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e46a_%A_%a.out
# task 0-2: new arms, seed = id; task 3-5: T5 for the original arms, seed = id-3
export OMP_NUM_THREADS=4
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=~/flash/miniconda3/envs/chunks/bin/python
if [ $SLURM_ARRAY_TASK_ID -lt 3 ]; then
  $PY e46_testtime_reach.py --types rotg0.5_m64,rotg1_m64,rotg2_m64,rotg4_m64,penl0.1_m64,penl1_m64 --seeds $SLURM_ARRAY_TASK_ID --outdir results/e46_amend
else
  $PY e46_testtime_reach.py --t5only --seeds $((SLURM_ARRAY_TASK_ID-3)) --outdir results/e46_amend
fi
