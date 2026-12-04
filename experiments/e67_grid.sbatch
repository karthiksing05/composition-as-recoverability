#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:titan_x:1
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -J e67grid
#SBATCH --requeue
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/experiments/results/e67/logs/grid_%A_%a.out
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12,bmo,walle
# One array task = one GPU running P parallel worker processes (small models; the GPU is launch-bound).  Shard id = task*P + p.
# usage: sbatch --array=0-(T-1) --export=ALL,STAGE=selection|scored,P=3,T=T e67_grid.sbatch
# Runs are resumable (finished result JSONs are skipped); do NOT run STAGE=scored before "go".
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=~/flash/miniconda3/envs/chunks/bin/python
P=${P:-3}; T=${T:?}
for p in $(seq 0 $((P-1))); do
  $PY e67_run.py --manifest $STAGE --stage $STAGE --shard $((SLURM_ARRAY_TASK_ID*P+p)) --nshards $((T*P)) &
done
wait
