#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e54_s2_%A_%a.out
# stage 2 array: task i runs line i+1 of e54_stage2_tasks.txt.  Resumable (blocks are skipped on re-run; overcap preemption requeues).
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" e54_stage2_tasks.txt)
echo "task $SLURM_ARRAY_TASK_ID: $LINE"
~/flash/miniconda3/envs/chunks/bin/python $LINE
