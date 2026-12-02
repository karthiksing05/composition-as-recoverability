#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 3:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e55_%A_%a.out
# E55 array.  Tasks 0..53: frontier (line i+1 of e55_tasks.txt: fmt arch V seed; retrains the selected E54 configs, then CA).  54..59: refs (V, seed).  60: calibration.
# usage: sbatch --array=0-60%10 e55_ca.sbatch     smoke: sbatch e55_ca.sbatch smoke
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD HF_HUB_OFFLINE=1
PY=~/flash/miniconda3/envs/chunks/bin/python
if [ "$1" == "smoke" ]; then
  $PY e55_ca.py --mode frontier --fmt S --arch llama --V 8 --seed 0 --smoke && $PY e55_ca.py --mode frontier --fmt L --arch t5 --V 8 --seed 0 --smoke && \
  $PY e55_ca.py --mode ref --V 8 --seed 0 --smoke && $PY e55_ca.py --mode calib --smoke
  exit
fi
i=$SLURM_ARRAY_TASK_ID
if [ $i -le 53 ]; then
  read F A V S <<< $(sed -n "$((i+1))p" e55_tasks.txt)
  $PY e55_ca.py --mode frontier --fmt $F --arch $A --V $V --seed $S
elif [ $i -le 59 ]; then
  j=$((i-54)); V=$(( (j/3==0) ? 8 : 32 )); S=$((j%3))
  $PY e55_ca.py --mode ref --V $V --seed $S
else
  $PY e55_ca.py --mode calib
fi
