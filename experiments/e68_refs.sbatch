#!/bin/bash
# usage: sbatch e68_refs.sbatch <data_dir> <seed> [systems]
#   pilot check: sbatch e68_refs.sbatch results/e66/data/seed1 1
#   final (only after "go"): sbatch --array=0-4 style or one job per seed with data_final/seed$S
#SBATCH -p overcap -A overcap --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH --gres none -c 2 --mem 48G -t 04:00:00 -J e68refs -o results/e68/logs/refs_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=$HOME/flash/miniconda3/envs/chunks/bin/python
DATA=$1; SEED=$2; SYS=${3:-W0,W1,W2,W3,W3c,W4,W6,Sstar,Snoabs,Sstar-oracle}
timeout 14000 $PY e68_refs.py --data $DATA --seed $SEED --systems $SYS ${OUT:+--out_dir $OUT} ${VAL:+--val $VAL}
