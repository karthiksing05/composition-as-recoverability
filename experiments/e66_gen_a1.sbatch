#!/bin/bash
# usage: sbatch e66_gen_a1.sbatch <seeds> [extra generator flags]   (Amendment 1 data -> results/e66/data_final_a1)
#SBATCH -p overcap -A overcap --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH --gres none -c 2 --mem 16G -t 02:00:00 -J e66gena1 -o results/e66/logs/gen_a1_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=$HOME/flash/miniconda3/envs/chunks/bin/python
SEEDS=$1; shift
timeout 7000 $PY e66_weave_data.py --seeds $SEEDS --val2 --out_root ${OUT_ROOT:-results/e66/data_final_a1} "$@"
