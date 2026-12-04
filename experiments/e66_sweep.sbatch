#!/bin/bash
#SBATCH -p overcap -A overcap --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH --gres none -c 2 --mem 16G -t 01:00:00 -J e66sweep -o results/e66/logs/sweep_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=$HOME/flash/miniconda3/envs/chunks/bin/python
R=results/e66/pilot_sweep
$PY e66_weave_data.py --seeds 0,1                                  # default (writes the full data)
S="--seeds 0,1 --stats_only --no_val"
$PY e66_weave_data.py $S --out_root $R/zipf0.6 --zipf 0.6 --chunk_zipf 0.6
$PY e66_weave_data.py $S --out_root $R/zipf1.3 --zipf 1.3 --chunk_zipf 1.3
$PY e66_weave_data.py $S --out_root $R/small --n_p1 10000 --n_p2 10000 --n_p3_pad 8000
$PY e66_weave_data.py $S --out_root $R/e2p2_0.2 --e2_p2 0.2 --p_false 1.0
$PY e66_weave_data.py $S --out_root $R/pfalse0.6 --p_false 0.6 --p3_sticky 0.7
