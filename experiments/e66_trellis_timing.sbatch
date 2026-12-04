#!/bin/bash
#SBATCH -p overcap -A overcap --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH --gres none -c 8 --mem 32G -t 02:30:00 -J e66trel -o results/e66/logs/trellis_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
CC=/coc/flash10/ksingara3/Chunking-Cobweb
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$CC/src:$CC/experiments/v3 TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis/build-trellis-alone
export OMP_NUM_THREADS=8
PY=${PY:-$HOME/flash/miniconda3/envs/chunks/bin/python}
echo "python: $PY"; $PY -V
for w in 11 15; do $PY e66_trellis_timing.py --window $w --data results/e66/data/seed0 --max_seconds 2400; done
