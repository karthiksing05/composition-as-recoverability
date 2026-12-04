#!/bin/bash
#SBATCH -p overcap -A overcap --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH --gres none -c 2 --mem 32G -t 02:00:00 -J e66genF -o results/e66/logs/genfinal_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=$HOME/flash/miniconda3/envs/chunks/bin/python
$PY e66_weave_data.py --seeds 0,1,2,3,4 --out_root results/e66/data_final
