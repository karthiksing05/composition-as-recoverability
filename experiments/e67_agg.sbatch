#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:titan_x:1
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J e67agg
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/experiments/results/e67/logs/agg_%j.out
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12,bmo,walle
# usage: sbatch --export=ALL,STAGE=scored e67_agg.sbatch  (tables_<stage>.md/json + e68-schema export)
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=~/flash/miniconda3/envs/chunks/bin/python
$PY e67_agg.py --stage ${STAGE:-check} && $PY e67_agg.py --stage ${STAGE:-check} --export
