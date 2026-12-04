#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:10:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e64_score_%j.out
~/flash/miniconda3/envs/chunks/bin/python /coc/flash10/ksingara3/compositionality-theory/experiments/e64_score.py
