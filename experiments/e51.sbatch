#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e51_%x_%j.out
# usage: sbatch -J name e51.sbatch <kind> <seed> [extra args]
cd /coc/flash10/ksingara3/compositionality-theory/experiments
F=$(mktemp -d -p /coc/flash10/ksingara3/compositionality-theory/slurm); cp e51_scaffold.py $F/
~/flash/miniconda3/envs/chunks/bin/python $F/e51_scaffold.py --kind "$1" --seed "$2" "${@:3}"
