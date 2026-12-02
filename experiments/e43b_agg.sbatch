#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e43b_agg_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
~/flash/miniconda3/envs/chunks/bin/python e43b_agg.py ${1:-results/e43b} results/e43
