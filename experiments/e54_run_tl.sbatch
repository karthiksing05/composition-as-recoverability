#!/bin/bash
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e54_%x_%j.out
# tail-lab smoke runner.  usage: sbatch -J name e54_run_tl.sbatch <script.py> <args...>   (resumable: re-run the same command)
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD
~/flash/miniconda3/envs/chunks/bin/python "$@"
