#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e61_%x_%j.out
# usage: sbatch -J name e61.sbatch <script.py> <args>   (e61_sana.py | agg_e30.py | agg_e34.py | e61_summary.py)
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
mkdir -p results/e61 e61_frozen
FROZEN=$(mktemp -d -p /coc/flash10/ksingara3/compositionality-theory/experiments/e61_frozen)
cp e61_sana.py e61_summary.py e35_dit.py e30_diffusion_photos.py e34_relative_places.py e4_pretrained.py e8_vision.py e17_encoder_behavior.py agg_e30.py agg_e34.py $FROZEN/
cd $FROZEN
~/flash/miniconda3/envs/chunks/bin/python "$@"
