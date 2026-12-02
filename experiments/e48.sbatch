#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 8:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e48_%x_%j.out
# usage: sbatch -J name e48.sbatch --system clip-224px --seeds 0+1+2 [--smoke --outdir X --stages kappa+knn+vlm]; sbatch e48.sbatch --agg
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
export PYTHONPATH=/coc/flash10/ksingara3/e48_ext/prismatic-vlms:/coc/flash10/ksingara3/e48_ext/pylibs
FROZEN=$(mktemp -d -p /coc/flash10/ksingara3/e48_ext); cp e48_prismatic.py e48_agg.py e45_occlusion.py e42_moved_controls.py e34_relative_places.py e30_diffusion_photos.py e4_pretrained.py e8_vision.py e17_encoder_behavior.py $FROZEN/
cd $FROZEN
if [ "$1" == "--agg" ]; then
  ~/flash/miniconda3/envs/chunks/bin/python e48_agg.py "${@:2}"
else
  ~/flash/miniconda3/envs/chunks/bin/python e48_prismatic.py "$@"
fi
