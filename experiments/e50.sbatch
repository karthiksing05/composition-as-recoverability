#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e50_%x_%j.out
# usage: sbatch -J name e50.sbatch --system clip-h14-img --seeds 0+1+2 [--smoke --outdir X --examples] ; sbatch e50.sbatch --agg
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export HF_HOME=/coc/flash10/ksingara3/.cache/huggingface HF_HUB_CACHE=/coc/flash10/ksingara3/.cache/huggingface/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
FROZEN=$(mktemp -d -p /coc/flash10/ksingara3/compositionality-theory/slurm)
cp e50_binding.py e50_agg.py e45_occlusion.py e42_moved_controls.py e34_relative_places.py e30_diffusion_photos.py e4_pretrained.py e8_vision.py e17_encoder_behavior.py $FROZEN/
cp -r fonts $FROZEN/
cd $FROZEN
if [ "$1" == "--agg" ]; then
  ~/flash/miniconda3/envs/chunks/bin/python e50_agg.py "${@:2}"
else
  ~/flash/miniconda3/envs/chunks/bin/python e50_binding.py "$@"
fi
cd /; rm -rf $FROZEN
