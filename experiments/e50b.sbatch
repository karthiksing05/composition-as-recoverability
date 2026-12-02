#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/slurm/e50b_%x_%j.out
cd /coc/flash10/ksingara3/compositionality-theory/experiments
export HF_HOME=/coc/flash10/ksingara3/.cache/huggingface HF_HUB_CACHE=/coc/flash10/ksingara3/.cache/huggingface/hub HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
FROZEN=$(mktemp -d -p /coc/flash10/ksingara3/compositionality-theory/slurm)
cp e50b.py e50_binding.py e45_occlusion.py e42_moved_controls.py e34_relative_places.py e30_diffusion_photos.py e4_pretrained.py e8_vision.py e17_encoder_behavior.py $FROZEN/
cp -r fonts $FROZEN/
cd $FROZEN
~/flash/miniconda3/envs/chunks/bin/python e50b.py "$@"
cd /; rm -rf $FROZEN
