#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -J e67chk
#SBATCH -o /coc/flash10/ksingara3/compositionality-theory/experiments/results/e67/logs/chk_%j.out
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,oppy,major,clippy,protocol,sky2,zhurong,zima,brainiac,spot,randotron,uniblab,qt-1,samantha,chappie,claptrap,jill,gideon,nestor,bishop,xaea-12,bmo,walle
# pipeline check: every arch x emb x regime once, truncated training (150 steps/phase), small val world; usage: sbatch e67_pipecheck.sbatch [archs]
cd /coc/flash10/ksingara3/compositionality-theory/experiments
PY=~/flash/miniconda3/envs/chunks/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for arch in ${ARCHS:-llama mamba lstm mlp slot}; do for emb in frozen trained; do for reg in plain ewc replay; do
  $PY e67_run.py --arch $arch --emb $emb --regime $reg --cid 0 --seed 0 --world data_final_a1/seed0/val --stage check --max_steps 150 --das_steps 60
done; done; done
