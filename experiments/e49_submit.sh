#!/bin/bash
# submits the 15 E49 production jobs (5 models x 3 seeds) on overcap
cd /coc/flash10/ksingara3/compositionality-theory/experiments
for M in gpt2-large EleutherAI/pythia-1.4b Qwen/Qwen3-8B allenai/OLMo-2-1124-7B microsoft/phi-4; do
  MB=4; [ "$M" = microsoft/phi-4 ] && MB=2; [ "$M" = gpt2-large ] && MB=8; [ "$M" = EleutherAI/pythia-1.4b ] && MB=8
  for S in 0 1 2; do
    sbatch -J e49_$(basename $M)_$S --gres=gpu:a40:1 e49.sbatch $M $S /coc/flash10/ksingara3/compositionality-theory/experiments/results/e49 --ntr 120 --nva 30 --nte 120 --epochs 3 --mb $MB --lr 0.2
  done
done
