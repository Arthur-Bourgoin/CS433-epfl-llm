#!/bin/bash
set -euo pipefail
source runs/cluster_environment.sh
INDEX="${SLURM_PROCID:?Use srun}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
exec /nfs/alili/cs433-edu-env/bin/python -m scripts.score_stack_edu \
  --model /nfs/alili/cs433-models/stack-edu-classifier-python \
  --shards 10 --reference-manifest /nfs/alili/nanochat-stage1/data/codeparrot_joint10/manifest.json \
  --database "/vast/alili/cs433-edu/codeparrot10-p8/part-$INDEX.sqlite" \
  --output "results/stack-edu-codeparrot10-p8-part-$INDEX.json" \
  --partition "$INDEX" --partitions 8 --device cuda --dtype float32 \
  --batch-size 16 --threads 8 --wall-seconds 13200
