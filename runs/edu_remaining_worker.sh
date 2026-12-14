#!/bin/bash
set -euo pipefail
source runs/cluster_environment.sh
INDEX="${SLURM_PROCID:?This worker must be launched by srun}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
exec /nfs/alili/cs433-edu-env/bin/python -m scripts.score_fineweb_edu \
  --model /nfs/alili/cs433-models/fineweb-edu-classifier \
  --start-shard 8 --shards 7 \
  --database "/vast/alili/cs433-edu/remaining7-p8/part-$INDEX.sqlite" \
  --output "results/edu-remaining7-p8-part-$INDEX.json" \
  --partition "$INDEX" --partitions 8 --device cuda --dtype float32 \
  --batch-size 32 --threads 8 --wall-seconds 13200
