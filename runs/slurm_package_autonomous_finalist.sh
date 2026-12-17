#!/bin/bash
#SBATCH --partition=champollion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
PY=/nfs/alili/CS433-epfl-llm/.venv/bin/python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
"$PY" runs/package_autonomous_finalist.py
"$PY" -m scripts.evaluate --submission /vast/alili/cs433-final-autonomous-20261217/handoff-finalist/package \
  --output /vast/alili/cs433-final-autonomous-20261217/handoff-finalist/package-evaluation.json \
  --save-outputs /vast/alili/cs433-final-autonomous-20261217/handoff-finalist/package-outputs.jsonl --batch-size 256
