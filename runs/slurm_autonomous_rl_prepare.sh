#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
PY=/nfs/alili/CS433-epfl-llm/.venv/bin/python
"$PY" -m scripts.prepare_data --rl --num-workers 8
"$PY" -m runs.final_autonomous --root /vast/alili/cs433-final-autonomous-20261217 preflight
