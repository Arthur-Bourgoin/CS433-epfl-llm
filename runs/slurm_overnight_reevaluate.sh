#!/bin/bash
#SBATCH --partition=champollion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --exclusive
#SBATCH --time=00:20:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
export FILTERED_LOCAL_COMPILE_CACHE=1
/nfs/alili/CS433-epfl-llm/.venv/bin/python runs/overnight_reevaluate.py "$1"
