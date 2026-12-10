#!/bin/bash
#SBATCH --partition=champollion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=512G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
ID="${1:-K01}"
if [ "$ID" = "K01" ]; then
    export EXPERIMENT_SOURCE_SNAPSHOT=/nfs/alili/cs433-kimi-K01-source.tar.gz
else
    export EXPERIMENT_SOURCE_SNAPSHOT=/nfs/alili/cs433-kimi-variants-source.tar.gz
fi
exec /nfs/alili/CS433-epfl-llm/.venv/bin/python -m scripts.run_experiment --config "experiments/kimi_training/$ID/config.json"
