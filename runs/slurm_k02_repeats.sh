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
export EXPERIMENT_SOURCE_SNAPSHOT=/nfs/alili/cs433-kimi-K02-repeats-source.tar.gz
ID=$(printf 'K02_R%02d' "$((SLURM_ARRAY_TASK_ID + 2))")
exec /nfs/alili/CS433-epfl-llm/.venv/bin/python -m scripts.run_experiment \
    --config "experiments/kimi_k02_repeats/$ID/config.json"
