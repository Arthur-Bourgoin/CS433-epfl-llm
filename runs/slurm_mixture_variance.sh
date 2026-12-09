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
export EXPERIMENT_SOURCE_SNAPSHOT=/nfs/alili/cs433-mixture-variance-source.tar.gz
ID=$(printf 'V%02d' "$((SLURM_ARRAY_TASK_ID + 1))")
exec /nfs/alili/CS433-epfl-llm/.venv/bin/python -m scripts.run_experiment --config "experiments/mixture_variance/$ID/config.json"
