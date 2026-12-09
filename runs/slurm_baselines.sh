#!/bin/bash
# One array task = one complete experiment on one eight-A100 node.
# Submit using scripts/submit_baselines.py after data preparation and pilot.
#SBATCH --partition=champollion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=512G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/nfs/alili/cs433-nanochat}"
ID=$(printf 'B%02d' "$((SLURM_ARRAY_TASK_ID + 1))")
exec .venv/bin/python -m scripts.run_experiment --config "experiments/baselines/$ID/config.json"
