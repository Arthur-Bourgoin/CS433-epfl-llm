#!/bin/bash
#SBATCH --partition=champollion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=512G
#SBATCH --time=01:00:00
set -euo pipefail
source runs/cluster_environment.sh
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/nfs/alili/cs433-nanochat}"
export TORCHINDUCTOR_CACHE_DIR="$NANOCHAT_BASE_DIR/compile_cache/$SLURM_JOB_ID"
exec .venv/bin/python -m scripts.pilot_baselines
