#!/bin/bash
# Shared data preparation runs once, not independently in 15 GPU jobs.
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/nfs/alili/cs433-nanochat}"
export UV_CACHE_DIR="/nfs/alili/cs433-uv-cache"
uv sync --extra gpu --python 3.12
.venv/bin/python -m scripts.prepare_data --config configs/data/baseline.json --num-workers 8
.venv/bin/python -m scripts.prepare_data --config configs/data/baseline_loss_validation.json --num-workers 8
.venv/bin/python -m scripts.tok_train
.venv/bin/python -m scripts.check_flops --depth 4 --max-seq-len 256
