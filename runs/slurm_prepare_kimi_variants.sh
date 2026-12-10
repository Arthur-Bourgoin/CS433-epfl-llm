#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
"$PYTHON" -m scripts.prepare_kimi_variants
"$PYTHON" -m scripts.prepare_data --config configs/data/kimi_variants.json --num-workers 8
