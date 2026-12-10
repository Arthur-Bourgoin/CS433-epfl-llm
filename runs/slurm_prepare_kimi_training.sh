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
"$PYTHON" -m scripts.prepare_kimi_training
"$PYTHON" -m scripts.prepare_data --config configs/data/kimi_selected.json --num-workers 8
"$PYTHON" -c 'from nanochat.datapipe import read_manifest; m=read_manifest("fineweb_kimi_704_2048","pretrain"); print("Selected source:",m["counts"],"train_chars:",m["train_chars"],"fingerprint:",m["fingerprint"])'
