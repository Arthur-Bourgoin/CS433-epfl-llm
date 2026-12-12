#!/bin/bash
#SBATCH --partition=champollion
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -euo pipefail
source runs/stage1_cluster_environment.sh
srun --kill-on-bad-exit=1 /nfs/alili/CS433-epfl-llm/.venv/bin/python -m scripts.stage1_node_probe
