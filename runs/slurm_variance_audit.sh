#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
source runs/cluster_environment.sh
exec /nfs/alili/CS433-epfl-llm/.venv/bin/python -m scripts.variance_audit
