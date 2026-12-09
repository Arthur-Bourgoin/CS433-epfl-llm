#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
exec /nfs/alili/CS433-epfl-llm/.venv/bin/python -m scripts.audit_combined_filters --workers 14 "$@"
