#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
source runs/cluster_environment.sh
exec /nfs/alili/CS433-epfl-llm/.venv/bin/python -m scripts.variance_launch_after_pilot
