#!/bin/bash
# CPU-only controller; training remains in separate eight-GPU Slurm jobs.
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
export FILTERED_LOCAL_COMPILE_CACHE=1
exec /nfs/alili/CS433-epfl-llm/.venv/bin/python runs/filtered_controller_resume.py
