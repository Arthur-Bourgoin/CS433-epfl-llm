#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
export FILTERED_LOCAL_COMPILE_CACHE=1
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
"$PYTHON" -m unittest discover -s tests -p test_filtered_controller_resume.py -v
"$PYTHON" -c 'from mixture_optimization.campaign import Campaign; from mixture_optimization.campaign_inputs import source_identity; c=Campaign("/vast/alili/cs433-stage1-filtered/production"); assert source_identity()==c.state["freeze"]["source"]; print("Frozen scientific source unchanged")'
exec "$PYTHON" runs/retry_filtered_disk_failures.py
