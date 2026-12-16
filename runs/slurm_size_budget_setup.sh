#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
"$PYTHON" -m unittest discover -s tests -p test_size_budget.py -v
exec "$PYTHON" runs/size_budget_campaign.py setup
