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
SOURCE=$($PYTHON -c 'import json,os; print(json.load(open("experiments/filter_campaign.json"))[int(os.environ["SLURM_ARRAY_TASK_ID"])]["source"])')
exec "$PYTHON" -m scripts.prepare_data --config configs/data/fineweb_filter_candidates.json --only "$SOURCE" --num-workers 8
