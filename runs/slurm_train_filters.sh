#!/bin/bash
#SBATCH --partition=champollion,jakku
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --constraint=a100sxm4|h100sxm5
#SBATCH --exclude=g100n042
#SBATCH --mem=512G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
export EXPERIMENT_SOURCE_SNAPSHOT="${EXPERIMENT_SOURCE_SNAPSHOT:-/nfs/alili/cs433-rayane-filtering-source.tar.gz}"
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
CAMPAIGN="${1:-experiments/filter_campaign.json}"
CONFIG=$($PYTHON -c 'import json,os,sys; print(json.load(open(sys.argv[1]))[int(os.environ["SLURM_ARRAY_TASK_ID"])]["config"])' "$CAMPAIGN")
exec "$PYTHON" -m scripts.run_experiment --config "$CONFIG"
