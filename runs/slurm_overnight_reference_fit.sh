#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
set -euo pipefail
# Analysis only, on compatible reference-collection observations. No Task D.
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
export OPENBLAS_NUM_THREADS=1
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
ROOT=/vast/alili/cs433-overnight-20261215
"$PYTHON" -m scripts.fit_mixture_model \
  --observations /vast/alili/cs433-stage1-filtered/production/observations.json \
  --campaign-state /vast/alili/cs433-stage1-filtered/production/campaign.json \
  --manifest results/mixture_optimization/stage1_filtered/manifest.json \
  --variance-mode shrink --parent-variance 1.0 --child-variance 1.0 \
  --parent-prior-df 0 --child-prior-df 0 --folds 5 --no-plots \
  --output "$ROOT/reference-collection-fit"
