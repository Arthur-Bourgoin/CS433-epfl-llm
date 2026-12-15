#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
export OPENBLAS_NUM_THREADS=1
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
ROOT=/vast/alili/cs433-stage1-filtered/adaptive-round1
"$PYTHON" -m unittest discover -s tests -p test_adaptive_mixture.py -v
"$PYTHON" -c 'from pathlib import Path; import shutil; p=Path("/vast/alili/cs433-stage1-filtered/adaptive-round1"); p.mkdir(exist_ok=True); dst=p/"observations.json"; assert not dst.exists(); shutil.copyfile("/vast/alili/cs433-stage1-filtered/production/observations.json",dst)'
"$PYTHON" -m scripts.fit_mixture_model \
  --observations "$ROOT/observations.json" \
  --campaign-state /vast/alili/cs433-stage1-filtered/production/campaign.json \
  --manifest results/mixture_optimization/stage1_filtered/manifest.json \
  --variance-mode shrink --parent-variance 1.0 --child-variance 1.0 \
  --parent-prior-df 0 --child-prior-df 0 --folds 5 --no-plots --output "$ROOT/fit"
