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
"$PYTHON" -m scripts.propose_mixture_batch generate \
  --campaign /vast/alili/cs433-stage1-filtered/production \
  --observations "$ROOT/observations.json" --model "$ROOT/fit/model.json" \
  --diagnostics "$ROOT/fit/diagnostics.json" --round 1 --output "$ROOT/batch" \
  --new-parents 4 --children-per-parent 3 --reused-children 32 \
  --sft-confirmations 8 --parent-confirmations 2 --children-per-confirmation 2 \
  --confirmation-source observed --methods 0.25 0.25 0.50 --max-flops 2.2e19
"$PYTHON" -m scripts.propose_mixture_batch verify \
  --campaign /vast/alili/cs433-stage1-filtered/production \
  --observations "$ROOT/observations.json" --model "$ROOT/fit/model.json" \
  --diagnostics "$ROOT/fit/diagnostics.json" --output "$ROOT/batch"
