#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
export OPENBLAS_NUM_THREADS=1
PY=/nfs/alili/CS433-epfl-llm/.venv/bin/python
CAMPAIGN=/vast/alili/cs433-final-autonomous-20261217
"$PY" -m unittest discover -s tests -p test_final_autonomous.py -v
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" init \
  --manifest configs/experiments/final_autonomous.json \
  --base "$NANOCHAT_BASE_DIR" --backup /vast/alili/final-phase-rollback \
  --deadline 2026-12-17T13:23:30+01:00 --limit 15 --partition champollion \
  --gpu-type nvidia_a100-sxm4-80gb --eval-slots 4 --rl-slots 2 \
  --min-free-gib 110 --reserve-minutes 75 --cleanup
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" run --dry-run
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" preflight --protect
