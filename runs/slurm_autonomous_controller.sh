#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
export FILTERED_LOCAL_COMPILE_CACHE=1
export OPENBLAS_NUM_THREADS=1
PY=/nfs/alili/CS433-epfl-llm/.venv/bin/python
ROOT=/vast/alili/cs433-final-autonomous-20261217
start=$SECONDS
failures=0
while (( SECONDS - start < 10500 )); do
  if "$PY" runs/autonomous_site_controller.py --root "$ROOT" run --once; then
    failures=0
  else
    failures=$((failures+1))
    # Persistent submission intents are reconciled by the official controller.
    # Bounded retries handle transient SSH-independent filesystem/Slurm faults.
    if (( failures >= 3 )); then exit 1; fi
  fi
  if "$PY" -c 'from datetime import datetime; raise SystemExit(0 if datetime.now().astimezone() >= datetime.fromisoformat("2026-12-17T13:23:30+01:00") else 1)'; then
    "$PY" -m runs.final_autonomous --root "$ROOT" status
    exit 0
  fi
  sleep 45
done
sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
  --chdir=/nfs/alili/CS433-final-autonomous --job-name=final_auto_controller \
  --output="$ROOT/logs/controller-%j.log" runs/slurm_autonomous_controller.sh
