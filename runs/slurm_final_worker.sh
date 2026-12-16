#!/bin/bash
set -euo pipefail
# Submitted directly to sbatch: Slurm spools a stable copy of this shell script.
cleanup() {
  /usr/bin/python3 -S -c 'import os,shutil;from pathlib import Path;p=Path("/tmp")/("cs433-filtered-%s-%s"%(os.getuid(),os.environ["SLURM_JOB_ID"]));shutil.rmtree(p,ignore_errors=True)' || true
}
trap cleanup EXIT
export FILTERED_LOCAL_COMPILE_CACHE=1
/nfs/alili/CS433-epfl-llm/.venv/bin/python runs/final_campaign.py worker --directory "$1"
