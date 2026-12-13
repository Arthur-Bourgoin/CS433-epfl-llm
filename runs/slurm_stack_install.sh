#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
source runs/cluster_environment.sh
export HF_HUB_DISABLE_XET=1
PYTHON=/nfs/alili/cs433-edu-env/bin/python
"$PYTHON" -m scripts.download_stack_classifier --output /nfs/alili/cs433-models/stack-edu-classifier-python
"$PYTHON" -m scripts.smoke_stack_classifier --model /nfs/alili/cs433-models/stack-edu-classifier-python \
  --output results/stack_edu_cpu_smoke.json
