#!/bin/bash
#SBATCH --partition=champollion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=512G
#SBATCH --exclusive
#SBATCH --time=01:00:00
set -euo pipefail
source runs/cluster_environment.sh
export EXPERIMENT_SOURCE_SNAPSHOT=/nfs/alili/cs433-arthur-variance-source.tar.gz
# Same environment and shared cache policy as historical SFT.
export TORCHINDUCTOR_CACHE_DIR="$NANOCHAT_BASE_DIR/compile_cache/$SLURM_JOB_ID"
KIND="$1"
if [ "$KIND" = "inference" ]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
fi
INDEX="${SLURM_ARRAY_TASK_ID:-0}"
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
CONFIG=$("$PYTHON" -c 'import json,sys; p=json.load(open("experiments/variance_decomposition/plan.json")); print(p["entries"][sys.argv[1]][int(sys.argv[2])])' "$KIND" "$INDEX")
exec "$PYTHON" -m scripts.variance_run --config "$CONFIG"
