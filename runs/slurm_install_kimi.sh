#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
source runs/cluster_environment.sh
export UV_CACHE_DIR=/nfs/alili/cs433-uv-cache
uv venv --python 3.12 /nfs/alili/cs433-kimi-env
uv pip install --python /nfs/alili/cs433-kimi-env/bin/python 'vllm==0.35.0' 'pyarrow>=21' 'httpx>=0.28'
/nfs/alili/cs433-kimi-env/bin/python -c 'import vllm; print("vLLM",vllm.__version__)'
# CLI initialization detects the execution device: validate it on the GPU pilot.
/nfs/alili/cs433-kimi-env/bin/python -c 'from importlib.metadata import version; print("torch",version("torch")); print("compressed-tensors",version("compressed-tensors"))'
