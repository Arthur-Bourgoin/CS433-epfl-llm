#!/bin/bash
set -euo pipefail
source runs/cluster_environment.sh
PYTHON=/nfs/alili/cs433-kimi-env/bin/python
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | /usr/bin/head -n 1)
export VLLM_HOST_IP=$(getent ahostsv4 "$(hostname)" | /usr/bin/head -n 1 | cut -d ' ' -f 1)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export VLLM_CACHE_ROOT="/tmp/kimi-vllm-$SLURM_JOB_ID-$SLURM_NODEID"
export TRITON_CACHE_DIR="/tmp/kimi-triton-$SLURM_JOB_ID-$SLURM_NODEID"
export FLASHINFER_WORKSPACE_BASE="/tmp/kimi-flashinfer-$SLURM_JOB_ID-$SLURM_NODEID"
export FLASHINFER_CACHE_DIR="$FLASHINFER_WORKSPACE_BASE/cache"
export TORCH_EXTENSIONS_DIR="/tmp/kimi-torch-extensions-$SLURM_JOB_ID-$SLURM_NODEID"
export NO_PROXY="${NO_PROXY:-},$HEAD,$VLLM_HOST_IP,127.0.0.1,localhost"
EXTRA=()
if [ "$SLURM_NODEID" -ne 0 ]; then EXTRA+=(--headless); fi
exec /nfs/alili/cs433-kimi-env/bin/vllm serve /vast/SHARED/models/Kimi-K2.5 \
    --served-model-name kimi-local --trust-remote-code --language-model-only \
    --tensor-parallel-size 8 --pipeline-parallel-size 2 --distributed-executor-backend mp \
    --nnodes 2 --node-rank "$SLURM_NODEID" --master-addr "$HEAD" --master-port 29599 \
    --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 \
    --gpu-memory-utilization 0.85 --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --enforce-eager --reasoning-parser kimi_k2 "${EXTRA[@]}"
