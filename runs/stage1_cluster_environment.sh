#!/bin/bash
# Site-only settings; no changes to training, mixtures or scoring.
source runs/cluster_environment.sh
export NANOCHAT_BASE_DIR="${STAGE1_BASE_DIR:-/nfs/alili/nanochat-stage1}"
export SLURM_CUSTOM_ENV_NOFEEDBACK=1
export STAGE1_SCONTROL_ACCOUNTING_FALLBACK=1
export TORCHINDUCTOR_CACHE_DIR="/tmp/cs433-stage1-inductor-${SLURM_JOB_ID:-controller}"
export TRITON_CACHE_DIR="/tmp/cs433-stage1-triton-${SLURM_JOB_ID:-controller}"
