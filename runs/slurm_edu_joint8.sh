#!/bin/bash
# One independent classifier per GPU, fixed hash partitions for safe resumption.
#SBATCH --partition=champollion
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
srun --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 \
  --output="results/edu-joint8-$SLURM_JOB_ID-%t.log" bash runs/edu_score_worker.sh
