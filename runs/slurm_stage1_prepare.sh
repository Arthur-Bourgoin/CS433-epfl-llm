#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/stage1_cluster_environment.sh
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
case "$1" in
  fineweb_joint8|finemath_joint34|codeparrot_joint10)
    "$PYTHON" -m scripts.prepare_data --config configs/data/mixture_campaign_pretraining.json --only "$1" --num-workers 8
    ;;
  sft)
    "$PYTHON" -m scripts.prepare_data --config configs/data/sft_full.json --only gsm8k,tinygsm,metamathqa,mbpp --num-workers 8
    "$PYTHON" -m scripts.prepare_data --config configs/data/sft_filtered.json --only magicoder_filtered,smoltalk_filtered --num-workers 8
    "$PYTHON" -m scripts.compute_sft_token_masses --only gsm8k,tinygsm,metamathqa,mbpp,magicoder_filtered,smoltalk_filtered --max-seq-len 1024
    ;;
  capacity)
    "$PYTHON" -m scripts.mixture_campaign prepare
    "$PYTHON" -m scripts.mixture_campaign capacity --threads 8 --output experiments/campaign_joint_mixture/capacity.json
    ;;
  code-capacity)
    "$PYTHON" -m scripts.mixture_campaign prepare
    "$PYTHON" -m scripts.mixture_campaign capacity --aliases codeparrot_joint10 --threads 8 --output results/stage1_cluster/codeparrot-capacity.json
    ;;
  *) exit 2;;
esac
