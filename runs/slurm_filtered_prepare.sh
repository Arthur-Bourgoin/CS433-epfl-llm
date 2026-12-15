#!/bin/bash
# Site orchestration for the reviewed filtered campaign; scientific settings unchanged.
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
DATA=configs/data/stage1_filtered_pretraining.json
case "${1:?Specify fineweb, other, or capacity}" in
  fineweb)
    "$PYTHON" -m scripts.mixture_campaign catalog
    "$PYTHON" -m scripts.prepare_filtered_pretraining --config "$DATA" \
      --alias fineweb_edu2_joint15 --scores /vast/alili/cs433-edu --num-workers 8
    ;;
  other)
    "$PYTHON" -m scripts.prepare_data --config "$DATA" \
      --only finemath_joint64,codeparrot_joint10 --num-workers 8
    ;;
  capacity)
    PROD=/vast/alili/cs433-stage1-filtered/production
    SMOKE=/vast/alili/cs433-stage1-filtered/smoke
    MANIFEST=results/mixture_optimization/stage1_filtered/manifest.json
    SETTINGS=configs/mixtures/stage1_filtered_campaign.json
    SHA=7af80392f58d5d891516692deb631d2c2bbeb4e5590ece2d61f2c354f67d2e01
    "$PYTHON" -m scripts.mixture_campaign prepare --campaign "$PROD" \
      --manifest "$MANIFEST" --manifest-sha256 "$SHA" --settings "$SETTINGS"
    "$PYTHON" -m scripts.mixture_campaign prepare --campaign "$SMOKE" --smoke \
      --manifest "$MANIFEST" --manifest-sha256 "$SHA" --settings "$SETTINGS"
    "$PYTHON" -m scripts.mixture_campaign capacity --campaign "$PROD" \
      --threads 8 --output "$PROD/capacity.json"
    ;;
  *) exit 2 ;;
esac
