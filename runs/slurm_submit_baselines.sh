#!/bin/bash
# CPU launcher validates all configurations after shared environment preparation.
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -euo pipefail
source runs/cluster_environment.sh
.venv/bin/python -m scripts.check_baseline_campaign
.venv/bin/python -m scripts.submit_baselines --dependency "$1" --max-parallel 15
