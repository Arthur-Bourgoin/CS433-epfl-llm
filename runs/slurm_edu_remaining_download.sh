#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
source runs/cluster_environment.sh
/nfs/alili/cs433-edu-env/bin/python -m scripts.download_fineweb_remaining
