#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
source runs/cluster_environment.sh
export UV_CACHE_DIR=/nfs/alili/cs433-uv-cache
if [ ! -x /nfs/alili/cs433-edu-env/bin/python ]; then
  uv venv --python 3.12 /nfs/alili/cs433-edu-env
fi
uv pip install --python /nfs/alili/cs433-edu-env/bin/python \
  'torch==2.9.1' 'transformers==4.57.6' 'huggingface-hub==0.36.0' 'pyarrow==21.0.0' filelock
export HF_HUB_DISABLE_XET=1
/nfs/alili/cs433-edu-env/bin/python -m scripts.download_edu_classifier \
  --output /nfs/alili/cs433-models/fineweb-edu-classifier --force-download
/nfs/alili/cs433-edu-env/bin/python -m scripts.smoke_edu_classifier \
  --model /nfs/alili/cs433-models/fineweb-edu-classifier \
  --output results/fineweb_edu/cluster_cpu_smoke.json
