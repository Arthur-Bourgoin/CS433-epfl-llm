#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
source runs/cluster_environment.sh
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
"$PYTHON" -m scripts.prepare_data --config configs/data/mixture_variance.json --num-workers 8
"$PYTHON" -m scripts.check_flops --depth 4 --max-seq-len 256
"$PYTHON" -c 'import json; from pathlib import Path; from scripts.run_experiment import plan; from nanochat.datapipe import fingerprints; from nanochat.tokenizer import get_tokenizer; get_tokenizer(); fingerprints(["fineweb","finemath","codeparrot"],"pretrain"); [plan(json.loads(p.read_text())) for p in Path("experiments/mixture_variance").glob("*/config.json")]; print("All 15 plans and shared sources validated")'
