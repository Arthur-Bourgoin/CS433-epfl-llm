#!/bin/bash
set -euo pipefail
source runs/stage1_cluster_environment.sh
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
"$PYTHON" -m unittest discover -s tests -p test_filtered_controller_resume.py -v
"$PYTHON" -c 'from mixture_optimization.campaign import Campaign; from mixture_optimization.campaign_inputs import source_identity; c=Campaign("/vast/alili/cs433-stage1-filtered/production"); assert source_identity()==c.state["freeze"]["source"]; print("Frozen source identity unchanged")'
