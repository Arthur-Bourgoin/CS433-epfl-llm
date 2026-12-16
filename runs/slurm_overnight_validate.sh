#!/bin/bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
unset EXPERIMENT_SOURCE_SNAPSHOT
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
"$PYTHON" -m unittest discover -s tests -p test_overnight_screen.py -v
"$PYTHON" -c 'import json,tempfile,shutil;from pathlib import Path;import runs.overnight_decision as d;original=d.ROOT
with tempfile.TemporaryDirectory() as tmp:
 d.ROOT=Path(tmp)
 for name in ["panel.json","grid-backlog.json"]:shutil.copyfile(original/name,d.ROOT/name)
 d.design(d.REF,{"diagnostic_only":True});result=json.loads((d.ROOT/"campaign3-design.json").read_text());assert len(result["cases"])==35;assert all(len(r["q_plan"])==40 for r in result["cases"]);assert len(result["common_panel"])==20;print("Isolated 35-point/40-SFT grid verified; no production dataset frozen")'
"$PYTHON" -c 'import json,copy;from runs.overnight_screen import *; c=Campaign(PROD);p=json.loads((ROOT/"panel.json").read_text());r=matrix()[0];assert setup_case(r,c,p);assert r["parent_reused"];cfg=runner_config(r["recipe"],r["settings"],{"q":p["recipes"][0]["q"]},"sft","overnight-validation",parent_attempt=r["parent_tag"]);ck=load_completed(BASE,cfg["checkpoint"],r["tokenizer"],8);v=plan(cfg,ck);assert v["planned_compute"]["total_flops"]<=3e18;print("Reference parent and exact SFT recipe validated")'
