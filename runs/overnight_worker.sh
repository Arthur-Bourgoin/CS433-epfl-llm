#!/bin/bash
set -euo pipefail
export FILTERED_LOCAL_COMPILE_CACHE=1
# Only caches belonging to this screening's inactive Slurm jobs are eligible.
/usr/bin/python3 -S -c 'import json,os,shutil,subprocess;from pathlib import Path;r=Path("/vast/alili/cs433-overnight-20261215");s=json.loads((r/"screening-workflow.json").read_text());known={str(x["parent_job"]) for x in s["cases"] if x.get("parent_job")};known.update(str(c["job"]) for x in s["cases"] for c in x.get("children",[]) if c.get("job"));active=set(subprocess.check_output(["squeue","-h","-u",str(os.getuid()),"-o","%A"],text=True,timeout=30).split());[(shutil.rmtree(p)) for j in known-active-{os.environ["SLURM_JOB_ID"]} if j.isdecimal() for p in [Path("/tmp")/("cs433-filtered-%s-%s"%(os.getuid(),j))] if p.is_dir() and not p.is_symlink() and p.stat().st_uid==os.getuid()]'
cleanup() {
  /usr/bin/python3 -S -c 'import os,shutil;from pathlib import Path;p=Path("/tmp")/("cs433-filtered-%s-%s"%(os.getuid(),os.environ["SLURM_JOB_ID"]));shutil.rmtree(p,ignore_errors=True)' || true
}
trap cleanup EXIT
/nfs/alili/CS433-epfl-llm/.venv/bin/python runs/overnight_screen.py --worker "$1"
