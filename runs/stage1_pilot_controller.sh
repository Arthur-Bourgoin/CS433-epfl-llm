#!/bin/bash
# Run from the dedicated shared checkout in a persistent login session.
# Only smoke and the explicitly approved production pilot; never approve tranches.
set -euo pipefail
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
wait_completed() {
    local JOB="$1"
    while true; do
        STATE=$(scontrol show job "$JOB" --oneliner | "$PYTHON" -c 'import re,sys; m=re.search(r"JobState=(\S+)",sys.stdin.read()); assert m, "Job no longer in controller history"; print(m[1])')
        case "$STATE" in
          COMPLETED) return;;
          FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL) echo "Prerequisite $JOB ended $STATE"; exit 1;;
          *) sleep 30;;
        esac
    done
}
wait_completed "$1" # data preparation + capacity
wait_completed "$2" # real two-node shared-storage/GPU probe
"$PYTHON" -m scripts.stage1_finalize_storage
"$PYTHON" -m scripts.mixture_campaign prepare
PROD=experiments/campaign_joint_mixture
SMOKE=experiments/campaign_joint_mixture_smoke
"$PYTHON" -m scripts.mixture_campaign prepare --campaign "$SMOKE" --smoke
# User explicitly accepted the maximum catalog CodeParrot build (2.382B BOS tokens).
# Other below-target sources still block and require a separate review.
"$PYTHON" -m scripts.mixture_campaign preflight --campaign "$PROD" --capacities "$PROD/capacity.json" --accept-below-target codeparrot_joint10 --freeze > results/stage1_cluster/preflight-production.json
"$PYTHON" -m scripts.mixture_campaign preflight --campaign "$SMOKE" --capacities "$PROD/capacity.json" --accept-below-target codeparrot_joint10 --freeze > results/stage1_cluster/preflight-smoke.json
"$PYTHON" -m scripts.mixture_campaign set-concurrency 10 --campaign "$PROD"
"$PYTHON" -m scripts.mixture_campaign status --campaign "$PROD" --detail > results/stage1_cluster/status-initial.json
"$PYTHON" -m scripts.mixture_campaign plan --campaign "$SMOKE" --tranche all
"$PYTHON" -m scripts.mixture_campaign launch --campaign "$SMOKE" --tranche all --submit
"$PYTHON" -m scripts.mixture_campaign status --campaign "$SMOKE" --refresh --detail > results/stage1_cluster/status-smoke.json
"$PYTHON" -m scripts.mixture_campaign collect --campaign "$SMOKE"
"$PYTHON" -c 'import json; d=json.load(open("results/stage1_cluster/status-smoke.json")); assert d["counts"]=={"completed":3}, d["counts"]'
"$PYTHON" -m scripts.mixture_campaign plan --tranche production-pilot
"$PYTHON" -m scripts.mixture_campaign launch --tranche production-pilot --submit
"$PYTHON" -m scripts.mixture_campaign status --refresh --detail > results/stage1_cluster/status-production-pilot.json
"$PYTHON" -m scripts.mixture_campaign collect
echo "Pilot scope completed or stopped for review. Mandatory and optional tranches remain unapproved."
