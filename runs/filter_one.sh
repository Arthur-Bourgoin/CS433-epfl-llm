#!/usr/bin/env bash
# Manual single-source runner; for parallel cluster jobs use scripts.submit_filters.
set -euo pipefail
ROOT="$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]}")")")"
cd "$ROOT"
SOURCE="${1:?Usage: bash runs/filter_one.sh <source-name>}"
PYTHON="${PYTHON:-.venv/bin/python}"
CONFIG=$("$PYTHON" -c 'import json,sys; entries=json.load(open("experiments/filter_campaign.json")); matches=[e["config"] for e in entries if e["source"]==sys.argv[1]]; assert len(matches)==1, "Unknown filter source"; print(matches[0])' "$SOURCE")
"$PYTHON" -m scripts.prepare_data --config configs/data/fineweb_filter_candidates.json --only "$SOURCE"
exec "$PYTHON" -m scripts.run_experiment --config "$CONFIG"
