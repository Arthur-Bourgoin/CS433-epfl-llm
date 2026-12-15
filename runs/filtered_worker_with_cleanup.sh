#!/bin/bash
set -euo pipefail
# System Python without sitecustomize works even when /tmp is initially full.
/usr/bin/python3 -S runs/filtered_cache_cleanup.py
cleanup() {
  /usr/bin/python3 -S runs/filtered_cache_cleanup.py --current-only || true
}
trap cleanup EXIT
"$@"
