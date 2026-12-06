#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for source in fineweb_repeat_001 fineweb_repeat_002 fineweb_repeat_003 fineweb_repeat_004 fineweb_repeat_005 fineweb_repeat_006 fineweb_repeat_007 fineweb_repeat_008 fineweb_repeat_009 fineweb_repeat_010; do
    bash "runs/${source}.sh"
done
