#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for source in fineweb_symbols_001 fineweb_symbols_002 fineweb_symbols_003 fineweb_symbols_004 fineweb_symbols_005 fineweb_symbols_006 fineweb_symbols_007 fineweb_symbols_008 fineweb_symbols_009 fineweb_symbols_010; do
    bash "runs/${source}.sh"
done
