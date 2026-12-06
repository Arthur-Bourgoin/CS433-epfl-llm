#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for group in \
    filter_language \
    filter_min_length \
    filter_max_length \
    filter_repetition \
    filter_alpha_frac \
    filter_symbol_frac
do
    bash "runs/${group}.sh"
done
