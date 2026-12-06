#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for source in fineweb_alpha_090 fineweb_alpha_091 fineweb_alpha_092 fineweb_alpha_093 fineweb_alpha_094 fineweb_alpha_095 fineweb_alpha_096 fineweb_alpha_097 fineweb_alpha_098 fineweb_alpha_099; do
    bash "runs/${source}.sh"
done
