#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for source in fineweb_maxlen_02048 fineweb_maxlen_03072 fineweb_maxlen_04096 fineweb_maxlen_05120 fineweb_maxlen_06144 fineweb_maxlen_07168 fineweb_maxlen_08192 fineweb_maxlen_09216 fineweb_maxlen_10240 fineweb_maxlen_11264 fineweb_maxlen_12288 fineweb_maxlen_13312 fineweb_maxlen_14336 fineweb_maxlen_15360 fineweb_maxlen_16384; do
    bash "runs/${source}.sh"
done
