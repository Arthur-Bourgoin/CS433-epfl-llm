#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for source in fineweb_minlen_0256 fineweb_minlen_0320 fineweb_minlen_0384 fineweb_minlen_0448 fineweb_minlen_0512 fineweb_minlen_0576 fineweb_minlen_0640 fineweb_minlen_0704 fineweb_minlen_0768; do
    bash "runs/${source}.sh"
done
