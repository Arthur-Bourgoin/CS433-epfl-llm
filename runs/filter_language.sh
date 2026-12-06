#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for source in fineweb_lang_085 fineweb_lang_087 fineweb_lang_089 fineweb_lang_091 fineweb_lang_093 fineweb_lang_095 fineweb_lang_097 fineweb_lang_099; do
    bash "runs/${source}.sh"
done
