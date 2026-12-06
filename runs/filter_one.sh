#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FILTER_SOURCE="${1:?Usage: bash runs/filter_one.sh <source-name>}"
NPROC="${NPROC:-1}"
if ! [[ "$NPROC" =~ ^[1-9][0-9]*$ ]]; then
    echo "NPROC must be a positive integer, got: $NPROC" >&2
    exit 2
fi

TAG="d8_filter_${FILTER_SOURCE}"
SFT_TAG="${TAG}_sft"
RESULT_DIR="results/filters"
mkdir -p "$RESULT_DIR/logs"
exec > >(tee -a "$RESULT_DIR/logs/${FILTER_SOURCE}.log") 2>&1

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv >/dev/null 2>&1 || {
    echo "uv is not installed or not on PATH. Install uv before running this experiment." >&2
    exit 1
}
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

echo "Preparing standard FineWeb, tokenizer source, and baseline SFT sources"
python -m scripts.prepare_data \
    --config configs/data/baseline.json \
    --only fineweb,gsm8k,mbpp,tinygsm,smoltalk

if [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]; then
    python -m scripts.tok_train
else
    echo "Reusing fixed tokenizer at $NANOCHAT_BASE_DIR/tokenizer"
fi

echo "Building filtered source: $FILTER_SOURCE"
python -m scripts.prepare_data \
    --config configs/data/fineweb_filter_candidates.json \
    --only "$FILTER_SOURCE"

if [ "$NPROC" -gt 1 ]; then
    TRAIN_CMD=(torchrun --standalone --nproc_per_node="$NPROC" -m)
    SEP=(--)
else
    TRAIN_CMD=(python -m)
    SEP=()
fi

echo "Starting d8 pretraining: $FILTER_SOURCE"
"${TRAIN_CMD[@]}" scripts.base_train "${SEP[@]}" \
    --depth=8 --max-seq-len=1024 --window-pattern=L \
    --mixture="${FILTER_SOURCE}:1" \
    --num-iterations="${PRETRAIN_STEPS:-1920}" \
    --device-batch-size=32 \
    --model-tag="$TAG" --run="${WANDB_RUN:-dummy}"

echo "Starting baseline SFT: $SFT_TAG"
"${TRAIN_CMD[@]}" scripts.chat_sft "${SEP[@]}" \
    --model-tag="$TAG" --output-tag="$SFT_TAG" \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run="${WANDB_RUN:-dummy}"

echo "Evaluating: $SFT_TAG"
"${TRAIN_CMD[@]}" scripts.evaluate "${SEP[@]}" \
    --model="sft:$SFT_TAG" \
    --output="$RESULT_DIR/${FILTER_SOURCE}.json"

echo "Completed $FILTER_SOURCE; evaluation: $RESULT_DIR/${FILTER_SOURCE}.json"
