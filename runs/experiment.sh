#!/bin/bash
# Official recipe replay from a fresh NANOCHAT_BASE_DIR.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
NPROC="${NPROC:-8}"
case "$NPROC" in
  1|2|4|8) ;;
  *) echo 'NPROC must be 1, 2, 4, or 8. Use 8 for the reference topology.' >&2; exit 2 ;;
esac
DRY_RUN=0
case "${1:-}" in
  --dry-run) DRY_RUN=1 ;;
  "") ;;
  *) echo 'Usage: bash runs/experiment.sh [--dry-run]' >&2; exit 2 ;;
esac
step() {
  printf ' %q' "$@"
  printf '\n'
  if (( ! DRY_RUN )); then "$@"; fi
}
if (( DRY_RUN )); then
  NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/example/fresh-replay-root}"
else
  : "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to an empty replay directory outside the repository.}"
  mkdir -p -- "$NANOCHAT_BASE_DIR"
  NANOCHAT_BASE_DIR="$(cd -- "$NANOCHAT_BASE_DIR" && pwd -P)"
  if [[ -n "$(find "$NANOCHAT_BASE_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Use a fresh, empty replay root: $NANOCHAT_BASE_DIR" >&2
    exit 2
  fi
fi
export NANOCHAT_BASE_DIR
OUT="${SUBMISSION_OUT:-$NANOCHAT_BASE_DIR/submission-replay}"
if [[ -e "$OUT" || -L "$OUT" ]]; then
  echo "Use a new reproduction package path: $OUT" >&2
  exit 2
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NANOCHAT_DTYPE=bfloat16
step uv sync --locked --extra gpu --python 3.12.13
PY="$PWD/.venv/bin/python"
if (( DRY_RUN )); then
  mixture="$(python3 -m runs.submission_inputs sft-mixture)"
else
  mixture="$("$PY" -m runs.submission_inputs sft-mixture)"
fi
LAUNCH=("$PY" -m torch.distributed.run --standalone "--nproc_per_node=$NPROC" -m)
step "$PY" -c 'import sys, torch; n=int(sys.argv[1]); assert torch.cuda.device_count() >= n, f"Need {n} visible CUDA GPUs"' "$NPROC"
step "$PY" -m runs.submission_inputs check-code
# The helper checks the archived raw shards and calls the same official
# build_source entrypoint as scripts.prepare_data for pretraining sources.
step "$PY" -m runs.submission_inputs prepare-pt fineweb
step "$PY" -m scripts.tok_train
step "$PY" -m runs.submission_inputs check-tokenizer
step "$PY" -m runs.submission_inputs prepare-pt overnight_finemath_25
step "$PY" -m runs.submission_inputs prepare-pt codeparrot_joint10
step "$PY" -m scripts.prepare_data --config configs/data/submission.json \
  --only gsm8k,tinygsm,metamathqa,mbpp,magicoder_filtered,smoltalk_filtered
step "$PY" -m runs.submission_inputs check-data

PT=submission-replay-60-base
SFT=submission-replay-sft
step "${LAUNCH[@]}" scripts.base_train -- \
  --depth 12 --aspect-ratio 64 --head-dim 128 --max-seq-len 1024 --window-pattern L \
  --num-iterations 7246 --batch-size 512 --device-batch-size 16 --model-tag "$PT" \
  --run dummy --eval-every 1000 --eval-tokens 524288 --save-every -1 --sample-every -1 \
  --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 --weight-decay 0.28 \
  --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05 --resume-from-step -1 \
  --scheduling-mode capped_crop_compensated --mixture overnight_finemath_25:0.6,codeparrot_joint10:0.4
step "${LAUNCH[@]}" scripts.chat_sft -- \
  --source base --model-tag "$PT" --model-step 7246 --output-tag "$SFT" --load-optimizer 1 \
  --num-iterations 296 --batch-size 256 --device-batch-size 8 --max-seq-len 1024 \
  --run dummy --eval-every 200 --eval-tokens 524288 --save-every -1 --val-every -1 \
  --init-lr-frac 0.4 --warmup-ratio 0 --warmdown-ratio 0.5 --final-lr-frac 0 \
  --mixture "$mixture" --repeat-to-iterations

VISIBLE="${CUDA_VISIBLE_DEVICES:-0}"
step env "CUDA_VISIBLE_DEVICES=${VISIBLE%%,*}" "$PY" -m scripts.evaluate --model "sft:$SFT:296" \
  --batch-size 256 --output "$NANOCHAT_BASE_DIR/replay-model-evaluation.json"
step "$PY" -m runs.submission_inputs check-evaluation "$NANOCHAT_BASE_DIR/replay-model-evaluation.json"
step "$PY" -m scripts.make_submission --model "sft:$SFT:296" --runner runs/experiment.sh \
  --data-card configs/submission/data_card.json --out "$OUT"
step "$PY" -m runs.submission_inputs check-package "$OUT"
step env "CUDA_VISIBLE_DEVICES=${VISIBLE%%,*}" "$PY" -m scripts.evaluate --submission "$OUT" \
  --batch-size 256 --output "$NANOCHAT_BASE_DIR/replay-package-evaluation.json" \
  --save-outputs "$NANOCHAT_BASE_DIR/replay-package-outputs.jsonl"
step "$PY" -m runs.submission_inputs check-evaluation "$NANOCHAT_BASE_DIR/replay-package-evaluation.json"
