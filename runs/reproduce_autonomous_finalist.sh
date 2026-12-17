#!/bin/bash
# Run from the repository root. This rebuilds weights from random initialization.
set -euo pipefail
: "${NANOCHAT_BASE_DIR:?Set a fresh reproduction data/checkpoint root}"
: "${OFFICIAL_TOKENIZER_DIR:?Directory containing the verified official tokenizer.pkl and token_bytes.pt}"
NPROC="${NPROC:-8}"
if [[ "$NPROC" != 8 ]]; then
  printf '%s\n' 'Exact archived optimizer lineage requires NPROC=8.' >&2
  exit 2
fi
PYTHON="${PYTHON:-python}"
MANIFEST="${FINALIST_MANIFEST:-results/final_autonomous_campaign/finalist/data_manifest.json}"
# Uses scripts.prepare_data through the helper; no new or rewritten training text.
"$PYTHON" -c 'import hashlib,os,shutil;from pathlib import Path;s=Path(os.environ["OFFICIAL_TOKENIZER_DIR"]);d=Path(os.environ["NANOCHAT_BASE_DIR"])/"tokenizer";d.mkdir(exist_ok=True)
for n,h in {"tokenizer.pkl":"38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459","token_bytes.pt":"39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996"}.items():
 assert hashlib.sha256((s/n).read_bytes()).hexdigest()==h
 if (s/n).resolve()!=(d/n).resolve():shutil.copyfile(s/n,d/n)'
"$PYTHON" -m runs.prepare_finalist_data --manifest "$MANIFEST"
PT=reproduce-autonomous-60-parent
SFT=reproduce-autonomous-60-b256-lr40
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m scripts.base_train -- \
  --depth 12 --aspect-ratio 64 --head-dim 128 --max-seq-len 1024 --window-pattern L \
  --num-iterations 7246 --batch-size 512 --device-batch-size 16 --model-tag "$PT" \
  --run dummy --eval-every 1000 --eval-tokens 524288 --save-every -1 --sample-every -1 \
  --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 --weight-decay 0.28 \
  --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05 \
  --scheduling-mode capped_crop_compensated --mixture overnight_finemath_25:0.6,codeparrot_joint10:0.4
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m scripts.chat_sft -- \
  --source base --model-tag "$PT" --model-step 7246 --output-tag "$SFT" --load-optimizer 1 \
  --num-iterations 296 --batch-size 256 --device-batch-size 8 --max-seq-len 1024 \
  --run dummy --eval-every 200 --eval-tokens 524288 --save-every -1 --val-every -1 \
  --init-lr-frac 0.4 --warmup-ratio 0 --warmdown-ratio 0.5 --final-lr-frac 0 \
  --mixture-proportions gsm8k:0.025813147094202044,tinygsm:0.31772025327432046,metamathqa:3.575930791908017e-08,mbpp:0.4,magicoder_filtered:0.2560572527870568,smoltalk_filtered:0.00040931108511269037 \
  --pool-margin 1.1 --repeat-to-iterations
"$PYTHON" -m scripts.make_submission --model "sft:$SFT:296" \
  --runner runs/reproduce_autonomous_finalist.sh --data-card results/final_autonomous_campaign/finalist/data_card.json \
  --out "${SUBMISSION_OUT:-submission-finalist-reproduced}"
