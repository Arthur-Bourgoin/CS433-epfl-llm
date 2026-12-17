# CS-433 compute-limited language model for math and code

## Submission archive

The final submission archive is included in this Git repository on the **`submission`** branch: **[`submission-package.tar.gz`](submission-package.tar.gz)** (approximately 690 MB, stored with **Git LFS**). It contains the selected model checkpoint (pretraining + SFT, no RL), its tokenizer and compute ledger, the data manifest and card, and the experiment runner. After cloning the `submission` branch, run `git lfs pull` with Git LFS installed to download the archive.

## Branch overview

**`submission`** contains the final model package and reproducible recipe; **`main`** is the base code branch. Data-filtering studies are on `fineweb-filtering`, `rayane_filtering`, `rayane_fineweb_edu` (FineWeb-Edu scoring), `rayane_stack_edu` (CodeParrot quality scoring), and `rayane_kimi_selection` (selection experiments). Mixture optimization is on `rayane_mixture`, `adaptive-mixture-optimization`, and `filtered-mixture-campaign`; `crop-compensation` implements the pretraining sampling correction. Variance studies are on `arthur_variance` and `rayane_mixture_variance`. Later experiments and results are archived on `overnight-controlled-filtering`, `final-sft-exploration`, and `size-budget-ablation`. Finally, `codex/final-autonomous-campaign` contains the autonomous campaign implementation, and `final-autonomous-results` preserves its results and selected-model handoff.

## Selected model

We selected `sft:fp-o-a-60-q13-lr40-b256:296`, a 12-layer causal Transformer with width 768, six attention heads, a 1,024-token context and the fixed 32,768-token course tokenizer. It was pretrained from random initialization, then fine-tuned with supervised learning. The selected model used no reinforcement learning.

| Released validation subset | Correct | Accuracy |
|---|---:|---:|
| Arithmetic | 191 / 200 | 95.50% |
| GSM8K Easy | 42 / 147 | 28.57% |
| Python Math | 131 / 200 | 65.50% |
| MBPP Easy | 11 / 91 | 12.09% |
| **Official macro score** | | **50.4148%** |

The checkpoint's ledger records **2.999902738399101 × 10¹⁸ FLOPs**, below the **3 × 10¹⁸** cap. The published validation score is for the selected checkpoint and the fixed greedy evaluator. The course evaluates the packaged model on a hidden suite.

## Training recipe

| Stage | Configuration | Positions | FLOPs |
|---|---|---:|---:|
| Pretraining | FineMath-4+ 60%, CodeParrot-clean 40%. Capped crop-compensated sampling. 7,246 updates, global batch 512, microbatch 16 per rank. | 3,798,990,848 | 2.939855997084107 × 10¹⁸ |
| SFT | Six catalog sources. 296 updates, global batch 256, microbatch 8 per rank. Inherited Muon/AdamW state and initial LR fraction 0.4. | 77,594,624 | 6.004674131499418 × 10¹⁶ |
| RL | None | 0 | 0 |

FineMath uses the native quality score threshold ≥ 4.21875. CodeParrot uses ten unfiltered catalog shards. The tokenizer uses four standard FineWeb shards. Magicoder and SmolTalk are selected by assistant-target density and retention at context length 1,024. The official pipeline handles deduplication, decontamination and validation splits. The [data configuration](configs/data/submission.json) and [recipe reference](configs/submission/reference.json) record the exact SFT weights and data fingerprints.

## Reproduce from scratch

Use Linux with `uv`, network access to the course-catalog endpoints and Python 3.12.13 through the pinned dependency environment. The reference topology is **eight A100 80 GB GPUs on one node**. Use shared or local scratch with room for raw and prepared shards, tokenizer output, compilation caches, the pretrained optimizer shards and two checkpoint copies. As a provisioning estimate, reserve 100 GiB pending a site-specific quota check. The original replay peak is unavailable.

From the repository root:

```bash
NPROC=8 bash runs/experiment.sh --dry-run
NANOCHAT_BASE_DIR=/path/to/empty/replay-scratch NPROC=8 bash runs/experiment.sh
```

The runner installs the locked GPU environment, rebuilds the tokenizer and data, checks their identities, trains both stages, scores the checkpoint and creates and evaluates `$NANOCHAT_BASE_DIR/submission-replay`. The output package path can be set with `SUBMISSION_OUT`. The global batches and training FLOPs are fixed for supported values of `NPROC` (1, 2, 4 and 8). Changing the number of ranks changes data partitioning, gradient accumulation and optimizer sharding. Selected checkpoint hashes cover the original saved model. A fresh replay may yield different weights and validation scores.

The runner stops at any data or tokenizer identity mismatch. The handout's `scripts.check_flops --depth 12` passes at its default check length. At T=1024, the CPU checker matches training and decode, with a −7.31% prefill estimate discrepancy against dense attention.

## Evaluate a package

```bash
uv sync --locked --extra gpu --python 3.12.13
.venv/bin/python -m scripts.evaluate --submission /path/to/package --batch-size 256
```

The official kit contains one policy, its tokenizer and compute ledger, the data manifest and card, and the runner. Full campaign code and results are preserved on `final-autonomous-results` at commit `1dd0db95cfe6b395ec9a21bdefd297205e07a56c`. See the [official assignment](project_description_BuildYourOwnLLM.pdf) for grading and delivery requirements.
