# CS-433 Project 2 — Compute-limited language model for math and code

We trained a 12-layer causal Transformer from random initialization, then fine-tuned it with supervision. The model has width 768, six attention heads, a context length of 1,024 and a vocabulary of 32,768. Total training compute was **2.999902738399101 × 10¹⁸ FLOPs**, under the **3 × 10¹⁸** cap.

## Evaluate the submitted model

From the repository root, with Git LFS, `uv` and one CUDA GPU available:

```bash
git lfs pull --include="submission-package.tar.gz"
PACKAGE_ROOT=$(mktemp -d)
tar -xzf submission-package.tar.gz -C "$PACKAGE_ROOT"
PACKAGE_DIR=$(find "$PACKAGE_ROOT" -type f -name submission.json -printf '%h\n' -quit)

uv sync --locked --extra gpu --python 3.12.13
.venv/bin/python -m runs.submission_inputs check-package "$PACKAGE_DIR" --selected
.venv/bin/python -m scripts.evaluate --submission "$PACKAGE_DIR" --batch-size 256 --output validation.json
```

| Validation subset | Correct | Accuracy |
|---|---:|---:|
| Arithmetic | 191 / 200 | 95.50% |
| GSM8K Easy | 42 / 147 | 28.57% |
| Python Math | 131 / 200 | 65.50% |
| MBPP Easy | 11 / 91 | 12.09% |
| **Overall (A100)** | | **50.41%** |

## Reproduce the training

Use an empty scratch directory, network access to the dataset catalog, and eight A100 80 GB GPUs for the reference run. Allow about 100 GiB for data, checkpoints and compiler caches.

```bash
NANOCHAT_BASE_DIR=/path/to/empty/scratch NPROC=8 bash runs/experiment.sh
```

The runner builds the tokenizer and datasets, checks their fingerprints, trains both stages, and writes the package and validation results under `NANOCHAT_BASE_DIR`. The package defaults to `submission-replay/`. `NPROC` accepts 1, 2, 4 or 8 with the same global batch sizes. Changes in rank count can change the packing order and training outcome.

| Stage | Global batch | Microbatch per GPU | Updates | Training FLOPs | Budget share |
|---|---:|---:|---:|---:|---:|
| Pretraining | 512 | 16 | 7,246 | 2.93986 × 10¹⁸ | 97.9952% |
| SFT | 256 | 8 | 296 | 6.00467 × 10¹⁶ | 2.0016% |
| RL | — | — | 0 | 0 | 0% |
| **Total** | | | | **2.99990 × 10¹⁸** | **99.9968%** |

Pretraining uses **60% FineMath-4+ and 40% CodeParrot-clean** with capped crop-compensated sampling. The FineMath filter keeps documents with a native score of at least 4.21875. CodeParrot uses ten unfiltered catalog shards. The tokenizer uses four standard FineWeb shards.

SFT inherits the pretrained Muon and AdamW optimizer state and starts at an LR fraction of 0.4. The requested content shares are 2.5813% GSM8K, 31.7720% TinyGSM, a small positive MetaMathQA share, 40% MBPP, 25.6057% filtered Magicoder and 0.0409% filtered SmolTalk. The exact repetition weights are in the [recipe reference](configs/submission/reference.json).

Magicoder and SmolTalk retain conversations with a positive number of supervised targets and either at least 5% supervision density or at least 10% retention of the original supervised targets after truncation. Official deduplication and decontamination run before the train/validation split. The dataset manifests record 40 removals for validation overlap. Native scores and token counts drive selection, with zero model-based data-selection FLOPs. [Dataset config](configs/data/submission.json) · [Data card](configs/submission/data_card.json) · [Preparation manifests](https://github.com/Arthur-Bourgoin/CS433-epfl-llm/tree/a7e8ed648481216c4ac34d2d19dc5ef2a01fef83/final_check/cluster-evidence/provenance/source-manifests)

For CPU checks of the code and architecture:

```bash
uv sync --locked --extra cpu --python 3.12.13
.venv/bin/python -m runs.submission_inputs check-code
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m scripts.check_flops --depth 12
```

## Experiments behind the recipe

| Comparison | Released validation result |
|---|---|
| FineMath quality filter at 60/40 FineMath–CodeParrot | **+3.03 points overall** against unfiltered FineMath, averaged across 18 matched SFT recipes. [Results](https://github.com/Arthur-Bourgoin/CS433-epfl-llm/blob/a8cac552e9da86160ca52eaa24d26594a8c3d6c8/results/overnight_controlled/paired_comparisons.csv) |
| Replace half of a fixed SFT background with MBPP | **+12.07 points overall** and **+39.82 points on arithmetic** across 11 matched parents. [Results](https://github.com/Arthur-Bourgoin/CS433-epfl-llm/blob/93116d639b0a3151fb274ee6aa02baf14d4b816f/results/final_sft_exploration/mbpp_sweep.csv) |
| Repeat the selected recipe | **50.41%** and **48.65%** across two runs. [Results](https://github.com/Arthur-Bourgoin/CS433-epfl-llm/blob/1dd0db95cfe6b395ec9a21bdefd297205e07a56c/results/final_autonomous_campaign/leaderboards.json) |

The [final campaign archive](https://github.com/Arthur-Bourgoin/CS433-epfl-llm/tree/1dd0db95cfe6b395ec9a21bdefd297205e07a56c/results/final_autonomous_campaign) contains the run configurations, validation results, and batch-size and learning-rate comparisons.

The accompanying [project report](report.pdf) provides a detailed description of our scientific methodology, mathematical models, experimental design, and analysis of the results.
