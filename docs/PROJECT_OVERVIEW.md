# CS-433 Project 2 overview

This EPFL project uses an adapted nanochat codebase to train a small language model from random initialization for grade-school math and basic Python. The [official handout](../project_description_BuildYourOwnLLM.pdf) governs the rules. The [README](../README.md) explains how to run the code, and the runner and CLI defaults determine the settings actually used.

## Objective and constraints

- Maximize hidden-test accuracy under a training budget of **3 × 10¹⁸ FLOPs**, roughly five hours on an A100-80GB at the baseline throughput. The budget covers the lineage of the submitted weights, including continued pretraining, SFT, and RL generation and updates. Independent exploratory runs can inform the final recipe. The official checker applies a 5% tolerance.
- Use only the course catalog through the standard data pipeline. Keep pretraining and post-training datasets in their designated stages. Evaluation data is reserved for evaluation and model selection. Pretrained weights, distillation, and new or rewritten training text are prohibited. Selection with an open-weight model is allowed and its compute must be declared as `data_flops` outside the training budget.
- Submit one checkpoint with its tokenizer and compute ledger, the data manifest and completed data card, a reproducible Bash runner that reads `NPROC`, and the repository at a tagged commit. The report is at most four pages plus an unlimited appendix. The rubric assigns 30 points to performance and 70 to methodology, analysis, reporting, and reproducibility.

## Repository map

| Location | Role |
|---|---|
| [`runs/`](../runs/) | `baseline.sh` runs the reference GPU recipe. `smoke_cpu.sh` exercises preparation through packaging with a tiny model and a test tokenizer. |
| [`configs/`](../configs/) | `data/` declares sources to build, `mixtures/` sets pretraining token shares, and `plans/` contains an example input to the budget planner. |
| [`scripts/`](../scripts/) | `prepare_data.py` builds catalog sources, `tok_train.py` trains the tokenizer, and `base_train.py`, `chat_sft.py`, and `chat_rl.py` run training. `evaluate.py` scores a checkpoint or submission and `make_submission.py` packages it. `plan_budget.py` estimates compute before training, `check_flops.py` verifies estimates, and `decontaminate.py` supports overlap analysis. |
| [`nanochat/`](../nanochat/) | `gpt.py` defines the model and FLOP estimates, `optim.py` implements Muon and AdamW, `datapipe.py` builds and fingerprints sources, and `dataset.py` and `dataloader.py` feed pretraining. `checkpoint_manager.py` saves and loads weights and metadata, `compute.py` manages the ledger, and `engine.py` and `inference.py` handle generation and metering. |
| [`tasks/`](../tasks/), [`solvers/`](../solvers/), [`data/val/`](../data/val/) | Dataset adapters, SFT mixtures in `tasks/registry.py`, prompts and scoring in `tasks/eval_suite.py`, the official solver in `solvers/default.py`, and the released validation problems. |

## Model, data, and training

1. **Prepare the data.** Pretraining sources are FineWeb (general web), FineMath-4+ (math), and CodeParrot-clean (Python). SFT sources are GSM8K train, MBPP train/prompt/validation, TinyGSM, GSM8K-derived MetaMathQA, Python Magicoder, and SmolTalk. For each source, the pipeline formats records, applies optional selection filters, removes exact duplicates and evaluation overlaps, splits the data, and writes a fingerprinted manifest. Pretraining text uses Parquet and conversations use JSONL.
2. **Train the fixed tokenizer.** The official BPE tokenizer has 32,768 tokens and is trained on about two billion characters from the standard four-shard FineWeb build. Keep that source under the name `fineweb` even if pretraining uses a different mixture.
3. **Pretrain.** The baseline is a 12-layer causal Transformer of width 768, with six attention heads, a 1,024-token context, RoPE, RMSNorm, query/key normalization, squared ReLU, separate input/output embeddings, and extra value embeddings in alternating layers. It has about 110M parameters for scaling calculations and 286M total parameters. Muon handles the block matrices and AdamW handles the remaining groups. Training predicts the next token across packed documents. The loader targets token proportions before packing, so cropping can change the proportions actually seen by the model.
4. **Fine-tune with SFT.** The model learns from catalog conversations. The loss covers assistant targets, with prompts, padding, and calculator results masked. SFT mixture weights are passes over a built source, so `gsm8k:4` repeats it four times and `tinygsm:0.1` uses about 10% of it. SFT can warm-start the pretraining optimizer, whose state is saved per rank. Use the same GPU count when reusing that state, or pass `--load-optimizer 0`.
5. **Optionally run RL.** The fixed stage samples 16 responses per problem and uses a policy gradient with reward centered within each group. Its problems are built separately from SFT, using GSM8K for math and TinyGSM and MBPP for code. Choose the starting checkpoint and math/code token budgets. Both rollouts and updates count toward training FLOPs.

The baseline pretrains on FineWeb for about 1.32B tokens, then applies SFT without RL. The handout reports **8.87/100 on validation at about 35.2% of the budget**. That is a reference result and can vary across runs.

## Evaluation and reproducibility

- The released suite has 638 problems across `arithmetic` (200), `gsm8k_easy` (147), `python_math` (200), and `mbpp_easy` (91). Math is scored by numeric answer matching and code by unit tests. The score averages the two subsets within each family, then weights math and code equally. The official solver produces one greedy completion per problem, up to 512 new tokens. Evaluation inference is outside the training budget.
- Use the released suite for checkpoint selection and per-subset comparisons, with consistent evaluation settings. The held-out corpus loss in bits per byte is a separate diagnostic. The graders evaluate the packaged model on a hidden suite with the official code.
- Set `NANOCHAT_BASE_DIR` to hold built datasets, the tokenizer, and checkpoints. Use distinct source names for alternative data builds so the manifests still match the fingerprints recorded during training. Each checkpoint inherits the parent FLOP ledger and records its stage cost and data fingerprints. Compare the projected budget from `scripts.plan_budget` with the packaged checkpoint's actual ledger.
- Record the runner's resolved arguments. Some README examples differ from CLI defaults, and older docstrings mention custom or synthetic data that the current catalog rejects. The smoke runner uses a smaller tokenizer and skips RL. For a submission, use the standard tokenizer and verify the package on validation with `python -m scripts.evaluate --submission submission/`.

## What can change

- **Allowed.** Catalog source selection, reproducible keep/drop filters, deduplication, mixtures, and repetition. You can also change model scale and architecture, pretraining and SFT schedules and data loading, and how the allowed optimizers are assigned. If you change the architecture, update the training, prefill, and decode FLOP estimates in `nanochat/gpt.py` and verify them with `scripts.check_flops` (5% tolerance). Custom training loops must account for their compute in the checkpoint ledger.
- **Keep fixed.** The data pipeline and catalog (`nanochat/datapipe.py`, `scripts/prepare_data.py`, and the catalog adapters in `tasks/`), tokenizer (`nanochat/tokenizer.py`, `scripts/tok_train.py`), optimizer implementation (`nanochat/optim.py`), and RL implementation and exclusions (`scripts/chat_rl.py`, `nanochat/rl.py`, `nanochat/rl_exclude.json`). Evaluation also stays fixed, including `scripts/evaluate.py`, `solvers/default.py`, `tasks/eval_suite.py`, `data/val/`, and `nanochat/{inference,engine,execution,compute}.py`. See §7 of the handout for the authoritative list.
