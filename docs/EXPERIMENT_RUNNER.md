# Experiment runner

The runner uses the repository’s trainers, official FLOP estimator, evaluator and domain-loss script. Prepare the required data, official tokenizer and SFT token-mass caches before running. Set `NANOCHAT_BASE_DIR` to the shared storage containing those inputs and the checkpoints. The runner records `data_config` as provenance. Dataset preparation is a separate step.

## Modes and configuration

| Mode | Work performed |
|---|---|
| `full` | Pretrain, fine-tune, run the official benchmark, then measure base and SFT domain losses. This is the default for historical configs. |
| `pretrain` | Train the base model and measure its domain losses. This produces the reusable parent checkpoint. |
| `sft` | Validate a completed base checkpoint, obtain its cached domain losses, train an independent child, run the official benchmark and measure the child’s domain losses. |
| `eval` | Benchmark an existing base or SFT checkpoint. Include `evaluation.loss_sources` for domain diagnostics, or omit it for benchmark-only recovery. For a managed SFT checkpoint, the runner can also recover the base diagnostics when the base checkpoint is available. |

Training modes use the existing architecture, step count, batch, optimizer and evaluation fields. `runtime.num_gpus` sets the number of ranks for training and, by default, for domain probes. Set `evaluation.loss_num_gpus` to keep probe topology fixed when training uses a different number of ranks. The official benchmark runs on one GPU with the configured suite and batch size. The examples retain the historical `data/val` suite and batch size of 256.

### Pretraining scheduler

Fresh direct trainer runs and new mixture designs default to `capped_crop_compensated`. For a hand-written or copied runner config, set `"scheduling_mode": "capped_crop_compensated"` inside `pretraining`. Omission in any runner config means `fetched` for historical compatibility. Use an explicit `fetched` or `crop_compensated` value to select either earlier scheduler. An explicit value in a design's reference config is carried into the new recipe and its identity.

The runner passes the resolved mode to the trainer and saves it in `resolved_config.json`, provenance and `results.json`. The trainer also records it in the checkpoint's `user_config`. The validation loader uses historical fetched scheduling. Legacy fetched resumes remain available with their original approximate cursor. Compensated loader resumes are rejected and must start a fresh attempt. The default decision follows local CPU validation. Production training will measure memory, realized proportions and throughput. [Validation report](CAPPED_CROP_COMPENSATION_IMPLEMENTATION.md)

In SFT, specify `sft.mixture` for repetition weights or `sft.mixture_proportions` for requested content-token shares across any prepared aliases. `sft.pool_margin` is optional in proportion mode and defaults to the trainer’s 1.10. The trainer reads the prepared token-mass caches and performs calibration. `sft.repeat_to_iterations` forwards the fixed-horizon flag. The runner expects the requested final step to be saved, so use that flag if the mixture would otherwise exhaust before the horizon.

## Parent and child example

The four [example configs](../configs/experiments/runner/) show one parent, two children and a reevaluation. Q01 uses proportion mode with the filtered aliases. Q02 uses historical repetition weights. Both use the parent’s exact step 7246 and the original optimizer state. Their independent tags default to `rayane_<experiment_id>`. The examples illustrate the interface and use the historical d12 horizon.

Copy the configs into a fresh category so the collector can include the results. After provisioning the datasets, tokenizer, caches and GPUs, run the commands below from the repository root. Add `--dry-run` to print the resolved configuration and validate the FLOP plan without launching subprocesses. Dry runs for `sft` and `eval` require the checkpoint they reference.

```bash
mkdir experiments/joint_example
cp -R configs/experiments/runner/. experiments/joint_example/

python -m scripts.run_experiment --config experiments/joint_example/JOINT_P01/config.json
python -m scripts.run_experiment --config experiments/joint_example/JOINT_P01_Q01/config.json
python -m scripts.run_experiment --config experiments/joint_example/JOINT_P01_Q02/config.json
python -m scripts.run_experiment --config experiments/joint_example/JOINT_P01_Q01_eval02/config.json
```

The existing [V01 configuration](../experiments/mixture_variance/V01/config.json) demonstrates the default `full` mode. Each `sft` or `eval` config names its input with `checkpoint.experiment_id`, `checkpoint.source`, `checkpoint.tag` and `checkpoint.step`. `output_tag` can set an explicit tag for a training run. When turning a failed evaluation into a retry, use a fresh experiment ID and directory and set the input to the completed SFT checkpoint.

## Checkpoints and accounting

Both top-level checkpoint retention options default to `true`. For mixture optimization, this configuration keeps the base model for other SFT children and discards the SFT weights and optimizer files after scoring.

```json
{
  "keep_pretraining_checkpoint": true,
  "keep_sft_checkpoint": false
}
```

Cleanup runs after all requested evaluations, result saving, and collection succeed. It applies only to checkpoints created by the current run. Failed runs, reused parents, and evaluation-only inputs keep their checkpoint directories.

`results.json` records each checkpoint directory and its outcome under `checkpoint_retention`. Before deletion, the runner copies all saved step metadata and completion records to `checkpoint_metadata/<stage>/` in the experiment directory. The regular result artifacts and per-question outputs stay available. Exploration accounting reads the saved ledgers, so it still includes discarded models. Keep any checkpoint you want to evaluate again later.

- The runner writes a completion record beside the exact final checkpoint after the trainer exits and all expected optimizer shards are present. It verifies the architecture and context for SFT and the tokenizer fingerprints for every reuse. Warm-starting the optimizer requires the original training rank count and the entire per-rank shard set. Set `sft.load_optimizer` to 0 to train with a fresh optimizer.
- For a historical checkpoint without a completion record, provide the original `checkpoint.training_world_size` and an independently verified `checkpoint.tokenizer_sha256` for its original `tokenizer.pkl`. The checkpoint step must equal the recorded training horizon and its optimizer shard set must be complete. Keep completion records and payload timestamps when transferring managed checkpoints. File verification uses metadata hashes and size/timestamp checks for weights and optimizer files.
- Each child is checked before training against the hard **3 × 10¹⁸ FLOP** cap using its parent’s actual ledger plus its planned SFT cost. The output ledger is checked again after training. The JSON reports both lineage FLOPs and the additional training FLOPs attributable to the current experiment. An evaluation-only run contributes zero additional training FLOPs.
- The collector writes `results/exploration_summary.json`, counting each recorded ledger UID once across parents, descendants, evaluations and failures with readable checkpoints. A failed stage contributes its latest readable checkpoint. Compute after that checkpoint is unknown and reported as potentially unaccounted. Older records with missing or conflicting UIDs are flagged in the summary.
- The base probe is shared through a locked cache under `$NANOCHAT_BASE_DIR/experiment_runner/domain_losses/`. It binds the base checkpoint to its prepared validation fingerprints, tokenizer, context, token count, batch size and rank count. Descendants must match those settings. Historical diagnostics without that build provenance are measured once when first needed.
- Across different parents, compare the recorded `benchmark_settings` and `domain_loss_settings` to verify that the validation builds and settings match.

## Results and recovery

Each experiment directory contains `results.json`, the resolved config, commands, training log and applicable checkpoint metadata. The JSON keeps the official overall and four subset scores, budget report, lineage, dataset and tokenizer fingerprints, provenance, runtime and stage status. Official per-question outputs and correctness are in `outputs.jsonl`. Base and post-SFT losses are in `domain_losses.json`. The runner copies exposure and calibration data directly from the trainers, preserving arbitrary source aliases and all available counts and proportions.

Run `python -m scripts.collect_results` to refresh campaign CSVs and variance summaries. The CSVs preserve the original leading columns and add dotted columns for exposure, calibration, lineage and stage timings. Dots within keys are escaped. Historical records with missing fields leave the corresponding cells blank. Manual and automatic collection share a lock.

Training and evaluation progress are recorded separately. Existing result artifacts and checkpoint tags are protected by directory and tag locks. An interrupted or failed training run requires a fresh tag and directory for another attempt. A hard kill can leave a stage marked `running`. The last saved artifacts remain available for diagnosis.

## Validation

CPU tests use synthetic checkpoint metadata and mocked subprocesses to cover all four modes, shared parent reuse, both SFT interfaces, parent and budget checks, missing and incomplete checkpoints, validation-build mismatch, failed-stage accounting, historical metadata, result collection and evaluation recovery. They also cover default retention, deletion after success, collection after deletion, and checkpoint preservation on failure. All 35 historical configs passed CLI dry runs. Two opt-in Gloo tests require local sockets.

Cluster validation remains to be done on the real shared filesystem and GPU stack. Verify cross-node locking and visibility of all optimizer shards, calibration with the production caches, and one official evaluation with the original benchmark artifacts. The CPU tests verify orchestration and metadata handling.
