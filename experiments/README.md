# Baseline size / SFT-budget campaign

`baselines/B01` through `B15` implement the agreed depth 8/10/12/14/16 × SFT
2/5/10% sweep. The JSON is the actual input to `scripts.run_experiment`.
All runs use context 1024, global batch 512 sequences (524,288 tokens), seed 42,
full attention and eight A100-80GB GPUs on a single `champollion` node.

## Data and SFT duration

Pretraining uses only the fixed four-shard FineWeb baseline source. Source exhaustion
repeats data. SFT uses GSM8K ×4, MBPP ×8, 21K TinyGSM ×1 and 46K SmolTalk ×1.
`--repeat-to-iterations` repeats this same shuffled mixture to reach the configured
horizon; it does not change documents or the assistant-only loss mask. This avoids
the default one-pass SFT stopping before the planned number of steps. No RL is used.

FineMath and CodeParrot probes are built separately with 2,000 held-out documents
and one retained train document each. Neither train source is used by the campaign.
`validation_loss` is next-token cross entropy in **nats/token** on the base checkpoint,
not the training scripts' bits-per-byte metric. Final SFT losses are also recorded.
Official benchmark evaluation uses one GPU and batch size 256, matching grading.

## Running

```bash
python3 -m scripts.create_baseline_configs
# On the cluster, from the repository root:
export NANOCHAT_BASE_DIR=/nfs/alili/cs433-nanochat
mkdir -p results/baselines
sbatch --output=results/baselines/prepare-%j.log runs/slurm_prepare_baselines.sh
# After the preparation job, submit an eight-GPU pilot; then:
.venv/bin/python -m scripts.submit_baselines --dependency <pilot_job_id>
```

The cluster environment uses its existing `/home/alili/test.crt` CA bundle for
HTTPS through the proxy, including clients which explicitly use certifi. It does
not disable certificate verification. `EXPERIMENT_SOURCE_SNAPSHOT` identifies the
archived campaign source when working without a new Git commit.

Slurm can run up to 15 experiments concurrently, subject to cluster limits. Each
training job requests eight A100-80GBs, 64 CPUs, 512GB RAM, and four hours.
Intermediate pretraining/SFT checkpoints are saved for inspection. Pretraining can
resume from a saved checkpoint with approximate dataloader resumption; interrupted
SFT needs explicit recovery and is never silently restarted.

## Artifacts

Each experiment records config, resolved config, command argv, provenance, combined
training log, official evaluation/outputs, base/final metadata, domain losses, and
`results.json`. The result contains actual ledger FLOPs, processed token counts,
source fingerprints, optimizer settings, checkpoint path, GPU inventory and Slurm ID.
Token counts include padding and repeated tokens. GPU-hours are reserved GPU-hours
(wall time × 8), including evaluation. An interrupted process may leave status
`running`; use `sacct` and its Slurm log to establish timeout/cancellation.

```bash
python3 -m scripts.collect_results
python3 -m scripts.plot_results
```

Track configs, scripts, compact JSON results and CSVs in Git. Keep weights outside
Git under `$NANOCHAT_BASE_DIR`. Logs and large per-problem outputs are ignored.
If launching uncommitted code, keep a source snapshot and SHA256 alongside its base
commit hash; a commit hash alone cannot reproduce a dirty working tree.
