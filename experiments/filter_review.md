# Review and B07-controlled FineWeb filter sweep

Reviewed upstream `fineweb-filtering` at `ecc63d7`. There are 62 thresholds:
language (8), minimum length (9), maximum length (15), repetition (10),
alphabetic fraction (10), symbol fraction (10).

## Findings

- Original `filter_one.sh` used d8 with 1,920 pretraining steps and an automatic
  batch size. It did not reproduce the best baseline B07 (d12, width 768,
  context 1024, 7,246 pretraining steps, 148 SFT steps, global batch 524,288 tokens).
- Original SFT stopped after one pass rather than an explicit budget. The B07
  repeated-mixture option and exact horizon fix are carried into this branch.
- Group wrappers run sequentially. The cluster campaign uses paired Slurm arrays:
  each training task waits for successful preparation of its matching source.
- Original runner mixed CPU preparation and environment installation with GPU
  training. Preparation now runs separately and reuses the existing shared raw
  FineWeb files, tokenizer, baseline SFT sources and environment.
- Official evaluation runs on one GPU, batch 256, rather than distributed evaluation.
- All filters are deterministic, selection-only, and compatible with catalog fields.
  Length uses FineWeb's upstream `token_count`, **not** this project's tokenizer.
- Repetition measures the fraction of duplicate five-word n-gram occurrences within
  one document; it does not deduplicate similar documents across the corpus.
- Alphabetic fractions exclude whitespace, but count digits as nonalphabetic.
  Symbol fractions exclude whitespace and count punctuation/operators, not digits.
  Strict settings can remove useful mathematical or code-bearing documents.
- `language_score` measures language confidence, not educational quality.
- Exact deduplication and mandatory decontamination remain in the standard pipeline.
  Filtered sources have their own held-out splits. Domain-loss comparisons use the
  same original baseline held-out probes rather than filter-specific validation sets.

## Controlled experiment

All 62 runs start from random initialization and change only the pretraining source
relative to B07. Four identical raw FineWeb shards are filtered per source. SFT data,
seed 42, optimization, context, global batch and horizons match B07. No RL.
Each run costs approximately 2.999903e18 training FLOPs. Rejected documents reduce
unique data and can increase repetitions; manifests, retained characters, document
counts and epoch logs are preserved to interpret that effect.

Configuration inputs: `experiments/fineweb_filters/F*/config.json`.
Detailed results: matching `results.json`; logs: `train.log`.
Aggregate: `results/fineweb_filters.csv` (accuracy fractions, cross entropy nats/token).
The B07 reference is included under `experiments/baselines/B07`.

```bash
python3 -m scripts.create_filter_configs
python -m scripts.check_filter_campaign
python -m scripts.submit_filters --prepare-parallel 4 --train-parallel 62
python3 -m scripts.collect_results
```

Cluster deployment: `/nfs/alili/CS433-rayane-filtering`.
Shared data/checkpoints: `/nfs/alili/cs433-nanochat`.
Each GPU task requests eight A100-80GB GPUs on `champollion` or eight H100-80GB
GPUs on `jakku`, 64 CPUs, 512GB RAM,
four hours. Up to four CPU preparations run concurrently to limit shared-storage
pressure. GPU concurrency is left to Slurm availability. Original per-threshold
and per-family wrappers remain usable through the JSON-backed single-source runner.
