# B07 execution variance: BV01–BV05

Five new from-scratch repeats of B07, seed 42, on eight A100-80GB GPUs per run
in champollion. FineWeb only (same four shards), d12 width 768, context 1024,
7,246 pretraining steps and 148 repeated-mixture SFT steps. Global batch 524,288
tokens, device micro-batch 16. Approximately 2.999903e18 training FLOPs per model.
Original B07 is retained for reference but excluded from the five-run summary.

The recipe differs from V01–V15 only in the pretraining mixture and experiment
identifiers. The same full-source held-out FineWeb/FineMath/CodeParrot probes used
by V01–V15 are used here, allowing direct domain-loss comparisons. These probes
differ from the original B07's separate small FineMath/CodeParrot probes.

Per-run configs, logs and results: `experiments/baseline_variance/BV*/`.
CSV: `results/variance/baseline_variance.csv`.
Mean, sample standard deviation, min and max: `results/variance/baseline_variance_summary.{json,csv}`.
Seed is identical across executions; this is execution variability, not seed variability.
