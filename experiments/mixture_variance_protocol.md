# Same-seed mixture variance: V01–V15

Fifteen from-scratch repeats, seed 42, identical eight-A100-80GB configuration on
`champollion`. Recipe matches B07 except pretraining tokens are mixed as FineWeb
60%, FineMath 20%, CodeParrot 20%. Depth 12, width 768, full attention, context
1024, 7,246 pretraining and 148 repeated-mixture SFT steps. Global batch is
524,288 tokens; micro-batch is 16 sequences per GPU. No RL or checkpoint sharing.
Each completed model costs approximately 2.999903e18 training FLOPs.

Data config: `configs/data/mixture_variance.json` (FineWeb four shards, FineMath
five, CodeParrot four; same baseline SFT sizes). Standard pipeline builds shared
sources once, retaining manifests and mandatory decontamination. The tokenizer
is the existing fixed FineWeb tokenizer. Domain loss uses each training source's
own held-out split; the earlier separate FineMath/CodeParrot probes are not used,
because their documents can now overlap the new training sources.

This estimates execution reproducibility with the same initialization and data
order, not variability across independent seeds. Strict deterministic GPU
algorithms are not enabled. GPU model, node, source fingerprints, commands and
checkpoint ledger are preserved. Hardware/queue availability can stagger jobs;
the array permits up to 15 concurrent nodes (120 GPUs).

Inputs: `experiments/mixture_variance/V*/config.json`.
Outputs: matching `results.json` and `train.log`; `results/variance/mixture_variance.csv`.
Aggregate means, sample standard deviations, extrema and completed-run counts:
`results/variance/mixture_variance_summary.{json,csv}`. Incomplete runs are never zero-filled.

Branch: `rayane_mixture_variance`, based on `rayane_mixture` commit 2094dd0.
Deployment: `/nfs/alili/CS433-mixture-variance`.
Shared data/checkpoints: `/nfs/alili/cs433-nanochat`.

```bash
python3 -m scripts.create_variance_configs
python3 -m scripts.submit_mixture_variance
python3 -m scripts.collect_results
```
