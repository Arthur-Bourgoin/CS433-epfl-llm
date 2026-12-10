# B01–B15: final baseline sweep

All 15 experiments completed on the `champollion` partition, using eight
A100-SXM4-80GB GPUs per experiment. Slurm array: `216488`, tasks 0–14.
Scores below are percentages from the full official validation suite (638 problems),
with greedy decoding and evaluation batch size 256 on one GPU.

| Depth | SFT 2% | SFT 5% | SFT 10% |
|---|---:|---:|---:|
| 8 | 3.76 | 4.10 | 3.41 |
| 10 | 8.56 | 6.80 | 4.82 |
| 12 | **11.55** | 10.22 | 6.92 |
| 14 | 9.86 | 9.94 | 7.10 |
| 16 | 8.14 | 9.26 | 8.59 |

Best observed configuration: **B07**, depth 12, width 768, 7,246 pretraining
steps and 148 SFT steps. Arithmetic: 2.50%; GSM8K easy: 7.48%; Python math:
34.00%; MBPP easy: 2.20%. This is one seed per configuration; differences need
confirmation before concluding statistical significance.

Each run uses 99.980–99.999% of the 3e18 training-FLOP budget. Pretraining is
FineWeb only (four baseline shards). SFT repeats the same baseline mixture:
GSM8K ×4, MBPP ×8, 21K TinyGSM ×1 and 46K SmolTalk ×1, until its configured
step horizon is reached. No RL is used. The matrix-parameter counts in the
experiment plan exclude embedding lookups and are not total parameter counts.

Mean measured experiment duration: **57.20 minutes**; total reserved GPU time:
**114.39 GPU-hours**. These include training, compilation, checkpoint saves and
evaluation, but exclude queue time, initial data preparation and pilot jobs.
B03 had an unusually slow startup. The aggregate planned/final training compute
is approximately 4.5e19 FLOPs across the 15 independent runs.

## Reproducibility

- Original inputs and detailed actual results: `experiments/baselines/B*/{config,results}.json`.
- Aggregate CSV: `results/baselines/baselines.csv`; losses are cross entropy in nats/token.
- The run provenance records base commit `a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0`
  and explicitly marks the working tree as dirty; these runs preceded this results commit.
- Exact deployed source archive: `/nfs/alili/cs433-rayane-baselines-source.tar.gz`.
- Archive SHA256: `5706b7e002f0952e1942db41ffa3365db056055be7f02bf1f853fad5fb707d53`.
- Checkpoints and source manifests remain under `/nfs/alili/cs433-nanochat`;
  checkpoint paths and training fingerprints are recorded in each result.

The recorded `runtime.job_id` is Slurm's individual task JobId; array task names
are `216488_0` through `216488_14` for B01 through B15.
