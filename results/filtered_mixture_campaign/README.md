# Filtered mixture campaign — completed

**24 pretrained parents and 768 validated SFT observations (648 mandatory + 120 optional).**

Campaign `joint_mixture_filtered`; design `stage1-2fe5b0541c1773027fa8`.
All production observations passed the existing recipe, lineage, dataset, tokenizer and official benchmark checks. The final autonomous review passed and the workflow reached `finished`.

## Best observed result

**35.6240%** overall validation score. This is the best observed experiment, not a fitted mixture optimum.
Experiment: `joint_mixture_filtered-P-1-1-3-r01-q-4a8396369515e7c474c6-r01`.

| Pretraining source | Requested share |
|---|---:|
| fineweb | 20.00% |
| finemath | 20.00% |
| codeparrot | 60.00% |

| SFT source | Requested share |
|---|---:|
| gsm8k | 1.4496% |
| tinygsm | 17.8418% |
| metamathqa | 0.0000% |
| mbpp | 66.3066% |
| magicoder_filtered | 14.3790% |
| smoltalk_filtered | 0.0230% |

## Prepared capacities

Official tokenizer, BOS-inclusive train tokens; capped mass uses `min(length, context_length + 1)`.

| Alias | Train documents | Raw tokens | Capped tokens | Fingerprint |
|---|---:|---:|---:|---|
| fineweb_edu2_joint15 | 1,831,789 | 1,819,857,733 | 1,149,042,326 | `bce9082211f57abceb5142e2c687fc1f13505df5559d54718d384f6b7f78777e` |
| finemath_joint64 | 6,697,418 | 11,126,488,759 | 5,279,331,110 | `73b432ece2dec77ae67593a05370fd0bd9bc698228dbb0d2b6410d9ff922b243` |
| codeparrot_joint10 | 470,278 | 2,381,840,413 | 442,956,933 | `e67c4bd81119e01576468f54c20847cb4e98ffe19672b1924d3a625809b7f2ec` |

## Evidence and recovery

- `production/observations.json`: all normalized observations, exposure, compute accounting and historical exclusions; scores are in percentage points.
- `scores.csv`: flat table of all 768 scores and requested pretraining/SFT proportions.
- `production/campaign.json`: all attempt/job IDs, frozen input/code identities, requests and checkpoint retention state.
- `production/*review.json`: preflight, pilot and final checks; `smoke/` contains the separate reduced pilot.
- `workflow.json` and `collection-recovery.json`: orchestration history and collector recovery.
- Historical failed attempts remain recorded. Compiler-cache storage failures were retried; collector failures after completed training were recovered by evaluation-only jobs using existing checkpoints.
- Compiler caches became local per job/rank with cleanup. Collector output moved from NFS to `/vast/alili/cs433-stage1-filtered/checkout-results`, with a regular file lock. The intermediate lock-file symlink solution failed and was superseded.
- Concurrency increased from 10 to 15 admitted jobs. Slurm accounting used the documented `scontrol` fallback; host RSS is not asserted when unavailable.
- Scientific code stayed frozen throughout execution. Site orchestration changes are under `runs/`; original controller and tests are included for reproducibility.
- Per-attempt full logs, predictions and evaluation JSON remain on the cluster in `/vast/alili/cs433-stage1-filtered/production/`. Parent checkpoints and the retained top-20 SFT payloads remain in the campaign checkpoint store.

Regenerate and validate this report: `python runs/report_filtered_campaign.py`.
