# Stage 1 — full campaign results

Design: `stage1-7f42caebd263fbb02c53`. Scores are percentage points, mixtures are fractions.

24/24 pretraining parents completed; 732/768 SFT children completed; 36 SFT attempts failed.
Controller states: {'COMPLETED': 756, 'FAILED': 36}. Mandatory and optional tranches were requested.
Failed attempts are excluded, not scored as zero. Log inspection found `OSError: [Errno 116] Stale file handle` in all 36 failed SFT runs.
No retry was launched as part of this result export.

## Best observed configurations

| Rank | Parent | Final score /100 |
|---|---|---:|
| 1 | joint_mixture-P-0-4-1-r01 | 34.7665 |
| 2 | joint_mixture-P-0-4-1-r01 | 33.6069 |
| 3 | joint_mixture-P-0-4-1-r01 | 33.1563 |
| 4 | joint_mixture-P-0-2-3-r01 | 33.0340 |
| 5 | joint_mixture-P-0-4-1-r01 | 32.6416 |
| 6 | joint_mixture-P-1-4-0-r01 | 32.3770 |
| 7 | joint_mixture-P-0-3-2-r01 | 31.8276 |
| 8 | joint_mixture-P-0-1-0-r01 | 31.5574 |
| 9 | joint_mixture-P-0-4-1-r01 | 31.5252 |
| 10 | joint_mixture-P-0-2-3-r01 | 31.2318 |

## Best observed run

Logical ID: `joint_mixture-P-0-4-1-r01-q-1f6db0948794f57534b7-r01`.
Checkpoint tag: `joint_mixture-1e4aa9a18e6cd77de358-a01` (step 148, retained in top20).
Requested pretraining mixture (FineWeb/FineMath/CodeParrot): [0.0, 0.8, 0.2].
Requested SFT mixture:

```json
{
  "gsm8k": 0.5777555113331309,
  "tinygsm": 0.10974098976877517,
  "metamathqa": 0.27301021277243903,
  "mbpp": 0.01,
  "magicoder_filtered": 0.0007046408997279921,
  "smoltalk_filtered": 0.028788645225926834
}
```

Benchmark scores:

```json
{
  "mbpp_easy": 6.593406593406594,
  "python_math": 54.50000000000001,
  "arithmetic": 46.0,
  "gsm8k_easy": 31.97278911564626,
  "overall": 34.766548927263216
}
```

Requested pretraining shares differ from executed shares after packing; consult `pretrain_exposure` in observations.json.
The best run is selected among 732 evaluations, not a confirmed repeat mean. Compare shared SFT configurations and repeat finalists before asserting a robust gain.

## Storage and accounting

Retained successful SFT checkpoints: 20; all parent checkpoints and optimizer shards remain on the shared store.
Recorded exploration compute counts shared parents once. Failed runs may have uncheckpointed compute; see exploration_compute in observations.json.
Full original attempt logs, per-item outputs and retained weights remain under `/vast/alili/cs433-stage1/`.
This directory is a result snapshot. Do not launch a controller from its copied campaign state.
