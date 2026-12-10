# Variance decomposition results

## Protocol and status

All scores are percentage points; variances are squared percentage points. Seeds remain 42.
Inference parents (selection seed 20261210): ['V14', 'V09', 'V05', 'V08', 'V12'].
SFT parents (selection seed 20261211): ['V08', 'V03', 'V02'].

```json
{
  "inference": {
    "completed": 100
  },
  "sft": {
    "completed": 60
  }
}
```

Exclusive-node jobs prevent concurrent benchmark sandboxes sharing CPUs. Inference uses one visible A100; SFT uses eight.
Checkpoint groups are interleaved with a seeded per-round shuffle, not pinned by parent to a node.
See per-run provenance for actual nodes, UUIDs, rank mapping, topology, libraries and start-time concurrency.

## Total variance from original V01–V15

Overall sample variance: 0.78234904 pp²; SD: 0.88450497 pp.

## Components

| Metric | Total | Inference | SFT + inference | SFT (raw) | Pretraining (raw) |
|---|---:|---:|---:|---:|---:|
| overall | 0.782349 | 0.000000 | 0.537822 | 0.537822 | 0.244527 |
| arithmetic | 0.338095 | 0.000000 | 0.634649 | 0.634649 | -0.296554 |
| gsm8k_easy | 3.495016 | 0.000000 | 3.528013 | 3.528013 | -0.032997 |
| python_math | 10.566667 | 0.000000 | 4.611842 | 4.611842 | 5.954825 |
| mbpp_easy | 2.898201 | 0.000000 | 2.218140 | 2.218140 | 0.680060 |

Components are estimated only once all 20 repetitions of every relevant group are complete.
Negative differences are retained as raw estimates; their real-valued SD is undefined, not silently zeroed.
Bootstrap percentile intervals (1,000 draws, seed 20261214) resample parent groups and repetitions; they are exploratory with only three SFT parents.
Additivity/transport of conditional variance across the selected checkpoint groups is an assumption, not guaranteed by the experiment.

## Original physical-node analysis

One-way random-effects ANOVA: between-node component = (MS_between − MS_within)/n0; within-node = MS_within.
Only five nodes and three executions per node: hardware, launch time and execution effects can be confounded.
```json
{
  "groups": 5,
  "n": 15,
  "sizes": [
    3,
    3,
    3,
    3,
    3
  ],
  "MS_between": 0.6324132405246449,
  "MS_within": 0.8423233584347347,
  "between_node_variance_raw_pp2": -0.06997003930336328,
  "within_node_variance_pp2": 0.8423233584347347,
  "effective_group_size": 3.0
}
```

## Runtime and compute

```json
{
  "completed_runs": 160,
  "observed_peak_concurrent_completed_jobs": 7,
  "elapsed_campaign_span_seconds": 7314.437866926193,
  "additional_training_flops": 3.6028044788996506e+18,
  "active_gpu_hours": 77.47103686937932,
  "allocated_gpu_hours": 84.76469182729721,
  "exclusive_node_capacity_gpu_hours": 95.5837258556154
}
```

The expected new SFT compute is 60 × 6.004674131499418e16 = 3.6028044788996506e18 FLOPs. Parent pretraining is reused, not newly charged as exploration.
No original checkpoint is modified. All new SFT weights and optimizer shards are retained.

## Interpretation and recommendations

Zero observed inference score variance; this is not a proof of mathematical determinism.
Compare raw SFT and pretraining components with their bootstrap uncertainty in statistics.json before deciding which stage dominates.
Reuse matched pretrained checkpoints for paired SFT-mixture comparisons, then confirm on several pretrained parents and several independently measured repetitions.
For a target gap Δ pp, a rough independent-arm normal approximation is n ≈ 2(1.96+0.84)²s²/Δ² per arm (80% power); use conditional s² for fixed-parent comparisons and total s² for full recipes. Pilot paired comparisons to estimate the relevant variance; three parents cannot justify a universal repeat count.

## Scoring diagnostics and limitations

outputs.jsonl contains per-item output and correctness. Analysis separates changed outputs from identical-output label disagreements.
The protected evaluator often reduces math responses to the extracted number, so raw generation variation is not fully observable.
Timeout/scoring errors are searched only in existing evaluation logs. A false correctness label alone cannot establish a timeout; the official evaluator may not log the sandbox failure reason.
The historical archive audit checks relevant files byte-for-byte and hashes selected model/optimizer files. Historical exact pip freeze was not recorded; the same environment path is reused and its current packages recorded.

## Submitted cluster jobs

```json
{
  "audit_job": "217330",
  "pilot_job": "217334",
  "inference_array": "217335",
  "pilot_validation_and_sft_launcher": "217336",
  "partition": "champollion",
  "configured_array_concurrency": 15,
  "observed_concurrency_at_submission": 0,
  "initial_state": "All 15 available A100 nodes occupied; inference and pilot pending Priority.",
  "pilot_is_first_sft_repetition": true,
  "note": "59 additional SFT repetitions are submitted only after pilot success; analysis scheduled automatically after both arrays terminate."
}

```
