# Overnight controlled filtering — partial final results

**96/96 existing-parent SFTs completed; 421 new screening SFTs completed; 79 reused comparisons; 80 SFTs unresolved.**
**No D* frozen, no Campaign 3 grid launched, no new Bayesian acquisition batch launched.**

The overnight decision was deferred at the 04:30 cutoff on December 16. No jobs were active at the final December 16 afternoon status check.

## Best observed screening checkpoint

**46.4105%** — `overnight-finemath-75-0-80-20-q03`.
Pretraining: **0% FineWeb / 80% FineMath filtered at native score ≥3.6875 / 20% CodeParrot**.
The threshold retained approximately 75.83% of reference capped capacity before rebuild. This is a checkpoint maximum, not the winning filter by mean paired performance.

| Benchmark | Accuracy |
|---|---:|
| mbpp_easy | 9.8901% |
| python_math | 61.0000% |
| arithmetic | 85.5000% |
| gsm8k_easy | 29.2517% |
| overall | 46.4105% |

The original 37.4921% candidate, the 44.4904% reference-parent transfer and strong screening candidates have protected copies on the cluster. The archive contains their metadata/checksums, not weight payloads.

## Matched filtering results

Each row compares the same 18 distinct SFT recipes with its reference. Differences are percentage points. These are correlated children on shared parents, not 18 independent pretraining replications.

| Treatment | Reference | Mean Δ | Median Δ | Wins / losses |
|---|---|---:|---:|---:|
| finemath-90-0-100-0 | finemath-reference-0-100-0 | -0.963 | -1.132 | 5 / 13 |
| finemath-75-0-100-0 | finemath-reference-0-100-0 | -1.311 | -1.544 | 6 / 12 |
| finemath-50-0-100-0 | finemath-reference-0-100-0 | -0.568 | -0.738 | 8 / 10 |
| finemath-25-0-100-0 | finemath-reference-0-100-0 | +2.181 | +2.321 | 15 / 3 |
| finemath-75-0-80-20 | finemath-reference-0-80-20 | +1.179 | +1.403 | 11 / 7 |
| finemath-50-0-80-20 | finemath-reference-0-80-20 | +0.274 | +0.460 | 10 / 8 |
| fineweb-2p5-5-95-0 | fineweb-reference-5-95-0 | -0.274 | +0.047 | 10 / 8 |
| fineweb-3p5-5-95-0 | fineweb-reference-5-95-0 | +0.541 | +0.689 | 13 / 5 |
| fineweb-2p5-10-90-0 | fineweb-reference-10-90-0 | -0.556 | -0.328 | 7 / 11 |
| fineweb-2p5-20-80-0 | fineweb-reference-20-80-0 | -0.498 | -1.587 | 4 / 14 |
| fineweb-3-20-80-0 | fineweb-reference-20-80-0 | -0.638 | -1.359 | 5 / 13 |
| codeparrot-2p5-0-90-10 | codeparrot-reference-0-90-10 | +0.269 | +0.392 | 9 / 9 |
| codeparrot-1p75-0-80-20 | codeparrot-reference-0-80-20 | -0.336 | -0.705 | 8 / 10 |
| codeparrot-2-0-80-20 | codeparrot-reference-0-80-20 | -0.731 | -0.862 | 5 / 13 |
| finemath-25-0-80-20 | finemath-reference-0-80-20 | +2.231 | +2.768 | 15 / 3 |
| finemath-25-0-60-40 | finemath-reference-0-60-40 | +3.032 | +2.378 | 15 / 3 |
| finemath-25-confirm-0-100-0 | finemath-reference-confirm-0-100-0 | +1.344 | +1.641 | 12 / 6 |

FineMath25 retains about 26.69% capped mass (native threshold 4.21875). It improved mean scores at FM shares 100%, 80% and 60%, and on an independent pure-FM confirmation pair. This supports further review, not a retroactive claim that D* or the main grid ran.

## Failures and scientific limitations

- Seven completed parent computations initially ended with NFS shell `Stale file handle` errors. Explicit recovery checked weights, all eight optimizer shards, dataset/tokenizer identities, ledger and payload hashes; original failed Slurm evidence was retained.
- Four recovered parents still could not admit compatible SFT runs: FineWeb ≥3 at 5/95/0 and 10/90/0, CodeParrot ≥1.75 and ≥2 at 0/90/10. All 20 children for each failed on `Reuse requires the original domain validation builds and settings`. The operational fix was insufficient; those 80 results are not successful observations.
- Early domain-loss probes used treatment-specific corpora; later ones used fixed reference corpora. Do not pool those losses as if measured on the same documents. Official benchmark settings remained common. Exact per-attempt settings are exported.
- Reference-collection Task C fit covers 920 compatible observations only. Screening records have different dataset identities and were not pooled into that fit. No new-collection surrogate was fit.
- Size-matched random-retention controls and combined-filter trials were not executed. The 35-point grid is an unlaunched backlog. Independent pure-FM filter confirmation used seed 42, measuring execution rather than cross-seed variability.
- `HANDOFF.md` is the scheduled morning snapshot; this README and `summary.json` explicitly report final unresolved failures. A controller label `current_backlog_complete` includes terminal failures and does not mean every planned experiment succeeded.

## Archive layout

- `attempt-export.json`: all 540 direct runner attempts, including historical failures; exact configs, scores, lineage, exposure, runtime and cluster artifact hashes.
- `screening_scores.csv`: 421 successful new screening executions. Reused results remain in `screening-workflow.json` / `screening-comparisons.json`.
- `paired_comparisons.csv`: all 17 completed matched comparisons and benchmark deltas.
- `reference-campaign/`: 920-observation export, campaign state, accepted manifest and extensions.
- `analysis/`, `prepared/`, `retention.csv`, `exposure-curves.svg`: native-score provenance, official-token capacities, thresholds/ties, exact prepared manifests and rank effects.
- `panel.json`, `filter-confirmation-plan.json`, `grid-backlog.json`: fixed recipes, confirmation plan and deferred grid.
- `parent-recovery.json`, state backups and `screening-workflow.json`: recovery and scheduling history.
- `protected/`: protected candidate provenance/checksums; `reevaluations/`: two exact checkpoint reevaluations reproduced outputs and correctness.
- Full checkpoints, optimizer states, logs and per-question prediction files remain under `/vast/alili/cs433-overnight-20261215/` and `/vast/alili/cs433-stage1/`.

Rebuild/check tables: `python runs/report_overnight_results.py`. Site-specific launch/recovery scripts are historical execution records, not commands to rerun blindly.
