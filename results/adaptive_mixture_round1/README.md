# Adaptive mixture optimization — round 1 completed

**6 new parent executions + 56 SFT executions, all completed and validated; zero failed attempts in this round.**
**Cumulative: 30 parents, 824 validated SFT observations.**

Best observed score: **37.4921%**, up **1.8681 percentage points** from Stage 1.
The winning pretraining mixture is 100% FineMath, reusing an existing physical parent. Rankings are individual executions, including confirmations, not estimated recipe means.

## Top 10, both rounds

| Rank | Overall % | p: FineWeb / FineMath / CodeParrot (%) | MBPP Easy % | Python Math % | Arithmetic % | GSM8K Easy % | Round |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 37.4921 | 0 / 100 / 0 | 9.89 | 63.50 | 31.00 | 45.58 | 1 |
| 2 | 37.3627 | 0 / 100 / 0 | 7.69 | 61.50 | 34.00 | 46.26 | 1 |
| 3 | 37.0662 | 0 / 100 / 0 | 12.09 | 63.50 | 30.50 | 42.18 | 1 |
| 4 | 36.5933 | 20 / 20 / 60 | 10.99 | 52.50 | 72.00 | 10.88 | 1 |
| 5 | 36.1912 | 0 / 100 / 0 | 12.09 | 61.00 | 29.50 | 42.18 | 1 |
| 6 | 36.1665 | 0 / 100 / 0 | 12.09 | 58.00 | 29.00 | 45.58 | 1 |
| 7 | 35.8613 | 0 / 100 / 0 | 12.09 | 62.50 | 26.00 | 42.86 | 1 |
| 8 | 35.8117 | 0 / 100 / 0 | 8.79 | 66.00 | 29.00 | 39.46 | 1 |
| 9 | 35.6240 | 20 / 20 / 60 | 10.99 | 54.00 | 60.50 | 17.01 | 0 |
| 10 | 35.5110 | 0 / 100 / 0 | 13.19 | 58.50 | 27.50 | 42.86 | 1 |

## Corresponding SFT mixtures

Requested content-token shares (%). Magicoder and SmolTalk use the existing filtered aliases.

| Rank | GSM8K | TinyGSM | MetaMathQA | MBPP | Magicoder | SmolTalk |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5000 | 40.6435 | 35.6162 | 22.6062 | 0.6341 | 0.0000 |
| 2 | 0.5000 | 40.6435 | 33.1162 | 22.6062 | 2.7346 | 0.3995 |
| 3 | 0.5000 | 38.1435 | 35.6162 | 22.6062 | 2.7346 | 0.3995 |
| 4 | 1.4496 | 17.8418 | 0.0000 | 66.3066 | 14.3790 | 0.0230 |
| 5 | 0.5000 | 39.6435 | 35.6162 | 23.6062 | 0.2346 | 0.3995 |
| 6 | 0.5000 | 35.6435 | 35.6162 | 22.6062 | 5.2346 | 0.3995 |
| 7 | 0.5000 | 40.6435 | 30.6162 | 22.6062 | 5.2346 | 0.3995 |
| 8 | 0.0000 | 40.6435 | 35.6162 | 23.1062 | 0.2346 | 0.3995 |
| 9 | 1.4496 | 17.8418 | 0.0000 | 66.3066 | 14.3790 | 0.0230 |
| 10 | 2.5000 | 35.0000 | 40.0000 | 0.5000 | 7.0000 | 15.0000 |

## Batch and model review

- Four exploratory new pretraining mixtures, two independent same-seed parent confirmations; 16 children on these parents, 32 new SFT mixtures on existing parents, eight SFT confirmations.
- Exploratory selection: 25% Thompson sampling, 25% predicted mean, 50% empirical local refinement. Confirmation targets came from observed recipes.
- Task C selected separable/strong; grouped mean RMSE about 3.409 pp. Nominal 90% intervals covered only 35.7–51.3% of held-out results. The local/confirmation allocation reflects this poor calibration.
- Analysis/proposals used Task D revision `fdeb888` in a separate checkout. Training used the original frozen checkout and existing campaign extension mechanism.
- Controller `219794` completed autonomously with concurrency 15, local cache cleanup and VAST collector output.

## Files

- `scores_round1.csv`: 56 new executions; `scores_combined.csv`: all 824 ranked executions.
- `production/`: cumulative observations, campaign state, accepted manifest and registered extension; suitable as a self-contained input to the next Task C fit.
- `round1-observations.json`: normalized new observations only.
- `fit/`: fitted model, diagnostics, out-of-fold predictions and report; `batch/`: reviewed extension, proposal and report.
- `workflow.json`: review decision, controller job and final statuses; `summary.json`: concise machine-readable summary.
- The fit input is the unchanged Stage 1 export at `../filtered_mixture_campaign/production/observations.json`, not the cumulative 824-row export.
- Full per-attempt logs, benchmark predictions and checkpoints remain on the cluster under `/vast/alili/cs433-stage1-filtered/production/` and the existing checkpoint store.

Regenerate/check tables: `python runs/report_adaptive_round1.py`.
