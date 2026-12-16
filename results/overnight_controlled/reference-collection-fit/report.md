# Task C — Production observations

Campaign `joint_mixture_filtered`, design `stage1-2fe5b0541c1773027fa8`. Pretraining scheduler `capped_crop_compensated`.

920 compatible observations across 30 physical parents, 25 requested p mixtures and 297 requested q mixtures. The exclusion ledger contains 19 records.

| Tranche | Planned in available manifest | All compatible | Stage 1 compatible |
|---|---:|---:|---:|
| mandatory | 743 | 743 | 648 |
| optional | 177 | 177 | 120 |

Fitted model **separable / strong** (GLS feature rank 26/26). Rank and conditioning describe the design. Priors can regularize directions weakly informed by observations.

## Matched variance estimates in pp²

| Component | Raw | Fitted | Groups | df | Fit source |
|---|---:|---:|---:|---:|---|
| parent | 0.4088 | 0.4088 | 4 | 5 | matched parents |
| child | 1.5012 | 1.5012 | 57 | 57 | matched repeats |

Parent contrasts use matched common q and subtract conditional SFT noise. The small number of independent parent contrasts limits precision. Prediction intervals condition on the fitted variances and selected model.

## Grouped model comparison

| Model / prior | Mean RMSE | p holdout | Parent holdout | q holdout | q on known parent |
|---|---:|---:|---:|---:|---:|
| linear / regular | 5.280 | 5.187 | 5.179 | 5.475 | 5.436 |
| linear / strong | 5.280 | 5.187 | 5.178 | 5.475 | 5.436 |
| separable / regular | 3.802 | 3.587 | 3.534 | 4.285 | 4.269 |
| separable / strong | 3.800 | 3.599 | 3.542 | 4.260 | 4.236 |
| joint / regular | 3.831 | 3.593 | 3.490 | 4.412 | 4.395 |
| joint / strong | 3.825 | 3.602 | 3.494 | 4.377 | 4.352 |

RMSE in pp. Metrics used for model selection describe these folds. Generalization needs a separate test.

## Best observed runs and fitted expectations

Highest observed run **44.490 pp**, `joint_mixture_filtered-3b533e788a3b1b5563e5-a01`, p=[0.05, 0.95, 0.0], q=[0.014495523992048292, 0.17841766977464094, 2.0080848878612596e-08, 0.6630664845518779, 0.14379045056255257, 0.00022985103803150724].
Highest fitted population mean among observed mixtures **35.725 pp** (posterior SD 0.329), p=[0.0, 1.0, 0.0], q=[0.005, 0.4064351593227594, 0.25616171516895936, 0.22606199977401442, 0.1023463515040763, 0.003994774230190513].
The fitted comparison covers observed mixtures. The surrogate alone cannot establish the optimum.

| Retained according to export | Official overall pp |
|---|---:|
| `joint_mixture_filtered-3b533e788a3b1b5563e5-a01` | 44.490 |
| `joint_mixture_filtered-7a17a7c897b98d735a30-a01` | 42.966 |
| `joint_mixture_filtered-4e9700685d134e7039f4-a01` | 42.580 |
| `joint_mixture_filtered-e13ff7c2cadad1dc92c7-a01` | 41.976 |
| `joint_mixture_filtered-235e4fc413046e1ea160-a01` | 40.630 |

## Diagnostics

See `diagnostics.json` for interval coverage, widths, ranking, group residuals, subset scores, domain losses, requested-versus-realized exposure, and variance sensitivity on the observed mixtures.
Population predictions outside 0–100 at observed mixtures: 1 means and 2 intervals. Gaussian predictions are unbounded.
For q holdouts, interval coverage by parent availability combines conditional intervals on known parents with fresh-run intervals on unseen parents.

Plots require enabled plotting and available grouped predictions.
