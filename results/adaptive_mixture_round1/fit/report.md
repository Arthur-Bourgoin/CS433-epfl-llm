# Task C — Production observations

Campaign `joint_mixture_filtered`, design `stage1-2fe5b0541c1773027fa8`. Pretraining scheduler `capped_crop_compensated`.

768 compatible observations across 24 physical parents, 21 requested p mixtures and 260 requested q mixtures. The exclusion ledger contains 19 records.

| Tranche | Planned in available manifest | All compatible | Stage 1 compatible |
|---|---:|---:|---:|
| mandatory | 648 | 648 | 648 |
| optional | 120 | 120 | 120 |

Fitted model **separable / strong** (GLS feature rank 26/26). Rank and conditioning describe the design. Priors can regularize directions weakly informed by observations.

## Matched variance estimates in pp²

| Component | Raw | Fitted | Groups | df | Fit source |
|---|---:|---:|---:|---:|---|
| parent | 0.1421 | 0.1421 | 3 | 3 | matched parents |
| child | 0.8765 | 0.8765 | 48 | 48 | matched repeats |

Parent contrasts use matched common q and subtract conditional SFT noise. The small number of independent parent contrasts limits precision. Prediction intervals condition on the fitted variances and selected model.

## Grouped model comparison

| Model / prior | Mean RMSE | p holdout | Parent holdout | q holdout | q on known parent |
|---|---:|---:|---:|---:|---:|
| linear / regular | 4.622 | 4.526 | 4.480 | 4.860 | 4.819 |
| linear / strong | 4.621 | 4.526 | 4.479 | 4.859 | 4.818 |
| separable / regular | 3.415 | 3.273 | 3.205 | 3.768 | 3.765 |
| separable / strong | 3.409 | 3.270 | 3.202 | 3.757 | 3.752 |
| joint / regular | 3.373 | 3.211 | 3.156 | 3.753 | 3.740 |
| joint / strong | 3.363 | 3.204 | 3.146 | 3.738 | 3.723 |

RMSE in pp. Metrics used for model selection describe these folds. Generalization needs a separate test.

## Best observed runs and fitted expectations

Highest observed run **35.624 pp**, `joint_mixture_filtered-ada7989f1c44775fe059-a01`, p=[0.2, 0.2, 0.6], q=[0.014495523992048292, 0.17841766977464094, 2.0080848878612596e-08, 0.6630664845518779, 0.14379045056255257, 0.00022985103803150724].
Highest fitted population mean among observed mixtures **32.794 pp** (posterior SD 0.274), p=[0.0, 0.8, 0.2], q=[0.18690577017515195, 0.41447241403599855, 0.3829960176890379, 0.01538491627173254, 0.000240869104479069, 1.272359996386152e-08].
The fitted comparison covers observed mixtures. The surrogate alone cannot establish the optimum.

| Retained according to export | Official overall pp |
|---|---:|
| `joint_mixture_filtered-ada7989f1c44775fe059-a01` | 35.624 |
| `joint_mixture_filtered-11a9d281043f0c7bfb07-a01` | 35.217 |
| `joint_mixture_filtered-69b4d7d4c5ead93f98ae-a01` | 34.832 |
| `joint_mixture_filtered-5ad2de5cdc96804b45f4-a01` | 34.669 |
| `joint_mixture_filtered-bd663dcb08a3aad1566b-a01` | 34.537 |

## Diagnostics

See `diagnostics.json` for interval coverage, widths, ranking, group residuals, subset scores, domain losses, requested-versus-realized exposure, and variance sensitivity on the observed mixtures.
Population predictions outside 0–100 at observed mixtures: 0 means and 0 intervals. Gaussian predictions are unbounded.
For q holdouts, interval coverage by parent availability combines conditional intervals on known parents with fresh-run intervals on unseen parents.

Plots require enabled plotting and available grouped predictions.
