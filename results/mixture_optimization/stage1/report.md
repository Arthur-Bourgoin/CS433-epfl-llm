# Stage 1 mixture design

Design `stage1-7f42caebd263fbb02c53`, NumPy design seed `4332026`. Training seed `42`.

The 21 pretraining mixtures give 24 independent parents, including 3 repetitions.
The 260 distinct SFT mixtures give 768 child executions.

| Tranche | Parents | Common SFT | Extra SFT | Repeat SFT | Children |
|---|---:|---:|---:|---:|---:|
| Mandatory | 24 | 480 | 120 | 48 | 648 |
| Optional additions | 0 | 0 | 120 | 0 | 120 |
| Complete | 24 | 480 | 240 | 48 | 768 |

Candidate pool after deduplication: 65,731.

## Common SFT mixtures

| Selection | gsm8k | tinygsm | metamathqa | mbpp | magicoder_filtered | smoltalk_filtered |
|---|---:|---:|---:|---:|---:|---:|
| balanced | 0.16667 | 0.16667 | 0.16667 | 0.16667 | 0.16667 | 0.16667 |
| math_oriented | 0.025 | 0.35 | 0.4 | 0.005 | 0.07 | 0.15 |
| code_oriented | 0.015 | 0.08 | 0.08 | 0.02 | 0.65 | 0.155 |
| without_gsm8k_mbpp | 0 | 0.3 | 0.2 | 0 | 0.3 | 0.2 |
| low_gsm8k_mbpp | 0.005 | 0.245 | 0.2 | 0.001 | 0.249 | 0.3 |
| mbpp_low@0.001 | 0.68947 | 0.0055221 | 0.054165 | 0.001 | 0.18511 | 0.064729 |
| mbpp_low@0.005 | 0.26075 | 0.020639 | 0.004883 | 0.005 | 0.021701 | 0.68703 |
| mbpp_low@0.01 | 0.42826 | 0.0014813 | 0.51877 | 0.01 | 0.00086315 | 0.040625 |
| mbpp_low@0.02 | 0.51873 | 0.3848 | 0.063383 | 0.02 | 0.0089188 | 0.0041631 |
| gsm8k_low@0.001 | 0.001 | 0.071601 | 0.10269 | 0.69429 | 0.029428 | 0.10099 |
| gsm8k_low@0.005 | 0.005 | 0.54404 | 0.035466 | 0.37031 | 0.0026961 | 0.04249 |
| gsm8k_low@0.01 | 0.01 | 0.00010942 | 0.60972 | 0.018846 | 0.35934 | 0.001981 |
| gsm8k_low@0.02 | 0.02 | 0.6703 | 9.8617e-05 | 9.6747e-07 | 0.0015423 | 0.30806 |
| interior | 0.1017 | 0.072001 | 0.50183 | 0.20138 | 0.063953 | 0.059138 |
| interior | 0.064087 | 0.060153 | 0.056053 | 0.36639 | 0.060139 | 0.39318 |
| interior | 0.057553 | 0.076771 | 0.050228 | 0.34543 | 0.40698 | 0.063039 |
| interior | 0.41899 | 0.06887 | 0.069283 | 0.32506 | 0.055089 | 0.062702 |
| broad_face | 0 | 0 | 0.5 | 0 | 0 | 0.5 |
| broad_face | 0.43192 | 0 | 0 | 0.008458 | 0.55963 | 0 |
| broad_face | 0 | 0 | 0 | 0 | 0.4279 | 0.5721 |

Common anchors independently repeated per parent: balanced, low_gsm8k_mbpp.

## Coverage and nominal exposure

SFT uses 77,594,624 positions. The candidate-pool target is 85,437,440 at margin 1.10.

### Common (20 distinct mixtures)

| Source | Min | P05 | P25 | Median | P75 | P95 | Max | Zeros | 0 < q ≤ .02 | q ≥ .50 | Nominal passes P50 / P95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gsm8k | 0 | 0 | 0.005 | 0.041277 | 0.30031 | 0.52727 | 0.68947 | 3 | 6 | 2 | 2.5399 / 32.445 / 42.426 |
| tinygsm | 0 | 0 | 0.0045119 | 0.071801 | 0.25875 | 0.55035 | 0.6703 | 3 | 3 | 2 | 0.033828 / 0.25929 / 0.3158 |
| metamathqa | 0 | 0 | 0.046538 | 0.074642 | 0.25 | 0.52332 | 0.60972 | 2 | 2 | 4 | 0.10959 / 0.76833 / 0.89519 |
| mbpp | 0 | 0 | 0.001 | 0.014423 | 0.2323 | 0.38651 | 0.69429 | 3 | 10 | 1 | 15.683 / 420.27 / 754.95 |
| magicoder_filtered | 0 | 0.00081999 | 0.018505 | 0.066976 | 0.31484 | 0.56414 | 0.65 | 1 | 4 | 2 | 0.20263 / 1.7068 / 1.9665 |
| smoltalk_filtered | 0 | 0.001882 | 0.054976 | 0.1255 | 0.30201 | 0.57785 | 0.68703 | 1 | 2 | 3 | 0.030229 / 0.13919 / 0.16549 |

Nearest-neighbor distances (minimum / median / maximum) 0.1251 / 0.4053 / 0.5020.

Vertices: 0. Selection strata: anchor 5, mbpp_low@0.001 1, mbpp_low@0.005 1, mbpp_low@0.01 1, mbpp_low@0.02 1, gsm8k_low@0.001 1, gsm8k_low@0.005 1, gsm8k_low@0.01 1, gsm8k_low@0.02 1, interior 4, broad_face 3.

### Extra (240 distinct mixtures)

| Source | Min | P05 | P25 | Median | P75 | P95 | Max | Zeros | 0 < q ≤ .02 | q ≥ .50 | Nominal passes P50 / P95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gsm8k | 0 | 0 | 0.003569 | 0.10548 | 0.25158 | 0.56002 | 1 | 18 | 79 | 18 | 6.4909 / 34.461 / 61.535 |
| tinygsm | 0 | 0 | 0.0015986 | 0.10758 | 0.25631 | 0.54507 | 1 | 23 | 67 | 20 | 0.050685 / 0.2568 / 0.47113 |
| metamathqa | 0 | 0 | 0.0016021 | 0.10678 | 0.25311 | 0.56705 | 1 | 22 | 70 | 20 | 0.15678 / 0.83253 / 1.4682 |
| mbpp | 0 | 0 | 0.0049197 | 0.10572 | 0.26713 | 0.61881 | 1 | 17 | 74 | 21 | 114.96 / 672.88 / 1087.4 |
| magicoder_filtered | 0 | 0 | 0.0025486 | 0.08781 | 0.27116 | 0.56405 | 1 | 19 | 69 | 19 | 0.26566 / 1.7065 / 3.0254 |
| smoltalk_filtered | 0 | 0 | 0.0030266 | 0.08553 | 0.27318 | 0.57053 | 1 | 23 | 67 | 19 | 0.020602 / 0.13743 / 0.24088 |

Nearest-neighbor distances (minimum / median / maximum) 0.1919 / 0.2058 / 0.2519.

Vertices: 6. Selection strata: vertices 6, mbpp_low@0.001 4, mbpp_low@0.005 4, mbpp_low@0.01 4, mbpp_low@0.02 4, gsm8k_low@0.001 4, gsm8k_low@0.005 4, gsm8k_low@0.01 4, gsm8k_low@0.02 4, interior 32, unrestricted 170.

### Mandatory (140 distinct mixtures)

| Source | Min | P05 | P25 | Median | P75 | P95 | Max | Zeros | 0 < q ≤ .02 | q ≥ .50 | Nominal passes P50 / P95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gsm8k | 0 | 0 | 0.005 | 0.092085 | 0.23689 | 0.56002 | 1 | 11 | 45 | 11 | 5.6664 / 34.461 / 61.535 |
| tinygsm | 0 | 0 | 0.00058716 | 0.060392 | 0.19955 | 0.52779 | 0.82063 | 18 | 43 | 8 | 0.028453 / 0.24866 / 0.38663 |
| metamathqa | 0 | 0 | 0.00069927 | 0.065396 | 0.25746 | 0.56705 | 0.79307 | 16 | 40 | 13 | 0.096014 / 0.83253 / 1.1644 |
| mbpp | 0 | 0 | 0.0045569 | 0.09243 | 0.31122 | 0.66001 | 1 | 10 | 48 | 16 | 100.51 / 717.67 / 1087.4 |
| magicoder_filtered | 0 | 0 | 0.0035889 | 0.1028 | 0.2828 | 0.59453 | 1 | 12 | 37 | 14 | 0.31103 / 1.7987 / 3.0254 |
| smoltalk_filtered | 0 | 0 | 0.0045644 | 0.098583 | 0.2959 | 0.58767 | 1 | 12 | 34 | 14 | 0.023747 / 0.14156 / 0.24088 |

Nearest-neighbor distances (minimum / median / maximum) 0.1251 / 0.2123 / 0.3713.

Vertices: 4. Selection strata: anchor 5, mbpp_low@0.001 3, mbpp_low@0.005 4, mbpp_low@0.01 3, mbpp_low@0.02 3, gsm8k_low@0.001 2, gsm8k_low@0.005 3, gsm8k_low@0.01 4, gsm8k_low@0.02 3, interior 19, broad_face 3, vertices 4, unrestricted 84.

### All (260 distinct mixtures)

| Source | Min | P05 | P25 | Median | P75 | P95 | Max | Zeros | 0 < q ≤ .02 | q ≥ .50 | Nominal passes P50 / P95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gsm8k | 0 | 0 | 0.0038071 | 0.10085 | 0.25504 | 0.56002 | 1 | 21 | 85 | 20 | 6.2058 / 34.461 / 61.535 |
| tinygsm | 0 | 0 | 0.0015986 | 0.10524 | 0.25631 | 0.54507 | 1 | 26 | 70 | 22 | 0.049584 / 0.2568 / 0.47113 |
| metamathqa | 0 | 0 | 0.0017967 | 0.089765 | 0.25311 | 0.56705 | 1 | 24 | 72 | 24 | 0.13179 / 0.83253 / 1.4682 |
| mbpp | 0 | 0 | 0.0045757 | 0.10053 | 0.26713 | 0.61881 | 1 | 20 | 84 | 22 | 109.31 / 672.88 / 1087.4 |
| magicoder_filtered | 0 | 0 | 0.0026955 | 0.08708 | 0.2721 | 0.56405 | 1 | 20 | 73 | 21 | 0.26345 / 1.7065 / 3.0254 |
| smoltalk_filtered | 0 | 0 | 0.0037256 | 0.090961 | 0.27581 | 0.57226 | 1 | 24 | 69 | 22 | 0.021911 / 0.13784 / 0.24088 |

Nearest-neighbor distances (minimum / median / maximum) 0.1251 / 0.2051 / 0.2519.

Vertices: 6. Selection strata: anchor 5, mbpp_low@0.001 5, mbpp_low@0.005 5, mbpp_low@0.01 5, mbpp_low@0.02 5, gsm8k_low@0.001 5, gsm8k_low@0.005 5, gsm8k_low@0.01 5, gsm8k_low@0.02 5, interior 36, broad_face 3, vertices 6, unrestricted 170.

The unique pretraining lattice has nearest-neighbor distance 0.28284 at the closest pair.
The analysis JSON includes exact fixed-level counts, full distance quantiles and candidate-pool weight distributions.
The parent CSV lists requested demand and capacity flags. Nominal SFT passes use the position budget.
Candidate weights use the larger T+1 pool target. Realized exposure requires training instrumentation.

## Structural diagnostics

| Design | Model | Shape | Rank | Raw condition | Scaled condition | Scaled min singular value |
|---|---|---:|---:|---:|---:|---:|
| common_only | linear | 480 × 8 | 8 | 14.347 | 2.79 | 9.6174 |
| common_only | separable | 480 × 26 | 25 | — | — | 4.9123e-15 |
| common_only | joint | 480 × 36 | 35 | — | — | 5.0709e-15 |
| mandatory | linear | 648 × 8 | 8 | 14.525 | 2.7628 | 11.369 |
| mandatory | separable | 648 × 26 | 26 | 283.81 | 42.302 | 1.1417 |
| mandatory | joint | 648 × 36 | 36 | 292.21 | 51.671 | 1.0904 |
| full | linear | 768 × 8 | 8 | 14.53 | 2.7733 | 12.309 |
| full | separable | 768 × 26 | 26 | 257.21 | 38.152 | 1.3647 |
| full | joint | 768 × 36 | 36 | 264.62 | 46.502 | 1.3077 |

Condition is undefined for column-rank deficient designs. Center and divide nonconstant features by their population SD while preserving the intercept at one. Use the SVD tolerance `max(n, d) × eps(float64) × largest singular value`. Full spectra and column scaling are in the analysis JSON.

| Mandatory extra slots per parent | SFT rows | Joint rank | Scaled condition |
|---:|---:|---:|---:|
| 0 | 528 | 35 | — |
| 1 | 552 | 36 | 93.288 |
| 2 | 576 | 36 | 79.443 |
| 3 | 600 | 36 | 72.277 |
| 4 | 624 | 36 | 67.612 |
| 5 | 648 | 36 | 51.671 |
| 6 | 672 | 36 | 49.825 |
| 7 | 696 | 36 | 48.503 |
| 8 | 720 | 36 | 47.892 |
| 9 | 744 | 36 | 46.765 |
| 10 | 768 | 36 | 46.502 |

Mandatory joint ranks after omitting one complete parent range from 36 to 36.
Largest scaled condition among full-rank omissions: 64.996.
These diagnostics treat rows as a matrix. Shared-parent covariance affects statistical efficiency.

## Exploration cost and wall time

| Design | Training FLOPs | Parent waves | Child waves | Optimistic hours | Measured-child hours |
|---|---:|---:|---:|---:|---:|
| Common + repeats | 1.02261223e+20 | 3 | 53 | 9.09 | 15.19 |
| Mandatory | 1.09466832e+20 | 3 | 65 | 9.79 | 17.27 |
| Complete | 1.16672441e+20 | 3 | 77 | 10.49 | 19.35 |

Assumes 10 simultaneous jobs, 120 minutes per parent and 3.5 or 10.4 minutes per SFT child plus evaluation.
Waves are sequential without queue, domain-probe or failure overhead. The 10.4-minute child scenario comes from independent SFT repeats. The 3.5-minute case is an optimistic historical boundary estimate.
