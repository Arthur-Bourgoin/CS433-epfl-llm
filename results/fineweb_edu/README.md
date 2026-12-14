# FineWeb-Edu — final distributions for all 15 shards

**14,817,470 unique texts · 10,336,015,339 full-document tokens.**

Model: `HuggingFaceFW/fineweb-edu-classifier`, revision `284663cbb2dabf9bda30d8f8cc49601251ee1631`.
Jobs `218895` (shards 0–7) and `218899` (shards 8–14) finished; all 16 final worker reports are archived in `partitions/`.

## Counting conventions

- Deduplicate exact text SHA256 hashes across all shards. For the 25,773 hashes shared by both runs, retain the original eight-shard score and occurrence.
- Token weights are the original FineWeb `token_count` of the complete document, without a cap. They are neither nanochat tokens nor the classifier’s truncated 512-token input lengths.
- Scores are raw regression outputs, not probabilities. Rounded scores use `int(round(max(0,min(score,5))))` (Python nearest-even).
- These are raw-corpus statistics before catalog preparation, decontamination and train/validation splitting.

## Rounded-score distribution

| Score | Documents | Document share | Tokens | Token share |
|---:|---:|---:|---:|---:|
| 0 | 1,744,836 | 11.7755% | 491,408,179 | 4.7543% |
| 1 | 9,199,183 | 62.0834% | 6,265,454,614 | 60.6177% |
| 2 | 3,022,891 | 20.4009% | 2,700,912,788 | 26.1311% |
| 3 | 742,837 | 5.0133% | 760,381,241 | 7.3566% |
| 4 | 106,954 | 0.7218% | 117,184,049 | 1.1337% |
| 5 | 769 | 0.0052% | 674,468 | 0.0065% |

## Raw-score distribution (bin width 0.25)

Document-weighted mean: **1.2011**. Token-weighted mean: **1.3891**.
Observed range: [-0.983706, 5.082856].

| Interval [lower, upper) | Documents | Document share | Tokens | Token share |
|---|---:|---:|---:|---:|
| [-1, -0.75) | 26 | 0.000175% | 3,271 | 0.000032% |
| [-0.75, -0.5) | 1,095 | 0.007390% | 153,729 | 0.001487% |
| [-0.5, -0.25) | 21,696 | 0.146422% | 4,776,335 | 0.046211% |
| [-0.25, 0) | 192,549 | 1.299473% | 37,583,779 | 0.363620% |
| [0, 0.25) | 530,578 | 3.580760% | 117,324,947 | 1.135108% |
| [0.25, 0.5) | 998,892 | 6.741313% | 331,566,118 | 3.207872% |
| [0.5, 0.75) | 1,846,286 | 12.460197% | 943,731,482 | 9.130515% |
| [0.75, 1) | 2,984,076 | 20.138904% | 1,972,393,518 | 19.082726% |
| [1, 1.25) | 2,611,204 | 17.622469% | 1,944,372,604 | 18.811627% |
| [1.25, 1.5) | 1,757,617 | 11.861789% | 1,404,957,010 | 13.592830% |
| [1.5, 1.75) | 1,207,075 | 8.146296% | 1,019,233,415 | 9.860990% |
| [1.75, 2) | 832,565 | 5.618807% | 747,040,261 | 7.227546% |
| [2, 2.25) | 576,725 | 3.892196% | 539,271,211 | 5.217399% |
| [2.25, 2.5) | 406,526 | 2.743559% | 395,367,901 | 3.825148% |
| [2.5, 2.75) | 290,368 | 1.959633% | 291,243,827 | 2.817757% |
| [2.75, 3) | 208,513 | 1.407211% | 214,770,589 | 2.077886% |
| [3, 3.25) | 145,767 | 0.983751% | 151,024,973 | 1.461153% |
| [3.25, 3.5) | 98,189 | 0.662657% | 103,341,852 | 0.999823% |
| [3.5, 3.75) | 59,834 | 0.403807% | 66,009,204 | 0.638633% |
| [3.75, 4) | 31,323 | 0.211392% | 34,594,392 | 0.334698% |
| [4, 4.25) | 12,273 | 0.082828% | 13,203,054 | 0.127738% |
| [4.25, 4.5) | 3,524 | 0.023783% | 3,377,399 | 0.032676% |
| [4.5, 4.75) | 687 | 0.004636% | 601,044 | 0.005815% |
| [4.75, 5) | 79 | 0.000533% | 72,260 | 0.000699% |
| [5, 5.25) | 3 | 0.000020% | 1,164 | 0.000011% |

## Retention: raw score ≥ threshold

| Threshold | Documents retained | Document retention | Tokens retained | Token retention |
|---:|---:|---:|---:|---:|
| ≥ 0 | 14,602,104 | 98.546540% | 10,293,498,225 | 99.588651% |
| ≥ 1 | 8,242,272 | 55.625367% | 6,928,482,160 | 67.032429% |
| ≥ 2 | 1,833,811 | 12.376006% | 1,812,878,870 | 17.539437% |
| ≥ 3 | 351,679 | 2.373408% | 372,225,342 | 3.601246% |
| ≥ 4 | 16,566 | 0.111800% | 17,254,921 | 0.166940% |
| ≥ 5 | 3 | 0.000020% | 1,164 | 0.000011% |

## Retention: rounded score ≥ threshold

| Threshold | Documents retained | Document retention | Tokens retained | Token retention |
|---:|---:|---:|---:|---:|
| ≥ 0 | 14,817,470 | 100.000000% | 10,336,015,339 | 100.000000% |
| ≥ 1 | 13,072,634 | 88.224467% | 9,844,607,160 | 95.245671% |
| ≥ 2 | 3,873,451 | 26.141109% | 3,579,152,546 | 34.627972% |
| ≥ 3 | 850,560 | 5.740251% | 878,239,758 | 8.496889% |
| ≥ 4 | 107,723 | 0.727000% | 117,858,517 | 1.140270% |
| ≥ 5 | 769 | 0.005190% | 674,468 | 0.006525% |

## Reproduction

On the cluster, from `/nfs/alili/CS433-fineweb-edu`, using the classifier Python environment:

```bash
python scripts/fineweb_retention.py
python scripts/fineweb_raw_distribution.py
python scripts/fineweb_token_distribution.py
```

These scripts read completed SQLite snapshots from `/vast/alili/cs433-edu/{joint8-p8,remaining7-p8}/` and raw parquets for token counts. They copy SQLite databases to local temporary storage and write JSON to the cluster results directory.
Archive the three generated `fineweb15-*.json` distributions here, then regenerate the tables locally:

```bash
python -m scripts.report_fineweb_edu
```

Download provenance is in `download_manifest.json` and `edu-remaining7-download.json`; model/input hashes and scoring FLOPs are recorded in each final worker report.
