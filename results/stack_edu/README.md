# CodeParrot — Stack-Edu score distribution

Completed job `218897`: **477,028 documents**, all 10 raw shards of `codeparrot_joint10`.
Model: `HuggingFaceTB/stack-edu-classifier-python`, revision `2b36efbd7a00b5db416d7550c5ad42b561355517`.

All eight SQLite integrity checks passed. Counts, histograms, token totals and thresholds match the final worker reports; partitions have disjoint content hashes.
One vote per unique content hash; here the scored count equals the raw record count. This is the raw corpus, before catalog preparation/train-validation splitting.

## Rounded scores

Official convention: `int(round(max(0,min(score,5))))` (Python nearest-even).

| Score | Documents | Share |
|---:|---:|---:|
| 0 | 19 | 0.0040% |
| 1 | 19,688 | 4.1272% |
| 2 | 319,149 | 66.9036% |
| 3 | 131,505 | 27.5676% |
| 4 | 6,531 | 1.3691% |
| 5 | 136 | 0.0285% |

## Raw regression scores

Mean **2.2734**, median **2.2468**, population standard deviation **0.4843**.
Range **[0.010878, 5.252406]**. Raw scores are not clipped or probabilities.

| Interval | Documents | Share |
|---|---:|---:|
| (-inf,0) | 0 | 0.0000% |
| [0,0.25) | 1 | 0.0002% |
| [0.25,0.5) | 18 | 0.0038% |
| [0.5,0.75) | 157 | 0.0329% |
| [0.75,1) | 1,425 | 0.2987% |
| [1,1.25) | 4,390 | 0.9203% |
| [1.25,1.5) | 13,716 | 2.8753% |
| [1.5,1.75) | 41,078 | 8.6112% |
| [1.75,2) | 75,239 | 15.7724% |
| [2,2.25) | 103,927 | 21.7864% |
| [2.25,2.5) | 98,905 | 20.7336% |
| [2.5,2.75) | 66,935 | 14.0317% |
| [2.75,3) | 37,310 | 7.8213% |
| [3,3.25) | 18,677 | 3.9153% |
| [3.25,3.5) | 8,583 | 1.7993% |
| [3.5,3.75) | 3,814 | 0.7995% |
| [3.75,4) | 1,626 | 0.3409% |
| [4,4.25) | 760 | 0.1593% |
| [4.25,4.5) | 331 | 0.0694% |
| [4.5,4.75) | 111 | 0.0233% |
| [4.75,5) | 18 | 0.0038% |
| [5,+inf) | 7 | 0.0015% |

## Retention by threshold

Rounded and raw thresholds have different meanings; `int_score >= 3` is not `score >= 3`.

| Threshold | Rounded ≥ threshold | Share | Raw ≥ threshold | Share |
|---:|---:|---:|---:|---:|
| 1 | 477,009 | 99.9960% | 475,427 | 99.6644% |
| 2 | 457,321 | 95.8688% | 341,004 | 71.4851% |
| 3 | 138,172 | 28.9652% | 33,927 | 7.1122% |
| 4 | 6,667 | 1.3976% | 1,227 | 0.2572% |
| 5 | 136 | 0.0285% | 7 | 0.0015% |

## Reproduction and provenance

```bash
python -m scripts.summarize_stack_edu \
  --database-dir /vast/alili/cs433-edu/codeparrot10-p8 \
  --reports-dir results/stack_edu/partitions --output results/stack_edu
```

`distribution.json` includes exact statistics, linearly interpolated quantiles, database/report SHA256 hashes, model/data identity and scoring FLOPs. CSV exports contain both histograms and threshold counts. Final worker reports are in `partitions/`.
