# Model scale and budget split — partial snapshot

Snapshot UTC: `20261216T224246Z`. **15/16 parents and 17/19 SFT completed** at capture; two SFT await the last parent. No failed experiment in this snapshot.
**No completed new configuration improves on its historical reference.** Pending values are left blank, never replaced by zero.

## Model size (approximately 98/2 training allocation)

| Reference recipe | d10 | Historical d12 | d14 |
|---:|---:|---:|---:|
| Top 1 | 35.8609% | 48.7768% | 43.5702% |
| Top 2 | 37.6691% | 48.7695% | 39.1152% |

## d12 pretraining / SFT budget allocation

| Recipe | Historical ~98/2 | 95/5 | 92/8 | 90/10 |
|---:|---:|---:|---:|---:|
| Top 1 | 48.7768% | 43.7854% | 44.1866% | 37.3566% |
| Top 2 | 48.7695% | 42.1357% | 36.8057% | 42.9060% |
| Top 3 | 48.2259% | 40.0907% | Pending | 43.0718% |
| Top 4 | 48.2098% | 43.3945% | Pending | 33.4162% |
| Top 5 | 47.8435% | 34.4453% | 39.1866% | 42.7418% |

## Separate exact best-recipe SFT confirmation

Job **221959**, `final-fm25-0-90-10-s16-confirm01`: **45.2912%**, versus **48.7768%** originally (**-3.4855 pp**).
Same parent checkpoint and eight optimizer shards, same seed 42, exact p/q, 148-step horizon and optimizer settings. Original winner remains protected.

| Benchmark | Original | Confirmation |
|---|---:|---:|
| arithmetic | 93.5000% | 90.0000% |
| gsm8k_easy | 34.0136% | 28.5714% |
| python_math | 61.0000% | 56.0000% |
| mbpp_easy | 6.5934% | 6.5934% |

This drop illustrates execution variability and selection of maxima. Without independent parent/seed replications, do not interpret the ablation differences as precise average causal effects.

## Protocol and evidence

- Four d10/d14 parent+SFT lineages on the top two recipes, no repeated d12 control pretraining. Depth and width both change (width=64×depth).
- Fifteen d12 allocation lineages on the exact top-five p/q. Top3/top4 share their identical parent for each allocation: 16 unique new parents total.
- Every planned and completed lineage is <=3e18 FLOPs using official architecture-dependent costs. Both stage horizons are floored; no budget tolerance is consumed.
- New pretraining schedules are trained from scratch. No already-98%-budget parent receives extra over-budget SFT.
- Shared global batch, tokenizer/context, optimizer rules and seed. Width-dependent native scaling remains enabled. Intermediate measurements retain their full-run learning-rate schedule interpretation.
- All remaining work was queued via Slurm dependencies, with at most 15 serial GPU lanes. Pending submission is not a reservation of physical nodes.
- `design.json`: exact configurations and reference recipes; `state.json` and `full-queue.json`: scheduling snapshot; `execution-snapshot.json`: runner results, intermediate scores and artifact hashes.
- `scores.csv`: final scores, deltas and benchmark columns; `confirmation/`: exact repeat provenance/results and evaluation evidence.
- Weights, logs and per-problem outputs remain on the cluster. Separate copied winner at `/vast/alili/cs433-size-budget-20261216/protected/reference-best/` is a rollback candidate, not an official submission package.
- Original source paths and snapshot timestamp are recorded in `snapshot.json`. The campaign can progress beyond this archive.

Reproduce tables: `python runs/report_size_budget.py`.
