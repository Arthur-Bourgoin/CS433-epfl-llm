# Model scale and pretraining/SFT allocation study

## Archived snapshot

See [the partial results and exact SFT confirmation](../results/size_budget_ablation/README.md).
At December 16 23:42 CET: 15/16 parents and 17/19 SFT completed; two SFT await
the last parent. No new completed configuration improves on its historical reference.
The separately requested same-parent best-recipe SFT repeat (job221959) scored
45.2912%, versus 48.7768% originally; this is not an independent parent repeat.

All remaining work was queued via job221927 with serial lane dependencies
(15 simultaneous GPU jobs maximum). The monitoring controller resumed as221948.
Exact job IDs/dependencies are archived in `full-queue.json`.

Requested December 16, after the 891-run final SFT campaign. Fixed source aliases:
FineWeb raw score >=2 (`fineweb_edu2_joint15`), native FineMath score >=4.21875
(`overnight_finemath_25`), unfiltered `codeparrot_joint10`. Exact top-five recipes
are recovered from the completed final campaign, not rounded text descriptions.

## Design

- Top two recipes: d10/width640 and d14/width896 at 98% pretraining /2% SFT.
  Four fresh parent/SFT lineages; existing d12 results are the controls.
- Top five recipes: d12/width768 at 95/5, 92/8 and 90/10. Fifteen SFT lineages.
- The third and fourth top-five recipes share the exact p=(0,.85,.15) parent.
  At each allocation, that parent is trained once and shared. Thus the total is
  **16 unique new parents and 19 SFT executions**, with no d12 repeat controls.

| Architecture / allocation | Pretrain steps | SFT steps | Training FLOPs |
|---|---:|---:|---:|
| d10, 98/2 | 11228 | 229 | 2999697238470426624 |
| d14, 98/2 | 4920 | 100 | 2999194260760166400 |
| d12, 95/5 | 7024 | 369 | 2999497017173999616 |
| d12, 92/8 | 6802 | 591 | 2999497017173999616 |
| d12, 90/10 | 6654 | 739 | 2999497017173999616 |

Each horizon is floored independently using the official architecture-dependent
FLOPs per token and fixed 512x1024 global batch. No 5% tolerance is consumed:
every lineage is strictly <=3e18. Data-selection FLOPs remain separate.
At 98/2, exact fractions differ slightly from the historic d12 horizons due to
integer updates. Changing d also changes width at aspect ratio64, so this is a
model-scale study, not a depth-only experiment.

Context1024, tokenizer, seed42, global batch, per-device batch16, optimizer rules,
40-step pretraining warmup, fractional warmdown, calibrated SFT proportion mode
and capped crop compensation stay unchanged. The native width-based LR scaling
remains active. New horizons have independent schedules; no old 98%-budget parent
is extended into an over-budget SFT. Intermediate SFT snapshots at midpoint and
148 where applicable are evaluated after final training with the official solver.

## Execution and deadline

Checkout: `/nfs/alili/CS433-size-budget`.
Artifacts: `/vast/alili/cs433-size-budget-20261216`.
Setup job `221905` passed two budget tests and verified data/tokenizer identities.
Controller `221906` submitted jobs `221907`–`221921` in the initial wave.
Concurrency remains <=15 admitted eight-GPU jobs; Slurm handles shared resources.
The controller persists state and renews before four hours. Failed attempts are
reported, not converted to zero scores or retried silently.

Admission cutoffs: new parents December17 01:00 CET, new SFT December17 03:00 CET.
Already admitted jobs finish normally. Actual completion depends on queue time;
at launch only five compatible nodes were idle. Reserve subsequent time for
candidate verification and submission packaging.

The 48.7768% reference winner has an additional SHA256-verified model/metadata/
tokenizer copy under `protected/reference-best/`. This is a protected rollback
candidate, **not a claim that an official submission package has been generated**.

Key artifacts: `design.json` contains exact p/q, floor calculations and file stamps;
`state.json`, `summary.json`, `observations.json` track outcomes; `executions/`
contains full runner/evaluation artifacts; `protected/` retains final candidates.
Scientific settings are frozen via source and input identities before execution.
