# Final autonomous campaign — December 17 handoff

Snapshot retrieved after the 12:53 CET status check. **368 completed training
jobs, 401 validated checkpoint evaluations: 294 strict-budget eligible and
107 over-budget exploratory.** There are 382 registered trials; 10 remain
unstarted/conditional and four original training visibility failures remain in
the history. Six original evaluator visibility failures are also preserved.
No active campaign job remained at the snapshot. The last controller terminated
after repeated `squeue` executable-not-found errors; do not interpret that as
completion of every registered candidate.

## Recommended observed candidate

`sft:fp-o-a-60-q13-lr40-b256:296` — **50.414835%** official validation.

| Benchmark | Accuracy |
|---|---:|
| Arithmetic | 95.50% |
| GSM8K Easy | 28.571429% |
| Python Math | 65.50% |
| MBPP Easy | 12.087912% |

Actual lineage: **2.999902738399101e18 FLOPs**, strictly below3e18.
PT parent `overnight-finemath-25-0-60-40-parent`, step7246; FineMath25 60%,
unfiltered CodeParrot40%, d12/width768/context1024. SFT batch256,296 updates,
microbatch8/rank,8 ranks, optimizer warm start, LR fraction0.4, seed42.
Exact q and all commands are in `leaderboards.json` and `initial.json`.

Runner recipe: `runs/reproduce_autonomous_finalist.sh`. An end-to-end replay is
not claimed. The new runner preserves exact data specs/fingerprints and restores
the official tokenizer before preparation. It requires eight ranks for exact
optimizer-lineage reproduction.

Backup eligible candidate: `rl:fp-o-ad-2bed6fde662b17414b80d8:104`,
**50.211473%**, actual lineage **2.927918186124635e18 FLOPs**. These two scores
are close and are selected maxima, not evidence of a significant difference.
Original48.7768% and48.7695% finalists and their independent rollback remain intact.

## Archive

- `scores.csv`, `leaderboards.json`: per-checkpoint scores, eligibility, lineage,
  source/recipe identity and retained payload locations.
- `analysis.json`, `adaptive_review.json`: within-trajectory and regime analysis.
- `state.json`, `initial.json`, `decisions.jsonl`: registrations, attempts,
  settings, scheduling and operational history.
- `preflight.json`: source/reference/data checks, rollback and quota limitations.
- `site-resource-accounting.json`: full-node allocation cost versus active ranks.
  This cluster allocates eight-GPU nodes for every job, including one-GPU eval.
- `report.md` and `science.md`: controller-generated report and initial notes.

Cluster source: `/nfs/alili/CS433-final-autonomous`, revision7e93bc0 plus recorded
site wrappers. Frozen scientific source/manifest hashes remained checked. Site
GPU-visibility wrappers expose the correct ranks without changing scientific code.

## Packaging status at this push

Packaging and official `--submission` validation were submitted as **job222864**.
Target: `/vast/alili/cs433-final-autonomous-20261217/handoff-finalist/package`.
Validation is not yet asserted in this snapshot; inspect the job/result before use.
The package, weights and tokenizer binaries are not in Git. **No official
submission or upload has been performed.** The team retains final selection and
delivery authority. Deadline supplied by team: December17 13:23:30 CET.
