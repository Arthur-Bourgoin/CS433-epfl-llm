# Overnight controlled filtering, December 15–16

## Final execution status (December 16 afternoon)

See [the final archive](../results/overnight_controlled/README.md). The overnight
window ended with 96 existing-parent SFTs and 421 new screening SFTs completed,
79 reused comparisons and **80 unresolved SFT failures**. Seven parent payloads
were explicitly recovered after post-training NFS shell failures, but the later
domain-validation-cache correction failed for four parents' child panels.
The best protected screening checkpoint scored **46.41045%**.
There are 17 complete matched comparisons, including positive FineMath25 results
at 60/80/100% shares and an independent pure-FM confirmation pair.
**D* was not frozen, Campaign 3 was not launched, and no Bayesian batch ran.**
The sections below describe the intended plan and operational mechanisms, not
a claim that all planned phases completed.

## Precedence and stopping rule

The user's consolidated overnight plan supersedes adaptive allocation. **No Task D
proposal generation, posterior-mean acquisition or Thompson training submission.**
Historical adaptive round 1 remains complete and immutable (30 parents / 824 observations).

Cluster start: December 15 2026, 20:20 CET. Cutoffs: D* decision 04:30, new parents
06:00, new SFT 08:00, morning handoff 09:15 on December 16, leaving December 16 for
submission validation and packaging before December 17.

## Storage and provenance

- Local worktree/branch: `/tmp/opencode/overnight-controlled`, `overnight-controlled-filtering`.
- New runner/preparation checkout: `/nfs/alili/CS433-overnight-controlled`.
- Existing-compatible SFTs run through the frozen `/nfs/alili/CS433-filtered-mixture` checkout.
- Artifacts: `/vast/alili/cs433-overnight-20261215`.
- `protected/` contains a SHA256-verified copy of the original best SFT, all eight
  optimizer shards, original parent with optimizer shards, tokenizer and evaluation.
  New observed best candidates are copied under `protected/new-candidates/`.

## Analysis

`overnight_analysis.py` verifies prepared content hashes and tokenizer identity,
joins exact SHA256 text hashes to native FineMath `score` or archived verified
FineWeb/CodeParrot scores, and tokenizes each reference prepared train text once.
`records.parquet` contains hashes, raw scores, BOS-inclusive official lengths,
reference rank and prepared-part mapping. Cap is **1025**, matching `T+1` packing.
The reference total must match the previously measured exact prepared capacity.
Native FineMath scale is measured, not presumed. Score snapshots and raw input
hashes are verified; missing scores fail rather than silently rejecting records.

Threshold statistics are conditional on the prepared reference; subsequent filtered
rebuilds use original raw inputs and the official pipeline, then exact rank capacities
are remeasured before training. Reference rank statistics do not claim to predict
the filtered rebuild's shuffle/rank layout. Ties, lengths and part imbalance are
added in `details.json` without mutating the hashed preparation report.

## Fixed common panel and existing checkpoint work

`overnight_panel.py` freezes 18 distinct canonical q before filtering outcomes:
five strongest distinct historic q plus the historical math anchor; four contrasting
strategies; eight global maximin choices from the existing Task A full-simplex pool.
Two additional exact repeats target the winner and math anchor (seed 42, as required
by the frozen runner). No repetitions counted as distinct coverage.

The fixed panel on six appropriate existing parents yields **96 new executions and
13 reusable comparisons**, including the exact winner on the independent pure-FM
parent and an extra repeat on the original. Existing campaign extension APIs retain
all compatibility checks. The fixed panel contains no model-selected new recipes.

## Controlled screening

All 25 user-specified configurations are represented in `screening-workflow.json`.
Identical reference configurations are shared; exact compatible historic parents
and q observations are reused. Only one source changes in each treatment.
The native FM score and classifier hooks are selection-only and use the unchanged
official preparer. Classifier data FLOPs are recorded separately.

Concrete infrastructure constraint: the campaign initializer requires exactly the
original 24-parent/768-child Stage 1 design and one data identity. Screening varying
datasets cannot be appended as if they were one objective. The site-specific
`overnight_screen.py` orchestrates the existing official `runner_config`, `plan`,
`run_experiment`, completed-checkpoint validation, prepared manifest checks and
dataset-spec verification. It stores separate frozen records for each case. It does
not weaken campaign checks or change protected assignment files.

Workers verify code identity, tokenizer, prepared file stamps, exact parent and eight
optimizer shards, 3e18 lineage budget, completed runner status and 638 predictions.
Historical and screening observations are not pooled for scientific fits.

## D* and restricted grid gate

`overnight_decision.py` requires complete 18-q matched panels at the specified
moderate FM/FW/CP shares before choosing anything. A changed filter must have mean
gain >=1 pp, median >=0.5 pp, and at least 12/18 wins at every required share.
Ties retain reference capacity; mixed gains defer the freeze. This is a conservative
predeclared operational rule, **not an independent-replication significance test**.
The decision is explicitly provisional when parent confirmations are lacking.

At most one changed filter is selected, avoiding an untested multi-filter interaction.
If CP changes, the intended domain is explicitly narrowed to CP <=20%; other points
are deferred, not silently counted complete. New combinations require evidence.

Campaign 3 backlog is the exact 12+9+14 nested grid (35 unique points). Each parent
has 8 strong +12 global shared q, 10 additional global maximin q, 8 local feasible
mass transfers across multiple historical anchors, and 2 exact repeats. Shared
coverage precedes additions and later tranches. Compatible reference/screening parents
can be reused only with exact collection identity and checked checkpoints.

## Unattended execution and limitations

Two Slurm CPU controllers have disjoint GPU admission ceilings (existing work <=8,
screening <=7; combined <=15). When existing work finishes, screening may use 15.
Controllers persist state and submit successors before their four-hour limits.
GPU work is never cancelled solely for a design change. A control-process handover
may be used for operational fixes while leaving useful GPU jobs untouched.

Prepared comparisons, means/medians, benchmark deltas, wins/losses and exposure are
written continuously. No freeze on incomplete panels. Random mass-matched controls,
independent filter-effect parent repetitions and multiple-filter combination trials
are explicit deferred work until matched-panel evidence/resources justify them.
No effect is claimed from those unexecuted controls.

Screening outputs are not yet Task B-normalized campaign observations; the existing
Task C loader must not be bypassed to force a new-D* fit. If compatible normalized
design/observations are unavailable, report the fit limitation instead of pooling
different objectives. Historical 824-row fit remains a separate diagnostic.

Morning handoff: `HANDOFF.md`, `handoff.json`, `retention.csv`, `diagnostics.json`,
`screening-comparisons.json`, exact `cases/*/frozen.json`, `prepared/*.json`, and
per-execution runner artifacts. All statuses are evidence-based, not completion
claims from missing queue entries.

## Submitted jobs and initial measurements

- 220169: protected initial winner (verified complete).
- 220170/220171/220172: FM/FW/CP score and official-token analysis.
- 220173: fixed panel (18 distinct q; 96 new existing-parent children).
- 220231: existing-compatible SFT controller (successor of 220174).
- 220239: screening controller (successor of 220185/220232).
- 220233: conservative D* decision gate (successor of 220206).
- 220208: morning handoff, scheduled December 16 at 09:15 CET.
- 220237: exact new-winner checkpoint reevaluation after existing panel completion.
- 220254: Task C fit on reference-collection observations only, after existing
  panel completion, from the analysis checkout. No acquisition follows this fit.

Latest operational controller successors: screening `220279`, decision `220300`.
Only CPU orchestration jobs were handed over; all useful GPU and preparation work
continued. The handover fixed submission fairness and redundant re-reading of
compatible external observations. The tests now cover the 25-case matrix, missing
score rejection, conservative dataset gate and isolated 35-point/40-SFT grid.

FW reference official capped mass: 1,149,042,326; CP: 442,956,933. At thresholds
FW 2.5/3/3.5 retained reference-layout capped fractions are about 47.45%/20.03%/6.25%.
CP 1.75/2/2.5 retains about 88.07%/72.27%/29.02%. These differ from the earlier
native-token capped statistics and are intentionally recomputed with the fixed
official tokenizer. Exact rebuilt CP capped masses are 389,900,493 /319,620,394 /
127,733,529 respectively. FM native indexing completed; official tokenization is
still running at the initial handoff.

An early transferred SFT produced 44.4904% on the existing p=(.05,.95,0) parent,
with 82.5% arithmetic. It is protected as an observed candidate, not a filter
winner or a reproducibility claim. This did not change the frozen screening panel.

FineMath analysis completed: native score range **3.5–5.125**, official capped
reference mass **5,279,331,110**, worst-rank proxy **5,186,646,368**. Target retentions
90/75/50/25% select inclusive thresholds **3.5625 /3.6875 /3.921875 /4.21875**,
actually retaining **91.3294 /75.8302 /50.7100 /26.6903%** due to score ties.
The 90/75/50 builds are jobs **220308/220309/220310**; the 25% build follows when
preparation capacity frees up. No FineMath classifier was run.
