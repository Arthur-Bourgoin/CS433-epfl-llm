# Cluster launch — December 17

User explicitly authorized a 12-hour window at 01:23:30 CET and confirmed a
15-job admission limit. Deadline is **2026-12-17T13:23:30+01:00**, with at least
75 minutes reserved (12:08:30 onward), plus each candidate's runtime/queue estimate.
This timestamp is a team instruction, not a claimed portal lookup.

Checkout `/nfs/alili/CS433-final-autonomous` at `7e93bc0`; campaign root
`/vast/alili/cs433-final-autonomous-20261217`; independent rollback
`/vast/alili/final-phase-rollback`. Initial manifest has 300 trials.

Preflight job **222004** passed all nine autonomous tests. Source hashes, SFT
identities and all 15 archived references verified. Both original finalist model
payloads, metadata, completion records and tokenizer were checked and independently
copied by the supplied `preflight --protect` implementation.

Controller **222005** admitted the first SFT wave; RL preparation **222006** uses
the unchanged `scripts.prepare_data --rl` and then reruns preflight. No scientific
Python or protected files modified. Shell wrappers only provide CPU Slurm hosting,
deadline-bounded polling and renewal before the four-hour controller allocation.
Later successors use the same persistent root; no duplicate initialization.

Accounting daemon/association queries remain unavailable. Raw errors are retained
in preflight; documented scontrol fallback is enabled. Filesystem-wide free space
is ample, but this is not represented as a personal quota measurement.

Inspect `report.md`, `status.json`, `leaderboards.json`, `science.md`, and
`logs/controller-*.log`. Keep strict-budget and exploratory lineages distinct.
No submission upload, repository push or protected-code changes are authorized
by this launch. Final source revision stays fixed for workers.

User clarified site semantics: **one job allocates the full eight-GPU node**,
including evaluation and four-rank RL. The site wrapper exposes the requested
scientific GPU subset; allocation cost is eight GPU-hours per node-hour, reported
in `site-resource-accounting.json` and the controller reports. The limit15 is a
node-job admission limit, not a 15-GPU limit. Initial visibility failures occurred
before evaluation/RL compute; original failed Slurm records remain in state.
Explicit identical RL registrations and bounded evaluator retries recover them.
