# Autonomous Slurm submission

## Final status

The campaign completed: **24 parents and 768 validated SFT observations**.
See [the archived results](../results/filtered_mixture_campaign/README.md).
Best observed overall score: **35.623953%**, with requested pretraining shares
20% filtered FineWeb, 20% FineMath and 60% CodeParrot.

The original orchestration below was extended during execution:

- `runs/filtered_controller_resume.py` handles validated parents awaiting child
  admission and explicitly requested retries awaiting slots. New failures still stop it.
- Concurrency increased to 15; failed training attempts used fresh attempt IDs.
- Opt-in `runs/cluster_python/sitecustomize.py` puts compiler caches on local disk
  per job/rank. `filtered_worker_with_cleanup.sh` removes inactive campaign caches
  before launch and the current job's caches at exit.
- The collector's NFS lock did not synchronize across nodes. A lock-file symlink
  to VAST was rejected by filelock. The final fix moved the entire checkout results
  directory to VAST (keeping an NFS backup), with a regular lock file.
- `recover_filtered_results.py` registered 15 evaluation-only recoveries from
  completed SFT checkpoints. All 768 logical experiments now have valid scores;
  19 historical unsuccessful attempts remain in the archive for audit.
- Final controller: `219645`; persisted workflow stage: `finished`.

The recovery scripts are incident-specific records, not commands to rerun on the
completed campaign. Frozen scientific source identities were verified throughout.

## Initial submission

The user requested the full reviewed workflow to survive closing the agent.
Dedicated checkout: `/nfs/alili/CS433-filtered-mixture`, branch
`filtered-mixture-campaign`. Tokenizer and reviewed manifest hashes matched the
runbook. Catalog reports 15/64/10 FineWeb/FineMath/CodeParrot shards.

Submitted jobs:

| Job | Purpose | Dependency |
|---|---|---|
| 218901 | Reviewed FineWeb preparation `fineweb_edu2_joint15` | none |
| 218902 | FineMath64 preparation and CodeParrot10 verification | none |
| 218904 | Production/smoke initialization and official capacity measurement | afterok 218901,218902 |
| 218905 | Autonomous CPU controller | afterok capacity and orchestration tests |

`runs/slurm_filtered_prepare.sh` wraps the runbook commands. The new
`scripts/filtered_cluster_controller.py` and `runs/slurm_filtered_controller.sh`
handle orchestration only. Existing recipe, filters, tokenization, scheduling,
SFT calibration, benchmark and campaign algorithms are unchanged.

The controller validates capacity (only the runbook's FineWeb/CodeParrot
below-target exceptions are accepted), freezes both campaigns, launches smoke,
checks existing compatibility/benchmark validation, then runs the production
pilot. Before approval it checks valid pilot observations and maximum aggregate
input-mixture error <= 0.2 percentage points. It archives runtime, GPU-memory log
evidence, exposure and ledgers. Host RSS may remain unavailable with broken site
accounting; this limitation is recorded rather than inventing a measurement.
On success it approves and launches both tranches (24 parents, 768 SFT children).
Any failed/ambiguous execution or validation blocks subsequent progression and
records the error; there is no automatic scientific-setting change or failed-job retry.

To outlive the CPU partition's four-hour limit, the controller submits a successor
after three hours, depending on its own successful completion, using the persisted
workflow stage and existing campaign state. GPU jobs remain separate allocations.

Evidence and status:

- `/vast/alili/cs433-stage1-filtered/workflow.json`
- `/vast/alili/cs433-stage1-filtered/controller-*.log`
- `/vast/alili/cs433-stage1-filtered/{production,smoke}/campaign.json`
- `/vast/alili/cs433-stage1-filtered/{production,smoke}/*-autonomous-review.json`

No later Python edits in the deployed checkout after preflight: source fingerprints
include the controller. Resume a stopped controller with the same script only after
investigating the recorded error.
