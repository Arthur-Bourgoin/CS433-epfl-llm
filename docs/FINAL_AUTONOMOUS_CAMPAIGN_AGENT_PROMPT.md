# Execution prompt for Rayane’s cluster agent

You are authorized by the project team to launch, operate and autonomously extend the CS-433 final experimental campaign on the authorized cluster. Your primary goal is a better **submission-eligible** model before the course deadline. Run useful experiments concurrently, inspect results as they arrive, and continue the research loop beyond the frozen batch whenever evidence, resources and time support it. You may adjust operational settings and register new experiments. Keep the official algorithms and existing finalist models protected. Do not send the official submission, push the repository, or modify protected code as part of this campaign.

## Rules and starting evidence

The project is EPFL CS-433 Project 2, Build Your Own Language Model under a Compute Budget. Use the official `project_description_BuildYourOwnLLM.pdf` and `README.md` as the source of truth. The published handout states **17 December 2026** as the submission date. **Obtain the exact cutoff and timezone from the course portal** or an explicit team instruction before live admission. The date alone does not establish a time of day. Pass it as an ISO timestamp with UTC offset. The initial reserve is 75 minutes for compliance, verification and handoff. Increase it if an end-to-end replay, queue delay or cluster problems make that necessary.

- Final weights must descend from random initialization. The strict lineage budget is **3e18 FLOPs** across PT, SFT and RL, using the official ledgers. Apply the strict cap even if the official evaluator displays a numerical tolerance.
- Use the unchanged catalog, preparation pipeline, tokenizer, official solver and official validation. Do not train on evaluation examples, synthetic additions or external corpora. The fixed RL algorithm, source definitions, reward and exclusions stay unchanged. Declare data-model FLOPs separately. Read the protected file list in README §7.
- You may run exploratory checkpoints over the submission budget. Label their actual cost. Never promote an over-budget checkpoint into the eligible leaderboard. An earlier checkpoint from a long trajectory can qualify if its own verified lineage fits, even if later updates don’t.
- Compare Arithmetic, GSM8K Easy, Python Math and MBPP Easy separately as well as overall. Avoid tuning individual validation examples. Selection across hundreds of runs raises winner-selection bias. Preserve standout models, then distinguish a saved best observation, a replicated recipe and a causal result.

### Keep the original fallback available

The two best archived models are **48.7768%** and **48.7695%**. Each final ledger is approximately `2.999903e18` FLOPs.

| Model spec | Main PT recipe | Archived benchmark |
|---|---|---:|
| `sft:final-fm25-0-90-10-s16:148` | FineMath25/CodeParrot 90/10, 7,246 PT updates | 48.7768% |
| `sft:final-finemath-25-0-60-40-s13:148` | FineMath25/CodeParrot 60/40, 7,246 PT updates | 48.7695% |

Their archived root was `/vast/alili/cs433-stage1/data/chatsft_checkpoints/`, with `model_000148.pt`, `meta_000148.json` and `runner_000148.json` under each tag. The original hashes and tokenizer identity are frozen in `results/final_sft_exploration/protected/` and the manifest. Archived paths are evidence, not proof of today’s live storage. The preflight must hash-verify the live finalists and an independently stored rollback pair, including the tokenizer and archived completion records. Keep originals, rollback, protected provenance and the required PT optimizer shards for the duration. Never overwrite or delete any of them. A campaign budget label is not final submission verification. Keep the archived reproduction lineages and supported evaluation commands available.

Read these files first for historical context, then verify the archive records underlying any decision.

- `docs/PROJECT_OVERVIEW.md`, `docs/FINAL_SFT_EXPLORATION_WEB_REPORT.md`, and `results/final_sft_exploration/mbpp_sweep.csv`. The two best mixtures used 66.31% and 40% MBPP respectively. Pure MBPP was poor and background composition mattered. Exact q03 and the rounded winning variant are distinct recipes.
- `docs/DEEP_PRETRAINING_SFT_INVESTIGATION.md` and `docs/NEXT_SFT_CAMPAIGN_INVESTIGATION.md`. SFT optimizer state and microbatch order matter. Changing horizon changes both calibrated pool size and schedule. The Muon ramp acts over 300 optimizer updates. Track the difference between a batch regime and a pure gradient-noise intervention.
- `docs/RAYANE_CAMPAIGN_AUDIT.md`, `results/size_budget_ablation/execution-snapshot.json` and `results/size_budget_ablation/scores.csv`. The archived best new allocation endpoint was ~44.19%. 11 of 13 evaluated d12 allocation finals improved over their own step 148, but some late trajectories regressed. A same-recipe repeat of the winner scored ~45.29%. Do not treat marginal differences as reliable. Recheck Slurm jobs 221928, 221940 and 221943 at preflight. The 85/15 6,802-step parent remains outside the frozen execution list until its live identity and outputs are verified.
- `docs/FINAL_PHASE_CAMPAIGN_PROPOSAL.md` and `docs/FINAL_PHASE_EXPANDED_RUNBOOK.md` for the earlier design rationale. **Use this document and `configs/experiments/final_autonomous.json` for actual launch.** Do not run the earlier frozen manifests or their admission commands in parallel.

## Initial 300 candidates

| Arm | Count | What it tests |
|---|---:|---|
| A | 84 | Fixed 77,594,624 SFT token positions at 512 × 148, 256 × 296, 128 × 592 or 64 × 1,184. Existing 0.1–0.8 levels, matched 1.2 comparisons, and selected 5% warmup/fresh-optimizer contrasts. Original d12 parents. |
| B | 130 | 70 on the five verified-in-archive short d12 parents at 6,654/6,802 PT steps, 36 full-batch trajectories at 400/800/1,200 SFT updates on the original 7,246-step parents, and 24 alternative legal batch/horizon/headroom recipes. |
| D | 66 | 22 family-wide global/regime runs, 18 controlled source substitutions, 12 cross-parent transfers of broad families, and 14 longer full-batch MBPP doses across two alternative backgrounds on the original 60/40 parent. |
| C | 14 | Six early official RL pilots at 5M counted tokens, including four on the two strongest policies. Eight 10M/20M follow-ups are gated on a positive initial-policy signal. |
| F | 6 | Existing d14 Q1/Q2 parents with better LR exploration when d12 stalls. No fresh PT is in the initial manifest. |

The ordered SFT vector is **GSM8K / TinyGSM / MetaMathQA / MBPP / Magicoder filtered / SmolTalk filtered**. The D panel covers MetaMath–TinyGSM–MBPP, MetaMath–Magicoder, low/zero-MBPP backgrounds and smaller GSM8K/SmolTalk complements. The global panel uses geometry from 560 distinct historical vectors without using past scores as new observations under changed regimes. Start with a mix of A, B, D and C. High-priority novel eligible mixtures are 592 × 128 at LR 0.4. The 800 × 512 counterparts and early 1,200 × 512 jobs test whether those gains or weaknesses change with longer exposure.

The worker scores the final checkpoint and explicitly nominated intermediate steps. Save and score extra intermediates only when they help distinguish a late reversal, legal early checkpoint or salient learning-curve change. For over-budget RL, the dispatcher also considers the latest recorded within-budget intermediate. The d12 full-batch SFT caps are 148 on the original parents, 592 on 6,802-step parents and 740 on 6,654-step parents. Use actual ledgers for ranking.

## Start and operate

Use a verified checkout of the team’s updated branch, an approved cluster login/controller host and the known Python environment. Stay on the same source revision while jobs are queued. The manifest hashes the workers, toolkit and relevant pipeline files. Check current cluster limits and current account/partition/QOS. Prefer four-rank RL, eight-rank SFT and genuine one-GPU evaluation when live policy and CPU allocations support it.

```bash
# From the repository root, with the verified cluster Python environment active.
# Set CS433_SUBMISSION_DEADLINE to the course portal timestamp with an offset.
: "${CS433_SUBMISSION_DEADLINE:?Set the verified ISO deadline with timezone}"
: "${CS433_JOB_LIMIT:?Set the verified current Slurm allocation limit}"

BASE=/vast/alili/cs433-stage1/data
BACKUP=/vast/alili/final-phase-rollback
CAMPAIGN=/vast/alili/cs433-final-autonomous-20261217
M=configs/experiments/final_autonomous.json
PY=python

# Once only. Later restarts use the same CAMPAIGN root.
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" init \
  --manifest "$M" --base "$BASE" --backup "$BACKUP" \
  --deadline "$CS433_SUBMISSION_DEADLINE" --limit "$CS433_JOB_LIMIT" \
  --partition champollion --gpu-type nvidia_a100-sxm4-80gb \
  --eval-slots 4 --rl-slots 2 --min-free-gib 110 --reserve-minutes 75 --cleanup

# CPU-only preview, then storage, source, optimizer, rollback and scheduler verification.
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" run --dry-run
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" preflight --protect

# First live admission pass. Review returned job IDs and the saved reports.
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" run --once

# Start continuous operation inside an approved persistent tmux/session.
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" run --poll-seconds 45

# Alternatively, where site policy allows a detached login-host controller:
# nohup "$PY" -m runs.final_autonomous --root "$CAMPAIGN" run --poll-seconds 45 \
#   </dev/null >>"$CAMPAIGN/controller.log" 2>&1 &
```

Specify `--account` or `--qos` during initialization if the site requires them. Use `--cleanup` only for campaign-owned tensors under the policy below. The base path, checkpoint inventory, queue, quota and slot count must be verified before scaling. Historical 15-job concurrency is context, not a live guarantee. The preflight stores Slurm quota/association output, partition GPUs, pending ablation artifacts, free space and all available references in `preflight.json`. Read it even if the aggregate readiness flag is false. Readiness is per input and RL mode, so a missing optional parent or missing code-RL preparation need not block SFT or math-only work.

If official RL data are missing, use only `python -m scripts.prepare_data --rl` with the verified `NANOCHAT_BASE_DIR`, from an authorized network/data-preparation allocation. Existing prepared sources should be reused. Rerun `preflight` after preparation. Keep the initial model backups and hashes intact. Re-run preflight after recovering a missing parent or moving the cluster checkout, and check new state paths before resuming.

The controller reserves eval and RL capacity, counts the current user’s jobs in the partition, and interleaves ready training arms. It requests evaluation only after Slurm records successful training and the worker result verifies. This is the dependency mechanism. Both concurrent training and eval can be active. Prefer output validation over blindly chaining training and evaluation. Use an actual 1-GPU partition or shared node when allowed, and watch CPU pressure on official code-validation subprocesses. Raise admission only after observing queue and storage behavior.

```bash
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" status
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" set-limits \
  --limit "$CS433_JOB_LIMIT" --eval-slots 4 --rl-slots 2
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" pin --tag CHECKPOINT_TAG
```

Lowering a limit pauses new admissions. It does not cancel active jobs. Pin a campaign-owned policy before using it outside the managed queue. The controller applies live filesystem free space as an admission floor and saves raw quota observations. Review personal/site quotas separately, since filesystem-wide free space is not necessarily your quota. Watch save latency, compiler caches, inode usage, CPU allocations and evaluator backlog. The archived full d12 SFT checkpoint occupies about 1.97 GiB. Keep space for in-flight snapshots and any failed attempts. Move diagnostic outputs to approved shared storage when necessary.

## Recovery, retention and timeline

The shared state root is the source of truth. `state.json` records attempts, Slurm identities, registrations, limits and pins. Each physical attempt gets an immutable manifest in `manifests/`, log files in `slurm/`, and a unique payload tag plus execution directory under `runs/`. The controller holds a shared lock while admitting work. It writes submission intent before `sbatch` and adopts a missing job ID only when Slurm returns a unique match for its deterministic job name. An ambiguous intent remains blocked for that attempt. Never delete its receipt or reissue the same submission based solely on absence from `squeue`. Check `sacct` or the supported `scontrol` fallback. Continue independent work.

If interrupted, return to the same checkout and run the same `run` command with the **same shared root**. Use `status` for a read-only evidence rescan and regenerated dashboards. Do not reinitialize or make a second campaign copy. The controller can retry a confirmed node failure, preemption, boot failure, revocation or timeout once. Training retries use a fresh physical tag with the exact same scientific recipe. Evaluation retries write a new attempt directory. A missing or inconsistent completed eval receipt gets one bounded rescore from the same training checkpoint. Investigate application failures with failed logs, especially nonfinite losses, OOM, data mismatch and validation disagreements. If a changed setting is necessary, register a new recipe and record the reason.

When cleanup is enabled, it retains the top eligible and exploratory payloads, pinned and registered parents, active jobs, and all failed/inconsistent outputs. It retires only verified campaign-owned SFT/RL tensor files after the required evaluations and evidence have been recorded, following a grace period. It never removes logs, metadata, per-question outputs, exact ledgers, archived references or PT. If competing with an external reader, use `pin` first. Do not use wildcard deletion. Record any intentionally retained additional policy in state. Recheck both rollback copies before the final handoff.

Admission uses the deadline, a workload estimate and queue headroom. It drains evaluations as the reserve approaches, stops adding speculative rows first, and preserves state at cutoff. Workers queued too late reject the launch before training. Slow jobs can still overrun approximate forecasts and are not canceled automatically. Treat the reserve as time for validation, selecting a reproducible candidate, optional full replay and final handoff. Confirm the real portal deadline. If no qualifying gain survives, keep the already verified superior original fallback. Final packaging can be rehearsed using the procedure in README §9 once the team wants it. Do not tag/push a submission or upload artifacts on their behalf without separate authorization.

## Research loop and experimental freedom

Every several newly scored results, check the following. Don’t wait for a whole arm to finish. You can register extra hypotheses and run them while the controller is live.

1. Review `report.md`, `scores.csv`, `leaderboards.json`, `analysis.json` and `status.json`. Match PT parent, data fingerprint, q, batch/microbatch, SFT positions, optimizer start, schedule and solver before calling a difference controlled. Check outliers against per-question output and actual supervised-token exposure. Use new conditions to learn about past data settings rather than treating historical rankings as predictive under a new regime.
2. Promote a plausible gains branch and a scientifically informative control. Test LR/batch response, warmup and inherited-versus-fresh state when the loss or score differences justify it. Use high-MetaMath or low-MBPP families as meaningful alternatives, and test background substitutions and cross-parent transfers before local refinement. When a result is ~1 pp and noisy, record it as promising and replicate selectively. If multiple unrelated families show repeatable gains, transfer both.
3. For long SFT, compare within-trajectory curves and shorter independent horizons. A long-run snapshot uses the long LR schedule and calibrated pool. Truncating a fresh schedule to that step is a different intervention. Save enough legal intermediates to convert promising trajectories quickly. Try a budget-compatible smaller batch or cheaper PT parent while preserving relevant update count and source order. Use actual peak checkpoint ledgers and verify saved policy payloads before choosing follow-ups.
4. For RL, compare improvements against each starting policy and inspect per-step rewards, completed updates, budget overshoot and wall time in the official logs. Mean reward cannot reveal the fraction of prompts with mixed within-group rewards. Keep all sampling/reward mechanics fixed. After a meaningful signal, test longer official RL or a stronger eligible SFT start with headroom. Check full update overshoot and preferably leave 25% of remaining budget outside the nominal RL estimate before launch. The most useful direction can change as new SFT scores arrive.
5. Consider fresh PT only for a named, informative hypothesis and an available path to PT → SFT/RL → verification before cutoff. A fresh parent takes roughly 38–49 minutes of historical training service, plus queue/eval, and should not block an eligible confirmation. Existing short and d14 parents are preferable when they already answer the relevant question.
6. Maintain scientific notes on both positive and negative outcomes. Use the controller’s matching summaries as diagnostics. Record counterexamples and remaining confounds, distinguish independent runs from within-run snapshots, and mark repeated use of the released validation for selection.

The automatic controller interleaves useful new work even across the frozen batches. It proposes confirmations, converts stronger exploratory SFT outcomes, reuses the project’s Bayesian mixture fitter within identical training regimes and tests a strong d12 SFT start after a positive RL signal. Those rules are **a baseline**, not a limit on the research you can do. If the remaining automatic queue has little informational value, design a better matched control, new family, PT allocation, longer trajectory or conversion and register it. Do not idle simply because all 300 initial candidates finished. Continue when a useful, timely and compliant hypothesis remains. If the evidence is exhausted or the reserve begins, finish confirmations/evaluations and write the handoff instead of spending GPU time indiscriminately.

## Register additional experiments

Use persistent registrations. A request JSON has fields `reason`, `control` (trial ID or comparison description), optionally `repeat_of` for an intentional exact replicate, and a `trial` object. Copy an exact trial from `initial.json` or `state.json` as a starting point. Use a new `fp-o-` ID. For an SFT edit change the six-element `q` list, `parent` and `sft` settings consistently. Recalculate `batch_tokens` as `batch_size × 1024` and ensure batch divides by `device_batch_size × ranks`. Keep `repeat_to_iterations:true`, `save_every:-1`, explicit `save_steps`, and nominate a subset in `preferred_intermediate_evals`. Preserve the existing optimizer flags unless they are the intervention. Choose `lane:"strict"` only for an expected in-budget recipe. The registrar and official strict SFT runner independently check it. Use `lane:"exploratory"` explicitly otherwise. You can mark informed urgent conversions with `priority:0`. Treat a claimed controlled contrast as a hypothesis until evidence verifies it.

```bash
# JSON written in an approved shared location with hypothesis and exact recipe.
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" register --request /shared/path/next-trial.json

# Publish and pin exact weighted inputs. Omitting --step selects the last saved checkpoint.
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" publish --trial fp-o-REPLACE-WITH-TRAINING-ID
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" publish --trial fp-o-REPLACE-WITH-SFT-ID --step 148
```

`publish` verifies the live checkpoint hash, metadata, ancestry and any required optimizer set. It returns an alias in `state.json` under `references`. Use that alias as the dependent trial’s `parent`. For official d12 RL the `trial` needs `stage:"rl"`, `arm:"C"`, `ranks:4`, `rl:{"math_tokens":2500000,"code_tokens":2500000,"save_every":25}` or another justified fixed budget. It consumes an SFT policy and creates a fresh fixed RL optimizer. For a registered PT set `stage:"base"`, `arm:"B"`, `ranks:8`, `lane:"strict"`, no parent, a supported `architecture`, and `pretraining` from the exact archived recipe `results/size_budget_ablation/design.json`. Specify the planned iteration count and ordered catalog mixture, pretraining optimizer, batch/sequence settings, `scheduling_mode:"capped_crop_compensated"` and `save_every:-1`. Recompute the PT/SFT/RL fit under the total budget. All PT parent shards are retained. For new catalog filters, prepare an official fresh alias, never overwrite a frozen input, archive its config, source and manifest, then bind it explicitly:

```bash
"$PY" -m runs.final_autonomous --root "$CAMPAIGN" bind-pt \
  --alias NEW_CATALOG_ALIAS --fingerprint VERIFIED_MANIFEST_FINGERPRINT \
  --reason "Concrete data hypothesis and provenance reference"
```

Only bind legal catalog data with documented filtering/decontamination and declared model selection compute. If a new filter requires new source code, the current worker source freeze cannot be edited mid-campaign. Use an independently verified checkout and a documented design revision for such a change, keeping the old jobs and artifacts read-only. The main campaign supports prepared catalog mixtures and existing filter implementations without edits.

## Morning handoff

The controller rewrites `report.md`, `scores.csv`, `leaderboards.json`, `status.json`, `analysis.json`, `decisions.jsonl` and `adaptive_review.json` atomically under the campaign root as evidence arrives. Scored records include per-subset outcomes, exact cost, policy path and hash, training command, runtimes, optimizer settings and compute ledger. `analysis.json` includes multi-step curves and within-cell LR comparisons. The automatic report is supplemented by your evolving `science.md`. Update it throughout operation with the best budget-eligible and exploratory lineages, failed/deferred jobs, discoveries, negative results, competing explanations, elapsed time and what changed after early evidence. Note any GPU-hour accounting gaps or partially consumed compute.

Before ending, name the recommended candidate and backup, with explicit policy step, live checkpoint SHA-256, full parent references and exact commands. For a potential submission record the from-scratch recipe, data configs, optimizer initialization, tokenizer and RL parameters, plus what remains to be reproduced or packaged. Compare both honest performance and actual eligibility against 48.7768% and 48.7695%. If there is a real permissions, resource or project-compliance blocker, save all state, say exactly what is missing and do other independent work. Leave no destructive action pending and do not claim a job succeeded without verified evidence.

## Checkout contents for the team handing this campaign over

Ship the final manifest, the four `runs/final_autonomous*.py` modules, and this prompt. The launcher imports the previous `runs/final_phase_plan.py`, `runs/final_phase_campaign.py`, `runs/final_phase_expanded.py` and `runs/final_phase_slurm.py`. Also ship the earlier `configs/experiments/final_phase.json` and `configs/experiments/final_phase_expanded.json` snapshots for design regeneration and regression tests, the referenced historical reports, and the relevant test files. The requirements are code and documentation only. Do not commit any cluster state, tokenizer binaries, dataset payloads, weights or credentials.
