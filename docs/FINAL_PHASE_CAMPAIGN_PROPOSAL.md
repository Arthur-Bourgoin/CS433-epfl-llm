# Final CS-433 campaign proposal

## Decision and launch status

Keep both 48.77% finalists as rollback candidates. The highest-value experiment is **SFT learning rate × batch size using the original d12 parents**, at exactly the historical number of training positions. Run two modest RL pilots in parallel. Use the existing shorter parents for longer SFT, alongside a small matched comparison on the original parents. Reserve d14 for a fallback. The proposal requires **zero new pretraining runs**.

The frozen design has **60 A runs, 76 B runs and six compliant-intent C runs**. There are also **two optional over-budget RL runs**. Six of the 76 B runs are exploratory. First-wave nominations are **27 A, 26 B and two C**. Admit them in that priority order, starting C beside A on independent GPUs when available. Second-wave rows are nominations to select after reviewing results. The conditional 85/15 × 6,802 block is outside the frozen execution list until its parent is verified. [Frozen design](../configs/experiments/final_phase.json)

**Status on 17 December 2026.** The local checkout and archives were inspected. The local preflight could verify the code and validation-suite hashes but found no mounted VAST checkpoint tree or Slurm tools. The remote Git query failed DNS resolution. Current GPU allotment, queue and quota, recent result files, physical model availability and both rollback copies still need on-cluster verification. No GPU work, data preparation, packaging or backup copy was started. Code and archive checks are distinct from an on-cluster smoke test.

## Checkpoints and cluster prerequisites

Paths below are relative to the archived `NANOCHAT_BASE_DIR`, `/vast/alili/cs433-stage1/data`. Every PT row marked complete has an archived metadata hash and stage UID and eight-rank optimizer evidence. Verify current payloads and their original optimizer shards before admitting SFT. Live verification checks provenance, ZIP completion, the expected shard set and metadata identity. The originals have model SHA-256 evidence as well. Most other archives prove metadata identity and complete file sets at the time of execution. They do not provide historical hashes of every weight and optimizer payload. [Final archive](../results/final_sft_exploration/audit-export.json) · [Ablation execution export](../results/size_budget_ablation/execution-snapshot.json)

| PT reference | FineMath25 / CodeParrot | Tag under `base_checkpoints/` | Step | PT FLOPs | Remaining 512-sequence SFT updates | Archived state |
|---|---:|---|---:|---:|---:|---|
| A and B control | 90 / 10 | `final-fm25-0-90-10-parent` | 7,246 | 2.939856e18 | 148 | Complete |
| A and B control | 85 / 15 | `final-fm25-0-85-15-parent` | 7,246 | 2.939856e18 | 148 | Complete |
| A and B control | 60 / 40 | `overnight-finemath-25-0-60-40-parent` | 7,246 | 2.939856e18 | 148 | Complete |
| B | 90 / 10 | `sb-parent-a9b88b38208db4c4` | 6,654 | 2.699669e18 | 740 | Complete |
| B | 85 / 15 | `sb-parent-7893a76daa7127aa` | 6,654 | 2.699669e18 | 740 | Complete |
| B | 60 / 40 | `sb-parent-2a4079304dc0a373` | 6,654 | 2.699669e18 | 740 | Complete |
| B | 90 / 10 | `sb-parent-4d1c0d1cf73aab9f` | 6,802 | 2.759716e18 | 592 | Complete |
| B | 60 / 40 | `sb-parent-eefb044633e9b65f` | 6,802 | 2.759716e18 | 592 | Complete |
| Conditional B | 85 / 15 | `sb-parent-f0e7a7888201458e` | 6,802 | 2.759716e18 planned | 592 planned | Pending at export |
| d14 fallback | 90 / 10 | `sb-parent-1035720140298732` | 4,920 | 2.939449e18 | 101 | Complete |
| d14 fallback | 60 / 40 | `sb-parent-a293b9b786f58101` | 4,920 | 2.939449e18 | 101 | Complete |

The exact PT filename is `model_<step zero-padded to six digits>.pt`. The table prioritizes eligible reuse for this design. All 16 ablation parent recipes, including the 7,024-update and d10 alternatives, remain in the archive. To enumerate actual base and SFT payloads including additional steps, their full ledgers, metadata hashes, optimizer shard presence and headroom, run `preflight --inventory` on the cluster. A score-only intermediate entry establishes an evaluation and a budget report for the step. It does not establish that the weight file was retained. [All archived parents and children](../results/size_budget_ablation/design.json) · [Final learning curves](../results/final_sft_exploration/learning_curves.csv)

| SFT checkpoint under `chatsft_checkpoints/` | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Remaining FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| `final-fm25-0-90-10-s16:148` | **48.7768%** | 93.50% | 34.01% | 61.00% | 6.59% | 9.726e13 |
| `final-finemath-25-0-60-40-s13:148` | **48.7695%** | 85.00% | 27.89% | 69.00% | 13.19% | 9.726e13 |
| `sb-top3-d12-sft10:148` | 43.7606% | 83.00% | 22.45% | 63.00% | 6.59% | 2.403e17 |
| `final-finemath-25-0-60-40-s13:100` | 43.3187% | 80.00% | 17.69% | 63.50% | 12.09% | 1.957e16 |
| `final-fm25-0-90-10-s16:100` | 42.8114% | 93.00% | 22.45% | 52.50% | 3.30% | 1.957e16 |

The two step-100 checkpoints have full archived ledgers and metadata. The Top3 148 export supplies its base UID, step, official score and cost. The live SFT-stage UID and bytes must be bound from the actual checkpoint before use. RL loads the policy weights and creates the fixed RL optimizer. SFT optimizer payload availability is irrelevant to that load. Both finalists have archived hashes for weights, metadata and the runner marker, with a matching tokenizer identity. The first finalist’s archived cluster rollback is additional evidence of an earlier successful copy. The current integrity of both rollbacks still needs verification. The archived ledgers establish **strict compute-budget compliance** for both. Submission eligibility also depends on the live weights, data manifests, official packaging test, and a from-scratch reproduction script. [Protected references](../results/final_sft_exploration/protected/) · [Intermediate evidence](../results/final_sft_exploration/audit-export.json) · [Submission checklist](../README.md#9-making-a-submission)

**Outstanding Rayane jobs.** Snapshot at 23:42 CET on 16 December recorded **15/16 PT, 17/19 SFT completed**. Jobs **221928, 221940 and 221943** were pending. Preflight reads their current Slurm accounting and any available result, verification, evaluation and curve files from the original execution directories. The two pending children use the historical Q3/Q4 optimization regime. Include their scores as timing and mixture context. Their completion would not instantiate the B experiments at 400 updates or lower LR. The pending parent can unlock up to 14 additional B rows, bringing the B maximum to 90. Freeze that parent’s metadata and new recipe identities in a reviewed design revision first. [Snapshot](../results/size_budget_ablation/README.md) · [Full queue and dependencies](../results/size_budget_ablation/full-queue.json)

## A. SFT learning rate and batch at fixed compute

Common recipe is d12/768, context 1,024, vocabulary 32,768 and full attention, eight ranks, seed 42, and the original fixed tokenizer and prepared aliases. PT provenance is fixed separately for each pair. The FineMath25 native cutoff is 4.21875 on FineMath-4+, paired with unfiltered prepared CodeParrot and zero FineWeb. SFT warm-starts the eight PT optimizer shards. Base embedding, unembedding and matrix LR arguments inherit 0.3, 0.008 and 0.02 from the PT config, before the trainer’s normal scaling and parameter-group semantics. Linear warmdown covers the last half of updates with zero final LR fraction and no warmup. Keep `repeat_to_iterations` and the 1.10 SFT pool margin. [Optimizer-state investigation](NEXT_SFT_CAMPAIGN_INVESTIGATION.md) · [Archived recipe](../results/size_budget_ablation/design.json)

| Global sequences/update | Global positions/update | Optimizer updates | Sequences/rank/microbatch | Accumulation | Total training positions |
|---:|---:|---:|---:|---:|---:|
| 512 | 524,288 | 148 | 8 | 8 | 77,594,624 |
| 256 | 262,144 | 296 | 8 | 4 | 77,594,624 |
| 128 | 131,072 | 592 | 8 | 2 | 77,594,624 |
| 64 | 65,536 | 1,184 | 8 | 1 | 77,594,624 |

Each arm adds **6.00467413e16 FLOPs** at 773,851,824 FLOPs/position. Combined lineage is **2.9999027384e18 FLOPs**. With the same q, the same six-source order, rank count and device batch, the unchanged calibration computes the same **85,437,440** candidate content-token target. The trainer’s ordered packing consumes **1,184 microbatches/rank**, with differences in how those microbatches are grouped into optimizer steps. Native optimization and decay rescaling can still depend on batch or update count. The scientific estimand is the stock batch regime at fixed tokens, with matching candidate pool and microbatch design. Treat historical device-16 runs as a separate bridge. Archive the calibration and exact exposure digests from the first jobs and compare matched rows before interpreting the remaining results. [SFT trainer](../scripts/chat_sft.py) · [Calibration](../nanochat/sft_calibration.py)

The manifest stores every q as an exact six-element vector ordered **GSM8K, TinyGSM, MetaMathQA, MBPP, Magicoder filtered, SmolTalk filtered**. `s00` is exact q03 with MBPP fraction **0.6630664845518779**. `s16` is the winning recipe with **0.6631**. The two lead to different candidate streams. `s13` is the 40% MBPP runner-up recipe and `s14` is the 50% control. `s08` and `s11` use 0% and 20% MBPP with the same background family as the 40% and 50% recipes. `s03` is the alternate family, ~35.62% MetaMathQA and ~22.61% MBPP. [Exact historical vectors and stream replay](NEXT_SFT_CAMPAIGN_INVESTIGATION.md)

| A block | Exact selection | Runs |
|---|---|---:|
| Main factorial screen | 90/10–s16, 60/40–s13, 85/15–s14, 85/15–s03. At batch 512 use LR fractions 0.1/0.2/0.4/0.8. At batch 256, 128 and 64 use 0.2/0.4. | 40 |
| Diverse checks | 90/10–s00 exact q03 and 60/40–s08 zero MBPP. Batch 512 at 0.2/0.8, batch 128 at 0.2/0.4. | 8 |
| Historical bridges | Device 16, batch 512 and LR 0.8 on 90/10–s16, 60/40–s13 and 85/15–s13. Batch 512, device 8, stays a separate contrast. | 3 |
| Within-regime repeats | Repeat batch 512 at 0.8 on the 90, 60 and 85–s14 anchors. Repeat batch 128 at 0.4 on the 90 and 60 anchors. | 5 |
| Interaction checks | On the 90 and 60 anchors, batch 128 at 0.8 and batch 64 at 0.1. | 4 |

Final official evaluation only in A. The 1.2 fraction is held for an adaptive check if the response still improves toward 0.8. The 48.7768% model’s archived confirmation scored 45.2912% under the same high-level recipe. Use all genuinely matched observations as evidence. Verify the parent, q, device batch, optimizer, environment, solver and suite before pooling any historical score. [Confirmation](../results/size_budget_ablation/confirmation/) · [Variance and matching](DEEP_PRETRAINING_SFT_INVESTIGATION.md)

## B. Longer SFT and the cost of shorter pretraining

Each of the five completed short parents receives the same 14 nominees. At **400 × 512**, cross **s08, s11, s13, s14, s16** with LR **0.2 and 0.8**, then add **s14 at 0.1 and 0.4**, and **s03 at 0.4**. Add **s14 at 0.4 and 800 × 256** as a matched smaller-batch comparison. Device batch is **16** throughout B. Both regimes consume **209,715,200 positions** and add **1.62288490e17 FLOPs**. Planned cumulative totals are about **2.8619575e18** and **2.9220043e18** for the 6,654 and 6,802 parents. This leaves enough budget to train promising full-batch recipes up to 740 or 592 updates, respectively. Prefer 400-step scores before designing a new full-horizon run. [Exact B rows and ledger forecasts](../configs/experiments/final_phase.json)

Train **six** 400 × 512 trajectories on the original 7,246-step parents, all s14 with LR **0.2 / 0.8**. Their final cumulative cost is **~3.10214e18** and the final models are exploratory. These rows pair with the short-parent s14 trajectories at the same candidate target, updates, batch and LR, testing the effect of inherited PT checkpoints under a fixed long schedule. Compare scores at both matched SFT exposure and terminal steps. The fixed 148-step A schedule and the first 148 steps of the 400-step B schedule differ in warmdown and pool size, so their gap does not isolate a horizon effect. If that difference drives a decision, add a fresh 148-step bridge using the identical calibrated long pool and explicit stopping horizon. A continuation from an SFT checkpoint would start a new stage rather than reproduce the interrupted SFT schedule. [Training and schedule semantics](../scripts/chat_sft.py) · [Resume findings](NEXT_SFT_CAMPAIGN_INVESTIGATION.md)

Save snapshots at **148 and 250** for the 400-step runs, and at **296 and 500** for the 800-step half-batch runs. Evaluate finals by default. Prioritize a matched intermediate on each early s14 LR 0.2/0.8 comparison and only use the second snapshot if it informs a reversal, an eligibility cutoff or an extension. In the 7,246-step lane the first saved step at 148 fits the strict compute cap. The 250-step and final models exceed it. Separate early eligible-budget observations from exploratory final scores.

Test the **MBPP × horizon** interaction using the slot-ordered curves on the same parent and LR. Require replication of an apparent change in the best MBPP fraction. s16 uses a different background recipe, so a change from s16 to s14 cannot be interpreted as the causal effect of reducing MBPP alone. A follow-up 66.31% recipe on the exact s08/s11/s13/s14 background would address that distinction. Rayane’s original short-parent d12 grid changed PT horizon and SFT horizon together, holding a few terminal recipes fixed. The same-run learning curves generally improved, while the new allocation endpoints were weaker than the finalists. This supports reopening SFT optimization and mixture choice. It does not identify a superior PT/SFT split. [Allocation results and confounds](RAYANE_CAMPAIGN_AUDIT.md)

## C. Official reinforcement learning

Use the unmodified official RL CLI. One update processes 16 prompts globally and 16 sampled answers per prompt, with temperature 1, top-k 50 and a 256-token generation cap. The exact code-defined advantage, reward, optimizer and update schedule apply. `prepare_data --rl` builds GSM8K, TinyGSM and MBPP from the fixed definitions and exclusion list, separately from the six SFT pools. Run it only if the cluster preflight confirms these official RL inputs are absent and preparation is authorized. The short pilot uses four ranks on one node. The fixed algorithm accepts rank counts dividing 16. Use a single-GPU official evaluator afterwards. [Official RL trainer](../scripts/chat_rl.py) · [RL specification and accounting](../nanochat/rl.py)

| Start | First wave | Later if throughput and results justify | Tokens per variant |
|---|---|---|---|
| `sb-top3-d12-sft10:148` (85/15 PT, ~90/10 allocation) | Balanced | Math-only and code-only | 5M + 5M, 10M math or 10M code |
| Original 60/40, SFT step 100 | Code-only | Balanced | 10M code or 5M + 5M |
| Original 90/10, SFT step 100 | | Math-only | 10M math |
| Both original finalists, SFT step 148 | | Optional balanced, explicitly over budget | 5M + 5M each |

A 10M-token run costs roughly **1.045e16 FLOPs** at the official d12 planning factor of 1.35. This is ~4.35% of Top3’s headroom and ~53.4% of either original step-100 start’s headroom. It is more than 100 times the headroom of either finalist. RL accumulates sequence tokens including prompts, trains complete updates and may overshoot each domain target. It meters rollout FLOPs and padded policy-gradient positions separately. Admission requires at least **25% of remaining lineage headroom** outside the estimated RL cost. This is a conservative planning margin. An individual checkpoint’s actual ledger determines its budget status. Save every **25** updates plus the terminal checkpoint. From the first pilot, read tokens/s, updates/s, consumed FLOPs by domain, complete-update size, rollout/reward logs and actual margin before evaluating a selected intermediate or admitting later RL rows. If no useful eligible improvement appears, avoid exploratory finalist RL unless its information value justifies the GPU time. [Fixed algorithm and its planner](../nanochat/rl.py) · [Exact RL nominations](../configs/experiments/final_phase.json)

## Promotion and stopping

1. **Check infrastructure and protect the finalists.** Take both through official submission packaging and full ordered validation on one A100. Record exact model SHA-256, runtime and the packaged data-card fingerprints. Keep the saved models regardless of rerun score variation.
2. **Approved smoke and first jobs.** Use one production-size A reference and the Top3 balanced C pilot as useful first trials. Verify outputs and node/GPU allocation, replay the archive binding, check calibration, exposure and exact optimizer updates, and compare the stored per-question results with the recomputed four subsets. Treat any separately authorized reduced smoke as infrastructure evidence outside the frozen production leaderboard.
3. **Screen with matched contrasts.** Compare LR and batches within parent and q, and B curves within parent, q and LR. Block comparisons by physical GPU configuration and randomize admission within blocks where practical. The original seed remains fixed. Repeats estimate run-to-run execution variability under that seed and software stack. A same-parent spread of ~1.64 pp, and ~2.12 pp for exact q03, make a single early gain below 1 pp weak evidence. Flag a gain of ~1.5 pp for confirmation, run at least two fresh matched replicates of the candidate and compare with matched controls. Check the improvement on a second parent before calling it transferable. Use paired per-question inference contrasts for diagnostic uncertainty and matched run-level contrasts for training variability. Report uncertainty, selection counts and the confirmation outcomes separately from the screen.
4. **Allocate the second wave adaptively.** Prioritize regimes that improve the mean by about 1 pp or more when repeated, remain competitive overall and avoid unresolved subset regressions. Use a ~5 pp loss in any one subset as a diagnostic trigger, with explicit counts and uncertainty, rather than a universal veto. Deprioritize regimes whose repeated matched scores are ≥3 pp below control. Protect the validation winner even when its regime has a noisy mean. Consider more 400/800 comparisons, a compliant full-horizon B repeat, or additional RL compute only when the corresponding matched evidence supports it. A 1,200-update full-batch d12 run is outside strict budget for these parents. A compliant longer-update trajectory requires a smaller batch or a cheaper lineage.
5. **Architecture fallback.** If the d12 arms plateau, allow a small reviewed d14 block on the existing Q1/Q2 parents. For example, 100 × 512 versus 200 × 256 with LR 0.2/0.4 on their historical q, eight ranks, and fixed candidate pool. The ablation d14 pair scored 43.57% and 39.12% under historical LR and batch. That supports a few optimization checks at most.

## Cluster plan, time and storage

Measured reference times are **129.7 s for 148-update d12 SFT** and **53.1 s for a one-process official benchmark** across 920 historical runs. The 369/591/739-update ablation SFT subprocess means were **205/280/327 s**. The new small batches increase optimizer frequency. Allow wider time ranges until the first matched jobs finish. The prior final campaign showed a **56 s P90 and 236 s P95** queue wait in one archived cohort. Queue policies, competing jobs and scheduling delays are unknown today. [Timing extraction](NEXT_SFT_CAMPAIGN_INVESTIGATION.md#6-throughput-and-resource-feasibility) · [Recent ablation timings](RAYANE_CAMPAIGN_AUDIT.md)

| Block | Training estimate per run | Official evaluations | Approx. allocated GPU-hours, full listed block | Dispatch implication |
|---|---:|---:|---:|---|
| A, 60 runs | 2.5–5 min × 8 GPUs | 60 | 20–40 train + 0.9 eval | ~38–75 min of waves at four train slots |
| B, 76 runs | 3.5–6 min × 8 GPUs | 76 finals + 20–40 selected mids | 35–61 train + 1.4–1.7 eval | ~67–114 min of waves at four train slots |
| C, six strict-intent runs | 8–33 min × 4 GPUs, scenario only | Six finals + up to six mids and any overflow endpoints | ~3–13 train + ~0.2 eval | Two pilot jobs concurrently if eight RL GPUs are available |
| Optional C | Same initial planning band | Two finals and any selected mids | ~1–4.5 train + <0.1 eval | Consider only after pilot review |

C’s scenario assumes **5k–20k counted sequence tokens/s across four GPUs**. There is no measured RL throughput in this checkout. CPU reward execution, generation lengths, host load, CUDA compilation and startup could move it outside this band. At eight effective SFT slots, A and B take roughly **20–40 min** and **35–60 min** of training waves. At 15, they take roughly **10–20 min** and **21–36 min**. These scenarios exclude queue wait, staging, I/O contention and parallel evaluator limits. With 2–4 true single-GPU evaluation slots, draining ~100 evaluations alone would take **~22–44 min** at the measured mean, plus queue overhead. Stream evaluations as jobs complete to overlap that work with training. Use 30–60 seconds extra per official validation for conservative operational overhead only where needed. Check evaluator CPU availability and code test timeouts before mixing workloads on the same node. [Official evaluation worker](../scripts/evaluate.py)

Start with up to four eight-rank SFT jobs plus one four-rank RL slot and one or two one-GPU eval slots, only if the live association, quota and partition allow it. Admit more jobs as monitoring shows available nodes and I/O headroom. If the partition allocates a whole eight-GPU node for a one-GPU evaluator, prefer a supported shared/one-GPU queue or pack independent single-GPU evaluation steps into a dedicated node with isolated GPU and CPU resources. Otherwise budget the full node overhead or run inline when shorter queue time wins. Use `afterok` from training to evaluation if submitting externally, with campaign admission limits for both.

A d12 SFT bundle is **1.969 GiB** at the archived sizes (model **0.738 GiB**, eight optimizer shards). Save both original finalist policies and independent verified copies. Keep every PT parent and its full optimizer shards. Keep production and exploratory payloads in the unique `fp-` tags, separated by the frozen lane in every record, with separate score views. Preserve all training ledgers, calibration/exposure, metadata, logs, evaluation output and selection evidence permanently. Keep top eligible policies by official score, selected RL starts and scientifically useful intermediate policies. New SFT optimizers are not needed for official RL. Only prune reviewed payloads after no active or proposed consumer uses them, after results and hashes are archived, and after confirming evaluation success. Do not prune unsuccessful attempts or their evidence before diagnosis.

Storage planning at eight simultaneous B jobs is **~47 GiB** temporarily for 24 full SFT bundles, **~15 GiB** for 20 retained model-only snapshots, **~24 GiB** reserve for failed or delayed cleanup, **~1.5 GiB** for a pair of rollback policy weights, plus retained intermediate RL policies. The named PT parents use roughly **20–25 GiB** already if all are kept. Allow **~100–130 GiB of incremental campaign headroom** with bounded admission, and add actual prepared datasets, compiler caches, user quota and any higher site-specific free-space requirement. With no pruning, the frozen A+B list can write **up to 288 SFT snapshots (~567 GiB)** before RL snapshots, so stop admitting new jobs before exceeding verified space. The helper does not delete payloads. [Measured checkpoint payload sizes](NEXT_SFT_CAMPAIGN_INVESTIGATION.md)

## Reproduction and operator commands

The new tools use the existing planner for strict SFT and its command builder for all SFT. Official RL and benchmark entry points are called directly. Direct exploratory SFT runs bypass the standalone runner for submission-independent measurement. The standalone runner’s strict budget rejection stays in force. The worker records actual stage-by-stage compute, inherited weights, exact command, code hashes, tokenizer, source fingerprints, runtime, logs and checkpoint/evaluation hashes. Archived observations remain collectable after a reviewed deletion. Status values distinguish failed and incomplete attempts and exploratory or strict-budget scoring. Eligibility labels track **budget and provenance at this stage**. Submission verification is separate.

Run on the verified branch and cluster environment. The base path below is the archived one. The operator should choose the rollback directory on durable storage and place the execution directory on shared storage. Start with read-only checks.

```bash
# Use the verified cluster Python environment. The previous jobs used this absolute path.
PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
BASE=/vast/alili/cs433-stage1/data
BACKUP=/vast/alili/final-phase-rollback
EXECUTIONS=/vast/alili/final-phase-20261217/executions
TRIAL=fp-a-90-q16-lr40-b512

$PYTHON -m runs.final_phase_campaign preflight --base "$BASE" --backup "$BACKUP" --inventory
$PYTHON -m runs.final_phase_campaign protect --base "$BASE" --backup "$BACKUP"
$PYTHON -m runs.final_phase_campaign preflight --base "$BASE" --backup "$BACKUP" --trial "$TRIAL"
```

The first command can return exit code 2 while reporting available originals, jobs and exact missing inputs. `protect` is a separate, atomic copy operation on the named destination. It verifies both original SHA manifests and the tokenizer and will not replace an existing mismatched backup. Run `preflight` again after protection and review current queue status, quota and artifact availability before approving the first allocations. Full preflight reports both the actual live inventory and the frozen archived references. A selected-trial preflight verifies just the requested input groups for launch readiness, including the exact T=1,024 SFT caches where applicable.

Only after approval, run the commands below inside the allocated jobs with the expected GPU visibility. Training verifies input identities, reserves the output tag and records the explicit checkpoint steps. Evaluation checks the chosen archived step and validates all 638 official predictions, all four subsets and declared data FLOPs. Without `--step`, it scores the final snapshot. A manually authorized second evaluation attempt uses `--attempt 2` and a separate output directory if the first fails.

```bash
# Eight visible GPUs for A or B, four for the nominated C trial.
$PYTHON -m runs.final_phase_campaign train --base "$BASE" --backup "$BACKUP" \
  --executions "$EXECUTIONS" --trial "$TRIAL" --approved

# One visible GPU, after a successful training worker.
$PYTHON -m runs.final_phase_campaign evaluate --base "$BASE" \
  --executions "$EXECUTIONS" --trial "$TRIAL" --approved

$PYTHON -m runs.final_phase_campaign collect --executions "$EXECUTIONS"
```

The collection command sums **new completed training stage costs** once per UID, retaining each score’s cumulative lineage total and all four subsets. Failed or interrupted work can consume additional compute and is reported as such, with no fabricated exact total. Parent costs already spent and newly measured GPU-hours should be reported separately. Use the immutable manifest for each run. Give any adaptive addition a fresh recipe/tag and a documented design revision with its own execution root. Keep the original result collection available separately. No automatic job submission, resume, retry, deletion or promotion is built into these helpers.

For final submission select one strict model with actual cumulative training FLOPs **≤ 3e18**, catalog-only lineage, official tokenizer, official solver and supported one-A100 runtime. Preserve its parent and necessary shard files through final delivery. Prepare `runs/experiment.sh` to reproduce the selected lineage **from scratch**, using the frozen original PT/data recipe and exact SFT/RL commands. Package its explicitly selected checkpoint with `scripts.make_submission`, review the generated data card and run the complete official `scripts.evaluate --submission` check. The official evaluator displays a 5% measurement tolerance. Campaign eligibility uses the strict cap requested here. [Project rules](../README.md#8-rules-on-data-models-and-evaluation) · [Submission commands](../README.md#9-making-a-submission)

## Implementation and verification

- `runs/final_phase_plan.py` builds the deterministic design from the committed archives. `configs/experiments/final_phase.json` is the concrete frozen configuration, including ordered q vectors, source and benchmark hashes, all nominations and pending-job paths.
- `runs/final_phase_campaign.py` implements read-only preflight and collection, atomic finalist rollback copies, explicit workers on existing allocations, and independent scored-checkpoint validation.
- `tests/test_final_phase_campaign.py` checks design regeneration, matched batch totals, the existing SFT budget guard, RL margin and final eligibility, backup verification and refusal to overwrite, prediction coverage, evidence after payload deletion and the approval guard.

The local preflight failed closed on the missing physical inputs. The local checks do not establish training performance, GPU numerical reproducibility, live quota, physical checkpoint availability, or that official packaging will succeed with cluster payloads. Seven focused tests passed. The full CPU suite ran 125 tests with two skips. Both GPU pilots and the full campaign remain subject to the reviewed launch gate.
