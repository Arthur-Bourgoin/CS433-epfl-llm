# Approved final campaign expansion

**Status on 17 December 2026.** The expanded manifest and dispatcher are ready. The local preflight and admission attempt exited before any submission. This workspace has no Slurm client and no mounted cluster checkpoint tree. The remote Git query failed DNS resolution. No job IDs were issued. Both finalist payloads and backups, current storage and GPU allocation, and the jobs pending in Rayane’s last export still require a live cluster check. No submission packaging was performed.

## Allocation

| Block | Frozen jobs | Purpose |
|---|---:|---|
| A | 72 | Original fixed-token LR and batch design, plus LR 1.2 on both finalists’ parent–recipe pairs and matched LR 0.8 controls. |
| B, shorter parents | 70 | Five parents. Per parent, ten 400-step runs, 800 and 1,200 full-batch runs, 800 × 256, and one run using its strict full-batch cap. |
| B, original parents | 36 | Three parents, three full-batch horizons, and four per-horizon settings. Early eligible and over-budget late checkpoints retain separate labels. |
| C | 6 | Four RL pilots on the original finalists and two compute-compliant-intent comparisons from weaker, cheaper starts. All use 5M total counted tokens. |
| D | 40 | Twenty-two global and eighteen controlled interaction jobs, with sixteen further D slots reserved. |

There are **224 frozen jobs and 36 reserved slots**, for an indicative **260**. The reserve comprises **10 adaptive mixture explorations, six mixture confirmations, 14 compliant conversions or optimization confirmations, and six d14 fallback runs**. Reserve jobs have no trial IDs or checkpoint allocations before evidence justifies them. The 36 are a planning allowance. The previous manifest stays available with its original ID, and the expanded manifest uses separate output tags. [Frozen expanded design](../configs/experiments/final_phase_expanded.json) · [Earlier proposal and provenance](FINAL_PHASE_CAMPAIGN_PROPOSAL.md)

## Mixture strategy

The additional mixture allocation is **56 runs** in total. The 22 global runs are **16 distinct q vectors in eight families**, with six of those vectors also run under the long full-batch regime. The 18 controlled runs use matched parent and optimizer settings within each contrast. The remaining 10 + 6 are reserved for adaptation and confirmation.

The global selection uses the existing maximin sampler within bounded, interpretable family neighbourhoods. It checks geometric coverage against **560 distinct archived q vectors** from 2,543 observation rows, including carried-forward observations. The histories are used for coverage and candidate rationale. Their historical scores do not eliminate families or become observations under a new optimization regime. Selected global vectors are at L2 distances between **0.141 and 0.186** from their closest archived q, with a median around **0.162**. Exact q vectors and archive hashes are frozen. The two winning parent–recipe pairs are controls for optimization. They do not determine the global panel or its allocation. [Final historical observations](../results/final_sft_exploration/observations.json) · [Overnight and carried-forward observations](../results/overnight_controlled/reference-campaign/observations.json) · [Original Stage 1 observations](../results/stage1_campaign/observations.json)

Examples below use the order **GSM8K / TinyGSM / MetaMathQA / MBPP / Magicoder filtered / SmolTalk filtered**, in percentages.

| Family | Representative selected q |
|---|---|
| MetaMathQA and MBPP | 4 / 16 / 43 / 25 / 12 / 0 |
| MetaMathQA and TinyGSM, zero MBPP | 0 / 28 / 55 / 0 / 9 / 8 |
| TinyGSM, MetaMathQA and MBPP | 1 / 26 / 24 / 26 / 10 / 13 |
| TinyGSM and Magicoder | 2 / 46 / 16 / 12 / 24 / 0 |
| MetaMathQA and Magicoder | 3 / 12 / 31 / 8 / 46 / 0 |
| MBPP and Magicoder | 1 / 7 / 9 / 48 / 32 / 3 |
| GSM8K as a complement | 14 / 22 / 33 / 14 / 17 / 0 |
| SmolTalk as a complement | 8 / 20 / 48 / 10 / 9 / 5 |

The 18 controlled jobs are:

- **4 MBPP × MetaMathQA**, with TinyGSM as the exchange source and fixed Magicoder, GSM8K and SmolTalk.
- **4 TinyGSM × MetaMathQA**, with Magicoder as the exchange source and fixed MBPP, GSM8K and SmolTalk.
- **6 MBPP × non-MBPP background**, crossing 0%, 25% and 50% MBPP with a MetaMath-rich or Magicoder-rich background on the same 85/15 shorter parent.
- **4 GSM8K × SmolTalk**, adjusting each from 2% to 8% against TinyGSM, with the larger sources held fixed.

These contrasts test **substitution interactions on a simplex**. A result cannot be attributed to an isolated data source because increasing any share displaces another source. Measure requested q, realized content and supervised shares, and the four official subsets. Historical pure-MBPP SFT was exceptionally poor, while high-MBPP mixtures supplied the best models. This supports evaluating plausible combinations and allocating little of the budget to pure-source vertices. [Historical source substitutions](FINAL_SFT_EXPLORATION_WEB_REPORT.md#5-controlled-mbpp-dose-response-and-reproducibility)

I would prioritize the zero- and moderate-MBPP MetaMath-rich recipes under the strict **592 × 128 LR 0.4** regime. They can beat the current score outright within budget and test a different source combination from the historical TinyGSM/Magicoder background. The complementary **800 × 512** runs test whether those same q vectors gain from substantially more exposure. Save steps 148 and 400 for two MetaMath-rich arms, one with MBPP and one without. That pair of regimes changes both batch size and the horizon, so a change in mixture ranking warrants a one-variable confirmation. Also start the **MBPP × background** block early. It is the strongest direct test of whether historical MBPP dependence transfers to a different background. Use the existing high-LR and finalist RL contrasts as separate immediate chances of improvement.

## Cluster admission

Use the expanded files together in the verified cluster checkout. Preserve the existing prepared sources, both finalist hashes, and the full pretrained optimizer shards. These commands apply to the historical storage paths. Update the execution and backup destinations to approved shared paths if needed. The Python executable should be the one verified for that checkout.

```bash
PY=/nfs/alili/CS433-epfl-llm/.venv/bin/python
M=configs/experiments/final_phase_expanded.json
BASE=/vast/alili/cs433-stage1/data
BACKUP=/vast/alili/final-phase-rollback
EXEC=/vast/alili/cs433-final-expanded-20261217

"$PY" -m runs.final_phase_campaign --manifest "$M" protect --base "$BASE" --backup "$BACKUP"
"$PY" -m runs.final_phase_campaign --manifest "$M" preflight --base "$BASE" --backup "$BACKUP" --inventory

"$PY" -m runs.final_phase_slurm --manifest "$M" --base "$BASE" --backup "$BACKUP" \
  --executions "$EXEC" --limit 15 --count 4 --wave 1
```

Set `--limit` to the live site allocation. Fifteen is the historical scenario, not a verified quota. Admission is bounded by the current per-user queue, partition/device match, storage floor, and successful input/rollback checks. It submits new jobs using exact frozen IDs and logs Slurm receipts under the execution root. It cycles A/B/C/D admissions so long runs and RL can overlap the batch and mixture screens. Use `--arms ABD` to admit independent SFT if official RL manifests or cheaper SFT policy payloads are pending verification. Use `--count` to bound each call. Check queue and free space between calls, and raise the count only when permitted. The preflight evidence for the selected rows is saved in `last_admission_preflight.json`. An ambiguous submission leaves a pending receipt for human reconciliation.

Rerunning admission also dispatches final evaluations for completed training jobs. `--intermediate` admits only preselected intermediate evaluations and gives final evaluation jobs priority. The eight-GPU SFT, four-GPU RL and one-GPU eval topology needs a partition that permits those actual GRES allocations. The dispatcher performs admission when called. It has no resident controller or automatic retries. If the partition forces whole-node evaluation, reassess energy and throughput before admission. Verify actual **user quota** separately from the filesystem-space floor. Workers archive results independently of payloads. Retention decisions are manual. For scale, coordinate retention and allow approximately **90–120 GiB** of temporary checkpoint space at 15 jobs with three to four snapshots each, plus evaluator backlog, failed attempts, prepared inputs and compiler caches. [Measured checkpoint payloads](NEXT_SFT_CAMPAIGN_INVESTIGATION.md)

## Adapting from real results

```bash
"$PY" -m runs.final_phase_campaign --manifest "$M" collect --executions "$EXEC"
"$PY" -m runs.final_phase_expanded --output "$M" --review "$EXEC"
```

The review uses validated final official scores from the new campaign. It keeps optimization regimes separate, ignores repeated inference on a single checkpoint, and waits for at least 12 distinct q vectors in a regime before proposing additions from the fitted models. It reuses the repository’s linear and separable Gaussian mixture regression. The model-form sensitivity and fixed conservative training-variance prior are visible in the output. Suggestions are cross-parent transfers or exchanges of eight points among TinyGSM, MetaMathQA, MBPP and Magicoder around newly strong outcomes. A provisional high score earns another matched observation. It does not establish a family-wide effect. In a small regime with fewer observations, use pre-specified matched contrasts and the four subsets until there is enough evidence to fit.

Spend roughly half the ten adaptive slots transferring promising **different families** across a parent or schedule, and half on source exchanges or confirming a reversal between backgrounds. Use the six confirmation slots for replicated finalists and their controls. Compare subgroup uncertainty and exposure drift before promoting a lucky peak. If two different new families improve repeatedly, extend both before further refining one. New batch manifests should freeze exact ordered vectors, parent references, recipe identities and provenance in a new execution root. Keep the approved baseline data, finalist rollback and previous outcome records independently available. Any official submission decision remains separate.
