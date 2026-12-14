# Stage 1 cluster runbook

For the capped-compensation campaign with educationally filtered FineWeb, use the [filtered Stage 1 runbook](FILTERED_MIXTURE_CAMPAIGN.md).

Use the reviewed checkout and exact Stage 1 manifest supplied by Arthur. The design ID is `stage1-7f42caebd263fbb02c53`. Its manifest SHA-256 is `74208ef213c021e834da1227dde178af6753d84b0429e5b3c8d1d5920ff1d305`. Run the controller from a persistent login session and use the same user, checkout path and shared data root through the campaign. The commands below require review and active execution on the cluster.

## 1. Environment and storage

From a repository checkout on storage visible to compute nodes:

```bash
git rev-parse HEAD
sha256sum results/mixture_optimization/stage1/manifest.json
uv sync --extra gpu
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/absolute/shared/path/to/nanochat-stage1
export OMP_NUM_THREADS=1
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
sinfo -N -p champollion -o '%N %P %a %G %c %m'
squeue -u "$USER"
sacct -X -S today -u "$USER" -o JobID,State,Elapsed,AllocTRES
df -h "$NANOCHAT_BASE_DIR" .
quota -s
```

Set the site's CA bundle through the existing cluster environment helper if required. Verify shared paths, user quotas, filesystem locking, eight visible A100-SXM4-80GB GPUs per allocation, CPU/memory/account limits, duration limits and Slurm accounting. The default [settings](../configs/mixtures/stage1_campaign.json) request one exclusive node, eight GPUs, 64 CPUs, 512 GB and time limits of 4 h for parents and 1 h for children. The initial campaign concurrency is ten outstanding jobs. Edit a settings copy before preparing if site resource settings differ. Keep eight training ranks per experiment.

Use a dedicated shared data root if any historical build already uses the campaign's SFT aliases. In particular, historical V used a capped `tinygsm` under the same name as the full Stage 1 source. Preserve those original inputs. Restore the official tokenizer into the campaign root and reuse matching prepared caches or approved raw/task-data caches where practical. The stock preparer can rebuild an alias whose spec changed, so check the root before running it.

Keep raw and prepared datasets and identify the filesystems used for checkpoints, results and compilation caches. Check quotas and run `df` on each path. Preflight measures free space after data preparation. With the default cap of ten, it budgets **204 GiB** for 24 parents, 20 retained SFT payloads, ten concurrent temporary checkpoints, ten failed attempts and 60 GiB of working headroom for data, caches, logs and results. The estimate uses 2.25 GiB per checkpoint bundle. Historical base snapshots measured about 2.115 GB with eight optimizer shards. Confirm peak use on the pilots and adjust the `storage` settings before preparing if needed. Ongoing admission checks actual available space before submitting another job.

Production keeps all parents and optimizer shards and the top 20 successfully scored compatible SFT checkpoints. Set `sft_top_k` in your settings copy before `prepare --settings /absolute/path/to/settings.json`. Use `null` to keep every production SFT payload. With the initial manifest and concurrency of ten, that setting requires about 1,887 GiB free. Smoke retains its own payloads. Use runner `eval` mode for any additional evaluation so it holds the SFT tag lock. If you need direct access to an SFT payload from another process, use a campaign configured to retain all or coordinate that access with cleanup.

## 2. Approved inputs and capacity

Verify the archived official tokenizer in the shared store. If absent, restore the approved files from Rayane's archive before proceeding.

```bash
sha256sum "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
```

Expected hashes in that order:

```text
38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459
39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996
```

Preserve the historical FineWeb tokenizer build and any historical training data. The [proposed expansion config](../configs/data/mixture_campaign_pretraining.json) creates separate aliases for 8 FineWeb, 34 FineMath-4+ and all 10 CodeParrot-clean shards historically listed in the approved partial export. Query the current catalog counts before allocating storage and preparing data. Use an approved CPU session for preparation and token counting.

```bash
python -m scripts.mixture_campaign catalog
python -m scripts.prepare_data --config configs/data/mixture_campaign_pretraining.json --num-workers 8
python -m scripts.prepare_data --config configs/data/sft_full.json --only gsm8k,tinygsm,metamathqa,mbpp --num-workers 8
python -m scripts.prepare_data --config configs/data/sft_filtered.json --only magicoder_filtered,smoltalk_filtered --num-workers 8
python -m scripts.compute_sft_token_masses --only gsm8k,tinygsm,metamathqa,mbpp,magicoder_filtered,smoltalk_filtered --max-seq-len 1024
python -m scripts.mixture_campaign prepare
python -m scripts.mixture_campaign capacity --threads 8 --output experiments/campaign_joint_mixture/capacity.json
```

The capacity command verifies prepared train and validation content hashes and records raw shards, prepared documents, processed parts, tokenizer and per-rank token masses, with one BOS per prepared training document. This measures a pass over deduplicated prepared rows. The pretraining loader may fetch a different number of tokens including buffered and cropped tokens, and executed packed tokens can differ again. The pure-source demand is about 3.799B positions. Target **4.75B prepared BOS-inclusive tokens** per alias where feasible. Inspect the per-parent total and worst-rank nominal reuse in the preflight output. These estimates omit crop waste.

If building more approved shards is feasible, choose a fresh alias and revise both configs before the freeze. Build under the new alias and measure again. If approved CodeParrot or another source remains below target at its maximum available build, report that measured maximum and pure-source reuse ratio. Keep the pure points. Proceed with a lower-capacity build only after explicit review, adding e.g. `--accept-below-target codeparrot_joint10` to both preflight commands. Freeze the same aliases for all parents and domain validation probes. Do not mix builds across rows.

## 3. Freeze and run the reduced pilot

```bash
PROD=experiments/campaign_joint_mixture
SMOKE=experiments/campaign_joint_mixture_smoke
python -m scripts.mixture_campaign prepare --campaign "$SMOKE" --smoke
python -m scripts.mixture_campaign preflight --campaign "$PROD" --capacities "$PROD/capacity.json" --freeze
python -m scripts.mixture_campaign preflight --campaign "$SMOKE" --capacities "$PROD/capacity.json" --freeze
python -m scripts.mixture_campaign plan --campaign "$SMOKE" --tranche all
python -m scripts.mixture_campaign launch --campaign "$SMOKE" --tranche all --submit
python -m scripts.mixture_campaign status --campaign "$SMOKE" --refresh --detail
python -m scripts.mixture_campaign collect --campaign "$SMOKE"
```

The smoke campaign has its own identity, tags and results. It trains one parent for four updates and two SFT children for four updates. One child has zero GSM8K and MBPP. The other requests 0.1% MBPP. Check exact steps and eight parent optimizer shards, matching parent references, complete official per-question outputs, SFT calibration and exposure, checkpoint retention and controller accounting. Confirm shared checkpoint and cache visibility across nodes with the logged hosts and access tests. A same-host pilot leaves the cross-node check open. For retry validation, an operator may cancel one pending smoke child and retry its logical ID after Slurm records the cancellation. Smoke results appear separately from production observations.

## 4. Run and review the production-horizon pilot

```bash
python -m scripts.mixture_campaign plan --tranche production-pilot
python -m scripts.mixture_campaign launch --tranche production-pilot --submit
python -m scripts.mixture_campaign status --refresh --detail
python -m scripts.mixture_campaign collect
```

The pilot uses the existing `joint_mixture-P-1-3-1-r02` parent and three accepted children. Their recipes include pure MBPP, the low-GSM8K/MBPP anchor and the anchor excluding both. Check that they reach 7,246/148 steps, the optimizer shards and saved base checkpoint stay reusable, and each lineage fits 3 × 10¹⁸ FLOPs. Review the 100%-MBPP case for host/GPU memory and packing behavior. Verify official scoring outputs, domain probes, requested vs realized proportions and retention. Record measured timings separately from historical estimates.

Use the job IDs and attempt tags printed by `status --detail`:

```bash
sacct -j "$JOB_IDS" --format=JobID,State,Elapsed,MaxRSS,AllocTRES,NodeList
du -sb "$NANOCHAT_BASE_DIR/base_checkpoints/$PARENT_ATTEMPT" \
       "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$CHILD_ATTEMPT"
grep -Ei 'memory|cache|checkpoint' "$PROD/$CHILD_ATTEMPT/train.log"
```

Read `production_pilot_timing` from `observations.json` for actual stage means and a coarse wave projection when all three children ran intact. Use `.batch` rows for CPU MaxRSS if available. GPU peak memory, user quota, cross-node locks and schedule availability need cluster evidence. Incomplete or incompatible pilot observations block approval. Valid production pilot observations carry forward into Stage 1.

## 5. Launch, monitor and recover

After explicit approval of the production pilot:

```bash
python -m scripts.mixture_campaign approve --after-pilot-review
python -m scripts.mixture_campaign launch --tranche mandatory --submit
```

The live limit covers pending, running, completing and unconfirmed allocations in one shared campaign ledger. In another shell on the same checkout, set the limit with `python -m scripts.mixture_campaign set-concurrency 20`. Choose a limit based on approved resources and available space. Lowering it lets all admitted jobs finish and stops additional submissions until the outstanding count is below the new limit. The current controller picks up the change without a restart or manifest regeneration. Each child binds its exact completed parent and can start while other parents are still running. Parents get admission priority with a child lane when ready. An active parent with validated completion artifacts gets a native `afterok` dependency. Once Slurm records the parent as completed, the controller can admit its children directly. [Slurm job dependencies](https://slurm.schedmd.com/sbatch.html) · [Queue states](https://slurm.schedmd.com/squeue.html) · [Accounting records](https://slurm.schedmd.com/sacct.html)

```bash
python -m scripts.mixture_campaign status --refresh --detail
python -m scripts.mixture_campaign collect
python -m scripts.mixture_campaign launch --resume --submit
python -m scripts.mixture_campaign retry --id "$LOGICAL_ID" --submit
python -m scripts.mixture_campaign reconcile --attempt "$ATTEMPT_ID"
```

Ctrl-C stops the controller and leaves current Slurm jobs running. Resume continues the persisted request set. Use `--once` to process only one admission pass. If a storage pause leaves no outstanding jobs, address the reported free-space shortfall and use `launch --resume --submit`. Failed parents block dependents. A retry uses a fresh logical-attempt suffix, output directory and training checkpoint tag. If SFT completed and its evaluation failed, the default retry uses runner `eval` mode on the exact retained SFT checkpoint. It adds a scoring attempt to the same observation. Explicit `--force-training` overrides that path after review.

An uncertain `sbatch` reply retains its slot. Recover the job ID by the persisted job name. If neither Slurm command finds the job, check site accounting before releasing the slot with `reconcile --attempt "$ATTEMPT_ID" --confirm-not-submitted`. This command records absence and leaves a retry decision explicit. Missing accounting for a known job, invalid completed checkpoints, or inconsistent artifacts require investigation.

The controller ranks compatible completions by official overall validation score after refreshing Slurm. Check `status --detail` for the latest cleanup summary and inspect the training attempt's `results.json` for per-checkpoint archival evidence. Use `python -m scripts.mixture_campaign prune-checkpoints --apply` to run a cleanup pass separately from submission. A failed evaluation keeps the SFT payload for retry. A pruned payload leaves its score, logs, per-question outputs, metadata, calibration, exposure and compute accounting in the campaign archive and its observation in `observations.json`.

### Optional tranche, extensions and transfer

```bash
python -m scripts.mixture_campaign launch --tranche optional --submit
python -m scripts.mixture_campaign append --batch reviewed_extension.json
python -m scripts.mixture_campaign launch --ids "$NEW_LOGICAL_ID" --submit
python -m scripts.mixture_campaign status --refresh --detail
python -m scripts.mixture_campaign collect
tar -czf joint_mixture_results.tar.gz "$PROD"
```

`--tranche all` requests both tranches after approval. An extension records new logical IDs without disturbing pending or completed originals. Transfer the archive and its checksum. It contains configs, state, logs, metadata and per-question artifacts, including those for pruned SFT runs. The retained parent and SFT payloads live separately on shared checkpoint storage.
