# Filtered Stage 1 relaunch

The new campaign is `joint_mixture_filtered`, design `stage1-2fe5b0541c1773027fa8`. It reuses the original 21 mixture points, 3 independent same-seed repeats, and every SFT mixture and assignment. The new IDs separate all 24 parents and 768 children from the original observations. There are 648 mandatory and 120 optional children. Each full experiment uses 7,246 pretraining updates, 148 SFT updates and the original architecture, optimizer, SFT calibration and official benchmark.

| Logical source | Prepared alias | Reviewed build |
|---|---|---|
| FineWeb | `fineweb_edu2_joint15` | 15 authorized shards, continuous raw FineWeb-Edu score ≥ 2.0 |
| FineMath | `finemath_joint64` | 64 FineMath-4+ shards |
| CodeParrot | `codeparrot_joint10` | Existing 10-shard authorized Parquet export |

The FineWeb hook uses Rayane's archived SQLite scores. It checks raw shard hashes, classifier and partition identities, row counts, database integrity, and the archived threshold count before calling the official preparer. A duplicate across scoring groups uses the original eight-shard score. The official manifest fingerprints the threshold, code and study hashes, actual score snapshot hashes, and output content. The declared classifier cost is `1156178986715775614` data FLOPs, accounted for separately from training. Preflight also checks the approved catalog shard URLs, prepared fingerprint, official validation decontamination, and tokenizer identity.

Capacity measures BOS-inclusive raw and capped masses per rank with the official tokenizer and verifies prepared output content. Capped mass uses `min(length, T+1)` and feeds a lower bound on corpus-equivalent passes. The raw target stays at **4.75B** and the explicit exception is still required below that target. Train logs show source epochs for rank zero. Checkpoint exposure records aggregate executed input/target shares, cropping, and physical and capped buffers. The runner verifies capped scheduler and exposure metadata before marking a new parent complete.

## Cluster commands

Use the synchronized `filtered-mixture-campaign` checkout throughout. Run the data steps from an approved CPU session. The commands below use the previous verified VAST data root for existing CodeParrot, SFT, SFT caches and tokenizer artifacts and a separate VAST location for all new campaign state. Confirm the paths, approved resources and available quota locally on the cluster. The Stage 1 handoff records the cross-node locking check on VAST.

```bash
set -e
export STAGE1_BASE_DIR=/vast/alili/cs433-stage1/data
source runs/stage1_cluster_environment.sh
CAMPAIGN_PYTHON=/nfs/alili/CS433-epfl-llm/.venv/bin/python
unset EXPERIMENT_SOURCE_SNAPSHOT

PROD=/vast/alili/cs433-stage1-filtered/production
SMOKE=/vast/alili/cs433-stage1-filtered/smoke
DATA=configs/data/stage1_filtered_pretraining.json
MANIFEST=results/mixture_optimization/stage1_filtered/manifest.json
SETTINGS=configs/mixtures/stage1_filtered_campaign.json
MANIFEST_SHA=7af80392f58d5d891516692deb631d2c2bbeb4e5590ece2d61f2c354f67d2e01

"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign catalog
sha256sum "$MANIFEST" "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
```

Confirm the catalog reports 15 FineWeb, 64 FineMath and 10 CodeParrot shards. Confirm the tokenizer checksums against the [original cluster runbook](MIXTURE_CAMPAIGN_CLUSTER_RUNBOOK.md). If this data root lacks a raw directory, link the already-scored raw cache before preparation.

```bash
if [ ! -e "$NANOCHAT_BASE_DIR/raw" ]; then
  ln -s /nfs/alili/cs433-nanochat/raw "$NANOCHAT_BASE_DIR/raw"
fi

"$CAMPAIGN_PYTHON" -m scripts.prepare_filtered_pretraining \
  --config "$DATA" --alias fineweb_edu2_joint15 --scores /vast/alili/cs433-edu --num-workers 8
"$CAMPAIGN_PYTHON" -m scripts.prepare_data --config "$DATA" \
  --only finemath_joint64,codeparrot_joint10 --num-workers 8

"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign prepare --campaign "$PROD" \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" --settings "$SETTINGS"
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign prepare --campaign "$SMOKE" --smoke \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" --settings "$SETTINGS"
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign capacity --campaign "$PROD" --threads 8 --output "$PROD/capacity.json"

"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign preflight --campaign "$PROD" \
  --capacities "$PROD/capacity.json" --accept-below-target fineweb_edu2_joint15 codeparrot_joint10 --freeze
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign preflight --campaign "$SMOKE" \
  --capacities "$PROD/capacity.json" --accept-below-target fineweb_edu2_joint15 codeparrot_joint10 --freeze
```

The exceptions cover intentional FineWeb repetition and the previously approved CodeParrot capacity shortfall. Review the measured capacities and worst-rank pass bounds before freezing. If the FineMath build also falls short, review its measured capacity and explicitly approve it before adding it to both commands. The six historical SFT builds and their token-mass caches must match the accepted recipe. Restore them from the original Stage 1 data root if needed.

Run the reduced smoke and check that its one parent and two children complete with the expected optimizer shards, exposure, evaluations and ledgers. If site accounting still needs the controller fallback, set `STAGE1_SCONTROL_ACCOUNTING_FALLBACK=1` as described in the original handoff.

```bash
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign plan --campaign "$SMOKE" --tranche all
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign launch --campaign "$SMOKE" --tranche all --submit
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign status --campaign "$SMOKE" --refresh --detail
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign collect --campaign "$SMOKE"
```

The existing controller approval uses one production parent and three children that count toward the full campaign. Review their actual mixture, wall time, host RSS, GPU memory, complete benchmark outputs and scheduler evidence before approving. The full-horizon target is approximately 0.2 percentage points of aggregate mixture error.

```bash
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign launch --campaign "$PROD" --tranche production-pilot --submit
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign collect --campaign "$PROD"
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign approve --campaign "$PROD" --after-pilot-review
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign launch --campaign "$PROD" --tranche all --submit
"$CAMPAIGN_PYTHON" -m scripts.mixture_campaign status --campaign "$PROD" --refresh --detail
```

An interrupted compensated pretraining job needs a fresh attempt. Use the existing controller retry and checkpoint reuse procedures in the original runbook. All parent checkpoints and the top 20 scored SFT checkpoints are retained by the example settings.

For a future FineWeb threshold, change `notes.filter_provenance.raw_threshold` in a copied data config and use a fresh alias and campaign ID. Point the copied design config at the new data config and match its aliases in the campaign settings. Use `python -m scripts.generate_mixture_design --config <design-config> --output <new-design-directory> --no-plots`, then review the resulting manifest and supply its checksum to `prepare`.

## Local verification and remaining measurements

The generated manifest preserves the original mixture vectors, SFT assignments, repetitions, tranches, and training seed exactly. All 98 CPU tests passed with the opt-in two-rank Gloo tests enabled. Production and reduced smoke initialization, planning, and parent dry runs passed in temporary directories. Production preparation, capacity measurement with the full corpora, end-to-end scheduler performance on GPUs, and Slurm execution require the cluster.
