# FineWeb-Edu: completing the 15-shard sample

The original job `218895` finished all eight prefix shards (`00000`–`00007`):
8,363,014 raw rows visited by each worker and 8,346,490 unique content hashes
scored across all eight partitions. All final reports have status `finished`.

Continuation requested for the seven remaining catalog shards (`00008`–`00014`).
Download job `218898` uses the official catalog parquet endpoint and verifies
that its first eight URLs match the original `fineweb_joint8` input manifest.
The new files have parquet metadata checks, SHA256 hashes and record counts in
`results/edu-remaining7-download.json`.

Download job `218898` completed: 6,505,848 raw records across the seven shards.
Scoring job `218899` finished on `g100n052`; all eight final reports have status
`finished`. Across both runs, the union contains 14,817,470 unique texts and
10,336,015,339 full-document tokens according to the FineWeb `token_count` field.
See [the final distributions and retention tables](../results/fineweb_edu/README.md).
The continuation uses
`--start-shard 8 --shards 7`, the same pinned FineWeb-Edu model, float32, eager
attention, 512-token prefix, batch 32, and eight independent A100 workers.
Run from `/nfs/alili/CS433-fineweb-edu` using `runs/slurm_edu_remaining.sh`.

Snapshots and batch journals:
`/vast/alili/cs433-edu/remaining7-p8/part-{0..7}.*`.
Progress and final reports: `results/edu-remaining7-p8-part-{0..7}.json`.
Original eight-shard scores remain in `/vast/alili/cs433-edu/joint8-p8/`.

For a full-corpus distribution, union both score collections by content SHA256;
do not simply add document counts, since texts can occur in both shard groups.
Scoring FLOPs from both runs are additive, including any repeated inference on
cross-group duplicates. No heuristic filtering is applied before scoring.
