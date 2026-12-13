# CodeParrot scoring with Stack-Edu Python

Deployment: install/download and CPU dedup/resume test passed in job `218896`.
Scoring job `218897` completed on `g100n053` (8 A100 GPUs): all eight workers
reported `finished`, covering all 477,028 raw documents. Final database integrity,
partition disjointness and agreement with worker reports were verified.
See [the final distribution](../results/stack_edu/README.md), including raw-score
statistics, rounded-score histograms, retention by threshold and reproducibility data.

Requested model `HuggingFaceTB/stack-edu-classifier-python`, root checkpoint at
revision `2b36efbd7a00b5db416d7550c5ad42b561355517`. BERT/StarEncoder with a single
regression head, 124,187,137 parameters. Native prefix context 1,024 tokens of its
own tokenizer; no prompt or generation. Scores retained as raw regression values
and model-card `int(round(max(0,min(score,5))))` integers. These are educational
code-quality scores, not correctness probabilities. The model was trained on
Stack v2 annotations; transfer to CodeParrot needs downstream validation.

Corpus: all ten approved raw CodeParrot shards, `content` field, matching
`codeparrot_joint10` (477,028 raw records).
No heuristic prefilter, no rewritten or generated training text.

Runtime: existing isolated classifier environment `/nfs/alili/cs433-edu-env`,
one model per A100, 8 independent hash partitions on one champollion node.
Reference float32/eager, TF32 disabled, batch 16. No changes to training environment.
SQLite working databases are local; durable JSONL batch journals and atomic SQLite
snapshots are saved under `/vast/alili/cs433-edu/codeparrot10-p8/part-{0..7}.*`.
Each batch is persisted before continuing, snapshots every 100 batches and at exit.
Restart with same command/model/precision/batch/partition identity; completed hashes
are skipped. Scoring limit is 3h40 inside a 4h job, resume if necessary.

The model download manifest pins revision and file SHA256. Score cache records
raw-shard hashes, tokenizer/model identity, software, dtype and parameters. Reports
contain threshold counts for both raw and rounded scores, token usage, throughput
and C_data=2*N*scored_tokens (padding excluded; padded approximation also reported).
Combine the eight reports before declaring selection FLOPs in a training data config.
Using a score threshold requires the official catalog pipeline before training.

```bash
sbatch --output=results/stack-install-%j.log runs/slurm_stack_install.sh
sbatch --dependency=afterok:INSTALL_JOB --output=results/stack-score-%j.log runs/slurm_stack_score.sh
```

No training is launched. All scores remain available to compare thresholds without
rerunning inference. Weights and caches are not committed to Git.
