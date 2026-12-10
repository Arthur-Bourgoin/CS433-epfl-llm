# Execution-level variance decomposition

Historical training and protected evaluator files are unchanged. New scripts only
orchestrate runs and inspect artifacts. Branch begins at preserved variance commit
879afae, deliberately excluding later token-exposure instrumentation/calibration.

`plan.json` records score-blind fixed-seed parent selections and shuffled round-robin
launch order. Selection seeds differ from execution seed 42. S001 is a pilot and,
if verified, counts as repetition 1 for its parent among 60 SFT executions.

Before launch, `variance_audit` compares historical source archive contents against
the checkout, verifies all 15 pretrained/final checkpoints and all 120 optimizer
shards, fingerprints every training source, and SHA256-hashes selected parent files.
Every run rechecks immutable-file size/mtime and audited code hashes. Artifacts and
unique output tags prevent overwriting original checkpoints. No temporary weight
deletion is configured.

Each inference job requests one visible A100 but an **exclusive physical node**,
with 32 CPUs and 128GB RAM requested, to avoid Python timeout contamination from
co-located evaluations. This is deliberately conservative: active GPU-hours and
reserved node-capacity GPU-hours are distinguished. Each SFT job uses eight A100s,
64 CPUs and 512GB RAM; official evaluation is a separate single-process invocation.
Array maximum is 15; actual concurrency depends on cluster availability and is
derived from completed-run timestamps and recorded start-time squeue snapshots.

```bash
python3 -m scripts.variance_plan
python -m scripts.variance_audit
# Submit inference array and S001 pilot after successful audit.
# Pilot-dependent CPU launcher validates S001 before submitting S002–S060.
python3 -m scripts.variance_analysis
```

Analysis writes all planned rows to inference_runs.csv (100) and sft_runs.csv (60),
leaving missing results blank. It computes pp² components only after relevant
groups have all 20 completed results, and preserves negative raw differences.
Output comparisons use official solver outputs; raw math reasoning is not fully
observable without modifying the protected evaluator (which is not done).
