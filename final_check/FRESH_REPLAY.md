# Fresh-root replay — live record

Requested by the user after the package audit. Slurm job **222869**, Jakku,
node `g100n040`, eight H100 GPUs, `NPROC=8`, four-hour allocation.

- Reviewed checkout: `/nfs/alili/CS433-submission`, commit
  `9c5a863c6675cd86dd8e12c00ba478adb9024f31`.
- Fresh input/output root: `/vast/alili/cs433-submission-replay-v1`.
- Logs and job evidence (outside the initially empty base):
  `/vast/alili/cs433-submission-replay-evidence-v1/`.
- Exact invocation: `NPROC=8 bash runs/experiment.sh`.
- Environment recreated with `uv sync --locked --extra gpu --python 3.12.13`.
- Site wrapper: `/nfs/alili/replay_submission_fresh.sh` configures the cluster CA
  and local per-job/rank compiler caches, without importing data or tokenizer.

The input base did not exist before launch. The script enforces an empty base;
the four FineWeb shards were downloaded into it. Protected code checks passed.
The official preparer completed part1/4 with1,048,417 unique documents at the
initial progress check. Job **222870** depends on `afterany:222869` and audits
tokenizer hashes, manifests, both evaluations, package structure and the Slurm exit
record. It writes `audit.json` even if the replay fails; this does not suppress
any input mismatch or substitute historical data.

## Verified progress at 15:21 CET

- FineWeb preparation finished: 4,182,360 training documents and 2,000 validation
  documents. Fingerprint `3ffcc40e161ce26cbef6b1763f875fc4f33e110477c2b31a6499bd20cfb19c98`
  matches the historical four-shard manifest candidate.
- The official tokenizer was trained from scratch (81.29 seconds reported).
  Both output hashes match the archived tokenizer exactly:
  - `tokenizer.pkl`: `38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459`
  - `token_bytes.pt`: `39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996`
- All64 FineMath shards downloaded. Official FineMath25 preparation reached
  part9/64 at this status check. No model training has started yet.
- Job222869 remains `RUNNING`; audit222870 waits on its termination. No exit
  receipt or final replay audit exists yet.

The reproduced tokenizer is direct fresh-build evidence for the selected tokenizer
bytes. It does not retrospectively prove which historical job trained the original.
Logs and the new FineWeb manifest are archived in `cluster-evidence/fresh-replay/`.
The tokenizer will be trained by the unchanged official script, then compared to
the archived hashes before model training. A mismatch must stop the replay.

**This is a launch/progress record, not a successful replay claim.** Completion
requires both model and package evaluations, exact input checks and runner exit0.
The selected original package and model remain separate and untouched. No official
submission or tag was created. The earlier package audit and full-context prefill
FLOP discrepancy remain documented in `CLUSTER_VERIFICATION.md`.
