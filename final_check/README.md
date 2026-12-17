# Cluster handoff for the CS-433 final submission

**Cluster update:** packaging and two official H100 evaluations are complete.
See [CLUSTER_VERIFICATION.md](CLUSTER_VERIFICATION.md) for verified hashes, the
downloadable archive, the A100/H100 score discrepancy and remaining replay/FLOP
check requirements. Job222864 was cancelled while pending; jobs222865–222867
produced the new evidence. The checklist below describes the original handoff.

**Fresh replay:** job222869 is running from an empty base. FineWeb and the tokenizer
have been rebuilt with matching identities; FineMath preparation is in progress.
See [FRESH_REPLAY.md](FRESH_REPLAY.md). Full end-to-end completion is not yet claimed.

This temporary folder contains the handoff, the [model reference](FINAL_MODEL.md), the [verification record](SUBMISSION_AUDIT.md) and archived metadata. After collecting the final evidence, remove `final_check/` before tagging the official code. The runner, official packager, data card and tests have no dependency on this folder.

Package the **existing SFT checkpoint** `sft:fp-o-a-60-q13-lr40-b256:296`. Its archived official validation score is **50.41483516483516%**. The intended package uses that exact model and the `submission` branch's current runner. A fresh replay is a separate verification step. Keep its artifacts in a different directory.

## 1. Find the original checkpoint and archived evidence

| Artifact | Original cluster path or receipt |
|---|---|
| SFT model | `/vast/alili/cs433-stage1/data/chatsft_checkpoints/fp-o-a-60-q13-lr40-b256/model_000296.pt` |
| SFT metadata and compute ledger | `/vast/alili/cs433-stage1/data/chatsft_checkpoints/fp-o-a-60-q13-lr40-b256/meta_000296.json` |
| Tokenizer | `/vast/alili/cs433-stage1/data/tokenizer/{tokenizer.pkl,token_bytes.pt}` |
| SFT training receipt | `/vast/alili/cs433-final-autonomous-20261217/runs/fp-o-a-60-q13-lr40-b256/training.json`, Slurm job **222322** |
| Original official validation | `/vast/alili/cs433-final-autonomous-20261217/runs/fp-o-a-60-q13-lr40-b256/eval-000296/`, Slurm job **222341**. Preserve `result.json`, `evaluation.json` and `outputs.jsonl`. |
| PT source checkpoint | `/vast/alili/cs433-stage1/data/base_checkpoints/overnight-finemath-25-0-60-40-parent/{model_007246.pt,meta_007246.json,optim_007246_rank[0-7].pt}`. PT optimizer files are provenance for the warm-started SFT stage. |
| Prior package job | **222864**. Output root `/vast/alili/cs433-final-autonomous-20261217/handoff-finalist/`, with `candidate-1/`, `package/`, `package-evaluation.json`, `package-outputs.jsonl` and possibly `SHA256SUMS.json`. |
| Full provenance | Research branch `final-autonomous-results` at `1dd0db95cfe6b395ec9a21bdefd297205e07a56c`. Cluster campaign checkout recorded as `/nfs/alili/CS433-final-autonomous` at `7e93bc0` with site wrappers. Preserve historical checkouts and source archives separately. |

| Expected SHA-256 | File |
|---|---|
| `c4b97dcdab4360c7adc1321449bb4c43b4ae0443d9db87d5447675004fad7f0b` | `model_000296.pt` |
| `ea365721467dc6ebe4cb763224050c5b53a3a5dd2abad0f485f46611e709560c` | `meta_000296.json` |
| `38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459` | `tokenizer.pkl` |
| `39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996` | `token_bytes.pt` |
| `bb5ce93b612d46ca37849178f9a43cdc6c294a80320ce43789c63bfa255a0bab` | PT `meta_007246.json` |

Check job 222864 live. The archive confirms that it was launched. Its output and exit status have yet to be verified.

```bash
sacct -j 222864 --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
scontrol show job 222864
```

Check its recorded stdout/stderr and the old package/evaluation if present. The old package contains the previous reproduction script, so repackage with the new runner. If the original SFT path is missing, try `handoff-finalist/candidate-1/` or the old `handoff-finalist/package/policy/`. Pass the verified directory to the packaging command in §3. Independently validate the bytes against the table and the original `training.json` entry for step 296. [Archived checkpoint metadata](artifacts/winner-meta.json) has the original bytes and can verify a recovered pair. Missing or mismatched model bytes are a blocker. If the historical live or backup tokenizer and data artifacts are missing, recover authenticated originals in a separate staging root with the same layout, and point `NANOCHAT_BASE_DIR` at that root. Keep the original inputs and evidence read-only.

## 2. Verify data, provenance and checkout

Use a separate checkout on `submission` containing the reviewed commit. Preserve the cluster's original experiment checkout. Ensure Python 3.12.13 and `uv` are available, or have a previously installed matching environment. The reference training node used eight A100-SXM4-80GB GPUs, bf16, torch 2.9.1+cu128, CUDA 12.8, NCCL 2.27.5, Triton 3.5.1, NumPy 2.5.4 and tiktoken 0.14.0. Record driver, CUDA, packages, GPU visibility and effective attention backend for the new evidence.

The selected model's first ledger stage is from random initialization, and SFT inherits the PT model and optimizer. Training uses 7,246 PT and 296 SFT updates, zero RL and **2.999902738399101e18 training FLOPs**. Its two ledger stages specify these prepared fingerprints:

| Source manifest relative to `NANOCHAT_BASE_DIR/data` | Fingerprint |
|---|---|
| `overnight_finemath_25/manifest.json` | `dcef4f98d69744fa75fbb20a88bfa5cf56181c452fdb21a59c805d075902d6dc` |
| `codeparrot_joint10/manifest.json` | `e67c4bd81119e01576468f54c20847cb4e98ffe19672b1924d3a625809b7f2ec` |
| `sft/gsm8k/manifest.json` | `041b5f20507a8f447a021ada64493c105b7c96fd91b3abf44a9832dcd827b3ab` |
| `sft/tinygsm/manifest.json` | `f7253d358440d3ef82aa0a6ed747c9dd78f1e1d93600ac40ec7dc317adc0e29f` |
| `sft/metamathqa/manifest.json` | `1fdb072cdec5bb5d8d6828afb5f072eff7a1534bb000bea9e7466200befcc579` |
| `sft/mbpp/manifest.json` | `b141a30b4cec0defb7fec941a2a3d7422d151e35770f4956205a0cedae0f0bb5` |
| `sft/magicoder_filtered/manifest.json` | `8cae9c5628d222335e04700719c8a900a6cca19b46b513801fec6f9ac8f203db` |
| `sft/smoltalk_filtered/manifest.json` | `907d105219d17c03bc7230258893e6b147a501c8f2ae8492111d44b062aeafcd` |

Collect those eight original manifests, the two tokenizer files, the winning ledger and receipts, and the original tokenizer-training manifest if recoverable (`data/fineweb/manifest.json`). The latest live FineWeb alias may have been used for other experiments. Establish ownership from a historical tokenizer log, original tokenizer build snapshot or official manifest showing exactly `{"registry":"fineweb","num_shards":4}`. FineWeb is only tokenizer data, and the official model package's training manifest therefore lists eight sources. [Temporary artifacts](artifacts/) contain the full selected metadata and original FineMath manifest. The [recipe reference](../configs/submission/reference.json) retains the digests and fingerprints needed for replay. Retrieve the remaining original manifests and any immutable upstream dataset revisions from the winning data directories, preparation receipts, Hugging Face cache metadata, or the cluster snapshot used to train. Capture cache snapshot commit IDs alongside the archived input hashes when known. Do not infer revision IDs from timestamps or treat a newer cache entry as proof.

The filter uses FineMath-4+ native `score >= 4.21875` with the historical first-score-per-exact-text semantics. CodeParrot uses ten unfiltered catalog shards. The two SFT filters use `s_T > 0 AND (20*s_T >= l_T OR 10*s_T >= s_full)` at T=1024, while preserving conversations. Applicable model-based selection FLOPs are zero. Exploratory classifier costs belong in the research report.

## 3. Package and evaluate the existing winner

Run from the root of the reviewed `submission` checkout. Run evaluation in an existing allocated one-A100 GPU context, or use one GPU of an allocated node with the site's usual GPU binding. Verify personal quota before creating output. The path checks guard the original archive and leave scores outside the official package.

```bash
set -euo pipefail
export NANOCHAT_BASE_DIR=/vast/alili/cs433-stage1/data
export NANOCHAT_DTYPE=bfloat16
export OMP_NUM_THREADS=1
uv sync --locked --extra gpu --python 3.12.13
PY="$PWD/.venv/bin/python"
RUN=/vast/alili/cs433-final-autonomous-20261217/handoff-finalist-submission-v1
OUT="$RUN/package"
SPEC=sft:fp-o-a-60-q13-lr40-b256:296
"$PY" -m runs.submission_inputs check-code
# Before running this block, set CKPT to a recovered directory only if needed.
if [[ -n "${CKPT:-}" ]]; then
  "$PY" -m runs.submission_inputs check-selected "$CKPT"
  SPEC="$CKPT:296"
else
  "$PY" -m runs.submission_inputs check-selected
fi
if [[ -e "$OUT" || -L "$OUT" ]]; then
  echo "Choose a new package path: $OUT" >&2
  exit 2
fi
mkdir -p "$RUN"
"$PY" -m scripts.make_submission --model "$SPEC" --runner runs/experiment.sh \
  --data-card configs/submission/data_card.json --out "$OUT" | tee "$RUN/packaging.log"
"$PY" -m runs.submission_inputs check-package "$OUT" --selected
# Use the first GPU assigned to this process. If CUDA_VISIBLE_DEVICES is unset,
# confirm the allocation before using local device 0.
VISIBLE="${CUDA_VISIBLE_DEVICES:-0}"
CUDA_VISIBLE_DEVICES="${VISIBLE%%,*}" "$PY" -m scripts.evaluate --submission "$OUT" \
  --device-type cuda --batch-size 256 --output "$RUN/evaluation.json" \
  --save-outputs "$RUN/outputs.jsonl" | tee "$RUN/evaluation.log"
"$PY" -m runs.submission_inputs check-evaluation "$RUN/evaluation.json" --selected
(cd "$OUT" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$RUN/package-SHA256SUMS"
```

Expect no packaging data warnings, `data_flops = 0`, `OK, within budget`, and the four score counts 191/200, 42/147, 131/200 and 11/91. If a valid evaluation differs, preserve the full outputs and investigate score drift against job 222341, including GPU, environment, code-test timeouts and batch size. A score match is distinct from a cryptographic artifact check. Verify the package contains one SFT policy with metadata and tokenizer, `submission.json`, generated `data_manifest.json`, completed `data_card.json`, and the copy of the exact reviewed `runs/experiment.sh`. Keep alternative candidates and results outside it.

## 4. Official FLOP checks and separate fresh-root replay

The official handout recommends the architecture check below. Run both shapes and retain their logs.

```bash
OMP_NUM_THREADS=2 "$PY" -m scripts.check_flops --depth 12
OMP_NUM_THREADS=2 "$PY" -m scripts.check_flops --depth 12 --aspect-ratio 64 \
  --head-dim 128 --max-seq-len 1024 --window-pattern L --vocab-size 32768
```

The first command passed locally. With T=1024 and CPU math SDPA, the shipped estimator and checker agree for training and decode, but the checker measures dense prefill products and reports a **−7.31%** estimate error. The stock architecture, estimator and protected code are preserved. Record this result and confirm with course staff if the full-context checker is required and reproduces the discrepancy. Do not claim a full-context pass from the short run or raise the tolerance to suppress the result.

The assignment §5.3.7 explicitly asks for a full run of the experiment script from a fresh `NANOCHAT_BASE_DIR` before submission, and asks to check the package it creates. The handout shows `NPROC=4` as an example. Use the reference **8** ranks for this recipe when available. `NPROC=1,2,4,8` preserve trained positions and global batches. They change optimizer sharding, accumulation and rank-local packing. The historical replay script copied the tokenizer from outside the repo, so it does not demonstrate that this fresh runner has completed. Check whether equivalent fresh-root evidence already exists. With the team's separate authorization and resources for a full replay, run:

```bash
NPROC=8 bash runs/experiment.sh --dry-run
NANOCHAT_BASE_DIR=/vast/alili/cs433-submission-replay-v1 NPROC=8 bash runs/experiment.sh
```

This needs catalog access, sufficient quota and node RAM, and eight visible GPUs for the reference run. Plan for 100 GiB as an initial scratch allowance and confirm the quota against raw/prepared file sizes, checkpoints and caches. Verify the runner has no cache or private-path input populated in the fresh base. The runner checks archived raw digests, official prepared fingerprints, every prepared output's content hash, and both tokenizer file hashes. If the tokenizer differs, preserve the fresh artifacts and compare the build manifest, the ordered FineWeb sample, RustBPE/tiktoken and Torch versions, special token IDs and token mappings. Distinguish serialization drift from different token IDs. Do not bypass the identity check, silently substitute the archived tokenizer in the replay, or include a tokenizer generated from different data in the winning package. If a mutable catalog endpoint changed, locate and verify the original approved revision. Escalate unresolved provenance or replay failures to the team.

Save the replay logs, data identities, FLOP checks, standalone and packaged evaluation JSON, per-question outputs and new checkpoint ledger. Compare the stages and data fingerprints across runs. A replay may produce different final weights and a different validation score even on the reference topology. Preserve the selected original submission bytes regardless of the replica's score.

## 5. Final delivery checklist

- [ ] Verify the original checkpoint and tokenizer hashes and the winning receipt. Keep the PT parent metadata, optimizer provenance, original manifests and per-question evidence.
- [ ] Packaging prints no data warnings, the card includes `how_used` and `notes` and declares zero final model-based selection FLOPs.
- [ ] Official one-GPU packaged validation completes, produces all 638 results and confirms the strict budget. Retain all outputs and document any score drift.
- [ ] Run and record official architecture FLOP checks. Resolve the full-context prefill discrepancy with the teaching team if applicable.
- [ ] Demonstrate the end-to-end runner on an empty base and verify its generated package. Record any unmet requirement before release.
- [ ] Verify protected files and data hashes. Bind evidence to the exact reviewed repository commit and final package checksum.
- [ ] Archive this temporary folder with the cluster evidence, remove `final_check/` from the official code tree, and verify that the final runner hash matches the packaged `experiment.sh`.
- [ ] Prepare the separate course-template report (four pages maximum, unlimited appendix) with the lineage compute and shares, data selection and exploration compute, ablations, evaluation and decontamination analysis. Check the course delivery portal for upload details.
- [ ] The user reviews and publishes the repository at a tag, suggested `submission-v1`, and delivers the single-model kit and report through the course channel. Keep weights, training data, caches and bulky receipts out of Git.
