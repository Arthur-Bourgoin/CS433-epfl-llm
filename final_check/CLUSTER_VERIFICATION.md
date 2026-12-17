# Cluster verification — December 17, 2026

Verified checkout: `submission`, commit `9c5a863c6675cd86dd8e12c00ba478adb9024f31`.
The selected model bytes remain the original `sft:fp-o-a-60-q13-lr40-b256:296`.
No retraining, official submission, tag, or repository push was performed during
these checks. Old package job **222864** was cancelled while still pending, with
the user's agreement, because its old runner was superseded.

## Verified results

- **222865**, Jakku H100 node `g100n040`: package creation, protected-code and
  selected-model/data checks, official evaluation and both FLOP checks.
- **222866**, Jakku: repeated official evaluation of the same package.
- **222867**, CPU: all40 tests including opt-in distributed Gloo cases passed;
  source/parent evidence archived; compressed package created and each archived
  package file checked against its SHA256.
- Original checkpoint, metadata, tokenizer and packaged runner hashes match the
  selected reference and reviewed runner. All eight source manifests and prepared
  content hashes verified. No official packaging data warnings; `C_data=0`.
- Strict training budget: **2.999902738399101e18 FLOPs**, PT+SFT, no RL.

## Hardware-dependent score discrepancy

| Subset | Archived A100 | Packaged H100 | H100 repeat |
|---|---:|---:|---:|
| Arithmetic | 191/200 | 191/200 | 191/200 |
| GSM8K Easy | 42/147 | 44/147 | 44/147 |
| Python Math | 131/200 | 132/200 | 132/200 |
| MBPP Easy | 11/91 | 12/91 | 12/91 |
| Overall | 50.414835% | 51.154696% | 51.154696% |

The two H100 evaluations have identical outputs and correctness on all638 items.
Against A100, correctness differs on six items (five improvements, one regression).
The normal official-evaluation and strict-budget checks passed. The explicit
`check-evaluation --selected` equality-to-archived-scores check **failed** and its
traceback is retained; no score or validation criterion was rewritten. Hardware
and numerical/backend differences are a plausible explanation, not an isolated
causal conclusion. Environment and both prediction files are archived.

## Package available on cluster

Directory:
`/vast/alili/cs433-final-autonomous-20261217/handoff-finalist-submission-v1/package`

Compressed copy (689,607,869 bytes):
`/vast/alili/cs433-final-autonomous-20261217/handoff-finalist-submission-v1/submission-package-v1.tar.gz`

SHA256:
`19790ac2ba1181d05578acb7557b59ead8ef2e90700fbee83804c8f3484f4ffe`

Model SHA256:
`c4b97dcdab4360c7adc1321449bb4c43b4ae0443d9db87d5447675004fad7f0b`

Packaged runner SHA256:
`79e4af4ec0b8acdb6333f2cd96c82b3e3bab82250a4379b2f9807ad65698f05e`

## Unresolved before release

1. Official default FLOP check passed. Full-context T1024 again reports **−7.31%**
   prefill mismatch; training and decode match. Official checker and model estimator
   remain unchanged. This discrepancy needs teaching-team clarification if required.
2. A full fresh-root `runs/experiment.sh` replay has **not** been performed. The
   handoff explicitly calls for separate team authorization/resources for it.
3. A historical FineWeb manifest with exactly four shards was found and preserved,
   but its direct ownership link to the original tokenizer training is not proven.
4. Immutable upstream revisions for all original sources are not established;
   hashes of original raw/prepared data and live source manifests are preserved.
5. User/course report, final tag, removal of `final_check/` before official tagging,
   and delivery remain team-controlled. Do not mark these complete from this audit.

`cluster-evidence/` contains package checksums, tests, environment, FLOP logs,
packaged evaluations and predictions, comparison, and historical provenance.
It is temporary handoff evidence, not package content. The original `final_check/`
was independently archived in the cluster evidence directory before updates.
