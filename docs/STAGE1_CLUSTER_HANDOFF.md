# Stage 1 pilot handoff — completed smoke and production pilot

Reviewed base commit: `cce777d`, pulled with fast-forward on `rayane_mixture`.
Accepted manifest: `stage1-7f42caebd263fbb02c53`, SHA256
`74208ef213c021e834da1227dde178af6753d84b0429e5b3c8d1d5920ff1d305`.
Scope: reduced smoke (4 updates parent + two children), then accepted production
pilot (one 7246-update parent + three 148-update children). Mandatory/optional
tranches remain pending explicit approval. No training, packing, calibration,
mixture-design or protected evaluator algorithm has been modified in this session.

## Site checks and adaptations

- Original tokenizer hashes match the runbook. Original `/nfs/alili/cs433-nanochat`
  prepared inputs are preserved; new sources are built in `/nfs/alili/nanochat-stage1`.
- Current approved catalog: FineWeb 15, FineMath 64, CodeParrot 10 shards.
- CUDA probe: torch 2.9.1+cu128, CUDA 12.8, NCCL 2.27.5, eight A100-SXM4-80GB
  visible on each of g100n052 and g100n053.
- Cross-node FileLock **fails on /nfs** (mount local_lock=all), job 218023.
  It **passes on /vast** (NFSv4.1, local_lock=none), job 218024. Controller state,
  checkpoints and SFT calibration caches will therefore live on VAST. Immutable
  prepared/raw inputs remain on NFS through symlinks; compilation caches use /tmp.
- Working production checkout: `/vast/alili/cs433-stage1/git-reference`.
  Production data root: `/vast/alili/cs433-stage1/data`.
  CPU preparation checkout: `/nfs/alili/CS433-stage1`.
- `sacct` cannot connect to slurmdbd at localhost:6819. Opt-in site fallback in
  campaign_slurm reads authoritative `scontrol show job --oneliner` records, not
  inferred success from files. Terminal records are persisted by the existing
  controller. MinJobAge=65530 seconds (~18h); missing records remain UNKNOWN and
  require review. MaxRSS unavailable through this fallback.
- `quota -s` fails for VAST (Operation not permitted); user quota is unverified.
  Observed free space: ~46,105 GiB NFS, ~481,159 GiB VAST, ~502 GiB /tmp per probe.
  Filesystem free space is not a guarantee of personal quota availability.
- 19 existing campaign tests and 2 new Slurm-fallback tests passed.

## Preparation and capacity

Jobs: 218018 FineWeb8; 218019 FineMath34; 218020 CodeParrot10; 218021 full/filtered
SFT inputs and token-mass caches; 218022 all-source capacity after dependencies.
Separate CodeParrot capacity check: 218025.

Maximum CodeParrot catalog build: 470,278 train documents, **2,381,840,413**
BOS-inclusive official tokens. Target is 4.75B. For a pure-code parent, nominal
reuse is **1.5949813 passes**, worst-rank nominal reuse **1.6485569**, before crop
waste. User explicitly approved this exception for both pilots, keeping pure
points. Both preflights use `--accept-below-target codeparrot_joint10`.
Other below-target sources still require review; no implicit waiver is applied.

SFT measured masses observed so far match accepted values: GSM8K 1,260,993;
TinyGSM 164,697,713; MetaMathQA 52,850,589; MBPP 71,360;
Magicoder filtered 25,647,584; SmolTalk filtered 322,131,095 content tokens.
Full identities are checked at preflight.

## Execution and pending evidence

Pilot-only login controller started via `scripts.stage1_start_controller.py`;
PID/job prerequisites are in `results/stage1_cluster/controller.json` on VAST.
It waits for 218022 and 218024, migrates caches to VAST, prepares/freeze-checks
separate production and smoke states, then launches smoke and production-pilot.
Any input/capacity/smoke failure stops before further launch. No approve command.

Configured global concurrency: 10 outstanding jobs. Production retention top20;
all parent optimizer shard sets preserved. Default preflight storage plan 204 GiB.
Actual admitted/peak concurrency, training/evaluation/probe timing, checkpoint
sizes, retention and exposure remain pending pilot execution. This document is
not a claim that the pilots completed. Cross-node shared path/lock probe passed;
parent-to-child checkpoint visibility is confirmed below.

## Final pilot results

All seven training jobs completed and were accepted by the existing controller.
No failed pilot evaluation occurred, so the recovery path was not exercised on
the cluster; its preservation/retry behavior passed the existing unit tests.

| Job | Stage | Host | Steps | Stage seconds | Official evaluation seconds | Final score /100 |
|---|---|---|---:|---:|---:|---:|
| 218029 | smoke parent | g100n052 | 4 | 84.89 | — | — |
| 218030 | smoke low-small-source child | g100n052 | 4 | 76.29 | 79.68 | 0.00 |
| 218031 | smoke zero-small-source child | g100n053 | 4 | 83.79 | 79.77 | 0.00 |
| 218032 | production parent P-1-3-1-r02 | g100n052 | 7246 | 2468.11 | — | — |
| 218033 | low GSM8K/MBPP anchor | g100n052 | 148 | 123.45 | 42.27 | 26.0746 |
| 218034 | no GSM8K/MBPP anchor | g100n053 | 148 | 123.71 | 44.82 | 27.3159 |
| 218035 | pure MBPP | g100n058 | 148 | 128.22 | 50.42 | 0.8896 |

Every child has 638 official per-question outputs, completed SFT domain probes,
and reused matching parent probes. Parent probes took about 13.1 seconds each;
production child probes averaged 12.55 seconds. Exact optimizer steps and lineage
are validated by the unchanged controller. Production lineages each total
2.999902738399101e18 FLOPs (99.9968% of B). Additional exploration across the shared
production parent and three children is 3.1199962210290893e18, counting the parent
once. Smoke compute remains separate (4.868654701215744e15).

Observed peak concurrent training allocations: smoke **2**, production pilot **3**;
configured admission limit **10**, persisted in status. All parent bundles retain
eight optimizer shards. Bundle size measured ~2,114,620,021 bytes (~1.97 GiB), below
the conservative 2.25 GiB setting. Production SFT payloads all retained by top20;
retention pending=false, deleted=[], deferred={}. Smoke has its own retained
payloads. Cross-node parent loading confirmed by children on g100n053/g100n058.
Logged peak GPU allocation: ~9402–9412 MiB (master-process measurement, not an
all-rank hardware maximum). CPU MaxRSS remains unavailable through scontrol.

### Capacity and exposure

| Source | Prepared BOS-inclusive tokens | Nominal pure-source passes |
|---|---:|---:|
| FineWeb joint8 | 5,780,761,862 | ~0.657 |
| FineMath joint34 | 5,908,783,017 | ~0.643 |
| CodeParrot joint10 | 2,381,840,413 | ~1.595 |

Parent requested 20% FineWeb /60% FineMath /20% CodeParrot. Fetched shares match
those requests approximately, but executed input shares after packing are
**30.3857% /61.5581% /8.0562%**. Recorded discarded crop tokens: 4,324,157,376,
cropping rate 53.207% by the instrument's consumed-document denominator. This is
an observed property of the supplied algorithm; it was not changed.

SFT calibrated content shares closely match requests:
- Low anchor requested GSM8K/TinyGSM/MetaMath/MBPP/Magicoder/SmolTalk =
  0.5/24.5/20/0.1/24.9/30%; actual approximately
  0.504/24.565/19.934/0.0965/24.855/30.045%.
- Zero anchor requested TinyGSM/MetaMath/Magicoder/SmolTalk =30/20/30/20%; actual
  approximately 30.061/19.872/29.990/20.078%.
- Pure MBPP: actual100%, ~1062.92 effective conversation passes over446 examples.
  Packing efficiencies: low anchor97.565%, zero anchor97.275%, pure MBPP97.815%.

Pilot timing projection supplied by the existing collector: mandatory ~5.446h,
all ~6.069h at the configured cap, coarse sequential-wave model excluding queue
and resource variability. These are projections, not measured full-campaign times.

### State after handoff

Production: completed4, not_requested788, outstanding0; pilot_approved_at=null.
Smoke: completed3, outstanding0. **No mandatory/optional tranche approval issued.**
Use the same VAST checkout and environment for subsequent review/admission.
Full exposure, calibration, retention, hashes, per-question outputs and status are
in the transferred campaign artifacts. `results/stage1_cluster/pilot_evidence.json`
contains the compact runtime/storage evidence.

Transferred archive: `/tmp/opencode/stage1-pilots-results.tar.gz`, remote copy
`/vast/alili/cs433-stage1/stage1-pilots-results.tar.gz`.
SHA256: `777d65839a9ddf4fc7f9d46012de9559533723ecce781c2c3e3ae71e638b75c7`.
Measured final usage: parent bundles4,229,239,792 bytes; SFT bundles10,573,103,723;
SFT cache3,743,076; prepared inputs29,390,908,024; results directory4,044,253.
Free checkpoint filesystem remains ~470TiB; prepared filesystem ~45TiB. User
quota is still unverified. Original historical source builds/checkpoints untouched.
