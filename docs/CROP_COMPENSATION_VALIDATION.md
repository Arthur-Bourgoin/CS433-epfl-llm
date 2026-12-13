# Crop compensation validation

**Decision: keep the fetched-token scheduler for production.** The experimental mode balances its effective counters closely, but long documents in the shared buffer keep the realized mixture far from target. It failed the accuracy targets on the official-data samples, including at the tested production per-rank horizon. The implementation remains available as an opt-in loader mode.

## What the loader does

The default `fetched` mode selects the largest deficit pᵢ(F + 1) − Fᵢ when the shared buffer has fewer than 1,000 documents. It pulls one batch of at most 128 documents from the chosen source and counts the full tokenized lengths with BOS. Python's `max` gives ties to the first active source in mixture order. The mixture parser removes zero-weight sources. Each source cycles through sorted Parquets and their row groups. Each distributed rank has its own source cursors, counters and buffer. Ranks stride row groups, or stride rows when the file has fewer row groups than ranks.

Each packed row has T+1 positions. The packer takes the longest buffered document that fits, or when none fits it takes the shortest document and discards its suffix. Equal lengths preserve buffer insertion order. Inputs omit the final row position and targets omit the first, so each has T positions. The existing instrument marks training batches as executed separately and accounts for any unused prefetched batch. This study generated data without a model. Its reported input and target positions are generated positions.

Setting `scheduling_mode="crop_compensated"` on the existing loader subtracts source-specific cumulative discarded suffix lengths before choosing the next refill. The best-fit search and the fetched counters are unchanged. The mode tracks source tags in the physical buffer even with exposure disabled. The default path, including the validation default, uses the original algorithm. There is no training CLI or campaign integration. A legacy resume restores its approximate row-group cursor and fetched counts with an empty buffer. The opt-in mode marks its returned state and rejects resume from either old or compensated states. The legacy mode also rejects a compensated state.

## Accounting and convergence limits

For a fresh session, let Fᵢ be fetched tokens, Cᵢ discarded suffix tokens, Rᵢ retained packed positions, and Bᵢ tokens still buffered. Every fetched position is somewhere in these three categories. Thus Fᵢ = Rᵢ + Cᵢ + Bᵢ and the scheduler's effective counter Eᵢ = Fᵢ − Cᵢ = Rᵢ + Bᵢ. With E = R + B,

```text
Rᵢ − pᵢR = (Eᵢ − pᵢE) − (Bᵢ − pᵢB)
|Rᵢ/R − pᵢ| ≤ (|Eᵢ − pᵢE| + B)/R.
```

The terms describe error from effective-counter imbalance and from the unequal token mass still buffered. The input share differs from the packed share by at most 1/(T+1): the packed distribution is a weighted average of the input distribution and the distribution of the one position omitted per row. The same reasoning applies to targets. Effective counters can decrease on crops, so the monotone fetched-counter argument does not give a convergence guarantee for this mode. The study measures finite-horizon behavior.

## Official-data samples

The sampler used two official train Parquet shards per source, picked row groups with a fixed seed, and sampled 10,000 documents per shard. It read only the footer and text column chunks with verified HTTP 206 ranges, pinned each resolved export revision, then passed the sample through the existing preparation pipeline with the catalog formatter. The output retained the official deduplication, decontamination, ordering and holdout behavior. The loader used the unchanged official 32,768-token tokenizer, with BOS 32759 and matching hashes for both artifacts. The [sampling record](../results/crop_compensation/sampling.json) holds the resolved URLs, revision hashes, sampled row groups, checked tokenizer hashes and prepared fingerprints.

| Source | Catalog shard indices | Train documents | BOS-inclusive train tokens | Length P50 / P95 / max |
|---|---|---:|---:|---:|
| FineWeb sample-10BT | 0, 4 | 19,000 | 13,237,769 | 398 / 2,024 / 55,447 |
| FineMath-4+ | 0, 17 | 19,000 | 31,282,103 | 932 / 5,035 / 245,411 |
| CodeParrot-clean partial export | 0, 5 | 18,984 | 94,037,302 | 2,138.5 / 17,632.7 / 423,343 |

The preparation downloaded **181,919,388 bytes** in 93 verified partial reads plus catalog responses, with a 350 MB limit and a 1 GB hard ceiling. It took **174.4 s** and left **162.5 MB** of prepared Parquets. No raw shard copies are kept. Full document length statistics and package-independent provenance are in the JSON files. A pilot tokenized the prepared train documents once, cached the ordered lengths locally, and completed in **40.2 s** with **397 MiB** peak RSS. The local sample is much smaller than a production build, so its absolute crop rates and restart counts cannot be extrapolated directly.

## Convergence and filtering

The indexed simulator preserves the real loader's insertion order for equal-length documents. It replays each source's exact rank, file, row-group and refill-batch order. The runs used T=1024, a 1,000-document buffer and refill size 128. The one-rank checkpoints were 100,352, 1,000,448, 5,000,192, 10,000,384 and 50,000,896 generated input positions. The full simulation including the two long ranks took **19.1 s** with **237 MiB** peak RSS when reusing the length cache. Its timings describe simulation only.

Absolute maximum source error in percentage points, in FineWeb / FineMath / CodeParrot order:

| Requested mix | Fetched 10M | Compensated 10M | Fetched 50M | Compensated 50M |
|---|---:|---:|---:|---:|
| Balanced thirds | 22.27 | 24.00 | 20.53 | 20.29 |
| 40 / 0 / 60 | 35.23 | 37.29 | 32.05 | 25.87 |
| 20 / 0 / 80 | 32.18 | 32.18 | 28.51 | 18.15 |
| 0 / 60 / 40 | 21.76 | 24.58 | 20.21 | 21.10 |
| 60 / 20 / 20 | 18.66 | 19.35 | 16.27 | 13.82 |
| 49.5 / 0.5 / 50 | 33.48 | 34.79 | 30.05 | 26.66 |

None reached the targets of **<1 pp at 10M** or **<0.5 pp at 50M**. In the rare-source mix, a nominal 0.5% FineMath became 0.775% at 50M with compensation. The much larger overall error came from the two dominant sources. Across the six original mixes at 50M, compensation changed the overall cropping rate by **−0.34 to +3.77 pp**.

**The buffer explains most of the failure.** At balanced thirds and 50M, the effective CodeParrot deviation divided by R was **+0.24 pp**, while the excess CodeParrot buffer mass contributed **−20.53 pp** to its realized packed share. In the 20/0/80 case, the compensated buffer held **49.10M tokens across 999 documents** at 50M positions. The scheduler gives a whole buffered document credit as soon as it arrives. Many long documents cannot fit in any row, so their credited mass can persist while best-fit uses short documents and only crops the shortest available overlength documents.

The filtered condition removed **3,077 FineWeb documents (16.19%) and 7.07M tokens (53.44%)** with BOS-inclusive length over 1,024. It reused the cached lengths and preserved survivor order. Original and filtered experiments used the same scheduler parameters.

| Requested mix | Fetched 50M after filter | Compensated 50M after filter | Crop rate fetched → compensated |
|---|---:|---:|---:|
| Balanced thirds | 26.91 | 21.09 | 34.96% → 40.37% |
| 40 / 0 / 60 | 38.70 | 28.22 | 36.87% → 48.01% |
| 20 / 0 / 80 | 36.79 | 19.39 | 56.97% → 66.11% |
| 60 / 20 / 20 | 22.71 | 18.52 | 18.85% → 21.41% |

Compensation helped all four filtered mixes at 50M and still missed the accuracy target. For 20/0/80, filtering increased FineWeb restarts from 2 to 5 with fetched scheduling and from 2 to 3 with compensation. Each mode recorded one CodeParrot restart in this comparison. The full [convergence data](../results/crop_compensation/convergence.json) distinguish fetched, packed, generated input and target shares, outstanding buffer mass, counts of fetched/cropped/packed documents, and per-source restarts. They report processed retention R/(R+C) and fetched retention R/F as separate measures.

Two streams from an eight-rank layout were also tested at **474,873,856 positions per rank**, for 20/0/80. The original scheduler missed by **27.79 and 26.95 pp**. Compensation reduced that to **7.61 and 5.73 pp**, above the **0.1 pp** target. Those are two of eight rank streams, using the sampled corpus. Rank 0's compensated buffer reached **181.06M tokens**. Its crop rate rose from **69.56% to 75.19%**, and CodeParrot restarted 125 times versus 90 under fetched scheduling in that small rank-local sample.

![Convergence curves on official data samples](../results/crop_compensation/convergence.png)

## Actual CPU dataloader and tests

The CPU benchmark used the real PyTorch loader, B=16, T=1024, two tokenizer threads and one PyTorch thread. The short benchmark used eight warm-up batches and three timed repetitions of 64 batches per mode, switching the execution order. The extended check used 128 warm-up batches and 512 timed batches once per mode. These measurements time generation and the diagnostic counters. They include no model computation and establish no GPU throughput result. The benchmark also compares its counters exactly against the cached-length simulator on the same sample and horizon.

| CPU benchmark | Fetched positions/s | Compensated positions/s | Throughput change | Final mixture error fetched → compensated |
|---|---:|---:|---:|---:|
| Short, balanced thirds | 621,308 | 699,233 | +12.5% | 27.90 → 30.85 pp |
| Short, 20 / 0 / 80 | 546,384 | 552,715 | +1.2% | 48.31 → 49.96 pp |
| Extended, balanced thirds | 870,445 | 845,423 | −2.9% | 22.70 → 23.50 pp |
| Extended, 20 / 0 / 80 | 738,020 | 737,883 | −0.02% | 31.70 → 31.70 pp |

Short throughput is the median across three repetitions and each run generated 1,179,648 positions including warm-up. Extended runs generated 10,485,760 positions each. At the extended horizon, the recorded overall crop rates were 31.85% versus 31.65% for balanced and 50.98% in both modes for 20/0/80. The times and batch counts are in the [short](../results/crop_compensation/benchmark.json) and [extended](../results/crop_compensation/benchmark_extended.json) JSON files. All 16 runs matched the simulator's source counters exactly. Peak RSS remained below **0.82 GiB** under the benchmark configuration. The short and extended speed measurements support a small CPU overhead on these runs. They use different warm-up horizons, and the extended figures are single measurements.

The new tests compare both schedulers' exact refill and document-packing traces, tensors and per-source counts against the real CPU loader. They also check the indexed packer against a simple linear scan, early buffered-token effects under unequal lengths, a single active source, zero-weight sources, rank partitioning, determinism, instrumentation independence, and rejection of unsupported resume. Existing exposure tests cover legacy resume and prefetch accounting.

All **86 repository tests passed**, including the six new tests and both opt-in two-rank CPU Gloo tests. The Gloo check required loopback socket access. The archive checksum of the accepted Stage 1 manifest still matches the original.

## Reproduce

From the repository root with the project environment active:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.sample_crop_compensation \
  --base /tmp/cs433-crop-reproduction \
  --pinned-plan results/crop_compensation/sampling.json \
  --max-download-bytes 350000000

.venv/bin/python -m scripts.validate_crop_compensation \
  --base /tmp/cs433-crop-reproduction --output /tmp/cs433-crop-reproduction-pilot \
  --only simulation --pilot

.venv/bin/python -m scripts.validate_crop_compensation \
  --base /tmp/cs433-crop-reproduction --output /tmp/cs433-crop-reproduction-results \
  --only simulation --long-ranks 0 1

.venv/bin/python -m scripts.validate_crop_compensation \
  --base /tmp/cs433-crop-reproduction --output /tmp/cs433-crop-reproduction-results \
  --only benchmark --batches 64

.venv/bin/python -m scripts.validate_crop_compensation \
  --base /tmp/cs433-crop-reproduction --output /tmp/cs433-crop-reproduction-extended \
  --only benchmark --warmup 128 --batches 512 --repetitions 1

python3 -m scripts.plot_crop_compensation \
  /tmp/cs433-crop-reproduction-results/convergence.json /tmp/cs433-crop-reproduction-results/convergence.png

.venv/bin/python -m unittest discover -s tests -p test_crop_compensation.py -v
.venv/bin/python -m unittest discover -s tests -p test_pretrain_exposure.py -v
GLOO_SOCKET_IFNAME=lo CS433_TEST_GLOO=1 .venv/bin/python -m unittest discover -s tests
```

The plotting command uses Python with Matplotlib installed. All documents, the tokenizer link and the length cache stay in the local sample root. The repository holds only aggregate results and provenance for the study.

## Recommendation

Keep the production recipe unchanged for the deadline. This experiment validates the implementation of F−C feedback and rejects its accuracy on the tested samples. A possible small follow-up is to cap the credit of each **buffered** document at T+1 positions and revoke any difference when it is packed. That addresses the inflated buffer credit directly, but it is a different schedule and would need the same tests and measurements before use. It was not implemented here. Any change to refill order can also change document selection and training behavior even at a matched realized mix. No model-quality or Campaign 1 comparability claim follows from loader-only tests.
