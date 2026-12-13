# Capped crop compensation for pretraining

## Scope and decision

The prior [simulation study](CAPPED_CROP_COMPENSATION_VALIDATION.md) missed the original thresholds. Its eight-rank aggregate error was at most 0.149 percentage points at the production horizon and its worst individual rank had 0.168 pp error. The team accepted that accuracy for this project, with an approximate **0.2 pp aggregate target** for future production training. The original thresholds and measured simulation results remain in the study.

Following local CPU validation, the team adopted `capped_crop_compensated` as the default for fresh pretraining CLI runs and newly generated designs. Production training will measure end-to-end throughput, host memory and realized mixture accuracy as it runs. The figures below come from local loader measurements or sample-based simulation.

## Implementation

The implementation follows the simulator's Eᵢ = Rᵢ + Aᵢ. A document of BOS-inclusive length L earns min(L, T+1) credit when fetched. Removing it after retaining k positions debits min(L, T+1) − k from Eᵢ and removes its entire capped credit from Aᵢ. On a full fit the debit to Eᵢ is zero. Buffer entries still hold their full token lists. The best-fit search, shortest fallback, tie order, BOS, position shifting, refill size and rank partitioning stay in the existing code path. Source tags stay aligned with buffer removals even when exposure instrumentation is off.

- [dataloader.py](../nanochat/dataloader.py) adds the mode, keeps physical fetched counts in `state["tokens"]`, and records rank-local `effective_tokens` and `capped_buffered_tokens` for capped runs. Those state fields include generated positions through the current yielded batch.
- [pretrain_exposure.py](../nanochat/pretrain_exposure.py) optionally reports physical buffer tokens, capped buffer credit and generated packed positions plus capped credit. Existing executed and prefetched counters retain their meanings. The optional statistics are reduced across ranks at training checkpoints along with the existing counters.
- [base_train.py](../scripts/base_train.py) records the resolved mode in checkpoint `user_config`. A fresh CLI pretraining run defaults to capped, a CLI resume without a mode uses the legacy fetched resume path, and the validation dataloader uses fetched. Both `fetched` and `crop_compensated` are explicit overrides for fresh runs.
- [run_experiment.py](../scripts/run_experiment.py) resolves a missing `pretraining.scheduling_mode` to `fetched` and passes the resolved mode explicitly to the trainer. New result metadata and the runner's resolved config record the effective choice. [Design generation](../scripts/generate_mixture_design.py) writes an explicit mode in new recipes and their hashes. Archived recipes with an omitted mode keep their original hashes and fetched semantics.
- [Loader fixture tests](../tests/test_crop_compensation.py), [exposure tests](../tests/test_pretrain_exposure.py) and [runner tests](../tests/test_experiment_runner.py) cover the new mode, two-rank prefetch accounting and the runner flag. The [benchmark worker](../scripts/benchmark_capped_crop_loader.py) and [plotter](../scripts/plot_capped_crop_loader.py) provide CPU validation. The [ignore file](../.gitignore) exposes JSON and figures in the dedicated output directory.

**Resume:** Existing checkpoints do not store the physical document buffer, its source IDs or per-rank iterator position within each fetched row group. Both compensated modes reject a resume. An attempted resume of a compensated checkpoint through fetched mode also fails, avoiding a silent scheduling change. Legacy fetched-to-fetched resume retains its original approximate behavior. A failed compensated pretraining run needs a fresh training attempt; a new SFT child can still warm-start from a successfully completed parent checkpoint.

## Local validation protocol

Reused the verified lengths, tokenizer and prepared Parquets from the previous study (19,000 FineWeb, 19,000 FineMath and 18,984 CodeParrot documents). All three modes ran on the actual tensor loader with B=16, T=1,024, two tokenizer threads, one PyTorch thread, a 1,000-document refill threshold and 128-document refills. Workers ran sequentially on an Intel Core i5-1245U with Python 3.12.3, PyTorch 2.9.1 CPU, tiktoken 0.14.0 and PyArrow 25.0.1. The short suite used eight warm-up batches plus two 32-batch timing windows with two repetitions per mode. The long suite sampled timing and memory up to approximately 50M positions for balanced thirds and the 20/0/80 CodeParrot-heavy mix.

The worker's soft limit was **2,350 MiB RSS** or **2,500 MiB minimum system available RAM**, with an additional guard for 24 MiB of system-wide swap writes during one worker. The supervisor terminated a worker at **2,650 MiB RSS** or below **1,900 MiB available system memory** if it crossed that limit within a batch. The machine had about **5.8 GiB available** when we set the guard. Timing performance spent as little as possible on metering; RSS and swap checks still run per batch, and the supervisor samples separately. Memory numbers include the Python process, PyTorch and Arrow libraries, buffered token lists, and other active allocations.

Fixture tests compare exact ordered refill and pack events, tensors and counters against the simulator. They cover pure and zero-weight sources, a rare positive source, very long documents, first-tie selection, packing multiple documents into one row, actual rank strides, and contexts of 7 and 19. The small independent simulator scan computes credits directly from the buffered documents. In every official-data timing run, the benchmark compares the physical counts, capped counts, source epochs, generated input and target counts, and the capped scheduler's effective state to the simulator at each recorded horizon. The benchmark calls the exposure hook to count each consumed tensor batch and uses no forward or optimizer step.

## Repeated short benchmarks

Each cell is the median thousands of input positions per second after warm-up, with the two-run range in brackets. Each run generated 1,179,648 positions including warm-up. These measurements show startup-era variability. The long-run windows give the sustained comparison. All six mixes and all three modes completed both repetitions. [Short-run data](../results/capped_crop_loader/short.json) · [Throughput comparison](../results/capped_crop_loader/throughput.png)

| Requested mix | Fetched | Crop-compensated | Capped |
|---|---:|---:|---:|
| Balanced | 611 [596–626] | 591 [567–615] | 706 [705–708] |
| 40/0/60 | 583 [531–634] | 614 [609–620] | 526 [523–529] |
| 20/0/80 | 560 [554–566] | 558 [554–562] | 609 [596–623] |
| 60/20/20 | 665 [636–694] | 651 [633–668] | 649 [616–681] |
| Pure FineWeb | 699 [695–704] | 703 [665–741] | 674 [594–754] |
| Pure CodeParrot | 620 [618–622] | 657 [646–669] | 656 [652–661] |

Depending on source and scheduler, the median timed batch took 23–31 ms. Peak process RSS ranged from 367 to 571 MiB and the eight-batch warm-up took about 0.5–1.6 s. All short runs stayed in the first sample pass. Pure-source runs supplied identical input shares and crop counts across modes. Pure CodeParrot cropped 36.7% of processed tokens, compared with 4.5% for pure FineWeb at this horizon.

## Longer runs

Rates are thousands of generated input positions per second. The first rate covers startup and the first 10.01M positions. The late rate covers 10.01M to the achieved end. A memory-guard stop during a window is included in that run's final measurement. See [long-run data](../results/capped_crop_loader/long.json) and [window throughput](../results/capped_crop_loader/window_throughput.png).

| Requested mix | Scheduler | End (M positions) | Time (s) | First 10.01M | Late rate | Peak process RSS (MiB) | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| Balanced | Fetched | 50.00 | 61.6 | 752 | 830 | 996 | Complete |
| Balanced | Crop-compensated | 50.00 | 62.5 | 730 | 820 | 1,007 | Complete |
| Balanced | Capped | 50.00 | 67.1 | 703 | 757 | 1,223 | Complete |
| 20/0/80 | Fetched | 13.16 | 20.5 | 632 | 680 | 879 | Swap guard |
| 20/0/80 | Crop-compensated | 30.75 | 45.1 | 645 | 703 | 1,190 | Swap guard |
| 20/0/80 | Capped | 50.00 | 75.1 | 615 | 680 | 1,574 | Complete |

Startup to the first eight generated batches took 0.81–1.28 s, including the first refills. Worker setup after imports took 0.03–0.04 s. The two guarded runs crossed 24 MiB of system-wide swap writes at 5.15 and 4.88 GiB of minimum available RAM, respectively. The guard measures traffic across the whole machine. Its trigger does not identify the process responsible for the swap traffic.

For balanced thirds, capped throughput from 10M to 50M was 8.8% below fetched at the same nominal mix. It supplied 32.31% CodeParrot at 50M versus 12.80% for fetched. For 20/0/80 the 10M-to-30M capped rate was 678k positions/s versus 705k for uncapped compensation (3.8% lower). The capped windows after 10M stayed in 737–793k positions/s for balanced and 668–695k for 20/0/80. Physical memory continued growing while rates fluctuated within those bands. Each long result is a single worker measurement.

### Cropping and repetition

Fetched/retained includes documents still in the buffer. Processed/retained excludes that outstanding mass and equals `1 / (1 − crop rate)`. Realized mixtures and crop rates use FineWeb / FineMath / CodeParrot order. Stream restarts count new passes through the sample, including repeats in the buffered documents. A source absent from the request is shown as a dash in its crop-rate column.

| Mix and horizon | Scheduler | Realized input share (%) | Fetched / retained | Processed / retained | Crop overall (%) | Crop by source (%) | Restarts |
|---|---|---|---:|---:|---:|---|---|
| Balanced, 50M | Fetched | 51.88/35.32/12.80 | 2.39 | 1.86 | 46.4 | 31.0/48.9/69.6 | 3/1/0 |
| Balanced, 50M | Crop-compensated | 47.07/39.89/13.04 | 2.44 | 1.90 | 47.3 | 31.2/49.1/69.8 | 2/1/0 |
| Balanced, 50M | Capped | 33.85/33.84/32.31 | 3.17 | 2.42 | 58.6 | 32.2/51.0/73.6 | 1/1/1 |
| 20/0/80, 10M | Fetched | 52.23/0/47.77 | 4.02 | 2.01 | 50.3 | 28.0/–/62.9 | 0/0/0 |
| 20/0/80, 10M | Crop-compensated | 52.23/0/47.77 | 4.02 | 2.01 | 50.3 | 28.0/–/62.9 | 0/0/0 |
| 20/0/80, 10M | Capped | 22.04/0/77.96 | 5.30 | 2.72 | 63.3 | 30.1/–/67.6 | 0/0/0 |
| 20/0/80, 50M | Capped | 20.41/0/79.59 | 4.86 | 3.75 | 73.4 | 33.5/–/76.9 | 1/0/2 |

The capped aggregate errors at 50M were **1.023 pp** for balanced and **0.406 pp** for 20/0/80. Both exactly match the one-rank simulation for this horizon. The smaller production-horizon aggregate errors come from the previous eight-rank simulation.

### Matched realized mixture

At the common 10,010,624-position horizon, local simulator bisection selected a fetched request of **6.640625/0/93.359375** to approximate the realized capped 20/0/80 mixture. The final CodeParrot shares differed by **0.017 pp**. Historical calibration coefficients were unnecessary. Rates exclude the eight-batch warm-up. [Fetched match data](../results/capped_crop_loader/matched.json) · [Capped reference data](../results/capped_crop_loader/long.json)

| Measure | Fetched, matched request | Capped, 20/0/80 request |
|---|---:|---:|
| Realized input share (%) | 22.059/0/77.941 | 22.043/0/77.957 |
| Rate (thousands of positions/s) | 674 | 659 |
| Processed / retained | 2.72 | 2.72 |
| Fetched / retained | 5.30 | 5.30 |
| Overall crop rate (%) | 63.3 | 63.3 |
| FineWeb / CodeParrot crop rates (%) | 30.05 / 67.62 | 30.11 / 67.62 |
| Peak process RSS through 10M (MiB) | 927 | 920 |
| Physical buffer, FineWeb / CodeParrot (M tokens) | 0.33 / 25.51 | 0.33 / 25.50 |
| Stream restarts | 0/0/0 | 0/0/0 |

The capped worker was 2.3% slower after warm-up in this one comparison. Cropping, fetched mass and peak RSS were similar. At this horizon, supplying the additional CodeParrot explains the large processing and cropping differences seen at equal requested mixtures. A single matched run does not isolate a small timing effect or predict end-to-end GPU training throughput.

### Filtered FineWeb

The temporary length-filtered view removed 3,077 FineWeb documents (16.2%) and 7.07M BOS-inclusive tokens (53.4%) by excluding lengths above 1,024. The same 20/0/80 request was used for all modes. The fetched and uncapped workers reached 10.01M. The capped worker reached 9.32M at 881 MiB peak RSS, then crossed the system-wide swap guard. Its realized mixture was **22.23/0/77.77** at that stop with zero stream restarts. At the shared 5.01M checkpoint, capped error was 3.769 pp with filtered FineWeb and 4.017 pp with original FineWeb. Both agree exactly with their respective simulator counters at the recorded horizons, with no recalibration. [Filtered-run data](../results/capped_crop_loader/filtered.json)

## Physical memory and buffer lifetime

The official tokenizer returns Python lists of token IDs and inserts the shared BOS integer. The loader keeps each entire list until it is packed. Tail tokens from a cropped document become disposable when the references to the original list are dropped. The generator can hold the most recently selected document until the next selection or shutdown. Freed objects can leave process RSS elevated because the allocator retains some arenas and Arrow and PyTorch maintain their own allocations.

Measured list allocations averaged about 9 bytes per token slot including over-allocation, plus a 56-byte header per list. Non-cached token integers are typically 28 bytes each on this CPython build. A sampled estimate that accounts for shared small integers gives roughly **21 bytes per buffered token** for both capped runs at 50M. It covers only token lists and their integer objects. Many IDs fall in CPython's small-integer cache. The resident process memory also includes text, tokenization scratch space, Parquet reads, tensor buffers and allocator overhead.

| Capped mix | Positions | Physical tokens (M) | Capped credit (M) | Estimated list + int storage (MiB) | Peak sampled RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Balanced | 10.01M | 16.19 | 1.09 | 345 | 716 |
| Balanced | 30.02M | 30.08 | 1.07 | 594 | 1,044 |
| Balanced | 50.00M | 37.77 | 1.05 | 751 | 1,223 |
| 20/0/80 | 10.01M | 25.83 | 1.05 | 509 | 920 |
| 20/0/80 | 30.02M | 43.61 | 1.06 | 860 | 1,303 |
| 20/0/80 | 50.00M | 55.55 | 1.08 | 1,081 | 1,574 |

Both workers started near 248 MiB RSS. Estimated token-list storage accounts for about 77% of the balanced worker's RSS growth above setup and 82% of the heavy worker's growth. Closing the loader, clearing the exposure tracker's reference and collecting garbage reduced RSS by 484 and 719 MiB, respectively. The largest refill had 1.33M physical tokens. Immediate encode-return RSS jumps reached 35 MiB for balanced and 27 MiB for 20/0/80. Scratch allocations freed inside the tokenizer call are invisible to these before-and-after samples. The independent process sampler captures some transient peaks but cannot attribute them to a particular allocator.

The number of outstanding documents stays bounded by 1,127 and capped credit by 1,127 × 1,025. The observed growth came from longer documents accumulating in that bounded buffer, almost entirely CodeParrot by the end of the heavy run (55.20M of 55.55M tokens). Growth continued through 50M. See [RSS over time](../results/capped_crop_loader/memory.png) and [physical and capped mass](../results/capped_crop_loader/buffer_mass.png).

**Eight-rank estimate.** The previous sample-based simulation at 474.87M positions/rank had 860M physical tokens summed over eight balanced ranks and 1,264M over eight heavy ranks. At 20–25 bytes/token, that implies about **16–20 GiB** for balanced and **24–29 GiB** for 20/0/80, for lists and Python integer objects alone. The largest heavy rank buffered 244M tokens, or about 4.5–5.7 GiB in this range. With few cached IDs, roughly 37 bytes/token would put the heavy total around 44 GiB. These are extrapolations from the sampled streams and their end points. Real shards, repetition, per-rank maxima, concurrent jobs and the trainer's own memory may materially change host requirements.

### Compact storage probe

The benchmark-only probe converted each full tokenizer output to an unsigned 32-bit Python array. The same production loader packed those arrays at their original lengths. On 20/0/80, both representations reached **2.47M positions** before the system-wide swap guard triggered. All input and target tensors had identical cumulative SHA-256 digests at all three common checkpoints. The generated accounting, full loader state and simulator comparison also matched.

At the final common checkpoint both buffered 12.58M physical tokens. List allocations and an integer-object count gave **247 MiB** for document storage (20.6 bytes/token), versus **48 MiB** for arrays (4.0 bytes/token including overhead). Peak process RSS went from **622 to 411 MiB**. After warm-up and including the tensor hashing, the single pair measured 632k versus 620k positions/s. The runs were short and both crossed the same conservative host-wide guard even with ample freeable RAM. Conversion still materializes the original Python list, so longer trials should account for refill peaks as well as the persistent savings. The array representation is only in the benchmark. [Storage probe data](../results/capped_crop_loader/storage.json)

## Verification and production monitoring

- The original implementation passed **91 CPU tests**, including the opt-in two-rank Gloo pretraining and SFT exposure tests. Pretraining Gloo exercised both fetched and capped modes, including capped counter reduction and a pending prefetched batch. A separate direct comparison against the tracked `de17ea4` fetched loader matched input tensors, target tensors, document traces and loader state across 102 fixture batches in six single- and two-rank streams.
- The default change passed **94 CPU tests**, including Gloo. All 35 historical runner configs resolved to fetched. The accepted Stage 1 manifest still matches its recorded SHA-256, and a freshly generated design records capped compensation in its recipe identity. Eight trainer CLI cases covering fresh runs, explicit overrides and resumes passed with compute initialization intercepted.
- All **174 recorded checkpoints** across **48 sequential workers** matched the length-only simulator. The total measured worker wall time, including process startup, was about **10 min 20 s**, excluding orchestration and reference simulations. Five workers stopped on the host-wide swap guard. None hit an RSS or available-memory guard or an out-of-memory error.
- Production host memory and throughput remain unmeasured. The physical buffer was still growing at 50M positions locally. Full-shard document lengths, rank-to-rank variation and trainer overhead will determine actual requirements. The compact storage probe informs memory estimates and the production buffer still holds Python lists.

## Reproduce the local checks

From the repository root, using the existing local sample:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for phase in long short filtered matched storage; do
  .venv/bin/python -m scripts.benchmark_capped_crop_loader \
    --base /tmp/cs433-crop-sample --phase "$phase" \
    --output "results/capped_crop_loader/$phase.json"
done
python3 -m scripts.plot_capped_crop_loader results/capped_crop_loader
.venv/bin/python -m unittest discover -s tests -p '*crop_compensation.py' -v
GLOO_SOCKET_IFNAME=lo CS433_TEST_GLOO=1 .venv/bin/python -m unittest discover -s tests
```

Use fresh benchmark output paths on a repeat. The filtered check creates a temporary FineWeb-only Parquet view preserving the surviving rows and their order; it does not rebuild or change the existing sample. The optional matched comparison searches local simulator weights for the original scheduler on the selected horizon. Those weights apply only to that CPU comparison.

## Configure and monitor new production runs

1. Use a fresh experiment directory and checkpoint tag. If copying an older JSON config, set `pretraining.scheduling_mode` explicitly to `capped_crop_compensated`. The direct trainer already selects that mode for a fresh run.
2. Check the resolved mode and FLOP plan with `python -m scripts.run_experiment --config /path/to/new-attempt/config.json --dry-run`. Size host RAM for the trainer and all loader buffers.
3. During normal production training, record per-rank and aggregate host memory, end-to-end throughput, physical buffer mass, crop rates and realized input shares. Compare full-horizon aggregate share error with the revised **0.2 pp** target. Start a fresh attempt if compensated pretraining is interrupted.
