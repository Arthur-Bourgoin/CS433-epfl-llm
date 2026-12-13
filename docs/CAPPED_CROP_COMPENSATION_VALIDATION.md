# Capped crop-compensation validation

**Decision: keep this mode experimental.** Capping the credit of buffered documents removes most of the original mixture error, but the method misses the agreed accuracy targets across the full mixture set. The actual training dataloader remains as it was before this study. No model was trained and no new datasets were downloaded.

## What changed

The first experiment measured **49.10M** buffered tokens at 50M generated input positions for 20/0/80, and **181.06M** buffered at the production horizon on one of the eight rank streams. Those archived measurements were reproduced. A buffered document counted toward a source's quota at full length, even if it was too long to fit any context row.

The new simulator mode, `capped_crop_compensated`, gives each buffered document credit for at most **1,025 positions** (context T=1,024 plus one). It still uses the **true length** for best-fit selection, ordering, cropping and discarded-token totals. The fetched and original crop-compensated modes still make the same selections. We replayed their archived cases to check every counter at the matching horizons. Measuring capped buffer mass for the old modes required replaying their physical buffers.

## Accounting and bounds

Define the per-source capped buffer credit Aᵢ = Σd min(|d|, H), where H = T+1. The counter Eᵢ increments by min(L,H) when a document of length L arrives and decrements by min(L,H)−k when k positions are retained. At a fetch, Aᵢ and Eᵢ increase by the same amount. At removal, Aᵢ decreases by min(L,H), Rᵢ increases by k, and Eᵢ decreases by their difference. Hence Eᵢ = Rᵢ + Aᵢ at every step. A fully retained document makes no change to the effective counter at removal. The simulator verifies the account at packing and at reported boundaries, and separately checks that fetched mass equals retained plus discarded plus outstanding physical mass.

For totals R, E and A, subtract the requested mass pᵢR:

```text
Rᵢ − pᵢR = (Eᵢ − pᵢE) − (Aᵢ − pᵢA)
|Rᵢ/R − pᵢ| ≤ (|Eᵢ − pᵢE| + A)/R
```

A refill starts only when the buffer has at most **999 documents** and adds at most **128**. During and after the refill it therefore holds at most 1,127 documents. Removing a document decreases its capped mass. Thus **A ≤ 1,127 × 1,025 = 1,155,175 tokens** throughout. The corresponding conservative maximum contribution to packed-share error is **11.55 pp at 10M packed positions**, **2.31 pp at 50M**, and **0.243 pp at the production per-rank horizon**. A source-specific bound replaces A by max(pᵢ, 1−pᵢ)A. These bounds address the buffer term alone.

For the scheduling term let Dᵢ = Eᵢ − pᵢE. Just before a source is selected its deficit is positive because the deficits sum to 1, so Dᵢ < pᵢ. A selected refill adds at most M = 128H credits, giving Dᵢ < pᵢ+(1−pᵢ)M just after the refill. Until its next refill, other sources' refills can only lower Dᵢ. Other sources' crop debits of size d can instead raise it by pᵢd. This bounds positive overshoot using the sum of other-source debits since the last refill from i. That sum has no established horizon-independent bound here. The monotone fetched-counter proof therefore gives no convergence guarantee for capped compensation.

All percentages in the results tables use **generated input positions**, which omit the final packed position of every row. Targets omit the first. At completed rows the packed share is a convex combination of the input share and the distribution of final positions. The packed-to-input share change is bounded by 1/(T+1), or about **0.098 pp**. The JSON records the actual boundary term and the two signed packed-error terms. The buffer contribution in the JSON is already negated so the two terms sum to the packed error.

## Method

We reused the prior FineWeb sample-10BT, FineMath-4+, and CodeParrot-clean Parquets and the verified BOS-inclusive length cache. The simulator checked the tokenizer and prepared-file fingerprints and required an existing cache. See the earlier [sampling record](../results/crop_compensation/sampling.json) for shard revisions and sample construction. All modes used the same 1,000-document buffer, 128-document refill limit, T=1,024, source order and requested mixtures.

One set of simulations used the single-rank stream for all six original mixtures and the four filtered cases. Another set replayed **all eight rank strides for all six original mixtures**. Each generated **474,873,856 input positions per rank**, or **3,798,990,848** across the eight simulated ranks. Aggregate shares come from summing per-source input counts across ranks, then dividing by total inputs. They are different from the worst individual rank's error. Checkpoints requested at 100k, 1M, 5M, 10M, 50M and 100M were rounded up to completed rows (100,352; 1,000,448; 5,000,192; 10,000,384; 50,000,896; and 100,000,768).

## Convergence and filter robustness

Single-rank maximum errors, in percentage points. The three-mode comparison at every horizon is in [single_rank.json](../results/capped_crop_compensation/single_rank.json).

| Requested FineWeb / FineMath / CodeParrot | Fetched at 50M | Crop-comp. at 50M | Capped at 10M | Capped at 50M | Capped at 100M | Capped at 474.9M |
|---|---:|---:|---:|---:|---:|---:|
| Balanced thirds | 20.532 | 20.291 | 4.592 | 1.027 | 0.577 | 0.130 |
| 40 / 0 / 60 | 32.047 | 25.870 | 3.435 | 0.814 | 0.365 | 0.085 |
| 20 / 0 / 80 | 28.506 | 18.153 | 2.065 | 0.408 | 0.235 | 0.046 |
| 0 / 60 / 40 | 20.212 | 21.096 | 3.843 | 1.007 | 0.497 | 0.120 |
| 60 / 20 / 20 | 16.267 | 13.816 | 4.545 | 1.320 | 0.563 | 0.146 |
| 49.5 / 0.5 / 50 | 30.047 | 26.655 | 4.391 | 0.916 | 0.519 | 0.111 |

Every original mixture missed **<1 pp at 10M**, and only 20/0/80 met **<0.5 pp at 50M**. Errors declined strongly later in every mixture. They did not decline monotonically from startup. For example, the capped balanced case rose from 10.84 pp at 100k to 17.38 pp at 1M, then fell to 7.59 at 5M. The rare-source case is included; diagnostics retain its per-source error rather than implying the largest component error belongs to the 0.5% source.

The FineWeb filter removed 3,077 documents (**16.19%**) and **53.44%** of its token mass, preserving survivor order. No parameters changed. Errors remained much smaller than with the original modes, with similar late behavior and higher early errors in some mixtures.

| FineWeb ≤1,024 tokens | Fetched at 50M | Crop-comp. at 50M | Capped at 10M | Capped at 50M | Capped at 474.9M |
|---|---:|---:|---:|---:|---:|
| Balanced thirds | 26.908 | 21.089 | 4.908 | 1.103 | 0.137 |
| 40 / 0 / 60 | 38.695 | 28.222 | 3.846 | 0.819 | 0.087 |
| 20 / 0 / 80 | 36.788 | 19.388 | 2.072 | 0.427 | 0.046 |
| 60 / 20 / 20 | 22.712 | 18.523 | 6.024 | 1.359 | 0.160 |

The filtered cases show the same pass/fail pattern on these three horizons as their unfiltered counterparts. No alternate document ordering was tried.

![Single-rank convergence](../results/capped_crop_compensation/convergence_single.png)

## What still drives the error

In the single-rank balanced case at the production horizon, the CodeParrot **scheduling contribution was about 0.0000 pp** and the **buffer contribution was −0.1295 pp**. In the single-rank 60/20/20 case those same terms were **+0.0178 pp** and **−0.1635 pp**. Input boundary corrections were negligible in those two measured runs. Long documents still accumulate in the physical buffer: in 20/0/80 at the single-rank horizon, it held **160.23M physical tokens**, credited as just **1.065M tokens**. The cap limits the size of the credit, while the buffer remains heavily skewed toward long documents. At 10M, even a roughly million-position credit can be large relative to what has been packed.

The extra CodeParrot and math exposure has a cost in I/O and repetition. On the unfiltered, single-rank balanced case at 50M, the overall cropping rate rose from **46.35%** with fetched scheduling and **47.32%** with uncapped compensation to **58.60%** with capped compensation. The stream restart counts in FineWeb / FineMath / CodeParrot order changed from **3/1/0** and **2/1/0** to **1/1/1**. In 20/0/80 at 50M, cropping rose from **64.53%** and **68.30%** to **73.36%**. The capped FineWeb / CodeParrot restart counts at the single-rank production horizon were **11/22** for the original sample and **17/22** after the FineWeb filter. These small prepared samples repeat much more often than production corpora can be assumed to repeat. Rates use discarded/(retained+discarded) and exclude outstanding buffered tokens. All source counts and simulation timings are in the JSON.

## Reproduction and correctness checks

From the repository root, use the previous study's prepared sample directory and existing `lengths.npz`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.validate_capped_crop_compensation \
  --base /tmp/cs433-crop-sample --worlds 1 \
  --output results/capped_crop_compensation/single_rank.json
.venv/bin/python -m scripts.validate_capped_crop_compensation \
  --base /tmp/cs433-crop-sample --worlds 8 \
  --output results/capped_crop_compensation/distributed.json
python3 -m scripts.plot_capped_crop_compensation results/capped_crop_compensation
.venv/bin/python -m unittest discover -s tests -p '*crop_compensation.py' -v
.venv/bin/python -m unittest discover -s tests
```

The nine focused tests passed, including exact comparison of capped refills, true-length packing decisions, source attribution and shifted token counts against an independent scan. The fixtures exercise ties, zero weights, single-source mixtures, multiple documents in a row, and a document far longer than the context. The old simulator and tensor-loader parity tests also passed. The full suite passed 87 tests, with the two pre-existing opt-in Gloo tests skipped. This study added no model or GPU work.

The single-rank run replayed exactly **100** archived checkpoints, including the 10M and 50M counters of both prior modes. It took **54 seconds** with two Python workers. These timings are for the length simulator and do not establish tensor-loader throughput, peak training memory or model quality.

## Eight-rank results and decision

All numbers below are maximum absolute source-share errors in percentage points. The rightmost column is the worst of the eight independent rank simulations for the capped mode.

| Requested FineWeb / FineMath / CodeParrot | Capped aggregate 10M | Capped aggregate 50M | Fetched aggregate 474.9M | Crop-comp. aggregate 474.9M | Capped aggregate 474.9M | Capped worst rank 474.9M |
|---|---:|---:|---:|---:|---:|---:|
| Balanced thirds | 4.492 | 1.069 | 19.426 | 10.661 | 0.132 | 0.150 |
| 40 / 0 / 60 | 3.749 | 0.781 | 30.864 | 10.450 | 0.085 | 0.090 |
| 20 / 0 / 80 | 2.000 | 0.416 | 27.653 | 6.349 | 0.046 | 0.050 |
| 0 / 60 / 40 | 3.775 | 0.929 | 19.039 | 10.577 | 0.110 | 0.127 |
| 60 / 20 / 20 | 4.660 | 1.181 | 15.771 | 8.679 | 0.149 | 0.168 |
| 49.5 / 0.5 / 50 | 4.499 | 0.957 | 28.471 | 11.574 | 0.109 | 0.116 |

At 10M, **0/6** aggregates met the target. At 50M, **1/6** passed. At the production horizon, **2/6** aggregates and **20/48** individual ranks passed. The two passing aggregates, 40/0/60 and 20/0/80, also passed on every rank. The other four passed on at most two ranks each. The rare FineMath source in 49.5/0.5/50 reached **0.5082%** in aggregate. Its mixture failed because the CodeParrot share was **49.8910%**.

The worst aggregate error at the production horizon was **0.1485 pp**, for 60/20/20. Its CodeParrot share received **+0.0054 pp** from the effective scheduling imbalance and **−0.1540 pp** from outstanding buffer bias. The capped buffer stayed within the bound on all measured ranks; the highest recorded capped mass after a refill was **1,148,032 positions**. For balanced thirds, overall cropping reached **65.34%** at the production horizon, up from **54.28%** with the original fetched scheduler and **60.39%** with uncapped compensation. For 20/0/80 it reached **77.42%**, up from **70.39%** and **76.12%**.

The eight-rank matrix took **212 seconds** of wall time with two simulator workers. It checked eight more archived rank checkpoints from the earlier study. The [distributed results](../results/capped_crop_compensation/distributed.json) contain per-rank records, count-weighted aggregates, and signed error terms at every horizon. The [eight-rank plot](../results/capped_crop_compensation/convergence_distributed.png) shows aggregate error and the capped mode's worst rank.

![Error components and capped versus uncapped buffer mass](../results/capped_crop_compensation/credit_diagnostics.png)

Capping solves most of the oversized-credit problem and makes this a meaningful improvement in the simulator. The accuracy failures at 10M and 50M are substantial, and the production threshold still fails on four of six mixtures. **Further investigation is warranted, but keep the mode out of the actual loader for now.** We stopped at simulation and did not run a new tensor-loader benchmark.
