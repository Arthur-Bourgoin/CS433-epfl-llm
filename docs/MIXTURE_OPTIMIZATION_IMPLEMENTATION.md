# Joint mixture optimization implementation

## Task A — Initial design

The generated design has **21 distinct pretraining mixtures, 24 independent parents, 260 distinct SFT mixtures and 768 SFT executions**. The proposed mandatory tranche is **648 children** across all 24 parents, leaving 120 optional children. This is a CPU design and review artifact. Its inputs follow the [agreed plan](MIXTURE_OPTIMIZATION_PLAN.md).

### Generate and inspect

From the repository root, an environment with PyTorch, NumPy and the existing Matplotlib development dependency can generate a fresh design:

```bash
python -m scripts.generate_mixture_design
```

New designs default to the separate `results/mixture_optimization/stage1_capped` directory and record capped compensation in their recipe identity. An explicit scheduler in the reference config overrides this default for design-only runs. The accepted Stage 1 archive below retains its fetched scheduler and original hash. Deployment of the [filtered Stage 1 relaunch](FILTERED_MIXTURE_CAMPAIGN.md) takes a separate reviewed manifest checksum and binds the approved prepared builds.

The project's Python 3.10 virtual environment had the planner and NumPy 2.2.6. System Python 3.12 had Matplotlib. Generate a fresh design without plots or redraw the accepted archive's existing figures with:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.generate_mixture_design --no-plots
MPLCONFIGDIR=$(mktemp -d /tmp/cs433-stage1-mpl.XXXXXX) python3 -m scripts.generate_mixture_design --plots-only
```

Use `--config` and `--output` to generate a revision in a separate directory. Keep the saved manifest for every launched design.

- The [manifest](../results/mixture_optimization/stage1/manifest.json) stores configuration, numerical identities, assignments, repetitions, recipe and source provenance. The [generated report](../results/mixture_optimization/stage1/report.md) lists all 20 common SFT mixtures and the complete distribution tables.
- The [design diagnostics](../results/mixture_optimization/stage1/analysis.json) contain complete raw and scaled singular spectra, ranks, tolerances, condition numbers, feature scales, fixed-level counts, distances and exposure quantiles.
- The inspection tables are [parents.csv](../results/mixture_optimization/stage1/parents.csv), [children.csv](../results/mixture_optimization/stage1/children.csv) and [sft_mixtures.csv](../results/mixture_optimization/stage1/sft_mixtures.csv).
- The plot set includes the [pretraining ternary](../results/mixture_optimization/stage1/plots/pretraining_ternary.png), [SFT proportion histograms](../results/mixture_optimization/stage1/plots/sft_proportions.png), [small GSM8K and MBPP allocations](../results/mixture_optimization/stage1/plots/small_source_proportions.png) and [nominal-pass distributions](../results/mixture_optimization/stage1/plots/nominal_passes.png).

### Recipe and identity

The runner's planning function resolves the d12 recipe from the historical [V01 reference](../experiments/mixture_variance/V01/config.json). It records width 768, context 1,024, 512 sequences/update, 16 sequences/rank/microbatch, eight ranks, four accumulation microbatches/update, 7,246 pretraining updates, 148 SFT updates, trainer seed 42, optimizer warm start and the reference learning-rate settings. The manifest includes the official solver settings from the evaluator, with suite `data/val`, greedy generation with a 512-token cap, one evaluator GPU and batch size 256. The design copies the reference domain probe settings. Production fingerprint and timing checks belong to campaign integration.

Pretraining vectors are ordered `fineweb, finemath, codeparrot`. For lattice point `(i,j,k)/m`, divide the integer triple by its greatest common divisor and encode the primitive triple as `p-i-j-k`. The reduced denominator is the sum of those primitive integers. Thus `(3,1,1)/5` and `(6,2,2)/10` both have ID `p-3-1-1`. Repetition points must lie exactly on the configured lattice, verified with rational arithmetic. Decimal values and strings such as `"1/3"` are accepted for these points. The default adds one repetition at each of the three rotations of `(0.6,0.2,0.2)`. The resolution-10 design has **66 unique lattice points**, exactly **45 new** relative to resolution 5, and preserved all 24 resolution-5 parent execution IDs and their common child IDs in a CPU refinement check. The tests also check 231 points at resolution 20.

SFT vectors are ordered `gsm8k, tinygsm, metamathqa, mbpp, magicoder_filtered, smoltalk_filtered`. These match the [six-source config](../configs/data/sft_full.json), the [filtered alias config](../configs/data/sft_filtered.json) and the saved cache identities. The MetaMathQA registry key is `metamathqa`; the filtered aliases point to `magicoder` and `smoltalk`. All SFT fields `q` are requested **content-token proportions** for native `mixture_proportions` mode with `repeat_to_iterations`. The legacy SFT mixture is excluded from the fixed recipe.

A parent execution ID combines the campaign ID, primitive triple and repetition index. A SFT mixture key formats each float64 share to 12 significant digits, using a distinct exact-zero key; its ID hashes that tuple. This gives deterministic first-occurrence deduplication for numerical lookalikes while preserving the original values and any small positive share in the retained mixture. Deduplication uses quantization bins, so values on opposite sides of a bin boundary may have different IDs. Simplex validation uses the trainer's absolute sum tolerance of `1e-8` and rejects negative, nonfinite or invalid shares. It leaves valid input values as supplied.

A child ID combines parent execution ID, SFT mixture ID and repetition index. Each repeat links to the original child and preserves its parent, vector and seed. The manifest records `kind`, `tranche` and `extra_slot` for later scheduling. Task B can translate the ordered vectors into named runner dictionaries and use parent IDs to resolve exact checkpoints. The design ID hashes the versioned config, recipe and assignment. Local cache presence is recorded separately. Regenerating a finer grid with a larger global shuffle produces a new set of extra assignments. A later incremental campaign should reconcile against the saved manifest and carry completed assignments forward using stable IDs.

### Sampling and allocation decisions

The default design seed is **4332026**. NumPy spawns separate deterministic streams for sampling and assignment. The pool had **65,731 distinct candidates** after deduplication:

- 20,000 draws each at alpha 0.3, 1 and 3. These target corners and near-edges, the simplex volume and the interior, respectively.
- Five hand-set anchors, 1,406 proper-face candidates and 2,160 dedicated fixed-level candidates for each of GSM8K and MBPP. Proper-face candidates include the centroid of every nonempty proper support and 24 uniform draws for each support with at least two active sources. The fixed levels are 0, 0.1%, 0.5%, 1%, 2%, 5%, 10%, 25% and 50%, with 80 draws per alpha and level on the residual simplex.

| Common anchor | GSM8K | TinyGSM | MetaMathQA | MBPP | Magicoder filtered | SmolTalk filtered |
|---|---:|---:|---:|---:|---:|---:|
| Balanced | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 |
| Math-oriented | 0.025 | 0.350 | 0.400 | 0.005 | 0.070 | 0.150 |
| Code-oriented | 0.015 | 0.080 | 0.080 | 0.020 | 0.650 | 0.155 |
| No GSM8K or MBPP | 0 | 0.300 | 0.200 | 0 | 0.300 | 0.200 |
| Low GSM8K and MBPP | 0.005 | 0.245 | 0.200 | 0.001 | 0.249 | 0.300 |

The anchors span balanced, math-heavy, code-heavy, zero-small-source and low-small-source settings. Repeating the balanced and low-small-source anchors gives two same-parent measurements in distinct exposure regimes. The balanced anchor still implies roughly 181 nominal MBPP passes; its shares describe a geometric baseline and carry no empirical optimum claim.

The common block adds one new mixture at each of 0.1%, 0.5%, 1% and 2% for **each** small source, four interior choices with every component at least 5%, and three face choices with at least one zero and no component above 85%. Common near-zero strata cap the largest component at 70%. This prevents that specific common probe from becoming a near-pure treatment for another source, which would then repeat on 24 parents. The extra block reserves six vertices, four additional slots per low level per small source, and 32 interior slots with every component at least 3.5%. The other 170 extras are unrestricted. A stratum quota counts fresh selections in that stratum, and a mixture may also fall in another stratum when summarized. All six SFT vertices are present and all three pure pretraining sources remain in the design. These choices constrain where sampling effort goes and leave the full design free of a hard repetition cap.

Greedy maximin uses squared Euclidean distance on all six coordinates and updates one nearest-distance vector per pick. It walks the configured strata in order and then fills remaining slots from the full pool. Ties use the first candidate in stable enumeration order. The extra selection starts with the common block already included in the distance calculation. After selecting extras, a reproducible global shuffle assigns one extra per parent per slot. This avoids assigning regions based on the parent mixture. It is not a formal balancing guarantee for every p–q interaction.

### Mandatory tranche and structural diagnostics

| Tranche | Parents | Common SFT | Extra SFT | Repeated SFT | Total SFT | Unique q |
|---|---:|---:|---:|---:|---:|---:|
| Common-only | 24 | 480 | 0 | 0 | 480 | 20 |
| Mandatory | 24 | 480 | 120 | 48 | 648 | 140 |
| Optional additions | 0 | 0 | 120 | 0 | 120 | 120 additional |
| Full | 24 | 480 | 240 | 48 | 768 | 260 |

Feature order is intercept, two pretraining and five SFT linear coordinates, three p-only squares/products, 15 q-only squares/products, then ten p-by-q products, in component index order within each block. This drops CodeParrot and SmolTalk as the dependent components. The linear, separable and joint column counts are 8, 26 and 36. For scaled diagnostics the intercept remains one while other nonconstant columns are centered and divided by their population SD within the diagnosed matrix. A constant non-intercept column centers to zero. Numerical rank uses `max(n,d) × eps(float64) × σmax`. The condition number is `σmax/σmin` when every column is numerically identified.

| Tranche | Linear / separable / joint ranks | Joint raw κ | Joint scaled κ | Joint scaled σmax / σmin |
|---|---|---:|---:|---:|
| Common-only, 480 rows | 8 / 25 / 35 | Undefined | Undefined | 49.929 / 5.07e-15 |
| Mandatory, 648 rows | 8 / 26 / 36 | 292.21 | 51.67 | 56.340 / 1.090 |
| Full, 768 rows | 8 / 26 / 36 | 264.62 | 46.50 | 60.811 / 1.308 |

Adding one extra per parent already reaches joint rank 36, but the scaled condition number is **93.29**. It falls to **67.61** with four and **51.67** with five, versus **49.83** with six. Five gives a material improvement over the first full-rank design and leaves half the extras optional. Omitting any one parent from the mandatory tranche leaves joint rank 36, with worst scaled condition **65.00**. That is a structural sensitivity check for this exact design. Shared-parent covariance and treatment-dependent variability still affect statistical efficiency.

### Exposure findings and review limits

The analysis uses six verified local T=1024 caches and their historical mass summaries. These are rendered content tokens retained under the existing context cap. The SFT horizon consumes **77,594,624 token positions**. The calibration target uses 1.10 times the `T+1` capacity and rounds up, yielding **85,437,440 tokens**. For each q the outputs preserve both nominal equivalent passes `q_i × 77,594,624 / M_i` and candidate-pool weight `q_i × 85,437,440 / M_i`. Actual executed content exposure will depend on the trained loader and packing. In particular, a very small positive share can still include a conversation through the trainer's fractional-prefix minimum.

| Source | Cached content tokens | Zero q, full design | 0 < q ≤ 2% | q ≥ 50% | Nominal passes P50 / P95 / max |
|---|---:|---:|---:|---:|---:|
| GSM8K | 1,260,993 | 21 | 85 | 20 | 6.21 / 34.46 / 61.53 |
| MBPP | 71,360 | 20 | 84 | 22 | 109.31 / 672.88 / 1,087.37 |

A 1% MBPP request alone is **10.87 nominal passes** and a **11.97** candidate weight. The pure MBPP vertex requests about **1,197** candidate passes. The full design covers the near-zero regime and still includes substantial reuse. The mandatory tranche itself includes the pure MBPP and GSM8K vertices. Treat the memory and realized exposures of these extremes as production checks. The nearest-neighbor distance among all distinct SFT mixtures has minimum **0.1251**, median **0.2051** and maximum **0.2519**, measured in the full simplex. The unique pretraining lattice spacing to the nearest point is **0.28284**.

The local data directory contains the SFT builds and no prepared pretraining manifests for FineWeb, FineMath or CodeParrot. Pretraining capacities are explicitly missing and positive-demand rows carry `capacity_unknown`. A pure pretraining run requests the whole **3,798,990,848-position** horizon from its one source. The tool accepts externally measured prepared token masses through `pretraining_token_masses` and then flags nominal demand beyond capacity. Cropping and rank partitioning can cause additional reuse. Production availability, the relevant build fingerprints, tokenizer hashes and pilot behavior are pending. Validation of the workstation SFT caches locates and checks the local matching data. It does not certify the cluster copies.

### Compute and timing

The official estimator returns **773,851,824 FLOPs/token**, **2.939856 × 10¹⁸ FLOPs per parent** and **6.004674 × 10¹⁶ per child**. One parent-plus-child lineage is **2.999903 × 10¹⁸ FLOPs**. Exploration cost counts each parent once and each independent child, including repeats.

| Design | Exploration FLOPs | Child waves | 3.5-min child | 10.4-min child | Occupied slots at 10.4 min |
|---|---:|---:|---:|---:|---:|
| Common + repeats | 1.02261 × 10²⁰ | 53 | 9.09 h | 15.19 h | 139.52 h |
| Mandatory | 1.09467 × 10²⁰ | 65 | 9.79 h | 17.27 h | 160.32 h |
| Full | 1.16672 × 10²⁰ | 77 | 10.49 h | 19.35 h | 181.12 h |

The slightly higher full cost than the plan's rounded **1.1664 × 10²⁰** uses official stage costs. Both wall-time scenarios assume ten concurrent equal-resource jobs and three sequential 120-minute parent waves. The optimistic 3.5-minute estimate comes from historical full-pipeline boundaries. The **10.4-minute** estimate is the observed ~9.36-minute independent SFT subprocess plus ~1.04-minute benchmark subprocess in the [variance decomposition audit](VARIANCE_DECOMPOSITION_AUDIT.md). The historical 50.8-minute figure describes the old full pipeline. The parent duration of 120 minutes is a planning assumption. Queue delays, runner domain-loss probes, failures, storage and startup overhead remain unmodeled. Occupied job-slot hours measure a scheduling quantity that depends on GPU allocation.

### Files and verification

- Added `mixture_optimization/{__init__,sampling,features,design,reporting}.py`, the [thin CLI](../scripts/generate_mixture_design.py), [default config](../configs/mixtures/stage1.json) and [CPU tests](../tests/test_mixture_design.py).
- Added this implementation report and ten default artifacts in [results/mixture_optimization/stage1/](../results/mixture_optimization/stage1/). Updated the repository ignore rules to expose that output directory.
- Ran `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p test_mixture_design.py -v` and the full `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v`. The full suite passed 39 tests, including the ten new tests, with two existing opt-in Gloo tests skipped. Rechecked counts, fingerprints and the m=10 refinement in the generated default design and inspected the four rendered plots. A second generation reproduced the manifest, diagnostics, Markdown report and three CSVs byte-for-byte.

## Task B — Campaign orchestration

The [cluster runbook](MIXTURE_CAMPAIGN_CLUSTER_RUNBOOK.md) is the operator entry point. The [Rayane handoff prompt](RAYANE_MIXTURE_CAMPAIGN_PROMPT.md) covers production checks and the two pilots. Task B uses the accepted Task A manifest bytes, with SHA-256 `74208ef213c021e834da1227dde178af6753d84b0429e5b3c8d1d5920ff1d305`.

### Manifest, configs and physical attempts

`python -m scripts.mixture_campaign prepare` validates the design before writing templates. The checks cover ordering, canonical identities, simplex membership, uniqueness, parent and repeat linkage, tranche allocation and equality with the current runner's resolved official reference. The accepted version is copied byte-for-byte into `experiments/campaign_joint_mixture/manifest.json`. The output contains **24 parent templates and 768 child templates**. The first tranche is 24 parents plus 648 children (480 common, 120 extra and 48 repeats); 120 additional children remain optional.

Parent configs use `pretrain`. They map the three logical coordinates to frozen prepared aliases in the prescribed order, with zeros allowed. The runner omits zero-weight aliases when invoking the pretrainer. Child configs use `sft.mixture_proportions` with all six ordered keys, margin 1.10, fixed horizon and optimizer warm start. The runner performs calibration and checkpoint/ledger validation. Both phases retain the eight-rank historical recipe. The official evaluator and domain probes go through the runner.

The templates show attempt-1 names. The controller creates each actual config once in a new `experiments/<campaign>/<attempt>/` directory and binds the validated parent attempt ID/tag/step at admission. The logical parent repetition IDs from Task A remain independent. Parents and children use separate physical tags, even when their vectors and seeds match. The existing runner remains responsible for creating completion metadata, verifying actual optimizer topology and enforcing the lineage cap.

### Scheduling, recovery and retention

Each experiment gets one ordinary Slurm allocation with eight training ranks. A file lock serializes changes to one shared campaign ledger, with a matching registration under `NANOCHAT_BASE_DIR/mixture_campaigns` that rejects another checkout path for the same campaign. `python -m scripts.mixture_campaign set-concurrency 20` updates the persisted limit under that lock. The running controller reloads the limit on each admission pass. The count covers pending, running, completing and unconfirmed submissions. Lowering the limit leaves existing jobs in place and pauses admission until the count drops below the new limit. Slurm availability, pilot approvals and free space still govern admission. Smoke and production have separate limits and ledgers. Changing this limit preserves the accepted manifest, recipe and attempt identities.

Deterministic hash priorities based on the design seed and logical ID govern within-class ordering. Unsubmitted parents receive priority and ready children get one lane while parents remain to be admitted. Once all requested parents have been admitted, any ready children can fill the remaining slots. A child always passes the parent's checkpoint, metadata and ledger checks first. If the parent's Slurm allocation is still active, the child also gets `afterok` and invalid-dependency cancellation; once Slurm has recorded completion, the controller admits it directly. The controller keeps submission commands, timestamps, job IDs and job-state evidence. A child never waits for the entire parent tranche.

A reservation and deterministic job name are saved before calling `sbatch`. An interrupted or uncertain submission continues to occupy its slot. Subsequent invocations reconcile it by name via the queue and accounting records. If accounting has no match for an unconfirmed submission, the operator can explicitly attest absence after checking the cluster. Each training retry gets a fresh attempt ID and output tag. No automatic Slurm requeue or training retry is requested. Failed parents block dependents; retries can release them when a new valid parent completes. Successful parents, siblings and original failure artifacts stay available. An SFT training result with a failed evaluation can be recovered in `eval` mode using the same final weights. The normalized record keeps its training attempt ID separately from its scoring attempt ID.

The campaign keeps every pretrained parent and all of its optimizer shards. Both stages save at their final step. Production keeps the top `sft_top_k` compatible SFT payloads by official overall validation score, with a default of 20 and logical experiment ID as the tie-breaker. Set `sft_top_k` to `null` in the settings used at preparation to keep all payloads. Reduced-horizon smoke runs keep all payloads on their own ledger. Production-horizon pilots participate in the production ranking.

After Slurm records completion, the controller validates the scoring observation, benchmark and domain-loss artifacts, exposure, calibration and checkpoint ownership before deleting a lower-ranked payload. The campaign lock serializes ranking and removal. Active and queued checkpoint consumers are protected, including runner-managed evaluation of an existing SFT tag. Failed evaluations keep their weights for an explicit scoring retry. The runner's checkpoint metadata archive, the recorded cleanup status in the training `results.json` and the saved observation preserve scores, FLOPs and completion evidence independently of the payload. Cleanup records its intent before renaming the directory and can finish an interrupted deletion. `collect` preserves archived observations and `checkpoint_payload_retained` identifies payload availability under the retention policy. The campaign directory keeps the score files, logs, per-question outputs, calibration and exposure records.

With the initial 24 parents, top 20 and ten outstanding jobs, preflight budgets **204 GiB free after data preparation**. This includes 99 GiB for retained parents and SFT payloads, 22.5 GiB for concurrent checkpoints, 22.5 GiB for ten failed attempts, and 60 GiB for remaining dataset, compilation-cache, result and log growth on that storage. The 2.25 GiB per bundle estimate includes space above the historical 2.115 GB parent bundle with optimizer shards. At the same concurrency, keeping all 768 SFT payloads raises the estimate to 1,887 GiB. Live admission checks actual free space against the working reserve plus in-flight and next-checkpoint allowances. Quotas, separate filesystems and peak use need pilot verification.

### Inputs and production checks

Task A used the historical build descriptions as provenance. Task B proposes separate training aliases for 8 FineWeb, 34 FineMath and 10 CodeParrot shards. This is a build-capacity proposal. It preserves the original 4/5/4 builds, the official tokenizer, the design coordinates and the frozen trainer recipe. The aliases used for domain probes are fixed with the training builds. The CPU capacity command streams prepared train/validation Parquets, verifies their content hashes, measures prepared documents and BOS-inclusive train tokens, and reports total and per-rank capacity. The current approved catalog counts are queried on the cluster. A build below 4.75B tokens requires review and explicit per-alias acceptance before the freeze. CodeParrot's maximum prepared capacity remains unknown; measure the entire approved partial export before reporting unavoidable reuse.

Preflight checks the exact official tokenizer and token bytes, SFT manifests and filter specs, ordered train hashes and cache identity, validation hashes, prepared Parquet capacity provenance, official benchmark and solver configuration, code revision and file hashes, package versions, storage, and a visible Slurm partition with the requested typed GPUs and CPU count. Workers recheck frozen identities and eight visible GPUs. File size and mtime checks protect the already measured large inputs during admission and execution. Every rank still uses the trainer's normal cache checks. Live job quotas, actual cross-node behavior, peak memory, storage and timing need pilot verification.

### Compatible observations and extensions

Run `status --refresh` on the cluster and then `collect`. It reuses the ordinary collector and writes `observations.json` in the campaign directory. Schema version 1 records the explicit source order and uses `scores_pp` (0–100), converting the official evaluator's native 0–1 fractions once. Task C can consume only the `observations` array. The top-level `attempts`, `exclusions`, `reduced_pilot_observations` and `exploration_compute` retain failures, missing records and other evidence separately.

Each observation includes campaign, base design, batch, round, logical and actual attempt IDs, exact parent and checkpoint provenance, p/q and IDs, anchor, repeat, tranche, seeds, data and recipe identities, calibration and executed exposure, domain losses, hardware and per-stage times, budget/payload/retention evidence, and raw artifact paths. Missing exposures remain null with explicit flags for missing versus measured zero. Eligibility uses the actual stage and inherited ledger, completed matching runner and Slurm evidence, dataset/tokenizer/build hashes, solver settings and 638 per-question outputs. Recovered scoring picks at most one observation per logical SFT execution. Exploration accounting reuses the runner collector's unique-ledger-UID logic, including failed attempts with usable metadata.

`append --batch reviewed_extension.json` accepts a schema-1 object with `campaign_id`, `base_design_id`, `recipe_id`, `data_id`, `batch_id`, `round` (positive integer), and `parents`, `sft_mixtures`, `children` arrays using the existing manifest row shapes. Copy `recipe_id` and `freeze.data_id` from the state file. Use the existing parent ID for explicit reuse. Use a new parent row with its primitive lattice identity for a new point, or with a fresh repetition index and exact `repeat_of` link for independent retraining. Existing equal parent or mixture rows can be referenced without rewriting them. Child IDs in the extension must be new. A checksum-bound append preserves all prior assignments, statuses and results; it submits zero jobs. This structure supports the 45 new points on the resolution-10 grid without regenerating the accepted initial design.

### Pilots, timings and validation

The smoke campaign has a separate identity and four-update horizons, with two children covering exact zeros and low MBPP. Production pilot selection keeps the accepted assignments and uses one actual parent with three children, including pure MBPP. Comparable production pilot observations carry forward. The approval command checks their presence before new production requests are admitted. Real pilot stage means and intact-run wall times generate updated planning projections in `observations.json`. Until then use the Task A scenarios. The historical 50.8 minutes describes an entire old pipeline. Separate independent SFT and benchmark subprocesses averaged 9.36 and 1.04 minutes. The 120-minute parent assumption and optimistic 3.5-minute child scenario remain planning inputs.

Local checks used the actual accepted manifest and runner templates, mocked Slurm replies, synthetic completion and scoring artifacts, and the six existing local SFT caches. All 24 parent and 768 child configs passed the original runner's CPU planning path, using synthetic completion records and eight optimizer shard fixtures for the 24 child dependencies. Local production preflight reported the three missing pretraining aliases and stopped before querying Slurm. I ran `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p test_mixture_campaign.py -v` and the full `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v`. The latter passed 52 tests, including 13 Task B tests, and skipped two opt-in Gloo tests. Actual cluster allocation and GPU execution remain open. See the runbook for measured pilot acceptance criteria.

The retention and concurrency update adds six CPU tests covering simultaneous completion, archived observations and accounting, replacement of an earlier leader, interrupted cleanup, active and queued checkpoint reuse, incomplete artifacts, evaluation recovery, keep-all and a limit change during the controller loop. The focused campaign suite passes 19 tests. The full suite passes 58, with two opt-in Gloo tests skipped. The read-only production pilot plan reports 204 GiB at the default cap, and the accepted manifest still matches its SHA-256 above. Validate real shared-filesystem locking, Slurm polling, bundle sizes and quotas during the cluster pilots.

## Task C — Statistical analysis and Bayesian regression

### Progress

The CPU implementation accepts the reviewed filtered Stage 1 campaign and its registered extensions. Production fitting awaits the filtered campaign export. Task D can consume the versioned artifact after the fit and validation have been reviewed.

### Inputs and analysis

The CPU entry point is [fit_mixture_model.py](../scripts/fit_mixture_model.py). It reads the production `observations.json` emitted by Task B, including partial snapshots. It checks the accepted manifest bytes, score units, source order, recipe, execution and checkpoint lineage, exact Stage 1 assignments, and benchmark fields. It groups by physical parent attempt. Scores from recovered evaluation attempts remain associated with their original trained weights. Repeated evaluations of the same training weights are excluded. Pruned SFT weights remain usable as observations. Invalid records and Task B exclusions appear in `diagnostics.json`.

A filtered Task B export requires `--campaign-state` with its approved manifest snapshot and any registered extension snapshots. The loader verifies the accepted manifest SHA-256, campaign and recipe, alias mapping, and frozen data, tokenizer and benchmark fingerprints. You can also pass the reviewed manifest with `--manifest` to pin its bytes independently. The older archive can still be inspected without state for CPU verification. Campaign identities keep historical and filtered results separate. Requested shares enter the model directly. Exposure diagnostics use the frozen alias mapping and retain realized shares separately from the features.

### Model, comparisons and limitations

See [mathematical verification](MIXTURE_MODEL_VERIFICATION.md) for the analytical covariance and posterior, conditional parent derivation, estimators and independent test references. Per fold, reuse only the training rows for standardization, repeat-based variance estimation and fitted parent effects. The fixed intercept prior is centered at 50 pp with SD 30 pp. The two standardized priors use SDs of (4, 2, 1) and (2, 1, 0.5) pp for linear, within-stage quadratic and cross-stage coefficients. The centered intercept corresponds to typical training features. The user can set explicit alternative values. Hyperparameters are provisional.

The default comparison uses five deterministic balanced folds each for held-out p identities, physical parents and q identities. Greedy assignment balances fold row counts with seeded group tie-breaking. Keeping q together also keeps repeats in the same partition. The p and parent holdouts evaluate population point predictions with fresh-run intervals. The q holdout also reports conditional results for parents represented in the training fold and a coverage summary using the appropriate interval for each test row. Model selection uses equal-weight mean RMSE across available schemes using population point predictions. It selects the simplest class within 0.10 pp of the best mean RMSE, then the best evaluated prior for that class. A user-specified class selects its own prior by CV if applicable. When no scheme is available, auto mode fits the linear model with the first configured prior and reports that comparison was unavailable. Low rank and sparse support should temper reliance on the fit. CV used here is model-selection evidence and does not provide an independent final accuracy estimate.

The report separates observed best runs and retained checkpoint candidates from estimated population performance. It gives separate descriptive summaries for each subset score and domain loss, alongside out-of-fold errors, interval calibration, rankings, residuals, and fixed-variance sensitivity at observed mixtures. The primary objective is overall validation score. A fitted quadratic peak and its uncertainty do not establish an optimum for real training.

### Commands and artifacts

Use a fresh output directory for each snapshot or fit. When the filtered campaign export arrives, keep `observations.json`, `campaign.json`, `manifest.json`, and any registered extension snapshots together. Set `CAMPAIGN_DIR` to that directory. The command compares all three model classes under the three grouped validation schemes.

```bash
CAMPAIGN_DIR=/vast/alili/cs433-stage1-filtered/production
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.fit_mixture_model \
  --observations "$CAMPAIGN_DIR/observations.json" \
  --campaign-state "$CAMPAIGN_DIR/campaign.json" \
  --manifest results/mixture_optimization/stage1_filtered/manifest.json \
  --variance-mode shrink --parent-variance 1.0 --child-variance 1.0 \
  --parent-prior-df 0 --child-prior-df 0 --folds 5 --no-plots \
  --output results/mixture_optimization/task_c_filtered_round0

OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.fit_mixture_model \
  --synthetic --output /tmp/cs433-task-c-demo --no-plots

OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p test_mixture_model.py -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

The two `1.0` pp² values are explicit generic fallbacks for components with too few matched repeats. A zero prior weight uses only the new observations whenever the minimum degrees of freedom are met, including within each training fold. The diagnostics label each fallback and show sensitivity to the configured references, no parent effect, a higher parent variance, and halved or doubled SFT variance. Review RMSE and interval coverage separately for all three holdouts before using the fitted surface to choose new experiments.

`model.json` is transparent versioned JSON with a model content hash and the SHA-256 of the raw observation snapshot. It stores source order and provenance, feature names, centers/scales, the selected prior, fitted variances, mean and covariance, and each physical parent's p, n, a, h and τ². `diagnostics.json` stores fold metrics, variance evidence, design diagnostics, exclusions and coverage. `out_of_fold.json` stores row predictions for the selected fit configuration. `report.md` summarizes the fit and links `validation.png` when grouped predictions and the existing Matplotlib development dependency are available. An empty compatible snapshot saves exclusions and exits without a model.

Task D can load the fitted artifact without importing the CLI. This example applies a single posterior sample to every candidate and leaves proposal generation to Task D.

```python
import numpy as np
from mixture_optimization.regression import MixtureModel

model = MixtureModel.load("results/mixture_optimization/task_c_filtered_round0/model.json")
rng = np.random.default_rng(433)
phi = model.transform(p_batch, q_batch)
mean_pp, var_pp2 = model.predict(p_batch, q_batch, mode="population")
beta = model.sample_coefficients(rng)[0]
draw_pp = model.evaluate_coefficients(p_batch, q_batch, beta)
requested_p = model.parents[physical_parent_id]["p"]
parent_run_mean_pp, parent_run_var_pp2 = model.predict(
    requested_p, q_batch, mode="parent_run", parent_attempt_id=physical_parent_id
)
offset = model.sample_parent_effect(physical_parent_id, beta, rng)
parent_draw_pp = model.evaluate_coefficients(requested_p, q_batch, beta) + offset
```

The API accepts matched N×3 and N×6 arrays, or broadcasts a single p or q. Predictions return one-dimensional arrays. Use `population` for the expected score's epistemic variance, `fresh` for a new parent and SFT run, `parent_mean` for an existing parent's expected score, and `parent_run` for a new SFT run on it. `parent_effect` exposes the mean, variance and coefficient cross-covariance. The sampling example evaluates one coherent draw across the full candidate set. Training noise stays outside the sampled objective. To update the model, rerun the fitting command with the latest compatible export and a fresh output directory.

### Local verification

The filtered campaign and a registered extension passed ingestion through the actual Task B exporter with CPU fixtures. A separate synthetic CLI run selected the joint model with the strong prior and a mean grouped RMSE of 1.166 pp. An isolated verification fit on all 732 historical observations selected the separable model with the regular prior. Mean grouped RMSE was 3.371 pp, and nominal 90% fresh-run intervals covered only 40–52% across the three holdouts. Those historical outputs were isolated and provide a calibration check for the software. Reassess coverage and ranking on the filtered data before using the model for Task D.

For an independent audit, share `MIXTURE_MODEL_VERIFICATION.md`, `regression.py`, `observations.py`, `variance.py`, `validation.py` and `test_mixture_model.py`, along with the labeled synthetic `report.md` and `diagnostics.json` if useful.

## Task D — Adaptive mixture proposals

Task D produces reviewed batches from a fitted Task C artifact and its matching filtered campaign snapshot. It uses the artifact’s exact feature transform for any of the three polynomial models. Requested p and q remain the optimization coordinates. The filtered Stage 1 manifest, training recipe, data, and evaluation stay bound to the existing campaign.

### Search and budgets

- **New parents.** The finite search pairs a denominator-20 pretraining lattice with continuous SFT candidates. The default pool has up to 100,000 joint pairs. It includes observed recipes, promising neighborhoods and lattice points paired with SFT vertices, then fills from seeded samples. SFT candidates include Dirichlet concentrations 0.3, 1, and 3, proper faces, and fixed GSM8K and MBPP levels of 0, 0.001, 0.005, 0.01, 0.02, 0.05, and 0.10. Exact, canonical mixtures enter the ranking. A selected parent gets its motivating child and at least one separate comparison child. Shared SFT anchors fill available slots first. If slots remain, mean, Thompson and local proposals supplement them.
- **Existing parents.** Search only q at the exact requested p of each eligible physical parent. Reuse requires completed Task B lineage, a matching checkpoint and every optimizer shard. Two independently trained parents at the same p have distinct effects. Each Thompson slot draws one coefficient vector and one offset per reusable parent, shared across all of that parent's q candidates. The draw scores expected performance. Mean proposals use the population mean for new parents and the conditional mean for reused parents.
- **Empirical safeguard.** Average repeated SFT scores on each physical parent. For population anchors, give matched physical parents equal weight. Start from strong observed regions across several parents or p identities. Transfer integer lattice units in p and transfer 0.001, 0.005, 0.01, 0.025, 0.05 or 0.10 in q, including moves that drop a source to zero. Greedy maximin fills the local slots, with empirical anchor order breaking ties.
- **Allocation and confirmation.** Largest-remainder allocation defaults to 50% Thompson, 25% mean and 25% local across the primary exploration slots. The report shows supplementary children and separate confirmation counts. Confirmation can use observed recipes, model-selected recipes or both. SFT repetition requires the exact parent and an observed original child or a newly proposed original in the same batch. Pretraining repetition gets its own parent identity and its own children. All executions use the frozen seed. Unfilled slots are reported by method.
- **Duplicates and cost.** The full registered design blocks existing p and exact parent/q assignments, including failed, pending and unsubmitted work. Optional L1 margins apply to exploratory proposals. Only explicit confirmation allocates repetition indexes. Costs use the frozen planned FLOPs, charge a parent once across its children, and distinguish incremental study compute from each model's full lineage. When timing data exist, the report uses median complete job durations and a serial phase estimate at the configured concurrency. The estimate excludes queue delays and recovery.

### Generate, verify, append and launch

Run on the filtered production campaign filesystem so that the proposer can verify the exact checkpoints and their optimizer shards. Keep the approved manifest and registered extension snapshots beside `campaign.json`. Set the four budget variables below after reviewing available compute. Zero disables a category. Set `ROUND` to the next round and choose fresh snapshot, fit and batch paths for later rounds.

```bash
CAMPAIGN_DIR=/vast/alili/cs433-stage1-filtered/production
FIT_DIR=results/mixture_optimization/task_c_filtered_round0
ROUND=1
BATCH_DIR=results/mixture_optimization/task_d_filtered_round1
SNAPSHOT=results/mixture_optimization/filtered_before_round1.json

.venv/bin/python -m scripts.mixture_campaign collect --campaign "$CAMPAIGN_DIR"
(set -o noclobber; cat "$CAMPAIGN_DIR/observations.json" > "$SNAPSHOT")
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.fit_mixture_model \
  --observations "$SNAPSHOT" --campaign-state "$CAMPAIGN_DIR/campaign.json" \
  --manifest results/mixture_optimization/stage1_filtered/manifest.json \
  --variance-mode shrink --parent-variance 1.0 --child-variance 1.0 \
  --parent-prior-df 0 --child-prior-df 0 --folds 5 --no-plots --output "$FIT_DIR"
less "$FIT_DIR/report.md"

.venv/bin/python -m scripts.propose_mixture_batch generate \
  --campaign "$CAMPAIGN_DIR" --observations "$SNAPSHOT" \
  --model "$FIT_DIR/model.json" --diagnostics "$FIT_DIR/diagnostics.json" \
  --round "$ROUND" --output "$BATCH_DIR" \
  --new-parents "${NEW_PARENTS:?set a reviewed parent budget}" --children-per-parent 3 \
  --reused-children "${REUSED_CHILDREN:?set a reviewed reuse budget}" \
  --sft-confirmations "${SFT_CONFIRMATIONS:?set a reviewed SFT repeat budget}" \
  --parent-confirmations "${PARENT_CONFIRMATIONS:?set a reviewed parent repeat budget}" \
  --confirmation-source both --methods 0.50 0.25 0.25
```

Read `report.md` and the checksum-linked `proposal.json` before approval. The report shows grouped ranking, RMSE and calibration, variance fallbacks, predicted means and uncertainty, the empirical anchors, and the exact batch-only launch command. Use `--max-flops` to cap incremental compute. For sparse or poorly calibrated fits, the warnings support manual review and any change to the method weights. Poor surrogate calibration can persist even with narrow posterior intervals.

```bash
.venv/bin/python -m scripts.propose_mixture_batch verify \
  --campaign "$CAMPAIGN_DIR" --observations "$SNAPSHOT" \
  --model "$FIT_DIR/model.json" --diagnostics "$FIT_DIR/diagnostics.json" \
  --output "$BATCH_DIR" &&
  .venv/bin/python -m scripts.mixture_campaign append \
    --campaign "$CAMPAIGN_DIR" --batch "$BATCH_DIR/extension.json"
```

Once the append succeeds, inspect the batch plan.

```bash
mapfile -t PROPOSED_IDS < <(.venv/bin/python -c \
  'import json, sys; print(*(r["experiment_id"] for r in json.load(open(sys.argv[1]))["children"]), sep=chr(10))' \
  "$BATCH_DIR/extension.json")
.venv/bin/python -m scripts.mixture_campaign plan --campaign "$CAMPAIGN_DIR" --ids "${PROPOSED_IDS[@]}"
```

Submit the approved plan.

```bash
.venv/bin/python -m scripts.mixture_campaign launch --campaign "$CAMPAIGN_DIR" --ids "${PROPOSED_IDS[@]}" --submit
```

Run append and launch only after review. The controller adds dependent parent jobs and applies existing pilot approval, retention and concurrency rules. The proposer checks the fitted snapshot against current compatible completions in the persisted campaign ledger. Pending assignments can change without requiring a refit as long as the batch still validates. New or corrected completed observations require collecting and refitting. After a meaningful set of results completes, collect with Task B, refit Task C on the latest compatible export, and generate the next reviewed batch. Stopping and actual resource allocation are manual decisions.

### Verification and limitations

CPU fixtures exercise all three model classes, finite candidate maxima, shared Thompson draws and parent offsets, empirical refinement, separate budgets, frozen-state checks and optimizer shard availability. The integration fixture appends two batches with Task B's real extension function, verifies completed results from the first extension through Task C, and rejects a stale posterior before the second append. All 10 Task D tests and the full 111-test CPU suite passed with local Gloo enabled.

An isolated rehearsal used 100,000 joint candidates to generate and verify three synthetic parent assignments and 18 SFT assignments. Generation took about one second and the full fixture process peaked at about 400 MiB. The proposal CLI labels isolated fixtures with `--verification-only`. The filtered production posterior has yet to be fit. Search is approximate and configuration-dependent. The historical campaign is separate and provides no production proposals.
