# Joint pretraining and SFT mixture optimization

**Implementation specification — 11 December 2026**  
**Status:** agreed methodology; experimental counts and adaptive allocations are configurable defaults, not demonstrated optima.  
**Audience:** project members and Codex working in `CS433-project2-LLM`.

This is the current plan for the mixture optimization campaign. It supersedes the optimization and orchestration proposals in `JOINT_MIXTURE_OPTIMIZATION_PLAN.md` where they conflict (in particular, do not resurrect the old CPU loader simulator). Keep the earlier document as historical context. The existing training pipeline, calibration, exposure accounting and experiment runner are the foundation, not components to rewrite. Record implementation details, deviations, tests and unresolved issues separately in `docs/MIXTURE_OPTIMIZATION_IMPLEMENTATION.md`.

## 1. Objective and scope

We want to find a strong joint data recipe for the target LLM, with limited exploration GPU time. The objective is both a high expected official validation benchmark score and a strong actual checkpoint for eventual submission. These are different: a high observed score is not proof of a high population recipe mean or superior hidden-test performance.

Use the two-stage approach agreed in discussion:

1. **Global exploration:** structured pretraining grid; space-filling SFT design using Dirichlet candidates and greedy maximin selection; common configurations across parents, additional varying configurations and repetitions.
2. **Adaptive optimization:** fit regularized Bayesian polynomial regression with a shared-parent random effect; validate the surrogate; select successive batches using Thompson sampling, posterior-mean optimization and local refinement; confirm promising recipes by independent repetitions.

The goal is sample efficiency, not developing a novel optimizer. More complex methods might save runs or improve performance under the same budget, but we have no measured advantage for them in this setting. No D-optimal design, Gaussian processes, Knowledge Gradient, exact global quadratic programming, automated cost-aware acquisition or heavy optimization framework initially. A cubic model or GP may be evaluated later only if diagnostics justify it. Do not delay Stage 1 to implement Stage 2.

## 2. Frozen experimental recipe

### 2.1 Variables and objective

Let `p = (FineWeb, FineMath, CodeParrot)` be requested pretraining proportions in the 3-component simplex, and let

`q = (gsm8k, tinygsm, metamathqa, mbpp, magicoder_filtered, smoltalk_filtered)`

be requested SFT content-token proportions in the 6-component simplex. Verify the precise prepared registry keys in the current repository (including MetaMathQA) before integration. Preserve this component order consistently in all mathematical code and serialized designs.

The feasible set is $\mathcal X=\Delta^2\times\Delta^5$, with seven independent coordinates. All components are nonnegative and each vector sums to one. Zero weights are legal if supported by the trainer. Optimize

$$f(p,q)=\mathbb E[Y\mid p,q],\qquad (p^*,q^*)\in\arg\max_{p,q}f(p,q),$$

where $Y$ is the official overall score in **percentage points (0–100)**. Use the four equally weighted benchmark subsets (arithmetic, GSM8K Easy, Python math, MBPP Easy) and keep their separate scores for analysis. No hidden-test feedback, and no benchmark material in training or selection targets.

### 2.2 Fixed settings

Use the existing d12 reference recipe: depth 12, width 768, context 1024, 7246 pretraining steps and 148 SFT steps, global batch 524288 token positions (512 sequences), 98/2 compute allocation, optimizer warm start and the historical optimizer/LR settings. Verify all resolved settings against the runner's current reference configs rather than recreating them from these notes. Keep model architecture, tokenizer, data build, topology, evaluation configuration, optimizer and training horizon fixed. Historical reference seed 42; repeat with the same seed and recipe but independently executed training, to measure the same kind of nondeterminism as the previous campaign. Record actual seed and execution environment. Changing seeds is a separate experimental choice, not a hidden default.

The intended pretraining sources are the unfiltered approved source builds (including standard mandatory preparation/deduplication/decontamination). No new semantic pretraining filters in this campaign. Keep the already-prepared conservative SFT aliases `magicoder_filtered` and `smoltalk_filtered`; do not mix their original unfiltered variants into this experiment. Freeze all build fingerprints, original tokenizer identity, source order and shard choices before training. Use the same validation builds across all compared runs. Filter and mixture optimization are separate campaigns for now; combining their results later requires validation.

Use the official evaluator (historically 638 released questions, greedy, maximum 512 generated tokens, one GPU, batch 256); preserve the existing evaluator, scoring protocol and per-item outputs. Consult the README and current source for authoritative constraints and protected files. No changes to protected code or allowed data. No new generated training examples, imported training corpora, or externally pretrained submitted weights. Track model-based data selection compute separately if it is ever introduced; none is proposed here.

### 2.3 Token proportions and exposure

Pretraining requested proportions target the existing deficit-based source selector, not necessarily exact realized packed-token shares. SFT uses **native proportion mode**, not legacy conversation repetition weights. With the fixed horizon, pool margin 1.10, context $T=1024$, and cached per-source truncated rendered token masses $M_i$, the existing calibration uses

$$L=\lceil1.10\,n_{steps}\,B_{seq}(T+1)\rceil=85{,}437{,}440,\qquad w_i=Lq_i/M_i.$$

The actual candidate occurrence counts follow the existing fractional-prefix repetition builder. Enable `repeat_to_iterations` and verify that the full horizon completes. Do not change calibration or simulate the loader. Use the trainer's cache checks and actual executed exposure logs, including nonpadding input and supervised-target shares. These shares need not equal the requested vector. Supervised-token proportion is not a guaranteed gradient-weight proportion.

Fit the primary surrogate using **requested** proportions, because these are the quantities we control for future experiments. Preserve realized exposures for diagnostics or explicitly separate secondary analyses; do not silently mix the two definitions. Check for large deviations, missing caches, zero realized exposure despite positive requested weight, early stopping or anomalous packing. The existing historical SFT recipe is a useful reference but uses a different selection interface and source restrictions; keep any such baseline separate from the native six-source regression unless exact comparability is established.

### 2.4 Costs

Let $B=3\times10^{18}$ FLOPs. Approximate costs per independent parent and child are $0.98B$ and $0.02B$. A child may reuse its parent but its **individual lineage** must remain within the official cap. Use the official estimator and actual ledgers, not rounded costs, for enforcement. Reference recorded values are approximately $2.939856\times10^{18}$ and $6.004674\times10^{16}$ FLOPs; no RL in this campaign. Increasing a later allocation or adding RL requires a compliant separate lineage.

## 3. Stage 1: initial design (Task A)

### 3.1 Pretraining grid

Default resolution `m=5`, i.e. step 0.2:

$$\mathcal P=\{(i/m,j/m,k/m): i,j,k\in\mathbb Z_{\ge0},\ i+j+k=m\}.$$

There are $\binom{m+2}{2}=21$ distinct points. Generate with integer arithmetic. Add one independent parent at each of `(0.6,0.2,0.2)`, `(0.2,0.6,0.2)`, `(0.2,0.2,0.6)` for 24 parents. The repetitions share the requested `p` but have distinct parent IDs, checkpoint tags and training executions. They are not reused copies. Keep the grid and repeats configurable.

The grid is appropriate in two dimensions, cheap to generate, easy to interpret and covers boundaries. Check unique available token mass for each source before accepting extreme points. Pure sources are informative about the actual recipe under its data limits, but repeated data confounds intrinsic domain quality with availability. Flag extremes rather than silently removing them. If a point must be excluded, require an explicit documented design revision and recheck rank/coverage. Exact cluster token masses are not yet assumed known.

### 3.2 Why not a full SFT grid?

For six sources, the number of points with step $1/m$ is $\binom{m+5}{5}$: 21 at step 0.5 (only one/two-source mixtures), 252 at 0.2, 3003 at 0.1. A fully crossed 24-parent, 0.2-step design requires 6048 children. We instead fill the five-dimensional simplex approximately.

### 3.3 Candidate generation

Use a reproducible NumPy RNG with a configurable **design** seed (distinct concept from trainer seed). Draw candidate pools from symmetric Dirichlet distributions with alpha in `{0.3, 1, 3}`. Default 20,000 draws per alpha is a reasonable CPU-side starting point, not a training count. A Dirichlet vector can be generated by drawing independent $G_i\sim\mathrm{Gamma}(\alpha_i,1)$ and normalizing. Alpha <1 favors edges, alpha=1 is uniform over simplex volume, alpha>1 favors the interior.

Include explicit boundary/face candidates with exact zeros, meaningful manually chosen anchor mixtures, and a dedicated set with small GSM8K and MBPP proportions. Example MBPP levels: 0, .001, .005, .01, .02, .05, .10, plus some higher levels to test trade-offs. Generate the remaining coordinates on the residual simplex, rather than clipping each independently. For GSM8K use a similarly denser near-zero set, with exact levels configurable. Include balanced and math-/code-oriented mixtures. Exact anchors and quotas are implementation choices to document and review; do not assume our illustrative earlier examples are empirically optimal.

Historical local truncated SFT input-token masses at context 1024 (verify production caches):

| Source | Tokens | Approx. equivalent passes at 10% of 77.595M positions |
|---|---:|---:|
| gsm8k | 1,260,993 | 6.15 |
| tinygsm | 164,697,713 | 0.047 |
| metamathqa | 52,850,589 | 0.147 |
| mbpp | 71,360 | 108.7 |
| magicoder_filtered | 25,647,584 | 0.303 |
| smoltalk_filtered | 322,131,095 | 0.024 |

For source $i$, report nominal exposure $q_iT_{SFT}/M_i$ and candidate-pool weight $Lq_i/M_i$ separately. Actual exposure depends on padding, cropping, sampling and repetition. At 1% MBPP the nominal equivalent passes are already about 10.9. No universal hard repetition cap is agreed. Preserve meaningful extremes without letting geometric coverage spend most of the budget on unrealistic tiny-source-dominated mixtures. Merely adding near-zero candidates to a maximin pool is insufficient: allocate explicit slots/strata to them. Likewise reserve interior coverage; unconstrained maximin can favor vertices. Use simple strata and anchors, not a complex optimization design.

### 3.4 Greedy maximin selection

Starting with anchors $Q$, add

$$q_{next}=\arg\max_{q\in C\setminus Q}\min_{q'\in Q}\|q-q'\|_2.$$

Use Euclidean distance on the full six-component vector and maintain each candidate's nearest-selected distance, updating it when a new point is added. Apply within configured strata where necessary. Deterministic tie breaking and canonical numerical deduplication are required. Preserve small meaningful proportions, avoid rounding them away, and use a documented canonical identity/tolerance consistent with trainer validation. Do not normalize invalid inputs silently. Maximin is a cheap space-filling approximation, not guaranteed statistically optimal.

### 3.5 Assign experiments to parents

Default per parent:

| Group | Count | Role |
|---|---:|---|
| Common | 20 | Identical q vectors across all parents, including anchors |
| Extra | up to 10 | Distinct space-filling q vectors globally, distributed without systematic association with p |
| Repeat | 2 | Repeat two specified common q vectors independently on this exact parent |
| Total | 32 | Full design |

Select common points first; select extra points using global nearest-distance tracking, then assign them reproducibly (e.g. shuffle and distribute evenly across parents). A repeat must identify the original child and use exactly its recipe and parent. There are 48 intended additional SFT repeats and up to 260 distinct q vectors. Total children: 768. Generate the complete design but allow optional extras to be launched progressively. **Twenty distinct common q vectors cannot span the 21-feature SFT quadratic basis.** Include enough extra points in the mandatory first tranche to achieve full rank and sensible conditioning of the 36-feature joint design; do not defer every extra point. Compare rank after failures or partial completion too. A rank-deficient fit regularized by a prior is not evidence that all coefficients are identified by data.

### 3.6 Design diagnostics and deliverables

Before training, produce a machine-readable design manifest and human-readable report with: counts (unique recipes vs independent executions), all anchor/stratum choices, requested proportions, source token masses or missing-data flags, nominal passes, exact intended repeats, minimum distances/coverage, component quantiles and counts of zeros/small/large values, design matrix rank and singular values/condition number (document scaling), cost and runtime projections. Check full design and first mandatory tranche; make rank of common-only design explicit. Prefer compact CSV/JSON plus useful simple plots (ternary for p; per-source histograms for q) if the repo supports them. No need for a complicated dashboard.

Tests: simplex counts, nonnegative normalized finite vectors, fixed-seed determinism, exact zeros, uniqueness except declared repetitions, correct assignment, feature counts/rank, serialization round-trip, reproducible anchor and stratum handling, useful behavior on small/invalid settings. Task A is CPU-only; **no training, dataset downloads, Slurm submissions, or adaptive optimizer implementation**. Mathematical feature construction needed for diagnostics is allowed in Task A and reused later.

## 4. Campaign integration (Task B)

Reuse `scripts.run_experiment` and `scripts.collect_results`; inspect actual current code and example configs. The existing runner documents `pretrain`, `sft`, `eval`, `full` modes; for this campaign use explicit pretrain parents followed by independent sft children. For `sft`, use `sft.mixture_proportions`, not `sft.mixture`, with the calibrated pool and fixed horizon. Use the exact checkpoint experiment ID/source/tag/step (7246 for the reference); preserve parent optimizer state and original rank count. Use unique tags and experiment directories. Prepare official tokenizer, frozen data and required mass caches separately; ensure shared `NANOCHAT_BASE_DIR`. Do not implement another trainer or duplicate ledger accounting.

Existing docs: `EXPERIMENT_RUNNER.md`, `SFT_CALIBRATION_AND_EXPOSURE.md`, `SFT_FILTER_PREPARATION.md`, `PRETRAIN_EXPOSURE.md`, `SFT_TOKEN_MASSES.md` (where present). The uploaded runner snapshots include retention settings `keep_pretraining_checkpoint` and `keep_sft_checkpoint`; verify their exact current schema and location before using them. Keep all parents including optimizer shards. Retain promising SFT checkpoints and enough finalists for selection; if using cleanup, it must only remove the child created by the current successful run after all required artifacts are saved. Never delete a reused parent, failed run diagnostics, or overwrite a successful checkpoint. Decide the retention policy before submission, accounting for storage. Do not discard a high-scoring child assuming retraining reproduces it.

Use ordinary Slurm dependencies/arrays or existing submission tools. Concurrency limit 10 is provisional actual simultaneous jobs, not total campaign size. Respect the **global** resource limit across arrays, and actual GPU/CPU/node requests (one job need not equal one GPU). Reuse parent as soon as its checkpoint is complete and visible, without waiting unnecessarily for all parents. Randomize/balance job order and hardware where possible; record node/GPU/software and timing. A failed parent must block its children, and retries use new attempt IDs/tags; preserve linkage to logical experiment. No automatic huge submission during development. Manual review/approval before production submission.

Pilot: tiny end-to-end parent + multiple children, then realistic production-horizon parent/child measurement. Check exact requested vs realized exposures, step counts, caches, hashes, cross-node checkpoint visibility/locks, optimizer shards, reference evaluation, cleanup, actual FLOPs, and results collection. Dry-run child configs require the real parent to exist; do not claim GPU validation based on CPU mocks. A pilot at reduced horizon is not an objective observation comparable with the full campaign. Exclude incomplete, invalid, incompatible, wrong-horizon and duplicate evaluation-only records from fitting, recording reasons. Check benchmark/build fingerprints and score units. No rerun of deterministic evaluation counted as an independent training result.

## 5. Data contract and organization

Proposed directories (adapt to actual conventions rather than duplicate existing infrastructure):

```
mixture_optimization/
    __init__.py
    sampling.py       # Task A
    features.py       # Task A (design diagnostics), used by C/D
    design.py         # Task A
    campaign.py       # Task B, if useful
    regression.py    # Task C
    analysis.py       # Task C
    adaptive.py       # Task D
configs/mixtures/stage1.json
scripts/             # thin CLI entry points following repo style
experiments/<campaign_category>/<experiment_id>/config.json
                      # existing runner/collector-compatible layout
                      # use distinct categories for rounds if needed
tests/               # existing test conventions
docs/MIXTURE_OPTIMIZATION_PLAN.md
docs/MIXTURE_OPTIMIZATION_IMPLEMENTATION.md
```

Do not create empty future modules or unnecessary abstraction layers. Keep optimization independent of LLM internals. Commit code and config; follow current Git policy for docs and experiment artifacts; no checkpoints in Git. Generated manifests must be preserved and attributable to a versioned config/seed. Prefer standard library + NumPy/SciPy; use existing plotting/test dependencies, not new heavy frameworks.

Logical manifest schema (field names provisional; version it and document mapping to runner schema): campaign ID, stage/round, design seed, source ordering, recipe/build provenance; parents with unique `parent_id`, p, repeat-of/reference metadata; children with unique `experiment_id`, parent ID, q, kind (`common`, `extra`, `repeat`, later adaptive methods), repeat-of ID if applicable, priority/tranche. Keep logical recipe identity distinct from physical checkpoint identity and retry attempt identity. Persist actual completed observations as normalized records with experiment/attempt/parent ID, p/q requested, realized exposures, official overall and subset scores, losses, validity/status, lineage and incremental compute, config/build fingerprints, timings/hardware, checkpoint location and retention state. Parent ID is the unique trained instance, **not p**. Link to raw runner artifacts rather than rewriting them. Preserve missing fields and reasons; never substitute zero for a failed score.

## 6. Statistical analysis and Bayesian regression (Task C)

### 6.1 Polynomial features and model comparison

Use independent coordinates $x=(p_1,p_2,q_1,\ldots,q_5)$; the omitted coordinates are recovered from the sum constraints. Define $\phi(x)$ using an intercept, the 7 linear terms and distinct products $x_i x_j$ for $i\le j$. Implement a deterministic feature ordering and persist it with fitted models. Center/scale nonconstant features for numerical stability and regularization; fit preprocessing only on the training fold during cross-validation and reuse it unchanged for prediction and adaptive search.

Compare three nested models using the same observations:

| Model | Features | Count |
|---|---|---:|
| Linear | intercept, 2 p + 5 q linear terms | 8 |
| Separable quadratic | linear + 3 p-only + 15 q-only quadratic terms | 26 |
| Joint quadratic | separable + 10 cross-stage products | 36 |

The joint model is $f_\beta(p,q)=\phi(p,q)^\top\beta=g(p)+h(q)+\sum_{i=1}^2\sum_{j=1}^5\gamma_{ij}p_iq_j$. Separable means the optimal q is independent of p *within the model*. Compare predictive performance, not just training loss. A failure to detect interactions is not proof they do not exist. A simple surrogate can interpolate or smooth noisy results but cannot guarantee the true global optimum.

### 6.2 Shared-parent covariance

For parent $i$ and child $j$, model

$$Y_{ij}=\phi(p_i,q_{ij})^\top\beta+u_i+\varepsilon_{ij},\quad u_i\sim N(0,\sigma_P^2),\quad\varepsilon_{ij}\sim N(0,\sigma_S^2).$$

Assume independent parent effects and independent child errors conditional on parents. This is a random-intercept approximation: parent luck shifts all children equally. It does not represent parent-specific slopes, mixture-dependent variance, correlated hardware effects or surrogate model error. Historical numbers from `VARIANCE_DECOMPOSITION_AUDIT.md` are provisional (in percentage points squared):

- 15 complete mixed pipelines: variance 0.782, SD 0.885.
- 3 parents × 20 conditional SFT repetitions: mean within-parent sample variance about 0.538, SD 0.733.
- Difference of the two estimates: about 0.245, SD 0.495; imprecise proxy for parent variance, not a direct estimate of the covariance of children with different q.
- No inference variability observed on 5 fixed checkpoints × 20 evaluations of saved outputs; not a universal guarantee.

Do not treat these estimates as exact. New calibration and dataset aliases may change variance. Under the model the marginal residual correlation within a parent is about 0.31; observations from independently trained parents have zero residual covariance. Repeating children on one parent cannot eliminate uncertainty about the population performance of its p.

With $N$ observations, $P$ parents and membership matrix $Z\in\{0,1\}^{N\times P}$, write $Y=X\beta+Zu+\varepsilon$. Marginalizing u yields $Y\mid\beta\sim N(X\beta,V)$ with

$$V=\sigma_P^2 ZZ^\top+\sigma_S^2 I_N.$$

For a block of $n_i$ observations from one parent,

$$V_i^{-1}=\frac1{\sigma_S^2}\left(I-\frac{\sigma_P^2}{\sigma_S^2+n_i\sigma_P^2}\mathbf1\mathbf1^\top\right).$$

Apply this to the rows of any vector/matrix `v` from that parent using `(v - c * v.sum(axis=0)) / var_s`, with `c = var_p / (var_s + n * var_p)`. There is no need to allocate a dense covariance matrix. Test against direct linear solves for small cases, including unequal group sizes, shuffled rows and zero parent variance. Enforce positive child variance and nonnegative parent variance. This accounts for common checkpoint shifts without treating each of 32 children as an independent measurement of pretraining.

### 6.3 Updating variance estimates

For $R$ valid independent paired repeats (same p, parent, q, recipe and seed), estimate conditional variance by

$$\widehat\sigma_S^2=\frac1{2R}\sum_{r=1}^R (y_{r1}-y_{r2})^2.$$

Under centered independent errors within a pair this estimates the average conditional SFT variance over those configurations. Report sample size, variation across anchors/parents and limitations. A repeated evaluation of fixed weights does not count. Historical estimate is fallback until enough new pairs exist. Estimate parent variation cautiously from replicated p with common q (e.g. parent mean differences corrected for SFT noise), or a simple mixed-model variance fit if justified; three repeated p pairs are a weak basis for precise estimation. Do not obtain parent variance by subtracting the SFT variance from the raw variance across different mixtures. Keep defaults configurable and report sensitivity to plausible variance values; avoid a negative estimate or a degenerate precision. Decide exact update/shrinkage policy in Task C and document it before using it.

### 6.4 Bayesian posterior

Use a Gaussian prior $\beta\sim N(b_0,\Lambda^{-1})$ with positive definite precision. Weakly constrain the intercept; consider stronger shrinkage for nonlinear/interaction terms after scaling. A zero-centered intercept need not be appropriate for uncentered scores. Prior scale and basis affect predictions and uncertainty; use a small documented set of plausible settings, chosen by grouped validation where feasible (not an extensive hyperparameter search). Persist all scales, feature order, prior parameters and variance estimates.

For fixed variance parameters the likelihood is Gaussian. Completing the square yields

$$A=X^\top V^{-1}X+\Lambda,\quad b=X^\top V^{-1}Y+\Lambda b_0,$$
$$\Sigma=A^{-1},\quad m=A^{-1}b,\quad\beta\mid\mathcal D\sim N(m,\Sigma).$$

The posterior mean is the regularized GLS solution. Use numerical solves/Cholesky, not an explicit inverse of the large observation matrix. An explicit 36×36 posterior covariance or its Cholesky factor is reasonable for sampling. Test symmetric positive definiteness, finite values and stable results; do not hide numerical failures. This is an exact conditional posterior under the specified Gaussian assumptions, not a fully Bayesian treatment of unknown variance/prior hyperparameters or model selection.

For a candidate x, the population mean function has posterior mean $\mu(x)=\phi(x)^\top m$ and variance $s^2(x)=\phi(x)^\top\Sigma\phi(x)$. For a fresh independent complete run, the predictive variance is $s^2(x)+\sigma_P^2+\sigma_S^2$. Only the first term represents uncertainty about the population mean function; do not add independent training noise to the acquisition scores. For an existing parent, estimate its conditional shift from its own completed observations. Given beta and parent data, its posterior mean shift is $c_i\sum_j(y_{ij}-X_{ij}\beta)$ with $c_i=\sigma_P^2/(\sigma_S^2+n_i\sigma_P^2)$ and conditional variance $\sigma_P^2\sigma_S^2/(\sigma_S^2+n_i\sigma_P^2)$. Integrating beta uncertainty induces dependence between beta and this shift. If reporting conditional prediction intervals, account for that dependence or explicitly label intervals as approximate. The shift does not change the within-parent ranking of q under this model.

### 6.5 Validation

Use grouped cross-validation: hold out all parents and children at a specified p for unseen mixture prediction; hold out whole parent IDs for fresh-parent prediction; hold out complete q identities across all parents for SFT generalization; optionally hold out children on known parents for conditional prediction (estimate the parent effect from training-fold data only). Avoid a random split as the only validation. Do not leak test-fold preprocessing, variance estimation, or parent effects. If hyperparameters are chosen using these folds, label the CV estimates as selection diagnostics rather than unbiased final test estimates. Keep computations manageable with grouped folds, not an extensive tuning framework.

Report RMSE, MAE, rank correlation/pairwise ordering where useful, interval coverage with the appropriate predictive variance, residual plots, performance in promising regions and errors by parent/q. Fit the three nested models and prefer a simpler model if it predicts comparably, without claiming that interaction effects are absent. Historical individual-run noise levels (~0.73 conditional, ~0.89 fresh parent) are reference values, not guaranteed lower bounds for every configuration. Large systematic residuals or poor ranking justify inspecting data, expanding coverage or testing a flexible surrogate (regularized cubic or GP) later. A good overall RMSE does not guarantee a correct optimum. Analyze four subset scores and validation losses separately when practical; official overall score remains primary unless a predictive proxy is actually validated.

Task C delivers a CPU-only analysis interface: fit from completed, compatible observations, predict mean/variance, sample posterior coefficients, persist model/diagnostics, compare models and expose a clear API used by Task D. No training or auto-submission. Test known polynomial features, analytic Gaussian example, GLS algebra, posterior sampling/prediction shapes, grouped fold separation, and treatment of partial/failed observations.

## 7. Stage 2: adaptive selection (Task D)

Do not generate the entire Stage 2 pool in advance. Work in successive reviewed batches, using all valid results from Stage 1 and completed adaptive batches. This retains parallelism while allowing feedback. No requirement to wait for a full 10-parent wave if enough child observations are available to improve proposals. Track pending runs to avoid accidentally proposing the same logical experiment; no complicated asynchronous acquisition/fantasization initially.

### 7.1 Thompson sampling and mean optimization

For each proposal draw one entire coefficient vector $\tilde\beta\sim N(m,\Sigma)$ and maximize the coherent sampled response surface

$$\tilde x^*=\arg\max_{x\in\mathcal X}\phi(x)^\top\tilde\beta.$$

Do not independently sample scores per candidate: predictions are correlated through the common coefficients. With exact optimization and tie-breaking, this samples the posterior distribution of the optimizer; in practice it is approximate and model-dependent. It is not a guarantee of finding the true optimum or of saving a specific fraction of runs. Posterior-mean proposals simply use $m$ in place of $\tilde\beta$.

Use a reproducible, large finite CPU candidate set (e.g. 100k joint candidates initially, configurable). Include global Dirichlet/face coverage, previously observed and strong points, dense small-source levels and local perturbations. Avoid an infeasibly large Cartesian product. Evaluate polynomial features by matrix operations; optionally refine a few maxima with constrained multistart numerical optimization if necessary. Keep all proposals feasible. No need for exact global optimization of a noisy surrogate. Avoid accidental duplicates and overly clustered proposals while permitting explicitly labeled intentional repetitions. When proposing a new parent, exclude existing/pending p as appropriate, not just duplicate (p,q) pairs. Do not mistake a nearby continuous p for a reusable checkpoint.

### 7.2 Local refinement as a safeguard

Keep a model-independent candidate path: explore several empirically strong, preferably replicated regions (not only the single highest raw observation). Use a finer p simplex grid (e.g. 0.05 locally) and valid pairwise transfers $q'=q+\delta(e_i-e_j)$ for SFT, with small steps near tiny-source levels, plus maximin selection when the neighborhood is large. Posterior mean and local search provide complementary proposals if the quadratic surrogate is inaccurate.

For **new exploratory proposals**, initial proportions of methods may be 50% Thompson sampling, 25% mean maximization, 25% local refinement (round counts explicitly). Reserve confirmation slots separately. These allocations, neighborhood radii, step sizes, batch sizes and diversity thresholds are practical configurable choices, not established optima. If data are too sparse or model diagnostics poor, favor broad/local exploration rather than trusting an overconfident posterior.

### 7.3 Two kinds of proposals

**New parents:** search jointly in (p,q), equivalent to profiling $g(p)=\max_q f(p,q)$. Use the selected p to create a fresh independent parent and evaluate several q on it (e.g. common anchors, posterior-mean and Thompson proposals, a local point or repeat). The proposed q is not the only child. Newly selected parents can receive a smaller SFT design than Stage 1; exact allocation depends on budget and results. Distinguish new p from deliberate independent repeats of an existing p.

**Existing parents:** fix actual p and parent ID; optimize only q. Use the population posterior to learn recipe effects and the conditional parent effect to prioritize strong actual checkpoints. Since a parent is expensive, exploit promising existing parents through additional SFT batches before unnecessarily training new ones. Repeating SFT does not establish generalization across independent parents. Evaluate finalists on fresh parents and compare mean/spread across repeated recipes.

There is no requirement to solve a cost-aware acquisition optimization problem. Use a transparent budget policy: decide how many new parents, reused-parent children and confirmation repeats per round according to remaining GPU-hours, storage, posterior diagnostics and observed returns. Preserve meaningful common anchors on new parents. Explicitly separate optimization of expected recipe score from best retained checkpoint selection. All proposed batches must be inspectable before submission.

### 7.4 Round output and tests

Save a batch manifest compatible with Task B, with selection strategy, exact p/q, existing/new parent ID, intentional repeat identity, model/observation snapshot identity, RNG seed, predicted population mean/SD, optional conditional parent prediction, estimated cost, and pending/previous recipe checks. Generate from the last valid model and recorded data; support manual review and rerun reproducibility. No auto-launch by default. Refitting happens after meaningful batches finish; no arbitrary stop condition pretending the true optimum is known. Stop according to remaining time/compute, evidence of diminishing improvement, and adequate confirmation.

Tests: sample from fixed Gaussian posterior, feasible candidate maxima, deterministic seeded batch generation, correct fixed-p proposals and distinct parent handling, no unintended duplicate/pending runs, declared repeat identity, model/preprocessing consistency. A tiny synthetic objective may verify implementation correctness, but do not build a large benchmark comparing optimization algorithms.

## 8. Budget and operating priorities

Full default initial design: 24 parents × 32 children = 768 SFT executions (up to 260 distinct q). Approximate exploration training cost $24(0.98B)+768(0.02B)=38.88B=1.1664\times10^{20}$ FLOPs. The common + repeat tranche alone has 528 children and is not full-rank for a joint quadratic; mandatory extra design points must be added before fitting it without relying on prior-only directions.

Planning assumption from Arthur: 10 concurrent jobs, about 120 minutes per pretraining job (unverified). Historical timings: original full runs averaged ~50.8 minutes including evaluation and losses; separate SFT repeat campaign measured ~9.36 minutes training + ~1.04 minutes official evaluation, before separate runner domain probes and other overhead. The optimistic 3.5-minute child estimate uses historical full-pipeline boundary timings and is not demonstrated for independent children. These distinct timings must not be treated as equivalent.

| Initial campaign | Children | Ideal sequential waves at 3.5 min/child | At 10.4 min/child |
|---|---:|---:|---:|
| Common + repeats (rank caveat) | 528 | 9h06 | 15h11 |
| Full | 768 | 10h30 | 19h21 |

Assumes three 2h waves of parents and ceiling(child count/10) child waves, identical job resource requirements, no failures or queue/setup delay. Partial overlap can reduce these durations. The production pilot may change them substantially. For full design the conservative occupied job-slot time is ~181h, not necessarily GPU-hours (multiply by actual GPUs allocated per job). Maintain budget for Stage 2 and confirmation; avoid spending all capacity on exhaustive Stage 1. Exploration cost is separate from the submission lineage cap; count shared stages only once and report unknown failed-run compute explicitly.

## 9. Implementation sequence and acceptance gates

| Task | Work | Completion gate |
|---|---|---|
| A — initial design | Sampling, features for diagnostics, config, manifest, tests, design report | Human review of coverage, small-source proportions, rank and cost; no GPU activity |
| B — campaign integration | Runner config generation, safe submission/collection, retention policy | CPU tests, dry runs, explicit GPU pilot and measured timings before production launch |
| C — statistics | Regression, covariance, posterior, grouped validation, diagnostics | CPU mathematical tests and real compatible results when available |
| D — adaptation | Thompson/mean/local proposals, reusable parents, batch metadata, repetition | CPU tests, review actual posterior and batch before submission |

A and B are the only tasks required before Stage 1 starts. C/D can be implemented while cluster jobs run, with explicit user-controlled transitions. Implement one task per Codex prompt. Do not make speculative future changes just because this document describes them. For each task inspect current branch and relevant files first; report discrepancies, design decisions, exact changes, test commands/results, outstanding blockers and what has not been verified. Preserve other team members' work and unrelated uncommitted changes. No automatic commits/pushes/submissions unless requested. Keep the implementation report updated; do not silently rewrite agreed methodology.

## 10. Scientific motivation and reading

These sources motivate individual pieces, not a proven end-to-end algorithm for our exact model, data and benchmark:

- **RegMix: Data Mixture as Regression for Language Model Pre-training** (ICLR 2025), [paper](https://arxiv.org/abs/2407.01492). Regression-based prediction of untested data mixtures; we use target-scale runs and joint pretraining/SFT rather than copying its proxy-training procedure.
- **Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance** (ICLR 2025), [paper](https://arxiv.org/abs/2403.16952). Motivation for exploitable response surfaces; validation loss is not identical to our downstream objective.
- **Data Mixing Optimization for Supervised Fine-Tuning of Large Language Models** (ICML 2025), [paper](https://proceedings.mlr.press/v267/li25bh.html). Empirical modeling of SFT data mixture performance.
- **NIST Engineering Statistics Handbook — Mixture designs**, [simplex-lattice designs](https://www.itl.nist.gov/div898/handbook/pri/section5/pri562.htm). Mixture constraints, coverage and interior augmentation. We deliberately choose simpler space-filling selection rather than D-optimality.
- **Russo et al., A Tutorial on Thompson Sampling** (2018), [paper](https://arxiv.org/abs/1707.02038). Posterior probability matching and exploration/exploitation.
- **Frazier, A Tutorial on Bayesian Optimization** (2018), [paper](https://arxiv.org/abs/1807.02811). Surrogates, noisy black-box experiments and sequential decisions.
- **Vellanki et al., Process-constrained batch Bayesian optimisation** (NeurIPS 2017), [paper](https://papers.nips.cc/paper_files/paper/2017/hash/1f71e393b3809197ed66df836fe833e5-Abstract.html). Expensive versus cheap variables; motivates grouping SFT experiments by parent without implementing its full algorithm.

Project evidence to consult locally: `README.md`, `PROJECT_OVERVIEW.md`, `PRETRAIN_EXPOSURE.md`, `SFT_CALIBRATION_AND_EXPOSURE.md`, `SFT_FILTER_PREPARATION.md`, `SFT_TOKEN_MASSES.md`, `EXPERIMENT_RUNNER.md`, `VARIANCE_DECOMPOSITION_AUDIT.md`, `VARIANCE_DECOMPOSITION_DATA.json`, `VARIANCE_RUN_TIMING.md`. These reports and uploaded snapshots are not proof that the live branch or cluster currently matches them; verify actual code/configs and production data on the relevant machine.

## 11. Decisions still open (do not silently settle them)

- Exact cluster pretraining token masses and feasibility of pure-source runs.
- Exact SFT anchors, near-zero strata quotas and number of mandatory extra points after diagnostics; no hard MBPP/GSM8K caps assumed.
- Production job duration, simultaneous resource availability, storage retention policy and total exploration budget.
- Prior shrinkage, variance update policy, model choice after grouped validation and exact adaptive allocations.
- Later integration of pretraining filters, altered SFT budget/batch size or RL (outside this plan).

The core method is frozen; the numerical defaults are not immutable. Prefer changes justified by diagnostics over speculative algorithmic complexity. If a needed input is absent, explicitly report it and use a labeled estimate only for planning, never as a verified production value.
