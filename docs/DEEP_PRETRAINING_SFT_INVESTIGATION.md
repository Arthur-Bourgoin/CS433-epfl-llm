# Deep investigation of pretraining–SFT interactions

Local evidence through final-sft-exploration at 93116d6, 16 December 2026. Scores are validation percentages and differences are percentage points (pp). **Observed** means measured or recorded, **Inferred** means estimated from these measurements, **Code** means derived from the implementation, and **Open** means the available artifacts do not identify the answer.

## 1. Executive summary

- **Observed.** The top checkpoints scored **48.7768 and 48.7695**. The first solved 187/200 arithmetic items and 6/91 MBPP items, while the second solved 170/200 and 12/91. Across seven FineMath25 parents without FineWeb, shared-panel means span **25.32–28.56** and top-five averages span **43.38–46.13**. The broad region survives equal SFT search effort, with meaningful differences for particular recipes.
- **Observed and inferred.** On the same 11 parents, replacing half of the q03 background mix with MBPP raised overall accuracy **12.07 pp** and arithmetic **39.82 pp**, while MBPP Easy rose **3.40 pp**. Pure MBPP SFT averaged **0.84 overall**. The joint substitution has a strong effect, with the mechanism still open. Direct two-source comparisons also show a useful MetaMathQA signal on GSM8K Easy.
- **Confirmed by CPU replay.** Changing requested MBPP from **66.306648% to 66.310000%** changes only **27** occurrences in the candidate multiset but alters all **4,736** rank-local microbatch conversation sequences. The replay matched the archived packed exposure. Small mixture perturbations are confounded by a global reshuffle. The score collapse cannot be assigned uniquely to shuffle order, GPU execution, or an interaction between them.
- **Observed and inferred.** Exact same-parent SFT repeats differ by about **1.64 pp** SD overall and **4.08 pp** in arithmetic. The older 100 fixed-weight reevaluations reproduced every archived output, extraction and correctness flag within their weight group. Training variance is the greater concern for confirmation here.
- **Code and evidence.** Both bare parents reached the per-problem metered decode limit on **all 638 items**. Their low chat scores include a clearly observable termination problem. The archive cannot separate latent ability from reasoning and extraction errors.
- **Missing evidence.** The newest per-question outputs, full training logs and checkpoint tensors remain on cluster storage. Pretraining text shards are absent locally. This report identifies exact recovery artifacts and distinguishes an older, directly observable MBPP failure profile from unresolved finalist errors. [Reproduction and tables](analysis/deep_pretraining_sft/README.md)

## 2. Experimental inventory and provenance

I deduplicated cumulative exports by training attempt and identified the physical parent by checkpoint tag and ledger-stage UID. A new SFT training execution on the same weights and q is a repetition. A score-only recovery or an intermediate checkpoint evaluation does not increase the count of independent training runs.

| Collection | New completed SFTs | Parents represented among new rows | Best overall | Interpretation |
|---|---:|---:|---:|---|
| Original Stage 1 | 732 | 24 | 34.77 | Historical fetched scheduler, original builds |
| Filtered Stage 1 | 768 | 24 | 35.62 | Capped compensation, FineWeb-Edu ≥2, larger builds |
| Adaptive round 1 | 56 | 15 | 37.49 | Six new parents, plus search and confirmation SFTs on earlier parents |
| Overnight existing-parent extension | 96 | 6 | 44.49 | Reuses the filtered/adaptive collection |
| Overnight screening | 421 | 25 | 46.41 | Filter-specific and reference parents, including reused parents |
| Final global SFT | 891 | 11 | 48.78 | Six new parents and five reused, 81 SFTs each |

This gives **2,964 distinct SFT attempts and 79 physical parent identities among scored descendants** in the reconciled table. The newest local campaign has 899 execution records and **1,871 evaluations** (891 final, 978 intermediate, two bare). I checked **104 SHA-256 digests**, matched model tag and step, recomputed benchmark scores from counts and verified the SFT lineages were within **3 × 10¹⁸ FLOPs**. Other refs contain the B/BV/V baselines and fixed-seed variance runs, the 100-evaluation/60-SFT decomposition, and separate FineWeb and Kimi educational filtering results. These have distinct datasets, configurations and checkpoint protocols. The FineWeb and Stack-Edu score-only studies measure classifier distributions. [Execution inventory](analysis/deep_pretraining_sft/tables/physical_sft_executions.csv) · [Physical parents](analysis/deep_pretraining_sft/tables/physical_parent_inventory.csv) · [Other local branches](analysis/deep_pretraining_sft/tables/additional_local_refs.csv)

**Observed.** Original Stage 1 excluded 36 SFT jobs with stale file handles. Filtered Stage 1 records 19 historical exclusions, with compiler-cache failures and separate score recovery evidence. Adaptive round 1 completed all 56 new SFTs. Overnight recorded 96 failed SFT attempts among 540 direct attempts, and **80 child runs ultimately unresolved**. It reused 79 comparisons, excluded from its new-execution count. Four recovered parents could not admit children because cached domain-validation identities conflicted. The new restricted grid and matched random-retention controls were unlaunched. Final setup job 220950 failed while building local q proposals. The replacement setup froze the design before training, and all 891 admitted SFT runs completed. [Original exclusions](../results/stage1_campaign/exclusions.json) · [Filtered recovery](../results/filtered_mixture_campaign/collection-recovery.json) · [Overnight attempt states](analysis/deep_pretraining_sft/tables/overnight_attempt_status.csv) · [Final setup log](../results/final_sft_exploration/logs/setup-220950.log)

**Observed.** The main recipe used d12, width 768, six heads, a 1,024-token context, seed 42, 7,246 pretraining updates and 148 SFT updates. Final tasks used 16 sequences per rank across eight A100-SXM4-80GB GPUs, with four accumulated microbatches and 524,288 token positions per update. All final SFTs requested rank-local optimizer warm-start. Pretraining used Muon plus AdamW with base embedding/unembedding/matrix LRs 0.3/0.008/0.02 and scalar LR 0.5. Warmup was 40 updates, warmdown 65%, final LR fraction 0.05. Final capped pretraining’s largest per-source deviation from requested input share is about **0.11 pp**. Older fetched-scheduler jobs can have much larger exposure deviations. Filter, capacity, recipe and search changes between cohorts prevent attributing the progression in record scores to any one change. [Final design and archived arguments](../results/final_sft_exploration/design.json) · [Exact final parent exposures](analysis/deep_pretraining_sft/tables/final_parents.csv)

## 3. How broad is the pretraining optimum?

I use the 40 exact shared q slots from the final campaign. **G** is the equally weighted mean across this selected panel, which includes historical anchors, sweep points and deliberately diverse recipes. **F** is the observed maximum and **Fₖ** the mean of the top k observed scores. Fₖ reduces dependence on one noisy observation, with some selection bias remaining.

| Physical parent, pretraining FW/FM/CP | G | Median | Across-q SD | F | F₃ | F₅ | F₁₀ | Exact q03 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FineMath25 0/100/0 | 28.51 | 30.92 | 12.30 | 45.88 | 44.19 | 43.38 | 41.84 | 38.55 |
| FineMath25 0/90/10 | 28.28 | 32.62 | 13.20 | 48.78 | 45.97 | 45.01 | 42.47 | 43.29 |
| FineMath25 0/85/15 | 28.56 | 31.24 | 13.10 | 48.23 | 46.84 | 46.06 | 44.18 | 45.63 |
| FineMath25 0/80/20 | 25.32 | 26.18 | 12.37 | 47.13 | 46.29 | 44.84 | 41.10 | 46.46 |
| FineMath25 0/75/25 | 27.15 | 30.87 | 12.72 | 46.30 | 45.22 | 44.13 | 41.64 | 41.76 |
| FineMath25 0/70/30 | 27.87 | 30.25 | 12.33 | 46.75 | 45.97 | 45.28 | 43.19 | 43.78 |
| FineMath25 0/60/40 | 27.59 | 30.94 | 13.17 | 48.77 | 47.04 | 46.13 | 43.71 | 46.95 |
| FineMath25 5/95/0 | 25.86 | 27.94 | 12.08 | 45.92 | 43.05 | 41.95 | 39.45 | 45.92 |
| FineMath25 5/75/20 | 27.49 | 29.22 | 12.18 | 45.03 | 44.38 | 43.97 | 41.35 | 44.40 |
| FineMath75 0/80/20 | 23.77 | 24.41 | 11.25 | 44.88 | 42.49 | 39.82 | 36.87 | 40.21 |
| Reference 5/95/0 | 25.12 | 27.62 | 11.90 | 44.70 | 43.89 | 42.15 | 38.57 | 43.83 |

**Observed and inferred.** The leader changes from 10% CodeParrot by maximum to 40% by top-five mean and 15% by top-ten mean. Pure FineMath is strong on average but **2.75 pp behind** the leading top-five average, and loses **8.40 pp** to 40% CodeParrot on the shared exact q03. Its math anchor is strong at 37.62, versus 31.20 for that 40% parent. The landscape is broad conditional on choosing SFT and remains relatively broad for the matched panel. A particular deployment recipe may still strongly prefer one parent. Each nominal FineMath25 p in this panel has one physical realization. The comparisons identify parent differences under matched q, with p, stochastic execution and repeated corpus exposure entangled. [Parent quantiles, subset statistics and robust anchors](analysis/deep_pretraining_sft/tables/parent_score_distributions.csv) · [Top-k figure](analysis/deep_pretraining_sft/figures/top_k_pretraining_objectives.pdf)

**Observed.** Overnight controlled filter comparisons show FineMath25 mean gains versus reference FineMath of **+2.18 pp** pure FineMath, **+2.23** at 80/20 and **+3.03** at 60/40. An independent pure-FineMath confirmation pair gave **+1.34 pp**. Each contrast averages 18 shared SFT recipes on one pair of parents. Threshold, corpus size, ordering and repeat frequency change together. Final FineMath25 versus FineMath75 at matched 80/20 gives **+1.55 pp** on 40 q. Final FineWeb replacements shift the shared mean **−2.65 pp** against pure FineMath25 and **+2.16 pp** against the 80/20 background, where the median contrast is **−0.20 pp**. [Overnight matched comparisons](../results/overnight_controlled/paired_comparisons.csv) · [Shared overall matrix](analysis/deep_pretraining_sft/tables/matrix_overall.csv)

## 4. Compensation, complementarity and specialization

**Observed.** The two bare parents use the same nominal 80/20 p with different FineMath filters. They cannot establish a relationship between pre-SFT weakness and the best SFT data. The strongest direct evidence is **specialization**. Code-family scores of the leading two checkpoints are **33.80 and 41.09**, a **7.30 pp** advantage for the runner-up. The math-family advantage goes in the other direction, **63.76 vs 56.45**. Across q, a given parent can also trade GSM8K against arithmetic. [Per-benchmark matrices](analysis/deep_pretraining_sft/README.md#matrices-and-statistics)

**Inferred.** Higher CodeParrot shares show a tentative preference for lower MBPP, a direction consistent with substitution for some capability. In the seven FineMath25 zero-FineWeb parents, Spearman correlation of p(CodeParrot) with the mean of doses within 2 pp of that parent’s sweep peak is **−0.61** (unadjusted p=.15). For the discrete argmax it is **−0.59** (p=.17). Across all 11 those estimates are **−0.55 and −0.45**. The size of the 0→50% gain does not show the same negative pattern (within FineMath25 zero-FineWeb ρ=+0.29). CodeParrot replaces FineMath25 in this comparison. The grid and round-induced order effects limit dose interpretation. [Per-parent dose scores](analysis/deep_pretraining_sft/tables/dose_response.csv) · [Within-2-pp doses](analysis/deep_pretraining_sft/tables/robust_dose_regions.csv)

| CodeParrot in FineMath25 p, no FineWeb | MBPP doses within 2 pp of sweep peak (%) |
|---:|---|
| 0% | 30, 66.31 |
| 10% | 66.31 |
| 15% | 40, 60 |
| 20% | 40, 50 |
| 25% | 50, 60 |
| 30% | 10, 30, 60 |
| 40% | 40 |

These are measured points. Exact q03 and its repeats sit outside the specified sweep slots. The five best shared recipes provide little additional evidence for distinct source trends. Among seven comparable parents, ρ is about **+0.19** for TinyGSM, MetaMathQA, Magicoder and SmolTalk, **−0.19** for MBPP and **+0.09** for GSM8K. Several columns move together because the dose sweep changes the remaining sources proportionally, so the coefficients cannot identify independent source effects. Stronger claims about compensation or complementarity require prompt-level diagnostics on the same pretraining parents and SFT interventions at matched training exposure. [Top-five compositional associations](analysis/deep_pretraining_sft/tables/top5_shared_SFT_composition_associations.csv)

### Transfer and the value of adaptation

**Observed.** Rankings across the full common q panel are consistent, with median pairwise Spearman **0.931** (55 pairs, range **0.683–0.977**). Similarity on this deliberately broad panel reflects recipes that are poor on many parents. The pair of 80/20 parents is the least similar in recipe rankings (ρ=0.683) and each is an outlier relative to the rest of the panel (mean correlations 0.75 and 0.77 versus 0.90–0.93 for most other parents). A cluster by nominal p alone would miss this behavior. The transfer-regret matrix identifies disagreements near the top.

**Inferred.** On shared evaluations, the empirical adaptation gain is **2.55 pp** (46.58 oracle vs 44.03 for common slot 14, 50% MBPP). The parent-resampling interval with that common slot fixed is **[1.22, 3.83]**. It describes the measured differences with the noise of choosing each maximum still included. Choosing a common slot in a leave-one-parent-out loop scores **41.62**, because 60% is selected when holding out one parent on which it transfers poorly. The four exact repeated anchors have q03 as the winner for every parent in both executions. They cannot estimate the selection optimism for the full high-performing panel, where 40%, 50%, 60% and rounded recipes were scored once per parent. Use 2.55 pp as an in-sample gain and validate a parent-specific rule on fresh executions. [Transfer scores](analysis/deep_pretraining_sft/tables/transfer_scores.csv) · [Transfer regret](analysis/deep_pretraining_sft/tables/transfer_regret.csv) · [Rank matrix](analysis/deep_pretraining_sft/tables/spearman_parent_similarity.csv)

## 5. What the corpora can explain

**Code and missing evidence.** The catalog passes FineMath-4+ educational web-page text and CodeParrot-clean Python-file content through preparation without rewriting it. FineMath filters use scores stored in upstream rows. FineWeb-Edu and CodeParrot Stack-Edu variants use separately archived classifier scores. All filter predicates perform selection before the subsequent split. None of the exact pretraining text shards is accessible locally. Capacity and score tables alone cannot estimate how frequently FineMath25 contains Python or pseudocode, or how often CodeParrot contains arithmetic and algorithmic reasoning. [Catalog definitions](../scripts/prepare_data.py#L64) · [FineMath native-score filtering](../runs/overnight_prepare.py#L18) · [Local corpus availability](analysis/deep_pretraining_sft/tables/pretraining_text_availability.csv)

**Observed.** FineMath25’s 4.21875 gate retained **26.69%** of reference capped mass in the threshold study, and its rebuilt train corpus contains **1,705,273 documents**, about **3.00B BOS-inclusive full tokens**, versus 6.70M documents and 11.13B full tokens in reference FineMath. The pure-FineMath25 final parent packed more document occurrences than there are documents in the prepared corpus. Repetition and content quality change together. CodeParrot has only **0.443B capped token capacity** in the reference build, well below a 40% share of 3.799B positions. Multiple passes at high CodeParrot shares are expected. The supplied sampler reads prepared Parquet row groups, samples 768 documents per available alias with a fixed seed and compares heuristic flags before and after the token cap. Blind annotation and token-weighted prevalence are needed before interpreting the regexes as curriculum composition. [Capacity and thresholds](../results/overnight_controlled/retention.csv) · [Rebuilt FineMath25 manifest](../results/overnight_controlled/prepared/overnight_finemath_25.json) · [Read-only sampler](analysis/deep_pretraining_sft/inspect_data.py)

**Observed.** A seeded 512-record sample per SFT source, with all 446 MBPP training rows, establishes format differences. The examples file contains exact prepared source indices, user/assistant messages, rendered text, special-token IDs and per-position loss masks. The trainer shifts each mask by one when constructing targets.

| Source | Example row | Retained positions / supervised targets | Alignment and format |
|---|---:|---:|---|
| GSM8K | 1321 | 80 / 42 | Word problem, derivation, true calculator segments with masked tool output, numeric answer after #### |
| TinyGSM | 239004 | 132 / 89 | Exact Python Math solution-function prompt pattern and a fenced Python solution |
| MetaMathQA | 10607 | 89 / 55 | GSM-derived problem and longer natural-language solution, terminal answer phrase, no true tool spans |
| MBPP | 135 | 62 / 27 | Test included in the user prompt, fenced Python function in the assistant text |
| Magicoder filtered | 32937 | 164 / 71 | Python instruction and response, code/diagnosis in ordinary assistant text |
| SmolTalk filtered | 110356 | 87 / 53 | Multiple turns, supervised assistant replies, broader instruction distribution |

The tokenizer masks BOS, user turn, assistant start and calculator output delimiters/content. It supervises assistant completion text, calculator **call** delimiters and contents, and assistant end. Ordinary fenced Python is assistant text. In the GSM8K example’s calculator expression 2×20, the expression and Python delimiters are supervised, while the generated tool result 40 and its output delimiters are masked. In this sample, **99.0%** of GSM8K examples had true tool calls. Sampled MetaMathQA examples had **0%** tool calls, **100%** “answer is” markers and **100%** numeric #### markers. Mean supervised targets per sampled conversation were **106 versus 155**. Full prepared MetaMathQA has **233,209** conversations versus **7,100** for GSM8K. [Rendered examples and masks](analysis/deep_pretraining_sft/tables/rendered_sft_examples.json) · [Format sample frequencies](analysis/deep_pretraining_sft/tables/sft_format_sample.csv) · [Tokenizer implementation](../nanochat/tokenizer.py#L142)

**Inferred.** In 45 exact two-source substitutions on 11 final parents, shifting requested content from GSM8K to MetaMathQA raised GSM8K Easy by **18.22 pp** (equal-parent mean, bootstrap **[14.88, 21.18]**) and overall by **4.65 pp**. The median substitution was **56.24 pp**, with 0.5-pp to pure-source swaps, so this is not a marginal estimate. Supervised density, example variety and tool behavior all change. Both marker styles work in the official extractor, so format compatibility by itself cannot explain the gap. A comparison controlling supervised exposure and prompt templates is necessary to distinguish reasoning coverage from tool and output conventions. [Exact donor/destination pairs](analysis/deep_pretraining_sft/tables/exact_two_source_sft_swaps.csv) · [Parent-resampled summaries](analysis/deep_pretraining_sft/tables/exact_two_source_sft_swap_summary.csv) · [Official answer extraction](../tasks/eval_suite.py#L108)

## 6. The MBPP paradox and the objective actually optimized

| Requested MBPP | Overall mean | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|
| 0% | 31.96 | 40.86 | 21.09 | 60.68 | 5.19 |
| 40% | 42.26 | 70.86 | 29.68 | 59.18 | 9.29 |
| 50% | 44.03 | 80.68 | 28.70 | 58.14 | 8.59 |
| Exact q03, original | 43.71 | 85.41 | 24.92 | 56.50 | 7.99 |
| Exact q03, repeat | 44.61 | 87.41 | 24.92 | 57.91 | 8.19 |
| Rounded 66.3100% | 38.04 | 65.50 | 21.34 | 56.73 | 8.59 |
| 100% | 0.84 | 0.59 | 0.68 | 0.00 | 2.10 |

**Observed.** 0→50% improved all 11 parents on overall (**+12.07**, parent bootstrap **[9.50, 14.50]**) and arithmetic (**+39.82 [29.82, 49.73]**). Concentrating MBPP is insufficient for either benchmark family. Full replacement of q03’s MBPP with TinyGSM, MetaMathQA, Magicoder or SmolTalk leaves the other fractions fixed and loses on every parent overall. Mean overall losses are **12.53, 9.60, 17.95 and 20.85 pp**, with arithmetic losses between **45.0 and 68.8 pp**. The SmolTalk replacement improves MBPP Easy to **11.89% mean**, consistent with different requirements for the arithmetic output and MBPP function tasks. A pure “any replacement volume works” explanation fits poorly. The swaps change what is displaced, the amount of supervision and its order. [Sweep figures](analysis/deep_pretraining_sft/figures/mbpp_dose_response.pdf) · [Paired contrast table](analysis/deep_pretraining_sft/tables/paired_mbpp_contrasts.csv)

**Code.** A positive source receives a repetition weight equal to **85,437,440 × requested content share ÷ cached capped content mass**. Full passes duplicate the corpus. The fractional part selects a fixed prefix, with one-example minimum for any positive fraction. TaskMixture concatenates those views and shuffles their occurrence indices once with Python seed 42. Ranks traverse at stride eight and wrap modulo pool size. The buffer takes the longest fitting conversation, breaking ties by earliest arrival, with T+1 truncation and BOS padding when nothing fits. Repetition increases exact-example exposure and can change which examples arrive together. The fixed-horizon flag disables the early dataset-length stop. Exposure is accumulated on executed backward passes, excluding the prefetched unused batch.

**Code and observed exposure.** The objective is assistant CE averaged **over unmasked labels per rank-local microbatch**, divided by four for gradient accumulation, then averaged across the ranks by the optimizer. Supervised-target shares measure label frequencies. A particular target’s effective weight also depends on the number of valid targets in its microbatch and its loss/gradient. On the winner, requested MBPP 66.3100% gives **66.292% content**, **65.805% supervised targets** and **704.30 conversation-equivalent passes**. The 50% dose gives **49.996% content**, **49.443% supervised** and **531.11 passes**. Pure MBPP reaches roughly **1,063** equivalent passes, with a much smaller problem distribution than any mixed recipe. Those ratios count occurrences rather than unique exposures or gradient contribution. [Calibration](../nanochat/sft_calibration.py#L31) · [Prefix selection](../tasks/registry.py#L57) · [Packing and masking](../scripts/chat_sft.py#L234) · [CE reduction](../nanochat/gpt.py#L526) · [Gradient aggregation](../nanochat/optim.py#L273)

| Proposed mechanism | Evidence and limitations |
|---|---|
| Memorization | Extreme small-corpus repetition is observed. No local per-example training loss, paired MBPP training/held-out probe or gradient trace establishes memorization, saturation or negligible gradients. |
| Dilution and capability preservation | MBPP displaces TinyGSM, Magicoder and the rest of the q03 background, so reduced interference remains plausible. Pure MBPP and the four replacements reject a universal preservation rule. Arithmetic in the 0% recipe improves on average across checkpoints, so blanket progressive forgetting also fits poorly. |
| Programming-to-arithmetic transfer | A distinct recipe could improve calculator use or numerical/algorithmic behavior. Bare arithmetic performance and official extracted answers cannot identify that mechanism. The much smaller MBPP Easy gain limits the interpretation as broad coding improvement. |
| Response formatting | Metered response lengths differ strongly between good and collapsed q03 runs, and the bare parents run to their cap. Collapse persists with nonempty extraction, so mere absence of an extractable answer cannot explain it. |
| Optimizer or gradient interference | The warm-start state, loss normalization, active source densities and stream order can interact. Optimizer/LR settings are held within each parent’s sweep. Per-source gradient scales and update spikes are unavailable. |
| Loss evidence | Original and filtered campaigns have held-out **pretraining-domain** losses on FineWeb/FineMath/CodeParrot, distinct from MBPP training loss. Final export includes domain loss **settings** but all exported domain_losses values are null. The runner writes validation_loss_by_stage and separate probe files. Intermediate val_bpb stores the step-0 mixed validation measurement until the next validation (200 updates or the final step). It is constant within each short run’s intermediate metadata and cannot give a stepwise loss trajectory. |

[Runner’s probe filenames and fields](../scripts/run_experiment.py#L465) · [Validation cadence](../scripts/chat_sft.py#L413) · [Per-update train logging](../scripts/chat_sft.py#L538)

## 7. High-priority audit of near-identical mixtures

### 7.1 Verified provenance and divergence

The exact, exact-repeat and rounded runs on each parent agree on base tag and step 7246, parent metadata SHA-256, parent ledger UID and world size, tokenizer hash and all six SFT fingerprints in the actual SFT ledger. Each uses 148 updates, optimizer warm-start, the same optimization arguments, same architecture and official evaluator. The rounded recipe rescales the five remaining shares proportionally. Intermediate save requests differ. The exact and repeat use the detailed schedule on two parents and the rounded run records 50/100/148. Evaluations use the stated model spec and checked checkpoint step.

| Physical parent | Recipe | Overall at 50 / 100 / 148 | Arithmetic at 50 / 100 / 148 | Node |
|---|---|---|---|---|
| FineMath25 80/20 | Exact s00 | 21.38 / 33.11 / **46.46** | 28.0 / 59.5 / **95.0** | g100n063 |
| FineMath25 80/20 | Exact s77 | 18.32 / 36.47 / **44.22** | 15.5 / 70.0 / **92.5** | g100n063 |
| FineMath25 80/20 | Rounded s16 | 14.71 / 15.86 / **16.30** | 1.5 / 2.0 / **0.5** | g100n053 |
| FineMath75 80/20 | Exact s00 | 19.11 / 26.79 / **40.21** | 19.5 / 38.0 / **69.0** | g100n068 |
| FineMath75 80/20 | Exact s77 | 24.49 / 37.64 / **44.40** | 53.5 / 72.5 / **82.5** | g100n061 |
| FineMath75 80/20 | Rounded s16 | 15.62 / 14.91 / **21.51** | 2.5 / 0.5 / **2.5** | g100n055 |

**Observed.** Divergence is already visible at the first shared rounded checkpoint, step 50. Both rounded finals had **zero empty extractions**. On FineMath25 80/20 the rounded model had **52.5% Python Math** versus **57.0%** for exact, while arithmetic lost **94.5 pp**. Mean metered tokens per item were **376.35 vs 139.83**. The same rounded SFT stream scores **48.7768** on FineMath25 90/10, so it remains capable of training a useful model. The same-node exact pair differs by **2.24 pp**, establishing that a change of physical node is unnecessary for score variability. [Anomaly figure](analysis/deep_pretraining_sft/figures/q03_anomaly.pdf) · [Full provenance and evaluator hashes](analysis/deep_pretraining_sft/tables/q03_execution_audit.csv)

### 7.2 CPU replay and verdict

The local caches match the archived SFT ledger fingerprints and tokenizer SHA-256. I also validated the caches against the local prepared train-file hashes and counting code digests. Replay reconstructed each source prefix, the full concatenated seed-42 permutation, eight rank strides and 148-step best-fit packing. At 66 intermediate/final source snapshots, input count, supervised count, occurrence count and packed content agree **exactly** with cluster records, as does global padding at each snapshot. Cached counts lack a per-row pre-cap truncation flag, so the replay leaves truncated-occurrence totals out of that validation. Real token tensors were hashed for the first four microbatches per rank.

| Count | Exact q03 | Rounded q03 | Comparison |
|---|---:|---:|---|
| Candidate occurrences | 441,956 | 441,965 | 441,947 common as a multiset |
| Candidate changes | 9 removed | 18 added | 27 total, **0.0061%** of the pool |
| Global position with same occurrence index | | | **1** aligned position |
| Global position with same source and prepared row ID | | | **608 / 441,956** |
| Packed rows with identical ordered conversation IDs | | | **1 / 75,776** |
| Rank microbatches with identical packed conversation IDs | | | **0 / 4,736** |
| First-step full input+target hashes identical | | | **0 / 32** |

MBPP gains **18 prefix occurrences in its final partial pass** without adding a distinct prepared MBPP example. The TinyGSM prefix shrinks. The integer change in total pool size changes the Fisher–Yates permutation and shifts the rank-local buffers, so exposures can match in aggregate while losses are computed on different examples from the first update. There is no model-driven shuffle in this path. Exact repeats with the archived data and execution configuration give the same deterministic stream and identical recorded exposure. [Replay script](analysis/deep_pretraining_sft/replay_sampling.py) · [Replay totals and SHA-256](analysis/deep_pretraining_sft/tables/q03_sampling_replay.json) · [Candidate counts](analysis/deep_pretraining_sft/tables/q03_candidate_pool.csv) · [Per-rank batch hashes](analysis/deep_pretraining_sft/tables/q03_rank_batch_hashes.csv)

| Explanation | Classification |
|---|---|
| Tiny proportion change globally rearranges training data | **Confirmed.** An implementation property of using one size-dependent permutation. It prevents attributing the difference to 0.00335 pp of MBPP in isolation. |
| Wrong parent identifier, benchmark settings, wrong row association, wrong final step, cap or update count | **Ruled out at the archive and replay level.** Parent lineage, evaluator spec, subset counts and archived exposure match. The collector did not create the discrepancy. |
| Different actual parent or optimizer payloads despite matching identifiers | **Unverified at tensor level.** Runner validates completion, eight ranks, file stamps and metadata. Need both jobs’ launch markers and full weight/shard hashes or a shared immutable completion manifest to check individual tensors. The SFT trainer warns and falls back if loading a shard returns nothing. |
| LR or schedule changed | **Ruled out at config level.** LR and accumulation schedules are identical. Save steps differ, and saving synchronizes workers, so timing or kernel execution effects remain plausible. Intermediate official evals run after training. |
| GPU collective/kernel differences | **Plausible contributor.** Same GPU model and software stack recorded. Actual algorithms, driver, topology and UUID mapping were stripped from this export. The exact same-node pair varies, and the rounded stream differs on any node. |
| Nonfinite loss, gradient spikes, hidden optimizer failure | **Untestable for full trajectories.** Nonfinite last-microbatch loss on a logging rank would ordinarily raise. Completion and exposure argue against gross stopping or an early abort. Per-rank loss/gradient traces and complete logs are absent. |
| All arithmetic failures caused by parser rejecting empty answers | **Ruled out** as the whole explanation. Both anomalous finals have zero empty extractions. Wrong numbers, incomplete chain, repetition or extracting the wrong span require raw generations to distinguish. |
| Shuffle change directly caused the whole score gap | **Plausible, unverified.** Replay verifies a large training-order intervention. A seed/order-controlled crossed comparison is needed to measure its contribution. |

[Runner’s checkpoint checks](../scripts/run_experiment.py#L379) · [Parent shard requirements](../scripts/experiment_checkpoints.py#L125) · [Final worker snapshot evaluation](../runs/final_campaign.py#L232)

## 8. Reproducibility and training variance

| Source | Confirmed controls and residual uncertainty |
|---|---|
| Raw selection, catalog preparation and tokenizer | Catalog hub adapters usually use explicit shuffle seed 42. Data preparation defaults to seed 1337 with ordered partition handling, seeded per-part pretraining shuffles and an overall SFT shuffle. Prepared JSONL and Parquet identities are frozen for like-for-like runs. Tokenizer is loaded from the fixed FineWeb-derived files. |
| PyTorch and initialization | Torch CPU and CUDA initialized with 42. New pretraining weights follow fixed normal/uniform/zero initializations. SFT initializes model structure/rotary caches then strictly loads pretrained parameters. Global Python/NumPy seeds are not set by the trainer. The training paths examined use local seeded RNGs or no randomness, with no dropout or asynchronous DataLoader workers found. |
| Data batching | SFT uses a deterministic shuffle and synchronous rank-strided fetching. Same exact q, order of aliases, data bytes, Python shuffle, world size and packing yield the same batches. Different rank count changes lane assignment and per-rank normalization. Pretraining uses sorted Parquets, deterministic row-group or row striding, and deterministic source-selection and packing ties. Dataset and scheduler changes alter realized p. Past fetched recipes retain fetched semantics. |
| Checkpoint and optimizer | Eight optimizer shards, inherited state, restored SFT LRs and scheduled Muon momentum. Loading state also restores group metadata beyond momenta. Checkpoints include weights, moments and some loop/data state, with no global RNG-state snapshot. Compensated pretraining rejects cursor resume because buffer and credits are missing. |
| Numerical execution | Final stack records eight A100-SXM4-80GB GPUs, PyTorch 2.9.1+cu128, CUDA 12.8 and NCCL 2.27.5 for all 891 jobs across 15 nodes. Default on A100 is bf16, FA3 Hopper path is unavailable there, no FP8 is requested. SDPA, compiled kernels, permitted TF32 and NCCL reduction order can affect arithmetic. Full deterministic algorithms are disabled. Node, driver, topology and kernel traces are needed to distinguish them. Older variance provenance explicitly records bf16, no FP8/FA3 and hardware inventory. |
| Official scoring | 638 fixed items, greedily decoded with one generation, fixed batch 256 and at most 512 new tokens. Argmax has no sampling RNG. Numerical near-ties can still flip on other hardware or batch shapes. Code tests run in subprocesses and can be affected by runtime load through timeouts. Stable ordering and comparable software help, with bitwise identity across GPU configurations unestablished. |

[Preparation order and splitting](../nanochat/datapipe.py#L279) · [Compute initialization](../nanochat/common.py#L210) · [Pretraining batching](../nanochat/dataloader.py#L39) · [Precision and attention](../nanochat/flash_attention.py#L47) · [Greedy scoring and timeouts](../scripts/evaluate.py#L45)

**Observed and inferred.** In the 44 final independent SFT pairs, RMS paired difference divided by √2 estimates single-run SD of **1.64 pp overall [1.36, 1.95]**, **4.08 arithmetic**, **2.69 GSM8K**, **2.83 Python Math**, **2.16 MBPP**. Exact q03 overall SD is **2.12**, and its arithmetic SD is **5.74**, higher than the other observed anchors. The largest exact repeat difference was **4.84 pp overall** and **18 arithmetic**. Only two of 44 pairs ran on the same recorded node, so the node effect is unidentified. Exposure equality makes different example counts an implausible explanation for these exact-repeat deltas. The estimate combines execution, evaluation and their interactions on these four anchors and fixed seeds. [Paired results](analysis/deep_pretraining_sft/tables/exact_sft_pairs.csv) · [Parent-bootstrap intervals](analysis/deep_pretraining_sft/tables/final_statistics.json)

**Historical checks.** The older 100 inference calls (five immutable model hashes × 20) reproduced all official saved outputs, including correctness, across their groups. This checks stored solver outputs, including normalized math answers, and cannot detect changes in unreleased raw generations. The 60 old SFT executions give **0.538 pp²** mean within-parent variance overall, while 15 full runs give **0.782 pp²**. The difference is **0.245 pp²** with resampling interval **[−0.254, 0.718]**. Arithmetic gives a negative subtraction (**−0.297 pp²**). These are estimates under exchangeability of the comparison groups and comparable noise, with the negative result retained as evidence of limited measurement precision and heterogeneous effects. The old Stage 1 exact SFT pairs give **1.285 pp²** across 44 pairs, with descriptive balanced **1.666** and low-GSM8K/MBPP **0.937**. The three old matched independent parent pairs, after subtracting averaged SFT noise under an across-q independence approximation, give **−0.071, −0.063 and +0.258 pp²**. A random intercept is a rough budgeting approximation, especially when variation of the matched q deltas within a parent pair is **1.22–1.64 pp**. Final same-parent variance is about **2.69 pp²**. The old **0.538** is a poor fixed noise assumption for these more responsive SFT recipes. [Recomputed historical variance](analysis/deep_pretraining_sft/tables/historical_variance_components.csv) · [Original Stage 1 parent confirmations](analysis/deep_pretraining_sft/tables/original_stage1_pretraining_pair_summary.csv) · [Identical-weight comparisons](analysis/deep_pretraining_sft/tables/historical_identical_weight_predictions.csv)

## 9. What the bare pretrained benchmarks measure

**Observed and code-derived.** The final worker explicitly evaluated the FineMath25 and FineMath75 80/20 base checkpoints at step 7246 using the same official chat interface as SFT. The prompt wraps a question in BOS, user delimiters and assistant-start, then requires a greedy completion respecting the chat stop markers. Pretraining learns next-token prediction on text packed as BOS documents. Its training objective does not supervise that conversation structure. The official solver normalizes math to a numeric #### answer after extraction, and strips code fences before tests.

| Parent | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Empty extraction, all 638 |
|---|---:|---:|---:|---:|---:|---:|
| FineMath25 80/20 | 1.80 | 4.50 | 2.72 | 0 | 0 | 3 |
| FineMath75 80/20 | 2.89 | 9.50 | 2.04 | 0 | 0 | 179 |

I rebuilt the exact official prompt token count using the archived tokenizer. The prompt mean is **44.1599** and the longest is **290** tokens, leaving room for 512 output tokens on every item. The maximum possible mean metered count is **556.1599**. Both parents reach it **exactly**, so no item stopped before the final metered step. This directly quantifies the failure to terminate early. It is distinct from a missing extraction, which explains few failures on FineMath25. Solver outputs would let us identify visible code and extraction failures. Full pre-extraction completions or token traces are needed to judge repetition, early correct reasoning followed by irrelevant text or a parser selecting the wrong span. Two bare parents cannot separate teaching new capabilities from exposing pretrained ones across the landscape. [Decode-limit verification](analysis/deep_pretraining_sft/tables/bare_pretraining_decode_limits.csv) · [Official chat rendering](../nanochat/inference.py#L45) · [Solver postprocessing](../solvers/default.py#L79)

## 10. MBPP Easy bottleneck

**Observed.** Of the 2,964 reconciled final SFT scores, **zero** reach 20% MBPP Easy. The highest is **19.78% = 18/91** in filtered Stage 1 and overnight. The final exploration’s MBPP specialist scored **18.68% = 17/91** on FineMath75 80/20 (final-finemath-75-0-80-20-s69), with **23.70 overall**. Higher CodeParrot share and higher MBPP SFT share alone do not guarantee better performance. The top overall model gets 6/91 and the runner-up 12/91. One additional MBPP item moves its subscore **1.10 pp**. [Maximum MBPP by cohort](analysis/deep_pretraining_sft/tables/mbpp_max_by_cohort.csv)

**Observed, older cohort only.** Git ref origin/arthur_variance has 160 prediction files. I recomputed official counts and statically parsed extracted programs. In the 60 independent SFT runs, of 5,460 MBPP item-run evaluations, **212 passed, 795 had Python syntax errors, 32 lacked an identifiable expected top-level function, one had no top-level function, and 4,420 were parseable with an expected definition but still failed**. The 100 fixed-weight evals add 9,100 repeated item-runs with 360 passes, 1,120 syntax failures, 120 missing expected definitions and 7,500 unresolved parseable failures. Those 100 runs include identical generations, so these counts describe repetition rather than 9,100 independent mistakes. The AST check identifies the expected name from assertion text when available and can flag valid alternative constructions. It does not certify the signature or execute any generated programs. [Historical MBPP diagnostic counts](analysis/deep_pretraining_sft/tables/historical_MBPP_static_summary.csv)

**Open.** For the finalist models there are aggregate counts and hashes, with no local per-item code. The older evidence argues against treating malformed responses as the sole bottleneck. Runtime errors, wrong function signatures, incorrect results, edge-case failures, timeouts and incorrect algorithms remain within the large parseable category. For best overall, runner-up, best MBPP, pure MBPP, pure SmolTalk, CodeParrot-heavy, pure FineMath and both collapses, the case table gives tags and paths. For error attribution, collect the predictions, matching evaluation, solver/checkpoint provenance and, if already available, generation termination information and code-test exit/timeout diagnostics for the same item IDs. Official outputs.jsonl contains postprocessed solver outputs. Fence and generation-truncation diagnoses may require pre-extraction completions too. Any separate diagnostic grading belongs outside the official score. [Requested case files](analysis/deep_pretraining_sft/tables/case_artifact_requests.csv) · [Official extraction and subprocess score](../tasks/eval_suite.py#L140)

## 11. SFT duration and budget allocation

**Observed.** On the same 440 trajectories, all four means improve into the final stage, with gains getting smaller after step 100. From 100→148, **366/440** improve overall. Among all 444 trajectories, **101** have an earlier score above final. By subset, that occurs 198 times in arithmetic, 135 in GSM8K, 82 in Python Math and 144 in MBPP. Among the 11 zero-MBPP runs, earlier checkpoints beat final in **8/11 arithmetic** trajectories and **2/11 overall**, yet arithmetic still increases in the cohort mean (**35.27→36.86→40.86**). The 50% dose has two early arithmetic peaks and zero early overall peaks, with the same three checkpoint slots. These observations support some low-MBPP arithmetic deterioration on specific parents, while the mean and most overall trajectories favor training to step 148. Both leaders gain more than five overall points between steps 100 and 148. The highest earlier score is 46.17 at step 125 for final-finemath-25-0-80-20-s13, which finishes at 45.27. [Curves by parent and benchmark](analysis/deep_pretraining_sft/tables/curves_by_parent.csv) · [Peak counts](analysis/deep_pretraining_sft/tables/observed_peaks_by_recipe.csv)

| Shared trajectory mean | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|
| Step 50 | 29.23 | 14.88 | 26.69 | 5.03 |
| Step 100 | 35.36 | 20.42 | 34.83 | 5.58 |
| Step 148 | 38.83 | 23.68 | 38.31 | 6.65 |

**Observed matched-exposure approximation.** The three requested cells have about the same **non-MBPP** target exposure, with very different MBPP exposure and optimization history. This does not equate exact examples, each individual source’s counts, total compute or gradient weight.

| Recipe / step | Non-MBPP content (M) | Non-MBPP supervised targets (M) | MBPP targets (M) | Overall | Arithmetic |
|---|---:|---:|---:|---:|---:|
| 0% / 50 | 25.31 | 15.67 | 0 | 21.83 | 35.27 |
| 50% / 100 | 25.60 | 15.85 | 15.55 | 38.46 | 68.41 |
| Exact q03 / 148 | 25.61 | 15.84 | 30.44 | 43.71 | 85.41 |

At nearly fixed non-MBPP supervised exposure, adding MBPP along with more updates is still associated with a large improvement. That makes *less non-MBPP token exposure alone* an incomplete account. More updates, different order, effective LR/momentum and joint exposure remain alternative causes. Every intermediate uses the 148-step schedule. SFT’s LR progress follows the prefetched counter, with an initial scale of 0.8, no warmup and a linear decay to zero during the last half. Muon momentum follows update count. A real shorter run would warm down earlier and target a different candidate-pool size, and a longer run would change those choices again. [Checkpoint exposure and means](analysis/deep_pretraining_sft/tables/curve_means.csv) · [Step schedule](../scripts/chat_sft.py#L378)

**Code-derived budget.** At d12, one update costs **4.05721 × 10¹⁴ FLOPs**, using the archived planner rate 773,851,824 FLOPs/position. With the same batch size and the strict total cap, the approximate allocations are as follows.

| PT/SFT split | Pretraining updates | SFT updates | Tail LR multiplier on original schedule at the proposed last PT update |
|---|---:|---:|---:|
| 98/2 | 7,246 | 148 | 0.0502 |
| 97/3 | 7,172 | 222 | 0.0651 |
| 95/5 | 7,024 | 370 | 0.0950 |
| 90/10 | 6,654 | 740 | 0.1696 |
| 85/15 | 6,285 | 1,109 | 0.2440 |

The final 7,246-step parent leaves room for 148 SFT updates. No proposed alternative endpoint coincides with the 1,000-step save cadence recorded for the reference final pretraining recipe. The archive contains no matching earlier weight plus eight-optimizer payloads for these endpoints. At a compatible earlier checkpoint, SFT could technically warm-start from those shards and inherit the actual cost. That would test an **early stop on the 98/2 pretraining schedule**, with higher terminal LR, different cumulative decay and different optimizer moments than a schedule planned for the new horizon. Capped resume is explicitly unsupported. A scientifically budget-matched comparison calls for new scratch-trained parents with the corresponding horizons. [Budget calculation](analysis/deep_pretraining_sft/tables/budget_same_architecture.csv) · [Official planner](../scripts/plan_budget.py) · [Pretraining optimizer schedules](../scripts/base_train.py#L408)

## 12. Statistical model checks

Balanced two-way sums of squares on 11 × 40 cells, expressed as percent of variance within the selected design, give the following split.

| Benchmark | Physical parent main effect | SFT recipe main effect | Parent × SFT interaction plus execution/eval noise |
|---|---:|---:|---:|
| Overall | 1.52% | 90.54% | 7.94% |
| Arithmetic | 4.42% | 74.20% | 21.38% |
| GSM8K Easy | 1.10% | 91.91% | 6.99% |
| Python Math | 0.11% | 98.90% | 0.99% |
| MBPP Easy | 5.08% | 72.56% | 22.36% |

**Inferred.** The overall residual variance is **12.15 pp²**, compared with about **2.69 pp²** exact-repeat variance on four selected anchors. That comparison leaves room for consequential interactions, particularly arithmetic and MBPP, with heterogeneous noise and strong selection. Subtracting the anchor estimate from all 440 residuals would require a constant noise model the data do not establish. Restricting parents to a compact pretraining family and q to deliberately extreme settings also inflates the relative importance of q. This is a fixed-panel decomposition and the parent term contains physical-parent differences, including repeated data exposure.

I compared a regularized nonlinear dose-only curve (quartic in rescaled MBPP share), an additive extension with a FineMath25 indicator and independent CodeParrot/FineWeb coordinates, and a model allowing those p coordinates to interact with linear and quadratic dose terms. Leave-one-**physical-parent**-out overall RMSE is **6.65 / 6.75 / 6.75 pp**, and **6.11 / 6.22 / 6.26 pp** within the seven comparable parents. For arithmetic across all 11 it is **22.18 / 22.60 / 22.52 pp**. The interaction model has slightly better MAE across all parents for overall (**4.60 vs 4.65** additive), with no corresponding RMSE improvement or stable restricted-panel improvement. Models use fixed regularization and are evaluated on each benchmark separately. These comparisons test predictive value within the measured dose support. The earlier adaptive Task C fit also found poor empirical coverage on held-out groups. Current evidence favors shrinkage plus explicit heteroscedasticity sensitivity over confident parent-specific optimization from p alone. [Recomputed statistics and uncertainty](analysis/deep_pretraining_sft/tables/final_statistics.json) · [Grouped predictions](analysis/deep_pretraining_sft/tables/dose_grouped_cv_predictions.csv) · [Adaptive model review](../results/adaptive_mixture_round1/README.md)

## 13. Scientific conclusions

1. **The broad optimum holds at this resolution.** It survives exact shared-SFT matching, equal numbers of searched q and top-five averaging. Recipe ranks still depend on the objective, and one independently trained parent per p prevents strong claims about the smoothness of the expected landscape.
2. **SFT specialization is established.** Compensation and complementarity are plausible mechanisms whose distinguishing predictions need paired pre-SFT diagnostics. The controlled dose evidence supports roughly 40–67% MBPP as a promising region for these q03 backgrounds, with weak evidence of a lower preferred dose as CodeParrot rises.
3. **The arithmetic gain travels with the MBPP substitution.** It appears on all 11 parents at 50% and persists in a useful comparison at similar non-MBPP token exposure. Repetition, dilution and transfer remain distinct hypotheses. Pure MBPP and replacement controls rule out simple single-source explanations.
4. **The near-identical recipes produce different training streams by design.** Replaying the data rules out a numerically tiny change to an otherwise fixed batch sequence. It verifies a design confound without identifying the causal contribution to the collapse.
5. **Current MBPP bottleneck is unresolved for the finalists.** Historical predictions show many failures even after extraction yields a parseable expected function. Better Python problem solving and evaluation-specific response behavior remain both relevant.

## 14. Missing evidence and exact recovery requests

- **Finalist, pure-source and anomaly outputs.** Obtain the outputs.jsonl and evaluation.json paths in the case table (cluster root /vast/alili/cs433-final-20261216/executions/). Bare directories are baseline-finemath-25-0-80-20 and baseline-finemath-75-0-80-20. For matched trajectories fetch eval-050, eval-100 and any other saved eval folder alongside the final files. Use hashes from the export to check identity. Actual raw pre-extraction generations may be unavailable.
- **Anomaly training logs.** Fetch train.log, commands.json, results.json, checkpoint_meta.json, sft_domain_losses.json and matching Slurm stdout per tagged job. Include runner_007246.json and SHA-256 for the corresponding base weights and eight rank optimizer files. For both 80/20 anomaly parents the final job IDs and paths are in the audit table. Gather gpu_inventory, gpu_topology, driver and rank mappings from the unfiltered records, plus any per-rank loss and NaN/Inf or communication diagnostics already recorded.
- **Pretraining text.** Mount or sample the exact train shards for finemath_joint64, overnight_finemath_25, overnight_finemath_75, codeparrot_joint10 and prepared CodeParrot filter comparators. Manifests and rank capacities are archived. Text, original scores and sampled document hashes would support an educational-content comparison with fixed criteria.
- **Independent parents and SFT loss.** Comparable checkpoints from more p repetitions, alternate sampling streams, and MBPP-specific trained and held-out losses are unavailable. Protected finalist metadata exist. The available evidence ends before a packaged-submission reevaluation. [Case paths](analysis/deep_pretraining_sft/tables/case_artifact_requests.csv) · [Checkpoint/evaluator identities](analysis/deep_pretraining_sft/tables/q03_execution_audit.csv) · [Final archive](../results/final_sft_exploration/README.md)

## 15. Prioritized future experiments

1. **Recover and inspect existing evidence first.** Compare same questions on both finalists, both rounded collapses, their exact counterparts and bare parents. Classify answer extraction, generation length and code-test outcomes before spending training compute. Reevaluate the delivered packaging once per finalist for reproducibility.
2. **Separate order variation from nominal dose.** On the 80/20 collapse parent and the 90/10 winner, run a small blocked factorial of exact versus rounded pool and two deterministic order realizations, preserving an identical ordering of their common occurrence IDs across recipes where possible. Record first-batch hashes, cumulative source counts, losses and the same checkpoints at 50/100/148. A few exact independent repeats of the best rounded and 40%–50% recipes are higher value than another fine decimal sweep.
3. **Discriminate MBPP mechanisms.** Compare two matched non-MBPP-exposure trajectories with MBPP versus a defined donor substitute, and record truly held-out MBPP loss, source-weighted train loss and arithmetic terminal behavior. Use common order for shared examples. Use diagnostics on the existing validation set through the official evaluator and keep any pre-extraction diagnostic scoring separate.
4. **Run one matched budget alternative before four.** Compare predeclared 98/2 and **95/5** on the same p, architecture, approved datasets, seed/blocking and a fixed robust q such as the 50% sweep recipe. The existing 98/2 reference can be included with complete provenance. One new scratch parent and a few independent SFT executions at 95/5 give a first controlled direction. If meaningful, add a second independently trained parent at each split and repeat on a contrasting p. 97/3 then tests local curvature, or 90/10 tests a larger change. Begin with 85/15 only if longer SFT remains promising under that staged comparison.
5. **Confirm broad p and transfer with a small crossed panel.** Reuse the current pure FineMath25, 85/15 and 60/40 parents and predeclare a common 40%–50% mixture, exact q03 and a MetaMath-heavy anchor. Use a few independent SFT repetitions per parent-recipe cell. New independently pretrained parents at the strongest two p values are needed before claiming an expected pretraining advantage smaller than roughly a few benchmark points. Prefer simple paired comparisons on the same parent during screening and independent parents for confirmation.

The investigation used archived computations and a local CPU data replay. The scripts do not import a trainer, start a model training process, modify production code, download datasets or submit cluster jobs. [Reproduction](analysis/deep_pretraining_sft/README.md)
