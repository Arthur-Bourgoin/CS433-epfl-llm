# Final SFT exploration and checkpoint selection

**EPFL CS-433 project · December 16, 2026**  
**Evidence snapshot** `93116d6` on `final-sft-exploration`. The previous overnight campaign is archived at `a8cac55`.

The goal is to select a language model trained from scratch under **3 × 10¹⁸ FLOPs**. These are scores on the **released validation suite**, out of 100. Overall gives equal weight to arithmetic, GSM8K Easy, Python Math, and MBPP Easy. Pretraining shares `p` are ordered **FineWeb / FineMath / CodeParrot**. SFT content-token shares `q` are ordered **GSM8K / TinyGSM / MetaMathQA / MBPP / Magicoder filtered / SmolTalk filtered**.

## 1. Findings at a glance

- **48.7768** is the highest observed validation score, **+2.37 points** over the previous best of 46.4105. A second protected checkpoint scored **48.7695**, just **0.0073 points** behind, with substantially stronger Python Math and MBPP scores. The live decision is which checkpoint to submit, with uncertainty about hidden-test performance.
- **The MBPP sweep changed arithmetic much more than general Python.** Across the 11 physical parents, **50% MBPP** had the strongest mean among the 13 sweep doses, **44.03 overall**, versus **31.96** at 0%. The exact historical q03 at **66.3066%** was also strong across parents. The separate **66.3100%** sweep point produced the winner and had much larger variability.
- **The later SFT steps were useful.** Among the same 440 shared-panel runs, mean overall rose **18.96 → 24.05 → 26.87** at steps 50, 100, and 148. Both leaders still gained more than five points from 100 to 148. Some individual runs peaked earlier. The experiment leaves the optimal pretraining/SFT budget split open.

## 2. What actually ran

| Item | Completed |
|---|---:|
| New pretrained parents | 6 |
| Reused physical parents | 5 |
| Final SFT runs | 891, with 81 per parent and 279 distinct canonical q |
| Official checkpoint evaluations | 1,871, including 891 final, 978 intermediate, and 2 bare pretrained baselines |
| SFT or scheduled evaluation failures in the completed design | 0 |

The first setup job failed an assertion while generating local candidates. A second setup produced the accepted 891-run design. The archived training/evaluation jobs completed. The execution window ran approximately **15:36–21:04 CET**. Mean runner duration was about **42.1 minutes** for a new parent and **3 minutes 19 seconds** for an SFT run through its final evaluation and loss probes. Extra snapshot evaluation happened after the training runner finished. [Execution status](../results/final_sft_exploration/state.json) · [Initial setup log](../results/final_sft_exploration/logs/setup-220950.log)

The six new p points were **0/90/10, 0/85/15, 0/75/25, 0/70/30, 5/95/0, and 5/75/20**. They used FineMath25, the native threshold **≥4.21875**, with FineWeb-Edu ≥2 when active and the reference unfiltered CodeParrot. The five existing parents retained their exact original builds. The recipe used d12, context 1,024, capped crop compensation, the official tokenizer, **7,246 pretraining updates**, warm-started SFT optimizer state, **148 SFT updates**, and seed **42**. All scored final lineages record **2.999903 × 10¹⁸ training FLOPs**. The round's incremental training cost was **7.114 × 10¹⁹ FLOPs**. Evaluation cost was **5.296 × 10¹⁶ FLOPs**, recorded separately. [Design](../results/final_sft_exploration/design.json) · [Compute summary](../results/final_sft_exploration/analysis_summary.json)

The **40 shared q** were eight historical anchors, 13 sweep doses, and 19 global candidates. The 41 remaining executions per parent included 17 additional global candidates, eight local candidates, eight interpolations, four replacements, and four exact repeats. The 13-dose sweep accounts for **81** rather than 80 runs. The exact historical q03 and the rounded 66.31% sweep point were both included. There were 66 tasks with an archived earlier final score, rerun for curves or confirmation. The archive records empirical selection through the fixed design. The conditional 95/5, 90/10, 99/1, and 99.5/0.5 allocations were unexecuted.

I verified all **104 archived file hashes**, reconciled the final observations to the 1,871 evaluation records, and checked the four subset counts, overall averaging, official solver configuration, exact parent IDs, and budget. Against the official starter, protected files match. The new core code passes a list of extra save steps to the SFT trainer. The evaluator reads those checkpoints after the run. The individual prediction files and model weights remain on the cluster. [Final archive](../results/final_sft_exploration/README.md) · [Checksums](../results/final_sft_exploration/ARCHIVE_SHA256SUMS.json)

## 3. Leading checkpoints and practical submission choice

All rows below use **FineMath25** and are scored at step 148.

| Tag | p (%) | Requested MBPP in SFT | Overall | Arithmetic | GSM8K | Python Math | MBPP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `final-fm25-0-90-10-s16` | 0/90/10 | 66.3100% | **48.7768** | 93.50 | 34.01 | 61.00 | 6.59 |
| `final-finemath-25-0-60-40-s13` | 0/60/40 | 40.00% | **48.7695** | 85.00 | 27.89 | 69.00 | 13.19 |
| `final-fm25-0-85-15-s13` | 0/85/15 | 40.00% | 48.2259 | 89.50 | 34.01 | 59.50 | 9.89 |
| `final-fm25-0-85-15-s77` | 0/85/15 | 66.3066% | 48.2098 | 94.00 | 25.85 | 62.00 | 10.99 |
| `final-fm25-0-75-25-s42` | 0/75/25 | 66.8066% | 47.8435 | 92.00 | 21.09 | 64.00 | 14.29 |

The highest-scoring q was approximately **1.4494 / 17.8400 / 0.000002 / 66.3100 / 14.3776 / 0.0230%**. The runner-up used **2.5813 / 31.7720 / 0.000004 / 40.0000 / 25.6057 / 0.0409%**. Their protected artifact folders have the corresponding tags under `/vast/alili/cs433-final-20261216/protected/`. The winning weights file is `model_000148.pt`. The archive records the protected payloads and their checksums. An independent reevaluation of either **packaged submission** is still unverified in this snapshot. [Winner metadata](../results/final_sft_exploration/protected/final-fm25-0-90-10-s16/provenance.json) · [Runner-up metadata](../results/final_sft_exploration/protected/final-finemath-25-0-60-40-s13/provenance.json)

Twelve new runs exceeded the previous 46.4105 record. The leader and runner-up are effectively tied on this validation suite, with different strengths. The leader solved **187/200 arithmetic problems** and **6/91 MBPP problems**. The runner-up solved **170/200 arithmetic** and **12/91 MBPP**. I would prioritize packaging and officially reevaluating these checkpoints over a fresh search. Both use the native FineMath25 filter and zero FineWeb pretraining share, so reproducing their training requires FineMath native scores and the reference CodeParrot build. The standard tokenizer still uses unfiltered FineWeb.

## 4. Pretraining comparison at fixed SFT mixtures

The final column is a selected maximum among 81 runs. The shared-panel mean compares the **same 40 q** on every parent and includes deliberately weak exploratory q.

| Parent and p (%) | FineMath build | Mean over shared 40 q | Best final |
|---|---|---:|---:|
| 0/85/15 | 25 | 28.56 | 48.23 |
| 0/100/0 | 25 | 28.51 | 45.88 |
| 0/90/10 | 25 | 28.28 | **48.78** |
| 0/70/30 | 25 | 27.87 | 46.76 |
| 0/60/40 | 25 | 27.59 | 48.77 |
| 5/75/20 | 25 | 27.49 | 45.03 |
| 0/75/25 | 25 | 27.15 | 47.84 |
| 5/95/0 | 25 | 25.86 | 45.92 |
| 0/80/20 | 25 | 25.32 | 47.13 |
| 5/95/0 | Reference | 25.12 | 45.04 |
| 0/80/20 | 75 | 23.77 | 46.23 |

**FineWeb effects varied by background mix.** Under FineMath25, replacing five points of FineMath with FineWeb moved the shared mean **−2.65** from `0/100/0` to `5/95/0` with 10/40 wins, and **+2.16** from `0/80/20` to `5/75/20` with 19/40 wins. The latter median was **−0.20**, so the average reflects several large gains. At fixed `0/80/20`, FineMath25 beat FineMath75 by **+1.55 mean points**, with **27/40 wins**, driven mainly by arithmetic. Each of these contrasts uses one physical parent per recipe. The comparisons are descriptive across q, with parent-level variance still entangled with the mixture or filter effect. [Per-parent maxima](../results/final_sft_exploration/best_by_parent.csv) · [Full final scores](../results/final_sft_exploration/scores_final.csv)

## 5. Controlled MBPP dose response and reproducibility

For each dose, the other five SFT shares retain the same relative proportions as the non-MBPP component of historical q03. Each row averages the final score on **11 physical parents**. The parents differ in p and sometimes in dataset builds, so use the paired comparisons as evidence across the tested parents.

| Requested MBPP | Overall | Arithmetic | GSM8K | Python Math | MBPP |
|---:|---:|---:|---:|---:|---:|
| 0% | 31.96 | 40.86 | 21.09 | 60.68 | 5.19 |
| 5% | 32.72 | 38.41 | 22.14 | 61.23 | 9.09 |
| 10% | 35.39 | 46.55 | 23.69 | 62.95 | 8.39 |
| 20% | 38.43 | 60.95 | 24.49 | 59.00 | 9.29 |
| 30% | 39.35 | 62.50 | 28.45 | 57.95 | 8.49 |
| 40% | 42.26 | 70.86 | 29.69 | 59.18 | 9.29 |
| **50%** | **44.03** | **80.68** | 28.70 | 58.14 | 8.59 |
| 60% | 41.85 | 76.86 | 24.43 | 58.50 | 7.59 |
| 66.3100% (rounded dose) | 38.04 | 65.50 | 21.34 | 56.73 | 8.59 |
| 70% | 39.02 | 74.23 | 20.04 | 54.64 | 7.19 |
| 80% | 38.38 | 72.45 | 19.11 | 55.55 | 6.39 |
| 90% | 31.81 | 60.68 | 13.42 | 47.45 | 5.69 |
| 100% | 0.84 | 0.59 | 0.68 | 0.00 | 2.10 |
| 66.3066% (exact q03), first execution | 43.71 | 85.41 | 24.92 | 56.50 | 7.99 |
| 66.3066% (exact q03), same-parent repeat | 44.61 | 87.41 | 24.92 | 57.91 | 8.19 |

Going from 0% to 50% improved **all 11 paired parents**, by **+12.07 points overall** and **+39.82 in arithmetic** on average. The mean MBPP subscore rose only **3.40 points**, while Python Math declined **2.55**. All 11 outcomes at 50% fell between **40.10 and 47.13 overall**. Compared with the average of both exact q03 executions per parent, the 50% dose averaged **0.13 points lower** and won on **6 of 11**. This supports a promising range, with limited evidence for a precise optimum.

The winner's 66.3100% dose differs from exact q03 by only **0.00335 percentage points in requested MBPP content**. On the same FineMath25 `0/80/20` parent, those two recipes scored **16.30 vs 46.46**. Arithmetic was **0.5 vs 95.0**, with **zero missing or empty answer extractions** in both final evaluations. Their realized MBPP content shares were **66.292% vs 66.269%**, and the jobs ran on different nodes. This shows sensitivity, with both a small input change and execution variability as possible contributors. It gives little basis for tuning MBPP to the fifth decimal place. The rounded dose ranges from **16.30 to 48.78** across parents.

The **44 exact SFT-repeat pairs** give a typical same-parent SD of about **1.64 points** when estimated as RMS paired difference divided by √2. The exact q03 pairs give **2.12 points**. The largest exact repeat difference was **4.84**. These estimates describe the four chosen recipes on the tested parents at fixed seed 42. The top-two gap of **0.0073** is tiny by either estimate. [Sweep rows](../results/final_sft_exploration/mbpp_sweep.csv) · [Full observations and realized exposure](../results/final_sft_exploration/observations.json)

### What the sweep says about the MBPP hypothesis

The test demonstrates that **replacing part of the q03 background mix with MBPP changes arithmetic and overall accuracy**. Whether this works through memorization, less exposure to the other sources, output behavior, or genuine transfer remains unresolved. The winning run consumed about **704 conversation-equivalent passes** over the 446 prepared MBPP conversations, with **66.29% realized content** and **65.80% of supervised targets** from MBPP. Conversation repetition alone does not measure the gradient contribution or memorization.

The four full-MBPP replacement controls averaged **31.17** when replacing it with TinyGSM, **34.11** with MetaMathQA, **25.76** with Magicoder, and **22.86** with SmolTalk. SmolTalk replacement raised MBPP to **11.89** on average while arithmetic fell to **16.64**. Pure MBPP SFT was weak on every parent, with **0.84 mean overall** and **2.10 MBPP**. These comparisons support an interaction with the background mixture. They change both training content and exposure. Per-problem outputs and per-source gradient evidence are needed to distinguish the mechanisms.

## 6. SFT learning curves and the budget split

The regular curves cover the same **440 runs** at each of the three checkpoints. Four extra repeated anchor runs bring the number with intermediate evaluations to **444**. Two physical parents at `0/80/20`, one with FineMath75 and one with FineMath25, have detailed curves for seven distinct recipes and two repeated anchors each. Step 0 was evaluated once per physical parent. Every SFT intermediate belongs to the **same 148-step schedule** as its final checkpoint.

| Run or cohort | Step 50 | Step 100 | Step 148 |
|---|---:|---:|---:|
| Shared 440, mean overall | 18.96 | 24.05 | 26.87 |
| Shared 440, mean arithmetic | 29.23 | 35.37 | 38.83 |
| Controlled 0% MBPP, mean overall | 21.83 | 28.51 | 31.96 |
| Controlled 50% MBPP, mean overall | 33.88 | 38.46 | 44.03 |
| Winner, overall | 34.14 | 42.81 | 48.78 |
| Runner-up, overall | 37.14 | 43.32 | 48.77 |

**366 of the 440 shared runs improved overall from step 100 to step 148.** Among the 444 runs with any earlier score, **101** had an earlier measured score strictly higher than their own final score. The best earlier checkpoint was **46.17** at step **125**, for `final-finemath-25-0-80-20-s13` with 40% MBPP. That run finished at **45.27**. On the FineMath75 parent, another 40%-MBPP run peaked at **41.85 at step 75** and fell to **34.27** by step 148, mainly through a drop in arithmetic. The same 40% recipe on the FineMath25 parent improved into late SFT.

The averaged curves give **limited support for a general “low MBPP peaks early” explanation**. In the 0%-MBPP sweep the mean arithmetic score improved **35.27 → 36.86 → 40.86** at steps 50, 100 and 148. Some doses and parents do lose arithmetic after an early peak, including moderate-MBPP mixtures. The two official bare-parent baselines were only **1.80 and 2.89 overall**, with arithmetic **4.5 and 9.5**. These scores also reflect prompt following and answer formatting before SFT. The archive contains aggregate extraction counts and evaluator-reported token counts, so it only partially identifies the role of formatting.

The result favors retaining the **148-step checkpoint for the submitted recipe**. A future longer-SFT trial would need a new budget-matched pretraining/SFT recipe. A 50-, 100-, or 125-step checkpoint from today's schedule cannot answer that comparison on its own. [Checkpoint curves](../results/final_sft_exploration/learning_curves.csv) · [Step-zero baselines](../results/final_sft_exploration/parent_baselines.csv)

## 7. File handoff for ChatGPT Web

Start with this report and the three files below. The files are under `results/final_sft_exploration/` on `final-sft-exploration`, commit `93116d6`.

| Upload file | What it contains |
|---|---|
| [scores_final.csv](../results/final_sft_exploration/scores_final.csv) | All 891 final scores with p, q, parent, category, source aliases, and all four subscores. |
| [learning_curves.csv](../results/final_sft_exploration/learning_curves.csv) | The 1,869 SFT checkpoint evaluations, including the final points. It identifies each run and step, so comparisons can match the same run over time. |
| [mbpp_sweep.csv](../results/final_sft_exploration/mbpp_sweep.csv) | The 13 specified MBPP doses across the 11 parents at the measured steps. Exact historical q03 is in the main scores and curves under slots 0 and 77. |

Add [parent_baselines.csv](../results/final_sft_exploration/parent_baselines.csv) for the two step-zero scores. Add [design.json](../results/final_sft_exploration/design.json) for exact identities and the shared panel. Add [observations.json](../results/final_sft_exploration/observations.json) if you need token exposure by source, with [audit-export.json](../results/final_sft_exploration/audit-export.json) reserved for a deeper provenance audit. The [overnight campaign report](OVERNIGHT_CAMPAIGN_WEB_REPORT.md) provides the prior 46.41 context.
