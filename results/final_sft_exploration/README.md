# Final global SFT exploration — completed

**6 new pretrained parents + 5 reused parents; 891/891 SFT runs completed; zero failed runs.**
**891 final + 978 intermediate + 2 baseline = 1,871 complete official evaluations.**

All score rows have 638 benchmark predictions, matching subset counts/scores and within-budget ledgers checked during export. The controller reached `finished`.

## Best final checkpoints

| Rank | Overall % | Parent | FW / FM / CP (%) | MBPP SFT % | Arithmetic % | GSM8K Easy % | Python Math % | MBPP Easy % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | 48.7768 | fm25-0-90-10 | 0 / 90 / 10 | 66.3100 | 93.50 | 34.01 | 61.00 | 6.59 |
| 2 | 48.7695 | finemath-25-0-60-40 | 0 / 60 / 40 | 40.0000 | 85.00 | 27.89 | 69.00 | 13.19 |
| 3 | 48.2259 | fm25-0-85-15 | 0 / 85 / 15 | 40.0000 | 89.50 | 34.01 | 59.50 | 9.89 |
| 4 | 48.2098 | fm25-0-85-15 | 0 / 85 / 15 | 66.3066 | 94.00 | 25.85 | 62.00 | 10.99 |
| 5 | 47.8435 | fm25-0-75-25 | 0 / 75 / 25 | 66.8066 | 92.00 | 21.09 | 64.00 | 14.29 |
| 6 | 47.1270 | finemath-25-0-80-20 | 0 / 80 / 20 | 50.0000 | 95.00 | 30.61 | 58.50 | 4.40 |
| 7 | 46.9453 | finemath-25-0-60-40 | 0 / 60 / 40 | 66.3066 | 88.50 | 24.49 | 66.00 | 8.79 |
| 8 | 46.7550 | fm25-0-70-30 | 0 / 70 / 30 | 60.0000 | 88.00 | 29.93 | 57.00 | 12.09 |
| 9 | 46.6909 | fm25-0-90-10 | 0 / 90 / 10 | 66.3066 | 95.00 | 25.17 | 60.00 | 6.59 |
| 10 | 46.6662 | fm25-0-85-15 | 0 / 85 / 15 | 60.0000 | 91.50 | 28.57 | 60.00 | 6.59 |

Winner: `final-fm25-0-90-10-s16`, **48.7768%**; its protected checkpoint is under `/vast/alili/cs433-final-20261216/protected/final-fm25-0-90-10-s16/model_000148.pt`.
The top two differ by less than 0.01 percentage point; this is an observed validation ranking, not evidence of a reproducible recipe advantage.

## Design and preservation of the recipe

- New parents use FineWeb raw score ≥2, FineMath native score ≥4.21875, unfiltered CodeParrot. Exact alias/fingerprint and file stamps are in `design.json`.
- Six new p: 0/90/10, 0/85/15, 0/75/25, 0/70/30, 5/95/0, 5/75/20. Existing parents retain their exact original data and checkpoint identities.
- Same architecture, tokenizer, 7,246-step pretraining, 148-step SFT, optimizer warm-start, seed 42, calibrated content mixture and capped crop-compensated pretraining.
- 81 executions per parent: 8 strong, 8 local, 13 explicit MBPP sweep points, 8 interpolations, 36 global, 4 replacement/ablation controls and 4 repeats. The 13-point requested sweep makes 81 rather than the nominal 80.
- First 40 recipes are shared. The historical q03 is preserved exactly and is distinct from the rounded 0.6631 MBPP sweep point. Global candidates cover the simplex; pure SmolTalk excluded from new maximin selections.
- Previously evaluated mixtures were rerun when needed for the new learning curves, explicitly labeled in `design.json`; no new pretraining was duplicated.
- Only snapshot selection was added to `chat_sft.py` and passed through the runner. Intermediate evaluation runs after the 148-step training finishes, in separate read-only evaluator processes. Official solver/protocol unchanged.
- Two physical parents have the detailed seven-recipe panel at 0/10/20/35/50/75/100/125/148. Step 0 is measured once per parent. All first-40 SFTs receive at least 50/100/148.

## Learning-curve evidence

444 runs have intermediate measurements; **101** have an earlier observed score strictly above their final score. This is descriptive within-run selection, not a significance test.
Best intermediate: **46.1706%**, `final-finemath-25-0-80-20-s13`, step 125.
The global final maximum exceeds the global intermediate maximum, but mixtures can have different trajectories. An intermediate from a 148-step schedule does not establish the result of a standalone shorter schedule.
No conditional 95/5, 90/10, 99/1 or 99.5/0.5 budget allocation experiment was launched in this campaign.

## Archive and reproduction

- `scores_final.csv`: all 891 final scores, exact p/q, source aliases and per-benchmark results.
- `learning_curves.csv`: all 1,869 SFT checkpoint evaluations; `parent_baselines.csv`: the two base checkpoints.
- `mbpp_sweep.csv`: exact controlled dose-response data; `best_by_parent.csv`: final checkpoint winners by parent.
- `audit-export.json`: configs, optimizer/checkpoint provenance, compute ledgers, exposure, calibration, domain losses, intermediate metadata, and SHA256 hashes of evaluation/prediction artifacts.
- `observations.json`, `state.json`, `design.json`, `summary.json`: original cluster exports. `analysis_summary.json` is the independently checked archive summary.
- `protected/`: protected-candidate metadata and checksums. Weights and optimizer tensors remain on the cluster; per-attempt logs and all per-problem outputs remain under `/vast/alili/cs433-final-20261216/executions/`.
- Intermediate retention keeps the best intermediate and final checkpoint per run; metadata and evaluation artifacts persist for removed intermediate payloads.
- Selection compute for archived dataset classifiers is separate from the 3e18 training budget. Incremental study training and evaluation FLOPs are reported separately in `analysis_summary.json`.
- Completed launch/validation logs are in `logs/`. No failed score is replaced by zero.

Rebuild and verify: `python runs/report_final_campaign.py`.
