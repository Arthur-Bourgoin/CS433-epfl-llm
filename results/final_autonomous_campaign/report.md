# Final autonomous campaign

Updated 2026-12-17T05:41:08.406266+00:00
Deadline 2026-12-17T13:23:30+01:00

Trials {'trained': 368, 'failed_or_invalid': 4, 'unstarted': 10}
Slurm allocations {'COMPLETED': 769, 'FAILED': 10}
Accounted GPU-hours {'train': 198.08666666666656, 'evaluate': 54.382222222222076}
Completed new training FLOPs 5.438e+19
Failed jobs last saved training FLOPs lower bound 0
Elapsed campaign hours 5.26
Latest resource snapshot {'at': '2026-12-17T05:37:54.593942+00:00', 'free_gib': 1147306.28125, 'quota_report': {'returncode': 1, 'stdout': '', 'stderr': 'quota: Cannot stat() mounted device tmpfs: No such file or directory\nquota: Cannot stat() mounted device tmpfs: No such file or directory\n'}}

**Highest-scoring retained eligible checkpoint** `sft:fp-o-a-60-q13-lr40-b256:296` at 50.4148 pp. Complete the submission provenance checks before selection.

Weights `/vast/alili/cs433-stage1/data/chatsft_checkpoints/fp-o-a-60-q13-lr40-b256/model_000296.pt`

Recorded training command `/nfs/alili/CS433-epfl-llm/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 -m scripts.chat_sft -- --num-iterations 296 --batch-size 256 --device-batch-size 8 --max-seq-len 1024 --run dummy --eval-every 200 --eval-tokens 524288 --save-every -1 --init-lr-frac 0.4 --warmup-ratio 0.0 --warmdown-ratio 0.5 --final-lr-frac 0.0 --source base --model-tag overnight-finemath-25-0-60-40-parent --model-step 7246 --output-tag fp-o-a-60-q13-lr40-b256 --load-optimizer 1 --val-every -1 --mixture-proportions gsm8k:0.025813147094202044,tinygsm:0.31772025327432046,metamathqa:3.575930791908017e-08,mbpp:0.4,magicoder_filtered:0.2560572527870568,smoltalk_filtered:0.00040931108511269037 --pool-margin 1.1 --repeat-to-iterations`

## Within the strict training budget

| Checkpoint | Overall pp | Arith. | GSM8K | Python | MBPP | Δ vs fallback | FLOPs | Payload |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sft:fp-o-a-60-q13-lr40-b256:296 | 50.41 | 95.50 | 28.57 | 65.50 | 12.09 | +1.64 | 2.9999e+18 | retained |
| rl:fp-o-ad-2bed6fde662b17414b80d8:104 | 50.21 | 80.50 | 39.46 | 71.00 | 9.89 | +1.43 | 2.9279e+18 | retained |
| sft:fp-o-a-60-q13-lr40-b128:592 | 49.42 | 88.50 | 34.69 | 63.50 | 10.99 | +0.64 | 2.9999e+18 | retained |
| sft:fp-o-ad-cc318d7dd97b3328fc2ca4:592 | 49.41 | 93.50 | 26.53 | 71.00 | 6.59 | +0.63 | 2.9999e+18 | retained |
| sft:fp-o-ad-9191d80a4f27181152fcde:592 | 48.94 | 88.00 | 25.85 | 72.00 | 9.89 | +0.16 | 2.9999e+18 | retained |
| sft:fp-o-ad-6e3c50955ab6f9e755302e:592 | 48.92 | 93.50 | 31.97 | 62.50 | 7.69 | +0.14 | 2.9999e+18 | retained |
| sft:fp-o-ad-6a2a42074795fbb35c584a:800 | 48.89 | 74.00 | 39.46 | 75.50 | 6.59 | +0.11 | 2.922e+18 | retained |
| sft:fp-o-ad-a321db41a10a26bae5498a:592 | 48.88 | 90.00 | 26.53 | 68.00 | 10.99 | +0.10 | 2.9999e+18 | retained |
| sft:fp-o-ad-7fbd09328dd002efdd74dd:296 | 48.65 | 94.50 | 27.89 | 64.50 | 7.69 | -0.13 | 2.9999e+18 | retained |
| sft:fp-o-a-85-warmup-lr80:148 | 48.59 | 94.00 | 32.65 | 60.00 | 7.69 | -0.19 | 2.9999e+18 | retained |
| sft:fp-o-b-90-6654-s14-lr40-b256-n800:800 | 48.49 | 82.00 | 35.37 | 64.50 | 12.09 | -0.29 | 2.862e+18 | retained |
| sft:fp-o-a-60-s13-lr80-b256-n296:296 | 48.41 | 92.00 | 25.85 | 67.00 | 8.79 | -0.37 | 2.9999e+18 | retained |

## Over-budget exploratory

| Checkpoint | Overall pp | Arith. | GSM8K | Python | MBPP | Δ vs fallback | FLOPs | Payload |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sft:fp-o-ad-2c15cb5e2641ee788814a0:800 | 49.97 | 84.50 | 31.29 | 77.50 | 6.59 | +1.19 | 3.2644e+18 | retained |
| sft:fp-o-b-60-s13-lr40-b512-n800:400 | 48.65 | 87.00 | 27.89 | 72.00 | 7.69 | -0.13 | 3.1021e+18 | retained |
| sft:fp-o-ad-f8d9f3606883d06be0d8a0:800 | 48.57 | 80.50 | 31.29 | 77.00 | 5.49 | -0.20 | 3.2644e+18 | retained |
| sft:fp-o-ad-8f77a05f23b02a554d60d5:800 | 48.28 | 77.50 | 29.93 | 78.00 | 7.69 | -0.50 | 3.2644e+18 | retained |
| rl:fp-o-c-60-sft-148-balanced-5m-sitebind:103 | 48.21 | 87.00 | 29.25 | 64.50 | 12.09 | -0.57 | 3.0059e+18 | retained |
| sft:fp-o-ad-4ea5257b3b17708b531f58:800 | 47.88 | 77.00 | 34.01 | 69.50 | 10.99 | -0.90 | 3.2644e+18 | retained |
| sft:fp-o-ad-c8e0d5a37691aa458f1742:800 | 47.30 | 72.50 | 30.61 | 79.50 | 6.59 | -1.48 | 3.2644e+18 | retained |
| sft:fp-o-ad-71a7539636aca4e3f278de:800 | 47.23 | 71.50 | 33.33 | 77.50 | 6.59 | -1.55 | 3.2644e+18 | retained |
| sft:fp-o-ad-8d2e0cb9959866e45c8bdf:800 | 47.17 | 70.50 | 38.78 | 75.00 | 4.40 | -1.61 | 3.2644e+18 | retained |
| sft:fp-o-b-90-s14-lr80-b512-n400:400 | 47.12 | 86.50 | 28.57 | 63.50 | 9.89 | -1.66 | 3.1021e+18 | retained |
| rl:fp-o-c-90-sft-148-math-5m:108 | 46.49 | 87.00 | 36.05 | 58.50 | 4.40 | -2.29 | 3.0064e+18 | archived evidence |
| sft:fp-o-ad-ba2301b4a7ac7bd85d5a01:800 | 46.31 | 63.00 | 32.65 | 77.50 | 12.09 | -2.47 | 3.2644e+18 | archived evidence |

## Matched LR comparisons against 0.8

- fp-o-a-90-q16-lr10-b64 · +23.02 pp across 1 candidate and 1 control scores.
- fp-o-a-90-q16-lr20-b64 · +20.59 pp across 1 candidate and 1 control scores.
- fp-o-a-90-q16-lr40-b64 · +17.60 pp across 1 candidate and 1 control scores.
- fp-o-a-85-q14-lr10-b512 · -13.86 pp across 1 candidate and 2 control scores.
- fp-o-a-90-q16-lr10-b512 · -15.14 pp across 1 candidate and 2 control scores.
- fp-o-a-60-q13-lr10-b512 · -24.45 pp across 1 candidate and 2 control scores.

Saved 23 multi-step trajectories in analysis.json.

## Recent decisions and operational issues

- 2026-12-17T04:16:49.754044+00:00 · cleanup · Retired tensors for 1 fully scored campaign-owned outputs
- 2026-12-17T04:18:29.420683+00:00 · cleanup · Retired tensors for 1 fully scored campaign-owned outputs
- 2026-12-17T04:20:09.916974+00:00 · adaptive · Check a new source-exchange candidate under a matched optimization regime
- 2026-12-17T04:20:10.161073+00:00 · admitted · evaluate fp-o-ad-8d2e0cb9959866e45c8bdf as Slurm job 222784
- 2026-12-17T04:20:10.295936+00:00 · admitted · evaluate fp-o-ad-fb10ded583db85cea61fe3 as Slurm job 222785
- 2026-12-17T04:20:10.427631+00:00 · admitted · train fp-o-ad-fafa9db73accda81f3cba5 as Slurm job 222786
- 2026-12-17T04:21:49.536181+00:00 · cleanup · Retired tensors for 1 fully scored campaign-owned outputs
- 2026-12-17T04:25:08.678913+00:00 · cleanup · Retired tensors for 2 fully scored campaign-owned outputs
- 2026-12-17T04:26:49.013514+00:00 · adaptive · Check a new source-exchange candidate under a matched optimization regime
- 2026-12-17T04:26:49.249629+00:00 · admitted · evaluate fp-o-ad-fafa9db73accda81f3cba5 as Slurm job 222787
- 2026-12-17T04:26:49.385283+00:00 · admitted · train fp-o-ad-9b7239dd992549bd456cdc as Slurm job 222788
- 2026-12-17T04:33:26.676967+00:00 · cleanup · Retired tensors for 1 fully scored campaign-owned outputs
- 2026-12-17T04:33:27.227713+00:00 · adaptive · Check a new source-exchange candidate under a matched optimization regime
- 2026-12-17T04:33:27.452895+00:00 · admitted · evaluate fp-o-ad-9b7239dd992549bd456cdc as Slurm job 222789
- 2026-12-17T04:33:27.604515+00:00 · admitted · train fp-o-ad-4ea5257b3b17708b531f58 as Slurm job 222790
- 2026-12-17T04:40:06.019871+00:00 · admitted · evaluate fp-o-ad-4ea5257b3b17708b531f58 as Slurm job 222791
- 2026-12-17T04:41:45.130510+00:00 · cleanup · Retired tensors for 3 fully scored campaign-owned outputs
- 2026-12-17T04:50:00.483554+00:00 · cleanup · Retired tensors for 1 fully scored campaign-owned outputs
- 2026-12-17T04:56:36.607226+00:00 · cleanup · Retired tensors for 1 fully scored campaign-owned outputs
- 2026-12-17T05:03:12.841470+00:00 · cleanup · Retired tensors for 1 fully scored campaign-owned outputs
- Inconsistent or missing evidence for `evaluate/fp-o-a-60-q13-lr80-b512/148/1` · Site GPU visibility failure before evaluation; binding wrapper now exposes one allocated GPU
- Inconsistent or missing evidence for `evaluate/fp-o-a-90-q16-lr80-b512/148/1` · Site GPU visibility failure before evaluation; binding wrapper now exposes one allocated GPU
- Inconsistent or missing evidence for `evaluate/fp-o-a-90-s16-lr120-b512-n148/148/1` · Site GPU visibility failure before evaluation; binding wrapper now exposes one allocated GPU
- Inconsistent or missing evidence for `evaluate/fp-o-d-90-global-math-and-mbpp-1-lr40-b128-n592/592/1` · Site GPU visibility failure before evaluation; binding wrapper now exposes one allocated GPU
- Inconsistent or missing evidence for `evaluate/fp-o-d-90-global-math-without-mbpp-1-lr40-b128-n592/592/1` · Site GPU visibility failure before evaluation; binding wrapper now exposes one allocated GPU
- Inconsistent or missing evidence for `evaluate/fp-o-d-90-global-tiny-metamath-mbpp-1-lr40-b128-n592/592/1` · Site GPU visibility failure before evaluation; binding wrapper now exposes one allocated GPU

## Science notes

Use `science.md` for matched comparisons, learning curves, negative results and outstanding hypotheses. Scores above are validation selections. Repeated evaluation and model selection can inflate reported maxima.

See scores.csv and status.json for exact settings, intermediate checkpoints and ancestry.
