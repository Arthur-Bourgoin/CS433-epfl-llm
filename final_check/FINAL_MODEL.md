# Final model reference

The selected submission is the existing **50.414835%** SFT checkpoint `sft:fp-o-a-60-q13-lr40-b256:296`. The original bytes live at `/vast/alili/cs433-stage1/data/chatsft_checkpoints/fp-o-a-60-q13-lr40-b256/model_000296.pt` and `meta_000296.json` in the same directory. Training job `222322` and evaluation job `222341` produced the archived validation evidence. The [cluster handoff](README.md) gives the SHA-256 values, retrieval paths and packaging commands.

- **Architecture.** 12 layers, width 768, six attention and six KV heads, head dimension 128, vocabulary 32,768, context 1,024, window pattern `L`. PyTorch seed 42. A100 bf16 with FP8 disabled.
- **Pretraining.** From scratch, 7,246 updates, global batch 512, microbatch 16, four accumulation steps across eight ranks. Requested `overnight_finemath_25:0.6,codeparrot_joint10:0.4`, `capped_crop_compensated`. PT learning rates .3 embedding, .008 unembedding, .02 matrix, .5 scalar, weight decay .28. Warmup 40 updates, warmdown .65, final LR fraction .05. Model/optimizer parent tag `overnight-finemath-25-0-60-40-parent`, step 7246.
- **SFT.** 296 updates, global batch 256, microbatch 8 on eight ranks, four accumulation steps, maximum context 1,024. Warm-started the PT model and its sharded Muon/AdamW state. Initial LR fraction .4, warmup 0, warmdown .5, final LR fraction 0. Repeats through the fixed training horizon. No RL.
- **Selection.** The official validation result was 191/200 arithmetic, 42/147 GSM8K Easy, 131/200 Python Math and 11/91 MBPP Easy. These four validation accuracies carry equal aggregate weight. The benchmark is one greedy output with a 512-new-token limit using the course solver. The archived training and scoring wall times for the SFT stage were 132.84 s and 59.62 s respectively.
- **Budget.** PT `2.939855997084107e18` FLOPs (97.9952% of the cap), SFT `6.004674131499418e16` (2.0016%), RL 0, total `2.999902738399101e18` (99.9968%). Applicable model-based data-selection cost `C_data = 0`; selection used native scores and deterministic supervision counts. All ledgers and realized SFT exposures are in the [byte-exact checkpoint metadata](artifacts/winner-meta.json).

## SFT mixture

The original run calibrated requested content shares against the per-source prepared token mass. The candidate target was 85,437,440 content tokens, using margin 1.10, and the realized candidate pool contained 85,396,216 content tokens and 52,370,957 supervised targets. Fractions in the last column describe executed nonpadding input tokens.

| Source in order | Requested content fraction | Native repetition weight | Candidate occurrences | Executed content share |
|---|---:|---:|---:|---:|
| GSM8K | 0.025813147094202044 | 1.7489464303703997 | 12,417 | 2.5874% |
| TinyGSM | 0.31772025327432046 | 0.16481834860639236 | 111,933 | 31.8367% |
| MetaMathQA | 3.575930791908017e-08 | 5.7807940887431493e-08 | 1 | 0.000188% |
| MBPP | 0.4 | 478.90941704035873 | 213,593 | 39.9821% |
| Magicoder filtered | 0.2560572527870568 | 0.8529799988786078 | 32,112 | 25.5589% |
| SmolTalk filtered | 0.00040931108511269037 | 0.00010855981250630393 | 49 | 0.03460% |

For each source the calibrated weight is `target × requested_fraction / retained_content_mass`. Both interfaces call the same mixture builder with that same ordered string. Each full pass repeats the ordered source; a positive fractional pass takes its ordered prefix, at least one conversation. The resulting 370,105 occurrences are shuffled with `random.Random(42)` before rank-local packing. The replay uses the native string in [reference.json](../configs/submission/reference.json). It does not need token-mass caches. The replay still uses the original deterministic filtering and rendering code.

## Evidence and delivery

The historical package job `222864` targeted `/vast/alili/cs433-final-autonomous-20261217/handoff-finalist/package`. Its verdict and payload are pending live inspection. The package to deliver should be created in `/vast/alili/cs433-final-autonomous-20261217/handoff-finalist-submission-v1/package` with the original checkpoint bytes and the new runner copy. Follow the [packaging commands](README.md#3-package-and-evaluate-the-existing-winner).

For a separate cluster reproduction:

```bash
NANOCHAT_BASE_DIR=/vast/alili/cs433-submission-replay-v1 NPROC=8 bash runs/experiment.sh
```

This selected validation maximum is one realized training result. The exact-recipe repeat scored 48.6459% (1.7689 points lower). The closest eligible RL checkpoint scored 50.2115%, 0.2034 points lower. These observations justify the selected artifact as the best observed strict-budget result; they give limited evidence about the average effect of its recipe or RL.
