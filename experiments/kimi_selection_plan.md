# Kimi-K2.5 FineWeb selection pilot

Local checkpoint `/vast/SHARED/models/Kimi-K2.5`, native compressed-tensors INT4
experts; no model weights downloaded. Actual tensor bytes: 595,148,192,736
(554.275 GiB). Actual shard file bytes: 595,177,988,208. Model card: 1T total,
32B activated parameters. Native model architecture: KimiK25ForConditionalGeneration.

Two champollion nodes × eight A100-80GB = 16 GPUs. Average checkpoint weights:
34.64 GiB/GPU, versus approximately 80 GiB physical memory. At 85% memory usage,
roughly 33 GiB/GPU remain after average packed weights, before uneven layer splits,
temporary allocations, runtime workspace and KV cache. One eight-GPU node would
average 69.28 GiB/GPU before those allocations and is too tight for this pilot.
TP8 stays within each NVLink node; PP2 crosses nodes. vLLM 0.35.0, text-only,
context 8192, BF16 activations, preserve checkpoint INT4 format. Kernel compatibility
and actual memory expansion must be validated by loading; arithmetic alone is not
a guarantee that an implementation fits.

Pilot scores 128 documents (first unique raw documents) to measure feasibility,
throughput and output validity, not downstream quality. No automatic full-corpus
scoring is triggered until its measured cost is known. Four raw FineWeb shards
contain 4,188,430 records. Long documents use beginning/middle/end excerpts of up
to 12,000 characters; original documents are never rewritten for training.

Prompt: `configs/selection/kimi_prompt.txt`. Kimi returns quality/relevance scores
and a binary selection; thinking disabled, greedy, JSON schema, at most 64 output
tokens. Keep iff quality >=2 and relevance >=1. This is a fixed initial hypothesis,
not a validated optimal threshold. Numerical and symbolic educational text is not
penalized for its character distribution.

Decisions cached in SQLite by SHA256 of full original text. Scoring settings are
fingerprinted and cache reuse across different prompts is rejected. Strict
selection-only `kimi_filters:keep` raises on missing scores. Full selection must
then use official prepare_data pipeline, with declared data_flops and manifests.
Declare C_data = 2 × 32e9 active parameters × all prompt/completion tokens scored,
including repeated instructions. No generated responses become training text.

After feasibility and throughput assessment, build selected FineWeb and train a
fresh B07 (7246 pretraining +148 SFT steps); official evaluation unchanged.
