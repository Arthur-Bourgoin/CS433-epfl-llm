# Handoff for Rayane’s agent

Run the filtered Stage 1 relaunch from the `filtered-mixture-campaign` branch. Read [FILTERED_MIXTURE_CAMPAIGN.md](FILTERED_MIXTURE_CAMPAIGN.md) first and follow its cluster commands for data preparation, capacity measurement, preflight, smoke testing, the production pilot, and launch. The reviewed campaign is `joint_mixture_filtered`, design `stage1-2fe5b0541c1773027fa8`. The full launch includes both tranches, with 24 pretrained parents and 768 SFT runs. Keep its state and results separate from the original Campaign 1.

## Use the reviewed FineWeb build

- Use the prepared alias **`fineweb_edu2_joint15`** from [the pretraining data config](../configs/data/stage1_filtered_pretraining.json). This build uses all 15 authorized FineWeb `sample-10BT` shards and retains documents with a **continuous raw FineWeb-Edu score of at least 2.0**. The rounded integer score is a different cutoff.
- If the build is missing, use the runbook’s `scripts.prepare_filtered_pretraining` command with the existing SQLite score archives on VAST. That command checks the scores and calls the official preparation pipeline. Verify the prepared manifest, input shards, filter provenance, and capacity before freezing the campaign. If scores or shard hashes fail validation, report the discrepancy before preparing or launching with another build.
- Use `finemath_joint64` and `codeparrot_joint10` as configured. Every pretraining run must explicitly use `capped_crop_compensated`. Use the runbook’s explicit below-target approvals after reviewing the measured capacities.

## Keep code changes narrow

Use the existing configs, CLI options, and scheduler settings first. Modify Python only to resolve a concrete execution blocker or to handle cluster job orchestration such as submission, dependencies, polling, or concurrency. Keep any change focused and explain the blocker, the files changed, and how you verified the fix.

Preserve the training recipe, data selection, tokenizer, packing and scheduling algorithms, SFT calibration, evaluation, and campaign design. Handle infrastructure issues without changing the scientific settings or bypassing input checks. Report anything that would require a change to those settings before proceeding.

Inspect the smoke and production pilot results before approving and launching the full campaign. Report the prepared dataset fingerprints and capacities, the pilot job IDs and results, any operational changes, and the final submission status.
