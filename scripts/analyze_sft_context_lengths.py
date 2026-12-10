"""Compare candidate SFT token masses across context lengths using local data."""

import argparse
import csv
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from scripts.compute_sft_token_masses import (
    DEFAULT_SOURCES,
    _file_revision,
    _summarize,
    conversation_counts,
    implementation_identity,
)


CONTEXTS = (256, 512, 640, 768, 896, 1024, 1280, 1536, 2048, 4096, 8192)
CAPACITIES = tuple(t + 1 for t in CONTEXTS)
REFERENCE_COLUMN = CONTEXTS.index(1024)


def target_prefix_counts(mask):
    """Count shifted targets through each capacity from a single rendered mask."""
    counts = []
    start = 1  # mask[0] has no preceding input token.
    total = 0
    for stop in CAPACITIES:
        total += sum(mask[start:stop])
        counts.append(total)
        if stop >= len(mask):
            return counts + [total] * (len(CAPACITIES) - len(counts))
        start = stop
    return counts


def context_stats(context, full_lengths, supervised):
    cap = context + 1
    lengths = np.minimum(full_lengths, cap)
    truncated = full_lengths > cap
    zero = supervised == 0
    truncated_n = int(truncated.sum())
    zero_n = int(zero.sum())
    n = len(lengths)
    content = int(lengths.sum())
    targets = int(supervised.sum())
    truncated_content = cap * truncated_n
    return {
        "context_length": context,
        "conversations": n,
        "retained_content_tokens": content,
        "retained_supervised_targets": targets,
        "supervision_density": targets / content,
        "truncated_conversations": truncated_n,
        "truncated_percent": 100 * truncated_n / n,
        "zero_supervision_conversations": zero_n,
        "zero_supervision_percent": 100 * zero_n / n,
        "retained_content_from_truncated_percent": 100 * truncated_content / content,
        "content_tokens_after_dropping_truncated": content - truncated_content,
        "supervised_targets_after_dropping_truncated": int(supervised[~truncated].sum()),
        "content_tokens_after_dropping_zero_supervision": content - int(lengths[zero].sum()),
        "supervised_targets_after_dropping_zero_supervision": targets,
    }


def analyze_source(source, tokenizer, reference, tokenizer_hash, implementation):
    from nanochat.datapipe import read_manifest, sha256_file, source_root
    from tasks.registry import build_task

    start = time.monotonic()
    root = Path(source_root(source, "sft"))
    train_path = root / "train.jsonl"
    cache_path = Path(reference["cache_path"])
    inputs = (train_path, root / "manifest.json", cache_path)
    revisions = [_file_revision(p) for p in inputs]
    identity = reference["identity"]
    manifest = read_manifest(source, "sft")
    if (identity["context_length"] != 1024 or identity["tokenizer_sha256"] != tokenizer_hash
            or identity["implementation"] != implementation
            or identity["manifest_fingerprint"] != manifest["fingerprint"]
            or identity["train_sha256"] != sha256_file(train_path)):
        raise ValueError(f"{source}: current data, tokenizer or counting code differs from the 1024 reference")
    train, _ = build_task(source)
    n = len(train)
    if not n or n != identity["train_conversations"] or n != manifest["counts"]["train"]:
        raise ValueError(f"{source}: conversation count differs from the reference")
    full_lengths = np.empty(n, dtype=np.int64)
    supervision = np.empty((n, len(CONTEXTS)), dtype=np.uint16)
    next_progress = time.monotonic() + 30
    try:
        for i in range(n):
            ids, mask = tokenizer.render_conversation(train[i], max_tokens=sys.maxsize)
            full_lengths[i] = len(ids)
            supervision[i] = target_prefix_counts(mask)
            if i % 1024 == 0 and time.monotonic() >= next_progress:
                print(f"{source}: {i:,}/{n:,} rendered ({time.monotonic() - start:.0f} s)", flush=True)
                next_progress = time.monotonic() + 30

        # Cross-check representative rows, including the longest, at every cap.
        for i in {0, n // 2, n - 1, int(full_lengths.argmax())}:
            conversation = train[i]
            for col, cap in enumerate(CAPACITIES):
                expected = (min(int(full_lengths[i]), cap), int(supervision[i, col]), full_lengths[i] > cap)
                if conversation_counts(tokenizer, conversation, cap) != expected:
                    raise ValueError(f"{source}: renderer check failed at row {i}, capacity {cap}")
    finally:
        # The existing lazy CustomJSON reader has no public close method.
        if train._file is not None:
            train._file.close()

    lengths_1024 = np.minimum(full_lengths, 1025)
    targets_1024 = supervision[:, REFERENCE_COLUMN]
    with np.load(cache_path, allow_pickle=False) as cache:
        if not (np.array_equal(lengths_1024, cache["content_lengths"])
                and np.array_equal(targets_1024, cache["supervised_counts"])):
            raise ValueError(f"{source}: per-conversation counts differ from the 1024 cache")
    summary_1024 = _summarize(lengths_1024, targets_1024, int((full_lengths > 1025).sum()))
    if summary_1024 != reference["summary"]:
        raise ValueError(f"{source}: 1024 summary differs from the reference JSON")
    if [_file_revision(p) for p in inputs] != revisions:
        raise RuntimeError(f"{source}: input or reference cache changed during analysis")

    rows = [context_stats(context, full_lengths, supervision[:, col]) for col, context in enumerate(CONTEXTS)]
    p50, p90, p95, p99 = np.percentile(full_lengths, [50, 90, 95, 99]).tolist()
    distribution = {
        "mean": float(full_lengths.mean()), "median": p50, "p90": p90, "p95": p95,
        "p99": p99, "max": int(full_lengths.max()),
    }
    elapsed = time.monotonic() - start
    print(f"{source}: {n:,} conversations, 1024 arrays and summary match, {elapsed:.1f} s", flush=True)
    return {
        "source": source, "prepared_train_path": str(train_path),
        "manifest_fingerprint": identity["manifest_fingerprint"], "train_sha256": identity["train_sha256"],
        "verified_1024_cache": str(cache_path), "uncapped_lengths": distribution,
        "seconds": elapsed, "contexts": rows,
    }


def budget_rows():
    from scripts.plan_budget import MODEL_DEFAULTS, TOTAL_BUDGET_FLOPS, build_model, cost

    total_budget = int(TOTAL_BUDGET_FLOPS)
    stage_budgets = {"pretraining": total_budget * 98 // 100, "sft": total_budget * 2 // 100}
    rows = []
    for context in CONTEXTS:
        spec = {**MODEL_DEFAULTS, "max_seq_len": context}
        per_token = int(build_model(spec).estimate_flops())
        tokens = {stage: budget // per_token for stage, budget in stage_budgets.items()}
        plan = {
            "models": {"policy": spec},
            "train": [{"model": "policy", "stage": stage, "tokens": count} for stage, count in tokens.items()],
        }
        checked = cost(plan)["stage_flops"]
        if any(flops > stage_budgets[stage["stage"]] for stage, flops in checked):
            raise ValueError(f"Planner validation exceeded a stage budget at context {context}")
        rows.append({
            "context_length": context, "flops_per_token": per_token,
            "pretraining_tokens": tokens["pretraining"], "sft_tokens": tokens["sft"],
        })
    return {"architecture": MODEL_DEFAULTS, "budget_flops": total_budget, "stage_budgets_flops": stage_budgets,
            "by_context": rows}


def write_report(result, path, output_dir):
    results_link = Path(os.path.relpath(output_dir, path.parent))
    lines = [
        "# SFT context length sweep",
        "",
        "Six prepared training sources, Rayane’s tokenizer, and 11 context lengths. All per-row counts and",
        "summary values at T=1024 match the existing caches and summary JSON. Counts describe candidate",
        "conversations before packing, including chat delimiters and excluding padding.",
        "",
        "## Uncapped conversation lengths",
        "",
        "| Source | Conversations | Mean | Median | P90 | P95 | P99 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source in result["sources"]:
        d = source["uncapped_lengths"]
        n = source["contexts"][0]["conversations"]
        values = " | ".join(f"{d[key]:,.1f}" for key in ("mean", "median", "p90", "p95", "p99"))
        lines.append(f"| {source['source']} | {n:,} | {values} | {d['max']:,} |")
    lines.extend([
        "",
        "## Clipping and supervision",
        "",
        f"Selected contexts are shown below. The [JSON]({results_link / 'sft_context_sweep.json'}) and",
        f"[CSV]({results_link / 'sft_context_sweep.csv'}) have all 66 rows, exact counts, and both removal scenarios.",
        "",
        "| Source | T | Content (M) | Supervised (M) | Density | Truncated | Zero targets | Content in truncated rows |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for source in result["sources"]:
        for row in source["contexts"]:
            if row["context_length"] not in (256, 1024, 8192):
                continue
            lines.append(
                f"| {source['source']} | {row['context_length']} | {row['retained_content_tokens'] / 1e6:.3f} "
                f"| {row['retained_supervised_targets'] / 1e6:.3f} | {row['supervision_density']:.2%} "
                f"| {row['truncated_percent']:.2f}% | {row['zero_supervision_percent']:.2f}% "
                f"| {row['retained_content_from_truncated_percent']:.2f}% |"
            )
    lines.extend([
        "",
        "The removal scenarios are calculated independently on the same retained prefixes. A zero-target",
        "conversation contributes content but no supervised targets. No source was filtered.",
        "",
        "## d12 budget comparison",
        "",
        "Depth 12, width 768, six heads, full attention and the same context in both stages.",
        "The official planner was used with 2.94 × 10¹⁸ FLOPs for pretraining and 6 × 10¹⁶ for SFT.",
        "Token counts are rounded down to whole training positions without rounding to whole batches.",
        "",
        "| T | FLOPs / token | Pretraining positions (B) | SFT positions (M) |",
        "|---:|---:|---:|---:|",
    ])
    for row in result["budget"]["by_context"]:
        lines.append(f"| {row['context_length']} | {row['flops_per_token']:,} "
                     f"| {row['pretraining_tokens'] / 1e9:.3f} | {row['sft_tokens'] / 1e6:.3f} |")
    execution = result["execution"]
    timings = ", ".join(f"{s['source']} {s['seconds']:.1f} s" for s in result["sources"])
    lines.extend([
        "",
        "## Execution",
        "",
        f"Elapsed through analysis and planning was {execution['wall_seconds']:.1f} s. "
        f"Peak process RSS was {execution['peak_rss_mib']:.0f} MiB.",
        f"Per-source times were {timings}.",
        "",
        "The sweep renders each conversation once and derives all 11 shifted mask prefixes from that render.",
        "A few rows per source were also rendered with the existing counter at every cap to check equivalence.",
        "The 1024 caches were read for verification. The planner builds models on the meta device.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    start = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results/sft/sft_token_masses.json"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/sft")
    parser.add_argument("--report", type=Path, help="Defaults to docs/SFT_CONTEXT_SWEEP.md or a report in a custom output directory")
    args = parser.parse_args()

    from nanochat.common import get_base_dir
    from nanochat.datapipe import sha256_file
    from nanochat.tokenizer import get_tokenizer

    references = {r["identity"]["source"]: r for r in json.loads(args.reference.read_text())}
    tokenizer_path = Path(get_base_dir()) / "tokenizer" / "tokenizer.pkl"
    revision = _file_revision(tokenizer_path)
    tokenizer_hash = sha256_file(tokenizer_path)
    tokenizer = get_tokenizer()
    implementation = implementation_identity()
    sources = [analyze_source(source, tokenizer, references[source], tokenizer_hash, implementation)
               for source in DEFAULT_SOURCES]
    if _file_revision(tokenizer_path) != revision:
        raise RuntimeError("The tokenizer changed during analysis")
    budget = budget_rows()
    result = {
        "context_lengths": CONTEXTS, "tokenizer_sha256": tokenizer_hash,
        "counting_implementation": implementation, "reference_1024": str(args.reference),
        "verification_1024": "All per-conversation arrays and saved summary statistics matched",
        "sources": sources, "budget": budget,
        "execution": {
            "wall_seconds": time.monotonic() - start,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        },
    }
    out = args.output_dir or Path("results/sft")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sft_context_sweep.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    by_context = {row["context_length"]: row for row in budget["by_context"]}
    csv_rows = [
        {"source": source["source"], **row, **by_context[row["context_length"]],
         **{f"uncapped_{key}": val for key, val in source["uncapped_lengths"].items()}}
        for source in sources for row in source["contexts"]
    ]
    with (out / "sft_context_sweep.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    report = args.report or (out / "sft_context_sweep.md" if args.output_dir else Path("docs/SFT_CONTEXT_SWEEP.md"))
    report.parent.mkdir(parents=True, exist_ok=True)
    write_report(result, report, out)


if __name__ == "__main__":
    main()
