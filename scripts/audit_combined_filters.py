"""Measure exact raw-document/token retention for the five-filter intersection.

This is an audit, not a training source build. Official deduplication and
decontamination must still run before training on any selected corpus.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import pyarrow.parquet as pq

import my_filters as filters


STAGES = ["raw", "min_length_256", "max_length_6144", "language_093", "alpha_090", "repetition_008"]
MAX_LENGTH = 6144
MIN_LENGTH = 256


def initialize(max_length, min_length):
    global MAX_LENGTH, MIN_LENGTH
    MAX_LENGTH = max_length
    MIN_LENGTH = min_length


def audit_batch(records):
    counts = {stage: {"documents": 0, "upstream_tokens": 0, "characters": 0} for stage in STAGES}
    checks = [lambda text, record: int(record["token_count"]) >= MIN_LENGTH,
              lambda text, record: int(record["token_count"]) <= MAX_LENGTH,
              filters.language_score_093, filters.alphabetic_fraction_090, filters.repetition_max_008]
    for record in records:
        text = record["text"]
        tokens = int(record["token_count"])
        chars = len(text)
        for index, stage in enumerate(STAGES):
            if index and not checks[index - 1](text, record):
                break
            counts[stage]["documents"] += 1
            counts[stage]["upstream_tokens"] += tokens
            counts[stage]["characters"] += chars
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--max-tokens", type=int, choices=[2048, 6144], default=6144)
    parser.add_argument("--min-tokens", type=int, choices=[256, 704, 768], default=256)
    parser.add_argument("--output", type=Path, default=Path("results/combined_filters_audit.json"))
    args = parser.parse_args()
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    shards = sorted((base / "raw/HuggingFaceFW--fineweb/sample-10BT/train").glob("*.parquet"))[:4]
    assert len(shards) == 4
    totals = {stage: {"documents": 0, "upstream_tokens": 0, "characters": 0} for stage in STAGES}
    start = time.monotonic()
    per_shard = []
    with mp.Pool(args.workers, initializer=initialize, initargs=(args.max_tokens, args.min_tokens)) as pool:
        for shard in shards:
            part = {stage: {key: 0 for key in totals[stage]} for stage in STAGES}
            batches = pq.ParquetFile(shard).iter_batches(batch_size=1024, columns=["text", "token_count", "language_score"])
            for counts in pool.imap(audit_batch, (batch.to_pylist() for batch in batches), chunksize=1):
                for stage in STAGES:
                    for metric, value in counts[stage].items():
                        totals[stage][metric] += value
                        part[stage][metric] += value
            per_shard.append({"file": str(shard), "counts": part})
            print(f"{shard.name}: kept {part[STAGES[-1]]['documents']:,}/{part['raw']['documents']:,}; elapsed {time.monotonic()-start:.1f}s", flush=True)
    for stage in STAGES:
        for metric in ("documents", "upstream_tokens", "characters"):
            totals[stage][metric + "_fraction"] = totals[stage][metric] / totals["raw"][metric]
    def stage_name(name):
        return name.replace("max_length_6144", f"max_length_{args.max_tokens}").replace(
            "min_length_256", f"min_length_{args.min_tokens}")
    totals = {stage_name(name): value for name, value in totals.items()}
    for shard in per_shard:
        shard["counts"] = {stage_name(name): value for name, value in shard["counts"].items()}
    pilot_path = Path("results/kimi-pilot-217041.json")
    pilot = json.loads(pilot_path.read_text())
    rate = pilot["new_documents_per_second"]
    remaining = totals[STAGES[-1]]["documents"]
    report = {"thresholds": {"min_tokens": args.min_tokens, "max_tokens": args.max_tokens, "language_score_min": 0.93,
                            "alphabetic_fraction_min": 0.9, "repeated_5gram_fraction_max": 0.08},
              "note": "Raw records before official dedup/decontamination. token_count is FineWeb upstream tokenizer.",
              "stages": totals, "shards": per_shard, "wall_seconds": time.monotonic()-start,
              "kimi_projection": {"pilot_documents": pilot["documents_scored"], "documents_per_second": rate,
                  "remaining_documents": remaining, "seconds": remaining/rate, "hours": remaining/rate/3600,
                  "days": remaining/rate/86400, "gpu_hours_16_gpus": remaining/rate/3600*16,
                  "caveat": "Document-count extrapolation from first 128 unfiltered records; lengths and batching differ."}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", *totals["raw"]], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"stage": stage, **values} for stage, values in totals.items())
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
