"""Measure three mixture schedulers on the existing official CPU samples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
from time import monotonic

from scripts.sample_crop_compensation import write_json
from scripts.simulate_crop_compensation import FIELDS, SIMULATOR_MODES, simulate, source_batches, summarize
from scripts.validate_crop_compensation import (
    FILTER_MIXTURES, HORIZONS, MIXTURES, PRODUCTION_RANK_POSITIONS, SOURCES, filter_web, lengths_for_sample,
)


CHECKPOINTS = (*HORIZONS, 100_000_000, PRODUCTION_RANK_POSITIONS)


def measure(layouts, job):
    sample, name, mode, world, rank = job
    batches = {source: source_batches(files, rank=rank, world=world) for source, files in layouts[sample].items()}
    checkpoints = simulate(batches, dict(zip(SOURCES, MIXTURES[name])), CHECKPOINTS, mode=mode,
                           credit_diagnostics=True)
    return dict(sample=sample, mixture=name, mode=mode, world=world, rank=rank, checkpoints=checkpoints)


def totals_across_ranks(group):
    first = group[0]
    checkpoints = []
    for snapshots in zip(*(row["checkpoints"] for row in group), strict=True):
        sources = [record["sources"] for record in snapshots]
        counts = [{key: sum(s[source][key] for s in sources) for key in FIELDS} for source in SOURCES]
        credits = [sum(s[source]["capped_buffered_tokens"] for s in sources) for source in SOURCES]
        effective = [sum(s[source]["scheduling_tokens"] for s in sources) for source in SOURCES]
        elapsed = sum(s["wall_seconds"] for s in snapshots)
        result = summarize(SOURCES, MIXTURES[first["mixture"]], counts, elapsed,
                           credits=credits, scheduling=effective, mode=first["mode"])
        result["worker_seconds_sum"] = result.pop("wall_seconds")
        result.update(requested_horizon=snapshots[0]["requested_horizon"],
                      capped_buffer_bound=sum(s["capped_buffer_bound"] for s in snapshots),
                      max_rank_error_pp=max(s["error_inf_pp"] for s in snapshots))
        checkpoints.append(result)
    return {**{k: first[k] for k in ("sample", "mixture", "mode", "world")}, "checkpoints": checkpoints}


def compare_archive(result, previous):
    archived = {(r["sample"], r["mixture"], r["mode"], r["world"], r["rank"]): r["checkpoints"]
                for r in previous["data"]}
    checked = 0
    for row in result:
        key = tuple(row[k] for k in ("sample", "mixture", "mode", "world", "rank"))
        checkpoints = {r["generated_positions"]: r for r in row["checkpoints"]}
        for old in archived.get(key, []):
            current = checkpoints[old["generated_positions"]]
            for field in ("totals", "sources"):
                left, right = old[field], current[field]
                if field == "totals":
                    matches = all(right[k] == v for k, v in left.items())
                else:
                    matches = all(right[source][k] == v for source, info in left.items() for k, v in info.items())
                if not matches:
                    raise ValueError(f"Previously archived counts differ for {key}/{old['generated_positions']}/{field}")
            if current["error_inf_pp"] != old["error_inf_pp"]:
                raise ValueError(f"Previously archived error differs for {key}")
            checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=Path("results/crop_compensation/convergence.json"))
    parser.add_argument("--worlds", nargs="+", type=int, choices=(1, 8), default=(1, 8))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    started = monotonic()
    base = args.base.resolve()
    cache = base / "lengths.npz"
    if not cache.is_file():
        parser.error("The previous verified lengths.npz cache is required")
    previous = json.loads(args.previous.read_text())
    layout, identity, statistics = lengths_for_sample(base, threads=2)
    filtered, removed = filter_web(layout, 1024)
    if (identity != previous["identity"] or statistics != previous["document_lengths"] or
            removed != previous["filter"] or previous["source_order"] != list(SOURCES) or
            [previous[k] for k in ("context", "buffer_size", "tokenizer_batch_size")] != [1024, 1000, 128]):
        parser.error("Sample, ordering, filtering or settings differ from the previous experiment")
    layouts = {"original": layout, "web_at_most_1024": filtered}
    jobs = [(sample, name, mode, world, rank)
            for world in dict.fromkeys(args.worlds) for sample in layouts if world == 1 or sample == "original"
            for name in (MIXTURES if sample == "original" else FILTER_MIXTURES)
            for mode in SIMULATOR_MODES for rank in range(world)]
    rows = []
    grouped = {}
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    task = partial(measure, layouts)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for row in executor.map(task, jobs):
            rows.append(row)
            fields = tuple(row[k] for k in ("sample", "mixture", "mode", "world"))
            group = grouped.setdefault(fields, [])
            group.append(row)
            if len(group) == row["world"]:
                summary = totals_across_ranks(group)["checkpoints"][-1]
                print(*fields, f"aggregate={summary['error_inf_pp']:.4f} pp",
                      f"max rank={summary['max_rank_error_pp']:.4f} pp", flush=True)
    result = {"source_order": SOURCES, "settings": {"context": 1024, "buffer_size": 1000, "tokenizer_batch_size": 128},
              "identity": identity, "length_cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
              "document_lengths": statistics, "filter": removed, "input_horizons_per_rank": CHECKPOINTS,
              "previous_checkpoints_verified": compare_archive(rows, previous), "ranks": rows,
              "aggregates": [totals_across_ranks(group) for group in grouped.values()],
              "workers": args.workers, "wall_seconds": monotonic() - started}
    write_json(output, result)


if __name__ == "__main__":
    main()
