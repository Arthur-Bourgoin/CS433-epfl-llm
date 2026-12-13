"""Run CPU-only mixture convergence, filtering and tensor-loader benchmarks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np

from scripts.sample_crop_compensation import tokenizer_identity, write_json
from scripts.simulate_crop_compensation import MODES, simulate, source_batches


SOURCES = ("fineweb", "finemath", "codeparrot")
MIXTURES = {
    "balanced": (1/3, 1/3, 1/3),
    "web40_code60": (.4, 0, .6),
    "web20_code80": (.2, 0, .8),
    "math60_code40": (0, .6, .4),
    "web60_math20_code20": (.6, .2, .2),
    "math_half_percent": (.495, .005, .5),
}
FILTER_MIXTURES = ("balanced", "web40_code60", "web20_code80", "web60_math20_code20")
HORIZONS = (100_000, 1_000_000, 5_000_000, 10_000_000, 50_000_000)
PRODUCTION_RANK_POSITIONS = 474_873_856


def file_sha(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def lengths_for_sample(base, threads):
    """Cache token lengths in exact Parquet file, row-group and row order."""
    import pyarrow.parquet as pq
    from nanochat.tokenizer import get_tokenizer

    identity = {"tokenizer": tokenizer_identity(base / "tokenizer"), "parquets": {}}
    paths = {}
    for source in SOURCES:
        folder = base / "data" / source
        manifest = json.loads((folder / "manifest.json").read_text())
        paths[source] = sorted((folder / "train").glob("*.parquet"))
        if manifest["spec"]["registry"] != source or not paths[source]:
            raise ValueError(f"Expected official prepared Parquet source {source}")
        identity["parquets"][source] = {"fingerprint": manifest["fingerprint"],
                                       "files": {path.name: file_sha(path) for path in paths[source]}}
    cache = base / "lengths.npz"
    if not cache.exists():
        tokenizer = get_tokenizer()
        bos = tokenizer.get_bos_token_id()
        items = {"identity": np.array(json.dumps(identity, sort_keys=True))}
        for source, files in paths.items():
            sizes, groups, lengths = [], [], []
            for path in files:
                parquet = pq.ParquetFile(path)
                groups.append(parquet.num_row_groups)
                for idx in range(parquet.num_row_groups):
                    texts = parquet.read_row_group(idx, columns=["text"], use_threads=False).column("text").to_pylist()
                    sizes.append(len(texts))
                    # Smaller encoding chunks bound temporary token-list memory.
                    for start in range(0, len(texts), 128):
                        chunk = tokenizer.encode(texts[start:start + 128], prepend=bos, num_threads=threads)
                        lengths.extend(map(len, chunk))
            items.update({f"{source}_lengths": np.asarray(lengths, dtype=np.int32),
                          f"{source}_sizes": np.asarray(sizes, dtype=np.int32),
                          f"{source}_groups": np.asarray(groups, dtype=np.int32)})
        temporary = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **items)
        temporary.replace(cache)
        print(f"Cached official BOS-inclusive lengths at {cache}", flush=True)
    with np.load(cache, allow_pickle=False) as saved:
        if json.loads(str(saved["identity"])) != identity:
            raise ValueError("Cached lengths do not match the tokenizer and prepared Parquets")
        layout, statistics = {}, {}
        for source in SOURCES:
            lengths = saved[f"{source}_lengths"]
            groups = np.split(lengths, np.cumsum(saved[f"{source}_sizes"])[:-1])
            layout[source] = []
            first = 0
            for count in saved[f"{source}_groups"]:
                layout[source].append([g.tolist() for g in groups[first:first + count]])
                first += count
            percentiles = np.quantile(lengths, (0, .5, .9, .95, .99, 1))
            statistics[source] = {"documents": len(lengths), "tokens": int(lengths.sum()), "mean": float(lengths.mean()),
                                  **dict(zip(("min", "median", "p90", "p95", "p99", "max"), percentiles.tolist()))}
    return layout, identity, statistics


def filter_web(layout, context):
    filtered = dict(layout)
    filtered["fineweb"] = [[[length for length in group if length <= context] for group in groups]
                           for groups in layout["fineweb"]]
    lengths = [n for f in layout["fineweb"] for g in f for n in g]
    removed = [n for n in lengths if n > context]
    return filtered, {"bos_inclusive_threshold": context, "removed_documents": len(removed),
                      "removed_tokens": sum(removed), "removed_document_fraction": len(removed) / len(lengths),
                      "removed_token_fraction": sum(removed) / sum(lengths)}


def convergence(base, output, threads, horizons, long_ranks):
    started = monotonic()
    layout, identity, statistics = lengths_for_sample(base, threads)
    filtered, removed = filter_web(layout, 1024)
    result = {"source_order": SOURCES, "identity": identity, "document_lengths": statistics,
              "filter": removed, "data": [], "context": 1024, "buffer_size": 1000, "tokenizer_batch_size": 128}
    for label, data, names in (("original", layout, MIXTURES), ("web_at_most_1024", filtered, FILTER_MIXTURES)):
        streams = {source: source_batches(data[source]) for source in SOURCES}
        for name in names:
            for mode in MODES:
                summaries = simulate(streams, dict(zip(SOURCES, MIXTURES[name])), horizons, mode=mode)
                result["data"].append({"sample": label, "mixture": name, "mode": mode, "rank": 0, "world": 1,
                                       "checkpoints": summaries})
                print(label, name, mode, f"{summaries[-1]['error_inf_pp']:.3f} pp at {summaries[-1]['generated_positions']:,}",
                      f"in {summaries[-1]['wall_seconds']:.2f} s", flush=True)
                write_json(output / "convergence.json", result)
    for name in ("web20_code80",) if long_ranks else ():
        for rank in long_ranks:
            streams = {source: source_batches(layout[source], rank=rank, world=8) for source in SOURCES}
            for mode in MODES:
                summaries = simulate(streams, dict(zip(SOURCES, MIXTURES[name])), (50_000_000, PRODUCTION_RANK_POSITIONS),
                                     mode=mode)
                result["data"].append({"sample": "original", "mixture": name, "mode": mode, "rank": rank, "world": 8,
                                       "checkpoints": summaries})
                print("world=8", rank, name, mode, f"{summaries[-1]['error_inf_pp']:.3f} pp at {PRODUCTION_RANK_POSITIONS:,}",
                      f"in {summaries[-1]['wall_seconds']:.2f} s", flush=True)
                write_json(output / "convergence.json", result)
    result["wall_seconds"] = monotonic() - started
    write_json(output / "convergence.json", result)


def benchmark(base, output, threads, warmup, batches, repetitions):
    import psutil
    import torch
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit as loader
    from nanochat.pretrain_exposure import PretrainExposure
    from nanochat.tokenizer import get_tokenizer

    torch.set_num_threads(1)
    tokenizer_identity(base / "tokenizer")
    tokenizer = get_tokenizer()
    proc = psutil.Process()
    context, batch_size = 1024, 16
    layout, _, _ = lengths_for_sample(base, threads)
    streams = {source: source_batches(layout[source]) for source in SOURCES}
    generated = (warmup + batches) * context * batch_size
    matching_fields = ("fetched_tokens", "discarded_crop_tokens", "retained_packed_tokens", "buffered_tokens",
                       "fetched_document_occurrences", "packed_document_occurrences", "cropped_document_occurrences",
                       "buffered_document_occurrences")
    shifted_fields = {"generated_input_tokens": "executed_input_tokens",
                      "generated_target_tokens": "executed_target_tokens"}
    config = {"context": context, "batch_size": batch_size, "buffer_size": 1000,
              "tokenizer_batch_size": 128, "tokenizer_threads": threads, "torch_threads": 1,
              "warmup_batches": warmup, "timed_batches": batches, "repetitions": repetitions}
    report = {"config": config, "data": [], "summary": {}}
    for name in ("balanced", "web20_code80"):
        weights = dict(zip(SOURCES, MIXTURES[name]))
        mixture = [(k, v) for k, v in weights.items() if v > 0]
        expected = {mode: simulate(streams, weights, [generated], mode=mode)[0]["sources"] for mode in MODES}
        for rep in range(repetitions):
            for mode in MODES if rep % 2 == 0 else reversed(MODES):
                exposure = PretrainExposure(mixture, batch_size, context)
                generator = loader(tokenizer, batch_size, context, "train", mixture, device="cpu",
                                   tokenizer_threads=threads, exposure=exposure, scheduling_mode=mode)
                peak_rss = proc.memory_info().rss
                for _ in range(warmup):
                    next(generator)
                    exposure.execute_batch()
                    peak_rss = max(peak_rss, proc.memory_info().rss)
                start = monotonic()
                for _ in range(batches):
                    next(generator)
                    exposure.execute_batch()
                    peak_rss = max(peak_rss, proc.memory_info().rss)
                seconds = monotonic() - start
                total_batches = warmup + batches
                stats = exposure.checkpoint_stats(device="cpu", ddp=False, step=total_batches, global_batch_size=batch_size)
                generator.close()
                for key, actual in stats["sources"].items():
                    simulated = expected[mode][key]
                    if (any(actual[field] != simulated[field] for field in matching_fields)
                            or any(actual[field] != simulated[sim_field] for sim_field, field in shifted_fields.items())):
                        raise RuntimeError(f"Simulator and real loader disagree for {name}/{mode}/{key}")
                error_pp = 100 * max(abs(row["actual_input_minus_requested"]) for row in stats["sources"].values())
                run = {"mixture": name, "mode": mode, "repetition": rep + 1, "elapsed_seconds": seconds,
                       "timed_input_positions": batches * context * batch_size,
                       "input_positions_per_second": batches * context * batch_size / seconds,
                       "generated_positions": generated, "simulator_counts_match": True,
                       "error_inf_pp": error_pp, "peak_sampled_rss_bytes": peak_rss, "exposure_including_warmup": stats}
                report["data"].append(run)
                write_json(output / "benchmark.json", report)
                print(name, mode, rep + 1, f"{run['input_positions_per_second']:,.0f} positions/s",
                      f"{seconds:.2f} s, {error_pp:.2f} pp error", flush=True)
        medians = {mode: median(r["input_positions_per_second"] for r in report["data"]
                               if (r["mixture"], r["mode"]) == (name, mode)) for mode in MODES}
        report["summary"][name] = {"median_positions_per_second": medians,
                                   "delta_percent": 100 * (medians["crop_compensated"] / medians["fetched"] - 1)}
        write_json(output / "benchmark.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--only", choices=("simulation", "benchmark", "all"), default="all")
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--pilot", action="store_true", help="Run only the 100k and 1M simulation checkpoints")
    cli.add_argument("--long-ranks", type=int, nargs="+", default=(), help="Simulate these ranks of 8 at the production horizon")
    cli.add_argument("--warmup", type=int, default=8)
    cli.add_argument("--batches", type=int, default=32)
    cli.add_argument("--repetitions", type=int, default=3)
    args = cli.parse_args()
    if min(args.threads, args.batches, args.repetitions) <= 0 or args.warmup < 0:
        cli.error("Invalid thread or batch counts")
    if any(not 0 <= rank < 8 for rank in args.long_ranks) or len(set(args.long_ranks)) != len(args.long_ranks):
        cli.error("Provide distinct long-horizon ranks in [0, 7]")
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.base.resolve()
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    if args.only in {"simulation", "all"}:
        convergence(base, args.output, args.threads, HORIZONS[:2] if args.pilot else HORIZONS, args.long_ranks)
    if args.only in {"benchmark", "all"}:
        benchmark(base, args.output, args.threads, args.warmup, args.batches, args.repetitions)


if __name__ == "__main__":
    main()
