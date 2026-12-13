"""Measure the real CPU pretraining loader in isolated, memory-guarded workers."""
import argparse
from array import array
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep

import psutil

from scripts.sample_crop_compensation import write_json
from scripts.simulate_crop_compensation import SIMULATOR_MODES, simulate, source_batches
from scripts.validate_crop_compensation import MIXTURES, SOURCES, filter_web, lengths_for_sample


B, T = 16, 1024
POSITIONS = B * T
MIB = 1024**2
SOFT_RSS = 2350 * MIB
HARD_RSS = 2650 * MIB
MIN_AVAILABLE = 2500 * MIB
HARD_AVAILABLE = 1900 * MIB
MAX_SWAP_OUT = 24 * MIB
SHORT = (*[name for name in MIXTURES if name in
           {"balanced", "web40_code60", "web20_code80", "web60_math20_code20"}],
         "pure_web", "pure_code")
LENGTHS = {**MIXTURES, "pure_web": (1, 0, 0), "pure_code": (0, 0, 1)}
TOKEN_METRICS = ("fetched_tokens", "retained_packed_tokens", "discarded_crop_tokens", "buffered_tokens",
                 "capped_buffered_tokens", "fetched_document_occurrences", "packed_document_occurrences",
                 "cropped_document_occurrences", "buffered_document_occurrences")


def write_snapshot(path, state):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, state)
    temporary.replace(path)


class MeasuredTokenizer:
    def __init__(self, tokenizer, proc, compact):
        self.tokenizer, self.proc = tokenizer, proc
        self.compact = compact
        self.max_rss = self.max_increase = self.max_tokens = 0

    def get_bos_token_id(self):
        return self.tokenizer.get_bos_token_id()

    def encode(self, texts, **kwargs):
        before = self.proc.memory_info().rss
        docs = self.tokenizer.encode(texts, **kwargs)
        after = self.proc.memory_info().rss
        self.max_rss = max(self.max_rss, after)
        self.max_increase = max(self.max_increase, after - before)
        self.max_tokens = max(self.max_tokens, sum(map(len, docs)))
        if self.compact:
            # Benchmark only. Tokenization still uses the official tokenizer.
            docs = [array("I", doc) for doc in docs]
            self.max_rss = max(self.max_rss, self.proc.memory_info().rss)
        return docs


def memory_estimate(documents, *, count_owned_ints=False):
    """Account list slots exactly and estimate uncached PyLongs by a stride sample."""
    slots = sum(map(sys.getsizeof, documents))
    if documents and isinstance(documents[0], array):
        return {"array_bytes": slots, "sampled_tokens": 0, "int_bytes_per_token": 0}
    if count_owned_ints:
        count = sum(map(len, documents))
        owned = sum(token > 256 for doc in documents for token in islice(doc, 1, None))
        return {"list_bytes": slots, "counted_tokens": count,
                "int_bytes_per_token": sys.getsizeof(257) * owned / count if count else 0}
    count = total = 0
    for doc in documents[::max(1, len(documents) // 32)]:
        for token in doc[::max(1, len(doc) // 64)]:
            count += 1
            total += sys.getsizeof(token) if token > 256 else 0
    return {"list_bytes": slots, "sampled_tokens": count, "int_bytes_per_token": total / count if count else 0}


def worker(config, output):
    started = monotonic()
    import gc

    import torch
    from nanochat import dataloader
    from nanochat.pretrain_exposure import PretrainExposure
    from nanochat.tokenizer import get_tokenizer

    os.environ["NANOCHAT_BASE_DIR"] = config["base"]
    torch.set_num_threads(1)
    proc = psutil.Process()
    swap_start = psutil.swap_memory().sout
    if config.get("filtered"):
        list_files = dataloader.list_parquet_files

        def sample_files(source, split):
            return config["filtered"] if (source, split) == ("fineweb", "train") else list_files(source, split)

        dataloader.list_parquet_files = sample_files
    weights = config["weights"]
    mixture = [(key, weights[key]) for key in SOURCES if weights[key] > 0]
    compact = config.get("storage") == "uint32"
    if compact and array("I").itemsize != 4:
        raise RuntimeError("The compact storage probe requires 32-bit unsigned integers")
    digest = sha256() if config.get("storage") else None
    tokenizer = MeasuredTokenizer(get_tokenizer(), proc, compact)
    exposure = PretrainExposure(mixture, B, T)
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, B, T, "train", mixture, device="cpu", tokenizer_threads=2, exposure=exposure,
        scheduling_mode=config["mode"],
    )
    report = {**config, "setup_seconds": monotonic() - started, "start_rss": proc.memory_info().rss,
              "start_available": psutil.virtual_memory().available, "checkpoints": []}
    completed = 0
    previous = 0
    peak = report["start_rss"]
    minimum_available = report["start_available"]
    reason = "completed"
    guard_trigger = None
    window_start = monotonic()
    for stop in config["batch_checkpoints"]:
        while completed < stop:
            rss = proc.memory_info().rss
            available = psutil.virtual_memory().available
            if rss >= SOFT_RSS:
                guard_trigger = "worker_rss"
            elif available < MIN_AVAILABLE:
                guard_trigger = "available_memory"
            elif psutil.swap_memory().sout - swap_start > MAX_SWAP_OUT:
                guard_trigger = "system_swap_writes"
            if guard_trigger is not None:
                reason = "memory_guard"
                break
            # Consume only the generated batch's accounting. There is no model or optimizer.
            x, y, state = next(loader)
            exposure.execute_batch()
            if digest is not None:
                digest.update(x.numpy().tobytes())
                digest.update(y.numpy().tobytes())
            completed += 1
            rss = proc.memory_info().rss
            peak = max(peak, rss, tokenizer.max_rss)
            minimum_available = min(minimum_available, available)
        elapsed = monotonic() - window_start
        if completed > previous:
            spot = exposure.checkpoint_stats(device="cpu", ddp=False, step=completed, global_batch_size=B,
                                             report_capped_buffer=True)
            metrics = memory_estimate(exposure.buffer[0], count_owned_ints=digest is not None)
            metrics["estimated_physical_buffer_bytes"] = metrics["array_bytes"] if compact else int(
                metrics["list_bytes"] + metrics["int_bytes_per_token"] * spot["totals"]["buffered_tokens"])
            checkpoint = {"generated_positions": completed * POSITIONS, "window_batches": completed - previous,
                          "window_seconds": elapsed, "positions_per_second": (completed - previous) * POSITIONS / elapsed,
                          "seconds_per_batch": elapsed / (completed - previous), "rss_bytes": rss,
                          "peak_sampled_rss_bytes": peak, "minimum_available_bytes": minimum_available,
                          "memory_estimate": metrics, "stats": spot, "loader_state": state,
                          "tokenizer_max_return_rss": tokenizer.max_rss, "tokenizer_max_rss_increase": tokenizer.max_increase,
                          "tokenizer_max_refill_tokens": tokenizer.max_tokens}
            if digest is not None:
                checkpoint["batch_tokens_sha256"] = digest.hexdigest()
            report["checkpoints"].append(checkpoint)
            write_snapshot(output, report)
        if reason != "completed":
            break
        previous = completed
        window_start = monotonic()
    report.update(status=reason, wall_seconds=monotonic() - started)
    if guard_trigger is not None:
        report["guard_trigger"] = guard_trigger
    before = proc.memory_info().rss
    loader.close()
    exposure.buffer = None
    gc.collect()
    report.update(rss_before_release=before, rss_after_release=proc.memory_info().rss,
                  swap_out_delta=psutil.swap_memory().sout - swap_start)
    write_snapshot(output, report)


def filtered_files(base, layout, target):
    import pyarrow as pa
    import pyarrow.parquet as pq

    target.mkdir(exist_ok=True)
    result = []
    paths = sorted((base / "data/fineweb/train").glob("*.parquet"))
    for source, lengths in zip(paths, layout["fineweb"], strict=True):
        path = target / source.name
        original = pq.ParquetFile(source)
        with pq.ParquetWriter(path, pa.schema([("text", pa.string())])) as writer:
            for i, group in enumerate(lengths):
                rows = original.read_row_group(i, columns=["text"], use_threads=False)
                writer.write_table(rows.filter(pa.array([length <= T for length in group])))
        result.append(str(path))
    return result


def run_worker(config, directory):
    cp, rp, lp = (directory / name for name in ("config.json", "run.json", "console.log"))
    rp.unlink(missing_ok=True)
    write_json(cp, config)
    start = monotonic()
    supervisor_peak = 0
    supervisor_stop = None
    with lp.open("w") as logs:
        with subprocess.Popen([sys.executable, "-m", "scripts.benchmark_capped_crop_loader",
                               "--worker", str(cp), str(rp)], stdout=logs, stderr=logs,
                              env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}) as child:
            proc = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    rss = proc.memory_info().rss
                except psutil.NoSuchProcess:
                    break
                supervisor_peak = max(supervisor_peak, rss)
                if rss > HARD_RSS:
                    supervisor_stop = "worker_rss"
                elif psutil.virtual_memory().available < HARD_AVAILABLE:
                    supervisor_stop = "available_memory"
                if supervisor_stop is not None:
                    child.terminate()
                    break
                sleep(.15)
    if child.returncode and not supervisor_stop:
        raise RuntimeError(lp.read_text())
    report = json.loads(rp.read_text()) if rp.exists() else {**config, "checkpoints": []}
    report.update(supervisor_wall_seconds=monotonic() - start, supervisor_peak_rss=supervisor_peak)
    if supervisor_stop:
        report["status"] = "supervisor_memory_guard"
        report["guard_trigger"] = supervisor_stop
    return report


def verify(run, streams):
    checkpoints = run["checkpoints"]
    if not checkpoints:
        return
    expected = simulate(streams, run["weights"], [row["generated_positions"] for row in checkpoints],
                        mode=run["mode"], credit_diagnostics=True)
    for observed, target in zip(checkpoints, expected, strict=True):
        for key, stats in observed["stats"]["sources"].items():
            sim = target["sources"][key]
            state = observed["loader_state"]
            if (any(stats[k] != sim[k] for k in TOKEN_METRICS)
                    or stats["executed_input_tokens"] != sim["generated_input_tokens"]
                    or stats["executed_target_tokens"] != sim["generated_target_tokens"]
                    or state["tokens"][key] != sim["fetched_tokens"]
                    or state["sources"][key]["epoch"] - 1 != sim["stream_restarts"]
                    or (run["mode"] == "capped_crop_compensated"
                        and (state["effective_tokens"][key] != sim["scheduling_tokens"]
                             or state["capped_buffered_tokens"][key] != sim["capped_buffered_tokens"]))):
                raise RuntimeError(f"Real loader deviates from simulator: {run['name']}/{run['mode']}/{key}")
        observed["simulator_match"] = True
        observed["error_inf_pp"] = target["error_inf_pp"]
        observed["stream_restarts"] = {key: row["epoch"] - 1 for key, row in observed["loader_state"]["sources"].items()}


def batches_at(tokens):
    return (tokens + POSITIONS - 1) // POSITIONS


def matched_weights(streams, horizon):
    baseline = dict(zip(SOURCES, MIXTURES["web20_code80"]))
    target = simulate(streams, baseline, [horizon], mode="capped_crop_compensated")[0]["sources"]["codeparrot"]["input_proportion"]
    best = (1., None)
    low, high = 0.0, 1.0
    for _ in range(15):
        code = (low + high) / 2
        weights = dict(zip(SOURCES, (1 - code, 0, code)))
        actual = simulate(streams, weights, [horizon])[0]["sources"]["codeparrot"]["input_proportion"]
        if abs(actual - target) < best[0]:
            best = abs(actual - target), weights
        if actual < target:
            low = code
        else:
            high = code
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("long", "short", "filtered", "matched", "storage"), default="short")
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.worker:
        config, target = args.worker
        worker(json.loads(config.read_text()), target)
        return
    if not args.base or not args.output or args.output.exists() or args.repetitions < 1:
        parser.error("Provide --base, a fresh --output path, and positive repetitions")
    base = args.base.resolve()
    if not (base / "lengths.npz").is_file():
        parser.error("The existing length cache is required")
    layout, identity, _ = lengths_for_sample(base, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cs433-capped-loader-") as temp:
        folder = Path(temp)
        filtered = None
        filter_stats = None
        if args.phase == "filtered":
            filtered = filtered_files(base, layout, folder / "filtered")
            layout, filter_stats = filter_web(layout, T)
        streams = {name: source_batches(layout[name]) for name in SOURCES}
        horizon = batches_at(10_000_000) * POSITIONS
        names = SHORT if args.phase == "short" else ("balanced", "web20_code80") if args.phase == "long" else ("web20_code80",)
        checkpoints = [8, 40, 72] if args.phase == "short" else [8, 64, 306, 611]
        if args.phase == "long":
            checkpoints += [batches_at(n) for n in (20_000_000, 30_000_000, 40_000_000, 50_000_000)]
        modes = {"matched": ("fetched",), "storage": ("capped_crop_compensated",)}.get(args.phase, SIMULATOR_MODES)
        matched = matched_weights(streams, horizon) if args.phase == "matched" else None
        runs = []
        report = {"identity": identity, "phase": args.phase, "batch_size": B, "context": T,
                  "tokenizer_threads": 2, "refill_batch_size": 128, "buffer_size": 1000,
                  "soft_rss_bytes": SOFT_RSS, "hard_rss_bytes": HARD_RSS, "min_available_bytes": MIN_AVAILABLE,
                  "hard_available_bytes": HARD_AVAILABLE, "swap_out_limit_bytes": MAX_SWAP_OUT, "runs": runs}
        if filter_stats is not None:
            report["fineweb_filter"] = filter_stats
        for name in names:
            repetitions = args.repetitions if args.phase == "short" else 2 if args.phase == "storage" else 1
            for repetition in range(repetitions):
                for mode in modes if repetition % 2 == 0 else reversed(modes):
                    config = {"name": name, "mode": mode, "repetition": repetition + 1, "base": str(base),
                              "filtered": filtered, "weights": matched or dict(zip(SOURCES, LENGTHS[name])),
                              "batch_checkpoints": checkpoints}
                    if args.phase == "storage":
                        config["storage"] = ("list", "uint32")[repetition]
                    run = run_worker(config, folder)
                    verify(run, streams)
                    runs.append(run)
                    write_snapshot(args.output, report)
                    end = run["checkpoints"][-1] if run["checkpoints"] else {}
                    print(name, mode, repetition + 1, run["status"], end.get("generated_positions", 0),
                          f"{run['supervisor_peak_rss']/MIB:.0f} MiB", flush=True)
        if args.phase == "storage":
            reference = {p["generated_positions"]: p for p in runs[0]["checkpoints"]}
            for observed in runs[1]["checkpoints"]:
                previous = reference.get(observed["generated_positions"])
                if previous is not None:
                    observed["list_parity"] = all(observed[key] == previous[key]
                                                  for key in ("batch_tokens_sha256", "loader_state", "stats"))
                    if not observed["list_parity"]:
                        raise RuntimeError("Compact buffer probe diverged from list-backed batches")
            write_snapshot(args.output, report)


if __name__ == "__main__":
    main()
