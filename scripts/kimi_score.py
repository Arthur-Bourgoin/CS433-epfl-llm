"""Resumeable local Kimi judging; only document hashes and decisions become filters."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import signal
import time

import httpx
import pyarrow.parquet as pq


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def excerpt(text, max_chars=12000):
    if len(text) <= max_chars:
        return text
    part = max_chars // 3
    middle = len(text) // 2
    return (text[:part] + "\n[...middle excerpt...]\n" + text[middle-part//2:middle+part//2]
            + "\n[...end excerpt...]\n" + text[-part:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int, default=128, help="0 = all four raw FineWeb shards")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--prefilter", action="store_true")
    parser.add_argument("--wall-seconds", type=int, default=0)
    args = parser.parse_args()
    prompt = Path("configs/selection/kimi_prompt.txt").read_text()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(args.database)
    connection.execute("CREATE TABLE IF NOT EXISTS scores (hash TEXT PRIMARY KEY, result TEXT NOT NULL)")
    config = {"prompt": prompt, "model": "/vast/SHARED/models/Kimi-K2.5", "temperature": 0,
              "max_tokens": 64, "max_document_chars": 12000, "thinking": False,
              "active_params": 32_000_000_000}
    config.update(partition_index=args.partition_index, partitions=args.partitions,
                  prefilter=args.prefilter)
    assert 0 <= args.partition_index < args.partitions
    config_hash = key(json.dumps(config, sort_keys=True))
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    old = connection.execute("SELECT value FROM metadata WHERE key='config_hash'").fetchone()
    if old and old[0] != config_hash:
        raise ValueError("Scoring settings changed; use a different cache")
    connection.execute("INSERT OR IGNORE INTO metadata VALUES ('config_hash', ?)", (config_hash,))
    connection.commit()
    stopped = False
    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    client = httpx.Client(timeout=600, trust_env=False)
    schema = {"type": "object", "properties": {name: {"type": "integer", "minimum": 0, "maximum": high}
              for name, high in [("quality", 3), ("relevance", 3), ("keep", 1)]},
              "required": ["quality", "relevance", "keep"], "additionalProperties": False}

    def judge(item):
        digest, text = item
        response = client.post(args.url + "/v1/chat/completions", json={
            "model": "kimi-local", "messages": [{"role": "system", "content": prompt},
                {"role": "user", "content": "Assess this document:\n<document>\n" + excerpt(text) + "\n</document>"}],
            "temperature": 0, "seed": 42, "max_tokens": 64,
            "chat_template_kwargs": {"thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "selection", "schema": schema}}})
        response.raise_for_status()
        payload = response.json()
        if payload["choices"][0]["finish_reason"] != "stop":
            raise ValueError(f"Incomplete judge output: {payload}")
        decision = json.loads(payload["choices"][0]["message"]["content"])
        for field, high in [("quality", 3), ("relevance", 3), ("keep", 1)]:
            if type(decision[field]) is not int or not 0 <= decision[field] <= high:
                raise ValueError(decision)
        decision["keep"] = int(decision["quality"] >= 2 and decision["relevance"] >= 1)
        return digest, {"decision": decision, "usage": payload["usage"]}

    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    shards = sorted((base / "raw/HuggingFaceFW--fineweb/sample-10BT/train").glob("*.parquet"))[:4]
    if len(shards) != 4:
        raise ValueError("Expected existing four raw FineWeb shards")
    start = time.monotonic()
    processed = 0
    pending = []
    seen = set()
    checkpoint_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    checkpoint_total = checkpoint_kept = 0
    for (value,) in connection.execute("SELECT result FROM scores"):
        saved = json.loads(value)
        checkpoint_total += 1
        checkpoint_kept += saved["decision"]["keep"]
        for field in checkpoint_usage:
            checkpoint_usage[field] += saved["usage"][field]
    def save_progress(final=False):
        elapsed = time.monotonic() - start
        report = {"config": config, "config_hash": config_hash, "documents_scored": checkpoint_total,
                  "kept": checkpoint_kept, "usage": checkpoint_usage,
                  "data_flops": 2 * config["active_params"] * sum(checkpoint_usage.values()),
                  "new_documents": processed, "wall_seconds": elapsed,
                  "new_documents_per_second": processed / elapsed if elapsed else None,
                  "status": "stopped" if stopped else ("finished" if final else "running")}
        temporary = args.output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)
    def flush():
        nonlocal processed, checkpoint_total, checkpoint_kept
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for digest, result in pool.map(judge, pending):
                connection.execute("INSERT INTO scores VALUES (?,?)", (digest, json.dumps(result)))
                processed += 1
                checkpoint_total += 1
                checkpoint_kept += result["decision"]["keep"]
                for field in checkpoint_usage:
                    checkpoint_usage[field] += result["usage"][field]
                connection.commit()
        connection.commit()
        pending.clear()
        save_progress()
        print(f"Scored {processed} new documents in {time.monotonic()-start:.1f}s", flush=True)
    stop = False
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1024, columns=["text", "token_count", "language_score"]):
            for record in batch.to_pylist():
                if stopped or (args.wall_seconds and time.monotonic() - start >= args.wall_seconds):
                    stopped = stop = True
                    break
                text = record["text"]
                digest = key(text)
                if int(digest[:16], 16) % args.partitions != args.partition_index:
                    continue
                if args.prefilter:
                    from my_filters import (length_min_tokens_704, length_max_tokens_2048,
                                            language_score_093, alphabetic_fraction_090, repetition_max_008)
                    if not (length_min_tokens_704(text, record) and length_max_tokens_2048(text, record)
                            and language_score_093(text, record) and alphabetic_fraction_090(text, record)
                            and repetition_max_008(text, record)):
                        continue
                if digest in seen or connection.execute("SELECT 1 FROM scores WHERE hash=?", (digest,)).fetchone():
                    continue
                seen.add(digest)
                pending.append((digest, text))
                if args.limit and processed + len(pending) >= args.limit:
                    stop = True
                    break
                if len(pending) >= args.concurrency * 2:
                    flush()
            if stop:
                break
        if stop:
            break
    if pending and not stopped:
        flush()
    save_progress(final=True)
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    kept = total = 0
    for (value,) in connection.execute("SELECT result FROM scores"):
        result = json.loads(value)
        total += 1
        kept += result["decision"]["keep"]
        for field in usage:
            usage[field] += result["usage"][field]
    elapsed = time.monotonic() - start
    report = {"config": config, "config_hash": config_hash, "documents_scored": total,
              "kept": kept, "retention": kept / total if total else None, "usage": usage,
              "data_flops": 2 * config["active_params"] * sum(usage.values()),
              "new_documents": processed, "wall_seconds": elapsed,
              "new_documents_per_second": processed / elapsed,
              "projection_seconds_4188430_docs": 4188430 * elapsed / processed if processed else None}
    # Preserve the resumable progress report, including partition and stop status.
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
