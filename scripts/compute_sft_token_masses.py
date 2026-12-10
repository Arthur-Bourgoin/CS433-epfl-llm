"""Cache content lengths and supervised target counts for prepared SFT sources."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


DEFAULT_SOURCES = ("gsm8k", "tinygsm", "metamathqa", "mbpp", "magicoder", "smoltalk")
CACHE_VERSION = 1
# Bump when conversation selection/order, retained length, or supervision
# semantics change outside the hashed dependencies below.
COUNTING_VERSION = 1
ROOT = Path(__file__).resolve().parents[1]


def render_candidate(tokenizer, conversation, row_capacity):
    # The renderer truncates by slicing both lists at the end. Request one
    # extra position to detect truncation, then keep exactly the SFT prefix.
    ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_capacity + 1)
    if len(ids) > row_capacity:
        return ids[:row_capacity], mask[:row_capacity], True
    return ids, mask, False


def conversation_counts(tokenizer, conversation, row_capacity):
    ids, mask, truncated = render_candidate(tokenizer, conversation, row_capacity)
    return len(ids), sum(mask[1:]), truncated


def implementation_identity():
    from nanochat.datapipe import sha256_file

    return {
        "counting_version": COUNTING_VERSION,
        "tiktoken_version": version("tiktoken"),
        "source_sha256": {
            path: sha256_file(ROOT / path)
            for path in (
                "nanochat/tokenizer.py",
                "tasks/common.py",
                "tasks/customjson.py",
                "tasks/registry.py",
            )
        },
    }


def _file_revision(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _save_cache(path, metadata, content_lengths, supervised_counts):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False)
    temporary = Path(tmp.name)
    try:
        with tmp:
            np.savez_compressed(
                tmp,
                metadata=json.dumps(metadata, sort_keys=True),
                content_lengths=content_lengths,
                supervised_counts=supervised_counts,
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _summarize(content_lengths, supervised_counts, truncated):
    n = len(content_lengths)
    content = int(content_lengths.sum(dtype=np.uint64))
    supervised = int(supervised_counts.sum(dtype=np.uint64))
    zero_supervision = int(np.count_nonzero(supervised_counts == 0))
    return {
        "total_content_tokens": content,
        "total_supervised_targets": supervised,
        "mean_content_length": content / n,
        "mean_supervised_targets": supervised / n,
        "supervision_density": supervised / content,
        "content_length_percentiles": dict(zip(
            ("p50", "p90", "p95", "p99"),
            np.percentile(content_lengths, [50, 90, 95, 99]).tolist(),
        )),
        "truncated_conversations": truncated,
        "truncated_percent": 100 * truncated / n,
        "zero_supervision_conversations": zero_supervision,
        "zero_supervision_percent": 100 * zero_supervision / n,
    }


def _cache_spec(source, context_length, cache_dir):
    from nanochat.common import get_base_dir
    from nanochat.datapipe import read_manifest, sha256_file, source_root

    if source in {"", ".", ".."} or Path(source).name != source or "\\" in source:
        raise ValueError(f"Expected a prepared source name, got {source!r}")
    if not 0 < context_length < np.iinfo(np.uint32).max:
        raise ValueError("Context length must be positive and fit with one extra position in uint32")
    root = Path(source_root(source, "sft"))
    train_path = root / "train.jsonl"
    manifest_path = root / "manifest.json"
    tokenizer_path = Path(get_base_dir()) / "tokenizer" / "tokenizer.pkl"
    inputs = (manifest_path, train_path, tokenizer_path)
    revisions = [_file_revision(path) for path in inputs]

    manifest = read_manifest(source, "sft")
    train_hash = sha256_file(train_path)
    train_output = next((entry for entry in manifest["outputs"] if entry["file"] == "train.jsonl"), None)
    if train_output is None or train_output["content_sha256"] != train_hash:
        raise ValueError(f"{train_path} does not match the prepared manifest. Restore or rebuild the source.")
    identity = {
        "cache_version": CACHE_VERSION,
        "source": source,
        "registry": manifest["spec"]["registry"],
        "manifest_fingerprint": manifest["fingerprint"],
        "train_sha256": train_hash,
        "train_conversations": manifest["counts"]["train"],
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "context_length": context_length,
        "implementation": implementation_identity(),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"{source}-ctx{context_length}-{key}.npz"

    def check_inputs():
        if [_file_revision(file) for file in inputs] != revisions:
            raise RuntimeError(f"Prepared data or tokenizer changed while reading {source!r}. Retry with stable inputs.")

    return path, identity, train_path, check_inputs


def _read_cache(path, identity):
    with np.load(path, allow_pickle=False) as cache:
        metadata = json.loads(cache["metadata"].item())
        content = cache["content_lengths"]
        supervised = cache["supervised_counts"]
    if metadata["identity"] != identity:
        raise ValueError(f"Cache identity mismatch in {path}")
    expected_shape = (identity["train_conversations"],)
    if any(a.shape != expected_shape or a.dtype.kind != "u" for a in (content, supervised)):
        raise ValueError(f"Invalid token count arrays in {path}")
    if (np.any(content == 0) or np.any(content > identity["context_length"] + 1)
            or np.any(supervised >= content)
            or int(content.sum()) != metadata["summary"]["total_content_tokens"]
            or int(supervised.sum()) != metadata["summary"]["total_supervised_targets"]):
        raise ValueError(f"Invalid token counts or totals in {path}")
    return metadata, content, supervised


def load_cached_token_masses(source, context_length, cache_dir):
    """Read an existing validated cache. Never compute or write a cache."""
    path, identity, _, check_inputs = _cache_spec(source, context_length, cache_dir)
    result = _read_cache(path, identity)
    check_inputs()
    return result


def cache_source(source, context_length, cache_dir):
    """Return (cache path, metadata, reused) for one prepared source."""
    from nanochat.tokenizer import get_tokenizer
    from tasks.registry import build_task

    path, identity, train_path, check_inputs = _cache_spec(source, context_length, cache_dir)
    if path.is_file():
        metadata, _, _ = _read_cache(path, identity)
        check_inputs()
        return path, metadata, True

    train, _ = build_task(source)
    n = len(train)
    if not n or n != identity["train_conversations"]:
        raise ValueError(f"{train_path} contains {n} conversations. Expected {identity['train_conversations']} nonempty rows.")

    tokenizer = get_tokenizer()
    row_capacity = context_length + 1
    dtype = np.min_scalar_type(row_capacity)
    content_lengths = np.empty(n, dtype=dtype)
    supervised_counts = np.empty(n, dtype=dtype)
    truncated = 0
    try:
        for i in range(n):
            length, count, was_truncated = conversation_counts(tokenizer, train[i], row_capacity)
            content_lengths[i] = length
            supervised_counts[i] = count
            truncated += was_truncated
    finally:
        # CustomJSON opens a lazy per-process handle and has no close method.
        if train._file is not None:
            train._file.close()

    metadata = {
        "identity": identity,
        "prepared_train_path": str(train_path.resolve()),
        "summary": _summarize(content_lengths, supervised_counts, truncated),
    }
    check_inputs()
    _save_cache(path, metadata, content_lengths, supervised_counts)
    return path, metadata, False


def main():
    # nanochat.common detects CUDA at import time. This command uses only CPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=",".join(DEFAULT_SOURCES),
                        help="comma-separated prepared source names (default: all six catalog names)")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="SFT context length (default: 1024)")
    parser.add_argument("--cache-dir", type=Path, help="cache directory (default: under NANOCHAT_BASE_DIR)")
    parser.add_argument("--output", type=Path, help="optional JSON summary for all requested sources")
    args = parser.parse_args()

    from nanochat.common import get_base_dir

    sources = list(dict.fromkeys(source.strip() for source in args.only.split(",")))
    cache_dir = args.cache_dir or Path(get_base_dir()) / "cache" / "sft_token_masses"
    rows = []
    for source in sources:
        try:
            cache_path, metadata, reused = cache_source(source, args.max_seq_len, cache_dir)
        except FileNotFoundError as e:
            parser.exit(1, f"Missing local input: {e.filename}. Point NANOCHAT_BASE_DIR to the prepared data and tokenizer.\n")
        except (ValueError, RuntimeError) as e:
            parser.exit(1, f"{source}: {e}\n")
        n = metadata["identity"]["train_conversations"]
        s = metadata["summary"]
        print(f"{source} ({'reused' if reused else 'computed'}): {n:,} conversations, "
              f"{s['total_content_tokens']:,} content tokens, {s['total_supervised_targets']:,} supervised targets")
        print(f"  Per conversation: {s['mean_content_length']:.2f} content tokens, "
              f"{s['mean_supervised_targets']:.2f} supervised targets. Density: {s['supervision_density']:.2%}")
        percentiles = ", ".join(f"{p}={value:g}" for p, value in s["content_length_percentiles"].items())
        print(f"  Retained length: {percentiles}")
        print(f"  Truncated: {s['truncated_conversations']:,} ({s['truncated_percent']:.2f}%). "
              f"Zero supervised targets: {s['zero_supervision_conversations']:,} ({s['zero_supervision_percent']:.2f}%).")
        print(f"  Cache: {cache_path}")
        rows.append({"cache_path": str(cache_path.resolve()), **metadata})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
