"""Prepare bounded validation samples from the official pretraining Parquet exports."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
from time import monotonic
from urllib.parse import urljoin

import pyarrow.parquet as pq
import requests

from nanochat.datapipe import build_source
from nanochat.tokenizer import get_tokenizer
from scripts.prepare_data import SOURCES, check_catalog


OFFICIAL_TOKENIZER = {
    "tokenizer.pkl": "38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459",
    "token_bytes.pt": "39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996",
}
SHARDS = {"fineweb": (0, 4), "finemath": (0, 17), "codeparrot": (0, 5)}
MAX_DOWNLOAD = 1_000_000_000


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def tokenizer_identity(directory):
    hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in OFFICIAL_TOKENIZER}
    if hashes != OFFICIAL_TOKENIZER:
        raise ValueError("Tokenizer artifacts differ from the official Stage 1 tokenizer")
    return hashes


class Transfers:
    def __init__(self, byte_limit):
        self.session = requests.Session()
        self.byte_limit = byte_limit
        self.downloaded = 0
        self.ranges = 0

    def request(self, url, byte_range=None):
        headers = {"Accept-Encoding": "identity"}
        if byte_range is not None:
            start, end = byte_range
            requested = end - start + 1
            if self.downloaded + requested > self.byte_limit:
                raise ValueError("Requested range exceeds the remaining sample download budget")
            headers["Range"] = f"bytes={start}-{end}"
        revision, resolver = None, None
        for _ in range(6):
            if not url.startswith("https://"):
                raise ValueError("Expected HTTPS from the catalog and its redirects")
            with self.session.get(url, headers=headers, stream=True, allow_redirects=False, timeout=(15, 60)) as response:
                if response.is_redirect:
                    if response.headers.get("X-Repo-Commit") and "/resolve/" in url:
                        revision, resolver = response.headers["X-Repo-Commit"], url
                    url = urljoin(url, response.headers["Location"])
                    continue
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Expected identity HTTP transfer encoding")
                if byte_range is not None:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if (response.status_code != 206 or not match
                            or tuple(map(int, match.groups()[:2])) != byte_range):
                        raise ValueError("Server did not honor the exact byte range; declined its response body")
                    size = int(match[3])
                    if int(response.headers.get("Content-Length", requested)) != requested:
                        raise ValueError("Invalid content length for a partial Parquet response")
                    self.ranges += 1
                    return self.read(response, requested, exact=True), size, revision, resolver
                if response.status_code != 200:
                    raise ValueError("Invalid catalog response")
                limit = min(64 * 1024, self.byte_limit - self.downloaded)
                if limit <= 0 or int(response.headers.get("Content-Length", 0)) >= limit:
                    raise ValueError("Catalog metadata exceeds its remaining byte allowance")
                payload = self.read(response, limit)
                if len(payload) == limit:
                    raise ValueError("Unexpectedly large catalog response")
                return json.loads(payload)
        raise ValueError("Too many redirects resolving official Parquet data")

    def read(self, response, maximum, *, exact=False):
        # Account for bytes even if a connection fails part-way through a body.
        payload = bytearray()
        while len(payload) < maximum:
            chunk = response.raw.read(min(64 * 1024, maximum - len(payload)))
            if not chunk:
                break
            self.downloaded += len(chunk)
            payload.extend(chunk)
        if exact and len(payload) != maximum:
            raise ValueError("Incomplete Parquet byte range")
        return bytes(payload)


class RangeFile(io.RawIOBase):
    """Read only the Parquet footer and requested column chunks."""
    def __init__(self, transfers, url, size):
        self.transfers, self.url, self.size = transfers, url, size
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.offset
        elif whence == io.SEEK_END:
            offset += self.size
        if offset < 0:
            raise ValueError("Negative seek in remote Parquet")
        self.offset = offset
        return offset

    def read(self, size=-1):
        size = min(size if size >= 0 else self.size, self.size - self.offset)
        if size <= 0:
            return b""
        block, remote_size, _, _ = self.transfers.request(self.url, (self.offset, self.offset + size - 1))
        if remote_size != self.size:
            raise ValueError("Remote Parquet size changed")
        self.offset += len(block)
        return block


def sample_part(transfers, info, text_field, documents, seed):
    def read():
        start_download = transfers.downloaded
        with RangeFile(transfers, info["resolved_url"], info["parquet_bytes"]) as remote:
            parquet = pq.ParquetFile(remote, pre_buffer=False)
            rng = random.Random(seed)
            candidates = list(range(parquet.num_row_groups))
            rng.shuffle(candidates)
            groups = []
            remaining = documents
            for group in candidates:
                if remaining <= 0:
                    break
                avail = parquet.metadata.row_group(group).num_rows
                count = min(avail, remaining)
                if count:
                    groups.append((group, count, avail))
                    remaining -= count
            info["groups"] = []
            for group, count, avail in sorted(groups):
                values = parquet.read_row_group(group, columns=[text_field], use_threads=False).column(text_field)
                indices = range(avail) if count == avail else sorted(rng.sample(range(avail), count))
                info["groups"].append({"index": group, "rows": avail, "sampled": count})
                for i in indices:
                    yield {text_field: values[i].as_py()}
        info["row_group_download_bytes"] = transfers.downloaded - start_download
        info["sampled_documents"] = documents - remaining
    return read


def plan_parts(transfers, registry, source, docs_per_shard, seed, saved):
    catalog = f"https://huggingface.co/api/datasets/{registry['repo']}/parquet/{registry['config']}/{registry['split']}"
    urls = None if saved else transfers.request(catalog)
    parts = []
    for idx in SHARDS[source]:
        if saved:
            info = next(item.copy() for item in saved if item["catalog_index"] == idx)
            revision = info["revision"]
            prefix = f"https://huggingface.co/datasets/{registry['repo']}/resolve/{revision}/{registry['config']}/"
            allowed_suffixes = [f"{split}/{idx:04d}.parquet" for split in (registry["split"], "partial-" + registry["split"])]
            if not re.fullmatch(r"[0-9a-f]{40}", revision) or info["resolved_url"] not in {prefix + name for name in allowed_suffixes}:
                raise ValueError("Pinned plan does not name the expected official Parquet shard")
            chunks, size, _, _ = transfers.request(info["resolved_url"], (0, 3))
        else:
            url = urls[idx]
            chunks, size, revision, resolver = transfers.request(url, (0, 3))
            if not resolver or not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("Could not identify the immutable official Parquet revision")
            pinned = re.sub(r"/resolve/[^/]+/", f"/resolve/{revision}/", resolver, count=1)
            info = {"catalog_index": idx, "catalog_url": url, "resolved_url": pinned,
                    "revision": revision, "parquet_bytes": size}
        if chunks != b"PAR1" or size != info["parquet_bytes"]:
            raise ValueError("Unexpected official Parquet file")
        parts.append((info, sample_part(transfers, info, registry["columns"][0], docs_per_shard, seed + idx)))
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="New or empty local sample directory")
    parser.add_argument("--tokenizer", default=Path.home() / ".cache/nanochat/tokenizer", type=Path)
    parser.add_argument("--docs-per-shard", default=10_000, type=int)
    parser.add_argument("--seed", default=433, type=int)
    parser.add_argument("--max-download-bytes", default=350_000_000, type=int)
    parser.add_argument("--pinned-plan", type=Path, help="Pin resolved URLs and sampling parameters from a previous sampling.json")
    args = parser.parse_args()
    if not 0 < args.max_download_bytes <= MAX_DOWNLOAD or args.docs_per_shard <= 0:
        parser.error("Require a positive sample size and download allowance of at most 1 GB")
    base = args.base.resolve()
    if base.exists() and (not base.is_dir() or any(base.iterdir())):
        parser.error("Choose a new or empty sample directory")
    old = json.loads(args.pinned_plan.read_text()) if args.pinned_plan else None
    if old:
        args.docs_per_shard, args.seed = old["docs_per_shard"], old["seed"]
    hashes = tokenizer_identity(args.tokenizer.resolve())
    base.mkdir(parents=True, exist_ok=True)
    (base / "tokenizer").symlink_to(args.tokenizer.resolve(), target_is_directory=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    tokenizer = get_tokenizer()
    print(f"Verified official tokenizer, BOS {tokenizer.get_bos_token_id()}", flush=True)
    transfers = Transfers(args.max_download_bytes)
    report = {"seed": args.seed, "docs_per_shard": args.docs_per_shard, "tokenizer": hashes,
              "sampling_method": "Seeded row-group order per catalog shard, uniform row sample within the final group; official preparation",
              "budget_bytes": transfers.byte_limit, "sources": {}}
    started = monotonic()
    try:
        for source, registry in SOURCES.items():
            before = transfers.downloaded
            saved = old["sources"][source]["shards"] if old else None
            parts = plan_parts(transfers, registry, source, args.docs_per_shard, args.seed, saved)
            spec = {"registry": source, "num_shards": len(parts), "validation_sample": True,
                    "sampling_seed": args.seed, "docs_per_shard": args.docs_per_shard}
            check_catalog("pretrain", source, spec)
            manifest = build_source(source, "pretrain", spec, parts, registry["fmt"], ["data/val"], num_workers=1)
            report["sources"][source] = {"repo": registry["repo"], "config": registry["config"], "split": registry["split"],
                "fingerprint": manifest["fingerprint"], "counts": manifest["counts"],
                "downloaded_bytes": transfers.downloaded - before, "shards": manifest["inputs"],
                "prepared_bytes": sum(output["bytes"] for output in manifest["outputs"])}
            write_json(base / "sampling.json", report)
    finally:
        report.update(downloaded_bytes=transfers.downloaded, partial_read_requests=transfers.ranges, wall_seconds=monotonic() - started)
        write_json(base / "sampling.json", report)
    print(f"Downloaded {transfers.downloaded:,} bytes; prepared sample in {base}")


if __name__ == "__main__":
    main()
