"""Download catalog FineWeb shards 8..14 and record validated input provenance."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import pyarrow.parquet as pq
import requests

from scripts.download_edu_classifier import sha256


def main():
    endpoint = "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb/parquet/sample-10BT/train"
    response = requests.get(endpoint, timeout=60)
    response.raise_for_status()
    urls = response.json()
    assert len(urls) == 15
    reference = json.loads(Path("/nfs/alili/nanochat-stage1/data/fineweb_joint8/manifest.json").read_text())
    assert [item["url"] for item in reference["inputs"]] == urls[:8]
    raw = Path("/nfs/alili/cs433-nanochat/raw/HuggingFaceFW--fineweb/sample-10BT/train")
    assert raw.is_dir()

    def download(index):
        path = raw / f"{index:05d}.parquet"
        url = urls[index]
        if not path.exists():
            temporary = path.with_suffix(".parquet.download")
            for attempt in range(5):
                try:
                    with requests.get(url, stream=True, timeout=(30, 180)) as response:
                        response.raise_for_status()
                        with temporary.open("wb") as stream:
                            for chunk in response.iter_content(8 * 1024 * 1024):
                                stream.write(chunk)
                            stream.flush()
                            os.fsync(stream.fileno())
                    parquet = pq.ParquetFile(temporary)
                    assert "text" in parquet.schema.names
                    temporary.replace(path)
                    break
                except (requests.RequestException, OSError):
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
        parquet = pq.ParquetFile(path)
        assert "text" in parquet.schema.names
        result = {"index": index, "name": path.name, "url": url, "bytes": path.stat().st_size,
                  "sha256": sha256(path), "rows": parquet.metadata.num_rows}
        print(json.dumps(result), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        inputs = list(pool.map(download, range(8, 15)))
    manifest = {"registry": "fineweb", "config": "sample-10BT", "start_shard": 8, "num_shards": 7,
                "catalog_endpoint": endpoint, "inputs": inputs, "raw_records": sum(r["rows"] for r in inputs)}
    output = Path("results/edu-remaining7-download.json")
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output)
    print("DOWNLOAD_COMPLETE", manifest["raw_records"], flush=True)


if __name__ == "__main__":
    main()
