"""Download the pinned official FineWeb-Edu classifier, never the FineWeb-Edu corpus."""
import argparse
import hashlib
import json
from pathlib import Path

REPO = "HuggingFaceFW/fineweb-edu-classifier"
REVISION = "284663cbb2dabf9bda30d8f8cc49601251ee1631"
FILES = ["README.md", "config.json", "model.safetensors", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force-download", action="store_true", help="Replace incomplete local downloads from the pinned revision")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, revision=REVISION, local_dir=str(args.output),
                      allow_patterns=FILES, max_workers=2, force_download=args.force_download)
    metadata = {"repo": REPO, "revision": REVISION, "parameters": 109483009,
                "files": {name: {"sha256": sha256(args.output/name), "bytes": (args.output/name).stat().st_size}
                          for name in FILES}}
    (args.output / "download_manifest.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__": main()
