"""Create isolated Stage 1 storage, reusing only approved raw/task caches and tokenizer."""
import hashlib
import json
import os
from pathlib import Path
import shutil


def main():
    original = Path("/nfs/alili/cs433-nanochat")
    base = Path("/nfs/alili/nanochat-stage1")
    base.mkdir(exist_ok=True)
    for name in ["data", "tokenizer", "cache", "base_checkpoints", "chatsft_checkpoints"]:
        (base / name).mkdir(exist_ok=True)
    for name in ["raw", "task_data"]:
        path = base / name
        if path.exists():
            assert path.resolve() == (original / name).resolve(), path
        else:
            path.symlink_to(original / name, target_is_directory=True)
    expected = {
        "tokenizer.pkl": "38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459",
        "token_bytes.pt": "39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996",
    }
    for name, digest in expected.items():
        src, dst = original / "tokenizer" / name, base / "tokenizer" / name
        assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
        if not dst.exists():
            shutil.copy2(src, dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == digest
    Path("results/stage1_cluster").mkdir(parents=True, exist_ok=True)
    print(json.dumps({"base":str(base), "tokenizer":expected,
                      "free_gib":shutil.disk_usage(base).free/2**30},indent=2))


if __name__ == "__main__": main()
