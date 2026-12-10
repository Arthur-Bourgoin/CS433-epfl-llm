"""Read-only audit of historical code and immutable V checkpoints before launch."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from datetime import datetime, timezone

from scripts.variance_plan import ROOT, write


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    plan = json.loads((ROOT / "plan.json").read_text())
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    archive = Path("/nfs/alili/cs433-mixture-variance-source.tar.gz")
    protected = ["nanochat/compute.py", "nanochat/inference.py", "nanochat/execution.py", "nanochat/datapipe.py",
                 "scripts/prepare_data.py", "tasks/eval_suite.py", "solvers/default.py", "nanochat/engine.py",
                 "scripts/chat_rl.py", "nanochat/rl.py", "nanochat/rl_exclude.json", "nanochat/optim.py",
                 "nanochat/tokenizer.py", "scripts/tok_train.py", "scripts/evaluate.py"]
    protected += [f"tasks/{name}.py" for name in ["gsm8k", "mbpp", "metamath", "tinygsm", "smoltalk", "magicoder"]]
    compared = {}
    mismatches = []
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            relative = member.name.partition("/")[2]
            relevant = (relative.startswith(("nanochat/", "tasks/", "solvers/", "data/val/"))
                        or relative in ["scripts/base_train.py", "scripts/chat_sft.py", "scripts/evaluate.py",
                                        "scripts/prepare_data.py", "scripts/tok_train.py", "pyproject.toml", "uv.lock"]
                        or relative in protected)
            if not relevant:
                continue
            old = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
            new = sha(Path(relative)) if Path(relative).is_file() else None
            compared[relative] = {"historical": old, "current": new, "equal": old == new}
            if old != new:
                mismatches.append(relative)
    assert all(name in compared for name in protected), "Protected file missing from archive audit"
    assert not mismatches, f"Historical training/evaluation code differs: {mismatches}"
    checkpoint_files = {}
    available = []
    selected_pre = set(plan["sft_parents"])
    selected_final = set(plan["inference_parents"])
    for parent in plan["population"]:
        pre = base / "base_checkpoints" / f"rayane_{parent}"
        final = base / "chatsft_checkpoints" / f"rayane_{parent}"
        files = [pre / "model_007246.pt", pre / "meta_007246.json",
                 *[pre / f"optim_007246_rank{rank}.pt" for rank in range(8)],
                 final / "model_000148.pt", final / "meta_000148.json"]
        assert all(p.is_file() and p.stat().st_size > 0 for p in files), parent
        available.append(parent)
        pre_meta = json.loads((pre / "meta_007246.json").read_text())
        sft_meta = json.loads((final / "meta_000148.json").read_text())
        assert pre_meta["step"] == 7246 and sft_meta["step"] == 148
        assert pre_meta["batch_size"] == 512 and pre_meta["device_batch_size"] == 16
        assert sft_meta["user_config"]["repeat_to_iterations"] is True
        assert sft_meta["user_config"]["load_optimizer"] == 1
        for meta in [pre_meta, sft_meta]:
            for stage in meta["compute_ledger"]["stages"]:
                for kind, sources in stage.get("data", {}).items():
                    for source, fingerprint in sources.items():
                        path = base / "data" / ("sft" if kind == "sft" else "") / source / "manifest.json"
                        assert json.loads(path.read_text())["fingerprint"] == fingerprint, (parent, source)
        for path in files:
            use = ((parent in selected_pre and path.parent == pre)
                   or (parent in selected_final and path.parent == final))
            if use:
                stat = path.stat()
                checkpoint_files[str(path)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha(path)}
        print(f"Verified {parent}", flush=True)
    tokenizer = {name: sha(base / "tokenizer" / name) for name in ["tokenizer.pkl", "token_bytes.pt"]}
    diff = subprocess.check_output(["git", "diff", "HEAD"], text=True)
    (ROOT / "source.diff").write_text(diff)
    freeze = subprocess.check_output([str(Path.home() / ".local/bin/uv"), "pip", "freeze",
                                     "--python", "/nfs/alili/CS433-epfl-llm/.venv/bin/python"], text=True)
    (ROOT / "environment.txt").write_text(freeze)
    report = {"time": datetime.now(timezone.utc).isoformat(), "archive": str(archive),
              "archive_sha256": sha(archive), "protected_and_training_files": compared,
              "mismatches": mismatches, "all_15_checkpoint_sets_present": available,
              "immutable_files": checkpoint_files, "tokenizer_sha256": tokenizer,
              "environment": "/nfs/alili/CS433-epfl-llm/.venv/bin/python",
              "limitations": ["No original pip freeze was recorded; reuse original environment path and record current freeze.",
                              "Original metadata records dirty source; relevant files verified byte-for-byte against historical archive.",
                              "Official saved output is solver-processed, not necessarily full raw math reasoning."]}
    write(ROOT / "audit.json", report)
    print("Historical source, tokenizer, data fingerprints and selected weight/optimizer hashes verified.", flush=True)


if __name__ == "__main__":
    main()
