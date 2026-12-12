"""Site-only migration to verified cross-node-lock-capable VAST storage."""
from pathlib import Path
import shutil


def main():
    old = Path("/nfs/alili/nanochat-stage1")
    new = Path("/vast/alili/cs433-stage1/data")
    assert new.is_dir()
    # Prepared sources are immutable after freeze. New cache/checkpoint locks live
    # on VAST, while large read-only prepared/raw files can remain on NFS.
    for name in ["data", "raw", "task_data", "tokenizer"]:
        path = new / name
        if path.exists():
            assert path.resolve() == (old / name).resolve(), path
        else:
            path.symlink_to(old / name, target_is_directory=True)
    for name in ["base_checkpoints", "chatsft_checkpoints", "cache"]:
        (new / name).mkdir(exist_ok=True)
    if (old / "cache").exists():
        shutil.copytree(old / "cache", new / "cache", dirs_exist_ok=True, copy_function=shutil.copy2)
    report = Path("/nfs/alili/CS433-stage1/experiments/campaign_joint_mixture/capacity.json")
    target = Path("experiments/campaign_joint_mixture/capacity.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report, target)
    print("Checkpoint, cache and controller locks are on VAST; prepared input files remain shared and unchanged.")


if __name__ == "__main__": main()
