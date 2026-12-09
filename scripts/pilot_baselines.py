"""Eight-GPU end-to-end pilot, including a repeated-mixture SFT stopping check."""
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.run_experiment import write_json


def main():
    directory = Path("experiments/pilots/P01")
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path("experiments/baselines/B01/config.json").read_text())
    config["experiment_id"] = "P01"
    config["architecture"].update(depth=4, width=256)
    config["pretraining"].update(iterations=4, eval_every=4, save_every=4)
    config["sft"].update(iterations=4, eval_every=4, save_every=4)
    # A deliberately small view would normally exhaust before the requested horizon.
    config["sft"]["mixture"] = {"gsm8k": 0.02, "mbpp": 0.02, "tinygsm": 0.02, "smoltalk": 0.02}
    write_json(directory / "config.json", config)
    subprocess.run([sys.executable, "-m", "scripts.run_experiment", "--config",
                    str(directory / "config.json")], check=True)
    # Probe largest planned model at the production micro-batch to catch OOM/NCCL early.
    launch = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
              "-m", "scripts.base_train", "--", "--depth", "16", "--num-iterations", "3",
              "--batch-size", "512", "--device-batch-size", "16", "--max-seq-len", "1024",
              "--model-tag", "rayane_pilot_d16", "--sample-every", "-1", "--eval-every", "-1"]
    subprocess.run(launch, check=True)
    write_json(directory / "pilot_checks.json", {"end_to_end": True,
               "repeated_sft_horizon": True, "d16_microbatch_16": True,
               "job_id": os.environ.get("SLURM_JOB_ID")})


if __name__ == "__main__":
    main()
