"""Validate and submit B01--B15 as a Slurm job array on eight A100s per task."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from scripts.run_experiment import plan, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependency", required=True, help="Successful eight-GPU pilot job ID")
    parser.add_argument("--max-parallel", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    configs = sorted(Path("experiments/baselines").glob("B*/config.json"))
    if len(configs) != 15:
        raise ValueError("Expected all 15 configs")
    for path in configs:
        config = plan(json.loads(path.read_text()))
        print(f"{config['experiment_id']}: {config['planned_compute']['total_flops']:.6e} FLOPs")
        if path.with_name("results.json").exists():
            raise FileExistsError(f"Inspect existing results before resubmitting: {path.parent}")
    Path("results/baselines").mkdir(parents=True, exist_ok=True)
    command = ["sbatch", "--parsable", f"--dependency=afterok:{args.dependency}",
               f"--array=0-14%{args.max_parallel}", "--job-name=rayane_baselines",
               "--output=results/baselines/slurm-baselines-%A_%a.log", "runs/slurm_baselines.sh"]
    print(" ".join(command))
    if not args.dry_run:
        job = subprocess.check_output(command, text=True,
                                      env={**os.environ, "SLURM_CUSTOM_ENV_NOFEEDBACK": "1"}).strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected sbatch job ID: {job!r}")
        for path in configs:
            config = json.loads(path.read_text())
            task = int(config["experiment_id"][1:]) - 1
            write_json(path.with_name("results.json"), {
                "experiment_id": config["experiment_id"], "status": "submitted",
                "runtime": {"job_id": f"{job}_{task}", "num_gpus": 8, "partition": "champollion"}})
        print(f"Submitted array {job}")


if __name__ == "__main__":
    main()
