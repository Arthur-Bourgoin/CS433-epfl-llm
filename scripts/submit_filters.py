"""Submit paired preparation/training arrays; each run waits for its own corpus."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from scripts.run_experiment import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-parallel", type=int, default=4)
    parser.add_argument("--train-parallel", type=int, default=62)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    campaign = json.loads(Path("experiments/filter_campaign.json").read_text())
    for entry in campaign:
        if Path(entry["config"]).with_name("results.json").exists():
            raise FileExistsError(f"Already submitted: {entry['experiment_id']}")
    Path("results").mkdir(exist_ok=True)
    env = {**os.environ, "SLURM_CUSTOM_ENV_NOFEEDBACK": "1"}
    def submit(command):
        print(" ".join(command), flush=True)
        if args.dry_run:
            return "0"
        value = subprocess.check_output(command, env=env, text=True).strip().split(";")[0]
        if not value.isdigit():
            raise RuntimeError(f"Unexpected job ID: {value}")
        return value
    common = ["sbatch", "--parsable", f"--chdir={Path.cwd()}"]
    prepare = submit(common + [f"--array=0-{len(campaign)-1}%{args.prepare_parallel}",
                              "--job-name=rayane_filter_data", "--output=results/filter-data-%A_%a.log",
                              "runs/slurm_prepare_filters.sh"])
    train = submit(common + [f"--array=0-{len(campaign)-1}%{args.train_parallel}",
                            f"--dependency=aftercorr:{prepare}", "--job-name=rayane_filters",
                            "--output=results/filter-train-%A_%a.log", "runs/slurm_train_filters.sh"])
    if not args.dry_run:
        for index, entry in enumerate(campaign):
            write_json(Path(entry["config"]).with_name("results.json"), {
                "experiment_id": entry["experiment_id"], "status": "submitted",
                "filter": entry, "runtime": {"job_id": f"{train}_{index}",
                "prepare_job_id": f"{prepare}_{index}", "num_gpus": 8, "eligible_partitions": ["champollion", "jakku"]}})
        write_json(Path("experiments/filter_submission.json"), {
            "prepare_array": prepare, "train_array": train, "experiments": len(campaign)})
        from scripts.collect_results import collect
        collect(Path("experiments"), Path("results"))
    print(f"Preparation array {prepare}; training array {train}")


if __name__ == "__main__":
    main()
