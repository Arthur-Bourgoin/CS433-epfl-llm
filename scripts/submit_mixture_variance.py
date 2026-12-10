"""Submit shared CPU data preparation, then 15 same-seed eight-A100 runs."""
import json
import os
from pathlib import Path
import subprocess


def main():
    paths = sorted(Path("experiments/mixture_variance").glob("*/config.json"))
    assert len(paths) == 15
    for path in paths:
        if path.with_name("results.json").exists():
            raise FileExistsError(path.with_name("results.json"))
    Path("results/variance").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SLURM_CUSTOM_ENV_NOFEEDBACK": "1"}
    def submit(args):
        job = subprocess.check_output(["sbatch", "--parsable", f"--chdir={Path.cwd()}", *args],
                                      text=True, env=env).strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(job)
        return job
    prepare = submit(["--job-name=rayane_variance_data", "--output=results/variance/variance-data-%j.log",
                      "runs/slurm_prepare_variance.sh"])
    train = submit(["--hold", f"--dependency=afterok:{prepare}", "--array=0-14%15",
                    "--job-name=rayane_mix_variance", "--output=results/variance/variance-%A_%a.log",
                    "runs/slurm_mixture_variance.sh"])
    for index, path in enumerate(paths):
        result = {"experiment_id": json.loads(path.read_text())["experiment_id"], "status": "submitted",
                  "runtime": {"job_id": f"{train}_{index}", "num_gpus": 8, "partition": "champollion"}}
        path.with_name("results.json").write_text(json.dumps(result, indent=2) + "\n")
    Path("experiments/mixture_variance_submission.json").write_text(json.dumps({
        "prepare_job": prepare, "train_array": train, "experiments": 15, "seed": 42,
        "partition": "champollion", "gpus_per_node": 8}, indent=2) + "\n")
    from scripts.collect_results import collect
    collect(Path("experiments"), Path("results"))
    subprocess.run(["scontrol", "release", train], check=True)
    print(f"Preparation: {prepare}; training array: {train}")


if __name__ == "__main__":
    main()
