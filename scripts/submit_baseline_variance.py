"""Submit five independent executions of B07, keeping seed 42 fixed."""
import copy
import json
import os
from pathlib import Path
import subprocess

from scripts.run_experiment import plan, write_json


def main():
    baseline = json.loads(Path("experiments/baselines/B07/config.json").read_text())
    paths = []
    from nanochat.datapipe import fingerprints
    fingerprints(["fineweb"], "pretrain")
    fingerprints(list(baseline["sft"]["mixture"]), "sft")
    for index in range(1, 6):
        config = copy.deepcopy(baseline)
        config["experiment_id"] = f"BV{index:02d}"
        config["replicate"] = index
        config["variance_protocol"] = "Five new B07 same-seed repeats; original B07 excluded from this summary."
        config["evaluation"]["loss_sources"] = {s: s for s in ("fineweb", "finemath", "codeparrot")}
        path = Path("experiments/baseline_variance") / config["experiment_id"] / "config.json"
        if path.with_name("results.json").exists():
            raise FileExistsError(path.with_name("results.json"))
        plan(copy.deepcopy(config))
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, config)
        paths.append(path)
    Path("results/variance").mkdir(parents=True, exist_ok=True)
    command = ["sbatch", "--parsable", "--hold", f"--chdir={Path.cwd()}", "--array=0-4%5",
               "--job-name=rayane_B07_variance", "--output=results/variance/B07-variance-%A_%a.log",
               "runs/slurm_baseline_variance.sh"]
    job = subprocess.check_output(command, text=True,
        env={**os.environ, "SLURM_CUSTOM_ENV_NOFEEDBACK": "1"}).strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError(job)
    for index, path in enumerate(paths):
        write_json(path.with_name("results.json"), {
            "experiment_id": f"BV{index+1:02d}", "status": "submitted",
            "runtime": {"job_id": f"{job}_{index}", "num_gpus": 8, "partition": "champollion"}})
    write_json(Path("experiments/baseline_variance_submission.json"), {
        "array": job, "experiments": 5, "seed": 42, "reference": "B07"})
    from scripts.collect_results import collect
    collect(Path("experiments"), Path("results"))
    subprocess.run(["scontrol", "release", job], check=True)
    print(f"Submitted five B07 repeats: array {job}")


if __name__ == "__main__":
    main()
