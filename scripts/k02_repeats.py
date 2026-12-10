"""Prepare five from-scratch, same-seed repeats of K02 and submit on champollion."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess

from scripts.run_experiment import plan, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    original = json.loads(Path("experiments/kimi_training/K02/config.json").read_text())
    result = json.loads(Path("experiments/kimi_training/K02/results.json").read_text())
    from nanochat.datapipe import fingerprints
    for kind, sources in result["data_fingerprints"].items():
        assert fingerprints(list(sources), kind) == sources, kind
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    paths = []
    for i in range(2, 7):
        config = copy.deepcopy(original)
        config["experiment_id"] = f"K02_R{i:02d}"
        config["replicate"] = i
        path = Path("experiments/kimi_k02_repeats") / config["experiment_id"] / "config.json"
        if path.with_name("results.json").exists():
            raise FileExistsError(path.with_name("results.json"))
        for folder in ["base_checkpoints", "chatsft_checkpoints"]:
            if (base / folder / f"rayane_{config['experiment_id']}").exists():
                raise FileExistsError(config["experiment_id"])
        resolved = plan(copy.deepcopy(config))
        assert resolved["planned_compute"]["total_flops"] == result["planned_compute"]["total_flops"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError(path)
        write_json(path, config)
        paths.append(path)
    print("Five K02 repeat configurations and historical source fingerprints verified.", flush=True)
    if not args.submit:
        return
    command = ["sbatch", "--parsable", "--hold", "--array=0-4%5", f"--chdir={Path.cwd()}",
               "--job-name=rayane_K02_repeats", "--output=results/K02-repeats-%A_%a.log",
               "runs/slurm_k02_repeats.sh"]
    job = subprocess.check_output(command, text=True,
        env={**os.environ, "SLURM_CUSTOM_ENV_NOFEEDBACK": "1"}).strip().split(";")[0]
    assert job.isdigit(), job
    for i, path in enumerate(paths):
        write_json(path.with_name("results.json"), {"experiment_id": path.parent.name, "status": "submitted",
            "runtime": {"job_id": f"{job}_{i}", "num_gpus": 8, "partition": "champollion"}})
    write_json(Path("experiments/kimi_k02_repeats/submission.json"), {
        "array": job, "new_runs": 5, "seed": 42, "reference": "K02", "fresh_pretraining": True})
    from scripts.collect_results import collect
    collect(Path("experiments"), Path("results"))
    subprocess.run(["scontrol", "release", job], check=True)
    print(f"Submitted K02 repeats: {job}", flush=True)


if __name__ == "__main__":
    main()
