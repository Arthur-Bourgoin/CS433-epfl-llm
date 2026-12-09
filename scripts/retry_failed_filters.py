"""Requeue failed R02 pretraining attempts, retaining their failure records."""
import json
import os
from pathlib import Path
import subprocess

from scripts.run_experiment import write_json


def main():
    campaign = json.loads(Path("experiments/filter_campaign_repeat.json").read_text())
    failed = []
    for index, entry in enumerate(campaign):
        path = Path(entry["config"])
        result_path = path.with_name("results.json")
        result = json.loads(result_path.read_text())
        if result.get("status") != "failed":
            continue
        config = json.loads(path.read_text())
        base = Path(os.environ["NANOCHAT_BASE_DIR"])
        tag = config["model_tag"]
        if (base / "chatsft_checkpoints" / tag).exists():
            raise RuntimeError(f"Inspect partial SFT before retrying {entry['experiment_id']}")
        metas = sorted((base / "base_checkpoints" / tag).glob("meta_*.json"))
        step = json.loads(metas[-1].read_text())["step"] if metas else None
        if step is not None:
            for rank in range(config["runtime"]["num_gpus"]):
                optimizer = metas[-1].parent / f"optim_{step:06d}_rank{rank}.pt"
                if not optimizer.exists():
                    raise FileNotFoundError(optimizer)
        elif (base / "base_checkpoints" / tag).exists():
            raise RuntimeError(f"Checkpoint directory without metadata: {tag}")
        archive = path.with_name("failed_attempt_01.json")
        if archive.exists():
            raise FileExistsError(archive)
        write_json(archive, result)
        failed.append((index, entry, step))
    if not failed:
        print("No failed R02 jobs to retry")
        return
    indices = ",".join(str(index) for index, _, _ in failed)
    command = ["sbatch", "--parsable", "--hold", f"--chdir={Path.cwd()}",
               f"--array={indices}", "--exclude=g100n042", "--job-name=rayane_filters_R02_retry",
               "--output=results/filter-retry-%A_%a.log", "runs/slurm_train_filters.sh",
               "experiments/filter_campaign_repeat.json"]
    job = subprocess.check_output(command, text=True,
        env={**os.environ, "SLURM_CUSTOM_ENV_NOFEEDBACK": "1"}).strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError(job)
    for index, entry, step in failed:
        write_json(Path(entry["config"]).with_name("results.json"), {
            "experiment_id": entry["experiment_id"], "status": "submitted", "replicate": 2,
            "retry": {"attempt": 2, "resume_step": step, "previous_result": "failed_attempt_01.json"},
            "runtime": {"job_id": f"{job}_{index}", "num_gpus": 8,
                        "eligible_partitions": ["champollion", "jakku"], "excluded_nodes": ["g100n042"]}})
        print(f"{entry['experiment_id']}: {'resume step ' + str(step) if step else 'restart from scratch'}")
    from scripts.collect_results import collect
    collect(Path("experiments"), Path("results"))
    subprocess.run(["scontrol", "release", job], check=True)
    print(f"Requeued {len(failed)} jobs in array {job}")


if __name__ == "__main__":
    main()
