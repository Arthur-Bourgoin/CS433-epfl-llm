"""Create and submit an independent seed-42 repeat using already-built sources."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess

from scripts.run_experiment import plan, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replicate", type=int, default=2)
    args = parser.parse_args()
    if args.replicate < 2:
        parser.error("--replicate must be >= 2")
    suffix = f"R{args.replicate:02d}"
    category = "fineweb_filters_repeat" if args.replicate == 2 else f"fineweb_filters_{suffix}"
    campaign_name = "repeat" if args.replicate == 2 else suffix
    original = json.loads(Path("experiments/filter_campaign.json").read_text())
    campaign = []
    from nanochat.datapipe import read_manifest
    for entry in original:
        config = copy.deepcopy(json.loads(Path(entry["config"]).read_text()))
        config["replicate"] = args.replicate
        config["original_experiment_id"] = config["experiment_id"]
        config["experiment_id"] += f"_{suffix}"
        config["model_tag"] += f"_{suffix}"
        config["runtime"]["eligible_partitions"] = ["champollion", "jakku"]
        config["runtime"]["excluded_nodes"] = ["g100n042"]
        assert config["seed"] == 42
        plan(copy.deepcopy(config))
        manifest = read_manifest(entry["source"], "pretrain")
        assert manifest and manifest["counts"]["train"] > 0, entry["source"]
        candidates = json.loads(Path(config["data_config"]).read_text())["pretrain"]
        assert manifest["spec"] == candidates[entry["source"]], entry["source"]
        path = Path("experiments") / category / config["experiment_id"] / "config.json"
        if path.with_name("results.json").exists():
            raise FileExistsError(path.with_name("results.json"))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError(path)
        write_json(path, config)
        campaign.append({**entry, "experiment_id": config["experiment_id"], "config": str(path)})
    campaign_path = Path(f"experiments/filter_campaign_{campaign_name}.json")
    write_json(campaign_path, campaign)
    command = ["sbatch", "--parsable", f"--chdir={Path.cwd()}", "--array=0-61%62",
               "--exclude=g100n042", f"--job-name=rayane_filters_{suffix}",
               f"--output=results/filter-{suffix}-%A_%a.log", "runs/slurm_train_filters.sh",
               str(campaign_path)]
    print(" ".join(command), flush=True)
    if args.dry_run:
        return
    job = subprocess.check_output(command, text=True,
        env={**os.environ, "SLURM_CUSTOM_ENV_NOFEEDBACK": "1",
             "EXPERIMENT_SOURCE_SNAPSHOT": f"/nfs/alili/cs433-rayane-filtering-{suffix}-source.tar.gz"}).strip().split(";")[0]
    if not job.isdigit():
        raise RuntimeError(job)
    for index, entry in enumerate(campaign):
        write_json(Path(entry["config"]).with_name("results.json"), {
            "experiment_id": entry["experiment_id"], "status": "submitted", "replicate": args.replicate,
            "runtime": {"job_id": f"{job}_{index}", "num_gpus": 8,
                        "eligible_partitions": ["champollion", "jakku"], "excluded_nodes": ["g100n042"]}})
    write_json(Path(f"experiments/filter_submission_{campaign_name}.json"), {
        "train_array": job, "experiments": 62, "seed": 42, "excluded_nodes": ["g100n042"],
        "data": "reuse existing filtered manifests"})
    from scripts.collect_results import collect
    collect(Path("experiments"), Path("results"))
    print(f"Submitted repeat array {job}")


if __name__ == "__main__":
    main()
