"""Run one JSON-configured baseline and preserve actual results and provenance.

Data and the fixed tokenizer must be prepared first. This orchestrates the existing
training scripts; official evaluation, ledger and optimizer code are unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

from scripts.collect_results import collect


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def provenance(config):
    paths = sorted(set(git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()))
    digest = hashlib.sha256()
    for name in paths:
        path = ROOT / name
        if path.is_file() and (path.suffix in {".py", ".sh", ".json", ".toml", ".lock"}
                               or name.startswith("data/val/")) and not name.startswith(("results/", "experiments/")):
            digest.update(name.encode() + b"\0" + path.read_bytes())
    digest.update(json.dumps(config, sort_keys=True).encode())
    return {"git_commit": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
            "git_dirty": bool(git("status", "--porcelain")), "source_sha256": digest.hexdigest(),
            "python": sys.version, "config": config,
            "snapshot": os.environ.get("EXPERIMENT_SOURCE_SNAPSHOT")}


def flags(values):
    return [item for key, value in values.items() for item in ("--" + key.replace("_", "-"), str(value))]


def plan(config):
    from scripts.plan_budget import build_model
    arch = config["architecture"]
    if config["seed"] != 42:
        raise ValueError("Current training initialization uses seed 42; other seeds are not implemented.")
    model = build_model({"depth": arch["depth"], "aspect_ratio": arch["aspect_ratio"],
                         "head_dim": arch["head_dim"], "max_seq_len": arch["context_length"],
                         "window_pattern": arch["window_pattern"]})
    if model.config.n_embd != arch["width"]:
        raise ValueError("Configured width does not match depth/aspect_ratio/head_dim.")
    total = 0
    for name in ("pretraining", "sft"):
        stage = config[name]
        batch, remainder = divmod(stage["batch_tokens"], arch["context_length"])
        if remainder or batch % (stage["device_batch_size"] * config["runtime"]["num_gpus"]):
            raise ValueError(f"Invalid global/micro batch for {name}")
        stage["batch_size"] = batch
        stage["planned_tokens"] = stage["iterations"] * stage["batch_tokens"]
        stage["planned_flops"] = stage["planned_tokens"] * model.estimate_flops()
        total += stage["planned_flops"]
    if config["rl"]["enabled"]:
        raise ValueError("This baseline campaign specifies no RL.")
    if total > 3e18:
        raise ValueError(f"Plan exceeds B: {total:.6e}")
    config["planned_compute"] = {"total_flops": total, "flops_per_token": model.estimate_flops(),
                                  "matrix_params": model.num_matmul_params(),
                                  "total_params": model.num_scaling_params()["total"]}
    return config


def latest_meta(directory):
    paths = sorted(directory.glob("meta_*.json"))
    if not paths:
        raise FileNotFoundError(f"No checkpoint metadata in {directory}")
    return json.loads(paths[-1].read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    config_path = args.config.resolve()
    config = plan(json.loads(config_path.read_text()))
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    directory = config_path.parent
    result_path = directory / "results.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous.get("status") in {"completed", "running"}:
            raise RuntimeError(f"Refusing duplicate experiment: {result_path}")
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    eid = config["experiment_id"]
    tag = config.get("model_tag", f"rayane_{eid}")
    pre_dir = base / "base_checkpoints" / tag
    sft_dir = base / "chatsft_checkpoints" / tag
    # Failed runs retain artifacts; do not silently restart and overwrite them.
    if sft_dir.exists():
        raise RuntimeError(f"SFT checkpoints already exist; inspect before retrying: {sft_dir}")
    pre, sft, arch = config["pretraining"], config["sft"], config["architecture"]
    world = config["runtime"]["num_gpus"]
    launch = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}"]
    prov = provenance(config)
    from nanochat.datapipe import read_manifest
    selected_manifests = {}
    for source, weight in pre["mixture"].items():
        if weight > 0:
            manifest = read_manifest(source, "pretrain")
            if manifest is None:
                raise FileNotFoundError(f"Source not prepared: {source}")
            selected_manifests[source] = manifest
    write_json(directory / "provenance.json", prov)
    write_json(directory / "resolved_config.json", config)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"], text=True).strip()
    result = {"experiment_id": eid, "status": "running", "provenance": prov,
              "replicate": config.get("replicate", 1),
              "filter": config.get("filter"), "data_manifests": selected_manifests,
              "planned_compute": config["planned_compute"],
              "runtime": {"num_gpus": world, "gpu": gpu_info.splitlines()[0].split(",")[0],
                          "partition": os.environ.get("SLURM_JOB_PARTITION"),
                          "gpu_inventory": gpu_info, "job_id": os.environ.get("SLURM_JOB_ID"),
                          "host": os.uname().nodename,
                          "started_at": datetime.now(timezone.utc).isoformat()}}
    write_json(result_path, result)
    start = time.monotonic()
    commands = []
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    env["TORCHINDUCTOR_CACHE_DIR"] = str(base / "compile_cache" / os.environ.get("SLURM_JOB_ID", eid))

    def run(command, stage):
        result["current_stage"] = stage
        write_json(result_path, result)
        commands.append({"stage": stage, "argv": command})
        write_json(directory / "commands.json", commands)
        print(f"[{eid}/{stage}] {shlex.join(command)}", flush=True)
        with (directory / "train.log").open("a") as log:
            log.write(f"\n[{stage}] {shlex.join(command)}\n")
            log.flush()
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)

    try:
        pre_args = {"depth": arch["depth"], "aspect_ratio": arch["aspect_ratio"],
                    "head_dim": arch["head_dim"], "max_seq_len": arch["context_length"],
                    "window_pattern": arch["window_pattern"], "num_iterations": pre["iterations"],
                    "batch_size": pre["batch_size"], "device_batch_size": pre["device_batch_size"],
                    "mixture": ",".join(f"{s}:{w}" for s, w in pre["mixture"].items() if w > 0),
                    "model_tag": tag, "run": "dummy", "sample_every": -1,
                    "eval_every": pre["eval_every"], "eval_tokens": pre["eval_tokens"],
                    "save_every": pre["save_every"], **pre["optimization"]}
        if pre_dir.exists():
            previous = latest_meta(pre_dir)
            if previous["step"] >= pre["iterations"]:
                raise RuntimeError("Pretraining already complete; explicit stage recovery is required.")
            pre_args["resume_from_step"] = previous["step"]
        run(launch + ["-m", "scripts.base_train", "--"] + flags(pre_args), "pretraining")
        pre_meta = latest_meta(pre_dir)
        if pre_meta["step"] != pre["iterations"]:
            raise RuntimeError("Pretraining did not reach the configured horizon")
        write_json(directory / "pretraining_meta.json", pre_meta)
        sft_args = {"model_tag": tag, "model_step": pre_meta["step"], "output_tag": tag,
                    "num_iterations": sft["iterations"], "batch_size": sft["batch_size"],
                    "device_batch_size": sft["device_batch_size"], "max_seq_len": arch["context_length"],
                    "load_optimizer": sft["load_optimizer"], "run": "dummy", "val_every": -1,
                    "mixture": ",".join(f"{s}:{w}" for s, w in sft["mixture"].items()),
                    "eval_every": sft["eval_every"], "eval_tokens": sft["eval_tokens"],
                    "save_every": sft["save_every"], **sft["optimization"]}
        command = launch + ["-m", "scripts.chat_sft", "--"] + flags(sft_args)
        if sft["repeat_to_iterations"]:
            command.append("--repeat-to-iterations")
        run(command, "sft")
        meta = latest_meta(sft_dir)
        if meta["step"] != sft["iterations"]:
            raise RuntimeError(f"SFT stopped at {meta['step']}, expected {sft['iterations']}")
        write_json(directory / "checkpoint_meta.json", meta)
        ledger = meta["compute_ledger"]
        costs = {"pretraining_flops": 0.0, "sft_flops": 0.0, "rl_flops": 0.0}
        for stage in ledger["stages"]:
            key = {"base_train": "pretraining_flops", "sft": "sft_flops", "rl": "rl_flops"}[stage["stage"]]
            costs[key] += stage["flops"]
        result["compute"] = {**costs, "total_flops": ledger["train_flops"],
                             "pretraining_tokens": pre_meta["step"] * pre["batch_tokens"],
                             "sft_tokens": meta["step"] * sft["batch_tokens"]}
        result["compute_ledger"] = ledger
        result["data_fingerprints"] = {kind: sources for stage in ledger["stages"]
                                       for kind, sources in stage.get("data", {}).items()}
        result["checkpoint"] = str(sft_dir / f"model_{meta['step']:06d}.pt")
        evaluation = config["evaluation"]
        model_spec = f"sft:{tag}:{meta['step']}"
        # Single GPU, official batch 256: matches grading numerics; training uses all 8 GPUs.
        run([sys.executable, "-m", "scripts.evaluate", "--model", model_spec,
             "--suite", evaluation["suite"], "--batch-size", str(evaluation["batch_size"]),
             "--output", str(directory / "evaluation.json"),
             "--save-outputs", str(directory / "outputs.jsonl")], "official_evaluation")
        official = json.loads((directory / "evaluation.json").read_text())
        result["benchmarks"] = {name.split("/")[-1]: values["accuracy"]
                                for name, values in official["summary"]["subsets"].items()}
        result["benchmarks"]["overall"] = official["summary"]["final_score"]
        result["budget_report"] = official["budget"]
        if not official["budget"]["within_budget"]:
            raise RuntimeError("Official evaluation reports an over-budget checkpoint")
        run(launch + ["-m", "scripts.domain_loss", "--models", json.dumps({
            "pretraining": f"base:{tag}:{pre_meta['step']}", "sft": model_spec}),
            "--sources", json.dumps(evaluation["loss_sources"]),
            "--tokens", str(evaluation["loss_tokens_per_source"]),
            "--device-batch-size", str(evaluation["loss_device_batch_size"]),
            "--output", str(directory / "domain_losses.json")], "domain_losses")
        losses = json.loads((directory / "domain_losses.json").read_text())
        result["validation_loss"] = {s: v["cross_entropy"] for s, v in losses["stages"]["pretraining"].items()}
        result["validation_loss_metric"] = losses["metric"]
        result["validation_loss_by_stage"] = losses["stages"]
        result["status"] = "completed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = str(error)
        raise
    finally:
        elapsed = time.monotonic() - start
        result["runtime"].update({"wall_seconds": elapsed, "gpu_hours": elapsed * world / 3600,
                                  "finished_at": datetime.now(timezone.utc).isoformat()})
        write_json(result_path, result)
        # Concurrent jobs serialize aggregation, avoiding stale CSV overwrites.
        from filelock import FileLock
        with FileLock(str(ROOT / "results" / ".collect.lock")):
            collect(ROOT / "experiments", ROOT / "results")


if __name__ == "__main__":
    main()
