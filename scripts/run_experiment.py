"""Run, extend or evaluate a JSON-configured experiment using the official tools."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from filelock import FileLock

from nanochat.compute import TOTAL_BUDGET_FLOPS

from scripts.collect_results import collect
from scripts.experiment_checkpoints import (
    CHECKPOINT_DIRS, load_completed, positive_int, read_checkpoint, read_json,
    require_optimizer, safe_name, sha256, tokenizer_fingerprints,
)


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checkpoint_tag_lock(base, tag):
    directory = base / "experiment_runner" / "locks"
    directory.mkdir(parents=True, exist_ok=True)
    return FileLock(str(directory / f"{safe_name(tag)}.lock"), timeout=0)


def archive_checkpoint_metadata(checkpoint, directory, stage):
    """Keep the saved metadata and completion marker outside any pruned payload."""
    checkpoint.verify_unchanged()
    archive = directory / "checkpoint_metadata" / stage
    archive.mkdir(parents=True, exist_ok=True)
    for pattern in ("meta_*.json", "runner_*.json"):
        for path in checkpoint.directory.glob(pattern):
            shutil.copy2(path, archive / path.name)
    return archive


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


MODE_STAGES = {"full": ("pretraining", "sft"), "pretrain": ("pretraining",),
               "sft": ("sft",), "eval": ()}
CHECKPOINT_RETENTION = {"pretraining": "keep_pretraining_checkpoint", "sft": "keep_sft_checkpoint"}
OPTIMIZATION_FLAGS = {
    "pretraining": {"embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr", "weight_decay",
                    "warmup_steps", "warmdown_ratio", "final_lr_frac", "fp8_recipe"},
    "sft": {"embedding_lr", "unembedding_lr", "matrix_lr", "init_lr_frac",
            "warmup_ratio", "warmdown_ratio", "final_lr_frac"},
}
ARTIFACTS = ("results.json", "train.log", "provenance.json", "resolved_config.json",
             "commands.json", "pretraining_meta.json", "checkpoint_meta.json",
             "evaluation.json", "outputs.jsonl", "domain_losses.json",
             "pretraining_domain_losses.json", "sft_domain_losses.json", "checkpoint_metadata")


def plan(config, checkpoint=None):
    """Resolve batches and FLOPs. A reused model's cost comes from its checkpoint."""
    from scripts.plan_budget import build_model, stage_cost

    mode = config.setdefault("mode", "full")
    if mode not in MODE_STAGES:
        raise ValueError(f"Unknown experiment mode: {mode!r}")
    for key in CHECKPOINT_RETENTION.values():
        if not isinstance(config.setdefault(key, True), bool):
            raise ValueError(f"{key} must be a Boolean")
    safe_name(config["experiment_id"])
    if mode != "eval":
        safe_name(config.get("output_tag", f"rayane_{config['experiment_id']}"))
    stages = MODE_STAGES[mode]
    world = positive_int(config["runtime"]["num_gpus"], "runtime.num_gpus")
    if stages and config["seed"] != 42:
        raise ValueError("Current training initialization uses seed 42")
    if config.get("rl", {}).get("enabled", False):
        raise ValueError("This runner supports pretraining and SFT")
    if mode in {"sft", "eval"} and checkpoint is None:
        raise ValueError(f"{mode} mode requires an existing completed checkpoint")
    if mode == "sft" and checkpoint.source != "base":
        raise ValueError("SFT mode requires a completed base checkpoint")
    if mode == "sft" and config.get("output_tag", f"rayane_{config['experiment_id']}") == checkpoint.tag:
        raise ValueError("SFT child output_tag must differ from its parent checkpoint tag")
    if mode in {"sft", "eval"} and config["experiment_id"] == config["checkpoint"]["experiment_id"]:
        raise ValueError("Use a distinct experiment_id when reusing a checkpoint")

    arch = config.get("architecture")
    model = None
    if arch is not None:
        model = build_model({"depth": arch["depth"], "aspect_ratio": arch["aspect_ratio"],
                             "head_dim": arch["head_dim"], "max_seq_len": arch["context_length"],
                             "window_pattern": arch["window_pattern"]})
        if model.config.n_embd != arch["width"]:
            raise ValueError("Configured width does not match depth/aspect_ratio/head_dim")
        if checkpoint is not None:
            parent_arch = {"window_pattern": "L", **checkpoint.meta["model_config"]}
            if parent_arch != asdict(model.config):
                raise ValueError("Checkpoint architecture/context length does not match the configuration")
    elif stages:
        raise ValueError("Training requires an architecture")

    added = 0
    for name in stages:
        stage = config[name]
        if name == "pretraining":
            from nanochat.dataloader import FETCHED_SCHEDULING_MODE, SCHEDULING_MODES

            scheduling_mode = stage.setdefault("scheduling_mode", FETCHED_SCHEDULING_MODE)
            if scheduling_mode not in SCHEDULING_MODES:
                raise ValueError(f"Unsupported pretraining.scheduling_mode: {scheduling_mode!r}")
        positive_int(stage["iterations"], f"{name}.iterations")
        tokens = positive_int(stage["batch_tokens"], f"{name}.batch_tokens")
        micro = positive_int(stage["device_batch_size"], f"{name}.device_batch_size")
        batch, remainder = divmod(tokens, arch["context_length"])
        if remainder or batch % (micro * world):
            raise ValueError(f"Invalid global/micro batch for {name}")
        unexpected = stage.get("optimization", {}).keys() - OPTIMIZATION_FLAGS[name]
        if unexpected:
            raise ValueError(f"Unsupported {name} optimization options: {sorted(unexpected)}")
        stage["batch_size"] = batch
        stage["gradient_accumulation_steps"] = batch // (micro * world)
        stage["planned_tokens"] = stage["iterations"] * tokens
        _, stage["planned_flops"] = stage_cost(
            {"stage": name, "steps": stage["iterations"], "batch_size": batch}, model)
        added += stage["planned_flops"]
    if "sft" in stages:
        sft = config["sft"]
        if ("mixture" in sft) == ("mixture_proportions" in sft):
            raise ValueError("Specify exactly one of sft.mixture and sft.mixture_proportions")
        if "pool_margin" in sft and "mixture_proportions" not in sft:
            raise ValueError("sft.pool_margin requires mixture_proportions")
        if sft["load_optimizer"] not in (0, 1):
            raise ValueError("sft.load_optimizer must be 0 or 1")

    inherited = checkpoint.ledger["train_flops"] if checkpoint else 0
    total = added + inherited
    if stages and total > TOTAL_BUDGET_FLOPS:
        raise ValueError(f"Plan exceeds B: {total:.6e} FLOPs ({inherited:.6e} inherited + {added:.6e} new)")
    config["planned_compute"] = {"total_flops": total, "inherited_flops": inherited,
                                 "additional_training_flops": added}
    if model is not None:
        config["planned_compute"].update(
            flops_per_token=model.estimate_flops(), matrix_params=model.num_matmul_params(),
            total_params=model.num_scaling_params()["total"])
    evaluation = config["evaluation"]
    if mode != "pretrain":
        positive_int(evaluation["batch_size"], "evaluation.batch_size")
        evaluation["suite"]
    if mode != "eval" and not evaluation.get("loss_sources"):
        raise ValueError("Training modes require evaluation.loss_sources for domain validation")
    if evaluation.get("loss_sources"):
        for key in ("loss_tokens_per_source", "loss_device_batch_size"):
            positive_int(evaluation[key], f"evaluation.{key}")
        positive_int(evaluation.get("loss_num_gpus", world), "evaluation.loss_num_gpus")
    return config


def launch(world):
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}"]


def training_command(config, stage_name, tag, parent=None):
    stage = config[stage_name]
    arch = config["architecture"]
    values = {"num_iterations": stage["iterations"], "batch_size": stage["batch_size"],
              "device_batch_size": stage["device_batch_size"], "max_seq_len": arch["context_length"],
              "run": "dummy", "eval_every": stage["eval_every"], "eval_tokens": stage["eval_tokens"],
              "save_every": stage["save_every"], **stage["optimization"]}
    extra = []
    if stage_name == "pretraining":
        module = "scripts.base_train"
        values.update(depth=arch["depth"], aspect_ratio=arch["aspect_ratio"], head_dim=arch["head_dim"],
                      window_pattern=arch["window_pattern"], model_tag=tag, sample_every=-1,
                      scheduling_mode=stage["scheduling_mode"],
                      mixture=",".join(f"{s}:{w}" for s, w in stage["mixture"].items() if w > 0))
        if stage.get("fp8"):
            extra.append("--fp8")
    else:
        module = "scripts.chat_sft"
        values.update(source="base", model_tag=parent.tag, model_step=parent.step, output_tag=tag,
                      load_optimizer=stage["load_optimizer"], val_every=-1)
        key = "mixture_proportions" if "mixture_proportions" in stage else "mixture"
        values[key] = ",".join(f"{s}:{w}" for s, w in stage[key].items())
        if "pool_margin" in stage:
            values["pool_margin"] = stage["pool_margin"]
        if stage.get("repeat_to_iterations"):
            extra.append("--repeat-to-iterations")
        if stage.get("save_steps"):
            extra += ["--save-steps", *map(str, stage["save_steps"])]
    return launch(config["runtime"]["num_gpus"]) + ["-m", module, "--"] + flags(values) + extra


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def runtime_info(world):
    import torch

    def nvidia(*args):
        try:
            return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=15).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    inventory = nvidia("--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader")
    return {"num_gpus": world, "gpu": inventory.split(",", 1)[0] if inventory else None,
            "gpu_inventory": inventory, "gpu_topology": nvidia("topo", "-m"),
            "host": os.uname().nodename, "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "job_id": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__,
            "cuda": torch.version.cuda, "nccl": torch.cuda.nccl.version() if torch.version.cuda else None,
            "distributed_env": {key: value for key, value in os.environ.items()
                                if key.startswith(("CUDA_VISIBLE_", "NCCL_", "SLURM_JOB_GPU", "SLURM_STEP_GPU"))}}


class Experiment:
    def __init__(self, config, directory, base, fingerprints, reused):
        self.config = config
        self.directory = directory
        self.base = base
        self.fingerprints = fingerprints
        self.reused = reused
        self.eid = config["experiment_id"]
        self.tag = config.get("output_tag", f"rayane_{self.eid}")
        self.world = config["runtime"]["num_gpus"]
        self.mode = config["mode"]
        self.evaluation = config["evaluation"]
        self.commands = []
        self.created_checkpoints = {}
        self.env = {**os.environ, "NANOCHAT_BASE_DIR": str(base),
                    "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
        self.env["TORCHINDUCTOR_CACHE_DIR"] = str(base / "compile_cache" / os.environ.get("SLURM_JOB_ID", self.eid))
        self.result = {"experiment_id": self.eid, "mode": self.mode, "status": "running",
                       "replicate": config.get("replicate"), "architecture": config.get("architecture"),
                       "tokenizer_fingerprints": fingerprints, "planned_compute": config["planned_compute"],
                       "requested_mixtures": {
                           "pretraining": config.get("pretraining", {}).get("mixture"),
                           "sft": config.get("sft", {}).get("mixture_proportions"),
                           "sft_repetition_weights": config.get("sft", {}).get("mixture")},
                       "stages": {}, "checkpoint_retention": {},
                       "runtime": {"num_gpus": self.world, "started_at": timestamp()}}
        if "pretraining" in MODE_STAGES[self.mode]:
            self.result["pretraining_scheduling_mode"] = config["pretraining"]["scheduling_mode"]

    def save(self):
        write_json(self.directory / "results.json", self.result)

    def record_retention(self, name, directory, *, created):
        self.result["checkpoint_retention"][name] = {
            "directory": str(directory), "created_by_experiment": created, "status": "retained",
        }

    def prune_checkpoints(self):
        candidates = [(name, checkpoint) for name, checkpoint in self.created_checkpoints.items()
                      if not self.config[CHECKPOINT_RETENTION[name]]]
        if not candidates:
            return
        # Preserve every saved step's metadata and completion record before deleting any payloads.
        for name, checkpoint in candidates:
            archive = archive_checkpoint_metadata(checkpoint, self.directory, name)
            self.result["checkpoint_retention"][name]["metadata_archive"] = str(archive)
        self.save()
        for name, checkpoint in candidates:
            record = self.result["checkpoint_retention"][name]
            try:
                shutil.rmtree(checkpoint.directory)
            except OSError as error:
                record.update(status="cleanup_failed", error=str(error))
                self.save()
                raise
            record["status"] = "deleted"
            self.save()

    def call(self, stage, command):
        self.commands.append({"stage": stage, "argv": command})
        write_json(self.directory / "commands.json", self.commands)
        print(f"[{self.eid}/{stage}] {shlex.join(command)}", flush=True)
        with (self.directory / "train.log").open("a") as log:
            log.write(f"\n[{stage}] {shlex.join(command)}\n")
            log.flush()
            with subprocess.Popen(command, cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)

    def stage(self, name, num_gpus, action):
        record = {"status": "running", "started_at": timestamp(), "num_gpus": num_gpus}
        self.result["stages"][name] = record
        self.result["current_stage"] = name
        self.save()
        start = time.monotonic()
        try:
            output = action(record)
            record["status"] = "reused" if record.get("reused") else "completed"
        except BaseException as error:
            record.update(status="failed", error=str(error) or type(error).__name__)
            raise
        finally:
            record.update(wall_seconds=time.monotonic() - start, finished_at=timestamp())
            self.save()
        return output

    def record_checkpoint(self, checkpoint, *, trained=False):
        for key in ("pretrain_exposure", "sft_calibration", "sft_exposure"):
            if key in checkpoint.meta:
                self.result[key] = checkpoint.meta[key]
        ledger = checkpoint.ledger
        self.result["compute_ledger"] = ledger
        self.result["checkpoint"] = str(checkpoint.model)
        self.result["model_config"] = checkpoint.meta["model_config"]
        self.result["data_fingerprints"] = {kind: sources for row in ledger["stages"]
                                            for kind, sources in row.get("data", {}).items()}
        costs = dict.fromkeys(("pretraining_flops", "sft_flops", "rl_flops",
                               "pretraining_tokens", "sft_tokens"), 0)
        prefix = {"base_train": "pretraining", "sft": "sft", "rl": "rl"}
        inherited = {row["uid"] for row in self.reused.ledger["stages"]} if self.reused else set()
        new = [row for row in ledger["stages"] if trained and row["uid"] not in inherited]
        for row in ledger["stages"]:
            term = prefix[row["stage"]]
            costs[f"{term}_flops"] += row["flops"]
            if term != "rl":
                costs[f"{term}_tokens"] += row.get("tokens", 0)
        self.result["compute"] = {**costs, "total_flops": ledger["train_flops"]}
        self.result["lineage_compute"] = {
            "total_training_flops": ledger["train_flops"],
            "additional_training_flops": sum(row["flops"] for row in new),
            "additional_stage_uids": [row["uid"] for row in new],
            "within_training_budget": ledger["train_flops"] <= TOTAL_BUDGET_FLOPS,
        }

    def train(self, name, parent=None):
        stage = self.config[name]
        source = "base" if name == "pretraining" else "sft"
        directory = self.base / CHECKPOINT_DIRS[source] / self.tag

        def action(record):
            if parent:
                parent.verify_unchanged()
                planned = parent.ledger["train_flops"] + stage["planned_flops"]
                if planned > TOTAL_BUDGET_FLOPS:
                    raise ValueError(f"Actual parent plus planned SFT exceeds B: {planned:.6e} FLOPs")
            try:
                self.call(name, training_command(self.config, name, self.tag, parent))
                ckpt = read_checkpoint(self.base, source, self.tag, stage["iterations"])
                if name == "pretraining" and stage["scheduling_mode"] == "capped_crop_compensated":
                    mode = stage["scheduling_mode"]
                    if (ckpt.meta.get("user_config", {}).get("scheduling_mode") != mode
                            or ckpt.meta.get("dataloader_state_dict", {}).get("scheduling_mode") != mode
                            or "capped_buffered_tokens" not in ckpt.meta.get("pretrain_exposure", {}).get("totals", {})):
                        raise ValueError("Checkpoint does not confirm capped crop-compensated pretraining")
                self.record_checkpoint(ckpt, trained=True)
                require_optimizer(ckpt, self.world)
                if parent and (ckpt.ledger["stages"][:-1] != parent.ledger["stages"]
                               or ckpt.ledger["stages"][-1].get("parent") != parent.spec):
                    raise ValueError("SFT checkpoint does not inherit the selected parent ledger")
                if ckpt.ledger["train_flops"] > TOTAL_BUDGET_FLOPS:
                    raise ValueError("Actual checkpoint lineage exceeds the training budget")
                if tokenizer_fingerprints(self.base) != self.fingerprints:
                    raise ValueError("Tokenizer files changed during training")
                if parent:
                    parent.verify_unchanged()
                marker = {"experiment_id": self.eid, "spec": ckpt.spec, "num_gpus": self.world,
                          "files": ckpt.files, "metadata_sha256": ckpt.metadata_sha256,
                          "tokenizer_fingerprints": self.fingerprints, "parent": self.result.get("parent")}
                write_json(ckpt.marker, marker)
                ckpt.completion = marker
                record["checkpoint"] = ckpt.reference(self.eid)
                write_json(self.directory / ("pretraining_meta.json" if source == "base"
                                             else "checkpoint_meta.json"), ckpt.meta)
                self.record_retention(name, directory, created=True)
                self.created_checkpoints[name] = ckpt
            except BaseException:
                if directory.is_dir():
                    self.record_retention(name, directory, created=True)
                # A failed job may have usable accounting in an intermediate checkpoint.
                # Each save gets a new UID for cumulative work, so use only the last readable one.
                for path in sorted(directory.glob("meta_*.json"),
                                   key=lambda path: int(path.stem.removeprefix("meta_"))
                                   if path.stem.removeprefix("meta_").isdigit() else -1, reverse=True):
                    try:
                        partial = read_checkpoint(self.base, source, self.tag,
                                                  int(path.stem.removeprefix("meta_")))
                        self.record_checkpoint(partial, trained=True)
                    except (OSError, ValueError, KeyError):
                        continue
                    record["last_accounted_checkpoint"] = partial.reference(self.eid)
                    break
                raise
            return ckpt

        return self.stage(name, self.world, action)

    def verify_tokenizer(self):
        if tokenizer_fingerprints(self.base) != self.fingerprints:
            raise ValueError("Tokenizer files changed during the experiment")

    def benchmark(self, checkpoint):
        def action(record):
            checkpoint.verify_unchanged()
            self.verify_tokenizer()
            suites = [path for family in ("math", "code")
                      for path in sorted((ROOT / self.evaluation["suite"]).glob(f"{family}_*.jsonl"))]
            self.result["benchmark_settings"] = {
                "suite": self.evaluation["suite"], "batch_size": self.evaluation["batch_size"],
                "suite_fingerprints": {path.name: sha256(path) for path in suites},
            }
            self.call("official_evaluation", [sys.executable, "-m", "scripts.evaluate",
                      "--model", checkpoint.spec, "--suite", self.evaluation["suite"],
                      "--batch-size", str(self.evaluation["batch_size"]),
                      "--output", str(self.directory / "evaluation.json"),
                      "--save-outputs", str(self.directory / "outputs.jsonl")])
            official = read_json(self.directory / "evaluation.json")
            summary = official["summary"]
            benchmarks = {name.split("/")[-1]: stats["accuracy"]
                          for name, stats in summary["subsets"].items()}
            required = {"arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"}
            if not required <= benchmarks.keys() or not (self.directory / "outputs.jsonl").stat().st_size:
                raise ValueError("Official evaluation did not produce all subset scores and outputs")
            if {path.name: sha256(path) for path in suites} != self.result["benchmark_settings"]["suite_fingerprints"]:
                raise ValueError("Benchmark suite changed during evaluation")
            checkpoint.verify_unchanged()
            self.verify_tokenizer()
            self.result.update(benchmarks={**benchmarks, "overall": summary["final_score"]},
                               budget_report=official["budget"])
            if not official["budget"]["within_budget"]:
                raise RuntimeError("Official evaluation reports an over-budget checkpoint")

        self.stage("official_evaluation", 1, action)

    def domain_loss(self, checkpoint):
        from nanochat.datapipe import fingerprints

        phase = "pretraining" if checkpoint.source == "base" else "sft"
        name = f"{phase}_domain_loss"
        sources = self.evaluation["loss_sources"]
        world = self.evaluation.get("loss_num_gpus", self.world)
        tokens = self.evaluation["loss_tokens_per_source"]
        batch = self.evaluation["loss_device_batch_size"]
        aliases = sorted(set(sources.values()))
        path = self.directory / f"{phase}_domain_losses.json"

        def probe(builds):
            checkpoint.verify_unchanged()
            self.verify_tokenizer()
            self.call(name, launch(world) + ["-m", "scripts.domain_loss", "--models",
                      json.dumps({phase: checkpoint.spec}), "--sources", json.dumps(sources),
                      "--tokens", str(tokens), "--device-batch-size", str(batch), "--output", str(path)])
            observed = read_json(path)
            if set(observed["stages"][phase]) != set(sources):
                raise ValueError(f"Domain probe produced an unexpected set of validation sources for {checkpoint.spec}")
            if fingerprints(aliases, "pretrain") != builds:
                raise ValueError("Validation source builds changed during the domain probe")
            checkpoint.verify_unchanged()
            self.verify_tokenizer()
            return observed

        def action(record):
            builds = fingerprints(aliases, "pretrain")
            settings = {"sources": sources, "source_fingerprints": builds, "requested_tokens": tokens,
                        "device_batch_size": batch, "num_gpus": world,
                        "context_length": checkpoint.meta["model_config"]["sequence_len"],
                        "tokenizer_fingerprints": self.fingerprints}
            if checkpoint.source == "base":
                # One committed probe per immutable parent. Serialize siblings and
                # preserve failed subprocess artifacts in their own experiment directories.
                cache = self.base / "experiment_runner" / "domain_losses"
                cache.mkdir(parents=True, exist_ok=True)
                stage_uid = safe_name(checkpoint.ledger["stages"][-1]["uid"])
                target = cache / f"{stage_uid}.json"
                with FileLock(str(target) + ".lock"):
                    if target.exists():
                        saved = read_json(target)
                        if (saved["settings"] != settings or saved["checkpoint"] != checkpoint.spec
                                or saved["metadata_sha256"] != checkpoint.metadata_sha256):
                            raise ValueError(f"Reuse requires the original domain validation builds and settings: {target}")
                        checkpoint.verify_unchanged()
                        self.verify_tokenizer()
                        observed = saved["losses"]
                        write_json(path, observed)
                        record["reused"] = True
                    else:
                        observed = probe(builds)
                        write_json(target, {"settings": settings, "checkpoint": checkpoint.spec,
                                            "metadata_sha256": checkpoint.metadata_sha256, "losses": observed})
                record["cache"] = str(target)
            else:
                observed = probe(builds)
            self.result.setdefault("domain_loss_settings", {})[phase] = settings
            if phase == "pretraining":
                self.result["validation_loss"] = {
                    domain: values["cross_entropy"] for domain, values in observed["stages"][phase].items()}
            stages = self.result.setdefault("validation_loss_by_stage", {})
            stages.update(observed["stages"])
            self.result["validation_loss_metric"] = observed["metric"]
            write_json(self.directory / "domain_losses.json", {"metric": observed["metric"], "stages": stages})

        self.stage(name, world, action)

    def execute(self):
        start = time.monotonic()
        parent_ref = (self.reused.completion or {}).get("parent") if self.reused else None
        expected = [*MODE_STAGES[self.mode]]
        if self.mode != "pretrain":
            expected.append("official_evaluation")
        if self.evaluation.get("loss_sources"):
            if self.mode in {"pretrain", "full", "sft"} or self.reused.source == "base" or parent_ref:
                expected.append("pretraining_domain_loss")
            if self.mode in {"full", "sft"} or (self.mode == "eval" and self.reused.source == "sft"):
                expected.append("sft_domain_loss")
        self.result["stages"] = {name: {"status": "pending"} for name in expected}
        if self.reused:
            ref = self.reused.reference(self.config["checkpoint"]["experiment_id"])
            self.result["source_checkpoint"] = ref
            if self.mode == "sft":
                self.result["parent"] = ref
            elif parent_ref:
                self.result["parent"] = parent_ref
            name = "pretraining" if self.reused.source == "base" else "sft"
            self.record_retention(name, self.reused.directory, created=False)
            self.record_checkpoint(self.reused)
        self.save()
        try:
            self.result["provenance"] = provenance(self.config)
            self.result["runtime"].update(runtime_info(self.world))
            write_json(self.directory / "provenance.json", self.result["provenance"])
            write_json(self.directory / "resolved_config.json", self.config)
            pre = self.reused if self.reused and self.reused.source == "base" else None
            final = self.reused
            if self.mode in {"full", "pretrain"}:
                pre = final = self.train("pretraining")
            if self.mode == "sft":
                # Verify the shared validation build and settings before spending training FLOPs.
                self.domain_loss(pre)
            if self.mode in {"full", "sft"}:
                self.result["parent"] = pre.reference(self.eid) if self.mode == "full" else self.result["parent"]
                final = self.train("sft", pre)
            if self.mode != "pretrain":
                self.benchmark(final)
            if self.evaluation.get("loss_sources"):
                if self.mode == "eval" and parent_ref:
                    pre = self.evaluation_parent(parent_ref)
                    if pre and "pretrain_exposure" in pre.meta:
                        self.result["pretrain_exposure"] = pre.meta["pretrain_exposure"]
                if pre is not None and self.mode != "sft":
                    self.domain_loss(pre)
                if final.source == "sft":
                    self.domain_loss(final)
            self.result["status"] = "completed"
        except BaseException as error:
            self.result.update(status="failed", error=str(error) or type(error).__name__)
            raise
        finally:
            elapsed = time.monotonic() - start
            self.result["runtime"].update(wall_seconds=elapsed, gpu_hours=elapsed * self.world / 3600,
                                          finished_at=timestamp())
            self.save()

    def evaluation_parent(self, ref):
        directory = self.base / CHECKPOINT_DIRS["base"] / safe_name(ref["tag"])
        if not directory.exists():
            self.result["stages"]["pretraining_domain_loss"] = {
                "status": "skipped", "reason": "The original base checkpoint is unavailable here"}
            return None
        checkpoint = read_checkpoint(self.base, "base", ref["tag"], ref["step"])
        if (checkpoint.metadata_sha256 != ref["metadata_sha256"]
                or [stage["uid"] for stage in checkpoint.ledger["stages"]] != ref["stage_uids"]):
            raise ValueError(f"Original base checkpoint no longer matches {checkpoint.spec}")
        self.record_retention("pretraining", directory, created=False)
        return checkpoint


def run_experiment(config_path, base, *, dry_run=False):
    config = read_json(config_path)
    mode = config.get("mode", "full")
    reused = None
    fingerprints = None
    if mode in {"sft", "eval"}:
        fingerprints = tokenizer_fingerprints(base)
        optimizer_world = (positive_int(config["runtime"]["num_gpus"], "runtime.num_gpus")
                           if mode == "sft" and config["sft"]["load_optimizer"] else None)
        reused = load_completed(base, config["checkpoint"], fingerprints, optimizer_world)
    config = plan(config, reused)
    if dry_run:
        if reused:
            config["resolved_checkpoint"] = reused.reference(config["checkpoint"]["experiment_id"])
        return config

    directory = config_path.parent
    tag = config.get("output_tag", f"rayane_{config['experiment_id']}")
    if fingerprints is None:
        fingerprints = tokenizer_fingerprints(base)
    # Serialize writers even when configs for the same tag are in different directories.
    # Trainers write into the canonical checkpoint roots, so claim a lock before checking.
    checkpoint_roots = [CHECKPOINT_DIRS["base" if name == "pretraining" else "sft"]
                        for name in MODE_STAGES[mode]]
    # A standalone runner evaluation must pin an SFT input against campaign cleanup.
    eval_sft = mode == "eval" and reused.source == "sft"
    lock_tag = reused.tag if eval_sft else tag if checkpoint_roots else None
    tag_lock = checkpoint_tag_lock(base, lock_tag) if lock_tag else None
    with FileLock(str(directory / ".runner.lock"), timeout=0), tag_lock or nullcontext():
        if eval_sft:
            reused.verify_unchanged()
        for name in ARTIFACTS:
            path = directory / name
            temporary = path.with_suffix(path.suffix + ".tmp")
            for candidate in (path, temporary):
                if candidate.exists() or candidate.is_symlink():
                    raise FileExistsError(f"Experiment artifact already exists: {candidate}. Use a fresh directory.")
        for root in checkpoint_roots:
            path = base / root / tag
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Checkpoint directory already exists: {path}. Use a fresh tag.")
        experiment = Experiment(config, directory, base, fingerprints, reused)
        try:
            experiment.execute()
        finally:
            # Preserve the training/evaluation error if aggregation also encounters a problem.
            try:
                collect(ROOT / "experiments", ROOT / "results")
            except Exception:
                if experiment.result["status"] == "completed":
                    raise
                print("Result aggregation failed. The experiment's results.json was saved.", file=sys.stderr)
        experiment.prune_checkpoints()
        return experiment.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base = Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache" / "nanochat").resolve()
    result = run_experiment(args.config.resolve(), base, dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
