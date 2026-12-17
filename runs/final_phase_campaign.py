"""Read-only preflight and per-allocation workers for the final-phase proposal.

This module never submits jobs, launches pretraining, or deletes checkpoints.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from zipfile import is_zipfile

from filelock import FileLock

from runs.final_phase_plan import BUDGET, FLOPS_D12, ROOT, SUBSETS, identity, make_plan, read, sha
from scripts.experiment_checkpoints import file_identity, load_completed, read_checkpoint, safe_name
from scripts.run_experiment import launch, plan as runner_plan, training_command, write_json

DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_design(path):
    design = read(path)
    require(design["schema"] == 1 and design["budget"] == BUDGET, "Unsupported design schema or cap")
    payload = {key: value for key, value in design.items() if key != "design_id"}
    require(identity(payload) == design["design_id"], "Design hash mismatch")
    ids = set()
    for trial in design["trials"]:
        name = safe_name(trial["id"])
        require(name.startswith("fp-") and name not in ids, f"Invalid or duplicate trial: {name}")
        ids.add(name)
    return design


def model_path(base, stage, tag, step):
    return base / DIRS[stage] / safe_name(tag) / f"model_{step:06}.pt"


def verify_hashes(root, expected, *, allow_empty=False):
    for relative, digest in expected.items():
        path = root / relative
        if allow_empty:
            require(path.is_file() and not path.is_symlink(), f"Missing or symlinked file: {path}")
        else:
            file_identity(path)
        require(sha(path) == digest, f"SHA-256 mismatch: {path}")


def data_checks(design, base, trials):
    from nanochat.datapipe import exclude_signature, fingerprints, read_manifest

    verify_hashes(ROOT, design["source_sha256"], allow_empty=True)
    verify_hashes(ROOT / "data/val", design["benchmark"])
    verify_hashes(base / "tokenizer", design["tokenizer"])
    result = {}
    if any(t["stage"] == "sft" for t in trials):
        result["sft"] = fingerprints(design["sources"], "sft")
        require(result["sft"] == design["sft_fingerprints"], "Prepared SFT manifest fingerprint mismatch")
    rl_trials = [t for t in trials if t["stage"] == "rl"]
    if rl_trials:
        from nanochat import rl

        domains = [d for d in ("math", "code") if any(t["rl"][f"{d}_tokens"] for t in rl_trials)]
        sources = [s for d in domains for s in rl.SOURCES[d]]
        result["rl"] = fingerprints(sources, "rl")
        for source in sources:
            manifest = read_manifest(source, "rl")
            require(manifest["spec"] == rl.PROBLEM_SOURCES[source] and
                    manifest["decontamination"].get("exclude") == exclude_signature(rl.excluded_problems(source)),
                    f"Official RL manifest or exclusion signature mismatch: {source}")
    return result


def verify_reference(base, reference, tokenizer):
    source, tag, step = (reference[k] for k in ("source", "tag", "step"))
    if source == "base":
        ref = {**reference, "tokenizer_sha256": tokenizer["tokenizer.pkl"]}
        ckpt = load_completed(base, ref, tokenizer, optimizer_world=8)
    else:
        ckpt = read_checkpoint(base, source, tag, step)
    require(is_zipfile(ckpt.model), f"Incomplete model archive: {ckpt.spec}")
    for name in ckpt.files:
        if name.startswith("optim_"):
            require(is_zipfile(ckpt.directory / name), f"Incomplete optimizer archive: {name}")
    require(math.isclose(ckpt.ledger["train_flops"], reference["archived_flops"], rel_tol=1e-12),
            f"Archived FLOPs mismatch for {ckpt.spec}")
    uids = [s["uid"] for s in ckpt.ledger["stages"]]
    require(uids == reference.get("stage_uids", uids), f"Archived stage UID mismatch: {ckpt.spec}")
    require(uids[0] == reference.get("parent_uid", uids[0]), f"Archived parent UID mismatch: {ckpt.spec}")
    require(ckpt.metadata_sha256 == reference.get("metadata_sha256", ckpt.metadata_sha256),
            f"Archived metadata bytes mismatch: {ckpt.spec}")
    if "metadata_identity" in reference:
        require(identity(ckpt.meta) == reference["metadata_identity"], f"Archived metadata mismatch: {ckpt.spec}")
    if "protected_hashes" in reference:
        verify_hashes(ckpt.directory, reference["protected_hashes"])
    return ckpt


def rollback(design, base, backup, *, copy_files=False):
    """Make an atomic, independently verified copy of both original finalists."""
    require(backup != base and not backup.is_relative_to(base), "Use a separate rollback directory")
    expected = {f"tokenizer/{k}": v for k, v in design["tokenizer"].items()}
    verify_hashes(base, expected)
    for key in ("90-sft-148", "60-sft-148"):
        ref = design["references"][key]
        checkpoint = verify_reference(base, ref, design["tokenizer"])
        require(checkpoint.ledger["train_flops"] <= BUDGET, f"Original finalist over cap: {checkpoint.spec}")
        prefix = checkpoint.directory.relative_to(base)
        expected.update({str(prefix / k): v for k, v in ref["protected_hashes"].items()})
    if copy_files and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(backup) + ".lock", timeout=0):
            if not backup.exists():
                with tempfile.TemporaryDirectory(prefix=".rollback-", dir=backup.parent) as tmp:
                    staged = Path(tmp) / "copy"
                    for name in expected:
                        dst = staged / name
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(base / name, dst)
                    verify_hashes(staged, expected)
                    write_json(staged / "SHA256SUMS.json", expected)
                    staged.rename(backup)
    verify_hashes(backup, expected)
    return {str(backup): expected}


def query(command):
    if not shutil.which(command[0]):
        return {"error": f"{command[0]} unavailable"}
    try:
        job = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=20)
        return {"returncode": job.returncode, "stdout": job.stdout, "stderr": job.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def checked(action):
    try:
        return {"verified": True, "detail": action()}
    except (OSError, ValueError, AssertionError, KeyError) as error:
        return {"verified": False, "error": str(error)}


def checkpoint_summary(ckpt):
    return {"spec": ckpt.spec, "path": str(ckpt.directory), "metadata_sha256": ckpt.metadata_sha256,
            "optimizer_ranks": ckpt.optimizer_ranks, "ledger": ckpt.ledger,
            "model_identity": file_identity(ckpt.model), "verification": "archive-bound metadata and complete ZIP"}


def inventory(base):
    """List actual base/SFT payloads as well as archived references checked separately."""
    rows = []
    for source in ("base", "sft"):
        for path in sorted((base / DIRS[source]).glob("*/meta_*.json")):
            try:
                step = int(path.stem.removeprefix("meta_"))
                ckpt = read_checkpoint(base, source, path.parent.name, step)
                require(is_zipfile(ckpt.model), "Incomplete model archive")
                rows.append({**checkpoint_summary(ckpt), "verification": "local metadata and ZIP footer",
                             "remaining_flops": BUDGET - ckpt.ledger["train_flops"]})
            except (OSError, ValueError, KeyError) as error:
                rows.append({"metadata": str(path), "error": str(error)})
    return rows


def preflight(design, base, backup, trials, *, full_inventory=False):
    pending = ",".join(design["pending_jobs"])
    partition = os.environ.get("SLURM_JOB_PARTITION", "champollion")
    selected = dict.fromkeys(t["parent"] for t in trials)
    latest = {}
    for job, entry in design["pending_jobs"].items():
        directory = Path(entry["execution"])
        latest[job] = {**entry, "files": {
            name: checked(lambda name=name: read(directory / name))
            for name in ("results.json", "verified.json", "evaluation.json", "curve.json")
        }}
    result = {
        "design_id": design["design_id"], "host": socket.gethostname(), "base": str(base),
        "pending_campaign_artifacts": latest,
        "data": checked(lambda: data_checks(design, base, trials)),
        "rollback": checked(lambda: rollback(design, base, backup)),
        "references": {key: checked(lambda: checkpoint_summary(
            verify_reference(base, design["references"][key], design["tokenizer"])))
            for key in (design["references"] if full_inventory else selected)},
        "cluster": {key: query(command) for key, command in {
            "partition": ["sinfo", "-p", partition, "-N", "-o", "%N|%T|%G|%C"],
            "queue": ["squeue", "-p", partition, "-o", "%.18i|%.8u|%.2t|%.10M|%.19S|%R"],
            "pending_start": ["squeue", "--start", "-p", partition, "-u", os.environ.get("USER", "")],
            "pending_archive_jobs": ["sacct", "-j", pending, "-X", "-P", "-o",
                                     "JobID,State,Elapsed,Eligible,Start,End,NodeList,ExitCode"],
            "associations": ["sacctmgr", "-n", "-P", "show", "assoc", "where", f"user={os.environ.get('USER', '')}",
                             "format=Account,Partition,QOS,GrpTRES,MaxJobs,MaxSubmitJobs"],
            "quota": ["quota", "-s"],
        }.items()},
        "storage": {str(p): checked(lambda p=p: shutil.disk_usage(p)._asdict())
                    for p in (base, backup if backup.exists() else backup.parent)},
    }
    if any(t["stage"] == "sft" for t in trials) and result["data"]["verified"]:
        from scripts.compute_sft_token_masses import load_cached_token_masses

        cache = base / "cache/sft_token_masses"
        result["sft_token_mass_caches"] = {
            name: checked(lambda name=name: load_cached_token_masses(name, 1024, cache)[0])
            for name in design["sources"]
        }
    if full_inventory:
        result["live_inventory"] = inventory(base)
    result["selected_payloads_ready"] = (result["data"]["verified"] and result["rollback"]["verified"]
                                         and all(result["references"][k]["verified"] for k in selected)
                                         and all(row["verified"] for row in result.get("sft_token_mass_caches", {}).values()))
    return result


def sft_config(trial, design):
    stage = {**deepcopy(trial["sft"]), "mixture_proportions": dict(zip(design["sources"], trial["q"], strict=True))}
    return {"mode": "sft", "experiment_id": trial["id"], "output_tag": trial["id"],
            "seed": design["seed"], "runtime": {"num_gpus": trial["ranks"]},
            "architecture": design["references"][trial["parent"]]["architecture"],
            "checkpoint": design["references"][trial["parent"]], "sft": stage,
            "evaluation": {"suite": "data/val", "batch_size": 256, "loss_sources": {"finemath": "finemath_joint64"},
                           "loss_tokens_per_source": 524288, "loss_device_batch_size": 4}}


def training_args(trial, design, parent):
    tag = trial["id"]
    if trial["stage"] == "sft":
        config = sft_config(trial, design)
        sft = config["sft"]
        require(sft["batch_tokens"] == sft["batch_size"] * config["architecture"]["context_length"]
                and sft["batch_size"] % (sft["device_batch_size"] * trial["ranks"]) == 0,
                f"Invalid SFT batch at {tag}")
        expected = parent.ledger["train_flops"] + sft["iterations"] * sft["batch_tokens"] * FLOPS_D12
        require(math.isclose(expected, trial["planned_final_flops"], rel_tol=1e-12), "SFT work or ledger changed")
        if trial["lane"] == "strict":
            config = runner_plan(config, parent)
            require(config["planned_compute"]["total_flops"] <= BUDGET, "Strict SFT plan exceeds B")
        return training_command(config, "sft", tag, parent)

    from nanochat.rl import COST_PER_TOKEN, PROBLEMS_PER_STEP
    require(PROBLEMS_PER_STEP % trial["ranks"] == 0, "Invalid RL rank count")
    r = trial["rl"]
    if trial["lane"] == "strict":
        estimated = (r["math_tokens"] + r["code_tokens"]) * COST_PER_TOKEN * FLOPS_D12
        require(estimated <= 0.75 * (BUDGET - parent.ledger["train_flops"]),
                "RL estimate leaves less than 25% of remaining headroom for complete steps")
    return launch(trial["ranks"]) + ["-m", "scripts.chat_rl", "--", "--source", "sft",
            "--model-tag", parent.tag, "--model-step", str(parent.step), "--output-tag", tag,
            "--math-tokens", str(r["math_tokens"]), "--code-tokens", str(r["code_tokens"]),
            "--save-every", str(r["save_every"]), "--device-type", "cuda"]


def child_evidence(base, trial, parent, step, data):
    stage, tag = trial["stage"], trial["id"]
    model = model_path(base, stage, tag, step)
    require(not model.parent.is_symlink() and is_zipfile(model), f"Incomplete output checkpoint: {model}")
    metadata = model.with_name(f"meta_{step:06}.json")
    meta = read(metadata)
    ledger = meta["compute_ledger"]
    last = ledger["stages"][-1]
    require(ledger["stages"][:-1] == parent["ledger"]["stages"] and
            last["parent"] == parent["spec"] and last["model_tag"] == tag and
            last["step"] == step and last["stage"] == stage, "Output lineage mismatch")
    require(last["uid"] not in {s["uid"] for s in ledger["stages"][:-1]}
            and all(math.isfinite(s["flops"]) and s["flops"] >= 0 for s in ledger["stages"])
            and math.isclose(sum(s["flops"] for s in ledger["stages"]), ledger["train_flops"], rel_tol=1e-12),
            "Invalid output compute ledger")
    if stage == "sft":
        sft = trial["sft"]
        tokens = step * sft["batch_tokens"]
        require(last["tokens"] == tokens and last["flops"] == tokens * FLOPS_D12
                and meta.get("sft_calibration") and meta.get("sft_exposure"),
                "SFT token accounting, calibration or exposure mismatch")
        saved = meta["user_config"]
        require(meta["batch_size"] == sft["batch_size"] and
                meta["device_batch_size"] == sft["device_batch_size"] and
                saved["num_iterations"] == sft["iterations"] and
                saved["load_optimizer"] == 1 and saved["repeat_to_iterations"] and
                all(saved[k] == v for k, v in sft["optimization"].items()) and
                list(meta["sft_calibration"]["requested_proportions"].values()) == trial["q"],
                "SFT settings differ from frozen recipe")
        from scripts.experiment_checkpoints import require_optimizer

        ckpt = read_checkpoint(base, stage, tag, step)
        require_optimizer(ckpt, trial["ranks"])
        require(all(is_zipfile(ckpt.directory / n) for n in ckpt.files if n.startswith("optim_")),
                "Incomplete SFT optimizer archive")
    stage_data = last["data"][stage]
    require(bool(stage_data) and all(data[stage].get(k) == v for k, v in stage_data.items()) and
            (stage != "rl" or stage_data == data["rl"]), f"Unexpected {stage} dataset fingerprints")
    return {"spec": f"{stage}:{tag}:{step}", "step": step, "meta": meta,
            "train_flops": ledger["train_flops"], "strict_budget": ledger["train_flops"] <= BUDGET,
            "model_sha256": sha(model), "metadata_sha256": sha(metadata)}


def runtime(ranks):
    import torch

    require(os.environ.get("SLURM_JOB_ID"), "Run workers inside an authorized Slurm allocation")
    require(torch.cuda.device_count() == ranks, f"Expose exactly {ranks} CUDA GPU(s) to this worker")
    packages = {}
    for package in ("torch", "triton", "flash-attn", "numpy", "tiktoken"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"host": socket.gethostname(), "slurm": {k: os.environ[k] for k in
            ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_PARTITION", "CUDA_VISIBLE_DEVICES")
            if k in os.environ}, "software": packages, "python": sys.version,
            "cuda": torch.version.cuda, "nccl": torch.cuda.nccl.version(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "gpu_inventory": query(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv"]),
            "topology": query(["nvidia-smi", "topo", "-m"])}


def invoke(command, log, base):
    env = {**os.environ, "NANOCHAT_BASE_DIR": str(base)}
    with log.open("x") as output:
        start = time.monotonic()
        subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - start


def train(design, trial, base, backup, executions, *, approved):
    require(approved, "Training requires --approved after campaign review")
    selected = (trial,)
    data = data_checks(design, base, selected)
    # Preflight/protect verify the original model bytes. Workers check the rollback
    # manifest and compare byte lengths without reading four multi-GB copies per trial.
    verify_rollback_receipt(design, base, backup)
    parent = verify_reference(base, design["references"][trial["parent"]], design["tokenizer"])
    data_flops({"meta": parent.meta})
    command = training_args(trial, design, parent)
    environment = runtime(trial["ranks"])
    directory = executions / trial["id"]
    directory.mkdir(parents=True)
    out = base / DIRS[trial["stage"]] / trial["id"]
    record = {"status": "incomplete", "design_id": design["design_id"], "trial": trial,
              "runtime": environment, "parent": checkpoint_summary(parent), "data": data, "command": command}
    if trial["stage"] == "rl":
        record["parent"]["model_sha256"] = sha(parent.model)
    write_json(directory / "training.json", record)
    try:
        require(not (out.exists() or out.is_symlink()), f"Refusing to overwrite {out}")
        # Reserve the tag even if an operator uses a different execution root.
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "final_phase_owner.json", {"recipe_id": trial["recipe_id"],
                   "design_id": design["design_id"], "execution": str(directory)})
        elapsed = invoke(command, directory / "train.log", base)
        parent.verify_unchanged()
        if trial["stage"] == "sft":
            steps = [*trial["sft"]["save_steps"], trial["sft"]["iterations"]]
        else:
            steps = sorted(int(p.stem.split("_")[1]) for p in out.glob("meta_*.json"))
            require(bool(steps), "Official RL trainer did not save a checkpoint")
        checkpoints = [child_evidence(base, trial, record["parent"], step, data) for step in steps]
        if trial["stage"] == "rl":
            last = checkpoints[-1]["meta"]["compute_ledger"]["stages"][-1]
            require(all(last[f"{d}_tokens"] >= trial["rl"][f"{d}_tokens"] for d in ("math", "code")),
                    "RL token target was not reached")
        write_json(directory / "training.json", {**record, "status": "completed",
                   "wall_seconds": elapsed, "checkpoints": checkpoints})
    except (OSError, ValueError, AssertionError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        write_json(directory / "training.json", {**record, "status": "failed", "error": str(error)})
        raise


def verify_rollback_receipt(design, base, backup):
    require(backup != base and not backup.is_relative_to(base), "Use a separate rollback directory")
    expected = {f"tokenizer/{k}": v for k, v in design["tokenizer"].items()}
    for key in ("90-sft-148", "60-sft-148"):
        ref = design["references"][key]
        expected.update({f"{DIRS['sft']}/{ref['tag']}/{name}": digest
                         for name, digest in ref["protected_hashes"].items()})
    require(read(backup / "SHA256SUMS.json") == expected, "Missing or mismatched rollback receipt")
    for path in expected:
        require(file_identity(base / path)["size"] == file_identity(backup / path)["size"],
                f"Rollback disagrees with live payload size: {path}")


def scoring_status(trial, checkpoint):
    if checkpoint["train_flops"] > BUDGET:
        return "over_budget"
    return "strict_budget_candidate" if trial["lane"] == "strict" else "exploratory_within_budget"


def data_flops(checkpoint):
    from nanochat.datapipe import read_manifest
    from scripts.make_submission import data_lineage

    costs = []
    for (kind, name), expected in data_lineage([checkpoint["meta"]]).items():
        manifest = read_manifest(name, kind)
        require(manifest and manifest["fingerprint"] == expected, f"Missing or changed lineage manifest: {kind}/{name}")
        costs.append(manifest["data_flops"])
    require(bool(costs) and all(math.isfinite(cost) and cost >= 0 for cost in costs), "Invalid data FLOP declarations")
    return sum(costs)


def validate_evaluation(report, outputs, checkpoint):
    from scripts.evaluate import OFFICIAL_CONFIG
    from tasks.eval_suite import aggregate_scores, load_suite

    require(report["model"] == checkpoint["spec"] and report["config"] == OFFICIAL_CONFIG
            and report["suite"] == "data/val", "Official evaluation configuration mismatch")
    require(report["budget"]["total_flops"] == checkpoint["train_flops"], "Evaluation FLOPs mismatch")
    require(report["summary"]["num_problems"] == sum(SUBSETS.values()), "Incomplete official evaluation")
    keys = ("id", "family", "subset")
    expected = load_suite(ROOT / "data/val")
    require(sorted(tuple(x[k] for k in keys) for x in outputs) ==
            sorted(tuple(x[k] for k in keys) for x in expected), "Prediction IDs do not match the official suite")
    require(all(type(row["correct"]) is bool for row in outputs), "Malformed prediction outcome")
    scores = aggregate_scores(outputs)
    require({k: v["n"] for k, v in scores["subsets"].items()} == SUBSETS and
            scores == {k: report["summary"][k] for k in scores}, "Evaluation scores disagree with predictions")


def evaluate(design, trial, base, executions, step, *, approved, attempt=1):
    require(approved, "Evaluation requires --approved after campaign review")
    directory = executions / trial["id"]
    record = read(directory / "training.json")
    require(record["status"] == "completed" and record["design_id"] == design["design_id"]
            and record["trial"] == trial, "Training completion record does not match design")
    ckpt = next((x for x in record["checkpoints"] if x["step"] == step), None) if step is not None else record["checkpoints"][-1]
    require(ckpt is not None, "Requested step was not recorded at training completion")
    model = model_path(base, trial["stage"], trial["id"], ckpt["step"])
    expected = {model.name: ckpt["model_sha256"], f"meta_{ckpt['step']:06}.json": ckpt["metadata_sha256"]}
    verify_hashes(model.parent, expected)
    data_checks(design, base, ())
    environment = runtime(1)
    declared = data_flops(ckpt)
    require(attempt >= 1, "Evaluation attempt must be positive")
    name = f"eval-{ckpt['step']:06}"
    target = directory / (name if attempt == 1 else f"{name}-attempt-{attempt}")
    target.mkdir()
    report, outputs = target / "evaluation.json", target / "outputs.jsonl"
    command = [sys.executable, "-m", "scripts.evaluate", "--model", ckpt["spec"], "--suite", "data/val",
               "--batch-size", "256", "--output", str(report), "--save-outputs", str(outputs),
               "--data-flops", str(declared), "--device-type", "cuda"]
    status = {"status": "incomplete", "design_id": design["design_id"], "recipe_id": trial["recipe_id"],
              "lane": trial["lane"], "runtime": environment, "checkpoint": ckpt, "command": command}
    write_json(target / "result.json", status)
    try:
        elapsed = invoke(command, target / "evaluate.log", base)
        verify_hashes(model.parent, expected)
        result = read(report)
        require(result["budget"]["data_flops"] == declared, "Evaluation data FLOPs mismatch")
        validate_evaluation(result, [json.loads(x) for x in outputs.read_text().splitlines()], ckpt)
        write_json(target / "result.json", {**status, "status": "completed", "wall_seconds": elapsed,
                   "eligibility": scoring_status(trial, ckpt), "summary": result["summary"],
                   "artifacts": {p.name: sha(p) for p in (report, outputs)}})
    except (OSError, ValueError, AssertionError, KeyError, subprocess.SubprocessError) as error:
        write_json(target / "result.json", {**status, "status": "failed", "error": str(error)})
        raise


def collect(design, executions):
    """Report evaluation records even if a reviewed payload was later pruned."""
    results = []
    ledger = {}
    progress = {"unstarted": 0, "incomplete": 0, "failed": 0, "completed": 0}
    for trial in design["trials"]:
        directory = executions / trial["id"]
        training = directory / "training.json"
        if not training.exists():
            progress["incomplete" if directory.exists() else "unstarted"] += 1
            continue
        execution = read(training)
        require(execution["design_id"] == design["design_id"] and execution["trial"] == trial,
                f"Training record mismatch: {directory}")
        progress[execution["status"]] += 1
        if execution["status"] == "completed":
            stage = execution["checkpoints"][-1]["meta"]["compute_ledger"]["stages"][-1]
            require(stage["uid"] not in ledger, f"Duplicate newly trained stage UID: {stage['uid']}")
            ledger[stage["uid"]] = stage["flops"]
        for path in sorted(directory.glob("eval-*/result.json")):
            row = read(path)
            require(row["design_id"] == design["design_id"] and row["recipe_id"] == trial["recipe_id"],
                    f"Evaluation record mismatch: {path}")
            if row["status"] == "completed":
                verify_hashes(path.parent, row["artifacts"])
            results.append({"trial": trial["id"], "evidence": str(path), "status": row["status"],
                            "step": row["checkpoint"]["step"], "lane": row["lane"],
                            "eligibility": row.get("eligibility"), "score": row.get("summary"),
                            "lineage_flops": row["checkpoint"]["train_flops"]})
    return {"design_id": design["design_id"], "training_progress": progress,
            "completed_new_training_flops": sum(ledger.values()), "evaluations": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/experiments/final_phase.json")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--executions", type=Path, required=True)
    for action in ("preflight", "protect", "train", "evaluate"):
        opt = sub.add_parser(action)
        opt.add_argument("--base", type=Path, required=True)
        if action != "evaluate":
            opt.add_argument("--backup", type=Path, required=True)
        if action == "preflight":
            opt.add_argument("--trial", action="append", default=[])
            opt.add_argument("--inventory", action="store_true")
        if action in ("train", "evaluate"):
            opt.add_argument("--trial", required=True)
            opt.add_argument("--executions", type=Path, required=True)
            opt.add_argument("--approved", action="store_true")
        if action == "evaluate":
            opt.add_argument("--step", type=int)
            opt.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "plan":
        payload = make_plan()
        with args.manifest.open("x") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return
    design = load_design(args.manifest)
    if args.action == "collect":
        print(json.dumps(collect(design, args.executions.resolve()), indent=2))
        return
    trials = {t["id"]: t for t in design["trials"]}
    base = args.base.resolve()
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    if args.action == "protect":
        print(json.dumps(rollback(design, base, args.backup.resolve(), copy_files=True), indent=2))
    elif args.action == "preflight":
        selected = [trials[t] for t in args.trial] if args.trial else list(trials.values())
        result = preflight(design, base, args.backup.resolve(), selected, full_inventory=args.inventory)
        print(json.dumps(result, indent=2))
        if not result["selected_payloads_ready"]:
            sys.exit(2)
    elif args.action == "train":
        train(design, trials[args.trial], base, args.backup.resolve(), args.executions.resolve(),
              approved=args.approved)
    else:
        evaluate(design, trials[args.trial], base, args.executions.resolve(), args.step, approved=args.approved, attempt=args.attempt)


if __name__ == "__main__":
    main()
