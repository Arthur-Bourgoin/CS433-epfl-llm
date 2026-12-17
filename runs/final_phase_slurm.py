"""Admit a bounded batch of final-phase jobs to an existing Slurm cluster."""
import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys

from filelock import FileLock

from mixture_optimization.campaign_slurm import Slurm, command
from runs.final_phase_campaign import load_design, preflight, require, verify_rollback_receipt, write_json
from runs.final_phase_plan import ROOT, read


def trial_priority(trial):
    if trial["arm"] == "A":
        sft = trial["sft"]
        lr = sft["optimization"]["init_lr_frac"]
        if trial["parent"] in ("90", "60") and lr in (.8, 1.2) and sft["batch_size"] in (512, 128):
            if "-legacy" not in trial["id"] and "-repeat" not in trial["id"]:
                return (0, -sft["batch_size"], trial["parent"] != "90", lr)
    if trial["arm"] == "B" and trial["sft"]["iterations"] >= 800:
        return (0,)
    if trial["arm"] == "D":
        if trial.get("category") == "global" and trial["sft"]["batch_size"] == 128 and trial["slot"].endswith("-1"):
            return (0,)
        if trial.get("contrast") == "mbpp-by-background":
            return (1,)
    return (2,)


def select_training(design, executions, reserved, wave, arms):
    groups = {arm: [] for arm in ("C", "A", "B", "D") if arm in arms}
    for t in design["trials"]:
        if t["arm"] in groups and t["wave"] <= wave and f"train/{t['id']}" not in reserved:
            if not (executions / t["id"]).exists():
                groups[t["arm"]].append(t)
    for group in groups.values():
        group.sort(key=trial_priority)
    count = max(map(len, groups.values()), default=0)
    return [(t, "train", None) for i in range(count) for group in groups.values() for t in group[i:i+1]]


def select_evaluation(design, executions, reserved, arms, *, intermediate=False):
    selected, probes = [], []
    for trial in design["trials"]:
        path = executions / trial["id"] / "training.json"
        if trial["arm"] not in arms or not path.is_file():
            continue
        training = read(path)
        require(training["design_id"] == design["design_id"] and training["trial"] == trial,
                f"Training is from a different campaign: {path}")
        if training["status"] != "completed":
            continue
        last = training["checkpoints"][-1]
        for checkpoint in training["checkpoints"]:
            step = checkpoint["step"]
            if checkpoint == last:
                group = selected
            elif intermediate and step in trial.get("preferred_intermediate_evals", []):
                group = probes
            else:
                continue
            if (f"evaluate/{trial['id']}/{step}" not in reserved
                    and not (path.parent / f"eval-{step:06}").exists()):
                group.append((trial, "evaluate", step))
    return selected + probes


def submit_argv(args, trial, action, step):
    ranks = trial["ranks"] if action == "train" else 1
    worker = [sys.executable, "-m", "runs.final_phase_campaign", "--manifest", str(args.manifest.resolve()),
              action, "--base", str(args.base), "--executions", str(args.executions),
              "--trial", trial["id"], "--approved"]
    if action == "train":
        worker += ["--backup", str(args.backup)]
    else:
        worker += ["--step", str(step)]
    tail = f"-e{step}" if action == "evaluate" else ""
    argv = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--no-requeue", "--export=ALL",
            f"--partition={args.partition}", f"--gres=gpu:{args.gpu_type}:{ranks}",
            f"--cpus-per-task={8 * ranks}", f"--mem={48 * ranks}G",
            f"--time={'00:15:00' if action == 'evaluate' else '01:30:00' if ranks == 4 else '00:45:00'}",
            f"--chdir={ROOT}", f"--job-name={trial['id']}{tail}",
            f"--output={args.executions / 'slurm' / '%x-%j.out'}"]
    if args.account:
        argv.append(f"--account={args.account}")
    if args.qos:
        argv.append(f"--qos={args.qos}")
    return argv + ["--wrap", "exec " + shlex.join(worker)]


def admit(args, design, run=command):
    for utility in ("sinfo", "squeue", "sbatch"):
        require(shutil.which(utility) is not None, f"{utility} unavailable. Use the authorized cluster checkout.")
    require(args.base.is_dir(), f"Shared checkpoint/data root unavailable: {args.base}")
    require(args.limit > 0 and args.count > 0 and args.free_gib > 0, "Limits and storage floor must be positive")
    require(shutil.disk_usage(args.base).free >= args.free_gib * 2**30, "Shared storage is below admission floor")
    Slurm({"partition": args.partition, "gpu_type": args.gpu_type, "cpus": 64, "gpus": 8}, run=run).info()
    os.environ["NANOCHAT_BASE_DIR"] = str(args.base)
    os.environ["SLURM_JOB_PARTITION"] = args.partition
    verify_rollback_receipt(design, args.base, args.backup)
    args.executions.mkdir(parents=True, exist_ok=True)
    (args.executions / "slurm").mkdir(exist_ok=True)
    path = args.executions / "admission.json"
    with FileLock(str(path) + ".lock", timeout=10):
        ledger = read(path) if path.exists() else {"design_id": design["design_id"], "jobs": {}}
        require(ledger["design_id"] == design["design_id"], "Use a separate execution root for this design")
        active = run(["squeue", "--noheader", "-u", getpass.getuser(), "-p", args.partition, "-o", "%i"]).splitlines()
        count = min(args.count, max(0, args.limit - len(active)))
        evaluations = select_evaluation(design, args.executions, ledger["jobs"], args.arms,
                                        intermediate=args.intermediate)
        training = select_training(design, args.executions, ledger["jobs"], args.wave, args.arms)
        candidates = (evaluations + training)[:count]
        selected = [t for t, action, _ in candidates if action == "train"]
        if selected:
            readiness = preflight(design, args.base, args.backup, selected)
            write_json(args.executions / "last_admission_preflight.json", readiness)
            require(readiness["selected_payloads_ready"], "Selected inputs failed preflight. See last_admission_preflight.json.")
        completed = []
        for trial, action, step in candidates:
            key = f"{action}/{trial['id']}" + (f"/{step}" if step is not None else "")
            argv = submit_argv(args, trial, action, step)
            record = {"status": "submission_pending", "argv": argv,
                      "time": datetime.now(timezone.utc).isoformat()}
            # If sbatch times out or the process is interrupted, the receipt
            # blocks accidental double submission pending operator reconciliation.
            ledger["jobs"][key] = record
            write_json(path, ledger)
            response = run(argv).split(";", 1)[0].strip()
            require(bool(re.fullmatch(r"[0-9]+", response)), f"Unexpected sbatch response: {response!r}")
            record.update(status="submitted", job_id=response)
            write_json(path, ledger)
            completed.append({"trial": trial["id"], "action": action, "step": step, "job": response})
        return {"active_before": len(active), "limit": args.limit, "submitted": completed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/experiments/final_phase_expanded.json")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--executions", type=Path, required=True)
    parser.add_argument("--partition", default="champollion")
    parser.add_argument("--gpu-type", default="nvidia_a100-sxm4-80gb")
    parser.add_argument("--account")
    parser.add_argument("--qos")
    parser.add_argument("--arms", default="CABD")
    parser.add_argument("--wave", type=int, choices=(1, 2), default=1)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--free-gib", type=float, default=100)
    parser.add_argument("--intermediate", action="store_true")
    args = parser.parse_args()
    require(bool(args.arms) and set(args.arms) <= set("ABCD"), "Select one or more of A, B, C and D")
    for field in ("base", "backup", "executions"):
        setattr(args, field, getattr(args, field).resolve())
    try:
        print(json.dumps(admit(args, load_design(args.manifest)), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
