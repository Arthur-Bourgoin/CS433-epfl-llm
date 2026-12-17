"""Workers for the autonomous campaign. Protected trainers are called unchanged."""
import argparse
import os
from pathlib import Path
from datetime import datetime, timezone
import time
from zipfile import is_zipfile

from nanochat.datapipe import fingerprints, read_manifest
from runs import final_phase_campaign as phase
from runs.final_autonomous_design import base_config
from runs.final_phase_plan import BUDGET, FLOPS_D12, sha
from scripts.experiment_checkpoints import read_checkpoint, require_optimizer
from scripts.run_experiment import Experiment, checkpoint_tag_lock, plan, training_command, write_json


def new_parent_evidence(checkpoint, trial):
    result = checkpoint.reference(trial["id"])
    config = trial["architecture"]
    stage = checkpoint.ledger["stages"][-1]
    shares = dict.fromkeys(("fineweb", "finemath", "codeparrot"), 0.0)
    for alias, weight in stage["mixture"].items():
        if weight > 0:
            registry = read_manifest(alias, "pretrain")["spec"]["registry"]
            shares[registry] += weight
    result.update(architecture=config, archived_flops=checkpoint.ledger["train_flops"],
                  flops_per_token=trial["flops_per_token"], model_sha256=sha(checkpoint.model),
                  p=list(shares.values()))
    return result


def pretrain(design, trial, base, backup, executions):
    phase.data_checks(design, base, ())
    phase.verify_rollback_receipt(design, base, backup)
    config = plan(base_config(trial, design))
    data = fingerprints([k for k, w in config["pretraining"]["mixture"].items() if w > 0], "pretrain")
    phase.require(data == {k: design["pt_fingerprints"][k] for k in data}, "PT source fingerprint drift")
    env = phase.runtime(trial["ranks"])
    directory = executions / trial["id"]
    directory.mkdir()
    target = base / "base_checkpoints" / trial["id"]
    record = {"status": "incomplete", "design_id": design["design_id"], "trial": trial,
              "runtime": env, "data": {"pretrain": data}, "config": config,
              "command": training_command(config, "pretraining", trial["id"])}
    write_json(directory / "training.json", record)
    with checkpoint_tag_lock(base, trial["id"]):
        try:
            phase.require(not target.exists() and not target.is_symlink(), "Refusing to overwrite PT payload")
            start = time.monotonic()
            experiment = Experiment(config, directory, base, design["tokenizer"], None)
            checkpoint = experiment.train("pretraining")
            stage = checkpoint.ledger["stages"][-1]
            phase.require(len(checkpoint.ledger["stages"]) == 1 and stage["data"]["pretrain"] == data
                          and checkpoint.ledger["train_flops"] == trial["planned_final_flops"],
                          "PT cost or provenance mismatch")
            reference = new_parent_evidence(checkpoint, trial)
            row = {"spec": checkpoint.spec, "train_flops": checkpoint.ledger["train_flops"],
                   "step": checkpoint.step, "model_sha256": reference["model_sha256"],
                   "metadata_sha256": checkpoint.metadata_sha256, "meta": checkpoint.meta}
            write_json(directory / "training.json", {**record, "status": "completed", "checkpoints": [row],
                       "wall_seconds": time.monotonic() - start, "new_reference": reference})
        except Exception as error:
            write_json(directory / "training.json", {**record, "status": "failed", "error": str(error)})
            raise


def special_child(base, trial, parent, step, data):
    ckpt = read_checkpoint(base, "sft", trial["id"], step)
    require_optimizer(ckpt, trial["ranks"])
    phase.require(all(is_zipfile(ckpt.directory / name) for name in ckpt.files if name.endswith(".pt")),
                  "SFT checkpoint archive incomplete")
    stage = ckpt.ledger["stages"][-1]
    sft = trial["sft"]
    saved = ckpt.meta["user_config"]
    phase.require(ckpt.ledger["stages"][:-1] == parent.ledger["stages"]
                  and stage["parent"] == parent.spec and ckpt.meta["model_config"] == parent.meta["model_config"]
                  and stage["tokens"] == step * sft["batch_tokens"]
                  and stage["flops"] == stage["tokens"] * trial["flops_per_token"]
                  and ckpt.meta["batch_size"] == sft["batch_size"]
                  and ckpt.meta["device_batch_size"] == sft["device_batch_size"]
                  and saved["load_optimizer"] == sft["load_optimizer"] and saved["repeat_to_iterations"]
                  and saved["num_iterations"] == sft["iterations"]
                  and all(saved[k] == v for k, v in sft["optimization"].items()),
                  "SFT training configuration or lineage differs from the frozen recipe")
    calibration = ckpt.meta["sft_calibration"]
    actual_data = stage["data"]["sft"]
    phase.require(list(calibration["requested_proportions"].values()) == trial["q"]
                  and ckpt.meta["sft_exposure"] and actual_data
                  and all(data["sft"].get(k) == v for k, v in actual_data.items()), "SFT data mismatch")
    return {"spec": ckpt.spec, "meta": ckpt.meta, "step": step, "train_flops": ckpt.ledger["train_flops"],
            "strict_budget": ckpt.ledger["train_flops"] <= BUDGET, "model_sha256": sha(ckpt.model),
            "metadata_sha256": ckpt.metadata_sha256}


def special_sft(design, trial, base, backup, executions):
    data = phase.data_checks(design, base, [trial])
    phase.verify_rollback_receipt(design, base, backup)
    ref = design["references"][trial["parent"]]
    parent = phase.verify_reference(base, ref, design["tokenizer"])
    phase.data_flops({"meta": parent.meta})
    config = phase.sft_config(trial, design)
    stage = config["sft"]
    expected = parent.ledger["train_flops"] + stage["iterations"] * stage["batch_tokens"] * trial["flops_per_token"]
    phase.require(abs(expected - trial["planned_final_flops"]) <= 4096, "Pre-launch SFT cost mismatch")
    if trial["lane"] == "strict":
        config = plan(config, parent)
        phase.require(config["planned_compute"]["total_flops"] <= BUDGET, "Strict SFT planner rejected cost")
    command = training_command(config, "sft", trial["id"], parent)
    environment = phase.runtime(trial["ranks"])
    directory = executions / trial["id"]
    directory.mkdir()
    out = base / "chatsft_checkpoints" / trial["id"]
    record = {"status": "incomplete", "design_id": design["design_id"], "trial": trial,
              "runtime": environment, "parent": phase.checkpoint_summary(parent), "data": data, "command": command}
    write_json(directory / "training.json", record)
    try:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "final_phase_owner.json", {"recipe_id": trial["recipe_id"],
                   "design_id": design["design_id"], "execution": str(directory)})
        elapsed = phase.invoke(command, directory / "train.log", base)
        parent.verify_unchanged()
        steps = [*stage["save_steps"], stage["iterations"]]
        checkpoints = [special_child(base, trial, parent, step, data) for step in steps]
        write_json(directory / "training.json", {**record, "status": "completed",
                   "wall_seconds": elapsed, "checkpoints": checkpoints})
    except Exception as error:
        write_json(directory / "training.json", {**record, "status": "failed", "error": str(error)})
        raise


def train(design, trial, base, backup, executions):
    if trial["stage"] != "base":
        ref = design["references"][trial["parent"]]
        if "model_sha256" in ref:
            model = phase.model_path(base, ref["source"], ref["tag"], ref["step"])
            phase.verify_hashes(model.parent, {model.name: ref["model_sha256"]})
    if trial["stage"] == "base":
        pretrain(design, trial, base, backup, executions)
    elif trial["stage"] == "sft" and (trial["flops_per_token"] != FLOPS_D12 or not trial["sft"]["load_optimizer"]):
        special_sft(design, trial, base, backup, executions)
    else:
        phase.require(trial["flops_per_token"] == FLOPS_D12, "RL currently uses the d12 policy campaign")
        phase.train(design, trial, base, backup, executions, approved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--executions", type=Path, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--start-before")
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    base = args.base.resolve()
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    phase.require(os.environ.get("SLURM_JOB_ID"), "Workers require an active Slurm allocation")
    if args.start_before:
        phase.require(datetime.now(timezone.utc) < datetime.fromisoformat(args.start_before),
                      "Queue delay exceeded this job's start cutoff")
    design = phase.load_design(args.manifest)
    trial, = design["trials"]
    if args.step is None:
        train(design, trial, base, args.backup.resolve(), args.executions.resolve())
    else:
        phase.evaluate(design, trial, base, args.executions.resolve(), args.step, approved=True, attempt=args.attempt)


if __name__ == "__main__":
    main()
