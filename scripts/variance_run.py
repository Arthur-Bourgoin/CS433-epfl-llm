"""Run one historical SFT repeat or one official evaluation without pipeline changes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.variance_plan import ROOT, write


def command_output(argv):
    r = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {"returncode": r.returncode, "output": r.stdout}


def verify_outputs(directory):
    evaluation = json.loads((directory / "evaluation.json").read_text())
    outputs = [json.loads(line) for line in (directory / "outputs.jsonl").read_text().splitlines()]
    assert len(outputs) == 638 and len({r["id"] for r in outputs}) == 638
    assert evaluation["config"]["temperature"] == 0
    assert evaluation["config"]["num_samples"] == 1 and evaluation["config"]["max_new_tokens"] == 512
    assert all("output" in r and "correct" in r for r in outputs)
    assert evaluation["budget"]["within_budget"]
    return evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    directory = args.config.parent
    output = directory / "results.json"
    if output.exists() and json.loads(output.read_text()).get("status") in {"running", "completed"}:
        raise RuntimeError(f"Already started: {output}")
    audit = json.loads((ROOT / "audit.json").read_text())
    parent = config["parent"]
    for name, expected in audit["immutable_files"].items():
        if f"rayane_{parent}/" in name:
            stat = Path(name).stat()
            assert stat.st_size == expected["bytes"] and stat.st_mtime_ns == expected["mtime_ns"], name
    for name, expected in audit["protected_and_training_files"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected["historical"], name
    if config["kind"] == "inference":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[0]
    import torch
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.flash_attention import USE_FA3, HAS_FA3
    provenance = {"torch": torch.__version__, "cuda": torch.version.cuda,
        "nccl": torch.cuda.nccl.version(), "precision": str(COMPUTE_DTYPE), "fp8": False,
        "has_fa3": HAS_FA3, "use_fa3": USE_FA3, "python": sys.version,
        "hostname": os.uname().nodename, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_inventory": command_output(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"]),
        "gpu_topology": command_output(["nvidia-smi", "topo", "-m"]),
        "cuda_rank_mapping": [{"local_rank": i, "device_name": torch.cuda.get_device_name(i),
                               "uuid": str(getattr(torch.cuda.get_device_properties(i), "uuid", "unavailable"))}
                              for i in range(torch.cuda.device_count())],
        "job": command_output(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]]),
        "concurrency_at_start": command_output(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%j|%T|%N"]),
        "git_commit": command_output(["git", "rev-parse", "HEAD"])["output"].strip(),
        "archive_sha256": audit["archive_sha256"], "tokenizer_sha256": audit["tokenizer_sha256"],
        "source_snapshot": os.environ.get("EXPERIMENT_SOURCE_SNAPSHOT"),
        "checkpoint_files": {k:v for k,v in audit["immutable_files"].items() if f"rayane_{parent}/" in k}}
    write(directory / "provenance.json", provenance)
    start = time.time()
    result = {"id": config["id"], "kind": config["kind"], "parent": parent,
        "repetition": config["repetition"], "seed": 42, "status": "running", "provenance": provenance,
        "job_id": os.environ["SLURM_JOB_ID"], "started_at": datetime.now(timezone.utc).isoformat(),
        "start_unix": start, "durations": {}, "additional_training_flops": 0}
    write(output, result)
    commands = []
    def run(argv, stage):
        result["stage"] = stage
        write(output, result)
        commands.append({"stage": stage, "argv": argv})
        write(directory / "commands.json", commands)
        t = time.monotonic()
        with (directory / f"{stage}.log").open("w") as log:
            process = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
        result["durations"][stage] = time.monotonic() - t
        if process.returncode:
            raise RuntimeError(f"{stage} failed ({process.returncode}); inspect {directory}/{stage}.log")
    try:
        base = Path(os.environ["NANOCHAT_BASE_DIR"])
        if config["kind"] == "sft":
            assert torch.cuda.device_count() == 8
            outdir = base / "chatsft_checkpoints" / config["output_tag"]
            if outdir.exists():
                raise FileExistsError(outdir)
            sft = config["recipe"]["sft"]
            argv = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
                    "-m", "scripts.chat_sft", "--", "--model-tag", f"rayane_{parent}",
                    "--model-step", "7246", "--output-tag", config["output_tag"],
                    "--num-iterations", "148", "--batch-size", "512", "--device-batch-size", "16",
                    "--max-seq-len", "1024", "--load-optimizer", "1", "--run", "dummy", "--val-every", "-1",
                    "--mixture", ",".join(f"{k}:{v}" for k,v in sft["mixture"].items()),
                    "--eval-every", "200", "--eval-tokens", "524288", "--save-every", "200"]
            for k,v in sft["optimization"].items():
                argv.extend(["--" + k.replace("_", "-"), str(v)])
            argv.append("--repeat-to-iterations")
            run(argv, "sft")
            meta = json.loads((outdir / "meta_000148.json").read_text())
            original = json.loads((base / "base_checkpoints" / f"rayane_{parent}" / "meta_007246.json").read_text())
            assert meta["step"] == 148 and meta["total_batch_size"] == 524288
            assert meta["compute_ledger"]["stages"][:-1] == original["compute_ledger"]["stages"]
            stage = meta["compute_ledger"]["stages"][-1]
            assert stage["stage"] == "sft" and stage["tokens"] == 148 * 524288
            assert abs(stage["flops"] - 60046741314994176) < 1
            log = (directory / "sft.log").read_text()
            assert "Loaded optimizer state" in log, "Missing historical optimizer warm-start"
            result["additional_training_flops"] = stage["flops"]
            result["compute_ledger"] = meta["compute_ledger"]
            write(directory / "checkpoint_meta.json", meta)
            model = f"sft:{config['output_tag']}:148"
        else:
            assert torch.cuda.device_count() == 1, "One visible GPU required for inference repeats"
            model = f"sft:rayane_{parent}:148"
        result["model"] = model
        run([sys.executable, "-m", "scripts.evaluate", "--model", model,
             "--suite", "data/val", "--batch-size", "256", "--output", str(directory / "evaluation.json"),
             "--save-outputs", str(directory / "outputs.jsonl")], "evaluation")
        evaluation = verify_outputs(directory)
        result["scores_pp"] = {name.split("/")[-1]: 100*s["accuracy"] for name,s in evaluation["summary"]["subsets"].items()}
        result["scores_pp"]["overall"] = 100*evaluation["summary"]["final_score"]
        result["benchmark_only_seconds"] = [float(x) for x in re.findall(r"Evaluation time: ([0-9.]+)s", (directory/"evaluation.log").read_text())]
        result["scoring_log_indications"] = [line for line in (directory/"evaluation.log").read_text().splitlines()
                                             if re.search(r"timeout|timed out|Traceback|Error", line, re.I)]
        result["status"] = "completed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = repr(error)
        raise
    finally:
        result["end_unix"] = time.time()
        result["wall_seconds"] = time.time() - start
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        result["active_gpu_hours"] = (8 * result["durations"].get("sft", 0) + result["durations"].get("evaluation", 0)) / 3600
        result["allocated_gpu_hours"] = result["wall_seconds"] * (8 if config["kind"] == "sft" else 1) / 3600
        result["exclusive_node_capacity_gpu_hours"] = result["wall_seconds"] * 8 / 3600
        write(output, result)


if __name__ == "__main__":
    main()
