"""Aggregate experiment JSON files into per-category CSVs (no pandas required)."""
import argparse
import csv
import json
from pathlib import Path


VARIANCE_CATEGORIES = {"baseline_variance", "mixture_variance"}
FIELDS = ["id", "status", "depth", "width", "sft_target_fraction", "sft_actual_fraction",
          "pretraining_iterations", "sft_iterations", "pretraining_tokens", "sft_tokens",
          "pretraining_flops", "sft_flops", "rl_flops", "total_flops",
          "web_loss", "math_loss", "code_loss", "arithmetic", "gsm8k_easy",
          "python_math", "mbpp_easy", "overall", "num_gpus", "gpu", "gpu_hours",
          "git_commit", "source_sha256", "checkpoint", "job_id"]


def collect(root, output):
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for category in sorted(p for p in root.iterdir() if p.is_dir()):
        rows = []
        for config_path in sorted(category.glob("*/config.json")):
            config = json.loads(config_path.read_text())
            path = config_path.with_name("results.json")
            result = json.loads(path.read_text()) if path.exists() else {}
            arch, pre, sft = config["architecture"], config["pretraining"], config["sft"]
            compute, bench = result.get("compute", {}), result.get("benchmarks", {})
            runtime, provenance = result.get("runtime", {}), result.get("provenance", {})
            loss = result.get("validation_loss", {})
            row = {"id": config["experiment_id"], "status": result.get("status", "not_submitted"),
                   "depth": arch["depth"], "width": arch["width"],
                   "sft_target_fraction": sft["target_budget_fraction"],
                   "pretraining_iterations": pre["iterations"], "sft_iterations": sft["iterations"],
                   "sft_actual_fraction": compute.get("sft_flops", 0) / 3e18 if compute else None,
                   "web_loss": loss.get("fineweb"), "math_loss": loss.get("finemath"),
                   "code_loss": loss.get("codeparrot"), **compute, **bench,
                   "num_gpus": runtime.get("num_gpus"), "gpu": runtime.get("gpu"),
                   "gpu_hours": runtime.get("gpu_hours"), "git_commit": provenance.get("git_commit"),
                   "source_sha256": provenance.get("source_sha256"),
                   "checkpoint": result.get("checkpoint"), "job_id": runtime.get("job_id")}
            rows.append(row)
        # Atomic replacement avoids exposing a partially-written CSV to readers.
        category_dir = output / ("variance" if category.name in VARIANCE_CATEGORIES else category.name)
        category_dir.mkdir(parents=True, exist_ok=True)
        target = category_dir / f"{category.name}.csv"
        temporary = target.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(target)
        counts[category.name] = len(rows)
    if VARIANCE_CATEGORIES.intersection(counts):
        from scripts.aggregate_variance import aggregate
        aggregate(root, output / "variance")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--output", type=Path, default=Path("results"), help="Parent directory for campaign outputs")
    args = parser.parse_args()
    print(collect(args.root, args.output))


if __name__ == "__main__":
    main()
