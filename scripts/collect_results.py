"""Aggregate experiment JSON files into per-category CSVs (no pandas required)."""
import argparse
import csv
import json
from pathlib import Path


FIELDS = ["id", "status", "filter_type", "filter_function", "threshold", "source",
          "raw_docs", "filtered_docs", "train_docs", "train_chars", "retention_fraction",
          "depth", "width", "sft_target_fraction", "sft_actual_fraction",
          "pretraining_iterations", "sft_iterations", "pretraining_tokens", "sft_tokens",
          "pretraining_flops", "sft_flops", "rl_flops", "total_flops",
          "web_loss", "math_loss", "code_loss", "arithmetic", "gsm8k_easy",
          "python_math", "mbpp_easy", "overall", "num_gpus", "gpu", "gpu_hours",
          "git_commit", "source_sha256", "checkpoint", "job_id", "partition"]


def collect(root, output):
    output.mkdir(parents=True, exist_ok=True)
    category_counts = {}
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
            filtering = config.get("filter", {})
            manifest = result.get("data_manifests", {}).get(filtering.get("source"), {})
            counts = manifest.get("counts", {})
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
                   "checkpoint": result.get("checkpoint"), "job_id": runtime.get("job_id"),
                   "partition": runtime.get("partition")}
            row.update({"filter_type": filtering.get("type"), "filter_function": filtering.get("function"),
                        "threshold": filtering.get("threshold"), "source": filtering.get("source"),
                        "raw_docs": counts.get("raw"), "filtered_docs": counts.get("filtered"),
                        "train_docs": counts.get("train"), "train_chars": manifest.get("train_chars"),
                        "retention_fraction": ((counts.get("train", 0) + counts.get("val", 0)) / counts["raw"])
                        if counts.get("raw") else None})
            rows.append(row)
        # Atomic replacement avoids exposing a partially-written CSV to readers.
        target = output / f"{category.name}.csv"
        temporary = target.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(target)
        category_counts[category.name] = len(rows)
    from scripts.aggregate_filter_repeats import aggregate
    aggregate(root, output)
    return category_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(collect(args.root, args.output))


if __name__ == "__main__":
    main()
