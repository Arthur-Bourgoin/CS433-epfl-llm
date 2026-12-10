"""Summarize same-seed mixture reproducibility; ignore incomplete results."""
import csv
import json
from pathlib import Path
import statistics


def aggregate_category(root, output, category, expected_runs):
    completed = []
    statuses = {}
    for path in sorted((root / category).glob("*/results.json")):
        result = json.loads(path.read_text())
        statuses[result["experiment_id"]] = result["status"]
        if result["status"] == "completed":
            completed.append(result)
    metrics = ["overall", "arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]
    rows = []
    for metric in metrics:
        values = [r["benchmarks"][metric] for r in completed]
        rows.append({"metric": metric, "n": len(values),
                     "mean": statistics.mean(values) if values else None,
                     "std": statistics.stdev(values) if len(values) > 1 else None,
                     "min": min(values) if values else None, "max": max(values) if values else None})
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{category}_summary.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"seed": 42, "expected_runs": expected_runs, "completed_runs": len(completed),
        "note": "Same-seed execution variability, not independent-seed uncertainty.",
        "statuses": statuses, "metrics": rows}, indent=2) + "\n")
    temporary.replace(target)
    target = output / f"{category}_summary.csv"
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def aggregate(root, output):
    if (root / "mixture_variance").exists():
        aggregate_category(root, output, "mixture_variance", 15)
    if (root / "baseline_variance").exists():
        aggregate_category(root, output, "baseline_variance", 5)


if __name__ == "__main__":
    aggregate(Path("experiments"), Path("results/variance"))
