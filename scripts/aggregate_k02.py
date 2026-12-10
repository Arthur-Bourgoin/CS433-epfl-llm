"""K02 mean and sample SD in percentage points, with and without initial run."""
import csv
import json
from pathlib import Path
import statistics


def aggregate(root, out):
    if not (root / "kimi_k02_repeats").exists():
        return
    paths = sorted((root / "kimi_k02_repeats").glob("*/results.json"))
    repeats = [json.loads(p.read_text()) for p in paths]
    initial = json.loads((root / "kimi_training/K02/results.json").read_text())
    rows = []
    for group, results, expected in [("five_new_runs", repeats, 5), ("initial_plus_repeats", [initial, *repeats], 6)]:
        done = [r for r in results if r["status"] == "completed"]
        for metric in ["overall", "arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]:
            values = [100 * r["benchmarks"][metric] for r in done]
            rows.append({"group": group, "metric": metric, "n": len(values), "expected": expected,
                         "mean_pp": statistics.mean(values) if values else None,
                         "std_pp": statistics.stdev(values) if len(values)>1 else None,
                         "variance_pp2": statistics.variance(values) if len(values)>1 else None})
    for suffix in ["json", "csv"]:
        target = out / f"kimi_k02_summary.{suffix}"
        temporary = target.with_suffix(target.suffix + ".tmp")
        if suffix == "json":
            temporary.write_text(json.dumps({"seed":42, "note":"Same-seed execution variability.", "statistics":rows},indent=2)+"\n")
        else:
            with temporary.open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader(); writer.writerows(rows)
        temporary.replace(target)


if __name__ == "__main__":
    aggregate(Path("experiments"), Path("results"))
