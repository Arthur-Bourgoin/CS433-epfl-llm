"""Aggregate completed repeats by filter, without treating missing runs as zero."""
import csv
import json
from pathlib import Path
import statistics


METRICS = ["overall", "arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]


def aggregate(root, output):
    groups = {}
    categories = ["fineweb_filters", "fineweb_filters_repeat"]
    categories += sorted(p.name for p in root.glob("fineweb_filters_R*") if p.is_dir())
    for category in categories:
        for path in sorted((root / category).glob("*/config.json")):
            config = json.loads(path.read_text())
            filtering = config["filter"]
            group = groups.setdefault(filtering["source"], {"filter": filtering, "runs": []})
            result_path = path.with_name("results.json")
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            group["runs"].append({"id": config["experiment_id"], "seed": config["seed"],
                "status": result.get("status", "not_submitted"),
                "benchmarks": result.get("benchmarks", {}) if result.get("status") == "completed" else {},
                "partition": result.get("runtime", {}).get("partition")})
    rows = []
    for source, group in sorted(groups.items()):
        completed = [r for r in group["runs"] if r["status"] == "completed"]
        row = {"source": source, "filter_type": group["filter"]["type"],
               "threshold": group["filter"]["threshold"], "completed_runs": len(completed),
               "expected_runs": len(group["runs"]),
               "run_ids": ",".join(r["id"] for r in completed), "seed": 42}
        for metric in METRICS:
            values = [r["benchmarks"][metric] for r in completed]
            row[metric + "_mean"] = statistics.mean(values) if values else None
            row[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        group["summary"] = row
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "fineweb_filters_mean.csv"
    temporary = target.with_suffix(".csv.tmp")
    if rows:
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(target)
    target = output / "fineweb_filters_mean.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"note": "Same-seed repeats; not independent-seed uncertainty estimates.",
                                    "filters": groups}, indent=2) + "\n")
    temporary.replace(target)


if __name__ == "__main__":
    aggregate(Path("experiments"), Path("results"))
