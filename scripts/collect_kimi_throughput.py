"""Aggregate resumable scoring reports for the six two-node replicas."""
import csv
import json
from pathlib import Path


def main():
    rows = []
    for path in sorted(Path("results").glob("kimi-throughput-part-*.json")):
        r = json.loads(path.read_text())
        rows.append({"partition": r["config"]["partition_index"], "status": r["status"],
                     "documents_scored": r["documents_scored"], "kept": r["kept"],
                     "new_documents": r["new_documents"], "scoring_seconds": r["wall_seconds"],
                     "documents_per_second": r["new_documents_per_second"], "data_flops": r["data_flops"]})
    rate = sum(row["documents_per_second"] for row in rows)
    total = sum(row["documents_scored"] for row in rows)
    report = {"replicas_reporting": len(rows), "requested_nodes": 12, "requested_gpus": 96,
              "documents_scored": total, "sum_replica_rates": rate,
              "projected_hours_737838_documents": 737838 / rate / 3600 if rate else None,
              "note": "Sum of per-replica measured rates; excludes startup and queue time.", "replicas": rows}
    Path("results/kimi_throughput_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if rows:
        with Path("results/kimi_throughput_summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
