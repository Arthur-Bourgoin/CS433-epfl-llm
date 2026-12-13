"""Validate completed Stack-Edu snapshots and export document-weighted distributions."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil
import sqlite3
import statistics
import tempfile

from scripts.download_stack_classifier import REPO, REVISION, sha256
from scripts.score_stack_edu import integer_score


def summarize(database_dir, reports_dir, output):
    scores = []
    histogram = Counter()
    provenance = []
    seen = set()
    common_identity = None
    tokens = padded = flops = 0
    expected_records = None
    for partition in range(8):
        report_path = reports_dir / f"stack-edu-codeparrot10-p8-part-{partition}.json"
        report = json.loads(report_path.read_text())
        assert report["status"] == "finished", report_path
        source = database_dir / f"part-{partition}.sqlite"
        # Work on a local copy to avoid SQLite locking on shared NFS storage.
        with tempfile.TemporaryDirectory(prefix="stack-summary-") as tmp:
            local = Path(tmp) / "scores.sqlite"
            shutil.copyfile(source, local)
            digest = sha256(local)
            db = sqlite3.connect(f"{local.as_uri()}?mode=ro", uri=True)
            try:
                assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
                identity = json.loads(db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
                assert identity == report["identity"]
                assert identity["repo"] == REPO and identity["revision"] == REVISION
                assert identity["partition"] == partition and identity["partitions"] == 8
                shared = {k: v for k, v in identity.items() if k != "partition"}
                if common_identity is None:
                    common_identity = shared
                    expected_records = report["records_visited_this_run"]
                assert shared == common_identity
                assert report["records_visited_this_run"] == expected_records
                rows = db.execute("SELECT hash,score,int_score,tokens,padded_tokens,shard,row_index FROM scores").fetchall()
            finally:
                db.close()
        assert len(rows) == report["documents_scored"]
        assert dict(Counter(str(r[2]) for r in rows)) == report["histogram"]
        assert sum(r[3] for r in rows) == report["tokens_scored"]
        assert sum(r[4] for r in rows) == report["padded_token_positions"]
        for threshold, counts in report["threshold_counts"].items():
            assert sum(r[1] >= int(threshold) for r in rows) == counts["raw_score_kept"]
            assert sum(r[2] >= int(threshold) for r in rows) == counts["int_score_kept"]
        for key, score, rounded, _, _, shard, row_index in rows:
            assert key not in seen and int(key[:16], 16) % 8 == partition
            assert math.isfinite(score) and rounded == integer_score(score)
            assert shard in {r["name"] for r in identity["raw_shards"]} and row_index >= 0
            seen.add(key)
            scores.append(score)
            histogram[rounded] += 1
        tokens += report["tokens_scored"]
        padded += report["padded_token_positions"]
        flops += report["data_flops"]
        provenance.append({"partition": partition, "database": str(source), "sha256": digest,
                           "report": report_path.name, "report_sha256": sha256(report_path),
                           "documents": len(rows), "job_id": report["job_id"], "integrity_check": "ok"})
    n = len(scores)
    assert n == expected_records, "Expected complete one-score-per-raw-record coverage for this campaign"
    assert flops == 2 * 124187137 * tokens
    scores.sort()

    def quantile(p):
        position = (n - 1) * p
        lower = math.floor(position)
        upper = math.ceil(position)
        return scores[lower] + (scores[upper] - scores[lower]) * (position - lower)

    rounded_rows = [{"score": i, "count": histogram[i], "percent": 100 * histogram[i] / n} for i in range(6)]
    raw_bins = Counter(-1 if s < 0 else 20 if s >= 5 else math.floor(s * 4) for s in scores)
    raw_rows = [{"interval": "(-inf,0)" if i == -1 else "[5,+inf)" if i == 20 else f"[{i/4:g},{(i+1)/4:g})",
                 "count": raw_bins[i], "percent": 100 * raw_bins[i] / n} for i in range(-1, 21)]
    thresholds = [{"threshold": t, "rounded_count": sum(histogram[i] for i in range(t, 6)),
                   "raw_count": sum(s >= t for s in scores)} for t in range(1, 6)]
    for row in thresholds:
        row.update(rounded_percent=100 * row["rounded_count"] / n, raw_percent=100 * row["raw_count"] / n)
    result = {"status": "finished", "source": "codeparrot_joint10", "raw_records": expected_records,
              "unique_documents_scored": n, "weighting": "one vote per unique content SHA256; equals raw-record weighting for this corpus",
              "identity": common_identity, "rounding": "int(round(max(0,min(score,5)))) (Python nearest-even)",
              "rounded_histogram": rounded_rows, "raw_histogram": raw_rows,
              "raw_statistics": {"min": scores[0], "max": scores[-1], "mean": statistics.mean(scores),
                                 "population_stddev": statistics.pstdev(scores),
                                 "quantiles_linear": {str(p): quantile(p) for p in [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]}},
              "thresholds": thresholds, "tokens_scored": tokens, "padded_token_positions": padded,
              "data_flops": flops, "flops_convention": "2*N*tokens; includes special tokens, excludes padding and attention overhead",
              "partitions": provenance}
    output.mkdir(parents=True, exist_ok=True)
    (output / "distribution.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for filename, rows in [("rounded_histogram.csv", rounded_rows), ("raw_histogram.csv", raw_rows), ("thresholds.csv", thresholds)]:
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# CodeParrot — Stack-Edu score distribution", "",
             f"Completed job `218897`: **{n:,} documents**, all 10 raw shards of `codeparrot_joint10`.",
             f"Model: `{REPO}`, revision `{REVISION}`.", "",
             "All eight SQLite integrity checks passed. Counts, histograms, token totals and thresholds match the final worker reports; partitions have disjoint content hashes.",
             "One vote per unique content hash; here the scored count equals the raw record count. This is the raw corpus, before catalog preparation/train-validation splitting.", "",
             "## Rounded scores", "", "Official convention: `int(round(max(0,min(score,5))))` (Python nearest-even).", "",
             "| Score | Documents | Share |", "|---:|---:|---:|"]
    lines += [f"| {r['score']} | {r['count']:,} | {r['percent']:.4f}% |" for r in rounded_rows]
    lines += ["", "## Raw regression scores", "",
              f"Mean **{statistics.mean(scores):.4f}**, median **{quantile(.5):.4f}**, population standard deviation **{statistics.pstdev(scores):.4f}**.",
              f"Range **[{scores[0]:.6f}, {scores[-1]:.6f}]**. Raw scores are not clipped or probabilities.", "",
              "| Interval | Documents | Share |", "|---|---:|---:|"]
    lines += [f"| {r['interval']} | {r['count']:,} | {r['percent']:.4f}% |" for r in raw_rows]
    lines += ["", "## Retention by threshold", "",
              "Rounded and raw thresholds have different meanings; `int_score >= 3` is not `score >= 3`.", "",
              "| Threshold | Rounded ≥ threshold | Share | Raw ≥ threshold | Share |", "|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['threshold']} | {r['rounded_count']:,} | {r['rounded_percent']:.4f}% | {r['raw_count']:,} | {r['raw_percent']:.4f}% |" for r in thresholds]
    lines += ["", "## Reproduction and provenance", "", "```bash",
              "python -m scripts.summarize_stack_edu \\",
              "  --database-dir /vast/alili/cs433-edu/codeparrot10-p8 \\",
              "  --reports-dir results/stack_edu/partitions --output results/stack_edu", "```", "",
              "`distribution.json` includes exact statistics, linearly interpolated quantiles, database/report SHA256 hashes, model/data identity and scoring FLOPs. CSV exports contain both histograms and threshold counts. Final worker reports are in `partitions/`.", ""]
    (output / "README.md").write_text("\n".join(lines))
    print(json.dumps({"documents": n, "rounded_histogram": rounded_rows, "raw_statistics": result["raw_statistics"], "thresholds": thresholds}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-dir", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.database_dir, args.reports_dir, args.output)
