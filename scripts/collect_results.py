"""Aggregate experiment JSON files into per-category CSVs (no pandas required)."""
import argparse
import csv
import json
from pathlib import Path

from filelock import FileLock


VARIANCE_CATEGORIES = {"baseline_variance", "mixture_variance"}
FIELDS = ["id", "status", "depth", "width", "sft_target_fraction", "sft_actual_fraction",
          "pretraining_iterations", "sft_iterations", "pretraining_tokens", "sft_tokens",
          "pretraining_flops", "sft_flops", "rl_flops", "total_flops",
          "web_loss", "math_loss", "code_loss", "arithmetic", "gsm8k_easy",
          "python_math", "mbpp_easy", "overall", "num_gpus", "gpu", "gpu_hours",
          "git_commit", "source_sha256", "checkpoint", "job_id"]


def flatten(row, values, prefix):
    for key, value in values.items():
        escaped = str(key).replace("\\", "\\\\").replace(".", "\\.")
        name = f"{prefix}.{escaped}"
        if isinstance(value, dict):
            flatten(row, value, name)
        elif isinstance(value, list):
            row[name] = json.dumps(value, separators=(",", ":"))
        else:
            row[name] = value


def result_row(config, result):
    arch, pre, sft = (config.get(key, {}) for key in ("architecture", "pretraining", "sft"))
    compute, bench = result.get("compute", {}), result.get("benchmarks", {})
    runtime, provenance = result.get("runtime", {}), result.get("provenance", {})
    loss = result.get("validation_loss", {})
    row = {"id": config.get("experiment_id", result.get("experiment_id")),
           "status": result.get("status", "not_submitted"),
           "mode": result.get("mode", config.get("mode", "full")),
           "depth": arch.get("depth", result.get("model_config", {}).get("n_layer")),
           "width": arch.get("width", result.get("model_config", {}).get("n_embd")),
           "sft_target_fraction": sft.get("target_budget_fraction"),
           "pretraining_iterations": pre.get("iterations"), "sft_iterations": sft.get("iterations"),
           "sft_actual_fraction": compute.get("sft_flops", 0) / 3e18 if compute else None,
           "web_loss": loss.get("fineweb"), "math_loss": loss.get("finemath"),
           "code_loss": loss.get("codeparrot"), **compute, **bench,
           "num_gpus": runtime.get("num_gpus"), "gpu": runtime.get("gpu"),
           "gpu_hours": runtime.get("gpu_hours"), "git_commit": provenance.get("git_commit"),
           "source_sha256": provenance.get("source_sha256"),
           "checkpoint": result.get("checkpoint"), "job_id": runtime.get("job_id")}
    requested = result.get("requested_mixtures", {
        "pretraining": pre.get("mixture"), "sft": sft.get("mixture_proportions"),
        "sft_repetition_weights": sft.get("mixture"),
    })
    flatten(row, requested, "requested_mixtures")
    for key in ("parent", "source_checkpoint", "lineage_compute", "data_fingerprints",
                "tokenizer_fingerprints", "stages", "validation_loss_by_stage",
                "pretrain_exposure", "sft_calibration", "sft_exposure"):
        flatten(row, result.get(key) or {}, key)
    return row


def exploration_summary(results):
    stages = {}
    conflicts = set()
    unknown = set()
    possibly_unaccounted = set()
    for result in results:
        eid = result["experiment_id"]
        ledger = result.get("compute_ledger") or {}
        for stage in ledger.get("stages", []):
            uid = stage.get("uid")
            if not uid:
                unknown.add(eid)
                continue
            cost = {"stage": stage["stage"], "flops": stage["flops"]}
            if stages.setdefault(uid, cost) != cost:
                conflicts.add(uid)
        if not ledger.get("stages") and result.get("status") in {"completed", "failed", "running"}:
            unknown.add(eid)
        elif any(record.get("status") in {"failed", "running"}
                 for name, record in result.get("stages", {}).items() if name in {"pretraining", "sft"}):
            possibly_unaccounted.add(eid)
    by_stage = {}
    for uid, stage in stages.items():
        if uid not in conflicts:
            key = stage["stage"]
            by_stage[key] = by_stage.get(key, 0) + stage["flops"]
    return {"recorded_training_flops": sum(by_stage.values()), "flops_by_stage": by_stage,
            "unique_stage_count": len(stages) - len(conflicts),
            "experiments_without_complete_ledger_ids": sorted(unknown),
            "experiments_with_possibly_uncheckpointed_training": sorted(possibly_unaccounted),
            "conflicting_stage_uids": sorted(conflicts)}


def collect(root, output):
    output.mkdir(parents=True, exist_ok=True)
    # Both automatic and manual collection share the same lock.
    with FileLock(str(output / ".collect.lock")):
        return collect_locked(root, output)


def collect_locked(root, output):
    counts = {}
    results = []
    for category in sorted(p for p in root.iterdir() if p.is_dir()):
        rows = []
        directories = {p.parent for pattern in ("*/config.json", "*/results.json")
                       for p in category.glob(pattern)}
        for directory in sorted(directories):
            path = directory / "results.json"
            result = json.loads(path.read_text()) if path.exists() else {}
            config_path = directory / "config.json"
            config = (json.loads(config_path.read_text()) if config_path.exists()
                      else result.get("provenance", {}).get("config", {}))
            rows.append(result_row(config, result))
            if result:
                results.append(result)
        # Atomic replacement avoids exposing a partially-written CSV to readers.
        category_dir = output / ("variance" if category.name in VARIANCE_CATEGORIES else category.name)
        category_dir.mkdir(parents=True, exist_ok=True)
        target = category_dir / f"{category.name}.csv"
        temporary = target.with_suffix(".csv.tmp")
        columns = FIELDS + sorted({key for row in rows for key in row} - set(FIELDS))
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(target)
        counts[category.name] = len(rows)
    if VARIANCE_CATEGORIES.intersection(counts):
        from scripts.aggregate_variance import aggregate
        aggregate(root, output / "variance")
    target = output / "exploration_summary.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(exploration_summary(results), indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--output", type=Path, default=Path("results"), help="Parent directory for campaign outputs")
    args = parser.parse_args()
    print(collect(args.root, args.output))


if __name__ == "__main__":
    main()
