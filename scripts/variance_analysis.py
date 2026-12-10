"""Percentage-point variance components, paired output diagnostics and node ANOVA."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics as st

from scripts.variance_plan import ROOT, write

METRICS = ["overall", "arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]


def variance(values):
    return st.variance(values) if len(values) > 1 else None


def summary(values):
    return {"n": len(values), "mean_pp": st.mean(values) if values else None,
            "variance_pp2": variance(values),
            "std_pp": st.stdev(values) if len(values) > 1 else None}


def interval(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return [values[int(0.025*(len(values)-1))], values[int(0.975*(len(values)-1))]]


def node_anova(groups):
    ns = [len(v) for v in groups.values()]
    k, n = len(ns), sum(ns)
    grand = st.mean(x for values in groups.values() for x in values)
    between = sum(len(values)*(st.mean(values)-grand)**2 for values in groups.values())/(k-1)
    within = sum(sum((x-st.mean(values))**2 for x in values) for values in groups.values())/(n-k)
    n0 = (n - sum(size**2 for size in ns)/n)/(k-1)
    return {"groups": k, "n": n, "sizes": ns, "MS_between": between, "MS_within": within,
            "between_node_variance_raw_pp2": (between-within)/n0,
            "within_node_variance_pp2": within, "effective_group_size": n0}


def main():
    plan = json.loads((ROOT / "plan.json").read_text())
    out = Path("results/variance_decomposition")
    out.mkdir(parents=True, exist_ok=True)
    all_runs = {}
    for kind in ["inference", "sft"]:
        rows = []
        for name in plan["entries"][kind]:
            config_path = Path(name)
            config = json.loads(config_path.read_text())
            path = config_path.with_name("results.json")
            scheduled = (ROOT / "submission.json").exists()
            fallback = ("submitted" if kind == "inference" or config["id"] == "S001"
                        or (ROOT / "sft_submission.json").exists() else "awaiting_pilot") if scheduled else "not_started"
            r = json.loads(path.read_text()) if path.exists() else {"status": fallback}
            rows.append({"id": config["id"], "parent": config["parent"], "repetition": config["repetition"],
                "status": r["status"], **r.get("scores_pp", {}), "job_id": r.get("job_id"),
                "host": r.get("provenance", {}).get("hostname"),
                "sft_seconds": r.get("durations", {}).get("sft"), "evaluation_seconds": r.get("durations", {}).get("evaluation"),
                "benchmark_only_seconds": (r.get("benchmark_only_seconds") or [None])[-1],
                "wall_seconds": r.get("wall_seconds"), "active_gpu_hours": r.get("active_gpu_hours"),
                "allocated_gpu_hours": r.get("allocated_gpu_hours"),
                "exclusive_node_capacity_gpu_hours": r.get("exclusive_node_capacity_gpu_hours"),
                "additional_training_flops": r.get("additional_training_flops"),
                "start_unix": r.get("start_unix"), "end_unix": r.get("end_unix"),
                "output_file": str(config_path.with_name("outputs.jsonl")),
                "error": r.get("error")})
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (out / f"{kind}_runs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader(); writer.writerows(rows)
        all_runs[kind] = rows
    original = [json.loads(p.read_text()) for p in sorted(Path("experiments/mixture_variance").glob("*/results.json"))]
    per_group, components, anovas, per_node = {}, {}, {}, {}
    rng = random.Random(20261214)
    for metric in METRICS:
        total_values = [100*r["benchmarks"][metric] for r in original]
        grouped = {}
        for kind, parents in [("inference", plan["inference_parents"]), ("sft", plan["sft_parents"])]:
            grouped[kind] = {parent: [r[metric] for r in all_runs[kind]
                                      if r["status"] == "completed" and r["parent"] == parent] for parent in parents}
            per_group.setdefault(metric, {})[kind] = {p: summary(v) for p,v in grouped[kind].items()}
        inf_complete = all(len(v)==20 for v in grouped["inference"].values())
        sft_complete = all(len(v)==20 for v in grouped["sft"].values())
        inf_var = st.mean(st.variance(v) for v in grouped["inference"].values()) if inf_complete else None
        combined = st.mean(st.variance(v) for v in grouped["sft"].values()) if sft_complete else None
        total_var = st.variance(total_values)
        comp = {"total": total_var, "inference": inf_var,
                "sft_plus_inference": combined,
                "sft_raw": combined-inf_var if combined is not None and inf_var is not None else None,
                "pretraining_raw": total_var-combined if combined is not None else None}
        bootstrap = {key: [] for key in comp}
        for _ in range(1000):
            t = st.variance(rng.choices(total_values, k=len(total_values)))
            estimates = {}
            for kind, complete in [("inference",inf_complete),("sft",sft_complete)]:
                if complete:
                    sets = list(grouped[kind].values())
                    chosen = rng.choices(sets, k=len(sets))
                    estimates[kind] = st.mean(st.variance(rng.choices(v,k=len(v))) for v in chosen)
            bootstrap["total"].append(t)
            if "inference" in estimates: bootstrap["inference"].append(estimates["inference"])
            if "sft" in estimates:
                bootstrap["sft_plus_inference"].append(estimates["sft"])
                bootstrap["pretraining_raw"].append(t-estimates["sft"])
            if len(estimates)==2: bootstrap["sft_raw"].append(estimates["sft"]-estimates["inference"])
        components[metric] = {key: {"variance_pp2": value, "std_pp": value**0.5 if value is not None and value>=0 else None,
                    "share_total_percent": 100*value/total_var if value is not None and total_var else None,
                    "bootstrap_95_percentile": interval(bootstrap[key])} for key,value in comp.items()}
        nodes = defaultdict(list)
        for r in original: nodes[r["runtime"]["host"]].append(100*r["benchmarks"][metric])
        per_node[metric] = {node: summary(values) for node,values in nodes.items()}
        anovas[metric] = node_anova(nodes)
    diagnostics = {}
    subset_diagnostics = {}
    for parent in plan["inference_parents"]:
        runs = [r for r in all_runs["inference"] if r["parent"]==parent and r["status"]=="completed"]
        records = [{item["id"]:item for item in map(json.loads,Path(r["output_file"]).read_text().splitlines())} for r in runs]
        if not records:
            diagnostics[parent] = {"evaluations": 0}; continue
        reference = records[0]
        item_changes = 0
        identical_output_label_changes = 0
        affected_evaluations = set()
        for item_id in reference:
            by_output = defaultdict(list)
            for index, record in enumerate(records):
                item = record[item_id]
                by_output[item["output"]].append((index, item["correct"]))
            item_changes += len(by_output)>1
            for labels in by_output.values():
                if len({correct for _,correct in labels})>1:
                    identical_output_label_changes += 1
                    affected_evaluations.update(i for i,_ in labels)
        diagnostics[parent] = {"evaluations": len(records), "reference_evaluation": runs[0]["id"],
            "evaluations_with_output_differences_from_first": sum(any(rec[k]["output"]!=reference[k]["output"] for k in reference) for rec in records),
            "evaluations_with_correctness_differences_from_first": sum(any(rec[k]["correct"]!=reference[k]["correct"] for k in reference) for rec in records),
            "evaluations_with_overall_score_differences_from_first": sum(r["overall"]!=runs[0]["overall"] for r in runs),
            "items_with_output_variation": item_changes,
            "item_output_groups_with_correctness_variation": identical_output_label_changes,
            "evaluations_in_identical_output_label_disagreements": len(affected_evaluations),
            "limitation": "Saved outputs are solver-processed; unavailable raw reasoning cannot be compared."}
        subset_diagnostics[parent] = {}
        for subset in METRICS[1:]:
            keys = [key for key,value in reference.items() if value["subset"] == subset]
            groups_with_label_changes = 0
            for item_id in keys:
                by_output = defaultdict(set)
                for record in records:
                    item = record[item_id]
                    by_output[item["output"]].add(item["correct"])
                groups_with_label_changes += sum(len(labels)>1 for labels in by_output.values())
            subset_diagnostics[parent][subset] = {
                "evaluations_with_output_differences_from_first": sum(any(rec[k]["output"]!=reference[k]["output"] for k in keys) for rec in records),
                "evaluations_with_correctness_differences_from_first": sum(any(rec[k]["correct"]!=reference[k]["correct"] for k in keys) for rec in records),
                "evaluations_with_score_differences_from_first": sum(r[subset]!=runs[0][subset] for r in runs),
                "item_output_groups_with_correctness_variation": groups_with_label_changes}
    completed = [r for runs in all_runs.values() for r in runs if r["status"]=="completed"]
    events = sorted([(r["start_unix"],1) for r in completed]+[(r["end_unix"],-1) for r in completed])
    concurrency=peak=0
    for _,delta in events: concurrency+=delta; peak=max(peak,concurrency)
    runtime = {"completed_runs":len(completed), "observed_peak_concurrent_completed_jobs":peak,
        "elapsed_campaign_span_seconds": max((r["end_unix"] for r in completed),default=0)-min((r["start_unix"] for r in completed),default=0),
        "additional_training_flops":sum(r.get("additional_training_flops") or 0 for r in completed),
        "active_gpu_hours":sum(r.get("active_gpu_hours") or 0 for r in completed),
        "allocated_gpu_hours":sum(r.get("allocated_gpu_hours") or 0 for r in completed),
        "exclusive_node_capacity_gpu_hours":sum(r.get("exclusive_node_capacity_gpu_hours") or 0 for r in completed)}
    report={"per_checkpoint":per_group,"variance_components":components,"output_diagnostics":diagnostics,
            "per_subset_output_diagnostics":subset_diagnostics,
            "per_physical_node":per_node,"node_random_effects_anova":anovas,"runtime":runtime,
            "status_counts":{kind:dict(Counter(r["status"] for r in rows)) for kind,rows in all_runs.items()}}
    write(out/"statistics.json",report)
    with (out/"per_checkpoint_summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["metric","kind","parent","n","mean_pp","variance_pp2","std_pp"],lineterminator="\n")
        writer.writeheader(); writer.writerows({"metric":m,"kind":k,"parent":p,**s}
             for m,kinds in per_group.items() for k,parents in kinds.items() for p,s in parents.items())
    with (out/"physical_node_summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["metric","node","n","mean_pp","variance_pp2","std_pp"],lineterminator="\n")
        writer.writeheader(); writer.writerows({"metric":m,"node":node,**s} for m,nodes in per_node.items() for node,s in nodes.items())
    with (out/"variance_components.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["metric","component","variance_pp2","std_pp","share_total_percent","bootstrap_95_percentile"],lineterminator="\n")
        writer.writeheader(); writer.writerows({"metric":m,"component":c,**v} for m,values in components.items() for c,v in values.items())
    lines=["# Variance decomposition results", "", "## Protocol and status", "",
        "All scores are percentage points; variances are squared percentage points. Seeds remain 42.",
        f"Inference parents (selection seed 20261210): {plan['inference_parents']}.",
        f"SFT parents (selection seed 20261211): {plan['sft_parents']}.",
        "", "```json", json.dumps(report["status_counts"],indent=2), "```", "",
        "Exclusive-node jobs prevent concurrent benchmark sandboxes sharing CPUs. Inference uses one visible A100; SFT uses eight.",
        "Checkpoint groups are interleaved with a seeded per-round shuffle, not pinned by parent to a node.",
        "See per-run provenance for actual nodes, UUIDs, rank mapping, topology, libraries and start-time concurrency.",
        "", "## Total variance from original V01–V15", "",
        f"Overall sample variance: {components['overall']['total']['variance_pp2']:.8f} pp²; SD: {components['overall']['total']['std_pp']:.8f} pp.",
        "", "## Components", "", "| Metric | Total | Inference | SFT + inference | SFT (raw) | Pretraining (raw) |",
        "|---|---:|---:|---:|---:|---:|"]
    for metric,values in components.items():
        rendered=[f"{values[c]['variance_pp2']:.6f}" if values[c]["variance_pp2"] is not None else "pending" for c in ["total","inference","sft_plus_inference","sft_raw","pretraining_raw"]]
        lines.append("| "+metric+" | "+" | ".join(rendered)+" |")
    lines += ["", "Components are estimated only once all 20 repetitions of every relevant group are complete.",
        "Negative differences are retained as raw estimates; their real-valued SD is undefined, not silently zeroed.",
        "Bootstrap percentile intervals (1,000 draws, seed 20261214) resample parent groups and repetitions; they are exploratory with only three SFT parents.",
        "Additivity/transport of conditional variance across the selected checkpoint groups is an assumption, not guaranteed by the experiment.",
        "", "## Original physical-node analysis", "",
        "One-way random-effects ANOVA: between-node component = (MS_between − MS_within)/n0; within-node = MS_within.",
        "Only five nodes and three executions per node: hardware, launch time and execution effects can be confounded.",
        "```json", json.dumps(anovas["overall"],indent=2), "```", "", "## Runtime and compute", "",
        "```json",json.dumps(runtime,indent=2),"```", "",
        "The expected new SFT compute is 60 × 6.004674131499418e16 = 3.6028044788996506e18 FLOPs. Parent pretraining is reused, not newly charged as exploration.",
        "No original checkpoint is modified. All new SFT weights and optimizer shards are retained.",
        "", "## Interpretation and recommendations", ""]
    if all(len([r for r in all_runs[k] if r["status"]=="completed"])==n for k,n in [("inference",100),("sft",60)]):
        iv=components["overall"]["inference"]["variance_pp2"]
        lines.append("Zero observed inference score variance; this is not a proof of mathematical determinism." if iv==0 else f"Observed conditional inference variance: {iv:.6f} pp²; inspect output/label disagreements before neglecting it.")
        lines.append("Compare raw SFT and pretraining components with their bootstrap uncertainty in statistics.json before deciding which stage dominates.")
        lines.append("Reuse matched pretrained checkpoints for paired SFT-mixture comparisons, then confirm on several pretrained parents and several independently measured repetitions.")
        lines.append("For a target gap Δ pp, a rough independent-arm normal approximation is n ≈ 2(1.96+0.84)²s²/Δ² per arm (80% power); use conditional s² for fixed-parent comparisons and total s² for full recipes. Pilot paired comparisons to estimate the relevant variance; three parents cannot justify a universal repeat count.")
    else:
        lines.append("Experiments are pending/in progress: no conclusion yet on negligible inference noise, dominant stage, or benefit of reusing parents. Do not interpret incomplete variance subtraction.")
    lines += ["", "## Scoring diagnostics and limitations", "",
        "outputs.jsonl contains per-item output and correctness. Analysis separates changed outputs from identical-output label disagreements.",
        "The protected evaluator often reduces math responses to the extracted number, so raw generation variation is not fully observable.",
        "Timeout/scoring errors are searched only in existing evaluation logs. A false correctness label alone cannot establish a timeout; the official evaluator may not log the sandbox failure reason.",
        "The historical archive audit checks relevant files byte-for-byte and hashes selected model/optimizer files. Historical exact pip freeze was not recorded; the same environment path is reused and its current packages recorded."]
    if (ROOT / "submission.json").exists():
        lines += ["", "## Submitted cluster jobs", "", "```json", (ROOT/"submission.json").read_text(), "```"]
    Path("VARIANCE_DECOMPOSITION_RESULTS.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(report["status_counts"]))


if __name__ == "__main__":
    main()
