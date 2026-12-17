"""Reconcile immutable worker evidence, report rankings and safely retire weaker payloads."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shlex

from runs.final_phase_campaign import DIRS, load_design, model_path, require, verify_hashes
from runs.final_phase_plan import BUDGET, FINALS, identity, read
from scripts.run_experiment import checkpoint_tag_lock, write_json

TERMINAL = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
            "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT"}
RETRYABLE = {"BOOT_FAIL", "NODE_FAIL", "PREEMPTED", "REVOKED", "TIMEOUT"}


def now():
    return datetime.now(timezone.utc)


def atomic_text(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(value)
    pending.replace(path)


def slot(attempt, root):
    return root / "runs" / attempt["output"]


def load_training(root, attempt):
    path = slot(attempt, root) / "training.json"
    rec = read(path)
    design = load_design(root / attempt["manifest"])
    require(rec["design_id"] == design["design_id"] and rec["trial"] == design["trials"][0],
            f"Training receipt identity mismatch in {path}")
    require(rec["status"] == "completed" and rec["checkpoints"], f"Incomplete training receipt in {path}")
    return rec


def snapshot(root, state, base):
    errors, evaluations, trained, partial = {}, [], {}, {}
    attempt_status = Counter()
    gpu_hours = Counter()
    for key, attempt in state["attempts"].items():
        status = attempt["state"]
        attempt_status[status] += 1
        slurm = attempt.get("slurm", {})
        elapsed = slurm.get("elapsed_seconds")
        if elapsed is None and slurm.get("run_time"):
            # Slurm controller fallback reports [[days-]HH:]MM:SS.
            short = str(slurm["run_time"]).split("-")
            if all(part.isdigit() for part in short[-1].split(":")):
                elapsed = 86400 * int(short[0]) if len(short) > 1 else 0
                elapsed += sum(int(x) * 60**i for i, x in enumerate(reversed(short[-1].split(":"))))
        if str(elapsed).isdigit():
            gpu_hours[attempt["operation"]] += int(elapsed) * attempt["ranks"] / 3600
        if status != "COMPLETED":
            if status in TERMINAL and attempt["operation"] == "train":
                trial = state["trials"][attempt["trial"]]
                directory = base / DIRS[trial["stage"]] / attempt["output"]
                if not directory.is_symlink() and (slot(attempt, root) / "train.log").is_file():
                    for path in sorted(directory.glob("meta_*.json"), reverse=True):
                        try:
                            stages = read(path)["compute_ledger"]["stages"]
                            if stages[-1]["model_tag"] == attempt["output"]:
                                partial[attempt["output"]] = stages[-1]["flops"]
                                break
                        except (OSError, ValueError, IndexError, KeyError):
                            continue
            continue
        try:
            require(slurm.get("exit_code") == "0:0", f"Missing or nonzero Slurm exit record for {key}")
            train = state["attempts"][attempt["train_key"]] if attempt["operation"] == "evaluate" else attempt
            rec = load_training(root, train)
            if attempt["operation"] == "train":
                trained[key] = rec
                continue
            step = attempt["step"]
            path = slot(attempt, root) / (f"eval-{step:06}" + (f"-attempt-{attempt['ordinal']}"
                                                                if attempt["ordinal"] > 1 else ""))
            row = read(path / "result.json")
            ckpt = next((x for x in rec["checkpoints"] if x["step"] == step), None)
            require(row["status"] == "completed" and row["design_id"] == rec["design_id"]
                    and row["recipe_id"] == rec["trial"]["recipe_id"] and row["checkpoint"] == ckpt
                    and {"evaluation.json", "outputs.jsonl"} <= row["artifacts"].keys(),
                    "Invalid evaluation receipt")
            verify_hashes(path, row["artifacts"])
            report = read(path / "evaluation.json")
            require(report["model"] == ckpt["spec"] and report["summary"] == row["summary"]
                    and report["budget"]["total_flops"] == ckpt["train_flops"], "Evaluation evidence conflict")
            trial = state["trials"][attempt["trial"]]
            model = model_path(base, trial["stage"], attempt["output"], step)
            scores = {k: 100 * v["accuracy"] for k, v in row["summary"]["subsets"].items()}
            evaluations.append({"trial": attempt["trial"], "train_key": attempt["train_key"], "output": attempt["output"],
                                "step": step, "status": "completed", "stage": trial["stage"], "lane": trial["lane"],
                                "spec": ckpt["spec"], "checkpoint_path": str(model), "score": row["summary"],
                                "overall_pp": 100 * row["summary"]["final_score"], "subsets_pp": scores,
                                "lineage_flops": ckpt["train_flops"], "budget_eligible": ckpt["train_flops"] <= BUDGET,
                                "payload_present": not model.is_symlink() and model.is_file(), "metadata": str(path),
                                "actual_train_wall_seconds": rec["wall_seconds"], "actual_eval_wall_seconds": row["wall_seconds"],
                                "training_command": rec["command"], "compute_ledger": ckpt["meta"]["compute_ledger"],
                                "model_sha256": ckpt["model_sha256"], "metadata_sha256": ckpt["metadata_sha256"],
                                "parameters": trial, "evaluation_job": attempt["job"]})
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors[key] = str(error)

    ranked = sorted(evaluations, key=lambda x: (-x["overall_pp"], x["trial"], x["step"], x["output"]))
    unique = {}
    for rec in ranked:
        unique.setdefault(rec["spec"], rec)
    completed = {rec["checkpoints"][-1]["meta"]["compute_ledger"]["stages"][-1]["uid"]:
                 rec["checkpoints"][-1]["meta"]["compute_ledger"]["stages"][-1]["flops"] for rec in trained.values()}
    progress = Counter()
    for trial in state["trials"]:
        rows = [a for a in state["attempts"].values() if a["trial"] == trial and a["operation"] == "train"]
        if not rows:
            progress["unstarted"] += 1
        elif any(a["key"] in trained for a in rows):
            progress["trained"] += 1
        elif rows[-1]["state"] not in TERMINAL:
            progress[rows[-1]["state"].lower()] += 1
        else:
            progress["failed_or_invalid"] += 1
    return {"updated_at": now().isoformat(), "campaign": state["identity"], "deadline": state["settings"]["deadline"],
            "trial_progress": dict(progress), "job_states": dict(attempt_status), "errors": errors,
            "resources": state.get("resources", {}),
            "trained": trained, "evaluations": list(unique.values()), "gpu_hours_accounted": dict(gpu_hours),
            "completed_training_flops": sum(completed.values()), "failed_partial_flops_lower_bound": sum(partial.values()),
            "elapsed_wall_seconds": (now() - datetime.fromisoformat(state["created_at"])).total_seconds()}


def analyze(evaluations):
    """Report within-trajectory curves and matched initial-LR contrasts."""
    curves, cells = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for row in evaluations:
        t = row["parameters"]
        curves[row["spec"].rsplit(":", 1)[0]].append({"step": row["step"], "overall_pp": row["overall_pp"],
                                                    "subsets_pp": row["subsets_pp"],
                                                    "lineage_flops": row["lineage_flops"]})
        if t["stage"] != "sft" or row["step"] != t["sft"]["iterations"]:
            continue
        config = {k: v for k, v in t["sft"].items() if k not in ("optimization", "save_steps")}
        optimization = t["sft"]["optimization"]
        rate = optimization["init_lr_frac"]
        others = {k: v for k, v in optimization.items() if k != "init_lr_frac"}
        key = identity({"parent": t["parent"], "q": t["q"], "sft": config, "optimization": others})
        cells[key][rate].append(row)
    contrasts = []
    for key, rates in cells.items():
        control = rates.get(.8, [])
        if not control:
            continue
        for rate, rows in rates.items():
            if rate == .8:
                continue
            delta = sum(r["overall_pp"] for r in rows) / len(rows) - sum(r["overall_pp"] for r in control) / len(control)
            contrasts.append({"matched_cell": key, "trial": rows[0]["trial"], "rate": rate, "delta_pp": delta,
                              "n_candidate": len(rows), "n_control": len(control),
                              "control": [r["trial"] for r in control],
                              "subsets_delta_pp": {subset: (
                                  sum(r["subsets_pp"][subset] for r in rows) / len(rows)
                                  - sum(r["subsets_pp"][subset] for r in control) / len(control))
                                  for subset in rows[0]["subsets_pp"]}})
    curves = {k: sorted(rows, key=lambda x: x["step"]) for k, rows in curves.items() if len(rows) > 1}
    return {"learning_curves": curves, "matched_lr_contrasts": sorted(contrasts, key=lambda x: -x["delta_pp"])}


def report(root, state, result):
    atomic_text(root / "status.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    eligible = [r for r in result["evaluations"] if r["budget_eligible"]]
    exploratory = [r for r in result["evaluations"] if not r["budget_eligible"]]
    fallback = []
    for tag in ("final-fm25-0-90-10-s16", "final-finemath-25-0-60-40-s13"):
        archive = FINALS / "protected" / tag
        meta = read(archive / "meta_000148.json")
        fallback.append({"spec": f"sft:{tag}:148", "train_flops": meta["compute_ledger"]["train_flops"],
                         "overall_pp": 48.77675300889587 if "90-10" in tag else 48.76949241234955,
                         "model_sha256": read(archive / "SHA256SUMS.json")["model_000148.pt"],
                         "path": str(Path(state["settings"]["base"]) / "chatsft_checkpoints" / tag / "model_000148.pt"),
                         "protected_at": state.get("preflight", {}).get("verified_at")})
    analysis = analyze(result["evaluations"])
    atomic_text(root / "analysis.json", json.dumps(analysis, indent=2) + "\n")
    atomic_text(root / "leaderboards.json", json.dumps({"eligible": eligible, "exploratory": exploratory,
                                                        "original_fallbacks": fallback}, indent=2) + "\n")
    fields = ("trial", "spec", "stage", "lane", "budget_eligible", "payload_present", "overall_pp",
              "math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy", "lineage_flops",
              "actual_train_wall_seconds", "actual_eval_wall_seconds", "checkpoint_path", "metadata")
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for r in result["evaluations"]:
        writer.writerow({**r, **r["subsets_pp"]})
    atomic_text(root / "scores.csv", table.getvalue())
    events = state.get("events", [])
    atomic_text(root / "decisions.jsonl", "".join(json.dumps(e) + "\n" for e in events))
    lines = ["# Final autonomous campaign", "", f"Updated {result['updated_at']}",
             f"Deadline {result['deadline']}", "", f"Trials {result['trial_progress']}",
             f"Slurm allocations {result['job_states']}", f"Accounted GPU-hours {result['gpu_hours_accounted']}",
             f"Completed new training FLOPs {result['completed_training_flops']:.4g}",
             f"Failed jobs last saved training FLOPs lower bound {result['failed_partial_flops_lower_bound']:.4g}",
             f"Elapsed campaign hours {result['elapsed_wall_seconds'] / 3600:.2f}",
             f"Latest resource snapshot {result['resources']}", ""]
    current = next((r for r in eligible if r["payload_present"] and r["overall_pp"] > fallback[0]["overall_pp"]), None)
    if current:
        lines += [f"**Highest-scoring retained eligible checkpoint** `{current['spec']}` at "
                  f"{current['overall_pp']:.4f} pp. Complete the submission provenance checks before selection.",
                  "", f"Weights `{current['checkpoint_path']}`", "",
                  f"Recorded training command `{shlex.join(current['training_command'])}`", ""]
    else:
        lines += ["**Recommended fallback** `sft:final-fm25-0-90-10-s16:148` at 48.7768 pp.",
                  "", f"Protected weights `{fallback[0]['path']}`", ""]
    for title, rows in (("Within the strict training budget", eligible), ("Over-budget exploratory", exploratory)):
        lines += [f"## {title}", "", "| Checkpoint | Overall pp | Arith. | GSM8K | Python | MBPP | Δ vs fallback | FLOPs | Payload |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in rows[:12]:
            sub = r["subsets_pp"]
            lines += [f"| {r['spec']} | {r['overall_pp']:.2f} | {sub['math/arithmetic']:.2f} | "
                      f"{sub['math/gsm8k_easy']:.2f} | {sub['code/python_math']:.2f} | {sub['code/mbpp_easy']:.2f} | "
                      f"{r['overall_pp'] - fallback[0]['overall_pp']:+.2f} | {r['lineage_flops']:.5g} | "
                      f"{'retained' if r['payload_present'] else 'archived evidence'} |"]
        lines += [""]
    lines += ["## Matched LR comparisons against 0.8", ""]
    strong = analysis["matched_lr_contrasts"]
    for row in strong[:3] + strong[max(3, len(strong) - 3):]:
        lines += [f"- {row['trial']} · {row['delta_pp']:+.2f} pp across "
                  f"{row['n_candidate']} candidate and {row['n_control']} control scores."]
    lines += ["", f"Saved {len(analysis['learning_curves'])} multi-step trajectories in analysis.json.", "",
              "## Recent decisions and operational issues", ""]
    for e in events[-20:]:
        lines += [f"- {e['at']} · {e['kind']} · {e['reason']}"]
    for key, value in list(result["errors"].items())[-15:]:
        lines += [f"- Inconsistent or missing evidence for `{key}` · {value}"]
    lines += ["", "## Science notes", "",
              "Use `science.md` for matched comparisons, learning curves, negative results and outstanding hypotheses."
              " Scores above are validation selections. Repeated evaluation and model selection can inflate reported maxima.",
              "", "See scores.csv and status.json for exact settings, intermediate checkpoints and ancestry."]
    atomic_text(root / "report.md", "\n".join(lines) + "\n")


def prune(root, state, result, base, save):
    """Prune tensors only from completed, fully scored, owned and unreferenced tags."""
    settings = state["settings"]
    if not settings["cleanup"]:
        return []
    kept = set()
    for eligible, limit in ((True, settings["keep_eligible"]), (False, settings["keep_exploratory"])):
        kept.update([r["output"] for r in result["evaluations"]
                     if r["budget_eligible"] == eligible and r["payload_present"]][:limit])
    pinned = {ref["tag"] for ref in state["references"].values()}
    pinned.update(state["pins"])
    scores = {(r["train_key"], r["step"]) for r in result["evaluations"]}
    active = {a["output"] for a in state["attempts"].values() if a["state"] not in TERMINAL}
    checked = []
    for key, rec in result["trained"].items():
        trial, checkpoints = rec["trial"], rec["checkpoints"]
        tag = trial["id"]
        if not tag.startswith("fp-o-") or trial["stage"] not in {"sft", "rl"} or tag in pinned | kept | active:
            continue
        if trial["stage"] == "rl":
            # RL final scores are sufficient; the official trainer saves extra policies
            # every N updates for preemption, with few of them ever evaluated.
            final = checkpoints[-1]
            required_steps = {final["step"]}
            eligible_steps = [c["step"] for c in checkpoints[:-1] if c["train_flops"] <= BUDGET]
            if eligible_steps and final["train_flops"] > BUDGET:
                required_steps.add(max(eligible_steps))
        else:
            required_steps = {checkpoints[-1]["step"], *trial.get("preferred_intermediate_evals", [])}
        if not all((key, step) in scores for step in required_steps):
            continue
        if any(a["output"] == tag and a["state"] in TERMINAL - {"COMPLETED"} for a in state["attempts"].values()):
            continue
        if any(a["output"] == tag and a["key"] in result["errors"] for a in state["attempts"].values()):
            continue
        start = datetime.fromisoformat(rec["runtime"]["started_at"])
        if (now() - start).total_seconds() - rec["wall_seconds"] < settings["retention_grace_seconds"]:
            continue
        target = base / DIRS[trial["stage"]] / tag
        if target.is_symlink() or not target.is_dir() or target.resolve() != target.absolute():
            continue
        with checkpoint_tag_lock(base, tag):
            owner = read(target / "final_phase_owner.json")
            require(owner["recipe_id"] == trial["recipe_id"] and owner["design_id"] == rec["design_id"]
                    and Path(owner["execution"]) == root / "runs" / tag, "Cannot verify payload ownership")
            allowed = {f"model_{c['step']:06}.pt" for c in checkpoints}
            if trial["stage"] == "sft":
                allowed |= {f"optim_{c['step']:06}_rank{rank}.pt" for c in checkpoints for rank in range(trial["ranks"])}
            files = sorted(target.glob("*.pt"))
            require(all(f.name in allowed and not f.is_symlink() and f.is_file() for f in files),
                    f"Unexpected tensor file under {target}")
            if not files:
                if state["pruned"].get(tag, {}).get("status") == "pruning":
                    state["pruned"][tag]["status"] = "deleted"
                    save()
                continue
            state["pruned"][tag] = {"intent": now().isoformat(), "files": sorted(allowed), "status": "pruning"}
            save()
            for f in files:
                f.unlink()
            state["pruned"][tag]["status"] = "deleted"
            save()
            checked.append(tag)
    return checked
