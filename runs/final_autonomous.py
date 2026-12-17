"""Restart-safe Slurm operator for the autonomous final experimental campaign."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

from filelock import FileLock

from mixture_optimization.campaign_slurm import Slurm, command
from runs import final_phase_campaign as phase
from runs.final_autonomous_design import INITIAL, attempt_design, normalize
from runs.final_autonomous_results import (
    RETRYABLE, TERMINAL, atomic_text, now, prune, report, snapshot,
)
from runs.final_phase_expanded import adaptive_review
from runs.final_phase_plan import BUDGET, ROOT, identity, read
from runs.final_phase_slurm import trial_priority
from scripts.run_experiment import write_json

ARMS = "CABDF"
PATTERN = re.compile(r"[0-9]+")


def parse_deadline(value):
    deadline = datetime.fromisoformat(value)
    phase.require(deadline.utcoffset() is not None, "Deadline must include an explicit UTC offset")
    return deadline


def log(state, kind, reason, **details):
    state["events"].append({"at": now().isoformat(), "kind": kind, "reason": reason, **details})


def save(root, state):
    write_json(root / "state.json", state)


def settings_check(args):
    deadline = parse_deadline(args.deadline)
    phase.require(args.limit >= 1 and args.min_free_gib > 0 and args.reserve_minutes >= 0
                  and args.keep_eligible >= 1 and args.keep_exploratory >= 1
                  and args.eval_slots >= 1 and args.rl_slots >= 1 and args.queue_minutes >= 0,
                  "Invalid operating limits")
    return deadline


def initialize(root, design, args):
    deadline = settings_check(args)
    phase.require(deadline > now(), "The submitted deadline has already passed")
    phase.require(args.base.resolve() != args.backup.resolve()
                  and not args.backup.resolve().is_relative_to(args.base.resolve()), "Use a separate backup root")
    phase.verify_hashes(ROOT, design["source_sha256"], allow_empty=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifests").mkdir(exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    (root / "slurm").mkdir(exist_ok=True)
    with FileLock(str(root / "control.lock"), timeout=0):
        phase.require(not (root / "state.json").exists(), "Campaign already initialized")
        if (root / "initial.json").exists():
            phase.require(phase.load_design(root / "initial.json") == design, "Different initial manifest in this root")
        else:
            write_json(root / "initial.json", design)
        settings = {"deadline": deadline.isoformat(), "base": str(args.base.resolve()), "backup": str(args.backup.resolve()),
                    "limit": args.limit, "reserve_minutes": args.reserve_minutes, "queue_minutes": args.queue_minutes,
                    "eval_slots": args.eval_slots, "rl_slots": args.rl_slots, "free_gib": args.min_free_gib,
                    "partition": args.partition, "gpu_type": args.gpu_type, "account": args.account, "qos": args.qos,
                    "cleanup": args.cleanup, "keep_eligible": args.keep_eligible, "keep_exploratory": args.keep_exploratory,
                    "retention_grace_seconds": 1800}
        state = {"identity": design["design_id"], "created_at": now().isoformat(), "settings": settings,
                 "trials": {t["id"]: t for t in design["trials"]}, "references": deepcopy(design["references"]),
                 "attempts": {}, "events": [], "pins": [], "pruned": {}, "preflight": {}, "registrations": {},
                 "pt_fingerprints": deepcopy(design["pt_fingerprints"])}
        log(state, "init", "Froze the initial manifest and campaign settings", count=len(state["trials"]))
        save(root, state)
        atomic_text(root / "science.md", "# Scientific notes\n\nRecord overall and subset results, controls, hypotheses and decisions.\n")


def active_design(initial, state):
    return {**initial, "references": state["references"], "trials": list(state["trials"].values()),
            "pt_fingerprints": state.get("pt_fingerprints", initial["pt_fingerprints"])}


def cluster_preflight(root, initial, state, *, protect=False):
    settings = state["settings"]
    base, backup = Path(settings["base"]), Path(settings["backup"])
    for tool in ("sinfo", "squeue", "sbatch"):
        phase.require(shutil.which(tool), f"{tool} is unavailable. Use the actual Slurm checkout.")
    phase.require(shutil.which("sacct") or shutil.which("scontrol"), "Slurm accounting is unavailable")
    phase.require(base.is_dir(), f"Shared data and checkpoint root unavailable: {base}")
    phase.verify_hashes(ROOT, initial["source_sha256"], allow_empty=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    os.environ["SLURM_JOB_PARTITION"] = settings["partition"]
    Slurm({"partition": settings["partition"], "gpu_type": settings["gpu_type"], "cpus": 64, "gpus": 8}).info()
    if protect:
        phase.rollback(initial, base, backup, copy_files=True)
    phase.rollback(initial, base, backup)
    design = active_design(initial, state)
    common = phase.preflight(design, base, backup, [t for t in design["trials"] if t["stage"] == "sft"],
                             full_inventory=True)
    rl = {}
    for trial in design["trials"]:
        if trial["stage"] == "rl":
            budget = trial["rl"]
            mode = "balanced" if budget["math_tokens"] and budget["code_tokens"] else (
                "math" if budget["math_tokens"] else "code")
            if mode not in rl:
                rl[mode] = phase.checked(lambda t=trial: phase.data_checks(design, base, [t]))
    claim = base / ".final-autonomous"
    claim.mkdir(exist_ok=True)
    mark = claim / f"{state['identity']}.json"
    expected = {"campaign": str(root), "initial": state["identity"]}
    with FileLock(str(mark) + ".lock", timeout=10):
        if mark.exists():
            phase.require(read(mark) == expected, "Another shared state root already owns this campaign")
        else:
            write_json(mark, expected)
    common["rl_modes"] = rl
    common["shared_free_gib"] = shutil.disk_usage(base).free / 2**30
    common["verified_at"] = now().isoformat()
    write_json(root / "preflight.json", common)
    state["preflight"] = {"verified_at": common["verified_at"],
                          "references": {k: v["verified"] for k, v in common["references"].items()},
                          "sft": common["data"]["verified"] and len(common.get("sft_token_mass_caches", {})) == 6
                          and all(r["verified"] for r in common["sft_token_mass_caches"].values()),
                          "rl": {k: v["verified"] for k, v in rl.items()}}
    log(state, "preflight", "Verified finalist rollback and recorded live inputs, scheduler and storage")
    save(root, state)
    return common


def register(root, initial, state, request, *, kind="registration"):
    reason = request.get("reason", "").strip()
    phase.require(reason and request.get("trial"), "A concrete hypothesis and a trial are required")
    t = deepcopy(request["trial"])
    phase.require(t["id"] not in state["trials"] and t["id"].startswith("fp-o-"), "Duplicate or invalid new trial ID")
    t = normalize(t, active_design(initial, state))
    same = {old["id"] for old in state["trials"].values() if old["recipe_id"] == t["recipe_id"]}
    repeat = request.get("repeat_of")
    phase.require(not same or repeat in same, "Recipe duplicates an existing run. Declare an intentional repeat.")
    if repeat:
        phase.require(repeat in same, "Repeat must match the exact scientific recipe")
    t["wave"] = 1
    state["trials"][t["id"]] = t
    state["registrations"][t["id"]] = {"kind": kind, "reason": reason, "repeat_of": repeat,
                                      "control": request.get("control"), "at": now().isoformat()}
    log(state, kind, reason, trial=t["id"], repeat_of=repeat, control=request.get("control"))
    save(root, state)
    return t


def publish(root, initial, state, result, trial_id, step=None):
    rows = [r for key, r in result["trained"].items() if state["attempts"][key]["trial"] == trial_id]
    phase.require(rows, "No verified completed training record for this trial")
    rec = rows[-1]
    trial = rec["trial"]
    base = Path(state["settings"]["base"])
    if trial["stage"] == "base":
        reference = rec["new_reference"]
    elif trial["stage"] == "sft":
        ckpt = next((r for r in rec["checkpoints"] if r["step"] == step), None) if step else rec["checkpoints"][-1]
        phase.require(ckpt is not None, "Unknown SFT snapshot")
        meta = ckpt["meta"]
        reference = {"source": "sft", "tag": trial["id"], "step": ckpt["step"],
                     "architecture": state["references"][trial["parent"]]["architecture"],
                     "archived_flops": ckpt["train_flops"], "flops_per_token": trial["flops_per_token"],
                     "metadata_identity": identity(meta), "metadata_sha256": ckpt["metadata_sha256"],
                     "model_sha256": ckpt["model_sha256"],
                     "stage_uids": [s["uid"] for s in meta["compute_ledger"]["stages"]]}
    else:
        raise ValueError("This interface publishes only base or SFT inputs")
    model = phase.model_path(base, reference["source"], reference["tag"], reference["step"])
    phase.verify_hashes(model.parent, {model.name: reference["model_sha256"]})
    phase.verify_reference(base, reference, initial["tokenizer"])
    alias = f"p-{reference['tag']}-{reference['step']}"
    if alias not in state["references"]:
        state["references"][alias] = reference
        state["preflight"]["references"][alias] = True
        log(state, "pin", "Verified and pinned a trained checkpoint as a possible parent", reference=alias)
        save(root, state)
    return alias


def reconcile(root, state, slurm):
    active = [a for a in state["attempts"].values() if a["state"] not in TERMINAL]
    # Bound accounting command length and leave already verified terminal evidence alone.
    known = [a["job"] for a in active if a.get("job")]
    statuses = {}
    for i in range(0, len(known), 100):
        statuses.update(slurm.query(known[i:i + 100]))
    for a in active:
        if not a.get("job"):
            matches = slurm.query(name=a["job_name"], since=a["created_at"])
            if len(matches) != 1:
                a["state"] = "SUBMISSION_UNKNOWN"
                a["matches"] = sorted(matches)
                continue
            a["job"], info = next(iter(matches.items()))
        else:
            info = statuses.get(a["job"])
        if info is None:
            a["state"] = "ACCOUNTING_UNKNOWN"
            continue
        a.update(state=info["state"], slurm=info, last_seen_at=now().isoformat())
    save(root, state)


def available(trial, state):
    ready = state["preflight"]
    if trial["stage"] == "base":
        return bool(ready)
    if not ready.get("references", {}).get(trial["parent"]):
        return False
    if trial["stage"] == "sft":
        return ready.get("sft", False)
    tokens = trial["rl"]
    mode = "balanced" if tokens["math_tokens"] and tokens["code_tokens"] else (
        "math" if tokens["math_tokens"] else "code")
    return ready.get("rl", {}).get(mode, False)


def conditions(state, result):
    pairs = {"90-sft-148": 48.7768, "60-sft-148": 48.7695, "60-sft-100": 43.3187,
             "top3-sft-148": 43.7606}
    rl_signal = {r["parameters"]["parent"] for r in result["evaluations"] if r["stage"] == "rl"
                 and r["overall_pp"] >= pairs.get(r["parameters"]["parent"], 100) + .75}
    eligible = [r["overall_pp"] for r in result["evaluations"] if r["budget_eligible"]]
    return rl_signal, len(eligible) >= 30 and max(eligible) < 49.25


def minutes_for(trial, operation, ordinal=1):
    if operation == "evaluate":
        return 4 * ordinal
    if trial["stage"] == "base":
        return 60 * ordinal
    if trial["stage"] == "rl":
        return max(18, (trial["rl"]["math_tokens"] + trial["rl"]["code_tokens"]) / 350_000) * ordinal
    sft = trial["sft"]
    return (5 + max(sft["iterations"] / 260, sft["iterations"] * sft["batch_size"] / 580_000)) * ordinal


def choose(state, result):
    settings = state["settings"]
    remaining = (parse_deadline(settings["deadline"]) - now()).total_seconds() / 60
    active = [a for a in state["attempts"].values() if a["state"] not in TERMINAL]
    rl_active = sum(a["operation"] == "train" and state["trials"][a["trial"]]["stage"] == "rl" for a in active)
    eval_active = sum(a["operation"] == "evaluate" for a in active)
    rl_signal, fallback = conditions(state, result)
    history = {}
    for a in state["attempts"].values():
        key = (a["operation"], a["trial"], a.get("step"))
        history.setdefault(key, []).append(a)

    def usable(key):
        tries = history.get(key, [])
        if not tries:
            return 1
        latest = tries[-1]
        if len(tries) == 1 and latest["state"] in RETRYABLE:
            return 2
        if key[0] == "evaluate" and len(tries) == 1 and latest["key"] in result["errors"]:
            return 2
        return 0

    if eval_active < settings["eval_slots"]:
        evaluations = []
        for key, rec in result["trained"].items():
            attempt = state["attempts"][key]
            trial = state["trials"][attempt["trial"]]
            if trial["stage"] == "base":
                continue
            final = rec["checkpoints"][-1]
            probes = set(trial.get("preferred_intermediate_evals", []))
            if trial["stage"] == "rl":
                eligible = [c["step"] for c in rec["checkpoints"][:-1] if c["train_flops"] <= BUDGET]
                if eligible and final["train_flops"] > BUDGET:
                    probes.add(max(eligible))
            for checkpoint in rec["checkpoints"]:
                step = checkpoint["step"]
                if checkpoint != final and step not in probes:
                    continue
                ordinal = usable(("evaluate", trial["id"], step))
                weights = phase.model_path(Path(settings["base"]), trial["stage"], attempt["output"], step)
                if (ordinal and weights.is_file() and not weights.is_symlink()
                        and remaining > minutes_for(trial, "evaluate", ordinal) + settings["queue_minutes"]):
                    evaluations.append((checkpoint["train_flops"] > BUDGET, checkpoint != final,
                                        trial["id"], "evaluate", step, ordinal, key))
        if evaluations:
            return min(evaluations)[2:]

    candidates = []
    for trial in state["trials"].values():
        if not available(trial, state):
            continue
        ordinal = usable(("train", trial["id"], None))
        if not ordinal:
            continue
        extra = settings["queue_minutes"] + settings["reserve_minutes"]
        if trial["stage"] == "base":
            extra += 18  # PT would only be useful with follow-up SFT and scoring.
        if minutes_for(trial, "train", ordinal) + extra >= remaining:
            continue
        if trial.get("condition") == "rl_signal" and trial["parent"] not in rl_signal:
            continue
        if trial.get("condition") == "d14_fallback" and not fallback:
            continue
        if trial["stage"] == "rl" and rl_active >= settings["rl_slots"]:
            continue
        priority = trial.get("priority", 1)
        if remaining < settings["reserve_minutes"] + 45 and trial["lane"] == "exploratory":
            continue
        candidates.append((priority, trial))
    if candidates:
        by_arm = Counter(state["trials"][a["trial"]]["arm"] for a in active if a["operation"] == "train")
        t = min(candidates, key=lambda x: (x[0], x[1]["wave"], by_arm[x[1]["arm"]],
                                         ARMS.find(x[1]["arm"]) % 6, trial_priority(x[1])))[1]
        ordinal = usable(("train", t["id"], None))
        return t["id"], "train", None, ordinal, None
    return None


def worker_command(root, initial, state, selection):
    logical, operation, step, ordinal, train_key = selection
    trial = state["trials"][logical]
    if operation == "train":
        output = logical if ordinal == 1 else f"{logical}-retry{ordinal}"
        manifest = f"manifests/{output}.json"
        frozen = attempt_design(active_design(initial, state), trial, output)
        path = root / manifest
        if path.exists():
            phase.require(read(path) == frozen, f"Attempt manifest collision at {path}")
        else:
            write_json(path, frozen)
    else:
        previous = state["attempts"][train_key]
        output, manifest = previous["output"], previous["manifest"]
    jobkey = f"{operation}/{logical}/{step or 0}/{ordinal}"
    name = f"cs433fa-{identity([state['identity'], str(root), jobkey])[:20]}"
    ranks = trial["ranks"] if operation == "train" else 1
    settings = state["settings"]
    reserve = settings["reserve_minutes"] if operation == "train" else 0
    if operation == "train" and trial["stage"] == "base":
        reserve += 18
    cutoff = parse_deadline(settings["deadline"]) - timedelta(minutes=minutes_for(trial, operation, ordinal) + reserve)
    worker = [sys.executable, "-m", "runs.final_autonomous_worker", "--manifest", str(root / manifest),
              "--base", settings["base"], "--backup", settings["backup"], "--executions", str(root / "runs"),
              "--start-before", cutoff.isoformat()]
    if operation == "evaluate":
        worker += ["--step", str(step), "--attempt", str(ordinal)]
    limit = min(int(minutes_for(trial, operation, ordinal) * 1.8 + 5),
                max(1, int((parse_deadline(settings["deadline"]) - now()).total_seconds() / 60)))
    argv = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--no-requeue", "--export=ALL",
            f"--partition={settings['partition']}", f"--gres=gpu:{settings['gpu_type']}:{ranks}",
            f"--cpus-per-task={ranks*8}", f"--mem={ranks*48}G", f"--time={limit}",
            f"--chdir={ROOT}", f"--job-name={name}", f"--output={root / 'slurm' / '%x-%j.out'}"]
    for field in ("account", "qos"):
        if settings[field]:
            argv.append(f"--{field}={settings[field]}")
    return {"key": jobkey, "trial": logical, "operation": operation, "step": step, "ordinal": ordinal,
            "train_key": train_key, "output": output, "manifest": manifest, "job_name": name, "job": None,
            "ranks": ranks, "state": "SUBMISSION_UNKNOWN", "created_at": now().isoformat(),
            "argv": [*argv, "--wrap", "exec " + shlex.join(worker)]}


def submit(root, initial, state, selection, run=command):
    attempt = worker_command(root, initial, state, selection)
    key = attempt["key"]
    phase.require(key not in state["attempts"], f"Attempt already reserved: {key}")
    state["attempts"][key] = attempt
    save(root, state)
    try:
        job = run(attempt["argv"]).split(";", 1)[0].strip()
        phase.require(bool(PATTERN.fullmatch(job)), f"Invalid Slurm job response: {job!r}")
        attempt.update(job=job, state="PENDING")
        log(state, "admitted", f"{attempt['operation']} {attempt['trial']} as Slurm job {job}",
            attempt=key)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        log(state, "submission_uncertain", str(error), attempt=key)
    save(root, state)
    return attempt


def suggest_trial(state, source, *, arm=None, parent=None, q=None):
    """Clone a scientific candidate, keeping output names separate."""
    t = deepcopy(source)
    t.pop("condition", None)
    if arm:
        t["arm"] = arm
    if parent:
        t["parent"] = parent
    if q is not None:
        t["q"] = q
    t["priority"] = 0
    t["wave"] = 1
    return t


def close_p(left, right):
    return left is not None and right is not None and len(left) == len(right) and all(
        abs(a - b) <= 1e-8 for a, b in zip(left, right))


def adapt(root, initial, state, result):
    """Small rolling decisions. The agent can register additional free-form designs."""
    scores = result["evaluations"]
    if not scores:
        return
    anchor = 48.7768
    comparable = [r for r in scores if r["budget_eligible"] and r["payload_present"]]
    eligible_best = max((r["overall_pp"] for r in comparable), default=anchor)
    completed = len(scores)
    previous = state.get("adapt_observations", 0)
    active_extensions = sum(a["operation"] == "train" and a["trial"] in state["registrations"]
                            and a["state"] not in TERMINAL for a in state["attempts"].values())
    strong = next((r for r in scores if r["budget_eligible"] and r["overall_pp"] >= anchor + .65
                   and r["stage"] == "sft"), None)
    idle = not any(a["state"] not in TERMINAL for a in state["attempts"].values())
    if active_extensions >= 4 or (completed < previous + 4 and not strong and not idle):
        return
    design = active_design(initial, state)
    proposals = []
    attempts = Counter()
    for r in scores:
        if r["stage"] == "sft" and r["step"] == r["parameters"]["sft"]["iterations"]:
            attempts[r["parameters"]["recipe_id"]] += 1
    if strong and attempts[strong["parameters"]["recipe_id"]] == 1:
        trial = strong["parameters"]
        if strong["step"] == trial["sft"]["iterations"]:
            proposals.append((suggest_trial(state, trial), "Confirm a new strong eligible terminal recipe",
                              trial["id"], trial["id"]))

    # Convert a strong exploratory fit while it is still possible to run a fresh try.
    for row in scores:
        if row["stage"] != "sft" or row["budget_eligible"] or row["overall_pp"] < max(anchor - .5, eligible_best - 1):
            continue
        source = row["parameters"]
        reference = state["references"][source["parent"]]
        for parent, alt in state["references"].items():
            if (alt["source"] != "base" or alt["archived_flops"] > reference["archived_flops"]
                    or alt["architecture"] != reference["architecture"] or not close_p(alt.get("p"), reference.get("p"))):
                continue
            t = suggest_trial(state, source, arm="B", parent=parent)
            s = t["sft"]
            step = s["iterations"]
            max_batch = int((BUDGET - alt["archived_flops"]) // (step * 1024 * t["flops_per_token"]))
            batch = next((b for b in (512, 256, 128, 64) if b <= max_batch and b <= s["batch_size"]), 0)
            if batch:
                s.update(batch_size=batch, batch_tokens=batch * 1024, device_batch_size=min(8, batch // 8),
                         save_steps=[])
                t.update(lane="strict", preferred_intermediate_evals=[])
                proposals.append((t, f"Test the promising over-budget regime at {step} updates and batch {batch}",
                                  source["id"], None))
        break

    if completed >= previous + 4 or idle:
        review = adaptive_review(design, {"evaluations": scores})
        atomic_text(root / "adaptive_review.json", json.dumps(review, indent=2) + "\n")
        for group in review["regimes"]:
            for row in group["recommendations"]:
                origin = state["trials"][row["origin"]]
                if row["quadratic_mean_pp"] < max(40, eligible_best - 5):
                    continue
                source = next((t for t in design["trials"]
                               if t["stage"] == "sft" and t["sft"] == group["sft"] and t["parent"] == row["parent"]), None)
                if source is None:
                    continue
                t = suggest_trial(state, source, arm="D", q=row["q"])
                proposals.append((t, f"Check a new {row['kind']} candidate under a matched optimization regime",
                                  origin["id"], None))
        # If sparse evidence prevents a regression fit, use pre-specified
        # transfers of a competitive new family across a same-cost parent.
        for r in comparable[:8]:
            t = r["parameters"]
            if t["arm"] != "D" or r["overall_pp"] < eligible_best - 3 or t["stage"] != "sft":
                continue
            for parent in ("90", "60", "85"):
                if parent != t["parent"] and state["references"][parent]["architecture"]["depth"] == 12:
                    proposals.append((suggest_trial(state, t, arm="D", parent=parent),
                                      "Replicate the mixture-family contrast on another original d12 parent",
                                      t["id"], None))
            break
    # Promote an eligible SFT start to a modest RL budget when the pilots show a signal.
    rl_signal, _ = conditions(state, result)
    if rl_signal:
        for row in comparable[:10]:
            if row["stage"] != "sft" or row["output"] in state["pruned"] or row["lineage_flops"] > BUDGET - 8e15:
                continue
            if row["overall_pp"] < max(44, eligible_best - 4) or row["parameters"]["flops_per_token"] != 773_851_824:
                continue
            try:
                parent = publish(root, initial, state, result, row["trial"], row["step"])
            except (OSError, ValueError, KeyError) as error:
                log(state, "publish_deferred", str(error), trial=row["trial"])
                continue
            t = {"arm": "C", "stage": "rl", "lane": "strict", "parent": parent,
                 "priority": 0, "ranks": 4, "wave": 1,
                 "rl": {"math_tokens": 2_500_000, "code_tokens": 2_500_000, "save_every": 25}}
            proposals.append((t, "Transfer the positive RL pilot to a strong SFT policy with verified headroom",
                              row["trial"], None))
            break
    design = active_design(initial, state)
    known = {t["recipe_id"] for t in state["trials"].values()}
    added = 0
    for t, reason, control, repeat in proposals:
        t["id"] = f"fp-o-ad-{identity([t['parent'], t['stage'], t.get('sft'), t.get('q'), t.get('rl'), repeat])[:22]}"
        if t["id"] in state["trials"]:
            continue
        try:
            t = normalize(t, design)
            if t["recipe_id"] in known and not repeat:
                continue
            register(root, initial, state, {"trial": t, "reason": reason, "control": control, "repeat_of": repeat},
                     kind="adaptive")
        except (ValueError, KeyError) as error:
            log(state, "adaptive_rejected", str(error), control=control)
            continue
        known.add(t["recipe_id"])
        added += 1
        if added >= 2:
            break
    if completed >= previous + 4:
        state["adapt_observations"] = completed
    save(root, state)


def cycle(root, initial, state, *, run=command, dry_run=False):
    settings = state["settings"]
    base, backup = Path(settings["base"]), Path(settings["backup"])
    if dry_run:
        status = snapshot(root, state, base)
        simulated = deepcopy(state)
        if not simulated["preflight"]:
            simulated["preflight"] = {"references": dict.fromkeys(simulated["references"], True),
                                      "sft": True, "rl": dict.fromkeys(("math", "code", "balanced"), True)}
        return {"dry_run": True, "selection": choose(simulated, status), "jobs": status["job_states"],
                "live_inputs_verified": bool(state["preflight"]),
                "candidate_counts": dict(Counter(t["arm"] for t in state["trials"].values()))}
    phase.require(state["preflight"], "Successful cluster preflight is required")
    os.environ["NANOCHAT_BASE_DIR"] = str(base)
    phase.verify_hashes(ROOT, initial["source_sha256"], allow_empty=True)
    phase.verify_rollback_receipt(initial, base, backup)
    slurm = Slurm({}, run=run)
    reconcile(root, state, slurm)
    result = snapshot(root, state, base)
    report(root, state, result)
    if parse_deadline(settings["deadline"]) <= now():
        return {"submitted": [], "expired": True, "active": sum(a["state"] not in TERMINAL for a in state["attempts"].values())}
    try:
        cleaned = prune(root, state, result, base, lambda: save(root, state))
        if cleaned:
            log(state, "cleanup", f"Retired tensors for {len(cleaned)} fully scored campaign-owned outputs", tags=cleaned)
            save(root, state)
    except (OSError, ValueError, KeyError) as error:
        log(state, "cleanup_deferred", str(error))
        save(root, state)
    if (parse_deadline(settings["deadline"]) - now()).total_seconds() > (settings["reserve_minutes"] + 30) * 60:
        adapt(root, initial, state, result)

    updated = state.get("resources", {}).get("at")
    if updated is None or (now() - datetime.fromisoformat(updated)).total_seconds() >= 300:
        state["resources"] = {"at": now().isoformat(), "free_gib": shutil.disk_usage(base).free / 2**30,
                              "quota_report": phase.query(["quota", "-s"])}
        save(root, state)
    live = {x.strip() for x in run(["squeue", "--noheader", "-u", getpass.getuser(),
                                    "-p", settings["partition"], "-o", "%i"]).splitlines() if x.strip()}
    active = [a for a in state["attempts"].values() if a["state"] not in TERMINAL]
    total = len(live | {a["job"] for a in active if a.get("job")}) + sum(not a.get("job") for a in active)
    admitted = []
    for _ in range(max(0, settings["limit"] - total)):
        selection = choose(state, result)
        if selection is None:
            break
        if selection[1] == "train" and shutil.disk_usage(base).free < settings["free_gib"] * 2**30:
            log(state, "admission_paused", "Shared filesystem fell below the configured free-space floor")
            save(root, state)
            break
        admitted.append(submit(root, initial, state, selection, run=run))
    # Keep the morning handoff current even following interrupted submissions.
    report(root, state, snapshot(root, state, base))
    return {"submitted": [{"trial": a["trial"], "job": a["job"], "action": a["operation"]} for a in admitted],
            "active": sum(a["state"] not in TERMINAL for a in state["attempts"].values()),
            "disk_free_gib": shutil.disk_usage(base).free / 2**30, "expired": False}


def bind_pt(root, state, alias, expected, reason):
    from nanochat.datapipe import read_manifest, source_root
    from scripts.experiment_checkpoints import safe_name
    from scripts.prepare_data import check_catalog

    phase.require(state["preflight"] and reason.strip(), "Bind a live PT source after preflight with a stated reason")
    os.environ["NANOCHAT_BASE_DIR"] = state["settings"]["base"]
    safe_name(alias)
    manifest = read_manifest(alias, "pretrain")
    phase.require(manifest and manifest["fingerprint"] == expected, "Prepared source does not match expected fingerprint")
    check_catalog("pretrain", alias, manifest["spec"])
    phase.require(manifest["counts"]["train"] > 0 and manifest["counts"]["val"] > 0
                  and manifest.get("decontamination") and manifest.get("data_flops", -1) >= 0,
                  "Prepared source lacks official split, decontamination or data-cost evidence")
    existing = state["pt_fingerprints"].get(alias)
    phase.require(existing in (None, expected), "Do not replace an already bound prepared source")
    state["pt_fingerprints"][alias] = expected
    log(state, "pt_source", reason, alias=alias, fingerprint=expected, path=source_root(alias, "pretrain"),
        registry=manifest["spec"]["registry"])
    save(root, state)


def settings_arguments(parser):
    parser.add_argument("--deadline", required=True, help="ISO timestamp with timezone from the course portal")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--partition", default="champollion")
    parser.add_argument("--gpu-type", default="nvidia_a100-sxm4-80gb")
    parser.add_argument("--account")
    parser.add_argument("--qos")
    parser.add_argument("--reserve-minutes", type=int, default=75)
    parser.add_argument("--queue-minutes", type=int, default=5)
    parser.add_argument("--eval-slots", type=int, default=4)
    parser.add_argument("--rl-slots", type=int, default=2)
    parser.add_argument("--min-free-gib", type=float, default=110)
    parser.add_argument("--keep-eligible", type=int, default=30)
    parser.add_argument("--keep-exploratory", type=int, default=10)
    parser.add_argument("--cleanup", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Persistent shared campaign directory")
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("--manifest", type=Path, default=INITIAL)
    settings_arguments(init)
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--protect", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--once", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--poll-seconds", type=int, default=45)
    sub.add_parser("status")
    binding = sub.add_parser("bind-pt")
    binding.add_argument("--alias", required=True)
    binding.add_argument("--fingerprint", required=True)
    binding.add_argument("--reason", required=True)
    pinning = sub.add_parser("pin")
    pinning.add_argument("--tag", required=True)
    registration = sub.add_parser("register")
    registration.add_argument("--request", type=Path, required=True)
    publish_parser = sub.add_parser("publish")
    publish_parser.add_argument("--trial", required=True)
    publish_parser.add_argument("--step", type=int)
    limits = sub.add_parser("set-limits")
    limits.add_argument("--limit", type=int)
    limits.add_argument("--eval-slots", type=int)
    limits.add_argument("--rl-slots", type=int)
    limits.add_argument("--min-free-gib", type=float)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.action == "init":
            initialize(root, phase.load_design(args.manifest.resolve()), args)
            return
        phase.require((root / "state.json").is_file(), "Initialize this campaign root first")
        if args.action == "run":
            phase.require(5 <= args.poll_seconds <= 60, "Poll intervals must be between 5 and 60 seconds")
            os.environ.setdefault("STAGE1_SCONTROL_ACCOUNTING_FALLBACK", "1")
        while True:
            try:
                with FileLock(str(root / "control.lock"), timeout=15):
                    initial, state = phase.load_design(root / "initial.json"), read(root / "state.json")
                    phase.require(state["identity"] == initial["design_id"], "Campaign identity mismatch")
                    base = Path(state["settings"]["base"])
                    if args.action == "preflight":
                        result = cluster_preflight(root, initial, state, protect=args.protect)
                        print(json.dumps({k: result[k] for k in ("verified_at", "selected_payloads_ready", "rl_modes",
                                                               "cluster", "shared_free_gib")}, indent=2))
                        return
                    if args.action == "bind-pt":
                        bind_pt(root, state, args.alias, args.fingerprint, args.reason)
                        return
                    if args.action == "pin":
                        from scripts.experiment_checkpoints import safe_name

                        tag = safe_name(args.tag)
                        if tag not in state["pins"]:
                            state["pins"].append(tag)
                            log(state, "pin", "Explicit retention pin", tag=tag)
                            save(root, state)
                        return
                    if args.action == "register":
                        print(json.dumps(register(root, initial, state, read(args.request)), indent=2))
                        return
                    if args.action == "publish":
                        print(publish(root, initial, state, snapshot(root, state, base), args.trial, args.step))
                        return
                    if args.action == "set-limits":
                        for option in ("limit", "eval_slots", "rl_slots", "min_free_gib"):
                            value = getattr(args, option)
                            if value is not None:
                                phase.require(value > 0, "Limits must be positive")
                                state["settings"]["free_gib" if option == "min_free_gib" else option] = value
                        log(state, "limits", "Updated admission limits without changing scientific recipes")
                        save(root, state)
                        return
                    if args.action == "status":
                        result = snapshot(root, state, base)
                        report(root, state, result)
                        print(json.dumps({k: result[k] for k in ("trial_progress", "job_states", "errors",
                                                               "completed_training_flops")}, indent=2))
                        return
                    result = cycle(root, initial, state, dry_run=args.dry_run)
                    print(json.dumps(result), flush=True)
                    if args.dry_run or args.once or result.get("expired"):
                        return
            except (subprocess.SubprocessError, OSError) as error:
                if args.action != "run" or args.once or args.dry_run:
                    raise
                print(f"Transient controller error: {error}", file=sys.stderr, flush=True)
            time.sleep(args.poll_seconds)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
