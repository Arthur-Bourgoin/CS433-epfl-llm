"""Prepare, validate, and explicitly launch a frozen Stage 1 mixture campaign."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from filelock import FileLock

from mixture_optimization.campaign import (Campaign, DEFAULT_CAMPAIGN, DEFAULT_MANIFEST, DEFAULT_SETTINGS,
                                           append_batch, initialize, now, require)
from mixture_optimization.campaign_inputs import (build_freeze, catalog_counts, check_frozen,
                                                  measure_capacity, shared_base, storage_plan)
from mixture_optimization.campaign_results import observations, write_observations
from mixture_optimization.campaign_retention import maintain_retention
from mixture_optimization.campaign_slurm import Slurm, claim_shared, outstanding, reconcile, refresh, retry, status, watch, worker
from scripts.experiment_checkpoints import read_json
from scripts.run_experiment import write_json


def selection_args(parser):
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tranche", choices=("mandatory", "optional", "all", "production-pilot"))
    selection.add_argument("--ids", nargs="+", help="Exact logical parent or child IDs")


def parser_for_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)

    def sub(name, help_text, *, campaign=True):
        child = subs.add_parser(name, help=help_text)
        if campaign:
            child.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
        return child

    setup = sub("prepare", "Validate the accepted manifest and write configuration templates")
    setup.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    setup.add_argument("--manifest-sha256", help="Reviewed file SHA-256 for a new Stage 1 design")
    setup.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    setup.add_argument("--smoke", action="store_true", help="Create an isolated four-step pilot")
    inputs = sub("capacity", "Measure prepared pretraining BOS-inclusive capacity")
    inputs.add_argument("--aliases", nargs="+", help="Prepared aliases, defaults to configured aliases")
    inputs.add_argument("--threads", type=int, default=4)
    inputs.add_argument("--output", type=Path, required=True)
    sub("catalog", "List available approved input shards without downloading them", campaign=False)
    preflight = sub("preflight", "Validate production data, software, storage and Slurm")
    preflight.add_argument("--capacities", type=Path)
    preflight.add_argument("--accept-below-target", nargs="*", default=[])
    preflight.add_argument("--freeze", action="store_true", help="Persist validated production identities")
    selection_args(sub("plan", "Display the logical submission plan without Slurm calls"))
    launch = sub("launch", "Submit and monitor a selection after approval")
    selection_args(launch)
    launch.add_argument("--resume", action="store_true")
    launch.add_argument("--submit", action="store_true")
    launch.add_argument("--once", action="store_true", help="Perform one admission pass")
    approval = sub("approve", "Record approval after reviewing a valid production-horizon pilot")
    approval.add_argument("--after-pilot-review", action="store_true", required=True)
    view = sub("status", "Summarize campaign state")
    view.add_argument("--refresh", action="store_true", help="Read current Slurm states")
    view.add_argument("--detail", action="store_true")
    concurrency = sub("set-concurrency", "Change the global admission limit without restarting active jobs")
    concurrency.add_argument("limit", type=int)
    retention = sub("prune-checkpoints", "Apply the campaign retention policy to completed observations")
    retention.add_argument("--apply", action="store_true", required=True)
    reattempt = sub("retry", "Explicitly admit a fresh attempt of a failed logical experiment")
    reattempt.add_argument("--id", required=True)
    reattempt.add_argument("--force-training", action="store_true", help="Use a new SFT run instead of evaluation recovery")
    reattempt.add_argument("--submit", action="store_true")
    reattempt.add_argument("--once", action="store_true")
    fix = sub("reconcile", "Recover an interrupted sbatch reservation by its unique name")
    fix.add_argument("--attempt", required=True)
    fix.add_argument("--confirm-not-submitted", action="store_true")
    extension = sub("append", "Append a compatible immutable extension batch without submission")
    extension.add_argument("--batch", type=Path, required=True)
    sub("collect", "Write normalized campaign results and refresh the existing collector")
    job = sub("worker", "Internal Slurm worker")
    job.add_argument("--attempt", required=True)
    return parser


def plan_summary(campaign, args):
    ids = campaign.selection(args.tranche or "mandatory", args.ids or [])
    parents = {k for k in ids if k in campaign.parents}
    parents.update(campaign.children[k]["parent_id"] for k in ids if k in campaign.children)
    children = [campaign.children[k] for k in ids if k in campaign.children]
    return {"campaign_id": campaign.state["campaign_id"], "design_id": campaign.state["base_design_id"],
            "parents": len(parents), "children": len(children), "child_kinds": dict(Counter(c["kind"] for c in children)),
            "tranches": dict(Counter(c["tranche"] for c in children)), "parent_ids": sorted(parents),
            "concurrency_limit": campaign.concurrency, "storage_plan": storage_plan(campaign),
            "child_ids": [c["experiment_id"] for c in children]}


def preflight(campaign, args, base):
    if campaign.state["freeze"]:
        check_frozen(campaign, base, storage=False)
        return {**campaign.state["freeze"], "current_storage_plan": storage_plan(campaign)}
    missing = [str(path) for path in (base / "tokenizer/tokenizer.pkl", base / "tokenizer/token_bytes.pt",
                                     *(base / "data" / a / "manifest.json" for a in
                                       campaign.settings["pretraining_aliases"].values()),
                                     *(base / "data/sft" / alias / "manifest.json" for alias in
                                       campaign.manifest["source_order"]["sft"])) if not path.is_file()]
    require(not missing, "Missing production inputs:\n" + "\n".join(missing))
    require(args.capacities and args.capacities.is_file(), "Pass the measured report via --capacities")
    for executable in ("sinfo", "squeue", "sacct", "sbatch"):
        require(shutil.which(executable) is not None, f"Missing Slurm CLI: {executable}")
    slurm = Slurm(campaign.settings["slurm"])
    info = slurm.info()
    require(info, "Configured Slurm partition is unavailable")
    frozen = build_freeze(campaign, base, read_json(args.capacities), args.accept_below_target)
    frozen["slurm_partition_info"] = info
    if args.freeze:
        claim_shared(campaign, base)
        campaign.state["freeze"] = frozen
        campaign.save()
    return frozen


def authorize(campaign, ids):
    if not campaign.state["reduced"] and not campaign.state.get("pilot_approved_at"):
        allowed = set(campaign.selection("production-pilot"))
        require(set(ids) <= allowed, "Review the production-horizon pilot and run approve before admitting these experiments")


def approve(campaign):
    require(not campaign.state["reduced"] and campaign.state["freeze"], "Approval applies to a frozen production campaign")
    pilot = set(campaign.selection("production-pilot")) & campaign.children.keys()
    valid = {row["logical_experiment_id"] for row in observations(campaign)["observations"]}
    require(pilot <= valid, "Complete and collect compatible production-pilot observations before approval")
    campaign.state["pilot_approved_at"] = campaign.state["pilot_approved_at"] or now()
    campaign.save()
    return {"pilot_approved_at": campaign.state["pilot_approved_at"], "pilot_children": sorted(pilot)}


def execute(args):
    action = args.action
    if action == "catalog":
        return catalog_counts()
    if action == "prepare":
        if args.smoke and args.campaign == DEFAULT_CAMPAIGN:
            raise ValueError("Choose a separate --campaign path for the reduced pilot")
        campaign = initialize(args.campaign, args.manifest, read_json(args.settings), smoke=args.smoke,
                              manifest_sha256=args.manifest_sha256)
        return {"campaign": str(campaign.path), "design_id": campaign.state["base_design_id"],
                "parents": len(campaign.parents), "children": len(campaign.children),
                "child_tranches": dict(Counter(c["tranche"] for c in campaign.children.values())),
                "template_directory": str(campaign.path / "templates")}
    campaign = Campaign(args.campaign)
    if action == "worker":
        return worker(campaign, shared_base(), args.attempt)
    if action == "plan":
        return plan_summary(campaign, args)
    if action == "capacity":
        require(args.threads > 0, "Tokenizer thread count must be positive")
        aliases = args.aliases or list(campaign.settings["pretraining_aliases"].values())
        report = measure_capacity(shared_base(), aliases, args.threads,
                                  context=campaign.manifest["recipe"]["architecture"]["context_length"])
        write_json(args.output, report)
        return {"report": str(args.output), "tokens": {k: v["tokens"] for k, v in report["sources"].items()}}
    if action in {"launch", "retry"}:
        require(args.submit, "Explicit --submit is required. Use plan to preview a selection.")
        base = shared_base()
        with campaign.lock:
            campaign = Campaign(args.campaign)
            check_frozen(campaign, base, storage=False)
            if action == "launch":
                require(sum(map(bool, (args.tranche, args.ids, args.resume))) == 1,
                        "Select exactly one of --tranche, --ids and --resume")
                ids = list(campaign.state["requests"]) if args.resume else campaign.selection(args.tranche, args.ids or [])
                authorize(campaign, ids)
                campaign.add_request(ids)
                campaign.save()
            else:
                authorize(campaign, [args.id])
                refresh(campaign, Slurm(campaign.settings["slurm"]))
                retry(campaign, args.id, base, force_training=args.force_training)
        view = watch(campaign.path, base, once=args.once)
        view.pop("rows")
        return view
    with campaign.lock:
        campaign = Campaign(args.campaign)
        if action == "set-concurrency":
            previous = campaign.set_concurrency(args.limit)
            return {"previous_limit": previous, "concurrency_limit": campaign.concurrency,
                    "outstanding": len(outstanding(campaign)), "storage_plan": storage_plan(campaign)}
        if action == "prune-checkpoints":
            base = shared_base()
            check_frozen(campaign, base, storage=False)
            claim_shared(campaign, base)
            refresh(campaign, Slurm(campaign.settings["slurm"]))
            return maintain_retention(campaign, base, force=True)
        if action == "preflight":
            frozen = preflight(campaign, args, shared_base())
            return {key: value for key, value in frozen.items() if key != "files"}
        if action == "approve":
            return approve(campaign)
        if action == "append":
            updated = append_batch(campaign, args.batch)
            return {"parents": len(updated.parents), "children": len(updated.children),
                    "extension": updated.state["extensions"][-1]}
        if action == "reconcile":
            reconcile(campaign, Slurm(campaign.settings["slurm"]), args.attempt,
                      confirmed_absent=args.confirm_not_submitted)
        if action == "status" and args.refresh:
            refresh(campaign, Slurm(campaign.settings["slurm"]))
        if action == "collect":
            data = write_observations(campaign)
            return {"path": str(campaign.path / "observations.json"),
                    "observations": len(data["observations"]), "pilot_observations": len(data["reduced_pilot_observations"]),
                    "exclusions": len(data["exclusions"]), "exploration_compute": data["exploration_compute"]}
        view = status(campaign)
        if not getattr(args, "detail", False):
            view.pop("rows")
        return view


def main():
    parser = parser_for_cli()
    try:
        result = execute(parser.parse_args())
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"{error}\n")
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
