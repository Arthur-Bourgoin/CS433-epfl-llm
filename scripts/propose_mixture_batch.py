"""Generate or verify a CPU-only adaptive batch for the reviewed mixture campaign."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.linalg import LinAlgError

from mixture_optimization.adaptive import SearchSettings
from mixture_optimization.adaptive_batch import BatchPlanner, Budget, check_round, reusable_parents
from mixture_optimization.campaign import Campaign, merge_batch, require
from mixture_optimization.campaign_results import observations
from mixture_optimization.design import Q_SOURCES, digest
from mixture_optimization.observations import load_observations
from mixture_optimization.regression import MixtureModel
from scripts.experiment_checkpoints import read_json, sha256


PRODUCTION = ("joint_mixture_filtered", "stage1-2fe5b0541c1773027fa8")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    for name in ("generate", "verify"):
        sub = modes.add_parser(name)
        for option in ("campaign", "model", "observations", "diagnostics", "output"):
            sub.add_argument("--" + option, type=Path, required=True)
        sub.add_argument("--verification-only", action="store_true", help="Label isolated non-production fixtures")
    gen = modes.choices["generate"]
    gen.add_argument("--round", type=int, required=True)
    gen.add_argument("--batch-id", help="Defaults to adaptive-rNN")
    search = SearchSettings()
    for name in ("seed", "candidates", "resolution", "draws_per_alpha", "local_anchors"):
        gen.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(search, name))
    for name in ("min_p_distance", "min_q_distance"):
        gen.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(search, name))
    for name in ("alphas", "small_levels", "q_steps", "p_steps"):
        gen.add_argument("--" + name.replace("_", "-"), nargs="+",
                         type=int if name == "p_steps" else float, default=getattr(search, name))
    for name, default in (("new_parents", 0), ("children_per_parent", 3), ("reused_children", 0),
                          ("sft_confirmations", 0), ("parent_confirmations", 0), ("children_per_confirmation", 2)):
        gen.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    gen.add_argument("--methods", nargs=3, type=float, default=(.5, .25, .25),
                     metavar=("THOMPSON", "MEAN", "LOCAL"))
    gen.add_argument("--anchors", nargs="*", default=("balanced", "low_gsm8k_mbpp"))
    gen.add_argument("--confirmation-source", choices=("observed", "model", "both"), default="observed")
    gen.add_argument("--max-flops", type=float)
    return cli


def training_evidence(rows):
    # Recovered evaluations belong to their original training execution.
    fields = ("logical_experiment_id", "attempt_id", "parent_attempt_id", "scoring_attempt_id", "scores_pp",
              "p", "q", "kind", "seed", "repeat_of", "anchor", "stratum", "compute_ledger", "parent_checkpoint")
    return digest(sorted([[r[k] for k in fields] for r in rows], key=lambda item: item[1]))


def state_identity(campaign):
    return {"state_sha256": sha256(campaign.state_path),
            "assignment_sha256": digest({"parents": campaign.manifest["parents"],
                                         "children": campaign.manifest["children"],
                                         "sft_mixtures": campaign.manifest["sft_mixtures"]}),
            "accepted_manifest_sha256": campaign.state["accepted_manifest_sha256"],
            "registered_extensions": campaign.state["extensions"]}


def inputs(args):
    campaign = Campaign(args.campaign)
    require(not campaign.state["reduced"] and campaign.state["freeze"], "Use a frozen full-horizon campaign")
    model = MixtureModel.load(args.model)
    data = load_observations(args.observations, campaign_state=campaign.state_path)
    require(data.rows and model.observation_identity == data.identity,
            "The Task C model does not match the validated observation snapshot")
    require(args.verification_only or (
        (data.identity["campaign_id"], data.identity["design_id"]) == PRODUCTION
        and data.identity["pretraining_scheduling_mode"] == "capped_crop_compensated"
        and not data.identity["synthetic"]),
        "Production proposals require the reviewed filtered campaign. Use --verification-only for isolated fixtures.")
    diagnostics = read_json(args.diagnostics)
    require(diagnostics["model_id"] == model.model_id and diagnostics["observation_identity"] == data.identity
            and diagnostics["model_class"] == model.model_class
            and diagnostics["campaign"]["observations"] == len(data.rows)
            and diagnostics["variance"]["estimated_pp2"] ==
                {"parent": model.variances.parent, "child": model.variances.child},
            "Task C diagnostics do not match the model and snapshot")
    current = observations(campaign)
    with TemporaryDirectory(prefix="mixture-current-") as directory:
        path = Path(directory) / "observations.json"
        write_new(path, current)
        live = load_observations(path, campaign_state=campaign.state_path)
    require(training_evidence(live.rows) == training_evidence(data.rows),
            "Completed training evidence changed. Collect a fresh snapshot and refit Task C.")
    identity = state_identity(campaign)
    # Fail on a concurrent state update rather than pairing inconsistent reads.
    require(campaign.state == read_json(campaign.state_path), "Campaign state changed during review. Retry with a consistent snapshot.")
    base = Path(campaign.state["freeze"]["base"])
    return campaign, model, data, diagnostics, current, identity, base


def summarize_surrogate(diag):
    cv = diag.get("cross_validation")
    schemes, warnings = {}, []
    if cv is not None:
        chosen = next((r for r in cv["comparisons"] if r["model"] == diag["model_class"]
                       and r["prior_name"] == diag["selected_prior"]), None)
        if chosen:
            for name, section in chosen["schemes"].items():
                stats = section["population_with_fresh_run_intervals"]
                schemes[name] = {k: stats.get(k) for k in ("rmse_pp", "spearman", "top_observed_region", "coverage", "n")}
                if stats["coverage"] < cv["settings"]["interval"]:
                    warnings.append(f"{name} coverage {stats['coverage']:.1%} is below its "
                                    f"{cv['settings']['interval']:.0%} nominal target")
                if stats.get("spearman") is None or stats["spearman"] <= .2:
                    warnings.append(f"{name} ranking is weak or unidentified (Spearman ≤ 0.2 or unavailable)")
    if len(schemes) < 3:
        warnings.append("Grouped checks are missing for at least one holdout scheme")
    rank = diag["structure"]["gls_whitened"]
    if rank["rank"] < rank["shape"][1]:
        warnings.append("The GLS design is rank deficient")
    variance = diag["variance"]
    sources = {k: variance[k]["fit_source"] for k in ("parent", "child")}
    if any("fallback" in v for v in sources.values()):
        warnings.append("At least one training variance uses a configured fallback")
    if variance["parent"]["df"] <= 3:
        warnings.append("At most three independent parent variance contrasts support this fit")
    return {"model": diag["model_class"], "prior": diag["selected_prior"], "observations": diag["campaign"]["observations"],
            "grouped_validation": schemes, "variances_pp2": variance["estimated_pp2"], "variance_sources": sources,
            "gls_rank": rank["rank"], "gls_columns": rank["shape"][1], "gls_condition": rank["condition_number"],
            "warnings": warnings}


def diversity(records):
    def min_l1(vectors):
        return min((sum(abs(a-b) for a, b in zip(x, y, strict=True))
                    for i, x in enumerate(vectors) for y in vectors[:i]), default=None)
    parents = [r for r in records if r["phase"] == "pretraining" and r["purpose"] == "exploration"]
    children = [r for r in records if r["phase"] == "sft" and r["purpose"] == "exploration"]
    maxima = Counter(digest(r["unrestricted_sampled_maximum"]) for r in records if "unrestricted_sampled_maximum" in r)
    return {"minimum_new_parent_p_l1": min_l1([r["p"] for r in parents]),
            "minimum_within_parent_q_l1": {p: min_l1([r["q"] for r in children if r["logical_parent"] == p])
                                            for p in sorted({r["logical_parent"] for r in children})},
            "thompson_draws_selected": sum(maxima.values()), "distinct_unrestricted_thompson_maxima": len(maxima),
            "repeated_unrestricted_thompson_maxima": sum(maxima.values()) - len(maxima)}


def commands(args, extension):
    prefix = shlex.join([sys.executable, "-m", "scripts.mixture_campaign"])
    campaign = shlex.quote(str(args.campaign))
    extension_path = shlex.quote(str(args.output / "extension.json"))
    ids = shlex.join([c["experiment_id"] for c in extension["children"]])
    verify = [sys.executable, "-m", "scripts.propose_mixture_batch", "verify"]
    for field in ("campaign", "model", "observations", "diagnostics", "output"):
        verify.extend(["--" + field, str(getattr(args, field))])
    return [shlex.join(verify) + " &&", f"  {prefix} append --campaign {campaign} --batch {extension_path}",
            f"{prefix} plan --campaign {campaign} --ids {ids}",
            f"{prefix} launch --campaign {campaign} --ids {ids} --submit"]


def report(args, extension, proposal):
    cost, surrogate = proposal["cost"], proposal["surrogate"]
    pp = lambda value: "–" if value is None else f"{value:.2f}"
    mix = lambda values: "/".join(format(v, ".12g") for v in values)
    lines = [f"# Adaptive round {extension['round']} · {extension['batch_id']}", "",
             f"Campaign `{extension['campaign_id']}` with {surrogate['observations']} compatible observations.",
             f"{cost['parents']} new pretrained parents and {cost['children']} SFT children. "
             f"Incremental compute **{cost['incremental_flops']:.4g} FLOPs**. "
             f"Each SFT model has a full training lineage of {cost['lineage_flops_per_child']:.4g} FLOPs.", "",
             f"Surrogate **{surrogate['model']} / {surrogate['prior']}**, "
             f"GLS rank {surrogate['gls_rank']}/{surrogate['gls_columns']}, "
             f"condition number {pp(surrogate['gls_condition'])}.",
             "Training variances in pp² are " + ", ".join(
                 f"{name} {value:.3g} ({surrogate['variance_sources'][name]})"
                 for name, value in surrogate["variances_pp2"].items()) + ".",
             f"Finite search at lattice denominator {proposal['search']['resolution']} generated "
             f"{proposal['candidate_counts']['joint']:,} joint and "
             f"{proposal['candidate_counts']['existing']:,} existing-parent candidates. Maxima are approximate.",
             f"Thompson selected {proposal['diversity']['thompson_draws_selected']} draws with "
             f"{proposal['diversity']['repeated_unrestricted_thompson_maxima']} repeated raw maxima.", ""]
    if proposal["verification_only"]:
        lines += ["**Isolated verification only.**", ""]
    for scheme, stats in surrogate["grouped_validation"].items():
        top = (stats.get("top_observed_region") or {}).get("observed_top_recall")
        lines.append(f"- {scheme} RMSE {stats['rmse_pp']:.2f} pp, coverage {stats['coverage']:.1%}, "
                     f"Spearman {pp(stats['spearman'])}, top-decile recall {pp(top)}.")
    lines += [f"- Review warning — {warning}." for warning in surrogate["warnings"]]
    timing = cost.get("timing")
    if timing:
        lines += ["", f"Historical job medians from this campaign imply {timing['job_slot_hours']:.2f} slot-hours, "
                  f"{timing['allocated_gpu_hours']:.2f} allocated GPU-hours and "
                  f"{timing['serial_phase_wave_hours']:.2f} h under serial phases at concurrency "
                  f"{timing['concurrency_assumption']}. Queue and failure time are excluded."]
    elif cost["parents"] or cost["children"]:
        lines += ["", "Measured durations are unavailable for at least one requested job phase."]
    if proposal["allocations"]:
        lines += ["", "| Exploration scope | Thompson selected/requested | Mean | Local |",
                  "|---|---:|---:|---:|"]
        for scope, allocation in proposal["allocations"].items():
            counts = " | ".join(f"{r['selected']}/{r['requested']}" for r in allocation.values())
            lines.append(f"| {scope} | {counts} |")
    confirmed = Counter(r["phase"] for r in proposal["records"]
                        if r["purpose"] == "confirmation" and r["repeat_of"])
    lines += ["", f"Confirmation selected {confirmed['pretraining']}/{proposal['budget']['parent_confirmations']} "
              f"fresh parent repetitions and {confirmed['sft']}/{proposal['budget']['sft_confirmations']} "
              "SFT repetitions on existing parents."]
    for item in proposal["shortfalls"]:
        lines.append(f"- Unfilled {item['scope']} slot ({item.get('method', 'confirmation')}) — {item['reason']}.")
    lines += ["", "## Proposed runs", "",
              "p order is FineWeb, FineMath, CodeParrot. q order is " + ", ".join(Q_SOURCES) + ".", "",
              "| Logical ID | Method / purpose | Parent | p | q | Population mean ± epistemic SD | Fresh-run SD | Conditional mean |",
              "|---|---|---|---|---|---:|---:|---:|"]
    for row in proposal["records"]:
        parent = row["physical_parent"] or "new"
        lines.append(f"| `{row['logical_id']}` | {row['method']} / {row['purpose']} | {parent} | "
                     f"{mix(row['p'])} | {mix(row['q'])} | "
                     f"{pp(row['population_mean_pp'])} ± {pp(row['population_epistemic_sd_pp'])} | "
                     f"{pp(row['fresh_run_sd_pp'])} | {pp(row.get('conditional_mean_pp'))} |")
    if extension["children"] and not proposal["verification_only"]:
        verify_cmd, append_cmd, plan_cmd, launch_cmd = commands(args, extension)
        lines += ["", "## After review", "", "```bash", verify_cmd, append_cmd, plan_cmd, "```", "",
                  "Review the plan before submitting the selected assignments.", "", "```bash", launch_cmd, "```"]
    return "\n".join(lines) + "\n"


def verify(args, campaign, model, data, identity, base):
    extension_path = args.output / "extension.json"
    extension = read_json(extension_path)
    meta = read_json(args.output / "proposal.json")
    require(meta["schema_version"] == 1 and meta["verification_only"] == args.verification_only
            and meta["extension_sha256"] == sha256(extension_path)
            and meta["model_id"] == model.model_id and meta["observation_identity"] == data.identity
            and meta["task_c_diagnostics_sha256"] == sha256(args.diagnostics),
            "Proposal artifacts, model or snapshot do not match")
    require(extension["data_id"] == campaign.state["freeze"]["data_id"], "Proposed frozen data ID changed")
    check_round(campaign, extension["batch_id"], extension["round"])
    require(extension["children"], "This proposal has no eligible experiments")
    require(not (campaign.children.keys() & {r["experiment_id"] for r in extension["children"]}),
            "A proposed child is already assigned")
    merge_batch(deepcopy(campaign.manifest), extension, campaign.state["recipe_id"], campaign.state["campaign_id"])
    reusable, _ = reusable_parents(campaign, data, model, base)
    proposed = {parent["parent_id"]: parent for parent in extension["parents"]}
    records = {row["logical_id"]: row for row in meta["records"]}
    expected_ids = set(proposed) | {child["experiment_id"] for child in extension["children"]}
    require(len(records) == len(meta["records"]) and records.keys() == expected_ids,
            "Proposal records disagree with extension assignments")
    for parent, assignment in proposed.items():
        row = records[parent]
        require(row["phase"] == "pretraining" and row["logical_parent"] == parent
                and row["physical_parent"] is None and row["p_id"] == assignment["p_id"]
                and row["p"] == assignment["p"] and row["repeat_of"] == assignment["repeat_of"]
                and any(c["parent_id"] == parent and c["q_id"] == row["q_id"] and c["q"] == row["q"]
                        for c in extension["children"]), "Proposal parent differs from the extension")
    for child in extension["children"]:
        parent = child["parent_id"]
        row = records[child["experiment_id"]]
        p = (proposed[parent] if parent in proposed else campaign.parents[parent])["p"]
        require(row["phase"] == "sft" and row["logical_parent"] == parent
                and row["p_id"] == child["p_id"] and row["p"] == p
                and row["q_id"] == child["q_id"] and row["q"] == child["q"]
                and row["repeat_of"] == child["repeat_of"], "Proposal child differs from the extension")
        if parent not in proposed:
            require(parent in reusable and reusable[parent] == row["physical_parent"],
                    "A reusable physical parent changed")
    return {"verified": extension["batch_id"], "campaign_state_advanced": identity != meta["campaign_state"],
            "completed_training_evidence": "unchanged"}


def write_new(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run(args):
    if args.action == "generate":
        require(not args.output.exists() or (args.output.is_dir() and not any(args.output.iterdir())),
                "Choose a new or empty output directory")
    campaign, model, data, diag, snapshot, identity, base = inputs(args)
    if args.action == "verify":
        print(json.dumps(verify(args, campaign, model, data, identity, base)))
        return
    settings = SearchSettings(**{k: getattr(args, k) for k in SearchSettings.__dataclass_fields__})
    budget = Budget(**{k: getattr(args, k) for k in Budget.__dataclass_fields__})
    reusable, unavailable = reusable_parents(campaign, data, model, base)
    batch_id = args.batch_id or f"adaptive-r{args.round:02}"
    planner = BatchPlanner(campaign, data, model, reusable, settings, budget, batch_id, args.round)
    extension, proposal = planner.plan(snapshot)
    require(campaign.state == read_json(campaign.state_path), "Campaign state changed during search. Review a new snapshot.")
    args.output.mkdir(parents=True, exist_ok=True)
    extension_path = args.output / "extension.json"
    write_new(extension_path, extension)
    proposal.update(schema_version=1, numpy_version=np.__version__, extension_sha256=sha256(extension_path),
                    model_id=model.model_id,
                    observation_identity=data.identity, campaign_state=identity, verification_only=args.verification_only,
                    task_c_diagnostics_sha256=sha256(args.diagnostics), surrogate=summarize_surrogate(diag),
                    diversity=diversity(proposal["records"]), verified_reusable_parents=reusable,
                    unavailable_parents=unavailable)
    write_new(args.output / "proposal.json", proposal)
    with (args.output / "report.md").open("x") as stream:
        stream.write(report(args, extension, proposal) + "\n")
    print(f"{batch_id}: {len(extension['parents'])} parents and {len(extension['children'])} SFT children -> {args.output}")


def main():
    cli = parser()
    try:
        run(cli.parse_args())
    except (ValueError, KeyError, TypeError, OSError, LinAlgError) as error:
        cli.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
