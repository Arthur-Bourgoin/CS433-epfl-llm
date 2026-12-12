"""Normalize comparable observations while preserving every attempt's evidence."""
import math
from statistics import mean

from nanochat.compute import TOTAL_BUDGET_FLOPS
from scripts.collect_results import exploration_summary
from scripts.experiment_checkpoints import read_json
from scripts.run_experiment import write_json
from .campaign import TERMINAL, checkpoint_ref
from .campaign_inputs import SUBSETS
from .design import P_SOURCES, Q_SOURCES


def runner_artifacts(campaign, attempt, *names):
    path = campaign.path / attempt["attempt_id"]
    return {name: str((path / name).relative_to(campaign.path)) for name in names if (path / name).is_file()}


def checkpoint_payload_retained(result):
    status = result.get("checkpoint_retention", {}).get("sft", {}).get("status")
    return {"retained": True, "deleted": False}.get(status)


def validation_settings_match(result, config, frozen, phases):
    evaluation = config["evaluation"]
    expected = {"sources": evaluation["loss_sources"],
                "source_fingerprints": {a: frozen.get("pretrain", {}).get(a) for a in evaluation["loss_sources"].values()},
                "requested_tokens": evaluation["loss_tokens_per_source"],
                "device_batch_size": evaluation["loss_device_batch_size"],
                "num_gpus": evaluation.get("loss_num_gpus", config["runtime"]["num_gpus"]),
                "context_length": config["architecture"]["context_length"],
                "tokenizer_fingerprints": frozen.get("tokenizer")}
    return all(result.get("domain_loss_settings", {}).get(phase) == expected
               for phase in phases if phase in result.get("domain_loss_settings", {}))


def training_errors(campaign, attempt, result):
    phase, aid = attempt["phase"], attempt["attempt_id"]
    if phase not in {"pretrain", "sft"} or not result:
        return ["missing_training_result"]
    dirpath = campaign.path / aid
    worker_path = dirpath / "campaign_worker.json"
    frozen = campaign.state["freeze"] or {}
    errors = []
    if not worker_path.is_file():
        errors.append("missing_worker_provenance")
    else:
        worker = read_json(worker_path)
        if worker.get("attempt_id") != aid or worker.get("data_id") != frozen.get("data_id"):
            errors.append("worker_data_identity_mismatch")
        if worker.get("source") != frozen.get("source") or worker.get("job_id") != attempt["job_id"]:
            errors.append("worker_code_or_job_mismatch")
    if result.get("experiment_id") != aid or result.get("mode") != phase:
        errors.append("runner_identity_mismatch")
    config = campaign.attempt_config(attempt)
    saved = result.get("provenance", {}).get("config", {})
    stage = "pretraining" if phase == "pretrain" else "sft"
    recipe = campaign.manifest["recipe"]
    for field in ("architecture", "seed", "evaluation", "mode", "experiment_id", "output_tag",
                  "keep_pretraining_checkpoint", "keep_sft_checkpoint"):
        if saved.get(field) != config.get(field):
            errors.append("config_mismatch_" + field)
    if saved.get("runtime", {}).get("num_gpus") != recipe["runtime"]["num_gpus"]:
        errors.append("training_world_mismatch")
    arch = recipe["architecture"]
    heads = arch["width"] // arch["head_dim"]
    if result.get("model_config") != {"n_layer": arch["depth"], "n_embd": arch["width"],
                                     "sequence_len": arch["context_length"], "window_pattern": arch["window_pattern"],
                                     "n_head": heads, "n_kv_head": heads, "vocab_size": 32768}:
        errors.append("actual_architecture_mismatch")
    if any(saved.get(stage, {}).get(k) != v for k, v in config[stage].items()):
        errors.append("training_recipe_mismatch")
    if result.get("tokenizer_fingerprints") != frozen.get("tokenizer"):
        errors.append("tokenizer_mismatch")
    if result.get("stages", {}).get(stage, {}).get("status") != "completed":
        errors.append("training_stage_incomplete")
    ledger = result.get("compute_ledger") or {}
    stages = ledger.get("stages", [])
    if [s.get("stage") for s in stages] != (["base_train"] if phase == "pretrain" else ["base_train", "sft"]):
        return errors + ["unexpected_ledger_stages"]
    last = stages[-1]
    if (last.get("step") != recipe[stage]["iterations"] or last.get("tokens") != recipe[stage]["planned_tokens"]
            or not math.isclose(last.get("flops", -1), recipe[stage]["planned_flops"], rel_tol=1e-12)):
        errors.append("training_horizon_or_flops_mismatch")
    if (not last.get("uid") or last.get("model_tag") != aid
            or not 0 < ledger.get("train_flops", -1) <= TOTAL_BUDGET_FLOPS):
        errors.append("lineage_mismatch")
    expected = {}
    if phase == "pretrain":
        expected = {"pretrain": {alias: frozen.get("pretrain", {}).get(alias)
                                 for alias, share in config[stage]["mixture"].items() if share > 0}}
    else:
        expected = {"sft": {alias: frozen.get("sft", {}).get(alias, {}).get("fingerprint")
                            for alias, share in config[stage]["mixture_proportions"].items() if share > 0}}
        if saved.get("checkpoint") != config.get("checkpoint"):
            errors.append("parent_config_mismatch")
        parent = next((a for a in campaign.state["attempts"] if a["attempt_id"] == attempt["parent_attempt_id"]), None)
        parent_record = campaign.result(parent) if parent else {}
        if (not parent or parent["phase"] != "pretrain" or parent["logical_id"] != campaign.children[attempt["logical_id"]]["parent_id"]
                or parent["slurm_state"] != "COMPLETED" or parent_record.get("status") != "completed"
                or stages[:-1] != parent_record.get("compute_ledger", {}).get("stages")
                or last.get("parent") != f"base:{attempt['parent_attempt_id']}:{recipe['pretraining']['iterations']}"):
            errors.append("parent_ledger_mismatch")
        elif training_errors(campaign, parent, parent_record):
            errors.append("parent_result_incompatible")
        reference = result.get("parent") or {}
        if any(reference.get(key) != value for key, value in config["checkpoint"].items()):
            errors.append("exact_parent_reference_mismatch")
    if last.get("data") != expected or any(None in values.values() for values in expected.values()):
        errors.append("dataset_fingerprints_mismatch")
    if not validation_settings_match(result, config, frozen, ("pretraining", "sft")):
        errors.append("domain_validation_settings_mismatch")
    return errors


def score_errors(campaign, scored_attempt, scored, train_attempt, training):
    aid = scored_attempt["attempt_id"]
    recipe = campaign.manifest["recipe"]
    frozen = campaign.state["freeze"] or {}
    errors = []
    if scored_attempt["slurm_state"] != "COMPLETED" or scored.get("status") != "completed":
        errors.append("evaluation_incomplete")
    if scored.get("experiment_id") != aid or scored.get("mode") != scored_attempt["phase"]:
        errors.append("scoring_attempt_identity_mismatch")
    if scored.get("compute_ledger") != training.get("compute_ledger"):
        errors.append("scoring_ledger_mismatch")
    if scored.get("tokenizer_fingerprints") != frozen.get("tokenizer"):
        errors.append("scoring_tokenizer_mismatch")
    if scored_attempt["phase"] == "eval":
        worker_path = campaign.path / aid / "campaign_worker.json"
        worker = read_json(worker_path) if worker_path.is_file() else {}
        if (worker.get("data_id") != frozen.get("data_id") or worker.get("source") != frozen.get("source")
                or worker.get("attempt_id") != aid or worker.get("job_id") != scored_attempt["job_id"]):
            errors.append("recovery_worker_identity_mismatch")
        ref = checkpoint_ref(train_attempt["attempt_id"], "sft", recipe["sft"]["iterations"])
        if any((scored.get("source_checkpoint") or {}).get(k) != v for k, v in ref.items()):
            errors.append("recovery_checkpoint_mismatch")
    expected = {"suite": recipe["evaluation"]["suite"], "batch_size": recipe["evaluation"]["batch_size"],
                "suite_fingerprints": frozen.get("benchmark_fingerprints")}
    if scored.get("benchmark_settings") != expected:
        errors.append("benchmark_settings_mismatch")
    if not validation_settings_match(scored, campaign.attempt_config(scored_attempt), frozen, ("pretraining", "sft")):
        errors.append("domain_validation_settings_mismatch")
    evaluation_file = campaign.path / aid / "evaluation.json"
    predictions = campaign.path / aid / "outputs.jsonl"
    if not evaluation_file.is_file() or not predictions.is_file() or not predictions.stat().st_size:
        return errors + ["missing_official_evaluation_artifacts"]
    with predictions.open() as stream:
        if sum(bool(line.strip()) for line in stream) != 638:
            errors.append("incomplete_official_prediction_file")
    evidence = read_json(evaluation_file)
    model = f"sft:{train_attempt['attempt_id']}:{recipe['sft']['iterations']}"
    if evidence.get("config") != recipe["official_benchmark"]["solver_config"] or evidence.get("model") != model or evidence.get("suite") != expected["suite"]:
        errors.append("official_solver_or_model_mismatch")
    summary = evidence.get("summary", {})
    subsets = {key.split("/")[-1]: val for key, val in summary.get("subsets", {}).items()}
    if {key: val["n"] for key, val in subsets.items()} != SUBSETS or summary.get("num_problems") != 638:
        errors.append("official_suite_counts_mismatch")
    scores = scored.get("benchmarks", {})
    official = {**{k: v["accuracy"] for k, v in subsets.items()}, "overall": summary.get("final_score")}
    if scores != official or any(type(scores.get(k)) not in (int, float) or not 0 <= scores[k] <= 1
                                 for k in ("overall", *SUBSETS)):
        errors.append("invalid_official_scores")
    if not evidence.get("budget", {}).get("within_budget"):
        errors.append("official_budget_failed")
    return errors


def exposure_flags(p, q, pre, sft, aliases):
    def positive_with(vector, names, report, key, value):
        return [name for name, share in zip(names, vector)
                if share > 0 and report.get("sources", {}).get(name, {}).get(key) == value]

    p_aliases = [aliases[n] for n in P_SOURCES]

    return {
        "missing_pretraining_exposure": not bool(pre),
        "missing_sft_exposure": not bool(sft),
        "pretraining_cropping_rate": pre.get("totals", {}).get("cropping_rate"),
        "sft_padding_fraction": 1 - sft["packing_efficiency"] if sft.get("packing_efficiency") is not None else None,
        "zero_realized_pretraining": positive_with(p, p_aliases, pre, "actual_input_proportion", 0),
        "zero_realized_sft_content": positive_with(q, Q_SOURCES, sft, "actual_content_proportion", 0),
        "zero_realized_sft_supervision": positive_with(q, Q_SOURCES, sft, "actual_supervised_proportion", 0),
        "missing_pretraining_sources": positive_with(p, p_aliases, pre, "actual_input_proportion", None),
        "missing_sft_sources": positive_with(q, Q_SOURCES, sft, "actual_content_proportion", None),
    }


def pilot_timing(campaign, valid, raw):
    if campaign.state["reduced"]:
        return None
    selected = campaign.selection("production-pilot")
    children = [valid[k] for k in selected if k in valid]
    if len(children) != len(selected) - 1:
        return None
    parents = {row["parent_attempt_id"] for row in children}
    parent_results = [raw[k] for k in parents]
    child_results = [raw[row["attempt_id"]] for row in children]
    stages = {}
    for label, rows in (("parent", parent_results), ("child", child_results)):
        stage_names = {name for row in rows for name in row.get("stages", {})}
        stages[label] = {name: mean(values) for name in sorted(stage_names)
                         if (values := [row["stages"][name]["wall_seconds"] for row in rows
                                        if "wall_seconds" in row.get("stages", {}).get(name, {})])}
    parent_wall = [r.get("runtime", {}).get("wall_seconds") for r in parent_results]
    child_wall = [r.get("runtime", {}).get("wall_seconds") for r in child_results]
    seconds = {"parents": len(parents), "children": len(children), "mean_stage_wall_seconds": stages}
    # A recovered child has a separate evaluator allocation. Keep stage measurements,
    # while requiring intact full runs for the simple whole-job projection.
    if all(v is not None for v in parent_wall + child_wall) and all(
            row["scoring_attempt_id"] == row["attempt_id"] for row in children):
        limit = campaign.concurrency
        seconds["sequential_wave_hours"] = {
            tranche: (math.ceil(len(campaign.parents) / limit) * mean(parent_wall) +
                      math.ceil(sum(c["tranche"] == "mandatory" or tranche == "all"
                                    for c in campaign.children.values()) / limit) * mean(child_wall)) / 3600
            for tranche in ("mandatory", "all")
        }
    return seconds


def observations(campaign):
    raw = {}
    exclusions = []
    valid = {}
    pilot = []
    used_stage_uids = set()
    attempts = {a["attempt_id"]: a for a in campaign.state["attempts"]}
    for aid, attempt in attempts.items():
        raw[aid] = campaign.result(attempt)
    for aid, attempt in attempts.items():
        phase = attempt["phase"]
        if phase == "pretrain":
            continue
        scored = raw[aid]
        if attempt["slurm_state"] not in TERMINAL:
            exclusions.append({"attempt_id": aid, "logical_id": attempt["logical_id"], "reasons": ["unfinished"]})
            continue
        training_id = attempt["training_attempt_id"]
        training_attempt, training = attempts[training_id], raw[training_id]
        logical = attempt["logical_id"]
        record = campaign.children[logical]
        reasons = training_errors(campaign, training_attempt, training)
        reasons += score_errors(campaign, attempt, scored, training_attempt, training) if scored else ["missing_result"]
        if logical in valid or any(row["logical_experiment_id"] == logical for row in pilot):
            reasons.append("duplicate_logical_attempt")
        stage_uid = ((training.get("compute_ledger") or {}).get("stages") or [{}])[-1].get("uid")
        if stage_uid in used_stage_uids:
            reasons.append("duplicate_training_stage_uid")
        if reasons:
            exclusions.append({"attempt_id": aid, "logical_id": logical, "reasons": reasons})
            continue
        parent = campaign.parents[record["parent_id"]]
        mixture = campaign.mixtures[record["q_id"]]
        batch_id, round_number = campaign.origins[logical]
        pre, sft = training.get("pretrain_exposure") or {}, training.get("sft_exposure") or {}
        observation = {
            "campaign_id": campaign.state["campaign_id"], "design_id": campaign.state["base_design_id"],
            "batch_id": batch_id, "round": round_number, "stage": 1 if round_number == 0 else 2,
            "logical_experiment_id": logical, "attempt_id": training_id, "scoring_attempt_id": aid,
            "parent_id": record["parent_id"], "parent_attempt_id": training_attempt["parent_attempt_id"],
            "parent_checkpoint": training.get("parent"), "p_id": parent["p_id"], "q_id": record["q_id"],
            "p": parent["p"], "q": record["q"], "kind": record["kind"], "repeat_of": record["repeat_of"],
            "repetition_index": record["repetition_index"], "anchor": mixture.get("anchor"),
            "stratum": mixture.get("stratum"), "tranche": record["tranche"], "seed": record["training_seed"],
            "data_id": campaign.state["freeze"]["data_id"], "recipe_id": campaign.state["recipe_id"],
            "scores_pp": {k: 100 * v for k, v in scored["benchmarks"].items()},
            "pretrain_exposure": pre or None, "sft_exposure": sft or None,
            "sft_calibration": training.get("sft_calibration"),
            "exposure_flags": exposure_flags(parent["p"], record["q"], pre, sft, campaign.settings["pretraining_aliases"]),
            "domain_losses": scored.get("validation_loss_by_stage"),
            "domain_loss_settings": scored.get("domain_loss_settings"),
            "dataset_fingerprints": training.get("data_fingerprints"),
            "tokenizer_fingerprints": training.get("tokenizer_fingerprints"),
            "benchmark_settings": scored.get("benchmark_settings"),
            "runtime": training.get("runtime"), "stages": training.get("stages"),
            "scoring_runtime": scored.get("runtime"), "scoring_stages": scored.get("stages"),
            "planned_compute": training.get("planned_compute"), "lineage_compute": training.get("lineage_compute"),
            "budget_report": scored.get("budget_report"), "compute_ledger": training["compute_ledger"],
            "checkpoint_retention": training.get("checkpoint_retention"), "checkpoint": training.get("checkpoint"),
            "checkpoint_payload_retained": checkpoint_payload_retained(training),
            "training_artifacts": runner_artifacts(campaign, training_attempt, "config.json", "results.json",
                                                 "checkpoint_meta.json", "commands.json", "provenance.json", "train.log"),
            "scoring_artifacts": runner_artifacts(campaign, attempt, "evaluation.json", "outputs.jsonl", "domain_losses.json"),
        }
        used_stage_uids.add(stage_uid)
        if campaign.state["reduced"]:
            pilot.append(observation)
            exclusions.append({"attempt_id": aid, "logical_id": logical, "reasons": ["reduced_horizon_pilot"]})
        else:
            valid[logical] = observation
    accounting = exploration_summary([r for r in raw.values() if r])
    accounting["failed_training_attempts_without_result"] = [
        aid for aid, record in raw.items() if not record and attempts[aid]["phase"] != "eval"
        and attempts[aid]["slurm_state"] in TERMINAL
    ]
    return {"schema_version": 1, "campaign_id": campaign.state["campaign_id"],
            "design_id": campaign.state["base_design_id"], "score_units": "percentage_points",
            "source_order": campaign.manifest["source_order"], "observations": list(valid.values()),
            "reduced_pilot_observations": pilot, "exclusions": exclusions,
            "production_pilot_timing": pilot_timing(campaign, valid, raw),
            "attempts": [{**a, "runner_status": raw[a["attempt_id"]].get("status"),
                          "lineage_compute": raw[a["attempt_id"]].get("lineage_compute")}
                         for a in attempts.values()], "exploration_compute": accounting}


def write_observations(campaign):
    from scripts.collect_results import collect
    from .design import ROOT

    # Keep the existing per-experiment CSVs and UID-based exploration totals.
    collect(ROOT / "experiments", ROOT / "results")
    record = observations(campaign)
    write_json(campaign.path / "observations.json", record)
    return record
