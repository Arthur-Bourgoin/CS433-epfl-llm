"""Validate and index Task B observations for statistical analysis."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.experiment_checkpoints import safe_name, sha256
from .campaign import DEFAULT_MANIFEST, DESIGN_SHA256, Campaign, TERMINAL, attempt_id, require, validate_settings
from .campaign_inputs import SUBSETS
from .design import digest
from .sampling import lattice_id, simplex, simplex_key


SCORES = ("overall", *SUBSETS)


@dataclass
class ObservationSet:
    rows: list
    exclusions: list
    identity: dict
    planned_children: dict

    @property
    def p(self):
        return np.asarray([row["p"] for row in self.rows], dtype=np.float64).reshape(-1, 3)

    @property
    def q(self):
        return np.asarray([row["q"] for row in self.rows], dtype=np.float64).reshape(-1, 6)

    @property
    def groups(self):
        return np.asarray([row["parent_attempt_id"] for row in self.rows], dtype=str)

    def scores(self, metric="overall"):
        return np.asarray([row["scores_pp"][metric] for row in self.rows], dtype=np.float64)

    @property
    def common_cells(self):
        return {(row["p_id"], row["q_id"]) for row in self.planned_children.values() if row["kind"] == "common"}


def physical_id(campaign, logical, value):
    safe_name(value)
    suffix = value.rsplit("-a", 1)[-1]
    require(suffix.isascii() and suffix.isdecimal() and int(suffix) > 0
            and attempt_id(campaign, logical, int(suffix)) == value,
            "Physical attempt ID disagrees with logical execution")


def check_row(row, manifest, attempts, parents, children, origins, *, registered_batches):
    campaign = manifest["campaign_id"]
    recipe = manifest["recipe"]
    require(row["campaign_id"] == campaign and row["design_id"] == manifest["design_id"],
            "Incompatible campaign or design")
    require(row["recipe_id"] == digest(recipe), "Incompatible recipe")
    safe_name(row["data_id"])
    round_no, stage = row["round"], row["stage"]
    require(type(round_no) is int and round_no >= 0 and type(stage) is int and stage == (1 if round_no == 0 else 2),
            "Inconsistent round/stage")
    safe_name(row["batch_id"])
    p, q = simplex(row["p"], 3), simplex(row["q"], 6)
    p_id, q_id = row["p_id"], row["q_id"]
    counts = tuple(int(value) for value in p_id.removeprefix("p-").split("-"))
    require(lattice_id(counts) == p_id and p == tuple(n / sum(counts) for n in counts),
            "Invalid pretraining mixture identity")
    require(q_id == "q-" + digest(simplex_key(q))[:20], "Invalid SFT mixture identity")
    require(type(row["seed"]) is int and row["seed"] == recipe["seed"], "Incompatible training seed")

    logical, parent = safe_name(row["logical_experiment_id"]), safe_name(row["parent_id"])
    kind, repeat, index = row["kind"], row["repeat_of"], row["repetition_index"]
    require(type(index) is int and (kind in {"common", "extra"} and index == 1 and repeat is None
            or kind == "repeat" and index > 1 and safe_name(repeat) != logical), "Invalid repetition declaration")
    require(row["tranche"] in {"mandatory", "optional"}, "Invalid tranche")
    require(all(row.get(key) is None or isinstance(row[key], str) for key in ("anchor", "stratum")),
            "Invalid mixture region labels")
    if parent in parents:
        expected = parents[parent]
        require(p_id == expected["p_id"] and p == tuple(expected["p"]), "Parent ID disagrees with mixture")
    if logical in children:
        expected = children[logical]
        require(all(row[key] == expected[key] for key in ("parent_id", "p_id", "q_id", "kind", "repeat_of",
                                                          "repetition_index", "tranche"))
                and q == tuple(expected["q"]) and (row["batch_id"], round_no) == origins[logical],
                "Observation differs from the accepted assignment")
    else:
        require(round_no > 0 and not registered_batches and row["batch_id"] != manifest["design_id"],
                "Unknown Stage 1 experiment or unregistered extension")

    aid, scoring, parent_aid = row["attempt_id"], row["scoring_attempt_id"], row["parent_attempt_id"]
    for execution, tag in ((logical, aid), (logical, scoring), (parent, parent_aid)):
        physical_id(campaign, execution, tag)
    trained, scored, pretrained = (attempts[tag] for tag in (aid, scoring, parent_aid))
    require(trained["phase"] == "sft" and trained["logical_id"] == logical
            and trained["training_attempt_id"] == aid and trained["parent_attempt_id"] == parent_aid
            and trained["slurm_state"] in TERMINAL and row["stages"]["sft"]["status"] == "completed",
            "SFT attempt is not a completed training execution")
    require(scored["phase"] == ("sft" if scoring == aid else "eval") and scored["logical_id"] == logical
            and scored["training_attempt_id"] == aid and scored["parent_attempt_id"] == parent_aid
            and scored["slurm_state"] == "COMPLETED" and scored["runner_status"] == "completed"
            and row["scoring_stages"]["official_evaluation"]["status"] == "completed",
            "Scoring attempt is incomplete or linked to different weights")
    require(pretrained["phase"] == "pretrain" and pretrained["logical_id"] == parent
            and pretrained["training_attempt_id"] == parent_aid
            and pretrained["slurm_state"] == "COMPLETED" and pretrained["runner_status"] == "completed",
            "Pretraining attempt is incomplete or incompatible")

    base_stage, sft_stage = row["compute_ledger"]["stages"]
    ref = row["parent_checkpoint"]
    for entry, name, tag, phase in ((base_stage, "base_train", parent_aid, "pretraining"),
                                    (sft_stage, "sft", aid, "sft")):
        require(entry["stage"] == name and entry["model_tag"] == tag
                and entry["step"] == recipe[phase]["iterations"]
                and entry["tokens"] == recipe[phase]["planned_tokens"]
                and math.isclose(entry["flops"], recipe[phase]["planned_flops"], rel_tol=1e-12),
                "Incompatible training horizon or stage")
        safe_name(entry["uid"])
    require(sft_stage["uid"] != base_stage["uid"], "Training stages share an execution UID")
    require(ref["experiment_id"] == ref["tag"] == parent_aid and ref["source"] == "base"
            and ref["step"] == base_stage["step"] and ref["stage_uids"] == [base_stage["uid"]]
            and ref["training_world_size"] == recipe["runtime"]["num_gpus"]
            and isinstance(ref["metadata_sha256"], str) and len(ref["metadata_sha256"]) == 64
            and all(c in "0123456789abcdef" for c in ref["metadata_sha256"])
            and sft_stage["parent"] == f"base:{parent_aid}:{ref['step']}", "Incompatible parent checkpoint")
    bench = row["benchmark_settings"]
    require(bench["suite"] == recipe["evaluation"]["suite"]
            and bench["batch_size"] == recipe["evaluation"]["batch_size"], "Incompatible benchmark")
    for hashes in (bench["suite_fingerprints"], row["tokenizer_fingerprints"]):
        require(isinstance(hashes, dict) and hashes and all(isinstance(h, str) and h for h in hashes.values()),
                "Missing tokenizer or benchmark provenance")
    scores = row["scores_pp"]
    require(all(type(scores[key]) in (float, int) and 0 <= scores[key] <= 100 for key in SCORES),
            "Invalid benchmark score (expected finite percentage points)")


def check_frozen_data(row, campaign):
    freeze = campaign.state["freeze"]
    aliases = campaign.settings["pretraining_aliases"]
    pre = {aliases[name]: freeze["pretrain"][aliases[name]] for name, weight in
           zip(campaign.manifest["source_order"]["pretraining"], row["p"]) if weight > 0}
    sft = {alias: freeze["sft"][alias]["fingerprint"] for alias, weight in
           zip(campaign.manifest["source_order"]["sft"], row["q"]) if weight > 0}
    base_stage, sft_stage = row["compute_ledger"]["stages"]
    require(row["data_id"] == freeze["data_id"] and row["tokenizer_fingerprints"] == freeze["tokenizer"]
            and row["benchmark_settings"]["suite_fingerprints"] == freeze["benchmark_fingerprints"]
            and base_stage["data"] == {"pretrain": pre} and sft_stage["data"] == {"sft": sft},
            "Data, tokenizer or benchmark fingerprints differ from the frozen state")


def load_observations(path, *, manifest_path=None, campaign_state=None, data_id=None):
    """Read schema v1; report per-row exclusions and infer or pin one frozen data build."""
    raw = Path(path).read_bytes()
    snapshot = json.loads(raw)
    campaign = None
    if campaign_state is None:
        manifest_raw = Path(manifest_path or DEFAULT_MANIFEST).read_bytes()
        manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
        require(manifest_sha == DESIGN_SHA256, "New Stage 1 designs require --campaign-state")
        manifest = json.loads(manifest_raw)
    else:
        campaign = Campaign(Path(campaign_state).parent)
        require(Path(campaign_state).resolve() == campaign.state_path and not campaign.state["reduced"]
                and campaign.state["freeze"], "Incompatible campaign state")
        manifest_sha = campaign.state["manifest"]["sha256"]
        approved = campaign.state.get("accepted_manifest_sha256", DESIGN_SHA256)
        require(manifest_sha == approved and (manifest_path is None or sha256(manifest_path) == approved),
                "Campaign state does not match the reviewed manifest")
        manifest = campaign.base_manifest
        require(campaign.state["campaign_id"] == manifest["campaign_id"]
                and campaign.state["base_design_id"] == manifest["design_id"]
                and campaign.state["recipe_id"] == digest(manifest["recipe"]),
                "Campaign state has a different campaign, design or recipe")
        validate_settings(campaign.settings, manifest)
    require(isinstance(snapshot, dict) and type(snapshot.get("schema_version")) is int and snapshot["schema_version"] == 1
            and snapshot.get("score_units") == "percentage_points", "Unsupported Task B schema or score units")
    require(snapshot.get("source_order") == manifest["source_order"], "Incompatible source order")
    require(snapshot.get("campaign_id") == manifest["campaign_id"]
            and snapshot.get("design_id") == manifest["design_id"],
            "Expected the production campaign and design; use --campaign-state for a new design")
    parents = {r["parent_id"]: r for r in manifest["parents"]}
    children = {r["experiment_id"]: r for r in manifest["children"]}
    origins = {key: (manifest["design_id"], 0) for key in children}
    if campaign is not None:
        frozen_data = campaign.state["freeze"]["data_id"]
        require(data_id is None or data_id == frozen_data, "Requested data ID differs from frozen state")
        data_id = frozen_data
        parents, children = campaign.parents, campaign.children
        origins = campaign.origins

    for key in ("observations", "attempts", "exclusions", "reduced_pilot_observations"):
        require(isinstance(snapshot.get(key), list), f"Invalid Task B list {key}")
    attempts = {safe_name(row["attempt_id"]): row for row in snapshot["attempts"]}
    require(len(attempts) == len(snapshot["attempts"]), "Duplicate physical ID in Task B attempt ledger")
    excluded = [{"source": "task_b", **entry} for entry in snapshot["exclusions"]]
    excluded += [{"source": "task_c", "attempt_id": row.get("attempt_id"), "reason": "reduced_horizon_pilot"}
                 for row in snapshot["reduced_pilot_observations"] if isinstance(row, dict)]

    eligible = []
    for position, row in enumerate(snapshot["observations"]):
        try:
            require(isinstance(row, dict), "Expected an observation object")
            check_row(row, manifest, attempts, parents, children, origins, registered_batches=campaign is not None)
            if campaign is not None:
                check_frozen_data(row, campaign)
            eligible.append(row)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            excluded.append({"source": "task_c", "row": position, "reason": str(error),
                             "attempt_id": row.get("attempt_id") if isinstance(row, dict) else None})

    identities = sorted({row["data_id"] for row in eligible})
    if data_id is not None:
        safe_name(data_id)
    elif len(identities) == 1:
        data_id = identities[0]
    elif len(identities) > 1:
        raise ValueError(f"Multiple frozen data identities {identities}; select one with --data-id or --campaign-state")
    rows = reconcile_rows(eligible, excluded, data_id, children)
    return ObservationSet(rows, excluded, {"snapshot_sha256": hashlib.sha256(raw).hexdigest(),
                          "campaign_id": manifest["campaign_id"], "design_id": manifest["design_id"],
                          "manifest_sha256": manifest_sha, "recipe_id": digest(manifest["recipe"]), "data_id": data_id,
                          "pretraining_scheduling_mode": manifest["recipe"]["pretraining"].get("scheduling_mode", "fetched"),
                          "pretraining_aliases": campaign.settings["pretraining_aliases"] if campaign else None,
                          "source_order": manifest["source_order"], "synthetic": snapshot.get("synthetic") is True}, children)


def reconcile_rows(eligible, excluded, data_id, children):
    def exclude(row, reason):
        excluded.append({"source": "task_c", "attempt_id": row["attempt_id"],
                         "scoring_attempt_id": row["scoring_attempt_id"], "reason": reason})

    by_training = defaultdict(list)
    for row in eligible:
        if row["data_id"] == data_id:
            by_training[row["attempt_id"]].append(row)
        else:
            exclude(row, "Incompatible data identity")
    unique = []
    for records in by_training.values():
        first = records[0]
        scores_by_evaluation = {}
        conflict = False
        for row in records:
            saved = scores_by_evaluation.setdefault(row["scoring_attempt_id"], row["scores_pp"])
            conflict |= saved != row["scores_pp"] or any(row[key] != first[key] for key in
                ("logical_experiment_id", "parent_id", "parent_attempt_id", "parent_checkpoint", "p", "q",
                 "compute_ledger", "stage", "batch_id", "seed", "kind", "repeat_of", "repetition_index"))
        if conflict:
            for row in records:
                exclude(row, "Conflicting records for the same training weights")
            continue
        selected = next((row for row in records if row["scoring_attempt_id"] == row["attempt_id"]), first)
        unique.append(selected)
        for row in records:
            if row is not selected:
                exclude(row, "Duplicate or repeated evaluation of the same training weights")

    def training_uids(row):
        return tuple(stage["uid"] for stage in row["compute_ledger"]["stages"])

    by_logical = {row["logical_experiment_id"]: row for row in unique}
    first_execution = {(row["parent_id"], row["q_id"]): row["experiment_id"]
                       for row in children.values() if row["repetition_index"] == 1}
    first_execution.update({(row["parent_id"], row["q_id"]): row["logical_experiment_id"]
                            for row in unique if row["repetition_index"] == 1})
    rules = {
        "logical execution": (lambda r: r["logical_experiment_id"], lambda r: r["attempt_id"]),
        "SFT ledger UID": (lambda r: training_uids(r)[1], lambda r: r["attempt_id"]),
        "parent ledger UID": (lambda r: training_uids(r)[0], lambda r: r["parent_attempt_id"]),
        "physical parent": (lambda r: r["parent_attempt_id"],
                            lambda r: digest([r["parent_id"], r["p_id"], r["p"], r["parent_checkpoint"]])),
        "logical parent": (lambda r: r["parent_id"], lambda r: r["parent_attempt_id"]),
        "p identity": (lambda r: r["p_id"], lambda r: tuple(r["p"])),
        "q identity": (lambda r: r["q_id"], lambda r: tuple(r["q"])),
        "repetition index": (lambda r: (r["parent_attempt_id"], r["q_id"], r["repetition_index"]),
                             lambda r: r["logical_experiment_id"]),
        "tokenizer/evaluation provenance": (lambda r: r["data_id"],
                              lambda r: digest([r["tokenizer_fingerprints"], r["benchmark_settings"]])),
    }
    bad = defaultdict(list)
    for label, (key, value) in rules.items():
        seen = defaultdict(set)
        for row in unique:
            seen[key(row)].add(value(row))
        for row in unique:
            if len(seen[key(row)]) > 1:
                bad[row["attempt_id"]].append(f"Conflicting {label}")
    for row in unique:
        if row["kind"] == "repeat":
            original = by_logical.get(row["repeat_of"]) or children.get(row["repeat_of"])
            expected = first_execution.get((row["parent_id"], row["q_id"]), row["repeat_of"])
            if expected != row["repeat_of"] or (original and (original["repetition_index"] != 1
                    or original["parent_id"] != row["parent_id"] or original["q_id"] != row["q_id"]
                    or original.get("parent_attempt_id", row["parent_attempt_id"]) != row["parent_attempt_id"])):
                bad[row["attempt_id"]].append("Repetition is incompatible with its original execution")
    for row in unique:
        if row["attempt_id"] in bad:
            exclude(row, "; ".join(bad[row["attempt_id"]]))
    return sorted((r for r in unique if r["attempt_id"] not in bad), key=lambda r: r["attempt_id"])
