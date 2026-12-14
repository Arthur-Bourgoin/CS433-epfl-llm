"""Build the Stage 1 manifest without training, evaluation or submission."""
from collections import Counter
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from .features import design_diagnostics
from .sampling import (Maximin, candidate_pool, count, lattice, lattice_id, repetition_point,
                       select_strata, simplex, simplex_key)


ROOT = Path(__file__).resolve().parents[1]
P_SOURCES = ("fineweb", "finemath", "codeparrot")
Q_SOURCES = ("gsm8k", "tinygsm", "metamathqa", "mbpp", "magicoder_filtered", "smoltalk_filtered")
SCHEMA_VERSION = 1
LOW = 0.02
HIGH = 0.50


def read_json(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reference_recipe(path, *, default_scheduling_mode=None):
    """Resolve a new recipe or reproduce the original shape of a frozen recipe."""
    from scripts.evaluate import OFFICIAL_CONFIG, SOLVER
    from scripts.run_experiment import plan

    original = read_json(ROOT / path)
    config = copy.deepcopy(original)
    pretraining = config["pretraining"]
    if default_scheduling_mode is not None:
        pretraining.setdefault("scheduling_mode", default_scheduling_mode)
    explicit_scheduling = "scheduling_mode" in pretraining
    recipe = plan(config)
    margin = Fraction("1.10")
    recipe = {key: recipe[key] for key in ("seed", "architecture", "pretraining", "sft", "runtime",
                                          "evaluation", "rl", "planned_compute")}
    recipe["official_benchmark"] = {"solver": SOLVER, "solver_config": OFFICIAL_CONFIG,
                                    "suite": recipe["evaluation"]["suite"],
                                    "batch_size": recipe["evaluation"]["batch_size"], "num_gpus": 1}
    recipe["pretraining"].pop("mixture")
    if not explicit_scheduling:
        # The accepted campaign hashes the exact historical recipe shape.
        recipe["pretraining"].pop("scheduling_mode")
    recipe["sft"].pop("mixture")
    steps = recipe["sft"]["iterations"]
    batch = recipe["sft"]["batch_size"]
    context = recipe["architecture"]["context_length"]
    recipe["sft"].update(pool_margin=float(margin), repeat_to_iterations=True,
                         mixture_mode="requested_content_token_proportions",
                         candidate_pool_target_tokens=math.ceil(margin * steps * batch * (context + 1)))
    recipe["reference_config"] = {"path": path, "sha256": digest(original)}
    pretraining_builds = read_json(ROOT / original["data_config"])["pretrain"]
    recipe["reference_data_builds"] = {
        "pretraining": {s: pretraining_builds[s] for s in P_SOURCES},
        "sft": {s: spec for file in ("sft_full", "sft_filtered")
                for s, spec in read_json(ROOT / f"configs/data/{file}.json")["sft"].items() if s in Q_SOURCES},
    }
    return recipe


def campaign_recipe(config, *, default_scheduling_mode=None):
    """Resolve the reference recipe and bind the selected catalog builds, if specified."""
    data_config = config.get("pretraining_data_config")
    recipe = reference_recipe(config["reference_config"], default_scheduling_mode=default_scheduling_mode)
    if data_config:
        builds = read_json(ROOT / data_config)["pretrain"]
        aliases = {spec["registry"]: alias for alias, spec in builds.items()}
        if len(builds) != len(P_SOURCES) or set(aliases) != set(P_SOURCES):
            raise ValueError("Expected exactly one build of each approved pretraining registry")
        if recipe["pretraining"].get("scheduling_mode") != "capped_crop_compensated":
            raise ValueError("The new campaign requires explicit capped_crop_compensated scheduling")
        recipe["pretraining_aliases"] = aliases
        recipe["reference_data_builds"]["pretraining"] = {name: builds[aliases[name]] for name in P_SOURCES}
    return recipe


def source_masses(context, pretraining_counts=None):
    """Reuse saved SFT summaries and verify existing local caches when present."""
    from scripts.compute_sft_token_masses import load_cached_token_masses

    base = Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache/nanochat")
    cache = base / "cache/sft_token_masses"
    sft = {}
    for file in ("sft_token_masses.json", "sft_filtered_token_masses.json"):
        relative = f"results/sft/{file}"
        for entry in read_json(ROOT / relative):
            identity = entry["identity"]
            source = identity["source"]
            if source not in Q_SOURCES or identity["context_length"] != context:
                continue
            mass = count(entry["summary"]["total_content_tokens"], f"{source} content tokens", 1)
            saved_cache = cache / Path(entry["cache_path"]).name
            row = {"content_tokens": mass, "summary_file": relative, "identity": identity,
                   "status": "summary_only"}
            if saved_cache.is_file():
                try:
                    metadata, lengths, _ = load_cached_token_masses(source, context, cache)
                    if metadata["identity"] != identity or int(lengths.sum()) != mass:
                        raise ValueError(f"{source} local cache disagrees with {relative}")
                    row["status"] = "local_cache_verified"
                except (OSError, EOFError, ValueError, RuntimeError, BadZipFile, KeyError) as error:
                    row.update(status="local_cache_unverified", local_cache_issue=str(error))
            sft[source] = row
    if len({row["identity"]["tokenizer_sha256"] for row in sft.values()}) > 1:
        raise ValueError("SFT mass summaries use different tokenizers")
    for source in Q_SOURCES:
        sft.setdefault(source, {"content_tokens": None, "status": "missing"})
    builds = {}
    counts = pretraining_counts or {}
    if set(counts) - set(P_SOURCES):
        raise ValueError("Unknown source in pretraining_token_masses")
    for source in P_SOURCES:
        path = base / "data" / source / "manifest.json"
        capacity = counts.get(source)
        if capacity is not None:
            count(capacity, f"{source} prepared token capacity", 1)
        builds[source] = {
            "content_tokens": capacity,
            "status": "provided_in_config" if capacity is not None else "missing",
            "local_manifest_fingerprint": read_json(path).get("fingerprint") if path.is_file() else None,
        }
    return {"pretraining": builds, "sft": sft}


def parents_for(config, recipe, masses):
    resolution = config["pretraining_resolution"]
    points = lattice(resolution)
    repeats = Counter(repetition_point(q, resolution) for q in config["pretraining_repetition_points"])
    parents = []
    for point in points:
        key = lattice_id(point)
        q = [x / resolution for x in point]
        first = f"{config['campaign_id']}-P-{key[2:]}-r01"
        exposure = {}
        for source, share in zip(P_SOURCES, q):
            demand = recipe["pretraining"]["planned_tokens"] * share
            capacity = masses["pretraining"][source]["content_tokens"]
            exposure[source] = {"nominal_token_demand": demand, "prepared_content_tokens": capacity,
                                "nominal_passes": demand / capacity if capacity else None,
                                "risk": ("inactive" if not share else "capacity_unknown" if capacity is None
                                         else "nominal_demand_exceeds_capacity" if demand > capacity
                                         else "nominal_demand_within_capacity")}
        for index in range(1, 2 + repeats[point]):
            parents.append({"parent_id": f"{config['campaign_id']}-P-{key[2:]}-r{index:02}",
                            "p_id": key, "p": q, "lattice_counts": list(point), "tranche": "mandatory",
                            "repetition_index": index, "repeat_of": first if index > 1 else None,
                            "training_seed": recipe["seed"], "pure_source": sum(x > 0 for x in point) == 1,
                            "exposure": exposure})
    return parents


def mixtures_for(config, recipe, masses, parents, rng):
    n_common = count(config["common_count"], "common_count", 1)
    n_extra = len(parents) * count(config["extra_per_parent"], "extra_per_parent")
    anchors = {}
    for row in config["anchors"]:
        if row["name"] in anchors:
            raise ValueError(f"Duplicate anchor name {row['name']}")
        anchors[row["name"]] = simplex(row["q"], len(Q_SOURCES))
    if len(anchors) > n_common or len({simplex_key(q) for q in anchors.values()}) != len(anchors):
        raise ValueError("Anchors must be distinct and fit within common_count")
    if set(config["repeat_common_anchors"]) - anchors.keys():
        raise ValueError("Repeat anchors must identify common anchors")
    candidates, candidate_counts = candidate_pool(Q_SOURCES, anchors.values(), config["sampling"], rng)
    selector = Maximin(candidates)
    for index in range(len(anchors)):
        selector.add(index)
    picked = [(index, "anchor", "common", name) for index, name in enumerate(anchors)]
    picked += [(index, stratum, "common", None) for index, stratum in
               select_strata(selector, Q_SOURCES, config["common_strata"], n_common - len(anchors))]
    picked += [(index, stratum, "extra", None) for index, stratum in
               select_strata(selector, Q_SOURCES, config["extra_strata"], n_extra)]
    rows = []
    for index, stratum, kind, anchor in picked:
        q = candidates[index].tolist()
        key = simplex_key(q)
        exposure = {}
        for source, share in zip(Q_SOURCES, q):
            mass = masses["sft"][source]["content_tokens"]
            exposure[source] = {
                "requested_proportion": share,
                "nominal_equivalent_passes": share * recipe["sft"]["planned_tokens"] / mass if mass else None,
                "candidate_pool_weight": share * recipe["sft"]["candidate_pool_target_tokens"] / mass if mass else None,
            }
        rows.append({"q_id": "q-" + digest(key)[:20], "q_identity": list(key), "q": q, "kind": kind,
                     "stratum": stratum, "anchor": anchor, "exposure": exposure})
    if len({row["q_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate SFT mixture ID")
    return rows, candidate_counts


def children_for(parents, mixtures, config, seed, rng):
    common = [row for row in mixtures if row["kind"] == "common"]
    extras = [row for row in mixtures if row["kind"] == "extra"]
    by_anchor = {row["anchor"]: row for row in common if row["anchor"]}
    mandatory = count(config["mandatory_extra_per_parent"], "mandatory_extra_per_parent")
    extra_count = config["extra_per_parent"]
    if mandatory > extra_count:
        raise ValueError("mandatory_extra_per_parent exceeds extra_per_parent")
    shuffled = rng.permutation(len(extras)).reshape(extra_count, len(parents))
    children = []
    for index, parent in enumerate(parents):
        parent_id = parent["parent_id"]

        def child(row, kind, tranche, repeat_index=1, slot=None):
            reference = f"{parent_id}-{row['q_id']}-r01"
            children.append({"experiment_id": f"{parent_id}-{row['q_id']}-r{repeat_index:02}",
                             "parent_id": parent_id, "p_id": parent["p_id"],
                             "q_id": row["q_id"], "q": row["q"], "kind": kind, "tranche": tranche,
                             "training_seed": seed, "repeat_of": reference if repeat_index > 1 else None,
                             "repetition_index": repeat_index, "extra_slot": slot})

        for row in common:
            child(row, "common", "mandatory")
        for slot, extra in enumerate(shuffled[:, index], start=1):
            child(extras[extra], "extra", "mandatory" if slot <= mandatory else "optional", slot=slot)
        repetitions = Counter()
        for name in config["repeat_common_anchors"]:
            repetitions[name] += 1
            child(by_anchor[name], "repeat", "mandatory", 1 + repetitions[name])
    return children


def build_design(config, recipe, masses):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", config["campaign_id"]):
        raise ValueError("campaign_id must be a filesystem-safe identifier")
    seed = count(config["design_seed"], "design_seed")
    sampling_rng, assignment_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    parents = parents_for(config, recipe, masses)
    mixtures, candidate_counts = mixtures_for(config, recipe, masses, parents, sampling_rng)
    children = children_for(parents, mixtures, config, recipe["seed"], assignment_rng)
    manifest = {"schema_version": SCHEMA_VERSION, "campaign_id": config["campaign_id"], "stage": 1,
                "design_seed": seed, "numpy_version": np.__version__, "config": config,
                "source_order": {"pretraining": list(P_SOURCES), "sft": list(Q_SOURCES)},
                "recipe": recipe, "source_masses": masses, "candidate_counts": candidate_counts,
                "parents": parents, "sft_mixtures": mixtures, "children": children}
    # Hash the design inputs and assignments, independently of local data/cache presence.
    meaning = {"schema_version": SCHEMA_VERSION, "config": config, "recipe": recipe,
               "parents": [p["parent_id"] for p in parents],
               "children": children}
    manifest["design_id"] = "stage1-" + digest(meaning)[:20]
    return manifest


def design_analysis(manifest):
    p_by_id = {row["parent_id"]: row["p"] for row in manifest["parents"]}
    children = manifest["children"]

    def inspect(rows, models=("linear", "separable", "joint")):
        return design_diagnostics([p_by_id[row["parent_id"]] for row in rows],
                                  [row["q"] for row in rows], models)

    mandatory = [row for row in children if row["tranche"] == "mandatory"]
    designs = {
        "common_only": inspect([row for row in children if row["kind"] == "common"]),
        "mandatory": inspect(mandatory),
        "full": inspect(children),
    }
    sensitivity = []
    for n in range(manifest["config"]["extra_per_parent"] + 1):
        selected = [row for row in children if row["kind"] != "extra" or row["extra_slot"] <= n]
        metric = inspect(selected, ("joint",))["joint"]
        sensitivity.append({"extra_per_parent": n, "children": len(selected),
                            "rank": metric["raw"]["rank"], "scaled_condition": metric["scaled"]["condition_number"]})
    dropout = {}
    for parent_id in p_by_id:
        rows = [row for row in mandatory if row["parent_id"] != parent_id]
        metric = inspect(rows, ("joint",))["joint"]
        dropout[parent_id] = {"rank": metric["raw"]["rank"], "scaled_condition": metric["scaled"]["condition_number"]}
    return {"design_id": manifest["design_id"], "matrices": designs,
            "mandatory_sensitivity": sensitivity, "mandatory_parent_dropout": dropout}


def costs(manifest, n_children):
    scenario = manifest["config"]["runtime_scenarios"]
    jobs = count(scenario["concurrent_jobs"], "concurrent_jobs", 1)
    parent_minutes = scenario["pretraining_minutes"]
    child_minutes = {label: scenario[f"{label}_sft_evaluation_minutes"] for label in ("optimistic", "measured")}
    for minutes in (parent_minutes, *child_minutes.values()):
        if not math.isfinite(minutes) or minutes <= 0:
            raise ValueError("Job duration estimates must be finite and positive")
    n_parents = len(manifest["parents"])
    recipe = manifest["recipe"]
    parent_waves, child_waves = math.ceil(n_parents / jobs), math.ceil(n_children / jobs)
    return {
        "training_flops": n_parents * recipe["pretraining"]["planned_flops"] + n_children * recipe["sft"]["planned_flops"],
        "parent_waves": parent_waves, "child_waves": child_waves,
        "wave_wall_minutes": {k: parent_waves * parent_minutes + child_waves * v for k, v in child_minutes.items()},
        "occupied_slot_hours": {k: (n_parents * parent_minutes + n_children * v) / 60 for k, v in child_minutes.items()},
    }
