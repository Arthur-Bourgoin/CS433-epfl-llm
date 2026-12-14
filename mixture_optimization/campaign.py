"""Frozen campaign inputs, runner configurations, and a bounded Slurm queue."""
from collections import Counter
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

from filelock import FileLock

from scripts.experiment_checkpoints import load_completed, read_json, safe_name, sha256
from scripts.run_experiment import write_json
from .design import P_SOURCES, Q_SOURCES, ROOT, campaign_recipe, digest, reference_recipe
from .sampling import lattice_id, simplex, simplex_key


DESIGN_ID = "stage1-7f42caebd263fbb02c53"
DESIGN_SHA256 = "74208ef213c021e834da1227dde178af6753d84b0429e5b3c8d1d5920ff1d305"
DEFAULT_MANIFEST = ROOT / "results/mixture_optimization/stage1/manifest.json"
DEFAULT_SETTINGS = ROOT / "configs/mixtures/stage1_campaign.json"
DEFAULT_CAMPAIGN = ROOT / "experiments/campaign_joint_mixture"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
            "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "RECONCILED"}
KINDS = {"common", "extra", "repeat"}


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, field):
    result = {safe_name(row[field]): row for row in rows}
    require(len(result) == len(rows), f"Duplicate {field} in manifest")
    return result


def save_snapshot(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def design_identity(manifest):
    fields = ("schema_version", "config", "recipe", "children")
    content = {field: manifest[field] for field in fields}
    content["parents"] = [p["parent_id"] for p in manifest["parents"]]
    return "stage1-" + digest(content)[:20]


def validate_manifest(manifest, *, strict=False):
    require(manifest["schema_version"] == 1, "Unsupported design schema")
    require(manifest["source_order"] == {"pretraining": list(P_SOURCES), "sft": list(Q_SOURCES)},
            "Unexpected source order")
    safe_name(manifest["campaign_id"])
    safe_name(manifest["design_id"])
    seed = manifest["recipe"]["seed"]
    parents = index(manifest["parents"], "parent_id")
    qs = index(manifest["sft_mixtures"], "q_id")
    children = index(manifest["children"], "experiment_id")
    require(parents and children and not parents.keys() & children.keys(), "Empty or conflicting design IDs")
    seen_p, seen_q = set(), set()
    for pid, row in parents.items():
        p = simplex(row["p"], 3)
        counts = row["lattice_counts"]
        key = lattice_id(counts)
        r = row["repetition_index"]
        require(key == row["p_id"] and p == tuple(n / sum(counts) for n in counts), f"Invalid lattice identity {pid}")
        require(type(r) is int and r >= 1 and (key, r) not in seen_p, f"Duplicate parent execution {pid}")
        seen_p.add((key, r))
        original = parents.get(row["repeat_of"])
        require((r == 1 and row["repeat_of"] is None) or
                (r > 1 and original and original["p_id"] == key and original["repetition_index"] == 1),
                f"Invalid parent repetition {pid}")
        require(row["training_seed"] == seed and row["tranche"] == "mandatory", f"Invalid parent protocol {pid}")
    for qid, row in qs.items():
        key = simplex_key(simplex(row["q"], 6))
        require(qid == "q-" + digest(key)[:20] and list(key) == row["q_identity"],
                f"Invalid SFT mixture identity {qid}")
        require(row["kind"] in {"common", "extra"}, f"Invalid SFT mixture kind {qid}")
    for cid, row in children.items():
        parent = parents.get(row["parent_id"])
        mixture = qs.get(row["q_id"])
        r = row["repetition_index"]
        pair = (row["parent_id"], row["q_id"], r)
        require(parent and mixture and parent["p_id"] == row["p_id"], f"Missing or incompatible parent/mixture {cid}")
        require(simplex(row["q"], 6) == tuple(mixture["q"]), f"Child changed its requested mixture {cid}")
        require(type(r) is int and r >= 1 and pair not in seen_q, f"Duplicate child execution {cid}")
        seen_q.add(pair)
        kind, tranche = row["kind"], row["tranche"]
        require(kind in KINDS and tranche in {"mandatory", "optional"} and row["training_seed"] == seed,
                f"Invalid child protocol {cid}")
        original = children.get(row["repeat_of"])
        require((kind != "repeat" and r == 1 and row["repeat_of"] is None and kind == mixture["kind"]) or
                (kind == "repeat" and r > 1 and original and original["repetition_index"] == 1
                 and original["q_id"] == row["q_id"] and original["parent_id"] == row["parent_id"]),
                f"Invalid child repetition {cid}")
    if strict:
        require(manifest["stage"] == 1 and manifest["design_id"] == design_identity(manifest),
                "This command requires the accepted Stage 1 design")
        cfg = manifest["config"]
        require(len(parents) == 24 and len({p["p_id"] for p in parents.values()}) == 21,
                "Unexpected parent counts")
        require(Counter(q["kind"] for q in qs.values()) == {"common": 20, "extra": 240},
                "Unexpected distinct SFT counts")
        require(len({c["q_id"] for c in children.values() if c["kind"] == "extra"}) == 240,
                "Repeated extra mixture in initial design")
        for parent_id in parents:
            rows = [c for c in children.values() if c["parent_id"] == parent_id]
            require(Counter(c["kind"] for c in rows) == {"common": 20, "extra": 10, "repeat": 2},
                    f"Unexpected child counts for {parent_id}")
            require({c["extra_slot"] for c in rows if c["kind"] == "extra"} == set(range(1, 11)),
                    f"Invalid extra slots for {parent_id}")
            for row in rows:
                mandatory = row["kind"] != "extra" or row["extra_slot"] <= cfg["mandatory_extra_per_parent"]
                require(row["tranche"] == ("mandatory" if mandatory else "optional"),
                        f"Invalid Stage 1 tranche {row['experiment_id']}")
    return parents, children, qs


def pilot_selection(manifest, *, reduced):
    parents, children, mixtures = validate_manifest(manifest)
    if reduced:
        parent_id = next(p["parent_id"] for p in parents.values()
                         if p["p_id"] == "p-3-1-1" and p["repeat_of"] is None)
        chosen = []
    else:
        extreme = next(c for c in children.values() if c["q"][3] == 1 and c["tranche"] == "mandatory")
        parent_id, chosen = extreme["parent_id"], [extreme["experiment_id"]]
    anchors = {"without_gsm8k_mbpp", "low_gsm8k_mbpp"}
    chosen += [c["experiment_id"] for c in children.values() if c["parent_id"] == parent_id
               and c["kind"] == "common" and mixtures[c["q_id"]]["anchor"] in anchors]
    require(len(chosen) == (2 if reduced else 3), "Pilot anchors are missing")
    return [parent_id, *chosen]


def smoke_manifest(manifest):
    selected = set(pilot_selection(manifest, reduced=True))
    reduced = copy.deepcopy(manifest)
    reduced["campaign_id"] += "_smoke"
    reduced["parents"] = [p for p in reduced["parents"] if p["parent_id"] in selected]
    reduced["children"] = [c for c in reduced["children"] if c["experiment_id"] in selected]
    qids = {c["q_id"] for c in reduced["children"]}
    reduced["sft_mixtures"] = [q for q in reduced["sft_mixtures"] if q["q_id"] in qids]
    recipe = reduced["recipe"]
    for phase in ("pretraining", "sft"):
        stage = recipe[phase]
        stage.update(iterations=4, planned_tokens=4 * stage["batch_tokens"])
        stage["planned_flops"] = stage["planned_tokens"] * recipe["planned_compute"]["flops_per_token"]
    recipe["pretraining"]["optimization"]["warmup_steps"] = 1
    recipe["sft"]["candidate_pool_target_tokens"] = 2309120
    total = sum(recipe[k]["planned_flops"] for k in ("pretraining", "sft"))
    recipe["planned_compute"].update(total_flops=total, additional_training_flops=total)
    reduced["design_id"] = "smoke-" + digest(reduced)[:20]
    return reduced


def operational_settings(settings):
    settings = copy.deepcopy(settings)
    for key in ("min_initial_free_gib", "min_runtime_free_gib", "min_smoke_free_gib"):
        settings.pop(key, None)
    settings.setdefault("sft_top_k", 20)
    defaults = {"checkpoint_gib": 2.25, "failed_attempt_reserve": 10, "working_reserve_gib": 60}
    settings["storage"] = {**defaults, **settings.get("storage", {})}
    return settings


def validate_settings(settings, manifest):
    aliases = settings["pretraining_aliases"]
    require(set(aliases) == set(P_SOURCES) and len(set(aliases.values())) == 3, "Invalid pretraining alias mapping")
    for alias in aliases.values():
        safe_name(alias)
    if "pretraining_aliases" in manifest["recipe"]:
        require(aliases == manifest["recipe"]["pretraining_aliases"],
                "Campaign aliases differ from the approved design")
    resources = settings["slurm"]
    require(resources["gpus"] == manifest["recipe"]["runtime"]["num_gpus"] == 8,
            "The reviewed recipe requires eight GPUs/ranks")
    for field in ("concurrency", "cpus", "poll_seconds"):
        require(type(resources[field]) is int and resources[field] > 0, f"Invalid slurm.{field}")
    keep = settings["sft_top_k"]
    require(keep is None or type(keep) is int and keep >= 0, "sft_top_k requires a nonnegative integer or null")
    storage = settings["storage"]
    for field in ("checkpoint_gib", "working_reserve_gib"):
        value = storage[field]
        require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"Invalid storage.{field}")
    value = storage["failed_attempt_reserve"]
    require(type(value) is int and value >= 0, "Invalid storage.failed_attempt_reserve")


def attempt_id(campaign_id, logical_id, ordinal):
    return f"{campaign_id}-{digest(logical_id)[:20]}-a{ordinal:02}"


def checkpoint_ref(attempt, source, step):
    return {"experiment_id": attempt, "source": source, "tag": attempt, "step": step}


def runner_config(recipe, settings, row, phase, aid, *, parent_attempt=None, training_attempt=None):
    config = {k: copy.deepcopy(recipe[k]) for k in ("architecture", "seed", "evaluation", "runtime", "rl")}
    config.update(experiment_id=aid, mode=phase, keep_pretraining_checkpoint=True, keep_sft_checkpoint=True)
    resources = settings["slurm"]
    config["runtime"].update(partition=resources["partition"], num_gpus=resources["gpus"],
                             time_limit=resources["parent_time"] if phase == "pretrain" else resources["child_time"])
    aliases = settings["pretraining_aliases"]
    config["evaluation"]["loss_sources"] = {key: aliases[value] for key, value in
                                            config["evaluation"]["loss_sources"].items()}
    if phase == "pretrain":
        config["output_tag"] = aid
        config["pretraining"] = copy.deepcopy(recipe["pretraining"])
        config["pretraining"].update(mixture=dict(zip((aliases[s] for s in P_SOURCES), row["p"])), save_every=-1)
    elif phase == "sft":
        config["output_tag"] = aid
        config["checkpoint"] = checkpoint_ref(parent_attempt, "base", recipe["pretraining"]["iterations"])
        config["sft"] = copy.deepcopy(recipe["sft"])
        config["sft"].update(mixture_proportions=dict(zip(Q_SOURCES, row["q"])), save_every=-1)
    else:
        config["checkpoint"] = checkpoint_ref(training_attempt, "sft", recipe["sft"]["iterations"])
    return config


class Campaign:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.lock = FileLock(str(self.path / ".campaign.lock"))
        self.state_path = self.path / "campaign.json"
        self.state = read_json(self.state_path)
        require(self.state["schema_version"] == 1, "Unsupported campaign state schema")
        self.base_manifest = self.read_snapshot(self.state["manifest"])
        self.settings = operational_settings(self.state["settings"])
        self.manifest = copy.deepcopy(self.base_manifest)
        self.origins = {row["experiment_id"]: (self.base_manifest["design_id"], 0)
                        for row in self.manifest["children"]}
        for spec in self.state["extensions"]:
            batch = self.read_snapshot(spec)
            require(self.state["freeze"] and batch["data_id"] == self.state["freeze"]["data_id"],
                    "Extension frozen data identity changed")
            merge_batch(self.manifest, batch, self.state["recipe_id"], self.state["campaign_id"])
            self.origins.update({c["experiment_id"]: (batch["batch_id"], batch["round"]) for c in batch["children"]})
        self.parents, self.children, self.mixtures = validate_manifest(self.manifest)

    def read_snapshot(self, spec):
        path = self.path / spec["path"]
        require(sha256(path) == spec["sha256"], f"Changed snapshot {path}")
        return read_json(path)

    def save(self):
        write_json(self.state_path, self.state)

    @property
    def concurrency(self):
        return self.state.get("operational_concurrency", self.settings["slurm"]["concurrency"])

    def set_concurrency(self, limit):
        """Persist a scheduling-only change while the caller holds the campaign lock."""
        require(type(limit) is int and limit > 0, "Concurrency must be a positive integer")
        previous = self.concurrency
        self.state["operational_concurrency"] = limit
        if previous != limit:
            self.state["last_concurrency_change"] = {"previous": previous, "limit": limit, "at": now()}
        self.save()
        return previous

    def template(self, logical):
        phase = "pretrain" if logical in self.parents else "sft"
        aid = attempt_id(self.state["campaign_id"], logical, 1)
        if phase == "pretrain":
            return runner_config(self.manifest["recipe"], self.settings, self.parents[logical], phase, aid)
        row = self.children[logical]
        parent = attempt_id(self.state["campaign_id"], row["parent_id"], 1)
        return runner_config(self.manifest["recipe"], self.settings, row, phase, aid, parent_attempt=parent)

    def write_templates(self):
        for name, ids in (("parents", self.parents), ("children", self.children)):
            directory = self.path / "templates" / name
            directory.mkdir(parents=True, exist_ok=True)
            for logical in ids:
                path = directory / f"{logical}.json"
                config = self.template(logical)
                if path.exists():
                    require(read_json(path) == config, f"Refusing to overwrite template {path}")
                else:
                    write_json(path, config)

    def attempt_config(self, attempt):
        path = self.path / attempt["attempt_id"] / "config.json"
        require(sha256(path) == attempt["config_sha256"], f"Changed attempt config {path}")
        return read_json(path)

    def result(self, attempt):
        path = self.path / attempt["attempt_id"] / "results.json"
        return read_json(path) if path.is_file() else {}

    def add_request(self, ids):
        for logical in ids:
            parent = self.children.get(logical, {}).get("parent_id")
            if parent:
                self.state["requests"].setdefault(parent, "train")
            self.state["requests"].setdefault(logical, "train")

    def selection(self, tranche=None, ids=()):
        if ids:
            require(set(ids) <= self.parents.keys() | self.children.keys(), "Unknown logical experiment ID")
            return list(dict.fromkeys(ids))
        if tranche == "production-pilot":
            require(not self.state["reduced"], "Use all for the reduced pilot")
            return pilot_selection(self.base_manifest, reduced=False)
        if tranche == "optional":
            return [k for k, row in self.children.items() if row["tranche"] == "optional"]
        if tranche == "mandatory":
            return list(self.parents) + [k for k, row in self.children.items() if row["tranche"] == "mandatory"]
        return list(self.parents) + list(self.children)

    def latest(self):
        return {a["logical_id"]: a for a in self.state["attempts"]}

    def accepted_parent(self, logical, base, *, allow_active=False):
        attempt = self.latest().get(logical)
        if not attempt or attempt["phase"] != "pretrain":
            return None
        status = attempt["slurm_state"]
        if status != "COMPLETED" and (not allow_active or status not in {"RUNNING", "COMPLETING"}):
            return None
        result = self.result(attempt)
        if result.get("status") != "completed":
            return None
        from .campaign_results import training_errors
        if training_errors(self, attempt, result):
            return None
        try:
            ref = checkpoint_ref(attempt["attempt_id"], "base", self.manifest["recipe"]["pretraining"]["iterations"])
            ckpt = load_completed(base, ref, self.state["freeze"]["tokenizer"],
                                  self.manifest["recipe"]["runtime"]["num_gpus"])
        except (ValueError, KeyError, OSError):
            return None
        if ckpt.ledger != result.get("compute_ledger"):
            return None
        return attempt

    def prepare_attempt(self, logical, phase, base, *, parent=None, training=None):
        require(self.state["freeze"], "Production preflight is required")
        ordinal = 1 + sum(a["logical_id"] == logical for a in self.state["attempts"])
        aid = attempt_id(self.state["campaign_id"], logical, ordinal)
        path = self.path / aid
        if phase != "eval":
            root = "base_checkpoints" if phase == "pretrain" else "chatsft_checkpoints"
            checkpoint_directory = base / root / aid
            require(not (checkpoint_directory.exists() or checkpoint_directory.is_symlink()),
                    f"Checkpoint tag already exists: {aid}")
        # A crash before state persistence can leave an empty or config-only directory.
        # Leave it untouched and allocate a different attempt ordinal.
        while path.exists() or path.is_symlink():
            ordinal += 1
            aid = attempt_id(self.state["campaign_id"], logical, ordinal)
            path = self.path / aid
            if phase != "eval":
                require(not (base / root / aid).exists() and not (base / root / aid).is_symlink(),
                        f"Checkpoint tag already exists: {aid}")
        path.mkdir()
        row = (self.parents if phase == "pretrain" else self.children)[logical]
        config = runner_config(self.manifest["recipe"], self.settings, row, phase, aid,
                               parent_attempt=parent, training_attempt=training)
        write_json(path / "config.json", config)
        attempt = {
            "logical_id": logical, "attempt_id": aid, "phase": phase, "parent_attempt_id": parent,
            "training_attempt_id": training if phase == "eval" else aid, "config_sha256": sha256(path / "config.json"),
            "created_at": now(), "job_name": "mix-" + digest([str(self.path), aid])[:24],
            "job_id": None, "slurm_state": "SUBMITTING",
        }
        self.state["attempts"].append(attempt)
        self.state["requests"][logical] = "train"
        self.save()
        return attempt


def initialize(path, manifest_path, settings, *, smoke=False, manifest_sha256=None):
    path = Path(path).resolve()
    settings = operational_settings(settings)
    path.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path / ".campaign.lock")):
        manifest_sha = sha256(manifest_path)
        require(manifest_sha == (manifest_sha256 or DESIGN_SHA256), "The accepted Stage 1 manifest bytes differ")
        manifest = read_json(manifest_path)
        validate_manifest(manifest, strict=True)
        if manifest_sha == DESIGN_SHA256:
            require(manifest["design_id"] == DESIGN_ID, "The historical Stage 1 identity differs")
            expected_recipe = reference_recipe(manifest["recipe"]["reference_config"]["path"])
        else:
            require(path != DEFAULT_CAMPAIGN.resolve()
                    and manifest["campaign_id"] != read_json(DEFAULT_MANIFEST)["campaign_id"],
                    "Use a distinct campaign ID and path for the new design")
            expected_recipe = campaign_recipe(manifest["config"], default_scheduling_mode="capped_crop_compensated")
            require("pretraining_aliases" in expected_recipe, "New Stage 1 manifests must bind their prepared builds")
        require(manifest["recipe"] == expected_recipe,
                "Accepted recipe differs from the current official reference plan")
        validate_settings(settings, manifest)
        deployed = smoke_manifest(manifest) if smoke else manifest
        state_path = path / "campaign.json"
        if state_path.exists():
            campaign = Campaign(path)
            require(campaign.base_manifest == deployed and campaign.settings == settings
                    and campaign.state["reduced"] == smoke, "Existing campaign differs from requested preparation")
        else:
            snapshot = path / "manifest.json"
            if not snapshot.exists():
                payload = Path(manifest_path).read_bytes() if not smoke else (
                    json.dumps(deployed, indent=2, allow_nan=False) + "\n").encode()
                save_snapshot(snapshot, payload)
            require(read_json(snapshot) == deployed, "Existing manifest snapshot differs")
            write_json(state_path, {"schema_version": 1, "campaign_id": deployed["campaign_id"],
                                    "base_design_id": manifest["design_id"], "reduced": smoke,
                                    "manifest": {"path": "manifest.json", "sha256": sha256(snapshot)},
                                    "accepted_manifest_sha256": manifest_sha,
                                    "recipe_id": digest(deployed["recipe"]), "settings": settings,
                                    "requests": {}, "attempts": [], "extensions": [], "freeze": None,
                                    "pilot_approved_at": None,
                                    "created_at": now()})
            campaign = Campaign(path)
        campaign.write_templates()
        return campaign


def merge_batch(manifest, batch, recipe_id, campaign_id):
    require(batch["schema_version"] == 1 and batch["campaign_id"] == campaign_id
            and batch["base_design_id"] == manifest["design_id"] and batch["recipe_id"] == recipe_id,
            "Extension recipe or campaign is incompatible")
    safe_name(batch["batch_id"])
    require(type(batch["round"]) is int and batch["round"] >= 1, "Extension round must be positive")
    for rows, key in (("parents", "parent_id"), ("sft_mixtures", "q_id"), ("children", "experiment_id")):
        existing = index(manifest[rows], key)
        for k, row in index(batch[rows], key).items():
            if k in existing:
                require(existing[k] == row, f"Incompatible extension identity collision {k}")
            else:
                manifest[rows].append(row)
    validate_manifest(manifest)


def append_batch(campaign, path):
    batch = read_json(path)
    require(not campaign.state["reduced"], "Reduced pilots have no extensions")
    require(campaign.state["freeze"] and batch["data_id"] == campaign.state["freeze"]["data_id"],
            "Extension must explicitly target the frozen data identity")
    batch_id = safe_name(batch["batch_id"])
    rel = f"extension-{batch_id}.json"
    saved = campaign.path / rel
    if any(entry["path"] == rel for entry in campaign.state["extensions"]):
        require(sha256(saved) == sha256(path), "This extension ID is already bound to different bytes")
        return Campaign(campaign.path)
    # A batch cannot reattribute an already known child to a later round.
    existing = campaign.children.keys() & {row["experiment_id"] for row in batch["children"]}
    require(not existing, "Extension children must have new logical IDs")
    merge_batch(copy.deepcopy(campaign.manifest), batch, campaign.state["recipe_id"], campaign.state["campaign_id"])
    if saved.exists():
        require(sha256(saved) == sha256(path), "Stale extension snapshot differs")
    else:
        save_snapshot(saved, Path(path).read_bytes())
    campaign.state["extensions"].append({"path": rel, "sha256": sha256(saved)})
    campaign.save()
    updated = Campaign(campaign.path)
    updated.write_templates()
    return updated
