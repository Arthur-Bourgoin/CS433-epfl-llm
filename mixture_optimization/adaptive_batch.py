"""Plan read-only adaptive batches in Task B's existing extension format."""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from itertools import zip_longest
from statistics import median

import numpy as np

from nanochat.compute import TOTAL_BUDGET_FLOPS
from scripts.experiment_checkpoints import load_completed, safe_name
from .adaptive import METHODS, Candidate, Candidates, Surface, allocate, empirical_choice, p_shares, q_neighbors
from .campaign import TERMINAL, merge_batch, require
from .design import Q_SOURCES
from .sampling import count, simplex_key


@dataclass(frozen=True)
class Budget:
    new_parents: int = 0
    children_per_parent: int = 3
    reused_children: int = 0
    sft_confirmations: int = 0
    parent_confirmations: int = 0
    children_per_confirmation: int = 2
    methods: tuple = (.5, .25, .25)
    anchors: tuple = ("balanced", "low_gsm8k_mbpp")
    confirmation_source: str = "observed"
    max_flops: float | None = None

    def __post_init__(self):
        for name in ("new_parents", "children_per_parent", "reused_children", "sft_confirmations",
                     "parent_confirmations", "children_per_confirmation"):
            count(getattr(self, name), name)
        require(any((self.new_parents, self.reused_children, self.sft_confirmations, self.parent_confirmations)),
                "Specify at least one experiment budget")
        require(not self.new_parents or self.children_per_parent >= 2,
                "Allocate at least two SFT children per exploratory parent")
        require(not self.parent_confirmations or self.children_per_confirmation >= 1,
                "A confirmation parent needs at least one SFT child")
        require(self.confirmation_source in {"observed", "model", "both"}, "Unknown confirmation source")
        require(self.max_flops is None or math.isfinite(self.max_flops) and self.max_flops >= 0,
                "Maximum incremental FLOPs must be finite and nonnegative")
        require(len(set(self.anchors)) == len(self.anchors), "Duplicate shared anchors")


def registered_batches(campaign):
    return [campaign.read_snapshot(spec) for spec in campaign.state["extensions"]]


def check_round(campaign, batch_id, round_no):
    safe_name(batch_id)
    batches = registered_batches(campaign)
    require(batch_id not in {b["batch_id"] for b in batches}, "Batch ID is already registered")
    require(type(round_no) is int and round_no > max((b["round"] for b in batches), default=0),
            "Use a round after the latest registered round")


def status_counts(campaign):
    latest = campaign.latest()
    requests = campaign.state["requests"]
    stats = {}
    for kind, assignments in (("parent", campaign.parents), ("child", campaign.children)):
        counts = Counter()
        for logical in assignments:
            if logical in latest:
                raw = latest[logical]["slurm_state"]
                status = ("completed" if raw == "COMPLETED" else "failed" if raw in TERMINAL else
                          "running" if raw in {"RUNNING", "COMPLETING"} else "queued_or_unconfirmed")
            else:
                status = "requested" if logical in requests else "planned"
            counts[status] += 1
        stats[kind] = dict(counts)
    return stats


def reusable_parents(campaign, dataset, model, base):
    """Match the actual Task B launchable checkpoint to the posterior's physical parent."""
    refs = defaultdict(dict)
    for row in dataset.rows:
        refs[row["parent_id"]][row["parent_attempt_id"]] = row["parent_checkpoint"]
    reusable, missing = {}, {}
    for logical, by_attempt in sorted(refs.items()):
        attempt = campaign.accepted_parent(logical, base)
        physical = attempt["attempt_id"] if attempt else None
        ref = by_attempt.get(physical)
        if not ref or ref["tag"] != physical or physical not in model.parents:
            missing[logical] = "No matching completed checkpoint with full optimizer shards and fitted parent effect"
            continue
        try:
            ckpt = load_completed(base, ref, campaign.state["freeze"]["tokenizer"],
                                  campaign.manifest["recipe"]["runtime"]["num_gpus"])
            require(ckpt.metadata_sha256 == ref["metadata_sha256"]
                    and [stage["uid"] for stage in ckpt.ledger["stages"]] == ref["stage_uids"],
                    "Checkpoint lineage differs from the observation")
        except (ValueError, KeyError, OSError) as exc:
            missing[logical] = str(exc)
            continue
        reusable[logical] = physical
    return reusable, missing


def batch_cost(campaign, extension, snapshot):
    recipe = campaign.manifest["recipe"]
    pre, sft = (int(recipe[k]["planned_flops"]) for k in ("pretraining", "sft"))
    n_p, n_s = len(extension["parents"]), len(extension["children"])
    require(pre + sft <= TOTAL_BUDGET_FLOPS, "Frozen training lineage exceeds the official FLOP budget")
    result = {"incremental_flops": n_p * pre + n_s * sft, "lineage_flops_per_child": pre + sft,
              "pretraining_flops_per_job": pre, "sft_flops_per_job": sft,
              "parent_to_sft_flop_ratio": pre / sft, "parents": n_p, "children": n_s}
    parent_times, child_times = {}, []
    for row in snapshot["observations"]:
        if row["scoring_attempt_id"] != row["attempt_id"]:
            continue
        seconds = (row.get("runtime") or {}).get("wall_seconds")
        if type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0:
            child_times.append(seconds)
    for logical, attempt in campaign.latest().items():
        if logical not in campaign.parents or attempt["slurm_state"] != "COMPLETED":
            continue
        record = campaign.result(attempt)
        seconds = (record.get("runtime") or {}).get("wall_seconds")
        if record.get("status") == "completed" and type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0:
            parent_times[logical] = seconds
    if (not n_p or parent_times) and (not n_s or child_times) and n_p + n_s:
        p = median(parent_times.values()) if parent_times else 0
        s = median(child_times) if child_times else 0
        slots = (n_p * p + n_s * s) / 3600
        concurrency = campaign.concurrency
        result["timing"] = {"median_parent_seconds": p if parent_times else None, "parent_samples": len(parent_times),
                            "median_child_seconds": s if child_times else None, "child_samples": len(child_times),
                            "job_slot_hours": slots, "allocated_gpu_hours": slots * recipe["runtime"]["num_gpus"],
                            "concurrency_assumption": concurrency,
                            "serial_phase_wave_hours": (math.ceil(n_p / concurrency) * p
                                                        + math.ceil(n_s / concurrency) * s) / 3600}
    return result


class BatchPlanner:
    def __init__(self, campaign, dataset, model, reusable, settings, budget, batch_id, round_no):
        check_round(campaign, batch_id, round_no)
        self.campaign, self.model, self.reusable = campaign, model, reusable
        self.settings, self.budget = settings, budget
        self.rng = np.random.default_rng(settings.seed)
        self.pool = Candidates(campaign, dataset.rows, reusable, settings, self.rng)
        self.parents = dict(campaign.parents)
        self.mixtures = dict(campaign.mixtures)
        self.first = {(r["parent_id"], r["q_id"]): key for key, r in campaign.children.items()
                      if r["repetition_index"] == 1}
        self.child_counts = Counter()
        self.parent_counts = Counter()
        for r in campaign.children.values():
            key = r["parent_id"], r["q_id"]
            self.child_counts[key] = max(self.child_counts[key], r["repetition_index"])
        self.assigned = defaultdict(set)
        for parent, q in self.first:
            self.assigned[parent].add(q)
        self.origin = {r["p_id"]: r["parent_id"] for r in campaign.parents.values() if r["repetition_index"] == 1}
        for r in campaign.parents.values():
            self.parent_counts[r["p_id"]] = max(self.parent_counts[r["p_id"]], r["repetition_index"])
        self.seed = campaign.manifest["recipe"]["seed"]
        self.name = campaign.state["campaign_id"]
        self.new_points = {key: p_shares(self.pool.p[key]) for key in self.origin}
        self.shared_anchors = {r.get("anchor"): key for key, r in campaign.mixtures.items() if r.get("anchor")}
        require(set(budget.anchors) <= self.shared_anchors.keys(), "Unknown shared SFT anchor")
        self.completed_first = {r["logical_experiment_id"] for r in dataset.rows if r["repetition_index"] == 1
                                and self.reusable.get(r["parent_id"]) == r["parent_attempt_id"]}
        self.new_existing_first = set()
        self.extension = dict(schema_version=1, campaign_id=self.name, base_design_id=campaign.state["base_design_id"],
                              recipe_id=campaign.state["recipe_id"], data_id=campaign.state["freeze"]["data_id"],
                              batch_id=batch_id, round=round_no, parents=[], sft_mixtures=[], children=[])
        self.records, self.shortfalls = [], []
        self.empirical_selected = defaultdict(list)
        self.allocations = {}
        self.model_proposals = []

    def eligible_p(self, key):
        if key in self.origin:
            return False
        if not self.settings.min_p_distance:
            return True
        p = np.asarray(p_shares(self.pool.p[key]))
        return not any(np.sum(abs(p - old)) < self.settings.min_p_distance for old in self.new_points.values())

    def eligible_q(self, parent, key, additional=()):
        assigned = self.assigned[parent]
        if key in assigned or key in additional:
            return False
        if not self.settings.min_q_distance:
            return True
        q = np.asarray(self.pool.q[key])
        return not any(np.sum(abs(q - self.pool.q[other])) < self.settings.min_q_distance
                       for other in assigned | set(additional))

    def estimate(self, c):
        p, q = self.pool.vectors(c)
        mean, var = self.model.predict(p, q, mode="population")
        _, fresh = self.model.predict(p, q, mode="fresh")
        values = {"population_mean_pp": float(mean[0]), "population_epistemic_sd_pp": float(np.sqrt(var[0])),
                  "fresh_run_sd_pp": float(np.sqrt(fresh[0]))}
        if c.parent in self.reusable:
            aid = self.reusable[c.parent]
            mean, var = self.model.predict(p, q, mode="parent_mean", parent_attempt_id=aid)
            _, run = self.model.predict(p, q, mode="parent_run", parent_attempt_id=aid)
            values.update(conditional_mean_pp=float(mean[0]), conditional_epistemic_sd_pp=float(np.sqrt(var[0])),
                          conditional_run_sd_pp=float(np.sqrt(run[0])))
        return values

    def record(self, logical, c, method, purpose, intent, info, phase):
        p, q = self.pool.vectors(c)
        return {"logical_id": logical, "phase": phase, "p_id": c.p_id, "q_id": c.q_id, "p": p, "q": q,
                "logical_parent": c.parent, "physical_parent": self.reusable.get(c.parent),
                "parent_status": "reused" if c.parent in self.reusable else "new",
                "method": method, "purpose": purpose, "repeat_of": intent, **self.estimate(c), **info,
                "incremental_flops": int(self.campaign.manifest["recipe"][phase]["planned_flops"])}

    def add_q(self, key, anchor=None):
        if key in self.mixtures:
            return self.mixtures[key]
        q = self.pool.q[key]
        recipe = self.campaign.manifest["recipe"]["sft"]
        masses = self.campaign.manifest["source_masses"]["sft"]
        row = dict(q_id=key, q_identity=list(simplex_key(q)), q=q, kind="extra", anchor=anchor, stratum="adaptive",
                   exposure={source: {"requested_proportion": share,
                       "nominal_equivalent_passes": share * recipe["planned_tokens"] / mass if mass else None,
                       "candidate_pool_weight": share * recipe["candidate_pool_target_tokens"] / mass if mass else None}
                       for source, share, mass in ((s, w, masses[s]["content_tokens"]) for s, w in zip(Q_SOURCES, q))})
        self.mixtures[key] = row
        self.extension["sft_mixtures"].append(row)
        return row

    def add_parent(self, c, method, purpose, info):
        key = c.p_id
        self.parent_counts[key] += 1
        index = self.parent_counts[key]
        parent = f"{self.name}-P-{key[2:]}-r{index:02}"
        repeat = self.origin.get(key)
        p, _ = self.pool.vectors(c)
        nearest = min((sum(abs(a-b) for a, b in zip(p, assigned, strict=True))
                       for assigned in self.new_points.values()), default=None)
        checks = {"check": "declared repetition" if repeat else "unassigned p",
                  "nearest_registered_or_selected_p_l1": nearest,
                  "required_minimum_l1": None if repeat else self.settings.min_p_distance}
        row = dict(parent_id=parent, p_id=key, p=p, lattice_counts=self.pool.p[key], tranche="mandatory",
                   repetition_index=index, repeat_of=repeat, training_seed=self.seed,
                   pure_source=sum(v > 0 for v in p) == 1, exposure={})
        self.parents[parent] = row
        self.origin.setdefault(key, parent)
        self.new_points[key] = p
        self.extension["parents"].append(row)
        self.records.append(self.record(parent, Candidate(key, c.q_id, parent), method, purpose, repeat,
                                        {**info, "assignment_checks": checks}, "pretraining"))
        return parent

    def add_child(self, c, method, purpose, info, *, repeat=False):
        key = c.parent, c.q_id
        index = self.child_counts[key] + 1
        require((index > 1) == repeat, "Child assignment is an accidental duplicate")
        self.child_counts[key] = index
        logical = f"{c.parent}-{c.q_id}-r{index:02}"
        intent = self.first.get(key)
        candidate_q = self.pool.q[c.q_id]
        nearest = min((sum(abs(a-b) for a, b in zip(candidate_q, self.pool.q[assigned], strict=True))
                       for assigned in self.assigned[c.parent]), default=None)
        checks = {"check": "declared repetition" if repeat else "unassigned q on this parent",
                  "nearest_assigned_q_l1": nearest, "required_minimum_l1": None if repeat else self.settings.min_q_distance}
        self.first.setdefault(key, logical)
        self.assigned[c.parent].add(c.q_id)
        q = self.add_q(c.q_id)
        row = dict(experiment_id=logical, parent_id=c.parent, p_id=c.p_id, q_id=c.q_id, q=q["q"],
                   kind="repeat" if repeat else q["kind"], tranche="optional", training_seed=self.seed,
                   repeat_of=intent, repetition_index=index, extra_slot=None)
        self.extension["children"].append(row)
        self.records.append(self.record(logical, c, method, purpose, intent,
                                        {**info, "assignment_checks": checks}, "sft"))
        if c.parent in self.reusable and purpose == "exploration" and not repeat:
            self.new_existing_first.add(logical)

    def comparison_children(self, c, total):
        """Choose additional child q values before creating the physical parent."""
        choices = [(c.q_id, "parent_trigger", {})]
        selected = {c.q_id}
        for name in self.budget.anchors:
            key = self.shared_anchors[name]
            if len(choices) < total and self.eligible_q("", key, selected):
                choices.append((key, "shared_anchor", {"anchor": name}))
                selected.add(key)
        if len(choices) >= total:
            return choices
        outer = [Candidate(c.p_id, q) for q in self.pool.qkeys]
        surface = Surface(self.model, self.pool, outer, {})
        local = {}
        anchor = next((a for a in self.pool.population if a["q_id"] == c.q_id), None)
        for q, move in q_neighbors(self.pool.q[c.q_id], self.settings.q_steps):
            key = self.pool.register_q(q)
            local.setdefault(Candidate(c.p_id, key), (anchor or {"motivating_q_id": c.q_id}, move))
        for slot in range(total - len(choices)):
            method = ("mean", "thompson", "local")[slot % 3]
            eligible = lambda item: self.eligible_q("", item.q_id, selected)
            result = (empirical_choice(local, self.pool, eligible, [Candidate(c.p_id, key) for key in sorted(selected)])
                      if method == "local" else
                      surface.best([i for i, item in enumerate(outer) if eligible(item)], method, self.rng))
            if result is None:
                self.shortfalls.append({"scope": "new_parent_children", "p_id": c.p_id, "method": method,
                                        "reason": "No distinct eligible q for the comparison slot"})
                continue
            item, info = result
            choices.append((item.q_id, method, info))
            selected.add(item.q_id)
        return choices

    def explore(self, scope, allocation):
        is_new = scope == "new_parents"
        outer = self.pool.joint if is_new else self.pool.existing
        local = self.pool.local_population if is_new else self.pool.local_reuse
        surface = Surface(self.model, self.pool, outer, self.reusable) if any(allocation[:2]) else None
        tally = {name: {"requested": n, "selected": 0} for name, n in zip(METHODS, allocation)}
        self.allocations[scope] = tally
        comparison_exhausted = set()
        for method, quota in zip(METHODS, allocation):
            for _ in range(quota):
                allowed_p = ({key for key in self.pool.p if key not in comparison_exhausted and self.eligible_p(key)}
                             if is_new else set())
                def eligible(item):
                    return item.p_id in allowed_p if is_new else self.eligible_q(item.parent, item.q_id)
                result = (empirical_choice(local, self.pool, eligible, self.empirical_selected[scope])
                          if method == "local" else
                          surface.best([i for i, item in enumerate(outer) if eligible(item)], method, self.rng))
                if result is None:
                    self.shortfalls.append({"scope": scope, "method": method,
                                            "reason": "No feasible unassigned candidates for this method"})
                    continue
                c, info = result
                if is_new:
                    chosen = self.comparison_children(c, self.budget.children_per_parent)
                    if len(chosen) < 2:
                        comparison_exhausted.add(c.p_id)
                        self.shortfalls.append({"scope": scope, "method": method,
                                                "reason": "Parent requires a distinct comparison child"})
                        continue
                    parent = self.add_parent(c, method, "exploration", info)
                    for key, role, evidence in chosen:
                        self.add_child(Candidate(c.p_id, key, parent), role, "exploration", evidence)
                    c = Candidate(c.p_id, c.q_id, parent)
                else:
                    self.add_child(c, method, "exploration", info)
                if method == "local":
                    self.empirical_selected[scope].append(c)
                else:
                    self.model_proposals.append(c)
                tally[method]["selected"] += 1

    def confirmations(self, scope, quota):
        if not quota:
            return
        sft = scope == "sft_confirmations"
        source = self.budget.confirmation_source
        observed = ([a for a in self.pool.physical if self.reusable.get(a["parent_id"]) == a["parent_attempt_id"]]
                    if sft else self.pool.population)
        observed_bank = [(Candidate(a["p_id"], a["q_id"], a["parent_id"] or ""), "observed", a) for a in observed]
        model_bank = [(c, "model", None) for c in self.model_proposals]
        if source in {"model", "both"}:
            # Also rank observed recipes by the fitted mean so confirmation-only batches can use the model.
            available = [record[0] for record in observed_bank if not sft or record[0].parent in self.reusable]
            if available:
                surface = Surface(self.model, self.pool, available, self.reusable)
                model_bank.extend((available[i], "model", None) for i in np.argsort(-surface.mean, kind="stable"))
        if source == "both":
            bank = [entry for pair in zip_longest(observed_bank, model_bank) for entry in pair if entry]
        else:
            bank = observed_bank if source == "observed" else model_bank
        eligible, seen = [], set()
        for c, method, anchor in bank:
            if sft:
                first = self.first.get((c.parent, c.q_id))
                if c.parent not in self.reusable or first not in self.completed_first | self.new_existing_first:
                    continue
                key = c.parent, c.q_id
            else:
                key = c.p_id
                if key not in self.origin:
                    continue
            if key not in seen:
                eligible.append((c, method, anchor))
                seen.add(key)
        if not eligible:
            self.shortfalls.append({"scope": scope, "requested": quota, "selected": 0,
                                    "reason": "No eligible verified final or newly proposed recipe to confirm"})
            return
        for i in range(quota):
            c, method, anchor = eligible[i % len(eligible)]
            info = {"confirmation_source": method, "empirical_anchor": anchor}
            if sft:
                self.add_child(c, "confirmation", "confirmation", info, repeat=True)
            else:
                chosen = self.comparison_children(c, self.budget.children_per_confirmation)
                parent = self.add_parent(c, "confirmation", "confirmation", info)
                for key, role, evidence in chosen:
                    self.add_child(Candidate(c.p_id, key, parent), role, "confirmation", evidence)

    def plan(self, snapshot):
        total = allocate(self.budget.new_parents + self.budget.reused_children, self.budget.methods)
        new = allocate(self.budget.new_parents, total)
        reused = tuple(n - p for p, n in zip(new, total, strict=True))
        if self.budget.new_parents:
            self.explore("new_parents", new)
        if self.budget.reused_children:
            self.explore("reused_children", reused)
        self.confirmations("sft_confirmations", self.budget.sft_confirmations)
        self.confirmations("parent_confirmations", self.budget.parent_confirmations)
        # Task B validates JSON lists, so normalize in memory before its real verifier.
        extension = json.loads(json.dumps(self.extension))
        merge_batch(deepcopy(self.campaign.manifest), extension, extension["recipe_id"], self.name)
        cost = batch_cost(self.campaign, extension, snapshot)
        require(self.budget.max_flops is None or cost["incremental_flops"] <= self.budget.max_flops,
                f"Incremental cost {cost['incremental_flops']:,} FLOPs exceeds the configured maximum")
        return extension, {"records": self.records, "shortfalls": self.shortfalls, "allocations": self.allocations,
                           "budget": asdict(self.budget), "search": asdict(self.settings),
                           "candidate_counts": self.pool.stats, "cost": cost,
                           "assignment_status": status_counts(self.campaign)}
