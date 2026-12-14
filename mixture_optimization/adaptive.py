"""Finite, seeded search over requested mixtures using the Task C posterior."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
import math

import numpy as np

from .design import Q_SOURCES, digest
from .sampling import candidate_pool, count, lattice, lattice_id, simplex_key


METHODS = ("thompson", "mean", "local")
SMALL_LEVELS = (0., .001, .005, .01, .02, .05, .10)


@dataclass(frozen=True)
class SearchSettings:
    seed: int = 4332026
    candidates: int = 100_000
    resolution: int = 20
    draws_per_alpha: int = 600
    alphas: tuple = (.3, 1., 3.)
    small_levels: tuple = SMALL_LEVELS
    q_steps: tuple = (.001, .005, .01, .025, .05, .10)
    p_steps: tuple = (1,)
    local_anchors: int = 12
    min_p_distance: float = 0.
    min_q_distance: float = 0.

    def __post_init__(self):
        for name, minimum in (("seed", 0), ("candidates", 1), ("resolution", 1),
                              ("draws_per_alpha", 0), ("local_anchors", 1)):
            count(getattr(self, name), name, minimum)
        for step in self.p_steps:
            count(step, "p step in lattice units", 1)
        if (not self.alphas or any(not math.isfinite(a) or a <= 0 for a in self.alphas)
                or len(set(self.small_levels)) != len(self.small_levels)
                or any(not 0 <= v <= 1 for v in self.small_levels)
                or any(not 0 < v <= 1 for v in self.q_steps)
                or any(not 0 <= v <= 2 for v in (self.min_p_distance, self.min_q_distance))):
            raise ValueError("Invalid candidate levels, concentration, transfer steps or L1 distances")


def allocate(slots, weights):
    """Largest remainder, with ties in declaration order."""
    count(slots, "slots")
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Expected three finite nonnegative exploration weights")
    if not slots:
        return (0, 0, 0)
    if w.max() == 0:
        raise ValueError("At least one exploration weight must be positive")
    w = w / w.max()
    quotas = slots * (w / w.sum())
    counts = np.floor(quotas).astype(int)
    for i in np.argsort(counts - quotas, kind="stable")[:slots - counts.sum()]:
        counts[i] += 1
    return tuple(map(int, counts))


def q_id(q):
    return "q-" + digest(simplex_key(q))[:20]


def p_shares(counts):
    return tuple(v / sum(counts) for v in counts)


def p_neighbors(counts, resolution, steps):
    total = sum(counts)
    if any((v * resolution) % total for v in counts):
        return
    seed = tuple(v * resolution // total for v in counts)
    for receiver, donor in permutations(range(3), 2):
        for delta in sorted(set(steps) | {seed[donor]}):
            if 0 < delta <= seed[donor]:
                result = list(seed)
                result[receiver] += delta
                result[donor] -= delta
                yield tuple(result), {"axis": "p", "from": donor, "to": receiver, "amount": delta / resolution}


def q_neighbors(q, steps):
    for receiver, donor in permutations(range(6), 2):
        for delta in sorted(set(steps) | {q[donor]}):
            if 0 < delta <= q[donor]:
                result = list(q)
                result[receiver] = min(1., result[receiver] + delta)
                result[donor] -= delta
                yield tuple(result), {"axis": "q", "from": donor, "to": receiver, "amount": delta}


def empirical_anchors(rows):
    by_parent = defaultdict(list)
    for row in rows:
        by_parent[row["parent_attempt_id"], row["q_id"]].append(row)
    parents, recipes = [], defaultdict(list)
    for (parent, qid), records in sorted(by_parent.items()):
        row = records[0]
        anchor = {k: row[k] for k in ("p", "q", "p_id", "q_id", "parent_id")}
        anchor.update(parent_attempt_id=parent, independent_sft=len(records), independent_parents=1,
                      score_pp=float(np.mean([r["scores_pp"]["overall"] for r in records])))
        parents.append(anchor)
        recipes[row["p_id"], qid].append(anchor)
    population = [{**group[0], "parent_id": None, "parent_attempt_id": None,
                   "score_pp": float(np.mean([a["score_pp"] for a in group])),
                   "independent_parents": len(group),
                   "independent_sft": sum(a["independent_sft"] for a in group)} for group in recipes.values()]

    def ordered(anchors):
        return sorted(anchors, key=lambda a: (-a["score_pp"], -a["independent_parents"], -a["independent_sft"],
                                               a["p_id"], a["q_id"], a["parent_attempt_id"] or ""))
    return ordered(population), ordered(parents)


def spread_anchors(anchors, group, limit):
    """Take a strong representative per region before revisiting a region."""
    first, rest, seen = [], [], set()
    for anchor in anchors:
        key = anchor[group]
        (rest if key in seen else first).append(anchor)
        seen.add(key)
    return (first + rest)[:limit]


@dataclass(frozen=True)
class Candidate:
    p_id: str
    q_id: str
    parent: str = ""


class Candidates:
    def __init__(self, campaign, rows, reusable, settings, rng):
        self.p = {r["p_id"]: tuple(r["lattice_counts"]) for r in campaign.parents.values()}
        grid = {lattice_id(c): c for c in lattice(settings.resolution)}
        for key, counts in grid.items():
            self.p.setdefault(key, counts)
        self.q = {key: tuple(r["q"]) for key, r in campaign.mixtures.items()}
        self.population, self.physical = empirical_anchors(rows)
        self.local_population = {}
        self.local_reuse = {}
        for anchor in spread_anchors(self.population, "p_id", settings.local_anchors):
            for counts, move in p_neighbors(self.p[anchor["p_id"]], settings.resolution, settings.p_steps):
                key = lattice_id(counts)
                self.p.setdefault(key, counts)
                self.local_population.setdefault(Candidate(key, anchor["q_id"]), (anchor, move))
        covered = [a for a in self.physical if reusable.get(a["parent_id"]) == a["parent_attempt_id"]]
        for anchor in spread_anchors(covered, "parent_id", settings.local_anchors):
            for q, move in q_neighbors(anchor["q"], settings.q_steps):
                key = self.register_q(q)
                self.local_reuse.setdefault(Candidate(anchor["p_id"], key, anchor["parent_id"]), (anchor, move))
        # Registered q vectors take precedence over numerically equivalent new vectors.
        points, counts = candidate_pool(Q_SOURCES, tuple(self.q.values()), {
            "alphas": settings.alphas, "draws_per_alpha": settings.draws_per_alpha,
            "face_draws_per_support": 2, "draws_per_level_per_alpha": 8,
            "fixed_levels": {s: settings.small_levels for s in ("gsm8k", "mbpp")},
        }, rng)
        qkeys = [self.register_q(q) for q in points]
        pkeys = list(grid)
        vertices = [self.register_q(q) for q in np.eye(6)]
        priority = dict.fromkeys([*self.local_population,
                                 *(Candidate(a["p_id"], a["q_id"]) for a in self.population)])
        for p in pkeys:
            for q in vertices:
                priority.setdefault(Candidate(p, q), None)
        joint = dict.fromkeys(list(priority)[:settings.candidates])
        remaining = max(0, settings.candidates - len(joint))
        # Bounded batches fill gaps without materializing the full Cartesian product.
        for _ in range(6):
            if not remaining:
                break
            for i, j in zip(rng.integers(len(pkeys), size=2 * remaining),
                            rng.integers(len(qkeys), size=2 * remaining)):
                joint.setdefault(Candidate(pkeys[i], qkeys[j]), None)
                if len(joint) == settings.candidates:
                    break
            updated = settings.candidates - len(joint)
            if updated == remaining:
                break
            remaining = updated
        self.joint = list(joint)
        self.existing = [Candidate(campaign.parents[parent]["p_id"], q, parent)
                         for parent in sorted(reusable) for q in qkeys]
        self.qkeys = tuple(qkeys)
        self.stats = {"joint": len(joint), "existing": len(self.existing), "sft": len(qkeys),
                      "lattice_points": len(grid), "q_families": counts,
                      "local_new": len(self.local_population), "local_existing": len(self.local_reuse)}

    def register_q(self, q):
        key = q_id(q)
        self.q.setdefault(key, tuple(map(float, q)))
        return key

    def vectors(self, candidate):
        return p_shares(self.p[candidate.p_id]), self.q[candidate.q_id]


class Surface:
    """A search table with precomputed Task C features and conditional means."""
    def __init__(self, model, pool, candidates, reusable):
        self.candidates = candidates
        self.model = model
        self.pool = pool
        self.reusable = reusable
        self.groups = {}
        if not candidates:
            return
        vectors = [pool.vectors(c) for c in candidates]
        p, q = (np.asarray(values) for values in zip(*vectors))
        self.features = model.transform(p, q)
        self.mean = model.predict(p, q, mode="population")[0]
        groups = defaultdict(list)
        for i, candidate in enumerate(candidates):
            if candidate.parent:
                groups[candidate.parent].append(i)
        self.groups = {parent: np.asarray(idx) for parent, idx in groups.items()}
        for parent, idx in self.groups.items():
            self.mean[idx] = model.predict(p[idx], q[idx], mode="parent_mean",
                                           parent_attempt_id=reusable[parent])[0]

    def best(self, eligible, method, rng):
        eligible = np.asarray(eligible, dtype=int)
        if not len(eligible):
            return None
        values = self.mean
        offsets = {}
        if method == "thompson":
            beta = self.model.sample_coefficients(rng)[0]
            values = self.features @ beta
            for parent, idx in self.groups.items():
                offsets[parent] = self.model.sample_parent_effect(self.reusable[parent], beta, rng)
                values[idx] += offsets[parent]
        idx = int(eligible[np.argmax(values[eligible])])
        choice = self.candidates[idx]
        info = {}
        if method == "thompson":
            acquired = self.model.evaluate_coefficients(*self.pool.vectors(choice), beta)[0]
            info = {"sampled_objective_pp": float(acquired + offsets.get(choice.parent, 0.)),
                    "unrestricted_sampled_maximum": vars(self.candidates[int(np.argmax(values))])}
        return choice, info


def empirical_choice(local, pool, eligible, previous):
    """Maximin in requested shares, with empirical anchor order breaking ties."""
    candidates = [c for c in local if eligible(c)]
    if not candidates:
        return None
    if previous:
        samples = np.asarray([np.concatenate(pool.vectors(c)) for c in candidates])
        prior = np.asarray([np.concatenate(pool.vectors(c)) for c in previous])
        distances = np.full(len(candidates), np.inf)
        for point in prior:
            distances = np.minimum(distances, np.sum((samples - point)**2, axis=1))
        choice = candidates[int(np.argmax(distances))]
    else:
        choice = candidates[0]
    anchor, operation = local[choice]
    return choice, {"empirical_anchor": anchor, "operation": operation,
                    "criterion": "maximin with empirical anchor order as tie-break"}
