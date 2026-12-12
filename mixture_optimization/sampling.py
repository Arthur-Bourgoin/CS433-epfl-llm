"""Exact lattice identities and reproducible simplex candidate selection."""
from fractions import Fraction
from itertools import combinations
import math

import numpy as np


SUM_TOLERANCE = 1e-8
IDENTITY_DIGITS = 12


def count(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def simplex(vector, dimension):
    """Validate trainer-compatible shares without rounding or renormalizing them."""
    if len(vector) != dimension or not all(isinstance(x, (int, float, np.integer, np.floating))
                                           and not isinstance(x, (bool, np.bool_)) for x in vector):
        raise ValueError(f"Expected {dimension} numeric simplex components")
    q = tuple(map(float, vector))
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in q) or abs(math.fsum(q) - 1) > SUM_TOLERANCE:
        raise ValueError(f"Invalid simplex mixture {q}")
    return q


def lattice(resolution):
    count(resolution, "pretraining resolution", minimum=1)
    return [(i, j, resolution - i - j)
            for i in range(resolution, -1, -1) for j in range(resolution - i, -1, -1)]


def lattice_id(counts):
    """Use the primitive integer triple; its sum is the reduced denominator."""
    if (len(counts) != 3 or any(type(x) is not int or x < 0 for x in counts)
            or not any(counts)):
        raise ValueError("Expected three nonnegative lattice coordinates with a positive sum")
    divisor = math.gcd(*counts)
    return "p-" + "-".join(str(x // divisor) for x in counts)


def repetition_point(vector, resolution):
    if len(vector) != 3:
        raise ValueError("A pretraining repetition requires three shares")
    try:
        counts = [Fraction(str(x)) * resolution for x in vector]
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"Invalid pretraining repetition {vector}") from error
    if sum(counts) != resolution or any(x < 0 or x.denominator != 1 for x in counts):
        raise ValueError(f"Pretraining repetition {vector} is off the resolution-{resolution} lattice")
    return tuple(map(int, counts))


def simplex_key(vector):
    """A 12-significant-digit key; zero is distinct from every positive float."""
    return tuple(format(x, f".{IDENTITY_DIGITS}g") if x else "0" for x in vector)


def candidate_pool(sources, anchors, config, rng):
    n = len(sources)
    alphas = config["alphas"]
    if not alphas or any(not isinstance(a, (int, float)) or isinstance(a, bool)
                         or not math.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Dirichlet alphas must be finite and positive")
    draws = count(config["draws_per_alpha"], "draws_per_alpha")
    face_draws = count(config["face_draws_per_support"], "face_draws_per_support")
    level_draws = count(config["draws_per_level_per_alpha"], "draws_per_level_per_alpha")
    seen = {}
    counts = {}

    def add(points, family):
        before = len(seen)
        for point in points:
            q = simplex(point, n)
            seen.setdefault(simplex_key(q), q)
        counts[family] = counts.get(family, 0) + len(seen) - before

    add(anchors, "anchors")
    for size in range(1, n):
        for support in combinations(range(n), size):
            rows = np.zeros((1 + (face_draws if size > 1 else 0), n))
            rows[0, list(support)] = 1 / size
            if len(rows) > 1:
                rows[1:, list(support)] = rng.dirichlet(np.ones(size), size=face_draws)
            add(rows, "proper_faces")
    for source, levels in config["fixed_levels"].items():
        if source not in sources or len(set(levels)) != len(levels):
            raise ValueError(f"Unknown source or repeated fixed level for {source}")
        index = sources.index(source)
        other = [i for i in range(n) if i != index]
        for level in levels:
            simplex((level, 1 - level), 2)
            for alpha in alphas:
                rows = np.zeros((level_draws, n))
                rows[:, index] = level
                rows[:, other] = (1 - level) * rng.dirichlet(np.full(n - 1, alpha), size=level_draws)
                add(rows, f"fixed_{source}")
    for alpha in alphas:
        add(rng.dirichlet(np.full(n, alpha), size=draws), f"dirichlet_{alpha:g}")
    return np.asarray(list(seen.values()), dtype=float).reshape(-1, n), counts


class Maximin:
    """Track every candidate's nearest selected squared distance across all strata."""

    def __init__(self, candidates):
        self.candidates = candidates
        self.nearest = np.full(len(candidates), np.inf)
        self.available = np.ones(len(candidates), dtype=bool)

    def add(self, index):
        if not self.available[index]:
            raise ValueError("Candidate was already selected")
        delta = self.candidates - self.candidates[index]
        np.minimum(self.nearest, np.einsum("ij,ij->i", delta, delta), out=self.nearest)
        self.available[index] = False

    def choose(self, eligible):
        choices = np.flatnonzero(self.available & eligible)
        if not len(choices):
            raise ValueError("Insufficient unique candidates")
        # np.argmax returns the first exact tie in stable candidate order.
        index = int(choices[np.argmax(self.nearest[choices])])
        self.add(index)
        return index


def select_strata(selector, sources, strata, slots):
    """Meet each stratum's quota with fresh selections, then fill unrestricted slots."""
    plans = []
    names = set()
    points = selector.candidates
    for spec in strata:
        name = spec["name"]
        if name in names or name in {"anchor", "unrestricted"}:
            raise ValueError(f"Duplicate or reserved stratum name {name}")
        names.add(name)
        eligible = np.ones(len(points), dtype=bool)
        if "minimum_component" in spec:
            lower = spec["minimum_component"]
            simplex((lower, 1 - lower), 2)
            eligible &= (points >= lower).all(axis=1)
        if "maximum_component" in spec:
            upper = spec["maximum_component"]
            simplex((upper, 1 - upper), 2)
            eligible &= (points <= upper).all(axis=1)
        if "minimum_zeros" in spec:
            zeros = count(spec["minimum_zeros"], f"{name}.minimum_zeros")
            eligible &= (points == 0).sum(axis=1) >= zeros
        quota = count(spec["count"], f"{name}.count")
        if "levels" in spec:
            if spec["source"] not in sources or not spec["levels"] or len(set(spec["levels"])) != len(spec["levels"]):
                raise ValueError(f"Invalid source or levels in stratum {name}")
            column = points[:, sources.index(spec["source"])]
            for level in spec["levels"]:
                simplex((level, 1 - level), 2)
                plans.append((f"{name}@{level:g}", quota, eligible & (column == level)))
        else:
            plans.append((name, quota, eligible))
    remainder = slots - sum(quota for _, quota, _ in plans)
    if remainder < 0:
        raise ValueError("Stratum quotas exceed the available selection slots")
    plans.append(("unrestricted", remainder, np.ones(len(points), dtype=bool)))
    selected = []
    for name, quota, eligible in plans:
        for _ in range(quota):
            try:
                selected.append((selector.choose(eligible), name))
            except ValueError as error:
                raise ValueError(f"Insufficient unique candidates in stratum {name}") from error
    return selected
