"""Small Gaussian GLS posterior and vectorized recipe prediction."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .design import P_SOURCES, Q_SOURCES, digest
from .features import PRODUCTS, feature_matrix, scaled_features, svd_diagnostics
from .sampling import SUM_TOLERANCE, simplex


SOURCE_ORDER = {"pretraining": list(P_SOURCES), "sft": list(Q_SOURCES)}
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Variances:
    parent: float = 1.0
    child: float = 1.0

    def __post_init__(self):
        if not (np.isfinite(self.parent) and np.isfinite(self.child) and self.parent >= 0 and self.child > 0):
            raise ValueError("Expected finite nonnegative parent and positive child variances in pp²")


@dataclass(frozen=True)
class Prior:
    intercept_center: float = 50
    intercept_scale: float = 30
    linear_scale: float = 4
    quadratic_scale: float = 2
    interaction_scale: float = 1

    def vectors(self, model):
        scales = [self.intercept_scale, self.linear_scale, self.quadratic_scale, self.interaction_scale]
        if not np.isfinite([self.intercept_center, *scales]).all() or min(scales) <= 0:
            raise ValueError("Expected a finite prior center and finite positive prior scales in pp")
        within = 18 if model != "linear" else 0
        cross = 10 if model == "joint" else 0
        sd = np.array([scales[0]] + [scales[1]] * 7 + [scales[2]] * within + [scales[3]] * cross)
        center = np.zeros(len(sd))
        center[0] = self.intercept_center
        return center, sd


class ParentCovariance:
    """Apply V⁻¹ or whiten along group-mean and within-group subspaces."""
    def __init__(self, parents, variances):
        parents = np.asarray(parents)
        if parents.ndim != 1 or len(parents) == 0:
            raise ValueError("Expected a nonempty vector of physical parent IDs")
        self.ids, self.group, self.counts = np.unique(parents, return_inverse=True, return_counts=True)
        self.variances = variances
        self.mean_variances = variances.child + self.counts * variances.parent
        if not np.isfinite(self.mean_variances).all():
            raise ValueError("Group covariance eigenvalue overflow")

    def split(self, rhs):
        rhs = np.asarray(rhs, dtype=np.float64)
        if rhs.ndim not in (1, 2) or len(rhs) != len(self.group):
            raise ValueError("Expected N rows in the covariance right-hand side")
        sums = np.zeros((len(self.ids),) + rhs.shape[1:], dtype=np.float64)
        np.add.at(sums, self.group, rhs)
        expand = (slice(None),) + (None,) * (rhs.ndim - 1)
        means = (sums / self.counts[expand])[self.group]
        return rhs - means, means, self.mean_variances[self.group][expand]

    def solve(self, rhs):
        centered, means, mean_variances = self.split(rhs)
        return centered / self.variances.child + means / mean_variances

    def whiten(self, rhs):
        centered, means, mean_variances = self.split(rhs)
        return centered / np.sqrt(self.variances.child) + means / np.sqrt(mean_variances)


def gaussian_posterior(x, y, covariance, prior_center, prior_sd):
    """Solve the small coefficient system through a Cholesky factor of precision."""
    xw = covariance.whiten(x)
    yw = covariance.whiten(y)
    precision = 1 / np.square(prior_sd)
    lhs = xw.T @ xw + np.diag(precision)
    rhs = xw.T @ yw + precision * prior_center
    if not (np.isfinite(lhs).all() and np.isfinite(rhs).all()):
        raise ValueError("Nonfinite coefficient system; verify variances, prior and feature scales")
    chol = np.linalg.cholesky(lhs)
    inverse_factor = np.linalg.solve(chol, np.eye(len(lhs)))
    posterior_covariance = inverse_factor.T @ inverse_factor
    mean = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
    np.linalg.cholesky(posterior_covariance)
    if not np.isfinite(mean).all() or not np.isfinite(posterior_covariance).all():
        raise ValueError("Nonfinite Gaussian posterior")
    return mean, posterior_covariance


def candidates(p, q):
    """Accept an N×3/N×6 pair, broadcasting a single p or q for convenience."""
    for name, vector in (("p", p), ("q", q)):
        raw = np.asarray(vector)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain numeric simplex shares")
    p, q = np.atleast_2d(np.asarray(p, dtype=np.float64)), np.atleast_2d(np.asarray(q, dtype=np.float64))
    for label, x, dimension in (("p", p, 3), ("q", q, 6)):
        if (x.ndim != 2 or x.shape[1] != dimension or not np.isfinite(x).all()
                or np.any((x < 0) | (x > 1)) or np.any(abs(x.sum(axis=1) - 1) > SUM_TOLERANCE)):
            raise ValueError(f"Invalid {label} simplex candidates (expected {dimension} shares)")
    n = len(p) if len(q) == 1 else len(q)
    return np.broadcast_to(p, (n, 3)), np.broadcast_to(q, (n, 6))


@dataclass
class MixtureModel:
    model_class: str
    feature_names: tuple
    feature_center: np.ndarray
    feature_scale: np.ndarray
    near_constant: tuple
    prior: Prior
    variances: Variances
    mean: np.ndarray
    covariance: np.ndarray
    parents: dict
    observation_identity: dict

    def transform(self, p, q):
        p, q = candidates(p, q)
        _, raw = feature_matrix(p, q, self.model_class)
        return (raw - self.feature_center) / self.feature_scale

    def predict(self, p, q, *, mode="population", parent_attempt_id=None):
        """Return vectors (mean_pp, variance_pp2) for the requested prediction mode."""
        if mode not in {"population", "fresh", "parent_mean", "parent_run"}:
            raise ValueError(f"Unknown prediction mode {mode}")
        conditional = mode in {"parent_mean", "parent_run"}
        if conditional != (parent_attempt_id is not None):
            raise ValueError("Parent prediction requires an existing physical parent ID")
        p, q = candidates(p, q)
        x = self.transform(p, q)
        offset, extra = 0., 0.
        if conditional:
            parent = self.parents.get(parent_attempt_id)
            if parent is None:
                raise ValueError(f"Unknown physical parent {parent_attempt_id}")
            if not np.all(np.abs(p - parent["p"]) <= 1e-12):
                raise ValueError("Candidates must use the existing parent's requested pretraining mixture")
            x = x - parent["h"]
            offset, extra = parent["a"], parent["tau2"]
        if mode == "fresh":
            extra = self.variances.parent + self.variances.child
        elif mode == "parent_run":
            extra += self.variances.child
        mean = x @ self.mean + offset
        variance = np.einsum("ij,ij->i", x @ self.covariance, x) + extra
        if not (np.isfinite(mean).all() and np.isfinite(variance).all() and np.all(variance >= 0)):
            raise ValueError("Invalid Gaussian prediction moments")
        return mean, variance

    def parent_effect(self, parent_attempt_id):
        """Return effect mean, variance and Cov(beta, u) for a fitted parent."""
        if parent_attempt_id not in self.parents:
            raise ValueError(f"Unknown physical parent {parent_attempt_id}")
        parent = self.parents[parent_attempt_id]
        h = np.asarray(parent["h"])
        cross = -self.covariance @ h
        return float(parent["a"] - h @ self.mean), float(parent["tau2"] - h @ cross), cross

    def sample_coefficients(self, rng, count=1):
        """Draw count correlated coefficient vectors using a NumPy Generator."""
        if type(count) is not int or count < 1:
            raise ValueError("Coefficient sample count must be a positive integer")
        chol = np.linalg.cholesky(self.covariance)
        return self.mean + rng.standard_normal((count, len(self.mean))) @ chol.T

    def sample_parent_effect(self, parent_attempt_id, coefficients, rng):
        """Draw one conditional parent offset for each supplied coefficient draw."""
        parent = self.parents.get(parent_attempt_id)
        if parent is None:
            raise ValueError(f"Unknown physical parent {parent_attempt_id}")
        draws = np.asarray(coefficients, dtype=np.float64)
        if draws.ndim not in (1, 2) or draws.shape[-1] != len(self.mean) or not np.isfinite(draws).all():
            raise ValueError("Expected finite posterior coefficient draws")
        conditional_mean = parent["a"] - draws @ np.asarray(parent["h"])
        return conditional_mean + np.sqrt(parent["tau2"]) * rng.standard_normal(draws.shape[:-1])

    def evaluate_coefficients(self, p, q, coefficients):
        """Apply one coherent response surface to all candidates."""
        coefficients = np.asarray(coefficients, dtype=np.float64)
        if coefficients.shape != self.mean.shape or not np.isfinite(coefficients).all():
            raise ValueError("Expected one finite posterior coefficient vector")
        return self.transform(p, q) @ coefficients

    def record(self):
        return {"schema_version": SCHEMA_VERSION, "model_class": self.model_class, "score_units": "percentage_points",
                "source_order": SOURCE_ORDER, "observation_identity": self.observation_identity,
                "features": {"names": list(self.feature_names), "center": self.feature_center.tolist(),
                             "scale": self.feature_scale.tolist(), "near_constant": list(self.near_constant)},
                "prior": asdict(self.prior), "variances_pp2": asdict(self.variances),
                "posterior_mean": self.mean.tolist(), "posterior_covariance": self.covariance.tolist(),
                "parents": self.parents}

    @property
    def model_id(self):
        return "mixture-" + digest(self.record())

    def save(self, path):
        from scripts.run_experiment import write_json

        record = self.record()
        write_json(Path(path), {**record, "model_id": "mixture-" + digest(record)})

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_bytes())
        identity = record.pop("model_id")
        if (record.get("schema_version") != SCHEMA_VERSION or record.get("source_order") != SOURCE_ORDER
                or record.get("score_units") != "percentage_points" or identity != "mixture-" + digest(record)):
            raise ValueError("Unsupported or changed model artifact")
        model = record["model_class"]
        names, _ = feature_matrix(np.empty((0, 3)), np.empty((0, 6)), model)
        feature = record["features"]
        center, scale, mean, cov = (np.array(value, dtype=np.float64) for value in
            (feature["center"], feature["scale"], record["posterior_mean"], record["posterior_covariance"]))
        d = len(names)
        if (tuple(feature["names"]) != names or any(v.shape != (d,) for v in (center, scale, mean))
                or cov.shape != (d, d) or not all(np.isfinite(v).all() for v in (center, scale, mean, cov))
                or np.any(scale <= 0) or center[0] != 0 or scale[0] != 1 or not np.array_equal(cov, cov.T)):
            raise ValueError("Invalid persisted feature or posterior arrays")
        np.linalg.cholesky(cov)
        prior, variances = Prior(**record["prior"]), Variances(**record["variances_pp2"])
        prior.vectors(model)
        for parent in record["parents"].values():
            simplex(parent["p"], 3)
            if (np.shape(parent["h"]) != (d,) or not np.isfinite([*parent["h"], parent["a"], parent["tau2"]]).all()
                    or parent["tau2"] < 0 or type(parent["n"]) is not int or parent["n"] < 1):
                raise ValueError("Invalid persisted parent sufficient statistics")
        return cls(model, names, center, scale, tuple(feature["near_constant"]), prior,
                   variances, mean, cov, record["parents"], record["observation_identity"])


def fit_model(p, q, scores, parent_ids, *, model="joint", variances=Variances(), prior=Prior(),
              observation_identity=None, scale_floor=1e-10):
    """Return a model and unweighted/GLS design diagnostics using training data only."""
    p, q = candidates(p, q)
    y = np.asarray(scores, dtype=np.float64)
    if model not in PRODUCTS or not np.isfinite(scale_floor) or not 0 < scale_floor < 1:
        raise ValueError("Unknown feature basis or invalid feature scale floor")
    if len(p) == 0 or y.shape != (len(p),) or not np.isfinite(y).all() or np.shape(parent_ids) != (len(p),):
        raise ValueError("Fitting requires matching finite observations and physical parent IDs")
    names, raw = feature_matrix(p, q, model)
    _, center, scale = scaled_features(raw)
    near = np.std(raw - raw[0], axis=0) <= scale_floor
    near[0] = False
    scale[near] = 1
    x = (raw - center) / scale
    block = ParentCovariance(parent_ids, variances)
    mean, cov = gaussian_posterior(x, y, block, *prior.vectors(model))
    parents = {}
    for i, key in enumerate(block.ids):
        mask = block.group == i
        anchor = p[mask][0]
        if not np.all(p[mask] == anchor):
            raise ValueError(f"Inconsistent pretraining mixture in physical parent {key}")
        c = variances.parent / block.mean_variances[i]
        parents[str(key)] = {"p": anchor.tolist(), "n": int(block.counts[i]), "a": float(c * y[mask].sum()),
                             "h": (c * x[mask].sum(axis=0)).tolist(), "tau2": float(c * variances.child)}
    fitted = MixtureModel(model, names, center, scale, tuple(name for name, thin in zip(names, near) if thin),
                          prior, variances, mean, cov, parents, observation_identity or {})
    diagnostics = {"raw": svd_diagnostics(raw), "scaled": svd_diagnostics(x),
                   "gls_whitened": svd_diagnostics(block.whiten(x)), "near_constant": list(fitted.near_constant),
                   "scale_floor": scale_floor, "parent_counts": {key: obj["n"] for key, obj in parents.items()},
                   "posterior_coefficient_sd": np.sqrt(np.diag(cov)).tolist()}
    return fitted, diagnostics
