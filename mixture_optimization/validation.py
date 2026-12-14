"""Grouped out-of-fold predictions and compact comparisons for Task C."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np

from .features import PRODUCTS
from .regression import Prior, fit_model
from .variance import VariancePolicy, fit_variances


SCHEMES = ("p_id", "parent_attempt_id", "q_id")
PRIORS = {"regular": Prior(), "strong": Prior(linear_scale=2, quadratic_scale=1, interaction_scale=.5)}


@dataclass(frozen=True)
class ValidationSettings:
    folds: int = 5
    seed: int = 4332026
    interval: float = .90
    rmse_tolerance_pp: float = .10

    def __post_init__(self):
        if (type(self.folds) is not int or self.folds < 2 or type(self.seed) is not int or self.seed < 0
                or not 0 < self.interval < 1 or not np.isfinite(self.rmse_tolerance_pp)
                or self.rmse_tolerance_pp < 0):
            raise ValueError("Invalid grouped-validation settings")


def grouped_folds(rows, key, *, folds=5, seed=4332026):
    groups = np.asarray([row[key] for row in rows], dtype=str)
    ids, counts = np.unique(groups, return_counts=True)
    k = min(folds, len(ids))
    if k < 2:
        return []
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    order = order[np.argsort(-counts[order], kind="stable")]
    loads = np.zeros(k, dtype=int)
    group_bins = [[] for _ in range(k)]
    for i in order:
        slot = int(np.argmin(loads))
        group_bins[slot].append(ids[i])
        loads[slot] += counts[i]
    return [(np.flatnonzero(~hold), np.flatnonzero(hold), group_ids) for group_ids in group_bins
            for hold in [np.isin(groups, group_ids)]]


def fit_fold(dataset, training, *, model, prior, policy):
    rows = [dataset.rows[i] for i in training]
    variances, estimate = fit_variances(rows, policy, common_cells=dataset.common_cells)
    fitted, structural = fit_model(dataset.p[training], dataset.q[training], dataset.scores()[training],
                                  dataset.groups[training], model=model, prior=prior, variances=variances)
    return fitted, structural, estimate


def grouped_predictions(fitted, dataset, held, *, include_conditional):
    p, q = dataset.p[held], dataset.q[held]
    pop, pop_var = fitted.predict(p, q)
    fresh_var = pop_var + fitted.variances.parent + fitted.variances.child
    conditional = {}
    if include_conditional:
        ids = dataset.groups[held]
        for group in np.unique(ids):
            if group in fitted.parents:
                indices = np.flatnonzero(ids == group)
                mean, var = fitted.predict(p[indices], q[indices], mode="parent_run", parent_attempt_id=group)
                conditional.update(zip(indices, zip(mean, var)))
    return [
        {"row": int(i), "attempt_id": dataset.rows[i]["attempt_id"], "actual_pp": dataset.rows[i]["scores_pp"]["overall"],
         "population_mean_pp": float(pop[k]), "population_variance_pp2": float(pop_var[k]),
         "fresh_variance_pp2": float(fresh_var[k]),
         "known_parent_mean_pp": float(conditional[k][0]) if k in conditional else None,
         "known_parent_variance_pp2": float(conditional[k][1]) if k in conditional else None}
        for k, i in enumerate(held)
    ]


def ranks(values):
    _, group, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[group]


def prediction_metrics(actual, mean, variance, interval, *, ranking=True):
    actual, mean, variance = (np.asarray(values) for values in (actual, mean, variance))
    error = actual - mean
    radius = NormalDist().inv_cdf((1 + interval) / 2) * np.sqrt(variance)
    result = {"n": len(actual), "rmse_pp": float(np.sqrt(np.mean(error**2))), "mae_pp": float(np.mean(abs(error))),
              "mean_residual_pp": float(np.mean(error)), "coverage": float(np.mean(abs(error) <= radius)),
              "mean_interval_width_pp": float(np.mean(2 * radius)),
              "out_of_range_means": int(np.count_nonzero((mean < 0) | (mean > 100))),
              "out_of_range_intervals": int(np.count_nonzero((mean - radius < 0) | (mean + radius > 100)))}
    if ranking:
        a, b = ranks(actual), ranks(mean)
        result["spearman"] = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else None
        first, second = np.triu_indices(len(actual), 1)
        order = np.sign(actual[first] - actual[second])
        predicted = np.sign(mean[first] - mean[second])
        non_ties = order != 0
        result["orderable_pairs"] = int(non_ties.sum())
        result["pairwise_agreement"] = (float(np.mean((order[non_ties] == predicted[non_ties]) +
                                                 .5 * (predicted[non_ties] == 0))) if np.any(non_ties) else None)
        threshold = np.quantile(actual, .9)
        top = actual >= threshold
        predicted_top = mean >= np.quantile(mean, .9)
        result["top_observed_region"] = {"threshold_pp": float(threshold), "n": int(top.sum()),
                                         "rmse_pp": float(np.sqrt(np.mean(error[top]**2))),
                                         "mean_residual_pp": float(np.mean(error[top])),
                                         "observed_top_recall": float(np.sum(top & predicted_top) / np.sum(top))}
    return result


def summarize_predictions(predictions, rows, interval, *, known=False):
    fields = ("known_parent_mean_pp", "known_parent_variance_pp2") if known else (
        "population_mean_pp", "fresh_variance_pp2")
    records = [r for r in predictions if r[fields[0]] is not None]
    if not records:
        return None

    def metrics(subset, ranking):
        return prediction_metrics([r["actual_pp"] for r in subset], [r[fields[0]] for r in subset],
                                  [r[fields[1]] for r in subset], interval, ranking=ranking)

    result = metrics(records, True)
    for key in ("parent_attempt_id", "p_id", "q_id", "tranche", "stratum"):
        groups = defaultdict(list)
        for record in records:
            group = rows[record["row"]].get(key)
            groups[group if group is not None else "unlabeled"].append(record)
        result[f"by_{key}"] = {group: metrics(items, False) for group, items in groups.items()}
    return result


def prediction_by_availability(predictions, interval):
    actual, mean, variance = [], [], []
    known = 0
    for row in predictions:
        actual.append(row["actual_pp"])
        if row["known_parent_mean_pp"] is None:
            mean.append(row["population_mean_pp"])
            variance.append(row["fresh_variance_pp2"])
        else:
            known += 1
            mean.append(row["known_parent_mean_pp"])
            variance.append(row["known_parent_variance_pp2"])
    return {**prediction_metrics(actual, mean, variance, interval), "known_parent_n": known,
            "unseen_parent_n": len(actual) - known}


def cross_validate(dataset, *, settings=ValidationSettings(), policy=VariancePolicy(),
                   models=tuple(PRODUCTS), priors=None):
    """Compare on identical folds; predictions from held-out q can also use known parents."""
    priors = PRIORS if priors is None else priors
    folds_by_scheme = {key: grouped_folds(dataset.rows, key, folds=settings.folds, seed=settings.seed)
                       for key in SCHEMES}
    coverage = {key: {"n": len(dataset.rows), "groups": len({r[key] for r in dataset.rows}), "folds": len(folds),
                      "status": "available" if folds else "insufficient_distinct_groups"}
                for key, folds in folds_by_scheme.items()}
    comparisons, out_of_fold = [], {}
    for model in models:
        for prior_name, prior in priors.items():
            config = f"{model}/{prior_name}"
            record = {"model": model, "prior_name": prior_name, "prior": asdict(prior), "schemes": {}}
            out_of_fold[config] = {}
            for scheme, folds in folds_by_scheme.items():
                combined, details = [], []
                for i, (train, test, held_groups) in enumerate(folds):
                    fitted, structural, estimate = fit_fold(dataset, train, model=model, prior=prior, policy=policy)
                    predictions = grouped_predictions(fitted, dataset, test, include_conditional=scheme == "q_id")
                    combined.extend({**prediction, "fold": i} for prediction in predictions)
                    details.append({"train_n": len(train), "test_n": len(test), "held_groups": held_groups,
                                    "training_parents": len(fitted.parents), "training_rank": structural["gls_whitened"]["rank"],
                                    "fitted_variances_pp2": estimate["estimated_pp2"],
                                    "repeat_df": estimate["child"]["df"], "matched_parent_df": estimate["parent"]["df"]})
                if combined:
                    record["schemes"][scheme] = {"folds": details,
                        "population_with_fresh_run_intervals": summarize_predictions(combined, dataset.rows, settings.interval),
                        "known_parent": summarize_predictions(combined, dataset.rows, settings.interval, known=True)}
                    if scheme == "q_id":
                        record["schemes"][scheme]["predictive_by_parent_availability"] = prediction_by_availability(
                            combined, settings.interval)
                    out_of_fold[config][scheme] = combined
            rmse = [s["population_with_fresh_run_intervals"]["rmse_pp"] for s in record["schemes"].values()]
            record["mean_scheme_rmse_pp"] = float(np.mean(rmse)) if rmse else None
            comparisons.append(record)
    valid = [item for item in comparisons if item["mean_scheme_rmse_pp"] is not None]
    selected = None
    if valid:
        threshold = min(item["mean_scheme_rmse_pp"] for item in valid) + settings.rmse_tolerance_pp
        eligible = [item for item in valid if item["mean_scheme_rmse_pp"] <= threshold]
        chosen = min(eligible, key=lambda item: (list(PRODUCTS).index(item["model"]), item["mean_scheme_rmse_pp"],
                                                 item["prior_name"]))
        selected = {"model": chosen["model"], "prior_name": chosen["prior_name"]}
    return {"settings": asdict(settings), "schemes": coverage, "comparisons": comparisons,
            "selected": selected, "selection_metric": "equal-weight mean scheme RMSE (population point predictions)",
            "selection_note": "Out-of-fold metrics used for model selection are not an independent final test."}, out_of_fold
