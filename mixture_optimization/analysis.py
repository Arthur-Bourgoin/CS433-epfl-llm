"""Descriptive analysis, sensitivity checks and report output for fitted Task C models."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

from scripts.run_experiment import write_json
from .observations import SCORES
from .regression import Variances, fit_model
from .validation import ranks


def describe(values):
    if not len(values):
        return {"n": 0}
    values = np.asarray(values, dtype=np.float64)
    quantiles = np.quantile(values, [0, .1, .5, .9, 1])
    return {"n": len(values), "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            **dict(zip(("min", "p10", "median", "p90", "max"), quantiles.tolist()))}


def exposures(rows, source_order, pretraining_aliases=None):
    buckets = defaultdict(list)
    for row in rows:
        for report, metric, vector, names in (
                ("pretrain_exposure", "actual_input_proportion", "p", source_order["pretraining"]),
                ("sft_exposure", "actual_content_proportion", "q", source_order["sft"]),
                ("sft_exposure", "actual_supervised_proportion", "q", source_order["sft"])):
            records = (row.get(report) or {}).get("sources", {})
            for index, name in enumerate(names):
                if vector == "p" and pretraining_aliases is not None:
                    keys = [pretraining_aliases[name]] if pretraining_aliases[name] in records else []
                else:
                    # The legacy export can be inspected without its campaign state.
                    keys = [key for key in records if key == name or (vector == "p" and key.startswith(name + "_"))]
                label = f"{report}/{metric}/{name}"
                value = records[keys[0]].get(metric) if len(keys) == 1 else None
                if type(value) in (float, int) and np.isfinite(value):
                    buckets[label].append(100 * (value - row[vector][index]))
                else:
                    buckets[label]  # Count missing separately from measured zero.
    return {key: {"realized_minus_requested_pp": describe(values), "missing": len(rows) - len(values)}
            for key, values in sorted(buckets.items())}


def domain_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        for phase, domains in (row.get("domain_losses") or {}).items():
            for domain, metrics in domains.items():
                for metric, value in metrics.items():
                    if metric in {"cross_entropy", "bits_per_byte", "bpb"} and type(value) in (int, float) and np.isfinite(value):
                        groups[f"{phase}/{domain}/{metric}"].append(value)
    return {key: describe(values) for key, values in sorted(groups.items())}


def sensitivity(dataset, fitted, reference):
    p, q, y, groups = dataset.p, dataset.q, dataset.scores(), dataset.groups
    default_mean, default_var = fitted.predict(p, q)
    k = fitted.variances
    scenarios = {"configured_reference": Variances(**reference), "zero_parent": Variances(0, k.child),
                 "higher_parent": Variances(max(2*k.parent, reference["parent"]), k.child),
                 "half_child": Variances(k.parent, .5*k.child), "double_child": Variances(k.parent, 2*k.child)}
    results = {}
    base_best = int(np.argmax(default_mean))
    for label, variances in scenarios.items():
        alternate, _ = fit_model(p, q, y, groups, model=fitted.model_class, prior=fitted.prior, variances=variances)
        mean, var = alternate.predict(p, q)
        results[label] = {"variances_pp2": asdict(variances), "mean_absolute_change_pp": float(np.mean(abs(mean - default_mean))),
                          "max_absolute_change_pp": float(np.max(abs(mean - default_mean))),
                          "mean_population_sd_pp": float(np.mean(np.sqrt(var))),
                          "mean_population_sd_change_pp": float(np.mean(np.sqrt(var) - np.sqrt(default_var))),
                          "mean_fresh_sd_pp": float(np.mean(np.sqrt(var + variances.parent + variances.child))),
                          "top_observed_candidate_attempt_id": dataset.rows[int(np.argmax(mean))]["attempt_id"],
                          "mean_at_reference_best_candidate_pp": float(mean[base_best])}
    return results


def describe_campaign(dataset, fitted, interval):
    rows = dataset.rows
    tranches = {key: {"planned": sum(r["tranche"] == key for r in dataset.planned_children.values()),
                      "complete": sum(r["tranche"] == key for r in rows),
                      "complete_stage1": sum(r["tranche"] == key and r["stage"] == 1 for r in rows)}
                for key in ("mandatory", "optional")}
    mean, var = fitted.predict(dataset.p, dataset.q)
    radius = NormalDist().inv_cdf((1 + interval) / 2) * np.sqrt(var)
    rank = np.argsort(-dataset.scores(), kind="stable")
    expected = int(np.argmax(mean))
    benchmark_summary = {}
    overall_ranks = ranks(dataset.scores())
    for metric in SCORES:
        values = dataset.scores(metric)
        best = int(np.argmax(values))
        subset_ranks = ranks(values)
        benchmark_summary[metric] = {**describe(values), "highest_observed_attempt_id": rows[best]["attempt_id"],
            "spearman_with_overall": float(np.corrcoef(overall_ranks, subset_ranks)[0, 1])
            if np.std(overall_ranks) and np.std(subset_ranks) else None}

    def recipe(i):
        row = rows[i]
        keys = ("logical_experiment_id", "attempt_id", "scoring_attempt_id", "parent_id", "parent_attempt_id",
                "p_id", "p", "q_id", "q", "anchor", "tranche", "scores_pp", "checkpoint_payload_retained",
                "checkpoint_retention", "checkpoint")
        return {**{key: row.get(key) for key in keys}, "population_mean_pp": float(mean[i]),
                "population_sd_pp": float(np.sqrt(var[i]))}

    return {"observations": len(rows), "distinct_p": len({r["p_id"] for r in rows}),
            "distinct_q": len({r["q_id"] for r in rows}), "physical_parents": len(fitted.parents),
            "tranches": tranches, "score_summary_pp": benchmark_summary,
            "best_observed_runs": [recipe(i) for i in rank[:10]],
            "best_reportedly_retained_runs": [recipe(i) for i in rank if rows[i].get("checkpoint_payload_retained") is True][:10],
            "highest_fitted_mean_among_observed_mixtures": recipe(expected),
            "domain_losses": domain_summary(rows), "exposure": exposures(
                rows, dataset.identity["source_order"], dataset.identity.get("pretraining_aliases")),
            "out_of_range_population_means": int(np.count_nonzero((mean < 0) | (mean > 100))),
            "out_of_range_population_intervals": int(np.count_nonzero((mean - radius < 0) | (mean + radius > 100)))}


def plots(output, cross_validation, predictions, *, synthetic):
    """Make PNG plots from selected out-of-fold predictions using the dev dependency."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not predictions:
        return []
    figure, grid = plt.subplots(2, len(predictions), figsize=(4.5 * len(predictions), 7.5), squeeze=False)
    for col, (scheme, rows) in enumerate(predictions.items()):
        x = np.array([row["population_mean_pp"] if row["known_parent_mean_pp"] is None
                      else row["known_parent_mean_pp"] for row in rows])
        y = np.array([row["actual_pp"] for row in rows])
        axes = grid[:, col]
        low, high = min(x.min(), y.min()), max(x.max(), y.max())
        axes[0].plot([low, high], [low, high], color="0.5", linestyle="--")
        axes[0].scatter(x, y, s=12, alpha=.5)
        axes[0].set(title=scheme, xlabel="Predicted score (pp)", ylabel="Observed score (pp)")
        interval = cross_validation["settings"]["interval"]
        sigma = np.sqrt([r["fresh_variance_pp2"] if r["known_parent_variance_pp2"] is None
                         else r["known_parent_variance_pp2"] for r in rows])
        z = (y - x) / sigma
        axes[1].scatter(x, z, s=12, alpha=.5)
        bound = NormalDist().inv_cdf((1 + interval) / 2)
        for h in (0, -bound, bound):
            axes[1].axhline(h, color="0.5", linestyle="--")
        axes[1].set(xlabel="Predicted score (pp)", ylabel="Residual / predictive SD")
    figure.suptitle("Synthetic grouped validation" if synthetic else "Grouped validation")
    figure.tight_layout()
    path = output / "validation.png"
    figure.savefig(path, dpi=145)
    plt.close(figure)
    return [path.name]


def report(diag):
    identity, desc = diag["observation_identity"], diag["campaign"]
    synthetic = identity["synthetic"]
    out = ["# Task C — " + ("Synthetic demonstration" if synthetic else "Production observations"), ""]
    if synthetic:
        out += ["These scores come from an artificial Gaussian polynomial and carry no evidence about the LLM.", ""]
    out += [f"Campaign `{identity['campaign_id']}`, design `{identity['design_id']}`. "
            f"Pretraining scheduler `{identity['pretraining_scheduling_mode']}`.", "",
            f"{desc['observations']} compatible observations across {desc['physical_parents']} physical parents, "
            f"{desc['distinct_p']} requested p mixtures and {desc['distinct_q']} requested q mixtures. "
            f"The exclusion ledger contains {len(diag['exclusions'])} records.",
            "", "| Tranche | Planned in available manifest | All compatible | Stage 1 compatible |",
            "|---|---:|---:|---:|"]
    for key, value in desc["tranches"].items():
        out.append(f"| {key} | {value['planned']} | {value['complete']} | {value['complete_stage1']} |")
    out += ["", f"Fitted model **{diag['model_class']} / {diag['selected_prior']}** "
            f"(GLS feature rank {diag['structure']['gls_whitened']['rank']}/{len(diag['features']['names'])}). "
            "Rank and conditioning describe the design. Priors can regularize directions weakly informed by observations.",
            "", "## Matched variance estimates in pp²", "", "| Component | Raw | Fitted | Groups | df | Fit source |",
            "|---|---:|---:|---:|---:|---|"]
    variance = diag["variance"]
    for key in ("parent", "child"):
        info = variance[key]
        raw = "—" if info["raw_pp2"] is None else f"{info['raw_pp2']:.4f}"
        out.append(f"| {key} | {raw} | {variance['estimated_pp2'][key]:.4f} | {info['groups']} | {info['df']} | "
                   f"{info['fit_source'].replace('_', ' ')} |")
    out += ["", "Parent contrasts use matched common q and subtract conditional SFT noise. "
            "The small number of independent parent contrasts limits precision. "
            "Prediction intervals condition on the fitted variances and selected model.",
            "", "## Grouped model comparison", "", "| Model / prior | Mean RMSE | p holdout | Parent holdout | q holdout | q on known parent |",
            "|---|---:|---:|---:|---:|---:|"]
    cv = diag["cross_validation"]
    if cv is not None:
        for record in cv["comparisons"]:
            fields = [record["mean_scheme_rmse_pp"]]
            for key in ("p_id", "parent_attempt_id", "q_id"):
                fields.append(record["schemes"].get(key, {}).get("population_with_fresh_run_intervals", {}).get("rmse_pp"))
            known = record["schemes"].get("q_id", {}).get("known_parent")
            fields.append(known["rmse_pp"] if known else None)
            values = " | ".join("—" if v is None else f"{v:.3f}" for v in fields)
            out.append(f"| {record['model']} / {record['prior_name']} | {values} |")
        unavailable = [key for key, value in cv["schemes"].items() if value["status"] != "available"]
        out += ["", "RMSE in pp. Metrics used for model selection describe these folds. Generalization needs a separate test."]
        if unavailable:
            out += [f"Insufficient distinct groups for {', '.join(unavailable)}."]
    else:
        out.append("| Grouped validation disabled | — | — | — | — | — |")
    observed = desc["best_observed_runs"][0]
    expected = desc["highest_fitted_mean_among_observed_mixtures"]
    out += ["", "## Best observed runs and fitted expectations", "",
            f"Highest observed run **{observed['scores_pp']['overall']:.3f} pp**, "
            f"`{observed['attempt_id']}`, p={observed['p']}, q={observed['q']}.",
            f"Highest fitted population mean among observed mixtures **{expected['population_mean_pp']:.3f} pp** "
            f"(posterior SD {expected['population_sd_pp']:.3f}), p={expected['p']}, q={expected['q']}.",
            "The fitted comparison covers observed mixtures. The surrogate alone cannot establish the optimum.",
            "", "| Retained according to export | Official overall pp |", "|---|---:|"]
    for row in desc["best_reportedly_retained_runs"][:5]:
        out.append(f"| `{row['attempt_id']}` | {row['scores_pp']['overall']:.3f} |")
    if not desc["best_reportedly_retained_runs"]:
        out.append("| No checkpoint marked retained | — |")
    out += ["", "## Diagnostics", "",
            "See `diagnostics.json` for interval coverage, widths, ranking, group residuals, subset scores, "
            "domain losses, requested-versus-realized exposure, and variance sensitivity on the observed mixtures.",
            f"Population predictions outside 0–100 at observed mixtures: {desc['out_of_range_population_means']} means "
            f"and {desc['out_of_range_population_intervals']} intervals. Gaussian predictions are unbounded.",
            "For q holdouts, interval coverage by parent availability combines conditional intervals on known parents "
            "with fresh-run intervals on unseen parents.",
            "", diag["plot_status"], ""]
    for name in diag["plots"]:
        out += [f"![Out-of-fold predictions and residuals]({name})", ""]
    return "\n".join(out)


def write_analysis(output, dataset, fitted, structure, estimate, cv, predictions, selected_prior, *, interval, plot):
    output = Path(output)
    desc = describe_campaign(dataset, fitted, interval)
    if not plot or not predictions:
        paths, status = [], "Plots require enabled plotting and available grouped predictions."
    else:
        try:
            paths = plots(output, cv, predictions, synthetic=dataset.identity["synthetic"])
            status = "The figure uses out-of-fold predictions, conditional on known parents for q holdouts when available."
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            paths, status = [], "Install the existing Matplotlib dev dependency to render the validation figure."
    diag = {"schema_version": 1, "observation_identity": dataset.identity, "model_id": fitted.model_id,
            "model_class": fitted.model_class, "selected_prior": selected_prior, "structure": structure,
            "features": fitted.record()["features"], "variance": estimate,
            "variance_sensitivity": sensitivity(dataset, fitted, estimate["policy"]["reference"]),
            "cross_validation": cv, "exclusions": dataset.exclusions, "campaign": desc, "plots": paths, "plot_status": status}
    write_json(output / "diagnostics.json", diag)
    if predictions:
        write_json(output / "out_of_fold.json", predictions)
    fitted.save(output / "model.json")
    (output / "report.md").write_text(report(diag))
    return diag
