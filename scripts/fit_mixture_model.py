"""Fit the CPU-only Task C response surface from a frozen Task B export."""
import argparse
from dataclasses import replace
from pathlib import Path

from numpy.linalg import LinAlgError

from mixture_optimization.analysis import write_analysis
from mixture_optimization.observations import load_observations
from mixture_optimization.regression import Prior, Variances, fit_model
from mixture_optimization.synthetic import synthetic_snapshot
from mixture_optimization.validation import PRIORS, ValidationSettings, cross_validate
from mixture_optimization.variance import VariancePolicy, fit_variances
from scripts.run_experiment import write_json


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--observations", type=Path, help="Task B observations.json")
    source.add_argument("--synthetic", action="store_true", help="Generate clearly labeled synthetic inputs")
    cli.add_argument("--output", type=Path, required=True, help="New or empty destination directory")
    cli.add_argument("--campaign-state", type=Path, help="Task B campaign.json to pin data and verify adaptive assignments")
    cli.add_argument("--manifest", type=Path, help="Optional additional check against the reviewed manifest")
    cli.add_argument("--data-id", help="Expected frozen data identity")
    cli.add_argument("--model", default="auto", choices=("auto", "linear", "separable", "joint"))
    cli.add_argument("--prior", default="compare", choices=("compare", "regular", "strong", "custom"))
    for name in ("intercept-center", "intercept-scale", "linear-scale", "quadratic-scale", "interaction-scale"):
        cli.add_argument("--" + name, type=float)
    cli.add_argument("--variance-mode", default="shrink", choices=("fixed", "shrink"))
    cli.add_argument("--parent-variance", type=float, help="Configured fallback or fixed parent variance (pp²)")
    cli.add_argument("--child-variance", type=float, help="Configured fallback or fixed SFT variance (pp²)")
    cli.add_argument("--parent-prior-df", type=float, default=0, help="Optional shrinkage weight on the parent reference")
    cli.add_argument("--child-prior-df", type=float, default=0, help="Optional shrinkage weight on the SFT reference")
    cli.add_argument("--min-parent-df", type=int, default=2)
    cli.add_argument("--min-child-df", type=int, default=4)
    cli.add_argument("--min-child-variance", type=float, default=.01)
    cli.add_argument("--folds", type=int, default=5)
    cli.add_argument("--seed", type=int, default=4332026, help="Grouped folds and synthetic fixture seed")
    cli.add_argument("--interval", type=float, default=.90, help="Central predictive interval coverage target")
    cli.add_argument("--rmse-tolerance", type=float, default=.10, help="Preference for simplicity, in pp")
    cli.add_argument("--no-cv", action="store_true")
    cli.add_argument("--no-plots", action="store_true")
    return cli


def run(args):
    validation = ValidationSettings(args.folds, args.seed, args.interval, args.rmse_tolerance)
    if not args.synthetic and (args.parent_variance is None or args.child_variance is None):
        raise ValueError("Specify --parent-variance and --child-variance for fixed values or sparse-data fallbacks")
    defaults = Variances()
    reference = Variances(defaults.parent if args.parent_variance is None else args.parent_variance,
                          defaults.child if args.child_variance is None else args.child_variance)
    policy = VariancePolicy(args.variance_mode, reference,
                            args.child_prior_df, args.parent_prior_df, args.min_child_df, args.min_parent_df,
                            args.min_child_variance)
    overrides = {name: getattr(args, name) for name in Prior.__dataclass_fields__ if getattr(args, name) is not None}
    if overrides and args.prior != "custom":
        raise ValueError("Coefficient prior overrides require --prior custom")
    if args.prior == "custom":
        custom = replace(Prior(), **overrides)
        custom.vectors("joint")
        priors = {"custom": custom}
    else:
        priors = PRIORS if args.prior == "compare" else {args.prior: PRIORS[args.prior]}
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    if args.synthetic and (args.data_id or args.campaign_state or args.manifest):
        raise ValueError("Synthetic input cannot be combined with a production state or data identity")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.observations
    if args.synthetic:
        path = args.output / "synthetic_observations.json"
        write_json(path, synthetic_snapshot(args.seed))
    data = load_observations(path, manifest_path=args.manifest, campaign_state=args.campaign_state, data_id=args.data_id)
    if not data.rows:
        write_json(args.output / "diagnostics.json", {"schema_version": 1, "observation_identity": data.identity,
                   "observations": 0, "exclusions": data.exclusions, "status": "no_compatible_observations"})
        raise ValueError("No compatible production observations; see diagnostics.json for exclusions")

    cv, predictions = (None, {}) if args.no_cv else cross_validate(data, settings=validation, policy=policy, priors=priors)
    model = "linear" if args.model == "auto" else args.model
    prior_name = next(iter(priors))
    if cv and cv["selected"]:
        if args.model == "auto":
            model, prior_name = cv["selected"]["model"], cv["selected"]["prior_name"]
        else:
            comparable = [rec for rec in cv["comparisons"] if rec["model"] == model
                          and rec["mean_scheme_rmse_pp"] is not None]
            prior_name = min(comparable, key=lambda rec: (rec["mean_scheme_rmse_pp"], rec["prior_name"]))["prior_name"]
    variances, estimate = fit_variances(data.rows, policy, common_cells=data.common_cells)
    fitted, structure = fit_model(data.p, data.q, data.scores(), data.groups, model=model, prior=priors[prior_name],
                                  variances=variances, observation_identity=data.identity)
    write_analysis(args.output, data, fitted, structure, estimate, cv, predictions.get(f"{model}/{prior_name}", {}),
                   prior_name, interval=args.interval, plot=not args.no_plots)
    print(f"{model}/{prior_name} from {len(data.rows)} {'synthetic ' if data.identity['synthetic'] else ''}"
          f"observations -> {args.output / 'model.json'}")


def main():
    cli = parser()
    try:
        run(cli.parse_args())
    except (ValueError, KeyError, TypeError, OSError, LinAlgError) as error:
        cli.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
