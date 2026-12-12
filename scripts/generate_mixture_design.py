"""Generate and inspect the CPU-only Stage 1 mixture design."""
import argparse
from pathlib import Path

from mixture_optimization.design import ROOT, build_design, design_analysis, read_json, reference_recipe, source_masses
from mixture_optimization.reporting import write_artifacts, write_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mixtures/stage1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/mixture_optimization/stage1")
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument("--plots-only", action="store_true", help="Render plots from an existing manifest")
    plots.add_argument("--no-plots", action="store_true", help="Generate the design without importing Matplotlib")
    args = parser.parse_args()
    if args.plots_only:
        manifest = read_json(args.output / "manifest.json")
    else:
        config = read_json(args.config)
        recipe = reference_recipe(config["reference_config"])
        masses = source_masses(recipe["architecture"]["context_length"], config.get("pretraining_token_masses"))
        manifest = build_design(config, recipe, masses)
        analysis = design_analysis(manifest)
        write_artifacts(args.output, manifest, analysis)
    if not args.no_plots:
        write_plots(args.output, manifest)
    print(f"{manifest['design_id']}  {args.output.resolve()}")


if __name__ == "__main__":
    main()
