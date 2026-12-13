"""Generate and inspect the CPU-only Stage 1 mixture design."""
import argparse
from pathlib import Path

from mixture_optimization.design import ROOT, build_design, design_analysis, read_json, reference_recipe, source_masses
from mixture_optimization.reporting import write_artifacts, write_plots


STAGE1_ARCHIVE = ROOT / "results/mixture_optimization/stage1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mixtures/stage1.json")
    parser.add_argument("--output", type=Path,
                        help="new designs default to results/mixture_optimization/stage1_capped")
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument("--plots-only", action="store_true", help="Render plots from an existing manifest")
    plots.add_argument("--no-plots", action="store_true", help="Generate the design without importing Matplotlib")
    args = parser.parse_args()
    output = args.output or (STAGE1_ARCHIVE if args.plots_only else STAGE1_ARCHIVE.with_name("stage1_capped"))
    manifest_path = output / "manifest.json"
    if args.plots_only:
        manifest = read_json(manifest_path)
    else:
        if output.resolve() == STAGE1_ARCHIVE:
            parser.error("The accepted Stage 1 archive is reserved. Choose a new --output directory.")
        from nanochat.dataloader import DEFAULT_PRETRAIN_SCHEDULING_MODE

        config = read_json(args.config)
        recipe = reference_recipe(config["reference_config"], default_scheduling_mode=DEFAULT_PRETRAIN_SCHEDULING_MODE)
        masses = source_masses(recipe["architecture"]["context_length"], config.get("pretraining_token_masses"))
        manifest = build_design(config, recipe, masses)
        if manifest_path.exists() and read_json(manifest_path)["design_id"] != manifest["design_id"]:
            parser.error("The output directory already contains a different design. Choose a new --output directory.")
        analysis = design_analysis(manifest)
        write_artifacts(output, manifest, analysis)
    if not args.no_plots:
        write_plots(output, manifest)
    print(f"{manifest['design_id']}  {output.resolve()}")


if __name__ == "__main__":
    main()
