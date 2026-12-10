"""Plot the baseline size / SFT-budget sweep from its aggregate CSV."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/baselines/baselines.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/baselines/baselines.png"))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with args.csv.open() as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "completed"]
    if not rows:
        raise SystemExit("No completed experiments to plot yet.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for fraction in sorted({float(r["sft_target_fraction"]) for r in rows}):
        group = sorted((r for r in rows if float(r["sft_target_fraction"]) == fraction),
                       key=lambda r: int(r["depth"]))
        axes[0].plot([int(r["depth"]) for r in group], [100 * float(r["overall"]) for r in group],
                     marker="o", label=f"SFT {fraction:.0%}")
    for depth in sorted({int(r["depth"]) for r in rows}):
        group = sorted((r for r in rows if int(r["depth"]) == depth),
                       key=lambda r: float(r["sft_target_fraction"]))
        axes[1].plot([100 * float(r["sft_target_fraction"]) for r in group],
                     [100 * float(r["overall"]) for r in group], marker="o", label=f"d{depth}")
    for ax, xlabel in zip(axes, ["Model depth", "SFT share of B (%)"]):
        ax.set(xlabel=xlabel, ylabel="Official validation score (%)")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
