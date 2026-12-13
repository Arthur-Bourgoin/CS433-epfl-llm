"""Plot the measured convergence of both pretraining schedulers."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [row for row in json.loads(args.results.read_text())["data"] if row["world"] == 1]
    names = list(dict.fromkeys(row["mixture"] for row in records))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True)
    colors = {"fetched": "#a34517", "crop_compensated": "#15688a"}
    labels = {"fetched": "Fetched", "crop_compensated": "Crop-compensated"}
    floor = .001
    for name, ax in zip(names, axes.flat):
        matches = [row for row in records if row["mixture"] == name]
        title = " / ".join(f"{100 * source['requested_proportion']:.2f}".rstrip("0").rstrip(".")
                           for source in matches[0]["checkpoints"][0]["sources"].values())
        for row in matches:
            checkpoints = row["checkpoints"]
            filtered = row["sample"] != "original"
            ax.loglog([r["generated_positions"] / 1e6 for r in checkpoints],
                      [max(floor, r["error_inf_pp"]) for r in checkpoints],
                      marker="o" if not filtered else "s", markersize=4, linewidth=1.4,
                      color=colors[row["mode"]], linestyle="--" if filtered else "-")
        ax.scatter([10, 50], [1, .5], color="black", marker="_", s=70, zorder=4)
        ax.set_title(title)
        ax.grid(alpha=.23, which="both")
        ax.set_xticks([.1, 1, 5, 10, 50], labels=["0.1", "1", "5", "10", "50"])
    for ax in axes[:, 0]:
        ax.set_ylabel("Largest source share error (pp)")
    for ax in axes[1]:
        ax.set_xlabel("Generated input positions (millions)")
    handles = [plt.Line2D([], [], color=color, label=labels[mode]) for mode, color in colors.items()]
    handles += [plt.Line2D([], [], color="0.4", linestyle="--", label="FineWeb ≤1,024 tokens"),
                plt.Line2D([], [], color="black", marker="_", linestyle="none", label="Accuracy targets")]
    axes[0, -1].legend(handles=handles, loc="lower left", fontsize=8)
    fig.suptitle("Crop compensation on official dataset samples\nRequested FineWeb / FineMath / CodeParrot (%)", fontsize=13)
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
