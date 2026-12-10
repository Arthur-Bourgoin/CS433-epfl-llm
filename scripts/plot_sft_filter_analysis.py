"""Generate static research figures from sft_filter_analysis.json."""

import argparse
import json
from pathlib import Path
import resource
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


NAME = {"gsm8k": "GSM8K", "tinygsm": "TinyGSM", "metamathqa": "MetaMathQA",
        "mbpp": "MBPP", "magicoder": "Magicoder", "smoltalk": "SmolTalk"}


def joint_distribution(result, target):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True, constrained_layout=True)
    wider = result["common_thresholds"]["inspection_pair"]
    for row, source in zip(axes, (s for s in result["sources"] if "histograms" in s)):
        vmax = max(2, np.max(source["histograms"]["all"]))
        for ax, subset in zip(row, ("all", "truncated")):
            grid = np.array(source["histograms"][subset]).T
            image = ax.imshow(np.ma.masked_equal(grid, 0), origin="lower", extent=[0, 1, 0, 1],
                              aspect="auto", cmap="viridis", norm=LogNorm(vmin=1, vmax=vmax))
            for a, b, color, label in ((0.05, 0.10, "#e33e63", "Initial pair"),
                                       (wider["alpha"], wider["beta"], "#4079d3", "Broader pair")):
                ax.plot([0, a, a], [b, b, 0], color=color, lw=1.5, label=label)
            ax.set_title(f"{NAME[source['source']]} · {subset}")
        fig.colorbar(image, ax=list(row), label="Conversations per bin (log)")
    axes[0, 0].legend(loc="center right", framealpha=0.95)
    fig.supxlabel("Retained supervision density")
    fig.supylabel("Retained share of original supervision")
    fig.suptitle("Where truncation reduces assistant supervision · T = 1024", fontsize=15)
    fig.savefig(target, dpi=165)
    plt.close(fig)


def heatmaps(result, target):
    alphas, betas = result["alphas"], result["betas"]
    wider = result["common_thresholds"]["inspection_pair"]
    fig, axes = plt.subplots(3, 4, figsize=(17, 12), layout="constrained")
    pairs = axes.reshape(6, 2)
    for (left, right), source in zip(pairs, result["sources"]):
        rows = {(r["alpha"], r["beta"]): r for r in source["sweep"] if r["strategy"] == "and"}
        for ax, field, title in (
            (left, "removed_content_tokens_pct", "Content removed (%)"),
            (right, "removed_supervised_targets_pct", "Supervision removed (%)"),
        ):
            values = np.array([[rows[a, b][field] for b in betas] for a in alphas])
            image = ax.imshow(values, origin="lower", aspect="auto", cmap="cividis", vmin=0,
                              vmax=max(0.000001, float(values.max())))
            if values.max() == 0:
                ax.text(4, 3.5, "All zero", color="white", ha="center", va="center")
            ax.scatter(betas.index(0.10), alphas.index(0.05), marker="o", s=38,
                       facecolor="none", edgecolor="#e75291", linewidth=1.8)
            ax.scatter(betas.index(wider["beta"]), alphas.index(wider["alpha"]),
                       marker="x", s=38, color="#ef75a6", linewidth=1.8)
            ax.set_title(f"{NAME[source['source']]} · {title}", fontsize=10)
            ax.set_xticks(range(len(betas)), [f"{b:g}" for b in betas], rotation=50, fontsize=8)
            ax.set_yticks(range(len(alphas)), [f"{a:g}" for a in alphas], fontsize=8)
            if values.max() > 0:
                fig.colorbar(image, ax=ax, shrink=0.84, format="%.3g")
    fig.supxlabel("Retention threshold β")
    fig.supylabel("Density threshold α")
    fig.suptitle("AND gate plus zero-supervision removal · ○ initial, × broader · independent color scales", fontsize=15)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def pareto_curves(result, target):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, source in zip(axes.flat, result["sources"]):
        rows = [r for r in source["sweep"] if r["removed_supervised_targets_pct"] <= 1]
        for is_and, label, c in ((True, "AND grid", "#75a4c4"), (False, "Reference rules", "#b3a5a0")):
            subset = [r for r in rows if (r["strategy"] == "and") == is_and]
            ax.scatter([r["removed_supervised_targets_pct"] for r in subset],
                       [r["removed_content_tokens_pct"] for r in subset], s=12, color=c, alpha=0.75, label=label)
        n, m = source["retained_supervised_targets"], source["retained_content_tokens"]
        for key, label, color in (("pareto_and_with_controls", "AND frontier", "#156082"),
                                  ("pareto_all", "All-rule frontier", "#ad493c")):
            points = [(100 * r["removed_supervised_targets"] / n, 100 * r["removed_content_tokens"] / m)
                      for r in source[key] if 100 * r["removed_supervised_targets"] / n <= 1]
            x, y = zip(*points)
            ax.plot(x, y, marker=".", color=color, linewidth=1.25, label=label)
        ax.set_title(NAME[source["source"]])
        ax.grid(alpha=0.23)
        highest = max(r["removed_content_tokens_pct"] for r in rows)
        if highest:
            ax.set_ylim(-0.06 * highest, 1.10 * highest)
        else:
            ax.set_ylim(-0.01, 0.08)
        ax.set_xlim(left=-0.01 * max(0.01, ax.get_xlim()[1]))
        ax.ticklabel_format(style="plain", useOffset=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[0].legend(handles, labels, fontsize=8, loc="upper right")
    fig.supxlabel("Retained supervised targets removed (%) · zoom to loss ≤ 1%")
    fig.supylabel("Retained content tokens removed (%)")
    fig.suptitle("Pareto trade-offs by source · higher removes more content, left loses less supervision", fontsize=15)
    fig.savefig(target, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/sft/sft_filter_analysis.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/sft/plots"))
    args = parser.parse_args()
    start = time.monotonic()
    result = json.loads(args.input.read_text())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    joint_distribution(result, out / "density_retention.png")
    heatmaps(result, out / "threshold_heatmaps.png")
    pareto_curves(result, out / "pareto_tradeoffs.png")
    print(json.dumps({"plot_seconds": time.monotonic() - start,
                      "plot_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}))


if __name__ == "__main__":
    main()
