"""Plot measured CPU tensor-loader time and memory without rerunning validation."""
import argparse
import json
from pathlib import Path
from statistics import median


MODES = {
    "fetched": ("Fetched", "#a34517"),
    "crop_compensated": ("Crop-compensated", "#824889"),
    "capped_crop_compensated": ("Capped", "#126b85"),
}
NAMES = {"balanced": "Balanced", "web40_code60": "40/0/60", "web20_code80": "20/0/80",
         "web60_math20_code20": "60/20/20", "pure_web": "Pure FineWeb", "pure_code": "Pure CodeParrot"}


def short_rate(run):
    points = run["checkpoints"][1:]
    return 16384 * sum(x["window_batches"] for x in points) / sum(x["window_seconds"] for x in points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    short = json.loads((directory / "short.json").read_text())["runs"]
    long = json.loads((directory / "long.json").read_text())["runs"]
    names = list(dict.fromkeys(row["name"] for row in short))
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    for i, (mode, (label, color)) in enumerate(MODES.items()):
        rates = [[short_rate(r) / 1e3 for r in short if (r["mode"], r["name"]) == (mode, name)
                  and r["status"] == "completed"] for name in names]
        bars = [median(v) if v else 0 for v in rates]
        bounds = [[m-min(v) if v else 0 for m, v in zip(bars, rates)],
                  [max(v)-m if v else 0 for m, v in zip(bars, rates)]]
        ax.bar([j + .24*(i-1) for j in range(len(names))], bars, yerr=bounds, width=.23, capsize=2, color=color, label=label)
    ax.set_xticks(range(len(names)), [NAMES[n] for n in names])
    ax.set_ylabel("Input positions/s (thousands)")
    ax.set_title("CPU throughput after warm-up • medians and repetition ranges")
    ax.legend()
    fig.savefig(directory / "throughput.png", dpi=150)
    plt.close(fig)

    for filename, ylabel, label, line_names, yvalues in (
            ("memory.png", "Memory (MiB)", "CPU loader memory", ("Peak sampled RSS", "Estimated document storage"),
             lambda row: ((row["peak_sampled_rss_bytes"] / 1024**2, "-"),
                          (row["memory_estimate"]["estimated_physical_buffer_bytes"] / 1024**2, "--"))),
            ("buffer_mass.png", "Outstanding positions (millions)", "Physical and capped buffer mass",
             ("Physical tokens", "Capped credit"),
             lambda row: ((row["stats"]["totals"]["buffered_tokens"] / 1e6, "-"),
                          (row["stats"]["totals"]["capped_buffered_tokens"] / 1e6, "--"))),
            ("window_throughput.png", "Input positions/s (thousands)", "CPU throughput by window", (),
             lambda row: ((row["positions_per_second"] / 1e3, "-"),))):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, constrained_layout=True)
        for ax, name in zip(axes, ("balanced", "web20_code80")):
            for r in long:
                if r["name"] != name or not r["checkpoints"]:
                    continue
                points = r["checkpoints"]
                mode, color = MODES[r["mode"]]
                x = [p["generated_positions"] / 1e6 for p in points]
                for i, series in enumerate(zip(*(yvalues(p) for p in points))):
                    ax.plot(x, [v for v, _ in series], series[0][1], marker="o", markersize=3,
                            color=color, label=mode if i == 0 else None)
                if r["status"] != "completed":
                    ax.scatter(x[-1], yvalues(points[-1])[0][0], marker="x", color=color, s=55)
            ax.set_title(NAMES[name])
            ax.set_xlabel("Generated input positions (millions)")
            ax.grid(alpha=.2)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=8)
        styles = [Line2D([0], [0], color="0.25", linestyle=style, label=name)
                  for style, name in zip(("-", "--"), line_names)]
        if any(r["status"] != "completed" for r in long):
            styles.append(Line2D([0], [0], color="0.25", linestyle="none", marker="x", label="Memory guard"))
        if styles:
            axes[1].legend(handles=styles, fontsize=8)
        fig.suptitle(label)
        fig.savefig(directory / filename, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
