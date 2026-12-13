"""Plot the convergence, error components and buffer mass of the capped study."""
import argparse
import json
from pathlib import Path


MODES = {
    "fetched": ("Fetched", "#a34517"),
    "crop_compensated": ("Crop-compensated", "#824889"),
    "capped_crop_compensated": ("Capped", "#126b85"),
}


def title(row):
    source_map = row["checkpoints"][0]["sources"]
    return " / ".join(f"{100 * v['requested_proportion']:.2f}".rstrip("0").rstrip(".") for v in source_map.values())


def plot_convergence(plt, rows, output, name):
    original = [row for row in rows if row["sample"] == "original"]
    mixtures = list(dict.fromkeys(r["mixture"] for r in original))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True)
    for mix, ax in zip(mixtures, axes.flat):
        records = [r for r in rows if r["mixture"] == mix]
        for row in records:
            _, color = MODES[row["mode"]]
            filtered = row["sample"] != "original"
            data = row["checkpoints"]
            x = [point["requested_horizon"] / 1e6 for point in data]
            y = [max(.001, point["error_inf_pp"]) for point in data]
            ax.loglog(x, y, color=color, marker="s" if filtered else "o", markersize=3,
                      linestyle="--" if filtered else "-")
            if row["world"] == 8 and row["mode"] == "capped_crop_compensated":
                ax.loglog(x, [max(.001, point["max_rank_error_pp"]) for point in data],
                          color=color, linestyle=":", alpha=.65)
        ax.scatter([10, 50, 474.873856], [1, .5, .1], color="black", marker="_", s=75)
        ax.set_title(title(records[0]))
        ax.grid(alpha=.2, which="both")
        ax.set_xticks([.1, 1, 5, 10, 50, 100, 474.873856], labels=["0.1", "1", "5", "10", "50", "100", "475"])
    for ax in axes[:, 0]:
        ax.set_ylabel("Largest share error (pp)")
    for ax in axes[1]:
        ax.set_xlabel("Input positions per rank (millions)")
    handles = [plt.Line2D([], [], label=label, color=color) for label, color in MODES.values()]
    if any(row["sample"] != "original" for row in rows):
        handles.append(plt.Line2D([], [], label="Filtered FineWeb", color="0.4", linestyle="--"))
    else:
        handles.append(plt.Line2D([], [], label="Capped worst rank", color=MODES["capped_crop_compensated"][1], linestyle=":"))
    handles.append(plt.Line2D([], [], label="Accuracy targets", color="black", marker="_", linestyle="none"))
    axes[0, 0].legend(handles=handles, loc="lower left", fontsize=8)
    fig.suptitle(f"{name}\nRequested FineWeb / FineMath / CodeParrot (%)")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_credits(plt, distributed, output):
    records = [row for row in distributed if row["mixture"] == "web20_code80"]
    capped = next(row for row in records if row["mode"] == "capped_crop_compensated")
    x = [row["requested_horizon"] / 1e6 for row in capped["checkpoints"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    ax = axes[0]
    for key, label in (("scheduling_contribution_pp", "Scheduling"), ("buffer_contribution_pp", "Buffer"),
                       ("packed_error_pp", "Packed error"), ("input_boundary_contribution_pp", "Input boundary")):
        ax.semilogx(x, [row["sources"]["codeparrot"][key] for row in capped["checkpoints"]], marker="o", label=label)
    ax.axhline(0, color="0.4", linewidth=.8)
    ax.set_title("Capped CodeParrot error components")
    ax.set_ylabel("Signed contribution (pp)")
    ax.legend()
    ax = axes[1]
    for row in records:
        label, color = MODES[row["mode"]]
        for field, style in (("buffered_tokens", "-"), ("capped_buffered_tokens", "--")):
            ax.loglog(x, [point["totals"][field] / 8e6 for point in row["checkpoints"]], color=color, linestyle=style,
                      label=label if style == "-" else None, marker="o", markersize=3)
    ax.axhline(1127 * 1025 / 1e6, linestyle=":", color="0.3", label="Capped upper bound")
    ax.set_title("Actual (solid) and capped (dashed) buffer mass")
    ax.set_ylabel("Mean outstanding tokens per rank (millions)")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Input positions per rank (millions)")
        ax.grid(alpha=.2, which="both")
    fig.suptitle("20% FineWeb / 80% CodeParrot, eight-stride sample simulation")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    single = json.loads((path / "single_rank.json").read_text())["aggregates"]
    distributed = json.loads((path / "distributed.json").read_text())["aggregates"]
    plot_convergence(plt, single, path / "convergence_single.png", "Single-rank convergence on the official samples")
    plot_convergence(plt, distributed, path / "convergence_distributed.png", "Eight-rank aggregate convergence")
    plot_credits(plt, distributed, path / "credit_diagnostics.png")


if __name__ == "__main__":
    main()
