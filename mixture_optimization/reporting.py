"""Write inspection tables, coverage diagnostics and Stage 1 plots."""
from collections import Counter
import csv
import json

import numpy as np

from .design import HIGH, LOW, P_SOURCES, Q_SOURCES, costs


def quantiles(values):
    return dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                    np.quantile(values, [0, .05, .25, .50, .75, .95, 1]).tolist()))


def distances(points):
    if len(points) < 2:
        return None
    diff = points[:, None] - points
    d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    np.fill_diagonal(d, np.inf)
    return quantiles(d.min(axis=1))


def coverage(manifest):
    common = [r for r in manifest["sft_mixtures"] if r["kind"] == "common"]
    extras = [r for r in manifest["sft_mixtures"] if r["kind"] == "extra"]
    mandatory_ids = {row["q_id"] for row in manifest["children"] if row["tranche"] == "mandatory"}
    mandatory = [row for row in manifest["sft_mixtures"] if row["q_id"] in mandatory_ids]
    pretrain_points = {row["p_id"]: row["p"] for row in manifest["parents"]}
    result = {"pretraining_nearest_neighbor": distances(np.asarray(list(pretrain_points.values())))}
    for name, rows in (("common", common), ("extra", extras), ("mandatory", mandatory),
                       ("all", common + extras)):
        if not rows:
            continue
        points = np.asarray([row["q"] for row in rows])
        sources = {}
        for index, source in enumerate(Q_SOURCES):
            values = points[:, index]
            levels = manifest["config"]["sampling"]["fixed_levels"].get(source, [])
            sources[source] = {
                "proportion_quantiles": quantiles(values),
                "exact_zeros": int(np.count_nonzero(values == 0)),
                "small_positive": int(np.count_nonzero((values > 0) & (values <= LOW))),
                "large": int(np.count_nonzero(values >= HIGH)),
                "fixed_level_counts": {str(level): int(np.count_nonzero(values == level)) for level in levels},
                "nominal_equivalent_passes": exposure_quantiles(rows, source, "nominal_equivalent_passes"),
                "candidate_pool_weight": exposure_quantiles(rows, source, "candidate_pool_weight"),
            }
        result[name] = {"n": len(rows), "sources": sources,
                        "nearest_neighbor": distances(points),
                        "stratum_counts": dict(Counter(row["stratum"] for row in rows)),
                        "vertices": sum(max(row["q"]) == 1 for row in rows)}
    return result


def exposure_quantiles(rows, source, metric):
    values = [row["exposure"][source][metric] for row in rows]
    return None if values[0] is None else quantiles(values)


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_tables(output, manifest):
    parents = {row["parent_id"]: row for row in manifest["parents"]}
    dump_csv(output / "parents.csv", [
        {**{k: row[k] for k in ("parent_id", "p_id", "repetition_index", "repeat_of", "training_seed",
                                "tranche", "pure_source")},
         **dict(zip(P_SOURCES, row["p"])),
         **{f"{src}_{key}": values[key] for src, values in row["exposure"].items()
            for key in ("nominal_token_demand", "nominal_passes", "risk")}}
        for row in parents.values()])
    dump_csv(output / "children.csv", [
        {**{k: v for k, v in row.items() if k != "q"},
         **{f"p_{src}": v for src, v in zip(P_SOURCES, parents[row["parent_id"]]["p"])},
         **{f"q_{src}": v for src, v in zip(Q_SOURCES, row["q"])}}
        for row in manifest["children"]])
    dump_csv(output / "sft_mixtures.csv", [
        {**{k: row[k] for k in ("q_id", "kind", "anchor", "stratum")},
         **dict(zip(Q_SOURCES, row["q"])),
         **{f"{src}_{key}": values[key] for src, values in row["exposure"].items()
            for key in ("nominal_equivalent_passes", "candidate_pool_weight")}}
        for row in manifest["sft_mixtures"]])


def format_number(value):
    return "—" if value is None else f"{value:.5g}"


def write_report(output, manifest, analysis):
    groups = analysis["coverage"]
    parents, children = manifest["parents"], manifest["children"]
    kinds = Counter(child["kind"] for child in children)
    mandatory = Counter(child["kind"] for child in children if child["tranche"] == "mandatory")
    config = manifest["config"]
    reference = manifest["recipe"]
    targets = reference["sft"]
    lines = [
        "# Stage 1 mixture design", "",
        f"Design `{manifest['design_id']}`, NumPy design seed `{manifest['design_seed']}`. "
        f"Training seed `{reference['seed']}`.", "",
        f"The {len({p['p_id'] for p in parents})} pretraining mixtures give {len(parents)} independent parents, "
        f"including {sum(p['repeat_of'] is not None for p in parents)} repetitions.",
        f"The {groups['all']['n']} distinct SFT mixtures give {len(children)} child executions.", "",
        "| Tranche | Parents | Common SFT | Extra SFT | Repeat SFT | Children |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Mandatory | {len(parents)} | {mandatory['common']} | {mandatory['extra']} | {mandatory['repeat']} | {mandatory.total()} |",
        f"| Optional additions | 0 | 0 | {kinds['extra'] - mandatory['extra']} | 0 | {len(children) - mandatory.total()} |",
        f"| Complete | {len(parents)} | {kinds['common']} | {kinds['extra']} | {kinds['repeat']} | {len(children)} |",
        "", f"Candidate pool after deduplication: {sum(manifest['candidate_counts'].values()):,}.",
        "", "## Common SFT mixtures", "",
        "| Selection | " + " | ".join(Q_SOURCES) + " |",
        "|---|" + "---:|" * 6,
    ]
    for row in manifest["sft_mixtures"]:
        if row["kind"] == "common":
            name = row["anchor"] or row["stratum"]
            lines.append(f"| {name} | " + " | ".join(f"{x:.5g}" for x in row["q"]) + " |")
    lines += ["", f"Common anchors independently repeated per parent: "
              f"{', '.join(config['repeat_common_anchors']) or 'none'}.",
              "", "## Coverage and nominal exposure", "",
              f"SFT uses {targets['planned_tokens']:,} positions. The candidate-pool target is "
              f"{targets['candidate_pool_target_tokens']:,} at margin {targets['pool_margin']:.2f}.", ""]
    for label in ("common", "extra", "mandatory", "all"):
        if label not in groups:
            continue
        group = groups[label]
        lines += [f"### {label.capitalize()} ({group['n']} distinct mixtures)", "",
                  "| Source | Min | P05 | P25 | Median | P75 | P95 | Max | Zeros | 0 < q ≤ .02 | q ≥ .50 | Nominal passes P50 / P95 / max |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for source, row in group["sources"].items():
            proportions = " | ".join(map(format_number, row["proportion_quantiles"].values()))
            passes = row["nominal_equivalent_passes"]
            passes = " / ".join(format_number(passes[k]) for k in ("median", "p95", "max")) if passes else "—"
            lines.append(f"| {source} | {proportions} | {row['exact_zeros']} | {row['small_positive']} | {row['large']} | {passes} |")
        nearest = group["nearest_neighbor"]
        if nearest:
            lines += ["", f"Nearest-neighbor distances (minimum / median / maximum) "
                      f"{nearest['min']:.4f} / {nearest['median']:.4f} / {nearest['max']:.4f}."]
        lines += ["", f"Vertices: {group['vertices']}. Selection strata: "
                  + ", ".join(f"{k} {v}" for k, v in group["stratum_counts"].items()) + ".", ""]
    pre_distances = groups["pretraining_nearest_neighbor"]
    lines += [f"The unique pretraining lattice has nearest-neighbor distance "
              f"{format_number(pre_distances['min'])} at the closest pair.",
              "The analysis JSON includes exact fixed-level counts, full distance quantiles and candidate-pool weight distributions.",
              "The parent CSV lists requested demand and capacity flags. Nominal SFT passes use the position budget.",
              "Candidate weights use the larger T+1 pool target. Realized exposure requires training instrumentation.",
              "", "## Structural diagnostics", "",
              "| Design | Model | Shape | Rank | Raw condition | Scaled condition | Scaled min singular value |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for tranche, models in analysis["matrices"].items():
        for model, result in models.items():
            raw, scaled = result["raw"], result["scaled"]
            lines.append(f"| {tranche} | {model} | {raw['shape'][0]} × {raw['shape'][1]} | {raw['rank']} | "
                         f"{format_number(raw['condition_number'])} | {format_number(scaled['condition_number'])} | "
                         f"{scaled['singular_values'][-1]:.5g} |")
    lines += ["", "Condition is undefined for column-rank deficient designs. Center and divide nonconstant "
              "features by their population SD while preserving the intercept at one. Use the SVD tolerance "
              "`max(n, d) × eps(float64) × largest singular value`. Full spectra and column scaling are in the analysis JSON.",
              "", "| Mandatory extra slots per parent | SFT rows | Joint rank | Scaled condition |",
              "|---:|---:|---:|---:|"]
    for row in analysis["mandatory_sensitivity"]:
        lines.append(f"| {row['extra_per_parent']} | {row['children']} | {row['rank']} | "
                     f"{format_number(row['scaled_condition'])} |")
    dropout = list(analysis["mandatory_parent_dropout"].values())
    conditions = [row["scaled_condition"] for row in dropout if row["scaled_condition"] is not None]
    lines += ["", f"Mandatory joint ranks after omitting one complete parent range from "
              f"{min(row['rank'] for row in dropout)} to {max(row['rank'] for row in dropout)}.",
              f"Largest scaled condition among full-rank omissions: {format_number(max(conditions, default=None))}.",
              "These diagnostics treat rows as a matrix. Shared-parent covariance affects statistical efficiency.",
              "", "## Exploration cost and wall time", "",
              "| Design | Training FLOPs | Parent waves | Child waves | Optimistic hours | Measured-child hours |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, amount in (("Common + repeats", kinds["common"] + kinds["repeat"]),
                          ("Mandatory", mandatory.total()), ("Complete", len(children))):
        estimate = costs(manifest, amount)
        analysis.setdefault("costs", {})[label] = estimate
        wall = estimate["wave_wall_minutes"]
        lines.append(f"| {label} | {estimate['training_flops']:.8e} | {estimate['parent_waves']} | "
                     f"{estimate['child_waves']} | {wall['optimistic'] / 60:.2f} | {wall['measured'] / 60:.2f} |")
    scenario = config["runtime_scenarios"]
    lines += ["", f"Assumes {scenario['concurrent_jobs']} simultaneous jobs, {scenario['pretraining_minutes']} minutes "
              f"per parent and {scenario['optimistic_sft_evaluation_minutes']} or "
              f"{scenario['measured_sft_evaluation_minutes']} minutes per SFT child plus evaluation.",
              "Waves are sequential without queue, domain-probe or failure overhead. The 10.4-minute child scenario "
              "comes from independent SFT repeats. The 3.5-minute case is an optimistic historical boundary estimate."]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def write_artifacts(output, manifest, analysis):
    output.mkdir(parents=True, exist_ok=True)
    analysis["coverage"] = coverage(manifest)
    dump_json(output / "manifest.json", manifest)
    write_tables(output, manifest)
    write_report(output, manifest, analysis)
    dump_json(output / "analysis.json", analysis)


def write_plots(output, manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    location = output / "plots"
    location.mkdir(parents=True, exist_ok=True)
    colors = {"common": "#176f70", "extra": "#bc5d2f"}
    groups = {k: [r for r in manifest["sft_mixtures"] if r["kind"] == k] for k in colors}
    vertices = np.array([[0, 0], [1, 0], [.5, np.sqrt(3) / 2]])
    p = manifest["parents"]
    xy = np.asarray([row["p"] for row in p]) @ vertices
    repeated = np.array([row["repeat_of"] is not None for row in p])
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    edge = vertices[[0, 1, 2, 0]]
    ax.plot(*edge.T, color="#68767a", linewidth=1)
    ax.scatter(*xy[~repeated].T, color=colors["common"], label="Lattice point", zorder=3)
    if repeated.any():
        ax.scatter(*xy[repeated].T, s=155, facecolors="none", edgecolors=colors["extra"],
                   label="Independent parent repetition", zorder=4)
    for vertex, label, offset in zip(vertices, ("FineWeb", "FineMath", "CodeParrot"), ((-.08, -.04), (.03, -.04), (-.10, .045))):
        ax.text(*(vertex + offset), label)
    ax.set(aspect="equal", xlim=(-.13, 1.16), ylim=(-.12, 1), title="Pretraining simplex lattice")
    ax.axis("off")
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(location / "pretraining_ternary.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained", sharex=True)
    for i, (src, ax) in enumerate(zip(Q_SOURCES, axes.flat)):
        for kind, rows in groups.items():
            if rows:
                values = [r["q"][i] for r in rows]
                ax.hist(values, bins=np.linspace(0, 1, 21), weights=np.full(len(values), 1 / len(values)),
                        histtype="step", linewidth=1.8, color=colors[kind], label=kind)
        ax.set_title(src.replace("_", " "))
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Requested content-token proportion")
    fig.supylabel("Fraction of mixtures within each group")
    fig.savefig(location / "sft_proportions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    bins = np.array([0, .0005, .0015, .003, .0075, .015, .025, .04, .075, .10])
    labels = ["0", "(0,.05]", "(.05,.15]", "(.15,.3]", "(.3,.75]", "(.75,1.5]",
              "(1.5,2.5]", "(2.5,4]", "(4,7.5]", "(7.5,10]"]
    for ax, source in zip(axes, ("gsm8k", "mbpp")):
        i = Q_SOURCES.index(source)
        for j, (kind, rows) in enumerate(groups.items()):
            v = np.asarray([r["q"][i] for r in rows])
            positive = v[(v > 0) & (v <= bins[-1])]
            counts = np.r_[np.count_nonzero(v == 0), np.bincount(np.searchsorted(bins[1:], positive), minlength=len(bins) - 1)]
            ax.bar(np.arange(len(labels)) + (j - .5) * .38, counts, width=.38, color=colors[kind], label=kind)
        ax.set(title=source.upper(), ylabel="Distinct mixtures", xticks=np.arange(len(labels)), xticklabels=labels)
        ax.tick_params(axis="x", rotation=55)
    axes[0].legend(frameon=False)
    fig.supxlabel("Requested allocation (%)")
    fig.savefig(location / "small_source_proportions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained", sharey=True)
    for src, ax in zip(Q_SOURCES, axes.flat):
        for kind, rows in groups.items():
            values = sorted(r["exposure"][src]["nominal_equivalent_passes"] for r in rows
                            if r["exposure"][src]["nominal_equivalent_passes"] is not None)
            if values:
                ax.step(np.r_[0, values], np.arange(len(values) + 1) / len(values), where="post",
                        linewidth=1.8, color=colors[kind], label=kind)
        ax.axvline(1, color="#68767a", linewidth=1, linestyle="--")
        ax.set(title=src.replace("_", " "))
        ax.set_xscale("symlog", linthresh=.01)
        ax.set_xlim(left=0)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Nominal equivalent dataset passes")
    fig.supylabel("Cumulative fraction of mixtures")
    fig.savefig(location / "nominal_passes.png", dpi=160)
    plt.close(fig)
