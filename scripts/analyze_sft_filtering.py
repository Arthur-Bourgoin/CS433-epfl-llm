"""Measure candidate SFT filtering trade-offs on local prepared data."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np


T = 1024
CAPACITY = T + 1
ALPHAS = (0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25)
BETAS = (0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 0.90)
LOSS_CAPS_BP = (1, 5, 10, 50, 100)
UNCAPPED_CACHE_VERSION = 1
SEED = 4331024


def load_stats(reference, cache_dir, tokenizer):
    """Reuse every retained row and render only rows reaching the capacity."""
    from nanochat.datapipe import sha256_file
    from scripts.compute_sft_token_masses import (
        _cache_spec, _file_revision, _read_cache, _summarize,
    )
    from tasks.registry import build_task

    identity = reference["identity"]
    source = identity["source"]
    reference_path = Path(reference["cache_path"])
    path, current, _, check_inputs = _cache_spec(source, T, reference_path.parent)
    if path != reference_path or current != identity:
        raise ValueError(f"{source}: the current data or tokenizer differs from the T=1024 reference")
    revision = _file_revision(path)
    metadata, lengths, supervised = _read_cache(path, identity)
    provenance = {
        "uncapped_cache_version": UNCAPPED_CACHE_VERSION,
        "retained_identity": identity,
        "retained_cache_sha256": sha256_file(path),
    }
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    extra_path = cache_dir / f"{source}-uncapped-{key}.npz"
    cap_hits = np.flatnonzero(lengths == CAPACITY)
    reused = extra_path.is_file()
    if reused:
        with np.load(extra_path, allow_pickle=False) as archive:
            if json.loads(archive["identity"].item()) != provenance:
                raise ValueError(f"Uncapped cache identity mismatch: {extra_path}")
            full = archive["full_lengths"]
            s_full = archive["full_supervised_counts"]
    else:
        full = lengths.astype(np.uint32)
        s_full = supervised.astype(np.uint32)
        if cap_hits.size:
            train, _ = build_task(source)
            if len(train) != len(lengths):
                raise ValueError(f"{source}: prepared row count differs from the cache")
            try:
                for j, i in enumerate(cap_hits, start=1):
                    ids, mask = tokenizer.render_conversation(train[int(i)], max_tokens=sys.maxsize)
                    if min(len(ids), CAPACITY) != lengths[i] or sum(mask[1:CAPACITY]) != supervised[i]:
                        raise ValueError(f"{source}: retained counts differ at row {i}")
                    full[i], s_full[i] = len(ids), sum(mask[1:])
                    if j % 50000 == 0:
                        print(f"{source}: rendered {j:,}/{cap_hits.size:,} rows reaching the cap", flush=True)
            finally:
                if train._file is not None:
                    train._file.close()

    if (full.shape != lengths.shape or s_full.shape != supervised.shape
            or not np.array_equal(np.minimum(full, CAPACITY), lengths)
            or np.any(s_full < supervised) or np.any(s_full >= full)
            or np.any(s_full[full <= CAPACITY] != supervised[full <= CAPACITY])):
        raise ValueError(f"{source}: uncapped arrays are inconsistent with the retained cache")
    if _summarize(lengths, supervised, int((full > CAPACITY).sum())) != reference["summary"] or metadata["summary"] != reference["summary"]:
        raise ValueError(f"{source}: retained summary differs from sft_token_masses.json")
    check_inputs()
    if _file_revision(path) != revision:
        raise RuntimeError(f"{source}: retained cache changed during analysis")

    if not reused:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False)
        temporary = Path(tmp.name)
        try:
            with tmp:
                np.savez_compressed(tmp, identity=json.dumps(provenance, sort_keys=True),
                                    full_lengths=full, full_supervised_counts=s_full)
            temporary.replace(extra_path)
        finally:
            temporary.unlink(missing_ok=True)
    cache_info = {"path": str(extra_path), "identity": provenance, "reused": reused,
                  "rows_at_cap": int(cap_hits.size), "rendered_rows": 0 if reused else int(cap_hits.size)}
    return lengths, supervised, full, s_full, cache_info


def fraction(num, denom):
    return num / denom if denom else None


def ratio_array(num, denom):
    return np.divide(num, denom, out=np.full(num.shape, np.nan), where=denom != 0)


def describe_ratio(values):
    defined = values[np.isfinite(values)]
    result = {"defined": int(defined.size), "undefined": int(values.size - defined.size)}
    if defined.size:
        result.update(min=float(defined.min()), mean=float(defined.mean()), median=float(np.median(defined)))
        points = (1, 5, 10, 25, 50, 75, 90, 95, 99)
        result["percentiles"] = dict(zip((f"p{p}" for p in points), np.percentile(defined, points).tolist()))
    return result


def distribution_stats(density, retention, retained, full, truncated):
    result = {}
    for label, selection in (("all", np.ones(len(density), dtype=bool)),
                             ("truncated", truncated), ("non_truncated", ~truncated)):
        n = int(selection.sum())
        groups = {
            "zero_retained_supervision": retained == 0,
            "zero_full_supervision": full == 0,
            "partial_supervision_loss": (retained > 0) & (retained < full),
            "all_supervision_lost": (retained == 0) & (full > 0),
        }
        counts = {name: {"count": int((selection & mask).sum()), "proportion": fraction(int((selection & mask).sum()), n)}
                  for name, mask in groups.items()}
        result[label] = {"conversations": n, "density": describe_ratio(density[selection]),
                         "retention": describe_ratio(retention[selection]), **counts}
    return result


def gates(lengths, supervised, s_full):
    # These thresholds have at most three decimal places. Compare exact
    # integer cross products, including at strict-inequality boundaries.
    scaled = supervised.astype(np.int64) * 1000
    lengths, s_full = lengths.astype(np.int64), s_full.astype(np.int64)
    return ({a: scaled < round(a * 1000) * lengths for a in ALPHAS},
            {b: scaled < round(b * 1000) * s_full for b in BETAS})


def threshold_sweep(lengths, supervised, full, s_full, truncated):
    density_gate, retention_gate = gates(lengths, supervised, s_full)
    zero = supervised == 0
    discarded_content = full - lengths
    discarded_supervision = s_full - supervised
    n, content, targets = len(lengths), int(lengths.sum()), int(supervised.sum())
    base_density = fraction(targets, content)

    def measure(name, strategy, removed, alpha=None, beta=None):
        n_removed = int(removed.sum())
        c_removed = int(lengths[removed].sum())
        s_removed = int(supervised[removed].sum())
        new_density = fraction(targets - s_removed, content - c_removed)
        return {
            "configuration": name, "strategy": strategy, "alpha": alpha, "beta": beta,
            "removed_conversations": n_removed, "removed_conversations_pct": 100 * n_removed / n,
            "removed_content_tokens": c_removed, "removed_content_tokens_pct": 100 * c_removed / content,
            "removed_supervised_targets": s_removed, "removed_supervised_targets_pct": 100 * s_removed / targets if targets else None,
            "removed_non_truncated_conversations": int((removed & ~truncated).sum()),
            "already_truncated_content_tokens_on_removed_rows": int(discarded_content[removed].sum()),
            "already_truncated_supervised_targets_on_removed_rows": int(discarded_supervision[removed].sum()),
            "remaining_conversations": n - n_removed, "remaining_content_tokens": content - c_removed,
            "remaining_supervised_targets": targets - s_removed,
            "original_density": base_density, "new_density": new_density,
            "relative_density_improvement_pct": 100 * (new_density / base_density - 1) if new_density is not None and base_density else None,
        }

    rows = [measure("none", "none", np.zeros(n, dtype=bool)), measure("zero", "zero", zero),
            measure("all_truncated", "all_truncated", truncated)]
    rows.extend(measure(f"density:{a:g}", "density", density_gate[a], alpha=a) for a in ALPHAS)
    rows.extend(measure(f"retention:{b:g}", "retention", retention_gate[b], beta=b) for b in BETAS)
    rows.extend(measure(f"and:{a:g}:{b:g}", "and", zero | (density_gate[a] & retention_gate[b]), a, b)
                for a in ALPHAS for b in BETAS)
    return rows


def pareto(rows):
    points = {}
    for row in rows:
        key = row["removed_supervised_targets"], row["removed_content_tokens"]
        points.setdefault(key, []).append(row["configuration"])
    frontier = []
    best_content = -1
    for (supervision, content), names in sorted(points.items(), key=lambda item: (item[0][0], -item[0][1])):
        if content > best_content:
            frontier.append({"removed_supervised_targets": supervision, "removed_content_tokens": content,
                             "configurations": names})
            best_content = content
    return frontier


def best_at_caps(rows, targets):
    result = {}
    for cap in LOSS_CAPS_BP:
        feasible = [row for row in rows if row["removed_supervised_targets"] * 10000 <= cap * targets]
        selected = max(feasible, key=lambda row: (row["removed_content_tokens"], -row["removed_supervised_targets"],
                                                 -row["removed_conversations"]))
        result[str(cap)] = selected
    return result


def common_thresholds(sources):
    """Assess one pair under an independent loss ceiling for every source."""
    by_name = {s["source"]: {r["configuration"]: r for r in s["sweep"]} for s in sources}
    rows = []
    for a in ALPHAS:
        for b in BETAS:
            name = f"and:{a:g}:{b:g}"
            data = [source[name] for source in by_name.values()]
            rows.append({"configuration": name, "alpha": a, "beta": b,
                         "pooled_removed_content_tokens": sum(r["removed_content_tokens"] for r in data),
                         "pooled_removed_supervised_targets": sum(r["removed_supervised_targets"] for r in data),
                         "max_source_loss_pct": max(r["removed_supervised_targets_pct"] for r in data)})

    def best(feasible):
        return max(feasible, key=lambda r: (r["pooled_removed_content_tokens"], -r["pooled_removed_supervised_targets"],
                                           -r["alpha"], -r["beta"]), default=None)

    def under(row, cap):
        return all(by_name[s["source"]][row["configuration"]]["removed_supervised_targets"] * 10000
                   <= cap * s["retained_supervised_targets"] for s in sources)

    picks = {str(cap): best(row for row in rows if under(row, cap)) for cap in LOSS_CAPS_BP}
    initial = next(row for row in rows if row["configuration"] == "and:0.05:0.1")
    # Choose the first loss cap admitting a strictly larger removal in a superset
    # of the initial rule. This pair is an inspection example, not a recommendation.
    for cap in LOSS_CAPS_BP:
        example = best(row for row in rows if row["alpha"] >= 0.05 and row["beta"] >= 0.10
                       and row["pooled_removed_content_tokens"] > initial["pooled_removed_content_tokens"]
                       and under(row, cap))
        if example is not None:
            return {"sweep": rows, "best_by_loss_cap_bp": picks, "inspection_pair": example, "inspection_cap_bp": cap}
    raise ValueError("No broader threshold pair found within the requested loss caps")


def inspect_samples(source, arrays, tokenizer, wider):
    from tasks.registry import build_task

    lengths, supervised, full, s_full = arrays
    density = ratio_array(supervised, lengths)
    retention = ratio_array(supervised, s_full)
    gd, gr = gates(lengths, supervised, s_full)
    zero = supervised == 0
    initial = zero | (gd[0.05] & gr[0.10])
    permissive = zero | (gd[wider["alpha"]] & gr[wider["beta"]])
    truncated = full > CAPACITY
    rng = np.random.default_rng(SEED + (source == "smoltalk"))

    def sample(mask, count=4):
        indexes = np.flatnonzero(mask)
        return rng.choice(indexes, min(count, len(indexes)), replace=False).tolist()

    # Scale each ratio by its threshold to find rows on either side of the AND gate.
    distance = np.maximum(density / 0.05, retention / 0.10) - 1

    def closest(selection, count=2):
        indexes = np.flatnonzero(selection)
        return indexes[np.argsort(np.abs(distance[indexes]), kind="stable")[:count]].tolist()

    nonzero_truncated = ~zero & truncated
    cohorts = {
        "zero": sample(zero),
        "initial": sample(initial),
        "permissive": sample(permissive),
        "initial_nonzero": sample(initial & ~zero),
        "permissive_increment": sample(permissive & ~initial),
        "borderline_removed": closest(initial & nonzero_truncated),
        "borderline_kept": closest(~initial & nonzero_truncated),
        "truncated_but_kept": sample(truncated & ~permissive),
    }

    def preview(text):
        return " ".join(text.split())[:180]

    examples = {}
    train, _ = build_task(source)
    assistant_start = tokenizer.encode_special("<|assistant_start|>")
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    try:
        for i in sorted(set(index for members in cohorts.values() for index in members)):
            row = train[i]
            ids, mask = tokenizer.render_conversation(row, max_tokens=sys.maxsize)
            if (len(ids), sum(mask[1:]), min(len(ids), CAPACITY), sum(mask[1:CAPACITY])) != (
                    full[i], s_full[i], lengths[i], supervised[i]):
                raise ValueError(f"{source}: qualitative sample {i} does not match the cache")
            turns = []
            pos = None
            for j, token in enumerate(ids[:CAPACITY]):
                if token == assistant_start:
                    pos = j + 1
                elif token == assistant_end and pos is not None:
                    turns.append((pos, j + 1, True))
                    pos = None
            if pos is not None:
                turns.append((pos, min(CAPACITY, len(ids)), False))
            retained_turns = []
            for start, stop, complete in turns:
                selected = [ids[j] for j in range(start, stop) if mask[j]]
                if selected:
                    retained_turns.append({"complete": complete, "supervised_targets": len(selected),
                                           "preview": preview(tokenizer.decode(selected[:80]))})
            users = [m["content"] for m in row["messages"] if m["role"] == "user"]
            assistants = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
            last_answer = assistants[-1] if assistants else ""
            if not isinstance(last_answer, str):
                last_answer = " ".join(part["text"] for part in last_answer)
            examples[str(i)] = {
                "row_index_zero_based": i, "full_length": int(full[i]), "retained_length": int(lengths[i]),
                "full_supervised": int(s_full[i]), "retained_supervised": int(supervised[i]),
                "density": float(density[i]), "retention": float(retention[i]) if s_full[i] else None,
                "removed_by_zero": bool(zero[i]), "removed_by_initial": bool(initial[i]),
                "removed_by_permissive": bool(permissive[i]),
                "assistant_turns": len(assistants), "retained_supervised_turns": retained_turns,
                "first_user_preview": preview(users[0]) if users else "",
                "last_assistant_preview": preview(last_answer),
            }
    finally:
        if train._file is not None:
            train._file.close()
    return {"seed": SEED + (source == "smoltalk"), "cohorts": cohorts, "examples_by_index": examples}


def summarize_source(reference, sweep_reference, arrays):
    lengths, supervised, full, s_full, cache_info = arrays
    density = ratio_array(supervised, lengths)
    retention = ratio_array(supervised, s_full)
    truncated = full > CAPACITY
    p50, p90, p95, p99 = np.percentile(full, [50, 90, 95, 99]).tolist()
    uncapped_lengths = {"mean": float(full.mean()), "median": p50, "p90": p90, "p95": p95,
                        "p99": p99, "max": int(full.max())}
    if uncapped_lengths != sweep_reference["uncapped_lengths"]:
        raise ValueError(f"{reference['identity']['source']}: uncapped lengths differ from the context sweep")
    rows = threshold_sweep(lengths, supervised, full, s_full, truncated)
    total_supervised = int(supervised.sum())
    combined = [row for row in rows if row["strategy"] in ("and", "zero", "none")]
    result = {
        "source": reference["identity"]["source"], "conversations": len(lengths),
        "retained_content_tokens": int(lengths.sum()), "retained_supervised_targets": total_supervised,
        "uncapped_content_tokens": int(full.sum()), "uncapped_supervised_targets": int(s_full.sum()),
        "already_truncated_content_tokens": int((full - lengths).sum()),
        "already_truncated_supervised_targets": int((s_full - supervised).sum()),
        "uncapped_lengths_verified_against_context_sweep": uncapped_lengths,
        "retained_1024_reference_verified": True,
        "cache": cache_info, "distributions": distribution_stats(density, retention, supervised, s_full, truncated),
        "sweep": rows, "pareto_all": pareto(rows), "pareto_and_with_controls": pareto(combined),
        "best_all_by_loss_cap_bp": best_at_caps(rows, total_supervised),
        "best_and_by_loss_cap_bp": best_at_caps(combined, total_supervised),
    }
    if result["source"] in ("magicoder", "smoltalk"):
        defined = np.isfinite(retention)
        result["histograms"] = {
            label: np.histogram2d(density[valid], retention[valid], bins=64, range=((0, 1), (0, 1)))[0].astype(int).tolist()
            for label, valid in (("all", defined), ("truncated", defined & truncated))
        }
    return result


def analyze(cache_dir, output, cache_execution=None, *, reference, context_sweep):
    from nanochat.tokenizer import get_tokenizer

    start = time.monotonic()
    retained = json.loads(reference.read_text())
    sweep = {row["source"]: row for row in json.loads(context_sweep.read_text())["sources"]}
    tokenizer = get_tokenizer()
    sources, sample_arrays = [], {}
    for ref in retained:
        source = ref["identity"]["source"]
        t0 = time.monotonic()
        *arrays, cache_info = load_stats(ref, cache_dir, tokenizer)
        row = summarize_source(ref, sweep[source], (*arrays, cache_info))
        row["analysis_seconds"] = time.monotonic() - t0
        sources.append(row)
        if source in ("magicoder", "smoltalk"):
            sample_arrays[source] = arrays
        print(f"{source}: {row['conversations']:,} rows, verified T=1024, {row['analysis_seconds']:.1f} s", flush=True)

    common = common_thresholds(sources)
    samples = {source: inspect_samples(source, arrays, tokenizer, common["inspection_pair"])
               for source, arrays in sample_arrays.items()}
    result = {
        "context_length": T, "alphas": ALPHAS, "betas": BETAS, "supervision_loss_caps_bp": LOSS_CAPS_BP,
        "rule": "s_T == 0 OR (density < alpha AND retention < beta); undefined ratios excluded",
        "sources": sources, "common_thresholds": common, "qualitative_samples": samples,
        "execution": {"uncapped_cache_build": cache_execution, "analysis_seconds": time.monotonic() - start,
                      "analysis_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "sft_filter_analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    rows = [{"source": s["source"], **r} for s in sources for r in s["sweep"]]
    with (output / "sft_filter_analysis.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results/sft/sft_token_masses.json"))
    parser.add_argument("--context-sweep", type=Path, default=Path("results/sft/sft_context_sweep.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/sft"))
    parser.add_argument("--cache-execution", type=Path, help="optional timing JSON from a separate uncapped cache pass")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from nanochat.common import get_base_dir

    cache = args.cache_dir or Path(get_base_dir()) / "cache" / "sft_uncapped_stats"
    execution = json.loads(args.cache_execution.read_text()) if args.cache_execution else None
    analyze(cache, args.output_dir, execution, reference=args.reference, context_sweep=args.context_sweep)


if __name__ == "__main__":
    main()
