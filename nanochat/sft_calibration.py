"""Calibrate SFT repetition weights from cached prepared conversation lengths."""

import math
import shlex
from fractions import Fraction
from pathlib import Path
from zipfile import BadZipFile

from scripts.compute_sft_token_masses import load_cached_token_masses


def parse_proportions(spec):
    proportions = {}
    for entry in spec.split(","):
        name, sep, value = entry.strip().rpartition(":")
        name = name.strip()
        if not sep or not name or ":" in name or name in proportions:
            raise ValueError(f"Expected unique source:proportion entries, got {entry!r}")
        try:
            q = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid proportion for {name}: {value!r}") from exc
        if not math.isfinite(q) or not 0 <= q <= 1:
            raise ValueError(f"Proportion for {name} must be finite and between 0 and 1")
        proportions[name] = q
    if not math.isclose(math.fsum(proportions.values()), 1, rel_tol=0, abs_tol=1e-8):
        raise ValueError("SFT proportions must sum to one")
    return proportions


def calibrate_mixture(spec, *, num_iterations, global_batch_size, context_length, pool_margin=1.10,
                      cache_dir=None):
    """Return a legacy mixture spec and exact candidate-pool metadata."""
    for name, value in (("num_iterations", num_iterations), ("global_batch_size", global_batch_size),
                        ("context_length", context_length)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(pool_margin) or pool_margin < 1:
        raise ValueError("pool_margin must be finite and at least 1")
    requested = parse_proportions(spec)
    if cache_dir is None:
        from nanochat.common import get_base_dir
        cache_dir = Path(get_base_dir()) / "cache" / "sft_token_masses"
    cache_dir = Path(cache_dir)
    # Keep a decimal margin such as 1.10 exact at the integer ceiling.
    target = math.ceil(Fraction(str(pool_margin)) * num_iterations * global_batch_size * (context_length + 1))
    sources = {}
    for name, q in requested.items():
        if q == 0:
            continue
        try:
            _, lengths, supervised = load_cached_token_masses(name, context_length, cache_dir)
        except (OSError, EOFError, ValueError, KeyError, RuntimeError, BadZipFile) as exc:
            command = shlex.join([
                "python", "-m", "scripts.compute_sft_token_masses", "--only", name,
                "--max-seq-len", str(context_length), "--cache-dir", str(cache_dir),
            ])
            raise ValueError(
                f"Missing, stale or invalid SFT token mass cache for {name!r} at T={context_length}. "
                f"Use the same prepared data and tokenizer and regenerate with: {command}. "
                f"If the current cache is corrupt, remove that cache first. Details: {exc}"
            ) from exc
        mass = int(lengths.sum())
        if mass <= 0:
            raise ValueError(f"Prepared SFT source {name!r} must have positive content-token mass")
        weight = target * q / mass
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Calibrated repetition weight for {name!r} is out of range")
        full = int(weight)
        frac = weight - full
        # Match tasks.registry.build_sft_mixture, including its minimum of one.
        prefix = max(1, int(frac * len(lengths))) if frac > 0 else 0
        sources[name] = {
            "repetition_weight": weight,
            "prepared_conversations": len(lengths),
            "tokens_per_prepared_pass": mass,
            "candidate_conversation_occurrences": full * len(lengths) + prefix,
            "candidate_content_tokens": full * mass + int(lengths[:prefix].sum()),
            "candidate_supervised_targets": full * int(supervised.sum()) + int(supervised[:prefix].sum()),
        }

    content = sum(row["candidate_content_tokens"] for row in sources.values())
    targets = sum(row["candidate_supervised_targets"] for row in sources.values())
    for name, row in sources.items():
        row["requested_content_proportion"] = requested[name]
        row["candidate_content_proportion"] = row["candidate_content_tokens"] / content
        row["candidate_supervised_proportion"] = row["candidate_supervised_targets"] / targets if targets else None
        row["candidate_minus_requested"] = row["candidate_content_proportion"] - requested[name]
    mixture = ",".join(f"{name}:{row['repetition_weight']!r}" for name, row in sources.items())
    return mixture, {
        "requested_proportions": requested,
        "pool_margin": pool_margin,
        "target_pool_content_tokens": target,
        "realized_pool_content_tokens": content,
        "realized_pool_supervised_targets": targets,
        "sources": sources,
    }
