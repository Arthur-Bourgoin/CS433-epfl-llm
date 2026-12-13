"""Length-only reproduction of the best-fit pretraining loader."""
from bisect import bisect_right, insort
from collections import deque
import math
from time import monotonic


MODES = ("fetched", "crop_compensated")
SIMULATOR_MODES = (*MODES, "capped_crop_compensated")
FIELDS = ("fetched_tokens", "discarded_crop_tokens", "retained_packed_tokens", "buffered_tokens",
          "fetched_document_occurrences", "packed_document_occurrences", "cropped_document_occurrences",
          "buffered_document_occurrences", "generated_input_tokens", "generated_target_tokens", "stream_restarts")


class BestFitLengths:
    """Index lengths and keep their documents in insertion order for exact ties."""
    def __init__(self):
        self.lengths = []
        self.documents = {}
        self.size = 0

    def __len__(self):
        return self.size

    def add(self, length, source, document):
        if length not in self.documents:
            insort(self.lengths, length)
            self.documents[length] = deque()
        self.documents[length].append((source, document))
        self.size += 1

    def take(self, remaining):
        index = max(0, bisect_right(self.lengths, remaining) - 1)
        length = self.lengths[index]
        bucket = self.documents[length]
        source, document = bucket.popleft()
        if not bucket:
            del self.documents[length]
            self.lengths.pop(index)
        self.size -= 1
        return length, source, document


def source_batches(files, *, rank=0, world=1, tokenizer_batch_size=128):
    """Convert per-file row groups of lengths to the batches seen by one rank."""
    if not 0 <= rank < world or tokenizer_batch_size <= 0:
        raise ValueError("Invalid rank or tokenizer batch size")
    batches = []
    for groups in files:
        if len(groups) < world:
            groups = [group[rank::world] for group in groups]
        else:
            groups = groups[rank::world]
        for group in groups:
            batches.extend(tuple(group[i:i + tokenizer_batch_size]) for i in range(0, len(group), tokenizer_batch_size))
    return batches


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(sources, weights, counters, elapsed, *, credits=None, scheduling=None, mode="fetched"):
    totals = {name: sum(row[name] for row in counters) for name in FIELDS}
    by_source = {}
    for source, weight, raw in zip(sources, weights, counters):
        row = dict(raw)
        fetched = row["fetched_tokens"]
        retained = row["retained_packed_tokens"]
        discarded = row["discarded_crop_tokens"]
        buffered = row["buffered_tokens"]
        if (fetched != retained + discarded + buffered
                or row["fetched_document_occurrences"] != row["packed_document_occurrences"] + row["buffered_document_occurrences"]):
            raise RuntimeError(f"Simulated packing accounting failed for {source}")
        processed = retained + discarded
        row.update(requested_proportion=weight, effective_tokens=fetched - discarded,
                   cropping_rate=ratio(discarded, processed), processed_retention=ratio(retained, processed),
                   fetched_retention=ratio(retained, fetched))
        for label, field in (("input", "generated_input_tokens"), ("target", "generated_target_tokens"),
                             ("packed", "retained_packed_tokens"), ("fetched", "fetched_tokens")):
            row[f"{label}_proportion"] = ratio(row[field], totals[field])
        by_source[source] = row
    processed = totals["retained_packed_tokens"] + totals["discarded_crop_tokens"]
    if credits is not None:
        totals["capped_buffered_tokens"] = sum(credits)
        totals["scheduling_tokens"] = sum(scheduling)
        effective = totals["scheduling_tokens"]
        packed = totals["retained_packed_tokens"]
        for row, credit, count in zip(by_source.values(), credits, scheduling):
            weight = row["requested_proportion"]
            row.update(capped_buffered_tokens=credit, scheduling_tokens=count)
            if mode == "capped_crop_compensated":
                if count != row["retained_packed_tokens"] + credit:
                    raise RuntimeError("Capped credit accounting failed")
                scheduling_pp = 100 * (count - weight * effective) / packed
                buffer_pp = -100 * (credit - weight * totals["capped_buffered_tokens"]) / packed
                packed_pp = 100 * (row["packed_proportion"] - weight)
                if not math.isclose(scheduling_pp + buffer_pp, packed_pp, abs_tol=1e-10):
                    raise RuntimeError("Packed error decomposition failed")
                row.update(effective_tokens=count, scheduling_contribution_pp=scheduling_pp,
                           buffer_contribution_pp=buffer_pp, packed_error_pp=packed_pp,
                           input_boundary_contribution_pp=100 * (row["input_proportion"] - row["packed_proportion"]))
    totals.update(cropping_rate=ratio(totals["discarded_crop_tokens"], processed),
                  processed_retention=ratio(totals["retained_packed_tokens"], processed),
                  fetched_retention=ratio(totals["retained_packed_tokens"], totals["fetched_tokens"]))
    return {"generated_positions": totals["generated_input_tokens"],
            "error_inf_pp": 100 * max(abs(r["input_proportion"] - r["requested_proportion"]) for r in by_source.values()),
            "wall_seconds": elapsed, "totals": totals, "sources": by_source}


def simulate(batches, weights, horizons, *, mode="fetched", context=1024, buffer_size=1000,
             trace=None, buffer_type=BestFitLengths, credit_diagnostics=False):
    """Simulate one rank on ordered refill batches of BOS-inclusive lengths.

    Each optional trace tuple identifies a refill or one removed document by
    source and its zero-based ordinal within that source's current pass.
    """
    sources = tuple(weights)
    weights = tuple(weights.values())
    if mode not in SIMULATOR_MODES or not horizons or min(horizons) <= 0 or min(context, buffer_size) <= 0:
        raise ValueError("Invalid scheduler, horizon, context or buffer size")
    if any(not math.isfinite(w) or w < 0 for w in weights) or not math.isclose(sum(weights), 1, abs_tol=1e-12):
        raise ValueError("Expected nonnegative mixture weights summing to one")
    active = [(i, w) for i, w in enumerate(weights) if w > 0]
    streams = [batches.get(source, ()) for source in sources]
    if any(not streams[i] or any(not batch or min(batch) < 1 for batch in streams[i]) for i, _ in active):
        raise ValueError("Every active source must supply nonempty BOS-inclusive batches")
    cursors = [0] * len(sources)
    document_indices = [0] * len(sources)
    counters = [dict.fromkeys(FIELDS, 0) for _ in sources]
    buffer = buffer_type()
    capped = mode == "capped_crop_compensated"
    measure_credits = capped or credit_diagnostics
    capacity = context + 1
    if measure_credits:
        cap_batches = [[sum(min(length, capacity) for length in batch) for batch in stream] for stream in streams]
        max_docs = buffer_size - 1 + max(len(batch) for i, _ in active for batch in streams[i])
        cap_bound = max_docs * capacity
        credits, effective = [0] * len(sources), [0] * len(sources)
        peak_credit = 0
    positions = 0
    requested = iter(sorted(set(horizons)))
    checkpoint = next(requested)
    start = monotonic()
    summaries = []
    while checkpoint is not None:
        used = 0
        while used < context + 1:
            while len(buffer) < buffer_size:
                if capped:
                    counts = effective
                elif mode == "crop_compensated":
                    counts = [row["fetched_tokens"] - row["discarded_crop_tokens"] for row in counters]
                else:
                    counts = [row["fetched_tokens"] for row in counters]
                total = sum(counts)
                source = max(active, key=lambda iw: iw[1] * (total + 1) - counts[iw[0]])[0]
                row = counters[source]
                if cursors[source] == len(streams[source]):
                    cursors[source], document_indices[source] = 0, 0
                    row["stream_restarts"] += 1
                batch = streams[source][cursors[source]]
                if measure_credits:
                    credit = cap_batches[source][cursors[source]]
                    credits[source] += credit
                    effective[source] += credit
                    peak_credit = max(peak_credit, sum(credits))
                    if peak_credit > cap_bound or len(buffer) + len(batch) > max_docs:
                        raise RuntimeError("Refill exceeded the capped buffer bound")
                first_index = document_indices[source]
                cursors[source] += 1
                document_indices[source] += len(batch)
                tokens = sum(batch)
                row["fetched_tokens"] += tokens
                row["buffered_tokens"] += tokens
                row["fetched_document_occurrences"] += len(batch)
                row["buffered_document_occurrences"] += len(batch)
                if trace is not None:
                    trace(("fetch", sources[source], row["stream_restarts"], first_index, batch))
                for offset, length in enumerate(batch):
                    buffer.add(length, source, first_index + offset)

            remaining = context + 1 - used
            length, source, document = buffer.take(remaining)
            retained = min(length, remaining)
            discarded = length - retained
            row = counters[source]
            row["buffered_document_occurrences"] -= 1
            row["buffered_tokens"] -= length
            row["packed_document_occurrences"] += 1
            row["cropped_document_occurrences"] += int(discarded > 0)
            row["discarded_crop_tokens"] += discarded
            row["retained_packed_tokens"] += retained
            if measure_credits:
                credit = min(length, capacity)
                credits[source] -= credit
                effective[source] -= credit - retained
                if credits[source] < 0 or effective[source] != row["retained_packed_tokens"] + credits[source]:
                    raise RuntimeError("Invalid capped credits after packing")
            row["generated_input_tokens"] += retained - (retained == remaining)
            row["generated_target_tokens"] += retained - (used == 0)
            used += retained
            if trace is not None:
                trace(("pack", sources[source], document, length, retained, discarded))
        positions += context
        while checkpoint is not None and positions >= checkpoint:
            if measure_credits:
                scheduling = (effective if capped else
                              [row["fetched_tokens"] - (row["discarded_crop_tokens"] if mode == "crop_compensated" else 0)
                               for row in counters])
                summary = summarize(sources, weights, counters, monotonic() - start,
                                    credits=credits, scheduling=scheduling, mode=mode)
                summary.update(capped_buffer_bound=cap_bound, peak_capped_buffered_tokens=peak_credit)
            else:
                summary = summarize(sources, weights, counters, monotonic() - start)
            if summary["generated_positions"] != positions or summary["totals"]["generated_target_tokens"] != positions:
                raise RuntimeError("Simulated shifted positions do not match generated rows")
            summaries.append({"requested_horizon": checkpoint, **summary})
            checkpoint = next(requested, None)
    return summaries
