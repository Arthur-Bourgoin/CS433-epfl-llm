"""Account for pretraining document packing and executed token exposure."""

import torch
import torch.distributed as dist


LOADER_FIELDS = (
    "fetched_document_occurrences", "fetched_tokens", "packed_document_occurrences",
    "cropped_document_occurrences", "discarded_crop_tokens", "retained_packed_tokens",
    "first_packed_row_tokens", "last_packed_row_tokens",
)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class PretrainExposure:
    def __init__(self, mixture, device_batch_size, context_length, *, resumed_from_step=None):
        self.requested = dict(mixture)
        self.source_ids = {name: i for i, name in enumerate(self.requested)}
        self.batch_size = device_batch_size
        self.context_length = context_length
        self.resumed_from_step = resumed_from_step
        self.loader_counts = [[0] * len(LOADER_FIELDS) for _ in self.requested]
        self.executed = [[0, 0] for _ in self.requested]  # inputs, targets
        self.executed_microbatches = 0
        self.pending = None
        self.buffer = None

    def bind_buffer(self, documents, sources):
        # Read the physical buffer at checkpoints. No token data are copied.
        self.buffer = documents, sources

    def fetched(self, source, token_lists):
        row = self.loader_counts[source]
        row[0] += len(token_lists)
        row[1] += sum(map(len, token_lists))

    def empty_batch(self):
        return [[0, 0, 0] for _ in self.requested]  # retained, inputs, targets

    def packed(self, batch, source, start, retained, discarded):
        first = start == 0
        last = start + retained == self.context_length + 1
        row = self.loader_counts[source]
        row[2] += 1
        row[3] += discarded > 0
        row[4] += discarded
        row[5] += retained
        row[6] += first
        row[7] += last
        row = batch[source]
        row[0] += retained
        row[1] += retained - last  # X omits the last position in the row.
        row[2] += retained - first  # Y omits the first, including its BOS.

    def generated(self, batch):
        if self.pending is not None:
            raise RuntimeError("Pretraining exposure expects only one pending microbatch per rank")
        self.pending = batch

    def execute_batch(self):
        if self.pending is None:
            raise RuntimeError("No generated pretraining microbatch to mark executed")
        for executed, (_, inputs, targets) in zip(self.executed, self.pending):
            executed[0] += inputs
            executed[1] += targets
        self.pending = None
        self.executed_microbatches += 1

    def checkpoint_stats(self, *, device, ddp, step, global_batch_size, report_capped_buffer=False):
        buffered = [[0, 0] for _ in self.requested]  # documents, tokens
        if report_capped_buffer:
            for row in buffered:
                row.append(0)
        if self.buffer is not None:
            documents, sources = self.buffer
            for doc, source in zip(documents, sources, strict=True):
                buffered[source][0] += 1
                buffered[source][1] += len(doc)
                if report_capped_buffer:
                    buffered[source][2] += min(len(doc), self.context_length + 1)
        pending = self.pending if self.pending is not None else self.empty_batch()
        capped_fields = ("capped_buffered_tokens",) if report_capped_buffer else ()
        fields = (*LOADER_FIELDS, "buffered_document_occurrences", "buffered_tokens", *capped_fields,
                  "executed_input_tokens", "executed_target_tokens", "unused_prefetched_packed_tokens",
                  "unused_prefetched_input_tokens", "unused_prefetched_target_tokens")
        counters = [value for groups in zip(self.loader_counts, buffered, self.executed, pending)
                    for group in groups for value in group]
        counters.extend((self.executed_microbatches, int(self.pending is not None)))
        if ddp:
            tensor = torch.tensor(counters, dtype=torch.int64, device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            counters = tensor.tolist()
        nfields = len(fields)
        rows = {name: dict(zip(fields, counters[i:i + nfields]))
                for i, name in zip(range(0, len(counters) - 2, nfields), self.requested)}
        executed_batches, unused_batches = counters[-2:]
        totals = {field: sum(row[field] for row in rows.values()) for field in fields}
        session_steps = step - (self.resumed_from_step or 0)
        generated_rows = (executed_batches + unused_batches) * self.batch_size
        unused_rows = unused_batches * self.batch_size
        expected = session_steps * global_batch_size * self.context_length
        if (session_steps < 0 or totals["executed_input_tokens"] != expected
                or totals["executed_target_tokens"] != expected
                or executed_batches * self.batch_size * self.context_length != expected
                or totals["retained_packed_tokens"] != generated_rows * (self.context_length + 1)
                or totals["first_packed_row_tokens"] != generated_rows
                or totals["last_packed_row_tokens"] != generated_rows
                or totals["unused_prefetched_packed_tokens"] != unused_rows * (self.context_length + 1)
                or totals["unused_prefetched_input_tokens"] != unused_rows * self.context_length
                or totals["unused_prefetched_target_tokens"] != unused_rows * self.context_length):
            raise RuntimeError(f"Global pretraining exposure conservation failed at step {step}")

        for name, row in rows.items():
            retained = row["retained_packed_tokens"]
            if report_capped_buffer:
                row["capped_effective_tokens"] = retained + row["capped_buffered_tokens"]
            discarded = row["discarded_crop_tokens"]
            inputs = row["executed_input_tokens"]
            targets = row["executed_target_tokens"]
            if (row["fetched_tokens"] != retained + discarded + row["buffered_tokens"]
                    or row["fetched_document_occurrences"] != row["packed_document_occurrences"] + row["buffered_document_occurrences"]
                    or retained != inputs + row["unused_prefetched_input_tokens"] + row["last_packed_row_tokens"]
                    or retained != targets + row["unused_prefetched_target_tokens"] + row["first_packed_row_tokens"]):
                raise RuntimeError(f"Pretraining exposure conservation failed for {name!r} at step {step}")
            row["executed_packed_tokens"] = retained - row["unused_prefetched_packed_tokens"]
            row["requested_proportion"] = self.requested[name]
            row["fetched_proportion"] = ratio(row["fetched_tokens"], totals["fetched_tokens"])
            row["packed_proportion"] = ratio(retained, totals["retained_packed_tokens"])
            for kind, count in (("input", inputs), ("target", targets)):
                actual = ratio(count, totals[f"executed_{kind}_tokens"])
                row[f"actual_{kind}_proportion"] = actual
                row[f"actual_{kind}_minus_requested"] = actual - self.requested[name] if actual is not None else None
            row["cropping_rate"] = ratio(discarded, retained + discarded)
            row["retention_rate"] = ratio(retained, retained + discarded)
            row["cropped_document_fraction"] = ratio(row["cropped_document_occurrences"], row["packed_document_occurrences"])

        processed = totals["retained_packed_tokens"] + totals["discarded_crop_tokens"]
        totals["executed_packed_tokens"] = totals["retained_packed_tokens"] - totals["unused_prefetched_packed_tokens"]
        if report_capped_buffer:
            totals["capped_effective_tokens"] = totals["retained_packed_tokens"] + totals["capped_buffered_tokens"]
        totals["cropping_rate"] = ratio(totals["discarded_crop_tokens"], processed)
        totals["retention_rate"] = ratio(totals["retained_packed_tokens"], processed)
        return {
            "scope": "current_pretraining_session",
            "resumed_from_step": self.resumed_from_step,
            "checkpoint_step": step,
            "executed_optimizer_steps": session_steps,
            "generated_rank_microbatches": executed_batches + unused_batches,
            "executed_rank_microbatches": executed_batches,
            "unused_prefetched_rank_microbatches": unused_batches,
            "totals": totals,
            "sources": rows,
        }
