"""Source attribution for packed, executed SFT microbatches."""

from bisect import bisect_right
import os

import torch
import torch.distributed as dist

from nanochat.datapipe import read_manifest, source_root
from tasks.registry import TaskView, mixture_sources


FIELDS = ("non_padding_input_tokens", "supervised_targets", "conversation_occurrences",
          "truncated_occurrences", "retained_packed_content_tokens")


def record_segment(counts, start, length, supervised, first_mask, truncated, row_capacity):
    """Attribute a packed conversation segment in a row of T+1 positions."""
    counts[0] += length - (start + length == row_capacity)  # X omits the row's final token.
    counts[1] += supervised - (first_mask if start == 0 else 0)  # Y omits its first token.
    counts[2] += 1
    counts[3] += truncated
    counts[4] += length


class SFTExposure:
    def __init__(self, dataset, mixture):
        self.names = list(dict.fromkeys(mixture_sources(mixture)))
        self.prepared_sizes = [read_manifest(name, "sft")["counts"]["train"] for name in self.names]
        source_ids = {os.path.join(source_root(name, "sft"), "train.jsonl"): i for i, name in enumerate(self.names)}
        self.task_sources = []
        for task in dataset.tasks:
            while isinstance(task, TaskView):
                task = task.task
            self.task_sources.append(source_ids[task.filepath])
        self.dataset = dataset
        self.local_counts = self.empty_batch()
        self.local_padding = 0

    def source_at(self, index):
        # Mirror TaskMixture's index lookup for attribution only. The loader
        # still retrieves the actual conversation through dataset[index].
        dataset = self.dataset
        position = int(dataset.order[dataset.start + index * dataset.step])
        return self.task_sources[bisect_right(dataset.starts, position) - 1]

    def empty_batch(self):
        return [[0] * len(FIELDS) for _ in self.names]

    def accumulate(self, counts, padding):
        for total, batch in zip(self.local_counts, counts):
            for i, count in enumerate(batch):
                total[i] += count
        self.local_padding += padding

    def checkpoint_stats(self, *, device, ddp, step, global_batch_size, context_length):
        # Reduce a copy. Intermediate checkpoints must not mutate local totals.
        packed = [count for row in self.local_counts for count in row] + [self.local_padding]
        if ddp:
            tensor = torch.tensor(packed, dtype=torch.int64, device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            packed = tensor.tolist()
        rows = [dict(zip(FIELDS, packed[i:i + len(FIELDS)])) for i in range(0, len(packed) - 1, len(FIELDS))]
        inputs = sum(row["non_padding_input_tokens"] for row in rows)
        targets = sum(row["supervised_targets"] for row in rows)
        padding = packed[-1]
        positions = inputs + padding
        if positions != step * global_batch_size * context_length:
            raise RuntimeError(f"SFT exposure counted {positions} input positions at step {step}, "
                               f"expected {step * global_batch_size * context_length}")
        for row, size in zip(rows, self.prepared_sizes):
            row["actual_content_proportion"] = row["non_padding_input_tokens"] / inputs if inputs else None
            row["actual_supervised_proportion"] = row["supervised_targets"] / targets if targets else None
            row["prepared_conversations"] = size
            row["effective_conversation_passes"] = row["conversation_occurrences"] / size if size else None
        return {
            "scope": "current_sft_stage",
            "executed_optimizer_steps": step,
            "non_padding_input_tokens": inputs,
            "supervised_targets": targets,
            "padding_input_positions": padding,
            "packing_efficiency": inputs / positions if positions else None,
            "supervision_density": targets / inputs if inputs else None,
            "sources": dict(zip(self.names, rows)),
        }
