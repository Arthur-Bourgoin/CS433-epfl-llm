import ast
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanochat.sft_exposure import SFTExposure, record_segment
from scripts.compute_sft_token_masses import render_candidate
from tasks.registry import TaskView, build_sft_mixture
import test_sft_token_masses as fixtures


ROOT = Path(__file__).resolve().parents[1]


class FixtureRenderer:
    def __init__(self):
        self.visited = []

    def get_bos_token_id(self):
        return 0

    def render_conversation(self, row, max_tokens):
        self.visited.append(row["ids"])
        return row["ids"][:max_tokens], row["mask"][:max_tokens]


def loader_scope(dataset, rank, world, repeat, reference=None):
    """Load the actual generator without executing model or training setup."""
    source = reference if reference is not None else (ROOT / "scripts/chat_sft.py").read_text()
    function = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == "sft_data_generator_bos_bestfit")
    scope = {
        "args": SimpleNamespace(max_seq_len=6, device_batch_size=2, num_iterations=2,
                                repeat_to_iterations=repeat),
        "torch": torch, "device_type": "cpu", "device": torch.device("cpu"),
        "tokenizer": FixtureRenderer(), "train_dataset": dataset, "val_dataset": dataset,
        "ddp_rank": rank, "ddp_world_size": world, "grad_accum_steps": 2,
        "last_step": False, "approx_progress": 0.0, "current_epoch": 1,
        "render_candidate": render_candidate, "record_segment": record_segment,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<sft_loader>", "exec"), scope)
    return scope


def unpacked_row(ids, mask):
    return {**fixtures.conversation("prompt", "answer"), "ids": ids, "mask": mask}


def run_gloo_rank(rank, init_method, dataset, mixture):
    torch.distributed.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        scope = loader_scope(dataset, rank, 2, True)
        exposure = SFTExposure(dataset, mixture)
        loader = scope["sft_data_generator_bos_bestfit"]("train", buffer_size=3, exposure=exposure)
        batch = next(loader)
        actual_targets = 0
        for step in (1, 2):
            for _ in range(2):
                _, y, counts, padding = batch
                actual_targets += (y != -1).sum().item()
                exposure.accumulate(counts, padding)
                batch = next(loader)
            stats = exposure.checkpoint_stats(device="cpu", ddp=True, step=step, global_batch_size=8, context_length=6)
            direct = torch.tensor(actual_targets)
            torch.distributed.all_reduce(direct)
            assert stats["supervised_targets"] == direct.item()
            assert stats["non_padding_input_tokens"] + stats["padding_input_positions"] == step * 8 * 6
        assert scope["last_step"]
    finally:
        torch.distributed.destroy_process_group()


class ExposureTests(unittest.TestCase):
    mixture = "a:2.5,b:1.75"

    def setUp(self):
        fixture = fixtures.TokenMassTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.write_source([
            unpacked_row([10, 11, 12], [0, 0, 1]),
            unpacked_row([13, 14, 15, 16, 17, 18, 19, 20], [0, 0, 1, 1, 1, 1, 1, 1]),
        ], source="a")
        fixture.write_source([
            unpacked_row([30, 31, 32, 33], [0, 0, 0, 0]),
            unpacked_row([34, 35, 36, 37, 38], [0, 1, 1, 0, 1]),
        ], source="b")
        self.dataset, _, _ = build_sft_mixture(self.mixture)
        self.addCleanup(self.close_tasks)

    def close_tasks(self):
        for task in self.dataset.tasks:
            if isinstance(task, TaskView):
                task = task.task
            if task._file is not None:
                task._file.close()

    def test_manual_segment_boundaries_and_padding(self):
        a = [0] * 5
        b = [0] * 5
        # A real BOS or token ID zero belongs to its segment, with no ID checks.
        record_segment(a, 0, 3, 1, 0, False, 7)
        record_segment(b, 3, 4, 3, 0, True, 7)
        record_segment(a, 0, 3, 0, 0, False, 7)
        self.assertEqual(a, [6, 1, 2, 0, 6])
        self.assertEqual(b, [3, 3, 1, 1, 4])
        self.assertEqual(a[0] + b[0] + 3, 2 * 6)
        # Test the shift directly, including a supervised first token at a boundary.
        counts = [0] * 5
        record_segment(counts, 0, 1, 1, 1, False, 7)
        record_segment(counts, 1, 1, 1, 1, False, 7)
        self.assertEqual(counts[1], 1)

    def test_legacy_and_instrumented_loaders_match_on_each_rank(self):
        for repeat in (True, False):
            for rank in (0, 1):
                with self.subTest(repeat=repeat, rank=rank):
                    self.check_loader(rank, repeat)

    def check_loader(self, rank, repeat, reference=None):
        legacy = loader_scope(self.dataset, rank, 2, repeat, reference)
        current = loader_scope(self.dataset, rank, 2, repeat)
        exposure = SFTExposure(self.dataset, self.mixture)
        for index in range(len(self.dataset)):
            self.assertEqual(exposure.source_at(index), int(self.dataset[index]["ids"][0] >= 30))
        old_loader = legacy["sft_data_generator_bos_bestfit"]("train", buffer_size=3)
        new_loader = current["sft_data_generator_bos_bestfit"]("train", buffer_size=3, exposure=exposure)
        old_batch, new_batch = next(old_loader), next(new_loader)
        steps = 0
        consumed_targets = 0
        consumed_sources = [[0, 0], [0, 0]]
        while not legacy["last_step"]:
            self.assertFalse(current["last_step"])
            for _ in range(2):
                x, y = old_batch
                new_x, new_y, counts, padding = new_batch
                self.assertTrue(torch.equal(x, new_x))
                self.assertTrue(torch.equal(y, new_y))
                self.assertTrue(torch.equal(y != -1, new_y != -1))
                consumed_targets += (y != -1).sum().item()
                for source_id, (lower, upper) in enumerate(((10, 29), (30, 49))):
                    consumed_sources[source_id][0] += ((x >= lower) & (x <= upper)).sum().item()
                    consumed_sources[source_id][1] += ((y >= lower) & (y <= upper)).sum().item()
                exposure.accumulate(counts, padding)
                old_batch, new_batch = next(old_loader), next(new_loader)
            steps += 1
        self.assertTrue(current["last_step"])
        self.assertEqual(steps, 2 if repeat else 1)
        # Both loaders fetched the same conversations, including any unused prefetch.
        self.assertEqual(legacy["tokenizer"].visited, current["tokenizer"].visited)
        stats = exposure.checkpoint_stats(device="cpu", ddp=False, step=steps, global_batch_size=4, context_length=6)
        self.assertEqual(stats["supervised_targets"], consumed_targets)
        self.assertEqual([row[:2] for row in exposure.local_counts], consumed_sources)
        self.assertEqual(stats["non_padding_input_tokens"] + stats["padding_input_positions"], steps * 4 * 6)
        val = current["sft_data_generator_bos_bestfit"]("val", buffer_size=3)
        self.assertEqual(len(next(val)), 2)
        self.assertEqual(stats, exposure.checkpoint_stats(
            device="cpu", ddp=False, step=steps, global_batch_size=4, context_length=6,
        ))

    def test_reduction_is_cumulative_and_does_not_mutate_local_counts(self):
        exposure = SFTExposure(self.dataset, self.mixture)
        exposure.accumulate([[4, 2, 1, 1, 5], [1, 0, 1, 0, 1]], padding=1)
        other_rank = torch.tensor([2, 1, 1, 0, 2, 3, 2, 1, 0, 3, 1], dtype=torch.int64)
        with patch("nanochat.sft_exposure.dist.all_reduce", side_effect=lambda t, **_: t.add_(other_rank)):
            kwargs = dict(device="cpu", ddp=True, step=1, global_batch_size=2, context_length=6)
            result = exposure.checkpoint_stats(**kwargs)
            self.assertEqual(result, exposure.checkpoint_stats(**kwargs))
        self.assertEqual(result["non_padding_input_tokens"], 10)
        self.assertEqual(result["padding_input_positions"], 2)
        self.assertEqual(result["supervised_targets"], 5)
        self.assertEqual(result["sources"]["a"]["effective_conversation_passes"], 1.0)
        self.assertEqual(exposure.local_counts[0], [4, 2, 1, 1, 5])

    @unittest.skipUnless(os.environ.get("CS433_TEST_GLOO") == "1", "requires local Gloo sockets")
    def test_two_rank_cpu_gloo(self):
        with TemporaryDirectory() as tmp:
            torch.multiprocessing.start_processes(
                run_gloo_rank, args=(Path(tmp, "rendezvous").as_uri(), self.dataset, self.mixture),
                nprocs=2, start_method="fork",
            )
