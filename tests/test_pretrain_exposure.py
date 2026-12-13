from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from nanochat import dataloader
from nanochat.dataset import load_mixture, write_parquet_docs
from nanochat.pretrain_exposure import PretrainExposure


B, T, ACCUMULATION = 2, 7, 2
MIXTURE = "web_alias:3,math_alias:2"


class TracedDocument(list):
    def __init__(self, source, key, tokens, full_length):
        super().__init__(tokens)
        self.source = source
        self.key = key
        self.full_length = full_length

    def __getitem__(self, index):
        value = super().__getitem__(index)
        if isinstance(index, slice):
            return TracedDocument(self.source, self.key, value, self.full_length)
        return value


class FixtureTokenizer:
    def __init__(self):
        self.fetched = []

    def get_bos_token_id(self):
        return 0

    def encode(self, texts, prepend, num_threads):
        result = []
        for text in texts:
            source, key, length = text.split("/")
            tokens = [prepend] + [int(key)] * int(length)
            doc = TracedDocument(source, key, tokens, len(tokens))
            self.fetched.append(doc)
            result.append(doc)
        return result


def build_fixtures(root):
    for source, files in {
        "web_alias": [([1, 13, 3, 5, 2, 10, 4, 6], 2), ([11, 2, 8, 1], 2)],
        "math_alias": [([12, 4, 1, 7, 2, 9], 12)],
    }.items():
        group = Path(root) / "data" / source
        for part, (lengths, group_size) in enumerate(files):
            docs = [f"{source}/{1 + i + 20 * part + 40 * (source == 'math_alias')}/{length}"
                    for i, length in enumerate(lengths)]
            write_parquet_docs(docs, str(group / "train" / f"part_{part:05d}.parquet"), row_group_size=group_size)
        (group / "manifest.json").write_text('{"fingerprint": "cpu-test-fixture"}')


def fetch(loader, module, rank, world):
    """Observe the original tensor copies, including the identity of BOS-only crops."""
    tensor = torch.tensor
    packed = []

    def traced_tensor(values, *args, **kwargs):
        if isinstance(values, TracedDocument):
            packed.append(values)
        return tensor(values, *args, **kwargs)

    with patch.object(module, "get_dist_info", return_value=(world > 1, rank, rank, world)):
        with patch.object(torch, "tensor", side_effect=traced_tensor):
            x, y, state = next(loader)
    return x.clone(), y.clone(), state, packed


def make_loader(mixture, tokenizer, exposure=None, *, resume=None, module=dataloader, scheduling_mode=None):
    kwargs = {} if exposure is None else {"exposure": exposure}
    if scheduling_mode is not None:
        kwargs["scheduling_mode"] = scheduling_mode
    return module.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, B, T, "train", mixture, tokenizer_batch_size=2, device="cpu",
        buffer_size=3, resume_state_dict=resume, **kwargs,
    )


def dense_reference(packed):
    """Build one source label per retained token, then shift full rows independently."""
    provenance = [doc.source for doc in packed for _ in doc]
    ids = torch.tensor([token for doc in packed for token in doc]).view(B, T + 1)
    x_counts, y_counts = Counter(), Counter()
    for offset in range(0, B * (T + 1), T + 1):
        row = provenance[offset:offset + T + 1]
        x_counts.update(row[:-1])
        y_counts.update(row[1:])
    return ids, x_counts, y_counts


def trace(documents):
    return [(doc.source, doc.key, doc.full_length, list(doc)) for doc in documents]


def gloo_worker(rank, init_method, mode):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        mixture = load_mixture(MIXTURE)
        exposure = PretrainExposure(mixture, B, T)
        loader = make_loader(mixture, FixtureTokenizer(), exposure, scheduling_mode=mode)
        capped = mode == "capped_crop_compensated"
        batch = fetch(loader, dataloader, rank, 2)
        direct = torch.zeros((2, 2), dtype=torch.int64)
        for step in (1, 2):
            for _ in range(ACCUMULATION):
                _, x_counts, y_counts = dense_reference(batch[3])
                for i, (name, _) in enumerate(mixture):
                    direct[i] += torch.tensor([x_counts[name], y_counts[name]])
                exposure.execute_batch()
                batch = fetch(loader, dataloader, rank, 2)
            expected = direct.clone()
            dist.all_reduce(expected)
            result = exposure.checkpoint_stats(device="cpu", ddp=True, step=step,
                                               global_batch_size=2 * B * ACCUMULATION, report_capped_buffer=capped)
            assert result["generated_rank_microbatches"] == 2 * (step * ACCUMULATION + 1)
            actual = [[row["executed_input_tokens"], row["executed_target_tokens"]]
                      for row in result["sources"].values()]
            assert actual == expected.tolist()
            if capped:
                state = batch[2]
                credit = torch.tensor([[state["capped_buffered_tokens"][name], state["effective_tokens"][name]]
                                       for name, _ in mixture])
                dist.all_reduce(credit)
                assert [[row["capped_buffered_tokens"], row["capped_effective_tokens"]]
                        for row in result["sources"].values()] == credit.tolist()
                assert result["unused_prefetched_rank_microbatches"] == 2
    finally:
        dist.destroy_process_group()


class PretrainExposureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        build_fixtures(tmp.name)
        self.root = tmp.name
        env = patch.dict(os.environ, {"NANOCHAT_BASE_DIR": tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def test_pure_and_mixed_loader_regression(self):
        for mixture in ("web_alias:1", MIXTURE):
            for rank, world in ((0, 1), (0, 2), (1, 2)):
                with self.subTest(mixture=mixture, rank=rank, world=world):
                    self.check_loader(mixture, rank, world)

    def check_loader(self, spec, rank, world, reference_module=dataloader):
        mixture = load_mixture(spec)
        reference_tokens, measured_tokens = FixtureTokenizer(), FixtureTokenizer()
        exposure = PretrainExposure(mixture, B, T)
        reference = make_loader(mixture, reference_tokens, module=reference_module)
        measured = make_loader(mixture, measured_tokens, exposure)
        executed_x, executed_y = Counter(), Counter()
        unused_tokens = []
        packed_documents = []
        for index in range(17):
            old_x, old_y, old_state, old_packed = fetch(reference, reference_module, rank, world)
            x, y, state, packed = fetch(measured, dataloader, rank, world)
            self.assertEqual(state, old_state)
            self.assertEqual(trace(reference_tokens.fetched), trace(measured_tokens.fetched))
            self.assertEqual(trace(old_packed), trace(packed))
            self.assertTrue(torch.equal(x, old_x))
            self.assertTrue(torch.equal(y, old_y))
            self.assertEqual(sum(map(len, packed)), B * (T + 1))
            dense_ids, batch_x, batch_y = dense_reference(packed)
            self.assertTrue(torch.equal(x, dense_ids[:, :-1]))
            self.assertTrue(torch.equal(y, dense_ids[:, 1:]))
            packed_documents.extend(packed)
            if index % ACCUMULATION == 0:
                # The most recent yield has not been executed at this checkpoint.
                checkpoint = exposure.checkpoint_stats(device="cpu", ddp=False, step=index // ACCUMULATION,
                                                       global_batch_size=B * ACCUMULATION)
                self.assertEqual(checkpoint["executed_rank_microbatches"], index)
                self.assertEqual(checkpoint["unused_prefetched_rank_microbatches"], 1)
                self.assertEqual(checkpoint["generated_rank_microbatches"], index + 1)
                fetched_ids = Counter((d.source, d.key, d.full_length) for d in measured_tokens.fetched)
                packed_ids = Counter((d.source, d.key, d.full_length) for d in packed_documents)
                remaining = fetched_ids - packed_ids
                for name, row in checkpoint["sources"].items():
                    fetched_docs = [d for d in measured_tokens.fetched if d.source == name]
                    packed_docs = [d for d in packed_documents if d.source == name]
                    self.assertEqual(row["fetched_document_occurrences"], len(fetched_docs))
                    self.assertEqual(row["fetched_tokens"], sum(map(len, fetched_docs)))
                    self.assertEqual(row["packed_document_occurrences"], len(packed_docs))
                    self.assertEqual(row["cropped_document_occurrences"], sum(len(d) < d.full_length for d in packed_docs))
                    self.assertEqual(row["discarded_crop_tokens"], sum(d.full_length - len(d) for d in packed_docs))
                    self.assertEqual(row["retained_packed_tokens"], sum(map(len, packed_docs)))
                    self.assertEqual(row["buffered_document_occurrences"],
                                     sum(count for (source, _, _), count in remaining.items() if source == name))
                    self.assertEqual(row["buffered_tokens"],
                                     sum(count * length for (source, _, length), count in remaining.items() if source == name))
                    self.assertEqual(row["unused_prefetched_input_tokens"], batch_x[name])
                    self.assertEqual(row["unused_prefetched_target_tokens"], batch_y[name])
                    self.assertEqual(row["executed_input_tokens"], executed_x[name])
                    self.assertEqual(row["executed_target_tokens"], executed_y[name])
                if index == 0:
                    self.assertTrue(all(r["actual_input_proportion"] is None for r in checkpoint["sources"].values()))
            if index == 16:
                unused_tokens = packed
            else:
                exposure.execute_batch()
                executed_x.update(batch_x)
                executed_y.update(batch_y)
        totals = checkpoint["totals"]
        self.assertEqual(totals["unused_prefetched_packed_tokens"], sum(map(len, unused_tokens)))
        self.assertGreater(totals["discarded_crop_tokens"], 0)
        self.assertTrue(any(s["epoch"] > 1 for s in state["sources"].values()))
        if len(mixture) > 1:
            self.assertGreater(min(checkpoint["sources"][name]["packed_document_occurrences"] for name, _ in mixture), 0)
            self.assertTrue(any(r["executed_input_tokens"] != r["executed_target_tokens"]
                                for r in checkpoint["sources"].values()))

    def test_resume_uses_fresh_buffer_and_session_counts(self):
        mixture = load_mixture(MIXTURE)
        original = make_loader(mixture, FixtureTokenizer())
        _, _, saved, _ = fetch(original, dataloader, 0, 1)
        exposure = PretrainExposure(mixture, B, T, resumed_from_step=9)
        restored = make_loader(mixture, FixtureTokenizer(), exposure, resume=saved)
        resumed_reference = make_loader(mixture, FixtureTokenizer(), resume=saved)
        for i in range(ACCUMULATION + 1):
            *_, reference_state, trace_old = fetch(resumed_reference, dataloader, 0, 1)
            *_, state, trace_new = fetch(restored, dataloader, 0, 1)
            self.assertEqual(trace(trace_new), trace(trace_old))
            self.assertEqual(state, reference_state)
            if i < ACCUMULATION:
                exposure.execute_batch()
        stats = exposure.checkpoint_stats(device="cpu", ddp=False, step=10, global_batch_size=B * ACCUMULATION)
        self.assertEqual(stats["scope"], "current_pretraining_session")
        self.assertEqual(stats["resumed_from_step"], 9)
        self.assertEqual(stats["executed_optimizer_steps"], 1)
        for name, row in stats["sources"].items():
            self.assertEqual(row["fetched_tokens"], state["tokens"][name] - saved["tokens"][name])

    @unittest.skipUnless(os.environ.get("CS433_TEST_GLOO") == "1", "requires local Gloo sockets")
    def test_two_rank_gloo(self):
        for mode in ("fetched", "capped_crop_compensated"):
            with self.subTest(mode=mode):
                torch.multiprocessing.start_processes(
                    gloo_worker, args=((Path(self.root) / mode).as_uri(), mode), nprocs=2, start_method="fork",
                )
