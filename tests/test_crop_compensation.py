"""Compare the indexed simulator against the actual CPU pretraining loader."""
from collections import defaultdict
import itertools
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from nanochat import dataloader
from nanochat.dataset import write_parquet_docs
from nanochat.pretrain_exposure import PretrainExposure
from scripts.simulate_crop_compensation import MODES, SIMULATOR_MODES, simulate, source_batches


class ScanLengths(list):
    """Simple reference with the real loader's linear search and removal."""
    def add(self, length, source, document):
        self.append((length, source, document))

    def take(self, remaining):
        fitting = [i for i, (length, _, _) in enumerate(self) if length <= remaining]
        index = (max(fitting, key=lambda i: self[i][0]) if fitting
                 else min(range(len(self)), key=lambda i: self[i][0]))
        return self.pop(index)


class Document(list):
    def __init__(self, source, index, tokens, length):
        super().__init__(tokens)
        self.source, self.index, self.length = source, index, length

    def __getitem__(self, item):
        tokens = super().__getitem__(item)
        return Document(self.source, self.index, tokens, self.length) if isinstance(item, slice) else tokens


def marker(source, index):
    return 100 * (1 + tuple(LAYOUT).index(source)) + index


class Tokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, texts, prepend, num_threads):
        result = []
        for text in texts:
            source, index, length = text.split("/")
            index, length = int(index), int(length)
            result.append(Document(source, index, [prepend] + [marker(source, index)] * (length - 1), length))
        return result


class ExposureTrace(PretrainExposure):
    def __init__(self, mixture, batch, context):
        super().__init__(mixture, batch, context)
        self.trace = []
        self.pass_number = defaultdict(lambda: -1)
        self.document = None

    def fetched(self, source, docs):
        super().fetched(source, docs)
        name, index = docs[0].source, docs[0].index
        if index == 0:
            self.pass_number[name] += 1
        self.trace.append(("fetch", name, self.pass_number[name], index, tuple(map(len, docs))))

    def packed(self, batch, source, start, retained, discarded):
        super().packed(batch, source, start, retained, discarded)
        doc = self.document
        self.trace.append(("pack", tuple(self.requested)[source], doc.index, doc.length, retained, discarded))


LAYOUT = {
    "short": [[[2, 4, 4], [1, 3, 4]], [[8, 6]]],
    "long": [[[17, 23, 19], [20, 41, 13]], [[8, 101]]],
    "middle": [[[8, 7, 8], [3, 5, 5]], [[1, 11]]],
}
WEIGHTS = {"short": .31, "long": .57, "middle": .12}
B, T, BUFFER = 2, 7, 4


class CropCompensationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, {"NANOCHAT_BASE_DIR": temp.name})
        env.start()
        self.addCleanup(env.stop)
        for source, files in LAYOUT.items():
            index = 0
            for part, groups in enumerate(files):
                rows = []
                for length in itertools.chain.from_iterable(groups):
                    rows.append(f"{source}/{index}/{length}")
                    index += 1
                path = Path(temp.name) / "data" / source / "train" / f"{part:03d}.parquet"
                write_parquet_docs(rows, str(path), row_group_size=len(groups[0]))

    def loader(self, exposure=None, weights=WEIGHTS, context=T, **kwargs):
        return dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            Tokenizer(), B, context, "train", list(weights.items()), buffer_size=BUFFER, tokenizer_batch_size=2,
            tokenizer_threads=1, device="cpu", exposure=exposure, **kwargs)

    def simulate(self, mode="fetched", weights=WEIGHTS, count=25, context=T, **kwargs):
        streams = {name: source_batches(files, tokenizer_batch_size=2) for name, files in LAYOUT.items()}
        return simulate(streams, weights, [B * context * i for i in range(1, count + 1)], mode=mode, context=context,
                        buffer_size=BUFFER, **kwargs)

    def test_real_loader_trace_and_shifted_tokens_match_simulator(self):
        tensor = torch.tensor
        cases = [(mode, WEIGHTS, T) for mode in SIMULATOR_MODES]
        cases += [("capped_crop_compensated", {"short": 1/3, "long": 1/3, "middle": 1/3}, 19),
                  ("capped_crop_compensated", {"short": .005, "long": .99, "middle": .005}, 19),
                  ("capped_crop_compensated", {"long": 1., "middle": 0.}, 19)]
        for mode, weights, context in cases:
            capped = mode == "capped_crop_compensated"
            expected_trace = []
            expected = self.simulate(mode, weights=weights, context=context, trace=expected_trace.append)
            exposure = ExposureTrace(list(weights.items()), B, context)
            arguments = {} if mode == "fetched" else {"scheduling_mode": mode}
            loader = self.loader(exposure, weights, context, **arguments)
            without_exposure = self.loader(weights=weights, context=context, **arguments)

            def observed_tensor(values, *args, **kwargs):
                if isinstance(values, Document):
                    exposure.document = values
                return tensor(values, *args, **kwargs)

            for step, snapshot in enumerate(expected, 1):
                previous = len(exposure.trace)
                with patch.object(torch, "tensor", side_effect=observed_tensor), \
                        patch.object(dataloader, "get_dist_info", return_value=(False, 0, 0, 1)):
                    x, y, state = next(loader)
                with patch.object(dataloader, "get_dist_info", return_value=(False, 0, 0, 1)):
                    plain_x, plain_y, plain_state = next(without_exposure)
                self.assertEqual(plain_state, state)
                self.assertTrue(torch.equal(x, plain_x))
                self.assertTrue(torch.equal(y, plain_y))
                self.assertEqual(exposure.trace, expected_trace[:len(exposure.trace)])
                packed = [event for event in expected_trace[previous:len(exposure.trace)] if event[0] == "pack"]
                tokens = [token for _, source, index, _, retained, _ in packed
                          for token in [0] + [marker(source, index)] * (retained - 1)]
                dense = torch.tensor(tokens).reshape(B, context + 1)
                self.assertTrue(torch.equal(x, dense[:, :-1]))
                self.assertTrue(torch.equal(y, dense[:, 1:]))
                exposure.execute_batch()
                stats = exposure.checkpoint_stats(device="cpu", ddp=False, step=step, global_batch_size=B,
                                                  report_capped_buffer=capped)
                for key, row in snapshot["sources"].items():
                    if weights[key] > 0:
                        self.assertEqual(row["stream_restarts"], state["sources"][key]["epoch"] - 1)
                        self.assertEqual(row["fetched_tokens"], state["tokens"][key])
                        if capped:
                            self.assertEqual(row["effective_tokens"], state["effective_tokens"][key])
                            self.assertEqual(row["capped_buffered_tokens"], state["capped_buffered_tokens"][key])
                for key, actual in stats["sources"].items():
                    simulated = snapshot["sources"][key]
                    for field in ("fetched_tokens", "discarded_crop_tokens", "retained_packed_tokens", "buffered_tokens",
                                  "fetched_document_occurrences", "packed_document_occurrences",
                                  "cropped_document_occurrences", "buffered_document_occurrences"):
                        self.assertEqual(actual[field], simulated[field])
                    self.assertEqual(actual["executed_input_tokens"], simulated["generated_input_tokens"])
                    self.assertEqual(actual["executed_target_tokens"], simulated["generated_target_tokens"])
                    if capped:
                        self.assertEqual(actual["capped_buffered_tokens"], simulated["capped_buffered_tokens"])
                        self.assertEqual(actual["capped_effective_tokens"], simulated["effective_tokens"])
            self.assertEqual(exposure.trace, expected_trace)
            self.assertEqual(state.get("scheduling_mode"), None if mode == "fetched" else mode)

    def test_order_and_accounting_match_linear_search_reference(self):
        for mode in MODES:
            first, second = [], []
            fast = self.simulate(mode, trace=first.append)
            ref = self.simulate(mode, trace=second.append, buffer_type=ScanLengths)
            self.assertEqual(first, second)
            for a, b in zip(fast, ref):
                self.assertEqual(a["sources"], b["sources"])
                self.assertEqual(a["totals"], b["totals"])

    def test_compensation_changes_refills_and_handles_unequal_lengths(self):
        histories = {mode: [] for mode in MODES}
        results = {mode: simulate({"short": [(5, 7)], "long": [(40, 60)]}, {"short": .5, "long": .5},
                                  [3000, 30000], context=9, buffer_size=8, mode=mode, trace=histories[mode].append)
                   for mode in MODES}
        self.assertNotEqual(histories["fetched"], histories["crop_compensated"])
        early, late = results["crop_compensated"]
        # The overlength stream still has eight documents buffered. These
        # explain the early gap despite nearly balanced effective counters.
        long = early["sources"]["long"]
        self.assertEqual(long["buffered_tokens"], 480)
        self.assertEqual(long["effective_tokens"] - long["retained_packed_tokens"], 480)
        self.assertGreater(early["error_inf_pp"], 5)
        self.assertLess(late["error_inf_pp"], 1)
        self.assertGreater(results["fetched"][-1]["error_inf_pp"], 20)

    def test_pure_and_zero_weight_exact_cropping(self):
        for length in (5, 9):
            record = simulate({"only": [(length,)]}, {"absent": 0, "only": 1}, [4],
                              context=4, buffer_size=1, mode="crop_compensated")[0]
            row = record["sources"]["only"]
            self.assertEqual(record["sources"]["absent"]["fetched_tokens"], 0)
            self.assertEqual(row["fetched_tokens"], length)
            self.assertEqual(row["effective_tokens"], 5)
            self.assertEqual(row["discarded_crop_tokens"], length - 5)
            self.assertEqual(row["generated_input_tokens"], 4)
            self.assertEqual(row["generated_target_tokens"], 4)
            self.assertEqual(record["error_inf_pp"], 0)
        pure = self.loader(weights={"short": 1., "no-files": 0.}, scheduling_mode="crop_compensated")
        self.assertEqual(set(next(pure)[2]["tokens"]), {"short"})

    def test_rank_partition_and_refill_boundaries(self):
        files = [[[1, 2, 3, 4], [5, 6, 7], [8, 9]], [[10, 11, 12]]]
        self.assertEqual(source_batches(files, rank=0, world=2, tokenizer_batch_size=2), [(1, 2), (3, 4), (8, 9), (10, 12)])
        self.assertEqual(source_batches(files, rank=1, world=2, tokenizer_batch_size=2), [(5, 6), (7,), (11,)])

    def test_capped_loader_matches_both_rank_streams(self):
        for rank in (0, 1):
            streams = {key: source_batches(files, rank=rank, world=2, tokenizer_batch_size=2)
                       for key, files in LAYOUT.items()}
            exposure = PretrainExposure(list(WEIGHTS.items()), B, T)
            loader = self.loader(exposure, scheduling_mode="capped_crop_compensated")
            expected = simulate(streams, WEIGHTS, [B*T*15], mode="capped_crop_compensated",
                                context=T, buffer_size=BUFFER)[0]
            with patch.object(dataloader, "get_dist_info", return_value=(True, rank, rank, 2)):
                for _ in range(15):
                    _, _, state = next(loader)
                    exposure.execute_batch()
            stats = exposure.checkpoint_stats(device="cpu", ddp=False, step=15, global_batch_size=B,
                                              report_capped_buffer=True)
            for name, row in expected["sources"].items():
                self.assertEqual(state["sources"][name]["epoch"] - 1, row["stream_restarts"])
                self.assertEqual(state["effective_tokens"][name], row["scheduling_tokens"])
                self.assertEqual(stats["sources"][name]["executed_input_tokens"], row["generated_input_tokens"])
                self.assertEqual(stats["sources"][name]["executed_target_tokens"], row["generated_target_tokens"])

    def test_resume_rejects_crop_state_in_both_modes(self):
        fresh = next(self.loader())[2]
        compensated = next(self.loader(scheduling_mode="crop_compensated"))[2]
        capped = next(self.loader(scheduling_mode="capped_crop_compensated"))[2]
        for mode, state in (("fetched", compensated), ("crop_compensated", fresh), ("crop_compensated", compensated),
                            ("fetched", capped), ("capped_crop_compensated", fresh), ("capped_crop_compensated", capped)):
            with self.assertRaisesRegex(ValueError, "resume is unsupported"):
                next(self.loader(scheduling_mode=mode, resume_state_dict=state))
        self.assertNotIn("scheduling_mode", next(self.loader(resume_state_dict=fresh))[2])

    def test_trainer_scheduler_defaults_and_overrides(self):
        resolve = dataloader.pretraining_scheduling_mode
        self.assertEqual(resolve(None, resuming=False), "capped_crop_compensated")
        self.assertEqual(resolve(None, resuming=True), "fetched")
        for mode in SIMULATOR_MODES:
            self.assertEqual(resolve(mode, resuming=False), mode)
        self.assertEqual(resolve("fetched", resuming=True), "fetched")
        for mode in ("crop_compensated", "capped_crop_compensated"):
            with self.assertRaisesRegex(ValueError, "resume is unsupported"):
                resolve(mode, resuming=True)


if __name__ == "__main__":
    unittest.main()
