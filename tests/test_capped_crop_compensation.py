"""Independent small-fixture checks for capped mixture scheduling."""
import unittest

from scripts.simulate_crop_compensation import MODES, simulate


def reference(streams, weights, context, size, rows, mode):
    """Recompute scheduling credit by scanning the physical buffer on every refill."""
    names = {source: index for index, source in enumerate(weights)}
    weights = tuple(weights.values())
    active = [index for index, weight in enumerate(weights) if weight > 0]
    streams = [streams.get(name, []) for name in names]
    cursors = [0] * len(names)
    packed = [0] * len(names)
    fetched, discarded = packed.copy(), packed.copy()
    inputs, targets = packed.copy(), packed.copy()
    buffer = []
    trace = []
    snapshots = []
    for _ in range(rows):
        pos = 0
        while pos <= context:
            while len(buffer) < size:
                if mode == "capped_crop_compensated":
                    counts = packed.copy()
                    for length, source, _ in buffer:
                        counts[source] += min(length, context + 1)
                elif mode == "crop_compensated":
                    counts = [f - c for f, c in zip(fetched, discarded)]
                else:
                    counts = fetched.copy()
                source = max(active, key=lambda i: weights[i] * (1 + sum(counts)) - counts[i])
                epoch, index = divmod(cursors[source], len(streams[source]))
                if index == 0:
                    document = 0
                else:
                    document = sum(map(len, streams[source][:index]))
                lengths = streams[source][index]
                trace.append(("fetch", tuple(names)[source], epoch, document, lengths))
                cursors[source] += 1
                fetched[source] += sum(lengths)
                buffer.extend((length, source, document + i) for i, length in enumerate(lengths))
            room = context + 1 - pos
            fitting = [(index, length) for index, (length, _, _) in enumerate(buffer) if length <= room]
            if fitting:
                pick = max(fitting, key=lambda item: item[1])[0]
            else:
                pick = min(range(len(buffer)), key=lambda i: buffer[i][0])
            length, source, document = buffer.pop(pick)
            keep = min(length, room)
            trace.append(("pack", tuple(names)[source], document, length, keep, length - keep))
            packed[source] += keep
            discarded[source] += length - keep
            for token in range(pos, pos + keep):
                if token != context:
                    inputs[source] += 1
                if token != 0:
                    targets[source] += 1
            pos += keep
        actual = [sum(length for length, owner, _ in buffer if owner == i) for i in range(len(names))]
        capped = [sum(min(length, context + 1) for length, owner, _ in buffer if owner == i) for i in range(len(names))]
        snapshots.append(list(zip(fetched, discarded, packed, actual, capped, inputs, targets)))
    return trace, snapshots


class CappedCompensationTests(unittest.TestCase):
    def test_traces_invariants_and_bound_match_independent_scan(self):
        batches = {"A": [(3, 6, 9), (11, 6), (7, 1)], "B": [(88, 6, 900), (2, 3), (100_000,)],
                   "C": [(5, 6), (4, 8, 9)]}
        for mixture in ({"A": .5, "B": .5, "C": 0}, {"A": .25, "B": .5, "C": .25},
                        {"A": 0, "B": 1, "C": 0}, {"A": 1, "B": 0, "C": 0}):
            for mode in (*MODES, "capped_crop_compensated"):
                trace = []
                context, size, rows = 8, 5, 40
                expected_trace, expected = reference(batches, mixture, context, size, rows, mode)
                actual = simulate(batches, mixture, [context * i for i in range(1, rows + 1)], mode=mode,
                                  context=context, buffer_size=size, trace=trace.append, credit_diagnostics=True)
                self.assertEqual(trace, expected_trace, (mode, mixture))
                fields = ("fetched_tokens", "discarded_crop_tokens", "retained_packed_tokens", "buffered_tokens",
                          "capped_buffered_tokens", "generated_input_tokens", "generated_target_tokens")
                for report, check in zip(actual, expected, strict=True):
                    self.assertLessEqual(report["peak_capped_buffered_tokens"], (size - 1 + 3) * (context + 1))
                    for row, values in zip(report["sources"].values(), check, strict=True):
                        self.assertEqual(tuple(row[k] for k in fields), values)
                        if mode == "capped_crop_compensated":
                            self.assertEqual(row["scheduling_tokens"], values[2] + values[4])
                            self.assertAlmostEqual(row["scheduling_contribution_pp"] + row["buffer_contribution_pp"],
                                                   row["packed_error_pp"])
                            self.assertLessEqual(abs(row["input_boundary_contribution_pp"]), 100 / (context + 1))

    def test_overlength_document_keeps_its_packing_length(self):
        trace = []
        # Both lengths receive six credits, but if the packer were fed capped
        # lengths it would choose the long document that was inserted first.
        row = simulate({"A": [(900,)], "B": [(6,)]}, {"A": .5, "B": .5}, [5],
                       mode="capped_crop_compensated", context=5, buffer_size=2, trace=trace.append)[0]
        self.assertEqual(trace, [("fetch", "A", 0, 0, (900,)), ("fetch", "B", 0, 0, (6,)),
                                 ("pack", "B", 0, 6, 6, 0)])
        self.assertEqual(row["sources"]["A"]["buffered_tokens"], 900)
        self.assertEqual(row["sources"]["A"]["scheduling_tokens"], 6)
        self.assertEqual(row["sources"]["B"]["scheduling_tokens"], 6)

    def test_partial_crop_debits_only_the_credit_that_was_granted(self):
        report = simulate({"A": [(4,), (900,)]}, {"A": 1}, [5], mode="capped_crop_compensated",
                          context=5, buffer_size=1)[0]["sources"]["A"]
        self.assertEqual(report["discarded_crop_tokens"], 898)
        self.assertEqual(report["scheduling_tokens"], 6)
        self.assertEqual(report["capped_buffered_tokens"], 0)
        self.assertEqual(report["generated_input_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
