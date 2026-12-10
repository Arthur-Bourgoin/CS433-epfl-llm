from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tiktoken

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts.compute_sft_token_masses import (
    COUNTING_VERSION,
    DEFAULT_SOURCES,
    ROOT,
    cache_source,
    conversation_counts,
    implementation_identity,
    main,
)
from tasks.registry import build_sft_mixture


def conversation(prompt, answer):
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


class TokenMassTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cache = self.base / "cache"
        env = patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.base)})
        env.start()
        self.addCleanup(env.stop)
        self.tokenizer = self.write_tokenizer()

    def write_tokenizer(self, name="token_mass_fixture"):
        # A local byte encoding with the official special tokens and renderer.
        encoding = tiktoken.Encoding(
            name=name,
            pat_str=r"(?s).+",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)},
        )
        tokenizer = RustBPETokenizer(encoding, "<|bos|>")
        tokenizer.save(self.base / "tokenizer")
        return tokenizer

    def write_source(self, rows, filter_name=None, source="gsm8k"):
        root = self.base / "data" / "sft" / source
        root.mkdir(parents=True, exist_ok=True)
        contents = "".join(json.dumps(row) + "\n\n" for row in rows).encode()
        (root / "train.jsonl").write_bytes(contents)
        spec = {"registry": source}
        if filter_name:
            spec["filter"] = filter_name
        sha = hashlib.sha256(contents).hexdigest()
        fingerprint = hashlib.sha256(json.dumps([spec, sha]).encode()).hexdigest()
        (root / "manifest.json").write_text(json.dumps({
            "spec": spec,
            "fingerprint": fingerprint,
            "counts": {"train": len(rows)},
            "outputs": [{"file": "train.jsonl", "content_sha256": sha}],
        }))
        return root

    def test_counts_match_loader_shift_and_truncation(self):
        row = conversation("prompt", "answer")
        full_ids, _ = self.tokenizer.render_conversation(row)
        for capacity in (4, 12, len(full_ids), len(full_ids) + 2):
            with self.subTest(capacity=capacity):
                ids, mask = self.tokenizer.render_conversation(row, max_tokens=capacity)
                targets = [token if keep else -1 for token, keep in zip(ids[1:], mask[1:])]
                self.assertEqual(
                    conversation_counts(self.tokenizer, row, capacity),
                    (len(ids), sum(target != -1 for target in targets), len(full_ids) > capacity),
                )
        self.assertEqual(conversation_counts(self.tokenizer, row, 4), (4, 0, True))
        self.assertEqual(conversation_counts(self.tokenizer, row, 100)[1], len("answer") + 1)

    def test_tool_call_and_tool_output_masks(self):
        row = conversation("q", [
            {"type": "text", "text": "a"},
            {"type": "python", "text": "1+2"},
            {"type": "python_output", "text": "3"},
            {"type": "text", "text": "b"},
        ])
        ids, mask = self.tokenizer.render_conversation(row)
        targets = [tok for tok, keep in zip(ids[1:], mask[1:]) if keep]
        self.assertEqual(self.tokenizer.decode(targets), "a<|python_start|>1+2<|python_end|>b<|assistant_end|>")
        self.assertEqual(conversation_counts(self.tokenizer, row, 100), (len(ids), len(targets), False))
        # Truncate inside the tool output. The kept output positions are still masked.
        cap = ids.index(self.tokenizer.encode_special("<|output_end|>"))
        self.assertEqual(conversation_counts(self.tokenizer, row, cap), (cap, 6, True))

    def test_cache_arrays_follow_fractional_prefix_order_and_sum_to_totals(self):
        rows = [conversation("q", "aaaa"), conversation("q", "b"),
                conversation("x" * 25, "ccc"), {"question": "q", "answer": "dd"}]
        self.write_source(rows)
        path, metadata, reused = cache_source("gsm8k", 11, self.cache)
        self.assertFalse(reused)
        with np.load(path, allow_pickle=False) as cache:
            lengths, supervised = cache["content_lengths"], cache["supervised_counts"]
        np.testing.assert_array_equal(lengths, [10, 7, 12, 8])
        np.testing.assert_array_equal(supervised, [5, 2, 0, 3])
        self.assertTrue(np.all(supervised <= lengths))
        mixture, _, _ = build_sft_mixture("gsm8k:1.5")
        prefix = mixture.tasks[-1]
        self.assertEqual(len(prefix), 2)
        try:
            prefix_counts = [conversation_counts(self.tokenizer, prefix[i], 12)[:2] for i in range(len(prefix))]
        finally:
            prefix.task._file.close()
        self.assertEqual(prefix_counts, list(zip(lengths[:2], supervised[:2])))
        summary = metadata["summary"]
        self.assertEqual(summary["total_content_tokens"], int(lengths.sum()))
        self.assertEqual(summary["total_supervised_targets"], int(supervised.sum()))
        self.assertEqual(summary["truncated_percent"], 25)
        self.assertEqual(summary["zero_supervision_percent"], 25)
        self.assertEqual(summary["content_length_percentiles"]["p50"], 9)

    def test_cache_reuse_and_invalidation(self):
        rows = [conversation("q", "a")]
        self.write_source(rows)
        first, expected, _ = cache_source("gsm8k", 32, self.cache)
        with patch("nanochat.tokenizer.get_tokenizer", side_effect=AssertionError("cache should avoid rendering")):
            path, metadata, reused = cache_source("gsm8k", 32, self.cache)
        self.assertEqual((path, metadata, reused), (first, expected, True))

        shorter, _, reused = cache_source("gsm8k", 16, self.cache)
        self.assertNotEqual(first, shorter)
        self.assertFalse(reused)
        self.write_tokenizer(name="replacement_encoding")
        retokenized, _, reused = cache_source("gsm8k", 32, self.cache)
        self.assertNotEqual(first, retokenized)
        self.assertFalse(reused)

        self.write_source(rows, filter_name="fixture:keep")
        filtered, _, reused = cache_source("gsm8k", 32, self.cache)
        self.assertNotEqual(retokenized, filtered)
        self.assertFalse(reused)
        self.write_source([conversation("q", "longer answer")], filter_name="fixture:keep")
        rebuilt, _, reused = cache_source("gsm8k", 32, self.cache)
        self.assertNotEqual(filtered, rebuilt)
        self.assertFalse(reused)
        with patch("scripts.compute_sft_token_masses.implementation_identity",
                   return_value={**implementation_identity(), "tiktoken_version": "fixture-update"}):
            rerendered, _, reused = cache_source("gsm8k", 32, self.cache)
        self.assertNotEqual(rebuilt, rerendered)
        self.assertFalse(reused)

    def test_counting_version_change_invalidates_cache(self):
        self.write_source([conversation("q", "a")])
        first, _, _ = cache_source("gsm8k", 32, self.cache)
        with patch("scripts.compute_sft_token_masses.COUNTING_VERSION", COUNTING_VERSION + 1):
            changed, metadata, reused = cache_source("gsm8k", 32, self.cache)
        self.assertNotEqual(changed, first)
        self.assertFalse(reused)
        self.assertEqual(metadata["identity"]["implementation"]["counting_version"], COUNTING_VERSION + 1)

    def test_identity_tracks_reader_and_renderer_but_survives_training_edits(self):
        self.write_source([conversation("q", "a")])
        repo = self.base / "repo"
        dependencies = ("nanochat/tokenizer.py", "tasks/common.py", "tasks/customjson.py", "tasks/registry.py")
        for name in (*dependencies, "scripts/chat_sft.py", "scripts/compute_sft_token_masses.py"):
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT / name).read_bytes())

        with patch("scripts.compute_sft_token_masses.ROOT", repo):
            first, _, _ = cache_source("gsm8k", 32, self.cache)
            for name in ("scripts/chat_sft.py", "scripts/compute_sft_token_masses.py"):
                with (repo / name).open("a") as f:
                    f.write("\n# Unrelated instrumentation or CLI edit\n")
            with patch("nanochat.tokenizer.get_tokenizer", side_effect=AssertionError("expected a cache hit")):
                cached, _, reused = cache_source("gsm8k", 32, self.cache)
            self.assertEqual(cached, first)
            self.assertTrue(reused)

            for name in dependencies:
                with self.subTest(name=name):
                    path = repo / name
                    path.write_bytes(path.read_bytes() + b"\n# Changed dependency\n")
                    changed, _, reused = cache_source("gsm8k", 32, self.cache)
                    self.assertNotEqual(changed, first)
                    self.assertFalse(reused)
                    path.write_bytes((ROOT / name).read_bytes())

    def test_rejects_train_data_changed_without_manifest_update(self):
        root = self.write_source([conversation("q", "a")])
        cache_source("gsm8k", 32, self.cache)
        with (root / "train.jsonl").open("a") as f:
            f.write(json.dumps(conversation("q", "b")) + "\n")
        with self.assertRaisesRegex(ValueError, "does not match the prepared manifest"):
            cache_source("gsm8k", 32, self.cache)

    def test_cli_writes_json_summary_for_all_six_sources(self):
        for source in DEFAULT_SOURCES:
            self.write_source([conversation("q", "a")], source=source)
        report_path = self.base / "summary.json"
        with patch("sys.argv", ["compute_sft_token_masses", "--output", str(report_path)]):
            with redirect_stdout(io.StringIO()) as stdout:
                main()
        report = json.loads(report_path.read_text())
        self.assertEqual([row["identity"]["source"] for row in report], list(DEFAULT_SOURCES))
        for row in report:
            self.assertEqual(row["identity"]["context_length"], 1024)
            self.assertEqual(row["summary"]["total_content_tokens"], 7)
            self.assertTrue(Path(row["cache_path"]).is_file())
        self.assertIn("gsm8k (computed)", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
