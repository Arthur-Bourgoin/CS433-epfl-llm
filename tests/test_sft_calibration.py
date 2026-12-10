import argparse
import ast
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from nanochat.sft_calibration import calibrate_mixture, parse_proportions
from tasks.registry import build_sft_mixture
import test_sft_token_masses as fixtures
from test_sft_token_masses import conversation
from scripts.compute_sft_token_masses import cache_source


class CalibrationTests(unittest.TestCase):
    def test_exact_fractional_pools_and_tiny_source(self):
        sizes = {
            "tiny_alias": ([10], [4]),
            "big": ([50, 25, 30], [40, 4, 17]),
        }

        def fake_cache(name, *_):
            return (None, *map(np.array, sizes[name]))

        kwargs = dict(num_iterations=1, global_batch_size=1, context_length=98, pool_margin=1, cache_dir=".")
        with patch("nanochat.sft_calibration.load_cached_token_masses", side_effect=fake_cache):
            mix, data = calibrate_mixture("tiny_alias:0.999,big:0.001,unused:0", **kwargs)
            self.assertEqual(list(data["sources"]), ["tiny_alias", "big"])
            self.assertEqual(data["sources"]["tiny_alias"]["candidate_conversation_occurrences"], 10)
            self.assertEqual(data["sources"]["big"]["candidate_content_tokens"], 50)
            self.assertEqual(data["sources"]["big"]["candidate_supervised_targets"], 40)
            self.assertEqual(data["realized_pool_content_tokens"], 150)
            self.assertEqual(data["sources"]["big"]["candidate_content_proportion"], 1 / 3)
            self.assertEqual(mix, "tiny_alias:9.8901,big:0.0009428571428571429")
            _, pure = calibrate_mixture("tiny_alias:1", **{**kwargs, "global_batch_size": 1000})
            self.assertEqual(pure["sources"]["tiny_alias"]["candidate_conversation_occurrences"], 9900)

    def test_cache_validation_and_exact_builder_count(self):
        # Reuse the local fixture builder and official byte tokenizer from the offline tests.
        fixture = fixtures.TokenMassTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.write_source([conversation("q", "aaaa"), conversation("q", "b"),
                              conversation("q", "ccc")])
        kwargs = dict(num_iterations=1, global_batch_size=4, context_length=10,
                      pool_margin=1, cache_dir=fixture.cache)
        with self.assertRaisesRegex(ValueError, "regenerate with"):
            calibrate_mixture("gsm8k:1", **kwargs)
        cache_source("gsm8k", 10, fixture.cache)
        mix, data = calibrate_mixture("gsm8k:1", **kwargs)
        self.assertEqual(len(build_sft_mixture(mix)[0]),
                         data["sources"]["gsm8k"]["candidate_conversation_occurrences"])
        fixture.write_source([conversation("q", "new data")])
        with self.assertRaisesRegex(ValueError, "regenerate with"):
            calibrate_mixture("gsm8k:1", **kwargs)

    def test_invalid_inputs_and_legacy_args(self):
        for spec in ("", "a", "a:0", "a:0.5", "a:nan", "a:inf", "a:-1,b:2", "a:0.5,a:0.5"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_proportions(spec)
        for bad in (dict(num_iterations=-1), dict(global_batch_size=0), dict(context_length=0),
                    dict(pool_margin=float("inf")), dict(pool_margin=0.9)):
            dims = dict(num_iterations=148, global_batch_size=512, context_length=1024)
            with self.assertRaises(ValueError):
                calibrate_mixture("a:1", **(dims | bad))

        # Run the real CLI parser without importing the training script's top-level loop.
        path = Path(__file__).resolve().parents[1] / "scripts" / "chat_sft.py"
        tree = ast.parse(path.read_text())
        first = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "parser")
        last = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "user_config")
        parser_code = compile(ast.Module(body=tree.body[first:last + 1], type_ignores=[]), str(path), "exec")

        for argv, mixture in (([], "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"),
                              (["--mixture", "gsm8k:2,mbpp:0.1"], "gsm8k:2,mbpp:0.1")):
            scope = {"argparse": argparse}
            with patch.object(sys, "argv", ["chat_sft", *argv]):
                exec(parser_code, scope)
            self.assertEqual(scope["args"].mixture, mixture)
        with redirect_stderr(io.StringIO()):
            for argv in (["--mixture", "mbpp:1", "--mixture-proportions", "mbpp:1", "--num-iterations", "148"],
                         ["--mixture-proportions", "mbpp:1"]):
                with patch.object(sys, "argv", ["chat_sft", *argv]), self.assertRaises(SystemExit):
                    exec(parser_code, {"argparse": argparse})

    def test_nominal_target_and_uniform_proportions(self):
        with patch("nanochat.sft_calibration.load_cached_token_masses",
                   return_value=(None, np.array([3, 5]), np.array([1, 2]))):
            _, data = calibrate_mixture("a:0.5,b:0.5", num_iterations=148, global_batch_size=512,
                                        context_length=1024, cache_dir=".")
        self.assertEqual(data["target_pool_content_tokens"], 85_437_440)
        self.assertEqual(data["sources"]["a"]["candidate_content_proportion"], 0.5)
