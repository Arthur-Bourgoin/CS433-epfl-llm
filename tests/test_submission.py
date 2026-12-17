"""Offline submission checks using archive metadata and synthetic payloads."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.sft_calibration import calibrate_mixture
from runs import submission_inputs as inputs
from tasks.common import Task
from tasks.registry import build_sft_mixture


class DummyTask(Task):
    def __init__(self, source, size):
        super().__init__()
        self.source = source
        self.size = size

    def num_examples(self):
        return self.size

    def get_example(self, index):
        return self.source, index


class SubmissionTests(unittest.TestCase):
    def test_reference_hashes_and_ledger(self):
        inputs.check_code()
        inputs.check_ledger(inputs.recipe()["compute_ledger"])
        with self.assertRaisesRegex(ValueError, "Unexpected model lineage"):
            inputs.check_ledger({"stages": [], "train_flops": 0})

    def test_native_mixture_reconstructs_archive_and_all_candidate_indices(self):
        ref = inputs.reference()
        archive = ref["recipe"]["sft_candidate_pool"]

        def fixture(name, context_length, cache_dir):
            self.assertEqual(context_length, 1024)
            row = archive["sources"][name]
            count = row["prepared_conversations"]
            avg, remainder = divmod(row["tokens_per_prepared_pass"], count)
            lengths = np.full(count, avg, dtype=np.int64)
            lengths[:remainder] += 1
            return {}, lengths, np.zeros_like(lengths)

        with patch("nanochat.sft_calibration.load_cached_token_masses", side_effect=fixture):
            weights, stats = calibrate_mixture(ref["sft_proportions"], num_iterations=296,
                                               global_batch_size=256, context_length=1024, cache_dir="unused")
        self.assertEqual(weights, ref["sft_weights"])
        self.assertEqual(weights, ref["recipe"]["compute_ledger"]["stages"][1]["mixture"])
        self.assertEqual(stats["target_pool_content_tokens"], archive["target_pool_content_tokens"])
        self.assertEqual(list(stats["sources"]), ref["source_order"])

        dummy = {name: DummyTask(name, row["prepared_conversations"]) for name, row in archive["sources"].items()}
        with patch("tasks.registry.build_task", side_effect=lambda name: (dummy[name], dummy[name])):
            native, validation, _ = build_sft_mixture(ref["sft_weights"])
            calibrated, _, _ = build_sft_mixture(weights)
        count = 0
        expected_starts = [0]
        expected_source_indices = []
        for name, before in archive["sources"].items():
            after = stats["sources"][name]
            self.assertEqual(after["candidate_conversation_occurrences"], before["candidate_conversation_occurrences"])
            full, prefix = divmod(before["candidate_conversation_occurrences"], len(dummy[name]))
            for size in [len(dummy[name])] * full + ([prefix] if prefix else []):
                count += size
                expected_starts.append(count)
                expected_source_indices.append((name, size - 1))
        self.assertEqual(len(native), count)
        np.testing.assert_array_equal(native.starts, expected_starts)
        np.testing.assert_array_equal(calibrated.starts, native.starts)
        self.assertEqual([task[len(task) - 1] for task in native.tasks], expected_source_indices)
        order = list(range(count))
        random.Random(42).shuffle(order)
        np.testing.assert_array_equal(native.order, order)
        np.testing.assert_array_equal(calibrated.order, native.order)
        self.assertEqual([task.source for task in validation.tasks], ref["source_order"])
        self.assertEqual(stats["sources"]["metamathqa"]["candidate_conversation_occurrences"], 1)

    def test_native_finemath_selection_preserves_threshold_and_first_occurrence(self):
        import overnight_filters

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.parquet"
            pq.write_table(pa.table({"text": ["equal", "below", "below", "above"],
                                     "score": [4.21875, 4.218749, 10.0, 4.25]}), raw)
            decisions = inputs.native_decisions([raw], 4.21875)
            self.assertEqual(decisions[hashlib.sha256(b"equal").digest()], True)
            with patch.object(overnight_filters, "DECISIONS", decisions):
                self.assertTrue(overnight_filters.selected("equal", {}))
                self.assertFalse(overnight_filters.selected("below", {}))
                self.assertTrue(overnight_filters.selected("above", {}))

    def test_fresh_official_preparation_and_fingerprint_verification(self):
        from nanochat.datapipe import build_source

        cfg = inputs.config()
        ref = inputs.reference()
        kind, name = "pretrain", "codeparrot_joint10"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NANOCHAT_BASE_DIR=tmp):
            base = Path(tmp)
            tok = base / "tokenizer"
            tok.mkdir()
            for filename in ref["tokenizer_sha256"]:
                (tok / filename).write_text(filename)
                ref["tokenizer_sha256"][filename] = inputs.sha256(tok / filename)
            part = ({"fixture": True}, lambda: iter(f"synthetic paragraph {i}" for i in range(20)))
            manifest = build_source(name, kind, cfg[kind][name], [part], lambda doc: doc, [], num_workers=1)
            ref["recipe"]["compute_ledger"] = {"stages": [{"data": {kind: {name: manifest["fingerprint"]}}}]}
            with patch.object(inputs, "reference", return_value=ref):
                inputs.check_data(base)
                unexpected = base / "data" / name / "train" / "unexpected.parquet"
                unexpected.touch()
                with self.assertRaisesRegex(ValueError, "Unexpected prepared shards"):
                    inputs.check_data(base)

    def test_cli_packages_synthetic_checkpoint_and_checks_payload(self):
        ref = inputs.reference()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            env = dict(os.environ, NANOCHAT_BASE_DIR=tmp)
            src = base / "chatsft_checkpoints" / ref["model"]["spec"].split(":")[1]
            src.mkdir(parents=True)
            with ZipFile(src / "model_000296.pt", "w") as archive:
                archive.writestr("fixture", b"sample payload")
            recipe = ref["recipe"]
            (src / "meta_000296.json").write_text(json.dumps({
                "model_config": recipe["model_config"], "compute_ledger": recipe["compute_ledger"],
            }))
            tok = base / "tokenizer"
            tok.mkdir()
            for filename in ref["tokenizer_sha256"]:
                (tok / filename).write_text(filename)
                ref["tokenizer_sha256"][filename] = inputs.sha256(tok / filename)
            for stage in recipe["compute_ledger"]["stages"]:
                for kind, sources in stage["data"].items():
                    data = base / "data" if kind == "pretrain" else base / "data" / "sft"
                    for name, fingerprint in sources.items():
                        folder = data / name
                        folder.mkdir(parents=True)
                        (folder / "manifest.json").write_text(json.dumps({
                            "name": name, "kind": kind, "fingerprint": fingerprint,
                            "spec": inputs.config()[kind][name], "data_flops": 0, "counts": {"train": 1, "contaminated": 0},
                        }))
            out = base / "kit"
            run = subprocess.run([sys.executable, "-m", "scripts.make_submission", "--model", ref["model"]["spec"],
                                  "--runner", "runs/experiment.sh", "--data-card", "configs/submission/data_card.json",
                                  "--out", str(out)], cwd=inputs.ROOT, env=env, text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("OK, within budget", run.stdout)
            self.assertNotIn("WARNING", run.stdout)
            with patch.object(inputs, "reference", return_value=ref):
                inputs.check_package(out)
                with self.assertRaisesRegex(ValueError, "mismatched file"):
                    inputs.check_package(out, selected=True)
                bad = out / "data_manifest.json"
                report = json.loads(bad.read_text())
                report["problems"] = ["missing source"]
                bad.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "data warnings"):
                    inputs.check_package(out)

    def test_cli_checks_archived_score_and_strict_cap(self):
        from nanochat.compute import budget_report
        from scripts.evaluate import OFFICIAL_CONFIG

        ref = inputs.reference()["model"]
        ledger = inputs.recipe()["compute_ledger"]
        summary = {"num_problems": 638, "final_score": ref["overall_pp"] / 100, "subsets": {}}
        for name, n in {"code/mbpp_easy": 91, "code/python_math": 200,
                        "math/arithmetic": 200, "math/gsm8k_easy": 147}.items():
            summary["subsets"][name] = {"n": n, "accuracy": ref["subsets_pp"][name] / 100}
        budget = budget_report({"pretrain": ledger["stages"][0]["flops"], "sft": ledger["stages"][1]["flops"], "rl": 0})
        good = {"config": OFFICIAL_CONFIG, "suite": "data/val", "summary": summary, "budget": budget}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evaluation.json"
            path.write_text(json.dumps(good))
            inputs.check_evaluation(path, selected=True)
            bad = copy.deepcopy(good)
            bad["budget"]["total_flops"] = 3.01e18  # Below the official checker's tolerance, above our cap.
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "Invalid evaluation budget"):
                inputs.check_evaluation(path, selected=True)

    def test_runner_dry_run_orders_stages_and_keeps_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "not-created"
            env = dict(os.environ, NANOCHAT_BASE_DIR=str(base), SUBMISSION_OUT=str(base / "kit"))
            for ranks in (1, 2, 4, 8):
                out = subprocess.check_output(["bash", "runs/experiment.sh", "--dry-run"], cwd=inputs.ROOT,
                                              env=dict(env, NPROC=str(ranks)), text=True)
                commands = [shlex.split(line) for line in out.splitlines()]
                names = ["scripts.tok_train", "check-tokenizer", "scripts.prepare_data", "check-data",
                         "scripts.base_train", "scripts.chat_sft", "scripts.evaluate", "scripts.make_submission",
                         "check-package", "check-evaluation"]
                for name in names:
                    self.assertTrue(any(name in command for command in commands), name)
                self.assertIn(f"--nproc_per_node={ranks}", out)
                self.assertNotIn("scripts.chat_rl", out)
                self.assertNotIn("mixture-proportions", out)
                sft = next(command for command in commands if "scripts.chat_sft" in command)
                self.assertIn(inputs.reference()["sft_weights"], sft)
                self.assertIn("--repeat-to-iterations", sft)
                self.assertEqual(sft[sft.index("--batch-size") + 1], "256")
                pt = next(command for command in commands if "scripts.base_train" in command)
                self.assertEqual(pt[pt.index("--batch-size") + 1], "512")
            invalid = subprocess.run(["bash", "runs/experiment.sh", "--dry-run"], cwd=inputs.ROOT,
                                     env=dict(env, NPROC="3"), text=True, capture_output=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse(base.exists())


if __name__ == "__main__":
    unittest.main()
