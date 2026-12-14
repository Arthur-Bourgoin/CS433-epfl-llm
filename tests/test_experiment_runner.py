"""CPU-only coverage for orchestration, checkpoint lineage and collection."""
import copy
from contextlib import ExitStack
import csv
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from nanochat.compute import ledger_add_stage
from scripts import run_experiment as runner
from scripts.collect_results import collect
from scripts.experiment_checkpoints import CHECKPOINT_DIRS, read_json, tokenizer_fingerprints
from scripts.plan_budget import build_model


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = read_json(ROOT / "experiments/mixture_variance/V01/config.json")


class RunnerTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.workspace = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.base = self.workspace / "nanochat"
        self.experiments = self.workspace / "experiments"
        (self.base / "tokenizer").mkdir(parents=True)
        for name in ("tokenizer.pkl", "token_bytes.pt"):
            (self.base / "tokenizer" / name).write_bytes(name.encode())
        self.manifest = self.base / "data/probe/manifest.json"
        self.manifest.parent.mkdir(parents=True)
        runner.write_json(self.manifest, {"fingerprint": "probe-v1"})
        stack.enter_context(patch.dict("os.environ", {"NANOCHAT_BASE_DIR": str(self.base)}))
        stack.enter_context(patch.object(runner, "ROOT", self.workspace))
        stack.enter_context(patch.object(runner, "provenance", lambda config: {"config": config}))
        stack.enter_context(patch.object(runner, "runtime_info", lambda world: {"num_gpus": world}))
        self.calls = []
        self.failure = None
        self.sft_cost_override = None
        self.omit_capped_metadata = False
        self.arch = asdict(build_model({"depth": 12, "max_seq_len": 1024}).config)
        stack.enter_context(patch.object(runner.Experiment, "call", autospec=True, side_effect=self.call))

    def config(self, eid, mode, checkpoint=None):
        config = copy.deepcopy(HISTORICAL)
        config.update(experiment_id=eid, mode=mode)
        config["runtime"]["num_gpus"] = 2
        config["evaluation"]["loss_sources"] = {"domain": "probe"}
        if mode in {"sft", "eval"}:
            config["checkpoint"] = {"experiment_id": checkpoint[0], "tag": "rayane_" + checkpoint[0],
                                    "step": checkpoint[2], "source": checkpoint[1]}
            config.pop("pretraining")
        if mode in {"pretrain", "eval"}:
            config.pop("sft")
        if mode == "eval":
            config.pop("architecture")
            config.pop("seed")
        return config

    def write_config(self, config, folder=None, category="joint"):
        directory = self.experiments / category / (folder or config["experiment_id"])
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "config.json"
        runner.write_json(path, config)
        return path

    def execute(self, config):
        return runner.run_experiment(self.write_config(config), self.base)

    def test_pretraining_scheduling_flag_is_explicit_and_validated(self):
        config = self.config("scheduler", "pretrain")
        path = self.write_config(config)
        historical = runner.run_experiment(path, self.base, dry_run=True)
        self.assertEqual(historical["pretraining"]["scheduling_mode"], "fetched")
        self.assertEqual(read_json(path), config)
        command = runner.training_command(historical, "pretraining", "test")
        self.assertEqual(command[command.index("--scheduling-mode") + 1], "fetched")
        for mode in ("fetched", "crop_compensated", "capped_crop_compensated"):
            with self.subTest(mode=mode):
                config["pretraining"]["scheduling_mode"] = mode
                planned = runner.plan(copy.deepcopy(config))
                command = runner.training_command(planned, "pretraining", "test")
                self.assertEqual(command[command.index("--scheduling-mode") + 1], mode)
                self.assertEqual(planned["planned_compute"], historical["planned_compute"])
        config["pretraining"]["scheduling_mode"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "pretraining.scheduling_mode"):
            runner.plan(config)

    def test_pretraining_scheduler_is_recorded_in_artifacts(self):
        config = self.config("scheduler", "pretrain")
        config["pretraining"]["scheduling_mode"] = "capped_crop_compensated"
        result = self.execute(config)
        directory = self.experiments / "joint" / "scheduler"
        self.assertEqual(result["pretraining_scheduling_mode"], "capped_crop_compensated")
        self.assertEqual(read_json(directory / "resolved_config.json")["pretraining"]["scheduling_mode"],
                         "capped_crop_compensated")
        self.assertEqual(read_json(directory / "provenance.json")["config"]["pretraining"]["scheduling_mode"],
                         "capped_crop_compensated")

    def test_capped_run_requires_checkpoint_evidence(self):
        self.omit_capped_metadata = True
        config = self.config("missing_capped_metadata", "pretrain")
        config["pretraining"]["scheduling_mode"] = "capped_crop_compensated"
        with self.assertRaisesRegex(ValueError, "does not confirm capped"):
            self.execute(config)

    def call(self, experiment, stage, command):
        self.calls.append((experiment.eid, stage, command))
        with (experiment.directory / "train.log").open("a") as log:
            log.write(stage + "\n")
        config = experiment.config
        if stage in {"pretraining", "sft"}:
            is_base = stage == "pretraining"
            source = "base" if is_base else "sft"
            path = self.base / CHECKPOINT_DIRS[source] / experiment.tag
            path.mkdir(parents=True)
            stage_config = config[stage]
            step = stage_config["iterations"] - int(stage == self.failure)
            training = {} if is_base else {"parent": f"base:{command[command.index('--model-tag') + 1]}:"
                                                     f"{command[command.index('--model-step') + 1]}"}
            parent = {"stages": [], "train_flops": 0.0}
            if not is_base:
                _, parent_tag, parent_step = training["parent"].split(":")
                parent = read_json(self.base / CHECKPOINT_DIRS["base"] / parent_tag
                                   / f"meta_{int(parent_step):06d}.json")["compute_ledger"]
            cost = stage_config["planned_flops"] * step / stage_config["iterations"]
            if not is_base and self.sft_cost_override is not None:
                cost = self.sft_cost_override
            ledger = ledger_add_stage(parent, "base_train" if is_base else "sft", cost,
                                      step=step, model_tag=experiment.tag,
                                      tokens=step * stage_config["batch_tokens"],
                                      data={"pretrain" if is_base else "sft": {"arbitrary.alias": "test"}},
                                      **training)
            meta = {"step": step, "model_config": self.arch,
                    "user_config": {"num_iterations": stage_config["iterations"]}, "compute_ledger": ledger}
            if is_base:
                meta["pretrain_exposure"] = {"sources": {"arbitrary.alias": {"actual_input_proportion": 1.0}}}
                if stage_config["scheduling_mode"] == "capped_crop_compensated" and not self.omit_capped_metadata:
                    mode = stage_config["scheduling_mode"]
                    meta["user_config"]["scheduling_mode"] = mode
                    meta["dataloader_state_dict"] = {"scheduling_mode": mode}
                    meta["pretrain_exposure"]["totals"] = {"capped_buffered_tokens": 0}
            else:
                meta["sft_exposure"] = {"sources": {"magicoder_filtered": {"actual_supervised_proportion": 0.8}}}
                if "--mixture-proportions" in command:
                    meta["sft_calibration"] = {"sources": {"magicoder_filtered": {"repetition_weight": 0.8}}}
            runner.write_json(path / f"meta_{step:06d}.json", meta)
            files = [f"model_{step:06d}.pt",
                     *(f"optim_{step:06d}_rank{rank}.pt" for rank in range(config["runtime"]["num_gpus"]))]
            for filename in files:
                with ZipFile(path / filename, "w") as archive:
                    archive.writestr("synthetic/data.pkl", "mock checkpoint")
        if stage == self.failure:
            raise RuntimeError(f"simulated failure in {stage}")
        if stage == "official_evaluation":
            subsets = {f"validation/{name}": {"accuracy": 0.1}
                       for name in ("arithmetic", "gsm8k_easy", "python_math", "mbpp_easy")}
            runner.write_json(experiment.directory / "evaluation.json",
                              {"summary": {"subsets": subsets, "final_score": 0.1},
                               "budget": {"within_budget": True}})
            (experiment.directory / "outputs.jsonl").write_text('{"correct": true}\n')
        if stage.endswith("_domain_loss"):
            phase = stage.removesuffix("_domain_loss")
            path = Path(command[command.index("--output") + 1])
            runner.write_json(path, {"metric": "cross_entropy_nats_per_token",
                                     "stages": {phase: {"domain": {"cross_entropy": 1.5,
                                                                    "tokens": 524288, "source": "probe"}}}})

    def parent(self, name="P"):
        config = self.config(name, "pretrain")
        self.execute(config)
        return name, "base", config["pretraining"]["iterations"]

    def test_parent_two_children_and_recovery(self):
        parent = self.parent()
        before = {path: path.read_bytes() for path in (self.base / "base_checkpoints/rayane_P").iterdir()}
        config = self.config("Q1", "sft", parent)
        config["sft"].pop("mixture")
        config["sft"].update(mixture_proportions={"magicoder_filtered": 0.5, "smoltalk_filtered": 0.5},
                             pool_margin=1.2)
        q1 = self.execute(config)
        self.assertEqual(q1["stages"]["pretraining_domain_loss"]["status"], "reused")
        self.assertAlmostEqual(q1["lineage_compute"]["additional_training_flops"], q1["compute"]["sft_flops"])
        self.assertEqual(q1["validation_loss"]["domain"], 1.5)
        self.assertEqual(set(q1["benchmarks"]), {"arithmetic", "gsm8k_easy", "python_math", "mbpp_easy", "overall"})
        command = next(command for eid, stage, command in self.calls if (eid, stage) == ("Q1", "sft"))
        self.assertIn("magicoder_filtered:0.5,smoltalk_filtered:0.5", command)
        self.assertIn("--pool-margin", command)
        self.assertIn("--repeat-to-iterations", command)
        self.assertNotIn("--mixture", command)
        self.failure = "official_evaluation"
        legacy = self.config("Q2", "sft", parent)
        with self.assertRaisesRegex(RuntimeError, "simulated failure"):
            self.execute(legacy)
        q2 = read_json(self.experiments / "joint/Q2/results.json")
        self.assertEqual(q2["stages"]["sft"]["status"], "completed")
        self.assertEqual(q2["stages"]["official_evaluation"]["status"], "failed")
        self.assertEqual(q1["parent"], q2["parent"])
        self.assertNotEqual(q1["checkpoint"], q2["checkpoint"])
        q2_command = next(command for eid, stage, command in self.calls if (eid, stage) == ("Q2", "sft"))
        self.assertIn("--mixture", q2_command)
        self.assertEqual(q2["source_checkpoint"]["step"], parent[2])
        with self.assertRaises(FileExistsError):
            runner.run_experiment(self.experiments / "joint/Q2/config.json", self.base)
        self.failure = None
        evaluation = self.config("Q2_eval", "eval", ("Q2", "sft", legacy["sft"]["iterations"]))
        evaluation.update(keep_pretraining_checkpoint=False, keep_sft_checkpoint=False)
        recovered = self.execute(evaluation)
        self.assertEqual(recovered["benchmarks"]["overall"], 0.1)
        self.assertEqual(recovered["lineage_compute"]["additional_training_flops"], 0)
        self.assertEqual(recovered["stages"]["pretraining_domain_loss"]["status"], "reused")
        self.assertFalse(any(eid == "Q2_eval" and stage in {"pretraining", "sft"} for eid, stage, _ in self.calls))
        self.assertEqual(sum(stage == "pretraining_domain_loss" for _, stage, _ in self.calls), 1)
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assertEqual(q2, read_json(self.experiments / "joint/Q2/results.json"))
        for retained in recovered["checkpoint_retention"].values():
            self.assertEqual(retained["status"], "retained")
            self.assertFalse(retained["created_by_experiment"])
            self.assertTrue(Path(retained["directory"]).is_dir())
        self.assertTrue(Path(q2["checkpoint"]).is_file())

        total = read_json(self.workspace / "results/exploration_summary.json")
        self.assertEqual(total["unique_stage_count"], 3)
        self.assertAlmostEqual(total["recorded_training_flops"],
                               q1["compute"]["total_flops"] + q2["compute"]["sft_flops"])
        with (self.workspace / "results/joint/joint.csv").open() as stream:
            rows = {row["id"]: row for row in csv.DictReader(stream)}
        self.assertEqual(rows["Q1"]["sft_exposure.sources.magicoder_filtered.actual_supervised_proportion"], "0.8")
        self.assertEqual(rows["Q2"][r"pretrain_exposure.sources.arbitrary\.alias.actual_input_proportion"], "1.0")
        self.assertEqual(rows["Q2"]["sft_calibration.sources.magicoder_filtered.repetition_weight"], "")

    def test_parent_compatibility_and_budget(self):
        parent = self.parent()
        config = self.config("Q", "sft", parent)
        path = self.write_config(config)
        result = runner.run_experiment(path, self.base, dry_run=True)
        self.assertEqual(result["resolved_checkpoint"]["step"], parent[2])
        self.assertFalse(path.with_name("results.json").exists())
        variants = [
            ({"architecture": {**config["architecture"], "context_length": 512}}, "architecture"),
            ({"checkpoint": {**config["checkpoint"], "step": 1}}, "checkpoint file"),
            ({"runtime": {"num_gpus": 4}}, "topology"),
            ({"output_tag": "rayane_P"}, "must differ"),
            ({"sft": {**config["sft"], "iterations": 1000}}, "exceeds B"),
        ]
        for changes, error in variants:
            with self.subTest(error=error):
                runner.write_json(path, {**config, **changes})
                with self.assertRaisesRegex(ValueError, error):
                    runner.run_experiment(path, self.base, dry_run=True)
        runner.write_json(path, config)
        (self.base / "tokenizer/tokenizer.pkl").write_bytes(b"wrong tokenizer")
        with self.assertRaisesRegex(ValueError, "Tokenizer fingerprint mismatch"):
            runner.run_experiment(path, self.base, dry_run=True)
        (self.base / "tokenizer/tokenizer.pkl").write_bytes(b"tokenizer.pkl")
        runner.write_json(self.manifest, {"fingerprint": "probe-v2"})
        with self.assertRaisesRegex(ValueError, "original domain validation"):
            runner.run_experiment(path, self.base)
        self.assertFalse(any(eid == "Q" and stage == "sft" for eid, stage, _ in self.calls))

    def test_full_and_legacy_checkpoint(self):
        config = self.config("F", "full")
        result = self.execute(config)
        resolved = read_json(self.experiments / "joint/F/resolved_config.json")
        for name in ("pretraining", "sft"):
            self.assertIs(resolved[f"keep_{name}_checkpoint"], True)
            retained = result["checkpoint_retention"][name]
            self.assertEqual(retained["status"], "retained")
            self.assertTrue(Path(retained["directory"]).is_dir())
        self.assertEqual([stage for _, stage, _ in self.calls],
                         ["pretraining", "sft", "official_evaluation", "pretraining_domain_loss", "sft_domain_loss"])
        self.assertEqual(result["lineage_compute"]["total_training_flops"],
                         result["lineage_compute"]["additional_training_flops"])
        step = config["pretraining"]["iterations"]
        old = self.config("Old", "sft", ("F", "base", step))
        (self.base / f"base_checkpoints/rayane_F/runner_{step:06d}.json").unlink()
        path = self.write_config(old)
        with self.assertRaisesRegex(ValueError, "legacy tokenizer fingerprint"):
            runner.run_experiment(path, self.base, dry_run=True)
        old["checkpoint"].update(training_world_size=2,
                                 tokenizer_sha256=tokenizer_fingerprints(self.base)["tokenizer.pkl"])
        old["runtime"]["num_gpus"] = 4
        old["sft"]["load_optimizer"] = 0
        runner.write_json(path, old)
        self.assertEqual(runner.run_experiment(path, self.base, dry_run=True)["resolved_checkpoint"]["step"], step)
        (self.base / f"base_checkpoints/rayane_F/optim_{step:06d}_rank1.pt").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Incomplete or invalid PyTorch checkpoint"):
            runner.run_experiment(path, self.base, dry_run=True)

    def test_discard_checkpoints_after_saving_successful_results(self):
        config = self.config("Discard", "full")
        config.update(keep_pretraining_checkpoint=False, keep_sft_checkpoint=False)
        directory = self.experiments / "joint/Discard"

        def collect_before_cleanup(root, output):
            saved = read_json(directory / "results.json")
            self.assertEqual(saved["status"], "completed")
            for record in saved["checkpoint_retention"].values():
                self.assertEqual(record["status"], "retained")
                runner.write_json(Path(record["directory"]) / "meta_000001.json", {"step": 1})
            return collect(root, output)

        with patch.object(runner, "collect", side_effect=collect_before_cleanup):
            result = self.execute(config)
        self.assertEqual(result, read_json(directory / "results.json"))
        for name, record in result["checkpoint_retention"].items():
            self.assertEqual(record["status"], "deleted")
            self.assertFalse(Path(record["directory"]).exists())
            archive = Path(record["metadata_archive"])
            step = config[name]["iterations"]
            self.assertEqual(read_json(archive / "meta_000001.json"), {"step": 1})
            self.assertEqual(read_json(archive / f"meta_{step:06d}.json")["step"], step)
            self.assertTrue((archive / f"runner_{step:06d}.json").is_file())
        for artifact in ("pretraining_meta.json", "checkpoint_meta.json", "evaluation.json",
                         "outputs.jsonl", "domain_losses.json", "train.log"):
            self.assertTrue((directory / artifact).is_file(), artifact)
        collect(self.experiments, self.workspace / "results")
        summary = read_json(self.workspace / "results/exploration_summary.json")
        self.assertEqual(summary["unique_stage_count"], 2)
        self.assertEqual(summary["recorded_training_flops"], result["compute_ledger"]["train_flops"])
        self.assertIn("pretrain_exposure", result)
        self.assertIn("sft_exposure", result)

    def test_discard_sft_child_and_keep_reused_parent(self):
        parent = self.parent()
        config = self.config("DiscardChild", "sft", parent)
        config.update(keep_pretraining_checkpoint=False, keep_sft_checkpoint=False)
        result = self.execute(config)
        records = result["checkpoint_retention"]
        self.assertEqual(records["sft"]["status"], "deleted")
        self.assertFalse(Path(records["sft"]["directory"]).exists())
        self.assertEqual(records["pretraining"]["status"], "retained")
        self.assertFalse(records["pretraining"]["created_by_experiment"])
        self.assertTrue(Path(records["pretraining"]["directory"]).is_dir())
        next_child = self.config("NextChild", "sft", parent)
        self.assertEqual(self.execute(next_child)["status"], "completed")

    def test_keep_checkpoints_on_training_evaluation_or_collection_failure(self):
        failures = ("pretraining", "sft", "official_evaluation", "sft_domain_loss", "collection")
        for index, failure in enumerate(failures):
            with self.subTest(failure=failure):
                config = self.config(f"Failure{index}", "full")
                config.update(keep_pretraining_checkpoint=False, keep_sft_checkpoint=False)
                self.failure = failure
                if failure == "collection":
                    with patch.object(runner, "collect", side_effect=OSError("collection failed")):
                        with self.assertRaisesRegex(OSError, "collection failed"):
                            self.execute(config)
                else:
                    with self.assertRaisesRegex(RuntimeError, f"simulated failure in {failure}"):
                        self.execute(config)
                path = self.experiments / "joint" / config["experiment_id"] / "results.json"
                records = read_json(path)["checkpoint_retention"]
                expected = {"pretraining"} if failure == "pretraining" else {"pretraining", "sft"}
                self.assertEqual(records.keys(), expected)
                for record in records.values():
                    self.assertEqual(record["status"], "retained")
                    self.assertTrue(Path(record["directory"]).is_dir())
                self.assertFalse(path.with_name("checkpoint_metadata").exists())

    def test_failed_training_is_accounted_and_cannot_be_reused(self):
        self.failure = "pretraining"
        config = self.config("Bad", "pretrain")
        with self.assertRaisesRegex(RuntimeError, "simulated failure"):
            self.execute(config)
        result = read_json(self.experiments / "joint/Bad/results.json")
        self.assertGreater(result["lineage_compute"]["additional_training_flops"], 0)
        step = result["stages"]["pretraining"]["last_accounted_checkpoint"]["step"]
        self.assertIn("Bad", read_json(self.workspace / "results/exploration_summary.json")
                      ["experiments_with_possibly_uncheckpointed_training"])
        evaluation = self.config("Eval", "eval", ("Bad", "base", step))
        with self.assertRaisesRegex(ValueError, "final training step"):
            runner.run_experiment(self.write_config(evaluation), self.base, dry_run=True)

    def test_actual_sft_budget_is_checked(self):
        parent = self.parent()
        self.sft_cost_override = 1e17
        with self.assertRaisesRegex(ValueError, "Actual checkpoint lineage exceeds"):
            self.execute(self.config("Over", "sft", parent))
        result = read_json(self.experiments / "joint/Over/results.json")
        self.assertFalse(result["lineage_compute"]["within_training_budget"])
        self.assertEqual(result["stages"]["official_evaluation"]["status"], "pending")

    def test_historical_configs_and_collection(self):
        paths = sorted((ROOT / "experiments").glob("*/*/config.json"))
        for path in paths:
            with self.subTest(path=path):
                planned = runner.run_experiment(path, self.base, dry_run=True)
                self.assertEqual(planned["mode"], "full")
                self.assertEqual(planned["pretraining"]["scheduling_mode"], "fetched")
                self.assertLessEqual(planned["planned_compute"]["total_flops"], 3e18)
        out = self.workspace / "historical"
        counts = collect(ROOT / "experiments", out)
        self.assertEqual(counts["baselines"], 15)
        self.assertEqual(counts["baseline_variance"], 5)
        self.assertEqual(counts["mixture_variance"], 15)
        self.assertEqual(read_json(out / "variance/mixture_variance_summary.json")["completed_runs"], 15)
        self.assertEqual(read_json(out / "variance/baseline_variance_summary.json")["completed_runs"], 5)


if __name__ == "__main__":
    unittest.main()
