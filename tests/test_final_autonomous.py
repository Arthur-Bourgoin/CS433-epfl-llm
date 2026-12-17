"""CPU checks for design, recovery, deadlines, evaluation handoff and cleanup."""
from collections import Counter
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runs import final_autonomous as controller
from runs import final_autonomous_results as results
from runs.final_autonomous_design import INITIAL, make_initial, normalize
from runs.final_phase_campaign import load_design
from runs.final_phase_plan import BUDGET
from scripts.run_experiment import write_json


class AutonomousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = load_design(INITIAL)

    def state(self, tmp):
        root = Path(tmp) / "campaign"
        args = SimpleNamespace(
            deadline=(controller.now() + timedelta(hours=10)).isoformat(), base=Path(tmp) / "base",
            backup=Path(tmp) / "backup", limit=3, reserve_minutes=75, queue_minutes=5,
            eval_slots=1, rl_slots=1, min_free_gib=.001, partition="fake", gpu_type="a100",
            account=None, qos=None, cleanup=True, keep_eligible=1, keep_exploratory=1,
        )
        args.base.mkdir()
        controller.initialize(root, self.design, args)
        state = json.loads((root / "state.json").read_text())
        state["preflight"] = {"references": dict.fromkeys(state["references"], True), "sft": True,
                              "rl": dict.fromkeys(("math", "code", "balanced"), True)}
        return root, state

    def test_exact_frozen_initial_counts_and_budgets(self):
        self.assertEqual(self.design, json.loads(json.dumps(make_initial())))
        self.assertEqual(Counter(t["arm"] for t in self.design["trials"]),
                         {"A": 84, "B": 130, "C": 14, "D": 66, "F": 6})
        ids = [t["id"] for t in self.design["trials"]]
        self.assertEqual(len(set(ids)), 300)
        self.assertTrue(all(t["planned_final_flops"] <= BUDGET for t in self.design["trials"]
                            if t["stage"] != "rl" and t["lane"] == "strict"))
        self.assertTrue(all(t["flops_per_token"] == 1139543640 for t in self.design["trials"] if t["arm"] == "F"))

    def test_dry_run_and_deadline_stop(self):
        with TemporaryDirectory() as tmp:
            root, state = self.state(tmp)
            state["preflight"] = {}
            with patch.object(controller, "command", side_effect=AssertionError("dry run queried Slurm")):
                payload = controller.cycle(root, self.design, state, dry_run=True)
            self.assertTrue(payload["dry_run"])
            self.assertIsNotNone(payload["selection"])
            state["settings"]["deadline"] = controller.now().isoformat()
            self.assertIsNone(controller.choose(state, {"trained": {}, "evaluations": [], "errors": {}}))

    def test_interrupted_submission_is_reconciled_without_resubmitting(self):
        with TemporaryDirectory() as tmp:
            root, state = self.state(tmp)
            result = {"trained": {}, "evaluations": [], "errors": {}}
            first = controller.choose(state, result)
            raised = lambda argv: (_ for _ in ()).throw(subprocess.TimeoutExpired(argv, 1))
            intent = controller.submit(root, self.design, state, first, run=raised)
            self.assertEqual(intent["state"], "SUBMISSION_UNKNOWN")
            disk = json.loads((root / "state.json").read_text())
            self.assertNotEqual(controller.choose(disk, result), first)

            class FakeSlurm:
                def query(self, keys=(), *, name=None, since=None):
                    self.name = name
                    return {"731": {"state": "RUNNING", "exit_code": "0:0"}}

            slurm = FakeSlurm()
            controller.reconcile(root, disk, slurm)
            self.assertEqual(slurm.name, intent["job_name"])
            self.assertEqual(disk["attempts"][intent["key"]]["job"], "731")
            self.assertEqual(disk["attempts"][intent["key"]]["state"], "RUNNING")

    def test_integrated_cycle_honors_cap_and_persists_results_for_restart(self):
        with TemporaryDirectory() as tmp:
            root, state = self.state(tmp)
            self.assertEqual(state["settings"]["limit"], 3)
            submitted = []

            def run(argv):
                if argv[0] == "squeue" and "--format" not in argv:
                    return "\n".join(["900", "901", *submitted])
                if argv[0] == "squeue":
                    return "\n".join(f"{jid}|PENDING" for jid in submitted)
                self.assertEqual(argv[0], "sbatch")
                submitted.append(str(111 + len(submitted)))
                return submitted[-1]

            with patch.object(controller.phase, "verify_hashes"), patch.object(controller.phase, "verify_rollback_receipt"):
                first = controller.cycle(root, self.design, state, run=run)
                disk = json.loads((root / "state.json").read_text())
                second = controller.cycle(root, self.design, disk, run=run)
            self.assertEqual(len(first["submitted"]), 1)
            self.assertEqual(second["submitted"], [])
            self.assertEqual(len(submitted), 1)
            self.assertTrue((root / "report.md").is_file())
            self.assertTrue((root / "leaderboards.json").is_file())

    def test_retry_uses_fresh_payload_tag_and_identical_recipe(self):
        with TemporaryDirectory() as tmp:
            root, state = self.state(tmp)
            trial = next(t for t in self.design["trials"] if t["arm"] == "A")
            original = controller.submit(root, self.design, state,
                                         (trial["id"], "train", None, 1, None), run=lambda _: "101")
            original["state"] = "NODE_FAIL"
            state["trials"] = {trial["id"]: trial}
            result = {"trained": {}, "evaluations": [], "errors": {}}
            selection = controller.choose(state, result)
            self.assertEqual(selection[3], 2)
            again = controller.submit(root, self.design, state, selection, run=lambda _: "102")
            first = load_design(root / original["manifest"])["trials"][0]
            second = load_design(root / again["manifest"])["trials"][0]
            self.assertNotEqual(first["id"], second["id"])
            self.assertEqual(first["recipe_id"], second["recipe_id"])
            again["state"] = "PREEMPTED"
            self.assertIsNone(controller.choose(state, result))

    def test_registration_rejects_duplicate_and_accepts_explicit_repeat(self):
        with TemporaryDirectory() as tmp:
            root, state = self.state(tmp)
            old = next(t for t in self.design["trials"] if t["arm"] == "A")
            repeat = {**old, "id": "fp-o-test-repeat"}
            with self.assertRaisesRegex(ValueError, "duplicates"):
                controller.register(root, self.design, state, {"trial": repeat, "reason": "repeat"})
            registered = controller.register(root, self.design, state,
                                             {"trial": repeat, "reason": "estimate repeat noise", "repeat_of": old["id"]})
            self.assertEqual(registered["recipe_id"], old["recipe_id"])
            bad = deepcopy(old)
            bad["id"] = "fp-o-test-over"
            bad["sft"]["iterations"] *= 8
            with self.assertRaisesRegex(ValueError, "exceeds the cap"):
                normalize(bad, self.design)

    def test_completed_training_releases_verified_evaluation(self):
        with TemporaryDirectory() as tmp:
            root, state = self.state(tmp)
            trial = next(t for t in self.design["trials"] if t["arm"] == "A")
            train = controller.submit(root, self.design, state, (trial["id"], "train", None, 1, None),
                                      run=lambda _: "91")
            train.update(state="COMPLETED", slurm={"exit_code": "0:0", "elapsed_seconds": "120"})
            manifest = load_design(root / train["manifest"])
            d = root / "runs" / train["output"]
            d.mkdir()
            step = trial["sft"]["iterations"]
            ckpt = {"step": step, "meta": {"compute_ledger": {"stages": [{"uid": "own", "flops": 1.0}]}},
                    "train_flops": BUDGET, "spec": f"sft:{trial['id']}:{step}"}
            write_json(d / "training.json", {"trial": manifest["trials"][0], "design_id": manifest["design_id"],
                                            "status": "incomplete", "checkpoints": [ckpt]})
            snap = results.snapshot(root, state, Path(state["settings"]["base"]))
            self.assertIn(train["key"], snap["errors"])
            write_json(d / "training.json", {"trial": manifest["trials"][0], "design_id": manifest["design_id"],
                                            "status": "completed", "checkpoints": [ckpt]})
            weights = Path(state["settings"]["base"]) / "chatsft_checkpoints" / trial["id"] / f"model_{step:06}.pt"
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"fixture")
            snap = results.snapshot(root, state, Path(state["settings"]["base"]))
            selection = controller.choose(state, snap)
            self.assertEqual(selection[:3], (trial["id"], "evaluate", step))
            self.assertEqual(snap["completed_training_flops"], 1.0)

    def test_pruning_requires_successful_scoring_and_archives_metadata(self):
        with TemporaryDirectory() as tmp:
            root, state = self.state(tmp)
            base = Path(state["settings"]["base"])
            tag, step = "fp-o-old", 148
            target = base / "chatsft_checkpoints" / tag
            target.mkdir(parents=True)
            tag_root = root / "runs" / tag
            tag_root.mkdir()
            meta = target / f"meta_{step:06}.json"
            tensor = target / f"model_{step:06}.pt"
            tensor.write_bytes(b"candidate")
            meta.write_text("{}")
            write_json(target / "final_phase_owner.json", {"recipe_id": "test", "design_id": "batch",
                                                           "execution": str(tag_root)})
            rec = {"trial": {"id": tag, "stage": "sft", "ranks": 8, "recipe_id": "test"},
                   "design_id": "batch", "checkpoints": [{"step": step}], "wall_seconds": 30,
                   "runtime": {"started_at": (controller.now() - timedelta(hours=1)).isoformat()}}
            high = {"output": "better", "budget_eligible": True, "payload_present": True, "train_key": "b", "step": step}
            low = {"output": tag, "budget_eligible": True, "payload_present": True, "train_key": "old", "step": step}
            snapshot = {"trained": {"old": rec}, "evaluations": [high], "errors": {}}
            self.assertEqual(results.prune(root, state, snapshot, base, lambda: None), [])
            self.assertTrue(tensor.exists())
            snapshot["evaluations"].append(low)
            state["pins"].append(tag)
            self.assertEqual(results.prune(root, state, snapshot, base, lambda: None), [])
            state["pins"].clear()
            self.assertEqual(results.prune(root, state, snapshot, base, lambda: None), [tag])
            self.assertFalse(tensor.exists())
            self.assertTrue(meta.exists())
            self.assertEqual(state["pruned"][tag]["status"], "deleted")

    def test_optional_new_pretraining_uses_frozen_catalog_and_official_budget(self):
        from runs.final_autonomous_design import base_config
        from scripts.run_experiment import plan

        design = self.design
        name = "fp-o-test-base"
        t = {"id": name, "arm": "B", "stage": "base", "lane": "strict", "ranks": 8,
             "architecture": design["references"]["90"]["architecture"], "pretraining": {
                 "iterations": 6000, "batch_tokens": 524288, "device_batch_size": 16,
                 "mixture": {"overnight_finemath_25": .9, "codeparrot_joint10": .1}, "optimization": {},
                 "eval_every": -1, "eval_tokens": 524288, "save_every": -1,
                 "scheduling_mode": "capped_crop_compensated"}}
        self.assertEqual(normalize(t, design)["planned_final_flops"],
                         plan(base_config(t, design))["planned_compute"]["total_flops"])
        t["pretraining"]["mixture"] = {"unapproved": 1}
        with self.assertRaisesRegex(ValueError, "frozen"):
            normalize(t, design)


if __name__ == "__main__":
    unittest.main()
