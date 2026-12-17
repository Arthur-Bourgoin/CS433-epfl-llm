import json
import math
from collections import Counter
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runs import final_phase_slurm as slurm
from runs.final_phase_campaign import load_design, training_args
from runs.final_phase_expanded import DEFAULT, PREVIOUS, adaptive_review, make_expanded, regime
from runs.final_phase_plan import BUDGET, FLOPS_D12


class ExpandedCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = load_design(DEFAULT)

    def test_expanded_plan_is_reproducible_and_prior_is_preserved(self):
        self.assertEqual(self.design, json.loads(json.dumps(make_expanded())))
        self.assertEqual(self.design["supersedes"], load_design(PREVIOUS)["design_id"])
        self.assertEqual(Counter(t["arm"] for t in self.design["trials"]), {"A": 72, "B": 106, "C": 6, "D": 40})
        self.assertEqual(sum(self.design["reserved"].values()), 36)

    def test_coverage_and_real_budget_lanes(self):
        d = self.design
        diverse = [t for t in d["trials"] if t["arm"] == "D"]
        self.assertEqual(Counter(t["category"] for t in diverse), {"global": 22, "interaction": 18})
        global_points = {tuple(t["q"]) for t in diverse if t["category"] == "global"}
        self.assertEqual(len(global_points), 16)
        self.assertTrue(any(q[3] == 0 and q[2] >= .45 for q in global_points))
        self.assertTrue(any(q[2] > .4 and q[3] > .15 for q in global_points))
        self.assertTrue(any(q[0] >= .12 for q in global_points))
        self.assertTrue(any(q[5] >= .08 for q in global_points))
        self.assertTrue(all(max(q) < 1 for q in global_points))
        self.assertTrue(all(t["historical_nearest_l2"] > .10 for t in diverse if t["category"] == "global"))
        self.assertEqual(Counter(t["contrast"] for t in diverse if t["category"] == "interaction"),
                         {"mbpp-by-metamath": 4, "tinygsm-by-metamath": 4,
                          "mbpp-by-background": 6, "gsm8k-by-smoltalk": 4})
        for t in d["trials"]:
            if t["stage"] != "sft":
                continue
            with self.subTest(id=t["id"]):
                s = t["sft"]
                expected = round(d["references"][t["parent"]]["archived_flops"]) + (
                    s["batch_tokens"] * s["iterations"] * FLOPS_D12)
                self.assertEqual(t["planned_final_flops"], expected)
                self.assertEqual(t["lane"] == "strict", expected <= BUDGET)
                self.assertTrue(math.isclose(sum(t["q"]), 1.0, abs_tol=1e-8))
                self.assertEqual(s["batch_size"] % (s["device_batch_size"] * t["ranks"]), 0)
                self.assertTrue(all(0 < x < s["iterations"] for x in s["save_steps"]))

    def test_real_worker_accepts_original_long_sft_and_rl(self):
        for t in [next(t for t in self.design["trials"] if t["id"] == "fp-x-b-90-s14-lr40-b512-n1200"),
                  next(t for t in self.design["trials"] if t["stage"] == "rl" and t["lane"] == "strict")]:
            ref = self.design["references"][t["parent"]]
            parent = SimpleNamespace(ledger={"train_flops": ref["archived_flops"]}, tag=ref["tag"],
                                     step=ref["step"])
            argv = training_args(t, self.design, parent)
            self.assertIn(t["id"], argv)
            self.assertIn("scripts.chat_sft" if t["stage"] == "sft" else "scripts.chat_rl", argv)

    def test_dispatch_cycles_arms_and_matches_early_lr_runs(self):
        rows = slurm.select_training(self.design, Path("/nonexistent"), {}, 1, "CABD")
        self.assertEqual([t["arm"] for t, _, _ in rows[:4]], list("CABD"))
        selected = [t for t, _, _ in rows if t["arm"] == "A"]
        self.assertEqual([t["sft"]["optimization"]["init_lr_frac"] for t in selected[:2]], [.8, 1.2])
        self.assertEqual(selected[0]["q"], selected[1]["q"])
        self.assertEqual(selected[0]["parent"], selected[1]["parent"])

    def test_bounded_admission_saves_job_receipts_before_submitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(base=root, backup=root / "backup", executions=root / "execution",
                                   manifest=DEFAULT, limit=3, count=3, free_gib=.001, arms="A",
                                   wave=1, gpu_type="a100", partition="test", intermediate=False,
                                   account=None, qos=None)
            count = 0

            def run(argv):
                nonlocal count
                if argv[0] == "squeue":
                    return "123\n124"
                if argv[0] == "sinfo":
                    return "test|up|gpu:a100:8|64|512000"
                self.assertEqual(argv[0], "sbatch")
                receipt = json.loads((args.executions / "admission.json").read_text())
                self.assertIn("submission_pending", {r["status"] for r in receipt["jobs"].values()})
                count += 1
                return f"{100 + count};cluster"

            with patch.object(slurm.shutil, "which", return_value="/mock/slurm"), \
                 patch.object(slurm, "preflight", return_value={"selected_payloads_ready": True}), \
                 patch.object(slurm, "verify_rollback_receipt"):
                first = slurm.admit(args, self.design, run=run)
                second = slurm.admit(args, self.design, run=run)
            self.assertEqual(count, 2)
            self.assertEqual(len(first["submitted"]), 1)
            self.assertNotEqual(first["submitted"][0]["trial"], second["submitted"][0]["trial"])

    def test_adaptive_review_uses_only_validated_finals_in_the_same_regime(self):
        observations = []
        for t in self.design["trials"]:
            if t["arm"] != "D" or t["sft"]["batch_size"] != 128:
                continue
            row = {"trial": t["id"], "status": "completed", "step": t["sft"]["iterations"],
                   "score": {"final_score": .40 + .05 * t["q"][2]}}
            observations.extend([row, row, {**row, "step": 148}])
        review = adaptive_review(self.design, {"evaluations": observations})
        self.assertEqual(review["new_validated_finals"], len(observations) // 3)
        self.assertEqual(len(review["regimes"]), 1)
        group = review["regimes"][0]
        self.assertTrue(group["recommendations"])
        for row in group["recommendations"]:
            matches = [t for t in self.design["trials"] if t["stage"] == "sft"
                       and t["parent"] == row["parent"] and regime(t) == group["regime"]]
            self.assertTrue(all(t["q"] != row["q"] for t in matches))

    def test_cluster_absence_fails_before_creating_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(executions=Path(tmp) / "execution")
            with patch.object(slurm.shutil, "which", return_value=None):
                with self.assertRaisesRegex(ValueError, "sinfo unavailable"):
                    slurm.admit(args, self.design)
            self.assertFalse(args.executions.exists())


if __name__ == "__main__":
    unittest.main()
