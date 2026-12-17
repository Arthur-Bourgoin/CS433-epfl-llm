import json
import math
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runs import final_phase_campaign as campaign
from runs.final_phase_plan import BUDGET, FLOPS_D12, ROOT, make_plan, sha
from scripts.evaluate import OFFICIAL_CONFIG
from tasks.eval_suite import aggregate_scores, load_suite


class FinalPhaseCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = campaign.load_design(ROOT / "configs/experiments/final_phase.json")
        cls.trials = cls.design["trials"]

    def test_frozen_plan_reproduces_archive_and_balanced_design(self):
        self.assertEqual(self.design, json.loads(json.dumps(make_plan())))
        self.assertEqual([sum(t["arm"] == a for t in self.trials) for a in "ABC"], [60, 76, 8])
        self.assertEqual(sum(t["wave"] == 1 for t in self.trials), 55)
        self.assertEqual(len({t["id"] for t in self.trials}), len(self.trials))
        self.assertEqual(len({t["recipe_id"] for t in self.trials}), len(self.trials))
        for t in self.trials:
            if t["stage"] != "sft":
                continue
            with self.subTest(id=t["id"]):
                stage = t["sft"]
                self.assertAlmostEqual(math.fsum(t["q"]), 1.0)
                self.assertEqual(stage["batch_size"] % (stage["device_batch_size"] * 8), 0)
                config = campaign.sft_config(t, self.design)
                self.assertEqual(list(config["sft"]["mixture_proportions"]), self.design["sources"])
                if t["arm"] == "A":
                    sequences = stage["iterations"] * stage["batch_size"]
                    self.assertEqual(sequences, 75776)
                    if stage["device_batch_size"] == 8:
                        self.assertEqual(sequences // (8 * 8), 1184)
                self.assertEqual(t["planned_final_flops"] <= BUDGET, t["lane"] == "strict")

    def test_build_real_trainer_commands_and_budget_guard(self):
        from scripts.plan_budget import build_model

        arch = self.design["references"]["90"]["architecture"]
        from dataclasses import asdict
        model_config = asdict(build_model({"max_seq_len": arch["context_length"]}).config)
        for t in [next(t for t in self.trials if t["arm"] == "A"),
                  next(t for t in self.trials if t["arm"] == "B" and t["lane"] == "exploratory"),
                  next(t for t in self.trials if t["stage"] == "rl")]:
            ref = self.design["references"][t["parent"]]
            parent = SimpleNamespace(ledger={"train_flops": ref["archived_flops"]}, tag=ref["tag"],
                                     step=ref["step"], meta={"model_config": model_config}, source=ref["source"])
            cmd = campaign.training_args(t, self.design, parent)
            self.assertIn("scripts.chat_sft" if t["stage"] == "sft" else "scripts.chat_rl", cmd)
            self.assertIn(t["id"], cmd)
            if t["stage"] == "sft":
                self.assertIn("--repeat-to-iterations", cmd)
                self.assertNotIn("--mixture", cmd)
            if t["lane"] == "exploratory":
                with self.assertRaisesRegex(ValueError, "exceeds B"):
                    campaign.training_args({**t, "lane": "strict"}, self.design, parent)
            if t["stage"] == "rl":
                parent.ledger["train_flops"] = BUDGET - 10**14
                with self.assertRaisesRegex(ValueError, "headroom"):
                    campaign.training_args(t, self.design, parent)

    def test_cutoff_accepts_exact_cap_and_labels_exploratory_snapshots(self):
        self.assertEqual(campaign.scoring_status({"lane": "strict"}, {"train_flops": BUDGET}),
                         "strict_budget_candidate")
        self.assertEqual(campaign.scoring_status({"lane": "exploratory"}, {"train_flops": BUDGET}),
                         "exploratory_within_budget")
        self.assertEqual(campaign.scoring_status({"lane": "strict"}, {"train_flops": BUDGET + 1}),
                         "over_budget")

    def test_rollback_copies_both_and_detects_corruption_without_replacement(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            base, backup = root / "data", root / "backup"
            tokenizer = base / "tokenizer"
            tokenizer.mkdir(parents=True)
            (tokenizer / "a").write_text("tokenizer sample")
            design = {"tokenizer": {"a": sha(tokenizer / "a")}, "references": {}}
            for key, tag in (("90-sft-148", "one"), ("60-sft-148", "two")):
                directory = base / "chatsft_checkpoints" / tag
                directory.mkdir(parents=True)
                payload = directory / "model_000148.pt"
                payload.write_text(tag)
                design["references"][key] = {
                    "source": "sft", "tag": tag, "step": 148,
                    "protected_hashes": {payload.name: sha(payload)},
                    "checkpoint": SimpleNamespace(directory=directory, ledger={"train_flops": BUDGET}, spec=tag),
                }
            with patch.object(campaign, "verify_reference", side_effect=lambda _, ref, __: ref["checkpoint"]):
                campaign.rollback(design, base, backup, copy_files=True)
                campaign.verify_rollback_receipt(design, base, backup)
                campaign.rollback(design, base, backup, copy_files=True)
                bad = backup / "chatsft_checkpoints/one/model_000148.pt"
                bad.write_text("bad")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    campaign.rollback(design, base, backup, copy_files=True)
                self.assertEqual(bad.read_text(), "bad")

    def test_official_evaluation_requires_all_unique_prediction_keys(self):
        records = [{**x, "correct": False} for x in load_suite(ROOT / "data/val")]
        checkpoint = {"spec": "sft:example:148", "train_flops": 1.0}
        report = {"model": checkpoint["spec"], "config": OFFICIAL_CONFIG, "suite": "data/val",
                  "budget": {"total_flops": 1.0}, "summary": {
                      **aggregate_scores(records), "num_problems": len(records)}}
        campaign.validate_evaluation(report, records, checkpoint)
        with self.assertRaisesRegex(ValueError, "Prediction IDs"):
            campaign.validate_evaluation(report, [*records[:-1], records[0]], checkpoint)

    def test_collection_does_not_depend_on_retained_model_files(self):
        trial = self.trials[0]
        d = self.design["design_id"]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / trial["id"] / "eval-000148"
            output.mkdir(parents=True)
            ckpt = {"step": 148, "train_flops": BUDGET, "meta": {"compute_ledger": {
                    "stages": [{"uid": "new-uid", "flops": 2.0}]}}}
            campaign.write_json(output.parent / "training.json", {"trial": trial, "design_id": d,
                                "status": "completed", "checkpoints": [ckpt]})
            (output / "evaluation.json").write_text("archived")
            campaign.write_json(output / "result.json", {"design_id": d, "recipe_id": trial["recipe_id"],
                                "status": "completed", "checkpoint": ckpt, "lane": trial["lane"],
                                "summary": {"final_score": 0.5},
                                "artifacts": {"evaluation.json": sha(output / "evaluation.json")}})
            records = campaign.collect(self.design, root)
            self.assertEqual(records["completed_new_training_flops"], 2.0)
            self.assertEqual(records["training_progress"]["completed"], 1)
            self.assertEqual(records["evaluations"][0]["score"]["final_score"], 0.5)
            (output / "evaluation.json").write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                campaign.collect(self.design, root)

    def test_no_training_without_approval(self):
        with self.assertRaisesRegex(ValueError, "approved"):
            campaign.train(None, None, None, None, None, approved=False)
        with self.assertRaisesRegex(ValueError, "approved"):
            campaign.evaluate(None, None, None, None, None, approved=False)


if __name__ == "__main__":
    unittest.main()
