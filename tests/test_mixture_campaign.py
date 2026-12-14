"""CPU checks for the Stage 1 campaign and its Slurm admission boundary."""
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from nanochat.compute import ledger_add_stage, new_ledger
from scripts.experiment_checkpoints import read_json, sha256, tokenizer_fingerprints
from scripts.run_experiment import checkpoint_tag_lock, run_experiment, training_command, write_json
from scripts.prepare_filtered_pretraining import load_decisions
from scripts.mixture_campaign import approve, authorize, execute, parser_for_cli, preflight
from mixture_optimization.campaign import (Campaign, DEFAULT_MANIFEST, DEFAULT_SETTINGS, append_batch,
                                           attempt_id, checkpoint_ref, initialize, validate_manifest)
from mixture_optimization.campaign_inputs import (SUBSETS, build_freeze, measure_capacity, require_checkpoint_space,
                                                  storage_plan, verify_pretraining_spec, verify_sft_build)
from mixture_optimization.design import ROOT, digest
from mixture_optimization.pretraining_filters import fineweb_edu, set_fineweb_decisions
from mixture_optimization.campaign_retention import maintain_retention
from mixture_optimization.campaign_results import observations
from mixture_optimization.campaign_slurm import (Slurm, admit, claim_shared, outstanding, reconcile, refresh, retry,
                                                 watch)


MANIFEST = read_json(DEFAULT_MANIFEST)
SETTINGS = read_json(DEFAULT_SETTINGS)
FILTERED = ROOT / "results/mixture_optimization/stage1_filtered/manifest.json"
FILTERED_SETTINGS = read_json(ROOT / "configs/mixtures/stage1_filtered_campaign.json")
ARCH = {"n_layer": 12, "n_embd": 768, "sequence_len": 1024, "window_pattern": "L",
        "n_head": 6, "n_kv_head": 6, "vocab_size": 32768}


class FakeSlurm:
    def __init__(self):
        self.jobs = {}
        self.submissions = []
        self.dependencies = []
        self.lose_reply = False

    def query(self, job_ids=(), *, name=None, since=None):
        return {key: {"state": rec["state"]} for key, rec in self.jobs.items()
                if key in job_ids or (name and rec["name"] == name)}

    def submit(self, campaign, attempt, dependency=None):
        job = str(100 + len(self.jobs))
        self.jobs[job] = {"state": "PENDING", "name": attempt["job_name"]}
        self.submissions.append(attempt["attempt_id"])
        self.dependencies.append(dependency)
        if self.lose_reply:
            raise subprocess.TimeoutExpired("sbatch", 60)
        return job


class CampaignTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.base = self.root / "shared"
        (self.base / "tokenizer").mkdir(parents=True)
        for file in ("tokenizer.pkl", "token_bytes.pt"):
            (self.base / "tokenizer" / file).write_text(file)
        self.path = self.root / "campaign_unit"
        self.path.mkdir()
        (self.path / "manifest.json").write_bytes(DEFAULT_MANIFEST.read_bytes())
        settings = copy.deepcopy(SETTINGS)
        settings["slurm"]["concurrency"] = 2
        frozen = {"tokenizer": tokenizer_fingerprints(self.base), "data_id": "freeze-abc",
                  "source": {"revision": "cpu"}, "pretrain": {a: a for a in settings["pretraining_aliases"].values()},
                  "sft": {s: {"fingerprint": s} for s in MANIFEST["source_order"]["sft"]},
                  "benchmark_fingerprints": {"math_val.jsonl": "math", "code_val.jsonl": "code"}}
        write_json(self.path / "campaign.json", {"schema_version": 1, "campaign_id": MANIFEST["campaign_id"],
                   "base_design_id": MANIFEST["design_id"], "manifest": {"path": "manifest.json",
                   "sha256": sha256(self.path / "manifest.json")}, "settings": settings, "attempts": [],
                   "requests": {}, "extensions": [], "freeze": frozen, "recipe_id": "recipe-abc",
                   "reduced": False, "pilot_approved_at": None})
        self.campaign = Campaign(self.path)
        self.parent, *self.children = self.campaign.selection("production-pilot")
        self.slurm = FakeSlurm()

    def start(self, ids):
        self.campaign.add_request(ids)
        return admit(self.campaign, self.base, self.slurm)

    def complete(self, attempt, *, fail_evaluation=False, active=False, score=.25):
        phase = attempt["phase"]
        aid = attempt["attempt_id"]
        frozen = self.campaign.state["freeze"]
        config = self.campaign.attempt_config(attempt)
        directory = self.path / aid
        write_json(directory / "campaign_worker.json", {"attempt_id": aid, "source": frozen["source"],
                   "data_id": frozen["data_id"], "job_id": attempt["job_id"]})
        if phase != "eval":
            stage = "pretraining" if phase == "pretrain" else "sft"
            stage_plan = self.campaign.manifest["recipe"][stage]
            step = stage_plan["iterations"]
            field = "mixture" if phase == "pretrain" else "mixture_proportions"
            if phase == "pretrain":
                ledger = new_ledger()
                data = {"pretrain": {s: frozen["pretrain"][s] for s, w in config[stage][field].items() if w}}
                ref = None
                info = {}
            else:
                ref = config["checkpoint"]
                ledger = self.campaign.result(next(a for a in self.campaign.state["attempts"]
                                              if a["attempt_id"] == ref["experiment_id"]))["compute_ledger"]
                data = {"sft": {s: frozen["sft"][s]["fingerprint"] for s, w in config[stage][field].items() if w}}
                info = {"parent": f"base:{ref['experiment_id']}:{ref['step']}"}
            ledger = ledger_add_stage(ledger, "base_train" if phase == "pretrain" else "sft",
                                      stage_plan["planned_flops"], model_tag=aid, step=step,
                                      tokens=stage_plan["planned_tokens"], data=data, **info)
            kind = "base" if phase == "pretrain" else "sft"
            path = self.base / ("base_checkpoints" if kind == "base" else "chatsft_checkpoints") / aid
            path.mkdir(parents=True)
            meta = path / f"meta_{step:06}.json"
            write_json(meta, {"step": step, "model_config": ARCH, "compute_ledger": ledger})
            (path / f"model_{step:06}.pt").write_text("cpu")
            for rank in range(8):
                (path / f"optim_{step:06}_rank{rank}.pt").write_text("cpu")
            files = {f.name: {"size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns} for f in path.iterdir()}
            write_json(path / f"runner_{step:06}.json", {"experiment_id": aid, "spec": f"{kind}:{aid}:{step}",
                       "files": files, "metadata_sha256": sha256(meta), "tokenizer_fingerprints": frozen["tokenizer"],
                       "num_gpus": 8})
            stages = {stage: {"status": "completed", "wall_seconds": 10}}
            training_id = aid
            if phase == "sft":
                (directory / "checkpoint_meta.json").write_bytes(meta.read_bytes())
        else:
            ref = config["checkpoint"]
            training_id = ref["experiment_id"]
            ledger = read_json(self.path / training_id / "results.json")["compute_ledger"]
            stages = {}
        record = {"experiment_id": aid, "mode": phase, "status": "failed" if fail_evaluation else "completed",
                  "tokenizer_fingerprints": frozen["tokenizer"], "provenance": {"config": config},
                  "model_config": ARCH, "compute_ledger": ledger, "stages": stages, "parent": ref,
                  "source_checkpoint": ref, "runtime": {"wall_seconds": 12},
                  "lineage_compute": {"additional_training_flops": 0 if phase == "eval" else ledger["stages"][-1]["flops"]}}
        for artifact in ("train.log", "commands.json", "provenance.json"):
            (directory / artifact).write_text("cpu")
        if phase == "sft":
            record.update(checkpoint=str(path / f"model_{step:06}.pt"),
                          checkpoint_retention={"sft": {"directory": str(path), "status": "retained",
                                                        "created_by_experiment": True}},
                          pretrain_exposure={"sources": {}}, sft_exposure={"sources": {}}, sft_calibration={"sources": {}})
        if phase != "pretrain" and not fail_evaluation:
            recipe = self.campaign.manifest["recipe"]
            subset = {k: {"n": n, "accuracy": score} for k, n in SUBSETS.items()}
            evaluation = {"config": recipe["official_benchmark"]["solver_config"], "suite": "data/val",
                          "model": f"sft:{training_id}:{recipe['sft']['iterations']}",
                          "summary": {"subsets": subset, "final_score": score, "num_problems": 638},
                          "budget": {"within_budget": True}}
            write_json(directory / "evaluation.json", evaluation)
            (directory / "outputs.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in range(638)))
            record["benchmarks"] = {m: score for m in ("overall", *SUBSETS)}
            record["benchmark_settings"] = {"suite": "data/val", "batch_size": 256,
                                            "suite_fingerprints": frozen["benchmark_fingerprints"]}
            stages.update(official_evaluation={"status": "completed"},
                          pretraining_domain_loss={"status": "reused"}, sft_domain_loss={"status": "completed"})
            losses = {phase: {source: {"cross_entropy": 1} for source in recipe["evaluation"]["loss_sources"]}
                      for phase in ("pretraining", "sft")}
            record["validation_loss_by_stage"] = losses
            write_json(directory / "domain_losses.json", {"stages": losses})
            for phase, values in losses.items():
                write_json(directory / f"{phase}_domain_losses.json", {"stages": {phase: values}})
        write_json(directory / "results.json", record)
        self.slurm.jobs[attempt["job_id"]]["state"] = "FAILED" if fail_evaluation else "RUNNING" if active else "COMPLETED"
        refresh(self.campaign, self.slurm)
        return directory

    def test_validate_accepted_design_counts_and_mutations(self):
        parents, children, qs = validate_manifest(MANIFEST, strict=True)
        self.assertEqual((len(parents), len(children), len(qs)), (24, 768, 260))
        self.assertEqual(len(self.campaign.selection("mandatory")), 672)
        self.assertEqual(len(self.campaign.selection("optional")), 120)
        for field in ("source_order", "q", "repeat_of", "parent_id", "tranche"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                mutated = copy.deepcopy(MANIFEST)
                if field == "source_order":
                    mutated[field]["sft"].reverse()
                else:
                    mutated["children"][0][field] = "malformed"
                validate_manifest(mutated, strict=True)

    def test_synthetic_runner_dry_runs_and_independence(self):
        parent = self.start([self.parent])[0]
        self.complete(parent)
        config = self.path / parent["attempt_id"] / "config.json"
        planned = run_experiment(config, self.base, dry_run=True)
        self.assertEqual(planned["pretraining"]["iterations"], 7246)
        self.assertEqual(planned["pretraining"]["gradient_accumulation_steps"], 4)
        one, two = self.start(self.children[:2])
        for child in (one, two):
            path = self.path / child["attempt_id"] / "config.json"
            out = run_experiment(path, self.base, dry_run=True)
            self.assertEqual(list(out["sft"]["mixture_proportions"]), MANIFEST["source_order"]["sft"])
            self.assertNotIn("mixture", out["sft"])
            self.assertEqual(out["checkpoint"], checkpoint_ref(parent["attempt_id"], "base", 7246))
            self.assertEqual(out["sft"]["iterations"], 148)
            self.assertEqual(out["sft"]["load_optimizer"], 1)
            self.assertLess(out["planned_compute"]["total_flops"], 3e18)
            self.assertTrue(out["keep_sft_checkpoint"] and out["keep_pretraining_checkpoint"])
        self.assertNotEqual(one["attempt_id"], two["attempt_id"])
        original, repeated = [r for r in self.campaign.parents.values() if r["p_id"] == "p-1-3-1"]
        self.assertEqual(original["p"], repeated["p"])
        self.assertNotEqual(self.campaign.template(original["parent_id"])["output_tag"],
                            self.campaign.template(repeated["parent_id"])["output_tag"])
        repeat = next(c for c in self.campaign.children.values()
                      if c["parent_id"] == self.parent and c["kind"] == "repeat")
        original_config = self.campaign.template(repeat["repeat_of"])
        repeated_config = self.campaign.template(repeat["experiment_id"])
        self.assertEqual(original_config["sft"]["mixture_proportions"], repeated_config["sft"]["mixture_proportions"])
        self.assertEqual(original_config["checkpoint"], repeated_config["checkpoint"])
        self.assertNotEqual(original_config["output_tag"], repeated_config["output_tag"])

    def test_global_limit_dependencies_and_failed_parent(self):
        other = next(k for k in self.campaign.parents if k != self.parent)
        jobs = self.start([self.parent, other, *self.children])
        self.assertEqual(len(jobs), 2)
        self.assertEqual(admit(self.campaign, self.base, self.slurm), [])
        parent = next(a for a in jobs if a["logical_id"] == self.parent)
        second = next(a for a in jobs if a is not parent)
        self.complete(parent, active=True)
        self.slurm.jobs[second["job_id"]]["state"] = "FAILED"
        submitted, = admit(self.campaign, self.base, self.slurm)
        self.assertEqual(self.slurm.dependencies[-1], parent["job_id"])
        self.assertEqual(len(outstanding(self.campaign)), 2)
        self.slurm.jobs[parent["job_id"]]["state"] = "FAILED"
        self.slurm.jobs[submitted["job_id"]]["state"] = "CANCELLED"
        self.assertEqual(admit(self.campaign, self.base, self.slurm), [])
        retry(self.campaign, self.parent, self.base)
        replacement, = admit(self.campaign, self.base, self.slurm)
        self.assertNotEqual(replacement["attempt_id"], parent["attempt_id"])
        self.assertTrue((self.path / parent["attempt_id"] / "results.json").is_file())
        self.complete(replacement)
        next_runs = admit(self.campaign, self.base, self.slurm)
        self.assertTrue(next_runs)
        self.assertTrue(all(a["parent_attempt_id"] == replacement["attempt_id"] for a in next_runs))
        self.assertTrue(all(d is None for d in self.slurm.dependencies[-len(next_runs):]))

    def test_interrupted_submission_reconciled_without_duplicate(self):
        self.slurm.lose_reply = True
        with self.assertRaisesRegex(RuntimeError, "Unconfirmed submission"):
            self.start([self.parent])
        saved = self.campaign.state["attempts"][0]
        self.assertIsNone(saved["job_id"])
        self.campaign = Campaign(self.path)
        reconcile(self.campaign, self.slurm, saved["attempt_id"])
        self.assertEqual(self.campaign.state["attempts"][0]["job_id"], "100")
        self.assertEqual(admit(self.campaign, self.base, self.slurm), [])
        self.assertEqual(len(self.slurm.submissions), 1)

    def test_retry_eval_recovers_one_observation_and_protects_siblings(self):
        parent = self.start([self.parent])[0]
        self.complete(parent)
        child, sibling = self.start(self.children[:2])
        failed_path = self.complete(child, fail_evaluation=True)
        self.complete(sibling)
        retry(self.campaign, child["logical_id"], self.base)
        recovered, = admit(self.campaign, self.base, self.slurm)
        self.assertEqual(recovered["phase"], "eval")
        self.complete(recovered)
        collected = observations(self.campaign)
        self.assertEqual(len(collected["observations"]), 2)
        row = next(r for r in collected["observations"] if r["logical_experiment_id"] == child["logical_id"])
        self.assertEqual((row["attempt_id"], row["scoring_attempt_id"]), (child["attempt_id"], recovered["attempt_id"]))
        self.assertEqual(row["scores_pp"]["overall"], 25)
        self.assertEqual(collected["exploration_compute"]["unique_stage_count"], 3)
        self.assertTrue(failed_path.is_dir())
        with self.assertRaisesRegex(ValueError, "Successful parent"):
            retry(self.campaign, self.parent, self.base)
        with self.assertRaisesRegex(ValueError, "Completed child"):
            retry(self.campaign, sibling["logical_id"], self.base)
        # A reduced-horizon result goes to a separate dataset even when internally valid.
        self.campaign.state["reduced"] = True
        collected = observations(self.campaign)
        self.assertEqual(len(collected["observations"]), 0)
        self.assertEqual(len(collected["reduced_pilot_observations"]), 2)

    def test_incompatible_result_is_excluded_and_pilot_gates_admission(self):
        optional = self.campaign.selection("optional")[0]
        authorize(self.campaign, [self.parent, *self.children])
        with self.assertRaisesRegex(ValueError, "approve"):
            authorize(self.campaign, [optional])
        parent = self.start([self.parent])[0]
        self.complete(parent)
        pending = self.start(self.children)
        bad = self.complete(pending[0])
        self.complete(pending[1])
        write_json(bad / "evaluation.json", dict(read_json(bad / "evaluation.json"), suite="wrong"))
        self.complete(admit(self.campaign, self.base, self.slurm)[0])
        collected = observations(self.campaign)
        self.assertEqual(len(collected["observations"]), 2)
        self.assertIn("official_solver_or_model_mismatch", collected["exclusions"][0]["reasons"])
        with self.assertRaisesRegex(ValueError, "compatible"):
            approve(self.campaign)
        write_json(bad / "evaluation.json", dict(read_json(bad / "evaluation.json"), suite="data/val"))
        approve(self.campaign)
        authorize(self.campaign, [optional])

    def test_no_overwrites_and_shared_registration(self):
        aid = attempt_id(self.campaign.state["campaign_id"], self.parent, 1)
        directory = self.base / "base_checkpoints" / aid
        directory.mkdir(parents=True)
        (directory / "keep").touch()
        with self.assertRaisesRegex(ValueError, "Checkpoint tag already exists"):
            self.start([self.parent])
        self.assertTrue((directory / "keep").is_file())
        claim_shared(self.campaign, self.base)
        other = self.root / "copied_campaign"
        other.mkdir()
        for name in ("campaign.json", "manifest.json"):
            (other / name).write_bytes((self.path / name).read_bytes())
        with self.assertRaisesRegex(ValueError, "registered elsewhere"):
            claim_shared(Campaign(other), self.base)

    def test_append_preserves_pending_and_frozen_assignments(self):
        parent = self.start([self.parent])[0]
        original = self.campaign.children[self.children[0]]
        extension = copy.deepcopy(original)
        extension.update(experiment_id="new-child-repeat", repeat_of=original["experiment_id"],
                         repetition_index=2, kind="repeat", tranche="optional")
        # A pure MBPP extra has no Stage 1 repetition on its own parent.
        self.assertIsNone(original["repeat_of"])
        batch = {"schema_version": 1, "campaign_id": self.campaign.state["campaign_id"],
                 "base_design_id": self.campaign.state["base_design_id"], "recipe_id": "recipe-abc",
                 "data_id": "freeze-abc", "batch_id": "next-round", "round": 1,
                 "parents": [], "sft_mixtures": [], "children": [extension]}
        path = self.root / "extension.json"
        write_json(path, batch)
        with patch.object(Campaign, "write_templates"):
            changed = append_batch(self.campaign, path)
            reloaded = append_batch(changed, path)
        self.assertEqual(reloaded.children[original["experiment_id"]], original)
        self.assertEqual(reloaded.state["attempts"][0]["job_id"], parent["job_id"])
        self.assertEqual(reloaded.origins["new-child-repeat"], ("next-round", 1))
        batch["batch_id"] = "collision"
        batch["children"][0]["q"] = [1., 0, 0, 0, 0, 0]
        write_json(path, batch)
        with self.assertRaisesRegex(ValueError, "new logical IDs"):
            append_batch(reloaded, path)

    def test_missing_production_inputs_are_actionable(self):
        self.campaign.state["freeze"] = None
        with self.assertRaisesRegex(ValueError, "fineweb_joint8"):
            preflight(self.campaign, None, self.base)
        with self.assertRaises(FileNotFoundError):
            measure_capacity(self.base, ["fineweb_joint8"])

    def test_capacity_stream_counts_bos_and_rank_totals(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from nanochat.datapipe import PIPELINE_VERSION, content_sha256

        alias = "fineweb_joint8"
        root = self.base / "data" / alias
        outputs = []
        for split, texts in (("train", ["aa"] * 8 + ["bbb"] * 8), ("val", ["x"])):
            path = root / split / "part_00000.parquet"
            path.parent.mkdir(parents=True)
            pq.write_table(pa.table({"text": texts}), path)
            outputs.append({"file": str(path.relative_to(root)), "bytes": path.stat().st_size,
                            "content_sha256": content_sha256(str(path))})
        spec = {"registry": "fineweb", "num_shards": 1}
        fingerprint = hashlib.sha256(json.dumps({"spec": spec, "version": PIPELINE_VERSION,
                       "outputs": [(o["file"], o["content_sha256"]) for o in outputs]}, sort_keys=True).encode()).hexdigest()
        write_json(root / "manifest.json", {"name": alias, "kind": "pretrain", "pipeline_version": PIPELINE_VERSION,
                   "spec": spec, "fingerprint": fingerprint, "outputs": outputs, "inputs": [{}],
                   "counts": {"train": 16, "val": 1}})
        with patch("nanochat.tokenizer.RustBPETokenizer.from_directory") as load:
            load.return_value.get_vocab_size.return_value = 32768
            load.return_value.get_bos_token_id.return_value = 123
            load.return_value.encode.side_effect = lambda texts, prepend, num_threads: [[prepend] + list(text) for text in texts]
            row = measure_capacity(self.base, [alias], context=2)["sources"][alias]
        self.assertEqual(row["tokens"], 56)
        self.assertEqual(row["rank_tokens"], [7] * 8)
        self.assertEqual(row["raw_shards"], 1)
        self.assertEqual(row["capped_tokens"], 48)
        self.assertEqual(row["rank_capped_tokens"], [6] * 8)
        manifest_path = root / "manifest.json"
        changed = read_json(manifest_path)
        changed["spec"]["num_shards"] = 2
        write_json(manifest_path, changed)
        with self.assertRaisesRegex(ValueError, "Invalid build fingerprint"):
            measure_capacity(self.base, [alias])

    def test_relaunch_preserves_exact_assignments_and_explicit_scheduler(self):
        manifest = read_json(FILTERED)
        with self.assertRaisesRegex(ValueError, "manifest bytes differ"):
            initialize(self.root / "rejected", FILTERED, FILTERED_SETTINGS)
        new = initialize(self.root / "filtered", FILTERED, FILTERED_SETTINGS, manifest_sha256=sha256(FILTERED))
        old = initialize(self.root / "historical", DEFAULT_MANIFEST, SETTINGS)
        self.assertEqual((len(new.parents), len(new.children)), (24, 768))
        self.assertEqual(manifest["sft_mixtures"], MANIFEST["sft_mixtures"])
        for field in ("parents", "children"):
            normalized = json.loads(json.dumps(manifest[field]).replace(manifest["campaign_id"], MANIFEST["campaign_id"]))
            self.assertEqual(normalized, MANIFEST[field])
        self.assertNotEqual(new.state["recipe_id"], old.state["recipe_id"])
        self.assertNotEqual(new.state["campaign_id"], old.state["campaign_id"])
        parent = next(row for row in new.parents if new.parents[row]["p"] == [.6, .2, .2])
        path = new.path / "templates/parents" / f"{parent}.json"
        resolved = run_experiment(path, self.base, dry_run=True)
        self.assertEqual(resolved["pretraining"]["mixture"],
                         {"fineweb_edu2_joint15": .6, "finemath_joint64": .2, "codeparrot_joint10": .2})
        command = training_command(resolved, "pretraining", "filtered")
        self.assertEqual(command[command.index("--scheduling-mode") + 1], "capped_crop_compensated")
        self.assertNotIn("scheduling_mode", old.template(next(iter(old.parents)))["pretraining"])

    def test_filtered_input_validation_and_below_target_approval(self):
        from scripts.prepare_data import SOURCES

        recipe = read_json(FILTERED)["recipe"]
        sources = {}
        capacities = {"schema_version": 1, "tokenizer": tokenizer_fingerprints(self.base), "sources": {},
                      "context_length": 1024}
        benchmark = {"math_val.jsonl": "math", "code_val.jsonl": "code"}
        aliases = FILTERED_SETTINGS["pretraining_aliases"]
        for registry, alias in aliases.items():
            spec = copy.deepcopy(recipe["reference_data_builds"]["pretraining"][registry])
            if "filter" in spec:
                study = read_json(ROOT / spec["notes"]["filter_provenance"]["score_study"])
                spec["notes"]["score_snapshots"] = {f"{g['name']}/part-{i}.sqlite": "a" * 64
                                                    for g in study["groups"] for i in range(len(g["partitions"]))}
            entry = SOURCES[registry]
            endpoint = f"https://huggingface.co/api/datasets/{entry['repo']}/parquet/{entry['config']}/{entry['split']}"
            inputs = [{"url": f"{endpoint}/{i}.parquet", "sha256": None} for i in range(spec["num_shards"])]
            sources[alias] = {"spec": spec, "inputs": inputs, "fingerprint": alias, "counts": {"train": 16},
                              "decontamination": {"suites": [{"file": k, "sha256": v} for k, v in benchmark.items()]},
                              "data_flops": float(spec.get("data_flops", 0))}
            n = 1_000_000_000 if registry == "fineweb" else 600_000_000
            capacities["sources"][alias] = {"fingerprint": alias, "files": {}, "tokens": n * 8,
                                             "rank_tokens": [n] * 8, "document_count": 16,
                                             "raw_shards": spec["num_shards"],
                                             "capped_tokens": n * 4, "rank_capped_tokens": [n // 2] * 8}
        alias = aliases["fineweb"]
        capacities["sources"][alias].update(tokens=80, rank_tokens=[10]*8, capped_tokens=40, rank_capped_tokens=[5]*8)
        for mutate, error in (
            (lambda s: s["spec"].update(registry="other"), "Unauthorized"),
            (lambda s: s["inputs"][0].update(url="https://invalid"), "catalog shard"),
            (lambda s: s["decontamination"].update(suites=[]), "decontamination"),
            (lambda s: s["spec"]["notes"]["filter_provenance"].update(raw_threshold=3), "reviewed spec"),
            (lambda s: s["spec"]["notes"]["filter_provenance"].update(implementation_sha256="changed"),
             "Filter implementation changed"),
        ):
            source = copy.deepcopy(sources[alias])
            mutate(source)
            with self.assertRaisesRegex(ValueError, error):
                verify_pretraining_spec(source, "fineweb", alias, recipe, benchmark)
        old_recipe = MANIFEST["recipe"]
        historical_code = aliases["codeparrot"]
        verify_pretraining_spec(sources[historical_code], "codeparrot", historical_code, old_recipe, benchmark)

        campaign = initialize(self.root / "filtered", FILTERED, FILTERED_SETTINGS,
                              manifest_sha256=sha256(FILTERED))
        recorded = next(iter(campaign.manifest["source_masses"]["sft"].values()))
        capacities["tokenizer"]["tokenizer.pkl"] = recorded["identity"]["tokenizer_sha256"]
        with patch("torch.version.cuda", "test"), \
                patch("mixture_optimization.campaign_inputs.HISTORICAL_TOKENIZER_BYTES", capacities["tokenizer"]["token_bytes.pt"]), \
                patch("mixture_optimization.campaign_inputs.tokenizer_fingerprints", return_value=capacities["tokenizer"]), \
                patch("mixture_optimization.campaign_inputs.benchmark_identity", return_value=benchmark), \
                patch("mixture_optimization.campaign_inputs.verify_sft_build", return_value=({}, {})), \
                patch("mixture_optimization.campaign_inputs.require_checkpoint_space", return_value={}), \
                patch("mixture_optimization.campaign_inputs.prepared_manifest",
                      side_effect=lambda base, name, kind: (base, sources[name], {}, {"val/part.parquet": ""})):
            with self.assertRaisesRegex(ValueError, "below"):
                build_freeze(campaign, self.base, capacities)
            freeze = build_freeze(campaign, self.base, capacities, [alias])
            self.assertTrue(freeze["capacity_reviews"]["fineweb"]["below_target_accepted"])
            self.assertEqual(freeze["capacity_reviews"]["fineweb"]["capped_tokens"], 40)
            capacities["sources"][alias]["fingerprint"] = "stale"
            with self.assertRaisesRegex(ValueError, "current prepared capacity"):
                build_freeze(campaign, self.base, capacities, [alias])

    def test_fineweb_cache_uses_raw_threshold_and_original_score_for_duplicates(self):
        lookup = {name: hashlib.sha256(name.encode()).hexdigest() for name in ("below", "equal", "above")}
        study = {"groups": [], "unique_documents": 3, "raw_threshold_counts": {"2.0": 2}}
        for group, scores in (("first", {"below": 1.99, "equal": 2.0}), ("second", {"below": 4.0, "above": 2.1})):
            path = self.root / group / "part-0.sqlite"
            path.parent.mkdir()
            identity = {"group": group}
            with sqlite3.connect(path) as db:
                db.execute("CREATE TABLE metadata(key, value)")
                db.execute("INSERT INTO metadata VALUES ('identity', ?)", (json.dumps(identity),))
                db.execute("CREATE TABLE scores(hash, score)")
                db.executemany("INSERT INTO scores VALUES (?,?)", [(lookup[key], value) for key, value in scores.items()])
            study["groups"].append({"name": group, "raw_shards": [],
                                    "partitions": [{"identity_sha256": digest(identity), "documents": len(scores)}]})
        decisions, snapshots = load_decisions(self.root, self.base, study, 2.0)
        self.assertEqual(set(snapshots), {"first/part-0.sqlite", "second/part-0.sqlite"})
        set_fineweb_decisions(decisions)
        self.addCleanup(set_fineweb_decisions, None)
        self.assertFalse(fineweb_edu("below", {}))
        self.assertTrue(fineweb_edu("equal", {}))
        self.assertTrue(fineweb_edu("above", {}))
        with self.assertRaisesRegex(ValueError, "No archived FineWeb score"):
            fineweb_edu("missing", {})

    def test_incompatible_cache_reports_source_and_context(self):
        spec = {"registry": "mbpp"}
        with patch("mixture_optimization.campaign_inputs.prepared_manifest",
                   return_value=(self.base, {"spec": spec}, {}, {"val.jsonl": "val"})), \
             patch("nanochat.datapipe.sha256_file", return_value="val"), \
             patch("scripts.compute_sft_token_masses.load_cached_token_masses",
                   side_effect=FileNotFoundError("missing npz")):
            with self.assertRaisesRegex(ValueError, "T=1024 SFT cache for mbpp"):
                verify_sft_build(self.base, "mbpp", 1024, spec, {})

    def test_unknown_reservation_does_not_release_capacity(self):
        self.campaign.add_request([self.parent])
        first = self.campaign.prepare_attempt(self.parent, "pretrain", self.base)
        self.assertEqual(admit(self.campaign, self.base, self.slurm), [])
        self.assertEqual(len(outstanding(self.campaign)), 1)
        with self.assertRaisesRegex(ValueError, "Confirm absence"):
            reconcile(self.campaign, self.slurm, first["attempt_id"])
        reconcile(self.campaign, self.slurm, first["attempt_id"], confirmed_absent=True)
        retry(self.campaign, self.parent, self.base)
        retry_attempt, = admit(self.campaign, self.base, self.slurm)
        self.assertNotEqual(first["attempt_id"], retry_attempt["attempt_id"])

    def top_k(self, value):
        self.campaign.state["settings"]["sft_top_k"] = value
        self.campaign.save()
        self.campaign = Campaign(self.path)

    def prune(self, *, force=False):
        lock = Campaign(self.path).lock
        with lock:
            campaign = Campaign(self.path)
            return maintain_retention(campaign, self.base, force=force)

    def test_retention_concurrent_completion_and_archived_observation(self):
        self.top_k(1)
        parent, = self.start([self.parent])
        self.complete(parent)
        low, high = self.start(self.children[:2])
        low_dir = self.complete(low, score=.1)
        high_dir = self.complete(high, score=.5)
        with ThreadPoolExecutor(max_workers=2) as pool:
            summaries = list(pool.map(lambda _: self.prune(), range(2)))
        self.assertEqual(sum(len(s["deleted"]) for s in summaries), 1)
        self.assertEqual(self.prune(force=True)["deleted"], [])
        for attempt in (parent, high):
            root = "base_checkpoints" if attempt is parent else "chatsft_checkpoints"
            self.assertTrue((self.base / root / attempt["attempt_id"]).is_dir())
        self.assertEqual(len(list((self.base / "base_checkpoints" / parent["attempt_id"]).glob("optim_*.pt"))), 8)
        self.assertFalse((self.base / "chatsft_checkpoints" / low["attempt_id"]).exists())
        self.assertTrue((low_dir / "checkpoint_metadata/sft/runner_000148.json").is_file())
        self.assertTrue((low_dir / "checkpoint_metadata/sft/meta_000148.json").is_file())
        for artifact in ("evaluation.json", "domain_losses.json", "outputs.jsonl", "train.log", "checkpoint_meta.json"):
            self.assertTrue((low_dir / artifact).is_file())
        self.assertTrue((high_dir / "results.json").is_file())
        recorded = read_json(self.path / "observations.json")
        replay = observations(Campaign(self.path))
        self.assertEqual(recorded, replay)
        self.assertEqual(replay["exploration_compute"]["unique_stage_count"], 3)
        low_row = next(row for row in replay["observations"] if row["attempt_id"] == low["attempt_id"])
        self.assertEqual(low_row["scores_pp"]["overall"], 10)
        self.assertIs(low_row["checkpoint_payload_retained"], False)
        self.assertEqual(low_row["checkpoint_retention"]["sft"]["status"], "deleted")
        with self.assertRaisesRegex(ValueError, "Completed child"):
            retry(self.campaign, low["logical_id"], self.base)
        self.assertEqual(self.start(self.children[:2]), [])

    def test_retention_replaces_previous_leader_and_finishes_interrupted_cleanup(self):
        self.top_k(1)
        parent, = self.start([self.parent])
        self.complete(parent)
        first, = self.start(self.children[:1])
        first_dir = self.complete(first, score=.25)
        self.assertEqual(self.prune()["kept"], [first["attempt_id"]])
        second, = self.start(self.children[1:2])
        self.complete(second, score=.5)
        with patch("mixture_optimization.campaign_retention.shutil.rmtree", side_effect=OSError("interrupted")):
            self.assertTrue(self.prune()["pending"])
        record = read_json(first_dir / "results.json")["checkpoint_retention"]["sft"]
        self.assertEqual(record["status"], "pruning")
        root = self.base / "chatsft_checkpoints"
        self.assertFalse((root / first["attempt_id"]).exists())
        self.assertTrue((root / f".campaign-pruned-{first['attempt_id']}").is_dir())
        self.assertEqual(len(observations(Campaign(self.path))["observations"]), 2)
        report = self.prune()
        self.assertEqual(report["deleted"], [first["attempt_id"]])
        self.assertEqual(report["kept"], [second["attempt_id"]])
        self.assertFalse((root / f".campaign-pruned-{first['attempt_id']}").exists())

    def test_retention_protects_active_inputs_and_incomplete_artifacts(self):
        self.top_k(0)
        parent, = self.start([self.parent])
        self.complete(parent)
        child, sibling = self.start(self.children[:2])
        self.complete(child)
        incomplete = self.complete(sibling)
        (incomplete / "domain_losses.json").unlink()
        with checkpoint_tag_lock(self.base, child["attempt_id"]):
            report = self.prune()
            self.assertFalse(report["deleted"])
            self.assertIn(child["attempt_id"], report["deferred"])
        self.campaign = Campaign(self.path)
        self.campaign.state["requests"][child["logical_id"]] = f"eval:{child['attempt_id']}"
        self.campaign.save()
        report = self.prune()
        self.assertIn("Active or queued", report["deferred"][child["attempt_id"]])
        self.assertIn("artifacts", report["deferred"][sibling["attempt_id"]])
        self.assertTrue((self.base / "chatsft_checkpoints" / child["attempt_id"]).is_dir())

    def test_retention_waits_for_evaluation_recovery_then_prunes(self):
        self.top_k(0)
        parent, = self.start([self.parent])
        self.complete(parent)
        child, = self.start(self.children[:1])
        self.complete(child, fail_evaluation=True)
        self.assertEqual(self.prune()["deleted"], [])
        self.assertTrue((self.base / "chatsft_checkpoints" / child["attempt_id"]).exists())
        self.campaign = Campaign(self.path)
        retry(self.campaign, child["logical_id"], self.base)
        recovered, = admit(self.campaign, self.base, self.slurm)
        self.complete(recovered)
        self.assertEqual(self.prune()["deleted"], [child["attempt_id"]])
        accepted, = observations(Campaign(self.path))["observations"]
        self.assertEqual(accepted["scoring_attempt_id"], recovered["attempt_id"])
        self.assertEqual(accepted["scores_pp"]["overall"], 25)
        self.assertEqual(accepted["checkpoint_retention"]["sft"]["status"], "deleted")

    def test_top_k_storage_and_keep_all(self):
        self.campaign.set_concurrency(10)
        top = storage_plan(self.campaign)
        self.assertEqual(top["preflight_required_free_gib"], 204)
        self.top_k(None)
        self.assertGreater(storage_plan(self.campaign)["preflight_required_free_gib"], 1800)
        parent, = self.start([self.parent])
        self.complete(parent)
        child, = self.start(self.children[:1])
        self.complete(child)
        self.assertEqual(self.prune()["policy"], "keep_all")
        self.top_k(0)
        self.campaign.state["reduced"] = True
        self.campaign.save()
        self.assertEqual(self.prune()["policy"], "keep_all")
        self.assertTrue((self.base / "chatsft_checkpoints" / child["attempt_id"]).exists())
        with patch("mixture_optimization.campaign_inputs.shutil.disk_usage") as usage:
            usage.return_value.free = 205 * 1024**3
            require_checkpoint_space(self.base, top["preflight_required_free_gib"])

    def test_live_limit_updates_preserve_jobs_recipe_and_manifest(self):
        first = list(self.campaign.parents)[:5]
        self.assertEqual(len(self.start(first)), 2)
        saved = list(self.slurm.submissions)
        old_recipe = self.campaign.state["recipe_id"]
        old_manifest = self.campaign.state["manifest"]

        def resize(limit):
            args = parser_for_cli().parse_args(["set-concurrency", str(limit), "--campaign", str(self.path)])
            result = execute(args)
            self.campaign = Campaign(self.path)
            self.assertEqual(result["concurrency_limit"], limit)
            self.assertEqual(self.campaign.state["recipe_id"], old_recipe)
            self.assertEqual(self.campaign.state["manifest"], old_manifest)
            self.assertEqual(self.campaign.settings["slurm"]["gpus"], 8)

        def between_passes(_):
            if pause.call_count == 1:
                resize(1)
            elif pause.call_count == 2:
                self.assertEqual(self.slurm.submissions, saved)
                self.assertEqual(len(outstanding(Campaign(self.path))), 2)
                self.slurm.jobs["100"]["state"] = "FAILED"
            elif pause.call_count == 3:
                self.assertEqual(self.slurm.submissions, saved)
                self.assertEqual(len(outstanding(Campaign(self.path))), 1)
                resize(4)
            elif pause.call_count == 4:
                self.assertEqual(len(self.slurm.submissions), 5)
                self.assertEqual(len(outstanding(Campaign(self.path))), 4)
                for job in self.slurm.jobs.values():
                    job["state"] = "FAILED"
            else:
                self.fail("Controller took an unexpected admission pass")

        with patch("mixture_optimization.campaign_slurm.Slurm", return_value=self.slurm), \
             patch("mixture_optimization.campaign_slurm.check_frozen"), \
             patch("mixture_optimization.campaign_slurm.check_admission_space"), \
             patch("mixture_optimization.campaign_slurm.time.sleep", side_effect=between_passes) as pause:
            result = watch(self.path, self.base)
        self.assertEqual(result["concurrency_limit"], 4)
        self.assertEqual(len(self.slurm.submissions), 5)


class SlurmArgumentsTest(unittest.TestCase):
    def test_mocked_submit_and_status_formats(self):
        settings = SETTINGS["slurm"]
        commands = []

        def run(argv):
            commands.append(argv)
            if argv[0] == "sbatch":
                return "42;cluster"
            if argv[0] == "squeue":
                return "42|RUNNING\n"
            return "43|OUT_OF_MEMORY|25|100M|node|1:0"

        from types import SimpleNamespace
        campaign = SimpleNamespace(path=Path("/tmp"), save=lambda: None,
                                   attempt_config=lambda attempt: {"runtime": {"time_limit": "1:00:00"}})
        slurm = Slurm(settings, run=run)
        attempt = {"attempt_id": "abc", "job_name": "mix-abc"}
        self.assertEqual(slurm.submit(campaign, attempt, dependency="17"), "42")
        self.assertIn("--dependency=afterok:17", commands[0])
        self.assertIn("--no-requeue", commands[0])
        rows = slurm.query(["42", "43"])
        self.assertEqual(rows["42"]["state"], "RUNNING")
        self.assertEqual(rows["43"]["state"], "OUT_OF_MEMORY")


if __name__ == "__main__":
    unittest.main()
