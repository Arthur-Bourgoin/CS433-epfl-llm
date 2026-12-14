"""Finite search, coherent sampling and the real reviewed-extension boundary."""
import copy
from dataclasses import replace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mixture_optimization.adaptive import (Candidate, SearchSettings, Surface, allocate, empirical_anchors,
                                           empirical_choice, p_neighbors, p_shares, q_id, q_neighbors)
from mixture_optimization.adaptive_batch import BatchPlanner, Budget, reusable_parents
from mixture_optimization.campaign import append_batch, initialize
from mixture_optimization.campaign_results import observations
from mixture_optimization.observations import load_observations
from mixture_optimization.regression import MixtureModel, fit_model
from mixture_optimization.sampling import lattice_id, simplex
from scripts.experiment_checkpoints import load_completed, read_json, sha256
from scripts.fit_mixture_model import parser as fit_parser, run as fit
from scripts.propose_mixture_batch import inputs, parser, run
from scripts.run_experiment import write_json
from test_mixture_campaign import FILTERED, FILTERED_SETTINGS


class Mathematics(unittest.TestCase):
    def test_empirical_recipe_weights_parents_equally(self):
        fixed = {"p_id": "p-1-0-0", "p": [1., 0., 0.], "q_id": "q", "q": [1., 0., 0., 0., 0., 0.]}
        rows = [{**fixed, "parent_attempt_id": p, "parent_id": p, "scores_pp": {"overall": y}}
                for p, y in (("a", 16.), ("a", 24.), ("b", 32.))]
        population, parents = empirical_anchors(rows)
        self.assertEqual(population[0]["score_pp"], 26)
        self.assertEqual(population[0]["independent_sft"], 3)
        self.assertEqual(population[0]["independent_parents"], 2)
        self.assertEqual(parents[0]["parent_attempt_id"], "b")

    def test_integer_allocation_and_transfers(self):
        self.assertEqual(allocate(7, (.5, .25, .25)), (3, 2, 2))
        self.assertEqual(allocate(2, (.5, .25, .25)), (1, 1, 0))
        self.assertEqual(allocate(0, (0, 0, 0)), (0, 0, 0))
        self.assertEqual(allocate(5, (0, 0, 1)), (0, 0, 5))
        self.assertEqual(lattice_id((12, 4, 4)), lattice_id((3, 1, 1)))
        neighbors = list(p_neighbors((3, 1, 1), 20, (1,)))
        self.assertTrue(any(op["amount"] == .05 for _, op in neighbors))
        for counts, _ in neighbors:
            self.assertEqual(sum(counts), 20)
            simplex(p_shares(counts), 3)
        q = (.001, .2, .199, .001, .1, .499)
        moves = list(q_neighbors(q, (.001, .01)))
        self.assertTrue(any(point[0] == 0 for point, _ in moves))
        for point, _ in moves:
            simplex(point, 6)
        self.assertNotEqual(q_id(q), q_id((0, .201, .199, .001, .1, .499)))

    def test_all_model_classes_optimize_exact_finite_candidates(self):
        rng = np.random.default_rng(16)
        p = rng.dirichlet(np.ones(3), size=50)
        q = rng.dirichlet(np.ones(6), size=50)
        ps = {"web": (1., 0., 0.), "math": (0., 1., 0.)}
        qs = {"gsm": tuple(np.eye(6)[0]), "mbpp": tuple(np.eye(6)[3])}
        candidates = [Candidate(pid, qid) for pid in ps for qid in qs]
        class Pool:
            def vectors(self, candidate):
                return ps[candidate.p_id], qs[candidate.q_id]
        for kind in ("linear", "separable", "joint"):
            fitted, _ = fit_model(p, q, 10 + p[:, 0] + q[:, 3], [str(i) for i in range(len(p))], model=kind)
            surface = Surface(fitted, Pool(), candidates, {})
            expected = []
            for candidate in candidates:
                pv, qv = Pool().vectors(candidate)
                expected.append(fitted.predict(pv, qv)[0][0])
            self.assertEqual(surface.best(range(4), "mean", rng)[0], candidates[int(np.argmax(expected))])
            with patch.object(fitted, "sample_coefficients", wraps=fitted.sample_coefficients) as draw:
                paired_rng = np.random.default_rng(98)
                result, meta = surface.best(range(4), "thompson", paired_rng)
                self.assertEqual(draw.call_count, 1)
            beta = fitted.sample_coefficients(np.random.default_rng(98))[0]
            values = [fitted.evaluate_coefficients(*Pool().vectors(c), beta)[0] for c in candidates]
            self.assertEqual(result, candidates[int(np.argmax(values))])
            self.assertAlmostEqual(meta["sampled_objective_pp"], max(values))

    def test_distinct_conditional_offsets_at_the_same_p(self):
        p = np.tile([.2, .6, .2], (4, 1))
        q = np.tile(np.eye(6)[[0, 3]], (2, 1))
        model, _ = fit_model(p, q, [1., 2., 4., 5.], ["a", "a", "b", "b"], model="linear")
        candidates = [Candidate("p", qid, parent) for parent in ("one", "two") for qid in ("gsm", "mbpp")]
        class Pool:
            def vectors(self, c):
                return p[0], q[0 if c.q_id == "gsm" else 1]
        surface = Surface(model, Pool(), candidates, {"one": "a", "two": "b"})
        beta = model.mean
        with patch.object(model, "sample_coefficients", return_value=beta[None, :]) as coefficients, \
                patch.object(model, "sample_parent_effect", side_effect=[100., -100.]) as offsets:
            chosen, info = surface.best(range(4), "thompson", np.random.default_rng(10))
        self.assertEqual(chosen, Candidate("p", "mbpp", "one"))
        self.assertEqual(coefficients.call_count, 1)
        self.assertEqual([call.args[0] for call in offsets.call_args_list], ["a", "b"])
        self.assertTrue(all(call.args[1] is not None and np.array_equal(call.args[1], beta)
                            for call in offsets.call_args_list))
        self.assertAlmostEqual(info["sampled_objective_pp"], model.evaluate_coefficients(p[0], q[1], beta)[0] + 100)


class Integration(unittest.TestCase):
    def setUp(self):
        from test_mixture_campaign import CampaignTests
        self.fixture = CampaignTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        f = self.fixture
        self.root = f.root
        frozen = copy.deepcopy(f.campaign.state["freeze"])
        campaign = initialize(f.root / "filtered", FILTERED, FILTERED_SETTINGS, manifest_sha256=sha256(FILTERED))
        frozen.update(base=str(f.base), data_id="fixture-data",
                      pretrain={alias: alias for alias in campaign.settings["pretraining_aliases"].values()})
        campaign.state["freeze"] = frozen
        campaign.save()
        f.campaign, f.path = campaign, campaign.path
        self.use = [p for p, r in campaign.parents.items() if r["p_id"] == "p-3-1-1"] + [
            next(p for p, r in campaign.parents.items() if r["p_id"] == "p-1-3-1")]
        for i, parent in enumerate(self.use):
            attempt, = f.start([parent])
            f.complete(attempt)
            selected = [k for k, r in campaign.children.items() if r["parent_id"] == parent
                        and r["kind"] == "common"
                        and campaign.mixtures[r["q_id"]].get("anchor") in ("balanced", "low_gsm8k_mbpp")]
            for j, child in enumerate(selected):
                self.complete_child(child, .24 + i * .01 + j * .005)
        self.snapshot, self.model, self.diag = self.fit("baseline")
        self.data = load_observations(self.snapshot, campaign_state=self.fixture.campaign.state_path)
        self.fitted = MixtureModel.load(self.model)
        self.settings = SearchSettings(candidates=800, draws_per_alpha=10, local_anchors=6)

    def complete_child(self, client, score):
        f = self.fixture
        child, = f.start([client])
        directory = f.complete(child, score=score)
        result = read_json(directory / "results.json")
        ref = f.campaign.attempt_config(child)["checkpoint"]
        base = load_completed(f.base, ref, f.campaign.state["freeze"]["tokenizer"], 8)
        result["parent"] = base.reference(ref["experiment_id"])
        write_json(directory / "results.json", result)

    def fit(self, label):
        campaign = self.fixture.campaign
        snapshot = self.root / (label + ".json")
        write_json(snapshot, observations(campaign))
        output = self.root / label
        fit(fit_parser().parse_args(["--observations", str(snapshot), "--campaign-state", str(campaign.state_path),
                                     "--parent-variance", "1", "--child-variance", "1", "--no-cv", "--no-plots",
                                     "--output", str(output)]))
        return snapshot, output / "model.json", output / "diagnostics.json"

    def parsed(self, action, output, *extra):
        return parser().parse_args([action, "--campaign", str(self.fixture.path), "--model", str(self.model),
                                    "--diagnostics", str(self.diag), "--observations", str(self.snapshot),
                                    "--output", str(output), "--verification-only", *extra])

    def planner(self, budget, *, batch="unit", round_no=1, model=None):
        f = self.fixture
        model = model or self.fitted
        reusable, _ = reusable_parents(f.campaign, self.data, model, f.base)
        return BatchPlanner(f.campaign, self.data, model, reusable, self.settings, budget, batch, round_no)

    def test_candidates_and_empirical_only_independence(self):
        a = self.planner(Budget(new_parents=1, children_per_parent=2, reused_children=2, methods=(0, 0, 1)))
        b = self.planner(Budget(new_parents=1, children_per_parent=2, reused_children=2, methods=(0, 0, 1)))
        self.assertEqual(a.pool.joint, b.pool.joint)
        self.assertEqual(a.pool.q, b.pool.q)
        for key in a.pool.q:
            q = simplex(a.pool.q[key], 6)
            self.assertEqual(key, q_id(q))
        for i in (0, 3):
            self.assertTrue(set(self.settings.small_levels) <= {q[i] for q in a.pool.q.values()})
        for item in a.pool.joint:
            self.assertEqual(item.p_id, lattice_id(a.pool.p[item.p_id]))
            simplex(a.pool.vectors(item)[0], 3)
        model = copy.deepcopy(self.fitted)
        model.mean *= -1
        b.model = model
        first, _ = a.plan(read_json(self.snapshot))
        second, _ = b.plan(read_json(self.snapshot))
        # A trigger and a distinct shared anchor use only the empirical objective.
        self.assertEqual(first, second)
        choice, evidence = empirical_choice(a.pool.local_reuse, a.pool, lambda x: True, [])
        self.assertTrue(choice.parent)
        self.assertEqual(evidence["operation"]["axis"], "q")
        self.assertTrue(evidence["empirical_anchor"]["independent_sft"])

    def test_cost_existing_new_and_confirmation_budgets(self):
        f = self.fixture
        pre, sft = (int(f.campaign.manifest["recipe"][key]["planned_flops"]) for key in ("pretraining", "sft"))
        cases = ((Budget(reused_children=3), 0, 3),
                 (Budget(new_parents=2, children_per_parent=2), 2, 4),
                 (Budget(new_parents=1, reused_children=2, sft_confirmations=2, parent_confirmations=1,
                         confirmation_source="both"), 2, 9))
        frozen_p = {r["p_id"] for r in f.campaign.parents.values()}
        known_q = {(r["parent_id"], r["q_id"]) for r in f.campaign.children.values()}
        for settings, p_count, q_count in cases:
            with self.subTest(settings=settings):
                ext, diag = self.planner(settings).plan(read_json(self.snapshot))
                self.assertEqual((len(ext["parents"]), len(ext["children"])), (p_count, q_count))
                self.assertEqual(diag["cost"]["incremental_flops"], p_count * pre + q_count * sft)
                self.assertEqual(diag["cost"]["lineage_flops_per_child"], pre + sft)
                self.assertIn("timing", diag["cost"])
                for row in ext["parents"]:
                    self.assertEqual(row["p_id"] in frozen_p, bool(row["repeat_of"]))
                for row in ext["children"]:
                    if row["repeat_of"]:
                        self.assertEqual(row["kind"], "repeat")
                        self.assertEqual(f.campaign.children[row["repeat_of"]]["parent_id"], row["parent_id"])
                    else:
                        self.assertNotIn((row["parent_id"], row["q_id"]), known_q)
        with self.assertRaisesRegex(ValueError, "exceeds the configured maximum"):
            self.planner(Budget(reused_children=1, max_flops=sft - 1)).plan(read_json(self.snapshot))

    def test_checkpoint_shards_and_explicit_exhaustion(self):
        f = self.fixture
        reusable, _ = reusable_parents(f.campaign, self.data, self.fitted, f.base)
        self.assertEqual(len(reusable), 3)
        seen = self.data.rows[0]
        old = {**seen, "parent_attempt_id": "older-attempt",
               "parent_checkpoint": {**seen["parent_checkpoint"], "tag": "older-attempt"}}
        both_attempts = replace(self.data, rows=[*self.data.rows, old])
        self.assertEqual(reusable_parents(f.campaign, both_attempts, self.fitted, f.base)[0], reusable)
        for parent in reusable.values():
            next((f.base / "base_checkpoints" / parent).glob("optim_*_rank7.pt")).unlink()
        planner = self.planner(Budget(reused_children=2, sft_confirmations=1))
        ext, diag = planner.plan(read_json(self.snapshot))
        self.assertEqual(ext["children"], [])
        self.assertEqual(len(diag["shortfalls"]), 3)

    def test_cli_append_two_rounds_and_reject_stale_posterior(self):
        f = self.fixture
        baseline = copy.deepcopy(f.campaign.manifest)
        a, b = self.root / "proposal-a", self.root / "proposal-b"
        options = ("--round", "1", "--reused-children", "3", "--candidates", "800", "--draws-per-alpha", "10")
        for output in (a, b):
            run(self.parsed("generate", output, *options))
        self.assertEqual((a / "extension.json").read_bytes(), (b / "extension.json").read_bytes())
        self.assertEqual((a / "proposal.json").read_bytes(), (b / "proposal.json").read_bytes())
        run(self.parsed("verify", a))
        pending = next(iter(f.campaign.children.keys() - f.campaign.state["requests"].keys()))
        f.campaign.state["requests"][pending] = "train"
        f.campaign.save()
        run(self.parsed("verify", a))
        f.campaign.state["requests"].pop(pending)
        f.campaign.save()
        with self.assertRaisesRegex(ValueError, "new or empty"):
            run(self.parsed("generate", a, *options))
        f.campaign = append_batch(f.campaign, a / "extension.json")
        for field in ("parents", "children", "sft_mixtures"):
            self.assertEqual(f.campaign.manifest[field][:len(baseline[field])], baseline[field])
        ext = read_json(a / "extension.json")
        diag = read_json(a / "proposal.json")
        self.assertEqual(diag["extension_sha256"], sha256(a / "extension.json"))
        for child in ext["children"]:
            rec = next(r for r in diag["records"] if r["logical_id"] == child["experiment_id"])
            self.assertEqual(rec["q"], child["q"])
            self.assertEqual(rec["physical_parent"], f.campaign.latest()[child["parent_id"]]["attempt_id"])
        # A registered but unfinished assignment must be excluded without forcing a refit.
        c = self.root / "pending-round"
        next_options = ("--round", "2", "--reused-children", "3", "--candidates", "800", "--draws-per-alpha", "10")
        run(self.parsed("generate", c, *next_options))
        other = read_json(c / "extension.json")
        pair = lambda x: {(r["parent_id"], r["q_id"]) for r in x["children"]}
        self.assertFalse(pair(other) & pair(ext))
        self.complete_child(ext["children"][0]["experiment_id"], .32)
        with self.assertRaisesRegex(ValueError, "Completed training evidence changed"):
            run(self.parsed("verify", c))
        self.snapshot, self.model, self.diag = self.fit("updated")
        decoded = load_observations(self.snapshot, campaign_state=f.campaign.state_path)
        self.assertTrue(any(r["stage"] == 2 for r in decoded.rows))
        d = self.root / "next-reviewed"
        run(self.parsed("generate", d, *next_options))
        run(self.parsed("verify", d))
        f.campaign = append_batch(f.campaign, d / "extension.json")
        self.assertEqual(len(f.campaign.state["extensions"]), 2)

    def test_snapshot_identity_and_limits(self):
        args = self.parsed("generate", self.root / "bad", "--round", "1", "--reused-children", "1")
        raw = read_json(self.snapshot)
        raw["observations"][0]["scores_pp"]["overall"] += 1
        write_json(self.snapshot, raw)
        with self.assertRaisesRegex(ValueError, "model does not match"):
            inputs(args)

    def test_verify_rejects_changed_frozen_identity(self):
        out = self.root / "bound"
        run(self.parsed("generate", out, "--round", "1", "--reused-children", "1", "--new-parents", "1",
                        "--candidates", "800", "--draws-per-alpha", "10"))
        args = self.parsed("verify", out)
        run(args)
        args.verification_only = False
        with self.assertRaisesRegex(ValueError, "Proposal artifacts, model or snapshot"):
            run(args)
        args.verification_only = True
        path = out / "extension.json"
        meta_path = out / "proposal.json"
        extension, meta = read_json(path), read_json(meta_path)
        for field in ("data_id", "recipe_id", "campaign_id"):
            altered = {**extension, field: "another-" + field}
            write_json(path, altered)
            write_json(meta_path, {**meta, "extension_sha256": sha256(path)})
            with self.assertRaisesRegex(ValueError, "data ID changed|recipe or campaign"):
                run(args)
        write_json(path, extension)
        meta["extension_sha256"] = sha256(path)
        row = next(r for r in meta["records"] if r["phase"] == "pretraining")
        row["q_id"] = "different-q"
        write_json(meta_path, meta)
        with self.assertRaisesRegex(ValueError, "Proposal parent differs"):
            run(args)


if __name__ == "__main__":
    unittest.main()
