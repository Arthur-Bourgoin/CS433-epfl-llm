"""Independent numerical references and integration tests for Task C."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mixture_optimization.analysis import exposures
from mixture_optimization.campaign import append_batch, attempt_id, initialize
from mixture_optimization.features import feature_matrix
from mixture_optimization.observations import ObservationSet, load_observations
from mixture_optimization.regression import (MixtureModel, ParentCovariance, Prior, Variances,
                                             fit_model, gaussian_posterior)
from mixture_optimization.synthetic import synthetic_snapshot
from mixture_optimization.validation import (ValidationSettings, cross_validate, fit_fold,
                                             grouped_folds, grouped_predictions)
from mixture_optimization.variance import VariancePolicy, fit_variances
from scripts.experiment_checkpoints import read_json, sha256
from scripts.fit_mixture_model import parser, run


class GaussianReferences(unittest.TestCase):
    def setUp(self):
        self.parents = np.array(["c", "a", "a", "b", "c", "a"])
        self.z = np.asarray([[key == label for label in ("a", "b", "c")] for key in self.parents], float)
        self.p = self.z @ np.array([[.2, .5, .3], [.6, .2, .2], [.4, .4, .2]])
        self.q = np.random.default_rng(42).dirichlet(np.ones(6), len(self.p))
        self.y = np.array([3., 5., 8., 4., 7., 8.])
        self.variances = Variances(.65, 1.4)
        self.prior = Prior(6, 3, 2, 1, .5)

    def test_covariance_against_dense_solve_with_shuffled_unequal_groups(self):
        rng = np.random.default_rng(17)
        for variances in (self.variances, Variances(0, .9)):
            block = ParentCovariance(self.parents, variances)
            dense = variances.parent * (self.z @ self.z.T) + variances.child * np.eye(len(self.z))
            for rhs in (rng.normal(size=6), rng.normal(size=(6, 4))):
                np.testing.assert_allclose(block.solve(rhs), np.linalg.solve(dense, rhs), atol=1e-14)
                np.testing.assert_allclose(block.whiten(block.whiten(rhs)), np.linalg.solve(dense, rhs), atol=1e-14)
        for values in ((-.1, .5), (0, 0), (0, -1), (np.nan, 1), (1, np.inf)):
            with self.assertRaises(ValueError):
                Variances(*values)

    def test_hand_calculated_intercept_posterior(self):
        # y=[2,4] from a single parent, noise 2 I + 3 11'; obs mean 3
        # has variance 4. Prior N(1,4) and likelihood N(3,4) give N(2,2).
        x = np.ones((2, 1))
        block = ParentCovariance(["same", "same"], Variances(3, 2))
        mean, cov = gaussian_posterior(x, np.array([2., 4.]), block, np.array([1.]), np.array([2.]))
        np.testing.assert_allclose(mean, [2])
        np.testing.assert_allclose(cov, [[2]])

    def fitted(self, *, variances=None, indices=None):
        indices = np.arange(len(self.y)) if indices is None else indices
        return fit_model(self.p[indices], self.q[indices], self.y[indices], self.parents[indices],
                         model="linear", variances=variances or self.variances, prior=self.prior)[0]

    def test_posterior_against_independent_dense_and_permutation(self):
        model = self.fitted()
        x = model.transform(self.p, self.q)
        dense = self.variances.parent * self.z @ self.z.T + self.variances.child * np.eye(len(x))
        b0, sd = np.array([6] + [0]*7), np.array([3] + [2]*7)
        prior_cov = np.diag(sd**2)
        # Condition the joint Gaussian on y via the data covariance, independently
        # of the GLS coefficient precision implementation.
        marginal = dense + x @ prior_cov @ x.T
        cross = prior_cov @ x.T
        ref_mean = b0 + cross @ np.linalg.solve(marginal, self.y - x @ b0)
        ref_cov = prior_cov - cross @ np.linalg.solve(marginal, cross.T)
        np.testing.assert_allclose(model.mean, ref_mean, atol=1e-12)
        np.testing.assert_allclose(model.covariance, ref_cov, atol=1e-12)
        np.testing.assert_allclose(model.covariance, model.covariance.T, atol=0)
        self.assertGreater(np.linalg.eigvalsh(model.covariance).min(), 0)
        permuted = self.fitted(indices=np.array([5, 3, 4, 0, 2, 1]))
        np.testing.assert_allclose(model.mean, permuted.mean, atol=1e-12)
        np.testing.assert_allclose(model.covariance, permuted.covariance, atol=1e-12)
        for key in model.parents:
            for field in ("a", "h", "tau2"):
                np.testing.assert_allclose(model.parents[key][field], permuted.parents[key][field], atol=1e-12)

    def test_augmented_joint_parent_posterior_and_predictive_uncertainty(self):
        model = self.fitted()
        x = model.transform(self.p, self.q)
        augmented = np.column_stack((x, self.z))
        precision = np.diag(1 / np.array([9.] + [4.]*7 + [self.variances.parent]*3))
        b0 = np.array([6.] + [0.]*10)
        covariance = np.linalg.solve(precision + augmented.T @ augmented / self.variances.child, np.eye(11))
        reference = covariance @ (precision @ b0 + augmented.T @ self.y / self.variances.child)
        np.testing.assert_allclose(model.mean, reference[:8], atol=1e-12)
        np.testing.assert_allclose(model.covariance, covariance[:8, :8], atol=1e-12)
        for j, parent in enumerate("abc"):
            mean, variance, cross = model.parent_effect(parent)
            np.testing.assert_allclose([mean, variance], [reference[8+j], covariance[8+j, 8+j]], atol=1e-12)
            np.testing.assert_allclose(cross, covariance[:8, 8+j], atol=1e-12)
            self.assertGreater(np.linalg.norm(cross), .01)
            p, q = np.tile(model.parents[parent]["p"], (2, 1)), self.q[:2]
            xf = model.transform(p, q)
            zf = np.tile(np.eye(3)[j], (2, 1))
            regressor = np.column_stack((xf, zf))
            conditional_mean, conditional_var = model.predict(p, q, mode="parent_mean", parent_attempt_id=parent)
            run_mean, run_var = model.predict(p, q, mode="parent_run", parent_attempt_id=parent)
            desired = np.array([v @ covariance @ v for v in regressor])
            np.testing.assert_allclose(conditional_mean, regressor @ reference, atol=1e-12)
            np.testing.assert_allclose(conditional_var, desired, atol=1e-12)
            np.testing.assert_allclose(run_mean, conditional_mean)
            np.testing.assert_allclose(run_var, desired + self.variances.child)
            population_mean, population_var = model.predict(p, q)
            np.testing.assert_allclose(population_mean - conditional_mean, [ -mean, -mean], atol=1e-12)
            _, fresh_var = model.predict(p, q, mode="fresh")
            np.testing.assert_allclose(fresh_var, population_var + self.variances.parent + self.variances.child)
        with self.assertRaisesRegex(ValueError, "requested pretraining mixture"):
            model.predict(self.p[0], self.q[0], mode="parent_run", parent_attempt_id="a")

    def test_zero_parent_variance_recovers_population_mean_and_uncertainty(self):
        model = self.fitted(variances=Variances(0, 1.4))
        for mode in ("parent_mean", "parent_run"):
            expected = model.predict(self.p[0], self.q[:3], mode="population" if mode == "parent_mean" else "fresh")
            actual = model.predict(self.p[0], self.q[:3], mode=mode, parent_attempt_id="c")
            np.testing.assert_allclose(actual, expected)
        effect, variance, cross = model.parent_effect("c")
        self.assertEqual((effect, variance), (0, 0))
        np.testing.assert_array_equal(cross, np.zeros(8))

    def test_vectorization_sampling_and_persistence(self):
        model = self.fitted()
        means, variances = model.predict(self.p, self.q)
        x = model.transform(self.p, self.q)
        self.assertEqual(means.shape, (6,))
        self.assertEqual(variances.shape, (6,))
        for i, vector in enumerate(x):
            self.assertAlmostEqual(means[i], sum(a*b for a, b in zip(vector, model.mean)))
            self.assertAlmostEqual(variances[i], sum(a*b*model.covariance[j, k]
                                   for j, a in enumerate(vector) for k, b in enumerate(vector)))
        draws = model.sample_coefficients(np.random.default_rng(716), 60000)
        np.testing.assert_allclose(draws.mean(axis=0), model.mean, atol=.023)
        np.testing.assert_allclose(np.cov(draws, rowvar=False), model.covariance, atol=.045)
        offsets = model.sample_parent_effect("c", draws, np.random.default_rng(152))
        mean, var, cross = model.parent_effect("c")
        self.assertAlmostEqual(offsets.mean(), mean, delta=.025)
        self.assertAlmostEqual(offsets.var(ddof=1), var, delta=.04)
        np.testing.assert_allclose(np.cov(draws.T, offsets)[-1, :-1], cross, atol=.045)
        p = model.parents["c"]["p"]
        phi = model.transform(p, self.q)
        parent_draws = draws @ phi.T + offsets[:, None]
        parent_mean, parent_var = model.predict(p, self.q, mode="parent_mean", parent_attempt_id="c")
        np.testing.assert_allclose(parent_draws.mean(axis=0), parent_mean, atol=.035)
        np.testing.assert_allclose(parent_draws.var(axis=0), parent_var, atol=.1)
        np.testing.assert_allclose(model.evaluate_coefficients(self.p, self.q, draws[0]), x @ draws[0])
        repeated = model.evaluate_coefficients(self.p, self.q, draws[0])
        self.assertEqual(repeated[3], model.evaluate_coefficients(self.p[3], self.q[3], draws[0])[0])
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "model.json"
            model.save(path)
            loaded = MixtureModel.load(path)
            self.assertEqual(loaded.model_id, model.model_id)
            np.testing.assert_array_equal(model.predict(self.p, self.q), loaded.predict(self.p, self.q))
            np.testing.assert_array_equal(model.predict(self.p[0], self.q, mode="parent_run", parent_attempt_id="c"),
                                          loaded.predict(self.p[0], self.q, mode="parent_run", parent_attempt_id="c"))
            payload = json.loads(path.read_text())
            payload["posterior_mean"][0] += 1
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "changed"):
                MixtureModel.load(path)

    def test_children_on_one_parent_leave_a_parent_uncertainty_floor(self):
        n = 300
        x, y = np.ones((n, 1)), np.repeat(4., n)
        correct = gaussian_posterior(x, y, ParentCovariance(["one"]*n, Variances(.7, .3)),
                                     np.zeros(1), np.array([100.]))[1][0, 0]
        naive = gaussian_posterior(x, y, ParentCovariance(["one"]*n, Variances(0, 1)),
                                   np.zeros(1), np.array([100.]))[1][0, 0]
        self.assertAlmostEqual(correct, 1 / (1e-4 + 1 / (.7 + .3/n)))
        self.assertAlmostEqual(naive, 1 / (1e-4 + n))
        self.assertGreater(correct / naive, 100)


class FeaturesAndSyntheticRecovery(unittest.TestCase):
    def test_exact_feature_order_and_constant_columns(self):
        p, q = [.2, .3, .5], [.1, .2, .05, .25, .3, .1]
        independent = [*p[:2], *q[:5]]
        within_p = [(0, 0), (0, 1), (1, 1)]
        within_q = [(a, b) for a in range(2, 7) for b in range(a, 7)]
        cross = [(a, b) for a in range(2) for b in range(2, 7)]
        names = ["p_fineweb", "p_finemath", "q_gsm8k", "q_tinygsm", "q_metamathqa", "q_mbpp", "q_magicoder_filtered"]
        for model, n, terms in (("linear", 8, []), ("separable", 26, within_p + within_q),
                                ("joint", 36, within_p + within_q + cross)):
            labels, actual = feature_matrix([p], [q], model)
            expected = [1, *independent, *(independent[a]*independent[b] for a, b in terms)]
            self.assertEqual(labels, tuple(["intercept", *names, *(f"{names[a]}*{names[b]}" for a, b in terms)]))
            self.assertEqual(actual.shape, (1, n))
            np.testing.assert_array_equal(actual[0], expected)
        fitting_p = np.array([p, p])
        nearly = np.array(q) + np.array([1e-13, -1e-13, 0, 0, 0, 0])
        fit, diagnostics = fit_model(fitting_p, [q, nearly], [4, 5], ["a", "a"], model="joint")
        self.assertEqual(diagnostics["scaled"]["rank"], 2)  # There is numerical variation in the raw rows.
        self.assertEqual(len(fit.near_constant), 35)
        np.testing.assert_array_equal(fit.feature_scale, np.ones(36))
        self.assertTrue(np.all(fit.transform(p, [q, nearly])[:, 0] == 1))

    def test_synthetic_separable_and_interaction_surfaces(self):
        for model, interaction in (("separable", 0), ("joint", 8)):
            with self.subTest(model=model):
                rng = np.random.default_rng(341)
                count, group_size = 54, 18
                p = np.repeat(rng.dirichlet(np.ones(3), count), group_size, axis=0)
                q = rng.dirichlet(np.ones(6), len(p))
                pairs = np.repeat(np.arange(count), group_size)

                def surface(a, b):
                    return 35 + 5*a[:, 0] - 3*a[:, 1]**2 + 6*b[:, 2] - 5*b[:, 3]**2 + interaction*a[:, 1]*b[:, 4]

                y = surface(p, q) + np.repeat(rng.normal(0, .5, count), group_size) + rng.normal(0, .72, len(p))
                fitted, diagnostics = fit_model(p, q, y, pairs, model=model, variances=Variances(.25, .72**2))
                naive, _ = fit_model(p, q, y, pairs, model=model, variances=Variances(0, .25 + .72**2))
                new_p, new_q = rng.dirichlet(np.ones(3), 450), rng.dirichlet(np.ones(6), 450)
                rmse = lambda x: float(np.sqrt(np.mean((x - surface(new_p, new_q))**2)))
                estimated, estimated_var = fitted.predict(new_p, new_q)
                naive_estimated, naive_var = naive.predict(new_p, new_q)
                self.assertEqual(diagnostics["gls_whitened"]["rank"], len(fitted.feature_names))
                self.assertLess(rmse(estimated), .48)
                self.assertLess(rmse(naive_estimated), .6)
                self.assertGreater(np.mean(estimated_var), np.mean(naive_var))


def repeat_row(parent, pid, qid, kind, score, ident):
    return {"parent_attempt_id": parent, "p_id": pid, "q_id": qid, "kind": kind, "attempt_id": ident,
            "seed": 42, "recipe_id": "recipe", "anchor": qid, "scores_pp": {"overall": score}}


class VarianceAndValidation(unittest.TestCase):
    def test_real_cli_requires_configured_variance_references(self):
        args = parser().parse_args(["--observations", "snapshot.json", "--output", "unused"])
        with self.assertRaisesRegex(ValueError, "Specify --parent-variance and --child-variance"):
            run(args)

    def test_planned_common_cell_survives_missing_originals(self):
        rows = [repeat_row("a", "same", "q1", "repeat", 10, "a2"),
                repeat_row("b", "same", "q1", "repeat", 14, "b2")]
        policy = VariancePolicy("shrink", Variances(1, 3), min_parent_df=1)
        _, missing = fit_variances(rows, policy)
        fit, matched = fit_variances(rows, policy, common_cells={("same", "q1")})
        self.assertEqual(missing["parent"]["df"], 0)
        self.assertEqual(matched["parent"]["df"], 1)
        self.assertEqual(fit.child, 3)
        self.assertEqual(fit.parent, 5)
        self.assertEqual(matched["child"]["fit_source"], "configured_fallback")

    def test_analytical_estimates_incomplete_groups_and_negative_parent_variance(self):
        rows = [repeat_row("a", "same", "q1", "common", 10, "a1"),
                repeat_row("a", "same", "q1", "repeat", 12, "a2"),
                repeat_row("a", "same", "q1", "repeat", 14, "a3"),
                repeat_row("b", "same", "q1", "common", 12, "b1"),
                repeat_row("a", "same", "q2", "common", 50, "a4"),
                repeat_row("b", "same", "q3", "repeat", 20, "b2"),
                repeat_row("c", "other", "q4", "common", 7, "c1"),
                repeat_row("d", "other", "q5", "common", 8, "d1"),
                repeat_row("e", "new", "q6", "extra", 4, "e1"),
                repeat_row("e", "new", "q6", "repeat", 6, "e2")]
        policy = VariancePolicy("shrink", Variances(1, 3), 0, 0, 1, 1)
        variances, estimate = fit_variances(rows, policy)
        # The 3-execution group yields 4 with df=2; the pair yields 2 with df=1.
        self.assertAlmostEqual(variances.child, 10/3)
        self.assertEqual(estimate["child"]["df"], 3)
        self.assertEqual(estimate["child"]["groups"], 2)
        self.assertEqual(estimate["child"]["incomplete_repeat_groups"], 1)
        self.assertEqual(estimate["parent"]["replicated_p_without_common_q"], ["other"])
        self.assertAlmostEqual(estimate["parent"]["raw_pp2"], -(10/3) * (1/3 + 1)/2)
        self.assertEqual(variances.parent, 0)
        self.assertEqual(fit_variances(rows, VariancePolicy("fixed", Variances(1, 3)))[0], Variances(1, 3))

    def test_replication_estimators_with_controlled_scatter(self):
        rng = np.random.default_rng(33)
        rows = []
        for i in range(200):
            for m in range(2):
                parent = f"{i}-{m}"
                shift = rng.normal(0, np.sqrt(.245))
                for qid, base in (("q1", 10), ("q2", 30), ("q3", 40)):
                    for r, kind in enumerate(("common", "repeat")):
                        rows.append(repeat_row(parent, str(i), qid, kind,
                                               shift + base + rng.normal(0, np.sqrt(.538)), f"{parent}-{qid}-{r}"))
        _, stats = fit_variances(rows, VariancePolicy("shrink", child_prior_df=0, parent_prior_df=0))
        self.assertAlmostEqual(stats["child"]["raw_pp2"], .538, delta=.055)
        self.assertAlmostEqual(stats["parent"]["raw_pp2"], .245, delta=.065)

    def test_group_disjointness_and_no_leakage_from_held_out_scores_or_features(self):
        rows = synthetic_snapshot()["observations"][:160]
        dataset = ObservationSet(rows, [], {}, {})
        for scheme in ("p_id", "parent_attempt_id", "q_id"):
            folds = grouped_folds(rows, scheme, folds=3, seed=76)
            self.assertEqual(sorted(np.concatenate([test for _, test, _ in folds]).tolist()), list(range(len(rows))))
            for train, test, groups in folds:
                self.assertEqual(set(groups), {rows[i][scheme] for i in test})
                self.assertFalse({rows[i][scheme] for i in train} & set(groups))
            train, test, _ = folds[0]
            modified = copy.deepcopy(dataset)
            for i in test:
                modified.rows[i]["scores_pp"]["overall"] += 30
                modified.rows[i]["q"] = [0, 0, 0, 0, 0, 1]
            opts = {"model": "joint", "prior": Prior(), "policy": VariancePolicy()}
            fit, _, estimates = fit_fold(dataset, train, **opts)
            refit, _, estimates_new = fit_fold(modified, train, **opts)
            self.assertEqual(fit.model_id, refit.model_id)
            self.assertEqual(estimates, estimates_new)
            np.testing.assert_array_equal(fit.feature_scale, refit.feature_scale)
            self.assertEqual(fit.parents, refit.parents)
            predictions = grouped_predictions(fit, dataset, test, include_conditional=True)
            known = [r for r in predictions if r["known_parent_mean_pp"] is not None]
            if scheme == "q_id":
                self.assertTrue(known)
                for row in known:
                    group = dataset.groups[row["row"]]
                    self.assertEqual(fit.parents[group]["n"], int(np.sum(dataset.groups[train] == group)))
            else:
                self.assertFalse(known)

    def test_grouped_comparison_with_insufficient_partial_design(self):
        rows = synthetic_snapshot()["observations"][:1]
        report, _ = cross_validate(ObservationSet(rows, [], {}, {}), settings=ValidationSettings(folds=2))
        self.assertIsNone(report["selected"])
        self.assertTrue(all(v["status"] == "insufficient_distinct_groups" for v in report["schemes"].values()))
        self.assertEqual(len(report["comparisons"]), 6)


class ObservationIngestion(unittest.TestCase):
    def load(self, snapshot, **kw):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.json"
            path.write_text(json.dumps(snapshot))
            return load_observations(path, **kw)

    def test_partial_smoke_failed_incompatible_mixtures_and_pruned_payload(self):
        snapshot = synthetic_snapshot()
        selected = snapshot["observations"][:7]
        snapshot["observations"] = selected
        selected[0]["checkpoint_payload_retained"] = False
        selected[0]["checkpoint_retention"] = {"sft": {"status": "deleted"}}
        selected[1]["q"] = [float("nan"), 0, 0, 0, 0, 1]
        selected[2]["data_id"] = "wrong-data"
        selected[3]["recipe_id"] = "wrong-recipe"
        selected[4]["parent_checkpoint"]["tag"] = "different-parent"
        selected[5]["scores_pp"]["overall"] = float("inf")
        snapshot["reduced_pilot_observations"] = [selected.pop()]
        snapshot["exclusions"] = [{"attempt_id": "failed", "reasons": ["evaluation_incomplete"]}]
        decoded = self.load(snapshot, data_id="synthetic-stage1")
        self.assertEqual(len(decoded.rows), 1)
        self.assertIs(decoded.rows[0]["checkpoint_payload_retained"], False)
        self.assertEqual(len(decoded.exclusions), 7)
        self.assertEqual(decoded.p.shape, (1, 3))
        with self.assertRaisesRegex(ValueError, "data identities"):
            self.load(snapshot)
        snapshot["campaign_id"] += "_smoke"
        with self.assertRaisesRegex(ValueError, "production"):
            self.load(snapshot)

    def test_intentional_repeats_recovery_and_duplicate_weights(self):
        snap = synthetic_snapshot()
        repeated = next(r for r in snap["observations"] if r["kind"] == "repeat")
        original = next(r for r in snap["observations"] if r["logical_experiment_id"] == repeated["repeat_of"])
        retry = copy.deepcopy(repeated)
        retry["scoring_attempt_id"] = attempt_id(snap["campaign_id"], retry["logical_experiment_id"], 2)
        attempt = next(a for a in snap["attempts"] if a["attempt_id"] == repeated["attempt_id"])
        snap["attempts"].append({**attempt, "phase": "eval", "attempt_id": retry["scoring_attempt_id"]})
        attempt.update(slurm_state="FAILED", runner_status="failed")
        snap["observations"] = [original, repeated, retry, copy.deepcopy(retry)]
        data = self.load(snap)
        self.assertEqual(len(data.rows), 2)
        self.assertEqual(len(data.exclusions), 2)
        self.assertEqual(next(r for r in data.rows if r["kind"] == "repeat")["scoring_attempt_id"], retry["scoring_attempt_id"])
        self.assertEqual(fit_variances(data.rows)[1]["child"]["df"], 1)

    def test_adaptive_observation_with_and_without_correctly_linked_repeat(self):
        snap = synthetic_snapshot()
        repeated = next(r for r in snap["observations"] if r["kind"] == "repeat")
        original = next(r for r in snap["observations"] if r["logical_experiment_id"] == repeated["repeat_of"])
        old = repeated["attempt_id"]
        repeated["logical_experiment_id"] = "adaptive-repeat"
        new = attempt_id(snap["campaign_id"], "adaptive-repeat", 1)
        repeated.update(attempt_id=new, scoring_attempt_id=new, batch_id="round-1", round=1, stage=2)
        repeated["compute_ledger"]["stages"][1]["model_tag"] = new
        attempt = next(row for row in snap["attempts"] if row["attempt_id"] == old)
        attempt.update(attempt_id=new, training_attempt_id=new, logical_id="adaptive-repeat")
        snap["observations"] = [original, repeated]
        self.assertEqual(len(self.load(snap).rows), 2)
        repeated["repeat_of"] = "wrong-original"
        self.assertEqual([r["attempt_id"] for r in self.load(snap).rows], [original["attempt_id"]])
        repeated["repeat_of"] = original["logical_experiment_id"]
        original["kind"] = "extra"
        data = self.load(snap)
        self.assertEqual(len(data.rows), 1)
        self.assertEqual(data.rows[0]["attempt_id"], new)  # Partial original remains recoverable from the manifest.

    def test_conflicting_physical_parent_data_excludes_affected_rows(self):
        snap = synthetic_snapshot()
        snap["observations"] = snap["observations"][:2]
        snap["observations"][1]["parent_checkpoint"]["metadata_sha256"] = "a"*64
        data = self.load(snap)
        self.assertEqual(data.rows, [])
        self.assertTrue(all("Conflicting physical parent" in item["reason"] for item in data.exclusions))

    def test_consumes_actual_task_b_export_with_frozen_builds(self):
        from test_mixture_campaign import CampaignTests
        from mixture_optimization.campaign_results import observations
        from mixture_optimization.design import digest
        from scripts.experiment_checkpoints import read_json, load_completed
        from scripts.run_experiment import write_json

        fixture = CampaignTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        campaign = fixture.campaign
        campaign.state["recipe_id"] = digest(campaign.manifest["recipe"])
        parent, = fixture.start([fixture.parent])
        fixture.complete(parent)
        child, = fixture.start(fixture.children[:1])
        run = fixture.complete(child)
        result = read_json(run / "results.json")
        ref = campaign.attempt_config(child)["checkpoint"]
        checkpoint = load_completed(fixture.base, ref, campaign.state["freeze"]["tokenizer"], 8)
        result["parent"] = checkpoint.reference(parent["attempt_id"])
        result["checkpoint_retention"]["sft"]["status"] = "deleted"
        write_json(run / "results.json", result)
        for weight in (fixture.base / "chatsft_checkpoints" / child["attempt_id"]).glob("*.pt"):
            weight.unlink()
        export = fixture.path / "observations.json"
        write_json(export, observations(campaign))
        decoded = load_observations(export, campaign_state=campaign.state_path)
        self.assertEqual(len(decoded.rows), 1)
        self.assertEqual(decoded.rows[0]["attempt_id"], child["attempt_id"])
        self.assertIs(decoded.rows[0]["checkpoint_payload_retained"], False)

    def test_filtered_export_with_registered_extension_and_exact_aliases(self):
        from test_mixture_campaign import CampaignTests, FILTERED, FILTERED_SETTINGS
        from mixture_optimization.campaign_results import observations
        from scripts.experiment_checkpoints import load_completed
        from scripts.run_experiment import write_json

        fixture = CampaignTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        frozen = copy.deepcopy(fixture.campaign.state["freeze"])
        campaign = initialize(fixture.root / "filtered", FILTERED, FILTERED_SETTINGS,
                              manifest_sha256=sha256(FILTERED))
        aliases = campaign.settings["pretraining_aliases"]
        frozen.update(data_id="filtered-data", pretrain={alias: alias for alias in aliases.values()})
        campaign.state["freeze"] = frozen
        campaign.save()
        fixture.campaign, fixture.path = campaign, campaign.path
        fixture.parent, *fixture.children = campaign.selection("production-pilot")
        parent, = fixture.start([fixture.parent])
        fixture.complete(parent)
        child_id = fixture.children[0]
        child_row = campaign.children[child_id]
        extra = {**child_row, "experiment_id": "filtered-extension-child", "kind": "repeat",
                 "repeat_of": child_id, "repetition_index": 2, "tranche": "optional"}
        batch = {"schema_version": 1, "campaign_id": campaign.state["campaign_id"],
                 "base_design_id": campaign.state["base_design_id"], "recipe_id": campaign.state["recipe_id"],
                 "data_id": frozen["data_id"], "batch_id": "verified-extension", "round": 1,
                 "parents": [], "sft_mixtures": [], "children": [extra]}
        batch_path = fixture.root / "extension.json"
        write_json(batch_path, batch)
        campaign = fixture.campaign = append_batch(campaign, batch_path)
        for logical in (child_id, extra["experiment_id"]):
            child, = fixture.start([logical])
            run = fixture.complete(child)
            result = read_json(run / "results.json")
            ref = campaign.attempt_config(child)["checkpoint"]
            original = load_completed(fixture.base, ref, frozen["tokenizer"], 8)
            result["parent"] = original.reference(parent["attempt_id"])
            result["pretrain_exposure"] = {"sources": {aliases["fineweb"]: {"actual_input_proportion": .27}}}
            write_json(run / "results.json", result)

        export = fixture.path / "observations.json"
        snapshot = observations(campaign)
        write_json(export, snapshot)
        decoded = load_observations(export, campaign_state=campaign.state_path, manifest_path=FILTERED)
        self.assertEqual(len(decoded.rows), 2)
        self.assertEqual({row["stage"] for row in decoded.rows}, {1, 2})
        self.assertEqual(fit_variances(decoded.rows)[1]["child"]["df"], 1)
        self.assertEqual(decoded.identity["pretraining_scheduling_mode"], "capped_crop_compensated")
        self.assertEqual(decoded.identity["pretraining_aliases"], aliases)
        np.testing.assert_array_equal(decoded.p, [campaign.parents[fixture.parent]["p"]] * 2)
        diagnostics = exposures(decoded.rows, decoded.identity["source_order"], aliases)
        value = diagnostics["pretrain_exposure/actual_input_proportion/fineweb"]
        self.assertEqual(value["realized_minus_requested_pp"]["n"], 2)
        self.assertAlmostEqual(value["realized_minus_requested_pp"]["mean"], 100 * (.27 - decoded.p[0, 0]))

        for key in ("tokenizer_fingerprints", "benchmark_settings"):
            altered = copy.deepcopy(snapshot)
            if key == "tokenizer_fingerprints":
                altered["observations"][0][key]["tokenizer.pkl"] = "incompatible"
            else:
                altered["observations"][0][key]["suite_fingerprints"]["math_val.jsonl"] = "incompatible"
            self.assertEqual(len(self.load(altered, campaign_state=campaign.state_path).rows), 1)
        altered = copy.deepcopy(snapshot)
        aliases_in_ledger = altered["observations"][0]["compute_ledger"]["stages"][0]["data"]["pretrain"]
        aliases_in_ledger[aliases["fineweb"]] = "wrong-build"
        self.assertEqual(len(self.load(altered, campaign_state=campaign.state_path).rows), 1)
        altered["campaign_id"] = "joint_mixture"
        with self.assertRaisesRegex(ValueError, "production campaign"):
            self.load(altered, campaign_state=campaign.state_path)
        with self.assertRaisesRegex(ValueError, "require --campaign-state"):
            self.load(snapshot, manifest_path=FILTERED)


if __name__ == "__main__":
    unittest.main()
