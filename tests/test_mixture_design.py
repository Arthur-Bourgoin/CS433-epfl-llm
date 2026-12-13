"""CPU checks for Stage 1 sampling, features, assignments and serialization."""
from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mixture_optimization.campaign import DEFAULT_MANIFEST, DESIGN_SHA256, runner_config
from mixture_optimization.design import P_SOURCES, Q_SOURCES, ROOT, build_design, design_analysis, digest, reference_recipe
from mixture_optimization.features import feature_matrix, scaled_features, svd_diagnostics
from mixture_optimization.reporting import coverage
from mixture_optimization.sampling import (Maximin, candidate_pool, lattice, lattice_id, repetition_point,
                                           select_strata, simplex, simplex_key)
from scripts import generate_mixture_design
from scripts.experiment_checkpoints import sha256


CONFIG = json.loads((ROOT / "configs/mixtures/stage1.json").read_text())
RECIPE = {
    "seed": 42, "pretraining": {"planned_tokens": 3798990848, "planned_flops": 2939855997084106752},
    "sft": {"planned_tokens": 77594624, "candidate_pool_target_tokens": 85437440,
            "planned_flops": 60046741314994176},
}
MASSES = {"pretraining": {s: {"content_tokens": None} for s in P_SOURCES},
          "sft": {s: {"content_tokens": 71360 if s == "mbpp" else 1260993} for s in Q_SOURCES}}


def small_config():
    config = copy.deepcopy(CONFIG)
    config.update(pretraining_resolution=2, pretraining_repetition_points=[[.5, .5, 0]],
                  common_count=3, extra_per_parent=2, mandatory_extra_per_parent=1,
                  common_strata=[], extra_strata=[], repeat_common_anchors=["balanced"])
    config["anchors"] = config["anchors"][:1]
    config["sampling"].update(draws_per_alpha=50, face_draws_per_support=1, draws_per_level_per_alpha=2)
    return config


class SamplingTests(unittest.TestCase):
    def test_exact_grid_nesting_and_repetition(self):
        grids = [{lattice_id(point) for point in lattice(m)} for m in (5, 10, 20)]
        self.assertEqual(list(map(len, grids)), [21, 66, 231])
        self.assertTrue(grids[0] < grids[1] < grids[2])
        self.assertEqual(len(grids[1] - grids[0]), 45)
        for m in (5, 10, 20):
            self.assertEqual(lattice_id(repetition_point((.6, .2, .2), m)), "p-3-1-1")
        self.assertEqual(repetition_point(("1/3", "1/3", "1/3"), 3), (1, 1, 1))
        with self.assertRaisesRegex(ValueError, "off the"):
            repetition_point((.55, .25, .20), 5)
        with self.assertRaises(ValueError):
            lattice(0)

    def test_validation_and_numerical_identity(self):
        self.assertEqual(simplex_key((.1 + .2, .7, 0.)), simplex_key((.3, .7, 0.)))
        small = simplex([1., 1e-14, 0.], 3)
        self.assertEqual(small[1:], (1e-14, 0.))
        self.assertNotEqual(simplex_key(small), simplex_key((1., 0., 0.)))
        for invalid in ([.3, .2, .1], [-.1, .2, .9], [True, 0, 0], [1, np.nan, 0], [np.inf, 0, 0]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                simplex(invalid, 3)

    def test_dirichlet_faces_fixed_levels_and_anchors(self):
        config = {"alphas": [.3, 1, 3], "draws_per_alpha": 5, "face_draws_per_support": 2,
                  "draws_per_level_per_alpha": 3, "fixed_levels": {"gsm8k": [0., .001, 1e-14]}}
        anchor = (1/6,) * 6
        points, counts = candidate_pool(Q_SOURCES, [anchor, list(anchor)], config, np.random.default_rng(7))
        other, _ = candidate_pool(Q_SOURCES, [anchor], config, np.random.default_rng(7))
        np.testing.assert_array_equal(points, other)
        np.testing.assert_allclose(points.sum(axis=1), 1)
        self.assertTrue(np.all(np.isfinite(points) & (points >= 0)))
        self.assertEqual([counts[f"dirichlet_{a:g}"] for a in config["alphas"]], [5, 5, 5])
        self.assertEqual(np.count_nonzero((points == 1).any(axis=1)), 6)
        for support_size in range(1, 6):
            self.assertTrue(((points > 0).sum(axis=1) == support_size).any())
        for level in (.001, 1e-14):
            self.assertEqual(np.count_nonzero(points[:, 0] == level), 9)

    def test_greedy_ties_and_restricted_selection(self):
        points = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [.5, .5, 0.], [.1, .1, .8]])
        selector = Maximin(points)
        selector.add(0)
        self.assertEqual(selector.choose(np.ones(5, dtype=bool)), 1)
        chosen = select_strata(selector, ("a", "b", "c"), [
            {"name": "zero_c", "source": "c", "levels": [0.], "count": 1}
        ], 2)
        self.assertEqual(chosen, [(3, "zero_c@0"), (2, "unrestricted")])
        distances = ((points - points[[0, 1, 2, 3], None]) ** 2).sum(axis=2)
        np.testing.assert_allclose(selector.nearest, distances.min(axis=0))
        with self.assertRaisesRegex(ValueError, "Insufficient unique"):
            select_strata(selector, ("a", "b", "c"), [], 2)


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = build_design(CONFIG, RECIPE, MASSES)

    def test_scheduler_selection_preserves_accepted_recipe_and_changes_new_identity(self):
        accepted = json.loads(DEFAULT_MANIFEST.read_text())
        historical = reference_recipe(CONFIG["reference_config"])
        self.assertEqual(sha256(DEFAULT_MANIFEST), DESIGN_SHA256)
        self.assertEqual(historical, accepted["recipe"])
        self.assertNotIn("scheduling_mode", historical["pretraining"])

        settings = json.loads((ROOT / "configs/mixtures/stage1_campaign.json").read_text())
        config = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            design_path = root / "design.json"
            design_path.write_text(json.dumps(config))
            fresh_output = root / "stage1_capped"
            with patch.object(generate_mixture_design, "STAGE1_ARCHIVE", root / "stage1"), \
                    patch.object(generate_mixture_design, "source_masses", return_value=MASSES), \
                    patch("sys.argv", ["generate_mixture_design", "--config", str(design_path), "--no-plots"]):
                generate_mixture_design.main()
            new = json.loads((fresh_output / "manifest.json").read_text())
            recipe = new["recipe"]
            self.assertEqual(recipe["pretraining"]["scheduling_mode"], "capped_crop_compensated")
            old = build_design(config, historical, MASSES)
            self.assertNotEqual(new["design_id"], old["design_id"])
            self.assertNotEqual(digest(recipe), digest(historical))
            parent = runner_config(recipe, settings, new["parents"][0], "pretrain", "parent")
            self.assertEqual(parent["pretraining"]["scheduling_mode"], "capped_crop_compensated")
            old_parent = runner_config(historical, settings, old["parents"][0], "pretrain", "parent")
            self.assertNotIn("scheduling_mode", old_parent["pretraining"])

            source = json.loads((ROOT / config["reference_config"]).read_text())
            for mode in ("fetched", "crop_compensated"):
                source["pretraining"]["scheduling_mode"] = mode
                path = root / "reference.json"
                path.write_text(json.dumps(source))
                override = reference_recipe(str(path), default_scheduling_mode="capped_crop_compensated")
                self.assertEqual(override["pretraining"]["scheduling_mode"], mode)

    def test_counts_and_assignment(self):
        result = self.manifest
        parents, mixtures, children = (result[k] for k in ("parents", "sft_mixtures", "children"))
        self.assertEqual((len({p["p_id"] for p in parents}), len(parents)), (21, 24))
        self.assertEqual(sum(p["repeat_of"] is not None for p in parents), 3)
        parent_ids = {row["parent_id"]: row for row in parents}
        for row in parents:
            if row["repeat_of"]:
                self.assertEqual(row["p_id"], parent_ids[row["repeat_of"]]["p_id"])
                self.assertNotEqual(row["parent_id"], row["repeat_of"])
        self.assertEqual(Counter(row["kind"] for row in mixtures), {"common": 20, "extra": 240})
        self.assertEqual(len({row["q_id"] for row in mixtures}), 260)
        self.assertEqual(Counter(row["kind"] for row in children), {"common": 480, "extra": 240, "repeat": 48})
        self.assertEqual(Counter(row["tranche"] for row in children), {"mandatory": 648, "optional": 120})
        self.assertEqual(len({row["q_id"] for row in children if row["kind"] == "extra"}), 240)
        by_id = {row["experiment_id"]: row for row in children}
        self.assertEqual(len(by_id), 768)
        for parent in parent_ids:
            local = [row for row in children if row["parent_id"] == parent]
            self.assertEqual(Counter(row["kind"] for row in local), {"common": 20, "extra": 10, "repeat": 2})
            self.assertEqual(sum(row["tranche"] == "mandatory" for row in local), 27)
            self.assertEqual(len({row["q_id"] for row in local if row["kind"] != "repeat"}), 30)
            for repeat in (row for row in local if row["kind"] == "repeat"):
                original = by_id[repeat["repeat_of"]]
                self.assertEqual(original["kind"], "common")
                self.assertEqual((repeat["parent_id"], repeat["q_id"], repeat["q"]),
                                 (original["parent_id"], original["q_id"], original["q"]))

    def test_coverage_and_rank(self):
        analyses = design_analysis(self.manifest)
        matrices = analyses["matrices"]
        self.assertEqual([matrices["common_only"][m]["raw"]["rank"] for m in ("linear", "separable", "joint")],
                         [8, 25, 35])
        self.assertEqual(matrices["mandatory"]["joint"]["scaled"]["rank"], 36)
        self.assertEqual(matrices["full"]["joint"]["scaled"]["rank"], 36)
        self.assertTrue(all(row["rank"] == 36 for row in analyses["mandatory_parent_dropout"].values()))
        self.assertEqual(matrices["mandatory"]["joint"]["scaled"]["shape"], [648, 36])
        report = coverage(self.manifest)
        self.assertEqual(report["all"]["vertices"], 6)
        for source in ("gsm8k", "mbpp"):
            for level in ("0.001", "0.005", "0.01", "0.02"):
                self.assertGreaterEqual(report["common"]["sources"][source]["fixed_level_counts"][level], 1)
                self.assertGreaterEqual(report["extra"]["sources"][source]["fixed_level_counts"][level], 4)
        one_percent = next(row for row in self.manifest["sft_mixtures"] if row["q"][3] == .01)
        self.assertAlmostEqual(one_percent["exposure"]["mbpp"]["nominal_equivalent_passes"], 10.8736861, places=5)

    def test_fixed_seed_round_trip_and_refinement(self):
        config = small_config()
        original = build_design(config, RECIPE, MASSES)
        self.assertEqual(original, build_design(config, RECIPE, MASSES))
        self.assertEqual(original, json.loads(json.dumps(original, allow_nan=False)))
        refined = copy.deepcopy(config)
        refined["pretraining_resolution"] = 4
        new = build_design(refined, RECIPE, MASSES)
        self.assertTrue({row["parent_id"] for row in original["parents"]}
                        < {row["parent_id"] for row in new["parents"]})
        self.assertTrue({row["experiment_id"] for row in original["children"] if row["kind"] == "common"}
                        < {row["experiment_id"] for row in new["children"] if row["kind"] == "common"})
        self.assertNotEqual(new["design_id"], original["design_id"])
        config["design_seed"] += 1
        self.assertNotEqual(build_design(config, RECIPE, MASSES)["design_id"], original["design_id"])

    def test_invalid_configs_and_exhaustion(self):
        for updates, message in (
            ({"common_count": 0}, "common_count"),
            ({"mandatory_extra_per_parent": 3}, "mandatory_extra"),
            ({"repeat_common_anchors": ["unknown"]}, "Repeat anchors"),
            ({"anchors": [{"name": "bad", "q": [-1, 2, 0, 0, 0, 0]}]}, "Invalid simplex"),
            ({"extra_strata": [{"name": "impossible", "minimum_component": 1, "count": 1}]}, "Insufficient unique"),
            ({"extra_strata": [{"name": "overbooked", "count": 99}]}, "quotas exceed"),
        ):
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, message):
                build_design(dict(small_config(), **updates), RECIPE, MASSES)


class FeatureTests(unittest.TestCase):
    def test_counts_order_and_values(self):
        p = [[.2, .3, .5]]
        q = [[.1, .2, .3, .1, .15, .15]]
        for kind, dimension in (("linear", 8), ("separable", 26), ("joint", 36)):
            names, matrix = feature_matrix(p, q, kind)
            self.assertEqual(len(names), dimension)
            np.testing.assert_allclose(matrix[0, :8], [1, .2, .3, .1, .2, .3, .1, .15])
            self.assertAlmostEqual(matrix[0, -1], {"linear": .15, "separable": .15 ** 2, "joint": .3 * .15}[kind])
        self.assertEqual(names[8:11], ("p_fineweb*p_fineweb", "p_fineweb*p_finemath", "p_finemath*p_finemath"))
        self.assertEqual(names[-1], "p_finemath*q_magicoder_filtered")

    def test_correct_scaling_and_rank_deficiency(self):
        raw = np.array([[1., 0., 2.], [1., 1., 2.], [1., 2., 2.]])
        scaled, means, scales = scaled_features(raw)
        np.testing.assert_array_equal(scaled[:, 0], 1)
        np.testing.assert_array_equal(scaled[:, 2], 0)
        self.assertEqual(means[0], 0)
        self.assertEqual(scales[0], 1)
        self.assertEqual(svd_diagnostics(scaled)["rank"], 2)
        self.assertIsNone(svd_diagnostics(scaled)["condition_number"])


if __name__ == "__main__":
    unittest.main()
