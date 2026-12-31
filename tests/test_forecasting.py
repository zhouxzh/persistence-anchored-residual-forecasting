import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from forecasting.change_mechanisms import (
    parent_paths,
    direction,
    paired_trend,
    training_sample,
    INFORMATION,
    DESIGNS,
)
from forecasting.risk_experiments import (
    known_risk,
    covariance_check,
    design_parameters,
    discrete_risk,
    binary_mmse,
)
from forecasting.mixture_bayes_risk import references
from forecasting.learning_experiments import tasks
from forecasting.residual_models import fit, inputs, MODELS
from forecasting.records import read, complete, record, sha
from forecasting.inference import holm, stats


class ScientificTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(132)
        self.parent = parent_paths(self.rng, 72)
        self.sign = direction(self.rng, 72)

    def test_shared_future_and_origin(self):
        x, y = paired_trend(self.parent, self.sign, 0.5, 12)
        z, w = paired_trend(self.parent, self.sign, 0.5, 48)
        np.testing.assert_array_equal(y, w)
        np.testing.assert_allclose((z - x)[:, -1:], 18 * self.sign)
        x0, _ = paired_trend(self.parent, self.sign, 0.5, 0)
        np.testing.assert_array_equal(x0, self.parent[:, :384])

    def test_history_permissions(self):
        x, _ = paired_trend(self.parent, self.sign, 0.5, 12)
        moved = x + self.rng.uniform(-18, 18, (len(x), 1))
        self.assertFalse(np.allclose(inputs(x, "levels"), inputs(moved, "levels")))
        np.testing.assert_allclose(
            inputs(x, "differences"), inputs(moved, "differences"), atol=1e-12
        )
        left = references(x, "differences", 0.5, 12)
        right = references(moved, "differences", 0.5, 12)
        self.assertEqual(set(left), set(INFORMATION))
        for k in left:
            np.testing.assert_allclose(left[k], right[k], atol=1e-9)

    def test_direction_symmetry_and_quadrature(self):
        x, _ = paired_trend(self.parent, self.sign, 0.025, 12)
        for rep in ["levels", "differences"]:
            left = references(x, rep, 0.025, 12, 256)
            right = references(-x, rep, 0.025, 12, 512)
            for k in left:
                np.testing.assert_allclose(left[k], -right[k], atol=1e-7)

    def test_covariance_and_anchors(self):
        for (left, right, anchors), wanted in zip(
            DESIGNS.values(), [[-1, 1, -1], [1, -1, 1], [-1, 1]]
        ):
            for side in (left, right):
                np.testing.assert_allclose(
                    design_parameters(*side), covariance_check(*side), rtol=1e-10
                )
            for a, s in zip(anchors, wanted):
                self.assertGreater(
                    (known_risk(a, *left) - known_risk(a, *right)) * s, 0
                )
        self.assertLess(
            known_risk(0.5, "levels", 12) - known_risk(0.5, "differences", 48), -0.01170
        )

    def test_rare_direction_errors(self):
        from forecasting.risk_experiments import boundary_risk

        rng = np.random.default_rng(183127)
        background = parent_paths(rng, 4096)
        sign = direction(rng, 4096)
        a = 0.29788994023613713
        for rep, d in [("levels", 12), ("differences", 48)]:
            samples = boundary_risk(background, sign, a, rep, d)
            self.assertLess(abs(samples.mean() - known_risk(a, rep, d)), 0.0015)

    def test_translated_binary_channel(self):
        for radius in (0.25, 1.5):
            support = np.array([20 - radius, 20 + radius])
            for k in (1, 4):
                risk, _ = discrete_risk(support[0], support, np.array([0.5, 0.5]), k)
                self.assertAlmostEqual(
                    risk, radius**2 * binary_mmse(k * radius**2), places=10
                )

    def test_fit_count_and_no_leakage(self):
        panel = tasks(25, False)
        self.assertEqual(len(panel), 33)
        self.assertEqual(len(tasks(25, True)), 4)
        for _, info, a, d in panel:
            self.assertEqual(a is not None, info in ["known_grid", "unknown_exposure"])
            self.assertEqual(d is not None, info in ["known_grid", "unknown_amplitude"])
            _, _, metadata = training_sample(self.rng, 64, info, a, d)
            self.assertEqual(metadata is not None, info == "shared_grid")

    def test_holm_and_degenerate_blocks(self):
        np.testing.assert_allclose(holm([0.02, 0.01, 0.8]), [0.04, 0.03, 0.8])
        self.assertEqual(stats(np.ones(10))["p_positive"], 1.0)

    def test_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            output = d / "sample"
            output.write_text("start")
            record(d / "manifest.json", dict(files={"sample": sha(output)}))
            self.assertTrue(complete(d))
            output.write_text("changed")
            with self.assertRaises(ValueError):
                complete(d)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_resume_all_neural_models(self):
        cfg = read(Path("tests/smoke.json"))
        tr = training_sample(self.rng, 256, "shared_grid")
        va = training_sample(self.rng, 128, "shared_grid")
        for model in MODELS[1:]:
            with tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / "state"

                def train(n, restore):
                    return fit(
                        model,
                        "differences",
                        tr,
                        va,
                        dict(cfg, epochs=n),
                        887,
                        lambda: (
                            torch.load(checkpoint, weights_only=True)
                            if restore
                            else None
                        ),
                        lambda state: torch.save(state, checkpoint),
                        lambda: None,
                    )

                first, _ = train(2, False)
                train(1, False)
                second, _ = train(2, True)
                np.testing.assert_allclose(
                    first(va[0], va[2]), second(va[0], va[2]), atol=2e-4, rtol=2e-4
                )


if __name__ == "__main__":
    unittest.main()
