"""Mathematical, numerical, no-leakage and archived-calibration tests."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch

from experiments.robust_gar.pollution import hash_file
from experiments.robust_gar.robust_gar import RobustGARLoss, gar_components, gar_objectives, rdiff_loss
from experiments.robust_gar.phase2b_scale_gar.calibrate import (
    HERE, ROOT, calibrate_on_training_arrays, fixed_training_batches,
    gamma_from_batches, model_from_seed,
)
from experiments.robust_gar.phase2b_scale_gar.scale_gar import ScaleGARLoss, scale_components


class ScaleGARTests(unittest.TestCase):
    def test_gamma_uses_sample_weighted_ratio_not_median_of_batch_ratios(self):
        record = gamma_from_batches([(2, 4.0, 2.0), (8, 1.0, 0.75)])
        self.assertAlmostEqual(record["gamma"], 10.0 / 16.0)
        self.assertEqual(record["calibration_sample_count"], 10)
        self.assertAlmostEqual(record["gamma"] * record["weighted_original_sum"],
                               record["weighted_huber_sum"])
        self.assertFalse(record["zero_zero_fallback_triggered"])

    def test_zero_and_invalid_gamma_boundary_rules(self):
        fallback = gamma_from_batches([(2, 0.0, 0.0), (3, 0.0, 0.0)])
        self.assertEqual(fallback["gamma"], 1.0)
        self.assertTrue(fallback["zero_zero_fallback_triggered"])
        for batch in ([(2, 0.0, 1.0)], [(2, 1.0, 0.0)],
                      [(2, float("nan"), 1.0)], [(0, 1.0, 0.5)],
                      [(2, 1.0, 1.5)], []):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                gamma_from_batches(batch)
        for gamma in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(gamma=gamma), self.assertRaises(ValueError):
                ScaleGARLoss(gamma)
        with self.assertRaises(ValueError):
            ScaleGARLoss(0.8, alpha=0.5)

    def test_gamma_one_matches_existing_exp004_gar_components_value_gradient(self):
        p1 = torch.tensor([[0.8], [2.1], [3.7], [4.1], [3.0], [8.0]],
                          dtype=torch.float64, requires_grad=True)
        p2 = p1.detach().clone().requires_grad_(True)
        y = torch.tensor([[1.0], [2.0], [3.0], [4.0], [2.0], [5.0]], dtype=torch.float64)
        c1, _ = gar_components(p1, y, "GAR")
        c2 = scale_components(p2, y, 1.0)
        torch.testing.assert_close(c1, c2, rtol=0, atol=0)
        a = RobustGARLoss("GAR")(p1, y)
        b = ScaleGARLoss(1.0)(p2, y)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(a, p1)[0],
                                   torch.autograd.grad(b, p2)[0], rtol=0, atol=0)

    def test_scaled_rdiff_retains_quadratic_gradient_and_other_components(self):
        p = torch.tensor([[1.2], [1.8], [2.9], [4.4], [7.0]],
                         dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=torch.float64)
        gamma = 0.7
        original, _ = gar_components(p, y, "GAR")
        components = scale_components(p, y, gamma)
        torch.testing.assert_close(components[:2], original[:2], rtol=0, atol=0)
        residual = p - y
        expected_rdiff = gamma * 0.5 * ((residual-residual.mean())**2).mean() + 1e-7
        torch.testing.assert_close(components[2], expected_rdiff, rtol=1e-14, atol=1e-14)
        gradient = torch.autograd.grad(components[2], p)[0]
        expected_gradient = gamma * (residual.detach()-residual.detach().mean()) / len(p)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-13, atol=1e-13)

    def test_complete_aggregation_and_backward_are_finite(self):
        p = torch.tensor([[1.1], [2.4], [2.8], [5.0], [15.0]],
                         dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=torch.float64)
        loss, info = ScaleGARLoss(0.72)(p, y, return_info=True)
        components = scale_components(p, y, 0.72)
        expected_scaled, expected_full = gar_objectives(components, 0.2)
        torch.testing.assert_close(loss, expected_scaled, rtol=0, atol=0)
        self.assertAlmostEqual(info["full_kl_loss"], float(expected_full), places=12)
        self.assertAlmostEqual(sum(info["kl_weights"].values()), 1.0, places=12)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_clean_train_only_calibration_ignores_changed_val_test_labels(self):
        rng = np.random.RandomState(7)
        x = rng.randn(640, 11).astype(np.float32)
        y = rng.randn(640).astype(np.float32)
        train = np.arange(512)
        outside = np.arange(512, 640)
        y_changed = y.copy()
        y_changed[outside] = 1e8
        positions = fixed_training_batches(len(train))
        model, _ = model_from_seed(11)
        a = calibrate_on_training_arrays(x[train], y[train], positions, model, delta=1.5)
        b = calibrate_on_training_arrays(x[train], y_changed[train], positions, model, delta=1.5)
        self.assertEqual(a["gamma"], b["gamma"])
        self.assertEqual(a["weighted_original_sum"], b["weighted_original_sum"])
        self.assertEqual(a["weighted_huber_sum"], b["weighted_huber_sum"])

    def test_initial_matching_does_not_imply_later_matching(self):
        first = torch.tensor([-3.0, -0.1, 0.2, 0.3], dtype=torch.float64)
        later = torch.tensor([-20.0, -0.1, 0.2, 0.3], dtype=torch.float64)
        q0, _ = rdiff_loss(first, "GAR")
        h0, _ = rdiff_loss(first, "H-GAR", 1.0)
        gamma = float(h0 / q0)
        self.assertAlmostEqual(gamma * float(q0), float(h0), places=12)
        q1, _ = rdiff_loss(later, "GAR")
        h1, _ = rdiff_loss(later, "H-GAR", 1.0)
        self.assertGreater(abs(gamma * float(q1) - float(h1)), 1.0)


if __name__ == "__main__":
    unittest.main()
