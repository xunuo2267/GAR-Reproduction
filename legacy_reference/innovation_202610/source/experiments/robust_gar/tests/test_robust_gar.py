import importlib.util
import math
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
import torch


ROOT = Path(__file__).absolute().parents[1]
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from robust_gar import (  # noqa: E402
    ALPHA, CenterConvergenceError, RobustGARLoss, gar_components,
    gar_objectives, huber_psi, kl_weights, rdiff_loss, solve_huber_center,
)


def original_gar():
    source = PROJECT.parents[2] / "original" / "GAR" / "loss.py"
    spec = importlib.util.spec_from_file_location("frozen_gar_exp004", str(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GAR


class RobustGARMathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1004)

    def test_m_center_satisfies_huber_stationarity(self):
        residual = torch.tensor([-0.6, -0.2, 0.1, 0.4, 0.9, 13.0], dtype=torch.float64)
        result = solve_huber_center(residual, delta=0.7)
        score = float(huber_psi(residual - result.center, 0.7).mean())
        self.assertTrue(result.converged)
        self.assertLessEqual(abs(score), result.tolerance)
        self.assertLessEqual(result.optimality_residual, result.tolerance)
        self.assertGreaterEqual(result.iterations, 0)

    def test_translation_of_all_labels_shifts_center_and_preserves_rdiff(self):
        residual = torch.tensor([-0.3, 0.0, 0.1, 0.3, 11.0], dtype=torch.float64)
        original_loss, original_center = rdiff_loss(residual, "MH-GAR", 0.8)
        shift = 137.25
        shifted_loss, shifted_center = rdiff_loss(residual - shift, "MH-GAR", 0.8)
        self.assertAlmostEqual(shifted_center.center, original_center.center - shift, places=10)
        self.assertAlmostEqual(float(shifted_loss), float(original_loss), places=10)

    def test_quadratic_regime_matches_gar_value_and_gradient(self):
        values = [-0.3, 0.2, 0.1, 0.4, -0.1]
        gar_residual = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        robust_residual = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        gar_loss, _ = rdiff_loss(gar_residual, "GAR")
        robust_loss, result = rdiff_loss(robust_residual, "MH-GAR", 10.0)
        self.assertAlmostEqual(result.center, float(robust_residual.mean()), places=10)
        self.assertAlmostEqual(float(robust_loss), float(gar_loss), places=10)
        gar_grad = torch.autograd.grad(gar_loss, gar_residual)[0]
        robust_grad = torch.autograd.grad(robust_loss, robust_residual)[0]
        torch.testing.assert_close(robust_grad, gar_grad, rtol=1e-9, atol=1e-10)

    def test_extreme_outlier_moves_m_center_less_than_mean(self):
        baseline = torch.tensor([-0.2, 0.0, 0.1, 0.2], dtype=torch.float64)
        contaminated = torch.cat((baseline, torch.tensor([1000.0], dtype=torch.float64)))
        m_center = solve_huber_center(contaminated, 0.5).center
        clean_mean = float(baseline.mean())
        contaminated_mean = float(contaminated.mean())
        self.assertLess(abs(m_center - clean_mean), abs(contaminated_mean - clean_mean))

    def test_m_rdiff_gradient_matches_clipped_influence(self):
        residual = torch.tensor([-0.4, -0.2, 0.1, 0.3, 15.0],
                                dtype=torch.float64, requires_grad=True)
        loss, result = rdiff_loss(residual, "MH-GAR", 0.6)
        gradient = torch.autograd.grad(loss, residual)[0]
        expected = huber_psi(residual.detach() - result.center, 0.6) / residual.numel()
        torch.testing.assert_close(gradient, expected, rtol=1e-12, atol=1e-12)
        self.assertLessEqual(float(expected.abs().max()), 0.6 / residual.numel())

    def test_h_gar_mean_center_gradient_matches_analytic_chain_rule(self):
        residual = torch.tensor([-0.4, -0.1, 0.3, 0.7, 12.0],
                                dtype=torch.float64, requires_grad=True)
        delta = 0.6
        loss, _ = rdiff_loss(residual, "H-GAR", delta)
        observed = torch.autograd.grad(loss, residual)[0]
        psi = huber_psi(residual.detach() - residual.detach().mean(), delta)
        expected = (psi - psi.mean()) / residual.numel()
        torch.testing.assert_close(observed, expected, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(float(observed.sum()), 0.0, places=12)

    def test_constant_small_batch_and_large_values_are_finite(self):
        for values, delta in (([3.0, 3.0], 0.8), ([0.0], 0.8),
                              ([-1e12, 1e12], 1.0),
                              ([1e12, 1e12 + 3.0, 1e12 + 5.0], 0.5)):
            with self.subTest(values=values):
                residual = torch.tensor(values, dtype=torch.float64, requires_grad=True)
                loss, result = rdiff_loss(residual, "MH-GAR", delta)
                self.assertTrue(result.converged)
                self.assertTrue(math.isfinite(float(loss)))
                loss.backward()
                self.assertTrue(torch.isfinite(residual.grad).all())

    def test_original_gar_value_and_prediction_gradient_match_frozen_code(self):
        target = torch.tensor([[1.0], [2.5], [-0.5], [4.0], [3.0], [0.25]], dtype=torch.float64)
        values = [[0.8], [2.2], [0.1], [3.5], [3.4], [0.0]]
        reference_prediction = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        candidate_prediction = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        reference = original_gar()(alpha=ALPHA, version="GAR", device="cpu")
        reference_loss = reference(reference_prediction, target)
        candidate_loss = RobustGARLoss("GAR")(candidate_prediction, target)
        self.assertTrue(torch.allclose(candidate_loss, reference_loss, atol=1e-10, rtol=1e-10))
        reference_gradient = torch.autograd.grad(reference_loss, reference_prediction)[0]
        candidate_gradient = torch.autograd.grad(candidate_loss, candidate_prediction)[0]
        torch.testing.assert_close(candidate_gradient, reference_gradient, rtol=1e-9, atol=1e-10)

    def test_all_three_methods_forward_backward(self):
        target = torch.tensor([[1.0], [2.5], [3.5], [4.0], [2.0], [3.0]], dtype=torch.float64)
        prediction_values = [[0.8], [2.7], [3.0], [5.4], [2.5], [3.2]]
        for method in ("GAR", "H-GAR", "MH-GAR"):
            with self.subTest(method=method):
                prediction = torch.tensor(prediction_values, dtype=torch.float64, requires_grad=True)
                loss, info = RobustGARLoss(method, delta=1.2)(prediction, target, return_info=True)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(math.isfinite(info["full_kl_loss"]))
                loss.backward()
                self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_nonconvergence_warns_and_raises_with_result(self):
        values = torch.tensor([0.0, 0.1, 0.2, 10.0], dtype=torch.float64)
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            with self.assertRaises(CenterConvergenceError) as raised:
                solve_huber_center(values, 0.5, max_iterations=1,
                                   absolute_tolerance=0, relative_tolerance=0)
        self.assertGreaterEqual(len(records), 1)
        self.assertFalse(raised.exception.result.converged)
        self.assertGreater(raised.exception.result.optimality_residual, 0)
        self.assertEqual(raised.exception.result.iterations, 1)

    def test_component_and_kl_weight_changes_are_traceable(self):
        target = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]], dtype=torch.float64)
        prediction = torch.tensor([[1.2], [2.1], [2.8], [4.2], [5.1], [16.0]], dtype=torch.float64)
        records = {}
        for method in ("GAR", "H-GAR", "MH-GAR"):
            _, info = RobustGARLoss(method, delta=1.0)(prediction, target, return_info=True)
            records[method] = info
            self.assertAlmostEqual(sum(info["kl_weights"].values()), 1.0, places=12)
            self.assertEqual(tuple(info["components"]), ("pearson", "mae", "rdiff"))
            self.assertTrue(math.isfinite(info["full_kl_loss"]))
        self.assertEqual(records["GAR"]["components"]["pearson"],
                         records["H-GAR"]["components"]["pearson"])
        self.assertEqual(records["GAR"]["components"]["mae"],
                         records["MH-GAR"]["components"]["mae"])
        self.assertNotEqual(records["GAR"]["components"]["rdiff"],
                            records["MH-GAR"]["components"]["rdiff"])
        self.assertNotEqual(records["GAR"]["kl_weights"]["rdiff"],
                            records["MH-GAR"]["kl_weights"]["rdiff"])


if __name__ == "__main__":
    unittest.main()
