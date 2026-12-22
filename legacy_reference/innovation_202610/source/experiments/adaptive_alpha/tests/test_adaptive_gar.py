import importlib.util
import math
from pathlib import Path
import sys
import unittest

import torch


CANDIDATE_DIR = Path(__file__).absolute().parents[1]
PROJECT_ROOT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(CANDIDATE_DIR))

from adaptive_gar import (  # noqa: E402
    AdaptiveGARLoss,
    EntropyGuidedAlpha,
    FixedAlpha,
    LinearAlpha,
    component_losses,
    full_kl_loss,
    normalized_entropy,
    original_scaled_loss,
    solve_entropy_alpha,
    stable_gar_objective,
)


def load_original_gar():
    path = PROJECT_ROOT.parents[2] / "original" / "GAR" / "loss.py"
    spec = importlib.util.spec_from_file_location("frozen_original_gar_loss", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GAR


class AdaptiveGARTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.target = torch.tensor(
            [[1.0], [2.5], [-0.5], [4.0], [3.0], [0.25]], dtype=torch.float64
        )
        self.prediction = torch.tensor(
            [[0.8], [2.2], [0.1], [3.5], [3.4], [0.0]], dtype=torch.float64
        )

    def test_fixed_alpha_matches_original_objective_and_gradient(self):
        original_class = load_original_gar()
        for alpha in (0.5, 1.0, 2.0):
            with self.subTest(alpha=alpha):
                original_prediction = self.prediction.clone().requires_grad_(True)
                candidate_prediction = self.prediction.clone().requires_grad_(True)

                original = original_class(alpha=alpha, version="GAR", device="cpu")
                original_value = original(original_prediction, self.target)
                original_gradient = torch.autograd.grad(original_value, original_prediction)[0]

                losses = component_losses(candidate_prediction, self.target, epsilon=1e-7)
                candidate_value = stable_gar_objective(losses, alpha, epsilon=1e-7)
                candidate_gradient = torch.autograd.grad(candidate_value, candidate_prediction)[0]

                self.assertTrue(torch.allclose(candidate_value, original_value, rtol=1e-10, atol=1e-10))
                self.assertTrue(torch.allclose(candidate_gradient, original_gradient, rtol=1e-9, atol=1e-10))

    def test_entropy_alpha_is_within_bounds_and_uses_detached_losses(self):
        losses = torch.tensor([0.2, 1.0, 8.0], requires_grad=True)
        result = solve_entropy_alpha(losses, 0.8, bounds=(0.2, 3.0))
        self.assertGreaterEqual(result.alpha, 0.2)
        self.assertLessEqual(result.alpha, 3.0)
        self.assertIsNone(losses.grad)

    def test_entropy_is_always_normalized(self):
        losses = torch.tensor([1e-7, 0.5, 20.0], dtype=torch.float64)
        for alpha in (0.2, 0.5, 1.0, 3.0):
            value = float(normalized_entropy(losses, alpha, epsilon=1e-12))
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_equal_losses_have_unit_entropy_and_deterministic_lower_bound(self):
        losses = torch.tensor([2.0, 2.0, 2.0])
        self.assertAlmostEqual(float(normalized_entropy(losses, 0.2)), 1.0, places=7)
        self.assertAlmostEqual(float(normalized_entropy(losses, 3.0)), 1.0, places=7)
        result = solve_entropy_alpha(losses, 0.8, bounds=(0.2, 3.0))
        self.assertEqual(result.alpha, 0.2)
        self.assertEqual(result.location, "lower")

    def test_unreachable_entropy_targets_return_nearest_bound(self):
        losses = torch.tensor([0.1, 1.0, 10.0], dtype=torch.float64)
        lower = solve_entropy_alpha(losses, 0.0, bounds=(0.2, 3.0))
        upper = solve_entropy_alpha(losses, 1.0, bounds=(0.2, 3.0))
        self.assertEqual((lower.alpha, lower.location), (0.2, "lower"))
        self.assertEqual((upper.alpha, upper.location), (3.0, "upper"))

    def test_interior_dynamic_alpha_reaches_target_entropy(self):
        losses = torch.tensor([0.2, 1.0, 8.0], dtype=torch.float64, requires_grad=True)
        result = solve_entropy_alpha(losses, 0.8, bounds=(0.2, 3.0))
        self.assertEqual(result.location, "interior")
        self.assertAlmostEqual(result.entropy, 0.8, places=6)
        self.assertIsNone(losses.grad)

    def test_full_kl_value_is_continuous_and_gradients_match_scaled_loss_near_one(self):
        full_values = []
        for alpha in (0.99, 1.0, 1.01):
            with self.subTest(alpha=alpha):
                full_prediction = self.prediction.clone().requires_grad_(True)
                scaled_prediction = self.prediction.clone().requires_grad_(True)
                full_components = component_losses(full_prediction, self.target)
                scaled_components = component_losses(scaled_prediction, self.target)

                full_value = full_kl_loss(full_components, alpha)
                scaled_value = original_scaled_loss(scaled_components, alpha)
                full_gradient = torch.autograd.grad(full_value, full_prediction)[0]
                scaled_gradient = torch.autograd.grad(scaled_value, scaled_prediction)[0]

                if alpha < 1.0:
                    factor = full_components.max().detach()
                elif alpha > 1.0:
                    factor = full_components.min().detach()
                else:
                    factor = full_components.new_tensor(1.0)
                self.assertTrue(
                    torch.allclose(scaled_value, full_value - factor.log(), rtol=1e-10, atol=1e-10)
                )
                self.assertTrue(
                    torch.allclose(full_gradient, scaled_gradient, rtol=1e-9, atol=1e-10)
                )
                full_values.append(float(full_value))

        self.assertLess(abs(full_values[0] - full_values[1]), 0.02)
        self.assertLess(abs(full_values[1] - full_values[2]), 0.02)

    def test_full_kl_matches_direct_formula_at_moderate_scale(self):
        losses = torch.tensor([0.4, 1.2, 3.5], dtype=torch.float64)
        for alpha in (0.99, 1.0, 1.01):
            direct = alpha * torch.log(torch.mean(losses.pow(1.0 / alpha)))
            stable = full_kl_loss(losses, alpha)
            self.assertTrue(torch.allclose(stable, direct, rtol=1e-12, atol=1e-12))

    def test_extreme_positive_losses_are_numerically_stable(self):
        losses = torch.tensor([1e-300, 1e-30, 1e300], dtype=torch.float64, requires_grad=True)
        value = stable_gar_objective(losses, alpha=0.2, epsilon=1e-300)
        entropy = normalized_entropy(losses, alpha=0.2, epsilon=1e-300)
        result = solve_entropy_alpha(
            losses, target_entropy=0.8, bounds=(0.2, 3.0), epsilon=1e-300
        )
        self.assertTrue(torch.isfinite(value))
        self.assertTrue(torch.isfinite(entropy))
        self.assertTrue(math.isfinite(result.alpha))
        value.backward()
        self.assertTrue(torch.isfinite(losses.grad).all())

    def test_backward_is_finite_for_all_three_strategies(self):
        strategies = (
            FixedAlpha(0.5),
            LinearAlpha(total_steps=101, start=2.0, end=0.3),
            EntropyGuidedAlpha(0.8, bounds=(0.2, 3.0)),
        )
        for strategy in strategies:
            with self.subTest(strategy=strategy.name):
                prediction = self.prediction.clone().requires_grad_(True)
                loss, info = AdaptiveGARLoss(strategy)(
                    prediction, self.target, step=12, return_info=True
                )
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertIsNotNone(prediction.grad)
                self.assertTrue(torch.isfinite(prediction.grad).all())
                self.assertGreaterEqual(info["entropy"], 0.0)
                self.assertLessEqual(info["entropy"], 1.0)

    def test_linear_schedule_endpoints(self):
        losses = torch.tensor([0.5, 1.0, 2.0])
        strategy = LinearAlpha(total_steps=101, start=2.0, end=0.3)
        self.assertAlmostEqual(strategy.select(losses, step=0).alpha, 2.0)
        self.assertAlmostEqual(strategy.select(losses, step=100).alpha, 0.3)

    def test_entropy_strategy_tracks_boundaries_and_unreachable_rate(self):
        strategy = EntropyGuidedAlpha(0.8, bounds=(0.2, 3.0))
        strategy.select(torch.tensor([1.0, 1.0, 1.0]))
        strategy.select(torch.tensor([0.2, 1.0, 8.0]))
        strategy.select(torch.tensor([1e-7, 1e-7, 1e7]))
        summary = strategy.usage.summary()
        self.assertEqual(summary["counts"], {"lower": 1, "interior": 1, "upper": 1})
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["unreachable_count"], 2)
        self.assertAlmostEqual(summary["unreachable_rate"], 2.0 / 3.0)

    def test_epsilon_clamp_only_changes_raw_components_below_threshold(self):
        raw = torch.tensor([1e-12, 1.0, 2.0], dtype=torch.float64, requires_grad=True)
        clamped_value = full_kl_loss(raw, alpha=1.0, epsilon=1e-7)
        unclamped_value = full_kl_loss(raw, alpha=1.0, epsilon=1e-15)
        self.assertNotEqual(float(clamped_value), float(unclamped_value))
        clamped_value.backward()
        self.assertEqual(float(raw.grad[0]), 0.0)
        self.assertTrue(torch.isfinite(raw.grad).all())


if __name__ == "__main__":
    unittest.main()

