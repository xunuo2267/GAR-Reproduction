"""Numerically stable GAR aggregation with fixed, linear, or entropy-guided alpha.

This module is independent of ``work/GAR``.  It preserves the three loss
components and the detached scale normalization used by the original GAR
implementation while evaluating the power mean in log space.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch


DEFAULT_EPSILON = 1e-7
N_COMPONENTS = 3


def component_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = DEFAULT_EPSILON,
) -> torch.Tensor:
    """Return the original GAR components ``[standardized, MAE, centered]``.

    ``torch.std`` intentionally keeps its default unbiased estimator to match
    ``work/GAR/loss.py``.  Each scalar receives the same positive epsilon used
    by the original implementation.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    if prediction.ndim == 0 or prediction.shape[0] < 2:
        raise ValueError("GAR requires at least two samples per batch")

    pred_std = prediction.std(dim=0).clamp_min(epsilon)
    target_std = target.std(dim=0).clamp_min(epsilon)
    pred_mean = prediction.mean(dim=0)
    target_mean = target.mean(dim=0)

    standardized = (
        (prediction - pred_mean) / pred_std
        - (target - target_mean) / target_std
    ).square().mean() / 2.0 + epsilon
    absolute = torch.nn.functional.l1_loss(prediction, target) + epsilon
    centered_difference = (
        (prediction - pred_mean) - (target - target_mean)
    ).square().mean() / 2.0 + epsilon
    return torch.stack((standardized, absolute, centered_difference))


def _positive_components(losses: torch.Tensor, epsilon: float) -> torch.Tensor:
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    values = torch.as_tensor(losses)
    if not values.is_floating_point():
        values = values.float()
    values = values.reshape(-1)
    if values.numel() != N_COMPONENTS:
        raise ValueError("GAR requires exactly three component losses")
    if not torch.isfinite(values).all():
        raise ValueError("component losses must be finite")
    return values.clamp_min(epsilon)


def full_kl_loss(
    losses: torch.Tensor,
    alpha: float,
    epsilon: float = DEFAULT_EPSILON,
) -> torch.Tensor:
    """Compute the complete KL-DRO objective with a stable log-sum-exp.

    ``alpha * log(mean(L ** (1 / alpha)))``

    This value is continuous in positive ``alpha``.  It is also the value to
    report when the complete KL-DRO objective, rather than the original
    implementation's scaled diagnostic value, is required.
    """
    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or alpha_value <= 0:
        raise ValueError("alpha must be finite and positive")
    safe = _positive_components(losses, epsilon)
    return alpha_value * (
        torch.logsumexp(safe.log() / alpha_value, dim=0)
        - math.log(N_COMPONENTS)
    )


def _original_detached_factor(losses: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha > 1.0:
        return losses.min().detach()
    if alpha < 1.0:
        return losses.max().detach()
    return losses.new_tensor(1.0)


def original_scaled_loss(
    losses: torch.Tensor,
    alpha: float,
    epsilon: float = DEFAULT_EPSILON,
) -> torch.Tensor:
    """Compute the frozen original GAR value with stable log-sum-exp.

    For fixed ``alpha`` this is mathematically equivalent to the ``GAR``
    branch in ``work/GAR/loss.py``:

    ``alpha * log(mean((L / factor) ** (1 / alpha)))``.

    The original detached min/max factor is retained, so both the objective
    value and its gradients match the frozen implementation.
    """
    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or alpha_value <= 0:
        raise ValueError("alpha must be finite and positive")
    safe = _positive_components(losses, epsilon)

    factor = _original_detached_factor(safe, alpha_value)

    log_normalized = safe.log() - factor.log()
    log_power_mean = (
        torch.logsumexp(log_normalized / alpha_value, dim=0)
        - math.log(N_COMPONENTS)
    )
    return alpha_value * log_power_mean


def stable_gar_objective(
    losses: torch.Tensor,
    alpha: float,
    epsilon: float = DEFAULT_EPSILON,
) -> torch.Tensor:
    """Backward-compatible alias for :func:`original_scaled_loss`."""
    return original_scaled_loss(losses, alpha, epsilon)


def normalized_entropy(
    losses: torch.Tensor,
    alpha: float,
    epsilon: float = DEFAULT_EPSILON,
) -> torch.Tensor:
    """Return normalized entropy of ``p_i ∝ L_i ** (1 / alpha)``.

    Losses are detached by definition, so alpha selection cannot introduce a
    gradient path through the current batch statistics.
    """
    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or alpha_value <= 0:
        raise ValueError("alpha must be finite and positive")
    safe = _positive_components(losses.detach(), epsilon)
    logits = safe.log() / alpha_value
    log_probabilities = logits - torch.logsumexp(logits, dim=0)
    probabilities = log_probabilities.exp()
    entropy = -(probabilities * log_probabilities).sum() / math.log(N_COMPONENTS)
    return entropy.clamp(0.0, 1.0)


@dataclass(frozen=True)
class AlphaSelection:
    alpha: float
    entropy: float
    location: str


@dataclass
class AlphaUsageTracker:
    """Accumulate entropy-guided alpha boundary and reachability statistics."""

    target_entropy: float
    tolerance: float = 1e-6
    lower: int = 0
    interior: int = 0
    upper: int = 0
    unreachable: int = 0

    def update(self, selection: AlphaSelection) -> None:
        if selection.location not in ("lower", "interior", "upper"):
            raise ValueError("usage tracker only accepts entropy-guided selections")
        setattr(self, selection.location, getattr(self, selection.location) + 1)
        if (
            selection.location in ("lower", "upper")
            and abs(selection.entropy - self.target_entropy) > self.tolerance
        ):
            self.unreachable += 1

    @property
    def total(self) -> int:
        return self.lower + self.interior + self.upper

    def reset(self) -> None:
        self.lower = self.interior = self.upper = self.unreachable = 0

    def summary(self) -> Dict[str, object]:
        denominator = float(self.total) if self.total else 1.0
        return {
            "counts": {
                "lower": self.lower,
                "interior": self.interior,
                "upper": self.upper,
            },
            "rates": {
                "lower": self.lower / denominator,
                "interior": self.interior / denominator,
                "upper": self.upper / denominator,
            },
            "unreachable_count": self.unreachable,
            "unreachable_rate": self.unreachable / denominator,
            "total": self.total,
        }


def solve_entropy_alpha(
    losses: torch.Tensor,
    target_entropy: float,
    bounds: Tuple[float, float] = (0.2, 3.0),
    epsilon: float = DEFAULT_EPSILON,
    max_iterations: int = 64,
) -> AlphaSelection:
    """Solve the bounded target-entropy problem by monotone bisection.

    If the target is outside the entropy interval attainable at the bounds,
    the nearest bound is returned.  For equal losses entropy is exactly one
    for every alpha; ties deterministically choose the lower bound.
    """
    target = float(target_entropy)
    lower, upper = map(float, bounds)
    if not 0.0 <= target <= 1.0:
        raise ValueError("target_entropy must lie in [0, 1]")
    if not (0.0 < lower < upper):
        raise ValueError("bounds must satisfy 0 < lower < upper")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    detached = _positive_components(losses.detach(), epsilon)

    def entropy_at(alpha_value: float) -> float:
        return float(normalized_entropy(detached, alpha_value, epsilon).item())

    entropy_lower = entropy_at(lower)
    entropy_upper = entropy_at(upper)

    if target <= entropy_lower:
        return AlphaSelection(lower, entropy_lower, "lower")
    if target >= entropy_upper:
        return AlphaSelection(upper, entropy_upper, "upper")

    left, right = lower, upper
    for _ in range(max_iterations):
        middle = (left + right) / 2.0
        if entropy_at(middle) < target:
            left = middle
        else:
            right = middle

    candidates = ((left, entropy_at(left)), (right, entropy_at(right)))
    alpha_value, entropy_value = min(
        candidates,
        key=lambda item: (abs(item[1] - target), item[0]),
    )
    return AlphaSelection(alpha_value, entropy_value, "interior")


class AlphaStrategy:
    """Interface for selecting alpha without changing the GAR definition."""

    name = "base"

    def select(self, losses: torch.Tensor, step: int = 0) -> AlphaSelection:
        raise NotImplementedError


class FixedAlpha(AlphaStrategy):
    name = "fixed"

    def __init__(self, alpha: float = 0.5, epsilon: float = DEFAULT_EPSILON):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)

    def select(self, losses: torch.Tensor, step: int = 0) -> AlphaSelection:
        value = float(normalized_entropy(losses, self.alpha, self.epsilon).item())
        return AlphaSelection(self.alpha, value, "fixed")


class LinearAlpha(AlphaStrategy):
    name = "linear"

    def __init__(
        self,
        total_steps: int,
        start: float = 2.0,
        end: float = 0.3,
        epsilon: float = DEFAULT_EPSILON,
    ):
        if start <= 0 or end <= 0:
            raise ValueError("linear alpha endpoints must be positive")
        if total_steps < 2:
            raise ValueError("total_steps must be at least two")
        self.start = float(start)
        self.end = float(end)
        self.total_steps = int(total_steps)
        self.epsilon = float(epsilon)

    def select(self, losses: torch.Tensor, step: int = 0) -> AlphaSelection:
        if not 0 <= step < self.total_steps:
            raise ValueError("step must be in [0, total_steps)")
        progress = step / float(self.total_steps - 1)
        alpha_value = self.start + (self.end - self.start) * progress
        value = float(normalized_entropy(losses, alpha_value, self.epsilon).item())
        return AlphaSelection(alpha_value, value, "linear")


class EntropyGuidedAlpha(AlphaStrategy):
    name = "entropy"

    def __init__(
        self,
        target_entropy: float = 0.8,
        bounds: Tuple[float, float] = (0.2, 3.0),
        epsilon: float = DEFAULT_EPSILON,
        max_iterations: int = 64,
    ):
        self.target_entropy = float(target_entropy)
        self.bounds = tuple(map(float, bounds))
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.usage = AlphaUsageTracker(self.target_entropy)

    def select(self, losses: torch.Tensor, step: int = 0) -> AlphaSelection:
        selection = solve_entropy_alpha(
            losses.detach(),
            target_entropy=self.target_entropy,
            bounds=self.bounds,
            epsilon=self.epsilon,
            max_iterations=self.max_iterations,
        )
        self.usage.update(selection)
        return selection


class AdaptiveGARLoss(torch.nn.Module):
    """Apply a selected alpha strategy to the frozen GAR loss components."""

    def __init__(
        self,
        strategy: AlphaStrategy,
        epsilon: float = DEFAULT_EPSILON,
    ):
        super().__init__()
        self.strategy = strategy
        self.epsilon = float(epsilon)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        step: int = 0,
        return_info: bool = False,
    ):
        losses = component_losses(prediction, target, self.epsilon)
        selection = self.strategy.select(losses.detach(), step=step)
        objective = original_scaled_loss(losses, selection.alpha, self.epsilon)
        if not return_info:
            return objective
        full_objective = full_kl_loss(losses, selection.alpha, self.epsilon)
        factor = _original_detached_factor(
            _positive_components(losses, self.epsilon), selection.alpha
        )
        info: Dict[str, object] = {
            "strategy": self.strategy.name,
            "alpha": selection.alpha,
            "entropy": selection.entropy,
            "alpha_location": selection.location,
            "epsilon": self.epsilon,
            "components": [float(value) for value in losses.detach().cpu()],
            "original_scaled_loss": float(objective.detach().cpu()),
            "full_kl_loss": float(full_objective.detach().cpu()),
            "detached_log_factor": float(factor.log().detach().cpu()),
            "value_relation": "original_scaled_loss = full_kl_loss - detached_log_factor",
            "returned_training_objective": "original_scaled_loss",
        }
        if isinstance(self.strategy, EntropyGuidedAlpha):
            info["alpha_usage"] = self.strategy.usage.summary()
        return objective, info

