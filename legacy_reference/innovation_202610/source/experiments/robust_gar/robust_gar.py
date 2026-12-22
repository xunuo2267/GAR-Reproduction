"""EXP-004 GAR, H-GAR, and MH-GAR objectives; no training entry point."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional
import warnings

import numpy as np
import torch
from torch import nn


EPSILON = 1e-7
ALPHA = 0.2
COMPONENT_NAMES = ("pearson", "mae", "rdiff")


@dataclass(frozen=True)
class CenterResult:
    center: float
    iterations: int
    converged: bool
    optimality_residual: float
    tolerance: float
    bracket_width: float


class CenterConvergenceError(RuntimeError):
    def __init__(self, result: CenterResult):
        self.result = result
        super().__init__(
            "Huber M-center did not converge after {} iterations; "
            "stationarity residual={} tolerance={}".format(
                result.iterations, result.optimality_residual, result.tolerance
            )
        )


def huber_value(u: torch.Tensor, delta: float) -> torch.Tensor:
    """Elementwise H_delta(u) with the requested quadratic/linear branches."""
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive")
    magnitude = u.abs()
    return torch.where(
        magnitude <= delta,
        0.5 * u.square(),
        delta * magnitude - 0.5 * delta * delta,
    )


def huber_psi(u: torch.Tensor, delta: float) -> torch.Tensor:
    """Derivative of H_delta, clipped to [-delta, delta]."""
    return u.clamp(-delta, delta)


def solve_huber_center(
    residual: torch.Tensor,
    delta: float,
    *,
    absolute_tolerance: float = 1e-12,
    relative_tolerance: float = 1e-12,
    max_iterations: int = 256,
) -> CenterResult:
    """Find a Huber M-center by bracketing the monotone score equation.

    The score g(c)=mean(clip(e-c,-delta,delta)) is non-increasing and changes
    sign between min(e) and max(e). The search stops only when its measured
    optimality residual is small enough. A non-converged result is warned and
    raised, never silently used in a loss.
    """
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive")
    if absolute_tolerance < 0 or relative_tolerance < 0:
        raise ValueError("tolerances must be nonnegative")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    values = torch.as_tensor(residual).detach().reshape(-1)
    if values.numel() < 1 or not torch.isfinite(values).all():
        raise ValueError("residuals must be nonempty and finite")
    array = values.to(device="cpu", dtype=torch.float64).numpy()
    # Recentering limits cancellation when all residuals share a large offset.
    shift = float(np.median(array))
    centered = array - shift
    if not np.isfinite(centered).all():
        raise ValueError("residual range exceeds float64; rescale the inputs")
    lower = float(centered.min())
    upper = float(centered.max())
    tolerance = absolute_tolerance + relative_tolerance * delta

    def score(centered_center):
        return float(np.mean(np.clip(centered - centered_center, -delta, delta)))

    midpoint = 0.5 * lower + 0.5 * upper
    stationarity = abs(score(midpoint))
    if stationarity <= tolerance:
        return CenterResult(
            shift + midpoint, 0, True, stationarity, tolerance, upper - lower
        )

    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        midpoint = 0.5 * lower + 0.5 * upper
        value = score(midpoint)
        stationarity = abs(value)
        if stationarity <= tolerance:
            return CenterResult(
                shift + midpoint, iteration, True, stationarity,
                tolerance, upper - lower,
            )
        if value > 0:
            lower = midpoint
        else:
            upper = midpoint
        if midpoint == lower == upper:
            break

    result = CenterResult(
        shift + midpoint, iteration, False, stationarity,
        tolerance, upper - lower,
    )
    warnings.warn(str(CenterConvergenceError(result)), RuntimeWarning)
    raise CenterConvergenceError(result)


def rdiff_loss(
    residual: torch.Tensor,
    method: str,
    delta: Optional[float] = None,
    **solver_options,
) -> tuple[torch.Tensor, Optional[CenterResult]]:
    """Return the requested residual-difference loss before epsilon addition."""
    if method not in ("GAR", "H-GAR", "MH-GAR"):
        raise ValueError("method must be GAR, H-GAR, or MH-GAR")
    if method == "GAR":
        centered = residual - residual.mean()
        return 0.5 * centered.square().mean(), None
    if delta is None:
        raise ValueError("H-GAR and MH-GAR require delta")
    if method == "H-GAR":
        centered = residual - residual.mean()
        return huber_value(centered, delta).mean(), None
    result = solve_huber_center(residual, delta, **solver_options)
    center = residual.new_tensor(result.center)
    return huber_value(residual - center, delta).mean(), result


def gar_components(
    prediction: torch.Tensor,
    target: torch.Tensor,
    method: str = "GAR",
    delta: Optional[float] = None,
    epsilon: float = EPSILON,
    **solver_options,
) -> tuple[torch.Tensor, Optional[CenterResult]]:
    """Keep original Pearson and MAE terms; replace only Rdiff as requested."""
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.shape[0] < 2:
        raise ValueError("prediction and target must have shape [batch>=2, targets]")
    if prediction.shape[1] != 1:
        raise ValueError("EXP-004 Wine candidate requires one target")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("prediction and target must be finite")
    pred_std = prediction.std(dim=0).clamp_min(epsilon)
    truth_std = target.std(dim=0).clamp_min(epsilon)
    pred_mean = prediction.mean(dim=0)
    truth_mean = target.mean(dim=0)
    pearson = (
        ((prediction - pred_mean) / pred_std - (target - truth_mean) / truth_std)
        .square().mean() / 2.0 + epsilon
    )
    mae = torch.nn.functional.l1_loss(prediction, target) + epsilon
    rdiff, center_result = rdiff_loss(prediction - target, method, delta, **solver_options)
    components = torch.stack((pearson, mae, rdiff + epsilon))
    if not torch.isfinite(components).all():
        raise ValueError("non-finite GAR components")
    return components, center_result


def kl_weights(components: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    safe = components.reshape(-1).clamp_min(EPSILON)
    if safe.numel() != 3 or not torch.isfinite(safe).all():
        raise ValueError("three finite components required")
    return torch.softmax(safe.log() / alpha, dim=0)


def gar_objectives(components: torch.Tensor, alpha: float = ALPHA) -> tuple[torch.Tensor, torch.Tensor]:
    """Return original scaled GAR objective and complete KL-DRO monitor."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    safe = components.reshape(-1).clamp_min(EPSILON)
    if safe.numel() != 3 or not torch.isfinite(safe).all():
        raise ValueError("three finite components required")
    full = alpha * (torch.logsumexp(safe.log() / alpha, dim=0) - math.log(3.0))
    if alpha < 1:
        factor = safe.max().detach()
    elif alpha > 1:
        factor = safe.min().detach()
    else:
        factor = safe.new_tensor(1.0)
    scaled = alpha * (
        torch.logsumexp((safe.log() - factor.log()) / alpha, dim=0)
        - math.log(3.0)
    )
    return scaled, full


class RobustGARLoss(nn.Module):
    """Independent fixed-α=0.2 candidate with complete monitoring details."""

    def __init__(self, method: str = "GAR", delta: Optional[float] = None,
                 alpha: float = ALPHA, epsilon: float = EPSILON,
                 **solver_options):
        super().__init__()
        if alpha != ALPHA:
            raise ValueError("EXP-004 freezes alpha=0.2")
        self.method = method
        self.delta = delta
        self.alpha = alpha
        self.epsilon = epsilon
        self.solver_options = solver_options

    def forward(self, prediction: torch.Tensor, target: torch.Tensor,
                return_info: bool = False):
        components, center_result = gar_components(
            prediction, target, self.method, self.delta, self.epsilon,
            **self.solver_options,
        )
        scaled, full = gar_objectives(components, self.alpha)
        if not return_info:
            return scaled
        weights = kl_weights(components, self.alpha)
        info = {
            "method": self.method,
            "alpha": self.alpha,
            "delta": self.delta,
            "components": dict(zip(COMPONENT_NAMES, components.detach().cpu().tolist())),
            "kl_weights": dict(zip(COMPONENT_NAMES, weights.detach().cpu().tolist())),
            "original_scaled_loss": float(scaled.detach().cpu()),
            "full_kl_loss": float(full.detach().cpu()),
            "m_center_solver": asdict(center_result) if center_result else None,
        }
        return scaled, info
