"""Scale only the original quadratic Rdiff term; alpha stays fixed at 0.2."""

from __future__ import annotations

import math

import torch
from torch import nn

from experiments.robust_gar.robust_gar import (
    ALPHA, EPSILON, COMPONENT_NAMES, gar_components, gar_objectives,
    kl_weights, rdiff_loss,
)


def scale_components(prediction: torch.Tensor, target: torch.Tensor,
                     gamma: float, epsilon: float = EPSILON) -> torch.Tensor:
    """Keep Pearson/MAE, replace Rdiff by gamma*unregularized quadratic+eps."""
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite")
    if epsilon != EPSILON:
        raise ValueError("EXP-004 freezes epsilon=1e-7")
    original, _ = gar_components(prediction, target, method="GAR", epsilon=epsilon)
    unregularized, _ = rdiff_loss(prediction - target, method="GAR")
    scaled_rdiff = gamma * unregularized + epsilon
    components = torch.stack((original[0], original[1], scaled_rdiff))
    if not torch.isfinite(components).all():
        raise ValueError("non-finite Scale-GAR components")
    return components


class ScaleGARLoss(nn.Module):
    """Fixed-gamma candidate; caller must supply a frozen fold/rate gamma."""

    def __init__(self, gamma: float, alpha: float = ALPHA, epsilon: float = EPSILON):
        super().__init__()
        if alpha != ALPHA:
            raise ValueError("EXP-004 freezes alpha=0.2")
        if epsilon != EPSILON:
            raise ValueError("EXP-004 freezes epsilon=1e-7")
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be positive and finite")
        self.gamma = float(gamma)
        self.alpha = alpha
        self.epsilon = epsilon

    def forward(self, prediction: torch.Tensor, target: torch.Tensor,
                return_info: bool = False):
        components = scale_components(prediction, target, self.gamma, self.epsilon)
        scaled, full = gar_objectives(components, self.alpha)
        if not return_info:
            return scaled
        weights = kl_weights(components, self.alpha)
        info = {
            "method": "Scale-GAR",
            "gamma": self.gamma,
            "alpha": self.alpha,
            "components": dict(zip(COMPONENT_NAMES, components.detach().cpu().tolist())),
            "kl_weights": dict(zip(COMPONENT_NAMES, weights.detach().cpu().tolist())),
            "original_scaled_loss": float(scaled.detach().cpu()),
            "full_kl_loss": float(full.detach().cpu()),
        }
        return scaled, info
