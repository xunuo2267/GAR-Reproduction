"""Independent adaptive-alpha GAR candidate implementation."""

from .adaptive_gar import (
    AdaptiveGARLoss,
    AlphaUsageTracker,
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

__all__ = [
    "AdaptiveGARLoss",
    "AlphaUsageTracker",
    "EntropyGuidedAlpha",
    "FixedAlpha",
    "LinearAlpha",
    "component_losses",
    "full_kl_loss",
    "normalized_entropy",
    "original_scaled_loss",
    "solve_entropy_alpha",
    "stable_gar_objective",
]

