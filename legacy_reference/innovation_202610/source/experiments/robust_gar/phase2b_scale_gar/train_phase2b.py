"""October core routines. Use source/replay.py as the public entry point."""
from pathlib import Path
import torch
from experiments.robust_gar.phase2b_scale_gar.scale_gar import ScaleGARLoss
HERE = Path(__file__).resolve().parent
ROBUST = HERE.parent
ROOT = HERE.parents[2]


class ScaleCriterion(torch.nn.Module):
    """Adapt the frozen Phase 2A loop to the approved Scale-GAR loss."""
    gamma = None
    delta = None

    def __init__(self, method, delta):
        super().__init__()
        if method != "Scale-GAR" or self.gamma is None or delta != self.delta:
            raise RuntimeError("unapproved criterion or calibration delta")
        self.loss = ScaleGARLoss(self.gamma)

    def forward(self, prediction, target, return_info=False):
        value = self.loss(prediction, target, return_info=return_info)
        if return_info:
            loss, info = value
            info["m_center_solver"] = None
            return loss, info
        return value
