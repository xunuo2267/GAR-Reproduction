"""Parkinson Total objectives from original/GAR/main.py, epochs numbered 1–100."""
from src.ccs_objectives import Objective as CCSObjective, author


class Objective(CCSObjective):
    # Keep CCS frozen. Its __call__ rejects the Parkinson MLP's 64-wide output.
    # Inherit its constructor and stage logic, including the RNC boundary.
    def __call__(self, pred, features, targets, epoch):
        if pred.ndim != 2 or pred.shape != targets.shape or pred.shape[1] != 1:
            raise ValueError('Parkinson Total requires batch x 1 predictions and labels')
        if features.shape != (len(pred), 64):
            raise ValueError('Parkinson Total requires batch x 64 hidden activations')

        phase = self.stage(epoch)
        value = self.base(pred, targets)
        p = self.parameter
        if self.method == 'Focal-MAE':
            return author.weighted_focal_mae_loss(pred, targets, beta=p)
        if self.method == 'Focal-MSE':
            return author.weighted_focal_mse_loss(pred, targets, beta=p)
        if self.method == 'RankSim':
            value += 100 * author.batchwise_ranking_regularizer(features, targets, p)
        elif self.method == 'ConR':
            value += p * author.ConR(features, targets, pred)
        elif self.method == 'RNC':
            # Both losses are evaluated. Only the active loss drives backward.
            contrast = self.rnc(features, targets)
            self.auxiliary = (value if phase == 'representation' else contrast).detach()
            if phase == 'representation':
                return contrast
        return value
