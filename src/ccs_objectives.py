"""CCS loss routing, matching original/GAR/main.py. Public epochs are 1-based."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'original' / 'GAR'))
import loss as author


SIX = ('Huber', 'Focal-MAE', 'Focal-MSE', 'RankSim', 'RNC', 'ConR')


class Objective:
    def __init__(self, method, parameter):
        if method not in SIX:
            raise ValueError('Unknown additional CCS method: ' + method)
        self.method, self.parameter = method, parameter
        self.base = torch.nn.HuberLoss(delta=parameter) if method == 'Huber' else torch.nn.L1Loss()
        if method == 'RNC':
            self.rnc = author.RnCLoss(temperature=parameter)

    def stage(self, epoch):
        if not 1 <= epoch <= 100:
            raise ValueError('Expected one-based epoch in [1, 100]')
        if self.method == 'RNC':
            return 'representation' if epoch <= 50 else 'mae_finetuning'
        return self.method

    def __call__(self, pred, features, targets, epoch):
        if pred.ndim != 2 or pred.shape != targets.shape or pred.shape[1] != 1:
            raise ValueError('CCS predictions and targets require batch x 1')
        if features.shape != (len(pred), 8):
            raise ValueError('CCS expects the last 8-dimensional hidden activation')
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
            # The original computes both terms, but backpropagates just one.
            contrast = self.rnc(features, targets)
            self.auxiliary = (value if phase == 'representation' else contrast).detach()
            if phase == 'representation':
                return contrast
        return value
