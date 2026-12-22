"""CCS loss routing, equations and gradients on synthetic tensors only."""
import random
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch
from src.ccs_objectives import Objective
import loss as author


GRID = {'Huber': (.25, 1, 4), 'Focal-MAE': (.25, 1, 4), 'Focal-MSE': (.25, 1, 4),
        'RankSim': (.5, 1, 2), 'RNC': (1, 2, 4), 'ConR': (.2, 1, 4)}


def example(dtype):
    gen = torch.Generator().manual_seed(391)
    features = torch.randn(8, 8, generator=gen, dtype=dtype, requires_grad=True)
    pred = torch.tensor([.09, -.3, .4, .75, 1., 4., .2, 2.], dtype=dtype)[:, None]
    targets = torch.tensor([0., .25, 1.375, 3., 5.5, 9.5, .25, 3.], dtype=dtype)[:, None]
    return pred.requires_grad_(), features, targets


def original(method, p, pred, x, y, epoch):
    """Author main.py, with public epoch converted to its zero-based index."""
    mae = torch.nn.L1Loss()(pred, y)
    if method == 'Huber':
        return torch.nn.HuberLoss(delta=p)(pred, y)
    if method == 'Focal-MAE':
        return author.weighted_focal_mae_loss(pred, y, beta=p)
    if method == 'Focal-MSE':
        return author.weighted_focal_mse_loss(pred, y, beta=p)
    if method == 'RankSim':
        return mae + 100 * author.batchwise_ranking_regularizer(x, y, p)
    if method == 'ConR':
        return mae + p * author.ConR(x, y, pred)
    if method == 'RNC':
        contrast = author.RnCLoss(temperature=p)(x, y)
        return contrast if epoch - 1 < 50 else mae
    raise ValueError(method)


def rank_reference(x, y, p):
    # One choice per distinct target (including singletons) iff there is a tie.
    labels = y.flatten().tolist()
    if len(set(labels)) < len(labels):
        ids = [random.choice([i for i, v in enumerate(labels) if v == t])
               for t in sorted(set(labels))]
        x, y = x[ids], y[ids]
    unit = x / x.norm(dim=1, keepdim=True)
    gram = unit @ unit.T

    def ranks(scores):
        # Synthetic rows have no residual ties after duplicate removal.
        larger = scores[:, None, :] > scores[:, :, None]
        return (1 + larger.sum(-1)).float() / len(scores)

    target = ranks(-abs(y - y.T))
    feature = ranks(gram)
    value = 100 * ((feature - target) ** 2).mean(1).sum()
    # TrueRanker defines a surrogate backward. Finite differences of discrete
    # ranks would give a different quantity. Compare its stated VJP instead.
    incoming = 200 * (feature - target) / len(gram)
    vjp = (ranks(gram + p * incoming) - feature) / (p + 1e-8)
    return value + ((gram - gram.detach()) * vjp).sum()


def formula(method, p, pred, x, y, epoch):
    error = abs(pred - y)
    if method == 'Huber':
        return torch.where(error <= p, error ** 2 / 2, p * (error - p / 2)).mean()
    if method.startswith('Focal-'):
        power = 1 if method == 'Focal-MAE' else 2
        return (error ** power * torch.tanh(p * error / 2)).mean()
    if method == 'RankSim':
        return error.mean() + rank_reference(x, y, p)
    if method == 'RNC' and epoch > 50:
        return error.mean()
    terms = []
    for i in range(len(x)):
        dy = abs(y[i] - y).flatten()
        others = torch.arange(len(x)) != i
        if method == 'RNC':
            scores = -(x[i] - x).norm(dim=1) / p
            for j in range(len(x)):
                if i != j:
                    mask = others & (dy >= dy[j])
                    terms.append(torch.logsumexp(scores[mask], 0) - scores[j])
        elif method == 'ConR':
            pos = others & (dy <= 1)
            neg = (dy > 1) & (abs(pred[i] - pred).flatten() <= 1)
            if not pos.any() or not neg.any():
                terms.append(x.new_zeros(()))
                continue
            scores = torch.cosine_similarity(x[i:i+1], x, dim=1) / .07
            # Author exponentiates zeroed non-positive scores, contributing
            # one per masked entry (including self) to the normalizer.
            denominator = (scores[pos].exp().sum() + (~pos).sum()
                           + (scores[neg] + .01 * dy[neg]).exp().sum())
            terms.append(denominator.log() - scores[pos].mean())
        else:
            raise ValueError(method)
    auxiliary = torch.stack(terms).mean()
    return auxiliary if method == 'RNC' else error.mean() + p * auxiliary


class SixLossTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def compare(self, reference, dtype):
        pred, x, y = example(dtype)
        for name, grid in GRID.items():
            for p in grid:
                obj = Objective(name, p)
                for epoch in ((1, 50, 51, 100) if name == 'RNC' else (1,)):
                    with self.subTest(method=name, parameter=p, epoch=epoch):
                        random.seed(731)
                        expected = reference(name, p, pred, x, y, epoch)
                        state = random.getstate()
                        grads = torch.autograd.grad(expected, (pred, x), allow_unused=True)
                        random.seed(731)
                        actual = obj(pred, x, y, epoch)
                        self.assertEqual(random.getstate(), state)
                        actual_grads = torch.autograd.grad(actual, (pred, x), allow_unused=True)
                        self.assertEqual(actual.ndim, 0)
                        for a, b in zip((actual,) + actual_grads, (expected,) + grads):
                            if b is None:
                                self.assertIsNone(a)
                                continue
                            self.assertTrue(torch.isfinite(a).all())
                            if reference is original:
                                self.assertTrue(torch.equal(a, b))
                            else:
                                # The author computes normalized ranks in float32.
                                tol = 2e-5 if name == 'RankSim' else 1e-10
                                torch.testing.assert_close(a, b, rtol=tol, atol=tol)

    def test_author_values_and_gradients(self):
        self.compare(original, torch.float32)

    def test_independent_values_and_gradients(self):
        self.compare(formula, torch.float64)

    def test_ranksim_choices_only_for_duplicate_labels(self):
        pred, x, y = example(torch.float32)
        obj = Objective('RankSim', .5)
        random.seed(185)
        start = random.getstate()
        obj(pred, x, torch.arange(8).float()[:, None], 1)
        self.assertEqual(random.getstate(), start)
        obj(pred, x, y, 2)
        self.assertNotEqual(random.getstate(), start)

    def test_rnc_head_disconnected_until_finetuning(self):
        model = ccs_batch.build_model()
        obj = Objective('RNC', 2)
        _, inputs, y = example(torch.float32)
        for epoch in (50, 51):
            pred, x = model(inputs.detach())
            loss = obj(pred, x, y, epoch)
            encoder, weight, bias = torch.autograd.grad(
                loss, (x, model.fc.weight, model.fc.bias), allow_unused=True)
            self.assertGreater(encoder.abs().sum().item(), 0)
            if epoch == 50:
                self.assertIsNone(weight)
                self.assertIsNone(bias)
            else:
                self.assertGreater(weight.abs().sum().item(), 0)
                self.assertIsNotNone(bias)
                self.assertTrue(torch.equal(loss, abs(pred - y).mean()))

    def test_reject_wrong_loss_inputs(self):
        pred, x, y = example(torch.float32)
        with self.assertRaises(ValueError):
            Objective('ConR', 1)(pred, x, y.flatten(), 1)
        with self.assertRaises(ValueError):
            Objective('RankSim', 1)(pred, pred, y, 1)
        for epoch in (0, 101):
            with self.assertRaises(ValueError):
                Objective('RNC', 1)(pred, x, y, epoch)


if __name__ == '__main__':
    unittest.main()
