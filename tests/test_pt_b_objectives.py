"""Synthetic-only PT-b value, gradient, RNG and in-memory continuation checks."""
import io
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import ccs_batch as b
from src.ccs_rng_failure import advance_failed_candidate, replay_ranksim_choices, rng_hashes
from src.pt_b_objectives import Objective
from test_ccs_six_losses import GRID, example, formula, original


def model():
    return b.build_model({'dataset': 'parkinson-total'})


def initialize():
    net = model()
    opt = torch.optim.SGD(net.parameters(), lr=.001, momentum=.9, weight_decay=.001)
    return net, opt, torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[50, 75], gamma=.1)


def loaders():
    # Match the complete PT development layout. Ties are intentional.
    ids = torch.arange(4700)
    data = TensorDataset(torch.randn(4700, 19), ids.remainder(31).float()[:, None], ids)
    train, valid = b.make_splits(4700)[2]
    return (DataLoader(Subset(data, train.tolist()), batch_size=256, shuffle=True, drop_last=True),
            DataLoader(Subset(data, valid.tolist()), batch_size=256, shuffle=False))


class PTBObjectives(unittest.TestCase):
    def setUp(self):
        self.addCleanup(b.set_rng, b.get_rng())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)
        b.seed_call(123)
        random.seed(185)  # Only the synthetic reference uses a fixed Python seed.

    def compare(self, pred, features, targets, reference):
        for method, parameters in GRID.items():
            for p in parameters:
                obj = Objective(method, p)
                self.assertIsInstance(obj, b.Objective)
                for epoch in ((50, 51) if method == 'RNC' else (1,)):
                    with self.subTest(method=method, p=p, epoch=epoch):
                        before = b.get_rng()
                        expected = reference(method, p, pred, features, targets, epoch)
                        expected_grads = torch.autograd.grad(expected, (pred, features), allow_unused=True)
                        expected_rng = rng_hashes()
                        b.set_rng(before)
                        actual = obj(pred, features, targets, epoch)
                        actual_grads = torch.autograd.grad(actual, (pred, features), allow_unused=True)
                        self.assertEqual(rng_hashes(), expected_rng)
                        for a, e in zip((actual,) + actual_grads, (expected,) + expected_grads):
                            if e is None:
                                self.assertIsNone(a)
                                continue
                            self.assertTrue(torch.isfinite(a).all())
                            if reference is original:
                                self.assertTrue(torch.equal(a, e))
                            else:
                                # Normalized ranks use float32 even with float64 inputs.
                                tol = 2e-5 if method == 'RankSim' else 1e-10
                                torch.testing.assert_close(a, e, rtol=tol, atol=tol)

    def test_full_batch_author_values_and_gradients(self):
        with torch.no_grad():
            pred, features = model()(torch.randn(256, 19))
        self.assertEqual(features.shape, (256, 64))
        targets = torch.arange(256).remainder(241).float()[:, None] / 8
        self.compare(pred.requires_grad_(), features.requires_grad_(), targets, original)

    def test_independent_equations_and_gradient_rules(self):
        pred, _, targets = example(torch.float64)
        features = torch.randn(8, 64, dtype=torch.float64, requires_grad=True)
        self.compare(pred, features, targets, formula)

    def test_guards(self):
        pred, feat = model()(torch.randn(8, 19))
        with self.assertRaises(ValueError):
            b.Objective('ConR', 1)(pred, feat, pred, 1)
        with self.assertRaises(ValueError):
            Objective('GAR', 1)
        for method in GRID:
            obj = Objective(method, 1)
            for bad in [feat[:, :8], feat[:-1], feat[:, None]]:
                with self.assertRaises(ValueError):
                    obj(pred, bad, pred, 1)
            for bad in [pred.flatten(), pred.expand(8, 2), pred[:-1]]:
                with self.assertRaises(ValueError):
                    obj(pred, feat, bad, 1)
            for bad in [0, 101]:
                with self.assertRaises(ValueError):
                    obj(pred, feat, pred, bad)

    def test_ranksim_draws_ties_and_singletons(self):
        obj = Objective('RankSim', .5)
        pred, feat = model()(torch.randn(256, 19))
        for distinct in (256, 255, 31, 1):
            y = torch.arange(256).remainder(distinct).float()[:, None]
            before = b.get_rng()
            obj(pred, feat, y, 1)
            expected = rng_hashes()
            self.assertEqual(before['python'] == random.getstate(), distinct == 256)
            b.set_rng(before)
            draws = replay_ranksim_choices(y)
            self.assertEqual(draws, 0 if distinct == 256 else distinct)
            self.assertEqual(rng_hashes(), expected)

    def test_failure_rewind_against_author_batches(self):
        train, valid = loaders()
        net = model()
        start = b.get_rng()
        expected = []
        with torch.no_grad():
            for epoch in (99, 100):
                groups, draws = [], 0
                for x, y, ids in train:
                    pred, features = net(x)
                    original('RankSim', 1., pred, features, y, epoch)
                    groups.append(ids.numpy())
                    draws += len(set(y.flatten().tolist()))
                self.assertEqual([len(v[0]) for v in valid], [256, 256, 256, 172])
                b.consume_sealed_test_rng()
                expected.append((b.array_hash(np.concatenate(groups)), draws, rng_hashes()))
            next_model = b.model_hash(model().state_dict())
            next_order = next(iter(train))[-1]
            b.set_rng(start)
            x, y, _ = next(iter(train))
            Objective('RankSim', 1.)(*net(x), y, 99)
            partial = rng_hashes()
            replay = advance_failed_candidate(train, valid, start, 99, 100, ranksim=True)
        self.assertEqual(replay['discarded_failure_rng'], partial)
        self.assertEqual(replay['restored_epoch_rng'], rng_hashes(start))
        self.assertEqual(replay['model_forwards'], 0)
        self.assertEqual(replay['optimizer_steps'], 0)
        self.assertFalse(replay['test_arrays_accessed'])
        self.assertEqual([(r['train_order_sha256'], r['rank_choice_calls'], r['rng_after'])
                          for r in replay['epochs']], expected)
        self.assertEqual(b.model_hash(model().state_dict()), next_model)
        self.assertTrue(torch.equal(next(iter(train))[-1], next_order))

    def test_resume_epoch_50_all_six(self):
        for method in GRID:
            with self.subTest(method=method):
                train, valid = loaders()
                obj = Objective(method, 1)
                net, opt, sched = initialize()
                # Position the scheduler with empty updates. No data used for 1..49.
                for _ in range(49):
                    opt.step()
                    sched.step()
                head = b.model_hash(net.fc.state_dict())
                row = b.epoch_step(net, opt, sched, obj, train, valid, epoch=50, track_indices=True)
                self.assertEqual(row['lr_next'], .0001)
                self.assertEqual(row['optimizer_steps'], 14)
                self.assertEqual(row['validation_batches'], [256, 256, 256, 172])
                if method == 'RNC':
                    self.assertEqual(row['objective'], 'representation')
                    self.assertEqual(b.model_hash(net.fc.state_dict()), head)
                    self.assertNotIn(net.fc.weight, opt.state)
                    for c in row['numerical_checks']:
                        self.assertEqual(c['disconnected'], ['fc.weight', 'fc.bias'])
                        self.assertTrue(c['unused_term_finite'])
                buf = io.BytesIO()
                torch.save((net.state_dict(), opt.state_dict(), sched.state_dict(), b.get_rng()), buf)
                next_row = b.epoch_step(net, opt, sched, obj, train, valid, epoch=51, track_indices=True)
                self.assertEqual(row['rng_end'], next_row['rng_start'])
                if method == 'RNC':
                    self.assertEqual(next_row['objective'], 'mae_finetuning')
                    self.assertNotEqual(b.model_hash(net.fc.state_dict()), head)
                    self.assertIn(net.fc.weight, opt.state)
                    for c in next_row['numerical_checks']:
                        self.assertEqual(c['disconnected'], [])
                        self.assertTrue(c['unused_term_finite'])
                buf.seek(0)
                ms, os, ss, rng = torch.load(buf, map_location='cpu')
                m2, o2, s2 = initialize()
                m2.load_state_dict(ms)
                o2.load_state_dict(os)
                s2.load_state_dict(ss)
                b.set_rng(rng)
                restored = b.epoch_step(m2, o2, s2, Objective(method, 1), train, valid,
                                        epoch=51, track_indices=True)
                self.assertEqual(restored, next_row)
                self.assertEqual(b.model_hash(m2.state_dict()), b.model_hash(net.state_dict()))
                self.assertEqual(s2.state_dict(), sched.state_dict())
                self.assertEqual(o2.state_dict()['param_groups'], opt.state_dict()['param_groups'])
                for a, d in zip(net.parameters(), m2.parameters()):
                    self.assertTrue(torch.equal(opt.state[a]['momentum_buffer'],
                                                o2.state[d]['momentum_buffer']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
