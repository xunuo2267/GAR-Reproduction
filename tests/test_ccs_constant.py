"""Approved constant-prediction exception and true nonfinite guards; synthetic only."""
import copy
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch


class ConstantMetricTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([0.0, 1.0, 2.0, 4.0], dtype=np.float32)[:, None]
        self.constant = np.full_like(self.truth, 2.0)

    def test_finite_constant_predictions_preserve_error_metrics_and_record_reason(self):
        reasons = {}
        values = batch.metrics(self.constant, self.truth, reasons)
        self.assertEqual(values['MAE'], 1.25)
        self.assertAlmostEqual(values['RMSE'], 1.5)
        for metric in ('Pearson', 'Spearman'):
            self.assertIsNone(values[metric])
            self.assertEqual(reasons[metric]['reason'], 'constant_prediction')
            self.assertIs(reasons[metric]['prediction_finite'], True)
            self.assertEqual(reasons[metric]['prediction_unique'], 1)
            self.assertEqual(reasons[metric]['truth_unique'], 4)
            self.assertEqual(reasons[metric]['sample_count'], 4)
        batch.audit_metric_values(values, reasons)
        # JSON null is required, not a string sentinel, a NaN token, or zero.
        encoded = json.dumps({'values': values, 'reasons': reasons}, allow_nan=False)
        self.assertIn('"Pearson": null', encoded)
        self.assertIn('"Spearman": null', encoded)

    def test_real_nan_inf_predictions_and_truth_still_stop(self):
        for bad in (float('nan'), float('inf'), -float('inf')):
            for field in ('prediction', 'truth'):
                with self.subTest(bad=bad, field=field):
                    pred, truth = self.constant.copy(), self.truth.copy()
                    (pred if field == 'prediction' else truth)[2] = bad
                    expected = FloatingPointError if field == 'prediction' else ValueError
                    with self.assertRaises(expected):
                        batch.metrics(pred, truth, {})

    def test_finite_inputs_with_overflowing_rmse_use_float64_fallback(self):
        pred = np.full_like(self.truth, 1e30)
        fallback = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = batch.metrics(pred, self.truth, {}, fallback)
        expected_error = pred.astype(np.float64) - self.truth.astype(np.float64)
        self.assertEqual(result['RMSE'], float(np.sqrt(np.mean(expected_error ** 2))))
        self.assertTrue(fallback['used'])
        self.assertTrue(fallback['cast_before_subtract'])

    def test_constant_truth_is_not_covered_by_approved_exception(self):
        for pred in (self.truth, self.constant):
            with self.assertRaises(FloatingPointError):
                batch.metrics(pred, np.ones_like(self.truth), {})

    def test_nearly_constant_prediction_is_not_treated_as_constant(self):
        pred = np.array([1.0, 1.0, 1.0, np.nextafter(np.float32(1), np.float32(2))], dtype=np.float32)
        reasons = {}
        values = batch.metrics(pred, self.truth, reasons)
        self.assertEqual(reasons, {})
        self.assertTrue(np.isfinite(values['Pearson']))
        self.assertTrue(np.isfinite(values['Spearman']))

    def test_nonconstant_unexpected_nan_correlation_still_stops(self):
        with patch.object(batch.np, 'corrcoef', return_value=np.array([[1., np.nan], [np.nan, 1.]])):
            with self.assertRaises(FloatingPointError):
                batch.metrics(self.truth + 1.0, self.truth, {})
        with patch.object(batch.stats, 'spearmanr', return_value=(np.nan, np.nan)):
            with self.assertRaises(FloatingPointError):
                batch.metrics(self.truth + 1.0, self.truth, {})

    def test_missing_correlation_skips_only_corresponding_selection(self):
        for metric in ('Pearson', 'Spearman'):
            self.assertFalse(batch.better(metric, None, None))
            self.assertFalse(batch.better(metric, None, 0.7))
            self.assertTrue(batch.better(metric, 0.2, None))
        for metric in ('MAE', 'RMSE'):
            with self.assertRaises(FloatingPointError):
                batch.better(metric, None, 1.0)

    def test_journal_rejects_null_without_constant_finite_evidence(self):
        reasons = {}
        values = batch.metrics(self.constant, self.truth, reasons)
        with self.assertRaises(ValueError):
            batch.audit_metric_values(values, {})
        for key, bad in [('prediction_finite', False), ('prediction_unique', 2),
                         ('truth_unique', 1), ('sample_count', 1), ('reason', 'numeric_failure')]:
            changed = copy.deepcopy(reasons)
            changed['Pearson'][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                batch.audit_metric_values(values, changed)
        changed_values = dict(values, MAE=None)
        with self.assertRaises(ValueError):
            batch.audit_metric_values(changed_values, dict(reasons, MAE=reasons['Pearson']))

    def test_no_valid_fold_candidate_is_explicitly_reported_missing(self):
        matrix = []
        with tempfile.TemporaryDirectory(prefix='constant_summary_', dir=None) as temporary:
            run = Path(temporary)
            for fold in range(5):
                task = {'task_id': 'fixture_%d' % fold, 'method': 'MAE', 'fold': fold}
                matrix.append(task)
                directory = run / 'fits' / task['task_id']
                directory.mkdir(parents=True)
                (directory / 'epochs.jsonl').write_text('synthetic summary fixture\n', encoding='utf-8')
                selection = {metric: {'value': 1.0 + fold, 'epoch': 1, 'checkpoint': 'fixture.pt'}
                             for metric in ('MAE', 'RMSE')}
                if fold != 2:
                    selection.update({metric: {'value': 0.5, 'epoch': 1, 'checkpoint': 'fixture.pt'}
                                      for metric in ('Pearson', 'Spearman')})
                batch.write_json(directory / 'COMPLETE.json', {'selection': selection,
                                  'journal_sha256': batch.sha(directory / 'epochs.jsonl')})
            report = batch.summarize(run, {'methods': ['MAE']}, matrix)
            chosen = batch.load_json(run / 'selection_manifest.json')
            for metric in ('Pearson', 'Spearman'):
                self.assertEqual(report['validation']['MAE'][metric]['missing_folds'], [2])
                self.assertEqual(report['validation']['MAE'][metric]['valid_folds'], 4)
                self.assertIsNone(report['validation']['MAE'][metric]['fold_values'][2])
                self.assertIsNone(report['validation']['MAE'][metric]['mean'])
                self.assertIsNone(chosen['MAE']['2'][metric]['value'])
                self.assertEqual(chosen['MAE']['2'][metric]['missing_reason'], 'no_valid_audited_candidate')
            self.assertEqual(report['validation']['MAE']['MAE']['mean'], 3.0)


class EpochNonfiniteTests(unittest.TestCase):
    """True NaN in training must not be disguised by the correlation exception."""
    def setUp(self):
        self.model = batch.build_model()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, [50, 75], gamma=0.1)
        features = torch.arange(32, dtype=torch.float32).reshape(4, 8) / 10
        truth = torch.arange(4, dtype=torch.float32).reshape(-1, 1)
        self.loader = DataLoader(TensorDataset(features, truth, torch.arange(4)), batch_size=4)

    def step(self, criterion):
        return batch.epoch_step(self.model, self.optimizer, self.scheduler, criterion, self.loader, self.loader)

    def test_nan_prediction_stops_before_loss(self):
        with torch.no_grad():
            self.model.fc.bias.fill_(float('nan'))
        with patch.object(self.optimizer, 'step', wraps=self.optimizer.step) as step:
            with self.assertRaisesRegex(FloatingPointError, 'prediction'):
                self.step(torch.nn.L1Loss())
            step.assert_not_called()

    def test_nan_loss_stops(self):
        with self.assertRaisesRegex(FloatingPointError, 'loss'):
            self.step(lambda pred, truth: pred.mean() * float('nan'))

    def test_nan_gradient_stops_before_optimizer(self):
        parameter = next(self.model.parameters())
        before = parameter.detach().clone()
        handle = parameter.register_hook(lambda gradient: torch.full_like(gradient, float('nan')))
        try:
            with self.assertRaisesRegex(FloatingPointError, 'gradient'):
                self.step(torch.nn.L1Loss())
        finally:
            handle.remove()
        self.assertTrue(torch.equal(parameter, before))

    def test_nan_parameter_after_optimizer_stops(self):
        def bad_step(*args, **kwargs):
            with torch.no_grad():
                next(self.model.parameters()).fill_(float('nan'))
        with patch.object(self.optimizer, 'step', side_effect=bad_step):
            with self.assertRaisesRegex(FloatingPointError, 'model state'):
                self.step(torch.nn.L1Loss())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
